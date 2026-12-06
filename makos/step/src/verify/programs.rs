//! Program call, buffer lifecycle, aliasing, TMA/GEMM call-site bounds, and data-race passes.

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{
    BatchRole, BufferDecl, BufferKind, CallArg, CallDecl, DType, Diagnostic, ExternOp, LaunchArg,
    LaunchDecl, LaunchTarget, OpDecl, OpParam, ParamAccess, ParamKind, ProgramDecl, ProgramKind,
    StateKind, TensorMapBase, VerifyErrors,
};

use super::{TMA_ALIGNMENT_BYTES, VerifyCtx, tensormap_footprint_bytes};

type BoundResourceMap<'a> = BTreeMap<&'a str, (String, bool, u64, u64)>;

struct CallCheckState<'a, 'b> {
    c_subj: String,
    prog_kind: &'b ProgramKind,
    call: &'b CallDecl,
    summary: CallAccessSummary,
    param_bound_buf_bounds: BoundResourceMap<'a>,
    param_bound_state_bounds: BoundResourceMap<'a>,
    seen_bindings: Vec<CallBinding>,
}

struct BufferAccessCheck<'b> {
    subject: &'b str,
    prog_kind: &'b ProgramKind,
    lane: u32,
    buf_name: &'b str,
    buf: &'b BufferDecl,
    access: ParamAccess,
}

impl<'a> VerifyCtx<'a> {
    pub(super) fn check_programs(&mut self) {
        if self.graph.programs.is_empty() {
            self.errors.push(Diagnostic::verify(
                "programs",
                "at least 1 declared program",
                "0 programs",
                "StepGraph must declare at least one program",
            ));
            return;
        }
        for (prog_name, prog) in &self.graph.programs {
            if prog_name.is_empty() {
                self.errors.push(Diagnostic::verify(
                    "programs.<empty>",
                    "non-empty program name",
                    "empty string",
                    "program name must not be empty",
                ));
            }
            self.check_program_decl(prog_name, prog);
        }
    }

    fn check_program_decl(&mut self, prog_name: &str, prog: &ProgramDecl) {
        let p_subj = format!("programs.{prog_name}");
        if prog.calls.is_empty() {
            self.errors.push(Diagnostic::verify(
                format!("{p_subj}.calls"),
                "at least 1 call",
                "0 calls",
                "program must contain at least one call",
            ));
        }
        if let ProgramKind::Step {
            batch_role:
                Some(BatchRole {
                    tokens_var,
                    seqs_var,
                }),
            ..
        } = &prog.kind
        {
            self.used_vars.insert(tokens_var.clone());
            if !self.graph.vars.contains_key(tokens_var) {
                self.errors.push(Diagnostic::verify(
                    format!("{p_subj}.batch_role.tokens_var"),
                    "declared var name",
                    tokens_var,
                    "program batch_role tokens_var references undeclared var",
                ));
            }
            if let Some(sv) = seqs_var {
                self.used_vars.insert(sv.clone());
                if !self.graph.vars.contains_key(sv) {
                    self.errors.push(Diagnostic::verify(
                        format!("{p_subj}.batch_role.seqs_var"),
                        "declared var name",
                        sv,
                        "program batch_role seqs_var references undeclared var",
                    ));
                }
            }
        }

        // Buffers written so far in serial program order (for read-before-write in Step programs).
        let mut written_buffers: BTreeSet<String> = BTreeSet::new();
        // Per-call resource accesses for vector-clock race detection.
        let mut call_accesses: Vec<CallAccessSummary> = Vec::with_capacity(prog.calls.len());
        // Vector clocks: vc[i] maps lane_id -> 1-based call index of latest happens-before event.
        let mut clocks: Vec<BTreeMap<u32, usize>> = Vec::with_capacity(prog.calls.len());
        let mut last_on_lane: BTreeMap<u32, usize> = BTreeMap::new();

        for (call_idx, call) in prog.calls.iter().enumerate() {
            let c_subj = format!("{p_subj}.calls[{call_idx}]");
            let summary = CallAccessSummary {
                op: call.op.clone(),
                lane: call.lane,
                resources: Vec::new(),
            };

            // Build vector clock from same-lane predecessor and explicit `after` edges.
            let mut vc: BTreeMap<u32, usize> = BTreeMap::new();
            if let Some(&prev_idx) = last_on_lane.get(&call.lane) {
                merge_clock(&mut vc, &clocks[prev_idx]);
            }
            for &dep in &call.after {
                if dep >= call_idx {
                    self.errors.push(Diagnostic::verify(
                        format!("{c_subj}.after"),
                        format!("call index < {call_idx}"),
                        dep.to_string(),
                        "call `after` dependency must reference an earlier call index",
                    ));
                } else {
                    merge_clock(&mut vc, &clocks[dep]);
                }
            }
            vc.insert(call.lane, call_idx + 1);
            clocks.push(vc);
            last_on_lane.insert(call.lane, call_idx);

            let Some(op_decl) = self.graph.ops.get(&call.op) else {
                self.errors.push(Diagnostic::verify(
                    format!("{c_subj}.op"),
                    "declared op name",
                    &call.op,
                    "call references undeclared op",
                ));
                call_accesses.push(summary);
                continue;
            };
            self.used_ops.insert(call.op.clone());

            let is_collective = self
                .op_is_collective
                .get(&call.op)
                .copied()
                .unwrap_or(false);
            if is_collective && call.lane != 0 {
                self.errors.push(Diagnostic::verify(
                    format!("{c_subj}.lane"),
                    "lane 0 for cross-GPU collectives",
                    format!("lane {}", call.lane),
                    "all cross-GPU collective ops must execute on lane 0",
                ));
            }

            let is_load_time = matches!(prog.kind, ProgramKind::Derive | ProgramKind::Once);
            if is_collective && is_load_time {
                self.errors.push(Diagnostic::verify(
                    format!("{c_subj}.op"),
                    "cross-GPU collectives only in ProgramKind::Step",
                    format!("collective op `{}` in {:?}", call.op, prog.kind),
                    "cross-GPU collective ops are not available in load-time Derive/Once programs",
                ));
            }
            if is_load_time
                && let Some(op_vars) = self.op_uses_vars.get(&call.op)
                && !op_vars.is_empty()
            {
                self.errors.push(Diagnostic::verify(
                    format!("{c_subj}.op"),
                    "no runtime step vars in load-time Derive/Once program",
                    format!("op `{}` references vars {op_vars:?}", call.op),
                    "load-time Derive and Once programs cannot depend on runtime step vars",
                ));
            }

            let mut expected_params: BTreeSet<&str> = BTreeSet::new();
            let mut call_state = CallCheckState {
                c_subj: c_subj.clone(),
                prog_kind: &prog.kind,
                call,
                summary,
                param_bound_buf_bounds: BTreeMap::new(),
                param_bound_state_bounds: BTreeMap::new(),
                seen_bindings: Vec::new(),
            };

            for param in &op_decl.params {
                expected_params.insert(param.name.as_str());
                let Some(arg) = call.args.get(&param.name) else {
                    self.errors.push(Diagnostic::verify(
                        format!("{c_subj}.args.{}", param.name),
                        format!("argument for param `{}`", param.name),
                        "missing",
                        "call is missing a required op parameter",
                    ));
                    continue;
                };
                self.check_call_arg(param, arg, &written_buffers, &mut call_state);
            }

            let CallCheckState {
                summary,
                param_bound_buf_bounds,
                param_bound_state_bounds,
                seen_bindings,
                ..
            } = call_state;

            // Detect intra-call write aliasing on the same resource: both call-site base
            // offsets (op-interface contract) and effective `call_offset + launch_offset` sets
            // (implementation shifts), plus any dynamic offset, must remain disjoint.
            for i in 0..seen_bindings.len() {
                for j in (i + 1)..seen_bindings.len() {
                    let b_i = &seen_bindings[i];
                    let b_j = &seen_bindings[j];
                    let base_overlap = b_i.base_offset.is_none()
                        || b_j.base_offset.is_none()
                        || b_i.base_offset == b_j.base_offset;
                    let eff_overlap = match (&b_i.effective_offsets, &b_j.effective_offsets) {
                        (Some(s1), Some(s2)) => !s1.is_disjoint(s2),
                        _ => true,
                    };
                    let may_overlap = b_i.resource == b_j.resource && (base_overlap || eff_overlap);
                    if may_overlap && (b_i.access.is_write() || b_j.access.is_write()) {
                        self.errors.push(Diagnostic::verify(
                            format!("{c_subj}.args[{},{}]", b_i.param_name, b_j.param_name),
                            "non-aliasing bindings when writing (use ParamAccess::InOut for in-place)",
                            format!(
                                "{:?} bound as {:?} and {:?}",
                                b_i.resource, b_i.access, b_j.access
                            ),
                            "call aliases the same resource across multiple parameters with write access",
                        ));
                    }
                }
            }

            for arg_name in call.args.keys() {
                if !expected_params.contains(arg_name.as_str()) {
                    self.errors.push(Diagnostic::verify(
                        format!("{c_subj}.args.{arg_name}"),
                        "declared parameter on target op",
                        arg_name,
                        "call supplies unexpected argument not declared on op",
                    ));
                }
            }

            // Call-site TMA footprint checks and CublasLtGemm capacity checks.
            for (l_idx, launch) in op_decl.implementation.launches.iter().enumerate() {
                let l_call_subj = format!("{c_subj} (op `{}` launch[{l_idx}])", call.op);
                self.check_call_tensormap_bounds(
                    &l_call_subj,
                    &launch.args,
                    &param_bound_buf_bounds,
                    &param_bound_state_bounds,
                );
                if matches!(
                    launch.target,
                    LaunchTarget::Extern(ExternOp::CublasLtGemm { .. })
                ) {
                    self.check_call_cublaslt_bounds(
                        &l_call_subj,
                        call,
                        op_decl,
                        launch,
                        &param_bound_buf_bounds,
                    );
                }
            }

            // Record writes performed by this call for subsequent read-before-write checks.
            for (res, access) in &summary.resources {
                if !access.is_write() {
                    continue;
                }
                match res {
                    ResourceId::Buffer(buf_name) => {
                        written_buffers.insert(buf_name.clone());
                        if let Some(buf) = self.graph.buffers.get(buf_name) {
                            if matches!(buf.kind, BufferKind::Carry) {
                                self.written_carry_buffers.insert(buf_name.clone());
                            }
                            if is_load_time && matches!(buf.kind, BufferKind::Weight { .. }) {
                                self.load_written_weights.insert(buf_name.clone());
                            }
                            if matches!(prog.kind, ProgramKind::Step { .. }) {
                                self.step_written_buffers.insert(buf_name.clone());
                                if matches!(
                                    buf.kind,
                                    BufferKind::Output { .. }
                                        | BufferKind::InOut
                                        | BufferKind::Carry
                                ) {
                                    self.per_step_has_observable_write
                                        .insert(prog_name.to_owned(), true);
                                }
                            }
                        } else if matches!(prog.kind, ProgramKind::Step { .. }) {
                            self.step_written_buffers.insert(buf_name.clone());
                        }
                    }
                    ResourceId::State(_) => {
                        if matches!(prog.kind, ProgramKind::Step { .. }) {
                            self.per_step_has_observable_write
                                .insert(prog_name.to_owned(), true);
                        }
                    }
                }
            }

            call_accesses.push(summary);
        }

        if matches!(prog.kind, ProgramKind::Step { .. }) {
            self.per_step_has_observable_write
                .entry(prog_name.to_owned())
                .or_insert(false);
        }

        // Vector-clock data-race detection across every pair of calls `(a, b)` with `a < b`.
        for a in 0..call_accesses.len() {
            for b in (a + 1)..call_accesses.len() {
                let lane_a = call_accesses[a].lane;
                let a_hb_b = clocks[b].get(&lane_a).copied().unwrap_or(0) > a;
                if a_hb_b {
                    continue;
                }

                // Concurrent calls across distinct lanes without transitive happens-before!
                let mut reported_res: BTreeSet<ResourceId> = BTreeSet::new();
                for (res_a, acc_a) in &call_accesses[a].resources {
                    for (res_b, acc_b) in &call_accesses[b].resources {
                        if res_a == res_b
                            && (acc_a.is_write() || acc_b.is_write())
                            && reported_res.insert(res_a.clone())
                        {
                            self.errors.push(Diagnostic::verify(
                                format!("{p_subj}.calls[{a},{b}]"),
                                "ordered via same lane or `after` dependency",
                                format!(
                                    "concurrent access to {res_a:?} on lane {} ({acc_a:?}) and lane {} ({acc_b:?})",
                                    call_accesses[a].lane, call_accesses[b].lane
                                ),
                                "multi-lane data race detected without happens-before ordering",
                            ));
                        }
                    }
                }

                // Concurrent calls to the same op with non-empty op-private scratch race on scratch.
                if call_accesses[a].op == call_accesses[b].op
                    && let Some(op_decl) = self.graph.ops.get(&call_accesses[a].op)
                    && !op_decl.implementation.scratch.is_empty()
                {
                    self.errors.push(Diagnostic::verify(
                        format!("{p_subj}.calls[{a},{b}]"),
                        "ordered invocations when op declares private scratch",
                        format!(
                            "concurrent calls to op `{}` on lane {} and lane {}",
                            call_accesses[a].op, call_accesses[a].lane, call_accesses[b].lane
                        ),
                        "multi-lane op-private scratch race detected",
                    ));
                }
            }
        }
    }

    fn check_call_arg(
        &mut self,
        param: &'a OpParam,
        arg: &CallArg,
        written_buffers: &BTreeSet<String>,
        call_state: &mut CallCheckState<'a, '_>,
    ) {
        let prog_kind = call_state.prog_kind;
        let call = call_state.call;
        let a_subj = format!("{}.args.{}", call_state.c_subj, param.name);
        let is_load_time = matches!(prog_kind, ProgramKind::Derive | ProgramKind::Once);
        match (&param.kind, arg) {
            (ParamKind::Buffer { dtype: expected_dt }, CallArg::Buffer { name, byte_offset }) => {
                if is_load_time {
                    let mut arg_vars = BTreeSet::new();
                    byte_offset.collect_vars(&mut arg_vars);
                    if !arg_vars.is_empty() {
                        self.errors.push(Diagnostic::verify(
                            format!("{a_subj}.byte_offset"),
                            "constant byte_offset in load-time Derive/Once program",
                            format!("depends on vars {arg_vars:?}"),
                            "load-time Derive and Once programs cannot depend on runtime step vars",
                        ));
                    }
                }
                let offset_max = self.check_expr(&format!("{a_subj}.byte_offset"), byte_offset);
                let Some(buf) = self.graph.buffers.get(name) else {
                    self.errors.push(Diagnostic::verify(
                        a_subj,
                        "declared buffer name",
                        name,
                        "call argument references undeclared buffer",
                    ));
                    return;
                };
                if is_load_time && self.buffer_has_vars.contains(name) {
                    self.errors.push(Diagnostic::verify(
                        a_subj.clone(),
                        "constant-sized buffer in load-time Derive/Once program",
                        format!("buffer `{name}` size_bytes depends on runtime step vars"),
                        "load-time Derive and Once programs cannot bind buffers whose size_bytes depends on runtime step vars",
                    ));
                }
                if buf.dtype != *expected_dt {
                    self.errors.push(Diagnostic::verify(
                        format!("{a_subj}.dtype"),
                        format!("{expected_dt:?}"),
                        format!("{:?}", buf.dtype),
                        format!(
                            "buffer `{name}` dtype does not match parameter `{}`",
                            param.name
                        ),
                    ));
                }
                let is_const_offset = byte_offset.is_const();
                if let (Some(off), Some(&cap)) = (offset_max, self.buffer_max_bytes.get(name)) {
                    let launch_off = self
                        .op_param_max_offsets
                        .get(&call.op)
                        .and_then(|m| m.get(&param.name))
                        .copied()
                        .unwrap_or(0);
                    let combined_off = off.checked_add(launch_off);
                    if off >= cap {
                        self.errors.push(Diagnostic::verify(
                            format!("{a_subj}.byte_offset"),
                            format!("< buffer `{name}` size ({cap} bytes)"),
                            format!("{off} bytes"),
                            "call buffer byte_offset reaches or exceeds buffer size bound",
                        ));
                    } else if combined_off.is_none_or(|sum| sum >= cap) {
                        self.errors.push(Diagnostic::verify(
                            format!("{a_subj}.byte_offset"),
                            format!("call + launch byte_offset < buffer `{name}` size ({cap} bytes)"),
                            format!("{off} + {launch_off} bytes"),
                            "combined call and launch byte_offset reaches or exceeds buffer size bound",
                        ));
                    }
                    call_state.param_bound_buf_bounds.insert(
                        param.name.as_str(),
                        (name.clone(), is_const_offset, off, cap),
                    );
                }

                // Buffer lifecycle & mutability checks.
                self.check_buffer_access_rules(
                    &BufferAccessCheck {
                        subject: &a_subj,
                        prog_kind,
                        lane: call.lane,
                        buf_name: name,
                        buf,
                        access: param.access,
                    },
                    written_buffers,
                );
                self.used_buffers.insert(name.clone());
                let res = ResourceId::Buffer(name.clone());
                let exact_const_offset = if is_const_offset { offset_max } else { None };
                let effective_offsets = if let Some(call_off) = exact_const_offset {
                    match self
                        .op_param_launch_offsets
                        .get(&call.op)
                        .and_then(|m| m.get(&param.name))
                    {
                        Some(None) => None,
                        Some(Some(launch_offs)) if !launch_offs.is_empty() => {
                            let mut combined = BTreeSet::new();
                            let mut overflowed = false;
                            for &l_off in launch_offs {
                                if let Some(sum) = call_off.checked_add(l_off) {
                                    combined.insert(sum);
                                } else {
                                    overflowed = true;
                                    break;
                                }
                            }
                            if overflowed { None } else { Some(combined) }
                        }
                        _ => Some(BTreeSet::from([call_off])),
                    }
                } else {
                    None
                };
                call_state.seen_bindings.push(CallBinding {
                    resource: res.clone(),
                    base_offset: exact_const_offset,
                    effective_offsets,
                    access: param.access,
                    param_name: param.name.clone(),
                });
                call_state.summary.resources.push((res, param.access));
            }
            (ParamKind::State, CallArg::State { name, byte_offset }) => {
                if is_load_time {
                    let mut arg_vars = BTreeSet::new();
                    byte_offset.collect_vars(&mut arg_vars);
                    if !arg_vars.is_empty() {
                        self.errors.push(Diagnostic::verify(
                            format!("{a_subj}.byte_offset"),
                            "constant byte_offset in load-time Derive/Once program",
                            format!("depends on vars {arg_vars:?}"),
                            "load-time Derive and Once programs cannot depend on runtime step vars",
                        ));
                    }
                }
                let offset_max = self.check_expr(&format!("{a_subj}.byte_offset"), byte_offset);
                let Some(state_decl) = self.graph.states.get(name) else {
                    self.errors.push(Diagnostic::verify(
                        a_subj,
                        "declared state name",
                        name,
                        "call argument references undeclared state",
                    ));
                    return;
                };
                let is_const_offset = byte_offset.is_const();
                let unit_bytes = match state_decl.kind {
                    StateKind::Paged {
                        bytes_per_token,
                        tokens_per_page,
                    } => bytes_per_token.checked_mul(u64::from(tokens_per_page)),
                    StateKind::PerSeq { bytes_per_seq } => Some(bytes_per_seq),
                    StateKind::Fixed { bytes } => Some(bytes),
                };
                if let (Some(off), Some(cap)) = (offset_max, unit_bytes) {
                    let launch_off = self
                        .op_param_max_offsets
                        .get(&call.op)
                        .and_then(|m| m.get(&param.name))
                        .copied()
                        .unwrap_or(0);
                    let combined_off = off.checked_add(launch_off);
                    if off >= cap {
                        self.errors.push(Diagnostic::verify(
                            format!("{a_subj}.byte_offset"),
                            format!("< state `{name}` unit size ({cap} bytes)"),
                            format!("{off} bytes"),
                            "call state byte_offset reaches or exceeds state unit byte size",
                        ));
                    } else if combined_off.is_none_or(|sum| sum >= cap) {
                        self.errors.push(Diagnostic::verify(
                            format!("{a_subj}.byte_offset"),
                            format!(
                                "call + launch byte_offset < state `{name}` unit size ({cap} bytes)"
                            ),
                            format!("{off} + {launch_off} bytes"),
                            "combined call and launch byte_offset reaches or exceeds state unit byte size",
                        ));
                    }
                    call_state.param_bound_state_bounds.insert(
                        param.name.as_str(),
                        (name.clone(), is_const_offset, off, cap),
                    );
                }
                self.used_states.insert(name.clone());
                let res = ResourceId::State(name.clone());
                let exact_const_offset = if is_const_offset { offset_max } else { None };
                let effective_offsets = if let Some(call_off) = exact_const_offset {
                    match self
                        .op_param_launch_offsets
                        .get(&call.op)
                        .and_then(|m| m.get(&param.name))
                    {
                        Some(None) => None,
                        Some(Some(launch_offs)) if !launch_offs.is_empty() => {
                            let mut combined = BTreeSet::new();
                            let mut overflowed = false;
                            for &l_off in launch_offs {
                                if let Some(sum) = call_off.checked_add(l_off) {
                                    combined.insert(sum);
                                } else {
                                    overflowed = true;
                                    break;
                                }
                            }
                            if overflowed { None } else { Some(combined) }
                        }
                        _ => Some(BTreeSet::from([call_off])),
                    }
                } else {
                    None
                };
                call_state.seen_bindings.push(CallBinding {
                    resource: res.clone(),
                    base_offset: exact_const_offset,
                    effective_offsets,
                    access: param.access,
                    param_name: param.name.clone(),
                });
                call_state.summary.resources.push((res, param.access));
            }
            (ParamKind::Scalar { dtype }, CallArg::Scalar(expr)) => {
                if is_load_time {
                    let mut arg_vars = BTreeSet::new();
                    expr.collect_vars(&mut arg_vars);
                    if !arg_vars.is_empty() {
                        self.errors.push(Diagnostic::verify(
                            a_subj.clone(),
                            "constant scalar in load-time Derive/Once program",
                            format!("depends on vars {arg_vars:?}"),
                            "load-time Derive and Once programs cannot depend on runtime step vars",
                        ));
                    }
                }
                if let (Some(bound), Some(max_val)) =
                    (self.check_expr(&a_subj, expr), dtype.max_int_value())
                    && bound > max_val
                {
                    self.errors.push(Diagnostic::verify(
                        a_subj,
                        format!("<= {max_val} for {dtype:?}"),
                        bound.to_string(),
                        "scalar expression upper bound exceeds parameter dtype range",
                    ));
                }
            }
            (expected_kind, actual_arg) => {
                self.errors.push(Diagnostic::verify(
                    a_subj,
                    format!("{expected_kind:?}"),
                    call_arg_kind_label(actual_arg),
                    format!("argument kind mismatch for parameter `{}`", param.name),
                ));
            }
        }
    }

    fn check_buffer_access_rules(
        &mut self,
        check: &BufferAccessCheck<'_>,
        written_buffers: &BTreeSet<String>,
    ) {
        let BufferAccessCheck {
            subject,
            prog_kind,
            lane,
            buf_name,
            buf,
            access,
        } = *check;
        match &buf.kind {
            BufferKind::Input { .. } => {
                if !matches!(prog_kind, ProgramKind::Step { .. }) {
                    self.errors.push(Diagnostic::verify(
                        subject,
                        "Input buffer accessed only in ProgramKind::Step",
                        format!("`{buf_name}` in {prog_kind:?}"),
                        "step Input buffers are not available in load-time Derive/Once programs",
                    ));
                }
                if access.is_write() {
                    self.errors.push(Diagnostic::verify(
                        subject,
                        "ParamAccess::In for Input buffer",
                        format!("{access:?} on `{buf_name}`"),
                        "cannot write to read-only Input buffer",
                    ));
                }
            }
            BufferKind::Source { .. } => {
                if !matches!(prog_kind, ProgramKind::Derive) {
                    self.errors.push(Diagnostic::verify(
                        subject,
                        "Source buffer accessed only in ProgramKind::Derive",
                        format!("`{buf_name}` in {prog_kind:?}"),
                        "load-time Source buffers may only be read in Derive programs",
                    ));
                }
                if access.is_write() {
                    self.errors.push(Diagnostic::verify(
                        subject,
                        "ParamAccess::In for Source buffer",
                        format!("{access:?} on `{buf_name}`"),
                        "cannot write to read-only Source buffer",
                    ));
                }
            }
            BufferKind::Weight { .. } => {
                if access.is_write() && matches!(prog_kind, ProgramKind::Step { .. }) {
                    self.errors.push(Diagnostic::verify(
                        subject,
                        "ParamAccess::In for Weight buffer in Step program",
                        format!("{access:?} on `{buf_name}`"),
                        "Weight buffers are read-only during Step execution (writable only in Derive/Once)",
                    ));
                }
            }
            BufferKind::Peer { .. } => {
                if !matches!(prog_kind, ProgramKind::Step { .. }) {
                    self.errors.push(Diagnostic::verify(
                        subject,
                        "Peer buffer accessed only in ProgramKind::Step",
                        format!("`{buf_name}` in {prog_kind:?}"),
                        "Peer base-address table buffers are not available in load-time Derive/Once programs",
                    ));
                }
                if lane != 0 {
                    self.errors.push(Diagnostic::verify(
                        subject,
                        "lane 0 for Peer buffer access",
                        format!("lane {lane} accessing `{buf_name}`"),
                        "all Peer buffer accesses must execute on lane 0",
                    ));
                }
                if access.is_write() {
                    self.errors.push(Diagnostic::verify(
                        subject,
                        "ParamAccess::In for Peer address table buffer",
                        format!("{access:?} on `{buf_name}`"),
                        "Peer base-address table buffer is read-only",
                    ));
                }
            }
            BufferKind::Output { .. } => {
                if !matches!(prog_kind, ProgramKind::Step { .. }) {
                    self.errors.push(Diagnostic::verify(
                        subject,
                        "Output buffer accessed only in ProgramKind::Step",
                        format!("`{buf_name}` in {prog_kind:?}"),
                        "step Output buffers are not available in load-time Derive/Once programs",
                    ));
                }
                if access.is_read() && !written_buffers.contains(buf_name) {
                    self.errors.push(Diagnostic::verify(
                        subject,
                        format!("buffer `{buf_name}` written before read"),
                        format!("read ({access:?}) before first write"),
                        "read-before-write on uninitialized Workspace or Output buffer",
                    ));
                }
            }
            BufferKind::Workspace => {
                if access.is_read() && !written_buffers.contains(buf_name) {
                    self.errors.push(Diagnostic::verify(
                        subject,
                        format!("buffer `{buf_name}` written before read"),
                        format!("read ({access:?}) before first write"),
                        "read-before-write on uninitialized Workspace or Output buffer",
                    ));
                }
            }
            BufferKind::InOut => {
                if !matches!(prog_kind, ProgramKind::Step { .. }) {
                    self.errors.push(Diagnostic::verify(
                        subject,
                        "InOut buffer accessed only in ProgramKind::Step",
                        format!("`{buf_name}` in {prog_kind:?}"),
                        "step InOut buffers are not available in load-time Derive/Once programs",
                    ));
                }
            }
            BufferKind::Carry => {}
        }
    }

    fn check_call_tensormap_bounds(
        &mut self,
        subject: &str,
        args: &[LaunchArg],
        bound_bufs: &BTreeMap<&str, (String, bool, u64, u64)>,
        bound_states: &BTreeMap<&str, (String, bool, u64, u64)>,
    ) {
        for arg in args {
            match arg {
                LaunchArg::TensorMap(tm) => {
                    if let TensorMapBase::Param(ref pname) = tm.base {
                        if let Some((buf_name, is_const_offset, off_max, buf_cap)) =
                            bound_bufs.get(pname.as_str())
                        {
                            if !is_const_offset {
                                self.errors.push(Diagnostic::verify(
                                    format!("{subject}.tensormap({pname}).offset"),
                                    "constant 16-byte aligned byte_offset",
                                    format!("dynamic byte_offset on buffer `{buf_name}`"),
                                    "TMA tensor map base buffer byte_offset must be constant for load-time descriptor encoding",
                                ));
                            } else if !off_max.is_multiple_of(TMA_ALIGNMENT_BYTES) {
                                self.errors.push(Diagnostic::verify(
                                    format!("{subject}.tensormap({pname}).offset"),
                                    format!("multiple of {TMA_ALIGNMENT_BYTES} bytes"),
                                    format!("{off_max} bytes"),
                                    "TMA tensor map base buffer byte_offset must be 16-byte aligned",
                                ));
                            }
                            if let Some(footprint) = tensormap_footprint_bytes(tm) {
                                let end = off_max.checked_add(footprint);
                                if end.is_none_or(|e| e > *buf_cap) {
                                    self.errors.push(Diagnostic::verify(
                                        format!("{subject}.tensormap({pname})"),
                                        format!("offset + footprint <= buffer `{buf_name}` size ({buf_cap} bytes)"),
                                        format!("{off_max} + {footprint} bytes"),
                                        "TMA tensor map footprint exceeds bound buffer capacity",
                                    ));
                                }
                            }
                        } else if let Some((state_name, is_const_offset, off_max, _unit_cap)) =
                            bound_states.get(pname.as_str())
                        {
                            if !is_const_offset {
                                self.errors.push(Diagnostic::verify(
                                    format!("{subject}.tensormap({pname}).offset"),
                                    "constant 16-byte aligned byte_offset",
                                    format!("dynamic byte_offset on state `{state_name}`"),
                                    "TMA tensor map base state byte_offset must be constant for load-time descriptor encoding",
                                ));
                            } else if !off_max.is_multiple_of(TMA_ALIGNMENT_BYTES) {
                                self.errors.push(Diagnostic::verify(
                                    format!("{subject}.tensormap({pname}).offset"),
                                    format!("multiple of {TMA_ALIGNMENT_BYTES} bytes"),
                                    format!("{off_max} bytes"),
                                    "TMA tensor map base state byte_offset must be 16-byte aligned",
                                ));
                            }
                        }
                    }
                }
                LaunchArg::Pack(pack) => {
                    for field in &pack.fields {
                        self.check_call_tensormap_bounds(
                            subject,
                            std::slice::from_ref(field.value.as_ref()),
                            bound_bufs,
                            bound_states,
                        );
                    }
                }
                LaunchArg::Param { .. } | LaunchArg::Scratch { .. } | LaunchArg::Scalar { .. } => {}
            }
        }
    }

    fn check_call_cublaslt_bounds(
        &mut self,
        subject: &str,
        call: &CallDecl,
        op_decl: &OpDecl,
        launch: &LaunchDecl,
        bound_bufs: &BTreeMap<&str, (String, bool, u64, u64)>,
    ) {
        if launch.args.len() != 6 {
            return;
        }
        let mut var_mins: BTreeMap<String, u64> = BTreeMap::new();
        if let Some(ref when) = launch.when
            && when.min >= 1
            && when.min <= when.max
        {
            var_mins.insert(when.var.clone(), when.min);
        }

        let resolve_dim =
            |arg: &LaunchArg, dim_label: &str, errors: &mut VerifyErrors| -> Option<u64> {
                let expr = match arg {
                    LaunchArg::Scalar { expr, .. } => expr,
                    LaunchArg::Param { name, .. } => match call.args.get(name) {
                        Some(CallArg::Scalar(e)) => e,
                        _ => return None,
                    },
                    _ => return None,
                };
                if matches!(expr.min_bound(&self.graph.vars, &var_mins), Ok(0)) {
                    errors.push(Diagnostic::verify(
                        format!("{subject}.{dim_label}"),
                        "runtime minimum >= 1",
                        "0",
                        "CublasLtGemm call dimension can evaluate to 0 at runtime",
                    ));
                }
                expr.max_bound(&self.graph.vars).ok()
            };

        let m_max = resolve_dim(&launch.args[3], "m", &mut self.errors);
        let n_max = resolve_dim(&launch.args[4], "n", &mut self.errors);
        let k_max = resolve_dim(&launch.args[5], "k", &mut self.errors);
        let (Some(m), Some(n), Some(k)) = (m_max, n_max, k_max) else {
            return;
        };

        let expected_elems = [
            ("A", m.checked_mul(k)),
            ("B", k.checked_mul(n)),
            ("D", m.checked_mul(n)),
        ];
        for (idx, (label, elems_opt)) in expected_elems.into_iter().enumerate() {
            let Some(elems) = elems_opt else {
                self.errors.push(Diagnostic::verify(
                    format!("{subject}.{label}"),
                    "element count fitting in u64",
                    "overflow",
                    "CublasLtGemm matrix element count overflows u64",
                ));
                continue;
            };
            let mat_info: Option<(String, DType, u64, u64)> = (|| match &launch.args[idx] {
                LaunchArg::Param { name, byte_offset } => {
                    let launch_off = byte_offset.max_bound(&self.graph.vars).ok()?;
                    let (buf_name, _, call_off, cap) = bound_bufs.get(name.as_str())?;
                    let dt = self.graph.buffers.get(buf_name)?.dtype;
                    Some((
                        buf_name.clone(),
                        dt,
                        call_off.checked_add(launch_off)?,
                        *cap,
                    ))
                }
                LaunchArg::Scratch { name, byte_offset } => {
                    let launch_off = byte_offset.max_bound(&self.graph.vars).ok()?;
                    let scratch = op_decl.implementation.scratch.get(name)?;
                    let cap = scratch.size_bytes.max_bound(&self.graph.vars).ok()?;
                    Some((format!("scratch.{name}"), scratch.dtype, launch_off, cap))
                }
                _ => None,
            })();
            if let Some((buf_label, dt, total_off, cap)) = mat_info {
                let needed = dt
                    .bytes_for_elements(elems)
                    .and_then(|b| total_off.checked_add(b));
                if needed.is_none_or(|end| end > cap) {
                    self.errors.push(Diagnostic::verify(
                        format!("{subject}.{label}"),
                        format!("offset + matrix bytes <= `{buf_label}` size ({cap} bytes)"),
                        format!(
                            "offset={total_off} + {elems} {:?} elements (end={needed:?})",
                            dt
                        ),
                        "CublasLtGemm matrix footprint exceeds bound buffer capacity",
                    ));
                }
            }
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum ResourceId {
    Buffer(String),
    State(String),
}

struct CallBinding {
    resource: ResourceId,
    base_offset: Option<u64>,
    effective_offsets: Option<BTreeSet<u64>>,
    access: ParamAccess,
    param_name: String,
}

struct CallAccessSummary {
    op: String,
    lane: u32,
    resources: Vec<(ResourceId, ParamAccess)>,
}

fn merge_clock(dst: &mut BTreeMap<u32, usize>, src: &BTreeMap<u32, usize>) {
    for (&lane, &tick) in src {
        let entry = dst.entry(lane).or_insert(0);
        if tick > *entry {
            *entry = tick;
        }
    }
}

fn call_arg_kind_label(arg: &CallArg) -> &'static str {
    match arg {
        CallArg::Buffer { .. } => "Buffer",
        CallArg::State { .. } => "State",
        CallArg::Scalar(_) => "Scalar",
    }
}
