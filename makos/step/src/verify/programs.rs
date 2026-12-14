//! Static verification for `ProgramDecl` calls, phase access rules, multi-lane data-race
//! detection (via shared `ScheduleAnalysis`), and call-site substituted bounds checking.

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{
    Access, BufId, BufferDecl, BufferKind, CallArg, CallDecl, CollectiveOp, DType, Diagnostic,
    DimExpr, GroupDecl, KernelArg, LaunchAction, OpDecl, OpResource, ParamKind, ProgramDecl,
    ProgramId, ProgramKind, ResourceSlice, StateId, TensorMapDecl, VarDecl, WeightOrigin,
    WhenRange, max_dim_bound_with_groups, min_dim_bound, min_dim_bound_with_overrides,
    substitute_dim_params,
};
use crate::schedule::ScheduleAnalysis;

use super::{
    MAX_GRID_DIM_X, MAX_GRID_DIM_YZ, TMA_MAX_GLOBAL_DIM, TMA_MAX_GLOBAL_STRIDE, VerifyCtx,
    tensormap_footprint_bytes_from_values,
};

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum ResourceKey {
    Buffer(BufId),
    State(StateId),
}

struct CallAccessSummary {
    lane: u32,
    resources: Vec<(ResourceKey, Access, String)>,
}

#[derive(Clone, Copy)]
struct ParamBufBinding {
    buf: BufId,
    min_off: u64,
    max_off: u64,
}

#[derive(Clone, Copy, Debug)]
struct ExactByteInterval {
    min_start: u64,
    max_end: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum WorkspaceInitState {
    Unconditional,
    WhenPositive(DimExpr),
}

struct CallInitContext<'a> {
    read_guard: Option<&'a DimExpr>,
    write_state: Option<WorkspaceInitState>,
}

#[derive(Clone, Copy)]
struct CallBoundsCtx<'a> {
    op: &'a OpDecl,
    dim_bindings: &'a [Option<&'a DimExpr>],
    param_buf_info: &'a [Option<ParamBufBinding>],
    local_max_bytes: &'a [Option<u64>],
    when: Option<WhenRange>,
}

struct KernelResourceUse {
    arg_label: String,
    resource: OpResource,
    is_write: bool,
    exact_interval: Option<ExactByteInterval>,
}

#[derive(Default)]
struct ParamTouchSummary {
    intervals: Vec<ExactByteInterval>,
    has_unknown_footprint: bool,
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
        let mut seen = BTreeSet::new();
        for (idx, prog) in self.graph.programs.iter().enumerate() {
            let pid = ProgramId(idx as u32);
            if prog.name.is_empty() {
                self.errors.push(Diagnostic::verify(
                    format!("programs[{idx}].name"),
                    "non-empty program name",
                    "empty string",
                    "program name must not be empty",
                ));
            } else if !seen.insert(prog.name.clone()) {
                self.errors.push(Diagnostic::verify(
                    format!("programs.{}", prog.name),
                    "unique program name",
                    &prog.name,
                    "duplicate program name in StepGraph",
                ));
            }
            self.check_program_decl(pid, prog);
        }
    }

    fn check_program_decl(&mut self, pid: ProgramId, prog: &ProgramDecl) {
        let p_subj = format!("programs.{}", prog.name);
        if prog.calls.is_empty() {
            self.errors.push(Diagnostic::verify(
                format!("{p_subj}.calls"),
                "at least 1 call",
                "0 calls",
                "program must contain at least one call",
            ));
        }

        let schedule = ScheduleAnalysis::build(&p_subj, &prog.calls, &mut self.errors.diagnostics);
        let mut written_workspaces: BTreeMap<BufId, WorkspaceInitState> = BTreeMap::new();
        let mut call_accesses: Vec<CallAccessSummary> = Vec::with_capacity(prog.calls.len());

        for (call_idx, call) in prog.calls.iter().enumerate() {
            let c_subj = format!("{p_subj}.calls[{call_idx}]");
            let mut summary = CallAccessSummary {
                lane: call.lane,
                resources: Vec::new(),
            };

            let Some(op_decl) = self.graph.op(call.op) else {
                self.errors.push(Diagnostic::verify(
                    format!("{c_subj}.op"),
                    format!("OpId in 0..{}", self.graph.ops.len()),
                    call.op.to_string(),
                    "call references undeclared OpId",
                ));
                call_accesses.push(summary);
                continue;
            };
            self.used_ops.insert(call.op);

            if self
                .op_is_collective
                .get(&call.op)
                .copied()
                .unwrap_or(false)
                && call.lane != 0
            {
                self.errors.push(Diagnostic::verify(
                    format!("{c_subj}.lane"),
                    "lane 0 (required for all cross-GPU collectives and P2P Send/Recv)",
                    format!("lane {}", call.lane),
                    "collective or P2P op must execute on lane 0",
                ));
            }
            if matches!(prog.kind, ProgramKind::Step { .. })
                && self.op_has_send.get(&call.op).copied().unwrap_or(false)
            {
                self.per_step_has_observable_write.insert(pid, true);
            }

            if call.args.len() != op_decl.params.len() {
                self.errors.push(Diagnostic::verify(
                    format!("{c_subj}.args"),
                    format!(
                        "{} arguments matching op `{}`",
                        op_decl.params.len(),
                        op_decl.name
                    ),
                    format!("{} arguments", call.args.len()),
                    "call argument count does not match op parameter count",
                ));
                call_accesses.push(summary);
                continue;
            }

            // Pre-populate dim bindings so workspace flow-sensitivity sees all call-site DimExprs.
            let mut dim_bindings: Vec<Option<&DimExpr>> = vec![None; op_decl.params.len()];
            for (p_idx, (param, arg)) in op_decl.params.iter().zip(call.args.iter()).enumerate() {
                if let (ParamKind::Dim, CallArg::Dim(expr)) = (param.kind, arg) {
                    dim_bindings[p_idx] = Some(expr);
                }
            }
            let call_init = self.compute_call_init_context(op_decl, &dim_bindings);
            let mut param_buf_info: Vec<Option<ParamBufBinding>> = vec![None; op_decl.params.len()];
            let mut param_resources: Vec<Option<(ResourceKey, String)>> =
                vec![None; op_decl.params.len()];
            let mut call_bound_peer = false;
            let mut call_bound_multicast = false;
            let mut direct_bound_bufs: BTreeSet<BufId> = BTreeSet::new();
            let mut deferred_peer_targets: Vec<(BufId, String)> = Vec::new();

            for (p_idx, (param, arg)) in op_decl.params.iter().zip(call.args.iter()).enumerate() {
                if let CallArg::Buffer { buf, .. } = arg
                    && let Some(bd) = self.graph.buf(*buf)
                {
                    match bd.kind {
                        BufferKind::Peer { target, .. } => {
                            call_bound_peer = true;
                            if let Some(tb) = self.graph.buf(target) {
                                deferred_peer_targets
                                    .push((target, format!("buffer `{}`", tb.name)));
                            }
                        }
                        BufferKind::Multicast { .. } => {
                            call_bound_multicast = true;
                        }
                        _ => {
                            direct_bound_bufs.insert(*buf);
                        }
                    }
                }
                let a_subj = format!("{c_subj}.args[{p_idx}] ({})", param.name);
                self.check_call_arg(
                    &a_subj,
                    pid,
                    prog.kind,
                    call,
                    param.kind,
                    param.access,
                    arg,
                    &call_init,
                    &mut written_workspaces,
                    &mut summary,
                    &mut dim_bindings[p_idx],
                    &mut param_buf_info[p_idx],
                    &mut param_resources[p_idx],
                );
            }
            if call_bound_peer && call_bound_multicast {
                self.errors.push(Diagnostic::verify(
                    &c_subj,
                    "either Peer or Multicast buffers, never both in one call",
                    "mixed Peer and Multicast arguments",
                    "cannot mix BufferKind::Peer and BufferKind::Multicast in the same call",
                ));
            }
            for (target, label) in deferred_peer_targets {
                self.used_buffers.insert(target);
                if !direct_bound_bufs.contains(&target)
                    && let Some(tb) = self.graph.buf(target)
                {
                    let projected = match tb.kind {
                        BufferKind::Io(Access::In) | BufferKind::Weight { .. } => Access::In,
                        _ => Access::InOut,
                    };
                    summary
                        .resources
                        .push((ResourceKey::Buffer(target), projected, label));
                }
            }

            // Check call-site substituted op bounds (grids, locals, when coverage, offsets, GEMM, TMA)
            // and intra-call writable parameter aliasing.
            let param_touches = self.check_call_op_bounds(
                &c_subj,
                prog.kind,
                op_decl,
                &dim_bindings,
                &param_buf_info,
            );
            self.check_intra_call_aliasing(&c_subj, op_decl, &param_resources, &param_touches);

            // Detect multi-lane data races against all earlier calls.
            for (prev_idx, prev) in call_accesses.iter().enumerate() {
                if schedule.happens_before(prev_idx, call_idx) {
                    continue;
                }
                for (res_a, acc_a, label_a) in &prev.resources {
                    for (res_b, acc_b, _) in &summary.resources {
                        if res_a == res_b && (acc_a.is_write() || acc_b.is_write()) {
                            self.errors.push(Diagnostic::verify(
                                format!("{p_subj}.calls[{prev_idx},{call_idx}]"),
                                "happens-before ordering via same lane or `after` edge",
                                format!(
                                    "concurrent access on `{label_a}` (lane {} vs lane {})",
                                    prev.lane, summary.lane
                                ),
                                "unordered multi-lane data race on shared resource",
                            ));
                        }
                    }
                }
            }

            call_accesses.push(summary);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn check_call_arg<'b>(
        &mut self,
        subject: &str,
        pid: ProgramId,
        prog_kind: ProgramKind,
        call: &CallDecl,
        expected_kind: ParamKind,
        access: Access,
        arg: &'b CallArg,
        call_init: &CallInitContext<'_>,
        written_workspaces: &mut BTreeMap<BufId, WorkspaceInitState>,
        summary: &mut CallAccessSummary,
        out_dim: &mut Option<&'b DimExpr>,
        out_buf_info: &mut Option<ParamBufBinding>,
        out_resource: &mut Option<(ResourceKey, String)>,
    ) {
        match (expected_kind, arg) {
            (ParamKind::Buffer { dtype: exp_dt }, CallArg::Buffer { buf, byte_offset }) => {
                let Some(buf_decl) = self.graph.buf(*buf) else {
                    self.errors.push(Diagnostic::verify(
                        subject,
                        format!("BufId in 0..{}", self.graph.buffers.len()),
                        buf.to_string(),
                        "call argument references undeclared BufId",
                    ));
                    return;
                };
                self.used_buffers.insert(*buf);

                if buf_decl.dtype != exp_dt {
                    self.errors.push(Diagnostic::verify(
                        format!("{subject}.dtype"),
                        format!("{exp_dt:?}"),
                        format!("{:?}", buf_decl.dtype),
                        "buffer dtype does not match op parameter dtype",
                    ));
                }

                if matches!(prog_kind, ProgramKind::Init) && !byte_offset.has_no_runtime_vars() {
                    self.errors.push(Diagnostic::verify(
                        format!("{subject}.byte_offset"),
                        "constant or rank-only DimExpr in Init program",
                        "dynamic expr",
                        "Init programs cannot use runtime vars in byte_offset",
                    ));
                }
                let max_off = self.check_graph_expr(&format!("{subject}.byte_offset"), byte_offset);
                let min_off = min_dim_bound(byte_offset, &self.graph.vars, &self.graph.groups).ok();
                if let (Some(min_o), Some(max_o)) = (min_off, max_off) {
                    *out_buf_info = Some(ParamBufBinding {
                        buf: *buf,
                        min_off: min_o,
                        max_off: max_o,
                    });
                }
                if let (Some(off), Some(&cap)) = (max_off, self.buffer_max_bytes.get(buf))
                    && off >= cap
                {
                    self.errors.push(Diagnostic::verify(
                        format!("{subject}.byte_offset"),
                        format!("< buffer max size {cap}"),
                        format!("{off}"),
                        "call byte_offset reaches or exceeds buffer capacity",
                    ));
                }

                self.check_buffer_access_rules(
                    subject,
                    pid,
                    prog_kind,
                    call.lane,
                    *buf,
                    buf_decl,
                    access,
                    call_init,
                    written_workspaces,
                );
                let label = format!("buffer `{}`", buf_decl.name);
                *out_resource = Some((ResourceKey::Buffer(*buf), label.clone()));
                summary
                    .resources
                    .push((ResourceKey::Buffer(*buf), access, label));
                if let BufferKind::Multicast { target, .. } = buf_decl.kind {
                    self.used_buffers.insert(target);
                    if let Some(tb) = self.graph.buf(target) {
                        summary.resources.push((
                            ResourceKey::Buffer(target),
                            access,
                            format!("buffer `{}`", tb.name),
                        ));
                    }
                }
            }
            (ParamKind::State, CallArg::State { state, byte_offset }) => {
                let Some(st_decl) = self.graph.state(*state) else {
                    self.errors.push(Diagnostic::verify(
                        subject,
                        format!("StateId in 0..{}", self.graph.states.len()),
                        state.to_string(),
                        "call argument references undeclared StateId",
                    ));
                    return;
                };
                self.used_states.insert(*state);
                if matches!(prog_kind, ProgramKind::Init) && !byte_offset.has_no_runtime_vars() {
                    self.errors.push(Diagnostic::verify(
                        format!("{subject}.byte_offset"),
                        "constant or rank-only DimExpr in Init program",
                        "dynamic expr",
                        "Init programs cannot use runtime vars in state byte_offset",
                    ));
                }
                let _ = self.check_graph_expr(&format!("{subject}.byte_offset"), byte_offset);
                if matches!(prog_kind, ProgramKind::Step { .. }) && access.is_write() {
                    self.per_step_has_observable_write.insert(pid, true);
                }
                let label = format!("state `{}`", st_decl.name);
                *out_resource = Some((ResourceKey::State(*state), label.clone()));
                summary
                    .resources
                    .push((ResourceKey::State(*state), access, label));
            }
            (ParamKind::Dim, CallArg::Dim(expr)) => {
                if matches!(prog_kind, ProgramKind::Init) && !expr.has_no_runtime_vars() {
                    self.errors.push(Diagnostic::verify(
                        subject,
                        "constant or rank-only DimExpr in Init program",
                        "dynamic expr",
                        "Init programs cannot bind runtime vars to Dim parameters",
                    ));
                }
                let _ = self.check_graph_expr(subject, expr);
                *out_dim = Some(expr);
            }
            (ParamKind::Const { dtype: exp_dt }, CallArg::Const(val)) => {
                if val.dtype() != exp_dt {
                    self.errors.push(Diagnostic::verify(
                        subject,
                        format!("ScalarConst of dtype {exp_dt:?}"),
                        format!("{:?}", val.dtype()),
                        "constant scalar argument dtype does not match op parameter",
                    ));
                }
            }
            (expected, actual) => {
                self.errors.push(Diagnostic::verify(
                    subject,
                    format!("{expected:?}"),
                    format!("{actual:?}"),
                    "call argument kind does not match op parameter kind",
                ));
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn check_buffer_access_rules(
        &mut self,
        subject: &str,
        pid: ProgramId,
        prog_kind: ProgramKind,
        lane: u32,
        buf_id: BufId,
        buf: &BufferDecl,
        access: Access,
        call_init: &CallInitContext<'_>,
        written_workspaces: &mut BTreeMap<BufId, WorkspaceInitState>,
    ) {
        match prog_kind {
            ProgramKind::Init => match buf.kind {
                BufferKind::Staging => {
                    if access.is_write() {
                        self.errors.push(Diagnostic::verify(
                            subject,
                            "read-only access on Staging buffer",
                            format!("{access:?}"),
                            "Staging buffer is read-only inside Init programs",
                        ));
                    }
                }
                BufferKind::Weight { origin } => {
                    if access.is_write() {
                        if origin != WeightOrigin::Derived {
                            self.errors.push(Diagnostic::verify(
                                subject,
                                "read-only access on externally loaded Weight buffer",
                                format!("{access:?}"),
                                "External and HostMapped Weight buffers cannot be overwritten in Init",
                            ));
                        } else {
                            self.init_written_weights.insert(buf_id);
                        }
                    }
                }
                BufferKind::Carry => {
                    if access.is_write() {
                        self.written_carry_buffers.insert(buf_id);
                    }
                }
                BufferKind::Peer { .. } => {
                    if access.is_write() {
                        self.errors.push(Diagnostic::verify(
                            subject,
                            "read-only access on Peer table",
                            format!("{access:?}"),
                            "Peer table buffer is read-only",
                        ));
                    }
                    if lane != 0 {
                        self.errors.push(Diagnostic::verify(
                            subject,
                            "lane 0",
                            format!("lane {lane}"),
                            "Peer table access is restricted to lane 0",
                        ));
                    }
                }
                BufferKind::Multicast { target, .. } => {
                    if lane != 0 {
                        self.errors.push(Diagnostic::verify(
                            subject,
                            "lane 0",
                            format!("lane {lane}"),
                            "Multicast buffer access is restricted to lane 0",
                        ));
                    }
                    if let Some(target_buf) = self.graph.buf(target) {
                        self.check_buffer_access_rules(
                            subject,
                            pid,
                            prog_kind,
                            lane,
                            target,
                            target_buf,
                            access,
                            call_init,
                            written_workspaces,
                        );
                    }
                }
                BufferKind::Workspace => {
                    if access.is_read()
                        && !workspace_is_readable(written_workspaces.get(&buf_id), call_init)
                    {
                        self.errors.push(Diagnostic::verify(
                            subject,
                            "Workspace written before read",
                            format!("read of unwritten `{}`", buf.name),
                            "Workspace buffer read before any write in Init program",
                        ));
                    }
                    if access.is_write() {
                        record_workspace_write(written_workspaces, buf_id, call_init);
                    }
                }
                BufferKind::Io(_) => {
                    self.errors.push(Diagnostic::verify(
                        subject,
                        "Weight, Staging, Carry, Workspace, or Peer buffer in Init",
                        format!("Io buffer `{}`", buf.name),
                        "Init programs cannot access per-step Io buffers",
                    ));
                }
            },
            ProgramKind::Step { .. } => match buf.kind {
                BufferKind::Io(Access::In) => {
                    if access.is_write() {
                        self.errors.push(Diagnostic::verify(
                            subject,
                            "read-only access on Io(In) buffer",
                            format!("{access:?}"),
                            "cannot write to read-only Io(In) buffer",
                        ));
                    }
                }
                BufferKind::Io(Access::Out) => {
                    if access.is_read()
                        && !matches!(
                            written_workspaces.get(&buf_id),
                            Some(WorkspaceInitState::Unconditional)
                        )
                    {
                        self.errors.push(Diagnostic::verify(
                            subject,
                            "write-only (or unconditionally written-before-read) access on Io(Out) buffer",
                            format!("{access:?}"),
                            "cannot read unwritten Io(Out) buffer in Step",
                        ));
                    }
                    if access.is_write() {
                        if matches!(
                            call_init.write_state,
                            Some(WorkspaceInitState::Unconditional)
                        ) {
                            written_workspaces.insert(buf_id, WorkspaceInitState::Unconditional);
                            self.step_written_buffers.insert(buf_id);
                            self.per_step_has_observable_write.insert(pid, true);
                        } else {
                            self.errors.push(Diagnostic::verify(
                                subject,
                                "unconditional write to Io(Out) buffer",
                                format!("conditional write to `{}`", buf.name),
                                "Io(Out) buffer cannot be written solely inside a zero-skippable `when` op",
                            ));
                        }
                    }
                }
                BufferKind::Io(Access::InOut) => {
                    if access.is_write() {
                        self.step_written_buffers.insert(buf_id);
                        self.per_step_has_observable_write.insert(pid, true);
                    }
                }
                BufferKind::Weight { .. } => {
                    if access.is_write() {
                        self.errors.push(Diagnostic::verify(
                            subject,
                            "read-only access on Weight in Step",
                            format!("{access:?}"),
                            "Step programs cannot write to Weight buffers",
                        ));
                    }
                }
                BufferKind::Staging => {
                    self.errors.push(Diagnostic::verify(
                        subject,
                        "Staging used only in Init",
                        format!("Staging `{}` in Step", buf.name),
                        "Staging buffers are freed after Init and cannot be accessed in Step",
                    ));
                }
                BufferKind::Workspace => {
                    if access.is_read()
                        && !workspace_is_readable(written_workspaces.get(&buf_id), call_init)
                    {
                        self.errors.push(Diagnostic::verify(
                            subject,
                            "Workspace written before read (under matching or unconditional guard)",
                            format!("read of unwritten `{}`", buf.name),
                            "Workspace buffer read before matching write in Step program",
                        ));
                    }
                    if access.is_write() {
                        record_workspace_write(written_workspaces, buf_id, call_init);
                    }
                }
                BufferKind::Carry => {
                    if access.is_write() {
                        self.written_carry_buffers.insert(buf_id);
                        self.per_step_has_observable_write.insert(pid, true);
                    }
                }
                BufferKind::Peer { .. } => {
                    if access.is_write() {
                        self.errors.push(Diagnostic::verify(
                            subject,
                            "read-only access on Peer table",
                            format!("{access:?}"),
                            "Peer table buffer is read-only",
                        ));
                    }
                    if lane != 0 {
                        self.errors.push(Diagnostic::verify(
                            subject,
                            "lane 0",
                            format!("lane {lane}"),
                            "Peer table access is restricted to lane 0",
                        ));
                    }
                }
                BufferKind::Multicast { target, .. } => {
                    if lane != 0 {
                        self.errors.push(Diagnostic::verify(
                            subject,
                            "lane 0",
                            format!("lane {lane}"),
                            "Multicast buffer access is restricted to lane 0",
                        ));
                    }
                    if let Some(target_buf) = self.graph.buf(target) {
                        self.check_buffer_access_rules(
                            subject,
                            pid,
                            prog_kind,
                            lane,
                            target,
                            target_buf,
                            access,
                            call_init,
                            written_workspaces,
                        );
                    }
                }
            },
        }
    }

    fn check_call_op_bounds(
        &mut self,
        c_subj: &str,
        prog_kind: ProgramKind,
        op: &OpDecl,
        dim_bindings: &[Option<&DimExpr>],
        param_buf_info: &[Option<ParamBufBinding>],
    ) -> Vec<ParamTouchSummary> {
        let mut param_touches: Vec<ParamTouchSummary> = (0..op.params.len())
            .map(|_| ParamTouchSummary::default())
            .collect();

        // Compute static upper bounds for each op-local temp at this call site.
        let mut local_max_bytes: Vec<Option<u64>> = Vec::with_capacity(op.locals.len());
        for (l_idx, local) in op.locals.iter().enumerate() {
            let total_expr = DimExpr::product(&local.shape);
            let sub = substitute_dim_params(&total_expr, dim_bindings)
                .ok()
                .and_then(|e| {
                    if matches!(prog_kind, ProgramKind::Init) && !e.has_no_runtime_vars() {
                        None
                    } else {
                        max_dim_bound_with_groups(&e, &self.graph.vars, &self.graph.groups).ok()
                    }
                })
                .and_then(|elems| local.dtype.bytes_for_elements(elems));
            if sub == Some(0) {
                self.errors.push(Diagnostic::verify(
                    format!("{c_subj}.locals[{l_idx}]"),
                    ">= 1 byte",
                    "0 bytes",
                    "op local temp evaluates to 0 bytes at call site",
                ));
            }
            local_max_bytes.push(sub);
        }

        // Check `when` coverage and rank-invariance against the call-site Dim parameter.
        let mut when_ranges: Vec<(u64, u64)> = Vec::new();
        let mut when_param = None;
        for spec in &op.launches {
            if let Some(w) = spec.when {
                when_param = Some(w.param);
                if w.min >= 1 && w.min <= w.max {
                    when_ranges.push((w.min, w.max));
                }
            }
        }
        if let Some(p_idx) = when_param
            && let Some(Some(bound_expr)) = dim_bindings.get(p_idx.index())
        {
            if bound_expr.contains_rank() {
                self.errors.push(Diagnostic::verify(
                    format!("{c_subj}.when"),
                    "rank-invariant DimExpr (no DimExpr::Rank)",
                    format!("{bound_expr:?}"),
                    "when-tiled switch parameter must not depend on DimExpr::Rank",
                ));
            }
            if let Ok(p_max) =
                max_dim_bound_with_groups(bound_expr, &self.graph.vars, &self.graph.groups)
                && !when_ranges.is_empty()
            {
                when_ranges.sort_unstable();
                when_ranges.dedup();
                let mut covered_up_to = 0u64;
                for (lo, hi) in when_ranges {
                    if lo > covered_up_to + 1 {
                        self.errors.push(Diagnostic::verify(
                            format!("{c_subj}.when"),
                            format!("contiguous coverage of 1..={p_max}"),
                            format!("gap at {}..={}", covered_up_to + 1, lo - 1),
                            "when-tiled launches leave a gap within call-site Dim range",
                        ));
                        break;
                    }
                    covered_up_to = covered_up_to.max(hi);
                }
                if covered_up_to < p_max {
                    self.errors.push(Diagnostic::verify(
                        format!("{c_subj}.when"),
                        format!("coverage up to {p_max}"),
                        format!("covered only up to {covered_up_to}"),
                        "when-tiled launches do not cover full call-site Dim upper bound",
                    ));
                }
            }
        }

        // Check each launch action's substituted grid, scalar bounds, offsets, GEMM, TMA, and comms.
        for (l_idx, spec) in op.launches.iter().enumerate() {
            let l_subj = format!("{c_subj}.launches[{l_idx}]");
            let bounds_ctx = CallBoundsCtx {
                op,
                dim_bindings,
                param_buf_info,
                local_max_bytes: &local_max_bytes,
                when: spec.when,
            };
            match &spec.action {
                LaunchAction::Kernel { .. } => {
                    self.check_kernel_launch_bounds(
                        &l_subj,
                        &spec.action,
                        bounds_ctx,
                        &mut param_touches,
                    );
                }
                LaunchAction::Gemm { .. } => {
                    self.check_gemm_launch_bounds(
                        &l_subj,
                        &spec.action,
                        bounds_ctx,
                        &mut param_touches,
                    );
                }
                LaunchAction::Collective { .. } => {
                    self.check_collective_launch_bounds(
                        &l_subj,
                        &spec.action,
                        bounds_ctx,
                        &mut param_touches,
                    );
                }
                LaunchAction::Send { src, count, .. } => {
                    self.check_p2p_launch_bounds(
                        &format!("{l_subj}.src"),
                        src,
                        count,
                        bounds_ctx,
                        &mut param_touches,
                    );
                }
                LaunchAction::Recv { dst, count, .. } => {
                    self.check_p2p_launch_bounds(
                        &format!("{l_subj}.dst"),
                        dst,
                        count,
                        bounds_ctx,
                        &mut param_touches,
                    );
                }
            }
        }
        param_touches
    }

    fn check_kernel_launch_bounds(
        &mut self,
        l_subj: &str,
        action: &LaunchAction,
        bounds_ctx: CallBoundsCtx<'_>,
        param_touches: &mut [ParamTouchSummary],
    ) {
        let LaunchAction::Kernel {
            grid,
            shared_mem,
            args,
            ..
        } = action
        else {
            return;
        };
        let limits = [MAX_GRID_DIM_X, MAX_GRID_DIM_YZ, MAX_GRID_DIM_YZ];
        for (axis, g_expr) in grid.iter().enumerate() {
            if let Ok(sub) = substitute_dim_params(g_expr, bounds_ctx.dim_bindings) {
                if let Ok(max_g) =
                    max_dim_bound_with_groups(&sub, &self.graph.vars, &self.graph.groups)
                    && max_g > limits[axis]
                {
                    self.errors.push(Diagnostic::verify(
                        format!("{l_subj}.grid[{axis}]"),
                        format!("<= {}", limits[axis]),
                        max_g.to_string(),
                        "grid dimension upper bound exceeds CUDA hardware limit",
                    ));
                }
                if let Ok(min_g) = self.eval_launch_min_bound(g_expr, bounds_ctx)
                    && min_g == 0
                {
                    self.errors.push(Diagnostic::verify(
                        format!("{l_subj}.grid[{axis}]"),
                        ">= 1",
                        "0",
                        "grid dimension lower bound can evaluate to 0",
                    ));
                }
            }
        }
        if let Ok(sub) = substitute_dim_params(shared_mem, bounds_ctx.dim_bindings)
            && let Err(err) = max_dim_bound_with_groups(&sub, &self.graph.vars, &self.graph.groups)
        {
            self.errors.push(Diagnostic::verify(
                format!("{l_subj}.shared_mem"),
                "bounded u64 shared memory size",
                err.to_string(),
                "shared memory expression overflows at call site",
            ));
        }
        let mut kernel_uses = Vec::new();
        for (a_idx, arg) in args.iter().enumerate() {
            let arg_label = format!("args[{a_idx}]");
            self.check_call_kernel_arg(
                l_subj,
                &arg_label,
                arg,
                bounds_ctx,
                param_touches,
                &mut kernel_uses,
            );
        }
        self.check_kernel_launch_aliasing(l_subj, &kernel_uses);
    }

    fn check_gemm_launch_bounds(
        &mut self,
        l_subj: &str,
        action: &LaunchAction,
        bounds_ctx: CallBoundsCtx<'_>,
        param_touches: &mut [ParamTouchSummary],
    ) {
        let LaunchAction::Gemm {
            a,
            b,
            d,
            m,
            n,
            k,
            scale_a,
            scale_b,
            ..
        } = action
        else {
            return;
        };
        self.reject_host_mapped_resource(&format!("{l_subj}.a"), a.resource, "Gemm", bounds_ctx);
        self.reject_host_mapped_resource(&format!("{l_subj}.b"), b.resource, "Gemm", bounds_ctx);
        self.reject_host_mapped_resource(&format!("{l_subj}.d"), d.resource, "Gemm", bounds_ctx);
        if let Some(sl) = scale_a.as_ref() {
            self.reject_host_mapped_resource(
                &format!("{l_subj}.scale_a"),
                sl.resource,
                "Gemm",
                bounds_ctx,
            );
        }
        if let Some(sl) = scale_b.as_ref() {
            self.reject_host_mapped_resource(
                &format!("{l_subj}.scale_b"),
                sl.resource,
                "Gemm",
                bounds_ctx,
            );
        }
        let eval_max = |expr: &DimExpr| {
            substitute_dim_params(expr, bounds_ctx.dim_bindings)
                .ok()
                .and_then(|e| {
                    max_dim_bound_with_groups(&e, &self.graph.vars, &self.graph.groups).ok()
                })
        };
        let a_dt = resource_dtype(bounds_ctx.op, a.resource);
        let b_dt = resource_dtype(bounds_ctx.op, b.resource);
        let d_dt = resource_dtype(bounds_ctx.op, d.resource);
        let is_fp8 = matches!(a_dt, Some(DType::FP8E4M3 | DType::FP8E5M2))
            || matches!(b_dt, Some(DType::FP8E4M3 | DType::FP8E5M2));
        if is_fp8 {
            if !k.is_const()
                && let Ok(sub_k) = substitute_dim_params(k, bounds_ctx.dim_bindings)
                && sub_k.is_const()
                && let Ok(kv) = crate::ir::eval_dim_vars(&sub_k, &[])
                && !kv.is_multiple_of(16)
            {
                self.errors.push(Diagnostic::verify(
                    format!("{l_subj}.k"),
                    "FP8 GEMM K divisible by 16",
                    kv.to_string(),
                    "FP8 cuBLASLt GEMM requires K divisible by 16 at call site",
                ));
            }
            if !n.is_const()
                && let Ok(sub_n) = substitute_dim_params(n, bounds_ctx.dim_bindings)
                && sub_n.is_const()
                && let Some(dd) = d_dt
                && let Ok(nv) = crate::ir::eval_dim_vars(&sub_n, &[])
                && let Some(row_bytes) = dd.bytes_for_elements(nv)
                && !row_bytes.is_multiple_of(16)
            {
                self.errors.push(Diagnostic::verify(
                    format!("{l_subj}.n"),
                    "FP8 GEMM N * sizeof(D) divisible by 16 bytes",
                    format!("n={nv} ({row_bytes} bytes)"),
                    "FP8 cuBLASLt GEMM requires 16-byte aligned output row stride at call site",
                ));
            }
        }
        for (dim_label, dim_expr) in [("m", m), ("n", n), ("k", k)] {
            if let Ok(min_d) = self.eval_launch_min_bound(dim_expr, bounds_ctx)
                && min_d == 0
            {
                self.errors.push(Diagnostic::verify(
                    format!("{l_subj}.{dim_label}"),
                    ">= 1",
                    "0",
                    "GEMM dimension lower bound can evaluate to 0",
                ));
            }
        }
        let (m_max, n_max, k_max) = (eval_max(m), eval_max(n), eval_max(k));
        let mut a_bytes = None;
        let mut b_bytes = None;
        let mut d_bytes = None;
        if let (Some(mv), Some(nv), Some(kv)) = (m_max, n_max, k_max) {
            if mv == 0 || nv == 0 || kv == 0 {
                self.errors.push(Diagnostic::verify(
                    l_subj,
                    "positive GEMM dimensions m, n, k",
                    format!("m={mv}, n={nv}, k={kv}"),
                    "GEMM dimensions must be positive",
                ));
            } else {
                a_bytes = resource_dtype(bounds_ctx.op, a.resource)
                    .and_then(|dt| mv.checked_mul(kv).and_then(|c| dt.bytes_for_elements(c)));
                b_bytes = resource_dtype(bounds_ctx.op, b.resource)
                    .and_then(|dt| kv.checked_mul(nv).and_then(|c| dt.bytes_for_elements(c)));
                d_bytes = resource_dtype(bounds_ctx.op, d.resource)
                    .and_then(|dt| mv.checked_mul(nv).and_then(|c| dt.bytes_for_elements(c)));
            }
            if let Some(bytes) = a_bytes {
                self.check_slice_footprint(&format!("{l_subj}.a"), a, bytes, bounds_ctx);
            }
            if let Some(bytes) = b_bytes {
                self.check_slice_footprint(&format!("{l_subj}.b"), b, bytes, bounds_ctx);
            }
            if let Some(bytes) = d_bytes {
                self.check_slice_footprint(&format!("{l_subj}.d"), d, bytes, bounds_ctx);
            }
        }
        for (label, scale) in [("scale_a", scale_a.as_ref()), ("scale_b", scale_b.as_ref())] {
            if let Some(sl) = scale {
                self.check_slice_footprint(&format!("{l_subj}.{label}"), sl, 4, bounds_ctx);
                let s_iv = slice_launch_interval(
                    sl,
                    4,
                    bounds_ctx.dim_bindings,
                    &self.graph.vars,
                    &self.graph.groups,
                );
                record_exact_slice_touch(sl, s_iv, bounds_ctx.param_buf_info, param_touches);
            }
        }
        let a_iv = a_bytes.and_then(|bytes| {
            slice_launch_interval(
                a,
                bytes,
                bounds_ctx.dim_bindings,
                &self.graph.vars,
                &self.graph.groups,
            )
        });
        let b_iv = b_bytes.and_then(|bytes| {
            slice_launch_interval(
                b,
                bytes,
                bounds_ctx.dim_bindings,
                &self.graph.vars,
                &self.graph.groups,
            )
        });
        let d_iv = d_bytes.and_then(|bytes| {
            slice_launch_interval(
                d,
                bytes,
                bounds_ctx.dim_bindings,
                &self.graph.vars,
                &self.graph.groups,
            )
        });
        record_exact_slice_touch(a, a_iv, bounds_ctx.param_buf_info, param_touches);
        record_exact_slice_touch(b, b_iv, bounds_ctx.param_buf_info, param_touches);
        record_exact_slice_touch(d, d_iv, bounds_ctx.param_buf_info, param_touches);
        if d.resource == a.resource
            && !matches!((a_iv, d_iv), (Some(ar), Some(dr)) if intervals_disjoint(ar, dr))
        {
            self.errors.push(Diagnostic::verify(
                format!("{l_subj}.d"),
                "byte interval disjoint from GEMM input `a`",
                format!("a={a_iv:?}, d={d_iv:?} on {:?}", d.resource),
                "GEMM output `d` aliases input `a` on the same resource",
            ));
        }
        if d.resource == b.resource
            && !matches!((b_iv, d_iv), (Some(br), Some(dr)) if intervals_disjoint(br, dr))
        {
            self.errors.push(Diagnostic::verify(
                format!("{l_subj}.d"),
                "byte interval disjoint from GEMM input `b`",
                format!("b={b_iv:?}, d={d_iv:?} on {:?}", d.resource),
                "GEMM output `d` aliases input `b` on the same resource",
            ));
        }
    }

    fn check_collective_launch_bounds(
        &mut self,
        l_subj: &str,
        action: &LaunchAction,
        bounds_ctx: CallBoundsCtx<'_>,
        param_touches: &mut [ParamTouchSummary],
    ) {
        let LaunchAction::Collective {
            op: coll_op,
            group,
            src,
            dst,
            count,
        } = action
        else {
            return;
        };
        self.reject_host_mapped_resource(
            &format!("{l_subj}.src"),
            src.resource,
            "Collective",
            bounds_ctx,
        );
        self.reject_host_mapped_resource(
            &format!("{l_subj}.dst"),
            dst.resource,
            "Collective",
            bounds_ctx,
        );
        let group_size = self
            .graph
            .group(*group)
            .map_or(1u64, |g| u64::from(g.size.max(1)));
        if let Ok(min_c) = self.eval_launch_min_bound(count, bounds_ctx)
            && min_c == 0
        {
            self.errors.push(Diagnostic::verify(
                format!("{l_subj}.count"),
                ">= 1",
                "0",
                "collective element count lower bound can evaluate to 0",
            ));
        }
        let c_max = substitute_dim_params(count, bounds_ctx.dim_bindings)
            .ok()
            .and_then(|sub| {
                max_dim_bound_with_groups(&sub, &self.graph.vars, &self.graph.groups).ok()
            });
        let (src_elems, dst_elems, require_disjoint) = match *coll_op {
            CollectiveOp::AllReduce | CollectiveOp::Broadcast { .. } => (c_max, c_max, false),
            CollectiveOp::RingSendRecv { .. } => (c_max, c_max, true),
            CollectiveOp::AllGather => (c_max, c_max.and_then(|c| c.checked_mul(group_size)), true),
            CollectiveOp::ReduceScatter => {
                (c_max.and_then(|c| c.checked_mul(group_size)), c_max, true)
            }
            CollectiveOp::AllToAll => (
                c_max.and_then(|c| c.checked_mul(group_size)),
                c_max.and_then(|c| c.checked_mul(group_size)),
                true,
            ),
        };
        let src_bytes = src_elems.filter(|&c| c > 0).and_then(|c| {
            resource_dtype(bounds_ctx.op, src.resource).and_then(|dt| dt.bytes_for_elements(c))
        });
        let dst_bytes = dst_elems.filter(|&c| c > 0).and_then(|c| {
            resource_dtype(bounds_ctx.op, dst.resource).and_then(|dt| dt.bytes_for_elements(c))
        });
        if let Some(bytes) = src_bytes {
            self.check_slice_footprint(&format!("{l_subj}.src"), src, bytes, bounds_ctx);
        }
        if let Some(bytes) = dst_bytes {
            self.check_slice_footprint(&format!("{l_subj}.dst"), dst, bytes, bounds_ctx);
        }
        let src_iv = src_bytes.and_then(|bytes| {
            slice_launch_interval(
                src,
                bytes,
                bounds_ctx.dim_bindings,
                &self.graph.vars,
                &self.graph.groups,
            )
        });
        let dst_iv = dst_bytes.and_then(|bytes| {
            slice_launch_interval(
                dst,
                bytes,
                bounds_ctx.dim_bindings,
                &self.graph.vars,
                &self.graph.groups,
            )
        });
        record_exact_slice_touch(src, src_iv, bounds_ctx.param_buf_info, param_touches);
        record_exact_slice_touch(dst, dst_iv, bounds_ctx.param_buf_info, param_touches);
        if require_disjoint
            && src.resource == dst.resource
            && !matches!((src_iv, dst_iv), (Some(sr), Some(dr)) if intervals_disjoint(sr, dr))
        {
            self.errors.push(Diagnostic::verify(
                format!("{l_subj}.dst"),
                "byte interval disjoint from collective `src`",
                format!("src={src_iv:?}, dst={dst_iv:?} on {:?}", dst.resource),
                "collective op requires disjoint src and dst slices",
            ));
        }
    }

    fn check_p2p_launch_bounds(
        &mut self,
        subject: &str,
        slice: &ResourceSlice,
        count: &DimExpr,
        bounds_ctx: CallBoundsCtx<'_>,
        param_touches: &mut [ParamTouchSummary],
    ) {
        self.reject_host_mapped_resource(subject, slice.resource, "Send/Recv", bounds_ctx);
        if let Ok(min_c) = self.eval_launch_min_bound(count, bounds_ctx)
            && min_c == 0
        {
            self.errors.push(Diagnostic::verify(
                format!("{subject}.count"),
                ">= 1",
                "0",
                "P2P Send/Recv element count lower bound can evaluate to 0",
            ));
        }
        let c_max = substitute_dim_params(count, bounds_ctx.dim_bindings)
            .ok()
            .and_then(|sub| {
                max_dim_bound_with_groups(&sub, &self.graph.vars, &self.graph.groups).ok()
            });
        let req_bytes = c_max.filter(|&c| c > 0).and_then(|c| {
            resource_dtype(bounds_ctx.op, slice.resource).and_then(|dt| dt.bytes_for_elements(c))
        });
        if let Some(bytes) = req_bytes {
            self.check_slice_footprint(subject, slice, bytes, bounds_ctx);
        }
        let iv = req_bytes.and_then(|bytes| {
            slice_launch_interval(
                slice,
                bytes,
                bounds_ctx.dim_bindings,
                &self.graph.vars,
                &self.graph.groups,
            )
        });
        record_exact_slice_touch(slice, iv, bounds_ctx.param_buf_info, param_touches);
    }

    fn check_intra_call_aliasing(
        &mut self,
        c_subj: &str,
        op: &OpDecl,
        param_resources: &[Option<(ResourceKey, String)>],
        param_touches: &[ParamTouchSummary],
    ) {
        for i in 0..op.params.len() {
            let Some((res_i, ref label_i)) = param_resources[i] else {
                continue;
            };
            let acc_i = op.params[i].access;
            for j in (i + 1)..op.params.len() {
                let Some((res_j, _)) = param_resources[j] else {
                    continue;
                };
                if res_i != res_j {
                    continue;
                }
                let acc_j = op.params[j].access;
                if !acc_i.is_write() && !acc_j.is_write() {
                    continue;
                }
                match res_i {
                    ResourceKey::State(_) => {
                        self.errors.push(Diagnostic::verify(
                            format!("{c_subj}.args[{i},{j}]"),
                            "distinct state pools for writable call parameters",
                            format!(
                                "params `{}` ({acc_i:?}) and `{}` ({acc_j:?}) both bind {label_i}",
                                op.params[i].name, op.params[j].name
                            ),
                            "writable intra-call aliasing on persistent state pool",
                        ));
                    }
                    ResourceKey::Buffer(_) => {
                        if !params_provably_disjoint(&param_touches[i], &param_touches[j]) {
                            self.errors.push(Diagnostic::verify(
                                format!("{c_subj}.args[{i},{j}]"),
                                "distinct buffers or provably disjoint exact byte slices for writable call parameters",
                                format!(
                                    "params `{}` ({acc_i:?}) and `{}` ({acc_j:?}) both bind {label_i}",
                                    op.params[i].name, op.params[j].name
                                ),
                                "writable intra-call aliasing on shared buffer without provably disjoint exact footprints",
                            ));
                        }
                    }
                }
            }
        }
    }

    fn check_kernel_launch_aliasing(&mut self, l_subj: &str, kernel_uses: &[KernelResourceUse]) {
        for u in 0..kernel_uses.len() {
            for v in (u + 1)..kernel_uses.len() {
                if kernel_uses[u].resource != kernel_uses[v].resource {
                    continue;
                }
                if !kernel_uses[u].is_write && !kernel_uses[v].is_write {
                    continue;
                }
                let disjoint = match (kernel_uses[u].exact_interval, kernel_uses[v].exact_interval)
                {
                    (Some(a), Some(b)) => intervals_disjoint(a, b),
                    _ => false,
                };
                if !disjoint {
                    self.errors.push(Diagnostic::verify(
                        format!(
                            "{l_subj} ({}, {})",
                            kernel_uses[u].arg_label, kernel_uses[v].arg_label
                        ),
                        "distinct writable resource arguments or provably disjoint exact footprints",
                        format!(
                            "{} and {} both reference writable {:?}",
                            kernel_uses[u].arg_label,
                            kernel_uses[v].arg_label,
                            kernel_uses[u].resource
                        ),
                        "duplicate kernel launch pointer arguments alias writable resource",
                    ));
                }
            }
        }
    }

    fn check_call_kernel_arg(
        &mut self,
        l_subj: &str,
        arg_label: &str,
        arg: &KernelArg,
        bounds: CallBoundsCtx<'_>,
        param_touches: &mut [ParamTouchSummary],
        kernel_uses: &mut Vec<KernelResourceUse>,
    ) {
        let subject = format!("{l_subj}.{arg_label}");
        match arg {
            KernelArg::Slice(slice) => {
                self.check_slice_footprint(&subject, slice, 1, bounds);
                if let OpResource::Param(p_idx) = slice.resource
                    && let Some(summary) = param_touches.get_mut(p_idx.index())
                {
                    // Bare kernel pointer slices do not carry static lengths; fail closed.
                    summary.has_unknown_footprint = true;
                }
                kernel_uses.push(KernelResourceUse {
                    arg_label: arg_label.to_owned(),
                    resource: slice.resource,
                    is_write: op_resource_is_write(bounds.op, slice.resource),
                    exact_interval: None,
                });
            }
            KernelArg::Dim { expr, dtype } => {
                if let Ok(sub) = substitute_dim_params(expr, bounds.dim_bindings)
                    && let Ok(max_val) =
                        max_dim_bound_with_groups(&sub, &self.graph.vars, &self.graph.groups)
                    && let Some(max_int) = dtype.max_int_value()
                    && max_val > max_int
                {
                    self.errors.push(Diagnostic::verify(
                        subject,
                        format!("<= {max_int} (for {dtype:?})"),
                        max_val.to_string(),
                        "scalar dimension upper bound overflows target integer dtype",
                    ));
                }
            }
            KernelArg::Const(_) | KernelArg::ParamConst(_) => {}
            KernelArg::Pack(pack) => {
                for (f_idx, field) in pack.fields.iter().enumerate() {
                    let field_label = format!("{arg_label}.fields[{f_idx}]");
                    self.check_call_kernel_arg(
                        l_subj,
                        &field_label,
                        &field.value,
                        bounds,
                        param_touches,
                        kernel_uses,
                    );
                }
            }
            KernelArg::TensorMap(tm) => {
                self.reject_host_mapped_resource(&subject, tm.base, "TensorMap", bounds);
                let max_fp = self.check_call_tensormap_bounds(&subject, tm, bounds);
                let is_state = matches!(
                    tm.base,
                    OpResource::Param(p_idx)
                        if matches!(
                            bounds.op.params.get(p_idx.index()).map(|p| p.kind),
                            Some(ParamKind::State)
                        )
                );
                let exact_interval = if is_state {
                    None
                } else {
                    max_fp.filter(|&b| b > 0).map(|fp| ExactByteInterval {
                        min_start: 0,
                        max_end: fp,
                    })
                };
                if let OpResource::Param(p_idx) = tm.base
                    && let Some(summary) = param_touches.get_mut(p_idx.index())
                {
                    if let Some(fp) = max_fp.filter(|&b| b > 0)
                        && let Some(Some(binding)) = bounds.param_buf_info.get(p_idx.index())
                        && let Some(max_end) = binding.max_off.checked_add(fp)
                    {
                        summary.intervals.push(ExactByteInterval {
                            min_start: binding.min_off,
                            max_end,
                        });
                    } else {
                        summary.has_unknown_footprint = true;
                    }
                }
                kernel_uses.push(KernelResourceUse {
                    arg_label: arg_label.to_owned(),
                    resource: tm.base,
                    is_write: op_resource_is_write(bounds.op, tm.base),
                    exact_interval,
                });
            }
        }
    }

    fn check_slice_footprint(
        &mut self,
        subject: &str,
        slice: &ResourceSlice,
        required_bytes: u64,
        bounds: CallBoundsCtx<'_>,
    ) {
        let Some(launch_off) = substitute_dim_params(&slice.byte_offset, bounds.dim_bindings)
            .ok()
            .and_then(|e| max_dim_bound_with_groups(&e, &self.graph.vars, &self.graph.groups).ok())
        else {
            return;
        };

        match slice.resource {
            OpResource::Param(p_idx) => {
                if let Some(Some(binding)) = bounds.param_buf_info.get(p_idx.index())
                    && let Some(&cap) = self.buffer_max_bytes.get(&binding.buf)
                {
                    let end = binding
                        .max_off
                        .checked_add(launch_off)
                        .and_then(|o| o.checked_add(required_bytes));
                    if end.is_none_or(|e| e > cap) {
                        self.errors.push(Diagnostic::verify(
                            subject,
                            format!("end <= buffer capacity {cap} bytes"),
                            format!(
                                "offset {} + {} + {required_bytes}",
                                binding.max_off, launch_off
                            ),
                            "resource slice exceeds bound buffer capacity at call site",
                        ));
                    }
                }
            }
            OpResource::Local(l_idx) => {
                if let Some(Some(cap)) = bounds.local_max_bytes.get(l_idx.index()) {
                    let end = launch_off.checked_add(required_bytes);
                    if end.is_none_or(|e| e > *cap) {
                        self.errors.push(Diagnostic::verify(
                            subject,
                            format!("end <= local temp capacity {cap} bytes"),
                            format!("offset {launch_off} + {required_bytes}"),
                            "resource slice exceeds op-local temp capacity at call site",
                        ));
                    }
                }
            }
        }
    }

    fn check_call_tensormap_bounds(
        &mut self,
        subject: &str,
        tm: &TensorMapDecl,
        bounds: CallBoundsCtx<'_>,
    ) -> Option<u64> {
        if tm.dims.is_empty() || tm.strides.len() + 1 != tm.dims.len() {
            return None;
        }
        let mut max_dims = Vec::with_capacity(tm.dims.len());
        let mut bounds_ok = true;
        for (i, d_expr) in tm.dims.iter().enumerate() {
            let Ok(sub) = substitute_dim_params(d_expr, bounds.dim_bindings) else {
                bounds_ok = false;
                continue;
            };
            if let Ok(min_d) = self.eval_launch_min_bound(d_expr, bounds)
                && min_d == 0
            {
                bounds_ok = false;
                self.errors.push(Diagnostic::verify(
                    format!("{subject}.dims[{i}]"),
                    ">= 1",
                    "0",
                    "TensorMap dimension lower bound can evaluate to 0 at call site",
                ));
            }
            match max_dim_bound_with_groups(&sub, &self.graph.vars, &self.graph.groups) {
                Ok(max_d) if (1..=TMA_MAX_GLOBAL_DIM).contains(&max_d) => {
                    max_dims.push(max_d);
                }
                Ok(max_d) => {
                    bounds_ok = false;
                    self.errors.push(Diagnostic::verify(
                        format!("{subject}.dims[{i}]"),
                        format!("1..={TMA_MAX_GLOBAL_DIM}"),
                        max_d.to_string(),
                        "TensorMap dimension upper bound out of TMA range at call site",
                    ));
                }
                Err(_) => {
                    bounds_ok = false;
                }
            }
        }
        let mut max_strides = Vec::with_capacity(tm.strides.len());
        for (i, st_expr) in tm.strides.iter().enumerate() {
            let Ok(sub) = substitute_dim_params(st_expr, bounds.dim_bindings) else {
                bounds_ok = false;
                continue;
            };
            if let Ok(min_s) = self.eval_launch_min_bound(st_expr, bounds)
                && min_s == 0
            {
                bounds_ok = false;
                self.errors.push(Diagnostic::verify(
                    format!("{subject}.strides[{i}]"),
                    ">= 16",
                    "0",
                    "TensorMap stride lower bound can evaluate to 0 at call site",
                ));
            }
            match max_dim_bound_with_groups(&sub, &self.graph.vars, &self.graph.groups) {
                Ok(max_s) if (1..=TMA_MAX_GLOBAL_STRIDE).contains(&max_s) => {
                    max_strides.push(max_s);
                }
                Ok(max_s) => {
                    bounds_ok = false;
                    self.errors.push(Diagnostic::verify(
                        format!("{subject}.strides[{i}]"),
                        format!("16..={TMA_MAX_GLOBAL_STRIDE}"),
                        max_s.to_string(),
                        "TensorMap stride upper bound out of TMA range at call site",
                    ));
                }
                Err(_) => {
                    bounds_ok = false;
                }
            }
        }
        if !bounds_ok {
            return None;
        }
        let Some(footprint) =
            tensormap_footprint_bytes_from_values(tm.dtype, &max_dims, &max_strides)
        else {
            self.errors.push(Diagnostic::verify(
                subject,
                "computable TMA byte footprint fitting in u64",
                "overflow",
                "TensorMap byte footprint overflows u64 at call site",
            ));
            return None;
        };
        match tm.base {
            OpResource::Param(p_idx) => {
                if let Some(Some(binding)) = bounds.param_buf_info.get(p_idx.index())
                    && let Some(&cap) = self.buffer_max_bytes.get(&binding.buf)
                    && binding
                        .max_off
                        .checked_add(footprint)
                        .is_none_or(|end| end > cap)
                {
                    self.errors.push(Diagnostic::verify(
                        subject,
                        format!("TMA footprint <= buffer capacity {cap} bytes"),
                        format!("offset {} + footprint {footprint}", binding.max_off),
                        "TensorMap footprint exceeds bound buffer capacity",
                    ));
                }
            }
            OpResource::Local(l_idx) => {
                if let Some(Some(cap)) = bounds.local_max_bytes.get(l_idx.index())
                    && footprint > *cap
                {
                    self.errors.push(Diagnostic::verify(
                        subject,
                        format!("TMA footprint <= local temp capacity {cap} bytes"),
                        format!("footprint {footprint}"),
                        "TensorMap footprint exceeds op-local temp capacity",
                    ));
                }
            }
        }
        Some(footprint)
    }

    fn reject_host_mapped_resource(
        &mut self,
        subject: &str,
        resource: OpResource,
        context: &str,
        bounds: CallBoundsCtx<'_>,
    ) {
        if let OpResource::Param(p_idx) = resource
            && let Some(Some(binding)) = bounds.param_buf_info.get(p_idx.index())
            && let Some(buf) = self.graph.buf(binding.buf)
            && matches!(
                buf.kind,
                BufferKind::Weight {
                    origin: WeightOrigin::HostMapped
                }
            )
        {
            self.errors.push(Diagnostic::verify(
                subject,
                format!("device-resident buffer for {context}"),
                format!("HostMapped weight `{}`", buf.name),
                format!(
                    "HostMapped weight buffer `{}` cannot be passed to {context}; use scalar kernel pointer arguments instead",
                    buf.name
                ),
            ));
        }
    }

    fn compute_call_init_context<'b>(
        &self,
        op: &OpDecl,
        dim_bindings: &[Option<&'b DimExpr>],
    ) -> CallInitContext<'b> {
        if op.launches.is_empty() {
            return CallInitContext {
                read_guard: None,
                write_state: None,
            };
        }
        if op.launches.iter().any(|spec| spec.when.is_none()) {
            return CallInitContext {
                read_guard: None,
                write_state: Some(WorkspaceInitState::Unconditional),
            };
        }
        let mut common_expr: Option<&'b DimExpr> = None;
        let mut ranges: Vec<(u64, u64)> = Vec::with_capacity(op.launches.len());
        for spec in &op.launches {
            let Some(w) = spec.when else {
                return CallInitContext {
                    read_guard: None,
                    write_state: Some(WorkspaceInitState::Unconditional),
                };
            };
            if w.min == 0 || w.min > w.max {
                return CallInitContext {
                    read_guard: None,
                    write_state: None,
                };
            }
            let Some(bound) = dim_bindings.get(w.param.index()).copied().flatten() else {
                return CallInitContext {
                    read_guard: None,
                    write_state: None,
                };
            };
            match common_expr {
                None => common_expr = Some(bound),
                Some(prev) if prev != bound => {
                    return CallInitContext {
                        read_guard: None,
                        write_state: None,
                    };
                }
                Some(_) => {}
            }
            ranges.push((w.min, w.max));
        }
        let Some(bound_expr) = common_expr else {
            return CallInitContext {
                read_guard: None,
                write_state: None,
            };
        };
        ranges.sort_unstable();
        ranges.dedup();
        let mut covered_up_to = 0u64;
        let mut contiguous = true;
        for (lo, hi) in ranges {
            if lo > covered_up_to + 1 {
                contiguous = false;
                break;
            }
            covered_up_to = covered_up_to.max(hi);
        }
        let write_state = if contiguous
            && let Ok(p_max) =
                max_dim_bound_with_groups(bound_expr, &self.graph.vars, &self.graph.groups)
            && covered_up_to >= p_max
            && let Ok(p_min) = min_dim_bound(bound_expr, &self.graph.vars, &self.graph.groups)
        {
            if p_min >= 1 {
                Some(WorkspaceInitState::Unconditional)
            } else {
                Some(WorkspaceInitState::WhenPositive(bound_expr.clone()))
            }
        } else {
            None
        };
        CallInitContext {
            read_guard: Some(bound_expr),
            write_state,
        }
    }

    fn eval_launch_min_bound(
        &self,
        expr: &DimExpr,
        bounds: CallBoundsCtx<'_>,
    ) -> Result<u64, crate::ir::DimExprError> {
        let when_min_const;
        let mut min_bindings;
        let bindings_slice: &[Option<&DimExpr>] = if let Some(w) = bounds.when {
            when_min_const = DimExpr::Const(w.min);
            min_bindings = bounds.dim_bindings.to_vec();
            if let Some(slot) = min_bindings.get_mut(w.param.index()) {
                *slot = Some(&when_min_const);
            }
            &min_bindings
        } else {
            bounds.dim_bindings
        };
        let sub = substitute_dim_params(expr, bindings_slice)?;
        let var_override = bounds.when.and_then(|w| {
            match bounds.dim_bindings.get(w.param.index()).copied().flatten() {
                Some(DimExpr::Var(v)) => Some((*v, w.min)),
                _ => None,
            }
        });
        if let Some(ov) = var_override {
            min_dim_bound_with_overrides(&sub, &self.graph.vars, &self.graph.groups, &[ov])
        } else {
            min_dim_bound(&sub, &self.graph.vars, &self.graph.groups)
        }
    }
}

fn workspace_is_readable(
    state: Option<&WorkspaceInitState>,
    call_init: &CallInitContext<'_>,
) -> bool {
    match state {
        Some(WorkspaceInitState::Unconditional) => true,
        Some(WorkspaceInitState::WhenPositive(prev)) => call_init.read_guard == Some(prev),
        None => false,
    }
}

fn record_workspace_write(
    written: &mut BTreeMap<BufId, WorkspaceInitState>,
    buf_id: BufId,
    call_init: &CallInitContext<'_>,
) {
    match &call_init.write_state {
        Some(WorkspaceInitState::Unconditional) => {
            written.insert(buf_id, WorkspaceInitState::Unconditional);
        }
        Some(WorkspaceInitState::WhenPositive(expr)) => {
            written
                .entry(buf_id)
                .or_insert_with(|| WorkspaceInitState::WhenPositive(expr.clone()));
        }
        None => {}
    }
}

fn intervals_disjoint(a: ExactByteInterval, b: ExactByteInterval) -> bool {
    a.max_end <= b.min_start || b.max_end <= a.min_start
}

fn params_provably_disjoint(a: &ParamTouchSummary, b: &ParamTouchSummary) -> bool {
    if a.has_unknown_footprint
        || b.has_unknown_footprint
        || a.intervals.is_empty()
        || b.intervals.is_empty()
    {
        return false;
    }
    for &iv_a in &a.intervals {
        for &iv_b in &b.intervals {
            if !intervals_disjoint(iv_a, iv_b) {
                return false;
            }
        }
    }
    true
}

fn slice_launch_interval(
    slice: &ResourceSlice,
    required_bytes: u64,
    dim_bindings: &[Option<&DimExpr>],
    vars: &[VarDecl],
    groups: &[GroupDecl],
) -> Option<ExactByteInterval> {
    if required_bytes == 0 {
        return None;
    }
    let sub = substitute_dim_params(&slice.byte_offset, dim_bindings).ok()?;
    let min_off = min_dim_bound(&sub, vars, groups).ok()?;
    let max_off = max_dim_bound_with_groups(&sub, vars, groups).ok()?;
    let max_end = max_off.checked_add(required_bytes)?;
    Some(ExactByteInterval {
        min_start: min_off,
        max_end,
    })
}

fn record_exact_slice_touch(
    slice: &ResourceSlice,
    launch_iv: Option<ExactByteInterval>,
    param_buf_info: &[Option<ParamBufBinding>],
    param_touches: &mut [ParamTouchSummary],
) {
    let OpResource::Param(p_idx) = slice.resource else {
        return;
    };
    let Some(summary) = param_touches.get_mut(p_idx.index()) else {
        return;
    };
    if let Some(iv) = launch_iv
        && let Some(Some(binding)) = param_buf_info.get(p_idx.index())
        && let Some(min_start) = binding.min_off.checked_add(iv.min_start)
        && let Some(max_end) = binding.max_off.checked_add(iv.max_end)
    {
        summary
            .intervals
            .push(ExactByteInterval { min_start, max_end });
    } else {
        summary.has_unknown_footprint = true;
    }
}

fn op_resource_is_write(op: &OpDecl, res: OpResource) -> bool {
    match res {
        OpResource::Param(p_idx) => op
            .params
            .get(p_idx.index())
            .is_some_and(|p| p.access.is_write()),
        OpResource::Local(_) => true,
    }
}

fn resource_dtype(op: &OpDecl, res: OpResource) -> Option<DType> {
    match res {
        OpResource::Param(p_idx) => match op.params.get(p_idx.index())?.kind {
            ParamKind::Buffer { dtype } => Some(dtype),
            _ => None,
        },
        OpResource::Local(l_idx) => Some(op.locals.get(l_idx.index())?.dtype),
    }
}
