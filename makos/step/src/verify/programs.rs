//! Static verification for `ProgramDecl` calls, phase access rules, multi-lane data-race
//! detection (via shared `ScheduleAnalysis`), and call-site substituted bounds checking.

use std::collections::BTreeSet;

use crate::ir::{
    Access, BufId, BufferDecl, BufferKind, CallArg, CallDecl, DType, Diagnostic, DimExpr,
    KernelArg, LaunchAction, OpDecl, OpResource, ParamKind, ProgramDecl, ProgramId, ProgramKind,
    ResourceSlice, StateId, TensorMapDecl, WeightOrigin,
};
use crate::schedule::ScheduleAnalysis;

use super::{MAX_GRID_DIM_X, MAX_GRID_DIM_YZ, VerifyCtx, tensormap_footprint_bytes};

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum ResourceKey {
    Buffer(BufId),
    State(StateId),
}

struct CallAccessSummary {
    lane: u32,
    resources: Vec<(ResourceKey, Access, String)>,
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
        let mut written_workspaces: BTreeSet<BufId> = BTreeSet::new();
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
                    "lane 0 (required for all cross-GPU collectives)",
                    format!("lane {}", call.lane),
                    "collective op must execute on lane 0",
                ));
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

            // Collect per-parameter dim bindings and buffer/offset metadata for call-site checks.
            let mut dim_bindings: Vec<Option<&DimExpr>> = vec![None; op_decl.params.len()];
            let mut param_buf_info: Vec<Option<(BufId, u64)>> = vec![None; op_decl.params.len()];

            for (p_idx, (param, arg)) in op_decl.params.iter().zip(call.args.iter()).enumerate() {
                let a_subj = format!("{c_subj}.args[{p_idx}] ({})", param.name);
                self.check_call_arg(
                    &a_subj,
                    pid,
                    prog.kind,
                    call,
                    param.kind,
                    param.access,
                    arg,
                    &mut written_workspaces,
                    &mut summary,
                    &mut dim_bindings[p_idx],
                    &mut param_buf_info[p_idx],
                );
            }

            // Check call-site substituted op bounds (grids, locals, when coverage, offsets, GEMM, TMA).
            self.check_call_op_bounds(&c_subj, prog.kind, op_decl, &dim_bindings, &param_buf_info);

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
        written_workspaces: &mut BTreeSet<BufId>,
        summary: &mut CallAccessSummary,
        out_dim: &mut Option<&'b DimExpr>,
        out_buf_info: &mut Option<(BufId, u64)>,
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

                if matches!(prog_kind, ProgramKind::Init) && !byte_offset.is_const() {
                    self.errors.push(Diagnostic::verify(
                        format!("{subject}.byte_offset"),
                        "constant DimExpr in Init program",
                        "dynamic expr",
                        "Init programs cannot use runtime vars in byte_offset",
                    ));
                }
                let max_off = self.check_graph_expr(&format!("{subject}.byte_offset"), byte_offset);
                if let (Some(off), Some(&cap)) = (max_off, self.buffer_max_bytes.get(buf)) {
                    if off >= cap {
                        self.errors.push(Diagnostic::verify(
                            format!("{subject}.byte_offset"),
                            format!("< buffer max size {cap}"),
                            format!("{off}"),
                            "call byte_offset reaches or exceeds buffer capacity",
                        ));
                    }
                    *out_buf_info = Some((*buf, off));
                }

                self.check_buffer_access_rules(
                    subject,
                    pid,
                    prog_kind,
                    call.lane,
                    *buf,
                    buf_decl,
                    access,
                    written_workspaces,
                );
                summary.resources.push((
                    ResourceKey::Buffer(*buf),
                    access,
                    format!("buffer `{}`", buf_decl.name),
                ));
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
                if matches!(prog_kind, ProgramKind::Init) && !byte_offset.is_const() {
                    self.errors.push(Diagnostic::verify(
                        format!("{subject}.byte_offset"),
                        "constant DimExpr in Init program",
                        "dynamic expr",
                        "Init programs cannot use runtime vars in state byte_offset",
                    ));
                }
                let _ = self.check_graph_expr(&format!("{subject}.byte_offset"), byte_offset);
                if matches!(prog_kind, ProgramKind::Step { .. }) && access.is_write() {
                    self.per_step_has_observable_write.insert(pid, true);
                }
                summary.resources.push((
                    ResourceKey::State(*state),
                    access,
                    format!("state `{}`", st_decl.name),
                ));
            }
            (ParamKind::Dim, CallArg::Dim(expr)) => {
                if matches!(prog_kind, ProgramKind::Init) && !expr.is_const() {
                    self.errors.push(Diagnostic::verify(
                        subject,
                        "constant DimExpr in Init program",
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
        written_workspaces: &mut BTreeSet<BufId>,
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
                        if origin == WeightOrigin::External {
                            self.errors.push(Diagnostic::verify(
                                subject,
                                "read-only access on External Weight buffer",
                                format!("{access:?}"),
                                "External Weight buffer cannot be overwritten in Init",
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
                BufferKind::Workspace => {
                    if access.is_read() && !written_workspaces.contains(&buf_id) {
                        self.errors.push(Diagnostic::verify(
                            subject,
                            "Workspace written before read",
                            format!("read of unwritten `{}`", buf.name),
                            "Workspace buffer read before any write in Init program",
                        ));
                    }
                    if access.is_write() {
                        written_workspaces.insert(buf_id);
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
                    if access.is_read() && !written_workspaces.contains(&buf_id) {
                        self.errors.push(Diagnostic::verify(
                            subject,
                            "write-only (or written-before-read) access on Io(Out) buffer",
                            format!("{access:?}"),
                            "cannot read unwritten Io(Out) buffer in Step",
                        ));
                    }
                    if access.is_write() {
                        written_workspaces.insert(buf_id);
                        self.step_written_buffers.insert(buf_id);
                        self.per_step_has_observable_write.insert(pid, true);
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
                    if access.is_read() && !written_workspaces.contains(&buf_id) {
                        self.errors.push(Diagnostic::verify(
                            subject,
                            "Workspace written before read",
                            format!("read of unwritten `{}`", buf.name),
                            "Workspace buffer read before any write in Step program",
                        ));
                    }
                    if access.is_write() {
                        written_workspaces.insert(buf_id);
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
            },
        }
    }

    fn check_call_op_bounds(
        &mut self,
        c_subj: &str,
        prog_kind: ProgramKind,
        op: &OpDecl,
        dim_bindings: &[Option<&DimExpr>],
        param_buf_info: &[Option<(BufId, u64)>],
    ) {
        // Compute static upper bounds for each op-local temp at this call site.
        let mut local_max_bytes: Vec<Option<u64>> = Vec::with_capacity(op.locals.len());
        for (l_idx, local) in op.locals.iter().enumerate() {
            let total_expr = DimExpr::product(&local.shape);
            let sub = total_expr
                .substitute_params(dim_bindings)
                .ok()
                .and_then(|e| {
                    if matches!(prog_kind, ProgramKind::Init) && !e.is_const() {
                        None
                    } else {
                        e.max_bound(&self.graph.vars).ok()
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

        // Check `when` coverage against the call-site Dim parameter upper bound.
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
            && let Ok(p_max) = bound_expr.max_bound(&self.graph.vars)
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

        // Check each launch action's substituted grid, scalar bounds, offsets, GEMM & TMA footprints.
        for (l_idx, spec) in op.launches.iter().enumerate() {
            let l_subj = format!("{c_subj}.launches[{l_idx}]");
            match &spec.action {
                LaunchAction::Kernel {
                    grid,
                    shared_mem,
                    args,
                    ..
                } => {
                    let limits = [MAX_GRID_DIM_X, MAX_GRID_DIM_YZ, MAX_GRID_DIM_YZ];
                    for (axis, g_expr) in grid.iter().enumerate() {
                        if let Ok(sub) = g_expr.substitute_params(dim_bindings) {
                            if let Ok(max_g) = sub.max_bound(&self.graph.vars)
                                && max_g > limits[axis]
                            {
                                self.errors.push(Diagnostic::verify(
                                    format!("{l_subj}.grid[{axis}]"),
                                    format!("<= {}", limits[axis]),
                                    max_g.to_string(),
                                    "grid dimension upper bound exceeds CUDA hardware limit",
                                ));
                            }
                            if let Ok(min_g) = sub.min_bound(&self.graph.vars)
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
                    if let Ok(sub) = shared_mem.substitute_params(dim_bindings)
                        && let Err(err) = sub.max_bound(&self.graph.vars)
                    {
                        self.errors.push(Diagnostic::verify(
                            format!("{l_subj}.shared_mem"),
                            "bounded u64 shared memory size",
                            err.to_string(),
                            "shared memory expression overflows at call site",
                        ));
                    }
                    for (a_idx, arg) in args.iter().enumerate() {
                        self.check_call_kernel_arg(
                            &format!("{l_subj}.args[{a_idx}]"),
                            arg,
                            dim_bindings,
                            param_buf_info,
                            &local_max_bytes,
                        );
                    }
                }
                LaunchAction::Gemm {
                    a, b, d, m, n, k, ..
                } => {
                    let m_max = m
                        .substitute_params(dim_bindings)
                        .ok()
                        .and_then(|e| e.max_bound(&self.graph.vars).ok());
                    let n_max = n
                        .substitute_params(dim_bindings)
                        .ok()
                        .and_then(|e| e.max_bound(&self.graph.vars).ok());
                    let k_max = k
                        .substitute_params(dim_bindings)
                        .ok()
                        .and_then(|e| e.max_bound(&self.graph.vars).ok());
                    if let (Some(mv), Some(nv), Some(kv)) = (m_max, n_max, k_max) {
                        if mv == 0 || nv == 0 || kv == 0 {
                            self.errors.push(Diagnostic::verify(
                                &l_subj,
                                "positive GEMM dimensions m, n, k",
                                format!("m={mv}, n={nv}, k={kv}"),
                                "GEMM dimensions must be positive",
                            ));
                        }
                        if let Some(a_dt) = resource_dtype(op, a.resource)
                            && let Some(bytes) =
                                mv.checked_mul(kv).and_then(|c| a_dt.bytes_for_elements(c))
                        {
                            self.check_slice_footprint(
                                &format!("{l_subj}.a"),
                                a,
                                bytes,
                                dim_bindings,
                                param_buf_info,
                                &local_max_bytes,
                            );
                        }
                        if let Some(b_dt) = resource_dtype(op, b.resource)
                            && let Some(bytes) =
                                kv.checked_mul(nv).and_then(|c| b_dt.bytes_for_elements(c))
                        {
                            self.check_slice_footprint(
                                &format!("{l_subj}.b"),
                                b,
                                bytes,
                                dim_bindings,
                                param_buf_info,
                                &local_max_bytes,
                            );
                        }
                        if let Some(d_dt) = resource_dtype(op, d.resource)
                            && let Some(bytes) =
                                mv.checked_mul(nv).and_then(|c| d_dt.bytes_for_elements(c))
                        {
                            self.check_slice_footprint(
                                &format!("{l_subj}.d"),
                                d,
                                bytes,
                                dim_bindings,
                                param_buf_info,
                                &local_max_bytes,
                            );
                        }
                    }
                }
                LaunchAction::Collective {
                    src, dst, count, ..
                } => {
                    if let Ok(sub) = count.substitute_params(dim_bindings)
                        && let Ok(c_max) = sub.max_bound(&self.graph.vars)
                    {
                        if let Some(dt) = resource_dtype(op, src.resource)
                            && let Some(bytes) = dt.bytes_for_elements(c_max)
                        {
                            self.check_slice_footprint(
                                &format!("{l_subj}.src"),
                                src,
                                bytes,
                                dim_bindings,
                                param_buf_info,
                                &local_max_bytes,
                            );
                        }
                        if let Some(dt) = resource_dtype(op, dst.resource)
                            && let Some(bytes) = dt.bytes_for_elements(c_max)
                        {
                            self.check_slice_footprint(
                                &format!("{l_subj}.dst"),
                                dst,
                                bytes,
                                dim_bindings,
                                param_buf_info,
                                &local_max_bytes,
                            );
                        }
                    }
                }
            }
        }
    }

    fn check_call_kernel_arg(
        &mut self,
        subject: &str,
        arg: &KernelArg,
        dim_bindings: &[Option<&DimExpr>],
        param_buf_info: &[Option<(BufId, u64)>],
        local_max_bytes: &[Option<u64>],
    ) {
        match arg {
            KernelArg::Slice(slice) => {
                self.check_slice_footprint(
                    subject,
                    slice,
                    1,
                    dim_bindings,
                    param_buf_info,
                    local_max_bytes,
                );
            }
            KernelArg::Dim { expr, dtype } => {
                if let Ok(sub) = expr.substitute_params(dim_bindings)
                    && let Ok(max_val) = sub.max_bound(&self.graph.vars)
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
                    self.check_call_kernel_arg(
                        &format!("{subject}.fields[{f_idx}]"),
                        &field.value,
                        dim_bindings,
                        param_buf_info,
                        local_max_bytes,
                    );
                }
            }
            KernelArg::TensorMap(tm) => {
                self.check_call_tensormap_bounds(subject, tm, param_buf_info, local_max_bytes);
            }
        }
    }

    fn check_slice_footprint(
        &mut self,
        subject: &str,
        slice: &ResourceSlice,
        required_bytes: u64,
        dim_bindings: &[Option<&DimExpr>],
        param_buf_info: &[Option<(BufId, u64)>],
        local_max_bytes: &[Option<u64>],
    ) {
        let Some(launch_off) = slice
            .byte_offset
            .substitute_params(dim_bindings)
            .ok()
            .and_then(|e| e.max_bound(&self.graph.vars).ok())
        else {
            return;
        };

        match slice.resource {
            OpResource::Param(p_idx) => {
                if let Some(Some((buf_id, call_off))) = param_buf_info.get(p_idx.index())
                    && let Some(&cap) = self.buffer_max_bytes.get(buf_id)
                {
                    let end = call_off
                        .checked_add(launch_off)
                        .and_then(|o| o.checked_add(required_bytes));
                    if end.is_none_or(|e| e > cap) {
                        self.errors.push(Diagnostic::verify(
                            subject,
                            format!("end <= buffer capacity {cap} bytes"),
                            format!("offset {} + {} + {required_bytes}", call_off, launch_off),
                            "resource slice exceeds bound buffer capacity at call site",
                        ));
                    }
                }
            }
            OpResource::Local(l_idx) => {
                if let Some(Some(cap)) = local_max_bytes.get(l_idx.index()) {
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
        param_buf_info: &[Option<(BufId, u64)>],
        local_max_bytes: &[Option<u64>],
    ) {
        let Some(footprint) = tensormap_footprint_bytes(tm) else {
            return;
        };
        match tm.base {
            OpResource::Param(p_idx) => {
                if let Some(Some((buf_id, call_off))) = param_buf_info.get(p_idx.index())
                    && let Some(&cap) = self.buffer_max_bytes.get(buf_id)
                    && call_off.checked_add(footprint).is_none_or(|end| end > cap)
                {
                    self.errors.push(Diagnostic::verify(
                        subject,
                        format!("TMA footprint <= buffer capacity {cap} bytes"),
                        format!("offset {call_off} + footprint {footprint}"),
                        "TensorMap footprint exceeds bound buffer capacity",
                    ));
                }
            }
            OpResource::Local(l_idx) => {
                if let Some(Some(cap)) = local_max_bytes.get(l_idx.index())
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
