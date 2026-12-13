//! Static verification for self-contained `OpDecl` interfaces, op-local temps,
//! typed `LaunchAction` variants, `PackStruct`, TMA `TensorMapDecl`, and `WhenRange`.

use std::collections::BTreeSet;

use crate::ir::{
    Access, DType, Diagnostic, DimExpr, KernelArg, LaunchAction, LaunchSpec, OpDecl, OpId,
    OpResource, PackStruct, ParamIdx, ParamKind, ResourceSlice, TensorMapDecl, WhenRange,
    collect_dim_params, collect_dim_vars,
};

use super::{
    MAX_BLOCK_DIM_Z, MAX_CLUSTER_SIZE, MAX_THREADS_PER_BLOCK, TMA_ALIGNMENT_BYTES,
    TMA_DESCRIPTOR_ALIGN, TMA_DESCRIPTOR_BYTES, TMA_MAX_BOX_DIM, TMA_MAX_GLOBAL_DIM,
    TMA_MAX_GLOBAL_STRIDE, TMA_MAX_RANK, VerifyCtx, tensormap_footprint_bytes,
};

impl<'a> VerifyCtx<'a> {
    pub(super) fn check_ops(&mut self) {
        let mut seen = BTreeSet::new();
        for (idx, op) in self.graph.ops.iter().enumerate() {
            let id = OpId(idx as u32);
            let subject = format!("ops.{}", op.name);
            if op.name.is_empty() {
                self.errors.push(Diagnostic::verify(
                    format!("ops[{idx}].name"),
                    "non-empty op name",
                    "empty string",
                    "op name must not be empty",
                ));
            } else if !seen.insert(op.name.clone()) {
                self.errors.push(Diagnostic::verify(
                    &subject,
                    "unique op name",
                    &op.name,
                    "duplicate op name in StepGraph",
                ));
            }
            self.check_op_decl(id, &subject, op);
        }
    }

    fn check_op_decl(&mut self, op_id: OpId, subject: &str, op: &OpDecl) {
        let mut param_names = BTreeSet::new();
        for (p_idx, param) in op.params.iter().enumerate() {
            let p_subj = format!("{subject}.params[{p_idx}]");
            if param.name.is_empty() {
                self.errors.push(Diagnostic::verify(
                    format!("{p_subj}.name"),
                    "non-empty param name",
                    "empty string",
                    "op parameter name must not be empty",
                ));
            } else if !param_names.insert(param.name.clone()) {
                self.errors.push(Diagnostic::verify(
                    format!("{subject}.params.{}", param.name),
                    "unique parameter name within op",
                    &param.name,
                    "duplicate op parameter name",
                ));
            }
            match param.kind {
                ParamKind::Dim => {
                    if param.access != Access::In {
                        self.errors.push(Diagnostic::verify(
                            format!("{subject}.params.{}.access", param.name),
                            "Access::In",
                            format!("{:?}", param.access),
                            "Dim parameter must have Access::In",
                        ));
                    }
                }
                ParamKind::Const { dtype } => {
                    if param.access != Access::In {
                        self.errors.push(Diagnostic::verify(
                            format!("{subject}.params.{}.access", param.name),
                            "Access::In",
                            format!("{:?}", param.access),
                            "Const parameter must have Access::In",
                        ));
                    }
                    if dtype.scalar_bytes().is_none() {
                        self.errors.push(Diagnostic::verify(
                            format!("{subject}.params.{}.dtype", param.name),
                            "byte-addressable scalar dtype",
                            format!("{dtype:?}"),
                            "sub-byte dtype cannot be passed as scalar Const parameter",
                        ));
                    }
                }
                ParamKind::Buffer { .. } | ParamKind::State => {}
            }
        }

        let mut local_names = BTreeSet::new();
        for (l_idx, local) in op.locals.iter().enumerate() {
            let l_subj = format!("{subject}.locals[{l_idx}]");
            if local.name.is_empty() {
                self.errors.push(Diagnostic::verify(
                    format!("{l_subj}.name"),
                    "non-empty local temp name",
                    "empty string",
                    "op local temp name must not be empty",
                ));
            } else if !local_names.insert(local.name.clone()) {
                self.errors.push(Diagnostic::verify(
                    format!("{subject}.locals.{}", local.name),
                    "unique local temp name within op",
                    &local.name,
                    "duplicate op local temp name",
                ));
            }
            if local.shape.is_empty() {
                self.errors.push(Diagnostic::verify(
                    format!("{l_subj}.shape"),
                    "non-empty shape",
                    "[]",
                    "op local temp shape must not be empty",
                ));
            }
            for (d_idx, expr) in local.shape.iter().enumerate() {
                self.check_op_dim_expr(&format!("{l_subj}.shape[{d_idx}]"), op, expr);
            }
        }

        if op.launches.is_empty() {
            self.errors.push(Diagnostic::verify(
                format!("{subject}.launches"),
                "at least 1 launch",
                "0 launches",
                "op must contain at least one launch action",
            ));
        }

        let mut is_collective = false;
        for (l_idx, spec) in op.launches.iter().enumerate() {
            let l_subj = format!("{subject}.launches[{l_idx}]");
            if let Some(when) = spec.when {
                self.check_when_range(&format!("{l_subj}.when"), op, when);
            }
            if matches!(spec.action, LaunchAction::Collective { .. }) {
                is_collective = true;
            }
            self.check_launch_action(&l_subj, op, &spec.action);
        }
        self.op_is_collective.insert(op_id, is_collective);

        self.check_when_consistency(subject, &op.launches);
    }

    fn check_op_dim_expr(&mut self, subject: &str, op: &OpDecl, expr: &DimExpr) {
        let mut graph_vars = BTreeSet::new();
        collect_dim_vars(expr, &mut graph_vars);
        if !graph_vars.is_empty() {
            self.errors.push(Diagnostic::verify(
                subject,
                "op-scoped DimExpr referencing only op Dim params",
                format!("referenced graph vars {graph_vars:?}"),
                "op-internal DimExpr must not directly reference global graph vars (pass as ParamKind::Dim)",
            ));
        }

        let mut params = BTreeSet::new();
        collect_dim_params(expr, &mut params);
        for p_idx in params {
            match op.params.get(p_idx.index()) {
                Some(p) if p.kind == ParamKind::Dim => {}
                Some(p) => self.errors.push(Diagnostic::verify(
                    subject,
                    "ParamKind::Dim parameter",
                    format!("param `{}` ({:?})", p.name, p.kind),
                    "DimExpr inside op may only reference ParamKind::Dim parameters",
                )),
                None => self.errors.push(Diagnostic::verify(
                    subject,
                    format!("ParamIdx in 0..{}", op.params.len()),
                    p_idx.to_string(),
                    "DimExpr references out-of-range ParamIdx",
                )),
            }
        }

        check_expr_divisors(subject, expr, &mut self.errors);
    }

    fn check_when_range(&mut self, subject: &str, op: &OpDecl, when: WhenRange) {
        match op.params.get(when.param.index()) {
            Some(p) if p.kind == ParamKind::Dim => {}
            Some(p) => self.errors.push(Diagnostic::verify(
                format!("{subject}.param"),
                "ParamKind::Dim parameter",
                format!("param `{}` ({:?})", p.name, p.kind),
                "when range must switch on an op ParamKind::Dim parameter",
            )),
            None => self.errors.push(Diagnostic::verify(
                format!("{subject}.param"),
                format!("ParamIdx in 0..{}", op.params.len()),
                when.param.to_string(),
                "when range references out-of-range ParamIdx",
            )),
        }
        if when.min == 0 || when.min > when.max {
            self.errors.push(Diagnostic::verify(
                subject,
                "1 <= min <= max",
                format!("min={}, max={}", when.min, when.max),
                "invalid inclusive when range bounds",
            ));
        }
    }

    fn check_when_consistency(&mut self, subject: &str, launches: &[LaunchSpec]) {
        let mut when_param: Option<ParamIdx> = None;
        let mut saw_when = false;
        let mut saw_unconditional = false;
        let mut ranges: Vec<(u64, u64)> = Vec::new();

        for spec in launches {
            if let Some(w) = spec.when {
                saw_when = true;
                if let Some(first) = when_param {
                    if w.param != first {
                        self.errors.push(Diagnostic::verify(
                            format!("{subject}.launches"),
                            format!("all when clauses on {first}"),
                            format!("mixed with {}", w.param),
                            "all when-tiled launches in an op must switch on the same Dim param",
                        ));
                    }
                } else {
                    when_param = Some(w.param);
                }
                if w.min >= 1 && w.min <= w.max {
                    ranges.push((w.min, w.max));
                }
            } else {
                saw_unconditional = true;
            }
        }

        if saw_when && saw_unconditional {
            self.errors.push(Diagnostic::verify(
                format!("{subject}.launches"),
                "all launches gated by `when` or none",
                "mixed gated and unconditional launches",
                "cannot mix `when`-gated and unconditional launches in the same op",
            ));
        }

        // Group identical ranges (an op tile may run multiple serial launches for the same range)
        // and verify distinct ranges do not partially overlap.
        ranges.sort_unstable();
        ranges.dedup();
        for pair in ranges.windows(2) {
            if pair[0].1 >= pair[1].0 {
                self.errors.push(Diagnostic::verify(
                    format!("{subject}.launches.when"),
                    "disjoint when intervals",
                    format!(
                        "[{}, {}] overlaps [{}, {}]",
                        pair[0].0, pair[0].1, pair[1].0, pair[1].1
                    ),
                    "overlapping when intervals in op launches",
                ));
            }
        }
    }

    fn check_launch_action(&mut self, subject: &str, op: &OpDecl, action: &LaunchAction) {
        match action {
            LaunchAction::Kernel {
                module,
                entry,
                grid,
                block,
                shared_mem,
                cluster,
                args,
                ..
            } => {
                if module.index() >= self.graph.modules.len() {
                    self.errors.push(Diagnostic::verify(
                        format!("{subject}.module"),
                        format!("ModuleId in 0..{}", self.graph.modules.len()),
                        module.to_string(),
                        "kernel launch references undeclared ModuleId",
                    ));
                } else {
                    self.used_modules.insert(*module);
                }
                if entry.trim().is_empty() {
                    self.errors.push(Diagnostic::verify(
                        format!("{subject}.entry"),
                        "non-empty kernel symbol name",
                        "empty string",
                        "kernel entry symbol must not be empty",
                    ));
                }
                for (axis, g_expr) in grid.iter().enumerate() {
                    self.check_op_dim_expr(&format!("{subject}.grid[{axis}]"), op, g_expr);
                }
                let bx = u64::from(block[0]);
                let by = u64::from(block[1]);
                let bz = u64::from(block[2]);
                if bx == 0 || by == 0 || bz == 0 {
                    self.errors.push(Diagnostic::verify(
                        format!("{subject}.block"),
                        "all block dimensions >= 1",
                        format!("{block:?}"),
                        "block dimension must be positive",
                    ));
                }
                if block[2] > MAX_BLOCK_DIM_Z {
                    self.errors.push(Diagnostic::verify(
                        format!("{subject}.block[2]"),
                        format!("<= {MAX_BLOCK_DIM_Z}"),
                        block[2].to_string(),
                        "block.z exceeds CUDA hardware limit",
                    ));
                }
                if bx.saturating_mul(by).saturating_mul(bz) > MAX_THREADS_PER_BLOCK {
                    self.errors.push(Diagnostic::verify(
                        format!("{subject}.block"),
                        format!("<= {MAX_THREADS_PER_BLOCK} threads per block"),
                        format!("{block:?}"),
                        "total threads per block exceeds CUDA hardware limit",
                    ));
                }
                self.check_op_dim_expr(&format!("{subject}.shared_mem"), op, shared_mem);
                if let Some(cl) = cluster {
                    let prod = u64::from(cl[0])
                        .saturating_mul(u64::from(cl[1]))
                        .saturating_mul(u64::from(cl[2]));
                    if cl[0] == 0 || cl[1] == 0 || cl[2] == 0 || prod > MAX_CLUSTER_SIZE {
                        self.errors.push(Diagnostic::verify(
                            format!("{subject}.cluster"),
                            format!("positive dims with product <= {MAX_CLUSTER_SIZE}"),
                            format!("{cl:?}"),
                            "invalid thread-block cluster dimensions",
                        ));
                    }
                }
                for (arg_idx, arg) in args.iter().enumerate() {
                    self.check_kernel_arg(&format!("{subject}.args[{arg_idx}]"), op, arg, false);
                }
            }
            LaunchAction::Gemm {
                a,
                b,
                d,
                m,
                n,
                k,
                accumulate,
                ..
            } => {
                let a_dt = self.check_buffer_slice(&format!("{subject}.a"), op, a, true, false);
                let b_dt = self.check_buffer_slice(&format!("{subject}.b"), op, b, true, false);
                let d_dt =
                    self.check_buffer_slice(&format!("{subject}.d"), op, d, *accumulate, true);
                if let Some(dt) = a_dt
                    && !matches!(dt, DType::F32 | DType::F16 | DType::BF16)
                {
                    self.errors.push(Diagnostic::verify(
                        format!("{subject}.a.dtype"),
                        "F32, F16, or BF16",
                        format!("{dt:?}"),
                        "cuBLASLt GEMM matrix A dtype is unsupported",
                    ));
                }
                if let (Some(ad), Some(bd)) = (a_dt, b_dt)
                    && ad != bd
                {
                    self.errors.push(Diagnostic::verify(
                        format!("{subject}.b.dtype"),
                        format!("{ad:?} (matching matrix A)"),
                        format!("{bd:?}"),
                        "cuBLASLt GEMM matrices A and B must have matching dtypes",
                    ));
                }
                if let (Some(ad), Some(dd)) = (a_dt, d_dt)
                    && dd != ad
                    && dd != DType::F32
                {
                    self.errors.push(Diagnostic::verify(
                        format!("{subject}.d.dtype"),
                        format!("{ad:?} or F32"),
                        format!("{dd:?}"),
                        "cuBLASLt GEMM output D must match A dtype or be F32",
                    ));
                }
                self.check_op_dim_expr(&format!("{subject}.m"), op, m);
                self.check_op_dim_expr(&format!("{subject}.n"), op, n);
                self.check_op_dim_expr(&format!("{subject}.k"), op, k);
            }
            LaunchAction::Collective {
                group,
                src,
                dst,
                count,
                ..
            } => {
                if group.index() >= self.graph.groups.len() {
                    self.errors.push(Diagnostic::verify(
                        format!("{subject}.group"),
                        format!("GroupId in 0..{}", self.graph.groups.len()),
                        group.to_string(),
                        "collective references undeclared topology GroupId",
                    ));
                }
                let src_dt =
                    self.check_buffer_slice(&format!("{subject}.src"), op, src, true, false);
                let dst_dt =
                    self.check_buffer_slice(&format!("{subject}.dst"), op, dst, false, true);
                if let (Some(sd), Some(dd)) = (src_dt, dst_dt)
                    && sd != dd
                {
                    self.errors.push(Diagnostic::verify(
                        format!("{subject}.dst.dtype"),
                        format!("{sd:?} (matching src)"),
                        format!("{dd:?}"),
                        "collective src and dst must share the same dtype",
                    ));
                }
                self.check_op_dim_expr(&format!("{subject}.count"), op, count);
            }
        }
    }

    fn check_buffer_slice(
        &mut self,
        subject: &str,
        op: &OpDecl,
        slice: &ResourceSlice,
        require_read: bool,
        require_write: bool,
    ) -> Option<DType> {
        self.check_op_dim_expr(&format!("{subject}.byte_offset"), op, &slice.byte_offset);
        match slice.resource {
            OpResource::Param(p_idx) => match op.params.get(p_idx.index()) {
                Some(p) => match p.kind {
                    ParamKind::Buffer { dtype } => {
                        if require_read && !p.access.is_read() {
                            self.errors.push(Diagnostic::verify(
                                subject,
                                "readable Buffer param (In or InOut)",
                                format!("param `{}` ({:?})", p.name, p.access),
                                "action reads a write-only op parameter",
                            ));
                        }
                        if require_write && !p.access.is_write() {
                            self.errors.push(Diagnostic::verify(
                                subject,
                                "writable Buffer param (Out or InOut)",
                                format!("param `{}` ({:?})", p.name, p.access),
                                "action writes a read-only op parameter",
                            ));
                        }
                        Some(dtype)
                    }
                    other => {
                        self.errors.push(Diagnostic::verify(
                            subject,
                            "Buffer parameter",
                            format!("param `{}` ({other:?})", p.name),
                            "action expects a Buffer parameter",
                        ));
                        None
                    }
                },
                None => {
                    self.errors.push(Diagnostic::verify(
                        subject,
                        format!("ParamIdx in 0..{}", op.params.len()),
                        p_idx.to_string(),
                        "resource slice references out-of-range ParamIdx",
                    ));
                    None
                }
            },
            OpResource::Local(l_idx) => match op.locals.get(l_idx.index()) {
                Some(local) => Some(local.dtype),
                None => {
                    self.errors.push(Diagnostic::verify(
                        subject,
                        format!("LocalIdx in 0..{}", op.locals.len()),
                        l_idx.to_string(),
                        "resource slice references out-of-range LocalIdx",
                    ));
                    None
                }
            },
        }
    }

    fn check_kernel_arg(
        &mut self,
        subject: &str,
        op: &OpDecl,
        arg: &KernelArg,
        in_pack: bool,
    ) -> Option<u32> {
        match arg {
            KernelArg::Slice(slice) => {
                self.check_op_dim_expr(&format!("{subject}.byte_offset"), op, &slice.byte_offset);
                match slice.resource {
                    OpResource::Param(p_idx) => match op.params.get(p_idx.index()) {
                        Some(p)
                            if matches!(p.kind, ParamKind::Buffer { .. } | ParamKind::State) =>
                        {
                            Some(8)
                        }
                        Some(p) => {
                            self.errors.push(Diagnostic::verify(
                                subject,
                                "Buffer or State parameter",
                                format!("param `{}` ({:?})", p.name, p.kind),
                                "KernelArg::Slice requires a Buffer or State parameter",
                            ));
                            None
                        }
                        None => {
                            self.errors.push(Diagnostic::verify(
                                subject,
                                format!("ParamIdx in 0..{}", op.params.len()),
                                p_idx.to_string(),
                                "KernelArg::Slice references out-of-range ParamIdx",
                            ));
                            None
                        }
                    },
                    OpResource::Local(l_idx) => {
                        if l_idx.index() >= op.locals.len() {
                            self.errors.push(Diagnostic::verify(
                                subject,
                                format!("LocalIdx in 0..{}", op.locals.len()),
                                l_idx.to_string(),
                                "KernelArg::Slice references out-of-range LocalIdx",
                            ));
                            None
                        } else {
                            Some(8)
                        }
                    }
                }
            }
            KernelArg::Dim { expr, dtype } => {
                self.check_op_dim_expr(subject, op, expr);
                if dtype.max_int_value().is_none() {
                    self.errors.push(Diagnostic::verify(
                        format!("{subject}.dtype"),
                        "integer scalar dtype",
                        format!("{dtype:?}"),
                        "KernelArg::Dim requires an integer scalar dtype",
                    ));
                    None
                } else {
                    dtype.scalar_bytes()
                }
            }
            KernelArg::Const(val) => Some(val.byte_width() as u32),
            KernelArg::ParamConst(p_idx) => match op.params.get(p_idx.index()) {
                Some(p) => match p.kind {
                    ParamKind::Const { dtype } => dtype.scalar_bytes(),
                    other => {
                        self.errors.push(Diagnostic::verify(
                            subject,
                            "ParamKind::Const parameter",
                            format!("param `{}` ({other:?})", p.name),
                            "KernelArg::ParamConst must reference a ParamKind::Const parameter",
                        ));
                        None
                    }
                },
                None => {
                    self.errors.push(Diagnostic::verify(
                        subject,
                        format!("ParamIdx in 0..{}", op.params.len()),
                        p_idx.to_string(),
                        "KernelArg::ParamConst references out-of-range ParamIdx",
                    ));
                    None
                }
            },
            KernelArg::Pack(pack) => {
                if in_pack {
                    self.errors.push(Diagnostic::verify(
                        subject,
                        "non-nested PackStruct field",
                        "nested PackStruct",
                        "nested PackStruct inside PackField is forbidden",
                    ));
                    return None;
                }
                self.check_pack_struct(subject, op, pack);
                Some(pack.total_bytes)
            }
            KernelArg::TensorMap(tm) => {
                self.check_tensormap_decl(subject, op, tm);
                Some(TMA_DESCRIPTOR_BYTES)
            }
        }
    }

    fn check_pack_struct(&mut self, subject: &str, op: &OpDecl, pack: &PackStruct) {
        if pack.total_bytes == 0 {
            self.errors.push(Diagnostic::verify(
                format!("{subject}.total_bytes"),
                ">= 1",
                "0",
                "PackStruct total_bytes must be positive",
            ));
        }
        let mut ranges: Vec<(u32, u32, usize)> = Vec::with_capacity(pack.fields.len());
        for (f_idx, field) in pack.fields.iter().enumerate() {
            let f_subj = format!("{subject}.fields[{f_idx}]");
            let expected_w = self.check_kernel_arg(&f_subj, op, &field.value, true);
            if let Some(ew) = expected_w
                && field.width_bytes != ew
            {
                self.errors.push(Diagnostic::verify(
                    format!("{f_subj}.width_bytes"),
                    format!("{ew} bytes"),
                    format!("{} bytes", field.width_bytes),
                    "PackField width_bytes does not match value ABI width",
                ));
            }
            if matches!(*field.value, KernelArg::TensorMap(_))
                && !field.byte_offset.is_multiple_of(TMA_DESCRIPTOR_ALIGN)
            {
                self.errors.push(Diagnostic::verify(
                    format!("{f_subj}.byte_offset"),
                    format!("multiple of {TMA_DESCRIPTOR_ALIGN} bytes"),
                    format!("{} bytes", field.byte_offset),
                    "packed TensorMap field must be 64-byte aligned",
                ));
            }
            match field.byte_offset.checked_add(field.width_bytes) {
                Some(end) if end <= pack.total_bytes => {
                    ranges.push((field.byte_offset, end, f_idx));
                }
                _ => self.errors.push(Diagnostic::verify(
                    &f_subj,
                    format!("within total_bytes={}", pack.total_bytes),
                    format!("{}..+{}", field.byte_offset, field.width_bytes),
                    "PackField extends past PackStruct total_bytes",
                )),
            }
        }
        ranges.sort_unstable();
        for pair in ranges.windows(2) {
            if pair[0].1 > pair[1].0 {
                self.errors.push(Diagnostic::verify(
                    subject,
                    "non-overlapping PackField byte ranges",
                    format!(
                        "fields[{}] ({}..{}) overlaps fields[{}] ({}..{})",
                        pair[0].2, pair[0].0, pair[0].1, pair[1].2, pair[1].0, pair[1].1
                    ),
                    "PackStruct contains overlapping fields",
                ));
            }
        }
    }

    fn check_tensormap_decl(&mut self, subject: &str, op: &OpDecl, tm: &TensorMapDecl) {
        match tm.base {
            OpResource::Param(p_idx) => match op.params.get(p_idx.index()) {
                Some(p) if matches!(p.kind, ParamKind::Buffer { .. } | ParamKind::State) => {}
                Some(p) => self.errors.push(Diagnostic::verify(
                    format!("{subject}.base"),
                    "Buffer or State parameter",
                    format!("param `{}` ({:?})", p.name, p.kind),
                    "TensorMap base must be a Buffer or State parameter",
                )),
                None => self.errors.push(Diagnostic::verify(
                    format!("{subject}.base"),
                    format!("ParamIdx in 0..{}", op.params.len()),
                    p_idx.to_string(),
                    "TensorMap base references out-of-range ParamIdx",
                )),
            },
            OpResource::Local(l_idx) => {
                if l_idx.index() >= op.locals.len() {
                    self.errors.push(Diagnostic::verify(
                        format!("{subject}.base"),
                        format!("LocalIdx in 0..{}", op.locals.len()),
                        l_idx.to_string(),
                        "TensorMap base references out-of-range LocalIdx",
                    ));
                }
            }
        }

        let rank = tm.dims.len();
        if rank == 0 || rank > TMA_MAX_RANK {
            self.errors.push(Diagnostic::verify(
                format!("{subject}.dims"),
                format!("rank in 1..={TMA_MAX_RANK}"),
                format!("rank {rank}"),
                "TensorMap rank out of CUDA TMA limits",
            ));
        }
        if tm.box_dims.len() != rank {
            self.errors.push(Diagnostic::verify(
                format!("{subject}.box_dims"),
                format!("length {rank} matching dims"),
                tm.box_dims.len().to_string(),
                "TensorMap box_dims length must match dims length",
            ));
        }
        if rank > 0 && tm.strides.len() + 1 != rank {
            self.errors.push(Diagnostic::verify(
                format!("{subject}.strides"),
                format!("{} outer strides", rank - 1),
                tm.strides.len().to_string(),
                "TensorMap strides length must equal dims.len() - 1",
            ));
        }
        for (i, &d) in tm.dims.iter().enumerate() {
            if d == 0 || d > TMA_MAX_GLOBAL_DIM {
                self.errors.push(Diagnostic::verify(
                    format!("{subject}.dims[{i}]"),
                    format!("1..={TMA_MAX_GLOBAL_DIM}"),
                    d.to_string(),
                    "TensorMap global dimension out of range",
                ));
            }
        }
        for (i, &bd) in tm.box_dims.iter().enumerate() {
            if bd == 0 || bd > TMA_MAX_BOX_DIM {
                self.errors.push(Diagnostic::verify(
                    format!("{subject}.box_dims[{i}]"),
                    format!("1..={TMA_MAX_BOX_DIM}"),
                    bd.to_string(),
                    "TensorMap box dimension out of range",
                ));
            }
        }
        for (i, &st) in tm.strides.iter().enumerate() {
            if st == 0 || !st.is_multiple_of(TMA_ALIGNMENT_BYTES) || st > TMA_MAX_GLOBAL_STRIDE {
                self.errors.push(Diagnostic::verify(
                    format!("{subject}.strides[{i}]"),
                    format!("positive 16-byte aligned <= {TMA_MAX_GLOBAL_STRIDE}"),
                    st.to_string(),
                    "TensorMap outer stride violates TMA alignment or range",
                ));
            }
        }
        if rank > 0 && tm.strides.len() + 1 == rank && tensormap_footprint_bytes(tm).is_none() {
            self.errors.push(Diagnostic::verify(
                subject,
                "computable TMA byte footprint fitting in u64",
                "overflow or zero dim",
                "TensorMap byte footprint calculation failed",
            ));
        }
    }
}

fn check_expr_divisors(subject: &str, expr: &DimExpr, errors: &mut crate::ir::VerifyErrors) {
    match expr {
        DimExpr::Const(_) | DimExpr::Var(_) | DimExpr::Param(_) => {}
        DimExpr::Add(a, b) | DimExpr::Mul(a, b) => {
            check_expr_divisors(subject, a, errors);
            check_expr_divisors(subject, b, errors);
        }
        DimExpr::CeilDiv(inner, d) => {
            if *d == 0 {
                errors.push(Diagnostic::verify(
                    subject,
                    "ceil_div divisor >= 1",
                    "0",
                    "division by zero in DimExpr::CeilDiv",
                ));
            }
            check_expr_divisors(subject, inner, errors);
        }
        DimExpr::Clamp { expr: inner, .. } => check_expr_divisors(subject, inner, errors),
    }
}
