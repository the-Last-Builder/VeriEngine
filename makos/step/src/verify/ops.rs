//! Op, launch, packed-parameter, TMA descriptor, and `when`-tiling verification passes.

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{
    DType, Diagnostic, ExternOp, LaunchArg, LaunchDecl, LaunchTarget, OpDecl, OpParam, PackStruct,
    ParamAccess, ParamKind, ScalarExpr, ScratchDecl, TensorMapBase, TensorMapDecl,
};

use super::{
    MAX_BLOCK_DIM_Z, MAX_CLUSTER_SIZE, MAX_GRID_DIM_X, MAX_GRID_DIM_YZ, MAX_THREADS_PER_BLOCK,
    TMA_ALIGNMENT_BYTES, TMA_DESCRIPTOR_ALIGN, TMA_DESCRIPTOR_BYTES, TMA_MAX_BOX_DIM,
    TMA_MAX_GLOBAL_DIM, TMA_MAX_GLOBAL_STRIDE, TMA_MAX_RANK, VerifyCtx, parse_target_sm,
    tensormap_footprint_bytes,
};

struct OpCheckState<'b> {
    param_map: BTreeMap<&'b str, &'b OpParam>,
    scratches: &'b BTreeMap<String, ScratchDecl>,
    scratch_bounds: BTreeMap<&'b str, u64>,
    op_vars: BTreeSet<String>,
    used_scratches: BTreeSet<String>,
    param_max_offsets: BTreeMap<String, u64>,
    param_launch_offsets: BTreeMap<String, Option<BTreeSet<u64>>>,
}

impl VerifyCtx<'_> {
    pub(super) fn check_ops(&mut self) {
        for (op_name, op) in &self.graph.ops {
            if op_name.is_empty() {
                self.errors.push(Diagnostic::verify(
                    "ops.<empty>",
                    "non-empty op name",
                    "empty string",
                    "op name must not be empty",
                ));
            }
            self.check_op_decl(op_name, op);
        }
    }

    fn check_op_decl(&mut self, op_name: &str, op: &OpDecl) {
        let subject = format!("ops.{op_name}");
        let mut param_map: BTreeMap<&str, &OpParam> = BTreeMap::new();
        for param in &op.params {
            if param.name.is_empty() {
                self.errors.push(Diagnostic::verify(
                    format!("{subject}.params"),
                    "non-empty param name",
                    "empty string",
                    "op parameter name must not be empty",
                ));
                continue;
            }
            if param_map.insert(param.name.as_str(), param).is_some() {
                self.errors.push(Diagnostic::verify(
                    format!("{subject}.params.{}", param.name),
                    "unique parameter name",
                    &param.name,
                    "duplicate op parameter name",
                ));
            }
            if let ParamKind::Scalar { dtype } = param.kind {
                if param.access != ParamAccess::In {
                    self.errors.push(Diagnostic::verify(
                        format!("{subject}.params.{}", param.name),
                        "ParamAccess::In",
                        format!("{:?}", param.access),
                        "scalar op parameters must be read-only (In)",
                    ));
                }
                if dtype.max_int_value().is_none() {
                    self.errors.push(Diagnostic::verify(
                        format!("{subject}.params.{}.dtype", param.name),
                        "byte-addressable integer dtype (U8/U16/U32/U64/I8/I32/I64)",
                        format!("{dtype:?}"),
                        "scalar op parameters bound by ScalarExpr must have an integer dtype",
                    ));
                }
            }
        }

        let mut op_vars: BTreeSet<String> = BTreeSet::new();
        let mut scratch_bounds: BTreeMap<&str, u64> = BTreeMap::new();
        for (scratch_name, scratch) in &op.implementation.scratch {
            if scratch_name.is_empty() {
                self.errors.push(Diagnostic::verify(
                    format!("{subject}.scratch.<empty>"),
                    "non-empty scratch name",
                    "empty string",
                    "op scratch name must not be empty",
                ));
            }
            let s_subj = format!("{subject}.scratch.{scratch_name}");
            scratch.size_bytes.collect_vars(&mut op_vars);
            if let Some(bound) =
                self.check_expr(&format!("{s_subj}.size_bytes"), &scratch.size_bytes)
            {
                if bound == 0 {
                    self.errors.push(Diagnostic::verify(
                        format!("{s_subj}.size_bytes"),
                        ">= 1 byte",
                        "0",
                        "op scratch size must be at least 1 byte",
                    ));
                }
                scratch_bounds.insert(scratch_name.as_str(), bound);
            }
        }

        if op.implementation.launches.is_empty() {
            self.errors.push(Diagnostic::verify(
                format!("{subject}.launches"),
                "at least 1 launch",
                "0 launches",
                "op implementation must contain at least one launch",
            ));
        }

        let mut state = OpCheckState {
            param_map,
            scratches: &op.implementation.scratch,
            scratch_bounds,
            op_vars,
            used_scratches: BTreeSet::new(),
            param_max_offsets: BTreeMap::new(),
            param_launch_offsets: BTreeMap::new(),
        };
        let mut is_collective = false;
        let mut used_params: BTreeSet<String> = BTreeSet::new();
        let mut per_launch_params: Vec<BTreeSet<String>> =
            Vec::with_capacity(op.implementation.launches.len());
        for (idx, launch) in op.implementation.launches.iter().enumerate() {
            let l_subj = format!("{subject}.launches[{idx}]");
            let mut launch_params = BTreeSet::new();
            if self.check_launch_decl(&l_subj, launch, &mut state, &mut launch_params) {
                is_collective = true;
            }
            used_params.extend(launch_params.iter().cloned());
            per_launch_params.push(launch_params);
        }
        for scratch_name in op.implementation.scratch.keys() {
            if !state.used_scratches.contains(scratch_name) {
                self.errors.push(Diagnostic::verify(
                    format!("{subject}.scratch.{scratch_name}"),
                    "referenced by at least one launch in this op",
                    "unused",
                    "declared op-private scratch buffer is never used",
                ));
            }
        }
        if !op.implementation.launches.is_empty() {
            for param in &op.params {
                if !param.name.is_empty() && !used_params.contains(&param.name) {
                    self.errors.push(Diagnostic::verify(
                        format!("{subject}.params.{}", param.name),
                        "referenced by at least one launch in this op",
                        "unused",
                        "declared op parameter is never bound by any launch",
                    ));
                }
            }
            // If all launches are when-guarded, every distinct when tile must bind every Out/InOut param
            // so no active runtime shape interval can silently skip writing declared output resources.
            let all_guarded = op.implementation.launches.iter().all(|l| l.when.is_some());
            if all_guarded {
                let mut tile_groups: Vec<((u64, u64), BTreeSet<String>)> = Vec::new();
                for (launch, l_params) in op
                    .implementation
                    .launches
                    .iter()
                    .zip(per_launch_params.iter())
                {
                    if let Some(ref w) = launch.when {
                        let iv = (w.min, w.max);
                        if let Some((last_iv, last_set)) = tile_groups.last_mut()
                            && *last_iv == iv
                        {
                            last_set.extend(l_params.iter().cloned());
                        } else {
                            tile_groups.push((iv, l_params.clone()));
                        }
                    }
                }
                for ((min, max), tile_params) in tile_groups {
                    for param in &op.params {
                        if !param.name.is_empty()
                            && param.access.is_write()
                            && !tile_params.contains(&param.name)
                        {
                            self.errors.push(Diagnostic::verify(
                                format!("{subject}.when({min}..={max}).params.{}", param.name),
                                "Out/InOut parameter bound by at least one launch in tile",
                                "missing",
                                "when-dispatch tile does not bind declared writable op parameter",
                            ));
                        }
                    }
                }
            }
        }
        self.op_is_collective
            .insert(op_name.to_owned(), is_collective);
        self.op_uses_vars.insert(op_name.to_owned(), state.op_vars);
        self.op_param_max_offsets
            .insert(op_name.to_owned(), state.param_max_offsets);
        self.op_param_launch_offsets
            .insert(op_name.to_owned(), state.param_launch_offsets);

        self.check_when_coverage(&subject, &op.implementation.launches);
    }

    /// Validates a single launch and returns `true` if it invokes a cross-GPU collective.
    fn check_launch_decl(
        &mut self,
        subject: &str,
        launch: &LaunchDecl,
        state: &mut OpCheckState<'_>,
        launch_params: &mut BTreeSet<String>,
    ) -> bool {
        let mut is_collective = false;
        let mut kernel_sm_arch: Option<(u32, &str)> = None;
        match &launch.target {
            LaunchTarget::Kernel { module, entry } => {
                match self.graph.modules.get(module) {
                    None => {
                        self.errors.push(Diagnostic::verify(
                            format!("{subject}.target.module"),
                            "declared module name",
                            module,
                            "launch references undeclared module",
                        ));
                    }
                    Some(mod_decl) => {
                        self.used_modules.insert(module.clone());
                        if let Some((arch, _)) = parse_target_sm(&mod_decl.target_sm) {
                            kernel_sm_arch = Some((arch, mod_decl.target_sm.as_str()));
                        }
                    }
                }
                if entry.is_empty() {
                    self.errors.push(Diagnostic::verify(
                        format!("{subject}.target.entry"),
                        "non-empty kernel entry symbol",
                        "empty string",
                        "kernel launch entry symbol must not be empty",
                    ));
                }
            }
            LaunchTarget::Extern(ext) => {
                if let Some(group) = ext.collective_group() {
                    is_collective = true;
                    if !self.graph.topology.groups.contains_key(group) {
                        self.errors.push(Diagnostic::verify(
                            format!("{subject}.target.extern"),
                            "declared topology group",
                            group,
                            "collective extern launch references undeclared topology group",
                        ));
                    } else {
                        self.used_topology_groups.insert(group.to_owned());
                    }
                }
            }
        }

        if is_collective && launch.when.is_some() {
            self.errors.push(Diagnostic::verify(
                format!("{subject}.when"),
                "unconditional launch (when = None) for cross-GPU collective",
                format!("{:?}", launch.when),
                "cross-GPU collective launches must execute unconditionally without host-side when predicates",
            ));
        }

        let mut var_mins: BTreeMap<String, u64> = BTreeMap::new();
        if let Some(ref when) = launch.when
            && when.min >= 1
            && when.min <= when.max
        {
            var_mins.insert(when.var.clone(), when.min);
        }

        for (dim_idx, expr) in launch.grid.iter().enumerate() {
            expr.collect_vars(&mut state.op_vars);
            if let Some(bound) = self.check_expr(&format!("{subject}.grid[{dim_idx}]"), expr) {
                let max_grid = if dim_idx == 0 {
                    MAX_GRID_DIM_X
                } else {
                    MAX_GRID_DIM_YZ
                };
                if bound == 0 {
                    self.errors.push(Diagnostic::verify(
                        format!("{subject}.grid[{dim_idx}]"),
                        "max bound >= 1",
                        "0",
                        "CUDA launch grid dimension upper bound must be positive",
                    ));
                } else {
                    if bound > max_grid {
                        self.errors.push(Diagnostic::verify(
                            format!("{subject}.grid[{dim_idx}]"),
                            format!("<= {max_grid}"),
                            bound.to_string(),
                            "CUDA launch grid dimension exceeds hardware limit",
                        ));
                    }
                    if matches!(expr.min_bound(&self.graph.vars, &var_mins), Ok(0)) {
                        self.errors.push(Diagnostic::verify(
                            format!("{subject}.grid[{dim_idx}]"),
                            "runtime minimum >= 1",
                            "0",
                            "CUDA launch grid dimension can evaluate to 0 at runtime",
                        ));
                    }
                }
            }
        }

        let block_threads = u64::from(launch.block[0])
            .saturating_mul(u64::from(launch.block[1]))
            .saturating_mul(u64::from(launch.block[2]));
        if launch.block.contains(&0)
            || block_threads > MAX_THREADS_PER_BLOCK
            || launch.block[2] > MAX_BLOCK_DIM_Z
        {
            self.errors.push(Diagnostic::verify(
                format!("{subject}.block"),
                format!(
                    "non-zero dims with product <= {MAX_THREADS_PER_BLOCK} and block[2] <= {MAX_BLOCK_DIM_Z}"
                ),
                format!("{:?} (product={block_threads})", launch.block),
                "invalid CUDA thread block dimensions",
            ));
        }

        launch.shared_mem.collect_vars(&mut state.op_vars);
        let _ = self.check_expr(&format!("{subject}.shared_mem"), &launch.shared_mem);

        if let Some(cluster) = launch.cluster {
            let cluster_size = u64::from(cluster[0])
                .saturating_mul(u64::from(cluster[1]))
                .saturating_mul(u64::from(cluster[2]));
            if cluster.contains(&0) || cluster_size > MAX_CLUSTER_SIZE {
                self.errors.push(Diagnostic::verify(
                    format!("{subject}.cluster"),
                    format!("all cluster dims >= 1 with product <= {MAX_CLUSTER_SIZE}"),
                    format!("{cluster:?} (product={cluster_size})"),
                    "invalid CUDA thread-block cluster dimensions",
                ));
            } else {
                for (dim_idx, (&cdim, grid_expr)) in
                    cluster.iter().zip(launch.grid.iter()).enumerate()
                {
                    let c = u64::from(cdim);
                    if let Ok(max_g) = grid_expr.max_bound(&self.graph.vars)
                        && max_g > 0
                    {
                        if grid_expr.is_const() && !max_g.is_multiple_of(c) {
                            self.errors.push(Diagnostic::verify(
                                format!("{subject}.grid[{dim_idx}]"),
                                format!("multiple of cluster[{dim_idx}] ({c})"),
                                max_g.to_string(),
                                "constant CUDA grid dimension must be a multiple of cluster dimension",
                            ));
                        } else if max_g < c {
                            self.errors.push(Diagnostic::verify(
                                format!("{subject}.grid[{dim_idx}]"),
                                format!(">= cluster[{dim_idx}] ({c})"),
                                max_g.to_string(),
                                "CUDA grid dimension upper bound is smaller than cluster dimension",
                            ));
                        }
                    }
                }
            }
        }

        if let Some((arch, sm_tag)) = kernel_sm_arch
            && arch < 90
        {
            if launch.cluster.is_some() {
                self.errors.push(Diagnostic::verify(
                    format!("{subject}.cluster"),
                    "sm_90 or newer for thread-block clusters",
                    sm_tag,
                    "thread-block clusters require sm_90 or newer",
                ));
            }
            if launch.pdl {
                self.errors.push(Diagnostic::verify(
                    format!("{subject}.pdl"),
                    "sm_90 or newer for programmatic dependent launch (PDL)",
                    sm_tag,
                    "programmatic dependent launch (PDL) requires sm_90 or newer",
                ));
            }
            if launch_args_have_tensormap(&launch.args) {
                self.errors.push(Diagnostic::verify(
                    format!("{subject}.args"),
                    "sm_90 or newer for TMA TensorMap descriptors",
                    sm_tag,
                    "TMA tensor map descriptors require sm_90 or newer",
                ));
            }
        }

        if let Some(ref when) = launch.when {
            self.used_vars.insert(when.var.clone());
            state.op_vars.insert(when.var.clone());
            match self.graph.vars.get(&when.var) {
                None => {
                    self.errors.push(Diagnostic::verify(
                        format!("{subject}.when.var"),
                        "declared var name",
                        &when.var,
                        "when predicate references undeclared var",
                    ));
                }
                Some(var_decl) => {
                    if when.min == 0 || when.min > when.max || when.max > var_decl.max {
                        self.errors.push(Diagnostic::verify(
                            format!("{subject}.when"),
                            format!("1 <= min <= max <= {}", var_decl.max),
                            format!("min={}, max={}", when.min, when.max),
                            "when range is out of bounds or inverted",
                        ));
                    }
                }
            }
        }

        for (arg_idx, arg) in launch.args.iter().enumerate() {
            self.check_launch_arg(
                &format!("{subject}.args[{arg_idx}]"),
                arg,
                state,
                launch_params,
            );
        }

        if let LaunchTarget::Extern(ExternOp::CublasLtGemm { accumulate, .. }) = launch.target {
            self.check_cublaslt_gemm_launch(
                subject,
                accumulate,
                &launch.args,
                &state.param_map,
                state.scratches,
                &var_mins,
            );
        }

        is_collective
    }

    fn check_cublaslt_gemm_launch(
        &mut self,
        subject: &str,
        accumulate: bool,
        args: &[LaunchArg],
        param_map: &BTreeMap<&str, &OpParam>,
        scratches: &BTreeMap<String, ScratchDecl>,
        var_mins: &BTreeMap<String, u64>,
    ) {
        if args.len() != 6 {
            self.errors.push(Diagnostic::verify(
                format!("{subject}.args"),
                "6 arguments [A, B, D, m, n, k] for ExternOp::CublasLtGemm",
                format!("{} arguments", args.len()),
                "ExternOp::CublasLtGemm requires exactly 6 launch arguments [A, B, D, m, n, k]",
            ));
            return;
        }

        let matrix_labels = ["A", "B", "D"];
        let mut matrix_dtypes: [Option<DType>; 3] = [None, None, None];
        for (idx, label) in matrix_labels.iter().enumerate() {
            let a_subj = format!("{subject}.args[{idx}]({label})");
            match &args[idx] {
                LaunchArg::Param { name, .. } => {
                    if let Some(param) = param_map.get(name.as_str()) {
                        match param.kind {
                            ParamKind::Buffer { dtype } => {
                                if !matches!(dtype, DType::F32 | DType::F16 | DType::BF16) {
                                    self.errors.push(Diagnostic::verify(
                                        format!("{a_subj}.dtype"),
                                        "F32, F16, or BF16",
                                        format!("{dtype:?}"),
                                        "CublasLtGemm matrix buffer must be F32, F16, or BF16",
                                    ));
                                } else {
                                    matrix_dtypes[idx] = Some(dtype);
                                }
                                if idx < 2 && !param.access.is_read() {
                                    self.errors.push(Diagnostic::verify(
                                        format!("{a_subj}.access"),
                                        "readable (In or InOut)",
                                        format!("{:?}", param.access),
                                        "CublasLtGemm input matrix parameter must be readable",
                                    ));
                                }
                                if idx == 2 {
                                    if accumulate && param.access != ParamAccess::InOut {
                                        self.errors.push(Diagnostic::verify(
                                            format!("{a_subj}.access"),
                                            "ParamAccess::InOut when accumulate = true",
                                            format!("{:?}", param.access),
                                            "CublasLtGemm with accumulate = true requires D parameter to be InOut",
                                        ));
                                    } else if !param.access.is_write() {
                                        self.errors.push(Diagnostic::verify(
                                            format!("{a_subj}.access"),
                                            "writable (Out or InOut)",
                                            format!("{:?}", param.access),
                                            "CublasLtGemm output matrix parameter must be writable",
                                        ));
                                    }
                                }
                            }
                            _ => {
                                self.errors.push(Diagnostic::verify(
                                    a_subj,
                                    "Buffer parameter or Scratch",
                                    format!("{:?}", param.kind),
                                    "CublasLtGemm matrix argument must reference a Buffer parameter",
                                ));
                            }
                        }
                    }
                }
                LaunchArg::Scratch { name, .. } => {
                    if let Some(scratch) = scratches.get(name) {
                        if !matches!(scratch.dtype, DType::F32 | DType::F16 | DType::BF16) {
                            self.errors.push(Diagnostic::verify(
                                format!("{a_subj}.dtype"),
                                "F32, F16, or BF16",
                                format!("{:?}", scratch.dtype),
                                "CublasLtGemm scratch matrix must be F32, F16, or BF16",
                            ));
                        } else {
                            matrix_dtypes[idx] = Some(scratch.dtype);
                        }
                    }
                }
                other => {
                    self.errors.push(Diagnostic::verify(
                        a_subj,
                        "Buffer Param or Scratch",
                        format!("{other:?}"),
                        "CublasLtGemm matrix argument must be a Buffer Param or Scratch",
                    ));
                }
            }
        }

        if let (Some(dt_a), Some(dt_b)) = (matrix_dtypes[0], matrix_dtypes[1])
            && dt_a != dt_b
        {
            self.errors.push(Diagnostic::verify(
                format!("{subject}.args[0,1]"),
                format!("matching A and B dtypes ({dt_a:?})"),
                format!("A={dt_a:?}, B={dt_b:?}"),
                "CublasLtGemm A and B matrices must share the same dtype",
            ));
        }
        if let (Some(dt_a), Some(dt_d)) = (matrix_dtypes[0], matrix_dtypes[2])
            && dt_d != dt_a
            && dt_d != DType::F32
        {
            self.errors.push(Diagnostic::verify(
                format!("{subject}.args[2](D).dtype"),
                format!("{dt_a:?} or F32"),
                format!("{dt_d:?}"),
                "CublasLtGemm output matrix D dtype must match A/B or be F32",
            ));
        }

        for (dim_offset, dim_label) in [(3usize, "m"), (4usize, "n"), (5usize, "k")] {
            let d_subj = format!("{subject}.args[{dim_offset}]({dim_label})");
            match &args[dim_offset] {
                LaunchArg::Scalar { expr, dtype } => {
                    if dtype.max_int_value().is_none() {
                        self.errors.push(Diagnostic::verify(
                            format!("{d_subj}.dtype"),
                            "integer scalar dtype",
                            format!("{dtype:?}"),
                            "CublasLtGemm dimension argument must have an integer dtype",
                        ));
                    }
                    if matches!(expr.min_bound(&self.graph.vars, var_mins), Ok(0)) {
                        self.errors.push(Diagnostic::verify(
                            d_subj,
                            "runtime minimum >= 1",
                            "0",
                            "CublasLtGemm dimension can evaluate to 0 at runtime",
                        ));
                    }
                }
                LaunchArg::Param { name, .. } => {
                    if let Some(param) = param_map.get(name.as_str()) {
                        match param.kind {
                            ParamKind::Scalar { dtype } if dtype.max_int_value().is_some() => {}
                            _ => {
                                self.errors.push(Diagnostic::verify(
                                    d_subj,
                                    "integer Scalar op parameter",
                                    format!("{:?}", param.kind),
                                    "CublasLtGemm dimension parameter must be an integer scalar",
                                ));
                            }
                        }
                    }
                }
                other => {
                    self.errors.push(Diagnostic::verify(
                        d_subj,
                        "integer Scalar or Scalar Param",
                        format!("{other:?}"),
                        "CublasLtGemm dimension argument must be an integer scalar",
                    ));
                }
            }
        }
    }

    fn check_launch_arg(
        &mut self,
        subject: &str,
        arg: &LaunchArg,
        state: &mut OpCheckState<'_>,
        launch_params: &mut BTreeSet<String>,
    ) {
        match arg {
            LaunchArg::Param { name, byte_offset } => {
                byte_offset.collect_vars(&mut state.op_vars);
                let off_max = self.check_expr(&format!("{subject}.byte_offset"), byte_offset);
                match state.param_map.get(name.as_str()) {
                    None => {
                        self.errors.push(Diagnostic::verify(
                            subject,
                            "declared op parameter name",
                            name,
                            "launch argument references undeclared op parameter",
                        ));
                    }
                    Some(param) => {
                        launch_params.insert(name.clone());
                        let is_offsettable =
                            matches!(param.kind, ParamKind::Buffer { .. } | ParamKind::State);
                        if let Some(off) = off_max {
                            if !is_offsettable && off > 0 {
                                self.errors.push(Diagnostic::verify(
                                    format!("{subject}.byte_offset"),
                                    "0 for Scalar parameter",
                                    format!("{off} bytes on {:?}", param.kind),
                                    "non-zero byte_offset is only valid for Buffer or State op parameters",
                                ));
                            } else if is_offsettable {
                                let entry =
                                    state.param_max_offsets.entry(name.clone()).or_insert(0);
                                if off > *entry {
                                    *entry = off;
                                }
                                if byte_offset.is_const() {
                                    let slot = state
                                        .param_launch_offsets
                                        .entry(name.clone())
                                        .or_insert_with(|| Some(BTreeSet::new()));
                                    if let Some(set) = slot {
                                        set.insert(off);
                                    }
                                } else {
                                    state.param_launch_offsets.insert(name.clone(), None);
                                }
                            }
                        } else if is_offsettable {
                            state.param_launch_offsets.insert(name.clone(), None);
                        }
                    }
                }
            }
            LaunchArg::Scratch { name, byte_offset } => {
                byte_offset.collect_vars(&mut state.op_vars);
                let offset_max = self.check_expr(&format!("{subject}.byte_offset"), byte_offset);
                if !state.scratches.contains_key(name) {
                    self.errors.push(Diagnostic::verify(
                        subject,
                        "declared op scratch name",
                        name,
                        "launch argument references undeclared op scratch buffer",
                    ));
                } else {
                    state.used_scratches.insert(name.clone());
                    if let (Some(off), Some(&cap)) =
                        (offset_max, state.scratch_bounds.get(name.as_str()))
                        && off >= cap
                    {
                        self.errors.push(Diagnostic::verify(
                            format!("{subject}.byte_offset"),
                            format!("< {cap} bytes"),
                            format!("{off} bytes"),
                            "scratch byte_offset reaches or exceeds scratch buffer size",
                        ));
                    }
                }
            }
            LaunchArg::Scalar { expr, dtype } => {
                expr.collect_vars(&mut state.op_vars);
                let bound = self.check_expr(subject, expr);
                if let Some(max_val) = dtype.max_int_value() {
                    if let Some(b) = bound
                        && b > max_val
                    {
                        self.errors.push(Diagnostic::verify(
                            subject,
                            format!("<= {max_val} for {dtype:?}"),
                            b.to_string(),
                            "scalar launch expression upper bound exceeds declared dtype range",
                        ));
                    }
                } else if matches!(dtype, DType::F32 | DType::F16 | DType::BF16) {
                    let bits_mask = if *dtype == DType::F32 {
                        u64::from(u32::MAX)
                    } else {
                        u64::from(u16::MAX)
                    };
                    match expr {
                        ScalarExpr::Const(bits) if *bits <= bits_mask => {}
                        ScalarExpr::Const(bits) => {
                            self.errors.push(Diagnostic::verify(
                                subject,
                                format!("raw IEEE-754 bit pattern <= {bits_mask:#x} for {dtype:?}"),
                                format!("{bits:#x}"),
                                "float constant scalar launch bits exceed dtype width",
                            ));
                        }
                        _ => {
                            self.errors.push(Diagnostic::verify(
                                subject,
                                format!("ScalarExpr::Const raw bits for float dtype {dtype:?}"),
                                format!("{expr:?}"),
                                "float scalar launch arguments must be constant raw IEEE-754 bit patterns",
                            ));
                        }
                    }
                } else {
                    self.errors.push(Diagnostic::verify(
                        format!("{subject}.dtype"),
                        "integer scalar dtype or constant F32/F16/BF16",
                        format!("{dtype:?}"),
                        "unsupported scalar launch argument dtype",
                    ));
                }
            }
            LaunchArg::Pack(pack) => {
                self.check_pack_struct(subject, pack, state, launch_params);
            }
            LaunchArg::TensorMap(tm) => {
                self.check_tensormap_decl(subject, tm, state, launch_params);
            }
        }
    }

    fn check_pack_struct(
        &mut self,
        subject: &str,
        pack: &PackStruct,
        state: &mut OpCheckState<'_>,
        launch_params: &mut BTreeSet<String>,
    ) {
        if pack.total_bytes == 0 {
            self.errors.push(Diagnostic::verify(
                format!("{subject}.total_bytes"),
                ">= 1 byte",
                "0",
                "packed parameter struct must have positive total_bytes",
            ));
        }

        let mut spans: Vec<(u32, u32, usize)> = Vec::with_capacity(pack.fields.len());
        for (idx, field) in pack.fields.iter().enumerate() {
            let f_subj = format!("{subject}.fields[{idx}]");
            if field.width_bytes == 0 {
                self.errors.push(Diagnostic::verify(
                    format!("{f_subj}.width_bytes"),
                    ">= 1 byte",
                    "0",
                    "packed struct field width must be positive",
                ));
            }
            let end = field.byte_offset.checked_add(field.width_bytes);
            match end {
                Some(end_byte) if end_byte <= pack.total_bytes => {
                    spans.push((field.byte_offset, end_byte, idx));
                }
                _ => {
                    self.errors.push(Diagnostic::verify(
                        f_subj.clone(),
                        format!("byte range within 0..{}", pack.total_bytes),
                        format!("{}..+{}", field.byte_offset, field.width_bytes),
                        "packed struct field exceeds total_bytes",
                    ));
                }
            }
            match field.value.as_ref() {
                LaunchArg::Param { name, .. } => {
                    if let Some(param) = state.param_map.get(name.as_str()) {
                        match param.kind {
                            ParamKind::Buffer { .. } | ParamKind::State
                                if field.width_bytes != 8 =>
                            {
                                self.errors.push(Diagnostic::verify(
                                    format!("{f_subj}.width_bytes"),
                                    "8 bytes for 64-bit device pointer",
                                    field.width_bytes.to_string(),
                                    "packed pointer parameter field width must be 8 bytes",
                                ));
                            }
                            ParamKind::Scalar { dtype }
                                if dtype.scalar_bytes() != Some(field.width_bytes) =>
                            {
                                self.errors.push(Diagnostic::verify(
                                    format!("{f_subj}.width_bytes"),
                                    format!("{:?} bytes for {dtype:?}", dtype.scalar_bytes()),
                                    field.width_bytes.to_string(),
                                    "packed scalar parameter field width does not match scalar dtype",
                                ));
                            }
                            _ => {}
                        }
                    }
                }
                LaunchArg::Scratch { .. } if field.width_bytes != 8 => {
                    self.errors.push(Diagnostic::verify(
                        format!("{f_subj}.width_bytes"),
                        "8 bytes for 64-bit scratch pointer",
                        field.width_bytes.to_string(),
                        "packed scratch pointer field width must be 8 bytes",
                    ));
                }
                LaunchArg::Scalar { dtype, .. } => {
                    if !matches!(field.width_bytes, 1 | 2 | 4 | 8) {
                        self.errors.push(Diagnostic::verify(
                            format!("{f_subj}.width_bytes"),
                            "1, 2, 4, or 8 bytes for scalar",
                            field.width_bytes.to_string(),
                            "packed scalar expression field width must be 1, 2, 4, or 8 bytes",
                        ));
                    } else if dtype.scalar_bytes() != Some(field.width_bytes) {
                        self.errors.push(Diagnostic::verify(
                            format!("{f_subj}.width_bytes"),
                            format!("{:?} bytes for {dtype:?}", dtype.scalar_bytes()),
                            field.width_bytes.to_string(),
                            "packed scalar expression field width does not match scalar dtype",
                        ));
                    }
                }
                LaunchArg::TensorMap(_) => {
                    if field.width_bytes != TMA_DESCRIPTOR_BYTES {
                        self.errors.push(Diagnostic::verify(
                            format!("{f_subj}.width_bytes"),
                            format!("{TMA_DESCRIPTOR_BYTES} bytes for CUtensorMap"),
                            field.width_bytes.to_string(),
                            "packed TensorMap field width must be exactly 128 bytes",
                        ));
                    }
                    if !field.byte_offset.is_multiple_of(TMA_DESCRIPTOR_ALIGN) {
                        self.errors.push(Diagnostic::verify(
                            format!("{f_subj}.byte_offset"),
                            format!("multiple of {TMA_DESCRIPTOR_ALIGN} bytes for CUtensorMap"),
                            field.byte_offset.to_string(),
                            "packed TensorMap field byte_offset must be 64-byte aligned",
                        ));
                    }
                }
                LaunchArg::Pack(_) => {
                    self.errors.push(Diagnostic::verify(
                        f_subj.clone(),
                        "flat non-nested LaunchArg",
                        "nested Pack",
                        "nested PackStruct inside PackField is not supported",
                    ));
                }
                _ => {}
            }
            self.check_launch_arg(&f_subj, &field.value, state, launch_params);
        }

        spans.sort_unstable();
        for pair in spans.windows(2) {
            let (s0, e0, idx0) = pair[0];
            let (s1, e1, idx1) = pair[1];
            if s1 < e0 {
                self.errors.push(Diagnostic::verify(
                    format!("{subject}.fields[{idx0},{idx1}]"),
                    "disjoint byte ranges",
                    format!("[{s0}..{e0}) overlaps [{s1}..{e1})"),
                    "packed parameter struct fields overlap",
                ));
            }
        }
    }

    fn check_tensormap_decl(
        &mut self,
        subject: &str,
        tm: &TensorMapDecl,
        state: &mut OpCheckState<'_>,
        launch_params: &mut BTreeSet<String>,
    ) {
        let rank = tm.dims.len();
        let mut structurally_valid = true;
        if rank == 0 || rank > TMA_MAX_RANK {
            structurally_valid = false;
            self.errors.push(Diagnostic::verify(
                format!("{subject}.dims"),
                format!("rank in 1..={TMA_MAX_RANK}"),
                rank.to_string(),
                "TMA tensor map rank must be between 1 and 5",
            ));
        }
        if tm.box_dims.len() != rank {
            structurally_valid = false;
            self.errors.push(Diagnostic::verify(
                format!("{subject}.box_dims"),
                format!("{rank} entries matching dims"),
                tm.box_dims.len().to_string(),
                "TMA box_dims length must equal dims length",
            ));
        }
        if rank >= 1 && tm.strides.len() + 1 != rank {
            structurally_valid = false;
            self.errors.push(Diagnostic::verify(
                format!("{subject}.strides"),
                format!("{} outer strides", rank - 1),
                tm.strides.len().to_string(),
                "TMA strides length must equal dims.len() - 1",
            ));
        }

        for (i, &dim) in tm.dims.iter().enumerate() {
            if dim == 0 {
                structurally_valid = false;
                self.errors.push(Diagnostic::verify(
                    format!("{subject}.dims[{i}]"),
                    ">= 1",
                    "0",
                    "TMA global dimension must be positive",
                ));
            } else if dim > TMA_MAX_GLOBAL_DIM {
                self.errors.push(Diagnostic::verify(
                    format!("{subject}.dims[{i}]"),
                    format!("<= {TMA_MAX_GLOBAL_DIM}"),
                    dim.to_string(),
                    "TMA global dimension exceeds hardware limit (2^32)",
                ));
            }
            if let Some(&bdim) = tm.box_dims.get(i)
                && (bdim == 0 || bdim > TMA_MAX_BOX_DIM || u64::from(bdim) > dim)
            {
                self.errors.push(Diagnostic::verify(
                    format!("{subject}.box_dims[{i}]"),
                    format!(
                        "1..={} (and <= {TMA_MAX_BOX_DIM})",
                        dim.min(u64::from(TMA_MAX_BOX_DIM))
                    ),
                    bdim.to_string(),
                    "TMA box dimension is zero, exceeds 256, or exceeds global dimension",
                ));
            }
        }

        if let Some(&b0) = tm.box_dims.first()
            && b0 > 0
        {
            match u64::from(b0).checked_mul(tm.dtype.element_bits()) {
                None => {
                    self.errors.push(Diagnostic::verify(
                        format!("{subject}.box_dims[0]"),
                        "innermost box bits fitting in u64",
                        format!("{b0} * {} bits overflow", tm.dtype.element_bits()),
                        "TMA innermost box width overflows u64",
                    ));
                }
                Some(bits) => {
                    if !bits.is_multiple_of(8) {
                        self.errors.push(Diagnostic::verify(
                            format!("{subject}.box_dims[0]"),
                            "byte-aligned innermost box width",
                            format!("{b0} elements ({bits} bits)"),
                            "TMA innermost box dimension must be an integer number of bytes",
                        ));
                    } else {
                        let box0_bytes = bits / 8;
                        let swizzle_max = match tm.swizzle {
                            crate::ir::SwizzleMode::None => None,
                            crate::ir::SwizzleMode::B32 => Some(32u64),
                            crate::ir::SwizzleMode::B64 => Some(64u64),
                            crate::ir::SwizzleMode::B128 => Some(128u64),
                        };
                        if let Some(max_bytes) = swizzle_max
                            && (!box0_bytes.is_multiple_of(TMA_ALIGNMENT_BYTES)
                                || box0_bytes > max_bytes)
                        {
                            self.errors.push(Diagnostic::verify(
                                format!("{subject}.box_dims[0]"),
                                format!(
                                    "16-byte aligned and <= {max_bytes} bytes for swizzle {:?}",
                                    tm.swizzle
                                ),
                                format!("{box0_bytes} bytes"),
                                "TMA innermost box byte width is incompatible with declared swizzle mode",
                            ));
                        }
                    }
                }
            }
        }

        let row0_bytes = tm
            .dims
            .first()
            .and_then(|&d0| tm.dtype.bytes_for_elements(d0));
        if let Some(&d0) = tm.dims.first() {
            match d0.checked_mul(tm.dtype.element_bits()) {
                None => {
                    self.errors.push(Diagnostic::verify(
                        format!("{subject}.dims[0]"),
                        "innermost row bits fitting in u64",
                        format!("{d0} * {} bits overflow", tm.dtype.element_bits()),
                        "TMA innermost row width overflows u64",
                    ));
                }
                Some(bits) => {
                    if !bits.is_multiple_of(8) {
                        self.errors.push(Diagnostic::verify(
                            format!("{subject}.dims[0]"),
                            "byte-aligned innermost row",
                            format!("{d0} elements ({bits} bits)"),
                            "TMA innermost row must be an integer number of bytes",
                        ));
                    } else if let Some(r0) = row0_bytes
                        && r0 > 0
                        && !r0.is_multiple_of(TMA_ALIGNMENT_BYTES)
                    {
                        self.errors.push(Diagnostic::verify(
                            format!("{subject}.dims[0]"),
                            format!("multiple of {TMA_ALIGNMENT_BYTES} bytes"),
                            format!("{r0} bytes"),
                            "TMA innermost row byte width must be 16-byte aligned",
                        ));
                    }
                }
            }
        }

        for (i, &stride) in tm.strides.iter().enumerate() {
            if stride == 0 || !stride.is_multiple_of(TMA_ALIGNMENT_BYTES) {
                self.errors.push(Diagnostic::verify(
                    format!("{subject}.strides[{i}]"),
                    format!("positive multiple of {TMA_ALIGNMENT_BYTES} bytes"),
                    stride.to_string(),
                    "TMA global stride must be a positive multiple of 16 bytes",
                ));
            } else if stride > TMA_MAX_GLOBAL_STRIDE {
                self.errors.push(Diagnostic::verify(
                    format!("{subject}.strides[{i}]"),
                    format!("<= {TMA_MAX_GLOBAL_STRIDE}"),
                    stride.to_string(),
                    "TMA global stride exceeds hardware 40-bit limit",
                ));
            }
            if let Some(r0) = row0_bytes
                && stride > 0
                && stride < r0
            {
                self.errors.push(Diagnostic::verify(
                    format!("{subject}.strides[{i}]"),
                    format!(">= innermost row bytes ({r0})"),
                    stride.to_string(),
                    "TMA outer stride is smaller than innermost row byte width",
                ));
            }
        }

        let footprint = tensormap_footprint_bytes(tm);
        if structurally_valid && footprint.is_none() {
            self.errors.push(Diagnostic::verify(
                format!("{subject}.footprint"),
                "total byte footprint fitting in u64",
                "u64 overflow",
                "TMA tensor map byte footprint overflows u64",
            ));
        }

        match &tm.base {
            TensorMapBase::Param(name) => match state.param_map.get(name.as_str()) {
                None => {
                    self.errors.push(Diagnostic::verify(
                        format!("{subject}.base"),
                        "declared Buffer op parameter",
                        name,
                        "TMA base references undeclared op parameter",
                    ));
                }
                Some(param) if !matches!(param.kind, ParamKind::Buffer { .. }) => {
                    self.errors.push(Diagnostic::verify(
                        format!("{subject}.base"),
                        "ParamKind::Buffer",
                        format!("{:?}", param.kind),
                        "TMA tensor map base parameter must be a Buffer parameter",
                    ));
                }
                Some(_) => {
                    launch_params.insert(name.clone());
                }
            },
            TensorMapBase::Scratch(name) => {
                if !state.scratches.contains_key(name) {
                    self.errors.push(Diagnostic::verify(
                        format!("{subject}.base"),
                        "declared op scratch",
                        name,
                        "TMA base references undeclared op scratch buffer",
                    ));
                } else {
                    state.used_scratches.insert(name.clone());
                    if let (Some(fp), Some(&cap)) =
                        (footprint, state.scratch_bounds.get(name.as_str()))
                        && fp > cap
                    {
                        self.errors.push(Diagnostic::verify(
                            format!("{subject}.footprint"),
                            format!("<= scratch `{name}` size ({cap} bytes)"),
                            format!("{fp} bytes"),
                            "TMA tensor map footprint exceeds scratch buffer capacity",
                        ));
                    }
                }
            }
        }
    }

    fn check_when_coverage(&mut self, op_subject: &str, launches: &[LaunchDecl]) {
        if launches.is_empty() {
            return;
        }
        let guarded_count = launches.iter().filter(|l| l.when.is_some()).count();
        if guarded_count == 0 {
            return;
        }
        if guarded_count != launches.len() {
            self.errors.push(Diagnostic::verify(
                format!("{op_subject}.when"),
                "all launches guarded by `when` or all unconditional",
                format!("{guarded_count}/{} launches guarded", launches.len()),
                "op cannot mix unconditional launches with when-guarded launches",
            ));
            return;
        }

        let mut dispatch_var: Option<&str> = None;
        let mut mixed_vars = false;
        // Consecutive launches sharing an identical `(min, max)` form one multi-launch tile.
        let mut distinct_tiles: Vec<(u64, u64)> = Vec::new();
        let mut seen_tiles: BTreeSet<(u64, u64)> = BTreeSet::new();
        let mut prev_interval: Option<(u64, u64)> = None;

        for launch in launches {
            let Some(ref when) = launch.when else {
                continue;
            };
            match dispatch_var {
                None => dispatch_var = Some(when.var.as_str()),
                Some(v) if v != when.var.as_str() => {
                    mixed_vars = true;
                }
                Some(_) => {}
            }
            if when.min >= 1 && when.min <= when.max {
                let iv = (when.min, when.max);
                if prev_interval == Some(iv) {
                    continue;
                }
                if !seen_tiles.insert(iv) {
                    self.errors.push(Diagnostic::verify(
                        format!("{op_subject}.when({})", when.var),
                        "contiguous launch groups per when interval",
                        format!("repeated non-contiguous interval {}..={}", iv.0, iv.1),
                        "launches sharing the same when interval must be grouped contiguously",
                    ));
                } else {
                    distinct_tiles.push(iv);
                }
                prev_interval = Some(iv);
            }
        }

        if mixed_vars {
            self.errors.push(Diagnostic::verify(
                format!("{op_subject}.when"),
                "single uniform dispatch var across all launches",
                "multiple distinct when.var names",
                "all when-guarded launches in an op must dispatch on the same var",
            ));
            return;
        }

        let Some(var_name) = dispatch_var else {
            return;
        };
        let Some(var_decl) = self.graph.vars.get(var_name) else {
            return;
        };
        if var_decl.max == 0 || distinct_tiles.is_empty() {
            return;
        }

        distinct_tiles.sort_unstable();
        let mut covered_end = 0u64;
        for (min, max) in distinct_tiles {
            if covered_end < u64::MAX && min > covered_end + 1 {
                self.errors.push(Diagnostic::verify(
                    format!("{op_subject}.when({var_name})"),
                    format!("seamless coverage of 1..={}", var_decl.max),
                    format!("uncovered gap {}..={}", covered_end + 1, min - 1),
                    "op when-dispatch intervals leave an uncovered shape gap",
                ));
            } else if min <= covered_end {
                self.errors.push(Diagnostic::verify(
                    format!("{op_subject}.when({var_name})"),
                    "disjoint non-overlapping when intervals",
                    format!("overlap at {}..={}", min, covered_end.min(max)),
                    "op when-dispatch intervals overlap ambiguously",
                ));
            }
            if max > covered_end {
                covered_end = max;
            }
        }
        if covered_end < var_decl.max {
            self.errors.push(Diagnostic::verify(
                format!("{op_subject}.when({var_name})"),
                format!("seamless coverage through {}", var_decl.max),
                format!("uncovered tail {}..={}", covered_end + 1, var_decl.max),
                "op when-dispatch intervals do not reach var.max",
            ));
        }
    }
}

fn launch_args_have_tensormap(args: &[LaunchArg]) -> bool {
    args.iter().any(|arg| match arg {
        LaunchArg::TensorMap(_) => true,
        LaunchArg::Pack(pack) => pack
            .fields
            .iter()
            .any(|f| launch_args_have_tensormap(std::slice::from_ref(f.value.as_ref()))),
        LaunchArg::Param { .. } | LaunchArg::Scratch { .. } | LaunchArg::Scalar { .. } => false,
    })
}
