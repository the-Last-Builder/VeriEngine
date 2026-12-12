//! Fail-closed lifter from canonical `sm_120`/`sm_120a` PTX into `verikernel-core`'s
//! Verus-verified structured IR (`CoreProgram` + `LaunchContract`).

use super::ast::{
    MmaDescriptor, Operand, PredGuard, PtxEntry, PtxInst, PtxModule, PtxSmemDecl, PtxStmt,
    PtxTarget, ptx_load_store_bytes, ptx_type_bytes,
};
use super::cfg::{Cfg, Terminator, build_and_validate_cfg, match_mbarrier_spin_loop};
use super::sym::{
    ArrayReadOrigin, PredVal, SymEnv, SymVal, VarTable, VarUniformity, combine_scopes,
    combine_width, expr_add, expr_as_const, expr_const, expr_div_exact, expr_scale, expr_scope,
    expr_sub, expr_var, fold_bounded_eq_conjunction, infer_linear_smem_row_bytes, join_sym_envs,
    sym_scope, sym_scope_opt, verify_xor_swizzle,
};
use crate::spec::{
    BufferAccess, BufferElemInvariant, DimBound, LaunchBinding, OpSpec, ParamSpec, SpecDType,
};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use verikernel_core::ir::{
    AddrWidth, BranchCond, BufferContract, CacheHint, CheckDomain, CmpOp, CoreInst, CoreProgram,
    CoreStmt, DType, LaunchContract, LinearCmp, LinearExpr, LinearTerm, LoopBound, MmaKind,
    ParityMode, SwizzleKind, TargetArch, VarScope,
};

/// Recorded global memory access metadata emitted once by `ptx::lower`.
#[derive(Debug)]
pub struct GlobalSiteMeta {
    pub buf_id: u32,
    pub buf_name: String,
    pub row: LinearExpr,
    pub col: LinearExpr,
    pub width_elems: u32,
    pub width_bytes: u32,
    pub guards: Vec<LinearCmp>,
    pub is_store: bool,
}

/// Recorded shared memory load/store/ldmatrix metadata emitted once by `ptx::lower`.
#[derive(Debug)]
pub struct SharedSiteMeta {
    pub region_id: u32,
    pub byte_offset: LinearExpr,
    pub width_bytes: u32,
    pub swizzle: Option<(SwizzleKind, u32, u32)>,
    pub dest_rank: Option<LinearExpr>,
    pub mbar_dest_rank: Option<LinearExpr>,
    pub is_store: bool,
    pub is_cluster_async: bool,
}

/// Recorded `cp.async` staging metadata emitted once by `ptx::lower`.
#[derive(Debug)]
pub struct CpAsyncSiteMeta {
    pub src_buf_id: u32,
    pub src_buf_name: String,
    pub src_row: LinearExpr,
    pub src_col: LinearExpr,
    pub width_elems: u32,
    pub dst_region_id: u32,
    pub dst_byte_offset: LinearExpr,
    pub dst_width_bytes: u32,
    pub dst_swizzle: Option<(SwizzleKind, u32)>,
    pub guards: Vec<LinearCmp>,
}

/// Recorded canonical loop induction & exit metadata emitted once by `ptx::lower`.
#[derive(Debug)]
pub struct LoopHeaderMeta {
    pub header_bb: usize,
    pub body_entry: usize,
    pub exit_bb: usize,
    /// Continuation condition (holds while inside the loop body).
    pub cond: Option<LinearCmp>,
    /// Primary integer loop induction variables (`reg -> (init_expr, step, var_id)`).
    pub induction_vars: BTreeMap<String, (LinearExpr, i64, u32)>,
}

/// Single-source lowering side-table populated once during `lower_entry_to_core` and consumed
/// by `verify::numerics` and `verify::functional` (eliminating duplicate frontends).
#[derive(Debug, Default)]
pub struct SiteLoweringTable {
    /// PTX parameter name -> `OpSpec` param name (or `"zero"`), honoring `launch.arg_map`.
    pub param_to_spec: BTreeMap<String, String>,
    /// Shared-memory symbol name -> `(region_id, size_bytes)` including `module.extern_shared`.
    pub smem_by_name: BTreeMap<String, (u32, u32)>,
    pub global_sites: BTreeMap<u32, GlobalSiteMeta>,
    pub shared_sites: BTreeMap<u32, SharedSiteMeta>,
    pub cp_async_sites: BTreeMap<u32, CpAsyncSiteMeta>,
    pub loop_headers: BTreeMap<usize, LoopHeaderMeta>,
    /// Linear predicate comparisons extracted for `setp` instructions (`inst.line -> LinearCmp`).
    pub setp_cmps: BTreeMap<u32, LinearCmp>,
    /// Maps fresh non-negative clamp variable IDs (`max.s32(ea, 0)`) to their unclamped `ea`.
    pub clamp_raw_lower: BTreeMap<u32, LinearExpr>,
    /// Recorded `mapa.shared::cluster` target CTA rank expressions and active path guards (`inst.line -> (rank, guards)`).
    pub mapa_sites: BTreeMap<u32, (LinearExpr, Vec<LinearCmp>)>,
}

/// Resolved ABI binding target for a single PTX `.entry` parameter.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ResolvedParamTarget {
    /// Bound to `spec.params[spec_idx]`.
    SpecParam { spec_idx: usize },
    /// Constant zero scalar injected via `launch.arg_map` (`"zero"`).
    ZeroConst { width_bits: u32 },
}

/// Single-source ABI resolution entry pairing each positional PTX `.entry` parameter with its
/// verified `OpSpec` target (used by both `lower_entry_to_core` and `verikernel-cli`'s
/// `makos` `OpCandidate` adapter).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResolvedEntryParam {
    pub ptx_name: String,
    pub ptx_dtype: String,
    pub target: ResolvedParamTarget,
}

fn ptx_param_width_bits(ptx_dtype: &str) -> Option<u32> {
    match ptx_dtype {
        "u8" | "s8" | "b8" => Some(8),
        "u16" | "s16" | "b16" | "f16" | "bf16" => Some(16),
        "u32" | "s32" | "b32" | "f32" => Some(32),
        "u64" | "s64" | "b64" | "f64" => Some(64),
        _ => None,
    }
}

/// Resolves every positional `.entry` parameter in `entry.params` against `spec.params` and
/// `launch.arg_map`, enforcing ABI bit-width and scalar-type soundness.
pub fn resolve_entry_params(
    entry: &PtxEntry,
    spec: &OpSpec,
    launch: &LaunchBinding,
) -> Result<Vec<ResolvedEntryParam>, LowerError> {
    if !launch.arg_map.is_empty() && launch.arg_map.len() != entry.params.len() {
        return Err(LowerError::contract(
            1,
            format!(
                "launch.arg_map length ({}) disagrees with PTX `.entry {}` param count ({})",
                launch.arg_map.len(),
                entry.name,
                entry.params.len()
            ),
        ));
    }

    let spec_index_by_name: BTreeMap<&str, usize> = spec
        .params
        .iter()
        .enumerate()
        .map(|(idx, p)| (p.name(), idx))
        .collect();

    let mut resolved = Vec::with_capacity(entry.params.len());
    let mut seen_writable_spec_bufs: BTreeSet<usize> = BTreeSet::new();
    for (idx, ptx_param) in entry.params.iter().enumerate() {
        if ptx_param.array_len.is_some() {
            return Err(LowerError::contract(
                1,
                format!(
                    "PTX parameter `{}` uses unsupported `.param` array syntax",
                    ptx_param.name
                ),
            ));
        }
        let mapped_name = launch
            .arg_map
            .get(idx)
            .map(String::as_str)
            .unwrap_or(ptx_param.name.as_str());

        if mapped_name == "zero" {
            let width_bits = match ptx_param.dtype.as_str() {
                "u32" | "s32" | "b32" => 32,
                "u64" | "s64" | "b64" => 64,
                other => {
                    return Err(LowerError::contract(
                        1,
                        format!(
                            "PTX parameter `{}` mapped to `zero` has unsupported dtype `.{other}` (expected 32/64-bit integer)",
                            ptx_param.name
                        ),
                    ));
                }
            };
            resolved.push(ResolvedEntryParam {
                ptx_name: ptx_param.name.clone(),
                ptx_dtype: ptx_param.dtype.clone(),
                target: ResolvedParamTarget::ZeroConst { width_bits },
            });
            continue;
        }

        let Some(&spec_idx) = spec_index_by_name.get(mapped_name) else {
            return Err(LowerError::contract(
                1,
                format!(
                    "PTX parameter `{}` (mapped to `{mapped_name}`) is not declared in OpSpec.params",
                    ptx_param.name
                ),
            ));
        };

        match &spec.params[spec_idx] {
            ParamSpec::Buffer { name, access, .. } => {
                if !matches!(ptx_param.dtype.as_str(), "u64" | "b64") {
                    return Err(LowerError::contract(
                        1,
                        format!(
                            "PTX parameter `{}` bound to buffer `{name}` must have 64-bit pointer type `.u64`/`.b64`, got `.{}`",
                            ptx_param.name, ptx_param.dtype
                        ),
                    ));
                }
                if matches!(access, BufferAccess::Out | BufferAccess::InOut)
                    && !seen_writable_spec_bufs.insert(spec_idx)
                {
                    return Err(LowerError::contract(
                        1,
                        format!(
                            "PTX parameter `{}` aliases writable OpSpec buffer `{name}` already bound to another parameter",
                            ptx_param.name
                        ),
                    ));
                }
            }
            ParamSpec::Scalar { name, dtype, .. } => {
                if matches!(dtype, SpecDType::E2m1x2) {
                    return Err(LowerError::contract(
                        1,
                        format!(
                            "scalar parameter `{name}` cannot use sub-byte packed dtype `e2m1x2`"
                        ),
                    ));
                }
                let expected_bits = dtype.elem_bytes().saturating_mul(8);
                let actual_bits = ptx_param_width_bits(&ptx_param.dtype);
                if actual_bits != Some(expected_bits) {
                    return Err(LowerError::contract(
                        1,
                        format!(
                            "PTX parameter `{}` bound to scalar `{name}` ({dtype:?}, {expected_bits}-bit) has incompatible type `.{}`",
                            ptx_param.name, ptx_param.dtype
                        ),
                    ));
                }
            }
        }

        resolved.push(ResolvedEntryParam {
            ptx_name: ptx_param.name.clone(),
            ptx_dtype: ptx_param.dtype.clone(),
            target: ResolvedParamTarget::SpecParam { spec_idx },
        });
    }

    Ok(resolved)
}

/// Complete lowered artifact ready for `verikernel_core::checker::emit_verified_obligations`,
/// dual-SMT discharge, CFG numerics analysis, and coordinate-aware functional verification.
#[derive(Debug)]
pub struct LoweredKernel {
    pub core_prog: CoreProgram,
    pub launch_contract: LaunchContract,
    pub var_table: VarTable,
    pub label_lines: BTreeMap<String, u32>,
    pub buffer_names: BTreeMap<u32, String>,
    pub buffer_elem_bytes: BTreeMap<u32, u32>,
    pub region_names: BTreeMap<u32, String>,
    pub region_limits: BTreeMap<u32, u32>,
    pub sites: SiteLoweringTable,
    pub entry: PtxEntry,
}

/// Structured fail-closed lowering error with explicit domain attribution.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LowerError {
    pub domain: CheckDomain,
    pub line: u32,
    pub message: String,
}

impl LowerError {
    pub fn contract(line: u32, message: impl Into<String>) -> Self {
        Self {
            domain: CheckDomain::Contract,
            line,
            message: message.into(),
        }
    }

    pub fn memory(line: u32, message: impl Into<String>) -> Self {
        Self {
            domain: CheckDomain::Memory,
            line,
            message: message.into(),
        }
    }

    pub fn sync(line: u32, message: impl Into<String>) -> Self {
        Self {
            domain: CheckDomain::Sync,
            line,
            message: message.into(),
        }
    }

    pub fn numerics(line: u32, message: impl Into<String>) -> Self {
        Self {
            domain: CheckDomain::Numerics,
            line,
            message: message.into(),
        }
    }
}

impl fmt::Display for LowerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "lower:{}: {}", self.line, self.message)
    }
}

#[derive(Debug)]
struct BufferMeta {
    buf_id: u32,
    name: String,
    access: BufferAccess,
    elem_bytes: u32,
    dim_cols_const: Option<i64>,
    dim_cols_var: Option<u32>,
    /// Product of inner dimensions `shape[1..]` for `shape.len() >= 3` (separates true outermost `slot`).
    outer_stride_elems: Option<i64>,
    is_nd_gt2: bool,
    null_slot_protected: bool,
}

#[derive(Clone, Debug)]
struct SmemMeta {
    region_id: u32,
    name: String,
    size_bytes: u32,
}

struct LowerCtx<'a> {
    spec: &'a OpSpec,
    launch: &'a LaunchBinding,
    var_table: VarTable,
    buffers_by_param: BTreeMap<String, BufferMeta>,
    buffers_by_id: BTreeMap<u32, BufferMeta>,
    scalars_by_param: BTreeMap<String, LinearExpr>,
    smem_by_name: BTreeMap<String, SmemMeta>,
    smem_align_by_id: BTreeMap<u32, u32>,
    mbarriers_by_key: BTreeMap<(u32, i64), u32>,
    next_mb_id: u32,
    tid_x_var: u32,
    tid_y_var: u32,
    tid_z_var: u32,
    laneid_var: u32,
    warpid_var: u32,
    lane_group_var: u32,
    lane_bit1_var: u32,
    lane_bit0_var: u32,
    ctaid_vars: [u32; 3],
    cluster_rank_var: u32,
    path_guards: Vec<LinearCmp>,
    sites: SiteLoweringTable,
}

impl<'a> LowerCtx<'a> {
    fn new(
        module: &'a PtxModule,
        entry: &'a PtxEntry,
        spec: &'a OpSpec,
        launch: &'a LaunchBinding,
    ) -> Result<(Self, LaunchContract), LowerError> {
        spec.validate()
            .map_err(|e| LowerError::contract(1, e.message))?;

        let target_arch = match (&module.target, launch.parsed_target_arch()) {
            (PtxTarget::Sm120, Some(TargetArch::Sm120)) => TargetArch::Sm120,
            (PtxTarget::Sm120a, Some(TargetArch::Sm120a)) => TargetArch::Sm120a,
            (ptx_t, Some(launch_t)) => {
                return Err(LowerError::contract(
                    1,
                    format!("PTX `.target {ptx_t}` disagrees with launch target `{launch_t:?}`"),
                ));
            }
            (ptx_t, None) => {
                return Err(LowerError::contract(
                    1,
                    format!(
                        "unsupported target architecture: PTX `{ptx_t}`, launch `{}`",
                        launch.target_sm
                    ),
                ));
            }
        };

        let block_threads = launch.block_threads();
        if let Some([rx, ry, rz]) = entry.reqntid
            && [rx, ry, rz] != launch.block
        {
            return Err(LowerError::contract(
                1,
                format!(
                    "PTX `.reqntid {rx},{ry},{rz}` disagrees with launch block {:?}",
                    launch.block
                ),
            ));
        }
        if let Some([mx, my, mz]) = entry.maxntid {
            let max_t = mx.saturating_mul(my).saturating_mul(mz);
            if block_threads > max_t {
                return Err(LowerError::contract(
                    1,
                    format!(
                        "launch block threads ({block_threads}) exceed PTX `.maxntid` ({max_t})"
                    ),
                ));
            }
        }

        let mut var_table = VarTable::new();
        let tid_x_var = var_table.intern(
            "tid.x",
            VarUniformity::Thread,
            Some(0),
            Some(i64::from(launch.block[0].saturating_sub(1))),
            None,
            true,
        );
        let tid_y_var = var_table.intern(
            "tid.y",
            VarUniformity::Thread,
            Some(0),
            Some(i64::from(launch.block[1].saturating_sub(1))),
            None,
            true,
        );
        let tid_z_var = var_table.intern(
            "tid.z",
            VarUniformity::Thread,
            Some(0),
            Some(i64::from(launch.block[2].saturating_sub(1))),
            None,
            true,
        );
        let lane_max = if launch.block[1] == 1 && launch.block[2] == 1 && launch.block[0] < 32 {
            i64::from(launch.block[0].saturating_sub(1))
        } else {
            31
        };
        let laneid_var = var_table.intern(
            "laneid",
            VarUniformity::Thread,
            Some(0),
            Some(lane_max),
            None,
            true,
        );
        let lane_group_var = var_table.intern(
            "lane_group",
            VarUniformity::Thread,
            Some(0),
            Some(7),
            None,
            true,
        );
        let lane_bit1_var = var_table.intern(
            "lane_bit1",
            VarUniformity::Thread,
            Some(0),
            Some(1),
            None,
            true,
        );
        let lane_bit0_var = var_table.intern(
            "lane_bit0",
            VarUniformity::Thread,
            Some(0),
            Some(1),
            None,
            true,
        );
        var_table.set_linear_def(
            laneid_var,
            LinearExpr {
                terms: vec![
                    LinearTerm {
                        coeff: 4,
                        var_id: lane_group_var,
                        scope: VarScope::ThreadLocal,
                    },
                    LinearTerm {
                        coeff: 2,
                        var_id: lane_bit1_var,
                        scope: VarScope::ThreadLocal,
                    },
                    LinearTerm {
                        coeff: 1,
                        var_id: lane_bit0_var,
                        scope: VarScope::ThreadLocal,
                    },
                ],
                constant: 0,
            },
        );

        let warps_in_cta = block_threads.div_ceil(32).max(1);
        let warpid_var = var_table.intern(
            "warpid",
            VarUniformity::Thread,
            Some(0),
            Some(i64::from(warps_in_cta.saturating_sub(1))),
            None,
            true,
        );
        if launch.block[1] == 1 && launch.block[2] == 1 {
            var_table.set_linear_def(
                tid_x_var,
                LinearExpr {
                    terms: vec![
                        LinearTerm {
                            coeff: 32,
                            var_id: warpid_var,
                            scope: VarScope::ThreadLocal,
                        },
                        LinearTerm {
                            coeff: 1,
                            var_id: laneid_var,
                            scope: VarScope::ThreadLocal,
                        },
                    ],
                    constant: 0,
                },
            );
        } else {
            // Unconditionally bind 2D/3D CTA coordinates: `tid.x + bx*tid.y + bx*by*tid.z == 32*warpid + laneid`.
            let bx = i64::from(launch.block[0].max(1));
            let bxy = bx.saturating_mul(i64::from(launch.block[1].max(1)));
            let flat_tid = LinearExpr {
                terms: vec![
                    LinearTerm {
                        coeff: 1,
                        var_id: tid_x_var,
                        scope: VarScope::ThreadLocal,
                    },
                    LinearTerm {
                        coeff: bx,
                        var_id: tid_y_var,
                        scope: VarScope::ThreadLocal,
                    },
                    LinearTerm {
                        coeff: bxy,
                        var_id: tid_z_var,
                        scope: VarScope::ThreadLocal,
                    },
                ],
                constant: 0,
            };
            let warp_lane = LinearExpr {
                terms: vec![
                    LinearTerm {
                        coeff: 32,
                        var_id: warpid_var,
                        scope: VarScope::ThreadLocal,
                    },
                    LinearTerm {
                        coeff: 1,
                        var_id: laneid_var,
                        scope: VarScope::ThreadLocal,
                    },
                ],
                constant: 0,
            };
            var_table.add_equality(flat_tid, warp_lane);
        }

        // Intern named dimensions from `OpSpec.dims`.
        let mut dim_exprs: BTreeMap<String, LinearExpr> = BTreeMap::new();
        for (dim_name, bound) in &spec.dims {
            if let Some(eq_v) = bound.eq {
                dim_exprs.insert(dim_name.clone(), expr_const(eq_v as i64));
            } else {
                let id = var_table.intern(
                    dim_name.clone(),
                    VarUniformity::Grid,
                    bound.min.map(|v| v as i64).or(Some(0)),
                    bound.max.map(|v| v as i64),
                    bound.multiple_of.map(|v| v as i64),
                    false,
                );
                dim_exprs.insert(dim_name.clone(), expr_var(id, VarScope::CtaUniform));
            }
        }

        // Intern `ctaid.{x,y,z}` with upper bounds from `launch.grid`.
        // In 1D clusters along x, `ctaid.x` and `cluster_ctarank` vary per CTA inside a cluster
        // (`VarUniformity::Cta`), while `ctaid.y`, `ctaid.z`, and `cluster_id.x` are cluster-uniform.
        let mut ctaid_vars = [0u32; 3];
        let mut ctaid_max = [None; 3];
        let axis_names = ["ctaid.x", "ctaid.y", "ctaid.z"];
        for axis in 0..3 {
            let max_v = parse_grid_upper(&launch.grid[axis], &spec.dims);
            ctaid_max[axis] = max_v;
            let uniformity = if axis == 0 {
                VarUniformity::Cta
            } else {
                VarUniformity::Cluster
            };
            ctaid_vars[axis] =
                var_table.intern(axis_names[axis], uniformity, Some(0), max_v, None, true);
        }
        let cluster_rank_var = var_table.intern(
            "cluster_ctarank",
            VarUniformity::Cta,
            Some(0),
            Some(i64::from(launch.cluster_ctas.max(1) - 1)),
            None,
            true,
        );
        if launch.cluster_ctas > 1 {
            let c_ctas = i64::from(launch.cluster_ctas);
            let max_cid = ctaid_max[0].map(|m| m / c_ctas);
            let cluster_id_x = var_table.intern(
                "cluster_id.x",
                VarUniformity::Cluster,
                Some(0),
                max_cid,
                None,
                true,
            );
            let rhs = LinearExpr {
                terms: vec![
                    LinearTerm {
                        coeff: c_ctas,
                        var_id: cluster_id_x,
                        scope: VarScope::CtaUniform,
                    },
                    LinearTerm {
                        coeff: 1,
                        var_id: cluster_rank_var,
                        scope: VarScope::CtaUniform,
                    },
                ],
                constant: 0,
            };
            var_table.add_equality(expr_var(ctaid_vars[0], VarScope::CtaUniform), rhs);
        }

        // Single-source fail-closed ABI parameter resolution shared with `makos_adapter`.
        let resolved_params = resolve_entry_params(entry, spec, launch)?;
        let pdl_dep_set: BTreeSet<&str> = launch.pdl_dependent.iter().map(String::as_str).collect();

        let mut buffers_by_param = BTreeMap::new();
        let mut buffers_by_id = BTreeMap::new();
        let mut scalars_by_param = BTreeMap::new();
        let mut param_to_spec = BTreeMap::new();
        let mut buffer_contracts = Vec::new();
        let mut next_buf_id: u32 = 0;

        for rp in &resolved_params {
            let spec_idx = match rp.target {
                ResolvedParamTarget::ZeroConst { .. } => {
                    param_to_spec.insert(rp.ptx_name.clone(), "zero".to_string());
                    scalars_by_param.insert(rp.ptx_name.clone(), expr_const(0));
                    continue;
                }
                ResolvedParamTarget::SpecParam { spec_idx } => spec_idx,
            };
            let pspec = &spec.params[spec_idx];
            param_to_spec.insert(rp.ptx_name.clone(), pspec.name().to_string());
            match pspec {
                ParamSpec::Buffer {
                    name,
                    dtype,
                    shape,
                    access,
                    null_slot_protected,
                    ..
                } => {
                    let (dim_rows, dim_cols, outer_stride_elems) =
                        resolve_buffer_2d_shape(shape, &dim_exprs, &mut var_table)?;
                    let dim_cols_const = expr_as_const(&dim_cols);
                    let dim_cols_var = if dim_cols.terms.len() == 1
                        && dim_cols.terms[0].coeff == 1
                        && dim_cols.constant == 0
                    {
                        Some(dim_cols.terms[0].var_id)
                    } else {
                        None
                    };
                    let buf_id = next_buf_id;
                    next_buf_id += 1;
                    let writable = matches!(access, BufferAccess::Out | BufferAccess::InOut);
                    let pdl_dependent = pdl_dep_set.contains(name.as_str());
                    if *access == BufferAccess::In
                        && let Some(inv) = spec.effective_elem_invariant(name)
                    {
                        var_table.set_buf_elem_invariant(buf_id, inv);
                    }
                    buffer_contracts.push(BufferContract {
                        buf_id,
                        writable,
                        pdl_dependent,
                        null_slot_protected: *null_slot_protected,
                        dim_rows: dim_rows.duplicate(),
                        dim_cols: dim_cols.duplicate(),
                    });
                    let meta = BufferMeta {
                        buf_id,
                        name: name.clone(),
                        access: *access,
                        elem_bytes: dtype.elem_bytes(),
                        dim_cols_const,
                        dim_cols_var,
                        outer_stride_elems,
                        is_nd_gt2: shape.len() > 2,
                        null_slot_protected: *null_slot_protected,
                    };
                    buffers_by_param.insert(
                        rp.ptx_name.clone(),
                        BufferMeta {
                            buf_id: meta.buf_id,
                            name: meta.name.clone(),
                            access: meta.access,
                            elem_bytes: meta.elem_bytes,
                            dim_cols_const: meta.dim_cols_const,
                            dim_cols_var: meta.dim_cols_var,
                            outer_stride_elems: meta.outer_stride_elems,
                            is_nd_gt2: meta.is_nd_gt2,
                            null_slot_protected: meta.null_slot_protected,
                        },
                    );
                    buffers_by_id.insert(buf_id, meta);
                }
                ParamSpec::Scalar {
                    name,
                    dtype,
                    binds_dim,
                    positive,
                } => {
                    let expr = if let Some(dname) = binds_dim {
                        if let Some(dexpr) = dim_exprs.get(dname) {
                            dexpr.duplicate()
                        } else {
                            return Err(LowerError::contract(
                                1,
                                format!("scalar `{name}` binds undeclared dim `{dname}`"),
                            ));
                        }
                    } else {
                        let min_v = if *positive {
                            Some(1)
                        } else if matches!(
                            dtype,
                            SpecDType::U8 | SpecDType::U16 | SpecDType::U32 | SpecDType::U64
                        ) {
                            Some(0)
                        } else {
                            None
                        };
                        let id = var_table.intern(
                            name.clone(),
                            VarUniformity::Grid,
                            min_v,
                            None,
                            None,
                            false,
                        );
                        expr_var(id, VarScope::CtaUniform)
                    };
                    scalars_by_param.insert(rp.ptx_name.clone(), expr);
                }
            }
        }

        // Collect all shared memory declarations (module-level + entry-level) and compute static size.
        let mut smem_by_name = BTreeMap::new();
        let mut smem_align_by_id = BTreeMap::new();
        let mut computed_static_smem: u32 = 0;
        let all_smem: Vec<&PtxSmemDecl> = module
            .extern_shared
            .iter()
            .chain(entry.shared.iter())
            .collect();
        for (next_region_id, sm) in (0_u32..).zip(all_smem) {
            let Some(elem_bytes) = ptx_type_bytes(&sm.elem_type) else {
                return Err(LowerError::memory(
                    1,
                    format!("unsupported `.shared` element type `.{}`", sm.elem_type),
                ));
            };
            let align = if sm.is_extern { 128 } else { sm.align.max(1) };
            let region_size = if sm.is_extern {
                launch.dynamic_smem_bytes
            } else {
                let sz = sm.count.unwrap_or(0).saturating_mul(elem_bytes);
                computed_static_smem =
                    (computed_static_smem.saturating_add(align - 1)) & !(align - 1);
                computed_static_smem = computed_static_smem.saturating_add(sz);
                sz
            };
            smem_align_by_id.insert(next_region_id, align);
            smem_by_name.insert(
                sm.name.clone(),
                SmemMeta {
                    region_id: next_region_id,
                    name: sm.name.clone(),
                    size_bytes: region_size,
                },
            );
        }

        let launch_contract = LaunchContract {
            target_sm: target_arch,
            cuda_minor_version: launch.cuda_minor_version,
            block_threads,
            static_smem_bytes: launch.static_smem_bytes.max(computed_static_smem),
            dynamic_smem_bytes: launch.dynamic_smem_bytes,
            max_smem_limit: launch.max_smem_limit,
            cluster_ctas: launch.cluster_ctas.max(1),
            non_portable_cluster_optin: launch.non_portable_cluster_optin,
            pdl_enabled: launch.pdl,
            buffers: buffer_contracts,
        };

        let smem_table: BTreeMap<String, (u32, u32)> = smem_by_name
            .iter()
            .map(|(k, v)| (k.clone(), (v.region_id, v.size_bytes)))
            .collect();
        let sites = SiteLoweringTable {
            param_to_spec,
            smem_by_name: smem_table,
            ..SiteLoweringTable::default()
        };

        let ctx = Self {
            spec,
            launch,
            var_table,
            buffers_by_param,
            buffers_by_id,
            scalars_by_param,
            smem_by_name,
            smem_align_by_id,
            mbarriers_by_key: BTreeMap::new(),
            next_mb_id: 0,
            tid_x_var,
            tid_y_var,
            tid_z_var,
            laneid_var,
            warpid_var,
            lane_group_var,
            lane_bit1_var,
            lane_bit0_var,
            ctaid_vars,
            cluster_rank_var,
            path_guards: Vec::new(),
            sites,
        };
        Ok((ctx, launch_contract))
    }

    fn alloc_mbarrier_id(
        &mut self,
        region_id: u32,
        byte_offset: &LinearExpr,
        line: u32,
    ) -> Result<u32, LowerError> {
        let Some(const_off) = expr_as_const(byte_offset) else {
            return Err(LowerError::sync(
                line,
                "canonical mbarrier address must have a static constant shared-memory offset",
            ));
        };
        if const_off < 0 || const_off % 8 != 0 {
            return Err(LowerError::sync(
                line,
                format!("mbarrier offset `{const_off}` must be non-negative and 8-byte aligned"),
            ));
        }
        if let Some(&id) = self.mbarriers_by_key.get(&(region_id, const_off)) {
            return Ok(id);
        }
        let id = self.next_mb_id;
        self.next_mb_id += 1;
        self.mbarriers_by_key.insert((region_id, const_off), id);
        Ok(id)
    }

    fn eval_operand(&self, op: &Operand, env: &SymEnv) -> SymVal {
        match op {
            Operand::ImmInt(v) => SymVal::Linear {
                expr: expr_const(*v),
                width: AddrWidth::U64Offset,
            },
            Operand::ImmF32Bits(_)
            | Operand::ImmF64Bits(_)
            | Operand::Tuple(_)
            | Operand::DualReg(_, _)
            | Operand::Discard => SymVal::Opaque {
                scope: VarScope::CtaUniform,
            },
            Operand::Ident(name) => {
                if let Some(sm) = self.smem_by_name.get(name) {
                    SymVal::SharedPtr {
                        region_id: sm.region_id,
                        byte_offset: expr_const(0),
                        swizzle: None,
                        target_rank: None,
                    }
                } else if let Some(b) = self.buffers_by_param.get(name) {
                    SymVal::GlobalPtr {
                        buf_id: b.buf_id,
                        byte_offset: Some(expr_const(0)),
                        row_col: Some((expr_const(0), expr_const(0))),
                        addr_width: AddrWidth::U64Offset,
                        slot_expr: None,
                    }
                } else if let Some(e) = self.scalars_by_param.get(name) {
                    SymVal::Linear {
                        expr: e.duplicate(),
                        width: AddrWidth::U64Offset,
                    }
                } else {
                    SymVal::Opaque {
                        scope: VarScope::CtaUniform,
                    }
                }
            }
            Operand::Reg(r) => self.eval_reg(r, env),
            Operand::Mem { base, offset } => {
                let base_val = if base.starts_with('%') {
                    self.eval_reg(base, env)
                } else if let Some(sm) = self.smem_by_name.get(base) {
                    SymVal::SharedPtr {
                        region_id: sm.region_id,
                        byte_offset: expr_const(0),
                        swizzle: None,
                        target_rank: None,
                    }
                } else if let Some(b) = self.buffers_by_param.get(base) {
                    SymVal::GlobalPtr {
                        buf_id: b.buf_id,
                        byte_offset: Some(expr_const(0)),
                        row_col: Some((expr_const(0), expr_const(0))),
                        addr_width: AddrWidth::U64Offset,
                        slot_expr: None,
                    }
                } else {
                    SymVal::Opaque {
                        scope: VarScope::ThreadLocal,
                    }
                };
                self.offset_sym(base_val, *offset)
            }
        }
    }

    fn eval_reg(&self, r: &str, env: &SymEnv) -> SymVal {
        let u64_lin = |id, scope| SymVal::Linear {
            expr: expr_var(id, scope),
            width: AddrWidth::U64Offset,
        };
        match r {
            "%tid.x" => u64_lin(self.tid_x_var, VarScope::ThreadLocal),
            "%tid.y" => u64_lin(self.tid_y_var, VarScope::ThreadLocal),
            "%tid.z" => u64_lin(self.tid_z_var, VarScope::ThreadLocal),
            "%ntid.x" => SymVal::Linear {
                expr: expr_const(i64::from(self.launch.block[0])),
                width: AddrWidth::U64Offset,
            },
            "%ntid.y" => SymVal::Linear {
                expr: expr_const(i64::from(self.launch.block[1])),
                width: AddrWidth::U64Offset,
            },
            "%ntid.z" => SymVal::Linear {
                expr: expr_const(i64::from(self.launch.block[2])),
                width: AddrWidth::U64Offset,
            },
            "%laneid" => u64_lin(self.laneid_var, VarScope::ThreadLocal),
            "%warpid" => u64_lin(self.warpid_var, VarScope::ThreadLocal),
            "%ctaid.x" => u64_lin(self.ctaid_vars[0], VarScope::CtaUniform),
            "%ctaid.y" => u64_lin(self.ctaid_vars[1], VarScope::CtaUniform),
            "%ctaid.z" => u64_lin(self.ctaid_vars[2], VarScope::CtaUniform),
            "%cluster_ctarank" => u64_lin(self.cluster_rank_var, VarScope::CtaUniform),
            "%cluster_nctarank" => SymVal::Linear {
                expr: expr_const(i64::from(self.launch.cluster_ctas.max(1))),
                width: AddrWidth::U64Offset,
            },
            _ => env.regs.get(r).cloned().unwrap_or(SymVal::Opaque {
                scope: VarScope::ThreadLocal,
            }),
        }
    }

    fn sym_as_linear(&self, v: &SymVal) -> Option<(LinearExpr, AddrWidth)> {
        match v {
            SymVal::Linear { expr, width } => Some((expr.duplicate(), *width)),
            SymVal::LoadedVal {
                scope,
                sym_var: Some(vid),
                ..
            } => Some((expr_var(*vid, *scope), AddrWidth::U64Offset)),
            _ => None,
        }
    }

    fn offset_sym(&self, base: SymVal, delta: i64) -> SymVal {
        if delta == 0 {
            return base;
        }
        match base {
            SymVal::Linear { expr, width } => SymVal::Linear {
                expr: expr_add(&expr, &expr_const(delta)),
                width,
            },
            SymVal::SharedPtr {
                region_id,
                byte_offset,
                swizzle,
                target_rank,
            } => SymVal::SharedPtr {
                region_id,
                byte_offset: expr_add(&byte_offset, &expr_const(delta)),
                swizzle: if swizzle.is_some() && delta % 16 != 0 {
                    None
                } else {
                    swizzle
                },
                target_rank,
            },
            SymVal::GlobalPtr {
                buf_id,
                byte_offset,
                row_col,
                addr_width,
                slot_expr,
            } => {
                let elem_b = i64::from(
                    self.buffers_by_id
                        .get(&buf_id)
                        .map(|m| m.elem_bytes)
                        .unwrap_or(1),
                );
                let next_rc = row_col.and_then(|(r, c)| {
                    if delta % elem_b == 0 {
                        Some((r, expr_add(&c, &expr_const(delta / elem_b))))
                    } else {
                        None
                    }
                });
                SymVal::GlobalPtr {
                    buf_id,
                    byte_offset: byte_offset.map(|bo| expr_add(&bo, &expr_const(delta))),
                    row_col: next_rc,
                    addr_width,
                    slot_expr,
                }
            }
            other => other,
        }
    }

    fn eval_pred(&self, guard: &PredGuard, env: &SymEnv) -> PredVal {
        let base = env
            .preds
            .get(&guard.pred_reg)
            .cloned()
            .unwrap_or(PredVal::Opaque {
                scope: VarScope::ThreadLocal,
            });
        if guard.negated { base.negated() } else { base }
    }

    fn refine_lane_mask(&self, pred: &PredVal, cur_mask: u32) -> u32 {
        if pred.is_cta_uniform() || self.is_warp_uniform(pred) {
            return cur_mask;
        }
        if let Some(mask) = self.eval_lane_only_pred(pred) {
            return cur_mask & mask;
        }
        0
    }

    fn is_warp_uniform(&self, pred: &PredVal) -> bool {
        match pred {
            PredVal::Const(_) => true,
            PredVal::Cmp(c) => {
                self.expr_is_warp_uniform(&c.lhs) && self.expr_is_warp_uniform(&c.rhs)
            }
            PredVal::And(a, b) | PredVal::Or(a, b) => {
                self.is_warp_uniform(a) && self.is_warp_uniform(b)
            }
            PredVal::Opaque { .. } => false,
        }
    }

    fn expr_is_warp_uniform(&self, e: &LinearExpr) -> bool {
        e.terms
            .iter()
            .all(|t| t.scope == VarScope::CtaUniform || t.var_id == self.warpid_var)
    }

    fn eval_lane_only_pred(&self, pred: &PredVal) -> Option<u32> {
        match pred {
            PredVal::Const(true) => Some(0xFFFF_FFFF),
            PredVal::Const(false) => Some(0),
            PredVal::And(a, b) => Some(self.eval_lane_only_pred(a)? & self.eval_lane_only_pred(b)?),
            PredVal::Or(a, b) => Some(self.eval_lane_only_pred(a)? | self.eval_lane_only_pred(b)?),
            PredVal::Cmp(c) => {
                let mut mask = 0u32;
                for lane in 0..32i64 {
                    let lv = self.eval_lane_only_expr(&c.lhs, lane)?;
                    let rv = self.eval_lane_only_expr(&c.rhs, lane)?;
                    let ok = match c.op {
                        CmpOp::Eq => lv == rv,
                        CmpOp::Ne => lv != rv,
                        CmpOp::Lt => lv < rv,
                        CmpOp::Le => lv <= rv,
                        CmpOp::Gt => lv > rv,
                        CmpOp::Ge => lv >= rv,
                    };
                    if ok {
                        mask |= 1u32 << (lane as u32);
                    }
                }
                Some(mask)
            }
            PredVal::Opaque { .. } => None,
        }
    }

    fn eval_lane_only_expr(&self, e: &LinearExpr, lane: i64) -> Option<i64> {
        let single_warp =
            self.launch.block[1] == 1 && self.launch.block[2] == 1 && self.launch.block[0] <= 32;
        let mut val = e.constant;
        for t in &e.terms {
            let term_v =
                if t.var_id == self.laneid_var || (single_warp && t.var_id == self.tid_x_var) {
                    lane
                } else if t.var_id == self.lane_group_var {
                    lane >> 2
                } else if t.var_id == self.lane_bit1_var {
                    (lane >> 1) & 1
                } else if t.var_id == self.lane_bit0_var {
                    lane & 1
                } else {
                    return None;
                };
            val = val.checked_add(t.coeff.checked_mul(term_v)?)?;
        }
        Some(val)
    }

    /// Lowers a single PTX instruction (unguarded) strictly against the canonical allowlist.
    fn lower_inst(
        &mut self,
        inst: &PtxInst,
        env: &mut SymEnv,
        out: &mut Vec<CoreStmt>,
        in_mbarrier_spin: bool,
    ) -> Result<(), LowerError> {
        let site_id = inst.line;
        let op = inst.opcode.as_str();

        // 1. Explicit forbidden-ISA markers forwarded directly to verikernel-core.
        if op.starts_with("tcgen05") {
            out.push(CoreStmt::Inst {
                site_id,
                inst: CoreInst::ForbiddenTcgen05,
            });
            return Ok(());
        }
        if op == "alloca" {
            out.push(CoreStmt::Inst {
                site_id,
                inst: CoreInst::ForbiddenDynamicAlloca,
            });
            return Ok(());
        }

        // 2. Return / exit.
        if op == "ret" || op == "exit" {
            out.push(CoreStmt::Inst {
                site_id,
                inst: CoreInst::Return,
            });
            return Ok(());
        }

        // 3. PDL griddepcontrol.
        if op == "griddepcontrol" {
            if inst.has_modifier("wait") {
                out.push(CoreStmt::Inst {
                    site_id,
                    inst: CoreInst::GridDepWait,
                });
                return Ok(());
            }
            if inst.has_modifier("launch_dependents") {
                return Ok(());
            }
            return Err(LowerError::contract(
                site_id,
                format!(
                    "unsupported griddepcontrol modifier `{}`",
                    inst.full_mnemonic()
                ),
            ));
        }

        // 4. CTA & Cluster barriers (strict: reject bar.arrive, bar.warp.sync, partial thread count).
        if op == "bar" || op == "barrier" {
            if inst.has_modifier("cluster") {
                if inst.has_modifier("arrive") {
                    out.push(CoreStmt::Inst {
                        site_id,
                        inst: CoreInst::ClusterBarrierArrive,
                    });
                    return Ok(());
                }
                if inst.has_modifier("wait") {
                    out.push(CoreStmt::Inst {
                        site_id,
                        inst: CoreInst::ClusterBarrierWait,
                    });
                    return Ok(());
                }
                return Err(LowerError::sync(
                    site_id,
                    format!("unsupported cluster barrier `{}`", inst.full_mnemonic()),
                ));
            }
            if inst.has_modifier("sync") && !inst.has_modifier("warp") && inst.operands.len() == 1 {
                out.push(CoreStmt::Inst {
                    site_id,
                    inst: CoreInst::BarSync,
                });
                return Ok(());
            }
            return Err(LowerError::sync(
                site_id,
                format!(
                    "non-CTA or partial-count barrier `{}` is forbidden in canonical PTX",
                    inst.full_mnemonic()
                ),
            ));
        }

        // 5. Fence (`fence.mbarrier_init.release.cluster` or memory fence).
        if op == "fence" {
            if inst.has_modifier("mbarrier_init") {
                out.push(CoreStmt::Inst {
                    site_id,
                    inst: CoreInst::MbarrierInitFence,
                });
            }
            return Ok(());
        }

        // 6. `elect.sync dst_reg|dst_pred, membermask;`
        if op == "elect" {
            if !inst.has_modifier("sync") {
                return Err(LowerError::sync(
                    site_id,
                    format!("unsupported elect variant `{}`", inst.full_mnemonic()),
                ));
            }
            let mask = self.extract_last_u32_imm(inst, env).ok_or_else(|| {
                LowerError::sync(site_id, "elect.sync requires a constant 32-bit membermask")
            })?;
            if mask == 0 || (env.active_lanes_mask & mask) != mask {
                return Err(LowerError::sync(
                    site_id,
                    format!(
                        "elect.sync membermask 0x{mask:08x} is not a non-empty subset of active lanes 0x{:08x}",
                        env.active_lanes_mask
                    ),
                ));
            }
            let elected_lane = i64::from(mask.trailing_zeros());
            let elected_pred = PredVal::Cmp(LinearCmp {
                lhs: expr_var(self.laneid_var, VarScope::ThreadLocal),
                op: CmpOp::Eq,
                rhs: expr_const(elected_lane),
            });
            match inst.operands.first() {
                Some(Operand::DualReg(r_mask, p_elect)) => {
                    if r_mask != "_" {
                        env.regs.insert(
                            r_mask.clone(),
                            SymVal::Linear {
                                expr: expr_const(i64::from(mask)),
                                width: AddrWidth::U64Offset,
                            },
                        );
                    }
                    if p_elect != "_" {
                        env.preds.insert(p_elect.clone(), elected_pred);
                    }
                }
                Some(Operand::Reg(p_elect)) => {
                    env.preds.insert(p_elect.clone(), elected_pred);
                }
                _ => {
                    return Err(LowerError::sync(
                        site_id,
                        "elect.sync missing destination register/predicate operand",
                    ));
                }
            }
            return Ok(());
        }

        // 7. `mbarrier.*` family (bare `try_wait` outside spin-loop is strictly forbidden!).
        if op == "mbarrier" {
            return self.lower_mbarrier(inst, env, out, in_mbarrier_spin);
        }

        // 8. `cp.async.*` family (reject `cp.async.bulk*` TMA fail-closed).
        if op == "cp" {
            if !inst.has_modifier("async") || inst.has_modifier("bulk") {
                return Err(LowerError::contract(
                    site_id,
                    format!(
                        "unsupported cp variant `{}` in canonical PTX",
                        inst.full_mnemonic()
                    ),
                ));
            }
            return self.lower_cp_async(inst, env, out);
        }

        // 9. `ld.*` and `st.*` memory instructions.
        if op == "ld" {
            return self.lower_load(inst, env, out);
        }
        if op == "st" {
            return self.lower_store(inst, env, out);
        }

        // 10. `shfl.sync.*`
        if op == "shfl" {
            if !inst.has_modifier("sync") {
                return Err(LowerError::sync(
                    site_id,
                    format!(
                        "non-sync shuffle `{}` is forbidden on Blackwell ITS",
                        inst.full_mnemonic()
                    ),
                ));
            }
            let membermask = self.extract_last_u32_imm(inst, env).ok_or_else(|| {
                LowerError::sync(site_id, "shfl.sync requires a constant 32-bit membermask")
            })?;
            let subwarp_width = self.extract_shfl_subwarp_width(inst, env)?;
            out.push(CoreStmt::Inst {
                site_id,
                inst: CoreInst::ShflSync {
                    membermask,
                    active_lanes_mask: env.active_lanes_mask,
                    subwarp_width,
                },
            });
            if let Some(dst) = inst.operands.first() {
                env.invalidate_dst(dst, VarScope::ThreadLocal);
            }
            return Ok(());
        }

        // 11. `ldmatrix.sync.aligned.*`
        if op == "ldmatrix" {
            return self.lower_ldmatrix(inst, env, out);
        }

        // 12. `mma.sync.aligned.*`
        if op == "mma" {
            return self.lower_mma(inst, env, out);
        }

        // 13. `mapa.shared::cluster` (fail-closed target rank lowering & bounds recording).
        if op == "mapa" {
            return self.lower_mapa(inst, env);
        }

        // 14. `createpolicy` (CUDA L2 cache-hint policy — unsafe pre-CUDA 13.4).
        if op == "createpolicy" {
            if inst.modifiers.iter().any(|m| m.contains("L2::evict_first")) {
                if self.launch.cuda_minor_version < 4 {
                    return Err(LowerError::contract(
                        site_id,
                        "createpolicy L2::evict_first is unsafe before CUDA 13.4",
                    ));
                }
                if let Some(Operand::Reg(dst)) = inst.operands.first() {
                    env.regs.insert(dst.clone(), SymVal::CachePolicyEvictFirst);
                }
                return Ok(());
            }
            return Err(LowerError::contract(
                site_id,
                format!("unsupported createpolicy `{}`", inst.full_mnemonic()),
            ));
        }

        // 14. Strict pure-ALU allowlist (ANY other opcode fails closed!).
        if is_allowed_pure_alu(op) {
            self.update_dataflow(inst, env);
            return Ok(());
        }

        Err(LowerError::contract(
            site_id,
            format!(
                "instruction `{}` is outside the canonical sm_120/sm_120a PTX subset",
                inst.full_mnemonic()
            ),
        ))
    }

    fn lower_mbarrier(
        &mut self,
        inst: &PtxInst,
        env: &mut SymEnv,
        out: &mut Vec<CoreStmt>,
        in_mbarrier_spin: bool,
    ) -> Result<(), LowerError> {
        let site_id = inst.line;
        if inst.has_modifier("init") {
            let (region_id, byte_offset, _, _) =
                self.resolve_shared_addr_op(inst.operands.first(), env, site_id)?;
            let arrive_cnt = inst
                .operands
                .get(1)
                .and_then(|o| self.sym_as_linear(&self.eval_operand(o, env)))
                .and_then(|(e, _)| expr_as_const(&e));
            if arrive_cnt != Some(1) {
                return Err(LowerError::sync(
                    site_id,
                    "canonical mbarrier.init requires constant arrive count 1",
                ));
            }
            let mb_id = self.alloc_mbarrier_id(region_id, &byte_offset, site_id)?;
            // Never overwrite the base register's `SharedPtr`! Other offsets from the same base stay distinct.
            out.push(CoreStmt::Inst {
                site_id,
                inst: CoreInst::MbarrierInit { mb_id },
            });
            return Ok(());
        }
        if inst.has_modifier("arrive") && inst.has_modifier("expect_tx") {
            let addr_op = inst
                .operands
                .iter()
                .find(|o| matches!(o, Operand::Mem { .. }))
                .or_else(|| inst.operands.get(1));
            let (region_id, byte_offset, _, _) =
                self.resolve_shared_addr_op(addr_op, env, site_id)?;
            let mb_id = self.alloc_mbarrier_id(region_id, &byte_offset, site_id)?;
            let tx_bytes = self.extract_last_u32_imm(inst, env).ok_or_else(|| {
                LowerError::sync(
                    site_id,
                    "mbarrier.arrive.expect_tx requires a constant byte count",
                )
            })?;
            out.push(CoreStmt::Inst {
                site_id,
                inst: CoreInst::MbarrierArriveExpectTx { mb_id, tx_bytes },
            });
            return Ok(());
        }
        if inst.has_modifier("try_wait") {
            if !in_mbarrier_spin {
                return Err(LowerError::sync(
                    site_id,
                    "bare mbarrier.try_wait outside a verified spin-wait loop is forbidden",
                ));
            }
            let addr_op = inst
                .operands
                .iter()
                .find(|o| matches!(o, Operand::Mem { .. }))
                .or_else(|| inst.operands.get(1));
            let (region_id, byte_offset, _, _) =
                self.resolve_shared_addr_op(addr_op, env, site_id)?;
            let mb_id = self.alloc_mbarrier_id(region_id, &byte_offset, site_id)?;
            let parity = match inst.operands.last().map(|o| self.eval_operand(o, env)) {
                Some(SymVal::ParityToggle) => ParityMode::Toggle,
                Some(SymVal::Linear { expr, .. }) => match expr_as_const(&expr) {
                    Some(0) => ParityMode::Fixed(0),
                    Some(1) => ParityMode::Fixed(1),
                    _ => {
                        return Err(LowerError::sync(
                            site_id,
                            "mbarrier.try_wait.parity requires constant 0/1 or loop-toggled parity",
                        ));
                    }
                },
                _ => {
                    return Err(LowerError::sync(
                        site_id,
                        "mbarrier.try_wait.parity has non-canonical parity operand",
                    ));
                }
            };
            if let Some(Operand::Reg(p)) = inst.operands.first() {
                env.preds.insert(
                    p.clone(),
                    PredVal::Opaque {
                        scope: VarScope::CtaUniform,
                    },
                );
            }
            out.push(CoreStmt::Inst {
                site_id,
                inst: CoreInst::MbarrierTryWait { mb_id, parity },
            });
            return Ok(());
        }
        Err(LowerError::sync(
            site_id,
            format!("unsupported mbarrier variant `{}`", inst.full_mnemonic()),
        ))
    }

    fn lower_cp_async(
        &mut self,
        inst: &PtxInst,
        env: &SymEnv,
        out: &mut Vec<CoreStmt>,
    ) -> Result<(), LowerError> {
        let site_id = inst.line;
        if inst.has_modifier("commit_group") {
            out.push(CoreStmt::Inst {
                site_id,
                inst: CoreInst::CpAsyncCommit,
            });
            return Ok(());
        }
        if inst.has_modifier("wait_group") {
            let max_pending = self.extract_last_u32_imm(inst, env).ok_or_else(|| {
                LowerError::sync(
                    site_id,
                    "cp.async.wait_group requires a constant pending-group count",
                )
            })?;
            out.push(CoreStmt::Inst {
                site_id,
                inst: CoreInst::CpAsyncWaitGroup { max_pending },
            });
            return Ok(());
        }
        if inst.has_modifier("wait_all") {
            out.push(CoreStmt::Inst {
                site_id,
                inst: CoreInst::CpAsyncWaitGroup { max_pending: 0 },
            });
            return Ok(());
        }
        if inst.modifiers.iter().any(|m| m.contains("L2::cache_hint"))
            && self.launch.cuda_minor_version < 4
        {
            return Err(LowerError::contract(
                site_id,
                "cp.async L2::cache_hint is unsafe before CUDA 13.4",
            ));
        }
        let (dst_region_id, dst_byte_offset, dst_sw, _) =
            self.resolve_shared_addr_op(inst.operands.first(), env, site_id)?;
        let dst_width_bytes = match inst.operands.get(2).map(|o| self.eval_operand(o, env)) {
            Some(SymVal::Linear { expr, .. }) => expr_as_const(&expr)
                .and_then(|v| u32::try_from(v).ok())
                .filter(|&v| matches!(v, 4 | 8 | 16))
                .ok_or_else(|| {
                    LowerError::contract(
                        site_id,
                        "cp.async transfer size must be constant 4, 8, or 16 bytes",
                    )
                })?,
            _ => {
                return Err(LowerError::contract(
                    site_id,
                    "cp.async requires constant byte size operand",
                ));
            }
        };
        let src_sym = inst.operands.get(1).map(|o| self.eval_operand(o, env));
        let (buf_id, src_row, src_col, width_elems, addr_width, _) =
            self.decompose_global_ptr(src_sym, dst_width_bytes);
        let src_buf_name = self
            .buffers_by_id
            .get(&buf_id)
            .map(|m| m.name.clone())
            .unwrap_or_default();
        let (dst_swizzle, dst_swizzle_row) = match dst_sw.as_ref() {
            Some(s) => (s.kind, s.row_expr.as_ref().map(LinearExpr::duplicate)),
            None => (SwizzleKind::Linear, None),
        };
        self.sites.cp_async_sites.insert(
            site_id,
            CpAsyncSiteMeta {
                src_buf_id: buf_id,
                src_buf_name,
                src_row: src_row.duplicate(),
                src_col: src_col.duplicate(),
                width_elems,
                dst_region_id,
                dst_byte_offset: dst_byte_offset.duplicate(),
                dst_width_bytes,
                dst_swizzle: dst_sw.as_ref().map(|s| (s.kind, s.row_bytes)),
                guards: self.path_guards.iter().map(LinearCmp::duplicate).collect(),
            },
        );
        out.push(CoreStmt::Inst {
            site_id,
            inst: CoreInst::CpAsync {
                buf_id,
                src_row,
                src_col,
                width_elems,
                addr_width,
                dst_region_id,
                dst_byte_offset,
                dst_width_bytes,
                dst_swizzle,
                dst_swizzle_row,
            },
        });
        Ok(())
    }

    fn lower_load(
        &mut self,
        inst: &PtxInst,
        env: &mut SymEnv,
        out: &mut Vec<CoreStmt>,
    ) -> Result<(), LowerError> {
        let site_id = inst.line;
        if inst.has_modifier("param") {
            let (Some(Operand::Reg(dst)), Some(Operand::Mem { base, offset })) =
                (inst.operands.first(), inst.operands.get(1))
            else {
                return Err(LowerError::contract(
                    site_id,
                    "malformed ld.param instruction",
                ));
            };
            let base_sym = if let Some(b) = self.buffers_by_param.get(base) {
                SymVal::GlobalPtr {
                    buf_id: b.buf_id,
                    byte_offset: Some(expr_const(*offset)),
                    row_col: Some((expr_const(0), expr_const(0))),
                    addr_width: AddrWidth::U64Offset,
                    slot_expr: None,
                }
            } else if let Some(sc) = self.scalars_by_param.get(base) {
                SymVal::Linear {
                    expr: sc.duplicate(),
                    width: AddrWidth::U64Offset,
                }
            } else {
                return Err(LowerError::contract(
                    site_id,
                    format!("ld.param references unknown parameter `{base}`"),
                ));
            };
            env.regs.insert(dst.clone(), base_sym);
            return Ok(());
        }

        let is_global = inst.has_modifier("global");
        let is_shared = inst
            .modifiers
            .iter()
            .any(|m| m == "shared" || m.starts_with("shared::"));
        if inst.has_modifier("local") || inst.has_modifier("const") {
            return Err(LowerError::contract(
                site_id,
                format!(
                    "memory space in `{}` is outside canonical sm_120 PTX subset",
                    inst.full_mnemonic()
                ),
            ));
        }
        if !is_global && !is_shared {
            out.push(CoreStmt::Inst {
                site_id,
                inst: CoreInst::ForbiddenGenericPointer,
            });
            return Ok(());
        }

        let width_bytes = ptx_load_store_bytes(inst).ok_or_else(|| {
            LowerError::contract(
                site_id,
                format!(
                    "cannot decode load byte width for `{}`",
                    inst.full_mnemonic()
                ),
            )
        })?;

        if is_global {
            let has_evict_policy =
                inst.modifiers.iter().any(|m| m.contains("L2::cache_hint"))
                    || inst.operands.iter().skip(2).any(|o| {
                        matches!(self.eval_operand(o, env), SymVal::CachePolicyEvictFirst)
                    });
            let cache_hint = if has_evict_policy {
                CacheHint::L2EvictFirst
            } else if inst.modifiers.iter().any(|m| m.contains("L2::256B")) {
                CacheHint::L2Prefetch256B
            } else if inst.has_modifier("cs") || inst.has_modifier("lu") {
                CacheHint::NoAllocate
            } else {
                CacheHint::None
            };
            let addr_sym = inst.operands.get(1).map(|o| self.eval_operand(o, env));
            let addr_uniform = sym_scope_opt(addr_sym.as_ref()) == VarScope::CtaUniform;
            let addr_is_resolved_ptr = matches!(
                addr_sym.as_ref(),
                Some(SymVal::GlobalPtr {
                    byte_offset,
                    row_col,
                    ..
                }) if byte_offset.is_some() || row_col.is_some()
            );
            let (buf_id, row, col, width_elems, addr_width, _) =
                self.decompose_global_ptr(addr_sym, width_bytes);
            let (buf_name, buf_is_in, buf_elem_bytes) = self
                .buffers_by_id
                .get(&buf_id)
                .map(|m| (m.name.clone(), m.access == BufferAccess::In, m.elem_bytes))
                .unwrap_or_else(|| (String::new(), false, 0));
            self.sites.global_sites.insert(
                site_id,
                GlobalSiteMeta {
                    buf_id,
                    buf_name,
                    row: row.duplicate(),
                    col: col.duplicate(),
                    width_elems,
                    width_bytes,
                    guards: self.path_guards.iter().map(LinearCmp::duplicate).collect(),
                    is_store: false,
                },
            );
            let load_coord = row.duplicate();
            let origin_row = row.duplicate();
            let origin_col = col.duplicate();
            out.push(CoreStmt::Inst {
                site_id,
                inst: CoreInst::GlobalLoad {
                    buf_id,
                    row,
                    col,
                    width_elems,
                    addr_width,
                    cache_hint,
                },
            });
            let scope = if addr_uniform {
                VarScope::CtaUniform
            } else {
                VarScope::ThreadLocal
            };
            if let Some(dst_op) = inst.operands.first() {
                match dst_op {
                    Operand::Reg(dst) => {
                        let sym_var = if is_integer_ptx_inst(inst) {
                            let min_v = if is_unsigned_ptx_inst(inst) {
                                Some(0)
                            } else {
                                None
                            };
                            let vid = self.var_table.fresh(
                                "load",
                                VarUniformity::from_scope(scope),
                                min_v,
                                None,
                                None,
                            );
                            let signedness_ok = match self.var_table.buf_elem_invariant(buf_id) {
                                Some(BufferElemInvariant::UniqueExcept { value }) if value < 0 => {
                                    !is_unsigned_ptx_inst(inst)
                                }
                                _ => true,
                            };
                            if buf_id != u32::MAX
                                && buf_is_in
                                && addr_is_resolved_ptr
                                && width_elems == 1
                                && width_bytes == buf_elem_bytes
                                && signedness_ok
                            {
                                self.var_table.set_array_read(
                                    vid,
                                    ArrayReadOrigin {
                                        src_buf_id: buf_id,
                                        row: origin_row,
                                        col: origin_col,
                                    },
                                );
                            }
                            Some(vid)
                        } else {
                            None
                        };
                        env.regs.insert(
                            dst.clone(),
                            SymVal::LoadedVal {
                                scope,
                                coord: Some(load_coord),
                                sym_var,
                            },
                        );
                    }
                    other => env.invalidate_dst(other, scope),
                }
            }
            return Ok(());
        }

        // Shared load
        let (region_id, byte_offset, inferred_swizzle, target_rank) =
            self.resolve_shared_addr_op(inst.operands.get(1), env, site_id)?;
        let addr_uniform = byte_offset.is_cta_uniform();
        let load_coord = byte_offset.duplicate();
        let (swizzle, swizzle_row) = match inferred_swizzle.as_ref() {
            Some(s) => (s.kind, s.row_expr.as_ref().map(LinearExpr::duplicate)),
            None => (SwizzleKind::Linear, None),
        };
        self.sites.shared_sites.insert(
            site_id,
            SharedSiteMeta {
                region_id,
                byte_offset: byte_offset.duplicate(),
                width_bytes,
                swizzle: inferred_swizzle.as_ref().map(|s| (s.kind, 0, s.row_bytes)),
                dest_rank: target_rank,
                mbar_dest_rank: None,
                is_store: false,
                is_cluster_async: false,
            },
        );
        out.push(CoreStmt::Inst {
            site_id,
            inst: CoreInst::SharedLoad {
                region_id,
                byte_offset,
                width_bytes,
                swizzle,
                swizzle_row,
            },
        });
        let scope = if addr_uniform {
            VarScope::CtaUniform
        } else {
            VarScope::ThreadLocal
        };
        if let Some(dst_op) = inst.operands.first() {
            match dst_op {
                Operand::Reg(dst) => {
                    env.regs.insert(
                        dst.clone(),
                        SymVal::LoadedVal {
                            scope,
                            coord: Some(load_coord),
                            sym_var: None,
                        },
                    );
                }
                other => env.invalidate_dst(other, scope),
            }
        }
        Ok(())
    }

    fn lower_store(
        &mut self,
        inst: &PtxInst,
        env: &SymEnv,
        out: &mut Vec<CoreStmt>,
    ) -> Result<(), LowerError> {
        let site_id = inst.line;
        let is_global = inst.has_modifier("global");
        let is_cluster_async =
            inst.has_modifier("async") && inst.modifiers.iter().any(|m| m == "shared::cluster");
        let is_shared = inst
            .modifiers
            .iter()
            .any(|m| m == "shared" || m.starts_with("shared::"));

        if inst.has_modifier("local") {
            return Err(LowerError::contract(
                site_id,
                format!(
                    "local store `{}` is outside canonical sm_120 PTX subset",
                    inst.full_mnemonic()
                ),
            ));
        }
        if !is_global && !is_shared {
            out.push(CoreStmt::Inst {
                site_id,
                inst: CoreInst::ForbiddenGenericPointer,
            });
            return Ok(());
        }

        let width_bytes = ptx_load_store_bytes(inst).ok_or_else(|| {
            LowerError::contract(
                site_id,
                format!(
                    "cannot decode store byte width for `{}`",
                    inst.full_mnemonic()
                ),
            )
        })?;

        if is_cluster_async {
            let (region_id, byte_offset, inferred_swizzle, dest_rank) =
                self.resolve_shared_addr_op(inst.operands.first(), env, site_id)?;
            let (mb_region, mb_off, _, mbar_dest_rank) =
                self.resolve_shared_addr_op(inst.operands.last(), env, site_id)?;
            if dest_rank != mbar_dest_rank {
                return Err(LowerError::sync(
                    site_id,
                    "st.async.shared::cluster payload and mbarrier target CTA ranks disagree",
                ));
            }
            let mb_id = self.alloc_mbarrier_id(mb_region, &mb_off, site_id)?;
            let (swizzle, swizzle_row) = match inferred_swizzle.as_ref() {
                Some(s) => (s.kind, s.row_expr.as_ref().map(LinearExpr::duplicate)),
                None => (SwizzleKind::Linear, None),
            };
            let dest_rank_core = dest_rank.as_ref().map(LinearExpr::duplicate);
            self.sites.shared_sites.insert(
                site_id,
                SharedSiteMeta {
                    region_id,
                    byte_offset: byte_offset.duplicate(),
                    width_bytes,
                    swizzle: inferred_swizzle.as_ref().map(|s| (s.kind, 0, s.row_bytes)),
                    dest_rank,
                    mbar_dest_rank,
                    is_store: true,
                    is_cluster_async: true,
                },
            );
            out.push(CoreStmt::Inst {
                site_id,
                inst: CoreInst::ClusterStoreAsync {
                    region_id,
                    mb_id,
                    byte_offset,
                    width_bytes,
                    swizzle,
                    swizzle_row,
                    dest_rank: dest_rank_core,
                },
            });
            return Ok(());
        }

        if is_global {
            if inst.modifiers.iter().any(|m| m.contains("L2::cache_hint"))
                && self.launch.cuda_minor_version < 4
            {
                return Err(LowerError::contract(
                    site_id,
                    "st.global L2::cache_hint is unsafe before CUDA 13.4",
                ));
            }
            let addr_sym = inst.operands.first().map(|o| self.eval_operand(o, env));
            let (buf_id, row, col, width_elems, addr_width, slot_expr) =
                self.decompose_global_ptr(addr_sym, width_bytes);
            let buf_name = self
                .buffers_by_id
                .get(&buf_id)
                .map(|m| m.name.clone())
                .unwrap_or_default();
            self.sites.global_sites.insert(
                site_id,
                GlobalSiteMeta {
                    buf_id,
                    buf_name,
                    row: row.duplicate(),
                    col: col.duplicate(),
                    width_elems,
                    width_bytes,
                    guards: self.path_guards.iter().map(LinearCmp::duplicate).collect(),
                    is_store: true,
                },
            );
            out.push(CoreStmt::Inst {
                site_id,
                inst: CoreInst::GlobalStore {
                    buf_id,
                    row,
                    col,
                    width_elems,
                    addr_width,
                    slot_expr,
                },
            });
            return Ok(());
        }

        let (region_id, byte_offset, inferred_swizzle, target_rank) =
            self.resolve_shared_addr_op(inst.operands.first(), env, site_id)?;
        let (swizzle, swizzle_row) = match inferred_swizzle.as_ref() {
            Some(s) => (s.kind, s.row_expr.as_ref().map(LinearExpr::duplicate)),
            None => (SwizzleKind::Linear, None),
        };
        self.sites.shared_sites.insert(
            site_id,
            SharedSiteMeta {
                region_id,
                byte_offset: byte_offset.duplicate(),
                width_bytes,
                swizzle: inferred_swizzle.as_ref().map(|s| (s.kind, 0, s.row_bytes)),
                dest_rank: target_rank,
                mbar_dest_rank: None,
                is_store: true,
                is_cluster_async: false,
            },
        );
        out.push(CoreStmt::Inst {
            site_id,
            inst: CoreInst::SharedStore {
                region_id,
                byte_offset,
                width_bytes,
                swizzle,
                swizzle_row,
            },
        });
        Ok(())
    }

    fn lower_ldmatrix(
        &mut self,
        inst: &PtxInst,
        env: &mut SymEnv,
        out: &mut Vec<CoreStmt>,
    ) -> Result<(), LowerError> {
        let site_id = inst.line;
        if !inst.has_modifier("sync") || !inst.has_modifier("aligned") {
            return Err(LowerError::sync(
                site_id,
                format!("non-canonical ldmatrix `{}`", inst.full_mnemonic()),
            ));
        }
        let (region_id, byte_offset, inferred_swizzle, target_rank) =
            self.resolve_shared_addr_op(inst.operands.get(1), env, site_id)?;

        // Derive swizzle strictly from PTX address arithmetic (NEVER default to Xor128B or trust hints).
        let (swizzle, row_bytes, swizzle_row) = if let Some(sw) = inferred_swizzle {
            (sw.kind, sw.row_bytes, sw.row_expr)
        } else if let Some(rb) = infer_linear_smem_row_bytes(&byte_offset) {
            (SwizzleKind::Linear, rb, None)
        } else {
            return Err(LowerError::memory(
                site_id,
                "ldmatrix shared address has unproven row stride or unverified swizzle formula",
            ));
        };
        let (tile_rows, addr_lanes) = if inst.has_modifier("x4") {
            (16, 32)
        } else if inst.has_modifier("x2") {
            (16, 16)
        } else {
            (8, 8)
        };
        self.sites.shared_sites.insert(
            site_id,
            SharedSiteMeta {
                region_id,
                byte_offset: byte_offset.duplicate(),
                width_bytes: 16,
                swizzle: Some((swizzle, tile_rows, row_bytes)),
                dest_rank: target_rank,
                mbar_dest_rank: None,
                is_store: false,
                is_cluster_async: false,
            },
        );

        out.push(CoreStmt::Inst {
            site_id,
            inst: CoreInst::LdMatrix {
                region_id,
                byte_offset,
                width_bytes: 16,
                membermask: 0xFFFF_FFFF,
                active_lanes_mask: env.active_lanes_mask,
                swizzle,
                swizzle_row,
                tile_rows,
                row_bytes,
                addr_lanes,
            },
        });
        if let Some(dst) = inst.operands.first() {
            env.invalidate_dst(dst, VarScope::ThreadLocal);
        }
        Ok(())
    }

    fn lower_mma(
        &mut self,
        inst: &PtxInst,
        env: &mut SymEnv,
        out: &mut Vec<CoreStmt>,
    ) -> Result<(), LowerError> {
        let site_id = inst.line;
        let desc =
            MmaDescriptor::parse(inst).map_err(|message| LowerError::contract(site_id, message))?;

        // Enforce `OpSpec.numerics.min_acc_dtype` policy against the positional D accumulator type.
        if self.spec.numerics.min_acc_dtype == SpecDType::F32 && desc.d_dtype != DType::F32 {
            return Err(LowerError::numerics(
                site_id,
                format!(
                    "MMA accumulator dtype `{:?}` is narrower than OpSpec.numerics.min_acc_dtype (f32)",
                    desc.d_dtype
                ),
            ));
        }

        let lane_expr = expr_var(self.laneid_var, VarScope::ThreadLocal);
        let (sfa_row_expr, sfb_col_expr) = self.extract_mma_scale_exprs(inst, desc.kind, env);

        out.push(CoreStmt::Inst {
            site_id,
            inst: CoreInst::MmaSync {
                kind: desc.kind,
                membermask: 0xFFFF_FFFF,
                active_lanes_mask: env.active_lanes_mask,
                acc_dtype: desc.d_dtype,
                lane_expr,
                sfa_row_expr,
                sfb_col_expr,
            },
        });
        if let Some(dst) = inst.operands.first() {
            env.invalidate_dst(dst, VarScope::ThreadLocal);
        }
        Ok(())
    }

    fn extract_mma_scale_exprs(
        &mut self,
        inst: &PtxInst,
        kind: MmaKind,
        env: &SymEnv,
    ) -> (LinearExpr, LinearExpr) {
        if !matches!(kind, MmaKind::M16N8K32MxFp8 | MmaKind::M16N8K64NvFp4) {
            return (expr_const(0), expr_const(0));
        }
        // Extract load-coordinate provenance from scale registers `sfa` (op 4) and `sfb` (op 6).
        // If provenance is missing, emit an UNCONSTRAINED fresh variable (no fake `[0,15]` bounds!)
        // so dual-SMT fails closed rather than silently passing.
        let sfa_row = match inst.operands.get(4).map(|o| self.eval_operand(o, env)) {
            Some(SymVal::LoadedVal { coord: Some(c), .. }) => c,
            Some(SymVal::Linear { expr, .. }) => expr,
            _ => {
                let id =
                    self.var_table
                        .fresh("unk_sfa_row", VarUniformity::Thread, None, None, None);
                expr_var(id, VarScope::ThreadLocal)
            }
        };
        let sfb_col = match inst.operands.get(6).map(|o| self.eval_operand(o, env)) {
            Some(SymVal::LoadedVal { coord: Some(c), .. }) => c,
            Some(SymVal::Linear { expr, .. }) => expr,
            _ => {
                let id =
                    self.var_table
                        .fresh("unk_sfb_col", VarUniformity::Thread, None, None, None);
                expr_var(id, VarScope::ThreadLocal)
            }
        };
        (sfa_row, sfb_col)
    }

    fn lower_mapa(&mut self, inst: &PtxInst, env: &mut SymEnv) -> Result<(), LowerError> {
        let site_id = inst.line;
        let Some(Operand::Reg(dst)) = inst.operands.first() else {
            return Err(LowerError::memory(
                site_id,
                "mapa requires a destination register operand",
            ));
        };
        let Some(src_op) = inst.operands.get(1) else {
            return Err(LowerError::memory(
                site_id,
                "mapa missing source shared-memory pointer operand",
            ));
        };
        let Some(rank_op) = inst.operands.get(2) else {
            return Err(LowerError::memory(
                site_id,
                "mapa missing target cluster CTA rank operand",
            ));
        };
        let SymVal::SharedPtr {
            region_id,
            byte_offset,
            swizzle,
            ..
        } = self.eval_operand(src_op, env)
        else {
            return Err(LowerError::memory(
                site_id,
                format!("mapa source `{src_op}` does not derive from a declared .shared symbol"),
            ));
        };
        let Some((rank_expr, _)) = self.sym_as_linear(&self.eval_operand(rank_op, env)) else {
            return Err(LowerError::memory(
                site_id,
                format!("mapa target CTA rank `{rank_op}` is non-affine or opaque"),
            ));
        };
        self.sites.mapa_sites.insert(
            site_id,
            (
                rank_expr.duplicate(),
                self.path_guards.iter().map(LinearCmp::duplicate).collect(),
            ),
        );
        env.regs.insert(
            dst.clone(),
            SymVal::SharedPtr {
                region_id,
                byte_offset,
                swizzle,
                target_rank: Some(rank_expr),
            },
        );
        Ok(())
    }

    fn update_dataflow(&mut self, inst: &PtxInst, env: &mut SymEnv) {
        let op = inst.opcode.as_str();
        let Some(dst_op) = inst.operands.first() else {
            return;
        };
        let Operand::Reg(dst) = dst_op else {
            env.invalidate_dst(dst_op, VarScope::ThreadLocal);
            return;
        };
        let dst = dst.clone();

        match op {
            "mov" | "cvt" | "cvta" => {
                if op == "cvta" && inst.modifiers.iter().any(|m| m.starts_with("shared")) {
                    if let Some(src_op) = inst.operands.get(1) {
                        let v = self.eval_operand(src_op, env);
                        env.regs.insert(dst, v);
                    }
                    return;
                }
                let Some(src_op) = inst.operands.get(1) else {
                    env.regs.insert(
                        dst,
                        SymVal::Opaque {
                            scope: VarScope::ThreadLocal,
                        },
                    );
                    return;
                };
                let v = self.eval_operand(src_op, env);
                if op == "mov" {
                    env.regs.insert(dst, v);
                    return;
                }
                if op == "cvt" {
                    let is_widening_u64 = inst
                        .modifiers
                        .windows(2)
                        .any(|w| w[0] == "u64" && matches!(w[1].as_str(), "u32" | "u16" | "u8"));
                    let is_widening_s64 = inst
                        .modifiers
                        .windows(2)
                        .any(|w| w[0] == "s64" && matches!(w[1].as_str(), "s32" | "s16" | "s8"));
                    let is_narrowing_32 = inst.modifiers.first().is_some_and(|m| {
                        matches!(m.as_str(), "u32" | "s32" | "u16" | "s16" | "u8" | "s8")
                    });
                    if is_widening_u64 {
                        // Unsigned 32->64 widening preserves `Linear` ONLY if provably non-negative
                        // (prevents 32-bit unsigned underflow aliasing) AND preserves `U32Offset` taint!
                        if let Some((e, w)) = self.sym_as_linear(&v)
                            && self.var_table.expr_is_provably_nonneg(&e)
                        {
                            env.regs.insert(dst, SymVal::Linear { expr: e, width: w });
                        } else {
                            env.regs.insert(
                                dst,
                                SymVal::Opaque {
                                    scope: sym_scope(&v),
                                },
                            );
                        }
                        return;
                    }
                    if is_widening_s64 {
                        if let Some((e, w)) = self.sym_as_linear(&v) {
                            env.regs.insert(dst, SymVal::Linear { expr: e, width: w });
                        } else {
                            env.regs.insert(
                                dst,
                                SymVal::Opaque {
                                    scope: sym_scope(&v),
                                },
                            );
                        }
                        return;
                    }
                    if is_narrowing_32 {
                        // Narrowing to 32-bit taints `U32Offset` (and discards non-const >32-bit exactness).
                        if let Some((e, _)) = self.sym_as_linear(&v)
                            && expr_as_const(&e).is_some()
                        {
                            env.regs.insert(
                                dst,
                                SymVal::Linear {
                                    expr: e,
                                    width: AddrWidth::U32Offset,
                                },
                            );
                        } else {
                            env.regs.insert(
                                dst,
                                SymVal::Opaque {
                                    scope: sym_scope(&v),
                                },
                            );
                        }
                        return;
                    }
                    env.regs.insert(
                        dst,
                        SymVal::Opaque {
                            scope: sym_scope(&v),
                        },
                    );
                    return;
                }
                env.regs.insert(
                    dst,
                    SymVal::Opaque {
                        scope: sym_scope(&v),
                    },
                );
            }
            "add" => {
                if !is_integer_ptx_inst(inst) {
                    let s1 = inst.operands.get(1).map(|o| self.eval_operand(o, env));
                    let s2 = inst.operands.get(2).map(|o| self.eval_operand(o, env));
                    let scope =
                        combine_scopes(sym_scope_opt(s1.as_ref()), sym_scope_opt(s2.as_ref()));
                    env.regs.insert(dst, SymVal::Opaque { scope });
                    return;
                }
                let a = inst.operands.get(1).map(|o| self.eval_operand(o, env));
                let b = inst.operands.get(2).map(|o| self.eval_operand(o, env));
                let is_u64 = inst.has_modifier("u64") || inst.has_modifier("s64");
                let res = self.combine_add(a, b, is_u64);
                env.regs.insert(dst, res);
            }
            "sub" => {
                if !is_integer_ptx_inst(inst) {
                    env.regs.insert(
                        dst,
                        SymVal::Opaque {
                            scope: VarScope::ThreadLocal,
                        },
                    );
                    return;
                }
                let a = inst.operands.get(1).map(|o| self.eval_operand(o, env));
                let b = inst.operands.get(2).map(|o| self.eval_operand(o, env));
                let is_u64 = inst.has_modifier("u64") || inst.has_modifier("s64");
                let res = match (
                    a.as_ref().and_then(|v| self.sym_as_linear(v)),
                    b.as_ref().and_then(|v| self.sym_as_linear(v)),
                ) {
                    (Some((ea, wa)), Some((eb, wb))) => {
                        let w = if is_u64 {
                            combine_width(wa, wb)
                        } else {
                            AddrWidth::U32Offset
                        };
                        SymVal::Linear {
                            expr: expr_sub(&ea, &eb),
                            width: w,
                        }
                    }
                    _ => SymVal::Opaque {
                        scope: combine_scopes(sym_scope_opt(a.as_ref()), sym_scope_opt(b.as_ref())),
                    },
                };
                env.regs.insert(dst, res);
            }
            "mul" => {
                if !is_integer_ptx_inst(inst) {
                    env.regs.insert(
                        dst,
                        SymVal::Opaque {
                            scope: VarScope::ThreadLocal,
                        },
                    );
                    return;
                }
                let a = inst.operands.get(1).map(|o| self.eval_operand(o, env));
                let b = inst.operands.get(2).map(|o| self.eval_operand(o, env));
                let is_wide = inst.has_modifier("wide");
                let is_64 = inst.has_modifier("u64") || inst.has_modifier("s64");
                let res = self.combine_mul(a, b, is_wide, is_64, is_unsigned_ptx_inst(inst));
                env.regs.insert(dst, res);
            }
            "mad" => {
                if !is_integer_ptx_inst(inst) {
                    env.regs.insert(
                        dst,
                        SymVal::Opaque {
                            scope: VarScope::ThreadLocal,
                        },
                    );
                    return;
                }
                let a = inst.operands.get(1).map(|o| self.eval_operand(o, env));
                let b = inst.operands.get(2).map(|o| self.eval_operand(o, env));
                let c = inst.operands.get(3).map(|o| self.eval_operand(o, env));
                let is_wide = inst.has_modifier("wide");
                let is_64 = inst.has_modifier("u64") || inst.has_modifier("s64");
                let prod = self.combine_mul(a, b, is_wide, is_64, is_unsigned_ptx_inst(inst));
                let res = self.combine_add(Some(prod), c, is_wide || is_64);
                env.regs.insert(dst, res);
            }
            "shl" => {
                let a = inst.operands.get(1).map(|o| self.eval_operand(o, env));
                let b = inst.operands.get(2).map(|o| self.eval_operand(o, env));
                let is_64 = inst.has_modifier("b64") || inst.has_modifier("u64");
                if let Some((sb, _)) = b.as_ref().and_then(|v| self.sym_as_linear(v))
                    && let Some(shift) = expr_as_const(&sb)
                {
                    // Recognize XOR swizzle shift `((row & mask) << 4)`!
                    if shift == 4
                        && let Some(SymVal::XorSwizzleTerm { row, mask }) = a
                    {
                        env.regs.insert(dst, SymVal::XorSwizzleTerm { row, mask });
                        return;
                    }
                    if (0..31).contains(&shift) {
                        let factor = 1i64 << shift;
                        let res = self.combine_mul(
                            a,
                            Some(SymVal::Linear {
                                expr: expr_const(factor),
                                width: AddrWidth::U64Offset,
                            }),
                            false,
                            is_64,
                            true,
                        );
                        env.regs.insert(dst, res);
                        return;
                    }
                }
                env.regs.insert(
                    dst,
                    SymVal::Opaque {
                        scope: sym_scope_opt(a.as_ref()),
                    },
                );
            }
            "shr" => {
                let a = inst.operands.get(1).map(|o| self.eval_operand(o, env));
                let b = inst.operands.get(2).map(|o| self.eval_operand(o, env));
                if let (Some((ea, _)), Some((eb, _))) = (
                    a.as_ref().and_then(|v| self.sym_as_linear(v)),
                    b.as_ref().and_then(|v| self.sym_as_linear(v)),
                ) {
                    let shift = expr_as_const(&eb);
                    // `shr.u32 %r_warp, %tid.x, 5` -> `warpid` (1D block)
                    if shift == Some(5)
                        && is_unit_var(&ea, self.tid_x_var)
                        && self.launch.block[1] == 1
                        && self.launch.block[2] == 1
                    {
                        env.regs.insert(
                            dst,
                            SymVal::Linear {
                                expr: expr_var(self.warpid_var, VarScope::ThreadLocal),
                                width: AddrWidth::U64Offset,
                            },
                        );
                        return;
                    }
                    // `shr.u32 %r_grp, %laneid, 2` -> `lane_group`
                    if shift == Some(2) && is_unit_var(&ea, self.laneid_var) {
                        env.regs.insert(
                            dst,
                            SymVal::Linear {
                                expr: expr_var(self.lane_group_var, VarScope::ThreadLocal),
                                width: AddrWidth::U64Offset,
                            },
                        );
                        return;
                    }
                    // `shr.u32 %r_b1, %laneid, 1` -> `2 * lane_group + lane_bit1`
                    if shift == Some(1) && is_unit_var(&ea, self.laneid_var) {
                        let e = LinearExpr {
                            terms: vec![
                                LinearTerm {
                                    coeff: 2,
                                    var_id: self.lane_group_var,
                                    scope: VarScope::ThreadLocal,
                                },
                                LinearTerm {
                                    coeff: 1,
                                    var_id: self.lane_bit1_var,
                                    scope: VarScope::ThreadLocal,
                                },
                            ],
                            constant: 0,
                        };
                        env.regs.insert(
                            dst,
                            SymVal::Linear {
                                expr: e,
                                width: AddrWidth::U64Offset,
                            },
                        );
                        return;
                    }
                }
                env.regs.insert(
                    dst,
                    SymVal::Opaque {
                        scope: sym_scope_opt(a.as_ref()),
                    },
                );
            }
            "and" => {
                if inst.has_modifier("pred") {
                    let pa = self.eval_pred_op(inst.operands.get(1), env);
                    let pb = self.eval_pred_op(inst.operands.get(2), env);
                    env.preds
                        .insert(dst, PredVal::And(Box::new(pa), Box::new(pb)));
                    return;
                }
                let a = inst.operands.get(1).map(|o| self.eval_operand(o, env));
                let b = inst.operands.get(2).map(|o| self.eval_operand(o, env));
                if let (Some((ea, _)), Some((eb, _))) = (
                    a.as_ref().and_then(|v| self.sym_as_linear(v)),
                    b.as_ref().and_then(|v| self.sym_as_linear(v)),
                ) {
                    let mask = expr_as_const(&eb);
                    // `and.b32 %r_lane, %tid.x, 31` -> `laneid` (1D block)
                    if mask == Some(31)
                        && is_unit_var(&ea, self.tid_x_var)
                        && self.launch.block[1] == 1
                        && self.launch.block[2] == 1
                    {
                        env.regs.insert(
                            dst,
                            SymVal::Linear {
                                expr: expr_var(self.laneid_var, VarScope::ThreadLocal),
                                width: AddrWidth::U64Offset,
                            },
                        );
                        return;
                    }
                    // `and.b32 %r_b0, %laneid, 1` -> `lane_bit0`
                    if mask == Some(1) && is_unit_var(&ea, self.laneid_var) {
                        env.regs.insert(
                            dst,
                            SymVal::Linear {
                                expr: expr_var(self.lane_bit0_var, VarScope::ThreadLocal),
                                width: AddrWidth::U64Offset,
                            },
                        );
                        return;
                    }
                    // `and.b32 %r_q, %laneid, 3` -> `2 * lane_bit1 + lane_bit0`
                    if mask == Some(3) && is_unit_var(&ea, self.laneid_var) {
                        let e = LinearExpr {
                            terms: vec![
                                LinearTerm {
                                    coeff: 2,
                                    var_id: self.lane_bit1_var,
                                    scope: VarScope::ThreadLocal,
                                },
                                LinearTerm {
                                    coeff: 1,
                                    var_id: self.lane_bit0_var,
                                    scope: VarScope::ThreadLocal,
                                },
                            ],
                            constant: 0,
                        };
                        env.regs.insert(
                            dst,
                            SymVal::Linear {
                                expr: e,
                                width: AddrWidth::U64Offset,
                            },
                        );
                        return;
                    }
                    // Recognize XOR swizzle mask `row & {1, 3, 7}`!
                    if let Some(m @ (1 | 3 | 7)) = mask {
                        env.regs
                            .insert(dst, SymVal::XorSwizzleTerm { row: ea, mask: m });
                        return;
                    }
                }
                env.regs.insert(
                    dst,
                    SymVal::Opaque {
                        scope: sym_scope_opt(a.as_ref()),
                    },
                );
            }
            "or" => {
                if inst.has_modifier("pred") {
                    let pa = self.eval_pred_op(inst.operands.get(1), env);
                    let pb = self.eval_pred_op(inst.operands.get(2), env);
                    env.preds
                        .insert(dst, PredVal::Or(Box::new(pa), Box::new(pb)));
                    return;
                }
                env.regs.insert(
                    dst,
                    SymVal::Opaque {
                        scope: VarScope::ThreadLocal,
                    },
                );
            }
            "not" => {
                if inst.has_modifier("pred") {
                    let pa = self.eval_pred_op(inst.operands.get(1), env);
                    env.preds.insert(dst, pa.negated());
                    return;
                }
                env.regs.insert(
                    dst,
                    SymVal::Opaque {
                        scope: VarScope::ThreadLocal,
                    },
                );
            }
            "xor" => {
                if inst.has_modifier("pred") {
                    env.preds.insert(
                        dst,
                        PredVal::Opaque {
                            scope: VarScope::ThreadLocal,
                        },
                    );
                    return;
                }
                let a = inst.operands.get(1).map(|o| self.eval_operand(o, env));
                let b = inst.operands.get(2).map(|o| self.eval_operand(o, env));
                if let Some(SymVal::ParityToggle) = a {
                    env.regs.insert(dst, SymVal::ParityToggle);
                    return;
                }
                // Recognize verified shared-memory XOR swizzle: `SharedPtr ^ XorSwizzleTerm`!
                match (&a, &b) {
                    (
                        Some(SymVal::SharedPtr {
                            region_id,
                            byte_offset,
                            target_rank,
                            ..
                        }),
                        Some(SymVal::XorSwizzleTerm { row, mask }),
                    )
                    | (
                        Some(SymVal::XorSwizzleTerm { row, mask }),
                        Some(SymVal::SharedPtr {
                            region_id,
                            byte_offset,
                            target_rank,
                            ..
                        }),
                    ) => {
                        if let Some(sw) = verify_xor_swizzle(byte_offset, row, *mask) {
                            let period: u32 = match sw.kind {
                                SwizzleKind::Xor32B => 32,
                                SwizzleKind::Xor64B => 64,
                                SwizzleKind::Xor128B => 128,
                                SwizzleKind::Linear | SwizzleKind::Pad16B => 1,
                            };
                            let region_align =
                                self.smem_align_by_id.get(region_id).copied().unwrap_or(1);
                            if region_align >= period {
                                env.regs.insert(
                                    dst,
                                    SymVal::SharedPtr {
                                        region_id: *region_id,
                                        byte_offset: byte_offset.duplicate(),
                                        swizzle: Some(sw),
                                        target_rank: target_rank
                                            .as_ref()
                                            .map(LinearExpr::duplicate),
                                    },
                                );
                                return;
                            }
                        }
                        // Unaligned or mismatched XOR swizzle fails closed as Opaque!
                        env.regs.insert(
                            dst,
                            SymVal::Opaque {
                                scope: combine_scopes(
                                    sym_scope_opt(a.as_ref()),
                                    sym_scope_opt(b.as_ref()),
                                ),
                            },
                        );
                        return;
                    }
                    _ => {}
                }
                if let (Some((ea, wa)), Some((eb, wb))) = (
                    a.as_ref().and_then(|v| self.sym_as_linear(v)),
                    b.as_ref().and_then(|v| self.sym_as_linear(v)),
                ) && let (Some(ca), Some(cb)) = (expr_as_const(&ea), expr_as_const(&eb))
                {
                    env.regs.insert(
                        dst,
                        SymVal::Linear {
                            expr: expr_const(ca ^ cb),
                            width: combine_width(wa, wb),
                        },
                    );
                    return;
                }
                let scope = combine_scopes(sym_scope_opt(a.as_ref()), sym_scope_opt(b.as_ref()));
                env.regs.insert(dst, SymVal::Opaque { scope });
            }
            "setp" => {
                let cmp_op = parse_setp_cmp(&inst.modifiers);
                let a = inst.operands.get(1).map(|o| self.eval_operand(o, env));
                let b = inst.operands.get(2).map(|o| self.eval_operand(o, env));
                let is_unsigned = is_unsigned_ptx_inst(inst);
                let pv = match (
                    cmp_op,
                    a.as_ref().and_then(|v| self.sym_as_linear(v)),
                    b.as_ref().and_then(|v| self.sym_as_linear(v)),
                ) {
                    (Some(op_k), Some((ea, _)), Some((eb, _))) => {
                        // Unsigned comparisons preserve `LinearCmp` ONLY when both sides are
                        // provably non-negative (preventing two's-complement wrap false-guards!).
                        if !is_unsigned
                            || (self.var_table.expr_is_provably_nonneg(&ea)
                                && self.var_table.expr_is_provably_nonneg(&eb))
                        {
                            let cmp = LinearCmp {
                                lhs: ea,
                                op: op_k,
                                rhs: eb,
                            };
                            self.sites.setp_cmps.insert(inst.line, cmp.duplicate());
                            PredVal::Cmp(cmp)
                        } else {
                            PredVal::Opaque {
                                scope: combine_scopes(expr_scope(&ea), expr_scope(&eb)),
                            }
                        }
                    }
                    _ => {
                        let scope =
                            combine_scopes(sym_scope_opt(a.as_ref()), sym_scope_opt(b.as_ref()));
                        PredVal::Opaque { scope }
                    }
                };
                let pv = if inst.has_modifier("and") {
                    let q = self.eval_pred_op(inst.operands.get(3), env);
                    PredVal::And(Box::new(pv), Box::new(q))
                } else if inst.has_modifier("or") {
                    let q = self.eval_pred_op(inst.operands.get(3), env);
                    PredVal::Or(Box::new(pv), Box::new(q))
                } else {
                    pv
                };
                env.preds.insert(dst, pv);
            }
            "max" if is_integer_ptx_inst(inst) => {
                let a = inst.operands.get(1).map(|o| self.eval_operand(o, env));
                let b = inst.operands.get(2).map(|o| self.eval_operand(o, env));
                if let (Some((ea, wa)), Some((eb, wb))) = (
                    a.as_ref().and_then(|v| self.sym_as_linear(v)),
                    b.as_ref().and_then(|v| self.sym_as_linear(v)),
                ) {
                    let clamp_expr = if expr_as_const(&eb) == Some(0) {
                        Some((ea, wa))
                    } else if expr_as_const(&ea) == Some(0) {
                        Some((eb, wb))
                    } else {
                        None
                    };
                    if let Some((raw_e, width)) = clamp_expr {
                        let scope = expr_scope(&raw_e);
                        let cid = self.var_table.fresh(
                            "clamp_nonneg",
                            VarUniformity::from_scope(scope),
                            Some(0),
                            None,
                            None,
                        );
                        self.var_table.add_cmp(LinearCmp {
                            lhs: expr_var(cid, scope),
                            op: CmpOp::Ge,
                            rhs: raw_e.duplicate(),
                        });
                        if raw_e.terms.len() == 1
                            && raw_e.terms[0].coeff == 1
                            && raw_e.constant <= 0
                            && self
                                .var_table
                                .get(raw_e.terms[0].var_id)
                                .and_then(|v| v.min_val)
                                .is_some_and(|mn| mn >= 0)
                        {
                            let t = raw_e.terms[0];
                            self.var_table.add_cmp(LinearCmp {
                                lhs: expr_var(cid, scope),
                                op: CmpOp::Le,
                                rhs: expr_var(t.var_id, t.scope),
                            });
                        }
                        self.sites.clamp_raw_lower.insert(cid, raw_e);
                        env.regs.insert(
                            dst,
                            SymVal::Linear {
                                expr: expr_var(cid, scope),
                                width,
                            },
                        );
                        return;
                    }
                }
                let scope = combine_scopes(sym_scope_opt(a.as_ref()), sym_scope_opt(b.as_ref()));
                env.regs.insert(dst, SymVal::Opaque { scope });
            }
            _ => {
                // Other explicitly allowlisted pure ALU opcodes (`fma`, `div`, `rsqrt`, `ex2`, etc.).
                let mut scope = VarScope::CtaUniform;
                for operand in inst.operands.iter().skip(1) {
                    let sv = self.eval_operand(operand, env);
                    scope = combine_scopes(scope, sym_scope(&sv));
                }
                env.regs.insert(dst, SymVal::Opaque { scope });
            }
        }
    }

    fn combine_add(&self, a: Option<SymVal>, b: Option<SymVal>, is_u64: bool) -> SymVal {
        let la = a.as_ref().and_then(|v| self.sym_as_linear(v));
        let lb = b.as_ref().and_then(|v| self.sym_as_linear(v));
        if let (Some((ea, wa)), Some((eb, wb))) = (la, lb) {
            let w = if is_u64 {
                combine_width(wa, wb)
            } else {
                AddrWidth::U32Offset
            };
            return SymVal::Linear {
                expr: expr_add(&ea, &eb),
                width: w,
            };
        }
        match (a, b) {
            (
                Some(SymVal::RowCol {
                    row,
                    stride_var,
                    col,
                    scale_bytes,
                    addr_width,
                }),
                Some(ref other),
            )
            | (
                Some(ref other),
                Some(SymVal::RowCol {
                    row,
                    stride_var,
                    col,
                    scale_bytes,
                    addr_width,
                }),
            ) if self.sym_as_linear(other).is_some() => {
                let Some((ec, wc)) = self.sym_as_linear(other) else {
                    return SymVal::Opaque {
                        scope: VarScope::ThreadLocal,
                    };
                };
                let w = if is_u64 {
                    combine_width(addr_width, wc)
                } else {
                    AddrWidth::U32Offset
                };
                if let Some(scaled_c) = expr_div_exact(&ec, scale_bytes) {
                    SymVal::RowCol {
                        row,
                        stride_var,
                        col: expr_add(&col, &scaled_c),
                        scale_bytes,
                        addr_width: w,
                    }
                } else {
                    SymVal::Opaque {
                        scope: combine_scopes(expr_scope(&row), expr_scope(&ec)),
                    }
                }
            }
            (
                Some(SymVal::GlobalPtr {
                    buf_id,
                    byte_offset,
                    row_col,
                    addr_width,
                    slot_expr,
                }),
                Some(ref other),
            )
            | (
                Some(ref other),
                Some(SymVal::GlobalPtr {
                    buf_id,
                    byte_offset,
                    row_col,
                    addr_width,
                    slot_expr,
                }),
            ) if self.sym_as_linear(other).is_some() => {
                let Some((off, ow)) = self.sym_as_linear(other) else {
                    return SymVal::Opaque {
                        scope: VarScope::ThreadLocal,
                    };
                };
                let next_width = if !is_u64 {
                    AddrWidth::U32Offset
                } else {
                    combine_width(addr_width, ow)
                };
                let elem_b = i64::from(
                    self.buffers_by_id
                        .get(&buf_id)
                        .map(|m| m.elem_bytes)
                        .unwrap_or(1),
                );
                let next_rc = row_col.and_then(|(r, c)| {
                    expr_div_exact(&off, elem_b).map(|dc| (r, expr_add(&c, &dc)))
                });
                SymVal::GlobalPtr {
                    buf_id,
                    byte_offset: byte_offset.map(|bo| expr_add(&bo, &off)),
                    row_col: next_rc,
                    addr_width: next_width,
                    slot_expr,
                }
            }
            (
                Some(SymVal::GlobalPtr {
                    buf_id,
                    byte_offset,
                    addr_width: base_w,
                    slot_expr,
                    ..
                }),
                Some(SymVal::RowCol {
                    row,
                    stride_var,
                    col,
                    scale_bytes,
                    addr_width: idx_w,
                }),
            )
            | (
                Some(SymVal::RowCol {
                    row,
                    stride_var,
                    col,
                    scale_bytes,
                    addr_width: idx_w,
                }),
                Some(SymVal::GlobalPtr {
                    buf_id,
                    byte_offset,
                    addr_width: base_w,
                    slot_expr,
                    ..
                }),
            ) => {
                let meta = self.buffers_by_id.get(&buf_id);
                let elem_b = i64::from(meta.map(|m| m.elem_bytes).unwrap_or(1));
                let stride_matches = meta.and_then(|m| m.dim_cols_var) == Some(stride_var);
                let final_w = combine_width(base_w, idx_w);
                if stride_matches
                    && scale_bytes == elem_b
                    && byte_offset.as_ref().and_then(expr_as_const) == Some(0)
                {
                    let next_slot = if meta.is_some_and(|m| m.is_nd_gt2) {
                        slot_expr
                    } else {
                        slot_expr.or_else(|| Some(row.duplicate()))
                    };
                    SymVal::GlobalPtr {
                        buf_id,
                        byte_offset: None,
                        row_col: Some((row, col)),
                        addr_width: final_w,
                        slot_expr: next_slot,
                    }
                } else {
                    // Fail closed: never collapse an incompatible RowCol offset back to `(0, 0)`!
                    SymVal::GlobalPtr {
                        buf_id,
                        byte_offset: None,
                        row_col: None,
                        addr_width: final_w,
                        slot_expr: None,
                    }
                }
            }
            (
                Some(SymVal::SharedPtr {
                    region_id,
                    byte_offset,
                    swizzle,
                    target_rank,
                }),
                Some(ref other),
            )
            | (
                Some(ref other),
                Some(SymVal::SharedPtr {
                    region_id,
                    byte_offset,
                    swizzle,
                    target_rank,
                }),
            ) if self.sym_as_linear(other).is_some() => {
                let Some((off, _)) = self.sym_as_linear(other) else {
                    return SymVal::Opaque {
                        scope: VarScope::ThreadLocal,
                    };
                };
                SymVal::SharedPtr {
                    region_id,
                    byte_offset: expr_add(&byte_offset, &off),
                    swizzle: if swizzle.is_some()
                        && expr_as_const(&off).is_some_and(|c| c % 16 == 0)
                    {
                        swizzle
                    } else {
                        None
                    },
                    target_rank,
                }
            }
            (a, b) => SymVal::Opaque {
                scope: combine_scopes(sym_scope_opt(a.as_ref()), sym_scope_opt(b.as_ref())),
            },
        }
    }

    fn combine_mul(
        &self,
        a: Option<SymVal>,
        b: Option<SymVal>,
        is_wide: bool,
        is_64: bool,
        is_unsigned: bool,
    ) -> SymVal {
        let la = a.as_ref().and_then(|v| self.sym_as_linear(v));
        let lb = b.as_ref().and_then(|v| self.sym_as_linear(v));
        if let (Some((ea, wa)), Some((eb, wb))) = (la, lb) {
            // For unsigned `mul.wide.u32`, require provably non-negative inputs to prevent wrap.
            if is_wide
                && is_unsigned
                && (!self.var_table.expr_is_provably_nonneg(&ea)
                    || !self.var_table.expr_is_provably_nonneg(&eb))
            {
                return SymVal::Opaque {
                    scope: combine_scopes(expr_scope(&ea), expr_scope(&eb)),
                };
            }
            let width = if is_wide || is_64 {
                combine_width(wa, wb)
            } else {
                AddrWidth::U32Offset
            };
            if let Some(ca) = expr_as_const(&ea) {
                return SymVal::Linear {
                    expr: expr_scale(&eb, ca),
                    width,
                };
            }
            if let Some(cb) = expr_as_const(&eb) {
                return SymVal::Linear {
                    expr: expr_scale(&ea, cb),
                    width,
                };
            }
            if let Some((row, stride_var, scale_bytes)) = self.match_stride_mul(&ea, &eb) {
                return SymVal::RowCol {
                    row,
                    stride_var,
                    col: expr_const(0),
                    scale_bytes,
                    addr_width: width,
                };
            }
            if let Some((row, stride_var, scale_bytes)) = self.match_stride_mul(&eb, &ea) {
                return SymVal::RowCol {
                    row,
                    stride_var,
                    col: expr_const(0),
                    scale_bytes,
                    addr_width: width,
                };
            }
            return SymVal::Opaque {
                scope: combine_scopes(expr_scope(&ea), expr_scope(&eb)),
            };
        }
        match (a, b) {
            (
                Some(SymVal::RowCol {
                    row,
                    stride_var,
                    col,
                    scale_bytes,
                    addr_width,
                }),
                Some(ref other),
            )
            | (
                Some(ref other),
                Some(SymVal::RowCol {
                    row,
                    stride_var,
                    col,
                    scale_bytes,
                    addr_width,
                }),
            ) if self.sym_as_linear(other).is_some() => {
                let Some((ef, wf)) = self.sym_as_linear(other) else {
                    return SymVal::Opaque {
                        scope: VarScope::ThreadLocal,
                    };
                };
                if let Some(f) = expr_as_const(&ef) {
                    let next_w = if is_wide || is_64 {
                        combine_width(addr_width, wf)
                    } else {
                        AddrWidth::U32Offset
                    };
                    SymVal::RowCol {
                        row,
                        stride_var,
                        col,
                        scale_bytes: scale_bytes.saturating_mul(f),
                        addr_width: next_w,
                    }
                } else {
                    SymVal::Opaque {
                        scope: combine_scopes(expr_scope(&row), expr_scope(&ef)),
                    }
                }
            }
            (a, b) => SymVal::Opaque {
                scope: combine_scopes(sym_scope_opt(a.as_ref()), sym_scope_opt(b.as_ref())),
            },
        }
    }

    fn match_stride_mul(
        &self,
        row_e: &LinearExpr,
        stride_e: &LinearExpr,
    ) -> Option<(LinearExpr, u32, i64)> {
        if stride_e.constant != 0 || stride_e.terms.len() != 1 {
            return None;
        }
        let t = stride_e.terms[0];
        let is_known_stride = self
            .buffers_by_id
            .values()
            .any(|b| b.dim_cols_var == Some(t.var_id));
        if is_known_stride && t.coeff > 0 {
            Some((row_e.duplicate(), t.var_id, t.coeff))
        } else {
            None
        }
    }

    fn eval_pred_op(&self, op: Option<&Operand>, env: &SymEnv) -> PredVal {
        match op {
            Some(Operand::Reg(r)) => env.preds.get(r).cloned().unwrap_or(PredVal::Opaque {
                scope: VarScope::ThreadLocal,
            }),
            Some(Operand::ImmInt(v)) => PredVal::Const(*v != 0),
            _ => PredVal::Opaque {
                scope: VarScope::ThreadLocal,
            },
        }
    }

    fn decompose_global_ptr(
        &mut self,
        sym: Option<SymVal>,
        width_bytes: u32,
    ) -> (
        u32,
        LinearExpr,
        LinearExpr,
        u32,
        AddrWidth,
        Option<LinearExpr>,
    ) {
        match sym {
            Some(SymVal::GlobalPtr {
                buf_id,
                byte_offset,
                row_col,
                addr_width,
                slot_expr,
            }) => {
                let Some(meta) = self.buffers_by_id.get(&buf_id) else {
                    return (
                        buf_id,
                        expr_const(0),
                        expr_const(0),
                        width_bytes.max(1),
                        addr_width,
                        slot_expr,
                    );
                };
                let elem_b = meta.elem_bytes.max(1);
                let width_elems = (width_bytes / elem_b).max(1);
                let dim_c_opt = meta.dim_cols_const;
                let outer_stride = meta.outer_stride_elems;
                let is_nd_gt2 = meta.is_nd_gt2;
                let null_prot = meta.null_slot_protected;

                // Extract true outermost slot coordinate for 3D+ `null_slot_protected` buffers
                // (never conflating `hist * slot + k` with `slot`!).
                let extract_slot =
                    |elem_off: Option<&LinearExpr>, r_2d: &LinearExpr| -> Option<LinearExpr> {
                        if !null_prot {
                            return None;
                        }
                        if let Some(se) = slot_expr.as_ref() {
                            return Some(se.duplicate());
                        }
                        if is_nd_gt2 {
                            let stride = outer_stride?;
                            let eo = elem_off?;
                            let (outer_q, _) = split_by_constant_stride(eo, stride);
                            if outer_q.terms.is_empty() && outer_q.constant == 0 {
                                None
                            } else {
                                Some(outer_q)
                            }
                        } else {
                            Some(r_2d.duplicate())
                        }
                    };

                let elem_off_opt = byte_offset
                    .as_ref()
                    .and_then(|bo| expr_div_exact(bo, i64::from(elem_b)));

                if let Some((r, c)) = row_col {
                    if let Some(dim_c) = dim_c_opt
                        && dim_c > 0
                        && expr_as_const(&r) == Some(0)
                    {
                        let (folded_r, folded_c) = split_by_constant_stride(&c, dim_c);
                        let slot = extract_slot(elem_off_opt.as_ref().or(Some(&c)), &folded_r);
                        return (buf_id, folded_r, folded_c, width_elems, addr_width, slot);
                    }
                    let slot = extract_slot(elem_off_opt.as_ref(), &r);
                    return (buf_id, r, c, width_elems, addr_width, slot);
                }

                if let Some(elem_off) = elem_off_opt {
                    if let Some(dim_c) = dim_c_opt
                        && dim_c > 0
                    {
                        let (r, c) = split_by_constant_stride(&elem_off, dim_c);
                        let slot = extract_slot(Some(&elem_off), &r);
                        return (buf_id, r, c, width_elems, addr_width, slot);
                    }
                    let r = expr_const(0);
                    let slot = extract_slot(Some(&elem_off), &r);
                    return (buf_id, r, elem_off, width_elems, addr_width, slot);
                }

                // Unresolved offset: fail closed via unconstrained fresh col variable (and `None` slot).
                let unk = self
                    .var_table
                    .fresh("unk_col", VarUniformity::Thread, None, None, None);
                (
                    buf_id,
                    expr_const(0),
                    expr_var(unk, VarScope::ThreadLocal),
                    width_elems,
                    addr_width,
                    None,
                )
            }
            _ => (
                u32::MAX,
                expr_const(0),
                expr_const(0),
                width_bytes.max(1),
                AddrWidth::U64Offset,
                None,
            ),
        }
    }

    fn resolve_shared_addr_op(
        &self,
        op: Option<&Operand>,
        env: &SymEnv,
        line: u32,
    ) -> Result<
        (
            u32,
            LinearExpr,
            Option<super::sym::InferredSwizzle>,
            Option<LinearExpr>,
        ),
        LowerError,
    > {
        let Some(op) = op else {
            return Err(LowerError::memory(
                line,
                "missing shared-memory address operand",
            ));
        };
        match self.eval_operand(op, env) {
            SymVal::SharedPtr {
                region_id,
                byte_offset,
                swizzle,
                target_rank,
            } => Ok((region_id, byte_offset, swizzle, target_rank)),
            _ => Err(LowerError::memory(
                line,
                format!(
                    "shared-memory operand `{op}` does not derive from a declared `.shared` symbol"
                ),
            )),
        }
    }

    fn extract_last_u32_imm(&self, inst: &PtxInst, env: &SymEnv) -> Option<u32> {
        let op = inst.operands.last()?;
        let (e, _) = self.sym_as_linear(&self.eval_operand(op, env))?;
        expr_as_const(&e).and_then(|v| u32::try_from(v).ok())
    }

    fn extract_shfl_subwarp_width(&self, inst: &PtxInst, env: &SymEnv) -> Result<u32, LowerError> {
        let Some(op) = inst.operands.get(3) else {
            return Err(LowerError::sync(
                inst.line,
                "shfl.sync missing clamp/segmask operand",
            ));
        };
        let Some((e, _)) = self.sym_as_linear(&self.eval_operand(op, env)) else {
            return Err(LowerError::sync(
                inst.line,
                "shfl.sync requires a constant clamp/segmask operand",
            ));
        };
        let Some(c) = expr_as_const(&e) else {
            return Err(LowerError::sync(
                inst.line,
                "shfl.sync requires a constant clamp/segmask operand",
            ));
        };
        let segmask = ((c >> 8) & 0x1f) as u32;
        Ok(32u32.saturating_sub(segmask))
    }

    /// Recursively lowers reducible CFG region `[start_bb .. stop_bb)` into structured `Vec<CoreStmt>`.
    #[allow(clippy::too_many_arguments)]
    fn lower_region(
        &mut self,
        cfg: &Cfg<'a>,
        mut cur: usize,
        stop: Option<usize>,
        active_loops: &BTreeSet<usize>,
        env: &mut SymEnv,
        out: &mut Vec<CoreStmt>,
        depth: usize,
    ) -> Result<(), LowerError> {
        if depth > 64 {
            return Err(LowerError::contract(
                1,
                "control-flow nesting exceeds canonical depth limit (64)",
            ));
        }
        let region_guard_mark = self.path_guards.len();
        let mut visited_in_region = BTreeSet::new();
        while Some(cur) != stop {
            if !visited_in_region.insert(cur) {
                self.path_guards.truncate(region_guard_mark);
                return Err(LowerError::contract(
                    1,
                    format!("unexpected cycle revisit at basic block {cur}"),
                ));
            }

            // 1. Check if `cur` is a natural loop header not yet entered.
            if let Some(loop_nodes) = cfg.loops.get(&cur)
                && !active_loops.contains(&cur)
            {
                if let Some((try_wait_inst, exit_bb)) =
                    match_mbarrier_spin_loop(cfg, cur, loop_nodes)
                {
                    self.lower_mbarrier(try_wait_inst, env, out, true)?;
                    cur = exit_bb;
                    continue;
                }
                let exit_bb = self.lower_natural_loop(
                    cfg,
                    cur,
                    loop_nodes,
                    active_loops,
                    env,
                    out,
                    depth + 1,
                )?;
                cur = exit_bb;
                continue;
            }

            // 2. Lower non-terminator instructions in `cur`.
            let bb = &cfg.blocks[cur];
            for inst in &bb.insts {
                if let Some(guard) = &inst.guard {
                    let pred = self.eval_pred(guard, env);
                    let mut then_env = env.clone();
                    then_env.active_lanes_mask =
                        self.refine_lane_mask(&pred, env.active_lanes_mask);
                    let mut then_body = Vec::new();
                    let gmark = self.path_guards.len();
                    push_pred_guards(&pred, &mut self.path_guards);
                    self.lower_inst(inst, &mut then_env, &mut then_body, false)?;
                    self.path_guards.truncate(gmark);
                    if !then_body.is_empty() {
                        self.emit_guarded_if(inst.line, &pred, then_body, Vec::new(), out);
                    }
                    // If guarded `ret`/`exit`, surviving threads satisfy `!pred`.
                    if inst.opcode == "ret" || inst.opcode == "exit" {
                        let neg = pred.negated();
                        env.active_lanes_mask = self.refine_lane_mask(&neg, env.active_lanes_mask);
                        push_pred_guards(&neg, &mut self.path_guards);
                    } else {
                        // Conservatively join register/predicate updates from the guarded inst!
                        let saved_mask = env.active_lanes_mask;
                        *env = join_sym_envs(env, env, &then_env);
                        env.active_lanes_mask = saved_mask;
                    }
                } else {
                    self.lower_inst(inst, env, out, false)?;
                }
            }

            // 3. Follow terminator.
            match &bb.term {
                Terminator::Ret | Terminator::Exit => break,
                Terminator::Fallthrough(nxt) | Terminator::Goto(nxt) => {
                    if cfg.back_edges.contains(&(cur, *nxt)) {
                        break;
                    }
                    cur = *nxt;
                }
                Terminator::CondBranch {
                    guard,
                    line,
                    target,
                    fallthrough,
                } => {
                    let pred = self.eval_pred(guard, env);
                    let merge = cfg.immediate_postdom(cur);
                    let branch_stop = match (merge, stop) {
                        (Some(m), Some(s)) => {
                            if cfg.dag_postdom[m].contains(&s) {
                                Some(m)
                            } else {
                                Some(s)
                            }
                        }
                        (Some(m), None) => Some(m),
                        (None, s) => s,
                    };

                    let gmark = self.path_guards.len();
                    let mut then_env = env.clone();
                    then_env.active_lanes_mask =
                        self.refine_lane_mask(&pred, env.active_lanes_mask);
                    let mut then_body = Vec::new();
                    push_pred_guards(&pred, &mut self.path_guards);
                    self.lower_region(
                        cfg,
                        *target,
                        branch_stop,
                        active_loops,
                        &mut then_env,
                        &mut then_body,
                        depth + 1,
                    )?;
                    self.path_guards.truncate(gmark);

                    let neg_pred = pred.negated();
                    let mut else_env = env.clone();
                    else_env.active_lanes_mask =
                        self.refine_lane_mask(&neg_pred, env.active_lanes_mask);
                    let mut else_body = Vec::new();
                    push_pred_guards(&neg_pred, &mut self.path_guards);
                    self.lower_region(
                        cfg,
                        *fallthrough,
                        branch_stop,
                        active_loops,
                        &mut else_env,
                        &mut else_body,
                        depth + 1,
                    )?;
                    self.path_guards.truncate(gmark);

                    let then_rets = body_always_returns(&then_body);
                    let else_rets = body_always_returns(&else_body);
                    self.emit_guarded_if(*line, &pred, then_body, else_body, out);

                    if then_rets && !else_rets {
                        *env = else_env;
                        push_pred_guards(&neg_pred, &mut self.path_guards);
                    } else if !then_rets && else_rets {
                        *env = then_env;
                        push_pred_guards(&pred, &mut self.path_guards);
                    } else {
                        *env = join_sym_envs(env, &then_env, &else_env);
                    }
                    match branch_stop {
                        Some(m) => cur = m,
                        None => break,
                    }
                }
            }
        }
        self.path_guards.truncate(region_guard_mark);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_natural_loop(
        &mut self,
        cfg: &Cfg<'a>,
        header: usize,
        loop_nodes: &BTreeSet<usize>,
        active_loops: &BTreeSet<usize>,
        env: &mut SymEnv,
        out: &mut Vec<CoreStmt>,
        depth: usize,
    ) -> Result<usize, LowerError> {
        let mut exits = BTreeSet::new();
        for &n in loop_nodes {
            for s in cfg.blocks[n].successors() {
                if !loop_nodes.contains(&s) {
                    exits.insert(s);
                }
            }
        }
        let Some(&exit_bb) = exits.iter().next() else {
            return Err(LowerError::contract(1, "natural loop missing exit block"));
        };

        let hdr_bb = &cfg.blocks[header];
        let body_start = match &hdr_bb.term {
            Terminator::CondBranch {
                target,
                fallthrough,
                ..
            } => {
                if *target == exit_bb {
                    *fallthrough
                } else {
                    *target
                }
            }
            _ => {
                return Err(LowerError::contract(
                    1,
                    "expected pre-tested conditional branch in canonical loop header",
                ));
            }
        };

        let (induction_vars, iv_candidates, all_loop_iv_ids) =
            self.prepare_loop_induction_env(cfg, header, body_start, loop_nodes, env);

        let mut next_active = active_loops.clone();
        next_active.insert(header);

        let mut body_env = env.clone();
        let mut header_cmp_reprs: Vec<(LinearCmp, Option<IvRepr>)> = Vec::new();

        // Header instructions were already validated as pure ALU/`setp` by `cfg.rs` (zero side effects).
        for inst in &hdr_bb.insts {
            self.update_dataflow(inst, &mut body_env);
            if inst.opcode == "setp"
                && let Some(Operand::Reg(p_reg)) = inst.operands.first()
                && let Some(PredVal::Cmp(c)) = body_env.preds.get(p_reg)
            {
                let repr = parse_iv_repr(inst);
                header_cmp_reprs.push((c.duplicate(), repr));
                header_cmp_reprs.push((c.negated(), repr));
            }
        }

        let (site_id, cont_pred, loop_cond) = match &hdr_bb.term {
            Terminator::CondBranch {
                guard,
                line,
                target,
                ..
            } => {
                let pred = self.eval_pred(guard, &body_env);
                if *target == exit_bb {
                    let cont = pred.negated();
                    body_env.active_lanes_mask =
                        self.refine_lane_mask(&cont, body_env.active_lanes_mask);
                    let bc = pred_to_branch_cond(&cont);
                    (*line, cont, bc)
                } else {
                    body_env.active_lanes_mask =
                        self.refine_lane_mask(&pred, body_env.active_lanes_mask);
                    let bc = pred_to_branch_cond(&pred);
                    (*line, pred, bc)
                }
            }
            _ => {
                return Err(LowerError::contract(
                    1,
                    "expected pre-tested conditional branch in canonical loop header",
                ));
            }
        };

        let loop_bound = extract_loop_bound(
            &cont_pred,
            &header_cmp_reprs,
            &iv_candidates,
            &all_loop_iv_ids,
        );

        let cond_cmp = match &loop_cond {
            BranchCond::Linear(c) => Some(c.duplicate()),
            BranchCond::OpaqueNonUniform => None,
        };
        self.sites.loop_headers.insert(
            header,
            LoopHeaderMeta {
                header_bb: header,
                body_entry: body_start,
                exit_bb,
                cond: cond_cmp,
                induction_vars,
            },
        );

        let gmark = self.path_guards.len();
        push_pred_guards(&cont_pred, &mut self.path_guards);
        let mut loop_body = Vec::new();
        self.lower_region(
            cfg,
            body_start,
            Some(exit_bb),
            &next_active,
            &mut body_env,
            &mut loop_body,
            depth + 1,
        )?;
        self.path_guards.truncate(gmark);

        out.push(CoreStmt::Loop {
            site_id,
            cond: loop_cond,
            bound: loop_bound,
            body: loop_body,
        });
        Ok(exit_bb)
    }

    #[allow(clippy::type_complexity)]
    fn prepare_loop_induction_env(
        &mut self,
        cfg: &Cfg<'a>,
        header: usize,
        body_start: usize,
        loop_nodes: &BTreeSet<usize>,
        env: &mut SymEnv,
    ) -> (
        BTreeMap<String, (LinearExpr, i64, u32)>,
        Vec<LoopIvCandidate>,
        BTreeSet<u32>,
    ) {
        let mut recorded_ivs: BTreeMap<String, (LinearExpr, i64, u32)> = BTreeMap::new();
        let mut iv_candidates: Vec<LoopIvCandidate> = Vec::new();
        let mut all_loop_iv_ids: BTreeSet<u32> = BTreeSet::new();
        let mut step_by_reg: BTreeMap<String, Option<(i64, Option<IvRepr>)>> = BTreeMap::new();
        let mut parity_regs: BTreeSet<String> = BTreeSet::new();
        let mut all_modified_regs: BTreeSet<String> = BTreeSet::new();
        let mut all_modified_preds: BTreeSet<String> = BTreeSet::new();
        let mut uncond_only: BTreeMap<String, bool> = BTreeMap::new();

        let uncond_blocks = compute_uncond_body_blocks(cfg, header, body_start, loop_nodes);

        for &n in loop_nodes {
            // Track single-block SSA rename `add/sub %tmp, %r, c; ... mov %r, %tmp` in uncond blocks.
            let mut ssa_delta: BTreeMap<String, (String, i64, Option<IvRepr>)> = BTreeMap::new();
            let block_uncond = uncond_blocks.contains(&n);
            for inst in &cfg.blocks[n].insts {
                let Some(dst_op) = inst.operands.first() else {
                    continue;
                };
                if inst.opcode == "setp" || inst.has_modifier("pred") {
                    collect_dst_names(dst_op, &mut all_modified_preds);
                    continue;
                }
                match dst_op {
                    Operand::Reg(dst) => {
                        // Invalidate any pending SSA rename referencing `dst`.
                        ssa_delta.retain(|k, (src, _, _)| k != dst && src != dst);

                        all_modified_regs.insert(dst.clone());
                        let is_uncond_inst = inst.guard.is_none() && block_uncond;
                        uncond_only
                            .entry(dst.clone())
                            .and_modify(|u| *u = *u && is_uncond_inst)
                            .or_insert(is_uncond_inst);

                        if inst.guard.is_none()
                            && inst.opcode == "xor"
                            && matches!(inst.operands.get(1), Some(Operand::Reg(s)) if s == dst)
                            && matches!(inst.operands.get(2), Some(Operand::ImmInt(1)))
                        {
                            parity_regs.insert(dst.clone());
                            continue;
                        }

                        if inst.guard.is_none() && is_integer_ptx_inst(inst) {
                            let upd_repr = parse_iv_repr(inst);
                            let mut matched_self: Option<i64> = None;
                            let mut matched_ssa: Option<(String, i64)> = None;

                            if inst.opcode == "add" {
                                match (inst.operands.get(1), inst.operands.get(2)) {
                                    (Some(Operand::Reg(s)), Some(Operand::ImmInt(c)))
                                    | (Some(Operand::ImmInt(c)), Some(Operand::Reg(s))) => {
                                        if s == dst {
                                            matched_self = Some(*c);
                                        } else if block_uncond {
                                            matched_ssa = Some((s.clone(), *c));
                                        }
                                    }
                                    _ => {}
                                }
                            } else if inst.opcode == "sub"
                                && let (Some(Operand::Reg(s)), Some(Operand::ImmInt(c))) =
                                    (inst.operands.get(1), inst.operands.get(2))
                                && let Some(neg_c) = c.checked_neg()
                            {
                                if s == dst {
                                    matched_self = Some(neg_c);
                                } else if block_uncond {
                                    matched_ssa = Some((s.clone(), neg_c));
                                }
                            } else if inst.opcode == "mov"
                                && block_uncond
                                && let Some(Operand::Reg(tmp)) = inst.operands.get(1)
                                && let Some((orig_src, delta, tmp_repr)) = ssa_delta.get(tmp)
                                && orig_src == dst
                            {
                                let d = *delta;
                                let r = *tmp_repr;
                                record_iv_step(&mut step_by_reg, dst, d, r);
                                continue;
                            }

                            if let Some(step) = matched_self {
                                record_iv_step(&mut step_by_reg, dst, step, upd_repr);
                                continue;
                            }
                            if let Some((src_reg, delta)) = matched_ssa {
                                ssa_delta.insert(dst.clone(), (src_reg, delta, upd_repr));
                                step_by_reg.insert(dst.clone(), None);
                                continue;
                            }
                        }

                        step_by_reg.insert(dst.clone(), None);
                    }
                    other => {
                        collect_dst_names(other, &mut all_modified_regs);
                    }
                }
            }
        }

        for p in all_modified_preds {
            env.preds.insert(
                p,
                PredVal::Opaque {
                    scope: VarScope::ThreadLocal,
                },
            );
        }

        for reg in all_modified_regs {
            if parity_regs.contains(&reg)
                && matches!(
                    env.regs.get(&reg).and_then(|v| self.sym_as_linear(v)),
                    Some((ref e, _)) if expr_as_const(e) == Some(0)
                )
            {
                env.regs.insert(reg, SymVal::ParityToggle);
                continue;
            }
            let prev = env.regs.get(&reg).cloned();
            let uncond = uncond_only.get(&reg).copied().unwrap_or(false);
            if let Some(Some((step, upd_repr))) = step_by_reg.get(&reg).copied()
                && step != 0
            {
                match prev {
                    Some(SymVal::Linear {
                        expr: init_e,
                        width: init_w,
                    }) => {
                        let scope = expr_scope(&init_e);
                        let init_const = expr_as_const(&init_e);
                        let (min_v, max_v, mult) = if step > 0 {
                            let safe_mult = if uncond
                                && let Some(ic) = init_const
                                && ic % step == 0
                            {
                                Some(step)
                            } else {
                                None
                            };
                            let mn = if let Some(ic) = init_const {
                                Some(ic)
                            } else if self.var_table.expr_is_provably_nonneg(&init_e) {
                                Some(0)
                            } else {
                                None
                            };
                            (mn, None, safe_mult)
                        } else {
                            let mn = if upd_repr.is_some_and(IvRepr::is_unsigned)
                                && self.var_table.expr_is_provably_nonneg(&init_e)
                            {
                                Some(0)
                            } else {
                                None
                            };
                            (mn, init_const, None)
                        };
                        let iv = self.var_table.fresh(
                            "loop_iv",
                            VarUniformity::from_scope(scope),
                            min_v,
                            max_v,
                            mult,
                        );
                        all_loop_iv_ids.insert(iv);
                        if step > 0 {
                            self.var_table.add_cmp(LinearCmp {
                                lhs: expr_var(iv, scope),
                                op: CmpOp::Ge,
                                rhs: init_e.duplicate(),
                            });
                        } else {
                            self.var_table.add_cmp(LinearCmp {
                                lhs: expr_var(iv, scope),
                                op: CmpOp::Le,
                                rhs: init_e.duplicate(),
                            });
                        }
                        if uncond {
                            iv_candidates.push(LoopIvCandidate {
                                iv_var_id: iv,
                                init: init_e.duplicate(),
                                step,
                                upd_repr,
                            });
                        }
                        recorded_ivs.insert(reg.clone(), (init_e, step, iv));
                        env.regs.insert(
                            reg,
                            SymVal::Linear {
                                expr: expr_var(iv, scope),
                                width: init_w,
                            },
                        );
                        continue;
                    }
                    Some(SymVal::GlobalPtr {
                        buf_id,
                        byte_offset: Some(bo),
                        row_col,
                        addr_width,
                        slot_expr,
                    }) => {
                        let scope = expr_scope(&bo);
                        let iter_var = self.var_table.fresh(
                            "ptr_iter",
                            VarUniformity::from_scope(scope),
                            Some(0),
                            None,
                            None,
                        );
                        all_loop_iv_ids.insert(iter_var);
                        let delta = expr_scale(&expr_var(iter_var, scope), step);
                        let next_off = expr_add(&bo, &delta);
                        let elem_b = i64::from(
                            self.buffers_by_id
                                .get(&buf_id)
                                .map(|m| m.elem_bytes)
                                .unwrap_or(1),
                        );
                        let next_rc = row_col.and_then(|(r, c)| {
                            expr_div_exact(&delta, elem_b).map(|dc| (r, expr_add(&c, &dc)))
                        });
                        env.regs.insert(
                            reg,
                            SymVal::GlobalPtr {
                                buf_id,
                                byte_offset: Some(next_off),
                                row_col: next_rc,
                                addr_width,
                                slot_expr,
                            },
                        );
                        continue;
                    }
                    _ => {}
                }
            }
            let scope = sym_scope_opt(prev.as_ref());
            env.regs.insert(reg, SymVal::Opaque { scope });
        }
        (recorded_ivs, iv_candidates, all_loop_iv_ids)
    }

    fn emit_guarded_if(
        &self,
        site_id: u32,
        pred: &PredVal,
        then_body: Vec<CoreStmt>,
        else_body: Vec<CoreStmt>,
        out: &mut Vec<CoreStmt>,
    ) {
        if then_body.is_empty() && else_body.is_empty() {
            return;
        }
        // `ElectOne` recognition: supports both single `Cmp(Eq)` AND bounded conjunctions
        // (e.g., `warpid == 0 && laneid == 0`, `tid.x == 0 && tid.y == 0`) via exact bijection folding!
        if else_body.is_empty() && body_contains_mbarrier_or_cluster_async(&then_body) {
            if let Some(folded) = fold_bounded_eq_conjunction(pred, &self.var_table) {
                out.push(CoreStmt::ElectOne {
                    site_id,
                    guard: folded,
                    body: then_body,
                });
                return;
            }
            if let PredVal::Cmp(cmp) = pred
                && matches!(cmp.op, CmpOp::Eq)
            {
                out.push(CoreStmt::ElectOne {
                    site_id,
                    guard: cmp.duplicate(),
                    body: then_body,
                });
                return;
            }
        }
        if then_body.is_empty() && body_contains_mbarrier_or_cluster_async(&else_body) {
            let neg = pred.negated();
            if let Some(folded) = fold_bounded_eq_conjunction(&neg, &self.var_table) {
                out.push(CoreStmt::ElectOne {
                    site_id,
                    guard: folded,
                    body: else_body,
                });
                return;
            }
            if let PredVal::Cmp(cmp) = &neg
                && matches!(cmp.op, CmpOp::Eq)
            {
                out.push(CoreStmt::ElectOne {
                    site_id,
                    guard: cmp.duplicate(),
                    body: else_body,
                });
                return;
            }
        }

        // Decompose `if (a && b) { then }` (empty else) into nested `If(a, [If(b, then)])`.
        if else_body.is_empty() {
            if let PredVal::And(a, b) = pred {
                let mut inner = Vec::new();
                self.emit_guarded_if(site_id, b, then_body, Vec::new(), &mut inner);
                self.emit_guarded_if(site_id, a, inner, Vec::new(), out);
                return;
            }
            if is_pure_return_body(&then_body)
                && let PredVal::Or(a, b) = pred
            {
                self.emit_guarded_if(
                    site_id,
                    a,
                    vec![CoreStmt::Inst {
                        site_id,
                        inst: CoreInst::Return,
                    }],
                    Vec::new(),
                    out,
                );
                self.emit_guarded_if(
                    site_id,
                    b,
                    vec![CoreStmt::Inst {
                        site_id,
                        inst: CoreInst::Return,
                    }],
                    Vec::new(),
                    out,
                );
                return;
            }
        }
        if then_body.is_empty() {
            let neg = pred.negated();
            self.emit_guarded_if(site_id, &neg, else_body, Vec::new(), out);
            return;
        }

        let cond = pred_to_branch_cond(pred);
        out.push(CoreStmt::If {
            site_id,
            cond,
            then_body,
            else_body,
        });
    }
}

/// Lowers a parsed PTX module's target entry into `verikernel-core`'s structured IR + `LaunchContract`.
pub fn lower_entry_to_core(
    module: &PtxModule,
    spec: &OpSpec,
    launch: &LaunchBinding,
) -> Result<LoweredKernel, LowerError> {
    let entry = module.entry(&launch.entry).ok_or_else(|| {
        LowerError::contract(
            1,
            format!("PTX module does not contain `.entry {}`", launch.entry),
        )
    })?;

    let cfg = build_and_validate_cfg(entry)?;
    let (mut ctx, launch_contract) = LowerCtx::new(module, entry, spec, launch)?;

    let mut label_lines = BTreeMap::new();
    for st in &entry.stmts {
        if let PtxStmt::Label { line, name } = st {
            label_lines.insert(name.clone(), *line);
        }
    }

    let mut env = SymEnv::new();
    let mut body = Vec::new();
    let active_loops = BTreeSet::new();
    ctx.lower_region(&cfg, 0, None, &active_loops, &mut env, &mut body, 0)?;

    let buffer_names = ctx
        .buffers_by_id
        .iter()
        .map(|(&id, m)| (id, m.name.clone()))
        .collect();
    let buffer_elem_bytes = ctx
        .buffers_by_id
        .iter()
        .map(|(&id, m)| (id, m.elem_bytes))
        .collect();
    let region_names = ctx
        .smem_by_name
        .values()
        .map(|s| (s.region_id, s.name.clone()))
        .collect();
    let region_limits = ctx
        .smem_by_name
        .values()
        .map(|s| (s.region_id, s.size_bytes))
        .collect();

    Ok(LoweredKernel {
        core_prog: CoreProgram { body },
        launch_contract,
        var_table: ctx.var_table,
        label_lines,
        buffer_names,
        buffer_elem_bytes,
        region_names,
        region_limits,
        sites: ctx.sites,
        entry: entry.clone(),
    })
}

fn push_pred_guards(pred: &PredVal, guards: &mut Vec<LinearCmp>) {
    match pred {
        PredVal::Cmp(c) => guards.push(c.duplicate()),
        PredVal::And(a, b) => {
            push_pred_guards(a, guards);
            push_pred_guards(b, guards);
        }
        _ => {}
    }
}

// --- Pure helpers ---

fn is_allowed_pure_alu(op: &str) -> bool {
    matches!(
        op,
        "mov"
            | "cvt"
            | "cvta"
            | "add"
            | "sub"
            | "mul"
            | "mad"
            | "fma"
            | "div"
            | "rem"
            | "abs"
            | "neg"
            | "min"
            | "max"
            | "and"
            | "or"
            | "xor"
            | "not"
            | "shl"
            | "shr"
            | "setp"
            | "selp"
            | "rcp"
            | "rsqrt"
            | "sqrt"
            | "ex2"
            | "lg2"
            | "sin"
            | "cos"
            | "tanh"
            | "lop3"
            | "prmt"
            | "bfe"
            | "bfi"
    )
}

fn is_unit_var(e: &LinearExpr, var_id: u32) -> bool {
    e.constant == 0 && e.terms.len() == 1 && e.terms[0].var_id == var_id && e.terms[0].coeff == 1
}

fn collect_dst_names(op: &Operand, out: &mut BTreeSet<String>) {
    match op {
        Operand::Reg(r) => {
            out.insert(r.clone());
        }
        Operand::DualReg(a, b) => {
            if a != "_" {
                out.insert(a.clone());
            }
            if b != "_" {
                out.insert(b.clone());
            }
        }
        Operand::Tuple(items) => {
            for item in items {
                collect_dst_names(item, out);
            }
        }
        _ => {}
    }
}

fn parse_grid_upper(expr: &str, dims: &BTreeMap<String, DimBound>) -> Option<i64> {
    if let Ok(v) = expr.trim().parse::<i64>() {
        return Some((v - 1).max(0));
    }
    if let Some(b) = dims.get(expr.trim()) {
        return b.eq.or(b.max).map(|v| (v as i64 - 1).max(0));
    }
    None
}

fn resolve_dim_token(
    tok: &str,
    dim_exprs: &BTreeMap<String, LinearExpr>,
    var_table: &mut VarTable,
) -> LinearExpr {
    let t = tok.trim();
    if let Ok(c) = t.parse::<i64>() {
        return expr_const(c);
    }
    if let Some(e) = dim_exprs.get(t) {
        return e.duplicate();
    }
    let id = var_table.intern(
        t.to_string(),
        VarUniformity::Grid,
        Some(1),
        None,
        None,
        false,
    );
    expr_var(id, VarScope::CtaUniform)
}

fn resolve_buffer_2d_shape(
    shape: &[String],
    dim_exprs: &BTreeMap<String, LinearExpr>,
    var_table: &mut VarTable,
) -> Result<(LinearExpr, LinearExpr, Option<i64>), LowerError> {
    if shape.is_empty() {
        return Err(LowerError::contract(1, "buffer shape cannot be empty"));
    }
    if shape.len() == 1 {
        let cols = resolve_dim_token(&shape[0], dim_exprs, var_table);
        return Ok((expr_const(1), cols, None));
    }
    let cols = resolve_dim_token(
        shape.last().map(String::as_str).unwrap_or("1"),
        dim_exprs,
        var_table,
    );
    let mut const_prod: i64 = 1;
    let mut sym_leading: Vec<LinearExpr> = Vec::new();
    for tok in &shape[..shape.len() - 1] {
        let e = resolve_dim_token(tok, dim_exprs, var_table);
        if let Some(c) = expr_as_const(&e) {
            const_prod = const_prod.saturating_mul(c);
        } else {
            sym_leading.push(e);
        }
    }
    let rows = match sym_leading.len() {
        0 => expr_const(const_prod),
        1 => expr_scale(&sym_leading[0], const_prod),
        _ => {
            let id = var_table.fresh("dim_rows_prod", VarUniformity::Grid, Some(1), None, None);
            expr_var(id, VarScope::CtaUniform)
        }
    };
    // For 3D+ buffers (`shape.len() > 2`), compute constant inner stride `prod(shape[1..])`
    // to cleanly extract the true outermost `slot` index for `null_slot_protected` buffers.
    let outer_stride = if shape.len() > 2 {
        let mut inner: Option<i64> = Some(1);
        for tok in &shape[1..] {
            let e = resolve_dim_token(tok, dim_exprs, var_table);
            inner = match (inner, expr_as_const(&e)) {
                (Some(a), Some(b)) => a.checked_mul(b),
                _ => None,
            };
        }
        inner
    } else {
        None
    };
    Ok((rows, cols, outer_stride))
}

fn split_by_constant_stride(elem_off: &LinearExpr, stride: i64) -> (LinearExpr, LinearExpr) {
    let mut row_terms = Vec::new();
    let mut col_terms = Vec::new();
    for t in &elem_off.terms {
        if t.coeff % stride == 0 {
            row_terms.push(LinearTerm {
                coeff: t.coeff / stride,
                var_id: t.var_id,
                scope: t.scope,
            });
        } else {
            col_terms.push(*t);
        }
    }
    let row_const = elem_off.constant.div_euclid(stride);
    let col_const = elem_off.constant.rem_euclid(stride);
    (
        super::sym::expr_normalize(&row_terms, row_const),
        super::sym::expr_normalize(&col_terms, col_const),
    )
}

fn pred_to_branch_cond(pred: &PredVal) -> BranchCond {
    match pred {
        PredVal::Cmp(c) => BranchCond::Linear(c.duplicate()),
        _ => BranchCond::OpaqueNonUniform,
    }
}

fn body_contains_mbarrier_or_cluster_async(stmts: &[CoreStmt]) -> bool {
    for st in stmts {
        match st {
            CoreStmt::Inst { inst, .. } => {
                if matches!(
                    inst,
                    CoreInst::MbarrierInit { .. }
                        | CoreInst::MbarrierInitFence
                        | CoreInst::MbarrierArriveExpectTx { .. }
                        | CoreInst::ClusterStoreAsync { .. }
                ) {
                    return true;
                }
            }
            CoreStmt::If {
                then_body,
                else_body,
                ..
            } => {
                if body_contains_mbarrier_or_cluster_async(then_body)
                    || body_contains_mbarrier_or_cluster_async(else_body)
                {
                    return true;
                }
            }
            CoreStmt::Loop { body, .. } | CoreStmt::ElectOne { body, .. } => {
                if body_contains_mbarrier_or_cluster_async(body) {
                    return true;
                }
            }
        }
    }
    false
}

fn is_pure_return_body(stmts: &[CoreStmt]) -> bool {
    stmts.len() == 1
        && matches!(
            stmts[0],
            CoreStmt::Inst {
                inst: CoreInst::Return,
                ..
            }
        )
}

fn body_always_returns(stmts: &[CoreStmt]) -> bool {
    stmts.iter().any(|s| match s {
        CoreStmt::Inst {
            inst: CoreInst::Return,
            ..
        } => true,
        CoreStmt::If {
            then_body,
            else_body,
            ..
        } => body_always_returns(then_body) && body_always_returns(else_body),
        _ => false,
    })
}

fn is_integer_ptx_inst(inst: &PtxInst) -> bool {
    inst.modifiers.iter().any(|m| {
        matches!(
            m.as_str(),
            "u8" | "u16"
                | "u32"
                | "u64"
                | "s8"
                | "s16"
                | "s32"
                | "s64"
                | "b8"
                | "b16"
                | "b32"
                | "b64"
        )
    })
}

fn is_unsigned_ptx_inst(inst: &PtxInst) -> bool {
    inst.modifiers
        .iter()
        .any(|m| matches!(m.as_str(), "u8" | "u16" | "u32" | "u64"))
}

fn parse_setp_cmp(mods: &[String]) -> Option<CmpOp> {
    for m in mods {
        match m.as_str() {
            "eq" | "equ" => return Some(CmpOp::Eq),
            "ne" | "neu" => return Some(CmpOp::Ne),
            "lt" | "ltu" | "lo" => return Some(CmpOp::Lt),
            "le" | "leu" | "ls" => return Some(CmpOp::Le),
            "gt" | "gtu" | "hi" => return Some(CmpOp::Gt),
            "ge" | "geu" | "hs" => return Some(CmpOp::Ge),
            _ => {}
        }
    }
    None
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum IvRepr {
    U16,
    S16,
    U32,
    S32,
    U64,
    S64,
    B32,
    B64,
}

impl IvRepr {
    fn is_unsigned(self) -> bool {
        matches!(self, Self::U16 | Self::U32 | Self::U64)
    }

    fn bounds(self) -> Option<(i64, i64)> {
        match self {
            Self::U16 => Some((0, i64::from(u16::MAX))),
            Self::S16 => Some((i64::from(i16::MIN), i64::from(i16::MAX))),
            Self::U32 => Some((0, i64::from(u32::MAX))),
            Self::S32 => Some((i64::from(i32::MIN), i64::from(i32::MAX))),
            Self::U64 => Some((0, i64::MAX)),
            Self::S64 => Some((i64::MIN, i64::MAX)),
            Self::B32 | Self::B64 => None,
        }
    }

    fn width_bits(self) -> u32 {
        match self {
            Self::U16 | Self::S16 => 16,
            Self::U32 | Self::S32 | Self::B32 => 32,
            Self::U64 | Self::S64 | Self::B64 => 64,
        }
    }
}

fn parse_iv_repr(inst: &PtxInst) -> Option<IvRepr> {
    for m in &inst.modifiers {
        match m.as_str() {
            "u16" => return Some(IvRepr::U16),
            "s16" => return Some(IvRepr::S16),
            "u32" => return Some(IvRepr::U32),
            "s32" => return Some(IvRepr::S32),
            "u64" => return Some(IvRepr::U64),
            "s64" => return Some(IvRepr::S64),
            "b32" => return Some(IvRepr::B32),
            "b64" => return Some(IvRepr::B64),
            _ => {}
        }
    }
    None
}

fn intersect_iv_reprs(upd: Option<IvRepr>, cmp: Option<IvRepr>) -> Option<(i64, i64)> {
    let upd_r = upd?;
    let cmp_r = cmp?;
    let eff_cmp = match cmp_r {
        IvRepr::B32 | IvRepr::B64 => {
            if cmp_r.width_bits() == upd_r.width_bits() {
                upd_r
            } else {
                return None;
            }
        }
        other => other,
    };
    let eff_upd = match upd_r {
        IvRepr::B32 | IvRepr::B64 => {
            if upd_r.width_bits() == eff_cmp.width_bits() {
                eff_cmp
            } else {
                return None;
            }
        }
        other => other,
    };
    let (u_lo, u_hi) = eff_upd.bounds()?;
    let (c_lo, c_hi) = eff_cmp.bounds()?;
    let lo = u_lo.max(c_lo);
    let hi = u_hi.min(c_hi);
    (lo <= hi).then_some((lo, hi))
}

struct LoopIvCandidate {
    iv_var_id: u32,
    init: LinearExpr,
    step: i64,
    upd_repr: Option<IvRepr>,
}

fn record_iv_step(
    step_by_reg: &mut BTreeMap<String, Option<(i64, Option<IvRepr>)>>,
    dst: &str,
    step: i64,
    upd_repr: Option<IvRepr>,
) {
    step_by_reg
        .entry(dst.to_string())
        .and_modify(|prev| {
            *prev = match *prev {
                Some((a, prev_repr))
                    if a.signum() == step.signum() && a != 0 && prev_repr == upd_repr =>
                {
                    a.checked_add(step).map(|s| (s, prev_repr))
                }
                _ => None,
            };
        })
        .or_insert(Some((step, upd_repr)));
}

/// Computes blocks inside `loop_nodes` guaranteed to execute exactly once on every taken back-edge
/// iteration (strictly outside inner loops and dominating every latch via `cfg.dom`).
fn compute_uncond_body_blocks(
    cfg: &Cfg<'_>,
    header: usize,
    body_start: usize,
    loop_nodes: &BTreeSet<usize>,
) -> BTreeSet<usize> {
    let mut inner_loop_nodes: BTreeSet<usize> = BTreeSet::new();
    for (&ih, inodes) in &cfg.loops {
        if ih != header && loop_nodes.contains(&ih) {
            inner_loop_nodes.extend(inodes.iter().copied());
        }
    }
    let latches: Vec<usize> = cfg
        .back_edges
        .iter()
        .filter_map(|&(u, h)| (h == header && loop_nodes.contains(&u)).then_some(u))
        .collect();
    if latches.is_empty() || !loop_nodes.contains(&body_start) {
        return BTreeSet::new();
    }
    loop_nodes
        .iter()
        .copied()
        .filter(|&cand| {
            cand != header
                && !inner_loop_nodes.contains(&cand)
                && latches.iter().all(|&l| cfg.dom[l].contains(&cand))
        })
        .collect()
}

fn collect_pred_conjuncts(pred: &PredVal, out: &mut Vec<LinearCmp>) {
    match pred {
        PredVal::Cmp(c) => out.push(c.duplicate()),
        PredVal::And(a, b) => {
            collect_pred_conjuncts(a, out);
            collect_pred_conjuncts(b, out);
        }
        PredVal::Const(_) | PredVal::Or(_, _) | PredVal::Opaque { .. } => {}
    }
}

fn flip_cmp_op(op: CmpOp) -> CmpOp {
    match op {
        CmpOp::Eq => CmpOp::Eq,
        CmpOp::Ne => CmpOp::Ne,
        CmpOp::Lt => CmpOp::Gt,
        CmpOp::Le => CmpOp::Ge,
        CmpOp::Gt => CmpOp::Lt,
        CmpOp::Ge => CmpOp::Le,
    }
}

fn extract_loop_bound(
    cont_pred: &PredVal,
    header_cmp_reprs: &[(LinearCmp, Option<IvRepr>)],
    iv_candidates: &[LoopIvCandidate],
    all_loop_iv_ids: &BTreeSet<u32>,
) -> Option<LoopBound> {
    let mut conjuncts = Vec::new();
    collect_pred_conjuncts(cont_pred, &mut conjuncts);

    for cmp in &conjuncts {
        let cmp_repr = header_cmp_reprs
            .iter()
            .find(|(hc, _)| hc == cmp)
            .and_then(|(_, r)| *r);
        let diff = expr_sub(&cmp.lhs, &cmp.rhs);
        for cand in iv_candidates {
            let mut iv_coeff: i64 = 0;
            let mut rest_terms = Vec::new();
            let mut coeff_ok = true;
            for t in &diff.terms {
                if t.var_id == cand.iv_var_id {
                    match iv_coeff.checked_add(t.coeff) {
                        Some(v) => iv_coeff = v,
                        None => {
                            coeff_ok = false;
                            break;
                        }
                    }
                } else {
                    rest_terms.push(*t);
                }
            }
            if !coeff_ok || iv_coeff == 0 {
                continue;
            }
            let (norm_coeff, norm_op, bound_expr) = if iv_coeff > 0 {
                let mut neg_terms = Vec::with_capacity(rest_terms.len());
                let mut neg_ok = true;
                for t in rest_terms {
                    match t.coeff.checked_neg() {
                        Some(nc) => neg_terms.push(LinearTerm {
                            coeff: nc,
                            var_id: t.var_id,
                            scope: t.scope,
                        }),
                        None => {
                            neg_ok = false;
                            break;
                        }
                    }
                }
                let Some(neg_const) = diff.constant.checked_neg() else {
                    continue;
                };
                if !neg_ok {
                    continue;
                }
                (
                    iv_coeff,
                    cmp.op,
                    LinearExpr {
                        terms: neg_terms,
                        constant: neg_const,
                    },
                )
            } else {
                let Some(pos_coeff) = iv_coeff.checked_neg() else {
                    continue;
                };
                (
                    pos_coeff,
                    flip_cmp_op(cmp.op),
                    LinearExpr {
                        terms: rest_terms,
                        constant: diff.constant,
                    },
                )
            };

            if matches!(norm_op, CmpOp::Eq) {
                continue;
            }
            if bound_expr
                .terms
                .iter()
                .any(|t| all_loop_iv_ids.contains(&t.var_id))
            {
                continue;
            }
            if cand.init.terms.iter().any(|t| t.var_id == cand.iv_var_id) {
                continue;
            }
            let Some((min_repr, max_repr)) = intersect_iv_reprs(cand.upd_repr, cmp_repr) else {
                continue;
            };
            return Some(LoopBound {
                iv_var_id: cand.iv_var_id,
                iv_coeff: norm_coeff,
                op: norm_op,
                bound: bound_expr,
                init: cand.init.duplicate(),
                step: cand.step,
                min_repr,
                max_repr,
            });
        }
    }
    None
}
