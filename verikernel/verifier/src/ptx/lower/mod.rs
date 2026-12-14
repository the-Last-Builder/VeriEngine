//! Fail-closed lifter from canonical `sm_90a`/`sm_120`/`sm_120a` PTX into `verikernel-core`'s
//! Verus-verified structured IR (`CoreProgram` + `LaunchContract`).

mod abi;
mod control;
mod dataflow;
mod memory;
mod sync;

pub use abi::{ResolvedEntryParam, ResolvedParamTarget, SyncParamRole, resolve_entry_params};

use super::ast::{
    Operand, PtxDataDecl, PtxEntry, PtxInst, PtxModule, PtxStmt, PtxTarget, ptx_type_bytes,
};
use super::cfg::{Cfg, build_and_validate_cfg};
use super::normalize::{SiteOriginTable, normalize_entry_with_externs};
use super::sym::{NdStride, SymEnv, VarTable, VarUniformity, expr_as_const, expr_const, expr_var};
use crate::spec::{
    BufferAccess, LaunchBinding, OpSpec, ParamSpec, SpecDType, SymmetricBufferView,
    SyncChannelKind, TensorMapOobFill,
};
use crate::verify::ExternTransportContract;
use abi::{parse_grid_dim_expr, resolve_buffer_shape};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use verikernel_core::ir::{
    AtomicOp, AtomicScope, BufferContract, BufferViewKind, CheckDomain, CmpOp, CoreProgram, DType,
    EntryParamContract, LaunchContract, LinearCmp, LinearExpr, LinearTerm, SharedRegionContract,
    SwizzleKind, SyncChannelContract, TargetArch, TensorMapContract, VarScope, WgmmaKind,
};

/// Recorded global memory access metadata emitted once by `ptx::lower`.
#[derive(Debug)]
pub struct GlobalSiteMeta {
    pub buf_id: u32,
    pub buf_name: String,
    pub row: LinearExpr,
    pub col: LinearExpr,
    /// Outermost-to-innermost N-D element coordinates (`[col]` for 1D, `[row, col]` for 2D,
    /// `[c0, c1, ...]` for rank >= 3).
    pub coords: Vec<LinearExpr>,
    /// Exact flat element offset from the buffer base before N-D factoring (if linear).
    pub linear_elem_offset: Option<LinearExpr>,
    pub width_elems: u32,
    pub width_bytes: u32,
    pub guards: Vec<LinearCmp>,
    pub is_store: bool,
    pub is_multimem_reduce: bool,
    pub broadcast_rank_axis: bool,
}

/// Recorded shared memory load/store/ldmatrix metadata emitted once by `ptx::lower`.
#[derive(Debug)]
pub struct SharedSiteMeta {
    pub region_id: u32,
    pub byte_offset: LinearExpr,
    pub width_bytes: u32,
    pub swizzle: Option<(SwizzleKind, u32, u32)>,
    pub swizzle_row: Option<LinearExpr>,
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
    pub dst_swizzle_row: Option<LinearExpr>,
    /// Optional 4-operand `cp.async` zero-fill source predicate (`src_size > 0`).
    pub src_guard: Option<LinearCmp>,
    pub guards: Vec<LinearCmp>,
}

/// Recorded TMA linear or tensor-map transfer metadata emitted once by `ptx::lower`.
#[derive(Debug)]
pub struct TmaSiteMeta {
    pub is_store: bool,
    pub map_id: Option<u32>,
    pub map_name: Option<String>,
    pub buf_id: u32,
    pub buf_name: String,
    /// Innermost-first tile coordinates for `cp.async.bulk.tensor` (empty for linear bulk).
    pub coords: Vec<LinearExpr>,
    /// Linear transfer row/col/width when `map_id.is_none()`.
    pub linear_row: Option<LinearExpr>,
    pub linear_col: Option<LinearExpr>,
    pub linear_width_elems: u32,
    pub smem_region_id: u32,
    pub smem_byte_offset: LinearExpr,
    pub tile_bytes: u32,
    pub swizzle: SwizzleKind,
    pub box_dims: Vec<u32>,
    pub elem_bytes: u32,
    pub guards: Vec<LinearCmp>,
}

/// Recorded commutative `atom` / `red` instruction metadata emitted once by `ptx::lower`.
#[derive(Debug)]
pub struct AtomicSiteMeta {
    pub is_global: bool,
    pub op: AtomicOp,
    pub scope: AtomicScope,
    pub dtype: String,
    pub is_reduction: bool,
    pub buf_id: Option<u32>,
    pub buf_name: Option<String>,
    pub row: Option<LinearExpr>,
    pub col: Option<LinearExpr>,
    pub region_id: Option<u32>,
    pub byte_offset: Option<LinearExpr>,
    pub width_bytes: u32,
    pub guards: Vec<LinearCmp>,
}

/// Recorded Hopper `wgmma.mma_async` metadata emitted once by `ptx::lower`.
#[derive(Debug)]
pub struct WgmmaSiteMeta {
    pub kind: WgmmaKind,
    pub d_dtype: DType,
    pub a_in_regs: bool,
    pub a_region_id: Option<u32>,
    pub a_byte_offset: Option<LinearExpr>,
    pub a_lbo_bytes: u32,
    pub a_sbo_bytes: u32,
    pub a_swizzle: SwizzleKind,
    pub b_region_id: u32,
    pub b_byte_offset: LinearExpr,
    pub b_lbo_bytes: u32,
    pub b_sbo_bytes: u32,
    pub b_swizzle: SwizzleKind,
    pub trans_a: bool,
    pub trans_b: bool,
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
    /// Ring-stage / toggle cycles `(cycle_vars, modulus, init_0)` where at iteration `t`,
    /// `cycle_vars[k] == (init_0 - k + t) mod modulus`.
    pub ring_cycles: Vec<(Vec<u32>, i64, i64)>,
}

/// Single-source lowering side-table populated once during `lower_entry_to_core` and consumed
/// by `verify::numerics` and `verify::functional` (eliminating duplicate frontends).
/// All instruction-indexed maps are keyed by normalized `inst.site_id`.
#[derive(Debug, Default)]
pub struct SiteLoweringTable {
    /// PTX parameter name -> `OpSpec` param name (or `"zero"` / tensor map key), honoring `launch.arg_map`.
    pub param_to_spec: BTreeMap<String, String>,
    pub global_sites: BTreeMap<u32, GlobalSiteMeta>,
    pub shared_sites: BTreeMap<u32, SharedSiteMeta>,
    pub cp_async_sites: BTreeMap<u32, CpAsyncSiteMeta>,
    pub tma_sites: BTreeMap<u32, TmaSiteMeta>,
    pub atomic_sites: BTreeMap<u32, AtomicSiteMeta>,
    pub wgmma_sites: BTreeMap<u32, WgmmaSiteMeta>,
    pub loop_headers: BTreeMap<usize, LoopHeaderMeta>,
    /// Linear predicate comparisons extracted for `setp` instructions (`inst.site_id -> LinearCmp`).
    pub setp_cmps: BTreeMap<u32, LinearCmp>,
    /// Compound predicate formulas extracted for `setp` instructions (`inst.site_id -> PredVal`).
    pub setp_preds: BTreeMap<u32, crate::ptx::sym::PredVal>,
    /// Maps fresh non-negative clamp variable IDs (`max.s32(ea, 0)`) to their unclamped `ea`.
    pub clamp_raw_lower: BTreeMap<u32, LinearExpr>,
}

/// Complete lowered artifact ready for `verikernel_core::checker::emit_verified_obligations`,
/// dual-SMT discharge, CFG numerics analysis, and coordinate-aware functional verification.
#[derive(Debug)]
pub struct LoweredKernel {
    pub core_prog: CoreProgram,
    pub launch_contract: LaunchContract,
    pub var_table: VarTable,
    pub buffer_names: BTreeMap<u32, String>,
    pub buffer_elem_bytes: BTreeMap<u32, u32>,
    pub region_names: BTreeMap<u32, String>,
    pub region_limits: BTreeMap<u32, u32>,
    pub sites: SiteLoweringTable,
    pub entry: PtxEntry,
    pub cfg: Cfg,
    pub data_decls: Vec<PtxDataDecl>,
    pub origins: SiteOriginTable,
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

pub(super) struct BufferMeta {
    pub(super) buf_id: u32,
    pub(super) name: String,
    pub(super) access: BufferAccess,
    pub(super) elem_bytes: u32,
    pub(super) dim_cols_const: Option<i64>,
    pub(super) dim_cols_var: Option<u32>,
    /// Outermost-to-innermost N-D symbolic buffer dimensions.
    pub(super) nd_dims: Vec<LinearExpr>,
    /// Outermost-to-innermost stride atoms matching `nd_dims` (`Const` or `Var`).
    pub(super) nd_strides: Vec<Option<NdStride>>,
    /// Product of inner dimensions `shape[1..]` for `shape.len() >= 3` (separates true outermost `slot`).
    pub(super) outer_stride_elems: Option<i64>,
    pub(super) is_nd_gt2: bool,
    pub(super) null_slot_protected: bool,
    pub(super) int_value_range: Option<(i64, i64)>,
}

impl Clone for BufferMeta {
    fn clone(&self) -> Self {
        Self {
            buf_id: self.buf_id,
            name: self.name.clone(),
            access: self.access,
            elem_bytes: self.elem_bytes,
            dim_cols_const: self.dim_cols_const,
            dim_cols_var: self.dim_cols_var,
            nd_dims: self.nd_dims.iter().map(LinearExpr::duplicate).collect(),
            nd_strides: self.nd_strides.clone(),
            outer_stride_elems: self.outer_stride_elems,
            is_nd_gt2: self.is_nd_gt2,
            null_slot_protected: self.null_slot_protected,
            int_value_range: self.int_value_range,
        }
    }
}

#[derive(Clone, Debug)]
pub(super) struct TensorMapMeta {
    pub(super) map_id: u32,
    pub(super) map_name: String,
    pub(super) buf_id: u32,
    pub(super) buf_name: String,
    pub(super) rank: usize,
    pub(super) elem_bytes: u32,
    pub(super) box_dims: Vec<u32>,
    pub(super) tile_bytes: u32,
    pub(super) swizzle: SwizzleKind,
}

#[derive(Clone, Debug)]
pub(super) struct SmemMeta {
    pub(super) region_id: u32,
    pub(super) name: String,
    pub(super) size_bytes: u32,
}

pub(super) struct RingStageMeta {
    pub(super) n_stages: i64,
    pub(super) init_val: i64,
    /// Enclosing `(wg_root_if_id, wg_arm_id)` when created inside a warpgroup-partition `If`.
    pub(super) wg_ctx: Option<(u32, u32)>,
    pub(super) loop_iv: Option<(u32, LinearExpr, i64, CmpOp, LinearExpr)>,
}

pub(super) struct LowerCtx<'a> {
    pub(super) entry: &'a PtxEntry,
    pub(super) spec: &'a OpSpec,
    pub(super) launch: &'a LaunchBinding,
    pub(super) extern_transports: &'a BTreeMap<String, ExternTransportContract>,
    pub(super) var_table: VarTable,
    pub(super) buffers_by_param: BTreeMap<String, BufferMeta>,
    pub(super) local_slice_buffers_by_param: BTreeMap<String, BufferMeta>,
    pub(super) multicast_buffers_by_param: BTreeMap<String, BufferMeta>,
    pub(super) peer_tables_by_param: BTreeMap<String, u32>,
    pub(super) multicast_buf_ids: BTreeSet<u32>,
    pub(super) sync_params_by_param: BTreeMap<String, (u32, SyncParamRole)>,
    pub(super) mc_arrive_steps: BTreeMap<u32, u32>,
    pub(super) buffers_by_id: BTreeMap<u32, BufferMeta>,
    pub(super) buf_id_by_name: BTreeMap<String, u32>,
    pub(super) const_buffers_by_name: BTreeMap<String, BufferMeta>,
    pub(super) const_buf_ids: BTreeSet<u32>,
    pub(super) tensor_maps_by_param: BTreeMap<String, TensorMapMeta>,
    pub(super) tensor_maps_by_id: BTreeMap<u32, TensorMapMeta>,
    pub(super) scalars_by_param: BTreeMap<String, LinearExpr>,
    pub(super) smem_by_name: BTreeMap<String, SmemMeta>,
    pub(super) smem_align_by_id: BTreeMap<u32, u32>,
    /// Region-scoped linear input TMA row-byte widths pre-scanned across the entry so consumer
    /// warpgroups lowered before producer warpgroups resolve scale coordinates strictly within
    /// the same shared-memory region.
    pub(super) tma_linear_row_bytes_by_region: BTreeMap<u32, BTreeSet<u32>>,
    pub(super) mbarriers_by_key: BTreeMap<(u32, i64), u32>,
    pub(super) mbarrier_expected_arrivals: BTreeMap<(u32, i64), u32>,
    pub(super) ring_var_meta: BTreeMap<u32, RingStageMeta>,
    pub(super) mbarrier_ring_stage: BTreeMap<u32, Vec<u32>>,
    pub(super) wg_partition_ctx: Option<(u32, u32)>,
    pub(super) next_wg_root_if_id: u32,
    pub(super) next_wg_arm_id: u32,
    pub(super) next_mb_id: u32,
    pub(super) tid_x_var: u32,
    pub(super) tid_y_var: u32,
    pub(super) tid_z_var: u32,
    pub(super) laneid_var: u32,
    pub(super) warpid_var: u32,
    pub(super) warpgroup_id_var: u32,
    pub(super) wg_warp_var: u32,
    pub(super) lane_group_var: u32,
    pub(super) lane_bit4_var: u32,
    pub(super) lane_bit3_var: u32,
    pub(super) lane_bit2_var: u32,
    pub(super) lane_bit1_var: u32,
    pub(super) lane_bit0_var: u32,
    pub(super) ctaid_vars: [u32; 3],
    pub(super) nctaid_vars: [u32; 3],
    pub(super) cluster_rank_var: u32,
    pub(super) world_size_expr: Option<LinearExpr>,
    pub(super) world_size_const: Option<u32>,
    pub(super) rank_expr: Option<LinearExpr>,
    pub(super) path_guards: Vec<LinearCmp>,
    setp_cmp_reprs: Vec<(LinearCmp, Option<control::IvRepr>)>,
    pub(super) sites: SiteLoweringTable,
}

impl<'a> LowerCtx<'a> {
    fn new(
        module: &'a PtxModule,
        entry: &'a PtxEntry,
        data_decls: &'a [PtxDataDecl],
        spec: &'a OpSpec,
        launch: &'a LaunchBinding,
        extern_transports: &'a BTreeMap<String, ExternTransportContract>,
    ) -> Result<(Self, LaunchContract), LowerError> {
        spec.validate()
            .map_err(|e| LowerError::contract(1, e.message))?;
        launch
            .validate_multi_gpu(spec)
            .map_err(|e| LowerError::contract(1, e.message))?;

        let target_arch = match (&module.target, launch.parsed_target_arch()) {
            (PtxTarget::Sm90, Some(TargetArch::Sm90)) => TargetArch::Sm90,
            (PtxTarget::Sm90a, Some(TargetArch::Sm90a)) => TargetArch::Sm90a,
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
        if let Some([cx, cy, cz]) = entry.reqnctapercluster {
            let req_ctas = cx.saturating_mul(cy).saturating_mul(cz);
            if req_ctas != launch.cluster_ctas || (launch.cluster_ctas > 1 && (cy != 1 || cz != 1))
            {
                return Err(LowerError::contract(
                    1,
                    format!(
                        "PTX `.reqnctapercluster {cx},{cy},{cz}` disagrees with launch cluster_ctas={}",
                        launch.cluster_ctas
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
        let lane_bit4_var = var_table.intern(
            "lane_bit4",
            VarUniformity::Thread,
            Some(0),
            Some(1),
            None,
            true,
        );
        let lane_bit3_var = var_table.intern(
            "lane_bit3",
            VarUniformity::Thread,
            Some(0),
            Some(1),
            None,
            true,
        );
        let lane_bit2_var = var_table.intern(
            "lane_bit2",
            VarUniformity::Thread,
            Some(0),
            Some(1),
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
            lane_group_var,
            LinearExpr {
                terms: vec![
                    LinearTerm {
                        coeff: 4,
                        var_id: lane_bit4_var,
                        scope: VarScope::ThreadLocal,
                    },
                    LinearTerm {
                        coeff: 2,
                        var_id: lane_bit3_var,
                        scope: VarScope::ThreadLocal,
                    },
                    LinearTerm {
                        coeff: 1,
                        var_id: lane_bit2_var,
                        scope: VarScope::ThreadLocal,
                    },
                ],
                constant: 0,
            },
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
        let wgs_in_cta = block_threads.div_ceil(128).max(1);
        let wg_warp_max = i64::from(warps_in_cta.min(4).saturating_sub(1));
        let warpgroup_id_var = var_table.intern(
            "warpgroup_id",
            VarUniformity::Thread,
            Some(0),
            Some(i64::from(wgs_in_cta.saturating_sub(1))),
            None,
            true,
        );
        let wg_warp_var = var_table.intern(
            "wg_warp",
            VarUniformity::Thread,
            Some(0),
            Some(wg_warp_max),
            None,
            true,
        );
        let warpid_var = var_table.intern(
            "warpid",
            VarUniformity::Thread,
            Some(0),
            Some(i64::from(warps_in_cta.saturating_sub(1))),
            None,
            true,
        );
        var_table.set_linear_def(
            warpid_var,
            LinearExpr {
                terms: vec![
                    LinearTerm {
                        coeff: 4,
                        var_id: warpgroup_id_var,
                        scope: VarScope::WarpgroupUniform,
                    },
                    LinearTerm {
                        coeff: 1,
                        var_id: wg_warp_var,
                        scope: VarScope::WarpUniform,
                    },
                ],
                constant: 0,
            },
        );
        if launch.block[1] == 1 && launch.block[2] == 1 {
            var_table.set_linear_def(
                tid_x_var,
                LinearExpr {
                    terms: vec![
                        LinearTerm {
                            coeff: 32,
                            var_id: warpid_var,
                            scope: VarScope::WarpUniform,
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
                        scope: VarScope::WarpUniform,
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

        // Intern named dimensions from `OpSpec.dims`, intersecting any unbounded (`max: None`)
        // dimension with the true ABI integer range of any `ParamSpec::Scalar` that binds it.
        let mut dim_exprs: BTreeMap<String, LinearExpr> = BTreeMap::new();
        let mut dim_var_ids: BTreeMap<String, u32> = BTreeMap::new();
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
                dim_var_ids.insert(dim_name.clone(), id);
                dim_exprs.insert(dim_name.clone(), expr_var(id, VarScope::WorldUniform));
            }
        }
        for p in &spec.params {
            if let ParamSpec::Scalar {
                dtype,
                binds_dim: Some(dname),
                positive,
                ..
            } = p
                && let Some(&vid) = dim_var_ids.get(dname)
            {
                let (abi_min, abi_max) = match dtype {
                    SpecDType::U8 => (Some(0i64), Some(i64::from(u8::MAX))),
                    SpecDType::U16 => (Some(0i64), Some(i64::from(u16::MAX))),
                    SpecDType::U32 => (Some(0i64), Some(i64::from(u32::MAX))),
                    SpecDType::I32 => (Some(i64::from(i32::MIN)), Some(i64::from(i32::MAX))),
                    SpecDType::U64 => (Some(0i64), Some(i64::MAX)),
                    _ => (None, None),
                };
                if let Some(lo) = abi_min {
                    var_table.tighten_min(vid, lo);
                }
                if *positive {
                    var_table.tighten_min(vid, 1);
                }
                if let Some(hi) = abi_max {
                    var_table.tighten_max(vid, hi);
                }
            }
        }

        // Intern `ctaid.{x,y,z}` and `nctaid.{x,y,z}` with exact `QF_LIA` grid bounds from
        // `launch.grid` (supporting `ShapeDimExpr` such as `"cdiv(M, 64)"` and `"2 * H"`).
        // In 1D clusters along x, `ctaid.x` and `cluster_ctarank` vary per CTA inside a cluster
        // (`VarUniformity::Cta`), while `ctaid.y`, `ctaid.z`, and `cluster_id.x` are cluster-uniform.
        let mut ctaid_vars = [0u32; 3];
        let mut nctaid_vars = [0u32; 3];
        let mut ctaid_max = [None; 3];
        let axis_names = ["ctaid.x", "ctaid.y", "ctaid.z"];
        let naxis_names = ["nctaid.x", "nctaid.y", "nctaid.z"];
        for axis in 0..3 {
            let (grid_lin_opt, max_v) =
                parse_grid_dim_expr(&launch.grid[axis], &dim_exprs, &mut var_table, &spec.dims);
            ctaid_max[axis] = max_v;
            let uniformity = if axis == 0 {
                VarUniformity::Cta
            } else {
                VarUniformity::Cluster
            };
            let nctaid_id = match &grid_lin_opt {
                Some(lin) => {
                    if let Some(c) = expr_as_const(lin) {
                        let c_pos = c.max(1);
                        var_table.intern(
                            naxis_names[axis],
                            VarUniformity::Grid,
                            Some(c_pos),
                            Some(c_pos),
                            None,
                            false,
                        )
                    } else {
                        let n_max = max_v.map(|m| m.saturating_add(1));
                        let nid = var_table.intern(
                            naxis_names[axis],
                            VarUniformity::Grid,
                            Some(1),
                            n_max,
                            None,
                            false,
                        );
                        var_table.set_linear_def(nid, lin.duplicate());
                        nid
                    }
                }
                None => var_table.intern(
                    naxis_names[axis],
                    VarUniformity::Grid,
                    Some(1),
                    max_v.map(|m| m.saturating_add(1)),
                    None,
                    false,
                ),
            };
            nctaid_vars[axis] = nctaid_id;
            ctaid_vars[axis] =
                var_table.intern(axis_names[axis], uniformity, Some(0), max_v, None, true);
            if let Some(lin) = grid_lin_opt
                && expr_as_const(&lin).is_none()
            {
                var_table.add_cmp(LinearCmp {
                    lhs: expr_var(ctaid_vars[axis], VarScope::WorldUniform),
                    op: CmpOp::Lt,
                    rhs: lin,
                });
            }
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
                        scope: VarScope::WorldUniform,
                    },
                    LinearTerm {
                        coeff: 1,
                        var_id: cluster_rank_var,
                        scope: VarScope::WorldUniform,
                    },
                ],
                constant: 0,
            };
            var_table.add_equality(expr_var(ctaid_vars[0], VarScope::WorldUniform), rhs);
        }

        // Intern multi-GPU world size, device rank (`VarUniformity::Rank`, `VarScope::CtaUniform`),
        // and cross-rank synchronization channels when `launch.multi_gpu` is declared.
        let mut world_size_expr: Option<LinearExpr> = None;
        let mut world_size_const: Option<u32> = None;
        let mut rank_var: Option<u32> = None;
        let mut rank_expr: Option<LinearExpr> = None;
        let mut sync_channel_contracts: Vec<SyncChannelContract> = Vec::new();
        if let Some(mg) = &launch.multi_gpu {
            let ws_e = dim_exprs
                .get(&mg.world_dim)
                .map(LinearExpr::duplicate)
                .ok_or_else(|| {
                    LowerError::contract(
                        1,
                        format!(
                            "multi_gpu.world_dim `{}` is missing from OpSpec.dims",
                            mg.world_dim
                        ),
                    )
                })?;
            let ws_const = expr_as_const(&ws_e).and_then(|v| u32::try_from(v).ok());
            let rank_max = var_table.expr_max_val(&ws_e).map(|v| (v - 1).max(0));
            let r_id = var_table.intern("rank", VarUniformity::Rank, Some(0), rank_max, None, true);
            let r_e = expr_var(r_id, VarScope::CtaUniform);
            if ws_const.is_none() {
                var_table.add_cmp(LinearCmp {
                    lhs: r_e.duplicate(),
                    op: CmpOp::Lt,
                    rhs: ws_e.duplicate(),
                });
            }
            world_size_expr = Some(ws_e);
            world_size_const = ws_const;
            rank_var = Some(r_id);
            rank_expr = Some(r_e);
            for (ch_id, ch_decl) in (0_u32..).zip(mg.sync_channels.values()) {
                let uses_multicast =
                    matches!(ch_decl.kind, SyncChannelKind::MulticastCounter { .. });
                sync_channel_contracts.push(SyncChannelContract {
                    channel_id: ch_id,
                    max_ctas: ch_decl.max_ctas,
                    uses_multicast,
                });
            }
        }

        // Single-source fail-closed ABI parameter resolution shared with `makos_adapter`.
        let resolved_params = resolve_entry_params(entry, spec, launch)?;
        let pdl_dep_set: BTreeSet<&str> = launch.pdl_dependent.iter().map(String::as_str).collect();

        let mut buffers_by_param = BTreeMap::new();
        let mut local_slice_buffers_by_param = BTreeMap::new();
        let mut multicast_buffers_by_param = BTreeMap::new();
        let mut peer_tables_by_param = BTreeMap::new();
        let mut multicast_buf_ids = BTreeSet::new();
        let mut sync_params_by_param = BTreeMap::new();
        let mut buffers_by_id = BTreeMap::new();
        let mut buf_id_by_name = BTreeMap::new();
        let mut buf_id_by_spec_idx: BTreeMap<usize, u32> = BTreeMap::new();
        let mut tensor_maps_by_param = BTreeMap::new();
        let mut tensor_maps_by_id = BTreeMap::new();
        let mut scalars_by_param = BTreeMap::new();
        let mut param_to_spec = BTreeMap::new();
        let mut buffer_contracts = Vec::new();
        let mut entry_params = Vec::with_capacity(resolved_params.len());
        let mut tensor_map_contracts = Vec::new();
        let mut next_buf_id: u32 = 0;
        let mut next_map_id: u32 = 0;

        let ensure_spec_buffer = |spec_idx: usize,
                                  buf_id_by_spec_idx: &mut BTreeMap<usize, u32>,
                                  next_buf_id: &mut u32,
                                  buffer_contracts: &mut Vec<BufferContract>,
                                  buffers_by_id: &mut BTreeMap<u32, BufferMeta>,
                                  var_table: &mut VarTable|
         -> Result<BufferMeta, LowerError> {
            if let Some(&existing_id) = buf_id_by_spec_idx.get(&spec_idx)
                && let Some(meta) = buffers_by_id.get(&existing_id)
            {
                return Ok(meta.clone());
            }
            let ParamSpec::Buffer {
                name,
                dtype,
                shape,
                access,
                null_slot_protected,
                value_range,
                ..
            } = &spec.params[spec_idx]
            else {
                return Err(LowerError::contract(
                    1,
                    format!("expected buffer parameter at spec index {spec_idx}"),
                ));
            };
            let (_dim_rows, dim_cols, outer_stride_elems, nd_dims, nd_strides) =
                resolve_buffer_shape(shape, &dim_exprs, var_table)?;
            let dim_cols_const = expr_as_const(&dim_cols);
            let dim_cols_var = if dim_cols.terms.len() == 1
                && dim_cols.terms[0].coeff == 1
                && dim_cols.constant == 0
            {
                Some(dim_cols.terms[0].var_id)
            } else {
                None
            };
            let buf_id = *next_buf_id;
            *next_buf_id += 1;
            let writable = matches!(access, BufferAccess::Out | BufferAccess::InOut);
            let pdl_dependent = pdl_dep_set.contains(name.as_str());
            if *access == BufferAccess::In
                && let Some(inv) = spec.effective_elem_invariant(name)
            {
                var_table.set_buf_elem_invariant(buf_id, inv);
            }
            let core_dims: Vec<LinearExpr> =
                nd_dims.iter().rev().map(LinearExpr::duplicate).collect();
            buffer_contracts.push(BufferContract {
                buf_id,
                writable,
                pdl_dependent,
                null_slot_protected: *null_slot_protected,
                elem_bytes: dtype.elem_bytes(),
                dims: core_dims,
            });
            let int_value_range = if matches!(
                dtype,
                SpecDType::U8 | SpecDType::U16 | SpecDType::U32 | SpecDType::I32 | SpecDType::U64
            ) && let Some(vr) = value_range
                && vr.min.is_finite()
                && vr.max.is_finite()
                && vr.min.fract() == 0.0
                && vr.max.fract() == 0.0
                && vr.min <= vr.max
                && vr.min >= (i64::MIN as f64)
                && vr.max <= ((1i64 << 53) as f64)
                && vr.min >= -((1i64 << 53) as f64)
            {
                Some((vr.min as i64, vr.max as i64))
            } else {
                None
            };
            let meta = BufferMeta {
                buf_id,
                name: name.clone(),
                access: *access,
                elem_bytes: dtype.elem_bytes(),
                dim_cols_const,
                dim_cols_var,
                nd_dims,
                nd_strides,
                outer_stride_elems,
                is_nd_gt2: shape.len() > 2,
                null_slot_protected: *null_slot_protected,
                int_value_range,
            };
            buffers_by_id.insert(buf_id, meta.clone());
            buf_id_by_spec_idx.insert(spec_idx, buf_id);
            Ok(meta)
        };

        for (param_idx, rp) in resolved_params.iter().enumerate() {
            match &rp.target {
                ResolvedParamTarget::ZeroConst { .. } => {
                    param_to_spec.insert(rp.ptx_name.clone(), "zero".to_string());
                    scalars_by_param.insert(rp.ptx_name.clone(), expr_const(0));
                    entry_params.push(EntryParamContract {
                        param_idx: param_idx as u32,
                        bound_buf_id: None,
                        is_tensor_map: false,
                        view_kind: BufferViewKind::DefaultOrLocal,
                    });
                }
                ResolvedParamTarget::MultiGpuRank => {
                    let r_e = rank_expr
                        .as_ref()
                        .map(LinearExpr::duplicate)
                        .ok_or_else(|| {
                            LowerError::contract(1, "multi-GPU rank parameter missing rank var")
                        })?;
                    param_to_spec.insert(rp.ptx_name.clone(), "rank".to_string());
                    scalars_by_param.insert(rp.ptx_name.clone(), r_e);
                    entry_params.push(EntryParamContract {
                        param_idx: param_idx as u32,
                        bound_buf_id: None,
                        is_tensor_map: false,
                        view_kind: BufferViewKind::DefaultOrLocal,
                    });
                }
                ResolvedParamTarget::MultiGpuView { spec_idx, view } => {
                    let meta = ensure_spec_buffer(
                        *spec_idx,
                        &mut buf_id_by_spec_idx,
                        &mut next_buf_id,
                        &mut buffer_contracts,
                        &mut buffers_by_id,
                        &mut var_table,
                    )?;
                    let bound_id = meta.buf_id;
                    buf_id_by_name.insert(meta.name.clone(), bound_id);
                    param_to_spec.insert(rp.ptx_name.clone(), meta.name.clone());
                    let view_kind = match view {
                        SymmetricBufferView::LocalSlice { .. } => {
                            local_slice_buffers_by_param.insert(rp.ptx_name.clone(), meta);
                            BufferViewKind::DefaultOrLocal
                        }
                        SymmetricBufferView::PeerTable { .. } => {
                            peer_tables_by_param.insert(rp.ptx_name.clone(), bound_id);
                            BufferViewKind::PeerTable
                        }
                        SymmetricBufferView::Multicast { .. } => {
                            multicast_buf_ids.insert(bound_id);
                            multicast_buffers_by_param.insert(rp.ptx_name.clone(), meta);
                            BufferViewKind::Multicast
                        }
                    };
                    entry_params.push(EntryParamContract {
                        param_idx: param_idx as u32,
                        bound_buf_id: Some(bound_id),
                        is_tensor_map: false,
                        view_kind,
                    });
                }
                ResolvedParamTarget::MultiGpuSyncParam {
                    channel_name,
                    channel_id,
                    role,
                } => {
                    param_to_spec.insert(rp.ptx_name.clone(), channel_name.clone());
                    sync_params_by_param.insert(rp.ptx_name.clone(), (*channel_id, *role));
                    entry_params.push(EntryParamContract {
                        param_idx: param_idx as u32,
                        bound_buf_id: None,
                        is_tensor_map: false,
                        view_kind: BufferViewKind::DefaultOrLocal,
                    });
                }
                ResolvedParamTarget::TensorMap { spec_idx, map_name } => {
                    let Some(tmap_binding) = launch.tensor_maps.get(map_name) else {
                        return Err(LowerError::contract(
                            1,
                            format!("tensor map `{map_name}` missing from launch.tensor_maps"),
                        ));
                    };
                    let buf_meta = ensure_spec_buffer(
                        *spec_idx,
                        &mut buf_id_by_spec_idx,
                        &mut next_buf_id,
                        &mut buffer_contracts,
                        &mut buffers_by_id,
                        &mut var_table,
                    )?;
                    buf_id_by_name.insert(buf_meta.name.clone(), buf_meta.buf_id);
                    let ParamSpec::Buffer {
                        name: buf_name,
                        dtype,
                        ..
                    } = &spec.params[*spec_idx]
                    else {
                        return Err(LowerError::contract(
                            1,
                            format!("tensor map `{map_name}` does not target a buffer parameter"),
                        ));
                    };
                    let dims: Vec<LinearExpr> = buf_meta
                        .nd_dims
                        .iter()
                        .rev()
                        .map(LinearExpr::duplicate)
                        .collect();
                    let geom = tmap_binding
                        .validate_tile_geometry(map_name, dims.len(), dtype.elem_bytes())
                        .map_err(|msg| LowerError::contract(1, msg))?;
                    let swizzle = tmap_binding.swizzle.to_core_swizzle();
                    let map_id = next_map_id;
                    next_map_id += 1;
                    tensor_map_contracts.push(TensorMapContract {
                        map_id,
                        buf_id: buf_meta.buf_id,
                        elem_bytes: geom.elem_bytes,
                        dims,
                        box_dims: geom.box_dims.clone(),
                        elem_strides: geom.elem_strides,
                        tile_bytes: geom.tile_bytes,
                        swizzle,
                        oob_zero_fill: matches!(tmap_binding.oob_fill, TensorMapOobFill::Zero),
                    });
                    let tm_meta = TensorMapMeta {
                        map_id,
                        map_name: map_name.clone(),
                        buf_id: buf_meta.buf_id,
                        buf_name: buf_name.clone(),
                        rank: geom.rank,
                        elem_bytes: geom.elem_bytes,
                        box_dims: geom.box_dims,
                        tile_bytes: geom.tile_bytes,
                        swizzle,
                    };
                    tensor_maps_by_param.insert(rp.ptx_name.clone(), tm_meta.clone());
                    tensor_maps_by_id.insert(map_id, tm_meta);
                    param_to_spec.insert(rp.ptx_name.clone(), map_name.clone());
                    entry_params.push(EntryParamContract {
                        param_idx: param_idx as u32,
                        bound_buf_id: Some(buf_meta.buf_id),
                        is_tensor_map: true,
                        view_kind: BufferViewKind::DefaultOrLocal,
                    });
                }
                ResolvedParamTarget::SpecParam { spec_idx } => {
                    let pspec = &spec.params[*spec_idx];
                    param_to_spec.insert(rp.ptx_name.clone(), pspec.name().to_string());
                    match pspec {
                        ParamSpec::Buffer { .. } => {
                            let meta = ensure_spec_buffer(
                                *spec_idx,
                                &mut buf_id_by_spec_idx,
                                &mut next_buf_id,
                                &mut buffer_contracts,
                                &mut buffers_by_id,
                                &mut var_table,
                            )?;
                            let bound_id = meta.buf_id;
                            buf_id_by_name.insert(meta.name.clone(), bound_id);
                            buffers_by_param.insert(rp.ptx_name.clone(), meta);
                            entry_params.push(EntryParamContract {
                                param_idx: param_idx as u32,
                                bound_buf_id: Some(bound_id),
                                is_tensor_map: false,
                                view_kind: BufferViewKind::DefaultOrLocal,
                            });
                        }
                        ParamSpec::Scalar {
                            name,
                            dtype,
                            binds_dim,
                            positive,
                            ..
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
                                    SpecDType::U8
                                        | SpecDType::U16
                                        | SpecDType::U32
                                        | SpecDType::U64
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
                                expr_var(id, VarScope::WorldUniform)
                            };
                            scalars_by_param.insert(rp.ptx_name.clone(), expr);
                            entry_params.push(EntryParamContract {
                                param_idx: param_idx as u32,
                                bound_buf_id: None,
                                is_tensor_map: false,
                                view_kind: BufferViewKind::DefaultOrLocal,
                            });
                        }
                    }
                }
            }
        }

        // Ensure every buffer targeted by an external RDC transport contract is registered in
        // `buffer_contracts` even if it is not passed directly as a local `.entry` pointer param.
        for tc in extern_transports.values() {
            if let ExternTransportContract::PutNbi { dst_buf, .. } = tc
                && !buf_id_by_name.contains_key(dst_buf)
            {
                let Some(spec_idx) = spec.params.iter().position(|p| p.name() == dst_buf) else {
                    return Err(LowerError::contract(
                        1,
                        format!(
                            "extern transport PutNbi references unknown OpSpec buffer `{dst_buf}`"
                        ),
                    ));
                };
                let meta = ensure_spec_buffer(
                    spec_idx,
                    &mut buf_id_by_spec_idx,
                    &mut next_buf_id,
                    &mut buffer_contracts,
                    &mut buffers_by_id,
                    &mut var_table,
                )?;
                buf_id_by_name.insert(meta.name.clone(), meta.buf_id);
            }
        }

        // Register initialized module-level `.const`/`.global` tables as internal read-only buffers.
        let mut const_buffers_by_name = BTreeMap::new();
        let mut const_buf_ids = BTreeSet::new();
        for dd in data_decls {
            let Some(init_bytes) = &dd.init_bytes else {
                return Err(LowerError::contract(
                    dd.line,
                    format!(
                        "uninitialized static data symbol `{}` is forbidden",
                        dd.name
                    ),
                ));
            };
            let Some(decl_eb) = ptx_type_bytes(&dd.elem_type) else {
                return Err(LowerError::contract(
                    dd.line,
                    format!(
                        "unsupported static data element type `.{}` on `{}`",
                        dd.elem_type, dd.name
                    ),
                ));
            };
            let byte_len = dd
                .count
                .map(|c| c.saturating_mul(decl_eb))
                .unwrap_or(init_bytes.len() as u32)
                .max(init_bytes.len() as u32);
            let buf_id = next_buf_id;
            next_buf_id += 1;
            buffer_contracts.push(BufferContract {
                buf_id,
                writable: false,
                pdl_dependent: false,
                null_slot_protected: false,
                elem_bytes: 1,
                dims: vec![expr_const(i64::from(byte_len))],
            });
            let meta = BufferMeta {
                buf_id,
                name: dd.name.clone(),
                access: BufferAccess::In,
                elem_bytes: 1,
                dim_cols_const: Some(i64::from(byte_len)),
                dim_cols_var: None,
                nd_dims: vec![expr_const(i64::from(byte_len))],
                nd_strides: vec![Some(NdStride::Const(i64::from(byte_len)))],
                outer_stride_elems: None,
                is_nd_gt2: false,
                null_slot_protected: false,
                int_value_range: None,
            };
            const_buffers_by_name.insert(dd.name.clone(), meta.clone());
            const_buf_ids.insert(buf_id);
            buffers_by_id.insert(buf_id, meta);
        }

        // Collect normalized entry shared-memory regions (single canonical `.extern .shared` +
        // referenced static `.shared` arrays) and compute static footprint.
        let mut smem_by_name = BTreeMap::new();
        let mut smem_align_by_id = BTreeMap::new();
        let mut shared_regions = Vec::new();
        let mut computed_static_smem: u32 = 0;
        for (region_id, sm) in (0_u32..).zip(entry.shared.iter()) {
            let Some(elem_bytes) = ptx_type_bytes(&sm.elem_type) else {
                return Err(LowerError::memory(
                    1,
                    format!("unsupported `.shared` element type `.{}`", sm.elem_type),
                ));
            };
            let align = if sm.is_extern {
                sm.align.max(16)
            } else {
                sm.align.max(1)
            };
            if !align.is_power_of_two() {
                return Err(LowerError::memory(
                    1,
                    format!(
                        "`.shared` symbol `{}` alignment ({align}) must be a power of two",
                        sm.name
                    ),
                ));
            }
            let region_size = if sm.is_extern {
                launch.dynamic_smem_bytes
            } else {
                let sz = sm.count.unwrap_or(0).saturating_mul(elem_bytes);
                computed_static_smem =
                    (computed_static_smem.saturating_add(align - 1)) & !(align - 1);
                computed_static_smem = computed_static_smem.saturating_add(sz);
                sz
            };
            shared_regions.push(SharedRegionContract {
                region_id,
                size_bytes: region_size,
                align_bytes: align,
                is_dynamic: sm.is_extern,
            });
            smem_align_by_id.insert(region_id, align);
            smem_by_name.insert(
                sm.name.clone(),
                SmemMeta {
                    region_id,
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
            entry_params,
            shared_regions,
            tensor_maps: tensor_map_contracts,
            warpgroup_id_var: Some(warpgroup_id_var),
            warp_id_var: Some(warpid_var),
            world_size: world_size_expr.as_ref().map(LinearExpr::duplicate),
            rank_var,
            sync_channels: sync_channel_contracts,
        };

        let sites = SiteLoweringTable {
            param_to_spec,
            ..SiteLoweringTable::default()
        };

        let tma_linear_row_bytes_by_region = prescan_linear_tma_input_regions(
            entry,
            &smem_by_name,
            &tensor_maps_by_param,
            &buffers_by_id,
        );

        let ctx = Self {
            entry,
            spec,
            launch,
            extern_transports,
            var_table,
            buffers_by_param,
            local_slice_buffers_by_param,
            multicast_buffers_by_param,
            peer_tables_by_param,
            multicast_buf_ids,
            sync_params_by_param,
            mc_arrive_steps: BTreeMap::new(),
            buffers_by_id,
            buf_id_by_name,
            const_buffers_by_name,
            const_buf_ids,
            tensor_maps_by_param,
            tensor_maps_by_id,
            scalars_by_param,
            smem_by_name,
            smem_align_by_id,
            tma_linear_row_bytes_by_region,
            mbarriers_by_key: BTreeMap::new(),
            mbarrier_expected_arrivals: BTreeMap::new(),
            ring_var_meta: BTreeMap::new(),
            mbarrier_ring_stage: BTreeMap::new(),
            wg_partition_ctx: None,
            next_wg_root_if_id: 0,
            next_wg_arm_id: 0,
            next_mb_id: 0,
            tid_x_var,
            tid_y_var,
            tid_z_var,
            laneid_var,
            warpid_var,
            warpgroup_id_var,
            wg_warp_var,
            lane_group_var,
            lane_bit4_var,
            lane_bit3_var,
            lane_bit2_var,
            lane_bit1_var,
            lane_bit0_var,
            ctaid_vars,
            nctaid_vars,
            cluster_rank_var,
            world_size_expr,
            world_size_const,
            rank_expr,
            path_guards: Vec::new(),
            setp_cmp_reprs: Vec::new(),
            sites,
        };
        Ok((ctx, launch_contract))
    }
}

/// Pre-scans all instructions in `entry` to map each shared-memory `region_id` strictly to the
/// row-byte widths of linear input TMA descriptors loaded into that exact region.
fn collect_entry_insts<'a>(stmts: &'a [PtxStmt], out: &mut Vec<&'a PtxInst>) {
    for stmt in stmts {
        match stmt {
            PtxStmt::Inst(inst) => out.push(inst),
            PtxStmt::Scope(blk) => collect_entry_insts(&blk.stmts, out),
            PtxStmt::Label { .. } | PtxStmt::Pragma { .. } => {}
        }
    }
}

fn prescan_linear_tma_input_regions(
    entry: &PtxEntry,
    smem_by_name: &BTreeMap<String, SmemMeta>,
    tensor_maps_by_param: &BTreeMap<String, TensorMapMeta>,
    buffers_by_id: &BTreeMap<u32, BufferMeta>,
) -> BTreeMap<u32, BTreeSet<u32>> {
    let mut insts = Vec::new();
    collect_entry_insts(&entry.stmts, &mut insts);

    let mut reg_region: BTreeMap<String, u32> = BTreeMap::new();
    let mut reg_tmap: BTreeMap<String, &TensorMapMeta> = BTreeMap::new();
    for _ in 0..4 {
        let mut changed = false;
        for &inst in &insts {
            let op = inst.opcode.as_str();
            if ((op == "cvta" && inst.has_modifier("param"))
                || (op == "ld" && inst.has_modifier("param")))
                && let (Some(Operand::Reg(dst)), Some(src)) =
                    (inst.operands.first(), inst.operands.get(1))
            {
                let pname = match src {
                    Operand::Ident(s) | Operand::Mem { base: s, .. } => Some(s.as_str()),
                    _ => None,
                };
                if let Some(pn) = pname
                    && let Some(tm) = tensor_maps_by_param.get(pn)
                    && reg_tmap
                        .get(dst)
                        .is_none_or(|prev| prev.map_id != tm.map_id)
                {
                    reg_tmap.insert(dst.clone(), tm);
                    changed = true;
                }
            } else if op == "cvta"
                && inst.has_modifier("shared")
                && let (Some(Operand::Reg(dst)), Some(src)) =
                    (inst.operands.first(), inst.operands.get(1))
            {
                let rid_opt = match src {
                    Operand::Ident(sym) => smem_by_name.get(sym).map(|s| s.region_id),
                    Operand::Reg(sr) => reg_region.get(sr).copied(),
                    _ => None,
                };
                if let Some(rid) = rid_opt
                    && reg_region.get(dst) != Some(&rid)
                {
                    reg_region.insert(dst.clone(), rid);
                    changed = true;
                }
            } else if op == "mov"
                && let (Some(Operand::Reg(dst)), Some(src)) =
                    (inst.operands.first(), inst.operands.get(1))
            {
                match src {
                    Operand::Ident(sym) => {
                        if let Some(sm) = smem_by_name.get(sym)
                            && reg_region.get(dst) != Some(&sm.region_id)
                        {
                            reg_region.insert(dst.clone(), sm.region_id);
                            changed = true;
                        }
                        if let Some(tm) = tensor_maps_by_param.get(sym)
                            && reg_tmap
                                .get(dst)
                                .is_none_or(|prev| prev.map_id != tm.map_id)
                        {
                            reg_tmap.insert(dst.clone(), tm);
                            changed = true;
                        }
                    }
                    Operand::Reg(sr) => {
                        if let Some(&rid) = reg_region.get(sr)
                            && reg_region.get(dst) != Some(&rid)
                        {
                            reg_region.insert(dst.clone(), rid);
                            changed = true;
                        }
                        if let Some(&tm) = reg_tmap.get(sr)
                            && reg_tmap
                                .get(dst)
                                .is_none_or(|prev| prev.map_id != tm.map_id)
                        {
                            reg_tmap.insert(dst.clone(), tm);
                            changed = true;
                        }
                    }
                    _ => {}
                }
            } else if matches!(op, "add" | "sub" | "mad")
                && let Some(Operand::Reg(dst)) = inst.operands.first()
            {
                let mut found: Option<u32> = None;
                let mut conflict = false;
                for o in inst.operands.iter().skip(1) {
                    if let Operand::Reg(sr) = o
                        && let Some(&rid) = reg_region.get(sr)
                    {
                        if let Some(prev) = found {
                            if prev != rid {
                                conflict = true;
                                break;
                            }
                        } else {
                            found = Some(rid);
                        }
                    }
                }
                if !conflict
                    && let Some(rid) = found
                    && reg_region.get(dst) != Some(&rid)
                {
                    reg_region.insert(dst.clone(), rid);
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }

    let mut out: BTreeMap<u32, BTreeSet<u32>> = BTreeMap::new();
    for &inst in &insts {
        if inst.opcode != "cp"
            || !inst.has_modifier("async")
            || !inst.has_modifier("bulk")
            || !inst.has_modifier("tensor")
        {
            continue;
        }
        let Some(Operand::Mem { base: dst_base, .. }) = inst.operands.first() else {
            continue;
        };
        let Some(Operand::TensorCoord {
            base: tmap_base, ..
        }) = inst.operands.get(1)
        else {
            continue;
        };
        let rid_opt = smem_by_name
            .get(dst_base)
            .map(|s| s.region_id)
            .or_else(|| reg_region.get(dst_base).copied());
        let tm_opt = tensor_maps_by_param
            .get(tmap_base)
            .or_else(|| reg_tmap.get(tmap_base).copied());
        if let (Some(rid), Some(tm)) = (rid_opt, tm_opt)
            && tm.swizzle == SwizzleKind::Linear
            && !tm.box_dims.is_empty()
            && buffers_by_id
                .get(&tm.buf_id)
                .is_some_and(|b| b.access == BufferAccess::In)
        {
            let rb = tm.box_dims[0].saturating_mul(tm.elem_bytes);
            if rb > 0 {
                out.entry(rid).or_default().insert(rb);
            }
        }
    }
    out
}

/// Lowers a parsed PTX module's target entry into `verikernel-core`'s structured IR + `LaunchContract`.
pub fn lower_entry_to_core(
    module: &PtxModule,
    spec: &OpSpec,
    launch: &LaunchBinding,
) -> Result<LoweredKernel, LowerError> {
    lower_entry_to_core_with_externs(module, spec, launch, &BTreeMap::new())
}

/// Lowers a parsed PTX module's target entry with declared external RDC device transport contracts.
pub fn lower_entry_to_core_with_externs(
    module: &PtxModule,
    spec: &OpSpec,
    launch: &LaunchBinding,
    extern_transports: &BTreeMap<String, ExternTransportContract>,
) -> Result<LoweredKernel, LowerError> {
    let raw_entry = module.entry(&launch.entry).ok_or_else(|| {
        LowerError::contract(
            1,
            format!("PTX module does not contain `.entry {}`", launch.entry),
        )
    })?;

    let allowed_externs: BTreeSet<String> = extern_transports.keys().cloned().collect();
    let normalized = normalize_entry_with_externs(module, raw_entry, &allowed_externs)?;
    let entry = &normalized.entry;
    let cfg = build_and_validate_cfg(entry)?;
    let (mut ctx, launch_contract) = LowerCtx::new(
        module,
        entry,
        &normalized.data_decls,
        spec,
        launch,
        extern_transports,
    )?;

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
        buffer_names,
        buffer_elem_bytes,
        region_names,
        region_limits,
        sites: ctx.sites,
        entry: normalized.entry,
        cfg,
        data_decls: normalized.data_decls,
        origins: normalized.origins,
    })
}
