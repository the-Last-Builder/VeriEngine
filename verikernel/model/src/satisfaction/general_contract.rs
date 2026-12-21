//! Generalized symbolic grid geometry, parameter/TMA ABI, launch-aware
//! instruction/program validity, buffer binding/observation, and scope/register
//! syntax predicates for `satisfaction::general`.
use super::*;
use crate::encoding::*;
use crate::fragments::warpgroup as wg;
use crate::hardware::scalar as hw_scalar;
use crate::hardware::tensor::*;
use crate::launch::placement::{self, *};
use crate::launch::*;
use crate::satisfaction::grouped::barrier::transaction::phase;
use crate::warp::descriptor as wgmma_desc;
use crate::warp::matrix as warp_mat;
use crate::warp::product as warp_mma;
use crate::warp::retirement as wgmma_ret;
use crate::warp::rounds;
use crate::warp::shuffle as warp_shfl;
use verimath_model::analysis::*;
use vstd::set_lib::*;

verus! {

// ============================================================================
// 1. Symbolic Grid Geometry (`DimExpr` Evaluated Per Legal Input)
// ============================================================================
/// Well-formedness of one grid extent expression against declared dimensions.
pub open spec fn dim_expr_valid(s: &OpSpec, e: DimExpr) -> bool {
    match e {
        DimExpr::Const { .. } => true,
        DimExpr::Dim { dim_id } => dim_id < s.domain.dims@.len(),
        DimExpr::DivConst { dim_id, divisor } | DimExpr::CdivConst { dim_id, divisor } => dim_id
            < s.domain.dims@.len() && divisor > 0,
    }
}

pub open spec fn grid_extent_at(l: &CoreLaunch, inp: &InputState, axis: int) -> nat {
    let v = spec_eval_dim_expr(l.grid[axis], inp.dims);
    if v > 0 {
        v as nat
    } else {
        0
    }
}

pub open spec fn grid_ctas(l: &CoreLaunch, inp: &InputState) -> nat {
    grid_extent_at(l, inp, 0) * grid_extent_at(l, inp, 1) * grid_extent_at(l, inp, 2)
}

pub open spec fn block_threads(l: &CoreLaunch) -> nat {
    (l.block[0] as nat) * (l.block[1] as nat) * (l.block[2] as nat)
}

pub open spec fn grid_threads(l: &CoreLaunch, inp: &InputState) -> nat {
    grid_ctas(l, inp) * block_threads(l)
}

/// Symbolic 1D-3D grid and CTA geometry evaluated against one legal `InputState`.
/// An empty extent is not a launch: a dynamic `M == 0` must be skipped by the
/// host, so a contract over a `CdivConst` grid declares `M >= 1`. A partial
/// final tile is handled by guarded stores and zero-filled TMA boxes instead.
#[verifier::opaque]
pub open spec fn grid_geometry(s: &OpSpec, l: &CoreLaunch, inp: &InputState) -> bool {
    let gx = spec_eval_dim_expr(l.grid[0], inp.dims);
    let gy = spec_eval_dim_expr(l.grid[1], inp.dims);
    let gz = spec_eval_dim_expr(l.grid[2], inp.dims);
    &&& dim_expr_valid(s, l.grid[0])
    &&& dim_expr_valid(s, l.grid[1])
    &&& dim_expr_valid(s, l.grid[2])
    &&& 1 <= gx <= 2_147_483_647
    &&& 1 <= gy <= 65_535
    &&& 1 <= gz <= 65_535
    &&& 1 <= l.block[0] <= 1024
    &&& 1 <= l.block[1] <= 1024
    &&& 1 <= l.block[2] <= 64
    &&& 1 <= block_threads(l) <= spec_hw_profile(l.target_arch).caps.max_threads_per_cta
}

pub open spec fn block_register_budget(p: &KernelProgram, l: &CoreLaunch) -> bool {
    let hw = spec_hw_profile(l.target_arch);
    if has_setmaxnreg(kernel_lines(p)) {
        spec_setmaxnreg_block_budget(l, hw)
    } else {
        virtual_register_words(p) * block_threads(l) <= hw.caps.max_regs_per_cta as nat
    }
}

/// Hardware thread coordinates for linear index `t` on a 1D-3D symbolic launch.
/// Reduces identically to `geometry::thread_coords` on 1D constant launches.
pub open spec fn thread_coords(l: &CoreLaunch, inp: &InputState, t: nat) -> ThreadCoords {
    let gx = grid_extent_at(l, inp, 0);
    let gy = grid_extent_at(l, inp, 1);
    let gz = grid_extent_at(l, inp, 2);
    let bx = l.block[0] as nat;
    let by = l.block[1] as nat;
    let bz = l.block[2] as nat;
    let b = block_threads(l);
    if gx > 0 && gy > 0 && gz > 0 && bx > 0 && by > 0 && bz > 0 && t < grid_threads(l, inp) {
        let cta = t / b;
        let tid = t % b;
        ThreadCoords {
            tid_x: (tid % bx) as u32,
            tid_y: ((tid / bx) % by) as u32,
            tid_z: (tid / (bx * by)) as u32,
            lane_id: (tid % 32) as u32,
            cta_x: (cta % gx) as u32,
            cta_y: ((cta / gx) % gy) as u32,
            cta_z: (cta / (gx * gy)) as u32,
            ncta_x: gx as u32,
            ncta_y: gy as u32,
            ncta_z: gz as u32,
        }
    } else {
        ThreadCoords {
            tid_x: 0,
            tid_y: 0,
            tid_z: 0,
            lane_id: 0,
            cta_x: 0,
            cta_y: 0,
            cta_z: 0,
            ncta_x: 0,
            ncta_y: 1,
            ncta_z: 1,
        }
    }
}

pub open spec fn grid_context(
    l: &CoreLaunch,
    inp: &InputState,
    base: ThreadContext,
    t: nat,
    choices: spec_fn(nat, nat) -> int,
) -> ThreadContext {
    ThreadContext {
        target_arch: l.target_arch,
        coords: thread_coords(l, inp, t),
        scalar_choices: |ordinal: nat| choices(t, ordinal),
        params_u32: base.params_u32,
        params_u64: base.params_u64,
    }
}

pub open spec fn grid_contexts(
    l: &CoreLaunch,
    inp: &InputState,
    base: ThreadContext,
    choices: spec_fn(nat, nat) -> int,
) -> Seq<ThreadContext> {
    Seq::new(grid_threads(l, inp), |i: int| grid_context(l, inp, base, i as nat, choices))
}

// ============================================================================
// 2. Generalized Parameter Area, Scalar-Dim ABI & Tensor-Map Declarations
// ============================================================================
pub open spec fn param_align(kind: CoreParamKind) -> nat {
    match kind {
        CoreParamKind::Ptr { .. } | CoreParamKind::PeerPtrTable { .. } => 8,
        CoreParamKind::ScalarDim { .. } => 4,
        CoreParamKind::TensorMap { .. } => 64,
    }
}

pub open spec fn param_size(kind: CoreParamKind) -> nat {
    match kind {
        CoreParamKind::Ptr { .. } | CoreParamKind::PeerPtrTable { .. } => 8,
        CoreParamKind::ScalarDim { .. } => 4,
        CoreParamKind::TensorMap { .. } => 128,
    }
}

/// Aligned kernel argument area matching `encoding::spec_encode_params`.
pub open spec fn param_area_bytes(params: Seq<CoreParamDecl>) -> nat
    decreases params.len(),
{
    if params.len() == 0 {
        0
    } else {
        let last = params.last();
        placement::align_up(param_area_bytes(params.drop_last()), param_align(last.kind))
            + param_size(last.kind)
    }
}

/// Elements transferred along one TMA descriptor axis (`cdiv(box_dim, elem_stride)`).
pub open spec fn tma_axis_count(box_dim: u32, elem_stride: u32) -> nat {
    if elem_stride == 0 {
        0
    } else {
        (((box_dim as int) + (elem_stride as int) - 1) / (elem_stride as int)) as nat
    }
}

/// Row-major tile shape derived by reversing TMA descriptor order (`d = rank - 1 - k`).
pub open spec fn tma_tile_shape(box_dims: Seq<u32>, elem_strides: Seq<u32>) -> Shape {
    Seq::new(
        box_dims.len(),
        |k: int|
            {
                let d = box_dims.len() - 1 - k;
                tma_axis_count(box_dims[d], elem_strides[d]) as int
            },
    )
}

pub open spec fn tma_box_elements(box_dims: Seq<u32>, elem_strides: Seq<u32>) -> nat {
    size(tma_tile_shape(box_dims, elem_strides))
}

pub open spec fn tma_box_bytes(d: Storage, box_dims: Seq<u32>, elem_strides: Seq<u32>) -> nat {
    tma_box_elements(box_dims, elem_strides) * element::width(d)
}

/// Hardware TMA physical shared-memory swizzle alignment in bytes (zero base-offset).
pub open spec fn tma_swizzle_align(swizzle: SwizzleKind) -> nat {
    match swizzle {
        SwizzleKind::Linear | SwizzleKind::Pad16B => 16,
        SwizzleKind::Xor32B => 256,
        SwizzleKind::Xor64B => 512,
        SwizzleKind::Xor128B => 1024,
    }
}

pub open spec fn xor_bits(a: int, b: int, bits: nat) -> int
    decreases bits,
{
    if bits == 0 {
        0
    } else {
        ((a % 2 + b % 2) % 2) + 2 * xor_bits(a / 2, b / 2, (bits - 1) as nat)
    }
}

/// Hopper/Blackwell physical TMA 16-byte chunk XOR swizzle on byte addresses.
pub open spec fn tma_swizzle_addr(byte_addr: int, swizzle: SwizzleKind) -> int {
    let off = byte_addr % 16;
    let chunk = byte_addr / 16;
    let row = byte_addr / 128;
    match swizzle {
        SwizzleKind::Linear | SwizzleKind::Pad16B => byte_addr,
        SwizzleKind::Xor32B => ((chunk / 2) * 2 + xor_bits(chunk % 2, row % 2, 1)) * 16 + off,
        SwizzleKind::Xor64B => ((chunk / 4) * 4 + xor_bits(chunk % 4, row % 4, 2)) * 16 + off,
        SwizzleKind::Xor128B => ((chunk / 8) * 8 + xor_bits(chunk % 8, row % 8, 3)) * 16 + off,
    }
}

/// Two's-complement `.s32` interpretation of a 32-bit TMA coordinate register.
pub open spec fn tma_signed_coord(v: int) -> int {
    if v >= 2147483648 {
        v - 4294967296
    } else {
        v
    }
}

/// Global row-major tensor coordinate for TMA linear tile element `idx`.
pub open spec fn tma_global_pos(
    box_dims: Seq<u32>,
    elem_strides: Seq<u32>,
    coords: Seq<int>,
    idx: int,
) -> Shape {
    let rel = coord(tma_tile_shape(box_dims, elem_strides), idx);
    let rank = box_dims.len();
    Seq::new(
        rank,
        |k: int|
            {
                let d = rank - 1 - k;
                coords[d] + rel[k] * (elem_strides[d] as int)
            },
    )
}

/// Static declaration validity for one Hopper/Blackwell tiled TMA tensor map.
pub open spec fn tensor_map_valid(s: &OpSpec, l: &CoreLaunch, i: int) -> bool {
    let m = l.tensor_maps@[i];
    &&& 0 <= i < l.tensor_maps@.len()
    &&& m.map_id == i as u32
    &&& m.buf_id < s.domain.buffers@.len()
    &&& ({
        let b = &s.domain.buffers@[m.buf_id as int];
        let bytes = tma_box_bytes(b.dtype, m.box_dims@, m.elem_strides@);
        let inner_bytes = tma_axis_count(m.box_dims@[0], m.elem_strides@[0]) * element::width(
            b.dtype,
        );
        &&& element::supported(b.dtype)
        &&& 1 <= m.box_dims@.len() <= 5
        &&& m.elem_strides@.len() == m.box_dims@.len()
        &&& m.box_dims@.len() == b.shape@.len()
        &&& forall|k: int|
            0 <= k < m.box_dims@.len() ==> 1 <= #[trigger] m.box_dims@[k] <= 256 && 1
                <= m.elem_strides@[k] <= 8
        &&& 0 < bytes <= 1048575 && bytes % 16 == 0
        &&& match m.swizzle {
            SwizzleKind::Linear => true,
            SwizzleKind::Pad16B => false,
            SwizzleKind::Xor32B => inner_bytes == 32,
            SwizzleKind::Xor64B => inner_bytes == 64,
            SwizzleKind::Xor128B => inner_bytes == 128,
        }
    })
    &&& exists|j: int|
        0 <= j < l.params@.len() && (#[trigger] l.params@[j]).kind == (CoreParamKind::TensorMap {
            map_id: m.map_id,
        })
}

pub open spec fn scalar_dim_param_valid(s: &OpSpec, dim_id: u32) -> bool {
    if s.domain.dims@.len() > 0 {
        dim_id < s.domain.dims@.len()
    } else {
        dim_id < s.domain.scalars@.len() && s.domain.scalars@[dim_id as int].dtype == Storage::U32
    }
}

pub open spec fn scalar_dim_param_value(s: &OpSpec, inp: &InputState, dim_id: u32) -> int {
    if s.domain.dims@.len() > 0 {
        (inp.dims)(dim_id)
    } else {
        (inp.scalar_bits)(dim_id)
    }
}

/// Generalized parameter ABI: one `.u64` pointer per declared buffer in order,
/// followed by optional `.u32` `ScalarDim` parameters and 64B-aligned 128B
/// `TensorMap` parameters within the 32,764-byte kernel parameter limit.
#[verifier::opaque]
pub open spec fn parameters_valid(s: &OpSpec, l: &CoreLaunch) -> bool {
    parameters_valid_for_ranks(s, l, None)
}

/// Only a multi-rank launch can bind an extra table of peer buffer addresses.
pub open spec fn parameters_valid_for_ranks(
    s: &OpSpec,
    l: &CoreLaunch,
    ranks: Option<nat>,
) -> bool {
    let hw = spec_hw_profile(l.target_arch);
    &&& hw.target_arch == l.target_arch
    &&& kernel_symbol(l.entry_name@)
    &&& l.max_smem_limit <= hw.caps.max_smem_bytes
    &&& s.domain.buffers@.len() <= l.params@.len()
    &&& param_area_bytes(l.params@) <= 32764
    &&& forall|b: int|
        0 <= b < s.domain.buffers@.len() ==> {
            let param = #[trigger] l.params@[b];
            &&& element::transferable(s.domain.buffers@[b].dtype)
            &&& param.kind == (CoreParamKind::Ptr { buf_id: b as u32 })
        }
    &&& forall|i: int|
        0 <= i < l.params@.len() ==> {
            let param = #[trigger] l.params@[i];
            &&& param.param_id == i
            &&& kernel_symbol(param.name@) && param.name@ != l.entry_name@
            &&& match param.kind {
                CoreParamKind::Ptr { buf_id } => i < s.domain.buffers@.len() && buf_id == i as u32,
                CoreParamKind::ScalarDim { dim_id } => scalar_dim_param_valid(s, dim_id),
                CoreParamKind::TensorMap { map_id } => map_id < l.tensor_maps@.len()
                    && l.tensor_maps@[map_id as int].map_id == map_id,
                CoreParamKind::PeerPtrTable { buf_id, rank_count } => {
                    buf_id < s.domain.buffers@.len() && ranks == Some(rank_count as nat)
                },
            }
        }
    &&& forall|i: int, j: int|
        0 <= i < j < l.params@.len() ==> (#[trigger] l.params@[i]).name@ != (
        #[trigger] l.params@[j]).name@
    &&& forall|i: int| 0 <= i < l.tensor_maps@.len() ==> #[trigger] tensor_map_valid(s, l, i)
}

// ============================================================================
// 3. Generalized Opcode & Program Legality
// ============================================================================
/// Asynchronous TMA bulk-transfer, `mbarrier`, and warpgroup register-budget
/// opcodes modeled by the IR.
pub open spec fn async_tma_opcode(inst: KernelInst) -> bool {
    inst is LoadParamTensorMap || inst is TmaLoadG2S || inst is TmaStoreS2G
        || inst is BulkCommitGroup || (inst matches KernelInst::BulkWaitGroup { max_pending, .. }
        && max_pending <= 7) || inst is MbarrierInit || inst is FenceMbarrierInitReleaseCluster
        || inst is MbarrierArriveExpectTx || inst is MbarrierArrive || inst is MbarrierWaitParity
        || (inst matches KernelInst::SetMaxNReg { regs, .. } && 24 <= regs <= 256 && regs % 8 == 0)
}

pub open spec fn general_opcode(inst: KernelInst) -> bool {
    grid_opcode(inst) || async_tma_opcode(inst)
}

pub open spec fn spec_general_inst(inst: KernelInst) -> bool {
    general_opcode(inst) && wgmma_qualified(inst)
}

pub open spec fn has_tma_or_mbar_site(lines: Seq<FlatPtxLine>) -> bool {
    exists|i: int|
        0 <= i < lines.len() && match #[trigger] lines[i] {
            FlatPtxLine::Inst { inst } => async_tma_opcode(inst),
            _ => false,
        }
}

pub open spec fn mbar_target_declared(l: &CoreLaunch, target: MbarTarget) -> bool {
    match target {
        MbarTarget::StaticRegion { region_id } => spec_find_shared_decl(l, region_id) is Some,
        MbarTarget::AddrReg { .. } => true,
    }
}

pub open spec fn tma_rank_matches(l: &CoreLaunch, map_id: u32, rank: nat) -> bool {
    map_id < l.tensor_maps@.len() && l.tensor_maps@[map_id as int].map_id == map_id && 1 <= rank
        <= 5 && l.tensor_maps@[map_id as int].box_dims@.len() == rank
        && l.tensor_maps@[map_id as int].elem_strides@.len() == rank
}

/// Static declaration binding for every instruction in the generalized subset.
pub open spec fn inst_launch_bound(l: &CoreLaunch, inst: KernelInst) -> bool {
    match inst {
        KernelInst::LoadParamU64 { param_id, .. } => match spec_find_param_decl(l, param_id) {
            Some(d) => d.kind is Ptr || d.kind is PeerPtrTable,
            None => false,
        },
        KernelInst::LoadParamU32 { param_id, .. } => match spec_find_param_decl(l, param_id) {
            Some(d) => d.kind is ScalarDim,
            None => false,
        },
        KernelInst::LoadParamTensorMap { param_id, .. } => match spec_find_param_decl(l, param_id) {
            Some(d) => match d.kind {
                CoreParamKind::TensorMap { map_id } => map_id < l.tensor_maps@.len()
                    && l.tensor_maps@[map_id as int].map_id == map_id,
                _ => false,
            },
            None => false,
        },
        KernelInst::SmemBase { region_id, .. } => spec_find_shared_decl(l, region_id) is Some,
        KernelInst::TmaLoadG2S { map_id, coords, mbar, .. } => tma_rank_matches(
            l,
            map_id,
            coords@.len(),
        ) && mbar_target_declared(l, mbar),
        KernelInst::TmaStoreS2G { map_id, coords, .. } => tma_rank_matches(
            l,
            map_id,
            coords@.len(),
        ),
        KernelInst::MbarrierInit { target, expected_arrivals } => 0 < expected_arrivals <= 1048575
            && mbar_target_declared(l, target),
        KernelInst::MbarrierArriveExpectTx { target, tx_bytes } => tx_bytes <= 1048575
            && mbar_target_declared(l, target),
        KernelInst::MbarrierArrive { target } => mbar_target_declared(l, target),
        KernelInst::MbarrierWaitParity { target, parity, .. } => mbar_target_declared(l, target)
            && match parity {
            ParityOperand::Imm { val } => val <= 1,
            ParityOperand::Reg { .. } => true,
        },
        KernelInst::BulkWaitGroup { max_pending, .. } => max_pending <= 7,
        KernelInst::SetMaxNReg { regs, .. } => l.target_arch.spec_supports_setmaxnreg() && 24
            <= regs <= 256 && regs % 8 == 0,
        _ => true,
    }
}

#[verifier::opaque]
pub open spec fn abi_valid(s: &OpSpec, p: &KernelProgram, l: &CoreLaunch) -> bool {
    let lines = kernel_lines(p);
    &&& parameters_valid(s, l)
    &&& (l.dynamic_smem_bytes > 0 ==> needs_cta(lines))
    &&& if needs_cta(lines) || has_tma_or_mbar_site(lines) {
        placement::general_shared(l)
    } else {
        l.static_smem_bytes == 0 && l.dynamic_smem_bytes == 0 && l.shared_regions@.len() == 0
    }
}

pub open spec fn program_valid(p: &KernelProgram, l: &CoreLaunch) -> bool {
    let hw = spec_hw_profile(l.target_arch);
    let lines = kernel_lines(p);
    let words = virtual_register_words(p);
    &&& spec_program_regs_and_arch_valid(p, l, hw)
    &&& (needs_cta(lines) || has_tma_or_mbar_site(lines)) ==> block_threads(l) % 32 == 0
    &&& if has_setmaxnreg(lines) {
        spec_setmaxnreg_program_valid(p, l, hw)
    } else {
        &&& words <= hw.caps.max_regs_per_thread && words <= hw.caps.max_regs_per_cta
        &&& match l.maxnreg {
            Some(limit) => words <= limit,
            None => true,
        }
    }
    &&& loop_registers_valid(p.body@, p)
    &&& 1 + spec_label_need(p.body@) <= u32::MAX as nat
    &&& spec_labels_unique(lines) && spec_branches_well_scoped(lines)
    &&& forall|i: int|
        0 <= i < lines.len() ==> match #[trigger] lines[i] {
            FlatPtxLine::Inst { inst } => spec_general_inst(inst) && inst_launch_bound(l, inst),
            _ => true,
        }
}

// ============================================================================
// 4. Rank-General Memory Layout, Binding, Accesses & Observation
// ============================================================================
pub open spec fn cell(s: &OpSpec, inp: &InputState, b: u32, p: Shape) -> bool {
    b < s.domain.buffers@.len() && inside(buffer_shape(s, inp, b as int), p)
}

pub open spec fn cell_address(
    s: &OpSpec,
    inp: &InputState,
    ctx: ThreadContext,
    b: u32,
    p: Shape,
) -> int {
    element::address(
        buffer_dtype_at(s, b as int),
        ctx.params_u64[b] as int,
        offset(buffer_shape(s, inp, b as int), p),
    )
}

pub open spec fn buffer_end(s: &OpSpec, inp: &InputState, ctx: ThreadContext, b: u32) -> int {
    element::address(
        buffer_dtype_at(s, b as int),
        ctx.params_u64[b] as int,
        size(buffer_shape(s, inp, b as int)) as int,
    )
}

pub open spec fn buffer_uses_tma(l: &CoreLaunch, b: u32) -> bool {
    exists|i: int| 0 <= i < l.tensor_maps@.len() && (#[trigger] l.tensor_maps@[i]).buf_id == b
}

pub open spec fn buffer_interval(
    s: &OpSpec,
    l: &CoreLaunch,
    inp: &InputState,
    ctx: ThreadContext,
    b: u32,
) -> bool {
    let d = buffer_dtype_at(s, b as int);
    let sh = buffer_shape(s, inp, b as int);
    &&& ctx.params_u64.dom().contains(b)
    &&& element::transferable(d)
    &&& positive(sh)
    &&& ctx.params_u64[b] as int % element::width(d) as int == 0
    &&& (buffer_uses_tma(l, b) ==> ctx.params_u64[b] as int % 16 == 0)
    &&& buffer_end(s, inp, ctx, b) <= 18446744073709551616
}

/// Physical binding of pointers, non-truncating `.u32` `ScalarDim` parameters,
/// 64B-aligned `TensorMap` parameter addresses, and readable input tensors.
#[verifier::opaque]
pub open spec fn binding(
    s: &OpSpec,
    l: &CoreLaunch,
    inp: &InputState,
    ctx: ThreadContext,
    mem: Map<int, int>,
) -> bool {
    &&& input_valid(s, inp)
    &&& parameters_valid(s, l)
    &&& forall|id: u32| #[trigger]
        ctx.params_u32.dom().contains(id) <==> (id < l.params@.len()
            && l.params@[id as int].kind is ScalarDim)
    &&& forall|i: int|
        0 <= i < l.params@.len() ==> match (#[trigger] l.params@[i]).kind {
            CoreParamKind::ScalarDim { dim_id } => {
                let v = scalar_dim_param_value(s, inp, dim_id);
                0 <= v <= u32::MAX && ctx.params_u32.dom().contains(i as u32)
                    && ctx.params_u32[i as u32] as int == v
            },
            CoreParamKind::TensorMap { .. } => ctx.params_u64.dom().contains(i as u32)
                && ctx.params_u64[i as u32] as int % 64 == 0,
            CoreParamKind::Ptr { .. } => ctx.params_u64.dom().contains(i as u32),
            CoreParamKind::PeerPtrTable { .. } => false,
        }
    &&& forall|id: u32| #[trigger]
        ctx.params_u64.dom().contains(id) <==> (id < l.params@.len() && !(
        l.params@[id as int].kind is ScalarDim))
    &&& forall|b: u32| b < s.domain.buffers@.len() ==> #[trigger] buffer_interval(s, l, inp, ctx, b)
    &&& forall|a: u32, b: u32|
        #![trigger ctx.params_u64[a], ctx.params_u64[b]]
        a < s.domain.buffers@.len() && b < s.domain.buffers@.len() && a != b ==> buffer_end(
            s,
            inp,
            ctx,
            a,
        ) <= ctx.params_u64[b] as int || buffer_end(s, inp, ctx, b) <= ctx.params_u64[a] as int
    &&& spec_mem_well_formed(mem)
    &&& forall|b: u32, p: Shape| #[trigger]
        cell(s, inp, b, p) && readable_buffer(s, b as int) ==> {
            let d = buffer_dtype_at(s, b as int);
            let a = cell_address(s, inp, ctx, b, p);
            &&& spec_bytes_initialized(mem, a, element::width(d))
            &&& element::load(d, mem, a) == old_bits(inp, b as int, p)
        }
}

pub open spec fn event_at(
    s: &OpSpec,
    inp: &InputState,
    ctx: ThreadContext,
    e: MemoryEvent,
    b: u32,
    p: Shape,
) -> bool {
    &&& cell(s, inp, b, p)
    &&& e.addr == cell_address(s, inp, ctx, b, p)
    &&& e.width == element::width(buffer_dtype_at(s, b as int))
}

pub open spec fn permitted_at(
    s: &OpSpec,
    inp: &InputState,
    ctx: ThreadContext,
    e: MemoryEvent,
    b: u32,
    p: Shape,
) -> bool {
    event_at(s, inp, ctx, e, b, p) && if e.is_write {
        !protected_location(s, b as int, p)
    } else {
        readable_buffer(s, b as int)
    }
}

pub open spec fn accesses_allowed(
    s: &OpSpec,
    inp: &InputState,
    ctx: ThreadContext,
    events: Seq<MemoryEvent>,
) -> bool {
    let allowed = |e: MemoryEvent| exists|b: u32, p: Shape| permitted_at(s, inp, ctx, e, b, p);
    forall|i: int| 0 <= i < events.len() ==> allowed(#[trigger] events[i])
}

pub open spec fn store_coverage(
    s: &OpSpec,
    inp: &InputState,
    ctx: ThreadContext,
    events: Seq<MemoryEvent>,
) -> bool {
    &&& forall|b: u32, p: Shape| #[trigger]
        cell(s, inp, b, p) && !protected_location(s, b as int, p) ==> exists|i: int|
            0 <= i < events.len() && #[trigger] events[i].is_write && event_at(
                s,
                inp,
                ctx,
                events[i],
                b,
                p,
            )
    &&& forall|i: int, j: int|
        0 <= i < j < events.len() && #[trigger] events[i].is_write && #[trigger] events[j].is_write
            ==> events[i].addr != events[j].addr
}

pub open spec fn write_indices(
    s: &OpSpec,
    inp: &InputState,
    ctx: ThreadContext,
    events: Seq<MemoryEvent>,
    b: u32,
    p: Shape,
) -> Set<int> {
    set_int_range(0, events.len() as int).filter(
        |i: int| events[i].is_write && event_at(s, inp, ctx, events[i], b, p),
    )
}

pub open spec fn observation(
    s: &OpSpec,
    inp: &InputState,
    ctx: ThreadContext,
    after: Map<int, int>,
    traces: Seq<Seq<MemoryEvent>>,
    acc_dtype: Storage,
) -> Execution {
    Execution {
        acc_dtype,
        bits: |b: u32, p: Shape|
            if cell(s, inp, b, p) && element::transferable(buffer_dtype_at(s, b as int)) {
                element::load(buffer_dtype_at(s, b as int), after, cell_address(s, inp, ctx, b, p))
            } else {
                -1
            },
        writes: |b: u32, p: Shape| write_indices(s, inp, ctx, grid_events(traces), b, p).len(),
    }
}

/// Only floating outputs carry ideal provenance. `run_obligations` checks
/// integer outputs bit-exactly.
pub open spec fn ideal_image_matches(
    s: &OpSpec,
    inp: &InputState,
    ctx: ThreadContext,
    state: ThreadState,
    v: IdealValues,
) -> bool {
    s.numerics.mode == Mode::ExactAlgebraic ==> forall|oi: int|
        #![trigger s.math.outputs@[oi]]
        0 <= oi < s.math.outputs@.len() ==> {
            let o = s.math.outputs@[oi];
            let bid = o.target as int;
            let d = buffer_dtype_at(s, bid);
            &&& bid < s.domain.buffers@.len()
            &&& element::transferable(d)
            &&& ctx.params_u64.dom().contains(o.target)
            &&& element::supported(d) ==> forall|pos: Shape| #[trigger]
                inside(buffer_shape(s, inp, bid), pos) ==> {
                    let reference = eval_expr(s, inp, pos, Seq::empty(), &o.body);
                    &&& reference_value_defined(d, reference)
                    &&& quantity::agrees(
                        reference,
                        ideal_cell(state, v, d, cell_address(s, inp, ctx, o.target, pos)),
                    )
                }
        }
}

// ============================================================================
// 5. Declarative CTA + Dynamic-Shared + Async TMA/`mbarrier` Execution Model
// ============================================================================
/// Isolated-thread return on a general/symbolic launch (`LoadParamU32`, 1D-3D
/// `DimExpr` coordinates, and rank-general buffers).
pub open spec fn grid_return(
    s: &OpSpec,
    p: &KernelProgram,
    inp: &InputState,
    contexts: Seq<ThreadContext>,
    mem: Map<int, int>,
    ns: Seq<nat>,
    after: Map<int, int>,
) -> bool {
    let lines = kernel_lines(p);
    let init = spec_initial_state_for_program(p, mem);
    let traces = isolated_traces(lines, contexts, init, ns);
    &&& contexts.len() > 0
    &&& isolated_returns(lines, contexts, init, ns)
    &&& conflict_free(traces)
    &&& forall|t: int|
        0 <= t < contexts.len() ==> accesses_allowed(
            s,
            inp,
            #[trigger] contexts[t],
            spec_collect_trace_events(lines, contexts[t], init, ns[t]),
        )
    &&& store_coverage(s, inp, contexts[0], grid_events(traces))
    &&& grid_completion(mem, after, traces)
    &&& exists|words: Map<int, Cut>|
        {
            &&& #[trigger] crate::ideal::grid::grid_ideal_completion(
                lines,
                contexts,
                init,
                ns,
                after,
                words,
            )
            &&& ideal_image_matches(
                s,
                inp,
                contexts[0],
                ThreadState { mem: after, ..init },
                IdealValues { words, ..empty_ideal() },
            )
        }
    &&& run_obligations(s, inp, &observation(s, inp, contexts[0], after, traces, Storage::F32))
}

/// Full-warp joint completion on a 1D-block general/symbolic launch.
pub open spec fn warp_completed(
    s: &OpSpec,
    p: &KernelProgram,
    inp: &InputState,
    contexts: Seq<ThreadContext>,
    mem: Map<int, int>,
    ns: Seq<nat>,
    after: Map<int, int>,
    ends: Seq<rounds::WarpState>,
    words: Map<int, Cut>,
) -> bool {
    let lines = kernel_lines(p);
    let init = spec_initial_state_for_program(p, mem);
    let traces = grid::joint::traces(ends);
    &&& contexts.len() > 0 && contexts.len() % 32 == 0
    &&& ends.len() == ns.len() == contexts.len() / 32
    &&& forall|g: int|
        0 <= g < ends.len() ==> #[trigger] rounds::returned(
            lines,
            grid::joint::members(contexts, g),
            init,
            ns[g],
            ends[g],
        )
    &&& conflict_free(traces)
    &&& forall|t: int|
        0 <= t < traces.len() ==> accesses_allowed(s, inp, contexts[t], #[trigger] traces[t])
    &&& store_coverage(s, inp, contexts[0], grid_events(traces))
    &&& grid_completion(mem, after, traces)
    &&& grid::joint::merged_words(ends, words)
    &&& ideal_image_matches(
        s,
        inp,
        contexts[0],
        ThreadState { mem: after, ..init },
        IdealValues { words, ..empty_ideal() },
    )
    &&& run_obligations(s, inp, &observation(s, inp, contexts[0], after, traces, Storage::F32))
}

/// Resolve an `MbarTarget` against a generalized static + dynamic shared placement.
pub open spec fn resolve_mbar_target(
    l: &CoreLaunch,
    place: Placement,
    s: ThreadState,
    target: MbarTarget,
) -> Option<int> {
    match target {
        MbarTarget::StaticRegion { region_id } => match placement::general_binding(
            l,
            place,
            region_id,
        ) {
            Some(r) if r.bytes >= 8 => Some(r.base as int),
            _ => None,
        },
        MbarTarget::AddrReg { addr } => match spec_current_r(s, addr) {
            Ok(a) if a % 8 == 0 && exists|id: u32|
                match #[trigger] placement::general_binding(l, place, id) {
                    Some(r) => r.base <= a && a + 8 <= r.base + r.bytes,
                    None => false,
                } => Some(a),
            _ => None,
        },
    }
}

pub open spec fn smem_span_bound(l: &CoreLaunch, place: Placement, addr: int, bytes: nat) -> bool {
    exists|id: u32|
        match #[trigger] placement::general_binding(l, place, id) {
            Some(r) => r.base <= addr && addr + bytes <= r.base + r.bytes,
            None => false,
        }
}

/// Bounds check for a TMA descriptor-ordered coordinate box against row-major `sh`.
pub open spec fn tma_box_in_bounds(
    sh: Shape,
    coords: Seq<int>,
    box_dims: Seq<u32>,
    strides: Seq<u32>,
) -> bool {
    let rank = sh.len();
    &&& coords.len() == rank == box_dims.len() == strides.len()
    &&& forall|d: int|
        0 <= d < rank ==> {
            let cnt = tma_axis_count(box_dims[d], strides[d]) as int;
            &&& cnt >= 1
            &&& 0 <= #[trigger] coords[d]
            &&& coords[d] + (cnt - 1) * (strides[d] as int) < sh[rank - 1 - d]
        }
}

pub open spec fn tma_param_holds_map(
    l: &CoreLaunch,
    ctx: ThreadContext,
    map_id: u32,
    desc_addr: int,
) -> bool {
    exists|j: int|
        0 <= j < l.params@.len() && (#[trigger] l.params@[j]).kind == (CoreParamKind::TensorMap {
            map_id,
        }) && ctx.params_u64.dom().contains(j as u32) && ctx.params_u64[j as u32] as int
            == desc_addr
}

/// Service environment for CTA and asynchronous TMA/MMA launches: one
/// admissible static+dynamic shared-memory placement per CTA plus
/// universally quantified rounding request streams for warp and warpgroup MMA.
pub ghost struct AsyncService {
    pub placements: spec_fn(int) -> Placement,
    pub mma_choices: spec_fn(int, int, nat, int, int) -> u32,
    pub wgmma_choices: spec_fn(int, int, nat, int, int) -> u32,
}

/// Synchronization scope for structured controlling-branch participation histories.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum CollectiveScope {
    Block,
    Warp,
    Warpgroup,
}

pub open spec fn line_in_scope(line: FlatPtxLine, scope: CollectiveScope) -> bool {
    match line {
        FlatPtxLine::Inst { inst } => match scope {
            CollectiveScope::Block => inst is BarSync,
            CollectiveScope::Warp => inst is ShflSyncBflyF32 || inst is LdMatrixX4B16
                || inst is StMatrixX4B16 || inst is MmaSyncBf16M16N8K16,
            CollectiveScope::Warpgroup => wgmma_ret::issue(inst) || inst is WgmmaFence
                || inst is WgmmaCommitGroup || inst is WgmmaWaitGroup || inst is SetMaxNReg,
        },
        _ => false,
    }
}

pub open spec fn branch_controls_scope(
    lines: Seq<FlatPtxLine>,
    bpc: int,
    scope: CollectiveScope,
) -> bool {
    &&& 0 <= bpc < lines.len()
    &&& lines[bpc] is BranchIf
    &&& exists|i: int|
        bpc < i < lines.len() && i < crate::satisfaction::guards::join(lines, bpc) && line_in_scope(
            #[trigger] lines[i],
            scope,
        )
}

pub open spec fn record_branch_history(
    lines: Seq<FlatPtxLine>,
    hist: Seq<Seq<(nat, bool)>>,
    t: int,
    pc: nat,
    taken: bool,
    scope: CollectiveScope,
) -> Seq<Seq<(nat, bool)>> {
    if branch_controls_scope(lines, pc as int, scope) {
        hist.update(t, hist[t].push((pc, taken)))
    } else {
        hist
    }
}

/// Destination `%r` written by a non-packed single-thread instruction.
pub open spec fn inst_dst_r(inst: KernelInst) -> Option<u32> {
    match inst {
        KernelInst::LoadParamU32 { dst_r, .. }
        | KernelInst::ReadSpecial { dst_r, .. }
        | KernelInst::MovU32 { dst_r, .. }
        | KernelInst::SmemBase { dst_r, .. }
        | KernelInst::AddU32 { dst_r, .. }
        | KernelInst::SubU32 { dst_r, .. }
        | KernelInst::MulLoU32 { dst_r, .. }
        | KernelInst::MadLoU32 { dst_r, .. }
        | KernelInst::MinU32 { dst_r, .. }
        | KernelInst::ShlB32 { dst_r, .. }
        | KernelInst::ShrU32 { dst_r, .. }
        | KernelInst::AndB32 { dst_r, .. }
        | KernelInst::XorB32 { dst_r, .. }
        | KernelInst::SelpU32 { dst_r, .. }
        | KernelInst::LdGlobalU32 { dst_r, .. }
        | KernelInst::LdAcquireSysGlobalU32 { dst_r, .. } => Some(dst_r.id),
        _ => None,
    }
}

pub open spec fn clear_packed_reg(m: Map<(u32, int), Cut>, id: u32) -> Map<(u32, int), Cut> {
    m.remove((id, 0int)).remove((id, 1int))
}

pub open spec fn u32_op_is_r(op: U32Operand, id: u32) -> bool {
    match op {
        U32Operand::Reg { reg } => reg.id == id,
        U32Operand::Imm { .. } => false,
    }
}

pub open spec fn f32_op_is_f(op: F32Operand, id: u32) -> bool {
    match op {
        F32Operand::Reg { reg } => reg.id == id,
        F32Operand::Bits { .. } | F32Operand::Rounded { .. } => false,
    }
}

pub open spec fn mbar_is_r(target: MbarTarget, id: u32) -> bool {
    match target {
        MbarTarget::AddrReg { addr } => addr.id == id,
        MbarTarget::StaticRegion { .. } => false,
    }
}

pub open spec fn parity_is_r(parity: ParityOperand, id: u32) -> bool {
    match parity {
        ParityOperand::Reg { reg } => reg.id == id,
        ParityOperand::Imm { .. } => false,
    }
}

pub open spec fn inst_writes_r(inst: KernelInst, id: u32) -> bool {
    inst_dst_r(inst) == Some(id) || match inst {
        KernelInst::CvtRnBf16x2F32 { dst_r, .. } => dst_r.id == id,
        KernelInst::LdMatrixX4B16 { dst_r4, .. } => dst_r4[0].id == id || dst_r4[1].id == id
            || dst_r4[2].id == id || dst_r4[3].id == id,
        _ => false,
    }
}

pub open spec fn inst_touches_r(inst: KernelInst, id: u32) -> bool {
    match inst {
        KernelInst::LoadParamU32 { dst_r, .. }
        | KernelInst::ReadSpecial { dst_r, .. }
        | KernelInst::SmemBase { dst_r, .. }
        | KernelInst::CvtRnBf16x2F32 { dst_r, .. } => dst_r.id == id,
        KernelInst::MovU32 { dst_r, src_u32 } => dst_r.id == id || u32_op_is_r(src_u32, id),
        KernelInst::AddU32 { dst_r, lhs_r, rhs_u32 }
        | KernelInst::SubU32 { dst_r, lhs_r, rhs_u32 }
        | KernelInst::MulLoU32 { dst_r, lhs_r, rhs_u32 }
        | KernelInst::XorB32 { dst_r, lhs_r, rhs_u32 } => dst_r.id == id || lhs_r.id == id
            || u32_op_is_r(rhs_u32, id),
        KernelInst::MadLoU32 { dst_r, a_r, b_u32, c_r } => dst_r.id == id || a_r.id == id
            || u32_op_is_r(b_u32, id) || c_r.id == id,
        KernelInst::MinU32 { dst_r, lhs_r, rhs_r } => dst_r.id == id || lhs_r.id == id || rhs_r.id
            == id,
        KernelInst::ShlB32 { dst_r, src_r, .. }
        | KernelInst::ShrU32 { dst_r, src_r, .. }
        | KernelInst::AndB32 { dst_r, src_r, .. } => dst_r.id == id || src_r.id == id,
        KernelInst::SelpU32 { dst_r, a_u32, b_u32, .. } => dst_r.id == id || u32_op_is_r(a_u32, id)
            || u32_op_is_r(b_u32, id),
        KernelInst::CvtU64U32 { src_r, .. } => src_r.id == id,
        KernelInst::MulWideU32 { lhs_r, rhs_u32, .. }
        | KernelInst::SetpU32 { lhs_r, rhs_u32, .. } => lhs_r.id == id || u32_op_is_r(rhs_u32, id),
        KernelInst::LdMatrixX4B16 { dst_r4, addr_r, .. } => addr_r.id == id || dst_r4[0].id == id
            || dst_r4[1].id == id || dst_r4[2].id == id || dst_r4[3].id == id,
        KernelInst::StMatrixX4B16 { addr_r, vals_r4, .. } => addr_r.id == id || vals_r4[0].id == id
            || vals_r4[1].id == id || vals_r4[2].id == id || vals_r4[3].id == id,
        KernelInst::MmaSyncBf16M16N8K16 { a_r4, b_r2, .. } => a_r4[0].id == id || a_r4[1].id == id
            || a_r4[2].id == id || a_r4[3].id == id || b_r2[0].id == id || b_r2[1].id == id,
        KernelInst::TmaLoadG2S { dst_smem, coords, mbar, .. } => dst_smem.id == id || mbar_is_r(
            mbar,
            id,
        ) || (exists|k: int| 0 <= k < coords@.len() && (#[trigger] coords@[k]).id == id),
        KernelInst::TmaStoreS2G { coords, src_smem, .. } => src_smem.id == id || (exists|k: int|
            0 <= k < coords@.len() && (#[trigger] coords@[k]).id == id),
        KernelInst::MbarrierInit { target, .. }
        | KernelInst::MbarrierArriveExpectTx { target, .. }
        | KernelInst::MbarrierArrive { target } => mbar_is_r(target, id),
        KernelInst::MbarrierWaitParity { target, parity, .. } => mbar_is_r(target, id)
            || parity_is_r(parity, id),
        KernelInst::LdGlobalU32 { dst_r, .. }
        | KernelInst::LdAcquireSysGlobalU32 { dst_r, .. } => dst_r.id == id,
        KernelInst::StGlobalU32 { val_r, .. }
        | KernelInst::StReleaseSysGlobalU32 { val_r, .. } => val_r.id == id,
        _ => false,
    }
}

pub open spec fn inst_touches_f(inst: KernelInst, id: u32) -> bool {
    match inst {
        KernelInst::MovF32 { dst_f, src_f32 } => dst_f.id == id || f32_op_is_f(src_f32, id),
        KernelInst::AddRnF32 { dst_f, lhs_f, rhs_f32 }
        | KernelInst::MulRnF32 { dst_f, lhs_f, rhs_f32 } => dst_f.id == id || lhs_f.id == id
            || f32_op_is_f(rhs_f32, id),
        KernelInst::SubRnF32 { dst_f, lhs_f, rhs_f }
        | KernelInst::MaxF32 { dst_f, lhs_f, rhs_f } => dst_f.id == id || lhs_f.id == id || rhs_f.id
            == id,
        KernelInst::FmaRnF32 { dst_f, a_f, b_f, c_f } => dst_f.id == id || a_f.id == id || b_f.id
            == id || c_f.id == id,
        KernelInst::SelpF32 { dst_f, a_f32, b_f, .. } => dst_f.id == id || f32_op_is_f(a_f32, id)
            || b_f.id == id,
        KernelInst::Ex2ApproxF32 { dst_f, src_f, .. }
        | KernelInst::RcpApproxFtzF32 { dst_f, src_f }
        | KernelInst::RsqrtApproxFtzF32 { dst_f, src_f }
        | KernelInst::ShflSyncBflyF32 { dst_f, src_f, .. } => dst_f.id == id || src_f.id == id,
        KernelInst::CvtRnBf16x2F32 { hi_f, lo_f, .. } => hi_f.id == id || lo_f.id == id,
        KernelInst::LdGlobalF32 { dst_f, .. }
        | KernelInst::LdGlobalBf16ToF32 { dst_f, .. } => dst_f.id == id,
        KernelInst::StGlobalF32 { val_f, .. }
        | KernelInst::StGlobalF32AsBf16 { val_f, .. } => val_f.id == id,
        KernelInst::MmaSyncBf16M16N8K16 { d_f4, c_f4, .. } => d_f4[0].id == id || d_f4[1].id == id
            || d_f4[2].id == id || d_f4[3].id == id || c_f4[0].id == id || c_f4[1].id == id
            || c_f4[2].id == id || c_f4[3].id == id,
        _ => false,
    }
}

/// Opaque existential scan for dynamic `setmaxnreg` instructions.
#[verifier::opaque]
pub open spec fn has_setmaxnreg_site(lines: Seq<FlatPtxLine>) -> bool {
    exists|i: int|
        0 <= i < lines.len() && match #[trigger] lines[i] {
            FlatPtxLine::Inst { inst: KernelInst::SetMaxNReg { .. } } => true,
            _ => false,
        }
}

/// Whether `lines` contains any dynamic warpgroup register reallocation (`setmaxnreg`).
pub open spec fn has_setmaxnreg(lines: Seq<FlatPtxLine>) -> bool {
    has_tma_or_mbar_site(lines) && has_setmaxnreg_site(lines)
}

/// Opaque CTA register-pool ceiling when a program uses dynamic `setmaxnreg`.
#[verifier::opaque]
pub open spec fn spec_setmaxnreg_block_budget(l: &CoreLaunch, hw: HwNumericProfile) -> bool {
    l.maxnreg is Some && (l.maxnreg->Some_0 as nat) * block_threads(l)
        <= hw.caps.max_regs_per_cta as nat
}

/// Opaque register/alignment validity clauses when a program uses dynamic `setmaxnreg`.
#[verifier::opaque]
pub open spec fn spec_setmaxnreg_program_valid(
    p: &KernelProgram,
    l: &CoreLaunch,
    hw: HwNumericProfile,
) -> bool {
    &&& virtual_register_words(p) <= 512
    &&& l.maxnreg is Some
    &&& 24 <= l.maxnreg->Some_0 <= 256
    &&& l.maxnreg->Some_0 % 8 == 0
    &&& block_threads(l) % 128 == 0
    &&& block_threads(l) * (l.maxnreg->Some_0 as nat) <= hw.caps.max_regs_per_cta as nat
}

} // verus!
