//! Generalized declarative launch, ABI, symbolic-grid, dynamic-shared-memory,
//! and asynchronous TMA/`mbarrier` satisfaction predicates.
//!
//! All definitions here are pure `open spec fn`s and `ghost struct`s layered over
//! `OpSpec`, `KernelProgram`, `CoreLaunch`, `operational`, `launch::placement`,
//! `warp`, and `satisfaction::grouped::barrier::transaction::phase`. When a
//! submission has zero symbolic dimensions, zero scalar declarations, zero tensor
//! maps, and zero dynamic shared memory, `satisfaction::kernel_satisfies_spec`
//! reduces identically to `static_kernel_satisfies_spec`.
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
        CoreParamKind::Ptr { .. } => 8,
        CoreParamKind::ScalarDim { .. } => 4,
        CoreParamKind::TensorMap { .. } => 64,
    }
}

pub open spec fn param_size(kind: CoreParamKind) -> nat {
    match kind {
        CoreParamKind::Ptr { .. } => 8,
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
    let hw = spec_hw_profile(l.target_arch);
    &&& hw.target_arch == l.target_arch
    &&& kernel_symbol(l.entry_name@)
    &&& l.max_smem_limit <= hw.caps.max_smem_bytes
    &&& s.domain.buffers@.len() <= l.params@.len()
    &&& param_area_bytes(l.params@) <= 32764
    &&& forall|b: int|
        0 <= b < s.domain.buffers@.len() ==> {
            let param = #[trigger] l.params@[b];
            &&& element::supported(s.domain.buffers@[b].dtype)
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
            Some(d) => d.kind is Ptr,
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
    &&& element::supported(d)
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
            if cell(s, inp, b, p) && element::supported(buffer_dtype_at(s, b as int)) {
                element::load(buffer_dtype_at(s, b as int), after, cell_address(s, inp, ctx, b, p))
            } else {
                -1
            },
        writes: |b: u32, p: Shape| write_indices(s, inp, ctx, grid_events(traces), b, p).len(),
    }
}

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
            &&& element::supported(d)
            &&& ctx.params_u64.dom().contains(o.target)
            &&& forall|pos: Shape| #[trigger]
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

pub open spec fn async_service_configured(
    l: &CoreLaunch,
    inp: &InputState,
    svc: AsyncService,
) -> bool {
    forall|c: int|
        0 <= c < grid_ctas(l, inp) ==> placement::general_admissible(
            l,
            #[trigger] (svc.placements)(c),
        )
}

/// Deterministic hardware rounding resolution from a universally quantified
/// request word. Honors every permitted hardware word; ignores unoffered ones.
pub open spec fn resolve_bf16_dot(dot: Bf16Dot, arch: TargetArch, requested: u32) -> Option<u32> {
    if exists|w: u32| #[trigger] dot.permits(arch, w) {
        if dot.permits(arch, requested) {
            Some(requested)
        } else {
            Some(choose|w: u32| #[trigger] dot.permits(arch, w))
        }
    } else {
        None
    }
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
        | KernelInst::SelpU32 { dst_r, .. } => Some(dst_r.id),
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

pub open spec fn regf32_seq_set(regs: Seq<RegF32>) -> Set<u32>
    decreases regs.len(),
{
    if regs.len() == 0 {
        Set::empty()
    } else {
        regf32_seq_set(regs.drop_last()).insert(regs.last().id)
    }
}

pub open spec fn int_seq_set(xs: Seq<int>) -> Set<int>
    decreases xs.len(),
{
    if xs.len() == 0 {
        Set::empty()
    } else {
        int_seq_set(xs.drop_last()).insert(xs.last())
    }
}

pub open spec fn all_u32_set() -> Set<u32> {
    Set::range(0u32, u32::MAX).insert(u32::MAX)
}

pub open spec fn mark_unfenced_f(unfenced: Seq<Set<u32>>, t: int, inst: KernelInst) -> Seq<
    Set<u32>,
> {
    let wg = t / 128;
    if 0 <= wg < unfenced.len() {
        unfenced.update(
            wg,
            unfenced[wg].union(all_u32_set().filter(|id: u32| inst_touches_f(inst, id))),
        )
    } else {
        unfenced
    }
}

pub open spec fn mark_unfenced_r(unfenced: Seq<Set<u32>>, t: int, inst: KernelInst) -> Seq<
    Set<u32>,
> {
    let wg = t / 128;
    if 0 <= wg < unfenced.len() {
        unfenced.update(
            wg,
            unfenced[wg].union(all_u32_set().filter(|id: u32| inst_touches_r(inst, id))),
        )
    } else {
        unfenced
    }
}

/// An in-flight TMA global-to-shared transfer awaiting byte-credit completion.
pub ghost struct PendingTmaLoad {
    pub issuer: nat,
    pub issue_pc: nat,
    pub map_id: u32,
    pub smem_addr: int,
    pub total_bytes: nat,
    pub remaining_bytes: nat,
    pub mbar_addr: int,
    pub generation: nat,
    pub coords: Seq<int>,
}

/// An in-flight TMA shared-to-global transfer separated into Phase 1
/// (shared-memory read snapshot, waited on by `BulkWaitGroup { read_only: true }`)
/// and Phase 2 (global-memory retirement, waited on by `BulkWaitGroup { read_only: false }`).
pub ghost struct PendingTmaStore {
    pub issuer: nat,
    pub issue_pc: nat,
    pub map_id: u32,
    pub smem_addr: int,
    pub total_bytes: nat,
    pub coords: Seq<int>,
    pub group_id: Option<nat>,
    pub smem_read_done: bool,
    pub snapshot_bytes: Seq<Seq<int>>,
    pub snapshot_ideals: Seq<Cut>,
}

/// An in-flight asynchronous warpgroup MMA whose accumulator results commit
/// only when retired by `WgmmaWaitGroup`.
pub ghost struct PendingWgmma {
    pub warpgroup: nat,
    pub n_dim: u32,
    pub group_id: Option<nat>,
    pub smem_rows: Set<int>,
    pub d_reg_ids: Set<u32>,
    pub a_reg_ids: Set<u32>,
    pub result_words: Seq<Map<u32, int>>,
    pub result_ideals: Seq<Map<u32, Cut>>,
}

pub open spec fn spans_overlap(a: int, alen: nat, b: int, blen: nat) -> bool {
    a < b + blen && b < a + alen
}

pub open spec fn smem_free_of_pending_loads(
    loads: Seq<PendingTmaLoad>,
    addr: int,
    bytes: nat,
) -> bool {
    forall|i: int|
        0 <= i < loads.len() ==> !spans_overlap(
            #[trigger] loads[i].smem_addr,
            loads[i].total_bytes,
            addr,
            bytes,
        )
}

pub open spec fn smem_free_of_unread_stores(
    stores: Seq<PendingTmaStore>,
    addr: int,
    bytes: nat,
) -> bool {
    forall|i: int|
        0 <= i < stores.len() && !(#[trigger] stores[i]).smem_read_done ==> !spans_overlap(
            stores[i].smem_addr,
            stores[i].total_bytes,
            addr,
            bytes,
        )
}

pub open spec fn smem_free_of_pending_wgmma(
    pending: Seq<PendingWgmma>,
    addr: int,
    bytes: nat,
) -> bool {
    forall|i: int, r: int|
        #![trigger pending[i].smem_rows.contains(r)]
        0 <= i < pending.len() && pending[i].smem_rows.contains(r) ==> !spans_overlap(
            r,
            16,
            addr,
            bytes,
        )
}

pub open spec fn wgmma_reg_hazard_free(
    pending: Seq<PendingWgmma>,
    t: int,
    inst: KernelInst,
) -> bool {
    let wg = (t / 128) as nat;
    forall|i: int|
        0 <= i < pending.len() && (#[trigger] pending[i]).warpgroup == wg ==> {
            &&& (forall|id: u32| #[trigger]
                pending[i].d_reg_ids.contains(id) ==> !inst_touches_f(inst, id))
            &&& (forall|id: u32| #[trigger]
                pending[i].a_reg_ids.contains(id) ==> !inst_writes_r(inst, id))
        }
}

pub open spec fn bulk_group_read_done(stores: Seq<PendingTmaStore>, issuer: nat, gid: nat) -> bool {
    forall|i: int|
        0 <= i < stores.len() && (#[trigger] stores[i]).issuer == issuer && stores[i].group_id
            == Some(gid) ==> stores[i].smem_read_done
}

pub open spec fn bulk_group_retired(stores: Seq<PendingTmaStore>, issuer: nat, gid: nat) -> bool {
    forall|i: int|
        0 <= i < stores.len() && (#[trigger] stores[i]).issuer == issuer ==> stores[i].group_id
            != Some(gid)
}

pub open spec fn bulk_wait_ready(
    stores: Seq<PendingTmaStore>,
    issuer: nat,
    next_group: nat,
    max_pending: u32,
    read_only: bool,
) -> bool {
    if read_only {
        forall|gid: nat|
            gid + (max_pending as nat) < next_group ==> #[trigger] bulk_group_read_done(
                stores,
                issuer,
                gid,
            )
    } else {
        forall|gid: nat|
            gid + (max_pending as nat) < next_group ==> #[trigger] bulk_group_retired(
                stores,
                issuer,
                gid,
            )
    }
}

/// Apply one global write event to a thread-local global memory image.
pub open spec fn apply_event_to_mem(mem: Map<int, int>, e: MemoryEvent) -> Map<int, int> {
    if e.is_write {
        Map::new(
            mem.dom().union(set_int_range(e.addr, e.addr + (e.width as int))),
            |a: int|
                if e.addr <= a < e.addr + (e.width as int) {
                    e.bytes[a - e.addr]
                } else {
                    mem[a]
                },
        )
    } else {
        mem
    }
}

pub open spec fn apply_events_to_mem(mem: Map<int, int>, events: Seq<MemoryEvent>) -> Map<int, int>
    decreases events.len(),
{
    if events.len() == 0 {
        mem
    } else {
        apply_event_to_mem(apply_events_to_mem(mem, events.drop_last()), events.last())
    }
}

pub open spec fn vclock_max_two(a: Seq<nat>, b: Seq<nat>) -> Seq<nat> {
    Seq::new(
        a.len(),
        |u: int|
            if a[u] >= b[u] {
                a[u]
            } else {
                b[u]
            },
    )
}

pub open spec fn vclock_join_range(vclock: Seq<Seq<nat>>, lo: int, hi: int, n: nat) -> Seq<nat>
    decreases hi - lo,
{
    if lo >= hi || lo < 0 || hi > vclock.len() {
        Seq::new(n, |_: int| 0nat)
    } else if lo + 1 == hi {
        vclock[lo]
    } else {
        vclock_max_two(vclock_join_range(vclock, lo, hi - 1, n), vclock[hi - 1])
    }
}

pub open spec fn vclock_tick(vc: Seq<nat>, t: int) -> Seq<nat> {
    vc.update(t, vc[t] + 1)
}

pub open spec fn map_max_nat(a: Map<int, nat>, b: Map<int, nat>) -> Map<int, nat> {
    Map::new(
        a.dom().union(b.dom()),
        |k: int|
            if a.dom().contains(k) && b.dom().contains(k) {
                if a[k] >= b[k] {
                    a[k]
                } else {
                    b[k]
                }
            } else if a.dom().contains(k) {
                a[k]
            } else {
                b[k]
            },
    )
}

pub open spec fn tma_acq_join_range(acq: Seq<Map<int, nat>>, lo: int, hi: int) -> Map<int, nat>
    decreases hi - lo,
{
    if lo >= hi || lo < 0 || hi > acq.len() {
        Map::empty()
    } else if lo + 1 == hi {
        acq[lo]
    } else {
        map_max_nat(tma_acq_join_range(acq, lo, hi - 1), acq[hi - 1])
    }
}

pub open spec fn tma_has_acquired(acq: Map<int, nat>, mb: int, epoch: nat) -> bool {
    acq.dom().contains(mb) && acq[mb] > epoch
}

pub open spec fn byte_in_rows16(rows: Set<int>, a: int) -> bool {
    exists|r: int| #[trigger] rows.contains(r) && r <= a < r + 16
}

pub open spec fn record_smem_reads_rows(
    reads: Map<int, Map<nat, nat>>,
    rows: Set<int>,
    reader: nat,
    clk: nat,
) -> Map<int, Map<nat, nat>> {
    Map::new(
        reads.dom().union(set_int_range(0, 4294967296).filter(|a: int| byte_in_rows16(rows, a))),
        |a: int|
            if byte_in_rows16(rows, a) {
                let prev = if reads.dom().contains(a) {
                    reads[a]
                } else {
                    Map::empty()
                };
                prev.insert(reader, clk)
            } else {
                reads[a]
            },
    )
}

/// Project aligned little-endian 16-bit halves from byte-addressed shared memory.
pub open spec fn smem_halves(smem: Map<int, int>) -> Map<int, u16> {
    Map::new(
        smem.dom().filter(
            |a: int| 0 <= a && a % 2 == 0 && a + 2 <= 4294967296 && smem.dom().contains(a + 1),
        ),
        |a: int| (smem[a] + 256 * smem[a + 1]) as u16,
    )
}

pub open spec fn cell_ideal_value(
    s: &OpSpec,
    inp: &InputState,
    ctx: ThreadContext,
    mem: Map<int, int>,
    global_ideal: Map<int, Cut>,
    b: u32,
    pos: Shape,
) -> Cut {
    let d = buffer_dtype_at(s, b as int);
    let a = cell_address(s, inp, ctx, b, pos);
    if global_ideal.dom().contains(a) {
        global_ideal[a]
    } else {
        Cut::point(d.decode(element::load(d, mem, a)))
    }
}

/// Strict typed lookup of a shared-memory ideal value, forbidding width punning
/// and interior-byte fabrication.
pub open spec fn smem_ideal_typed(
    d: Storage,
    smem_ideal: Map<int, (Storage, Cut)>,
    a: int,
) -> Option<Cut> {
    match smem_ideal.get(a) {
        Some((sd, cut)) if sd == d => Some(cut),
        _ => None,
    }
}

/// Relocated start address inside a generalized static/dynamic shared placement,
/// matching the low 14 units (`byte % 262144`) of a Hopper WGMMA matrix descriptor.
pub open spec fn general_wgmma_matches_start(
    l: &CoreLaunch,
    place: Placement,
    start: u32,
    s: placement::descriptor::Start,
) -> bool {
    &&& placement::general_binding(l, place, s.id) == Some(s.range)
    &&& s.byte % 16 == 0
    &&& s.range.base <= s.byte && s.byte + 16 <= s.range.base + s.range.bytes
    &&& s.byte % 262144 == start
}

/// Decode a 64-bit Hopper K-major WGMMA shared-memory matrix descriptor with
/// swizzle mode bits `62:63` (`0 = Linear`, `1 = Xor128B`, `2 = Xor64B`, `3 = Xor32B`)
/// and exact zero reserved and base-offset bits (`14:15`, `30:31`, `46:61`).
pub open spec fn general_wgmma_decode(word: int) -> Option<(wgmma_desc::Descriptor, SwizzleKind)> {
    if 0 <= word < 18446744073709551616 {
        let mode = word / 4611686018427387904;
        let low = word % 4611686018427387904;
        match wgmma_desc::decode(low) {
            Some(d) => if mode == 0 {
                Some((d, SwizzleKind::Linear))
            } else if mode == 1 {
                Some((d, SwizzleKind::Xor128B))
            } else if mode == 2 {
                Some((d, SwizzleKind::Xor64B))
            } else if mode == 3 {
                Some((d, SwizzleKind::Xor32B))
            } else {
                None
            },
            None => None,
        }
    } else {
        None
    }
}

/// Resolve one K-major WGMMA descriptor row (`Linear`, `Xor32B`, `Xor64B`, or
/// `Xor128B`) against a generalized static + dynamic shared placement with
/// modulo-`2^18` start relocation matching `placement::descriptor::resolve`.
pub open spec fn general_wgmma_row(
    l: &CoreLaunch,
    place: Placement,
    word: int,
    rows: int,
    line: int,
    k: int,
) -> Option<int> {
    match general_wgmma_decode(word) {
        Some((d, swizzle)) => {
            if wgmma_desc::coordinate(rows, line, k) && (exists|s: placement::descriptor::Start|
                general_wgmma_matches_start(l, place, d.start, s)) {
                let s = choose|s: placement::descriptor::Start|
                    general_wgmma_matches_start(l, place, d.start, s);
                match swizzle {
                    SwizzleKind::Linear => {
                        let a = s.byte + 16 * (line % 8) + (line / 8) * (d.stride as int) + (k / 8)
                            * (d.leading as int);
                        if s.byte <= a && a + 16 <= s.range.base + s.range.bytes {
                            Some(a)
                        } else {
                            None
                        }
                    },
                    SwizzleKind::Xor32B | SwizzleKind::Xor64B | SwizzleKind::Xor128B => {
                        let sw_period: int = match swizzle {
                            SwizzleKind::Xor32B => 32,
                            SwizzleKind::Xor64B => 64,
                            _ => 128,
                        };
                        let k_sub = s.byte % sw_period;
                        let tile_base = s.byte - k_sub;
                        let lin_row = tile_base + line * sw_period + k_sub + 16 * (k / 8);
                        let a = tma_swizzle_addr(lin_row, swizzle);
                        if d.leading == 16 && d.stride as int == 8 * sw_period && s.range.base % 128
                            == 0 && s.range.base <= tile_base && k_sub + 16 * (k / 8) + 16
                            <= sw_period && s.range.base <= a && a + 16 <= s.range.base
                            + s.range.bytes {
                            Some(a)
                        } else {
                            None
                        }
                    },
                    SwizzleKind::Pad16B => None,
                }
            } else {
                None
            }
        },
        None => None,
    }
}

pub open spec fn general_wgmma_half_addr(
    l: &CoreLaunch,
    place: Placement,
    w: int,
    rows: int,
    line: int,
    k: int,
) -> int {
    general_wgmma_row(l, place, w, rows, line, k)->Some_0 + 2 * (k % 8)
}

/// Architectural state of one CTA executing a general launch. Every memory
/// event, barrier phase, shared byte, collective result, synchronization edge,
/// and terminal `Ret` traces back to concrete fetched instructions in `kernel_lines(p)`.
pub ghost struct CtaState {
    pub threads: Seq<ThreadState>,
    pub ideal_regs: Seq<Map<u32, Cut>>,
    pub packed_regs: Seq<Map<(u32, int), Cut>>,
    pub events: Seq<Seq<MemoryEvent>>,
    pub smem: Map<int, int>,
    pub smem_ideal: Map<int, (Storage, Cut)>,
    pub smem_last_write: Map<int, (nat, nat)>,
    pub smem_last_reads: Map<int, Map<nat, nat>>,
    pub smem_tma_sync: Map<int, (int, nat)>,
    pub smem_unpublished_generic: Map<int, nat>,
    pub barriers: Map<int, phase::Phase>,
    pub barrier_init_owner: Map<int, nat>,
    pub barrier_released: Map<int, bool>,
    pub barrier_release_clock: Map<int, nat>,
    pub barrier_phase_vclock: Map<(int, nat), Seq<nat>>,
    pub barrier_phase_tma: Map<(int, nat), Map<int, nat>>,
    pub consumer_cursor: Seq<Map<int, nat>>,
    pub vclock: Seq<Seq<nat>>,
    pub tma_acquired: Seq<Map<int, nat>>,
    pub pending_loads: Seq<PendingTmaLoad>,
    pub pending_stores: Seq<PendingTmaStore>,
    pub next_bulk_group: Map<nat, nat>,
    pub pending_wgmmas: Seq<PendingWgmma>,
    pub next_wgmma_group: Seq<nat>,
    pub wgmma_seen_fence: Seq<bool>,
    pub wgmma_unfenced_f: Seq<Set<u32>>,
    pub wgmma_unfenced_r: Seq<Set<u32>>,
    pub mma_ordinal: Seq<nat>,
    pub wgmma_ordinal: Seq<nat>,
    pub bar_epoch: Seq<nat>,
    pub block_branch_history: Seq<Seq<(nat, bool)>>,
    pub warp_branch_history: Seq<Seq<(nat, bool)>>,
    pub wg_branch_history: Seq<Seq<(nat, bool)>>,
    pub global_ideal: Map<int, Cut>,
    pub wg_reg_cap: Map<nat, nat>,
}

pub open spec fn cta_state_shapes(st: CtaState, n: nat) -> bool {
    &&& st.threads.len() == n
    &&& st.ideal_regs.len() == n
    &&& st.packed_regs.len() == n
    &&& st.events.len() == n
    &&& st.consumer_cursor.len() == n
    &&& st.vclock.len() == n
    &&& (forall|t: int| 0 <= t < n ==> (#[trigger] st.vclock[t]).len() == n)
    &&& st.tma_acquired.len() == n
    &&& st.next_wgmma_group.len() == n / 128
    &&& st.wgmma_seen_fence.len() == n / 128
    &&& st.wgmma_unfenced_f.len() == n / 128
    &&& st.wgmma_unfenced_r.len() == n / 128
    &&& st.mma_ordinal.len() == n / 32
    &&& st.wgmma_ordinal.len() == n / 128
    &&& st.bar_epoch.len() == n
    &&& st.block_branch_history.len() == n
    &&& st.warp_branch_history.len() == n
    &&& st.wg_branch_history.len() == n
}

pub open spec fn cta_initial(p: &KernelProgram, mem: Map<int, int>, n_threads: nat) -> CtaState {
    let init = spec_initial_state_for_program(p, mem);
    CtaState {
        threads: Seq::new(n_threads, |_: int| init),
        ideal_regs: Seq::new(n_threads, |_: int| Map::empty()),
        packed_regs: Seq::new(n_threads, |_: int| Map::empty()),
        events: Seq::new(n_threads, |_: int| Seq::empty()),
        smem: Map::empty(),
        smem_ideal: Map::empty(),
        smem_last_write: Map::empty(),
        smem_last_reads: Map::empty(),
        smem_tma_sync: Map::empty(),
        smem_unpublished_generic: Map::empty(),
        barriers: Map::empty(),
        barrier_init_owner: Map::empty(),
        barrier_released: Map::empty(),
        barrier_release_clock: Map::empty(),
        barrier_phase_vclock: Map::empty(),
        barrier_phase_tma: Map::empty(),
        consumer_cursor: Seq::new(n_threads, |_: int| Map::empty()),
        vclock: Seq::new(
            n_threads,
            |t: int|
                Seq::new(
                    n_threads,
                    |u: int|
                        if u == t {
                            1nat
                        } else {
                            0nat
                        },
                ),
        ),
        tma_acquired: Seq::new(n_threads, |_: int| Map::empty()),
        pending_loads: Seq::empty(),
        pending_stores: Seq::empty(),
        next_bulk_group: Map::empty(),
        pending_wgmmas: Seq::empty(),
        next_wgmma_group: Seq::new(n_threads / 128, |_: int| 0nat),
        wgmma_seen_fence: Seq::new(n_threads / 128, |_: int| false),
        wgmma_unfenced_f: Seq::new(n_threads / 128, |_: int| Set::empty()),
        wgmma_unfenced_r: Seq::new(n_threads / 128, |_: int| Set::empty()),
        mma_ordinal: Seq::new(n_threads / 32, |_: int| 0nat),
        wgmma_ordinal: Seq::new(n_threads / 128, |_: int| 0nat),
        bar_epoch: Seq::new(n_threads, |_: int| 0nat),
        block_branch_history: Seq::new(n_threads, |_: int| Seq::empty()),
        warp_branch_history: Seq::new(n_threads, |_: int| Seq::empty()),
        wg_branch_history: Seq::new(n_threads, |_: int| Seq::empty()),
        global_ideal: Map::empty(),
        wg_reg_cap: Map::empty(),
    }
}

pub open spec fn barrier_visible_to(st: CtaState, t: int, addr: int) -> bool {
    &&& st.barriers.dom().contains(addr)
    &&& st.barrier_init_owner.dom().contains(addr)
    &&& st.barrier_released.dom().contains(addr) && st.barrier_released[addr]
    &&& st.barrier_release_clock.dom().contains(addr)
    &&& {
        let owner = st.barrier_init_owner[addr] as int;
        0 <= owner < st.vclock[t].len() && st.vclock[t][owner] >= st.barrier_release_clock[addr]
    }
}

pub open spec fn smem_byte_readable(
    vc: Seq<nat>,
    acq: Map<int, nat>,
    st: CtaState,
    a: int,
    async_proxy: bool,
) -> bool {
    &&& st.smem.dom().contains(a)
    &&& (async_proxy ==> !st.smem_unpublished_generic.dom().contains(a))
    &&& (st.smem_last_write.dom().contains(a) ==> {
        let (w, clk) = st.smem_last_write[a];
        (w as int) < vc.len() && vc[w as int] >= clk
    })
    &&& (st.smem_tma_sync.dom().contains(a) ==> {
        let (mb, epoch) = st.smem_tma_sync[a];
        tma_has_acquired(acq, mb, epoch)
    })
}

pub open spec fn smem_byte_writable(
    vc: Seq<nat>,
    acq: Map<int, nat>,
    st: CtaState,
    a: int,
    async_proxy: bool,
) -> bool {
    &&& (async_proxy ==> !st.smem_unpublished_generic.dom().contains(a))
    &&& (forall|mb: int| #[trigger] st.barriers.dom().contains(mb) ==> !(mb <= a < mb + 8))
    &&& (st.smem_last_write.dom().contains(a) ==> {
        let (w, clk) = st.smem_last_write[a];
        (w as int) < vc.len() && vc[w as int] >= clk
    })
    &&& (st.smem_tma_sync.dom().contains(a) ==> {
        let (mb, epoch) = st.smem_tma_sync[a];
        tma_has_acquired(acq, mb, epoch)
    })
    &&& (st.smem_last_reads.dom().contains(a) ==> forall|r: nat| #[trigger]
        st.smem_last_reads[a].dom().contains(r) ==> (r as int) < vc.len() && vc[r as int]
            >= st.smem_last_reads[a][r])
}

pub open spec fn general_wgmma_tile_readable(
    l: &CoreLaunch,
    place: Placement,
    threads: Seq<ThreadState>,
    vc_wg: Seq<nat>,
    acq_wg: Map<int, nat>,
    st: CtaState,
    halves: Map<int, u16>,
    reg: Reg64,
    rows: int,
) -> bool {
    &&& threads.len() == 128
    &&& spec_current_rd(threads[0], reg) is Ok
    &&& ({
        let w = spec_current_rd(threads[0], reg)->Ok_0;
        &&& forall|t: int| 0 <= t < 128 ==> #[trigger] spec_current_rd(threads[t], reg) == Ok(w)
        &&& forall|line: int, k: int|
            wgmma_desc::coordinate(rows, line, k) ==> match #[trigger] general_wgmma_row(
                l,
                place,
                w,
                rows,
                line,
                k,
            ) {
                Some(a0) => {
                    let half = a0 + 2 * (k % 8);
                    &&& smem_free_of_pending_loads(st.pending_loads, a0, 16)
                    &&& halves.dom().contains(half)
                    &&& smem_ideal_typed(Storage::Bf16, st.smem_ideal, half) is Some
                    &&& forall|a: int|
                        a0 <= a < a0 + 16 ==> #[trigger] smem_byte_readable(
                            vc_wg,
                            acq_wg,
                            st,
                            a,
                            true,
                        )
                },
                None => false,
            }
    })
}

pub open spec fn wgmma_latest_pending(pending: Seq<PendingWgmma>, g: int, d_id: u32) -> Option<
    PendingWgmma,
>
    decreases pending.len(),
{
    if pending.len() == 0 {
        None
    } else {
        let last = pending.last();
        if last.warpgroup == g as nat && last.d_reg_ids.contains(d_id) {
            Some(last)
        } else {
            wgmma_latest_pending(pending.drop_last(), g, d_id)
        }
    }
}

pub open spec fn wgmma_is_retired(p: PendingWgmma, g: int, cutoff: nat) -> bool {
    p.warpgroup == g as nat && match p.group_id {
        Some(gid) => gid < cutoff,
        None => false,
    }
}

pub open spec fn apply_one_wgmma_thread(
    th: ThreadState,
    res_words: Map<u32, int>,
    d_ids: Set<u32>,
) -> ThreadState {
    ThreadState {
        f: Seq::new(
            th.f.len(),
            |id: int|
                if d_ids.contains(id as u32) && res_words.dom().contains(id as u32) {
                    Some(res_words[id as u32])
                } else {
                    th.f[id]
                },
        ),
        ..th
    }
}

pub open spec fn apply_one_wgmma_ideals(
    regs: Map<u32, Cut>,
    res_ideals: Map<u32, Cut>,
    d_ids: Set<u32>,
) -> Map<u32, Cut> {
    Map::new(
        regs.dom().union(d_ids.intersect(res_ideals.dom())),
        |id: u32|
            if d_ids.contains(id) && res_ideals.dom().contains(id) {
                res_ideals[id]
            } else {
                regs[id]
            },
    )
}

pub open spec fn wgmma_retire_threads(
    pending: Seq<PendingWgmma>,
    g: int,
    cutoff: nat,
    threads: Seq<ThreadState>,
) -> Seq<ThreadState>
    decreases pending.len(),
{
    if pending.len() == 0 {
        threads
    } else {
        let cur = wgmma_retire_threads(pending.drop_last(), g, cutoff, threads);
        let p = pending.last();
        if wgmma_is_retired(p, g, cutoff) {
            Seq::new(
                cur.len(),
                |idx: int|
                    if 128 * g <= idx < 128 * g + 128 {
                        apply_one_wgmma_thread(cur[idx], p.result_words[idx - 128 * g], p.d_reg_ids)
                    } else {
                        cur[idx]
                    },
            )
        } else {
            cur
        }
    }
}

pub open spec fn wgmma_retire_ideals(
    pending: Seq<PendingWgmma>,
    g: int,
    cutoff: nat,
    ideals: Seq<Map<u32, Cut>>,
) -> Seq<Map<u32, Cut>>
    decreases pending.len(),
{
    if pending.len() == 0 {
        ideals
    } else {
        let cur = wgmma_retire_ideals(pending.drop_last(), g, cutoff, ideals);
        let p = pending.last();
        if wgmma_is_retired(p, g, cutoff) {
            Seq::new(
                cur.len(),
                |idx: int|
                    if 128 * g <= idx < 128 * g + 128 {
                        apply_one_wgmma_ideals(
                            cur[idx],
                            p.result_ideals[idx - 128 * g],
                            p.d_reg_ids,
                        )
                    } else {
                        cur[idx]
                    },
            )
        } else {
            cur
        }
    }
}

pub open spec fn retired_wgmma_rows(pending: Seq<PendingWgmma>, g: int, cutoff: nat) -> Set<int>
    decreases pending.len(),
{
    if pending.len() == 0 {
        Set::empty()
    } else {
        let prev = retired_wgmma_rows(pending.drop_last(), g, cutoff);
        if wgmma_is_retired(pending.last(), g, cutoff) {
            prev.union(pending.last().smem_rows)
        } else {
            prev
        }
    }
}

pub open spec fn next_barrier_released(pre: CtaState, t: int) -> Map<int, bool> {
    Map::new(
        pre.barriers.dom(),
        |addr: int|
            if pre.barrier_init_owner.dom().contains(addr) && pre.barrier_init_owner[addr]
                == t as nat {
                true
            } else if pre.barrier_released.dom().contains(addr) {
                pre.barrier_released[addr]
            } else {
                false
            },
    )
}

pub open spec fn next_barrier_release_clock(pre: CtaState, t: int, clk: nat) -> Map<int, nat> {
    Map::new(
        pre.barriers.dom(),
        |addr: int|
            if pre.barrier_init_owner.dom().contains(addr) && pre.barrier_init_owner[addr]
                == t as nat && !(pre.barrier_released.dom().contains(addr)
                && pre.barrier_released[addr]) {
                clk
            } else if pre.barrier_release_clock.dom().contains(addr) {
                pre.barrier_release_clock[addr]
            } else {
                0nat
            },
    )
}

pub open spec fn cta_terminal(lines: Seq<FlatPtxLine>, st: CtaState) -> bool {
    &&& st.pending_loads.len() == 0
    &&& st.pending_stores.len() == 0
    &&& st.pending_wgmmas.len() == 0
    &&& forall|addr: int| #[trigger]
        st.barriers.dom().contains(addr) ==> {
            let b = st.barriers[addr];
            b.debt == 0 && b.pending == b.expected
        }
    &&& forall|t: int|
        0 <= t < st.threads.len() ==> {
            let th = #[trigger] st.threads[t];
            th.pc < lines.len() && lines[th.pc as int] is Ret
        }
}

pub open spec fn mbar_wait_post(
    pre: CtaState,
    t: int,
    th: ThreadState,
    pred: Pred,
    addr: int,
    b: phase::Phase,
    cursor: nat,
    init_empty_poll: bool,
    inst: KernelInst,
    ready: bool,
) -> CtaState {
    let next_th = spec_with_pc(spec_set_p(th, pred.id, ready), th.pc + 1);
    let next_unf_r = mark_unfenced_r(pre.wgmma_unfenced_r, t, inst);
    if !ready || init_empty_poll {
        CtaState { threads: pre.threads.update(t, next_th), wgmma_unfenced_r: next_unf_r, ..pre }
    } else {
        let key = (addr, cursor);
        let merged_vc = if pre.barrier_phase_vclock.dom().contains(key) {
            vclock_max_two(pre.vclock[t], pre.barrier_phase_vclock[key])
        } else {
            pre.vclock[t]
        };
        let merged_acq0 = if pre.barrier_phase_tma.dom().contains(key) {
            map_max_nat(pre.tma_acquired[t], pre.barrier_phase_tma[key])
        } else {
            pre.tma_acquired[t]
        };
        let prev_mb = if merged_acq0.dom().contains(addr) {
            merged_acq0[addr]
        } else {
            0nat
        };
        let next_mb = if prev_mb >= cursor + 1 {
            prev_mb
        } else {
            cursor + 1
        };
        CtaState {
            threads: pre.threads.update(t, next_th),
            barriers: pre.barriers.insert(addr, phase::Phase { observed: true, ..b }),
            consumer_cursor: pre.consumer_cursor.update(
                t,
                pre.consumer_cursor[t].insert(addr, cursor + 1),
            ),
            vclock: pre.vclock.update(t, vclock_tick(merged_vc, t)),
            tma_acquired: pre.tma_acquired.update(t, merged_acq0.insert(addr, next_mb)),
            wgmma_unfenced_r: next_unf_r,
            ..pre
        }
    }
}

#[verifier::opaque]
pub open spec fn cta_step_tma_service(
    s: &OpSpec,
    l: &CoreLaunch,
    inp: &InputState,
    contexts: Seq<ThreadContext>,
    pre: CtaState,
    post: CtaState,
    idx: int,
    chunk: u32,
    reads: Seq<MemoryEvent>,
) -> bool {
    0 <= idx < pre.pending_loads.len() && {
        let ld = pre.pending_loads[idx];
        let m = l.tensor_maps@[ld.map_id as int];
        let b = m.buf_id;
        let d = buffer_dtype_at(s, b as int);
        let w = element::width(d);
        let sh = buffer_shape(s, inp, b as int);
        let elems = tma_box_elements(m.box_dims@, m.elem_strides@);
        let src_mem = pre.threads[ld.issuer as int].mem;
        let ctx = contexts[ld.issuer as int];
        &&& 0 < chunk <= ld.remaining_bytes
        &&& pre.barriers.dom().contains(ld.mbar_addr)
        &&& pre.barriers[ld.mbar_addr].generation == ld.generation
        &&& match phase::change(pre.barriers[ld.mbar_addr], phase::Change::Complete(chunk)) {
            Some(next_b) => {
                let rem = (ld.remaining_bytes - chunk as nat) as nat;
                let next_loads = if rem == 0 {
                    pre.pending_loads.remove(idx)
                } else {
                    pre.pending_loads.update(idx, PendingTmaLoad { remaining_bytes: rem, ..ld })
                };
                if rem > 0 {
                    reads.len() == 0 && post == (CtaState {
                        barriers: pre.barriers.insert(ld.mbar_addr, next_b),
                        pending_loads: next_loads,
                        ..pre
                    })
                } else {
                    let span = set_int_range(ld.smem_addr, ld.smem_addr + (ld.total_bytes as int));
                    let next_last_write = Map::new(
                        pre.smem_last_write.dom().difference(span),
                        |a: int| pre.smem_last_write[a],
                    );
                    let next_last_reads = Map::new(
                        pre.smem_last_reads.dom().difference(span),
                        |a: int| pre.smem_last_reads[a],
                    );
                    let next_unpub = Map::new(
                        pre.smem_unpublished_generic.dom().difference(span),
                        |a: int| pre.smem_unpublished_generic[a],
                    );
                    let next_tma_sync = Map::new(
                        pre.smem_tma_sync.dom().union(span),
                        |a: int|
                            if span.contains(a) {
                                (ld.mbar_addr, ld.generation)
                            } else {
                                pre.smem_tma_sync[a]
                            },
                    );
                    &&& post == (CtaState {
                        events: pre.events.update(
                            ld.issuer as int,
                            pre.events[ld.issuer as int] + reads,
                        ),
                        smem: post.smem,
                        smem_ideal: post.smem_ideal,
                        smem_last_write: next_last_write,
                        smem_last_reads: next_last_reads,
                        smem_tma_sync: next_tma_sync,
                        smem_unpublished_generic: next_unpub,
                        barriers: pre.barriers.insert(ld.mbar_addr, next_b),
                        pending_loads: next_loads,
                        ..pre
                    })
                    &&& (forall|a: int|
                        !(ld.smem_addr <= a < ld.smem_addr + ld.total_bytes) ==> (
                        #[trigger] post.smem.get(a)) == pre.smem.get(a) && post.smem_ideal.get(a)
                            == pre.smem_ideal.get(a))
                    &&& (forall|a: int|
                        ld.smem_addr <= a < ld.smem_addr + ld.total_bytes && (forall|ei: int|
                            0 <= ei < elems ==> a != #[trigger] tma_swizzle_addr(
                                ld.smem_addr + ei * (w as int),
                                m.swizzle,
                            )) ==> (#[trigger] post.smem_ideal.get(a)) is None)
                    &&& (forall|ei: int|
                        0 <= ei < elems ==> {
                            let pos = #[trigger] tma_global_pos(
                                m.box_dims@,
                                m.elem_strides@,
                                ld.coords,
                                ei,
                            );
                            let phys = tma_swizzle_addr(ld.smem_addr + ei * (w as int), m.swizzle);
                            &&& ld.smem_addr <= phys && phys + w <= ld.smem_addr + ld.total_bytes
                            &&& if inside(sh, pos) {
                                let ga = cell_address(s, inp, ctx, b, pos);
                                &&& spec_bytes_initialized(src_mem, ga, w)
                                &&& (forall|a: int|
                                    phys <= a < phys + w ==> (#[trigger] post.smem.get(a)) == Some(
                                        src_mem[ga + (a - phys)],
                                    ))
                                &&& post.smem_ideal.get(phys) == Some(
                                    (
                                        d,
                                        cell_ideal_value(
                                            s,
                                            inp,
                                            ctx,
                                            src_mem,
                                            pre.global_ideal,
                                            b,
                                            pos,
                                        ),
                                    ),
                                )
                                &&& exists|ri: int|
                                    0 <= ri < reads.len() && (#[trigger] reads[ri]) == (
                                    MemoryEvent {
                                        step_index: pre.events[ld.issuer as int].len() + ri as nat,
                                        pc: ld.issue_pc,
                                        is_write: false,
                                        addr: ga,
                                        width: w,
                                        bytes: Seq::new(w, |j: int| src_mem[ga + j]),
                                    })
                            } else {
                                &&& m.oob_zero
                                &&& (forall|a: int|
                                    phys <= a < phys + w ==> (#[trigger] post.smem.get(a)) == Some(
                                        0int,
                                    ))
                                &&& post.smem_ideal.get(phys) == Some((d, Cut::point(0real)))
                            }
                        })
                    &&& (forall|ri: int|
                        0 <= ri < reads.len() ==> {
                            let e = #[trigger] reads[ri];
                            !e.is_write && e.bytes == Seq::new(w, |j: int| src_mem[e.addr + j])
                                && exists|ei: int|
                                0 <= ei < elems && inside(
                                    sh,
                                    #[trigger] tma_global_pos(
                                        m.box_dims@,
                                        m.elem_strides@,
                                        ld.coords,
                                        ei,
                                    ),
                                ) && event_at(
                                    s,
                                    inp,
                                    ctx,
                                    e,
                                    b,
                                    tma_global_pos(m.box_dims@, m.elem_strides@, ld.coords, ei),
                                )
                        })
                }
            },
            None => false,
        }
    }
}

/// Phase 1 of an asynchronous TMA S2G store: snapshot shared bytes and typed
/// ideal values into the TMA engine buffer, releasing the shared span for reuse
/// once observed by `BulkWaitGroup { read_only: true }`.
#[verifier::opaque]
pub open spec fn cta_step_tma_store_read(
    s: &OpSpec,
    l: &CoreLaunch,
    pre: CtaState,
    post: CtaState,
    idx: int,
    snapshot_bytes: Seq<Seq<int>>,
    snapshot_ideals: Seq<Cut>,
) -> bool {
    0 <= idx < pre.pending_stores.len() && {
        let st = pre.pending_stores[idx];
        let m = l.tensor_maps@[st.map_id as int];
        let b = m.buf_id;
        let d = buffer_dtype_at(s, b as int);
        let w = element::width(d);
        let elems = tma_box_elements(m.box_dims@, m.elem_strides@);
        &&& !st.smem_read_done
        &&& snapshot_bytes.len() == elems
        &&& snapshot_ideals.len() == elems
        &&& (forall|k: int|
            0 <= k < elems ==> {
                let phys = tma_swizzle_addr(st.smem_addr + k * (w as int), m.swizzle);
                &&& st.smem_addr <= phys && phys + w <= st.smem_addr + st.total_bytes
                &&& spec_bytes_initialized(pre.smem, phys, w)
                &&& (#[trigger] snapshot_bytes[k]) == Seq::new(w, |j: int| pre.smem[phys + j])
                &&& smem_ideal_typed(d, pre.smem_ideal, phys) == Some(#[trigger] snapshot_ideals[k])
            })
        &&& post == (CtaState {
            pending_stores: pre.pending_stores.update(
                idx,
                PendingTmaStore { smem_read_done: true, snapshot_bytes, snapshot_ideals, ..st },
            ),
            ..pre
        })
    }
}

/// Phase 2 of an asynchronous TMA S2G store: commit snapshotted bytes of any
/// committed bulk store to global memory, keeping the issuer thread's global
/// memory image coherent.
#[verifier::opaque]
pub open spec fn cta_step_tma_retire(
    s: &OpSpec,
    l: &CoreLaunch,
    inp: &InputState,
    contexts: Seq<ThreadContext>,
    pre: CtaState,
    post: CtaState,
    idx: int,
    written: Seq<MemoryEvent>,
) -> bool {
    0 <= idx < pre.pending_stores.len() && {
        let st = pre.pending_stores[idx];
        let m = l.tensor_maps@[st.map_id as int];
        let b = m.buf_id;
        let d = buffer_dtype_at(s, b as int);
        let w = element::width(d);
        let issuer = st.issuer as int;
        let ctx = contexts[issuer];
        let elems = tma_box_elements(m.box_dims@, m.elem_strides@);
        &&& st.smem_read_done
        &&& st.group_id is Some
        &&& st.snapshot_bytes.len() == elems
        &&& st.snapshot_ideals.len() == elems
        &&& written.len() == elems
        &&& (forall|k: int|
            0 <= k < elems ==> {
                let pos = tma_global_pos(m.box_dims@, m.elem_strides@, st.coords, k);
                let ga = cell_address(s, inp, ctx, b, pos);
                &&& (#[trigger] written[k]) == (MemoryEvent {
                    step_index: pre.events[issuer].len() + k as nat,
                    pc: st.issue_pc,
                    is_write: true,
                    addr: ga,
                    width: w,
                    bytes: st.snapshot_bytes[k],
                })
                &&& post.global_ideal.get(ga) == Some(st.snapshot_ideals[k])
            })
        &&& (forall|a: int|
            (forall|k: int| 0 <= k < written.len() ==> (#[trigger] written[k]).addr != a) ==> (
            #[trigger] post.global_ideal.get(a)) == pre.global_ideal.get(a))
        &&& post == (CtaState {
            threads: pre.threads.update(
                issuer,
                ThreadState {
                    mem: apply_events_to_mem(pre.threads[issuer].mem, written),
                    ..pre.threads[issuer]
                },
            ),
            events: pre.events.update(issuer, pre.events[issuer] + written),
            pending_stores: pre.pending_stores.remove(idx),
            global_ideal: post.global_ideal,
            ..pre
        })
    }
}

#[verifier::opaque]
pub open spec fn cta_step_warp(
    l: &CoreLaunch,
    svc: AsyncService,
    c: int,
    place: Placement,
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    pre: CtaState,
    post: CtaState,
    g: int,
    pc: nat,
) -> bool {
    let n = contexts.len();
    0 <= g && 32 * g + 32 <= n && pc < lines.len() && {
        let w_pre = pre.threads.subrange(32 * g, 32 * g + 32);
        let w_post = post.threads.subrange(32 * g, 32 * g + 32);
        let w_iv_pre = Seq::new(
            32,
            |lane: int|
                IdealValues { regs: pre.ideal_regs[32 * g + lane], words: pre.global_ideal },
        );
        let w_iv_post = Seq::new(
            32,
            |lane: int|
                IdealValues { regs: post.ideal_regs[32 * g + lane], words: post.global_ideal },
        );
        let w_ws = rounds::WarpState {
            threads: w_pre,
            ideals: w_iv_pre,
            traces: pre.events.subrange(32 * g, 32 * g + 32),
        };
        let w_packed = pre.packed_regs.subrange(32 * g, 32 * g + 32);
        let halves = smem_halves(pre.smem);
        let leader = 32 * g;
        let vc_w = vclock_join_range(pre.vclock, leader, leader + 32, n);
        let acq_w = tma_acq_join_range(pre.tma_acquired, leader, leader + 32);
        let clk_w = vc_w[leader] + 1;
        let vc_after = vc_w.update(leader, clk_w);
        let next_vclock = Seq::new(
            n,
            |t: int|
                if leader <= t < leader + 32 {
                    vc_after
                } else {
                    pre.vclock[t]
                },
        );
        let next_acq = Seq::new(
            n,
            |t: int|
                if leader <= t < leader + 32 {
                    acq_w
                } else {
                    pre.tma_acquired[t]
                },
        );
        &&& (forall|lane: int|
            0 <= lane < 32 ==> (#[trigger] w_pre[lane]).pc == pc && pre.warp_branch_history[leader
                + lane] == pre.warp_branch_history[leader])
        &&& (forall|t: int|
            0 <= t < n && !(leader <= t < leader + 32) ==> (#[trigger] post.threads[t])
                == pre.threads[t] && post.ideal_regs[t] == pre.ideal_regs[t] && post.packed_regs[t]
                == pre.packed_regs[t])
        &&& match lines[pc as int] {
            FlatPtxLine::Inst { inst } => {
                let next_unf_f = mark_unfenced_f(pre.wgmma_unfenced_f, leader, inst);
                let next_unf_r = mark_unfenced_r(pre.wgmma_unfenced_r, leader, inst);
                &&& (forall|t: int|
                    leader <= t < leader + 32 ==> #[trigger] wgmma_reg_hazard_free(
                        pre.pending_wgmmas,
                        t,
                        inst,
                    ))
                &&& match inst {
                    KernelInst::ShflSyncBflyF32 { .. } => {
                        &&& warp_shfl::shuffle_step(lines, w_pre) == Some(w_post)
                        &&& warp_shfl::ideal_shuffle_step(lines, w_pre, w_iv_pre) == Some(w_iv_post)
                        &&& post == (CtaState {
                            threads: post.threads,
                            ideal_regs: post.ideal_regs,
                            vclock: next_vclock,
                            tma_acquired: next_acq,
                            wgmma_unfenced_f: next_unf_f,
                            wgmma_unfenced_r: next_unf_r,
                            ..pre
                        })
                    },
                    KernelInst::LdMatrixX4B16 { dst_r4, addr_r, trans } => {
                        let r = warp_mat::rows(w_ws, addr_r);
                        let fp = warp_mat::footprint(r);
                        let row_set = int_seq_set(r);
                        &&& (exists|rid: u32|
                            match #[trigger] placement::general_binding(l, place, rid) {
                                Some(range) => warp_mat::valid_rows(range, w_ws, addr_r),
                                None => false,
                            })
                        &&& (forall|p: int|
                            0 <= p < 32 ==> {
                                &&& smem_free_of_pending_loads(
                                    pre.pending_loads,
                                    #[trigger] r[p],
                                    16,
                                )
                                &&& forall|a: int|
                                    r[p] <= a < r[p] + 16 ==> #[trigger] smem_byte_readable(
                                        vc_w,
                                        acq_w,
                                        pre,
                                        a,
                                        false,
                                    )
                            })
                        &&& warp_mat::destinations(w_ws, dst_r4)
                        &&& fp.subset_of(halves.dom())
                        &&& (forall|lane: int|
                            0 <= lane < 32 ==> {
                                &&& (#[trigger] w_post[lane]) == warp_mat::loaded(
                                    w_pre[lane],
                                    halves,
                                    r,
                                    dst_r4,
                                    trans,
                                    lane,
                                )
                                &&& post.ideal_regs[leader + lane] == pre.ideal_regs[leader + lane]
                                &&& (forall|i: int, h: int|
                                    0 <= i < 4 && 0 <= h < 2 ==> {
                                        let ma = #[trigger] warp_mat::matrix_addr(
                                            r,
                                            trans,
                                            lane,
                                            i,
                                            h,
                                        );
                                        &&& smem_ideal_typed(
                                            Storage::Bf16,
                                            pre.smem_ideal,
                                            ma,
                                        ) is Some
                                        &&& post.packed_regs[leader + lane].get((dst_r4[i].id, h))
                                            == smem_ideal_typed(Storage::Bf16, pre.smem_ideal, ma)
                                    })
                                &&& (forall|k: (u32, int)|
                                    k.0 != dst_r4[0].id && k.0 != dst_r4[1].id && k.0
                                        != dst_r4[2].id && k.0 != dst_r4[3].id ==> (
                                    #[trigger] post.packed_regs[leader + lane].get(k))
                                        == pre.packed_regs[leader + lane].get(k))
                            })
                        &&& post == (CtaState {
                            threads: post.threads,
                            ideal_regs: post.ideal_regs,
                            packed_regs: post.packed_regs,
                            smem_last_reads: record_smem_reads_rows(
                                pre.smem_last_reads,
                                row_set,
                                leader as nat,
                                clk_w,
                            ),
                            vclock: next_vclock,
                            tma_acquired: next_acq,
                            wgmma_unfenced_f: next_unf_f,
                            wgmma_unfenced_r: next_unf_r,
                            ..pre
                        })
                    },
                    KernelInst::StMatrixX4B16 { addr_r, vals_r4, trans } => {
                        let r = warp_mat::rows(w_ws, addr_r);
                        let fp = warp_mat::footprint(r);
                        let next_halves = warp_mat::stored(w_ws, halves, r, vals_r4, trans);
                        let written_bytes = fp.union(fp.map(|a: int| a + 1));
                        let next_last_write = Map::new(
                            pre.smem_last_write.dom().union(written_bytes),
                            |a: int|
                                if written_bytes.contains(a) {
                                    (leader as nat, clk_w)
                                } else {
                                    pre.smem_last_write[a]
                                },
                        );
                        let next_last_reads = Map::new(
                            pre.smem_last_reads.dom().difference(written_bytes),
                            |a: int| pre.smem_last_reads[a],
                        );
                        let next_tma_sync = Map::new(
                            pre.smem_tma_sync.dom().difference(written_bytes),
                            |a: int| pre.smem_tma_sync[a],
                        );
                        &&& (exists|rid: u32|
                            match #[trigger] placement::general_binding(l, place, rid) {
                                Some(range) => warp_mat::valid_rows(range, w_ws, addr_r),
                                None => false,
                            })
                        &&& (forall|p: int|
                            0 <= p < 32 ==> {
                                &&& smem_free_of_pending_loads(
                                    pre.pending_loads,
                                    #[trigger] r[p],
                                    16,
                                )
                                &&& smem_free_of_unread_stores(pre.pending_stores, r[p], 16)
                                &&& smem_free_of_pending_wgmma(pre.pending_wgmmas, r[p], 16)
                                &&& forall|a: int|
                                    r[p] <= a < r[p] + 16 ==> #[trigger] smem_byte_writable(
                                        vc_w,
                                        acq_w,
                                        pre,
                                        a,
                                        false,
                                    )
                            })
                        &&& warp_mat::disjoint_rows(r) && warp_mat::sources(w_ws, vals_r4)
                        &&& (forall|lane: int|
                            0 <= lane < 32 ==> (#[trigger] w_post[lane]) == spec_with_pc(
                                w_pre[lane],
                                pc + 1,
                            ))
                        &&& (forall|a: int| #[trigger]
                            fp.contains(a) ==> post.smem.get(a) == Some(
                                (next_halves[a] % 256) as int,
                            ) && post.smem.get(a + 1) == Some((next_halves[a] / 256) as int))
                        &&& (forall|a: int|
                            !fp.contains(a) && !fp.contains(a - 1) ==> (#[trigger] post.smem.get(a))
                                == pre.smem.get(a))
                        &&& (forall|lane: int, i: int, h: int|
                            0 <= lane < 32 && 0 <= i < 4 && 0 <= h < 2 ==> {
                                let ma = #[trigger] warp_mat::matrix_addr(r, trans, lane, i, h);
                                &&& pre.packed_regs[leader + lane].dom().contains(
                                    (vals_r4[i].id, h),
                                )
                                &&& post.smem_ideal.get(ma) == Some(
                                    (
                                        Storage::Bf16,
                                        pre.packed_regs[leader + lane][(vals_r4[i].id, h)],
                                    ),
                                )
                                &&& post.smem_ideal.get(ma + 1) is None
                                &&& post.smem_unpublished_generic.get(ma) == Some(
                                    (leader + lane) as nat,
                                )
                                &&& post.smem_unpublished_generic.get(ma + 1) == Some(
                                    (leader + lane) as nat,
                                )
                            })
                        &&& (forall|a: int|
                            !fp.contains(a) && !fp.contains(a - 1) ==> (
                            #[trigger] post.smem_ideal.get(a)) == pre.smem_ideal.get(a)
                                && post.smem_unpublished_generic.get(a)
                                == pre.smem_unpublished_generic.get(a))
                        &&& post == (CtaState {
                            threads: post.threads,
                            smem: post.smem,
                            smem_ideal: post.smem_ideal,
                            smem_last_write: next_last_write,
                            smem_last_reads: next_last_reads,
                            smem_tma_sync: next_tma_sync,
                            smem_unpublished_generic: post.smem_unpublished_generic,
                            vclock: next_vclock,
                            tma_acquired: next_acq,
                            wgmma_unfenced_f: next_unf_f,
                            wgmma_unfenced_r: next_unf_r,
                            ..pre
                        })
                    },
                    KernelInst::MmaSyncBf16M16N8K16 { d_f4, .. } => {
                        let r = crate::warp::r_bank(w_pre);
                        let f = crate::warp::f_bank(w_pre);
                        let arch = contexts[leader].target_arch;
                        let ord = pre.mma_ordinal[g];
                        let w_writes = Seq::new(
                            32,
                            |lane: int|
                                Seq::new(
                                    4,
                                    |i: int|
                                        {
                                            let (row, col) = crate::fragments::cd_coord(lane, i);
                                            let dot = crate::fragments::mma_dot(
                                                inst,
                                                r,
                                                f,
                                                row,
                                                col,
                                            );
                                            let word = resolve_bf16_dot(
                                                dot,
                                                arch,
                                                (svc.mma_choices)(c, g, ord, row, col),
                                            )->Some_0;
                                            (d_f4[i], word)
                                        },
                                ),
                        );
                        &&& crate::warp::warp_ready(lines, w_pre)
                        &&& crate::fragments::mma_operands(inst, r, f)
                        &&& (forall|row: int, col: int|
                            0 <= row < 16 && 0 <= col < 8 ==> #[trigger] resolve_bf16_dot(
                                crate::fragments::mma_dot(inst, r, f, row, col),
                                arch,
                                (svc.mma_choices)(c, g, ord, row, col),
                            ) is Some)
                        &&& w_post == crate::warp::commit(w_pre, w_writes)
                        &&& warp_mma::ideal_inputs(inst, w_ws, w_packed)
                        &&& w_iv_post == warp_mma::ideal_commit(inst, w_ws, w_packed)
                        &&& post == (CtaState {
                            threads: post.threads,
                            ideal_regs: post.ideal_regs,
                            vclock: next_vclock,
                            tma_acquired: next_acq,
                            wgmma_unfenced_f: next_unf_f,
                            wgmma_unfenced_r: next_unf_r,
                            mma_ordinal: pre.mma_ordinal.update(g, ord + 1),
                            ..pre
                        })
                    },
                    _ => false,
                }
            },
            _ => false,
        }
    }
}

pub open spec fn wgmma_n_dim(inst: KernelInst) -> int {
    match inst {
        KernelInst::WgmmaMmaAsyncSsBf16 { n_dim, .. }
        | KernelInst::WgmmaMmaAsyncRsBf16 { n_dim, .. } => n_dim as int,
        _ => 0,
    }
}

pub open spec fn wgmma_d_regs(inst: KernelInst) -> Seq<RegF32> {
    match inst {
        KernelInst::WgmmaMmaAsyncSsBf16 { d_regs, .. }
        | KernelInst::WgmmaMmaAsyncRsBf16 { d_regs, .. } => d_regs@,
        _ => Seq::empty(),
    }
}

pub open spec fn wgmma_scale_d(inst: KernelInst) -> bool {
    match inst {
        KernelInst::WgmmaMmaAsyncSsBf16 { scale_d, .. }
        | KernelInst::WgmmaMmaAsyncRsBf16 { scale_d, .. } => scale_d,
        _ => false,
    }
}

pub open spec fn wgmma_desc_b(inst: KernelInst) -> Reg64 {
    match inst {
        KernelInst::WgmmaMmaAsyncSsBf16 { desc_b, .. }
        | KernelInst::WgmmaMmaAsyncRsBf16 { desc_b, .. } => desc_b,
        _ => Reg64 { id: 0 },
    }
}

#[verifier::opaque]
pub open spec fn cta_step_warpgroup(
    l: &CoreLaunch,
    svc: AsyncService,
    c: int,
    place: Placement,
    lines: Seq<FlatPtxLine>,
    pre: CtaState,
    post: CtaState,
    g: int,
    pc: nat,
) -> bool {
    let n = pre.threads.len();
    0 <= g && 128 * g + 128 <= n && pc < lines.len() && {
        let leader = 128 * g;
        let wg_pre = pre.threads.subrange(leader, leader + 128);
        let halves = smem_halves(pre.smem);
        let vc_wg = vclock_join_range(pre.vclock, leader, leader + 128, n);
        let acq_wg = tma_acq_join_range(pre.tma_acquired, leader, leader + 128);
        let clk_wg = vc_wg[leader] + 1;
        let vc_after = vc_wg.update(leader, clk_wg);
        let next_vclock = Seq::new(
            n,
            |t: int|
                if leader <= t < leader + 128 {
                    vc_after
                } else {
                    pre.vclock[t]
                },
        );
        let next_acq = Seq::new(
            n,
            |t: int|
                if leader <= t < leader + 128 {
                    acq_wg
                } else {
                    pre.tma_acquired[t]
                },
        );
        let adv_threads = Seq::new(
            n,
            |t: int|
                if leader <= t < leader + 128 {
                    spec_with_pc(pre.threads[t], pc + 1)
                } else {
                    pre.threads[t]
                },
        );
        &&& (forall|t: int|
            0 <= t < 128 ==> (#[trigger] wg_pre[t]).pc == pc && pre.wg_branch_history[leader + t]
                == pre.wg_branch_history[leader])
        &&& match lines[pc as int] {
            FlatPtxLine::Inst { inst: KernelInst::WgmmaFence } => {
                post == (CtaState {
                    threads: adv_threads,
                    vclock: next_vclock,
                    tma_acquired: next_acq,
                    wgmma_seen_fence: pre.wgmma_seen_fence.update(g, true),
                    wgmma_unfenced_f: pre.wgmma_unfenced_f.update(g, Set::empty()),
                    wgmma_unfenced_r: pre.wgmma_unfenced_r.update(g, Set::empty()),
                    ..pre
                })
            },
            FlatPtxLine::Inst { inst: KernelInst::WgmmaCommitGroup } => {
                let gid = pre.next_wgmma_group[g];
                let committed = Seq::new(
                    pre.pending_wgmmas.len(),
                    |i: int|
                        if pre.pending_wgmmas[i].warpgroup == g as nat
                            && pre.pending_wgmmas[i].group_id is None {
                            PendingWgmma { group_id: Some(gid), ..pre.pending_wgmmas[i] }
                        } else {
                            pre.pending_wgmmas[i]
                        },
                );
                post == (CtaState {
                    threads: adv_threads,
                    vclock: next_vclock,
                    tma_acquired: next_acq,
                    pending_wgmmas: committed,
                    next_wgmma_group: pre.next_wgmma_group.update(g, gid + 1),
                    ..pre
                })
            },
            FlatPtxLine::Inst { inst: KernelInst::WgmmaWaitGroup { max_pending } } => {
                let cutoff = if pre.next_wgmma_group[g] > max_pending as nat {
                    (pre.next_wgmma_group[g] - max_pending as nat) as nat
                } else {
                    0nat
                };
                let retired_threads0 = wgmma_retire_threads(
                    pre.pending_wgmmas,
                    g,
                    cutoff,
                    pre.threads,
                );
                let retired_threads = Seq::new(
                    n,
                    |t: int|
                        if leader <= t < leader + 128 {
                            spec_with_pc(retired_threads0[t], pc + 1)
                        } else {
                            retired_threads0[t]
                        },
                );
                let retired_ideals = wgmma_retire_ideals(
                    pre.pending_wgmmas,
                    g,
                    cutoff,
                    pre.ideal_regs,
                );
                let retired_rows = retired_wgmma_rows(pre.pending_wgmmas, g, cutoff);
                let remaining = pre.pending_wgmmas.filter(
                    |p: PendingWgmma| !wgmma_is_retired(p, g, cutoff),
                );
                &&& max_pending <= WGMMA_MAX_PENDING
                &&& post == (CtaState {
                    threads: retired_threads,
                    ideal_regs: retired_ideals,
                    smem_last_reads: record_smem_reads_rows(
                        pre.smem_last_reads,
                        retired_rows,
                        leader as nat,
                        clk_wg,
                    ),
                    vclock: next_vclock,
                    tma_acquired: next_acq,
                    pending_wgmmas: remaining,
                    ..pre
                })
            },
            FlatPtxLine::Inst { inst: KernelInst::SetMaxNReg { regs, is_inc } } => {
                &&& spec_setmaxnreg_pre_ok(l, pre, n, g, regs, is_inc)
                &&& post == (CtaState {
                    threads: adv_threads,
                    wg_reg_cap: pre.wg_reg_cap.insert(g as nat, regs as nat),
                    ..pre
                })
            },
            FlatPtxLine::Inst { inst } if wgmma_ret::issue(inst) => {
                let n_dim = wgmma_n_dim(inst);
                let d_regs = wgmma_d_regs(inst);
                let scale_d = wgmma_scale_d(inst);
                let desc_b = wgmma_desc_b(inst);
                let wb = spec_current_rd(wg_pre[0], desc_b)->Ok_0;
                let ord = pre.wgmma_ordinal[g];
                let d_id_set = regf32_seq_set(d_regs);
                let a_id_set = match inst {
                    KernelInst::WgmmaMmaAsyncRsBf16 { a_r4, .. } => Set::empty().insert(
                        a_r4[0].id,
                    ).insert(a_r4[1].id).insert(a_r4[2].id).insert(a_r4[3].id),
                    _ => Set::empty(),
                };
                let b_rows = set_int_range(0, 4294967296).filter(
                    |a: int|
                        exists|col: int, k: int|
                            wgmma_desc::coordinate(n_dim, col, k) && #[trigger] general_wgmma_row(
                                l,
                                place,
                                wb,
                                n_dim,
                                col,
                                k,
                            ) == Some(a),
                );
                let smem_rows = match inst {
                    KernelInst::WgmmaMmaAsyncSsBf16 { desc_a, .. } => {
                        let wa = spec_current_rd(wg_pre[0], desc_a)->Ok_0;
                        let a_rows = set_int_range(0, 4294967296).filter(
                            |a: int|
                                exists|row: int, k: int|
                                    wgmma_desc::coordinate(64, row, k)
                                        && #[trigger] general_wgmma_row(l, place, wa, 64, row, k)
                                        == Some(a),
                        );
                        a_rows.union(b_rows)
                    },
                    _ => b_rows,
                };
                &&& l.target_arch.spec_supports_wgmma()
                &&& wgmma_qualified(inst)
                &&& spec_wgmma_bf16_width(n_dim)
                &&& d_regs.len() == n_dim / 2
                &&& spec_wgmma_reg_cap_ok(l, lines, pre.wg_reg_cap, g as nat, n_dim)
                &&& pre.wgmma_seen_fence[g]
                &&& (forall|i: int|
                    0 <= i < d_regs.len() ==> !pre.wgmma_unfenced_f[g].contains(
                        (#[trigger] d_regs[i]).id,
                    ))
                &&& (forall|i: int, j: int|
                    0 <= i < j < d_regs.len() ==> (#[trigger] d_regs[i]).id != (
                    #[trigger] d_regs[j]).id)
                &&& (forall|t: int, i: int|
                    #![trigger wg_pre[t], d_regs[i]]
                    0 <= t < 128 && 0 <= i < d_regs.len() ==> d_regs[i].id < wg_pre[t].f.len())
                &&& (forall|pi: int|
                    0 <= pi < pre.pending_wgmmas.len() && (
                    #[trigger] pre.pending_wgmmas[pi]).warpgroup == g as nat ==> (forall|di: int|
                        0 <= di < d_regs.len() && pre.pending_wgmmas[pi].d_reg_ids.contains(
                            (#[trigger] d_regs[di]).id,
                        ) ==> pre.pending_wgmmas[pi].n_dim == n_dim as u32))
                &&& match inst {
                    KernelInst::WgmmaMmaAsyncSsBf16 { desc_a, trans_a, trans_b, .. } => {
                        !trans_a && !trans_b && general_wgmma_tile_readable(
                            l,
                            place,
                            wg_pre,
                            vc_wg,
                            acq_wg,
                            pre,
                            halves,
                            desc_a,
                            64,
                        )
                    },
                    KernelInst::WgmmaMmaAsyncRsBf16 { a_r4, trans_b, .. } => {
                        !trans_b && (forall|j: int|
                            0 <= j < 4 ==> !pre.wgmma_unfenced_r[g].contains(
                                (#[trigger] a_r4[j]).id,
                            )) && (forall|t: int, j: int|
                            #![trigger wg_pre[t], a_r4[j]]
                            0 <= t < 128 && 0 <= j < 4 ==> spec_current_r(wg_pre[t], a_r4[j]) is Ok
                                && warp_mma::packed_pair(pre.packed_regs[leader + t], a_r4[j].id))
                    },
                    _ => false,
                }
                &&& general_wgmma_tile_readable(
                    l,
                    place,
                    wg_pre,
                    vc_wg,
                    acq_wg,
                    pre,
                    halves,
                    desc_b,
                    n_dim,
                )
                &&& exists|pw: PendingWgmma|
                    {
                        &&& pw.warpgroup == g as nat
                        &&& pw.n_dim == n_dim as u32
                        &&& pw.group_id is None
                        &&& pw.smem_rows == smem_rows
                        &&& pw.d_reg_ids == d_id_set
                        &&& pw.a_reg_ids == a_id_set
                        &&& pw.result_words.len() == 128
                        &&& pw.result_ideals.len() == 128
                        &&& (forall|t: int|
                            0 <= t < 128 ==> (#[trigger] pw.result_words[t]).dom() == d_id_set && (
                            #[trigger] pw.result_ideals[t]).dom() == d_id_set)
                        &&& (forall|row: int, col: int|
                            0 <= row < 64 && 0 <= col < n_dim ==> {
                                let (t, i) = #[trigger] wg::d_slot(row, col);
                                let d_reg = d_regs[i];
                                let pre_iv = IdealValues {
                                    regs: pre.ideal_regs[leader + t],
                                    words: pre.global_ideal,
                                };
                                let a_seq = Seq::new(
                                    16,
                                    |k: int|
                                        match inst {
                                            KernelInst::WgmmaMmaAsyncSsBf16 { desc_a, .. } => {
                                                let wa = spec_current_rd(wg_pre[0], desc_a)->Ok_0;
                                                halves[general_wgmma_half_addr(
                                                    l,
                                                    place,
                                                    wa,
                                                    64,
                                                    row,
                                                    k,
                                                )]
                                            },
                                            KernelInst::WgmmaMmaAsyncRsBf16 { a_r4, .. } => {
                                                let (u, j, h) = wg::a_slot(row, k);
                                                crate::fragments::bf16_half(
                                                    spec_current_r(wg_pre[u], a_r4[j])->Ok_0 as u32,
                                                    h,
                                                )
                                            },
                                            _ => 0u16,
                                        },
                                );
                                let b_seq = Seq::new(
                                    16,
                                    |k: int|
                                        halves[general_wgmma_half_addr(
                                            l,
                                            place,
                                            wb,
                                            n_dim,
                                            col,
                                            k,
                                        )],
                                );
                                let (c_ok, c_bits, c_ideal_opt) = match wgmma_latest_pending(
                                    pre.pending_wgmmas,
                                    g,
                                    d_reg.id,
                                ) {
                                    Some(prev_pw) => (
                                        prev_pw.result_words[t].dom().contains(d_reg.id)
                                            && prev_pw.result_ideals[t].dom().contains(d_reg.id),
                                        if prev_pw.result_words[t].dom().contains(d_reg.id) {
                                            prev_pw.result_words[t][d_reg.id] as u32
                                        } else {
                                            0u32
                                        },
                                        prev_pw.result_ideals[t].get(d_reg.id),
                                    ),
                                    None => (
                                        spec_current_f(wg_pre[t], d_reg) is Ok,
                                        match spec_current_f(wg_pre[t], d_reg) {
                                            Ok(v) => v as u32,
                                            Err(_) => 0u32,
                                        },
                                        ideal_reg(wg_pre[t], pre_iv, d_reg),
                                    ),
                                };
                                let acc_bits = if scale_d {
                                    c_bits
                                } else {
                                    0u32
                                };
                                let acc_ideal = if scale_d {
                                    c_ideal_opt->Some_0
                                } else {
                                    Cut::point(0real)
                                };
                                let dot_ideal = acc_ideal.add(
                                    quantity::sum_cuts(
                                        16,
                                        |k: int|
                                            {
                                                let ak = match inst {
                                                    KernelInst::WgmmaMmaAsyncSsBf16 {
                                                        desc_a,
                                                        ..
                                                    } => {
                                                        let wa = spec_current_rd(
                                                            wg_pre[0],
                                                            desc_a,
                                                        )->Ok_0;
                                                        smem_ideal_typed(
                                                            Storage::Bf16,
                                                            pre.smem_ideal,
                                                            general_wgmma_half_addr(
                                                                l,
                                                                place,
                                                                wa,
                                                                64,
                                                                row,
                                                                k,
                                                            ),
                                                        )->Some_0
                                                    },
                                                    KernelInst::WgmmaMmaAsyncRsBf16 {
                                                        a_r4,
                                                        ..
                                                    } => {
                                                        let (u, j, h) = wg::a_slot(row, k);
                                                        pre.packed_regs[leader + u][(a_r4[j].id, h)]
                                                    },
                                                    _ => Cut::point(0real),
                                                };
                                                let bk = smem_ideal_typed(
                                                    Storage::Bf16,
                                                    pre.smem_ideal,
                                                    general_wgmma_half_addr(
                                                        l,
                                                        place,
                                                        wb,
                                                        n_dim,
                                                        col,
                                                        k,
                                                    ),
                                                )->Some_0;
                                                ak.mul(bk)
                                            },
                                    ),
                                );
                                let dot = Bf16Dot { a: a_seq, b: b_seq, c: acc_bits };
                                let resolved = resolve_bf16_dot(
                                    dot,
                                    l.target_arch,
                                    (svc.wgmma_choices)(c, g, ord, row, col),
                                );
                                &&& (scale_d ==> c_ok && c_ideal_opt is Some)
                                &&& resolved is Some
                                &&& pw.result_words[t][d_reg.id] == resolved->Some_0 as int
                                &&& pw.result_ideals[t][d_reg.id] == dot_ideal
                            })
                        &&& post == (CtaState {
                            threads: adv_threads,
                            vclock: next_vclock,
                            tma_acquired: next_acq,
                            pending_wgmmas: #[trigger] pre.pending_wgmmas.push(pw),
                            wgmma_ordinal: pre.wgmma_ordinal.update(g, ord + 1),
                            ..pre
                        })
                    }
            },
            _ => false,
        }
    }
}

/// One valid single-thread architectural transition for thread `t` in a CTA.
#[verifier::opaque]
pub open spec fn cta_step_single_thread(
    s: &OpSpec,
    l: &CoreLaunch,
    inp: &InputState,
    place: Placement,
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    pre: CtaState,
    post: CtaState,
    t: int,
) -> bool {
    let n = contexts.len();
    0 <= t < n && {
        let th = pre.threads[t];
        let ctx = contexts[t];
        let step_idx = pre.events[t].len();
        // (a) Ordinary single-thread instruction (`operational::spec_step`)
        (match spec_step(lines, ctx, th) {
            StepOutcome::Next(next_th) => {
                let ev = spec_step_mem_event(lines, ctx, th, step_idx);
                let next_ev = match ev {
                    Some(e) => pre.events[t].push(e),
                    None => pre.events[t],
                };
                let pre_ideal = IdealValues { regs: pre.ideal_regs[t], words: pre.global_ideal };
                let next_ideal = match lines[th.pc as int] {
                    FlatPtxLine::Inst { inst } => ideal_transfer(inst, th, pre_ideal),
                    _ => Some(pre_ideal),
                };
                let hazard_ok = match lines[th.pc as int] {
                    FlatPtxLine::Inst { inst } => wgmma_reg_hazard_free(
                        pre.pending_wgmmas,
                        t,
                        inst,
                    ),
                    _ => true,
                };
                let next_packed = match lines[th.pc as int] {
                    FlatPtxLine::Inst { inst } => match inst_dst_r(inst) {
                        Some(id) => pre.packed_regs.update(
                            t,
                            clear_packed_reg(pre.packed_regs[t], id),
                        ),
                        None => pre.packed_regs,
                    },
                    _ => pre.packed_regs,
                };
                let next_unf_f = match lines[th.pc as int] {
                    FlatPtxLine::Inst { inst } => mark_unfenced_f(pre.wgmma_unfenced_f, t, inst),
                    _ => pre.wgmma_unfenced_f,
                };
                let next_unf_r = match lines[th.pc as int] {
                    FlatPtxLine::Inst { inst } => mark_unfenced_r(pre.wgmma_unfenced_r, t, inst),
                    _ => pre.wgmma_unfenced_r,
                };
                let (next_bhist, next_whist, next_wghist) = match lines[th.pc as int] {
                    FlatPtxLine::BranchIf { pred, negated, .. } => {
                        let taken = match spec_current_p(th, pred) {
                            Ok(v) => if negated {
                                !v
                            } else {
                                v
                            },
                            Err(_) => false,
                        };
                        (
                            record_branch_history(
                                lines,
                                pre.block_branch_history,
                                t,
                                th.pc,
                                taken,
                                CollectiveScope::Block,
                            ),
                            record_branch_history(
                                lines,
                                pre.warp_branch_history,
                                t,
                                th.pc,
                                taken,
                                CollectiveScope::Warp,
                            ),
                            record_branch_history(
                                lines,
                                pre.wg_branch_history,
                                t,
                                th.pc,
                                taken,
                                CollectiveScope::Warpgroup,
                            ),
                        )
                    },
                    _ => (pre.block_branch_history, pre.warp_branch_history, pre.wg_branch_history),
                };
                let global_store_race_free = match ev {
                    Some(e) => pre.pending_stores.len() == 0 || spec_global_free_of_pending_stores(
                        s,
                        l,
                        inp,
                        contexts,
                        pre.pending_stores,
                        e.addr,
                        e.width,
                    ),
                    None => true,
                };
                hazard_ok && global_store_race_free && match next_ideal {
                    Some(v) => post == (CtaState {
                        threads: pre.threads.update(t, next_th),
                        ideal_regs: pre.ideal_regs.update(t, v.regs),
                        packed_regs: next_packed,
                        events: pre.events.update(t, next_ev),
                        wgmma_unfenced_f: next_unf_f,
                        wgmma_unfenced_r: next_unf_r,
                        block_branch_history: next_bhist,
                        warp_branch_history: next_whist,
                        wg_branch_history: next_wghist,
                        global_ideal: v.words,
                        ..pre
                    }),
                    None => false,
                }
            },
            _ => false,
        })
        // (b) Shared symbol address (`SmemBase`), TensorMap parameter (`LoadParamTensorMap`),
        //     packed BF16 conversion (`CvtRnBf16x2F32`), fences, `mbarrier`, and TMA issue/wait
         || (th.pc < lines.len() && match lines[th.pc as int] {
            FlatPtxLine::Inst { inst } => wgmma_reg_hazard_free(pre.pending_wgmmas, t, inst)
                && match inst {
                KernelInst::SmemBase { dst_r, region_id } => match placement::general_binding(
                    l,
                    place,
                    region_id,
                ) {
                    Some(r) => dst_r.id < th.r.len() && post == (CtaState {
                        threads: pre.threads.update(
                            t,
                            spec_with_pc(spec_set_r(th, dst_r.id, r.base as int), th.pc + 1),
                        ),
                        packed_regs: pre.packed_regs.update(
                            t,
                            clear_packed_reg(pre.packed_regs[t], dst_r.id),
                        ),
                        wgmma_unfenced_r: mark_unfenced_r(pre.wgmma_unfenced_r, t, inst),
                        ..pre
                    }),
                    None => false,
                },
                KernelInst::LoadParamTensorMap { dst_rd, param_id } => {
                    ctx.params_u64.dom().contains(param_id) && dst_rd.id < th.rd.len() && post == (
                    CtaState {
                        threads: pre.threads.update(
                            t,
                            spec_with_pc(
                                spec_set_rd(th, dst_rd.id, ctx.params_u64[param_id] as int),
                                th.pc + 1,
                            ),
                        ),
                        ..pre
                    })
                },
                KernelInst::CvtRnBf16x2F32 { dst_r, hi_f, lo_f } => {
                    let pre_iv = IdealValues { regs: pre.ideal_regs[t], words: pre.global_ideal };
                    match (
                        spec_current_f(th, hi_f),
                        spec_current_f(th, lo_f),
                        ideal_reg(th, pre_iv, hi_f),
                        ideal_reg(th, pre_iv, lo_f),
                    ) {
                        (Ok(hi_b), Ok(lo_b), Some(hi_c), Some(lo_c)) if dst_r.id < th.r.len() => {
                            let profile = hw_scalar::cvt_rn_bf16x2_f32(ctx.target_arch, hi_b, lo_b);
                            match crate::operational::scalar::spec_resolve_scalar(
                                profile,
                                (ctx.scalar_choices)(th.scalar_ordinal),
                            ) {
                                Ok(word) => post == (CtaState {
                                    threads: pre.threads.update(
                                        t,
                                        ThreadState {
                                            scalar_ordinal: th.scalar_ordinal + 1,
                                            ..spec_with_pc(
                                                spec_set_r(th, dst_r.id, word),
                                                th.pc + 1,
                                            )
                                        },
                                    ),
                                    packed_regs: pre.packed_regs.update(
                                        t,
                                        pre.packed_regs[t].insert((dst_r.id, 0int), lo_c).insert(
                                            (dst_r.id, 1int),
                                            hi_c,
                                        ),
                                    ),
                                    wgmma_unfenced_f: mark_unfenced_f(
                                        pre.wgmma_unfenced_f,
                                        t,
                                        inst,
                                    ),
                                    wgmma_unfenced_r: mark_unfenced_r(
                                        pre.wgmma_unfenced_r,
                                        t,
                                        inst,
                                    ),
                                    ..pre
                                }),
                                Err(_) => false,
                            }
                        },
                        _ => false,
                    }
                },
                KernelInst::FenceMbarrierInitReleaseCluster => {
                    let clk = pre.vclock[t][t] + 1;
                    post == (CtaState {
                        threads: pre.threads.update(t, spec_with_pc(th, th.pc + 1)),
                        barrier_released: next_barrier_released(pre, t),
                        barrier_release_clock: next_barrier_release_clock(pre, t, clk),
                        vclock: pre.vclock.update(t, vclock_tick(pre.vclock[t], t)),
                        ..pre
                    })
                },
                KernelInst::FenceProxyAsyncSharedCta => {
                    let clk = pre.vclock[t][t] + 1;
                    post == (CtaState {
                        threads: pre.threads.update(t, spec_with_pc(th, th.pc + 1)),
                        smem_last_write: spec_fence_next_last_write(pre, t, clk),
                        smem_unpublished_generic: spec_fence_next_unpub(pre, t),
                        barrier_released: next_barrier_released(pre, t),
                        barrier_release_clock: next_barrier_release_clock(pre, t, clk),
                        vclock: pre.vclock.update(t, vclock_tick(pre.vclock[t], t)),
                        ..pre
                    })
                },
                KernelInst::MbarrierInit { target, expected_arrivals } => match resolve_mbar_target(
                    l,
                    place,
                    th,
                    target,
                ) {
                    Some(addr) => 0 < expected_arrivals <= 1048575 && (forall|mb: int| #[trigger]
                        pre.barriers.dom().contains(mb) ==> !spans_overlap(mb, 8, addr, 8)) && (
                    forall|a: int|
                        addr <= a < addr + 8 ==> !(#[trigger] pre.smem.dom().contains(a)))
                        && smem_free_of_pending_loads(pre.pending_loads, addr, 8)
                        && smem_free_of_unread_stores(pre.pending_stores, addr, 8)
                        && smem_free_of_pending_wgmma(pre.pending_wgmmas, addr, 8) && post == (
                    CtaState {
                        threads: pre.threads.update(t, spec_with_pc(th, th.pc + 1)),
                        barriers: pre.barriers.insert(
                            addr,
                            phase::start(addr, expected_arrivals as nat),
                        ),
                        barrier_init_owner: pre.barrier_init_owner.insert(addr, t as nat),
                        barrier_released: pre.barrier_released.insert(addr, false),
                        wgmma_unfenced_r: mark_unfenced_r(pre.wgmma_unfenced_r, t, inst),
                        ..pre
                    }),
                    None => false,
                },
                KernelInst::MbarrierArrive { target } => match resolve_mbar_target(
                    l,
                    place,
                    th,
                    target,
                ) {
                    Some(addr) if barrier_visible_to(pre, t, addr) => {
                        let epoch = pre.barriers[addr].generation;
                        let key = (addr, epoch);
                        let prev_pvc = if pre.barrier_phase_vclock.dom().contains(key) {
                            pre.barrier_phase_vclock[key]
                        } else {
                            Seq::new(n, |_: int| 0nat)
                        };
                        let prev_pacq = if pre.barrier_phase_tma.dom().contains(key) {
                            pre.barrier_phase_tma[key]
                        } else {
                            Map::empty()
                        };
                        match phase::change(pre.barriers[addr], phase::Change::Arrive(0)) {
                            Some(next_b) => post == (CtaState {
                                threads: pre.threads.update(t, spec_with_pc(th, th.pc + 1)),
                                barriers: pre.barriers.insert(addr, next_b),
                                barrier_phase_vclock: pre.barrier_phase_vclock.insert(
                                    key,
                                    vclock_max_two(prev_pvc, pre.vclock[t]),
                                ),
                                barrier_phase_tma: pre.barrier_phase_tma.insert(
                                    key,
                                    map_max_nat(prev_pacq, pre.tma_acquired[t]),
                                ),
                                vclock: pre.vclock.update(t, vclock_tick(pre.vclock[t], t)),
                                wgmma_unfenced_r: mark_unfenced_r(pre.wgmma_unfenced_r, t, inst),
                                ..pre
                            }),
                            None => false,
                        }
                    },
                    _ => false,
                },
                KernelInst::MbarrierArriveExpectTx {
                    target,
                    tx_bytes,
                } => match resolve_mbar_target(l, place, th, target) {
                    Some(addr) if barrier_visible_to(pre, t, addr) && tx_bytes <= 1048575 => {
                        let epoch = pre.barriers[addr].generation;
                        let key = (addr, epoch);
                        let prev_pvc = if pre.barrier_phase_vclock.dom().contains(key) {
                            pre.barrier_phase_vclock[key]
                        } else {
                            Seq::new(n, |_: int| 0nat)
                        };
                        let prev_pacq = if pre.barrier_phase_tma.dom().contains(key) {
                            pre.barrier_phase_tma[key]
                        } else {
                            Map::empty()
                        };
                        match phase::change(pre.barriers[addr], phase::Change::Arrive(tx_bytes)) {
                            Some(next_b) => post == (CtaState {
                                threads: pre.threads.update(t, spec_with_pc(th, th.pc + 1)),
                                barriers: pre.barriers.insert(addr, next_b),
                                barrier_phase_vclock: pre.barrier_phase_vclock.insert(
                                    key,
                                    vclock_max_two(prev_pvc, pre.vclock[t]),
                                ),
                                barrier_phase_tma: pre.barrier_phase_tma.insert(
                                    key,
                                    map_max_nat(prev_pacq, pre.tma_acquired[t]),
                                ),
                                vclock: pre.vclock.update(t, vclock_tick(pre.vclock[t], t)),
                                wgmma_unfenced_r: mark_unfenced_r(pre.wgmma_unfenced_r, t, inst),
                                ..pre
                            }),
                            None => false,
                        }
                    },
                    _ => false,
                },
                KernelInst::MbarrierWaitParity { target, parity, pred } => match (
                    resolve_mbar_target(l, place, th, target),
                    grouped::barrier::transaction::resolve_parity(th, parity),
                ) {
                    (Some(addr), Some(bit)) if barrier_visible_to(pre, t, addr) && pred.id
                        < th.p.len() => {
                        let b = pre.barriers[addr];
                        let cursor = if pre.consumer_cursor[t].dom().contains(addr) {
                            pre.consumer_cursor[t][addr]
                        } else {
                            0nat
                        };
                        let init_empty_poll = cursor == 0 && b.generation == 0 && bit == 1;
                        (init_empty_poll || phase::waiting_for(b, cursor, bit)) && (post
                            == mbar_wait_post(
                            pre,
                            t,
                            th,
                            pred,
                            addr,
                            b,
                            cursor,
                            init_empty_poll,
                            inst,
                            false,
                        ) || (phase::parity_passes(b, bit) && post == mbar_wait_post(
                            pre,
                            t,
                            th,
                            pred,
                            addr,
                            b,
                            cursor,
                            init_empty_poll,
                            inst,
                            true,
                        )))
                    },
                    _ => false,
                },
                KernelInst::TmaLoadG2S { map_id, desc_rd, dst_smem, coords, mbar } => {
                    &&& map_id < l.tensor_maps@.len()
                    &&& match (
                        spec_current_rd(th, desc_rd),
                        spec_current_r(th, dst_smem),
                        resolve_mbar_target(l, place, th, mbar),
                    ) {
                        (Ok(desc_addr), Ok(smem_addr), Some(mbar_addr)) => {
                            let m = l.tensor_maps@[map_id as int];
                            let d = buffer_dtype_at(s, m.buf_id as int);
                            let sh = buffer_shape(s, inp, m.buf_id as int);
                            let bytes = tma_box_bytes(d, m.box_dims@, m.elem_strides@);
                            let cvals = Seq::new(
                                coords@.len(),
                                |k: int| tma_signed_coord(spec_current_r(th, coords@[k])->Ok_0),
                            );
                            &&& tma_param_holds_map(l, ctx, map_id, desc_addr)
                            &&& readable_buffer(s, m.buf_id as int)
                            &&& (forall|k: int|
                                0 <= k < coords@.len() ==> spec_current_r(
                                    th,
                                    #[trigger] coords@[k],
                                ) is Ok)
                            &&& (!m.oob_zero ==> tma_box_in_bounds(
                                sh,
                                cvals,
                                m.box_dims@,
                                m.elem_strides@,
                            ))
                            &&& smem_span_bound(l, place, smem_addr, bytes)
                            &&& smem_addr % (tma_swizzle_align(m.swizzle) as int) == 0
                            &&& smem_free_of_pending_loads(pre.pending_loads, smem_addr, bytes)
                            &&& smem_free_of_unread_stores(pre.pending_stores, smem_addr, bytes)
                            &&& smem_free_of_pending_wgmma(pre.pending_wgmmas, smem_addr, bytes)
                            &&& (forall|a: int|
                                smem_addr <= a < smem_addr + bytes
                                    ==> #[trigger] smem_byte_writable(
                                    pre.vclock[t],
                                    pre.tma_acquired[t],
                                    pre,
                                    a,
                                    true,
                                ))
                            &&& barrier_visible_to(pre, t, mbar_addr)
                            &&& post == (CtaState {
                                threads: pre.threads.update(t, spec_with_pc(th, th.pc + 1)),
                                pending_loads: pre.pending_loads.push(
                                    PendingTmaLoad {
                                        issuer: t as nat,
                                        issue_pc: th.pc,
                                        map_id,
                                        smem_addr,
                                        total_bytes: bytes,
                                        remaining_bytes: bytes,
                                        mbar_addr,
                                        generation: pre.barriers[mbar_addr].generation,
                                        coords: cvals,
                                    },
                                ),
                                wgmma_unfenced_r: mark_unfenced_r(pre.wgmma_unfenced_r, t, inst),
                                ..pre
                            })
                        },
                        _ => false,
                    }
                },
                KernelInst::TmaStoreS2G { map_id, desc_rd, coords, src_smem } => {
                    &&& map_id < l.tensor_maps@.len()
                    &&& match (spec_current_rd(th, desc_rd), spec_current_r(th, src_smem)) {
                        (Ok(desc_addr), Ok(smem_addr)) => {
                            let m = l.tensor_maps@[map_id as int];
                            let d = buffer_dtype_at(s, m.buf_id as int);
                            let w = element::width(d);
                            let sh = buffer_shape(s, inp, m.buf_id as int);
                            let elems = tma_box_elements(m.box_dims@, m.elem_strides@);
                            let bytes = tma_box_bytes(d, m.box_dims@, m.elem_strides@);
                            let cvals = Seq::new(
                                coords@.len(),
                                |k: int| tma_signed_coord(spec_current_r(th, coords@[k])->Ok_0),
                            );
                            &&& tma_param_holds_map(l, ctx, map_id, desc_addr)
                            &&& (forall|k: int|
                                0 <= k < coords@.len() ==> spec_current_r(
                                    th,
                                    #[trigger] coords@[k],
                                ) is Ok)
                            &&& tma_box_in_bounds(sh, cvals, m.box_dims@, m.elem_strides@)
                            &&& (forall|idx: int|
                                0 <= idx < elems ==> !protected_location(
                                    s,
                                    m.buf_id as int,
                                    #[trigger] tma_global_pos(
                                        m.box_dims@,
                                        m.elem_strides@,
                                        cvals,
                                        idx,
                                    ),
                                ))
                            &&& smem_span_bound(l, place, smem_addr, bytes)
                            &&& smem_addr % (tma_swizzle_align(m.swizzle) as int) == 0
                            &&& smem_free_of_pending_loads(pre.pending_loads, smem_addr, bytes)
                            &&& (forall|a: int|
                                smem_addr <= a < smem_addr + bytes
                                    ==> #[trigger] smem_byte_readable(
                                    pre.vclock[t],
                                    pre.tma_acquired[t],
                                    pre,
                                    a,
                                    true,
                                ))
                            &&& (forall|k: int|
                                0 <= k < elems ==> {
                                    let phys = #[trigger] tma_swizzle_addr(
                                        smem_addr + k * (w as int),
                                        m.swizzle,
                                    );
                                    smem_addr <= phys && phys + w <= smem_addr + bytes
                                        && smem_ideal_typed(d, pre.smem_ideal, phys) is Some
                                })
                            &&& post == (CtaState {
                                threads: pre.threads.update(t, spec_with_pc(th, th.pc + 1)),
                                pending_stores: pre.pending_stores.push(
                                    PendingTmaStore {
                                        issuer: t as nat,
                                        issue_pc: th.pc,
                                        map_id,
                                        smem_addr,
                                        total_bytes: bytes,
                                        coords: cvals,
                                        group_id: None,
                                        smem_read_done: false,
                                        snapshot_bytes: Seq::empty(),
                                        snapshot_ideals: Seq::empty(),
                                    },
                                ),
                                wgmma_unfenced_r: mark_unfenced_r(pre.wgmma_unfenced_r, t, inst),
                                ..pre
                            })
                        },
                        _ => false,
                    }
                },
                KernelInst::BulkCommitGroup => {
                    let gid = spec_thread_bulk_group(pre.next_bulk_group, t as nat);
                    post == (CtaState {
                        threads: pre.threads.update(t, spec_with_pc(th, th.pc + 1)),
                        pending_stores: spec_bulk_commit_stores(pre.pending_stores, t as nat, gid),
                        next_bulk_group: pre.next_bulk_group.insert(t as nat, gid + 1),
                        ..pre
                    })
                },
                KernelInst::BulkWaitGroup { max_pending, read_only } => {
                    max_pending <= 7 && bulk_wait_ready(
                        pre.pending_stores,
                        t as nat,
                        spec_thread_bulk_group(pre.next_bulk_group, t as nat),
                        max_pending,
                        read_only,
                    ) && post == (CtaState {
                        threads: pre.threads.update(t, spec_with_pc(th, th.pc + 1)),
                        vclock: pre.vclock.update(t, vclock_tick(pre.vclock[t], t)),
                        ..pre
                    })
                },
                _ => false,
            },
            _ => false,
        })
    }
}

/// One valid architectural transition of `CtaState` fetching actual lines of
/// `kernel_lines(p)` or servicing an in-flight asynchronous TMA transfer.
#[verifier::opaque]
pub open spec fn cta_step(
    s: &OpSpec,
    l: &CoreLaunch,
    inp: &InputState,
    svc: AsyncService,
    c: int,
    place: Placement,
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    pre: CtaState,
    post: CtaState,
) -> bool {
    let n = contexts.len();
    &&& cta_state_shapes(pre, n)
    &&& cta_state_shapes(post, n)
    &&& (
    // (a) Single-thread instruction (`spec_step`, `SmemBase`, `LoadParamTensorMap`,
    //     `CvtRnBf16x2F32`, fences, `mbarrier`, TMA issue/commit/wait)
    (exists|t: int|
        0 <= t < n && #[trigger] cta_step_single_thread(
            s,
            l,
            inp,
            place,
            lines,
            contexts,
            pre,
            post,
            t,
        ))
    // (b) CTA barrier rendezvous (`BarSync`) requiring unanimous CTA participation
    //     and matching controlling-branch history
     || (exists|pc: nat|
        pc < lines.len() && (#[trigger] lines[pc as int]) == (FlatPtxLine::Inst {
            inst: KernelInst::BarSync,
        }) && (forall|t: int|
            0 <= t < n ==> (#[trigger] pre.threads[t]).pc == pc && pre.bar_epoch[t]
                == pre.bar_epoch[0] && pre.block_branch_history[t] == pre.block_branch_history[0])
            && {
            let merged_vc = vclock_join_range(pre.vclock, 0, n as int, n);
            let merged_acq = tma_acq_join_range(pre.tma_acquired, 0, n as int);
            post == (CtaState {
                threads: Seq::new(n, |t: int| spec_with_pc(pre.threads[t], pc + 1)),
                vclock: Seq::new(n, |t: int| vclock_tick(merged_vc, t)),
                tma_acquired: Seq::new(n, |_: int| merged_acq),
                bar_epoch: Seq::new(n, |t: int| pre.bar_epoch[t] + 1),
                ..pre
            })
        })
    // (c) Asynchronous TMA G2S byte-credit service chunk (arbitrary positive split)
     || (exists|idx: int, chunk: u32, reads: Seq<MemoryEvent>| #[trigger]
        cta_step_tma_service(
            s,
            l,
            inp,
            contexts,
            pre,
            post,
            idx,
            chunk,
            reads,
        ))
    // (d) Asynchronous TMA S2G Phase 1 shared-memory snapshot
     || (exists|idx: int, snap_b: Seq<Seq<int>>, snap_i: Seq<Cut>| #[trigger]
        cta_step_tma_store_read(
            s,
            l,
            pre,
            post,
            idx,
            snap_b,
            snap_i,
        ))
    // (e) Asynchronous TMA S2G Phase 2 committed store retirement to global memory
     || (exists|idx: int, written: Seq<MemoryEvent>| #[trigger]
        cta_step_tma_retire(
            s,
            l,
            inp,
            contexts,
            pre,
            post,
            idx,
            written,
        ))
    // (f) Full-warp collectives (`ShflSyncBflyF32`, `LdMatrixX4B16`, `StMatrixX4B16`, `MmaSyncBf16M16N8K16`)
     || (exists|g: int, pc: nat| #[trigger]
        cta_step_warp(
            l,
            svc,
            c,
            place,
            lines,
            contexts,
            pre,
            post,
            g,
            pc,
        ))
    // (g) Warpgroup collectives (`Wgmma*`, `SetMaxNReg`)
     || (exists|g: int, pc: nat| #[trigger]
        cta_step_warpgroup(l, svc, c, place, lines, pre, post, g, pc)))
}

/// Any finite reachable execution prefix of one CTA starting from `cta_initial`.
#[verifier::opaque]
pub open spec fn cta_prefix(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    inp: &InputState,
    svc: AsyncService,
    c: int,
    contexts: Seq<ThreadContext>,
    mem: Map<int, int>,
    states: Seq<CtaState>,
) -> bool {
    let lines = kernel_lines(p);
    let place = (svc.placements)(c);
    &&& states.len() >= 1
    &&& states[0] == cta_initial(p, mem, contexts.len())
    &&& forall|k: int|
        0 <= k && k + 1 < states.len() ==> cta_step(
            s,
            l,
            inp,
            svc,
            c,
            place,
            lines,
            contexts,
            #[trigger] states[k],
            states[k + 1],
        )
}

/// Safety obligation at every reachable state of every reachable prefix:
/// every poised non-waiting thread, converged warp collective, converged
/// warpgroup collective, and converged `BarSync` must be free of faults,
/// races, visibility errors, register/smem hazards, and branch divergence.
#[verifier::opaque]
pub open spec fn cta_state_safe(
    s: &OpSpec,
    l: &CoreLaunch,
    inp: &InputState,
    svc: AsyncService,
    c: int,
    place: Placement,
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    st: CtaState,
) -> bool {
    let n = contexts.len();
    &&& cta_state_shapes(st, n)
    &&& (forall|t: int|
        0 <= t < n ==> {
            let th = #[trigger] st.threads[t];
            &&& th.pc < lines.len()
            &&& spec_state_well_formed(th)
            &&& match lines[th.pc as int] {
                FlatPtxLine::Ret => true,
                line if line_in_scope(line, CollectiveScope::Block) || line_in_scope(
                    line,
                    CollectiveScope::Warp,
                ) || line_in_scope(line, CollectiveScope::Warpgroup) => true,
                FlatPtxLine::Inst { inst: KernelInst::BulkWaitGroup { max_pending, .. } } => {
                    max_pending <= 7
                },
                _ => exists|next: CtaState| #[trigger]
                    cta_step_single_thread(s, l, inp, place, lines, contexts, st, next, t),
            }
        })
    &&& (forall|g: int|
        0 <= g && 32 * g + 32 <= n ==> {
            let pc = (#[trigger] st.threads[32 * g]).pc;
            (pc < lines.len() && line_in_scope(lines[pc as int], CollectiveScope::Warp) && (forall|
                lane: int,
            |
                0 <= lane < 32 ==> (#[trigger] st.threads[32 * g + lane]).pc == pc)) ==> exists|
                next: CtaState,
            | #[trigger]
                cta_step_warp(l, svc, c, place, lines, contexts, st, next, g, pc)
        })
    &&& (forall|g: int|
        0 <= g && 128 * g + 128 <= n ==> {
            let pc = (#[trigger] st.threads[128 * g]).pc;
            (pc < lines.len() && line_in_scope(lines[pc as int], CollectiveScope::Warpgroup) && (
            forall|t: int| 0 <= t < 128 ==> (#[trigger] st.threads[128 * g + t]).pc == pc)) ==> ((
            exists|next: CtaState| #[trigger]
                cta_step_warpgroup(l, svc, c, place, lines, st, next, g, pc))
                || spec_setmaxnreg_inc_wait_safe(l, lines, st, n, g, pc))
        })
    &&& (n > 0 ==> {
        let pc = st.threads[0].pc;
        (pc < lines.len() && lines[pc as int] == (FlatPtxLine::Inst { inst: KernelInst::BarSync })
            && (forall|t: int| 0 <= t < n ==> (#[trigger] st.threads[t]).pc == pc)) ==> forall|
            t: int,
        |
            0 <= t < n ==> (#[trigger] st.bar_epoch[t]) == st.bar_epoch[0]
                && st.block_branch_history[t] == st.block_branch_history[0]
    })
}

pub open spec fn cta_members(l: &CoreLaunch, contexts: Seq<ThreadContext>, c: int) -> Seq<
    ThreadContext,
> {
    let b = block_threads(l) as int;
    contexts.subrange(c * b, c * b + b)
}

pub open spec fn cta_family_traces(
    l: &CoreLaunch,
    inp: &InputState,
    cta_runs: Seq<Seq<CtaState>>,
) -> Seq<Seq<MemoryEvent>> {
    let b = block_threads(l) as int;
    Seq::new(grid_threads(l, inp), |t: int| cta_runs[t / b].last().events[t % b])
}

pub open spec fn cta_global_ideal_unique(cta_runs: Seq<Seq<CtaState>>) -> bool {
    forall|c1: int, c2: int, a: int|
        #![trigger cta_runs[c1].last().global_ideal.dom().contains(a), cta_runs[c2].last().global_ideal.dom().contains(a)]
        0 <= c1 < cta_runs.len() && 0 <= c2 < cta_runs.len() && c1 != c2 ==> !(
        cta_runs[c1].last().global_ideal.dom().contains(a)
            && cta_runs[c2].last().global_ideal.dom().contains(a))
}

pub open spec fn merged_cta_global_ideal(cta_runs: Seq<Seq<CtaState>>) -> Map<int, Cut>
    decreases cta_runs.len(),
{
    if cta_runs.len() == 0 {
        Map::empty()
    } else {
        merged_cta_global_ideal(cta_runs.drop_last()).union_prefer_right(
            cta_runs.last().last().global_ideal,
        )
    }
}

/// One family of reachable terminal CTA traces across every CTA in the grid.
#[verifier::opaque]
pub open spec fn cta_terminal_family(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    inp: &InputState,
    contexts: Seq<ThreadContext>,
    mem: Map<int, int>,
    svc: AsyncService,
    cta_runs: Seq<Seq<CtaState>>,
) -> bool {
    let lines = kernel_lines(p);
    let ctas = grid_ctas(l, inp);
    &&& contexts.len() == grid_threads(l, inp) > 0
    &&& block_threads(l) % 32 == 0
    &&& cta_runs.len() == ctas
    &&& forall|c: int|
        0 <= c < ctas ==> {
            let run = #[trigger] cta_runs[c];
            &&& cta_prefix(s, p, l, inp, svc, c, cta_members(l, contexts, c), mem, run)
            &&& cta_terminal(lines, run.last())
        }
}

/// One finite CTA execution continuation from `start` reaching a terminal state.
pub open spec fn cta_extension(
    s: &OpSpec,
    l: &CoreLaunch,
    inp: &InputState,
    svc: AsyncService,
    c: int,
    place: Placement,
    lines: Seq<FlatPtxLine>,
    members: Seq<ThreadContext>,
    start: CtaState,
    ext: Seq<CtaState>,
) -> bool {
    &&& ext.len() >= 1
    &&& ext[0] == start
    &&& cta_terminal(lines, ext.last())
    &&& forall|k: int|
        0 <= k && k + 1 < ext.len() ==> cta_step(
            s,
            l,
            inp,
            svc,
            c,
            place,
            lines,
            members,
            #[trigger] ext[k],
            ext[k + 1],
        )
}

/// Universal CTA execution obligation under one configured `AsyncService`:
/// (1) every reachable prefix is safe and admits a finite terminal continuation
///     (ruling out races, hazards, divergence, deadlocks, and vacuity);
/// (2) every reachable terminal CTA family is conflict-free, within permitted
///     accesses, covers all outputs, and satisfies exact/tolerance obligations
///     for every valid global memory completion.
#[verifier::opaque]
pub open spec fn cta_service_execution(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    inp: &InputState,
    contexts: Seq<ThreadContext>,
    mem: Map<int, int>,
    svc: AsyncService,
) -> bool {
    let lines = kernel_lines(p);
    let init = spec_initial_state_for_program(p, mem);
    let ctas = grid_ctas(l, inp);
    &&& contexts.len() == grid_threads(l, inp) > 0
    &&& block_threads(l) % 32 == 0
    &&& forall|c: int, run: Seq<CtaState>|
        0 <= c < ctas && #[trigger] cta_prefix(
            s,
            p,
            l,
            inp,
            svc,
            c,
            cta_members(l, contexts, c),
            mem,
            run,
        ) ==> {
            let place = (svc.placements)(c);
            let members = cta_members(l, contexts, c);
            &&& cta_state_safe(s, l, inp, svc, c, place, lines, members, run.last())
            &&& exists|ext: Seq<CtaState>| #[trigger]
                cta_extension(s, l, inp, svc, c, place, lines, members, run.last(), ext)
        }
    &&& forall|cta_runs: Seq<Seq<CtaState>>| #[trigger]
        cta_terminal_family(s, p, l, inp, contexts, mem, svc, cta_runs) ==> {
            let traces = cta_family_traces(l, inp, cta_runs);
            let words = merged_cta_global_ideal(cta_runs);
            &&& conflict_free(traces)
            &&& grid_event_data(traces)
            &&& cta_global_ideal_unique(cta_runs)
            &&& (forall|t: int|
                0 <= t < traces.len() ==> accesses_allowed(
                    s,
                    inp,
                    contexts[t],
                    #[trigger] traces[t],
                ))
            &&& store_coverage(s, inp, contexts[0], grid_events(traces))
            &&& (forall|after: Map<int, int>| #[trigger]
                grid_completion(mem, after, traces) ==> {
                    &&& ideal_image_matches(
                        s,
                        inp,
                        contexts[0],
                        ThreadState { mem: after, ..init },
                        IdealValues { words, ..empty_ideal() },
                    )
                    &&& run_obligations(
                        s,
                        inp,
                        &observation(s, inp, contexts[0], after, traces, Storage::F32),
                    )
                })
        }
}

/// Execution obligation for one binding and joint scalar-choice stream on a
/// generalized launch. Dispatches cleanly by the static program features present.
#[verifier::opaque]
pub open spec fn execution(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    inp: &InputState,
    contexts: Seq<ThreadContext>,
    mem: Map<int, int>,
) -> bool {
    let lines = kernel_lines(p);
    if has_tma_or_mbar_site(lines) || needs_cta(lines) || (has_joint_site(lines) && (l.block[1] > 1
        || l.block[2] > 1)) {
        forall|svc: AsyncService| #[trigger]
            async_service_configured(l, inp, svc) ==> cta_service_execution(
                s,
                p,
                l,
                inp,
                contexts,
                mem,
                svc,
            )
    } else if contexts.len() > 1 && has_joint_site(lines) {
        exists|
            ns: Seq<nat>,
            after: Map<int, int>,
            ends: Seq<rounds::WarpState>,
            words: Map<int, Cut>,
        | #[trigger]
            warp_completed(s, p, inp, contexts, mem, ns, after, ends, words)
    } else {
        exists|ns: Seq<nat>, after: Map<int, int>| grid_return(s, p, inp, contexts, mem, ns, after)
    }
}

/// Summary of a completed generalized execution exposing its global traces and
/// completed memory image for `grid::lemma_observation`.
#[verifier::opaque]
pub open spec fn observed(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    inp: &InputState,
    base: ThreadContext,
    mem: Map<int, int>,
    ns: Seq<nat>,
    after: Map<int, int>,
) -> bool {
    exists|events: Seq<Seq<MemoryEvent>>|
        {
            &&& #[trigger] grid_completion(mem, after, events)
            &&& accesses_allowed(s, inp, base, grid_events(events))
            &&& store_coverage(s, inp, base, grid_events(events))
            &&& run_obligations(s, inp, &observation(s, inp, base, after, events, Storage::F32))
            &&& (p.body@.len() == 0 ==> events.len() == ns.len() && forall|t: int|
                0 <= t < events.len() ==> (#[trigger] events[t]).len() == 0)
        }
}

/// Top-level generalized satisfaction relation covering domain-bounded symbolic
/// dimensions/scalars, dynamic shared memory, and TMA/`mbarrier` tensor maps.
pub open spec fn kernel_satisfies_spec(s: &OpSpec, p: &KernelProgram, l: &CoreLaunch) -> bool {
    &&& spec_valid(s)
    &&& abi_valid(s, p, l)
    &&& program_valid(p, l)
    &&& block_register_budget(p, l)
    &&& forall|inp: InputState| #[trigger] input_valid(s, &inp) ==> grid_geometry(s, l, &inp)
    &&& forall|inp: InputState| #[trigger]
        input_valid(s, &inp) ==> exists|base: ThreadContext, mem: Map<int, int>|
            binding(s, l, &inp, base, mem)
    &&& forall|
        inp: InputState,
        base: ThreadContext,
        mem: Map<int, int>,
        choices: spec_fn(nat, nat) -> int,
    | #[trigger]
        binding(s, l, &inp, base, mem) ==> execution(
            s,
            p,
            l,
            &inp,
            #[trigger] grid_contexts(l, &inp, base, choices),
            mem,
        )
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

/// Effective per-thread register cap for warpgroup `g` (`base` until updated by `setmaxnreg`).
#[verifier::opaque]
pub open spec fn spec_wg_regs(cap: Map<nat, nat>, g: nat, base: nat) -> nat {
    if cap.dom().contains(g) {
        cap[g]
    } else {
        base
    }
}

/// Total CTA 32-bit register allocation across warpgroups `0..n_wgs` (`128` threads per warpgroup).
#[verifier::opaque]
pub open spec fn spec_cta_wg_reg_sum(cap: Map<nat, nat>, n_wgs: nat, base: nat) -> nat
    decreases n_wgs,
{
    if n_wgs == 0 {
        0nat
    } else {
        128 * spec_wg_regs(cap, (n_wgs - 1) as nat, base) + spec_cta_wg_reg_sum(
            cap,
            (n_wgs - 1) as nat,
            base,
        )
    }
}

/// Blocking safety condition for `SetMaxNReg { is_inc: true }` in `cta_state_safe` when
/// another warpgroup has not yet released registers; deadlock freedom remains enforced by
/// `cta_extension` / `cta_step_warpgroup`.
#[verifier::opaque]
pub open spec fn spec_setmaxnreg_inc_wait_safe(
    l: &CoreLaunch,
    lines: Seq<FlatPtxLine>,
    st: CtaState,
    n: nat,
    g: int,
    pc: nat,
) -> bool {
    match lines[pc as int] {
        FlatPtxLine::Inst { inst: KernelInst::SetMaxNReg { regs, is_inc: true } } => {
            &&& l.target_arch.spec_supports_setmaxnreg()
            &&& n % 128 == 0
            &&& 24 <= regs <= 256 && regs % 8 == 0
            &&& l.maxnreg is Some
            &&& !st.wg_reg_cap.dom().contains(g as nat)
            &&& {
                let base = l.maxnreg->Some_0 as nat;
                &&& 24 <= base <= 256 && base % 8 == 0
                &&& regs as nat >= spec_wg_regs(st.wg_reg_cap, g as nat, base)
            }
            &&& (forall|t: int|
                0 <= t < 128 ==> (#[trigger] st.wg_branch_history[128 * g + t])
                    == st.wg_branch_history[128 * g])
        },
        _ => false,
    }
}

/// Next uncommitted bulk-store group ordinal for thread `t` (`0` before its first commit).
#[verifier::opaque]
pub open spec fn spec_thread_bulk_group(m: Map<nat, nat>, t: nat) -> nat {
    if m.dom().contains(t) {
        m[t]
    } else {
        0nat
    }
}

/// Whether thread `t` has causally observed the most recent generic write to shared byte `a`.
#[verifier::opaque]
pub open spec fn spec_smem_write_observed(pre: CtaState, t: int, a: int) -> bool {
    !pre.smem_last_write.dom().contains(a) || {
        let (w, wclk) = pre.smem_last_write[a];
        (w as int) < pre.vclock[t].len() && pre.vclock[t][w as int] >= wclk
    }
}

/// Whether a global memory access `[addr, addr + bytes)` is disjoint from every un-retired
/// asynchronous TMA S2G store's global destination cells.
#[verifier::opaque]
pub open spec fn spec_global_free_of_pending_stores(
    s: &OpSpec,
    l: &CoreLaunch,
    inp: &InputState,
    contexts: Seq<ThreadContext>,
    stores: Seq<PendingTmaStore>,
    addr: int,
    bytes: nat,
) -> bool {
    forall|i: int|
        0 <= i < stores.len() ==> {
            let st = #[trigger] stores[i];
            let m = l.tensor_maps@[st.map_id as int];
            let d = buffer_dtype_at(s, m.buf_id as int);
            let w = element::width(d);
            let elems = tma_box_elements(m.box_dims@, m.elem_strides@);
            forall|k: int|
                0 <= k < elems ==> !spans_overlap(
                    cell_address(
                        s,
                        inp,
                        contexts[st.issuer as int],
                        m.buf_id,
                        #[trigger] tma_global_pos(m.box_dims@, m.elem_strides@, st.coords, k),
                    ),
                    w,
                    addr,
                    bytes,
                )
        }
}

/// Opaque precondition for `SetMaxNReg` inside `cta_step_warpgroup`: enforces architectural
/// bounds, single reallocation per warpgroup, monotonicity, and dynamic CTA pool conservation.
#[verifier::opaque]
pub open spec fn spec_setmaxnreg_pre_ok(
    l: &CoreLaunch,
    pre: CtaState,
    n: nat,
    g: int,
    regs: u32,
    is_inc: bool,
) -> bool {
    let hw = spec_hw_profile(l.target_arch);
    &&& l.target_arch.spec_supports_setmaxnreg()
    &&& n % 128 == 0
    &&& 24 <= regs <= 256 && regs % 8 == 0
    &&& l.maxnreg is Some
    &&& !pre.wg_reg_cap.dom().contains(g as nat)
    &&& {
        let base = l.maxnreg->Some_0 as nat;
        let cur = spec_wg_regs(pre.wg_reg_cap, g as nat, base);
        let next_cap = pre.wg_reg_cap.insert(g as nat, regs as nat);
        let n_wgs = (n / 128) as nat;
        &&& 24 <= base <= 256 && base % 8 == 0
        &&& if is_inc {
            regs as nat >= cur
        } else {
            regs as nat <= cur
        }
        &&& spec_cta_wg_reg_sum(next_cap, n_wgs, base) <= n_wgs * 128 * base
        &&& spec_cta_wg_reg_sum(next_cap, n_wgs, base) <= hw.caps.max_regs_per_cta as nat
    }
}

/// Remaining unpublished generic shared bytes after thread `t` executes `FenceProxyAsyncSharedCta`.
#[verifier::opaque]
pub open spec fn spec_fence_next_unpub(pre: CtaState, t: int) -> Map<int, nat> {
    Map::new(
        pre.smem_unpublished_generic.dom().filter(|a: int| !spec_smem_write_observed(pre, t, a)),
        |a: int| pre.smem_unpublished_generic[a],
    )
}

/// Updated `smem_last_write` stamping publication clock `(t, clk)` onto every byte published
/// by thread `t`'s `FenceProxyAsyncSharedCta`, forcing downstream async-proxy readers on other
/// threads to synchronize after the fence.
#[verifier::opaque]
pub open spec fn spec_fence_next_last_write(pre: CtaState, t: int, clk: nat) -> Map<
    int,
    (nat, nat),
> {
    Map::new(
        pre.smem_last_write.dom().union(
            pre.smem_unpublished_generic.dom().filter(|a: int| spec_smem_write_observed(pre, t, a)),
        ),
        |a: int|
            if pre.smem_unpublished_generic.dom().contains(a) && spec_smem_write_observed(
                pre,
                t,
                a,
            ) {
                (t as nat, clk)
            } else {
                pre.smem_last_write[a]
            },
    )
}

/// Seals only `issuer`'s uncommitted `PendingTmaStore` entries into bulk group `gid`.
#[verifier::opaque]
pub open spec fn spec_bulk_commit_stores(
    stores: Seq<PendingTmaStore>,
    issuer: nat,
    gid: nat,
) -> Seq<PendingTmaStore> {
    Seq::new(
        stores.len(),
        |i: int|
            if stores[i].issuer == issuer && stores[i].group_id is None {
                PendingTmaStore { group_id: Some(gid), ..stores[i] }
            } else {
                stores[i]
            },
    )
}

/// Opaque WGMMA accumulator register-cap floor for `setmaxnreg` programs.
#[verifier::opaque]
pub open spec fn spec_wgmma_reg_cap_ok(
    l: &CoreLaunch,
    lines: Seq<FlatPtxLine>,
    wg_reg_cap: Map<nat, nat>,
    g: nat,
    n_dim: int,
) -> bool {
    has_setmaxnreg(lines) ==> l.maxnreg is Some && spec_wg_regs(
        wg_reg_cap,
        g,
        l.maxnreg->Some_0 as nat,
    ) >= (n_dim / 2) as nat
}

} // verus!
