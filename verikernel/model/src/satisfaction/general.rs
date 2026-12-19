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
    virtual_register_words(p) * block_threads(l) <= spec_hw_profile(
        l.target_arch,
    ).caps.max_regs_per_cta as nat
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
        &&& element::supported(b.dtype)
        &&& 1 <= m.box_dims@.len() <= 5
        &&& m.elem_strides@.len() == m.box_dims@.len()
        &&& m.box_dims@.len() == b.shape@.len()
        &&& forall|k: int|
            0 <= k < m.box_dims@.len() ==> 1 <= #[trigger] m.box_dims@[k] <= 256 && 1
                <= m.elem_strides@[k] <= 8
        &&& 0 < bytes <= 1048575 && bytes % 16 == 0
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
        KernelInst::MbarrierArrive { target }
        | KernelInst::MbarrierWaitParity { target, .. } => mbar_target_declared(l, target),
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
    &&& words <= hw.caps.max_regs_per_thread && words <= hw.caps.max_regs_per_cta
    &&& match l.maxnreg {
        Some(limit) => words <= limit,
        None => true,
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

/// An in-flight TMA shared-to-global transfer awaiting bulk-group retirement.
pub ghost struct PendingTmaStore {
    pub issuer: nat,
    pub issue_pc: nat,
    pub map_id: u32,
    pub smem_addr: int,
    pub total_bytes: nat,
    pub coords: Seq<int>,
    pub group_id: Option<nat>,
}

pub open spec fn spans_overlap(a: int, alen: nat, b: int, blen: nat) -> bool {
    a < b + blen && b < a + alen
}

pub open spec fn smem_free_of_pending(
    loads: Seq<PendingTmaLoad>,
    stores: Seq<PendingTmaStore>,
    addr: int,
    bytes: nat,
) -> bool {
    &&& forall|i: int|
        0 <= i < loads.len() ==> !spans_overlap(
            #[trigger] loads[i].smem_addr,
            loads[i].total_bytes,
            addr,
            bytes,
        )
    &&& forall|i: int|
        0 <= i < stores.len() ==> !spans_overlap(
            #[trigger] stores[i].smem_addr,
            stores[i].total_bytes,
            addr,
            bytes,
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

pub open spec fn smem_ideal_value(
    d: Storage,
    smem: Map<int, int>,
    smem_ideal: Map<int, Cut>,
    a: int,
) -> Cut {
    if smem_ideal.dom().contains(a) {
        smem_ideal[a]
    } else {
        Cut::point(d.decode(element::load(d, smem, a)))
    }
}

/// Resolve one K-major non-swizzled WGMMA descriptor row against a generalized
/// static + dynamic shared placement.
pub open spec fn general_wgmma_row(
    l: &CoreLaunch,
    place: Placement,
    word: int,
    rows: int,
    line: int,
    k: int,
) -> Option<int> {
    if exists|id: u32|
        match #[trigger] placement::general_binding(l, place, id) {
            Some(r) => wgmma_desc::row(word, r, rows, line, k) is Some,
            None => false,
        } {
        let id = choose|id: u32|
            match #[trigger] placement::general_binding(l, place, id) {
                Some(r) => wgmma_desc::row(word, r, rows, line, k) is Some,
                None => false,
            };
        wgmma_desc::row(word, placement::general_binding(l, place, id)->Some_0, rows, line, k)
    } else {
        None
    }
}

pub open spec fn general_wgmma_tile(
    l: &CoreLaunch,
    place: Placement,
    threads: Seq<ThreadState>,
    loads: Seq<PendingTmaLoad>,
    stores: Seq<PendingTmaStore>,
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
                Some(a) => smem_free_of_pending(loads, stores, a, 16) && halves.dom().contains(
                    a + 2 * (k % 8),
                ),
                None => false,
            }
    })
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
/// event, barrier phase, shared byte, collective result, and terminal `Ret`
/// traces back to concrete fetched instructions in `kernel_lines(p)`.
pub ghost struct CtaState {
    pub threads: Seq<ThreadState>,
    pub ideal_regs: Seq<Map<u32, Cut>>,
    pub packed_regs: Seq<Map<(u32, int), Cut>>,
    pub events: Seq<Seq<MemoryEvent>>,
    pub smem: Map<int, int>,
    pub smem_ideal: Map<int, Cut>,
    pub barriers: Map<int, phase::Phase>,
    pub barrier_published: Map<int, bool>,
    pub consumer_cursor: Seq<Map<int, nat>>,
    pub pending_loads: Seq<PendingTmaLoad>,
    pub pending_stores: Seq<PendingTmaStore>,
    pub next_bulk_group: nat,
    pub retired_bulk_groups: nat,
    pub wgmma_history: Seq<Seq<KernelInst>>,
    pub bar_epoch: Seq<nat>,
    pub global_ideal: Map<int, Cut>,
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
        barriers: Map::empty(),
        barrier_published: Map::empty(),
        consumer_cursor: Seq::new(n_threads, |_: int| Map::empty()),
        pending_loads: Seq::empty(),
        pending_stores: Seq::empty(),
        next_bulk_group: 0,
        retired_bulk_groups: 0,
        wgmma_history: Seq::new(n_threads / 128, |_: int| Seq::empty()),
        bar_epoch: Seq::new(n_threads, |_: int| 0nat),
        global_ideal: Map::empty(),
    }
}

pub open spec fn cta_terminal(lines: Seq<FlatPtxLine>, st: CtaState) -> bool {
    &&& st.pending_loads.len() == 0
    &&& st.pending_stores.len() == 0
    &&& st.retired_bulk_groups == st.next_bulk_group
    &&& forall|g: int, i: int|
        0 <= g < st.wgmma_history.len() && #[trigger] wgmma_ret::issued(st.wgmma_history[g], i)
            ==> wgmma_ret::guaranteed(st.wgmma_history[g], i)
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
    ready: bool,
) -> CtaState {
    CtaState {
        threads: pre.threads.update(t, spec_with_pc(spec_set_p(th, pred.id, ready), th.pc + 1)),
        barriers: pre.barriers.insert(addr, phase::Phase { observed: b.observed || ready, ..b }),
        consumer_cursor: pre.consumer_cursor.update(
            t,
            pre.consumer_cursor[t].insert(
                addr,
                if ready {
                    cursor + 1
                } else {
                    cursor
                },
            ),
        ),
        ..pre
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
                &&& post.threads == pre.threads && post.ideal_regs == pre.ideal_regs
                &&& post.packed_regs == pre.packed_regs && post.global_ideal == pre.global_ideal
                &&& post.barriers == pre.barriers.insert(ld.mbar_addr, next_b)
                &&& post.barrier_published == pre.barrier_published
                &&& post.consumer_cursor == pre.consumer_cursor
                &&& post.pending_loads == next_loads
                &&& post.pending_stores == pre.pending_stores
                &&& post.next_bulk_group == pre.next_bulk_group
                &&& post.retired_bulk_groups == pre.retired_bulk_groups
                &&& post.wgmma_history == pre.wgmma_history
                &&& post.bar_epoch == pre.bar_epoch
                &&& if rem > 0 {
                    reads.len() == 0 && post.events == pre.events && post.smem == pre.smem
                        && post.smem_ideal == pre.smem_ideal
                } else {
                    &&& post.events == pre.events.update(
                        ld.issuer as int,
                        pre.events[ld.issuer as int] + reads,
                    )
                    &&& (forall|a: int|
                        !(ld.smem_addr <= a < ld.smem_addr + ld.total_bytes) ==> (
                        #[trigger] post.smem.get(a)) == pre.smem.get(a) && post.smem_ideal.get(a)
                            == pre.smem_ideal.get(a))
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
                                    cell_ideal_value(
                                        s,
                                        inp,
                                        ctx,
                                        src_mem,
                                        pre.global_ideal,
                                        b,
                                        pos,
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
                                &&& post.smem_ideal.get(phys) == Some(Cut::point(0real))
                            }
                        })
                    &&& (forall|ri: int|
                        0 <= ri < reads.len() ==> {
                            let e = #[trigger] reads[ri];
                            !e.is_write && exists|ei: int|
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
        let ctx = contexts[st.issuer as int];
        let elems = tma_box_elements(m.box_dims@, m.elem_strides@);
        &&& st.group_id == Some(pre.retired_bulk_groups)
        &&& written.len() == elems
        &&& (forall|k: int|
            0 <= k < elems ==> {
                let pos = tma_global_pos(m.box_dims@, m.elem_strides@, st.coords, k);
                let phys = tma_swizzle_addr(st.smem_addr + k * (w as int), m.swizzle);
                let ga = cell_address(s, inp, ctx, b, pos);
                &&& st.smem_addr <= phys && phys + w <= st.smem_addr + st.total_bytes
                &&& spec_bytes_initialized(pre.smem, phys, w)
                &&& (#[trigger] written[k]) == (MemoryEvent {
                    step_index: pre.events[st.issuer as int].len() + k as nat,
                    pc: st.issue_pc,
                    is_write: true,
                    addr: ga,
                    width: w,
                    bytes: Seq::new(w, |j: int| pre.smem[phys + j]),
                })
                &&& post.global_ideal.get(ga) == Some(
                    smem_ideal_value(d, pre.smem, pre.smem_ideal, phys),
                )
            })
        &&& (forall|a: int|
            (forall|k: int| 0 <= k < written.len() ==> (#[trigger] written[k]).addr != a) ==> (
            #[trigger] post.global_ideal.get(a)) == pre.global_ideal.get(a))
        &&& post.threads == pre.threads && post.ideal_regs == pre.ideal_regs
        &&& post.packed_regs == pre.packed_regs
        &&& post.events == pre.events.update(
            st.issuer as int,
            pre.events[st.issuer as int] + written,
        )
        &&& post.smem == pre.smem && post.smem_ideal == pre.smem_ideal
        &&& post.barriers == pre.barriers && post.barrier_published == pre.barrier_published
        &&& post.consumer_cursor == pre.consumer_cursor
        &&& post.pending_loads == pre.pending_loads
        &&& post.pending_stores == pre.pending_stores.remove(idx)
        &&& post.next_bulk_group == pre.next_bulk_group
        &&& post.retired_bulk_groups == (if forall|j: int|
            0 <= j < pre.pending_stores.remove(idx).len() ==> (#[trigger] pre.pending_stores.remove(
                idx,
            )[j]).group_id != Some(pre.retired_bulk_groups) {
            pre.retired_bulk_groups + 1
        } else {
            pre.retired_bulk_groups
        })
        &&& post.wgmma_history == pre.wgmma_history
        &&& post.bar_epoch == pre.bar_epoch
    }
}

#[verifier::opaque]
pub open spec fn cta_step_warp(
    l: &CoreLaunch,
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
        &&& (forall|lane: int| 0 <= lane < 32 ==> (#[trigger] w_pre[lane]).pc == pc)
        &&& (forall|t: int|
            0 <= t < n && !(32 * g <= t < 32 * g + 32) ==> (#[trigger] post.threads[t])
                == pre.threads[t] && post.ideal_regs[t] == pre.ideal_regs[t] && post.packed_regs[t]
                == pre.packed_regs[t])
        &&& post.events == pre.events && post.barriers == pre.barriers
        &&& post.barrier_published == pre.barrier_published
        &&& post.consumer_cursor == pre.consumer_cursor
        &&& post.pending_loads == pre.pending_loads && post.pending_stores == pre.pending_stores
        &&& post.next_bulk_group == pre.next_bulk_group
        &&& post.retired_bulk_groups == pre.retired_bulk_groups
        &&& post.wgmma_history == pre.wgmma_history
        &&& post.bar_epoch == pre.bar_epoch && post.global_ideal == pre.global_ideal
        &&& match lines[pc as int] {
            FlatPtxLine::Inst { inst: KernelInst::ShflSyncBflyF32 { .. } } => {
                &&& warp_shfl::shuffle_step(lines, w_pre) == Some(w_post)
                &&& warp_shfl::ideal_shuffle_step(lines, w_pre, w_iv_pre) == Some(w_iv_post)
                &&& post.packed_regs == pre.packed_regs
                &&& post.smem == pre.smem && post.smem_ideal == pre.smem_ideal
            },
            FlatPtxLine::Inst { inst: KernelInst::LdMatrixX4B16 { dst_r4, addr_r, trans } } => {
                let r = warp_mat::rows(w_ws, addr_r);
                let fp = warp_mat::footprint(r);
                &&& (exists|rid: u32|
                    match #[trigger] placement::general_binding(l, place, rid) {
                        Some(range) => warp_mat::valid_rows(range, w_ws, addr_r),
                        None => false,
                    })
                &&& (forall|p: int|
                    0 <= p < 32 ==> smem_free_of_pending(
                        pre.pending_loads,
                        pre.pending_stores,
                        #[trigger] r[p],
                        16,
                    ))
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
                        &&& post.ideal_regs[32 * g + lane] == pre.ideal_regs[32 * g + lane]
                        &&& (forall|i: int, h: int|
                            0 <= i < 4 && 0 <= h < 2 ==> post.packed_regs[32 * g + lane].get(
                                (dst_r4[i].id, h),
                            ) == Some(
                                smem_ideal_value(
                                    Storage::Bf16,
                                    pre.smem,
                                    pre.smem_ideal,
                                    #[trigger] warp_mat::matrix_addr(r, trans, lane, i, h),
                                ),
                            ))
                        &&& (forall|k: (u32, int)|
                            k.0 != dst_r4[0].id && k.0 != dst_r4[1].id && k.0 != dst_r4[2].id && k.0
                                != dst_r4[3].id ==> (#[trigger] post.packed_regs[32 * g + lane].get(
                                k,
                            )) == pre.packed_regs[32 * g + lane].get(k))
                    })
                &&& post.smem == pre.smem && post.smem_ideal == pre.smem_ideal
            },
            FlatPtxLine::Inst { inst: KernelInst::StMatrixX4B16 { addr_r, vals_r4, trans } } => {
                let r = warp_mat::rows(w_ws, addr_r);
                let fp = warp_mat::footprint(r);
                let next_halves = warp_mat::stored(w_ws, halves, r, vals_r4, trans);
                &&& (exists|rid: u32|
                    match #[trigger] placement::general_binding(l, place, rid) {
                        Some(range) => warp_mat::valid_rows(range, w_ws, addr_r),
                        None => false,
                    })
                &&& (forall|p: int|
                    0 <= p < 32 ==> smem_free_of_pending(
                        pre.pending_loads,
                        pre.pending_stores,
                        #[trigger] r[p],
                        16,
                    ))
                &&& warp_mat::disjoint_rows(r) && warp_mat::sources(w_ws, vals_r4)
                &&& (forall|lane: int|
                    0 <= lane < 32 ==> (#[trigger] w_post[lane]) == spec_with_pc(
                        w_pre[lane],
                        pc + 1,
                    ))
                &&& post.ideal_regs == pre.ideal_regs && post.packed_regs == pre.packed_regs
                &&& (forall|a: int| #[trigger]
                    fp.contains(a) ==> post.smem.get(a) == Some((next_halves[a] % 256) as int)
                        && post.smem.get(a + 1) == Some((next_halves[a] / 256) as int))
                &&& (forall|a: int|
                    !fp.contains(a) && !fp.contains(a - 1) ==> (#[trigger] post.smem.get(a))
                        == pre.smem.get(a))
                &&& (forall|lane: int, i: int, h: int|
                    0 <= lane < 32 && 0 <= i < 4 && 0 <= h < 2 ==> {
                        let ma = #[trigger] warp_mat::matrix_addr(r, trans, lane, i, h);
                        &&& pre.packed_regs[32 * g + lane].dom().contains((vals_r4[i].id, h))
                        &&& post.smem_ideal.get(ma) == Some(
                            pre.packed_regs[32 * g + lane][(vals_r4[i].id, h)],
                        )
                    })
                &&& (forall|a: int|
                    !fp.contains(a) ==> (#[trigger] post.smem_ideal.get(a)) == pre.smem_ideal.get(
                        a,
                    ))
            },
            FlatPtxLine::Inst { inst: KernelInst::MmaSyncBf16M16N8K16 { .. } } => {
                let op = lines[pc as int]->Inst_inst;
                &&& crate::warp::mma_step(
                    lines,
                    contexts[32 * g],
                    w_pre,
                    crate::warp::MmaStep::Next(w_post),
                )
                &&& warp_mma::ideal_inputs(op, w_ws, w_packed)
                &&& w_iv_post == warp_mma::ideal_commit(op, w_ws, w_packed)
                &&& post.packed_regs == pre.packed_regs
                &&& post.smem == pre.smem && post.smem_ideal == pre.smem_ideal
            },
            _ => false,
        }
    }
}

#[verifier::opaque]
pub open spec fn cta_step_warpgroup(
    l: &CoreLaunch,
    place: Placement,
    lines: Seq<FlatPtxLine>,
    pre: CtaState,
    post: CtaState,
    g: int,
    pc: nat,
) -> bool {
    let n = pre.threads.len();
    0 <= g && 128 * g + 128 <= n && pc < lines.len() && {
        let wg_pre = pre.threads.subrange(128 * g, 128 * g + 128);
        let wg_post = post.threads.subrange(128 * g, 128 * g + 128);
        let halves = smem_halves(pre.smem);
        &&& (forall|t: int| 0 <= t < 128 ==> (#[trigger] wg_pre[t]).pc == pc)
        &&& (forall|t: int|
            0 <= t < n && !(128 * g <= t < 128 * g + 128) ==> (#[trigger] post.threads[t])
                == pre.threads[t] && post.ideal_regs[t] == pre.ideal_regs[t])
        &&& post.packed_regs == pre.packed_regs
        &&& post.events == pre.events && post.smem == pre.smem
        &&& post.smem_ideal == pre.smem_ideal
        &&& post.barriers == pre.barriers && post.barrier_published == pre.barrier_published
        &&& post.consumer_cursor == pre.consumer_cursor
        &&& post.pending_loads == pre.pending_loads && post.pending_stores == pre.pending_stores
        &&& post.next_bulk_group == pre.next_bulk_group
        &&& post.retired_bulk_groups == pre.retired_bulk_groups
        &&& post.bar_epoch == pre.bar_epoch && post.global_ideal == pre.global_ideal
        &&& match lines[pc as int] {
            FlatPtxLine::Inst { inst } if inst is WgmmaFence || inst is WgmmaCommitGroup
                || inst is WgmmaWaitGroup => {
                &&& wgmma_qualified(inst)
                &&& (forall|t: int|
                    0 <= t < 128 ==> (#[trigger] wg_post[t]) == spec_with_pc(wg_pre[t], pc + 1))
                &&& post.ideal_regs == pre.ideal_regs
                &&& post.wgmma_history == pre.wgmma_history.update(
                    g,
                    pre.wgmma_history[g].push(inst),
                )
            },
            FlatPtxLine::Inst { inst: KernelInst::SetMaxNReg { regs, .. } } => {
                &&& l.target_arch.spec_supports_setmaxnreg()
                &&& 24 <= regs <= 256 && regs % 8 == 0
                &&& (forall|t: int|
                    0 <= t < 128 ==> (#[trigger] wg_post[t]) == spec_with_pc(wg_pre[t], pc + 1))
                &&& post.ideal_regs == pre.ideal_regs
                &&& post.wgmma_history == pre.wgmma_history
            },
            FlatPtxLine::Inst { inst } if wgmma_ret::issue(inst) => {
                let n_dim = match inst {
                    KernelInst::WgmmaMmaAsyncSsBf16 { n_dim, .. }
                    | KernelInst::WgmmaMmaAsyncRsBf16 { n_dim, .. } => n_dim as int,
                    _ => 0,
                };
                let d_regs = match inst {
                    KernelInst::WgmmaMmaAsyncSsBf16 { d_regs, .. }
                    | KernelInst::WgmmaMmaAsyncRsBf16 { d_regs, .. } => d_regs@,
                    _ => Seq::empty(),
                };
                let scale_d = match inst {
                    KernelInst::WgmmaMmaAsyncSsBf16 { scale_d, .. }
                    | KernelInst::WgmmaMmaAsyncRsBf16 { scale_d, .. } => scale_d,
                    _ => false,
                };
                let desc_b = match inst {
                    KernelInst::WgmmaMmaAsyncSsBf16 { desc_b, .. }
                    | KernelInst::WgmmaMmaAsyncRsBf16 { desc_b, .. } => desc_b,
                    _ => Reg64 { id: 0 },
                };
                let wb = spec_current_rd(wg_pre[0], desc_b)->Ok_0;
                &&& l.target_arch.spec_supports_wgmma()
                &&& wgmma_qualified(inst)
                &&& spec_wgmma_bf16_width(n_dim)
                &&& d_regs.len() == n_dim / 2
                &&& (forall|i: int, j: int|
                    0 <= i < j < d_regs.len() ==> (#[trigger] d_regs[i]).id != (
                    #[trigger] d_regs[j]).id)
                &&& (forall|t: int, i: int|
                    #![trigger wg_pre[t], d_regs[i]]
                    0 <= t < 128 && 0 <= i < d_regs.len() ==> d_regs[i].id < wg_pre[t].f.len())
                &&& match inst {
                    KernelInst::WgmmaMmaAsyncSsBf16 { desc_a, trans_a, trans_b, .. } => {
                        !trans_a && !trans_b && general_wgmma_tile(
                            l,
                            place,
                            wg_pre,
                            pre.pending_loads,
                            pre.pending_stores,
                            halves,
                            desc_a,
                            64,
                        )
                    },
                    KernelInst::WgmmaMmaAsyncRsBf16 { a_r4, trans_b, .. } => {
                        !trans_b && (forall|t: int, j: int|
                            #![trigger wg_pre[t], a_r4[j]]
                            0 <= t < 128 && 0 <= j < 4 ==> spec_current_r(wg_pre[t], a_r4[j]) is Ok
                                && warp_mma::packed_pair(pre.packed_regs[128 * g + t], a_r4[j].id))
                    },
                    _ => false,
                }
                &&& general_wgmma_tile(
                    l,
                    place,
                    wg_pre,
                    pre.pending_loads,
                    pre.pending_stores,
                    halves,
                    desc_b,
                    n_dim,
                )
                &&& (forall|t: int|
                    0 <= t < 128 ==> {
                        let s0 = #[trigger] wg_pre[t];
                        let s1 = wg_post[t];
                        &&& s1.pc == pc + 1 && s1.r == s0.r && s1.rd == s0.rd && s1.h == s0.h
                        &&& s1.p == s0.p && s1.mem == s0.mem
                        &&& s1.scalar_ordinal == s0.scalar_ordinal
                        &&& s1.f.len() == s0.f.len()
                        &&& (forall|id: int|
                            0 <= id < s0.f.len() && (forall|i: int|
                                0 <= i < d_regs.len() ==> (#[trigger] d_regs[i]).id != id) ==> (
                            #[trigger] s1.f[id]) == s0.f[id])
                        &&& (forall|id: u32|
                            (forall|i: int|
                                0 <= i < d_regs.len() ==> (#[trigger] d_regs[i]).id != id) ==> (
                            #[trigger] post.ideal_regs[128 * g + t].get(id)) == pre.ideal_regs[128
                                * g + t].get(id))
                    })
                &&& (forall|row: int, col: int|
                    0 <= row < 64 && 0 <= col < n_dim ==> {
                        let (t, i) = #[trigger] wg::d_slot(row, col);
                        let d_reg = d_regs[i];
                        let pre_iv = IdealValues {
                            regs: pre.ideal_regs[128 * g + t],
                            words: pre.global_ideal,
                        };
                        let a_seq = Seq::new(
                            16,
                            |k: int|
                                match inst {
                                    KernelInst::WgmmaMmaAsyncSsBf16 { desc_a, .. } => {
                                        let wa = spec_current_rd(wg_pre[0], desc_a)->Ok_0;
                                        halves[general_wgmma_half_addr(l, place, wa, 64, row, k)]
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
                            |k: int| halves[general_wgmma_half_addr(l, place, wb, n_dim, col, k)],
                        );
                        let c_bits = if scale_d {
                            spec_current_f(wg_pre[t], d_reg)->Ok_0 as u32
                        } else {
                            0u32
                        };
                        let c_ideal = if scale_d {
                            ideal_reg(wg_pre[t], pre_iv, d_reg)->Some_0
                        } else {
                            Cut::point(0real)
                        };
                        let dot_ideal = c_ideal.add(
                            quantity::sum_cuts(
                                16,
                                |k: int|
                                    {
                                        let ak = match inst {
                                            KernelInst::WgmmaMmaAsyncSsBf16 { desc_a, .. } => {
                                                let wa = spec_current_rd(wg_pre[0], desc_a)->Ok_0;
                                                smem_ideal_value(
                                                    Storage::Bf16,
                                                    pre.smem,
                                                    pre.smem_ideal,
                                                    general_wgmma_half_addr(
                                                        l,
                                                        place,
                                                        wa,
                                                        64,
                                                        row,
                                                        k,
                                                    ),
                                                )
                                            },
                                            KernelInst::WgmmaMmaAsyncRsBf16 { a_r4, .. } => {
                                                let (u, j, h) = wg::a_slot(row, k);
                                                pre.packed_regs[128 * g + u][(a_r4[j].id, h)]
                                            },
                                            _ => Cut::point(0real),
                                        };
                                        let bk = smem_ideal_value(
                                            Storage::Bf16,
                                            pre.smem,
                                            pre.smem_ideal,
                                            general_wgmma_half_addr(l, place, wb, n_dim, col, k),
                                        );
                                        ak.mul(bk)
                                    },
                            ),
                        );
                        &&& (scale_d ==> spec_current_f(wg_pre[t], d_reg) is Ok && ideal_reg(
                            wg_pre[t],
                            pre_iv,
                            d_reg,
                        ) is Some)
                        &&& spec_current_f(wg_post[t], d_reg) matches Ok(out_word) && (Bf16Dot {
                            a: a_seq,
                            b: b_seq,
                            c: c_bits,
                        }).permits(l.target_arch, out_word as u32)
                        &&& post.ideal_regs[128 * g + t].get(d_reg.id) == Some(dot_ideal)
                    })
                &&& post.wgmma_history == pre.wgmma_history.update(
                    g,
                    pre.wgmma_history[g].push(inst),
                )
            },
            _ => false,
        }
    }
}

/// One valid architectural transition of `CtaState` fetching actual lines of
/// `kernel_lines(p)` or servicing a positive chunk of an outstanding TMA transfer.
#[verifier::opaque]
pub open spec fn cta_step(
    s: &OpSpec,
    l: &CoreLaunch,
    inp: &InputState,
    place: Placement,
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    pre: CtaState,
    post: CtaState,
) -> bool {
    let n = contexts.len();
    &&& pre.threads.len() == n && post.threads.len() == n
    &&& pre.ideal_regs.len() == n && post.ideal_regs.len() == n
    &&& pre.packed_regs.len() == n && post.packed_regs.len() == n
    &&& pre.events.len() == n && post.events.len() == n
    &&& pre.consumer_cursor.len() == n && post.consumer_cursor.len() == n
    &&& pre.wgmma_history.len() == n / 128 && post.wgmma_history.len() == n / 128
    &&& pre.bar_epoch.len() == n && post.bar_epoch.len() == n
    &&& (
    // (a) Ordinary single-thread instruction (`operational::spec_step`)
    (exists|t: int|
        0 <= t < n && {
            let th = #[trigger] pre.threads[t];
            let ctx = contexts[t];
            let step_idx = pre.events[t].len();
            match spec_step(lines, ctx, th) {
                StepOutcome::Next(next_th) => {
                    let ev = spec_step_mem_event(lines, ctx, th, step_idx);
                    let next_ev = match ev {
                        Some(e) => pre.events[t].push(e),
                        None => pre.events[t],
                    };
                    let pre_ideal = IdealValues {
                        regs: pre.ideal_regs[t],
                        words: pre.global_ideal,
                    };
                    let next_ideal = match lines[th.pc as int] {
                        FlatPtxLine::Inst { inst } => ideal_transfer(inst, th, pre_ideal),
                        _ => Some(pre_ideal),
                    };
                    match next_ideal {
                        Some(v) => post == (CtaState {
                            threads: pre.threads.update(t, next_th),
                            ideal_regs: pre.ideal_regs.update(t, v.regs),
                            events: pre.events.update(t, next_ev),
                            global_ideal: v.words,
                            ..pre
                        }),
                        None => false,
                    }
                },
                _ => false,
            }
        })
    // (b) Shared symbol address (`SmemBase`), TensorMap parameter (`LoadParamTensorMap`),
    //     or packed BF16 conversion (`CvtRnBf16x2F32`)
     || (exists|t: int|
        0 <= t < n && {
            let th = #[trigger] pre.threads[t];
            th.pc < lines.len() && match lines[th.pc as int] {
                FlatPtxLine::Inst {
                    inst: KernelInst::SmemBase { dst_r, region_id },
                } => match placement::general_binding(l, place, region_id) {
                    Some(r) => dst_r.id < th.r.len() && post == (CtaState {
                        threads: pre.threads.update(
                            t,
                            spec_with_pc(spec_set_r(th, dst_r.id, r.base as int), th.pc + 1),
                        ),
                        ..pre
                    }),
                    None => false,
                },
                FlatPtxLine::Inst { inst: KernelInst::LoadParamTensorMap { dst_rd, param_id } } => {
                    contexts[t].params_u64.dom().contains(param_id) && dst_rd.id < th.rd.len()
                        && post == (CtaState {
                        threads: pre.threads.update(
                            t,
                            spec_with_pc(
                                spec_set_rd(th, dst_rd.id, contexts[t].params_u64[param_id] as int),
                                th.pc + 1,
                            ),
                        ),
                        ..pre
                    })
                },
                FlatPtxLine::Inst { inst: KernelInst::CvtRnBf16x2F32 { dst_r, hi_f, lo_f } } => {
                    let pre_iv = IdealValues { regs: pre.ideal_regs[t], words: pre.global_ideal };
                    match (
                        spec_current_f(th, hi_f),
                        spec_current_f(th, lo_f),
                        ideal_reg(th, pre_iv, hi_f),
                        ideal_reg(th, pre_iv, lo_f),
                    ) {
                        (Ok(hi_b), Ok(lo_b), Some(hi_c), Some(lo_c)) if dst_r.id < th.r.len() => {
                            exists|word: int| #[trigger]
                                hw_scalar::cvt_rn_bf16x2_f32(
                                    contexts[t].target_arch,
                                    hi_b,
                                    lo_b,
                                ).allows(word) && post == (CtaState {
                                    threads: pre.threads.update(
                                        t,
                                        spec_with_pc(spec_set_r(th, dst_r.id, word), th.pc + 1),
                                    ),
                                    packed_regs: pre.packed_regs.update(
                                        t,
                                        pre.packed_regs[t].insert((dst_r.id, 0int), lo_c).insert(
                                            (dst_r.id, 1int),
                                            hi_c,
                                        ),
                                    ),
                                    ..pre
                                })
                        },
                        _ => false,
                    }
                },
                _ => false,
            }
        })
    // (c) CTA barrier rendezvous (`BarSync`) requiring unanimous CTA participation at one PC
     || (exists|pc: nat|
        pc < lines.len() && lines[pc as int] == (FlatPtxLine::Inst { inst: KernelInst::BarSync })
            && (forall|t: int|
            0 <= t < n ==> (#[trigger] pre.threads[t]).pc == pc && pre.bar_epoch[t]
                == pre.bar_epoch[0]) && post == (CtaState {
            threads: Seq::new(n, |t: int| spec_with_pc(pre.threads[t], pc + 1)),
            bar_epoch: Seq::new(n, |t: int| pre.bar_epoch[t] + 1),
            ..pre
        }))
    // (d) Proxy async / init-release fences publishing initialized barriers & shared writes
     || (exists|t: int|
        0 <= t < n && {
            let th = #[trigger] pre.threads[t];
            th.pc < lines.len() && match lines[th.pc as int] {
                FlatPtxLine::Inst {
                    inst: KernelInst::FenceProxyAsyncSharedCta
                    | KernelInst::FenceMbarrierInitReleaseCluster,
                } => post == (CtaState {
                    threads: pre.threads.update(t, spec_with_pc(th, th.pc + 1)),
                    barrier_published: Map::new(pre.barriers.dom(), |_: int| true),
                    ..pre
                }),
                _ => false,
            }
        })
    // (e) `mbarrier` lifecycle (`MbarrierInit`, `MbarrierArrive`, `MbarrierArriveExpectTx`, `MbarrierWaitParity`)
     || (exists|t: int|
        0 <= t < n && {
            let th = #[trigger] pre.threads[t];
            th.pc < lines.len() && match lines[th.pc as int] {
                FlatPtxLine::Inst {
                    inst: KernelInst::MbarrierInit { target, expected_arrivals },
                } => match resolve_mbar_target(l, place, th, target) {
                    Some(addr) => 0 < expected_arrivals <= 1048575 && !pre.barriers.dom().contains(
                        addr,
                    ) && post == (CtaState {
                        threads: pre.threads.update(t, spec_with_pc(th, th.pc + 1)),
                        barriers: pre.barriers.insert(
                            addr,
                            phase::start(addr, expected_arrivals as nat),
                        ),
                        barrier_published: pre.barrier_published.insert(addr, false),
                        ..pre
                    }),
                    None => false,
                },
                FlatPtxLine::Inst {
                    inst: KernelInst::MbarrierArrive { target },
                } => match resolve_mbar_target(l, place, th, target) {
                    Some(addr) if pre.barriers.dom().contains(addr) => match phase::change(
                        pre.barriers[addr],
                        phase::Change::Arrive(0),
                    ) {
                        Some(next_b) => post == (CtaState {
                            threads: pre.threads.update(t, spec_with_pc(th, th.pc + 1)),
                            barriers: pre.barriers.insert(addr, next_b),
                            ..pre
                        }),
                        None => false,
                    },
                    _ => false,
                },
                FlatPtxLine::Inst {
                    inst: KernelInst::MbarrierArriveExpectTx { target, tx_bytes },
                } => match resolve_mbar_target(l, place, th, target) {
                    Some(addr) if pre.barriers.dom().contains(addr) && tx_bytes
                        <= 1048575 => match phase::change(
                        pre.barriers[addr],
                        phase::Change::Arrive(tx_bytes),
                    ) {
                        Some(next_b) => post == (CtaState {
                            threads: pre.threads.update(t, spec_with_pc(th, th.pc + 1)),
                            barriers: pre.barriers.insert(addr, next_b),
                            ..pre
                        }),
                        None => false,
                    },
                    _ => false,
                },
                FlatPtxLine::Inst {
                    inst: KernelInst::MbarrierWaitParity { target, parity, pred },
                } => match (
                    resolve_mbar_target(l, place, th, target),
                    grouped::barrier::transaction::resolve_parity(th, parity),
                ) {
                    (Some(addr), Some(bit)) if pre.barriers.dom().contains(addr) && pred.id
                        < th.p.len() => {
                        let b = pre.barriers[addr];
                        let cursor = if pre.consumer_cursor[t].dom().contains(addr) {
                            pre.consumer_cursor[t][addr]
                        } else {
                            0nat
                        };
                        phase::waiting_for(b, cursor, bit) && (post == mbar_wait_post(
                            pre,
                            t,
                            th,
                            pred,
                            addr,
                            b,
                            cursor,
                            false,
                        ) || (phase::parity_passes(b, bit) && post == mbar_wait_post(
                            pre,
                            t,
                            th,
                            pred,
                            addr,
                            b,
                            cursor,
                            true,
                        )))
                    },
                    _ => false,
                },
                _ => false,
            }
        })
    // (f) Issue TMA G2S load / S2G store and bulk commit/wait group
     || (exists|t: int|
        0 <= t < n && {
            let th = #[trigger] pre.threads[t];
            th.pc < lines.len() && match lines[th.pc as int] {
                FlatPtxLine::Inst {
                    inst: KernelInst::TmaLoadG2S { map_id, desc_rd, dst_smem, coords, mbar },
                } => {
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
                            &&& tma_param_holds_map(l, contexts[t], map_id, desc_addr)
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
                            &&& smem_free_of_pending(
                                pre.pending_loads,
                                pre.pending_stores,
                                smem_addr,
                                bytes,
                            )
                            &&& pre.barriers.dom().contains(mbar_addr)
                            &&& pre.barrier_published.dom().contains(mbar_addr)
                            &&& pre.barrier_published[mbar_addr]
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
                                ..pre
                            })
                        },
                        _ => false,
                    }
                },
                FlatPtxLine::Inst {
                    inst: KernelInst::TmaStoreS2G { map_id, desc_rd, coords, src_smem },
                } => {
                    &&& map_id < l.tensor_maps@.len()
                    &&& match (spec_current_rd(th, desc_rd), spec_current_r(th, src_smem)) {
                        (Ok(desc_addr), Ok(smem_addr)) => {
                            let m = l.tensor_maps@[map_id as int];
                            let d = buffer_dtype_at(s, m.buf_id as int);
                            let sh = buffer_shape(s, inp, m.buf_id as int);
                            let elems = tma_box_elements(m.box_dims@, m.elem_strides@);
                            let bytes = tma_box_bytes(d, m.box_dims@, m.elem_strides@);
                            let cvals = Seq::new(
                                coords@.len(),
                                |k: int| tma_signed_coord(spec_current_r(th, coords@[k])->Ok_0),
                            );
                            &&& tma_param_holds_map(l, contexts[t], map_id, desc_addr)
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
                            &&& smem_free_of_pending(
                                pre.pending_loads,
                                pre.pending_stores,
                                smem_addr,
                                bytes,
                            )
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
                                    },
                                ),
                                ..pre
                            })
                        },
                        _ => false,
                    }
                },
                FlatPtxLine::Inst { inst: KernelInst::BulkCommitGroup } => post == (CtaState {
                    threads: pre.threads.update(t, spec_with_pc(th, th.pc + 1)),
                    pending_stores: Seq::new(
                        pre.pending_stores.len(),
                        |i: int|
                            if pre.pending_stores[i].group_id is None {
                                PendingTmaStore {
                                    group_id: Some(pre.next_bulk_group),
                                    ..pre.pending_stores[i]
                                }
                            } else {
                                pre.pending_stores[i]
                            },
                    ),
                    next_bulk_group: pre.next_bulk_group + 1,
                    ..pre
                }),
                FlatPtxLine::Inst {
                    inst: KernelInst::BulkWaitGroup { max_pending, read_only },
                } => {
                    max_pending <= 7 && (read_only || pre.next_bulk_group - pre.retired_bulk_groups
                        <= max_pending as nat) && post == (CtaState {
                        threads: pre.threads.update(t, spec_with_pc(th, th.pc + 1)),
                        ..pre
                    })
                },
                _ => false,
            }
        })
    // (g) Asynchronous TMA G2S byte-credit service chunk (arbitrary positive split)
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
    // (h) Asynchronous TMA S2G committed store retirement committing global write events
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
    // (i) Full-warp collectives (`ShflSyncBflyF32`, `LdMatrixX4B16`, `StMatrixX4B16`, `MmaSyncBf16M16N8K16`)
     || (exists|g: int, pc: nat| #[trigger]
        cta_step_warp(
            l,
            place,
            lines,
            contexts,
            pre,
            post,
            g,
            pc,
        ))
    // (j) Warpgroup collectives (`Wgmma*`, `SetMaxNReg`)
     || (exists|g: int, pc: nat| #[trigger] cta_step_warpgroup(l, place, lines, pre, post, g, pc)))
}

#[verifier::opaque]
pub open spec fn cta_trace(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    inp: &InputState,
    place: Placement,
    contexts: Seq<ThreadContext>,
    mem: Map<int, int>,
    states: Seq<CtaState>,
) -> bool {
    let lines = kernel_lines(p);
    &&& states.len() >= 1
    &&& states[0] == cta_initial(p, mem, contexts.len())
    &&& cta_terminal(lines, states.last())
    &&& forall|k: int|
        0 <= k && k + 1 < states.len() ==> cta_step(
            s,
            l,
            inp,
            place,
            lines,
            contexts,
            #[trigger] states[k],
            states[k + 1],
        )
}

/// Service environment for CTA and asynchronous TMA launches: one admissible
/// static+dynamic shared-memory placement per CTA plus explicit fair service.
pub ghost struct AsyncService {
    pub placements: spec_fn(int) -> Placement,
    pub fair_credit_service: bool,
}

pub open spec fn async_service_configured(
    l: &CoreLaunch,
    inp: &InputState,
    svc: AsyncService,
) -> bool {
    &&& svc.fair_credit_service
    &&& forall|c: int|
        0 <= c < grid_ctas(l, inp) ==> placement::general_admissible(
            l,
            #[trigger] (svc.placements)(c),
        )
}

pub open spec fn cta_members(l: &CoreLaunch, contexts: Seq<ThreadContext>, c: int) -> Seq<
    ThreadContext,
> {
    let b = block_threads(l) as int;
    contexts.subrange(c * b, c * b + b)
}

pub open spec fn cta_family_completed(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    inp: &InputState,
    contexts: Seq<ThreadContext>,
    mem: Map<int, int>,
    svc: AsyncService,
    cta_runs: Seq<Seq<CtaState>>,
    traces: Seq<Seq<MemoryEvent>>,
    ns: Seq<nat>,
    after: Map<int, int>,
    words: Map<int, Cut>,
) -> bool {
    let init = spec_initial_state_for_program(p, mem);
    let ctas = grid_ctas(l, inp);
    let b = block_threads(l) as int;
    &&& contexts.len() == grid_threads(l, inp) > 0
    &&& block_threads(l) % 32 == 0
    &&& cta_runs.len() == ctas && ns.len() == ctas
    &&& traces.len() == contexts.len()
    &&& forall|c: int|
        0 <= c < ctas ==> {
            let run = #[trigger] cta_runs[c];
            &&& run.len() == ns[c] + 1
            &&& cta_trace(s, p, l, inp, (svc.placements)(c), cta_members(l, contexts, c), mem, run)
            &&& forall|t: int| 0 <= t < b ==> #[trigger] traces[c * b + t] == run.last().events[t]
        }
    &&& conflict_free(traces)
    &&& forall|t: int|
        0 <= t < traces.len() ==> accesses_allowed(s, inp, contexts[t], #[trigger] traces[t])
    &&& store_coverage(s, inp, contexts[0], grid_events(traces))
    &&& grid_completion(mem, after, traces)
    &&& forall|a: int, x: Cut| #[trigger]
        words.contains_pair(a, x) <==> exists|c: int|
            0 <= c < ctas && (#[trigger] cta_runs[c]).last().global_ideal.contains_pair(a, x)
    &&& ideal_image_matches(
        s,
        inp,
        contexts[0],
        ThreadState { mem: after, ..init },
        IdealValues { words, ..empty_ideal() },
    )
    &&& run_obligations(s, inp, &observation(s, inp, contexts[0], after, traces, Storage::F32))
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
            async_service_configured(l, inp, svc) ==> exists|
                cta_runs: Seq<Seq<CtaState>>,
                traces: Seq<Seq<MemoryEvent>>,
                ns: Seq<nat>,
                after: Map<int, int>,
                words: Map<int, Cut>,
            | #[trigger]
                cta_family_completed(
                    s,
                    p,
                    l,
                    inp,
                    contexts,
                    mem,
                    svc,
                    cta_runs,
                    traces,
                    ns,
                    after,
                    words,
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

} // verus!
