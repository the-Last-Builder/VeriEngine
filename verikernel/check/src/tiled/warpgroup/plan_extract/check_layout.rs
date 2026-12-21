//! Verified prelude, error-plan, and launch/arena/TensorMap layout checks
//! (`check_prelude_and_err`, `check_layout_valid`) for `extract_warpgroup_plan`.
use super::super::plan_valid::*;
use super::super::WgLayout;
use super::helpers::*;
use super::prescan::*;
use crate::concurrency::reg_budget::*;
use crate::swizzle::*;
use crate::tiled::contraction_eval::{ContractionSpec, DimSource, EpilogueOp};
use crate::tiled::dot_error::{check_dot_error_plan, DotLoopErrorPlan};
use crate::tiled::pipeline::sym_val::*;
use crate::tiled::prelude::{
    check_abi_valid, check_binding_realizable, check_grid_geometry, check_program_valid,
};
use verikernel_model::ir::*;
use verikernel_model::launch::{CoreLaunch, CoreParamKind, DimExpr, SwizzleKind, TargetArch};
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::{Access, OpSpec, Storage};
use verimath_model::CoreDy;
use vstd::prelude::*;

verus! {

fn swizzle_align_exec(sw: SwizzleKind) -> (al: u32)
    ensures
        al as nat == tma_swizzle_align(sw),
{
    match sw {
        SwizzleKind::Linear | SwizzleKind::Pad16B => 16,
        SwizzleKind::Xor32B => 256,
        SwizzleKind::Xor64B => 512,
        SwizzleKind::Xor128B => 1024,
    }
}

fn swizzle_period_exec(sw: SwizzleKind) -> (per: u32)
    ensures
        per as int == swizzle_period_bytes(sw),
{
    match sw {
        SwizzleKind::Xor32B => 32,
        SwizzleKind::Xor64B => 64,
        SwizzleKind::Xor128B => 128,
        _ => 16,
    }
}

fn check_epi_box_row_bytes(sw: SwizzleKind, row_bytes: u32) -> (ok: bool)
    ensures
        ok ==> tma_box_row_bytes_valid(sw, row_bytes as int),
{
    match sw {
        SwizzleKind::Linear => row_bytes >= 16 && row_bytes % 16 == 0,
        SwizzleKind::Xor32B => row_bytes == 32,
        SwizzleKind::Xor64B => row_bytes == 64,
        SwizzleKind::Xor128B => row_bytes == 128,
        SwizzleKind::Pad16B => false,
    }
}

pub(super) fn check_prelude_and_err(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    ast: &VerifiedPtxModule,
    cs: &ContractionSpec,
    lay: &WgLayout,
) -> (out: Option<DotLoopErrorPlan>)
    requires
        verikernel_model::spec_ast_refines_program(*l, *p, *ast),
        ast.lines@ == kernel_lines(p),
        cs.valid(s),
    ensures
        out is Some ==> {
            let err = out->Some_0;
            &&& spec_valid(s) && abi_valid(s, p, l) && program_valid(p, l) && block_register_budget(
                p,
                l,
            )
            &&& (forall|inp: InputState| #[trigger]
                input_valid(s, &inp) ==> grid_geometry(s, l, &inp))
            &&& (forall|inp: InputState| #[trigger]
                input_valid(s, &inp) ==> exists|base: ThreadContext, mem: Map<int, int>|
                    binding(s, l, &inp, base, mem))
            &&& cs.batch_dims@.len() == 0
            &&& cs.m_dim == DimSource::Const(lay.m_val)
            &&& cs.n_dim == DimSource::Const(lay.n_val)
            &&& cs.k_dim == DimSource::Const(lay.k_val)
            &&& cs.lhs_buf == lay.lhs_buf && cs.rhs_buf == lay.rhs_buf && cs.out_buf == lay.out_buf
            &&& cs.out_dtype == lay.out_dtype && cs.epilogue is Identity
            &&& (lay.out_dtype is F32 || lay.out_dtype is Bf16)
            &&& (lay.out_buf as int) < s.domain.buffers@.len()
            &&& s.effects.access@[lay.out_buf as int] == Access::Out
            &&& !s.effects.null_slot_protected@[lay.out_buf as int]
            &&& (forall|b: int|
                0 <= b < s.domain.buffers@.len() && b != (lay.out_buf as int) ==> (
                #[trigger] s.effects.access@[b]) == Access::In)
            &&& err.sound(
                l.target_arch,
                cs.bound_lhs,
                cs.bound_rhs,
                lay.out_dtype,
                lay.k_val,
                cs.abs_tol,
                false,
                CoreDy { m: 1, e: 0 },
            )
        },
{
    if !check_abi_valid(s, p, l, &ast.lines) {
        return None;
    }
    if !check_program_valid(p, l, ast) {
        return None;
    }
    if !check_grid_geometry(s, l) {
        return None;
    }
    if !check_binding_realizable(s, l) {
        return None;
    }
    if !cs.batch_dims.is_empty() || !matches!(cs.epilogue, EpilogueOp::Identity) {
        return None;
    }
    if cs.lhs_buf != lay.lhs_buf || cs.rhs_buf != lay.rhs_buf || cs.out_buf != lay.out_buf {
        return None;
    }
    match (cs.m_dim, cs.n_dim, cs.k_dim) {
        (DimSource::Const(m), DimSource::Const(n), DimSource::Const(k)) if m == lay.m_val && n
            == lay.n_val && k == lay.k_val => {},
        _ => return None,
    }
    if !matches!((cs.out_dtype, lay.out_dtype), (Storage::F32, Storage::F32) | (Storage::Bf16, Storage::Bf16)) {
        return None;
    }
    check_dot_error_plan(
        l.target_arch,
        cs.bound_lhs,
        cs.bound_rhs,
        lay.out_dtype,
        lay.k_val,
        cs.abs_tol,
        None,
    )
}

pub(super) fn check_layout_valid(l: &CoreLaunch, r: &RawWgSkeleton) -> (ok: bool)
    ensures
        ok ==> {
            let lay = r.layout;
            &&& l.target_arch == TargetArch::Sm90a
            &&& l.block[0] == lay.num_threads && l.block[1] == 1 && l.block[2] == 1
            &&& 1 <= lay.cons_wgs <= 16 && lay.num_threads == (1 + lay.cons_wgs) * 128
            &&& 2 <= lay.stages < 4096 && lay.tile_m == 64 * lay.cons_wgs
            &&& (lay.tile_n == 32 || lay.tile_n == 64)
            &&& 1 <= lay.k_steps <= 4 && lay.tile_k == 16 * lay.k_steps
            &&& lay.m_val > 0 && lay.n_val > 0 && lay.k_val > 0
            &&& lay.m_val % (lay.tile_m as u64) == 0 && lay.n_val % (lay.tile_n as u64) == 0
            &&& lay.k_val % (lay.tile_k as u64) == 0
            &&& l.grid[0] == (DimExpr::Const { val: lay.n_val / (lay.tile_n as u64) })
            &&& l.grid[1] == (DimExpr::Const { val: lay.m_val / (lay.tile_m as u64) })
            &&& l.grid[2] == (DimExpr::Const { val: 1 })
            &&& (lay.k_val as int) + (lay.tile_k as int) < 2147483648
            &&& (lay.m_val as int) < 4294967296 && (lay.n_val as int) < 4294967296
            &&& (lay.m_val as int) * (lay.n_val as int) * (lay.elem_bytes() as int) < 4294967296
            &&& lay.prod_regs < lay.base_regs && lay.base_regs < lay.cons_regs
            &&& l.maxnreg == Some(lay.base_regs)
            &&& spec_setmaxnreg_pair_valid(
                l,
                lay.reg_split(l),
                KernelInst::SetMaxNReg { regs: lay.prod_regs, is_inc: false },
                KernelInst::SetMaxNReg { regs: lay.cons_regs, is_inc: true },
            )
            &&& (lay.cons_wgs as int) * ((lay.cons_regs - lay.base_regs) as int) <= ((lay.base_regs
                - lay.prod_regs) as int)
            &&& lay.full_region != lay.empty_region && lay.full_region != lay.arena_region
            &&& lay.empty_region != lay.arena_region
            &&& wg_shared_region_ok(l, lay.full_region, true, 8, (lay.stages as nat) * 8, 1048576)
            &&& wg_shared_region_ok(l, lay.empty_region, true, 8, (lay.stages as nat) * 8, 1048576)
            &&& (lay.swizzle_a is Xor32B || lay.swizzle_a is Xor64B || lay.swizzle_a is Xor128B)
            &&& (lay.swizzle_b is Xor32B || lay.swizzle_b is Xor64B || lay.swizzle_b is Xor128B)
            &&& swizzle_period_bytes(lay.swizzle_a) == 2 * (lay.tile_k as int)
            &&& swizzle_period_bytes(lay.swizzle_b) == 2 * (lay.tile_k as int)
            &&& lay.a_off == 0 && (lay.a_bytes as int) == 2 * (lay.tile_m as int) * (
            lay.tile_k as int)
            &&& (lay.b_bytes as int) == 2 * (lay.tile_n as int) * (lay.tile_k as int)
            &&& lay.a_bytes <= lay.b_off && lay.b_off % 128 == 0
            &&& (lay.b_off as int) % (tma_swizzle_align(lay.swizzle_b) as int) == 0
            &&& (lay.b_off as int) + (lay.b_bytes as int) <= (lay.slot_stride as int)
            &&& lay.slot_stride % 128 == 0
            &&& (lay.slot_stride as int) % (tma_swizzle_align(lay.swizzle_a) as int) == 0
            &&& (lay.slot_stride as int) % (tma_swizzle_align(lay.swizzle_b) as int) == 0
            &&& (lay.a_bytes as int) + (lay.b_bytes as int) <= 1048575
            &&& (lay.stages as int) * (lay.slot_stride as int) <= 1048576
            &&& wg_shared_region_ok(
                l,
                lay.arena_region,
                false,
                if tma_swizzle_align(lay.swizzle_a) >= tma_swizzle_align(lay.swizzle_b) {
                    tma_swizzle_align(lay.swizzle_a)
                } else {
                    tma_swizzle_align(lay.swizzle_b)
                },
                (lay.stages as nat) * (lay.slot_stride as nat),
                1048576,
            )
            &&& lay.out_param_id == lay.out_buf
            &&& (lay.out_param_id as int) < l.params@.len()
            &&& l.params@[lay.out_param_id as int].param_id == lay.out_param_id
            &&& l.params@[lay.out_param_id as int].kind == (CoreParamKind::Ptr {
                buf_id: lay.out_buf,
            })
            &&& wg_tensor_map_2d_ok(
                l,
                lay.a_map_id,
                lay.a_param_id,
                lay.lhs_buf,
                lay.tile_k,
                lay.tile_m,
                lay.swizzle_a,
            )
            &&& wg_tensor_map_2d_ok(
                l,
                lay.b_map_id,
                lay.b_param_id,
                lay.rhs_buf,
                lay.tile_k,
                lay.tile_n,
                lay.swizzle_b,
            )
            &&& match r.epi_tma {
                None => true,
                Some(et) => {
                    &&& lay.out_dtype is Bf16
                    &&& et.epi_bar_region != lay.full_region && et.epi_bar_region
                        != lay.empty_region && et.epi_bar_region != lay.arena_region
                    &&& wg_shared_region_ok(l, et.epi_bar_region, true, 8, 8, 1048576)
                    &&& (et.epi_bytes as int) == 2 * (lay.tile_m as int) * (lay.tile_n as int)
                    &&& (lay.stages as int) * (lay.slot_stride as int) <= (et.epi_off as int)
                    &&& (et.epi_off as int) + (et.epi_bytes as int) <= 1048576
                    &&& et.epi_off % 128 == 0 && (et.epi_off as int) % (tma_swizzle_align(
                        et.epi_swizzle,
                    ) as int) == 0
                    &&& (et.epi_off as int) % tma_base_align(et.epi_swizzle) == 0
                    &&& (et.epi_swizzle is Linear || et.epi_swizzle is Xor32B
                        || et.epi_swizzle is Xor64B || et.epi_swizzle is Xor128B)
                    &&& tma_box_row_bytes_valid(et.epi_swizzle, 2 * (lay.tile_n as int))
                    &&& wg_shared_region_ok(
                        l,
                        lay.arena_region,
                        false,
                        if tma_swizzle_align(et.epi_swizzle) >= (tma_base_align(
                            et.epi_swizzle,
                        ) as nat) {
                            tma_swizzle_align(et.epi_swizzle)
                        } else {
                            tma_base_align(et.epi_swizzle) as nat
                        },
                        (et.epi_off as nat) + (et.epi_bytes as nat),
                        1048576,
                    )
                    &&& wg_tensor_map_2d_ok(
                        l,
                        et.c_map_id,
                        et.c_param_id,
                        lay.out_buf,
                        lay.tile_n,
                        lay.tile_m,
                        et.epi_swizzle,
                    )
                },
            }
        },
{
    let lay = r.layout;
    if !matches!(l.target_arch, TargetArch::Sm90a) {
        return false;
    }
    if lay.cons_wgs < 1 || lay.cons_wgs > 16 || lay.num_threads != (1 + lay.cons_wgs) * 128 {
        return false;
    }
    if l.block[0] != lay.num_threads || l.block[1] != 1 || l.block[2] != 1 {
        return false;
    }
    if lay.stages < 2 || lay.stages >= 4096 || lay.tile_m != 64 * lay.cons_wgs {
        return false;
    }
    if !(lay.tile_n == 32 || lay.tile_n == 64) || lay.k_steps < 1 || lay.k_steps > 4 || lay.tile_k
        != 16 * lay.k_steps {
        return false;
    }
    if lay.m_val == 0 || lay.n_val == 0 || lay.k_val == 0 {
        return false;
    }
    if lay.m_val % (lay.tile_m as u64) != 0 || lay.n_val % (lay.tile_n as u64) != 0 || lay.k_val % (
    lay.tile_k as u64) != 0 {
        return false;
    }
    match (l.grid[0], l.grid[1], l.grid[2]) {
        (DimExpr::Const { val: g0 }, DimExpr::Const { val: g1 }, DimExpr::Const { val: 1 }) if g0
            == lay.n_val / (lay.tile_n as u64) && g1 == lay.m_val / (lay.tile_m as u64) => {},
        _ => return false,
    }
    let elem_b: u64 = match lay.out_dtype {
        Storage::Bf16 => 2u64,
        _ => 4u64,
    };
    if lay.m_val >= 4294967296 || lay.n_val >= 4294967296 {
        return false;
    }
    match lay.k_val.checked_add(lay.tile_k as u64) {
        Some(v) if v < 2147483648 => {},
        _ => return false,
    }
    match lay.m_val.checked_mul(lay.n_val) {
        Some(mn) => match mn.checked_mul(elem_b) {
            Some(v) if v < 4294967296 => {},
            _ => return false,
        },
        None => return false,
    }
    if !(lay.prod_regs < lay.base_regs && lay.base_regs < lay.cons_regs && lay.cons_regs <= 256) {
        return false;
    }
    if l.maxnreg != Some(lay.base_regs) {
        return false;
    }
    let split = WarpgroupRegSplit {
        target_arch: l.target_arch,
        producer_wgs: 1,
        consumer_wgs: lay.cons_wgs,
        base_regs: lay.base_regs,
        dec_regs: lay.base_regs - lay.prod_regs,
        inc_regs: lay.cons_regs - lay.base_regs,
    };
    let dec_inst = KernelInst::SetMaxNReg { regs: lay.prod_regs, is_inc: false };
    let inc_inst = KernelInst::SetMaxNReg { regs: lay.cons_regs, is_inc: true };
    if check_warpgroup_reg_split_with_insts(l, &split, &dec_inst, &inc_inst).is_err() {
        return false;
    }
    proof {
        assert((lay.cons_wgs as int) * ((lay.cons_regs - lay.base_regs) as int) <= 4096)
            by (nonlinear_arith)
            requires
                1 <= lay.cons_wgs <= 16,
                lay.base_regs < lay.cons_regs <= 256,
        ;
    }
    if (lay.cons_wgs as u64) * ((lay.cons_regs - lay.base_regs) as u64) > ((lay.base_regs
        - lay.prod_regs) as u64) {
        return false;
    }
    if lay.full_region == lay.empty_region || lay.full_region == lay.arena_region
        || lay.empty_region == lay.arena_region {
        return false;
    }
    if !exec_check_shared_region(
        l,
        SharedExpect {
            region_id: lay.full_region,
            require_static: true,
            min_align: 8,
            min_bytes: (lay.stages as u64) * 8,
            max_bytes: 1048576,
        },
    ) {
        return false;
    }
    if !exec_check_shared_region(
        l,
        SharedExpect {
            region_id: lay.empty_region,
            require_static: true,
            min_align: 8,
            min_bytes: (lay.stages as u64) * 8,
            max_bytes: 1048576,
        },
    ) {
        return false;
    }
    if !matches!(lay.swizzle_a, SwizzleKind::Xor32B | SwizzleKind::Xor64B | SwizzleKind::Xor128B) {
        return false;
    }
    if !matches!(lay.swizzle_b, SwizzleKind::Xor32B | SwizzleKind::Xor64B | SwizzleKind::Xor128B) {
        return false;
    }
    if swizzle_period_exec(lay.swizzle_a) != 2 * lay.tile_k || swizzle_period_exec(lay.swizzle_b)
        != 2 * lay.tile_k {
        return false;
    }
    let (swa, swb) = (swizzle_align_exec(lay.swizzle_a), swizzle_align_exec(lay.swizzle_b));
    let max_sw = if swa >= swb {
        swa
    } else {
        swb
    };
    proof {
        assert(2 * (lay.tile_m as int) * (lay.tile_k as int) <= 131072 && 2 * (lay.tile_n as int)
            * (lay.tile_k as int) <= 8192 && 2 * (lay.tile_m as int) * (lay.tile_n as int)
            <= 131072) by (nonlinear_arith)
            requires
                lay.tile_m <= 1024,
                lay.tile_n <= 64,
                lay.tile_k <= 64,
        ;
    }
    if lay.a_off != 0 || (lay.a_bytes as u64) != 2 * (lay.tile_m as u64) * (lay.tile_k as u64) {
        return false;
    }
    if (lay.b_bytes as u64) != 2 * (lay.tile_n as u64) * (lay.tile_k as u64) {
        return false;
    }
    if lay.a_bytes > lay.b_off || lay.b_off % 128 != 0 || lay.b_off % swb != 0 {
        return false;
    }
    if (lay.b_off as u64) + (lay.b_bytes as u64) > (lay.slot_stride as u64) {
        return false;
    }
    if lay.slot_stride > 1048576 || lay.slot_stride % 128 != 0 || lay.slot_stride % swa != 0
        || lay.slot_stride % swb != 0 {
        return false;
    }
    if (lay.a_bytes as u64) + (lay.b_bytes as u64) > 1048575 {
        return false;
    }
    proof {
        assert((lay.stages as int) * (lay.slot_stride as int) <= 4096 * 1048576)
            by (nonlinear_arith)
            requires
                lay.stages < 4096,
                lay.slot_stride <= 1048576,
        ;
    }
    let pipe_bytes: u64 = (lay.stages as u64) * (lay.slot_stride as u64);
    if pipe_bytes > 1048576 {
        return false;
    }
    if !exec_check_shared_region(
        l,
        SharedExpect {
            region_id: lay.arena_region,
            require_static: false,
            min_align: max_sw,
            min_bytes: pipe_bytes,
            max_bytes: 1048576,
        },
    ) {
        return false;
    }
    if lay.out_param_id != lay.out_buf || (lay.out_param_id as usize) >= l.params.len() {
        return false;
    }
    if l.params[lay.out_param_id as usize].param_id != lay.out_param_id {
        return false;
    }
    match l.params[lay.out_param_id as usize].kind {
        CoreParamKind::Ptr { buf_id } if buf_id == lay.out_buf => {},
        _ => return false,
    }
    if !exec_check_tensor_map_2d(
        l,
        TmaMapExpect {
            map_id: lay.a_map_id,
            param_id: lay.a_param_id,
            buf_id: lay.lhs_buf,
            box0: lay.tile_k,
            box1: lay.tile_m,
            swizzle: lay.swizzle_a,
        },
    ) {
        return false;
    }
    if !exec_check_tensor_map_2d(
        l,
        TmaMapExpect {
            map_id: lay.b_map_id,
            param_id: lay.b_param_id,
            buf_id: lay.rhs_buf,
            box0: lay.tile_k,
            box1: lay.tile_n,
            swizzle: lay.swizzle_b,
        },
    ) {
        return false;
    }
    if let Some(et) = r.epi_tma {
        if !matches!(lay.out_dtype, Storage::Bf16) {
            return false;
        }
        if et.epi_bar_region == lay.full_region || et.epi_bar_region == lay.empty_region
            || et.epi_bar_region == lay.arena_region {
            return false;
        }
        if !exec_check_shared_region(
            l,
            SharedExpect {
                region_id: et.epi_bar_region,
                require_static: true,
                min_align: 8,
                min_bytes: 8,
                max_bytes: 1048576,
            },
        ) {
            return false;
        }
        if (et.epi_bytes as u64) != 2 * (lay.tile_m as u64) * (lay.tile_n as u64) {
            return false;
        }
        if pipe_bytes > (et.epi_off as u64) || (et.epi_off as u64) + (et.epi_bytes as u64)
            > 1048576 {
            return false;
        }
        let (swe, ba) = (
            swizzle_align_exec(et.epi_swizzle),
            tma_required_base_align(et.epi_swizzle),
        );
        let req_al = if swe >= ba {
            swe
        } else {
            ba
        };
        if et.epi_off % 128 != 0 || et.epi_off % swe != 0 || et.epi_off % ba != 0 {
            return false;
        }
        if !matches!(et.epi_swizzle, SwizzleKind::Linear | SwizzleKind::Xor32B | SwizzleKind::Xor64B | SwizzleKind::Xor128B) {
            return false;
        }
        if !check_epi_box_row_bytes(et.epi_swizzle, 2 * lay.tile_n) {
            return false;
        }
        if !exec_check_shared_region(
            l,
            SharedExpect {
                region_id: lay.arena_region,
                require_static: false,
                min_align: req_al,
                min_bytes: (et.epi_off as u64) + (et.epi_bytes as u64),
                max_bytes: 1048576,
            },
        ) {
            return false;
        }
        if !exec_check_tensor_map_2d(
            l,
            TmaMapExpect {
                map_id: et.c_map_id,
                param_id: et.c_param_id,
                buf_id: lay.out_buf,
                box0: lay.tile_n,
                box1: lay.tile_m,
                swizzle: et.epi_swizzle,
            },
        ) {
            return false;
        }
    }
    true
}

} // verus!
