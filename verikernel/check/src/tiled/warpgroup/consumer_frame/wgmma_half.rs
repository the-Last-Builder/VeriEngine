//! One shared-memory half and its logical matrix coordinates.
use super::super::plan_cons_valid::*;
use super::super::plan_geo::*;
use super::super::plan_valid::*;
use super::super::slot_inv_base::*;
use super::super::slot_inv_cons::*;
use super::super::slot_inv_ring::*;
use super::super::sym::*;
use super::super::{WgCtx, WgPlan};
use super::cons_helpers::*;
use super::cons_inv_intro::*;
use super::cons_wgmma_sync::*;
use super::wgmma_tile_geom::*;
use crate::swizzle::*;
use crate::tiled::pipeline::cta_wf::*;
use crate::tiled::pipeline_ring::*;
use verikernel_model::effects::element;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::*;
use verikernel_model::warp::descriptor as wgmma_desc;
use verikernel_model::warp::matrix::SharedRange;
use verimath_model::analysis::Cut;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::Storage;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// Opaque per-`(line, kk)` WGMMA operand BF16 value, ideal cut, and input-bound witness.
#[verifier::opaque]
pub open spec fn wg_wgmma_half_ok(
    ctx: WgCtx,
    plan: WgPlan,
    st: CtaState,
    q: WgTileQuery,
    line: int,
    kk: int,
) -> bool {
    let lay = plan.layout;
    let rows = q.rows(plan);
    let sb = q.slot_base(ctx, plan);
    let sbytes = q.slot_bytes(plan);
    let buf_id = if q.is_b {
        lay.rhs_buf as int
    } else {
        lay.lhs_buf as int
    };
    let bound = if q.is_b {
        plan.cs.bound_rhs
    } else {
        plan.cs.bound_lhs
    };
    let outer = if q.is_b {
        (ctx.ctx0().coords.cta_x as int) * (lay.tile_n as int) + line
    } else {
        (ctx.ctx0().coords.cta_y as int) * (lay.tile_m as int) + 64 * q.cwg + line
    };
    let k_g = (q.k_iter as int) * (lay.tile_k as int) + 16 * q.ks + kk;
    let bits = old_bits(&ctx.inp, buf_id, seq![outer, k_g]);
    let halves = smem_halves(st.smem);
    let a0_opt = general_wgmma_row(&ctx.l, ctx.place(), q.word, rows, line, kk);
    let half = general_wgmma_half_addr(&ctx.l, ctx.place(), q.word, rows, line, kk);
    &&& a0_opt is Some && sb <= a0_opt->Some_0 && a0_opt->Some_0 + 16 <= sb + sbytes
    &&& halves.dom().contains(half) && halves[half] as int == bits
    &&& Storage::Bf16.finite(bits) && abs(Storage::Bf16.decode(bits)) <= real_dy(bound)
    &&& smem_ideal_typed(Storage::Bf16, st.smem_ideal, half) == Some(
        Cut::point(Storage::Bf16.decode(bits)),
    )
}

/// Pure congruence helper from `wg_tile_{a,b}_loaded` + precomputed `a0`/`half` to
/// `wg_wgmma_half_ok` & `smem_byte_readable` (ZERO swizzle/div/mod arithmetic!).
pub(super) proof fn lemma_wg_wgmma_one_coord(
    ctx: WgCtx,
    plan: WgPlan,
    st: CtaState,
    q: WgTileQuery,
    vc_acq: (Seq<nat>, Map<int, nat>, SharedRange),
    coord: (int, int),
)
    requires
        ({
            let lay = plan.layout;
            let sw = if q.is_b {
                lay.swizzle_b
            } else {
                lay.swizzle_a
            };
            let sb = q.slot_base(ctx, plan);
            let full_row = if q.is_b {
                coord.0
            } else {
                64 * q.cwg + coord.0
            };
            let full_kk = 16 * q.ks + coord.1;
            let buf_id = if q.is_b {
                lay.rhs_buf as int
            } else {
                lay.lhs_buf as int
            };
            let bound = if q.is_b {
                plan.cs.bound_rhs
            } else {
                plan.cs.bound_lhs
            };
            let outer = if q.is_b {
                (ctx.ctx0().coords.cta_x as int) * (lay.tile_n as int) + coord.0
            } else {
                (ctx.ctx0().coords.cta_y as int) * (lay.tile_m as int) + full_row
            };
            let pos = seq![outer, (q.k_iter as int) * (lay.tile_k as int) + full_kk];
            let ga = cell_address(&ctx.s, &ctx.inp, ctx.ctx0(), buf_id as u32, pos);
            let bits = old_bits(&ctx.inp, buf_id, pos);
            let a0_opt = general_wgmma_row(
                &ctx.l,
                ctx.place(),
                q.word,
                q.rows(plan),
                coord.0,
                coord.1,
            );
            let half = general_wgmma_half_addr(
                &ctx.l,
                ctx.place(),
                q.word,
                q.rows(plan),
                coord.0,
                coord.1,
            );
            &&& lay.stages >= 2 && 0 <= sb && sb + q.slot_bytes(plan) <= 4294967296
            &&& 0 <= full_row < (if q.is_b {
                lay.tile_n as int
            } else {
                lay.tile_m as int
            })
            &&& 0 <= full_kk < (lay.tile_k as int)
            &&& a0_opt is Some && sb <= a0_opt->Some_0 && a0_opt->Some_0 + 16 <= sb + q.slot_bytes(
                plan,
            )
            &&& half == tma_swizzle_addr(sb + (full_row * (lay.tile_k as int) + full_kk) * 2, sw)
            &&& (if q.is_b {
                wg_tile_b_loaded(ctx, plan, q.k_iter, st)
            } else {
                wg_tile_a_loaded(ctx, plan, q.k_iter, st)
            })
            &&& tma_has_acquired(
                vc_acq.1,
                lay.full_bar_addr(&ctx.l, ctx.place(), q.slot(plan)),
                q.lap(plan),
            )
            &&& spec_mem_well_formed(ctx.mem) && spec_bytes_initialized(ctx.mem, ga, 2)
            &&& element::load(Storage::Bf16, ctx.mem, ga) == bits
            &&& Storage::Bf16.finite(bits) && abs(Storage::Bf16.decode(bits)) <= real_dy(bound)
        }),
    ensures
        wg_wgmma_half_ok(ctx, plan, st, q, coord.0, coord.1),
        ({
            let a0 = general_wgmma_row(
                &ctx.l,
                ctx.place(),
                q.word,
                q.rows(plan),
                coord.0,
                coord.1,
            )->Some_0;
            forall|a: int|
                a0 <= a < a0 + 16 ==> #[trigger] smem_byte_readable(vc_acq.0, vc_acq.1, st, a, true)
        }),
{
    hide(Storage::finite);
    hide(Storage::decode);
    hide(Cut::point);
    hide(real_dy);
    hide(abs);
    hide(general_wgmma_row);
    hide(general_wgmma_half_addr);
    hide(tma_swizzle_addr);
    let lay = plan.layout;
    let si = q.slot(plan);
    let lap = q.lap(plan);
    let sb = q.slot_base(ctx, plan);
    let sbytes = q.slot_bytes(plan);
    let full_row = if q.is_b {
        coord.0
    } else {
        64 * q.cwg + coord.0
    };
    let full_kk = 16 * q.ks + coord.1;
    let a0 = general_wgmma_row(&ctx.l, ctx.place(), q.word, q.rows(plan), coord.0, coord.1)->Some_0;
    let half = general_wgmma_half_addr(&ctx.l, ctx.place(), q.word, q.rows(plan), coord.0, coord.1);
    let buf_id = if q.is_b {
        lay.rhs_buf as int
    } else {
        lay.lhs_buf as int
    };
    let outer = if q.is_b {
        (ctx.ctx0().coords.cta_x as int) * (lay.tile_n as int) + coord.0
    } else {
        (ctx.ctx0().coords.cta_y as int) * (lay.tile_m as int) + full_row
    };
    let pos = seq![outer, (q.k_iter as int) * (lay.tile_k as int) + full_kk];
    let ga = cell_address(&ctx.s, &ctx.inp, ctx.ctx0(), buf_id as u32, pos);
    let bits = old_bits(&ctx.inp, buf_id, pos);
    let mb = lay.full_bar_addr(&ctx.l, ctx.place(), si);
    reveal_with_fuel(spec_bytes_initialized, 3);
    assert(ctx.mem.dom().contains(ga) && 0 <= ctx.mem[ga] < 256 && ctx.mem.dom().contains(ga + 1)
        && 0 <= ctx.mem[ga + 1] < 256);
    if q.is_b {
        reveal(wg_tile_b_loaded);
        let phys = tma_swizzle_addr(
            lay.slot_b_addr(&ctx.l, ctx.place(), si) + (full_row * (lay.tile_k as int) + full_kk)
                * 2,
            lay.swizzle_b,
        );
        assert(phys == half);
        assert(pos =~= seq![
            (ctx.ctx0().coords.cta_x as int) * (lay.tile_n as int) + full_row,
            (q.k_iter as int) * (lay.tile_k as int) + full_kk,
        ]);
        assert(st.smem.get(half) == Some(ctx.mem[ga]) && st.smem.get(half + 1) == Some(
            ctx.mem[ga + 1],
        ) && smem_ideal_typed(Storage::Bf16, st.smem_ideal, half) == Some(
            Cut::point(Storage::Bf16.decode(bits)),
        ) && 0 <= half && half % 2 == 0 && half + 2 <= 4294967296);
        assert forall|a: int| a0 <= a < a0 + 16 implies #[trigger] smem_byte_readable(
            vc_acq.0,
            vc_acq.1,
            st,
            a,
            true,
        ) by {
            let base_b = lay.slot_b_addr(&ctx.l, ctx.place(), q.k_iter % (lay.stages as nat));
            assert(base_b == sb && base_b <= a < base_b + (lay.b_bytes as int));
            assert(st.smem.dom().contains(a));
            assert(!st.smem_unpublished_generic.dom().contains(a)
                && !st.smem_last_write.dom().contains(a));
            assert(st.smem_tma_sync.get(a) == Some((mb, lap)));
        }
    } else {
        reveal(wg_tile_a_loaded);
        let phys = tma_swizzle_addr(
            lay.slot_a_addr(&ctx.l, ctx.place(), si) + (full_row * (lay.tile_k as int) + full_kk)
                * 2,
            lay.swizzle_a,
        );
        assert(phys == half);
        assert(pos =~= seq![
            (ctx.ctx0().coords.cta_y as int) * (lay.tile_m as int) + full_row,
            (q.k_iter as int) * (lay.tile_k as int) + full_kk,
        ]);
        assert(st.smem.get(half) == Some(ctx.mem[ga]) && st.smem.get(half + 1) == Some(
            ctx.mem[ga + 1],
        ) && smem_ideal_typed(Storage::Bf16, st.smem_ideal, half) == Some(
            Cut::point(Storage::Bf16.decode(bits)),
        ) && 0 <= half && half % 2 == 0 && half + 2 <= 4294967296);
        assert forall|a: int| a0 <= a < a0 + 16 implies #[trigger] smem_byte_readable(
            vc_acq.0,
            vc_acq.1,
            st,
            a,
            true,
        ) by {
            let base_a = lay.slot_a_addr(&ctx.l, ctx.place(), q.k_iter % (lay.stages as nat));
            assert(base_a == sb && base_a <= a < base_a + (lay.a_bytes as int));
            assert(st.smem.dom().contains(a));
            assert(!st.smem_unpublished_generic.dom().contains(a)
                && !st.smem_last_write.dom().contains(a));
            assert(st.smem_tma_sync.get(a) == Some((mb, lap)));
        }
    }
    assert(smem_halves(st.smem).dom().contains(half) && smem_halves(st.smem)[half] as int == bits)
        by {
        assert(element::load(Storage::Bf16, ctx.mem, ga) == ctx.mem[ga] + 256 * ctx.mem[ga + 1]);
    }
    reveal(wg_wgmma_half_ok);
}

} // verus!
