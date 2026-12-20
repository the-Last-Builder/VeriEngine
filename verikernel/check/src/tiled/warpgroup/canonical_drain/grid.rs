//! Relate grid coordinates, accumulator indices and terminal event indices.
use super::super::consumer_frame::cons_wgmma_sync::*;
use super::super::consumer_frame::epi_global_store::*;
use super::super::consumer_frame::global_address::*;
use super::super::consumer_frame::result::*;
use super::super::plan_valid::*;
use super::super::slot_ownership::*;
use super::super::{WgCtx, WgEpiloguePlan, WgPlan};
use super::tile_owner::*;
use crate::tiled::contraction_eval::*;
use crate::tiled::ctx::TiledVerifyCtx;
use verikernel_model::satisfaction::general::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

use verikernel_model::fragments::warpgroup as wg;

verus! {

pub open spec fn cta(vc: TiledVerifyCtx, c: int) -> WgCtx {
    WgCtx {
        s: vc.s,
        p: vc.p,
        l: vc.l,
        inp: vc.inp,
        base: vc.base,
        mem: vc.mem,
        svc: vc.svc,
        c,
        members: vc.members(c),
    }
}

pub open spec fn owner(plan: WgPlan, pos: Shape) -> (int, int, int) {
    let l = plan.layout;
    let m = l.tile_m as int;
    let n = l.tile_n as int;
    let r = pos[0] % m;
    let j = pos[1] % n;
    let c = (pos[0] / m) * ((l.n_val as int) / n) + pos[1] / n;
    match plan.epilogue {
        WgEpiloguePlan::GlobalStore { .. } => {
            let (cw, lt, a) = wg_global_d_owner(r, j);
            (c, 128 + 128 * cw + lt, a)
        },
        WgEpiloguePlan::TmaStoreS2g { .. } => (c, 128, r * n + j),
    }
}

pub open spec fn position(ctx: WgCtx, plan: WgPlan, r: int, j: int) -> Shape {
    seq![
        ctx.ctx0().coords.cta_y as int * plan.layout.tile_m as int + r,
        ctx.ctx0().coords.cta_x as int * plan.layout.tile_n as int + j,
    ]
}

pub proof fn lemma_grid(vc: TiledVerifyCtx, plan: WgPlan)
    requires
        vc.wf(),
        wg_plan_valid(&vc.s, &vc.p, &vc.l, plan),
    ensures
        ({
            let l = plan.layout;
            let m = l.tile_m as int;
            let n = l.tile_n as int;
            let gx = l.n_val as int / n;
            let gy = l.m_val as int / m;
            &&& 1 <= l.cons_wgs <= 16 && m == 64 * l.cons_wgs && (n == 32 || n == 64)
            &&& l.m_val > 0 && l.n_val > 0 && l.m_val as int % m == 0 && l.n_val as int % n == 0
            &&& block_threads(&vc.l) == l.num_threads && l.num_threads == 128 + 128 * l.cons_wgs
            &&& vc.ctas() == gx * gy && 1 <= gx <= 2147483647 && 1 <= gy <= 65535
            &&& vc.contexts().len() == grid_threads(&vc.l, &vc.inp) > 0
            &&& buffer_shape(&vc.s, &vc.inp, l.out_buf as int) == seq![
                l.m_val as int,
                l.n_val as int,
            ]
        }),
{
    reveal(TiledVerifyCtx::wf);
    reveal(wg_plan_valid);
    reveal(wg_prelude_valid);
    reveal(wg_layout_valid);
    reveal(ContractionSpec::valid);
    reveal(binding);
    reveal(grid_geometry);
    let l = plan.layout;
    assert(buffer_shape(&vc.s, &vc.inp, l.out_buf as int) =~= seq![l.m_val as int, l.n_val as int]);
    let gx = grid_extent_at(&vc.l, &vc.inp, 0);
    let gy = grid_extent_at(&vc.l, &vc.inp, 1);
    assert(vc.ctas() == gx * gy) by (nonlinear_arith)
        requires
            vc.ctas() == gx * gy * 1nat,
    ;
    assert(vc.ctas() * block_threads(&vc.l) > 0) by (nonlinear_arith)
        requires
            gx > 0,
            gy > 0,
            vc.ctas() == gx * gy,
            block_threads(&vc.l) > 0,
    ;
}

pub proof fn lemma_member(vc: TiledVerifyCtx, plan: WgPlan, c: int)
    requires
        vc.wf(),
        wg_plan_valid(&vc.s, &vc.p, &vc.l, plan),
        0 <= c < vc.ctas(),
    ensures
        ({
            let ctx = cta(vc, c);
            let gx = plan.layout.n_val as int / plan.layout.tile_n as int;
            let gy = plan.layout.m_val as int / plan.layout.tile_m as int;
            &&& ctx.wf() && ctx.n_threads() == block_threads(&vc.l)
            &&& ctx.ctx0().params_u64 == ctx.base.params_u64
            &&& ctx.ctx0().coords.cta_x as int == c % gx && ctx.ctx0().coords.cta_y as int == c / gx
            &&& 0 <= c % gx < gx && 0 <= c / gx < gy
        }),
{
    lemma_grid(vc, plan);
    let ctx = cta(vc, c);
    assert(ctx.wf()) by {
        reveal(WgCtx::wf);
        reveal(TiledVerifyCtx::wf);
        reveal(binding);
        reveal(wg_plan_valid);
        reveal(wg_prelude_valid);
        assert(vc.members(c) == cta_members(
            &vc.l,
            grid_contexts(&vc.l, &vc.inp, vc.base, vc.choices),
            c,
        ));
    }
    let b = block_threads(&vc.l) as int;
    let gx = plan.layout.n_val as int / plan.layout.tile_n as int;
    let gy = plan.layout.m_val as int / plan.layout.tile_m as int;
    assert(0 <= c * b && c * b + b <= vc.contexts().len()) by (nonlinear_arith)
        requires
            b > 0,
            0 <= c < vc.ctas(),
            vc.contexts().len() == vc.ctas() * b,
    ;
    assert(ctx.ctx0() == vc.contexts()[c * b]);
    lemma_fundamental_div_mod_converse(c * b, b, c, 0);
    lemma_fundamental_div_mod(c, gx);
    lemma_div_pos_is_pos(c, gx);
    assert(c / gx < gy) by (nonlinear_arith)
        requires
            gx > 0,
            c == gx * (c / gx) + c % gx,
            c % gx >= 0,
            c < gx * gy,
    ;
    lemma_small_mod((c / gx) as nat, gy as nat);
    reveal(wg_plan_valid);
    reveal(wg_layout_valid);
    assert(grid_extent_at(&vc.l, &vc.inp, 0) == gx && grid_extent_at(&vc.l, &vc.inp, 1) == gy);
}

pub proof fn lemma_locate(vc: TiledVerifyCtx, plan: WgPlan, pos: Shape)
    requires
        vc.wf(),
        wg_plan_valid(&vc.s, &vc.p, &vc.l, plan),
        inside(buffer_shape(&vc.s, &vc.inp, plan.layout.out_buf as int), pos),
    ensures
        ({
            let l = plan.layout;
            let c = owner(plan, pos).0;
            let r = pos[0] % (l.tile_m as int);
            let j = pos[1] % (l.tile_n as int);
            &&& 0 <= c < vc.ctas() && 0 <= r < l.tile_m && 0 <= j < l.tile_n
            &&& pos == position(cta(vc, c), plan, r, j)
        }),
{
    lemma_grid(vc, plan);
    let l = plan.layout;
    let m = l.tile_m as int;
    let n = l.tile_n as int;
    lemma_wg_2d_cta_grid_owner(l.m_val as int, l.n_val as int, m, n, pos[0], pos[1]);
    let c = owner(plan, pos).0;
    lemma_member(vc, plan, c);
    assert(pos =~= position(cta(vc, c), plan, pos[0] % m, pos[1] % n));
}

pub proof fn lemma_inverse(vc: TiledVerifyCtx, plan: WgPlan, c: int, r: int, j: int)
    requires
        vc.wf(),
        wg_plan_valid(&vc.s, &vc.p, &vc.l, plan),
        0 <= c < vc.ctas(),
        0 <= r < plan.layout.tile_m,
        0 <= j < plan.layout.tile_n,
    ensures
        ({
            let pos = position(cta(vc, c), plan, r, j);
            &&& inside(buffer_shape(&vc.s, &vc.inp, plan.layout.out_buf as int), pos)
            &&& owner(plan, pos).0 == c
            &&& pos[0] % (plan.layout.tile_m as int) == r && pos[1] % (plan.layout.tile_n as int)
                == j
        }),
{
    lemma_grid(vc, plan);
    lemma_member(vc, plan, c);
    let l = plan.layout;
    let m = l.tile_m as int;
    let n = l.tile_n as int;
    let gx = l.n_val as int / n;
    let gy = l.m_val as int / m;
    let pos = position(cta(vc, c), plan, r, j);
    lemma_fundamental_div_mod(c, gx);
    lemma_fundamental_div_mod(l.m_val as int, m);
    lemma_fundamental_div_mod(l.n_val as int, n);
    lemma_fundamental_div_mod_converse(pos[0], m, c / gx, r);
    lemma_fundamental_div_mod_converse(pos[1], n, c % gx, j);
    assert(0 <= pos[0] < l.m_val && 0 <= pos[1] < l.n_val) by (nonlinear_arith)
        requires
            pos[0] == c / gx * m + r,
            pos[1] == c % gx * n + j,
            0 <= r < m,
            0 <= j < n,
            0 <= c / gx < gy,
            0 <= c % gx < gx,
            l.m_val == m * gy,
            l.n_val == n * gx,
    ;
    assert(c == c / gx * gx + c % gx) by (nonlinear_arith)
        requires
            c == gx * (c / gx) + c % gx,
    ;
    assert forall|i: int| 0 <= i < 2 implies 0 <= #[trigger] pos[i] < buffer_shape(
        &vc.s,
        &vc.inp,
        l.out_buf as int,
    )[i] by {
        assert(i == 0 || i == 1);
    }
}

pub proof fn lemma_global_inverse(vc: TiledVerifyCtx, plan: WgPlan, c: int, ct: int, k: int)
    requires
        vc.wf(),
        wg_plan_valid(&vc.s, &vc.p, &vc.l, plan),
        0 <= c < vc.ctas(),
        plan.epilogue is GlobalStore,
        0 <= ct < plan.layout.cons_threads(),
        0 <= k < plan.layout.num_acc(),
    ensures
        ({
            let (row, col) = wg_cell_coord(cta(vc, c), plan, ct, k);
            let pos = seq![row, col];
            &&& inside(buffer_shape(&vc.s, &vc.inp, plan.layout.out_buf as int), pos)
            &&& owner(plan, pos) == (c, 128 + ct, k)
        }),
{
    lemma_grid(vc, plan);
    let l = plan.layout;
    let p = (ct / 128, ct % 128, k);
    let (dr, j) = wg::d_coord(ct % 128, k);
    let r = 64 * (ct / 128) + dr;
    lemma_wg_d_coord_injective(l.cons_wgs as int, l.tile_n as int, p, p);
    lemma_inverse(vc, plan, c, r, j);
    lemma_wg_global_owner_bijection(l.cons_wgs as int, l.tile_n as int, r, j);
    lemma_wg_d_coord_injective(l.cons_wgs as int, l.tile_n as int, p, wg_global_d_owner(r, j));
    let (row, col) = wg_cell_coord(cta(vc, c), plan, ct, k);
    assert(seq![row, col] =~= position(cta(vc, c), plan, r, j));
}

} // verus!
