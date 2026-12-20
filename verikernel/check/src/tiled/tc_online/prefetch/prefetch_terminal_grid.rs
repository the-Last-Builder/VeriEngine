//! Coordinates of the CTA that owns a cell in the two-dimensional output grid.
use super::prefetch_layout::*;
use super::prefetch_plan::*;
use super::prefetch_plan_body::*;
use super::prefetch_ring::*;
use super::prefetch_ring_init::*;
use super::prefetch_step_epi_geometry::*;
use crate::tiled::contraction_eval::*;
use crate::tiled::ctx::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::Storage;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// The execution environment of CTA `c` for the given binding and service.
pub open spec fn pf_cta_env(vc: TiledVerifyCtx, plan: &PrefetchPlan, c: int) -> PfStepEnv {
    PfStepEnv {
        rc: PfRingCtx {
            s: vc.s,
            l: vc.l,
            cs: plan.cs,
            inp: vc.inp,
            place: vc.place(c),
            ctx0: vc.members(c)[0],
            mem: vc.mem,
            lay: plan.lay,
        },
        svc: vc.svc,
        c,
        lines: vc.lines(),
        contexts: vc.members(c),
    }
}

pub(super) open spec fn pf_terminal_layout(lay: PrefetchLayout) -> bool {
    if lay.is_tma_epi() {
        &&& lay.num_threads == 128 && lay.tile_m == 64
        &&& lay.tile_n == 64 * lay.n_blks
        &&& lay.tile_n == 64 || lay.tile_n == 128 || lay.tile_n == 256
    } else {
        lay.num_threads == 32 && lay.tile_m == 32 && lay.tile_n == 32
    }
}

pub(super) open spec fn pf_terminal_grid(vc: TiledVerifyCtx, plan: &PrefetchPlan) -> bool {
    let lay = plan.lay;
    let gx = grid_extent_at(&vc.l, &vc.inp, 0);
    let gy = grid_extent_at(&vc.l, &vc.inp, 1);
    &&& pf_terminal_layout(lay)
    &&& (plan.flavor is WgmmaTmaEpi) == lay.is_tma_epi()
    &&& block_threads(&vc.l) == lay.num_threads && vc.l.block == [lay.num_threads, 1u32, 1u32]
    &&& 0 < gx <= u32::MAX && 0 < gy <= u32::MAX && grid_extent_at(&vc.l, &vc.inp, 2) == 1
    &&& vc.ctas() == gy * gx
    &&& gx == lay.n_val / lay.tile_n && gy == lay.m_val / lay.tile_m
    &&& lay.n_val == gx * lay.tile_n && lay.m_val == gy * lay.tile_m
    &&& vc.contexts().len() == grid_threads(&vc.l, &vc.inp) > 0
    &&& lay.out_buf < vc.s.domain.buffers@.len()
    &&& buffer_dtype_at(&vc.s, lay.out_buf as int) == Storage::Bf16
    &&& buffer_shape(&vc.s, &vc.inp, lay.out_buf as int) == seq![lay.m_val as int, lay.n_val as int]
}

pub(super) proof fn lemma_pf_terminal_grid(vc: TiledVerifyCtx, plan: &PrefetchPlan)
    requires
        vc.wf(),
        pf_plan_valid(plan, &vc.s, &vc.p, &vc.l, vc.lines()),
    ensures
        pf_terminal_grid(vc, plan),
{
    let lay = plan.lay;
    assert(lay.valid(&vc.s, &vc.l, &plan.cs) && (plan.flavor is WgmmaTmaEpi) == lay.is_tma_epi())
        by {
        reveal(PrefetchPlan::geo_valid);
    }
    reveal(TiledVerifyCtx::wf);
    assert(input_valid(&vc.s, &vc.inp)) by {
        reveal(binding);
    }
    let gx = grid_extent_at(&vc.l, &vc.inp, 0);
    let gy = grid_extent_at(&vc.l, &vc.inp, 1);
    assert(1 <= gx <= u32::MAX && 1 <= gy <= u32::MAX) by {
        reveal(grid_geometry);
    }
    reveal(PrefetchLayout::valid);
    assert(eval_dims(plan.cs.batch_dims@, &vc.inp) =~= Seq::<int>::empty());
    assert(pf_terminal_layout(lay));
    lemma_fundamental_div_mod(lay.m_val as int, lay.tile_m as int);
    lemma_fundamental_div_mod(lay.n_val as int, lay.tile_n as int);
    let gz = grid_extent_at(&vc.l, &vc.inp, 2);
    assert(gz == 1);
    assert(vc.ctas() == gx * gy * gz);
    assert(vc.ctas() == gy * gx) by (nonlinear_arith)
        requires
            gz == 1,
            vc.ctas() == gx * gy * gz,
    ;
    assert(gx == lay.n_val / lay.tile_n && gy == lay.m_val / lay.tile_m);
    assert(lay.m_val == gy * lay.tile_m && lay.n_val == gx * lay.tile_n);
    assert(buffer_shape(&vc.s, &vc.inp, lay.out_buf as int) == seq![
        lay.m_val as int,
        lay.n_val as int,
    ]);
    assert(buffer_dtype_at(&vc.s, lay.out_buf as int) == Storage::Bf16);
    assert(grid_threads(&vc.l, &vc.inp) > 0) by (nonlinear_arith)
        requires
            gx >= 1 && gy >= 1 && lay.num_threads > 0,
            grid_threads(&vc.l, &vc.inp) == vc.ctas() * lay.num_threads,
            vc.ctas() == gy * gx,
    ;
}

/// Split a linear position into a quotient within the grid and an in-tile offset.
proof fn lemma_pf_split(i: int, n: int, d: int)
    requires
        0 < n,
        0 < d,
        0 <= i < n * d,
    ensures
        0 <= i / d < n,
        0 <= i % d < d,
        i == (i / d) * d + i % d,
{
    lemma_fundamental_div_mod(i, d);
    lemma_mod_bound(i, d);
    assert(0 <= i / d < n) by (nonlinear_arith)
        requires
            i == d * (i / d) + i % d,
            0 <= i % d < d,
            0 < d,
            0 <= i < n * d,
    ;
}

proof fn lemma_pf_join(q: int, r: int, n: int, d: int)
    requires
        0 <= q < n,
        0 <= r < d,
    ensures
        0 <= q * d + r < n * d,
        (q * d + r) / d == q,
        (q * d + r) % d == r,
{
    lemma_fundamental_div_mod_converse(q * d + r, d, q, r);
    assert(0 <= q * d + r < n * d) by (nonlinear_arith)
        requires
            0 <= q < n,
            0 <= r < d,
    ;
}

pub(super) proof fn lemma_pf_member(vc: TiledVerifyCtx, plan: &PrefetchPlan, c: int)
    requires
        pf_terminal_grid(vc, plan),
        0 <= c < vc.ctas(),
    ensures
        ({
            let ctx = vc.members(c)[0];
            let gx = grid_extent_at(&vc.l, &vc.inp, 0) as int;
            let gy = grid_extent_at(&vc.l, &vc.inp, 1) as int;
            let b = block_threads(&vc.l) as int;
            &&& 0 <= c * b && c * b + b <= vc.contexts().len()
            &&& vc.members(c).len() == plan.lay.num_threads
            &&& ctx.params_u32 == vc.base.params_u32
            &&& ctx.params_u64 == vc.base.params_u64
            &&& ctx.coords.cta_x == c % gx && ctx.coords.cta_x < gx
            &&& ctx.coords.cta_y == c / gx && ctx.coords.cta_y < gy
            &&& ctx.coords.cta_z == 0
            &&& c == (ctx.coords.cta_y as int) * gx + ctx.coords.cta_x
        }),
{
    let gx = grid_extent_at(&vc.l, &vc.inp, 0) as int;
    let gy = grid_extent_at(&vc.l, &vc.inp, 1) as int;
    let b = block_threads(&vc.l) as int;
    assert(vc.ctas() == gy * gx);
    lemma_pf_split(c, gy, gx);
    lemma_small_mod((c / gx) as nat, gy as nat);
    lemma_basic_div(c, gx * gy);
    lemma_pf_join(c, 0, vc.ctas() as int, b);
    assert(c * b + b <= grid_threads(&vc.l, &vc.inp)) by (nonlinear_arith)
        requires
            0 <= c < vc.ctas(),
            b > 0,
            grid_threads(&vc.l, &vc.inp) == vc.ctas() * b,
    ;
    assert(vc.members(c)[0] == vc.contexts()[c * b]);
}

pub open spec fn pf_output_cta(lay: PrefetchLayout, pos: Shape) -> int {
    (pos[0] / (lay.tile_m as int)) * ((lay.n_val as int) / (lay.tile_n as int)) + pos[1] / (
    lay.tile_n as int)
}

pub(super) open spec fn pf_tile_pos(rc: PfRingCtx, r: int, j: int) -> Shape {
    seq![pf_row(rc, r), pf_col(rc, j)]
}

/// Every in-bounds position has an owner in the grid.
pub(super) proof fn lemma_pf_locate(vc: TiledVerifyCtx, plan: &PrefetchPlan, pos: Shape)
    requires
        pf_terminal_grid(vc, plan),
        inside(buffer_shape(&vc.s, &vc.inp, plan.lay.out_buf as int), pos),
    ensures
        ({
            let c = pf_output_cta(plan.lay, pos);
            let rc = pf_cta_env(vc, plan, c).rc;
            let r = pos[0] % (plan.lay.tile_m as int);
            let j = pos[1] % (plan.lay.tile_n as int);
            &&& 0 <= c < vc.ctas()
            &&& pf_in_tile(rc, r, j)
            &&& pos == pf_tile_pos(rc, r, j)
        }),
{
    let tm = plan.lay.tile_m as int;
    let tn = plan.lay.tile_n as int;
    let gx = grid_extent_at(&vc.l, &vc.inp, 0) as int;
    let gy = grid_extent_at(&vc.l, &vc.inp, 1) as int;
    lemma_pf_split(pos[0], gy, tm);
    lemma_pf_split(pos[1], gx, tn);
    lemma_pf_join(pos[0] / tm, pos[1] / tn, gy, gx);
    let c = pf_output_cta(plan.lay, pos);
    assert(c == (pos[0] / tm) * gx + pos[1] / tn);
    assert(0 <= c < gy * gx);
    lemma_pf_member(vc, plan, c);
    assert(pos =~= pf_tile_pos(pf_cta_env(vc, plan, c).rc, pos[0] % tm, pos[1] % tn));
}

/// Conversely, every in-tile cell belongs to this CTA and shares the grid binding.
pub(super) proof fn lemma_pf_tile_pos(
    vc: TiledVerifyCtx,
    plan: &PrefetchPlan,
    c: int,
    r: int,
    j: int,
)
    requires
        pf_terminal_grid(vc, plan),
        0 <= c < vc.ctas(),
        pf_in_tile(pf_cta_env(vc, plan, c).rc, r, j),
    ensures
        ({
            let rc = pf_cta_env(vc, plan, c).rc;
            let pos = pf_tile_pos(rc, r, j);
            let out = plan.lay.out_buf;
            &&& inside(buffer_shape(&vc.s, &vc.inp, out as int), pos)
            &&& pf_output_cta(plan.lay, pos) == c
            &&& pos[0] % (plan.lay.tile_m as int) == r
            &&& pos[1] % (plan.lay.tile_n as int) == j
            &&& pf_local_addr(rc, r, j) == cell_address(&vc.s, &vc.inp, vc.base, out, pos)
        }),
{
    lemma_pf_member(vc, plan, c);
    let coords = vc.members(c)[0].coords;
    lemma_pf_join(
        coords.cta_y as int,
        r,
        grid_extent_at(&vc.l, &vc.inp, 1) as int,
        plan.lay.tile_m as int,
    );
    lemma_pf_join(
        coords.cta_x as int,
        j,
        grid_extent_at(&vc.l, &vc.inp, 0) as int,
        plan.lay.tile_n as int,
    );
}

/// The grid and each member use the same parameters for every buffer and cell.
proof fn lemma_pf_member_binding(vc: TiledVerifyCtx, ctx: ThreadContext)
    requires
        binding(&vc.s, &vc.l, &vc.inp, vc.base, vc.mem),
        ctx.params_u32 == vc.base.params_u32,
        ctx.params_u64 == vc.base.params_u64,
    ensures
        binding(&vc.s, &vc.l, &vc.inp, ctx, vc.mem),
{
    reveal(binding);
    let s = &vc.s;
    let l = &vc.l;
    let inp = &vc.inp;
    assert forall|b: u32| b < s.domain.buffers@.len() implies #[trigger] buffer_interval(
        s,
        l,
        inp,
        ctx,
        b,
    ) by {
        assert(buffer_interval(s, l, inp, vc.base, b));
    }
}

/// Establish `pf_step_env_ok` for CTA `c` under a well-formed grid verification context.
pub(super) proof fn lemma_pf_cta_env_ok(vc: TiledVerifyCtx, plan: &PrefetchPlan, c: int)
    requires
        vc.wf(),
        pf_plan_valid(plan, &vc.s, &vc.p, &vc.l, vc.lines()),
        0 <= c < vc.ctas(),
    ensures
        pf_step_env_ok(pf_cta_env(vc, plan, c)),
{
    lemma_pf_terminal_grid(vc, plan);
    lemma_pf_member(vc, plan, c);
    let se = pf_cta_env(vc, plan, c);
    let b = plan.lay.num_threads as int;
    let gx = grid_extent_at(&vc.l, &vc.inp, 0) as int;
    let gy = grid_extent_at(&vc.l, &vc.inp, 1) as int;
    assert(plan.lay.valid(&vc.s, &vc.l, &plan.cs)) by {
        reveal(PrefetchPlan::geo_valid);
    }
    assert(verikernel_model::launch::placement::general_admissible(&vc.l, se.rc.place) && binding(
        &vc.s,
        &vc.l,
        &vc.inp,
        vc.base,
        vc.mem,
    )) by {
        reveal(TiledVerifyCtx::wf);
    }
    lemma_pf_member_binding(vc, se.rc.ctx0);

    // The divisor for tid_z is the entire one-dimensional block.
    let bx = vc.l.block[0] as nat;
    let by = vc.l.block[1] as nat;
    assert(bx * by == b) by (nonlinear_arith)
        requires
            bx == b,
            by == 1,
    ;
    lemma_small_mod(0nat, by);
    lemma_pf_split(c, gy, gx);
    lemma_small_mod((c / gx) as nat, gy as nat);
    lemma_basic_div(c, gx * gy);
    assert forall|t: int| 0 <= t < se.contexts.len() implies {
        let ct = #[trigger] se.contexts[t];
        &&& ct.coords.cta_x == se.rc.ctx0.coords.cta_x
        &&& ct.coords.cta_y == se.rc.ctx0.coords.cta_y
        &&& ct.coords.cta_z == 0
        &&& ct.coords.tid_x == t as nat
        &&& ct.coords.tid_y == 0 && ct.coords.tid_z == 0
        &&& ct.coords.lane_id == (t % 32) as nat
        &&& ct.params_u32 == se.rc.ctx0.params_u32
        &&& ct.params_u64 == se.rc.ctx0.params_u64
        &&& ct.target_arch == se.rc.l.target_arch
    } by {
        lemma_pf_join(c, t, vc.ctas() as int, b);
        let i = (c * b + t) as nat;
        let ct = se.contexts[t];
        assert(ct == vc.contexts()[i as int]);
        assert(i < grid_threads(&vc.l, &vc.inp));
        assert(ct == grid_context(&vc.l, &vc.inp, vc.base, i, vc.choices));
        assert(i / block_threads(&vc.l) == c && i % block_threads(&vc.l) == t);
        lemma_small_mod(t as nat, b as nat);
        lemma_basic_div(t, b);
        lemma_mod_bound(t, 32);
        assert(0 <= t < 128 && 0 <= t % 32 < 32);
    }
}

} // verus!
