//! Pure CTA warpgroup register-sum conservation lemmas (`spec_cta_wg_reg_sum` and
//! `spec_setmaxnreg_pre_ok`) for `cta_initial` and Producer WG 0 `SetMaxNReg(dec)`.
use super::super::plan_valid::*;
use super::super::slot_inv_ring::*;
use super::super::{WgCtx, WgPlan};
use crate::concurrency::reg_budget::spec_cta_reg_budget;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

/// An empty `wg_reg_cap` map sums to `k * 128 * base` across warpgroups `0..k`.
pub proof fn lemma_wg_reg_sum_empty(k: nat, base: nat)
    ensures
        spec_cta_wg_reg_sum(Map::empty(), k, base) == k * 128 * base,
    decreases k,
{
    reveal(spec_cta_wg_reg_sum);
    reveal(spec_wg_regs);
    if k == 0 {
        assert(k * 128 * base == 0) by (nonlinear_arith)
            requires
                k == 0,
        ;
    } else {
        lemma_wg_reg_sum_empty((k - 1) as nat, base);
        assert(!Map::<nat, nat>::empty().dom().contains((k - 1) as nat));
        assert(128 * base + ((k - 1) as nat) * 128 * base == k * 128 * base) by (nonlinear_arith)
            requires
                k > 0,
        ;
    }
}

/// Upper bound on `spec_cta_wg_reg_sum(cap, k, base)` when `cap[0] == prod_regs` and
/// every `1 <= wg < k` has `spec_wg_regs(cap, wg, base) <= cons_regs`.
pub proof fn lemma_wg_reg_sum_dec_bound(
    cap: Map<nat, nat>,
    k: nat,
    base: nat,
    prod_regs: nat,
    cons_regs: nat,
)
    requires
        k >= 1,
        base <= cons_regs,
        cap.dom().contains(0nat),
        cap[0nat] == prod_regs,
        forall|wg: nat| 1 <= wg < k && #[trigger] cap.dom().contains(wg) ==> cap[wg] == cons_regs,
    ensures
        spec_cta_wg_reg_sum(cap, k, base) <= 128 * prod_regs + ((k - 1) as nat) * 128 * cons_regs,
    decreases k,
{
    reveal(spec_cta_wg_reg_sum);
    reveal(spec_wg_regs);
    if k == 1 {
        assert(spec_cta_wg_reg_sum(cap, 0nat, base) == 0nat);
    } else {
        lemma_wg_reg_sum_dec_bound(cap, (k - 1) as nat, base, prod_regs, cons_regs);
        let top = (k - 1) as nat;
        assert(spec_wg_regs(cap, top, base) <= cons_regs);
        assert(128 * spec_wg_regs(cap, top, base) + (128 * prod_regs + ((k - 2) as nat) * 128
            * cons_regs) <= 128 * prod_regs + ((k - 1) as nat) * 128 * cons_regs)
            by (nonlinear_arith)
            requires
                spec_wg_regs(cap, top, base) <= cons_regs,
                k >= 2,
        ;
    }
}

/// Net-neutral split arithmetic: `cons_wgs * (cons_regs - base) <= base - prod_regs`
/// implies `128 * prod_regs + cons_wgs * 128 * cons_regs <= (1 + cons_wgs) * 128 * base`.
pub proof fn lemma_net_neutral_sum_le_initial(
    cons_wgs: nat,
    base: nat,
    prod_regs: nat,
    cons_regs: nat,
)
    requires
        prod_regs < base && base < cons_regs,
        (cons_wgs as int) * ((cons_regs as int) - (base as int)) <= (base as int) - (
        prod_regs as int),
    ensures
        128 * prod_regs + cons_wgs * 128 * cons_regs <= (1 + cons_wgs) * 128 * base,
{
    assert(128 * (prod_regs as int) + (cons_wgs as int) * 128 * (cons_regs as int) <= (1 + (
    cons_wgs as int)) * 128 * (base as int)) by (nonlinear_arith)
        requires
            (cons_wgs as int) * ((cons_regs as int) - (base as int)) <= (base as int) - (
            prod_regs as int),
    ;
}

/// Inserting Producer WG 0's `prod_regs` into `pre.wg_reg_cap` satisfies
/// `spec_setmaxnreg_pre_ok` and preserves `spec_wgmma_reg_cap_ok` for all consumer WGs.
pub proof fn lemma_prod_dec_setmaxnreg_pre_ok(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    g: super::super::slot_inv_base::WgGhost,
)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_reg_inv(ctx, plan, pre, g),
        !g.wg_reg_done[0],
        ctx.n_threads() == plan.layout.num_threads as nat,
    ensures
        spec_setmaxnreg_pre_ok(&ctx.l, pre, ctx.n_threads(), 0, plan.layout.prod_regs, false),
        ({
            let next_cap = pre.wg_reg_cap.insert(0nat, plan.layout.prod_regs as nat);
            &&& spec_cta_wg_reg_sum(next_cap, plan.layout.n_wgs(), plan.layout.base_regs as nat)
                <= spec_cta_reg_budget(ctx.l.target_arch)
            &&& (forall|wg: nat|
                1 <= wg < plan.layout.n_wgs() && g.wg_reg_done[wg as int] ==> (
                #[trigger] spec_wgmma_reg_cap_ok(
                    &ctx.l,
                    ctx.lines(),
                    next_cap,
                    wg,
                    plan.layout.tile_n as int,
                )))
        }),
{
    reveal(wg_plan_valid);
    reveal(wg_layout_valid);
    reveal(wg_reg_inv);
    reveal(spec_setmaxnreg_pre_ok);
    reveal(spec_wg_regs);
    reveal(spec_wgmma_reg_cap_ok);
    let lay = plan.layout;
    let base = lay.base_regs as nat;
    let prod = lay.prod_regs as nat;
    let cons = lay.cons_regs as nat;
    let cw = lay.cons_wgs as nat;
    let n_wgs = lay.n_wgs();
    let n = ctx.n_threads();
    assert(n == n_wgs * 128 && n % 128 == 0 && n / 128 == n_wgs) by (nonlinear_arith)
        requires
            n == (1 + cw) * 128,
            n_wgs == 1 + cw,
    ;
    assert(24 <= base <= 256 && base % 8 == 0) by {
        assert(prod < base && base < cons);
        assert(24 <= prod && cons <= 256);
    };
    let next_cap = pre.wg_reg_cap.insert(0nat, prod);
    assert(!pre.wg_reg_cap.dom().contains(0nat));
    lemma_wg_reg_sum_dec_bound(next_cap, n_wgs, base, prod, cons);
    lemma_net_neutral_sum_le_initial(cw, base, prod, cons);
    assert(n_wgs * 128 * base <= spec_cta_reg_budget(ctx.l.target_arch)) by (nonlinear_arith)
        requires
            n_wgs == 1 + cw,
            ((1 + (cw as int)) * 128) * (base as int) <= (spec_cta_reg_budget(
                ctx.l.target_arch,
            ) as int),
    ;
    assert forall|wg: nat| 1 <= wg < n_wgs && g.wg_reg_done[wg as int] implies (
    #[trigger] spec_wgmma_reg_cap_ok(&ctx.l, ctx.lines(), next_cap, wg, lay.tile_n as int)) by {
        assert(next_cap.dom().contains(wg) && next_cap[wg] == pre.wg_reg_cap[wg]);
        assert(spec_wgmma_reg_cap_ok(&ctx.l, ctx.lines(), pre.wg_reg_cap, wg, lay.tile_n as int));
    };
}

} // verus!
