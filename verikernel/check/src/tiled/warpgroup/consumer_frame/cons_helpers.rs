//! Shared small consumer/drain projection helpers: layout dimensions, optional C TensorMap
//! parameter domain, boolean false-counter lemmas, and empty-pending-WGMMA projection.
use super::super::plan_geo::*;
use super::super::plan_valid::*;
use super::super::slot_inv_base::*;
use super::super::{WgCtx, WgEpiloguePlan, WgPlan};
use verikernel_model::launch::CoreParamKind;
use verikernel_model::satisfaction::binding;
use verikernel_model::satisfaction::general::*;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// Isolated layout dimension facts from `wg_layout_valid` + `lemma_wg_plan_env_valid`.
pub proof fn lemma_wg_layout_dims(ctx: WgCtx, plan: WgPlan)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
    ensures
        plan.layout.cons_wgs >= 1,
        plan.layout.stages >= 2,
        plan.layout.k_steps >= 1,
        plan.layout.cons_threads() == 128 * (plan.layout.cons_wgs as nat),
        plan.layout.num_threads as nat == ctx.n_threads(),
        ctx.n_threads() == 128 + plan.layout.cons_threads(),
        plan.layout.n_wgs() == 1 + (plan.layout.cons_wgs as nat),
        plan.layout.trips() > 0,
{
    assert(plan.layout.cons_wgs >= 1 && plan.layout.stages >= 2 && plan.layout.k_steps >= 1
        && plan.layout.num_threads == (1 + plan.layout.cons_wgs) * 128 && plan.layout.k_val > 0
        && plan.layout.tile_k == 16 * plan.layout.k_steps && plan.layout.k_val % (
    plan.layout.tile_k as u64) == 0) by {
        reveal(wg_plan_valid);
        reveal(wg_layout_valid);
    }
    lemma_wg_plan_env_valid(ctx, plan, 0, 0);
    let lay = plan.layout;
    lemma_fundamental_div_mod(lay.k_val as int, lay.tile_k as int);
    assert(lay.trips() > 0) by (nonlinear_arith)
        requires
            lay.k_val > 0,
            lay.tile_k >= 16,
            lay.k_val % (lay.tile_k as u64) == 0,
            lay.k_val as int == (lay.tile_k as int) * (lay.k_val as int / (lay.tile_k as int)) + (
            lay.k_val as int % (lay.tile_k as int)),
            lay.trips() == (lay.k_val as nat) / (lay.tile_k as nat),
    ;
}

/// Optional C-tile TensorMap parameter ID (for `TmaStoreS2g`) is in `ctx.members[t].params_u64`.
pub proof fn lemma_wg_c_param_in_dom(ctx: WgCtx, plan: WgPlan, t: int)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        0 <= t < ctx.n_threads(),
    ensures
        match wg_plan_c_param_id(plan) {
            Some(pid) => ctx.members[t].params_u64.dom().contains(pid),
            None => true,
        },
{
    lemma_wg_layout_dims(ctx, plan);
    lemma_wg_plan_env_valid(ctx, plan, t, 0);
    match plan.epilogue {
        WgEpiloguePlan::GlobalStore { .. } => {},
        WgEpiloguePlan::TmaStoreS2g { c_map_id, c_param_id, .. } => {
            assert((c_param_id as int) < ctx.l.params@.len()
                && ctx.l.params@[c_param_id as int].param_id == c_param_id
                && ctx.l.params@[c_param_id as int].kind == (CoreParamKind::TensorMap {
                map_id: c_map_id,
            })) by {
                reveal(wg_plan_valid);
                reveal(wg_layout_valid);
            }
            assert(ctx.base.params_u64.dom().contains(c_param_id)) by {
                reveal(WgCtx::wf);
                reveal(binding);
                let _ = ctx.l.params@[c_param_id as int];
            }
        },
    }
}

/// `wg_count_false(bs) <= bs.len()`.
pub proof fn lemma_wg_count_false_le(bs: Seq<bool>)
    ensures
        wg_count_false(bs) <= bs.len(),
    decreases bs.len(),
{
    if bs.len() > 0 {
        lemma_wg_count_false_le(bs.drop_last());
    }
}

/// Ring barrier address alignment and `placement::general_binding` containment for `full[si]` / `empty[si]`.
pub proof fn lemma_wg_ring_bar_bound(ctx: WgCtx, plan: WgPlan, si: nat, is_full: bool)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        si < plan.layout.stages as nat,
    ensures
        ({
            let lay = plan.layout;
            let rid = if is_full {
                lay.full_region
            } else {
                lay.empty_region
            };
            let addr = if is_full {
                lay.full_bar_addr(&ctx.l, ctx.place(), si)
            } else {
                lay.empty_bar_addr(&ctx.l, ctx.place(), si)
            };
            &&& addr % 8 == 0
            &&& verikernel_model::launch::placement::general_binding(
                &ctx.l,
                ctx.place(),
                rid,
            ) matches Some(r) && r.base <= addr && addr + 8 <= r.base + r.bytes
        }),
{
    lemma_wg_layout_dims(ctx, plan);
    lemma_wg_plan_env_valid(ctx, plan, 0, 0);
    let lay = plan.layout;
    let stgs = lay.stages as nat;
    let rid = if is_full {
        lay.full_region
    } else {
        lay.empty_region
    };
    assert(wg_shared_region_ok(&ctx.l, rid, true, 8, stgs * 8, 1048576)) by {
        reveal(wg_plan_valid);
        reveal(wg_layout_valid);
    }
    lemma_wg_shared_binding(&ctx.l, ctx.place(), rid, 8, stgs * 8, 1048576);
    let r = verikernel_model::launch::placement::general_binding(&ctx.l, ctx.place(), rid)->Some_0;
    let addr = (r.base as int) + (si as int) * 8;
    lemma_fundamental_div_mod(r.base as int, 8);
    let q = (r.base as int) / 8;
    assert(addr == (q + (si as int)) * 8) by (nonlinear_arith)
        requires
            r.base as int == q * 8,
            addr == (r.base as int) + (si as int) * 8,
    ;
    lemma_mod_multiples_basic(q + (si as int), 8);
}

/// Flipping one `false` entry of `bs` to `true` decrements `wg_count_false` by 1.
pub proof fn lemma_wg_count_false_flip(bs: Seq<bool>, idx: int)
    requires
        0 <= idx < bs.len(),
        !bs[idx],
    ensures
        wg_count_false(bs) >= 1,
        wg_count_false(bs.update(idx, true)) == wg_count_false(bs) - 1,
    decreases bs.len(),
{
    let n = bs.len();
    let bs2 = bs.update(idx, true);
    if idx == n - 1 {
        assert(bs2.drop_last() =~= bs.drop_last());
    } else {
        assert(bs2.drop_last() =~= bs.drop_last().update(idx, true));
        assert(bs2.last() == bs.last());
        lemma_wg_count_false_flip(bs.drop_last(), idx);
    }
}

/// If `wg_count_false(bs) == 0`, every entry of `bs` is `true`.
pub proof fn lemma_wg_count_false_zero(bs: Seq<bool>)
    requires
        wg_count_false(bs) == 0,
    ensures
        forall|i: int| 0 <= i < bs.len() ==> bs[i],
    decreases bs.len(),
{
    if bs.len() > 0 {
        lemma_wg_count_false_zero(bs.drop_last());
        assert(forall|i: int| 0 <= i < bs.len() - 1 ==> bs.drop_last()[i] == #[trigger] bs[i]);
    }
}

/// Converse of `lemma_pending_filter_empty`: if `pending.filter(|pw| pw.warpgroup == wg).len() == 0`,
/// no entry in `pending` belongs to warpgroup `wg`.
pub proof fn lemma_wg_filter_empty_implies_none(pending: Seq<PendingWgmma>, wg: nat)
    requires
        pending.filter(|pw: PendingWgmma| pw.warpgroup == wg).len() == 0,
    ensures
        forall|i: int| 0 <= i < pending.len() ==> (#[trigger] pending[i]).warpgroup != wg,
    decreases pending.len(),
{
    reveal(Seq::filter);
    if pending.len() > 0 {
        let pred = |pw: PendingWgmma| pw.warpgroup == wg;
        let prev = pending.drop_last();
        let last = pending.last();
        assert(!pred(last));
        assert(pending.filter(pred) == prev.filter(pred));
        lemma_wg_filter_empty_implies_none(prev, wg);
        assert forall|i: int| 0 <= i < pending.len() implies (#[trigger] pending[i]).warpgroup
            != wg by {
            if i < prev.len() {
                assert(prev[i] == pending[i]);
            }
        }
    }
}

/// Frame preservation of `wg_tile_a_loaded` and `wg_tile_b_loaded` for slot `si = k % stages`
/// when `smem`, `smem_ideal`, `smem_last_write`, `smem_unpublished_generic`, and `smem_tma_sync`
/// are unchanged on `[sa, sa + a_bytes) U [sb, sb + b_bytes)`.
pub proof fn lemma_wg_tiles_preserved(
    ctx: WgCtx,
    plan: WgPlan,
    k: nat,
    pre: CtaState,
    post: CtaState,
)
    requires
        plan.layout.stages >= 2,
        ({
            let lay = plan.layout;
            let si = k % (lay.stages as nat);
            let sa = lay.slot_a_addr(&ctx.l, ctx.place(), si);
            let sb = lay.slot_b_addr(&ctx.l, ctx.place(), si);
            forall|a: int|
                (sa <= a < sa + (lay.a_bytes as int) || sb <= a < sb + (lay.b_bytes as int)) ==> {
                    &&& (#[trigger] post.smem.get(a)) == pre.smem.get(a)
                    &&& post.smem_ideal.get(a) == pre.smem_ideal.get(a)
                    &&& post.smem_last_write.get(a) == pre.smem_last_write.get(a)
                    &&& post.smem_unpublished_generic.get(a) == pre.smem_unpublished_generic.get(a)
                    &&& post.smem_tma_sync.get(a) == pre.smem_tma_sync.get(a)
                }
        }),
    ensures
        wg_tile_a_loaded(ctx, plan, k, pre) ==> wg_tile_a_loaded(ctx, plan, k, post),
        wg_tile_b_loaded(ctx, plan, k, pre) ==> wg_tile_b_loaded(ctx, plan, k, post),
{
    reveal(wg_tile_a_loaded);
    reveal(wg_tile_b_loaded);
    let lay = plan.layout;
    let si = k % (lay.stages as nat);
    let lap = k / (lay.stages as nat);
    let sa = lay.slot_a_addr(&ctx.l, ctx.place(), si);
    let sb = lay.slot_b_addr(&ctx.l, ctx.place(), si);
    let fm = lay.full_bar_addr(&ctx.l, ctx.place(), si);
    if wg_tile_a_loaded(ctx, plan, k, pre) {
        assert forall|a: int| sa <= a < sa + (lay.a_bytes as int) implies {
            &&& #[trigger] post.smem.dom().contains(a)
            &&& !post.smem_unpublished_generic.dom().contains(a)
            &&& !post.smem_last_write.dom().contains(a)
            &&& post.smem_tma_sync.get(a) == Some((fm, lap))
        } by {
            assert(pre.smem.dom().contains(a) && post.smem.get(a) == pre.smem.get(a));
        }
        assert forall|row: int, kk: int|
            0 <= row < (lay.tile_m as int) && 0 <= kk < (lay.tile_k as int) implies {
            let pos = seq![
                (ctx.ctx0().coords.cta_y as int) * (lay.tile_m as int) + row,
                (k as int) * (lay.tile_k as int) + kk,
            ];
            let ga = cell_address(&ctx.s, &ctx.inp, ctx.ctx0(), lay.lhs_buf, pos);
            let phys = #[trigger] tma_swizzle_addr(
                sa + (row * (lay.tile_k as int) + kk) * 2,
                lay.swizzle_a,
            );
            &&& sa <= phys && phys + 2 <= sa + (lay.a_bytes as int) && phys % 2 == 0
            &&& post.smem.get(phys) == Some(ctx.mem[ga]) && post.smem.get(phys + 1) == Some(
                ctx.mem[ga + 1],
            )
            &&& smem_ideal_typed(verimath_model::opspec::Storage::Bf16, post.smem_ideal, phys)
                == Some(
                verimath_model::analysis::Cut::point(
                    verimath_model::opspec::Storage::Bf16.decode(
                        verikernel_model::effects::element::load(
                            verimath_model::opspec::Storage::Bf16,
                            ctx.mem,
                            ga,
                        ),
                    ),
                ),
            )
        } by {
            let phys = tma_swizzle_addr(sa + (row * (lay.tile_k as int) + kk) * 2, lay.swizzle_a);
            assert(sa <= phys && phys + 2 <= sa + (lay.a_bytes as int));
            assert(post.smem.get(phys) == pre.smem.get(phys) && post.smem.get(phys + 1)
                == pre.smem.get(phys + 1));
            assert(post.smem_ideal.get(phys) == pre.smem_ideal.get(phys) && post.smem_ideal.get(
                phys + 1,
            ) == pre.smem_ideal.get(phys + 1));
        }
    }
    if wg_tile_b_loaded(ctx, plan, k, pre) {
        assert forall|a: int| sb <= a < sb + (lay.b_bytes as int) implies {
            &&& #[trigger] post.smem.dom().contains(a)
            &&& !post.smem_unpublished_generic.dom().contains(a)
            &&& !post.smem_last_write.dom().contains(a)
            &&& post.smem_tma_sync.get(a) == Some((fm, lap))
        } by {
            assert(pre.smem.dom().contains(a) && post.smem.get(a) == pre.smem.get(a));
        }
        assert forall|col: int, kk: int|
            0 <= col < (lay.tile_n as int) && 0 <= kk < (lay.tile_k as int) implies {
            let pos = seq![
                (ctx.ctx0().coords.cta_x as int) * (lay.tile_n as int) + col,
                (k as int) * (lay.tile_k as int) + kk,
            ];
            let ga = cell_address(&ctx.s, &ctx.inp, ctx.ctx0(), lay.rhs_buf, pos);
            let phys = #[trigger] tma_swizzle_addr(
                sb + (col * (lay.tile_k as int) + kk) * 2,
                lay.swizzle_b,
            );
            &&& sb <= phys && phys + 2 <= sb + (lay.b_bytes as int) && phys % 2 == 0
            &&& post.smem.get(phys) == Some(ctx.mem[ga]) && post.smem.get(phys + 1) == Some(
                ctx.mem[ga + 1],
            )
            &&& smem_ideal_typed(verimath_model::opspec::Storage::Bf16, post.smem_ideal, phys)
                == Some(
                verimath_model::analysis::Cut::point(
                    verimath_model::opspec::Storage::Bf16.decode(
                        verikernel_model::effects::element::load(
                            verimath_model::opspec::Storage::Bf16,
                            ctx.mem,
                            ga,
                        ),
                    ),
                ),
            )
        } by {
            let phys = tma_swizzle_addr(sb + (col * (lay.tile_k as int) + kk) * 2, lay.swizzle_b);
            assert(sb <= phys && phys + 2 <= sb + (lay.b_bytes as int));
            assert(post.smem.get(phys) == pre.smem.get(phys) && post.smem.get(phys + 1)
                == pre.smem.get(phys + 1));
            assert(post.smem_ideal.get(phys) == pre.smem_ideal.get(phys) && post.smem_ideal.get(
                phys + 1,
            ) == pre.smem_ideal.get(phys + 1));
        }
    }
}

/// Extract epilogue PC lower bounds from `wg_plan_valid` in an isolated scope (zero `wg_epi_inv`).
pub proof fn lemma_epi_pcs_after_exit(ctx: WgCtx, plan: WgPlan)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
    ensures
        plan.layout.cons_wgs >= 1,
        ctx.n_threads() == 128 + plan.layout.cons_threads(),
        match plan.epilogue {
            super::super::WgEpiloguePlan::GlobalStore { stores } => forall|k: int|
                0 <= k < stores@.len() ==> plan.pcs.cons_exit_label_pc < (#[trigger] stores@[k]).pc,
            super::super::WgEpiloguePlan::TmaStoreS2g {
                stmatrix_sites,
                fence_pc,
                arr_pc,
                wait_label_pc,
                wait_pc,
                wait_bra_pc,
                leader_bra_pc,
                s2g_pc,
                commit_pc,
                bulk_wait_pc,
                skip_label_pc,
                ..
            } => {
                &&& (forall|ch: int|
                    0 <= ch < stmatrix_sites@.len() ==> plan.pcs.cons_exit_label_pc < (
                    #[trigger] stmatrix_sites@[ch]).pc < fence_pc)
                &&& fence_pc + 1 == arr_pc && arr_pc + 1 == wait_label_pc
                &&& wait_label_pc + 1 == wait_pc && wait_pc + 1 == wait_bra_pc
                &&& wait_bra_pc < leader_bra_pc && leader_bra_pc + 1 == s2g_pc
                &&& s2g_pc + 1 == commit_pc && commit_pc + 1 == bulk_wait_pc
                &&& bulk_wait_pc + 1 == skip_label_pc && skip_label_pc + 1 == plan.pcs.done_label_pc
                &&& plan.pcs.cons_exit_label_pc < fence_pc < arr_pc < wait_pc < wait_bra_pc < s2g_pc
                    < commit_pc < bulk_wait_pc < plan.pcs.done_label_pc
            },
        },
{
    lemma_wg_layout_dims(ctx, plan);
    reveal(wg_plan_valid);
    reveal(wg_layout_valid);
    reveal(super::super::plan_cons_valid::wg_cons_epi_valid);
}

/// Relate a completed ring loop to the contraction length.
pub proof fn lemma_complete_steps(ctx: WgCtx, plan: WgPlan)
    requires
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
    ensures
        16 * (plan.layout.trips() * plan.layout.k_steps as nat) == plan.layout.k_val as nat,
{
    let l = plan.layout;
    reveal(wg_plan_valid);
    reveal(wg_layout_valid);
    lemma_fundamental_div_mod(l.k_val as int, l.tile_k as int);
    assert(16 * (l.trips() * l.k_steps as nat) == l.k_val as nat) by (nonlinear_arith)
        requires
            l.tile_k == 16 * l.k_steps,
            l.k_val == l.tile_k * l.trips(),
    ;
}

pub proof fn lemma_member_target(ctx: WgCtx, t: int)
    requires
        ctx.wf(),
        0 <= t < ctx.n_threads(),
    ensures
        ctx.members[t].target_arch == ctx.l.target_arch,
{
    reveal(WgCtx::wf);
    let choices = choose|ch: spec_fn(nat, nat) -> int|
        ctx.members == cta_members(
            &ctx.l,
            #[trigger] grid_contexts(&ctx.l, &ctx.inp, ctx.base, ch),
            ctx.c,
        );
    let all = grid_contexts(&ctx.l, &ctx.inp, ctx.base, choices);
    let b = block_threads(&ctx.l) as int;
    let count = grid_ctas(&ctx.l, &ctx.inp) as int;
    assert(all.len() == count * b);
    vstd::arithmetic::mul::lemma_mul_inequality(0, ctx.c, b);
    vstd::arithmetic::mul::lemma_mul_inequality(ctx.c + 1, count, b);
    assert((ctx.c + 1) * b == ctx.c * b + b) by (nonlinear_arith);
    assert(ctx.members[t] == all[ctx.c * b + t]);
}

} // verus!
