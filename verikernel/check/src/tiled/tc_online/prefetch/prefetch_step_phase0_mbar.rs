//! Barrier address resolution, initialization site uniqueness, and the leader's initialization step.
use super::prefetch_inv::*;
use super::prefetch_inv_parts::*;
use super::prefetch_layout::*;
use super::prefetch_plan::*;
use super::prefetch_plan_body::*;
use super::prefetch_plan_ctrl::*;
use super::prefetch_plan_valid::*;
use super::prefetch_ring::*;
use super::prefetch_ring_init::*;
use super::prefetch_step_frame::*;
use super::prefetch_step_phase0_frame::*;
use super::prefetch_sym::*;
use super::prefetch_sym_file::*;
use crate::tiled::pipeline::cta_wf::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::launch::placement;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::grouped::barrier::transaction::phase;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// Resolve `MbarTarget` from `pf_mbar_matches` + `PfSymFile::agrees`.
pub proof fn lemma_pf_resolve_mbar(
    se: PfStepEnv,
    sym: PfSymFile,
    g: PrefetchGhost,
    th: ThreadState,
    iv: IdealValues,
    t: int,
)
    requires
        pf_step_env_ok(se),
        0 <= t < se.contexts.len() && g.th_iter.len() == se.contexts.len(),
        sym.agrees(
            PfAgreeCtx {
                l: se.rc.l,
                place: se.rc.place,
                ctx: se.contexts[t],
                ec: pf_eval_ctx(se.rc, g, t),
            },
            th,
            iv,
        ),
    ensures
        forall|target: MbarTarget, region: u32, sk: u8, stride: u32, off: u32| #[trigger]
            pf_mbar_matches(sym, target, region, sk, stride, off) && (sk == 0 || sk == 1 || sk == 2)
                && stride % 8 == 0 && off % 8 == 0 && placement::general_binding(
                &se.rc.l,
                se.rc.place,
                region,
            ) is Some && ({
                let r = placement::general_binding(&se.rc.l, se.rc.place, region)->Some_0;
                let slot = pf_eval_slot(sk, se.rc.lay.stages as nat, g.th_iter[t]);
                r.base % 8 == 0 && 0 <= slot * (stride as int) + (off as int) && slot * (
                stride as int) + (off as int) + 8 <= r.bytes as int
            }) ==> {
                let base = placement::general_binding(
                    &se.rc.l,
                    se.rc.place,
                    region,
                )->Some_0.base as int;
                let slot = pf_eval_slot(sk, se.rc.lay.stages as nat, g.th_iter[t]);
                resolve_mbar_target(&se.rc.l, se.rc.place, th, target) == Some(
                    base + slot * (stride as int) + (off as int),
                )
            },
{
    assert(se.rc.lay.stages >= 2) by {
        reveal(PrefetchLayout::valid);
    }
    let ac = PfAgreeCtx {
        l: se.rc.l,
        place: se.rc.place,
        ctx: se.contexts[t],
        ec: pf_eval_ctx(se.rc, g, t),
    };
    assert forall|target: MbarTarget, region: u32, sk: u8, stride: u32, off: u32| #[trigger]
        pf_mbar_matches(sym, target, region, sk, stride, off) && (sk == 0 || sk == 1 || sk == 2)
            && stride % 8 == 0 && off % 8 == 0 && placement::general_binding(
            &se.rc.l,
            se.rc.place,
            region,
        ) is Some && ({
            let r = placement::general_binding(&se.rc.l, se.rc.place, region)->Some_0;
            let slot = pf_eval_slot(sk, se.rc.lay.stages as nat, g.th_iter[t]);
            r.base % 8 == 0 && 0 <= slot * (stride as int) + (off as int) && slot * (stride as int)
                + (off as int) + 8 <= r.bytes as int
        }) implies {
        let base = placement::general_binding(&se.rc.l, se.rc.place, region)->Some_0.base as int;
        let slot = pf_eval_slot(sk, se.rc.lay.stages as nat, g.th_iter[t]);
        resolve_mbar_target(&se.rc.l, se.rc.place, th, target) == Some(
            base + slot * (stride as int) + (off as int),
        )
    } by {
        let r = placement::general_binding(&se.rc.l, se.rc.place, region)->Some_0;
        let slot = pf_eval_slot(sk, se.rc.lay.stages as nat, g.th_iter[t]);
        match target {
            MbarTarget::StaticRegion { region_id } => {
                assert(region_id == region && sk == 0 && off == 0);
                assert(slot == 0);
            },
            MbarTarget::AddrReg { addr } => {
                lemma_pf_agrees_r(&sym, ac, th, iv, addr);
                let a = (r.base as int) + slot * (stride as int) + (off as int);
                let q = (r.base as int) / 8 + slot * ((stride as int) / 8) + (off as int) / 8;
                lemma_fundamental_div_mod(r.base as int, 8);
                lemma_fundamental_div_mod(stride as int, 8);
                lemma_fundamental_div_mod(off as int, 8);
                assert(a == q * 8) by (nonlinear_arith)
                    requires
                        r.base as int == 8 * ((r.base as int) / 8),
                        stride as int == 8 * ((stride as int) / 8),
                        off as int == 8 * ((off as int) / 8),
                        a == (r.base as int) + slot * (stride as int) + (off as int),
                        q == (r.base as int) / 8 + slot * ((stride as int) / 8) + (off as int) / 8,
                ;
                lemma_mod_multiples_basic(q, 8);
                assert(placement::general_binding(&se.rc.l, se.rc.place, region) == Some(r));
                assert(r.base <= a && a + 8 <= r.base + r.bytes);
            },
        }
    }
}

/// Isolated uniqueness projection from `pf_init_sites_ordered_unique` (never reveals `pf_init_valid`).
proof fn lemma_pf_init_site_unique(rc: PfRingCtx, sites: Seq<PfInitSite>, site_i: int)
    requires
        pf_ring_ctx_ok(rc),
        pf_init_sites_ordered_unique(sites),
        0 <= site_i < sites.len(),
        forall|j: int|
            0 <= j < sites.len() ==> {
                let s_j = #[trigger] sites[j];
                (s_j.is_epi ==> rc.lay.is_tma_epi()) && (!s_j.is_epi ==> (s_j.slot as nat)
                    < rc.lay.stages as nat)
            },
    ensures
        forall|j: int|
            0 <= j < sites.len() && j != site_i ==> pf_init_site_addr(rc, #[trigger] sites[j])
                != pf_init_site_addr(rc, sites[site_i]) && (j < site_i ==> sites[j].pc
                < sites[site_i].pc) && (j > site_i ==> sites[j].pc > sites[site_i].pc),
{
    lemma_pf_regions_disjoint(&rc.s, &rc.l, &rc.cs, rc.place, rc.lay);
    reveal(pf_init_sites_ordered_unique);
    let it = sites[site_i];
    let mb = pf_init_site_addr(rc, it);
    assert forall|j: int| 0 <= j < sites.len() && j != site_i implies pf_init_site_addr(
        rc,
        #[trigger] sites[j],
    ) != mb && (j < site_i ==> sites[j].pc < it.pc) && (j > site_i ==> sites[j].pc > it.pc) by {
        let sj = sites[j];
        assert(!(sj.is_epi && it.is_epi));
        assert(sj.is_epi != it.is_epi || sj.is_full != it.is_full || sj.slot != it.slot);
        let a1 = pf_init_site_addr(rc, sj);
        if !sj.is_epi {
            let s1 = sj.slot as nat;
            assert(pf_full_bar(&rc.l, rc.place, rc.lay, s1) == pf_full_bar(
                &rc.l,
                rc.place,
                rc.lay,
                s1,
            ));
            assert(pf_empty_bar(&rc.l, rc.place, rc.lay, s1) == pf_empty_bar(
                &rc.l,
                rc.place,
                rc.lay,
                s1,
            ));
        }
        if !it.is_epi {
            let s2 = it.slot as nat;
            assert(pf_full_bar(&rc.l, rc.place, rc.lay, s2) == pf_full_bar(
                &rc.l,
                rc.place,
                rc.lay,
                s2,
            ));
            assert(pf_empty_bar(&rc.l, rc.place, rc.lay, s2) == pf_empty_bar(
                &rc.l,
                rc.place,
                rc.lay,
                s2,
            ));
        }
        assert(a1 != mb);
    }
}

/// Isolated `pf_init_valid` site projection (never reveals `pf_ctrl_inv` or `pf_init_sites_ordered_unique`).
proof fn lemma_pf_init_site_facts(se: PfStepEnv, plan: &PrefetchPlan, site_i: int)
    requires
        pf_ring_ctx_ok(se.rc),
        pf_init_valid(plan, &se.rc.l, se.lines),
        se.rc.lay == plan.lay && se.rc.cs == plan.cs,
        0 <= site_i < plan.init_sites@.len(),
    ensures
        ({
            let it = plan.init_sites@[site_i];
            let pc = it.pc as int;
            let mb = pf_init_site_addr(se.rc, it);
            let exp = pf_init_site_exp(se.rc.lay, it) as u32;
            let (reg, off) = if it.is_epi {
                (se.rc.lay.epi_bar_region->Some_0, 0u32)
            } else if it.is_full {
                (se.rc.lay.full_region, (it.slot * 8) as u32)
            } else {
                (se.rc.lay.empty_region, (it.slot * 8) as u32)
            };
            &&& plan.init_br_pc < it.pc < plan.init_fence_pc
            &&& 0 < exp <= 1048575 && off % 8 == 0
            &&& se.lines[pc] == (FlatPtxLine::Inst {
                inst: KernelInst::MbarrierInit { target: it.target, expected_arrivals: exp },
            })
            &&& pf_mbar_matches(plan.sym_at@[pc], it.target, reg, 0, 0, off)
            &&& pf_sym_subsumes(plan.sym_at@[pc], plan.sym_at@[pc + 1])
            &&& placement::general_binding(&se.rc.l, se.rc.place, reg) is Some
            &&& ({
                let r = placement::general_binding(&se.rc.l, se.rc.place, reg)->Some_0;
                r.base % 8 == 0 && (off as int) + 8 <= r.bytes as int && mb == (r.base as int) + (
                off as int)
            })
            &&& ((exists|si: nat|
                si < se.rc.lay.stages as nat && (mb == pf_full_bar(
                    &se.rc.l,
                    se.rc.place,
                    se.rc.lay,
                    si,
                ) || mb == pf_empty_bar(&se.rc.l, se.rc.place, se.rc.lay, si))) || (
            se.rc.lay.is_tma_epi() && mb == pf_epi_bar(&se.rc.l, se.rc.place, se.rc.lay)))
            &&& (forall|j: int|
                0 <= j < plan.init_sites@.len() && j != site_i ==> pf_init_site_addr(
                    se.rc,
                    #[trigger] plan.init_sites@[j],
                ) != mb && (j < site_i ==> plan.init_sites@[j].pc < it.pc) && (j > site_i
                    ==> plan.init_sites@[j].pc > it.pc))
            &&& (forall|j: int|
                0 <= j < plan.init_sites@.len() ==> {
                    let s_j = #[trigger] plan.init_sites@[j];
                    let a = pf_init_site_addr(se.rc, s_j);
                    (exists|si: nat|
                        si < se.rc.lay.stages as nat && (a == pf_full_bar(
                            &se.rc.l,
                            se.rc.place,
                            se.rc.lay,
                            si,
                        ) || a == pf_empty_bar(&se.rc.l, se.rc.place, se.rc.lay, si))) || (
                    se.rc.lay.is_tma_epi() && a == pf_epi_bar(&se.rc.l, se.rc.place, se.rc.lay))
                })
        }),
{
    hide(pf_sym_subsumes);
    hide(pf_pure_range);
    hide(pf_branch_if_neg);
    lemma_pf_regions_disjoint(&se.rc.s, &se.rc.l, &se.rc.cs, se.rc.place, se.rc.lay);
    reveal(PrefetchLayout::valid);
    reveal(pf_init_valid);
    lemma_pf_init_site_unique(se.rc, plan.init_sites@, site_i);
    assert forall|j: int| 0 <= j < plan.init_sites@.len() implies {
        let s_j = #[trigger] plan.init_sites@[j];
        let a = pf_init_site_addr(se.rc, s_j);
        (exists|si: nat|
            si < se.rc.lay.stages as nat && (a == pf_full_bar(&se.rc.l, se.rc.place, se.rc.lay, si)
                || a == pf_empty_bar(&se.rc.l, se.rc.place, se.rc.lay, si))) || (
        se.rc.lay.is_tma_epi() && a == pf_epi_bar(&se.rc.l, se.rc.place, se.rc.lay))
    } by {
        let s_j = plan.init_sites@[j];
        if !s_j.is_epi {
            let si = s_j.slot as nat;
            assert(si < se.rc.lay.stages as nat);
        }
    }
}

/// Phase 0 `MbarrierInit` step on thread 0 at `init_sites[site_i]`.
pub(super) proof fn lemma_pf_phase0_mbar_init(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    pre: CtaState,
    site_i: int,
) -> (post: CtaState)
    requires
        pf_step_env_ok(se),
        pf_plan_valid(plan, &se.rc.s, p, &se.rc.l, se.lines),
        se.rc.lay == plan.lay && se.rc.cs == plan.cs,
        pf_cta_inv(se, plan, g, pre),
        g.phase == 0 && 0 <= site_i < plan.init_sites@.len() && pre.threads.len() > 0,
        pre.threads[0].pc == plan.init_sites@[site_i].pc,
    ensures
        cta_step_single_thread(
            &se.rc.s,
            &se.rc.l,
            &se.rc.inp,
            se.rc.place,
            se.lines,
            se.contexts,
            pre,
            post,
            0,
        ),
        cta_step(
            &se.rc.s,
            &se.rc.l,
            &se.rc.inp,
            se.svc,
            se.c,
            se.rc.place,
            se.lines,
            se.contexts,
            pre,
            post,
        ),
        forall|p2: CtaState| #[trigger]
            cta_step_single_thread(
                &se.rc.s,
                &se.rc.l,
                &se.rc.inp,
                se.rc.place,
                se.lines,
                se.contexts,
                pre,
                p2,
                0,
            ) ==> p2 == post,
        pf_cta_inv(se, plan, g, post),
{
    lemma_pf_plan_pc_order(plan, &se.rc.s, p, &se.rc.l, se.lines);
    assert(se.contexts.len() > 0) by {
        reveal(PrefetchLayout::valid);
    }
    lemma_pf_init_site_facts(se, plan, site_i);
    let it = plan.init_sites@[site_i];
    let pc = it.pc as int;
    let mb = pf_init_site_addr(se.rc, it);
    let exp = pf_init_site_exp(se.rc.lay, it) as u32;
    assert(cta_state_shapes(pre, se.contexts.len()) && cta_threads_well_formed(pre)
        && pre.pending_loads.len() == 0 && pre.pending_stores.len() == 0 && pre.pending_wgmmas.len()
        == 0 && pre.smem == Map::<int, int>::empty() && g.th_iter.len() == se.contexts.len()
        && g.th_iter[0] == 0 && !pre.barriers.dom().contains(mb)) by {
        reveal(pf_ctrl_inv);
    }
    lemma_pf_sym_extract(se, plan, g, pre, 0);
    lemma_pf_resolve_mbar(
        se,
        plan.sym_at@[pc],
        g,
        pre.threads[0],
        IdealValues { regs: pre.ideal_regs[0], words: pre.global_ideal },
        0,
    );
    assert forall|a: int| #[trigger] pre.barriers.dom().contains(a) implies (exists|si: nat|
        si < se.rc.lay.stages as nat && (a == pf_full_bar(&se.rc.l, se.rc.place, se.rc.lay, si) || a
            == pf_empty_bar(&se.rc.l, se.rc.place, se.rc.lay, si))) || (se.rc.lay.is_tma_epi() && a
        == pf_epi_bar(&se.rc.l, se.rc.place, se.rc.lay)) by {
        reveal(pf_ctrl_inv);
        let j = choose|j: int|
            0 <= j < plan.init_sites@.len() && plan.init_sites@[j].pc < pc && a
                == pf_init_site_addr(se.rc, plan.init_sites@[j]);
        assert(a == pf_init_site_addr(se.rc, plan.init_sites@[j]));
    }
    let post = lemma_pf_step_mbar_init(se, pre, it.target, mb, exp);
    lemma_cta_step_preserves_well_formed(
        &se.rc.s,
        &se.rc.l,
        &se.rc.inp,
        se.svc,
        se.c,
        se.rc.place,
        se.lines,
        se.contexts,
        pre,
        post,
    );
    let gp = PfGhostPair { g, g2: g };
    let sp = PfStepPair { pre, post };
    assert(pf_ctrl_inv(se, plan, g, post)) by {
        reveal(pf_ctrl_inv);
        assert forall|a: int| #[trigger]
            post.barriers.dom().contains(a) <==> exists|i: int|
                0 <= i < plan.init_sites@.len() && plan.init_sites@[i].pc < post.threads[0].pc && a
                    == pf_init_site_addr(se.rc, plan.init_sites@[i]) by {
            if a == mb {
                assert(plan.init_sites@[site_i].pc < post.threads[0].pc);
            }
        }
        assert forall|i: int|
            0 <= i < plan.init_sites@.len() && plan.init_sites@[i].pc < post.threads[0].pc implies {
            let s_i = #[trigger] plan.init_sites@[i];
            let m_i = pf_init_site_addr(se.rc, s_i);
            &&& post.barriers[m_i] == phase::start(m_i, pf_init_site_exp(se.rc.lay, s_i))
            &&& post.barrier_init_owner.dom().contains(m_i) && post.barrier_init_owner[m_i] == 0
            &&& post.barrier_released.dom().contains(m_i)
            &&& post.barrier_released[m_i] == (post.threads[0].pc > plan.init_fence_pc)
            &&& (post.threads[0].pc > plan.init_fence_pc
                ==> post.barrier_release_clock.dom().contains(m_i)
                && post.barrier_release_clock[m_i] <= post.vclock[0][0])
        } by {
            if i != site_i {
                assert(plan.init_sites@[i].pc < pc && pf_init_site_addr(se.rc, plan.init_sites@[i])
                    != mb);
            }
        }
    }
    lemma_pf_sym_frame_subsumes(se, plan, gp, sp);
    assert((se.rc.lay.is_tma_epi() ==> se.rc.lay.num_threads == 128 && 1 <= se.rc.lay.n_blks <= 4)
        && (!se.rc.lay.is_tma_epi() ==> se.rc.lay.num_threads == 32) && ((
    plan.flavor is WgmmaTmaEpi) == se.rc.lay.is_tma_epi())) by {
        reveal(PrefetchLayout::valid);
        reveal(PrefetchPlan::geo_valid);
    }
    assert(forall|u: int|
        0 <= u < se.rc.lay.num_threads ==> (#[trigger] pre.threads[u]).pc <= plan.barsync_pc) by {
        reveal(pf_ctrl_inv);
    }
    assert(forall|u: int|
        0 <= u < se.rc.lay.num_threads ==> (#[trigger] post.threads[u]).pc <= plan.barsync_pc) by {
        reveal(pf_ctrl_inv);
    }
    lemma_pf_phase0_acc_epi_frame(se, plan, g, sp);
    lemma_pf_events_frame(se, plan, gp, sp);
    post
}

} // verus!
