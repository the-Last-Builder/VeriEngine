//! Epilogue frame and Phase-1 pure-step epilogue preservation helpers.
use super::prefetch_inv::*;
use super::prefetch_inv_parts::*;
use super::prefetch_layout::*;
use super::prefetch_plan::*;
use super::prefetch_plan_body::*;
use super::prefetch_plan_valid::*;
use super::prefetch_ring_init::*;
use super::prefetch_step_frame::*;
use super::prefetch_step_pure::*;
use super::prefetch_step_pure_aux::*;
use super::prefetch_sym_step::*;
use super::tma_epi_fence::*;
use verikernel_model::fragments::*;
use verikernel_model::hardware::scalar::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

/// A step between store instructions preserves the pending and retired blocks.
pub(super) proof fn lemma_pf_stores_frame(
    se: PfStepEnv,
    plan: &PrefetchPlan,
    gp: PfGhostPair,
    sp: PfStepPair,
)
    requires
        pf_epi_tma_stores_inv(se, plan, gp.g, sp.pre),
        gp.g.epi_stores_issued == gp.g2.epi_stores_issued,
        gp.g.epi_committed == gp.g2.epi_committed,
        gp.g.epi_waited == gp.g2.epi_waited,
        gp.g.epi_store_retired == gp.g2.epi_store_retired,
        gp.g.epi_store_ev_base == gp.g2.epi_store_ev_base,
        sp.pre.pending_stores == sp.post.pending_stores,
        sp.pre.next_bulk_group == sp.post.next_bulk_group,
        sp.pre.events == sp.post.events && sp.pre.global_ideal == sp.post.global_ideal,
        match plan.flavor {
            PrefetchFlavor::WgmmaTmaEpi {
                epi_store_sites,
                epi_commit_pc,
                epi_bulk_wait_pc,
                ..
            } => {
                let a = sp.pre.threads[0].pc;
                let b = sp.post.threads[0].pc;
                let sites = epi_store_sites@;
                &&& pf_tma_stores_before(sites, a) == pf_tma_stores_before(sites, b)
                &&& (a > epi_commit_pc) == (b > epi_commit_pc)
                &&& (a > epi_bulk_wait_pc) == (b > epi_bulk_wait_pc)
            },
            _ => true,
        },
    ensures
        pf_epi_tma_stores_inv(se, plan, gp.g2, sp.post),
{
    reveal(pf_epi_tma_stores_inv);
    if plan.flavor is WgmmaTmaEpi {
        let rc = se.rc;
        let ps = sp.post.pending_stores;
        let g = gp.g2;
        if ps.len() > 0 {
            assert(ps[0] == sp.pre.pending_stores[0]);
            assert(ps[0].issuer == 0);
            let b = choose|b: int|
                0 <= b < g.epi_stores_issued && !(#[trigger] g.epi_store_retired[b])
                    && ps[0].smem_addr == pf_epi_blk(&rc.l, rc.place, rc.lay, b as nat);
            assert(!g.epi_store_retired[b]);
            let bx = pf_epi_box(&rc.l, rc.place, rc.lay, rc.ctx0, b as nat);
            assert(ps[0].smem_addr == bx.smem_base);
        } else {
            assert forall|b: int|
                0 <= b < g.epi_stores_issued implies #[trigger] g.epi_store_retired[b] by {
                assert(gp.g.epi_store_retired[b]);
            }
        }
        assert(pf_epi_tma_stores_inv(se, plan, g, sp.post));
    }
}

/// Isolated `pf_epi_inv` preservation for any Phase-1 pure step on thread `t`.
pub(super) proof fn lemma_pf_phase1_pure_epi(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    sp: PfStepPair,
    t: int,
)
    requires
        pf_step_env_ok(se),
        pf_plan_valid(plan, &se.rc.s, p, &se.rc.l, se.lines),
        se.rc.lay == plan.lay && se.rc.cs == plan.cs,
        pf_epi_inv(se, plan, g, sp.pre),
        g.phase == 1 && 0 <= t < se.contexts.len(),
        pf_is_phase1_pure_pc(plan, sp.pre.threads[t].pc),
        sp.post.threads[t].pc == sp.pre.threads[t].pc + 1,
        forall|u: int|
            0 <= u < se.contexts.len() && u != t ==> (#[trigger] sp.post.threads[u])
                == sp.pre.threads[u] && sp.post.packed_regs[u] == sp.pre.packed_regs[u],
        sp.post.smem == sp.pre.smem && sp.post.smem_ideal == sp.pre.smem_ideal
            && sp.post.smem_last_write == sp.pre.smem_last_write && sp.post.smem_last_reads
            == sp.pre.smem_last_reads && sp.post.smem_tma_sync == sp.pre.smem_tma_sync
            && sp.post.smem_unpublished_generic == sp.pre.smem_unpublished_generic && sp.post.vclock
            == sp.pre.vclock && sp.post.tma_acquired == sp.pre.tma_acquired
            && sp.post.barrier_phase_vclock == sp.pre.barrier_phase_vclock
            && sp.post.consumer_cursor == sp.pre.consumer_cursor && sp.post.pending_stores
            == sp.pre.pending_stores && sp.post.pending_wgmmas == sp.pre.pending_wgmmas
            && sp.post.next_bulk_group == sp.pre.next_bulk_group && sp.post.events == sp.pre.events
            && sp.post.global_ideal == sp.pre.global_ideal,
        pf_unwritten_regs(se, sp, t),
    ensures
        pf_epi_inv(se, plan, g, sp.post),
{
    let pc = sp.pre.threads[t].pc;
    let nb = se.rc.lay.n_blks as nat;
    assert(se.contexts.len() == if plan.flavor is WgmmaTmaEpi {
        128nat
    } else {
        32nat
    }) by {
        reveal(PrefetchPlan::geo_valid);
        reveal(PrefetchLayout::valid);
    }
    assert(pf_epi_tma_smem_inv(se, plan, g, sp.post)) by {
        reveal(pf_epi_tma_smem_inv);
        if let PrefetchFlavor::WgmmaTmaEpi {
            epi_cvt_sites,
            epi_st_sites,
            epi_arrive_pc,
            epi_wait_pc,
            ..
        } = plan.flavor {
            assert(epi_cvt_sites@.len() == 16 * nb && epi_st_sites@.len() == 4 * nb) by {
                reveal(pf_epi_valid);
            }
            assert(Seq::new(128, |u: int| sp.post.threads[u].pc > epi_arrive_pc) =~= Seq::new(
                128,
                |u: int| sp.pre.threads[u].pc > epi_arrive_pc,
            ));
            assert forall|sc: int, ri: int|
                0 <= sc < 4 * nb && 0 <= ri < 4 && epi_cvt_sites@[4 * sc + ri].pc
                    < sp.post.threads[t].pc && sp.post.threads[t].pc
                    <= epi_st_sites@[sc].pc implies {
                let cv = #[trigger] epi_cvt_sites@[4 * sc + ri];
                let lo_ai = 8 * sc + 2 * ri;
                let hi_ai = 8 * sc + 2 * ri + 1;
                let arch = se.contexts[t].target_arch;
                &&& (spec_current_r(sp.post.threads[t], cv.dst_r) matches Ok(w) && 0 <= w
                    <= u32::MAX && {
                    let lo_h = bf16_half(w as u32, 0);
                    let hi_h = bf16_half(w as u32, 1);
                    cvt_rn_bf16_f32(arch, g.acc_words[t][lo_ai]).allows(lo_h as int)
                        && cvt_rn_bf16_f32(arch, g.acc_words[t][hi_ai]).allows(hi_h as int)
                })
                &&& sp.post.packed_regs[t].get((cv.dst_r.id, 0int)) == Some(g.acc_ideals[t][lo_ai])
                &&& sp.post.packed_regs[t].get((cv.dst_r.id, 1int)) == Some(g.acc_ideals[t][hi_ai])
            } by {
                let cv = epi_cvt_sites@[4 * sc + ri];
                assert(cv.pc < pc && pc < epi_st_sites@[sc].pc);
                assert(match se.lines[pc as int] {
                    FlatPtxLine::Inst { inst } => !inst_writes_r(inst, cv.dst_r.id),
                    _ => true,
                }) by {
                    reveal(pf_epi_valid);
                    assert(epi_cvt_sites@[4 * sc + ri] == cv);
                }
            }
            assert forall|g_w: int, sc: int|
                0 <= g_w < 4 && 0 <= sc < g.epi_st_done[g_w] implies #[trigger] pf_epi_st_chunk_ok(
                se.rc,
                g,
                sp.post,
                epi_arrive_pc,
                epi_wait_pc,
                g_w,
                sc,
            ) by {
                assert(pf_epi_st_chunk_ok(se.rc, g, sp.pre, epi_arrive_pc, epi_wait_pc, g_w, sc));
                assert(pc != epi_arrive_pc && pc != epi_wait_pc && pc != epi_wait_pc + 1);
                let b = pf_epi_box(&se.rc.l, se.rc.place, se.rc.lay, se.rc.ctx0, (sc / 4) as nat);
                reveal(pf_epi_st_chunk_ok);
                reveal(tma_epi_byte_causal_ok);
                assert forall|r: int, c: int|
                    16 * g_w <= r < 16 * g_w + 16 && 16 * (sc % 4) <= c < 16 * (sc % 4)
                        + 16 implies {
                    let ma = #[trigger] b.cell_addr(r, c);
                    let bytes = seq![sp.post.smem[ma], sp.post.smem[ma + 1]];
                    &&& sp.post.smem.dom().contains(ma) && sp.post.smem.dom().contains(ma + 1)
                    &&& smem_ideal_typed(
                        verimath_model::opspec::Storage::Bf16,
                        sp.post.smem_ideal,
                        ma,
                    ) is Some
                    &&& pf_out_cell_ok(
                        se.rc,
                        b.global_pos(r, c),
                        bytes,
                        smem_ideal_typed(
                            verimath_model::opspec::Storage::Bf16,
                            sp.post.smem_ideal,
                            ma,
                        )->Some_0,
                    )
                    &&& tma_epi_byte_causal_ok(
                        sp.post,
                        0,
                        128,
                        pf_fenced_set(g.epi_fenced),
                        g_w,
                        ma,
                    )
                    &&& tma_epi_byte_causal_ok(
                        sp.post,
                        0,
                        128,
                        pf_fenced_set(g.epi_fenced),
                        g_w,
                        ma + 1,
                    )
                    &&& (sp.post.smem_last_write.dom().contains(ma)
                        && sp.post.threads[sp.post.smem_last_write[ma].0 as int].pc > epi_arrive_pc
                        ==> sp.post.barrier_phase_vclock.dom().contains(
                        (pf_epi_bar(&se.rc.l, se.rc.place, se.rc.lay), 0nat),
                    ) && sp.post.barrier_phase_vclock[(
                        pf_epi_bar(&se.rc.l, se.rc.place, se.rc.lay),
                        0nat,
                    )][sp.post.smem_last_write[ma].0 as int] >= sp.post.smem_last_write[ma].1)
                    &&& (sp.post.smem_last_write.dom().contains(ma + 1)
                        && sp.post.threads[sp.post.smem_last_write[ma + 1].0 as int].pc
                        > epi_arrive_pc ==> sp.post.barrier_phase_vclock.dom().contains(
                        (pf_epi_bar(&se.rc.l, se.rc.place, se.rc.lay), 0nat),
                    ) && sp.post.barrier_phase_vclock[(
                        pf_epi_bar(&se.rc.l, se.rc.place, se.rc.lay),
                        0nat,
                    )][sp.post.smem_last_write[ma + 1].0 as int] >= sp.post.smem_last_write[ma
                        + 1].1)
                    &&& (((sp.post.threads[0].pc == epi_wait_pc + 1 && g.th_ew_passed[0])
                        || sp.post.threads[0].pc > epi_wait_pc + 1) ==> smem_byte_readable(
                        sp.post.vclock[0],
                        sp.post.tma_acquired[0],
                        sp.post,
                        ma,
                        true,
                    ) && smem_byte_readable(
                        sp.post.vclock[0],
                        sp.post.tma_acquired[0],
                        sp.post,
                        ma + 1,
                        true,
                    ))
                } by {
                    let ma = b.cell_addr(r, c);
                    assert(tma_epi_byte_causal_ok(
                        sp.pre,
                        0,
                        128,
                        pf_fenced_set(g.epi_fenced),
                        g_w,
                        ma,
                    ));
                    assert(tma_epi_byte_causal_ok(
                        sp.pre,
                        0,
                        128,
                        pf_fenced_set(g.epi_fenced),
                        g_w,
                        ma + 1,
                    ));
                }
            }
        }
    }
    assert(pf_epi_tma_stores_inv(se, plan, g, sp.post)) by {
        if let PrefetchFlavor::WgmmaTmaEpi { epi_store_sites, .. } = plan.flavor {
            if t == 0 {
                lemma_pf_tma_stores_step(epi_store_sites@, pc);
            } else {
                assert(sp.post.threads[0] == sp.pre.threads[0]);
            }
        }
        lemma_pf_stores_frame(se, plan, PfGhostPair { g, g2: g }, sp);
    }
    assert(pf_epi_scalar_inv(se, plan, g, sp.post)) by {
        reveal(pf_epi_scalar_inv);
        if let PrefetchFlavor::MmaScalarEpi { store_sites, .. } = plan.flavor {
            lemma_pf_scalar_step(store_sites@, pc);
            assert(g.scalar_stored[t] == pf_scalar_before(store_sites@, sp.post.threads[t].pc));
        }
    }
}

} // verus!
