//! Opaque accumulator, epilogue, and event ownership invariants.
pub use super::prefetch_inv_init::*;
use super::{prefetch_inv::*, prefetch_layout::*, prefetch_plan::*, prefetch_ring::*};
use super::{prefetch_ring_init::*, tma_epi_fence::*};
use crate::tiled::pipeline::cta_common::*;
use verikernel_model::{fragments::*, global_effects::*, hardware::scalar::*, ideal::*};
use verikernel_model::{operational::*, satisfaction::general::*};
use verimath_model::analysis::Cut;
use verimath_model::opspec::{expr::*, tensor::Shape, Storage};
use vstd::prelude::*;

verus! {

#[verifier::opaque]
pub open spec fn pf_acc_regs_inv(
    se: PfStepEnv,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    st: CtaState,
) -> bool {
    let rc = se.rc;
    let n = rc.lay.num_threads as nat;
    let na = rc.lay.num_acc();
    let acc_regs = plan.acc_regs();
    &&& g.acc_steps.len() == na
    &&& g.acc_words.len() == n && g.acc_ideals.len() == n
    &&& (forall|t: int|
        0 <= t < n ==> {
            &&& (#[trigger] g.acc_words[t]).len() == na
            &&& g.acc_ideals[t].len() == na
            &&& (forall|ai: int|
                0 <= ai < na ==> {
                    &&& pf_acc_val_ok(
                        rc,
                        plan,
                        #[trigger] g.acc_steps[ai],
                        t,
                        ai,
                        g.acc_words[t][ai],
                        g.acc_ideals[t][ai],
                    )
                    &&& (g.acc_steps[ai] == 0 ==> g.acc_words[t][ai] == 0int)
                    &&& (st.threads[t].pc >= plan.loop_hdr_pc ==> {
                        let iv = IdealValues { regs: st.ideal_regs[t], words: st.global_ideal };
                        &&& spec_current_f(st.threads[t], acc_regs[ai]) == Ok(g.acc_words[t][ai])
                        &&& ideal_reg(st.threads[t], iv, acc_regs[ai]) == Some(g.acc_ideals[t][ai])
                    })
                })
        })
}

#[verifier::opaque]
pub open spec fn pf_acc_wgmma_inv(
    se: PfStepEnv,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    st: CtaState,
) -> bool {
    let rc = se.rc;
    let na = rc.lay.num_acc();
    let acc_regs = plan.acc_regs();
    let d_id_set = regf32_seq_set(acc_regs);
    let stgs = rc.lay.stages as nat;
    match plan.flavor {
        PrefetchFlavor::WgmmaTmaEpi {
            wgmma_fence_pc,
            issue_pcs,
            wgmma_commit_pc,
            wgmma_wait_pc,
            ..
        } => {
            let pc0 = st.threads[0].pc;
            &&& (forall|ai: int| 0 <= ai < na ==> #[trigger] g.acc_steps[ai] == 4 * g.ring.cons_k)
            &&& if g.phase == 1 && wgmma_fence_pc < pc0 <= wgmma_wait_pc {
                let n_iss = pf_wgmma_issued_before(issue_pcs@, pc0);
                let s_cur = g.ring.cons_k % stgs;
                let sa = pf_slot_a(&rc.l, rc.place, rc.lay, s_cur);
                let sb = pf_slot_b(&rc.l, rc.place, rc.lay, s_cur);
                &&& st.wgmma_seen_fence[0]
                &&& st.wgmma_unfenced_f[0] == Set::<u32>::empty()
                &&& st.pending_wgmmas.len() == n_iss
                &&& (pc0 > wgmma_commit_pc ==> st.next_wgmma_group[0] >= 1)
                &&& (forall|pi: int|
                    0 <= pi < n_iss ==> {
                        let pw = #[trigger] st.pending_wgmmas[pi];
                        &&& pw.warpgroup == 0nat && pw.n_dim == rc.lay.tile_n
                        &&& pw.d_reg_ids == d_id_set && pw.a_reg_ids == Set::<u32>::empty()
                        &&& pw.group_id == if pc0 > wgmma_commit_pc {
                            Some((st.next_wgmma_group[0] - 1) as nat)
                        } else {
                            None
                        }
                        &&& pw.result_words.len() == 128 && pw.result_ideals.len() == 128
                        &&& (forall|lt: int|
                            0 <= lt < 128 ==> (#[trigger] pw.result_words[lt]).dom() == d_id_set)
                        &&& (forall|lt: int|
                            0 <= lt < 128 ==> (#[trigger] pw.result_ideals[lt]).dom() == d_id_set)
                        &&& (forall|lt: int, ai: int|
                            0 <= lt < 128 && 0 <= ai < na ==> pf_acc_val_ok(
                                rc,
                                plan,
                                4 * g.ring.cons_k + (pi + 1) as nat,
                                lt,
                                ai,
                                #[trigger] pw.result_words[lt][acc_regs[ai].id],
                                pw.result_ideals[lt][acc_regs[ai].id],
                            ))
                        &&& (forall|r: int| #[trigger]
                            pw.smem_rows.contains(r) ==> (sa <= r && r + 16 <= sa + rc.lay.a_bytes)
                                || (sb <= r && r + 16 <= sb + rc.lay.b_bytes))
                    })
            } else {
                st.pending_wgmmas.len() == 0
            }
        },
        _ => true,
    }
}

#[verifier::opaque]
pub open spec fn pf_acc_mma_inv(
    se: PfStepEnv,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    st: CtaState,
) -> bool {
    let rc = se.rc;
    match plan.flavor {
        PrefetchFlavor::MmaScalarEpi { ld_sites, mma_sites, .. } => {
            let pc0 = st.threads[0].pc;
            &&& st.pending_wgmmas.len() == 0
            &&& (if g.phase == 1 && ld_sites@[0].pc < pc0 <= mma_sites@[31].pc {
                &&& (forall|ai: int|
                    0 <= ai < 32 ==> {
                        let sub = ai / 4;
                        let extra: nat = (if mma_sites@[sub].pc < pc0 {
                            1nat
                        } else {
                            0nat
                        }) + (if mma_sites@[8 + sub].pc < pc0 {
                            1nat
                        } else {
                            0nat
                        }) + (if mma_sites@[16 + sub].pc < pc0 {
                            1nat
                        } else {
                            0nat
                        }) + (if mma_sites@[24 + sub].pc < pc0 {
                            1nat
                        } else {
                            0nat
                        });
                        #[trigger] g.acc_steps[ai] == 4 * g.ring.cons_k + extra
                    })
                &&& (forall|ks: int, pi: int|
                    0 <= ks < 4 && 0 <= pi < 4 && ld_sites@[4 * ks + pi].pc < pc0 && pc0
                        <= mma_sites@[8 * ks + 7].pc ==> {
                        let ld = #[trigger] ld_sites@[4 * ks + pi];
                        forall|lane: int, i: int, h: int|
                            #![trigger pf_ld_frag_cell(rc, g.ring.cons_k, ks, pi, lane, i, h)]
                            #![trigger st.packed_regs[lane].get((ld.dst_r4[i].id, h))]
                            0 <= lane < 32 && 0 <= i < 4 && 0 <= h < 2 ==> {
                                let (bits, ideal) = pf_ld_frag_cell(
                                    rc,
                                    g.ring.cons_k,
                                    ks,
                                    pi,
                                    lane,
                                    i,
                                    h,
                                );
                                &&& (spec_current_r(st.threads[lane], ld.dst_r4[i]) matches Ok(w)
                                    && 0 <= w <= u32::MAX && bf16_half(w as u32, h) as int == bits)
                                &&& st.packed_regs[lane].get((ld.dst_r4[i].id, h)) == Some(ideal)
                            }
                    })
            } else {
                forall|ai: int| 0 <= ai < 32 ==> #[trigger] g.acc_steps[ai] == 4 * g.ring.cons_k
            })
        },
        _ => true,
    }
}

#[verifier::opaque]
pub open spec fn pf_epi_st_chunk_ok(
    rc: PfRingCtx,
    g: PrefetchGhost,
    st: CtaState,
    epi_arrive_pc: usize,
    epi_wait_pc: usize,
    g_w: int,
    sc: int,
) -> bool {
    let blk = sc / 4;
    let chunk = sc % 4;
    let eb = pf_epi_bar(&rc.l, rc.place, rc.lay);
    let fset = pf_fenced_set(g.epi_fenced);
    let pc0 = st.threads[0].pc;
    let b = pf_epi_box(&rc.l, rc.place, rc.lay, rc.ctx0, blk as nat);
    forall|r: int, c: int|
        16 * g_w <= r < 16 * g_w + 16 && 16 * chunk <= c < 16 * chunk + 16 ==> {
            let ma = #[trigger] b.cell_addr(r, c);
            let bytes = seq![st.smem[ma], st.smem[ma + 1]];
            &&& st.smem.dom().contains(ma) && st.smem.dom().contains(ma + 1)
            &&& smem_ideal_typed(Storage::Bf16, st.smem_ideal, ma) is Some
            &&& pf_out_cell_ok(
                rc,
                b.global_pos(r, c),
                bytes,
                smem_ideal_typed(Storage::Bf16, st.smem_ideal, ma)->Some_0,
            )
            &&& tma_epi_byte_causal_ok(st, 0, 128, fset, g_w, ma)
            &&& tma_epi_byte_causal_ok(st, 0, 128, fset, g_w, ma + 1)
            &&& (st.smem_last_write.dom().contains(ma)
                && st.threads[st.smem_last_write[ma].0 as int].pc > epi_arrive_pc
                ==> st.barrier_phase_vclock.dom().contains((eb, 0nat)) && st.barrier_phase_vclock[(
                eb,
                0nat,
            )][st.smem_last_write[ma].0 as int] >= st.smem_last_write[ma].1)
            &&& (st.smem_last_write.dom().contains(ma + 1) && st.threads[st.smem_last_write[ma
                + 1].0 as int].pc > epi_arrive_pc ==> st.barrier_phase_vclock.dom().contains(
                (eb, 0nat),
            ) && st.barrier_phase_vclock[(eb, 0nat)][st.smem_last_write[ma + 1].0 as int]
                >= st.smem_last_write[ma + 1].1)
            &&& (((pc0 == epi_wait_pc + 1 && g.th_ew_passed[0]) || pc0 > epi_wait_pc + 1)
                ==> smem_byte_readable(st.vclock[0], st.tma_acquired[0], st, ma, true)
                && smem_byte_readable(st.vclock[0], st.tma_acquired[0], st, ma + 1, true))
        }
}

#[verifier::opaque]
pub open spec fn pf_epi_tma_smem_inv(
    se: PfStepEnv,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    st: CtaState,
) -> bool {
    let rc = se.rc;
    let nb = rc.lay.n_blks as nat;
    match plan.flavor {
        PrefetchFlavor::WgmmaTmaEpi {
            epi_cvt_sites,
            epi_st_sites,
            epi_fence_pc,
            epi_arrive_pc,
            epi_wait_pc,
            epi_wait_pred,
            epi_br_pc,
            epi_join_pc,
            ..
        } => {
            let eb = pf_epi_bar(&rc.l, rc.place, rc.lay);
            &&& (g.phase == 1 ==> g.ring.epi_arrived == (128 - count_unarrived(
                Seq::new(128, |u: int| st.threads[u].pc > epi_arrive_pc),
                128,
            )) as nat)
            &&& (forall|t: int|
                0 <= t < 128 ==> {
                    let pc = (#[trigger] st.threads[t]).pc;
                    &&& g.epi_fenced[t] == (pc > epi_fence_pc)
                    &&& (t > 0 ==> !(epi_br_pc < pc < epi_join_pc))
                    &&& (pc == epi_wait_pc + 1 ==> spec_current_p(st.threads[t], epi_wait_pred)
                        == Ok(g.th_ew_passed[t]))
                    &&& (g.phase == 1 ==> {
                        let cur_eb = if st.consumer_cursor[t].dom().contains(eb) {
                            st.consumer_cursor[t][eb]
                        } else {
                            0nat
                        };
                        cur_eb == if (pc == epi_wait_pc + 1 && g.th_ew_passed[t]) || pc
                            > epi_wait_pc + 1 {
                            1nat
                        } else {
                            0nat
                        }
                    })
                })
            &&& (forall|g_w: int|
                0 <= g_w < 4 ==> {
                    &&& g.epi_st_done[g_w] <= 4 * nb
                    &&& (forall|lane: int, sc: int|
                        0 <= lane < 32 && 0 <= sc < 4 * nb ==> (#[trigger] st.threads[32 * g_w
                            + lane].pc > (#[trigger] epi_st_sites@[sc]).pc <==> sc
                            < g.epi_st_done[g_w]))
                })
            &&& (forall|t: int, sc: int, ri: int|
                #![trigger st.threads[t], epi_cvt_sites@[4 * sc + ri]]
                0 <= t < 128 && 0 <= sc < 4 * nb && 0 <= ri < 4 && {
                    let cv = epi_cvt_sites@[4 * sc + ri];
                    cv.pc < st.threads[t].pc <= epi_st_sites@[sc].pc
                } ==> {
                    let cv = epi_cvt_sites@[4 * sc + ri];
                    let lo_ai = 8 * sc + 2 * ri;
                    let hi_ai = 8 * sc + 2 * ri + 1;
                    let arch = se.contexts[t].target_arch;
                    &&& (spec_current_r(st.threads[t], cv.dst_r) matches Ok(w) && 0 <= w <= u32::MAX
                        && {
                        let lo_h = bf16_half(w as u32, 0);
                        let hi_h = bf16_half(w as u32, 1);
                        cvt_rn_bf16_f32(arch, g.acc_words[t][lo_ai]).allows(lo_h as int)
                            && cvt_rn_bf16_f32(arch, g.acc_words[t][hi_ai]).allows(hi_h as int)
                    })
                    &&& st.packed_regs[t].get((cv.dst_r.id, 0int)) == Some(g.acc_ideals[t][lo_ai])
                    &&& st.packed_regs[t].get((cv.dst_r.id, 1int)) == Some(g.acc_ideals[t][hi_ai])
                })
            &&& (forall|g_w: int, sc: int|
                0 <= g_w < 4 && 0 <= sc < g.epi_st_done[g_w] ==> #[trigger] pf_epi_st_chunk_ok(
                    rc,
                    g,
                    st,
                    epi_arrive_pc,
                    epi_wait_pc,
                    g_w,
                    sc,
                ))
        },
        _ => true,
    }
}

#[verifier::opaque]
pub open spec fn pf_epi_tma_stores_inv(
    se: PfStepEnv,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    st: CtaState,
) -> bool {
    let rc = se.rc;
    let nb = rc.lay.n_blks as nat;
    match plan.flavor {
        PrefetchFlavor::WgmmaTmaEpi { epi_store_sites, epi_commit_pc, epi_bulk_wait_pc, .. } => {
            let pc0 = st.threads[0].pc;
            &&& g.epi_stores_issued == pf_tma_stores_before(epi_store_sites@, pc0)
            &&& g.epi_committed == (pc0 > epi_commit_pc)
            &&& g.epi_waited == (pc0 > epi_bulk_wait_pc)
            &&& spec_thread_bulk_group(st.next_bulk_group, 0nat) == if g.epi_committed {
                1nat
            } else {
                0nat
            }
            &&& (forall|blk: int|
                0 <= blk < nb && (#[trigger] g.epi_store_retired[blk]) ==> blk
                    < g.epi_stores_issued)
            &&& (g.epi_waited ==> st.pending_stores.len() == 0 && (forall|blk: int|
                0 <= blk < nb ==> #[trigger] g.epi_store_retired[blk]))
            &&& (forall|i: int|
                0 <= i < st.pending_stores.len() ==> {
                    let ps = #[trigger] st.pending_stores[i];
                    exists|blk: int|
                        0 <= blk < g.epi_stores_issued && !g.epi_store_retired[blk] && {
                            let b = pf_epi_box(&rc.l, rc.place, rc.lay, rc.ctx0, blk as nat);
                            let m_base = (rc.ctx0.coords.cta_y as int) * (rc.lay.tile_m as int);
                            let n_base = (rc.ctx0.coords.cta_x as int) * (rc.lay.tile_n as int) + 64
                                * blk;
                            &&& ps.issuer == 0 && ps.map_id == rc.lay.c_map_id
                            &&& ps.smem_addr == b.smem_base && ps.total_bytes == 8192
                            &&& ps.coords == seq![n_base, m_base]
                            &&& ps.group_id == if g.epi_committed {
                                Some(0nat)
                            } else {
                                None
                            }
                            &&& (ps.smem_read_done ==> ps.snapshot_bytes.len() == 4096
                                && ps.snapshot_ideals.len() == 4096 && forall|k: int|
                                0 <= k < 4096 ==> pf_out_cell_ok(
                                    rc,
                                    b.global_pos(k / 64, k % 64),
                                    #[trigger] ps.snapshot_bytes[k],
                                    ps.snapshot_ideals[k],
                                ))
                        }
                })
            &&& (forall|i: int, j: int|
                0 <= i < j < st.pending_stores.len() ==> (#[trigger] st.pending_stores[i]).smem_addr
                    != (#[trigger] st.pending_stores[j]).smem_addr)
            &&& (forall|blk: int|
                0 <= blk < g.epi_stores_issued && !(#[trigger] g.epi_store_retired[blk]) ==> exists|
                    i: int,
                |
                    0 <= i < st.pending_stores.len() && (#[trigger] st.pending_stores[i]).smem_addr
                        == pf_epi_blk(&rc.l, rc.place, rc.lay, blk as nat))
            &&& (forall|blk: int|
                0 <= blk < nb && (#[trigger] g.epi_store_retired[blk]) ==> {
                    let base = g.epi_store_ev_base[blk];
                    &&& base + 4096 <= st.events[0].len()
                    &&& (forall|b2: int|
                        0 <= b2 < nb && b2 != blk && g.epi_store_retired[b2] ==> base + 4096
                            <= g.epi_store_ev_base[b2] || g.epi_store_ev_base[b2] + 4096 <= base)
                    &&& (forall|k: int|
                        0 <= k < 4096 ==> {
                            let r_g = (rc.ctx0.coords.cta_y as int) * (rc.lay.tile_m as int) + k
                                / 64;
                            let c_g = (rc.ctx0.coords.cta_x as int) * (rc.lay.tile_n as int) + 64
                                * blk + k % 64;
                            let ga = pf_out_cell_addr(rc, r_g, c_g);
                            let e = #[trigger] st.events[0][base as int + k];
                            &&& e.is_write && e.addr == ga && e.width == 2
                            &&& st.global_ideal.dom().contains(ga)
                            &&& pf_out_cell_ok(rc, seq![r_g, c_g], e.bytes, st.global_ideal[ga])
                        })
                })
        },
        _ => true,
    }
}

#[verifier::opaque]
pub open spec fn pf_epi_scalar_inv(
    se: PfStepEnv,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    st: CtaState,
) -> bool {
    let rc = se.rc;
    match plan.flavor {
        PrefetchFlavor::MmaScalarEpi { store_sites, .. } => {
            &&& st.pending_stores.len() == 0 && st.pending_wgmmas.len() == 0
            &&& (forall|t: int|
                0 <= t < 32 ==> {
                    &&& (#[trigger] g.scalar_stored[t]) == pf_scalar_before(
                        store_sites@,
                        st.threads[t].pc,
                    )
                    &&& g.scalar_stored[t] <= 32
                    &&& (forall|k: int|
                        0 <= k < g.scalar_stored[t] ==> {
                            let (r_g, c_g) = pf_out_coord(rc.lay, rc.ctx0, t, k as nat);
                            let ga = pf_out_cell_addr(rc, r_g, c_g);
                            let idx = #[trigger] g.scalar_ev_idx[t][k];
                            &&& 0 <= idx < st.events[t].len()
                            &&& (k > 0 ==> g.scalar_ev_idx[t][k - 1] < idx)
                            &&& st.events[t][idx].is_write && st.events[t][idx].addr == ga
                            &&& st.events[t][idx].width == 2
                            &&& st.global_ideal.dom().contains(ga)
                            &&& pf_out_cell_ok(
                                rc,
                                seq![r_g, c_g],
                                st.events[t][idx].bytes,
                                st.global_ideal[ga],
                            )
                        })
                })
        },
        PrefetchFlavor::WgmmaTmaEpi { .. } => forall|t: int|
            0 <= t < rc.lay.num_threads as int ==> #[trigger] g.scalar_stored[t] == 0,
    }
}

#[verifier::opaque]
pub open spec fn pf_events_inv(
    se: PfStepEnv,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    st: CtaState,
) -> bool {
    let rc = se.rc;
    let n = rc.lay.num_threads as nat;
    let nb = rc.lay.n_blks as nat;
    &&& (forall|t: int, ei: int|
        0 <= t < n && 0 <= ei < st.events[t].len() ==> {
            let e = #[trigger] st.events[t][ei];
            &&& valid_event_data(e)
            &&& if !e.is_write {
                exists|rb: u32, rp: Shape|
                    rb != rc.lay.out_buf && readable_buffer(&rc.s, rb as int) && event_at(
                        &rc.s,
                        &rc.inp,
                        rc.ctx0,
                        e,
                        rb,
                        rp,
                    )
            } else {
                match plan.flavor {
                    PrefetchFlavor::WgmmaTmaEpi { .. } => t == 0 && exists|blk: int|
                        0 <= blk < nb && (#[trigger] g.epi_store_retired[blk])
                            && g.epi_store_ev_base[blk] <= ei < g.epi_store_ev_base[blk] + 4096,
                    PrefetchFlavor::MmaScalarEpi { .. } => exists|k: int|
                        0 <= k < g.scalar_stored[t] && (#[trigger] g.scalar_ev_idx[t][k]) == ei,
                }
            }
        })
    &&& (forall|a: int| #[trigger]
        st.global_ideal.dom().contains(a) ==> exists|r: int, c: int|
            0 <= r < rc.lay.tile_m && 0 <= c < rc.lay.tile_n && a == #[trigger] pf_out_cell_addr(
                rc,
                (rc.ctx0.coords.cta_y as int) * (rc.lay.tile_m as int) + r,
                (rc.ctx0.coords.cta_x as int) * (rc.lay.tile_n as int) + c,
            ))
    &&& ((forall|blk: int| 0 <= blk < nb ==> !g.epi_store_retired[blk]) && (forall|t: int|
        0 <= t < n ==> g.scalar_stored[t] == 0) ==> st.global_ideal == Map::<int, Cut>::empty() && (
    forall|t: int| 0 <= t < n ==> (#[trigger] st.threads[t]).mem == rc.mem))
    &&& (st.pending_loads.len() > 0 ==> (forall|blk: int|
        0 <= blk < nb ==> !g.epi_store_retired[blk]) && (forall|t: int|
        0 <= t < n ==> g.scalar_stored[t] == 0))
}

} // verus!
