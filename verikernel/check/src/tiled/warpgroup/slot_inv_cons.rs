//! Opaque CTA invariant clauses 5-6 (`wg_cons_inv`, `wg_epi_inv`) and top-level `wg_cta_inv`.
use super::plan_geo::*;
use super::slot_inv_base::*;
use super::slot_inv_ring::*;
use super::sym::*;
use super::{WgCtx, WgEpiloguePlan, WgPlan};
use crate::tiled::contraction_eval::*;
use crate::tiled::pipeline::ring_layout::*;
use crate::tiled::pipeline::sym_val::*;
use verikernel_model::global_effects::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::analysis::Cut;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::tensor::Shape;
use verimath_model::opspec::Storage;
use vstd::prelude::*;

verus! {

/// Clause 5: Consumer WG `1..W` PC range, symbolic registers, WGMMA state, and `Bf16Dot` prefix.
#[verifier::opaque]
pub open spec fn wg_cons_inv(ctx: WgCtx, plan: WgPlan, st: CtaState, g: WgGhost) -> bool {
    let lay = plan.layout;
    let pcs = plan.pcs;
    let stgs = lay.stages as nat;
    let cth = lay.cons_threads();
    let lines = ctx.lines();
    &&& g.cons_iter.len() == cth && g.wgmma_k.len() == lay.cons_wgs as nat
    &&& g.wgmma_committed.len() == lay.cons_wgs as nat && g.acc_words.len() == cth
    &&& (forall|ct: int| 0 <= ct < cth ==> (#[trigger] g.acc_words[ct]).len() == lay.num_acc())
    &&& if !g.bar_done {
        &&& (forall|ct: int| 0 <= ct < cth ==> g.cons_iter[ct] == 0)
        &&& (forall|cwg: int|
            0 <= cwg < lay.cons_wgs as int ==> g.wgmma_k[cwg] == 0 && !g.wgmma_committed[cwg])
    } else {
        &&& (forall|pi: int|
            0 <= pi < st.pending_wgmmas.len() ==> 1 <= (#[trigger] st.pending_wgmmas[pi]).warpgroup
                < lay.n_wgs())
        &&& (forall|ct: int|
            #![trigger st.threads[128 + ct]]
            0 <= ct < cth ==> {
                let t = 128 + ct;
                let cwg = ct / 128;
                let wg = (1 + cwg) as nat;
                let lt = ct % 128;
                let th = st.threads[t];
                let k = g.cons_iter[ct];
                let waited = wg_passed_wait(
                    lines,
                    pcs.cons_wait_pc,
                    pcs.cons_wait_bra_pc,
                    pcs.cons_arr_empty_pc,
                    th,
                );
                let waited_cur = wg_passed_wait(
                    lines,
                    pcs.cons_wait_pc,
                    pcs.cons_wait_bra_pc,
                    pcs.cons_back_bra_pc,
                    th,
                );
                &&& k <= lay.trips()
                &&& ((pcs.bar_sync_pc < th.pc <= pcs.split_bra_pc) || (pcs.cons_label_pc <= th.pc
                    <= pcs.ret_pc))
                &&& (!g.wg_reg_done[wg as int] <==> th.pc <= pcs.cons_inc_pc)
                &&& (th.pc < pcs.cons_hdr_pc ==> k == 0)
                &&& (th.pc >= pcs.cons_exit_label_pc ==> k == lay.trips())
                &&& (pcs.cons_cond_bra_pc < th.pc <= pcs.cons_back_bra_pc ==> k < lay.trips())
                &&& (th.pc < pcs.done_label_pc ==> plan.sym_at@[th.pc as int].matches_thread(
                    wg_eval_env(ctx, plan, t, k),
                    th,
                ))
                &&& (th.pc == pcs.cons_wait_bra_pc ==> {
                    let wp = wg_wait_pred(lines, pcs.cons_wait_pc);
                    (wp.id as int) < th.p.len() && th.p[wp.id as int] is Some
                })
                &&& st.warp_branch_history[t] == wg_branch_hist_for(
                    lines,
                    plan,
                    t,
                    th.pc,
                    k,
                    CollectiveScope::Warp,
                )
                &&& st.wg_branch_history[t] == wg_branch_hist_for(
                    lines,
                    plan,
                    t,
                    th.pc,
                    k,
                    CollectiveScope::Warpgroup,
                )
                &&& (forall|si: nat|
                    si < stgs ==> {
                        let fm = #[trigger] lay.full_bar_addr(&ctx.l, ctx.place(), si);
                        let laps = slot_laps_done(k, stgs, si);
                        wg_cursor_val(st.consumer_cursor[t], fm) == if k < lay.trips() && si == k
                            % stgs && waited_cur {
                            laps + 1
                        } else {
                            laps
                        }
                    })
                &&& (k < lay.trips() && waited ==> {
                    let si = k % stgs;
                    let ep = k / stgs;
                    let fm = lay.full_bar_addr(&ctx.l, ctx.place(), si);
                    &&& st.barriers[fm].observed
                    &&& tma_has_acquired(st.tma_acquired[t], fm, ep)
                    &&& match g.slots[si as int] {
                        SlotPhase::Readable { epoch, arrived } => epoch == ep && !arrived[ct],
                        _ => false,
                    }
                })
                &&& (forall|a: int|
                    0 <= a < lay.num_acc() ==> {
                        let reg = #[trigger] pcs.cons_acc_regs@[a];
                        if th.pc >= pcs.cons_hdr_pc {
                            let steps = wg_cons_steps(plan, st, g, ct);
                            match wgmma_latest_pending(st.pending_wgmmas, wg as int, reg.id) {
                                Some(pw) => pw.result_words.len() == 128 && pw.result_ideals.len()
                                    == 128 && pw.result_words[lt].dom().contains(reg.id)
                                    && pw.result_ideals[lt].dom().contains(reg.id)
                                    && pw.result_words[lt][reg.id] == g.acc_words[ct][a]
                                    && wg_acc_word_ok(
                                    ctx,
                                    plan,
                                    ct,
                                    a,
                                    pw.result_words[lt][reg.id],
                                    pw.result_ideals[lt][reg.id],
                                    steps,
                                ),
                                None => {
                                    let iv = IdealValues {
                                        regs: st.ideal_regs[t],
                                        words: st.global_ideal,
                                    };
                                    &&& th.f[reg.id as int] == Some(g.acc_words[ct][a])
                                    &&& (steps > 0 ==> st.ideal_regs[t].dom().contains(reg.id))
                                    &&& ideal_reg(th, iv, reg) is Some
                                    &&& wg_acc_word_ok(
                                        ctx,
                                        plan,
                                        ct,
                                        a,
                                        g.acc_words[ct][a],
                                        ideal_reg(th, iv, reg)->Some_0,
                                        steps,
                                    )
                                },
                            }
                        } else {
                            forall|zpc: int|
                                (pcs.cons_inc_pc as int) < zpc < (th.pc as int)
                                    && #[trigger] lines[zpc] == (FlatPtxLine::Inst {
                                    inst: KernelInst::MovF32 {
                                        dst_f: reg,
                                        src_f32: F32Operand::Bits { bits: 0 },
                                    },
                                }) ==> th.f[reg.id as int] == Some(0)
                                    && !st.ideal_regs[t].dom().contains(reg.id)
                        }
                    })
            })
        &&& (forall|cwg: int|
            0 <= cwg < lay.cons_wgs as int ==> {
                let wg = (1 + cwg) as nat;
                let in_block = pcs.cons_wgmma_fence_pc < st.threads[128 * (wg as int)].pc
                    && st.threads[128 * (wg as int)].pc <= pcs.cons_wgmma_wait_pc;
                let wg_pws = st.pending_wgmmas.filter(|pw: PendingWgmma| pw.warpgroup == wg);
                &&& (#[trigger] g.wgmma_k[cwg]) <= lay.k_steps as nat
                &&& (g.wgmma_committed[cwg] ==> g.wgmma_k[cwg] == lay.k_steps as nat)
                &&& (forall|lt: int|
                    0 <= lt < 128 ==> #[trigger] wg_cons_wgmma_iter(pcs, g, st, 128 * cwg + lt)
                        == wg_cons_wgmma_iter(pcs, g, st, 128 * cwg))
                &&& (in_block <==> (exists|lt: int|
                    #![trigger st.threads[128 * (1 + cwg) + lt]]
                    0 <= lt < 128 && pcs.cons_wgmma_fence_pc < st.threads[128 * (1 + cwg) + lt].pc
                        <= pcs.cons_wgmma_wait_pc))
                &&& (in_block ==> {
                    let iter0 = g.cons_iter[128 * cwg];
                    let si = iter0 % stgs;
                    let lo_pc = if g.wgmma_k[cwg] == 0 {
                        pcs.cons_wgmma_fence_pc
                    } else {
                        pcs.cons_wgmma_pcs@[g.wgmma_k[cwg] as int - 1]
                    };
                    let hi_pc = if g.wgmma_k[cwg] < lay.k_steps as nat {
                        pcs.cons_wgmma_pcs@[g.wgmma_k[cwg] as int]
                    } else if !g.wgmma_committed[cwg] {
                        pcs.cons_commit_pc
                    } else {
                        pcs.cons_wgmma_wait_pc
                    };
                    &&& st.wgmma_seen_fence[wg as int]
                    &&& st.wgmma_unfenced_f[wg as int] == Set::<u32>::empty()
                    &&& wg_pws.len() == g.wgmma_k[cwg]
                    &&& (g.wgmma_committed[cwg] ==> st.next_wgmma_group[wg as int] > 0)
                    &&& (forall|lt: int|
                        #![trigger st.threads[128 * (1 + cwg) + lt]]
                        0 <= lt < 128 ==> {
                            let ct = 128 * cwg + lt;
                            let th = st.threads[128 * (1 + cwg) + lt];
                            &&& g.cons_iter[ct] == iter0
                            &&& lo_pc < th.pc <= hi_pc
                            &&& (g.wgmma_committed[cwg] <==> th.pc == pcs.cons_wgmma_wait_pc)
                        })
                    &&& (forall|pi: int|
                        #![trigger wg_pws[pi]]
                        0 <= pi < wg_pws.len() ==> {
                            let pw = wg_pws[pi];
                            let sa = lay.slot_a_addr(&ctx.l, ctx.place(), si);
                            let sb = lay.slot_b_addr(&ctx.l, ctx.place(), si);
                            &&& pw.n_dim == lay.tile_n && pw.a_reg_ids == Set::<u32>::empty()
                            &&& pw.d_reg_ids == regf32_seq_set(pcs.cons_acc_regs@)
                            &&& pw.group_id == if g.wgmma_committed[cwg] {
                                Some((st.next_wgmma_group[wg as int] - 1) as nat)
                            } else {
                                None
                            }
                            &&& pw.result_words.len() == 128 && pw.result_ideals.len() == 128
                            &&& (forall|lt: int|
                                0 <= lt < 128 ==> (#[trigger] pw.result_words[lt]).dom()
                                    == regf32_seq_set(pcs.cons_acc_regs@)
                                    && pw.result_ideals[lt].dom() == regf32_seq_set(
                                    pcs.cons_acc_regs@,
                                ))
                            &&& (forall|r: int| #[trigger]
                                pw.smem_rows.contains(r) ==> (sa <= r && r + 16 <= sa + (
                                lay.a_bytes as int)) || (sb <= r && r + 16 <= sb + (
                                lay.b_bytes as int)))
                        })
                })
                &&& (!in_block ==> g.wgmma_k[cwg] == 0 && !g.wgmma_committed[cwg] && wg_pws.len()
                    == 0)
            })
    }
}

/// Clause 6: Epilogue (`GlobalStore` or `TmaStoreS2g`) SMEM, `epi_bar`, `pending_stores`, and `events`/`global_ideal`.
#[verifier::opaque]
pub open spec fn wg_epi_inv(ctx: WgCtx, plan: WgPlan, st: CtaState, g: WgGhost) -> bool {
    let lay = plan.layout;
    let cth = lay.cons_threads();
    let n = ctx.n_threads();
    &&& g.epi.warps_done.len() == 4 * (lay.cons_wgs as nat)
    &&& g.epi.fenced.len() == cth && g.epi.epi_arrived.len() == cth
    &&& g.epi.stores_done.len() == cth && g.epi.store_ev_idx.len() == cth
    &&& (!g.bar_done ==> st.global_ideal == Map::<int, Cut>::empty())
    &&& (forall|t: int| 1 <= t < 128 ==> (#[trigger] st.events[t]).len() == 0)
    &&& (forall|i: int|
        0 <= i < st.events[0].len() ==> {
            let e = #[trigger] st.events[0][i];
            &&& valid_event_data(e) && !e.is_write
            &&& exists|rb: u32, rp: Shape|
                rb != lay.out_buf && readable_buffer(&ctx.s, rb as int) && #[trigger] event_at(
                    &ctx.s,
                    &ctx.inp,
                    ctx.ctx0(),
                    e,
                    rb,
                    rp,
                )
        })
    &&& match plan.epilogue {
        WgEpiloguePlan::GlobalStore { stores } => {
            &&& st.pending_stores.len() == 0
            &&& st.smem_last_write == Map::<int, (nat, nat)>::empty()
            &&& st.smem_unpublished_generic == Map::<int, nat>::empty()
            &&& (forall|a: int| #[trigger]
                st.global_ideal.dom().contains(a) ==> exists|ct: int, k: nat|
                    #![trigger wg_cell_coord(ctx, plan, ct, k as int)]
                    0 <= ct < cth && k < g.epi.stores_done[ct] && a == cell_address(
                        &ctx.s,
                        &ctx.inp,
                        ctx.ctx0(),
                        lay.out_buf,
                        seq![
                            wg_cell_coord(ctx, plan, ct, k as int).0,
                            wg_cell_coord(ctx, plan, ct, k as int).1,
                        ],
                    ))
            &&& (forall|ct: int|
                0 <= ct < cth ==> {
                    let t = 128 + ct;
                    let sd = #[trigger] g.epi.stores_done[ct];
                    &&& sd <= lay.num_acc() && st.events[t].len() == sd
                    &&& (!g.bar_done ==> sd == 0)
                    &&& (g.bar_done ==> forall|k: int|
                        0 <= k < stores@.len() ==> (k < sd <==> st.threads[t].pc > (
                        #[trigger] stores@[k]).pc))
                    &&& (forall|k: nat|
                        k < sd ==> {
                            let (row, col) = wg_cell_coord(ctx, plan, ct, k as int);
                            let addr = cell_address(
                                &ctx.s,
                                &ctx.inp,
                                ctx.ctx0(),
                                lay.out_buf,
                                seq![row, col],
                            );
                            let exact_c = contraction_exact_cut(
                                &ctx.inp,
                                lay.lhs_buf as int,
                                lay.rhs_buf as int,
                                Seq::empty(),
                                row,
                                col,
                                lay.k_val as nat,
                            );
                            &&& #[trigger] g.epi.store_ev_idx[ct].dom().contains(k)
                            &&& g.epi.store_ev_idx[ct][k] == k as int
                            &&& ({
                                let ev = st.events[t][g.epi.store_ev_idx[ct][k]];
                                &&& ev.is_write && ev.addr == addr && ev.width
                                    == lay.elem_bytes() as nat
                                &&& wg_out_bytes_ok(ctx, plan, row, col, ev.bytes)
                                &&& st.global_ideal.get(addr) == Some(exact_c)
                            })
                        })
                })
        },
        WgEpiloguePlan::TmaStoreS2g {
            epi_bar_region,
            epi_off,
            epi_bytes,
            epi_swizzle,
            c_map_id,
            stmatrix_sites,
            fence_pc,
            arr_pc,
            wait_pc,
            wait_bra_pc,
            s2g_pc,
            commit_pc,
            bulk_wait_pc,
            ..
        } => {
            let eb = region_base_addr(&ctx.l, ctx.place(), epi_bar_region)->Some_0;
            let eaddr = region_base_addr(&ctx.l, ctx.place(), lay.arena_region)->Some_0 + (
            epi_off as int);
            let rem = wg_count_false(g.epi.epi_arrived);
            &&& (forall|t: int| 128 < t < n ==> (#[trigger] st.events[t]).len() == 0)
            &&& (!g.epi.s2g_retired ==> st.global_ideal == Map::<int, Cut>::empty())
            &&& (g.epi.s2g_retired ==> forall|a: int| #[trigger]
                st.global_ideal.dom().contains(a) ==> exists|r_loc: int, c_loc: int|
                    0 <= r_loc < (lay.tile_m as int) && 0 <= c_loc < (lay.tile_n as int) && a
                        == #[trigger] wg_out_cell_addr(ctx, plan, r_loc, c_loc))
            &&& if !g.bar_done {
                &&& (forall|cw: int|
                    0 <= cw < 4 * (lay.cons_wgs as int) ==> g.epi.warps_done[cw] == 0)
                &&& (forall|ct: int| 0 <= ct < cth ==> !g.epi.fenced[ct] && !g.epi.epi_arrived[ct])
                &&& !g.epi.s2g_issued && !g.epi.s2g_committed && !g.epi.s2g_read_done
                    && !g.epi.s2g_retired
                &&& st.events[128].len() == 0
            } else {
                &&& (forall|cw: int|
                    0 <= cw < 4 * (lay.cons_wgs as int) ==> {
                        let wd = #[trigger] g.epi.warps_done[cw];
                        &&& wd <= stmatrix_sites@.len()
                        &&& (forall|lane: int, ch: int|
                            0 <= lane < 32 && 0 <= ch < stmatrix_sites@.len() ==> (ch < wd <==> (
                            #[trigger] st.threads[128 + 32 * cw + lane]).pc > (
                            #[trigger] stmatrix_sites@[ch]).pc))
                    })
                &&& (forall|ct: int|
                    #![trigger st.threads[128 + ct]]
                    0 <= ct < cth ==> {
                        let t = 128 + ct;
                        let th = st.threads[t];
                        &&& (g.epi.fenced[ct] <==> th.pc > fence_pc)
                        &&& (g.epi.epi_arrived[ct] <==> th.pc > arr_pc)
                        &&& (ct > 0 ==> !(s2g_pc <= th.pc <= bulk_wait_pc))
                        &&& (th.pc == wait_bra_pc ==> {
                            let wp = wg_wait_pred(ctx.lines(), wait_pc);
                            (wp.id as int) < th.p.len() && th.p[wp.id as int] is Some
                        })
                        &&& wg_cursor_val(st.consumer_cursor[t], eb) == if wg_passed_wait(
                            ctx.lines(),
                            wait_pc,
                            wait_bra_pc,
                            plan.pcs.ret_pc,
                            th,
                        ) {
                            1nat
                        } else {
                            0nat
                        }
                        &&& (plan.pcs.cons_exit_label_pc < th.pc && th.pc < plan.pcs.done_label_pc
                            ==> forall|rid: int|
                            #![trigger plan.sym_at@[st.threads[128 + ct].pc as int].r[rid]]
                            0 <= rid < plan.sym_at@[th.pc as int].r.len()
                                ==> match plan.sym_at@[th.pc as int].r[rid] {
                                WgSymU32::PackedBf16 { lo_acc, hi_acc } => {
                                    let (lr, lc) = wg_cell_coord(ctx, plan, ct, lo_acc as int);
                                    let (hr, hc) = wg_cell_coord(ctx, plan, ct, hi_acc as int);
                                    let lc_cut = contraction_exact_cut(
                                        &ctx.inp,
                                        lay.lhs_buf as int,
                                        lay.rhs_buf as int,
                                        Seq::empty(),
                                        lr,
                                        lc,
                                        lay.k_val as nat,
                                    );
                                    let hc_cut = contraction_exact_cut(
                                        &ctx.inp,
                                        lay.lhs_buf as int,
                                        lay.rhs_buf as int,
                                        Seq::empty(),
                                        hr,
                                        hc,
                                        lay.k_val as nat,
                                    );
                                    &&& th.r[rid] is Some
                                    &&& wg_out_bytes_ok(
                                        ctx,
                                        plan,
                                        lr,
                                        lc,
                                        seq![
                                            th.r[rid]->Some_0 % 256,
                                            (th.r[rid]->Some_0 / 256) % 256,
                                        ],
                                    )
                                    &&& wg_out_bytes_ok(
                                        ctx,
                                        plan,
                                        hr,
                                        hc,
                                        seq![
                                            (th.r[rid]->Some_0 / 65536) % 256,
                                            (th.r[rid]->Some_0 / 16777216) % 256,
                                        ],
                                    )
                                    &&& st.packed_regs[t].get((rid as u32, 0)) == Some(lc_cut)
                                    &&& st.packed_regs[t].get((rid as u32, 1)) == Some(hc_cut)
                                },
                                _ => true,
                            })
                    })
                &&& st.barriers[eb].address == eb && st.barriers[eb].expected == cth
                    && st.barriers[eb].debt == 0
                &&& (rem > 0 ==> st.barriers[eb].generation == 0 && st.barriers[eb].pending == rem
                    && st.barriers[eb].observed)
                &&& (rem == 0 ==> st.barriers[eb].generation == 1 && st.barriers[eb].pending == cth
                    && st.barrier_phase_vclock.dom().contains((eb, 0nat)))
                &&& (wg_passed_wait(
                    ctx.lines(),
                    wait_pc,
                    wait_bra_pc,
                    plan.pcs.ret_pc,
                    st.threads[128],
                ) ==> st.barriers[eb].generation == 1 && st.barrier_phase_vclock.dom().contains(
                    (eb, 0nat),
                ) && forall|u: int|
                    0 <= u < n ==> st.vclock[128][u] >= st.barrier_phase_vclock[(eb, 0nat)][u])
                &&& (forall|a: int|
                    eaddr <= a < eaddr + (epi_bytes as int) ==> {
                        &&& !#[trigger] st.smem_tma_sync.dom().contains(a)
                            && !st.smem_last_reads.dom().contains(a)
                        &&& (st.smem_last_write.dom().contains(a) ==> {
                            let (w, clk) = st.smem_last_write[a];
                            128 <= (w as int) < n && clk <= st.vclock[w as int][w as int] && (
                            g.epi.epi_arrived[(w as int) - 128]
                                ==> st.barrier_phase_vclock.dom().contains((eb, 0nat)) && clk
                                <= st.barrier_phase_vclock[(eb, 0nat)][w as int])
                        })
                        &&& (st.smem_unpublished_generic.dom().contains(a) ==> {
                            let o = st.smem_unpublished_generic[a];
                            128 <= (o as int) < n && !g.epi.fenced[(o as int) - 128]
                                && st.smem_last_write.dom().contains(a) && spec_smem_write_observed(
                                st,
                                o as int,
                                a,
                            )
                        })
                    })
                &&& (forall|r_loc: int, c_loc: int|
                    #![trigger tma_swizzle_addr(eaddr + (r_loc * (lay.tile_n as int) + c_loc) * 2, epi_swizzle)]
                    0 <= r_loc < (lay.tile_m as int) && 0 <= c_loc < (lay.tile_n as int) ==> {
                        let row = (ctx.ctx0().coords.cta_y as int) * (lay.tile_m as int) + r_loc;
                        let col = (ctx.ctx0().coords.cta_x as int) * (lay.tile_n as int) + c_loc;
                        let phys = tma_swizzle_addr(
                            eaddr + (r_loc * (lay.tile_n as int) + c_loc) * 2,
                            epi_swizzle,
                        );
                        let exact_c = contraction_exact_cut(
                            &ctx.inp,
                            lay.lhs_buf as int,
                            lay.rhs_buf as int,
                            Seq::empty(),
                            row,
                            col,
                            lay.k_val as nat,
                        );
                        if (c_loc / 16) < g.epi.warps_done[r_loc / 16] {
                            &&& eaddr <= phys && phys + 2 <= eaddr + (epi_bytes as int)
                            &&& st.smem.dom().contains(phys) && st.smem.dom().contains(phys + 1)
                            &&& wg_out_bytes_ok(
                                ctx,
                                plan,
                                row,
                                col,
                                seq![st.smem[phys], st.smem[phys + 1]],
                            )
                            &&& smem_ideal_typed(Storage::Bf16, st.smem_ideal, phys) == Some(
                                exact_c,
                            )
                        } else {
                            !st.smem_last_write.dom().contains(phys)
                                && !st.smem_last_write.dom().contains(phys + 1)
                        }
                    })
                &&& (g.epi.s2g_issued <==> st.threads[128].pc > s2g_pc)
                &&& (g.epi.s2g_committed <==> st.threads[128].pc > commit_pc)
                &&& (g.epi.s2g_retired ==> g.epi.s2g_read_done && g.epi.s2g_committed)
                &&& (st.threads[128].pc > bulk_wait_pc ==> g.epi.s2g_retired)
                &&& spec_thread_bulk_group(st.next_bulk_group, 128nat) == if g.epi.s2g_committed {
                    1nat
                } else {
                    0nat
                }
                &&& ((!g.epi.s2g_issued || g.epi.s2g_retired) ==> st.pending_stores.len() == 0)
                &&& (g.epi.s2g_issued && !g.epi.s2g_retired ==> {
                    let elems = (lay.tile_m as nat) * (lay.tile_n as nat);
                    &&& st.pending_stores.len() == 1
                    &&& ({
                        let ps = st.pending_stores[0];
                        &&& ps.issuer == 128 && ps.map_id == c_map_id && ps.smem_addr == eaddr
                            && ps.total_bytes == epi_bytes as nat
                        &&& ps.coords == seq![
                            (ctx.ctx0().coords.cta_x as int) * (lay.tile_n as int),
                            (ctx.ctx0().coords.cta_y as int) * (lay.tile_m as int),
                        ]
                        &&& ps.group_id == if g.epi.s2g_committed {
                            Some(0nat)
                        } else {
                            None
                        }
                        &&& ps.smem_read_done == g.epi.s2g_read_done
                        &&& (g.epi.s2g_read_done ==> ps.snapshot_bytes.len() == elems
                            && ps.snapshot_ideals.len() == elems && forall|k: int|
                            #![trigger st.pending_stores[0].snapshot_bytes[k]]
                            0 <= k < elems ==> {
                                let (r_loc, c_loc) = (
                                    k / (lay.tile_n as int),
                                    k % (lay.tile_n as int),
                                );
                                let (row, col) = (
                                    (ctx.ctx0().coords.cta_y as int) * (lay.tile_m as int) + r_loc,
                                    (ctx.ctx0().coords.cta_x as int) * (lay.tile_n as int) + c_loc,
                                );
                                &&& wg_out_bytes_ok(ctx, plan, row, col, ps.snapshot_bytes[k])
                                &&& ps.snapshot_ideals[k] == contraction_exact_cut(
                                    &ctx.inp,
                                    lay.lhs_buf as int,
                                    lay.rhs_buf as int,
                                    Seq::empty(),
                                    row,
                                    col,
                                    lay.k_val as nat,
                                )
                            })
                    })
                })
                &&& (!g.epi.s2g_retired ==> st.events[128].len() == 0)
                &&& (g.epi.s2g_retired ==> {
                    let elems = (lay.tile_m as nat) * (lay.tile_n as nat);
                    &&& st.events[128].len() == elems
                    &&& (forall|k: int|
                        0 <= k < elems ==> {
                            let (r_loc, c_loc) = (k / (lay.tile_n as int), k % (lay.tile_n as int));
                            let (row, col) = (
                                (ctx.ctx0().coords.cta_y as int) * (lay.tile_m as int) + r_loc,
                                (ctx.ctx0().coords.cta_x as int) * (lay.tile_n as int) + c_loc,
                            );
                            let addr = cell_address(
                                &ctx.s,
                                &ctx.inp,
                                ctx.ctx0(),
                                lay.out_buf,
                                seq![row, col],
                            );
                            let ev = #[trigger] st.events[128][k];
                            &&& ev.is_write && ev.addr == addr && ev.width == 2
                            &&& wg_out_bytes_ok(ctx, plan, row, col, ev.bytes)
                            &&& st.global_ideal.get(addr) == Some(
                                contraction_exact_cut(
                                    &ctx.inp,
                                    lay.lhs_buf as int,
                                    lay.rhs_buf as int,
                                    Seq::empty(),
                                    row,
                                    col,
                                    lay.k_val as nat,
                                ),
                            )
                        })
                })
            }
        },
    }
}

/// Top-level 6-clause CTA invariant (`#[verifier::opaque]`).
#[verifier::opaque]
pub open spec fn wg_cta_inv(ctx: WgCtx, plan: WgPlan, st: CtaState, g: WgGhost) -> bool {
    &&& wg_prologue_inv(ctx, plan, st, g)
    &&& wg_reg_inv(ctx, plan, st, g)
    &&& wg_slots_inv(ctx, plan, st, g)
    &&& wg_prod_inv(ctx, plan, st, g)
    &&& wg_cons_inv(ctx, plan, st, g)
    &&& wg_epi_inv(ctx, plan, st, g)
}

} // verus!
