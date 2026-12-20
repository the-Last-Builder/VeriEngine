//! Hopper (`TcBackend::Wgmma`) opaque phase-local invariant `tc_wgmma_local_inv`,
//! initial state, and PC ordering.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
pub use super::cta_wgmma_clocks::*;
pub use super::cta_wgmma_inv_frame::*;
pub use super::cta_wgmma_order::*;
use super::cta_wgmma_seq::*;
pub use super::cta_wgmma_spec::*;
use super::error_s1::*;
use super::plan_types::*;
use crate::tiled::pipeline_ring::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::opspec::value::*;
use vstd::prelude::*;

verus! {

/// Pending Stage-1 `WgmmaMmaAsyncSsBf16` correspondence for warpgroup `wg`.
pub open spec fn tc_hopper_s1_pending_ok(
    ctx: TcCtaCtx,
    st: CtaState,
    g: TcCtaGhost,
    wg: int,
    m: nat,
    committed: bool,
) -> bool {
    let leader = 128 * wg;
    let geo = ctx.geo();
    let iter = g.th[leader].iter;
    let cs = tc_c_slot(geo.stages as nat, iter);
    let wgp = wg_pending(st.pending_wgmmas, wg as nat);
    let d_set = regf32_seq_set(ctx.plan.lp.s_regs@);
    let k0 = ctx.k_slot_addr(cs, 0);
    let k_end = k0 + (geo.kv_tile_bytes as int);
    let q0 = ctx.q_wg_smem_base(wg);
    let q_end = q0 + (geo.q_wg_bytes as int);
    &&& wgp.len() == m
    &&& (committed ==> st.next_wgmma_group[wg] >= 1)
    &&& (forall|pi: int|
        0 <= pi < m ==> {
            let pw = #[trigger] wgp[pi];
            &&& pw.warpgroup == wg as nat && pw.n_dim == 64
            &&& pw.d_reg_ids == d_set && pw.a_reg_ids == Set::<u32>::empty()
            &&& pw.group_id == (if committed {
                Some((st.next_wgmma_group[wg] - 1) as nat)
            } else {
                None
            })
            &&& pw.result_words.len() == 128 && pw.result_ideals.len() == 128
            &&& (forall|r: int| #[trigger]
                pw.smem_rows.contains(r) ==> (q0 <= r && r + 16 <= q_end) || (k0 <= r && r + 16
                    <= k_end))
        })
    &&& (forall|lt: int, si: int|
        #![trigger g.th[leader + lt].s1_dots[si]]
        0 <= lt < 128 && 0 <= si < 32 ==> {
            let t = leader + lt;
            let row = tc_o_row(ctx, t, si);
            let j = (iter as int) * 64 + tc_s_col(ctx, t, si);
            let ch = g.th[t].s1_dots[si];
            let sid = ctx.plan.lp.s_regs@[si].id;
            &&& s1_chain_valid(ctx.l.target_arch, geo.feat_dim, ch, m)
            &&& (forall|d: int|
                0 <= d < (16 * m) as int ==> ch.q[d] == ctx.q_half(row, d) && ch.k[d] == ctx.k_half(
                    j,
                    d,
                ))
            &&& (forall|pi: int|
                0 <= pi < m ==> {
                    let pw = #[trigger] wgp[pi];
                    &&& pw.result_words[lt][sid] == ch.words[pi + 1] as int
                    &&& pw.result_ideals[lt][sid] == quantity::sum_cuts(
                        (16 * (pi + 1)) as nat,
                        s1_prod_cut(ch.q, ch.k),
                    )
                })
        })
}

/// Pending Stage-2 `WgmmaMmaAsyncRsBf16` correspondence (words + exact ideal `Cut`s) for warpgroup `wg`.
pub open spec fn tc_hopper_s2_pending_ok(
    ctx: TcCtaCtx,
    st: CtaState,
    g: TcCtaGhost,
    wg: int,
    m: nat,
    committed: bool,
) -> bool {
    let leader = 128 * wg;
    let geo = ctx.geo();
    let o_len = geo.o_reg_count() as int;
    let q_cta = ctx.q_cta_row0();
    let wgp = wg_pending(st.pending_wgmmas, wg as nat);
    let d_set = regf32_seq_set(ctx.plan.regs.o_regs@);
    &&& wgp.len() == m
    &&& (committed ==> st.next_wgmma_group[wg] >= 1)
    &&& (forall|pi: int|
        0 <= pi < m ==> {
            let pw = #[trigger] wgp[pi];
            &&& pw.warpgroup == wg as nat && pw.n_dim == geo.feat_dim
            &&& pw.d_reg_ids == d_set
            &&& pw.group_id == (if committed {
                Some((st.next_wgmma_group[wg] - 1) as nat)
            } else {
                None
            })
            &&& pw.result_words.len() == 128 && pw.result_ideals.len() == 128
            &&& (forall|r: int| #[trigger]
                pw.smem_rows.contains(r) ==> ctx.vt_base() <= r && r + 16 <= ctx.vt_base() + (
                geo.feat_dim as int) * 128)
            &&& (forall|lt: int, oi: int|
                #![trigger pw.result_words[lt][ctx.plan.regs.o_regs@[oi].id]]
                0 <= lt < 128 && 0 <= oi < o_len ==> {
                    let t = leader + lt;
                    let oid = ctx.plan.regs.o_regs@[oi].id;
                    let row = tc_o_row(ctx, t, oi);
                    let col = tc_o_col(ctx, t, oi);
                    let rv = ctx.row_vecs(row, col, g.row_scores[row - q_cta]);
                    let tile = g.th[t].o_tile[oi];
                    &&& pw.result_words[lt][oid] == tile.num_words[pi + 1] as int
                    &&& pw.result_ideals[lt][oid] == rv.samples().fold(
                        0,
                        tile.lo + 16 * (pi + 1),
                        tile.m_new_ideal,
                    ).numerator
                })
        })
}

/// Per-warpgroup Stage-1 and Stage-2 scratch + pending WGMMA invariant (`wg in 0..n_wgs`).
pub open spec fn tc_hopper_wg_ok(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, wg: int) -> bool {
    let leader = 128 * wg;
    let geo = ctx.geo();
    let pcs = ctx.plan.pcs;
    let lp = &ctx.plan.lp;
    let n_s = (4 * geo.d_halves) as nat;
    let wgc = tc_wgmma_ops_per_iter(geo);
    let ep_l = tc_wg_epoch_of(ctx, g.th[leader].iter, st.threads[leader].pc);
    let sub = ep_l % wgc;
    let in_loop = pcs.loop_hdr_pc as nat <= st.threads[leader].pc < pcs.loop_exit_pc as nat;
    let wgp = wg_pending(st.pending_wgmmas, wg as nat);
    &&& (forall|lt: int|
        #![trigger st.threads[leader + lt]]
        0 <= lt < 128 ==> {
            let t = leader + lt;
            let pc = st.threads[t].pc;
            &&& tc_wg_epoch_of(ctx, g.th[t].iter, pc) == ep_l
            &&& (pcs.stage1_pc as nat <= pc <= s1_commit_pc(ctx) as nat ==> tc_s1_desc_regs_ok(
                ctx,
                st,
                g,
                t,
            ))
            &&& (pc == pcs.arrive_ce_pc as nat ==> {
                let cs = tc_c_slot(geo.stages as nat, g.th[t].iter);
                match g.slots[cs as int] {
                    TcSlotPhase::Readable { iter: sit, arrived, .. } => sit == g.th[t].iter
                        && !arrived[t],
                    _ => false,
                }
            })
            &&& (pcs.stage2_pc as nat <= pc < pcs.advance_pc as nat ==> {
                &&& tc_hopper_s2_entry_ok(ctx, st, g, t)
                &&& (forall|kb: int|
                    1 <= kb < 4 && pc as int == #[trigger] s2_issue_pc(ctx, kb) ==> spec_current_rd(
                        st.threads[t],
                        lp.da_s->Some_0,
                    ) == Ok(
                        encode_general_wgmma_desc(
                            ctx.vt_base() + 32 * kb,
                            16,
                            1024,
                            SwizzleKind::Xor128B,
                        ),
                    ))
            })
        })
    &&& if !in_loop || sub == 0 || sub == n_s + 3 {
        wgp.len() == 0
    } else if sub == 1 {
        wgp.len() == 0 && st.wgmma_seen_fence[wg] && st.wgmma_unfenced_f[wg] == Set::<u32>::empty()
    } else if 2 <= sub <= n_s + 1 {
        st.wgmma_seen_fence[wg] && st.wgmma_unfenced_f[wg] == Set::<u32>::empty()
            && tc_hopper_s1_pending_ok(ctx, st, g, wg, (sub - 1) as nat, false)
    } else if sub == n_s + 2 {
        tc_hopper_s1_pending_ok(ctx, st, g, wg, n_s, true)
    } else if sub == n_s + 4 {
        wgp.len() == 0 && st.wgmma_seen_fence[wg] && st.wgmma_unfenced_f[wg] == Set::<u32>::empty()
            && st.wgmma_unfenced_r[wg] == Set::<u32>::empty()
    } else if n_s + 5 <= sub <= n_s + 8 {
        st.wgmma_seen_fence[wg] && st.wgmma_unfenced_f[wg] == Set::<u32>::empty()
            && st.wgmma_unfenced_r[wg] == Set::<u32>::empty() && tc_hopper_s2_pending_ok(
            ctx,
            st,
            g,
            wg,
            (sub - n_s - 4) as nat,
            false,
        )
    } else {
        tc_hopper_s2_pending_ok(ctx, st, g, wg, 4nat, true)
    }
}

/// Cooperative `V -> V_T` transpose scratch, warp-epoch, and proxy-fence invariant.
pub open spec fn tc_hopper_vt_ok(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost) -> bool {
    let n = ctx.n_threads();
    let geo = ctx.geo();
    let lp = &ctx.plan.lp;
    let vt0 = lp.vt_start_pc as nat;
    let vtf = lp.vt_fence_pc as nat;
    let vtb = lp.vt_bar_post_pc as nat;
    let spw = tc_vt_spw(geo);
    let in_vt = vt0 <= st.threads[0].pc <= vtb;
    &&& (forall|t: int| 0 <= t < n ==> (vt0 <= (#[trigger] st.threads[t]).pc <= vtb) == in_vt)
    &&& (if in_vt {
        let cs = tc_c_slot(geo.stages as nat, g.vt.iter);
        &&& !g.vt.ready
        &&& (forall|t: int|
            0 <= t < n ==> {
                let th = #[trigger] st.threads[t];
                let gw = t / 32;
                let lane = t % 32;
                &&& g.th[t].iter == g.vt.iter
                &&& (th.pc > vt0 ==> spec_current_r(th, lp.lsc@[13]) == Ok(ctx.vt_base()))
                &&& (spw == 2 && th.pc as int == (vt0 as int) + 72 ==> spec_current_r(
                    th,
                    lp.lsc@[11],
                ) == Ok(2 * gw))
                &&& (g.vt.fenced[t] <==> th.pc > vtf)
                &&& tc_vt_strip_lane_ok(ctx, th, cs, gw, lane, 0)
                &&& (spw == 2 ==> tc_vt_strip_lane_ok(ctx, th, cs, gw, lane, 1))
            })
        &&& (forall|gw: int|
            #![trigger g.vt.warps_done[gw]]
            0 <= gw < (n / 32) as int ==> {
                let wep = tc_vt_warp_epoch_of(ctx, st.threads[32 * gw].pc);
                let done = g.vt.warps_done[gw];
                &&& done <= (4 * spw) as nat
                &&& (wep == 2 * done || (done < (4 * spw) as nat && wep == 2 * done + 1))
                &&& (forall|l: int|
                    0 <= l < 32 ==> tc_vt_warp_epoch_of(
                        ctx,
                        (#[trigger] st.threads[32 * gw + l]).pc,
                    ) == wep)
                &&& (forall|s_loc: int, j: int|
                    0 <= s_loc < spw && 0 <= j < 4 && wep == (2 * (s_loc * 4 + j) + 1) as nat
                        ==> #[trigger] tc_vt_loaded_tile_ok(ctx, st, g, gw, s_loc, j))
            })
        &&& (forall|d: int, j: int|
            #![trigger tc_swz_half_addr(ctx.vt_base(), d, j)]
            0 <= d < geo.feat_dim as int && 0 <= j < 64 ==> {
                let phys = tc_swz_half_addr(ctx.vt_base(), d, j);
                let strip = d / 16;
                let gw = strip / spw;
                let step_ord = (strip % spw) * 4 + (j / 16);
                let any_fenced = exists|l: int| 0 <= l < 32 && #[trigger] g.vt.fenced[32 * gw + l];
                if step_ord < g.vt.warps_done[gw] as int {
                    if any_fenced {
                        !st.smem_unpublished_generic.dom().contains(phys)
                            && !st.smem_unpublished_generic.dom().contains(phys + 1)
                    } else {
                        (st.smem_unpublished_generic.dom().contains(phys) ==> forall|l: int|
                            0 <= l < 32 ==> #[trigger] spec_smem_write_observed(
                                st,
                                32 * gw + l,
                                phys,
                            )) && (st.smem_unpublished_generic.dom().contains(phys + 1) ==> forall|
                            l: int,
                        |
                            0 <= l < 32 ==> #[trigger] spec_smem_write_observed(
                                st,
                                32 * gw + l,
                                phys + 1,
                            ))
                    }
                } else {
                    !st.smem_unpublished_generic.dom().contains(phys)
                        && !st.smem_unpublished_generic.dom().contains(phys + 1)
                }
            })
    } else {
        &&& (forall|a: int|
            ctx.vt_base() <= a < ctx.vt_base() + (geo.feat_dim as int) * 128
                ==> !#[trigger] st.smem_unpublished_generic.dom().contains(a))
        &&& (forall|t: int|
            0 <= t < n && vtb < (#[trigger] st.threads[t]).pc < ctx.plan.pcs.loop_exit_pc as nat
                ==> g.vt.ready && g.vt.iter == g.th[t].iter)
    })
}

/// Global Hopper clock, epoch, barrier `observed`, `Q` readiness, and `V_T` frame invariants.
pub open spec fn tc_hopper_global_ok(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost) -> bool {
    let n = ctx.n_threads();
    let geo = ctx.geo();
    let pcs = ctx.plan.pcs;
    let lp = &ctx.plan.lp;
    &&& geo.backend == TcBackend::Wgmma
    &&& (forall|t: int| 0 <= t < n ==> (#[trigger] st.bar_epoch[t]) == st.bar_epoch[0])
    &&& tc_hopper_vclock_wf(ctx, st)
    &&& hopper_phase_clocks(st, n)
    &&& ((exists|t: int|
        0 <= t < n && (#[trigger] st.threads[t]).pc < pcs.loop_exit_pc as nat && g.th[t].q_waited)
        ==> g.q_phase is Ready)
    &&& (forall|a: int|
        ctx.vt_base() <= a < ctx.vt_base() + (geo.feat_dim as int) * 128
            ==> !#[trigger] st.smem_tma_sync.dom().contains(a))
    &&& (forall|si: nat|
        si < geo.stages ==> match #[trigger] g.slots[si as int] {
            TcSlotPhase::Readable { .. } => st.barriers[ctx.empty_bar_addr(si)].observed,
            _ => true,
        })
    &&& (geo.n_wgs == 1 && !(exists|t: int|
        0 <= t < n && lp.vt_start_pc as nat <= (#[trigger] st.threads[t]).pc
            <= lp.wgmma_wait_s2_pc as nat) ==> forall|t: int, a: int|
        0 <= t < n && ctx.vt_base() <= a < ctx.vt_base() + (geo.feat_dim as int) * 128
            ==> #[trigger] smem_byte_writable(st.vclock[t], st.tma_acquired[t], st, a, false))
}

/// Complete Hopper-exclusive phase-local inductive invariant
/// covering `[stage1_pc ..= arrive_ce_pc]` and `[stage2_pc .. advance_pc)`.
#[verifier::opaque]
pub open spec fn tc_wgmma_local_inv(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost) -> bool {
    &&& tc_hopper_global_ok(ctx, st, g)
    &&& tc_hopper_vt_ok(ctx, st, g)
    &&& (forall|wg: int|
        0 <= wg < ctx.geo().n_wgs as int ==> #[trigger] tc_hopper_wg_ok(ctx, st, g, wg))
}

/// Initial CTA state `cta_initial` satisfies `tc_wgmma_local_inv`.
pub proof fn lemma_wgmma_local_init(ctx: TcCtaCtx, g0: TcCtaGhost)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
        tc_cta_inv(ctx, cta_initial(&ctx.p, ctx.mem, ctx.n_threads()), g0),
    ensures
        tc_wgmma_local_inv(ctx, cta_initial(&ctx.p, ctx.mem, ctx.n_threads()), g0),
{
    lemma_cta_regions_valid(ctx);
    lemma_hopper_pcs_order(ctx);
    let st = cta_initial(&ctx.p, ctx.mem, ctx.n_threads());
    reveal(tc_inv_shapes);
    reveal(tc_inv_barriers);
    reveal(tc_inv_smem);
    reveal(tc_inv_pending);
    reveal(tc_inv_threads);
    reveal(tc_wgmma_local_inv);
    assert(st.pending_wgmmas.len() == 0 && st.pending_loads.len() == 0 && st.barriers == Map::<
        int,
        verikernel_model::satisfaction::grouped::barrier::transaction::phase::Phase,
    >::empty());
    assert(forall|t: int|
        0 <= t < ctx.n_threads() ==> (#[trigger] st.threads[t]).pc == 0 && !g0.th[t].q_waited) by {
        assert forall|t: int| 0 <= t < ctx.n_threads() implies (#[trigger] st.threads[t]).pc == 0
            && !g0.th[t].q_waited by {
            touch(st.threads[t]);
            assert(tc_th_prologue_ok(ctx, st, g0, t));
        }
    }
    assert forall|si: nat| si < ctx.geo().stages implies !((
    #[trigger] g0.slots[si as int]) is Readable) by {
        touch(ctx.full_bar_addr(si));
    }
    assert forall|wg: int| 0 <= wg < ctx.geo().n_wgs as int implies #[trigger] tc_hopper_wg_ok(
        ctx,
        st,
        g0,
        wg,
    ) by {
        reveal(Seq::filter);
        assert(wg_pending(st.pending_wgmmas, wg as nat) =~= Seq::<PendingWgmma>::empty());
        assert forall|lt: int|
            #![trigger st.threads[128 * wg + lt]]
            0 <= lt < 128 implies tc_wg_epoch_of(
            ctx,
            g0.th[128 * wg + lt].iter,
            st.threads[128 * wg + lt].pc,
        ) == 0nat by {
            assert(st.threads[128 * wg + lt].pc == 0);
        }
    }
}

} // verus!
