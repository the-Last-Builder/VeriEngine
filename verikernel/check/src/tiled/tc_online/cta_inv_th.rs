//! Sixth opaque clause `tc_inv_threads(ctx, st, g)` and top-level CTA inductive
//! invariant `tc_cta_inv(ctx, st, g)` for two-stage tensor-core online rescaling
//! across Hopper (`Wgmma`) and Blackwell (`MmaSync`).
use super::cta_ctx::*;
use super::cta_inv::*;
use super::error_p_bf16::*;
use super::error_s1::*;
use super::plan_epi::*;
use super::plan_loop_shared::*;
use super::plan_prologue::*;
use super::plan_sym::*;
use super::plan_types::*;
use super::types::*;
use crate::tiled::pipeline_ring::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

/// Symbolic snapshot entering a straight-line prologue segment `[seg_lo .. seg_hi]`.
#[verifier::opaque]
pub open spec fn tc_prologue_sf_at(ctx: TcCtaCtx, pc: nat) -> Option<TcSymView> {
    let pm = &ctx.pm;
    let lines = ctx.lines();
    let geo = ctx.geo();
    let regs = &ctx.plan.regs;
    let sf0 = TcSymView {
        r: Seq::new(ctx.p.reg_r_count as nat, |_: int| TcSymU32::Unknown),
        rd: Seq::new(ctx.p.reg_rd_count as nat, |_: int| TcSymU64::Unknown),
        p: Seq::new(ctx.p.reg_p_count as nat, |_: int| TcSymPred::Unknown),
        f: Seq::new(ctx.p.reg_f_count as nat, |_: int| TcSymF32::Unknown),
    };
    if pc <= pm.init_if_pc as nat {
        tc_sym_run_spec(geo, lines, 0, pc as int, sf0)
    } else {
        match tc_sym_run_spec(geo, lines, 0, pm.init_if_pc as int, sf0) {
            Some(sf1) => {
                let sf1k0 = tc_sym_retain_persist(geo, regs, sf1);
                let sf1k = TcSymView {
                    rd: sf1k0.rd.update(pm.desc_q.id as int, sf1.rd[pm.desc_q.id as int]),
                    ..sf1k0
                };
                if pc <= pm.bar0_pc as nat {
                    Some(sf1k)
                } else if pc <= pm.load_if_pc as nat {
                    tc_sym_run_spec(geo, lines, (pm.bar0_pc + 1) as int, pc as int, sf1k)
                } else {
                    match tc_sym_run_spec(
                        geo,
                        lines,
                        (pm.bar0_pc + 1) as int,
                        pm.load_if_pc as int,
                        sf1k,
                    ) {
                        Some(sf2) => {
                            let sf2k = tc_sym_retain_persist(geo, regs, sf2);
                            let sf2k_q = TcSymView {
                                rd: sf2k.rd.update(
                                    pm.desc_q.id as int,
                                    sf2.rd[pm.desc_q.id as int],
                                ),
                                ..sf2k
                            };
                            if pc < pm.q_wait_pc as nat {
                                Some(sf2k_q)
                            } else if pc < (pm.q_wait_pc + 3) as nat {
                                Some(sf2k)
                            } else if pc <= pm.loop_hdr_pc as nat {
                                tc_sym_run_spec(
                                    geo,
                                    lines,
                                    (pm.q_wait_pc + 3) as int,
                                    pc as int,
                                    sf2k,
                                )
                            } else {
                                None
                            }
                        },
                        None => None,
                    }
                }
            },
            None => None,
        }
    }
}

/// Prologue per-thread invariant (`pc < loop_hdr_pc`).
pub open spec fn tc_th_prologue_ok(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, t: int) -> bool {
    let th = st.threads[t];
    let gt = g.th[t];
    let pm = &ctx.pm;
    let geo = ctx.geo();
    let sf_opt = tc_prologue_sf_at(ctx, th.pc);
    &&& gt.iter == 0
    &&& sf_opt is Some
    &&& tc_sym_agrees(
        geo,
        &ctx.l,
        ctx.place(),
        ctx.members()[t],
        sf_opt->Some_0,
        th,
        st.ideal_regs[t],
    )
    &&& (th.pc < (pm.q_wait_pc + 2) as nat ==> !gt.q_waited)
    &&& (th.pc >= (pm.q_wait_pc + 3) as nat ==> gt.q_waited)
    &&& (th.pc == (pm.q_wait_pc + 2) as nat ==> spec_current_p(th, pm.top_p) == Ok(gt.q_waited))
    &&& (forall|si: nat|
        si < geo.stages ==> gt.slot_laps[si as int] == 0 && gt.empty_laps[si as int] == 0)
    &&& (t > 0 ==> !((pm.init_if_pc as nat) < th.pc && th.pc < (pm.bar0_pc - 1) as nat) && !((
    pm.load_if_pc as nat) < th.pc && th.pc < (pm.q_wait_pc - 1) as nat))
    &&& (t == 0 && th.pc == (pm.init_if_pc + 1) as nat ==> g.q_phase is Uninit)
    &&& (t == 0 && th.pc > (pm.init_if_pc + 1) as nat ==> !(g.q_phase is Uninit))
}

/// Persistent + loop-carried + running-accumulator invariant (`pc >= loop_hdr_pc`).
pub open spec fn tc_th_persist_ok(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, t: int) -> bool {
    let th = st.threads[t];
    let gt = g.th[t];
    let geo = ctx.geo();
    let regs = &ctx.plan.regs;
    let pcs = ctx.plan.pcs;
    let tc = ctx.members()[t];
    let stages = geo.stages as nat;
    let bc = geo.bc as nat;
    let q_cta = ctx.q_cta_row0();
    let wg_id = ctx.t_wg(t);
    let warp = ctx.t_warp(t);
    let lane = ctx.t_lane(t);
    let o_len = geo.o_reg_count() as int;
    let post_c = th.pc >= (pcs.advance_pc + 5) as nat && th.pc < pcs.loop_exit_pc as nat;
    let post_p = th.pc >= (pcs.advance_pc + 10) as nat && th.pc < pcs.loop_exit_pc as nat;
    let post_k = th.pc >= pcs.loop_latch_pc as nat && th.pc < pcs.loop_exit_pc as nat;
    let post_j = th.pc == (pcs.loop_latch_pc + 1) as nat;
    let c_it = if post_c {
        gt.iter + 1
    } else {
        gt.iter
    };
    let p_it = if post_p {
        gt.iter + 1
    } else {
        gt.iter
    };
    let k_it = if post_k {
        gt.iter + 1
    } else {
        gt.iter
    };
    let j_it = if post_j {
        gt.iter + 1
    } else {
        gt.iter
    };
    &&& gt.q_waited
    &&& spec_current_r(th, regs.head) == Ok(ctx.cta_head())
    &&& spec_current_r(th, regs.batch) == Ok(ctx.cta_batch())
    &&& spec_current_r(th, regs.kv_head) == Ok(ctx.kv_head())
    &&& spec_current_r(th, regs.q_cta_row0) == Ok(q_cta)
    &&& spec_current_r(th, regs.kv_limit) == Ok(ctx.kv_limit())
    &&& spec_current_r(th, regs.q_wg_row0) == Ok(q_cta + 64 * wg_id)
    &&& spec_current_r(th, regs.arena_base) == Ok(ctx.arena_base())
    &&& spec_current_r(th, regs.full_base) == Ok(ctx.full_bar_addr(0))
    &&& spec_current_r(th, regs.empty_base) == Ok(ctx.empty_bar_addr(0))
    &&& spec_current_r(th, regs.q_wg_smem) == Ok(ctx.q_wg_smem_base(wg_id))
    &&& spec_current_r(th, regs.d0) == Ok(0)
    &&& (geo.d_halves == 2 ==> regs.d64 is Some && spec_current_r(th, regs.d64->Some_0) == Ok(64))
    &&& spec_current_r(th, regs.row0_glob) == Ok(ctx.t_row0(t))
    &&& spec_current_r(th, regs.pair) == Ok(2 * (lane % 4))
    &&& spec_current_r(th, regs.lane_lo16) == Ok(lane % 16)
    &&& spec_current_r(th, regs.col_lane) == Ok((lane / 16) * 16)
    &&& spec_current_p(th, regs.is_leader) == Ok(t == 0)
    &&& spec_current_rd(th, regs.desc_k) == Ok(tc.params_u64[geo.k_param_id] as int)
    &&& spec_current_rd(th, regs.desc_v) == Ok(tc.params_u64[geo.v_param_id] as int)
    &&& (match geo.backend {
        TcBackend::Wgmma => {
            &&& regs.warp is Some && spec_current_r(th, regs.warp->Some_0) == Ok(warp)
            &&& regs.gwarp is Some && spec_current_r(th, regs.gwarp->Some_0) == Ok(ctx.t_gwarp(t))
            &&& regs.dst_row_lane is Some && spec_current_r(th, regs.dst_row_lane->Some_0) == Ok(
                (lane % 8) + (lane / 16) * 8,
            )
            &&& regs.dst_col_lane is Some && spec_current_r(th, regs.dst_col_lane->Some_0) == Ok(
                ((lane / 8) % 2) * 16,
            )
            &&& regs.dq0 is Some && spec_current_rd(th, regs.dq0->Some_0) == Ok(
                encode_general_wgmma_desc(
                    ctx.q_tile_addr(wg_id, 0),
                    16,
                    1024,
                    SwizzleKind::Xor128B,
                ),
            )
            &&& (geo.d_halves == 2 ==> regs.dq1 is Some && spec_current_rd(th, regs.dq1->Some_0)
                == Ok(
                encode_general_wgmma_desc(
                    ctx.q_tile_addr(wg_id, 1),
                    16,
                    1024,
                    SwizzleKind::Xor128B,
                ),
            ))
            &&& regs.dvt0 is Some && spec_current_rd(th, regs.dvt0->Some_0) == Ok(
                encode_general_wgmma_desc(ctx.vt_base(), 16, 1024, SwizzleKind::Xor128B),
            )
        },
        TcBackend::MmaSync => {
            &&& regs.row1_glob is Some && spec_current_r(th, regs.row1_glob->Some_0) == Ok(
                ctx.t_row1(t),
            )
            &&& regs.warp_row is Some && spec_current_r(th, regs.warp_row->Some_0) == Ok(
                warp * 16 + (lane % 16),
            )
        },
    })
    &&& (th.pc < pcs.loop_exit_pc as nat ==> {
        &&& (th.pc != (pcs.advance_pc + 3) as nat && th.pc != (pcs.advance_pc + 4) as nat
            ==> spec_current_r(th, regs.c_slot) == Ok(tc_c_slot(stages, c_it) as int)
            && spec_current_r(th, regs.c_par) == Ok(tc_c_par(stages, c_it) as int))
        &&& (th.pc != (pcs.advance_pc + 8) as nat && th.pc != (pcs.advance_pc + 9) as nat
            ==> spec_current_r(th, regs.p_slot) == Ok(tc_p_slot(stages, p_it) as int)
            && spec_current_r(th, regs.p_par) == Ok(tc_p_par(stages, p_it) as int))
        &&& spec_current_r(th, regs.k_prod) == Ok(tc_k_prod(stages, bc, k_it) as int)
        &&& spec_current_r(th, regs.kv_j) == Ok((j_it * bc) as int)
    })
    &&& (forall|oi: int|
        #![trigger gt.o_acc[oi]]
        0 <= oi < o_len ==> {
            let row = tc_o_row(ctx, t, oi);
            let col = tc_o_col(ctx, t, oi);
            let rv = ctx.row_vecs(row, col, g.row_scores[row - q_cta]);
            let acc = gt.o_acc[oi];
            let done_iters: int = if th.pc >= pcs.advance_pc as nat && th.pc
                < pcs.loop_exit_pc as nat {
                (gt.iter + 1) as int
            } else {
                gt.iter as int
            };
            &&& acc.t == done_iters && acc.k_done == done_iters * (bc as int)
            &&& (row < done_iters * (bc as int) ==> acc.mass_ge_one)
            &&& tc_online_acc_inv(rv, acc)
            &&& (th.pc < (pcs.rescale_pc + 8) as nat || ((pcs.advance_pc as nat) <= th.pc && th.pc
                <= (pcs.loop_exit_pc as nat)) ==> {
                let m_r = if (oi % 4) < 2 {
                    regs.m0
                } else {
                    regs.m1
                };
                let l_r = if (oi % 4) < 2 {
                    regs.l0
                } else {
                    regs.l1
                };
                let iv = IdealValues { regs: st.ideal_regs[t], words: st.global_ideal };
                let fold = rv.samples().fold(0, acc.k_done, acc.m_ideal);
                &&& spec_current_f(th, m_r) == Ok(acc.m_word)
                &&& spec_current_f(th, l_r) == Ok(acc.mass_word)
                &&& spec_current_f(th, regs.o_regs@[oi]) == Ok(acc.num_word)
                &&& ideal_reg(th, iv, m_r) == Some(acc.m_ideal)
                &&& ideal_reg(th, iv, l_r) == Some(fold.mass)
                &&& ideal_reg(th, iv, regs.o_regs@[oi]) == Some(fold.numerator)
            })
        })
}

/// Stage-1 dot-product clause of `tc_th_loop_ok`.
pub open spec fn tc_th_loop_s1_ok(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, t: int) -> bool {
    let th = st.threads[t];
    let gt = g.th[t];
    let geo = ctx.geo();
    let pcs = ctx.plan.pcs;
    let lp = &ctx.plan.lp;
    let bc = geo.bc as nat;
    let s_len = geo.s_reg_count() as int;
    let s1_steps = (geo.feat_dim / 16) as nat;
    let iv = IdealValues { regs: st.ideal_regs[t], words: st.global_ideal };
    forall|si: int|
        #![trigger gt.s1_dots[si]]
        0 <= si < s_len ==> {
            let row = tc_o_row(ctx, t, si);
            let j = (gt.iter * bc) as int + tc_s_col(ctx, t, si);
            let ch = gt.s1_dots[si];
            &&& s1_chain_valid(ctx.l.target_arch, geo.feat_dim, ch, s1_steps)
            &&& (forall|d: int|
                0 <= d < geo.feat_dim as int ==> ch.q[d] == ctx.q_half(row, d) && ch.k[d]
                    == ctx.k_half(j, d))
            &&& (th.pc <= pcs.scale_pc as nat ==> spec_current_f(th, lp.s_regs@[si]) == Ok(
                ch.words[s1_steps as int] as int,
            ) && ideal_reg(th, iv, lp.s_regs@[si]) == Some(
                verimath_model::analysis::Cut::point(ctx.row_dot(row, j)),
            ))
        }
}

/// Scaled/masked Stage-1 score clause of `tc_th_loop_ok`.
pub open spec fn tc_th_loop_scaled_ok(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, t: int) -> bool {
    let th = st.threads[t];
    let gt = g.th[t];
    let geo = ctx.geo();
    let pcs = ctx.plan.pcs;
    let lp = &ctx.plan.lp;
    let bc = geo.bc as nat;
    let s_len = geo.s_reg_count() as int;
    let q_cta = ctx.q_cta_row0();
    forall|si: int|
        #![trigger gt.s_scaled[si]]
        0 <= si < s_len ==> {
            let row = tc_o_row(ctx, t, si);
            let j = (gt.iter * bc) as int + tc_s_col(ctx, t, si);
            &&& gt.s_scaled[si] == g.row_scores[row - q_cta][j]
            &&& (th.pc < (pcs.rescale_pc + 8) as nat ==> spec_current_f(th, lp.s_regs@[si]) == Ok(
                if j <= row {
                    gt.s_scaled[si]
                } else {
                    TC_NEG_16 as int
                },
            ))
        }
}

/// Stage-2 packed weights and rescaled-O tile clause of `tc_th_loop_ok`.
pub open spec fn tc_th_loop_s2_ok(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, t: int) -> bool {
    let th = st.threads[t];
    let gt = g.th[t];
    let geo = ctx.geo();
    let regs = &ctx.plan.regs;
    let pcs = ctx.plan.pcs;
    let lp = &ctx.plan.lp;
    let bc = geo.bc as nat;
    let n_pack = (geo.s_reg_count() as int) / 2;
    let o_len = geo.o_reg_count() as int;
    let q_cta = ctx.q_cta_row0();
    let iv = IdealValues { regs: st.ideal_regs[t], words: st.global_ideal };
    &&& (forall|r: int|
        #![trigger lp.lsc@[r]]
        0 <= r < n_pack ==> {
            let pr = lp.lsc@[r];
            let lo = gt.p_bf16[2 * r];
            let hi = gt.p_bf16[2 * r + 1];
            let row = tc_o_row(ctx, t, 2 * r);
            let j0 = (gt.iter * bc) as int + tc_s_col(ctx, t, 2 * r);
            let j1 = (gt.iter * bc) as int + tc_s_col(ctx, t, 2 * r + 1);
            let mi = if ((2 * r) % 4) < 2 {
                gt.o_tile[0].m_new_ideal
            } else {
                gt.o_tile[2].m_new_ideal
            };
            &&& spec_current_r(th, pr) == Ok((lo as int) + 65536 * (hi as int))
            &&& st.packed_regs[t].get((pr.id, 0int)) == Some(tc_weight_ideal(ctx, row, j0, mi))
            &&& st.packed_regs[t].get((pr.id, 1int)) == Some(tc_weight_ideal(ctx, row, j1, mi))
        })
    &&& (forall|oi: int|
        #![trigger gt.o_tile[oi]]
        0 <= oi < o_len ==> {
            let row = tc_o_row(ctx, t, oi);
            let col = tc_o_col(ctx, t, oi);
            let rv = ctx.row_vecs(row, col, g.row_scores[row - q_cta]);
            let tile = gt.o_tile[oi];
            let m_r = if (oi % 4) < 2 {
                regs.m0
            } else {
                regs.m1
            };
            let l_r = if (oi % 4) < 2 {
                regs.l0
            } else {
                regs.l1
            };
            &&& tile.lo == (gt.iter * bc) as int && tile.hi == ((gt.iter + 1) * bc) as int
            &&& tc_bf16_tile_valid(rv, gt.o_acc[oi], tile)
            &&& spec_current_f(th, m_r) == Ok(tile.m_new)
            &&& spec_current_f(th, l_r) == Ok(tile.mass_next)
            &&& ideal_reg(th, iv, m_r) == Some(tile.m_new_ideal)
            &&& ideal_reg(th, iv, l_r) == Some(rv.samples().fold(0, tile.hi, tile.m_new_ideal).mass)
            &&& (th.pc == pcs.stage2_pc as nat ==> spec_current_f(th, regs.o_regs@[oi]) == Ok(
                tile.num_rescaled,
            ) && ideal_reg(th, iv, regs.o_regs@[oi]) == Some(
                rv.samples().fold(0, tile.lo, tile.m_new_ideal).numerator,
            ))
            &&& (geo.backend == TcBackend::MmaSync && th.pc == pcs.arrive_ce_pc as nat
                ==> spec_current_f(th, regs.o_regs@[oi]) == Ok(
                tile.num_words[tile.num_words.len() - 1] as int,
            ) && ideal_reg(th, iv, regs.o_regs@[oi]) == Some(
                rv.samples().fold(0, tile.hi, tile.m_new_ideal).numerator,
            ))
        })
}

/// Loop-body stage invariants (`loop_hdr_pc <= pc < loop_exit_pc`).
pub open spec fn tc_th_loop_ok(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, t: int) -> bool {
    let th = st.threads[t];
    let gt = g.th[t];
    let geo = ctx.geo();
    let pcs = ctx.plan.pcs;
    let lp = &ctx.plan.lp;
    let stages = geo.stages as nat;
    &&& (th.pc > (pcs.loop_hdr_pc + 2) as nat ==> gt.iter < ctx.num_iters())
    &&& (th.pc == (pcs.loop_hdr_pc + 2) as nat ==> spec_current_p(th, lp.cond_pred) == Ok(
        gt.iter < ctx.num_iters(),
    ))
    &&& (t > 0 ==> !((pcs.loop_body_pc as nat) + 1 < th.pc && th.pc < (lp.pref_if_end as nat)))
    &&& (th.pc >= (pcs.wait_full_pc + 6) as nat ==> {
        let cs = tc_c_slot(stages, gt.iter);
        &&& (th.pc <= pcs.arrive_ce_pc as nat ==> spec_current_r(th, lp.lsc@[15]) == Ok(
            ctx.empty_bar_addr(cs),
        ))
        &&& gt.slot_laps[cs as int] == gt.iter / stages + 1
    })
    &&& (th.pc >= pcs.stage1_pc as nat && th.pc < pcs.arrive_ce_pc as nat ==> {
        let cs = tc_c_slot(stages, gt.iter);
        &&& spec_current_r(th, lp.lsc@[14]) == Ok(ctx.v_slot_addr(cs, 0))
        &&& g.slots[cs as int] is Readable
        &&& match g.slots[cs as int] {
            TcSlotPhase::Readable { iter: sit, arrived, .. } => sit == gt.iter && !arrived[t],
            _ => false,
        }
    })
    &&& (th.pc >= pcs.stage1_pc as nat && th.pc <= pcs.after_s1_pc as nat ==> {
        let ck_r = match geo.backend {
            TcBackend::Wgmma => lp.lsc@[2],
            TcBackend::MmaSync => lp.lsc@[13],
        };
        let cs = tc_c_slot(stages, gt.iter);
        spec_current_r(th, ck_r) == Ok(ctx.k_slot_addr(cs, 0))
    })
    &&& (th.pc >= (if geo.backend == TcBackend::Wgmma {
        pcs.arrive_ce_pc
    } else {
        pcs.scale_pc
    }) as nat && th.pc < pcs.max_shfl0_pc as nat ==> tc_th_loop_s1_ok(ctx, st, g, t))
    &&& (th.pc >= pcs.max_shfl0_pc as nat && th.pc < pcs.ex2_pc as nat ==> tc_th_loop_scaled_ok(
        ctx,
        st,
        g,
        t,
    ))
    &&& (th.pc >= pcs.stage2_pc as nat && th.pc < pcs.advance_pc as nat ==> tc_th_loop_s2_ok(
        ctx,
        st,
        g,
        t,
    ))
}

/// Epilogue per-thread invariant (`loop_exit_pc <= pc <= ret_pc`).
pub open spec fn tc_th_epi_ok(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, t: int) -> bool {
    let th = st.threads[t];
    let gt = g.th[t];
    let geo = ctx.geo();
    let regs = &ctx.plan.regs;
    let pcs = ctx.plan.pcs;
    let epi = ctx.plan.epi;
    let o_len = geo.o_reg_count() as int;
    let gw = ctx.t_gwarp(t);
    &&& gt.iter == ctx.num_iters()
    &&& (th.pc > pcs.epi_rcp_pc as nat ==> spec_current_rd(th, epi.desc_o_r) == Ok(
        ctx.members()[t].params_u64[geo.o_param_id] as int,
    ))
    &&& (th.pc >= (pcs.epi_rcp_pc + 2) as nat ==> spec_current_f(th, epi.inv0_r) is Ok)
    &&& (th.pc >= (pcs.epi_rcp_pc + 3) as nat ==> spec_current_f(th, epi.inv1_r) is Ok)
    &&& (th.pc >= pcs.epi_bar0_pc as nat ==> forall|oi: int|
        #![trigger gt.o_norm_f32[oi]]
        0 <= oi < o_len ==> {
            let row = tc_o_row(ctx, t, oi);
            let col = tc_o_col(ctx, t, oi);
            let q = gt.o_norm_f32[oi];
            let iv = IdealValues { regs: st.ideal_regs[t], words: st.global_ideal };
            &&& spec_current_f(th, regs.o_regs@[oi]) == Ok(q)
            &&& ideal_reg(th, iv, regs.o_regs@[oi]) == Some(tc_out_ideal(ctx, row, col))
            &&& Storage::F32.finite(q)
            &&& verikernel_model::hardware::scalar::packed::castable(q)
            &&& (forall|b: int| #[trigger]
                verikernel_model::hardware::scalar::cvt_rn_bf16_f32(ctx.l.target_arch, q).allows(b)
                    ==> 0 <= b < 65536 && tc_out_bf16_ok(ctx, row, col, b as u16))
        })
    &&& (th.pc > pcs.epi_bar0_pc as nat ==> g.q_phase is ReusedForO)
    &&& (th.pc >= pcs.epi_st_pc as nat ==> spec_current_r(th, epi.warp_row_r) == Ok(
        ctx.t_warp(t) * 16 + (ctx.t_lane(t) % 16),
    ))
    &&& (th.pc >= pcs.epi_fence_pc as nat ==> g.epi.warps_done[gw] == (4 * geo.d_halves) as nat)
    &&& (th.pc > pcs.epi_fence_pc as nat ==> g.epi.fenced[t])
    &&& (th.pc > pcs.epi_bar1_pc as nat ==> g.epi.bar1_done)
    &&& (t > 0 ==> !((pcs.epi_store_if_pc as nat) < th.pc && th.pc < (epi.store_end_pc as nat)))
    &&& (t == 0 && th.pc >= epi.store_end_pc as nat ==> {
        &&& g.epi.stores_issued == (geo.n_wgs * geo.d_halves) as nat
        &&& g.epi.stores_committed
        &&& (forall|ti: int|
            0 <= ti < (geo.n_wgs * geo.d_halves) as int ==> #[trigger] g.epi.store_retired[ti])
    })
}

/// Clause 6: Complete per-thread register, control, and numerical invariant.
#[verifier::opaque]
pub open spec fn tc_inv_threads(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost) -> bool {
    let n = ctx.n_threads();
    let pcs = ctx.plan.pcs;
    forall|t: int|
        0 <= t < n ==> {
            let pc = (#[trigger] st.threads[t]).pc;
            if pc < pcs.loop_hdr_pc as nat {
                tc_th_prologue_ok(ctx, st, g, t)
            } else if pc < pcs.loop_exit_pc as nat {
                tc_th_persist_ok(ctx, st, g, t) && tc_th_loop_ok(ctx, st, g, t)
            } else {
                tc_th_persist_ok(ctx, st, g, t) && tc_th_epi_ok(ctx, st, g, t)
            }
        }
}

/// Top-level CTA inductive invariant conjoining all 6 opaque clauses.
pub open spec fn tc_cta_inv(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost) -> bool {
    &&& tc_inv_shapes(ctx, st, g)
    &&& tc_inv_barriers(ctx, st, g)
    &&& tc_inv_smem(ctx, st, g)
    &&& tc_inv_pending(ctx, st, g)
    &&& tc_inv_events(ctx, st, g)
    &&& tc_inv_threads(ctx, st, g)
}

/// Opaque boundary for `tc_prologue_sf_at` on the barrier-init band `(init_if_pc ..= bar0_pc + 1]`.
pub proof fn lemma_prologue_sf_at_init(ctx: TcCtaCtx)
    requires
        0 < ctx.pm.init_if_pc < ctx.pm.bar0_pc < ctx.pm.load_if_pc,
        ctx.pm.bar0_pc + 1 <= ctx.lines().len(),
    ensures
        forall|pc: nat|
            (ctx.pm.init_if_pc as nat) < pc <= (ctx.pm.bar0_pc + 1) as nat
                && #[trigger] tc_prologue_sf_at(ctx, pc) is Some ==> tc_prologue_sf_at(
                ctx,
                ctx.pm.init_if_pc as nat,
            ) is Some,
        tc_prologue_sf_at(ctx, ctx.pm.init_if_pc as nat) is Some ==> ({
            let sf1 = tc_prologue_sf_at(ctx, ctx.pm.init_if_pc as nat)->Some_0;
            let sf1k0 = tc_sym_retain_persist(ctx.geo(), &ctx.plan.regs, sf1);
            let sf1k = TcSymView {
                rd: sf1k0.rd.update(ctx.pm.desc_q.id as int, sf1.rd[ctx.pm.desc_q.id as int]),
                ..sf1k0
            };
            forall|pc: nat|
                (ctx.pm.init_if_pc as nat) < pc <= (ctx.pm.bar0_pc + 1) as nat
                    ==> #[trigger] tc_prologue_sf_at(ctx, pc) == Some(sf1k)
        }),
{
    reveal(tc_prologue_sf_at);
    if tc_prologue_sf_at(ctx, ctx.pm.init_if_pc as nat) is Some {
        assert forall|pc: nat|
            (ctx.pm.init_if_pc as nat) < pc <= (ctx.pm.bar0_pc
                + 1) as nat implies #[trigger] tc_prologue_sf_at(ctx, pc) == tc_prologue_sf_at(
            ctx,
            ctx.pm.bar0_pc as nat,
        ) by {
            if pc == (ctx.pm.bar0_pc + 1) as nat {
                let sf1 = tc_prologue_sf_at(ctx, ctx.pm.init_if_pc as nat)->Some_0;
                let sf1k0 = tc_sym_retain_persist(ctx.geo(), &ctx.plan.regs, sf1);
                let sf1k = TcSymView {
                    rd: sf1k0.rd.update(ctx.pm.desc_q.id as int, sf1.rd[ctx.pm.desc_q.id as int]),
                    ..sf1k0
                };
                assert(tc_sym_run_spec(
                    ctx.geo(),
                    ctx.lines(),
                    (ctx.pm.bar0_pc + 1) as int,
                    (ctx.pm.bar0_pc + 1) as int,
                    sf1k,
                ) == Some(sf1k));
            }
        }
    }
}

/// Opaque boundary for `tc_prologue_sf_at` on the load/wait band `(load_if_pc ..= q_wait_pc + 3]`.
pub proof fn lemma_prologue_sf_at_load(ctx: TcCtaCtx)
    requires
        0 < ctx.pm.init_if_pc < ctx.pm.bar0_pc < ctx.pm.load_if_pc < ctx.pm.q_wait_pc,
        ctx.pm.q_wait_pc + 3 <= ctx.pm.loop_hdr_pc < ctx.lines().len(),
    ensures
        forall|pc: nat|
            (ctx.pm.load_if_pc as nat) < pc <= (ctx.pm.q_wait_pc + 3) as nat
                && #[trigger] tc_prologue_sf_at(ctx, pc) is Some ==> tc_prologue_sf_at(
                ctx,
                ctx.pm.load_if_pc as nat,
            ) is Some,
        tc_prologue_sf_at(ctx, ctx.pm.load_if_pc as nat) is Some ==> ({
            let sf2 = tc_prologue_sf_at(ctx, ctx.pm.load_if_pc as nat)->Some_0;
            let sf2k = tc_sym_retain_persist(ctx.geo(), &ctx.plan.regs, sf2);
            let sf2k_q = TcSymView {
                rd: sf2k.rd.update(ctx.pm.desc_q.id as int, sf2.rd[ctx.pm.desc_q.id as int]),
                ..sf2k
            };
            &&& (forall|pc: nat|
                (ctx.pm.load_if_pc as nat) < pc < (ctx.pm.q_wait_pc as nat)
                    ==> #[trigger] tc_prologue_sf_at(ctx, pc) == Some(sf2k_q))
            &&& (forall|pc: nat|
                (ctx.pm.q_wait_pc as nat) <= pc <= (ctx.pm.q_wait_pc + 3) as nat
                    ==> #[trigger] tc_prologue_sf_at(ctx, pc) == Some(sf2k))
        }),
{
    reveal(tc_prologue_sf_at);
    if tc_prologue_sf_at(ctx, ctx.pm.load_if_pc as nat) is Some {
        let sf2 = tc_prologue_sf_at(ctx, ctx.pm.load_if_pc as nat)->Some_0;
        let sf2k = tc_sym_retain_persist(ctx.geo(), &ctx.plan.regs, sf2);
        assert(tc_sym_run_spec(
            ctx.geo(),
            ctx.lines(),
            (ctx.pm.q_wait_pc + 3) as int,
            (ctx.pm.q_wait_pc + 3) as int,
            sf2k,
        ) == Some(sf2k));
    }
}

/// Opaque boundary for `tc_prologue_sf_at` on the 3 straight-line symbolic prologue segments.
pub proof fn lemma_prologue_sf_at_seg(ctx: TcCtaCtx, pc: int) -> (res: (int, int, TcSymView))
    requires
        0 < ctx.pm.init_if_pc < ctx.pm.bar0_pc < ctx.pm.load_if_pc < ctx.pm.q_wait_pc,
        ctx.pm.q_wait_pc + 3 <= ctx.pm.loop_hdr_pc < ctx.lines().len(),
        (0 <= pc < ctx.pm.init_if_pc as int) || (ctx.pm.bar0_pc as int + 1 <= pc
            < ctx.pm.load_if_pc as int) || (ctx.pm.q_wait_pc as int + 3 <= pc
            < ctx.pm.loop_hdr_pc as int),
        tc_prologue_sf_at(ctx, pc as nat) is Some,
    ensures
        res.0 <= pc < res.1,
        (res.0 == 0 && res.1 == ctx.pm.init_if_pc as int) || (res.0 == ctx.pm.bar0_pc as int + 1
            && res.1 == ctx.pm.load_if_pc as int) || (res.0 == ctx.pm.q_wait_pc as int + 3 && res.1
            == ctx.pm.loop_hdr_pc as int),
        tc_prologue_sf_at(ctx, res.0 as nat) == Some(res.2),
        tc_prologue_sf_at(ctx, pc as nat) == tc_sym_run_spec(
            ctx.geo(),
            ctx.lines(),
            res.0,
            pc,
            res.2,
        ),
        tc_prologue_sf_at(ctx, (pc + 1) as nat) == tc_sym_run_spec(
            ctx.geo(),
            ctx.lines(),
            res.0,
            pc + 1,
            res.2,
        ),
{
    reveal(tc_prologue_sf_at);
    let pm = &ctx.pm;
    let (seg_lo, seg_hi) = if pc < pm.init_if_pc as int {
        (0int, pm.init_if_pc as int)
    } else if pc < pm.load_if_pc as int {
        (pm.bar0_pc as int + 1, pm.load_if_pc as int)
    } else {
        (pm.q_wait_pc as int + 3, pm.loop_hdr_pc as int)
    };
    let sf_base = tc_prologue_sf_at(ctx, seg_lo as nat)->Some_0;
    assert(tc_sym_run_spec(ctx.geo(), ctx.lines(), seg_lo, seg_lo, sf_base) == Some(sf_base));
    (seg_lo, seg_hi, sf_base)
}

} // verus!
