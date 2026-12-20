//! Common output registers and the extra requirements of each Stage-2 backend.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_mma_inv_th::*;
use super::cta_mma_pc::*;
use super::cta_prologue_layout::*;
use super::cta_rescaling_assembly::*;
use super::cta_rescaling_lane::*;
use super::cta_rescaling_plan::*;
use super::cta_rescaling_scores::*;
use super::cta_wgmma_seq::*;
use super::cta_wgmma_spec::*;
use super::error_p_tile_aux::*;
use super::plan_types::*;
use super::types::*;
use verikernel_model::ideal::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

pub open spec fn rescaling_packed_prefix(ctx: TcCtaCtx, x: RescalingLane, t: int, n: int) -> bool {
    let lp = &ctx.plan.lp;
    let gt = x.gt;
    let lo = (gt.iter * (ctx.geo().bc as nat)) as int;
    forall|r: int|
        #![trigger lp.lsc@[r]]
        0 <= r < n ==> {
            let pr = lp.lsc@[r];
            let i = 2 * r;
            let row = tc_o_row(ctx, t, i);
            let mi = gt.o_tile[2 * tc_s_row_bit(i)].m_new_ideal;
            &&& spec_current_r(x.th, pr) == Ok(
                gt.p_bf16[i] as int + 65536 * gt.p_bf16[i + 1] as int,
            )
            &&& x.packed.get((pr.id, 0int)) == Some(
                tc_weight_ideal(ctx, row, lo + tc_s_col(ctx, t, i), mi),
            )
            &&& x.packed.get((pr.id, 1int)) == Some(
                tc_weight_ideal(ctx, row, lo + tc_s_col(ctx, t, i + 1), mi),
            )
        }
}

pub open spec fn rescaling_outputs(ctx: TcCtaCtx, x: RescalingLane, t: int) -> bool {
    let regs = &ctx.plan.regs;
    let gt = x.gt;
    let bc = ctx.geo().bc as nat;
    let f = Storage::F32;
    forall|oi: int|
        0 <= oi < ctx.geo().o_reg_count() ==> {
            let tile = #[trigger] gt.o_tile[oi];
            let acc = gt.o_acc[oi];
            let rv = output_row(ctx, x, t, oi);
            let row = tc_o_row(ctx, t, oi);
            let r = 2 * tc_s_row_bit(oi);
            let m = if r == 0 {
                regs.m0
            } else {
                regs.m1
            };
            let l = if r == 0 {
                regs.l0
            } else {
                regs.l1
            };
            &&& tile.lo == (gt.iter * bc) as int && tile.hi == ((gt.iter + 1) * bc) as int
            &&& tc_bf16_tile_valid(rv, acc, tile)
            &&& tile.m_new == gt.o_tile[r].m_new && tile.m_new_ideal == gt.o_tile[r].m_new_ideal
            &&& tile.mass_next == gt.o_tile[r].mass_next && tile.p_bf16 == gt.o_tile[r].p_bf16
            &&& spec_current_f(x.th, m) == Ok(tile.m_new)
            &&& spec_current_f(x.th, l) == Ok(tile.mass_next)
            &&& spec_current_f(x.th, regs.o_regs@[oi]) == Ok(tile.num_rescaled)
            &&& ideal_reg(x.th, x.iv, m) == Some(tile.m_new_ideal)
            &&& ideal_reg(x.th, x.iv, l) == Some(
                rv.samples().fold(0, tile.hi, tile.m_new_ideal).mass,
            )
            &&& ideal_reg(x.th, x.iv, regs.o_regs@[oi]) == Some(
                rv.samples().fold(0, tile.lo, tile.m_new_ideal).numerator,
            )
            &&& ((acc.mass_ge_one && f.decode(acc.m_word) == f.decode(tile.m_new)) || exists|j: int|

                tile.lo <= j < tile.hi && j <= row && f.decode(
                    #[trigger] x.row_scores[row - ctx.q_cta_row0()][j],
                ) == f.decode(tile.m_new))
        }
}

pub open spec fn lane_weights_match(ctx: TcCtaCtx, gt: TcThreadGhost, t: int) -> bool {
    forall|i: int|
        0 <= i < ctx.geo().s_reg_count() ==> #[trigger] gt.p_bf16[i] == gt.o_tile[2 * tc_s_row_bit(
            i,
        )].p_bf16[tc_s_col(ctx, t, i)]
}

pub open spec fn group_weights_match(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, t: int) -> bool {
    let p = ctx.plan.pcs;
    forall|u: int|
        0 <= u < ctx.n_threads() && t / 4 == u / 4 && p.stage2_pc <= (#[trigger] st.threads[u]).pc
            < p.advance_pc && g.th[u].iter == g.th[t].iter ==> {
            &&& lane_weights_match(ctx, g.th[u], u)
            &&& g.th[u].o_tile[0].m_new_ideal == g.th[t].o_tile[0].m_new_ideal
            &&& g.th[u].o_tile[2].m_new_ideal == g.th[t].o_tile[2].m_new_ideal
            &&& g.th[u].o_tile[0].p_bf16 == g.th[t].o_tile[0].p_bf16
            &&& g.th[u].o_tile[2].p_bf16 == g.th[t].o_tile[2].p_bf16
        }
}

#[verifier::rlimit(20)]
proof fn lemma_mma_entry(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, t: int)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::MmaSync,
        0 <= t < ctx.n_threads(),
        st.threads[t].pc == ctx.plan.pcs.stage2_pc,
        rescaling_outputs(ctx, rescaling_lane(st, g, t), t),
        group_weights_match(ctx, st, g, t),
        g.slots[tc_c_slot(
            ctx.geo().stages as nat,
            g.th[t].iter,
        ) as int] matches TcSlotPhase::Readable { iter, arrived, .. } && iter == g.th[t].iter
            && !arrived[t],
    ensures
        mma_s2_entry_ok(ctx, st, g, t),
{
    lemma_rescaling_plan(ctx);
    lemma_prologue_geo_facts(ctx);
    reveal(mma_s2_entry_ok);
    let x = rescaling_lane(st, g, t);
    let p = ctx.plan.pcs.stage2_pc as int;
    assert(lane_weights_match(ctx, g.th[t], t));
    let pcs = ctx.plan.pcs;
    assert forall|k: int| #![trigger st.threads[4*(t/4)+k]] 0 <= k < 4 implies {
        let u = 4 * (t / 4) + k;
        (pcs.stage2_pc <= st.threads[u].pc <= pcs.arrive_ce_pc && g.th[u].iter == g.th[t].iter)
            ==> {
            &&& g.th[u].o_tile[0].m_new_ideal == g.th[t].o_tile[0].m_new_ideal
            &&& g.th[u].o_tile[2].m_new_ideal == g.th[t].o_tile[2].m_new_ideal
            &&& g.th[u].o_tile[0].p_bf16 == g.th[t].o_tile[0].p_bf16
            &&& g.th[u].o_tile[2].p_bf16 == g.th[t].o_tile[2].p_bf16
        }
    } by {
        let u = 4 * (t / 4) + k;
        assert(0 <= u < ctx.n_threads() && u / 4 == t / 4);
        touch(st.threads[u]);
    }
    assert forall|si: int| 0 <= si < 16 implies (#[trigger] g.th[t].p_bf16[si])
        == g.th[t].o_tile[if si % 4 < 2 {
        0int
    } else {
        2int
    }].p_bf16[tc_s_col(ctx, t, si)] by {
        touch(g.th[t].p_bf16[si]);
    }
    assert forall|oi: int| 0 <= oi < ctx.geo().o_reg_count() implies {
        let tile = #[trigger] g.th[t].o_tile[oi];
        let acc = g.th[t].o_acc[oi];
        let rv = output_row(ctx, x, t, oi);
        let f = Storage::F32;
        let r = if oi % 4 < 2 {
            0int
        } else {
            2int
        };
        &&& tile.m_new == g.th[t].o_tile[r].m_new
        &&& tile.m_new_ideal == g.th[t].o_tile[r].m_new_ideal
        &&& tile.mass_next == g.th[t].o_tile[r].mass_next
        &&& tile.p_bf16 == g.th[t].o_tile[r].p_bf16
        &&& mma_s2_oi_done(p, p, oi) == 0
        &&& tile.num_words[0] as int == tile.num_rescaled
        &&& spec_current_f(st.threads[t], ctx.plan.regs.o_regs@[oi]) == Ok(tile.num_words[0] as int)
        &&& ideal_reg(
            st.threads[t],
            IdealValues { regs: st.ideal_regs[t], words: st.global_ideal },
            ctx.plan.regs.o_regs@[oi],
        ) == Some(rv.samples().fold(0, tile.lo, tile.m_new_ideal).numerator)
        &&& ((acc.mass_ge_one && f.decode(acc.m_word) == f.decode(tile.m_new)) || exists|j: int|
            tile.lo <= j < tile.hi && #[trigger] rv.base.active[j] && f.decode(rv.base.scores[j])
                == f.decode(tile.m_new))
    } by {
        touch((x.gt.o_tile[oi], g.th[t].o_tile[oi]));
        let tile = g.th[t].o_tile[oi];
        let row = tc_o_row(ctx, t, oi);
        let r = row - ctx.q_cta_row0();
        let rv = output_row(ctx, x, t, oi);
        let f = Storage::F32;
        assert(tc_bf16_tile_valid(rv, g.th[t].o_acc[oi], tile));
        reveal(tc_bf16_tile_valid);
        if exists|j: int|
            tile.lo <= j < tile.hi && j <= row && f.decode(#[trigger] g.row_scores[r][j])
                == f.decode(tile.m_new) {
            let j = choose|j: int|
                tile.lo <= j < tile.hi && j <= row && f.decode(#[trigger] g.row_scores[r][j])
                    == f.decode(tile.m_new);
            assert(0 <= j < ctx.kv_limit());
            assert(rv.base.active[j]);
            assert(exists|k: int|
                tile.lo <= k < tile.hi && #[trigger] rv.base.active[k] && f.decode(
                    rv.base.scores[k],
                ) == f.decode(tile.m_new));
        }
    }
}

#[verifier::rlimit(20)]
proof fn lemma_hopper_entry(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, t: int)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
        0 <= t < ctx.n_threads(),
        st.threads[t].pc == ctx.plan.pcs.stage2_pc,
        rescaling_outputs(ctx, rescaling_lane(st, g, t), t),
        group_weights_match(ctx, st, g, t),
    ensures
        tc_hopper_s2_entry_ok(ctx, st, g, t),
{
    hide(tc_o_row);
    hide(tc_o_col);
    hide(tc_s_col);
    lemma_rescaling_plan(ctx);
    lemma_prologue_geo_facts(ctx);
    reveal(tc_hopper_s2_entry_ok);
    let leader = 128 * ctx.t_wg(t);
    let p = ctx.plan.pcs;
    let th = st.threads[t];
    let gt = g.th[t];
    let regs = &ctx.plan.regs;
    let o_len = ctx.geo().o_reg_count() as int;
    let q_cta = ctx.q_cta_row0();

    let iv = IdealValues { regs: st.ideal_regs[t], words: st.global_ideal };
    assert forall|oi: int|
        #![trigger gt.o_tile[oi]]
        #![trigger regs.o_regs@[oi]]
        #![trigger tc_o_row(ctx,t,oi)]
        #![trigger gt.o_acc[oi]]
        0 <= oi < o_len implies {
        let row = tc_o_row(ctx, t, oi);
        let col = tc_o_col(ctx, t, oi);
        let rv = ctx.row_vecs(row, col, g.row_scores[row - q_cta]);
        let tile = gt.o_tile[oi];
        let acc = gt.o_acc[oi];
        &&& spec_current_f(th, regs.o_regs@[oi]) == Ok(tile.num_rescaled)
        &&& ideal_reg(th, iv, regs.o_regs@[oi]) == Some(
            rv.samples().fold(0, tile.lo, tile.m_new_ideal).numerator,
        )
        &&& ((acc.mass_ge_one && Storage::F32.decode(acc.m_word) == Storage::F32.decode(tile.m_new))
            || exists|j: int|
            tile.lo <= j < tile.hi && j <= row && Storage::F32.decode(
                #[trigger] g.row_scores[row - q_cta][j],
            ) == Storage::F32.decode(tile.m_new))
        &&& (forall|u: int, si: int|
            0 <= u < 128 && 0 <= si < 32 && st.threads[leader + u].pc
                >= ctx.plan.pcs.stage2_pc as nat && st.threads[leader + u].pc
                < ctx.plan.pcs.advance_pc as nat && g.th[leader + u].iter == gt.iter && tc_o_row(
                ctx,
                leader + u,
                si,
            ) == row ==> {
                let mi_u = if (si % 4) < 2 {
                    g.th[leader + u].o_tile[0].m_new_ideal
                } else {
                    g.th[leader + u].o_tile[2].m_new_ideal
                };
                (#[trigger] g.th[leader + u].p_bf16[si]) == tile.p_bf16[tc_s_col(
                    ctx,
                    leader + u,
                    si,
                )] && mi_u == tile.m_new_ideal
            })
    } by {
        let x = rescaling_lane(st, g, t);
        touch((x.gt.o_tile[oi], g.th[t].o_tile[oi]));
        let tile = g.th[t].o_tile[oi];
        let rv = output_row(ctx, x, t, oi);
        assert(spec_current_f(th, regs.o_regs@[oi]) == Ok(tile.num_rescaled));
        assert(ideal_reg(th, iv, regs.o_regs@[oi]) == Some(
            rv.samples().fold(0, tile.lo, tile.m_new_ideal).numerator,
        ));
        assert(x.gt.o_tile[oi].p_bf16 == x.gt.o_tile[2 * tc_s_row_bit(oi)].p_bf16);
        assert forall|u: int, i: int|
            0 <= u < 128 && 0 <= i < 32 && p.stage2_pc <= st.threads[leader + u].pc < p.advance_pc
                && g.th[leader + u].iter == g.th[t].iter && tc_o_row(ctx, leader + u, i)
                == tc_o_row(ctx, t, oi) implies (#[trigger] g.th[leader + u].p_bf16[i])
            == g.th[t].o_tile[oi].p_bf16[tc_s_col(ctx, leader + u, i)] && g.th[leader + u].o_tile[2
            * tc_s_row_bit(i)].m_new_ideal == g.th[t].o_tile[oi].m_new_ideal by {
            touch((st.threads[leader + u], g.th[leader + u].p_bf16[i]));
            lemma_same_row_group(ctx, leader + u, t, i, oi);
            assert(0 <= leader + u < ctx.n_threads());
            assert(lane_weights_match(ctx, g.th[leader + u], leader + u));
            assert(g.th[leader + u].p_bf16[i] == g.th[leader + u].o_tile[2 * tc_s_row_bit(
                i,
            )].p_bf16[tc_s_col(ctx, leader + u, i)]);
            if tc_s_row_bit(i) == 0 {
            } else {
            }
        }
    }
    assert(tc_hopper_s2_entry_ok(ctx, st, g, t));
}

pub proof fn lemma_rescaling_stage2_entry(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, t: int)
    requires
        ctx.wf(),
        0 <= t < ctx.n_threads(),
        st.threads[t].pc == ctx.plan.pcs.stage2_pc,
        rescaling_outputs(ctx, rescaling_lane(st, g, t), t),
        rescaling_packed_prefix(
            ctx,
            rescaling_lane(st, g, t),
            t,
            ctx.geo().s_reg_count() as int / 2,
        ),
        group_weights_match(ctx, st, g, t),
        ctx.geo().backend == TcBackend::MmaSync ==> (g.slots[tc_c_slot(
            ctx.geo().stages as nat,
            g.th[t].iter,
        ) as int] matches TcSlotPhase::Readable { iter, arrived, .. } && iter == g.th[t].iter
            && !arrived[t]),
    ensures
        tc_th_loop_s2_ok(ctx, st, g, t),
        ctx.geo().backend == TcBackend::MmaSync ==> mma_s2_entry_ok(ctx, st, g, t),
        ctx.geo().backend == TcBackend::Wgmma ==> tc_hopper_s2_entry_ok(ctx, st, g, t),
{
    lemma_rescaling_plan(ctx);
    if ctx.geo().backend == TcBackend::MmaSync {
        lemma_mma_entry(ctx, st, g, t);
    } else {
        lemma_hopper_entry(ctx, st, g, t);
    }
}

} // verus!
