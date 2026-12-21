//! Blackwell Stage-2 LdV preparation and local-invariant reassembly.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_mma_inv::*;
use super::cta_mma_ld_aux::*;
use super::cta_mma_pc::*;
use super::cta_mma_plan::*;
use super::cta_mma_s2_ld_aux::*;
use super::cta_mma_warp::*;
use super::cta_mma_wframe::*;
use super::cta_pat_sound::*;
use super::plan_types::*;
use super::types::*;
use super::v_transpose::*;
use super::v_transpose_addr::*;
use crate::model_proofs::fragments::core::*;
use verikernel_model::fragments::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::analysis::*;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

/// Isolated `tc_mma_local_inv` reassembly after Stage-2 `LdMatrixX4B16 { trans: true }` (ZERO `tc_inv_smem`).
#[verifier::rlimit(60)]
pub proof fn lemma_s2_ld_post_local(
    ctx: TcCtaCtx,
    f: MmaWarpFrame,
    info: (int, int, int),  // (dh, k_blk, dp)
    tr: BlackwellLoadStep,
)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::MmaSync,
        tc_inv_shapes(ctx, f.pre, f.g),
        tc_mma_local_inv(ctx, f.pre, f.g),
        mma_global_inv(ctx, f.post, f.g),
        0 <= f.gw < 4 && (info.0 == 0 || (ctx.geo().d_halves == 2 && info.0 == 1)) && (info.1 == 0
            || info.1 == 1) && 0 <= info.2 < 4,
        f.pc as int == mma_s2_swz_pc(ctx.plan.pcs.stage2_pc as int, info.0, info.1, info.2) + 6,
        f.g2 == f.g && tr.pre == f.pre && tr.post == f.post && tr.panel2,
        tr.dst_r4 == [
            ctx.plan.lp.lsc@[8],
            ctx.plan.lp.lsc@[9],
            ctx.plan.lp.lsc@[10],
            ctx.plan.lp.lsc@[11],
        ],
        ({
            let (dh, k_blk, dp) = info;
            let leader = 32 * f.gw;
            let iter = f.g.th[leader].iter;
            let cs = tc_c_slot(ctx.geo().stages as nat, iter);
            let spec = mma_s2_v_spec(ctx, cs, dh, k_blk, dp);
            let lsc = ctx.plan.lp.lsc@;
            &&& f.g.slots[cs as int] is Readable
            &&& tc_kv_tile_ok(ctx, f.pre, cs, dh, true, iter, f.g.slots[cs as int]->Readable_ep)
            &&& f.post.global_ideal == f.pre.global_ideal
            &&& (forall|k: int, col: int|
                0 <= k < 16 && 0 <= col < 8 ==> #[trigger] blackwell_bfrag_cell_ok(
                    spec,
                    tr,
                    f.gw,
                    k,
                    col,
                ))
            &&& (forall|u: int|
                0 <= u < 128 && !(leader <= u < leader + 32) ==> {
                    let pcu = (#[trigger] f.post.threads[u]).pc;
                    (ctx.plan.pcs.stage1_pc as nat <= pcu && pcu <= ctx.plan.pcs.after_s1_pc as nat
                        ==> mma_th_s1_inv(ctx, f.post, f.g, u)) && (ctx.plan.pcs.stage2_pc as nat
                        <= pcu && pcu <= ctx.plan.pcs.arrive_ce_pc as nat ==> mma_th_s2_inv(
                        ctx,
                        f.post,
                        f.g,
                        u,
                    ))
                })
            &&& (forall|lane: int|
                #![trigger f.post.threads[32 * f.gw + lane]]
                0 <= lane < 32 ==> {
                    let u = leader + lane;
                    let th0 = f.pre.threads[u];
                    let th1 = f.post.threads[u];
                    &&& th0.pc == f.pc && th1.pc == f.pc + 1 && spec_same_register_shape(th0, th1)
                    &&& th1.f == th0.f && f.post.ideal_regs[u] == f.pre.ideal_regs[u]
                    &&& f.g.th[u].iter == iter
                    &&& (forall|id: int|
                        0 <= id < th0.r.len() && id != lsc[8].id && id != lsc[9].id && id
                            != lsc[10].id && id != lsc[11].id ==> th1.r[id] == th0.r[id])
                })
        }),
    ensures
        tc_mma_local_inv(ctx, f.post, f.g),
{
    hide(Storage::decode);
    hide(Storage::finite);
    hide(Cut::point);
    hide(tc_kv_tile_ok);
    hide(blackwell_bfrag_cell_ok);
    hide(TcCtaCtx::q_cta_row0);
    hide(TcCtaCtx::row_vecs);
    hide(mma_s2_oi_done);
    hide(tc_o_row);
    hide(tc_o_col);
    hide(tc_s_col);
    let (dh, k_blk, dp) = info;
    let leader = 32 * f.gw;
    let s2_pc = ctx.plan.pcs.stage2_pc as int;
    let dh_n = ctx.geo().d_halves as int;
    let iter = f.g.th[leader].iter;
    let cs = tc_c_slot(ctx.geo().stages as nat, iter);
    lemma_mma_ctx_facts(ctx);
    lemma_mma_lsc_distinct(ctx);
    reveal(tc_inv_shapes);
    reveal(tc_mma_local_inv);
    reveal(mma_th_s2_inv);
    let lsc = ctx.plan.lp.lsc@;
    let pcs = ctx.plan.pcs;
    assert forall|u: int| 0 <= u < 128 implies {
        let pcu = (#[trigger] f.post.threads[u]).pc;
        &&& (pcs.stage1_pc as nat <= pcu && pcu <= pcs.after_s1_pc as nat ==> mma_th_s1_inv(
            ctx,
            f.post,
            f.g,
            u,
        ))
        &&& (pcs.stage2_pc as nat <= pcu && pcu <= pcs.arrive_ce_pc as nat ==> mma_th_s2_inv(
            ctx,
            f.post,
            f.g,
            u,
        ))
    } by {
        if leader <= u < leader + 32 {
            let lane = u - leader;
            assert(f.post.threads[32 * f.gw + lane].pc == f.pc + 1);
            assert(f.pre.threads[u].pc == f.pc);
            assert(mma_th_s2_inv(ctx, f.pre, f.g, u));
            assert(lsc[12].id != lsc[8].id && lsc[12].id != lsc[9].id && lsc[12].id != lsc[10].id
                && lsc[12].id != lsc[11].id);
            assert(lsc[13].id != lsc[8].id && lsc[13].id != lsc[9].id && lsc[13].id != lsc[10].id
                && lsc[13].id != lsc[11].id);
            assert(f.post.threads[u].r[lsc[12].id as int] == f.pre.threads[u].r[lsc[12].id as int]);
            assert(f.post.threads[u].r[lsc[13].id as int] == f.pre.threads[u].r[lsc[13].id as int]);
            assert(mma_classify_s2(s2_pc, dh_n, f.pc as int) == (MmaS2Kind::LdV { dh, k_blk, dp }));
            assert(mma_s2_entry_ok(ctx, f.post, f.g, u)) by {
                reveal(mma_s2_entry_ok);
                assert forall|oi: int|
                    0 <= oi < ctx.geo().o_reg_count() as int implies mma_s2_oi_done(
                    s2_pc,
                    f.pc as int + 1,
                    oi,
                ) == mma_s2_oi_done(s2_pc, f.pc as int, oi) by {
                    lemma_mma_s2_done_step(s2_pc, dh_n, f.pc as int, oi);
                    assert(f.g.th[u].o_tile[oi].m_new == f.g.th[u].o_tile[if (oi % 4) < 2 {
                        0
                    } else {
                        2
                    }].m_new);
                }
                assert forall|k: int| 0 <= k < 4 implies {
                    (pcs.stage2_pc as nat <= (#[trigger] f.post.threads[4 * (u / 4) + k]).pc
                        && f.post.threads[4 * (u / 4) + k].pc <= pcs.arrive_ce_pc as nat && f.g.th[4
                        * (u / 4) + k].iter == f.g.th[u].iter) ==> f.g.th[4 * (u / 4)
                        + k].o_tile[0].p_bf16 == f.g.th[u].o_tile[0].p_bf16 && f.g.th[4 * (u / 4)
                        + k].o_tile[2].p_bf16 == f.g.th[u].o_tile[2].p_bf16 && f.g.th[4 * (u / 4)
                        + k].o_tile[0].m_new_ideal == f.g.th[u].o_tile[0].m_new_ideal && f.g.th[4
                        * (u / 4) + k].o_tile[2].m_new_ideal == f.g.th[u].o_tile[2].m_new_ideal
                } by {
                    let peer = 4 * (u / 4) + k;
                    assert(f.post.threads[32 * f.gw + (peer - leader)].pc == f.pc + 1);
                    assert(f.pre.threads[peer].pc == f.pc);
                }
            }
            lemma_s2_ld_vfrag(
                ctx,
                tr,
                (f.gw, lane),
                (iter, f.g.slots[cs as int]->Readable_ep),
                info,
            );
            assert(mma_th_s2_inv(ctx, f.post, f.g, u));
        }
    }
}

/// Build verified `MmaLdArgs` and prove `mma_ld_pre_ok` for Stage-2 `LdV`.
pub proof fn lemma_s2_ld_prepare(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost, gw: int) -> (args:
    MmaLdArgs)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::MmaSync,
        tc_cta_inv(ctx, pre, g),
        tc_mma_local_inv(ctx, pre, g),
        0 <= gw < 4,
        mma_in_s2(ctx.plan.pcs, pre.threads[32 * gw].pc),
        forall|lane: int|
            0 <= lane < 32 ==> (#[trigger] pre.threads[32 * gw + lane]).pc == pre.threads[32
                * gw].pc,
        mma_classify_s2(
            ctx.plan.pcs.stage2_pc as int,
            ctx.geo().d_halves as int,
            pre.threads[32 * gw].pc as int,
        ) is LdV,
    ensures
        ({
            let leader = 32 * gw;
            let pc = pre.threads[leader].pc;
            let lsc = ctx.plan.lp.lsc@;
            let cs = tc_c_slot(ctx.geo().stages as nat, g.th[leader].iter);
            match mma_classify_s2(
                ctx.plan.pcs.stage2_pc as int,
                ctx.geo().d_halves as int,
                pc as int,
            ) {
                MmaS2Kind::LdV { dh, k_blk, dp } => {
                    let v_h = ctx.v_slot_addr(cs, dh);
                    let spec = mma_s2_v_spec(ctx, cs, dh, k_blk, dp);
                    &&& mma_ld_pre_ok(mma_warp_env(ctx), args, pre, gw, pc)
                    &&& args.trans == true && args.addr_r == lsc[8] && args.rid
                        == ctx.geo().arena_region
                    &&& args.dst_r4 == [lsc[8], lsc[9], lsc[10], lsc[11]]
                    &&& args.row_addrs == Seq::new(
                        32,
                        |p: int|
                            tc_swz_half_addr(v_h, 16 * k_blk + (p % 16), 16 * dp + 8 * (p / 16)),
                    )
                    &&& spec.blackwell_valid(true)
                    &&& (forall|p: int|
                        0 <= p < 32 ==> spec_current_r(#[trigger] pre.threads[32 * gw + p], lsc[8])
                            == Ok(spec.blackwell_ld_row(p, true)))
                    &&& (forall|r: int| #[trigger]
                        int_seq_set(args.row_addrs).contains(r) ==> ctx.k_slot_addr(cs, 0) <= r && r
                            + 16 <= ctx.k_slot_addr(cs, 0) + 2 * (ctx.geo().kv_tile_bytes as int))
                },
                _ => false,
            }
        }),
{
    hide(mma_ld_row_ok);
    hide(spec_state_well_formed);
    hide(Storage::decode);
    hide(Storage::finite);
    hide(Cut::point);
    hide(TcCtaCtx::v_half);
    hide(TcCtaCtx::q_cta_row0);
    hide(tc_swz_half_addr);
    lemma_cta_ctx_coords(ctx);
    lemma_mma_arena_range(ctx);
    lemma_mma_ctx_facts(ctx);
    lemma_mma_lsc_distinct(ctx);
    let leader = 32 * gw;
    lemma_mma_warp_converged_iter(ctx, pre, g, gw);
    lemma_mma_leader_tma_acq(ctx, pre, g, gw);
    let pc = pre.threads[leader].pc;
    let s2_pc = ctx.plan.pcs.stage2_pc as int;
    let dh_n = ctx.geo().d_halves as int;
    lemma_mma_s2_inst(ctx, pc as int);
    let (dh, k_blk, dp) = match mma_classify_s2(s2_pc, dh_n, pc as int) {
        MmaS2Kind::LdV { dh, k_blk, dp } => (dh, k_blk, dp),
        _ => {
            assert(false);
            (0int, 0int, 0int)
        },
    };
    let cs = tc_c_slot(ctx.geo().stages as nat, g.th[leader].iter);
    lemma_mma_slot_disjoint(ctx, cs, cs);
    let lsc = ctx.plan.lp.lsc@;
    let vb4 = [lsc[8], lsc[9], lsc[10], lsc[11]];
    assert(vb4@.no_duplicates());
    let v_h = ctx.v_slot_addr(cs, dh);
    let spec = mma_s2_v_spec(ctx, cs, dh, k_blk, dp);
    let row_addrs = Seq::new(
        32,
        |p: int| tc_swz_half_addr(v_h, 16 * k_blk + (p % 16), 16 * dp + 8 * (p / 16)),
    );
    assert(spec.blackwell_valid(true)) by {
        reveal(TransposeTileSpec::blackwell_valid);
    }
    assert(cta_state_shapes(pre, 128) && pre.pending_wgmmas.len() == 0) by {
        reveal(tc_inv_shapes);
        reveal(tc_inv_pending);
    }
    let range = placement::general_binding(&ctx.l, ctx.place(), ctx.geo().arena_region)->Some_0;
    assert(range.base + range.bytes <= 4294967296);
    assert forall|p: int| #![trigger row_addrs[p]] 0 <= p < 32 implies {
        let a = row_addrs[p];
        let u = leader + p;
        &&& pre.threads[u].pc == pc && spec_state_well_formed(pre.threads[u])
        &&& pre.warp_branch_history[u] == pre.warp_branch_history[leader]
        &&& vb4[0].id < pre.threads[u].r.len() && vb4[1].id < pre.threads[u].r.len()
        &&& vb4[2].id < pre.threads[u].r.len() && vb4[3].id < pre.threads[u].r.len()
        &&& spec_current_r(pre.threads[u], lsc[8]) == Ok(a)
        &&& a == spec.blackwell_ld_row(p, true)
        &&& a % 16 == 0 && range.base <= a && a + 16 <= range.base + range.bytes
        &&& ctx.k_slot_addr(cs, 0) <= a && a + 16 <= ctx.k_slot_addr(cs, 0) + 2 * (
        ctx.geo().kv_tile_bytes as int)
        &&& mma_ld_row_ok(pre, gw, a)
    } by {
        reveal(tc_inv_shapes);
        assert(pre.threads[leader].pc == pc && pre.threads[leader + p].pc == pc);
        assert(pre.threads[leader + p].r.len() == ctx.p.reg_r_count as nat);
        assert(lsc[8].id < ctx.p.reg_r_count && lsc[9].id < ctx.p.reg_r_count && lsc[10].id
            < ctx.p.reg_r_count && lsc[11].id < ctx.p.reg_r_count);
        lemma_s2_ld_row_ok(ctx, pre, g, gw, p);
    }
    assert forall|r: int| #[trigger] int_seq_set(row_addrs).contains(r) implies ctx.k_slot_addr(
        cs,
        0,
    ) <= r && r + 16 <= ctx.k_slot_addr(cs, 0) + 2 * (ctx.geo().kv_tile_bytes as int) by {
        lemma_int_seq_set_contains(row_addrs, r);
        let p = choose|p: int| 0 <= p < 32 && #[trigger] row_addrs[p] == r;
        assert(row_addrs[p] == r);
    }
    let args = MmaLdArgs {
        dst_r4: vb4,
        addr_r: lsc[8],
        trans: true,
        rid: ctx.geo().arena_region,
        row_addrs,
    };
    assert(ctx.lines()[pc as int] == (FlatPtxLine::Inst {
        inst: KernelInst::LdMatrixX4B16 { dst_r4: vb4, addr_r: lsc[8], trans: true },
    }));
    assert forall|lane: int| 0 <= lane < 32 implies {
        let th = #[trigger] pre.threads[32 * gw + lane];
        &&& th.pc == pc && spec_state_well_formed(th)
        &&& pre.warp_branch_history[32 * gw + lane] == pre.warp_branch_history[32 * gw]
        &&& spec_current_r(th, args.addr_r) == Ok(args.row_addrs[lane])
        &&& args.dst_r4[0].id < th.r.len() && args.dst_r4[1].id < th.r.len()
        &&& args.dst_r4[2].id < th.r.len() && args.dst_r4[3].id < th.r.len()
    } by {
        assert(mma_ld_row_ok(pre, gw, row_addrs[lane]));
    }
    assert forall|p: int| 0 <= p < 32 implies mma_ld_row_ok(
        pre,
        gw,
        #[trigger] args.row_addrs[p],
    ) by {
        assert(mma_ld_row_ok(pre, gw, row_addrs[p]));
    }
    assert(mma_ld_pre_ok(mma_warp_env(ctx), args, pre, gw, pc));
    args
}

} // verus!
