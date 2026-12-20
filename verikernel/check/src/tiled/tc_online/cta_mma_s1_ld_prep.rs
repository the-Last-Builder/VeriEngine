//! Blackwell Stage-1 LdQ/LdK row-address and precondition preparation.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_mma_inv::*;
pub use super::cta_mma_ld_aux::*;
use super::cta_mma_pc::*;
use super::cta_mma_plan::*;
use super::cta_mma_plan_s1::*;
use super::cta_mma_warp::*;
use super::cta_mma_wframe::*;
use super::error_s1::*;
use super::plan_types::*;
use crate::tiled::pipeline_ring::*;
use verikernel_model::fragments::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::warp::*;
use verimath_model::analysis::*;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

/// Isolated per-lane preparation for Stage-1 `LdQ` or `LdK` row address and SMEM readability.
#[verifier::rlimit(80)]
pub proof fn lemma_s1_ld_row_ok(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost, gw: int, p: int)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::MmaSync,
        tc_inv_shapes(ctx, pre, g),
        tc_inv_smem(ctx, pre, g),
        tc_inv_pending(ctx, pre, g),
        tc_mma_local_inv(ctx, pre, g),
        0 <= gw < 4 && 0 <= p < 32 && g.q_phase is Ready,
        mma_in_s1(ctx.plan.pcs, pre.threads[32 * gw].pc),
        pre.threads[32 * gw + p].pc == pre.threads[32 * gw].pc,
        g.th[32 * gw + p].iter == g.th[32 * gw].iter,
        ({
            let cs = tc_c_slot(ctx.geo().stages as nat, g.th[32 * gw].iter);
            let k = mma_classify_s1(
                ctx.plan.pcs.stage1_pc as int,
                ctx.geo().d_halves as int,
                pre.threads[32 * gw].pc as int,
            );
            &&& (k is LdQ || k is LdK)
            &&& g.slots[cs as int] is Readable
            &&& g.slots[cs as int]->Readable_iter == g.th[32 * gw].iter
            &&& tma_has_acquired(pre.tma_acquired[32 * gw], ctx.q_bar_addr(), 0nat)
            &&& tma_has_acquired(
                pre.tma_acquired[32 * gw],
                ctx.full_bar_addr(cs),
                g.slots[cs as int]->Readable_ep,
            )
        }),
    ensures
        ({
            let leader = 32 * gw;
            let u = leader + p;
            let pc = pre.threads[leader].pc;
            let lsc = ctx.plan.lp.lsc@;
            let cs = tc_c_slot(ctx.geo().stages as nat, g.th[leader].iter);
            let range = placement::general_binding(
                &ctx.l,
                ctx.place(),
                ctx.geo().arena_region,
            )->Some_0;
            let (is_q, a) = match mma_classify_s1(
                ctx.plan.pcs.stage1_pc as int,
                ctx.geo().d_halves as int,
                pc as int,
            ) {
                MmaS1Kind::LdQ { dh, ks } => (
                    true,
                    tc_swz_half_addr(
                        ctx.q_tile_addr(0, dh),
                        16 * gw + (p % 16),
                        16 * ks + 8 * (p / 16),
                    ),
                ),
                MmaS1Kind::LdK { dh, ks, half_k } => (
                    false,
                    tc_swz_half_addr(
                        ctx.k_slot_addr(cs, dh),
                        16 * half_k + (p % 16),
                        16 * ks + 8 * (p / 16),
                    ),
                ),
                _ => (true, 0int),
            };
            &&& spec_state_well_formed(pre.threads[u])
            &&& spec_current_r(pre.threads[u], lsc[12]) == Ok(a)
            &&& a % 16 == 0 && range.base <= a && a + 16 <= range.base + range.bytes
            &&& (is_q ==> ctx.arena_base() <= a && a + 16 <= ctx.arena_base() + (
            ctx.geo().q_bytes as int))
            &&& (!is_q ==> ctx.k_slot_addr(cs, 0) <= a && a + 16 <= ctx.k_slot_addr(cs, 0) + 2 * (
            ctx.geo().kv_tile_bytes as int))
            &&& mma_ld_row_ok(pre, gw, a)
        }),
{
    hide(Storage::decode);
    hide(Storage::finite);
    hide(Cut::point);
    hide(TcCtaCtx::q_half);
    hide(TcCtaCtx::k_half);
    hide(TcCtaCtx::q_cta_row0);
    hide(tc_swz_half_addr);
    lemma_mma_ctx_facts(ctx);
    let leader = 32 * gw;
    let u = leader + p;
    let pc = pre.threads[leader].pc as int;
    let s1_pc = ctx.plan.pcs.stage1_pc as int;
    let dh_n = ctx.geo().d_halves as int;
    let iter = g.th[leader].iter;
    let cs = tc_c_slot(ctx.geo().stages as nat, iter);
    assert(spec_state_well_formed(pre.threads[u]) && pre.threads.len() == 128 && pre.vclock.len()
        == 128 && pre.tma_acquired.len() == 128 && g.slots.len() == ctx.geo().stages as nat) by {
        reveal(tc_inv_shapes);
        assert(pre.threads[u].pc == pc as nat);
    }
    lemma_mma_slot_disjoint(ctx, cs, cs);
    let ep = g.slots[cs as int]->Readable_ep;
    match mma_classify_s1(s1_pc, dh_n, pc) {
        MmaS1Kind::LdQ { dh, ks } => {
            let q_h = ctx.q_tile_addr(0, dh);
            let a = tc_swz_half_addr(q_h, 16 * gw + (p % 16), 16 * ks + 8 * (p / 16));
            assert(spec_current_r(pre.threads[u], ctx.plan.lp.lsc@[12]) == Ok(a)) by {
                reveal(tc_mma_local_inv);
                reveal(mma_th_s1_inv);
                reveal(tc_swz_half_addr);
                assert(pre.threads[u].pc == pc as nat);
            }
            lemma_mma_tile_row_swz(q_h, 64, 16 * gw + (p % 16), 16 * ks + 8 * (p / 16));
            assert(placement::general_binding(
                &ctx.l,
                ctx.place(),
                ctx.geo().arena_region,
            )->Some_0.base <= a && a + 16 <= placement::general_binding(
                &ctx.l,
                ctx.place(),
                ctx.geo().arena_region,
            )->Some_0.base + placement::general_binding(
                &ctx.l,
                ctx.place(),
                ctx.geo().arena_region,
            )->Some_0.bytes) by {
                lemma_mma_arena_range(ctx);
            }
            lemma_mma_row_free_of_pending(ctx, pre, g, cs, true, a);
            lemma_mma_q_row_readable(ctx, pre, g, gw, a);
            assert(tc_q_tile_ok(ctx, pre, 0, dh)) by {
                reveal(tc_inv_smem);
            }
            assert forall|c: int| 0 <= c < 8 implies #[trigger] mma_row_bf16_ok(pre, a, c) by {
                let hc = tc_swz_half_addr(q_h, 16 * gw + (p % 16), 16 * ks + 8 * (p / 16) + c);
                assert(hc == a + 2 * c);
            }
        },
        MmaS1Kind::LdK { dh, ks, half_k } => {
            let k_h = ctx.k_slot_addr(cs, dh);
            let a = tc_swz_half_addr(k_h, 16 * half_k + (p % 16), 16 * ks + 8 * (p / 16));
            assert(spec_current_r(pre.threads[u], ctx.plan.lp.lsc@[12]) == Ok(a)) by {
                reveal(tc_mma_local_inv);
                reveal(mma_th_s1_inv);
                reveal(tc_swz_half_addr);
                assert(pre.threads[u].pc == pc as nat);
            }
            lemma_mma_tile_row_swz(k_h, 32, 16 * half_k + (p % 16), 16 * ks + 8 * (p / 16));
            assert(placement::general_binding(
                &ctx.l,
                ctx.place(),
                ctx.geo().arena_region,
            )->Some_0.base <= a && a + 16 <= placement::general_binding(
                &ctx.l,
                ctx.place(),
                ctx.geo().arena_region,
            )->Some_0.base + placement::general_binding(
                &ctx.l,
                ctx.place(),
                ctx.geo().arena_region,
            )->Some_0.bytes) by {
                lemma_mma_arena_range(ctx);
            }
            lemma_mma_row_free_of_pending(ctx, pre, g, cs, false, a);
            lemma_mma_kv_row_readable(ctx, pre, g, gw, cs, a);
            assert(tc_kv_tile_ok(ctx, pre, cs, dh, false, iter, ep)) by {
                reveal(tc_inv_smem);
                assert(g.slots[cs as int] is Readable);
            }
            assert forall|c: int| 0 <= c < 8 implies #[trigger] mma_row_bf16_ok(pre, a, c) by {
                let hc = tc_swz_half_addr(k_h, 16 * half_k + (p % 16), 16 * ks + 8 * (p / 16) + c);
                assert(hc == a + 2 * c);
            }
        },
        _ => {},
    }
}

/// Build verified `MmaLdArgs` and prove `mma_ld_pre_ok` for Stage-1 `LdQ` or `LdK`.
pub proof fn lemma_s1_ld_prepare(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost, gw: int) -> (args:
    MmaLdArgs)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::MmaSync,
        tc_cta_inv(ctx, pre, g),
        tc_mma_local_inv(ctx, pre, g),
        0 <= gw < 4,
        mma_in_s1(ctx.plan.pcs, pre.threads[32 * gw].pc),
        forall|lane: int|
            0 <= lane < 32 ==> (#[trigger] pre.threads[32 * gw + lane]).pc == pre.threads[32
                * gw].pc,
        ({
            let k = mma_classify_s1(
                ctx.plan.pcs.stage1_pc as int,
                ctx.geo().d_halves as int,
                pre.threads[32 * gw].pc as int,
            );
            k is LdQ || k is LdK
        }),
    ensures
        ({
            let leader = 32 * gw;
            let pc = pre.threads[leader].pc;
            let lsc = ctx.plan.lp.lsc@;
            let cs = tc_c_slot(ctx.geo().stages as nat, g.th[leader].iter);
            &&& mma_ld_pre_ok(mma_warp_env(ctx), args, pre, gw, pc)
            &&& args.trans == false && args.addr_r == lsc[12] && args.rid == ctx.geo().arena_region
            &&& match mma_classify_s1(
                ctx.plan.pcs.stage1_pc as int,
                ctx.geo().d_halves as int,
                pc as int,
            ) {
                MmaS1Kind::LdQ { dh, ks } => {
                    let q_h = ctx.q_tile_addr(0, dh);
                    args.dst_r4 == [lsc[0], lsc[1], lsc[2], lsc[3]] && args.row_addrs == Seq::new(
                        32,
                        |p: int| tc_swz_half_addr(q_h, 16 * gw + (p % 16), 16 * ks + 8 * (p / 16)),
                    ) && (forall|r: int| #[trigger]
                        int_seq_set(args.row_addrs).contains(r) ==> ctx.arena_base() <= r && r + 16
                            <= ctx.arena_base() + (ctx.geo().q_bytes as int))
                },
                MmaS1Kind::LdK { dh, ks, half_k } => {
                    let k_h = ctx.k_slot_addr(cs, dh);
                    args.dst_r4 == [lsc[4], lsc[5], lsc[6], lsc[7]] && args.row_addrs == Seq::new(
                        32,
                        |p: int|
                            tc_swz_half_addr(k_h, 16 * half_k + (p % 16), 16 * ks + 8 * (p / 16)),
                    ) && (forall|r: int| #[trigger]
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
    hide(TcCtaCtx::q_half);
    hide(TcCtaCtx::k_half);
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
    let s1_pc = ctx.plan.pcs.stage1_pc as int;
    let dh_n = ctx.geo().d_halves as int;
    lemma_mma_s1_inst(ctx, pc as int);
    let cs = tc_c_slot(ctx.geo().stages as nat, g.th[leader].iter);
    let lsc = ctx.plan.lp.lsc@;
    assert(cta_state_shapes(pre, 128) && pre.pending_wgmmas.len() == 0) by {
        reveal(tc_inv_shapes);
        reveal(tc_inv_pending);
    }
    let (dst_r4, row_addrs, is_q) = match mma_classify_s1(s1_pc, dh_n, pc as int) {
        MmaS1Kind::LdQ { dh, ks } => {
            let q_h = ctx.q_tile_addr(0, dh);
            (
                [lsc[0], lsc[1], lsc[2], lsc[3]],
                Seq::new(
                    32,
                    |p: int| tc_swz_half_addr(q_h, 16 * gw + (p % 16), 16 * ks + 8 * (p / 16)),
                ),
                true,
            )
        },
        MmaS1Kind::LdK { dh, ks, half_k } => {
            let k_h = ctx.k_slot_addr(cs, dh);
            (
                [lsc[4], lsc[5], lsc[6], lsc[7]],
                Seq::new(
                    32,
                    |p: int| tc_swz_half_addr(k_h, 16 * half_k + (p % 16), 16 * ks + 8 * (p / 16)),
                ),
                false,
            )
        },
        _ => ([lsc[0], lsc[1], lsc[2], lsc[3]], Seq::empty(), true),
    };
    assert(dst_r4@.no_duplicates());
    let range = placement::general_binding(&ctx.l, ctx.place(), ctx.geo().arena_region)->Some_0;
    assert(range.base + range.bytes <= 4294967296);
    assert forall|p: int| #![trigger row_addrs[p]] 0 <= p < 32 implies {
        let a = row_addrs[p];
        let u = leader + p;
        &&& pre.threads[u].pc == pc && spec_state_well_formed(pre.threads[u])
        &&& pre.warp_branch_history[u] == pre.warp_branch_history[leader]
        &&& dst_r4[0].id < pre.threads[u].r.len() && dst_r4[1].id < pre.threads[u].r.len()
        &&& dst_r4[2].id < pre.threads[u].r.len() && dst_r4[3].id < pre.threads[u].r.len()
        &&& spec_current_r(pre.threads[u], lsc[12]) == Ok(a)
        &&& a % 16 == 0 && range.base <= a && a + 16 <= range.base + range.bytes
        &&& (is_q ==> ctx.arena_base() <= a && a + 16 <= ctx.arena_base() + (
        ctx.geo().q_bytes as int))
        &&& (!is_q ==> ctx.k_slot_addr(cs, 0) <= a && a + 16 <= ctx.k_slot_addr(cs, 0) + 2 * (
        ctx.geo().kv_tile_bytes as int))
        &&& mma_ld_row_ok(pre, gw, a)
    } by {
        reveal(tc_inv_shapes);
        assert(pre.threads[leader].pc == pc && pre.threads[leader + p].pc == pc);
        assert(pre.threads[leader + p].r.len() == ctx.p.reg_r_count as nat);
        assert(g.th[32 * gw + p].iter == g.th[32 * gw].iter);
        assert(pre.warp_branch_history[32 * gw + p] == pre.warp_branch_history[32 * gw]);
        assert(lsc[0].id < ctx.p.reg_r_count && lsc[1].id < ctx.p.reg_r_count && lsc[2].id
            < ctx.p.reg_r_count && lsc[3].id < ctx.p.reg_r_count && lsc[4].id < ctx.p.reg_r_count
            && lsc[5].id < ctx.p.reg_r_count && lsc[6].id < ctx.p.reg_r_count && lsc[7].id
            < ctx.p.reg_r_count);
        lemma_s1_ld_row_ok(ctx, pre, g, gw, p);
        match mma_classify_s1(s1_pc, dh_n, pc as int) {
            MmaS1Kind::LdQ { dh, ks } => {
                assert(is_q && dst_r4 == [lsc[0], lsc[1], lsc[2], lsc[3]] && row_addrs[p]
                    == tc_swz_half_addr(
                    ctx.q_tile_addr(0, dh),
                    16 * gw + (p % 16),
                    16 * ks + 8 * (p / 16),
                ));
            },
            MmaS1Kind::LdK { dh, ks, half_k } => {
                assert(!is_q && dst_r4 == [lsc[4], lsc[5], lsc[6], lsc[7]] && row_addrs[p]
                    == tc_swz_half_addr(
                    ctx.k_slot_addr(cs, dh),
                    16 * half_k + (p % 16),
                    16 * ks + 8 * (p / 16),
                ));
            },
            _ => {},
        }
        assert(mma_ld_row_ok(pre, gw, row_addrs[p]));
    }
    assert forall|r: int| #[trigger] int_seq_set(row_addrs).contains(r) implies (is_q
        ==> ctx.arena_base() <= r && r + 16 <= ctx.arena_base() + (ctx.geo().q_bytes as int)) && (
    !is_q ==> ctx.k_slot_addr(cs, 0) <= r && r + 16 <= ctx.k_slot_addr(cs, 0) + 2 * (
    ctx.geo().kv_tile_bytes as int)) by {
        lemma_int_seq_set_contains(row_addrs, r);
        let p = choose|p: int| 0 <= p < 32 && #[trigger] row_addrs[p] == r;
        assert(row_addrs[p] == r);
    }
    let args = MmaLdArgs {
        dst_r4,
        addr_r: lsc[12],
        trans: false,
        rid: ctx.geo().arena_region,
        row_addrs,
    };
    assert(ctx.lines()[pc as int] == (FlatPtxLine::Inst {
        inst: KernelInst::LdMatrixX4B16 { dst_r4: dst_r4, addr_r: lsc[12], trans: false },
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
