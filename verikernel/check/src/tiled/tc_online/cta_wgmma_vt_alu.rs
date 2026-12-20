//! Register updates and local invariants for transpose address arithmetic.
use super::cta_ctx::*;
use super::cta_exec_ctrl::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_wgmma_frame::*;
use super::cta_wgmma_inv::*;
use super::cta_wgmma_s1_desc::*;
use super::cta_wgmma_vt_addr::*;
use super::cta_wgmma_vt_strip::*;
use super::cta_wgmma_wg_util::*;
use super::plan_types::*;
use super::plan_wgmma::*;
use crate::tiled::pipeline::sym_arith::*;
use crate::tiled::pipeline_ring::*;
use verikernel_model::fragments::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::arithmetic::div_mod::*;
use vstd::arithmetic::power2::*;
use vstd::prelude::*;

verus! {

proof fn lemma_vt_alu_epoch(ctx: TcCtaCtx, pc: nat)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
        hopper_vt_alu_pc(ctx, pc),
    ensures
        tc_vt_warp_epoch_of(ctx, pc + 1) == tc_vt_warp_epoch_of(ctx, pc),
        ctx.plan.lp.vt_fence_pc == ctx.plan.lp.vt_start_pc + (if tc_vt_spw(ctx.geo()) == 1 {
            70int
        } else {
            142int
        }),
{
    lemma_hopper_pcs_order(ctx);
    lemma_extract_vt_valid(ctx);
}

pub(super) proof fn lemma_vt_alu_local(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    t: int,
)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
        0 <= t < ctx.n_threads(),
        tc_cta_inv(ctx, pre, g),
        tc_wgmma_local_inv(ctx, pre, g),
        hopper_vt_alu_pc(ctx, pre.threads[t].pc),
        cta_nonbranch_frame(pre, post, t),
        post.threads[t].pc == pre.threads[t].pc + 1,
        ({
            let lsc = ctx.plan.lp.lsc@;
            let cs = tc_c_slot(ctx.geo().stages as nat, g.vt.iter);
            &&& tc_vt_strip_lane_ok(ctx, post.threads[t], cs, t / 32, t % 32, 0)
            &&& (tc_vt_spw(ctx.geo()) == 2 ==> tc_vt_strip_lane_ok(
                ctx,
                post.threads[t],
                cs,
                t / 32,
                t % 32,
                1,
            ))
            &&& spec_current_r(post.threads[t], lsc[13]) == Ok(ctx.vt_base())
            &&& (tc_vt_spw(ctx.geo()) == 2 && post.threads[t].pc == ctx.plan.lp.vt_start_pc + 72
                ==> spec_current_r(post.threads[t], lsc[11]) == Ok(2 * (t / 32)))
            &&& (forall|i: int|
                0 <= i < 4 ==> spec_current_r(post.threads[t], #[trigger] lsc[i]) == spec_current_r(
                    pre.threads[t],
                    lsc[i],
                ))
            &&& (forall|i: int, h: int|
                0 <= i < 4 && 0 <= h < 2 ==> #[trigger] post.packed_regs[t].get((lsc[i].id, h))
                    == pre.packed_regs[t].get((lsc[i].id, h)))
        }),
    ensures
        tc_wgmma_local_inv(ctx, post, g),
{
    hide(tc_vt_warp_epoch_of);
    hide(tc_vt_strip_lane_ok);
    hide(tc_swz_half_addr);
    hide(tc_hopper_wg_ok);
    lemma_hopper_pcs_order(ctx);
    lemma_hopper_ctx_basics(ctx);
    lemma_vt_active(ctx, pre, g, t);
    reveal(tc_inv_shapes);
    let lp = &ctx.plan.lp;
    let pc = pre.threads[t].pc as int;
    let lsc = lp.lsc@;
    let spw = tc_vt_spw(ctx.geo());
    reveal(tc_wgmma_local_inv);
    assert(tc_hopper_global_ok(ctx, post, g)) by {
        assert(post.threads[t].pc >= lp.vt_start_pc as nat && post.threads[t].pc
            <= lp.wgmma_wait_s2_pc as nat);
    }
    assert(tc_hopper_vt_ok(ctx, post, g)) by {
        assert(post.threads[0].pc >= lp.vt_start_pc as nat && post.threads[0].pc
            <= lp.vt_bar_post_pc as nat);
        assert forall|d: int, j: int|
            #![trigger tc_swz_half_addr(ctx.vt_base(), d, j)]
            0 <= d < ctx.geo().feat_dim as int && 0 <= j < 64 implies vt_unpub_cell_ok(
            ctx,
            post,
            g,
            d,
            j,
        ) by {
            super::cta_wgmma_inv_frame::lemma_frame_vt_unpub_cell(ctx, pre, post, g, g, (d, j));
        }
        lemma_vt_alu_epoch(ctx, pc as nat);
        assert forall|gw2: int| 0 <= gw2 < (ctx.n_threads() / 32) as int implies {
            let wep = tc_vt_warp_epoch_of(ctx, post.threads[32 * gw2].pc);
            let done = #[trigger] g.vt.warps_done[gw2];
            &&& (wep == 2 * done || (done < (4 * spw) as nat && wep == 2 * done + 1))
            &&& (forall|l: int|
                0 <= l < 32 ==> tc_vt_warp_epoch_of(ctx, (#[trigger] post.threads[32 * gw2 + l]).pc)
                    == wep)
            &&& (forall|s_loc: int, j: int|
                0 <= s_loc < spw && 0 <= j < 4 && wep == (2 * (s_loc * 4 + j) + 1) as nat
                    ==> #[trigger] tc_vt_loaded_tile_ok(ctx, post, g, gw2, s_loc, j))
        } by {
            touch(g.vt.warps_done[gw2]);
            assert(tc_vt_warp_epoch_of(ctx, post.threads[32 * gw2].pc) == tc_vt_warp_epoch_of(
                ctx,
                pre.threads[32 * gw2].pc,
            ));
            assert forall|s_loc: int, j: int|
                0 <= s_loc < spw && 0 <= j < 4 && tc_vt_warp_epoch_of(
                    ctx,
                    post.threads[32 * gw2].pc,
                ) == (2 * (s_loc * 4 + j) + 1) as nat implies #[trigger] tc_vt_loaded_tile_ok(
                ctx,
                post,
                g,
                gw2,
                s_loc,
                j,
            ) by {
                assert(tc_vt_loaded_tile_ok(ctx, pre, g, gw2, s_loc, j));
                assert forall|dj: int, dd: int| 0 <= dj < 16 && 0 <= dd < 16 implies {
                    let (ln, i, h) = #[trigger] super::v_transpose_hopper::hopper_cell_slot(
                        true,
                        dj,
                        dd,
                    );
                    let tid = 32 * gw2 + ln;
                    let hv = ctx.v_half(
                        (g.vt.iter as int) * 64 + 16 * j + dj,
                        16 * (spw * gw2 + s_loc) + dd,
                    );
                    spec_current_r(post.threads[tid], lsc[i]) matches Ok(w) && 0 <= w <= u32::MAX
                        && bf16_half(w as u32, h) == hv && post.packed_regs[tid].get((lsc[i].id, h))
                        == Some(
                        verimath_model::analysis::Cut::point(
                            verimath_model::opspec::Storage::Bf16.decode(hv as int),
                        ),
                    )
                } by {
                    let (ln, i, h) = super::v_transpose_hopper::hopper_cell_slot(true, dj, dd);
                    assert(0 <= i < 4 && 0 <= h < 2 && 0 <= ln < 32);
                    touch(post.threads[32 * gw2 + ln]);
                    touch(post.packed_regs[t].get((lsc[i].id, h)));
                }
            }
        }
    }
    lemma_vt_wg_frame(ctx, pre, post, g, g);
}

proof fn lemma_vt_entry_lane(ctx: TcCtaCtx, th: ThreadState, cs: nat, t: int, sl: int)
    requires
        th.pc <= vt_strip_pc(ctx, sl) || th.pc >= vt_strip_pc(ctx, sl) + 69,
        tc_vt_spw(ctx.geo()) == 2 && th.pc == vt_strip_pc(ctx, sl) ==> spec_current_r(
            th,
            ctx.plan.lp.lsc@[11],
        ) == Ok(2 * (t / 32) + sl),
    ensures
        tc_vt_strip_lane_ok(ctx, th, cs, t / 32, t % 32, sl),
{
}

proof fn lemma_vt_scratch_registers(ctx: TcCtaCtx)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
    ensures
        forall|id: u32|
            persist_r_ids(&ctx.plan.regs).contains(id) || loop_state_r_ids(&ctx.plan.regs).contains(
                id,
            ) ==> forall|i: int| 0 <= i < 16 ==> (#[trigger] ctx.plan.lp.lsc@[i]).id != id,
{
    lemma_hopper_regs_disjoint(ctx);
    reveal(tc_regs_disjoint);
}

proof fn lemma_vt_strip_setup(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost, t: int) -> (post:
    CtaState)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
        0 <= t < ctx.n_threads(),
        tc_cta_inv(ctx, pre, g),
        tc_wgmma_local_inv(ctx, pre, g),
        hopper_vt_alu_pc(ctx, pre.threads[t].pc),
        ({
            let pc = pre.threads[t].pc as int;
            let vt0 = ctx.plan.lp.vt_start_pc as int;
            pc == vt0 || (tc_vt_spw(ctx.geo()) == 2 && (pc == vt0 + 1 || pc == vt0 + 71 || pc == vt0
                + 72))
        }),
    ensures
        hopper_step_env(ctx).step_single(pre, post, t),
        forall|p2: CtaState| #[trigger] hopper_step_env(ctx).step_single(pre, p2, t) ==> p2 == post,
        cta_nonbranch_frame(pre, post, t),
        spec_state_well_formed(post.threads[t]) && spec_state_reg_counts_match(
            post.threads[t],
            &ctx.p,
        ),
        ({
            let pc = pre.threads[t].pc as int;
            let vt0 = ctx.plan.lp.vt_start_pc as int;
            let dst = if pc == vt0 {
                ctx.plan.lp.lsc@[13].id
            } else {
                ctx.plan.lp.lsc@[11].id
            };
            let val = if pc == vt0 {
                ctx.vt_base()
            } else if pc == vt0 + 72 {
                2 * (t / 32) + 1
            } else {
                2 * (t / 32)
            };
            &&& post.threads[t] == spec_with_pc(
                spec_set_r(pre.threads[t], dst, val),
                (pc + 1) as nat,
            )
            &&& post.ideal_regs[t] == pre.ideal_regs[t]
            &&& post.packed_regs[t] == clear_packed_reg(pre.packed_regs[t], dst)
        }),
{
    hide(vt_strip_valid);
    hide(tc_vt_strip_lane_ok);
    hide(spec_state_well_formed);
    lemma_hopper_pcs_order(ctx);
    lemma_hopper_ctx_basics(ctx);
    lemma_hopper_arena_disjoint(ctx);
    lemma_hopper_regs_disjoint(ctx);
    lemma_extract_vt_valid(ctx);
    lemma_vt_alu_proj(ctx, pre, g, t);
    let lp = &ctx.plan.lp;
    let lsc = lp.lsc@;
    let vt0 = lp.vt_start_pc as int;
    let pc = pre.threads[t].pc as int;
    let spw = tc_vt_spw(ctx.geo());
    let gw = t / 32;
    let env = hopper_step_env(ctx);
    let inst = ctx.lines()[pc]->Inst_inst;
    lemma_hopper_hazard_free_u32_u64(ctx, pre, g, t, inst);
    lemma2_to64();
    let post = if pc == vt0 {
        lemma_hopper_wf_set_reg(
            &ctx.p,
            pre.threads[t],
            lsc[13],
            ctx.plan.regs.desc_k,
            ctx.vt_base(),
            (pc + 1) as nat,
        );
        lemma_small_mod(ctx.vt_base() as nat, 4294967296nat);
        lemma_exec_u32_alu(env, pre, t, lsc[13], ctx.vt_base())
    } else if spw == 2 && (pc == vt0 + 1 || pc == vt0 + 71) {
        lemma_hopper_wf_set_reg(
            &ctx.p,
            pre.threads[t],
            lsc[11],
            ctx.plan.regs.desc_k,
            2 * gw,
            (pc + 1) as nat,
        );
        lemma_small_mod((2 * gw) as nat, 4294967296nat);
        let lhs = ctx.plan.regs.gwarp->Some_0;
        assert(inst == (KernelInst::MulLoU32 {
            dst_r: lsc[11],
            lhs_r: lhs,
            rhs_u32: U32Operand::Imm { val: 2 },
        }));
        assert(spec_eval_mul_lo_u32(pre.threads[t], lhs, U32Operand::Imm { val: 2 }) == Ok(2 * gw))
            by {
            assert(spec_current_r(pre.threads[t], lhs) == Ok(gw));
            assert(gw * 2 == 2 * gw);
        }
        lemma_exec_u32_alu(env, pre, t, lsc[11], 2 * gw)
    } else {
        lemma_hopper_wf_set_reg(
            &ctx.p,
            pre.threads[t],
            lsc[11],
            ctx.plan.regs.desc_k,
            2 * gw + 1,
            (pc + 1) as nat,
        );
        lemma_small_mod((2 * gw + 1) as nat, 4294967296nat);
        lemma_exec_u32_alu(env, pre, t, lsc[11], 2 * gw + 1)
    };
    post
}

pub(super) proof fn lemma_vt_alu_frame(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    t: int,
)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
        0 <= t < ctx.n_threads(),
        tc_cta_inv(ctx, pre, g),
        tc_wgmma_local_inv(ctx, pre, g),
        hopper_vt_alu_pc(ctx, pre.threads[t].pc),
        cta_nonbranch_frame(pre, post, t),
        post.threads[t].pc == pre.threads[t].pc + 1,
        spec_state_well_formed(post.threads[t]) && spec_state_reg_counts_match(
            post.threads[t],
            &ctx.p,
        ),
        post.threads[t].mem == pre.threads[t].mem && post.threads[t].rd == pre.threads[t].rd
            && post.threads[t].f == pre.threads[t].f && post.threads[t].p == pre.threads[t].p
            && post.ideal_regs[t] == pre.ideal_regs[t],
        forall|id: u32|
            (id as int) < pre.threads[t].r.len() && id != ctx.plan.lp.lsc@[4].id && id
                != ctx.plan.lp.lsc@[5].id && id != ctx.plan.lp.lsc@[6].id && id
                != ctx.plan.lp.lsc@[7].id && id != ctx.plan.lp.lsc@[8].id && id
                != ctx.plan.lp.lsc@[9].id && id != ctx.plan.lp.lsc@[10].id && id
                != ctx.plan.lp.lsc@[11].id && id != ctx.plan.lp.lsc@[12].id && id
                != ctx.plan.lp.lsc@[13].id ==> post.threads[t].r[id as int]
                == pre.threads[t].r[id as int],
    ensures
        tc_cta_inv(ctx, post, g),
        forall|i: int|
            0 <= i < 4 ==> spec_current_r(post.threads[t], #[trigger] ctx.plan.lp.lsc@[i])
                == spec_current_r(pre.threads[t], ctx.plan.lp.lsc@[i]),
{
    hide(spec_state_well_formed);
    hide(tc_vt_strip_lane_ok);
    lemma_hopper_pcs_order(ctx);
    lemma_hopper_regs_disjoint(ctx);
    lemma_vt_alu_proj(ctx, pre, g, t);
    lemma_hopper_past_bar0(ctx, pre, g, t);
    lemma_vt_scratch_registers(ctx);
    let lsc = ctx.plan.lp.lsc@;
    assert forall|id: u32|
        (persist_r_ids(&ctx.plan.regs).contains(id) || loop_state_r_ids(&ctx.plan.regs).contains(id)
            || id == lsc[0].id || id == lsc[1].id || id == lsc[2].id || id == lsc[3].id || id
            == lsc[14].id || id == lsc[15].id) && (id as int)
            < pre.threads[t].r.len() implies post.threads[t].r[id as int]
        == pre.threads[t].r[id as int] by {
        touch(lsc[11]);
        touch(lsc[13]);
    }
    lemma_hopper_pure_preserves_cta_inv(ctx, pre, post, g, t);
    assert forall|i: int| 0 <= i < 4 implies spec_current_r(post.threads[t], #[trigger] lsc[i])
        == spec_current_r(pre.threads[t], lsc[i]) by {
        touch(lsc[i]);
        assert(post.threads[t].r[lsc[i].id as int] == pre.threads[t].r[lsc[i].id as int]);
    }
}

pub(super) proof fn lemma_vt_alu_exec(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost, t: int) -> (post:
    CtaState)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
        0 <= t < ctx.n_threads(),
        tc_cta_inv(ctx, pre, g),
        tc_wgmma_local_inv(ctx, pre, g),
        hopper_vt_alu_pc(ctx, pre.threads[t].pc),
    ensures
        hopper_step_env(ctx).step_single(pre, post, t),
        forall|p2: CtaState| #[trigger] hopper_step_env(ctx).step_single(pre, p2, t) ==> p2 == post,
        cta_nonbranch_frame(pre, post, t),
        post.threads[t].pc == pre.threads[t].pc + 1,
        spec_state_well_formed(post.threads[t]) && spec_state_reg_counts_match(
            post.threads[t],
            &ctx.p,
        ),
        post.threads[t].mem == pre.threads[t].mem && post.threads[t].rd == pre.threads[t].rd
            && post.threads[t].f == pre.threads[t].f && post.threads[t].p == pre.threads[t].p
            && post.ideal_regs[t] == pre.ideal_regs[t],
        forall|id: u32|
            (id as int) < pre.threads[t].r.len() && id != ctx.plan.lp.lsc@[4].id && id
                != ctx.plan.lp.lsc@[5].id && id != ctx.plan.lp.lsc@[6].id && id
                != ctx.plan.lp.lsc@[7].id && id != ctx.plan.lp.lsc@[8].id && id
                != ctx.plan.lp.lsc@[9].id && id != ctx.plan.lp.lsc@[10].id && id
                != ctx.plan.lp.lsc@[11].id && id != ctx.plan.lp.lsc@[12].id && id
                != ctx.plan.lp.lsc@[13].id ==> post.threads[t].r[id as int]
                == pre.threads[t].r[id as int],
        ({
            let lsc = ctx.plan.lp.lsc@;
            let cs = tc_c_slot(ctx.geo().stages as nat, g.vt.iter);
            &&& tc_vt_strip_lane_ok(ctx, post.threads[t], cs, t / 32, t % 32, 0)
            &&& (tc_vt_spw(ctx.geo()) == 2 ==> tc_vt_strip_lane_ok(
                ctx,
                post.threads[t],
                cs,
                t / 32,
                t % 32,
                1,
            ))
            &&& spec_current_r(post.threads[t], lsc[13]) == Ok(ctx.vt_base())
            &&& (tc_vt_spw(ctx.geo()) == 2 && post.threads[t].pc == ctx.plan.lp.vt_start_pc + 72
                ==> spec_current_r(post.threads[t], lsc[11]) == Ok(2 * (t / 32)))
            &&& (forall|i: int, h: int|
                0 <= i < 4 && 0 <= h < 2 ==> #[trigger] post.packed_regs[t].get((lsc[i].id, h))
                    == pre.packed_regs[t].get((lsc[i].id, h)))
        }),
{
    hide(CtaStepEnv::step_single);
    hide(cta_nonbranch_frame);
    hide(tc_vt_warp_epoch_of);
    hide(tc_vt_strip_lane_ok);
    hide(spec_state_well_formed);
    lemma_hopper_pcs_order(ctx);
    lemma_hopper_ctx_basics(ctx);
    lemma_hopper_regs_disjoint(ctx);
    lemma_vt_alu_epoch(ctx, pre.threads[t].pc);
    lemma_vt_alu_proj(ctx, pre, g, t);
    let lp = &ctx.plan.lp;
    let lsc = lp.lsc@;
    let vt0 = lp.vt_start_pc as int;
    let pc = pre.threads[t].pc as int;
    let spw = tc_vt_spw(ctx.geo());
    let post = if pc == vt0 || (spw == 2 && (pc == vt0 + 1 || pc == vt0 + 71 || pc == vt0 + 72)) {
        lemma_vt_strip_setup(ctx, pre, g, t)
    } else if spw == 1 || pc < vt0 + 71 {
        lemma_vt_strip_alu_exec(ctx, pre, g, t, 0)
    } else {
        lemma_vt_strip_alu_exec(ctx, pre, g, t, 1)
    };
    assert(spec_state_well_formed(post.threads[t]) && spec_state_reg_counts_match(
        post.threads[t],
        &ctx.p,
    ));
    let cs = tc_c_slot(ctx.geo().stages as nat, g.vt.iter);
    if pc < vt_strip_pc(ctx, 0) || pc >= vt_strip_pc(ctx, 0) + 69 {
        lemma_vt_entry_lane(ctx, post.threads[t], cs, t, 0);
    }
    if spw == 2 && pc < vt_strip_pc(ctx, 1) {
        lemma_vt_entry_lane(ctx, post.threads[t], cs, t, 1);
    }
    assert forall|i: int, h: int|
        0 <= i < 4 && 0 <= h < 2 implies #[trigger] post.packed_regs[t].get((lsc[i].id, h))
        == pre.packed_regs[t].get((lsc[i].id, h)) by {
        touch(lsc[i]);
        assert(lsc[i].id != lsc[11].id && lsc[i].id != lsc[13].id);
    }
    assert(spec_current_r(post.threads[t], lsc[13]) == Ok(ctx.vt_base()));
    post
}

} // verus!
