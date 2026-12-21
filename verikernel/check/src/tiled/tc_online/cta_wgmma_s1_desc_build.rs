//! Build the initial shared-memory descriptor for a Stage-1 operand.
use super::cta_ctx::*;
use super::cta_exec_ctrl::*;
use super::cta_wgmma_frame::*;
use super::cta_wgmma_inv::*;
use super::plan_pat::*;
use super::plan_types::*;
use crate::tiled::pipeline::sym_arith::*;
use crate::tiled::pipeline_ring::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::arithmetic::div_mod::*;
use vstd::arithmetic::power2::*;
use vstd::prelude::*;

verus! {

/// Pure metadata lemma (zero `CtaState`): descriptor register disjointness and 128B/16B alignment.
pub(super) proof fn lemma_s1_desc_meta(ctx: TcCtaCtx, wg: int, cs: nat, dh: int)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
        0 <= wg < ctx.geo().n_wgs as int && cs < ctx.geo().stages,
        dh == 0 || (dh == 1 && ctx.geo().d_halves == 2),
    ensures
        ({
            let lp = &ctx.plan.lp;
            let lsc = lp.lsc@;
            let regs = &ctx.plan.regs;
            let q_a = ctx.q_tile_addr(wg, dh);
            let k_a = ctx.k_slot_addr(cs, dh);
            &&& lsc.len() == 16
            &&& (forall|i: int| 0 <= i < 16 ==> (#[trigger] lsc[i]).id < ctx.p.reg_r_count)
            &&& !persist_r_ids(regs).contains(lsc[3].id) && !loop_state_r_ids(regs).contains(
                lsc[3].id,
            )
            &&& !persist_r_ids(regs).contains(lsc[4].id) && !loop_state_r_ids(regs).contains(
                lsc[4].id,
            )
            &&& lsc[3].id != lsc[2].id && lsc[3].id != lsc[14].id && lsc[3].id != lsc[15].id
            &&& lsc[4].id != lsc[2].id && lsc[4].id != lsc[14].id && lsc[4].id != lsc[15].id
            &&& lp.dk0 is Some && lp.da_s is Some && lp.db_s is Some
            &&& lp.dk0->Some_0.id < ctx.p.reg_rd_count && lp.da_s->Some_0.id < ctx.p.reg_rd_count
                && lp.db_s->Some_0.id < ctx.p.reg_rd_count
            &&& !persist_rd_ids(regs).contains(lp.dk0->Some_0.id)
            &&& !persist_rd_ids(regs).contains(lp.da_s->Some_0.id) && !persist_rd_ids(
                regs,
            ).contains(lp.db_s->Some_0.id)
            &&& lp.da_s->Some_0.id != lp.dk0->Some_0.id && lp.db_s->Some_0.id != lp.dk0->Some_0.id
                && lp.da_s->Some_0.id != lp.db_s->Some_0.id
            &&& (ctx.geo().d_halves == 2 ==> lp.dk1 is Some && lp.dk1->Some_0.id
                < ctx.p.reg_rd_count && !persist_rd_ids(regs).contains(lp.dk1->Some_0.id)
                && lp.dk1->Some_0.id != lp.dk0->Some_0.id && lp.da_s->Some_0.id != lp.dk1->Some_0.id
                && lp.db_s->Some_0.id != lp.dk1->Some_0.id && ctx.k_slot_addr(cs, 1)
                == ctx.k_slot_addr(cs, 0) + 8192)
            &&& 0 <= q_a && q_a + 8192 <= 4294967296 && q_a % 128 == 0 && q_a % 16 == 0
            &&& 0 <= k_a && k_a + 8192 <= 4294967296 && k_a % 128 == 0 && k_a % 16 == 0
        }),
{
    lemma_hopper_pcs_order(ctx);
    lemma_hopper_regs_disjoint(ctx);
    lemma_hopper_arena_disjoint(ctx);
    reveal(tc_regs_disjoint);
    let q_a = ctx.q_tile_addr(wg, dh);
    let k_a = ctx.k_slot_addr(cs, dh);
    lemma_fundamental_div_mod(q_a, 1024);
    lemma_fundamental_div_mod(k_a, 1024);
    assert(q_a == ((q_a / 1024) * 8) * 128 && q_a == ((q_a / 1024) * 64) * 16) by (nonlinear_arith)
        requires
            q_a == (q_a / 1024) * 1024,
    ;
    assert(k_a == ((k_a / 1024) * 8) * 128 && k_a == ((k_a / 1024) * 64) * 16) by (nonlinear_arith)
        requires
            k_a == (k_a / 1024) * 1024,
    ;
    lemma_mod_multiples_basic((q_a / 1024) * 8, 128);
    lemma_mod_multiples_basic((q_a / 1024) * 64, 16);
    lemma_mod_multiples_basic((k_a / 1024) * 8, 128);
    lemma_mod_multiples_basic((k_a / 1024) * 64, 16);
}

/// Hazard-free single step along the 4-instruction `gmma_desc_xor128b_at` sequence.
pub(super) proof fn lemma_hopper_gmma_desc_step(
    env: CtaStepEnv,
    pre: CtaState,
    t: int,
    pc0: int,
    regs: (Reg64, Reg32, Reg32),
    addr_v: int,
) -> (post: CtaState)
    requires
        cta_state_shapes(pre, env.contexts.len()),
        0 <= t < env.contexts.len(),
        gmma_desc_xor128b_at(env.lines, pc0, regs.0, regs.1, regs.2),
        pc0 <= pre.threads[t].pc < pc0 + 4,
        wgmma_reg_hazard_free(
            pre.pending_wgmmas,
            t,
            env.lines[pre.threads[t].pc as int]->Inst_inst,
        ),
        (regs.0.id as int) < pre.threads[t].rd.len() && (regs.1.id as int) < pre.threads[t].r.len(),
        0 <= addr_v < 4294967296 && addr_v % 16 == 0,
        pre.threads[t].pc as int == pc0 ==> spec_current_r(pre.threads[t], regs.2) == Ok(addr_v),
        pre.threads[t].pc as int == pc0 + 1 ==> spec_current_r(pre.threads[t], regs.1) == Ok(
            addr_v / 16,
        ),
        pre.threads[t].pc as int == pc0 + 2 ==> spec_current_r(pre.threads[t], regs.1) == Ok(
            (addr_v / 16) % 16384,
        ),
        pre.threads[t].pc as int == pc0 + 3 ==> spec_current_rd(pre.threads[t], regs.0) == Ok(
            (addr_v / 16) % 16384,
        ),
    ensures
        env.step_single(pre, post, t),
        forall|p2: CtaState| #[trigger] env.step_single(pre, p2, t) ==> p2 == post,
        cta_nonbranch_frame(pre, post, t),
        post.threads[t].pc == pre.threads[t].pc + 1,
        post.threads[t].mem == pre.threads[t].mem && post.threads[t].f == pre.threads[t].f
            && post.threads[t].p == pre.threads[t].p && post.ideal_regs[t] == pre.ideal_regs[t],
        post.wgmma_unfenced_f == pre.wgmma_unfenced_f,
        post.wgmma_unfenced_r == mark_unfenced_r(
            pre.wgmma_unfenced_r,
            t,
            env.lines[pre.threads[t].pc as int]->Inst_inst,
        ),
        post.threads[t].r.len() == pre.threads[t].r.len() && post.threads[t].rd.len()
            == pre.threads[t].rd.len(),
        forall|id: u32|
            (id as int) < pre.threads[t].r.len() && id != regs.1.id ==> post.threads[t].r[id as int]
                == pre.threads[t].r[id as int],
        forall|id: u32|
            (id as int) < pre.threads[t].rd.len() && id != regs.0.id
                ==> post.threads[t].rd[id as int] == pre.threads[t].rd[id as int],
        pre.threads[t].pc as int == pc0 ==> post.threads[t] == spec_with_pc(
            spec_set_r(pre.threads[t], regs.1.id, addr_v / 16),
            pre.threads[t].pc + 1,
        ),
        pre.threads[t].pc as int == pc0 + 1 ==> post.threads[t] == spec_with_pc(
            spec_set_r(pre.threads[t], regs.1.id, (addr_v / 16) % 16384),
            pre.threads[t].pc + 1,
        ),
        pre.threads[t].pc as int == pc0 + 2 ==> post.threads[t] == spec_with_pc(
            spec_set_rd(pre.threads[t], regs.0.id, (addr_v / 16) % 16384),
            pre.threads[t].pc + 1,
        ),
        pre.threads[t].pc as int == pc0 + 3 ==> post.threads[t] == spec_with_pc(
            spec_set_rd(
                pre.threads[t],
                regs.0.id,
                encode_general_wgmma_desc(addr_v, 16, 1024, SwizzleKind::Xor128B),
            ),
            pre.threads[t].pc + 1,
        ),
        0 <= encode_general_wgmma_desc(addr_v, 16, 1024, SwizzleKind::Xor128B) <= u64::MAX as int,
{
    let k = pre.threads[t].pc as int - pc0;
    lemma2_to64();
    lemma_gmma_desc_or(addr_v, SwizzleKind::Xor128B);
    assert(crate::tiled::pipeline::sym_val::wgmma_desc_upper_imm(SwizzleKind::Xor128B)
        == WGMMA_XOR128B_UPPER) by (bit_vector);
    assert(crate::tiled::pipeline::sym_val::swizzle_period_bytes(SwizzleKind::Xor128B) == 128);
    if k == 0 {
        super::cta_sym_sound::lemma_shr_iter_div(addr_v, 4);
        lemma_small_mod((addr_v / 16) as nat, 4294967296nat);
        lemma_exec_u32_alu(env, pre, t, regs.1, addr_v / 16)
    } else if k == 1 {
        let u = (addr_v / 16) as u32;
        lemma_and_b32(u, 0x3fff);
        lemma_and_mask_props(u);
        lemma_exec_u32_alu(env, pre, t, regs.1, (addr_v / 16) % 16384)
    } else if k == 2 {
        lemma_exec_u64(env, pre, t, regs.0, (addr_v / 16) % 16384)
    } else {
        lemma_div_denominator(addr_v, 16, 16384);
        lemma_fundamental_div_mod(addr_v, 262144);
        assert((addr_v / 16) % 16384 == (addr_v % 262144) / 16) by (nonlinear_arith)
            requires
                addr_v >= 0,
                addr_v % 16 == 0,
                addr_v == 262144 * (addr_v / 262144) + (addr_v % 262144),
                0 <= addr_v % 262144 < 262144,
        ;
        let enc = encode_general_wgmma_desc(addr_v, 16, 1024, SwizzleKind::Xor128B);
        lemma_exec_u64(env, pre, t, regs.0, enc)
    }
}

} // verus!
