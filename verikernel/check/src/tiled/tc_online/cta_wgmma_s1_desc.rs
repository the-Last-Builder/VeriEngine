//! Hopper (`TcBackend::Wgmma`) Stage-1 single-thread descriptor setup proofs
//! covering all `u32`/`u64` descriptor PCs in `[stage1_pc .. s1_commit_pc)`.
use super::cta_ctx::*;
use super::cta_exec_ctrl::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_wgmma_frame::*;
use super::cta_wgmma_inv::*;
use super::cta_wgmma_s1_desc_frame::*;
use super::cta_wgmma_spec::*;
use super::plan_extract::*;
use super::plan_pat::*;
use super::plan_types::*;
use super::plan_wgmma::*;
use super::types::*;
use crate::tiled::pipeline::sym_arith::*;
use crate::tiled::pipeline_ring::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::analysis::Cut;
use verimath_model::opspec::Storage;
use vstd::arithmetic::div_mod::*;
use vstd::arithmetic::power2::*;
use vstd::prelude::*;

verus! {

/// Bundled `CtaStepEnv` for a `TcCtaCtx`.
pub open spec fn hopper_step_env(ctx: TcCtaCtx) -> CtaStepEnv {
    CtaStepEnv {
        s: ctx.s,
        l: ctx.l,
        inp: ctx.inp,
        place: ctx.place(),
        lines: ctx.lines(),
        contexts: ctx.members(),
    }
}

/// Whether `pc` is a single-thread Stage-1 descriptor instruction PC.
pub open spec fn hopper_s1_desc_pc(ctx: TcCtaCtx, pc: nat) -> bool {
    let p = pc as int;
    let s1 = ctx.plan.pcs.stage1_pc as int;
    let pf = s1_fence_pc(ctx);
    let dh2 = ctx.geo().d_halves == 2;
    (s1 <= p < pf)
        || p == pf + 2 || p == pf + 3
        || p == pf + 5 || p == pf + 6
        || p == pf + 8 || p == pf + 9
        || (dh2 && (p == pf + 12 || p == pf + 13
            || p == pf + 15 || p == pf + 16
            || p == pf + 18 || p == pf + 19))
}

/// Extract `wgmma_stage1_valid` from `ctx.wf()` in isolation (zero `tc_cta_inv` in scope).
pub proof fn lemma_extract_s1_valid(ctx: TcCtaCtx)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
    ensures
        wgmma_stage1_valid(
            ctx.lines(),
            ctx.geo(),
            &ctx.plan.regs,
            &ctx.plan.lp,
            ctx.plan.pcs.stage1_pc as int,
            ctx.plan.pcs.after_s1_pc as int,
        ),
{
    reveal(TcCtaCtx::wf);
    reveal(tc_plan_valid);
    reveal(tc_wgmma_loop_valid);
}

/// Pure metadata lemma (zero `CtaState`): descriptor register disjointness and 128B/16B alignment.
proof fn lemma_s1_desc_meta(ctx: TcCtaCtx, wg: int, cs: nat, dh: int)
    requires
        ctx.wf(), ctx.geo().backend == TcBackend::Wgmma,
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
            &&& !persist_r_ids(regs).contains(lsc[3].id) && !loop_state_r_ids(regs).contains(lsc[3].id)
            &&& !persist_r_ids(regs).contains(lsc[4].id) && !loop_state_r_ids(regs).contains(lsc[4].id)
            &&& lsc[3].id != lsc[2].id && lsc[3].id != lsc[14].id && lsc[3].id != lsc[15].id
            &&& lsc[4].id != lsc[2].id && lsc[4].id != lsc[14].id && lsc[4].id != lsc[15].id
            &&& lp.dk0 is Some && lp.da_s is Some && lp.db_s is Some
            &&& lp.dk0->Some_0.id < ctx.p.reg_rd_count && lp.da_s->Some_0.id < ctx.p.reg_rd_count && lp.db_s->Some_0.id < ctx.p.reg_rd_count
            &&& !persist_rd_ids(regs).contains(lp.dk0->Some_0.id)
            &&& !persist_rd_ids(regs).contains(lp.da_s->Some_0.id) && !persist_rd_ids(regs).contains(lp.db_s->Some_0.id)
            &&& lp.da_s->Some_0.id != lp.dk0->Some_0.id && lp.db_s->Some_0.id != lp.dk0->Some_0.id && lp.da_s->Some_0.id != lp.db_s->Some_0.id
            &&& (ctx.geo().d_halves == 2 ==> lp.dk1 is Some && lp.dk1->Some_0.id < ctx.p.reg_rd_count
                && !persist_rd_ids(regs).contains(lp.dk1->Some_0.id)
                && lp.dk1->Some_0.id != lp.dk0->Some_0.id
                && lp.da_s->Some_0.id != lp.dk1->Some_0.id && lp.db_s->Some_0.id != lp.dk1->Some_0.id
                && ctx.k_slot_addr(cs, 1) == ctx.k_slot_addr(cs, 0) + 8192)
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
        requires q_a == (q_a / 1024) * 1024;
    assert(k_a == ((k_a / 1024) * 8) * 128 && k_a == ((k_a / 1024) * 64) * 16) by (nonlinear_arith)
        requires k_a == (k_a / 1024) * 1024;
    lemma_mod_multiples_basic((q_a / 1024) * 8, 128);
    lemma_mod_multiples_basic((q_a / 1024) * 64, 16);
    lemma_mod_multiples_basic((k_a / 1024) * 8, 128);
    lemma_mod_multiples_basic((k_a / 1024) * 64, 16);
}

/// Hazard-free single step along the 4-instruction `gmma_desc_xor128b_at` sequence.
proof fn lemma_hopper_gmma_desc_step(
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
        wgmma_reg_hazard_free(pre.pending_wgmmas, t, env.lines[pre.threads[t].pc as int]->Inst_inst),
        (regs.0.id as int) < pre.threads[t].rd.len() && (regs.1.id as int) < pre.threads[t].r.len(),
        0 <= addr_v < 4294967296 && addr_v % 16 == 0,
        pre.threads[t].pc as int == pc0 ==> spec_current_r(pre.threads[t], regs.2) == Ok(addr_v),
        pre.threads[t].pc as int == pc0 + 1 ==> spec_current_r(pre.threads[t], regs.1) == Ok(addr_v / 16),
        pre.threads[t].pc as int == pc0 + 2 ==> spec_current_r(pre.threads[t], regs.1) == Ok((addr_v / 16) % 16384),
        pre.threads[t].pc as int == pc0 + 3 ==> spec_current_rd(pre.threads[t], regs.0) == Ok((addr_v / 16) % 16384),
    ensures
        env.step_single(pre, post, t),
        forall|p2: CtaState| #[trigger] env.step_single(pre, p2, t) ==> p2 == post,
        cta_nonbranch_frame(pre, post, t),
        post.threads[t].pc == pre.threads[t].pc + 1,
        post.threads[t].mem == pre.threads[t].mem && post.threads[t].f == pre.threads[t].f
            && post.threads[t].p == pre.threads[t].p && post.ideal_regs[t] == pre.ideal_regs[t],
        post.wgmma_unfenced_f == pre.wgmma_unfenced_f,
        post.wgmma_unfenced_r == mark_unfenced_r(pre.wgmma_unfenced_r, t, env.lines[pre.threads[t].pc as int]->Inst_inst),
        post.threads[t].r.len() == pre.threads[t].r.len() && post.threads[t].rd.len() == pre.threads[t].rd.len(),
        forall|id: u32| (id as int) < pre.threads[t].r.len() && id != regs.1.id
            ==> post.threads[t].r[id as int] == pre.threads[t].r[id as int],
        forall|id: u32| (id as int) < pre.threads[t].rd.len() && id != regs.0.id
            ==> post.threads[t].rd[id as int] == pre.threads[t].rd[id as int],
        pre.threads[t].pc as int == pc0 ==> post.threads[t] == spec_with_pc(spec_set_r(pre.threads[t], regs.1.id, addr_v / 16), pre.threads[t].pc + 1),
        pre.threads[t].pc as int == pc0 + 1 ==> post.threads[t] == spec_with_pc(spec_set_r(pre.threads[t], regs.1.id, (addr_v / 16) % 16384), pre.threads[t].pc + 1),
        pre.threads[t].pc as int == pc0 + 2 ==> post.threads[t] == spec_with_pc(spec_set_rd(pre.threads[t], regs.0.id, (addr_v / 16) % 16384), pre.threads[t].pc + 1),
        pre.threads[t].pc as int == pc0 + 3 ==> post.threads[t] == spec_with_pc(spec_set_rd(pre.threads[t], regs.0.id, encode_general_wgmma_desc(addr_v, 16, 1024, SwizzleKind::Xor128B)), pre.threads[t].pc + 1),
        0 <= encode_general_wgmma_desc(addr_v, 16, 1024, SwizzleKind::Xor128B) <= u64::MAX as int,
{
    let k = pre.threads[t].pc as int - pc0;
    lemma2_to64();
    lemma_gmma_desc_or(addr_v, SwizzleKind::Xor128B);
    assert(crate::tiled::pipeline::sym_val::wgmma_desc_upper_imm(SwizzleKind::Xor128B) == WGMMA_XOR128B_UPPER) by (bit_vector);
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
            requires addr_v >= 0, addr_v % 16 == 0, addr_v == 262144 * (addr_v / 262144) + (addr_v % 262144),
                0 <= addr_v % 262144 < 262144;
        let enc = encode_general_wgmma_desc(addr_v, 16, 1024, SwizzleKind::Xor128B);
        lemma_exec_u64(env, pre, t, regs.0, enc)
    }
}

/// Unchanged thread frame for `tc_s1_desc_regs_ok`.
pub proof fn lemma_s1_desc_regs_eq(ctx: TcCtaCtx, pre: CtaState, post: CtaState, g: TcCtaGhost, g2: TcCtaGhost, u: int)
    requires
        post.threads[u] == pre.threads[u] && g2.th[u].iter == g.th[u].iter,
        tc_s1_desc_regs_ok(ctx, pre, g, u),
    ensures
        tc_s1_desc_regs_ok(ctx, post, g2, u),
{}

/// Stage-1 PC-advance frame for `tc_s1_desc_regs_ok` across `WgmmaFence` or `WgmmaMmaAsyncSsBf16`.
pub proof fn lemma_s1_desc_regs_wg_adv(ctx: TcCtaCtx, pre: CtaState, post: CtaState, g: TcCtaGhost, g2: TcCtaGhost, u: int)
    requires
        ctx.wf(), ctx.geo().backend == TcBackend::Wgmma,
        post.threads[u] == spec_with_pc(pre.threads[u], pre.threads[u].pc + 1),
        g2.th[u].iter == g.th[u].iter,
        pre.threads[u].pc as int == s1_fence_pc(ctx)
            || exists|step: int| 0 <= step < (4 * ctx.geo().d_halves) as int && pre.threads[u].pc as int == #[trigger] s1_issue_pc(ctx, step),
        tc_s1_desc_regs_ok(ctx, pre, g, u),
    ensures
        tc_s1_desc_regs_ok(ctx, post, g2, u),
{
    lemma_hopper_pcs_order(ctx);
}

pub(super) proof fn lemma_s1_desc_pending_eq(ctx: TcCtaCtx, pre: CtaState, post: CtaState, g: TcCtaGhost, wg: int, m_c: (nat, bool))
    requires
        post.pending_wgmmas == pre.pending_wgmmas && post.next_wgmma_group == pre.next_wgmma_group,
    ensures
        tc_hopper_s1_pending_ok(ctx, pre, g, wg, m_c.0, m_c.1) ==> tc_hopper_s1_pending_ok(ctx, post, g, wg, m_c.0, m_c.1),
        tc_hopper_s2_pending_ok(ctx, pre, g, wg, m_c.0, m_c.1) ==> tc_hopper_s2_pending_ok(ctx, post, g, wg, m_c.0, m_c.1),
{}

/// Single-clause scalar projection for Stage-1 descriptor steps (no NIA/real mixing).
proof fn lemma_s1_desc_proj(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost, t: int)
    requires
        ctx.wf(), ctx.geo().backend == TcBackend::Wgmma, 0 <= t < ctx.n_threads(),
        tc_inv_shapes(ctx, pre, g), tc_inv_threads(ctx, pre, g), tc_wgmma_local_inv(ctx, pre, g),
        hopper_s1_desc_pc(ctx, pre.threads[t].pc),
    ensures
        ({
            let wg = t / 128;
            let cs = tc_c_slot(ctx.geo().stages as nat, g.th[t].iter);
            let th = pre.threads[t];
            let lp = &ctx.plan.lp;
            let regs = &ctx.plan.regs;
            &&& cta_state_shapes(pre, ctx.n_threads()) && spec_state_well_formed(th) && spec_state_reg_counts_match(th, &ctx.p)
            &&& 0 <= wg < ctx.geo().n_wgs as int && cs < ctx.geo().stages
            &&& spec_current_r(th, lp.lsc@[2]) == Ok(ctx.k_slot_addr(cs, 0))
            &&& spec_current_rd(th, regs.dq0->Some_0) == Ok(encode_general_wgmma_desc(ctx.q_tile_addr(wg, 0), 16, 1024, SwizzleKind::Xor128B))
            &&& (ctx.geo().d_halves == 2 ==> spec_current_rd(th, regs.dq1->Some_0) == Ok(encode_general_wgmma_desc(ctx.q_tile_addr(wg, 1), 16, 1024, SwizzleKind::Xor128B)))
            &&& tc_s1_desc_regs_ok(ctx, pre, g, t)
        }),
{
    lemma_hopper_pcs_order(ctx);
    lemma_hopper_ctx_basics(ctx);
    lemma_hopper_regs_disjoint(ctx);
    assert(cta_state_shapes(pre, ctx.n_threads()) && spec_state_well_formed(pre.threads[t])
        && spec_state_reg_counts_match(pre.threads[t], &ctx.p)) by {
        reveal(tc_inv_shapes);
        touch(pre.threads[t]);
    }
    assert(tc_th_persist_ok(ctx, pre, g, t) && tc_th_loop_ok(ctx, pre, g, t)) by {
        reveal(tc_inv_threads);
        touch(pre.threads[t]);
    }
    assert(tc_s1_desc_regs_ok(ctx, pre, g, t)) by {
        reveal(tc_wgmma_local_inv);
        let wg = t / 128;
        assert(tc_hopper_wg_ok(ctx, pre, g, wg));
        touch(pre.threads[128 * wg + (t - 128 * wg)]);
    }
}

/// Execute one Stage-1 `dk0`/`dk1` setup step (`stage1_pc <= pc < s1_fence_pc`).
proof fn lemma_s1_desc_build_dk(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost, t: int) -> (post: CtaState)
    requires
        ctx.wf(), ctx.geo().backend == TcBackend::Wgmma, 0 <= t < ctx.n_threads(),
        tc_inv_shapes(ctx, pre, g), tc_inv_threads(ctx, pre, g), tc_wgmma_local_inv(ctx, pre, g),
        ctx.plan.pcs.stage1_pc as nat <= pre.threads[t].pc < s1_fence_pc(ctx) as nat,
    ensures
        hopper_step_env(ctx).step_single(pre, post, t),
        forall|p2: CtaState| #[trigger] hopper_step_env(ctx).step_single(pre, p2, t) ==> p2 == post,
        cta_nonbranch_frame(pre, post, t),
        post.threads[t].pc == pre.threads[t].pc + 1,
        spec_state_well_formed(post.threads[t]) && spec_state_reg_counts_match(post.threads[t], &ctx.p),
        post.threads[t].mem == pre.threads[t].mem && post.threads[t].f == pre.threads[t].f
            && post.threads[t].p == pre.threads[t].p && post.ideal_regs[t] == pre.ideal_regs[t],
        post.wgmma_unfenced_f == pre.wgmma_unfenced_f,
        forall|wg: int| 0 <= wg < ctx.geo().n_wgs as int && wg != t / 128 ==> post.wgmma_unfenced_r[wg] == pre.wgmma_unfenced_r[wg],
        forall|id: u32| (persist_r_ids(&ctx.plan.regs).contains(id) || loop_state_r_ids(&ctx.plan.regs).contains(id)
            || id == ctx.plan.lp.lsc@[2].id || id == ctx.plan.lp.lsc@[14].id || id == ctx.plan.lp.lsc@[15].id)
            && (id as int) < pre.threads[t].r.len() ==> post.threads[t].r[id as int] == pre.threads[t].r[id as int],
        forall|id: u32| persist_rd_ids(&ctx.plan.regs).contains(id) && (id as int) < pre.threads[t].rd.len()
            ==> post.threads[t].rd[id as int] == pre.threads[t].rd[id as int],
        tc_s1_desc_regs_ok(ctx, post, g, t),
{
    lemma_hopper_pcs_order(ctx);
    lemma_hopper_ctx_basics(ctx);
    lemma_extract_s1_valid(ctx);
    lemma_s1_desc_proj(ctx, pre, g, t);
    let wg = ctx.t_wg(t);
    let cs = tc_c_slot(ctx.geo().stages as nat, g.th[t].iter);
    let s1 = ctx.plan.pcs.stage1_pc as int;
    let pc = pre.threads[t].pc as int;
    let lp = &ctx.plan.lp;
    let lsc = lp.lsc@;
    lemma_s1_desc_meta(ctx, wg, cs, if pc >= s1 + 4 { 1 } else { 0 });
    let inst = ctx.lines()[pc]->Inst_inst;
    lemma_hopper_hazard_free_u32_u64(ctx, pre, g, t, inst);
    let env = hopper_step_env(ctx);
    let k0 = ctx.k_slot_addr(cs, 0);
    let p = if pc < s1 + 4 {
        let p0 = lemma_hopper_gmma_desc_step(env, pre, t, s1, (lp.dk0->Some_0, lsc[3], lsc[2]), k0);
        lemma_hopper_wf_set_reg(&ctx.p, pre.threads[t], lsc[3], lp.dk0->Some_0,
            if pc == s1 { k0 / 16 } else if pc <= s1 + 2 { (k0 / 16) % 16384 } else { encode_general_wgmma_desc(k0, 16, 1024, SwizzleKind::Xor128B) }, (pc + 1) as nat);
        p0
    } else if pc == s1 + 4 {
        let k1 = ctx.k_slot_addr(cs, 1);
        lemma_small_mod(k1 as nat, 4294967296nat);
        let p0 = lemma_exec_u32_alu(env, pre, t, lsc[3], k1);
        lemma_hopper_wf_set_reg(&ctx.p, pre.threads[t], lsc[3], lp.dk0->Some_0, k1, (pc + 1) as nat);
        p0
    } else {
        let k1 = ctx.k_slot_addr(cs, 1);
        let p0 = lemma_hopper_gmma_desc_step(env, pre, t, s1 + 5, (lp.dk1->Some_0, lsc[4], lsc[3]), k1);
        lemma_hopper_wf_set_reg(&ctx.p, pre.threads[t], lsc[4], lp.dk1->Some_0,
            if pc == s1 + 5 { k1 / 16 } else if pc <= s1 + 7 { (k1 / 16) % 16384 } else { encode_general_wgmma_desc(k1, 16, 1024, SwizzleKind::Xor128B) }, (pc + 1) as nat);
        p0
    };
    assert(tc_s1_desc_regs_ok(ctx, p, g, t));
    p
}

/// Execute one Stage-1 descriptor `AddU64Imm` offset step (`pf + 2..19`).
proof fn lemma_s1_desc_add_u64(
    ctx: TcCtaCtx,
    pre: CtaState,
    g: TcCtaGhost,
    t: int,
    dh: int,
    ks: int,
) -> (post: CtaState)
    requires
        ctx.wf(), ctx.geo().backend == TcBackend::Wgmma, 0 <= t < ctx.n_threads(),
        tc_inv_shapes(ctx, pre, g), tc_inv_threads(ctx, pre, g), tc_wgmma_local_inv(ctx, pre, g),
        (dh == 0 || (dh == 1 && ctx.geo().d_halves == 2)) && 1 <= ks < 4,
        ({
            let q = s1_fence_pc(ctx) + (if dh == 0 { 2int } else { 12int }) + 3 * (ks - 1);
            pre.threads[t].pc as int == q || pre.threads[t].pc as int == q + 1
        }),
    ensures
        hopper_step_env(ctx).step_single(pre, post, t),
        forall|p2: CtaState| #[trigger] hopper_step_env(ctx).step_single(pre, p2, t) ==> p2 == post,
        cta_nonbranch_frame(pre, post, t),
        post.threads[t].pc == pre.threads[t].pc + 1,
        spec_state_well_formed(post.threads[t]) && spec_state_reg_counts_match(post.threads[t], &ctx.p),
        post.threads[t].mem == pre.threads[t].mem && post.threads[t].r == pre.threads[t].r
            && post.threads[t].f == pre.threads[t].f && post.threads[t].p == pre.threads[t].p
            && post.ideal_regs[t] == pre.ideal_regs[t],
        post.wgmma_unfenced_f == pre.wgmma_unfenced_f && post.wgmma_unfenced_r == pre.wgmma_unfenced_r,
        forall|id: u32| persist_rd_ids(&ctx.plan.regs).contains(id) && (id as int) < pre.threads[t].rd.len()
            ==> post.threads[t].rd[id as int] == pre.threads[t].rd[id as int],
        tc_s1_desc_regs_ok(ctx, post, g, t),
{
    lemma_hopper_pcs_order(ctx);
    lemma_hopper_ctx_basics(ctx);
    lemma_extract_s1_valid(ctx);
    lemma_s1_desc_proj(ctx, pre, g, t);
    let lp = &ctx.plan.lp;
    let pf = s1_fence_pc(ctx);
    let q = pf + (if dh == 0 { 2int } else { 12int }) + 3 * (ks - 1);
    let pc = pre.threads[t].pc as int;
    let wg = ctx.t_wg(t);
    let cs = tc_c_slot(ctx.geo().stages as nat, g.th[t].iter);
    assert(0 <= wg < ctx.geo().n_wgs as int && 0 <= t - 128 * wg < 128 && cs < ctx.geo().stages);
    lemma_s1_desc_meta(ctx, wg, cs, dh);
    touch(ctx.lines()[q]);
    let inst = ctx.lines()[pc]->Inst_inst;
    lemma_hopper_hazard_free_u32_u64(ctx, pre, g, t, inst);
    let tile_addr = if pc == q { ctx.q_tile_addr(wg, dh) } else { ctx.k_slot_addr(cs, dh) };
    let dst = if pc == q { lp.da_s->Some_0 } else { lp.db_s->Some_0 };
    lemma_gmma_desc_add_offset(tile_addr, 0, (2 * ks) as u64, SwizzleKind::Xor128B);
    assert(crate::tiled::pipeline::sym_val::swizzle_period_bytes(SwizzleKind::Xor128B) == 128);
    let enc = encode_general_wgmma_desc(tile_addr + 32 * ks, 16, 1024, SwizzleKind::Xor128B);
    let post = lemma_exec_u64(hopper_step_env(ctx), pre, t, dst, enc);
    lemma_hopper_wf_set_reg(&ctx.p, pre.threads[t], lp.lsc@[3], dst, enc, (pc + 1) as nat);
    lemma_mark_unfenced_r_noop(pre.wgmma_unfenced_r, t, inst);
    assert(tc_s1_desc_regs_ok(ctx, post, g, t));
    post
}

/// Complete Stage-1 single-thread descriptor step: constructive existence, uniqueness,
/// and preservation of `tc_cta_inv && tc_wgmma_local_inv` with unchanged ghost `g`.
pub proof fn lemma_hopper_s1_desc_step(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost, t: int) -> (post: CtaState)
    requires
        ctx.wf(), ctx.geo().backend == TcBackend::Wgmma, 0 <= t < ctx.n_threads(),
        tc_cta_inv(ctx, pre, g), tc_wgmma_local_inv(ctx, pre, g),
        hopper_s1_desc_pc(ctx, pre.threads[t].pc),
    ensures
        hopper_step_env(ctx).step_single(pre, post, t),
        forall|p2: CtaState| #[trigger] hopper_step_env(ctx).step_single(pre, p2, t) ==> p2 == post,
        tc_cta_inv(ctx, post, g),
        tc_wgmma_local_inv(ctx, post, g),
{
    lemma_hopper_pcs_order(ctx);
    lemma_hopper_regs_disjoint(ctx);
    let pf = s1_fence_pc(ctx);
    let pc = pre.threads[t].pc as int;
    let post = if pc < pf {
        lemma_s1_desc_build_dk(ctx, pre, g, t)
    } else if pc <= pf + 3 {
        lemma_s1_desc_add_u64(ctx, pre, g, t, 0, 1)
    } else if pc <= pf + 6 {
        lemma_s1_desc_add_u64(ctx, pre, g, t, 0, 2)
    } else if pc <= pf + 9 {
        lemma_s1_desc_add_u64(ctx, pre, g, t, 0, 3)
    } else if pc <= pf + 13 {
        lemma_s1_desc_add_u64(ctx, pre, g, t, 1, 1)
    } else if pc <= pf + 16 {
        lemma_s1_desc_add_u64(ctx, pre, g, t, 1, 2)
    } else {
        lemma_s1_desc_add_u64(ctx, pre, g, t, 1, 3)
    };
    assert(cta_state_shapes(pre, ctx.n_threads())
        && (ctx.plan.lp.lsc@[15].id as int) < pre.threads[t].r.len()
        && (ctx.plan.lp.lsc@[14].id as int) < pre.threads[t].r.len()
        && (ctx.plan.lp.lsc@[2].id as int) < pre.threads[t].r.len()) by {
        reveal(tc_inv_shapes);
        touch(pre.threads[t]);
    }
    super::cta_wgmma_wg_util::lemma_hopper_past_bar0(ctx, pre, g, t);
    lemma_hopper_pure_preserves_cta_inv(ctx, pre, post, g, t);
    assert(tc_wgmma_local_inv(ctx, post, g)) by {
        reveal(tc_wgmma_local_inv);
        lemma_s1_desc_global_vt(ctx, pre, post, g, t);
        assert forall|wg: int| 0 <= wg < ctx.geo().n_wgs as int implies #[trigger] tc_hopper_wg_ok(ctx, post, g, wg) by {
            lemma_s1_desc_wg_ok(ctx, pre, post, g, t, wg);
        }
    }
    post
}

} // verus!
