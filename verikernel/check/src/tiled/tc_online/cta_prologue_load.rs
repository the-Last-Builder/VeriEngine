//! Static load-block layout and the symbolic register state used by the leader.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_prologue_aux::*;
use super::cta_prologue_inv::*;
use super::cta_sym_aux::*;
use super::plan_extract::*;
use super::plan_pat::*;
use super::plan_prologue::*;
use super::plan_sym::*;
use super::plan_types::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::*;
use vstd::prelude::*;

verus! {

/// Recursive helper locating the unique KV prologue prefetch slot containing `pc`.
pub(super) proof fn lemma_find_kv_pref_slot(ctx: TcCtaCtx, pc: int, k: int) -> (s: int)
    requires
        ctx.wf(),
        0 <= k < (ctx.geo().stages as int) - 1,
        ctx.pm.kv_pref_pcs@.len() == (ctx.geo().stages - 1) as nat && ctx.pm.kv_pref_ends@.len()
            == (ctx.geo().stages - 1) as nat,
        ctx.pm.kv_pref_pcs@[k] as int <= pc <= ctx.pm.kv_pref_ends@[(ctx.geo().stages
            - 2) as int] as int,
        forall|j: int|
            0 <= j < (ctx.geo().stages as int) - 2 ==> (#[trigger] ctx.pm.kv_pref_pcs@[j
                + 1]) as int == (ctx.pm.kv_pref_ends@[j] as int) + 1,
        forall|j: int| 0 <= j < k ==> (#[trigger] ctx.pm.kv_pref_ends@[j] as int) < pc,
    ensures
        k <= s < (ctx.geo().stages as int) - 1,
        ctx.pm.kv_pref_pcs@[s] as int <= pc <= ctx.pm.kv_pref_ends@[s] as int,
        forall|j: int| 0 <= j < s ==> (#[trigger] ctx.pm.kv_pref_ends@[j] as int) < pc,
    decreases ((ctx.geo().stages as int) - 1) - k,
{
    if pc <= ctx.pm.kv_pref_ends@[k] as int {
        k
    } else {
        lemma_find_kv_pref_slot(ctx, pc, k + 1)
    }
}

/// `tc_sym_run_spec` preserves `TcSymPred::IsLeader` (only `SetpU32(..., TidX, 0)` writes `p`).
pub(super) proof fn lemma_sym_run_preserves_leader(
    geo: TcGeo,
    lines: Seq<FlatPtxLine>,
    pc: int,
    end: int,
    sf: TcSymView,
    is_leader: Pred,
)
    requires
        tc_sym_run_spec(geo, lines, pc, end, sf) is Some,
        sym_p_eq(sf, is_leader, TcSymPred::IsLeader),
    ensures
        sym_p_eq(tc_sym_run_spec(geo, lines, pc, end, sf)->Some_0, is_leader, TcSymPred::IsLeader),
    decreases end - pc,
{
    if pc < end {
        let sf2 = tc_sym_step_spec(geo, sf, lines[pc]->Inst_inst)->Some_0;
        assert(sym_p_eq(sf2, is_leader, TcSymPred::IsLeader));
        lemma_sym_run_preserves_leader(geo, lines, pc + 1, end, sf2, is_leader);
    }
}

/// Extract load-block plan facts from `tc_prologue_valid` (single reveal).
pub proof fn lemma_load_block_plan(ctx: TcCtaCtx)
    requires
        ctx.wf(),
    ensures
        if_block_bounds(
            ctx.lines(),
            ctx.pm.load_if_pc as int,
            ctx.pm.q_wait_pc as int - 1,
            ctx.plan.regs.is_leader,
        ),
        q_tma_loads_valid(
            ctx.lines(),
            ctx.geo(),
            &ctx.plan.regs,
            &ctx.pm,
            ctx.pm.load_if_pc as int + 1,
            ctx.pm.q_load_end_pc as int,
        ),
        ctx.lines()[ctx.pm.q_load_end_pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::AddU32 {
                dst_r: ctx.pm.kv_ring_p_r,
                lhs_r: ctx.plan.regs.arena_base,
                rhs_u32: U32Operand::Imm { val: ctx.geo().kv_ring_off },
            },
        }),
        mbar_wait_loop_at(
            ctx.lines(),
            ctx.pm.q_wait_pc as int,
            MbarTarget::StaticRegion { region_id: ctx.geo().q_bar_region },
            ParityOperand::Imm { val: 0 },
            ctx.pm.top_p,
        ),
        ctx.pm.kv_pref_pcs@.len() == (ctx.geo().stages - 1) as nat && ctx.pm.kv_pref_ends@.len()
            == (ctx.geo().stages - 1) as nat,
        ctx.pm.kv_pref_pcs@[0] as int == ctx.pm.q_load_end_pc as int + 1,
        ctx.pm.kv_pref_ends@[(ctx.geo().stages - 2) as int] as int + 1 == ctx.pm.q_wait_pc as int
            - 1,
        forall|s: int|
            0 <= s < (ctx.geo().stages as int) - 1 ==> kv_pref_slot_valid(
                ctx.lines(),
                ctx.geo(),
                &ctx.plan.regs,
                &ctx.pm,
                s as u32,
                (#[trigger] ctx.pm.kv_pref_pcs@[s]) as int,
                ctx.pm.kv_pref_ends@[s] as int,
            ) && (s + 1 < (ctx.geo().stages as int) - 1 ==> ctx.pm.kv_pref_pcs@[s + 1] as int
                == ctx.pm.kv_pref_ends@[s] as int + 1),
        !persist_r_ids(&ctx.plan.regs).contains(ctx.pm.kv_ring_p_r.id) && (
        ctx.pm.kv_ring_p_r.id as int) < ctx.p.reg_r_count as int,
        ctx.geo().n_wgs == 2 ==> !persist_r_ids(&ctx.plan.regs).contains(ctx.pm.q_row_r.id) && (
        ctx.pm.q_row_r.id as int) < ctx.p.reg_r_count as int && ctx.pm.q_row_r.id
            != ctx.pm.q_dst_r.id,
        (ctx.geo().n_wgs == 2 || ctx.geo().d_halves == 2) ==> !persist_r_ids(
            &ctx.plan.regs,
        ).contains(ctx.pm.q_dst_r.id) && (ctx.pm.q_dst_r.id as int) < ctx.p.reg_r_count as int,
        ctx.pm.top_p.id != ctx.plan.regs.is_leader.id && (ctx.pm.top_p.id as int)
            < ctx.p.reg_p_count as int,
        ({
            let sf2 = tc_prologue_sf_at(ctx, ctx.pm.load_if_pc as nat)->Some_0;
            let regs = &ctx.plan.regs;
            let geo = ctx.geo();
            &&& tc_prologue_sf_at(ctx, ctx.pm.load_if_pc as nat) is Some
            &&& sym_p_eq(sf2, regs.is_leader, TcSymPred::IsLeader)
            &&& sym_rd_eq(sf2, ctx.pm.desc_q, TcSymU64::TensorMapParam { param_id: geo.q_param_id })
            &&& sym_rd_eq(sf2, regs.desc_k, TcSymU64::TensorMapParam { param_id: geo.k_param_id })
            &&& sym_rd_eq(sf2, regs.desc_v, TcSymU64::TensorMapParam { param_id: geo.v_param_id })
            &&& sym_r_eq(
                sf2,
                regs.arena_base,
                TcSymU32::SmemOff { region: geo.arena_region, off: 0 },
            )
            &&& sym_r_eq(sf2, regs.full_base, TcSymU32::SmemOff { region: geo.full_region, off: 0 })
            &&& sym_r_eq(
                sf2,
                regs.empty_base,
                TcSymU32::SmemOff { region: geo.empty_region, off: 0 },
            )
            &&& sym_r_eq(sf2, regs.d0, TcSymU32::Const { val: 0 })
            &&& (geo.d_halves == 2 ==> regs.d64 is Some && sym_r_eq(
                sf2,
                regs.d64->Some_0,
                TcSymU32::Const { val: 64 },
            ))
            &&& sym_r_eq(sf2, regs.q_cta_row0, TcSymU32::QCtaRow0)
            &&& sym_r_eq(sf2, regs.head, TcSymU32::Head)
            &&& sym_r_eq(sf2, regs.batch, TcSymU32::Batch)
            &&& sym_r_eq(
                sf2,
                regs.kv_head,
                if geo.g_shift == 0 {
                    TcSymU32::Head
                } else {
                    TcSymU32::KvHead
                },
            )
            &&& sym_r_eq(sf2, regs.kv_limit, TcSymU32::KvLimit)
        }),
{
    lemma_prologue_geo_facts(ctx);
    lemma_prologue_pc_order(ctx);
    lemma_plan_extract_prologue(ctx);
    reveal(tc_prologue_valid);
    reveal(tc_prologue_sf_at);
    let sf1 = tc_prologue_sf_at(ctx, ctx.pm.init_if_pc as nat)->Some_0;
    let sf1k0 = tc_sym_retain_persist(ctx.geo(), &ctx.plan.regs, sf1);
    let sf1k = TcSymView {
        rd: sf1k0.rd.update(ctx.pm.desc_q.id as int, sf1.rd[ctx.pm.desc_q.id as int]),
        ..sf1k0
    };
    assert(sym_p_eq(sf1k, ctx.plan.regs.is_leader, TcSymPred::IsLeader)) by {
        reveal(tc_sym_retain_persist);
    }
    lemma_sym_run_preserves_leader(
        ctx.geo(),
        ctx.lines(),
        (ctx.pm.bar0_pc + 1) as int,
        ctx.pm.load_if_pc as int,
        sf1k,
        ctx.plan.regs.is_leader,
    );
}

/// The symbolic interpreter only updates existing register entries.
proof fn lemma_run_lengths(geo: TcGeo, lines: Seq<FlatPtxLine>, pc: int, end: int, sf: TcSymView)
    requires
        tc_sym_run_spec(geo, lines, pc, end, sf) is Some,
    ensures
        tc_sym_run_spec(geo, lines, pc, end, sf)->Some_0.r.len() == sf.r.len(),
        tc_sym_run_spec(geo, lines, pc, end, sf)->Some_0.p.len() == sf.p.len(),
    decreases end - pc,
{
    if pc < end {
        let next = tc_sym_step_spec(geo, sf, lines[pc]->Inst_inst)->Some_0;
        lemma_run_lengths(geo, lines, pc + 1, end, next);
    }
}

pub(super) proof fn lemma_load_lengths(ctx: TcCtaCtx)
    requires
        ctx.wf(),
        tc_prologue_sf_at(ctx, ctx.pm.load_if_pc as nat) is Some,
    ensures
        tc_prologue_sf_at(ctx, ctx.pm.load_if_pc as nat)->Some_0.r.len() == ctx.p.reg_r_count,
        tc_prologue_sf_at(ctx, ctx.pm.load_if_pc as nat)->Some_0.p.len() == ctx.p.reg_p_count,
{
    lemma_prologue_pc_order(ctx);
    reveal(tc_prologue_sf_at);
    let sf0 = TcSymView {
        r: Seq::new(ctx.p.reg_r_count as nat, |_: int| TcSymU32::Unknown),
        rd: Seq::new(ctx.p.reg_rd_count as nat, |_: int| TcSymU64::Unknown),
        p: Seq::new(ctx.p.reg_p_count as nat, |_: int| TcSymPred::Unknown),
        f: Seq::new(ctx.p.reg_f_count as nat, |_: int| TcSymF32::Unknown),
    };
    lemma_run_lengths(ctx.geo(), ctx.lines(), 0, ctx.pm.init_if_pc as int, sf0);
    let sf1 = tc_prologue_sf_at(ctx, ctx.pm.init_if_pc as nat)->Some_0;
    let kept = tc_sym_retain_persist(ctx.geo(), &ctx.plan.regs, sf1);
    let sf1k = TcSymView {
        rd: kept.rd.update(ctx.pm.desc_q.id as int, sf1.rd[ctx.pm.desc_q.id as int]),
        ..kept
    };
    reveal(tc_sym_retain_persist);
    lemma_run_lengths(
        ctx.geo(),
        ctx.lines(),
        ctx.pm.bar0_pc as int + 1,
        ctx.pm.load_if_pc as int,
        sf1k,
    );
}

/// The Q issue instructions consist of scalar adds, loads and one arrival.
proof fn lemma_q_scope(ctx: TcCtaCtx, i: int)
    requires
        ctx.wf(),
        ctx.pm.load_if_pc < i < ctx.pm.q_load_end_pc,
        q_tma_loads_valid(
            ctx.lines(),
            ctx.geo(),
            &ctx.plan.regs,
            &ctx.pm,
            ctx.pm.load_if_pc as int + 1,
            ctx.pm.q_load_end_pc as int,
        ),
    ensures
        !line_in_scope(ctx.lines()[i], CollectiveScope::Block),
        !line_in_scope(ctx.lines()[i], CollectiveScope::Warp),
        !line_in_scope(ctx.lines()[i], CollectiveScope::Warpgroup),
{
    lemma_prologue_geo_facts(ctx);
    reveal(q_tma_loads_valid);
    let start = ctx.pm.load_if_pc as int + 1;
    let mid = start + (if ctx.geo().d_halves == 1 {
        1int
    } else {
        3int
    });
    if i < mid {
        assert(i == start || i == start + 1 || i == start + 2);
    } else if i != ctx.pm.q_load_end_pc as int - 1 {
        assert(ctx.geo().n_wgs == 2);
        assert(i == mid || i == mid + 1 || i == mid + 2 || i == mid + 3 || i == mid + 4);
    }
}

/// Load block body `load_if_pc + 1 .. q_wait_pc - 1` has no collective ops and ends with a `Label`.
#[verifier::rlimit(18)]
pub proof fn lemma_load_block_non_collective(ctx: TcCtaCtx)
    requires
        ctx.wf(),
    ensures
        !(ctx.lines()[ctx.pm.q_wait_pc as int - 2] is Branch),
        forall|i: int|
            (ctx.pm.load_if_pc as int) < i && i < (ctx.pm.q_wait_pc as int - 1) ==> !line_in_scope(
                #[trigger] ctx.lines()[i],
                CollectiveScope::Block,
            ) && !line_in_scope(ctx.lines()[i], CollectiveScope::Warp) && !line_in_scope(
                ctx.lines()[i],
                CollectiveScope::Warpgroup,
            ),
        forall|s: int|
            0 <= s < (ctx.geo().stages as int) - 1 ==> !(ctx.lines()[ctx.pm.kv_pref_ends@[s] as int
                - 1] is Branch),
{
    lemma_prologue_geo_facts(ctx);
    lemma_prologue_pc_order(ctx);
    lemma_load_block_plan(ctx);
    let pref = (ctx.geo().stages as int) - 1;
    let pm = &ctx.pm;
    assert forall|j: int| 0 <= j < pref - 1 implies (#[trigger] pm.kv_pref_pcs@[j + 1]) as int
        == pm.kv_pref_ends@[j] as int + 1 by {
        assert(kv_pref_slot_valid(
            ctx.lines(),
            ctx.geo(),
            &ctx.plan.regs,
            pm,
            j as u32,
            pm.kv_pref_pcs@[j] as int,
            pm.kv_pref_ends@[j] as int,
        ));
    }
    assert forall|s: int| 0 <= s < pref implies !(ctx.lines()[pm.kv_pref_ends@[s] as int
        - 1] is Branch) by {
        super::cta_prologue_prefetch::lemma_prefetch_scope(ctx, s);
    }
    assert forall|i: int|
        (pm.load_if_pc as int) < i && i < (pm.q_wait_pc as int - 1) implies !line_in_scope(
        #[trigger] ctx.lines()[i],
        CollectiveScope::Block,
    ) && !line_in_scope(ctx.lines()[i], CollectiveScope::Warp) && !line_in_scope(
        ctx.lines()[i],
        CollectiveScope::Warpgroup,
    ) by {
        if i < pm.q_load_end_pc as int {
            lemma_q_scope(ctx, i);
        } else if i > pm.q_load_end_pc as int {
            let s = lemma_find_kv_pref_slot(ctx, i, 0);
            super::cta_prologue_prefetch::lemma_prefetch_scope(ctx, s);
        }
    }
    super::cta_prologue_prefetch::lemma_prefetch_scope(ctx, pref - 1);
}

/// Extract concrete leader register values inside `load_if_pc + 1 .. q_wait_pc - 1`.
#[verifier::rlimit(30)]
pub proof fn lemma_load_leader_regs(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost)
    requires
        ctx.wf(),
        tc_inv_shapes(ctx, pre, g) && tc_inv_threads(ctx, pre, g),
        pre.threads.len() == ctx.n_threads() && ctx.n_threads() > 0,
        ctx.pm.load_if_pc as nat <= pre.threads[0].pc < (ctx.pm.q_wait_pc - 1) as nat,
    ensures
        ({
            let th = pre.threads[0];
            let regs = &ctx.plan.regs;
            let geo = ctx.geo();
            &&& g.th.len() == ctx.n_threads() && g.th[0].iter == 0
            &&& spec_current_p(th, regs.is_leader) == Ok(true)
            &&& spec_current_rd(th, ctx.pm.desc_q) == Ok(
                ctx.members()[0].params_u64[geo.q_param_id] as int,
            )
            &&& spec_current_rd(th, regs.desc_k) == Ok(
                ctx.members()[0].params_u64[geo.k_param_id] as int,
            )
            &&& spec_current_rd(th, regs.desc_v) == Ok(
                ctx.members()[0].params_u64[geo.v_param_id] as int,
            )
            &&& spec_current_r(th, regs.arena_base) == Ok(ctx.arena_base())
            &&& spec_current_r(th, regs.full_base) == Ok(ctx.full_bar_addr(0))
            &&& spec_current_r(th, regs.empty_base) == Ok(ctx.empty_bar_addr(0))
            &&& spec_current_r(th, regs.d0) == Ok(0)
            &&& (geo.d_halves == 2 ==> regs.d64 is Some && spec_current_r(th, regs.d64->Some_0)
                == Ok(64))
            &&& spec_current_r(th, regs.q_cta_row0) == Ok(ctx.q_cta_row0())
            &&& spec_current_r(th, regs.head) == Ok(ctx.cta_head())
            &&& spec_current_r(th, regs.batch) == Ok(ctx.cta_batch())
            &&& spec_current_r(th, regs.kv_head) == Ok(ctx.kv_head())
            &&& spec_current_r(th, regs.kv_limit) == Ok(ctx.kv_limit())
        }),
{
    hide(tc_th_persist_ok);
    hide(tc_th_loop_ok);
    hide(tc_th_epi_ok);
    lemma_prologue_geo_facts(ctx);
    lemma_prologue_pc_order(ctx);
    lemma_load_block_plan(ctx);
    lemma_prologue_sf_at_load(ctx);
    lemma_cta_ctx_coords(ctx);
    lemma_cta_regions_valid(ctx);
    if ctx.geo().g_shift == 0 {
        vstd::arithmetic::power2::lemma2_to64();
        assert(ctx.geo().per_group == 1);
    }
    assert(cta_state_shapes(pre, ctx.n_threads()) && g.th.len() == ctx.n_threads()
        && spec_state_reg_counts_match(pre.threads[0], &ctx.p)) by {
        reveal(tc_inv_shapes);
    }
    assert(tc_th_prologue_ok(ctx, pre, g, 0)) by {
        reveal(tc_inv_threads);
        assert(pre.threads[0].pc < ctx.plan.pcs.loop_hdr_pc as nat);
    }
    let sf = tc_prologue_sf_at(ctx, pre.threads[0].pc)->Some_0;
    let sf2 = tc_prologue_sf_at(ctx, ctx.pm.load_if_pc as nat)->Some_0;
    let regs = &ctx.plan.regs;
    assert(sf.r.len() == pre.threads[0].r.len() && sf.rd.len() == pre.threads[0].rd.len()
        && sf.p.len() == pre.threads[0].p.len()) by {
        reveal(tc_sym_agrees);
    }
    assert(sf2.r.len() == sf.r.len() && sf2.rd.len() == sf.rd.len() && sf2.p.len() == sf.p.len()
        && sf.p[regs.is_leader.id as int] == sf2.p[regs.is_leader.id as int]
        && sf.rd[ctx.pm.desc_q.id as int] == sf2.rd[ctx.pm.desc_q.id as int]
        && sf.rd[regs.desc_k.id as int] == sf2.rd[regs.desc_k.id as int]
        && sf.rd[regs.desc_v.id as int] == sf2.rd[regs.desc_v.id as int]
        && sf.r[regs.arena_base.id as int] == sf2.r[regs.arena_base.id as int]
        && sf.r[regs.full_base.id as int] == sf2.r[regs.full_base.id as int]
        && sf.r[regs.empty_base.id as int] == sf2.r[regs.empty_base.id as int]
        && sf.r[regs.d0.id as int] == sf2.r[regs.d0.id as int] && (ctx.geo().d_halves == 2
        ==> sf.r[regs.d64->Some_0.id as int] == sf2.r[regs.d64->Some_0.id as int])
        && sf.r[regs.q_cta_row0.id as int] == sf2.r[regs.q_cta_row0.id as int]
        && sf.r[regs.head.id as int] == sf2.r[regs.head.id as int] && sf.r[regs.batch.id as int]
        == sf2.r[regs.batch.id as int] && sf.r[regs.kv_head.id as int]
        == sf2.r[regs.kv_head.id as int] && sf.r[regs.kv_limit.id as int]
        == sf2.r[regs.kv_limit.id as int]) by {
        reveal(tc_sym_retain_persist);
    }
    lemma_sym_get_leader(ctx, 0, sf, pre.threads[0], pre.ideal_regs[0], regs.is_leader);
    let _ = lemma_sym_get_rd(ctx, 0, sf, pre.threads[0], pre.ideal_regs[0], ctx.pm.desc_q);
    let _ = lemma_sym_get_rd(ctx, 0, sf, pre.threads[0], pre.ideal_regs[0], regs.desc_k);
    let _ = lemma_sym_get_rd(ctx, 0, sf, pre.threads[0], pre.ideal_regs[0], regs.desc_v);
    let _ = lemma_sym_get_r(ctx, 0, sf, pre.threads[0], pre.ideal_regs[0], regs.arena_base);
    let _ = lemma_sym_get_r(ctx, 0, sf, pre.threads[0], pre.ideal_regs[0], regs.full_base);
    let _ = lemma_sym_get_r(ctx, 0, sf, pre.threads[0], pre.ideal_regs[0], regs.empty_base);
    let _ = lemma_sym_get_r(ctx, 0, sf, pre.threads[0], pre.ideal_regs[0], regs.d0);
    if ctx.geo().d_halves == 2 {
        let _ = lemma_sym_get_r(ctx, 0, sf, pre.threads[0], pre.ideal_regs[0], regs.d64->Some_0);
    }
    let _ = lemma_sym_get_r(ctx, 0, sf, pre.threads[0], pre.ideal_regs[0], regs.q_cta_row0);
    let _ = lemma_sym_get_r(ctx, 0, sf, pre.threads[0], pre.ideal_regs[0], regs.head);
    let _ = lemma_sym_get_r(ctx, 0, sf, pre.threads[0], pre.ideal_regs[0], regs.batch);
    let _ = lemma_sym_get_r(ctx, 0, sf, pre.threads[0], pre.ideal_regs[0], regs.kv_head);
    let _ = lemma_sym_get_r(ctx, 0, sf, pre.threads[0], pre.ideal_regs[0], regs.kv_limit);
}

pub(super) proof fn lemma_q_arrival_scratch(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
)
    requires
        ctx.wf(),
        tc_prologue_scratch_inv(ctx, pre, g),
        pre.threads[0].pc + 1 == ctx.pm.q_load_end_pc,
        post.threads[0] == spec_with_pc(pre.threads[0], pre.threads[0].pc + 1),
        g2.th == g.th,
        g2.vt == g.vt,
        g2.slots == g.slots,
        g2.q_phase is Ready || g2.q_phase == (TcQPhase::Filling {
            issued: (ctx.geo().n_wgs * ctx.geo().d_halves) as nat,
            expect_done: true,
        }),
    ensures
        tc_prologue_scratch_inv(ctx, post, g2),
{
    lemma_prologue_pc_order(ctx);
    lemma_prologue_geo_facts(ctx);
    super::cta_prologue_slot::lemma_q_arrival_plan(ctx);
    reveal(tc_prologue_scratch_inv);
}

} // verus!
