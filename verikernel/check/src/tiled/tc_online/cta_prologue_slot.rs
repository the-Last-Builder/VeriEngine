//! Local scratch conditions and progress of one prefetch block.
use super::cta_ctx::*;
use super::cta_exec_ctrl::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_prologue_aux::*;
use super::cta_prologue_inv::*;
use super::cta_prologue_prefetch::*;
use super::plan_pat::*;
use super::plan_prologue::*;
use super::plan_types::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

pub(super) proof fn lemma_issue_thread(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost)
    requires
        ctx.wf(),
        tc_inv_threads(ctx, pre, g),
        ctx.pm.load_if_pc < pre.threads[0].pc < ctx.pm.q_wait_pc,
    ensures
        !g.th[0].q_waited,
        !(g.q_phase is Uninit),
        g.th[0].iter == 0,
{
    hide(tc_th_persist_ok);
    hide(tc_th_loop_ok);
    hide(tc_th_epi_ok);
    lemma_prologue_pc_order(ctx);
    lemma_prologue_geo_facts(ctx);
    reveal(tc_inv_threads);
    assert(pre.threads[0].pc < ctx.plan.pcs.loop_hdr_pc);
    assert(tc_th_prologue_ok(ctx, pre, g, 0));
}

pub(super) open spec fn tc_prefetch_slot(
    ctx: TcCtaCtx,
    st: CtaState,
    g: TcCtaGhost,
    s: int,
) -> bool {
    let pm = &ctx.pm;
    let geo = ctx.geo();
    let th0 = st.threads[0];
    let pc0 = th0.pc as int;
    let spc = pm.kv_pref_pcs@[s] as int;
    let epc = pm.kv_pref_ends@[s] as int;
    let p_k = if s == 0 {
        spc + 7
    } else {
        spc + 8
    };
    let p_a = p_k + 3;
    &&& (pc0 <= p_k + 1 ==> g.slots[s] == (TcSlotPhase::Empty { ep: 0 }))
    &&& (p_k + 1 < pc0 < epc ==> g.slots[s] == (TcSlotPhase::Filling {
        ep: 0,
        iter: s as nat,
        issued: tc_kv_pref_issued_at(geo, s, spc, pc0),
        expect_done: false,
    }))
    &&& (pc0 >= epc ==> if (s as nat) < ctx.num_iters() {
        g.slots[s] == (TcSlotPhase::Filling {
            ep: 0,
            iter: s as nat,
            issued: (2 * geo.d_halves) as nat,
            expect_done: true,
        }) || (g.slots[s] is Readable && g.slots[s]->Readable_ep == 0 && g.slots[s]->Readable_iter
            == s as nat)
    } else {
        g.slots[s] == (TcSlotPhase::Empty { ep: 0 })
    })
    &&& (spc < pc0 < epc ==> {
        &&& spec_current_r(th0, pm.pref_j_r) == Ok(s * (geo.bc as int))
        &&& (pc0 == spc + 2 ==> spec_current_p(th0, pm.top_p) == Ok(
            s * (geo.bc as int) < ctx.kv_limit(),
        ))
        &&& (pc0 >= spc + 3 ==> s * (geo.bc as int) < ctx.kv_limit())
        &&& (pc0 == spc + 4 ==> spec_current_r(th0, pm.pref_s_r) == Ok(s))
        &&& (pc0 == spc + 5 || pc0 == spc + 6 ==> spec_current_r(th0, pm.pref_f_r) == Ok(s * 8))
        &&& (pc0 >= spc + 7 ==> spec_current_r(th0, pm.pref_f_r) == Ok(ctx.full_bar_addr(s as nat)))
        &&& (s > 0 && pc0 >= spc + 8 ==> spec_current_r(th0, pm.pref_k_r) == Ok(
            ctx.k_slot_addr(s as nat, 0),
        ))
        &&& (pc0 > p_k ==> spec_current_r(th0, pm.pref_v_r) == Ok(ctx.v_slot_addr(s as nat, 0)))
        &&& (geo.d_halves == 2 && pc0 == p_a + 1 ==> spec_current_r(th0, pm.pref_h1_r) == Ok(
            ctx.k_slot_addr(s as nat, 1),
        ))
        &&& (geo.d_halves == 2 && pc0 == p_a + 3 ==> spec_current_r(th0, pm.pref_h1_r) == Ok(
            ctx.v_slot_addr(s as nat, 1),
        ))
    })
}

pub(super) proof fn lemma_prefetch_input(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost, s: int)
    requires
        ctx.wf(),
        tc_prologue_scratch_inv(ctx, pre, g),
        g.th[0].iter == 0,
        ctx.pm.q_load_end_pc < pre.threads[0].pc < ctx.pm.q_wait_pc,
        0 <= s < ctx.geo().stages - 1,
    ensures
        tc_prefetch_slot(ctx, pre, g, s),
        !(g.q_phase is Uninit) && !(g.q_phase is ReusedForO),
        spec_current_r(pre.threads[0], ctx.pm.kv_ring_p_r) == Ok(
            ctx.arena_base() + (ctx.geo().kv_ring_off as int),
        ),
{
    lemma_prologue_pc_order(ctx);
    reveal(tc_prologue_scratch_inv);
}

pub(super) proof fn lemma_prefetch_scratch(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
    s: int,
)
    requires
        ctx.wf(),
        tc_prologue_scratch_inv(ctx, pre, g),
        g.th[0].iter == 0 && g2.th[0].iter == 0,
        0 <= s < ctx.geo().stages - 1,
        ctx.pm.kv_pref_pcs@[s] <= pre.threads[0].pc <= ctx.pm.kv_pref_ends@[s],
        pre.threads[0].pc < post.threads[0].pc <= ctx.pm.kv_pref_ends@[s] + 1,
        spec_current_r(post.threads[0], ctx.pm.kv_ring_p_r) == Ok(
            ctx.arena_base() + (ctx.geo().kv_ring_off as int),
        ),
        g2.vt == g.vt && g2.q_phase == g.q_phase,
        forall|j: int|
            0 <= j < ctx.geo().stages && j != s ==> (#[trigger] g2.slots[j]) == g.slots[j],
        tc_prefetch_slot(ctx, post, g2, s),
    ensures
        tc_prologue_scratch_inv(ctx, post, g2),
{
    lemma_prologue_pc_order(ctx);
    lemma_prefetch_layout(ctx);
    lemma_prefetch_inst(ctx, s);
    let pm = &ctx.pm;
    assert(pm.q_load_end_pc < pre.threads[0].pc < post.threads[0].pc < pm.q_wait_pc);
    reveal(tc_prologue_scratch_inv);
    assert forall|j: int|
        #![trigger pm.kv_pref_pcs@[j]]
        0 <= j < ctx.geo().stages - 1 implies tc_prefetch_slot(ctx, post, g2, j) by {
        if j != s {
            assert(g2.slots[j] == g.slots[j]);
            assert(tc_prefetch_slot(ctx, pre, g, j));
            if j < s {
                lemma_prefetch_inst(ctx, j);
                assert(pm.kv_pref_ends@[j] < pm.kv_pref_pcs@[s]);
            } else {
                assert(pm.kv_pref_ends@[s] < pm.kv_pref_pcs@[j]);
            }
        }
    }
    assert(g2.slots[ctx.geo().stages as int - 1] == g.slots[ctx.geo().stages as int - 1]);
}

/// A scalar address update preserves the CTA and the persistent registers.
pub(super) proof fn lemma_address_frame(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    dst: Reg32,
    val: int,
)
    requires
        ctx.wf(),
        tc_cta_inv(ctx, pre, g),
        pre.threads.len() == ctx.n_threads() && ctx.n_threads() > 0,
        ctx.pm.load_if_pc < pre.threads[0].pc < ctx.pm.q_wait_pc - 1,
        0 <= val < 4294967296,
        dst.id < ctx.p.reg_r_count,
        !persist_r_ids(&ctx.plan.regs).contains(dst.id),
        cta_nonbranch_frame(pre, post, 0),
        post.ideal_regs[0] == pre.ideal_regs[0],
        post.threads[0] == spec_with_pc(
            spec_set_r(pre.threads[0], dst.id, val),
            pre.threads[0].pc + 1,
        ),
    ensures
        tc_cta_inv(ctx, post, g),
{
    hide(persist_r_ids);
    hide(tc_bar_epoch_of);
    hide(tc_hist_of);
    hide(tc_th_persist_ok);
    hide(tc_th_loop_ok);
    hide(tc_th_epi_ok);
    lemma_prologue_geo_facts(ctx);
    lemma_prologue_pc_order(ctx);
    let geo = ctx.geo();
    assert(cta_state_shapes(pre, ctx.n_threads()) && g.th.len() == ctx.n_threads() && g.slots.len()
        == geo.stages as nat && spec_state_well_formed(pre.threads[0])
        && spec_state_reg_counts_match(pre.threads[0], &ctx.p) && g.th[0].s1_dots.len()
        == geo.s_reg_count() && g.th[0].s_scaled.len() == geo.s_reg_count() && g.th[0].p_f32.len()
        == geo.s_reg_count() && g.th[0].p_bf16.len() == geo.s_reg_count() && g.th[0].o_acc.len()
        == geo.o_reg_count() && g.th[0].o_tile.len() == geo.o_reg_count()
        && g.th[0].o_norm_f32.len() == geo.o_reg_count() && g.th[0].o_out_bf16.len()
        == geo.o_reg_count()) by {
        reveal(tc_inv_shapes);
    }
    assert(tc_th_prologue_ok(ctx, pre, g, 0)) by {
        reveal(tc_inv_threads);
        assert(pre.threads[0].pc < ctx.plan.pcs.loop_hdr_pc);
    }
    lemma_prologue_single_frame(ctx, pre, post, g, g, 0);
    assert forall|id: u32|
        persist_r_ids(&ctx.plan.regs).contains(id) && (id as int)
            < pre.threads[0].r.len() implies post.threads[0].r[id as int]
        == pre.threads[0].r[id as int] by {
        assert(id != dst.id);
    }
    super::cta_prologue_q::lemma_load_threads_preserve(ctx, pre, post, g, g, 0);
}

pub(super) open spec fn tc_q_address_step(ctx: TcCtaCtx, pc: int) -> bool {
    let p0 = ctx.pm.load_if_pc as int + 1;
    let geo = ctx.geo();
    let p1 = p0 + (if geo.d_halves == 1 {
        1int
    } else {
        3int
    });
    pc == ctx.pm.q_load_end_pc as int || (geo.d_halves == 2 && pc == p0 + 1) || (geo.n_wgs == 2 && (
    pc == p1 || pc == p1 + 1 || (geo.d_halves == 2 && pc == p1 + 3)))
}

pub(super) open spec fn tc_q_address(ctx: TcCtaCtx, pc: int) -> (Reg32, int) {
    let geo = ctx.geo();
    let pm = &ctx.pm;
    let p0 = pm.load_if_pc as int + 1;
    let p1 = p0 + (if geo.d_halves == 1 {
        1int
    } else {
        3int
    });
    if pc == pm.q_load_end_pc as int {
        (pm.kv_ring_p_r, ctx.arena_base() + geo.kv_ring_off)
    } else if geo.d_halves == 2 && pc == p0 + 1 {
        (pm.q_dst_r, ctx.q_tile_addr(0, 1))
    } else if pc == p1 {
        (pm.q_row_r, ctx.q_cta_row0() + 64)
    } else if pc == p1 + 1 {
        (pm.q_dst_r, ctx.q_tile_addr(1, 0))
    } else {
        (pm.q_dst_r, ctx.q_tile_addr(1, 1))
    }
}

/// Resolve the selected scalar instruction using only its two possible source registers.
pub(super) proof fn lemma_q_address_plan(ctx: TcCtaCtx, th: ThreadState)
    requires
        ctx.wf(),
        ctx.pm.load_if_pc < th.pc <= ctx.pm.q_load_end_pc,
        tc_q_address_step(ctx, th.pc as int),
        spec_current_r(th, ctx.plan.regs.arena_base) == Ok(ctx.arena_base()),
        spec_current_r(th, ctx.plan.regs.q_cta_row0) == Ok(ctx.q_cta_row0()),
    ensures
        ({
            let (dst, val) = tc_q_address(ctx, th.pc as int);
            let line = ctx.lines()[th.pc as int];
            &&& !persist_r_ids(&ctx.plan.regs).contains(dst.id) && dst.id < ctx.p.reg_r_count
            &&& 0 <= val < 4294967296
            &&& match line {
                FlatPtxLine::Inst { inst: KernelInst::AddU32 { dst_r, lhs_r, rhs_u32 } } => dst_r
                    == dst && spec_eval_add_u32(th, lhs_r, rhs_u32) == Ok(val % 4294967296),
                _ => false,
            }
        }),
        ctx.pm.q_row_r.id != ctx.pm.q_dst_r.id || ctx.geo().n_wgs != 2,
        ({
            let geo = ctx.geo();
            let start = ctx.pm.load_if_pc as int + 1;
            let mid = start + (if geo.d_halves == 1 {
                1int
            } else {
                3int
            });
            ctx.pm.q_load_end_pc as int == mid + (if geo.n_wgs == 1 {
                1int
            } else if geo.d_halves == 1 {
                4int
            } else {
                6int
            })
        }),
{
    hide(persist_r_ids);
    hide(tma_load_4d_at);
    lemma_prologue_geo_facts(ctx);
    super::cta_prologue_load::lemma_load_block_plan(ctx);
    super::cta_tma_tiles::lemma_geo_byte_sizes(ctx);
    lemma_cta_ctx_coords(ctx);
    lemma_cta_regions_valid(ctx);
    let geo = ctx.geo();
    let pc = th.pc as int;
    let (dst, val) = tc_q_address(ctx, pc);
    vstd::arithmetic::mul::lemma_mul_strictly_positive(geo.stages as int, geo.slot_stride as int);
    reveal(q_tma_loads_valid);
    assert(ctx.q_tile_addr(0, 1) == ctx.arena_base() + 8192);
    assert(ctx.q_tile_addr(1, 0) == ctx.arena_base() + geo.q_wg_bytes);
    assert(ctx.q_tile_addr(1, 1) == ctx.arena_base() + geo.q_wg_bytes + 8192);
    assert(0 <= val < 4294967296);
}

/// Extract the leader load at this PC and both adjacent issue counts.
pub(super) proof fn lemma_q_issue_plan(ctx: TcCtaCtx, pc: int) -> (tile: (int, int))
    requires
        ctx.wf(),
        ctx.pm.load_if_pc < pc <= ctx.pm.q_load_end_pc,
        !tc_q_address_step(ctx, pc),
        pc + 1 != ctx.pm.q_load_end_pc,
    ensures
        ({
            let geo = ctx.geo();
            let regs = &ctx.plan.regs;
            let pm = &ctx.pm;
            let (w, dh) = tile;
            let p0 = pm.load_if_pc as int + 1;
            let mid = p0 + (if geo.d_halves == 1 {
                1int
            } else {
                3int
            });
            let ord = w * (geo.d_halves as int) + dh;
            &&& 0 <= w < geo.n_wgs && 0 <= dh < geo.d_halves
            &&& pc + 1 < pm.q_load_end_pc
            &&& (ord == 0) == (pc == p0)
            &&& tc_q_load_issued_at(geo, pc - p0) == ord
            &&& tc_q_load_issued_at(geo, pc + 1 - p0) == ord + 1
            &&& (dh == 1 ==> regs.d64 is Some)
            &&& (w == 0 && dh == 1 ==> pc == p0 + 2)
            &&& (w == 1 ==> pc == mid + 2 + 2 * dh)
            &&& (geo.d_halves == 2 ==> pc + 1 != p0 + 2)
            &&& (geo.n_wgs == 2 ==> pc != mid && pc + 1 != mid + 2 && (geo.d_halves == 2 ==> pc + 1
                != mid + 4))
            &&& tma_load_4d_at(
                ctx.lines(),
                pc,
                geo.q_map_id,
                pm.desc_q,
                if ord == 0 {
                    regs.arena_base
                } else {
                    pm.q_dst_r
                },
                if dh == 0 {
                    regs.d0
                } else {
                    regs.d64->Some_0
                },
                if w == 0 {
                    regs.q_cta_row0
                } else {
                    pm.q_row_r
                },
                regs.head,
                regs.batch,
                MbarTarget::StaticRegion { region_id: geo.q_bar_region },
            )
        }),
{
    hide(tma_load_4d_at);
    lemma_prologue_geo_facts(ctx);
    super::cta_prologue_load::lemma_load_block_plan(ctx);
    reveal(q_tma_loads_valid);
    let geo = ctx.geo();
    let p0 = ctx.pm.load_if_pc as int + 1;
    let mid = p0 + (if geo.d_halves == 1 {
        1int
    } else {
        3int
    });
    if pc == p0 {
        (0int, 0int)
    } else if geo.d_halves == 2 && pc == p0 + 2 {
        (0int, 1int)
    } else if pc == mid + 2 {
        (1int, 0int)
    } else {
        (1int, 1int)
    }
}

pub(super) proof fn lemma_q_arrival_plan(ctx: TcCtaCtx)
    requires
        ctx.wf(),
    ensures
        ({
            let geo = ctx.geo();
            let pc = ctx.pm.q_load_end_pc as int - 1;
            let p0 = ctx.pm.load_if_pc as int + 1;
            &&& pc == p0 + tc_q_arrival_offset(geo)
            &&& p0 < pc < ctx.lines().len()
            &&& tc_q_load_issued_at(geo, pc - p0) == geo.n_wgs * geo.d_halves
            &&& ctx.lines()[pc] == (FlatPtxLine::Inst {
                inst: KernelInst::MbarrierArriveExpectTx {
                    target: MbarTarget::StaticRegion { region_id: geo.q_bar_region },
                    tx_bytes: geo.q_bytes,
                },
            })
        }),
{
    hide(tma_load_4d_at);
    hide(tc_q_load_issued_at);
    lemma_prologue_geo_facts(ctx);
    lemma_q_arrival_count(ctx.geo());
    assert(q_tma_loads_valid(
        ctx.lines(),
        ctx.geo(),
        &ctx.plan.regs,
        &ctx.pm,
        ctx.pm.load_if_pc as int + 1,
        ctx.pm.q_load_end_pc as int,
    )) by {
        lemma_plan_extract_prologue(ctx);
        reveal(tc_prologue_valid);
    }
    reveal(q_tma_loads_valid);
}

pub(super) proof fn lemma_prefetch_arrival_plan(ctx: TcCtaCtx, s: int)
    requires
        ctx.wf(),
        0 <= s < ctx.geo().stages - 1,
    ensures
        ({
            let geo = ctx.geo();
            let pc = ctx.pm.kv_pref_ends@[s] as int - 1;
            let spc = ctx.pm.kv_pref_pcs@[s] as int;
            &&& spc + 7 < pc < ctx.lines().len()
            &&& tc_kv_pref_issued_at(geo, s, spc, pc) == 2 * geo.d_halves
            &&& ctx.lines()[pc] == (FlatPtxLine::Inst {
                inst: KernelInst::MbarrierArriveExpectTx {
                    target: MbarTarget::AddrReg { addr: ctx.pm.pref_f_r },
                    tx_bytes: (2 * geo.kv_tile_bytes) as u32,
                },
            })
        }),
{
    hide(tma_load_4d_at);
    lemma_prologue_geo_facts(ctx);
    lemma_prefetch_inst(ctx, s);
    reveal(kv_pref_slot_valid);
}

} // verus!
