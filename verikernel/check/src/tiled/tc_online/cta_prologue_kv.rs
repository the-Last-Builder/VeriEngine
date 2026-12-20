//! Prologue KV-ring leader prefetch proofs (`q_load_end_pc + 1 .. q_wait_pc - 1`)
//! for `s in 0 .. stages - 1`, reusing `cta_tma_kv` and `cta_tma_tx`.
use super::cta_ctx::*;
use super::cta_drain_effect::*;
use super::cta_exec_ctrl::*;
use super::cta_inv::*;
use super::cta_inv_base::*;
use super::cta_inv_frame::*;
use super::cta_inv_th::*;
use super::cta_prologue_aux::*;
use super::cta_prologue_inv::*;
use super::cta_prologue_q::*;
use super::cta_sym_sound::*;
use super::cta_tma_exec::*;
use super::cta_tma_kv::*;
use super::cta_tma_tx::*;
use super::plan_pat::*;
use super::plan_prologue::*;
use super::plan_types::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::*;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

use super::cta_prologue_prefetch::*;
use super::cta_prologue_slot::*;

verus! {

spec fn tc_kv_address(ctx: TcCtaCtx, s: int, pc: int) -> (Reg32, int) {
    let pm = &ctx.pm;
    let geo = ctx.geo();
    let spc = pm.kv_pref_pcs@[s] as int;
    let p_k = if s == 0 {
        spc + 7
    } else {
        spc + 8
    };
    let p_a = p_k + 3;
    if pc == spc {
        (pm.pref_j_r, s * (geo.bc as int))
    } else if pc == spc + 3 {
        (pm.pref_s_r, s)
    } else if pc == spc + 4 {
        (pm.pref_f_r, s * 8)
    } else if pc == spc + 5 {
        (pm.pref_e_r, ctx.empty_bar_addr(s as nat))
    } else if pc == spc + 6 {
        (pm.pref_f_r, ctx.full_bar_addr(s as nat))
    } else if s > 0 && pc == spc + 7 {
        (pm.pref_k_r, ctx.k_slot_addr(s as nat, 0))
    } else if pc == p_k {
        (pm.pref_v_r, ctx.v_slot_addr(s as nat, 0))
    } else if pc == p_a {
        (pm.pref_h1_r, ctx.k_slot_addr(s as nat, 1))
    } else {
        (pm.pref_h1_r, ctx.v_slot_addr(s as nat, 1))
    }
}

spec fn tc_kv_address_pc(ctx: TcCtaCtx, s: int, pc: int) -> bool {
    let spc = ctx.pm.kv_pref_pcs@[s] as int;
    let pk = if s == 0 {
        spc + 7
    } else {
        spc + 8
    };
    &&& spc <= pc <= ctx.pm.kv_pref_ends@[s]
    &&& pc != spc + 1 && pc != spc + 2
    &&& (pc <= pk || (ctx.geo().d_halves == 2 && (pc == pk + 3 || pc == pk + 5)))
}

proof fn lemma_kv_address_bound(ctx: TcCtaCtx, s: int, pc: int)
    requires
        ctx.wf(),
        0 <= s < ctx.geo().stages - 1,
        tc_kv_address_pc(ctx, s, pc),
    ensures
        ({
            let geo = ctx.geo();
            let k = ctx.k_slot_addr(s as nat, 0);
            let v = ctx.v_slot_addr(s as nat, 0);
            let (dst, val) = tc_kv_address(ctx, s, pc);
            &&& 0 <= val < 4294967296
            &&& 0 <= s * geo.bc < 4294967296 && 0 <= s * geo.slot_stride < 4294967296
            &&& k == ctx.arena_base() + geo.kv_ring_off + s * geo.slot_stride
            &&& (s == 0 ==> k == ctx.arena_base() + geo.kv_ring_off)
            &&& v == k + geo.kv_tile_bytes
            &&& (geo.d_halves == 2 ==> ctx.k_slot_addr(s as nat, 1) == k + geo.kv_half_bytes
                && ctx.v_slot_addr(s as nat, 1) == v + geo.kv_half_bytes)
        }),
{
    lemma_prologue_geo_facts(ctx);
    lemma_cta_regions_valid(ctx);
    super::cta_tma_tiles::lemma_geo_byte_sizes(ctx);
    let geo = ctx.geo();
    super::cta_tma_tiles::lemma_kv_offsets(ctx, s as nat, 0);
    if geo.d_halves == 2 {
        super::cta_tma_tiles::lemma_kv_offsets(ctx, s as nat, 1);
    }
    lemma_kv_slot_geom(ctx, TcKvIssue { si: s as nat, ep: 0, iter: 0, dh: 0, is_v: false });
    assert(0 <= s * (geo.bc as int) < 4294967296);
    assert(0 <= s * (geo.slot_stride as int) < 4294967296) by {
        vstd::arithmetic::mul::lemma_mul_nonnegative(s, geo.slot_stride as int);
    }
    let (dst, val) = tc_kv_address(ctx, s, pc);
    assert(0 <= val < 4294967296);
}

#[verifier::rlimit(22)]
proof fn lemma_kv_address_plan(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost, s: int)
    requires
        ctx.wf(),
        0 <= s < ctx.geo().stages - 1,
        tc_kv_address_pc(ctx, s, pre.threads[0].pc as int),
        tc_prefetch_slot(ctx, pre, g, s),
        spec_current_r(pre.threads[0], ctx.plan.regs.full_base) == Ok(ctx.full_bar_addr(0)),
        spec_current_r(pre.threads[0], ctx.plan.regs.empty_base) == Ok(ctx.empty_bar_addr(0)),
        spec_current_r(pre.threads[0], ctx.pm.kv_ring_p_r) == Ok(
            ctx.arena_base() + ctx.geo().kv_ring_off,
        ),
    ensures
        ({
            let th = pre.threads[0];
            let pc = th.pc as int;
            let spc = ctx.pm.kv_pref_pcs@[s] as int;
            let (dst, val) = tc_kv_address(ctx, s, pc);
            &&& !persist_r_ids(&ctx.plan.regs).contains(dst.id) && dst.id < ctx.p.reg_r_count
            &&& 0 <= val < 4294967296
            &&& pc < ctx.lines().len()
            &&& match ctx.lines()[pc] {
                FlatPtxLine::Inst { inst: KernelInst::MovU32 { dst_r, src_u32 } } => (pc == spc
                    || pc == spc + 3) && dst_r == dst && spec_read_u32_operand(src_u32, th.r) == Ok(
                    val,
                ),
                FlatPtxLine::Inst { inst: KernelInst::AddU32 { dst_r, lhs_r, rhs_u32 } } => pc
                    != spc && pc != spc + 3 && dst_r == dst && spec_eval_add_u32(th, lhs_r, rhs_u32)
                    == Ok(val % 4294967296),
                FlatPtxLine::Inst { inst: KernelInst::ShlB32 { dst_r, src_r, shift } } => pc == spc
                    + 4 && dst_r == dst && spec_eval_shl_b32(th, src_r, shift) == Ok(
                    val % 4294967296,
                ),
                _ => false,
            }
        }),
{
    hide(persist_r_ids);
    hide(tma_load_4d_at);
    lemma_prologue_geo_facts(ctx);
    lemma_prologue_pc_order(ctx);
    lemma_prefetch_inst(ctx, s);
    lemma_prefetch_layout(ctx);
    lemma_kv_pref_regs_plan(ctx);
    let geo = ctx.geo();
    let pm = &ctx.pm;
    let spc = pm.kv_pref_pcs@[s] as int;
    let epc = pm.kv_pref_ends@[s] as int;
    let pc = pre.threads[0].pc as int;
    assert(kv_pref_slot_valid(ctx.lines(), geo, &ctx.plan.regs, pm, s as u32, spc, epc));
    reveal(kv_pref_slot_valid);

    lemma_kv_address_bound(ctx, s, pc);
    let (dst, val) = tc_kv_address(ctx, s, pc);
    let pk = if s == 0 {
        spc + 7
    } else {
        spc + 8
    };
    if pc == pk || pc == pk + 3 {
        if s == 0 {
            assert(ctx.k_slot_addr(s as nat, 0) == ctx.arena_base() + geo.kv_ring_off);
        } else {
            assert(spec_current_r(pre.threads[0], pm.pref_k_r) == Ok(ctx.k_slot_addr(s as nat, 0)));
        }
    }
    if pc == spc + 4 {
        assert(spec_shl_b32(s, 3) == (s * 8) % 4294967296) by {
            vstd::arithmetic::power2::lemma2_to64();
            super::cta_sym_aux::lemma_shl_iter_mul(s, 3);
        }
    }
}

/// Evaluate the instruction and preserve the persistent registers.
proof fn lemma_kv_address_exec(ctx: TcCtaCtx, pre: CtaState, post: CtaState, g: TcCtaGhost, s: int)
    requires
        ctx.wf(),
        tc_cta_inv(ctx, pre, g) && tc_prologue_scratch_inv(ctx, pre, g),
        pre.threads.len() == ctx.n_threads() && ctx.n_threads() > 0,
        0 <= s < (ctx.geo().stages as int) - 1,
        ctx.pm.q_load_end_pc as int + 1 <= pre.threads[0].pc < ctx.pm.q_wait_pc as int - 1,
        tc_kv_address_pc(ctx, s, pre.threads[0].pc as int),
        tc_step_env(ctx).step_single(pre, post, 0),
    ensures
        tc_cta_inv(ctx, post, g),
        ({
            let (dst, val) = tc_kv_address(ctx, s, pre.threads[0].pc as int);
            post.threads[0] == spec_with_pc(
                spec_set_r(pre.threads[0], dst.id, val),
                pre.threads[0].pc + 1,
            )
        }),
{
    hide(persist_r_ids);
    lemma_prologue_geo_facts(ctx);
    lemma_prologue_pc_order(ctx);
    lemma_prefetch_layout(ctx);
    lemma_load_leader_regs(ctx, pre, g);
    lemma_prefetch_input(ctx, pre, g, s);
    lemma_kv_address_plan(ctx, pre, g, s);
    let spc = ctx.pm.kv_pref_pcs@[s] as int;
    let pc = pre.threads[0].pc as int;
    assert(cta_state_shapes(pre, ctx.n_threads()) && spec_state_reg_counts_match(
        pre.threads[0],
        &ctx.p,
    )) by {
        reveal(tc_inv_shapes);
    }
    super::cta_prologue_wait::lemma_step_local(ctx, pre, post, 0);
    let env = tc_step_env(ctx);
    let (dst, val) = tc_kv_address(ctx, s, pc);
    assert(0 <= val < 4294967296);
    let p_det = if pc == spc || pc == spc + 3 {
        lemma_exec_u32_src(env, pre, 0, dst, val)
    } else {
        lemma_exec_u32_alu(env, pre, 0, dst, val % 4294967296)
    };
    assert(post == p_det);
    lemma_small_mod(val as nat, 4294967296nat);
    lemma_address_frame(ctx, pre, post, g, dst, val);
}

/// Preserve all scratch values that remain live after the write.
proof fn lemma_prologue_kv_alu_step(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    s: int,
)
    requires
        ctx.wf(),
        tc_cta_inv(ctx, pre, g) && tc_prologue_scratch_inv(ctx, pre, g),
        pre.threads.len() == ctx.n_threads() && ctx.n_threads() > 0,
        0 <= s < (ctx.geo().stages as int) - 1,
        ctx.pm.q_load_end_pc as int + 1 <= pre.threads[0].pc < ctx.pm.q_wait_pc as int - 1,
        tc_kv_address_pc(ctx, s, pre.threads[0].pc as int),
        tc_step_env(ctx).step_single(pre, post, 0),
    ensures
        post.threads[0].pc == pre.threads[0].pc + 1,
        tc_cta_inv(ctx, post, g) && tc_prologue_scratch_inv(ctx, post, g),
{
    lemma_kv_address_exec(ctx, pre, post, g, s);
    lemma_prologue_geo_facts(ctx);
    lemma_prologue_pc_order(ctx);
    lemma_prefetch_layout(ctx);
    lemma_kv_pref_regs_plan(ctx);
    lemma_issue_thread(ctx, pre, g);
    lemma_prefetch_input(ctx, pre, g, s);
    let pc = pre.threads[0].pc as int;
    let (dst, val) = tc_kv_address(ctx, s, pc);
    assert(dst.id < pre.threads[0].r.len()) by {
        reveal(tc_inv_shapes);
    }
    assert(spec_current_r(post.threads[0], dst) == Ok(val));
    assert(tc_prefetch_slot(ctx, post, g, s));
    lemma_prefetch_scratch(ctx, pre, post, g, g, s);
}

/// Announce the byte count after the final prologue load in a slot.
#[verifier::rlimit(18)]
proof fn lemma_prologue_kv_arrival(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    s: int,
) -> (g2: TcCtaGhost)
    requires
        ctx.wf(),
        tc_prefetch_laps(ctx, g),
        tc_cta_inv(ctx, pre, g) && tc_prologue_scratch_inv(ctx, pre, g),
        pre.threads.len() == ctx.n_threads() && ctx.n_threads() > 0,
        0 <= s < (ctx.geo().stages as int) - 1,
        ctx.pm.q_load_end_pc as int + 1 <= pre.threads[0].pc < ctx.pm.q_wait_pc as int - 1,
        pre.threads[0].pc + 1 == ctx.pm.kv_pref_ends@[s],
        tc_step_env(ctx).step_single(pre, post, 0),
    ensures
        tc_prologue_effect(ctx, pre, post, g, g2, 0),
        tc_cta_inv(ctx, post, g2) && tc_prologue_scratch_inv(ctx, post, g2),
{
    hide(persist_r_ids);
    lemma_prologue_geo_facts(ctx);
    lemma_prologue_pc_order(ctx);
    lemma_prologue_loop_pcs(ctx);
    lemma_prefetch_arrival_plan(ctx, s);
    lemma_prefetch_layout(ctx);
    lemma_load_leader_regs(ctx, pre, g);
    super::cta_prologue_slot::lemma_issue_thread(ctx, pre, g);
    lemma_prefetch_input(ctx, pre, g, s);
    lemma_cta_regions_valid(ctx);
    super::cta_tma_tiles::lemma_geo_byte_sizes(ctx);
    let geo = ctx.geo();
    assert(cta_state_shapes(pre, ctx.n_threads()) && g.th.len() == ctx.n_threads() && g.slots.len()
        == geo.stages as nat) by {
        reveal(tc_inv_shapes);
    }
    super::cta_prologue_wait::lemma_step_local(ctx, pre, post, 0);
    assert(pre.pending_stores.len() == 0) by {
        reveal(tc_inv_pending);
        if pre.pending_stores.len() > 0 {
            assert(tc_pending_store_ok(ctx, g, pre.pending_stores[0]));
        }
    }

    super::cta_tma_tiles::lemma_prefetch_bound(ctx, s);
    let env = tc_step_env(ctx);
    assert(ctx.full_bar_addr(s as nat) % 8 == 0);
    assert(smem_span_bound(&ctx.l, ctx.place(), ctx.full_bar_addr(s as nat), 8));
    super::cta_tma_tiles::lemma_kv_offsets(ctx, s as nat, 0);
    lemma_kv_expect_tx_ready(ctx, pre, g, s as nat);
    assert(pre.barriers[ctx.full_bar_addr(s as nat)].generation == 0) by {
        reveal(tc_inv_barriers);
        assert(tc_bar_slot_ok(ctx, pre, g, s as nat));
    }
    let p_det = lemma_exec_mbar_expect_tx(
        env,
        pre,
        0,
        ctx.full_bar_addr(s as nat),
        (2 * geo.kv_tile_bytes) as u32,
    );
    assert(post == p_det);
    assert forall|u: int| 0 <= u < ctx.n_threads() implies (#[trigger] g.th[u]).slot_laps[s]
        == 0 by {
        assert(g.th[u].slot_laps[s] == 0);
    }
    let g2 = super::cta_tma_update::lemma_kv_arrival_update(ctx, pre, post, g, s as nat);
    lemma_load_threads_preserve(ctx, pre, post, g, g2, 0);
    lemma_prefetch_scratch(ctx, pre, post, g, g2, s);
    g2
}

/// Transfer one half-tile to the selected slot.
#[verifier::rlimit(16)]
proof fn lemma_prologue_kv_tma_step(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    s: int,
) -> (g2: TcCtaGhost)
    requires
        ctx.wf(),
        tc_cta_inv(ctx, pre, g) && tc_prologue_scratch_inv(ctx, pre, g),
        pre.threads.len() == ctx.n_threads() && ctx.n_threads() > 0,
        0 <= s < (ctx.geo().stages as int) - 1,
        ctx.pm.q_load_end_pc as int + 1 <= pre.threads[0].pc < ctx.pm.q_wait_pc as int - 1,
        ({
            let spc = ctx.pm.kv_pref_pcs@[s] as int;
            let p_k = if s == 0 {
                spc + 7
            } else {
                spc + 8
            };
            let p_a = p_k + 3;
            let pc = pre.threads[0].pc as int;
            pc == p_k + 1 || pc == p_k + 2 || (ctx.geo().d_halves == 2 && (pc == p_a + 1 || pc
                == p_a + 3))
        }),
        tc_step_env(ctx).step_single(pre, post, 0),
    ensures
        tc_prologue_effect(ctx, pre, post, g, g2, 0),
        tc_cta_inv(ctx, post, g2) && tc_prologue_scratch_inv(ctx, post, g2),
{
    hide(persist_r_ids);
    lemma_prologue_geo_facts(ctx);
    lemma_prologue_pc_order(ctx);
    lemma_prologue_loop_pcs(ctx);
    lemma_prefetch_layout(ctx);
    lemma_load_leader_regs(ctx, pre, g);
    super::cta_prologue_slot::lemma_issue_thread(ctx, pre, g);
    lemma_prefetch_input(ctx, pre, g, s);
    lemma_cta_regions_valid(ctx);
    lemma_cta_ctx_coords(ctx);
    super::cta_tma_tiles::lemma_geo_byte_sizes(ctx);
    let geo = ctx.geo();
    let pc = pre.threads[0].pc as int;
    assert(cta_state_shapes(pre, ctx.n_threads()) && g.th.len() == ctx.n_threads() && g.slots.len()
        == geo.stages as nat) by {
        reveal(tc_inv_shapes);
    }
    super::cta_prologue_wait::lemma_step_local(ctx, pre, post, 0);
    assert(pre.pending_stores.len() == 0) by {
        reveal(tc_inv_pending);
        if pre.pending_stores.len() > 0 {
            assert(tc_pending_store_ok(ctx, g, pre.pending_stores[0]));
        }
    }

    super::cta_tma_tiles::lemma_prefetch_bound(ctx, s);
    lemma_small_mod(s as nat, geo.stages as nat);
    lemma_basic_div(s, geo.stages as int);
    let env = tc_step_env(ctx);
    assert(ctx.full_bar_addr(s as nat) % 8 == 0);
    assert(smem_span_bound(&ctx.l, ctx.place(), ctx.full_bar_addr(s as nat), 8));
    super::cta_tma_tiles::lemma_kv_offsets(ctx, s as nat, 0);
    let info = lemma_prefetch_issue_plan(ctx, s, pc);
    lemma_kv_tma_load_ready(ctx, pre, g, info);
    lemma_coordinate_limits(ctx);
    let coords = ctx.lines()[pc]->Inst_inst->TmaLoadG2S_coords@;
    lemma_coord_reads(pre.threads[0], coords, info.ld(ctx, pre).coords);
    let p_det = lemma_exec_tma_load_g2s(env, pre, 0, info.ld(ctx, pre));
    assert(post == p_det);
    let g2 = super::cta_tma_update::lemma_kv_load_update(ctx, pre, post, g, info);
    lemma_load_threads_preserve(ctx, pre, post, g, g2, 0);
    lemma_prefetch_scratch(ctx, pre, post, g, g2, s);
    g2
}

/// Preservation of any leader KV prologue prefetch step (`q_load_end_pc + 1 .. q_wait_pc - 1`).
pub proof fn lemma_prologue_kv_step(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
) -> (g2: TcCtaGhost)
    requires
        ctx.wf(),
        tc_cta_inv(ctx, pre, g) && tc_prologue_scratch_inv(ctx, pre, g),
        forall|u: int, si: nat|
            0 <= u < ctx.n_threads() && si < ctx.geo().stages && g.slots[si as int] is Filling ==> (
            #[trigger] g.th[u].slot_laps[si as int]) <= g.slots[si as int]->Filling_ep,
        pre.threads.len() == ctx.n_threads() && ctx.n_threads() > 0,
        ctx.pm.q_load_end_pc as nat + 1 <= pre.threads[0].pc < (ctx.pm.q_wait_pc - 1) as nat,
        tc_step_env(ctx).step_single(pre, post, 0),
    ensures
        tc_prologue_effect(ctx, pre, post, g, g2, 0),
        tc_cta_inv(ctx, post, g2) && tc_prologue_scratch_inv(ctx, post, g2),
{
    lemma_prologue_geo_facts(ctx);
    lemma_prologue_pc_order(ctx);
    lemma_prefetch_layout(ctx);
    let pc = pre.threads[0].pc as int;
    let s = lemma_kv_pref_slot_index(ctx, pc);
    let spc = ctx.pm.kv_pref_pcs@[s] as int;
    let epc = ctx.pm.kv_pref_ends@[s] as int;
    let p_k = if s == 0 {
        spc + 7
    } else {
        spc + 8
    };
    let p_a = p_k + 3;
    assert(epc == p_a + (if ctx.geo().d_halves == 1 {
        1int
    } else {
        5int
    }));
    if pc == epc || pc == spc + 1 || pc == spc + 2 {
        super::cta_prologue_wait::lemma_prefetch_control(ctx, pre, post, g, s);
        g
    } else if pc <= p_k || (ctx.geo().d_halves == 2 && (pc == p_a || pc == p_a + 2)) {
        lemma_prologue_kv_alu_step(ctx, pre, post, g, s);
        g
    } else if pc == epc - 1 {
        assert(tc_prefetch_laps(ctx, g)) by {
            assert forall|u: int, si: int|
                #![trigger g.th[u].slot_laps[si]]
                0 <= u < ctx.n_threads() && 0 <= si < ctx.geo().stages - 1 && g.slots[si] is Filling
                    && g.slots[si]->Filling_ep == 0
                    && !g.slots[si]->Filling_expect_done implies g.th[u].slot_laps[si] == 0 by {
                let sn = si as nat;
                assert(g.th[u].slot_laps[sn as int] <= g.slots[sn as int]->Filling_ep);
            }
        }
        lemma_prologue_kv_arrival(ctx, pre, post, g, s)
    } else {
        lemma_prologue_kv_tma_step(ctx, pre, post, g, s)
    }
}

} // verus!
