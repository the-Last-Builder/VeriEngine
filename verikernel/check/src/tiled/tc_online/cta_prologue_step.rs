//! Prologue-to-loop handoff and pure symbolic prologue step preservation for
//! two-stage tensor-core online rescaling (`bar0_pc` lives in `cta_prologue_bar0.rs`).
use super::cta_ctx::*;
use super::cta_ctx_math::*;
use super::cta_exec_ctrl::*;
use super::cta_inv::*;
use super::cta_inv_base::*;
use super::cta_inv_frame::*;
use super::cta_inv_th::*;
use super::cta_prologue_aux::*;
use super::cta_sym_aux::*;
use super::cta_sym_sound::*;
use super::error_p_rescale::*;
use super::plan_extract::*;
use super::plan_prologue::*;
use super::plan_sym::*;
use super::plan_types::*;
use super::types::*;
use crate::model_proofs::operational_step::*;
use crate::tiled::pipeline_ring::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_check::model_proofs::analysis::*;
use verimath_model::analysis::Cut;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use vstd::arithmetic::div_mod::*;
use vstd::arithmetic::power2::*;
use vstd::prelude::*;

verus! {

/// Initialize per-thread `o_acc` witnesses at `loop_hdr_pc` from `m0=m1=-16`, `l0=l1=o=0`.
proof fn lemma_prologue_init_o_acc(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, t: int) -> (o_acc: Seq<TcOnlineAccState>)
    requires
        ctx.wf(),
        tc_inv_shapes(ctx, st, g),
        0 <= t < ctx.n_threads(),
        st.threads.len() == ctx.n_threads() && st.ideal_regs.len() == ctx.n_threads(),
        spec_current_f(st.threads[t], ctx.plan.regs.m0) == Ok(0xc180_0000),
        spec_current_f(st.threads[t], ctx.plan.regs.m1) == Ok(0xc180_0000),
        spec_current_f(st.threads[t], ctx.plan.regs.l0) == Ok(0),
        spec_current_f(st.threads[t], ctx.plan.regs.l1) == Ok(0),
        ideal_reg(st.threads[t], IdealValues { regs: st.ideal_regs[t], words: st.global_ideal }, ctx.plan.regs.m0) == Some(Cut::point(-16real)),
        ideal_reg(st.threads[t], IdealValues { regs: st.ideal_regs[t], words: st.global_ideal }, ctx.plan.regs.m1) == Some(Cut::point(-16real)),
        ideal_reg(st.threads[t], IdealValues { regs: st.ideal_regs[t], words: st.global_ideal }, ctx.plan.regs.l0) == Some(Cut::point(0real)),
        ideal_reg(st.threads[t], IdealValues { regs: st.ideal_regs[t], words: st.global_ideal }, ctx.plan.regs.l1) == Some(Cut::point(0real)),
        forall|oi: int| 0 <= oi < ctx.geo().o_reg_count() as int ==>
            spec_current_f(st.threads[t], #[trigger] ctx.plan.regs.o_regs@[oi]) == Ok(0)
            && ideal_reg(st.threads[t], IdealValues { regs: st.ideal_regs[t], words: st.global_ideal }, ctx.plan.regs.o_regs@[oi]) == Some(Cut::point(0real)),
    ensures
        o_acc.len() == ctx.geo().o_reg_count(),
        forall|oi: int| #![trigger o_acc[oi]] 0 <= oi < ctx.geo().o_reg_count() as int ==> {
            let regs = &ctx.plan.regs;
            let th = st.threads[t];
            let row = tc_o_row(ctx, t, oi);
            let col = tc_o_col(ctx, t, oi);
            let rv = ctx.row_vecs(row, col, g.row_scores[row - ctx.q_cta_row0()]);
            let acc = o_acc[oi];
            let m_r = if (oi % 4) < 2 { regs.m0 } else { regs.m1 };
            let l_r = if (oi % 4) < 2 { regs.l0 } else { regs.l1 };
            let iv = IdealValues { regs: st.ideal_regs[t], words: st.global_ideal };
            let fold = rv.samples().fold(0, 0, acc.m_ideal);
            &&& acc.t == 0 && acc.k_done == 0
            &&& tc_online_acc_inv(rv, acc)
            &&& spec_current_f(th, m_r) == Ok(acc.m_word)
            &&& spec_current_f(th, l_r) == Ok(acc.mass_word)
            &&& spec_current_f(th, regs.o_regs@[oi]) == Ok(acc.num_word)
            &&& ideal_reg(th, iv, m_r) == Some(acc.m_ideal)
            &&& ideal_reg(th, iv, l_r) == Some(fold.mass)
            &&& ideal_reg(th, iv, regs.o_regs@[oi]) == Some(fold.numerator)
        },
{
    lemma_prologue_geo_facts(ctx);
    reveal(tc_inv_shapes);
    let geo = ctx.geo();
    let q_cta = ctx.q_cta_row0();
    reveal(vstd::arithmetic::power::pow);
    assert(Storage::F32.finite(0) && Storage::F32.decode(0) == 0real) by (compute);
    assert(Storage::F32.finite(0xc180_0000) && Storage::F32.decode(0xc180_0000) == -16real) by (compute);
    lemma_point(-16real);
    lemma_point(0real);
    let init_acc = TcOnlineAccState {
        t: 0, k_done: 0, m_word: 0xc180_0000, m_ideal: Cut::point(-16real),
        num_word: 0, mass_word: 0, mass_ge_one: false,
    };
    let o_acc = Seq::new(geo.o_reg_count(), |_: int| init_acc);
    assert forall|oi: int| 0 <= oi < geo.o_reg_count() as int implies {
        let row = tc_o_row(ctx, t, oi);
        let col = tc_o_col(ctx, t, oi);
        let rv = ctx.row_vecs(row, col, g.row_scores[row - q_cta]);
        tc_online_acc_inv(rv, #[trigger] o_acc[oi])
            && rv.samples().fold(0, 0, Cut::point(-16real)) == verimath_model::analysis::exponential::weighted::Totals::zero()
    } by {
        let row = tc_o_row(ctx, t, oi);
        let col = tc_o_col(ctx, t, oi);
        let r_loc = row - q_cta;
        assert(0 <= ctx.t_wg(t) < geo.n_wgs as int && 0 <= ctx.t_warp(t) < 4 && 0 <= ctx.t_lane(t) < 32);
        assert(0 <= r_loc < geo.br as int && 0 <= col < geo.feat_dim as int);
        lemma_tc_row_vecs_valid(ctx, g.row_scores, r_loc, col);
        lemma_tc_online_init(ctx.row_vecs(row, col, g.row_scores[r_loc]), 0xc180_0000, Cut::point(-16real));
    }
    o_acc
}

/// Pure helper: extract initial float values `m0=m1=-16`, `l0=l1=o=0` from `sf3`.
proof fn lemma_to_loop_init_floats(ctx: TcCtaCtx, st: CtaState, t: int, sf3: TcSymView)
    requires
        ctx.wf(),
        0 <= t < ctx.n_threads(),
        st.threads.len() == ctx.n_threads() && st.ideal_regs.len() == ctx.n_threads(),
        spec_state_reg_counts_match(st.threads[t], &ctx.p),
        tc_loop_entry_regs_ok(ctx.geo(), &ctx.plan.regs, sf3),
        tc_sym_agrees(ctx.geo(), &ctx.l, ctx.place(), ctx.members()[t], sf3, st.threads[t], st.ideal_regs[t]),
    ensures
        spec_current_f(st.threads[t], ctx.plan.regs.m0) == Ok(0xc180_0000),
        spec_current_f(st.threads[t], ctx.plan.regs.m1) == Ok(0xc180_0000),
        spec_current_f(st.threads[t], ctx.plan.regs.l0) == Ok(0),
        spec_current_f(st.threads[t], ctx.plan.regs.l1) == Ok(0),
        ideal_reg(st.threads[t], IdealValues { regs: st.ideal_regs[t], words: st.global_ideal }, ctx.plan.regs.m0) == Some(Cut::point(-16real)),
        ideal_reg(st.threads[t], IdealValues { regs: st.ideal_regs[t], words: st.global_ideal }, ctx.plan.regs.m1) == Some(Cut::point(-16real)),
        ideal_reg(st.threads[t], IdealValues { regs: st.ideal_regs[t], words: st.global_ideal }, ctx.plan.regs.l0) == Some(Cut::point(0real)),
        ideal_reg(st.threads[t], IdealValues { regs: st.ideal_regs[t], words: st.global_ideal }, ctx.plan.regs.l1) == Some(Cut::point(0real)),
        forall|oi: int| 0 <= oi < ctx.geo().o_reg_count() as int ==>
            spec_current_f(st.threads[t], #[trigger] ctx.plan.regs.o_regs@[oi]) == Ok(0)
            && ideal_reg(st.threads[t], IdealValues { regs: st.ideal_regs[t], words: st.global_ideal }, ctx.plan.regs.o_regs@[oi]) == Some(Cut::point(0real)),
{
    lemma_prologue_geo_facts(ctx);
    let regs = &ctx.plan.regs;
    reveal(tc_loop_entry_regs_ok);
    reveal(tc_sym_agrees);
    reveal(vstd::arithmetic::power::pow);
    assert(Storage::F32.decode(0) == 0real && Storage::F32.decode(0xc180_0000) == -16real) by (compute);
    assert(sf3.f[regs.m0.id as int] == (TcSymF32::ConstBits { bits: 0xc180_0000 })
        && sf3.f[regs.m1.id as int] == (TcSymF32::ConstBits { bits: 0xc180_0000 })
        && sf3.f[regs.l0.id as int] == (TcSymF32::ConstBits { bits: 0 })
        && sf3.f[regs.l1.id as int] == (TcSymF32::ConstBits { bits: 0 }));
    assert forall|oi: int| 0 <= oi < ctx.geo().o_reg_count() as int implies
        spec_current_f(st.threads[t], #[trigger] regs.o_regs@[oi]) == Ok(0)
        && ideal_reg(st.threads[t], IdealValues { regs: st.ideal_regs[t], words: st.global_ideal }, regs.o_regs@[oi]) == Some(Cut::point(0real)) by {
        assert(sf3.f[regs.o_regs@[oi].id as int] == (TcSymF32::ConstBits { bits: 0 }));
    }
}

/// Helper: common persistent registers from `sf3` at `loop_hdr_pc` (zero `tc_sym_agrees` reveal).
proof fn lemma_to_loop_persist_common(ctx: TcCtaCtx, st: CtaState, t: int, sf3: TcSymView)
    requires
        ctx.wf(),
        0 <= t < ctx.n_threads(),
        st.threads.len() == ctx.n_threads() && st.ideal_regs.len() == ctx.n_threads(),
        tc_loop_entry_regs_ok(ctx.geo(), &ctx.plan.regs, sf3),
        tc_sym_agrees(ctx.geo(), &ctx.l, ctx.place(), ctx.members()[t], sf3, st.threads[t], st.ideal_regs[t]),
    ensures
        ({
            let th = st.threads[t];
            let geo = ctx.geo();
            let regs = &ctx.plan.regs;
            let tc = ctx.members()[t];
            let stages = geo.stages as nat;
            let bc = geo.bc as nat;
            let wg_id = ctx.t_wg(t);
            let lane = ctx.t_lane(t);
            &&& spec_current_r(th, regs.head) == Ok(ctx.cta_head())
            &&& spec_current_r(th, regs.batch) == Ok(ctx.cta_batch())
            &&& spec_current_r(th, regs.kv_head) == Ok(ctx.kv_head())
            &&& spec_current_r(th, regs.q_cta_row0) == Ok(ctx.q_cta_row0())
            &&& spec_current_r(th, regs.kv_limit) == Ok(ctx.kv_limit())
            &&& spec_current_r(th, regs.q_wg_row0) == Ok(ctx.q_cta_row0() + 64 * wg_id)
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
            &&& spec_current_r(th, regs.c_slot) == Ok(tc_c_slot(stages, 0) as int)
            &&& spec_current_r(th, regs.c_par) == Ok(tc_c_par(stages, 0) as int)
            &&& spec_current_r(th, regs.p_slot) == Ok(tc_p_slot(stages, 0) as int)
            &&& spec_current_r(th, regs.p_par) == Ok(tc_p_par(stages, 0) as int)
            &&& spec_current_r(th, regs.k_prod) == Ok(tc_k_prod(stages, bc, 0) as int)
            &&& spec_current_r(th, regs.kv_j) == Ok(0)
        }),
{
    lemma_prologue_geo_facts(ctx);
    lemma_cta_ctx_coords(ctx);
    lemma_cta_regions_valid(ctx);
    let geo = ctx.geo();
    let regs = &ctx.plan.regs;
    let th = st.threads[t];
    let ir = st.ideal_regs[t];
    assert(geo.g_shift == 0 ==> geo.per_group == 1) by {
        reveal(TcCtaCtx::wf);
        reveal(tc_plan_valid);
        reveal(TcGeo::valid);
        lemma2_to64();
    }
    assert(0 <= ((geo.stages - 1) as int) * (geo.bc as int) <= 448) by (nonlinear_arith)
        requires 2 <= geo.stages <= 8, geo.bc == 32 || geo.bc == 64;
    assert(((geo.stages - 1) * geo.bc) as u32 as int == ((geo.stages - 1) * geo.bc) as int);
    assert(ctx.members()[t].params_u64.dom().contains(geo.k_param_id)
        && ctx.members()[t].params_u64.dom().contains(geo.v_param_id));
    assert(tc_p_slot(geo.stages as nat, 0) == (geo.stages - 1) as nat
        && tc_p_par(geo.stages as nat, 0) == 1nat
        && tc_k_prod(geo.stages as nat, geo.bc as nat, 0) == ((geo.stages - 1) * geo.bc) as nat) by {
        lemma_small_mod((geo.stages - 1) as nat, geo.stages as nat);
        lemma_basic_div((geo.stages - 1) as int, geo.stages as int);
    }
    let wg_id = ctx.t_wg(t);
    assert(wg_id == 0 || wg_id == 1);
    assert(wg_id * (geo.q_wg_bytes as int) == (if wg_id == 0 { 0 } else { geo.q_wg_bytes as int })) by (nonlinear_arith)
        requires wg_id == 0 || wg_id == 1;
    reveal(tc_loop_entry_regs_ok);
    let _ = lemma_sym_get_r(ctx, t, sf3, th, ir, regs.head);
    let _ = lemma_sym_get_r(ctx, t, sf3, th, ir, regs.batch);
    let _ = lemma_sym_get_r(ctx, t, sf3, th, ir, regs.kv_head);
    let _ = lemma_sym_get_r(ctx, t, sf3, th, ir, regs.q_cta_row0);
    let _ = lemma_sym_get_r(ctx, t, sf3, th, ir, regs.kv_limit);
    let _ = lemma_sym_get_r(ctx, t, sf3, th, ir, regs.q_wg_row0);
    let _ = lemma_sym_get_r(ctx, t, sf3, th, ir, regs.arena_base);
    let _ = lemma_sym_get_r(ctx, t, sf3, th, ir, regs.full_base);
    let _ = lemma_sym_get_r(ctx, t, sf3, th, ir, regs.empty_base);
    let _ = lemma_sym_get_r(ctx, t, sf3, th, ir, regs.q_wg_smem);
    let _ = lemma_sym_get_r(ctx, t, sf3, th, ir, regs.d0);
    if geo.d_halves == 2 { let _ = lemma_sym_get_r(ctx, t, sf3, th, ir, regs.d64->Some_0); }
    let _ = lemma_sym_get_r(ctx, t, sf3, th, ir, regs.row0_glob);
    let _ = lemma_sym_get_r(ctx, t, sf3, th, ir, regs.pair);
    let _ = lemma_sym_get_r(ctx, t, sf3, th, ir, regs.lane_lo16);
    let _ = lemma_sym_get_r(ctx, t, sf3, th, ir, regs.col_lane);
    let _ = lemma_sym_get_r(ctx, t, sf3, th, ir, regs.c_slot);
    let _ = lemma_sym_get_r(ctx, t, sf3, th, ir, regs.c_par);
    let _ = lemma_sym_get_r(ctx, t, sf3, th, ir, regs.p_slot);
    let _ = lemma_sym_get_r(ctx, t, sf3, th, ir, regs.p_par);
    let _ = lemma_sym_get_r(ctx, t, sf3, th, ir, regs.k_prod);
    let _ = lemma_sym_get_r(ctx, t, sf3, th, ir, regs.kv_j);
    let _ = lemma_sym_get_rd(ctx, t, sf3, th, ir, regs.desc_k);
    let _ = lemma_sym_get_rd(ctx, t, sf3, th, ir, regs.desc_v);
    lemma_sym_get_leader(ctx, t, sf3, th, ir, regs.is_leader);
}

/// Helper: backend-specific persistent registers from `sf3` at `loop_hdr_pc` (zero `tc_sym_agrees` reveal).
proof fn lemma_to_loop_persist_backend(ctx: TcCtaCtx, st: CtaState, t: int, sf3: TcSymView)
    requires
        ctx.wf(),
        0 <= t < ctx.n_threads(),
        st.threads.len() == ctx.n_threads() && st.ideal_regs.len() == ctx.n_threads(),
        tc_loop_entry_regs_ok(ctx.geo(), &ctx.plan.regs, sf3),
        tc_sym_agrees(ctx.geo(), &ctx.l, ctx.place(), ctx.members()[t], sf3, st.threads[t], st.ideal_regs[t]),
    ensures
        ({
            let th = st.threads[t];
            let geo = ctx.geo();
            let regs = &ctx.plan.regs;
            let wg_id = ctx.t_wg(t);
            let warp = ctx.t_warp(t);
            let lane = ctx.t_lane(t);
            match geo.backend {
                TcBackend::Wgmma => {
                    &&& regs.warp is Some && spec_current_r(th, regs.warp->Some_0) == Ok(warp)
                    &&& regs.gwarp is Some && spec_current_r(th, regs.gwarp->Some_0) == Ok(ctx.t_gwarp(t))
                    &&& regs.dst_row_lane is Some && spec_current_r(th, regs.dst_row_lane->Some_0) == Ok((lane % 8) + (lane / 16) * 8)
                    &&& regs.dst_col_lane is Some && spec_current_r(th, regs.dst_col_lane->Some_0) == Ok(((lane / 8) % 2) * 16)
                    &&& regs.dq0 is Some && spec_current_rd(th, regs.dq0->Some_0)
                        == Ok(encode_general_wgmma_desc(ctx.q_tile_addr(wg_id, 0), 16, 1024, SwizzleKind::Xor128B))
                    &&& (geo.d_halves == 2 ==> regs.dq1 is Some && spec_current_rd(th, regs.dq1->Some_0)
                        == Ok(encode_general_wgmma_desc(ctx.q_tile_addr(wg_id, 1), 16, 1024, SwizzleKind::Xor128B)))
                    &&& regs.dvt0 is Some && spec_current_rd(th, regs.dvt0->Some_0)
                        == Ok(encode_general_wgmma_desc(ctx.vt_base(), 16, 1024, SwizzleKind::Xor128B))
                },
                TcBackend::MmaSync => {
                    &&& regs.row1_glob is Some && spec_current_r(th, regs.row1_glob->Some_0) == Ok(ctx.t_row1(t))
                    &&& regs.warp_row is Some && spec_current_r(th, regs.warp_row->Some_0) == Ok(warp * 16 + (lane % 16))
                },
            }
        }),
{
    lemma_prologue_geo_facts(ctx);
    lemma_cta_ctx_coords(ctx);
    lemma_cta_regions_valid(ctx);
    let geo = ctx.geo();
    let regs = &ctx.plan.regs;
    let th = st.threads[t];
    let ir = st.ideal_regs[t];
    reveal(tc_loop_entry_regs_ok);
    match geo.backend {
        TcBackend::Wgmma => {
            let _ = lemma_sym_get_r(ctx, t, sf3, th, ir, regs.warp->Some_0);
            let _ = lemma_sym_get_r(ctx, t, sf3, th, ir, regs.gwarp->Some_0);
            let _ = lemma_sym_get_r(ctx, t, sf3, th, ir, regs.dst_row_lane->Some_0);
            let _ = lemma_sym_get_r(ctx, t, sf3, th, ir, regs.dst_col_lane->Some_0);
            let _ = lemma_sym_get_rd(ctx, t, sf3, th, ir, regs.dq0->Some_0);
            if geo.d_halves == 2 { let _ = lemma_sym_get_rd(ctx, t, sf3, th, ir, regs.dq1->Some_0); }
            let _ = lemma_sym_get_rd(ctx, t, sf3, th, ir, regs.dvt0->Some_0);
        },
        TcBackend::MmaSync => {
            let _ = lemma_sym_get_r(ctx, t, sf3, th, ir, regs.row1_glob->Some_0);
            let _ = lemma_sym_get_r(ctx, t, sf3, th, ir, regs.warp_row->Some_0);
        },
    }
}

/// Bridge from `tc_loop_entry_regs_ok` at `th.pc == loop_hdr_pc` to `tc_th_persist_ok && tc_th_loop_ok`.
pub proof fn lemma_prologue_to_loop(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, t: int, sf3: TcSymView) -> (gt_loop: TcThreadGhost)
    requires
        ctx.wf(),
        tc_inv_shapes(ctx, st, g),
        0 <= t < ctx.n_threads(),
        st.threads.len() == ctx.n_threads() && st.ideal_regs.len() == ctx.n_threads() && g.th.len() == ctx.n_threads(),
        st.threads[t].pc == ctx.pm.loop_hdr_pc as nat,
        g.th[t].iter == 0 && g.th[t].q_waited,
        g.th[t].slot_laps.len() == ctx.geo().stages as nat && g.th[t].empty_laps.len() == ctx.geo().stages as nat,
        forall|si: nat| si < ctx.geo().stages ==> g.th[t].slot_laps[si as int] == 0 && g.th[t].empty_laps[si as int] == 0,
        tc_loop_entry_regs_ok(ctx.geo(), &ctx.plan.regs, sf3),
        tc_sym_agrees(ctx.geo(), &ctx.l, ctx.place(), ctx.members()[t], sf3, st.threads[t], st.ideal_regs[t]),
    ensures
        ({
            let g2 = TcCtaGhost { th: g.th.update(t, gt_loop), ..g };
            &&& gt_loop.iter == 0 && gt_loop.q_waited
            &&& gt_loop.slot_laps == g.th[t].slot_laps && gt_loop.empty_laps == g.th[t].empty_laps
            &&& gt_loop.s1_dots.len() == ctx.geo().s_reg_count() && gt_loop.s_scaled.len() == ctx.geo().s_reg_count()
            &&& gt_loop.p_f32.len() == ctx.geo().s_reg_count() && gt_loop.p_bf16.len() == ctx.geo().s_reg_count()
            &&& gt_loop.o_acc.len() == ctx.geo().o_reg_count() && gt_loop.o_tile.len() == ctx.geo().o_reg_count()
            &&& gt_loop.o_norm_f32.len() == ctx.geo().o_reg_count() && gt_loop.o_out_bf16.len() == ctx.geo().o_reg_count()
            &&& tc_th_persist_ok(ctx, st, g2, t) && tc_th_loop_ok(ctx, st, g2, t)
        }),
{
    lemma_prologue_geo_facts(ctx);
    lemma_cta_ctx_coords(ctx);
    lemma_prologue_pc_order(ctx);
    lemma_prologue_loop_pcs(ctx);
    assert(spec_state_reg_counts_match(st.threads[t], &ctx.p)
        && g.th[t].s1_dots.len() == ctx.geo().s_reg_count() && g.th[t].s_scaled.len() == ctx.geo().s_reg_count()
        && g.th[t].p_f32.len() == ctx.geo().s_reg_count() && g.th[t].p_bf16.len() == ctx.geo().s_reg_count()
        && g.th[t].o_tile.len() == ctx.geo().o_reg_count()
        && g.th[t].o_norm_f32.len() == ctx.geo().o_reg_count() && g.th[t].o_out_bf16.len() == ctx.geo().o_reg_count()) by {
        reveal(tc_inv_shapes);
    }
    lemma_to_loop_init_floats(ctx, st, t, sf3);
    lemma_to_loop_persist_common(ctx, st, t, sf3);
    lemma_to_loop_persist_backend(ctx, st, t, sf3);
    let o_acc = lemma_prologue_init_o_acc(ctx, st, g, t);
    let gt_loop = TcThreadGhost { o_acc, ..g.th[t] };
    let g2 = TcCtaGhost { th: g.th.update(t, gt_loop), ..g };
    assert(g2.th[t].q_waited && g2.th[t].iter == 0 && st.threads[t].pc == ctx.plan.pcs.loop_hdr_pc as nat
        && st.threads[t].pc < ctx.plan.pcs.advance_pc as nat && st.threads[t].pc < ctx.plan.pcs.loop_exit_pc as nat);
    assert((0nat * (ctx.geo().bc as nat)) as int == 0 && (0int * (ctx.geo().bc as int)) == 0);
    assert forall|oi: int| #![trigger g2.th[t].o_acc[oi]] 0 <= oi < ctx.geo().o_reg_count() as int implies {
        let row = tc_o_row(ctx, t, oi);
        let col = tc_o_col(ctx, t, oi);
        let rv = ctx.row_vecs(row, col, g2.row_scores[row - ctx.q_cta_row0()]);
        let acc = g2.th[t].o_acc[oi];
        let m_r = if (oi % 4) < 2 { ctx.plan.regs.m0 } else { ctx.plan.regs.m1 };
        let l_r = if (oi % 4) < 2 { ctx.plan.regs.l0 } else { ctx.plan.regs.l1 };
        let iv = IdealValues { regs: st.ideal_regs[t], words: st.global_ideal };
        let fold = rv.samples().fold(0, acc.k_done, acc.m_ideal);
        &&& row >= 0 && acc.t == 0 && acc.k_done == 0 && tc_online_acc_inv(rv, acc)
        &&& spec_current_f(st.threads[t], m_r) == Ok(acc.m_word)
        &&& spec_current_f(st.threads[t], l_r) == Ok(acc.mass_word)
        &&& spec_current_f(st.threads[t], ctx.plan.regs.o_regs@[oi]) == Ok(acc.num_word)
        &&& ideal_reg(st.threads[t], iv, m_r) == Some(acc.m_ideal)
        &&& ideal_reg(st.threads[t], iv, l_r) == Some(fold.mass)
        &&& ideal_reg(st.threads[t], iv, ctx.plan.regs.o_regs@[oi]) == Some(fold.numerator)
    } by {
        assert(g2.th[t].o_acc[oi] == o_acc[oi]);
        assert(ctx.q_cta_row0() >= 0 && ctx.t_wg(t) >= 0 && ctx.t_warp(t) >= 0 && ctx.t_lane(t) >= 0);
    }
    assert(tc_th_persist_ok(ctx, st, g2, t));
    assert(tc_th_loop_ok(ctx, st, g2, t));
    gt_loop
}

/// Single-reveal `tc_inv_threads` update for one thread `t` stepping in a symbolic prologue segment.
proof fn lemma_sym_threads_update(ctx: TcCtaCtx, pre: CtaState, post: CtaState, g: TcCtaGhost, g2: TcCtaGhost, t: int)
    requires
        ctx.wf(),
        tc_inv_threads(ctx, pre, g),
        0 <= t < ctx.n_threads(),
        pre.threads.len() == ctx.n_threads() && post.threads.len() == ctx.n_threads(),
        pre.ideal_regs.len() == ctx.n_threads() && post.ideal_regs.len() == ctx.n_threads(),
        pre.packed_regs.len() == ctx.n_threads() && post.packed_regs.len() == ctx.n_threads(),
        post.global_ideal == pre.global_ideal && g2.q_phase == g.q_phase && g2.slots == g.slots && g2.epi == g.epi && g2.row_scores == g.row_scores,
        g.th.len() == ctx.n_threads() && g2.th.len() == ctx.n_threads() && g.slots.len() == ctx.geo().stages as nat,
        forall|u: int| 0 <= u < ctx.n_threads() && u != t ==> post.threads[u] == pre.threads[u]
            && post.ideal_regs[u] == pre.ideal_regs[u] && post.packed_regs[u] == pre.packed_regs[u] && g2.th[u] == g.th[u],
        if post.threads[t].pc < ctx.plan.pcs.loop_hdr_pc as nat {
            tc_th_prologue_ok(ctx, post, g2, t)
        } else {
            post.threads[t].pc == ctx.plan.pcs.loop_hdr_pc as nat && tc_th_persist_ok(ctx, post, g2, t) && tc_th_loop_ok(ctx, post, g2, t)
        },
    ensures
        tc_inv_threads(ctx, post, g2),
{
    lemma_prologue_geo_facts(ctx);
    lemma_prologue_loop_pcs(ctx);
    reveal(tc_inv_threads);
    assert forall|u: int| 0 <= u < ctx.n_threads() implies {
        let upc = (#[trigger] post.threads[u]).pc;
        if upc < ctx.plan.pcs.loop_hdr_pc as nat { tc_th_prologue_ok(ctx, post, g2, u) }
        else if upc < ctx.plan.pcs.loop_exit_pc as nat { tc_th_persist_ok(ctx, post, g2, u) && tc_th_loop_ok(ctx, post, g2, u) }
        else { tc_th_persist_ok(ctx, post, g2, u) && tc_th_epi_ok(ctx, post, g2, u) }
    } by {
        if u != t { lemma_tc_th_unchanged_ok(ctx, pre, post, g, g2, u); }
    }
}

/// Isolated segment-end symbolic validity check (zero `CtaState`/`tc_inv_*`).
proof fn lemma_prologue_seg_some(ctx: TcCtaCtx, seg_lo: int, seg_hi: int, sf_base: TcSymView)
    requires ctx.wf(),
        (seg_lo == 0 && seg_hi == ctx.pm.init_if_pc as int) || (seg_lo == ctx.pm.bar0_pc as int + 1 && seg_hi == ctx.pm.load_if_pc as int)
            || (seg_lo == ctx.pm.q_wait_pc as int + 3 && seg_hi == ctx.pm.loop_hdr_pc as int),
        tc_prologue_sf_at(ctx, seg_lo as nat) == Some(sf_base),
    ensures tc_sym_run_spec(ctx.geo(), ctx.lines(), seg_lo, seg_hi, sf_base) is Some,
{ lemma_plan_extract_prologue(ctx); reveal(tc_prologue_valid); reveal(tc_prologue_sf_at); }

/// Isolated loop-entry register validity check (zero `CtaState`/`tc_inv_*`).
proof fn lemma_prologue_loop_entry_regs(ctx: TcCtaCtx, sf_nx: TcSymView)
    requires ctx.wf(), tc_prologue_sf_at(ctx, ctx.pm.loop_hdr_pc as nat) == Some(sf_nx),
    ensures tc_loop_entry_regs_ok(ctx.geo(), &ctx.plan.regs, sf_nx),
{ lemma_prologue_pc_order(ctx); lemma_plan_extract_prologue(ctx); reveal(tc_prologue_valid); reveal(tc_prologue_sf_at); }

/// Preservation and uniqueness of any pure symbolic prologue step.
pub proof fn lemma_prologue_sym_step(ctx: TcCtaCtx, pre: CtaState, post: CtaState, g: TcCtaGhost, t: int) -> (g2: TcCtaGhost)
    requires
        ctx.wf(), tc_cta_inv(ctx, pre, g),
        0 <= t < ctx.n_threads() && pre.threads.len() == ctx.n_threads() && pre.pending_wgmmas.len() == 0,
        ({
            let pc = pre.threads[t].pc as int;
            let pm = &ctx.pm;
            (0 <= pc < pm.init_if_pc as int) || (pm.bar0_pc as int + 1 <= pc < pm.load_if_pc as int)
                || (pm.q_wait_pc as int + 3 <= pc < pm.loop_hdr_pc as int)
        }),
        tc_step_env(ctx).step_single(pre, post, t),
    ensures
        tc_cta_inv(ctx, post, g2),
        g2.q_phase == g.q_phase && g2.slots == g.slots && g2.vt == g.vt && g2.epi == g.epi,
        g2.row_scores == g.row_scores && g2.th[t].iter == g.th[t].iter && post.threads[t].pc == pre.threads[t].pc + 1,
        forall|u: int| 0 <= u < ctx.n_threads() && u != t ==> g2.th[u] == g.th[u],
{
    lemma_prologue_geo_facts(ctx);
    lemma_prologue_pc_order(ctx);
    lemma_plan_extract_prologue(ctx);
    let pm = &ctx.pm;
    assert(cta_state_shapes(pre, ctx.n_threads()) && g.th.len() == ctx.n_threads() && g.slots.len() == ctx.geo().stages as nat
        && spec_state_well_formed(pre.threads[t]) && spec_state_reg_counts_match(pre.threads[t], &ctx.p)
        && g.th[t].slot_laps.len() == ctx.geo().stages as nat && g.th[t].empty_laps.len() == ctx.geo().stages as nat
        && g.th[t].s1_dots.len() == ctx.geo().s_reg_count() && g.th[t].s_scaled.len() == ctx.geo().s_reg_count()
        && g.th[t].p_f32.len() == ctx.geo().s_reg_count() && g.th[t].p_bf16.len() == ctx.geo().s_reg_count()
        && g.th[t].o_acc.len() == ctx.geo().o_reg_count() && g.th[t].o_tile.len() == ctx.geo().o_reg_count()
        && g.th[t].o_norm_f32.len() == ctx.geo().o_reg_count() && g.th[t].o_out_bf16.len() == ctx.geo().o_reg_count()) by { reveal(tc_inv_shapes); }
    let pc = pre.threads[t].pc as int;
    assert(tc_th_prologue_ok(ctx, pre, g, t)) by { reveal(tc_inv_threads); assert(pre.threads[t].pc < ctx.plan.pcs.loop_hdr_pc as nat); }
    let (seg_lo, seg_hi, sf_base) = lemma_prologue_sf_at_seg(ctx, pc);
    lemma_prologue_seg_some(ctx, seg_lo, seg_hi, sf_base);
    let (sf_pc, sf_nx) = lemma_tc_sym_run_step(ctx.geo(), ctx.lines(), seg_lo, pc, seg_hi, sf_base);
    let p_det = lemma_tc_sym_step_sound(ctx, pre, t, sf_pc, sf_nx);
    assert(post == p_det);
    assert(spec_state_well_formed(post.threads[t]) && spec_state_reg_counts_match(post.threads[t], &ctx.p)
        && post.threads[t].mem == pre.threads[t].mem) by {
        reveal(cta_step_single_thread);
        lemma_step_result_well_formed(ctx.lines(), ctx.members()[t], pre.threads[t]);
    }
    let g2 = if pc + 1 == pm.loop_hdr_pc as int {
        lemma_prologue_loop_entry_regs(ctx, sf_nx);
        lemma_prologue_single_frame(ctx, pre, post, g, g, t);
        let gt_loop = lemma_prologue_to_loop(ctx, post, g, t, sf_nx);
        TcCtaGhost { th: g.th.update(t, gt_loop), ..g }
    } else { g };
    lemma_prologue_single_frame(ctx, pre, post, g, g2, t);
    lemma_sym_threads_update(ctx, pre, post, g, g2, t);
    g2
}

} // verus!
