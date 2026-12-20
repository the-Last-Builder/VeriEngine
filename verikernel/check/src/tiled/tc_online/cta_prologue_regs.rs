//! Initial accumulators and persistent register values at loop entry.
use super::cta_ctx::*;
use super::cta_ctx_math::*;
use super::cta_inv::*;
use super::cta_prologue_aux::*;
use super::cta_sym_aux::*;
use super::error_p_rescale::*;
use super::plan_extract::*;
use super::plan_prologue::*;
use super::plan_sym::*;
use super::plan_types::*;
use super::types::*;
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
pub(super) proof fn lemma_prologue_init_o_acc(
    ctx: TcCtaCtx,
    st: CtaState,
    g: TcCtaGhost,
    t: int,
) -> (o_acc: Seq<TcOnlineAccState>)
    requires
        ctx.wf(),
        tc_inv_shapes(ctx, st, g),
        0 <= t < ctx.n_threads(),
        st.threads.len() == ctx.n_threads() && st.ideal_regs.len() == ctx.n_threads(),
        spec_current_f(st.threads[t], ctx.plan.regs.m0) == Ok(0xc180_0000),
        spec_current_f(st.threads[t], ctx.plan.regs.m1) == Ok(0xc180_0000),
        spec_current_f(st.threads[t], ctx.plan.regs.l0) == Ok(0),
        spec_current_f(st.threads[t], ctx.plan.regs.l1) == Ok(0),
        ideal_reg(
            st.threads[t],
            IdealValues { regs: st.ideal_regs[t], words: st.global_ideal },
            ctx.plan.regs.m0,
        ) == Some(Cut::point(-16real)),
        ideal_reg(
            st.threads[t],
            IdealValues { regs: st.ideal_regs[t], words: st.global_ideal },
            ctx.plan.regs.m1,
        ) == Some(Cut::point(-16real)),
        ideal_reg(
            st.threads[t],
            IdealValues { regs: st.ideal_regs[t], words: st.global_ideal },
            ctx.plan.regs.l0,
        ) == Some(Cut::point(0real)),
        ideal_reg(
            st.threads[t],
            IdealValues { regs: st.ideal_regs[t], words: st.global_ideal },
            ctx.plan.regs.l1,
        ) == Some(Cut::point(0real)),
        forall|oi: int|
            0 <= oi < ctx.geo().o_reg_count() as int ==> spec_current_f(
                st.threads[t],
                #[trigger] ctx.plan.regs.o_regs@[oi],
            ) == Ok(0) && ideal_reg(
                st.threads[t],
                IdealValues { regs: st.ideal_regs[t], words: st.global_ideal },
                ctx.plan.regs.o_regs@[oi],
            ) == Some(Cut::point(0real)),
    ensures
        o_acc.len() == ctx.geo().o_reg_count(),
        forall|oi: int|
            #![trigger o_acc[oi]]
            0 <= oi < ctx.geo().o_reg_count() as int ==> {
                let regs = &ctx.plan.regs;
                let th = st.threads[t];
                let row = tc_o_row(ctx, t, oi);
                let col = tc_o_col(ctx, t, oi);
                let rv = ctx.row_vecs(row, col, g.row_scores[row - ctx.q_cta_row0()]);
                let acc = o_acc[oi];
                let m_r = if (oi % 4) < 2 {
                    regs.m0
                } else {
                    regs.m1
                };
                let l_r = if (oi % 4) < 2 {
                    regs.l0
                } else {
                    regs.l1
                };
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
    assert(Storage::F32.finite(0xc180_0000) && Storage::F32.decode(0xc180_0000) == -16real)
        by (compute);
    lemma_point(-16real);
    lemma_point(0real);
    let init_acc = TcOnlineAccState {
        t: 0,
        k_done: 0,
        m_word: 0xc180_0000,
        m_ideal: Cut::point(-16real),
        num_word: 0,
        mass_word: 0,
        mass_ge_one: false,
    };
    let o_acc = Seq::new(geo.o_reg_count(), |_: int| init_acc);
    assert forall|oi: int| 0 <= oi < geo.o_reg_count() as int implies {
        let row = tc_o_row(ctx, t, oi);
        let col = tc_o_col(ctx, t, oi);
        let rv = ctx.row_vecs(row, col, g.row_scores[row - q_cta]);
        tc_online_acc_inv(rv, #[trigger] o_acc[oi]) && rv.samples().fold(0, 0, Cut::point(-16real))
            == verimath_model::analysis::exponential::weighted::Totals::zero()
    } by {
        let row = tc_o_row(ctx, t, oi);
        let col = tc_o_col(ctx, t, oi);
        let r_loc = row - q_cta;
        assert(0 <= ctx.t_wg(t) < geo.n_wgs as int && 0 <= ctx.t_warp(t) < 4 && 0 <= ctx.t_lane(t)
            < 32);
        assert(0 <= r_loc < geo.br as int && 0 <= col < geo.feat_dim as int);
        lemma_tc_row_vecs_valid(ctx, g.row_scores, r_loc, col);
        lemma_tc_online_init(
            ctx.row_vecs(row, col, g.row_scores[r_loc]),
            0xc180_0000,
            Cut::point(-16real),
        );
    }
    o_acc
}

/// Pure helper: extract initial float values `m0=m1=-16`, `l0=l1=o=0` from `sf3`.
pub(super) proof fn lemma_to_loop_init_floats(ctx: TcCtaCtx, st: CtaState, t: int, sf3: TcSymView)
    requires
        ctx.wf(),
        0 <= t < ctx.n_threads(),
        st.threads.len() == ctx.n_threads() && st.ideal_regs.len() == ctx.n_threads(),
        spec_state_reg_counts_match(st.threads[t], &ctx.p),
        tc_loop_entry_regs_ok(ctx.geo(), &ctx.plan.regs, sf3),
        tc_sym_agrees(
            ctx.geo(),
            &ctx.l,
            ctx.place(),
            ctx.members()[t],
            sf3,
            st.threads[t],
            st.ideal_regs[t],
        ),
    ensures
        spec_current_f(st.threads[t], ctx.plan.regs.m0) == Ok(0xc180_0000),
        spec_current_f(st.threads[t], ctx.plan.regs.m1) == Ok(0xc180_0000),
        spec_current_f(st.threads[t], ctx.plan.regs.l0) == Ok(0),
        spec_current_f(st.threads[t], ctx.plan.regs.l1) == Ok(0),
        ideal_reg(
            st.threads[t],
            IdealValues { regs: st.ideal_regs[t], words: st.global_ideal },
            ctx.plan.regs.m0,
        ) == Some(Cut::point(-16real)),
        ideal_reg(
            st.threads[t],
            IdealValues { regs: st.ideal_regs[t], words: st.global_ideal },
            ctx.plan.regs.m1,
        ) == Some(Cut::point(-16real)),
        ideal_reg(
            st.threads[t],
            IdealValues { regs: st.ideal_regs[t], words: st.global_ideal },
            ctx.plan.regs.l0,
        ) == Some(Cut::point(0real)),
        ideal_reg(
            st.threads[t],
            IdealValues { regs: st.ideal_regs[t], words: st.global_ideal },
            ctx.plan.regs.l1,
        ) == Some(Cut::point(0real)),
        forall|oi: int|
            0 <= oi < ctx.geo().o_reg_count() as int ==> spec_current_f(
                st.threads[t],
                #[trigger] ctx.plan.regs.o_regs@[oi],
            ) == Ok(0) && ideal_reg(
                st.threads[t],
                IdealValues { regs: st.ideal_regs[t], words: st.global_ideal },
                ctx.plan.regs.o_regs@[oi],
            ) == Some(Cut::point(0real)),
{
    lemma_prologue_geo_facts(ctx);
    let regs = &ctx.plan.regs;
    reveal(tc_loop_entry_regs_ok);
    reveal(tc_sym_agrees);
    reveal(vstd::arithmetic::power::pow);
    assert(Storage::F32.decode(0) == 0real && Storage::F32.decode(0xc180_0000) == -16real)
        by (compute);
    assert(sf3.f[regs.m0.id as int] == (TcSymF32::ConstBits { bits: 0xc180_0000 })
        && sf3.f[regs.m1.id as int] == (TcSymF32::ConstBits { bits: 0xc180_0000 })
        && sf3.f[regs.l0.id as int] == (TcSymF32::ConstBits { bits: 0 }) && sf3.f[regs.l1.id as int]
        == (TcSymF32::ConstBits { bits: 0 }));
    assert forall|oi: int| 0 <= oi < ctx.geo().o_reg_count() as int implies spec_current_f(
        st.threads[t],
        #[trigger] regs.o_regs@[oi],
    ) == Ok(0) && ideal_reg(
        st.threads[t],
        IdealValues { regs: st.ideal_regs[t], words: st.global_ideal },
        regs.o_regs@[oi],
    ) == Some(Cut::point(0real)) by {
        assert(sf3.f[regs.o_regs@[oi].id as int] == (TcSymF32::ConstBits { bits: 0 }));
    }
}

/// Helper: common persistent registers from `sf3` at `loop_hdr_pc` (zero `tc_sym_agrees` reveal).
pub(super) proof fn lemma_to_loop_persist_common(
    ctx: TcCtaCtx,
    st: CtaState,
    t: int,
    sf3: TcSymView,
)
    requires
        ctx.wf(),
        0 <= t < ctx.n_threads(),
        st.threads.len() == ctx.n_threads() && st.ideal_regs.len() == ctx.n_threads(),
        tc_loop_entry_regs_ok(ctx.geo(), &ctx.plan.regs, sf3),
        tc_sym_agrees(
            ctx.geo(),
            &ctx.l,
            ctx.place(),
            ctx.members()[t],
            sf3,
            st.threads[t],
            st.ideal_regs[t],
        ),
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
            &&& (geo.d_halves == 2 ==> regs.d64 is Some && spec_current_r(th, regs.d64->Some_0)
                == Ok(64))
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
        requires
            2 <= geo.stages <= 8,
            geo.bc == 32 || geo.bc == 64,
    ;
    assert(((geo.stages - 1) * geo.bc) as u32 as int == ((geo.stages - 1) * geo.bc) as int);
    assert(ctx.members()[t].params_u64.dom().contains(geo.k_param_id)
        && ctx.members()[t].params_u64.dom().contains(geo.v_param_id));
    assert(tc_p_slot(geo.stages as nat, 0) == (geo.stages - 1) as nat && tc_p_par(
        geo.stages as nat,
        0,
    ) == 1nat && tc_k_prod(geo.stages as nat, geo.bc as nat, 0) == ((geo.stages - 1)
        * geo.bc) as nat) by {
        lemma_small_mod((geo.stages - 1) as nat, geo.stages as nat);
        lemma_basic_div((geo.stages - 1) as int, geo.stages as int);
    }
    let wg_id = ctx.t_wg(t);
    assert(wg_id == 0 || wg_id == 1);
    assert(wg_id * (geo.q_wg_bytes as int) == (if wg_id == 0 {
        0
    } else {
        geo.q_wg_bytes as int
    })) by (nonlinear_arith)
        requires
            wg_id == 0 || wg_id == 1,
    ;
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
    if geo.d_halves == 2 {
        let _ = lemma_sym_get_r(ctx, t, sf3, th, ir, regs.d64->Some_0);
    }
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
pub(super) proof fn lemma_to_loop_persist_backend(
    ctx: TcCtaCtx,
    st: CtaState,
    t: int,
    sf3: TcSymView,
)
    requires
        ctx.wf(),
        0 <= t < ctx.n_threads(),
        st.threads.len() == ctx.n_threads() && st.ideal_regs.len() == ctx.n_threads(),
        tc_loop_entry_regs_ok(ctx.geo(), &ctx.plan.regs, sf3),
        tc_sym_agrees(
            ctx.geo(),
            &ctx.l,
            ctx.place(),
            ctx.members()[t],
            sf3,
            st.threads[t],
            st.ideal_regs[t],
        ),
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
                    &&& regs.gwarp is Some && spec_current_r(th, regs.gwarp->Some_0) == Ok(
                        ctx.t_gwarp(t),
                    )
                    &&& regs.dst_row_lane is Some && spec_current_r(th, regs.dst_row_lane->Some_0)
                        == Ok((lane % 8) + (lane / 16) * 8)
                    &&& regs.dst_col_lane is Some && spec_current_r(th, regs.dst_col_lane->Some_0)
                        == Ok(((lane / 8) % 2) * 16)
                    &&& regs.dq0 is Some && spec_current_rd(th, regs.dq0->Some_0) == Ok(
                        encode_general_wgmma_desc(
                            ctx.q_tile_addr(wg_id, 0),
                            16,
                            1024,
                            SwizzleKind::Xor128B,
                        ),
                    )
                    &&& (geo.d_halves == 2 ==> regs.dq1 is Some && spec_current_rd(
                        th,
                        regs.dq1->Some_0,
                    ) == Ok(
                        encode_general_wgmma_desc(
                            ctx.q_tile_addr(wg_id, 1),
                            16,
                            1024,
                            SwizzleKind::Xor128B,
                        ),
                    ))
                    &&& regs.dvt0 is Some && spec_current_rd(th, regs.dvt0->Some_0) == Ok(
                        encode_general_wgmma_desc(ctx.vt_base(), 16, 1024, SwizzleKind::Xor128B),
                    )
                },
                TcBackend::MmaSync => {
                    &&& regs.row1_glob is Some && spec_current_r(th, regs.row1_glob->Some_0) == Ok(
                        ctx.t_row1(t),
                    )
                    &&& regs.warp_row is Some && spec_current_r(th, regs.warp_row->Some_0) == Ok(
                        warp * 16 + (lane % 16),
                    )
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
            if geo.d_halves == 2 {
                let _ = lemma_sym_get_rd(ctx, t, sf3, th, ir, regs.dq1->Some_0);
            }
            let _ = lemma_sym_get_rd(ctx, t, sf3, th, ir, regs.dvt0->Some_0);
        },
        TcBackend::MmaSync => {
            let _ = lemma_sym_get_r(ctx, t, sf3, th, ir, regs.row1_glob->Some_0);
            let _ = lemma_sym_get_r(ctx, t, sf3, th, ir, regs.warp_row->Some_0);
        },
    }
}

} // verus!
