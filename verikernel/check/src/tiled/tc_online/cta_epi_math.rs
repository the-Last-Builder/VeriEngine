//! Numerical bounds and ideal values for normalization.
use super::cta_ctx::*;
use super::cta_ctx_math::*;
use super::cta_epi_plan::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_prologue_aux::*;
use super::error_p_epilogue::*;
use super::plan_epi::*;
use super::plan_extract::*;
use super::plan_types::*;
use super::spec_nd_types::*;
use super::types::*;
use verikernel_model::hardware::scalar::packed as hw_packed;
use verikernel_model::hardware::scalar::*;
use verikernel_model::hardware::*;
use verikernel_model::ir::*;
use verikernel_model::machine::*;
use verikernel_model::satisfaction::general::*;
use verimath_check::model_proofs::analysis::weighted::*;
use verimath_check::model_proofs::analysis::*;
use verimath_model::analysis::Cut;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// Extract epilogue normalization & `epi_bar0_pc` plan facts (single reveal).
pub proof fn lemma_epi_norm_plan(ctx: TcCtaCtx)
    requires
        ctx.wf(),
    ensures
        ({
            let geo = ctx.geo();
            let regs = &ctx.plan.regs;
            let pcs = ctx.plan.pcs;
            let epi = ctx.plan.epi;
            let rcp = pcs.epi_rcp_pc as int;
            let bar0 = pcs.epi_bar0_pc as int;
            let o_len = geo.o_reg_count() as int;
            &&& regs.o_regs@.len() == o_len
            &&& pcs.loop_exit_pc as int + 1 == rcp && rcp + 3 + o_len == bar0
            &&& pcs.epi_st_pc as int == (match geo.backend {
                TcBackend::Wgmma => bar0 + 2,
                TcBackend::MmaSync => bar0 + 1,
            })
            &&& ctx.lines()[pcs.loop_exit_pc as int] is Label
            &&& ctx.lines()[rcp] == (FlatPtxLine::Inst {
                inst: KernelInst::LoadParamTensorMap {
                    dst_rd: epi.desc_o_r,
                    param_id: geo.o_param_id,
                },
            })
            &&& ctx.lines()[rcp + 1] == (FlatPtxLine::Inst {
                inst: KernelInst::RcpApproxFtzF32 { dst_f: epi.inv0_r, src_f: regs.l0 },
            })
            &&& ctx.lines()[rcp + 2] == (FlatPtxLine::Inst {
                inst: KernelInst::RcpApproxFtzF32 { dst_f: epi.inv1_r, src_f: regs.l1 },
            })
            &&& (forall|oi: int|
                #![trigger ctx.lines()[rcp + 3 + oi]]
                0 <= oi < o_len ==> {
                    let o_r = regs.o_regs@[oi];
                    let inv_r = if (oi % 4) < 2 {
                        epi.inv0_r
                    } else {
                        epi.inv1_r
                    };
                    ctx.lines()[rcp + 3 + oi] == (FlatPtxLine::Inst {
                        inst: KernelInst::MulRnF32 {
                            dst_f: o_r,
                            lhs_f: o_r,
                            rhs_f32: F32Operand::Reg { reg: inv_r },
                        },
                    })
                })
            &&& ctx.lines()[bar0] == (FlatPtxLine::Inst { inst: KernelInst::BarSync })
            &&& (geo.backend == TcBackend::Wgmma ==> regs.warp is Some && ctx.lines()[bar0 + 1] == (
            FlatPtxLine::Inst {
                inst: KernelInst::MadLoU32 {
                    dst_r: epi.warp_row_r,
                    a_r: regs.warp->Some_0,
                    b_u32: U32Operand::Imm { val: 16 },
                    c_r: regs.lane_lo16,
                },
            }))
            &&& (epi.desc_o_r.id as int) < ctx.p.reg_rd_count as int
            &&& (epi.inv0_r.id as int) < ctx.p.reg_f_count as int && (epi.inv1_r.id as int)
                < ctx.p.reg_f_count as int
            &&& epi.inv0_r.id != epi.inv1_r.id && epi.inv0_r.id != regs.l0.id && epi.inv0_r.id
                != regs.l1.id
            &&& epi.inv1_r.id != regs.l0.id && epi.inv1_r.id != regs.l1.id
            &&& (forall|oi: int|
                #![trigger regs.o_regs@[oi]]
                0 <= oi < o_len ==> {
                    let o_r = regs.o_regs@[oi];
                    &&& (o_r.id as int) < ctx.p.reg_f_count as int
                    &&& o_r.id != epi.inv0_r.id && o_r.id != epi.inv1_r.id
                    &&& o_r.id != regs.l0.id && o_r.id != regs.l1.id
                    &&& o_r.id != regs.m0.id && o_r.id != regs.m1.id
                    &&& (forall|oj: int|
                        #![trigger regs.o_regs@[oj]]
                        0 <= oj < o_len && oj != oi ==> o_r.id != regs.o_regs@[oj].id)
                })
            &&& (geo.backend == TcBackend::Wgmma ==> (epi.warp_row_r.id as int)
                < ctx.p.reg_r_count as int && !persist_r_ids(regs).contains(epi.warp_row_r.id))
            &&& (forall|t: int|
                0 <= t < ctx.n_threads() ==> (
                #[trigger] ctx.members()[t]).params_u64.dom().contains(geo.o_param_id)
                    && ctx.members()[t].target_arch == ctx.l.target_arch)
        }),
{
    lemma_prologue_geo_facts(ctx);
    lemma_epi_layout(ctx);
    lemma_epi_lines(ctx);
    lemma_epi_members(ctx);
    reveal(tc_regs_disjoint);
    reveal(tc_epilogue_valid);
    let p = ctx.plan.pcs;
    let r = p.epi_rcp_pc as int;
    assert(spec_inst_regs_and_arch_ok(
        ctx.lines()[r + 1]->Inst_inst,
        &ctx.p,
        spec_hw_profile(ctx.l.target_arch),
    ));
    assert(spec_inst_regs_and_arch_ok(
        ctx.lines()[r + 2]->Inst_inst,
        &ctx.p,
        spec_hw_profile(ctx.l.target_arch),
    ));
    if ctx.geo().backend == TcBackend::Wgmma {
        assert(spec_inst_regs_and_arch_ok(
            ctx.lines()[p.epi_bar0_pc as int + 1]->Inst_inst,
            &ctx.p,
            spec_hw_profile(ctx.l.target_arch),
        ));
    }
}

pub proof fn lemma_epi_members(ctx: TcCtaCtx)
    requires
        ctx.wf(),
    ensures
        forall|t: int|
            0 <= t < ctx.n_threads() ==> (#[trigger] ctx.members()[t]).params_u64.dom().contains(
                ctx.geo().o_param_id,
            ) && ctx.members()[t].target_arch == ctx.l.target_arch,
{
    lemma_cta_regions_valid(ctx);
    lemma_cta_ctx_coords(ctx);
    lemma_prologue_geo_facts(ctx);
    reveal(TcCtaCtx::wf);
    reveal(tc_plan_valid);
    reveal(TcGeo::valid);
    let b = ctx.n_threads() as int;
    assert(ctx.l.block[0] == ctx.geo().num_threads && ctx.l.block[1] == 1 && ctx.l.block[2] == 1);
    assert(b * 1 * 1 == b) by (nonlinear_arith);
    assert(0 <= ctx.c * b && ctx.c * b + b <= grid_threads(&ctx.l, &ctx.inp)) by (nonlinear_arith)
        requires
            0 <= ctx.c < grid_ctas(&ctx.l, &ctx.inp),
            b > 0,
            grid_threads(&ctx.l, &ctx.inp) == grid_ctas(&ctx.l, &ctx.inp) * b,
    ;
    assert forall|t: int| 0 <= t < ctx.n_threads() implies (#[trigger] ctx.members()[t]).target_arch
        == ctx.l.target_arch by {
        assert(ctx.members()[t] == ctx.grid_ctxs()[ctx.c * b + t]);
    }
}

/// Exact ideal after multiplying by the rounded reciprocal's shadow value.
proof fn lemma_epi_norm_ideal_eq(rv: TcStage1RowVecs, m_ideal: Cut)
    requires
        rv.valid(),
        m_ideal.wf(),
    ensures
        ({
            let xs = rv.samples();
            let fm = xs.fold(0, rv.base.seq_len, m_ideal);
            let f0 = xs.fold(0, rv.base.seq_len, Cut::point(0real));
            &&& fm.mass.wf() && fm.mass != Cut::point(0real) && fm.mass.above(0real)
            &&& fm.numerator.mul(Cut::point(1real).div(fm.mass)) == f0.numerator.div(f0.mass)
        }),
{
    reveal(TcStage1RowVecs::valid);
    let xs = rv.samples();
    let n = rv.base.seq_len;
    assert(xs.wf()) by {
        assert forall|j: int| 0 <= j < n implies (#[trigger] xs.scores[j]).wf()
            && xs.values[j].wf() by {
            assert(tc_scaled_score(rv.d_head, rv.base.dots[j], rv.base.scores[j]));
            lemma_point(Storage::Bf16.decode(rv.v_halves[j] as int));
        }
    }
    assert(xs.has_active(0, n));
    lemma_point(0real);
    lemma_point(1real);
    lemma_fold(xs, 0, n, m_ideal);
    lemma_normalized(xs, 0, n, m_ideal);
    lemma_normalized(xs, 0, n, Cut::point(0real));
    let fm = xs.fold(0, n, m_ideal);
    let f0 = xs.fold(0, n, Cut::point(0real));
    assert(fm.mass != Cut::point(0real)) by {
        if fm.mass == Cut::point(0real) {
            assert(Cut::point(0real).above(0real));
        }
    }
    ring::quotient::lemma_abs(fm.mass);
    positive::lemma_reciprocal(fm.mass.abs());
    addition::lemma_neg(fm.mass.abs().reciprocal());
    let f = if fm.mass.nonnegative() {
        fm.mass.abs().reciprocal()
    } else {
        fm.mass.abs().reciprocal().neg()
    };
    ring::lemma_mul_one(f);
    reveal(Cut::div);
}

#[verifier::rlimit(15)]
proof fn lemma_epi_full_row(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, t: int, oi: int)
    requires
        ctx.wf(),
        tc_cta_inv(ctx, st, g),
        0 <= t < ctx.n_threads(),
        0 <= oi < ctx.geo().o_reg_count(),
        ctx.plan.pcs.loop_exit_pc as nat <= st.threads[t].pc,
    ensures
        ({
            let row = tc_o_row(ctx, t, oi);
            let col = tc_o_col(ctx, t, oi);
            let acc = g.th[t].o_acc[oi];
            let rv = ctx.row_vecs(row, col, g.row_scores[row - ctx.q_cta_row0()]);
            &&& rv.valid() && tc_online_acc_inv(rv, acc) && acc.k_done == ctx.kv_limit()
                && acc.mass_ge_one
            &&& 0 <= row < ctx.kv_limit() <= ctx.geo().seq_len && 0 <= col < ctx.geo().feat_dim
            &&& g.row_scores[row - ctx.q_cta_row0()].len() == ctx.kv_limit()
        }),
{
    lemma_prologue_geo_facts(ctx);
    lemma_cta_ctx_coords(ctx);
    lemma_epi_layout(ctx);
    reveal(tc_inv_shapes);
    reveal(tc_inv_threads);
    let geo = ctx.geo();
    let row = tc_o_row(ctx, t, oi);
    let col = tc_o_col(ctx, t, oi);
    let acc = g.th[t].o_acc[oi];
    let rv = ctx.row_vecs(row, col, g.row_scores[row - ctx.q_cta_row0()]);

    assert(tc_th_persist_ok(ctx, st, g, t) && tc_th_epi_ok(ctx, st, g, t));
    assert(ctx.q_cta_row0() <= row < ctx.kv_limit() && 0 <= col < geo.feat_dim);
    lemma_tc_row_vecs_valid(ctx, g.row_scores, row - ctx.q_cta_row0(), col);
    lemma_fundamental_div_mod(ctx.kv_limit(), geo.bc as int);
    assert(ctx.num_iters() as int * (geo.bc as int) == ctx.kv_limit()) by (nonlinear_arith)
        requires
            ctx.kv_limit() == (geo.bc as int) * (ctx.num_iters() as int) + ctx.kv_limit() % (
            geo.bc as int),
            ctx.kv_limit() % (geo.bc as int) == 0,
    ;
    assert(g.th[t].o_acc[oi].k_done == (g.th[t].iter as int) * (geo.bc as int));
    assert(acc.k_done == ctx.kv_limit() && acc.mass_ge_one);
    assert(tc_online_acc_inv(rv, acc));
}

#[verifier::rlimit(15)]
pub proof fn lemma_epi_numerics(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, t: int, oi: int)
    requires
        ctx.wf(),
        tc_cta_inv(ctx, st, g),
        0 <= t < ctx.n_threads(),
        0 <= oi < ctx.geo().o_reg_count(),
        ctx.plan.pcs.loop_exit_pc as nat <= st.threads[t].pc,
    ensures
        ({
            let row = tc_o_row(ctx, t, oi);
            let col = tc_o_col(ctx, t, oi);
            let acc = g.th[t].o_acc[oi];
            let rv = ctx.row_vecs(row, col, g.row_scores[row - ctx.q_cta_row0()]);
            let fold = rv.samples().fold(0, acc.k_done, acc.m_ideal);
            let arch = ctx.l.target_arch;
            &&& fold.mass.wf() && fold.mass != Cut::point(0real)
            &&& fold.numerator.mul(Cut::point(1real).div(fold.mass)) == tc_out_ideal(ctx, row, col)
            &&& (exists|r: int| #[trigger] rcp_approx_ftz_f32(arch, acc.mass_word).allows(r))
            &&& (forall|r: int| #[trigger]
                rcp_approx_ftz_f32(arch, acc.mass_word).allows(r) ==> {
                    &&& (exists|q: int| #[trigger] mul_rn_f32(arch, acc.num_word, r).allows(q))
                    &&& forall|q: int| #[trigger]
                        mul_rn_f32(arch, acc.num_word, r).allows(q) ==> {
                            &&& Storage::F32.finite(q) && hw_packed::castable(q)
                            &&& forall|b: int| #[trigger]
                                cvt_rn_bf16_f32(arch, q).allows(b) ==> 0 <= b < 65536
                                    && tc_out_bf16_ok(ctx, row, col, b as u16)
                        }
                })
        }),
{
    hide(cvt_rn_bf16_f32);
    hide(mul_rn_f32);
    hide(rcp_approx_ftz_f32);
    lemma_epi_dtype(ctx);
    lemma_epi_full_row(ctx, st, g, t, oi);
    let geo = ctx.geo();
    let row = tc_o_row(ctx, t, oi);
    let col = tc_o_col(ctx, t, oi);
    let acc = g.th[t].o_acc[oi];
    let rv = ctx.row_vecs(row, col, g.row_scores[row - ctx.q_cta_row0()]);
    assert(acc.m_ideal.wf()) by {
        reveal(tc_online_acc_inv);
    }
    assert(ctx.sp().seq_len == geo.seq_len && geo.seq_len <= 4096 && ctx.sp().feat_dim
        == geo.feat_dim && real_dy(
        tc_online_budget_dy(
            geo.seq_len as u32,
            geo.max_kv_iters() as u32,
            geo.feat_dim,
            Storage::Bf16,
        ),
    ) <= real_dy(ctx.sp().abs_tol)) by {
        reveal(TcCtaCtx::wf);
        reveal(tc_plan_valid);
        reveal(TcGeo::valid);
        reveal(TcOnlineSpec::valid);
    }
    assert(rv.base.scores == g.row_scores[row - ctx.q_cta_row0()]);
    lemma_causal_truncation_eq(ctx, row, col, g.row_scores[row - ctx.q_cta_row0()]);
    lemma_epi_norm_ideal_eq(rv, acc.m_ideal);
    lemma_tc_online_epilogue(rv, acc, geo.seq_len as u32, Storage::Bf16, ctx.sp().abs_tol);
}

} // verus!
