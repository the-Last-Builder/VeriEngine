//! Subtract, convert the exponent base, update each maximum, and multiply the running accumulators.
use super::cta_ctx::*;
use super::cta_exec_f32::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_prologue_layout::*;
use super::cta_rescaling_assembly::*;
use super::cta_rescaling_factor::*;
use super::cta_rescaling_float_frame::*;
use super::cta_rescaling_gather::*;
use super::cta_rescaling_inv::*;
use super::cta_rescaling_plan::*;
use super::cta_rescaling_reduce::*;
use super::cta_rescaling_regs::*;
use super::cta_rescaling_running::*;
use super::cta_rescaling_scope::*;
use super::cta_rescaling_sum_exec::*;
use super::cta_rescaling_tile::*;
use super::cta_rescaling_weight_mask::*;
use super::cta_sym_aux::*;
use super::cta_wgmma_seq::*;
use super::error_p_rescale::*;
use super::plan_types::*;
use super::types::*;
use verikernel_model::hardware::scalar::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::*;
use verimath_check::model_proofs::analysis::addition::*;
use verimath_check::model_proofs::analysis::exponential::*;
use verimath_check::model_proofs::analysis::ring::*;
use verimath_check::model_proofs::analysis::weighted::*;
use verimath_model::analysis::Cut;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

pub open spec fn alpha_input(x: RescalingLane, rb: int) -> ExpInput {
    let a = x.gt.o_acc[2 * rb];
    let v = x.gt.o_tile[2 * rb];
    ExpInput { a: a.m_word, b: v.m_new, ia: a.m_ideal, ib: v.m_new_ideal }
}

pub open spec fn alpha_regs(ctx: TcCtaCtx, rb: int) -> (RegF32, RegF32, RegF32) {
    let regs = &ctx.plan.regs;
    let f = ctx.plan.lp.f_sc;
    (
        f[rb + 2],
        if rb == 0 {
            regs.m0
        } else {
            regs.m1
        },
        f[rb],
    )
}

pub open spec fn alpha_live(ctx: TcCtaCtx, x: RescalingLane, rb: int) -> bool {
    let e = alpha_input(x, rb);
    let r = alpha_regs(ctx, rb);
    let d = x.th.pc as int - ctx.plan.pcs.rescale_pc;
    let k = d - 2 - 3 * rb;
    &&& (0 <= k < 3 ==> {
        &&& e.valid()
        &&& if k == 0 {
            &&& spec_current_f(x.th, r.1) == Ok(e.a) && ideal_reg(x.th, x.iv, r.1) == Some(e.ia)
            &&& spec_current_f(x.th, r.2) == Ok(e.b) && ideal_reg(x.th, x.iv, r.2) == Some(e.ib)
        } else {
            &&& (spec_current_f(x.th, r.0) matches Ok(w) && e.accepts(ctx.l.target_arch, k, w))
            &&& ideal_reg(x.th, x.iv, r.0) == Some(e.ideal(k))
        }
    })
    &&& (3 <= k ==> e.valid() && alpha_ok(e.a, e.b, x.gt.o_tile[2 * rb].alpha))
}

pub open spec fn product_cell(ctx: TcCtaCtx, x: RescalingLane, t: int, i: int) -> bool {
    let rb = tc_s_row_bit(i);
    let a = x.gt.o_acc[i];
    let v = x.gt.o_tile[2 * rb];
    let rv = output_row(ctx, x, t, i);
    let d = x.th.pc as int - ctx.plan.pcs.rescale_pc;
    let m = running_register(ctx, rb);
    let w = x.gt.o_tile[i];
    let base = x.gt.o_acc[2 * rb];
    let bc = ctx.geo().bc as nat;
    let o = ctx.plan.regs.o_regs@[i];
    &&& (d > rb ==> {
        &&& w.lo == (x.gt.iter * bc) as int && w.hi == ((x.gt.iter + 1) * bc) as int
        &&& w.m_new == v.m_new && w.m_new_ideal == v.m_new_ideal
    })
    &&& (d > 4 + 3 * rb ==> w.alpha == v.alpha)
    &&& (d >= 8 ==> {
        &&& 0 <= a.t < rv.base.t_max as int <= 128
        &&& a.m_word == base.m_word && a.m_ideal == base.m_ideal
        &&& a.mass_word == base.mass_word && a.k_done == w.lo
        &&& if d <= 10 + rb {
            &&& spec_current_f(x.th, m) == Ok(a.mass_word)
            &&& ideal_reg(x.th, x.iv, m) == Some(rv.samples().fold(0, a.k_done, a.m_ideal).mass)
        } else {
            &&& w.mass_rescaled == v.mass_rescaled
            &&& spec_current_f(x.th, m) == Ok(w.mass_rescaled)
            &&& ideal_reg(x.th, x.iv, m) == Some(rv.samples().fold(0, a.k_done, v.m_new_ideal).mass)
            &&& mul_rn_f32(ctx.l.target_arch, a.mass_word, v.alpha).allows(w.mass_rescaled)
        }
        &&& if d <= 12 + i {
            &&& spec_current_f(x.th, o) == Ok(a.num_word)
            &&& ideal_reg(x.th, x.iv, o) == Some(
                rv.samples().fold(0, a.k_done, a.m_ideal).numerator,
            )
        } else {
            &&& spec_current_f(x.th, o) == Ok(w.num_rescaled)
            &&& ideal_reg(x.th, x.iv, o) == Some(
                rv.samples().fold(0, a.k_done, v.m_new_ideal).numerator,
            )
            &&& mul_rn_f32(ctx.l.target_arch, a.num_word, v.alpha).allows(w.num_rescaled)
        }
    })
}

pub open spec fn factor_row(ctx: TcCtaCtx, x: RescalingLane, rb: int) -> bool {
    let e = alpha_input(x, rb);
    let r = alpha_regs(ctx, rb);
    let v = x.gt.o_tile[2 * rb];
    let d = x.th.pc as int - ctx.plan.pcs.rescale_pc;
    let m = if d <= 8 + rb {
        r.2
    } else {
        r.1
    };
    &&& alpha_live(ctx, x, rb)
    &&& (d > rb ==> {
        &&& e.valid()
        &&& spec_current_f(x.th, m) == Ok(v.m_new)
        &&& ideal_reg(x.th, x.iv, m) == Some(v.m_new_ideal)
        &&& (d > 4 + 3 * rb ==> spec_current_f(x.th, r.0) == Ok(v.alpha) && ideal_reg(
            x.th,
            x.iv,
            r.0,
        ) == Some(e.ideal(3)))
    })
}

pub open spec fn factor_ready(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, t: int) -> bool {
    &&& scalar_ready(ctx, st, g, t) && tc_inv_threads(ctx, st, g) && tc_rescaling_max_ok(
        ctx,
        st,
        g,
        t,
    )
    &&& ctx.plan.pcs.rescale_pc + 2 <= st.threads[t].pc < ctx.plan.pcs.ex2_pc
}

#[verifier::rlimit(20)]
pub proof fn lemma_alpha_step(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost, t: int, rb: int) -> (out:
    (CtaState, int))
    requires
        factor_ready(ctx, pre, g, t),
        rb == 0 || rb == 1,
        0 <= pre.threads[t].pc as int - ctx.plan.pcs.rescale_pc - 2 - 3 * rb < 3,
    ensures
        ({
            let e = alpha_input(rescaling_lane(pre, g, t), rb);
            let r = alpha_regs(ctx, rb);
            let k = pre.threads[t].pc as int - ctx.plan.pcs.rescale_pc - 2 - 3 * rb;
            &&& scalar_next(ctx, pre, out.0, t)
            &&& f32_write(pre, out.0, t, r.0, out.1, e.ideal(k + 1))
            &&& e.accepts(ctx.l.target_arch, k + 1, out.1)
            &&& ideal_reg(out.0.threads[t], rescaling_lane(out.0, g, t).iv, r.0) == Some(
                e.ideal(k + 1),
            )
        }),
{
    hide(ExpInput::accepts);
    lemma_rescaling_plan(ctx);
    lemma_prologue_geo_facts(ctx);
    lemma_rescaling_member(ctx, t);
    lemma_rescaling_shared(ctx);
    reveal(tc_inv_shapes);
    reveal(tc_regs_disjoint);
    let x = rescaling_lane(pre, g, t);
    let k = x.th.pc as int - ctx.plan.pcs.rescale_pc - 2 - 3 * rb;
    let r = alpha_regs(ctx, rb);
    let e = alpha_input(x, rb);
    assert(alpha_live(ctx, x, rb)) by {
        reveal(lane_max_ok);
        if rb == 0 {
        } else {
        }
    }
    if rb == 0 {
    } else {
    }
    if k == 0 {
    } else if k == 1 {
    } else {
    }
    assert(ctx.lines()[x.th.pc as int] == (FlatPtxLine::Inst { inst: exp_instruction(r, k) }));
    if k == 0 {
        reveal(ExpInput::accepts);
    }
    lemma_exp_step(tc_step_env(ctx), pre, t, r, e, k)
}

#[verifier::rlimit(20)]
pub proof fn lemma_move_max(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost, t: int, rb: int) -> (post:
    CtaState)
    requires
        factor_ready(ctx, pre, g, t),
        rb == 0 || rb == 1,
        pre.threads[t].pc == ctx.plan.pcs.rescale_pc + 8 + rb,
    ensures
        scalar_next(ctx, pre, post, t),
        post.threads[t].pc == pre.threads[t].pc + 1,
        ({
            let r = alpha_regs(ctx, rb).1;
            let v = g.th[t].o_tile[2 * rb];
            &&& float_only(rescaling_lane(pre, g, t), rescaling_lane(post, g, t), r)
            &&& spec_current_f(post.threads[t], r) == Ok(v.m_new)
            &&& ideal_reg(post.threads[t], rescaling_lane(post, g, t).iv, r) == Some(v.m_new_ideal)
        }),
{
    hide(product_cell);
    hide(alpha_live);
    hide(maximum_over);
    lemma_rescaling_plan(ctx);
    lemma_prologue_geo_facts(ctx);
    lemma_rescaling_registers(ctx);
    lemma_rescaling_shared(ctx);
    reveal(tc_inv_shapes);
    let x = rescaling_lane(pre, g, t);
    assert(factor_row(ctx, x, rb)) by {
        reveal(lane_max_ok);
        if rb == 0 {
        } else {
        }
    }
    let r = alpha_regs(ctx, rb);
    let v = g.th[t].o_tile[2 * rb];
    if rb == 0 {
    } else {
    }
    assert(spec_current_f(x.th, r.2) == Ok(v.m_new));
    assert(ideal_reg(x.th, x.iv, r.2) == Some(v.m_new_ideal));
    let post = lemma_exec_mov_f32(tc_step_env(ctx), pre, t, r.1, v.m_new);
    lemma_float_only(ctx, pre, post, (g, g), t, r.1);
    post
}

pub open spec fn product_register(ctx: TcCtaCtx, i: int, mass: bool) -> RegF32 {
    if mass {
        running_register(ctx, tc_s_row_bit(i))
    } else {
        ctx.plan.regs.o_regs@[i]
    }
}

pub open spec fn product_ideal(
    rv: TcStage1RowVecs,
    a: TcOnlineAccState,
    mi: Cut,
    mass: bool,
) -> Cut {
    let p = rv.samples().fold(0, a.k_done, mi);
    if mass {
        p.mass
    } else {
        p.numerator
    }
}

proof fn lemma_product_value(
    rv: TcStage1RowVecs,
    a: TcOnlineAccState,
    v: TcBf16TileStep,
    mass: bool,
) -> (w: int)
    requires
        rv.valid(),
        tc_online_acc_inv(rv, a),
        0 <= a.t < rv.base.t_max as int <= 128,
        Storage::F32.finite(v.m_new),
        v.m_new_ideal.wf(),
        -16real <= Storage::F32.decode(a.m_word) <= Storage::F32.decode(v.m_new) <= 16real,
        alpha_ok(a.m_word, v.m_new, v.alpha),
    ensures
        mul_rn_f32(
            rv.base.arch,
            if mass {
                a.mass_word
            } else {
                a.num_word
            },
            v.alpha,
        ).allows(w),
        product_ideal(rv, a, a.m_ideal, mass).mul(a.m_ideal.sub(v.m_new_ideal).exp())
            == product_ideal(rv, a, v.m_new_ideal, mass),
{
    lemma_tc_online_rescale_step(rv, a, v.m_new, v.m_new_ideal, v.alpha);
    lemma_rescaling_samples(rv);
    reveal(tc_online_acc_inv);
    let xs = rv.samples();
    let m = v.m_new_ideal;
    lemma_sub(a.m_ideal, m);
    lemma_exp(a.m_ideal.sub(m));
    lemma_fold(xs, 0, a.k_done, a.m_ideal);
    lemma_shift(xs, 0, a.k_done, a.m_ideal, m);
    lemma_mul(product_ideal(rv, a, a.m_ideal, mass), a.m_ideal.sub(m).exp());
    if mass {
        choose|w: int| #[trigger] mul_rn_f32(rv.base.arch, a.mass_word, v.alpha).allows(w)
    } else {
        choose|w: int| #[trigger] mul_rn_f32(rv.base.arch, a.num_word, v.alpha).allows(w)
    }
}

#[verifier::rlimit(20)]
proof fn lemma_product_inputs(
    ctx: TcCtaCtx,
    pre: CtaState,
    g: TcCtaGhost,
    t: int,
    i: int,
    mass: bool,
) -> (w: int)
    requires
        factor_ready(ctx, pre, g, t),
        0 <= i < ctx.geo().o_reg_count(),
        if mass {
            (i == 0 || i == 2) && pre.threads[t].pc == ctx.plan.pcs.rescale_pc + 10 + i / 2
        } else {
            pre.threads[t].pc == ctx.plan.pcs.rescale_pc + 12 + i
        },
    ensures
        ({
            let x = rescaling_lane(pre, g, t);
            let rv = output_row(ctx, x, t, i);
            let f = product_register(ctx, i, mass);
            let b = alpha_regs(ctx, tc_s_row_bit(i)).0;
            let a = x.gt.o_acc[i];
            let v = x.gt.o_tile[2 * tc_s_row_bit(i)];
            let val = if mass {
                a.mass_word
            } else {
                a.num_word
            };
            &&& spec_current_f(x.th, f) == Ok(val)
            &&& spec_current_f(x.th, b) == Ok(v.alpha)
            &&& ideal_reg(x.th, x.iv, f) == Some(product_ideal(rv, a, a.m_ideal, mass))
            &&& ideal_reg(x.th, x.iv, b) == Some(a.m_ideal.sub(v.m_new_ideal).exp())
            &&& product_ideal(rv, a, a.m_ideal, mass).mul(a.m_ideal.sub(v.m_new_ideal).exp())
                == product_ideal(rv, a, v.m_new_ideal, mass)
            &&& mul_rn_f32(ctx.l.target_arch, val, v.alpha).allows(w)
        }),
{
    hide(mul_rn_f32);
    hide(alpha_ok);
    hide(ExpInput::accepts);
    hide(maximum_over);
    hide(product_ideal);
    lemma_rescaling_plan(ctx);
    reveal(tc_inv_threads);
    let x = rescaling_lane(pre, g, t);
    let rb = tc_s_row_bit(i);
    let f = product_register(ctx, i, mass);
    let b = alpha_regs(ctx, rb).0;
    let a = x.gt.o_acc[i];
    let v = x.gt.o_tile[2 * rb];
    let rv = output_row(ctx, x, t, i);
    assert(tc_th_loop_ok(ctx, pre, g, t) && tc_th_persist_ok(ctx, pre, g, t));
    lemma_output_valid(ctx, pre, g, t, i);
    assert(tc_online_acc_inv(rv, a)) by {
        touch(g.th[t].o_acc[i]);
    }
    assert(product_cell(ctx, x, t, i) && alpha_live(ctx, x, rb) && spec_current_f(x.th, b) == Ok(
        v.alpha,
    ) && ideal_reg(x.th, x.iv, b) == Some(a.m_ideal.sub(v.m_new_ideal).exp())) by {
        reveal(lane_max_ok);
        assert(product_cell(ctx, x, t, i));
        if rb == 0 {
        } else {
        }
    }
    let w = lemma_product_value(rv, a, v, mass);
    let val = if mass {
        a.mass_word
    } else {
        a.num_word
    };
    assert(spec_current_f(x.th, f) == Ok(val));
    assert(ideal_reg(x.th, x.iv, f) == Some(product_ideal(rv, a, a.m_ideal, mass))) by {
        reveal(product_ideal);
    }
    w
}

#[verifier::rlimit(20)]
pub proof fn lemma_product_step(
    ctx: TcCtaCtx,
    pre: CtaState,
    g: TcCtaGhost,
    t: int,
    i: int,
    mass: bool,
) -> (out: (CtaState, int))
    requires
        factor_ready(ctx, pre, g, t),
        0 <= i < ctx.geo().o_reg_count(),
        if mass {
            (i == 0 || i == 2) && pre.threads[t].pc == ctx.plan.pcs.rescale_pc + 10 + i / 2
        } else {
            pre.threads[t].pc == ctx.plan.pcs.rescale_pc + 12 + i
        },
    ensures
        ({
            let x = rescaling_lane(pre, g, t);
            let rv = output_row(ctx, x, t, i);
            let a = x.gt.o_acc[i];
            let v = x.gt.o_tile[2 * tc_s_row_bit(i)];
            &&& scalar_next(ctx, pre, out.0, t)
            &&& f32_write(
                pre,
                out.0,
                t,
                product_register(ctx, i, mass),
                out.1,
                product_ideal(rv, a, v.m_new_ideal, mass),
            )
            &&& mul_rn_f32(
                ctx.l.target_arch,
                if mass {
                    a.mass_word
                } else {
                    a.num_word
                },
                v.alpha,
            ).allows(out.1)
        }),
{
    hide(mul_rn_f32);
    hide(product_ideal);
    let w = lemma_product_inputs(ctx, pre, g, t, i, mass);
    lemma_rescaling_plan(ctx);
    lemma_prologue_geo_facts(ctx);
    lemma_rescaling_registers(ctx);
    lemma_rescaling_member(ctx, t);
    lemma_rescaling_shared(ctx);
    reveal(tc_inv_shapes);
    let x = rescaling_lane(pre, g, t);
    let rb = tc_s_row_bit(i);
    let f = product_register(ctx, i, mass);
    let b = alpha_regs(ctx, rb).0;
    let a = x.gt.o_acc[i];
    let v = x.gt.o_tile[2 * rb];
    let rv = output_row(ctx, x, t, i);
    if mass {
        if rb == 0 {
        } else {
        }
    } else {
        touch(ctx.lines()[ctx.plan.pcs.rescale_pc as int + 12 + i]);
    }
    assert(ctx.lines()[x.th.pc as int] == (FlatPtxLine::Inst {
        inst: KernelInst::MulRnF32 { dst_f: f, lhs_f: f, rhs_f32: F32Operand::Reg { reg: b } },
    }));
    lemma_exec_f32_bin(tc_step_env(ctx), pre, t, f, w, product_ideal(rv, a, v.m_new_ideal, mass))
}

} // verus!
