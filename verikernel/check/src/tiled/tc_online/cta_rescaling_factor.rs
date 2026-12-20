//! The same subtract, change of base, and exponent instructions compute
//! the running scale and each unmasked weight.
use super::cta_exec_ctrl::*;
use super::cta_exec_f32::*;
use super::cta_rescaling_tile::*;
use super::plan_loop_shared::*;
use crate::model_proofs::hardware_ex2::base::*;
use crate::tiled::online::err_exp::*;
use verikernel_model::hardware::scalar::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_check::model_proofs::analysis::addition::*;
use verimath_model::analysis::Cut;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

pub ghost struct ExpInput {
    pub a: int,
    pub b: int,
    pub ia: Cut,
    pub ib: Cut,
}

impl ExpInput {
    pub open spec fn valid(self) -> bool {
        let f = Storage::F32;
        &&& f.finite(self.a) && f.finite(self.b)
        &&& -16real <= f.decode(self.a) <= f.decode(self.b) <= 16real
        &&& self.ia.wf() && self.ib.wf()
    }

    pub open spec fn ideal(self, phase: int) -> Cut {
        let diff = self.ia.sub(self.ib);
        if phase == 0 {
            self.ia
        } else if phase == 1 {
            diff
        } else if phase == 2 {
            diff.mul(Cut::point(2real).log().reciprocal())
        } else {
            diff.exp()
        }
    }

    pub open spec fn accepts(self, arch: TargetArch, phase: int, w: int) -> bool {
        if phase == 0 {
            w == self.a
        } else if phase == 1 {
            sub_rn_f32(arch, self.a, self.b).allows(w)
        } else if phase == 2 {
            exists|d: int| #[trigger]
                sub_rn_f32(arch, self.a, self.b).allows(d) && mul_rn_f32(
                    arch,
                    d,
                    TC_INV_LOG2 as int,
                ).allows(w)
        } else {
            &&& alpha_ok(self.a, self.b, w)
            &&& exists|d: int, a: int| #[trigger]
                sub_rn_f32(arch, self.a, self.b).allows(d) && #[trigger] mul_rn_f32(
                    arch,
                    d,
                    TC_INV_LOG2 as int,
                ).allows(a) && ex2_approx_ftz_f32(arch, a).allows(w)
        }
    }
}

pub open spec fn exp_instruction(r: (RegF32, RegF32, RegF32), phase: int) -> KernelInst {
    if phase == 0 {
        KernelInst::SubRnF32 { dst_f: r.0, lhs_f: r.1, rhs_f: r.2 }
    } else if phase == 1 {
        KernelInst::MulRnF32 { dst_f: r.0, lhs_f: r.0, rhs_f32: tc_inv_log2_op() }
    } else {
        KernelInst::Ex2ApproxF32 { dst_f: r.0, src_f: r.0, ftz: true }
    }
}

pub open spec fn exp_operands(
    st: CtaState,
    t: int,
    arch: TargetArch,
    r: (RegF32, RegF32, RegF32),
    x: ExpInput,
    phase: int,
) -> bool {
    let th = st.threads[t];
    let iv = IdealValues { regs: st.ideal_regs[t], words: st.global_ideal };
    let src = if phase == 0 {
        r.1
    } else {
        r.0
    };
    &&& (spec_current_f(th, src) matches Ok(w) && x.accepts(arch, phase, w))
    &&& ideal_reg(th, iv, src) == Some(x.ideal(phase))
    &&& (phase == 0 ==> spec_current_f(th, r.2) == Ok(x.b) && ideal_reg(th, iv, r.2) == Some(x.ib))
}

pub open spec fn f32_write(
    pre: CtaState,
    post: CtaState,
    t: int,
    dst: RegF32,
    w: int,
    ideal: Cut,
) -> bool {
    let th = pre.threads[t];
    &&& post.threads[t] == (ThreadState {
        scalar_ordinal: th.scalar_ordinal + 1,
        ..spec_with_pc(spec_set_f(th, dst.id, w), th.pc + 1)
    })
    &&& post.ideal_regs[t] == pre.ideal_regs[t].insert(dst.id, ideal)
    &&& post.packed_regs[t] == pre.packed_regs[t]
    &&& cta_nonbranch_frame(pre, post, t)
}

pub proof fn lemma_exp_step(
    env: CtaStepEnv,
    pre: CtaState,
    t: int,
    r: (RegF32, RegF32, RegF32),
    x: ExpInput,
    phase: int,
) -> (res: (CtaState, int))
    requires
        cta_state_shapes(pre, env.contexts.len()),
        0 <= t < env.contexts.len(),
        pre.threads[t].pc < env.lines.len(),
        r.0.id < pre.threads[t].f.len(),
        x.valid(),
        0 <= phase < 3,
        env.lines[pre.threads[t].pc as int] == (FlatPtxLine::Inst {
            inst: exp_instruction(r, phase),
        }),
        wgmma_reg_hazard_free(pre.pending_wgmmas, t, exp_instruction(r, phase)),
        exp_operands(pre, t, env.contexts[t].target_arch, r, x, phase),
    ensures
        env.step_single(pre, res.0, t),
        forall|p: CtaState| #[trigger] env.step_single(pre, p, t) ==> p == res.0,
        f32_write(pre, res.0, t, r.0, res.1, x.ideal(phase + 1)),
        x.accepts(env.contexts[t].target_arch, phase + 1, res.1),
        exp_operands(res.0, t, env.contexts[t].target_arch, r, x, phase + 1),
{
    hide(mul_rn_f32);
    hide(sub_rn_f32);
    hide(ex2_approx_ftz_f32);
    let arch = env.contexts[t].target_arch;
    let (d, a) = lemma_rescale_factor_error(arch, x.a, x.b);
    let src = spec_current_f(pre.threads[t], r.0)->Ok_0;
    let diff = x.ia.sub(x.ib);
    lemma_sub(x.ia, x.ib);
    lemma_change_base(diff);
    assert(mul_rn_f32(arch, d, TC_INV_LOG2 as int) == ScalarResult::Finite(set![a]));
    if phase == 0 {
        let (post, w) = lemma_exec_f32_bin(env, pre, t, r.0, d, diff);
        assert(w == d);
        (post, w)
    } else if phase == 1 {
        assert(src == d);
        reveal(vstd::arithmetic::power::pow);
        assert(Storage::F32.finite(TC_INV_LOG2 as int)) by (compute);
        let (post, w) = lemma_exec_f32_bin(env, pre, t, r.0, a, x.ideal(2));
        assert(w == a);
        assert(x.accepts(arch, 2, a));
        (post, w)
    } else {
        assert(src == a);
        let w0 = choose|w: int| #[trigger] ex2_approx_ftz_f32(arch, a).allows(w);
        let (post, w) = lemma_exec_f32_unary(env, pre, t, r.0, w0, diff.exp());
        assert(ex2_approx_ftz_f32(arch, a).allows(w));
        assert(alpha_ok(x.a, x.b, w));
        assert(x.accepts(arch, 3, w));
        (post, w)
    }
}

} // verus!
