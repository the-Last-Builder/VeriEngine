//! Pass-2 shifted-exponential weight evaluation proofs.
use super::super::dot::*;
use super::super::error::*;
use super::super::geometry::*;
use super::super::spec::*;
use super::super::steps::*;
use super::pass2_center::*;
use super::pass2_v::*;
use super::spec::*;
use crate::model_proofs::hardware::scalar::*;
use crate::model_proofs::ideal::sfu::*;
use crate::model_proofs::operational::core::*;
use crate::model_proofs::operational::prefix::*;
use crate::scalar::guidance::Guide;
use verikernel_model::counted_loop::*;
use verikernel_model::effects::element;
use verikernel_model::effects::element::ownership as cells;
use verikernel_model::geometry::*;
use verikernel_model::hardware::scalar::envelope::shift::{drift, *};
use verikernel_model::hardware::scalar::inner_product::scale;
use verikernel_model::hardware::scalar::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::launch::{CmpOp, CoreLaunch, TargetArch};
use verikernel_model::machine::*;
use verikernel_model::operational::{scalar::*, *};
use verikernel_model::satisfaction::*;
use verimath_check::graph::domain::*;
use verimath_check::model_proofs::analysis::cut::*;
use verimath_check::model_proofs::analysis::weighted::*;
use verimath_check::model_proofs::opspec::grouped::*;
use verimath_model::analysis::exponential::weighted::*;
use verimath_model::analysis::{addition, ring, *};
use verimath_model::opspec::expr::weighted::application::grouped::{score, *};
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::{OpSpec, Storage};
use vstd::arithmetic::div_mod::*;
use vstd::arithmetic::mul::*;
use vstd::prelude::*;

verus! {

/// Pass 2 body part 2b (3 steps): mul(inv_log2) + ex2 + zero selp.
#[verifier::rlimit(50)]
proof fn lemma_pass2_ex2(
    s: &OpSpec,
    l: &CoreLaunch,
    ms: &MatchedSpec,
    p: &KernelProgram,
    mp: &MatchedProgram,
    inp: &InputState,
    ctx: ThreadContext,
    mem: Map<int, int>,
    init: ThreadState,
    k_step: nat,
    s6: ThreadState,
    v6: IdealValues,
    ev4: Seq<MemoryEvent>,
    t: nat,
    k: int,
    m_ideal: Cut,
)
    requires
        ms.valid(s, l),
        spec_valid(s),
        t < grid_threads(l),
        ctx.target_arch == l.target_arch,
        ctx.coords == thread_coords(l, t),
        cells::binding(s, inp, l.params@, ctx, mem),
        mp.valid(s, p, ms, kernel_lines(p)),
        0 <= k < ms.geom.time,
        m_ideal.wf(),
        spec_state_well_formed(s6),
        s6.pc == mp.p2_hdr + 28,
        s6.r.len() == p.reg_r_count && s6.rd.len() == p.reg_rd_count && s6.f.len() == p.reg_f_count
            && s6.h.len() == p.reg_h_count && s6.p.len() == p.reg_p_count,
        s6.mem == mem,
        v6.words == Map::<int, Cut>::empty(),
        ({
            let r = ms.geom.row_at(l, t);
            let dots = row_dots(s, inp, ms, r);
            let scores = row_scores(inp, ms, l.target_arch, r);
            let active = row_active(ms, r);
            let sh = make_shift(l.target_arch, scores, active);
            let pres_ideal = if k > r.i() {
                m_ideal
            } else {
                scale::ideal(dots[k])
            };
            &&& s6.p[mp.dot2.mask_p.id as int] == Some(k > r.i())
            &&& s6.f[mp.cent_f.id as int] == Some(sh.delta(k))
            &&& ideal_reg(s6, v6, mp.cent_f) == Some(pres_ideal.sub(m_ideal))
        }),
        next_prefix(kernel_lines(p), ctx, init, k_step, s6),
        ideal_after(kernel_lines(p), ctx, init, k_step) == Some(v6),
        spec_collect_trace_events(kernel_lines(p), ctx, init, k_step) == ev4,
    ensures
        ({
            let lines = kernel_lines(p);
            let s9 = spec_trace_state_after(lines, ctx, init, k_step + 3);
            let u9 = ideal_after(lines, ctx, init, k_step + 3);
            let r = ms.geom.row_at(l, t);
            let dots = row_dots(s, inp, ms, r);
            let scores = row_scores(inp, ms, l.target_arch, r);
            let active = row_active(ms, r);
            let vw = row_v_words(inp, ms, r);
            let sh = make_shift(l.target_arch, scores, active);
            let xs = make_samples(dots, active, vw);
            let term_k = xs.term(k, m_ideal);
            &&& next_prefix(lines, ctx, init, k_step + 3, s9)
            &&& s9.pc == mp.p2_hdr + 31
            &&& spec_state_well_formed(s9)
            &&& s9.mem == mem && s9.r == s6.r && s9.rd == s6.rd && s9.h == s6.h && s9.p == s6.p
            &&& s9.f.len() == s6.f.len()
            &&& s9.f[mp.max_f.id as int] == s6.f[mp.max_f.id as int]
            &&& s9.f[mp.num_f.id as int] == s6.f[mp.num_f.id as int]
            &&& s9.f[mp.mass_f.id as int] == s6.f[mp.mass_f.id as int]
            &&& s9.f[mp.v_f.id as int] == s6.f[mp.v_f.id as int]
            &&& s9.f[mp.w_f.id as int] is Some
            &&& weight_word_ok(l.target_arch, active, sh, k, s9.f[mp.w_f.id as int]->Some_0)
            &&& u9 is Some && u9->Some_0.words == Map::<int, Cut>::empty()
            &&& ideal_reg(s9, u9->Some_0, mp.max_f) == ideal_reg(s6, v6, mp.max_f)
            &&& ideal_reg(s9, u9->Some_0, mp.num_f) == ideal_reg(s6, v6, mp.num_f)
            &&& ideal_reg(s9, u9->Some_0, mp.mass_f) == ideal_reg(s6, v6, mp.mass_f)
            &&& ideal_reg(s9, u9->Some_0, mp.v_f) == ideal_reg(s6, v6, mp.v_f)
            &&& ideal_reg(s9, u9->Some_0, mp.w_f) == Some(term_k.mass)
            &&& spec_collect_trace_events(lines, ctx, init, k_step + 3) == ev4
        }),
{
    hide(spec_valid);
    hide(MatchedSpec::valid);
    hide(cells::binding);
    hide(spec_step);
    hide(ideal_step);
    hide(spec_step_mem_event);
    hide(next_prefix);
    reveal(MatchedProgram::valid_pass2);
    lemma_pass2_v_facts(s, l, ms, inp, ctx, mem, t, k);
    let lines = kernel_lines(p);
    let r = ms.geom.row_at(l, t);
    let dots = row_dots(s, inp, ms, r);
    let scores = row_scores(inp, ms, l.target_arch, r);
    let active = row_active(ms, r);
    let sh = make_shift(l.target_arch, scores, active);
    let pres_ideal = if k > r.i() {
        m_ideal
    } else {
        scale::ideal(dots[k])
    };
    let cent_ideal = pres_ideal.sub(m_ideal);

    let mul_inst = lines[mp.p2_hdr as int + 28]->Inst_inst;
    let res_mul = mul_rn_f32(l.target_arch, sh.delta(k), drift::log2_e_word());
    assert(res_mul == ScalarResult::Finite(set![sh.argument(k)]) && res_mul.allows(sh.argument(k)));
    assert(spec_scalar_result(mul_inst, l.target_arch, s6) == Ok(res_mul)) by {
        reveal(spec_scalar_result);
    }
    let s7_pre = spec_with_pc(
        ThreadState {
            scalar_ordinal: s6.scalar_ordinal + 1,
            ..spec_set_f(s6, mp.b2_f.id, sh.argument(k))
        },
        s6.pc + 1,
    );
    assert(pres_ideal.wf()) by {
        assert(scale::scaled(dots[k], scores[k]));
    }
    assert(Storage::F32.finite(0x3fb8_aa3b)) by {
        reveal(vstd::arithmetic::power::pow);
        assert(Storage::F32.finite(0x3fb8_aa3b)) by (compute);
    }
    lemma_scaled_exponent(
        s6,
        s7_pre,
        v6,
        mp.cent_f,
        mp.b2_f,
        mp.exp_f,
        0x3fb8_aa3bu32,
        pres_ideal,
        m_ideal,
    );
    let b2_ideal = cent_ideal.mul(Constant::InvLog { n: 2 }.exact());
    lemma_step_scalar_arith(
        lines,
        ctx,
        init,
        k_step,
        s6,
        v6,
        ev4,
        mul_inst,
        mp.b2_f,
        res_mul,
        b2_ideal,
    );
    let s7 = spec_trace_state_after(lines, ctx, init, k_step + 1);
    let v7 = ideal_after(lines, ctx, init, k_step + 1)->Some_0;
    assert(s7 == s7_pre);

    let ex2_inst = lines[mp.p2_hdr as int + 29]->Inst_inst;
    let res_ex2 = ex2_approx_ftz_f32(l.target_arch, sh.argument(k));
    assert(spec_scalar_result(ex2_inst, l.target_arch, s7) == Ok(res_ex2)) by {
        reveal(spec_scalar_result);
    }
    let exp_ideal = cent_ideal.exp();
    lemma_step_scalar_arith(
        lines,
        ctx,
        init,
        k_step + 1,
        s7,
        v7,
        ev4,
        ex2_inst,
        mp.exp_f,
        res_ex2,
        exp_ideal,
    );
    let s8 = spec_trace_state_after(lines, ctx, init, k_step + 2);
    let v8 = ideal_after(lines, ctx, init, k_step + 2)->Some_0;
    let exp_w = s8.f[mp.exp_f.id as int]->Some_0;
    assert(res_ex2.allows(exp_w));

    lemma_step_selp_zero(
        lines,
        ctx,
        init,
        k_step + 2,
        s8,
        v8,
        ev4,
        mp.w_f,
        mp.exp_f,
        mp.dot2.mask_p,
        k > r.i(),
        exp_w,
        exp_ideal,
    );
    let s9 = spec_trace_state_after(lines, ctx, init, k_step + 3);
    assert(weight_word_ok(l.target_arch, active, sh, k, s9.f[mp.w_f.id as int]->Some_0)) by {
        reveal(weight_word_ok);
    }
}

/// Pass 2 body part 2 (5 steps): causal mask selp + sub + mul(inv_log2) + ex2 + zero selp.
pub(super) proof fn lemma_pass2_weight(
    s: &OpSpec,
    l: &CoreLaunch,
    ms: &MatchedSpec,
    p: &KernelProgram,
    mp: &MatchedProgram,
    inp: &InputState,
    ctx: ThreadContext,
    mem: Map<int, int>,
    init: ThreadState,
    k_step: nat,
    s4: ThreadState,
    v4: IdealValues,
    ev4: Seq<MemoryEvent>,
    t: nat,
    k: int,
    m_ideal: Cut,
)
    requires
        ms.valid(s, l),
        spec_valid(s),
        t < grid_threads(l),
        ctx.target_arch == l.target_arch,
        ctx.coords == thread_coords(l, t),
        cells::binding(s, inp, l.params@, ctx, mem),
        mp.valid(s, p, ms, kernel_lines(p)),
        0 <= k < ms.geom.time,
        m_ideal.wf(),
        spec_state_well_formed(s4),
        s4.pc == mp.p2_hdr + 26,
        s4.r.len() == p.reg_r_count && s4.rd.len() == p.reg_rd_count && s4.f.len() == p.reg_f_count
            && s4.h.len() == p.reg_h_count && s4.p.len() == p.reg_p_count,
        s4.mem == mem,
        v4.words == Map::<int, Cut>::empty(),
        ({
            let r = ms.geom.row_at(l, t);
            let dots = row_dots(s, inp, ms, r);
            let scores = row_scores(inp, ms, l.target_arch, r);
            let active = row_active(ms, r);
            let sh = make_shift(l.target_arch, scores, active);
            &&& s4.f[mp.dot2.score_f.id as int] == Some(scores[k])
            &&& ideal_reg(s4, v4, mp.dot2.score_f) == Some(scale::ideal(dots[k]))
            &&& s4.p[mp.dot2.mask_p.id as int] == Some(k > r.i())
            &&& s4.f[mp.max_f.id as int] == Some(sh.maximum())
            &&& ideal_reg(s4, v4, mp.max_f) == Some(m_ideal)
        }),
        next_prefix(kernel_lines(p), ctx, init, k_step, s4),
        ideal_after(kernel_lines(p), ctx, init, k_step) == Some(v4),
        spec_collect_trace_events(kernel_lines(p), ctx, init, k_step) == ev4,
    ensures
        ({
            let lines = kernel_lines(p);
            let s9 = spec_trace_state_after(lines, ctx, init, k_step + 5);
            let u9 = ideal_after(lines, ctx, init, k_step + 5);
            let r = ms.geom.row_at(l, t);
            let dots = row_dots(s, inp, ms, r);
            let scores = row_scores(inp, ms, l.target_arch, r);
            let active = row_active(ms, r);
            let vw = row_v_words(inp, ms, r);
            let sh = make_shift(l.target_arch, scores, active);
            let xs = make_samples(dots, active, vw);
            let term_k = xs.term(k, m_ideal);
            &&& next_prefix(lines, ctx, init, k_step + 5, s9)
            &&& s9.pc == mp.p2_hdr + 31
            &&& spec_state_well_formed(s9)
            &&& s9.mem == mem && s9.r == s4.r && s9.rd == s4.rd && s9.h == s4.h && s9.p == s4.p
            &&& s9.f.len() == s4.f.len()
            &&& s9.f[mp.max_f.id as int] == s4.f[mp.max_f.id as int]
            &&& s9.f[mp.num_f.id as int] == s4.f[mp.num_f.id as int]
            &&& s9.f[mp.mass_f.id as int] == s4.f[mp.mass_f.id as int]
            &&& s9.f[mp.v_f.id as int] == s4.f[mp.v_f.id as int]
            &&& s9.f[mp.w_f.id as int] is Some
            &&& weight_word_ok(l.target_arch, active, sh, k, s9.f[mp.w_f.id as int]->Some_0)
            &&& u9 is Some && u9->Some_0.words == Map::<int, Cut>::empty()
            &&& ideal_reg(s9, u9->Some_0, mp.max_f) == ideal_reg(s4, v4, mp.max_f)
            &&& ideal_reg(s9, u9->Some_0, mp.num_f) == ideal_reg(s4, v4, mp.num_f)
            &&& ideal_reg(s9, u9->Some_0, mp.mass_f) == ideal_reg(s4, v4, mp.mass_f)
            &&& ideal_reg(s9, u9->Some_0, mp.v_f) == ideal_reg(s4, v4, mp.v_f)
            &&& ideal_reg(s9, u9->Some_0, mp.w_f) == Some(term_k.mass)
            &&& spec_collect_trace_events(lines, ctx, init, k_step + 5) == ev4
        }),
{
    hide(spec_valid);
    hide(MatchedSpec::valid);
    hide(cells::binding);
    hide(next_prefix);
    hide(make_shift);
    hide(make_samples);
    hide(row_dots);
    hide(row_scores);
    hide(row_active);
    hide(row_v_words);
    hide(kernel_lines);
    let lines = kernel_lines(p);
    lemma_pass2_center(s, l, ms, p, mp, inp, ctx, mem, init, k_step, s4, v4, ev4, t, k, m_ideal);
    let s6 = spec_trace_state_after(lines, ctx, init, k_step + 2);
    let v6 = ideal_after(lines, ctx, init, k_step + 2)->Some_0;
    lemma_pass2_ex2(s, l, ms, p, mp, inp, ctx, mem, init, k_step + 2, s6, v6, ev4, t, k, m_ideal);
}

} // verus!
