//! Pass-2 weighted numerator and mass accumulation proofs.
use super::super::dot::*;
use super::super::error::*;
use super::super::geometry::*;
use super::super::spec::*;
use super::super::steps::*;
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

/// Isolated arithmetic & ideal accumulation facts for Pass 2 `fma` + `add`.
proof fn lemma_pass2_acc_facts(
    s: &OpSpec,
    l: &CoreLaunch,
    ms: &MatchedSpec,
    inp: &InputState,
    ctx: ThreadContext,
    mem: Map<int, int>,
    t: nat,
    k: int,
    k_star: int,
    m_ideal: Cut,
    num_w: int,
    mass_w: int,
    w_w: int,
)
    requires
        ms.valid(s, l),
        spec_valid(s),
        t < grid_threads(l),
        ctx.target_arch == l.target_arch,
        ctx.coords == thread_coords(l, t),
        cells::binding(s, inp, l.params@, ctx, mem),
        0 <= k < ms.geom.time,
        0 <= k_star < ms.geom.time,
        m_ideal.wf(),
        ({
            let r = ms.geom.row_at(l, t);
            let dots = row_dots(s, inp, ms, r);
            let scores = row_scores(inp, ms, l.target_arch, r);
            let active = row_active(ms, r);
            let vw = row_v_words(inp, ms, r);
            let sh = make_shift(l.target_arch, scores, active);
            let xs = make_samples(dots, active, vw);
            &&& active[k_star] && flushed_zero_at(sh, k_star)
            &&& weight_word_ok(l.target_arch, active, sh, k, w_w)
            &&& acc_inv(l.target_arch, ms.geom.time, xs, sh, k_star, k, num_w, mass_w)
        }),
    ensures
        ({
            let r = ms.geom.row_at(l, t);
            let dots = row_dots(s, inp, ms, r);
            let scores = row_scores(inp, ms, l.target_arch, r);
            let active = row_active(ms, r);
            let vw = row_v_words(inp, ms, r);
            let sh = make_shift(l.target_arch, scores, active);
            let xs = make_samples(dots, active, vw);
            let pk = xs.fold(0, k, m_ideal);
            let pk1 = xs.fold(0, k + 1, m_ideal);
            let term_k = xs.term(k, m_ideal);
            &&& term_k.mass.mul(xs.values[k]).add(pk.numerator) == pk1.numerator
            &&& xs.values[k].mul(term_k.mass).add(pk.numerator) == pk1.numerator
            &&& pk.mass.add(term_k.mass) == pk1.mass
            &&& term_k.mass.add(pk.mass) == pk1.mass
            &&& exists|nw: int| fma_rn_f32(l.target_arch, w_w, vw[k], num_w).allows(nw)
            &&& exists|mw: int| add_rn_f32(l.target_arch, mass_w, w_w).allows(mw)
            &&& forall|nw: int, mw: int| #[trigger]
                fma_rn_f32(l.target_arch, w_w, vw[k], num_w).allows(nw) && #[trigger] add_rn_f32(
                    l.target_arch,
                    mass_w,
                    w_w,
                ).allows(mw) ==> acc_inv(l.target_arch, ms.geom.time, xs, sh, k_star, k + 1, nw, mw)
            &&& fma_rn_f32(l.target_arch, vw[k], w_w, num_w) == fma_rn_f32(
                l.target_arch,
                w_w,
                vw[k],
                num_w,
            )
            &&& add_rn_f32(l.target_arch, w_w, mass_w) == add_rn_f32(l.target_arch, mass_w, w_w)
        }),
{
    reveal(weight_word_ok);
    lemma_pass2_v_facts(s, l, ms, inp, ctx, mem, t, k);
    let r = ms.geom.row_at(l, t);
    let dots = row_dots(s, inp, ms, r);
    let scores = row_scores(inp, ms, l.target_arch, r);
    let active = row_active(ms, r);
    let vw = row_v_words(inp, ms, r);
    let xs = make_samples(dots, active, vw);
    let term_k = xs.term(k, m_ideal);
    let pk = xs.fold(0, k, m_ideal);
    lemma_acc_step(
        l.target_arch,
        ms.geom.time,
        dots,
        scores,
        active,
        vw,
        k_star,
        k,
        num_w,
        mass_w,
        w_w,
    );
    assert(xs.wf()) by {
        assert forall|j: int| 0 <= j < ms.geom.time implies (#[trigger] xs.scores[j]).wf()
            && xs.values[j].wf() by {
            assert(scale::scaled(dots[j], scores[j]));
            lemma_point(Storage::F32.decode(vw[j]));
        }
    }
    lemma_fold(xs, 0, k, m_ideal);
    lemma_term(xs, k, m_ideal);
    lemma_point(Storage::F32.decode(vw[k]));
    verimath_check::model_proofs::analysis::ring::lemma_mul(term_k.mass, xs.values[k]);
    if !active[k] {
        verimath_check::model_proofs::analysis::ring::lemma_mul_zero(xs.values[k]);
    }
    verimath_check::model_proofs::analysis::addition::lemma_add(pk.numerator, term_k.numerator);
    verimath_check::model_proofs::analysis::addition::lemma_add(pk.mass, term_k.mass);
    assert(fma_rn_f32(l.target_arch, vw[k], w_w, num_w) == fma_rn_f32(
        l.target_arch,
        w_w,
        vw[k],
        num_w,
    )) by {
        let xa = verimath_model::rounding::binary_value(Storage::F32, w_w);
        let xb = verimath_model::rounding::binary_value(Storage::F32, vw[k]);
        reveal(verimath_model::number::rat_mul);
        lemma_mul_is_commutative(xb.num, xa.num);
        lemma_mul_is_commutative(xb.den as int, xa.den as int);
        assert(verimath_model::number::rat_mul(xb, xa) == verimath_model::number::rat_mul(xa, xb));
        broadcast use crate::model_proofs::hardware::scalar::lemma_from_codes;

    }
    assert(add_rn_f32(l.target_arch, w_w, mass_w) == add_rn_f32(l.target_arch, mass_w, w_w)) by {
        let xa = verimath_model::rounding::binary_value(Storage::F32, mass_w);
        let xb = verimath_model::rounding::binary_value(Storage::F32, w_w);
        reveal(verimath_model::number::rat_add);
        lemma_mul_is_commutative(xb.den as int, xa.den as int);
        assert(verimath_model::number::rat_add(xb, xa) == verimath_model::number::rat_add(xa, xb));
        broadcast use crate::model_proofs::hardware::scalar::lemma_from_codes;

    }
}

/// Pass 2 body part 3 (2 steps): FMA numerator + Add mass.
pub(super) proof fn lemma_pass2_acc(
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
    s9: ThreadState,
    v9: IdealValues,
    ev4: Seq<MemoryEvent>,
    t: nat,
    k: int,
    k_star: int,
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
        0 <= k_star < ms.geom.time,
        m_ideal.wf(),
        spec_state_well_formed(s9),
        s9.pc == mp.p2_hdr + 31,
        s9.r.len() == p.reg_r_count && s9.rd.len() == p.reg_rd_count && s9.f.len() == p.reg_f_count
            && s9.h.len() == p.reg_h_count && s9.p.len() == p.reg_p_count,
        s9.mem == mem,
        v9.words == Map::<int, Cut>::empty(),
        ({
            let r = ms.geom.row_at(l, t);
            let dots = row_dots(s, inp, ms, r);
            let scores = row_scores(inp, ms, l.target_arch, r);
            let active = row_active(ms, r);
            let vw = row_v_words(inp, ms, r);
            let sh = make_shift(l.target_arch, scores, active);
            let xs = make_samples(dots, active, vw);
            let pk = xs.fold(0, k, m_ideal);
            let term_k = xs.term(k, m_ideal);
            &&& active[k_star] && flushed_zero_at(sh, k_star)
            &&& s9.f[mp.v_f.id as int] == Some(vw[k])
            &&& ideal_reg(s9, v9, mp.v_f) == Some(xs.values[k])
            &&& s9.f[mp.w_f.id as int] is Some
            &&& weight_word_ok(l.target_arch, active, sh, k, s9.f[mp.w_f.id as int]->Some_0)
            &&& ideal_reg(s9, v9, mp.w_f) == Some(term_k.mass)
            &&& s9.f[mp.num_f.id as int] is Some
            &&& s9.f[mp.mass_f.id as int] is Some
            &&& acc_inv(
                l.target_arch,
                ms.geom.time,
                xs,
                sh,
                k_star,
                k,
                s9.f[mp.num_f.id as int]->Some_0,
                s9.f[mp.mass_f.id as int]->Some_0,
            )
            &&& ideal_reg(s9, v9, mp.num_f) == Some(pk.numerator)
            &&& ideal_reg(s9, v9, mp.mass_f) == Some(pk.mass)
            &&& ideal_reg(s9, v9, mp.max_f) == Some(m_ideal)
        }),
        next_prefix(kernel_lines(p), ctx, init, k_step, s9),
        ideal_after(kernel_lines(p), ctx, init, k_step) == Some(v9),
        spec_collect_trace_events(kernel_lines(p), ctx, init, k_step) == ev4,
    ensures
        ({
            let lines = kernel_lines(p);
            let post = spec_trace_state_after(lines, ctx, init, k_step + 2);
            let u = ideal_after(lines, ctx, init, k_step + 2);
            let r = ms.geom.row_at(l, t);
            let dots = row_dots(s, inp, ms, r);
            let scores = row_scores(inp, ms, l.target_arch, r);
            let active = row_active(ms, r);
            let vw = row_v_words(inp, ms, r);
            let sh = make_shift(l.target_arch, scores, active);
            let xs = make_samples(dots, active, vw);
            let pk1 = xs.fold(0, k + 1, m_ideal);
            &&& next_prefix(lines, ctx, init, k_step + 2, post)
            &&& post.pc == mp.p2_hdr + 33
            &&& spec_state_well_formed(post)
            &&& post.mem == mem && post.r == s9.r && post.rd == s9.rd && post.h == s9.h && post.p
                == s9.p
            &&& post.f.len() == s9.f.len()
            &&& post.f[mp.max_f.id as int] == s9.f[mp.max_f.id as int]
            &&& post.f[mp.num_f.id as int] is Some
            &&& post.f[mp.mass_f.id as int] is Some
            &&& acc_inv(
                l.target_arch,
                ms.geom.time,
                xs,
                sh,
                k_star,
                k + 1,
                post.f[mp.num_f.id as int]->Some_0,
                post.f[mp.mass_f.id as int]->Some_0,
            )
            &&& u is Some && u->Some_0.words == Map::<int, Cut>::empty()
            &&& ideal_reg(post, u->Some_0, mp.max_f) == Some(m_ideal)
            &&& ideal_reg(post, u->Some_0, mp.num_f) == Some(pk1.numerator)
            &&& ideal_reg(post, u->Some_0, mp.mass_f) == Some(pk1.mass)
            &&& spec_collect_trace_events(lines, ctx, init, k_step + 2) == ev4
        }),
{
    hide(spec_valid);
    hide(MatchedSpec::valid);
    hide(cells::binding);
    hide(spec_step);
    hide(ideal_step);
    hide(spec_step_mem_event);
    hide(next_prefix);
    hide(acc_inv);
    hide(make_shift);
    hide(make_samples);
    hide(row_dots);
    hide(row_scores);
    hide(row_active);
    hide(row_v_words);
    hide(flushed_zero_at);
    hide(kernel_lines);
    reveal(MatchedProgram::valid_pass2);
    let lines = kernel_lines(p);
    let r = ms.geom.row_at(l, t);
    let dots = row_dots(s, inp, ms, r);
    let scores = row_scores(inp, ms, l.target_arch, r);
    let active = row_active(ms, r);
    let vw = row_v_words(inp, ms, r);
    let xs = make_samples(dots, active, vw);
    let pk1 = xs.fold(0, k + 1, m_ideal);
    let w_w = s9.f[mp.w_f.id as int]->Some_0;
    let num_w = s9.f[mp.num_f.id as int]->Some_0;
    let mass_w = s9.f[mp.mass_f.id as int]->Some_0;
    lemma_pass2_acc_facts(s, l, ms, inp, ctx, mem, t, k, k_star, m_ideal, num_w, mass_w, w_w);

    let fma_inst = lines[mp.p2_hdr as int + 31]->Inst_inst;
    let res_fma = fma_rn_f32(l.target_arch, w_w, vw[k], num_w);
    assert(spec_scalar_result(fma_inst, l.target_arch, s9) == Ok(res_fma)) by {
        reveal(spec_scalar_result);
    }
    assert(ideal_transfer(fma_inst, s9, v9) == Some(
        write_ideal_reg(v9, mp.num_f, Some(pk1.numerator)),
    ));
    lemma_step_scalar_arith(
        lines,
        ctx,
        init,
        k_step,
        s9,
        v9,
        ev4,
        fma_inst,
        mp.num_f,
        res_fma,
        pk1.numerator,
    );
    let s10 = spec_trace_state_after(lines, ctx, init, k_step + 1);
    let v10 = ideal_after(lines, ctx, init, k_step + 1)->Some_0;

    let add_inst = lines[mp.p2_hdr as int + 32]->Inst_inst;
    let res_add = add_rn_f32(l.target_arch, mass_w, w_w);
    assert(spec_scalar_result(add_inst, l.target_arch, s10) == Ok(res_add)) by {
        reveal(spec_scalar_result);
    }
    assert(ideal_transfer(add_inst, s10, v10) == Some(
        write_ideal_reg(v10, mp.mass_f, Some(pk1.mass)),
    ));
    lemma_step_scalar_arith(
        lines,
        ctx,
        init,
        k_step + 1,
        s10,
        v10,
        ev4,
        add_inst,
        mp.mass_f,
        res_add,
        pk1.mass,
    );
}

} // verus!
