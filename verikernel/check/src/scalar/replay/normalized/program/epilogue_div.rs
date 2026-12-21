//! Epilogue reciprocal normalization and BF16 rounding proofs.
use super::super::dot::*;
use super::super::error::*;
use super::super::geometry::*;
use super::super::spec::*;
use super::super::steps::*;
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

/// Isolated output cell bounds and normalization facts for the epilogue.
proof fn lemma_epilogue_facts(
    s: &OpSpec,
    l: &CoreLaunch,
    ms: &MatchedSpec,
    inp: &InputState,
    ctx: ThreadContext,
    mem: Map<int, int>,
    t: nat,
    k_star: int,
    m_ideal: Cut,
    num_w: int,
    mass_w: int,
)
    requires
        ms.valid(s, l),
        spec_valid(s),
        t < grid_threads(l),
        ctx.target_arch == l.target_arch,
        ctx.coords == thread_coords(l, t),
        cells::binding(s, inp, l.params@, ctx, mem),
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
            &&& acc_inv(
                l.target_arch,
                ms.geom.time,
                xs,
                sh,
                k_star,
                ms.geom.time as int,
                num_w,
                mass_w,
            )
        }),
    ensures
        ({
            let r = ms.geom.row_at(l, t);
            let e = score::environment(s, inp, r);
            let dots = row_dots(s, inp, ms, r);
            let scores = row_scores(inp, ms, l.target_arch, r);
            let active = row_active(ms, r);
            let vw = row_v_words(inp, ms, r);
            let xs = make_samples(dots, active, vw);
            let exact0 = xs.fold(0, ms.geom.time as int, Cut::point(0real));
            let exact_m = xs.fold(0, ms.geom.time as int, m_ideal);
            let y = exact0.numerator.div(exact0.mass);
            let o_addr = element::at(s, ctx, ms.o_buf, seq![r.output]);
            &&& xs == ms.inputs().samples(e, r)
            &&& exact_m.numerator.wf() && exact_m.mass.wf() && exact_m.mass.above(0real)
            &&& exact_m.numerator.div(exact_m.mass) == y
            &&& 0 <= o_addr && o_addr + 2 <= 18446744073709551616 && o_addr % 2 == 0
            &&& verikernel_model::effects::f32_cell(s, inp, ms.o_buf, seq![r.output])
            &&& !verimath_model::opspec::semantics::protected_location(
                s,
                ms.o_buf as int,
                seq![r.output],
            )
            &&& verimath_model::opspec::expr::buffer_dtype_at(s, ms.o_buf as int) == Storage::Bf16
            &&& exists|r_w: int| rcp_approx_ftz_f32(l.target_arch, mass_w).allows(r_w)
            &&& forall|r_w: int| #[trigger]
                rcp_approx_ftz_f32(l.target_arch, mass_w).allows(r_w) ==> {
                    &&& exists|q_w: int| mul_rn_f32(l.target_arch, num_w, r_w).allows(q_w)
                    &&& forall|q_w: int| #[trigger]
                        mul_rn_f32(l.target_arch, num_w, r_w).allows(q_w) ==> {
                            &&& exists|b_w: int| cvt_rn_bf16_f32(l.target_arch, q_w).allows(b_w)
                            &&& forall|b_w: int| #[trigger]
                                cvt_rn_bf16_f32(l.target_arch, q_w).allows(b_w) ==> {
                                    &&& Storage::Bf16.finite(b_w)
                                    &&& Cut::point(Storage::Bf16.decode(b_w)).sub(y).abs().le(
                                        Cut::point(real_dy(ms.abs_tol)),
                                    )
                                }
                        }
                }
        }),
{
    lemma_thread_row(ms.geom, l, t);
    lemma_row_samples_eq(s, l, ms, inp, t);
    let r = ms.geom.row_at(l, t);
    let dots = row_dots(s, inp, ms, r);
    let scores = row_scores(inp, ms, l.target_arch, r);
    let active = row_active(ms, r);
    let vw = row_v_words(inp, ms, r);
    let xs = make_samples(dots, active, vw);
    lemma_epilogue(
        l.target_arch,
        ms.geom.time,
        dots,
        scores,
        active,
        vw,
        k_star,
        num_w,
        mass_w,
        ms.abs_tol,
    );
    assert(xs.wf()) by {
        assert forall|j: int| 0 <= j < ms.geom.time implies (#[trigger] xs.scores[j]).wf()
            && xs.values[j].wf() by {
            assert(scale::scaled(dots[j], scores[j]));
            lemma_point(Storage::F32.decode(vw[j]));
        }
    }
    lemma_point(0real);
    assert(xs.active[0]);
    lemma_fold(xs, 0, ms.geom.time as int, m_ideal);
    lemma_normalized(xs, 0, ms.geom.time as int, Cut::point(0real));
    lemma_normalized(xs, 0, ms.geom.time as int, m_ideal);
    lemma_vector_shape(s, inp, ms.o_buf as int);
    lemma_vector_index(s, inp, ms.o_buf as int, r.output);
    crate::model_proofs::effects_ownership::ownership::lemma_cell_bounds(
        s,
        inp,
        l.params@,
        ctx,
        mem,
        ms.o_buf,
        seq![r.output],
    );
    assert(verikernel_model::effects::f32_cell(s, inp, ms.o_buf, seq![r.output]));
    assert(!verimath_model::opspec::semantics::protected_location(
        s,
        ms.o_buf as int,
        seq![r.output],
    ));
    assert(verimath_model::opspec::expr::buffer_dtype_at(s, ms.o_buf as int) == Storage::Bf16);
}

/// Epilogue part 1 (2 steps): `rcp.approx.ftz` + `mul.rn`.
#[verifier::rlimit(50)]
pub(super) proof fn lemma_epilogue_div(
    s: &OpSpec,
    l: &CoreLaunch,
    ms: &MatchedSpec,
    p: &KernelProgram,
    mp: &MatchedProgram,
    inp: &InputState,
    ctx: ThreadContext,
    mem: Map<int, int>,
    init: ThreadState,
    k4: nat,
    s_ep: ThreadState,
    v_ep: IdealValues,
    ev_ep: Seq<MemoryEvent>,
    t: nat,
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
        0 <= k_star < ms.geom.time,
        m_ideal.wf(),
        spec_state_well_formed(s_ep),
        s_ep.pc == mp.p2_hdr + 36,
        s_ep.rd.len() == p.reg_rd_count && s_ep.f.len() == p.reg_f_count && s_ep.h.len()
            == p.reg_h_count,
        s_ep.mem == mem,
        v_ep.words == Map::<int, Cut>::empty(),
        ({
            let r = ms.geom.row_at(l, t);
            let dots = row_dots(s, inp, ms, r);
            let scores = row_scores(inp, ms, l.target_arch, r);
            let active = row_active(ms, r);
            let vw = row_v_words(inp, ms, r);
            let sh = make_shift(l.target_arch, scores, active);
            let xs = make_samples(dots, active, vw);
            let exact_m = xs.fold(0, ms.geom.time as int, m_ideal);
            &&& active[k_star] && flushed_zero_at(sh, k_star)
            &&& s_ep.rd[mp.o_addr.id as int] == Some(element::at(s, ctx, ms.o_buf, seq![r.output]))
            &&& s_ep.f[mp.num_f.id as int] is Some
            &&& s_ep.f[mp.mass_f.id as int] is Some
            &&& acc_inv(
                l.target_arch,
                ms.geom.time,
                xs,
                sh,
                k_star,
                ms.geom.time as int,
                s_ep.f[mp.num_f.id as int]->Some_0,
                s_ep.f[mp.mass_f.id as int]->Some_0,
            )
            &&& ideal_reg(s_ep, v_ep, mp.num_f) == Some(exact_m.numerator)
            &&& ideal_reg(s_ep, v_ep, mp.mass_f) == Some(exact_m.mass)
        }),
        next_prefix(kernel_lines(p), ctx, init, k4, s_ep),
        ideal_after(kernel_lines(p), ctx, init, k4) == Some(v_ep),
        spec_collect_trace_events(kernel_lines(p), ctx, init, k4) == ev_ep,
    ensures
        ({
            let lines = kernel_lines(p);
            let s_e2 = spec_trace_state_after(lines, ctx, init, k4 + 2);
            let u_e2 = ideal_after(lines, ctx, init, k4 + 2);
            let r = ms.geom.row_at(l, t);
            let e = score::environment(s, inp, r);
            let xs = ms.inputs().samples(e, r);
            let exact0 = xs.fold(0, ms.geom.time as int, Cut::point(0real));
            let y = exact0.numerator.div(exact0.mass);
            &&& next_prefix(lines, ctx, init, k4 + 2, s_e2)
            &&& s_e2.pc == mp.p2_hdr + 38
            &&& spec_state_well_formed(s_e2)
            &&& s_e2.rd == s_ep.rd && s_e2.h == s_ep.h && s_e2.mem == mem
            &&& s_e2.f.len() == s_ep.f.len()
            &&& s_e2.f[mp.res_f.id as int] is Some
            &&& u_e2 is Some && u_e2->Some_0.words == Map::<int, Cut>::empty()
            &&& ideal_reg(s_e2, u_e2->Some_0, mp.res_f) == Some(y)
            &&& spec_collect_trace_events(lines, ctx, init, k4 + 2) == ev_ep
            &&& bf16_rounding_ok(l.target_arch, s_e2.f[mp.res_f.id as int]->Some_0, y, ms.abs_tol)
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
    reveal(MatchedProgram::valid_epilogue);
    let lines = kernel_lines(p);
    let r = ms.geom.row_at(l, t);
    let dots = row_dots(s, inp, ms, r);
    let scores = row_scores(inp, ms, l.target_arch, r);
    let active = row_active(ms, r);
    let vw = row_v_words(inp, ms, r);
    let xs = make_samples(dots, active, vw);
    let num_w = s_ep.f[mp.num_f.id as int]->Some_0;
    let mass_w = s_ep.f[mp.mass_f.id as int]->Some_0;
    lemma_epilogue_facts(s, l, ms, inp, ctx, mem, t, k_star, m_ideal, num_w, mass_w);
    let exact0 = xs.fold(0, ms.geom.time as int, Cut::point(0real));
    let exact_m = xs.fold(0, ms.geom.time as int, m_ideal);
    let y = exact0.numerator.div(exact0.mass);

    let rcp_inst = lines[mp.p2_hdr as int + 36]->Inst_inst;
    let res_rcp = rcp_approx_ftz_f32(l.target_arch, mass_w);
    assert(spec_scalar_result(rcp_inst, l.target_arch, s_ep) == Ok(res_rcp)) by {
        reveal(spec_scalar_result);
    }
    lemma_reciprocal(s_ep, v_ep, mp.mass_f, mp.inv_f, exact_m.mass);
    lemma_step_scalar_arith(
        lines,
        ctx,
        init,
        k4,
        s_ep,
        v_ep,
        ev_ep,
        rcp_inst,
        mp.inv_f,
        res_rcp,
        exact_m.mass.reciprocal(),
    );
    let s_e1 = spec_trace_state_after(lines, ctx, init, k4 + 1);
    let v_e1 = ideal_after(lines, ctx, init, k4 + 1)->Some_0;
    let rcp_w = s_e1.f[mp.inv_f.id as int]->Some_0;
    assert(res_rcp.allows(rcp_w));

    let mul_inst = lines[mp.p2_hdr as int + 37]->Inst_inst;
    let res_mul = mul_rn_f32(l.target_arch, num_w, rcp_w);
    assert(spec_scalar_result(mul_inst, l.target_arch, s_e1) == Ok(res_mul)) by {
        reveal(spec_scalar_result);
        if mp.ep_mul_comm {
            let xa = verimath_model::rounding::binary_value(Storage::F32, num_w);
            let xb = verimath_model::rounding::binary_value(Storage::F32, rcp_w);
            reveal(verimath_model::number::rat_mul);
            lemma_mul_is_commutative(xb.num, xa.num);
            lemma_mul_is_commutative(xb.den as int, xa.den as int);
            assert(verimath_model::number::rat_mul(xb, xa) == verimath_model::number::rat_mul(
                xa,
                xb,
            ));
            broadcast use crate::model_proofs::hardware::scalar::lemma_from_codes;

        }
    }
    assert(ideal_transfer(mul_inst, s_e1, v_e1) == Some(write_ideal_reg(v_e1, mp.res_f, Some(y))))
        by {
        reveal(Cut::div);
        verimath_check::model_proofs::analysis::ring::lemma_mul(
            exact_m.numerator,
            exact_m.mass.reciprocal(),
        );
        assert(exact_m.numerator.div(exact_m.mass) == y);
    }
    lemma_step_scalar_arith(
        lines,
        ctx,
        init,
        k4 + 1,
        s_e1,
        v_e1,
        ev_ep,
        mul_inst,
        mp.res_f,
        res_mul,
        y,
    );
    let s_e2 = spec_trace_state_after(lines, ctx, init, k4 + 2);
    assert(bf16_rounding_ok(l.target_arch, s_e2.f[mp.res_f.id as int]->Some_0, y, ms.abs_tol)) by {
        reveal(bf16_rounding_ok);
    }
}

} // verus!
