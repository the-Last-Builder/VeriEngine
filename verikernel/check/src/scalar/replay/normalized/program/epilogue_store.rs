//! Epilogue output store and full epilogue execution proofs.
use super::super::dot::*;
use super::super::error::*;
use super::super::geometry::*;
use super::super::spec::*;
use super::super::steps::*;
use super::epilogue_div::*;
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

/// Isolated output-cell bounds for the epilogue BF16 store.
proof fn lemma_epilogue_cell_facts(
    s: &OpSpec,
    l: &CoreLaunch,
    ms: &MatchedSpec,
    inp: &InputState,
    ctx: ThreadContext,
    mem: Map<int, int>,
    t: nat,
)
    requires
        ms.valid(s, l),
        spec_valid(s),
        t < grid_threads(l),
        ctx.target_arch == l.target_arch,
        ctx.coords == thread_coords(l, t),
        cells::binding(s, inp, l.params@, ctx, mem),
    ensures
        ({
            let r = ms.geom.row_at(l, t);
            let o_addr = element::at(s, ctx, ms.o_buf, seq![r.output]);
            &&& verikernel_model::effects::f32_cell(s, inp, ms.o_buf, seq![r.output])
            &&& 0 <= o_addr && o_addr + 2 <= 18446744073709551616 && o_addr % 2 == 0
            &&& !verimath_model::opspec::semantics::protected_location(
                s,
                ms.o_buf as int,
                seq![r.output],
            )
            &&& verimath_model::opspec::expr::buffer_dtype_at(s, ms.o_buf as int) == Storage::Bf16
        }),
{
    lemma_thread_row(ms.geom, l, t);
    let r = ms.geom.row_at(l, t);
    lemma_vector_shape(s, inp, ms.o_buf as int);
    lemma_vector_index(s, inp, ms.o_buf as int, r.output);
    assert(verikernel_model::effects::f32_cell(s, inp, ms.o_buf, seq![r.output]));
    crate::model_proofs::effects_ownership::ownership::lemma_cell_bounds(
        s,
        inp,
        l.params@,
        ctx,
        mem,
        ms.o_buf,
        seq![r.output],
    );
    assert(!verimath_model::opspec::semantics::protected_location(
        s,
        ms.o_buf as int,
        seq![r.output],
    ));
    assert(verimath_model::opspec::expr::buffer_dtype_at(s, ms.o_buf as int) == Storage::Bf16);
}

/// Epilogue part 2 (2 steps): `st.global.bf16` + `ret`.
proof fn lemma_epilogue_store(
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
    s_e2: ThreadState,
    v_e2: IdealValues,
    ev_ep: Seq<MemoryEvent>,
    t: nat,
    y: Cut,
)
    requires
        ms.valid(s, l),
        spec_valid(s),
        t < grid_threads(l),
        ctx.target_arch == l.target_arch,
        ctx.coords == thread_coords(l, t),
        cells::binding(s, inp, l.params@, ctx, mem),
        mp.valid(s, p, ms, kernel_lines(p)),
        spec_state_well_formed(s_e2),
        s_e2.pc == mp.p2_hdr + 38,
        s_e2.rd.len() == p.reg_rd_count && s_e2.f.len() == p.reg_f_count && s_e2.h.len()
            == p.reg_h_count,
        s_e2.mem == mem,
        v_e2.words == Map::<int, Cut>::empty(),
        ({
            let r = ms.geom.row_at(l, t);
            &&& s_e2.rd[mp.o_addr.id as int] == Some(element::at(s, ctx, ms.o_buf, seq![r.output]))
            &&& s_e2.f[mp.res_f.id as int] is Some
            &&& ideal_reg(s_e2, v_e2, mp.res_f) == Some(y)
            &&& bf16_rounding_ok(l.target_arch, s_e2.f[mp.res_f.id as int]->Some_0, y, ms.abs_tol)
        }),
        next_prefix(kernel_lines(p), ctx, init, k4 + 2, s_e2),
        ideal_after(kernel_lines(p), ctx, init, k4 + 2) == Some(v_e2),
        spec_collect_trace_events(kernel_lines(p), ctx, init, k4 + 2) == ev_ep,
        cells::accesses_allowed(s, inp, ctx, ev_ep),
        forall|ei: int| 0 <= ei < ev_ep.len() ==> !(#[trigger] ev_ep[ei]).is_write,
    ensures
        ({
            let lines = kernel_lines(p);
            let n = k4 + 3;
            let end = spec_trace_state_after(lines, ctx, init, n);
            let u = ideal_after(lines, ctx, init, n);
            let evs = spec_collect_trace_events(lines, ctx, init, n);
            let r = ms.geom.row_at(l, t);
            let o_addr = element::at(s, ctx, ms.o_buf, seq![r.output]);
            let b_word = element::load(Storage::Bf16, end.mem, o_addr);
            &&& spec_trace_ends(lines, ctx, init, n, StepOutcome::Terminated(end))
            &&& spec_trace_events(lines, ctx, init, n, evs)
            &&& cells::accesses_allowed(s, inp, ctx, evs)
            &&& evs.len() > 0
            &&& (forall|ei: int| 0 <= ei < evs.len() - 1 ==> !(#[trigger] evs[ei]).is_write)
            &&& evs.last().is_write
            &&& evs.last().addr == o_addr
            &&& evs.last().width == 2
            &&& evs.last().bytes == seq![b_word % 256, b_word / 256]
            &&& u == Some(
                IdealValues { words: Map::<int, Cut>::empty().insert(o_addr, y), ..u->Some_0 },
            )
            &&& Storage::Bf16.finite(b_word)
            &&& 0 <= b_word < 65536
            &&& Cut::point(Storage::Bf16.decode(b_word)).sub(y).abs().le(
                Cut::point(real_dy(ms.abs_tol)),
            )
        }),
{
    hide(spec_valid);
    hide(MatchedSpec::valid);
    hide(cells::binding);
    hide(cells::accesses_allowed);
    hide(spec_step);
    hide(ideal_step);
    hide(spec_step_mem_event);
    hide(next_prefix);
    hide(acc_inv);
    reveal(MatchedProgram::valid_epilogue);
    reveal(bf16_rounding_ok);
    lemma_epilogue_cell_facts(s, l, ms, inp, ctx, mem, t);
    let lines = kernel_lines(p);
    let r = ms.geom.row_at(l, t);
    let q_w = s_e2.f[mp.res_f.id as int]->Some_0;
    let o_addr = element::at(s, ctx, ms.o_buf, seq![r.output]);
    lemma_step_st_bf16(
        lines,
        ctx,
        init,
        k4 + 2,
        s_e2,
        v_e2,
        ev_ep,
        mp.o_addr,
        mp.res_f,
        mp.st_h,
        o_addr,
        q_w,
        y,
    );
    let s_e3 = spec_trace_state_after(lines, ctx, init, k4 + 3);
    let ev_e3 = spec_collect_trace_events(lines, ctx, init, k4 + 3);
    assert(cells::accesses_allowed(s, inp, ctx, ev_e3)) by {
        reveal(cells::accesses_allowed);
        assert(cells::permitted_at(s, inp, ctx, ev_e3.last(), ms.o_buf, seq![r.output]));
    }
    lemma_step_ret(lines, ctx, init, k4 + 3, s_e3);
}

/// Execute the 4-step epilogue (`rcp` + `mul` + `st.bf16` + `ret`).
pub(super) proof fn lemma_epilogue_run(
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
        cells::accesses_allowed(s, inp, ctx, ev_ep),
        forall|ei: int| 0 <= ei < ev_ep.len() ==> !(#[trigger] ev_ep[ei]).is_write,
    ensures
        ({
            let lines = kernel_lines(p);
            let n = k4 + 3;
            let end = spec_trace_state_after(lines, ctx, init, n);
            let u = ideal_after(lines, ctx, init, n);
            let evs = spec_collect_trace_events(lines, ctx, init, n);
            let r = ms.geom.row_at(l, t);
            let e = score::environment(s, inp, r);
            let xs = ms.inputs().samples(e, r);
            let exact0 = xs.fold(0, ms.geom.time as int, Cut::point(0real));
            let y = exact0.numerator.div(exact0.mass);
            let o_addr = element::at(s, ctx, ms.o_buf, seq![r.output]);
            let b_word = element::load(Storage::Bf16, end.mem, o_addr);
            &&& spec_trace_ends(lines, ctx, init, n, StepOutcome::Terminated(end))
            &&& spec_trace_events(lines, ctx, init, n, evs)
            &&& cells::accesses_allowed(s, inp, ctx, evs)
            &&& evs.len() > 0
            &&& (forall|ei: int| 0 <= ei < evs.len() - 1 ==> !(#[trigger] evs[ei]).is_write)
            &&& evs.last().is_write
            &&& evs.last().addr == o_addr
            &&& evs.last().width == 2
            &&& evs.last().bytes == seq![b_word % 256, b_word / 256]
            &&& u == Some(
                IdealValues { words: Map::<int, Cut>::empty().insert(o_addr, y), ..u->Some_0 },
            )
            &&& Storage::Bf16.finite(b_word)
            &&& 0 <= b_word < 65536
            &&& Cut::point(Storage::Bf16.decode(b_word)).sub(y).abs().le(
                Cut::point(real_dy(ms.abs_tol)),
            )
        }),
{
    hide(spec_valid);
    hide(MatchedSpec::valid);
    hide(cells::binding);
    hide(spec_step);
    hide(ideal_step);
    hide(spec_step_mem_event);
    let lines = kernel_lines(p);
    let r = ms.geom.row_at(l, t);
    let e = score::environment(s, inp, r);
    let xs_spec = ms.inputs().samples(e, r);
    let exact0 = xs_spec.fold(0, ms.geom.time as int, Cut::point(0real));
    let y = exact0.numerator.div(exact0.mass);
    lemma_epilogue_div(
        s,
        l,
        ms,
        p,
        mp,
        inp,
        ctx,
        mem,
        init,
        k4,
        s_ep,
        v_ep,
        ev_ep,
        t,
        k_star,
        m_ideal,
    );
    let s_e2 = spec_trace_state_after(lines, ctx, init, k4 + 2);
    let v_e2 = ideal_after(lines, ctx, init, k4 + 2)->Some_0;
    lemma_epilogue_store(s, l, ms, p, mp, inp, ctx, mem, init, k4, s_e2, v_e2, ev_ep, t, y);
}

} // verus!
