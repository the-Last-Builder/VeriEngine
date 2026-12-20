//! Pass-2 counted-loop induction proof.
use super::super::dot::*;
use super::super::error::*;
use super::super::geometry::*;
use super::super::spec::*;
use super::super::steps::*;
use super::pass2_trip::*;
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

/// Pass 2 induction (`k = 0..=time`).
pub(super) proof fn lemma_pass2_induct(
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
    cur: ThreadState,
    v: IdealValues,
    events: Seq<MemoryEvent>,
    t: nat,
    k: int,
    k_star: int,
    m_ideal: Cut,
)
    requires
        ms.valid(s, l),
        spec_valid(s),
        spec_labels_unique(kernel_lines(p)),
        t < grid_threads(l),
        ctx.target_arch == l.target_arch,
        ctx.coords == thread_coords(l, t),
        cells::binding(s, inp, l.params@, ctx, mem),
        mp.valid(s, p, ms, kernel_lines(p)),
        0 <= k <= ms.geom.time,
        0 <= k_star < ms.geom.time,
        m_ideal.wf(),
        spec_state_well_formed(cur),
        cur.pc == mp.p2_hdr,
        cur.r.len() == p.reg_r_count && cur.rd.len() == p.reg_rd_count && cur.f.len()
            == p.reg_f_count && cur.h.len() == p.reg_h_count && cur.p.len() == p.reg_p_count,
        cur.mem == mem,
        v.words == Map::<int, Cut>::empty(),
        ({
            let r = ms.geom.row_at(l, t);
            let dots = row_dots(s, inp, ms, r);
            let scores = row_scores(inp, ms, l.target_arch, r);
            let active = row_active(ms, r);
            let vw = row_v_words(inp, ms, r);
            let sh = make_shift(l.target_arch, scores, active);
            let xs = make_samples(dots, active, vw);
            let pk = xs.fold(0, k, m_ideal);
            &&& active[k_star] && flushed_zero_at(sh, k_star)
            &&& cur.rd[mp.k_ptr.id as int] == Some(ctx.params_u64[ms.k_buf] as int)
            &&& cur.rd[mp.v_ptr.id as int] == Some(ctx.params_u64[ms.v_buf] as int)
            &&& cur.rd[mp.q_row.id as int] == Some(
                element::at(s, ctx, ms.q_buf, seq![r.query() * 128]),
            )
            &&& cur.rd[mp.o_addr.id as int] == Some(element::at(s, ctx, ms.o_buf, seq![r.output]))
            &&& cur.rd[mp.comp.id as int] == Some(r.component() * 2)
            &&& cur.r[mp.i_r.id as int] == Some(r.i())
            &&& cur.r[mp.group_r.id as int] == Some(r.group())
            &&& cur.r[mp.width_r.id as int] == Some(128)
            &&& cur.r[mp.end_r.id as int] == Some(ms.geom.time as int)
            &&& cur.r[mp.j2_r.id as int] == Some(k)
            &&& cur.f[mp.max_f.id as int] == Some(sh.maximum())
            &&& ideal_reg(cur, v, mp.max_f) == Some(m_ideal)
            &&& cur.f[mp.num_f.id as int] is Some
            &&& cur.f[mp.mass_f.id as int] is Some
            &&& acc_inv(
                l.target_arch,
                ms.geom.time,
                xs,
                sh,
                k_star,
                k,
                cur.f[mp.num_f.id as int]->Some_0,
                cur.f[mp.mass_f.id as int]->Some_0,
            )
            &&& ideal_reg(cur, v, mp.num_f) == Some(pk.numerator)
            &&& ideal_reg(cur, v, mp.mass_f) == Some(pk.mass)
        }),
        next_prefix(kernel_lines(p), ctx, init, k_step, cur),
        ideal_after(kernel_lines(p), ctx, init, k_step) == Some(v),
        spec_collect_trace_events(kernel_lines(p), ctx, init, k_step) == events,
        cells::accesses_allowed(s, inp, ctx, events),
        forall|ei: int| 0 <= ei < events.len() ==> !(#[trigger] events[ei]).is_write,
    ensures
        ({
            let lines = kernel_lines(p);
            let rem = (ms.geom.time as int - k) as nat;
            let more = 1435nat * rem + 4nat;
            let end = spec_trace_state_after(lines, ctx, init, k_step + more);
            let u = ideal_after(lines, ctx, init, k_step + more);
            let ev2 = spec_collect_trace_events(lines, ctx, init, k_step + more);
            let r = ms.geom.row_at(l, t);
            let dots = row_dots(s, inp, ms, r);
            let scores = row_scores(inp, ms, l.target_arch, r);
            let active = row_active(ms, r);
            let vw = row_v_words(inp, ms, r);
            let sh = make_shift(l.target_arch, scores, active);
            let xs = make_samples(dots, active, vw);
            let exact_m = xs.fold(0, ms.geom.time as int, m_ideal);
            &&& next_prefix(lines, ctx, init, k_step + more, end)
            &&& end.pc == mp.p2_hdr + 36
            &&& spec_state_well_formed(end)
            &&& end.mem == mem
            &&& end.rd.len() == cur.rd.len() && end.f.len() == cur.f.len() && end.h.len()
                == cur.h.len()
            &&& end.rd[mp.o_addr.id as int] == Some(element::at(s, ctx, ms.o_buf, seq![r.output]))
            &&& end.f[mp.num_f.id as int] is Some
            &&& end.f[mp.mass_f.id as int] is Some
            &&& acc_inv(
                l.target_arch,
                ms.geom.time,
                xs,
                sh,
                k_star,
                ms.geom.time as int,
                end.f[mp.num_f.id as int]->Some_0,
                end.f[mp.mass_f.id as int]->Some_0,
            )
            &&& u is Some && u->Some_0.words == Map::<int, Cut>::empty()
            &&& ideal_reg(end, u->Some_0, mp.num_f) == Some(exact_m.numerator)
            &&& ideal_reg(end, u->Some_0, mp.mass_f) == Some(exact_m.mass)
            &&& cells::accesses_allowed(s, inp, ctx, ev2)
            &&& (forall|ei: int| 0 <= ei < ev2.len() ==> !(#[trigger] ev2[ei]).is_write)
        }),
    decreases ms.geom.time as int - k,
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
    hide(make_shift);
    hide(make_samples);
    hide(row_dots);
    hide(row_scores);
    hide(row_active);
    hide(row_v_words);
    hide(flushed_zero_at);
    hide(kernel_lines);
    let lines = kernel_lines(p);
    let cl = mp.p2_loop();
    let time = ms.geom.time as int;
    if k == time {
        reveal(MatchedProgram::valid_pass2);
        lemma_header_exit(lines, ctx, cl, init, k_step, cur, v, events, time, time);
        return;
    }
    lemma_pass2_trip(
        s,
        l,
        ms,
        p,
        mp,
        inp,
        ctx,
        mem,
        init,
        k_step,
        cur,
        v,
        events,
        t,
        k,
        k_star,
        m_ideal,
    );
    let s4 = spec_trace_state_after(lines, ctx, init, k_step + 1435);
    let v4 = ideal_after(lines, ctx, init, k_step + 1435)->Some_0;
    let ev4 = spec_collect_trace_events(lines, ctx, init, k_step + 1435);

    lemma_pass2_induct(
        s,
        l,
        ms,
        p,
        mp,
        inp,
        ctx,
        mem,
        init,
        k_step + 1435,
        s4,
        v4,
        ev4,
        t,
        k + 1,
        k_star,
        m_ideal,
    );
    assert(1435nat + (1435nat * ((time - (k + 1)) as nat) + 4nat) == 1435nat * ((time - k) as nat)
        + 4nat);
}

} // verus!
