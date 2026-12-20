//! Top-level single-thread execution soundness proof.
use super::super::dot::*;
use super::super::error::*;
use super::super::geometry::*;
use super::super::spec::*;
use super::super::steps::*;
use super::epilogue_store::*;
use super::pass1::*;
use super::pass2_induct::*;
use super::prologue::*;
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

/// Isolated setup facts for `lemma_thread_run`.
proof fn lemma_thread_run_setup(
    s: &OpSpec,
    l: &CoreLaunch,
    ms: &MatchedSpec,
    inp: &InputState,
    ctx: ThreadContext,
    mem: Map<int, int>,
    t: nat,
) -> (k_star: int)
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
            let dots = row_dots(s, inp, ms, r);
            let scores = row_scores(inp, ms, l.target_arch, r);
            let active = row_active(ms, r);
            let vw = row_v_words(inp, ms, r);
            let sh = make_shift(l.target_arch, scores, active);
            let xs = make_samples(dots, active, vw);
            &&& 0 <= k_star < ms.geom.time
            &&& active[k_star] && flushed_zero_at(sh, k_star)
            &&& acc_inv(l.target_arch, ms.geom.time, xs, sh, k_star, 0, 0int, 0int)
            &&& Cut::point(Storage::F32.decode(0xc180_0000)).wf()
            &&& sh.prefix(0) == 0xc180_0000int
        }),
{
    lemma_thread_row(ms.geom, l, t);
    lemma_row_samples_eq(s, l, ms, inp, t);
    let r = ms.geom.row_at(l, t);
    let dots = row_dots(s, inp, ms, r);
    let scores = row_scores(inp, ms, l.target_arch, r);
    let active = row_active(ms, r);
    let vw = row_v_words(inp, ms, r);
    let sh = make_shift(l.target_arch, scores, active);
    lemma_shift_ready(l.target_arch, active, dots, scores);
    let k_star = crate::model_proofs::hardware_envelope::shift::lemma_shift(sh, 32real);
    lemma_acc_init(l.target_arch, ms.geom.time, dots, scores, active, vw, k_star);
    lemma_point(Storage::F32.decode(0xc180_0000));
    k_star
}

/// Complete single-thread execution proof for any thread `t < grid_threads(l)`.
pub(in super::super) proof fn lemma_thread_run(
    s: &OpSpec,
    l: &CoreLaunch,
    ms: &MatchedSpec,
    p: &KernelProgram,
    mp: &MatchedProgram,
    inp: &InputState,
    ctx: ThreadContext,
    mem: Map<int, int>,
    t: nat,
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
    ensures
        ({
            let lines = kernel_lines(p);
            let init = spec_initial_state_for_program(p, mem);
            let n = mp.total_steps(ms.geom.time);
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
    hide(cells::accesses_allowed);
    hide(spec_step);
    hide(ideal_step);
    hide(spec_step_mem_event);
    hide(next_prefix);
    hide(prologue_exec_spec);
    hide(between_exec_spec);
    let lines = kernel_lines(p);
    let init = spec_initial_state_for_program(p, mem);
    let k_star = lemma_thread_run_setup(s, l, ms, inp, ctx, mem, t);

    // 1. Prologue (0 .. p1_hdr)
    assert(prologue_exec_spec(ms, s.domain.buffers@.len(), p, lines, mp.p1_hdr as nat) is Some) by {
        reveal(MatchedProgram::valid_prologue);
    }
    lemma_prologue(s, l, ms, p, inp, ctx, mem, t, mp.p1_hdr as nat);
    let s_p1 = spec_trace_state_after(lines, ctx, init, mp.p1_hdr as nat);
    let v_p1 = ideal_after(lines, ctx, init, mp.p1_hdr as nat)->Some_0;
    assert(cells::accesses_allowed(s, inp, ctx, Seq::<MemoryEvent>::empty())) by {
        reveal(cells::accesses_allowed);
    }
    let m0 = Cut::point(Storage::F32.decode(0xc180_0000));
    assert(s_p1.rd[mp.k_ptr.id as int] == Some(ctx.params_u64[ms.k_buf] as int)
        && s_p1.rd[mp.v_ptr.id as int] == Some(ctx.params_u64[ms.v_buf] as int)
        && s_p1.rd[mp.q_row.id as int] == Some(
        element::at(s, ctx, ms.q_buf, seq![ms.geom.row_at(l, t).query() * 128]),
    ) && s_p1.rd[mp.o_addr.id as int] == Some(
        element::at(s, ctx, ms.o_buf, seq![ms.geom.row_at(l, t).output]),
    ) && s_p1.rd[mp.comp.id as int] == Some(ms.geom.row_at(l, t).component() * 2)
        && s_p1.r[mp.i_r.id as int] == Some(ms.geom.row_at(l, t).i())
        && s_p1.r[mp.group_r.id as int] == Some(ms.geom.row_at(l, t).group())
        && s_p1.r[mp.width_r.id as int] == Some(128) && s_p1.r[mp.end_r.id as int] == Some(
        ms.geom.time as int,
    ) && s_p1.r[mp.j1_r.id as int] == Some(0) && s_p1.f[mp.max_f.id as int] == Some(0xc180_0000int)
        && ideal_reg(s_p1, v_p1, mp.max_f) == Some(m0)) by {
        reveal(MatchedProgram::valid_prologue);
        lemma_prologue_facts(s, l, ms, inp, ctx, mem, t);
        let (pr, prd, pf) = prologue_exec_spec(
            ms,
            s.domain.buffers@.len(),
            p,
            lines,
            mp.p1_hdr as nat,
        )->Some_0;
        assert(prd[mp.k_ptr.id as int] == Some(SymU64::Param(ms.k_buf)));
        assert(prd[mp.v_ptr.id as int] == Some(SymU64::Param(ms.v_buf)));
        assert(prd[mp.q_row.id as int] == Some(SymU64::QRow));
        assert(prd[mp.o_addr.id as int] == Some(SymU64::OAddr));
        assert(prd[mp.comp.id as int] == Some(SymU64::CompBytes));
        assert(pr[mp.i_r.id as int] == Some(SymU32::I));
        assert(pr[mp.group_r.id as int] == Some(SymU32::Group));
        assert(pr[mp.width_r.id as int] == Some(SymU32::Const(128)));
        assert(pr[mp.end_r.id as int] == Some(SymU32::Const(ms.geom.time)));
        assert(pr[mp.j1_r.id as int] == Some(SymU32::Const(0)));
        assert(pf[mp.max_f.id as int] == Some(0xc180_0000u32));
    }

    // 2. Pass 1 (1426 * time + 4 steps)
    let k1 = mp.p1_hdr as nat;
    let m_ideal = lemma_pass1_induct(
        s,
        l,
        ms,
        p,
        mp,
        inp,
        ctx,
        mem,
        init,
        k1,
        s_p1,
        v_p1,
        Seq::empty(),
        t,
        0,
        m0,
    );
    let k2 = k1 + (1426nat * (ms.geom.time as nat) + 4nat);
    let s_b = spec_trace_state_after(lines, ctx, init, k2);
    let v_b = ideal_after(lines, ctx, init, k2)->Some_0;
    let ev_b = spec_collect_trace_events(lines, ctx, init, k2);

    // 3. Between Pass 1 & Pass 2
    let b_len = (mp.p2_hdr - (mp.p1_hdr + 27)) as nat;
    assert(between_exec_spec(
        p,
        lines,
        (mp.p1_hdr + 27) as nat,
        b_len,
        mp.i_r,
        mp.group_r,
        mp.width_r,
        mp.end_r,
        mp.max_f,
    ) is Some) by {
        reveal(MatchedProgram::valid_between);
    }
    lemma_between(s, l, ms, p, mp, ctx, mem, init, k2, s_b, v_b, ev_b, b_len);
    let k3 = k2 + b_len;
    let s_p2 = spec_trace_state_after(lines, ctx, init, k3);
    let v_p2 = ideal_after(lines, ctx, init, k3)->Some_0;
    assert(s_p2.r[mp.j2_r.id as int] == Some(0) && s_p2.f[mp.num_f.id as int] == Some(0int)
        && s_p2.f[mp.mass_f.id as int] == Some(0int) && ideal_reg(s_p2, v_p2, mp.num_f) == Some(
        Cut::point(0real),
    ) && ideal_reg(s_p2, v_p2, mp.mass_f) == Some(Cut::point(0real))) by {
        reveal(MatchedProgram::valid_between);
    }

    // 4. Pass 2 (1435 * time + 4 steps)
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
        k3,
        s_p2,
        v_p2,
        ev_b,
        t,
        0,
        k_star,
        m_ideal,
    );
    let k4 = k3 + (1435nat * (ms.geom.time as nat) + 4nat);
    let s_ep = spec_trace_state_after(lines, ctx, init, k4);
    let v_ep = ideal_after(lines, ctx, init, k4)->Some_0;
    let ev_ep = spec_collect_trace_events(lines, ctx, init, k4);

    // 5. Epilogue (3 steps + Ret)
    lemma_epilogue_run(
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
}

} // verus!
