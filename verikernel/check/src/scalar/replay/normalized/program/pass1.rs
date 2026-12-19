//! Pass-1 max-reduction loop and inter-pass transition proofs.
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

proof fn lemma_max_f32_comm(arch: TargetArch, a: int, b: int)
    requires
        Storage::F32.finite(a),
        Storage::F32.finite(b),
    ensures
        max_f32(arch, a, b) == max_f32(arch, b, a),
{
    let y1 = crate::model_proofs::hardware_rounding::rounding::lemma_max_singleton(arch, a, b);
    let y2 = crate::model_proofs::hardware_rounding::rounding::lemma_max_singleton(arch, b, a);
    if y1 != y2 {
        let sb = Storage::F32.sign_bit();
        verimath_check::model_proofs::rounding::lemma_layout(y1);
        verimath_check::model_proofs::rounding::lemma_layout(y2);
        verimath_check::model_proofs::rounding::lemma_significand(y1);
        verimath_check::model_proofs::rounding::lemma_significand(y2);
        verimath_check::model_proofs::rounding::lemma_zero(false);
        verimath_check::model_proofs::rounding::lemma_zero(true);
        if (y1 >= sb) == (y2 >= sb) {
            if y1 < y2 {
                verimath_check::model_proofs::rounding::lemma_f32_magnitude_order(y1, y2);
            } else {
                verimath_check::model_proofs::rounding::lemma_f32_magnitude_order(y2, y1);
            }
        } else {
            if y1 < sb {
                assert(Storage::F32.decode(y1) == 0real && Storage::F32.decode(y2) == 0real);
                if y1 > 0 {
                    verimath_check::model_proofs::rounding::lemma_f32_magnitude_order(0, y1);
                }
                if y2 > sb {
                    verimath_check::model_proofs::rounding::lemma_f32_magnitude_order(sb, y2);
                }
                assert(y1 == 0 && y2 == sb);
            } else {
                assert(Storage::F32.decode(y1) == 0real && Storage::F32.decode(y2) == 0real);
                if y2 > 0 {
                    verimath_check::model_proofs::rounding::lemma_f32_magnitude_order(0, y2);
                }
                if y1 > sb {
                    verimath_check::model_proofs::rounding::lemma_f32_magnitude_order(sb, y1);
                }
                assert(y2 == 0 && y1 == sb);
            }
        }
        assert(y1 == y2);
    }
}

/// Isolated Pass 1 shift facts for iteration `k`.
proof fn lemma_pass1_facts(
    s: &OpSpec,
    l: &CoreLaunch,
    ms: &MatchedSpec,
    inp: &InputState,
    ctx: ThreadContext,
    mem: Map<int, int>,
    t: nat,
    k: int,
)
    requires
        ms.valid(s, l),
        spec_valid(s),
        t < grid_threads(l),
        ctx.target_arch == l.target_arch,
        ctx.coords == thread_coords(l, t),
        cells::binding(s, inp, l.params@, ctx, mem),
        0 <= k < ms.geom.time,
    ensures
        ({
            let r = ms.geom.row_at(l, t);
            let dots = row_dots(s, inp, ms, r);
            let scores = row_scores(inp, ms, l.target_arch, r);
            let active = row_active(ms, r);
            let sh = make_shift(l.target_arch, scores, active);
            let prev_m = sh.prefix(k as nat);
            let next_m = sh.prefix((k + 1) as nat);
            let pres_w = sh.present(k, prev_m);
            &&& sh.finite()
            &&& Storage::F32.finite(prev_m)
            &&& Storage::F32.finite(pres_w)
            &&& scale::scaled(dots[k], scores[k])
            &&& max_f32(l.target_arch, prev_m, pres_w) == ScalarResult::Finite(set![next_m])
        }),
{
    lemma_row_samples_eq(s, l, ms, inp, t);
    let r = ms.geom.row_at(l, t);
    let dots = row_dots(s, inp, ms, r);
    let scores = row_scores(inp, ms, l.target_arch, r);
    let active = row_active(ms, r);
    let sh = make_shift(l.target_arch, scores, active);
    lemma_shift_ready(l.target_arch, active, dots, scores);
    crate::model_proofs::hardware_envelope::shift::lemma_prefix(sh, k as nat);
    crate::model_proofs::hardware_envelope::shift::lemma_prefix(sh, (k + 1) as nat);
}

/// One trip (`k -> k + 1`, 1426 steps) of Pass 1.
proof fn lemma_pass1_trip(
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
    m_ideal_in: Cut,
) -> (m_ideal_next: Cut)
    requires
        ms.valid(s, l),
        spec_valid(s),
        spec_labels_unique(kernel_lines(p)),
        t < grid_threads(l),
        ctx.target_arch == l.target_arch,
        ctx.coords == thread_coords(l, t),
        cells::binding(s, inp, l.params@, ctx, mem),
        mp.valid(s, p, ms, kernel_lines(p)),
        0 <= k < ms.geom.time,
        spec_state_well_formed(cur),
        cur.pc == mp.p1_hdr,
        cur.r.len() == p.reg_r_count && cur.rd.len() == p.reg_rd_count && cur.f.len()
            == p.reg_f_count && cur.h.len() == p.reg_h_count && cur.p.len() == p.reg_p_count,
        cur.mem == mem,
        v.words == Map::<int, Cut>::empty(),
        ({
            let r = ms.geom.row_at(l, t);
            let sh = make_shift(
                l.target_arch,
                row_scores(inp, ms, l.target_arch, r),
                row_active(ms, r),
            );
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
            &&& cur.r[mp.j1_r.id as int] == Some(k)
            &&& cur.f[mp.max_f.id as int] == Some(sh.prefix(k as nat))
            &&& m_ideal_in.wf()
            &&& ideal_reg(cur, v, mp.max_f) == Some(m_ideal_in)
        }),
        next_prefix(kernel_lines(p), ctx, init, k_step, cur),
        ideal_after(kernel_lines(p), ctx, init, k_step) == Some(v),
        spec_collect_trace_events(kernel_lines(p), ctx, init, k_step) == events,
        cells::accesses_allowed(s, inp, ctx, events),
        forall|ei: int| 0 <= ei < events.len() ==> !(#[trigger] events[ei]).is_write,
    ensures
        ({
            let lines = kernel_lines(p);
            let end = spec_trace_state_after(lines, ctx, init, k_step + 1426);
            let u = ideal_after(lines, ctx, init, k_step + 1426);
            let ev2 = spec_collect_trace_events(lines, ctx, init, k_step + 1426);
            let r = ms.geom.row_at(l, t);
            let sh = make_shift(
                l.target_arch,
                row_scores(inp, ms, l.target_arch, r),
                row_active(ms, r),
            );
            &&& next_prefix(lines, ctx, init, k_step + 1426, end)
            &&& end.pc == mp.p1_hdr
            &&& spec_state_well_formed(end)
            &&& end.r.len() == cur.r.len() && end.rd.len() == cur.rd.len()
            &&& end.f.len() == cur.f.len() && end.h.len() == cur.h.len() && end.p.len()
                == cur.p.len()
            &&& end.mem == mem
            &&& end.rd[mp.k_ptr.id as int] == Some(ctx.params_u64[ms.k_buf] as int)
            &&& end.rd[mp.v_ptr.id as int] == Some(ctx.params_u64[ms.v_buf] as int)
            &&& end.rd[mp.q_row.id as int] == Some(
                element::at(s, ctx, ms.q_buf, seq![r.query() * 128]),
            )
            &&& end.rd[mp.o_addr.id as int] == Some(element::at(s, ctx, ms.o_buf, seq![r.output]))
            &&& end.rd[mp.comp.id as int] == Some(r.component() * 2)
            &&& end.r[mp.i_r.id as int] == Some(r.i())
            &&& end.r[mp.group_r.id as int] == Some(r.group())
            &&& end.r[mp.width_r.id as int] == Some(128)
            &&& end.r[mp.end_r.id as int] == Some(ms.geom.time as int)
            &&& end.r[mp.j1_r.id as int] == Some(k + 1)
            &&& end.f[mp.max_f.id as int] == Some(sh.prefix((k + 1) as nat))
            &&& u is Some
            &&& u->Some_0.words == Map::<int, Cut>::empty()
            &&& m_ideal_next.wf()
            &&& ideal_reg(end, u->Some_0, mp.max_f) == Some(m_ideal_next)
            &&& cells::accesses_allowed(s, inp, ctx, ev2)
            &&& (forall|ei: int| 0 <= ei < ev2.len() ==> !(#[trigger] ev2[ei]).is_write)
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
    hide(between_exec_spec);
    reveal(MatchedProgram::valid_pass1);
    lemma_pass1_facts(s, l, ms, inp, ctx, mem, t, k);
    let lines = kernel_lines(p);
    let cl = mp.p1_loop();
    let time = ms.geom.time as int;
    let r = ms.geom.row_at(l, t);
    let dots = row_dots(s, inp, ms, r);
    let scores = row_scores(inp, ms, l.target_arch, r);
    let active = row_active(ms, r);
    let sh = make_shift(l.target_arch, scores, active);

    // Header (3 steps)
    lemma_header_enter(lines, ctx, cl, init, k_step, cur, v, events, k, time);
    let s1 = spec_trace_state_after(lines, ctx, init, k_step + 3);
    // Dot (1419 steps -> k_step + 1422)
    lemma_dot_block(
        s,
        l,
        ms,
        p,
        &mp.dot1,
        inp,
        ctx,
        mem,
        init,
        k_step + 3,
        s1,
        v,
        events,
        t,
        k,
        mp.group_r,
        mp.j1_r,
        mp.i_r,
        mp.width_r,
        mp.k_ptr,
        mp.q_row,
    );
    let s2 = spec_trace_state_after(lines, ctx, init, k_step + 1422);
    let v2 = ideal_after(lines, ctx, init, k_step + 1422)->Some_0;
    let ev2 = spec_collect_trace_events(lines, ctx, init, k_step + 1422);

    // SelpF32 pres1_f = selp(max_f, score_f, mask_p)
    let sc_ideal = scale::ideal(dots[k]);
    let prev_m = sh.prefix(k as nat);
    let pres_w = sh.present(k, prev_m);
    let pres_ideal = if k > r.i() {
        m_ideal_in
    } else {
        sc_ideal
    };
    lemma_step_selp_reg(
        lines,
        ctx,
        init,
        k_step + 1422,
        s2,
        v2,
        ev2,
        mp.pres1_f,
        mp.max_f,
        mp.dot1.score_f,
        mp.dot1.mask_p,
        k > r.i(),
        prev_m,
        scores[k],
        m_ideal_in,
        sc_ideal,
    );
    let s3 = spec_trace_state_after(lines, ctx, init, k_step + 1423);
    let v3 = ideal_after(lines, ctx, init, k_step + 1423)->Some_0;

    // MaxF32 max_f = max(max_f, pres1_f)
    let max_inst = lines[mp.p1_hdr as int + 23]->Inst_inst;
    let next_m = sh.prefix((k + 1) as nat);
    let res_m = max_f32(l.target_arch, prev_m, pres_w);
    assert(res_m.allows(next_m));
    assert(spec_scalar_result(max_inst, l.target_arch, s3) == Ok(res_m)) by {
        reveal(spec_scalar_result);
        if mp.p1_max_comm {
            lemma_max_f32_comm(l.target_arch, pres_w, prev_m);
        }
    }
    let next_m_ideal = if !mp.p1_max_comm {
        if m_ideal_in.le(pres_ideal) {
            pres_ideal
        } else {
            m_ideal_in
        }
    } else {
        if pres_ideal.le(m_ideal_in) {
            m_ideal_in
        } else {
            pres_ideal
        }
    };
    assert(next_m_ideal.wf());
    assert(ideal_transfer(max_inst, s3, v3) == Some(
        write_ideal_reg(v3, mp.max_f, Some(next_m_ideal)),
    ));
    lemma_step_scalar_arith(
        lines,
        ctx,
        init,
        k_step + 1423,
        s3,
        v3,
        ev2,
        max_inst,
        mp.max_f,
        res_m,
        next_m_ideal,
    );
    let s4 = spec_trace_state_after(lines, ctx, init, k_step + 1424);
    let v4 = ideal_after(lines, ctx, init, k_step + 1424)->Some_0;

    // Latch (2 steps -> k_step + 1426)
    lemma_latch_back(lines, ctx, cl, init, k_step + 1424, s4, v4, ev2, k, time);
    next_m_ideal
}

/// Pass 1 induction (`k = 0..=time`): maintains `max_f == sh.prefix(k)` and `m_ideal.wf()`.
pub(super) proof fn lemma_pass1_induct(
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
    m_ideal_in: Cut,
) -> (m_ideal_out: Cut)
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
        spec_state_well_formed(cur),
        cur.pc == mp.p1_hdr,
        cur.r.len() == p.reg_r_count && cur.rd.len() == p.reg_rd_count && cur.f.len()
            == p.reg_f_count && cur.h.len() == p.reg_h_count && cur.p.len() == p.reg_p_count,
        cur.mem == mem,
        v.words == Map::<int, Cut>::empty(),
        ({
            let r = ms.geom.row_at(l, t);
            let sh = make_shift(
                l.target_arch,
                row_scores(inp, ms, l.target_arch, r),
                row_active(ms, r),
            );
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
            &&& cur.r[mp.j1_r.id as int] == Some(k)
            &&& cur.f[mp.max_f.id as int] == Some(sh.prefix(k as nat))
            &&& m_ideal_in.wf()
            &&& ideal_reg(cur, v, mp.max_f) == Some(m_ideal_in)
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
            let more = 1426nat * rem + 4nat;
            let end = spec_trace_state_after(lines, ctx, init, k_step + more);
            let u = ideal_after(lines, ctx, init, k_step + more);
            let ev2 = spec_collect_trace_events(lines, ctx, init, k_step + more);
            let r = ms.geom.row_at(l, t);
            let sh = make_shift(
                l.target_arch,
                row_scores(inp, ms, l.target_arch, r),
                row_active(ms, r),
            );
            &&& next_prefix(lines, ctx, init, k_step + more, end)
            &&& end.pc == mp.p1_hdr + 27
            &&& spec_state_well_formed(end)
            &&& end.r.len() == cur.r.len() && end.rd.len() == cur.rd.len()
            &&& end.f.len() == cur.f.len() && end.h.len() == cur.h.len() && end.p.len()
                == cur.p.len()
            &&& end.mem == mem
            &&& end.rd[mp.k_ptr.id as int] == Some(ctx.params_u64[ms.k_buf] as int)
            &&& end.rd[mp.v_ptr.id as int] == Some(ctx.params_u64[ms.v_buf] as int)
            &&& end.rd[mp.q_row.id as int] == Some(
                element::at(s, ctx, ms.q_buf, seq![r.query() * 128]),
            )
            &&& end.rd[mp.o_addr.id as int] == Some(element::at(s, ctx, ms.o_buf, seq![r.output]))
            &&& end.rd[mp.comp.id as int] == Some(r.component() * 2)
            &&& end.r[mp.i_r.id as int] == Some(r.i())
            &&& end.r[mp.group_r.id as int] == Some(r.group())
            &&& end.r[mp.width_r.id as int] == Some(128)
            &&& end.r[mp.end_r.id as int] == Some(ms.geom.time as int)
            &&& end.f[mp.max_f.id as int] == Some(sh.maximum())
            &&& u is Some
            &&& u->Some_0.words == Map::<int, Cut>::empty()
            &&& m_ideal_out.wf()
            &&& ideal_reg(end, u->Some_0, mp.max_f) == Some(m_ideal_out)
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
    hide(between_exec_spec);
    let lines = kernel_lines(p);
    let cl = mp.p1_loop();
    let time = ms.geom.time as int;
    if k == time {
        reveal(MatchedProgram::valid_pass1);
        lemma_header_exit(lines, ctx, cl, init, k_step, cur, v, events, time, time);
        return m_ideal_in;
    }
    let next_m_ideal = lemma_pass1_trip(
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
        m_ideal_in,
    );
    let s5 = spec_trace_state_after(lines, ctx, init, k_step + 1426);
    let v5 = ideal_after(lines, ctx, init, k_step + 1426)->Some_0;
    let ev5 = spec_collect_trace_events(lines, ctx, init, k_step + 1426);

    let out = lemma_pass1_induct(
        s,
        l,
        ms,
        p,
        mp,
        inp,
        ctx,
        mem,
        init,
        k_step + 1426,
        s5,
        v5,
        ev5,
        t,
        k + 1,
        next_m_ideal,
    );
    assert(1426nat + (1426nat * ((time - (k + 1)) as nat) + 4nat) == 1426nat * ((time - k) as nat)
        + 4nat);
    out
}

/// Between Pass 1 and Pass 2 straight-line initialization (`j2 = 0, num = 0, mass = 0`).
pub(super) proof fn lemma_between(
    s: &OpSpec,
    l: &CoreLaunch,
    ms: &MatchedSpec,
    p: &KernelProgram,
    mp: &MatchedProgram,
    ctx: ThreadContext,
    mem: Map<int, int>,
    init: ThreadState,
    k_step: nat,
    pre: ThreadState,
    v: IdealValues,
    events: Seq<MemoryEvent>,
    len: nat,
)
    requires
        spec_state_well_formed(pre),
        pre.pc == mp.p1_hdr + 27,
        pre.r.len() == p.reg_r_count && pre.rd.len() == p.reg_rd_count && pre.f.len()
            == p.reg_f_count && pre.h.len() == p.reg_h_count && pre.p.len() == p.reg_p_count,
        pre.mem == mem,
        v.words == Map::<int, Cut>::empty(),
        between_exec_spec(
            p,
            kernel_lines(p),
            (mp.p1_hdr + 27) as nat,
            len,
            mp.i_r,
            mp.group_r,
            mp.width_r,
            mp.end_r,
            mp.max_f,
        ) is Some,
        next_prefix(kernel_lines(p), ctx, init, k_step, pre),
        ideal_after(kernel_lines(p), ctx, init, k_step) == Some(v),
        spec_collect_trace_events(kernel_lines(p), ctx, init, k_step) == events,
    ensures
        ({
            let lines = kernel_lines(p);
            let post = spec_trace_state_after(lines, ctx, init, k_step + len);
            let u = ideal_after(lines, ctx, init, k_step + len);
            let (br, bf) = between_exec_spec(
                p,
                lines,
                (mp.p1_hdr + 27) as nat,
                len,
                mp.i_r,
                mp.group_r,
                mp.width_r,
                mp.end_r,
                mp.max_f,
            )->Some_0;
            &&& next_prefix(lines, ctx, init, k_step + len, post)
            &&& post.pc == mp.p1_hdr + 27 + len
            &&& spec_state_well_formed(post)
            &&& post.mem == mem && post.rd == pre.rd && post.h == pre.h && post.p == pre.p
            &&& post.r.len() == pre.r.len() && post.f.len() == pre.f.len()
            &&& (forall|id: int|
                0 <= id < pre.r.len() && mp.live_r_between(id as u32) ==> post.r[id] == pre.r[id])
            &&& post.f[mp.max_f.id as int] == pre.f[mp.max_f.id as int]
            &&& u is Some && u->Some_0.words == Map::<int, Cut>::empty()
            &&& ideal_reg(post, u->Some_0, mp.max_f) == ideal_reg(pre, v, mp.max_f)
            &&& br.len() == p.reg_r_count && bf.len() == p.reg_f_count
            &&& (forall|id: int|
                0 <= id < br.len() && (#[trigger] br[id]) is Some ==> post.r[id] == Some(
                    br[id]->Some_0 as int,
                ))
            &&& (forall|id: int|
                0 <= id < bf.len() && (#[trigger] bf[id]) is Some ==> {
                    &&& post.f[id] == Some(0int)
                    &&& ideal_reg(post, u->Some_0, RegF32 { id: id as u32 }) == Some(
                        Cut::point(0real),
                    )
                })
            &&& spec_collect_trace_events(lines, ctx, init, k_step + len) == events
        }),
    decreases len,
{
    hide(spec_valid);
    hide(MatchedSpec::valid);
    hide(spec_step);
    hide(ideal_step);
    hide(spec_step_mem_event);
    hide(next_prefix);
    let lines = kernel_lines(p);
    if len == 0 {
        lemma_prefix_state(lines, ctx, init, k_step, pre);
        return;
    }
    let prev_len = (len - 1) as nat;
    lemma_between(s, l, ms, p, mp, ctx, mem, init, k_step, pre, v, events, prev_len);
    let st = spec_trace_state_after(lines, ctx, init, k_step + prev_len);
    let vt = ideal_after(lines, ctx, init, k_step + prev_len)->Some_0;
    let inst = lines[(mp.p1_hdr + 27 + prev_len) as int]->Inst_inst;
    match inst {
        KernelInst::MovU32 { dst_r, src_u32: U32Operand::Imm { val } } => {
            lemma_step_mov_u32(lines, ctx, init, k_step + prev_len, st, vt, events, dst_r, val);
        },
        KernelInst::MovF32 { dst_f, src_f32: F32Operand::Bits { bits } } => {
            assert(Storage::F32.finite(0) && Storage::F32.decode(0) == 0real) by {
                reveal(vstd::arithmetic::power::pow);
                assert(Storage::F32.finite(0) && Storage::F32.decode(0) == 0real) by (compute);
            }
            lemma_step_mov_f32_bits(
                lines,
                ctx,
                init,
                k_step + prev_len,
                st,
                vt,
                events,
                dst_f,
                bits,
            );
        },
        _ => {},
    }
}

} // verus!
