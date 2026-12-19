//! Pass-2 loop body tail and single-trip execution proofs.
use super::super::dot::*;
use super::super::error::*;
use super::super::geometry::*;
use super::super::spec::*;
use super::super::steps::*;
use super::pass2_acc::*;
use super::pass2_v::*;
use super::pass2_weight::*;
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

/// Pass 2 body tail (11 steps after `dot2`: V load + shifted exp + masked zero + fma/add).
proof fn lemma_pass2_body_tail(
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
    pre: ThreadState,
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
        t < grid_threads(l),
        ctx.target_arch == l.target_arch,
        ctx.coords == thread_coords(l, t),
        cells::binding(s, inp, l.params@, ctx, mem),
        mp.valid(s, p, ms, kernel_lines(p)),
        0 <= k < ms.geom.time,
        0 <= k_star < ms.geom.time,
        spec_state_well_formed(pre),
        pre.pc == mp.p2_hdr + 22,
        pre.r.len() == p.reg_r_count && pre.rd.len() == p.reg_rd_count && pre.f.len()
            == p.reg_f_count && pre.h.len() == p.reg_h_count && pre.p.len() == p.reg_p_count,
        pre.mem == mem,
        v.words == Map::<int, Cut>::empty(),
        m_ideal.wf(),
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
            &&& pre.rd[mp.v_ptr.id as int] == Some(ctx.params_u64[ms.v_buf] as int)
            &&& pre.rd[mp.comp.id as int] == Some(r.component() * 2)
            &&& pre.r[mp.dot2.key_r.id as int] == Some(r.key(k))
            &&& pre.f[mp.dot2.score_f.id as int] == Some(scores[k])
            &&& ideal_reg(pre, v, mp.dot2.score_f) == Some(scale::ideal(dots[k]))
            &&& pre.p[mp.dot2.mask_p.id as int] == Some(k > r.i())
            &&& pre.f[mp.max_f.id as int] == Some(sh.maximum())
            &&& ideal_reg(pre, v, mp.max_f) == Some(m_ideal)
            &&& pre.f[mp.num_f.id as int] is Some
            &&& pre.f[mp.mass_f.id as int] is Some
            &&& acc_inv(
                l.target_arch,
                ms.geom.time,
                xs,
                sh,
                k_star,
                k,
                pre.f[mp.num_f.id as int]->Some_0,
                pre.f[mp.mass_f.id as int]->Some_0,
            )
            &&& ideal_reg(pre, v, mp.num_f) == Some(pk.numerator)
            &&& ideal_reg(pre, v, mp.mass_f) == Some(pk.mass)
        }),
        next_prefix(kernel_lines(p), ctx, init, k_step, pre),
        ideal_after(kernel_lines(p), ctx, init, k_step) == Some(v),
        spec_collect_trace_events(kernel_lines(p), ctx, init, k_step) == events,
        cells::accesses_allowed(s, inp, ctx, events),
        forall|ei: int| 0 <= ei < events.len() ==> !(#[trigger] events[ei]).is_write,
    ensures
        ({
            let lines = kernel_lines(p);
            let post = spec_trace_state_after(lines, ctx, init, k_step + 11);
            let u = ideal_after(lines, ctx, init, k_step + 11);
            let ev2 = spec_collect_trace_events(lines, ctx, init, k_step + 11);
            let r = ms.geom.row_at(l, t);
            let dots = row_dots(s, inp, ms, r);
            let scores = row_scores(inp, ms, l.target_arch, r);
            let active = row_active(ms, r);
            let vw = row_v_words(inp, ms, r);
            let sh = make_shift(l.target_arch, scores, active);
            let xs = make_samples(dots, active, vw);
            let pk1 = xs.fold(0, k + 1, m_ideal);
            &&& next_prefix(lines, ctx, init, k_step + 11, post)
            &&& post.pc == mp.p2_hdr + 33
            &&& spec_state_well_formed(post)
            &&& post.mem == mem && post.r == pre.r && post.p == pre.p
            &&& post.rd.len() == pre.rd.len() && post.f.len() == pre.f.len() && post.h.len()
                == pre.h.len()
            &&& (forall|id: int|
                0 <= id < pre.rd.len() && mp.live_rd(id as u32) ==> post.rd[id] == pre.rd[id])
            &&& post.f[mp.max_f.id as int] == pre.f[mp.max_f.id as int]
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
    hide(spec_trace_state_after);
    hide(ideal_after);
    hide(spec_collect_trace_events);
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
    hide(spec_state_well_formed);
    let lines = kernel_lines(p);
    lemma_pass2_v_load(s, l, ms, p, mp, inp, ctx, mem, init, k_step, pre, v, events, t, k);
    let s4 = spec_trace_state_after(lines, ctx, init, k_step + 4);
    let v4 = ideal_after(lines, ctx, init, k_step + 4)->Some_0;
    let ev4 = spec_collect_trace_events(lines, ctx, init, k_step + 4);
    assert(s4.f[mp.dot2.score_f.id as int] == pre.f[mp.dot2.score_f.id as int]
        && s4.f[mp.max_f.id as int] == pre.f[mp.max_f.id as int] && s4.f[mp.num_f.id as int]
        == pre.f[mp.num_f.id as int] && s4.f[mp.mass_f.id as int] == pre.f[mp.mass_f.id as int]
        && v4.regs.get(mp.dot2.score_f.id) == v.regs.get(mp.dot2.score_f.id) && v4.regs.get(
        mp.max_f.id,
    ) == v.regs.get(mp.max_f.id) && v4.regs.get(mp.num_f.id) == v.regs.get(mp.num_f.id)
        && v4.regs.get(mp.mass_f.id) == v.regs.get(mp.mass_f.id)) by {
        reveal(MatchedProgram::valid_pass2);
    }
    lemma_pass2_weight(
        s,
        l,
        ms,
        p,
        mp,
        inp,
        ctx,
        mem,
        init,
        k_step + 4,
        s4,
        v4,
        ev4,
        t,
        k,
        m_ideal,
    );
    let s9 = spec_trace_state_after(lines, ctx, init, k_step + 9);
    let v9 = ideal_after(lines, ctx, init, k_step + 9)->Some_0;
    lemma_pass2_acc(
        s,
        l,
        ms,
        p,
        mp,
        inp,
        ctx,
        mem,
        init,
        k_step + 9,
        s9,
        v9,
        ev4,
        t,
        k,
        k_star,
        m_ideal,
    );
}

/// One trip (`k -> k + 1`, 1435 steps) of Pass 2.
pub(super) proof fn lemma_pass2_trip(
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
        0 <= k < ms.geom.time,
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
            let end = spec_trace_state_after(lines, ctx, init, k_step + 1435);
            let u = ideal_after(lines, ctx, init, k_step + 1435);
            let ev2 = spec_collect_trace_events(lines, ctx, init, k_step + 1435);
            let r = ms.geom.row_at(l, t);
            let dots = row_dots(s, inp, ms, r);
            let scores = row_scores(inp, ms, l.target_arch, r);
            let active = row_active(ms, r);
            let vw = row_v_words(inp, ms, r);
            let sh = make_shift(l.target_arch, scores, active);
            let xs = make_samples(dots, active, vw);
            let pk1 = xs.fold(0, k + 1, m_ideal);
            &&& next_prefix(lines, ctx, init, k_step + 1435, end)
            &&& end.pc == mp.p2_hdr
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
            &&& end.r[mp.j2_r.id as int] == Some(k + 1)
            &&& end.f[mp.max_f.id as int] == Some(sh.maximum())
            &&& end.f[mp.num_f.id as int] is Some
            &&& end.f[mp.mass_f.id as int] is Some
            &&& acc_inv(
                l.target_arch,
                ms.geom.time,
                xs,
                sh,
                k_star,
                k + 1,
                end.f[mp.num_f.id as int]->Some_0,
                end.f[mp.mass_f.id as int]->Some_0,
            )
            &&& u is Some && u->Some_0.words == Map::<int, Cut>::empty()
            &&& ideal_reg(end, u->Some_0, mp.max_f) == Some(m_ideal)
            &&& ideal_reg(end, u->Some_0, mp.num_f) == Some(pk1.numerator)
            &&& ideal_reg(end, u->Some_0, mp.mass_f) == Some(pk1.mass)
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
    let cl = mp.p2_loop();
    let time = ms.geom.time as int;

    lemma_header_enter(lines, ctx, cl, init, k_step, cur, v, events, k, time);
    let s1 = spec_trace_state_after(lines, ctx, init, k_step + 3);
    lemma_dot_block(
        s,
        l,
        ms,
        p,
        &mp.dot2,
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
        mp.j2_r,
        mp.i_r,
        mp.width_r,
        mp.k_ptr,
        mp.q_row,
    );
    let s2 = spec_trace_state_after(lines, ctx, init, k_step + 1422);
    let v2 = ideal_after(lines, ctx, init, k_step + 1422)->Some_0;
    let ev2 = spec_collect_trace_events(lines, ctx, init, k_step + 1422);
    assert(s2.f[mp.dot2.score_f.id as int] == Some(
        row_scores(inp, ms, l.target_arch, ms.geom.row_at(l, t))[k],
    ) && ideal_reg(s2, v2, mp.dot2.score_f) == Some(
        scale::ideal(row_dots(s, inp, ms, ms.geom.row_at(l, t))[k]),
    ) && v2.regs.get(mp.max_f.id) == v.regs.get(mp.max_f.id) && v2.regs.get(mp.num_f.id)
        == v.regs.get(mp.num_f.id) && v2.regs.get(mp.mass_f.id) == v.regs.get(mp.mass_f.id)) by {
        reveal(row_scores);
        reveal(row_dots);
    }
    lemma_pass2_body_tail(
        s,
        l,
        ms,
        p,
        mp,
        inp,
        ctx,
        mem,
        init,
        k_step + 1422,
        s2,
        v2,
        ev2,
        t,
        k,
        k_star,
        m_ideal,
    );
    let s3 = spec_trace_state_after(lines, ctx, init, k_step + 1433);
    let v3 = ideal_after(lines, ctx, init, k_step + 1433)->Some_0;
    let ev3 = spec_collect_trace_events(lines, ctx, init, k_step + 1433);
    lemma_latch_back(lines, ctx, cl, init, k_step + 1433, s3, v3, ev3, k, time);
}

} // verus!
