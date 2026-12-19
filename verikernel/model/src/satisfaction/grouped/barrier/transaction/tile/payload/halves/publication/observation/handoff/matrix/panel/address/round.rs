//! Lift a lane-wise integer write into the selected CTA local step. In
//! particular, the total fallback of `spec_next_state` cannot justify a step.
use super::*;
use crate::ideal;
use crate::warp::shuffle;

verus! {

proof fn selected(b: barrier::Cta, h: int, x: barrier::Local, post: rounds::WarpState)
    requires
        !barrier::at_barrier(b.lines, grouped::members(b.contexts, h), x.group.warp),
        !barrier::at_work(b, h, x),
        shuffle::shuffle_step(b.lines, x.group.warp.threads) is None,
        rounds::ordinary(
            b.lines,
            grouped::members(b.contexts, h),
            x.group.round,
            x.group.warp,
            post,
        ),
    ensures
        barrier::step(b, h, x).group.warp == post,
        barrier::step(b, h, x).group.round == x.group.round + 1,
        barrier::step(b, h, x).group.status is Ready,
        barrier::step(b, h, x).visits == x.visits,
{
    hide(barrier::at_barrier);
    hide(barrier::at_work);
    hide(shuffle::shuffle_step);
    hide(ideal::ideal_step);
    hide(spec_step);
    hide(spec_step_mem_event);
    let c = grouped::members(b.contexts, h);
    let w = x.group.warp;
    assert(spec_step(b.lines, c[0], w.threads[0]) is Next);
    assert(grouped::advances(b.lines, c, x.group, post));
    let t = grouped::attempt(b.lines, c, x.group).warp;
    assert(rounds::ordinary(b.lines, c, x.group.round, w, t));
    assert forall|k: int|
        #![trigger t.threads[k]]
        #![trigger t.ideals[k]]
        #![trigger t.traces[k]]
        0 <= k < 32 implies {
        &&& t.threads[k] == post.threads[k]
        &&& t.ideals[k] == post.ideals[k]
        &&& t.traces[k] == post.traces[k]
    } by {
        assert(spec_step(b.lines, c[k], w.threads[k]) is Next);
    }
    assert(t.threads =~= post.threads);
    assert(t.ideals =~= post.ideals);
    assert(t.traces =~= post.traces);
}

pub open spec fn writes(line: FlatPtxLine, s: ThreadState, dst: Reg32, value: int) -> bool {
    match line {
        FlatPtxLine::Inst { inst: KernelInst::AndB32 { dst_r, src_r, mask } } => dst_r == dst
            && spec_eval_and_b32(s, src_r, mask) == Ok(value),
        FlatPtxLine::Inst { inst: KernelInst::MadLoU32 { dst_r, a_r, b_u32, c_r } } => dst_r == dst
            && spec_eval_mad_lo_u32(s, a_r, b_u32, c_r) == Ok(value),
        FlatPtxLine::Inst { inst: KernelInst::AddU32 { dst_r, lhs_r, rhs_u32 } } => dst_r == dst
            && spec_eval_add_u32(s, lhs_r, rhs_u32) == Ok(value),
        _ => false,
    }
}

pub proof fn lemma_write(
    b: barrier::Cta,
    h: int,
    x: barrier::Local,
    y: barrier::Local,
    dst: Reg32,
    value: spec_fn(int) -> int,
)
    requires
        y == barrier::step(b, h, x),
        rounds::participants(grouped::members(b.contexts, h)),
        rounds::full(x.group.warp),
        warp::warp_ready(b.lines, x.group.warp.threads),
        x.group.warp.threads[0].pc + 1 < b.lines.len(),
        forall|k: int|
            0 <= k < 32 ==> {
                let s = #[trigger] x.group.warp.threads[k];
                &&& dst.id < s.r.len()
                &&& writes(b.lines[s.pc as int], s, dst, value(k))
            },
    ensures
        committed(b, h, x, y),
        rounds::full(y.group.warp),
        warp::warp_ready(b.lines, y.group.warp.threads),
        forall|k: int|
            0 <= k < 32 ==> {
                let s = x.group.warp.threads[k];
                let t = #[trigger] y.group.warp.threads[k];
                &&& t == spec_with_pc(spec_set_r(s, dst.id, value(k)), s.pc + 1)
                &&& spec_current_r(t, dst) == Ok(value(k))
            },
{
    hide(barrier::step);
    hide(spec_eval_and_b32);
    hide(spec_eval_mad_lo_u32);
    hide(spec_eval_add_u32);
    let w = x.group.warp;
    let c = grouped::members(b.contexts, h);
    let threads = Seq::new(
        32,
        |k: int|
            {
                let s = w.threads[k];
                spec_with_pc(spec_set_r(s, dst.id, value(k)), s.pc + 1)
            },
    );
    let post = rounds::WarpState { threads, ..w };
    assert forall|k: int| 0 <= k < 32 implies {
        let s = w.threads[k];
        let t = #[trigger] threads[k];
        &&& spec_step(b.lines, c[k], s) == StepOutcome::Next(t)
        &&& ideal::ideal_step(b.lines, c[k], s, w.ideals[k]) == Some(w.ideals[k])
        &&& spec_step_mem_event(b.lines, c[k], s, x.group.round) is None
        &&& spec_state_well_formed(t)
        &&& spec_current_r(t, dst) == Ok(value(k))
    } by {
        let s = w.threads[k];
        assert(s.pc == w.threads[0].pc);
        assert(writes(b.lines[s.pc as int], s, dst, value(k)));
        lemma_step_result_well_formed(b.lines, c[k], s);
    }
    assert(rounds::ordinary(b.lines, c, x.group.round, w, post));
    assert(writes(b.lines[w.threads[0].pc as int], w.threads[0], dst, value(0)));
    selected(b, h, x, post);
}

} // verus!
