//! Register setup after the parameter selection. The path records actual
//! prefetches, not an assumed sequence of successful instruction responses.
use super::*;
use crate::satisfaction::grid::joint;
use crate::satisfaction::grouped::{
    publication as events,
    realization::{packet, Requests},
    work,
};
use crate::warp::matrix::values::MatrixValues;
use dispatch::run;

verus! {

pub open spec fn register_only(line: FlatPtxLine) -> bool {
    line matches FlatPtxLine::Inst { inst } && (inst is SmemBase || inst is AddU32 || inst is AndB32
        || inst is MovU32 || inst is SetpU32 || inst matches KernelInst::ReadSpecial {
        reg: SpecialReg::LaneId,
        ..
    })
}

pub open spec fn local(b: Cta, x: Local, pc: nat) -> bool {
    let w = x.group.warp;
    &&& x.group.status is Ready && x.group.round == pc && x.visits == Seq::<nat>::empty()
    &&& rounds::full(w)
    &&& forall|a: int|
        0 <= a < 32 ==> {
            let t = #[trigger] w.threads[a];
            &&& t.pc == pc && spec_state_well_formed(t) && spec_same_register_shape(b.init, t)
            &&& t.mem == b.init.mem && w.traces[a] == Seq::<MemoryEvent>::empty()
        }
}

pub open spec fn clean(b: Cta, z: Live, pc: nat) -> bool {
    &&& b.warps == 1 && barrier::eligible(b, z.xs, 0) && dispatch::coherent(z)
    &&& z.seen == Map::empty() && z.views[0].len() == 32
    &&& local(b, z.xs[0], pc)
}

/// Apply to the frame returned by `lemma_entry` at warp zero.
pub proof fn lemma_start(l: &CoreLaunch, p: Placement, b: Cta, z: Live)
    requires
        b.warps == 1,
        ready(l, p, b, z, 0),
        frame(b, realization::initial(b), 0, z),
        forall|a: int|
            0 <= a < 32 ==> {
                let t = #[trigger] z.xs[0].group.warp.threads[a];
                t.pc == 1 && t.mem == b.init.mem
            },
    ensures
        clean(b, z, 1),
{
    hide(words::advance);
    hide(placement::admissible);
    let w = z.xs[0].group.warp;
    assert forall|a: int| 0 <= a < 32 implies spec_state_well_formed(#[trigger] w.threads[a]) by {
        assert(w.threads[a].pc == 1);
    }
}

proof fn lemma_lane(
    lines: Seq<FlatPtxLine>,
    c: ThreadContext,
    s: ThreadState,
    t: ThreadState,
    n: nat,
)
    requires
        s.pc < lines.len(),
        register_only(lines[s.pc as int]),
        spec_state_well_formed(s),
        spec_step(lines, c, s) == StepOutcome::Next(t),
    ensures
        spec_state_well_formed(t),
        spec_same_register_shape(s, t),
        t.pc == s.pc + 1,
        t.mem == s.mem,
        spec_step_mem_event(lines, c, s, n) is None,
{
    hide(spec_state_well_formed);
    hide(spec_eval_and_b32);
    hide(spec_eval_add_u32);
    hide(spec_eval_setp_u32);
    lemma_step_result_well_formed(lines, c, s);
    match lines[s.pc as int]->Inst_inst {
        KernelInst::ReadSpecial { .. } => {},
        KernelInst::MovU32 { .. } => {},
        KernelInst::AddU32 { .. } => {},
        KernelInst::AndB32 { .. } => {},
        KernelInst::SetpU32 { .. } => {},
        _ => {},
    }
}

proof fn lemma_scalar(b: Cta, x: Local, pc: nat)
    requires
        local(b, x, pc),
        pc < b.lines.len(),
        register_only(b.lines[pc as int]),
        !barrier::at_work(b, 0, x),
        !(barrier::step(b, 0, x).group.status is Fault),
    ensures
        local(b, barrier::step(b, 0, x), pc + 1),
{
    hide(spec_state_well_formed);
    hide(spec_exec_inst);
    hide(spec_step_mem_event);
    hide(crate::ideal::ideal_step);
    hide(warp::shuffle::ideal_shuffle_step);
    hide(barrier::at_work);
    let w = x.group.warp;
    let c = joint::members(b.contexts, 0);
    assert(w.threads[0].pc == pc);
    assert(!grouped::terminal(b.lines, c, w));
    let v = barrier::step(b, 0, x).group.warp;
    assert(grouped::advances(b.lines, c, x.group, v));
    assert(rounds::ordinary(b.lines, c, x.group.round, w, v));
    assert forall|a: int| 0 <= a < 32 implies {
        let t = #[trigger] v.threads[a];
        &&& t.pc == pc + 1 && spec_state_well_formed(t) && spec_same_register_shape(b.init, t)
        &&& t.mem == b.init.mem && v.traces[a] == Seq::<MemoryEvent>::empty()
    } by {
        lemma_lane(b.lines, c[a], w.threads[a], v.threads[a], x.group.round);
    }
}

proof fn lemma_selection(
    l: &CoreLaunch,
    p: Placement,
    b: Cta,
    q: Requests,
    z: Live,
    pc: nat,
    y: Live,
)
    requires
        clean(b, z, pc),
        pc < b.lines.len(),
        register_only(b.lines[pc as int]),
        dispatch::apply(l, p, b, q, z, 0) == Some(y),
    ensures
        clean(b, y, pc + 1),
{
    hide(packet::service);
    hide(realization::safe_issue);
    hide(barrier::step);
    hide(barrier::fixed);
    hide(events::separated);
    hide(events::bits);
    hide(events::ideals);
    hide(work::evaluate);
    hide(placement::admissible);
    hide(placement::smem_base_step);
    hide(placement::matrix::step);
    hide(work::choices::allowed);
    hide(spec_state_well_formed);
    hide(words::transfer);
    let x = z.xs[0];
    assert(x.group.warp.threads[0].pc == pc);
    assert(!packet::handles(b, 0, x));
    assert(realization::service(l, p, b, q, z, 0) == Some(y));
    if barrier::at_work(b, 0, x) {
        assert(b.lines[pc as int]->Inst_inst is SmemBase);
        let r = realization::response(l, p, b, 0, x, z.views[0], z.seen, q)->Some_0;
        let bits = events::bits(z.seen, x.visits.len());
        let values = MatrixValues {
            packed: z.views[0],
            shared: events::ideals(z.seen, x.visits.len()),
        };
        let want = q((0, x.group.round));
        work::lemma_effect(l, p, b, 0, x, bits, values, want, r);
        work::frame::lemma_frame(l, p, b, 0, x, bits, values, want, r);
        assert(r.event is None);
        assert(local(b, y.xs[0], pc + 1));
    } else {
        lemma_scalar(b, x, pc);
    }
}

/// The post-PC can equal the line count. In that case there is no next
/// fetch, but all lanes still reach the same well-formed boundary.
pub proof fn lemma_prefix(
    l: &CoreLaunch,
    p: Placement,
    b: Cta,
    q: Requests,
    z: Live,
    s: Seq<int>,
) -> (u: run::Trace)
    requires
        ready(l, p, b, z, 0),
        clean(b, z, 1),
        s.len() < b.lines.len(),
        forall|i: int| 0 <= i < s.len() ==> #[trigger] s[i] == 0,
        forall|i: int| 1 <= i <= s.len() ==> #[trigger] register_only(b.lines[i]),
        run::steps(l, p, b, q, run::empty(z), s) is Some,
    ensures
        run::steps(l, p, b, q, run::empty(z), s) == Some(u),
        clean(b, u.live, s.len() + 1),
        s.len() + 1 < b.lines.len() ==> ready(l, p, b, u.live, 0),
        u.paths.len() == 1 && u.paths[0].len() == s.len(),
        forall|i: int|
            0 <= i < s.len() ==> {
                let x = #[trigger] u.paths[0][i];
                &&& local(b, x, (i + 1) as nat)
                &&& register_only(b.lines[x.group.warp.threads[0].pc as int])
            },
    decreases s.len(),
{
    hide(dispatch::apply);
    hide(dispatch::coherent);
    hide(barrier::fixed);
    hide(barrier::released);
    hide(placement::admissible);
    hide(spec_state_well_formed);
    hide(barrier::warpgroup::together);
    let r = run::steps(l, p, b, q, run::empty(z), s)->Some_0;
    if s.len() > 0 {
        let t = s.drop_last();
        let a = lemma_prefix(l, p, b, q, z, t);
        assert(s.last() == 0);
        assert(register_only(b.lines[s.len() as int]));
        lemma_selection(l, p, b, q, a.live, s.len(), r.live);
        assert(r.paths[0] == a.paths[0].push(a.live.xs[0]));
        assert forall|i: int| 0 <= i < s.len() implies {
            let x = #[trigger] r.paths[0][i];
            &&& local(b, x, (i + 1) as nat)
            &&& register_only(b.lines[x.group.warp.threads[0].pc as int])
        } by {
            if i < t.len() {
                assert(r.paths[0][i] == a.paths[0][i]);
            } else {
                assert(a.live.xs[0].group.warp.threads[0].pc == s.len());
            }
        }
    }
    assert(r.live.xs[0].group.warp.threads[0].pc == s.len() + 1);
    r
}

} // verus!
