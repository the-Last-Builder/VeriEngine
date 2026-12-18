//! The service machine keeps lane-local images. Exclude raw conflicts from
//! actual fetches before using any visibility condition on a refreshed view.
use super::*;
use crate::footprint::*;
use crate::hazards::*;
use crate::visibility::*;
use crate::warp::shuffle::*;

verus! {

/// A reached event persists at the same occurrence, not merely somewhere
/// among events with a similar PC or address.
proof fn lemma_occurrence(
    lines: Seq<FlatPtxLine>,
    c: Seq<ThreadContext>,
    init: ThreadState,
    k: nat,
    pre: WarpState,
    n: nat,
    end: WarpState,
    l: int,
    i: int,
)
    requires
        rounds::prefix(lines, c, init, k, pre),
        rounds::prefix(lines, c, init, n, end),
        k <= n,
        0 <= l < 32,
        0 <= i < pre.traces[l].len(),
    ensures
        i < end.traces[l].len(),
        end.traces[l][i] == pre.traces[l][i],
    decreases n,
{
    hide(spec_step);
    hide(ideal_step);
    hide(spec_step_mem_event);
    hide(shuffle_step);
    hide(ideal_shuffle_step);
    if k == n {
        rounds::lemma_prefix_unique(lines, c, init, n, pre, end);
    } else {
        let m = (n - 1) as nat;
        let prev = rounds::lemma_last(lines, c, init, m, end);
        lemma_occurrence(lines, c, init, k, pre, m, prev, l, i);
        if rounds::ordinary(lines, c, m, prev, end) {
            assert(spec_step(lines, c[l], prev.threads[l]) is Next);
        }
    }
}

proof fn lemma_grid_occurrence(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    init: ThreadState,
    ns: Seq<nat>,
    ends: Seq<WarpState>,
    schedule: Seq<int>,
    t: int,
    i: int,
)
    requires
        joint::family(lines, contexts, init, ns, ends),
        admissible(lines, contexts, init, schedule),
        occurrence(joint::traces(snapshots(run(lines, contexts, init, schedule))), t, i),
    ensures
        occurrence(joint::traces(ends), t, i),
        joint::traces(snapshots(run(lines, contexts, init, schedule)))[t][i] == joint::traces(
            ends,
        )[t][i],
{
    hide(rounds::path);
    hide(spec_step);
    hide(run);
    lemma_services(lines, contexts, init, ns, ends, schedule);
    let g = t / 32;
    let x = run(lines, contexts, init, schedule)[g];
    lemma_occurrence(lines, members(contexts, g), init, x.round, x.warp, ns[g], ends[g], t % 32, i);
}

pub proof fn lemma_prefix_conflict_free(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    init: ThreadState,
    ns: Seq<nat>,
    ends: Seq<WarpState>,
    schedule: Seq<int>,
)
    requires
        joint::family(lines, contexts, init, ns, ends),
        conflict_free(joint::traces(ends)),
        admissible(lines, contexts, init, schedule),
    ensures
        conflict_free(joint::traces(snapshots(run(lines, contexts, init, schedule)))),
{
    hide(joint::family);
    hide(joint::traces);
    hide(run);
    hide(admissible);
    let now = joint::traces(snapshots(run(lines, contexts, init, schedule)));
    let all = joint::traces(ends);
    assert forall|t: int, i: int, u: int, j: int|
        occurrence(now, t, i) && occurrence(now, u, j) && t != u implies !conflicts(
        #[trigger] now[t][i],
        #[trigger] now[u][j],
    ) by {
        lemma_grid_occurrence(lines, contexts, init, ns, ends, schedule, t, i);
        lemma_grid_occurrence(lines, contexts, init, ns, ends, schedule, u, j);
        assert(!conflicts(all[t][i], all[u][j]));
    }
}

/// At a ready frontier even an as-yet unserviced memory instruction has a
/// corresponding occurrence. Ret and shuffle cannot make a memory attempt.
proof fn lemma_fetch(
    lines: Seq<FlatPtxLine>,
    c: Seq<ThreadContext>,
    init: ThreadState,
    n: nat,
    end: WarpState,
    x: Group,
    l: int,
)
    requires
        rounds::returned(lines, c, init, n, end),
        aligned(lines, c, init, n, end, x),
        x.status is Ready,
        0 <= l < 32,
    ensures
        ({
            let s = x.warp.threads[l];
            let i = x.warp.traces[l].len() as int;
            &&& s.pc < lines.len()
            &&& spec_fetched_access(lines[s.pc as int]) is Some ==> {
                let e = end.traces[l][i];
                &&& i < end.traces[l].len()
                &&& spec_matches_attempt(lines, s, x.round, e)
                &&& spec_step_mem_event(lines, c[l], s, x.round) == Some(e)
                &&& spec_mem_event_fields(lines, c[l], s, x.round, e)
            }
        }),
{
    hide(spec_exec_inst);
    hide(spec_step_mem_event);
    hide(ideal_step);
    hide(ideal_shuffle_step);
    lemma_attempt(lines, c, init, n, end, x);
    let s = x.warp.threads[l];
    if x.round == n {
        assert(spec_step(lines, c[l], s) is Terminated);
    } else {
        let y = attempt(lines, c, x);
        if rounds::collective(lines, x.warp, y.warp) {
            lemma_shuffle_lane(lines, x.warp.threads, y.warp.threads, l);
        } else {
            assert(spec_step(lines, c[l], s) is Next);
            lemma_step_mem_event_iff_access(lines, c[l], s, x.round);
            if let Some(e) = spec_step_mem_event(lines, c[l], s, x.round) {
                lemma_step_mem_event_fields(lines, c[l], s, x.round, e);
                let i = x.warp.traces[l].len() as int;
                assert(y.warp.traces[l][i] == e);
                lemma_occurrence(lines, c, init, y.round, y.warp, n, end, l, i);
            }
        }
    }
}

pub open spec fn lane(groups: Seq<Group>, t: int) -> ThreadState
    recommends
        0 <= t < 32 * groups.len(),
{
    groups[t / 32].warp.threads[t % 32]
}

/// For every ready lane this identifies the fetch by *address evaluation*,
/// not by assuming that its bytes were visible or that it could commit.
pub open spec fn covered(
    lines: Seq<FlatPtxLine>,
    groups: Seq<Group>,
    ends: Seq<WarpState>,
    t: int,
) -> bool {
    let s = lane(groups, t);
    let i = joint::traces(snapshots(groups))[t].len() as int;
    let all = joint::traces(ends);
    &&& s.pc < lines.len()
    &&& spec_fetched_access(lines[s.pc as int]) matches Some((rd, write, width)) ==> {
        let e = all[t][i];
        &&& occurrence(all, t, i)
        &&& spec_current_rd(s, rd) == Ok(e.addr)
        &&& e.width == width && e.is_write == write
        &&& forall|u: int, a: int|
            t != u && e.addr <= a < e.addr + e.width ==> !(#[trigger] thread_writes_byte(all, u, a))
    }
}

/// Visibility in the local model: a load reads its initial bytes or the
/// latest covering own stores, and no other lane can write those bytes.
pub open spec fn visible(
    lines: Seq<FlatPtxLine>,
    init: ThreadState,
    groups: Seq<Group>,
    ends: Seq<WarpState>,
) -> bool {
    forall|t: int|
        0 <= t < groups.len() * 32 && eligible(groups, t / 32) ==> {
            let s = #[trigger] lane(groups, t);
            &&& covered(lines, groups, ends, t)
            &&& spec_attempted_load(lines, s) matches Some((addr, width)) ==> forall|a: int|
                addr <= a < addr + width ==> #[trigger] trace_byte_effect(
                    init.mem,
                    s.mem,
                    joint::traces(snapshots(groups))[t],
                    a,
                )
        }
}

pub proof fn lemma_visibility(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    init: ThreadState,
    ns: Seq<nat>,
    ends: Seq<WarpState>,
    schedule: Seq<int>,
)
    requires
        joint::family(lines, contexts, init, ns, ends),
        conflict_free(joint::traces(ends)),
        admissible(lines, contexts, init, schedule),
    ensures
        ({
            let groups = run(lines, contexts, init, schedule);
            &&& forall|t: int|
                0 <= t < groups.len() * 32 && eligible(groups, t / 32) ==> #[trigger] covered(
                    lines,
                    groups,
                    ends,
                    t,
                )
            &&& spec_state_well_formed(init) ==> visible(lines, init, groups, ends)
        }),
{
    hide(run);
    hide(spec_step);
    hide(trace_byte_effect);
    hide(spec_mem_event_fields);
    lemma_services(lines, contexts, init, ns, ends, schedule);
    let groups = run(lines, contexts, init, schedule);
    let all = joint::traces(ends);
    assert forall|t: int|
        0 <= t < groups.len() * 32 && eligible(groups, t / 32) implies #[trigger] covered(
        lines,
        groups,
        ends,
        t,
    ) by {
        let g = t / 32;
        let x = groups[g];
        lemma_fetch(lines, members(contexts, g), init, ns[g], ends[g], x, t % 32);
        let s = lane(groups, t);
        let i = x.warp.traces[t % 32].len() as int;
        if let Some((rd, write, width)) = spec_fetched_access(lines[s.pc as int]) {
            let e = all[t][i];
            assert(e == ends[g].traces[t % 32][i]);
            assert forall|u: int, a: int| t != u && e.addr <= a < e.addr + e.width implies !(
            #[trigger] thread_writes_byte(all, u, a)) by {
                if thread_writes_byte(all, u, a) {
                    let j = choose|j: int|
                        occurrence(all, u, j) && writes_byte(#[trigger] all[u][j], a);
                    lemma_writer_exclusive(all, u, j, t, i, a);
                }
            }
        }
    }
    if spec_state_well_formed(init) {
        assert forall|t: int| 0 <= t < groups.len() * 32 && eligible(groups, t / 32) implies {
            let s = #[trigger] lane(groups, t);
            &&& covered(lines, groups, ends, t)
            &&& spec_attempted_load(lines, s) matches Some((addr, width)) ==> forall|a: int|
                addr <= a < addr + width ==> #[trigger] trace_byte_effect(
                    init.mem,
                    s.mem,
                    joint::traces(snapshots(groups))[t],
                    a,
                )
        } by {
            let g = t / 32;
            let x = groups[g];
            rounds::memory::lemma_prefix_memory(lines, members(contexts, g), init, x.round, x.warp);
            assert(covered(lines, groups, ends, t));
        }
    }
}

/// Apply to the two pre-service prefixes of any attempts, including different
/// lanes of one simultaneous round. No shared-visibility premise is used.
pub proof fn lemma_exclusion(
    lines: Seq<FlatPtxLine>,
    left: Seq<Group>,
    right: Seq<Group>,
    ends: Seq<WarpState>,
    t: int,
    u: int,
)
    requires
        conflict_free(joint::traces(ends)),
        covered(lines, left, ends, t),
        covered(lines, right, ends, u),
        t != u,
    ensures
        ({
            let s = lane(left, t);
            let r = lane(right, u);
            match (
                spec_fetched_access(lines[s.pc as int]),
                spec_fetched_access(lines[r.pc as int]),
            ) {
                (Some((rd, write, width)), Some((other, other_write, other_width))) => {
                    let a = spec_current_rd(s, rd);
                    let b = spec_current_rd(r, other);
                    &&& a is Ok && b is Ok
                    &&& write || other_write ==> a->Ok_0 + width <= b->Ok_0 || b->Ok_0 + other_width
                        <= a->Ok_0
                },
                _ => true,
            }
        }),
{
    let all = joint::traces(ends);
    let i = joint::traces(snapshots(left))[t].len() as int;
    let j = joint::traces(snapshots(right))[u].len() as int;
    if occurrence(all, t, i) && occurrence(all, u, j) {
        assert(!conflicts(all[t][i], all[u][j]));
    }
}

/// A refreshed load need only see the requested bytes, and even that
/// contract is conditional on absence of foreign stores. It cannot change
/// the private result, the recorded event, or the ideal transfer.
pub proof fn lemma_visible_read(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    init: ThreadState,
    ns: Seq<nat>,
    ends: Seq<WarpState>,
    schedule: Seq<int>,
    t: int,
    addr: int,
    width: nat,
    bytes: Map<int, int>,
)
    requires
        joint::family(lines, contexts, init, ns, ends),
        conflict_free(joint::traces(ends)),
        spec_state_well_formed(init),
        admissible(lines, contexts, init, schedule),
        0 <= t < contexts.len(),
        ({
            let groups = run(lines, contexts, init, schedule);
            &&& eligible(groups, t / 32)
            &&& spec_attempted_load(lines, lane(groups, t)) == Some((addr, width))
            &&& forall|a: int|
                addr <= a < addr + width && (forall|u: int|
                    u != t ==> !(#[trigger] thread_writes_byte(joint::traces(ends), u, a)))
                    ==> #[trigger] trace_byte_effect(
                    init.mem,
                    bytes,
                    joint::traces(snapshots(groups))[t],
                    a,
                )
        }),
    ensures
        ({
            let groups = run(lines, contexts, init, schedule);
            let x = groups[t / 32];
            let s = lane(groups, t);
            let view = ThreadState { mem: bytes, ..s };
            let ctx = members(contexts, t / 32)[t % 32];
            let v = x.warp.ideals[t % 32];
            &&& spec_same_load_bytes(view, s, addr, width)
            &&& spec_is_next(lines, ctx, view)
            &&& spec_same_private(spec_next_state(lines, ctx, view), spec_next_state(lines, ctx, s))
            &&& spec_step_mem_event(lines, ctx, view, x.round) == spec_step_mem_event(
                lines,
                ctx,
                s,
                x.round,
            )
            &&& ideal_step(lines, ctx, view, v) == ideal_step(lines, ctx, s, v)
        }),
{
    hide(spec_step);
    hide(spec_step_mem_event);
    hide(run);
    hide(trace_byte_effect);
    hide(ideal_f32);
    reveal_with_fuel(spec_bytes_initialized, 5);
    lemma_services(lines, contexts, init, ns, ends, schedule);
    lemma_visibility(lines, contexts, init, ns, ends, schedule);
    let groups = run(lines, contexts, init, schedule);
    let g = t / 32;
    let l = t % 32;
    let x = groups[g];
    let c = members(contexts, g);
    let s = lane(groups, t);
    let view = ThreadState { mem: bytes, ..s };
    let events = joint::traces(snapshots(groups))[t];
    lemma_fetch(lines, c, init, ns[g], ends[g], x, l);
    assert(covered(lines, groups, ends, t));
    let e = joint::traces(ends)[t][events.len() as int];
    assert(spec_step_mem_event(lines, c[l], s, x.round) == Some(e));
    assert(e.addr == addr && !e.is_write);
    assert forall|a: int| addr <= a < addr + width implies #[trigger] byte_unchanged(
        s.mem,
        bytes,
        a,
    ) by {
        assert forall|u: int| u != t implies !(#[trigger] thread_writes_byte(
            joint::traces(ends),
            u,
            a,
        )) by {};
        lemma_trace_byte_functional(init.mem, s.mem, bytes, events, a);
    }
    assert(byte_unchanged(s.mem, bytes, addr));
    assert(byte_unchanged(s.mem, bytes, addr + 1));
    if width == 4 {
        assert(byte_unchanged(s.mem, bytes, addr + 2));
        assert(byte_unchanged(s.mem, bytes, addr + 3));
    }
    assert(spec_same_load_bytes(view, s, addr, width));
    lemma_replay_step(lines, c[l], s, view, x.round);
}

} // verus!
