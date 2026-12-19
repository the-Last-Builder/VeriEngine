//! A service-count bound is not a time bound. Stuttering is unrestricted
//! except for eventual aggregate service while at least one warp is ready.
use super::*;
use verimath_model::analysis::Cut;

verus! {

/// Recover the service bound and the *same* physical and ideal endpoints
/// from satisfaction, for an arbitrary legal binding and joint stream.
/// No schedule, progress assumption or successful replay is supplied.
pub proof fn lemma_bound_family(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    inp: &InputState,
    base: ThreadContext,
    mem: Map<int, int>,
    choices: spec_fn(nat, nat) -> int,
) -> (witness: (Seq<nat>, Map<int, int>, Seq<WarpState>, Map<int, Cut>))
    requires
        kernel_satisfies_spec(s, p, l),
        has_joint_site(kernel_lines(p)),
        !needs_cta(kernel_lines(p)),
        grid_threads(l) > 1,
        cells::binding(s, inp, l.params@, base, mem),
    ensures
        spec_mem_well_formed(mem),
        ({
            let (ns, after, ends, words) = witness;
            joint::completed(
                s,
                p,
                inp,
                grid_contexts(l, base, choices),
                mem,
                ns,
                after,
                ends,
                words,
            )
        }),
{
    hide(joint::completed);
    hide(spec_valid);
    hide(unshared_abi_valid);
    hide(kernel_program_valid);
    let contexts = grid_contexts(l, base, choices);
    assert(grid::warp_service(p, contexts));
    assert(grid::grid_execution(s, p, inp, contexts, mem));
    let (ns, after) = choose|ns: Seq<nat>, after: Map<int, int>|
        joint::returned(s, p, inp, contexts, mem, ns, after);
    let (ends, words) = choose|ends: Seq<WarpState>, words: Map<int, Cut>| #[trigger]
        joint::completed(s, p, inp, contexts, mem, ns, after, ends, words);
    (ns, after, ends, words)
}

/// Recover an actual pre-service frontier, including the empty prefix.
pub proof fn lemma_before(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    init: ThreadState,
    schedule: Seq<int>,
    i: int,
)
    requires
        admissible(lines, contexts, init, schedule),
        0 <= i < schedule.len(),
    ensures
        admissible(lines, contexts, init, schedule.take(i)),
        eligible(run(lines, contexts, init, schedule.take(i)), schedule[i]),
    decreases schedule.len(),
{
    hide(run);
    if i < schedule.len() - 1 {
        lemma_before(lines, contexts, init, schedule.drop_last(), i);
        assert(schedule.drop_last().take(i) =~= schedule.take(i));
    } else {
        assert(schedule.take(i) =~= schedule.drop_last());
    }
}

/// Every eligible selection has a safe extension, not just some policy's
/// preferred warp. The previously observed states are not replaced.
pub proof fn lemma_extend(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    init: ThreadState,
    ns: Seq<nat>,
    ends: Seq<WarpState>,
    schedule: Seq<int>,
    g: int,
)
    requires
        joint::family(lines, contexts, init, ns, ends),
        admissible(lines, contexts, init, schedule),
        eligible(run(lines, contexts, init, schedule), g),
    ensures
        admissible(lines, contexts, init, schedule.push(g)),
        ({
            let before = run(lines, contexts, init, schedule);
            let after = run(lines, contexts, init, schedule.push(g));
            let c = members(contexts, g);
            &&& after == before.update(g, attempt(lines, c, before[g]))
            &&& aligned(lines, c, init, ns[g], ends[g], after[g])
            &&& if before[g].round < ns[g] {
                &&& after[g].round == before[g].round + 1
                &&& advances(lines, c, before[g], after[g].warp)
            } else {
                &&& terminal(lines, c, before[g].warp)
                &&& after[g].status is Retired
            }
        }),
{
    hide(attempt);
    hide(advances);
    hide(terminal);
    assert(schedule.push(g).drop_last() =~= schedule);
    lemma_services(lines, contexts, init, ns, ends, schedule);
    lemma_attempt(
        lines,
        members(contexts, g),
        init,
        ns[g],
        ends[g],
        run(lines, contexts, init, schedule)[g],
    );
}

/// From any finite prefix, even one which has omitted an entire warp, a
/// complete extension exists. This makes no eventual-service assumption.
pub proof fn lemma_continuation(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    init: ThreadState,
    ns: Seq<nat>,
    ends: Seq<WarpState>,
    schedule: Seq<int>,
) -> (done: Seq<int>)
    requires
        joint::family(lines, contexts, init, ns, ends),
        admissible(lines, contexts, init, schedule),
    ensures
        done.len() == spec_service_bound(ns),
        schedule.len() <= done.len(),
        done.take(schedule.len() as int) == schedule,
        admissible(lines, contexts, init, done),
        finished(run(lines, contexts, init, done)),
        snapshots(run(lines, contexts, init, done)) == ends,
    decreases spec_service_bound(ns) - schedule.len(),
{
    hide(run);
    hide(advances);
    hide(aligned);
    hide(spec_service_bound);
    lemma_services(lines, contexts, init, ns, ends, schedule);
    let groups = run(lines, contexts, init, schedule);
    if finished(groups) {
        assert(schedule.take(schedule.len() as int) =~= schedule);
        schedule
    } else {
        let g = choose|g: int| eligible(groups, g);
        lemma_extend(lines, contexts, init, ns, ends, schedule, g);
        let next = schedule.push(g);
        let done = lemma_continuation(lines, contexts, init, ns, ends, next);
        assert(done.take(schedule.len() as int) =~= schedule) by {
            assert forall|i: int| 0 <= i < schedule.len() implies done[i]
                == #[trigger] schedule[i] by {
                assert(done.take(next.len() as int)[i] == next[i]);
            }
        }
        done
    }
}

/// Observations extend one service log. There is no requirement to service
/// each warp fairly or even to take a step at the next observation. A fault
/// would not itself request more service; exclusion is proved independently.
pub open spec fn serviced(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    init: ThreadState,
    history: spec_fn(nat) -> Seq<int>,
) -> bool {
    &&& forall|i: nat| admissible(lines, contexts, init, #[trigger] history(i))
    &&& forall|i: nat, j: nat|
        i < j ==> {
            &&& (#[trigger] history(i)).len() <= (#[trigger] history(j)).len()
            &&& history(j).take(history(i).len() as int) == history(i)
        }
    &&& forall|i: nat, g: int| #[trigger]
        eligible(run(lines, contexts, init, history(i)), g) ==> exists|j: nat|
            j > i && (#[trigger] history(j)).len() > history(i).len()
}

proof fn lemma_full_history(history: spec_fn(nat) -> Seq<int>, bound: nat, now: nat) -> (k: nat)
    requires
        forall|i: nat| (#[trigger] history(i)).len() <= bound,
        forall|i: nat, j: nat|
            i < j ==> (#[trigger] history(i)).len() <= (#[trigger] history(j)).len(),
        forall|i: nat|
            (#[trigger] history(i)).len() < bound ==> exists|j: nat|
                j > i && (#[trigger] history(j)).len() > history(i).len(),
    ensures
        k >= now,
        forall|j: nat| j >= k ==> (#[trigger] history(j)).len() == bound,
    decreases bound - history(now).len(),
{
    if history(now).len() < bound {
        let later = choose|j: nat| j > now && (#[trigger] history(j)).len() > history(now).len();
        lemma_full_history(history, bound, later)
    } else {
        now
    }
}

pub proof fn lemma_eventual_return(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    init: ThreadState,
    ns: Seq<nat>,
    ends: Seq<WarpState>,
    history: spec_fn(nat) -> Seq<int>,
    now: nat,
) -> (k: nat)
    requires
        joint::family(lines, contexts, init, ns, ends),
        serviced(lines, contexts, init, history),
    ensures
        k >= now,
        forall|j: nat|
            j >= k ==> {
                let groups = run(lines, contexts, init, #[trigger] history(j));
                &&& finished(groups)
                &&& snapshots(groups) == ends
                &&& history(j).len() == spec_service_bound(ns)
            },
{
    hide(run);
    hide(admissible);
    hide(aligned);
    hide(eligible);
    hide(finished);
    hide(snapshots);
    hide(joint::family);
    hide(spec_service_bound);
    let bound = spec_service_bound(ns);
    assert forall|i: nat| (#[trigger] history(i)).len() <= bound by {
        lemma_services(lines, contexts, init, ns, ends, history(i));
    }
    assert forall|i: nat| (#[trigger] history(i)).len() < bound implies exists|j: nat|
        j > i && (#[trigger] history(j)).len() > history(i).len() by {
        lemma_services(lines, contexts, init, ns, ends, history(i));
        let groups = run(lines, contexts, init, history(i));
        let g = choose|g: int| eligible(groups, g);
        assert(eligible(groups, g));
    }
    let k = lemma_full_history(history, bound, now);
    assert forall|j: nat| j >= k implies {
        let groups = run(lines, contexts, init, #[trigger] history(j));
        &&& finished(groups)
        &&& snapshots(groups) == ends
        &&& history(j).len() == bound
    } by {
        lemma_services(lines, contexts, init, ns, ends, history(j));
    }
    k
}

/// Keep the original physical image, ideal words, lengths and observations.
/// At every prefix raw attempts are covered; for well-formed initial memory
/// the local load views satisfy the byte visibility contract as well.
pub proof fn lemma_completion(
    s: &OpSpec,
    p: &KernelProgram,
    inp: &InputState,
    contexts: Seq<ThreadContext>,
    mem: Map<int, int>,
    ns: Seq<nat>,
    after: Map<int, int>,
    ends: Seq<WarpState>,
    words: Map<int, Cut>,
    schedule: Seq<int>,
)
    requires
        joint::completed(s, p, inp, contexts, mem, ns, after, ends, words),
        admissible(kernel_lines(p), contexts, spec_initial_state_for_program(p, mem), schedule),
    ensures
        ({
            let lines = kernel_lines(p);
            let init = spec_initial_state_for_program(p, mem);
            let groups = run(lines, contexts, init, schedule);
            &&& schedule.len() <= spec_service_bound(ns)
            &&& conflict_free(joint::traces(snapshots(groups)))
            &&& forall|t: int|
                0 <= t < groups.len() * 32 && eligible(groups, t / 32)
                    ==> #[trigger] access::covered(lines, groups, ends, t)
            &&& spec_mem_well_formed(mem) ==> access::visible(lines, init, groups, ends)
            &&& finished(groups) ==> {
                &&& snapshots(groups) == ends
                &&& joint::completed(s, p, inp, contexts, mem, ns, after, snapshots(groups), words)
            }
        }),
{
    hide(run);
    hide(run_obligations);
    hide(cells::store_coverage);
    hide(cells::accesses_allowed);
    hide(ideal_image_matches);
    hide(grid_completion);
    hide(access::visible);
    hide(access::covered);
    let lines = kernel_lines(p);
    let init = spec_initial_state_for_program(p, mem);
    lemma_services(lines, contexts, init, ns, ends, schedule);
    access::lemma_prefix_conflict_free(lines, contexts, init, ns, ends, schedule);
    access::lemma_visibility(lines, contexts, init, ns, ends, schedule);
    if spec_mem_well_formed(mem) {
        lemma_initial_state_well_formed(p, mem);
    }
}

/// The service premise concerns only observations of this fixed launch.
/// It is not a new hypothesis of kernel satisfaction.
pub proof fn lemma_progress(
    s: &OpSpec,
    p: &KernelProgram,
    inp: &InputState,
    contexts: Seq<ThreadContext>,
    mem: Map<int, int>,
    ns: Seq<nat>,
    after: Map<int, int>,
    ends: Seq<WarpState>,
    words: Map<int, Cut>,
    history: spec_fn(nat) -> Seq<int>,
    now: nat,
) -> (k: nat)
    requires
        joint::completed(s, p, inp, contexts, mem, ns, after, ends, words),
        serviced(kernel_lines(p), contexts, spec_initial_state_for_program(p, mem), history),
    ensures
        k >= now,
        forall|j: nat|
            {
                let lines = kernel_lines(p);
                let init = spec_initial_state_for_program(p, mem);
                let groups = run(lines, contexts, init, #[trigger] history(j));
                &&& spec_mem_well_formed(mem) ==> access::visible(lines, init, groups, ends)
                &&& j >= k ==> {
                    &&& finished(groups)
                    &&& snapshots(groups) == ends
                    &&& joint::completed(
                        s,
                        p,
                        inp,
                        contexts,
                        mem,
                        ns,
                        after,
                        snapshots(groups),
                        words,
                    )
                }
            },
{
    hide(run);
    hide(admissible);
    hide(run_obligations);
    hide(cells::store_coverage);
    hide(cells::accesses_allowed);
    hide(ideal_image_matches);
    hide(grid_completion);
    hide(access::visible);
    hide(access::covered);
    let lines = kernel_lines(p);
    let init = spec_initial_state_for_program(p, mem);
    let k = lemma_eventual_return(lines, contexts, init, ns, ends, history, now);
    assert forall|j: nat| spec_mem_well_formed(mem) implies access::visible(
        lines,
        init,
        run(lines, contexts, init, #[trigger] history(j)),
        ends,
    ) by {
        lemma_completion(s, p, inp, contexts, mem, ns, after, ends, words, history(j));
    }
    k
}

} // verus!
