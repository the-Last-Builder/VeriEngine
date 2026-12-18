//! Successful rounds of one full warp, not a scheduler. Scalar lanes can have different
//! PCs. A shuffle consumes a single reached snapshot, never independently chosen visits.
//! Launch geometry and the relationship between lane-local memory images are external.
use super::shuffle::*;
use super::*;
use crate::ideal::*;

pub mod memory;
pub mod words;

verus! {

pub ghost struct WarpState {
    pub threads: Seq<ThreadState>,
    pub ideals: Seq<IdealValues>,
    pub traces: Seq<Seq<MemoryEvent>>,
}

pub open spec fn full(s: WarpState) -> bool {
    s.threads.len() == 32 && s.ideals.len() == 32 && s.traces.len() == 32
}

/// Physical order within a single x warp. Numerical choices belong to each lane.
pub open spec fn participants(contexts: Seq<ThreadContext>) -> bool {
    &&& contexts.len() == 32
    &&& forall|l: int|
        0 <= l < 32 ==> {
            let c = #[trigger] contexts[l];
            let base = contexts[0];
            &&& c.target_arch == base.target_arch
            &&& c.params_u32 == base.params_u32 && c.params_u64 == base.params_u64
            &&& c.coords.lane_id == l && c.coords.tid_x % 32 == l
            &&& c.coords.tid_x / 32 == base.coords.tid_x / 32
            &&& c.coords.tid_y == 0 && c.coords.tid_z == 0
            &&& c.coords.cta_x == base.coords.cta_x && c.coords.cta_y == base.coords.cta_y
            &&& c.coords.cta_z == base.coords.cta_z
            &&& c.coords.ncta_x == base.coords.ncta_x && c.coords.ncta_y == base.coords.ncta_y
            &&& c.coords.ncta_z == base.coords.ncta_z
        }
}

pub open spec fn start(init: ThreadState) -> WarpState {
    WarpState {
        threads: Seq::new(32, |_: int| init),
        ideals: Seq::new(32, |_: int| empty_ideal()),
        traces: Seq::new(32, |_: int| Seq::empty()),
    }
}

pub open spec fn ordinary(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    n: nat,
    pre: WarpState,
    post: WarpState,
) -> bool {
    &&& participants(contexts) && full(pre) && full(post)
    &&& forall|l: int|
        0 <= l < 32 ==> {
            let s = #[trigger] pre.threads[l];
            &&& spec_step(lines, contexts[l], s) == StepOutcome::Next(post.threads[l])
            &&& ideal_step(lines, contexts[l], s, pre.ideals[l]) == Some(post.ideals[l])
            &&& post.traces[l] == match spec_step_mem_event(lines, contexts[l], s, n) {
                Some(e) => pre.traces[l].push(e),
                None => pre.traces[l],
            }
        }
}

pub open spec fn collective(lines: Seq<FlatPtxLine>, pre: WarpState, post: WarpState) -> bool {
    &&& full(pre) && full(post)
    &&& shuffle_step(lines, pre.threads) == Some(post.threads)
    &&& ideal_shuffle_step(lines, pre.threads, pre.ideals) == Some(post.ideals)
    &&& post.traces == pre.traces
}

/// One witness for the entire warp. Consecutive transitions share the same
/// concrete state, ideal values and event history at their common boundary.
pub open spec fn path(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    init: ThreadState,
    n: nat,
    states: Seq<WarpState>,
) -> bool {
    &&& states.len() == n + 1
    &&& states[0] == start(init)
    &&& forall|i: int|
        0 <= i < n ==> {
            let pre = #[trigger] states[i];
            let post = states[i + 1];
            ordinary(lines, contexts, i as nat, pre, post) || collective(lines, pre, post)
        }
}

/// The round number counts all committed steps, including control and shuffle steps.
pub open spec fn prefix(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    init: ThreadState,
    n: nat,
    end: WarpState,
) -> bool {
    &&& participants(contexts) && full(end)
    &&& exists|states: Seq<WarpState>| #[trigger]
        path(lines, contexts, init, n, states) && states[n as int] == end
}

pub open spec fn returned(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    init: ThreadState,
    n: nat,
    end: WarpState,
) -> bool {
    &&& prefix(lines, contexts, init, n, end)
    &&& forall|l: int|
        0 <= l < 32 ==> spec_step(lines, contexts[l], #[trigger] end.threads[l])
            == StepOutcome::Terminated(end.threads[l])
}

pub proof fn lemma_zero(lines: Seq<FlatPtxLine>, contexts: Seq<ThreadContext>, init: ThreadState)
    requires
        participants(contexts),
    ensures
        prefix(lines, contexts, init, 0, start(init)),
{
    assert(path(lines, contexts, init, 0, seq![start(init)]));
}

pub proof fn lemma_next(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    init: ThreadState,
    n: nat,
    pre: WarpState,
    post: WarpState,
)
    requires
        prefix(lines, contexts, init, n, pre),
        ordinary(lines, contexts, n, pre, post) || collective(lines, pre, post),
    ensures
        prefix(lines, contexts, init, n + 1, post),
{
    hide(spec_step);
    hide(ideal_step);
    hide(spec_step_mem_event);
    hide(shuffle_step);
    hide(ideal_shuffle_step);
    let states = choose|s: Seq<WarpState>| #[trigger]
        path(lines, contexts, init, n, s) && s[n as int] == pre;
    let extended = states.push(post);
    assert forall|i: int| 0 <= i < n + 1 implies {
        let a = #[trigger] extended[i];
        let b = extended[i + 1];
        ordinary(lines, contexts, i as nat, a, b) || collective(lines, a, b)
    } by {
        assert(extended[i] == states[i]);
        if i < n {
            assert(extended[i + 1] == states[i + 1]);
        }
    }
    assert(path(lines, contexts, init, n + 1, extended));
}

pub proof fn lemma_last(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    init: ThreadState,
    n: nat,
    post: WarpState,
) -> (pre: WarpState)
    requires
        prefix(lines, contexts, init, n + 1, post),
    ensures
        prefix(lines, contexts, init, n, pre),
        ordinary(lines, contexts, n, pre, post) || collective(lines, pre, post),
{
    hide(spec_step);
    hide(ideal_step);
    hide(spec_step_mem_event);
    hide(shuffle_step);
    hide(ideal_shuffle_step);
    let states = choose|s: Seq<WarpState>| #[trigger]
        path(lines, contexts, init, n + 1, s) && s[n as int + 1] == post;
    let shorter = states.take(n as int + 1);
    assert(path(lines, contexts, init, n, shorter));
    let pre = states[n as int];
    assert(ordinary(lines, contexts, n, pre, post) || collective(lines, pre, post));
    pre
}

// Unsupported by scalar execution is not by itself a warp fault: the whole
// warp can instead execute a shuffle. No lane of that shuffle can step alone.
proof fn shuffle_is_not_scalar(lines: Seq<FlatPtxLine>, ctx: ThreadContext, pre: WarpState, l: int)
    requires
        shuffle_step(lines, pre.threads) is Some,
        0 <= l < 32,
    ensures
        spec_step(lines, ctx, pre.threads[l]) is Faulted,
{
    let s = pre.threads[l];
    assert(s.pc == pre.threads[0].pc);
    lemma_unsupported_inst_faults(lines[s.pc as int]->Inst_inst, ctx, s);
}

pub proof fn lemma_prefix_unique(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    init: ThreadState,
    n: nat,
    a: WarpState,
    b: WarpState,
)
    requires
        prefix(lines, contexts, init, n, a),
        prefix(lines, contexts, init, n, b),
    ensures
        a == b,
    decreases n,
{
    hide(spec_step);
    hide(ideal_step);
    hide(spec_step_mem_event);
    hide(shuffle_step);
    hide(ideal_shuffle_step);
    if n > 0 {
        let k = (n - 1) as nat;
        let pre = lemma_last(lines, contexts, init, k, a);
        let other = lemma_last(lines, contexts, init, k, b);
        lemma_prefix_unique(lines, contexts, init, k, pre, other);
        if shuffle_step(lines, pre.threads) is Some {
            shuffle_is_not_scalar(lines, contexts[0], pre, 0);
        } else {
            assert forall|l: int|
                #![trigger a.threads[l]]
                #![trigger a.ideals[l]]
                #![trigger a.traces[l]]
                0 <= l < 32 implies {
                &&& a.threads[l] == b.threads[l]
                &&& a.ideals[l] == b.ideals[l]
                &&& a.traces[l] == b.traces[l]
            } by {
                assert(spec_step(lines, contexts[l], pre.threads[l]) is Next);
            }
            assert(a.threads =~= b.threads);
            assert(a.ideals =~= b.ideals);
            assert(a.traces =~= b.traces);
        }
    } else {
        let x = choose|s: Seq<WarpState>| #[trigger] path(lines, contexts, init, 0, s) && s[0] == a;
        let y = choose|s: Seq<WarpState>| #[trigger] path(lines, contexts, init, 0, s) && s[0] == b;
        assert(x[0] == y[0]);
    }
}

/// A single exit, scalar fault without a joint transition, or undefined ideal
/// transfer prevents *every* longer prefix, even if the other lanes are live.
pub proof fn lemma_blocked(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    init: ThreadState,
    n: nat,
    pre: WarpState,
    l: int,
    m: nat,
    end: WarpState,
)
    requires
        prefix(lines, contexts, init, n, pre),
        0 <= l < 32,
        ideal_step(lines, contexts[l], pre.threads[l], pre.ideals[l]) is None,
        shuffle_step(lines, pre.threads) is None,
        prefix(lines, contexts, init, m, end),
    ensures
        m <= n,
    decreases m,
{
    if m > n {
        let k = (m - 1) as nat;
        let prev = lemma_last(lines, contexts, init, k, end);
        if k == n {
            lemma_prefix_unique(lines, contexts, init, n, pre, prev);
        } else {
            lemma_blocked(lines, contexts, init, n, pre, l, k, prev);
        }
    }
}

pub proof fn lemma_exit(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    init: ThreadState,
    n: nat,
    pre: WarpState,
    l: int,
    m: nat,
    end: WarpState,
)
    requires
        prefix(lines, contexts, init, n, pre),
        0 <= l < 32,
        spec_step(lines, contexts[l], pre.threads[l]) is Terminated,
        prefix(lines, contexts, init, m, end),
    ensures
        m <= n,
{
    if shuffle_step(lines, pre.threads) is Some {
        shuffle_is_not_scalar(lines, contexts[l], pre, l);
    }
    lemma_blocked(lines, contexts, init, n, pre, l, m, end);
}

pub proof fn lemma_return_unique(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    init: ThreadState,
    n: nat,
    a: WarpState,
    m: nat,
    b: WarpState,
)
    requires
        returned(lines, contexts, init, n, a),
        returned(lines, contexts, init, m, b),
    ensures
        n == m,
        a == b,
{
    lemma_exit(lines, contexts, init, n, a, 0, m, b);
    lemma_exit(lines, contexts, init, m, b, 0, n, a);
    lemma_prefix_unique(lines, contexts, init, n, a, b);
}

// Controls use a nonzero warp index and distinct scalar choices.
spec fn contexts_example() -> Seq<ThreadContext> {
    Seq::new(
        32,
        |l: int|
            ThreadContext {
                target_arch: crate::launch::TargetArch::Sm90a,
                scalar_choices: |_: nat| l,
                coords: ThreadCoords {
                    tid_x: (32 + l) as u32,
                    tid_y: 0,
                    tid_z: 0,
                    lane_id: l as u32,
                    cta_x: 0,
                    cta_y: 0,
                    cta_z: 0,
                    ncta_x: 2,
                    ncta_y: 1,
                    ncta_z: 1,
                },
                params_u32: Map::empty(),
                params_u64: Map::empty(),
            },
    )
}

proof fn membership()
    ensures
        participants(contexts_example()),
{
    let c = contexts_example();
    assert(participants(c));
    let mixed = ThreadContext { coords: ThreadCoords { cta_x: 1, ..c[7].coords }, ..c[7] };
    let duplicate = ThreadContext { coords: ThreadCoords { lane_id: 6, ..c[7].coords }, ..c[7] };
    let swapped = c.update(7, c[6]).update(6, c[7]);
    assert(!participants(c.take(31)));
    assert(!participants(swapped)) by {
        assert(swapped[7] == c[6]);
    }
    assert(!participants(c.update(7, mixed))) by {
        assert(c.update(7, mixed)[7] == mixed);
    }
    assert(!participants(c.update(7, duplicate))) by {
        assert(c.update(7, duplicate)[7] == duplicate);
    }
}

proof fn scalar_return(init: ThreadState)
    requires
        init.pc == 0,
{
    membership();
    let c = contexts_example();
    let lines = seq![FlatPtxLine::Label { id: 0 }, FlatPtxLine::Ret];
    let pre = start(init);
    let post = start(spec_with_pc(init, 1));
    lemma_zero(lines, c, init);
    assert(!returned(lines, c, init, 0, pre)) by {
        assert(spec_step(lines, c[0], pre.threads[0]) is Next);
    }
    assert(ordinary(lines, c, 0, pre, post));
    lemma_next(lines, c, init, 0, pre, post);
    assert(returned(lines, c, init, 1, post));
}

proof fn repeated_pc() {
    membership();
    let c = contexts_example();
    let init = ThreadState {
        f: seq![Some(42int), None],
        ..spec_initial_state_for_counts(0, 0, 0, 0, 2, Map::empty())
    };
    let lines = seq![
        FlatPtxLine::Label { id: 0 },
        FlatPtxLine::Inst {
            inst: KernelInst::ShflSyncBflyF32 {
                src_f: RegF32 { id: 0 },
                dst_f: RegF32 { id: 1 },
                offset: 1,
                clamp: 31,
                membermask: u32::MAX,
            },
        },
        FlatPtxLine::Branch { target_label: 0 },
    ];
    let a = start(init);
    let b = start(spec_with_pc(init, 1));
    lemma_zero(lines, c, init);
    assert(ordinary(lines, c, 0, a, b));
    lemma_next(lines, c, init, 0, a, b);
    assert(shuffle_ready(lines, b.threads));
    let d = WarpState {
        threads: shuffle_step(lines, b.threads)->Some_0,
        ideals: ideal_shuffle_step(lines, b.threads, b.ideals)->Some_0,
        traces: b.traces,
    };
    assert(collective(lines, b, d));
    lemma_next(lines, c, init, 1, b, d);
    let e = WarpState { threads: Seq::new(32, |l: int| spec_with_pc(d.threads[l], 0)), ..d };
    assert(spec_find_label(lines, 0) == Some(0));
    assert(ordinary(lines, c, 2, d, e));
    lemma_next(lines, c, init, 2, d, e);
    assert(e.threads[0].pc == a.threads[0].pc);
    assert(e.threads[0].f[1] is Some);
    assert(!prefix(lines, c, init, 3, a)) by {
        if prefix(lines, c, init, 3, a) {
            lemma_prefix_unique(lines, c, init, 3, a, e);
        }
    }
}

} // verus!
