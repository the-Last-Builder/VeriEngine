//! System-scope coherence for peer devices in one virtual address space.
//! A caller supplies committed thread traces and the steps of completed CTA
//! barriers. Only barriers and matching releases and acquires join threads.
use crate::ir::{FlatPtxLine, KernelInst, KernelProgram};
use crate::operational::*;
use vstd::prelude::*;

verus! {

/// A stamp identifies a write in its cell's coherence order. A load uses
/// the stamp of its source, with zero reserved for the initial image.
pub ghost struct SysAccess {
    pub event: MemoryEvent,
    pub order: Option<bool>,
    pub stamp: nat,
}

pub ghost struct SysLoc {
    pub rank: int,
    pub thread: int,
    pub idx: int,
}

pub type SysHistory = Seq<Seq<Seq<SysAccess>>>;

/// Step of the given rank and thread's arrival at a completed BarSync epoch.
pub type CtaBarStep = spec_fn(int, int, nat) -> Option<nat>;

/// A common history, executed program traces, initial image, CTA size and
/// barrier steps for peer proofs.
pub ghost struct SysExecution {
    pub h: SysHistory,
    pub programs: Seq<KernelProgram>,
    pub lines: Seq<Seq<FlatPtxLine>>,
    pub contexts: Seq<Seq<ThreadContext>>,
    pub states: Seq<Seq<Seq<ThreadState>>>,
    pub traces: Seq<Seq<Seq<MemoryEvent>>>,
    pub init: Map<int, int>,
    pub threads: nat,
    pub barriers: CtaBarStep,
}

pub open spec fn present(h: SysHistory, loc: SysLoc) -> bool {
    &&& 0 <= loc.rank < h.len()
    &&& 0 <= loc.thread < h[loc.rank].len()
    &&& 0 <= loc.idx < h[loc.rank][loc.thread].len()
}

pub open spec fn access(h: SysHistory, loc: SysLoc) -> SysAccess
    recommends
        present(h, loc),
{
    h[loc.rank][loc.thread][loc.idx]
}

/// Stamps are the only choices left to the history. Even a repeated PC
/// must carry the order of the actual instruction at that site.
#[verifier::opaque]
pub open spec fn trace_faithful(
    h: SysHistory,
    lines_per_rank: Seq<Seq<FlatPtxLine>>,
    traces: Seq<Seq<Seq<MemoryEvent>>>,
) -> bool {
    &&& h.len() == traces.len() && h.len() == lines_per_rank.len()
    &&& forall|r: int| 0 <= r < h.len() ==> #[trigger] h[r].len() == traces[r].len()
    &&& forall|r: int, t: int|
        0 <= r < h.len() && 0 <= t < h[r].len() ==> {
            let events = #[trigger] h[r][t];
            &&& events.len() == traces[r][t].len()
            &&& forall|i: int|
                0 <= i < events.len() ==> {
                    let x = #[trigger] events[i];
                    let pc = x.event.pc as int;
                    &&& x.event == traces[r][t][i]
                    &&& pc < lines_per_rank[r].len()
                    &&& lines_per_rank[r][pc] matches FlatPtxLine::Inst { inst } && x.order
                        == crate::operational::word::spec_sys_order(inst)
                    &&& forall|j: int|
                        i < j < events.len() ==> x.event.step_index < (
                        #[trigger] events[j]).event.step_index
                }
        }
}

pub open spec fn is_bar_sync_at(lines: Seq<FlatPtxLine>, s: ThreadState) -> bool {
    s.pc < lines.len() && lines[s.pc as int] == (FlatPtxLine::Inst { inst: KernelInst::BarSync })
}

#[verifier::opaque]
pub open spec fn sys_step_valid(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    pre: ThreadState,
    post: ThreadState,
) -> bool {
    &&& spec_mem_well_formed(pre.mem)
    &&& if is_bar_sync_at(lines, pre) {
        crate::footprint::spec_same_private(post, ThreadState { pc: pre.pc + 1, ..pre })
    } else {
        spec_is_next(lines, ctx, pre) && crate::footprint::spec_same_private(
            post,
            spec_next_state(lines, ctx, pre),
        )
    }
}

#[verifier::opaque]
pub open spec fn sys_step_event(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    pre: ThreadState,
    k: nat,
) -> Option<MemoryEvent> {
    if is_bar_sync_at(lines, pre) {
        None
    } else {
        spec_step_mem_event(lines, ctx, pre, k)
    }
}

#[verifier::opaque]
pub open spec fn bar_sync_count_before(
    lines: Seq<FlatPtxLine>,
    states: Seq<ThreadState>,
    k: nat,
) -> nat
    recommends
        k <= states.len(),
    decreases k,
{
    if k == 0 {
        0
    } else {
        let p = (k - 1) as nat;
        bar_sync_count_before(lines, states, p) + if is_bar_sync_at(lines, states[p as int]) {
            1nat
        } else {
            0nat
        }
    }
}

/// Authentic operational transitions, non-faulting endpoints, and exact memory event traces.
#[verifier::opaque]
pub open spec fn states_faithful(run: SysExecution) -> bool {
    &&& spec_mem_well_formed(run.init)
    &&& run.programs.len() == run.lines.len() && run.contexts.len() == run.lines.len()
    &&& run.states.len() == run.lines.len() && run.traces.len() == run.lines.len()
    &&& forall|r: int|
        0 <= r < run.lines.len() ==> {
            &&& (#[trigger] run.lines[r]) == crate::machine::spec_lower_body(
                run.programs[r].body@,
                1,
            ) + seq![FlatPtxLine::Ret]
            &&& run.contexts[r].len() == run.states[r].len()
            &&& run.states[r].len() == run.traces[r].len()
        }
    &&& forall|r: int, t: int|
        0 <= r < run.lines.len() && 0 <= t < run.states[r].len() ==> {
            let ln = run.lines[r];
            let ctx = run.contexts[r][t];
            let st = #[trigger] run.states[r][t];
            let tr = run.traces[r][t];
            &&& st.len() > 0
            &&& crate::footprint::spec_same_private(
                st[0],
                spec_initial_state_for_program(&run.programs[r], run.init),
            )
            &&& forall|k: nat|
                k + 1 < st.len() ==> #[trigger] sys_step_valid(
                    ln,
                    ctx,
                    st[k as int],
                    st[(k + 1) as int],
                )
            &&& spec_mem_well_formed(st.last().mem)
            &&& (is_bar_sync_at(ln, st.last()) || !(spec_step(ln, ctx, st.last()) is Faulted))
            &&& forall|i: int|
                0 <= i < tr.len() ==> {
                    let e = #[trigger] tr[i];
                    e.step_index + 1 < st.len() && sys_step_event(
                        ln,
                        ctx,
                        st[e.step_index as int],
                        e.step_index,
                    ) == Some(e)
                }
            &&& forall|k: nat|
                k + 1 < st.len() && (#[trigger] sys_step_event(ln, ctx, st[k as int], k)) is Some
                    ==> exists|i: int| 0 <= i < tr.len() && (#[trigger] tr[i]).step_index == k
        }
}

/// Exact bijection between completed `BarSync` steps and unanimous same-PC CTA epochs.
#[verifier::opaque]
pub open spec fn barriers_faithful(
    lines_per_rank: Seq<Seq<FlatPtxLine>>,
    states_per_rank: Seq<Seq<Seq<ThreadState>>>,
    cta_threads: nat,
    cta_bar_step: CtaBarStep,
) -> bool {
    &&& states_per_rank.len() == lines_per_rank.len() && cta_threads > 0
    &&& forall|r: int|
        0 <= r < lines_per_rank.len() ==> (#[trigger] states_per_rank[r]).len() > 0
            && states_per_rank[r].len() % cta_threads == 0
    &&& forall|r: int, t: int, k: nat|
        0 <= r < lines_per_rank.len() && 0 <= t < states_per_rank[r].len() && k + 1
            < states_per_rank[r][t].len() && is_bar_sync_at(
            lines_per_rank[r],
            #[trigger] states_per_rank[r][t][k as int],
        ) ==> cta_bar_step(r, t, bar_sync_count_before(lines_per_rank[r], states_per_rank[r][t], k))
            == Some(k)
    &&& forall|r: int, t: int, ep: nat|
        0 <= r < lines_per_rank.len() && 0 <= t < states_per_rank[r].len() && (
        #[trigger] cta_bar_step(r, t, ep)) is Some ==> {
            let step = cta_bar_step(r, t, ep)->Some_0;
            let n_threads = states_per_rank[r].len();
            &&& step + 1 < states_per_rank[r][t].len()
            &&& is_bar_sync_at(lines_per_rank[r], states_per_rank[r][t][step as int])
            &&& bar_sync_count_before(lines_per_rank[r], states_per_rank[r][t], step) == ep
            &&& forall|u: int|
                0 <= u < n_threads && u / (cta_threads as int) == t / (cta_threads as int) ==> (
                #[trigger] cta_bar_step(r, u, ep)) is Some && states_per_rank[r][u][cta_bar_step(
                    r,
                    u,
                    ep,
                )->Some_0 as int].pc == states_per_rank[r][t][step as int].pc
        }
}

pub open spec fn byte_overlaps(a: MemoryEvent, b: MemoryEvent) -> bool {
    a.addr < b.addr + b.width && b.addr < a.addr + a.width
}

pub open spec fn same_cell(a: MemoryEvent, b: MemoryEvent) -> bool {
    a.addr == b.addr && a.width == b.width
}

pub open spec fn synchronizes(h: SysHistory, a: SysLoc, b: SysLoc) -> bool {
    let x = access(h, a);
    let y = access(h, b);
    &&& present(h, a) && present(h, b) && !(a.rank == b.rank && a.thread == b.thread)
    &&& x.order == Some(true) && x.event.is_write
    &&& y.order == Some(false) && !y.event.is_write
    &&& same_cell(x.event, y.event) && x.stamp == y.stamp
}

pub open spec fn direct_edge(
    h: SysHistory,
    cta_threads: nat,
    cta_bar_step: CtaBarStep,
    a: SysLoc,
    b: SysLoc,
) -> bool {
    ||| a.rank == b.rank && a.thread == b.thread && a.idx < b.idx
    ||| {
        &&& cta_threads > 0 && a.rank == b.rank
        &&& a.thread / (cta_threads as int) == b.thread / (cta_threads as int)
        &&& exists|ep: nat| #[trigger]
            cta_bar_step(a.rank, a.thread, ep) matches Some(sa) && cta_bar_step(
                b.rank,
                b.thread,
                ep,
            ) matches Some(sb) && access(h, a).event.step_index < sa && sb < access(
                h,
                b,
            ).event.step_index
    }
    ||| synchronizes(h, a, b)
}

pub open spec fn valid_hb_path(
    h: SysHistory,
    cta_threads: nat,
    cta_bar_step: CtaBarStep,
    path: Seq<SysLoc>,
) -> bool {
    &&& path.len() >= 2
    &&& forall|m: int|
        0 <= m < path.len() ==> {
            &&& present(h, #[trigger] path[m])
            &&& m + 1 < path.len() ==> direct_edge(
                h,
                cta_threads,
                cta_bar_step,
                path[m],
                path[m + 1],
            )
        }
}

/// Strict transitive closure, including relays through any number of peers.
pub open spec fn hb(
    h: SysHistory,
    cta_threads: nat,
    cta_bar_step: CtaBarStep,
    a: SysLoc,
    b: SysLoc,
) -> bool {
    exists|path: Seq<SysLoc>| #[trigger]
        valid_hb_path(h, cta_threads, cta_bar_step, path) && path[0] == a && path[path.len() - 1]
            == b
}

pub open spec fn cells_aligned(h: SysHistory) -> bool {
    forall|a: SysLoc, b: SysLoc|
        #![trigger access(h, a), access(h, b)]
        present(h, a) && present(h, b) && byte_overlaps(access(h, a).event, access(h, b).event)
            ==> same_cell(access(h, a).event, access(h, b).event)
}

pub open spec fn write_source(h: SysHistory, r: SysLoc, w: SysLoc) -> bool {
    let x = access(h, r);
    let y = access(h, w);
    &&& present(h, r) && present(h, w) && !x.event.is_write && y.event.is_write
    &&& x.stamp == y.stamp && same_cell(x.event, y.event) && x.event.bytes == y.event.bytes
}

pub open spec fn reads_from(h: SysHistory, init: Map<int, int>) -> bool {
    &&& forall|a: SysLoc, b: SysLoc|
        #![trigger access(h, a), access(h, b)]
        present(h, a) && present(h, b) && a != b && access(h, a).event.is_write && access(
            h,
            b,
        ).event.is_write && same_cell(access(h, a).event, access(h, b).event) ==> access(h, a).stamp
            != access(h, b).stamp
    &&& forall|a: SysLoc|
        present(h, a) ==> {
            let x = #[trigger] access(h, a);
            if x.event.is_write {
                x.stamp > 0
            } else if x.stamp == 0 {
                x.event.bytes == spec_access_bytes(init, x.event.addr, x.event.width)
            } else {
                exists|w: SysLoc| #[trigger] write_source(h, a, w)
            }
        }
}

pub open spec fn causal_acyclic(h: SysHistory, cta_threads: nat, cta_bar_step: CtaBarStep) -> bool {
    forall|a: SysLoc|
        #![trigger hb(h, cta_threads, cta_bar_step, a, a)]
        present(h, a) ==> !hb(h, cta_threads, cta_bar_step, a, a)
}

/// A causally later write advances the cell. A later read may see the same
/// write, including when a chain of synchronizations carries its visibility.
pub open spec fn hb_coherent(h: SysHistory, cta_threads: nat, cta_bar_step: CtaBarStep) -> bool {
    forall|a: SysLoc, b: SysLoc| #[trigger]
        hb(h, cta_threads, cta_bar_step, a, b) && same_cell(access(h, a).event, access(h, b).event)
            ==> {
            &&& access(h, b).event.is_write ==> access(h, a).stamp < access(h, b).stamp
            &&& !access(h, b).event.is_write ==> access(h, a).stamp <= access(h, b).stamp
        }
}

pub open spec fn race_free(h: SysHistory, cta_threads: nat, cta_bar_step: CtaBarStep) -> bool {
    forall|a: SysLoc, b: SysLoc|
        #![trigger access(h, a), access(h, b)]
        present(h, a) && present(h, b) && a != b && byte_overlaps(
            access(h, a).event,
            access(h, b).event,
        ) && (access(h, a).event.is_write || access(h, b).event.is_write) ==> {
            ||| hb(h, cta_threads, cta_bar_step, a, b)
            ||| hb(h, cta_threads, cta_bar_step, b, a)
            ||| same_cell(access(h, a).event, access(h, b).event) && access(h, a).order is Some
                && access(h, b).order is Some
        }
}

pub open spec fn sys_consistent(
    h: SysHistory,
    init: Map<int, int>,
    cta_threads: nat,
    cta_bar_step: CtaBarStep,
) -> bool {
    &&& cells_aligned(h)
    &&& reads_from(h, init)
    // A load cannot read from its causal future.
    &&& forall|r: SysLoc, w: SysLoc| #[trigger]
        write_source(h, r, w) ==> !hb(h, cta_threads, cta_bar_step, r, w)
    &&& causal_acyclic(h, cta_threads, cta_bar_step)
    &&& hb_coherent(h, cta_threads, cta_bar_step)
    &&& race_free(h, cta_threads, cta_bar_step)
}

/// Complete system-scope execution consistency: authentic instruction orderings,
/// executed `BarSync` witnesses, causal acyclicity, coherence and race freedom.
pub open spec fn execution_consistent(run: SysExecution) -> bool {
    &&& trace_faithful(run.h, run.lines, run.traces)
    &&& states_faithful(run)
    &&& barriers_faithful(run.lines, run.states, run.threads, run.barriers)
    &&& sys_consistent(run.h, run.init, run.threads, run.barriers)
}

} // verus!
