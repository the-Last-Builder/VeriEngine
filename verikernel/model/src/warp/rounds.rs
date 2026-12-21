//! Successful rounds of one full warp, not a scheduler. Scalar lanes can have different
//! PCs. A shuffle consumes a single reached snapshot, never independently chosen visits.
//! Launch geometry and the relationship between lane-local memory images are external.
use super::shuffle::*;
use super::*;
use crate::ideal::*;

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

} // verus!
/// Lane-local global memory along a single history, before any conflict check or merge.
pub mod memory {
    use super::*;
    use crate::effects::*;
    use crate::footprint::*;
    use crate::global_effects::*;
    use crate::ideal::views::*;
    use crate::interference::*;
    use verimath_model::analysis::Cut;

    verus! {

/// A frame for global memory only. It does not authorize the transition or
/// constrain the computation of registers, including their ideal values.
pub open spec fn transparent(pre: WarpState, post: WarpState) -> bool {
    &&& full(pre) && full(post)
    &&& post.traces == pre.traces
    &&& forall|l: int|
        0 <= l < 32 ==> {
            let t = #[trigger] post.threads[l];
            &&& spec_state_well_formed(t)
            &&& t.mem == pre.threads[l].mem
            &&& post.ideals[l].words == pre.ideals[l].words
        }
}

/// All transitions count toward the step index, even when no event is appended.
pub open spec fn history(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    init: ThreadState,
    states: Seq<WarpState>,
) -> bool {
    &&& states.len() > 0
    &&& states[0] == start(init)
    &&& forall|i: int|
        0 <= i && i + 1 < states.len() ==> {
            let pre = #[trigger] states[i];
            let post = states[i + 1];
            ordinary(lines, contexts, i as nat, pre, post) || transparent(pre, post)
        }
}

/// Event indices count accesses; step indices also count intervening rounds.
pub open spec fn lane_events(events: Seq<MemoryEvent>, n: nat) -> bool {
    forall|i: int|
        0 <= i < events.len() ==> {
            let e = #[trigger] events[i];
            &&& valid_event_data(e)
            &&& (e.width == 2 && e.addr % 2 == 0) || (e.width == 4 && e.addr % 4 == 0) || (e.width
                == 8 && e.addr % 8 == 0)
            &&& e.step_index < n
            &&& forall|j: int|
                i < j < events.len() ==> e.step_index < #[trigger] events[j].step_index
        }
}

/// The original lane supplies both the fetched instruction and its operand.
/// A plain F32 copy can clear the override; a narrowing store cannot.
pub open spec fn store_source_at(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    pre: WarpState,
    l: int,
    e: MemoryEvent,
    value: Option<Cut>,
) -> bool {
    &&& 0 <= l < 32
    &&& e.is_write
    &&& spec_step_mem_event(lines, contexts[l], pre.threads[l], e.step_index) == Some(e)
    &&& spec_mem_event_fields(lines, contexts[l], pre.threads[l], e.step_index, e)
    &&& spec_matches_attempt(lines, pre.threads[l], e.step_index, e)
    &&& match lines[pre.threads[l].pc as int] {
        FlatPtxLine::Inst { inst } => store_provenance(inst, pre.threads[l], pre.ideals[l]) == Some(
            value,
        ),
        _ => false,
    }
}

/// The event at local trace index `i` was appended by this exact transition.
pub open spec fn history_store_source(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    states: Seq<WarpState>,
    l: int,
    i: int,
    e: MemoryEvent,
    value: Option<Cut>,
) -> bool {
    let k = e.step_index as int;
    &&& k + 1 < states.len()
    &&& ordinary(lines, contexts, e.step_index, states[k], states[k + 1])
    &&& store_source_at(lines, contexts, states[k], l, e, value)
    &&& i == states[k].traces[l].len()
    &&& states[k + 1].traces[l] == states[k].traces[l].push(e)
    &&& states[k + 1].ideals[l].words.get(e.addr) == value
}

/// The source of the last store is read from the reached joint snapshot, not
/// a scalar replay.
pub open spec fn store_source(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    init: ThreadState,
    l: int,
    e: MemoryEvent,
    value: Option<Cut>,
) -> bool {
    exists|pre: WarpState| #[trigger]
        prefix(lines, contexts, init, e.step_index, pre) && store_source_at(
            lines,
            contexts,
            pre,
            l,
            e,
            value,
        )
}

} // verus!
}

/// Packed mathematical halves survive genuine word transport. A computed
/// integer or shared address defines a new, untyped word, even if its bits
/// happen to equal the old contents of the destination. All sources and
/// predicates are read from the old state, including in-place selection.
pub mod words {
    use super::*;
    use verimath_model::analysis::Cut;

    verus! {

pub type Packed = Map<(u32, int), Cut>;

pub open spec fn start() -> Seq<Packed> {
    Seq::new(32, |_: int| Map::empty())
}

/// Only an intact register copy transfers a packed value. Conversion and
/// matrix load have their own definitions and do not use this treatment.
pub open spec fn definition(inst: KernelInst, s: ThreadState) -> Option<(Reg32, Option<Reg32>)> {
    match inst {
        KernelInst::MovU32 { dst_r, src_u32 } => Some((dst_r, operand(src_u32))),
        KernelInst::SelpU32 { dst_r, a_u32, b_u32, pred } => Some(
            (
                dst_r,
                operand(
                    if spec_current_p(s, pred) == Ok(true) {
                        a_u32
                    } else {
                        b_u32
                    },
                ),
            ),
        ),
        KernelInst::LoadParamU32 { dst_r, .. }
        | KernelInst::ReadSpecial { dst_r, .. }
        | KernelInst::SmemBase { dst_r, .. }
        | KernelInst::AddU32 { dst_r, .. }
        | KernelInst::SubU32 { dst_r, .. }
        | KernelInst::MulLoU32 { dst_r, .. }
        | KernelInst::MadLoU32 { dst_r, .. }
        | KernelInst::MinU32 { dst_r, .. }
        | KernelInst::ShlB32 { dst_r, .. }
        | KernelInst::ShrU32 { dst_r, .. }
        | KernelInst::AndB32 { dst_r, .. }
        | KernelInst::XorB32 { dst_r, .. }
        | KernelInst::LdGlobalU32 { dst_r, .. }
        | KernelInst::LdAcquireSysGlobalU32 { dst_r, .. } => Some((dst_r, None)),
        _ => None,
    }
}

pub open spec fn operand(x: U32Operand) -> Option<Reg32> {
    match x {
        U32Operand::Reg { reg } => Some(reg),
        U32Operand::Imm { .. } => None,
    }
}

pub open spec fn origin(line: FlatPtxLine, s: ThreadState, id: u32) -> Option<u32> {
    if let FlatPtxLine::Inst { inst } = line {
        if let Some((d, src)) = definition(inst, s) {
            if d.id == id {
                match src {
                    Some(r) => Some(r.id),
                    None => None,
                }
            } else {
                Some(id)
            }
        } else {
            Some(id)
        }
    } else {
        Some(id)
    }
}

pub open spec fn replace(v: Packed, dst: u32, h: int, x: Option<Cut>) -> Packed {
    match x {
        Some(x) => v.insert((dst, h), x),
        None => v.remove((dst, h)),
    }
}

pub open spec fn transfer(line: FlatPtxLine, s: ThreadState, v: Packed) -> Packed {
    match line {
        FlatPtxLine::Inst { inst } => match definition(inst, s) {
            Some((d, Some(r))) => replace(
                replace(v, d.id, 0, v.get((r.id, 0))),
                d.id,
                1,
                v.get((r.id, 1)),
            ),
            Some((d, None)) => v.remove((d.id, 0)).remove((d.id, 1)),
            None => v,
        },
        _ => v,
    }
}

pub open spec fn advance(lines: Seq<FlatPtxLine>, pre: WarpState, views: Seq<Packed>) -> Seq<Packed>
    recommends
        full(pre),
        views.len() == 32,
        forall|l: int| 0 <= l < 32 ==> (#[trigger] pre.threads[l]).pc < lines.len(),
{
    Seq::new(32, |l: int| transfer(lines[pre.threads[l].pc as int], pre.threads[l], views[l]))
}

} // verus!
}
