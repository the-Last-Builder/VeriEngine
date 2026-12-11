//! Unified multi-lane happens-before dependency analysis (`ScheduleAnalysis`) shared across
//! static verification, workspace lifetime packing, and graph optimization passes.

use std::collections::BTreeMap;

use crate::ir::{CallDecl, CallId, Diagnostic};

/// Per-call happens-before vector clock mapping `lane_id -> 1-based latest call index`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct VectorClock(BTreeMap<u32, usize>);

impl VectorClock {
    /// Creates an empty vector clock.
    #[must_use]
    pub fn new() -> Self {
        Self(BTreeMap::new())
    }

    /// Pointwise-max merges `other` into `self`.
    pub fn merge(&mut self, other: &Self) {
        for (&lane, &ts) in &other.0 {
            self.0
                .entry(lane)
                .and_modify(|cur| {
                    if ts > *cur {
                        *cur = ts;
                    }
                })
                .or_insert(ts);
        }
    }

    /// Advances `lane` to record 0-based call index `call_idx`.
    pub fn record_call(&mut self, lane: u32, call_idx: usize) {
        self.0.insert(lane, call_idx + 1);
    }

    /// Returns `true` when `(earlier_idx, earlier_lane)` transitively happens-before this clock.
    #[must_use]
    pub fn happens_after(&self, earlier_idx: usize, earlier_lane: u32) -> bool {
        self.0.get(&earlier_lane).copied().unwrap_or(0) > earlier_idx
    }
}

/// Complete happens-before analysis for a single [`crate::ir::ProgramDecl`]'s call list.
#[derive(Clone, Debug)]
pub struct ScheduleAnalysis {
    /// Maps stable [`CallId`] to its 0-based position in `calls`.
    id_to_index: BTreeMap<CallId, usize>,
    /// Lane assigned to each call (indexed by position `0..calls.len()`).
    lanes: Vec<u32>,
    /// Vector clock after executing each call (indexed by position `0..calls.len()`).
    clocks: Vec<VectorClock>,
}

impl ScheduleAnalysis {
    /// Builds a [`ScheduleAnalysis`] for `calls`, collecting any duplicate `CallId` or invalid /
    /// non-topological `after` edge diagnostics into `errors`.
    pub fn build(prog_subject: &str, calls: &[CallDecl], errors: &mut Vec<Diagnostic>) -> Self {
        let mut id_to_index: BTreeMap<CallId, usize> = BTreeMap::new();
        let mut lanes = Vec::with_capacity(calls.len());
        let mut clocks: Vec<VectorClock> = Vec::with_capacity(calls.len());
        let mut last_on_lane: BTreeMap<u32, usize> = BTreeMap::new();

        for (idx, call) in calls.iter().enumerate() {
            if let Some(&prev) = id_to_index.get(&call.id) {
                errors.push(Diagnostic::verify(
                    format!("{prog_subject}.calls[{idx}].id"),
                    "unique CallId within program",
                    format!("duplicate {} (first seen at index {prev})", call.id),
                    "program contains duplicate CallId",
                ));
            } else {
                id_to_index.insert(call.id, idx);
            }

            let mut vc = VectorClock::new();
            if let Some(&prev_lane_idx) = last_on_lane.get(&call.lane) {
                vc.merge(&clocks[prev_lane_idx]);
            }

            for &dep_id in &call.after {
                match id_to_index.get(&dep_id).copied() {
                    Some(dep_idx) if dep_idx < idx => {
                        vc.merge(&clocks[dep_idx]);
                    }
                    Some(dep_idx) => {
                        errors.push(Diagnostic::verify(
                            format!("{prog_subject}.calls[{idx}].after"),
                            format!("CallId appearing strictly before index {idx}"),
                            format!("{dep_id} (at index {dep_idx})"),
                            "call `after` edge must reference a strictly earlier call",
                        ));
                    }
                    None => {
                        errors.push(Diagnostic::verify(
                            format!("{prog_subject}.calls[{idx}].after"),
                            "earlier declared CallId in this program",
                            dep_id.to_string(),
                            "call `after` edge references unknown or forward CallId",
                        ));
                    }
                }
            }

            vc.record_call(call.lane, idx);
            lanes.push(call.lane);
            clocks.push(vc);
            last_on_lane.insert(call.lane, idx);
        }

        Self {
            id_to_index,
            lanes,
            clocks,
        }
    }

    /// Builds a [`ScheduleAnalysis`] for an already-verified call slice (ignoring diagnostics).
    #[must_use]
    pub fn from_verified(calls: &[CallDecl]) -> Self {
        let mut ignored = Vec::new();
        Self::build("verified", calls, &mut ignored)
    }

    /// Resolves a [`CallId`] to its 0-based position in the program.
    #[must_use]
    pub fn index_of(&self, id: CallId) -> Option<usize> {
        self.id_to_index.get(&id).copied()
    }

    /// Returns `true` when call at `earlier_idx` transitively happens-before call at `later_idx`.
    #[must_use]
    pub fn happens_before(&self, earlier_idx: usize, later_idx: usize) -> bool {
        if earlier_idx >= later_idx || later_idx >= self.clocks.len() {
            return false;
        }
        self.clocks[later_idx].happens_after(earlier_idx, self.lanes[earlier_idx])
    }

    /// Returns `true` when every index in `earlier` strictly happens-before every index in `later`.
    #[must_use]
    pub fn all_happens_before(&self, earlier: &[usize], later: &[usize]) -> bool {
        earlier
            .iter()
            .all(|&a| later.iter().all(|&b| self.happens_before(a, b)))
    }
}

/// Computes minimal transitive-reduced cross-lane `after` dependency edges (`Vec<CallId>` per call)
/// given each call's `(CallId, lane)` and required hazard predecessors (`hazard_preds[i]` contains
/// indices `j < i` that must finish before call `i`).
#[must_use]
pub fn derive_minimal_after(
    call_ids: &[CallId],
    lanes: &[u32],
    hazard_preds: &[Vec<usize>],
) -> Vec<Vec<CallId>> {
    let n = call_ids.len();
    let mut clocks: Vec<VectorClock> = Vec::with_capacity(n);
    let mut last_on_lane: BTreeMap<u32, usize> = BTreeMap::new();
    let mut result: Vec<Vec<CallId>> = Vec::with_capacity(n);

    for i in 0..n {
        let mut vc = VectorClock::new();
        if let Some(&prev) = last_on_lane.get(&lanes[i]) {
            vc.merge(&clocks[prev]);
        }

        // Process hazard predecessors from latest to earliest so transitive merges eliminate
        // redundant older edges automatically.
        let mut preds = hazard_preds[i].clone();
        preds.sort_unstable();
        preds.dedup();
        let mut after = Vec::new();
        for &dep in preds.iter().rev() {
            if dep < i && !vc.happens_after(dep, lanes[dep]) {
                vc.merge(&clocks[dep]);
                after.push(call_ids[dep]);
            }
        }
        after.reverse();

        vc.record_call(lanes[i], i);
        clocks.push(vc);
        last_on_lane.insert(lanes[i], i);
        result.push(after);
    }

    result
}
