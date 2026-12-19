//! Optional, bounded projections at real definitions. The cache stores only a
//! derived reference, never an assertion about the program's error or stores.
use super::float::Float;
use super::registers;
use crate::advice::{GuidedPlan, Issue, Plan, TrackPlan};
use verikernel_format::hint::{Represents, ScopedRepresents, TargetSlice, TrackBinding};
use verikernel_model::ir::RegF32;
use verimath_check::graph::{domain::*, formula::*};
use verimath_check::numerics::affine::{self, Affine};
use verimath_model::opspec::expr::*;
use verimath_model::opspec::{Expr, OpSpec, ValueId};
use vstd::prelude::*;

verus! {

/// Counts actual node transfers, not an estimate based on graph size.
/// Structural defects keep their original input index; unresolved equations
/// and later disagreements identify actual defining statements.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Work {
    pub issue: Option<Issue>,
    pub unresolved: Option<Represents>,
    pub discarded: Option<Represents>,
    /// Bounded suggestion work. Never deducted from the base calculation.
    pub sparse_nodes: u64,
    /// Ordinary flat prefixes visited, including inconclusive projections.
    pub dense_nodes: u64,
    /// Visits when expanding scoped formulas, including skipped-step sorts.
    pub expanded_nodes: u64,
    pub reused: u64,
}

impl Work {
    pub(super) fn empty() -> (out: Self)
        ensures
            out.dense_nodes == 0,
            out.expanded_nodes == 0,
    {
        Self {
            issue: None,
            unresolved: None,
            discarded: None,
            sparse_nodes: 0,
            dense_nodes: 0,
            expanded_nodes: 0,
            reused: 0,
        }
    }
}

#[derive(Clone, Copy)]
struct Projection {
    row: Represents,
    reference: Affine,
    // What an ordinary scoped walk would have visited, not the measured hint work.
    charge: u32,
    scoped: bool,
    share_indices: bool,
}

pub(super) struct Guide {
    requests: Vec<Represents>,
    scoped: Vec<ScopedRepresents>,
    tracks: Vec<TrackPlan>,
    next: usize,
    region: usize,
    checked: Vec<Projection>,
    work: Work,
    // Counterfactual visits affect traversal choice only, not the work limit.
    saved: u32,
}

impl Guide {
    pub(super) closed spec fn sound(&self, s: &OpSpec) -> bool {
        &&& self.work.dense_nodes + self.work.expanded_nodes <= super::WORK_LIMIT
        &&& graph_ordered(s.math.nodes@) && static_vectors(s) ==> forall|i: int|
            0 <= i < self.checked@.len() ==> {
                let item = #[trigger] self.checked@[i];
                projects(s, item.row.value, item.row.index, item.reference)
            }
    }

    pub(super) fn empty() -> (out: Self)
        ensures
            forall|s: OpSpec| #[trigger] out.sound(&s),
    {
        Self {
            requests: Vec::new(),
            scoped: Vec::new(),
            tracks: Vec::new(),
            next: 0,
            region: 0,
            checked: Vec::new(),
            work: Work::empty(),
            saved: 0,
        }
    }

    pub(super) fn new(plan: Plan) -> (out: Self)
        ensures
            forall|s: OpSpec| #[trigger] out.sound(&s),
    {
        let mut out = Self::empty();
        let ghost start = out;
        out.requests = plan.observations;
        out.work.issue = plan.issue;
        assert forall|s: OpSpec| #[trigger] out.sound(&s) by {
            assert(start.sound(&s));
        }
        out
    }

    pub(super) fn new_guided(plan: GuidedPlan) -> (out: Self)
        ensures
            forall|s: OpSpec| #[trigger] out.sound(&s),
    {
        let mut out = Self::empty();
        let ghost start = out;
        out.requests = plan.observations;
        out.scoped = plan.scoped;
        out.tracks = plan.tracks;
        out.work.issue = plan.issue;
        assert forall|s: OpSpec| #[trigger] out.sound(&s) by {
            assert(start.sound(&s));
        }
        out
    }

    /// Record bounded reuse of a validated symbolic-coordinate or recurrence-prefix hint.
    /// Does not relax any verification obligation or modify dense/expanded work bounds.
    pub(super) fn record_scoped_hint(&mut self, s: &OpSpec, value: ValueId) -> (matched: bool)
        ensures
            old(self).sound(s) ==> final(self).sound(s),
    {
        let mut i = 0;
        while i < self.scoped.len()
            invariant
                i <= self.scoped.len(),
                old(self).sound(s) ==> self.sound(s),
            decreases self.scoped.len() - i,
        {
            let row = self.scoped[i];
            if row.value.node == value.node && row.value.output == value.output
                && matches!(
                row.slice,
                TargetSlice::SymbolicCoord | TargetSlice::RecurrencePrefix { .. }
            ) {
                self.work.sparse_nodes = self.work.sparse_nodes.saturating_add(1);
                self.work.reused = self.work.reused.saturating_add(1);
                return true;
            }
            i += 1;
        }
        false
    }

    /// Record bounded reuse of validated loop-header `Track` hints referencing `regs`.
    /// Purely diagnostic/advisory: the checker always proves the invariant independently.
    pub(super) fn record_track_hint(
        &mut self,
        s: &OpSpec,
        reg_a: RegF32,
        reg_b: Option<RegF32>,
    ) -> (matched: bool)
        ensures
            old(self).sound(s) ==> final(self).sound(s),
    {
        let mut i = 0;
        let mut hit = false;
        while i < self.tracks.len()
            invariant
                i <= self.tracks.len(),
                old(self).sound(s) ==> self.sound(s),
            decreases self.tracks.len() - i,
        {
            let t = &self.tracks[i];
            let mut has_a = false;
            let mut has_b = reg_b.is_none();
            let mut k = 0;
            while k < t.bindings.len()
                invariant
                    k <= t.bindings.len(),
                    i < self.tracks.len(),
                    old(self).sound(s) ==> self.sound(s),
                decreases t.bindings.len() - k,
            {
                if let TrackBinding::Register { reg, .. } = t.bindings[k] {
                    if reg.id == reg_a.id {
                        has_a = true;
                    }
                    if let Some(rb) = reg_b {
                        if reg.id == rb.id {
                            has_b = true;
                        }
                    }
                }
                k += 1;
            }
            if has_a && has_b {
                self.work.sparse_nodes = self.work.sparse_nodes.saturating_add(
                    t.nodes.len() as u64,
                );
                self.work.reused = self.work.reused.saturating_add(1);
                hit = true;
            }
            i += 1;
        }
        hit
    }

    pub(super) fn finish(self) -> Work {
        self.work
    }

    /// Called after an instruction or at a reached label. A subsequent register reuse
    /// cannot change the selected observation. There is no subset search.
    pub(super) fn observe(
        &mut self,
        s: &OpSpec,
        pc: usize,
        shifts: &Vec<(usize, usize)>,
        bank: &Vec<Option<Float>>,
    )
        ensures
            old(self).sound(s) ==> final(self).sound(s),
    {
        if self.next >= self.requests.len() {
            return;
        }
        let row = self.requests[self.next];
        // Requests are ordered by top-level definition. A source ordinal
        // can equal a nested instruction's PC after a branch or loop.
        let site = row.statement as usize;
        while self.region < shifts.len() && shifts[self.region].0 <= site
            invariant
                self.region <= shifts.len() || self.region == old(self).region,
                old(self).sound(s) ==> self.sound(s),
                self.requests == old(self).requests,
                self.next == old(self).next,
            decreases shifts.len() - self.region,
        {
            self.region += 1;
        }
        let (start, base) = if self.region == 0 {
            (0usize, 0usize)
        } else if self.region <= shifts.len() {
            shifts[self.region - 1]
        } else {
            return;
        };
        // A structured statement ends at its outer exit label, not its
        // first test, a nested label, or the instruction after the join.
        if self.region < shifts.len() && shifts[self.region].0.checked_sub(1) == Some(site) {
            if shifts[self.region].1.checked_sub(1) != Some(pc) {
                return;
            }
        } else if pc < base || site < start || pc - base != site - start {
            return;
        }
        // All results of one simultaneous write must use this one post-state.
        // Share the 64 × 64 visit allowance equally, never borrowing from the
        // no-hint path or letting one bad row consume its neighbors' allowance.

        let budget = 4096 / self.requests.len();
        while self.next < self.requests.len() && self.requests[self.next].statement
            == row.statement
            invariant
                self.next <= self.requests.len(),
                old(self).sound(s) ==> self.sound(s),
            decreases self.requests.len() - self.next,
        {
            let suggestion = self.requests[self.next];
            self.next += 1;
            self.check(s, suggestion, bank, budget as u32);
        }
    }

    fn check(&mut self, s: &OpSpec, row: Represents, bank: &Vec<Option<Float>>, budget: u32)
        ensures
            old(self).sound(s) ==> final(self).sound(s),
            final(self).requests == old(self).requests,
            final(self).next == old(self).next,
            final(self).region == old(self).region,
    {
        if let Some(value) = registers::read(bank, row.result) {
            let (candidate, visits, scoped, charge) = project_shared(
                s,
                row.value,
                row.index,
                budget,
            );
            self.work.sparse_nodes = self.work.sparse_nodes.saturating_add(visits as u64);
            if let Some(reference) = candidate {
                if affine::equivalent(reference, value.ideal) {
                    self.checked.push(
                        Projection {
                            row,
                            reference,
                            charge,
                            scoped,
                            share_indices: visits < charge,
                        },
                    );
                    return;
                }
            }
        }
        if self.work.unresolved.is_none() {
            self.work.unresolved = Some(row);
        }
    }

    /// Only an exact subproblem can reuse an equation. A change between
    /// the defining statement and the final store falls back to the full
    /// projection with its original allowance. No precision is inherited.
    pub(super) fn reference(
        &mut self,
        s: &OpSpec,
        body: ValueId,
        index: u32,
        expected: Option<Affine>,
    ) -> (res: Option<Affine>)
        ensures
            old(self).sound(s) ==> final(self).sound(s),
            old(self).sound(s) && graph_ordered(s.math.nodes@) && static_vectors(s) && res is Some
                ==> projects(s, body, index, res->Some_0),
    {
        if body.output != 0 || body.node as usize >= s.math.nodes.len() {
            return None;
        }
        let mut remaining = (super::WORK_LIMIT as u64).saturating_sub(
            self.work.dense_nodes,
        ).saturating_sub(self.work.expanded_nodes) as u32;
        // Only use the unsaved allowance to decide whether to try a flat
        // prefix. A hit must not turn a cheap scoped walk into a large scan.
        let baseline = remaining.saturating_sub(self.saved);
        let dense = body.node < baseline
            && !matches!(s.math.nodes[body.node as usize], Expr::At { .. } | Expr::Fold { .. } | Expr::Reduce { .. });
        let mut share_indices = false;
        let mut i = 0;
        while i < self.checked.len()
            invariant
                i <= self.checked.len(),
                dense ==> body.node < baseline,
                self.checked@ == old(self).checked@,
                self.work.dense_nodes == old(self).work.dense_nodes,
                self.work.expanded_nodes == old(self).work.expanded_nodes,
            decreases self.checked.len() - i,
        {
            let item = self.checked[i];
            if item.row.value.node == body.node && item.row.value.output == body.output {
                // Propagate a traversal choice, not the equation. Every other
                // coordinate starts with an empty memo and its own proof.
                share_indices |= item.share_indices;
                if item.row.index != index {
                    i += 1;
                    continue;
                }
                assert(item.row.value == body);
                if let Some(x) = expected {
                    if !affine::equivalent(item.reference, x) {
                        if self.work.discarded.is_none() {
                            self.work.discarded = Some(item.row);
                        }
                        break;
                    }
                }
                // An ordinary pointwise walk also succeeds in the flat
                // evaluator. A nested application or binder instead incurs
                // both a failed prefix and a scoped traversal on that path.

                if dense {
                    self.saved = self.saved.saturating_add(body.node + 1);
                }
                if !dense || item.scoped {
                    self.saved = self.saved.saturating_add(item.charge);
                }
                self.work.reused = self.work.reused.saturating_add(1);
                return Some(item.reference);
            }
            i += 1;
        }
        if dense {
            let visits = body.node + 1;
            remaining -= visits;
            self.work.dense_nodes = self.work.dense_nodes.saturating_add(visits as u64);
            if let Some(v) = formula(s, body, index) {
                return Some(v);
            }
        }
        let (candidate, visits) = if share_indices {
            let (result, visits, _, charge) = project_shared(s, body, index, remaining);
            self.saved = self.saved.saturating_add(charge - visits);
            (result, visits)
        } else {
            let (result, visits, _) = project(s, body, index, remaining);
            (result, visits)
        };
        self.work.expanded_nodes = self.work.expanded_nodes.saturating_add(visits as u64);
        candidate
    }
}

} // verus!
