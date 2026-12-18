//! Optional, bounded projections at real definitions. The cache stores only a
//! derived reference, never an assertion about the program's error or stores.
use super::float::Float;
use super::registers;
use crate::advice::{Issue, Plan};
use verikernel_format::hint::Represents;
use verimath_check::graph::{domain::*, formula::*};
use verimath_check::numerics::affine::{self, Affine};
use verimath_model::opspec::expr::*;
use verimath_model::opspec::{OpSpec, ValueId};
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
    pub sparse_nodes: u64,
    pub dense_nodes: u64,
    pub reused: u64,
}

impl Work {
    pub(super) fn empty() -> Self {
        Self {
            issue: None,
            unresolved: None,
            discarded: None,
            sparse_nodes: 0,
            dense_nodes: 0,
            reused: 0,
        }
    }
}

#[derive(Clone, Copy)]
struct Projection {
    row: Represents,
    reference: Affine,
}

pub(super) struct Guide {
    requests: Vec<Represents>,
    next: usize,
    region: usize,
    checked: Vec<Projection>,
    work: Work,
}

impl Guide {
    pub(super) closed spec fn sound(&self, s: &OpSpec) -> bool {
        graph_ordered(s.math.nodes@) && static_f32(s) ==> forall|i: int|
            0 <= i < self.checked@.len() ==> {
                let item = #[trigger] self.checked@[i];
                projects(s, item.row.value, item.row.index, item.reference)
            }
    }

    pub(super) fn empty() -> (out: Self)
        ensures
            forall|s: OpSpec| #[trigger] out.sound(&s),
    {
        Self { requests: Vec::new(), next: 0, region: 0, checked: Vec::new(), work: Work::empty() }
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

    pub(super) fn finish(self) -> Work {
        self.work
    }

    /// Called only after the transfer at pc. A subsequent register reuse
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
        if pc < base || site < start || pc - base != site - start {
            return;
        }
        self.next += 1;
        if let Some(value) = registers::read(bank, row.result) {
            // At most 64 requests, with a separate allowance per request.
            let (candidate, cost) = project(s, row.value, row.index, 64);
            self.work.sparse_nodes = self.work.sparse_nodes.saturating_add(cost as u64);
            if let Some(reference) = candidate {
                if affine::equivalent(reference, value.ideal) {
                    self.checked.push(Projection { row, reference });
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
            old(self).sound(s) && graph_ordered(s.math.nodes@) && static_f32(s) && res is Some
                ==> projects(s, body, index, res->Some_0),
    {
        let mut i = 0;
        while i < self.checked.len()
            invariant
                i <= self.checked.len(),
                self.checked@ == old(self).checked@,
            decreases self.checked.len() - i,
        {
            let item = self.checked[i];
            if item.row.value.node == body.node && item.row.value.output == body.output
                && item.row.index == index {
                assert(item.row.value == body);
                if let Some(x) = expected {
                    if !affine::equivalent(item.reference, x) {
                        if self.work.discarded.is_none() {
                            self.work.discarded = Some(item.row);
                        }
                        break;
                    }
                }
                self.work.reused = self.work.reused.saturating_add(1);
                return Some(item.reference);
            }
            i += 1;
        }
        if body.output == 0 && (body.node as usize) < s.math.nodes.len() {
            self.work.dense_nodes = self.work.dense_nodes.saturating_add(body.node as u64 + 1);
        }
        formula(s, body, index)
    }
}

} // verus!
