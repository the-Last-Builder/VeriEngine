//! Exact slot roles and call interfaces for a two-way page split.
pub use super::domain::*;
pub use super::layout::*;
use super::{materialized, reference};
pub use crate::tiled::tail_gemm::grid::*;
use verimath_check::verigraph::check_graph_well_formed;
pub use verimath_model::graph::*;

verus! {

pub ghost struct Chain {
    pub r: OpSpec,
    pub g: GraphSpec,
}

pub open spec fn slot_ok(s: SlotDecl, i: int) -> bool {
    if i < 5 {
        &&& s.kind == (SlotKind::ExternalIn { ref_buf: i as u32 })
        &&& s.dtype == Stage::Reference.dtype(i)
    } else {
        &&& s.kind == (if i == 5 {
            SlotKind::ExternalOut { ref_buf: 5 }
        } else {
            SlotKind::Intermediate
        })
        &&& s.shape@ == (if i == 5 {
            Layout::Query
        } else if i == 6 {
            Layout::Partial
        } else {
            Layout::Stats
        }).axes()
    }
}

pub open spec fn mapping(b: CallBinding, first: bool) -> bool {
    &&& b.dims@ == seq![0u32] && b.scalars@ == seq![0u32]
    &&& b.buffers@ == if first {
        seq![0u32, 1, 2, 3, 4, 6, 7, 8]
    } else {
        seq![6u32, 7, 8, 5]
    }
}

impl Chain {
    pub open spec fn first(self) -> OpSpec {
        self.g.calls@[0].spec
    }

    pub open spec fn second(self) -> OpSpec {
        self.g.calls@[1].spec
    }

    pub open spec fn wired(self) -> bool {
        let g = self.g;
        &&& graph_well_formed(&self.r, &g)
        &&& g.calls@.len() == 2 && g.slots@.len() == 9
        &&& mapping(g.calls@[0].binding, true) && mapping(g.calls@[1].binding, false)
        &&& forall|i: int| 0 <= i < 9 ==> slot_ok(#[trigger] g.slots@[i], i)
        &&& spec_valid(&self.r) && reference::reference(&self.r, Stage::Reference)
        &&& spec_valid(&self.first()) && reference::reference(&self.first(), Stage::Parts)
        &&& spec_valid(&self.second()) && materialized::contract(&self.second())
    }
}

fn check_slot(s: &SlotDecl, i: usize) -> (ok: bool)
    requires
        i < 9,
    ensures
        ok ==> slot_ok(*s, i as int),
{
    if i < 5 {
        matches!(s.kind,SlotKind::ExternalIn{ref_buf} if ref_buf as usize == i) && if i < 3 {
            matches!(s.dtype,Storage::Bf16)
        } else {
            matches!(s.dtype,Storage::U32)
        }
    } else if i == 5 {
        matches!(s.kind,SlotKind::ExternalOut{ref_buf:5}) && Layout::Query.check(&s.shape)
    } else {
        matches!(s.kind,SlotKind::Intermediate) && (if i == 6 {
            Layout::Partial
        } else {
            Layout::Stats
        }).check(&s.shape)
    }
}

fn check_map(b: &CallBinding, first: bool) -> (ok: bool)
    ensures
        ok ==> mapping(*b, first),
{
    let v = &b.buffers;
    let ok = b.dims.len() == 1 && b.scalars.len() == 1 && b.dims[0] == 0 && b.scalars[0] == 0
        && if first {
        v.len() == 8 && v[0] == 0 && v[1] == 1 && v[2] == 2 && v[3] == 3 && v[4] == 4 && v[5] == 6
            && v[6] == 7 && v[7] == 8
    } else {
        v.len() == 4 && v[0] == 6 && v[1] == 7 && v[2] == 8 && v[3] == 5
    };
    proof {
        if ok {
            assert(b.dims@ =~= seq![0u32]);
            assert(b.scalars@ =~= seq![0u32]);
            if first {
                assert(v@ =~= seq![0u32, 1, 2, 3, 4, 6, 7, 8]);
            } else {
                assert(v@ =~= seq![6u32, 7, 8, 5]);
            }
        }
    }
    ok
}

pub(super) fn check(r: &OpSpec, g: &GraphSpec) -> (ok: bool)
    ensures
        ok ==> (Chain { r: *r, g: *g }).wired(),
{
    hide(well_formed);
    hide(eval_node);
    if g.calls.len() != 2 || g.slots.len() != 9 || !check_map(&g.calls[0].binding, true)
        || !check_map(&g.calls[1].binding, false) {
        return false;
    }
    let mut i = 0;
    while i < 9
        invariant
            g.slots@.len() == 9,
            i <= 9,
            forall|j: int| 0 <= j < i ==> slot_ok(#[trigger] g.slots@[j], j),
        decreases 9 - i,
    {
        if !check_slot(&g.slots[i], i) {
            return false;
        }
        i += 1;
    }
    reference::check(r, Stage::Reference) && reference::check(&g.calls[0].spec, Stage::Parts)
        && materialized::check(&g.calls[1].spec) && check_graph_well_formed(r, g).is_ok()
}

} // verus!
