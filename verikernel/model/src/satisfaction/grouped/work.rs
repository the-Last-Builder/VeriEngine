//! Physical responses at a reached CTA work fetch. Barrier service owns
//! the dynamic issue, not the choice stream. The stream supplies only a
//! preference among legal numerical replies and cannot synthesize a step.
use super::barrier::*;
use super::publication::*;
use crate::ir::*;
use crate::launch::{placement, CoreLaunch};
use crate::operational::*;
use crate::warp::matrix::values::*;
use crate::warp::rounds::{
    words::{self, *},
    *,
};
use vstd::prelude::*;

pub mod choices;
pub mod frame;

verus! {

pub ghost struct Reply {
    pub warp: WarpState,
    pub packed: Seq<Packed>,
    pub event: Option<Access>,
}

/// No schedule or visibility premise is hidden inside a response. The
/// caller supplies the exact images released at the current arrival count.
pub open spec fn evaluate(
    l: &CoreLaunch,
    p: placement::Placement,
    b: Cta,
    g: int,
    x: Local,
    bits: Map<int, u16>,
    values: MatrixValues,
    want: choices::Request,
) -> Option<Reply> {
    let c = super::members(b.contexts, g);
    let w = x.group.warp;
    if !at_work(b, g, x) || !placement::admissible(l, p) || c[0].target_arch != l.target_arch
        || values.packed.len() != 32 {
        None
    } else {
        match b.lines[w.threads[0].pc as int] {
            FlatPtxLine::Inst {
                inst: KernelInst::SmemBase { .. },
            } => match placement::smem_base_step(l, p, b.lines, c, w) {
                Some(warp) => Some(
                    Reply { warp, packed: words::advance(b.lines, w, values.packed), event: None },
                ),
                None => None,
            },
            FlatPtxLine::Inst { inst: KernelInst::StMatrixX4B16 { .. } }
            | FlatPtxLine::Inst {
                inst: KernelInst::LdMatrixX4B16 { .. },
            } => match placement::matrix::step(l, p, b.lines, c, w, bits, values) {
                Some(t) => Some(
                    Reply {
                        warp: t.physical.warp,
                        packed: t.values.packed,
                        event: Some(record(x.visits.len(), t.physical, t.values.shared)),
                    },
                ),
                None => None,
            },
            _ => choices::resolve(b.lines, c, w, values.packed, want),
        }
    }
}

/// A record exists exactly on an x4 instruction. Its reads and writes
/// use the old physical addresses, even on a load into its address register.
pub proof fn lemma_effect(
    l: &CoreLaunch,
    p: placement::Placement,
    b: Cta,
    g: int,
    x: Local,
    shared: Map<int, u16>,
    v: MatrixValues,
    want: choices::Request,
    y: Reply,
)
    requires
        evaluate(l, p, b, g, x, shared, v, want) == Some(y),
    ensures
        at_work(b, g, x),
        placement::admissible(l, p),
        v.packed.len() == 32,
        super::members(b.contexts, g)[0].target_arch == l.target_arch,
        ({
            let w = x.group.warp;
            let line = b.lines[w.threads[0].pc as int];
            let inst = line->Inst_inst;
            let c = super::members(b.contexts, g);
            &&& match y.event {
                Some(e) => {
                    let t = placement::matrix::step(l, p, b.lines, c, w, shared, v);
                    &&& t is Some && t->Some_0.physical.warp == y.warp && t->Some_0.values.packed
                        == y.packed
                    &&& e == record(x.visits.len(), t->Some_0.physical, t->Some_0.values.shared)
                    &&& e.generation == x.visits.len() && (e.reads, e.writes.dom()) == footprint_at(
                        inst,
                        w,
                    )
                    &&& e.reads.subset_of(shared.dom()) && placement::matrix::address(line) is Some
                    &&& forall|a: int| #[trigger]
                        e.writes.dom().contains(a) ==> {
                            &&& 0 <= a && a % 2 == 0 && a + 2 <= 4294967296
                            &&& t->Some_0.physical.shared.get(a) == Some(e.writes[a].0)
                            &&& t->Some_0.values.shared.get(a) == Some(e.writes[a].1)
                        }
                },
                None => {
                    &&& placement::matrix::address(line) is None
                    &&& if inst is SmemBase {
                        placement::smem_base_step(l, p, b.lines, c, w) == Some(y.warp) && y.packed
                            == words::advance(b.lines, w, v.packed)
                    } else {
                        choices::allowed(b.lines, c, w, v.packed, y)
                    }
                },
            }
        }),
{
    hide(spec_state_well_formed);
    hide(placement::admissible);
    hide(placement::matrix::step);
    hide(placement::smem_base_step);
    hide(choices::resolve);
    hide(crate::hardware::scalar::packed::step);
    hide(crate::warp::product::round);
    hide(words::advance);
    hide(crate::warp::matrix::matrix_step);
    hide(matrix_value_step);
    hide(footprint_at);
    let c = super::members(b.contexts, g);
    let w = x.group.warp;
    let line = b.lines[w.threads[0].pc as int];
    if placement::matrix::address(line) is Some {
        let t = placement::matrix::step(l, p, b.lines, c, w, shared, v)->Some_0;
        let (_, _, r) = placement::matrix::lemma_step(l, p, b.lines, c, w, shared, v, t);
        assert(t.physical.writes.subset_of(t.values.shared.dom())) by {
            reveal(matrix_value_step);
            reveal(crate::warp::matrix::matrix_step);
            if let FlatPtxLine::Inst {
                inst: KernelInst::StMatrixX4B16 { addr_r, vals_r4, trans },
            } = line {
                lemma_store_values(b.lines, c, r, w, shared, v, t, addr_r, vals_r4, trans, 0, 0, 0);
            }
        }
        lemma_record(b.lines, c, r, w, shared, t.physical, t.values.shared, x.visits.len());
    } else {
        choices::lemma_resolve(b.lines, c, w, v.packed, want);
    }
}

} // verus!
