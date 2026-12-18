//! One warp, one elected issuer, one 16-byte box. The caller supplies the
//! owned declaration tables and coordinate vector with the views below.
//! The extent is constant: no restriction on the logical input valuation.
//! We construct a local register cut, not execution from kernel entry or a
//! proof that the input bytes realize a particular logical tensor.
use super::*;
use crate::encoding::*;
use std::sync::Arc;
use tile::binding::{self, Allocation, Binding, Descriptor};
use verimath_model::opspec::{semantics::*, Access as Mode, Extent, OpSpec, Storage};

mod bytes;
mod fetch;
mod payment;
mod retirement;

verus! {

spec fn declarations(l: &CoreLaunch) -> bool {
    let ps = l.params@;
    let ms = l.tensor_maps@;
    let ds = l.shared_regions@;
    &&& l.target_arch == TargetArch::Sm90a && l.entry_name@ == seq![b'k']
    &&& l.grid[0] == (DimExpr::Const { val: 1 }) && l.grid[1] == l.grid[0] && l.grid[2] == l.grid[0]
    &&& l.block[0] == 32 && l.block[1] == 1 && l.block[2] == 1
    &&& ps.len() == 1 && ps[0].param_id == 0 && ps[0].name@ == seq![b'a']
    &&& ps[0].kind == (CoreParamKind::TensorMap { map_id: 7 })
    &&& ms.len() == 1 && ms[0].map_id == 7 && ms[0].buf_id == 0 && ms[0].oob_zero
    &&& ms[0].box_dims@ == seq![4u32] && ms[0].elem_strides@ == seq![1u32]
    &&& ms[0].swizzle == SwizzleKind::Linear
    &&& l.static_smem_bytes == 24 && l.dynamic_smem_bytes == 0 && l.max_smem_limit == 64
    &&& ds.len() == 1 && ds[0].name@ == seq![b'x'] && ds[0].region_id == 9 && ds[0].count == 24
    &&& !ds[0].is_extern && ds[0].align_bytes == 16 && ds[0].elem_bytes == 1
    &&& ds[0].elem_kind == SharedElemKind::B8
}

spec fn readable(op: &OpSpec) -> bool {
    let bs = op.domain.buffers@;
    &&& bs.len() == 1 && bs[0].dtype == Storage::F32
    &&& bs[0].shape@ == seq![Extent::Const { val: 4 }]
    &&& op.effects.access@ == seq![Mode::In]
    &&& op.effects.null_slot_protected@ == seq![false]
}

spec fn source() -> Map<int, int> {
    Map::new(set_int_range(4096, 4112), |a: int| 160 + (a - 4096))
}

spec fn target() -> MbarTarget {
    MbarTarget::AddrReg { addr: Reg32 { id: 2 } }
}

spec fn parity() -> ParityOperand {
    ParityOperand::Reg { reg: Reg32 { id: 3 } }
}

spec fn pred() -> Pred {
    Pred { id: 0 }
}

spec fn box_at_edge(l: &CoreLaunch) -> Request {
    Request {
        desc: Descriptor { param_id: 0, address: 1024, map: l.tensor_maps@[0] },
        shape: seq![4int],
        dtype: Storage::F32,
        allocation: Allocation { base: 4096, bytes: 16 },
        x: -1,
        y: 0,
        shared: 128,
        barrier: Some(144int),
    }
}

// Facts passed between the dispatch, credit and payload proofs. In particular
// the wait starts at the arrival's post-PC, not a new thread snapshot.
spec fn issued_at(g: Projection, a: Fetch, q: Request) -> bool {
    let s = a.thread();
    &&& a.request(g) == Some(q) && q == box_at_edge(&g.launch)
    &&& q.supported() && q.bytes() == 16 && payload::permitted(&g.op, q)
    &&& g.initial == phase::start(144, 1) && covers(&g.launch, g.placement, 9, 144)
    &&& a.warp == 0 && a.lane == 0 && a.publication.cta.contexts.len() == 32
    &&& a.ctx().target_arch == g.launch.target_arch && a.ctx().coords.tid_x == 0
    &&& spec_state_well_formed(s) && s.pc == 9 && s.mem == source()
    &&& spec_current_r(s, Reg32 { id: 2 }) == Ok(144int)
    &&& spec_current_r(s, Reg32 { id: 3 }) == Ok(0int) && spec_current_p(s, pred()) == Ok(true)
    &&& fetch::peer_path(g, a)
    &&& g.lines.len() == 17 && g.lines[10] == (FlatPtxLine::Inst {
        inst: KernelInst::MbarrierArriveExpectTx { target: target(), tx_bytes: 16 },
    })
    &&& wait_layout(g.lines, 11) && g.lines[12] == (FlatPtxLine::Inst {
        inst: KernelInst::MbarrierWaitParity { target: target(), parity: parity(), pred: pred() },
    })
}

proof fn transfer(op: &OpSpec, inp: &InputState, l: &CoreLaunch, coords: Arc<Vec<Reg32>>)
    requires
        declarations(l),
        readable(op),
        coords@ == seq![Reg32 { id: 0 }],
{
    hide(issued_at);
    hide(complete);
    hide(Fetch::request);
    let (g, a, q) = fetch::published_load(op, inp, l, coords);
    let h = payment::split(g, a, q);
    bytes::copy(g, a, q, h);
}

} // verus!
