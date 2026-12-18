//! Concrete launch fields and operands only. The same issued box is paid
//! before and after expectation, with different intermediate counter states.
use super::*;
use crate::encoding::*;
use std::sync::Arc;
use tile::binding::{self, Allocation, Descriptor};
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::{Extent, Storage};

verus! {

spec fn fixture(l: &CoreLaunch, op: &OpSpec, regs: Arc<Vec<Reg32>>) -> bool {
    let ds = l.shared_regions@;
    let ps = l.params@;
    let ms = l.tensor_maps@;
    let bs = op.domain.buffers@;
    &&& regs@ == seq![Reg32 { id: 0 }]
    &&& bs.len() == 1 && bs[0].dtype == Storage::F32 && bs[0].shape@ == seq![
        Extent::Const { val: 4 },
    ]
    &&& l.entry_name@ == seq![b'k'] && l.target_arch == TargetArch::Sm90a
    &&& ps.len() == 1 && ps[0].name@ == seq![b'a'] && ps[0].param_id == 1
    &&& ps[0].kind == (CoreParamKind::TensorMap { map_id: 7 })
    &&& ms.len() == 1 && ms[0].map_id == 7 && ms[0].buf_id == 0 && ms[0].oob_zero
    &&& ms[0].box_dims@ == seq![4u32] && ms[0].elem_strides@ == seq![1u32]
    &&& ms[0].swizzle == SwizzleKind::Linear
    &&& l.static_smem_bytes == 24 && l.max_smem_limit == 512 && l.dynamic_smem_bytes == 0
    &&& ds.len() == 1 && ds[0].region_id == 9 && ds[0].name@ == seq![b'x'] && ds[0].count == 24
    &&& !ds[0].is_extern && ds[0].align_bytes == 16 && ds[0].elem_bytes == 1
    &&& ds[0].elem_kind == SharedElemKind::B8
}

proof fn fetched(
    op: &OpSpec,
    inp: &InputState,
    l: &CoreLaunch,
    regs: Arc<Vec<Reg32>>,
    ctx: ThreadContext,
)
    requires
        fixture(l, op, regs),
        ctx.target_arch == l.target_arch,
{
    reveal_with_fuel(spec_find_param_rec, 2);
    reveal_with_fuel(placement::declared_bytes, 2);
    let b = Binding {
        origin: 1024,
        offsets: seq![0nat],
        buffers: map![0u32 => Allocation { base: 4096, bytes: 16 }],
    };
    let p = Placement { origin: 128, offsets: seq![0nat] };
    assert(binding::layout(l, b));
    binding::lemma_lookup(l, b, 7, 0, 0);
    assert(placement::sizes(l) =~= seq![24nat]);
    assert(placement::admissible(l, p));
    placement::lemma_binding(l, p, 0);
    let target = MbarTarget::AddrReg { addr: Reg32 { id: 2 } };
    let lines = seq![
        FlatPtxLine::Inst { inst: KernelInst::MbarrierInit { target, expected_arrivals: 1 } },
        FlatPtxLine::Inst {
            inst: KernelInst::TmaLoadG2S {
                map_id: 7,
                desc_rd: Reg64 { id: 0 },
                dst_smem: Reg32 { id: 1 },
                coords: regs,
                mbar: target,
            },
        },
        FlatPtxLine::Inst { inst: KernelInst::MbarrierArriveExpectTx { target, tx_bytes: 16 } },
        FlatPtxLine::Ret,
    ];
    let s = ThreadState {
        r: seq![Some(0int), Some(128int), Some(144int)],
        rd: seq![Some(1024int)],
        ..spec_initial_state_for_counts(0, 0, 3, 1, 0, Map::empty())
    };
    let t = spec_with_pc(s, 1);
    let initial = start(144, 1);
    assert(covers(l, p, 9, 144));
    assert(spec_state_well_formed(s));
    assert(issue::issue(l, p, lines, s, None) == Some(
        issue::Issued { phase: initial, post: t, delta: None },
    ));
    assert(tile::contains(l, p, 9, 128, 16));
    assert(tile::in_region(l, p, 128, 16));
    assert(buffer_shape(op, inp, 0) =~= seq![4int]);
    let q = Request {
        desc: Descriptor { param_id: 1, address: 1024, map: l.tensor_maps@[0] },
        shape: seq![4int],
        dtype: Storage::F32,
        x: 0,
        y: 0,
        allocation: Allocation { base: 4096, bytes: 16 },
        shared: 128,
        barrier: Some(144int),
    };
    let r = q.rows();
    let c = q.cols();
    let w = q.width();
    assert(r * c * w == 16 && c * w == 16) by (nonlinear_arith)
        requires
            r == 1,
            c == 4,
            w == 4,
    ;
    assert(q.bytes() == 16);
    assert(q.pitch() == c && q.height() == r);
    assert(q.desc.map.elem_strides@[0] == 1);
    assert(q.supported());
    assert(tile::owns(b, 0, q.allocation));
    assert(tile::request(op, inp, l, b, p, lines, ctx, t) == Some(q));
    let g = Projection { op: *op, inp: *inp, launch: *l, binding: b, placement: p, lines, initial };
    orders(g, ctx, t, q);
}

proof fn orders(g: Projection, ctx: ThreadContext, s: ThreadState, q: Request)
    requires
        g.initial == start(144, 1),
        s.pc == 1 && g.lines.len() == 4 && g.lines[2] is Inst,
        tile::request(&g.op, &g.inp, &g.launch, g.binding, g.placement, g.lines, ctx, s) == Some(q),
        q.barrier == Some(144int) && q.bytes() == 16,
        spec_state_well_formed(spec_with_pc(s, 2)),
        arrival(&g.launch, g.placement, spec_with_pc(s, 2), g.lines[2]->Inst_inst, 144) == Some(
            Change::Arrive(16),
        ),
{
    hide(tile::request);
    hide(Request::supported);
    hide(arrival);
    let t = spec_with_pc(s, 2);
    let load = Step::Load(ctx, s, t);
    let arrive = Step::Arrive(t, spec_with_pc(t, 3));
    let ticket = Ticket { issuer: ctx.coords, ordinal: 0, address: 144, generation: 0 };
    let f = Fragment { ticket, bytes: set_int_range(0, 16) };
    lemma_int_range(0, 16);
    let first = seq![load];
    assert(first.drop_last() =~= Seq::<Step>::empty());
    assert(reached(g, Seq::empty()) is Some);
    let x = reached(g, first)->Some_0;
    assert(reached(g, first) == Some(x) && enabled(x, f));
    let early = first.push(Step::Complete(f));
    let late = first.push(arrive);
    assert(early.drop_last() =~= first && late.drop_last() =~= first);
    let e = reached(g, early)->Some_0;
    let a = reached(g, late)->Some_0;
    assert(reached(g, early) is Some && e.phase.debt == -16 && e.phase.pending == 1);
    assert(reached(g, late) is Some && a.phase.debt == 16 && a.phase.pending == 0);
    let h = early.push(arrive);
    let k = late.push(Step::Complete(f));
    assert(h.drop_last() =~= early && k.drop_last() =~= late);
    assert(reached(g, h) is Some && reached(g, k) is Some);
    reveal_with_fuel(suffix, 4);
    assert(complete(g, h) && complete(g, k));
    let y = lemma_close(g, h);
    let z = lemma_close(g, k);
    assert(y.phase == z.phase && y.phase.generation == 1);
    lemma_take(g, h, 2);
    lemma_take(g, k, 3);
    let j = lemma_fragment(g, h, 1, f);
    let m = lemma_fragment(g, k, 2, f);
    assert(j == 0 && m == 0);
    assert(!complete(Projection { initial: start(144, 2), ..g }, h));
    assert(!complete(g, seq![arrive]));
    // An unserved box and a missing arrival leave different deficits.
    assert(!complete(g, late) && !complete(g, early));
    assert(late.take(2) =~= late);
    let open = lemma_prefix(g, late, 2);
    assert(open.phase.generation == 0 && outstanding(open.loads) == 16);
    let stale = Fragment { ticket: Ticket { generation: 2, ..ticket }, ..f };
    let wrong = late.push(Step::Complete(stale));
    assert(wrong.drop_last() =~= late);
    assert(reached(g, wrong) is None && !complete(g, wrong));
    let twice = early.push(Step::Complete(f));
    assert(twice.drop_last() =~= early);
    assert(!e.loads[0].due.contains(0));
    assert(reached(g, twice) is None && !complete(g, twice));
    // Bare replay accepts this issue in the next generation. The very
    // same transition must not become part of this generation's history.
    let extra = h.push(load);
    assert(extra.drop_last() =~= h);
    assert(reached(g, extra) is Some);
    if complete(g, extra) {
        assert(extra.take(3) =~= h);
        lemma_prefix(g, extra, 3);
        assert(false);
    }
}

} // verus!
