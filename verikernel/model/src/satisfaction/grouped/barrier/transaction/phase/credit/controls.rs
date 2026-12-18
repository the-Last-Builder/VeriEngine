//! The fixtures supply only concrete declaration and operand fields. No
//! successful request, service, or phase transition is a fixture premise.
use super::*;
use crate::encoding::*;
use history::*;
use std::sync::Arc;
use tile::binding::{self, Allocation, Descriptor};
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::{Extent, Storage};

verus! {

spec fn example(l: &CoreLaunch, op: &OpSpec, regs: Arc<Vec<Reg32>>) -> bool {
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
    &&& l.static_smem_bytes == 264 && l.max_smem_limit == 512 && l.dynamic_smem_bytes == 0
    &&& ds.len() == 1 && ds[0].region_id == 9 && ds[0].name@ == seq![b'x'] && ds[0].count == 264
    &&& !ds[0].is_extern && ds[0].align_bytes == 16 && ds[0].elem_bytes == 1
    &&& ds[0].elem_kind == SharedElemKind::B8
}

spec fn memory() -> Binding {
    Binding {
        origin: 1024,
        offsets: seq![0nat],
        buffers: map![0u32 => Allocation { base: 4096, bytes: 16 }],
    }
}

spec fn placed() -> Placement {
    Placement { origin: 128, offsets: seq![0nat] }
}

spec fn lines(coords: Arc<Vec<Reg32>>) -> Seq<FlatPtxLine> {
    let desc_rd = Reg64 { id: 0 };
    let shared = Reg32 { id: 1 };
    let target = MbarTarget::AddrReg { addr: Reg32 { id: 2 } };
    seq![
        FlatPtxLine::Label { id: 5 },
        FlatPtxLine::Inst {
            inst: KernelInst::TmaLoadG2S {
                map_id: 7,
                desc_rd,
                dst_smem: shared,
                coords,
                mbar: target,
            },
        },
        FlatPtxLine::BranchIf { pred: Pred { id: 0 }, negated: false, target_label: 5 },
        FlatPtxLine::Inst { inst: KernelInst::MbarrierArriveExpectTx { target, tx_bytes: 32 } },
        FlatPtxLine::Inst {
            inst: KernelInst::TmaStoreS2G { map_id: 7, desc_rd, src_smem: shared, coords },
        },
        FlatPtxLine::Ret,
    ]
}

spec fn state(again: bool) -> ThreadState {
    ThreadState {
        pc: 1,
        p: seq![Some(again)],
        r: seq![
            Some(
                if again {
                    4294967295int
                } else {
                    0int
                },
            ),
            Some(
                if again {
                    128int
                } else {
                    256int
                },
            ),
            Some(384int),
        ],
        rd: seq![Some(1024int)],
        ..spec_initial_state_for_counts(1, 0, 3, 1, 0, Map::empty())
    }
}

proof fn fetched(
    op: &OpSpec,
    inp: &InputState,
    l: &CoreLaunch,
    regs: Arc<Vec<Reg32>>,
    ctx: ThreadContext,
    again: bool,
)
    requires
        example(l, op, regs),
        ctx.target_arch == l.target_arch,
    ensures
        ({
            let s = state(again);
            let q = tile::request(op, inp, l, memory(), placed(), lines(regs), ctx, s);
            &&& q is Some && q->Some_0.barrier == Some(384int) && q->Some_0.bytes() == 16
            &&& again ==> tile::footprint::global(q->Some_0, 0) is None
            &&& spec_state_well_formed(s)
            &&& !again ==> tile::request(
                op,
                inp,
                l,
                memory(),
                placed(),
                lines(regs),
                ctx,
                spec_with_pc(s, 4),
            ) is Some
            &&& arrival(l, placed(), s, lines(regs)[3]->Inst_inst, 384) == Some(Change::Arrive(32))
        }),
{
    reveal_with_fuel(spec_find_param_rec, 2);
    reveal_with_fuel(placement::declared_bytes, 2);
    let b = memory();
    let p = placed();
    assert(binding::layout(l, b));
    binding::lemma_lookup(l, b, 7, 0, 0);
    assert(placement::sizes(l) =~= seq![264nat]);
    assert(placement::admissible(l, p));
    placement::lemma_binding(l, p, 0);
    let s = state(again);
    let shared = if again {
        128int
    } else {
        256int
    };
    assert(covers(l, p, 9, 384));
    assert(resolve_target(l, p, s, MbarTarget::AddrReg { addr: Reg32 { id: 2 } }) == Some(384int));
    assert(tile::contains(l, p, 9, shared, 16));
    assert(tile::in_region(l, p, shared, 16));
    assert(buffer_shape(op, inp, 0) =~= seq![4int]);
    let q = Request {
        desc: Descriptor { param_id: 1, address: 1024, map: l.tensor_maps@[0] },
        shape: seq![4int],
        dtype: Storage::F32,
        x: if again {
            -1
        } else {
            0
        },
        y: 0,
        allocation: Allocation { base: 4096, bytes: 16 },
        shared,
        barrier: Some(384int),
    };
    assert(q.supported() && q.bytes() == 16);
    assert(tile::owns(b, 0, q.allocation));
    assert(spec_state_well_formed(s));
    assert(tile::request(op, inp, l, b, p, lines(regs), ctx, s) == Some(q));
}

proof fn inject(
    op: &OpSpec,
    inp: &InputState,
    l: &CoreLaunch,
    regs: Arc<Vec<Reg32>>,
    ctx: ThreadContext,
)
    requires
        example(l, op, regs),
        ctx.target_arch == l.target_arch,
{
    hide(tile::request);
    let b = memory();
    let p = placed();
    let code = lines(regs);
    let s = state(false);
    fetched(op, inp, l, regs, ctx, false);
    let x = Ledger { phase: start(384, 1), loads: Seq::empty() };
    let store = spec_with_pc(s, 4);
    let q = tile::request(op, inp, l, b, p, code, ctx, store)->Some_0;
    tile::lemma_request(op, inp, l, b, p, code, ctx, store, q);
    assert(q.barrier is None);
    assert(issue_load(op, inp, l, b, p, code, ctx, store, x) is None);
    let ret = spec_with_pc(s, 5);
    if let Some(t) = issue_load(op, inp, l, b, p, code, ctx, ret, x) {
        lemma_issue_load(op, inp, l, b, p, code, ctx, ret, x, t.0, t.1);
        assert(false);
    }
    let wrong = Ledger { phase: start(376, 1), ..x };
    assert(issue_load(op, inp, l, b, p, code, ctx, s, wrong) is None);
}

proof fn interleave(x: Ledger, r: Outside, l: &CoreLaunch, code: Seq<FlatPtxLine>, s: ThreadState)
    requires
        x.phase == start(384, 1),
        x.loads.len() == 2,
        accounted(x, r),
        r == (Outside { arrivals: 1, expect: 32, unissued: 0, other: 0 }),
        forall|i: int|
            0 <= i < 2 ==> {
                let load = #[trigger] x.loads[i];
                &&& load.ticket.ordinal == i && load.ticket.address == 384 && load.ticket.generation
                    == 0
                &&& load.request.barrier == Some(384int) && load.due == set_int_range(0, 16)
            },
        spec_state_well_formed(s) && s.pc < code.len() && code[s.pc as int] is Inst,
        arrival(l, placed(), s, code[s.pc as int]->Inst_inst, 384) == Some(Change::Arrive(32)),
{
    lemma_int_range(0, 16);
    lemma_int_range(8, 16);
    lemma_int_range(0, 8);
    lemma_int_range(7, 9);
    lemma_int_range(0, 17);
    let a = x.loads[0].ticket;
    let b = x.loads[1].ticket;
    let tail = Fragment { ticket: a, bytes: set_int_range(8, 16) };
    let head = Fragment { ticket: a, bytes: set_int_range(0, 8) };
    let full = Fragment { ticket: b, bytes: set_int_range(0, 16) };
    assert(!enabled(x, Fragment { ticket: Ticket { ordinal: 2, ..a }, ..tail }));
    assert(!enabled(x, Fragment { ticket: Ticket { address: 376, ..a }, ..tail }));
    assert(!enabled(x, Fragment { bytes: Set::empty(), ..tail }));
    assert(!enabled(x, Fragment { bytes: set_int_range(0, 17), ..tail })) by {
        assert(!x.loads[0].due.contains(16));
    }
    let stale = Ledger { phase: Phase { generation: 2, ..x.phase }, ..x };
    assert(stale.phase.generation % 2 == a.generation % 2 && !enabled(stale, tail));
    let early = lemma_service(x, r, tail);
    assert(early.phase.debt == -8 && early.phase.generation == 0);
    assert(!enabled(early, tail)) by {
        assert(!early.loads[0].due.contains(8));
    }
    assert(!enabled(early, Fragment { bytes: set_int_range(7, 9), ..tail })) by {
        assert(!early.loads[0].due.contains(8));
    }
    let t = Outside { arrivals: 0, expect: 0, ..r };
    let arrived = lemma_arrival(l, placed(), code, s, early, r, 32, t);
    let both = Ledger { phase: arrived.phase, ..early };
    assert(both.phase.pending == 0 && both.phase.debt == 24);
    let last = lemma_service(both, t, full);
    assert(last.phase.generation == 0 && last.phase.debt == 8);
    assert(!enabled(last, full)) by {
        assert(!last.loads[1].due.contains(0));
    }
    let end = lemma_service(last, t, head);
    assert(end.phase.generation == 1 && !end.phase.observed);
    let next = lemma_service(early, r, head);
    let closed = lemma_service(next, r, full);
    assert(closed.phase.generation == 0 && closed.phase.debt == -32);
    let late = lemma_arrival(l, placed(), code, s, closed, r, 32, t);
    assert(late.phase == end.phase);
}

proof fn two_issuers(
    op: &OpSpec,
    inp: &InputState,
    l: &CoreLaunch,
    regs: Arc<Vec<Reg32>>,
    a: ThreadContext,
    b: ThreadContext,
)
    requires
        example(l, op, regs),
        a.target_arch == l.target_arch,
        b.target_arch == l.target_arch,
        a.coords.tid_x == 0,
        b.coords.tid_x == 1,
{
    hide(tile::request);
    hide(Request::supported);
    hide(spec_exec_inst);
    let code = lines(regs);
    let s = state(true);
    let t = state(false);
    let p = placed();
    let m = memory();
    fetched(op, inp, l, regs, a, true);
    fetched(op, inp, l, regs, b, false);
    let x = Ledger { phase: start(384, 1), loads: Seq::empty() };
    let r = Outside { arrivals: 1, expect: 32, unissued: 32, other: 0 };
    let y = issue_load(op, inp, l, m, p, code, a, s, x)->Some_0.0;
    lemma_issue_load(op, inp, l, m, p, code, a, s, x, y, spec_with_pc(s, 2));
    let u = Outside { unissued: 16, ..r };
    lemma_reserve(x, y, r, u);
    assert(spec_step(code, a, spec_with_pc(s, 2)) == StepOutcome::Next(spec_with_pc(s, 0)));
    assert(spec_step(code, a, spec_with_pc(s, 0)) == StepOutcome::Next(s));
    let again = issue_load(op, inp, l, m, p, code, a, s, y);
    assert(again is Some && again->Some_0.0.loads[1].ticket != y.loads[0].ticket);
    let z = issue_load(op, inp, l, m, p, code, b, t, y)->Some_0.0;
    lemma_issue_load(op, inp, l, m, p, code, b, t, y, z, spec_with_pc(t, 2));
    assert(z.loads[0].pc == z.loads[1].pc && z.loads[0].ticket.issuer != z.loads[1].ticket.issuer);
    let v = Outside { unissued: 0, ..r };
    lemma_reserve(y, z, u, v);
    let wrong_issuer = Ticket { issuer: b.coords, ..z.loads[0].ticket };
    assert(!enabled(z, Fragment { ticket: wrong_issuer, bytes: set_int_range(0, 16) }));
    let first = seq![Step::Load(a, s, spec_with_pc(s, 2))];
    assert(replay(op, inp, l, m, p, code, x.phase, Seq::empty()) == Some(x));
    assert(first.drop_last() =~= Seq::<Step>::empty());
    assert(replay(op, inp, l, m, p, code, x.phase, first) == Some(y));
    let pair = first.push(Step::Load(b, t, spec_with_pc(t, 2)));
    assert(pair.drop_last() =~= first);
    assert(replay(op, inp, l, m, p, code, x.phase, pair) == Some(z));
    closed_ticket(op, inp, l, code, pair, z, v);
    let arrive = spec_with_pc(t, 3);
    assert(spec_step(code, b, spec_with_pc(t, 2)) == StepOutcome::Next(arrive));
    assert(arrival(l, p, arrive, code[3]->Inst_inst, 384) == Some(Change::Arrive(32)));
    interleave(z, v, l, code, arrive);
    outside_work(y, l, code, arrive);
}

proof fn closed_ticket(
    op: &OpSpec,
    inp: &InputState,
    l: &CoreLaunch,
    code: Seq<FlatPtxLine>,
    h: Seq<Step>,
    x: Ledger,
    r: Outside,
)
    requires
        replay(op, inp, l, memory(), placed(), code, start(384, 1), h) == Some(x),
        accounted(x, r) && x.phase == start(384, 1) && r.arrivals == 1,
        x.loads.len() == 2 && x.loads[1].ticket.ordinal == 1,
        x.loads[1].ticket.address == 384 && x.loads[1].ticket.generation == 0,
        x.loads[1].request.barrier == Some(384int) && x.loads[1].request.bytes() == 16,
        x.loads[1].due == set_int_range(0, 16),
{
    hide(issue_load);
    hide(tile::request);
    hide(issue::issue);
    let k = x.loads[1].ticket;
    lemma_int_range(0, 16);
    let f = Fragment { ticket: k, bytes: set_int_range(0, 16) };
    let y = history::lemma_live(op, inp, l, memory(), placed(), code, start(384, 1), h, x, r, f);
    let extended = h.push(Step::Complete(f));
    history::lemma_receipt(op, inp, l, memory(), placed(), code, start(384, 1), extended, y, 1);
    assert(history::paid(extended, 1) == (f.bytes, 16nat));
    assert(y.phase.generation == 0 && !enabled(y, f));
    assert(replay(
        op,
        inp,
        l,
        memory(),
        placed(),
        code,
        start(384, 1),
        extended.push(Step::Complete(f)),
    ) is None) by {
        assert(extended.push(Step::Complete(f)).drop_last() =~= extended);
    }
}

// Even serving *all* known copies after the last arrival is insufficient
// when the rest of the global obligation has not yet been served.
proof fn outside_work(x: Ledger, l: &CoreLaunch, code: Seq<FlatPtxLine>, s: ThreadState)
    requires
        x.phase == start(384, 1) && x.loads.len() == 1 && outstanding(x.loads) == 16,
        x.loads[0].ticket.ordinal == 0 && x.loads[0].ticket.address == 384
            && x.loads[0].ticket.generation == 0,
        x.loads[0].request.barrier == Some(384int) && x.loads[0].due == set_int_range(0, 16),
        spec_state_well_formed(s) && s.pc < code.len() && code[s.pc as int] is Inst,
        arrival(l, placed(), s, code[s.pc as int]->Inst_inst, 384) == Some(Change::Arrive(32)),
{
    let r = Outside { arrivals: 1, expect: 32, unissued: 8, other: 8 };
    let t = Outside { arrivals: 0, expect: 0, ..r };
    let arrived = lemma_arrival(l, placed(), code, s, x, r, 32, t);
    let waiting = Ledger { phase: arrived.phase, ..x };
    lemma_int_range(0, 16);
    let f = Fragment { ticket: x.loads[0].ticket, bytes: set_int_range(0, 16) };
    let y = lemma_service(waiting, t, f);
    assert(outstanding(y.loads) == 0 && y.phase.generation == 0 && y.phase.debt == 16);
    assert(!accounted(y, Outside { unissued: 0, ..t }));
    assert(!accounted(y, Outside { other: 0, ..t }));
}

} // verus!
