//! One 16-byte load followed by its expectation. The same live warp tries
//! before payment and again after the ticket is serviced. Local cuts only.
use super::*;
use crate::encoding::*;
use crate::satisfaction;
use crate::warp::rounds::words;
use credit::{Fragment, Ticket};
use std::sync::Arc;
use tile::{
    binding::{self, Allocation, Descriptor},
    Request,
};
use verimath_model::opspec::{semantics::*, Extent, Storage};
use vstd::set_lib::*;

pub(crate) mod staggered;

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
    &&& l.grid[0] == (DimExpr::Const { val: 1 }) && l.grid[1] == l.grid[0] && l.grid[2] == l.grid[0]
    &&& l.block[0] == 32 && l.block[1] == 1 && l.block[2] == 1
    &&& ps.len() == 1 && ps[0].name@ == seq![b'a'] && ps[0].param_id == 1
    &&& ps[0].kind == (CoreParamKind::TensorMap { map_id: 7 })
    &&& ms.len() == 1 && ms[0].map_id == 7 && ms[0].buf_id == 0 && ms[0].oob_zero
    &&& ms[0].box_dims@ == seq![4u32] && ms[0].elem_strides@ == seq![1u32]
    &&& ms[0].swizzle == SwizzleKind::Linear
    &&& l.static_smem_bytes == 24 && l.max_smem_limit == 64 && l.dynamic_smem_bytes == 0
    &&& ds.len() == 1 && ds[0].region_id == 9 && ds[0].name@ == seq![b'x'] && ds[0].count == 24
    &&& !ds[0].is_extern && ds[0].align_bytes == 16 && ds[0].elem_bytes == 1
    &&& ds[0].elem_kind == SharedElemKind::B8
}

spec fn target() -> MbarTarget {
    MbarTarget::AddrReg { addr: Reg32 { id: 2 } }
}

spec fn wait_inst() -> KernelInst {
    KernelInst::MbarrierWaitParity {
        target: target(),
        parity: ParityOperand::Reg { reg: Reg32 { id: 0 } },
        pred: Pred { id: 0 },
    }
}

proof fn transfer(
    l: &CoreLaunch,
    op: &OpSpec,
    regs: Arc<Vec<Reg32>>,
    inp: &InputState,
    base: ThreadContext,
)
    requires
        fixture(l, op, regs),
{
    hide(reached);
    hide(funded);
    reveal_with_fuel(spec_find_param_rec, 2);
    reveal_with_fuel(placement::declared_bytes, 2);
    let binding = Binding {
        origin: 1024,
        offsets: seq![0nat],
        buffers: map![0u32 => Allocation { base: 4096, bytes: 16 }],
    };
    let p = Placement { origin: 128, offsets: seq![0nat] };
    assert(binding::layout(l, binding));
    binding::lemma_lookup(l, binding, 7, 0, 0);
    assert(placement::sizes(l) =~= seq![24nat]);
    assert(placement::admissible(l, p));
    placement::lemma_binding(l, p, 0);
    let load = KernelInst::TmaLoadG2S {
        map_id: 7,
        desc_rd: Reg64 { id: 0 },
        dst_smem: Reg32 { id: 1 },
        coords: regs,
        mbar: target(),
    };
    let arrival = KernelInst::MbarrierArriveExpectTx { target: target(), tx_bytes: 16 };
    let before = seq![FlatPtxLine::Inst { inst: load }, FlatPtxLine::Inst { inst: arrival }];
    let body = seq![KernelStmt::Inst { site_id: 4, inst: wait_inst() }];
    let ret = seq![FlatPtxLine::Ret];
    let lines = before + spec_lower_body(body, 7) + ret;
    reveal_with_fuel(spec_lower_body, 2);
    assert(spec_labels_unique(lines));
    lemma_lowered_wait(before, body, ret, 7);
    let s = ThreadState {
        r: seq![Some(0int), Some(128int), Some(144int)],
        rd: seq![Some(1024int)],
        p: seq![Some(true), Some(false)],
        ..spec_initial_state_for_counts(2, 0, 3, 1, 0, Map::empty())
    };
    let b = Cta {
        lines,
        contexts: Seq::new(
            32,
            |a: int|
                ThreadContext {
                    target_arch: l.target_arch,
                    coords: ThreadCoords {
                        tid_x: a as u32,
                        lane_id: a as u32,
                        ..satisfaction::single_thread_coords()
                    },
                    ..base
                },
        ),
        init: s,
        warps: 1,
        work: |_: int, _: Local| None,
    };
    let m = grouped::members(b.contexts, 0);
    assert forall|a: int| 0 <= a < 32 implies (#[trigger] m[a]).coords.tid_x == a
        && m[a].coords.lane_id == a by {
        assert(m[a] == b.contexts[a]);
    }
    assert(rounds::participants(m));
    assert(fixed(b));
    assert(covers(l, p, 9, 144));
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
    assert(q.rows() * q.cols() * q.width() == 16 && q.cols() * q.width() == 16) by (nonlinear_arith)
        requires
            q.rows() == 1,
            q.cols() == 4,
            q.width() == 4,
    ;
    assert(q.bytes() == 16);
    assert(q.desc.map.elem_strides@[0] == 1);
    assert(q.supported());
    assert(tile::owns(binding, 0, q.allocation));
    let c = b.contexts[0];
    assert(tile::request(op, inp, l, binding, p, lines, c, s) == Some(q));
    let d = Projection {
        op: *op,
        inp: *inp,
        launch: *l,
        binding,
        placement: p,
        lines,
        initial: phase::start(144, 1),
    };
    let t = spec_with_pc(s, 1);
    let u = spec_with_pc(t, 2);
    let h = seq![Step::Load(c, s, t), Step::Arrive(t, u)];
    let f = payment(d, c, s, q);
    let x = start(u);
    let local = Local { group: Group { round: 2, ..x.group }, ..x };
    let live = Live { xs: seq![local], views: seq![words::start()], seen: Map::empty() };
    let w = Cut { cta: b, live, warp: 0, history: h, index: 2 };
    assert forall|a: int| 0 <= a < 32 implies (#[trigger] w.visit(a)).waiting(d) by {
        assert(w.visit(a).pre == u);
    }
    assert(h.take(2) =~= h);
    assert(w.ready(d));
    bad_lane(d, w);
    reports(d, w, f);
    staggered::handoff(d, w, f);
}

proof fn payment(d: Projection, c: ThreadContext, s: ThreadState, q: Request) -> (f: Fragment)
    requires
        d.initial == phase::start(144, 1),
        s.pc == 0 && d.lines.len() > 1 && d.lines[1] is Inst,
        tile::request(&d.op, &d.inp, &d.launch, d.binding, d.placement, d.lines, c, s) == Some(q),
        q.bytes() == 16 && q.barrier == Some(144int),
        spec_state_well_formed(s),
        phase::arrival(&d.launch, d.placement, spec_with_pc(s, 1), d.lines[1]->Inst_inst, 144)
            == Some(phase::Change::Arrive(16)),
    ensures
        ({
            let t = spec_with_pc(s, 1);
            let h = seq![Step::Load(c, s, t), Step::Arrive(t, spec_with_pc(t, 2))];
            let x = reached(d, h)->Some_0;
            &&& funded(d, h) && reached(d, h) is Some && !complete(d, h)
            &&& x.phase.pending == 0 && x.phase.debt == 16 && credit::outstanding(x.loads) == 16
            &&& credit::enabled(x, f) && complete(d, h.push(Step::Complete(f)))
        }),
{
    hide(tile::request);
    hide(phase::arrival);
    let t = spec_with_pc(s, 1);
    let first = seq![Step::Load(c, s, t)];
    let h = seq![Step::Load(c, s, t), Step::Arrive(t, spec_with_pc(t, 2))];
    let ticket = Ticket { issuer: c.coords, ordinal: 0, address: 144, generation: 0 };
    let f = Fragment { ticket, bytes: set_int_range(0, 16) };
    lemma_int_range(0, 16);
    assert(first.drop_last() =~= Seq::<Step>::empty());
    assert(reached(d, Seq::empty()) == Some(Ledger { phase: d.initial, loads: Seq::empty() }));
    assert(reached(d, first) is Some);
    assert(h.drop_last() =~= first);
    let x = reached(d, h)->Some_0;
    assert(reached(d, h) is Some && credit::enabled(x, f));
    assert(x.phase.pending == 0 && x.phase.debt == 16);
    assert(x.loads.len() == 1 && x.loads[0].due == f.bytes);
    let full = h.push(Step::Complete(f));
    assert(full.drop_last() =~= h);
    reveal_with_fuel(suffix, 4);
    assert(funded(d, h) && !complete(d, h));
    reveal_with_fuel(credit::outstanding, 2);
    assert(credit::outstanding(x.loads) == 16);
    assert(complete(d, full));
    f
}

spec fn replace(w: Cut, s: ThreadState) -> Cut {
    let x = w.live.xs[w.warp];
    let u = x.group.warp;
    let warp = rounds::WarpState { threads: u.threads.update(31, s), ..u };
    let local = Local { group: Group { warp, ..x.group }, ..x };
    Cut { live: Live { xs: w.live.xs.update(w.warp, local), ..w.live }, ..w }
}

proof fn bad_lane(d: Projection, w: Cut)
    requires
        w.ready(d),
        w.visit(31).parity == (ParityOperand::Reg { reg: Reg32 { id: 0 } }),
        d.initial.generation == 0,
{
    hide(funded);
    hide(reached);
    hide(dispatch::coherent);
    hide(resolve_target);
    hide(wait_layout);
    hide(Cut::test);
    let s = w.visit(31).pre;
    let wrong = replace(w, spec_set_r(s, 0, 1));
    let missing = replace(w, ThreadState { p: Seq::empty(), ..s });
    let b = w.cta;
    let i = 32 * w.warp + 31;
    let duplicate = Cut {
        cta: Cta { contexts: b.contexts.update(i, b.contexts[i - 1]), ..b },
        ..w
    };
    let no = Seq::new(32, |_: int| false);
    assert(w.visit(31).waiting(d));
    assert(!wrong.visit(31).waiting(d));
    assert(!missing.visit(31).waiting(d));
    assert(attempt(d, wrong, no) is None && attempt(d, missing, no) is None);
    frame::lemma_participant(b, w.warp, 30);
    frame::lemma_participant(b, w.warp, 31);
    if fixed(duplicate.cta) {
        frame::lemma_participant(duplicate.cta, w.warp, 31);
        assert(false);
    }
    assert(attempt(d, duplicate, no) is None);
}

proof fn reports(d: Projection, w: Cut, f: Fragment)
    requires
        w.ready(d) && w.index == w.history.len() && !complete(d, w.history),
        reached(d, w.history)->Some_0.phase.debt == 16,
        complete(d, w.history.push(Step::Complete(f))),
        w.visit(0).pre.pc == 2 && w.visit(0).pred.id == 0 && w.visit(0).pre.p == seq![
            Some(true),
            Some(false),
        ],
{
    hide(Cut::test);
    hide(funded);
    hide(reached);
    hide(dispatch::coherent);
    hide(fixed);
    hide(spec_step);
    hide(try_wait);
    hide(phase::poll);
    hide(reuse::linked);
    hide(Visit::waiting);
    let no = Seq::new(32, |_: int| false);
    let yes = Seq::new(32, |_: int| true);
    let split = no.update(31, true);
    assert(split[31] && !split[0]);
    assert(split.contains(true) && split.contains(false));
    assert(!no.contains(true) && !yes.contains(false) && yes.contains(true)) by {
        assert(yes[0]);
    }
    lemma_attempt(d, w, split);
    lemma_attempt(d, w, yes);
    assert(attempt(d, w, split) is None && attempt(d, w, yes) is None);
    lemma_attempt(d, w, no);
    let back = attempt(d, w, no)->Some_0;
    assert(w.history.take(w.index) =~= w.history);
    assert(back.outcome is Retry && back.ledger.phase.debt == 16);
    let h = w.history.push(Step::Complete(f));
    let paid = Cut { live: back.live, history: h, index: h.len() as int, ..w };
    assert(h.take(h.len() as int) =~= h);
    assert forall|a: int| 0 <= a < 32 implies (#[trigger] paid.visit(a)).waiting(d) by {
        let prev = Cut { live: back.live, ..w };
        assert(prev.visit(a).waiting(d));
        reveal(Visit::waiting);
    }
    assert(paid.ready(d));
    credit::history::generation::lemma_close(d, h);
    assert(paid.visit(0).pre.p =~= seq![Some(false), Some(false)]);
    lemma_attempt(d, paid, no);
    lemma_attempt(d, paid, split);
    lemma_attempt(d, paid, yes);
    let retry = attempt(d, paid, no)->Some_0;
    let mixed = attempt(d, paid, split)->Some_0;
    let release = attempt(d, paid, yes)->Some_0;
    assert(retry.outcome is Retry && release.outcome is Release && mixed.outcome is Divergent);
    let ts = mixed.live.xs[w.warp].group.warp.threads;
    assert(ts[0].pc == 2 && ts[31].pc == 5 && !warp::warp_ready(d.lines, ts));
    assert(mixed.ledger.phase.observed && !retry.ledger.phase.observed);
    assert(release.live.xs[w.warp].group.warp.threads[0].p =~= seq![Some(true), Some(false)]);
    assert(release.live.xs[w.warp].group.round == w.live.xs[w.warp].group.round + 6);
    stale(d, w);
}

/// The bit can pass at a later wrap, but not as a positive report on
/// this same unpaid cut. The attempt has no independent phase input.
proof fn stale(d: Projection, w: Cut)
    requires
        w.ready(d),
        !complete(d, w.history),
{
    hide(funded);
    hide(reached);
    hide(fixed);
    hide(dispatch::coherent);
    hide(spec_step);
    hide(resolve_target);
    hide(resolve_parity);
    hide(wait_layout);
    let v = w.visit(0);
    assert(v.waiting(d));
    lemma_lane(d, w, 0, false);
    lemma_lane(d, w, 0, true);
    let x = reached(d, w.history.take(w.index))->Some_0;
    let late = phase::Phase { generation: d.initial.generation + 3, ..x.phase };
    let bit = resolve_parity(v.pre, v.parity)->Some_0;
    lemma_retry(&d.launch, d.placement, d.lines, v.ctx, v.pre, true, v.target, v.parity, v.pred);
    assert(phase::parity_passes(late, bit) && !phase::waiting_for(late, d.initial.generation, bit));
    assert(phase::poll(&d.launch, d.placement, d.lines, v.ctx, v.pre, late, true) is Some);
    assert(w.test(d, 0, true) is None);
}

} // verus!
