//! Lane zero initializes while its peers branch around the init. After the
//! converged fence another physical branch excludes peers from the load.
use super::*;
use crate::satisfaction::{
    self,
    grouped::{
        self,
        barrier::{self, Cta, Local},
        realization::{
            self,
            dispatch::{self, run},
            packet,
        },
        Group,
    },
};
use crate::warp::rounds::{self, words};
use publication::producer;

verus! {

spec fn binding() -> Binding {
    Binding {
        origin: 1024,
        offsets: seq![0nat],
        buffers: map![0u32 => Allocation { base: 4096, bytes: 16 }],
    }
}

spec fn place() -> Placement {
    Placement { origin: 128, offsets: seq![0nat] }
}

spec fn inst(inst: KernelInst) -> FlatPtxLine {
    FlatPtxLine::Inst { inst }
}

spec fn program(coords: Arc<Vec<Reg32>>) -> Seq<FlatPtxLine> {
    seq![
        inst(KernelInst::LoadParamTensorMap { dst_rd: Reg64 { id: 0 }, param_id: 0 }),
        FlatPtxLine::BranchIf { pred: pred(), negated: false, target_label: 4 },
        FlatPtxLine::Label { id: 2 },
        FlatPtxLine::Branch { target_label: 6 },
        FlatPtxLine::Label { id: 4 },
        inst(KernelInst::MbarrierInit { target: target(), expected_arrivals: 1 }),
        FlatPtxLine::Label { id: 6 },
        inst(KernelInst::FenceProxyAsyncSharedCta),
        FlatPtxLine::BranchIf { pred: pred(), negated: true, target_label: 14 },
        inst(
            KernelInst::TmaLoadG2S {
                map_id: 7,
                desc_rd: Reg64 { id: 0 },
                dst_smem: Reg32 { id: 1 },
                coords,
                mbar: target(),
            },
        ),
        inst(KernelInst::MbarrierArriveExpectTx { target: target(), tx_bytes: 16 }),
        FlatPtxLine::Label { id: 11 },
        inst(KernelInst::MbarrierWaitParity { target: target(), parity: parity(), pred: pred() }),
        FlatPtxLine::BranchIf { pred: pred(), negated: true, target_label: 11 },
        FlatPtxLine::Label { id: 14 },
        FlatPtxLine::BranchIf { pred: pred(), negated: true, target_label: 11 },
        FlatPtxLine::Ret,
    ]
}

pub(super) open spec fn state(pc: nat, leader: bool) -> ThreadState {
    ThreadState {
        pc,
        p: seq![Some(leader)],
        r: seq![Some(4294967295int), Some(128int), Some(144int), Some(0int)],
        rd: seq![Some(1024int)],
        ..spec_initial_state_for_counts(1, 0, 4, 1, 0, source())
    }
}

spec fn cta(coords: Arc<Vec<Reg32>>) -> Cta {
    Cta {
        lines: program(coords),
        contexts: Seq::new(
            32,
            |t: int|
                ThreadContext {
                    target_arch: TargetArch::Sm90a,
                    coords: ThreadCoords {
                        tid_x: t as u32,
                        lane_id: t as u32,
                        ..satisfaction::single_thread_coords()
                    },
                    params_u32: Map::empty(),
                    params_u64: Map::empty(),
                    scalar_choices: |_: nat| 0int,
                },
        ),
        init: spec_initial_state_for_counts(1, 0, 4, 1, 0, source()),
        warps: 1,
        work: |_: int, _: Local| None,
    }
}

pub(super) open spec fn live(leader: nat, peers: nat, round: nat) -> Live {
    let x = barrier::start(state(peers, false));
    let warp = rounds::WarpState {
        threads: x.group.warp.threads.update(0, state(leader, true)),
        ..x.group.warp
    };
    Live {
        xs: seq![Local { group: Group { round, warp, ..x.group }, ..x }],
        views: seq![words::start()],
        seen: Map::empty(),
    }
}

spec fn window(coords: Arc<Vec<Reg32>>) -> Publication {
    Publication {
        cta: cta(coords),
        choices: |_: (int, nat)| Seq::empty(),
        warp: 0,
        lane: 0,
        before: live(5, 3, 3),
        prior: None,
        init: phase::issue::Issued {
            phase: phase::start(144, 1),
            post: state(6, true),
            delta: None,
        },
        initialized: live(6, 6, 4),
        intervening: seq![0int],
        fence: live(7, 7, 5),
        after: live(8, 8, 6),
    }
}

proof fn placed(l: &CoreLaunch)
    requires
        declarations(l),
    ensures
        placement::admissible(l, place()),
        covers(l, place(), 9, 144),
        tile::contains(l, place(), 9, 128, 16),
        binding::descriptor(l, binding(), 7) == Some(box_at_edge(l).desc),
        tile::owns(binding(), 0, box_at_edge(l).allocation),
{
    reveal_with_fuel(spec_find_param_rec, 2);
    reveal_with_fuel(placement::declared_bytes, 2);
    let ds = l.shared_regions@;
    let name = ds[0].name@;
    assert(satisfaction::kernel_symbol(name));
    assert(name[0] != l.entry_name@[0]);
    assert forall|k: int| 0 <= k < l.params@.len() implies (#[trigger] l.params@[k]).name@
        != name by {
        assert(k == 0 && l.params@[k].name@[0] != name[0]);
    }
    assert(placement::sizes(l) =~= seq![24nat]);
    assert(placement::declared_bytes(placement::sizes(l), ds.len()) == 24);
    assert(placement::static_shared(l));
    assert(placement::fits(placement::sizes(l), l.max_smem_limit, place()));
    placement::lemma_binding(l, place(), 0);
    assert(binding::layout(l, binding()));
    binding::lemma_lookup(l, binding(), 7, 0, 0);
}

proof fn labels(coords: Arc<Vec<Reg32>>)
    ensures
        ({
            let ls = program(coords);
            &&& spec_find_label(ls, 4) == Some(4nat) && spec_find_label(ls, 6) == Some(6nat)
            &&& spec_find_label(ls, 14) == Some(14nat) && wait_layout(ls, 11)
            &&& spec_find_label(ls, 11) == Some(11nat)
        }),
{
    reveal_with_fuel(spec_find_label_from, 16);
}

// Starting with the election predicate and the four GPRs, derive the
// descriptor register and both PCs at the divergent cut.
proof fn entry(l: &CoreLaunch, coords: Arc<Vec<Reg32>>, lane: int)
    requires
        declarations(l),
        0 <= lane < 32,
    ensures
        ({
            let w = window(coords);
            let t = w.before.xs[0].group.warp.threads[lane];
            &&& spec_state_well_formed(t)
            &&& t == if lane == 0 {
                state(5, true)
            } else {
                state(3, false)
            }
        }),
{
    hide(spec_exec_inst);
    hide(binding::descriptor);
    hide(placement::binding);
    placed(l);
    labels(coords);
    let b = cta(coords);
    let c = b.contexts[lane];
    let s = ThreadState { rd: spec_uninit_ints(1), ..state(0, lane == 0) };
    lemma_int_range(4096, 4112);
    assert(spec_state_well_formed(s));
    let t = binding::lemma_load_param(
        l,
        binding(),
        b.lines,
        c,
        s,
        Reg64 { id: 0 },
        box_at_edge(l).desc,
    );
    assert(t.rd =~= state(1, lane == 0).rd);
    let u = state(
        if lane == 0 {
            4
        } else {
            2
        },
        lane == 0,
    );
    assert(spec_step(b.lines, c, t) == StepOutcome::Next(u));
    assert(spec_step(b.lines, c, u) == StepOutcome::Next(
        window(coords).before.xs[0].group.warp.threads[lane],
    ));
}

proof fn initialize(l: &CoreLaunch, coords: Arc<Vec<Reg32>>)
    requires
        declarations(l),
    ensures
        publication::initialized(l, place(), window(coords)),
        barrier::fixed(cta(coords)),
{
    hide(spec_exec_inst);
    hide(placement::binding);
    hide(binding::descriptor);
    placed(l);
    labels(coords);
    let w = window(coords);
    let b = w.cta;
    let m = grouped::members(b.contexts, 0);
    assert forall|a: int| 0 <= a < 32 implies (#[trigger] m[a]).coords.tid_x == a
        && m[a].coords.lane_id == a by {
        assert(m[a] == b.contexts[a]);
    }
    assert(rounds::participants(m));
    assert(barrier::fixed(b));
    let u = w.before.xs[0].group.warp;
    let v = w.initialized.xs[0].group.warp;
    assert forall|a: int| 0 <= a < 32 implies {
        let s = #[trigger] u.threads[a];
        &&& spec_state_well_formed(s)
        &&& a != 0 ==> spec_step(b.lines, b.contexts[a], s) == StepOutcome::Next(v.threads[a])
    } by {
        entry(l, coords, a);
    }
    assert(resolve_target(l, place(), u.threads[0], target()) == Some(144int));
    if producer::arm::waiting(b.lines, u, 0) {
        producer::arm::lemma_waiting(b.lines, u, 0, 1);
        assert(u.threads[1].pc == 3);
    }
    let lifted = producer::lift(l, b, w.before, 0, 0);
    assert(lifted is Some);
    assert(lifted->Some_0.xs[0].group.warp.threads =~= v.threads);
    assert(w.before.xs.update(0, w.initialized.xs[0]) =~= w.initialized.xs);
}

// The label before the fence and the branch after it are ordinary rounds.
proof fn ordinary(l: &CoreLaunch, coords: Arc<Vec<Reg32>>, branch: bool)
    requires
        declarations(l),
        barrier::fixed(cta(coords)),
    ensures
        ({
            let w = window(coords);
            let z = if branch {
                w.after
            } else {
                w.initialized
            };
            let y = if branch {
                live(9, 14, 7)
            } else {
                w.fence
            };
            &&& publication::preserves(l, place(), w, z, seq![0int], y)
        }),
{
    hide(spec_exec_inst);
    hide(crate::ideal::ideal_transfer);
    hide(realization::response);
    hide(packet::service);
    hide(grouped::attempt);
    hide(binding::descriptor);
    hide(placement::binding);
    labels(coords);
    let w = window(coords);
    let b = w.cta;
    let z = if branch {
        w.after
    } else {
        w.initialized
    };
    let y = if branch {
        live(9, 14, 7)
    } else {
        w.fence
    };
    let x = z.xs[0];
    let t = y.xs[0];
    let u = x.group.warp;
    assert(rounds::ordinary(
        b.lines,
        grouped::members(b.contexts, 0),
        x.group.round,
        u,
        t.group.warp,
    ));
    barrier::lemma_work(b, 0, x, t.group.warp);
    assert(barrier::step(b, 0, x) == t);
    assert(words::advance(b.lines, u, words::start()) =~= words::start());
    assert(z.views.update(0, words::start()) =~= y.views);
    assert(z.xs.update(0, t) =~= y.xs);
    assert(dispatch::apply(l, place(), b, w.choices, z, 0) == Some(y));
    reveal_with_fuel(run::steps, 2);
}

proof fn publish(l: &CoreLaunch, coords: Arc<Vec<Reg32>>)
    requires
        declarations(l),
    ensures
        publication::available(l, place(), window(coords), seq![0int], live(9, 14, 7), 0, 0),
{
    hide(publication::initialized);
    hide(publication::preserves);
    hide(barrier::fixed);
    hide(packet::service);
    hide(placement::admissible);
    hide(binding::descriptor);
    reveal(publication::available);
    let w = window(coords);
    let b = w.cta;
    let z = w.fence;
    placed(l);
    initialize(l, coords);
    ordinary(l, coords, false);
    assert(crate::warp::warp_ready(b.lines, z.xs[0].group.warp.threads));
    assert(barrier::at_work(b, 0, z.xs[0]));
    packet::lemma_control(l, place(), b, w.choices, z, 0);
    let y = packet::control(b, z, 0);
    assert(y.xs[0].group.warp.threads =~= w.after.xs[0].group.warp.threads);
    assert(y.xs =~= w.after.xs);
    assert(publication::published(l, place(), w));
    ordinary(l, coords, true);
}

pub(super) proof fn published_load(
    op: &OpSpec,
    inp: &InputState,
    l: &CoreLaunch,
    coords: Arc<Vec<Reg32>>,
) -> (r: (Projection, Fetch, Request))
    requires
        declarations(l),
        readable(op),
        coords@ == seq![Reg32 { id: 0 }],
    ensures
        issued_at(r.0, r.1, r.2),
        r.0.op == *op,
        r.0.inp == *inp,
        r.0.launch == *l,
{
    hide(placement::binding);
    hide(binding::descriptor);
    hide(tile::owns);
    hide(wait_layout);
    placed(l);
    labels(coords);
    publish(l, coords);
    let w = window(coords);
    let g = Projection {
        op: *op,
        inp: *inp,
        launch: *l,
        binding: binding(),
        placement: place(),
        lines: w.cta.lines,
        initial: w.init.phase,
    };
    let a = Fetch { publication: w, prefix: seq![0int], live: live(9, 14, 7), warp: 0, lane: 0 };
    let q = box_at_edge(l);
    let t = a.thread();
    lemma_int_range(4096, 4112);
    assert(t == state(9, true) && spec_state_well_formed(t));
    assert(buffer_shape(op, inp, 0) =~= seq![4int]);
    let c = q.cols();
    let r = q.rows();
    let width = q.width();
    assert(c == 4 && r == 1 && width == 4);
    assert(r * c * width == 16 && c * width == 16) by (nonlinear_arith)
        requires
            c == 4,
            r == 1,
            width == 4,
    ;
    assert(q.pitch() == c && q.height() == r);
    assert(q.desc.map.elem_strides@[0] == 1);
    assert(q.bytes() == 16);
    assert(q.supported());
    assert(payload::permitted(op, q));
    assert(tile::in_region(l, place(), 128, 16));
    assert(resolve_target(l, place(), t, target()) == Some(144int));
    assert(tile::request(op, inp, l, binding(), place(), g.lines, a.ctx(), t) == Some(q));
    assert(a.request(g) == Some(q));
    (g, a, q)
}

// At the load, peers take label 14. At the arrival they retain a
// false predicate and take the back edge to 11. After a successful
// test the same branch falls through to Ret for all lanes.
pub(super) open spec fn peer_path(g: Projection, a: Fetch) -> bool {
    &&& a.live == live(9, 14, 7)
    &&& g.lines[14] == (FlatPtxLine::Label { id: 14 })
    &&& g.lines[15] == (FlatPtxLine::BranchIf { pred: pred(), negated: true, target_label: 11 })
    &&& g.lines[16] == FlatPtxLine::Ret
    &&& spec_find_label(g.lines, 11) == Some(11nat)
}

pub(super) proof fn dispatch(g: Projection, a: Fetch, q: Request) -> (r: producer::Round)
    requires
        issued_at(g, a, q),
    ensures
        ({
            let h = seq![a.step(), arrival::step(a)];
            &&& producer::produce(g, a.publication.cta, live(10, 15, 8), 0, 0, seq![a.step()])
                == Some(r)
            &&& r.live == live(11, 11, 9) && r.step == arrival::step(a)
            &&& funded(g, h) && reached(g, h) == Some(r.ledger) && !complete(g, h)
            &&& reached(g, seq![a.step()]) matches Some(first) && r.ledger == (Ledger {
                phase: phase::Phase { pending: 0, debt: 16, ..g.initial },
                ..first
            })
        }),
{
    hide(publication::request);
    hide(spec_exec_inst);
    hide(tile::request);
    hide(placement::binding);
    hide(payload::permitted);
    hide(history::replay);
    hide(suffix);
    hide(wait_layout);
    hide(barrier::fixed);
    hide(producer::produce);
    hide(credit::outstanding);
    let b = a.publication.cta;
    let s = spec_with_pc(a.thread(), 10);
    assert(resolve_target(&g.launch, g.placement, s, target()) == Some(144int));
    assert(phase::arrival(&g.launch, g.placement, s, g.lines[10]->Inst_inst, 144) == Some(
        phase::Change::Arrive(16),
    ));
    lemma_int_range(4096, 4112);
    assert(spec_state_well_formed(state(14, false)) && spec_state_well_formed(state(15, false)));
    let u = a.live.xs[0].group.warp;
    // The skipped interval crosses a label and a parity test. These
    // peers must still execute their old edges, not wait at label 14.
    if producer::arm::waiting(b.lines, u, 0) {
        producer::arm::lemma_waiting(b.lines, u, 0, 1);
        assert(u.threads[1].pc == 14);
        assert(producer::arm::elected(b.lines[12]));
        assert(false);
    }
    assert(producer::peers(b, a.live, 0, 0));
    let r = producer::lemma_first(g, a.publication, a.prefix, a.live, 0, 0, q);
    producer::lemma_produce(g, b, a.live, 0, 0, Seq::empty(), r);
    assert(r.live.xs[0].group.warp.threads =~= live(10, 15, 8).xs[0].group.warp.threads);
    assert(r.live.xs =~= live(10, 15, 8).xs);
    assert(r.live == live(10, 15, 8));
    let v = r.live.xs[0].group.warp;
    if producer::arm::waiting(b.lines, v, 0) {
        producer::arm::lemma_waiting(b.lines, v, 0, 1);
        assert(v.threads[1].pc == 15);
    }
    assert(producer::peers(b, r.live, 0, 0));
    // A peer that already reached Ret cannot supply the second edge.
    let stopped = live(10, 16, 8);
    assert(stopped.xs[0].group.warp.threads[1].pc == 16);
    assert(!producer::peers(b, stopped, 0, 0));
    let (first, next) = arrival::lemma_dispatch(g, a, q);
    assert(first == r);
    assert(reached(g, seq![a.step()]) == Some(first.ledger));
    producer::lemma_produce(g, b, r.live, 0, 0, seq![a.step()], next);
    assert(next.live.xs[0].group.warp.threads =~= live(11, 11, 9).xs[0].group.warp.threads);
    assert(next.live.xs =~= live(11, 11, 9).xs);
    next
}

} // verus!
