//! A divergent init followed by a label and a converged proxy fence. The
//! second warp can already be at the same PC as the first after its fence.
use super::*;
use crate::encoding::*;
use crate::satisfaction::{self, grouped::realization};
use crate::warp::rounds::words;
use std::sync::Arc;
use tile::binding::*;
use verimath_model::analysis::Cut;
use verimath_model::opspec::{semantics::*, Extent, Storage};

mod elected;
mod structured;

verus! {

spec fn example(l: &CoreLaunch) -> bool {
    let ps = l.params@;
    let ms = l.tensor_maps@;
    let ds = l.shared_regions@;
    &&& l.target_arch == TargetArch::Sm90a && l.entry_name@ == seq![b'k']
    &&& l.grid[0] == (DimExpr::Const { val: 1 }) && l.grid[1] == l.grid[0] && l.grid[2] == l.grid[0]
    &&& l.block[0] == 64 && l.block[1] == 1 && l.block[2] == 1
    &&& ps.len() == 1 && ps[0].param_id == 1 && ps[0].name@ == seq![b'a']
    &&& ps[0].kind == (CoreParamKind::TensorMap { map_id: 7 })
    &&& ms.len() == 1 && ms[0].map_id == 7 && ms[0].buf_id == 0
    &&& ms[0].box_dims@ == seq![4u32] && ms[0].elem_strides@ == seq![1u32]
    &&& ms[0].swizzle == SwizzleKind::Linear
    &&& l.static_smem_bytes == 48 && l.dynamic_smem_bytes == 0 && l.max_smem_limit == 64
    &&& ds.len() == 1 && ds[0].name@ == seq![b'x'] && ds[0].region_id == 9 && ds[0].count == 48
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

spec fn placement() -> Placement {
    Placement { origin: 128, offsets: seq![0nat] }
}

spec fn state(pc: nat) -> ThreadState {
    ThreadState {
        pc,
        r: seq![Some(0int), Some(128int), Some(160int), Some(168int)],
        rd: seq![Some(1024int)],
        ..spec_initial_state_for_counts(0, 0, 4, 1, 0, Map::empty())
    }
}

spec fn line(inst: KernelInst) -> FlatPtxLine {
    FlatPtxLine::Inst { inst }
}

spec fn init() -> FlatPtxLine {
    line(
        KernelInst::MbarrierInit {
            target: MbarTarget::AddrReg { addr: Reg32 { id: 2 } },
            expected_arrivals: 1,
        },
    )
}

spec fn load(coords: Arc<Vec<Reg32>>, id: u32) -> FlatPtxLine {
    line(
        KernelInst::TmaLoadG2S {
            map_id: 7,
            desc_rd: Reg64 { id: 0 },
            dst_smem: Reg32 { id: 1 },
            coords,
            mbar: MbarTarget::AddrReg { addr: Reg32 { id } },
        },
    )
}

spec fn local(pc: nat, round: nat) -> Local {
    let x = start(state(pc));
    Local { group: Group { round, ..x.group }, ..x }
}

spec fn live(x: Local) -> Live {
    Live {
        xs: seq![x, local(4, 9)],
        views: seq![words::start(), words::start()],
        seen: Map::empty(),
    }
}

spec fn window(
    c: ThreadContext,
    q: Requests,
    f: FlatPtxLine,
    next: FlatPtxLine,
    last: FlatPtxLine,
) -> Publication {
    let b = Cta {
        lines: seq![
            FlatPtxLine::Branch { target_label: 6 },
            init(),
            FlatPtxLine::Label { id: 6 },
            f,
            next,
            last,
        ],
        contexts: Seq::new(
            64,
            |t: int|
                ThreadContext {
                    target_arch: TargetArch::Sm90a,
                    coords: ThreadCoords {
                        tid_x: t as u32,
                        lane_id: (t % 32) as u32,
                        ..satisfaction::single_thread_coords()
                    },
                    ..c
                },
        ),
        init: state(0),
        warps: 2,
        work: |_: int, _: Local| None,
    };
    let x = local(0, 10);
    let warp = rounds::WarpState {
        threads: x.group.warp.threads.update(0, state(1)),
        ..x.group.warp
    };
    Publication {
        cta: b,
        choices: q,
        warp: 0,
        lane: 0,
        before: live(Local { group: Group { warp, ..x.group }, ..x }),
        prior: None,
        init: Issued { phase: phase::start(160, 1), post: state(2), delta: None },
        initialized: live(local(2, 11)),
        intervening: seq![0int],
        fence: live(local(3, 12)),
        after: live(local(4, 13)),
    }
}

proof fn placed(l: &CoreLaunch)
    requires
        example(l),
    ensures
        placement::admissible(l, placement()),
        covers(l, placement(), 9, 160) && covers(l, placement(), 9, 168),
        tile::contains(l, placement(), 9, 128, 16),
        layout(l, memory()),
        descriptor(l, memory(), 7) == Some(
            Descriptor { param_id: 1, address: 1024, map: l.tensor_maps@[0] },
        ),
        tile::owns(memory(), 0, Allocation { base: 4096, bytes: 16 }),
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
    assert(placement::sizes(l) =~= seq![48nat]);
    assert(placement::declared_bytes(placement::sizes(l), ds.len()) == 48);
    assert(placement::static_shared(l));
    assert(placement::fits(placement::sizes(l), l.max_smem_limit, placement()));
    placement::lemma_binding(l, placement(), 0);
    assert(layout(l, memory()));
    lemma_lookup(l, memory(), 7, 0, 0);
}

proof fn init_and_participation(
    l: &CoreLaunch,
    c: ThreadContext,
    q: Requests,
    f: FlatPtxLine,
    next: FlatPtxLine,
    last: FlatPtxLine,
)
    requires
        example(l),
    ensures
        ({
            let w = window(c, q, f, next, last);
            &&& initialized(l, placement(), w)
            &&& fixed(w.cta)
        }),
{
    hide(spec_exec_inst);
    hide(placement::binding);
    hide(placement::static_shared);
    hide(descriptor);
    hide(packet::service);
    hide(realization::response);
    hide(grouped::attempt);
    hide(crate::ideal::ideal_transfer);
    let p = placement();
    placed(l);
    let w = window(c, q, f, next, last);
    let b = w.cta;
    assert forall|g: int| 0 <= g < 2 implies rounds::participants(
        #[trigger] grouped::members(b.contexts, g),
    ) by {
        let m = grouped::members(b.contexts, g);
        assert forall|a: int| 0 <= a < 32 implies {
            &&& (#[trigger] m[a]).coords.tid_x == 32 * g + a
            &&& m[a].coords.lane_id == a
        } by {
            assert(m[a] == b.contexts[32 * g + a]);
        }
    }
    assert(fixed(b));
    reveal_with_fuel(spec_find_label_from, 4);
    assert(spec_find_label(b.lines, 6) == Some(2nat));
    assert(spec_state_well_formed(state(1)));
    assert(resolve_target(l, p, state(1), MbarTarget::AddrReg { addr: Reg32 { id: 2 } }) == Some(
        160int,
    ));
    let u = w.before.xs[0].group.warp;
    if producer::arm::waiting(b.lines, u, 0) {
        producer::arm::lemma_waiting(b.lines, u, 0, 1);
        assert(u.threads[1].pc == 0);
    }
    let lifted = producer::lift(l, b, w.before, 0, 0);
    assert(lifted is Some);
    assert(lifted->Some_0.xs[0].group.warp.threads =~= local(2, 11).group.warp.threads);
    assert(w.before.xs.update(0, local(2, 11)) =~= w.initialized.xs);
    assert(initialized(l, p, w));
}

proof fn reached(
    l: &CoreLaunch,
    c: ThreadContext,
    q: Requests,
    f: FlatPtxLine,
    next: FlatPtxLine,
    last: FlatPtxLine,
)
    requires
        example(l),
    ensures
        ({
            let w = window(c, q, f, next, last);
            &&& initialized(l, placement(), w)
            &&& preserves(l, placement(), w, w.initialized, w.intervening, w.fence)
            &&& fixed(w.cta)
        }),
{
    hide(spec_exec_inst);
    hide(placement::binding);
    hide(descriptor);
    hide(packet::service);
    hide(realization::response);
    hide(grouped::attempt);
    hide(crate::ideal::ideal_transfer);
    hide(initialized);
    let p = placement();
    init_and_participation(l, c, q, f, next, last);
    let w = window(c, q, f, next, last);
    let b = w.cta;
    let x = w.initialized.xs[0];
    let y = w.fence.xs[0];
    assert(rounds::ordinary(
        b.lines,
        grouped::members(b.contexts, 0),
        11,
        x.group.warp,
        y.group.warp,
    ));
    lemma_work(b, 0, x, y.group.warp);
    assert(step(b, 0, x) == y);
    assert(words::advance(b.lines, x.group.warp, words::start()) =~= words::start());
    assert(w.initialized.views.update(0, words::start()) =~= w.fence.views);
    assert(w.initialized.xs.update(0, y) =~= w.fence.xs);
    assert(dispatch::apply(l, p, b, q, w.initialized, 0) == Some(w.fence));
    reveal_with_fuel(run::steps, 2);
}

proof fn publication(
    l: &CoreLaunch,
    c: ThreadContext,
    q: Requests,
    next: FlatPtxLine,
    last: FlatPtxLine,
)
    requires
        example(l),
    ensures
        ({
            let w = window(c, q, line(KernelInst::FenceProxyAsyncSharedCta), next, last);
            &&& published(l, placement(), w) && fixed(w.cta)
        }),
{
    hide(initialized);
    hide(preserves);
    hide(fixed);
    hide(packet::service);
    hide(placement::admissible);
    let p = placement();
    let f = line(KernelInst::FenceProxyAsyncSharedCta);
    let w = window(c, q, f, next, last);
    let b = w.cta;
    let z = w.fence;
    placed(l);
    reached(l, c, q, f, next, last);
    assert(crate::warp::warp_ready(b.lines, z.xs[0].group.warp.threads));
    assert(at_work(b, 0, z.xs[0]));
    packet::lemma_control(l, p, b, q, z, 0);
    let y = packet::control(b, z, 0);
    assert(y.xs[0].group.warp.threads =~= w.after.xs[0].group.warp.threads);
    assert(y.xs =~= w.after.xs);
}

spec fn buffer(op: &OpSpec, coords: Arc<Vec<Reg32>>) -> bool {
    &&& coords@ == seq![Reg32 { id: 0 }]
    &&& op.domain.buffers@.len() == 1 && op.domain.buffers@[0].dtype == Storage::F32
    &&& op.domain.buffers@[0].shape@ == seq![Extent::Const { val: 4 }]
}

proof fn fetched(
    op: &OpSpec,
    inp: &InputState,
    l: &CoreLaunch,
    coords: Arc<Vec<Reg32>>,
    id: u32,
    ctx: ThreadContext,
    lines: Seq<FlatPtxLine>,
    pc: nat,
)
    requires
        example(l),
        buffer(op, coords),
        id == 2 || id == 3,
        ctx.target_arch == l.target_arch,
        pc < lines.len() && lines[pc as int] == load(coords, id),
    ensures
        tile::request(op, inp, l, memory(), placement(), lines, ctx, state(pc)) matches Some(t)
            && t.barrier == Some(
            if id == 2 {
                160int
            } else {
                168int
            },
        ),
{
    hide(placement::binding);
    hide(descriptor);
    hide(tile::owns);
    placed(l);
    assert(buffer_shape(op, inp, 0) =~= seq![4int]);
    assert(spec_state_well_formed(state(pc)));
    assert(tile::in_region(l, placement(), 128, 16));
    assert(resolve_target(l, placement(), state(pc), MbarTarget::AddrReg { addr: Reg32 { id } })
        == Some(
        if id == 2 {
            160int
        } else {
            168int
        },
    ));
}

proof fn same_lane(
    op: &OpSpec,
    inp: &InputState,
    l: &CoreLaunch,
    c: ThreadContext,
    q: Requests,
    coords: Arc<Vec<Reg32>>,
)
    requires
        example(l),
        buffer(op, coords),
{
    hide(published);
    hide(dispatch::coherent);
    hide(dispatch::apply);
    hide(placement::admissible);
    hide(resolve_target);
    hide(covers);
    hide(reserved);
    hide(tile::request);
    hide(fixed);
    reveal(available);
    let p = placement();
    let e = Seq::<int>::empty();
    let f = line(KernelInst::FenceProxyAsyncSharedCta);
    let w = window(c, q, f, load(coords, 2), FlatPtxLine::Ret);
    publication(l, c, q, load(coords, 2), FlatPtxLine::Ret);
    lemma_published(l, p, w);
    fetched(op, inp, l, coords, 2, w.cta.contexts[0], w.cta.lines, 4);
    let a = request(op, inp, l, memory(), p, w, e, w.after, 0, 0);
    assert(a is Some);
    lemma_request(op, inp, l, memory(), p, w, e, w.after, 0, 0, a->Some_0);
    assert(w.before.xs[0].group.round == 10 && w.fence.xs[0].group.round == 12);
    // Same register contents and PC, but neither another lane nor another warp synchronizes here.
    assert(request(op, inp, l, memory(), p, w, e, w.after, 0, 31) is None);
    assert(request(op, inp, l, memory(), p, w, e, w.after, 1, 0) is None);
    let other = window(c, q, f, load(coords, 3), FlatPtxLine::Ret);
    publication(l, c, q, load(coords, 3), FlatPtxLine::Ret);
    lemma_published(l, p, other);
    fetched(op, inp, l, coords, 3, other.cta.contexts[0], other.cta.lines, 4);
    assert(available(l, p, other, e, other.after, 0, 0));
    assert(request(op, inp, l, memory(), p, other, e, other.after, 0, 0) is None);
}

proof fn handoff(
    op: &OpSpec,
    inp: &InputState,
    l: &CoreLaunch,
    c: ThreadContext,
    q: Requests,
    coords: Arc<Vec<Reg32>>,
)
    requires
        example(l),
        buffer(op, coords),
{
    hide(published);
    hide(fixed);
    hide(tile::request);
    hide(placement::admissible);
    hide(resolve_target);
    hide(covers);
    hide(dispatch::coherent);
    hide(packet::service);
    hide(realization::response);
    hide(grouped::attempt);
    reveal(available);
    let p = placement();
    let bar = line(KernelInst::BarSync);
    let w = window(c, q, line(KernelInst::FenceProxyAsyncSharedCta), bar, load(coords, 2));
    let b = w.cta;
    let z = w.after;
    publication(l, c, q, bar, load(coords, 2));
    lemma_published(l, p, w);
    let one = dispatch::apply(l, p, b, q, z, 1);
    lemma_arrival(b, 1, z.xs[1]);
    assert(one is Some);
    let x = one->Some_0;
    lemma_waiting(b, x.xs, 1, 0, 0);
    assert(!available(l, p, w, seq![1int], x, 1, 31));
    lemma_arrival(b, 0, x.xs[0]);
    let two = dispatch::apply(l, p, b, q, x, 0);
    assert(two is Some);
    let y = two->Some_0;
    assert(released(b, y.xs, 0, 4));
    assert(y.xs[1].group.warp.threads[31] == state(5));
    let s = seq![1int, 0int];
    reveal_with_fuel(run::steps, 3);
    assert(preserves(l, p, w, z, s, y));
    fetched(op, inp, l, coords, 2, b.contexts[63], b.lines, 5);
    let t = request(op, inp, l, memory(), p, w, s, y, 1, 31);
    assert(t is Some);
    lemma_request(op, inp, l, memory(), p, w, s, y, 1, 31, t->Some_0);
    let producer = lemma_handoff(l, p, w, s, y, 1, 31, 0);
    let consumer = lemma_handoff(l, p, w, s, y, 1, 31, 1);
    assert(producer == 1 && consumer == 0);
}

proof fn missing(
    op: &OpSpec,
    inp: &InputState,
    l: &CoreLaunch,
    c: ThreadContext,
    q: Requests,
    coords: Arc<Vec<Reg32>>,
)
    requires
        example(l),
        buffer(op, coords),
{
    hide(tile::request);
    hide(initialized);
    hide(preserves);
    hide(packet::service);
    reveal(available);
    let p = placement();
    let next = load(coords, 2);
    let ret = FlatPtxLine::Ret;
    reached(l, c, q, ret, next, ret);
    let stopped = window(c, q, ret, next, ret);
    if published(l, p, stopped) {
        packet::frame::lemma_selection(l, p, stopped.cta, q, stopped.fence, 0, stopped.after);
        assert(false);
    }
    let wrong = line(KernelInst::FenceMbarrierInitReleaseCluster);
    reached(l, c, q, wrong, next, ret);
    assert(!published(l, p, window(c, q, wrong, next, ret)));
    reached(l, c, q, next, ret, ret);
    let omitted = window(c, q, next, ret, ret);
    fetched(op, inp, l, coords, 2, omitted.cta.contexts[0], omitted.cta.lines, 3);
    assert(!published(l, p, omitted));
    assert(request(op, inp, l, memory(), p, omitted, Seq::empty(), omitted.fence, 0, 0) is None);
}

proof fn stale(l: &CoreLaunch, c: ThreadContext, q: Requests)
    requires
        example(l),
{
    hide(fixed);
    hide(packet::service);
    hide(dispatch::apply);
    hide(placement::binding);
    let p = placement();
    let f = line(KernelInst::FenceProxyAsyncSharedCta);
    let w = window(c, q, f, init(), f);
    publication(l, c, q, init(), f);
    lemma_published(l, p, w);
    assert(!published(l, p, Publication { lane: 31, ..w }));
    assert(!published(l, p, Publication { prior: Some(w.init.phase), ..w }));
    placed(l);
    let z = w.after;
    assert(issue::issue(l, p, w.cta.lines, state(4), None) == Some(
        Issued { post: state(5), ..w.init },
    ));
    frame::lemma_reinit(l, p, w.cta, q, z, 0, 0);
    reveal_with_fuel(run::steps, 2);
    assert(run::steps(l, p, w.cta, q, run::empty(z), seq![0int]) is None);
    let event = Access {
        generation: 0,
        reads: Set::empty(),
        writes: map![166int => (0u16, Cut::point(0real))],
    };
    let alias = z.seen.insert((1int, 8nat), event);
    assert(alias[(1int, 8nat)].writes.dom().contains(166));
    assert(!reserved(alias, 160));
}

} // verus!
