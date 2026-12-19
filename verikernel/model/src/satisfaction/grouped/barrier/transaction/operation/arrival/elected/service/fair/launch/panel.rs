//! Compose the fresh one-warp prefix with the fair service and actual
//! matrix read. Neither successful polling nor a ready reader is a premise.
use super::*;
use matrix::panel::{address, load::issue as read};
use observation::{handoff::matrix, regions};
use run::rendezvous;

verus! {

// Transport only the GPR file required at the second barrier. No arithmetic
// or timer state participates in deriving this single-warp permutation.
proof fn arrive(
    g: Projection,
    e: Entry,
    base: int,
    addr: Reg32,
    dst: [Reg32; 4],
    r: address::Registers,
)
    requires
        e.instructions(g),
        e.copy.join + 4 < g.lines.len(),
        g.lines[e.copy.join as int + 4] == (FlatPtxLine::Inst { inst: KernelInst::BarSync }),
        read::inputs(e.cta(g), e.setup(g)->Some_0.live, e.copy.join + 4, 0, addr, dst, base, r),
    ensures
        ({
            let pre = e.fetch(g);
            let b = e.cta(g);
            let pc = e.copy.join + 4;
            &&& b.init.mem == e.memory && pre.ctx() == b.contexts[e.lane]
            &&& pre.publication.cta == b && pre.publication.choices == e.requests
            &&& pre.publication.prior is None && 0 <= e.lane < 32
            &&& guard(g, pre, e.copy) && (forall|q: Request| #[trigger] prior(pre, q))
            &&& reader::parked(b, pre.live, pre.warp, pc)
            &&& rendezvous::permutation(b.warps, seq![0int])
            &&& read::inputs(b, pre.live, pc, 0, addr, dst, base, r)
        }),
{
    hide(Entry::cta);
    hide(Entry::setup);
    hide(Entry::instructions);
    hide(guard);
    hide(prior);
    hide(read::inputs);
    hide(publication::published);
    hide(dispatch::apply);
    hide(Arm::next);
    lemma_guard(g, e);
    let pre = e.fetch(g);
    let z = e.setup(g)->Some_0.live;
    let b = e.cta(g);
    let pc = e.copy.join + 4;
    assert(pre.ctx() == b.contexts[e.lane]);
    assert(reader::parked(b, pre.live, 0, pc));
    rendezvous::lemma_ascending(1);
    assert(Seq::new(1, |i: int| i) =~= seq![0int]);
    assert forall|i: int| 0 <= i < 32 implies (#[trigger] pre.live.xs[0].group.warp.threads[i]).r
        == z.xs[0].group.warp.threads[i].r by {}
    read::arrival::lemma_inputs(b, z, pre.live, pc, 0, addr, dst, base, r);
}

/// The enclosing execution supplies the complete byte projection, including
/// earlier and pending accesses. Empty CTA logs alone do not imply exclusion.
pub proof fn lemma_read(
    g: Projection,
    e: Entry,
    q: Request,
    feed: spec_fn(nat) -> obs::Action,
    bytes: ByteHistory,
    addr: Reg32,
    dst: [Reg32; 4],
    r: address::Registers,
) -> (out: ((Round, Round, Cut), (nat, Cut, wait::After), matrix::Load))
    requires
        e.instructions(g),
        operands(g, e.fetch(g), e.copy, q),
        obs::legal(g, waiting_cut(g, e.fetch(g), e.copy).visit(0), feed),
        obs::fair(g, waiting_cut(g, e.fetch(g), e.copy).visit(0), feed),
        q.dtype == Storage::Bf16 && 256 <= q.count(),
        input_valid(&g.op, &g.inp),
        readable_buffer(&g.op, q.desc.map.buf_id as int),
        arguments::bound(&g.op, &g.inp, &g.launch, g.binding, e.cta(g).contexts[e.lane], e.memory),
        regions::regions(g, load(e.fetch(g), e.copy), q, bytes),
        e.copy.join + 4 < g.lines.len(),
        g.lines[e.copy.join as int + 4] == (FlatPtxLine::Inst { inst: KernelInst::BarSync }),
        read::inputs(e.cta(g), e.setup(g)->Some_0.live, e.copy.join + 4, 0, addr, dst, q.shared, r),
    ensures
        ({
            let pre = e.fetch(g);
            let a = load(pre, e.copy);
            &&& guard(g, pre, e.copy) && prior(pre, q)
            &&& a.publication == pre.publication && a.publication.prior is None
            &&& a.publication.cta == e.cta(g) && a.publication.choices == e.requests
            &&& synchronized(g, pre, e.copy, q, feed, out.0, out.1)
            &&& read::observed(g, a, q, out.1.1, e.lane, bytes, seq![0int], 0, addr, dst, out.2)
        }),
{
    hide(Entry::cta);
    hide(Entry::setup);
    hide(Entry::instructions);
    hide(guard);
    hide(prior);
    hide(operands);
    hide(obs::legal);
    hide(obs::fair);
    hide(Cut::visit);
    hide(Request::count);
    hide(input_valid);
    hide(readable_buffer);
    hide(arguments::bound);
    hide(regions::regions);
    hide(read::inputs);
    hide(read::observed);
    hide(reader::parked);
    hide(rendezvous::permutation);
    hide(load);
    arrive(g, e, q.shared, addr, dst, r);
    let pre = e.fetch(g);
    reader::lemma_reader(g, pre, e.copy, q, feed, e.lane, bytes, seq![0int], 0, addr, dst, r)
}

} // verus!
