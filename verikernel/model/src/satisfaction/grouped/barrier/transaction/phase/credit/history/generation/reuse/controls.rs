//! Three successive arrive/wait pairs in one lowered body. The successful
//! thread post at each wait is the prestate of the next arrival.
use super::*;

verus! {

spec fn target() -> MbarTarget {
    MbarTarget::StaticRegion { region_id: 91 }
}

spec fn wait(bit: u32) -> KernelInst {
    KernelInst::MbarrierWaitParity {
        target: target(),
        parity: ParityOperand::Imm { val: bit },
        pred: Pred { id: 0 },
    }
}

spec fn arrive() -> KernelInst {
    KernelInst::MbarrierArrive { target: target() }
}

spec fn init_op() -> KernelInst {
    KernelInst::MbarrierInit { target: target(), expected_arrivals: 1 }
}

proof fn lowered() -> (lines: Seq<FlatPtxLine>)
    ensures
        lines[0] == (FlatPtxLine::Inst { inst: init_op() }),
        lines[1] == (FlatPtxLine::Inst { inst: arrive() }) && wait_layout(lines, 2),
        lines[3] == (FlatPtxLine::Inst { inst: wait(0) }),
        lines[5] == (FlatPtxLine::Inst { inst: arrive() }) && wait_layout(lines, 6),
        lines[7] == (FlatPtxLine::Inst { inst: wait(1) }),
        lines[9] == (FlatPtxLine::Inst { inst: arrive() }) && wait_layout(lines, 10),
        lines[11] == (FlatPtxLine::Inst { inst: wait(0) }),
        lines.len() == 14 && lines[13] is Ret,
{
    let init = FlatPtxLine::Inst { inst: init_op() };
    let arrival = FlatPtxLine::Inst { inst: arrive() };
    let a = seq![KernelStmt::Inst { site_id: 2, inst: wait(0) }];
    let b = seq![KernelStmt::Inst { site_id: 4, inst: wait(1) }];
    let c = seq![KernelStmt::Inst { site_id: 6, inst: wait(0) }];
    let first = seq![init, arrival];
    let second = first + spec_lower_body(a, 1) + seq![arrival];
    let third = second + spec_lower_body(b, 2) + seq![arrival];
    let ret = seq![FlatPtxLine::Ret];
    let lines = third + spec_lower_body(c, 3) + ret;
    reveal_with_fuel(spec_lower_body, 2);
    assert(spec_labels_unique(lines));
    assert(lines =~= first + spec_lower_body(a, 1) + lines.skip(5));
    assert(lines =~= second + spec_lower_body(b, 2) + lines.skip(9));
    lemma_lowered_wait(first, a, lines.skip(5), 1);
    lemma_lowered_wait(second, b, lines.skip(9), 2);
    lemma_lowered_wait(third, c, ret, 3);
    lines
}

proof fn once(g: Projection, ctx: ThreadContext, s: ThreadState, bit: u32) -> (v: Visit)
    requires
        g.initial == (Phase { generation: g.initial.generation, ..start(80, 1) }),
        bit == g.initial.generation % 2,
        ctx.target_arch == g.launch.target_arch,
        placement::binding(&g.launch, g.placement, 91) == Some(SharedRange { base: 80, bytes: 23 }),
        spec_state_well_formed(s) && s.p.len() == 1,
        g.lines[s.pc as int] == (FlatPtxLine::Inst { inst: arrive() }),
        wait_layout(g.lines, s.pc + 1),
        g.lines[s.pc as int + 2] == (FlatPtxLine::Inst { inst: wait(bit) }),
    ensures
        v.pre == spec_with_pc(s, s.pc + 1),
        v.history == seq![Step::Arrive(s, v.pre)],
        v.pred.id == 0 && v.ctx == ctx && v.parity == (ParityOperand::Imm { val: bit }),
        linked(g, v, at(g, 1).initial),
{
    hide(poll);
    hide(placement::binding);
    let pre = spec_with_pc(s, s.pc + 1);
    let h = seq![Step::Arrive(s, pre)];
    let v = Visit {
        history: h,
        ctx,
        pre,
        target: target(),
        parity: ParityOperand::Imm { val: bit },
        pred: Pred { id: 0 },
    };
    assert(v.waiting(g));
    assert(h.drop_last() =~= Seq::<Step>::empty());
    assert(reached(g, Seq::empty()) is Some);
    assert(reached(g, h) is Some);
    reveal_with_fuel(suffix, 2);
    assert(complete(g, h));
    assert(h.take(1) =~= h);
    lemma_wait(g, v, 1);
    v
}

proof fn wrap(g: Projection, a: Visit, b: Visit, c: Visit)
    requires
        g.initial == start(80, 1),
        inputs(g, seq![a, b, c]),
{
    hide(replay);
    hide(paid);
    hide(source);
    hide(funded);
    hide(suffix);
    hide(poll);
    hide(wait_layout);
    hide(resolve_target);
    hide(resolve_parity);
    hide(spec_state_well_formed);
    let visits = seq![a, b, c];
    lemma_chain(g, visits);
    assert(linked(g, visits[0], at(g, 1).initial));
    assert(linked(at(g, 2), visits[2], at(g, 3).initial));
    let third = at(g, 2);
    let h = c.history;
    lemma_take(third, h, 0);
    let x = lemma_wait(third, c, 0);
    assert(poll(&g.launch, g.placement, g.lines, c.ctx, c.pre, x.phase, true) is None);
    assert(poll(&g.launch, g.placement, g.lines, c.ctx, c.pre, x.phase, false) == Some(
        (x.phase, spec_set_p(c.pre, c.pred.id, false)),
    ));
    assert(h.take(h.len() as int) =~= h);
    let y = lemma_wait(third, c, h.len() as int);
    assert(!y.phase.observed);
    assert(poll(&g.launch, g.placement, g.lines, c.ctx, c.pre, y.phase, false) == Some(
        (y.phase, spec_set_p(c.pre, c.pred.id, false)),
    ));
    let old_bit = resolve_parity(a.pre, a.parity)->Some_0;
    assert(!a.waiting(at(g, 1)));
    assert(!waiting_for(y.phase, 0, old_bit) && waiting_for(y.phase, 2, old_bit));
    // The stale source really can pass the raw test. It is not evidence
    // that the payload of visit zero still belongs to this consumer.
    lemma_poll(
        &g.launch,
        g.placement,
        g.lines,
        a.ctx,
        a.pre,
        y.phase,
        2,
        true,
        a.target,
        a.parity,
        a.pred,
    );
    assert(poll(&g.launch, g.placement, g.lines, a.ctx, a.pre, y.phase, true) is Some);
}

proof fn three_visits(l: &CoreLaunch, op: &OpSpec, inp: &InputState, ctx: ThreadContext)
    requires
        example(l, 23),
        ctx.target_arch == l.target_arch,
{
    hide(replay);
    hide(poll);
    hide(placement::binding);
    hide(complete);
    hide(source);
    hide(paid);
    let p = placed(l, 23);
    let lines = lowered();
    let s = spec_initial_state_for_counts(1, 0, 0, 0, 0, Map::empty());
    let init = issue::issue(l, p, lines, s, None);
    assert(init == Some(
        issue::Issued { phase: start(80, 1), post: spec_with_pc(s, 1), delta: None },
    ));
    let g = Projection {
        launch: *l,
        op: *op,
        inp: *inp,
        placement: p,
        lines,
        binding: Binding { origin: 0, offsets: Seq::empty(), buffers: Map::empty() },
        initial: init->Some_0.phase,
    };
    let a = once(g, ctx, init->Some_0.post, 0);
    let u = spec_with_pc(spec_set_p(a.pre, 0, true), 5);
    let b = once(at(g, 1), ctx, u, 1);
    let t = spec_with_pc(spec_set_p(b.pre, 0, true), 9);
    let c = once(at(g, 2), ctx, t, 0);
    let visits = seq![a, b, c];
    assert(visits.drop_first() =~= seq![b, c]);
    assert(seq![b, c].drop_first() =~= seq![c]);
    assert(inputs(at(g, 3), seq![c].drop_first()));
    assert(inputs(at(g, 2), seq![c]));
    assert(inputs(at(g, 1), seq![b, c]));
    assert(inputs(g, visits));
    wrap(g, a, b, c);
    lemma_chain(g, visits);
    let x = reached(at(g, 2), c.history)->Some_0;
    let done = poll(l, p, lines, ctx, c.pre, x.phase, true);
    assert(done == Some(
        (Phase { generation: 3, ..start(80, 1) }, spec_with_pc(spec_set_p(c.pre, 0, true), 13)),
    ));
    assert(lines[done->Some_0.1.pc as int] is Ret);
}

// With real load histories, compare two accepted completions, not just
// freshly constructed ticket numbers. At the third cut the new fragment
// is live, yet substituting the first fragment has no successor.
proof fn stale_payment(g: Projection, visits: Seq<Visit>, i: int, j: int, f: Fragment, r: Fragment)
    requires
        valid(g.initial) && g.initial == start(g.initial.address, g.initial.expected),
        inputs(g, visits),
        visits.len() >= 3,
        0 <= i < visits[0].history.len() && visits[0].history[i] == Step::Complete(f),
        0 <= j < visits[2].history.len() && visits[2].history[j] == Step::Complete(r),
        f.ticket.ordinal == r.ticket.ordinal,
{
    hide(replay);
    hide(source);
    hide(paid);
    hide(poll);
    hide(Visit::waiting);
    hide(inputs);
    hide(funded);
    hide(suffix);
    let a = visits[0].history;
    let c = visits[2].history;
    let third = at(g, 2);
    lemma_chain(g, visits);
    lemma_take(g, a, i + 1);
    lemma_take(third, c, j + 1);
    lemma_fragment(g, a, i, f);
    lemma_fragment(third, c, j, r);
    let x = lemma_no_replay(g, visits, 0, 2, j, f);
    assert(f.ticket.generation == 0 && r.ticket.generation == 2);
    assert(f.ticket.generation % 2 == r.ticket.generation % 2 && f.ticket != r.ticket);
    assert(enabled(x, r) && !enabled(x, f));
    assert(c.take(j + 1) =~= c.take(j).push(Step::Complete(r)));
    assert(reached(third, c.take(j).push(Step::Complete(r))) is Some);
    assert(reached(third, c.take(j).push(Step::Complete(f))) is None);
}

} // verus!
