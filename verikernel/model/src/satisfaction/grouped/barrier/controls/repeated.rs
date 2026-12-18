//! Same barrier PC on a real backward branch, with work on each lap.
//! In the scalar control, comparing tid.x instead of zero makes warp 1
//! return one iteration early.
use super::*;
use crate::launch::CmpOp;

verus! {

spec fn program(split: bool) -> Seq<FlatPtxLine> {
    let r = Reg32 { id: 0 };
    let p = Pred { id: 0 };
    let first = if split {
        KernelInst::ReadSpecial { dst_r: r, reg: SpecialReg::TidX }
    } else {
        KernelInst::MovU32 { dst_r: r, src_u32: U32Operand::Imm { val: 0 } }
    };
    seq![
        FlatPtxLine::Inst { inst: first },
        FlatPtxLine::Label { id: 1 },
        FlatPtxLine::Inst { inst: KernelInst::BarSync },
        FlatPtxLine::Inst {
            inst: KernelInst::SetpU32 {
                dst_p: p,
                op: CmpOp::Lt,
                lhs_r: r,
                rhs_u32: U32Operand::Imm { val: 32 },
            },
        },
        FlatPtxLine::Inst {
            inst: if split {
                KernelInst::MovU32 { dst_r: r, src_u32: U32Operand::Imm { val: 32 } }
            } else {
                KernelInst::SmemBase { dst_r: r, region_id: 0 }
            },
        },
        FlatPtxLine::BranchIf { pred: p, negated: false, target_label: 1 },
        FlatPtxLine::Ret,
    ]
}

spec fn rounds_to_ret(split: bool, g: int) -> nat {
    if split && g == 1 {
        6
    } else {
        11
    }
}

spec fn lane(split: bool, g: int, i: int, l: int) -> ThreadState {
    let init = spec_initial_state_for_counts(1, 0, 1, 0, 0, Map::empty());
    let first = if split {
        32 * g + l
    } else {
        0int
    };
    let r = if i == 0 {
        init
    } else {
        spec_set_r(
            init,
            0,
            if i < 5 {
                first
            } else {
                32int
            },
        )
    };
    let s = if i < 4 {
        r
    } else {
        spec_set_p(r, 0, i < 9 && first < 32)
    };
    let pc = if i >= 6 && rounds_to_ret(split, g) == 11 {
        i - 5
    } else {
        i
    };
    spec_with_pc(s, pc as nat)
}

spec fn view(split: bool, g: int, i: int) -> Local {
    let warp = WarpState {
        threads: Seq::new(32, |l: int| lane(split, g, i, l)),
        ideals: Seq::new(32, |_: int| empty_ideal()),
        traces: Seq::new(32, |_: int| Seq::empty()),
    };
    Local {
        group: Group { round: i as nat, warp, status: Status::Ready },
        visits: if i < 3 {
            seq![]
        } else if i < 8 {
            seq![2nat]
        } else {
            seq![2nat, 2nat]
        },
    }
}

spec fn path(split: bool, g: int) -> Seq<Local> {
    Seq::new(rounds_to_ret(split, g) + 1, |i: int| view(split, g, i))
}

// On the balanced path, supply a local base of 32 on each iteration.
// The two calls have the same PC but different rounds and visit histories.
spec fn block(base: ThreadContext, split: bool) -> Cta {
    let b = example(base, program(split));
    if split {
        b
    } else {
        Cta {
            work: |g: int, x: Local|
                {
                    if x == view(false, g, 4) {
                        Some(view(false, g, 5).group.warp)
                    } else if x == view(false, g, 9) {
                        Some(view(false, g, 10).group.warp)
                    } else {
                        None
                    }
                },
            ..b
        }
    }
}

proof fn scalar_fetch(base: ThreadContext, split: bool, g: int, i: int, l: int)
    requires
        0 <= g < 2,
        0 <= i < rounds_to_ret(split, g),
        i != 2 && i != 7,
        split || (i != 4 && i != 9),
        0 <= l < 32,
    ensures
        ({
            let lines = program(split);
            let c = members(example(base, lines).contexts, g)[l];
            let s = lane(split, g, i, l);
            &&& spec_step(lines, c, s) == StepOutcome::Next(lane(split, g, i + 1, l))
            &&& ideal_step(lines, c, s, empty_ideal()) == Some(empty_ideal())
            &&& spec_step_mem_event(lines, c, s, i as nat) is None
        }),
{
    let lines = program(split);
    let c = members(example(base, lines).contexts, g)[l];
    let s = lane(split, g, i, l);
    let t = lane(split, g, i + 1, l);
    assert(c.coords.tid_x == g * 32 + l);
    if i == 0 {
        assert(s.pc == 0);
    } else if i == 1 || i == 6 {
        assert(s.pc == 1);
    } else if i == 3 || i == 8 {
        assert(s.pc == 3);
        assert(spec_set_p(s, 0, i == 3 && !(split && g == 1)).p =~= t.p);
    } else if i == 4 || i == 9 {
        assert(s.pc == 4);
        assert(spec_set_r(s, 0, 32).r =~= t.r);
    } else {
        assert(s.pc == 5);
        reveal_with_fuel(spec_find_label_from, 2);
        assert(spec_find_label(lines, 1) == Some(1nat));
    }
}

proof fn trace(base: ThreadContext, split: bool, g: int)
    requires
        0 <= g < 2,
    ensures
        executable(block(base, split), g, path(split, g)),
{
    hide(attempt);
    hide(spec_exec_inst);
    hide(ideal_step);
    hide(spec_step_mem_event);
    let b = block(base, split);
    let c = members(b.contexts, g);
    geometry(base, program(split));
    let p = path(split, g);
    assert(p[0].group.warp.threads =~= start(b.init).group.warp.threads);
    assert(p[0].group.warp.ideals =~= start(b.init).group.warp.ideals);
    assert(p[0].group.warp.traces =~= start(b.init).group.warp.traces);
    assert(p[0] == start(b.init));
    assert forall|i: int| 0 <= i && i + 1 < p.len() implies #[trigger] step(b, g, p[i]) == p[i
        + 1] by {
        let x = p[i];
        let y = p[i + 1];
        if i == 2 || i == 7 {
            assert(at_barrier(b.lines, c, x.group.warp));
            lemma_arrival(b, g, x);
            assert(step(b, g, x).group.warp.threads =~= y.group.warp.threads);
            assert(step(b, g, x).visits =~= y.visits);
        } else if !split && (i == 4 || i == 9) {
            assert(at_work(b, g, x));
            assert((b.work)(g, x) == Some(y.group.warp));
            lemma_external(b, g, x);
        } else {
            assert forall|l: int| 0 <= l < 32 implies {
                let s = #[trigger] x.group.warp.threads[l];
                &&& spec_step(b.lines, c[l], s) == StepOutcome::Next(y.group.warp.threads[l])
                &&& ideal_step(b.lines, c[l], s, x.group.warp.ideals[l]) == Some(
                    y.group.warp.ideals[l],
                )
                &&& spec_step_mem_event(b.lines, c[l], s, i as nat) is None
            } by {
                scalar_fetch(base, split, g, i, l);
            }
            assert(rounds::ordinary(b.lines, c, i as nat, x.group.warp, y.group.warp));
            lemma_work(b, g, x, y.group.warp);
        }
    }
    assert(terminal(b.lines, c, p.last().group.warp));
}

// Service both through the first branch. Both executions have consumed
// generation zero, so warp 0 may run ahead as far as its next arrival.
proof fn first_lap(base: ThreadContext, split: bool, n: nat) -> (s: Seq<int>)
    requires
        n <= 6,
    ensures
        ({
            let b = block(base, split);
            &&& admissible(b, s)
            &&& run(b, s).len() == 2
            &&& forall|g: int| 0 <= g < 2 ==> #[trigger] run(b, s)[g] == view(split, g, n as int)
        }),
    decreases n,
{
    hide(step);
    hide(at_barrier);
    hide(terminal);
    hide(lane);
    let b = block(base, split);
    geometry(base, program(split));
    trace(base, split, 0);
    trace(base, split, 1);
    if n == 0 {
        assert(view(split, 0, 0) == start(b.init));
        assert(view(split, 1, 0) == start(b.init));
        Seq::empty()
    } else {
        let s = first_lap(base, split, (n - 1) as nat);
        let xs = run(b, s);
        assert(xs[0] == path(split, 0)[n - 1]);
        assert(xs[1] == path(split, 1)[n - 1]);
        lemma_extend(b, s, 0);
        assert(run(b, s.push(0))[0] == path(split, 0)[n as int]);
        lemma_extend(b, s.push(0), 1);
        assert(run(b, s.push(0).push(1))[1] == path(split, 1)[n as int]);
        s.push(0).push(1)
    }
}

proof fn second_visit(base: ThreadContext, split: bool) -> (s: Seq<int>)
    ensures
        ({
            let b = block(base, split);
            let xs = run(b, s);
            &&& admissible(b, s) && xs.len() == 2
            &&& xs[0] == view(split, 0, 8) && xs[1] == view(split, 1, 6)
            &&& released(b, xs, 0, 2) && !released(b, xs, 1, 2)
            &&& !eligible(b, xs, 0) && eligible(b, xs, 1)
        }),
{
    hide(step);
    hide(terminal);
    hide(lane);
    let b = block(base, split);
    let s = first_lap(base, split, 6);
    geometry(base, program(split));
    trace(base, split, 0);
    assert(run(b, s)[0] == path(split, 0)[6]);
    assert(run(b, s)[1] == view(split, 1, 6));
    lemma_extend(b, s, 0);
    assert(run(b, s.push(0))[0] == path(split, 0)[7]);
    lemma_extend(b, s.push(0), 0);
    let t = s.push(0).push(0);
    let xs = run(b, t);
    assert(xs[0] == path(split, 0)[8]);
    assert(xs[1] == view(split, 1, 6));
    lemma_waiting(b, xs, 0, 1, 1);
    t
}

proof fn repeated_release(base: ThreadContext) {
    hide(step);
    hide(terminal);
    hide(lane);
    hide(run);
    let b = block(base, false);
    geometry(base, program(false));
    trace(base, false, 0);
    trace(base, false, 1);
    let paths = seq![path(false, 0), path(false, 1)];
    assert(balanced(b, paths));
    let s = second_visit(base, false);
    let done = lemma_continuation(b, paths, s);
    reveal_with_fuel(spec_service_bound, 3);
    assert(done.len() == 24);
    service::lemma_services(b, paths, done);
    assert(run(b, done)[0].visits == seq![2nat, 2nat]);
    assert(run(b, done)[1].visits == seq![2nat, 2nat]);
}

// Both isolated traces are executable and terminate. The *actual* last
// service of warp 1 is a Ret, not an omitted service or a failed fetch.
proof fn premature_return(base: ThreadContext) {
    hide(advances);
    hide(lane);
    hide(terminal);
    hide(at_barrier);
    let b = example(base, program(true));
    let s = second_visit(base, true);
    trace(base, true, 0);
    trace(base, true, 1);
    let paths = seq![path(true, 0), path(true, 1)];
    assert(!balanced(b, paths)) by {
        assert(paths[0].last().visits.len() != paths[1].last().visits.len());
    }
    lemma_extend(b, s, 1);
    let x = run(b, s)[1];
    let c = members(b.contexts, 1);
    assert(x == path(true, 1).last());
    assert(terminal(b.lines, c, x.group.warp));
    lemma_ret(b, 1, x);
    let t = s.push(1);
    let xs = run(b, t);
    assert(xs[1].group.status is Retired);
    assert(xs[0].group.status is Ready);
    assert(groups(xs)[0].status is Ready);
    assert(!finished(groups(xs)));
    lemma_waiting(b, xs, 0, 1, 1);
    assert forall|g: int| !(#[trigger] eligible(b, xs, g)) by {
        if 0 <= g < 2 {
            assert(g == 0 || g == 1);
        }
    }
    assert(t.take(t.len() as int) =~= t);
    assert(serviced(b, |_: nat| t));
    assert forall|ps: Seq<Seq<Local>>| !(#[trigger] balanced(b, ps)) by {
        if balanced(b, ps) {
            service::lemma_services(b, ps, t);
        }
    }
}

} // verus!
