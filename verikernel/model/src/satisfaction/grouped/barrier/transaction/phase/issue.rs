//! One reached producer instruction on a placed barrier. `None` is storage
//! with no live object, not permission to reinitialize an existing phase.
//! Copy completion and a consumer's successful wait are separate steps.
use super::*;

verus! {

pub ghost struct Issued {
    pub phase: Phase,
    pub post: ThreadState,
    pub delta: Option<Change>,
}

pub open spec fn issue(
    l: &CoreLaunch,
    p: Placement,
    lines: Seq<FlatPtxLine>,
    s: ThreadState,
    prior: Option<Phase>,
) -> Option<Issued> {
    if s.pc >= lines.len() || !spec_state_well_formed(s) {
        None
    } else if let FlatPtxLine::Inst { inst } = lines[s.pc as int] {
        let post = spec_with_pc(s, s.pc + 1);
        match prior {
            None => match init(l, p, s, inst) {
                Some(phase) => Some(Issued { phase, post, delta: None }),
                None => None,
            },
            Some(b) => match arrival(l, p, s, inst, b.address) {
                Some(d) => match change(b, d) {
                    Some(phase) => Some(Issued { phase, post, delta: Some(d) }),
                    None => None,
                },
                None => None,
            },
        }
    } else {
        None
    }
}

/// The fetched instruction, not an expected byte count supplied by the
/// planner, fixes both the target and the counter transition.
pub proof fn lemma_issue(
    l: &CoreLaunch,
    p: Placement,
    lines: Seq<FlatPtxLine>,
    s: ThreadState,
    prior: Option<Phase>,
    x: Issued,
)
    requires
        issue(l, p, lines, s, prior) == Some(x),
    ensures
        s.pc < lines.len() && lines[s.pc as int] is Inst,
        spec_state_well_formed(s) && spec_state_well_formed(x.post),
        x.post == spec_with_pc(s, s.pc + 1),
        x.post.pc == s.pc + 1,
        x.post.r == s.r && x.post.rd == s.rd && x.post.h == s.h && x.post.f == s.f && x.post.p
            == s.p,
        x.post.mem == s.mem && x.post.scalar_ordinal == s.scalar_ordinal,
        valid(x.phase),
        placement::admissible(l, p),
        exists|id: u32| #[trigger] covers(l, p, id, x.phase.address),
        0 <= x.phase.address && x.phase.address % 8 == 0 && x.phase.address + 8 <= 4294967296,
        ({
            let inst = lines[s.pc as int]->Inst_inst;
            match prior {
                None => {
                    &&& inst is MbarrierInit && x.delta is None
                    &&& x.phase == start(
                        x.phase.address,
                        inst->MbarrierInit_expected_arrivals as nat,
                    )
                    &&& resolve_target(l, p, s, inst->MbarrierInit_target) == Some(x.phase.address)
                },
                Some(b) => {
                    &&& x.delta is Some
                    &&& x.phase.address == b.address && x.phase.expected == b.expected
                    &&& valid(b) && b.observed && b.pending > 0
                    &&& change(b, x.delta->Some_0) == Some(x.phase)
                    &&& match inst {
                        KernelInst::MbarrierArrive { target } => resolve_target(l, p, s, target)
                            == Some(b.address) && x.delta == Some(Change::Arrive(0)),
                        KernelInst::MbarrierArriveExpectTx { target, tx_bytes } => resolve_target(
                            l,
                            p,
                            s,
                            target,
                        ) == Some(b.address) && x.delta == Some(Change::Arrive(tx_bytes)),
                        _ => false,
                    }
                },
            }
        }),
{
    let inst = lines[s.pc as int]->Inst_inst;
    match prior {
        None => {
            assert(inst is MbarrierInit);
            let target = inst->MbarrierInit_target;
            lemma_initial(l, p, s, target, inst->MbarrierInit_expected_arrivals, x.phase);
            lemma_resolved(l, p, s, target, x.phase.address);
        },
        Some(b) => {
            let d = x.delta->Some_0;
            assert(arrival(l, p, s, inst, b.address) == Some(d));
            lemma_change(b, d, x.phase);
            match inst {
                KernelInst::MbarrierArrive { target }
                | KernelInst::MbarrierArriveExpectTx { target, .. } => {
                    lemma_resolved(l, p, s, target, b.address);
                },
                _ => {},
            }
        },
    }
}

/// Either order of arrival and credit advances exactly one generation.
proof fn credit_order_controls(
    l: &CoreLaunch,
    p: Placement,
    lines: Seq<FlatPtxLine>,
    t: ThreadState,
    target: MbarTarget,
)
    requires
        t.pc == 1 && t.pc < lines.len(),
        spec_state_well_formed(t),
        lines[1] == (FlatPtxLine::Inst {
            inst: KernelInst::MbarrierArriveExpectTx { target, tx_bytes: 64 },
        }),
        resolve_target(l, p, t, target) == Some(80int),
{
    let b = start(80, 1);
    let early = change(b, Change::Complete(64));
    assert(early == Some(Phase { debt: -64, ..b }));
    let end = Phase { generation: 1, observed: false, ..b };
    let done = spec_with_pc(t, 2);
    assert(issue(l, p, lines, t, early) == Some(
        Issued { phase: end, post: done, delta: Some(Change::Arrive(64)) },
    ));
    let waiting = issue(l, p, lines, t, Some(b));
    assert(waiting == Some(
        Issued {
            phase: Phase { pending: 0, debt: 64, ..b },
            post: done,
            delta: Some(Change::Arrive(64)),
        },
    ));
    assert(change(waiting->Some_0.phase, Change::Complete(64)) == Some(end));
}

proof fn producer_controls(l: &CoreLaunch)
    requires
        example(l, 23),
{
    let p = placed(l, 23);
    let s = spec_initial_state_for_counts(0, 0, 1, 0, 0, Map::empty());
    let target = MbarTarget::StaticRegion { region_id: 91 };
    let init_op = FlatPtxLine::Inst {
        inst: KernelInst::MbarrierInit { target, expected_arrivals: 1 },
    };
    let addr = Reg32 { id: 0 };
    let indirect = MbarTarget::AddrReg { addr };
    let arrive = FlatPtxLine::Inst {
        inst: KernelInst::MbarrierArriveExpectTx { target: indirect, tx_bytes: 64 },
    };
    let lines = seq![init_op, arrive, FlatPtxLine::Ret];
    let b = start(80, 1);
    let first = issue(l, p, lines, s, None);
    assert(first == Some(Issued { phase: b, post: spec_with_pc(s, 1), delta: None }));
    assert(issue(l, p, lines, s, Some(b)) is None);
    let a = first->Some_0.post;
    assert(resolve_target(l, p, a, indirect) is None);
    assert(issue(l, p, lines, a, Some(b)) is None);
    let other = spec_set_r(a, 0, 88);
    assert(covers(l, p, 91, 88));
    assert(resolve_target(l, p, other, indirect) == Some(88int));
    assert(issue(l, p, lines, other, Some(b)) is None);
    let t = spec_set_r(a, 0, 80);
    assert(covers(l, p, 91, 80));
    assert(resolve_target(l, p, t, indirect) == Some(80int));
    assert(spec_state_well_formed(t));
    assert(issue(l, p, lines, t, None) is None);
    credit_order_controls(l, p, lines, t, indirect);
    let end = Phase { generation: 1, observed: false, ..b };
    let done = spec_with_pc(t, 2);
    assert(issue(l, p, lines, done, Some(b)) is None);
    assert(issue(l, p, lines, spec_with_pc(done, 3), Some(b)) is None);
    let plain = lines.update(1, FlatPtxLine::Inst { inst: KernelInst::MbarrierArrive { target } });
    assert(issue(l, p, plain, t, Some(b)) == Some(
        Issued { phase: end, post: done, delta: Some(Change::Arrive(0)) },
    ));
    assert(issue(l, p, plain, t, Some(end)) is None);
}

} // verus!
