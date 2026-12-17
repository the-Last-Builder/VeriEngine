//! Returning loops and two divergent empty loops on the same flat machine.
use super::*;

verus! {

spec fn example_loop(step: u32, empty: bool) -> CountedLoop {
    CountedLoop {
        header: 0,
        latch: if empty {
            3
        } else {
            4
        },
        label: 1,
        iv: Reg32 { id: 0 },
        limit: Reg32 { id: 1 },
        cond_pred: Pred { id: 0 },
        step,
    }
}

spec fn example_lines(step: u32, empty: bool) -> Seq<FlatPtxLine> {
    let c = example_loop(step, empty);
    // A nonempty body deliberately overwrites the predicate with false.
    let body = if empty {
        Seq::empty()
    } else {
        seq![
            FlatPtxLine::Inst {
                inst: KernelInst::SetpU32 {
                    dst_p: c.cond_pred,
                    op: CmpOp::Lt,
                    lhs_r: c.iv,
                    rhs_u32: U32Operand::Reg { reg: c.iv },
                },
            },
        ]
    };
    seq![
        FlatPtxLine::Label { id: 1 },
        FlatPtxLine::Inst {
            inst: KernelInst::SetpU32 {
                dst_p: c.cond_pred,
                op: CmpOp::Lt,
                lhs_r: c.iv,
                rhs_u32: U32Operand::Reg { reg: c.limit },
            },
        },
        FlatPtxLine::BranchIf { pred: c.cond_pred, negated: true, target_label: 2 },
    ] + body + seq![
        FlatPtxLine::Inst {
            inst: KernelInst::AddU32 {
                dst_r: c.iv,
                lhs_r: c.iv,
                rhs_u32: U32Operand::Imm { val: step },
            },
        },
        FlatPtxLine::Branch { target_label: 1 },
        FlatPtxLine::Label { id: 2 },
        FlatPtxLine::Ret,
    ]
}

spec fn example_state(x: int, bound: int) -> ThreadState {
    ThreadState {
        r: seq![Some(x), Some(bound)],
        ..spec_initial_state_for_counts(1, 0, 2, 0, 0, Map::empty())
    }
}

proof fn lemma_example_layout(step: u32, empty: bool, x: u32, bound: u32)
    ensures
        loop_layout(example_lines(step, empty), example_loop(step, empty)),
        spec_labels_unique(example_lines(step, empty)),
        loop_registers(
            example_loop(step, empty),
            example_state(x as int, bound as int),
            x as int,
            bound as int,
        ),
{
    let lines = example_lines(step, empty);
    let c = example_loop(step, empty);
    assert forall|i: int| 0 <= i < lines.len() implies match #[trigger] lines[i] {
        FlatPtxLine::Label { id } => (i == 0 && id == 1) || (i == c.latch + 2 && id == 2),
        _ => true,
    } by {}
}

proof fn lemma_example_body(ctx: ThreadContext, init: ThreadState, bound: int)
    ensures
        body_progress(example_lines(3, false), ctx, example_loop(3, false), init, bound),
{
    let lines = example_lines(3, false);
    let c = example_loop(3, false);
    reveal_with_fuel(next_prefix, 2);
    reveal_with_fuel(body_steps, 2);
    assert forall|k: nat, entry: ThreadState, x: int|
        #![trigger next_prefix(lines, ctx, init, k, entry), loop_registers(c, entry, x, bound)]
        next_prefix(lines, ctx, init, k, entry) && entry.pc == c.header + 3 && loop_registers(
            c,
            entry,
            x,
            bound,
        ) && x < bound && entry.p[c.cond_pred.id as int] == Some(true) implies exists|
        n: nat,
        end: ThreadState,
    | #[trigger]
        body_run(lines, ctx, c, entry, n, end) by {
        let latch = spec_with_pc(spec_set_p(entry, 0, false), 4);
        assert(spec_step(lines, ctx, entry) == StepOutcome::Next(latch));
        assert(body_run(lines, ctx, c, entry, 1, latch));
    }
}

proof fn example_returns(ctx: ThreadContext, x: u32, empty: bool)
    requires
        x == 12 || x == 1 || x == 2,
{
    let lines = example_lines(3, empty);
    let c = example_loop(3, empty);
    let init = example_state(x as int, 10);
    lemma_example_layout(3, empty, x, 10);
    if !empty {
        lemma_example_body(ctx, init, 10);
    }
    let (n, end) = lemma_counted_loop(lines, ctx, c, init, 0, init, x as int, 10);
    lemma_prefix_properties(lines, ctx, c, init, n, end);
    lemma_prefix_trace(lines, ctx, init, n, end, n, StepOutcome::Terminated(end));
    assert(spec_trace_ends(lines, ctx, init, n, StepOutcome::Terminated(end)));
    if x == 12 {
        assert(n == 4 && end.r[0] == Some(12int));
    } else {
        assert(n == 19 + body_steps(lines, ctx, c, init, n));
        assert(empty ==> n == 19);
        assert(x == 1 ==> end.r[0] == Some(10int));
        assert(x == 2 ==> end.r[0] == Some(11int));
    }
}

/// A stride of 2^31 alternates between 0 and 2^31. A zero stride stays put.
/// Both indefinitely re-enter the header with the comparison still true.
proof fn lemma_diverges(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    c: CountedLoop,
    s: ThreadState,
    x: int,
    n: nat,
    outcome: StepOutcome,
)
    requires
        spec_labels_unique(lines),
        loop_layout(lines, c),
        c.header + 3 == c.latch,
        s.pc == c.header,
        loop_registers(c, s, x, 4294967295),
        c.step == 0 || c.step == 2147483648,
        x == 0 || x == 2147483648,
    ensures
        !spec_trace_ends(lines, ctx, s, n, outcome),
    decreases n,
{
    hide(spec_step);
    hide(silent_step);
    lemma_loop_header(lines, ctx, c, s, x, 4294967295);
    let latch = spec_with_pc(spec_set_p(s, c.cond_pred.id, true), c.latch);
    lemma_loop_latch(lines, ctx, c, latch, x, 4294967295);
    let y = spec_wrap32(x + c.step);
    let next = spec_with_pc(spec_set_r(latch, c.iv.id, y), c.header);
    assert(c.iv.id != c.limit.id);
    lemma_join_prefixes(lines, ctx, c, s, 3, latch, 2, next);
    lemma_prefix_trace(lines, ctx, s, 5, next, n, outcome);
    if n >= 5 {
        lemma_diverges(lines, ctx, c, next, y, (n - 5) as nat, outcome);
    }
}

proof fn example_divergence(ctx: ThreadContext, step: u32, n: nat, outcome: StepOutcome)
    requires
        step == 0 || step == 2147483648,
    ensures
        !spec_trace_ends(example_lines(step, true), ctx, example_state(0, 4294967295), n, outcome),
{
    if step > 0 {
        assert(trips(0, 4294967295, step as int) == 2);
        assert(final_iv(0, 4294967295, step as int) == 4294967296);
    }
    lemma_example_layout(step, true, 0, u32::MAX);
    lemma_diverges(
        example_lines(step, true),
        ctx,
        example_loop(step, true),
        example_state(0, 4294967295),
        0,
        n,
        outcome,
    );
}

} // verus!
