//! Verified proof lemmas for `counted_loop` declarative specifications.
pub mod core {
    use crate::model_proofs::operational::core::*;
    use verikernel_model::counted_loop::*;
    use verikernel_model::ir::*;
    use verikernel_model::launch::CmpOp;
    use verikernel_model::machine::*;
    use verikernel_model::operational::*;
    use vstd::arithmetic::div_mod::*;
    use vstd::arithmetic::mul::*;
    use vstd::prelude::*;

    verus! {

pub(crate) proof fn lemma_label_pc(lines: Seq<FlatPtxLine>, id: u32, pc: nat)
    requires
        spec_labels_unique(lines),
        pc < lines.len(),
        lines[pc as int] == (FlatPtxLine::Label { id }),
    ensures
        spec_find_label(lines, id) == Some(pc),
{
    lemma_find_label_from_complete(lines, id, 0, pc);
    let found = spec_find_label(lines, id)->Some_0;
    lemma_find_label_sound(lines, id, found);
}

pub proof fn lemma_prefix_properties(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    c: CountedLoop,
    s: ThreadState,
    n: nat,
    end: ThreadState,
)
    requires
        spec_state_well_formed(s),
        s.pc <= lines.len(),
        next_prefix(lines, ctx, s, n, end),
    ensures
        spec_trace_state_after(lines, ctx, s, n) == end,
        forall|k: nat|
            k < n ==> #[trigger] spec_is_next(lines, ctx, spec_trace_state_after(lines, ctx, s, k)),
        spec_state_well_formed(end),
        spec_same_register_shape(s, end),
        end.pc <= lines.len(),
        body_steps(lines, ctx, c, s, n) <= n,
        c.header + 3 == c.latch ==> body_steps(lines, ctx, c, s, n) == 0,
    decreases n,
{
    hide(spec_step);
    if n > 0 {
        let t = spec_next_state(lines, ctx, s);
        lemma_step_result_well_formed(lines, ctx, s);
        lemma_prefix_properties(lines, ctx, c, t, (n - 1) as nat, end);
        assert forall|k: nat| k < n implies #[trigger] spec_is_next(
            lines,
            ctx,
            spec_trace_state_after(lines, ctx, s, k),
        ) by {
            if k > 0 {
                assert(spec_is_next(
                    lines,
                    ctx,
                    spec_trace_state_after(lines, ctx, t, (k - 1) as nat),
                ));
            }
        }
    }
}

pub proof fn lemma_join_prefixes(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    c: CountedLoop,
    s: ThreadState,
    n: nat,
    mid: ThreadState,
    m: nat,
    end: ThreadState,
)
    requires
        next_prefix(lines, ctx, s, n, mid),
        next_prefix(lines, ctx, mid, m, end),
    ensures
        next_prefix(lines, ctx, s, n + m, end),
        body_steps(lines, ctx, c, s, n + m) == body_steps(lines, ctx, c, s, n) + body_steps(
            lines,
            ctx,
            c,
            mid,
            m,
        ),
    decreases n,
{
    hide(spec_step);
    if n > 0 {
        lemma_join_prefixes(
            lines,
            ctx,
            c,
            spec_next_state(lines, ctx, s),
            (n - 1) as nat,
            mid,
            m,
            end,
        );
    }
}

pub proof fn lemma_prefix_trace(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    s: ThreadState,
    k: nat,
    t: ThreadState,
    n: nat,
    outcome: StepOutcome,
)
    requires
        next_prefix(lines, ctx, s, k, t),
    ensures
        spec_trace_ends(lines, ctx, s, n, outcome) <==> n >= k && spec_trace_ends(
            lines,
            ctx,
            t,
            (n - k) as nat,
            outcome,
        ),
    decreases k,
{
    hide(spec_step);
    if k > 0 && n > 0 {
        lemma_prefix_trace(
            lines,
            ctx,
            spec_next_state(lines, ctx, s),
            (k - 1) as nat,
            t,
            (n - 1) as nat,
            outcome,
        );
    }
}

/// The negated branch falls through on `x < bound`. Otherwise it jumps to the
/// exit label, which takes one more step. Only PC and the predicate may change.
pub proof fn lemma_loop_header(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    c: CountedLoop,
    s: ThreadState,
    x: int,
    bound: int,
)
    requires
        spec_labels_unique(lines),
        loop_layout(lines, c),
        s.pc == c.header,
        loop_registers(c, s, x, bound),
    ensures
        ({
            let test = spec_with_pc(s, c.header + 1);
            let set = spec_set_p(s, c.cond_pred.id, x < bound);
            let branch = spec_with_pc(set, c.header + 2);
            let dest = spec_with_pc(
                set,
                if x < bound {
                    c.header + 3
                } else {
                    c.latch + 2
                },
            );
            let end = spec_with_pc(
                set,
                if x < bound {
                    c.header + 3
                } else {
                    c.latch + 3
                },
            );
            let n = if x < bound {
                3nat
            } else {
                4nat
            };
            &&& silent_step(lines, ctx, s, test)
            &&& silent_step(lines, ctx, test, branch)
            &&& silent_step(lines, ctx, branch, dest)
            &&& x >= bound ==> silent_step(lines, ctx, dest, end)
            &&& next_prefix(lines, ctx, s, n, end)
            &&& body_steps(lines, ctx, c, s, n) == 0
            &&& loop_registers(c, end, x, bound)
        }),
{
    lemma_label_pc(lines, (c.label + 1) as u32, c.latch + 2);
    reveal_with_fuel(next_prefix, 5);
    reveal_with_fuel(body_steps, 5);
    let test = spec_with_pc(s, c.header + 1);
    let set = spec_set_p(s, c.cond_pred.id, x < bound);
    let branch = spec_with_pc(set, c.header + 2);
    assert(spec_step(lines, ctx, s) == StepOutcome::Next(test));
    assert(spec_step(lines, ctx, test) == StepOutcome::Next(branch));
    assert(spec_current_p(branch, c.cond_pred) == Ok(x < bound));
    if x < bound {
        assert(spec_step(lines, ctx, branch) == StepOutcome::Next(spec_with_pc(set, c.header + 3)));
    } else {
        assert(spec_step(lines, ctx, branch) == StepOutcome::Next(spec_with_pc(set, c.latch + 2)));
    }
}

/// The latch itself is modular, even for a zero step or a wrapping sum.
pub proof fn lemma_loop_latch(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    c: CountedLoop,
    s: ThreadState,
    x: int,
    bound: int,
)
    requires
        spec_labels_unique(lines),
        loop_layout(lines, c),
        s.pc == c.latch,
        loop_registers(c, s, x, bound),
    ensures
        ({
            let y = spec_wrap32(x + c.step);
            let add = spec_set_r(s, c.iv.id, y);
            let branch = spec_with_pc(add, c.latch + 1);
            let end = spec_with_pc(add, c.header);
            &&& silent_step(lines, ctx, s, branch)
            &&& silent_step(lines, ctx, branch, end)
            &&& next_prefix(lines, ctx, s, 2, end)
            &&& body_steps(lines, ctx, c, s, 2) == 0
            &&& c.iv.id != c.limit.id ==> loop_registers(c, end, y, bound)
        }),
{
    lemma_label_pc(lines, c.label, c.header);
    reveal_with_fuel(next_prefix, 3);
    reveal_with_fuel(body_steps, 3);
    let add = spec_set_r(s, c.iv.id, spec_wrap32(x + c.step));
    let branch = spec_with_pc(add, c.latch + 1);
    assert(spec_step(lines, ctx, s) == StepOutcome::Next(branch));
    lemma_step_result_well_formed(lines, ctx, s);
    assert(spec_step(lines, ctx, branch) == StepOutcome::Next(spec_with_pc(add, c.header)));
}

pub proof fn lemma_trip_progress(x: int, bound: int, step: int)
    requires
        x < bound,
        step > 0,
    ensures
        trips(x, bound, step) == trips(x + step, bound, step) + 1,
        final_iv(x, bound, step) == final_iv(x + step, bound, step),
        x < x + step <= final_iv(x, bound, step),
        bound <= final_iv(x, bound, step) < bound + step,
{
    let d = bound - x - 1;
    lemma_div_pos_is_pos(d, step);
    if d < step {
        lemma_basic_div(d, step);
    } else {
        lemma_div_minus_one(d, step);
    }
    assert(trips(x + step, bound, step) == d / step);
    lemma_mul_nonnegative(step, d / step);
    lemma_mul_is_distributive_add(step, d / step, 1);
    lemma_fundamental_div_mod(d, step);
    lemma_mod_bound(d, step);
}

} // verus!
}

pub mod iterations {
    use crate::model_proofs::counted_loop::core::*;
    use crate::model_proofs::operational::core::*;
    use verikernel_model::counted_loop::iterations::*;
    use verikernel_model::counted_loop::*;
    use verikernel_model::ir::*;
    use verikernel_model::launch::CmpOp;
    use verikernel_model::machine::*;
    use verikernel_model::operational::*;
    use vstd::arithmetic::div_mod::*;
    use vstd::arithmetic::mul::*;
    use vstd::prelude::*;

    verus! {

// Consume one local body witness, then take the actual increment and back edge.
pub(crate) proof fn lemma_lap(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    c: CountedLoop,
    s: ThreadState,
    x: int,
    bound: int,
    n: nat,
    j: nat,
    head: ThreadState,
) -> (next: ThreadState)
    requires
        spec_labels_unique(lines),
        loop_layout(lines, c),
        c.step > 0,
        fixed_body_progress(lines, ctx, c, s, x, bound, n),
        j < trips(x, bound, c.step as int),
        next_prefix(lines, ctx, s, j * (n + 5), head),
        head.pc == c.header,
        loop_registers(c, head, x + j * c.step, bound),
        x + j * c.step < bound,
        x + j * c.step + c.step <= u32::MAX,
    ensures
        iteration(lines, ctx, c, s, x, bound, n, j),
        next_prefix(lines, ctx, s, j * (n + 5) + n + 5, next),
        next.pc == c.header,
        loop_registers(c, next, x + j * c.step + c.step, bound),
{
    hide(spec_step);
    hide(spec_trace_state_after);
    hide(silent_step);
    hide(loop_layout);
    let k = j * (n + 5);
    let iv = x + j * c.step;
    lemma_loop_header(lines, ctx, c, head, iv, bound);
    let entry = spec_with_pc(spec_set_p(head, c.cond_pred.id, true), c.header + 3);
    lemma_join_prefixes(lines, ctx, c, s, k, head, 3, entry);
    assert(entered(lines, ctx, c, s, x, bound, n, j, entry));
    let latch = choose|t: ThreadState| body_run(lines, ctx, c, entry, n, t);
    assert(entry.pc <= lines.len()) by {
        reveal(loop_layout);
    }
    lemma_prefix_properties(lines, ctx, c, entry, n, latch);
    lemma_join_prefixes(lines, ctx, c, s, k + 3, entry, n, latch);
    crate::model_proofs::operational::prefix::lemma_prefix_state(lines, ctx, s, k, head);
    crate::model_proofs::operational::prefix::lemma_prefix_state(lines, ctx, s, k + 3, entry);
    crate::model_proofs::operational::prefix::lemma_prefix_state(lines, ctx, s, k + 3 + n, latch);
    lemma_loop_latch(lines, ctx, c, latch, iv, bound);
    assert(c.iv.id != c.limit.id);
    assert(0 <= iv);
    assert(spec_wrap32(iv + c.step) == iv + c.step);
    let next = spec_with_pc(spec_set_r(latch, c.iv.id, iv + c.step), c.header);
    lemma_join_prefixes(lines, ctx, c, s, k + 3 + n, latch, 2, next);
    next
}

// Count down the remaining mathematical trips while extending the physical
// prefix forward. No successful state is assumed beyond the initial header.
pub(crate) proof fn lemma_headers(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    c: CountedLoop,
    s: ThreadState,
    x: int,
    bound: int,
    n: nat,
    count: nat,
) -> (head: ThreadState)
    requires
        spec_labels_unique(lines),
        loop_layout(lines, c),
        s.pc == c.header,
        loop_registers(c, s, x, bound),
        c.step > 0,
        final_iv(x, bound, c.step as int) <= u32::MAX,
        fixed_body_progress(lines, ctx, c, s, x, bound, n),
        count <= trips(x, bound, c.step as int),
    ensures
        next_prefix(lines, ctx, s, count * (n + 5), head),
        head.pc == c.header,
        loop_registers(c, head, x + count * c.step, bound),
        count + trips(x + count * c.step, bound, c.step as int) == trips(x, bound, c.step as int),
        final_iv(x + count * c.step, bound, c.step as int) == final_iv(x, bound, c.step as int),
        forall|j: nat| j < count ==> #[trigger] iteration(lines, ctx, c, s, x, bound, n, j),
    decreases count,
{
    hide(spec_step);
    hide(loop_layout);
    hide(fixed_body_progress);
    hide(iteration);
    if count == 0 {
        s
    } else {
        let j = (count - 1) as nat;
        let head = lemma_headers(lines, ctx, c, s, x, bound, n, j);
        let iv = x + j * c.step;
        assert(iv < bound);
        lemma_trip_progress(iv, bound, c.step as int);
        let next = lemma_lap(lines, ctx, c, s, x, bound, n, j, head);
        lemma_mul_is_distributive_add_other_way(c.step as int, j as int, 1);
        lemma_mul_is_distributive_add_other_way(n as int + 5, j as int, 1);
        assert forall|i: nat| i < count implies #[trigger] iteration(
            lines,
            ctx,
            c,
            s,
            x,
            bound,
            n,
            i,
        ) by {
            if i != j {
                assert(i < j);
            }
        }
        next
    }
}

/// Execute the fixed-length iterations and the final failed test, including
/// the exit label. No step at the resulting PC is required.
pub proof fn lemma_iterations(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    c: CountedLoop,
    s: ThreadState,
    x: int,
    bound: int,
    n: nat,
) -> (end: ThreadState)
    requires
        spec_labels_unique(lines),
        loop_layout(lines, c),
        s.pc == c.header,
        loop_registers(c, s, x, bound),
        c.step > 0,
        final_iv(x, bound, c.step as int) <= u32::MAX,
        x < bound ==> fixed_body_progress(lines, ctx, c, s, x, bound, n),
    ensures
        ({
            let count = trips(x, bound, c.step as int);
            let total = 4 + count * (n + 5);
            let y = final_iv(x, bound, c.step as int);
            &&& next_prefix(lines, ctx, s, total, end)
            &&& spec_trace_state_after(lines, ctx, s, total) == end
            &&& end.pc == c.latch + 3
            &&& loop_registers(c, end, y, bound)
            &&& end.p[c.cond_pred.id as int] == Some(false)
            &&& bound <= y
            &&& forall|j: nat| j < count ==> #[trigger] iteration(lines, ctx, c, s, x, bound, n, j)
        }),
{
    hide(spec_step);
    hide(silent_step);
    hide(loop_layout);
    hide(iteration);
    let count = trips(x, bound, c.step as int);
    let k = count * (n + 5);
    let head = lemma_headers(lines, ctx, c, s, x, bound, n, count);
    let y = final_iv(x, bound, c.step as int);
    lemma_mul_is_commutative(count as int, c.step as int);
    if x < bound {
        lemma_trip_progress(x, bound, c.step as int);
    }
    lemma_loop_header(lines, ctx, c, head, y, bound);
    let end = spec_with_pc(spec_set_p(head, c.cond_pred.id, false), c.latch + 3);
    lemma_join_prefixes(lines, ctx, c, s, k, head, 4, end);
    crate::model_proofs::operational::prefix::lemma_prefix_state(lines, ctx, s, k + 4, end);
    end
}

// Split the body at a dynamic offset, not a static instruction distance.
pub(crate) proof fn lemma_body_cut(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    c: CountedLoop,
    entry: ThreadState,
    n: nat,
    latch: ThreadState,
    offset: nat,
)
    requires
        spec_state_well_formed(entry),
        entry.pc <= lines.len(),
        next_prefix(lines, ctx, entry, n, latch),
        body_steps(lines, ctx, c, entry, n) == n,
        offset <= n,
    ensures
        ({
            let mid = spec_trace_state_after(lines, ctx, entry, offset);
            &&& spec_state_well_formed(mid)
            &&& next_prefix(lines, ctx, entry, offset, mid)
            &&& next_prefix(lines, ctx, mid, (n - offset) as nat, latch)
            &&& offset < n ==> c.header + 3 <= mid.pc < c.latch
        }),
    decreases n,
{
    hide(spec_step);
    if n > 0 {
        let t = spec_next_state(lines, ctx, entry);
        let rest = (n - 1) as nat;
        lemma_step_result_well_formed(lines, ctx, entry);
        lemma_prefix_properties(lines, ctx, c, t, rest, latch);
        if offset > 0 {
            lemma_body_cut(lines, ctx, c, t, rest, latch, (offset - 1) as nat);
        }
    }
}

/// Select a state from a loop embedded at `base` in a larger execution.
/// Both the entry and the selected state are reached on that execution, so
/// either can serve as the starting point for another prefix proof.
pub proof fn lemma_body_state(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    c: CountedLoop,
    init: ThreadState,
    base: nat,
    s: ThreadState,
    x: int,
    bound: int,
    n: nat,
    j: nat,
    offset: nat,
) -> (mid: ThreadState)
    requires
        next_prefix(lines, ctx, init, base, s),
        spec_labels_unique(lines),
        loop_layout(lines, c),
        s.pc == c.header,
        loop_registers(c, s, x, bound),
        c.step > 0,
        final_iv(x, bound, c.step as int) <= u32::MAX,
        fixed_body_progress(lines, ctx, c, s, x, bound, n),
        j < trips(x, bound, c.step as int),
        offset <= n,
    ensures
        iteration(lines, ctx, c, s, x, bound, n, j),
        ({
            let k = j * (n + 5) + 3;
            let entry = spec_trace_state_after(lines, ctx, s, k);
            let latch = spec_trace_state_after(lines, ctx, s, k + n);
            &&& next_prefix(lines, ctx, init, base + k, entry)
            &&& entry == spec_trace_state_after(lines, ctx, init, base + k)
            &&& next_prefix(lines, ctx, entry, offset, mid)
            &&& mid == spec_trace_state_after(lines, ctx, entry, offset)
            &&& mid == spec_trace_state_after(lines, ctx, s, k + offset)
            &&& next_prefix(lines, ctx, init, base + k + offset, mid)
            &&& mid == spec_trace_state_after(lines, ctx, init, base + k + offset)
            &&& next_prefix(lines, ctx, mid, (n - offset) as nat, latch)
            &&& spec_state_well_formed(mid)
            &&& offset < n ==> c.header + 3 <= mid.pc < c.latch && spec_is_next(lines, ctx, mid)
        }),
{
    hide(spec_step);
    hide(spec_trace_state_after);
    hide(fixed_body_progress);
    lemma_iterations(lines, ctx, c, s, x, bound, n);
    assert(iteration(lines, ctx, c, s, x, bound, n, j));
    let k = j * (n + 5) + 3;
    let entry = spec_trace_state_after(lines, ctx, s, k);
    let latch = spec_trace_state_after(lines, ctx, s, k + n);
    lemma_body_cut(lines, ctx, c, entry, n, latch, offset);
    let mid = spec_trace_state_after(lines, ctx, entry, offset);
    lemma_join_prefixes(lines, ctx, c, s, k, entry, offset, mid);
    crate::model_proofs::operational::prefix::lemma_prefix_state(lines, ctx, s, k + offset, mid);
    lemma_join_prefixes(lines, ctx, c, init, base, s, k, entry);
    lemma_join_prefixes(lines, ctx, c, init, base + k, entry, offset, mid);
    crate::model_proofs::operational::prefix::lemma_prefix_state(lines, ctx, init, base + k, entry);
    crate::model_proofs::operational::prefix::lemma_prefix_state(
        lines,
        ctx,
        init,
        base + k + offset,
        mid,
    );
    mid
}

} // verus!
}
