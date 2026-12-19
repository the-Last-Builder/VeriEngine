//! Execution of the control instructions emitted for `WhileLtU32`. The body may
//! have its own control flow and effects; progress through it is a separate obligation.
use crate::ir::*;
use crate::launch::CmpOp;
use crate::machine::*;
use crate::operational::*;
use vstd::arithmetic::div_mod::*;
use vstd::arithmetic::mul::*;
use vstd::prelude::*;

mod controls;
pub mod iterations;

verus! {

/// PCs in the full line sequence. `latch` points to the increment, not the branch.
pub ghost struct CountedLoop {
    pub header: nat,
    pub latch: nat,
    pub label: u32,
    pub iv: Reg32,
    pub limit: Reg32,
    pub cond_pred: Pred,
    pub step: u32,
}

pub open spec fn loop_layout(lines: Seq<FlatPtxLine>, c: CountedLoop) -> bool {
    let exit = (c.label + 1) as u32;
    &&& c.label < u32::MAX
    &&& c.header + 3 <= c.latch
    &&& c.latch + 2 < lines.len()
    &&& lines[c.header as int] == (FlatPtxLine::Label { id: c.label })
    &&& lines[c.header as int + 1] == (FlatPtxLine::Inst {
        inst: KernelInst::SetpU32 {
            dst_p: c.cond_pred,
            op: CmpOp::Lt,
            lhs_r: c.iv,
            rhs_u32: U32Operand::Reg { reg: c.limit },
        },
    })
    &&& lines[c.header as int + 2] == (FlatPtxLine::BranchIf {
        pred: c.cond_pred,
        negated: true,
        target_label: exit,
    })
    &&& lines[c.latch as int] == (FlatPtxLine::Inst {
        inst: KernelInst::AddU32 {
            dst_r: c.iv,
            lhs_r: c.iv,
            rhs_u32: U32Operand::Imm { val: c.step },
        },
    })
    &&& lines[c.latch as int + 1] == (FlatPtxLine::Branch { target_label: c.label })
    &&& lines[c.latch as int + 2] == (FlatPtxLine::Label { id: exit })
}

/// Place a lowered statement sequence anywhere, including inside another loop.
pub proof fn lemma_lowered_loop_layout(
    before: Seq<FlatPtxLine>,
    body: Seq<KernelStmt>,
    after: Seq<FlatPtxLine>,
    start: nat,
)
    requires
        body.len() > 0,
        body[0] is WhileLtU32,
        start < u32::MAX,
    ensures
        match body[0] {
            KernelStmt::WhileLtU32 { iv, limit, cond_pred, step, body: inner, .. } => loop_layout(
                before + spec_lower_body(body, start) + after,
                CountedLoop {
                    header: before.len(),
                    latch: before.len() + 3 + spec_lower_body(inner@, start + 2).len(),
                    label: start as u32,
                    iv,
                    limit,
                    cond_pred,
                    step,
                },
            ),
            _ => false,
        },
{
}

proof fn lemma_label_pc(lines: Seq<FlatPtxLine>, id: u32, pc: nat)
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

/// Unlike `spec_trace_ends`, there is no restriction on the next step at `end`.
pub open spec fn next_prefix(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    s: ThreadState,
    n: nat,
    end: ThreadState,
) -> bool
    decreases n,
{
    if n == 0 {
        s == end
    } else {
        match spec_step(lines, ctx, s) {
            StepOutcome::Next(t) => next_prefix(lines, ctx, t, (n - 1) as nat, end),
            _ => false,
        }
    }
}

/// On a successful prefix, count dynamic steps in the body, including nested loops.
pub open spec fn body_steps(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    c: CountedLoop,
    s: ThreadState,
    n: nat,
) -> nat
    decreases n,
{
    if n == 0 {
        0
    } else {
        (if c.header + 3 <= s.pc < c.latch {
            1nat
        } else {
            0nat
        }) + body_steps(lines, ctx, c, spec_next_state(lines, ctx, s), (n - 1) as nat)
    }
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

pub open spec fn loop_registers(c: CountedLoop, s: ThreadState, x: int, bound: int) -> bool {
    &&& spec_state_well_formed(s)
    &&& c.cond_pred.id < s.p.len()
    &&& c.iv.id < s.r.len()
    &&& c.limit.id < s.r.len()
    &&& s.r[c.iv.id as int] == Some(x)
    &&& s.r[c.limit.id as int] == Some(bound)
}

pub open spec fn silent_step(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    s: ThreadState,
    t: ThreadState,
) -> bool {
    &&& spec_step(lines, ctx, s) == StepOutcome::Next(t)
    &&& forall|i: nat| #[trigger] spec_step_mem_event(lines, ctx, s, i) == None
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

/// Mathematical ceiling of the positive distance divided by the stride.
pub open spec fn trips(x: int, bound: int, step: int) -> nat
    recommends
        step > 0,
{
    if x >= bound {
        0
    } else {
        1 + ((bound - x - 1) / step) as nat
    }
}

/// No machine operation or hypothesis about execution enters this bound.
pub open spec fn final_iv(x: int, bound: int, step: int) -> int
    recommends
        step > 0,
{
    x + step * trips(x, bound, step)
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

/// All `n` successful steps must be inside the body, ending just before the
/// increment. Only the values needed by the loop must survive the body.
pub open spec fn body_run(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    c: CountedLoop,
    entry: ThreadState,
    n: nat,
    end: ThreadState,
) -> bool {
    &&& next_prefix(lines, ctx, entry, n, end)
    &&& body_steps(lines, ctx, c, entry, n) == n
    &&& end.pc == c.latch
    &&& end.r[c.iv.id as int] == entry.r[c.iv.id as int]
    &&& end.r[c.limit.id as int] == entry.r[c.limit.id as int]
}

/// A local proof obligation at each reachable body entry. The context and its
/// choice stream stay fixed. No header, latch or exit transfer is supplied here.
pub open spec fn body_progress(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    c: CountedLoop,
    init: ThreadState,
    bound: int,
) -> bool {
    forall|k: nat, entry: ThreadState, x: int|
        #![trigger next_prefix(lines, ctx, init, k, entry), loop_registers(c, entry, x, bound)]
        next_prefix(lines, ctx, init, k, entry) && entry.pc == c.header + 3 && loop_registers(
            c,
            entry,
            x,
            bound,
        ) && x < bound && entry.p[c.cond_pred.id as int] == Some(true) ==> exists|
            n: nat,
            end: ThreadState,
        | #[trigger]
            body_run(lines, ctx, c, entry, n, end)
}

/// Execute through the exit label, not the following instruction. To start
/// directly at a header take `init = s` and `k = 0`. Otherwise `k` is the
/// prefix already executed, used only to restrict the local body obligation.
pub proof fn lemma_counted_loop(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    c: CountedLoop,
    init: ThreadState,
    k: nat,
    s: ThreadState,
    x: int,
    bound: int,
) -> (run: (nat, ThreadState))
    requires
        spec_labels_unique(lines),
        loop_layout(lines, c),
        next_prefix(lines, ctx, init, k, s),
        s.pc == c.header,
        loop_registers(c, s, x, bound),
        c.step > 0,
        final_iv(x, bound, c.step as int) <= u32::MAX,
        x < bound && c.header + 3 < c.latch ==> body_progress(lines, ctx, c, init, bound),
    ensures
        ({
            let (n, end) = run;
            let y = final_iv(x, bound, c.step as int);
            &&& next_prefix(lines, ctx, s, n, end)
            &&& end.pc == c.latch + 3
            &&& loop_registers(c, end, y, bound)
            &&& end.p[c.cond_pred.id as int] == Some(false)
            &&& bound <= y
            &&& x < bound ==> y < bound + c.step
            &&& n == 5 * trips(x, bound, c.step as int) + 4 + body_steps(lines, ctx, c, s, n)
            &&& x >= bound ==> n == 4
            &&& c.header + 3 == c.latch ==> n == 5 * trips(x, bound, c.step as int) + 4
        }),
    decreases trips(x, bound, c.step as int),
{
    hide(spec_step);
    hide(silent_step);
    hide(body_progress);
    hide(loop_layout);
    lemma_loop_header(lines, ctx, c, s, x, bound);
    if x >= bound {
        (4nat, spec_with_pc(spec_set_p(s, c.cond_pred.id, false), c.latch + 3))
    } else {
        lemma_trip_progress(x, bound, c.step as int);
        let entry = spec_with_pc(spec_set_p(s, c.cond_pred.id, true), c.header + 3);
        lemma_join_prefixes(lines, ctx, c, init, k, s, 3, entry);
        assert(entry.p[c.cond_pred.id as int] == Some(true));
        assert(c.header + 3 <= c.latch && c.latch + 2 < lines.len()) by {
            reveal(loop_layout);
        }
        assert(exists|n: nat, end: ThreadState| #[trigger] body_run(lines, ctx, c, entry, n, end))
            by {
            if c.header + 3 == c.latch {
                assert(body_run(lines, ctx, c, entry, 0, entry));
            } else {
                reveal(body_progress);
            }
        }
        let (n, latch) = choose|n: nat, end: ThreadState| body_run(lines, ctx, c, entry, n, end);
        lemma_prefix_properties(lines, ctx, c, entry, n, latch);
        lemma_loop_latch(lines, ctx, c, latch, x, bound);
        assert(0 <= x < 4294967296);
        assert(c.iv.id != c.limit.id);
        assert(spec_wrap32(x + c.step) == x + c.step);
        let next = spec_with_pc(spec_set_r(latch, c.iv.id, x + c.step), c.header);
        lemma_join_prefixes(lines, ctx, c, entry, n, latch, 2, next);
        lemma_join_prefixes(lines, ctx, c, s, 3, entry, n + 2, next);
        lemma_join_prefixes(lines, ctx, c, init, k, s, n + 5, next);
        let (m, end) = lemma_counted_loop(lines, ctx, c, init, k + n + 5, next, x + c.step, bound);
        lemma_join_prefixes(lines, ctx, c, s, n + 5, next, m, end);
        (n + 5 + m, end)
    }
}

} // verus!
