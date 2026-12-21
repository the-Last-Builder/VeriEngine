//! Execution of the control instructions emitted for `WhileLtU32`. The body may
//! have its own control flow and effects; progress through it is a separate obligation.
use crate::ir::*;
use crate::launch::CmpOp;
use crate::machine::*;
use crate::operational::*;
use vstd::arithmetic::div_mod::*;
use vstd::arithmetic::mul::*;
use vstd::prelude::*;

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

} // verus!
