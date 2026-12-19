//! F32 reaching definitions on a concrete single-thread prefix.
use super::*;
use crate::counted_loop;
use crate::operational::scalar as op;

pub mod ideal;

verus! {

/// Only used on successful steps. A write is identified by its destination,
/// never by a difference between the two register files.
pub open spec fn destination(line: FlatPtxLine) -> Option<RegF32> {
    match line {
        FlatPtxLine::Inst { inst } => match inst {
            KernelInst::MovF32 { dst_f, .. }
            | KernelInst::SelpF32 { dst_f, .. }
            | KernelInst::LdGlobalF32 { dst_f, .. }
            | KernelInst::LdGlobalBf16ToF32 { dst_f, .. } => Some(dst_f),
            _ => op::spec_scalar_dst(inst),
        },
        _ => None,
    }
}

/// Open at both ends: the consumer reads before writing its destination.
pub open spec fn clear(r: Run, def: nat, use_at: nat, reg: RegF32) -> bool {
    &&& def < use_at
    &&& forall|j: nat|
        def < j < use_at ==> destination(r.lines[#[trigger] r.before(j).pc as int]) != Some(reg)
}

pub open spec fn path(r: Run, end: nat) -> bool {
    &&& counted_loop::next_prefix(r.lines, r.ctx, r.init, end, r.before(end))
    &&& forall|j: nat|
        j < end ==> #[trigger] spec_step(r.lines, r.ctx, r.before(j)) == StepOutcome::Next(
            r.before(j + 1),
        )
}

/// A successful fetch rules out stuttering at every earlier projection.
pub proof fn lemma_path(r: Run, n: nat)
    requires
        spec_is_next(r.lines, r.ctx, r.before(n)),
    ensures
        path(r, n + 1),
    decreases n,
{
    hide(spec_step);
    let t = spec_next_state(r.lines, r.ctx, r.init);
    let tail = Run { init: t, ..r };
    assert(spec_is_next(r.lines, r.ctx, r.init));
    assert(tail.before(0) == t);
    assert(r.before(n + 1) == tail.before(n));
    if n > 0 {
        lemma_path(tail, (n - 1) as nat);
    }
    assert(counted_loop::next_prefix(r.lines, r.ctx, t, n, tail.before(n)));
    assert forall|j: nat| j < n + 1 implies #[trigger] spec_step(r.lines, r.ctx, r.before(j))
        == StepOutcome::Next(r.before(j + 1)) by {
        assert(r.before(j + 1) == tail.before(j));
        if j > 0 {
            let i = (j - 1) as nat;
            assert(r.before(j) == tail.before(i));
            assert(spec_step(r.lines, r.ctx, tail.before(i)) == StepOutcome::Next(
                tail.before(i + 1),
            ));
        }
    }
}

// Check the frame against the actual transfer, including both BF16 pairs,
// scalar arithmetic, all non-F32 destinations, and control flow.
proof fn frame_step(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    s: ThreadState,
    t: ThreadState,
    reg: RegF32,
)
    requires
        spec_step(lines, ctx, s) == StepOutcome::Next(t),
        destination(lines[s.pc as int]) != Some(reg),
    ensures
        spec_current_f(t, reg) == spec_current_f(s, reg),
{
    hide(op::spec_scalar_word);
    hide(op::spec_scalar_dst);
    hide(spec_find_label);
    hide(spec_load_global_f32);
    hide(spec_eval_selp_f32);
    hide(spec_read_f32_operand);
    hide(spec_first_uninit_byte);
    hide(cvt_f32_bf16);
    hide(op::spec_resolve_scalar);
    if let FlatPtxLine::Inst { inst } = lines[s.pc as int] {
        match inst {
            KernelInst::MovF32 { .. }
            | KernelInst::SelpF32 { .. }
            | KernelInst::LdGlobalF32 { .. }
            | KernelInst::LdGlobalBf16ToF32 { .. } => {},
            _ => {
                if op::spec_scalar_dst(inst) is None {
                    assert(t.f == s.f);
                }
            },
        }
    }
}

/// Carry up to the consumer's entry without requiring it to execute.
pub proof fn lemma_carry(r: Run, def: nat, use_at: nat, reg: RegF32, j: nat)
    requires
        clear(r, def, use_at, reg),
        forall|i: nat|
            def < i < use_at ==> #[trigger] spec_step(r.lines, r.ctx, r.before(i))
                == StepOutcome::Next(r.before(i + 1)),
        def < j <= use_at,
    ensures
        spec_current_f(r.before(j), reg) == spec_current_f(r.before(use_at), reg),
    decreases use_at - j,
{
    hide(spec_step);
    hide(spec_trace_state_after);
    if j < use_at {
        frame_step(r.lines, r.ctx, r.before(j), r.before(j + 1), reg);
        lemma_carry(r, def, use_at, reg, j + 1);
    }
}

} // verus!
