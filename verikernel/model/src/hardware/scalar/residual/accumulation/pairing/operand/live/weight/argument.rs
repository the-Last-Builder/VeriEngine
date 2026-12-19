//! The second-pass selection, centering and scaling on the same dynamic
//! trace as the exponential and weight. Only the maximum must survive the
//! first selection; all five destinations may be the score register.
use super::*;
use crate::operational::scalar as op;
use envelope::shift;

mod controls;

verus! {

pub ghost struct Wiring {
    pub compare: nat,
    pub maximum: RegF32,
    pub score: RegF32,
    pub present: RegF32,
    pub delta: RegF32,
    pub regs: select::Registers,
}

impl Wiring {
    pub open spec fn choose_score(self) -> KernelInst {
        KernelInst::SelpF32 {
            dst_f: self.present,
            a_f32: F32Operand::Reg { reg: self.maximum },
            b_f: self.score,
            pred: self.regs.mask,
        }
    }

    pub open spec fn subtract(self) -> KernelInst {
        KernelInst::SubRnF32 { dst_f: self.delta, lhs_f: self.present, rhs_f: self.maximum }
    }

    pub open spec fn multiply(self, scale: int) -> KernelInst {
        KernelInst::MulRnF32 {
            dst_f: self.regs.src,
            lhs_f: self.delta,
            rhs_f32: F32Operand::Rounded { value: Constant::InvLog { n: 2 }, bits: scale as u32 },
        }
    }

    pub open spec fn input(self, x: shift::Shift, i: int) -> Input {
        Input { compare: self.compare, regs: self.regs, argument: x.argument(i) }
    }

    /// `n` is the dynamic index of the first select, not its PC. A masked
    /// score must still be readable, but its bits do not enter the shift.
    pub open spec fn fetched(self, r: Run, n: nat, x: shift::Shift, i: int) -> bool {
        let s = r.before(n);
        &&& self.block(r, n, x.scale)
        &&& x.arch == r.ctx.target_arch
        &&& predicate::aligned(r, self.compare, n, self.regs.mask, x.active[i])
        &&& spec_current_f(s, self.maximum) == Ok(x.maximum())
        &&& spec_current_f(s, self.score) matches Ok(word) && (x.active[i] ==> word == x.scores[i])
    }

    /// Only the instruction stream, destination bounds and alias restriction.
    pub open spec fn block(self, r: Run, n: nat, scale: int) -> bool {
        let s = r.before(n);
        let pc = s.pc as int;
        &&& self.present != self.maximum
        &&& self.present.id < s.f.len()
        &&& self.delta.id < s.f.len()
        &&& self.regs.src.id < s.f.len()
        &&& self.regs.exponential.id < s.f.len()
        &&& self.regs.weight.id < s.f.len()
        &&& pc + 4 < r.lines.len()
        &&& r.lines[pc] == (FlatPtxLine::Inst { inst: self.choose_score() })
        &&& r.lines[pc + 1] == (FlatPtxLine::Inst { inst: self.subtract() })
        &&& r.lines[pc + 2] == (FlatPtxLine::Inst { inst: self.multiply(scale) })
        &&& r.lines[pc + 3] == (FlatPtxLine::Inst { inst: self.regs.exp() })
        &&& r.lines[pc + 4] == (FlatPtxLine::Inst { inst: self.regs.select() })
    }

    pub open spec fn executed(self, r: Run, n: nat, x: shift::Shift, i: int) -> bool {
        let s = r.before(n);
        let p = r.before(n + 1);
        let d = r.before(n + 2);
        let a = r.before(n + 3);
        &&& spec_current_p(s, self.regs.mask) == Ok(!x.active[i])
        &&& p == (ThreadState {
            pc: s.pc + 1,
            f: s.f.update(self.present.id as int, Some(x.source(i))),
            ..s
        })
        &&& spec_current_f(p, self.present) == Ok(x.source(i))
        &&& spec_current_f(p, self.maximum) == Ok(x.maximum())
        &&& rounded(r, n + 1, self.subtract(), self.delta, x.delta(i))
        &&& rounded(r, n + 2, self.multiply(x.scale), self.regs.src, x.argument(i))
        &&& spec_current_f(d, self.delta) == Ok(x.delta(i))
        &&& spec_current_f(a, self.regs.src) == Ok(x.argument(i))
        &&& a.pc == s.pc + 3 && a.scalar_ordinal == s.scalar_ordinal + 2
        &&& r.before(n + 5).scalar_ordinal == s.scalar_ordinal + 3
        &&& trace::path(r, n + 5)
    }
}

pub open spec fn rounded(r: Run, j: nat, inst: KernelInst, dst: RegF32, word: int) -> bool {
    let s = r.before(j);
    let result = ScalarResult::Finite(set![word]);
    &&& op::spec_scalar_result(inst, r.ctx.target_arch, s) == Ok(result)
    &&& op::spec_resolve_scalar(result, (r.ctx.scalar_choices)(s.scalar_ordinal)) == Ok(word)
    &&& r.before(j + 1) == (ThreadState {
        pc: s.pc + 1,
        scalar_ordinal: s.scalar_ordinal + 1,
        f: s.f.update(dst.id as int, Some(word)),
        ..s
    })
}

// A projection can repeat a fault. Only use this implication to recover
// the last successful step when the two projections actually differ.
proof fn changed(r: Run, j: nat)
    requires
        r.before(j) != r.before(j + 1),
    ensures
        spec_step(r.lines, r.ctx, r.before(j)) == StepOutcome::Next(r.before(j + 1)),
    decreases j,
{
    hide(spec_step);
    let tail = Run { init: spec_next_state(r.lines, r.ctx, r.init), ..r };
    assert(spec_is_next(r.lines, r.ctx, r.init));
    assert(r.before(j + 1) == tail.before(j));
    if j == 0 {
        assert(tail.before(0) == tail.init);
    } else {
        assert(r.before(j) == tail.before((j - 1) as nat));
        changed(tail, (j - 1) as nat);
    }
}

// The first select needs the predicate *before* we can show it steps.
// Use the comparison history up to its predecessor, never success of the
// select itself. A repeated projection cannot skip the comparison.
proof fn starting_bit(r: Run, def: nat, n: nat, p: Pred, active: bool)
    requires
        predicate::aligned(r, def, n, p, active),
        !predicate::writes(r.lines[r.before(n).pc as int], p),
    ensures
        spec_current_p(r.before(n), p) == Ok(!active),
    decreases n,
{
    hide(spec_trace_state_after);
    hide(op::spec_scalar_word);
    hide(spec_find_label);
    hide(spec_load_global_f32);
    hide(spec_eval_selp_f32);
    hide(spec_read_f32_operand);
    hide(spec_first_uninit_byte);
    hide(cvt_f32_bf16);
    hide(op::spec_resolve_scalar);
    let j = (n - 1) as nat;
    let s = r.before(j);
    if s == r.before(n) {
        starting_bit(r, def, j, p, active);
    } else {
        changed(r, j);
        if j == def {
            assert(r.before(n).p == s.p.update(p.id as int, Some(!active)));
        } else {
            trace::lemma_path(r, j);
            predicate::lemma_aligned(r, def, j, p, active, j);
            assert(!predicate::writes(r.lines[s.pc as int], p));
            if let FlatPtxLine::Inst { inst } = r.lines[s.pc as int] {
                if let KernelInst::SetpU32 { dst_p, .. } = inst {
                    assert(dst_p.id != p.id);
                } else {
                    assert(r.before(n).p == s.p);
                }
            }
        }
    }
}

proof fn first(r: Run, n: nat, w: Wiring, x: shift::Shift, i: int)
    requires
        w.fetched(r, n, x, i),
    ensures
        ({
            let s = r.before(n);
            let p = r.before(n + 1);
            &&& spec_current_p(s, w.regs.mask) == Ok(!x.active[i])
            &&& p == (ThreadState {
                pc: s.pc + 1,
                f: s.f.update(w.present.id as int, Some(x.source(i))),
                ..s
            })
            &&& spec_current_f(p, w.present) == Ok(x.source(i))
            &&& spec_current_f(p, w.maximum) == Ok(x.maximum())
        }),
{
    hide(spec_trace_state_after);
    let s = r.before(n);
    starting_bit(r, w.compare, n, w.regs.mask, x.active[i]);
    assert(spec_is_next(r.lines, r.ctx, s));
    trace::lemma_path(r, n);
    assert(spec_step(r.lines, r.ctx, s) == StepOutcome::Next(r.before(n + 1)));
    assert(w.present.id != w.maximum.id);
}

proof fn commit_rn(r: Run, j: nat, inst: KernelInst, dst: RegF32, word: int)
    requires
        r.before(j).pc < r.lines.len(),
        r.lines[r.before(j).pc as int] == (FlatPtxLine::Inst { inst }),
        op::spec_scalar_dst(inst) == Some(dst),
        dst.id < r.before(j).f.len(),
        op::spec_scalar_result(inst, r.ctx.target_arch, r.before(j)) == Ok(
            ScalarResult::Finite(set![word]),
        ),
    ensures
        rounded(r, j, inst, dst, word),
        spec_current_f(r.before(j + 1), dst) == Ok(word),
{
    hide(spec_step);
    hide(spec_trace_state_after);
    let s = r.before(j);
    let result = ScalarResult::Finite(set![word]);
    assert(result.allows(word));
    op::lemma_resolve_scalar(result, (r.ctx.scalar_choices)(s.scalar_ordinal));
    op::lemma_scalar_step(r.lines, r.ctx, s, inst, dst, j);
    trace::lemma_path(r, j);
    assert(spec_step(r.lines, r.ctx, s) == StepOutcome::Next(r.before(j + 1)));
}

/// Return the independently attained active index for the whole shift.
/// The observed weight here belongs to `i`, not necessarily that index.
pub proof fn lemma_execute(r: Run, n: nat, w: Wiring, x: shift::Shift, span: real, i: int) -> (k:
    int)
    requires
        x.ready(span),
        0 <= i < x.scores.len(),
        w.fetched(r, n, x, i),
    ensures
        0 <= k < x.scores.len() && x.active[k],
        Storage::F32.decode(x.scores[k]) == Storage::F32.decode(x.maximum()),
        envelope::flushed(x.argument(k)).num == 0,
        x.shifted(i),
        w.executed(r, n, x, i),
        ({
            let input = w.input(x, i);
            let active = x.active[i];
            let word = input.word(r, n + 4);
            &&& input.prepared(r, n + 4, active)
            &&& input.issued(r, n + 4, active)
            &&& input.range(x.arch, active).contains(word)
            &&& !active ==> word == 0
            &&& active && Storage::F32.decode(x.scores[i]) == Storage::F32.decode(x.maximum())
                ==> word == 0x3f800000
        }),
{
    hide(spec_step);
    hide(spec_trace_state_after);
    hide(sub_rn_f32);
    hide(mul_rn_f32);
    hide(ex2_approx_ftz_f32);
    hide(envelope::RationalRange::contains);
    let k = x.lemma_shift(span);
    assert(x.shifted(i));
    first(r, n, w, x, i);
    reveal(op::spec_scalar_result);
    commit_rn(r, n + 1, w.subtract(), w.delta, x.delta(i));
    lemma2_to64();
    assert(x.scale as u32 as int == x.scale);
    commit_rn(r, n + 2, w.multiply(x.scale), w.regs.src, x.argument(i));
    let input = w.input(x, i);
    assert forall|j: nat| w.compare < j < n + 3 implies !predicate::writes(
        r.lines[#[trigger] r.before(j).pc as int],
        w.regs.mask,
    ) by {
        if j < n {
            assert(!predicate::writes(r.lines[r.before(j).pc as int], w.regs.mask));
        }
    }
    lemma_issue(input, r, n + 4, x.active[i]);
    k
}

} // verus!
