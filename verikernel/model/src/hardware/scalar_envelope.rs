//! Closed rational output ranges for every permitted SFU word. These bounds
//! are necessary, not a replacement for membership or a proof of existence.
//! In particular an interval crossing the subnormal gap may include values
//! that cannot be returned. Do not round either endpoint to a normal word.
use crate::hardware::scalar::*;
use crate::hardware::*;
use crate::launch::TargetArch;
use verimath_model::analysis::{self, limits, ring};
use verimath_model::opspec::value::*;
use verimath_model::opspec::Storage;
use verimath_model::rounding::*;
use vstd::arithmetic::power2::*;
use vstd::prelude::*;

verus! {

pub ghost struct RationalRange {
    pub lo: SpecRat,
    pub hi: SpecRat,
}

impl RationalRange {
    pub open spec fn dyadic(b: CoreValueRange) -> Self {
        Self { lo: dy_to_rat(b.lo), hi: dy_to_rat(b.hi) }
    }

    pub open spec fn covers(self, z: Cut) -> bool {
        &&& rat_wf(self.lo) && rat_wf(self.hi)
        &&& Cut::point(rat_real(self.lo)).le(z)
        &&& z.le(Cut::point(rat_real(self.hi)))
    }

    /// Rational arithmetic only. Both relative factors are nonnegative
    /// for the selected profiles. The lower endpoint is clamped at +0.
    pub open spec fn widen(self, rel: CoreDy, add: CoreDy) -> Self {
        let r = dy_to_rat(rel);
        let a = dy_to_rat(add);
        Self {
            lo: rat_max(rat_zero(), rat_sub(rat_mul(self.lo, rat_sub(rat_one(), r)), a)),
            hi: rat_add(rat_mul(self.hi, rat_add(rat_one(), r)), a),
        }
    }

    pub open spec fn contains(self, word: int) -> bool {
        let y = binary_value(Storage::F32, word);
        &&& Storage::F32.finite(word)
        &&& word == 0 || 0x00800000 <= word < 0x7f800000
        &&& rat_wf(y) && rat_wf(self.lo) && rat_wf(self.hi)
        &&& rat_le(self.lo, y) && rat_le(y, self.hi)
        &&& rat_real(self.lo) <= Storage::F32.decode(word) <= rat_real(self.hi)
    }

    pub open spec fn inverse(self) -> Self {
        Self { lo: rat_div(rat_one(), self.hi), hi: rat_div(rat_one(), self.lo) }
    }
}

pub open spec fn flushed(a: int) -> SpecRat {
    if a % Storage::F32.sign_bit() < 0x00800000 {
        rat_zero()
    } else {
        binary_value(Storage::F32, a)
    }
}

pub open spec fn ex2_bounds(arch: TargetArch, a: int, b: RationalRange) -> RationalRange {
    let p = spec_hw_profile(arch);
    if flushed(a).num == 0 {
        RationalRange { lo: rat_one(), hi: rat_one() }
    } else {
        b.widen(p.ex2_approx_rel, p.ex2_approx_abs)
    }
}

} // verus!
/// A fallback ideal range needing no approximation certificate. Avoid computing
/// an enormous denominator for large negative F32 inputs: the whole tail fits
/// between zero and the first normal. Tighter certified brackets can bypass it.
pub mod bin {
    use super::*;
    use verimath_model::analysis::{addition, exponential, multiplication};

    use vstd::prelude::*;

    verus! {

/// For x < 128 all nonzero endpoints have exponents in [-126,128].
pub open spec fn ideal_bin(x: SpecRat) -> CoreValueRange {
    let e = x.num / (x.den as int);
    if e < -126 {
        CoreValueRange { lo: CoreDy { m: 0, e: 0 }, hi: CoreDy { m: 1, e: (-126) as i64 } }
    } else {
        let hi = if x.num % (x.den as int) == 0 {
            e
        } else {
            e + 1
        };
        CoreValueRange { lo: CoreDy { m: 1, e: e as i64 }, hi: CoreDy { m: 1, e: hi as i64 } }
    }
}

} // verus!
}

/// `rcp.approx.ftz.f32` of the rounded mass, then explicit `mul.rn.f32`.
/// The enclosure consumes both actual choices. `lemma_nonempty` separately
/// proves that the reciprocal and every following product have a choice.
pub mod normalization {
    use super::*;

    use vstd::prelude::*;

    verus! {

/// Bound on |(N R) D - N| before the multiply rounds, in numerator units.
pub open spec fn reciprocal_charge(arch: TargetArch, n: int, d: int) -> real {
    let h = spec_hw_profile(arch);
    let t = Storage::F32;
    abs(t.decode(n)) * (real_dy(h.rcp_approx_rel) + t.decode(d) * real_dy(h.rcp_approx_abs))
}

/// No division or result-dependent term. The relative multiply allowance
/// applies to the perturbed product, not the ideal quotient.
pub open spec fn radius(arch: TargetArch, n: int, d: int) -> real {
    let h = spec_hw_profile(arch);
    let t = Storage::F32;
    let c = reciprocal_charge(arch, n, d);
    c + real_dy(h.f32_mul_rel) * (abs(t.decode(n)) + c) + t.decode(d) * real_dy(h.f32_subnormal_abs)
}

} // verus!
}

/// Two passes over the same finite, already scaled F32 scores. Establishing
/// how the first pass formed them and that a recomputation supplies those
/// same words in the second pass are separate obligations. All arithmetic
/// below the max is explicitly RN; Ex2 is not assumed deterministic.
pub mod shift {
    use super::*;
    use crate::ir::FlatPtxLine;
    use crate::operational::*;

    use vstd::prelude::*;

    verus! {

pub ghost struct Shift {
    pub arch: TargetArch,
    pub scores: Seq<int>,
    pub active: Seq<bool>,
    pub sentinel: int,
    pub scale: int,
}

impl Shift {
    pub open spec fn finite(self) -> bool {
        &&& self.active.len() == self.scores.len()
        &&& Storage::F32.finite(self.sentinel)
        &&& forall|i: int|
            0 <= i < self.scores.len() ==> Storage::F32.finite(#[trigger] self.scores[i])
    }

    pub open spec fn eligible(self) -> bool {
        let t = Storage::F32;
        &&& self.finite()
        &&& exists|i: int| 0 <= i < self.scores.len() && self.active[i]
        &&& forall|i: int|
            0 <= i < self.scores.len() && #[trigger] self.active[i] ==> t.decode(self.sentinel)
                <= t.decode(self.scores[i])
    }

    /// Active scores lie in [sentinel, sentinel + span]; masked scores need
    /// only be finite. Both span and twice span times the positive scale must
    /// be strictly inside the F32 overflow midpoint. The factor two bounds
    /// the rounded difference by comparison with the finite competitor zero.
    pub open spec fn ready(self, span: real) -> bool {
        let t = Storage::F32;
        &&& self.eligible()
        &&& t.finite(self.scale) && 0real < t.decode(self.scale)
        &&& t.castable(span) && t.castable(2real * span * t.decode(self.scale))
        &&& forall|i: int|
            0 <= i < self.scores.len() && #[trigger] self.active[i] ==> t.decode(self.scores[i])
                <= t.decode(self.sentinel) + span
    }

    /// The masked arm reads the current max in pass one and the final max
    /// in pass two. Only the initial max is loaded from the sentinel.
    pub open spec fn present(self, i: int, maximum: int) -> int {
        if self.active[i] {
            self.scores[i]
        } else {
            maximum
        }
    }

    pub open spec fn prefix(self, n: nat) -> int
        decreases n,
    {
        if n == 0 {
            self.sentinel
        } else {
            let prev = self.prefix((n - 1) as nat);
            let op = max_f32(self.arch, prev, self.present(n - 1, prev));
            choose|w: int| op.allows(w)
        }
    }

    pub open spec fn maximum(self) -> int {
        self.prefix(self.scores.len())
    }

    // The second mask substitutes the maximum, not the sentinel. Even a
    // masked key must have a defined argument before its weight is zeroed.
    pub open spec fn source(self, i: int) -> int {
        self.present(i, self.maximum())
    }

    pub open spec fn delta(self, i: int) -> int {
        let op = sub_rn_f32(self.arch, self.source(i), self.maximum());
        choose|w: int| op.allows(w)
    }

    pub open spec fn argument(self, i: int) -> int {
        let op = mul_rn_f32(self.arch, self.delta(i), self.scale);
        choose|w: int| op.allows(w)
    }

    pub open spec fn shifted(self, i: int) -> bool {
        let t = Storage::F32;
        let x = self.source(i);
        let m = self.maximum();
        let d = self.delta(i);
        let a = self.argument(i);
        let result = ex2_approx_ftz_f32(self.arch, a);
        &&& sub_rn_f32(self.arch, x, m) == ScalarResult::Finite(set![d])
        &&& mul_rn_f32(self.arch, d, self.scale) == ScalarResult::Finite(set![a])
        &&& t.finite(d) && t.decode(d) <= 0real
        &&& t.finite(a) && t.decode(a) <= 0real
        &&& t.decode(x) == t.decode(m) ==> {
            &&& t.decode(d) == 0real
            &&& a == (if x >= t.sign_bit() && m < t.sign_bit() {
                t.sign_bit()
            } else {
                0int
            })
            &&& t.decode(a) == 0real
            &&& flushed(a) == rat_zero()
        }
        &&& exists|y: int| result.allows(y)
        &&& forall|y: int| #[trigger] result.allows(y) && flushed(a).num == 0 ==> y == 0x3f800000
    }
}

} // verus!
    /// Error before Ex2: two RN instructions, input FTZ and change of base.
pub mod drift {
        use super::*;
        use verimath_model::analysis::{addition, exponential, logarithm, positive};
        use verimath_model::rounding::interval::completed;

        use vstd::prelude::*;

        verus! {

pub open spec fn log2_e_word() -> int {
    0x3fb8aa3b
}

pub open spec fn allowance() -> real {
    1real / 4096real
}

} // verus!
    }
}

/// Two adjacent fetches from a supplied thread state. A true mask selects
/// literal +0, not a skipped exponential. The predicate's meaning for the
/// input domain and the reachability of this state are separate obligations.
pub mod weight {
    use super::*;
    use crate::ir::*;
    use crate::operational::{scalar as op, *};

    use vstd::prelude::*;

    verus! {

pub ghost struct Registers {
    pub src: RegF32,
    pub exponential: RegF32,
    pub weight: RegF32,
    pub mask: Pred,
}

impl Registers {
    pub open spec fn exp(self) -> KernelInst {
        KernelInst::Ex2ApproxF32 { dst_f: self.exponential, src_f: self.src, ftz: true }
    }

    pub open spec fn select(self) -> KernelInst {
        KernelInst::SelpF32 {
            dst_f: self.weight,
            a_f32: F32Operand::Bits { bits: 0 },
            b_f: self.exponential,
            pred: self.mask,
        }
    }

    pub open spec fn fetched(self, lines: Seq<FlatPtxLine>, s: ThreadState, a: int) -> bool {
        &&& s.pc + 1 < lines.len()
        &&& lines[s.pc as int] == (FlatPtxLine::Inst { inst: self.exp() })
        &&& lines[s.pc as int + 1] == (FlatPtxLine::Inst { inst: self.select() })
        &&& spec_current_f(s, self.src) == Ok(a)
        &&& self.exponential.id < s.f.len()
    }

    pub open spec fn ready(
        self,
        lines: Seq<FlatPtxLine>,
        s: ThreadState,
        a: int,
        masked: bool,
    ) -> bool {
        &&& self.fetched(lines, s, a)
        &&& self.weight.id < s.f.len()
        &&& spec_current_p(s, self.mask) == Ok(masked)
    }

    pub open spec fn computed(
        self,
        lines: Seq<FlatPtxLine>,
        ctx: ThreadContext,
        s: ThreadState,
        a: int,
    ) -> bool {
        let mid = spec_next_state(lines, ctx, s);
        let raw = mid.f[self.exponential.id as int]->Some_0;
        let result = ex2_approx_ftz_f32(ctx.target_arch, a);
        &&& spec_step(lines, ctx, s) == StepOutcome::Next(mid)
        &&& mid == (ThreadState {
            pc: s.pc + 1,
            scalar_ordinal: s.scalar_ordinal + 1,
            f: s.f.update(self.exponential.id as int, Some(raw)),
            ..s
        })
        &&& spec_current_f(mid, self.exponential) == Ok(raw)
        &&& op::spec_scalar_result(self.exp(), ctx.target_arch, s) == Ok(result)
        &&& op::spec_resolve_scalar(result, (ctx.scalar_choices)(s.scalar_ordinal)) == Ok(raw)
        &&& result.allows(raw)
    }

    /// All three F32 handles may alias. Read the raw word before the select
    /// overwrites it, and the selected word only from the second commit.
    pub open spec fn committed(
        self,
        lines: Seq<FlatPtxLine>,
        ctx: ThreadContext,
        s: ThreadState,
        a: int,
        masked: bool,
    ) -> bool {
        let mid = spec_next_state(lines, ctx, s);
        let out = spec_next_state(lines, ctx, mid);
        let raw = mid.f[self.exponential.id as int]->Some_0;
        let word = out.f[self.weight.id as int]->Some_0;
        &&& self.computed(lines, ctx, s, a)
        &&& spec_current_p(mid, self.mask) == Ok(masked)
        &&& word == (if masked {
            0int
        } else {
            raw
        })
        &&& spec_step(lines, ctx, mid) == StepOutcome::Next(out)
        &&& out == (ThreadState {
            pc: s.pc + 2,
            scalar_ordinal: s.scalar_ordinal + 1,
            f: mid.f.update(self.weight.id as int, Some(word)),
            ..mid
        })
        &&& spec_current_f(out, self.weight) == Ok(word)
    }

    pub open spec fn bounded(
        self,
        lines: Seq<FlatPtxLine>,
        ctx: ThreadContext,
        s: ThreadState,
        a: int,
        masked: bool,
        b: RationalRange,
    ) -> bool {
        let mid = spec_next_state(lines, ctx, s);
        let out = spec_next_state(lines, ctx, mid);
        let raw = mid.f[self.exponential.id as int]->Some_0;
        let word = out.f[self.weight.id as int]->Some_0;
        &&& ex2_bounds(ctx.target_arch, a, b).contains(raw)
        &&& flushed(a).num == 0 ==> raw == 0x3f800000
        &&& selected_bounds(ctx.target_arch, a, masked, b).contains(word)
    }
}

pub open spec fn selected_bounds(
    arch: TargetArch,
    a: int,
    masked: bool,
    b: RationalRange,
) -> RationalRange {
    if masked {
        RationalRange { lo: rat_zero(), hi: rat_zero() }
    } else {
        ex2_bounds(arch, a, b)
    }
}

} // verus!
}
