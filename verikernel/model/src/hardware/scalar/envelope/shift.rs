//! Two passes over the same finite, already scaled F32 scores. Establishing
//! how the first pass formed them and that a recomputation supplies those
//! same words in the second pass are separate obligations. All arithmetic
//! below the max is explicitly RN; Ex2 is not assumed deterministic.
use super::*;
use crate::ir::FlatPtxLine;
use crate::operational::*;

mod controls;
 pub mod drift;

verus! {

pub ghost struct Shift {
    pub arch: TargetArch,
    pub scores: Seq<int>,
    pub active: Seq<bool>,
    pub sentinel: int,
    pub scale: int,
}

// Choice only names the result. Each use below proves a singleton, hence
// existence and agreement with *every* result permitted by the instruction.
proof fn singleton(op: ScalarResult, word: int)
    requires
        op == ScalarResult::Finite(set![word]),
    ensures
        (choose|w: int| op.allows(w)) == word,
{
    assert(op.allows(word));
    assert(exists|w: int| op.allows(w));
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

    /// -1 denotes the initial sentinel. Unlike the final active witness,
    /// this invariant applies even before the first active key.
    pub proof fn lemma_prefix(self, n: nat) -> (k: int)
        requires
            self.finite(),
            n <= self.scores.len(),
        ensures
            ({
                let t = Storage::F32;
                let m = self.prefix(n);
                &&& t.finite(m)
                &&& t.decode(self.sentinel) <= t.decode(m)
                &&& forall|i: int|
                    0 <= i < n && #[trigger] self.active[i] ==> t.decode(self.scores[i])
                        <= t.decode(m)
                &&& (k == -1 && m == self.sentinel) || (0 <= k < n && self.active[k] && m
                    == self.scores[k])
                &&& n > 0 ==> {
                    let prev = self.prefix((n - 1) as nat);
                    &&& max_f32(self.arch, prev, self.present(n - 1, prev)) == ScalarResult::Finite(
                        set![m],
                    )
                    &&& !self.active[n - 1] ==> m == prev
                }
            }),
        decreases n,
    {
        hide(max_f32);
        if n == 0 {
            -1int
        } else {
            let j = n - 1;
            let k = self.lemma_prefix(j as nat);
            let prev = self.prefix(j as nat);
            let x = self.present(j, prev);
            let m = rounding::lemma_max_singleton(self.arch, prev, x);
            singleton(max_f32(self.arch, prev, x), m);
            assert(self.prefix(n) == m);
            assert forall|i: int|
                0 <= i < n && #[trigger] self.active[i] implies Storage::F32.decode(self.scores[i])
                <= Storage::F32.decode(m) by {
                if i < j {
                    assert(Storage::F32.decode(self.scores[i]) <= Storage::F32.decode(prev));
                }
            }
            if m == prev {
                k
            } else {
                j
            }
        }
    }

    /// An active key attains the decoded maximum, even if the winning word
    /// was the sentinel or a zero encoding different from that key's.
    pub proof fn lemma_maximum(self) -> (k: int)
        requires
            self.eligible(),
        ensures
            0 <= k < self.scores.len(),
            self.active[k],
            Storage::F32.finite(self.maximum()),
            Storage::F32.decode(self.scores[k]) == Storage::F32.decode(self.maximum()),
            forall|i: int|
                0 <= i < self.scores.len() && #[trigger] self.active[i] ==> Storage::F32.decode(
                    self.scores[i],
                ) <= Storage::F32.decode(self.maximum()),
    {
        hide(max_f32);
        let k = self.lemma_prefix(self.scores.len());
        if k == -1 {
            choose|i: int| 0 <= i < self.scores.len() && self.active[i]
        } else {
            k
        }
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

    /// The returned local index and the arguments discharge the numerical
    /// premises of operand::live::weight. No run, raw outcome or choice stream
    /// is needed. Binding these words to fetched operands is separate.
    pub proof fn lemma_shift(self, span: real) -> (k: int)
        requires
            self.ready(span),
        ensures
            0 <= k < self.scores.len(),
            self.active[k],
            Storage::F32.decode(self.scores[k]) == Storage::F32.decode(self.maximum()),
            forall|i: int| 0 <= i < self.scores.len() ==> #[trigger] self.shifted(i),
            Storage::F32.decode(self.argument(k)) == 0real,
            flushed(self.argument(k)).num == 0,
            ex2_approx_ftz_f32(self.arch, self.argument(k)).allows(0x3f800000),
    {
        hide(max_f32);
        hide(sub_rn_f32);
        hide(mul_rn_f32);
        hide(ex2_approx_ftz_f32);
        let k = self.lemma_maximum();
        assert forall|i: int| 0 <= i < self.scores.len() implies #[trigger] self.shifted(i) by {
            let t = Storage::F32;
            let x = self.source(i);
            let m = self.maximum();
            assert(-span <= t.decode(x) - t.decode(m) <= 0real);
            let d = rounding::binary::lemma_sub_singleton(self.arch, x, m);
            singleton(sub_rn_f32(self.arch, x, m), d);
            assert(self.delta(i) == d);
            lemma_zero(false);
            lemma_zero(true);
            lemma_layout(d);
            // The nearest-even inequality against +0 bounds both the sign
            // and magnitude, including differences rounding to either zero.
            let exact = t.decode(x) - t.decode(m);
            assert(abs(t.decode(d) - exact) <= abs(t.decode(0) - exact));
            assert(-2real * span <= t.decode(d) <= 0real);
            product_range(span, t.decode(d), t.decode(self.scale));
            let a = rounding::binary::lemma_mul_singleton(self.arch, d, self.scale);
            singleton(mul_rn_f32(self.arch, d, self.scale), a);
            assert(self.argument(i) == a);
            let product = t.decode(d) * t.decode(self.scale);
            assert(abs(t.decode(a) - product) <= abs(t.decode(0) - product));
            assert(t.decode(a) <= 0real);
            if exact == 0real {
                lemma_significand(self.scale);
                lemma_layout(a);
                assert(product == 0real);
                assert(a == 0 || a == t.sign_bit());
                assert(flushed(a) == rat_zero());
            }
            ex2::existence::lemma_nonpositive(self.arch, a);
            assert forall|y: int| #[trigger]
                ex2_approx_ftz_f32(self.arch, a).allows(y) && flushed(a).num == 0 implies y
                == 0x3f800000 by {
                lemma_ex2_bin(self.arch, a, y);
            }
        }
        assert(self.shifted(k));
        k
    }

    /// With the two fetches bound to the computed argument, any allowed
    /// Ex2 choice gives +1 at an active maximum and selection gives +0 on
    /// masked keys. The raw Ex2 executes on both paths.
    pub proof fn lemma_weight(
        self,
        span: real,
        i: int,
        lines: Seq<FlatPtxLine>,
        ctx: ThreadContext,
        s: ThreadState,
        regs: weight::Registers,
    )
        requires
            self.ready(span),
            0 <= i < self.scores.len(),
            ctx.target_arch == self.arch,
            regs.ready(lines, s, self.argument(i), !self.active[i]),
        ensures
            regs.committed(lines, ctx, s, self.argument(i), !self.active[i]),
            regs.bounded(
                lines,
                ctx,
                s,
                self.argument(i),
                !self.active[i],
                RationalRange::dyadic(bin::ideal_bin(flushed(self.argument(i)))),
            ),
            ({
                let mid = spec_next_state(lines, ctx, s);
                let out = spec_next_state(lines, ctx, mid);
                let word = out.f[regs.weight.id as int]->Some_0;
                &&& !self.active[i] ==> word == 0
                &&& self.active[i] && Storage::F32.decode(self.scores[i]) == Storage::F32.decode(
                    self.maximum(),
                ) ==> word == 0x3f800000
            }),
    {
        hide(crate::operational::spec_step);
        hide(ex2_approx_ftz_f32);
        self.lemma_shift(span);
        assert(self.shifted(i));
        ex2::existence::lemma_weight(lines, ctx, s, regs, self.argument(i), !self.active[i]);
    }
}

proof fn product_range(span: real, d: real, scale: real)
    requires
        -2real * span <= d <= 0real,
        scale > 0real,
        Storage::F32.castable(2real * span * scale),
    ensures
        d * scale <= 0real,
        Storage::F32.castable(d * scale),
        d == 0real ==> d * scale == 0real,
{
    assert(-(2real * span * scale) <= d * scale <= 0real) by (nonlinear_arith)
        requires
            -2real * span <= d <= 0real,
            scale > 0real,
    ;
}

} // verus!
