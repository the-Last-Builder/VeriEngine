//! Isolated PTX scalar instructions on finite operands. RN here requires an explicit `.rn`;
//! these relations do not cover contraction or reassociation of unqualified add/sub/mul.
//! The PTX arithmetic rules and the selected profile's error bounds are model assumptions,
//! not a proof about the assembler or silicon.
//!
//! Read a scalar relation as a question about a proposed output word, not as a
//! recipe for computing it. Fix the launch target and source words first. Show
//! some result is allowed, then account for every allowed result. In PTX execution
//! `spec_resolve_scalar` can honor any allowed request for explicit F32 RN
//! add/sub/mul/FMA, F32 max, FTZ ex2 and reciprocal, and BF16 store narrowing.
//!
//! The examples at the end check particular bit patterns. For general F32 proofs
//! see `verimath_model::rounding` for `rn_cell` and finite code geometry,
//! then `rounding` for FMA and max and `rounding::binary` for add/sub/mul.
use super::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::Storage;
use verimath_model::rounding::*;
use vstd::arithmetic::power2::*;

pub use super::scalar_envelope as envelope;

verus! {

/// A finite result admits **every** member, not a preferred witness. Exceptional means a
/// definite nonfinite result; Unsupported includes nonfinite inputs and gaps in the model.
pub ghost enum ScalarResult {
    Finite(Set<int>),
    Exceptional,
    Unsupported,
}

impl ScalarResult {
    // An inconsistent filter is a gap, not success with no outcomes to check.
    // The enum alone does not enforce this: the PTX resolver also rejects a
    // directly constructed empty Finite. Neither fault variant allows a word.
    pub open spec fn from_codes(bits: Set<int>) -> Self {
        if exists|b: int| bits.contains(b) {
            Self::Finite(bits)
        } else {
            Self::Unsupported
        }
    }

    pub open spec fn allows(self, bits: int) -> bool {
        self matches Self::Finite(codes) && codes.contains(bits)
    }
}

// Follow 1 + 2^-24 in `rounding_and_contraction`. Both inputs are finite
// and the exact sum is castable. The two neighbors 0x3f800000 and 0x3f800001
// are each 2^-24 away: both fit the error budget, but only the first is even.
// A word must pass both the cell test and the budget test.
pub open spec fn add_rn_f32(arch: TargetArch, a: int, b: int) -> ScalarResult {
    let t = Storage::F32;
    let p = spec_hw_profile(arch);
    let x = rat_add(binary_value(t, a), binary_value(t, b));
    if !t.finite(a) || !t.finite(b) {
        ScalarResult::Unsupported
    } else if !t.castable(x.num as real / x.den as real) {
        ScalarResult::Exceptional
    } else {
        let neg_zero = a >= t.sign_bit() && b >= t.sign_bit();
        ScalarResult::from_codes(
            Set::range(0, 0x100000000).filter(
                |y: int|
                    rn_cell(t, y, x, neg_zero) && spec_hw_f32_round_axiom(
                        binary_value(t, y),
                        x,
                        p.f32_add_rel,
                        p.f32_subnormal_abs,
                    ),
            ),
        )
    }
}

// Negate the word, not just its rational value: -0 minus +0 adds two
// negative zeros, whereas -0 minus -0 adds opposite signs and returns +0.
pub open spec fn sub_rn_f32(arch: TargetArch, a: int, b: int) -> ScalarResult {
    let sign = Storage::F32.sign_bit();
    if !Storage::F32.finite(b) {
        ScalarResult::Unsupported
    } else {
        add_rn_f32(
            arch,
            a,
            if b >= sign {
                b - sign
            } else {
                b + sign
            },
        )
    }
}

pub open spec fn mul_rn_f32(arch: TargetArch, a: int, b: int) -> ScalarResult {
    let t = Storage::F32;
    let p = spec_hw_profile(arch);
    let x = rat_mul(binary_value(t, a), binary_value(t, b));
    if !t.finite(a) || !t.finite(b) {
        ScalarResult::Unsupported
    } else if !t.castable(x.num as real / x.den as real) {
        ScalarResult::Exceptional
    } else {
        // With an exact zero factor, XOR retains the sign that the rational lost.
        let neg_zero = (a >= t.sign_bit()) != (b >= t.sign_bit());
        ScalarResult::from_codes(
            Set::range(0, 0x100000000).filter(
                |y: int|
                    rn_cell(t, y, x, neg_zero) && spec_hw_f32_round_axiom(
                        binary_value(t, y),
                        x,
                        p.f32_mul_rel,
                        p.f32_subnormal_abs,
                    ),
            ),
        )
    }
}

/// `fma.rn.f32` has no intermediate rounding or product overflow check.
/// For example, twice the largest finite F32 minus that same value fits,
/// though a separate multiply by two would already be Exceptional. For exact
/// zero, use -0 only when both product and addend have negative signs.
pub open spec fn fma_rn_f32(arch: TargetArch, a: int, b: int, c: int) -> ScalarResult {
    let t = Storage::F32;
    let p = spec_hw_profile(arch);
    let x = rat_add(rat_mul(binary_value(t, a), binary_value(t, b)), binary_value(t, c));
    if !t.finite(a) || !t.finite(b) || !t.finite(c) {
        ScalarResult::Unsupported
    } else if !t.castable(x.num as real / x.den as real) {
        ScalarResult::Exceptional
    } else {
        let neg_zero = ((a >= t.sign_bit()) != (b >= t.sign_bit())) && c >= t.sign_bit();
        ScalarResult::from_codes(
            Set::range(0, 0x100000000).filter(
                |y: int|
                    rn_cell(t, y, x, neg_zero) && spec_hw_f32_round_axiom(
                        binary_value(t, y),
                        x,
                        p.f32_fma_rel,
                        p.f32_subnormal_abs,
                    ),
            ),
        )
    }
}

/// `max.f32` orders +0 above -0. No rounding and no FTZ.
pub open spec fn max_f32(arch: TargetArch, a: int, b: int) -> ScalarResult {
    let t = Storage::F32;
    let x = binary_value(t, a);
    let y = binary_value(t, b);
    let m = if rat_lt(x, y) || (a == t.sign_bit() && b == 0) {
        b
    } else {
        a
    };
    if t.finite(a) && t.finite(b) && spec_hw_f32_finite(spec_hw_profile(arch), binary_value(t, m)) {
        ScalarResult::Finite(set![m])
    } else {
        ScalarResult::Unsupported
    }
}

// Narrowing changes the grid and its outer midpoint. A finite F32 can
// overflow BF16 despite the shared exponent width. The sign of an input
// zero comes from the original F32 word, not the decoded rational.
pub open spec fn cvt_rn_bf16_f32(arch: TargetArch, a: int) -> ScalarResult {
    let t = Storage::Bf16;
    let x = binary_value(Storage::F32, a);
    if !Storage::F32.finite(a) {
        ScalarResult::Unsupported
    } else if !t.castable(x.num as real / x.den as real) {
        ScalarResult::Exceptional
    } else {
        ScalarResult::from_codes(
            Set::range(0, 0x10000).filter(
                |y: int|
                    rn_cell(t, y, x, a >= Storage::F32.sign_bit()) && spec_hw_bf16_cast_axiom(
                        spec_hw_profile(arch),
                        x,
                        binary_value(t, y),
                    ),
            ),
        )
    }
}

/// BF16 and F32 share the sign and exponent fields. Widening appends 16 zero fraction bits.
pub open spec fn cvt_f32_bf16(arch: TargetArch, a: int) -> ScalarResult {
    let y = a * 0x10000;
    if Storage::Bf16.finite(a) && spec_hw_f32_finite(
        spec_hw_profile(arch),
        binary_value(Storage::F32, y),
    ) {
        ScalarResult::Finite(set![y])
    } else {
        ScalarResult::Unsupported
    }
}

/// `cvt.rn.bf16x2.f32` packs the first source into the high half.
/// Check the halves independently, not as one F32 number. Unsupported on
/// either side takes precedence over a known overflow on the other side.
pub open spec fn cvt_rn_bf16x2_f32(arch: TargetArch, hi: int, lo: int) -> ScalarResult {
    match (cvt_rn_bf16_f32(arch, hi), cvt_rn_bf16_f32(arch, lo)) {
        (ScalarResult::Unsupported, _)
        | (_, ScalarResult::Unsupported) => ScalarResult::Unsupported,
        (ScalarResult::Finite(h), ScalarResult::Finite(l)) => ScalarResult::from_codes(
            Set::range(0, 0x100000000).filter(
                |y: int| h.contains(y / 0x10000) && l.contains(y % 0x10000),
            ),
        ),
        _ => ScalarResult::Exceptional,
    }
}

/// The SFU profiles enclose the final (flushed) result. Keep every +0 or positive normal
/// in the enclosure; the additive error is not permission to return a subnormal.
/// This half-open range starts at the smallest normal and excludes +infinity.
/// Flush-to-zero (FTZ) on the *input* is handled separately by each operation.
pub open spec fn ftz_outputs() -> Set<int> {
    Set::range(0x00800000, 0x7f800000).insert(0)
}

/// `rcp.approx.ftz.f32`: zero and flushed inputs yield signed infinity. The target bound
/// covers only positive denominators. Even the smallest positive normal has inverse 2^126,
/// so this range stays clear of overflow. Test magnitude before sign: a
/// negative subnormal flushes to -0 (Exceptional reciprocal), whereas a
/// negative normal lies outside the profile (Unsupported).
pub open spec fn rcp_approx_ftz_f32(arch: TargetArch, a: int) -> ScalarResult {
    let t = Storage::F32;
    if !t.finite(a) {
        ScalarResult::Unsupported
    } else if a % t.sign_bit() < 0x00800000 {
        ScalarResult::Exceptional
    } else if a >= t.sign_bit() {
        ScalarResult::Unsupported
    } else {
        ScalarResult::from_codes(
            ftz_outputs().filter(
                |y: int|
                    spec_hw_rcp_ftz_axiom(
                        spec_hw_profile(arch),
                        binary_value(t, a),
                        binary_value(t, y),
                    ),
            ),
        )
    }
}

/// `ex2.approx.ftz.f32`: use exact dyadics for integral flushed operands and
/// completed arithmetic for the generally irrational remaining ideals. PTX's
/// special-value rule for `ex2` maps either signed zero to exactly +1.
/// The remainder test checks integrality after flushing; division alone would
/// turn 0.5 into exponent 0. Exponent 128 and above are Unsupported here,
/// not classified by the explicit RN instructions' overflow rule.
pub open spec fn ex2_approx_ftz_f32(arch: TargetArch, a: int) -> ScalarResult {
    let t = Storage::F32;
    let x = if a % t.sign_bit() < 0x00800000 {
        rat_zero()
    } else {
        binary_value(t, a)
    };
    let e = x.num / (x.den as int);
    if !t.finite(a) || e >= 128 {
        ScalarResult::Unsupported
    } else if x.num % (x.den as int) != 0 {
        let ideal = ex2::ideal(x);
        ScalarResult::from_codes(
            ftz_outputs().filter(
                |y: int| ex2::enclosure(spec_hw_profile(arch), x, ideal, binary_value(t, y)),
            ),
        )
    } else {
        ScalarResult::from_codes(
            ftz_outputs().filter(
                |y: int|
                    (e != 0 || y == 0x3f800000) && spec_hw_ex2_ftz_axiom(
                        spec_hw_profile(arch),
                        x,
                        dy_int_to_rat(1, e),
                        binary_value(t, y),
                    ),
            ),
        )
    }
}

} // verus!
/// Completed interpretation of the target's ex2 error bound. Only the ideal
/// needs completion: the operand, output, floor and coefficients are rational.
pub mod ex2 {
    use super::*;
    use verimath_model::analysis::{self, addition, exponential, limits, positive, ring, root};

    verus! {

pub open spec fn exp2(x: Cut) -> Cut {
    x.mul(Cut::point(2real).log()).exp()
}

pub open spec fn ideal(x: SpecRat) -> Cut {
    exp2(Cut::point(rat_real(x)))
}

/// Split |y - z| <= rel*z + abs into two closed inequalities. The scale
/// remains z itself, not its magnitude, just as in the rational predicate.
pub open spec fn enclosure(p: HwNumericProfile, x: SpecRat, z: Cut, y: SpecRat) -> bool {
    let r = real_dy(p.ex2_approx_rel);
    let a = real_dy(p.ex2_approx_abs);
    &&& z.wf()
    &&& rat_wf(y)
    &&& rat_le(rat_zero(), y)
    &&& (rat_le(rat_zero(), x) ==> rat_le(
        rat_sub(rat_one(), rat_add(dy_to_rat(p.ex2_approx_rel), dy_to_rat(p.ex2_approx_abs))),
        y,
    ))
    &&& z.mul(Cut::point(1real - r)).le(Cut::point(rat_real(y) + a))
    &&& Cut::point(rat_real(y) - a).le(z.mul(Cut::point(1real + r)))
}

} // verus!
}

/// Ordered F32 FMA prefixes against independent exact factors. Operand indices
/// are absolute; accumulator history starts at offset zero with the seed word.
pub mod inner_product {
    use super::*;
    use verimath_model::opspec::expr::inner_product::Factors;

    verus! {

pub ghost struct Operands {
    pub left: spec_fn(int) -> int,
    pub right: spec_fn(int) -> int,
}

impl Operands {
    pub open spec fn paired(self, xs: Factors, i: int) -> bool {
        let t = Storage::F32;
        &&& t.finite((self.left)(i)) && t.finite((self.right)(i))
        &&& t.decode((self.left)(i)) == (xs.left)(i)
        &&& t.decode((self.right)(i)) == (xs.right)(i)
        &&& abs((xs.left)(i)) <= 1real && abs((xs.right)(i)) <= 1real
    }

    pub open spec fn bounded(self, xs: Factors, lo: int, end: int) -> bool {
        &&& lo <= end <= lo + 128
        &&& forall|i: int| lo <= i < end ==> #[trigger] self.paired(xs, i)
    }

    pub open spec fn step(self, arch: TargetArch, i: int, acc: int) -> ScalarResult {
        fma_rn_f32(arch, (self.left)(i), (self.right)(i), acc)
    }

    /// Only instruction membership, with no numerical invariant imposed.
    pub open spec fn history(self, arch: TargetArch, lo: int, end: int, h: Seq<int>) -> bool
        decreases h.len(),
    {
        &&& lo <= end && h.len() == end - lo + 1
        &&& if end == lo {
            h[0] == 0
        } else {
            &&& self.history(arch, lo, end - 1, h.drop_last())
            &&& self.step(arch, end - 1, h[h.len() - 2]).allows(h.last())
        }
    }
}

pub open spec fn accurate(xs: Factors, lo: int, end: int, acc: int) -> bool {
    let n = (end - lo) as real;
    let x = xs.prefix(lo, end).x;
    &&& Storage::F32.finite(acc)
    &&& abs(x) <= n
    &&& abs(Storage::F32.decode(acc) - x) <= n / 100000real
}

} // verus!
    /// Full-width score: the coefficient used by PTX is a word, but the
/// coefficient in the reference product is the exact completed real.
pub mod scale {
        use super::*;
        use verimath_model::analysis::{self, addition, limits, ring, Cut};
        use verimath_model::rounding::interval::completed;

        verus! {

pub open spec fn ideal(x: real) -> Cut {
    Cut::point(x).mul(Cut::point(128real).sqrt().reciprocal())
}

pub open spec fn scaled(x: real, y: int) -> bool {
    let v = Storage::F32.decode(y);
    &&& Storage::F32.finite(y)
    &&& -12real < v < 12real
    &&& ideal(x).wf()
    &&& ideal(x).above(v - 1real / 4096real)
    &&& ideal(x).below(v + 1real / 4096real)
}

} // verus!
    }
}

/// Packed RN conversion. The hardware filter is unchanged; existence requires
/// proving that the cell winner also passes the selected target's error test.
pub mod packed {
    use super::*;
    use crate::ideal::*;
    use crate::ir::*;
    use crate::operational::*;
    use crate::warp::rounds::*;
    use crate::warp::*;
    use verimath_model::analysis::Cut;
    use vstd::arithmetic::power2::*;

    verus! {

pub open spec fn castable(a: int) -> bool {
    Storage::F32.finite(a) && Storage::Bf16.castable(Storage::F32.decode(a))
}

pub open spec fn rounded(arch: TargetArch, a: int, b: int) -> bool {
    let x = binary_value(Storage::F32, a);
    &&& castable(a)
    &&& Storage::Bf16.finite(b)
    &&& rn_cell(Storage::Bf16, b, x, a >= Storage::F32.sign_bit())
    &&& spec_hw_bf16_cast_axiom(spec_hw_profile(arch), x, binary_value(Storage::Bf16, b))
}

pub open spec fn source(s: ThreadState, r: RegF32) -> bool {
    spec_current_f(s, r) matches Ok(a) && castable(a)
}

/// Input conditions for one already converged visit. PCs and participants
/// describe the snapshot; neither establishes that the visit was reached.
pub open spec fn ready(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    pre: WarpState,
    shadows: Seq<Map<(u32, int), Cut>>,
    dst: Reg32,
    hi: RegF32,
    lo: RegF32,
) -> bool {
    &&& full(pre) && participants(contexts) && shadows.len() == 32
    &&& warp_ready(lines, pre.threads)
    &&& lines[pre.threads[0].pc as int] == (FlatPtxLine::Inst {
        inst: KernelInst::CvtRnBf16x2F32 { dst_r: dst, hi_f: hi, lo_f: lo },
    })
    &&& forall|l: int|
        0 <= l < 32 ==> {
            let s = #[trigger] pre.threads[l];
            &&& dst.id < s.r.len()
            &&& source(s, hi) && source(s, lo)
        }
}

pub open spec fn response(
    ctx: ThreadContext,
    s: ThreadState,
    hi: RegF32,
    lo: RegF32,
) -> ScalarResult
    recommends
        spec_current_f(s, hi) is Ok,
        spec_current_f(s, lo) is Ok,
{
    cvt_rn_bf16x2_f32(ctx.target_arch, spec_current_f(s, hi)->Ok_0, spec_current_f(s, lo)->Ok_0)
}

pub open spec fn write(s: ThreadState, dst: Reg32, word: int) -> ThreadState
    recommends
        dst.id < s.r.len(),
{
    spec_with_pc(spec_set_r(s, dst.id, word), s.pc + 1)
}

pub open spec fn project(
    s: ThreadState,
    v: IdealValues,
    before: Map<(u32, int), Cut>,
    dst: Reg32,
    hi: RegF32,
    lo: RegF32,
) -> Map<(u32, int), Cut>
    recommends
        source(s, hi),
        source(s, lo),
{
    before.insert((dst.id, 0int), ideal_reg(s, v, lo)->Some_0).insert(
        (dst.id, 1int),
        ideal_reg(s, v, hi)->Some_0,
    )
}

/// Packed conversion is not an F32 arithmetic stream consumer
/// (`operational::scalar::spec_scalar_dst` is None). Range over all allowed
/// words independently per lane without consuming or replacing any request.
pub open spec fn step(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    pre: WarpState,
    shadows: Seq<Map<(u32, int), Cut>>,
    dst: Reg32,
    hi: RegF32,
    lo: RegF32,
    post: WarpState,
    after: Seq<Map<(u32, int), Cut>>,
) -> bool {
    &&& ready(lines, contexts, pre, shadows, dst, hi, lo)
    &&& full(post) && after.len() == 32
    &&& post.traces == pre.traces && post.ideals == pre.ideals
    &&& forall|l: int|
        0 <= l < 32 ==> {
            let s = pre.threads[l];
            let t = #[trigger] post.threads[l];
            &&& spec_current_r(t, dst) matches Ok(word) && {
                &&& response(contexts[l], s, hi, lo).allows(word)
                &&& t == write(s, dst, word)
            }
            &&& after[l] == project(s, pre.ideals[l], shadows[l], dst, hi, lo)
        }
}

} // verus!
}

/// F32 rounding and selection under the target's numerical profile.
///
/// `lemma_fma_singleton` uses the finite grid in `verimath_model::rounding`
/// to find a unique nearest-even word. `lemma_rn_cell_fma_bound` shows that the
/// word also passes the selected profile's error filter under the castability
/// guard. `binary` reuses that bound; `lemma_max_singleton` proves selection.
pub mod rounding {
    use super::*;
    use vstd::arithmetic::power2::*;

    verus! {

/// Exact fused value before any rounding or overflow check.
pub open spec fn fma_exact(a: int, b: int, c: int) -> SpecRat {
    let t = Storage::F32;
    rat_add(rat_mul(binary_value(t, a), binary_value(t, b)), binary_value(t, c))
}

} // verus!
}
