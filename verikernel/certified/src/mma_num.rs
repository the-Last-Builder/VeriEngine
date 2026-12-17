//! BF16 contraction: register provenance, exact reduction coverage and dyadic error bounds.
use super::types::*;
use super::{partition_nd, spec_sem};
#[cfg(verus_only)]
use crate::ir_aux::LoopKind;
#[cfg(verus_only)]
use crate::lifting::*;
use crate::numerics::*;
#[cfg(verus_only)]
use vstd::arithmetic::mul::{
    lemma_mul_is_commutative, lemma_mul_is_distributive_add, lemma_mul_strict_inequality,
};
use vstd::prelude::*;

verus! {

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct KInterval {
    pub lo: u32,
    pub hi: u32,
}

#[derive(PartialEq, Eq, Debug)]
pub struct DisjointIntervals {
    pub spans: Vec<KInterval>,
}

pub open spec fn spec_intervals_wf(s: Seq<KInterval>) -> bool {
    forall|i: int|
        0 <= i < s.len() ==> (#[trigger] s[i].lo < s[i].hi && (i > 0 ==> s[i - 1].hi <= s[i].lo))
}

pub open spec fn spec_intervals_contain(s: Seq<KInterval>, k: int) -> bool {
    exists|i: int| 0 <= i < s.len() && #[trigger] s[i].lo <= k < s[i].hi
}

pub open spec fn spec_intervals_exact_range(s: Seq<KInterval>, lo: int, hi: int) -> bool {
    spec_intervals_wf(s) && lo < hi && forall|k: int| spec_intervals_contain(s, k) <==> lo <= k < hi
}

/// Append in increasing order, coalescing a touching endpoint but never an overlap.
fn append_span(out: &mut Vec<KInterval>, x: KInterval) -> (ok: bool)
    requires
        spec_intervals_wf(old(out)@),
    ensures
        ok ==> spec_intervals_wf(final(out)@),
        ok ==> forall|k: int|
            spec_intervals_contain(final(out)@, k) <==> spec_intervals_contain(old(out)@, k) || x.lo
                <= k < x.hi,
{
    if x.lo >= x.hi {
        return false;
    }
    let n = out.len();
    if n > 0 && out[n - 1].hi > x.lo {
        return false;
    }
    if n > 0 && out[n - 1].hi == x.lo {
        let lo = out[n - 1].lo;
        out.set(n - 1, KInterval { lo, hi: x.hi });
    } else {
        out.push(x);
    }
    proof {
        let before = old(out)@;
        let after = out@;
        let last = after.len() - 1;
        assert forall|i: int| 0 <= i < after.len() implies (#[trigger] after[i].lo < after[i].hi
            && (i > 0 ==> after[i - 1].hi <= after[i].lo)) by {
            if i < last {
                assert(before[i] == after[i]);
            }
        }
        assert forall|k: int|
            spec_intervals_contain(after, k) <==> spec_intervals_contain(before, k) || x.lo <= k
                < x.hi by {
            if spec_intervals_contain(after, k) {
                let j = choose|j: int|
                    0 <= j < after.len() && #[trigger] after[j].lo <= k < after[j].hi;
                if j < n && k < x.lo {
                    assert(before[j].lo <= k < before[j].hi);
                }
            }
            if spec_intervals_contain(before, k) {
                let j = choose|j: int| 0 <= j < n && #[trigger] before[j].lo <= k < before[j].hi;
                assert(after[j].lo <= k < after[j].hi);
            }
            if x.lo <= k < x.hi {
                assert(after[last].lo <= k < after[last].hi);
            }
        }
    }
    true
}

/// Failure leaves the input untouched, including when given an invalid public span list.
pub fn insert_disjoint_interval(cov: &mut DisjointIntervals, lo: u32, hi: u32) -> (ok: bool)
    ensures
        !ok ==> final(cov).spans@ == old(cov).spans@,
        ok ==> lo < hi && spec_intervals_wf(final(cov).spans@),
        ok ==> forall|k: int|
            spec_intervals_contain(final(cov).spans@, k) <==> spec_intervals_contain(
                old(cov).spans@,
                k,
            ) || lo <= k < hi,
        ok ==> forall|i: int|
            0 <= i < old(cov).spans@.len() ==> #[trigger] old(cov).spans@[i].hi <= lo || hi <= old(
                cov,
            ).spans@[i].lo,
{
    if lo >= hi {
        return false;
    }
    let mut out = Vec::new();
    let mut inserted = false;
    let mut i = 0usize;
    let ghost s = cov.spans@;
    while i < cov.spans.len() || !inserted
        invariant
            cov.spans@ == s,
            s == old(cov).spans@,
            i <= s.len(),
            spec_intervals_wf(out@),
            forall|j: int| 0 <= j < i ==> #[trigger] s[j].hi <= lo || hi <= s[j].lo,
            forall|k: int| #[trigger]
                spec_intervals_contain(out@, k) <==> spec_intervals_contain(s.take(i as int), k)
                    || (inserted && lo <= k < hi),
        decreases
                s.len() - i,
                if inserted {
                    0int
                } else {
                    1int
                },
    {
        if !inserted && (i == cov.spans.len() || lo <= cov.spans[i].lo) {
            if !append_span(&mut out, KInterval { lo, hi }) {
                return false;
            }
            inserted = true;
        } else {
            let x = cov.spans[i];
            if (x.hi > lo && hi > x.lo) || !append_span(&mut out, x) {
                return false;
            }
            proof {
                let a = s.take(i as int);
                let b = s.take(i + 1);
                assert forall|k: int|
                    spec_intervals_contain(b, k) <==> spec_intervals_contain(a, k) || x.lo <= k
                        < x.hi by {
                    assert(b[i as int] == x);
                    if spec_intervals_contain(b, k) {
                        let j = choose|j: int|
                            0 <= j < b.len() && #[trigger] b[j].lo <= k < b[j].hi;
                        if j < i {
                            assert(a[j] == b[j]);
                        }
                    }
                    if spec_intervals_contain(a, k) {
                        let j = choose|j: int|
                            0 <= j < a.len() && #[trigger] a[j].lo <= k < a[j].hi;
                        assert(b[j] == a[j]);
                    }
                }
            }
            i += 1;
        }
    }
    assert(s.take(i as int) =~= s);
    cov.spans = out;
    true
}

pub fn covers_exact_range(cov: &DisjointIntervals, lo: u32, hi: u32) -> (ok: bool)
    ensures
        ok ==> spec_intervals_exact_range(cov.spans@, lo as int, hi as int),
{
    if lo >= hi {
        return false;
    }
    let mut end = lo;
    let mut i = 0usize;
    let ghost s = cov.spans@;
    while i < cov.spans.len()
        invariant
            s == cov.spans@,
            i <= s.len(),
            lo <= end,
            i > 0 ==> s[i - 1].hi == end,
            forall|j: int|
                0 <= j < i ==> (lo <= #[trigger] s[j].lo < s[j].hi <= end && (j > 0 ==> s[j - 1].hi
                    == s[j].lo)),
            forall|k: int| lo <= k < end ==> #[trigger] spec_intervals_contain(s, k),
        decreases s.len() - i,
    {
        let x = cov.spans[i];
        if end != x.lo || x.lo >= x.hi {
            return false;
        }
        assert forall|k: int| end <= k < x.hi implies #[trigger] spec_intervals_contain(s, k) by {
            assert(s[i as int].lo <= k < s[i as int].hi);
        }
        end = x.hi;
        i += 1;
    }
    end == hi
}

/// The union after each iteration adds exactly the next translated half-open interval.
pub open spec fn prefix_contains(s: Seq<KInterval>, step: int, trips: nat, k: int) -> bool
    decreases trips,
{
    trips > 0 && (prefix_contains(s, step, (trips - 1) as nat, k) || spec_intervals_contain(
        s,
        k - loop_iv_at(0, step, (trips - 1) as nat),
    ))
}

proof fn lemma_prefix(s: Seq<KInterval>, step: int, trips: nat, k: int)
    requires
        spec_intervals_exact_range(s, 0, step),
    ensures
        prefix_contains(s, step, trips, k) <==> 0 <= k < loop_iv_at(0, step, trips),
    decreases trips,
{
    if trips > 0 {
        let t = (trips - 1) as nat;
        lemma_prefix(s, step, t, k);
        lemma_mul_is_distributive_add(step, t as int, 1);
        assert(loop_iv_at(0, step, trips) == loop_iv_at(0, step, t) + step);
        assert(loop_iv_at(0, step, t) >= 0) by (nonlinear_arith)
            requires
                step > 0,
                t >= 0,
        ;
        assert(spec_intervals_contain(s, k - loop_iv_at(0, step, t)) <==> 0 <= k - loop_iv_at(
            0,
            step,
            t,
        ) < step);
    }
}

/// Shared producer/consumer loop induction, for every admissible value of the K parameter.
pub proof fn lemma_k_loop_coverage(s: Seq<KInterval>, step: int, iters: nat, k: int)
    requires
        spec_intervals_exact_range(s, 0, step),
        step * iters <= u32::MAX,
    ensures
        prefix_contains(s, step, iters, k) <==> 0 <= k < step * iters,
        !loop_cond_holds(1, CmpOp::Lt, step * iters, loop_iv_at(0, step, iters)),
        forall|t: nat| t < iters ==> 0 <= #[trigger] loop_iv_at(0, step, t) < step * iters,
{
    let limit = step * iters;
    assert forall|t: nat| t < iters implies 0 <= #[trigger] loop_iv_at(0, step, t) < limit by {
        lemma_mul_strict_inequality(t as int, iters as int, step);
        lemma_mul_is_commutative(step, t as int);
        lemma_mul_is_commutative(step, iters as int);
        assert(step * t >= 0) by (nonlinear_arith)
            requires
                step > 0,
                t >= 0,
        ;
    }
    assert forall|t: nat| 0 <= #[trigger] loop_iv_at(0, step, t) < limit implies loop_iv_at(
        0,
        step,
        t,
    ) + step <= limit by {
        if iters < t {
            lemma_mul_strict_inequality(iters as int, t as int, step);
            lemma_mul_is_commutative(step, t as int);
            lemma_mul_is_commutative(step, iters as int);
        }
        lemma_mul_is_distributive_add(step, t as int, 1);
        if t + 1 < iters {
            assert(loop_iv_at(0, step, t + 1) < limit);
        }
    }
    let exit = lemma_loop_bound_terminates(
        LoopKind::While,
        1,
        CmpOp::Lt,
        limit,
        0,
        step,
        0,
        u32::MAX as int,
    );
    if exit > iters {
        assert(loop_cond_holds(1, CmpOp::Lt, limit, loop_iv_at(0, step, iters)));
    }
    assert(exit == iters);
    lemma_prefix(s, step, iters, k);
}

fn numerical(code: RejectCode) -> CheckRejection {
    reject(RejectVerdict::Inconclusive, CheckDomain::Numerics, 0, code)
}

/// Include zero so shorter admissible reductions can be padded by exact zero products.
pub open spec fn spec_input(e: CoreErrorEnvelope, r: CoreValueRange) -> bool {
    let z = CoreDy { m: 0, e: 0 };
    rat_le(dy_to_rat(e.ideal_lo), dy_to_rat(r.lo)) && rat_le(dy_to_rat(r.hi), dy_to_rat(e.ideal_hi))
        && rat_le(dy_to_rat(e.ideal_lo), rat_zero()) && rat_le(rat_zero(), dy_to_rat(e.ideal_hi))
        && rat_eq(dy_to_rat(e.mag_hi), rat_max(rat_abs(dy_to_rat(r.lo)), rat_abs(dy_to_rat(r.hi))))
        && e.mag_lo == z && e.max_abs_err == z && e.mag_rel == z && e.mag_abs == z && e.exact_abs
        == z && e.exact_rel == z
}

fn exact_input(r: CoreValueRange) -> (res: Option<CoreErrorEnvelope>)
    ensures
        res is Some ==> spec_input(res->Some_0, r),
{
    if !dy_le(r.lo, r.hi) {
        return None;
    }
    let z = core_dy_zero();
    Some(
        CoreErrorEnvelope {
            ideal_lo: dy_min(r.lo, z),
            ideal_hi: dy_max(r.hi, z),
            mag_lo: z,
            mag_hi: dy_range_abs_max(r.lo, r.hi)?,
            exact_rel: z,
            exact_abs: z,
            mag_rel: z,
            mag_abs: z,
            max_abs_err: z,
        },
    )
}

pub open spec fn spec_product(
    p: CoreErrorEnvelope,
    a: CoreErrorEnvelope,
    b: CoreErrorEnvelope,
) -> bool {
    forall|ha: SpecRat, xa: SpecRat, ma: SpecRat, hb: SpecRat, xb: SpecRat, mb: SpecRat| #[trigger]
        env_sound(a, ha, xa, ma) && #[trigger] env_sound(b, hb, xb, mb) ==> env_sound(
            p,
            rat_mul(ha, hb),
            rat_mul(xa, xb),
            rat_mul(ma, mb),
        )
}

pub open spec fn spec_dot_block(dot: CoreErrorEnvelope, p: CoreErrorEnvelope) -> bool {
    forall|hs: Seq<SpecRat>, xs: Seq<SpecRat>, ms: Seq<SpecRat>|
        hs.len() == 16 && #[trigger] seq_env_sound(p, hs, xs, ms) ==> env_sound(
            dot,
            rat_sum(hs),
            rat_sum(xs),
            rat_sum(ms),
        )
}

pub open spec fn spec_dot(dot: CoreErrorEnvelope, a: CoreValueRange, b: CoreValueRange) -> bool {
    exists|x: CoreErrorEnvelope, y: CoreErrorEnvelope, p: CoreErrorEnvelope|
        spec_input(x, a) && spec_input(y, b) && #[trigger] spec_product(p, x, y) && spec_dot_block(
            dot,
            p,
        )
}

fn dot_block(a: CoreValueRange, b: CoreValueRange) -> (res: Option<CoreErrorEnvelope>)
    ensures
        res is Some ==> spec_dot(res->Some_0, a, b),
{
    let x = exact_input(a)?;
    let y = exact_input(b)?;
    let p = err_mul_unrounded(x, y, false)?;
    let dot = err_mma_dot_scale(p, 16)?;
    assert(spec_product(p, x, y));
    assert(spec_dot_block(dot, p));
    Some(dot)
}

pub open spec fn spec_finite(e: CoreErrorEnvelope, limit: CoreDy) -> bool {
    exists|b: CoreDy| #[trigger]
        rat_eq(
            dy_to_rat(b),
            rat_max(rat_abs(dy_to_rat(e.ideal_lo)), rat_abs(dy_to_rat(e.ideal_hi))),
        ) && rat_le(rat_add(dy_to_rat(b), dy_to_rat(e.max_abs_err)), dy_to_rat(limit))
}

pub(crate) fn finite(e: CoreErrorEnvelope, limit: CoreDy) -> (ok: bool)
    ensures
        ok ==> spec_finite(e, limit),
{
    let b = match dy_range_abs_max(e.ideal_lo, e.ideal_hi) {
        Some(v) => v,
        None => return false,
    };
    let upper = match dy_add_up(b, e.max_abs_err) {
        Some(v) => v,
        None => return false,
    };
    if !dy_le(upper, limit) {
        return false;
    }
    proof {
        broadcast use {group_rat_wf, group_dy_wf};

        lemma_rat_le_trans(
            rat_add(dy_to_rat(b), dy_to_rat(e.max_abs_err)),
            dy_to_rat(upper),
            dy_to_rat(limit),
        );
    }
    true
}

pub open spec fn spec_sum(
    sum: CoreErrorEnvelope,
    a: CoreErrorEnvelope,
    b: CoreErrorEnvelope,
) -> bool {
    forall|ha: SpecRat, xa: SpecRat, ma: SpecRat, hb: SpecRat, xb: SpecRat, mb: SpecRat| #[trigger]
        env_sound(a, ha, xa, ma) && #[trigger] env_sound(b, hb, xb, mb) ==> env_sound(
            sum,
            rat_add(ha, hb),
            rat_add(xa, xb),
            rat_add(ma, mb),
        )
}

pub open spec fn spec_anchor_bounds(
    a: CoreValueRange,
    b: CoreValueRange,
    base: CoreDy,
    eff: CoreDy,
    x: CoreDy,
    y: CoreDy,
    peak: CoreDy,
    prod: CoreDy,
    extra: CoreDy,
) -> bool {
    let norm = CoreDy { m: 1, e: (-126) as i64 };
    rat_eq(dy_to_rat(x), rat_max(rat_abs(dy_to_rat(a.lo)), rat_abs(dy_to_rat(a.hi)))) && rat_eq(
        dy_to_rat(y),
        rat_max(rat_abs(dy_to_rat(b.lo)), rat_abs(dy_to_rat(b.hi))),
    ) && rat_le(dy_to_rat(x), dy_to_rat(peak)) && rat_le(dy_to_rat(y), dy_to_rat(peak)) && rat_le(
        dy_to_rat(norm),
        dy_to_rat(peak),
    ) && rat_le(rat_mul(dy_to_rat(x), dy_to_rat(y)), dy_to_rat(prod)) && rat_le(
        rat_mul(dy_to_rat(prod), dy_to_rat(CoreDy { m: 1, e: (-24) as i64 })),
        dy_to_rat(extra),
    ) && rat_le(
        rat_mul(dy_to_rat(peak), dy_to_rat(CoreDy { m: (17 * 8388609) as i128, e: (-174) as i64 })),
        dy_to_rat(extra),
    ) && rat_le(rat_add(dy_to_rat(base), dy_to_rat(extra)), dy_to_rat(eff))
}

/// Subnormals can set the aligner's nominal exponent even when their true product is tiny.
pub open spec fn spec_step_abs_eff(
    a: CoreValueRange,
    b: CoreValueRange,
    base: CoreDy,
    eff: CoreDy,
) -> bool {
    let norm = CoreDy { m: 1, e: (-126) as i64 };
    let neg = CoreDy { m: (-1) as i128, e: (-126) as i64 };
    let may_sub = |r: CoreValueRange|
        rat_lt(dy_to_rat(r.lo), dy_to_rat(norm)) && rat_lt(dy_to_rat(neg), dy_to_rat(r.hi));
    if (a.lo.m == 0 && a.hi.m == 0) || (b.lo.m == 0 && b.hi.m == 0) || (!may_sub(a) && !may_sub(
        b,
    )) {
        eff == base
    } else {
        exists|x: CoreDy, y: CoreDy, peak: CoreDy, prod: CoreDy, extra: CoreDy| #[trigger]
            spec_anchor_bounds(a, b, base, eff, x, y, peak, prod, extra)
    }
}

fn step_abs_eff(a: CoreValueRange, b: CoreValueRange, base: CoreDy) -> (res: Option<CoreDy>)
    ensures
        res is Some ==> spec_step_abs_eff(a, b, base, res->Some_0),
{
    let norm = CoreDy { m: 1, e: -126 };
    let neg = CoreDy { m: -1, e: -126 };
    if (a.lo.m == 0 && a.hi.m == 0) || (b.lo.m == 0 && b.hi.m == 0) || (!(dy_lt(a.lo, norm)
        && dy_lt(neg, a.hi)) && !(dy_lt(b.lo, norm) && dy_lt(neg, b.hi))) {
        return Some(base);
    }
    let x = dy_range_abs_max(a.lo, a.hi)?;
    let y = dy_range_abs_max(b.lo, b.hi)?;
    let max_input = dy_max(x, y);
    let peak = dy_max(max_input, norm);
    let prod = dy_mul_up(x, y)?;
    let align = dy_mul_up(prod, CoreDy { m: 1, e: -24 })?;
    // 17 aligned terms at 25 bits, then F32 RZ: 2^-126 * 17 * 2^-25 * (1 + 2^-23).
    let nominal = dy_mul_up(peak, CoreDy { m: 17 * 8388609, e: -174 })?;
    let extra = dy_max(align, nominal);
    let eff = dy_add_up(base, extra)?;
    proof {
        broadcast use {group_rat_wf, group_dy_wf};

        lemma_rat_le_trans(dy_to_rat(x), dy_to_rat(max_input), dy_to_rat(peak));
        lemma_rat_le_trans(dy_to_rat(y), dy_to_rat(max_input), dy_to_rat(peak));
        lemma_rat_le_trans(
            rat_mul(dy_to_rat(prod), dy_to_rat(CoreDy { m: 1, e: (-24) as i64 })),
            dy_to_rat(align),
            dy_to_rat(extra),
        );
        lemma_rat_le_trans(
            rat_mul(
                dy_to_rat(peak),
                dy_to_rat(CoreDy { m: (17 * 8388609) as i128, e: (-174) as i64 }),
            ),
            dy_to_rat(nominal),
            dy_to_rat(extra),
        );
    }
    assert(spec_anchor_bounds(a, b, base, eff, x, y, peak, prod, extra));
    Some(eff)
}

pub open spec fn spec_round_step(
    out: CoreErrorEnvelope,
    sum: CoreErrorEnvelope,
    ax: HwNumericProfile,
) -> bool {
    forall|h: SpecRat, z: SpecRat, x: SpecRat, m: SpecRat| #[trigger]
        env_sound(sum, z, x, m) && #[trigger] rat_wf(h) && rat_le(
            rat_abs(rat_sub(h, z)),
            rat_add(
                rat_mul(dy_to_rat(ax.mma_bf16_step_rel), rat_add(m, rat_abs(rat_sub(z, x)))),
                dy_to_rat(ax.mma_bf16_step_abs),
            ),
        ) ==> env_sound(out, h, x, m)
}

/// Each link carries the pointwise unrounded-add and hardware rounding theorems, not just a step count.
pub open spec fn spec_accumulation(
    e: CoreErrorEnvelope,
    dot: CoreErrorEnvelope,
    n: nat,
    ax: HwNumericProfile,
) -> bool
    decreases n,
{
    if n == 0 {
        let z = CoreDy { m: 0, e: 0 };
        e == (CoreErrorEnvelope {
            ideal_lo: z,
            ideal_hi: z,
            mag_lo: z,
            mag_hi: z,
            exact_rel: z,
            exact_abs: z,
            mag_rel: z,
            mag_abs: z,
            max_abs_err: z,
        })
    } else {
        env_wf(e) && spec_finite(e, ax.f32_max_finite) && exists|
            prev: CoreErrorEnvelope,
            sum: CoreErrorEnvelope,
        |
            spec_accumulation(prev, dot, (n - 1) as nat, ax) && #[trigger] spec_sum(sum, prev, dot)
                && spec_round_step(e, sum, ax)
    }
}

fn accumulate(dot: CoreErrorEnvelope, steps: u64, ax: &HwNumericProfile) -> (res: Option<
    CoreErrorEnvelope,
>)
    ensures
        res is Some ==> spec_accumulation(res->Some_0, dot, steps as nat, *ax),
        res is Some && steps > 0 ==> env_wf(res->Some_0),
{
    let z = core_dy_zero();
    let mut e = CoreErrorEnvelope {
        ideal_lo: z,
        ideal_hi: z,
        mag_lo: z,
        mag_hi: z,
        exact_rel: z,
        exact_abs: z,
        mag_rel: z,
        mag_abs: z,
        max_abs_err: z,
    };
    let mut i = 0u64;
    while i < steps
        invariant
            i <= steps,
            spec_accumulation(e, dot, i as nat, *ax),
        decreases steps - i,
    {
        let sum = err_add_unrounded(e, dot)?;
        let out = err_mma_step(sum, ax.mma_bf16_step_rel, ax.mma_bf16_step_abs, false)?;
        if !finite(out, ax.f32_max_finite) {
            return None;
        }
        assert(spec_sum(sum, e, dot));
        assert(spec_round_step(out, sum, *ax));
        assert(spec_accumulation(out, dot, (i + 1) as nat, *ax));
        e = out;
        i += 1;
    }
    Some(e)
}

pub open spec fn spec_hw_cast(
    out: CoreErrorEnvelope,
    e: CoreErrorEnvelope,
    ax: HwNumericProfile,
) -> bool {
    forall|h: SpecRat, z: SpecRat, x: SpecRat, m: SpecRat| #[trigger]
        env_sound(e, z, x, m) && #[trigger] rat_wf(h) && rat_le(
            rat_abs(rat_sub(h, z)),
            rat_add(rat_mul(dy_to_rat(ax.bf16_cast_rel), rat_abs(z)), dy_to_rat(ax.bf16_cast_abs)),
        ) ==> env_sound(out, h, x, m)
}

pub open spec fn spec_reference_cast(
    out: CoreErrorEnvelope,
    e: CoreErrorEnvelope,
    ax: HwNumericProfile,
) -> bool {
    forall|h: SpecRat, x: SpecRat, y: SpecRat, m: SpecRat| #[trigger]
        env_sound(e, h, x, m) && #[trigger] rat_wf(y) && rat_le(
            rat_abs(rat_sub(y, x)),
            rat_add(rat_mul(dy_to_rat(ax.bf16_cast_rel), rat_abs(x)), dy_to_rat(ax.bf16_cast_abs)),
        ) && (rat_le(rat_zero(), x) ==> rat_le(rat_zero(), y)) && (rat_le(x, rat_zero()) ==> rat_le(
            y,
            rat_zero(),
        )) ==> env_sound(out, h, y, rat_max(m, rat_abs(y)))
}

pub open spec fn spec_output(
    out: CoreErrorEnvelope,
    e: CoreErrorEnvelope,
    cast: Option<DType>,
    ax: HwNumericProfile,
) -> bool {
    match cast {
        Some(DType::BF16) => exists|hw: CoreErrorEnvelope| #[trigger]
            spec_hw_cast(hw, e, ax) && spec_reference_cast(out, hw, ax),
        Some(DType::F32) | None => out == e,
        _ => false,
    }
}

pub open spec fn spec_gemm_output(
    out: CoreErrorEnvelope,
    e: CoreErrorEnvelope,
    storage: DType,
    cast: Option<DType>,
    ax: HwNumericProfile,
) -> bool {
    match (storage, cast) {
        (DType::BF16, None) => spec_hw_cast(out, e, ax),
        (DType::BF16, Some(DType::BF16)) | (DType::F32, Some(DType::F32)) => spec_output(
            out,
            e,
            cast,
            ax,
        ),
        _ => false,
    }
}

fn output_envelope(
    e: CoreErrorEnvelope,
    storage: DType,
    cast: Option<DType>,
    ax: &HwNumericProfile,
) -> (res: Option<CoreErrorEnvelope>)
    requires
        env_wf(e),
    ensures
        res is Some ==> spec_gemm_output(res->Some_0, e, storage, cast, *ax) && env_wf(res->Some_0),
{
    match (storage, cast) {
        (DType::BF16, None | Some(DType::BF16)) => {
            let hw = compose_local_error(e, ax.bf16_cast_rel, ax.bf16_cast_abs)?;
            assert(spec_hw_cast(hw, e, *ax));
            let out = if cast.is_some() {
                let rounded = against_rounded_spec(hw, ax.bf16_cast_rel, ax.bf16_cast_abs)?;
                assert(spec_reference_cast(rounded, hw, *ax));
                rounded
            } else {
                hw
            };
            if !finite(out, CoreDy { m: 255, e: 120 }) {
                return None;
            }
            Some(out)
        },
        (DType::F32, Some(DType::F32)) => Some(e),
        _ => None,
    }
}

pub open spec fn spec_tolerance(e: CoreErrorEnvelope, t: CoreTolerance) -> bool {
    let r = if t.scale_by_magnitude {
        e.mag_rel
    } else {
        e.exact_rel
    };
    let a = if t.scale_by_magnitude {
        e.mag_abs
    } else {
        e.exact_abs
    };
    forall|s: SpecRat| #[trigger]
        rat_wf(s) && rat_le(rat_zero(), s) && rat_le(s, dy_to_rat(e.mag_hi)) ==> rat_le(
            rat_min(dy_to_rat(e.max_abs_err), rat_add(rat_mul(dy_to_rat(r), s), dy_to_rat(a))),
            rat_add(dy_to_rat(t.abs_tol), rat_mul(dy_to_rat(t.rel_tol), s)),
        )
}

pub open spec fn spec_gemm_envelope_for_cast(
    e: CoreErrorEnvelope,
    a: CoreValueRange,
    b: CoreValueRange,
    k: u64,
    t: CoreTolerance,
    storage: DType,
    cast: Option<DType>,
    ax: HwNumericProfile,
) -> bool {
    env_wf(e) && spec_finite(e, ax.f32_max_finite) && spec_tolerance(e, t) && exists|
        dot: CoreErrorEnvelope,
        acc: CoreErrorEnvelope,
        eff: CoreDy,
    |
        spec_dot(dot, a, b) && #[trigger] spec_step_abs_eff(a, b, ax.mma_bf16_step_abs, eff)
            && #[trigger] spec_accumulation(
            acc,
            dot,
            (k / 16) as nat,
            HwNumericProfile { mma_bf16_step_abs: eff, ..ax },
        ) && spec_gemm_output(e, acc, storage, cast, ax)
}

/// The family checker names the storage format. A BF16 destination need not round the reference.
pub open spec fn spec_gemm_envelope(
    e: CoreErrorEnvelope,
    a: CoreValueRange,
    b: CoreValueRange,
    k: u64,
    t: CoreTolerance,
    storage: Option<DType>,
    ax: HwNumericProfile,
) -> bool {
    let dtype = storage.unwrap_or(DType::BF16);
    spec_gemm_envelope_for_cast(e, a, b, k, t, dtype, storage, ax) || spec_gemm_envelope_for_cast(
        e,
        a,
        b,
        k,
        t,
        dtype,
        None,
        ax,
    )
}

/// Without an explicit reference cast the GEMM epilogue still stores packed BF16 pairs.
pub fn certify_gemm_error_envelope(
    a_range: CoreValueRange,
    b_range: CoreValueRange,
    k_max: u64,
    tile_k: u32,
    tol: CoreTolerance,
    out_cast: Option<DType>,
    profile: &HwNumericProfile,
) -> (res: Result<CoreErrorEnvelope, CheckRejection>)
    ensures
        res is Ok ==> spec_gemm_envelope_for_cast(
            res->Ok_0,
            a_range,
            b_range,
            k_max,
            tol,
            out_cast.unwrap_or(DType::BF16),
            out_cast,
            *profile,
        ),
        res is Ok ==> spec_gemm_envelope(
            res->Ok_0,
            a_range,
            b_range,
            k_max,
            tol,
            out_cast,
            *profile,
        ),
{
    if tile_k == 0 || tile_k % 16 != 0 || k_max < 16 || k_max > u32::MAX as u64 || k_max % (
    tile_k as u64) != 0 {
        return Err(numerical(RejectCode::InvalidDimBound));
    }
    let dot = match dot_block(a_range, b_range) {
        Some(v) => v,
        None => return Err(numerical(RejectCode::InvalidBufferSpec)),
    };
    let eff = step_abs_eff(a_range, b_range, profile.mma_bf16_step_abs).ok_or(
        numerical(RejectCode::OutputNotProvablyFinite),
    )?;
    let step = HwNumericProfile { mma_bf16_step_abs: eff, ..*profile };
    let acc = match accumulate(dot, k_max / 16, &step) {
        Some(v) => v,
        None => return Err(numerical(RejectCode::OutputNotProvablyFinite)),
    };
    let storage = out_cast.unwrap_or(DType::BF16);
    let e = match output_envelope(acc, storage, out_cast, profile) {
        Some(v) => v,
        None => return Err(numerical(RejectCode::OutputNotProvablyFinite)),
    };
    if !finite(e, profile.f32_max_finite) {
        return Err(numerical(RejectCode::OutputNotProvablyFinite));
    }
    let (r, a) = if tol.scale_by_magnitude {
        (e.mag_rel, e.mag_abs)
    } else {
        (e.exact_rel, e.exact_abs)
    };
    if !certify_affine_bound(
        core_dy_zero(),
        e.mag_hi,
        r,
        a,
        e.max_abs_err,
        tol.abs_tol,
        tol.rel_tol,
    ) {
        return Err(numerical(RejectCode::ErrorExceedsTolerance));
    }
    assert(spec_tolerance(e, tol));
    assert(spec_gemm_envelope_for_cast(
        e,
        a_range,
        b_range,
        k_max,
        tol,
        storage,
        out_cast,
        *profile,
    ));
    Ok(e)
}

/// Coordinates of a logical matrix in the CTA, before the lane-specific x4 permutation.
#[derive(Copy, Clone)]
struct Tile {
    region: u32,
    base: u32,
    rows: u32,
    cols: u32,
    row: u32,
    col: u32,
    swizzle: SwizzleKind,
    role: TileRole,
}

#[derive(Copy, Clone)]
struct LoadOrigin {
    site: u32,
    region: u32,
    base: u32,
    lhs: bool,
    row: u32,
    k: u32,
}

/// The first BF16 element in the destination lane's register pair.
#[derive(Copy, Clone)]
struct Fragment {
    lhs: bool,
    row: u32,
    k: u32,
    slot: u32,
}

#[derive(Copy, Clone)]
enum Word {
    Scalar(u32),
    // The protocol proves the slot translation of shared addresses, never of global coordinates.
    Ring(u32),
    // Each global coordinate has exactly one symbol; never coerce it to a local address.
    Coordinate { axis: u8, stride: u32, offset: u32 },
    Limit,
    Index(u32),
    Address { region: u32, offset: u32 },
    Shifted { region: u32, units: u32 },
    Masked { region: u32, units: u32 },
    Fragment(Fragment),
    Packed { acc: usize, pair: usize },
}

#[derive(Copy, Clone)]
enum Guard {
    Fixed(bool),
    Ring,
}

#[derive(Copy, Clone)]
struct Descriptor {
    region: u32,
    units: u32,
    upper: u64,
}

#[derive(Copy, Clone)]
struct Owner {
    acc: usize,
    slot: usize,
    initialized: bool,
    stored: bool,
}

/// One lane at symbolic CTA and K coordinates. Protocol checking translates ring slots.
struct Frame {
    tid: u32,
    producer: bool,
    k_param: u32,
    one_trip: bool,
    out_buf: u32,
    loaded: usize,
    origins: Vec<LoadOrigin>,
    base_m: u32,
    base_n: u32,
    in_loop: bool,
    finished: bool,
    live_in: Vec<bool>,
    words: Vec<Option<Word>>,
    descs: Vec<Option<Descriptor>>,
    preds: Vec<Option<Guard>>,
    owners: Vec<Option<Owner>>,
    coverage: Vec<DisjointIntervals>,
}

fn at<T: Copy>(v: &Vec<Option<T>>, id: u32) -> (res: Option<T>)
    ensures
        res is Some ==> id < v@.len() && v@[id as int] == res,
{
    if (id as usize) < v.len() {
        v[id as usize]
    } else {
        None
    }
}

fn put<T: Copy>(v: &mut Vec<Option<T>>, id: u32, x: T) -> (res: Option<()>)
    ensures
        res is Some ==> id < old(v)@.len() && final(v)@ == old(v)@.update(id as int, Some(x)),
{
    if id as usize >= v.len() {
        return None;
    }
    v.set(id as usize, Some(x));
    Some(())
}

fn empty_regs<T>(count: u32) -> Vec<Option<T>> {
    let mut v = Vec::new();
    while v.len() < count as usize
        decreases count - v.len(),
    {
        v.push(None);
    }
    v
}

fn scalar(x: Word) -> Option<u32> {
    match x {
        Word::Scalar(v) => Some(v),
        _ => None,
    }
}

fn operand(f: &Frame, x: U32Operand) -> Option<Word> {
    match x {
        U32Operand::Imm { val } => Some(Word::Scalar(val)),
        U32Operand::Reg { reg } => at(&f.words, reg.id),
    }
}

fn address(x: Word) -> Option<(u32, u32)> {
    match x {
        Word::Address { region, offset } => Some((region, offset)),
        _ => None,
    }
}

fn coordinate(x: Word, a: &AxisPartitionWitness) -> (res: Option<u32>)
    ensures
        res is Some ==> !a.reversed_cta && match a.cta_axis {
            Some(axis) => axis < 3 && x == (Word::Coordinate {
                axis,
                stride: a.tile_size,
                offset: res->Some_0,
            }),
            None => x == Word::Scalar(res->Some_0),
        },
{
    if a.reversed_cta {
        return None;
    }
    match (x, a.cta_axis) {
        (Word::Coordinate { axis, stride, offset }, Some(g)) if g < 3 && axis == g && stride
            == a.tile_size => Some(offset),
        (Word::Scalar(off), None) => Some(off),
        _ => None,
    }
}

fn scale(x: Word, factor: u32) -> Option<Word> {
    match x {
        Word::Coordinate { axis, stride, offset } => Some(
            Word::Coordinate {
                axis,
                stride: stride.checked_mul(factor)?,
                offset: offset.checked_mul(factor)?,
            },
        ),
        Word::Scalar(v) => Some(Word::Scalar(v.checked_mul(factor)?)),
        Word::Ring(v) => Some(Word::Ring(v.checked_mul(factor)?)),
        _ => None,
    }
}

fn combine(lhs: Word, rhs: Word, xor: bool) -> Option<Word> {
    let (base, delta) = match rhs {
        Word::Address { .. } | Word::Coordinate { .. } | Word::Index(_) => (rhs, lhs),
        _ => (lhs, rhs),
    };
    let delta = match (base, delta) {
        (Word::Address { .. }, Word::Ring(v)) if !xor => v,
        _ => scalar(delta)?,
    };
    match base {
        Word::Coordinate { axis, stride, offset } if !xor => Some(
            Word::Coordinate { axis, stride, offset: offset.checked_add(delta)? },
        ),
        Word::Index(off) if !xor => Some(Word::Index(off.checked_add(delta)?)),
        Word::Ring(v) => Some(
            Word::Ring(
                if xor {
                    v ^ delta
                } else {
                    v.checked_add(delta)?
                },
            ),
        ),
        Word::Scalar(v) => Some(
            Word::Scalar(
                if xor {
                    v ^ delta
                } else {
                    v.checked_add(delta)?
                },
            ),
        ),
        Word::Address { region, offset } => Some(
            Word::Address {
                region,
                offset: if xor {
                    offset ^ delta
                } else {
                    offset.checked_add(delta)?
                },
            },
        ),
        _ => None,
    }
}

fn compare(a: u32, b: u32, op: CmpOp) -> bool {
    match op {
        CmpOp::Eq => a == b,
        CmpOp::Ne => a != b,
        CmpOp::Lt => a < b,
        CmpOp::Le => a <= b,
        CmpOp::Gt => a > b,
        CmpOp::Ge => a >= b,
    }
}

/// A new trip must see the same address inputs. Ring counter updates are checked separately
/// by the protocol checker and cannot feed any later instruction on this path.
fn write_word(f: &mut Frame, id: u32, word: Word, ring_update: bool) -> Option<()> {
    if f.in_loop {
        if id as usize >= f.live_in.len()
            || matches!(at(&f.words,id),Some(Word::Limit) | Some(Word::Index(_))) {
            return None;
        }
        if f.live_in[id as usize] {
            if !ring_update || id as usize >= f.words.len() || !matches!(word,Word::Ring(_))
                || !matches!(at(&f.words,id), Some(Word::Ring(_))) {
                return None;
            }
            f.words.set(id as usize, None);
            return Some(());
        }
    }
    put(&mut f.words, id, word)
}

/// Evaluate only the integer address language used by the collective. Never turn a matrix
/// register or the symbolic K bound into a scalar by dropping its provenance.
fn integer(f: &mut Frame, inst: &KernelInst) -> Option<()> {
    let (dst, word) = match inst {
        KernelInst::LoadParamU32 { dst_r, param_id } => {
            if *param_id != f.k_param || f.in_loop {
                return None;
            }
            (*dst_r, Word::Limit)
        },
        KernelInst::ReadSpecial { dst_r, reg } => {
            let v = match reg {
                SpecialReg::TidX => f.tid,
                SpecialReg::LaneId => f.tid % 32,
                SpecialReg::CtaIdX | SpecialReg::CtaIdY | SpecialReg::CtaIdZ => {
                    let axis = match reg {
                        SpecialReg::CtaIdX => 0,
                        SpecialReg::CtaIdY => 1,
                        _ => 2,
                    };
                    return write_word(
                        f,
                        dst_r.id,
                        Word::Coordinate { axis, stride: 1, offset: 0 },
                        false,
                    );
                },
                SpecialReg::TidY | SpecialReg::TidZ => 0,
                _ => return None,
            };
            (*dst_r, Word::Scalar(v))
        },
        KernelInst::SmemBase { dst_r, region_id } => (
            *dst_r,
            Word::Address { region: *region_id, offset: 0 },
        ),
        KernelInst::MovU32 { dst_r, src_u32 } => (*dst_r, operand(f, *src_u32)?),
        KernelInst::AddU32 { dst_r, lhs_r, rhs_u32 } => (
            *dst_r,
            combine(at(&f.words, lhs_r.id)?, operand(f, *rhs_u32)?, false)?,
        ),
        KernelInst::XorB32 { dst_r, lhs_r, rhs_u32 } => (
            *dst_r,
            combine(at(&f.words, lhs_r.id)?, operand(f, *rhs_u32)?, true)?,
        ),
        KernelInst::SubU32 { dst_r, lhs_r, rhs_u32 } => (
            *dst_r,
            Word::Scalar(
                scalar(at(&f.words, lhs_r.id)?)?.checked_sub(scalar(operand(f, *rhs_u32)?)?)?,
            ),
        ),
        KernelInst::MulLoU32 { dst_r, lhs_r, rhs_u32 } => (
            *dst_r,
            scale(at(&f.words, lhs_r.id)?, scalar(operand(f, *rhs_u32)?)?)?,
        ),
        KernelInst::MadLoU32 { dst_r, a_r, b_u32, c_r } => {
            let p = scale(at(&f.words, a_r.id)?, scalar(operand(f, *b_u32)?)?)?;
            (*dst_r, combine(p, at(&f.words, c_r.id)?, false)?)
        },
        KernelInst::ShlB32 { dst_r, src_r, shift } => {
            if *shift >= 32 {
                return None;
            }
            (*dst_r, scale(at(&f.words, src_r.id)?, 1u32 << *shift)?)
        },
        KernelInst::ShrU32 { dst_r, src_r, shift } => {
            if *shift >= 32 {
                return None;
            }
            let w = match at(&f.words, src_r.id)? {
                Word::Address { region, offset } if *shift == 4 && offset % 16 == 0 && offset
                    < 262144 => Word::Shifted { region, units: offset / 16 },
                Word::Scalar(v) => Word::Scalar(v >> *shift),
                _ => return None,
            };
            (*dst_r, w)
        },
        KernelInst::AndB32 { dst_r, src_r, mask } => {
            let w = match at(&f.words, src_r.id)? {
                Word::Shifted { region, units } if *mask == 0x3fff => Word::Masked {
                    region,
                    units,
                },
                Word::Scalar(v) => Word::Scalar(v & *mask),
                _ => return None,
            };
            (*dst_r, w)
        },
        KernelInst::SetpU32 { dst_p, op, lhs_r, rhs_u32 } => {
            let lhs = at(&f.words, lhs_r.id)?;
            let b = scalar(operand(f, *rhs_u32)?)?;
            let guard = match lhs {
                Word::Ring(_) => Guard::Ring,
                _ => Guard::Fixed(compare(scalar(lhs)?, b, *op)),
            };
            return put(&mut f.preds, dst_p.id, guard);
        },
        KernelInst::SelpU32 { dst_r, a_u32, b_u32, pred } => {
            let value = match at(&f.preds, pred.id)? {
                Guard::Fixed(test) => operand(
                    f,
                    if test {
                        *a_u32
                    } else {
                        *b_u32
                    },
                )?,
                // The protocol validates the two selectors. Never sample their result.
                Guard::Ring => {
                    let old = at(&f.words, dst_r.id)?;
                    if !f.in_loop || !matches!(old, Word::Ring(_)) || dst_r.id as usize
                        >= f.live_in.len() || !f.live_in[dst_r.id as usize] {
                        return None;
                    }
                    old
                },
            };
            (*dst_r, value)
        },
        _ => return None,
    };
    if matches!(word, Word::Fragment(_) | Word::Packed{..}) {
        return None;
    }
    write_word(f, dst.id, word, matches!(inst,KernelInst::SelpU32{..}))
}

fn descriptor(f: &mut Frame, inst: &KernelInst) -> Option<()> {
    let (dst, d) = match inst {
        KernelInst::CvtU64U32 { dst_rd, src_r } => {
            let (region, units) = match at(&f.words, src_r.id)? {
                Word::Masked { region, units } => (region, units),
                _ => return None,
            };
            (*dst_rd, Descriptor { region, units, upper: 0 })
        },
        KernelInst::OrB64Imm { dst_rd, src_rd, imm64 } => {
            let d = at(&f.descs, src_rd.id)?;
            if d.upper != 0 {
                return None;
            }
            (*dst_rd, Descriptor { upper: *imm64, ..d })
        },
        KernelInst::AddU64Imm { dst_rd, lhs_rd, imm64 } => {
            let d = at(&f.descs, lhs_rd.id)?;
            if *imm64 > 0x3fff || d.units > 0x3fff || d.units + (*imm64 as u32) > 0x3fff {
                return None;
            }
            (*dst_rd, Descriptor { units: d.units + *imm64 as u32, ..d })
        },
        _ => return None,
    };
    put(&mut f.descs, dst.id, d)
}

fn desc_upper(sw: SwizzleKind) -> Option<u64> {
    match sw {
        SwizzleKind::Xor128B => Some(0x4000_0040_0001_0000),
        SwizzleKind::Xor64B => Some(0x8000_0020_0001_0000),
        SwizzleKind::Xor32B => Some(0xc000_0010_0001_0000),
        _ => None,
    }
}

/// Decode the physical x4 lane address or the unpermuted GMMA descriptor base.
fn locate(tiles: &Vec<Tile>, region: u32, offset: u32, upper: Option<u64>) -> Option<
    (Tile, u32, u32),
> {
    let mut i = 0usize;
    while i < tiles.len()
        invariant
            i <= tiles.len(),
        decreases tiles.len() - i,
    {
        let t = tiles[i];
        if t.region == region && t.base <= offset {
            let pitch = t.cols.checked_mul(2)?;
            if pitch == 0 || offset % 16 != 0 {
                return None;
            }
            let local = offset - t.base;
            let r = local / pitch;
            if r < t.rows {
                let mut c = local % pitch;
                if let Some(bits) = upper {
                    if bits != desc_upper(t.swizzle)? {
                        return None;
                    }
                } else if !matches!(t.swizzle,SwizzleKind::Linear) {
                    if crate::swizzle::check_swizzle_layout(t.swizzle, t.rows, pitch, 0).is_err() {
                        return None;
                    }
                    let mask = match t.swizzle {
                        SwizzleKind::Xor128B => 7u32,
                        SwizzleKind::Xor64B => 3,
                        SwizzleKind::Xor32B => 1,
                        _ => return None,
                    };
                    // The swizzle selector advances every 128 physical bytes, not every row.
                    let logical = local ^ (((local >> 7) & mask) << 4);
                    c = logical % pitch;
                }
                if c >= pitch || c % 16 != 0 {
                    return None;
                }
                return Some((t, t.row.checked_add(r)?, t.col.checked_add(c / 2)?));
            }
        }
        i += 1;
    }
    None
}

/// Each group of eight suppliers provides one 8x8 matrix, in A or B register order.
fn supplier_offset(lhs: bool, lane: u32) -> (rc: (u32, u32))
    requires
        lane < 32,
    ensures
        rc.0 == lane % 8 + 8 * (if lhs {
            lane / 8 % 2
        } else {
            lane / 16
        }),
        rc.1 == 8 * (if lhs {
            lane / 16
        } else {
            lane / 8 % 2
        }),
{
    if lhs {
        (lane % 16, (lane / 16) * 8)
    } else {
        (lane % 8 + (lane / 16) * 8, ((lane / 8) % 2) * 8)
    }
}

spec fn received(lhs: bool, row: u32, k: u32, lane: u32, index: u32) -> Fragment {
    Fragment {
        lhs,
        row: (row + lane / 4 + 8 * (if lhs {
            index % 2
        } else {
            index / 2
        })) as u32,
        k: (k + 2 * (lane % 4) + 8 * (if lhs {
            index / 2
        } else {
            index % 2
        })) as u32,
        slot: index,
    }
}

/// Register i receives two columns from the row supplied by lane 8*i + lane/4.
fn received_pair(lhs: bool, row: u32, k: u32, lane: u32, index: u32) -> (res: Option<Fragment>)
    requires
        lane < 32,
        index < 4,
    ensures
        res is Some ==> res->Some_0 == received(lhs, row, k, lane, index),
{
    let supplier = index * 8 + lane / 4;
    let (dr, dc) = supplier_offset(lhs, supplier);
    Some(
        Fragment {
            lhs,
            row: row.checked_add(dr)?,
            k: k.checked_add(dc + (lane % 4) * 2)?,
            slot: index,
        },
    )
}

fn load_fragment(
    f: &mut Frame,
    tiles: &Vec<Tile>,
    addr: Reg32,
    regs: &[Reg32; 4],
    site: u32,
) -> Option<()> {
    let (region, offset) = address(at(&f.words, addr.id)?)?;
    let (t, r, c) = locate(tiles, region, offset, None)?;
    let lhs = matches!(t.role,TileRole::ContractLhs);
    let lane = f.tid % 32;
    let (dr, dc) = supplier_offset(lhs, lane);
    let row = r.checked_sub(dr)?;
    let k = c.checked_sub(dc)?;
    if row % 16 != 0 || k % 16 != 0 || row < t.row || k < t.col || row.checked_add(16)?
        > t.row.checked_add(t.rows)? || k.checked_add(16)? > t.col.checked_add(t.cols)? {
        return None;
    }
    f.origins.push(LoadOrigin { site, region, base: t.base, lhs, row, k });
    let mut i = 0usize;
    while i < 4
        invariant
            i <= 4,
            lane < 32,
        decreases 4 - i,
    {
        let pair = received_pair(lhs, row, k, lane, i as u32)?;
        write_word(f, regs[i].id, Word::Fragment(pair), false)?;
        i += 1;
    }
    Some(())
}

/// A lane-local permutation of whole K tiles can pass each lane's interval check. Compare
/// every load occurrence to lane zero in issue order, without prescribing any schedule.
fn same_loads(leader: &Vec<LoadOrigin>, lane: &Vec<LoadOrigin>) -> (ok: bool)
    ensures
        ok ==> leader@ == lane@,
{
    if leader.len() != lane.len() {
        return false;
    }
    let mut i = 0usize;
    while i < leader.len()
        invariant
            i <= leader.len() == lane.len(),
            forall|j: int| 0 <= j < i ==> #[trigger] leader@[j] == lane@[j],
        decreases leader.len() - i,
    {
        let a = leader[i];
        let b = lane[i];
        if a.site != b.site || a.region != b.region || a.base != b.base || a.lhs != b.lhs || a.row
            != b.row || a.k != b.k {
            return false;
        }
        i += 1;
    }
    assert(leader@ =~= lane@);
    true
}

fn slot(v: &Vec<Option<Word>>, reg: Reg32, lhs: bool, row: u32, lane: u32, index: u32) -> (res:
    Option<u32>)
    requires
        lane < 32,
        index < 4,
    ensures
        res is Some ==> reg.id < v@.len() && v@[reg.id as int] == Some(
            Word::Fragment(received(lhs, row, res->Some_0, lane, index)),
        ),
{
    let Word::Fragment(x) = at(v, reg.id)? else {
        return None;
    };
    let dr = lane / 4 + 8 * (if lhs {
        index % 2
    } else {
        index / 2
    });
    let dc = 2 * (lane % 4) + 8 * (if lhs {
        index / 2
    } else {
        index % 2
    });
    if x.lhs != lhs || x.slot != index || x.row != row.checked_add(dr)? {
        return None;
    }
    x.k.checked_sub(dc)
}

fn warp_operands(
    v: &Vec<Option<Word>>,
    a: &[Reg32; 4],
    b: &[Reg32; 2],
    m: u32,
    n: u32,
    lane: u32,
) -> (res: Option<u32>)
    requires
        lane < 32,
    ensures
        res is Some ==> forall|i: int|
            0 <= i < 4 ==> (#[trigger] a@[i].id < v@.len() && v@[a@[i].id as int] == Some(
                Word::Fragment(received(true, m, res->Some_0, lane, i as u32)),
            )),
        res is Some ==> forall|i: int|
            0 <= i < 2 ==> (#[trigger] b@[i].id < v@.len() && v@[b@[i].id as int] == Some(
                Word::Fragment(
                    received(
                        false,
                        (n - n % 16) as u32,
                        res->Some_0,
                        lane,
                        ((n % 16) / 4 + i) as u32,
                    ),
                ),
            )),
{
    if n % 8 != 0 {
        return None;
    }
    let k = slot(v, a[0], true, m, lane, 0)?;
    let mut i = 0usize;
    while i < 4
        invariant
            i <= 4,
            lane < 32,
            forall|j: int|
                0 <= j < i ==> (#[trigger] a@[j].id < v@.len() && v@[a@[j].id as int] == Some(
                    Word::Fragment(received(true, m, k, lane, j as u32)),
                )),
        decreases 4 - i,
    {
        if slot(v, a[i], true, m, lane, i as u32)? != k {
            return None;
        }
        i += 1;
    }
    let base = n - n % 16;
    let first = (n % 16) / 4;
    if slot(v, b[0], false, base, lane, first)? != k || slot(v, b[1], false, base, lane, first + 1)?
        != k {
        return None;
    }
    Some(k)
}

fn failure(site: u32, code: RejectCode) -> CheckRejection {
    reject(RejectVerdict::Fail, CheckDomain::Functional, site, code)
}

fn coords(f: &Frame, b: &GemmAccBinding, wide: bool) -> (res: Option<(u32, u32)>)
    ensures
        res is Some ==> res->Some_0.1 == b.n_tile_idx * 8 + (if wide {
            0int
        } else {
            f.base_n as int
        }),
        res is Some && wide ==> res->Some_0.0 == b.m_tile_idx * 64 && res->Some_0.0 == f.base_m,
        res is Some && !wide ==> res->Some_0.0 == b.m_tile_idx * 16 + f.base_m,
{
    let m = b.m_tile_idx.checked_mul(
        if wide {
            64
        } else {
            16
        },
    )?;
    let n = b.n_tile_idx.checked_mul(8)?;
    if wide {
        if m != f.base_m {
            return None;
        }
        Some((m, n))
    } else {
        Some((f.base_m.checked_add(m)?, f.base_n.checked_add(n)?))
    }
}

fn warp_issue(
    f: &Frame,
    w: &GemmWitness,
    d: &[RegF32; 4],
    a: &[Reg32; 4],
    b: &[Reg32; 2],
    c: &[RegF32; 4],
) -> (res: Option<(usize, u32)>)
    ensures
        res is Some ==> res->Some_0.0 < w.acc_bindings@.len()
            && w.acc_bindings@[res->Some_0.0 as int].regs@ == d@ && d@ == c@,
{
    if w.uses_wgmma {
        return None;
    }
    let acc = at(&f.owners, d[0].id)?.acc;
    if acc >= w.acc_bindings.len() {
        return None;
    }
    let binding = &w.acc_bindings[acc];
    if binding.regs.len() != 4 {
        return None;
    }
    let mut i = 0usize;
    while i < 4
        invariant
            i <= 4,
            binding.regs.len() == 4,
            forall|j: int| 0 <= j < i ==> #[trigger] d@[j] == c@[j] && d@[j] == binding.regs@[j],
        decreases 4 - i,
    {
        if d[i].id != c[i].id || d[i].id != binding.regs[i].id || !at(
            &f.owners,
            d[i].id,
        )?.initialized {
            return None;
        }
        i += 1;
    }
    assert(binding.regs@ =~= d@);
    assert(d@ =~= c@);
    let (m, n) = coords(f, binding, false)?;
    Some((acc, warp_operands(&f.words, a, b, m, n, f.tid % 32)?))
}

fn wide_issue(
    f: &Frame,
    w: &GemmWitness,
    inputs: &Vec<Tile>,
    d: &Vec<RegF32>,
    a: Reg64,
    b: Reg64,
    n_dim: u32,
    scale: bool,
) -> (res: Option<(usize, u32)>)
    ensures
        res is Some ==> res->Some_0.0 < w.acc_bindings@.len()
            && w.acc_bindings@[res->Some_0.0 as int].regs@ == d@ && d@.len() * 2 == n_dim,
        res is Some && !scale ==> f.one_trip && res->Some_0.0 < f.coverage@.len()
            && f.coverage@[res->Some_0.0 as int].spans@.len() == 0,
{
    if !w.uses_wgmma || n_dim == 0 || n_dim > 256 || n_dim % 8 != 0 || d.len() != (n_dim
        / 2) as usize || d.is_empty() {
        return None;
    }
    let acc = at(&f.owners, d[0].id)?.acc;
    if acc >= w.acc_bindings.len() || acc >= f.coverage.len() {
        return None;
    }
    let binding = &w.acc_bindings[acc];
    // A false scale bit in a repeated loop would discard the preceding iteration.
    if binding.regs.len() != d.len() || (!scale && (!f.one_trip
        || !f.coverage[acc].spans.is_empty())) {
        return None;
    }
    let mut i = 0usize;
    while i < d.len()
        invariant
            i <= d.len(),
            binding.regs.len() == d.len(),
            forall|j: int| 0 <= j < i ==> #[trigger] d@[j] == binding.regs@[j],
        decreases d.len() - i,
    {
        if d[i].id != binding.regs[i].id || !at(&f.owners, d[i].id)?.initialized {
            return None;
        }
        i += 1;
    }
    assert(binding.regs@ =~= d@);
    let (m, n) = coords(f, binding, true)?;
    let da = at(&f.descs, a.id)?;
    let db = at(&f.descs, b.id)?;
    let (ta, ra, ka) = locate(inputs, da.region, da.units.checked_mul(16)?, Some(da.upper))?;
    let (tb, rb, kb) = locate(inputs, db.region, db.units.checked_mul(16)?, Some(db.upper))?;
    if !matches!(ta.role,TileRole::ContractLhs) || !matches!(tb.role,TileRole::ContractRhs) || ra
        != m || rb != n || ka != kb || ra.checked_add(64)? > ta.row.checked_add(ta.rows)?
        || rb.checked_add(n_dim)? > tb.row.checked_add(tb.rows)? || ka.checked_add(16)?
        > ta.col.checked_add(ta.cols)? || kb.checked_add(16)? > tb.col.checked_add(tb.cols)? {
        return None;
    }
    Some((acc, ka))
}

/// All registers of an exactly matched destination tuple receive the same K interval atomically.
fn issue(
    f: &mut Frame,
    w: &GemmWitness,
    inputs: &Vec<Tile>,
    inst: &KernelInst,
    site: u32,
) -> Result<(), CheckRejection> {
    let err = failure(site, RejectCode::FragmentCoordMismatch);
    if !f.in_loop || f.producer {
        return Err(err);
    }
    let (acc, k) = match inst {
        KernelInst::MmaSyncBf16M16N8K16 { d_f4, a_r4, b_r2, c_f4 } => warp_issue(
            f,
            w,
            d_f4,
            a_r4,
            b_r2,
            c_f4,
        ),
        KernelInst::WgmmaMmaAsyncSsBf16 {
            d_regs,
            desc_a,
            desc_b,
            n_dim,
            scale_d,
            trans_a: false,
            trans_b: false,
        } => wide_issue(f, w, inputs, d_regs, *desc_a, *desc_b, *n_dim, *scale_d),
        _ => None,
    }.ok_or(err)?;
    let hi = k.checked_add(16).ok_or(err)?;
    if acc >= f.coverage.len() || k % 16 != 0 || hi > w.tile_k {
        return Err(err);
    }
    if !insert_disjoint_interval(&mut f.coverage[acc], k, hi) {
        return Err(failure(site, RejectCode::ReductionCoverageDuplicate));
    }
    Ok(())
}

fn pair(owners: &Vec<Option<Owner>>, lo: RegF32, hi: RegF32) -> (res: Option<Owner>)
    ensures
        res is Some ==> res->Some_0.slot % 2 == 0 && lo.id < owners@.len() && hi.id < owners@.len()
            && owners@[lo.id as int] == res && owners@[hi.id as int] is Some && (
        owners@[hi.id as int]->Some_0).acc == res->Some_0.acc && (
        owners@[hi.id as int]->Some_0).slot == res->Some_0.slot + 1,
        res is Some ==> forall|lane: int|
            0 <= lane < 32 ==> ({
                let e = (res->Some_0.slot % 4) as int;
                #[trigger] mma_m16n8_d_row(lane, (res->Some_0.slot % 4) as int) == mma_m16n8_d_row(
                    lane,
                    e + 1,
                ) && mma_m16n8_d_col(lane, e) + 1 == mma_m16n8_d_col(lane, e + 1)
                    && mma_m16n8_d_col(lane, e + 1) < 8
            }),
{
    let a = at(owners, lo.id)?;
    let b = at(owners, hi.id)?;
    if a.acc != b.acc || a.slot % 2 != 0 || b.slot != a.slot.checked_add(1)? || !a.initialized
        || !b.initialized {
        return None;
    }
    proof {
        let e = (a.slot % 4) as int;
        assert forall|lane: int| 0 <= lane < 32 implies #[trigger] mma_m16n8_d_row(lane, e)
            == mma_m16n8_d_row(lane, e + 1) && mma_m16n8_d_col(lane, e) + 1 == mma_m16n8_d_col(
            lane,
            e + 1,
        ) && mma_m16n8_d_col(lane, e + 1) < 8 by {
            lemma_mma_m16n8_d_bijection(lane, e + 1, 0, 0);
        }
    }
    Some(a)
}

fn store_pair(
    f: &mut Frame,
    w: &GemmWitness,
    reg: Reg32,
    row: u32,
    col: u32,
    index: usize,
) -> Option<()> {
    let (acc, pair) = match at(&f.words, reg.id)? {
        Word::Packed { acc, pair } => (acc, pair),
        _ => return None,
    };
    if acc >= w.acc_bindings.len() || pair % 2 != index % 2 {
        return None;
    }
    let binding = &w.acc_bindings[acc];
    let (mut m, n) = coords(f, binding, w.uses_wgmma)?;
    if w.uses_wgmma {
        m = m.checked_add(((f.tid / 32) % 4) * 16)?;
    }
    if pair > 128 || index >= 4 || m != row || n.checked_add((pair as u32 / 2) * 8)?
        != col.checked_add((index as u32 / 2) * 8)? {
        return None;
    }
    let mut j = 0usize;
    while j < 2
        invariant
            j <= 2,
            pair <= 128,
        decreases 2 - j,
    {
        let slot = pair * 2 + j;
        if slot >= binding.regs.len() {
            return None;
        }
        let id = binding.regs[slot].id;
        let owner = at(&f.owners, id)?;
        if owner.stored || owner.acc != acc || owner.slot != slot {
            return None;
        }
        put(&mut f.owners, id, Owner { stored: true, ..owner })?;
        j += 1;
    }
    Some(())
}

fn store(
    f: &mut Frame,
    w: &GemmWitness,
    outputs: &Vec<Tile>,
    addr: Reg32,
    vals: &[Reg32; 4],
) -> Option<()> {
    if f.producer || !f.finished {
        return None;
    }
    let (region, offset) = address(at(&f.words, addr.id)?)?;
    let (tile, r, c) = locate(outputs, region, offset, None)?;
    let lane = f.tid % 32;
    let row = r.checked_sub(lane % 16)?;
    let col = c.checked_sub((lane / 16) * 8)?;
    if row % 16 != 0 || col % 16 != 0 || row < tile.row || col < tile.col || row.checked_add(16)?
        > tile.row.checked_add(tile.rows)? || col.checked_add(16)? > tile.col.checked_add(
        tile.cols,
    )? {
        return None;
    }
    let mut i = 0usize;
    while i < 4
        invariant
            i <= 4,
        decreases 4 - i,
    {
        store_pair(f, w, vals[i], row, col, i)?;
        i += 1;
    }
    Some(())
}

/// A software XOR must share the TMA slab origin, including every translated ring slot.
/// Static symbols are laid out in declaration order; an external arena has no known base.
fn slab_aligned(
    launch: &CoreLaunch,
    region: u32,
    base: u32,
    stride: u32,
    swizzle: SwizzleKind,
) -> Option<()> {
    let slab = match swizzle {
        SwizzleKind::Linear => 16u32,
        SwizzleKind::Xor32B => 256,
        SwizzleKind::Xor64B => 512,
        SwizzleKind::Xor128B => 1024,
        _ => return None,
    };
    if base % slab != 0 || stride % slab != 0 {
        return None;
    }
    let mut offset = 0u32;
    let mut i = 0usize;
    while i < launch.shared_regions.len()
        invariant
            i <= launch.shared_regions.len(),
            slab > 0,
        decreases launch.shared_regions.len() - i,
    {
        let r = &launch.shared_regions[i];
        let align = r.align_bytes;
        if align == 0 {
            return None;
        }
        if !r.is_extern && offset % align != 0 {
            offset = offset.checked_add(align - offset % align)?;
        }
        if r.region_id == region {
            if (r.is_extern && align % slab != 0) || (!r.is_extern && offset % slab != 0) {
                return None;
            }
            return Some(());
        }
        if !r.is_extern {
            offset = offset.checked_add(r.elem_bytes.checked_mul(r.count)?)?;
        }
        i += 1;
    }
    None
}

fn tensor_box(launch: &CoreLaunch, map: u32, buf: u32) -> (res: Option<&CoreTensorMapDecl>)
    ensures
        res is Some ==> res->Some_0.box_dims.len() == 2 && res->Some_0.buf_id == buf,
{
    let t = spec_sem::find_tensor_map(launch, map)?;
    if t.buf_id != buf || t.box_dims.len() != 2 || t.box_dims[0] == 0 || t.box_dims[1] == 0
        || t.elem_strides.len() != 2 || t.elem_strides[0] != 1 || t.elem_strides[1] != 1 {
        return None;
    }
    Some(t)
}

/// Match transfers in protocol order, including the two A boxes sharing a map and region.
fn load_tile(f: &mut Frame, w: &GemmWitness, map: u32, dst: Reg32, coords: &Vec<Reg32>) -> Option<
    (),
> {
    let axes = &w.epilogue_partition.axes;
    if !f.producer || !f.in_loop || f.tid % 128 != 0 || coords.len() != 2 || axes.len() != 2
        || f.loaded >= w.ring.slices.len() {
        return None;
    }
    let tile = w.ring.slices[f.loaded];
    let axis = match tile.role {
        TileRole::ContractLhs => &axes[0],
        TileRole::ContractRhs => &axes[1],
        _ => return None,
    };
    let (region, offset) = address(at(&f.words, dst.id)?)?;
    if tile.map_id != map || region != tile.smem_region_id || offset != tile.base_offset
        || !matches!(at(&f.words, coords[0].id), Some(Word::Index(k)) if k == tile.col_offset_in_cta)
        || coordinate(at(&f.words, coords[1].id)?, axis)? != tile.row_offset_in_cta {
        return None;
    }
    f.loaded += 1;
    Some(())
}

/// Bind the global rectangle to the same shared box later decoded for each stmatrix.
fn output_tile(
    f: &Frame,
    w: &GemmWitness,
    launch: &CoreLaunch,
    map: u32,
    src: Reg32,
    coords: &Vec<Reg32>,
    outputs: &Vec<Tile>,
) -> Option<Tile> {
    let axes = &w.epilogue_partition.axes;
    if !f.producer || !f.finished || f.tid % 128 != 0 || coords.len() != 2 || axes.len() != 2 {
        return None;
    }
    let (region, base) = address(at(&f.words, src.id)?)?;
    let col = coordinate(at(&f.words, coords[0].id)?, &axes[1])?;
    let row = coordinate(at(&f.words, coords[1].id)?, &axes[0])?;
    let t = tensor_box(launch, map, f.out_buf)?;
    let (rows, cols) = (t.box_dims[1], t.box_dims[0]);
    if row.checked_add(rows)? > w.tile_m || col.checked_add(cols)? > w.tile_n {
        return None;
    }
    // No extra TMA export may alias a rectangle already accounted for by stmatrix.

    let mut i = 0usize;
    while i < outputs.len()
        invariant
            i <= outputs.len(),
        decreases outputs.len() - i,
    {
        let other = outputs[i];
        if row < other.row.checked_add(other.rows)? && other.row < row.checked_add(rows)? && col
            < other.col.checked_add(other.cols)? && other.col < col.checked_add(cols)? {
            return None;
        }
        i += 1;
    }
    slab_aligned(launch, region, base, 0, t.swizzle)?;
    Some(
        Tile {
            region,
            base,
            rows,
            cols,
            row,
            col,
            swizzle: t.swizzle,
            role: TileRole::EpilogueOut,
        },
    )
}

fn instruction(
    f: &mut Frame,
    w: &GemmWitness,
    launch: &CoreLaunch,
    inputs: &Vec<Tile>,
    outputs: &mut Vec<Tile>,
    inst: &KernelInst,
    site: u32,
) -> Result<(), CheckRejection> {
    let err = failure(site, RejectCode::FragmentCoordMismatch);
    match inst {
        KernelInst::MovF32 { dst_f, src_f32: F32Operand::Bits { bits: 0 } } if !f.in_loop
            && !f.finished => {
            let o = at(&f.owners, dst_f.id).ok_or(err)?;
            put(&mut f.owners, dst_f.id, Owner { initialized: true, ..o }).ok_or(err)?;
        },
        KernelInst::LdMatrixX4B16 { dst_r4, addr_r, trans: false } if f.in_loop && !f.producer
            && !w.uses_wgmma => {
            load_fragment(f, inputs, *addr_r, dst_r4, site).ok_or(err)?;
        },
        KernelInst::MmaSyncBf16M16N8K16 { .. } | KernelInst::WgmmaMmaAsyncSsBf16 { .. } => issue(
            f,
            w,
            inputs,
            inst,
            site,
        )?,
        KernelInst::CvtRnBf16x2F32 { dst_r, lo_f, hi_f } if f.finished && !f.producer => {
            let o = pair(&f.owners, *lo_f, *hi_f).ok_or(err)?;
            put(&mut f.words, dst_r.id, Word::Packed { acc: o.acc, pair: o.slot / 2 }).ok_or(err)?;
        },
        KernelInst::StMatrixX4B16 { addr_r, vals_r4, trans: false } => store(
            f,
            w,
            outputs,
            *addr_r,
            vals_r4,
        ).ok_or(failure(site, RejectCode::OutputValueMismatch))?,
        KernelInst::CvtU64U32 { .. }
        | KernelInst::OrB64Imm { .. }
        | KernelInst::AddU64Imm { .. } => descriptor(f, inst).ok_or(err)?,
        KernelInst::TmaLoadG2S { map_id, dst_smem, coords, .. } => {
            load_tile(f, w, *map_id, *dst_smem, coords).ok_or(err)?;
        },
        KernelInst::TmaStoreS2G { map_id, src_smem, coords, .. } => {
            let tile = output_tile(f, w, launch, *map_id, *src_smem, coords, outputs).ok_or(err)?;
            outputs.push(tile);
        },
        KernelInst::LoadParamTensorMap { dst_rd, .. } => {
            if dst_rd.id as usize >= f.descs.len() {
                return Err(err);
            }
            f.descs.set(dst_rd.id as usize, None);
        },
        KernelInst::MbarrierWaitParity { pred, .. } => {
            if pred.id as usize >= f.preds.len() {
                return Err(err);
            }
            f.preds.set(pred.id as usize, None);
        },
        KernelInst::BarSync
        | KernelInst::MbarrierInit { .. }
        | KernelInst::MbarrierArrive { .. }
        | KernelInst::MbarrierArriveExpectTx { .. }
        | KernelInst::FenceProxyAsyncSharedCta
        | KernelInst::FenceMbarrierInitReleaseCluster
        | KernelInst::WgmmaFence
        | KernelInst::WgmmaCommitGroup
        | KernelInst::WgmmaWaitGroup { .. }
        | KernelInst::BulkCommitGroup
        | KernelInst::BulkWaitGroup { .. }
        | KernelInst::SetMaxNReg { .. } => {},
        _ => integer(f, inst).ok_or(err)?,
    }
    Ok(())
}

fn complete(cov: &DisjointIntervals, step: u32) -> (ok: bool)
    ensures
        ok ==> spec_intervals_exact_range(cov.spans@, 0, step as int),
        ok ==> forall|iters: nat, k: int|
            step * iters <= u32::MAX ==> (#[trigger] prefix_contains(
                cov.spans@,
                step as int,
                iters,
                k,
            ) <==> 0 <= k < step * iters),
{
    if !covers_exact_range(cov, 0, step) {
        return false;
    }
    assert forall|iters: nat, k: int| step * iters <= u32::MAX implies (#[trigger] prefix_contains(
        cov.spans@,
        step as int,
        iters,
        k,
    ) <==> 0 <= k < step * iters) by {
        lemma_k_loop_coverage(cov.spans@, step as int, iters, k);
    }
    true
}

fn walk(
    f: &mut Frame,
    w: &GemmWitness,
    launch: &CoreLaunch,
    inputs: &Vec<Tile>,
    outputs: &mut Vec<Tile>,
    body: &Vec<KernelStmt>,
    depth: u32,
) -> Result<(), CheckRejection>
    decreases depth,
{
    if depth == 0 {
        return Err(failure(0, RejectCode::UnsupportedInstructionPattern));
    }
    let mut i = 0usize;
    while i < body.len()
        invariant
            i <= body.len(),
            depth > 0,
        decreases body.len() - i,
    {
        match &body[i] {
            KernelStmt::Inst { inst, site_id } => instruction(
                f,
                w,
                launch,
                inputs,
                outputs,
                inst,
                *site_id,
            )?,
            KernelStmt::If { cond, then_body, else_body, site_id } => {
                let Some(Guard::Fixed(test)) = at(&f.preds, cond.id) else {
                    return Err(failure(*site_id, RejectCode::UnsupportedInstructionPattern));
                };
                if f.in_loop && !f.producer {
                    return Err(failure(*site_id, RejectCode::UnsupportedInstructionPattern));
                }
                walk(
                    f,
                    w,
                    launch,
                    inputs,
                    outputs,
                    if test {
                        then_body
                    } else {
                        else_body
                    },
                    depth - 1,
                )?;
            },
            KernelStmt::WhileLtU32 {
                site_id,
                iv,
                limit,
                step,
                body: inner,
                cond_pred,
                loop_state_u32,
                ..
            } => {
                let err = failure(*site_id, RejectCode::LoopStepMismatch);
                if f.in_loop || f.finished || *step != w.tile_k
                    || !matches!(at(&f.words,iv.id),Some(Word::Scalar(0)))
                    || !matches!(at(&f.words,limit.id),Some(Word::Limit)) {
                    return Err(err);
                }
                put(&mut f.words, iv.id, Word::Index(0)).ok_or(err)?;
                put(&mut f.preds, cond_pred.id, Guard::Fixed(true)).ok_or(err)?;
                let mut state = 0usize;
                while state < loop_state_u32.len()
                    invariant
                        state <= loop_state_u32.len(),
                    decreases loop_state_u32.len() - state,
                {
                    let id = loop_state_u32[state].id;
                    let value = scalar(at(&f.words, id).ok_or(err)?).ok_or(err)?;
                    put(&mut f.words, id, Word::Ring(value)).ok_or(err)?;
                    state += 1;
                }
                let mut j = 0usize;
                while j < f.words.len()
                    invariant
                        j <= f.words.len(),
                    decreases f.words.len() - j,
                {
                    f.live_in.push(f.words[j].is_some());
                    j += 1;
                }
                f.in_loop = true;
                walk(f, w, launch, inputs, outputs, inner, depth - 1)?;
                put(&mut f.preds, cond_pred.id, Guard::Fixed(false)).ok_or(err)?;
                f.in_loop = false;
                f.finished = true;
            },
        }
        i += 1;
    }
    Ok(())
}

struct Contract {
    a: CoreValueRange,
    b: CoreValueRange,
    tol: CoreTolerance,
    cast: Option<DType>,
    k_max: u64,
    k_param: u32,
    out: u32,
    lhs: u32,
    rhs: u32,
}

pub open spec fn spec_buffer(s: &CoreOpSpec, id: u32, output: bool, b: CoreBufferSpec) -> bool {
    b.buf_id == id && b.writable == output && b.dtype == DType::BF16 && s.buffers@.contains(b)
}

fn buffer(spec: &CoreOpSpec, id: u32, output: bool) -> (res: Option<&CoreBufferSpec>)
    ensures
        res is Some ==> spec_buffer(spec, id, output, *(res->Some_0)),
{
    let mut found: Option<&CoreBufferSpec> = None;
    let mut i = 0usize;
    while i < spec.buffers.len()
        invariant
            i <= spec.buffers.len(),
            found is Some ==> spec_buffer(spec, id, output, *(found->Some_0)),
        decreases spec.buffers.len() - i,
    {
        let b = &spec.buffers[i];
        if b.buf_id == id {
            if found.is_some() || !matches!(b.dtype,DType::BF16) || b.writable != output {
                return None;
            }
            found = Some(b);
        }
        i += 1;
    }
    found
}

pub open spec fn spec_reduction_bound(s: &CoreOpSpec, k_dim: u32, k: u64, step: u32) -> bool {
    step > 0 && exists|i: int|
        0 <= i < s.dims@.len() && #[trigger] s.dims@[i].dim_id == k_dim && s.dims@[i].multiple_of
            > 0 && s.dims@[i].multiple_of % (step as u64) == 0 && 0 < s.dims@[i].min <= k
            <= s.dims@[i].max <= u32::MAX && k == s.dims@[i].max - s.dims@[i].max
            % s.dims@[i].multiple_of
}

pub open spec fn spec_contraction(
    s: &CoreOpSpec,
    a: CoreValueRange,
    b: CoreValueRange,
    t: CoreTolerance,
    k: u64,
    step: u32,
) -> bool {
    match s.op {
        CoreOpKind::Contract {
            lhs_buf,
            rhs_buf,
            out_buf,
            k_dim,
            transpose_rhs: true,
            out_cast: None
            | Some(DType::BF16),
            ..
        } => {
            (exists|x: CoreBufferSpec| #[trigger]
                spec_buffer(s, lhs_buf, false, x) && x.value_range == Some(a)) && (exists|
                x: CoreBufferSpec,
            | #[trigger]
                spec_buffer(s, rhs_buf, false, x) && x.value_range == Some(b)) && (exists|
                x: CoreBufferSpec,
            | #[trigger]
                spec_buffer(s, out_buf, true, x) && x.tolerance == Some(t)) && spec_reduction_bound(
                s,
                k_dim,
                k,
                step,
            )
        },
        _ => false,
    }
}

pub open spec fn spec_contract_cast(s: &CoreOpSpec) -> Option<DType> {
    match s.op {
        CoreOpKind::Contract { out_cast, .. } => out_cast,
        _ => None,
    }
}

fn matrix_shape(b: &CoreBufferSpec, rows: u32, cols: u32) -> bool {
    b.dims.len() == 2 && matches!(b.dims[0], DimExpr::Dim { dim_id } if dim_id == rows)
        && matches!(b.dims[1], DimExpr::Dim { dim_id } if dim_id == cols)
}

fn contract(spec: &CoreOpSpec, launch: &CoreLaunch, step: u32) -> (res: Option<Contract>)
    ensures
        res is Some ==> res->Some_0.cast == spec_contract_cast(spec) && (res->Some_0.cast == None
            || res->Some_0.cast == Some(DType::BF16)),
        res is Some ==> spec_contraction(
            spec,
            res->Some_0.a,
            res->Some_0.b,
            res->Some_0.tol,
            res->Some_0.k_max,
            step,
        ),
{
    let (lhs, rhs, out, m, n, k, cast) = match spec.op {
        CoreOpKind::Contract {
            lhs_buf,
            rhs_buf,
            out_buf,
            k_dim,
            transpose_rhs: true,
            m_dim,
            n_dim,
            out_cast,
        } if matches!(out_cast, None | Some(DType::BF16)) => (
            lhs_buf,
            rhs_buf,
            out_buf,
            m_dim,
            n_dim,
            k_dim,
            out_cast,
        ),
        _ => return None,
    };
    if step == 0 || step % 16 != 0 || !matches!(spec.min_acc_dtype,DType::F32) {
        return None;
    }
    let mut k_max = 0u64;
    let mut i = 0usize;
    while i < spec.dims.len()
        invariant
            i <= spec.dims.len(),
            step > 0,
            k_max > 0 ==> spec_reduction_bound(spec, k, k_max, step),
        decreases spec.dims.len() - i,
    {
        let d = spec.dims[i];
        if d.dim_id == k {
            if k_max != 0 || d.min == 0 || d.max < d.min || d.max > u32::MAX as u64 || d.multiple_of
                == 0 || d.multiple_of % (step as u64) != 0 {
                return None;
            }
            k_max = d.max.checked_sub(d.max % d.multiple_of)?;
            if k_max < d.min {
                return None;
            }
        }
        i += 1;
    }
    if k_max == 0 {
        return None;
    }
    let x = buffer(spec, lhs, false)?;
    let y = buffer(spec, rhs, false)?;
    let z = buffer(spec, out, true)?;
    if !matrix_shape(x, m, k) || !matrix_shape(y, n, k) || !matrix_shape(z, m, n)
        || spec_sem::find_dim_bound(spec, m)?.max > u32::MAX as u64 || spec_sem::find_dim_bound(
        spec,
        n,
    )?.max > u32::MAX as u64 {
        return None;
    }
    let a = x.value_range?;
    let b = y.value_range?;
    let tol = z.tolerance?;
    assert(spec_contraction(spec, a, b, tol, k_max, step));
    let mut j = 0usize;
    while j < launch.params.len()
        invariant
            j <= launch.params.len(),
            spec_contraction(spec, a, b, tol, k_max, step),
            cast == spec_contract_cast(spec),
            cast == None || cast == Some(DType::BF16),
        decreases launch.params.len() - j,
    {
        let p = &launch.params[j];
        if let CoreParamKind::ScalarDim { dim_id } = p.kind {
            if dim_id == k {
                return Some(
                    Contract { a, b, tol, cast, k_max, k_param: p.param_id, out, lhs, rhs },
                );
            }
        }
        j += 1;
    }
    None
}

fn input_tiles(c: &Contract, w: &GemmWitness, launch: &CoreLaunch) -> Option<Vec<Tile>> {
    let mut v = Vec::new();
    let mut i = 0usize;
    while i < w.ring.slices.len()
        invariant
            i <= w.ring.slices.len(),
        decreases w.ring.slices.len() - i,
    {
        let s = w.ring.slices[i];
        let rows = match s.role {
            TileRole::ContractLhs if s.buf_id == c.lhs => w.tile_m,
            TileRole::ContractRhs if s.buf_id == c.rhs => w.tile_n,
            _ => return None,
        };
        let t = tensor_box(launch, s.map_id, s.buf_id)?;
        if t.box_dims[0] != s.logical_cols || t.box_dims[1] != s.logical_rows
            || !matches!((t.swizzle, s.swizzle), (SwizzleKind::Xor128B, SwizzleKind::Xor128B)
                | (SwizzleKind::Xor64B, SwizzleKind::Xor64B) | (SwizzleKind::Xor32B, SwizzleKind::Xor32B)
                | (SwizzleKind::Linear, SwizzleKind::Linear)) {
            return None;
        }
        if !w.uses_wgmma {
            slab_aligned(launch, s.smem_region_id, s.base_offset, s.stage_stride, s.swizzle)?;
        }
        if s.row_offset_in_cta.checked_add(s.logical_rows)? > rows
            || s.col_offset_in_cta.checked_add(s.logical_cols)? > w.tile_k || s.tile_bytes
            != s.logical_rows.checked_mul(s.logical_cols)?.checked_mul(2)? {
            return None;
        }
        v.push(
            Tile {
                region: s.smem_region_id,
                base: s.base_offset,
                rows: s.logical_rows,
                cols: s.logical_cols,
                row: s.row_offset_in_cta,
                col: s.col_offset_in_cta,
                swizzle: s.swizzle,
                role: s.role,
            },
        );
        i += 1;
    }
    Some(v)
}

/// A warp's witness is local; a warpgroup's witness indexes the full CTA by 64-row bands.
fn shape(w: &GemmWitness) -> Option<(u32, u32)> {
    if w.tile_m == 0 || w.tile_n == 0 || w.tile_m % 16 != 0 || w.tile_n % 16 != 0
        || w.acc_bindings.is_empty() || w.acc_bindings.len() > 1024 {
        return None;
    }
    let mut rows = 0u32;
    let mut cols = 0u32;
    let height = if w.uses_wgmma {
        64u32
    } else {
        16u32
    };
    let mut i = 0usize;
    while i < w.acc_bindings.len()
        invariant
            i <= w.acc_bindings.len(),
        decreases w.acc_bindings.len() - i,
    {
        let b = &w.acc_bindings[i];
        if b.regs.len() < 4 || b.regs.len() > 128 || b.regs.len() % 4 != 0 || (!w.uses_wgmma
            && b.regs.len() != 4) {
            return None;
        }
        let end_m = b.m_tile_idx.checked_add(1)?.checked_mul(height)?;
        let end_n = b.n_tile_idx.checked_mul(8)?.checked_add((b.regs.len() as u32) * 2)?;
        if end_m > rows {
            rows = end_m;
        }
        if end_n > cols {
            cols = end_n;
        }
        i += 1;
    }
    if rows == 0 || cols == 0 || cols % 16 != 0 || w.tile_m % rows != 0 || w.tile_n % cols != 0
        || height == 0 || rows / height > 1024 {
        return None;
    }
    let mut r = 0u32;
    while r < rows / height
        invariant
            height > 0,
            r <= rows / height,
        decreases rows / height - r,
    {
        let mut cov = DisjointIntervals { spans: Vec::new() };
        let mut j = 0usize;
        while j < w.acc_bindings.len()
            invariant
                j <= w.acc_bindings.len(),
            decreases w.acc_bindings.len() - j,
        {
            let b = &w.acc_bindings[j];
            if b.m_tile_idx == r {
                let lo = b.n_tile_idx.checked_mul(8)?;
                let hi = lo.checked_add((b.regs.len() as u32).checked_mul(2)?)?;
                if !insert_disjoint_interval(&mut cov, lo, hi) {
                    return None;
                }
            }
            j += 1;
        }
        if !covers_exact_range(&cov, 0, cols) {
            return None;
        }
        r += 1;
    }
    let groups = w.consumer_wgs.len() as u32;
    if w.uses_wgmma {
        if rows != w.tile_m || cols != w.tile_n || groups.checked_mul(64)? != rows {
            return None;
        }
    } else if (w.tile_m / rows).checked_mul(w.tile_n / cols)? != groups.checked_mul(4)? {
        return None;
    }
    Some((rows, cols))
}

fn bind(f: &mut Frame, w: &GemmWitness) -> Option<()> {
    let mut i = 0usize;
    while i < w.acc_bindings.len()
        invariant
            i <= w.acc_bindings.len(),
        decreases w.acc_bindings.len() - i,
    {
        let b = &w.acc_bindings[i];
        f.coverage.push(DisjointIntervals { spans: Vec::new() });
        let mut j = 0usize;
        while j < b.regs.len()
            invariant
                j <= b.regs.len(),
            decreases b.regs.len() - j,
        {
            let id = b.regs[j].id;
            if at(&f.owners, id).is_some() {
                return None;
            }
            put(&mut f.owners, id, Owner { acc: i, slot: j, initialized: false, stored: false })?;
            j += 1;
        }
        i += 1;
    }
    Some(())
}

spec fn binding_covered(f: &Frame, w: &GemmWitness, i: int) -> bool {
    !f.producer && (!w.uses_wgmma || w.acc_bindings@[i].m_tile_idx == f.base_m / 64) ==> (i
        < f.coverage@.len() && spec_intervals_exact_range(f.coverage@[i].spans@, 0, w.tile_k as int)
        && forall|iters: nat, k: int|
        w.tile_k * iters <= u32::MAX ==> (#[trigger] prefix_contains(
            f.coverage@[i].spans@,
            w.tile_k as int,
            iters,
            k,
        ) <==> 0 <= k < w.tile_k * iters))
}

fn finish(f: &Frame, w: &GemmWitness) -> (res: Result<(), CheckRejection>)
    ensures
        res is Ok ==> f.finished && forall|i: int|
            0 <= i < w.acc_bindings@.len() ==> #[trigger] binding_covered(f, w, i),
{
    if !f.finished {
        return Err(failure(0, RejectCode::LoopStepMismatch));
    }
    if f.producer {
        if f.tid % 128 == 0 && f.loaded != w.ring.slices.len() {
            return Err(failure(0, RejectCode::ReductionCoverageGap));
        }
        return Ok(());
    }
    let mut i = 0usize;
    while i < w.acc_bindings.len()
        invariant
            i <= w.acc_bindings.len(),
            forall|j: int| 0 <= j < i ==> #[trigger] binding_covered(f, w, j),
        decreases w.acc_bindings.len() - i,
    {
        let b = &w.acc_bindings[i];
        if !w.uses_wgmma || b.m_tile_idx == f.base_m / 64 {
            if i >= f.coverage.len() || !complete(&f.coverage[i], w.tile_k) {
                return Err(failure(0, RejectCode::ReductionCoverageGap));
            }
            let mut j = 0usize;
            while j < b.regs.len()
                invariant
                    j <= b.regs.len(),
                decreases b.regs.len() - j,
            {
                if !matches!(at(&f.owners,b.regs[j].id),Some(Owner{stored:true,..})) {
                    return Err(failure(0, RejectCode::OutputCoverageIncomplete));
                }
                j += 1;
            }
        }
        i += 1;
    }
    Ok(())
}

fn check_path(
    c: &Contract,
    w: &GemmWitness,
    launch: &CoreLaunch,
    prog: &KernelProgram,
    inputs: &Vec<Tile>,
    outputs: &mut Vec<Tile>,
    tid: u32,
    producer: bool,
    base_m: u32,
    base_n: u32,
) -> Result<Vec<LoadOrigin>, CheckRejection> {
    let mut f = Frame {
        tid,
        producer,
        k_param: c.k_param,
        one_trip: c.k_max == w.tile_k as u64,
        out_buf: c.out,
        loaded: 0,
        origins: Vec::new(),
        base_m,
        base_n,
        in_loop: false,
        finished: false,
        live_in: Vec::new(),
        words: empty_regs(prog.reg_r_count),
        descs: empty_regs(prog.reg_rd_count),
        preds: empty_regs(prog.reg_p_count),
        owners: empty_regs(prog.reg_f_count),
        coverage: Vec::new(),
    };
    bind(&mut f, w).ok_or(failure(0, RejectCode::WitnessMismatch))?;
    walk(&mut f, w, launch, inputs, outputs, &prog.body, 32)?;
    finish(&f, w)?;
    Ok(f.origins)
}

fn check_paths(c: &Contract, w: &GemmWitness, launch: &CoreLaunch, prog: &KernelProgram) -> Result<
    (),
    CheckRejection,
> {
    let err = failure(0, RejectCode::WitnessMismatch);
    if prog.reg_r_count > 4096 || prog.reg_rd_count > 4096 || prog.reg_p_count > 4096
        || prog.reg_f_count > 4096 || w.consumer_wgs.is_empty() || w.consumer_wgs.len() > 7
        || w.producer_wg as usize > w.consumer_wgs.len() || launch.block[0] != (
    w.consumer_wgs.len() as u32 + 1) * 128 || launch.block[1] != 1 || launch.block[2] != 1 {
        return Err(err);
    }
    let axes = &w.epilogue_partition.axes;
    if axes.len() != 2 || axes[0].tile_size != w.tile_m || axes[1].tile_size != w.tile_n {
        return Err(err);
    }
    let inputs = input_tiles(c, w, launch).ok_or(err)?;
    let (rows, cols) = shape(w).ok_or(err)?;
    if cols == 0 || cols > w.tile_n {
        return Err(err);
    }
    let across = w.tile_n / cols;
    if across == 0 {
        return Err(err);
    }
    let mut outputs = Vec::new();
    let mut lane = 0u32;
    while lane < 128
        invariant
            lane <= 128,
            w.producer_wg <= 7,
            across > 0,
            w.consumer_wgs.len() <= 7,
        decreases 128 - lane,
    {
        check_path(
            c,
            w,
            launch,
            prog,
            &inputs,
            &mut outputs,
            w.producer_wg * 128 + lane,
            true,
            0,
            0,
        )?;
        lane += 1;
    }
    let mut group = 0usize;
    while group < w.consumer_wgs.len()
        invariant
            group <= w.consumer_wgs.len() <= 7,
            across > 0,
        decreases w.consumer_wgs.len() - group,
    {
        let wg = w.consumer_wgs[group];
        if wg == w.producer_wg || wg as usize > w.consumer_wgs.len() {
            return Err(err);
        }
        let mut j = 0usize;
        while j < group
            invariant
                j <= group,
                group < w.consumer_wgs.len(),
            decreases group - j,
        {
            if w.consumer_wgs[j] == wg {
                return Err(err);
            }
            j += 1;
        }
        let mut t = 0u32;
        let mut leader = Vec::new();
        while t < 128
            invariant
                t <= 128,
                group < 8,
                wg <= 7,
                across > 0,
            decreases 128 - t,
        {
            let warp = (group as u32) * 4 + t / 32;
            let (m, n) = if w.uses_wgmma {
                ((group as u32) * 64, 0)
            } else {
                (
                    (warp / across).checked_mul(rows).ok_or(err)?,
                    (warp % across).checked_mul(cols).ok_or(err)?,
                )
            };
            let loads = check_path(
                c,
                w,
                launch,
                prog,
                &inputs,
                &mut outputs,
                wg * 128 + t,
                false,
                m,
                n,
            )?;
            if t % 32 == 0 {
                leader = loads;
            } else if !same_loads(&leader, &loads) {
                return Err(failure(0, RejectCode::FragmentCoordMismatch));
            }
            t += 1;
        }
        group += 1;
    }
    Ok(())
}

#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub struct GemmNumericsCert {
    pub envelope: CoreErrorEnvelope,
    pub acc_count: u32,
    pub tile_k: u32,
}

/// Validate the contraction at every consumer lane. The protocol and partition checkers
/// separately establish ring ownership, CTA translation and output coverage across the grid.
pub fn check_gemm_mma_and_numerics(
    spec: &CoreOpSpec,
    launch: &CoreLaunch,
    profile: &HwNumericProfile,
    prog: &KernelProgram,
    witness: &GemmWitness,
) -> (res: Result<GemmNumericsCert, CheckRejection>)
    ensures
        res is Ok ==> res->Ok_0.tile_k == witness.tile_k && res->Ok_0.acc_count
            == witness.acc_bindings@.len() && env_wf(res->Ok_0.envelope) && spec_finite(
            res->Ok_0.envelope,
            profile.f32_max_finite,
        ),
        res is Ok ==> exists|a: CoreValueRange, b: CoreValueRange, t: CoreTolerance, k: u64|
         #[trigger]
            spec_contraction(spec, a, b, t, k, witness.tile_k) && spec_gemm_envelope(
                res->Ok_0.envelope,
                a,
                b,
                k,
                t,
                Some(DType::BF16),
                *profile,
            ) && spec_gemm_envelope_for_cast(
                res->Ok_0.envelope,
                a,
                b,
                k,
                t,
                DType::BF16,
                spec_contract_cast(spec),
                *profile,
            ),
{
    if !matches!((launch.target_arch,profile.target_arch), (TargetArch::Sm90,TargetArch::Sm90) | (TargetArch::Sm90a,TargetArch::Sm90a) | (TargetArch::Sm120,TargetArch::Sm120) | (TargetArch::Sm120a,TargetArch::Sm120a))
        || (witness.uses_wgmma && !target_supports_wgmma(launch.target_arch)) {
        return Err(numerical(RejectCode::InvalidAxioms));
    }
    if witness.acc_bindings.len() > 1024 {
        return Err(failure(0, RejectCode::WitnessMismatch));
    }
    if let CoreOpKind::Contract { k_dim, .. } = spec.op {
        if let Some(d) = spec_sem::find_dim_bound(spec, k_dim) {
            if witness.tile_k == 0 || d.multiple_of % (witness.tile_k as u64) != 0 {
                return Err(failure(0, RejectCode::LoopStepMismatch));
            }
        }
    }
    let c = contract(spec, launch, witness.tile_k).ok_or(failure(0, RejectCode::SpecKindMismatch))?;
    partition_nd::check_nd_partition(&witness.epilogue_partition, spec, launch)?;
    check_paths(&c, witness, launch, prog)?;
    let envelope = certify_gemm_error_envelope(
        c.a,
        c.b,
        c.k_max,
        witness.tile_k,
        c.tol,
        c.cast,
        profile,
    )?;
    assert(spec_gemm_envelope(envelope, c.a, c.b, c.k_max, c.tol, Some(DType::BF16), *profile));
    Ok(
        GemmNumericsCert {
            envelope,
            acc_count: witness.acc_bindings.len() as u32,
            tile_k: witness.tile_k,
        },
    )
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;
    use KernelInst::*;

    #[test]
    fn insert_disjoint_interval_merges_both_neighbors_and_rejects_overlap() {
        let mut cov = DisjointIntervals { spans: vec![] };
        for lo in [48, 16, 0] {
            assert!(insert_disjoint_interval(&mut cov, lo, lo + 16));
        }
        assert!(!covers_exact_range(&cov, 0, 64));
        for (lo, hi) in [(16, 32), (31, 33), (32, 49), (64, 64), (16, 0)] {
            assert!(!insert_disjoint_interval(&mut cov, lo, hi));
        }
        assert!(insert_disjoint_interval(&mut cov, 32, 48));
        assert_eq!(cov.spans, [KInterval { lo: 0, hi: 64 }]);
        assert!(covers_exact_range(&cov, 0, 64));
        assert!(!covers_exact_range(&cov, 0, 48));
        let mut malformed = DisjointIntervals {
            spans: vec![KInterval { lo: 0, hi: 20 }, KInterval { lo: 16, hi: 32 }],
        };
        assert!(!insert_disjoint_interval(&mut malformed, 32, 48));
        assert!(!covers_exact_range(&malformed, 0, 32));
    }

    fn dy(m: i128, e: i64) -> CoreDy {
        CoreDy { m, e }
    }

    fn range() -> CoreValueRange {
        CoreValueRange {
            lo: dy(-1, -1),
            hi: dy(1, -1),
        }
    }

    fn tolerance() -> CoreTolerance {
        // Binary64 values of 0.01 and 0.015.
        CoreTolerance {
            abs_tol: dy(0x147ae147ae147b, -59),
            rel_tol: dy(0x1eb851eb851eb8, -59),
            scale_by_magnitude: true,
        }
    }

    fn profile(target_arch: TargetArch) -> HwNumericProfile {
        hw_profile(target_arch)
    }

    #[test]
    fn certify_gemm_error_envelope_includes_both_bf16_roundings() {
        let mut ax = profile(TargetArch::Sm120a);
        let cast = Some(DType::BF16);
        let e = certify_gemm_error_envelope(range(), range(), 16384, 64, tolerance(), cast, &ax)
            .unwrap();
        assert!(dy_le(core_dy_from_int(4096), e.ideal_hi));
        assert!(dy_le(dy(1, -7), e.mag_rel));
        assert!(dy_le(dy(1, -16), e.mag_abs));
        assert!(dy_le(e.mag_rel, tolerance().rel_tol));
        let tight = CoreTolerance {
            abs_tol: dy(0x112e0be826d695, -82),
            rel_tol: dy(0x112e0be826d695, -82),
            scale_by_magnitude: true,
        };
        assert_eq!(
            certify_gemm_error_envelope(range(), range(), 16384, 64, tight, cast, &ax)
                .unwrap_err()
                .code,
            RejectCode::ErrorExceedsTolerance
        );
        ax.f32_max_finite = core_dy_from_int(15);
        assert_eq!(
            certify_gemm_error_envelope(range(), range(), 64, 64, tolerance(), cast, &ax)
                .unwrap_err()
                .code,
            RejectCode::OutputNotProvablyFinite
        );
    }

    fn r(id: u32) -> Reg32 {
        Reg32 { id }
    }
    fn rd(id: u32) -> Reg64 {
        Reg64 { id }
    }
    fn f(id: u32) -> RegF32 {
        RegF32 { id }
    }
    fn val(val: u32) -> U32Operand {
        U32Operand::Imm { val }
    }
    fn reg(id: u32) -> U32Operand {
        U32Operand::Reg { reg: r(id) }
    }
    fn stmt(inst: KernelInst) -> KernelStmt {
        KernelStmt::Inst { site_id: 1, inst }
    }
    fn add(dst: u32, lhs: u32, rhs: U32Operand) -> KernelInst {
        AddU32 {
            dst_r: r(dst),
            lhs_r: r(lhs),
            rhs_u32: rhs,
        }
    }
    fn shl(dst: u32, src: u32, shift: u32) -> KernelInst {
        ShlB32 {
            dst_r: r(dst),
            src_r: r(src),
            shift,
        }
    }
    fn shr(dst: u32, src: u32, shift: u32) -> KernelInst {
        ShrU32 {
            dst_r: r(dst),
            src_r: r(src),
            shift,
        }
    }
    fn mask(dst: u32, src: u32, mask: u32) -> KernelInst {
        AndB32 {
            dst_r: r(dst),
            src_r: r(src),
            mask,
        }
    }
    fn xor(dst: u32, lhs: u32, rhs: u32) -> KernelInst {
        XorB32 {
            dst_r: r(dst),
            lhs_r: r(lhs),
            rhs_u32: reg(rhs),
        }
    }

    #[derive(PartialEq, Eq, Copy, Clone)]
    enum Edit {
        Valid,
        Skip,
        SkipWithWitness,
        MissingBand,
        WrongBand,
        WrongStore,
        WrongK,
        StorageOnly,
        ScrambleK,
        WeakAlignment,
        SwapFragments,
        SwapRows,
        Duplicate,
        Gap,
        BadScale,
        BadDescriptor,
        ChangeBase,
    }

    fn reduction(body: Vec<KernelStmt>, edit: Edit) -> KernelStmt {
        KernelStmt::WhileLtU32 {
            site_id: 2,
            iv: r(1),
            limit: r(0),
            step: if matches!(edit, Edit::Skip | Edit::SkipWithWitness) {
                128
            } else {
                64
            },
            cond_pred: Pred { id: 1 },
            loop_state_u32: vec![],
            loop_state_f32: vec![],
            body,
        }
    }

    fn consumer(wide: bool, edit: Edit) -> Vec<KernelStmt> {
        let mut body: Vec<_> = (0..16)
            .map(|i| {
                stmt(MovF32 {
                    dst_f: f(i),
                    src_f32: F32Operand::Bits { bits: 0 },
                })
            })
            .collect();
        body.extend(
            [
                mask(10, 3, 15),
                shl(11, 5, 4),
                add(12, 11, reg(10)),
                shr(13, 3, 4),
                shl(14, 13, 4),
                mask(15, 3, 7),
                shl(16, 15, 4),
            ]
            .map(stmt),
        );
        let mut inner = vec![];
        if wide {
            for i in 0..2 {
                inner.extend(
                    [
                        shr(20, 7 + i, 4),
                        mask(21, 20, 0x3fff),
                        CvtU64U32 {
                            dst_rd: rd(0),
                            src_r: r(21),
                        },
                        OrB64Imm {
                            dst_rd: rd(i + 1),
                            src_rd: rd(0),
                            imm64: 0x4000_0040_0001_0000,
                        },
                    ]
                    .map(stmt),
                );
            }
            inner.push(stmt(WgmmaFence));
        } else {
            // LHS: lane % 16 selects the row. RHS: bit four selects the second eight columns.
            body.extend(
                [
                    shl(17, 12, 7),
                    add(17, 17, reg(14)),
                    add(17, 7, reg(17)),
                    shl(18, 13, 3),
                    add(18, 18, reg(15)),
                    shl(18, 18, 7),
                    mask(19, 3, 8),
                    shl(19, 19, 1),
                    add(18, 18, reg(19)),
                    add(18, 8, reg(18)),
                ]
                .map(stmt),
            );
        }
        if edit == Edit::ScrambleK {
            // Odd suppliers exchange whole 16-element K blocks on both operands. Every
            // individual lane still sees exactly the same disjoint set of K intervals.
            body.extend([mask(44, 3, 1), shl(44, 44, 5), xor(16, 16, 44)].map(stmt));
        }
        for mut sub in [2, 0, 3, 1] {
            if sub == 1 && edit == Edit::Gap {
                continue;
            }
            if sub == 1 && edit == Edit::Duplicate {
                sub = 0;
            }
            if wide {
                inner.extend(
                    [
                        AddU64Imm {
                            dst_rd: rd(3),
                            lhs_rd: rd(1),
                            imm64: 2 * sub as u64,
                        },
                        AddU64Imm {
                            dst_rd: rd(4),
                            lhs_rd: rd(2),
                            imm64: if edit == Edit::BadDescriptor {
                                0
                            } else {
                                2 * sub as u64
                            },
                        },
                        WgmmaMmaAsyncSsBf16 {
                            d_regs: (0..16).map(f).collect(),
                            desc_a: rd(3),
                            desc_b: rd(4),
                            n_dim: 32,
                            scale_d: edit != Edit::BadScale,
                            trans_a: false,
                            trans_b: false,
                        },
                    ]
                    .map(stmt),
                );
            } else {
                let a_r4 = [24, 25, 26, 27].map(r);
                inner.extend(
                    [
                        add(20, 17, val(32 * sub)),
                        xor(21, 20, 16),
                        LdMatrixX4B16 {
                            dst_r4: a_r4,
                            addr_r: r(21),
                            trans: false,
                        },
                    ]
                    .map(stmt),
                );
                for strip in [1, 0] {
                    inner.extend(
                        [
                            add(22, 18, val(32 * sub + 2048 * strip)),
                            xor(23, 22, 16),
                            LdMatrixX4B16 {
                                dst_r4: [28, 29, 30, 31].map(r),
                                addr_r: r(23),
                                trans: false,
                            },
                        ]
                        .map(stmt),
                    );
                    for half in [1, 0] {
                        let d_f4 = [0, 1, 2, 3].map(|i| f(i + strip * 8 + half * 4));
                        let mut b_r2 = [28, 29].map(|i| r(i + 2 * half));
                        if edit == Edit::SwapFragments && half == 0 {
                            b_r2.swap(0, 1);
                        }
                        inner.push(stmt(MmaSyncBf16M16N8K16 {
                            d_f4,
                            a_r4,
                            b_r2,
                            c_f4: d_f4,
                        }));
                    }
                }
            }
        }
        if wide {
            inner.extend([WgmmaCommitGroup, WgmmaWaitGroup { max_pending: 0 }].map(stmt));
        }
        if edit == Edit::ChangeBase {
            inner.push(stmt(add(7, 7, val(32))));
        }
        body.push(reduction(inner, edit));
        body.extend(
            [
                shl(40, 12, 6),
                add(40, 40, reg(14)),
                add(40, 9, reg(40)),
                add(41, 40, val(32)),
            ]
            .map(stmt),
        );
        // Reverse packing and delay both stores until the second strip is ready.
        for i in (0..8).rev() {
            body.push(stmt(CvtRnBf16x2F32 {
                dst_r: r(32 + i),
                hi_f: f(2 * i + 1),
                lo_f: f(2 * i),
            }));
        }
        for strip in 0..2 {
            let mut vals_r4 = [32, 33, 34, 35].map(|i| r(i + strip * 4));
            if edit == Edit::SwapRows {
                vals_r4.swap(0, 1);
            }
            body.push(stmt(StMatrixX4B16 {
                addr_r: r(40 + strip),
                vals_r4,
                trans: false,
            }));
        }
        body
    }

    fn check_ir(wide: bool, edit: Edit) -> Result<GemmNumericsCert, CheckRejection> {
        let target_arch = if wide {
            TargetArch::Sm90a
        } else {
            TargetArch::Sm120a
        };
        let mut body: Vec<_> = [
            LoadParamU32 {
                dst_r: r(0),
                param_id: 0,
            },
            MovU32 {
                dst_r: r(1),
                src_u32: val(0),
            },
            ReadSpecial {
                dst_r: r(2),
                reg: SpecialReg::TidX,
            },
            ReadSpecial {
                dst_r: r(3),
                reg: SpecialReg::LaneId,
            },
            MovU32 {
                dst_r: r(4),
                src_u32: val(0),
            },
            ReadSpecial {
                dst_r: r(42),
                reg: SpecialReg::CtaIdY,
            },
            ReadSpecial {
                dst_r: r(43),
                reg: SpecialReg::CtaIdX,
            },
            shl(42, 42, 6),
            shl(43, 43, 5),
            SetpU32 {
                dst_p: Pred { id: 2 },
                op: CmpOp::Eq,
                lhs_r: r(2),
                rhs_u32: val(0),
            },
            shr(5, 2, 5),
            mask(5, 5, 3),
            shr(6, 2, 7),
            SetpU32 {
                dst_p: Pred { id: 0 },
                op: CmpOp::Eq,
                lhs_r: r(6),
                rhs_u32: val(0),
            },
        ]
        .map(stmt)
        .into();
        body.extend((0..3).map(|i| {
            stmt(SmemBase {
                dst_r: r(7 + i),
                region_id: i,
            })
        }));
        let loads = (0..2)
            .map(|i| {
                stmt(TmaLoadG2S {
                    map_id: i,
                    desc_rd: rd(i),
                    dst_smem: r(7 + i),
                    coords: vec![
                        if edit == Edit::WrongK { r(4) } else { r(1) },
                        match (i, edit) {
                            (0, Edit::MissingBand) => r(4),
                            (1, Edit::WrongBand) => r(42),
                            _ => r(42 + i),
                        },
                    ],
                    mbar: MbarTarget::StaticRegion { region_id: 3 },
                })
            })
            .collect();
        let leader = |then_body| KernelStmt::If {
            site_id: 4,
            cond: Pred { id: 2 },
            then_body,
            else_body: vec![],
        };
        body.push(KernelStmt::If {
            site_id: 3,
            cond: Pred { id: 0 },
            then_body: vec![
                reduction(vec![leader(loads)], edit),
                leader(vec![stmt(TmaStoreS2G {
                    map_id: 2,
                    desc_rd: rd(2),
                    coords: if edit == Edit::WrongStore {
                        vec![r(42), r(43)]
                    } else {
                        vec![r(43), r(42)]
                    },
                    src_smem: r(9),
                })]),
            ],
            else_body: consumer(wide, edit),
        });
        let prog = KernelProgram {
            reg_p_count: 3,
            reg_h_count: 0,
            reg_r_count: 45,
            reg_rd_count: 5,
            reg_f_count: 16,
            body,
        };
        let spec = CoreOpSpec {
            op: CoreOpKind::Contract {
                lhs_buf: 0,
                rhs_buf: 1,
                out_buf: 2,
                m_dim: 0,
                n_dim: 1,
                k_dim: 2,
                transpose_rhs: true,
                out_cast: (edit != Edit::StorageOnly).then_some(DType::BF16),
            },
            dims: (0..3)
                .map(|dim_id| {
                    let tile = if dim_id == 1 { 32 } else { 64 };
                    CoreDimBound {
                        dim_id,
                        min: tile,
                        max: 16384,
                        multiple_of: tile,
                    }
                })
                .collect(),
            buffers: (0..3)
                .map(|id| CoreBufferSpec {
                    buf_id: id,
                    dtype: DType::BF16,
                    dims: [[0, 2], [1, 2], [0, 1]][id as usize]
                        .map(|dim_id| DimExpr::Dim { dim_id })
                        .into(),
                    writable: id == 2,
                    value_range: (id != 2).then(range),
                    tolerance: (id == 2).then(tolerance),
                })
                .collect(),
            min_acc_dtype: DType::F32,
            require_finite: true,
        };
        let launch = CoreLaunch {
            entry_name: vec![],
            target_arch,
            block: [256, 1, 1],
            grid: [
                DimExpr::CdivConst {
                    dim_id: 1,
                    divisor: 32,
                },
                DimExpr::CdivConst {
                    dim_id: 0,
                    divisor: 64,
                },
                DimExpr::Const { val: 1 },
            ],
            static_smem_bytes: 0,
            dynamic_smem_bytes: 0,
            max_smem_limit: 0,
            maxnreg: None,
            params: vec![CoreParamDecl {
                param_id: 0,
                name: vec![],
                kind: CoreParamKind::ScalarDim { dim_id: 2 },
            }],
            tensor_maps: (0..3)
                .map(|map_id| CoreTensorMapDecl {
                    map_id,
                    buf_id: map_id,
                    box_dims: [[64, 64], [64, 32], [32, 64]][map_id as usize].into(),
                    elem_strides: vec![1, 1],
                    swizzle: if map_id == 2 {
                        SwizzleKind::Linear
                    } else {
                        SwizzleKind::Xor128B
                    },
                    oob_zero: false,
                })
                .collect(),
            shared_regions: (0..3)
                .map(|region_id| CoreSharedDecl {
                    region_id,
                    name: vec![],
                    is_extern: region_id == 0,
                    align_bytes: if edit == Edit::WeakAlignment {
                        128
                    } else {
                        1024
                    },
                    elem_kind: SharedElemKind::B8,
                    elem_bytes: 1,
                    count: if region_id == 0 { 0 } else { 8192 },
                })
                .collect(),
        };
        let slices = (0..2)
            .map(|i| {
                let rows = if i == 0 { 64 } else { 32 };
                StageSliceWitness {
                    smem_region_id: i,
                    base_offset: 0,
                    stage_stride: rows * 128,
                    tile_bytes: rows * 128,
                    map_id: i,
                    buf_id: i,
                    swizzle: SwizzleKind::Xor128B,
                    role: if i == 0 {
                        TileRole::ContractLhs
                    } else {
                        TileRole::ContractRhs
                    },
                    logical_rows: rows,
                    logical_cols: 64,
                    row_offset_in_cta: 0,
                    col_offset_in_cta: 0,
                }
            })
            .collect();
        let width = if wide { 16 } else { 4 };
        let acc_bindings = (0..16 / width)
            .map(|i| GemmAccBinding {
                m_tile_idx: 0,
                n_tile_idx: i,
                regs: (i * width..(i + 1) * width).map(f).collect(),
            })
            .collect();
        let w = GemmWitness {
            tile_m: 64,
            tile_n: 32,
            tile_k: if edit == Edit::SkipWithWitness {
                128
            } else {
                64
            },
            producer_wg: 0,
            consumer_wgs: vec![1],
            ring: RingChannelWitness {
                full_mb_region: 3,
                empty_mb_region: 4,
                n_stages: 2,
                consumer_threads: 128,
                stage_tx_bytes: 12288,
                slices,
            },
            uses_wgmma: wide,
            acc_bindings,
            epilogue_partition: TilePartitionWitness {
                out_buf_id: 2,
                axes: (0..2)
                    .map(|dim_id| AxisPartitionWitness {
                        dim_expr: DimExpr::Dim { dim_id },
                        cta_axis: Some(1 - dim_id as u8),
                        reversed_cta: false,
                        tile_size: if dim_id == 0 { 64 } else { 32 },
                        sub_tiles: 1,
                        sub_tile_order: vec![0],
                        sub_tile_inverse: vec![0],
                    })
                    .collect(),
            },
        };
        check_gemm_mma_and_numerics(&spec, &launch, &profile(target_arch), &prog, &w)
    }

    #[test]
    fn check_gemm_mma_and_numerics_accepts_reordered_reductions_and_packing() {
        assert_eq!(check_ir(false, Edit::Valid).unwrap().acc_count, 4);
        assert_eq!(check_ir(true, Edit::Valid).unwrap().acc_count, 1);
    }

    #[test]
    fn check_gemm_mma_and_numerics_rejects_skip_k_tiles_and_duplicate_subtiles() {
        for wide in [false, true] {
            for (edit, reason) in [
                (Edit::Skip, RejectCode::LoopStepMismatch),
                (Edit::SkipWithWitness, RejectCode::LoopStepMismatch),
                (Edit::Duplicate, RejectCode::ReductionCoverageDuplicate),
                (Edit::Gap, RejectCode::ReductionCoverageGap),
                (Edit::SwapRows, RejectCode::OutputValueMismatch),
            ] {
                assert_eq!(check_ir(wide, edit).unwrap_err().code, reason);
            }
        }
    }

    #[test]
    fn check_gemm_mma_and_numerics_rejects_swap_mma_k_fragments_and_bad_descriptors() {
        for (wide, edit) in [
            (false, Edit::SwapFragments),
            (false, Edit::ChangeBase),
            (true, Edit::ChangeBase),
            (true, Edit::BadDescriptor),
            (true, Edit::BadScale),
        ] {
            assert_eq!(
                check_ir(wide, edit).unwrap_err().code,
                RejectCode::FragmentCoordMismatch
            );
        }
    }

    #[test]
    fn received_pair_covers_each_element_once_and_rejects_scrambled_suppliers() {
        for lhs in [true, false] {
            let mut seen = [[false; 16]; 16];
            for lane in 0..32 {
                for slot in 0..4 {
                    let pair = received_pair(lhs, 0, 0, lane, slot).unwrap();
                    for col in pair.k..pair.k + 2 {
                        let cell = &mut seen[pair.row as usize][col as usize];
                        assert!(!*cell);
                        *cell = true;
                    }
                }
            }
            assert_eq!(seen, [[true; 16]; 16]);
        }
        assert_eq!(
            check_ir(false, Edit::ScrambleK).unwrap_err().code,
            RejectCode::FragmentCoordMismatch
        );
    }

    #[test]
    fn coordinate_preserves_offsets_and_rejects_ring_state_as_a_constant() {
        let axis = AxisPartitionWitness {
            dim_expr: DimExpr::Dim { dim_id: 0 },
            cta_axis: Some(2),
            reversed_cta: false,
            tile_size: 128,
            sub_tiles: 2,
            sub_tile_order: vec![0, 1],
            sub_tile_inverse: vec![0, 1],
        };
        let z = Word::Coordinate {
            axis: 2,
            stride: 1,
            offset: 0,
        };
        let band = scale(z, 128).unwrap();
        let row = combine(band, Word::Scalar(64), false).unwrap();
        assert_eq!(coordinate(row, &axis), Some(64));
        assert!(matches!(
            combine(Word::Index(0), Word::Scalar(16), false),
            Some(Word::Index(16))
        ));
        for base in [band, Word::Index(0)] {
            assert!(combine(base, Word::Ring(0), false).is_none());
        }
    }

    #[test]
    fn check_gemm_mma_and_numerics_rejects_incorrect_global_tma_rectangles() {
        for wide in [false, true] {
            for edit in [
                Edit::MissingBand,
                Edit::WrongBand,
                Edit::WrongStore,
                Edit::WrongK,
            ] {
                assert_eq!(
                    check_ir(wide, edit).unwrap_err().code,
                    RejectCode::FragmentCoordMismatch
                );
            }
        }
    }

    #[test]
    fn check_gemm_mma_and_numerics_distinguishes_bf16_storage_from_reference_cast() {
        let storage = check_ir(false, Edit::StorageOnly).unwrap().envelope;
        let both = check_ir(false, Edit::Valid).unwrap().envelope;
        let ax = profile(TargetArch::Sm120a);
        assert!(dy_le(ax.bf16_cast_rel, storage.mag_rel));
        assert!(dy_lt(storage.mag_rel, both.mag_rel));
        assert_eq!(
            against_rounded_spec(storage, ax.bf16_cast_rel, ax.bf16_cast_abs),
            Some(both)
        );
    }

    #[test]
    fn step_abs_eff_bounds_the_nominal_exponent_and_product_anchors() {
        let base = dy(1, -146);
        let zero = CoreValueRange {
            lo: dy(0, 0),
            hi: dy(0, 0),
        };
        let normal = CoreValueRange {
            lo: dy(1, -126),
            hi: dy(1, -1),
        };
        let tiny = CoreValueRange {
            lo: dy(1, -133),
            hi: dy(1, -133),
        };
        assert_eq!(step_abs_eff(zero, range(), base), Some(base));
        assert_eq!(step_abs_eff(normal, normal, base), Some(base));
        assert!(dy_le(
            dy(1, -26),
            step_abs_eff(range(), range(), base).unwrap()
        ));
        let nominal = dy(17 * ((1 << 23) + 1), -175);
        let anchored = step_abs_eff(tiny, normal, base).unwrap();
        assert!(dy_le(dy_add_up(base, nominal).unwrap(), anchored));
        assert_eq!(step_abs_eff(normal, tiny, base), Some(anchored));
    }

    #[test]
    fn locate_decodes_swizzles_in_physical_atoms_and_requires_aligned_software_crossings() {
        for (swizzle, pitch, mask) in [
            (SwizzleKind::Xor32B, 32, 1),
            (SwizzleKind::Xor64B, 64, 3),
            (SwizzleKind::Xor128B, 128, 7),
        ] {
            let tile = Tile {
                region: 0,
                base: 1024,
                rows: 16,
                cols: pitch / 2,
                row: 0,
                col: 0,
                swizzle,
                role: TileRole::ContractLhs,
            };
            let tiles = vec![tile];
            for logical in (0..16 * pitch).step_by(16) {
                let physical = logical ^ (((logical >> 7) & mask) << 4);
                let (_, row, col) = locate(&tiles, 0, tile.base + physical, None).unwrap();
                assert_eq!((row, col), (logical / pitch, logical % pitch / 2));
            }
        }
        assert_eq!(
            check_ir(false, Edit::WeakAlignment).unwrap_err().code,
            RejectCode::WitnessMismatch
        );
        assert!(check_ir(true, Edit::WeakAlignment).is_ok());
    }
}
