//! Nonemptiness of one BF16 MMA cell and the error guarantee for every permitted word.
//! Nearest-even supplies an existence witness, not a restriction on the device result.
use super::*;
use verimath_model::rounding::*;

mod controls;

verus! {

impl Bf16Dot {
    /// Independent real reference on the decoded operands. `Number::times` multiplies
    /// magnitudes, and `plus` adds them without cancellation, including the old C.
    pub open spec fn decoded(self, n: nat) -> Number
        recommends
            n <= self.a.len(),
            n <= self.b.len(),
    {
        exact(Storage::F32.decode(self.c as int)).plus(
            sum(
                n,
                |k: int|
                    exact(Storage::Bf16.decode(self.a[k] as int)).times(
                        exact(Storage::Bf16.decode(self.b[k] as int)),
                    ),
            ),
        )
    }

    /// The radius used in both the headroom check and the output comparison.
    pub open spec fn radius(self, arch: TargetArch) -> SpecRat
        recommends
            self.a.len() == 16 && self.b.len() == 16,
            bf16_range(self.a, 16) is Some,
            bf16_range(self.b, 16) is Some,
    {
        let p = spec_hw_profile(arch);
        let a = bf16_range(self.a, 16)->Some_0;
        let b = bf16_range(self.b, 16)->Some_0;
        rat_add(
            rat_mul(dy_to_rat(p.mma_bf16_step_rel), self.sums(16).1),
            rat_add(dy_to_rat(p.mma_bf16_step_abs), spec_bf16_subnormal_anchor_bound(p, a, b)),
        )
    }

    /// Exactly the input-side guards of `permits`. Neither a candidate output
    /// nor a rounding-mode or accumulation-order assumption is needed.
    pub open spec fn has_headroom(self, arch: TargetArch) -> bool {
        &&& self.a.len() == 16 && self.b.len() == 16
        &&& Storage::F32.finite(self.c as int)
        &&& bf16_range(self.a, 16) is Some
        &&& bf16_range(self.b, 16) is Some
        &&& spec_hw_f32_finite(spec_hw_profile(arch), rat_add(self.sums(16).1, self.radius(arch)))
    }
}

/// The two range checks do not exclude any finite BF16 vector of the right length.
pub proof fn lemma_finite_range(v: Seq<u16>, n: nat)
    requires
        0 < n <= v.len(),
        forall|i: int| 0 <= i < n ==> Storage::Bf16.finite(#[trigger] v[i] as int),
    ensures
        bf16_range(v, n) is Some,
    decreases n,
{
    if n > 1 {
        lemma_finite_range(v, (n - 1) as nat);
    }
}

proof fn product_magnitude(a: real, b: real)
    ensures
        abs(a * b) == abs(a) * abs(b),
{
    assert(abs(a * b) == abs(a) * abs(b)) by (nonlinear_arith);
}

/// Relate both rational sums to the decoded reference on any prefix. Each
/// earlier magnitude is bounded by the later one, even when the sum shrinks.
pub proof fn lemma_dot_prefix(dot: Bf16Dot, n: nat)
    requires
        dot.a.len() == 16 && dot.b.len() == 16,
        Storage::F32.finite(dot.c as int),
        bf16_range(dot.a, 16) is Some,
        bf16_range(dot.b, 16) is Some,
        n <= 16,
    ensures
        ({
            let (x, m) = dot.sums(n);
            let r = dot.decoded(n);
            &&& rat_wf(x) && rat_wf(m)
            &&& r.valid && r.x == rat_real(x) && r.mag == rat_real(m)
            &&& abs(r.x) <= r.mag
            &&& abs(Storage::F32.decode(dot.c as int)) <= r.mag
            &&& forall|k: nat| k <= n ==> rat_real((#[trigger] dot.sums(k)).1) <= r.mag
        }),
    decreases n,
{
    if n == 0 {
        let c = mma_dy(Storage::F32, dot.c as int);
        lemma_mma_decode(Storage::F32, dot.c as int);
        lemma_dy_to_rat_def(c);
        lemma_rat_abs(dy_to_rat(c));
    } else {
        let k = (n - 1) as nat;
        lemma_dot_prefix(dot, k);
        lemma_bf16_range(dot.a, 16, k as int);
        lemma_bf16_range(dot.b, 16, k as int);
        let t = Storage::Bf16;
        let a = dot.a[k as int] as int;
        let b = dot.b[k as int] as int;
        lemma_mma_decode(t, a);
        lemma_mma_decode(t, b);
        lemma_dy_to_rat_def(mma_dy(t, a));
        lemma_dy_to_rat_def(mma_dy(t, b));
        let u = dy_to_rat(mma_dy(t, a));
        let v = dy_to_rat(mma_dy(t, b));
        lemma_rat_mul(u, v);
        let prod = rat_mul(u, v);
        lemma_rat_abs(prod);
        product_magnitude(t.decode(a), t.decode(b));
        let (x, m) = dot.sums(k);
        lemma_rat_add(x, prod);
        lemma_rat_add(m, rat_abs(prod));
    }
}

// The model needs only nonnegativity here. Keep the *actual* alignment
// allowance (including its conditional zero branch) in the final estimate.
proof fn anchor_nonnegative(p: HwNumericProfile, a: CoreValueRange, b: CoreValueRange)
    requires
        rat_wf(dy_to_rat(p.mma_bf16_step_rel)),
    ensures
        rat_wf(spec_bf16_subnormal_anchor_bound(p, a, b)),
        rat_real(spec_bf16_subnormal_anchor_bound(p, a, b)) >= 0real,
{
    let ma = spec_range_abs_max(a);
    let mb = spec_range_abs_max(b);
    if rat_lt(rat_zero(), ma) && rat_lt(rat_zero(), mb) && (spec_range_may_subnormal(p, a)
        || spec_range_may_subnormal(p, b)) {
        lemma_dy_to_rat_def(a.lo);
        lemma_dy_to_rat_def(a.hi);
        lemma_dy_to_rat_def(b.lo);
        lemma_dy_to_rat_def(b.hi);
        lemma_rat_abs(dy_to_rat(a.lo));
        lemma_rat_abs(dy_to_rat(a.hi));
        lemma_rat_abs(dy_to_rat(b.lo));
        lemma_rat_abs(dy_to_rat(b.hi));
        let norm = dy_int_to_rat(1, p.bf16_subnormal_exp as int);
        let high = rat_max(rat_max(ma, mb), norm);
        let rel = dy_to_rat(p.mma_bf16_step_rel);
        let ulp = dy_int_to_rat(1, -24);
        lemma_dy_int_to_rat_def(1, p.bf16_subnormal_exp as int);
        lemma_dy_int_to_rat_def(1, -24);
        lemma_rat_abs(ulp);
        lemma_rat_mul(norm, high);
        lemma_rat_mul(rel, rat_mul(norm, high));
        lemma_rat_mul(ma, mb);
        lemma_rat_mul(ulp, rat_mul(ma, mb));
        let nominal = rat_mul(rel, rat_mul(norm, high));
        let product = rat_mul(ulp, rat_mul(ma, mb));
        lemma_rat_compare(nominal, product);
        assert(rat_real(product) >= 0real) by (nonlinear_arith)
            requires
                rat_real(product) == rat_real(ulp) * (rat_real(ma) * rat_real(mb)),
                rat_real(ma) >= 0real,
                rat_real(mb) >= 0real,
                rat_real(ulp) > 0real,
        ;
        assert(rat_real(rat_max(nominal, product)) >= rat_real(product));
    } else {
        assert(rat_real(rat_zero()) == 0real) by (compute);
    }
}

// Compare the selected profile directly with both alternatives in lemma_cell_error.
proof fn profile_bounds(arch: TargetArch)
    ensures
        ({
            let p = spec_hw_profile(arch);
            &&& rat_wf(dy_to_rat(p.mma_bf16_step_rel))
            &&& rat_wf(dy_to_rat(p.mma_bf16_step_abs))
            &&& rat_wf(dy_to_rat(p.f32_max_finite))
            &&& real_dy(p.mma_bf16_step_rel) >= 1real / 16777216real
            &&& real_dy(p.mma_bf16_step_abs) >= two(-149) > 0real
            &&& real_dy(p.f32_max_finite) == two(128) - two(104) < two(128) - two(103)
        }),
{
    match arch {
        TargetArch::Sm90 | TargetArch::Sm90a => {},
        TargetArch::Sm120 | TargetArch::Sm120a => {},
    }
    reveal(vstd::arithmetic::power::pow);
    reveal(dy_to_rat);
    reveal(dy_int_to_rat);
    assert(real_dy(hopper_sm90::HOPPER_MMA_BF16_STEP_REL) >= 1real / 16777216real && real_dy(
        hopper_sm90::HOPPER_MMA_BF16_STEP_ABS,
    ) >= two(-149) > 0real && real_dy(hopper_sm90::HOPPER_F32_MAX_FINITE) == two(128) - two(104)
        < two(128) - two(103)) by (compute);
    let p = spec_hw_profile(arch);
    lemma_dy_to_rat_def(p.mma_bf16_step_rel);
    lemma_dy_to_rat_def(p.mma_bf16_step_abs);
    lemma_dy_to_rat_def(p.f32_max_finite);
}

proof fn enclosure(dot: Bf16Dot, arch: TargetArch)
    requires
        dot.has_headroom(arch),
        rat_wf(dot.sums(16).0) && rat_wf(dot.sums(16).1),
        abs(rat_real(dot.sums(16).0)) <= rat_real(dot.sums(16).1),
    ensures
        ({
            let p = spec_hw_profile(arch);
            let a = bf16_range(dot.a, 16)->Some_0;
            let b = bf16_range(dot.b, 16)->Some_0;
            let anchor = spec_bf16_subnormal_anchor_bound(p, a, b);
            let (x, m) = dot.sums(16);
            let err = rat_real(dot.radius(arch));
            &&& rat_wf(dot.radius(arch)) && rat_wf(anchor) && rat_real(anchor) >= 0real
            &&& err == real_dy(p.mma_bf16_step_rel) * rat_real(m) + real_dy(p.mma_bf16_step_abs)
                + rat_real(anchor)
            &&& err >= two(-149) > 0real
            &&& 16777216real * err >= rat_real(m)
            &&& rat_real(m) + err <= real_dy(p.f32_max_finite)
            &&& Storage::F32.castable(rat_real(x))
        }),
{
    profile_bounds(arch);
    let p = spec_hw_profile(arch);
    let a = bf16_range(dot.a, 16)->Some_0;
    let b = bf16_range(dot.b, 16)->Some_0;
    let anchor = spec_bf16_subnormal_anchor_bound(p, a, b);
    anchor_nonnegative(p, a, b);
    let (x, m) = dot.sums(16);
    let rel = dy_to_rat(p.mma_bf16_step_rel);
    let base = dy_to_rat(p.mma_bf16_step_abs);
    lemma_rat_mul(rel, m);
    lemma_rat_add(base, anchor);
    lemma_rat_add(rat_mul(rel, m), rat_add(base, anchor));
    let r = dot.radius(arch);
    lemma_rat_add(m, r);
    lemma_rat_abs(rat_add(m, r));
    lemma_rat_compare(rat_abs(rat_add(m, r)), dy_to_rat(p.f32_max_finite));
    assert(16777216real * (rat_real(rel) * rat_real(m)) >= rat_real(m)) by (nonlinear_arith)
        requires
            rat_real(rel) >= 1real / 16777216real,
            rat_real(m) >= 0real,
    ;
}

proof fn cell_comparison(dot: Bf16Dot, arch: TargetArch, d: u32)
    requires
        dot.has_headroom(arch),
        Storage::F32.finite(d as int),
        rat_wf(dot.sums(16).0),
        rat_wf(dot.radius(arch)),
    ensures
        dot.permits(arch, d) == (distance(d as int, dot.sums(16).0) <= rat_real(dot.radius(arch))),
{
    let x = dot.sums(16).0;
    let word = mma_dy(Storage::F32, d as int);
    lemma_mma_decode(Storage::F32, d as int);
    lemma_dy_to_rat_def(word);
    lemma_rat_sub(dy_to_rat(word), x);
    let delta = rat_sub(dy_to_rat(word), x);
    lemma_rat_abs(delta);
    lemma_rat_compare(rat_abs(delta), dot.radius(arch));
}

/// Supply the per-cell witness required by `fragments::lemma_mma_cells_compose`.
pub proof fn lemma_dot_exists(dot: Bf16Dot, arch: TargetArch) -> (d: u32)
    requires
        dot.has_headroom(arch),
    ensures
        dot.permits(arch, d),
        Storage::F32.finite(d as int),
{
    lemma_dot_prefix(dot, 16);
    enclosure(dot, arch);
    let x = dot.sums(16).0;
    let word = lemma_rn_cell_exists(x, false);
    lemma_layout(word);
    lemma_cell_error(word, x, false);
    cell_comparison(dot, arch, word as u32);
    word as u32
}

/// Every permitted result, not just the existence witness. The old C contributes
/// to both decoded sums; the alignment allowance uses the same signed intervals
/// as `permits`. The headroom guard also excludes a maximal finite C by itself.
pub proof fn lemma_dot_error(dot: Bf16Dot, arch: TargetArch, d: u32)
    requires
        dot.permits(arch, d),
    ensures
        dot.has_headroom(arch),
        Storage::F32.finite(d as int),
        ({
            let p = spec_hw_profile(arch);
            let a = bf16_range(dot.a, 16)->Some_0;
            let b = bf16_range(dot.b, 16)->Some_0;
            let anchor = spec_bf16_subnormal_anchor_bound(p, a, b);
            let r = dot.decoded(16);
            let (x, m) = dot.sums(16);
            let err = rat_real(dot.radius(arch));
            &&& rat_wf(anchor) && rat_real(anchor) >= 0real
            &&& rat_wf(x) && rat_wf(m) && rat_wf(dot.radius(arch))
            &&& r.valid && r.x == rat_real(x) && r.mag == rat_real(m)
            &&& abs(r.x) <= r.mag < real_dy(p.f32_max_finite)
            &&& abs(Storage::F32.decode(dot.c as int)) <= r.mag
            &&& r.mag + err <= real_dy(p.f32_max_finite)
            &&& err == real_dy(p.mma_bf16_step_rel) * r.mag + real_dy(p.mma_bf16_step_abs)
                + rat_real(anchor)
            &&& abs(Storage::F32.decode(d as int) - r.x) <= err
        }),
{
    lemma_dot_prefix(dot, 16);
    enclosure(dot, arch);
    cell_comparison(dot, arch, d);
}

} // verus!
