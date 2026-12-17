//! Causal attention: lane and fragment provenance, online normalization and a coupled error bound.
use super::spec_sem::{find_dim_bound, find_tensor_map};
use super::types::*;
use crate::lifting::*;
use crate::numerics::*;
use vstd::prelude::*;

verus! {

fn failure(site: u32, code: RejectCode) -> (r: CheckRejection)
    ensures
        r.code == code,
        r.site_id == site,
        r.verdict == RejectVerdict::Inconclusive
            <==> matches!(code, RejectCode::WitnessMismatch | RejectCode::UnsupportedInstructionPattern),
{
    let domain = match code {
        RejectCode::DenominatorUnderflowRisk
        | RejectCode::ErrorExceedsTolerance
        | RejectCode::OutputNotProvablyFinite
        | RejectCode::InvalidAxioms => CheckDomain::Numerics,
        _ => CheckDomain::Functional,
    };
    let verdict = match code {
        RejectCode::WitnessMismatch
        | RejectCode::UnsupportedInstructionPattern => RejectVerdict::Inconclusive,
        _ => RejectVerdict::Fail,
    };
    reject(verdict, domain, site, code)
}

pub proof fn lemma_bfly4_covers_all_lanes(tid4: u32)
    requires
        tid4 < 4,
    ensures
        set![tid4, tid4 ^ 1u32, tid4 ^ 2u32, tid4 ^ 3u32] =~= set![0u32, 1u32, 2u32, 3u32],
        (tid4 ^ 1u32) == (if tid4 == 0 {
            1u32
        } else if tid4 == 1 {
            0u32
        } else if tid4 == 2 {
            3u32
        } else {
            2u32
        }),
        (tid4 ^ 2u32) == (if tid4 == 0 {
            2u32
        } else if tid4 == 1 {
            3u32
        } else if tid4 == 2 {
            0u32
        } else {
            1u32
        }),
        (tid4 ^ 3u32) == 3 - tid4,
{
    assert((tid4 ^ 1u32) == (if tid4 == 0 {
        1u32
    } else if tid4 == 1 {
        0u32
    } else if tid4 == 2 {
        3u32
    } else {
        2u32
    })) by (bit_vector)
        requires
            tid4 < 4,
    ;
    assert((tid4 ^ 2u32) == (if tid4 == 0 {
        2u32
    } else if tid4 == 1 {
        3u32
    } else if tid4 == 2 {
        0u32
    } else {
        1u32
    })) by (bit_vector)
        requires
            tid4 < 4,
    ;
    assert((tid4 ^ 3u32) == (3u32 - tid4) as u32) by (bit_vector)
        requires
            tid4 < 4,
    ;
    vstd::assert_sets_equal!(set![tid4, tid4 ^ 1u32, tid4 ^ 2u32, tid4 ^ 3u32] == set![0u32, 1u32, 2u32, 3u32]);
}

pub open spec fn combine(x: int, y: int, sum: bool) -> int {
    if sum {
        x + y
    } else if x >= y {
        x
    } else {
        y
    }
}

/// The sum is over the real operands. FP32 roundoff along the two edges is charged separately.
pub proof fn lemma_bfly4_reduction(x: Seq<int>, t: u32, a: u32, b: u32, sum: bool)
    requires
        x.len() == 4,
        t < 4,
        (a == 1 && b == 2) || (a == 2 && b == 1),
    ensures
        combine(
            combine(x[t as int], x[(t ^ a) as int], sum),
            combine(x[(t ^ b) as int], x[((t ^ b) ^ a) as int], sum),
            sum,
        ) == combine(combine(x[0], x[1], sum), combine(x[2], x[3], sum), sum),
{
    lemma_bfly4_covers_all_lanes(t);
    assert(((t ^ b) ^ a) == (t ^ 3u32)) by (bit_vector)
        requires
            (a == 1 && b == 2) || (a == 2 && b == 1),
    ;
    if t == 0 {
    } else if t == 1 {
    } else if t == 2 {
    } else {
    }
}

#[derive(Copy, Clone)]
struct ShflBfly4 {
    first: u32,
    complete: bool,
}

impl ShflBfly4 {
    fn advance(self, offset: u32, mask: u32, clamp: u32, site: u32) -> (r: Option<Self>)
        ensures
            r is Some ==> mask == 0xffff_ffffu32 && clamp == 31 && !self.complete && (
            r->Some_0.complete ==> (self.first == 1 && offset == 2) || (self.first == 2 && offset
                == 1)),
    {
        if self.complete || clamp != 31 || check_shfl_collective(mask, u32::MAX, 4, site).is_err()
            || (offset != 1 && offset != 2) {
            return None;
        }
        if self.first == 0 {
            return Some(Self { first: offset, complete: false });
        }
        if (self.first == 1 && offset == 2) || (self.first == 2 && offset == 1) {
            Some(Self { first: self.first, complete: true })
        } else {
            None
        }
    }
}

struct CoveredKeys {
    step: u32,
    tile: u32,
    start: u32,
    limit_is_prefix: bool,
}

impl CoveredKeys {
    fn exact(&self) -> (ok: bool)
        ensures
            ok <==> self.step == self.tile && self.tile > 0 && self.start == 0
                && self.limit_is_prefix,
    {
        self.step == self.tile && self.tile > 0 && self.start == 0 && self.limit_is_prefix
    }
}

/// Every active key has one tile and offset; neither loop bound cuts off the diagonal.
pub proof fn lemma_causal_key_coverage(q: int, k: int, base: int, limit: int, tile: int)
    requires
        0 <= k <= q,
        0 <= base <= q < limit,
        tile > 0,
    ensures
        0 <= k / tile * tile <= k < limit,
        k == k / tile * tile + k % tile,
        0 <= k % tile < tile,
        forall|i: int| i >= 0 && #[trigger] (i * tile) <= k < i * tile + tile ==> i == k / tile,
{
    use vstd::arithmetic::div_mod::*;
    lemma_fundamental_div_mod(k, tile);
    lemma_mod_bound(k, tile);
    lemma_div_pos_is_pos(k, tile);
    vstd::arithmetic::mul::lemma_mul_inequality(0, k / tile, tile);
    vstd::arithmetic::mul::lemma_mul_basics(tile);
    vstd::arithmetic::mul::lemma_mul_is_commutative(k / tile, tile);
    assert forall|i: int| i >= 0 && #[trigger] (i * tile) <= k < i * tile + tile implies i == k
        / tile by {
        lemma_fundamental_div_mod_converse(k, tile, i, k - i * tile);
    }
}

/// On aligned tiles the optional guard may bypass only keys strictly below the query CTA.
pub proof fn lemma_causal_mask_exact(i: int, k: int, q: int, cta: int, tile: int, keep: bool)
    requires
        tile > 0,
        i >= 0,
        cta >= 0,
        i * tile <= k < i * tile + tile,
        cta * tile <= q,
    ensures
        (i * tile < cta * tile || (if keep {
            q >= k
        } else {
            !(k > q)
        })) <==> k <= q,
{
    if i * tile < cta * tile {
        vstd::arithmetic::mul::lemma_mul_strict_inequality_converse(i, cta, tile);
        vstd::arithmetic::mul::lemma_mul_inequality(i + 1, cta, tile);
        vstd::arithmetic::mul::lemma_mul_is_distributive_add_other_way(tile, i, 1);
        vstd::arithmetic::mul::lemma_mul_basics(tile);
    }
}

/// A fixed-point representation with a common positive unit avoids a real-valued exponential.
pub open spec fn active_max(scores: Seq<int>, q: nat) -> int
    decreases q,
{
    if q == 0 {
        scores[0]
    } else {
        combine(active_max(scores, (q - 1) as nat), scores[q as int], false)
    }
}

proof fn lemma_attained(scores: Seq<int>, q: nat) -> (j: int)
    requires
        q < scores.len(),
    ensures
        0 <= j <= q,
        scores[j] == active_max(scores, q),
        forall|k: int| 0 <= k <= q ==> #[trigger] scores[k] <= active_max(scores, q),
    decreases q,
{
    if q == 0 {
        0
    } else {
        let i = lemma_attained(scores, (q - 1) as nat);
        if scores[i] >= scores[q as int] {
            i
        } else {
            q as int
        }
    }
}

// Nonnegative machine values are naturals in units of 1/unit. The reduction tree
// preserves the order of FP32 additions, which need not associate.
pub ghost enum MachineSum {
    Term(nat),
    Add(Box<MachineSum>, Box<MachineSum>),
}

pub open spec fn contains_term(tree: MachineSum, x: nat) -> bool
    decreases tree,
{
    match tree {
        MachineSum::Term(v) => v == x,
        MachineSum::Add(a, b) => contains_term(*a, x) || contains_term(*b, x),
    }
}

pub open spec fn machine_sum(tree: MachineSum, add: spec_fn(nat, nat) -> nat) -> nat
    decreases tree,
{
    match tree {
        MachineSum::Term(v) => v,
        MachineSum::Add(a, b) => add(machine_sum(*a, add), machine_sum(*b, add)),
    }
}

proof fn lemma_term_below_sum(tree: MachineSum, x: nat, add: spec_fn(nat, nat) -> nat)
    requires
        contains_term(tree, x),
        forall|a: nat, b: nat| #[trigger] add(a, b) >= a && add(a, b) >= b,
    ensures
        machine_sum(tree, add) >= x,
    decreases tree,
{
    if let MachineSum::Add(a, b) = tree {
        if contains_term(*a, x) {
            lemma_term_below_sum(*a, x, add);
        } else {
            lemma_term_below_sum(*b, x, add);
        }
    }
}

pub ghost struct DenominatorTile {
    // Inclusive last active key. A trailing fully masked tile leaves this unchanged.
    pub last: nat,
    pub weights: MachineSum,
    pub denom: nat,
}

pub ghost struct MachineRow {
    pub scores: Seq<int>,
    pub query: nat,
    pub tiles: Seq<DenominatorTile>,
    pub unit: nat,
    pub exp2: spec_fn(int) -> nat,
    pub add: spec_fn(nat, nat) -> nat,
    pub fma: spec_fn(nat, nat, nat) -> nat,
}

pub open spec fn ex2_loss(a: HwNumericProfile) -> SpecRat {
    rat_add(dy_to_rat(a.ex2_approx_rel), dy_to_rat(a.ex2_approx_abs))
}

pub open spec fn machine_tile(r: MachineRow, i: int) -> bool {
    let t = r.tiles[i];
    let m = active_max(r.scores, t.last);
    let prev = if i == 0 {
        t
    } else {
        r.tiles[i - 1]
    };
    let start = if i == 0 {
        0int
    } else {
        prev.last as int + 1
    };
    let alpha = if i == 0 {
        0nat
    } else {
        let diff = active_max(r.scores, prev.last) - m;
        // PTX ex2.approx.ftz(+/-0) is exactly one. This special case matters
        // for a fully masked suffix: a generic relative error could compound.
        if diff == 0 {
            r.unit
        } else {
            (r.exp2)(diff)
        }
    };
    &&& t.last <= r.query
    &&& start <= t.last + 1
    &&& forall|j: int|
        start <= j <= t.last ==> #[trigger] contains_term(t.weights, (r.exp2)(r.scores[j] - m))
    &&& t.denom == (r.fma)(
        if i == 0 {
            0nat
        } else {
            prev.denom
        },
        alpha,
        machine_sum(t.weights, r.add),
    )
}

/// RN addition of nonnegative machine numbers cannot decrease either operand.
/// Likewise RN FMA preserves its addend, and its multiplicand when the scale is one.
pub open spec fn grounded_machine_row(a: HwNumericProfile, r: MachineRow) -> bool {
    &&& r.unit > 0 && r.query < r.scores.len() && r.tiles.len() > 0
    &&& r.tiles.last().last == r.query
    &&& forall|i: int| 0 <= i < r.tiles.len() ==> #[trigger] machine_tile(r, i)
    &&& forall|x: nat, y: nat| #[trigger] (r.add)(x, y) >= x && (r.add)(x, y) >= y
    &&& forall|x: nat, y: nat, z: nat| #[trigger]
        (r.fma)(x, y, z) >= z && (y == r.unit ==> (r.fma)(x, y, z) >= x)
    &&& rat_le(
        rat_abs(rat_sub(SpecRat { num: (r.exp2)(0) as int, den: r.unit }, rat_one())),
        ex2_loss(a),
    )
}

proof fn lemma_max_weight_survives(a: HwNumericProfile, r: MachineRow, i: int)
    requires
        grounded_machine_row(a, r),
        0 <= i < r.tiles.len(),
    ensures
        r.tiles[i].denom >= (r.exp2)(0),
    decreases i,
{
    assert(machine_tile(r, i));
    let t = r.tiles[i];
    let j = lemma_attained(r.scores, t.last);
    if i == 0 || j > r.tiles[i - 1].last {
        assert(contains_term(t.weights, (r.exp2)(r.scores[j] - active_max(r.scores, t.last))));
        lemma_term_below_sum(t.weights, (r.exp2)(0), r.add);
    } else {
        let prev = r.tiles[i - 1];
        let k = lemma_attained(r.scores, prev.last);
        assert(r.scores[k] <= active_max(r.scores, t.last));
        assert(r.scores[j] <= active_max(r.scores, prev.last));
        lemma_max_weight_survives(a, r, i - 1);
    }
}

pub open spec fn final_denom(r: MachineRow) -> SpecRat {
    SpecRat { num: r.tiles.last().denom as int, den: r.unit }
}

/// The causal prefix includes its diagonal. An attained machine maximum contributes
/// ex2(0) and survives every subsequent unchanged-origin update, including masked tiles.
pub proof fn lemma_causal_nonempty_denom_positive(a: HwNumericProfile, r: MachineRow, l_min: CoreDy)
    requires
        grounded_machine_row(a, r),
        rat_lt(rat_zero(), dy_to_rat(l_min)),
        rat_le(dy_to_rat(l_min), rat_sub(rat_one(), ex2_loss(a))),
    ensures
        exists|j: int|
            0 <= j <= r.query && #[trigger] r.scores[j] - active_max(r.scores, r.query) == 0,
        rat_le(dy_to_rat(l_min), final_denom(r)),
        rat_lt(rat_zero(), final_denom(r)),
{
    broadcast use {group_rat_wf, group_dy_wf};

    let j = lemma_attained(r.scores, r.query);
    assert(r.scores[j] - active_max(r.scores, r.query) == 0);
    lemma_max_weight_survives(a, r, r.tiles.len() - 1);
    let x = SpecRat { num: (r.exp2)(0) as int, den: r.unit };
    let y = final_denom(r);
    lemma_rat_abs_le_band_iff(x, rat_one(), ex2_loss(a));
    assert(rat_le(x, y)) by {
        reveal(rat_le);
        vstd::arithmetic::mul::lemma_mul_inequality(x.num, y.num, r.unit as int);
    }
    lemma_rat_le_trans(dy_to_rat(l_min), rat_sub(rat_one(), ex2_loss(a)), x);
    lemma_rat_le_trans(dy_to_rat(l_min), x, y);
    lemma_rat_order_props(rat_zero(), y);
    lemma_rat_order_props(rat_zero(), dy_to_rat(l_min));
    if rat_le(y, rat_zero()) {
        lemma_rat_le_trans(dy_to_rat(l_min), y, rat_zero());
    }
}

pub open spec fn spec_denom_lower_bound_valid(a: HwNumericProfile, d: CoreDy) -> bool {
    &&& d.m > 0 && rat_lt(rat_zero(), dy_to_rat(d))
    &&& rat_le(dy_to_rat(d), rat_sub(rat_one(), ex2_loss(a)))
    &&& forall|r: MachineRow| #[trigger]
        grounded_machine_row(a, r) ==> rat_le(dy_to_rat(d), final_denom(r)) && rat_lt(
            rat_zero(),
            final_denom(r),
        )
}

fn denominator_lower_bound(a: &HwNumericProfile) -> (res: Option<CoreDy>)
    ensures
        res is Some ==> spec_denom_lower_bound_valid(*a, res->Some_0),
{
    let loss = dy_add_up(a.ex2_approx_rel, a.ex2_approx_abs)?;
    let d = dy_sub_down(core_dy_one(), loss)?;
    if d.m <= 0 {
        return None;
    }
    proof {
        broadcast use {group_rat_wf, group_dy_wf};

        lemma_dy_nonneg_iff(d);
        lemma_rat_le_refl(rat_one());
        lemma_rat_sub_le_compat(rat_one(), rat_one(), dy_to_rat(loss), ex2_loss(*a));
        lemma_rat_le_trans(
            dy_to_rat(d),
            rat_sub(rat_one(), dy_to_rat(loss)),
            rat_sub(rat_one(), ex2_loss(*a)),
        );
        assert forall|r: MachineRow| #[trigger] grounded_machine_row(*a, r) implies rat_le(
            dy_to_rat(d),
            final_denom(r),
        ) && rat_lt(rat_zero(), final_denom(r)) by {
            lemma_causal_nonempty_denom_positive(*a, r, d);
        }
    }
    Some(d)
}

/// Applying the online identity at the grounded running maximum preserves both sums.
pub proof fn lemma_grounded_update(
    exp: spec_fn(int) -> int,
    scores: Seq<int>,
    q: nat,
    l: int,
    o: int,
    v: int,
    den: int,
    num: int,
)
    requires
        q + 1 < scores.len(),
        forall|x: int, y: int| #[trigger] exp(x - y) * exp(y) == exp(x),
        l * exp(active_max(scores, q)) == den,
        o * exp(active_max(scores, q)) == num,
    ensures
        ({
            let m = active_max(scores, q + 1);
            let a = exp(active_max(scores, q) - m);
            let s = scores[q as int + 1];
            (l * a + exp(s - m)) * exp(m) == den + exp(s) && (o * a + exp(s - m) * v) * exp(m)
                == num + exp(s) * v
        }),
{
    lemma_online_softmax_step_sound(
        exp,
        active_max(scores, q),
        scores[q as int + 1],
        l,
        o,
        v,
        den,
        num,
    );
}

fn half() -> (d: CoreDy)
    ensures
        d.m == 1,
        d.e == -1,
{
    CoreDy { m: 1, e: -1 }
}

fn input(r: CoreValueRange) -> (res: Option<CoreErrorEnvelope>)
    ensures
        res is Some ==> env_wf(res->Some_0),
{
    let z = core_dy_zero();
    let mag = dy_range_abs_max(r.lo, r.hi)?;
    if !dy_le(r.lo, r.hi) || !dy_le(z, mag) || !dy_le(mag, core_dy_one()) {
        return None;
    }
    Some(
        CoreErrorEnvelope {
            ideal_lo: r.lo,
            ideal_hi: r.hi,
            mag_lo: z,
            mag_hi: mag,
            exact_rel: z,
            exact_abs: z,
            mag_rel: z,
            mag_abs: z,
            max_abs_err: z,
        },
    )
}

fn small(d: CoreDy) -> bool {
    d.m >= 0 && dy_le(d, CoreDy { m: 1, e: -80 })
}

fn valid_profile(a: &HwNumericProfile) -> bool {
    a.f32_add_rel.m >= 0 && a.f32_mul_rel.m >= 0 && a.f32_fma_rel.m >= 0 && a.mma_bf16_step_rel.m
        >= 0 && a.ex2_approx_rel.m >= 0 && a.rcp_approx_rel.m >= 0 && a.bf16_cast_rel.m >= 0
        && small(a.mma_bf16_step_abs) && small(a.ex2_approx_abs) && small(a.rcp_approx_abs)
        && small(a.f32_subnormal_abs) && small(a.bf16_cast_abs) && dy_le(
        CoreDy { m: 1, e: 105 },
        a.f32_max_finite,
    ) && a.log2_e_f32_bits == 0x3fb8aa3b && dy_le(a.log2_e_lo, a.log2_e_hi) && dy_le(
        CoreDy { m: 12102202, e: -23 },
        a.log2_e_lo,
    ) && dy_le(a.log2_e_hi, CoreDy { m: 12102205, e: -23 })
}

/// BF16 subnormals anchor alignment at emin rather than at their true exponent.
/// The calibrated step relative bound includes (and dominates) the truncation factor.
fn bf16_step_abs(lhs: CoreValueRange, rhs: CoreValueRange, a: &HwNumericProfile) -> Option<CoreDy> {
    let normal = CoreDy { m: 1, e: -126 };
    let x = dy_range_abs_max(lhs.lo, lhs.hi)?;
    let y = dy_range_abs_max(rhs.lo, rhs.hi)?;
    if x.m == 0 || y.m == 0 || (dy_le(normal, dy_range_abs_min(lhs.lo, lhs.hi)?) && dy_le(
        normal,
        dy_range_abs_min(rhs.lo, rhs.hi)?,
    )) {
        return Some(a.mma_bf16_step_abs);
    }
    let anchor = dy_mul_up(normal, dy_max(normal, dy_max(x, y)))?;
    dy_add_up(a.mma_bf16_step_abs, dy_mul_up(a.mma_bf16_step_rel, anchor)?)
}

fn score_error(
    q: CoreValueRange,
    k: CoreValueRange,
    dim: u32,
    scale: CoreDy,
    a: &HwNumericProfile,
) -> Option<CoreDy> {
    if scale.m <= 0 || !dy_le(scale, core_dy_one()) || dim == 0 || dim % 16 != 0 || dim > 4096 {
        return None;
    }
    let step_abs = bf16_step_abs(q, k, a)?;
    let prod = err_mul_unrounded(input(q)?, input(k)?, false)?;
    let chunk = err_mma_dot_scale(prod, 16)?;
    let z = core_dy_zero();
    let mut acc = input(CoreValueRange { lo: z, hi: z })?;
    let mut i = 0u32;
    while i < dim / 16
        invariant
            env_wf(acc),
        decreases dim / 16 - i,
    {
        let sum = err_add_unrounded(acc, chunk)?;
        acc = err_mma_step(sum, a.mma_bf16_step_rel, step_abs, false)?;
        i += 1;
    }
    // The instruction constant is compared to the spec scale (optionally times log2(e)).
    let exact = scale_const_nonneg(acc, scale)?;
    let rounded = compose_local_error(exact, CoreDy { m: 1, e: -20 }, z)?;
    let score = compose_local_error(rounded, a.f32_mul_rel, a.f32_subnormal_abs)?;
    let origin = err_minmax(score, score, true)?;
    let radius = dy_add_up(origin.mag_hi, origin.max_abs_err)?;
    // Active differences in base two have magnitude at most 16. Mask sentinels are
    // below the FTZ cutoff; the initial alpha multiplies exact zero.
    if !dy_le(dy_mul_up(radius, core_dy_from_int(3))?, core_dy_from_int(16)) {
        return None;
    }
    dy_add_up(score.max_abs_err, origin.max_abs_err)
}

fn growth(rel: CoreDy, n: u64) -> Option<CoreDy> {
    let mut x = dy_add_up(core_dy_one(), rel)?;
    let mut y = core_dy_one();
    let mut i = n;
    while i > 0
        decreases i,
    {
        if i % 2 != 0 {
            y = dy_mul_up(y, x)?;
        }
        x = dy_mul_up(x, x)?;
        i = i / 2;
    }
    Some(y)
}

/// Given ideal mass L and machine denominator l, (1 - dl)L <= l + al.
/// The outward-rounded ratio bounds L/l uniformly, even when the row has one key.
fn mass_ratio(l_min: CoreDy, dl: CoreDy, al: CoreDy) -> (out: Option<CoreDy>)
    ensures
        out is Some ==> forall|mass: SpecRat, l: SpecRat|
            rat_wf(mass) && rat_wf(l) && rat_le(rat_zero(), mass) && rat_le(dy_to_rat(l_min), l)
                && rat_le(
                #[trigger] rat_mul(rat_sub(rat_one(), dy_to_rat(dl)), mass),
                #[trigger] rat_add(l, dy_to_rat(al)),
            ) ==> rat_le(mass, rat_mul(dy_to_rat(out->Some_0), l)),
{
    let one = core_dy_one();
    let extra = dy_div_up(al, l_min)?;
    let factor = dy_sub_down(one, dl)?;
    let upper = dy_add_up(one, extra)?;
    let ratio = dy_div_up(upper, factor)?;
    proof {
        broadcast use {group_rat_wf, group_dy_wf};

        let x = dy_to_rat(extra);
        let f = dy_to_rat(factor);
        let r = dy_to_rat(ratio);
        let a = dy_to_rat(al);
        let ideal = rat_sub(rat_one(), dy_to_rat(dl));
        lemma_dy_nonneg_iff(l_min);
        lemma_dy_nonneg_iff(extra);
        lemma_dy_nonneg_iff(factor);
        lemma_rat_le_trans(rat_add(rat_one(), x), dy_to_rat(upper), rat_mul(r, f));
        lemma_rat_mul_comm(r, f);
        lemma_rat_le_trans(rat_add(rat_one(), x), rat_mul(r, f), rat_mul(f, r));
        assert forall|mass: SpecRat, l: SpecRat|
            rat_wf(mass) && rat_wf(l) && rat_le(rat_zero(), mass) && rat_le(dy_to_rat(l_min), l)
                && rat_le(#[trigger] rat_mul(ideal, mass), #[trigger] rat_add(l, a)) implies rat_le(
            mass,
            rat_mul(r, l),
        ) by {
            lemma_rat_le_trans(rat_zero(), dy_to_rat(l_min), l);
            lemma_rat_mul_le_nonneg(mass, f, ideal);
            lemma_rat_le_trans(rat_mul(f, mass), rat_mul(ideal, mass), rat_add(l, a));
            lemma_rat_mul_le_nonneg(x, dy_to_rat(l_min), l);
            lemma_rat_le_trans(a, rat_mul(x, dy_to_rat(l_min)), rat_mul(x, l));
            lemma_rat_mul_one_zero(l);
            lemma_rat_add_le_compat(l, rat_mul(rat_one(), l), a, rat_mul(x, l));
            lemma_rat_mul_distrib_add_right(rat_one(), x, l);
            let left = rat_mul(rat_add(rat_one(), x), l);
            let right = rat_mul(rat_mul(f, r), l);
            lemma_rat_le_trans(rat_add(l, a), rat_add(rat_mul(rat_one(), l), rat_mul(x, l)), left);
            lemma_rat_mul_le_nonneg(l, rat_add(rat_one(), x), rat_mul(f, r));
            lemma_rat_le_trans(rat_add(l, a), left, right);
            lemma_rat_mul_assoc(f, r, l);
            lemma_rat_le_trans(rat_mul(f, mass), rat_add(l, a), right);
            lemma_rat_le_trans(rat_mul(f, mass), right, rat_mul(f, rat_mul(r, l)));
            lemma_rat_mul_cancel_pos(f, mass, rat_mul(r, l));
        }
    }
    Some(ratio)
}

/// A coupled residual A*L + B divided by the actual l, not by a guessed constant.
fn normalized_residual(l_min: CoreDy, dl: CoreDy, al: CoreDy, rel: CoreDy, abs: CoreDy) -> (out:
    Option<CoreDy>)
    ensures
        out is Some ==> forall|mass: SpecRat, l: SpecRat|
            rat_wf(mass) && rat_wf(l) && rat_le(rat_zero(), mass) && rat_le(dy_to_rat(l_min), l)
                && rat_le(
                #[trigger] rat_mul(rat_sub(rat_one(), dy_to_rat(dl)), mass),
                #[trigger] rat_add(l, dy_to_rat(al)),
            ) ==> rat_le(
                rat_add(rat_mul(dy_to_rat(rel), mass), dy_to_rat(abs)),
                rat_mul(dy_to_rat(out->Some_0), l),
            ),
{
    if rel.m < 0 {
        return None;
    }
    let ratio = mass_ratio(l_min, dl, al)?;
    let x = dy_mul_up(rel, ratio)?;
    let y = dy_div_up(abs, l_min)?;
    let total = dy_add_up(x, y)?;
    proof {
        broadcast use {group_rat_wf, group_dy_wf};

        let r = dy_to_rat(ratio);
        let a = dy_to_rat(rel);
        let b = dy_to_rat(abs);
        let u = dy_to_rat(x);
        let v = dy_to_rat(y);
        lemma_dy_nonneg_iff(l_min);
        lemma_dy_nonneg_iff(rel);
        lemma_dy_nonneg_iff(y);
        assert forall|mass: SpecRat, l: SpecRat|
            rat_wf(mass) && rat_wf(l) && rat_le(rat_zero(), mass) && rat_le(dy_to_rat(l_min), l)
                && rat_le(
                #[trigger] rat_mul(rat_sub(rat_one(), dy_to_rat(dl)), mass),
                #[trigger] rat_add(l, dy_to_rat(al)),
            ) implies rat_le(rat_add(rat_mul(a, mass), b), rat_mul(dy_to_rat(total), l)) by {
            lemma_rat_le_trans(rat_zero(), dy_to_rat(l_min), l);
            lemma_rat_mul_le_nonneg(a, mass, rat_mul(r, l));
            lemma_rat_mul_assoc(a, r, l);
            lemma_rat_le_trans(
                rat_mul(a, mass),
                rat_mul(a, rat_mul(r, l)),
                rat_mul(rat_mul(a, r), l),
            );
            lemma_rat_mul_le_nonneg(l, rat_mul(a, r), u);
            lemma_rat_le_trans(rat_mul(a, mass), rat_mul(rat_mul(a, r), l), rat_mul(u, l));
            lemma_rat_mul_le_nonneg(v, dy_to_rat(l_min), l);
            lemma_rat_le_trans(b, rat_mul(v, dy_to_rat(l_min)), rat_mul(v, l));
            lemma_rat_add_le_compat(rat_mul(a, mass), rat_mul(u, l), b, rat_mul(v, l));
            lemma_rat_mul_distrib_add_right(u, v, l);
            let residual = rat_add(rat_mul(a, mass), b);
            lemma_rat_le_trans(
                residual,
                rat_add(rat_mul(u, l), rat_mul(v, l)),
                rat_mul(rat_add(u, v), l),
            );
            lemma_rat_mul_le_nonneg(l, rat_add(u, v), dy_to_rat(total));
            lemma_rat_le_trans(residual, rat_mul(rat_add(u, v), l), rat_mul(dy_to_rat(total), l));
        }
    }
    Some(total)
}

/// Relative perturbations with rounded machine scores held fixed. A path sees
/// one local weight, at most T-1 changes of origin and at most T tensor steps.
fn coupled_error(
    n: u64,
    score_delta: CoreDy,
    v: CoreValueRange,
    l_min: CoreDy,
    a: &HwNumericProfile,
) -> (res: Option<CoreErrorEnvelope>)
    ensures
        res is Some ==> env_wf(res->Some_0),
{
    if n == 0 || n > 65536 || l_min.m <= 0 {
        return None;
    }
    let base = input(v)?;
    let vmax = base.mag_hi;
    let one = core_dy_one();
    let z = core_dy_zero();
    let trips = (n + 15) / 16;
    let sub = dy_max(a.f32_add_rel, a.f32_fma_rel);
    let log = CoreDy { m: 1, e: -22 };
    let beta = dy_mul_up(growth(sub, 1)?, dy_mul_up(growth(log, 1)?, growth(a.f32_mul_rel, 1)?)?)?;
    // Include subtraction, log2(e) conversion and input FTZ at the SFU boundary.
    let dz = dy_add_up(
        dy_mul_up(core_dy_from_int(16), dy_sub_up(beta, one)?)?,
        dy_add_up(dy_mul_up(core_dy_from_int(4), a.f32_subnormal_abs)?, CoreDy { m: 1, e: -126 })?,
    )?;
    // Convex chord: 2^x <= 1 + x for x in [0,1]. Also covers negative errors.
    if !dy_le(dz, one) || !dy_le(score_delta, one) {
        return None;
    }
    let exact = input(CoreValueRange { lo: z, hi: one })?;
    let exponent = compose_local_error(exact, dz, z)?;
    let weight = compose_local_error(exponent, a.ex2_approx_rel, a.ex2_approx_abs)?;
    let packed = compose_local_error(weight, a.bf16_cast_rel, a.bf16_cast_abs)?;
    let p_range = CoreValueRange { lo: z, hi: dy_add_up(one, packed.max_abs_err)? };
    let step_abs = bf16_step_abs(p_range, v, a)?;
    let pv = err_mma_dot_scale(err_mul_unrounded(packed, base, false)?, 16)?;
    let step = err_mma_step(pv, a.mma_bf16_step_rel, step_abs, false)?;
    // Each path includes its local reduction and two butterfly additions.
    let rescale = growth(weight.mag_rel, trips - 1)?;
    let l_path = dy_mul_up(growth(a.f32_add_rel, n / 4 + 2)?, growth(a.f32_fma_rel, trips)?)?;
    let o_path = dy_mul_up(growth(a.mma_bf16_step_rel, trips - 1)?, growth(a.f32_mul_rel, trips)?)?;
    let dl = dy_sub_up(dy_mul_up(growth(weight.mag_rel, 1)?, dy_mul_up(rescale, l_path)?)?, one)?;
    let du = dy_sub_up(dy_mul_up(growth(step.mag_rel, 1)?, dy_mul_up(rescale, o_path)?)?, one)?;
    if !dy_lt(dl, half()) || !dy_le(du, one) {
        return None;
    }
    // Charge absolute errors separately: each key can see T SFUs, T rescalings,
    // one cast and the MMA truncations. Both paths amplify by at most two.

    let terms = core_dy_from_int(n as i64);
    let count = core_dy_from_int(trips as i64);
    let scalar_abs = dy_add_up(
        weight.mag_abs,
        dy_mul_up(core_dy_from_int(4), a.f32_subnormal_abs)?,
    )?;
    let path_abs = dy_mul_up(count, scalar_abs)?;
    let twice_n = dy_mul_up(core_dy_from_int(2), terms)?;
    let al = dy_mul_up(twice_n, path_abs)?;
    let au = dy_mul_up(twice_n, dy_add_up(path_abs, dy_add_up(step.mag_abs, step_abs)?)?)?;
    // With ideal sum L and machine sum l, L/l <= (1 + al/l_min)/(1 - dl).
    // |U| <= Vmax L couples both error channels without multiplying by sequence length.
    let rel = dy_mul_up(vmax, dy_add_up(dl, du)?)?;
    let abs = dy_add_up(au, dy_mul_up(vmax, al)?)?;
    let residual = normalized_residual(l_min, dl, al, rel, abs)?;
    let score = dy_mul_up(score_delta, dy_mul_up(core_dy_from_int(2), vmax)?)?;
    let mean = shift_abs_nonneg(base, dy_add_up(score, residual)?)?;
    // Absolute reciprocal error multiplies the unnormalized numerator, not the mean.
    let l_max = dy_add_up(dy_mul_up(terms, dy_add_up(one, dl)?)?, al)?;
    let o_max = dy_mul_up(l_max, dy_add_up(vmax, mean.max_abs_err)?)?;
    let rcp = compose_local_error(mean, a.rcp_approx_rel, dy_mul_up(a.rcp_approx_abs, o_max)?)?;
    compose_local_error(rcp, a.f32_mul_rel, a.f32_subnormal_abs)
}

fn output_error(
    v: CoreValueRange,
    n: u64,
    delta: CoreDy,
    l_min: CoreDy,
    cast: Option<DType>,
    a: &HwNumericProfile,
) -> (out: Option<CoreErrorEnvelope>)
    ensures
        out is Some ==> env_wf(out->Some_0),
{
    let y = coupled_error(n, delta, v, l_min, a)?;
    if !dy_le(y.max_abs_err, core_dy_one()) || !dy_lt(a.bf16_cast_rel, core_dy_one()) {
        return None;
    }
    // The physical store always narrows. Only an explicit reference cast adds a second rounding.

    let hw = compose_local_error(y, a.bf16_cast_rel, a.bf16_cast_abs)?;
    match cast {
        Some(DType::BF16) => against_rounded_spec(hw, a.bf16_cast_rel, a.bf16_cast_abs),
        None => Some(hw),
        _ => None,
    }
}

pub open spec fn within_tolerance(e: CoreErrorEnvelope, tol: CoreTolerance) -> bool {
    let rel = if tol.scale_by_magnitude {
        e.mag_rel
    } else {
        e.exact_rel
    };
    let abs = if tol.scale_by_magnitude {
        e.mag_abs
    } else {
        e.exact_abs
    };
    env_wf(e) && forall|s: SpecRat| #[trigger]
        rat_wf(s) && rat_le(rat_zero(), s) && rat_le(s, dy_to_rat(e.mag_hi)) ==> rat_le(
            rat_min(dy_to_rat(e.max_abs_err), rat_add(rat_mul(dy_to_rat(rel), s), dy_to_rat(abs))),
            rat_add(dy_to_rat(tol.abs_tol), rat_mul(dy_to_rat(tol.rel_tol), s)),
        )
}

pub open spec fn pointwise_tolerance(e: CoreErrorEnvelope, tol: CoreTolerance) -> bool {
    forall|h: SpecRat, x: SpecRat, m: SpecRat| #[trigger]
        env_sound(e, h, x, m) ==> super::spec_sem::spec_tolerance_satisfied(tol, h, x, m)
}

proof fn lemma_attention_tolerance(e: CoreErrorEnvelope, tol: CoreTolerance)
    requires
        within_tolerance(e, tol),
    ensures
        pointwise_tolerance(e, tol),
{
    broadcast use {group_rat_wf, group_dy_wf};

    let rel = dy_to_rat(
        if tol.scale_by_magnitude {
            e.mag_rel
        } else {
            e.exact_rel
        },
    );
    let abs = dy_to_rat(
        if tol.scale_by_magnitude {
            e.mag_abs
        } else {
            e.exact_abs
        },
    );
    assert forall|h: SpecRat, x: SpecRat, m: SpecRat| #[trigger]
        env_sound(e, h, x, m) implies super::spec_sem::spec_tolerance_satisfied(tol, h, x, m) by {
        let s = if tol.scale_by_magnitude {
            m
        } else {
            rat_abs(x)
        };
        lemma_rat_abs_props(x, m);
        lemma_rat_le_trans(rat_zero(), rat_abs(x), m);
        lemma_rat_le_trans(rat_abs(x), m, dy_to_rat(e.mag_hi));
        let bound = rat_min(dy_to_rat(e.max_abs_err), rat_add(rat_mul(rel, s), abs));
        let limit = rat_add(dy_to_rat(tol.abs_tol), rat_mul(dy_to_rat(tol.rel_tol), s));
        assert(rat_le(bound, limit));
        lemma_rat_le_trans(rat_abs(rat_sub(h, x)), bound, limit);
    }
}

pub fn certify_attention_error_envelope(
    q_range: CoreValueRange,
    k_range: CoreValueRange,
    v_range: CoreValueRange,
    head_dim: u32,
    seq_max: u64,
    scale: CoreDy,
    tol: CoreTolerance,
    out_cast: Option<DType>,
    profile: &HwNumericProfile,
) -> (res: Result<CoreErrorEnvelope, CheckRejection>)
    ensures
        res is Ok ==> within_tolerance(res->Ok_0, tol) && pointwise_tolerance(res->Ok_0, tol),
{
    let (e, _) = attention_bound(
        q_range,
        k_range,
        v_range,
        head_dim,
        seq_max,
        scale,
        tol,
        out_cast,
        profile,
    )?;
    Ok(e)
}

fn attention_bound(
    q_range: CoreValueRange,
    k_range: CoreValueRange,
    v_range: CoreValueRange,
    head_dim: u32,
    seq_max: u64,
    scale: CoreDy,
    tol: CoreTolerance,
    out_cast: Option<DType>,
    profile: &HwNumericProfile,
) -> (res: Result<(CoreErrorEnvelope, CoreDy), CheckRejection>)
    ensures
        res is Ok ==> within_tolerance(res->Ok_0.0, tol) && pointwise_tolerance(res->Ok_0.0, tol)
            && spec_denom_lower_bound_valid(*profile, res->Ok_0.1),
{
    if !valid_profile(profile) {
        return Err(failure(0, RejectCode::InvalidAxioms));
    }
    let delta = match score_error(q_range, k_range, head_dim, scale, profile) {
        Some(d) => d,
        None => return Err(failure(0, RejectCode::OutputNotProvablyFinite)),
    };
    let l_min = match denominator_lower_bound(profile) {
        Some(d) => d,
        None => return Err(failure(0, RejectCode::DenominatorUnderflowRisk)),
    };
    let e = match output_error(v_range, seq_max, delta, l_min, out_cast, profile) {
        Some(e) => e,
        None => return Err(failure(0, RejectCode::DenominatorUnderflowRisk)),
    };
    let (rel, abs) = if tol.scale_by_magnitude {
        (e.mag_rel, e.mag_abs)
    } else {
        (e.exact_rel, e.exact_abs)
    };
    if !certify_affine_bound(
        core_dy_zero(),
        e.mag_hi,
        rel,
        abs,
        e.max_abs_err,
        tol.abs_tol,
        tol.rel_tol,
    ) {
        return Err(failure(0, RejectCode::ErrorExceedsTolerance));
    }
    proof {
        lemma_attention_tolerance(e, tol);
    }
    Ok((e, l_min))
}

type Check<T> = Result<T, CheckRejection>;

fn read<T: Copy>(regs: &Vec<T>, id: u32, site: u32) -> Check<T> {
    if (id as usize) < regs.len() {
        Ok(regs[id as usize])
    } else {
        Err(failure(site, RejectCode::InvalidRegisterIndex))
    }
}

fn write<T>(regs: &mut Vec<T>, id: u32, x: T, site: u32) -> Check<()> {
    if (id as usize) >= regs.len() {
        return Err(failure(site, RejectCode::InvalidRegisterIndex));
    }
    regs.set(id as usize, x);
    Ok(())
}

fn filled<T: Copy>(count: u32, init: T) -> Vec<T> {
    let mut v = Vec::new();
    while v.len() < count as usize
        decreases count - v.len(),
    {
        v.push(init);
    }
    v
}

#[derive(Copy, Clone)]
struct Address {
    region: u32,
    offset: u32,
    stride: u32,
}

#[derive(Copy, Clone)]
enum Int {
    Unknown,
    Const(u32),
    Tid,
    Group,
    Head,
    KvHead,
    Batch,
    Grid,
    Last,
    Index,
    Tile,
    Seq,
    Query(u32),
    Key(u32),
    Limit,
    Slot,
    Next,
    Stride(u32),
    Parity,
    Flipped,
    Shared(Address),
    Swizzled(Address, u32),
    Units(Address),
    Low(Address),
    Descriptor(Address, u32),
    Map(u32),
    Frag(Fragment, u32),
    Pack(u32, u32),
    OutputPair(u32, u32),
}

#[derive(Copy, Clone)]
enum Guard {
    Unknown,
    ThreadZero,
    Group(bool),
    Boundary,
    Wrap,
    Causal(u32, u32, bool),
}

#[derive(Copy, Clone)]
struct Fragment {
    role: TileRole,
    row: u32,
    col: u32,
}

#[derive(Copy, Clone)]
struct Slice {
    base: Address,
    physical_base: u32,
    mask: u32,
    bytes: u32,
    coord: Fragment,
    rows: u32,
    cols: u32,
}

#[derive(Copy, Clone)]
struct Reduction {
    row: u32,
    lo: u32,
    hi: u32,
    sum: bool,
    shuffle: ShflBfly4,
}

/// Per-column state: the two rows can advance independently and columns can be
/// rescaled lazily. The origin version is the producing maximum register.
#[derive(Copy, Clone)]
struct OnlineSoftmaxState {
    row_in_warp: u32,
    column: u32,
    covered_kv_subtiles: u32,
    origin_version: u32,
    rescaled_for_current_origin: bool,
    l_updated_for_current_origin: bool,
}

#[derive(Copy, Clone)]
enum Float {
    Unknown,
    Used,
    Bits(u32),
    FreshZero,
    Dot(u32, u32, u32),
    Score(u32, u32),
    Selected(u32, u32),
    Reduce(Reduction),
    Peer(u32, ShflBfly4),
    Previous(u32),
    Origin(u32),
    Committed(u32),
    Negative(u32),
    Difference(u32, u32, bool),
    Alpha(u32),
    Denom(u32, bool),
    Output(OnlineSoftmaxState),
    Inverse(u32),
    Normal(u32, u32),
}

#[derive(Copy, Clone)]
struct Layout {
    q: u32,
    k: u32,
    v: u32,
    out: u32,
    seq: u32,
    tile_q: u32,
    tile_kv: u32,
    dim: u32,
    group: u32,
    stages: u32,
    reversed: bool,
    wg: bool,
    log: bool,
    scale: CoreDy,
    neg: u32,
    mask: u32,
}

struct Trace {
    layout: Layout,
    tid: u32,
    ints: Vec<Int>,
    wide: Vec<Int>,
    guards: Vec<Guard>,
    floats: Vec<Float>,
    running: bool,
    finished: bool,
    conditional_mask: bool,
    bounded: bool,
    advanced: bool,
    scale_bits: u32,
    origins: Vec<u32>,
    updated: Vec<bool>,
    normalized: u32,
    packed: u32,
    stored: Vec<bool>,
    thread_zero: bool,
}

fn plus(x: Int, y: Int, site: u32) -> Check<Int> {
    let err = failure(site, RejectCode::FragmentCoordMismatch);
    match (x, y) {
        (Int::Const(a), Int::Const(b)) if a <= u32::MAX - b => Ok(Int::Const(a + b)),
        (Int::Query(a), Int::Const(b)) if a <= u32::MAX - b => Ok(Int::Query(a + b)),
        (Int::Key(a), Int::Const(b)) if a <= u32::MAX - b => Ok(Int::Key(a + b)),
        (Int::Slot, Int::Const(1)) => Ok(Int::Next),
        (Int::Shared(a), Int::Stride(s)) if a.stride == 0 => Ok(
            Int::Shared(Address { stride: s, ..a }),
        ),
        (Int::Shared(a), Int::Const(b)) if a.offset <= u32::MAX - b => Ok(
            Int::Shared(Address { offset: a.offset + b, ..a }),
        ),
        _ => Err(err),
    }
}

fn times(x: Int, b: u32, l: Layout, site: u32) -> Check<Int> {
    match x {
        Int::Tile if b == l.tile_q => Ok(Int::Query(0)),
        Int::Slot => Ok(Int::Stride(b)),
        Int::Const(a) => match a.checked_mul(b) {
            Some(n) => Ok(Int::Const(n)),
            None => Err(failure(site, RejectCode::FragmentCoordMismatch)),
        },
        _ => Err(failure(site, RejectCode::FragmentCoordMismatch)),
    }
}

fn special(reg: SpecialReg, l: Layout, tid: u32) -> Int {
    match reg {
        SpecialReg::TidX => Int::Tid,
        SpecialReg::LaneId => Int::Const(tid % 32),
        SpecialReg::CtaIdX => if l.reversed {
            Int::Head
        } else {
            Int::Tile
        },
        SpecialReg::CtaIdY => if l.reversed {
            Int::Batch
        } else {
            Int::Head
        },
        SpecialReg::CtaIdZ => if l.reversed {
            Int::Index
        } else {
            Int::Batch
        },
        SpecialReg::NCtaIdZ if l.reversed => Int::Grid,
        _ => Int::Unknown,
    }
}

fn compare(x: Int, y: Int, op: CmpOp, l: Layout, tid: u32) -> Guard {
    match (x, y, op) {
        (Int::Tid, Int::Const(0), CmpOp::Eq) => Guard::ThreadZero,
        (Int::Group, Int::Const(g), CmpOp::Eq) => Guard::Group(tid / 128 == g),
        (Int::Group, Int::Const(g), CmpOp::Ne) => Guard::Group(tid / 128 != g),
        (Int::Next, Int::Const(n), CmpOp::Eq) if n == l.stages => Guard::Wrap,
        (Int::Key(0), Int::Query(0), CmpOp::Ge) => Guard::Boundary,
        (Int::Key(k), Int::Query(q), CmpOp::Gt) => Guard::Causal(q, k, false),
        (Int::Query(q), Int::Key(k), CmpOp::Ge) => Guard::Causal(q, k, true),
        _ => Guard::Unknown,
    }
}

impl Trace {
    fn integer(&self, r: Reg32, site: u32) -> Check<Int> {
        read(&self.ints, r.id, site)
    }

    fn operand(&self, r: U32Operand, site: u32) -> Check<Int> {
        match r {
            U32Operand::Imm { val } => Ok(Int::Const(val)),
            U32Operand::Reg { reg } => self.integer(reg, site),
        }
    }

    fn float(&self, r: RegF32, site: u32) -> Check<Float> {
        read(&self.floats, r.id, site)
    }

    fn value(&self, r: F32Operand, site: u32) -> Check<Float> {
        match r {
            F32Operand::Bits { bits } => Ok(Float::Bits(bits)),
            F32Operand::Reg { reg } => self.float(reg, site),
        }
    }

    fn set_integer(&mut self, r: Reg32, v: Int, site: u32) -> Check<()> {
        let old = self.integer(r, site)?;
        if !matches!(old, Int::Unknown) && !(matches!(old, Int::Const(0))
            && matches!(v, Int::Flipped)) && !(matches!(old, Int::Slot) && self.advanced
            && matches!(v, Int::Next)) && !(matches!(old, Int::Parity) && matches!(v, Int::Flipped))
            && !(self.finished && matches!(old, Int::Const(0))
            && matches!(v, Int::OutputPair(_, _))) {
            return Err(failure(site, RejectCode::FragmentCoordMismatch));
        }
        write(&mut self.ints, r.id, v, site)
    }

    fn scalar(&mut self, inst: &KernelInst, launch: &CoreLaunch, site: u32) -> Check<()> {
        let l = self.layout;
        let err = failure(site, RejectCode::FragmentCoordMismatch);
        let (dst, val) = match inst {
            KernelInst::ReadSpecial { dst_r, reg } => (*dst_r, special(*reg, l, self.tid)),
            KernelInst::SmemBase { dst_r, region_id } => (
                *dst_r,
                Int::Shared(Address { region: *region_id, offset: 0, stride: 0 }),
            ),
            KernelInst::LoadParamU32 { dst_r, param_id } => {
                if !param(launch, *param_id, l.seq, false) {
                    return Err(err);
                }
                (*dst_r, Int::Seq)
            },
            KernelInst::MovU32 { dst_r, src_u32 } => {
                let a = self.operand(*src_u32, site)?;
                if !matches!(a, Int::Const(_) | Int::Pack(_, _) | Int::OutputPair(_, _)) {
                    return Err(err);
                }
                (*dst_r, a)
            },
            KernelInst::AddU32 { dst_r, lhs_r, rhs_u32 } => (
                *dst_r,
                plus(self.integer(*lhs_r, site)?, self.operand(*rhs_u32, site)?, site)?,
            ),
            KernelInst::SubU32 { dst_r, lhs_r, rhs_u32 } => {
                let v = match (self.integer(*lhs_r, site)?, self.operand(*rhs_u32, site)?) {
                    (Int::Grid, Int::Const(1)) => Int::Last,
                    (Int::Last, Int::Index) => Int::Tile,
                    _ => return Err(err),
                };
                (*dst_r, v)
            },
            KernelInst::MinU32 { dst_r, lhs_r, rhs_r } => {
                match (self.integer(*lhs_r, site)?, self.integer(*rhs_r, site)?) {
                    (Int::Seq, Int::Query(q)) if q == l.tile_q => (*dst_r, Int::Limit),
                    _ => return Err(failure(site, RejectCode::ReductionCoverageGap)),
                }
            },
            KernelInst::ShrU32 { dst_r, src_r, shift } if *shift < 32 => {
                let x = match self.integer(*src_r, site)? {
                    Int::Tid if *shift == 7 => Int::Group,
                    Int::Tid => Int::Const(self.tid >> *shift),
                    Int::Group => Int::Const((self.tid / 128) >> *shift),
                    Int::Const(a) => Int::Const(a >> *shift),
                    Int::Head if (1u32 << *shift) == l.group => Int::KvHead,
                    Int::Shared(a) if *shift == 4 && a.offset % 16 == 0 => Int::Units(a),
                    _ => return Err(err),
                };
                (*dst_r, x)
            },
            KernelInst::ShlB32 { dst_r, src_r, shift } if *shift < 32 => (
                *dst_r,
                times(self.integer(*src_r, site)?, 1u32 << *shift, l, site)?,
            ),
            KernelInst::MulLoU32 { dst_r, lhs_r, rhs_u32 } => match self.operand(*rhs_u32, site)? {
                Int::Const(b) => (*dst_r, times(self.integer(*lhs_r, site)?, b, l, site)?),
                _ => return Err(err),
            },
            KernelInst::MadLoU32 { dst_r, a_r, b_u32, c_r } => match self.operand(*b_u32, site)? {
                Int::Const(b) => (
                    *dst_r,
                    plus(
                        self.integer(*c_r, site)?,
                        times(self.integer(*a_r, site)?, b, l, site)?,
                        site,
                    )?,
                ),
                _ => return Err(err),
            },
            KernelInst::AndB32 { dst_r, src_r, mask } => match self.integer(*src_r, site)? {
                Int::Const(a) => (*dst_r, Int::Const(a & *mask)),
                Int::Units(a) if *mask == 0x3fff => (*dst_r, Int::Low(a)),
                _ => return Err(err),
            },
            KernelInst::XorB32 { dst_r, lhs_r, rhs_u32 } => match (
                self.integer(*lhs_r, site)?,
                self.operand(*rhs_u32, site)?,
            ) {
                (Int::Shared(a), Int::Const(b)) => (*dst_r, Int::Swizzled(a, b)),
                (Int::Parity, Int::Const(1)) => (*dst_r, Int::Flipped),
                _ => return Err(err),
            },
            KernelInst::SetpU32 { dst_p, lhs_r, rhs_u32, op } => {
                let g = compare(
                    self.integer(*lhs_r, site)?,
                    self.operand(*rhs_u32, site)?,
                    *op,
                    l,
                    self.tid,
                );
                return write(&mut self.guards, dst_p.id, g, site);
            },
            KernelInst::SelpU32 { dst_r, a_u32, b_u32, pred } => {
                let g = read(&self.guards, pred.id, site)?;
                match (
                    g,
                    self.operand(*a_u32, site)?,
                    self.operand(*b_u32, site)?,
                    self.integer(*dst_r, site)?,
                ) {
                    (Guard::Wrap, Int::Const(0), Int::Next, Int::Slot) => {
                        self.advanced = true;
                        (*dst_r, Int::Next)
                    },
                    (Guard::Wrap, Int::Flipped, Int::Parity, Int::Parity) => (*dst_r, Int::Flipped),
                    _ => return Err(failure(site, RejectCode::MbarrierParityMismatch)),
                }
            },
            _ => return Err(failure(site, RejectCode::UnsupportedInstructionPattern)),
        };
        self.set_integer(dst, val, site)
    }
}

fn param(launch: &CoreLaunch, id: u32, target: u32, map: bool) -> bool {
    let mut i = 0usize;
    while i < launch.params.len()
        decreases launch.params.len() - i,
    {
        let p = &launch.params[i];
        if p.param_id == id {
            return match p.kind {
                CoreParamKind::ScalarDim { dim_id } => !map && dim_id == target,
                CoreParamKind::TensorMap { map_id } => map && map_id == target,
                _ => false,
            };
        }
        i += 1;
    }
    false
}

// Static symbols are allocated in declaration order; extern shared follows the static footprint.
fn physical_tile(launch: &CoreLaunch, a: Address, bytes: u32, stages: u32) -> Option<u32> {
    let mut used = 0u32;
    let mut i = 0usize;
    while i < launch.shared_regions.len()
        decreases launch.shared_regions.len() - i,
    {
        let d = &launch.shared_regions[i];
        if d.align_bytes == 0 || stages == 0 {
            return None;
        }
        let cursor = if d.is_extern {
            launch.static_smem_bytes
        } else {
            used
        };
        let padding = (d.align_bytes - cursor % d.align_bytes) % d.align_bytes;
        let start = cursor.checked_add(padding)?;
        let size = if d.is_extern {
            launch.dynamic_smem_bytes
        } else {
            d.count.checked_mul(d.elem_bytes)?
        };
        if d.region_id == a.region {
            let end = a.offset.checked_add(a.stride.checked_mul(stages - 1)?)?.checked_add(bytes)?;
            if end > size {
                return None;
            }
            return start.checked_add(a.offset);
        }
        if !d.is_extern {
            used = start.checked_add(size)?;
        }
        i += 1;
    }
    None
}

// TMA always takes its XOR selector from a 128-byte physical atom, even for narrow rows.
fn swizzled_byte(byte_addr: u32, mask: u32) -> u32 {
    byte_addr ^ (((byte_addr >> 7) & mask) << 4)
}

fn disjoint_output(slices: &Vec<Slice>, tile: Slice) -> bool {
    let mut i = 0usize;
    while i < slices.len()
        decreases slices.len() - i,
    {
        let s = slices[i];
        if matches!(s.coord.role, TileRole::EpilogueOut) {
            let x = s.physical_base as u64;
            let y = tile.physical_base as u64;
            if x < y + tile.bytes as u64 && y < x + s.bytes as u64 {
                return false;
            }
            let a = s.coord;
            let b = tile.coord;
            if (a.row as u64) < b.row as u64 + tile.rows as u64 && (b.row as u64) < a.row as u64
                + s.rows as u64 && (a.col as u64) < b.col as u64 + tile.cols as u64 && (
            b.col as u64) < a.col as u64 + s.cols as u64 {
                return false;
            }
        }
        i += 1;
    }
    true
}

impl Trace {
    fn descriptor(&mut self, inst: &KernelInst, launch: &CoreLaunch, site: u32) -> Check<()> {
        let err = failure(site, RejectCode::FragmentCoordMismatch);
        let (dst, v) = match inst {
            KernelInst::LoadParamTensorMap { dst_rd, param_id } => {
                let mut i = 0usize;
                while i < launch.tensor_maps.len()
                    decreases launch.tensor_maps.len() - i,
                {
                    let id = launch.tensor_maps[i].map_id;
                    if param(launch, *param_id, id, true) {
                        return write(&mut self.wide, dst_rd.id, Int::Map(id), site);
                    }
                    i += 1;
                }
                return Err(err);
            },
            KernelInst::CvtU64U32 { dst_rd, src_r } => match self.integer(*src_r, site)? {
                Int::Low(a) => (*dst_rd, Int::Low(a)),
                _ => return Err(err),
            },
            KernelInst::OrB64Imm { dst_rd, src_rd, imm64 } => match read(
                &self.wide,
                src_rd.id,
                site,
            )? {
                Int::Low(a) => {
                    let pitch = match *imm64 {
                        0x4000004000010000 => 128u32,
                        0x8000002000010000 => 64u32,
                        0xc000001000010000 => 32u32,
                        _ => return Err(err),
                    };
                    (*dst_rd, Int::Descriptor(a, pitch))
                },
                _ => return Err(err),
            },
            KernelInst::AddU64Imm { dst_rd, lhs_rd, imm64 } if *imm64 < 16384 => match read(
                &self.wide,
                lhs_rd.id,
                site,
            )? {
                Int::Descriptor(a, pitch) if a.offset < 262144 => (
                    *dst_rd,
                    Int::Descriptor(
                        Address { offset: a.offset + (*imm64 as u32) * 16, ..a },
                        pitch,
                    ),
                ),
                _ => return Err(err),
            },
            _ => return Err(err),
        };
        if !matches!(read(&self.wide, dst.id, site)?, Int::Unknown) {
            return Err(err);
        }
        write(&mut self.wide, dst.id, v, site)
    }

    // Thread zero records both sides of each transfer. Consumers then resolve each
    // ldmatrix/stmatrix address back to that map's CTA-local coordinates.
    fn transfer(
        &self,
        launch: &CoreLaunch,
        slices: &mut Vec<Slice>,
        map: u32,
        desc: Reg64,
        smem: Reg32,
        coords: &Vec<Reg32>,
        store: bool,
        site: u32,
    ) -> Check<()> {
        let err = failure(
            site,
            if store {
                RejectCode::OutputValueMismatch
            } else {
                RejectCode::FragmentCoordMismatch
            },
        );
        if self.tid != 0 || !self.thread_zero || store != self.finished || coords.len() != 4
            || !matches!(read(&self.wide, desc.id, site)?, Int::Map(m) if m == map)
            || !matches!(self.integer(coords[3], site)?, Int::Batch) {
            return Err(err);
        }
        let base = match self.integer(smem, site)? {
            Int::Shared(a) => a,
            _ => return Err(err),
        };
        let col = match self.integer(coords[0], site)? {
            Int::Const(c) => c,
            _ => return Err(err),
        };
        let x = self.integer(coords[1], site)?;
        let h = self.integer(coords[2], site)?;
        let l = self.layout;
        let m = match find_tensor_map(launch, map) {
            Some(m) => m,
            None => return Err(err),
        };
        if m.box_dims.len() != 4 || m.box_dims[2] != 1 || m.box_dims[3] != 1 || m.elem_strides.len()
            != 4 || m.elem_strides[0] != 1 || m.elem_strides[1] != 1 || m.elem_strides[2] != 1
            || m.elem_strides[3] != 1 {
            return Err(err);
        }
        let cols = m.box_dims[0];
        let rows = m.box_dims[1];
        let mask = match (m.swizzle, cols) {
            (SwizzleKind::Xor128B, 64) => 7u32,
            (SwizzleKind::Xor64B, 32) => 3u32,
            (SwizzleKind::Xor32B, 16) => 1u32,
            (SwizzleKind::Linear, c) if store && matches!(c, 16 | 32 | 64) => 0u32,
            _ => return Err(err),
        };
        if cols > 64 || cols == 0 || rows == 0 || rows > 4096 || rows % 16 != 0 || col > 4096 || col
            % 16 != 0 || col + cols > l.dim || (mask != 0 && crate::swizzle::check_swizzle_layout(
            m.swizzle,
            rows,
            cols * 2,
            site,
        ).is_err()) {
            return Err(err);
        }
        let (role, row) = match (x, h) {
            (Int::Query(r), Int::Head) if !self.running && base.stride == 0 => {
                if store && m.buf_id == l.out {
                    (TileRole::EpilogueOut, r)
                } else if !store && m.buf_id == l.q {
                    (TileRole::AttnQ, r)
                } else {
                    return Err(err);
                }
            },
            (Int::Key(r), head) if !store && self.running && base.stride > 0 && (
            matches!(head, Int::KvHead) || (l.group == 1 && matches!(head, Int::Head))) => {
                if m.buf_id == l.k {
                    (TileRole::AttnK, r)
                } else if m.buf_id == l.v {
                    (TileRole::AttnV, r)
                } else {
                    return Err(err);
                }
            },
            _ => return Err(err),
        };
        if row > 4096 || row % 16 != 0 || row + rows > (if self.running {
            l.tile_kv
        } else {
            l.tile_q
        }) {
            return Err(err);
        }
        let bytes = rows * cols * 2;
        let physical_base = match physical_tile(launch, base, bytes, l.stages) {
            Some(p) if p < 262144 => p,
            _ => return Err(err),
        };
        let stride_align = if l.wg && !store {
            cols * 2
        } else {
            (mask + 1) * 128
        };
        if physical_base % (cols * 2) != 0 || stride_align == 0 || base.stride % stride_align != 0 {
            return Err(err);
        }
        let tile = Slice {
            base,
            physical_base,
            bytes,
            mask,
            coord: Fragment { role, row, col },
            rows,
            cols,
        };
        if store && !disjoint_output(slices, tile) {
            return Err(err);
        }
        slices.push(tile);
        Ok(())
    }

    fn locate(
        &self,
        slices: &Vec<Slice>,
        operand: Int,
        trans: bool,
        rows: u32,
        cols: u32,
        site: u32,
    ) -> Check<Fragment> {
        let err = failure(
            site,
            if self.finished {
                RejectCode::OutputValueMismatch
            } else {
                RejectCode::AttentionWeightValueMismatch
            },
        );
        let lane = self.tid % 32;
        let descriptor = self.layout.wg && !self.finished;
        let addr = match operand {
            Int::Shared(a) if self.finished => a,
            Int::Swizzled(a, _) if !descriptor => a,
            Int::Descriptor(a, _) if descriptor => a,
            _ => return Err(err),
        };
        let mut i = 0usize;
        while i < slices.len()
            decreases slices.len() - i,
        {
            let s = slices[i];
            if matches!(s.coord.role, TileRole::EpilogueOut) == self.finished && s.base.region
                == addr.region && s.base.stride == addr.stride && addr.offset >= s.base.offset {
                let delta = addr.offset - s.base.offset;
                if !matches!(s.cols, 16 | 32 | 64) || rows > 4096 || cols > 4096 {
                    return Err(err);
                }
                let pitch = s.cols * 2;
                let local_row = delta / pitch;
                if local_row < s.rows {
                    if s.physical_base >= 262144 || s.rows > 4096 || delta >= 524288 {
                        return Err(err);
                    }
                    let byte_addr = s.physical_base + delta;
                    match operand {
                        Int::Shared(_) if s.mask == 0 => {},
                        Int::Swizzled(_, bits) if (byte_addr ^ bits) == swizzled_byte(
                            byte_addr,
                            s.mask,
                        ) => {},
                        Int::Descriptor(_, width) if width == pitch => {},
                        _ => return Err(err),
                    }
                    let c = s.coord;
                    if c.row > 4096 || c.col > 4096 || s.rows > 4096 || trans
                        != matches!(c.role, TileRole::AttnV) {
                        return Err(err);
                    }
                    let (lr, lc) = if descriptor {
                        (0u32, 0u32)
                    } else if matches!(c.role, TileRole::AttnK) {
                        (lane % 8 + (lane / 16) * 8, (lane / 8) % 2 * 16)
                    } else {
                        (lane % 16, (lane / 16) * 16)
                    };
                    if local_row % 16 != lr || delta % 32 != lc {
                        return Err(err);
                    }
                    let row = c.row + (local_row / 16) * 16;
                    let col = c.col + (delta % pitch / 32) * 16;
                    if row + rows > c.row + s.rows || col + cols > c.col + s.cols || (
                    matches!(c.role, TileRole::AttnQ) && row != self.warp_base()) {
                        return Err(err);
                    }
                    return Ok(Fragment { role: c.role, row, col });
                }
            }
            i += 1;
        }
        Err(err)
    }

    fn warp_base(&self) -> u32 {
        if self.tid < 128 {
            return 0;
        }
        let t = self.tid - 128;
        if self.layout.wg {
            (t / 128) * 64
        } else {
            (t / 32) * 16
        }
    }

    fn load_fragment(
        &mut self,
        dst: &[Reg32; 4],
        addr: Reg32,
        trans: bool,
        slices: &Vec<Slice>,
        site: u32,
    ) -> Check<()> {
        if self.finished {
            return Err(failure(site, RejectCode::OutputValueMismatch));
        }
        let f = self.locate(slices, self.integer(addr, site)?, trans, 16, 16, site)?;
        let mut i = 0usize;
        while i < 4
            decreases 4 - i,
        {
            self.set_integer(dst[i], Int::Frag(f, i as u32), site)?;
            i += 1;
        }
        Ok(())
    }

    fn store_fragment(
        &mut self,
        vals: &[Reg32; 4],
        addr: Reg32,
        trans: bool,
        slices: &Vec<Slice>,
        site: u32,
    ) -> Check<()> {
        let err = failure(site, RejectCode::OutputValueMismatch);
        if !self.finished || trans || self.tid < 128 || self.tid >= 1024 {
            return Err(err);
        }
        let f = self.locate(slices, self.integer(addr, site)?, false, 16, 16, site)?;
        let lane = self.tid % 32;
        if !matches!(f.role, TileRole::EpilogueOut) || f.row != (self.tid - 128) / 32 * 16 || f.col
            > 4096 || f.col % 16 != 0 || read(&self.stored, f.col / 16, site)? {
            return Err(err);
        }
        // Address lanes supply the four 8x8 matrices. Value lanes instead supply
        // adjacent BF16 pairs, in top-left, bottom-left, top-right, bottom-right order.

        let mut i = 0usize;
        while i < 4
            invariant
                f.row <= 4096,
                f.col <= 4096,
                lane < 32,
            decreases 4 - i,
        {
            let row = f.row + lane / 4 + (i as u32 % 2) * 8;
            let col = f.col + lane % 4 * 2 + (i as u32 / 2) * 8;
            if !matches!(self.integer(vals[i], site)?, Int::OutputPair(r, c) if r == row && c == col) {
                return Err(err);
            }
            i += 1;
        }
        write(&mut self.stored, f.col / 16, true, site)
    }

    fn pair(&self, b: &[Reg32; 2], site: u32) -> Check<Fragment> {
        match (self.integer(b[0], site)?, self.integer(b[1], site)?) {
            (Int::Frag(f, i), Int::Frag(g, j)) if i <= 2 && i % 2 == 0 && j == i + 1 && f.row
                == g.row && f.col == g.col && f.row <= 4096 && f.col <= 4096 => {
                match (f.role, g.role) {
                    (TileRole::AttnK, TileRole::AttnK) => return Ok(
                        Fragment { row: f.row + i * 4, ..f },
                    ),
                    (TileRole::AttnV, TileRole::AttnV) => return Ok(
                        Fragment { col: f.col + i * 4, ..f },
                    ),
                    _ => {},
                }
            },
            _ => {},
        }
        Err(failure(site, RejectCode::AttentionWeightValueMismatch))
    }

    fn check_quad(&self, a: &[Reg32; 4], b: Fragment, site: u32) -> Check<()> {
        if b.row > 4096 {
            return Err(failure(site, RejectCode::FragmentCoordMismatch));
        }
        let mut i = 0usize;
        while i < 4
            invariant
                b.row <= 4096,
            decreases 4 - i,
        {
            let slot = i as u32;
            match (b.role, self.integer(a[i], site)?) {
                (TileRole::AttnK, Int::Frag(f, j)) if matches!(f.role, TileRole::AttnQ) && f.col
                    == b.col && j == slot => {},
                (TileRole::AttnV, Int::Pack(r, c)) if r == slot % 2 && c == b.row / 4 + (slot / 2)
                    * 2 => {},
                _ => return Err(failure(site, RejectCode::AttentionWeightValueMismatch)),
            }
            i += 1;
        }
        Ok(())
    }
}

impl OnlineSoftmaxState {
    fn accumulate(self, row: u32, col: u32, key: u32, site: u32) -> (r: Check<Self>)
        ensures
            r is Ok ==> self.rescaled_for_current_origin && self.l_updated_for_current_origin
                && self.row_in_warp == row && self.column == col && self.covered_kv_subtiles == key
                / 16 && r->Ok_0.covered_kv_subtiles == self.covered_kv_subtiles + 1,
            !self.rescaled_for_current_origin ==> r is Err && r->Err_0.code
                == RejectCode::AttentionLateRescale,
    {
        if !self.rescaled_for_current_origin || !self.l_updated_for_current_origin {
            return Err(failure(site, RejectCode::AttentionLateRescale));
        }
        if self.row_in_warp != row || self.column != col || self.covered_kv_subtiles != key / 16
            || key % 16 != 0 {
            return Err(failure(site, RejectCode::AttentionWeightValueMismatch));
        }
        Ok(Self { covered_kv_subtiles: self.covered_kv_subtiles + 1, ..self })
    }
}

impl Trace {
    fn mma_slot(&mut self, d: RegF32, b: Fragment, index: u32, scale_d: bool, site: u32) -> Check<
        (),
    > {
        if !self.running || b.row > 4096 || b.col > 4096 || index >= 4096 {
            return Err(failure(site, RejectCode::FragmentCoordMismatch));
        }
        let row = (index % 4) / 2;
        let slot = (index / 4) * 2 + index % 2;
        let prev = self.float(d, site)?;
        let next = match b.role {
            TileRole::AttnK => {
                let col = b.row / 4 + slot;
                let valid = match prev {
                    Float::FreshZero => b.col == 0 && (!self.layout.wg || !scale_d),
                    Float::Unknown => b.col == 0 && self.layout.wg && !scale_d,
                    Float::Dot(r, c, k) => scale_d && r == row && c == col && k == b.col,
                    _ => false,
                };
                if !valid || b.col >= self.layout.dim || col >= self.layout.tile_kv / 4 {
                    return Err(failure(site, RejectCode::ReductionCoverageGap));
                }
                Float::Dot(row, col, b.col + 16)
            },
            TileRole::AttnV => match prev {
                Float::Output(o) if scale_d => Float::Output(
                    o.accumulate(row, b.col / 4 + slot, b.row, site)?,
                ),
                _ => return Err(failure(site, RejectCode::AttentionWeightValueMismatch)),
            },
            _ => return Err(failure(site, RejectCode::FragmentCoordMismatch)),
        };
        write(&mut self.floats, d.id, next, site)
    }

    fn mma(&mut self, inst: &KernelInst, slices: &Vec<Slice>, site: u32) -> Check<()> {
        let err = failure(site, RejectCode::AttentionWeightValueMismatch);
        let (regs, b, scale, n) = match inst {
            KernelInst::MmaSyncBf16M16N8K16 { d_f4, a_r4, b_r2, c_f4 } if !self.layout.wg => {
                let f = self.pair(b_r2, site)?;
                self.check_quad(a_r4, f, site)?;
                let mut i = 0usize;
                while i < 4
                    decreases 4 - i,
                {
                    if c_f4[i].id != d_f4[i].id {
                        return Err(err);
                    }
                    self.mma_slot(d_f4[i], f, i as u32, true, site)?;
                    i += 1;
                }
                return Ok(());
            },
            KernelInst::WgmmaMmaAsyncSsBf16 {
                d_regs,
                desc_a,
                desc_b,
                n_dim,
                scale_d,
                trans_a: false,
                trans_b: false,
            } if self.layout.wg => {
                let a = self.locate(
                    slices,
                    read(&self.wide, desc_a.id, site)?,
                    false,
                    64,
                    16,
                    site,
                )?;
                let b = self.locate(
                    slices,
                    read(&self.wide, desc_b.id, site)?,
                    false,
                    *n_dim,
                    16,
                    site,
                )?;
                if !matches!(a.role, TileRole::AttnQ) || !matches!(b.role, TileRole::AttnK) || a.col
                    != b.col {
                    return Err(err);
                }
                (d_regs, b, *scale_d, *n_dim)
            },
            KernelInst::WgmmaMmaAsyncRsBf16 {
                d_regs,
                a_r4,
                desc_b,
                n_dim,
                scale_d: true,
                trans_b: true,
            } if self.layout.wg => {
                let b = self.locate(
                    slices,
                    read(&self.wide, desc_b.id, site)?,
                    true,
                    16,
                    *n_dim,
                    site,
                )?;
                self.check_quad(a_r4, b, site)?;
                (d_regs, b, true, *n_dim)
            },
            _ => return Err(err),
        };
        if n == 0 || n > 256 || n % 16 != 0 || regs.len() != (n / 2) as usize {
            return Err(err);
        }
        let mut i = 0usize;
        while i < regs.len()
            decreases regs.len() - i,
        {
            self.mma_slot(regs[i], b, i as u32, scale, site)?;
            i += 1;
        }
        Ok(())
    }
}

fn scale_matches(l: Layout, bits: u32) -> Option<bool> {
    let exp = bits >> 23;
    if exp == 0 || exp >= 255 {
        return None;
    }
    let actual = CoreDy { m: 0x800000 + ((bits & 0x7fffff) as i128), e: (exp as i64) - 150 };
    let expected = if l.log {
        dy_mul_up(l.scale, CoreDy { m: 12102203, e: -23 })?
    } else {
        l.scale
    };
    let margin = dy_mul_down(expected, CoreDy { m: 1, e: -21 })?;
    Some(
        dy_le(dy_sub_up(expected, margin)?, actual) && dy_le(
            actual,
            dy_add_down(expected, margin)?,
        ),
    )
}

fn leaf(row: u32, col: u32, sum: bool, site: u32) -> Check<Float> {
    if col == u32::MAX {
        return Err(failure(site, RejectCode::ReductionCoverageGap));
    }
    Ok(
        Float::Reduce(
            Reduction {
                row,
                lo: col,
                hi: col + 1,
                sum,
                shuffle: ShflBfly4 { first: 0, complete: false },
            },
        ),
    )
}

fn single(x: Reduction) -> bool {
    x.hi > 0 && x.lo == x.hi - 1 && x.shuffle.first == 0
}

fn difference(x: Float, row: u32, log: bool, site: u32) -> Check<Float> {
    match x {
        Float::Previous(r) if r == row => Ok(Float::Difference(row, u32::MAX, log)),
        Float::Reduce(s) if !s.sum && s.row == row && single(s) => Ok(
            Float::Difference(row, s.lo, log),
        ),
        _ => Err(failure(site, RejectCode::DenominatorUnderflowRisk)),
    }
}

impl Trace {
    fn masked(&self, g: Guard, a: Float, b: Float, site: u32) -> Check<Float> {
        let err = failure(site, RejectCode::CausalMaskMismatch);
        let (q, k, keep) = match g {
            Guard::Causal(q, k, keep) => (q, k, keep),
            _ => return Err(err),
        };
        let (score, neg) = if keep {
            (a, b)
        } else {
            (b, a)
        };
        let (r, c) = match score {
            Float::Score(r, c) => (r, c),
            _ => return Err(err),
        };
        if !matches!(neg, Float::Bits(bits) if bits == self.layout.mask) || self.tid < 128
            || self.tid >= 1024 || r > 1 || c >= 4096 {
            return Err(err);
        }
        let lane = self.tid % 32;
        let row = ((self.tid - 128) / 32) * 16 + lane / 4 + r * 8;
        let col = (c / 2) * 8 + lane % 4 * 2 + c % 2;
        proof {
            lemma_mma_m16n8_d_bijection(
                lane as int,
                2 * r + c % 2,
                row as int % 16,
                col as int % 8,
            );
        }
        if q != row || k != col {
            return Err(err);
        }
        if self.conditional_mask {
            Ok(Float::Selected(r, c))
        } else {
            leaf(r, c, false, site)
        }
    }

    fn reduce(&mut self, dst: RegF32, lhs: RegF32, rhs: Float, sum: bool, site: u32) -> Check<
        Float,
    > {
        let x = self.float(lhs, site)?;
        let width = self.layout.tile_kv / 4;
        let err = failure(site, RejectCode::DenominatorUnderflowRisk);
        match (x, rhs) {
            (Float::Reduce(a), Float::Reduce(b)) if a.row == b.row && a.sum == sum && b.sum == sum
                && a.hi == b.lo && a.shuffle.first == 0 && b.shuffle.first == 0 => Ok(
                Float::Reduce(Reduction { hi: b.hi, ..a }),
            ),
            (Float::Reduce(a), Float::Peer(src, shuffle)) if src == lhs.id && a.sum == sum && a.lo
                == 0 && a.hi == width => Ok(Float::Reduce(Reduction { shuffle, ..a })),
            (Float::Previous(r), Float::Reduce(a)) if !sum && !a.sum && a.row == r
                && a.shuffle.complete && a.lo == 0 && a.hi == width => {
                if read(&self.origins, r, site)? != u32::MAX {
                    return Err(err);
                }
                write(&mut self.origins, r, dst.id, site)?;
                Ok(Float::Origin(r))
            },
            (Float::Score(_, _), _) | (_, Float::Score(_, _)) => Err(
                failure(site, RejectCode::CausalMaskMismatch),
            ),
            _ => Err(err),
        }
    }

    fn multiply(&mut self, dst: RegF32, lhs: RegF32, rhs: Float, site: u32) -> Check<Float> {
        let x = self.float(lhs, site)?;
        let l = self.layout;
        let err = failure(site, RejectCode::DenominatorUnderflowRisk);
        match (x, rhs) {
            (Float::Dot(r, c, depth), Float::Bits(bits)) if depth == l.dim => {
                if self.scale_bits == 0 && matches!(scale_matches(l, bits), Some(true)) {
                    self.scale_bits = bits;
                }
                if bits == 0 || self.scale_bits != bits {
                    return Err(failure(site, RejectCode::OutputValueMismatch));
                }
                Ok(Float::Score(r, c))
            },
            (Float::Difference(r, c, false), Float::Bits(0x3fb8aa3b)) => Ok(
                Float::Difference(r, c, true),
            ),
            (Float::Origin(r), Float::Bits(0xbf800000)) => Ok(Float::Negative(r)),
            (Float::Output(o), Float::Alpha(r)) if dst.id == lhs.id && self.running => {
                let origin = read(&self.origins, r, site)?;
                let updated = read(&self.updated, r, site)?;
                if o.row_in_warp != r || o.rescaled_for_current_origin || origin == u32::MAX
                    || !updated {
                    return Err(failure(site, RejectCode::AttentionLateRescale));
                }
                Ok(
                    Float::Output(
                        OnlineSoftmaxState {
                            origin_version: origin,
                            rescaled_for_current_origin: true,
                            l_updated_for_current_origin: updated,
                            ..o
                        },
                    ),
                )
            },
            (Float::Output(o), Float::Inverse(r)) if self.finished => {
                if o.row_in_warp != r || o.origin_version != read(&self.origins, r, site)?
                    || self.normalized >= l.dim {
                    return Err(failure(site, RejectCode::AttentionWrongDenominator));
                }
                self.normalized += 1;
                write(&mut self.floats, lhs.id, Float::Used, site)?;
                Ok(Float::Normal(r, o.column))
            },
            _ => Err(err),
        }
    }

    fn fma(&mut self, dst: RegF32, a: RegF32, b: RegF32, c: RegF32, site: u32) -> Check<Float> {
        match (self.float(a, site)?, self.float(b, site)?, self.float(c, site)?) {
            (Float::Denom(r, false), Float::Alpha(ra), Float::Reduce(s)) if dst.id == a.id && r
                == ra && r == s.row && s.sum && s.lo == 0 && s.hi == self.layout.tile_kv / 4
                && s.shuffle.complete => {
                write(&mut self.updated, r, true, site)?;
                Ok(Float::Denom(r, true))
            },
            (x, Float::Bits(0x3f800000), Float::Negative(r)) => difference(
                x,
                r,
                self.layout.log,
                site,
            ),
            _ => Err(failure(site, RejectCode::DenominatorUnderflowRisk)),
        }
    }

    fn pack(&mut self, dst: Reg32, hi: RegF32, lo: RegF32, site: u32) -> Check<()> {
        let v = match (self.float(lo, site)?, self.float(hi, site)?) {
            (Float::Bits(0), Float::Bits(0)) if !self.running && !self.finished => Int::Const(0),
            (Float::Reduce(a), Float::Reduce(b)) if a.sum && b.sum && single(a) && single(b)
                && a.row == b.row && a.hi == b.lo && a.lo % 2 == 0 => Int::Pack(a.row, a.lo),
            (Float::Normal(r, c), Float::Normal(s, d)) if self.finished && r == s && d > 0 && c == d
                - 1 && c % 2 == 0 && self.packed < self.layout.dim => {
                write(&mut self.floats, lo.id, Float::Used, site)?;
                write(&mut self.floats, hi.id, Float::Used, site)?;
                self.packed += 1;
                if self.tid < 128 || self.tid >= 1024 || r >= 2 || c >= 4096 {
                    return Err(failure(site, RejectCode::OutputValueMismatch));
                }
                let lane = self.tid % 32;
                Int::OutputPair(
                    (self.tid - 128) / 32 * 16 + lane / 4 + r * 8,
                    c / 2 * 8 + lane % 4 * 2,
                )
            },
            _ if self.finished => return Err(failure(site, RejectCode::OutputValueMismatch)),
            _ => return Err(failure(site, RejectCode::AttentionWeightValueMismatch)),
        };
        self.set_integer(dst, v, site)
    }

    fn floating(&mut self, inst: &KernelInst, site: u32) -> Check<()> {
        let err = failure(site, RejectCode::DenominatorUnderflowRisk);
        let (dst, v) = match inst {
            KernelInst::MovF32 { dst_f, src_f32 } => {
                let val = match self.value(*src_f32, site)? {
                    Float::Bits(0) if self.running && !self.conditional_mask => Float::FreshZero,
                    Float::Bits(b) => Float::Bits(b),
                    Float::Origin(r) if self.running
                        && matches!(self.float(*dst_f, site)?, Float::Previous(k) if k == r) => Float::Committed(
                    r),
                    Float::Selected(r, c) if self.conditional_mask
                        && matches!(self.float(*dst_f, site)?, Float::Score(i,j) if i == r && j == c) => leaf(
                    r, c, false, site)?,
                    _ => return Err(err),
                };
                (*dst_f, val)
            },
            KernelInst::SelpF32 { dst_f, a_f32, b_f, pred } => (
                *dst_f,
                self.masked(
                    read(&self.guards, pred.id, site)?,
                    self.value(*a_f32, site)?,
                    self.float(*b_f, site)?,
                    site,
                )?,
            ),
            KernelInst::MaxF32 { dst_f, lhs_f, rhs_f } => (
                *dst_f,
                self.reduce(*dst_f, *lhs_f, self.float(*rhs_f, site)?, false, site)?,
            ),
            KernelInst::AddF32 { dst_f, lhs_f, rhs_f32 } => (
                *dst_f,
                self.reduce(*dst_f, *lhs_f, self.value(*rhs_f32, site)?, true, site)?,
            ),
            KernelInst::SubF32 { dst_f, lhs_f, rhs_f } => {
                let r = match self.float(*rhs_f, site)? {
                    Float::Origin(r) => r,
                    _ => return Err(err),
                };
                let x = self.float(*lhs_f, site)?;
                let v = if matches!(x, Float::Bits(0) | Float::FreshZero) {
                    Float::Negative(r)
                } else {
                    difference(x, r, self.layout.log, site)?
                };
                (*dst_f, v)
            },
            KernelInst::MulF32 { dst_f, lhs_f, rhs_f32 } => (
                *dst_f,
                self.multiply(*dst_f, *lhs_f, self.value(*rhs_f32, site)?, site)?,
            ),
            KernelInst::FmaRnF32 { dst_f, a_f, b_f, c_f } => (
                *dst_f,
                self.fma(*dst_f, *a_f, *b_f, *c_f, site)?,
            ),
            KernelInst::ShflSyncBflyF32 { dst_f, src_f, offset, clamp, membermask } => {
                let a = match self.float(*src_f, site)? {
                    Float::Reduce(a) => a,
                    _ => return Err(err),
                };
                let next = match a.shuffle.advance(*offset, *membermask, *clamp, site) {
                    Some(n) => n,
                    None => return Err(failure(site, RejectCode::ReductionCoverageGap)),
                };
                (*dst_f, Float::Peer(src_f.id, next))
            },
            KernelInst::Ex2ApproxF32 { dst_f, src_f, ftz: true } => match self.float(
                *src_f,
                site,
            )? {
                Float::Difference(r, c, true) => (
                    *dst_f,
                    if c == u32::MAX {
                        Float::Alpha(r)
                    } else {
                        leaf(r, c, true, site)?
                    },
                ),
                _ => return Err(err),
            },
            KernelInst::RcpApproxFtzF32 { dst_f, src_f } => match self.float(*src_f, site)? {
                Float::Denom(r, true) if self.finished => (*dst_f, Float::Inverse(r)),
                _ => return Err(failure(site, RejectCode::AttentionWrongDenominator)),
            },
            KernelInst::CvtRnBf16x2F32 { dst_r, hi_f, lo_f } => return self.pack(
                *dst_r,
                *hi_f,
                *lo_f,
                site,
            ),
            _ => return Err(failure(site, RejectCode::UnsupportedInstructionPattern)),
        };
        let old = self.float(dst, site)?;
        match (old, v) {
            (Float::Unknown, _)
            | (Float::Used, Float::Normal(_, _))
            | (Float::Output(_), Float::Output(_))
            | (Float::Denom(_, false), Float::Denom(_, true))
            | (Float::Previous(_), Float::Committed(_))
            | (Float::Score(_, _), Float::Reduce(_)) => {},
            _ => return Err(err),
        }
        write(&mut self.floats, dst.id, v, site)
    }
}

impl Trace {
    fn visit_rows(&mut self, w: &AttentionWitness, done: bool, site: u32) -> Check<()> {
        let err = failure(site, RejectCode::WitnessMismatch);
        if self.tid < 128 || self.tid >= 1024 {
            return Err(err);
        }
        let offset = if self.layout.wg {
            (self.tid / 128 - 1) * 2
        } else {
            0u32
        };
        let mut r = 0u32;
        while r < 2
            invariant
                offset <= 16,
            decreases 2 - r,
        {
            let i = (offset + r) as usize;
            if i >= w.row_states.len() {
                return Err(err);
            }
            let row = &w.row_states[i];
            if row.row_in_warp != r || row.o_regs.len() != (w.head_dim / 4) as usize {
                return Err(err);
            }
            let m = self.float(row.m_reg, site)?;
            let l = self.float(row.l_reg, site)?;
            if done {
                if !matches!(m, Float::Committed(j) if j == r)
                    || !matches!(l, Float::Denom(j,true) if j == r) {
                    return Err(failure(site, RejectCode::DenominatorUnderflowRisk));
                }
            } else {
                if row.m_reg.id == row.l_reg.id
                    || !matches!(m, Float::Bits(bits) if bits == self.layout.neg)
                    || !matches!(l, Float::Bits(0)) {
                    return Err(failure(site, RejectCode::DenominatorUnderflowRisk));
                }
                write(&mut self.floats, row.m_reg.id, Float::Previous(r), site)?;
                write(&mut self.floats, row.l_reg.id, Float::Denom(r, false), site)?;
            }
            let mut j = 0usize;
            while j < row.o_regs.len()
                invariant
                    r < 2,
                    offset <= 16,
                decreases row.o_regs.len() - j,
            {
                let reg = row.o_regs[j];
                let x = self.float(reg, site)?;
                if done {
                    let origin = read(&self.origins, r, site)?;
                    match x {
                        Float::Output(o) if o.column == j as u32 && o.row_in_warp == r
                            && o.origin_version == origin && o.rescaled_for_current_origin
                            && o.l_updated_for_current_origin && o.covered_kv_subtiles == w.tile_kv
                            / 16 => {},
                        _ => return Err(failure(site, RejectCode::ReductionCoverageGap)),
                    }
                } else {
                    if !matches!(x, Float::Bits(0)) {
                        return Err(err);
                    }
                    let o = OnlineSoftmaxState {
                        row_in_warp: r,
                        column: j as u32,
                        covered_kv_subtiles: 0,
                        origin_version: u32::MAX,
                        rescaled_for_current_origin: false,
                        l_updated_for_current_origin: false,
                    };
                    write(&mut self.floats, reg.id, Float::Output(o), site)?;
                }
                j += 1;
            }
            r += 1;
        }
        Ok(())
    }

    // The float tags are established from the witness, not from the untrusted loop list.
    // There are exactly two (m, l, O[...]) rows in each consumer thread.
    fn check_carried(&self, floats: &Vec<RegF32>, site: u32) -> Check<()> {
        let err = failure(site, RejectCode::ReductionCoverageGap);
        let expected = if self.tid == 0 {
            0u32
        } else {
            4 + self.layout.dim / 2
        };
        if floats.len() != expected as usize {
            return Err(err);
        }
        let mut seen = filled(self.floats.len() as u32, false);
        let mut i = 0usize;
        while i < floats.len()
            decreases floats.len() - i,
        {
            let f = floats[i];
            if read(&seen, f.id, site)?
                || !matches!(self.float(f, site)?,
                Float::Previous(_) | Float::Denom(_, false) | Float::Output(_)) {
                return Err(err);
            }
            write(&mut seen, f.id, true, site)?;
            i += 1;
        }
        Ok(())
    }

    fn begin(
        &mut self,
        w: &AttentionWitness,
        iv: Reg32,
        limit: Reg32,
        step: u32,
        ints: &Vec<Reg32>,
        floats: &Vec<RegF32>,
        body: &Vec<KernelStmt>,
        site: u32,
    ) -> Check<()> {
        let err = failure(site, RejectCode::ReductionCoverageGap);
        if self.running || self.finished || body.len() < 2 {
            return Err(err);
        }
        let bound = self.integer(limit, site)?;
        let start = match self.integer(iv, site)? {
            Int::Const(v) => v,
            _ => return Err(err),
        };
        let keys = CoveredKeys {
            start,
            step,
            tile: w.tile_kv,
            limit_is_prefix: matches!(bound, Int::Limit | Int::Seq),
        };
        if step != w.tile_kv {
            return Err(failure(site, RejectCode::LoopStepMismatch));
        }
        if !keys.exact() {
            return Err(err);
        }
        self.bounded = matches!(bound, Int::Limit);
        let slot = match &body[body.len() - 1] {
            KernelStmt::Inst { inst: KernelInst::SelpU32 { dst_r, .. }, .. } => *dst_r,
            _ => return Err(err),
        };
        let parity = match &body[body.len() - 2] {
            KernelStmt::Inst { inst: KernelInst::SelpU32 { dst_r, .. }, .. } => *dst_r,
            _ => return Err(err),
        };
        if ints.len() != 2 || !((ints[0].id == slot.id && ints[1].id == parity.id) || (ints[1].id
            == slot.id && ints[0].id == parity.id)) || slot.id == parity.id || iv.id == slot.id
            || iv.id == parity.id || !matches!(self.integer(slot, site)?, Int::Const(0))
            || !matches!(self.integer(parity, site)?, Int::Const(p) if p == (if self.tid == 0 { 1u32 } else { 0u32 })) {
            return Err(failure(site, RejectCode::MbarrierParityMismatch));
        }
        write(&mut self.ints, slot.id, Int::Slot, site)?;
        write(&mut self.ints, parity.id, Int::Parity, site)?;
        write(&mut self.ints, iv.id, Int::Key(0), site)?;
        if self.tid != 0 {
            self.visit_rows(w, false, site)?;
        }
        self.check_carried(floats, site)?;
        self.running = true;
        Ok(())
    }

    fn instruction(
        &mut self,
        inst: &KernelInst,
        launch: &CoreLaunch,
        slices: &mut Vec<Slice>,
        site: u32,
    ) -> Check<()> {
        if self.conditional_mask
            && !matches!(inst, KernelInst::AddU32 { .. } | KernelInst::SetpU32 { .. }
            | KernelInst::MovF32 { .. } | KernelInst::SelpF32 { .. }) {
            return Err(failure(site, RejectCode::CausalMaskMismatch));
        }
        match inst {
            KernelInst::LoadParamTensorMap { .. }
            | KernelInst::CvtU64U32 { .. }
            | KernelInst::OrB64Imm { .. }
            | KernelInst::AddU64Imm { .. } => self.descriptor(inst, launch, site),
            KernelInst::TmaLoadG2S { map_id, desc_rd, dst_smem, coords, .. } => self.transfer(
                launch,
                slices,
                *map_id,
                *desc_rd,
                *dst_smem,
                coords,
                false,
                site,
            ),
            KernelInst::LdMatrixX4B16 { dst_r4, addr_r, trans } => self.load_fragment(
                dst_r4,
                *addr_r,
                *trans,
                slices,
                site,
            ),
            KernelInst::MmaSyncBf16M16N8K16 { .. }
            | KernelInst::WgmmaMmaAsyncSsBf16 { .. }
            | KernelInst::WgmmaMmaAsyncRsBf16 { .. } => self.mma(inst, slices, site),
            KernelInst::MovF32 { .. }
            | KernelInst::AddF32 { .. }
            | KernelInst::SubF32 { .. }
            | KernelInst::MulF32 { .. }
            | KernelInst::FmaRnF32 { .. }
            | KernelInst::MaxF32 { .. }
            | KernelInst::SelpF32 { .. }
            | KernelInst::Ex2ApproxF32 { .. }
            | KernelInst::RcpApproxFtzF32 { .. }
            | KernelInst::CvtRnBf16x2F32 { .. }
            | KernelInst::ShflSyncBflyF32 { .. } => self.floating(inst, site),
            KernelInst::MbarrierWaitParity { parity, pred, .. } => {
                if self.running {
                    match parity {
                        ParityOperand::Reg {
                            reg,
                        } if matches!(self.integer(*reg, site)?, Int::Parity) => {},
                        _ => return Err(failure(site, RejectCode::MbarrierParityMismatch)),
                    }
                }
                write(&mut self.guards, pred.id, Guard::Unknown, site)
            },
            KernelInst::BarSync
            | KernelInst::MbarrierInit { .. }
            | KernelInst::MbarrierArriveExpectTx { .. }
            | KernelInst::MbarrierArrive { .. }
            | KernelInst::FenceMbarrierInitReleaseCluster
            | KernelInst::SetMaxNReg { .. }
            | KernelInst::WgmmaFence
            | KernelInst::WgmmaCommitGroup
            | KernelInst::WgmmaWaitGroup { .. }
            | KernelInst::FenceProxyAsyncSharedCta
            | KernelInst::BulkCommitGroup
            | KernelInst::BulkWaitGroup { .. } => Ok(()),
            KernelInst::TmaStoreS2G { map_id, desc_rd, coords, src_smem } => self.transfer(
                launch,
                slices,
                *map_id,
                *desc_rd,
                *src_smem,
                coords,
                true,
                site,
            ),
            KernelInst::StMatrixX4B16 { addr_r, vals_r4, trans } => self.store_fragment(
                vals_r4,
                *addr_r,
                *trans,
                slices,
                site,
            ),
            _ => self.scalar(inst, launch, site),
        }
    }

    fn run(
        &mut self,
        stmts: &Vec<KernelStmt>,
        launch: &CoreLaunch,
        w: &AttentionWitness,
        slices: &mut Vec<Slice>,
        depth: u32,
    ) -> Check<()>
        decreases depth,
    {
        if depth == 0 {
            return Err(failure(0, RejectCode::UnsupportedInstructionPattern));
        }
        let mut i = 0usize;
        while i < stmts.len()
            invariant
                depth > 0,
            decreases stmts.len() - i,
        {
            match &stmts[i] {
                KernelStmt::Inst { site_id, inst } => self.instruction(
                    inst,
                    launch,
                    slices,
                    *site_id,
                )?,
                KernelStmt::If { site_id, cond, then_body, else_body } => {
                    let g = read(&self.guards, cond.id, *site_id)?;
                    let err = failure(*site_id, RejectCode::CausalMaskMismatch);
                    if self.conditional_mask {
                        return Err(err);
                    }
                    let was_thread_zero = self.thread_zero;
                    let take = match g {
                        Guard::ThreadZero if else_body.is_empty() && (!self.running || self.tid
                            == 0) => {
                            self.thread_zero = self.tid == 0;
                            self.thread_zero
                        },
                        Guard::Group(take) if !self.running => take,
                        Guard::Boundary if self.running && self.tid != 0 && else_body.is_empty()
                            && w.tile_kv > 0 && w.tile_q % w.tile_kv == 0 => {
                            self.conditional_mask = true;
                            true
                        },
                        _ => return Err(err),
                    };
                    self.run(
                        if take {
                            then_body
                        } else {
                            else_body
                        },
                        launch,
                        w,
                        slices,
                        depth - 1,
                    )?;
                    self.conditional_mask = false;
                    self.thread_zero = was_thread_zero;
                },
                KernelStmt::WhileLtU32 {
                    site_id,
                    iv,
                    limit,
                    step,
                    cond_pred,
                    loop_state_u32,
                    loop_state_f32,
                    body,
                } => {
                    self.begin(
                        w,
                        *iv,
                        *limit,
                        *step,
                        loop_state_u32,
                        loop_state_f32,
                        body,
                        *site_id,
                    )?;
                    write(&mut self.guards, cond_pred.id, Guard::Unknown, *site_id)?;
                    self.run(body, launch, w, slices, depth - 1)?;
                    if !self.advanced {
                        return Err(failure(*site_id, RejectCode::MbarrierParityMismatch));
                    }
                    if self.tid != 0 {
                        self.visit_rows(w, true, *site_id)?;
                    }
                    self.running = false;
                    self.finished = true;
                },
            }
            i += 1;
        }
        Ok(())
    }
}

fn run_lane(
    layout: Layout,
    tid: u32,
    launch: &CoreLaunch,
    p: &KernelProgram,
    w: &AttentionWitness,
    slices: &mut Vec<Slice>,
) -> Check<bool> {
    let mut t = Trace {
        layout,
        tid,
        ints: filled(p.reg_r_count, Int::Unknown),
        wide: filled(p.reg_rd_count, Int::Unknown),
        guards: filled(p.reg_p_count, Guard::Unknown),
        floats: filled(p.reg_f_count, Float::Unknown),
        running: false,
        finished: false,
        conditional_mask: false,
        bounded: false,
        advanced: false,
        scale_bits: 0,
        origins: filled(2, u32::MAX),
        updated: filled(2, false),
        normalized: 0,
        packed: 0,
        stored: filled(layout.dim / 16, false),
        thread_zero: false,
    };
    t.run(&p.body, launch, w, slices, 8)?;
    if !t.finished {
        return Err(failure(0, RejectCode::ReductionCoverageGap));
    }
    if tid != 0 && (t.normalized != w.head_dim / 2 || t.packed != w.head_dim / 4) {
        return Err(failure(0, RejectCode::AttentionWrongDenominator));
    }
    if tid != 0 {
        let mut i = 0usize;
        while i < t.stored.len()
            decreases t.stored.len() - i,
        {
            if !t.stored[i] {
                return Err(failure(0, RejectCode::OutputValueMismatch));
            }
            i += 1;
        }
    }
    Ok(t.bounded)
}

fn buffer(spec: &CoreOpSpec, id: u32, output: bool) -> (res: Check<&CoreBufferSpec>)
    ensures
        res is Ok ==> spec.buffers@.contains(*res->Ok_0) && res->Ok_0.buf_id == id
            && res->Ok_0.writable == output && res->Ok_0.dtype == DType::BF16,
{
    let mut i = 0usize;
    while i < spec.buffers.len()
        decreases spec.buffers.len() - i,
    {
        let b = &spec.buffers[i];
        if b.buf_id == id && b.writable == output && matches!(b.dtype, DType::BF16) {
            assert(spec.buffers@[i as int] == *b);
            return Ok(b);
        }
        i += 1;
    }
    Err(failure(0, RejectCode::InvalidBufferSpec))
}

fn range(spec: &CoreOpSpec, id: u32) -> Check<CoreValueRange> {
    match buffer(spec, id, false)?.value_range {
        Some(r) => Ok(r),
        None => Err(failure(0, RejectCode::InvalidBufferSpec)),
    }
}

fn sequence(spec: &CoreOpSpec, id: u32, tile_q: u32, tile_kv: u32) -> Check<u64> {
    let mut i = 0usize;
    while i < spec.dims.len()
        decreases spec.dims.len() - i,
    {
        let d = spec.dims[i];
        if d.dim_id == id && d.min > 0 && d.min <= d.max && d.max <= 65536 && d.multiple_of > 0
            && tile_q > 0 && tile_kv > 0 && d.multiple_of % tile_q as u64 == 0 && d.multiple_of
            % tile_kv as u64 == 0 {
            return Ok(d.max);
        }
        i += 1;
    }
    Err(failure(0, RejectCode::InvalidDimBound))
}

fn check_grid(
    launch: &CoreLaunch,
    reversed: bool,
    seq: u32,
    head: u32,
    batch: u32,
    tile: u32,
) -> bool {
    let (q, h, b) = if reversed {
        (launch.grid[2], launch.grid[0], launch.grid[1])
    } else {
        (launch.grid[0], launch.grid[1], launch.grid[2])
    };
    let ok = match q {
        DimExpr::CdivConst { dim_id, divisor } | DimExpr::DivConst { dim_id, divisor } => dim_id
            == seq && divisor == tile as u64,
        _ => false,
    };
    ok && matches!(h, DimExpr::Dim { dim_id } if dim_id == head)
        && matches!(b, DimExpr::Dim { dim_id } if dim_id == batch)
}

fn layout_valid(w: &AttentionWitness, launch: &CoreLaunch, a: &HwNumericProfile) -> bool {
    let n = launch.block[0];
    let same =
        matches!((a.target_arch, launch.target_arch), (TargetArch::Sm90a, TargetArch::Sm90a) | (TargetArch::Sm120a, TargetArch::Sm120a));
    same && (!w.uses_wgmma || matches!(a.target_arch, TargetArch::Sm90a)) && n > 128 && n <= 1024
        && launch.block[1] == 1 && launch.block[2] == 1 && w.tile_q == (n - 128) / 32 * 16 && n % 32
        == 0 && (!w.uses_wgmma || n % 128 == 0) && w.tile_kv > 0 && w.tile_kv <= 4096 && w.tile_kv
        % 16 == 0 && w.head_dim > 0 && w.head_dim <= 4096 && w.head_dim % 16 == 0 && w.gqa_group > 0
        && (w.gqa_group & (w.gqa_group - 1)) == 0 && w.producer_wg == 0 && w.kv_ring.n_stages >= 2
        && w.kv_ring.n_stages <= 4 && w.row_states.len() == (if w.uses_wgmma {
        ((n - 128) / 64) as usize
    } else {
        2usize
    })
}

#[derive(Copy, Clone, Debug)]
pub struct AttnNumericsCert {
    pub envelope: CoreErrorEnvelope,
    pub denom_lower_bound: CoreDy,
    pub rows_verified: u32,
}

pub open spec fn certified_attention_output(spec: &CoreOpSpec, e: CoreErrorEnvelope) -> bool {
    match spec.op {
        CoreOpKind::CausalGqaAttention {
            out_buf,
            causal: true,
            out_cast: None
            | Some(DType::BF16),
            ..
        } => exists|b: CoreBufferSpec| #[trigger]
            spec.buffers@.contains(b) && b.writable && b.buf_id == out_buf && b.dtype == DType::BF16
                && b.tolerance is Some && within_tolerance(e, b.tolerance->Some_0)
                && pointwise_tolerance(e, b.tolerance->Some_0),
        _ => false,
    }
}

/// Checks the functional path from the input transfers through normalization and output
/// packing, matrix stores and global coordinates. Synchronization and the CTA partition are separate checks.
pub fn check_attention_and_numerics(
    spec: &CoreOpSpec,
    launch: &CoreLaunch,
    profile: &HwNumericProfile,
    prog: &KernelProgram,
    witness: &AttentionWitness,
) -> (res: Result<AttnNumericsCert, CheckRejection>)
    ensures
        res is Ok ==> spec_denom_lower_bound_valid(*profile, res->Ok_0.denom_lower_bound)
            && res->Ok_0.rows_verified == witness.row_states.len() && res->Ok_0.rows_verified > 0
            && env_wf(res->Ok_0.envelope) && certified_attention_output(spec, res->Ok_0.envelope),
{
    let w = witness;
    let err = failure(0, RejectCode::WitnessMismatch);
    if prog.reg_f_count > 4096 || prog.reg_r_count > 4096 || prog.reg_rd_count > 4096
        || prog.reg_p_count > 4096 || prog.reg_h_count > 4096 || !layout_valid(w, launch, profile)
        || w.row_states.is_empty() || w.row_states.len() > 16 {
        return Err(err);
    }
    if !matches!(spec.min_acc_dtype, DType::F32) {
        return Err(failure(0, RejectCode::InsufficientAccumulatorPrecision));
    }
    // Negative finite sentinels lie below every active score and force masked FTZ zeros.

    if w.neg_init_bits < 0xc4000000 || w.neg_init_bits > 0xf2000000 || w.causal_mask_neg_bits
        < 0xc4000000 || w.causal_mask_neg_bits > 0xf2000000 {
        return Err(failure(0, RejectCode::DenominatorUnderflowRisk));
    }
    let (layout, cast) = match spec.op {
        CoreOpKind::CausalGqaAttention {
            q_buf,
            k_buf,
            v_buf,
            out_buf,
            batch_dim,
            h_q_dim,
            gqa_group,
            seq_dim,
            head_dim,
            scale,
            causal: true,
            out_cast,
        } => {
            if !matches!(out_cast, None | Some(DType::BF16)) {
                return Err(failure(0, RejectCode::InvalidBufferSpec));
            }
            if !matches!(find_dim_bound(spec, head_dim), Some(b) if b.min == b.max && b.min == w.head_dim as u64) {
                return Err(failure(0, RejectCode::InvalidDimBound));
            }
            if gqa_group != w.gqa_group || !check_grid(
                launch,
                w.reverse_q_cta_z,
                seq_dim,
                h_q_dim,
                batch_dim,
                w.tile_q,
            ) {
                return Err(err);
            }
            (
                Layout {
                    q: q_buf,
                    k: k_buf,
                    v: v_buf,
                    out: out_buf,
                    seq: seq_dim,
                    tile_q: w.tile_q,
                    tile_kv: w.tile_kv,
                    dim: w.head_dim,
                    group: gqa_group,
                    stages: w.kv_ring.n_stages,
                    reversed: w.reverse_q_cta_z,
                    wg: w.uses_wgmma,
                    log: w.scale_in_log2_domain,
                    scale,
                    neg: w.neg_init_bits,
                    mask: w.causal_mask_neg_bits,
                },
                out_cast,
            )
        },
        _ => return Err(failure(0, RejectCode::SpecKindMismatch)),
    };
    let n = sequence(spec, layout.seq, w.tile_q, w.tile_kv)?;
    let output = buffer(spec, layout.out, true)?;
    let tol = match output.tolerance {
        Some(t) => t,
        None => return Err(failure(0, RejectCode::InvalidBufferSpec)),
    };
    let (envelope, l_min) = attention_bound(
        range(spec, layout.q)?,
        range(spec, layout.k)?,
        range(spec, layout.v)?,
        w.head_dim,
        n,
        layout.scale,
        tol,
        cast,
        profile,
    )?;
    assert(certified_attention_output(spec, envelope));
    // CTA coordinates and the loop IV remain symbolic. Enumerate only the finite block
    // lanes; every operand address is checked, including all ldmatrix supplier lanes.
    let mut slices = Vec::new();
    let prefix = run_lane(layout, 0, launch, prog, w, &mut slices)?;
    let mut tid = 128u32;
    while tid < launch.block[0]
        invariant
            0 < w.row_states.len() <= 16,
            env_wf(envelope),
            spec_denom_lower_bound_valid(*profile, l_min),
            certified_attention_output(spec, envelope),
        decreases launch.block[0] - tid,
    {
        if run_lane(layout, tid, launch, prog, w, &mut slices)? != prefix {
            return Err(failure(0, RejectCode::ReductionCoverageGap));
        }
        tid += 1;
    }
    Ok(
        AttnNumericsCert {
            envelope,
            denom_lower_bound: l_min,
            rows_verified: w.row_states.len() as u32,
        },
    )
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;
    use KernelInst::*;

    const fn pow(e: i64) -> CoreDy {
        CoreDy { m: 1, e }
    }

    fn profile() -> HwNumericProfile {
        hw_profile(TargetArch::Sm90a)
    }

    fn inputs() -> CoreValueRange {
        CoreValueRange {
            lo: CoreDy { m: -1, e: -1 },
            hi: half(),
        }
    }
    fn tolerance() -> CoreTolerance {
        CoreTolerance {
            abs_tol: CoreDy { m: 838_860, e: -24 },
            rel_tol: core_dy_zero(),
            scale_by_magnitude: false,
        }
    }

    #[test]
    fn flagship_attention_envelope_bounds_rounded_output() {
        let r = inputs();
        let scale = CoreDy {
            m: 6_369_051_672_525_772,
            e: -56,
        };
        let certify = |n, tol, a: &HwNumericProfile| {
            certify_attention_error_envelope(r, r, r, 128, n, scale, tol, Some(DType::BF16), a)
        };
        for n in [128, 16384] {
            let e = certify(n, tolerance(), &profile()).unwrap();
            assert!(e.max_abs_err.m > 0 && dy_le(e.max_abs_err, tolerance().abs_tol));
        }
        let rejection = certify(
            16384,
            CoreTolerance {
                abs_tol: pow(-20),
                ..tolerance()
            },
            &profile(),
        )
        .unwrap_err();
        assert_eq!(rejection.code, RejectCode::ErrorExceedsTolerance);
        assert_eq!(rejection.verdict, RejectVerdict::Fail);
        assert_eq!(
            certify(
                16384,
                tolerance(),
                &HwNumericProfile {
                    ex2_approx_rel: pow(-1),
                    ..profile()
                }
            )
            .unwrap_err()
            .code,
            RejectCode::DenominatorUnderflowRisk
        );
        assert!(certify(0, tolerance(), &profile()).is_err());
    }

    #[test]
    fn bfly4_accepts_both_orders_and_requires_full_participation() {
        for (a, b) in [(1, 2), (2, 1)] {
            let init = ShflBfly4 {
                first: 0,
                complete: false,
            };
            let first = init.advance(a, u32::MAX, 31, 0).unwrap();
            assert!(first.advance(b, u32::MAX, 31, 0).unwrap().complete);
            assert!(first.advance(a, u32::MAX, 31, 0).is_none());
            assert!(first.advance(b, 15, 31, 0).is_none());
            assert!(first.advance(b, u32::MAX, 3, 0).is_none());
        }
    }

    fn f(id: u32) -> RegF32 {
        RegF32 { id }
    }
    fn r(id: u32) -> Reg32 {
        Reg32 { id }
    }
    fn rd(id: u32) -> Reg64 {
        Reg64 { id }
    }
    fn pred(id: u32) -> Pred {
        Pred { id }
    }
    fn reg(id: u32) -> U32Operand {
        U32Operand::Reg { reg: r(id) }
    }
    fn imm(val: u32) -> U32Operand {
        U32Operand::Imm { val }
    }
    fn src(id: u32) -> F32Operand {
        F32Operand::Reg { reg: f(id) }
    }
    fn bits(bits: u32) -> F32Operand {
        F32Operand::Bits { bits }
    }
    fn mov(id: u32, val: u32) -> KernelInst {
        MovU32 {
            dst_r: r(id),
            src_u32: imm(val),
        }
    }
    fn add(id: u32, a: u32, b: U32Operand) -> KernelInst {
        AddU32 {
            dst_r: r(id),
            lhs_r: r(a),
            rhs_u32: b,
        }
    }
    fn mul(id: u32, a: u32, b: F32Operand) -> KernelInst {
        MulF32 {
            dst_f: f(id),
            lhs_f: f(a),
            rhs_f32: b,
        }
    }
    fn inst(inst: KernelInst) -> KernelStmt {
        KernelStmt::Inst { site_id: 1, inst }
    }
    fn branch(id: u32, then_body: Vec<KernelStmt>, else_body: Vec<KernelStmt>) -> KernelStmt {
        KernelStmt::If {
            site_id: 2,
            cond: pred(id),
            then_body,
            else_body,
        }
    }

    const MASK: u32 = 0xe0ad78ec;
    const NEG: u32 = 0xf149f2ca;

    fn output_reg(index: u32) -> u32 {
        if index < 32 {
            4 + index
        } else {
            1100 + index - 32
        }
    }

    fn witness(log: bool) -> AttentionWitness {
        let row_states = (0..2)
            .map(|i| AttnRowStateWitness {
                row_in_warp: i,
                m_reg: f(i),
                l_reg: f(2 + i),
                o_regs: (0..32)
                    .map(|j| f(output_reg(j / 2 * 4 + i * 2 + j % 2)))
                    .collect(),
            })
            .collect();
        AttentionWitness {
            tile_q: 64,
            tile_kv: 64,
            head_dim: 128,
            gqa_group: 4,
            producer_wg: 0,
            consumer_wgs: vec![1],
            q_mb_region: 0,
            q_tx_bytes: 16384,
            q_slices: vec![],
            kv_ring: RingChannelWitness {
                full_mb_region: 1,
                empty_mb_region: 2,
                n_stages: 3,
                consumer_threads: 128,
                stage_tx_bytes: 32768,
                slices: vec![],
            },
            uses_wgmma: !log,
            reverse_q_cta_z: false,
            scale_in_log2_domain: log,
            causal_mask_neg_bits: MASK,
            neg_init_bits: NEG,
            row_states,
            epilogue_partition: TilePartitionWitness {
                out_buf_id: 3,
                axes: vec![],
            },
        }
    }

    fn contracts() -> (CoreOpSpec, CoreLaunch) {
        let spec = CoreOpSpec {
            op: CoreOpKind::CausalGqaAttention {
                q_buf: 0,
                k_buf: 1,
                v_buf: 2,
                out_buf: 3,
                batch_dim: 0,
                h_q_dim: 3,
                gqa_group: 4,
                seq_dim: 2,
                head_dim: 1,
                scale: CoreDy {
                    m: 6_369_051_672_525_772,
                    e: -56,
                },
                causal: true,
                out_cast: None,
            },
            dims: vec![
                CoreDimBound {
                    dim_id: 1,
                    min: 128,
                    max: 128,
                    multiple_of: 1,
                },
                CoreDimBound {
                    dim_id: 2,
                    min: 128,
                    max: 16384,
                    multiple_of: 128,
                },
            ],
            buffers: (0..4)
                .map(|buf_id| CoreBufferSpec {
                    buf_id,
                    dtype: DType::BF16,
                    dims: vec![],
                    writable: buf_id == 3,
                    value_range: (buf_id != 3).then_some(inputs()),
                    tolerance: (buf_id == 3).then_some(tolerance()),
                })
                .collect(),
            min_acc_dtype: DType::F32,
            require_finite: true,
        };
        let launch = CoreLaunch {
            entry_name: vec![],
            target_arch: TargetArch::Sm90a,
            block: [256, 1, 1],
            grid: [
                DimExpr::CdivConst {
                    dim_id: 2,
                    divisor: 64,
                },
                DimExpr::Dim { dim_id: 3 },
                DimExpr::Dim { dim_id: 0 },
            ],
            static_smem_bytes: 0,
            dynamic_smem_bytes: 114688,
            max_smem_limit: 131072,
            maxnreg: None,
            params: (0..5)
                .map(|param_id| CoreParamDecl {
                    param_id,
                    name: vec![],
                    kind: if param_id == 4 {
                        CoreParamKind::ScalarDim { dim_id: 2 }
                    } else {
                        CoreParamKind::TensorMap { map_id: param_id }
                    },
                })
                .collect(),
            tensor_maps: (0..4)
                .map(|map_id| CoreTensorMapDecl {
                    map_id,
                    buf_id: map_id,
                    box_dims: vec![64, if map_id == 3 { 32 } else { 64 }, 1, 1],
                    elem_strides: vec![1; 4],
                    swizzle: SwizzleKind::Xor128B,
                    oob_zero: false,
                })
                .collect(),
            shared_regions: vec![CoreSharedDecl {
                region_id: 0,
                name: b"shared".to_vec(),
                align_bytes: 1024,
                elem_bytes: 1,
                count: 0,
                is_extern: true,
                elem_kind: SharedElemKind::B8,
            }],
        };
        (spec, launch)
    }

    #[derive(Copy, Clone, Debug, PartialEq, Eq)]
    enum Change {
        None,
        Skip,
        Stale,
        Swap,
        Future,
        Guard,
        Denominator,
        Late,
        Shift,
        StaleDot,
        ExtraCarry,
        MissingCarry,
        MatrixRow,
        MatrixColumn,
        MatrixAddress,
        MatrixSwizzle,
        MissingMatrix,
        StoreRow,
        StoreColumn,
        StoreHead,
        StoreMap,
        MissingStore,
        DynamicHead,
        WrongHead,
        WrongStorage,
        ReferenceCast,
    }

    fn kv_loop(mut body: Vec<KernelInst>, change: Change) -> KernelStmt {
        body.extend([
            add(40, 21, imm(1)),
            SetpU32 {
                dst_p: pred(5),
                op: CmpOp::Eq,
                lhs_r: r(40),
                rhs_u32: imm(3),
            },
            XorB32 {
                dst_r: r(41),
                lhs_r: r(22),
                rhs_u32: imm(1),
            },
            SelpU32 {
                dst_r: r(22),
                a_u32: reg(41),
                b_u32: reg(22),
                pred: pred(5),
            },
            SelpU32 {
                dst_r: r(21),
                a_u32: imm(0),
                b_u32: reg(40),
                pred: pred(5),
            },
        ]);
        KernelStmt::WhileLtU32 {
            site_id: 3,
            iv: r(20),
            limit: r(10),
            step: if change == Change::Skip { 128 } else { 64 },
            cond_pred: pred(4),
            loop_state_u32: vec![r(21), r(22)],
            loop_state_f32: vec![],
            body: body.into_iter().map(inst).collect(),
        }
    }

    fn address() -> Vec<KernelInst> {
        vec![
            ShlB32 {
                dst_r: r(23),
                src_r: r(21),
                shift: 15,
            },
            add(24, 12, reg(23)),
            add(25, 24, imm(16384)),
            add(26, 24, imm(8192)),
            add(27, 25, imm(8192)),
        ]
    }
    fn load(id: u32, dst: u32, row: u32, head: u32) -> KernelInst {
        TmaLoadG2S {
            map_id: id,
            desc_rd: rd(id),
            dst_smem: r(dst),
            coords: vec![
                r(if matches!(dst, 13 | 26 | 27) { 14 } else { 0 }),
                r(row),
                r(head),
                r(6),
            ],
            mbar: MbarTarget::StaticRegion { region_id: 0 },
        }
    }
    fn descriptor(code: &mut Vec<KernelInst>, addr: u32, id: u32) {
        code.extend([
            ShrU32 {
                dst_r: r(100 + id),
                src_r: r(addr),
                shift: 4,
            },
            AndB32 {
                dst_r: r(110 + id),
                src_r: r(100 + id),
                mask: 0x3fff,
            },
            CvtU64U32 {
                dst_rd: rd(10 + id),
                src_r: r(110 + id),
            },
            OrB64Imm {
                dst_rd: rd(id),
                src_rd: rd(10 + id),
                imm64: 0x4000004000010000,
            },
        ]);
    }

    fn reduce_row(code: &mut Vec<KernelInst>, start: u32, row: u32, dst: u32, sum: bool) -> u32 {
        let join = |out, a, b| {
            if sum {
                AddF32 {
                    dst_f: f(out),
                    lhs_f: f(a),
                    rhs_f32: src(b),
                }
            } else {
                MaxF32 {
                    dst_f: f(out),
                    lhs_f: f(a),
                    rhs_f: f(b),
                }
            }
        };
        let mut a = start + 2 * row;
        for i in 1..16 {
            code.push(join(dst + i, a, start + 4 * (i / 2) + 2 * row + i % 2));
            a = dst + i;
        }
        for offset in if sum { [1, 2] } else { [2, 1] } {
            code.push(ShflSyncBflyF32 {
                dst_f: f(a + 1),
                src_f: f(a),
                offset,
                clamp: 31,
                membermask: u32::MAX,
            });
            code.push(join(a + 2, a, a + 1));
            a += 2;
        }
        a
    }

    fn warp_addresses(b: &mut Vec<KernelInst>) {
        let shr = |dst, shift| ShrU32 {
            dst_r: r(dst),
            src_r: r(30),
            shift,
        };
        let and = |dst, x, mask| AndB32 {
            dst_r: r(dst),
            src_r: r(x),
            mask,
        };
        let shl = |dst, x, shift| ShlB32 {
            dst_r: r(dst),
            src_r: r(x),
            shift,
        };
        let mad = |dst, x, n, y| MadLoU32 {
            dst_r: r(dst),
            a_r: r(x),
            b_u32: imm(n),
            c_r: r(y),
        };
        b.extend([
            and(220, 30, 7),
            and(221, 30, 15),
            shr(222, 4),
            shr(223, 3),
            and(224, 223, 1),
            shl(225, 222, 4),
            shl(226, 224, 4),
            mad(227, 222, 8, 220),
            mad(228, 33, 16, 221),
            mad(229, 228, 128, 225),
            mad(230, 227, 128, 226),
            mad(231, 221, 128, 225),
            shl(232, 220, 4),
            add(233, 11, reg(229)),
            add(234, 24, reg(230)),
            add(235, 25, reg(231)),
        ]);
    }

    fn load_quad(b: &mut Vec<KernelInst>, id: u32, base: u32, offset: u32) -> [Reg32; 4] {
        let dst_r4 = std::array::from_fn(|i| r(id + 2 + i as u32));
        b.extend([
            add(id, base, imm(offset)),
            XorB32 {
                dst_r: r(id + 1),
                lhs_r: r(id),
                rhs_u32: reg(232),
            },
            LdMatrixX4B16 {
                dst_r4,
                addr_r: r(id + 1),
                trans: base == 235,
            },
        ]);
        dst_r4
    }

    fn issue_warp(b: &mut Vec<KernelInst>, a: [Reg32; 4], sub: u32, values: bool, change: Change) {
        let mut frags = Vec::new();
        for pair in [0, 2, 1, 3] {
            let id = (if values { 600 } else { 350 }) + (4 * sub + pair) * 6;
            let (base, offset) = if values {
                (235, sub % 4 * 2048 + pair * 32 + sub / 4 * 8192)
            } else {
                (234, pair * 2048 + sub % 4 * 32 + sub / 4 * 8192)
            };
            frags.push((pair, load_quad(b, id, base, offset)));
        }
        for (pair, frag) in frags {
            for col in [0, 1] {
                let start =
                    (if values { output_reg(sub / 4 * 32) } else { 40 }) + pair * 8 + col * 4;
                let d = std::array::from_fn(|i| f(start + i as u32));
                let mut rhs = [frag[(2 * col) as usize], frag[(2 * col + 1) as usize]];
                if values && change == Change::Swap {
                    rhs.swap(0, 1);
                }
                if values && sub % 4 == 0 {
                    for j in 0..4 {
                        if change != Change::Late || start + j != 4 {
                            b.push(mul(start + j, start + j, src(280 + j / 2)));
                        }
                    }
                }
                b.push(MmaSyncBf16M16N8K16 {
                    d_f4: d,
                    a_r4: a,
                    b_r2: rhs,
                    c_f4: d,
                });
            }
        }
    }

    fn consumer(log: bool, change: Change) -> Vec<KernelStmt> {
        let mut init = vec![
            mov(20, 0),
            mov(21, 0),
            mov(22, u32::from(change == Change::Stale)),
            ReadSpecial {
                dst_r: r(30),
                reg: SpecialReg::LaneId,
            },
            ShrU32 {
                dst_r: r(31),
                src_r: r(30),
                shift: 2,
            },
            ShrU32 {
                dst_r: r(32),
                src_r: r(1),
                shift: 5,
            },
            AndB32 {
                dst_r: r(33),
                src_r: r(32),
                mask: 3,
            },
            add(34, 8, reg(31)),
            MadLoU32 {
                dst_r: r(35),
                a_r: r(33),
                b_u32: imm(16),
                c_r: r(34),
            },
            add(36, 35, imm(8)),
            AndB32 {
                dst_r: r(37),
                src_r: r(30),
                mask: 3,
            },
            ShlB32 {
                dst_r: r(38),
                src_r: r(37),
                shift: 1,
            },
        ];
        init.extend((0..36).chain(1100..1132).map(|i| MovF32 {
            dst_f: f(i),
            src_f32: bits(if i < 2 { NEG } else { 0 }),
        }));
        let mut b = address();
        if log {
            warp_addresses(&mut b);
        } else {
            descriptor(&mut init, 11, 3);
            descriptor(&mut b, 24, 4);
            descriptor(&mut b, 25, 5);
        }
        let zeros = if log && change == Change::StaleDot {
            &mut init
        } else {
            &mut b
        };
        zeros.extend((40..72).map(|i| MovF32 {
            dst_f: f(i),
            src_f32: bits(0),
        }));
        for s in 0..8 {
            if log {
                let a = load_quad(&mut b, 300 + s * 6, 233, 32 * (s % 4) + s / 4 * 8192);
                issue_warp(&mut b, a, s, false, change);
                continue;
            }
            for d in 0..2 {
                b.push(AddU64Imm {
                    dst_rd: rd(20 + s * 2 + d),
                    lhs_rd: rd(3 + d),
                    imm64: u64::from(s % 4 * 2 + s / 4 * 512),
                });
            }
            b.push(WgmmaMmaAsyncSsBf16 {
                d_regs: (40..72).map(f).collect(),
                desc_a: rd(20 + s * 2),
                desc_b: rd(21 + s * 2),
                n_dim: 64,
                scale_d: s != 0 || change == Change::StaleDot,
                trans_a: false,
                trans_b: false,
            });
        }
        b.push(add(39, 20, reg(38)));
        b.push(MovF32 {
            dst_f: f(73),
            src_f32: bits(MASK),
        });
        let mut mask = Vec::new();
        for i in 0..32 {
            b.push(mul(
                if log { 120 + i } else { 80 + i },
                40 + i,
                bits(if log { 0x3e0293ee } else { 0x3db504f4 }),
            ));
            let block = if log { &mut mask } else { &mut b };
            block.push(add(130 + i, 39, imm(i / 4 * 8 + i % 2)));
            let (q, k) = (35 + i % 4 / 2, 130 + i);
            let (a, op, c) = if log {
                (
                    q,
                    if change == Change::Future {
                        CmpOp::Gt
                    } else {
                        CmpOp::Ge
                    },
                    k,
                )
            } else {
                (
                    k,
                    if change == Change::Future {
                        CmpOp::Ge
                    } else {
                        CmpOp::Gt
                    },
                    q,
                )
            };
            block.push(SetpU32 {
                dst_p: pred(3),
                op,
                lhs_r: r(a),
                rhs_u32: reg(c),
            });
            let (first, second) = if log {
                (src(120 + i), 73)
            } else {
                (bits(MASK), 80 + i)
            };
            block.push(SelpF32 {
                dst_f: f(if log { 80 + i } else { 120 + i }),
                a_f32: first,
                b_f: f(second),
                pred: pred(3),
            });
            if log {
                block.push(MovF32 {
                    dst_f: f(120 + i),
                    src_f32: src(80 + i),
                });
            }
        }
        if log {
            b.push(SetpU32 {
                dst_p: pred(2),
                op: if change == Change::Guard {
                    CmpOp::Gt
                } else {
                    CmpOp::Ge
                },
                lhs_r: r(20),
                rhs_u32: reg(8),
            });
        }
        let mask_index = b.len();
        for row in 0..2 {
            let m = reduce_row(&mut b, 120, row, 160 + row * 20, false);
            b.push(MaxF32 {
                dst_f: f(200 + row),
                lhs_f: f(row),
                rhs_f: f(m),
            });
            for i in 0..17 {
                let slot = i / 2 * 4 + row * 2 + i % 2;
                let score = if i == 16 { row } else { 120 + slot };
                let w = if i == 16 { 280 + row } else { 240 + slot };
                b.push(SubF32 {
                    dst_f: f(400 + w),
                    lhs_f: f(score),
                    rhs_f: f(if change == Change::Shift {
                        73
                    } else {
                        200 + row
                    }),
                });
                if !log {
                    b.push(mul(800 + w, 400 + w, bits(0x3fb8aa3b)));
                }
                b.push(Ex2ApproxF32 {
                    dst_f: f(w),
                    src_f: f(if log { 400 + w } else { 800 + w }),
                    ftz: true,
                });
            }
            let s = reduce_row(&mut b, 240, row, 290 + row * 20, true);
            b.push(FmaRnF32 {
                dst_f: f(2 + row),
                a_f: f(2 + row),
                b_f: f(280 + row),
                c_f: f(s),
            });
        }
        for j in (0..64).rev() {
            if !log && (j != 0 || change != Change::Late) {
                b.push(mul(output_reg(j), output_reg(j), src(280 + j % 4 / 2)));
            }
        }
        for s in 0..4 {
            let mut a = std::array::from_fn(|i| r(180 + s * 4 + i as u32));
            for (i, &dst_r) in a.iter().enumerate() {
                let x = 240 + s * 8 + i as u32 * 2;
                b.push(CvtRnBf16x2F32 {
                    dst_r,
                    hi_f: f(x + 1),
                    lo_f: f(x),
                });
            }
            if log {
                issue_warp(&mut b, a, s, true, change);
                issue_warp(&mut b, a, s + 4, true, change);
                continue;
            }
            if change == Change::Swap {
                a.swap(0, 1);
            }
            for half in 0..2 {
                let desc = rd(40 + s * 2 + half);
                b.push(AddU64Imm {
                    dst_rd: desc,
                    lhs_rd: rd(5),
                    imm64: u64::from(s) * 128 + u64::from(half) * 512,
                });
                b.push(WgmmaMmaAsyncRsBf16 {
                    d_regs: (0..32).map(|j| f(output_reg(half * 32 + j))).collect(),
                    a_r4: a,
                    desc_b: desc,
                    n_dim: 64,
                    scale_d: true,
                    trans_b: true,
                });
            }
            if change == Change::Late && s == 0 {
                b.push(mul(4, 4, src(280)));
            }
        }
        for j in 0..2 {
            b.push(MovF32 {
                dst_f: f(j),
                src_f32: src(200 + j),
            });
        }
        let mut body: Vec<_> = init.into_iter().map(inst).collect();
        let mut kv = kv_loop(b, change);
        if let KernelStmt::WhileLtU32 { loop_state_f32, .. } = &mut kv {
            loop_state_f32.extend((0..36).chain(1100..1132).map(f));
            if change == Change::ExtraCarry {
                loop_state_f32.push(f(40));
            }
            if change == Change::MissingCarry {
                loop_state_f32.pop();
            }
        }
        if let (true, KernelStmt::WhileLtU32 { body, .. }) = (log, &mut kv) {
            body.insert(
                mask_index,
                branch(2, mask.into_iter().map(inst).collect(), vec![]),
            );
        }
        body.push(kv);
        for j in 0..2 {
            body.push(inst(RcpApproxFtzF32 {
                dst_f: f(350 + j),
                src_f: f(if change == Change::Denominator {
                    3
                } else {
                    2 + j
                }),
            }));
        }
        for j in 0..64 {
            body.push(inst(mul(360 + j, output_reg(j), src(350 + j % 4 / 2))));
        }
        for j in 0..32 {
            body.push(inst(CvtRnBf16x2F32 {
                dst_r: r(800 + j),
                hi_f: f(361 + 2 * j),
                lo_f: f(360 + 2 * j),
            }));
        }
        body.extend([
            inst(AndB32 {
                dst_r: r(860),
                src_r: r(30),
                mask: 15,
            }),
            inst(MadLoU32 {
                dst_r: r(861),
                a_r: r(33),
                b_u32: imm(16),
                c_r: r(860),
            }),
            inst(ShrU32 {
                dst_r: r(862),
                src_r: r(30),
                shift: 4,
            }),
            inst(ShlB32 {
                dst_r: r(863),
                src_r: r(862),
                shift: 4,
            }),
            inst(MadLoU32 {
                dst_r: r(864),
                a_r: r(861),
                b_u32: imm(128),
                c_r: r(863),
            }),
            inst(add(865, 11, reg(864))),
            inst(AndB32 {
                dst_r: r(866),
                src_r: r(861),
                mask: 7,
            }),
            inst(ShlB32 {
                dst_r: r(867),
                src_r: r(866),
                shift: 4,
            }),
        ]);
        for strip in 0..8 {
            let col = if change == Change::MatrixAddress {
                strip ^ 1
            } else {
                strip
            };
            let mut vals = [0, 1, 2, 3].map(|i| r(800 + strip * 4 + i));
            if change == Change::MatrixRow {
                vals.swap(0, 1);
            }
            if change == Change::MatrixColumn {
                vals.swap(0, 2);
            }
            if change == Change::MissingMatrix && strip == 7 {
                continue;
            }
            body.extend([
                inst(add(840 + strip, 865, imm(col / 4 * 8192 + col % 4 * 32))),
                inst(XorB32 {
                    dst_r: r(850 + strip),
                    lhs_r: r(840 + strip),
                    rhs_u32: if change == Change::MatrixSwizzle {
                        imm(0)
                    } else {
                        reg(867)
                    },
                }),
                inst(StMatrixX4B16 {
                    addr_r: r(850 + strip),
                    vals_r4: vals,
                    trans: false,
                }),
            ]);
        }
        body
    }

    fn check(log: bool, change: Change) -> Check<AttnNumericsCert> {
        let (mut spec, mut launch) = contracts();
        match change {
            Change::DynamicHead => spec.dims[0].min = 64,
            Change::WrongHead => {
                spec.dims[0].min = 64;
                spec.dims[0].max = 64;
            }
            Change::WrongStorage => spec.buffers[3].dtype = DType::F32,
            Change::ReferenceCast => {
                if let CoreOpKind::CausalGqaAttention { out_cast, .. } = &mut spec.op {
                    *out_cast = Some(DType::BF16);
                }
            }
            _ => {}
        }
        let mut hw = profile();
        if log {
            launch.target_arch = TargetArch::Sm120a;
            hw.target_arch = TargetArch::Sm120a;
        }
        let mut body: Vec<_> = vec![
            mov(0, 0),
            ReadSpecial {
                dst_r: r(1),
                reg: SpecialReg::TidX,
            },
            ShrU32 {
                dst_r: r(2),
                src_r: r(1),
                shift: 7,
            },
            ReadSpecial {
                dst_r: r(3),
                reg: SpecialReg::CtaIdX,
            },
            ReadSpecial {
                dst_r: r(4),
                reg: SpecialReg::CtaIdY,
            },
            ShrU32 {
                dst_r: r(5),
                src_r: r(4),
                shift: 2,
            },
            ReadSpecial {
                dst_r: r(6),
                reg: SpecialReg::CtaIdZ,
            },
            LoadParamU32 {
                dst_r: r(7),
                param_id: 4,
            },
            ShlB32 {
                dst_r: r(8),
                src_r: r(3),
                shift: 6,
            },
            add(9, 8, imm(64)),
            MinU32 {
                dst_r: r(10),
                lhs_r: r(7),
                rhs_r: r(9),
            },
            SmemBase {
                dst_r: r(11),
                region_id: 0,
            },
            add(12, 11, imm(16384)),
            add(13, 11, imm(8192)),
            mov(14, 64),
            add(15, 8, imm(32)),
            SetpU32 {
                dst_p: pred(0),
                op: CmpOp::Eq,
                lhs_r: r(1),
                rhs_u32: imm(0),
            },
            SetpU32 {
                dst_p: pred(1),
                op: CmpOp::Eq,
                lhs_r: r(2),
                rhs_u32: imm(0),
            },
        ]
        .into_iter()
        .map(inst)
        .collect();
        body.extend((0..4).map(|id| {
            inst(LoadParamTensorMap {
                dst_rd: rd(if id == 3 { 50 } else { id }),
                param_id: id,
            })
        }));
        body.push(branch(
            0,
            vec![inst(load(0, 11, 8, 4)), inst(load(0, 13, 8, 4))],
            vec![],
        ));
        let mut p = address();
        p.extend([
            load(1, 24, 20, 5),
            load(1, 26, 20, 5),
            load(2, 25, 20, 5),
            load(2, 27, 20, 5),
        ]);
        let mut producer = kv_loop(p, change);
        if let KernelStmt::WhileLtU32 { body, .. } = &mut producer {
            let loads = body.drain(5..9).collect();
            body.insert(5, branch(0, loads, vec![]));
        }
        body.push(branch(
            1,
            vec![
                inst(mov(20, 0)),
                inst(mov(21, 0)),
                inst(mov(22, 1)),
                producer,
            ],
            consumer(log, change),
        ));
        body.extend([inst(BarSync), inst(FenceProxyAsyncSharedCta)]);
        let mut stores = Vec::new();
        for tile in 0..4 {
            if change == Change::MissingStore && tile == 3 {
                continue;
            }
            let col = (tile / 2) ^ u32::from(change == Change::StoreColumn);
            let row = (tile % 2) ^ u32::from(change == Change::StoreRow);
            stores.extend([
                inst(add(16 + tile, 11, imm(4096 * tile))),
                inst(TmaStoreS2G {
                    map_id: if change == Change::StoreMap { 0 } else { 3 },
                    desc_rd: rd(50),
                    src_smem: r(16 + tile),
                    coords: vec![
                        r(if col == 0 { 0 } else { 14 }),
                        r(if row == 0 { 8 } else { 15 }),
                        r(if change == Change::StoreHead { 5 } else { 4 }),
                        r(6),
                    ],
                }),
            ]);
        }
        stores.extend([
            inst(BulkCommitGroup),
            inst(BulkWaitGroup {
                max_pending: 0,
                read_only: false,
            }),
        ]);
        body.push(branch(0, stores, vec![]));
        let prog = KernelProgram {
            reg_p_count: 6,
            reg_h_count: 0,
            reg_r_count: 870,
            reg_rd_count: 51,
            reg_f_count: 1132,
            body,
        };
        check_attention_and_numerics(&spec, &launch, &hw, &prog, &witness(log))
    }

    #[test]
    fn causal_attention_accepts_both_scale_and_mask_forms() {
        for log in [false, true] {
            let cert = check(log, Change::None).unwrap();
            assert_eq!(cert.rows_verified, 2);
            let a = profile();
            let loss = dy_add_up(a.ex2_approx_rel, a.ex2_approx_abs).unwrap();
            assert_eq!(
                cert.denom_lower_bound,
                dy_sub_down(core_dy_one(), loss).unwrap()
            );
            assert!(dy_lt(half(), cert.denom_lower_bound));
        }
    }

    fn assert_failure(log: bool, change: Change, code: RejectCode) {
        let rejection = check(log, change).unwrap_err();
        assert_eq!(rejection.verdict, RejectVerdict::Fail, "{change:?}");
        assert_eq!(rejection.code, code, "{change:?}");
    }

    #[test]
    fn head_dim_id_resolves_to_fixed_extent_and_storage_always_rounds() {
        let stored = check(true, Change::None).unwrap().envelope;
        let rounded = check(true, Change::ReferenceCast).unwrap().envelope;
        let a = profile();
        assert_eq!(
            against_rounded_spec(stored, a.bf16_cast_rel, a.bf16_cast_abs),
            Some(rounded)
        );
        assert!(dy_lt(stored.max_abs_err, rounded.max_abs_err));
        let uncast = coupled_error(
            16384,
            core_dy_zero(),
            inputs(),
            denominator_lower_bound(&a).unwrap(),
            &a,
        )
        .unwrap();
        let cast = output_error(
            inputs(),
            16384,
            core_dy_zero(),
            denominator_lower_bound(&a).unwrap(),
            None,
            &a,
        )
        .unwrap();
        assert_eq!(
            Some(cast),
            compose_local_error(uncast, a.bf16_cast_rel, a.bf16_cast_abs)
        );
        assert!(dy_lt(uncast.max_abs_err, cast.max_abs_err));
        for change in [Change::DynamicHead, Change::WrongHead] {
            assert_failure(true, change, RejectCode::InvalidDimBound);
        }
        assert_failure(true, Change::WrongStorage, RejectCode::InvalidBufferSpec);
    }

    #[test]
    fn matrix_store_preserves_pair_order_swizzle_and_complete_coverage() {
        for log in [true, false] {
            for change in [
                Change::MatrixRow,
                Change::MatrixColumn,
                Change::MatrixAddress,
                Change::MatrixSwizzle,
                Change::MissingMatrix,
            ] {
                assert_failure(log, change, RejectCode::OutputValueMismatch);
            }
        }
    }

    #[test]
    fn tma_store_coordinates_must_match_normalized_matrix_tiles() {
        for log in [true, false] {
            for change in [
                Change::StoreRow,
                Change::StoreColumn,
                Change::StoreHead,
                Change::StoreMap,
                Change::MissingStore,
            ] {
                assert_failure(log, change, RejectCode::OutputValueMismatch);
            }
        }
    }

    #[test]
    fn qk_requires_iteration_fresh_zero_or_discard_and_exact_loop_state() {
        for log in [true, false] {
            for change in [Change::StaleDot, Change::ExtraCarry, Change::MissingCarry] {
                assert_failure(log, change, RejectCode::ReductionCoverageGap);
            }
        }
    }

    #[test]
    fn denominator_lower_bound_uses_both_sfu_errors() {
        for rel in [pow(-19), pow(-21)] {
            for abs in [pow(-82), pow(-125)] {
                let a = HwNumericProfile {
                    ex2_approx_rel: rel,
                    ex2_approx_abs: abs,
                    ..profile()
                };
                let expected = dy_sub_down(core_dy_one(), dy_add_up(rel, abs).unwrap()).unwrap();
                assert_eq!(denominator_lower_bound(&a), Some(expected));
            }
        }
        let a = HwNumericProfile {
            ex2_approx_rel: core_dy_one(),
            ..profile()
        };
        assert_eq!(denominator_lower_bound(&a), None);
    }

    #[test]
    fn bf16_subnormal_anchor_tracks_operand_range() {
        let a = profile();
        let point = |x| CoreValueRange { lo: x, hi: x };
        let zero = point(core_dy_zero());
        let normal = point(half());
        let tiny = point(pow(-133));
        assert_eq!(bf16_step_abs(zero, tiny, &a), Some(a.mma_bf16_step_abs));
        assert_eq!(bf16_step_abs(normal, normal, &a), Some(a.mma_bf16_step_abs));
        let extra = dy_add_up(
            a.mma_bf16_step_abs,
            dy_mul_up(a.mma_bf16_step_rel, pow(-127)).unwrap(),
        )
        .unwrap();
        assert_eq!(bf16_step_abs(tiny, normal, &a), Some(extra));
        assert_eq!(bf16_step_abs(normal, inputs(), &a), Some(extra));
        let p = CoreValueRange {
            lo: core_dy_zero(),
            hi: core_dy_one(),
        };
        assert!(dy_lt(extra, bf16_step_abs(p, tiny, &a).unwrap()));
    }

    #[test]
    fn narrow_swizzle_uses_physical_128_byte_atoms() {
        for (pitch, mask) in [(32, 1), (64, 3), (128, 7)] {
            for atom in 0..16 {
                for row in 0..128 / pitch {
                    let addr = atom * 128 + row * pitch;
                    assert_eq!(swizzled_byte(addr, mask), addr ^ ((atom & mask) * 16));
                }
            }
        }
    }

    #[test]
    fn skip_kv_tiles_and_stale_stage_are_rejected() {
        for log in [true, false] {
            assert_failure(log, Change::Skip, RejectCode::LoopStepMismatch);
            assert_failure(log, Change::Stale, RejectCode::MbarrierParityMismatch);
        }
    }

    #[test]
    fn swap_pv_fragment_is_rejected() {
        for log in [false, true] {
            assert_failure(log, Change::Swap, RejectCode::AttentionWeightValueMismatch);
        }
    }

    #[test]
    fn unmask_future_is_rejected_in_both_forms() {
        assert_failure(true, Change::Guard, RejectCode::CausalMaskMismatch);
        for log in [false, true] {
            assert_failure(log, Change::Future, RejectCode::CausalMaskMismatch);
        }
    }

    #[test]
    fn wrong_denominator_is_rejected() {
        for log in [false, true] {
            assert_failure(
                log,
                Change::Denominator,
                RejectCode::AttentionWrongDenominator,
            );
        }
    }

    #[test]
    fn late_rescale_is_rejected() {
        for log in [false, true] {
            assert_failure(log, Change::Late, RejectCode::AttentionLateRescale);
        }
    }

    #[test]
    fn arbitrary_origin_underflow_is_rejected() {
        assert_failure(false, Change::Shift, RejectCode::DenominatorUnderflowRisk);
    }
}
