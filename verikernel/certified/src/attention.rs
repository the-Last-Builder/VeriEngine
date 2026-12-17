//! Conditional reduction, masking and denominator lemmas, not a PTX execution or error bound.
#[cfg(verus_only)]
use crate::lifting::lemma_online_softmax_step_sound;
use crate::numerics::*;
use crate::profile::hw_profile;
#[cfg(verus_only)]
use verikernel_hardware_numerics::spec_hw_profile;
use verikernel_hardware_numerics::HwNumericProfile;
use verikernel_spec_model::TargetArch;
use vstd::prelude::*;

verus! {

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

/// This bound applies only to rows satisfying `grounded_machine_row` for the target.
pub fn denominator_lower_bound(arch: TargetArch) -> (res: Option<CoreDy>)
    ensures
        res is Some ==> spec_denom_lower_bound_valid(spec_hw_profile(arch), res->Some_0),
{
    let a = &hw_profile(arch);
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

} // verus!
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn denominator_margin_uses_the_target_exponential_error() {
        for target in [
            TargetArch::Sm90,
            TargetArch::Sm90a,
            TargetArch::Sm120,
            TargetArch::Sm120a,
        ] {
            let profile = hw_profile(target);
            let d = denominator_lower_bound(target).unwrap();
            assert!(dy_lt(core_dy_zero(), d));
            assert!(dy_lt(d, core_dy_one()));
            let loss = dy_add_up(profile.ex2_approx_abs, profile.ex2_approx_rel).unwrap();
            assert!(dy_le(d, dy_sub_down(core_dy_one(), loss).unwrap()));
        }
    }
}
