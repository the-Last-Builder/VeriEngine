//! Zero-TCB Verus-verified algebraic pre-discharger and writer-pruner for certified
//! `verikernel-core` `ArithObligation`s.
//!
//! Discharges unconditional interval/modular/swizzle-envelope obligations directly in Rust before
//! dual-SMT (`Z3 ∧ CVC5`) emission, eliminating quadratic `O(N^2)` pairwise disjointness and
//! `SharedReadInitialized` writer blowup on large multi-warpgroup kernels with zero TCB expansion.
#[cfg(verus_only)]
use crate::ir::shared_write_spec_eq;
use crate::ir::{ArithObligation, LinearExpr, LinearTerm, SharedWriteSpec, SwizzleKind};
#[cfg(verus_only)]
use crate::lifting::{eval_linear_expr, eval_linear_terms};
use crate::linear::{
    checked_exact_div_i64, expr_div_exact_checked, expr_interval_bounds, expr_sub_checked,
    VarIntervalBound,
};
#[cfg(verus_only)]
use crate::linear::{lemma_eval_linear_terms_push, vars_within_bounds};
#[cfg(verus_only)]
use crate::swizzle::{
    lemma_horner_step_disjoint, lemma_xor1_bijective, lemma_xor2_bijective, lemma_xor3_bijective,
    xor1, xor2, xor3,
};
#[cfg(verus_only)]
use vstd::arithmetic::div_mod::{
    lemma_fundamental_div_mod, lemma_mod_bound, lemma_mod_multiples_basic,
};
#[cfg(verus_only)]
use vstd::arithmetic::mul::{
    lemma_mul_inequality, lemma_mul_is_associative, lemma_mul_is_commutative,
    lemma_mul_is_distributive_add, lemma_mul_is_distributive_add_other_way,
};
use vstd::prelude::*;

verus! {

/// Every variable interval bound `[lo, hi]` in `var_bounds` is non-empty (`lo <= hi`).
pub open spec fn spec_var_bounds_valid(var_bounds: Seq<VarIntervalBound>) -> bool {
    forall|i: int| 0 <= i < var_bounds.len() ==> (#[trigger] var_bounds[i]).lo <= var_bounds[i].hi
}

/// Half-open integer spans `[a_start, a_start + w_a)` and `[b_start, b_start + w_b)` do not overlap.
pub open spec fn spec_spans_disjoint(a_start: int, w_a: int, b_start: int, w_b: int) -> bool {
    a_start + w_a <= b_start || b_start + w_b <= a_start
}

/// Exact physical shared-memory byte offset under `swizzle` for logical offset `base >= 0`
/// and row index `row` (matching `smt::build_xor_swizzle_decomp`).
pub open spec fn spec_swizzle_phys_offset(base: int, swizzle: SwizzleKind, row: int) -> int {
    match swizzle {
        SwizzleKind::Linear => base,
        SwizzleKind::Xor32B => {
            let q = base / 32;
            let c = (base % 32) / 16;
            let rem = base % 16;
            32 * q + 16 * xor1(c, row % 2) + rem
        },
        SwizzleKind::Xor64B => {
            let q = base / 64;
            let c = (base % 64) / 16;
            let rem = base % 16;
            64 * q + 16 * xor2(c, row % 4) + rem
        },
        SwizzleKind::Xor128B => {
            let q = base / 128;
            let c = (base % 128) / 16;
            let rem = base % 16;
            128 * q + 16 * xor3(c, row % 8) + rem
        },
        SwizzleKind::Pad16B => base,
    }
}

/// Looks up the first matching region size limit in `region_limits` for `region_id`.
pub open spec fn spec_region_limit(region_limits: Seq<(u32, u32)>, region_id: u32) -> Option<u32>
    decreases region_limits.len(),
{
    if region_limits.len() == 0 {
        None
    } else if region_limits[0].0 == region_id {
        Some(region_limits[0].1)
    } else {
        spec_region_limit(region_limits.subrange(1, region_limits.len() as int), region_id)
    }
}

/// Axis `d` has universally disjoint linear spans across all `env1, env2` in `var_bounds`.
pub open spec fn spec_axis_spans_disjoint(
    coords: Seq<LinearExpr>,
    box_dims: Seq<u32>,
    other_coords: Seq<LinearExpr>,
    other_box_dims: Seq<u32>,
    var_bounds: Seq<VarIntervalBound>,
    d: int,
) -> bool {
    forall|env1: spec_fn(u32) -> int, env2: spec_fn(u32) -> int|
        vars_within_bounds(env1, var_bounds) && vars_within_bounds(env2, var_bounds)
            ==> spec_spans_disjoint(
            #[trigger] eval_linear_expr(coords[d], env1),
            box_dims[d] as int,
            #[trigger] eval_linear_expr(other_coords[d], env2),
            other_box_dims[d] as int,
        )
}

/// Universal physical byte-span disjointness across all independent valuations `env1, env2` in
/// `var_bounds` and all swizzle row indices `row1, row2`.
#[verifier::opaque]
pub open spec fn spec_phys_spans_disjoint_any_env(
    off_a: LinearExpr,
    w_a: u32,
    sw_a: SwizzleKind,
    off_b: LinearExpr,
    w_b: u32,
    sw_b: SwizzleKind,
    var_bounds: Seq<VarIntervalBound>,
) -> bool {
    w_a >= 1 && w_b >= 1 && !matches!(sw_a, SwizzleKind::Pad16B)
        && !matches!(sw_b, SwizzleKind::Pad16B) && (forall|
        env1: spec_fn(u32) -> int,
        env2: spec_fn(u32) -> int,
        row1: int,
        row2: int,
    |
        vars_within_bounds(env1, var_bounds) && vars_within_bounds(env2, var_bounds)
            ==> spec_spans_disjoint(
            #[trigger] spec_swizzle_phys_offset(eval_linear_expr(off_a, env1), sw_a, row1),
            w_a as int,
            #[trigger] spec_swizzle_phys_offset(eval_linear_expr(off_b, env2), sw_b, row2),
            w_b as int,
        ))
}

/// Unfolds `spec_phys_spans_disjoint_any_env` into its pointwise physical byte disjointness
/// guarantee for any pair of valuations `(env1, env2)` and rows `(row1, row2)`.
pub proof fn lemma_phys_spans_disjoint_sound(
    off_a: LinearExpr,
    w_a: u32,
    sw_a: SwizzleKind,
    off_b: LinearExpr,
    w_b: u32,
    sw_b: SwizzleKind,
    var_bounds: Seq<VarIntervalBound>,
    env1: spec_fn(u32) -> int,
    env2: spec_fn(u32) -> int,
    row1: int,
    row2: int,
)
    requires
        spec_phys_spans_disjoint_any_env(off_a, w_a, sw_a, off_b, w_b, sw_b, var_bounds),
        vars_within_bounds(env1, var_bounds),
        vars_within_bounds(env2, var_bounds),
    ensures
        w_a >= 1,
        w_b >= 1,
        !matches!(sw_a, SwizzleKind::Pad16B),
        !matches!(sw_b, SwizzleKind::Pad16B),
        spec_spans_disjoint(
            spec_swizzle_phys_offset(eval_linear_expr(off_a, env1), sw_a, row1),
            w_a as int,
            spec_swizzle_phys_offset(eval_linear_expr(off_b, env2), sw_b, row2),
            w_b as int,
        ),
{
    reveal(spec_phys_spans_disjoint_any_env);
}

/// Soundness specification for obligations discharged directly by `fast_is_proved`.
pub open spec fn spec_fast_obligation_sound(
    ob: ArithObligation,
    var_bounds: Seq<VarIntervalBound>,
    region_limits: Seq<(u32, u32)>,
) -> bool {
    match ob {
        ArithObligation::SharedInBounds {
            region_id,
            byte_offset,
            width_bytes,
            smem_limit,
            ..
        } => match spec_region_limit(region_limits, region_id) {
            Some(reg_lim) => {
                let lim = if reg_lim < smem_limit {
                    reg_lim
                } else {
                    smem_limit
                };
                forall|env: spec_fn(u32) -> int|
                    vars_within_bounds(env, var_bounds) ==> 0 <= #[trigger] eval_linear_expr(
                        byte_offset,
                        env,
                    ) && eval_linear_expr(byte_offset, env) + (width_bytes as int) <= (lim as int)
            },
            None => false,
        },
        ArithObligation::TmaAligned { expr, align_bytes, .. } => align_bytes >= 1 && (forall|
            env: spec_fn(u32) -> int,
        |
            vars_within_bounds(env, var_bounds) ==> 0 <= #[trigger] eval_linear_expr(expr, env)
                && eval_linear_expr(expr, env) % (align_bytes as int) == 0),
        ArithObligation::GlobalInBounds { dims, coords, box_dims, elem_strides, .. } => {
            dims@.len() >= 1 && coords@.len() == dims@.len() && box_dims@.len() == dims@.len()
                && elem_strides@.len() == dims@.len() && (forall|a: int|
                0 <= a < dims@.len() ==> box_dims@[a] >= 1 && elem_strides@[a] >= 1 && (forall|
                    env: spec_fn(u32) -> int,
                |
                    vars_within_bounds(env, var_bounds) ==> 0 <= #[trigger] eval_linear_expr(
                        coords@[a],
                        env,
                    ) && eval_linear_expr(coords@[a], env) + (((box_dims@[a] as int) - 1) / (
                    elem_strides@[a] as int)) * (elem_strides@[a] as int) < eval_linear_expr(
                        dims@[a],
                        env,
                    )))
        },
        ArithObligation::GlobalAccessDisjoint {
            dims,
            coords,
            box_dims,
            elem_strides,
            other_coords,
            other_box_dims,
            other_elem_strides,
            broadcast_rank_axis,
            other_broadcast_rank_axis,
            ..
        } => {
            let eff_axes: int = if broadcast_rank_axis || other_broadcast_rank_axis {
                dims@.len() - 1
            } else {
                dims@.len() as int
            };
            dims@.len() >= 1 && coords@.len() == dims@.len() && box_dims@.len() == dims@.len()
                && elem_strides@.len() == dims@.len() && other_coords@.len() == dims@.len()
                && other_box_dims@.len() == dims@.len() && other_elem_strides@.len() == dims@.len()
                && (forall|d: int|
                0 <= d < dims@.len() ==> box_dims@[d] >= 1 && elem_strides@[d] >= 1
                    && other_box_dims@[d] >= 1 && other_elem_strides@[d] >= 1) && (exists|d: int|
                0 <= d < eff_axes && #[trigger] spec_axis_spans_disjoint(
                    coords@,
                    box_dims@,
                    other_coords@,
                    other_box_dims@,
                    var_bounds,
                    d,
                ))
        },
        ArithObligation::SharedAccessDisjoint {
            byte_offset,
            width_bytes,
            swizzle,
            other_byte_offset,
            other_width_bytes,
            other_swizzle,
            is_cluster,
            ..
        } => {
            !is_cluster && spec_phys_spans_disjoint_any_env(
                byte_offset,
                width_bytes,
                swizzle,
                other_byte_offset,
                other_width_bytes,
                other_swizzle,
                var_bounds,
            )
        },
        _ => false,
    }
}

/// Verifies that every interval `[lo, hi]` in `var_bounds` is non-empty (`lo <= hi`).
pub fn var_bounds_valid(var_bounds: &Vec<VarIntervalBound>) -> (res: bool)
    ensures
        res == spec_var_bounds_valid(var_bounds@),
{
    let mut i: usize = 0;
    while i < var_bounds.len()
        invariant
            0 <= i <= var_bounds@.len(),
            forall|k: int| 0 <= k < i ==> (#[trigger] var_bounds@[k]).lo <= var_bounds@[k].hi,
        decreases var_bounds@.len() - i,
    {
        if var_bounds[i].lo > var_bounds[i].hi {
            return false;
        }
        i = i + 1;
    }
    true
}

fn lookup_region_limit(region_limits: &Vec<(u32, u32)>, region_id: u32) -> (res: Option<u32>)
    ensures
        res == spec_region_limit(region_limits@, region_id),
{
    let mut i: usize = 0;
    proof {
        assert(region_limits@.subrange(0, region_limits@.len() as int) =~= region_limits@);
    }
    while i < region_limits.len()
        invariant
            0 <= i <= region_limits@.len(),
            spec_region_limit(region_limits@, region_id) == spec_region_limit(
                region_limits@.subrange(i as int, region_limits@.len() as int),
                region_id,
            ),
        decreases region_limits@.len() - i,
    {
        let ghost tail = region_limits@.subrange(i as int, region_limits@.len() as int);
        if region_limits[i].0 == region_id {
            proof {
                assert(tail[0] == region_limits@[i as int]);
            }
            return Some(region_limits[i].1);
        }
        proof {
            assert(tail[0] == region_limits@[i as int]);
            assert(tail.subrange(1, tail.len() as int) =~= region_limits@.subrange(
                (i + 1) as int,
                region_limits@.len() as int,
            ));
        }
        i = i + 1;
    }
    proof {
        let empty_tail = region_limits@.subrange(
            region_limits@.len() as int,
            region_limits@.len() as int,
        );
        assert(empty_tail.len() == 0);
    }
    None
}

/// Checked Euclidean division of `x` by `m > 0` returning `(q, r)` with `0 <= r < m` and
/// `q * m + r == x`, verified via dynamic multiplication/addition checks (zero nonlinear solver load).
fn checked_euclid_div_mod(x: i64, m: i64) -> (res: Option<(i64, i64)>)
    ensures
        match res {
            Some((q, r)) => m > 0 && 0 <= r && r < m && (q as int) * (m as int) + (r as int) == (
            x as int),
            None => true,
        },
{
    if m <= 0 {
        return None;
    }
    let q0 = match x.checked_div(m) {
        Some(v) => v,
        None => return None,
    };
    let r0 = match x.checked_rem(m) {
        Some(v) => v,
        None => return None,
    };
    let (q, r) = if r0 < 0 {
        let q1 = match q0.checked_sub(1) {
            Some(v) => v,
            None => return None,
        };
        let r1 = match r0.checked_add(m) {
            Some(v) => v,
            None => return None,
        };
        (q1, r1)
    } else {
        (q0, r0)
    };
    if r < 0 || r >= m {
        return None;
    }
    let qm = match q.checked_mul(m) {
        Some(v) => v,
        None => return None,
    };
    let sum = match qm.checked_add(r) {
        Some(v) => v,
        None => return None,
    };
    if sum == x {
        Some((q, r))
    } else {
        None
    }
}

/// Splits `e - shift` into `(q_expr, r_expr)` with `eval(q_expr, env) * m + eval(r_expr, env) ==
/// eval(e, env) - shift` for every valuation `env`.
fn decompose_expr_mod(e: &LinearExpr, m: i64, shift: i64) -> (res: Option<(LinearExpr, LinearExpr)>)
    ensures
        match res {
            Some((q_e, r_e)) => m > 0 && (forall|env: spec_fn(u32) -> int| #[trigger]
                eval_linear_expr(q_e, env) * (m as int) + eval_linear_expr(r_e, env)
                    == eval_linear_expr(*e, env) - (shift as int)),
            None => true,
        },
{
    if m <= 0 {
        return None;
    }
    let shifted_c = match e.constant.checked_sub(shift) {
        Some(v) => v,
        None => return None,
    };
    let (qc, rc) = match checked_euclid_div_mod(shifted_c, m) {
        Some(pair) => pair,
        None => return None,
    };
    let mut q_terms: Vec<LinearTerm> = Vec::new();
    let mut r_terms: Vec<LinearTerm> = Vec::new();
    let mut i: usize = 0;
    while i < e.terms.len()
        invariant
            m > 0,
            0 <= i <= e.terms@.len(),
            forall|env: spec_fn(u32) -> int| #[trigger]
                eval_linear_terms(q_terms@, env) * (m as int) + eval_linear_terms(r_terms@, env)
                    == eval_linear_terms(e.terms@.subrange(0, i as int), env),
        decreases e.terms@.len() - i,
    {
        let t = e.terms[i];
        let ghost prev_terms = e.terms@.subrange(0, i as int);
        let ghost next_terms = e.terms@.subrange(0, (i + 1) as int);
        let ghost prev_q = q_terms@;
        let ghost prev_r = r_terms@;
        match checked_exact_div_i64(t.coeff, m) {
            Some(qt) => {
                let tq = LinearTerm { coeff: qt, var_id: t.var_id, scope: t.scope };
                q_terms.push(tq);
                proof {
                    assert(next_terms =~= prev_terms.push(t));
                    assert forall|env: spec_fn(u32) -> int| #[trigger]
                        eval_linear_terms(q_terms@, env) * (m as int) + eval_linear_terms(
                            r_terms@,
                            env,
                        ) == eval_linear_terms(next_terms, env) by {
                        lemma_eval_linear_terms_push(prev_terms, t, env);
                        lemma_eval_linear_terms_push(prev_q, tq, env);
                        let q_prev = eval_linear_terms(prev_q, env);
                        let v = env(t.var_id);
                        lemma_mul_is_distributive_add_other_way(m as int, q_prev, (qt as int) * v);
                        lemma_mul_is_associative(qt as int, v, m as int);
                        lemma_mul_is_commutative(v, m as int);
                        lemma_mul_is_associative(qt as int, m as int, v);
                    }
                }
            },
            None => {
                r_terms.push(t);
                proof {
                    assert(next_terms =~= prev_terms.push(t));
                    assert forall|env: spec_fn(u32) -> int| #[trigger]
                        eval_linear_terms(q_terms@, env) * (m as int) + eval_linear_terms(
                            r_terms@,
                            env,
                        ) == eval_linear_terms(next_terms, env) by {
                        lemma_eval_linear_terms_push(prev_terms, t, env);
                        lemma_eval_linear_terms_push(prev_r, t, env);
                    }
                }
            },
        }
        i = i + 1;
    }
    let q_e = LinearExpr { terms: q_terms, constant: qc };
    let r_e = LinearExpr { terms: r_terms, constant: rc };
    proof {
        assert(e.terms@.subrange(0, e.terms@.len() as int) =~= e.terms@);
        assert forall|env: spec_fn(u32) -> int| #[trigger]
            eval_linear_expr(q_e, env) * (m as int) + eval_linear_expr(r_e, env)
                == eval_linear_expr(*e, env) - (shift as int) by {
            lemma_mul_is_distributive_add_other_way(
                m as int,
                qc as int,
                eval_linear_terms(q_e.terms@, env),
            );
        }
    }
    Some((q_e, r_e))
}

fn prove_linear_spans_disjoint_mod(
    e_a: &LinearExpr,
    w_a: u32,
    e_b: &LinearExpr,
    w_b: u32,
    m: i64,
    shift: i64,
    var_bounds: &Vec<VarIntervalBound>,
) -> (res: bool)
    ensures
        res ==> w_a >= 1 && w_b >= 1 && (forall|
            env1: spec_fn(u32) -> int,
            env2: spec_fn(u32) -> int,
        |
            vars_within_bounds(env1, var_bounds@) && vars_within_bounds(env2, var_bounds@)
                ==> spec_spans_disjoint(
                #[trigger] eval_linear_expr(*e_a, env1),
                w_a as int,
                #[trigger] eval_linear_expr(*e_b, env2),
                w_b as int,
            )),
{
    if w_a == 0 || w_b == 0 || m <= 1 {
        return false;
    }
    let (q_a, r_a) = match decompose_expr_mod(e_a, m, shift) {
        Some(pair) => pair,
        None => return false,
    };
    let (q_b, r_b) = match decompose_expr_mod(e_b, m, shift) {
        Some(pair) => pair,
        None => return false,
    };
    let (ra_lo, ra_hi) = match expr_interval_bounds(&r_a, var_bounds) {
        Some(b) => b,
        None => return false,
    };
    let (rb_lo, rb_hi) = match expr_interval_bounds(&r_b, var_bounds) {
        Some(b) => b,
        None => return false,
    };
    let ra_end = match ra_hi.checked_add(w_a as i64) {
        Some(v) => v,
        None => return false,
    };
    let rb_end = match rb_hi.checked_add(w_b as i64) {
        Some(v) => v,
        None => return false,
    };
    if ra_lo < 0 || ra_end > m || rb_lo < 0 || rb_end > m {
        return false;
    }
    if ra_end <= rb_lo || rb_end <= ra_lo {
        proof {
            assert forall|env1: spec_fn(u32) -> int, env2: spec_fn(u32) -> int|
                vars_within_bounds(env1, var_bounds@) && vars_within_bounds(
                    env2,
                    var_bounds@,
                ) implies spec_spans_disjoint(
                #[trigger] eval_linear_expr(*e_a, env1),
                w_a as int,
                #[trigger] eval_linear_expr(*e_b, env2),
                w_b as int,
            ) by {
                let pa = eval_linear_expr(q_a, env1);
                let pb = eval_linear_expr(q_b, env2);
                let ca = eval_linear_expr(r_a, env1);
                let cb = eval_linear_expr(r_b, env2);
                assert(pa * (m as int) + ca == eval_linear_expr(*e_a, env1) - (shift as int));
                assert(pb * (m as int) + cb == eval_linear_expr(*e_b, env2) - (shift as int));
                assert((ra_lo as int) <= ca && ca <= (ra_hi as int));
                assert((rb_lo as int) <= cb && cb <= (rb_hi as int));
                lemma_horner_step_disjoint(pa, pb, ca, w_a as int, cb, w_b as int, m as int);
            }
        }
        true
    } else {
        false
    }
}

fn push_unique_modulus(moduli: &mut Vec<i64>, coeff: i64) {
    if moduli.len() >= 8 || coeff == i64::MIN {
        return;
    }
    let m = if coeff < 0 {
        -coeff
    } else {
        coeff
    };
    if m <= 1 {
        return;
    }
    let mut k: usize = 0;
    while k < moduli.len()
        invariant
            0 <= k <= moduli@.len(),
        decreases moduli@.len() - k,
    {
        if moduli[k] == m {
            return;
        }
        k = k + 1;
    }
    moduli.push(m);
}

/// Proves that two affine spans `[e_a(env1), e_a(env1) + w_a)` and `[e_b(env2), e_b(env2) + w_b)`
/// are universally disjoint for ALL independent valuations `env1, env2` satisfying `var_bounds`.
pub fn prove_linear_spans_disjoint_any_env(
    e_a: &LinearExpr,
    w_a: u32,
    e_b: &LinearExpr,
    w_b: u32,
    var_bounds: &Vec<VarIntervalBound>,
) -> (res: bool)
    ensures
        res ==> w_a >= 1 && w_b >= 1 && (forall|
            env1: spec_fn(u32) -> int,
            env2: spec_fn(u32) -> int,
        |
            vars_within_bounds(env1, var_bounds@) && vars_within_bounds(env2, var_bounds@)
                ==> spec_spans_disjoint(
                #[trigger] eval_linear_expr(*e_a, env1),
                w_a as int,
                #[trigger] eval_linear_expr(*e_b, env2),
                w_b as int,
            )),
{
    if w_a == 0 || w_b == 0 {
        return false;
    }
    // Stage 1: Direct interval separation over `var_bounds`.

    if let (Some((lo_a, hi_a)), Some((lo_b, hi_b))) = (
        expr_interval_bounds(e_a, var_bounds),
        expr_interval_bounds(e_b, var_bounds),
    ) {
        let a_end = hi_a.checked_add(w_a as i64);
        let b_end = hi_b.checked_add(w_b as i64);
        let separated = match (a_end, b_end) {
            (Some(ae), _) if ae <= lo_b => true,
            (_, Some(be)) if be <= lo_a => true,
            _ => false,
        };
        if separated {
            return true;
        }
    }
    // Stage 2: Horner/modular separation across up to 8 candidate moduli drawn from term coefficients.

    let mut moduli: Vec<i64> = Vec::new();
    let mut i: usize = 0;
    while i < e_a.terms.len()
        invariant
            0 <= i <= e_a.terms@.len(),
        decreases e_a.terms@.len() - i,
    {
        push_unique_modulus(&mut moduli, e_a.terms[i].coeff);
        i = i + 1;
    }
    let mut j: usize = 0;
    while j < e_b.terms.len()
        invariant
            0 <= j <= e_b.terms@.len(),
        decreases e_b.terms@.len() - j,
    {
        push_unique_modulus(&mut moduli, e_b.terms[j].coeff);
        j = j + 1;
    }
    let mut k: usize = 0;
    while k < moduli.len()
        invariant
            0 <= k <= moduli@.len(),
        decreases moduli@.len() - k,
    {
        let m = moduli[k];
        if prove_linear_spans_disjoint_mod(e_a, w_a, e_b, w_b, m, 0, var_bounds) {
            return true;
        }
        if let Some((_, sa)) = checked_euclid_div_mod(e_a.constant, m) {
            if sa != 0 && prove_linear_spans_disjoint_mod(e_a, w_a, e_b, w_b, m, sa, var_bounds) {
                return true;
            }
        }
        if let Some((_, sb)) = checked_euclid_div_mod(e_b.constant, m) {
            if sb != 0 && prove_linear_spans_disjoint_mod(e_a, w_a, e_b, w_b, m, sb, var_bounds) {
                return true;
            }
        }
        k = k + 1;
    }
    false
}

proof fn lemma_xor_swizzle_in_period_block(
    base: int,
    swizzle: SwizzleKind,
    row: int,
    period: int,
    aligned16: bool,
)
    requires
        base >= 0,
        (matches!(swizzle, SwizzleKind::Xor32B) && period == 32) || (
        matches!(
            swizzle,
            SwizzleKind::Xor64B
        ) && period == 64)
            || (matches!(swizzle, SwizzleKind::Xor128B) && period == 128),
        aligned16 ==> base % 16 == 0,
    ensures
        period * (base / period) <= spec_swizzle_phys_offset(base, swizzle, row),
        aligned16 ==> spec_swizzle_phys_offset(base, swizzle, row) <= period * (base / period)
            + period - 16,
        !aligned16 ==> spec_swizzle_phys_offset(base, swizzle, row) <= period * (base / period)
            + period - 1,
{
    match swizzle {
        SwizzleKind::Xor32B => {
            let c = (base % 32) / 16;
            lemma_xor1_bijective(c, row % 2);
        },
        SwizzleKind::Xor64B => {
            let c = (base % 64) / 16;
            lemma_xor2_bijective(c, row % 4);
        },
        SwizzleKind::Xor128B => {
            let c = (base % 128) / 16;
            lemma_xor3_bijective(c, row % 8);
        },
        SwizzleKind::Linear | SwizzleKind::Pad16B => {},
    }
}

proof fn lemma_div_monotone_from_euclid(x: int, b: int, q: int, r: int, period: int, is_lower: bool)
    requires
        period > 0,
        0 <= r < period,
        q * period + r == b,
        is_lower ==> b <= x,
        !is_lower ==> x <= b,
    ensures
        is_lower ==> q <= x / period,
        !is_lower ==> x / period <= q,
{
    let qx = x / period;
    let rx = x % period;
    lemma_fundamental_div_mod(x, period);
    lemma_mod_bound(x, period);
    lemma_mul_is_commutative(period, qx);
    assert(x == qx * period + rx && 0 <= rx < period);
    if is_lower {
        if qx < q {
            lemma_mul_inequality(qx + 1, q, period);
            lemma_mul_is_distributive_add(period, qx, 1);
            lemma_mul_is_commutative(period, qx + 1);
            lemma_mul_is_commutative(period, qx);
            assert(qx * period + period <= q * period);
            assert(x < b);
        }
    } else {
        if q < qx {
            lemma_mul_inequality(q + 1, qx, period);
            lemma_mul_is_distributive_add(period, q, 1);
            lemma_mul_is_commutative(period, q + 1);
            lemma_mul_is_commutative(period, q);
            assert(q * period + period <= qx * period);
            assert(b < x);
        }
    }
}

/// Computes a sound physical byte envelope `[env_lo, env_hi)` containing every byte accessed by
/// `[phys(byte_offset, swizzle, row), phys(byte_offset, swizzle, row) + width_bytes)` for all
/// `env` in `var_bounds` and all rows `row`. Returns `None` for `SwizzleKind::Pad16B`.
pub fn swizzle_aligned_envelope(
    byte_offset: &LinearExpr,
    width_bytes: u32,
    swizzle: SwizzleKind,
    var_bounds: &Vec<VarIntervalBound>,
) -> (res: Option<(i64, i64)>)
    ensures
        match res {
            Some((env_lo, env_hi)) => width_bytes >= 1 && !matches!(swizzle, SwizzleKind::Pad16B)
                && env_lo < env_hi && (forall|env: spec_fn(u32) -> int, row: int|
                vars_within_bounds(env, var_bounds@) ==> (env_lo as int)
                    <= #[trigger] spec_swizzle_phys_offset(
                    eval_linear_expr(*byte_offset, env),
                    swizzle,
                    row,
                ) && spec_swizzle_phys_offset(eval_linear_expr(*byte_offset, env), swizzle, row) + (
                width_bytes as int) <= (env_hi as int)),
            None => true,
        },
{
    if width_bytes == 0 || matches!(swizzle, SwizzleKind::Pad16B) {
        return None;
    }
    let (lo, hi) = match expr_interval_bounds(byte_offset, var_bounds) {
        Some(pair) => pair,
        None => return None,
    };
    if matches!(swizzle, SwizzleKind::Linear) {
        let env_hi = match hi.checked_add(width_bytes as i64) {
            Some(v) => v,
            None => return None,
        };
        return Some((lo, env_hi));
    }
    if lo < 0 {
        return None;
    }
    let period: i64 = match swizzle {
        SwizzleKind::Xor32B => 32,
        SwizzleKind::Xor64B => 64,
        SwizzleKind::Xor128B => 128,
        SwizzleKind::Linear | SwizzleKind::Pad16B => return None,
    };
    let (q_lo, r_lo) = match checked_euclid_div_mod(lo, period) {
        Some(p) => p,
        None => return None,
    };
    let (q_hi, r_hi) = match checked_euclid_div_mod(hi, period) {
        Some(p) => p,
        None => return None,
    };
    let env_lo = match period.checked_mul(q_lo) {
        Some(v) => v,
        None => return None,
    };
    let q_hi_next = match q_hi.checked_add(1) {
        Some(v) => v,
        None => return None,
    };
    let block_hi = match period.checked_mul(q_hi_next) {
        Some(v) => v,
        None => return None,
    };
    let aligned_16_opt = if width_bytes <= 16 {
        expr_div_exact_checked(byte_offset, 16)
    } else {
        None
    };
    let aligned_16 = aligned_16_opt.is_some();
    let env_hi = if aligned_16 {
        block_hi
    } else {
        let max_phys = match block_hi.checked_sub(1) {
            Some(v) => v,
            None => return None,
        };
        match max_phys.checked_add(width_bytes as i64) {
            Some(v) => v,
            None => return None,
        }
    };
    if env_lo >= env_hi {
        return None;
    }
    proof {
        assert forall|env: spec_fn(u32) -> int, row: int|
            vars_within_bounds(env, var_bounds@) implies (env_lo as int)
            <= #[trigger] spec_swizzle_phys_offset(
            eval_linear_expr(*byte_offset, env),
            swizzle,
            row,
        ) && spec_swizzle_phys_offset(eval_linear_expr(*byte_offset, env), swizzle, row) + (
        width_bytes as int) <= (env_hi as int) by {
            let base = eval_linear_expr(*byte_offset, env);
            assert((lo as int) <= base && base <= (hi as int));
            lemma_div_monotone_from_euclid(
                base,
                lo as int,
                q_lo as int,
                r_lo as int,
                period as int,
                true,
            );
            lemma_div_monotone_from_euclid(
                base,
                hi as int,
                q_hi as int,
                r_hi as int,
                period as int,
                false,
            );
            let qb = base / (period as int);
            assert((q_lo as int) <= qb && qb <= (q_hi as int));
            lemma_mul_inequality(q_lo as int, qb, period as int);
            lemma_mul_inequality(qb, q_hi as int, period as int);
            lemma_mul_is_commutative(q_lo as int, period as int);
            lemma_mul_is_commutative(qb, period as int);
            lemma_mul_is_commutative(q_hi as int, period as int);
            lemma_mul_is_distributive_add(period as int, q_hi as int, 1);
            if aligned_16 {
                match aligned_16_opt {
                    Some(q16) => {
                        assert(eval_linear_expr(q16, env) * 16 == base);
                        assert(base % 16 == 0);
                    },
                    None => {},
                }
            }
            lemma_xor_swizzle_in_period_block(base, swizzle, row, period as int, aligned_16);
        }
    }
    Some((env_lo, env_hi))
}

fn spans_phys_disjoint_any_env(
    off_a: &LinearExpr,
    w_a: u32,
    sw_a: SwizzleKind,
    off_b: &LinearExpr,
    w_b: u32,
    sw_b: SwizzleKind,
    var_bounds: &Vec<VarIntervalBound>,
) -> (res: bool)
    ensures
        res ==> spec_phys_spans_disjoint_any_env(*off_a, w_a, sw_a, *off_b, w_b, sw_b, var_bounds@),
{
    if w_a == 0 || w_b == 0 || matches!(sw_a, SwizzleKind::Pad16B)
        || matches!(
        sw_b,
        SwizzleKind::Pad16B
    ) {
        return false;
    }
    if matches!(sw_a, SwizzleKind::Linear) && matches!(sw_b, SwizzleKind::Linear) {
        if prove_linear_spans_disjoint_any_env(off_a, w_a, off_b, w_b, var_bounds) {
            proof {
                reveal(spec_phys_spans_disjoint_any_env);
            }
            return true;
        }
    }
    if let (Some((lo_a, hi_a)), Some((lo_b, hi_b))) = (
        swizzle_aligned_envelope(off_a, w_a, sw_a, var_bounds),
        swizzle_aligned_envelope(off_b, w_b, sw_b, var_bounds),
    ) {
        if hi_a <= lo_b || hi_b <= lo_a {
            proof {
                reveal(spec_phys_spans_disjoint_any_env);
            }
            return true;
        }
    }
    false
}

fn try_prove_global_in_bounds(
    dims: &Vec<LinearExpr>,
    coords: &Vec<LinearExpr>,
    box_dims: &Vec<u32>,
    elem_strides: &Vec<u32>,
    var_bounds: &Vec<VarIntervalBound>,
) -> (res: bool)
    ensures
        res ==> dims@.len() >= 1 && coords@.len() == dims@.len() && box_dims@.len() == dims@.len()
            && elem_strides@.len() == dims@.len() && (forall|a: int|
            0 <= a < dims@.len() ==> box_dims@[a] >= 1 && elem_strides@[a] >= 1 && (forall|
                env: spec_fn(u32) -> int,
            |
                vars_within_bounds(env, var_bounds@) ==> 0 <= #[trigger] eval_linear_expr(
                    coords@[a],
                    env,
                ) && eval_linear_expr(coords@[a], env) + (((box_dims@[a] as int) - 1) / (
                elem_strides@[a] as int)) * (elem_strides@[a] as int) < eval_linear_expr(
                    dims@[a],
                    env,
                ))),
{
    let rank = dims.len();
    if rank == 0 || coords.len() != rank || box_dims.len() != rank || elem_strides.len() != rank {
        return false;
    }
    let mut a: usize = 0;
    while a < rank
        invariant
            0 <= a <= rank,
            dims@.len() == rank,
            coords@.len() == rank,
            box_dims@.len() == rank,
            elem_strides@.len() == rank,
            forall|k: int|
                0 <= k < a ==> box_dims@[k] >= 1 && elem_strides@[k] >= 1 && (forall|
                    env: spec_fn(u32) -> int,
                |
                    vars_within_bounds(env, var_bounds@) ==> 0 <= #[trigger] eval_linear_expr(
                        coords@[k],
                        env,
                    ) && eval_linear_expr(coords@[k], env) + (((box_dims@[k] as int) - 1) / (
                    elem_strides@[k] as int)) * (elem_strides@[k] as int) < eval_linear_expr(
                        dims@[k],
                        env,
                    )),
        decreases rank - a,
    {
        let bd = box_dims[a];
        let es = elem_strides[a];
        if bd == 0 || es == 0 {
            return false;
        }
        let steps = (bd - 1) / es;
        let max_off = match (steps as i64).checked_mul(es as i64) {
            Some(v) => v,
            None => return false,
        };
        let (c_lo, _) = match expr_interval_bounds(&coords[a], var_bounds) {
            Some(pair) => pair,
            None => return false,
        };
        if c_lo < 0 {
            return false;
        }
        let diff = match expr_sub_checked(&coords[a], &dims[a]) {
            Some(d) => d,
            None => return false,
        };
        let (_, d_hi) = match expr_interval_bounds(&diff, var_bounds) {
            Some(pair) => pair,
            None => return false,
        };
        let max_end = match d_hi.checked_add(max_off) {
            Some(v) => v,
            None => return false,
        };
        if max_end >= 0 {
            return false;
        }
        proof {
            assert((steps as int) == ((bd as int) - 1) / (es as int));
            assert((max_off as int) == (steps as int) * (es as int));
            assert forall|env: spec_fn(u32) -> int| vars_within_bounds(env, var_bounds@) implies 0
                <= #[trigger] eval_linear_expr(coords@[a as int], env) && eval_linear_expr(
                coords@[a as int],
                env,
            ) + (max_off as int) < eval_linear_expr(dims@[a as int], env) by {
                assert(eval_linear_expr(diff, env) == eval_linear_expr(coords@[a as int], env)
                    - eval_linear_expr(dims@[a as int], env));
                assert(eval_linear_expr(diff, env) <= (d_hi as int));
            }
        }
        a = a + 1;
    }
    true
}

fn try_prove_global_access_disjoint(
    dims: &Vec<LinearExpr>,
    coords: &Vec<LinearExpr>,
    box_dims: &Vec<u32>,
    elem_strides: &Vec<u32>,
    other_coords: &Vec<LinearExpr>,
    other_box_dims: &Vec<u32>,
    other_elem_strides: &Vec<u32>,
    skip_outermost_rank_axis: bool,
    var_bounds: &Vec<VarIntervalBound>,
) -> (res: bool)
    ensures
        res ==> {
            let eff_axes: int = if skip_outermost_rank_axis {
                dims@.len() - 1
            } else {
                dims@.len() as int
            };
            dims@.len() >= 1 && coords@.len() == dims@.len() && box_dims@.len() == dims@.len()
                && elem_strides@.len() == dims@.len() && other_coords@.len() == dims@.len()
                && other_box_dims@.len() == dims@.len() && other_elem_strides@.len() == dims@.len()
                && (forall|d: int|
                0 <= d < dims@.len() ==> box_dims@[d] >= 1 && elem_strides@[d] >= 1
                    && other_box_dims@[d] >= 1 && other_elem_strides@[d] >= 1) && (exists|d: int|
                0 <= d < eff_axes && #[trigger] spec_axis_spans_disjoint(
                    coords@,
                    box_dims@,
                    other_coords@,
                    other_box_dims@,
                    var_bounds@,
                    d,
                ))
        },
{
    let rank = dims.len();
    if rank == 0 || coords.len() != rank || box_dims.len() != rank || elem_strides.len() != rank
        || other_coords.len() != rank || other_box_dims.len() != rank || other_elem_strides.len()
        != rank {
        return false;
    }
    let mut c: usize = 0;
    while c < rank
        invariant
            0 <= c <= rank,
            box_dims@.len() == rank,
            elem_strides@.len() == rank,
            other_box_dims@.len() == rank,
            other_elem_strides@.len() == rank,
            forall|k: int|
                0 <= k < c ==> box_dims@[k] >= 1 && elem_strides@[k] >= 1 && other_box_dims@[k] >= 1
                    && other_elem_strides@[k] >= 1,
        decreases rank - c,
    {
        if box_dims[c] == 0 || elem_strides[c] == 0 || other_box_dims[c] == 0
            || other_elem_strides[c] == 0 {
            return false;
        }
        c = c + 1;
    }
    let check_axes = if skip_outermost_rank_axis {
        rank - 1
    } else {
        rank
    };
    let mut d: usize = 0;
    while d < check_axes
        invariant
            0 <= d <= check_axes,
            check_axes <= rank,
            check_axes as int == (if skip_outermost_rank_axis {
                dims@.len() - 1
            } else {
                dims@.len() as int
            }),
            dims@.len() == rank,
            coords@.len() == rank,
            box_dims@.len() == rank,
            elem_strides@.len() == rank,
            other_coords@.len() == rank,
            other_box_dims@.len() == rank,
            other_elem_strides@.len() == rank,
            forall|k: int|
                0 <= k < rank ==> box_dims@[k] >= 1 && elem_strides@[k] >= 1 && other_box_dims@[k]
                    >= 1 && other_elem_strides@[k] >= 1,
        decreases check_axes - d,
    {
        if prove_linear_spans_disjoint_any_env(
            &coords[d],
            box_dims[d],
            &other_coords[d],
            other_box_dims[d],
            var_bounds,
        ) {
            proof {
                let d_int = d as int;
                assert(0 <= d_int < (check_axes as int));
                assert(spec_axis_spans_disjoint(
                    coords@,
                    box_dims@,
                    other_coords@,
                    other_box_dims@,
                    var_bounds@,
                    d_int,
                ));
            }
            return true;
        }
        d = d + 1;
    }
    false
}

/// Zero-copy verified pre-discharger check on a borrowed `ArithObligation`.
pub fn fast_is_proved(
    ob: &ArithObligation,
    var_bounds: &Vec<VarIntervalBound>,
    region_limits: &Vec<(u32, u32)>,
) -> (res: bool)
    ensures
        res ==> spec_var_bounds_valid(var_bounds@) && spec_fast_obligation_sound(
            *ob,
            var_bounds@,
            region_limits@,
        ),
{
    if !var_bounds_valid(var_bounds) {
        return false;
    }
    match ob {
        ArithObligation::SharedInBounds { region_id, byte_offset, width_bytes, smem_limit, .. } => {
            if let Some(reg_lim) = lookup_region_limit(region_limits, *region_id) {
                let lim = if reg_lim < *smem_limit {
                    reg_lim
                } else {
                    *smem_limit
                };
                if let Some((lo, hi)) = expr_interval_bounds(byte_offset, var_bounds) {
                    if lo >= 0 {
                        if let Some(end) = hi.checked_add(*width_bytes as i64) {
                            if end <= (lim as i64) {
                                return true;
                            }
                        }
                    }
                }
            }
            false
        },
        ArithObligation::TmaAligned { expr, align_bytes, .. } => {
            if *align_bytes >= 1 {
                if let Some((lo, _)) = expr_interval_bounds(expr, var_bounds) {
                    if lo >= 0 {
                        if *align_bytes == 1 {
                            return true;
                        }
                        if let Some(q_expr) = expr_div_exact_checked(expr, *align_bytes as i64) {
                            proof {
                                assert forall|env: spec_fn(u32) -> int|
                                    vars_within_bounds(env, var_bounds@) implies 0
                                    <= #[trigger] eval_linear_expr(*expr, env) && eval_linear_expr(
                                    *expr,
                                    env,
                                ) % (*align_bytes as int) == 0 by {
                                    assert(eval_linear_expr(q_expr, env) * (*align_bytes as int)
                                        == eval_linear_expr(*expr, env));
                                    lemma_mod_multiples_basic(
                                        eval_linear_expr(q_expr, env),
                                        *align_bytes as int,
                                    );
                                }
                            }
                            return true;
                        }
                    }
                }
            }
            false
        },
        ArithObligation::GlobalInBounds {
            dims,
            coords,
            box_dims,
            elem_strides,
            ..
        } => try_prove_global_in_bounds(dims, coords, box_dims, elem_strides, var_bounds),
        ArithObligation::GlobalAccessDisjoint {
            dims,
            coords,
            box_dims,
            elem_strides,
            other_coords,
            other_box_dims,
            other_elem_strides,
            broadcast_rank_axis,
            other_broadcast_rank_axis,
            ..
        } => try_prove_global_access_disjoint(
            dims,
            coords,
            box_dims,
            elem_strides,
            other_coords,
            other_box_dims,
            other_elem_strides,
            *broadcast_rank_axis || *other_broadcast_rank_axis,
            var_bounds,
        ),
        ArithObligation::SharedAccessDisjoint {
            byte_offset,
            width_bytes,
            swizzle,
            other_byte_offset,
            other_width_bytes,
            other_swizzle,
            is_cluster,
            ..
        } => {
            !*is_cluster && spans_phys_disjoint_any_env(
                byte_offset,
                *width_bytes,
                *swizzle,
                other_byte_offset,
                *other_width_bytes,
                *other_swizzle,
                var_bounds,
            )
        },
        _ => false,
    }
}

/// Soundness specification for pruning provably disjoint local-CTA writers from
/// `SharedReadInitialized`.
pub open spec fn spec_writers_pruned_sound(
    byte_offset: LinearExpr,
    width_bytes: u32,
    swizzle: SwizzleKind,
    orig: Seq<SharedWriteSpec>,
    kept: Seq<SharedWriteSpec>,
    var_bounds: Seq<VarIntervalBound>,
) -> bool {
    forall|k: int|
        #![trigger orig[k]]
        0 <= k < orig.len() ==> ((exists|j: int|
            0 <= j < kept.len() && shared_write_spec_eq(#[trigger] kept[j], orig[k])) || (
        spec_var_bounds_valid(var_bounds) && !orig[k].is_cluster
            && spec_phys_spans_disjoint_any_env(
            byte_offset,
            width_bytes,
            swizzle,
            orig[k].byte_offset,
            orig[k].width_bytes,
            orig[k].swizzle,
            var_bounds,
        )))
}

/// Prunes provably disjoint local-CTA writers from a `SharedReadInitialized` writer list.
pub fn fast_prune_shared_writers(
    byte_offset: &LinearExpr,
    width_bytes: u32,
    swizzle: SwizzleKind,
    writers: &Vec<SharedWriteSpec>,
    var_bounds: &Vec<VarIntervalBound>,
) -> (kept: Vec<SharedWriteSpec>)
    ensures
        spec_writers_pruned_sound(*byte_offset, width_bytes, swizzle, writers@, kept@, var_bounds@),
{
    let valid = var_bounds_valid(var_bounds);
    let mut kept: Vec<SharedWriteSpec> = Vec::new();
    let mut i: usize = 0;
    while i < writers.len()
        invariant
            valid == spec_var_bounds_valid(var_bounds@),
            0 <= i <= writers@.len(),
            spec_writers_pruned_sound(
                *byte_offset,
                width_bytes,
                swizzle,
                writers@.subrange(0, i as int),
                kept@,
                var_bounds@,
            ),
        decreases writers@.len() - i,
    {
        let w = &writers[i];
        let ghost prev_prefix = writers@.subrange(0, i as int);
        let ghost next_prefix = writers@.subrange(0, (i + 1) as int);
        let disjoint = valid && !w.is_cluster && spans_phys_disjoint_any_env(
            byte_offset,
            width_bytes,
            swizzle,
            &w.byte_offset,
            w.width_bytes,
            w.swizzle,
            var_bounds,
        );
        if !disjoint {
            let dup_w = w.duplicate();
            let ghost prev_kept = kept@;
            kept.push(dup_w);
            proof {
                assert(next_prefix[i as int] == writers@[i as int]);
                assert(shared_write_spec_eq(kept@[prev_kept.len() as int], next_prefix[i as int]));
                assert forall|k: int|
                    #![trigger next_prefix[k]]
                    0 <= k < next_prefix.len() implies (exists|j: int|
                    0 <= j < kept@.len() && shared_write_spec_eq(
                        #[trigger] kept@[j],
                        next_prefix[k],
                    )) || (spec_var_bounds_valid(var_bounds@) && !next_prefix[k].is_cluster
                    && spec_phys_spans_disjoint_any_env(
                    *byte_offset,
                    width_bytes,
                    swizzle,
                    next_prefix[k].byte_offset,
                    next_prefix[k].width_bytes,
                    next_prefix[k].swizzle,
                    var_bounds@,
                )) by {
                    if k < i as int {
                        assert(next_prefix[k] == prev_prefix[k]);
                        if exists|j: int|
                            0 <= j < prev_kept.len() && shared_write_spec_eq(
                                #[trigger] prev_kept[j],
                                prev_prefix[k],
                            ) {
                            let j = choose|j: int|
                                0 <= j < prev_kept.len() && shared_write_spec_eq(
                                    #[trigger] prev_kept[j],
                                    prev_prefix[k],
                                );
                            assert(kept@[j] == prev_kept[j]);
                        }
                    }
                }
            }
        } else {
            proof {
                assert(next_prefix[i as int] == writers@[i as int]);
                assert forall|k: int|
                    #![trigger next_prefix[k]]
                    0 <= k < next_prefix.len() implies (exists|j: int|
                    0 <= j < kept@.len() && shared_write_spec_eq(
                        #[trigger] kept@[j],
                        next_prefix[k],
                    )) || (spec_var_bounds_valid(var_bounds@) && !next_prefix[k].is_cluster
                    && spec_phys_spans_disjoint_any_env(
                    *byte_offset,
                    width_bytes,
                    swizzle,
                    next_prefix[k].byte_offset,
                    next_prefix[k].width_bytes,
                    next_prefix[k].swizzle,
                    var_bounds@,
                )) by {
                    if k < i as int {
                        assert(next_prefix[k] == prev_prefix[k]);
                    }
                }
            }
        }
        i = i + 1;
    }
    proof {
        assert(writers@.subrange(0, writers@.len() as int) =~= writers@);
    }
    kept
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{SharedHazardKind, VarScope};

    fn term(coeff: i64, var_id: u32, scope: VarScope) -> LinearTerm {
        LinearTerm {
            coeff,
            var_id,
            scope,
        }
    }

    #[test]
    fn modular_and_interval_disjointness_proves_tiled_epilogue_and_rejects_overlap() {
        let bounds = vec![
            VarIntervalBound {
                var_id: 0,
                scope: VarScope::CtaUniform,
                lo: 0,
                hi: 1023,
            },
            VarIntervalBound {
                var_id: 1,
                scope: VarScope::ThreadLocal,
                lo: 0,
                hi: 7,
            },
        ];
        // e_a = 128 * bx + 1 * lane + 0 (w=1), e_b = 128 * bx + 1 * lane + 8 (w=1)
        let e_a = LinearExpr {
            terms: vec![
                term(128, 0, VarScope::CtaUniform),
                term(1, 1, VarScope::ThreadLocal),
            ],
            constant: 0,
        };
        let e_b = LinearExpr {
            terms: vec![
                term(128, 0, VarScope::CtaUniform),
                term(1, 1, VarScope::ThreadLocal),
            ],
            constant: 8,
        };
        assert!(prove_linear_spans_disjoint_any_env(
            &e_a, 1, &e_b, 1, &bounds
        ));

        // Overlapping offset (+4 with lane in 0..=7): must NOT prove disjoint.
        let e_overlap = LinearExpr {
            terms: vec![
                term(128, 0, VarScope::CtaUniform),
                term(1, 1, VarScope::ThreadLocal),
            ],
            constant: 4,
        };
        assert!(!prove_linear_spans_disjoint_any_env(
            &e_a, 1, &e_overlap, 1, &bounds
        ));
    }

    #[test]
    fn swizzle_envelope_separates_stages_and_prunes_disjoint_writers() {
        let bounds = vec![VarIntervalBound {
            var_id: 0,
            scope: VarScope::ThreadLocal,
            lo: 0,
            hi: 511,
        }];
        // Stage 0: 16 * idx (0..8192), Stage 1: 8192 + 16 * idx (8192..16384)
        let s0 = LinearExpr {
            terms: vec![term(16, 0, VarScope::ThreadLocal)],
            constant: 0,
        };
        let s1 = LinearExpr {
            terms: vec![term(16, 0, VarScope::ThreadLocal)],
            constant: 8192,
        };
        assert_eq!(
            swizzle_aligned_envelope(&s0, 16, SwizzleKind::Xor128B, &bounds),
            Some((0, 8192))
        );
        assert_eq!(
            swizzle_aligned_envelope(&s1, 16, SwizzleKind::Xor128B, &bounds),
            Some((8192, 16384))
        );
        assert_eq!(
            swizzle_aligned_envelope(&s0, 16, SwizzleKind::Pad16B, &bounds),
            None
        );

        let disj_ob = ArithObligation::SharedAccessDisjoint {
            site_id: 1,
            hazard: SharedHazardKind::WriteDisjoint,
            region_id: 0,
            byte_offset: s0.duplicate(),
            width_bytes: 16,
            swizzle: SwizzleKind::Xor128B,
            swizzle_row: None,
            guards: Vec::new(),
            other_site_id: 2,
            other_byte_offset: s1.duplicate(),
            other_width_bytes: 16,
            other_swizzle: SwizzleKind::Xor128B,
            other_swizzle_row: None,
            other_guards: Vec::new(),
            is_cluster: false,
            require_distinct_threads: false,
            atomic_same_addr_ok: false,
        };
        assert!(fast_is_proved(&disj_ob, &bounds, &vec![(0, 32768)]));

        let writers = vec![
            SharedWriteSpec {
                site_id: 1,
                byte_offset: s0.duplicate(),
                width_bytes: 16,
                swizzle: SwizzleKind::Xor128B,
                swizzle_row: None,
                guards: Vec::new(),
                is_cluster: false,
                dest_rank: None,
            },
            SharedWriteSpec {
                site_id: 2,
                byte_offset: s1.duplicate(),
                width_bytes: 16,
                swizzle: SwizzleKind::Xor128B,
                swizzle_row: None,
                guards: Vec::new(),
                is_cluster: false,
                dest_rank: None,
            },
        ];
        let pruned = fast_prune_shared_writers(&s0, 16, SwizzleKind::Xor128B, &writers, &bounds);
        assert_eq!(pruned.len(), 1);
        assert_eq!(pruned[0].site_id, 1);
    }

    #[test]
    fn shared_in_bounds_tma_aligned_and_global_in_bounds_discharge_and_fail_closed() {
        let bounds = vec![
            VarIntervalBound {
                var_id: 0,
                scope: VarScope::ThreadLocal,
                lo: 0,
                hi: 127,
            },
            VarIntervalBound {
                var_id: 1,
                scope: VarScope::CtaUniform,
                lo: 256,
                hi: 1024,
            },
        ];
        let off = LinearExpr {
            terms: vec![term(16, 0, VarScope::ThreadLocal)],
            constant: 64,
        };
        let smem_ok = ArithObligation::SharedInBounds {
            site_id: 1,
            region_id: 0,
            byte_offset: off.duplicate(),
            width_bytes: 16,
            smem_limit: 4096,
            guards: Vec::new(),
        };
        assert!(fast_is_proved(&smem_ok, &bounds, &vec![(0, 4096)]));
        // Unknown region must remain unproved (fail closed).
        let smem_unknown = ArithObligation::SharedInBounds {
            site_id: 1,
            region_id: 99,
            byte_offset: off.duplicate(),
            width_bytes: 16,
            smem_limit: 4096,
            guards: Vec::new(),
        };
        assert!(!fast_is_proved(&smem_unknown, &bounds, &vec![(0, 4096)]));
        let align_ok = ArithObligation::TmaAligned {
            site_id: 2,
            expr: off.duplicate(),
            align_bytes: 16,
            guards: Vec::new(),
        };
        assert!(fast_is_proved(&align_ok, &bounds, &vec![(0, 4096)]));
        let align_bad = ArithObligation::TmaAligned {
            site_id: 3,
            expr: off.duplicate(),
            align_bytes: 32,
            guards: Vec::new(),
        };
        assert!(!fast_is_proved(&align_bad, &bounds, &vec![(0, 4096)]));
        // Symbolic GlobalInBounds: coord = var0 (0..=127), dim = var1 (256..=1024), box=4, stride=1.
        let gib_ok = ArithObligation::GlobalInBounds {
            site_id: 4,
            buf_id: 0,
            dims: vec![LinearExpr::single_var(1, VarScope::CtaUniform)],
            coords: vec![LinearExpr::single_var(0, VarScope::ThreadLocal)],
            box_dims: vec![4],
            elem_strides: vec![1],
            guards: Vec::new(),
        };
        assert!(fast_is_proved(&gib_ok, &bounds, &vec![]));
    }
}
