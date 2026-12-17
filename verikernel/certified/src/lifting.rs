//! Verified sub-warp shuffles, MMA fragment mappings, online softmax and loop bounds.
#[cfg(verus_only)]
use crate::ir_aux::{LinearExpr, LinearTerm, LoopKind};
use crate::types::{reject, CheckDomain, CheckRejection, CmpOp, RejectCode, RejectVerdict};
#[cfg(verus_only)]
use vstd::arithmetic::mul::{
    lemma_mul_basics, lemma_mul_inequality, lemma_mul_is_commutative, lemma_mul_is_distributive_add,
};
use vstd::prelude::*;

verus! {

/// Exact Blackwell ITS sub-warp partition base for width in `{4, 8, 16, 32}`.
pub open spec fn subwarp_partition_base(width: int, lane: int) -> int {
    (lane / width) * width
}

/// Predicate witnessing that lane `lane` belongs strictly to its closed sub-warp partition.
pub open spec fn subwarp_lane_closed(width: int, lane: int) -> bool {
    let base = subwarp_partition_base(width, lane);
    0 <= base && base + width <= 32 && base <= lane < base + width
}

pub proof fn lemma_subwarp_partition_closed(width: int, lane: int)
    requires
        width == 4 || width == 8 || width == 16 || width == 32,
        0 <= lane < 32,
    ensures
        subwarp_lane_closed(width, lane),
{
}

/// Verified executable check for `shfl.sync` ITS active-lane mask equality and partition closure.
pub fn check_shfl_collective(
    membermask: u32,
    active_lanes_mask: u32,
    subwarp_width: u32,
    site_id: u32,
) -> (res: Result<(), CheckRejection>)
    ensures
        res is Ok <==> (membermask == active_lanes_mask && (subwarp_width == 4 || subwarp_width == 8
            || subwarp_width == 16 || subwarp_width == 32)),
        res is Ok ==> (forall|lane: int|
            0 <= lane < 32 ==> #[trigger] subwarp_lane_closed(subwarp_width as int, lane)),
{
    let valid_width = subwarp_width == 4 || subwarp_width == 8 || subwarp_width == 16
        || subwarp_width == 32;
    if membermask != active_lanes_mask || !valid_width {
        return Err(
            reject(
                RejectVerdict::Fail,
                CheckDomain::Sync,
                site_id,
                RejectCode::UniformBarrierDivergence,
            ),
        );
    }
    proof {
        assert forall|lane: int| 0 <= lane < 32 implies #[trigger] subwarp_lane_closed(
            subwarp_width as int,
            lane,
        ) by {
            lemma_subwarp_partition_closed(subwarp_width as int, lane);
        }
    }
    Ok(())
}

/// Output accumulator row for `mma.sync.aligned.m16n8k*` fragment element `elem in 0..4`.
pub open spec fn mma_m16n8_d_row(lane: int, elem: int) -> int {
    (lane / 4) + (elem / 2) * 8
}

/// Output accumulator column for `mma.sync.aligned.m16n8k*` fragment element `elem in 0..4`.
pub open spec fn mma_m16n8_d_col(lane: int, elem: int) -> int {
    (lane % 4) * 2 + (elem % 2)
}

/// Inverse warp lane index holding output tile cell `(row, col)`.
pub open spec fn mma_m16n8_lane_of(row: int, col: int) -> int {
    (row % 8) * 4 + (col / 2)
}

/// Inverse fragment register index `0..4` holding output tile cell `(row, col)`.
pub open spec fn mma_m16n8_elem_of(row: int, col: int) -> int {
    (row / 8) * 2 + (col % 2)
}

/// Round-trip bijection witness for MMA `m16n8` output cell `(r, c)`.
pub open spec fn mma_m16n8_d_roundtrip(r: int, c: int) -> bool {
    let l = mma_m16n8_lane_of(r, c);
    let e = mma_m16n8_elem_of(r, c);
    0 <= l < 32 && 0 <= e < 4 && mma_m16n8_d_row(l, e) == r && mma_m16n8_d_col(l, e) == c
}

/// Proves the 32-lane x 4-register MMA output mapping is an exact bijection onto `[0, 16) x [0, 8)`.
pub proof fn lemma_mma_m16n8_d_bijection(lane: int, elem: int, row: int, col: int)
    requires
        0 <= lane < 32,
        0 <= elem < 4,
        0 <= row < 16,
        0 <= col < 8,
    ensures
        0 <= mma_m16n8_d_row(lane, elem) < 16,
        0 <= mma_m16n8_d_col(lane, elem) < 8,
        mma_m16n8_d_roundtrip(row, col),
        mma_m16n8_lane_of(mma_m16n8_d_row(lane, elem), mma_m16n8_d_col(lane, elem)) == lane,
        mma_m16n8_elem_of(mma_m16n8_d_row(lane, elem), mma_m16n8_d_col(lane, elem)) == elem,
{
}

/// Streaming online-softmax rescaling preserves the weighted sum.
pub proof fn lemma_online_softmax_step_sound(
    exp_v: spec_fn(int) -> int,
    m_old: int,
    s: int,
    l_old: int,
    o_old: int,
    v: int,
    s_sum_old: int,
    n_sum_old: int,
)
    requires
        forall|x: int, y: int| #[trigger] exp_v(x - y) * exp_v(y) == exp_v(x),
        l_old * exp_v(m_old) == s_sum_old,
        o_old * exp_v(m_old) == n_sum_old,
    ensures
        ({
            let m_new = if m_old >= s {
                m_old
            } else {
                s
            };
            let alpha = exp_v(m_old - m_new);
            let p = exp_v(s - m_new);
            let l_new = l_old * alpha + p;
            let o_new = o_old * alpha + p * v;
            m_old - m_new <= 0 && s - m_new <= 0 && l_new * exp_v(m_new) == s_sum_old + exp_v(s)
                && o_new * exp_v(m_new) == n_sum_old + exp_v(s) * v
        }),
{
    let m_new = if m_old >= s {
        m_old
    } else {
        s
    };
    let alpha = exp_v(m_old - m_new);
    let p = exp_v(s - m_new);
    assert(alpha * exp_v(m_new) == exp_v(m_old));
    assert(p * exp_v(m_new) == exp_v(s));
    assert((l_old * alpha + p) * exp_v(m_new) == l_old * (alpha * exp_v(m_new)) + p * exp_v(m_new))
        by (nonlinear_arith);
    assert((o_old * alpha + p * v) * exp_v(m_new) == o_old * (alpha * exp_v(m_new)) + (p * exp_v(
        m_new,
    )) * v) by (nonlinear_arith);
}

/// Evaluates a normalized loop continuation condition `iv_coeff * iv <op> bound`.
pub open spec fn loop_cond_holds(iv_coeff: int, op: CmpOp, bound: int, iv: int) -> bool {
    let lhs = iv_coeff * iv;
    match op {
        CmpOp::Eq => lhs == bound,
        CmpOp::Ne => lhs != bound,
        CmpOp::Lt => lhs < bound,
        CmpOp::Le => lhs <= bound,
        CmpOp::Gt => lhs > bound,
        CmpOp::Ge => lhs >= bound,
    }
}

/// Induction variable value at trip index `k`: `init + step * k`.
pub open spec fn loop_iv_at(init: int, step: int, k: nat) -> int {
    init + step * (k as int)
}

/// Canonical integer ranking function for a normalized `LoopBound`.
pub open spec fn loop_rank(iv_coeff: int, op: CmpOp, bound: int, step: int, iv: int) -> int {
    let upward = matches!(op, CmpOp::Lt | CmpOp::Le) || (matches!(op, CmpOp::Ne) && step > 0);
    if upward {
        bound - iv_coeff * iv
    } else {
        iv_coeff * iv - bound
    }
}

proof fn lemma_loop_bound_terminates_aux(
    iv_coeff: int,
    op: CmpOp,
    bound: int,
    init: int,
    step: int,
    min_repr: int,
    max_repr: int,
    t: nat,
    fuel: nat,
) -> (exit_trip: nat)
    requires
        iv_coeff > 0,
        step != 0,
        !matches!(op, CmpOp::Eq),
        min_repr <= loop_iv_at(init, step, t) <= max_repr,
        !matches!(op, CmpOp::Ne) || loop_rank(iv_coeff, op, bound, step, loop_iv_at(init, step, t))
            >= 0,
        forall|k: nat|
            0 <= k < t ==> (loop_cond_holds(
                iv_coeff,
                op,
                bound,
                #[trigger] loop_iv_at(init, step, k),
            ) && min_repr <= loop_iv_at(init, step, k) <= max_repr),
        forall|k: nat|
            ({
                let iv = #[trigger] loop_iv_at(init, step, k);
                let iv_next = iv + step;
                let v_curr = loop_rank(iv_coeff, op, bound, step, iv);
                let v_next = loop_rank(iv_coeff, op, bound, step, iv_next);
                min_repr <= iv <= max_repr && loop_cond_holds(iv_coeff, op, bound, iv) && (
                !matches!(op, CmpOp::Ne) || v_curr >= 0) ==> (v_next < v_curr && v_curr >= 0
                    && min_repr <= iv_next <= max_repr && (!matches!(op, CmpOp::Ne) || v_next >= 0))
            }),
        loop_rank(iv_coeff, op, bound, step, loop_iv_at(init, step, t)) < (fuel as int),
    ensures
        exit_trip >= t,
        forall|k: nat|
            0 <= k < exit_trip ==> (loop_cond_holds(
                iv_coeff,
                op,
                bound,
                #[trigger] loop_iv_at(init, step, k),
            ) && min_repr <= loop_iv_at(init, step, k) <= max_repr),
        min_repr <= loop_iv_at(init, step, exit_trip) <= max_repr,
        !loop_cond_holds(iv_coeff, op, bound, loop_iv_at(init, step, exit_trip)),
    decreases fuel,
{
    let iv = loop_iv_at(init, step, t);
    if !loop_cond_holds(iv_coeff, op, bound, iv) {
        return t;
    }
    let iv_next = iv + step;
    lemma_mul_is_distributive_add(step, t as int, 1);
    lemma_mul_is_commutative(step, 1);
    assert(loop_iv_at(init, step, t + 1) == iv_next);
    let v_curr = loop_rank(iv_coeff, op, bound, step, iv);
    let v_next = loop_rank(iv_coeff, op, bound, step, iv_next);
    assert(v_next < v_curr && v_curr >= 0 && min_repr <= iv_next <= max_repr);
    assert(fuel > 0);
    lemma_loop_bound_terminates_aux(
        iv_coeff,
        op,
        bound,
        init,
        step,
        min_repr,
        max_repr,
        t + 1,
        (fuel - 1) as nat,
    )
}

/// Verified pure-LIA soundness theorem for `ArithObligation::LoopTerminates` (both pre-tested
/// `LoopKind::While` and bottom-tested `LoopKind::DoWhile`):
/// - For `While`, if the base and inductive step VCs hold, the loop exits in finitely many
///   iterations without PTX integer wraparound on any taken iteration or on the final exit test.
/// - For `DoWhile`, strengthening the base VC with `min_repr <= init + step <= max_repr` and the
///   step VC with `min_repr <= iv_next + step <= max_repr` additionally proves that every executed
///   iteration `0 <= k <= exit_trip` computes `iv_k + step` without integer wraparound before its
///   bottom-tested latch branch.
pub proof fn lemma_loop_bound_terminates(
    kind: LoopKind,
    iv_coeff: int,
    op: CmpOp,
    bound: int,
    init: int,
    step: int,
    min_repr: int,
    max_repr: int,
) -> (exit_trip: nat)
    requires
        iv_coeff > 0,
        step != 0,
        !matches!(op, CmpOp::Eq),
        min_repr <= init <= max_repr,
        !matches!(kind, LoopKind::DoWhile) || (min_repr <= init + step <= max_repr),
        !matches!(op, CmpOp::Ne) || loop_rank(iv_coeff, op, bound, step, init) >= 0,
        forall|k: nat|
            ({
                let iv = #[trigger] loop_iv_at(init, step, k);
                let iv_next = iv + step;
                let v_curr = loop_rank(iv_coeff, op, bound, step, iv);
                let v_next = loop_rank(iv_coeff, op, bound, step, iv_next);
                min_repr <= iv <= max_repr && loop_cond_holds(iv_coeff, op, bound, iv) && (
                !matches!(op, CmpOp::Ne) || v_curr >= 0) ==> (v_next < v_curr && v_curr >= 0
                    && min_repr <= iv_next <= max_repr && (!matches!(kind, LoopKind::DoWhile) || (
                min_repr <= iv_next + step <= max_repr)) && (!matches!(op, CmpOp::Ne) || v_next
                    >= 0))
            }),
    ensures
        forall|k: nat|
            0 <= k < exit_trip ==> (loop_cond_holds(
                iv_coeff,
                op,
                bound,
                #[trigger] loop_iv_at(init, step, k),
            ) && min_repr <= loop_iv_at(init, step, k) <= max_repr),
        min_repr <= loop_iv_at(init, step, exit_trip) <= max_repr,
        !loop_cond_holds(iv_coeff, op, bound, loop_iv_at(init, step, exit_trip)),
        !matches!(kind, LoopKind::DoWhile) || (forall|k: nat|
            0 <= k <= exit_trip ==> (min_repr <= #[trigger] loop_iv_at(init, step, k) + step
                <= max_repr)),
{
    let r0 = loop_rank(iv_coeff, op, bound, step, init);
    let fuel: nat = if r0 >= 0 {
        (r0 + 1) as nat
    } else {
        0nat
    };
    assert(loop_iv_at(init, step, 0nat) == init);
    let exit_trip = lemma_loop_bound_terminates_aux(
        iv_coeff,
        op,
        bound,
        init,
        step,
        min_repr,
        max_repr,
        0nat,
        fuel,
    );
    if matches!(kind, LoopKind::DoWhile) {
        assert forall|k: nat| 0 <= k <= exit_trip implies (min_repr <= #[trigger] loop_iv_at(
            init,
            step,
            k,
        ) + step <= max_repr) by {
            if k == 0 {
                assert(loop_iv_at(init, step, 0nat) == init);
            } else {
                let prev: nat = (k - 1) as nat;
                assert(prev < exit_trip);
                let iv_prev = loop_iv_at(init, step, prev);
                lemma_mul_is_distributive_add(step, prev as int, 1);
                lemma_mul_is_commutative(step, 1);
                assert(loop_iv_at(init, step, k) == iv_prev + step);
                assert(loop_cond_holds(iv_coeff, op, bound, iv_prev));
                assert(min_repr <= iv_prev <= max_repr);
                if matches!(op, CmpOp::Ne) {
                    lemma_ne_rank_nonneg(iv_coeff, bound, init, step, min_repr, max_repr, prev);
                }
            }
        }
    }
    exit_trip
}

proof fn lemma_ne_rank_nonneg(
    iv_coeff: int,
    bound: int,
    init: int,
    step: int,
    min_repr: int,
    max_repr: int,
    t: nat,
)
    requires
        iv_coeff > 0,
        step != 0,
        loop_rank(iv_coeff, CmpOp::Ne, bound, step, init) >= 0,
        forall|k: nat|
            0 <= k < t ==> (loop_cond_holds(
                iv_coeff,
                CmpOp::Ne,
                bound,
                #[trigger] loop_iv_at(init, step, k),
            ) && min_repr <= loop_iv_at(init, step, k) <= max_repr),
        forall|k: nat|
            ({
                let iv = #[trigger] loop_iv_at(init, step, k);
                let iv_next = iv + step;
                let v_curr = loop_rank(iv_coeff, CmpOp::Ne, bound, step, iv);
                let v_next = loop_rank(iv_coeff, CmpOp::Ne, bound, step, iv_next);
                min_repr <= iv <= max_repr && loop_cond_holds(iv_coeff, CmpOp::Ne, bound, iv)
                    && v_curr >= 0 ==> v_next >= 0
            }),
    ensures
        loop_rank(iv_coeff, CmpOp::Ne, bound, step, loop_iv_at(init, step, t)) >= 0,
    decreases t,
{
    if t == 0 {
        assert(loop_iv_at(init, step, 0nat) == init);
    } else {
        let prev: nat = (t - 1) as nat;
        lemma_ne_rank_nonneg(iv_coeff, bound, init, step, min_repr, max_repr, prev);
        let iv_prev = loop_iv_at(init, step, prev);
        lemma_mul_is_distributive_add(step, prev as int, 1);
        lemma_mul_is_commutative(step, 1);
        assert(loop_iv_at(init, step, t) == iv_prev + step);
    }
}

/// Verified soundness theorem for shifted `LoopBound.body_guard` on bottom-tested `DoWhile` loops:
/// - For `op == Ne`, `loop_rank >= 0` directly implies `iv_coeff * iv_k <= bound` (for `step > 0`)
///   or `iv_coeff * iv_k >= bound` (for `step < 0`) across every executed trip `0 <= k <= exit_trip`.
/// - For `op in {Lt, Le, Gt, Ge}`, if the shifted guard `iv_coeff * iv <op> bound + iv_coeff * step`
///   holds at `k = 0` (`init`), then it holds across every executed trip `0 <= k <= exit_trip`.
pub proof fn lemma_do_while_body_guard_sound(
    iv_coeff: int,
    op: CmpOp,
    bound: int,
    init: int,
    step: int,
    exit_trip: nat,
    k: nat,
)
    requires
        iv_coeff > 0,
        step != 0,
        !matches!(op, CmpOp::Eq),
        0 <= k <= exit_trip,
        forall|j: nat|
            0 <= j < exit_trip ==> loop_cond_holds(
                iv_coeff,
                op,
                bound,
                #[trigger] loop_iv_at(init, step, j),
            ),
        matches!(op, CmpOp::Ne) || loop_cond_holds(iv_coeff, op, bound + iv_coeff * step, init),
        !matches!(op, CmpOp::Ne) || loop_rank(
            iv_coeff,
            CmpOp::Ne,
            bound,
            step,
            loop_iv_at(init, step, k),
        ) >= 0,
    ensures
        matches!(op, CmpOp::Ne) ==> (if step > 0 {
            iv_coeff * loop_iv_at(init, step, k) <= bound
        } else {
            iv_coeff * loop_iv_at(init, step, k) >= bound
        }),
        !matches!(op, CmpOp::Ne) ==> loop_cond_holds(
            iv_coeff,
            op,
            bound + iv_coeff * step,
            loop_iv_at(init, step, k),
        ),
{
    if matches!(op, CmpOp::Ne) {
        let iv = loop_iv_at(init, step, k);
        assert(loop_rank(iv_coeff, CmpOp::Ne, bound, step, iv) >= 0);
    } else if k == 0 {
        lemma_mul_basics(step);
        assert(loop_iv_at(init, step, 0nat) == init);
    } else {
        let prev: nat = (k - 1) as nat;
        let iv_prev = loop_iv_at(init, step, prev);
        lemma_mul_is_distributive_add(step, prev as int, 1);
        lemma_mul_is_commutative(step, 1);
        assert(loop_iv_at(init, step, k) == iv_prev + step);
        lemma_mul_is_distributive_add(iv_coeff, iv_prev, step);
        assert(iv_coeff * loop_iv_at(init, step, k) == iv_coeff * iv_prev + iv_coeff * step);
        assert(loop_cond_holds(iv_coeff, op, bound, iv_prev));
    }
}

/// Evaluates an affine term list `sum_i (terms[i].coeff * env(terms[i].var_id))`.
pub open spec fn eval_linear_terms(terms: Seq<LinearTerm>, env: spec_fn(u32) -> int) -> int
    decreases terms.len(),
{
    if terms.len() == 0 {
        0
    } else {
        let last = terms.len() - 1;
        eval_linear_terms(terms.subrange(0, last), env) + (terms[last].coeff as int) * env(
            terms[last].var_id,
        )
    }
}

/// Evaluates a `LinearExpr` under symbolic variable valuation `env`.
pub open spec fn eval_linear_expr(e: LinearExpr, env: spec_fn(u32) -> int) -> int {
    (e.constant as int) + eval_linear_terms(e.terms@, env)
}

} // verus!
