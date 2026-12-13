//! Verified `sm_120a` collective lifting, ITS sub-warp partition closure, warp-level MMA
//! fragment/scale bijection, accumulator dtype soundness, and online-softmax rescaling theorems.
#[cfg(verus_only)]
use crate::ir::{expr_free_of_var_spec, linear_expr_eq};
use crate::ir::{
    CheckDomain, CmpOp, DType, LinearCmp, LinearExpr, LinearTerm, LoopBound, LoopKind, MmaKind,
    Violation, ViolationKind,
};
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
) -> (res: Result<(), Violation>)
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
            Violation {
                domain: CheckDomain::Sync,
                kind: ViolationKind::ShuffleMaskMismatch,
                site_id,
            },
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

/// Workstation Blackwell (`sm_120a`) block-scaled MMA `sfa` row mapping: `group + (lane & 1) * 8`.
pub open spec fn mma_sm120_sfa_row(lane: int) -> int {
    (lane / 4) + (lane % 2) * 8
}

/// Workstation Blackwell (`sm_120a`) block-scaled MMA `sfb` column mapping: `group`.
pub open spec fn mma_sm120_sfb_col(lane: int) -> int {
    lane / 4
}

/// Predicate witnessing full `sfa`/`sfb` lane coverage for row `r in 0..16` and col `c in 0..8`.
pub open spec fn mma_sm120_scale_covered(row: int, col: int) -> bool {
    let l_sfa = (row % 8) * 4 + (row / 8);
    let l_sfb = col * 4;
    0 <= l_sfa < 32 && mma_sm120_sfa_row(l_sfa) == row && 0 <= l_sfb < 32 && mma_sm120_sfb_col(
        l_sfb,
    ) == col
}

pub proof fn lemma_mma_sm120_scale_coverage(row: int, col: int)
    requires
        0 <= row < 16,
        0 <= col < 8,
    ensures
        mma_sm120_scale_covered(row, col),
{
}

/// Unbiased base-2 exponent decoded from an `ue8m0` scale byte (`raw - 127`).
/// `raw == 0` decodes to `-127` (`2^-127 > 0`), NEVER zero.
pub open spec fn ue8m0_exponent(raw: int) -> int {
    raw - 127
}

/// Valid accumulator dtype policy per `sm_120a` MMA instruction kind:
/// `M16N8K16F16` permits `F16 | F32`; BF16 and block-scaled FP8/FP4 require `F32` to prevent
/// unscaled E4M3 (`448 * 448 = 200_704 > 65_504`) FP16 accumulation overflow.
pub open spec fn mma_acc_dtype_valid(kind: MmaKind, acc_dtype: DType) -> bool {
    match kind {
        MmaKind::M16N8K16F16 => matches!(acc_dtype, DType::F16 | DType::F32),
        MmaKind::M16N8K16Bf16
        | MmaKind::M16N8K32Fp8 { .. }
        | MmaKind::M16N8K32MxFp8
        | MmaKind::M16N8K64NvFp4 => matches!(acc_dtype, DType::F32),
    }
}

/// Verified executable check for warp-level MMA mask, accumulator precision, and scale coverage.
pub fn check_mma_collective(
    kind: MmaKind,
    membermask: u32,
    active_lanes_mask: u32,
    acc_dtype: DType,
    site_id: u32,
) -> (res: Result<(), Violation>)
    ensures
        res is Ok <==> (membermask == active_lanes_mask && membermask == 0xffff_ffffu32
            && mma_acc_dtype_valid(kind, acc_dtype)),
        res is Ok ==> (forall|r: int, c: int|
            0 <= r < 16 && 0 <= c < 8 ==> #[trigger] mma_m16n8_d_roundtrip(r, c)),
        res is Ok && kind.requires_sm120a() ==> (forall|r: int, c: int|
            0 <= r < 16 && 0 <= c < 8 ==> #[trigger] mma_sm120_scale_covered(r, c))
            && ue8m0_exponent(0) == -127,
{
    if membermask != active_lanes_mask || membermask != 0xffff_ffffu32 {
        return Err(
            Violation {
                domain: CheckDomain::Sync,
                kind: ViolationKind::CollectiveMaskMismatch,
                site_id,
            },
        );
    }
    let acc_ok = match kind {
        MmaKind::M16N8K16F16 => matches!(acc_dtype, DType::F16 | DType::F32),
        MmaKind::M16N8K16Bf16
        | MmaKind::M16N8K32Fp8 { .. }
        | MmaKind::M16N8K32MxFp8
        | MmaKind::M16N8K64NvFp4 => matches!(acc_dtype, DType::F32),
    };
    if !acc_ok {
        return Err(
            Violation {
                domain: CheckDomain::Numerics,
                kind: ViolationKind::InvalidMmaAccumulatorDtype,
                site_id,
            },
        );
    }
    proof {
        assert forall|r: int, c: int|
            0 <= r < 16 && 0 <= c < 8 implies #[trigger] mma_m16n8_d_roundtrip(r, c) by {
            lemma_mma_m16n8_d_bijection(0, 0, r, c);
        }
        if kind.requires_sm120a() {
            assert forall|r: int, c: int|
                0 <= r < 16 && 0 <= c < 8 implies #[trigger] mma_sm120_scale_covered(r, c) by {
                lemma_mma_sm120_scale_coverage(r, c);
            }
            assert(ue8m0_exponent(0) == -127);
        }
    }
    Ok(())
}

/// Verified algebraic soundness theorem for streaming online-softmax rescaling, backing
/// `verikernel`'s quantifier-free ground `QF_UFNRA` attention verification step.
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

/// Evaluates a `LinearCmp` under symbolic variable valuation `env`.
pub open spec fn eval_linear_cmp(c: LinearCmp, env: spec_fn(u32) -> int) -> bool {
    let l = eval_linear_expr(c.lhs, env);
    let r = eval_linear_expr(c.rhs, env);
    match c.op {
        CmpOp::Eq => l == r,
        CmpOp::Ne => l != r,
        CmpOp::Lt => l < r,
        CmpOp::Le => l <= r,
        CmpOp::Gt => l > r,
        CmpOp::Ge => l >= r,
    }
}

/// Environment update setting `var_id` to `val`.
pub open spec fn env_with_var(env: spec_fn(u32) -> int, var_id: u32, val: int) -> spec_fn(
    u32,
) -> int {
    |v: u32|
        if v == var_id {
            val
        } else {
            env(v)
        }
}

proof fn lemma_eval_linear_terms_indep_of_var(
    terms: Seq<LinearTerm>,
    var_id: u32,
    env: spec_fn(u32) -> int,
    val: int,
)
    requires
        forall|i: int| #![trigger terms[i]] 0 <= i < terms.len() ==> terms[i].var_id != var_id,
    ensures
        eval_linear_terms(terms, env_with_var(env, var_id, val)) == eval_linear_terms(terms, env),
    decreases terms.len(),
{
    if terms.len() > 0 {
        let last = terms.len() - 1;
        let prefix = terms.subrange(0, last);
        assert forall|i: int| #![trigger prefix[i]] 0 <= i < prefix.len() implies prefix[i].var_id
            != var_id by {
            assert(prefix[i] == terms[i]);
        }
        lemma_eval_linear_terms_indep_of_var(prefix, var_id, env, val);
        assert(terms[last].var_id != var_id);
        assert(env_with_var(env, var_id, val)(terms[last].var_id) == env(terms[last].var_id));
    }
}

/// Structural specification of a certified shifted `LoopKind::DoWhile` body guard for `b`.
pub open spec fn is_do_while_body_guard(b: LoopBound, bg: LinearCmp) -> bool {
    b.iv_coeff > 0 && b.step != 0 && !matches!(b.op, CmpOp::Eq) && bg.lhs.constant == 0
        && bg.lhs.terms@.len() == 1 && bg.lhs.terms@[0] == (LinearTerm {
        coeff: b.iv_coeff,
        var_id: b.iv_var_id,
        scope: b.iv_scope,
    }) && if matches!(b.op, CmpOp::Ne) {
        bg.op == (if b.step > 0 {
            CmpOp::Le
        } else {
            CmpOp::Ge
        }) && linear_expr_eq(bg.rhs, b.bound)
    } else {
        bg.op == b.op && bg.rhs.terms@ == b.bound.terms@ && (bg.rhs.constant as int) == (
        b.bound.constant as int) + (b.iv_coeff as int) * (b.step as int)
    }
}

/// Semantic soundness predicate stating that `bg` evaluates to `true` on trip `k` (`0 <= k <= exit_trip`)
/// whenever prior trips `0 <= j < exit_trip` satisfied the loop latch condition and trip `0`
/// satisfied the base condition.
pub open spec fn do_while_guard_holds_on_trip(
    b: LoopBound,
    bg: LinearCmp,
    env: spec_fn(u32) -> int,
    exit_trip: nat,
    k: nat,
) -> bool {
    let init_v = eval_linear_expr(b.init, env);
    let bound_v = eval_linear_expr(b.bound, env);
    (0 <= k <= exit_trip && (forall|j: nat|
        0 <= j < exit_trip ==> loop_cond_holds(
            b.iv_coeff as int,
            b.op,
            bound_v,
            #[trigger] loop_iv_at(init_v, b.step as int, j),
        )) && (matches!(b.op, CmpOp::Ne) || loop_cond_holds(
        b.iv_coeff as int,
        b.op,
        bound_v + (b.iv_coeff as int) * (b.step as int),
        init_v,
    )) && (!matches!(b.op, CmpOp::Ne) || loop_rank(
        b.iv_coeff as int,
        CmpOp::Ne,
        bound_v,
        b.step as int,
        loop_iv_at(init_v, b.step as int, k),
    ) >= 0)) ==> eval_linear_cmp(
        bg,
        env_with_var(env, b.iv_var_id, loop_iv_at(init_v, b.step as int, k)),
    )
}

/// Bridges `is_do_while_body_guard` to `lemma_do_while_body_guard_sound` under `eval_linear_cmp`.
pub proof fn lemma_eval_do_while_body_guard_sound(
    b: LoopBound,
    bg: LinearCmp,
    env: spec_fn(u32) -> int,
    exit_trip: nat,
    k: nat,
)
    requires
        is_do_while_body_guard(b, bg),
        expr_free_of_var_spec(&b.bound, b.iv_var_id),
    ensures
        do_while_guard_holds_on_trip(b, bg, env, exit_trip, k),
{
    let init_v = eval_linear_expr(b.init, env);
    let bound_v = eval_linear_expr(b.bound, env);
    if 0 <= k <= exit_trip && (forall|j: nat|
        0 <= j < exit_trip ==> loop_cond_holds(
            b.iv_coeff as int,
            b.op,
            bound_v,
            #[trigger] loop_iv_at(init_v, b.step as int, j),
        )) && (matches!(b.op, CmpOp::Ne) || loop_cond_holds(
        b.iv_coeff as int,
        b.op,
        bound_v + (b.iv_coeff as int) * (b.step as int),
        init_v,
    )) && (!matches!(b.op, CmpOp::Ne) || loop_rank(
        b.iv_coeff as int,
        CmpOp::Ne,
        bound_v,
        b.step as int,
        loop_iv_at(init_v, b.step as int, k),
    ) >= 0) {
        let iv_k = loop_iv_at(init_v, b.step as int, k);
        let env_k = env_with_var(env, b.iv_var_id, iv_k);
        lemma_do_while_body_guard_sound(
            b.iv_coeff as int,
            b.op,
            bound_v,
            init_v,
            b.step as int,
            exit_trip,
            k,
        );
        assert(bg.lhs.terms@.len() == 1);
        assert(bg.lhs.terms@.subrange(0, 0) =~= Seq::<LinearTerm>::empty());
        assert(env_k(b.iv_var_id) == iv_k);
        assert(eval_linear_terms(bg.lhs.terms@, env_k) == eval_linear_terms(
            bg.lhs.terms@.subrange(0, 0),
            env_k,
        ) + (bg.lhs.terms@[0].coeff as int) * env_k(bg.lhs.terms@[0].var_id));
        assert(eval_linear_expr(bg.lhs, env_k) == (b.iv_coeff as int) * iv_k);
        lemma_eval_linear_terms_indep_of_var(b.bound.terms@, b.iv_var_id, env, iv_k);
        assert(eval_linear_terms(bg.rhs.terms@, env_k) == eval_linear_terms(b.bound.terms@, env));
    }
}

proof fn lemma_i64_mul_fits_i128(a: i64, b: i64)
    requires
        a > 0,
    ensures
        (i128::MIN as int) <= (a as int) * (b as int) <= (i128::MAX as int),
{
    if b >= 0 {
        lemma_mul_inequality(a as int, i64::MAX as int, b as int);
        lemma_mul_is_commutative(i64::MAX as int, b as int);
        lemma_mul_inequality(b as int, i64::MAX as int, i64::MAX as int);
    } else {
        let nb: int = -(b as int);
        assert(0 < nb <= -(i64::MIN as int));
        lemma_mul_inequality(a as int, i64::MAX as int, nb);
        lemma_mul_is_commutative(i64::MAX as int, nb);
        lemma_mul_inequality(nb, -(i64::MIN as int), i64::MAX as int);
        lemma_mul_is_distributive_add(a as int, b as int, nb);
        assert((b as int) + nb == 0);
        lemma_mul_basics(a as int);
        assert((a as int) * (b as int) + (a as int) * nb == 0);
    }
}

/// Verified executable constructor for a certified `LoopKind::DoWhile` body guard.
/// Proves structural conformance (`is_do_while_body_guard`) and full trip soundness via
/// `lemma_do_while_body_guard_sound`.
pub fn synthesize_do_while_body_guard(b: &LoopBound) -> (res: Option<LinearCmp>)
    ensures
        match res {
            Some(bg) => is_do_while_body_guard(*b, bg) && (expr_free_of_var_spec(
                &b.bound,
                b.iv_var_id,
            ) ==> (forall|env: spec_fn(u32) -> int, exit_trip: nat, k: nat| #[trigger]
                do_while_guard_holds_on_trip(*b, bg, env, exit_trip, k))),
            None => true,
        },
{
    if b.iv_coeff <= 0 || b.step == 0 || matches!(b.op, CmpOp::Eq) {
        return None;
    }
    let mut lhs_terms: Vec<LinearTerm> = Vec::new();
    lhs_terms.push(LinearTerm { coeff: b.iv_coeff, var_id: b.iv_var_id, scope: b.iv_scope });
    let lhs = LinearExpr { terms: lhs_terms, constant: 0 };
    let guard = if matches!(b.op, CmpOp::Ne) {
        let op = if b.step > 0 {
            CmpOp::Le
        } else {
            CmpOp::Ge
        };
        LinearCmp { lhs, op, rhs: b.bound.duplicate() }
    } else {
        proof {
            lemma_i64_mul_fits_i128(b.iv_coeff, b.step);
        }
        let shift_wide: i128 = (b.iv_coeff as i128) * (b.step as i128);
        if shift_wide < (i64::MIN as i128) || shift_wide > (i64::MAX as i128) {
            return None;
        }
        let shifted_wide: i128 = (b.bound.constant as i128) + shift_wide;
        if shifted_wide < (i64::MIN as i128) || shifted_wide > (i64::MAX as i128) {
            return None;
        }
        let shifted_const: i64 = shifted_wide as i64;
        let mut rhs_terms: Vec<LinearTerm> = Vec::new();
        let mut i: usize = 0;
        while i < b.bound.terms.len()
            invariant
                0 <= i <= b.bound.terms@.len(),
                rhs_terms@.len() == i,
                forall|j: int| 0 <= j < i ==> #[trigger] rhs_terms@[j] == b.bound.terms@[j],
            decreases b.bound.terms@.len() - i,
        {
            rhs_terms.push(b.bound.terms[i]);
            i = i + 1;
        }
        proof {
            assert(rhs_terms@ =~= b.bound.terms@);
        }
        let rhs = LinearExpr { terms: rhs_terms, constant: shifted_const };
        LinearCmp { lhs, op: b.op, rhs }
    };
    proof {
        assert(is_do_while_body_guard(*b, guard));
        if expr_free_of_var_spec(&b.bound, b.iv_var_id) {
            assert forall|env: spec_fn(u32) -> int, exit_trip: nat, k: nat| #[trigger]
                do_while_guard_holds_on_trip(*b, guard, env, exit_trip, k) by {
                lemma_eval_do_while_body_guard_sound(*b, guard, env, exit_trip, k);
            }
        }
    }
    Some(guard)
}

} // verus!
