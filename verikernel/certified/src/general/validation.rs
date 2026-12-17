//! Structured loop, collective and cross-rank checks for the general IR.
use super::ir::*;
#[cfg(verus_only)]
use crate::lifting::{
    eval_linear_expr, eval_linear_terms, lemma_do_while_body_guard_sound,
    lemma_mma_m16n8_d_bijection, loop_cond_holds, loop_iv_at, loop_rank, mma_m16n8_d_roundtrip,
};
#[cfg(verus_only)]
use crate::linear::eval_linear_cmp;
#[cfg(verus_only)]
use vstd::arithmetic::mul::{
    lemma_mul_basics, lemma_mul_inequality, lemma_mul_is_commutative, lemma_mul_is_distributive_add,
};
use vstd::prelude::*;

verus! {

/// Cross-rank `.sys` release-acquire barrier epoch progress obligation.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub struct CrossRankBarrierEpoch {
    pub kind: CrossRankSyncKind,
    pub target_sm: TargetArch,
    pub world_uniform: bool,
    pub scope: AtomicScope,
    pub is_release: bool,
    pub is_acquire: bool,
    pub prev_epoch_step: u32,
    pub arrived_step: u32,
    pub waited_step: u32,
    pub lanes_match_world: bool,
    pub in_elect_one: bool,
    pub uses_multicast_channel: bool,
}

/// Well-formedness and deadlock-freedom specification for a single cross-rank `.sys` barrier epoch.
pub open spec fn spec_cross_rank_barrier_progress(ep: CrossRankBarrierEpoch) -> bool {
    ep.world_uniform && matches!(ep.scope, AtomicScope::Sys) && ep.is_release && ep.is_acquire
        && ep.arrived_step == ep.waited_step && ep.waited_step > ep.prev_epoch_step
        && match ep.kind {
        CrossRankSyncKind::WarpParallelMailbox => ep.lanes_match_world
            && !ep.uses_multicast_channel,
        CrossRankSyncKind::ElectedMulticastCounter => ep.in_elect_one
            && matches!(ep.target_sm,TargetArch::Sm90a) && ep.uses_multicast_channel,
    }
}

/// Executable Verus-verified checker for cross-rank `.sys` barrier progress and SPMD arrival
/// completeness.
pub fn check_cross_rank_barrier_progress(ep: &CrossRankBarrierEpoch) -> (res: bool)
    ensures
        res == spec_cross_rank_barrier_progress(*ep),
{
    if !ep.world_uniform || !matches!(ep.scope, AtomicScope::Sys) || !ep.is_release
        || !ep.is_acquire || ep.arrived_step != ep.waited_step || ep.waited_step
        <= ep.prev_epoch_step {
        return false;
    }
    match ep.kind {
        CrossRankSyncKind::WarpParallelMailbox => ep.lanes_match_world
            && !ep.uses_multicast_channel,
        CrossRankSyncKind::ElectedMulticastCounter => ep.in_elect_one
            && matches!(ep.target_sm,TargetArch::Sm90a) && ep.uses_multicast_channel,
    }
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

/// Structural specification of a certified shifted `GeneralLoopKind::DoWhile` body guard for `b`.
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

/// Verified executable constructor for a certified `GeneralLoopKind::DoWhile` body guard.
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
