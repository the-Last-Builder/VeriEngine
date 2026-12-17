//! Reduce canonical induction to affine endpoint checks and the shared loop theorem.
use super::arith_cert::{check_rows, ArithProofCert};
use super::ir::*;
use super::subst::push;
use super::vc_gen::validate_do_while_body_guard;
#[cfg(verus_only)]
use super::{
    arith_cert::context_holds,
    farkas::holds,
    validation::{env_with_var, is_do_while_body_guard, lemma_eval_do_while_body_guard_sound},
};
#[cfg(verus_only)]
use crate::{
    ir_aux::LoopKind,
    lifting::{
        eval_linear_expr, lemma_loop_bound_terminates, loop_cond_holds, loop_iv_at, loop_rank,
    },
    linear::eval_linear_cmp,
};
use vstd::prelude::*;

verus! {

pub open spec fn exit_safe(
    kind: GeneralLoopKind,
    b: LoopBound,
    env: spec_fn(u32) -> int,
    exit: nat,
) -> bool {
    let init = eval_linear_expr(b.init, env);
    let limit = eval_linear_expr(b.bound, env);
    let step = b.step as int;
    let last = loop_iv_at(init, step, exit);
    &&& (forall|k: nat|
        k < exit ==> loop_cond_holds(
            b.iv_coeff as int,
            b.op,
            limit,
            #[trigger] loop_iv_at(init, step, k),
        ) && b.min_repr <= loop_iv_at(init, step, k) <= b.max_repr)
    &&& b.min_repr <= last <= b.max_repr
    &&& !loop_cond_holds(b.iv_coeff as int, b.op, limit, last)
    &&& (kind == GeneralLoopKind::DoWhile ==> forall|k: nat|
        k <= exit ==> b.min_repr <= #[trigger] loop_iv_at(init, step, k) + step <= b.max_repr)
    &&& (match b.body_guard {
        Some(guard) => forall|k: nat|
            k <= exit ==> eval_linear_cmp(
                guard,
                env_with_var(env, b.iv_var_id, #[trigger] loop_iv_at(init, step, k)),
            ),
        None => true,
    })
}

pub open spec fn terminates(kind: GeneralLoopKind, b: LoopBound, env: spec_fn(u32) -> int) -> bool {
    exists|exit: nat| #[trigger] exit_safe(kind, b, env, exit)
}

spec fn endpoints(kind: GeneralLoopKind, b: LoopBound, env: spec_fn(u32) -> int) -> bool {
    let init = eval_linear_expr(b.init, env);
    let limit = eval_linear_expr(b.bound, env);
    let delta = if kind == GeneralLoopKind::DoWhile {
        b.step as int
    } else {
        0
    };
    let high = b.max_repr - delta;
    let low = b.min_repr - delta;
    &&& b.min_repr <= init <= b.max_repr
    &&& b.min_repr <= init + delta <= b.max_repr
    &&& (match b.op {
        CmpOp::Lt => b.step > 0 && limit <= high - b.step + 1,
        CmpOp::Le => b.step > 0 && limit <= high - b.step,
        CmpOp::Gt => b.step < 0 && low - b.step - 1 <= limit,
        CmpOp::Ge => b.step < 0 && low - b.step <= limit,
        CmpOp::Ne => (b.step == 1 && init <= limit <= high) || (b.step == -1 && low <= limit
            <= init),
        CmpOp::Eq => false,
    })
    &&& (b.body_guard is Some ==> loop_cond_holds(1, b.op, limit + b.step, init))
}

proof fn lemma_exit(kind: GeneralLoopKind, b: LoopBound, env: spec_fn(u32) -> int)
    requires
        b.iv_coeff == 1,
        endpoints(kind, b, env),
        expr_free_of_var_spec(&b.bound, b.iv_var_id),
        match b.body_guard {
            Some(bg) => kind == GeneralLoopKind::DoWhile && b.op != CmpOp::Ne
                && is_do_while_body_guard(b, bg),
            None => true,
        },
    ensures
        terminates(kind, b, env),
{
    let knd = match kind {
        GeneralLoopKind::While => LoopKind::While,
        GeneralLoopKind::DoWhile => LoopKind::DoWhile,
    };
    let init = eval_linear_expr(b.init, env);
    let limit = eval_linear_expr(b.bound, env);
    let s = b.step as int;
    assert forall|k: nat|
        ({
            let v = #[trigger] loop_iv_at(init, s, k);
            let rank = loop_rank(1, b.op, limit, s, v);
            let next_rank = loop_rank(1, b.op, limit, s, v + s);
            b.min_repr <= v <= b.max_repr && loop_cond_holds(1, b.op, limit, v) && (b.op
                != CmpOp::Ne || rank >= 0) ==> next_rank < rank && rank >= 0 && b.min_repr <= v + s
                <= b.max_repr && (knd != LoopKind::DoWhile || b.min_repr <= v + s + s <= b.max_repr)
                && (b.op != CmpOp::Ne || next_rank >= 0)
        }) by {}
    let exit = lemma_loop_bound_terminates(
        knd,
        1,
        b.op,
        limit,
        init,
        s,
        b.min_repr as int,
        b.max_repr as int,
    );
    if let Some(bg) = b.body_guard {
        assert forall|k: nat| k <= exit implies eval_linear_cmp(
            bg,
            env_with_var(env, b.iv_var_id, #[trigger] loop_iv_at(init, s, k)),
        ) by {
            lemma_eval_do_while_body_guard_sound(b, bg, env, exit, k);
        }
    }
    assert(exit_safe(kind, b, env, exit));
}

/// Two initial-value checks and one limit check suffice for monotone comparisons. A
/// unit-stride `!=` loop also proves its initial direction to prevent skipping the exit.
pub(super) fn check_loop(
    ctx: &ArithContext,
    guards: &Vec<LinearCmp>,
    kind: GeneralLoopKind,
    b: &LoopBound,
    cert: &ArithProofCert,
) -> (ok: bool)
    ensures
        ok ==> forall|env: spec_fn(u32) -> int|
            context_holds(*ctx, env) && holds(guards@, env) ==> #[trigger] terminates(
                kind,
                *b,
                env,
            ),
{
    if b.iv_coeff != 1 || b.step == 0 || !b.bound.free_of_var(b.iv_var_id) || !b.init.free_of_var(
        b.iv_var_id,
    ) {
        return false;
    }
    let delta = if matches!(kind,GeneralLoopKind::DoWhile) {
        b.step as i128
    } else {
        0i128
    };
    let up = b.step > 0;
    let low = b.min_repr as i128 - if up {
        0i128
    } else {
        delta
    };
    let high = b.max_repr as i128 - if up {
        delta
    } else {
        0i128
    };
    if low > high {
        return false;
    }
    let mut rows = Vec::new();
    push(
        &mut rows,
        LinearCmp { lhs: LinearExpr::constant(low as i64), op: CmpOp::Le, rhs: b.init.duplicate() },
    );
    push(
        &mut rows,
        LinearCmp {
            lhs: b.init.duplicate(),
            op: CmpOp::Le,
            rhs: LinearExpr::constant(high as i64),
        },
    );
    let cap = match b.op {
        CmpOp::Lt if up => high - b.step as i128 + 1,
        CmpOp::Le if up => high - b.step as i128,
        CmpOp::Gt if !up => low - b.step as i128 - 1,
        CmpOp::Ge if !up => low - b.step as i128,
        CmpOp::Ne if b.step == 1 || b.step == -1 => if up {
            high
        } else {
            low
        },
        _ => return false,
    };
    if cap < i64::MIN as i128 || cap > i64::MAX as i128 {
        return false;
    }
    let direction = if up {
        CmpOp::Le
    } else {
        CmpOp::Ge
    };
    push(
        &mut rows,
        LinearCmp {
            lhs: b.bound.duplicate(),
            op: direction,
            rhs: LinearExpr::constant(cap as i64),
        },
    );
    if matches!(b.op,CmpOp::Ne) {
        push(
            &mut rows,
            LinearCmp { lhs: b.init.duplicate(), op: direction, rhs: b.bound.duplicate() },
        );
    }
    if let Some(bg) = &b.body_guard {
        if !matches!(kind,GeneralLoopKind::DoWhile) || matches!(b.op,CmpOp::Ne)
            || !validate_do_while_body_guard(b, bg) {
            return false;
        }
        push(&mut rows, LinearCmp { lhs: b.init.duplicate(), op: b.op, rhs: bg.rhs.duplicate() });
    }
    if !check_rows(ctx, guards, &rows, cert) {
        return false;
    }
    proof {
        assert forall|env: spec_fn(u32) -> int|
            context_holds(*ctx, env) && holds(guards@, env) implies #[trigger] terminates(
            kind,
            *b,
            env,
        ) by {
            assert(holds(rows@, env));
            assert(endpoints(kind, *b, env));
            lemma_exit(kind, *b, env);
        }
    }
    true
}

} // verus!
