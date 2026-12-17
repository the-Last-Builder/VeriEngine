//! Reduction congruence lemmas, shared structural congruence combinators, flat sequence
//! algebra, and certified bitwise canonicalization (`canonicalize_bitwise_core`).
use super::math::*;
use crate::numerics::rat::*;
#[cfg(verus_only)]
use vstd::arithmetic::mul::lemma_mul_basics;
use vstd::prelude::*;

verus! {

broadcast use group_rat_wf;
// ============================================================================
// 1. Reduction Congruence & Algebraic Reduction Lemmas
// ============================================================================

pub proof fn lemma_eval_reduce_sum_congr(
    var_id: u32,
    lo: int,
    hi: int,
    b1: CoreMathExpr,
    b2: CoreMathExpr,
    env: MathEnv,
)
    requires
        math_env_wf(env),
        var_id != CORE_LOG2E_ATOM_ID,
        forall|i: int| lo <= i < hi ==> expr_wf(&b1, #[trigger] env_bind(env, var_id, i)),
        forall|i: int| lo <= i < hi ==> expr_wf(&b2, #[trigger] env_bind(env, var_id, i)),
        forall|i: int|
            lo <= i < hi ==> rat_eq(
                eval_math(&b1, #[trigger] env_bind(env, var_id, i)),
                eval_math(&b2, env_bind(env, var_id, i)),
            ),
    ensures
        rat_eq(eval_reduce_sum(var_id, lo, hi, b1, env), eval_reduce_sum(var_id, lo, hi, b2, env)),
    decreases
            (1int + if hi > lo {
                hi - lo
            } else {
                0int
            }),
{
    if hi <= lo {
        reveal(rat_eq);
    } else {
        let last = hi - 1;
        let el = env_bind(env, var_id, last);
        lemma_env_bind_wf(env, var_id, last);
        lemma_eval_reduce_sum_congr(var_id, lo, last, b1, b2, env);
        let s1 = CoreMathExpr::ReduceSum { var_id, lo: 0, hi: 0, body: Box::new(b1) };
        let _ = s1;
        lemma_eval_math_wf(&b1, el);
        lemma_eval_math_wf(&b2, el);
        lemma_reduce_sum_val_wf(var_id, lo, last, b1, env);
        lemma_reduce_sum_val_wf(var_id, lo, last, b2, env);
        lemma_rat_add_congr(
            eval_reduce_sum(var_id, lo, last, b1, env),
            eval_reduce_sum(var_id, lo, last, b2, env),
            eval_math(&b1, el),
            eval_math(&b2, el),
        );
    }
}

pub proof fn lemma_reduce_sum_val_wf(
    var_id: u32,
    lo: int,
    hi: int,
    body: CoreMathExpr,
    env: MathEnv,
)
    requires
        math_env_wf(env),
        var_id != CORE_LOG2E_ATOM_ID,
        forall|i: int| lo <= i < hi ==> expr_wf(&body, #[trigger] env_bind(env, var_id, i)),
    ensures
        rat_wf(eval_reduce_sum(var_id, lo, hi, body, env)),
    decreases
            (1int + if hi > lo {
                hi - lo
            } else {
                0int
            }),
{
    if hi > lo {
        lemma_reduce_sum_val_wf(var_id, lo, hi - 1, body, env);
        lemma_env_bind_wf(env, var_id, hi - 1);
        lemma_eval_math_wf(&body, env_bind(env, var_id, hi - 1));
    }
}

pub proof fn lemma_reduce_max_val_wf(
    var_id: u32,
    lo: int,
    hi: int,
    body: CoreMathExpr,
    env: MathEnv,
)
    requires
        math_env_wf(env),
        var_id != CORE_LOG2E_ATOM_ID,
        lo < hi,
        forall|i: int| lo <= i < hi ==> expr_wf(&body, #[trigger] env_bind(env, var_id, i)),
    ensures
        rat_wf(eval_reduce_max(var_id, lo, hi, body, env)),
    decreases
            (1int + if hi > lo {
                hi - lo
            } else {
                0int
            }),
{
    if hi <= lo + 1 {
        lemma_env_bind_wf(env, var_id, lo);
        lemma_eval_math_wf(&body, env_bind(env, var_id, lo));
    } else {
        lemma_reduce_max_val_wf(var_id, lo, hi - 1, body, env);
        lemma_env_bind_wf(env, var_id, hi - 1);
        lemma_eval_math_wf(&body, env_bind(env, var_id, hi - 1));
    }
}

pub proof fn lemma_reduce_min_val_wf(
    var_id: u32,
    lo: int,
    hi: int,
    body: CoreMathExpr,
    env: MathEnv,
)
    requires
        math_env_wf(env),
        var_id != CORE_LOG2E_ATOM_ID,
        lo < hi,
        forall|i: int| lo <= i < hi ==> expr_wf(&body, #[trigger] env_bind(env, var_id, i)),
    ensures
        rat_wf(eval_reduce_min(var_id, lo, hi, body, env)),
    decreases
            (1int + if hi > lo {
                hi - lo
            } else {
                0int
            }),
{
    if hi <= lo + 1 {
        lemma_env_bind_wf(env, var_id, lo);
        lemma_eval_math_wf(&body, env_bind(env, var_id, lo));
    } else {
        lemma_reduce_min_val_wf(var_id, lo, hi - 1, body, env);
        lemma_env_bind_wf(env, var_id, hi - 1);
        lemma_eval_math_wf(&body, env_bind(env, var_id, hi - 1));
    }
}

pub proof fn lemma_eval_reduce_max_congr(
    var_id: u32,
    lo: int,
    hi: int,
    b1: CoreMathExpr,
    b2: CoreMathExpr,
    env: MathEnv,
)
    requires
        math_env_wf(env),
        var_id != CORE_LOG2E_ATOM_ID,
        lo < hi,
        forall|i: int| lo <= i < hi ==> expr_wf(&b1, #[trigger] env_bind(env, var_id, i)),
        forall|i: int| lo <= i < hi ==> expr_wf(&b2, #[trigger] env_bind(env, var_id, i)),
        forall|i: int|
            lo <= i < hi ==> rat_eq(
                eval_math(&b1, #[trigger] env_bind(env, var_id, i)),
                eval_math(&b2, env_bind(env, var_id, i)),
            ),
    ensures
        rat_eq(eval_reduce_max(var_id, lo, hi, b1, env), eval_reduce_max(var_id, lo, hi, b2, env)),
    decreases
            (1int + if hi > lo {
                hi - lo
            } else {
                0int
            }),
{
    if hi <= lo + 1 {
        assert(env_bind(env, var_id, lo) == env_bind(env, var_id, lo));
    } else {
        let last = hi - 1;
        let el = env_bind(env, var_id, last);
        lemma_env_bind_wf(env, var_id, last);
        lemma_eval_reduce_max_congr(var_id, lo, last, b1, b2, env);
        lemma_reduce_max_val_wf(var_id, lo, last, b1, env);
        lemma_reduce_max_val_wf(var_id, lo, last, b2, env);
        lemma_eval_math_wf(&b1, el);
        lemma_eval_math_wf(&b2, el);
        lemma_rat_max_congr(
            eval_reduce_max(var_id, lo, last, b1, env),
            eval_reduce_max(var_id, lo, last, b2, env),
            eval_math(&b1, el),
            eval_math(&b2, el),
        );
    }
}

pub proof fn lemma_eval_reduce_min_congr(
    var_id: u32,
    lo: int,
    hi: int,
    b1: CoreMathExpr,
    b2: CoreMathExpr,
    env: MathEnv,
)
    requires
        math_env_wf(env),
        var_id != CORE_LOG2E_ATOM_ID,
        lo < hi,
        forall|i: int| lo <= i < hi ==> expr_wf(&b1, #[trigger] env_bind(env, var_id, i)),
        forall|i: int| lo <= i < hi ==> expr_wf(&b2, #[trigger] env_bind(env, var_id, i)),
        forall|i: int|
            lo <= i < hi ==> rat_eq(
                eval_math(&b1, #[trigger] env_bind(env, var_id, i)),
                eval_math(&b2, env_bind(env, var_id, i)),
            ),
    ensures
        rat_eq(eval_reduce_min(var_id, lo, hi, b1, env), eval_reduce_min(var_id, lo, hi, b2, env)),
    decreases
            (1int + if hi > lo {
                hi - lo
            } else {
                0int
            }),
{
    if hi <= lo + 1 {
        assert(env_bind(env, var_id, lo) == env_bind(env, var_id, lo));
    } else {
        let last = hi - 1;
        let el = env_bind(env, var_id, last);
        lemma_env_bind_wf(env, var_id, last);
        lemma_eval_reduce_min_congr(var_id, lo, last, b1, b2, env);
        lemma_reduce_min_val_wf(var_id, lo, last, b1, env);
        lemma_reduce_min_val_wf(var_id, lo, last, b2, env);
        lemma_eval_math_wf(&b1, el);
        lemma_eval_math_wf(&b2, el);
        lemma_rat_min_congr(
            eval_reduce_min(var_id, lo, last, b1, env),
            eval_reduce_min(var_id, lo, last, b2, env),
            eval_math(&b1, el),
            eval_math(&b2, el),
        );
    }
}

pub proof fn lemma_eval_reduce_sum_zero(var_id: u32, lo: int, hi: int, c: CoreRat, env: MathEnv)
    requires
        math_env_wf(env),
        var_id != CORE_LOG2E_ATOM_ID,
        core_rat_wf(c),
        c.num == 0,
    ensures
        rat_eq(eval_reduce_sum(var_id, lo, hi, CoreMathExpr::Const(c), env), rat_zero()),
    decreases
            (1int + if hi > lo {
                hi - lo
            } else {
                0int
            }),
{
    if hi <= lo {
        reveal(rat_eq);
    } else {
        let last = hi - 1;
        let body = CoreMathExpr::Const(c);
        lemma_eval_reduce_sum_zero(var_id, lo, last, c, env);
        assert forall|i: int| lo <= i < hi implies expr_wf(
            &body,
            #[trigger] env_bind(env, var_id, i),
        ) by {}
        lemma_reduce_sum_val_wf(var_id, lo, last, body, env);
        lemma_reduce_sum_val_wf(var_id, lo, hi, body, env);
        assert(rat_eq(core_rat_to_spec(c), rat_zero())) by {
            reveal(rat_eq);
            lemma_mul_basics(c.den as int);
        }
        assert(eval_math(&body, env_bind(env, var_id, last)) == core_rat_to_spec(c));
        assert(eval_reduce_sum(var_id, lo, hi, body, env) == rat_add(
            eval_reduce_sum(var_id, lo, last, body, env),
            core_rat_to_spec(c),
        ));
        lemma_rat_add_congr(
            eval_reduce_sum(var_id, lo, last, body, env),
            rat_zero(),
            core_rat_to_spec(c),
            rat_zero(),
        );
        lemma_rat_add_zero(rat_zero());
        lemma_rat_eq_trans(
            eval_reduce_sum(var_id, lo, hi, body, env),
            rat_add(rat_zero(), rat_zero()),
            rat_zero(),
        );
    }
}

pub proof fn lemma_eval_reduce_sum_split(
    var_id: u32,
    a: int,
    b: int,
    c: int,
    body: CoreMathExpr,
    env: MathEnv,
)
    requires
        math_env_wf(env),
        var_id != CORE_LOG2E_ATOM_ID,
        a <= b <= c,
        forall|i: int| a <= i < c ==> expr_wf(&body, #[trigger] env_bind(env, var_id, i)),
    ensures
        rat_eq(
            rat_add(
                eval_reduce_sum(var_id, a, b, body, env),
                eval_reduce_sum(var_id, b, c, body, env),
            ),
            eval_reduce_sum(var_id, a, c, body, env),
        ),
    decreases c - b,
{
    lemma_reduce_sum_val_wf(var_id, a, b, body, env);
    if c == b {
        lemma_rat_add_zero(eval_reduce_sum(var_id, a, b, body, env));
    } else {
        let last = c - 1;
        lemma_eval_reduce_sum_split(var_id, a, b, last, body, env);
        lemma_reduce_sum_val_wf(var_id, b, last, body, env);
        lemma_reduce_sum_val_wf(var_id, a, last, body, env);
        let el = env_bind(env, var_id, last);
        lemma_env_bind_wf(env, var_id, last);
        lemma_eval_math_wf(&body, el);
        let sab = eval_reduce_sum(var_id, a, b, body, env);
        let sbl = eval_reduce_sum(var_id, b, last, body, env);
        let sal = eval_reduce_sum(var_id, a, last, body, env);
        let vl = eval_math(&body, el);
        lemma_rat_add_assoc(sab, sbl, vl);
        lemma_rat_eq_sym(rat_add(rat_add(sab, sbl), vl), rat_add(sab, rat_add(sbl, vl)));
        lemma_rat_add_congr(rat_add(sab, sbl), sal, vl, vl);
        lemma_rat_eq_trans(
            rat_add(sab, rat_add(sbl, vl)),
            rat_add(rat_add(sab, sbl), vl),
            rat_add(sal, vl),
        );
    }
}

pub proof fn lemma_rat_add_swap4(a: SpecRat, b: SpecRat, c: SpecRat, d: SpecRat)
    requires
        rat_wf(a),
        rat_wf(b),
        rat_wf(c),
        rat_wf(d),
    ensures
        rat_eq(rat_add(rat_add(a, b), rat_add(c, d)), rat_add(rat_add(a, c), rat_add(b, d))),
{
    lemma_rat_add_assoc(a, b, rat_add(c, d));
    lemma_rat_add_assoc(b, c, d);
    lemma_rat_eq_sym(rat_add(rat_add(b, c), d), rat_add(b, rat_add(c, d)));
    lemma_rat_add_comm(b, c);
    lemma_rat_add_congr(rat_add(b, c), rat_add(c, b), d, d);
    lemma_rat_add_assoc(c, b, d);
    lemma_rat_eq_trans(
        rat_add(b, rat_add(c, d)),
        rat_add(rat_add(b, c), d),
        rat_add(rat_add(c, b), d),
    );
    lemma_rat_eq_trans(
        rat_add(b, rat_add(c, d)),
        rat_add(rat_add(c, b), d),
        rat_add(c, rat_add(b, d)),
    );
    lemma_rat_add_congr(a, a, rat_add(b, rat_add(c, d)), rat_add(c, rat_add(b, d)));
    lemma_rat_add_assoc(a, c, rat_add(b, d));
    lemma_rat_eq_sym(rat_add(rat_add(a, c), rat_add(b, d)), rat_add(a, rat_add(c, rat_add(b, d))));
    lemma_rat_eq_trans(
        rat_add(rat_add(a, b), rat_add(c, d)),
        rat_add(a, rat_add(b, rat_add(c, d))),
        rat_add(a, rat_add(c, rat_add(b, d))),
    );
    lemma_rat_eq_trans(
        rat_add(rat_add(a, b), rat_add(c, d)),
        rat_add(a, rat_add(c, rat_add(b, d))),
        rat_add(rat_add(a, c), rat_add(b, d)),
    );
}

pub proof fn lemma_eval_reduce_sum_add(
    var_id: u32,
    lo: int,
    hi: int,
    a: CoreMathExpr,
    b: CoreMathExpr,
    env: MathEnv,
)
    requires
        math_env_wf(env),
        var_id != CORE_LOG2E_ATOM_ID,
        forall|i: int| lo <= i < hi ==> expr_wf(&a, #[trigger] env_bind(env, var_id, i)),
        forall|i: int| lo <= i < hi ==> expr_wf(&b, #[trigger] env_bind(env, var_id, i)),
    ensures
        rat_eq(
            eval_reduce_sum(
                var_id,
                lo,
                hi,
                CoreMathExpr::Binary(CoreBinOp::Add, Box::new(a), Box::new(b)),
                env,
            ),
            rat_add(
                eval_reduce_sum(var_id, lo, hi, a, env),
                eval_reduce_sum(var_id, lo, hi, b, env),
            ),
        ),
    decreases
            (1int + if hi > lo {
                hi - lo
            } else {
                0int
            }),
{
    let ab = CoreMathExpr::Binary(CoreBinOp::Add, Box::new(a), Box::new(b));
    if hi <= lo {
        lemma_rat_add_zero(rat_zero());
        lemma_rat_eq_sym(rat_add(rat_zero(), rat_zero()), rat_zero());
    } else {
        let last = hi - 1;
        let el = env_bind(env, var_id, last);
        lemma_env_bind_wf(env, var_id, last);
        lemma_eval_reduce_sum_add(var_id, lo, last, a, b, env);
        assert forall|i: int| lo <= i < hi implies expr_wf(
            &ab,
            #[trigger] env_bind(env, var_id, i),
        ) by {}
        lemma_reduce_sum_val_wf(var_id, lo, last, ab, env);
        lemma_reduce_sum_val_wf(var_id, lo, hi, ab, env);
        lemma_reduce_sum_val_wf(var_id, lo, last, a, env);
        lemma_reduce_sum_val_wf(var_id, lo, last, b, env);
        lemma_eval_math_wf(&a, el);
        lemma_eval_math_wf(&b, el);
        let sa = eval_reduce_sum(var_id, lo, last, a, env);
        let sb = eval_reduce_sum(var_id, lo, last, b, env);
        let va = eval_math(&a, el);
        let vb = eval_math(&b, el);
        assert(eval_math(&ab, el) == rat_add(va, vb));
        assert(eval_reduce_sum(var_id, lo, hi, ab, env) == rat_add(
            eval_reduce_sum(var_id, lo, last, ab, env),
            rat_add(va, vb),
        ));
        lemma_rat_add_congr(
            eval_reduce_sum(var_id, lo, last, ab, env),
            rat_add(sa, sb),
            rat_add(va, vb),
            rat_add(va, vb),
        );
        lemma_rat_add_swap4(sa, sb, va, vb);
        lemma_rat_eq_trans(
            eval_reduce_sum(var_id, lo, hi, ab, env),
            rat_add(rat_add(sa, sb), rat_add(va, vb)),
            rat_add(rat_add(sa, va), rat_add(sb, vb)),
        );
    }
}

pub proof fn lemma_eval_reduce_sum_scale(
    var_id: u32,
    lo: int,
    hi: int,
    c: CoreMathExpr,
    body: CoreMathExpr,
    env: MathEnv,
)
    requires
        math_env_wf(env),
        var_id != CORE_LOG2E_ATOM_ID,
        !spec_mentions_var(&c, var_id),
        expr_wf(&c, env),
        forall|i: int| lo <= i < hi ==> expr_wf(&body, #[trigger] env_bind(env, var_id, i)),
    ensures
        rat_eq(
            eval_reduce_sum(
                var_id,
                lo,
                hi,
                CoreMathExpr::Binary(CoreBinOp::Mul, Box::new(c), Box::new(body)),
                env,
            ),
            rat_mul(eval_math(&c, env), eval_reduce_sum(var_id, lo, hi, body, env)),
        ),
    decreases
            (1int + if hi > lo {
                hi - lo
            } else {
                0int
            }),
{
    lemma_eval_math_wf(&c, env);
    let vc = eval_math(&c, env);
    if hi <= lo {
        lemma_rat_mul_one_zero(vc);
        lemma_rat_eq_sym(rat_mul(vc, rat_zero()), rat_zero());
    } else {
        let last = hi - 1;
        let el = env_bind(env, var_id, last);
        lemma_env_bind_wf(env, var_id, last);
        lemma_eval_independent_of_var(&c, env, var_id, last);
        let prod = CoreMathExpr::Binary(CoreBinOp::Mul, Box::new(c), Box::new(body));
        assert forall|i: int| lo <= i < hi implies expr_wf(
            &prod,
            #[trigger] env_bind(env, var_id, i),
        ) by {
            lemma_eval_independent_of_var(&c, env, var_id, i);
        }
        lemma_eval_reduce_sum_scale(var_id, lo, last, c, body, env);
        lemma_reduce_sum_val_wf(var_id, lo, last, prod, env);
        lemma_reduce_sum_val_wf(var_id, lo, hi, prod, env);
        lemma_reduce_sum_val_wf(var_id, lo, last, body, env);
        lemma_eval_math_wf(&body, el);
        let sb = eval_reduce_sum(var_id, lo, last, body, env);
        let vb = eval_math(&body, el);
        assert(eval_math(&prod, el) == rat_mul(vc, vb));
        assert(eval_reduce_sum(var_id, lo, hi, prod, env) == rat_add(
            eval_reduce_sum(var_id, lo, last, prod, env),
            rat_mul(vc, vb),
        ));
        lemma_rat_add_congr(
            eval_reduce_sum(var_id, lo, last, prod, env),
            rat_mul(vc, sb),
            rat_mul(vc, vb),
            rat_mul(vc, vb),
        );
        lemma_rat_mul_distrib_add_left(vc, sb, vb);
        lemma_rat_eq_sym(rat_mul(vc, rat_add(sb, vb)), rat_add(rat_mul(vc, sb), rat_mul(vc, vb)));
        lemma_rat_eq_trans(
            eval_reduce_sum(var_id, lo, hi, prod, env),
            rat_add(rat_mul(vc, sb), rat_mul(vc, vb)),
            rat_mul(vc, rat_add(sb, vb)),
        );
    }
}

pub proof fn lemma_eval_reduce_sum_div(
    var_id: u32,
    lo: int,
    hi: int,
    body: CoreMathExpr,
    d: CoreMathExpr,
    env: MathEnv,
)
    requires
        math_env_wf(env),
        var_id != CORE_LOG2E_ATOM_ID,
        !spec_mentions_var(&d, var_id),
        expr_wf(&d, env),
        !rat_eq(eval_math(&d, env), rat_zero()),
        forall|i: int| lo <= i < hi ==> expr_wf(&body, #[trigger] env_bind(env, var_id, i)),
    ensures
        rat_eq(
            eval_reduce_sum(
                var_id,
                lo,
                hi,
                CoreMathExpr::Binary(CoreBinOp::Div, Box::new(body), Box::new(d)),
                env,
            ),
            rat_div(eval_reduce_sum(var_id, lo, hi, body, env), eval_math(&d, env)),
        ),
    decreases
            (1int + if hi > lo {
                hi - lo
            } else {
                0int
            }),
{
    lemma_eval_math_wf(&d, env);
    let vd = eval_math(&d, env);
    if hi <= lo {
        lemma_rat_div_zero_num(vd);
        lemma_rat_eq_sym(rat_div(rat_zero(), vd), rat_zero());
    } else {
        let last = hi - 1;
        let el = env_bind(env, var_id, last);
        lemma_env_bind_wf(env, var_id, last);
        lemma_eval_independent_of_var(&d, env, var_id, last);
        let quot = CoreMathExpr::Binary(CoreBinOp::Div, Box::new(body), Box::new(d));
        assert forall|i: int| lo <= i < hi implies expr_wf(
            &quot,
            #[trigger] env_bind(env, var_id, i),
        ) by {
            lemma_eval_independent_of_var(&d, env, var_id, i);
        }
        lemma_eval_reduce_sum_div(var_id, lo, last, body, d, env);
        lemma_reduce_sum_val_wf(var_id, lo, last, quot, env);
        lemma_reduce_sum_val_wf(var_id, lo, hi, quot, env);
        lemma_reduce_sum_val_wf(var_id, lo, last, body, env);
        lemma_eval_math_wf(&body, el);
        let sb = eval_reduce_sum(var_id, lo, last, body, env);
        let vb = eval_math(&body, el);
        lemma_rat_div_wf(sb, vd);
        lemma_rat_div_wf(vb, vd);
        lemma_rat_div_wf(rat_add(sb, vb), vd);
        assert(eval_math(&quot, el) == rat_div(vb, vd));
        assert(eval_reduce_sum(var_id, lo, hi, quot, env) == rat_add(
            eval_reduce_sum(var_id, lo, last, quot, env),
            rat_div(vb, vd),
        ));
        lemma_rat_add_congr(
            eval_reduce_sum(var_id, lo, last, quot, env),
            rat_div(sb, vd),
            rat_div(vb, vd),
            rat_div(vb, vd),
        );
        lemma_rat_div_add_common(sb, vb, vd);
        lemma_rat_eq_trans(
            eval_reduce_sum(var_id, lo, hi, quot, env),
            rat_add(rat_div(sb, vd), rat_div(vb, vd)),
            rat_div(rat_add(sb, vb), vd),
        );
    }
}

// ============================================================================
// 2. Shared Structural Congruence Combinators & `canonicalize_bitwise_core`
// ============================================================================
pub(super) fn wrap_unary_congr(op: CoreUnaryOp, b: &CoreMathExpr, nb: CoreMathExpr) -> (res:
    CoreMathExpr)
    requires
        forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_wf(b, env) ==> (expr_wf(&nb, env) && rat_eq(
                eval_math(&nb, env),
                eval_math(b, env),
            )),
    ensures
        forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_wf(&CoreMathExpr::Unary(op, Box::new(*b)), env) ==> (expr_wf(
                &res,
                env,
            ) && rat_eq(
                eval_math(&res, env),
                eval_math(&CoreMathExpr::Unary(op, Box::new(*b)), env),
            )),
{
    let ghost nb_g = nb;
    let res = CoreMathExpr::Unary(op, Box::new(nb));
    proof {
        assert forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_wf(&CoreMathExpr::Unary(op, Box::new(*b)), env) implies (
        expr_wf(&res, env) && rat_eq(
            eval_math(&res, env),
            eval_math(&CoreMathExpr::Unary(op, Box::new(*b)), env),
        )) by {
            lemma_eval_math_wf(b, env);
            lemma_eval_math_wf(&nb_g, env);
            if matches!(op, CoreUnaryOp::Sqrt) {
                lemma_rat_eq_le_congr(
                    rat_zero(),
                    rat_zero(),
                    eval_math(b, env),
                    eval_math(&nb_g, env),
                );
            }
            lemma_env_unary_congr(env, op, eval_math(&nb_g, env), eval_math(b, env));
        }
    }
    res
}

pub(super) fn wrap_binary_congr(
    op: CoreBinOp,
    l: &CoreMathExpr,
    r: &CoreMathExpr,
    nl: CoreMathExpr,
    nr: CoreMathExpr,
) -> (res: CoreMathExpr)
    requires
        forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_wf(l, env) ==> (expr_wf(&nl, env) && rat_eq(
                eval_math(&nl, env),
                eval_math(l, env),
            )),
        forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_wf(r, env) ==> (expr_wf(&nr, env) && rat_eq(
                eval_math(&nr, env),
                eval_math(r, env),
            )),
    ensures
        forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_wf(&CoreMathExpr::Binary(op, Box::new(*l), Box::new(*r)), env)
                ==> (expr_wf(&res, env) && rat_eq(
                eval_math(&res, env),
                eval_math(&CoreMathExpr::Binary(op, Box::new(*l), Box::new(*r)), env),
            )),
{
    let ghost nl_g = nl;
    let ghost nr_g = nr;
    let res = CoreMathExpr::Binary(op, Box::new(nl), Box::new(nr));
    proof {
        assert forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_wf(
                &CoreMathExpr::Binary(op, Box::new(*l), Box::new(*r)),
                env,
            ) implies (expr_wf(&res, env) && rat_eq(
            eval_math(&res, env),
            eval_math(&CoreMathExpr::Binary(op, Box::new(*l), Box::new(*r)), env),
        )) by {
            lemma_eval_math_wf(l, env);
            lemma_eval_math_wf(r, env);
            lemma_eval_math_wf(&nl_g, env);
            lemma_eval_math_wf(&nr_g, env);
            let vl = eval_math(l, env);
            let vr = eval_math(r, env);
            let vnl = eval_math(&nl_g, env);
            let vnr = eval_math(&nr_g, env);
            match op {
                CoreBinOp::Add => lemma_rat_add_congr(vnl, vl, vnr, vr),
                CoreBinOp::Sub => lemma_rat_sub_congr(vnl, vl, vnr, vr),
                CoreBinOp::Mul => lemma_rat_mul_congr(vnl, vl, vnr, vr),
                CoreBinOp::Div => {
                    lemma_rat_eq_sym(vnr, vr);
                    lemma_rat_div_congr(vl, vnl, vr, vnr);
                    lemma_rat_eq_sym(rat_div(vl, vr), rat_div(vnl, vnr));
                },
                CoreBinOp::Max => lemma_rat_max_congr(vnl, vl, vnr, vr),
                CoreBinOp::Min => lemma_rat_min_congr(vnl, vl, vnr, vr),
            }
        }
    }
    res
}

pub(super) fn wrap_binary_comm_swap_congr(
    op: CoreBinOp,
    l: &CoreMathExpr,
    r: &CoreMathExpr,
    nl: CoreMathExpr,
    nr: CoreMathExpr,
) -> (res: CoreMathExpr)
    requires
        matches!(op, CoreBinOp::Add | CoreBinOp::Mul | CoreBinOp::Max | CoreBinOp::Min),
        forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_wf(l, env) ==> (expr_wf(&nl, env) && rat_eq(
                eval_math(&nl, env),
                eval_math(l, env),
            )),
        forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_wf(r, env) ==> (expr_wf(&nr, env) && rat_eq(
                eval_math(&nr, env),
                eval_math(r, env),
            )),
    ensures
        forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_wf(&CoreMathExpr::Binary(op, Box::new(*l), Box::new(*r)), env)
                ==> (expr_wf(&res, env) && rat_eq(
                eval_math(&res, env),
                eval_math(&CoreMathExpr::Binary(op, Box::new(*l), Box::new(*r)), env),
            )),
{
    let ghost nl_g = nl;
    let ghost nr_g = nr;
    let res = CoreMathExpr::Binary(op, Box::new(nr), Box::new(nl));
    proof {
        assert forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_wf(
                &CoreMathExpr::Binary(op, Box::new(*l), Box::new(*r)),
                env,
            ) implies (expr_wf(&res, env) && rat_eq(
            eval_math(&res, env),
            eval_math(&CoreMathExpr::Binary(op, Box::new(*l), Box::new(*r)), env),
        )) by {
            lemma_eval_math_wf(l, env);
            lemma_eval_math_wf(r, env);
            lemma_eval_math_wf(&nl_g, env);
            lemma_eval_math_wf(&nr_g, env);
            let vl = eval_math(l, env);
            let vr = eval_math(r, env);
            let vnl = eval_math(&nl_g, env);
            let vnr = eval_math(&nr_g, env);
            match op {
                CoreBinOp::Add => {
                    lemma_rat_add_comm(vnr, vnl);
                    lemma_rat_add_congr(vnl, vl, vnr, vr);
                    lemma_rat_eq_trans(rat_add(vnr, vnl), rat_add(vnl, vnr), rat_add(vl, vr));
                },
                CoreBinOp::Mul => {
                    lemma_rat_mul_comm(vnr, vnl);
                    lemma_rat_mul_congr(vnl, vl, vnr, vr);
                    lemma_rat_eq_trans(rat_mul(vnr, vnl), rat_mul(vnl, vnr), rat_mul(vl, vr));
                },
                CoreBinOp::Max => {
                    lemma_rat_max_comm(vnr, vnl);
                    lemma_rat_max_congr(vnl, vl, vnr, vr);
                    lemma_rat_eq_trans(rat_max(vnr, vnl), rat_max(vnl, vnr), rat_max(vl, vr));
                },
                CoreBinOp::Min => {
                    lemma_rat_min_comm(vnr, vnl);
                    lemma_rat_min_congr(vnl, vl, vnr, vr);
                    lemma_rat_eq_trans(rat_min(vnr, vnl), rat_min(vnl, vnr), rat_min(vl, vr));
                },
                CoreBinOp::Sub | CoreBinOp::Div => {},
            }
        }
    }
    res
}

pub(super) fn wrap_fma_congr(
    a: &CoreMathExpr,
    b: &CoreMathExpr,
    c: &CoreMathExpr,
    na: CoreMathExpr,
    nb: CoreMathExpr,
    nc: CoreMathExpr,
) -> (res: CoreMathExpr)
    requires
        forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_wf(a, env) ==> (expr_wf(&na, env) && rat_eq(
                eval_math(&na, env),
                eval_math(a, env),
            )),
        forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_wf(b, env) ==> (expr_wf(&nb, env) && rat_eq(
                eval_math(&nb, env),
                eval_math(b, env),
            )),
        forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_wf(c, env) ==> (expr_wf(&nc, env) && rat_eq(
                eval_math(&nc, env),
                eval_math(c, env),
            )),
    ensures
        forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_wf(
                &CoreMathExpr::Fma(Box::new(*a), Box::new(*b), Box::new(*c)),
                env,
            ) ==> (expr_wf(&res, env) && rat_eq(
                eval_math(&res, env),
                eval_math(&CoreMathExpr::Fma(Box::new(*a), Box::new(*b), Box::new(*c)), env),
            )),
{
    let ghost na_g = na;
    let ghost nb_g = nb;
    let ghost nc_g = nc;
    let res = CoreMathExpr::Fma(Box::new(na), Box::new(nb), Box::new(nc));
    proof {
        assert forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_wf(
                &CoreMathExpr::Fma(Box::new(*a), Box::new(*b), Box::new(*c)),
                env,
            ) implies (expr_wf(&res, env) && rat_eq(
            eval_math(&res, env),
            eval_math(&CoreMathExpr::Fma(Box::new(*a), Box::new(*b), Box::new(*c)), env),
        )) by {
            lemma_eval_math_wf(a, env);
            lemma_eval_math_wf(b, env);
            lemma_eval_math_wf(c, env);
            lemma_eval_math_wf(&na_g, env);
            lemma_eval_math_wf(&nb_g, env);
            lemma_eval_math_wf(&nc_g, env);
            lemma_rat_mul_congr(
                eval_math(&na_g, env),
                eval_math(a, env),
                eval_math(&nb_g, env),
                eval_math(b, env),
            );
            lemma_rat_add_congr(
                rat_mul(eval_math(&na_g, env), eval_math(&nb_g, env)),
                rat_mul(eval_math(a, env), eval_math(b, env)),
                eval_math(&nc_g, env),
                eval_math(c, env),
            );
        }
    }
    res
}

pub(super) fn wrap_reduce_sum_congr(
    var_id: u32,
    lo: i64,
    hi: i64,
    body: &CoreMathExpr,
    nb: CoreMathExpr,
) -> (res: CoreMathExpr)
    requires
        forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_wf(body, env) ==> (expr_wf(&nb, env) && rat_eq(
                eval_math(&nb, env),
                eval_math(body, env),
            )),
    ensures
        forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_wf(
                &CoreMathExpr::ReduceSum { var_id, lo, hi, body: Box::new(*body) },
                env,
            ) ==> (expr_wf(&res, env) && rat_eq(
                eval_math(&res, env),
                eval_math(&CoreMathExpr::ReduceSum { var_id, lo, hi, body: Box::new(*body) }, env),
            )),
{
    let ghost nb_g = nb;
    let res = CoreMathExpr::ReduceSum { var_id, lo, hi, body: Box::new(nb) };
    proof {
        assert forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_wf(
                &CoreMathExpr::ReduceSum { var_id, lo, hi, body: Box::new(*body) },
                env,
            ) implies (expr_wf(&res, env) && rat_eq(
            eval_math(&res, env),
            eval_math(&CoreMathExpr::ReduceSum { var_id, lo, hi, body: Box::new(*body) }, env),
        )) by {
            assert forall|i: int| (lo as int) <= i < (hi as int) implies expr_wf(
                &nb_g,
                #[trigger] env_bind(env, var_id, i),
            ) && rat_eq(
                eval_math(&nb_g, env_bind(env, var_id, i)),
                eval_math(body, env_bind(env, var_id, i)),
            ) by {
                lemma_env_bind_wf(env, var_id, i);
            }
            lemma_eval_reduce_sum_congr(var_id, lo as int, hi as int, nb_g, *body, env);
        }
    }
    res
}

pub(super) fn wrap_reduce_max_congr(
    var_id: u32,
    lo: i64,
    hi: i64,
    body: &CoreMathExpr,
    nb: CoreMathExpr,
) -> (res: CoreMathExpr)
    requires
        forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_wf(body, env) ==> (expr_wf(&nb, env) && rat_eq(
                eval_math(&nb, env),
                eval_math(body, env),
            )),
    ensures
        forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_wf(
                &CoreMathExpr::ReduceMax { var_id, lo, hi, body: Box::new(*body) },
                env,
            ) ==> (expr_wf(&res, env) && rat_eq(
                eval_math(&res, env),
                eval_math(&CoreMathExpr::ReduceMax { var_id, lo, hi, body: Box::new(*body) }, env),
            )),
{
    let ghost nb_g = nb;
    let res = CoreMathExpr::ReduceMax { var_id, lo, hi, body: Box::new(nb) };
    proof {
        assert forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_wf(
                &CoreMathExpr::ReduceMax { var_id, lo, hi, body: Box::new(*body) },
                env,
            ) implies (expr_wf(&res, env) && rat_eq(
            eval_math(&res, env),
            eval_math(&CoreMathExpr::ReduceMax { var_id, lo, hi, body: Box::new(*body) }, env),
        )) by {
            assert forall|i: int| (lo as int) <= i < (hi as int) implies expr_wf(
                &nb_g,
                #[trigger] env_bind(env, var_id, i),
            ) && rat_eq(
                eval_math(&nb_g, env_bind(env, var_id, i)),
                eval_math(body, env_bind(env, var_id, i)),
            ) by {
                lemma_env_bind_wf(env, var_id, i);
            }
            lemma_eval_reduce_max_congr(var_id, lo as int, hi as int, nb_g, *body, env);
        }
    }
    res
}

pub(super) fn wrap_reduce_min_congr(
    var_id: u32,
    lo: i64,
    hi: i64,
    body: &CoreMathExpr,
    nb: CoreMathExpr,
) -> (res: CoreMathExpr)
    requires
        forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_wf(body, env) ==> (expr_wf(&nb, env) && rat_eq(
                eval_math(&nb, env),
                eval_math(body, env),
            )),
    ensures
        forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_wf(
                &CoreMathExpr::ReduceMin { var_id, lo, hi, body: Box::new(*body) },
                env,
            ) ==> (expr_wf(&res, env) && rat_eq(
                eval_math(&res, env),
                eval_math(&CoreMathExpr::ReduceMin { var_id, lo, hi, body: Box::new(*body) }, env),
            )),
{
    let ghost nb_g = nb;
    let res = CoreMathExpr::ReduceMin { var_id, lo, hi, body: Box::new(nb) };
    proof {
        assert forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_wf(
                &CoreMathExpr::ReduceMin { var_id, lo, hi, body: Box::new(*body) },
                env,
            ) implies (expr_wf(&res, env) && rat_eq(
            eval_math(&res, env),
            eval_math(&CoreMathExpr::ReduceMin { var_id, lo, hi, body: Box::new(*body) }, env),
        )) by {
            assert forall|i: int| (lo as int) <= i < (hi as int) implies expr_wf(
                &nb_g,
                #[trigger] env_bind(env, var_id, i),
            ) && rat_eq(
                eval_math(&nb_g, env_bind(env, var_id, i)),
                eval_math(body, env_bind(env, var_id, i)),
            ) by {
                lemma_env_bind_wf(env, var_id, i);
            }
            lemma_eval_reduce_min_congr(var_id, lo as int, hi as int, nb_g, *body, env);
        }
    }
    res
}

/// Recursively sorts only commutative IEEE-754 bitwise-identical binary operators
/// (`Add`, `Mul`, `Max`, `Min`) via [`cmp_core_math_expr`], with zero reassociation, zero constant
/// folding, and zero `Fma`/`Sub`/`Neg` desugaring.
pub fn canonicalize_bitwise_core(e: &CoreMathExpr) -> (res: CoreMathExpr)
    ensures
        forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_wf(e, env) ==> (expr_wf(&res, env) && rat_eq(
                eval_math(&res, env),
                eval_math(e, env),
            )),
    decreases *e,
{
    match e {
        CoreMathExpr::Const(r) => CoreMathExpr::Const(*r),
        CoreMathExpr::Atom(id) => CoreMathExpr::Atom(*id),
        CoreMathExpr::Unary(op, b) => {
            let nb = canonicalize_bitwise_core(b);
            wrap_unary_congr(*op, b, nb)
        },
        CoreMathExpr::Binary(op, l, r) => {
            let nl = canonicalize_bitwise_core(l);
            let nr = canonicalize_bitwise_core(r);
            if matches!(
                *op,
                CoreBinOp::Add | CoreBinOp::Mul | CoreBinOp::Max | CoreBinOp::Min
            )
                && cmp_core_math_expr(&nr, &nl) < 0 {
                wrap_binary_comm_swap_congr(*op, l, r, nl, nr)
            } else {
                wrap_binary_congr(*op, l, r, nl, nr)
            }
        },
        CoreMathExpr::Fma(a, b, c) => {
            let na = canonicalize_bitwise_core(a);
            let nb = canonicalize_bitwise_core(b);
            let nc = canonicalize_bitwise_core(c);
            wrap_fma_congr(a, b, c, na, nb, nc)
        },
        CoreMathExpr::Ite(cid, t, f) => {
            let nt = canonicalize_bitwise_core(t);
            let nf = canonicalize_bitwise_core(f);
            CoreMathExpr::Ite(*cid, Box::new(nt), Box::new(nf))
        },
        CoreMathExpr::ReduceSum { var_id, lo, hi, body } => {
            let nb = canonicalize_bitwise_core(body);
            wrap_reduce_sum_congr(*var_id, *lo, *hi, body, nb)
        },
        CoreMathExpr::ReduceMax { var_id, lo, hi, body } => {
            let nb = canonicalize_bitwise_core(body);
            wrap_reduce_max_congr(*var_id, *lo, *hi, body, nb)
        },
        CoreMathExpr::ReduceMin { var_id, lo, hi, body } => {
            let nb = canonicalize_bitwise_core(body);
            wrap_reduce_min_congr(*var_id, *lo, *hi, body, nb)
        },
    }
}

// ============================================================================
// 3. Flat Multiplicative & Additive Sequence Helpers
// ============================================================================
#[verifier::opaque]
pub open spec fn expr_seq_wf(xs: Seq<CoreMathExpr>, env: MathEnv) -> bool {
    forall|i: int| 0 <= i < xs.len() ==> expr_wf(&(#[trigger] xs[i]), env)
}

pub proof fn lemma_expr_seq_wf_empty(env: MathEnv)
    ensures
        expr_seq_wf(Seq::<CoreMathExpr>::empty(), env),
{
    reveal(expr_seq_wf);
}

pub proof fn lemma_expr_seq_wf_singleton(e: CoreMathExpr, env: MathEnv)
    requires
        expr_wf(&e, env),
    ensures
        expr_seq_wf(seq![e], env),
{
    reveal(expr_seq_wf);
}

pub proof fn lemma_expr_seq_wf_get(xs: Seq<CoreMathExpr>, i: int, env: MathEnv)
    requires
        expr_seq_wf(xs, env),
        0 <= i < xs.len(),
    ensures
        expr_wf(&xs[i], env),
{
    reveal(expr_seq_wf);
}

pub proof fn lemma_expr_seq_wf_subrange(xs: Seq<CoreMathExpr>, lo: int, hi: int, env: MathEnv)
    requires
        expr_seq_wf(xs, env),
        0 <= lo <= hi <= xs.len(),
    ensures
        expr_seq_wf(xs.subrange(lo, hi), env),
{
    reveal(expr_seq_wf);
    let sub = xs.subrange(lo, hi);
    assert forall|i: int| 0 <= i < sub.len() implies expr_wf(&(#[trigger] sub[i]), env) by {
        assert(sub[i] == xs[lo + i]);
    }
}

pub proof fn lemma_expr_seq_wf_concat(a: Seq<CoreMathExpr>, b: Seq<CoreMathExpr>, env: MathEnv)
    requires
        expr_seq_wf(a, env),
        expr_seq_wf(b, env),
    ensures
        expr_seq_wf(a + b, env),
{
    reveal(expr_seq_wf);
    assert forall|i: int| 0 <= i < (a + b).len() implies expr_wf(&(#[trigger] (a + b)[i]), env) by {
        if i < a.len() {
            assert((a + b)[i] == a[i]);
        } else {
            assert((a + b)[i] == b[i - a.len()]);
        }
    }
}

pub proof fn lemma_expr_seq_wf_push(xs: Seq<CoreMathExpr>, x: CoreMathExpr, env: MathEnv)
    requires
        expr_seq_wf(xs, env),
        expr_wf(&x, env),
    ensures
        expr_seq_wf(xs.push(x), env),
{
    reveal(expr_seq_wf);
    let p = xs.push(x);
    assert forall|i: int| 0 <= i < p.len() implies expr_wf(&(#[trigger] p[i]), env) by {
        if i < xs.len() {
            assert(p[i] == xs[i]);
        } else {
            assert(p[i] == x);
        }
    }
}

pub open spec fn eval_mul_seq(xs: Seq<CoreMathExpr>, env: MathEnv) -> SpecRat
    decreases xs.len(),
{
    if xs.len() == 0 {
        rat_one()
    } else {
        let last = xs.len() - 1;
        rat_mul(eval_mul_seq(xs.subrange(0, last), env), eval_math(&xs[last], env))
    }
}

pub open spec fn eval_add_seq(xs: Seq<CoreMathExpr>, env: MathEnv) -> SpecRat
    decreases xs.len(),
{
    if xs.len() == 0 {
        rat_zero()
    } else {
        let last = xs.len() - 1;
        rat_add(eval_add_seq(xs.subrange(0, last), env), eval_math(&xs[last], env))
    }
}

pub proof fn lemma_eval_mul_seq_wf(xs: Seq<CoreMathExpr>, env: MathEnv)
    requires
        math_env_wf(env),
        expr_seq_wf(xs, env),
    ensures
        rat_wf(eval_mul_seq(xs, env)),
    decreases xs.len(),
{
    if xs.len() > 0 {
        let last = xs.len() - 1;
        lemma_expr_seq_wf_subrange(xs, 0, last, env);
        lemma_expr_seq_wf_get(xs, last, env);
        lemma_eval_mul_seq_wf(xs.subrange(0, last), env);
        lemma_eval_math_wf(&xs[last], env);
    }
}

pub proof fn lemma_eval_add_seq_wf(xs: Seq<CoreMathExpr>, env: MathEnv)
    requires
        math_env_wf(env),
        expr_seq_wf(xs, env),
    ensures
        rat_wf(eval_add_seq(xs, env)),
    decreases xs.len(),
{
    if xs.len() > 0 {
        let last = xs.len() - 1;
        lemma_expr_seq_wf_subrange(xs, 0, last, env);
        lemma_expr_seq_wf_get(xs, last, env);
        lemma_eval_add_seq_wf(xs.subrange(0, last), env);
        lemma_eval_math_wf(&xs[last], env);
    }
}

pub proof fn lemma_eval_mul_seq_push(xs: Seq<CoreMathExpr>, x: CoreMathExpr, env: MathEnv)
    ensures
        eval_mul_seq(xs.push(x), env) == rat_mul(eval_mul_seq(xs, env), eval_math(&x, env)),
{
    let p = xs.push(x);
    assert(p.subrange(0, xs.len() as int) =~= xs);
    assert(p[xs.len() as int] == x);
}

pub proof fn lemma_eval_add_seq_push(xs: Seq<CoreMathExpr>, x: CoreMathExpr, env: MathEnv)
    ensures
        eval_add_seq(xs.push(x), env) == rat_add(eval_add_seq(xs, env), eval_math(&x, env)),
{
    let p = xs.push(x);
    assert(p.subrange(0, xs.len() as int) =~= xs);
    assert(p[xs.len() as int] == x);
}

pub proof fn lemma_eval_mul_seq_concat(a: Seq<CoreMathExpr>, b: Seq<CoreMathExpr>, env: MathEnv)
    requires
        math_env_wf(env),
        expr_seq_wf(a, env),
        expr_seq_wf(b, env),
    ensures
        expr_seq_wf(a + b, env),
        rat_eq(eval_mul_seq(a + b, env), rat_mul(eval_mul_seq(a, env), eval_mul_seq(b, env))),
    decreases b.len(),
{
    lemma_expr_seq_wf_concat(a, b, env);
    lemma_eval_mul_seq_wf(a, env);
    lemma_eval_mul_seq_wf(b, env);
    if b.len() == 0 {
        assert(a + b =~= a);
        lemma_rat_mul_one_zero(eval_mul_seq(a, env));
        lemma_rat_eq_sym(rat_mul(eval_mul_seq(a, env), rat_one()), eval_mul_seq(a, env));
    } else {
        let last = b.len() - 1;
        let bp = b.subrange(0, last);
        lemma_expr_seq_wf_subrange(b, 0, last, env);
        lemma_expr_seq_wf_get(b, last, env);
        lemma_eval_mul_seq_concat(a, bp, env);
        assert((a + b).subrange(0, (a.len() + last) as int) =~= a + bp);
        assert((a + b)[(a.len() + last) as int] == b[last]);
        lemma_eval_mul_seq_wf(a + bp, env);
        lemma_eval_mul_seq_wf(bp, env);
        lemma_eval_math_wf(&b[last], env);
        let vl = eval_math(&b[last], env);
        lemma_rat_mul_congr(
            eval_mul_seq(a + bp, env),
            rat_mul(eval_mul_seq(a, env), eval_mul_seq(bp, env)),
            vl,
            vl,
        );
        lemma_rat_mul_assoc(eval_mul_seq(a, env), eval_mul_seq(bp, env), vl);
        lemma_rat_eq_trans(
            eval_mul_seq(a + b, env),
            rat_mul(rat_mul(eval_mul_seq(a, env), eval_mul_seq(bp, env)), vl),
            rat_mul(eval_mul_seq(a, env), eval_mul_seq(b, env)),
        );
    }
}

pub proof fn lemma_eval_add_seq_concat(a: Seq<CoreMathExpr>, b: Seq<CoreMathExpr>, env: MathEnv)
    requires
        math_env_wf(env),
        expr_seq_wf(a, env),
        expr_seq_wf(b, env),
    ensures
        expr_seq_wf(a + b, env),
        rat_eq(eval_add_seq(a + b, env), rat_add(eval_add_seq(a, env), eval_add_seq(b, env))),
    decreases b.len(),
{
    lemma_expr_seq_wf_concat(a, b, env);
    lemma_eval_add_seq_wf(a, env);
    lemma_eval_add_seq_wf(b, env);
    if b.len() == 0 {
        assert(a + b =~= a);
        lemma_rat_add_zero(eval_add_seq(a, env));
        lemma_rat_eq_sym(rat_add(eval_add_seq(a, env), rat_zero()), eval_add_seq(a, env));
    } else {
        let last = b.len() - 1;
        let bp = b.subrange(0, last);
        lemma_expr_seq_wf_subrange(b, 0, last, env);
        lemma_expr_seq_wf_get(b, last, env);
        lemma_eval_add_seq_concat(a, bp, env);
        assert((a + b).subrange(0, (a.len() + last) as int) =~= a + bp);
        assert((a + b)[(a.len() + last) as int] == b[last]);
        lemma_eval_add_seq_wf(a + bp, env);
        lemma_eval_add_seq_wf(bp, env);
        lemma_eval_math_wf(&b[last], env);
        let vl = eval_math(&b[last], env);
        lemma_rat_add_congr(
            eval_add_seq(a + bp, env),
            rat_add(eval_add_seq(a, env), eval_add_seq(bp, env)),
            vl,
            vl,
        );
        lemma_rat_add_assoc(eval_add_seq(a, env), eval_add_seq(bp, env), vl);
        lemma_rat_eq_trans(
            eval_add_seq(a + b, env),
            rat_add(rat_add(eval_add_seq(a, env), eval_add_seq(bp, env)), vl),
            rat_add(eval_add_seq(a, env), eval_add_seq(b, env)),
        );
    }
}

pub proof fn lemma_eval_mul_seq_remove(xs: Seq<CoreMathExpr>, pos: int, env: MathEnv)
    requires
        math_env_wf(env),
        expr_seq_wf(xs, env),
        0 <= pos < xs.len(),
    ensures
        expr_seq_wf(xs.subrange(0, pos) + xs.subrange(pos + 1, xs.len() as int), env),
        rat_eq(
            eval_mul_seq(xs, env),
            rat_mul(
                eval_mul_seq(xs.subrange(0, pos) + xs.subrange(pos + 1, xs.len() as int), env),
                eval_math(&xs[pos], env),
            ),
        ),
{
    let pre = xs.subrange(0, pos);
    let mid = seq![xs[pos]];
    let suf = xs.subrange(pos + 1, xs.len() as int);
    assert(xs =~= pre + mid + suf);
    assert(mid =~= Seq::<CoreMathExpr>::empty().push(xs[pos]));
    lemma_expr_seq_wf_subrange(xs, 0, pos, env);
    lemma_expr_seq_wf_get(xs, pos, env);
    lemma_expr_seq_wf_singleton(xs[pos], env);
    lemma_expr_seq_wf_subrange(xs, pos + 1, xs.len() as int, env);
    lemma_eval_mul_seq_wf(pre, env);
    lemma_eval_mul_seq_wf(suf, env);
    lemma_eval_math_wf(&xs[pos], env);
    lemma_eval_mul_seq_push(Seq::empty(), xs[pos], env);
    let vx = eval_math(&xs[pos], env);
    lemma_rat_mul_one_zero(vx);
    lemma_eval_mul_seq_concat(pre, mid, env);
    lemma_eval_mul_seq_concat(pre + mid, suf, env);
    lemma_eval_mul_seq_concat(pre, suf, env);
    lemma_eval_mul_seq_wf(pre + mid, env);
    lemma_eval_mul_seq_wf(pre + suf, env);
    lemma_eval_mul_seq_wf(xs, env);
    let vp = eval_mul_seq(pre, env);
    let vs = eval_mul_seq(suf, env);
    lemma_rat_mul_congr(vp, vp, eval_mul_seq(mid, env), vx);
    lemma_rat_eq_trans(
        eval_mul_seq(pre + mid, env),
        rat_mul(vp, eval_mul_seq(mid, env)),
        rat_mul(vp, vx),
    );
    lemma_rat_mul_congr(eval_mul_seq(pre + mid, env), rat_mul(vp, vx), vs, vs);
    lemma_rat_eq_trans(
        eval_mul_seq(xs, env),
        rat_mul(eval_mul_seq(pre + mid, env), vs),
        rat_mul(rat_mul(vp, vx), vs),
    );
    lemma_rat_mul_assoc(vp, vx, vs);
    lemma_rat_mul_comm(vx, vs);
    lemma_rat_mul_congr(vp, vp, rat_mul(vx, vs), rat_mul(vs, vx));
    lemma_rat_mul_assoc(vp, vs, vx);
    lemma_rat_eq_sym(rat_mul(rat_mul(vp, vs), vx), rat_mul(vp, rat_mul(vs, vx)));
    lemma_rat_eq_trans(
        rat_mul(rat_mul(vp, vx), vs),
        rat_mul(vp, rat_mul(vx, vs)),
        rat_mul(vp, rat_mul(vs, vx)),
    );
    lemma_rat_eq_trans(
        rat_mul(rat_mul(vp, vx), vs),
        rat_mul(vp, rat_mul(vs, vx)),
        rat_mul(rat_mul(vp, vs), vx),
    );
    lemma_rat_eq_sym(eval_mul_seq(pre + suf, env), rat_mul(vp, vs));
    lemma_rat_mul_congr(rat_mul(vp, vs), eval_mul_seq(pre + suf, env), vx, vx);
    lemma_rat_eq_trans(
        eval_mul_seq(xs, env),
        rat_mul(rat_mul(vp, vx), vs),
        rat_mul(rat_mul(vp, vs), vx),
    );
    lemma_rat_eq_trans(
        eval_mul_seq(xs, env),
        rat_mul(rat_mul(vp, vs), vx),
        rat_mul(eval_mul_seq(pre + suf, env), vx),
    );
}

pub proof fn lemma_eval_add_seq_remove(xs: Seq<CoreMathExpr>, pos: int, env: MathEnv)
    requires
        math_env_wf(env),
        expr_seq_wf(xs, env),
        0 <= pos < xs.len(),
    ensures
        expr_seq_wf(xs.subrange(0, pos) + xs.subrange(pos + 1, xs.len() as int), env),
        rat_eq(
            eval_add_seq(xs, env),
            rat_add(
                eval_add_seq(xs.subrange(0, pos) + xs.subrange(pos + 1, xs.len() as int), env),
                eval_math(&xs[pos], env),
            ),
        ),
{
    let pre = xs.subrange(0, pos);
    let mid = seq![xs[pos]];
    let suf = xs.subrange(pos + 1, xs.len() as int);
    assert(xs =~= pre + mid + suf);
    assert(mid =~= Seq::<CoreMathExpr>::empty().push(xs[pos]));
    lemma_expr_seq_wf_subrange(xs, 0, pos, env);
    lemma_expr_seq_wf_get(xs, pos, env);
    lemma_expr_seq_wf_singleton(xs[pos], env);
    lemma_expr_seq_wf_subrange(xs, pos + 1, xs.len() as int, env);
    lemma_eval_add_seq_wf(pre, env);
    lemma_eval_add_seq_wf(suf, env);
    lemma_eval_math_wf(&xs[pos], env);
    lemma_eval_add_seq_push(Seq::empty(), xs[pos], env);
    let vx = eval_math(&xs[pos], env);
    lemma_rat_add_zero(vx);
    lemma_eval_add_seq_concat(pre, mid, env);
    lemma_eval_add_seq_concat(pre + mid, suf, env);
    lemma_eval_add_seq_concat(pre, suf, env);
    lemma_eval_add_seq_wf(pre + mid, env);
    lemma_eval_add_seq_wf(pre + suf, env);
    lemma_eval_add_seq_wf(xs, env);
    let vp = eval_add_seq(pre, env);
    let vs = eval_add_seq(suf, env);
    lemma_rat_add_congr(vp, vp, eval_add_seq(mid, env), vx);
    lemma_rat_eq_trans(
        eval_add_seq(pre + mid, env),
        rat_add(vp, eval_add_seq(mid, env)),
        rat_add(vp, vx),
    );
    lemma_rat_add_congr(eval_add_seq(pre + mid, env), rat_add(vp, vx), vs, vs);
    lemma_rat_eq_trans(
        eval_add_seq(xs, env),
        rat_add(eval_add_seq(pre + mid, env), vs),
        rat_add(rat_add(vp, vx), vs),
    );
    lemma_rat_add_rot3(vp, vx, vs);
    lemma_rat_eq_sym(eval_add_seq(pre + suf, env), rat_add(vp, vs));
    lemma_rat_add_congr(rat_add(vp, vs), eval_add_seq(pre + suf, env), vx, vx);
    lemma_rat_eq_trans(
        eval_add_seq(xs, env),
        rat_add(rat_add(vp, vx), vs),
        rat_add(rat_add(vp, vs), vx),
    );
    lemma_rat_eq_trans(
        eval_add_seq(xs, env),
        rat_add(rat_add(vp, vs), vx),
        rat_add(eval_add_seq(pre + suf, env), vx),
    );
}

pub(super) fn remove_expr_at(xs: &Vec<CoreMathExpr>, pos: usize) -> (res: Vec<CoreMathExpr>)
    requires
        pos < xs@.len(),
    ensures
        res@ =~= xs@.subrange(0, pos as int) + xs@.subrange((pos + 1) as int, xs@.len() as int),
{
    let mut out: Vec<CoreMathExpr> = Vec::new();
    let mut i: usize = 0;
    while i < pos
        invariant
            0 <= i <= pos < xs@.len(),
            out@ =~= xs@.subrange(0, i as int),
        decreases pos - i,
    {
        let ghost prev = out@;
        out.push(dup_expr(&xs[i]));
        proof {
            assert(xs@.subrange(0, (i + 1) as int) =~= prev.push(xs@[i as int]));
        }
        i = i + 1;
    }
    let ghost pre = xs@.subrange(0, pos as int);
    let len = xs.len();
    let mut j: usize = pos + 1;
    while j < len
        invariant
            len == xs@.len(),
            pos < j <= xs@.len(),
            out@ =~= pre + xs@.subrange((pos + 1) as int, j as int),
        decreases xs@.len() - j,
    {
        let ghost prev_suf = xs@.subrange((pos + 1) as int, j as int);
        out.push(dup_expr(&xs[j]));
        proof {
            assert(xs@.subrange((pos + 1) as int, (j + 1) as int) =~= prev_suf.push(xs@[j as int]));
            assert(out@ =~= pre + xs@.subrange((pos + 1) as int, (j + 1) as int));
        }
        j = j + 1;
    }
    out
}

pub fn flatten_mul_into(e: &CoreMathExpr, out: &mut Vec<CoreMathExpr>)
    ensures
        final(out)@.len() > old(out)@.len(),
        forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_seq_wf(old(out)@, env) && expr_wf(e, env) ==> (expr_seq_wf(
                final(out)@,
                env,
            ) && rat_eq(
                eval_mul_seq(final(out)@, env),
                rat_mul(eval_mul_seq(old(out)@, env), eval_math(e, env)),
            )),
    decreases *e,
{
    match e {
        CoreMathExpr::Binary(CoreBinOp::Mul, l, r) => {
            let ghost s0 = out@;
            flatten_mul_into(l, out);
            let ghost s1 = out@;
            flatten_mul_into(r, out);
            proof {
                assert forall|env: MathEnv| #[trigger]
                    math_env_wf(env) && expr_seq_wf(s0, env) && expr_wf(e, env) implies (
                expr_seq_wf(out@, env) && rat_eq(
                    eval_mul_seq(out@, env),
                    rat_mul(eval_mul_seq(s0, env), eval_math(e, env)),
                )) by {
                    lemma_eval_mul_seq_wf(s0, env);
                    lemma_eval_mul_seq_wf(s1, env);
                    lemma_eval_mul_seq_wf(out@, env);
                    lemma_eval_math_wf(&**l, env);
                    lemma_eval_math_wf(&**r, env);
                    let v0 = eval_mul_seq(s0, env);
                    let vl = eval_math(&**l, env);
                    let vr = eval_math(&**r, env);
                    lemma_rat_mul_congr(eval_mul_seq(s1, env), rat_mul(v0, vl), vr, vr);
                    lemma_rat_mul_assoc(v0, vl, vr);
                    lemma_rat_eq_trans(
                        eval_mul_seq(out@, env),
                        rat_mul(eval_mul_seq(s1, env), vr),
                        rat_mul(rat_mul(v0, vl), vr),
                    );
                    lemma_rat_eq_trans(
                        eval_mul_seq(out@, env),
                        rat_mul(rat_mul(v0, vl), vr),
                        rat_mul(v0, rat_mul(vl, vr)),
                    );
                }
            }
        },
        _ => {
            let ghost s0 = out@;
            out.push(dup_expr(e));
            proof {
                assert forall|env: MathEnv| #[trigger]
                    math_env_wf(env) && expr_seq_wf(s0, env) && expr_wf(e, env) implies (
                expr_seq_wf(out@, env) && rat_eq(
                    eval_mul_seq(out@, env),
                    rat_mul(eval_mul_seq(s0, env), eval_math(e, env)),
                )) by {
                    lemma_expr_seq_wf_push(s0, *e, env);
                    lemma_eval_mul_seq_push(s0, *e, env);
                    lemma_eval_mul_seq_wf(out@, env);
                    reveal(rat_eq);
                }
            }
        },
    }
}

pub fn flatten_mul_core(e: &CoreMathExpr) -> (res: Vec<CoreMathExpr>)
    ensures
        res@.len() >= 1,
        forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_wf(e, env) ==> (expr_seq_wf(res@, env) && rat_eq(
                eval_mul_seq(res@, env),
                eval_math(e, env),
            )),
{
    let mut out: Vec<CoreMathExpr> = Vec::new();
    proof {
        assert forall|env: MathEnv| #[trigger] math_env_wf(env) implies expr_seq_wf(out@, env) by {
            assert(out@ =~= Seq::<CoreMathExpr>::empty());
            lemma_expr_seq_wf_empty(env);
        }
    }
    flatten_mul_into(e, &mut out);
    proof {
        assert forall|env: MathEnv| #[trigger] math_env_wf(env) && expr_wf(e, env) implies (
        expr_seq_wf(out@, env) && rat_eq(eval_mul_seq(out@, env), eval_math(e, env))) by {
            lemma_eval_mul_seq_wf(out@, env);
            lemma_eval_math_wf(e, env);
            lemma_rat_mul_one_zero(eval_math(e, env));
            lemma_rat_eq_trans(
                eval_mul_seq(out@, env),
                rat_mul(rat_one(), eval_math(e, env)),
                eval_math(e, env),
            );
        }
    }
    out
}

pub fn flatten_add_into(e: &CoreMathExpr, out: &mut Vec<CoreMathExpr>)
    ensures
        final(out)@.len() > old(out)@.len(),
        forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_seq_wf(old(out)@, env) && expr_wf(e, env) ==> (expr_seq_wf(
                final(out)@,
                env,
            ) && rat_eq(
                eval_add_seq(final(out)@, env),
                rat_add(eval_add_seq(old(out)@, env), eval_math(e, env)),
            )),
    decreases *e,
{
    match e {
        CoreMathExpr::Binary(CoreBinOp::Add, l, r) => {
            let ghost s0 = out@;
            flatten_add_into(l, out);
            let ghost s1 = out@;
            flatten_add_into(r, out);
            proof {
                assert forall|env: MathEnv| #[trigger]
                    math_env_wf(env) && expr_seq_wf(s0, env) && expr_wf(e, env) implies (
                expr_seq_wf(out@, env) && rat_eq(
                    eval_add_seq(out@, env),
                    rat_add(eval_add_seq(s0, env), eval_math(e, env)),
                )) by {
                    lemma_eval_add_seq_wf(s0, env);
                    lemma_eval_add_seq_wf(s1, env);
                    lemma_eval_add_seq_wf(out@, env);
                    lemma_eval_math_wf(&**l, env);
                    lemma_eval_math_wf(&**r, env);
                    let v0 = eval_add_seq(s0, env);
                    let vl = eval_math(&**l, env);
                    let vr = eval_math(&**r, env);
                    lemma_rat_add_congr(eval_add_seq(s1, env), rat_add(v0, vl), vr, vr);
                    lemma_rat_add_assoc(v0, vl, vr);
                    lemma_rat_eq_trans(
                        eval_add_seq(out@, env),
                        rat_add(eval_add_seq(s1, env), vr),
                        rat_add(rat_add(v0, vl), vr),
                    );
                    lemma_rat_eq_trans(
                        eval_add_seq(out@, env),
                        rat_add(rat_add(v0, vl), vr),
                        rat_add(v0, rat_add(vl, vr)),
                    );
                }
            }
        },
        _ => {
            let ghost s0 = out@;
            out.push(dup_expr(e));
            proof {
                assert forall|env: MathEnv| #[trigger]
                    math_env_wf(env) && expr_seq_wf(s0, env) && expr_wf(e, env) implies (
                expr_seq_wf(out@, env) && rat_eq(
                    eval_add_seq(out@, env),
                    rat_add(eval_add_seq(s0, env), eval_math(e, env)),
                )) by {
                    lemma_expr_seq_wf_push(s0, *e, env);
                    lemma_eval_add_seq_push(s0, *e, env);
                    lemma_eval_add_seq_wf(out@, env);
                    reveal(rat_eq);
                }
            }
        },
    }
}

pub fn flatten_add_core(e: &CoreMathExpr) -> (res: Vec<CoreMathExpr>)
    ensures
        res@.len() >= 1,
        forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_wf(e, env) ==> (expr_seq_wf(res@, env) && rat_eq(
                eval_add_seq(res@, env),
                eval_math(e, env),
            )),
{
    let mut out: Vec<CoreMathExpr> = Vec::new();
    proof {
        assert forall|env: MathEnv| #[trigger] math_env_wf(env) implies expr_seq_wf(out@, env) by {
            assert(out@ =~= Seq::<CoreMathExpr>::empty());
            lemma_expr_seq_wf_empty(env);
        }
    }
    flatten_add_into(e, &mut out);
    proof {
        assert forall|env: MathEnv| #[trigger] math_env_wf(env) && expr_wf(e, env) implies (
        expr_seq_wf(out@, env) && rat_eq(eval_add_seq(out@, env), eval_math(e, env))) by {
            lemma_eval_add_seq_wf(out@, env);
            lemma_eval_math_wf(e, env);
            lemma_rat_add_zero(eval_math(e, env));
            lemma_rat_eq_trans(
                eval_add_seq(out@, env),
                rat_add(rat_zero(), eval_math(e, env)),
                eval_math(e, env),
            );
        }
    }
    out
}

pub fn rebuild_mul_core(xs: &Vec<CoreMathExpr>) -> (res: CoreMathExpr)
    ensures
        forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_seq_wf(xs@, env) ==> (expr_wf(&res, env) && rat_eq(
                eval_math(&res, env),
                eval_mul_seq(xs@, env),
            )),
        forall|v: u32|
            (forall|k: int| 0 <= k < xs@.len() ==> !spec_mentions_var(&(#[trigger] xs@[k]), v))
                ==> !spec_mentions_var(&res, v),
{
    if xs.is_empty() {
        let one = CoreMathExpr::Const(core_rat_one());
        proof {
            reveal(rat_eq);
        }
        return one;
    }
    let mut acc = dup_expr(&xs[0]);
    proof {
        assert(xs@.subrange(0, 1) =~= Seq::<CoreMathExpr>::empty().push(xs@[0]));
        assert forall|env: MathEnv| #[trigger] math_env_wf(env) && expr_seq_wf(xs@, env) implies (
        expr_wf(&acc, env) && rat_eq(
            eval_math(&acc, env),
            eval_mul_seq(xs@.subrange(0, 1), env),
        )) by {
            lemma_expr_seq_wf_get(xs@, 0, env);
            lemma_eval_math_wf(&xs@[0], env);
            lemma_eval_mul_seq_push(Seq::empty(), xs@[0], env);
            lemma_rat_mul_one_zero(eval_math(&xs@[0], env));
            lemma_rat_eq_sym(rat_mul(rat_one(), eval_math(&xs@[0], env)), eval_math(&xs@[0], env));
        }
    }
    let mut i: usize = 1;
    while i < xs.len()
        invariant
            1 <= i <= xs@.len(),
            forall|env: MathEnv| #[trigger]
                math_env_wf(env) && expr_seq_wf(xs@, env) ==> (expr_wf(&acc, env) && rat_eq(
                    eval_math(&acc, env),
                    eval_mul_seq(xs@.subrange(0, i as int), env),
                )),
            forall|v: u32|
                (forall|k: int| 0 <= k < xs@.len() ==> !spec_mentions_var(&(#[trigger] xs@[k]), v))
                    ==> !spec_mentions_var(&acc, v),
        decreases xs@.len() - i,
    {
        let next = CoreMathExpr::Binary(CoreBinOp::Mul, Box::new(acc), Box::new(dup_expr(&xs[i])));
        proof {
            let pre = xs@.subrange(0, i as int);
            assert(xs@.subrange(0, (i + 1) as int) =~= pre.push(xs@[i as int]));
            assert forall|env: MathEnv| #[trigger]
                math_env_wf(env) && expr_seq_wf(xs@, env) implies (expr_wf(&next, env) && rat_eq(
                eval_math(&next, env),
                eval_mul_seq(xs@.subrange(0, (i + 1) as int), env),
            )) by {
                lemma_expr_seq_wf_subrange(xs@, 0, i as int, env);
                lemma_expr_seq_wf_get(xs@, i as int, env);
                lemma_eval_mul_seq_push(pre, xs@[i as int], env);
                lemma_eval_mul_seq_wf(pre, env);
                lemma_eval_math_wf(&acc, env);
                lemma_eval_math_wf(&xs@[i as int], env);
                lemma_rat_mul_congr(
                    eval_math(&acc, env),
                    eval_mul_seq(pre, env),
                    eval_math(&xs@[i as int], env),
                    eval_math(&xs@[i as int], env),
                );
            }
            assert forall|v: u32|
                (forall|k: int|
                    0 <= k < xs@.len() ==> !spec_mentions_var(
                        &(#[trigger] xs@[k]),
                        v,
                    )) implies !spec_mentions_var(&next, v) by {
                assert(!spec_mentions_var(&acc, v));
                assert(!spec_mentions_var(&xs@[i as int], v));
            }
        }
        acc = next;
        i = i + 1;
    }
    proof {
        assert(xs@.subrange(0, xs@.len() as int) =~= xs@);
    }
    acc
}

pub fn rebuild_add_core(xs: &Vec<CoreMathExpr>) -> (res: CoreMathExpr)
    ensures
        forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_seq_wf(xs@, env) ==> (expr_wf(&res, env) && rat_eq(
                eval_math(&res, env),
                eval_add_seq(xs@, env),
            )),
{
    if xs.is_empty() {
        let z = CoreMathExpr::Const(core_rat_zero());
        proof {
            reveal(rat_eq);
        }
        return z;
    }
    let mut acc = dup_expr(&xs[0]);
    proof {
        assert(xs@.subrange(0, 1) =~= Seq::<CoreMathExpr>::empty().push(xs@[0]));
        assert forall|env: MathEnv| #[trigger] math_env_wf(env) && expr_seq_wf(xs@, env) implies (
        expr_wf(&acc, env) && rat_eq(
            eval_math(&acc, env),
            eval_add_seq(xs@.subrange(0, 1), env),
        )) by {
            lemma_expr_seq_wf_get(xs@, 0, env);
            lemma_eval_math_wf(&xs@[0], env);
            lemma_eval_add_seq_push(Seq::empty(), xs@[0], env);
            lemma_rat_add_zero(eval_math(&xs@[0], env));
            lemma_rat_eq_sym(rat_add(rat_zero(), eval_math(&xs@[0], env)), eval_math(&xs@[0], env));
        }
    }
    let mut i: usize = 1;
    while i < xs.len()
        invariant
            1 <= i <= xs@.len(),
            forall|env: MathEnv| #[trigger]
                math_env_wf(env) && expr_seq_wf(xs@, env) ==> (expr_wf(&acc, env) && rat_eq(
                    eval_math(&acc, env),
                    eval_add_seq(xs@.subrange(0, i as int), env),
                )),
        decreases xs@.len() - i,
    {
        let next = CoreMathExpr::Binary(CoreBinOp::Add, Box::new(acc), Box::new(dup_expr(&xs[i])));
        proof {
            let pre = xs@.subrange(0, i as int);
            assert(xs@.subrange(0, (i + 1) as int) =~= pre.push(xs@[i as int]));
            assert forall|env: MathEnv| #[trigger]
                math_env_wf(env) && expr_seq_wf(xs@, env) implies (expr_wf(&next, env) && rat_eq(
                eval_math(&next, env),
                eval_add_seq(xs@.subrange(0, (i + 1) as int), env),
            )) by {
                lemma_expr_seq_wf_subrange(xs@, 0, i as int, env);
                lemma_expr_seq_wf_get(xs@, i as int, env);
                lemma_eval_add_seq_push(pre, xs@[i as int], env);
                lemma_eval_add_seq_wf(pre, env);
                lemma_eval_math_wf(&acc, env);
                lemma_eval_math_wf(&xs@[i as int], env);
                lemma_rat_add_congr(
                    eval_math(&acc, env),
                    eval_add_seq(pre, env),
                    eval_math(&xs@[i as int], env),
                    eval_math(&xs@[i as int], env),
                );
            }
        }
        acc = next;
        i = i + 1;
    }
    proof {
        assert(xs@.subrange(0, xs@.len() as int) =~= xs@);
    }
    acc
}

pub(super) fn replace_pair_in_mul_seq(
    xs: &Vec<CoreMathExpr>,
    i: usize,
    j: usize,
    combined: CoreMathExpr,
) -> (res: Vec<CoreMathExpr>)
    requires
        i < j < xs@.len(),
        forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_seq_wf(xs@, env) ==> (expr_wf(&combined, env) && rat_eq(
                eval_math(&combined, env),
                rat_mul(eval_math(&xs@[i as int], env), eval_math(&xs@[j as int], env)),
            )),
    ensures
        res@.len() + 1 == xs@.len(),
        forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_seq_wf(xs@, env) ==> (expr_seq_wf(res@, env) && rat_eq(
                eval_mul_seq(res@, env),
                eval_mul_seq(xs@, env),
            )),
{
    let xs1 = remove_expr_at(xs, j);
    let mut xs2 = remove_expr_at(&xs1, i);
    let ghost xs2_pre = xs2@;
    let ghost comb_g = combined;
    xs2.push(combined);
    proof {
        assert forall|env: MathEnv| #[trigger] math_env_wf(env) && expr_seq_wf(xs@, env) implies (
        expr_seq_wf(xs2@, env) && rat_eq(eval_mul_seq(xs2@, env), eval_mul_seq(xs@, env))) by {
            lemma_expr_seq_wf_get(xs@, i as int, env);
            lemma_expr_seq_wf_get(xs@, j as int, env);
            lemma_eval_mul_seq_remove(xs@, j as int, env);
            assert(xs1@[i as int] == xs@[i as int]);
            lemma_eval_mul_seq_remove(xs1@, i as int, env);
            lemma_expr_seq_wf_push(xs2_pre, comb_g, env);
            lemma_eval_mul_seq_push(xs2_pre, comb_g, env);
            lemma_eval_mul_seq_wf(xs2_pre, env);
            lemma_eval_mul_seq_wf(xs1@, env);
            lemma_eval_mul_seq_wf(xs@, env);
            lemma_eval_math_wf(&xs@[i as int], env);
            lemma_eval_math_wf(&xs@[j as int], env);
            lemma_eval_math_wf(&comb_g, env);
            let prefix_value = eval_mul_seq(xs2_pre, env);
            let vi = eval_math(&xs@[i as int], env);
            let vj = eval_math(&xs@[j as int], env);
            let vc = eval_math(&comb_g, env);
            lemma_rat_mul_congr(prefix_value, prefix_value, vc, rat_mul(vi, vj));
            lemma_rat_mul_assoc(prefix_value, vi, vj);
            lemma_rat_eq_sym(
                rat_mul(rat_mul(prefix_value, vi), vj),
                rat_mul(prefix_value, rat_mul(vi, vj)),
            );
            lemma_rat_eq_sym(eval_mul_seq(xs1@, env), rat_mul(prefix_value, vi));
            lemma_rat_mul_congr(rat_mul(prefix_value, vi), eval_mul_seq(xs1@, env), vj, vj);
            lemma_rat_eq_sym(eval_mul_seq(xs@, env), rat_mul(eval_mul_seq(xs1@, env), vj));
            lemma_rat_eq_trans(
                eval_mul_seq(xs2@, env),
                rat_mul(prefix_value, rat_mul(vi, vj)),
                rat_mul(rat_mul(prefix_value, vi), vj),
            );
            lemma_rat_eq_trans(
                eval_mul_seq(xs2@, env),
                rat_mul(rat_mul(prefix_value, vi), vj),
                rat_mul(eval_mul_seq(xs1@, env), vj),
            );
            lemma_rat_eq_trans(
                eval_mul_seq(xs2@, env),
                rat_mul(eval_mul_seq(xs1@, env), vj),
                eval_mul_seq(xs@, env),
            );
        }
    }
    xs2
}

pub(super) fn replace_pair_in_add_seq(
    xs: &Vec<CoreMathExpr>,
    i: usize,
    j: usize,
    combined: CoreMathExpr,
) -> (res: Vec<CoreMathExpr>)
    requires
        i < j < xs@.len(),
        forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_seq_wf(xs@, env) ==> (expr_wf(&combined, env) && rat_eq(
                eval_math(&combined, env),
                rat_add(eval_math(&xs@[i as int], env), eval_math(&xs@[j as int], env)),
            )),
    ensures
        res@.len() + 1 == xs@.len(),
        forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_seq_wf(xs@, env) ==> (expr_seq_wf(res@, env) && rat_eq(
                eval_add_seq(res@, env),
                eval_add_seq(xs@, env),
            )),
{
    let xs1 = remove_expr_at(xs, j);
    let mut xs2 = remove_expr_at(&xs1, i);
    let ghost xs2_pre = xs2@;
    let ghost comb_g = combined;
    xs2.push(combined);
    proof {
        assert forall|env: MathEnv| #[trigger] math_env_wf(env) && expr_seq_wf(xs@, env) implies (
        expr_seq_wf(xs2@, env) && rat_eq(eval_add_seq(xs2@, env), eval_add_seq(xs@, env))) by {
            lemma_expr_seq_wf_get(xs@, i as int, env);
            lemma_expr_seq_wf_get(xs@, j as int, env);
            lemma_eval_add_seq_remove(xs@, j as int, env);
            assert(xs1@[i as int] == xs@[i as int]);
            lemma_eval_add_seq_remove(xs1@, i as int, env);
            lemma_expr_seq_wf_push(xs2_pre, comb_g, env);
            lemma_eval_add_seq_push(xs2_pre, comb_g, env);
            lemma_eval_add_seq_wf(xs2_pre, env);
            lemma_eval_add_seq_wf(xs1@, env);
            lemma_eval_add_seq_wf(xs@, env);
            lemma_eval_math_wf(&xs@[i as int], env);
            lemma_eval_math_wf(&xs@[j as int], env);
            lemma_eval_math_wf(&comb_g, env);
            let prefix_value = eval_add_seq(xs2_pre, env);
            let vi = eval_math(&xs@[i as int], env);
            let vj = eval_math(&xs@[j as int], env);
            let vc = eval_math(&comb_g, env);
            lemma_rat_add_congr(prefix_value, prefix_value, vc, rat_add(vi, vj));
            lemma_rat_add_assoc(prefix_value, vi, vj);
            lemma_rat_eq_sym(
                rat_add(rat_add(prefix_value, vi), vj),
                rat_add(prefix_value, rat_add(vi, vj)),
            );
            lemma_rat_eq_sym(eval_add_seq(xs1@, env), rat_add(prefix_value, vi));
            lemma_rat_add_congr(rat_add(prefix_value, vi), eval_add_seq(xs1@, env), vj, vj);
            lemma_rat_eq_sym(eval_add_seq(xs@, env), rat_add(eval_add_seq(xs1@, env), vj));
            lemma_rat_eq_trans(
                eval_add_seq(xs2@, env),
                rat_add(prefix_value, rat_add(vi, vj)),
                rat_add(rat_add(prefix_value, vi), vj),
            );
            lemma_rat_eq_trans(
                eval_add_seq(xs2@, env),
                rat_add(rat_add(prefix_value, vi), vj),
                rat_add(eval_add_seq(xs1@, env), vj),
            );
            lemma_rat_eq_trans(
                eval_add_seq(xs2@, env),
                rat_add(eval_add_seq(xs1@, env), vj),
                eval_add_seq(xs@, env),
            );
        }
    }
    xs2
}

} // verus!
