//! Certified IEEE-754 bitwise-preserving canonicalizer (`canonicalize_bitwise_core`) and exact
//! rational algebraic canonicalizer (`canonicalize_algebraic_core`) over [`CoreMathExpr`].
use super::canon_add_reduce::*;
use super::canon_mul_div::*;
use super::canon_seq::*;
use super::math::*;
use super::poly::*;
use crate::numerics::rat::*;
use vstd::prelude::*;

pub use super::canon_seq::canonicalize_bitwise_core;

verus! {

broadcast use group_rat_wf;
// ============================================================================
// 5. Certified Algebraic Rewrite Passes & `canonicalize_algebraic_core`
// ============================================================================

fn desugar_combine_unary(op: CoreUnaryOp, b: &CoreMathExpr, nb: CoreMathExpr) -> (res: CoreMathExpr)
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
    let res = canon_unary_step(op, nb);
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
            lemma_eval_math_wf(&res, env);
            lemma_rat_eq_trans(
                eval_math(&res, env),
                eval_unary_op(op, eval_math(&nb_g, env), env),
                eval_unary_op(op, eval_math(b, env), env),
            );
        }
    }
    res
}

fn desugar_combine_add(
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
            math_env_wf(env) && expr_wf(l, env) && expr_wf(r, env) ==> (expr_wf(&res, env)
                && rat_eq(eval_math(&res, env), rat_add(eval_math(l, env), eval_math(r, env)))),
{
    let ghost nl_g = nl;
    let ghost nr_g = nr;
    let res = canon_add_step(nl, nr);
    proof {
        assert forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_wf(l, env) && expr_wf(r, env) implies (expr_wf(&res, env)
            && rat_eq(eval_math(&res, env), rat_add(eval_math(l, env), eval_math(r, env)))) by {
            lemma_eval_math_wf(l, env);
            lemma_eval_math_wf(r, env);
            lemma_eval_math_wf(&nl_g, env);
            lemma_eval_math_wf(&nr_g, env);
            lemma_eval_math_wf(&res, env);
            lemma_rat_add_congr(
                eval_math(&nl_g, env),
                eval_math(l, env),
                eval_math(&nr_g, env),
                eval_math(r, env),
            );
            lemma_rat_eq_trans(
                eval_math(&res, env),
                rat_add(eval_math(&nl_g, env), eval_math(&nr_g, env)),
                rat_add(eval_math(l, env), eval_math(r, env)),
            );
        }
    }
    res
}

fn desugar_combine_sub(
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
            math_env_wf(env) && expr_wf(l, env) && expr_wf(r, env) ==> (expr_wf(&res, env)
                && rat_eq(eval_math(&res, env), rat_sub(eval_math(l, env), eval_math(r, env)))),
{
    if let (CoreMathExpr::Const(cl), CoreMathExpr::Const(cr)) = (&nl, &nr) {
        if cl.den > 0 && cr.den > 0 {
            if let Some(d) = core_rat_sub(*cl, *cr) {
                let res = CoreMathExpr::Const(d);
                proof {
                    assert forall|env: MathEnv| #[trigger]
                        math_env_wf(env) && expr_wf(l, env) && expr_wf(r, env) implies (expr_wf(
                        &res,
                        env,
                    ) && rat_eq(
                        eval_math(&res, env),
                        rat_sub(eval_math(l, env), eval_math(r, env)),
                    )) by {
                        lemma_eval_math_wf(l, env);
                        lemma_eval_math_wf(r, env);
                        lemma_rat_sub_congr(
                            core_rat_to_spec(*cl),
                            eval_math(l, env),
                            core_rat_to_spec(*cr),
                            eval_math(r, env),
                        );
                        lemma_rat_eq_trans(
                            core_rat_to_spec(d),
                            rat_sub(core_rat_to_spec(*cl), core_rat_to_spec(*cr)),
                            rat_sub(eval_math(l, env), eval_math(r, env)),
                        );
                    }
                }
                return res;
            }
        }
    }
    let ghost nl_g = nl;
    let ghost nr_g = nr;
    let neg_r = canon_mul_step(CoreMathExpr::Const(core_rat_neg_one()), nr);
    let ghost neg_r_g = neg_r;
    let res = canon_add_step(nl, neg_r);
    proof {
        assert forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_wf(l, env) && expr_wf(r, env) implies (expr_wf(&res, env)
            && rat_eq(eval_math(&res, env), rat_sub(eval_math(l, env), eval_math(r, env)))) by {
            lemma_eval_math_wf(l, env);
            lemma_eval_math_wf(r, env);
            lemma_eval_math_wf(&nl_g, env);
            lemma_eval_math_wf(&nr_g, env);
            lemma_eval_math_wf(&neg_r_g, env);
            lemma_eval_math_wf(&res, env);
            lemma_rat_mul_neg_one(eval_math(&nr_g, env));
            lemma_rat_neg_congr(eval_math(&nr_g, env), eval_math(r, env));
            lemma_rat_eq_trans(
                eval_math(&neg_r_g, env),
                rat_mul(rat_from_int(-1), eval_math(&nr_g, env)),
                rat_neg(eval_math(&nr_g, env)),
            );
            lemma_rat_eq_trans(
                eval_math(&neg_r_g, env),
                rat_neg(eval_math(&nr_g, env)),
                rat_neg(eval_math(r, env)),
            );
            lemma_rat_add_congr(
                eval_math(&nl_g, env),
                eval_math(l, env),
                eval_math(&neg_r_g, env),
                rat_neg(eval_math(r, env)),
            );
            lemma_rat_sub_as_add_neg(eval_math(l, env), eval_math(r, env));
            lemma_rat_eq_sym(
                rat_sub(eval_math(l, env), eval_math(r, env)),
                rat_add(eval_math(l, env), rat_neg(eval_math(r, env))),
            );
            lemma_rat_eq_trans(
                eval_math(&res, env),
                rat_add(eval_math(&nl_g, env), eval_math(&neg_r_g, env)),
                rat_add(eval_math(l, env), rat_neg(eval_math(r, env))),
            );
            lemma_rat_eq_trans(
                eval_math(&res, env),
                rat_add(eval_math(l, env), rat_neg(eval_math(r, env))),
                rat_sub(eval_math(l, env), eval_math(r, env)),
            );
        }
    }
    res
}

fn desugar_combine_mul(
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
            math_env_wf(env) && expr_wf(l, env) && expr_wf(r, env) ==> (expr_wf(&res, env)
                && rat_eq(eval_math(&res, env), rat_mul(eval_math(l, env), eval_math(r, env)))),
{
    let ghost nl_g = nl;
    let ghost nr_g = nr;
    let res = canon_mul_step(nl, nr);
    proof {
        assert forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_wf(l, env) && expr_wf(r, env) implies (expr_wf(&res, env)
            && rat_eq(eval_math(&res, env), rat_mul(eval_math(l, env), eval_math(r, env)))) by {
            lemma_eval_math_wf(l, env);
            lemma_eval_math_wf(r, env);
            lemma_eval_math_wf(&nl_g, env);
            lemma_eval_math_wf(&nr_g, env);
            lemma_eval_math_wf(&res, env);
            lemma_rat_mul_congr(
                eval_math(&nl_g, env),
                eval_math(l, env),
                eval_math(&nr_g, env),
                eval_math(r, env),
            );
            lemma_rat_eq_trans(
                eval_math(&res, env),
                rat_mul(eval_math(&nl_g, env), eval_math(&nr_g, env)),
                rat_mul(eval_math(l, env), eval_math(r, env)),
            );
        }
    }
    res
}

fn desugar_combine_div(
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
            math_env_wf(env) && expr_wf(l, env) && expr_wf(r, env) && !rat_eq(
                eval_math(r, env),
                rat_zero(),
            ) ==> (expr_wf(&res, env) && rat_eq(
                eval_math(&res, env),
                rat_div(eval_math(l, env), eval_math(r, env)),
            )),
{
    let ghost nl_g = nl;
    let ghost nr_g = nr;
    let res = canon_div_step(nl, nr);
    proof {
        assert forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_wf(l, env) && expr_wf(r, env) && !rat_eq(
                eval_math(r, env),
                rat_zero(),
            ) implies (expr_wf(&res, env) && rat_eq(
            eval_math(&res, env),
            rat_div(eval_math(l, env), eval_math(r, env)),
        )) by {
            lemma_eval_math_wf(l, env);
            lemma_eval_math_wf(r, env);
            lemma_eval_math_wf(&nl_g, env);
            lemma_eval_math_wf(&nr_g, env);
            lemma_rat_eq_sym(eval_math(&nr_g, env), eval_math(r, env));
            lemma_rat_div_congr(
                eval_math(l, env),
                eval_math(&nl_g, env),
                eval_math(r, env),
                eval_math(&nr_g, env),
            );
            assert(!rat_eq(eval_math(&nr_g, env), rat_zero()));
            lemma_eval_math_wf(&res, env);
            lemma_rat_eq_sym(
                rat_div(eval_math(l, env), eval_math(r, env)),
                rat_div(eval_math(&nl_g, env), eval_math(&nr_g, env)),
            );
            lemma_rat_eq_trans(
                eval_math(&res, env),
                rat_div(eval_math(&nl_g, env), eval_math(&nr_g, env)),
                rat_div(eval_math(l, env), eval_math(r, env)),
            );
        }
    }
    res
}

fn desugar_combine_minmax(
    is_max: bool,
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
            math_env_wf(env) && expr_wf(l, env) && expr_wf(r, env) ==> (expr_wf(&res, env)
                && rat_eq(
                eval_math(&res, env),
                if is_max {
                    rat_max(eval_math(l, env), eval_math(r, env))
                } else {
                    rat_min(eval_math(l, env), eval_math(r, env))
                },
            )),
{
    let ghost nl_g = nl;
    let ghost nr_g = nr;
    let res = canon_minmax_step(is_max, nl, nr);
    proof {
        assert forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_wf(l, env) && expr_wf(r, env) implies (expr_wf(&res, env)
            && rat_eq(
            eval_math(&res, env),
            if is_max {
                rat_max(eval_math(l, env), eval_math(r, env))
            } else {
                rat_min(eval_math(l, env), eval_math(r, env))
            },
        )) by {
            lemma_eval_math_wf(l, env);
            lemma_eval_math_wf(r, env);
            lemma_eval_math_wf(&nl_g, env);
            lemma_eval_math_wf(&nr_g, env);
            lemma_eval_math_wf(&res, env);
            if is_max {
                lemma_rat_max_congr(
                    eval_math(&nl_g, env),
                    eval_math(l, env),
                    eval_math(&nr_g, env),
                    eval_math(r, env),
                );
                lemma_rat_eq_trans(
                    eval_math(&res, env),
                    rat_max(eval_math(&nl_g, env), eval_math(&nr_g, env)),
                    rat_max(eval_math(l, env), eval_math(r, env)),
                );
            } else {
                lemma_rat_min_congr(
                    eval_math(&nl_g, env),
                    eval_math(l, env),
                    eval_math(&nr_g, env),
                    eval_math(r, env),
                );
                lemma_rat_eq_trans(
                    eval_math(&res, env),
                    rat_min(eval_math(&nl_g, env), eval_math(&nr_g, env)),
                    rat_min(eval_math(l, env), eval_math(r, env)),
                );
            }
        }
    }
    res
}

fn desugar_combine_fma(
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
            math_env_wf(env) && expr_wf(a, env) && expr_wf(b, env) && expr_wf(c, env) ==> (expr_wf(
                &res,
                env,
            ) && rat_eq(
                eval_math(&res, env),
                rat_add(rat_mul(eval_math(a, env), eval_math(b, env)), eval_math(c, env)),
            )),
{
    let ghost na_g = na;
    let ghost nb_g = nb;
    let ghost nc_g = nc;
    let ab = canon_mul_step(na, nb);
    let ghost ab_g = ab;
    let res = canon_add_step(ab, nc);
    proof {
        assert forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_wf(a, env) && expr_wf(b, env) && expr_wf(c, env) implies (
        expr_wf(&res, env) && rat_eq(
            eval_math(&res, env),
            rat_add(rat_mul(eval_math(a, env), eval_math(b, env)), eval_math(c, env)),
        )) by {
            lemma_eval_math_wf(a, env);
            lemma_eval_math_wf(b, env);
            lemma_eval_math_wf(c, env);
            lemma_eval_math_wf(&na_g, env);
            lemma_eval_math_wf(&nb_g, env);
            lemma_eval_math_wf(&nc_g, env);
            lemma_eval_math_wf(&ab_g, env);
            lemma_eval_math_wf(&res, env);
            lemma_rat_mul_congr(
                eval_math(&na_g, env),
                eval_math(a, env),
                eval_math(&nb_g, env),
                eval_math(b, env),
            );
            lemma_rat_eq_trans(
                eval_math(&ab_g, env),
                rat_mul(eval_math(&na_g, env), eval_math(&nb_g, env)),
                rat_mul(eval_math(a, env), eval_math(b, env)),
            );
            lemma_rat_add_congr(
                eval_math(&ab_g, env),
                rat_mul(eval_math(a, env), eval_math(b, env)),
                eval_math(&nc_g, env),
                eval_math(c, env),
            );
            lemma_rat_eq_trans(
                eval_math(&res, env),
                rat_add(eval_math(&ab_g, env), eval_math(&nc_g, env)),
                rat_add(rat_mul(eval_math(a, env), eval_math(b, env)), eval_math(c, env)),
            );
        }
    }
    res
}

fn desugar_combine_reduce_sum(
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
    let res = canon_reduce_sum_step(var_id, lo, hi, nb);
    proof {
        assert forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_wf(
                &CoreMathExpr::ReduceSum { var_id, lo, hi, body: Box::new(*body) },
                env,
            ) implies (expr_wf(&res, env) && rat_eq(
            eval_math(&res, env),
            eval_math(&CoreMathExpr::ReduceSum { var_id, lo, hi, body: Box::new(*body) }, env),
        )) by {
            let mid = CoreMathExpr::ReduceSum { var_id, lo, hi, body: Box::new(nb_g) };
            assert forall|i: int| (lo as int) <= i < (hi as int) implies expr_wf(
                &nb_g,
                #[trigger] env_bind(env, var_id, i),
            ) && rat_eq(
                eval_math(&nb_g, env_bind(env, var_id, i)),
                eval_math(body, env_bind(env, var_id, i)),
            ) by {
                lemma_env_bind_wf(env, var_id, i);
            }
            assert(expr_wf(&mid, env));
            lemma_eval_reduce_sum_congr(var_id, lo as int, hi as int, nb_g, *body, env);
            lemma_eval_math_wf(&res, env);
            lemma_reduce_sum_val_wf(var_id, lo as int, hi as int, nb_g, env);
            lemma_reduce_sum_val_wf(var_id, lo as int, hi as int, *body, env);
            lemma_rat_eq_trans(
                eval_math(&res, env),
                eval_reduce_sum(var_id, lo as int, hi as int, nb_g, env),
                eval_reduce_sum(var_id, lo as int, hi as int, *body, env),
            );
        }
    }
    res
}

fn desugar_combine_binary(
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
    match op {
        CoreBinOp::Add => desugar_combine_add(l, r, nl, nr),
        CoreBinOp::Sub => desugar_combine_sub(l, r, nl, nr),
        CoreBinOp::Mul => desugar_combine_mul(l, r, nl, nr),
        CoreBinOp::Div => desugar_combine_div(l, r, nl, nr),
        CoreBinOp::Max => desugar_combine_minmax(true, l, r, nl, nr),
        CoreBinOp::Min => desugar_combine_minmax(false, l, r, nl, nr),
    }
}

fn canon_desugar_and_fold(e: &CoreMathExpr) -> (res: CoreMathExpr)
    ensures
        forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_wf(e, env) ==> (expr_wf(&res, env) && rat_eq(
                eval_math(&res, env),
                eval_math(e, env),
            )),
    decreases *e,
{
    match e {
        CoreMathExpr::Const(r) => {
            if r.den > 0 {
                CoreMathExpr::Const(core_rat_reduce(r.num, r.den))
            } else {
                CoreMathExpr::Const(*r)
            }
        },
        CoreMathExpr::Atom(id) => CoreMathExpr::Atom(*id),
        CoreMathExpr::Unary(op, b) => {
            let nb = canon_desugar_and_fold(b);
            desugar_combine_unary(*op, b, nb)
        },
        CoreMathExpr::Binary(op, l, r) => {
            let nl = canon_desugar_and_fold(l);
            let nr = canon_desugar_and_fold(r);
            desugar_combine_binary(*op, l, r, nl, nr)
        },
        CoreMathExpr::Fma(a, b, c) => {
            let na = canon_desugar_and_fold(a);
            let nb = canon_desugar_and_fold(b);
            let nc = canon_desugar_and_fold(c);
            desugar_combine_fma(a, b, c, na, nb, nc)
        },
        CoreMathExpr::Ite(cid, t, f) => {
            let nt = canon_desugar_and_fold(t);
            let nf = canon_desugar_and_fold(f);
            if eq_core_math_expr(&nt, &nf) {
                nt
            } else {
                CoreMathExpr::Ite(*cid, Box::new(nt), Box::new(nf))
            }
        },
        CoreMathExpr::ReduceSum { var_id, lo, hi, body } => {
            let nb = canon_desugar_and_fold(body);
            desugar_combine_reduce_sum(*var_id, *lo, *hi, body, nb)
        },
        CoreMathExpr::ReduceMax { var_id, lo, hi, body } => {
            let nb = canon_desugar_and_fold(body);
            wrap_reduce_max_congr(*var_id, *lo, *hi, body, nb)
        },
        CoreMathExpr::ReduceMin { var_id, lo, hi, body } => {
            let nb = canon_desugar_and_fold(body);
            wrap_reduce_min_congr(*var_id, *lo, *hi, body, nb)
        },
    }
}

fn poly_pass_finish(e: &CoreMathExpr, rec: CoreMathExpr) -> (res: CoreMathExpr)
    requires
        forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_wf(e, env) ==> (expr_wf(&rec, env) && rat_eq(
                eval_math(&rec, env),
                eval_math(e, env),
            )),
    ensures
        forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_wf(e, env) ==> (expr_wf(&res, env) && rat_eq(
                eval_math(&res, env),
                eval_math(e, env),
            )),
{
    let is_poly_root =
        matches!(
        rec,
        CoreMathExpr::Binary(CoreBinOp::Add | CoreBinOp::Sub | CoreBinOp::Mul, _, _)
            | CoreMathExpr::Unary(CoreUnaryOp::Neg, _)
            | CoreMathExpr::Fma(_, _, _)
    );
    if is_poly_root {
        let res = normalize_poly_expr(&rec);
        proof {
            assert forall|env: MathEnv| #[trigger] math_env_wf(env) && expr_wf(e, env) implies (
            expr_wf(&res, env) && rat_eq(eval_math(&res, env), eval_math(e, env))) by {
                lemma_eval_math_wf(&res, env);
                lemma_eval_math_wf(&rec, env);
                lemma_eval_math_wf(e, env);
                lemma_rat_eq_trans(eval_math(&res, env), eval_math(&rec, env), eval_math(e, env));
            }
        }
        res
    } else {
        rec
    }
}

fn canon_poly_pass(e: &CoreMathExpr) -> (res: CoreMathExpr)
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
            let nb = canon_poly_pass(b);
            let rec = wrap_unary_congr(*op, b, nb);
            poly_pass_finish(e, rec)
        },
        CoreMathExpr::Binary(op, l, r) => {
            let nl = canon_poly_pass(l);
            let nr = canon_poly_pass(r);
            let rec = wrap_binary_congr(*op, l, r, nl, nr);
            poly_pass_finish(e, rec)
        },
        CoreMathExpr::Fma(a, b, c) => {
            let na = canon_poly_pass(a);
            let nb = canon_poly_pass(b);
            let nc = canon_poly_pass(c);
            let rec = wrap_fma_congr(a, b, c, na, nb, nc);
            poly_pass_finish(e, rec)
        },
        CoreMathExpr::Ite(cid, t, f) => {
            let nt = canon_poly_pass(t);
            let nf = canon_poly_pass(f);
            CoreMathExpr::Ite(*cid, Box::new(nt), Box::new(nf))
        },
        CoreMathExpr::ReduceSum { var_id, lo, hi, body } => {
            let nb = canon_poly_pass(body);
            wrap_reduce_sum_congr(*var_id, *lo, *hi, body, nb)
        },
        CoreMathExpr::ReduceMax { var_id, lo, hi, body } => {
            let nb = canon_poly_pass(body);
            wrap_reduce_max_congr(*var_id, *lo, *hi, body, nb)
        },
        CoreMathExpr::ReduceMin { var_id, lo, hi, body } => {
            let nb = canon_poly_pass(body);
            wrap_reduce_min_congr(*var_id, *lo, *hi, body, nb)
        },
    }
}

/// Certified value-preserving algebraic canonicalizer over [`CoreMathExpr`]: desugars `Sub`/`Neg`/
/// `Fma`, folds constants, cancels `Abs`, simplifies nonzero-guarded fractions, rewrites activation
/// identities (`exp2(x * log2e) -> exp(x)`, `x * sigmoid(x) -> silu(x)`,
/// `1 / (1 + exp(-x)) -> sigmoid(x)`, `x / (1 + exp(-x)) -> silu(x)`), hoists/splits/fuses
/// `ReduceSum`, and normalizes polynomial expressions via bounded sorted [`CoreRatPoly`].
pub fn canonicalize_algebraic_core(e: &CoreMathExpr) -> (res: CoreMathExpr)
    ensures
        forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_wf(e, env) ==> (expr_wf(&res, env) && rat_eq(
                eval_math(&res, env),
                eval_math(e, env),
            )),
{
    let s1 = canon_desugar_and_fold(e);
    let s2 = canon_poly_pass(&s1);
    let s3 = canon_desugar_and_fold(&s2);
    let res = canon_poly_pass(&s3);
    proof {
        assert forall|env: MathEnv| #[trigger] math_env_wf(env) && expr_wf(e, env) implies (expr_wf(
            &res,
            env,
        ) && rat_eq(eval_math(&res, env), eval_math(e, env))) by {
            lemma_eval_math_wf(e, env);
            lemma_eval_math_wf(&s1, env);
            lemma_eval_math_wf(&s2, env);
            lemma_eval_math_wf(&s3, env);
            lemma_eval_math_wf(&res, env);
            lemma_rat_eq_trans(eval_math(&s2, env), eval_math(&s1, env), eval_math(e, env));
            lemma_rat_eq_trans(eval_math(&s3, env), eval_math(&s2, env), eval_math(e, env));
            lemma_rat_eq_trans(eval_math(&res, env), eval_math(&s3, env), eval_math(e, env));
        }
    }
    res
}

} // verus!
