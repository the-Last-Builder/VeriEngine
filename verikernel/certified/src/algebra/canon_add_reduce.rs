//! Certified additive fusion, min/max normalization, and `ReduceSum` hoisting/splitting steps
//! over [`CoreMathExpr`].
use super::canon_mul_div::*;
use super::canon_seq::*;
use super::math::*;
use crate::numerics::rat::*;
#[cfg(verus_only)]
use vstd::arithmetic::mul::lemma_mul_basics;
use vstd::prelude::*;

verus! {

broadcast use group_rat_wf;

pub fn try_fuse_div_pair(t1: &CoreMathExpr, t2: &CoreMathExpr) -> (res: Option<CoreMathExpr>)
    ensures
        match res {
            Some(c) => forall|env: MathEnv| #[trigger]
                math_env_wf(env) && expr_wf(t1, env) && expr_wf(t2, env) ==> (expr_wf(&c, env)
                    && rat_eq(eval_math(&c, env), rat_add(eval_math(t1, env), eval_math(t2, env)))),
            None => true,
        },
{
    match (t1, t2) {
        (
            CoreMathExpr::Binary(CoreBinOp::Div, n1, d1),
            CoreMathExpr::Binary(CoreBinOp::Div, n2, d2),
        ) if eq_core_math_expr(d1, d2) => {
            let sum_num = CoreMathExpr::Binary(
                CoreBinOp::Add,
                Box::new(dup_expr(n1)),
                Box::new(dup_expr(n2)),
            );
            let combined = canon_div_step(sum_num, dup_expr(d1));
            proof {
                assert forall|env: MathEnv| #[trigger]
                    math_env_wf(env) && expr_wf(t1, env) && expr_wf(t2, env) implies (expr_wf(
                    &combined,
                    env,
                ) && rat_eq(
                    eval_math(&combined, env),
                    rat_add(eval_math(t1, env), eval_math(t2, env)),
                )) by {
                    lemma_eval_math_wf(&**n1, env);
                    lemma_eval_math_wf(&**n2, env);
                    lemma_eval_math_wf(&**d1, env);
                    let vn1 = eval_math(&**n1, env);
                    let vn2 = eval_math(&**n2, env);
                    let vd = eval_math(&**d1, env);
                    lemma_rat_div_wf(vn1, vd);
                    lemma_rat_div_wf(vn2, vd);
                    lemma_rat_div_wf(rat_add(vn1, vn2), vd);
                    lemma_eval_math_wf(&combined, env);
                    lemma_rat_div_add_common(vn1, vn2, vd);
                    lemma_rat_eq_sym(
                        rat_add(rat_div(vn1, vd), rat_div(vn2, vd)),
                        rat_div(rat_add(vn1, vn2), vd),
                    );
                    lemma_rat_eq_trans(
                        eval_math(&combined, env),
                        rat_div(rat_add(vn1, vn2), vd),
                        rat_add(rat_div(vn1, vd), rat_div(vn2, vd)),
                    );
                }
            }
            Some(combined)
        },
        _ => None,
    }
}

pub fn try_fuse_reduce_sum_pair(t1: &CoreMathExpr, t2: &CoreMathExpr) -> (res: Option<CoreMathExpr>)
    ensures
        match res {
            Some(c) => forall|env: MathEnv| #[trigger]
                math_env_wf(env) && expr_wf(t1, env) && expr_wf(t2, env) ==> (expr_wf(&c, env)
                    && rat_eq(eval_math(&c, env), rat_add(eval_math(t1, env), eval_math(t2, env)))),
            None => true,
        },
{
    match (t1, t2) {
        (
            CoreMathExpr::ReduceSum { var_id: first_var, lo: l1, hi: h1, body: b1 },
            CoreMathExpr::ReduceSum { var_id: second_var, lo: l2, hi: h2, body: b2 },
        ) if *first_var == *second_var && eq_core_math_expr(b1, b2) => {
            if *l1 <= *h1 && *h1 == *l2 && *l2 <= *h2 {
                let combined = CoreMathExpr::ReduceSum {
                    var_id: *first_var,
                    lo: *l1,
                    hi: *h2,
                    body: Box::new(dup_expr(b1)),
                };
                proof {
                    assert forall|env: MathEnv| #[trigger]
                        math_env_wf(env) && expr_wf(t1, env) && expr_wf(t2, env) implies (expr_wf(
                        &combined,
                        env,
                    ) && rat_eq(
                        eval_math(&combined, env),
                        rat_add(eval_math(t1, env), eval_math(t2, env)),
                    )) by {
                        assert(expr_wf(&combined, env)) by {
                            assert forall|k: int| (*l1 as int) <= k < (*h2 as int) implies expr_wf(
                                &**b1,
                                #[trigger] env_bind(env, *first_var, k),
                            ) by {
                                if k < (*h1 as int) {
                                    assert(expr_wf(&**b1, env_bind(env, *first_var, k)));
                                } else {
                                    assert(expr_wf(&**b2, env_bind(env, *first_var, k)));
                                }
                            }
                        }
                        lemma_eval_reduce_sum_split(
                            *first_var,
                            *l1 as int,
                            *h1 as int,
                            *h2 as int,
                            **b1,
                            env,
                        );
                        lemma_eval_math_wf(t1, env);
                        lemma_eval_math_wf(t2, env);
                        lemma_eval_math_wf(&combined, env);
                        lemma_rat_eq_sym(
                            rat_add(
                                eval_reduce_sum(*first_var, *l1 as int, *h1 as int, **b1, env),
                                eval_reduce_sum(*first_var, *l2 as int, *h2 as int, **b1, env),
                            ),
                            eval_reduce_sum(*first_var, *l1 as int, *h2 as int, **b1, env),
                        );
                    }
                }
                return Some(combined);
            }
            if *l2 <= *h2 && *h2 == *l1 && *l1 <= *h1 {
                let combined = CoreMathExpr::ReduceSum {
                    var_id: *first_var,
                    lo: *l2,
                    hi: *h1,
                    body: Box::new(dup_expr(b1)),
                };
                proof {
                    assert forall|env: MathEnv| #[trigger]
                        math_env_wf(env) && expr_wf(t1, env) && expr_wf(t2, env) implies (expr_wf(
                        &combined,
                        env,
                    ) && rat_eq(
                        eval_math(&combined, env),
                        rat_add(eval_math(t1, env), eval_math(t2, env)),
                    )) by {
                        assert(expr_wf(&combined, env)) by {
                            assert forall|k: int| (*l2 as int) <= k < (*h1 as int) implies expr_wf(
                                &**b1,
                                #[trigger] env_bind(env, *first_var, k),
                            ) by {
                                if k < (*h2 as int) {
                                    assert(expr_wf(&**b2, env_bind(env, *first_var, k)));
                                } else {
                                    assert(expr_wf(&**b1, env_bind(env, *first_var, k)));
                                }
                            }
                        }
                        lemma_eval_reduce_sum_split(
                            *first_var,
                            *l2 as int,
                            *h2 as int,
                            *h1 as int,
                            **b1,
                            env,
                        );
                        lemma_eval_math_wf(t1, env);
                        lemma_eval_math_wf(t2, env);
                        lemma_eval_math_wf(&combined, env);
                        let s1 = eval_reduce_sum(*first_var, *l1 as int, *h1 as int, **b1, env);
                        let s2 = eval_reduce_sum(*first_var, *l2 as int, *h2 as int, **b1, env);
                        let sc = eval_reduce_sum(*first_var, *l2 as int, *h1 as int, **b1, env);
                        lemma_rat_add_comm(s1, s2);
                        lemma_rat_eq_trans(rat_add(s1, s2), rat_add(s2, s1), sc);
                        lemma_rat_eq_sym(rat_add(s1, s2), sc);
                    }
                }
                return Some(combined);
            }
            None
        },
        _ => None,
    }
}

pub fn try_fuse_add_pair_once(terms: &Vec<CoreMathExpr>) -> (res: Option<Vec<CoreMathExpr>>)
    ensures
        match res {
            Some(next) => next@.len() + 1 == terms@.len() && (forall|env: MathEnv| #[trigger]
                math_env_wf(env) && expr_seq_wf(terms@, env) ==> (expr_seq_wf(next@, env) && rat_eq(
                    eval_add_seq(next@, env),
                    eval_add_seq(terms@, env),
                ))),
            None => true,
        },
{
    let mut i: usize = 0;
    while i < terms.len()
        invariant
            0 <= i <= terms@.len(),
        decreases terms@.len() - i,
    {
        let mut j: usize = i + 1;
        while j < terms.len()
            invariant
                0 <= i < terms@.len(),
                i + 1 <= j <= terms@.len(),
            decreases terms@.len() - j,
        {
            if let Some(combined) = try_fuse_div_pair(&terms[i], &terms[j]) {
                proof {
                    assert forall|env: MathEnv| #[trigger]
                        math_env_wf(env) && expr_seq_wf(terms@, env) implies (expr_wf(
                        &combined,
                        env,
                    ) && rat_eq(
                        eval_math(&combined, env),
                        rat_add(
                            eval_math(&terms@[i as int], env),
                            eval_math(&terms@[j as int], env),
                        ),
                    )) by {
                        lemma_expr_seq_wf_get(terms@, i as int, env);
                        lemma_expr_seq_wf_get(terms@, j as int, env);
                    }
                }
                return Some(replace_pair_in_add_seq(terms, i, j, combined));
            }
            if let Some(combined) = try_fuse_reduce_sum_pair(&terms[i], &terms[j]) {
                proof {
                    assert forall|env: MathEnv| #[trigger]
                        math_env_wf(env) && expr_seq_wf(terms@, env) implies (expr_wf(
                        &combined,
                        env,
                    ) && rat_eq(
                        eval_math(&combined, env),
                        rat_add(
                            eval_math(&terms@[i as int], env),
                            eval_math(&terms@[j as int], env),
                        ),
                    )) by {
                        lemma_expr_seq_wf_get(terms@, i as int, env);
                        lemma_expr_seq_wf_get(terms@, j as int, env);
                    }
                }
                return Some(replace_pair_in_add_seq(terms, i, j, combined));
            }
            j = j + 1;
        }
        i = i + 1;
    }
    None
}

pub fn canon_add_fuse_loop(base: CoreMathExpr) -> (res: CoreMathExpr)
    ensures
        forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_wf(&base, env) ==> (expr_wf(&res, env) && rat_eq(
                eval_math(&res, env),
                eval_math(&base, env),
            )),
{
    let mut cur = flatten_add_core(&base);
    let mut fused_any = false;
    while let Some(next) = try_fuse_add_pair_once(&cur)
        invariant
            forall|env: MathEnv| #[trigger]
                math_env_wf(env) && expr_wf(&base, env) ==> (expr_seq_wf(cur@, env) && rat_eq(
                    eval_add_seq(cur@, env),
                    eval_math(&base, env),
                )),
        decreases cur@.len(),
    {
        proof {
            assert forall|env: MathEnv| #[trigger] math_env_wf(env) && expr_wf(&base, env) implies (
            expr_seq_wf(next@, env) && rat_eq(eval_add_seq(next@, env), eval_math(&base, env))) by {
                lemma_eval_add_seq_wf(next@, env);
                lemma_eval_add_seq_wf(cur@, env);
                lemma_eval_math_wf(&base, env);
                lemma_rat_eq_trans(
                    eval_add_seq(next@, env),
                    eval_add_seq(cur@, env),
                    eval_math(&base, env),
                );
            }
        }
        cur = next;
        fused_any = true;
    }
    if !fused_any {
        proof {
            reveal(rat_eq);
        }
        return base;
    }
    let res = rebuild_add_core(&cur);
    proof {
        assert forall|env: MathEnv| #[trigger] math_env_wf(env) && expr_wf(&base, env) implies (
        expr_wf(&res, env) && rat_eq(eval_math(&res, env), eval_math(&base, env))) by {
            lemma_eval_math_wf(&res, env);
            lemma_eval_add_seq_wf(cur@, env);
            lemma_eval_math_wf(&base, env);
            lemma_rat_eq_trans(
                eval_math(&res, env),
                eval_add_seq(cur@, env),
                eval_math(&base, env),
            );
        }
    }
    res
}

pub fn canon_add_step(l: CoreMathExpr, r: CoreMathExpr) -> (res: CoreMathExpr)
    ensures
        forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_wf(&l, env) && expr_wf(&r, env) ==> (expr_wf(&res, env)
                && rat_eq(eval_math(&res, env), rat_add(eval_math(&l, env), eval_math(&r, env)))),
{
    if is_const_zero(&l) {
        proof {
            assert forall|env: MathEnv| #[trigger]
                math_env_wf(env) && expr_wf(&l, env) && expr_wf(&r, env) implies rat_eq(
                eval_math(&r, env),
                rat_add(eval_math(&l, env), eval_math(&r, env)),
            ) by {
                lemma_eval_math_wf(&l, env);
                lemma_eval_math_wf(&r, env);
                assert(rat_eq(eval_math(&l, env), rat_zero())) by {
                    reveal(rat_eq);
                    match l {
                        CoreMathExpr::Const(c) => lemma_mul_basics(c.den as int),
                        _ => {},
                    }
                }
                lemma_rat_add_congr(
                    eval_math(&l, env),
                    rat_zero(),
                    eval_math(&r, env),
                    eval_math(&r, env),
                );
                lemma_rat_add_zero(eval_math(&r, env));
                lemma_rat_eq_trans(
                    rat_add(eval_math(&l, env), eval_math(&r, env)),
                    rat_add(rat_zero(), eval_math(&r, env)),
                    eval_math(&r, env),
                );
                lemma_rat_eq_sym(
                    rat_add(eval_math(&l, env), eval_math(&r, env)),
                    eval_math(&r, env),
                );
            }
        }
        return r;
    }
    if is_const_zero(&r) {
        proof {
            assert forall|env: MathEnv| #[trigger]
                math_env_wf(env) && expr_wf(&l, env) && expr_wf(&r, env) implies rat_eq(
                eval_math(&l, env),
                rat_add(eval_math(&l, env), eval_math(&r, env)),
            ) by {
                lemma_eval_math_wf(&l, env);
                lemma_eval_math_wf(&r, env);
                assert(rat_eq(eval_math(&r, env), rat_zero())) by {
                    reveal(rat_eq);
                    match r {
                        CoreMathExpr::Const(c) => lemma_mul_basics(c.den as int),
                        _ => {},
                    }
                }
                lemma_rat_add_congr(
                    eval_math(&l, env),
                    eval_math(&l, env),
                    eval_math(&r, env),
                    rat_zero(),
                );
                lemma_rat_add_zero(eval_math(&l, env));
                lemma_rat_eq_trans(
                    rat_add(eval_math(&l, env), eval_math(&r, env)),
                    rat_add(eval_math(&l, env), rat_zero()),
                    eval_math(&l, env),
                );
                lemma_rat_eq_sym(
                    rat_add(eval_math(&l, env), eval_math(&r, env)),
                    eval_math(&l, env),
                );
            }
        }
        return l;
    }
    if let (CoreMathExpr::Const(cl), CoreMathExpr::Const(cr)) = (&l, &r) {
        if cl.den > 0 && cr.den > 0 {
            if let Some(s) = core_rat_add(*cl, *cr) {
                return CoreMathExpr::Const(s);
            }
        }
    }
    let raw = CoreMathExpr::Binary(CoreBinOp::Add, Box::new(l), Box::new(r));
    canon_add_fuse_loop(raw)
}

pub fn canon_minmax_step(is_max: bool, l: CoreMathExpr, r: CoreMathExpr) -> (res: CoreMathExpr)
    ensures
        forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_wf(&l, env) && expr_wf(&r, env) ==> (expr_wf(&res, env)
                && rat_eq(
                eval_math(&res, env),
                if is_max {
                    rat_max(eval_math(&l, env), eval_math(&r, env))
                } else {
                    rat_min(eval_math(&l, env), eval_math(&r, env))
                },
            )),
{
    if eq_core_math_expr(&l, &r) {
        proof {
            assert forall|env: MathEnv| #[trigger]
                math_env_wf(env) && expr_wf(&l, env) && expr_wf(&r, env) implies rat_eq(
                eval_math(&l, env),
                if is_max {
                    rat_max(eval_math(&l, env), eval_math(&r, env))
                } else {
                    rat_min(eval_math(&l, env), eval_math(&r, env))
                },
            ) by {
                lemma_eval_math_wf(&l, env);
                lemma_rat_order_props(eval_math(&l, env), eval_math(&l, env));
                reveal(rat_eq);
            }
        }
        return l;
    }
    if let (CoreMathExpr::Const(cl), CoreMathExpr::Const(cr)) = (&l, &r) {
        if cl.den > 0 && cr.den > 0 {
            if let Some(le) = core_rat_le(*cl, *cr) {
                let res = if is_max {
                    if le {
                        CoreMathExpr::Const(*cr)
                    } else {
                        CoreMathExpr::Const(*cl)
                    }
                } else {
                    if le {
                        CoreMathExpr::Const(*cl)
                    } else {
                        CoreMathExpr::Const(*cr)
                    }
                };
                proof {
                    reveal(rat_eq);
                }
                return res;
            }
        }
    }
    let op = if is_max {
        CoreBinOp::Max
    } else {
        CoreBinOp::Min
    };
    if cmp_core_math_expr(&r, &l) < 0 {
        let res = CoreMathExpr::Binary(op, Box::new(r), Box::new(l));
        proof {
            assert forall|env: MathEnv| #[trigger]
                math_env_wf(env) && expr_wf(&l, env) && expr_wf(&r, env) implies (expr_wf(&res, env)
                && rat_eq(
                eval_math(&res, env),
                if is_max {
                    rat_max(eval_math(&l, env), eval_math(&r, env))
                } else {
                    rat_min(eval_math(&l, env), eval_math(&r, env))
                },
            )) by {
                lemma_eval_math_wf(&l, env);
                lemma_eval_math_wf(&r, env);
                if is_max {
                    lemma_rat_max_comm(eval_math(&r, env), eval_math(&l, env));
                } else {
                    lemma_rat_min_comm(eval_math(&r, env), eval_math(&l, env));
                }
            }
        }
        res
    } else {
        let res = CoreMathExpr::Binary(op, Box::new(l), Box::new(r));
        proof {
            reveal(rat_eq);
        }
        res
    }
}

pub fn partition_mul_by_var(factors: &Vec<CoreMathExpr>, var_id: u32) -> (res: (
    Vec<CoreMathExpr>,
    Vec<CoreMathExpr>,
))
    ensures
        forall|k: int|
            0 <= k < res.0@.len() ==> !spec_mentions_var(&(#[trigger] res.0@[k]), var_id),
        forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_seq_wf(factors@, env) ==> (expr_seq_wf(res.0@, env)
                && expr_seq_wf(res.1@, env) && rat_eq(
                rat_mul(eval_mul_seq(res.0@, env), eval_mul_seq(res.1@, env)),
                eval_mul_seq(factors@, env),
            )),
{
    let mut inv: Vec<CoreMathExpr> = Vec::new();
    let mut var: Vec<CoreMathExpr> = Vec::new();
    proof {
        assert(factors@.subrange(0, 0) =~= Seq::<CoreMathExpr>::empty());
        assert forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_seq_wf(factors@, env) implies (expr_seq_wf(inv@, env)
            && expr_seq_wf(var@, env) && rat_eq(
            rat_mul(eval_mul_seq(inv@, env), eval_mul_seq(var@, env)),
            eval_mul_seq(factors@.subrange(0, 0), env),
        )) by {
            assert(inv@ =~= Seq::<CoreMathExpr>::empty());
            assert(var@ =~= Seq::<CoreMathExpr>::empty());
            lemma_expr_seq_wf_empty(env);
            lemma_rat_mul_one_zero(rat_one());
        }
    }
    let mut i: usize = 0;
    while i < factors.len()
        invariant
            0 <= i <= factors@.len(),
            forall|k: int|
                0 <= k < inv@.len() ==> !spec_mentions_var(&(#[trigger] inv@[k]), var_id),
            forall|env: MathEnv| #[trigger]
                math_env_wf(env) && expr_seq_wf(factors@, env) ==> (expr_seq_wf(inv@, env)
                    && expr_seq_wf(var@, env) && rat_eq(
                    rat_mul(eval_mul_seq(inv@, env), eval_mul_seq(var@, env)),
                    eval_mul_seq(factors@.subrange(0, i as int), env),
                )),
        decreases factors@.len() - i,
    {
        let ghost prev_inv = inv@;
        let ghost prev_var = var@;
        let ghost prev_sub = factors@.subrange(0, i as int);
        let is_var = mentions_var(&factors[i], var_id);
        if is_var {
            var.push(dup_expr(&factors[i]));
        } else {
            inv.push(dup_expr(&factors[i]));
        }
        proof {
            assert(factors@.subrange(0, (i + 1) as int) =~= prev_sub.push(factors@[i as int]));
            assert forall|env: MathEnv| #[trigger]
                math_env_wf(env) && expr_seq_wf(factors@, env) implies (expr_seq_wf(inv@, env)
                && expr_seq_wf(var@, env) && rat_eq(
                rat_mul(eval_mul_seq(inv@, env), eval_mul_seq(var@, env)),
                eval_mul_seq(factors@.subrange(0, (i + 1) as int), env),
            )) by {
                lemma_expr_seq_wf_subrange(factors@, 0, i as int, env);
                lemma_expr_seq_wf_get(factors@, i as int, env);
                lemma_eval_mul_seq_wf(prev_inv, env);
                lemma_eval_mul_seq_wf(prev_var, env);
                lemma_eval_mul_seq_wf(prev_sub, env);
                lemma_eval_math_wf(&factors@[i as int], env);
                lemma_eval_mul_seq_push(prev_sub, factors@[i as int], env);
                let vi = eval_mul_seq(prev_inv, env);
                let vv = eval_mul_seq(prev_var, env);
                let vf = eval_math(&factors@[i as int], env);
                if is_var {
                    lemma_expr_seq_wf_push(prev_var, factors@[i as int], env);
                    lemma_eval_mul_seq_push(prev_var, factors@[i as int], env);
                    lemma_rat_mul_assoc(vi, vv, vf);
                    lemma_rat_eq_sym(rat_mul(rat_mul(vi, vv), vf), rat_mul(vi, rat_mul(vv, vf)));
                    lemma_rat_mul_congr(rat_mul(vi, vv), eval_mul_seq(prev_sub, env), vf, vf);
                    lemma_rat_eq_trans(
                        rat_mul(vi, rat_mul(vv, vf)),
                        rat_mul(rat_mul(vi, vv), vf),
                        rat_mul(eval_mul_seq(prev_sub, env), vf),
                    );
                } else {
                    lemma_expr_seq_wf_push(prev_inv, factors@[i as int], env);
                    lemma_eval_mul_seq_push(prev_inv, factors@[i as int], env);
                    lemma_rat_mul_assoc(vi, vf, vv);
                    lemma_rat_mul_comm(vf, vv);
                    lemma_rat_mul_congr(vi, vi, rat_mul(vf, vv), rat_mul(vv, vf));
                    lemma_rat_mul_assoc(vi, vv, vf);
                    lemma_rat_eq_sym(rat_mul(rat_mul(vi, vv), vf), rat_mul(vi, rat_mul(vv, vf)));
                    lemma_rat_mul_congr(rat_mul(vi, vv), eval_mul_seq(prev_sub, env), vf, vf);
                    lemma_rat_eq_trans(
                        rat_mul(rat_mul(vi, vf), vv),
                        rat_mul(vi, rat_mul(vf, vv)),
                        rat_mul(vi, rat_mul(vv, vf)),
                    );
                    lemma_rat_eq_trans(
                        rat_mul(rat_mul(vi, vf), vv),
                        rat_mul(vi, rat_mul(vv, vf)),
                        rat_mul(rat_mul(vi, vv), vf),
                    );
                    lemma_rat_eq_trans(
                        rat_mul(rat_mul(vi, vf), vv),
                        rat_mul(rat_mul(vi, vv), vf),
                        rat_mul(eval_mul_seq(prev_sub, env), vf),
                    );
                }
            }
        }
        i = i + 1;
    }
    proof {
        assert(factors@.subrange(0, factors@.len() as int) =~= factors@);
    }
    (inv, var)
}

pub(super) fn canon_reduce_sum_zero(var_id: u32, lo: i64, hi: i64, body: &CoreMathExpr) -> (res:
    CoreMathExpr)
    requires
        var_id != CORE_LOG2E_ATOM_ID,
        exists|c: CoreRat| *body == CoreMathExpr::Const(c) && core_rat_wf(c) && c.num == 0,
    ensures
        forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_wf(
                &CoreMathExpr::ReduceSum { var_id, lo, hi, body: Box::new(*body) },
                env,
            ) ==> (expr_wf(&res, env) && rat_eq(
                eval_math(&res, env),
                eval_reduce_sum(var_id, lo as int, hi as int, *body, env),
            )),
{
    let z = CoreMathExpr::Const(core_rat_zero());
    proof {
        assert forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_wf(
                &CoreMathExpr::ReduceSum { var_id, lo, hi, body: Box::new(*body) },
                env,
            ) implies (expr_wf(&z, env) && rat_eq(
            eval_math(&z, env),
            eval_reduce_sum(var_id, lo as int, hi as int, *body, env),
        )) by {
            match body {
                CoreMathExpr::Const(c) => {
                    lemma_eval_reduce_sum_zero(var_id, lo as int, hi as int, *c, env);
                    lemma_reduce_sum_val_wf(var_id, lo as int, hi as int, *body, env);
                    lemma_rat_eq_sym(
                        eval_reduce_sum(var_id, lo as int, hi as int, *body, env),
                        rat_zero(),
                    );
                },
                _ => {},
            }
        }
    }
    z
}

pub(super) fn canon_reduce_sum_add_combine(
    var_id: u32,
    lo: i64,
    hi: i64,
    a: Ghost<CoreMathExpr>,
    b: Ghost<CoreMathExpr>,
    sa: CoreMathExpr,
    sb: CoreMathExpr,
) -> (res: CoreMathExpr)
    requires
        var_id != CORE_LOG2E_ATOM_ID,
        forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_wf(
                &CoreMathExpr::ReduceSum { var_id, lo, hi, body: Box::new(a@) },
                env,
            ) ==> (expr_wf(&sa, env) && rat_eq(
                eval_math(&sa, env),
                eval_reduce_sum(var_id, lo as int, hi as int, a@, env),
            )),
        forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_wf(
                &CoreMathExpr::ReduceSum { var_id, lo, hi, body: Box::new(b@) },
                env,
            ) ==> (expr_wf(&sb, env) && rat_eq(
                eval_math(&sb, env),
                eval_reduce_sum(var_id, lo as int, hi as int, b@, env),
            )),
    ensures
        forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_wf(
                &CoreMathExpr::ReduceSum {
                    var_id,
                    lo,
                    hi,
                    body: Box::new(
                        CoreMathExpr::Binary(CoreBinOp::Add, Box::new(a@), Box::new(b@)),
                    ),
                },
                env,
            ) ==> (expr_wf(&res, env) && rat_eq(
                eval_math(&res, env),
                eval_reduce_sum(
                    var_id,
                    lo as int,
                    hi as int,
                    CoreMathExpr::Binary(CoreBinOp::Add, Box::new(a@), Box::new(b@)),
                    env,
                ),
            )),
{
    let res = canon_add_step(sa, sb);
    proof {
        let ab = CoreMathExpr::Binary(CoreBinOp::Add, Box::new(a@), Box::new(b@));
        assert forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_wf(
                &CoreMathExpr::ReduceSum { var_id, lo, hi, body: Box::new(ab) },
                env,
            ) implies (expr_wf(&res, env) && rat_eq(
            eval_math(&res, env),
            eval_reduce_sum(var_id, lo as int, hi as int, ab, env),
        )) by {
            let ra = CoreMathExpr::ReduceSum { var_id, lo, hi, body: Box::new(a@) };
            let rb = CoreMathExpr::ReduceSum { var_id, lo, hi, body: Box::new(b@) };
            assert(expr_wf(&ra, env)) by {
                assert forall|k: int| (lo as int) <= k < (hi as int) implies expr_wf(
                    &a@,
                    #[trigger] env_bind(env, var_id, k),
                ) by {
                    assert(expr_wf(&ab, env_bind(env, var_id, k)));
                }
            }
            assert(expr_wf(&rb, env)) by {
                assert forall|k: int| (lo as int) <= k < (hi as int) implies expr_wf(
                    &b@,
                    #[trigger] env_bind(env, var_id, k),
                ) by {
                    assert(expr_wf(&ab, env_bind(env, var_id, k)));
                }
            }
            lemma_eval_math_wf(&sa, env);
            lemma_eval_math_wf(&sb, env);
            lemma_eval_math_wf(&res, env);
            lemma_reduce_sum_val_wf(var_id, lo as int, hi as int, a@, env);
            lemma_reduce_sum_val_wf(var_id, lo as int, hi as int, b@, env);
            lemma_reduce_sum_val_wf(var_id, lo as int, hi as int, ab, env);
            lemma_rat_add_congr(
                eval_math(&sa, env),
                eval_reduce_sum(var_id, lo as int, hi as int, a@, env),
                eval_math(&sb, env),
                eval_reduce_sum(var_id, lo as int, hi as int, b@, env),
            );
            lemma_eval_reduce_sum_add(var_id, lo as int, hi as int, a@, b@, env);
            lemma_rat_eq_sym(
                eval_reduce_sum(var_id, lo as int, hi as int, ab, env),
                rat_add(
                    eval_reduce_sum(var_id, lo as int, hi as int, a@, env),
                    eval_reduce_sum(var_id, lo as int, hi as int, b@, env),
                ),
            );
            lemma_rat_eq_trans(
                eval_math(&res, env),
                rat_add(eval_math(&sa, env), eval_math(&sb, env)),
                rat_add(
                    eval_reduce_sum(var_id, lo as int, hi as int, a@, env),
                    eval_reduce_sum(var_id, lo as int, hi as int, b@, env),
                ),
            );
            lemma_rat_eq_trans(
                eval_math(&res, env),
                rat_add(
                    eval_reduce_sum(var_id, lo as int, hi as int, a@, env),
                    eval_reduce_sum(var_id, lo as int, hi as int, b@, env),
                ),
                eval_reduce_sum(var_id, lo as int, hi as int, ab, env),
            );
        }
    }
    res
}

pub(super) fn canon_reduce_sum_div_combine(
    var_id: u32,
    lo: i64,
    hi: i64,
    num: Ghost<CoreMathExpr>,
    den: CoreMathExpr,
    sn: CoreMathExpr,
) -> (res: CoreMathExpr)
    requires
        var_id != CORE_LOG2E_ATOM_ID,
        lo < hi,
        !spec_mentions_var(&den, var_id),
        forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_wf(
                &CoreMathExpr::ReduceSum { var_id, lo, hi, body: Box::new(num@) },
                env,
            ) ==> (expr_wf(&sn, env) && rat_eq(
                eval_math(&sn, env),
                eval_reduce_sum(var_id, lo as int, hi as int, num@, env),
            )),
    ensures
        forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_wf(
                &CoreMathExpr::ReduceSum {
                    var_id,
                    lo,
                    hi,
                    body: Box::new(
                        CoreMathExpr::Binary(CoreBinOp::Div, Box::new(num@), Box::new(den)),
                    ),
                },
                env,
            ) ==> (expr_wf(&res, env) && rat_eq(
                eval_math(&res, env),
                eval_reduce_sum(
                    var_id,
                    lo as int,
                    hi as int,
                    CoreMathExpr::Binary(CoreBinOp::Div, Box::new(num@), Box::new(den)),
                    env,
                ),
            )),
{
    let ghost den_g = den;
    let res = canon_div_step(sn, den);
    proof {
        let body = CoreMathExpr::Binary(CoreBinOp::Div, Box::new(num@), Box::new(den_g));
        assert forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_wf(
                &CoreMathExpr::ReduceSum { var_id, lo, hi, body: Box::new(body) },
                env,
            ) implies (expr_wf(&res, env) && rat_eq(
            eval_math(&res, env),
            eval_reduce_sum(var_id, lo as int, hi as int, body, env),
        )) by {
            let e_lo = env_bind(env, var_id, lo as int);
            assert(expr_wf(&body, e_lo));
            lemma_eval_independent_of_var(&den_g, env, var_id, lo as int);
            assert(expr_wf(&den_g, env));
            assert(!rat_eq(eval_math(&den_g, env), rat_zero()));
            let rn = CoreMathExpr::ReduceSum { var_id, lo, hi, body: Box::new(num@) };
            assert(expr_wf(&rn, env)) by {
                assert forall|k: int| (lo as int) <= k < (hi as int) implies expr_wf(
                    &num@,
                    #[trigger] env_bind(env, var_id, k),
                ) by {
                    assert(expr_wf(&body, env_bind(env, var_id, k)));
                }
            }
            lemma_eval_math_wf(&sn, env);
            lemma_eval_math_wf(&den_g, env);
            lemma_eval_math_wf(&res, env);
            lemma_reduce_sum_val_wf(var_id, lo as int, hi as int, num@, env);
            lemma_reduce_sum_val_wf(var_id, lo as int, hi as int, body, env);
            lemma_rat_div_congr(
                eval_math(&sn, env),
                eval_reduce_sum(var_id, lo as int, hi as int, num@, env),
                eval_math(&den_g, env),
                eval_math(&den_g, env),
            );
            lemma_eval_reduce_sum_div(var_id, lo as int, hi as int, num@, den_g, env);
            lemma_rat_eq_sym(
                eval_reduce_sum(var_id, lo as int, hi as int, body, env),
                rat_div(
                    eval_reduce_sum(var_id, lo as int, hi as int, num@, env),
                    eval_math(&den_g, env),
                ),
            );
            lemma_rat_eq_trans(
                eval_math(&res, env),
                rat_div(eval_math(&sn, env), eval_math(&den_g, env)),
                rat_div(
                    eval_reduce_sum(var_id, lo as int, hi as int, num@, env),
                    eval_math(&den_g, env),
                ),
            );
            lemma_rat_eq_trans(
                eval_math(&res, env),
                rat_div(
                    eval_reduce_sum(var_id, lo as int, hi as int, num@, env),
                    eval_math(&den_g, env),
                ),
                eval_reduce_sum(var_id, lo as int, hi as int, body, env),
            );
        }
    }
    res
}

pub proof fn lemma_hoist_reduce_sum_env(
    var_id: u32,
    lo: i64,
    hi: i64,
    other: CoreMathExpr,
    factors: Seq<CoreMathExpr>,
    inv: Seq<CoreMathExpr>,
    var: Seq<CoreMathExpr>,
    inv_e: CoreMathExpr,
    var_e: CoreMathExpr,
    inner: CoreMathExpr,
    res: CoreMathExpr,
    env: MathEnv,
)
    requires
        math_env_wf(env),
        var_id != CORE_LOG2E_ATOM_ID,
        lo < hi,
        !spec_mentions_var(&inv_e, var_id),
        inner == (CoreMathExpr::ReduceSum { var_id, lo, hi, body: Box::new(var_e) }),
        expr_wf(&CoreMathExpr::ReduceSum { var_id, lo, hi, body: Box::new(other) }, env),
        forall|e: MathEnv| #[trigger]
            math_env_wf(e) && expr_wf(&other, e) ==> (expr_seq_wf(factors, e) && rat_eq(
                eval_mul_seq(factors, e),
                eval_math(&other, e),
            )),
        forall|e: MathEnv| #[trigger]
            math_env_wf(e) && expr_seq_wf(factors, e) ==> (expr_seq_wf(inv, e) && expr_seq_wf(
                var,
                e,
            ) && rat_eq(
                rat_mul(eval_mul_seq(inv, e), eval_mul_seq(var, e)),
                eval_mul_seq(factors, e),
            )),
        forall|e: MathEnv| #[trigger]
            math_env_wf(e) && expr_seq_wf(inv, e) ==> (expr_wf(&inv_e, e) && rat_eq(
                eval_math(&inv_e, e),
                eval_mul_seq(inv, e),
            )),
        forall|e: MathEnv| #[trigger]
            math_env_wf(e) && expr_seq_wf(var, e) ==> (expr_wf(&var_e, e) && rat_eq(
                eval_math(&var_e, e),
                eval_mul_seq(var, e),
            )),
        expr_wf(&inv_e, env) && expr_wf(&inner, env) ==> (expr_wf(&res, env) && rat_eq(
            eval_math(&res, env),
            rat_mul(eval_math(&inv_e, env), eval_math(&inner, env)),
        )),
    ensures
        expr_wf(&res, env),
        rat_eq(eval_math(&res, env), eval_reduce_sum(var_id, lo as int, hi as int, other, env)),
{
    let e_lo = env_bind(env, var_id, lo as int);
    lemma_env_bind_wf(env, var_id, lo as int);
    assert(expr_wf(&other, e_lo));
    assert(expr_seq_wf(factors, e_lo));
    assert(expr_seq_wf(inv, e_lo));
    assert(expr_wf(&inv_e, e_lo));
    lemma_eval_independent_of_var(&inv_e, env, var_id, lo as int);
    assert(expr_wf(&inv_e, env));
    assert(expr_wf(&inner, env)) by {
        assert forall|k: int| (lo as int) <= k < (hi as int) implies expr_wf(
            &var_e,
            #[trigger] env_bind(env, var_id, k),
        ) by {
            lemma_env_bind_wf(env, var_id, k);
            assert(expr_wf(&other, env_bind(env, var_id, k)));
        }
    }
    let prod_body = CoreMathExpr::Binary(CoreBinOp::Mul, Box::new(inv_e), Box::new(var_e));
    assert forall|k: int| (lo as int) <= k < (hi as int) implies expr_wf(
        &prod_body,
        #[trigger] env_bind(env, var_id, k),
    ) && rat_eq(
        eval_math(&prod_body, env_bind(env, var_id, k)),
        eval_math(&other, env_bind(env, var_id, k)),
    ) by {
        let ek = env_bind(env, var_id, k);
        lemma_env_bind_wf(env, var_id, k);
        assert(expr_wf(&other, ek));
        lemma_eval_math_wf(&inv_e, ek);
        lemma_eval_math_wf(&var_e, ek);
        lemma_eval_math_wf(&other, ek);
        lemma_eval_mul_seq_wf(inv, ek);
        lemma_eval_mul_seq_wf(var, ek);
        lemma_eval_mul_seq_wf(factors, ek);
        lemma_rat_mul_congr(
            eval_math(&inv_e, ek),
            eval_mul_seq(inv, ek),
            eval_math(&var_e, ek),
            eval_mul_seq(var, ek),
        );
        lemma_rat_eq_trans(
            eval_math(&prod_body, ek),
            rat_mul(eval_mul_seq(inv, ek), eval_mul_seq(var, ek)),
            eval_mul_seq(factors, ek),
        );
        lemma_rat_eq_trans(
            eval_math(&prod_body, ek),
            eval_mul_seq(factors, ek),
            eval_math(&other, ek),
        );
    }
    lemma_eval_reduce_sum_scale(var_id, lo as int, hi as int, inv_e, var_e, env);
    lemma_eval_reduce_sum_congr(var_id, lo as int, hi as int, prod_body, other, env);
    lemma_eval_math_wf(&res, env);
    lemma_eval_math_wf(&inv_e, env);
    lemma_eval_math_wf(&inner, env);
    lemma_reduce_sum_val_wf(var_id, lo as int, hi as int, prod_body, env);
    lemma_reduce_sum_val_wf(var_id, lo as int, hi as int, other, env);
    lemma_rat_eq_sym(
        eval_reduce_sum(var_id, lo as int, hi as int, prod_body, env),
        rat_mul(eval_math(&inv_e, env), eval_math(&inner, env)),
    );
    lemma_rat_eq_trans(
        eval_math(&res, env),
        rat_mul(eval_math(&inv_e, env), eval_math(&inner, env)),
        eval_reduce_sum(var_id, lo as int, hi as int, prod_body, env),
    );
    lemma_rat_eq_trans(
        eval_math(&res, env),
        eval_reduce_sum(var_id, lo as int, hi as int, prod_body, env),
        eval_reduce_sum(var_id, lo as int, hi as int, other, env),
    );
}

pub(super) fn canon_reduce_sum_hoist(var_id: u32, lo: i64, hi: i64, other: CoreMathExpr) -> (res:
    CoreMathExpr)
    requires
        var_id != CORE_LOG2E_ATOM_ID,
        lo < hi,
    ensures
        forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_wf(
                &CoreMathExpr::ReduceSum { var_id, lo, hi, body: Box::new(other) },
                env,
            ) ==> (expr_wf(&res, env) && rat_eq(
                eval_math(&res, env),
                eval_reduce_sum(var_id, lo as int, hi as int, other, env),
            )),
{
    let factors = flatten_mul_core(&other);
    if factors.len() >= 2 {
        let (inv, var) = partition_mul_by_var(&factors, var_id);
        if !inv.is_empty() && !var.is_empty() {
            let inv_e = rebuild_mul_core(&inv);
            let var_e = rebuild_mul_core(&var);
            let ghost inv_e_g = inv_e;
            let ghost var_e_g = var_e;
            let inner = CoreMathExpr::ReduceSum { var_id, lo, hi, body: Box::new(var_e) };
            let ghost inner_g = inner;
            let res = canon_mul_step(inv_e, inner);
            proof {
                assert forall|env: MathEnv| #[trigger]
                    math_env_wf(env) && expr_wf(
                        &CoreMathExpr::ReduceSum { var_id, lo, hi, body: Box::new(other) },
                        env,
                    ) implies (expr_wf(&res, env) && rat_eq(
                    eval_math(&res, env),
                    eval_reduce_sum(var_id, lo as int, hi as int, other, env),
                )) by {
                    lemma_hoist_reduce_sum_env(
                        var_id,
                        lo,
                        hi,
                        other,
                        factors@,
                        inv@,
                        var@,
                        inv_e_g,
                        var_e_g,
                        inner_g,
                        res,
                        env,
                    );
                }
            }
            return res;
        }
    }
    let res = CoreMathExpr::ReduceSum { var_id, lo, hi, body: Box::new(other) };
    proof {
        reveal(rat_eq);
    }
    res
}

pub fn canon_reduce_sum_step(var_id: u32, lo: i64, hi: i64, body: CoreMathExpr) -> (res:
    CoreMathExpr)
    ensures
        forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_wf(
                &CoreMathExpr::ReduceSum { var_id, lo, hi, body: Box::new(body) },
                env,
            ) ==> (expr_wf(&res, env) && rat_eq(
                eval_math(&res, env),
                eval_reduce_sum(var_id, lo as int, hi as int, body, env),
            )),
    decreases body,
{
    if var_id == CORE_LOG2E_ATOM_ID {
        return CoreMathExpr::ReduceSum { var_id, lo, hi, body: Box::new(body) };
    }
    if hi <= lo {
        let z = CoreMathExpr::Const(core_rat_zero());
        proof {
            reveal(rat_eq);
        }
        return z;
    }
    if is_const_zero(&body) {
        return canon_reduce_sum_zero(var_id, lo, hi, &body);
    }
    match body {
        CoreMathExpr::Binary(CoreBinOp::Add, a, b) => {
            let ghost ag = *a;
            let ghost bg = *b;
            let sa = canon_reduce_sum_step(var_id, lo, hi, *a);
            let sb = canon_reduce_sum_step(var_id, lo, hi, *b);
            canon_reduce_sum_add_combine(var_id, lo, hi, Ghost(ag), Ghost(bg), sa, sb)
        },
        CoreMathExpr::Binary(CoreBinOp::Div, num, den) if !mentions_var(&den, var_id) => {
            let ghost ng = *num;
            let sn = canon_reduce_sum_step(var_id, lo, hi, *num);
            canon_reduce_sum_div_combine(var_id, lo, hi, Ghost(ng), *den, sn)
        },
        other => canon_reduce_sum_hoist(var_id, lo, hi, other),
    }
}

} // verus!
