//! Certified local unary, fraction, and multiplicative canonicalization steps over
//! [`CoreMathExpr`].
use super::canon_seq::*;
use super::math::*;
use super::poly::*;
use crate::numerics::rat::*;
#[cfg(verus_only)]
use vstd::arithmetic::mul::lemma_mul_basics;
use vstd::prelude::*;

verus! {

broadcast use group_rat_wf;
// ============================================================================
// 4. Certified Local Algebraic Steps (Unary, Div, Mul, Add, ReduceSum)
// ============================================================================

pub fn is_const_zero(e: &CoreMathExpr) -> (res: bool)
    ensures
        res ==> exists|c: CoreRat| *e == CoreMathExpr::Const(c) && core_rat_wf(c) && c.num == 0,
{
    match e {
        CoreMathExpr::Const(c) if c.den > 0 && c.num == 0 => {
            proof {
                assert(*e == CoreMathExpr::Const(*c) && core_rat_wf(*c) && c.num == 0);
            }
            true
        },
        _ => false,
    }
}

pub fn is_const_one(e: &CoreMathExpr) -> (res: bool)
    ensures
        res ==> *e == CoreMathExpr::Const(CoreRat { num: 1, den: 1 }),
{
    match e {
        CoreMathExpr::Const(c) => c.num == 1 && c.den == 1,
        _ => false,
    }
}

pub fn find_log2e_idx(factors: &Vec<CoreMathExpr>) -> (res: Option<usize>)
    ensures
        match res {
            Some(idx) => idx < factors@.len() && factors@[idx as int] == CoreMathExpr::Atom(
                CORE_LOG2E_ATOM_ID,
            ),
            None => true,
        },
{
    let mut i: usize = 0;
    while i < factors.len()
        invariant
            0 <= i <= factors@.len(),
        decreases factors@.len() - i,
    {
        if matches!(factors[i], CoreMathExpr::Atom(id) if id == CORE_LOG2E_ATOM_ID) {
            return Some(i);
        }
        i = i + 1;
    }
    None
}

pub fn strip_mul_log2e(e: &CoreMathExpr) -> (res: Option<CoreMathExpr>)
    ensures
        match res {
            Some(x) => forall|env: MathEnv| #[trigger]
                math_env_wf(env) && expr_wf(e, env) ==> (expr_wf(&x, env) && rat_eq(
                    eval_math(e, env),
                    rat_mul(eval_math(&x, env), env.log2e),
                )),
            None => true,
        },
{
    let factors = flatten_mul_core(e);
    let i = match find_log2e_idx(&factors) {
        Some(idx) => idx,
        None => return None,
    };
    let rem = remove_expr_at(&factors, i);
    let x = rebuild_mul_core(&rem);
    proof {
        assert forall|env: MathEnv| #[trigger] math_env_wf(env) && expr_wf(e, env) implies (expr_wf(
            &x,
            env,
        ) && rat_eq(eval_math(e, env), rat_mul(eval_math(&x, env), env.log2e))) by {
            lemma_eval_mul_seq_remove(factors@, i as int, env);
            lemma_eval_mul_seq_wf(factors@, env);
            lemma_eval_mul_seq_wf(rem@, env);
            lemma_eval_math_wf(e, env);
            lemma_eval_math_wf(&x, env);
            lemma_env_atom_wf(env, CORE_LOG2E_ATOM_ID);
            lemma_env_log2e(env);
            lemma_rat_eq_sym(eval_math(&x, env), eval_mul_seq(rem@, env));
            lemma_rat_mul_congr(
                eval_mul_seq(rem@, env),
                eval_math(&x, env),
                (env.atom_val)(CORE_LOG2E_ATOM_ID),
                env.log2e,
            );
            lemma_rat_eq_sym(eval_mul_seq(factors@, env), eval_math(e, env));
            lemma_rat_eq_trans(
                eval_math(e, env),
                eval_mul_seq(factors@, env),
                rat_mul(eval_mul_seq(rem@, env), (env.atom_val)(CORE_LOG2E_ATOM_ID)),
            );
            lemma_rat_eq_trans(
                eval_math(e, env),
                rat_mul(eval_mul_seq(rem@, env), (env.atom_val)(CORE_LOG2E_ATOM_ID)),
                rat_mul(eval_math(&x, env), env.log2e),
            );
        }
    }
    Some(x)
}

pub fn match_one_plus_exp_core(den: &CoreMathExpr) -> (res: Option<CoreMathExpr>)
    ensures
        match res {
            Some(arg) => forall|env: MathEnv| #[trigger]
                math_env_wf(env) && expr_wf(den, env) ==> (expr_wf(&arg, env) && rat_eq(
                    eval_math(den, env),
                    rat_add(rat_one(), (env.exp_fn)(eval_math(&arg, env))),
                )),
            None => true,
        },
{
    match den {
        CoreMathExpr::Binary(CoreBinOp::Add, l, r) => {
            if is_const_one(l) {
                if let CoreMathExpr::Unary(CoreUnaryOp::Exp, arg) = &**r {
                    let res = dup_expr(arg);
                    proof {
                        assert forall|env: MathEnv| #[trigger]
                            math_env_wf(env) && expr_wf(den, env) implies (expr_wf(&res, env)
                            && rat_eq(
                            eval_math(den, env),
                            rat_add(rat_one(), (env.exp_fn)(eval_math(&res, env))),
                        )) by {
                            assert(expr_wf(&**r, env));
                            assert(expr_wf(&res, env));
                            assert(eval_math(&**l, env) == rat_one());
                            assert(eval_math(&**r, env) == (env.exp_fn)(eval_math(&res, env)));
                            lemma_eval_math_wf(&res, env);
                            lemma_env_exp_props(env, eval_math(&res, env));
                            reveal(rat_eq);
                        }
                    }
                    return Some(res);
                }
            }
            if is_const_one(r) {
                if let CoreMathExpr::Unary(CoreUnaryOp::Exp, arg) = &**l {
                    let res = dup_expr(arg);
                    proof {
                        assert forall|env: MathEnv| #[trigger]
                            math_env_wf(env) && expr_wf(den, env) implies (expr_wf(&res, env)
                            && rat_eq(
                            eval_math(den, env),
                            rat_add(rat_one(), (env.exp_fn)(eval_math(&res, env))),
                        )) by {
                            assert(expr_wf(&**l, env));
                            assert(expr_wf(&res, env));
                            assert(eval_math(&**r, env) == rat_one());
                            assert(eval_math(&**l, env) == (env.exp_fn)(eval_math(&res, env)));
                            lemma_eval_math_wf(&res, env);
                            lemma_env_exp_props(env, eval_math(&res, env));
                            lemma_rat_add_comm((env.exp_fn)(eval_math(&res, env)), rat_one());
                        }
                    }
                    return Some(res);
                }
            }
            None
        },
        _ => None,
    }
}

pub proof fn lemma_silu_div_from_neg_pair(env: MathEnv, vx: SpecRat, varg: SpecRat, vden: SpecRat)
    requires
        math_env_wf(env),
        rat_wf(vx),
        rat_wf(varg),
        rat_wf(vden),
        rat_eq(varg, rat_neg(vx)),
        rat_eq(vden, rat_add(rat_one(), (env.exp_fn)(varg))),
        !rat_eq(vden, rat_zero()),
    ensures
        rat_eq((env.silu_fn)(vx), rat_div(vx, vden)),
{
    lemma_env_exp_props(env, varg);
    lemma_env_exp_props(env, rat_neg(vx));
    lemma_env_unary_congr(env, CoreUnaryOp::Exp, varg, rat_neg(vx));
    lemma_rat_add_congr(rat_one(), rat_one(), (env.exp_fn)(varg), (env.exp_fn)(rat_neg(vx)));
    lemma_rat_eq_trans(
        vden,
        rat_add(rat_one(), (env.exp_fn)(varg)),
        rat_add(rat_one(), (env.exp_fn)(rat_neg(vx))),
    );
    lemma_env_silu_div_exp(env, vx);
    lemma_env_silu_props(env, vx);
    lemma_rat_eq_sym(vden, rat_add(rat_one(), (env.exp_fn)(rat_neg(vx))));
    lemma_rat_div_congr(vx, vx, rat_add(rat_one(), (env.exp_fn)(rat_neg(vx))), vden);
    lemma_rat_eq_sym(rat_div(vx, rat_add(rat_one(), (env.exp_fn)(rat_neg(vx)))), (env.silu_fn)(vx));
    lemma_rat_eq_trans(
        (env.silu_fn)(vx),
        rat_div(vx, rat_add(rat_one(), (env.exp_fn)(rat_neg(vx)))),
        rat_div(vx, vden),
    );
}

pub fn canon_neg_step(nb: CoreMathExpr) -> (res: CoreMathExpr)
    ensures
        forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_wf(&nb, env) ==> (expr_wf(&res, env) && rat_eq(
                eval_math(&res, env),
                rat_neg(eval_math(&nb, env)),
            )),
{
    if let CoreMathExpr::Const(c) = nb {
        if c.den > 0 {
            if let Some(nc) = core_rat_neg(c) {
                return CoreMathExpr::Const(nc);
            }
        }
    }
    let c_neg = CoreMathExpr::Const(core_rat_neg_one());
    let res = CoreMathExpr::Binary(CoreBinOp::Mul, Box::new(c_neg), Box::new(nb));
    proof {
        assert forall|env: MathEnv| #[trigger] math_env_wf(env) && expr_wf(&nb, env) implies (
        expr_wf(&res, env) && rat_eq(eval_math(&res, env), rat_neg(eval_math(&nb, env)))) by {
            assert(expr_wf(&c_neg, env));
            assert(eval_math(&c_neg, env) == rat_from_int(-1));
            lemma_eval_math_wf(&nb, env);
            lemma_rat_mul_neg_one(eval_math(&nb, env));
        }
    }
    res
}

pub(super) fn canon_abs_nonneg_step(nb: &CoreMathExpr) -> (res: CoreMathExpr)
    requires
        matches!(
            *nb,
            CoreMathExpr::Unary(
                CoreUnaryOp::Exp
                | CoreUnaryOp::Exp2
                | CoreUnaryOp::Sigmoid
                | CoreUnaryOp::Sqrt
                | CoreUnaryOp::OpaqueNonneg(_),
                _
            )
        ),
    ensures
        forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_wf(nb, env) ==> (expr_wf(&res, env) && rat_eq(
                eval_math(&res, env),
                rat_abs(eval_math(nb, env)),
            )),
{
    let res = dup_expr(nb);
    proof {
        assert forall|env: MathEnv| #[trigger] math_env_wf(env) && expr_wf(nb, env) implies (
        expr_wf(&res, env) && rat_eq(eval_math(&res, env), rat_abs(eval_math(nb, env)))) by {
            match nb {
                CoreMathExpr::Unary(op, inner) => {
                    lemma_eval_math_wf(&**inner, env);
                    let x = eval_math(&**inner, env);
                    match *op {
                        CoreUnaryOp::Exp => lemma_env_exp_props(env, x),
                        CoreUnaryOp::Exp2 => lemma_env_exp2_props(env, x),
                        CoreUnaryOp::Sigmoid => lemma_env_sigmoid_props(env, x),
                        CoreUnaryOp::Sqrt => lemma_env_sqrt_props(env, x),
                        CoreUnaryOp::OpaqueNonneg(id) => lemma_env_opaque_nonneg_props(env, id, x),
                        _ => {},
                    }
                    lemma_eval_math_wf(nb, env);
                    lemma_rat_abs_sign(eval_math(nb, env));
                    lemma_rat_eq_sym(rat_abs(eval_math(nb, env)), eval_math(nb, env));
                },
                _ => {},
            }
        }
    }
    res
}

pub fn canon_abs_manifest_neg_step(nb: &CoreMathExpr) -> (res: Option<CoreMathExpr>)
    ensures
        match res {
            Some(r) => forall|env: MathEnv| #[trigger]
                math_env_wf(env) && expr_wf(nb, env) ==> (expr_wf(&r, env) && rat_eq(
                    eval_math(&r, env),
                    rat_abs(eval_math(nb, env)),
                )),
            None => true,
        },
{
    let pos = match extract_manifest_neg_core(nb) {
        Some(v) => v,
        None => return None,
    };
    let ghost pos_g = pos;
    let res = CoreMathExpr::Unary(CoreUnaryOp::Abs, Box::new(pos));
    proof {
        assert forall|env: MathEnv| #[trigger] math_env_wf(env) && expr_wf(nb, env) implies (
        expr_wf(&res, env) && rat_eq(eval_math(&res, env), rat_abs(eval_math(nb, env)))) by {
            lemma_eval_math_wf(nb, env);
            lemma_eval_math_wf(&pos_g, env);
            let vp = eval_math(&pos_g, env);
            lemma_rat_abs_congr(eval_math(nb, env), rat_neg(vp));
            lemma_rat_abs_props(vp, vp);
            lemma_rat_eq_trans(rat_abs(eval_math(nb, env)), rat_abs(rat_neg(vp)), rat_abs(vp));
            lemma_rat_eq_sym(rat_abs(eval_math(nb, env)), rat_abs(vp));
        }
    }
    Some(res)
}

pub fn canon_abs_step(nb: CoreMathExpr) -> (res: CoreMathExpr)
    ensures
        forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_wf(&nb, env) ==> (expr_wf(&res, env) && rat_eq(
                eval_math(&res, env),
                rat_abs(eval_math(&nb, env)),
            )),
{
    match &nb {
        CoreMathExpr::Const(c) => {
            if c.den > 0 {
                if let Some(ac) = core_rat_abs(*c) {
                    return CoreMathExpr::Const(ac);
                }
            }
        },
        CoreMathExpr::Unary(CoreUnaryOp::Abs, inner) => {
            let res = CoreMathExpr::Unary(CoreUnaryOp::Abs, Box::new(dup_expr(inner)));
            proof {
                assert forall|env: MathEnv| #[trigger]
                    math_env_wf(env) && expr_wf(&nb, env) implies (expr_wf(&res, env) && rat_eq(
                    eval_math(&res, env),
                    rat_abs(eval_math(&nb, env)),
                )) by {
                    lemma_eval_math_wf(&**inner, env);
                    lemma_rat_abs_idempotent(eval_math(&**inner, env));
                    lemma_rat_eq_sym(
                        rat_abs(rat_abs(eval_math(&**inner, env))),
                        rat_abs(eval_math(&**inner, env)),
                    );
                }
            }
            return res;
        },
        CoreMathExpr::Unary(
            CoreUnaryOp::Exp
            | CoreUnaryOp::Exp2
            | CoreUnaryOp::Sigmoid
            | CoreUnaryOp::Sqrt
            | CoreUnaryOp::OpaqueNonneg(_),
            _,
        ) => {
            return canon_abs_nonneg_step(&nb);
        },
        _ => {},
    }
    if let Some(pos_abs) = canon_abs_manifest_neg_step(&nb) {
        return pos_abs;
    }
    let res = CoreMathExpr::Unary(CoreUnaryOp::Abs, Box::new(nb));
    proof {
        reveal(rat_eq);
    }
    res
}

pub fn canon_exp_step(nb: CoreMathExpr) -> (res: CoreMathExpr)
    ensures
        forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_wf(&nb, env) ==> (expr_wf(&res, env) && rat_eq(
                eval_math(&res, env),
                (env.exp_fn)(eval_math(&nb, env)),
            )),
{
    if is_const_zero(&nb) {
        let res = CoreMathExpr::Const(core_rat_one());
        proof {
            assert forall|env: MathEnv| #[trigger] math_env_wf(env) && expr_wf(&nb, env) implies (
            expr_wf(&res, env) && rat_eq(
                eval_math(&res, env),
                (env.exp_fn)(eval_math(&nb, env)),
            )) by {
                lemma_eval_math_wf(&nb, env);
                assert(rat_eq(eval_math(&nb, env), rat_zero())) by {
                    reveal(rat_eq);
                    match nb {
                        CoreMathExpr::Const(c) => lemma_mul_basics(c.den as int),
                        _ => {},
                    }
                }
                lemma_env_unary_congr(env, CoreUnaryOp::Exp, eval_math(&nb, env), rat_zero());
                lemma_env_exp_zero(env);
                lemma_env_exp_props(env, eval_math(&nb, env));
                lemma_env_exp_props(env, rat_zero());
                lemma_rat_eq_trans(
                    (env.exp_fn)(eval_math(&nb, env)),
                    (env.exp_fn)(rat_zero()),
                    rat_one(),
                );
                lemma_rat_eq_sym((env.exp_fn)(eval_math(&nb, env)), rat_one());
            }
        }
        return res;
    }
    let res = CoreMathExpr::Unary(CoreUnaryOp::Exp, Box::new(nb));
    proof {
        reveal(rat_eq);
    }
    res
}

pub(super) fn canon_exp2_zero_step(nb: &CoreMathExpr) -> (res: CoreMathExpr)
    requires
        exists|c: CoreRat| *nb == CoreMathExpr::Const(c) && core_rat_wf(c) && c.num == 0,
    ensures
        forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_wf(nb, env) ==> (expr_wf(&res, env) && rat_eq(
                eval_math(&res, env),
                (env.exp2_fn)(eval_math(nb, env)),
            )),
{
    let res = CoreMathExpr::Const(core_rat_one());
    proof {
        assert forall|env: MathEnv| #[trigger] math_env_wf(env) && expr_wf(nb, env) implies (
        expr_wf(&res, env) && rat_eq(eval_math(&res, env), (env.exp2_fn)(eval_math(nb, env)))) by {
            lemma_eval_math_wf(nb, env);
            assert(rat_eq(eval_math(nb, env), rat_zero())) by {
                reveal(rat_eq);
                match nb {
                    CoreMathExpr::Const(c) => lemma_mul_basics(c.den as int),
                    _ => {},
                }
            }
            lemma_env_unary_congr(env, CoreUnaryOp::Exp2, eval_math(nb, env), rat_zero());
            lemma_env_exp2_zero(env);
            lemma_env_exp2_props(env, eval_math(nb, env));
            lemma_env_exp2_props(env, rat_zero());
            lemma_rat_eq_trans(
                (env.exp2_fn)(eval_math(nb, env)),
                (env.exp2_fn)(rat_zero()),
                rat_one(),
            );
            lemma_rat_eq_sym((env.exp2_fn)(eval_math(nb, env)), rat_one());
        }
    }
    res
}

pub fn canon_exp2_step(nb: CoreMathExpr) -> (res: CoreMathExpr)
    ensures
        forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_wf(&nb, env) ==> (expr_wf(&res, env) && rat_eq(
                eval_math(&res, env),
                (env.exp2_fn)(eval_math(&nb, env)),
            )),
{
    if is_const_zero(&nb) {
        return canon_exp2_zero_step(&nb);
    }
    if let Some(stripped) = strip_mul_log2e(&nb) {
        let ghost sx_g = stripped;
        let res = CoreMathExpr::Unary(CoreUnaryOp::Exp, Box::new(stripped));
        proof {
            assert forall|env: MathEnv| #[trigger] math_env_wf(env) && expr_wf(&nb, env) implies (
            expr_wf(&res, env) && rat_eq(
                eval_math(&res, env),
                (env.exp2_fn)(eval_math(&nb, env)),
            )) by {
                lemma_eval_math_wf(&nb, env);
                lemma_eval_math_wf(&sx_g, env);
                lemma_env_log2e(env);
                let vx = eval_math(&sx_g, env);
                lemma_env_unary_congr(
                    env,
                    CoreUnaryOp::Exp2,
                    eval_math(&nb, env),
                    rat_mul(vx, env.log2e),
                );
                lemma_env_exp2_log2e(env, vx);
                lemma_env_exp2_props(env, eval_math(&nb, env));
                lemma_env_exp2_props(env, rat_mul(vx, env.log2e));
                lemma_env_exp_props(env, vx);
                lemma_rat_eq_trans(
                    (env.exp2_fn)(eval_math(&nb, env)),
                    (env.exp2_fn)(rat_mul(vx, env.log2e)),
                    (env.exp_fn)(vx),
                );
                lemma_rat_eq_sym((env.exp2_fn)(eval_math(&nb, env)), (env.exp_fn)(vx));
            }
        }
        return res;
    }
    let res = CoreMathExpr::Unary(CoreUnaryOp::Exp2, Box::new(nb));
    proof {
        reveal(rat_eq);
    }
    res
}

pub fn canon_unary_step(op: CoreUnaryOp, nb: CoreMathExpr) -> (res: CoreMathExpr)
    ensures
        forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_wf(&nb, env) && (matches!(op, CoreUnaryOp::Sqrt) ==> rat_le(
                rat_zero(),
                eval_math(&nb, env),
            )) ==> (expr_wf(&res, env) && rat_eq(
                eval_math(&res, env),
                eval_unary_op(op, eval_math(&nb, env), env),
            )),
{
    match op {
        CoreUnaryOp::Neg => canon_neg_step(nb),
        CoreUnaryOp::Abs => canon_abs_step(nb),
        CoreUnaryOp::Exp => canon_exp_step(nb),
        CoreUnaryOp::Exp2 => canon_exp2_step(nb),
        CoreUnaryOp::Sqrt
        | CoreUnaryOp::Sigmoid
        | CoreUnaryOp::Silu
        | CoreUnaryOp::Log
        | CoreUnaryOp::Cos
        | CoreUnaryOp::Sin
        | CoreUnaryOp::Rsqrt
        | CoreUnaryOp::Load(_)
        | CoreUnaryOp::Cast(_)
        | CoreUnaryOp::Cmp(_)
        | CoreUnaryOp::OpaqueNonneg(_)
        | CoreUnaryOp::OpaqueAbsBounded(_)
        | CoreUnaryOp::OpaqueSigned(_) => {
            let res = CoreMathExpr::Unary(op, Box::new(nb));
            proof {
                reveal(rat_eq);
            }
            res
        },
    }
}

pub(super) fn canon_div_zero_num(num: &CoreMathExpr, den: &CoreMathExpr) -> (res: CoreMathExpr)
    requires
        exists|c: CoreRat| *num == CoreMathExpr::Const(c) && core_rat_wf(c) && c.num == 0,
    ensures
        forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_wf(num, env) && expr_wf(den, env) && !rat_eq(
                eval_math(den, env),
                rat_zero(),
            ) ==> (expr_wf(&res, env) && rat_eq(
                eval_math(&res, env),
                rat_div(eval_math(num, env), eval_math(den, env)),
            )),
{
    let z = CoreMathExpr::Const(core_rat_zero());
    proof {
        assert forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_wf(num, env) && expr_wf(den, env) && !rat_eq(
                eval_math(den, env),
                rat_zero(),
            ) implies (expr_wf(&z, env) && rat_eq(
            eval_math(&z, env),
            rat_div(eval_math(num, env), eval_math(den, env)),
        )) by {
            lemma_eval_math_wf(num, env);
            lemma_eval_math_wf(den, env);
            assert(rat_eq(eval_math(num, env), rat_zero())) by {
                reveal(rat_eq);
                match num {
                    CoreMathExpr::Const(c) => lemma_mul_basics(c.den as int),
                    _ => {},
                }
            }
            lemma_rat_div_congr(
                eval_math(num, env),
                rat_zero(),
                eval_math(den, env),
                eval_math(den, env),
            );
            lemma_rat_div_zero_num(eval_math(den, env));
            lemma_rat_eq_trans(
                rat_div(eval_math(num, env), eval_math(den, env)),
                rat_div(rat_zero(), eval_math(den, env)),
                rat_zero(),
            );
            lemma_rat_eq_sym(rat_div(eval_math(num, env), eval_math(den, env)), rat_zero());
        }
    }
    z
}

pub(super) fn canon_div_const_den(num: CoreMathExpr, cd: CoreRat, inv: CoreRat) -> (res:
    CoreMathExpr)
    requires
        core_rat_wf(cd),
        cd.num != 0,
        core_rat_wf(inv),
        rat_eq(core_rat_to_spec(inv), rat_div(rat_one(), core_rat_to_spec(cd))),
    ensures
        forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_wf(&num, env) && !rat_eq(core_rat_to_spec(cd), rat_zero())
                ==> (expr_wf(&res, env) && rat_eq(
                eval_math(&res, env),
                rat_div(eval_math(&num, env), core_rat_to_spec(cd)),
            )),
{
    let c_inv = CoreMathExpr::Const(inv);
    let res = CoreMathExpr::Binary(CoreBinOp::Mul, Box::new(num), Box::new(c_inv));
    proof {
        assert forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_wf(&num, env) && !rat_eq(
                core_rat_to_spec(cd),
                rat_zero(),
            ) implies (expr_wf(&res, env) && rat_eq(
            eval_math(&res, env),
            rat_div(eval_math(&num, env), core_rat_to_spec(cd)),
        )) by {
            assert(expr_wf(&c_inv, env));
            assert(eval_math(&c_inv, env) == core_rat_to_spec(inv));
            lemma_eval_math_wf(&num, env);
            let vn = eval_math(&num, env);
            let vd = core_rat_to_spec(cd);
            lemma_rat_div_wf(rat_one(), vd);
            lemma_rat_mul_congr(vn, vn, core_rat_to_spec(inv), rat_div(rat_one(), vd));
            lemma_rat_div_mul_right(vn, rat_one(), vd);
            lemma_rat_mul_one_zero(vn);
            lemma_rat_div_congr(rat_mul(vn, rat_one()), vn, vd, vd);
            lemma_rat_eq_trans(
                rat_mul(vn, core_rat_to_spec(inv)),
                rat_mul(vn, rat_div(rat_one(), vd)),
                rat_div(rat_mul(vn, rat_one()), vd),
            );
            lemma_rat_eq_trans(
                rat_mul(vn, core_rat_to_spec(inv)),
                rat_div(rat_mul(vn, rat_one()), vd),
                rat_div(vn, vd),
            );
        }
    }
    res
}

pub(super) fn canon_div_try_sigmoid(den: &CoreMathExpr, exp_arg: &CoreMathExpr) -> (res: Option<
    CoreMathExpr,
>)
    requires
        forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_wf(den, env) ==> (expr_wf(exp_arg, env) && rat_eq(
                eval_math(den, env),
                rat_add(rat_one(), (env.exp_fn)(eval_math(exp_arg, env))),
            )),
    ensures
        match res {
            Some(r) => forall|env: MathEnv| #[trigger]
                math_env_wf(env) && expr_wf(den, env) && !rat_eq(eval_math(den, env), rat_zero())
                    ==> (expr_wf(&r, env) && rat_eq(
                    eval_math(&r, env),
                    rat_div(rat_one(), eval_math(den, env)),
                )),
            None => true,
        },
{
    let pos_x = match extract_manifest_neg_core(exp_arg) {
        Some(v) => v,
        None => return None,
    };
    let ghost px_g = pos_x;
    let res = CoreMathExpr::Unary(CoreUnaryOp::Sigmoid, Box::new(pos_x));
    proof {
        assert forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_wf(den, env) && !rat_eq(
                eval_math(den, env),
                rat_zero(),
            ) implies (expr_wf(&res, env) && rat_eq(
            eval_math(&res, env),
            rat_div(rat_one(), eval_math(den, env)),
        )) by {
            lemma_eval_math_wf(den, env);
            lemma_eval_math_wf(exp_arg, env);
            lemma_eval_math_wf(&px_g, env);
            let vx = eval_math(&px_g, env);
            let varg = eval_math(exp_arg, env);
            lemma_env_exp_props(env, varg);
            lemma_env_exp_props(env, rat_neg(vx));
            lemma_env_unary_congr(env, CoreUnaryOp::Exp, varg, rat_neg(vx));
            lemma_rat_add_congr(
                rat_one(),
                rat_one(),
                (env.exp_fn)(varg),
                (env.exp_fn)(rat_neg(vx)),
            );
            lemma_rat_eq_trans(
                eval_math(den, env),
                rat_add(rat_one(), (env.exp_fn)(varg)),
                rat_add(rat_one(), (env.exp_fn)(rat_neg(vx))),
            );
            lemma_env_sigmoid_def(env, vx);
            lemma_env_sigmoid_props(env, vx);
            lemma_rat_eq_sym(eval_math(den, env), rat_add(rat_one(), (env.exp_fn)(rat_neg(vx))));
            lemma_rat_div_congr(
                rat_one(),
                rat_one(),
                rat_add(rat_one(), (env.exp_fn)(rat_neg(vx))),
                eval_math(den, env),
            );
            lemma_rat_eq_sym(
                rat_div(rat_one(), rat_add(rat_one(), (env.exp_fn)(rat_neg(vx)))),
                (env.sigmoid_fn)(vx),
            );
            lemma_rat_eq_trans(
                (env.sigmoid_fn)(vx),
                rat_div(rat_one(), rat_add(rat_one(), (env.exp_fn)(rat_neg(vx)))),
                rat_div(rat_one(), eval_math(den, env)),
            );
        }
    }
    Some(res)
}

pub fn find_neg_pair_factor_idx(factors: &Vec<CoreMathExpr>, exp_arg: &CoreMathExpr) -> (res:
    Option<usize>)
    ensures
        match res {
            Some(k) => k < factors@.len() && (forall|env: MathEnv| #[trigger]
                math_env_wf(env) && expr_wf(exp_arg, env) && expr_wf(&factors@[k as int], env)
                    ==> rat_eq(
                    eval_math(exp_arg, env),
                    rat_neg(eval_math(&factors@[k as int], env)),
                )),
            None => true,
        },
{
    let mut idx: usize = 0;
    while idx < factors.len()
        invariant
            0 <= idx <= factors@.len(),
        decreases factors@.len() - idx,
    {
        if is_poly_neg_pair(exp_arg, &factors[idx]) {
            return Some(idx);
        }
        idx = idx + 1;
    }
    None
}

pub(super) fn canon_div_try_silu_mul(
    num: &CoreMathExpr,
    den: &CoreMathExpr,
    exp_arg: &CoreMathExpr,
) -> (res: Option<CoreMathExpr>)
    requires
        forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_wf(den, env) ==> (expr_wf(exp_arg, env) && rat_eq(
                eval_math(den, env),
                rat_add(rat_one(), (env.exp_fn)(eval_math(exp_arg, env))),
            )),
    ensures
        match res {
            Some(r) => forall|env: MathEnv| #[trigger]
                math_env_wf(env) && expr_wf(num, env) && expr_wf(den, env) && !rat_eq(
                    eval_math(den, env),
                    rat_zero(),
                ) ==> (expr_wf(&r, env) && rat_eq(
                    eval_math(&r, env),
                    rat_div(eval_math(num, env), eval_math(den, env)),
                )),
            None => true,
        },
{
    let factors = flatten_mul_core(num);
    if factors.len() < 2 {
        return None;
    }
    let k = match find_neg_pair_factor_idx(&factors, exp_arg) {
        Some(v) => v,
        None => return None,
    };
    let rem = remove_expr_at(&factors, k);
    let rest = rebuild_mul_core(&rem);
    let ghost rest_g = rest;
    let silu_x = CoreMathExpr::Unary(CoreUnaryOp::Silu, Box::new(dup_expr(&factors[k])));
    let res = CoreMathExpr::Binary(CoreBinOp::Mul, Box::new(silu_x), Box::new(rest));
    proof {
        assert forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_wf(num, env) && expr_wf(den, env) && !rat_eq(
                eval_math(den, env),
                rat_zero(),
            ) implies (expr_wf(&res, env) && rat_eq(
            eval_math(&res, env),
            rat_div(eval_math(num, env), eval_math(den, env)),
        )) by {
            lemma_expr_seq_wf_get(factors@, k as int, env);
            lemma_eval_mul_seq_remove(factors@, k as int, env);
            lemma_eval_mul_seq_wf(factors@, env);
            lemma_eval_mul_seq_wf(rem@, env);
            lemma_eval_math_wf(num, env);
            lemma_eval_math_wf(den, env);
            lemma_eval_math_wf(exp_arg, env);
            let vx = eval_math(&factors@[k as int], env);
            lemma_eval_math_wf(&factors@[k as int], env);
            assert(expr_wf(&silu_x, env));
            assert(eval_math(&silu_x, env) == (env.silu_fn)(vx));
            lemma_silu_div_from_neg_pair(env, vx, eval_math(exp_arg, env), eval_math(den, env));
            lemma_eval_math_wf(&rest_g, env);
            let vr = eval_math(&rest_g, env);
            let vd = eval_math(den, env);
            lemma_env_silu_props(env, vx);
            lemma_rat_div_wf(vx, vd);
            lemma_rat_mul_congr((env.silu_fn)(vx), rat_div(vx, vd), vr, vr);
            lemma_rat_div_mul_left(vx, vd, vr);
            lemma_rat_mul_comm(vx, vr);
            lemma_rat_mul_congr(vr, eval_mul_seq(rem@, env), vx, vx);
            lemma_rat_eq_sym(eval_mul_seq(factors@, env), rat_mul(eval_mul_seq(rem@, env), vx));
            lemma_rat_eq_trans(
                rat_mul(vx, vr),
                rat_mul(vr, vx),
                rat_mul(eval_mul_seq(rem@, env), vx),
            );
            lemma_rat_eq_trans(
                rat_mul(vx, vr),
                rat_mul(eval_mul_seq(rem@, env), vx),
                eval_mul_seq(factors@, env),
            );
            lemma_rat_eq_trans(rat_mul(vx, vr), eval_mul_seq(factors@, env), eval_math(num, env));
            lemma_rat_div_congr(rat_mul(vx, vr), eval_math(num, env), vd, vd);
            lemma_rat_eq_trans(
                rat_mul((env.silu_fn)(vx), vr),
                rat_mul(rat_div(vx, vd), vr),
                rat_div(rat_mul(vx, vr), vd),
            );
            lemma_rat_eq_trans(
                rat_mul((env.silu_fn)(vx), vr),
                rat_div(rat_mul(vx, vr), vd),
                rat_div(eval_math(num, env), vd),
            );
        }
    }
    Some(res)
}

pub fn canon_div_flat_step(num: CoreMathExpr, den: CoreMathExpr) -> (res: CoreMathExpr)
    ensures
        forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_wf(&num, env) && expr_wf(&den, env) && !rat_eq(
                eval_math(&den, env),
                rat_zero(),
            ) ==> (expr_wf(&res, env) && rat_eq(
                eval_math(&res, env),
                rat_div(eval_math(&num, env), eval_math(&den, env)),
            )),
{
    if let (CoreMathExpr::Const(cn), CoreMathExpr::Const(cd)) = (&num, &den) {
        if cn.den > 0 && cd.den > 0 && cd.num != 0 {
            if let Some(q) = core_rat_div(*cn, *cd) {
                return CoreMathExpr::Const(q);
            }
        }
    }
    if is_const_zero(&num) {
        return canon_div_zero_num(&num, &den);
    }
    if is_const_one(&den) {
        proof {
            assert forall|env: MathEnv| #[trigger]
                math_env_wf(env) && expr_wf(&num, env) && expr_wf(&den, env) && !rat_eq(
                    eval_math(&den, env),
                    rat_zero(),
                ) implies rat_eq(
                eval_math(&num, env),
                rat_div(eval_math(&num, env), eval_math(&den, env)),
            ) by {
                lemma_eval_math_wf(&num, env);
                lemma_rat_div_one(eval_math(&num, env));
                lemma_rat_eq_sym(rat_div(eval_math(&num, env), rat_one()), eval_math(&num, env));
            }
        }
        return num;
    }
    if let CoreMathExpr::Const(cd) = den {
        if cd.den > 0 && cd.num != 0 {
            if let Some(inv) = core_rat_div(core_rat_one(), cd) {
                return canon_div_const_den(num, cd, inv);
            }
        }
    }
    if let Some(exp_arg) = match_one_plus_exp_core(&den) {
        if is_const_one(&num) {
            if let Some(sig) = canon_div_try_sigmoid(&den, &exp_arg) {
                return sig;
            }
        }
        if is_poly_neg_pair(&exp_arg, &num) {
            let res = CoreMathExpr::Unary(CoreUnaryOp::Silu, Box::new(num));
            proof {
                assert forall|env: MathEnv| #[trigger]
                    math_env_wf(env) && expr_wf(&num, env) && expr_wf(&den, env) && !rat_eq(
                        eval_math(&den, env),
                        rat_zero(),
                    ) implies (expr_wf(&res, env) && rat_eq(
                    eval_math(&res, env),
                    rat_div(eval_math(&num, env), eval_math(&den, env)),
                )) by {
                    lemma_eval_math_wf(&num, env);
                    lemma_eval_math_wf(&den, env);
                    lemma_eval_math_wf(&exp_arg, env);
                    lemma_silu_div_from_neg_pair(
                        env,
                        eval_math(&num, env),
                        eval_math(&exp_arg, env),
                        eval_math(&den, env),
                    );
                }
            }
            return res;
        }
        if let Some(silu_mul) = canon_div_try_silu_mul(&num, &den, &exp_arg) {
            return silu_mul;
        }
    }
    let res = CoreMathExpr::Binary(CoreBinOp::Div, Box::new(num), Box::new(den));
    proof {
        reveal(rat_eq);
    }
    res
}

pub fn canon_div_div_div(
    a: CoreMathExpr,
    b: CoreMathExpr,
    c: CoreMathExpr,
    d: CoreMathExpr,
) -> (res: CoreMathExpr)
    ensures
        forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_wf(&a, env) && expr_wf(&b, env) && expr_wf(&c, env) && expr_wf(
                &d,
                env,
            ) && !rat_eq(eval_math(&b, env), rat_zero()) && !rat_eq(eval_math(&d, env), rat_zero())
                && !rat_eq(rat_div(eval_math(&c, env), eval_math(&d, env)), rat_zero()) ==> (
            expr_wf(&res, env) && rat_eq(
                eval_math(&res, env),
                rat_div(
                    rat_div(eval_math(&a, env), eval_math(&b, env)),
                    rat_div(eval_math(&c, env), eval_math(&d, env)),
                ),
            )),
{
    let ghost ag = a;
    let ghost bg = b;
    let ghost cg = c;
    let ghost dg = d;
    let new_num = CoreMathExpr::Binary(CoreBinOp::Mul, Box::new(a), Box::new(d));
    let new_den = CoreMathExpr::Binary(CoreBinOp::Mul, Box::new(b), Box::new(c));
    let res = canon_div_flat_step(new_num, new_den);
    proof {
        assert forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_wf(&ag, env) && expr_wf(&bg, env) && expr_wf(&cg, env)
                && expr_wf(&dg, env) && !rat_eq(eval_math(&bg, env), rat_zero()) && !rat_eq(
                eval_math(&dg, env),
                rat_zero(),
            ) && !rat_eq(rat_div(eval_math(&cg, env), eval_math(&dg, env)), rat_zero()) implies (
        expr_wf(&res, env) && rat_eq(
            eval_math(&res, env),
            rat_div(
                rat_div(eval_math(&ag, env), eval_math(&bg, env)),
                rat_div(eval_math(&cg, env), eval_math(&dg, env)),
            ),
        )) by {
            lemma_eval_math_wf(&ag, env);
            lemma_eval_math_wf(&bg, env);
            lemma_eval_math_wf(&cg, env);
            lemma_eval_math_wf(&dg, env);
            let va = eval_math(&ag, env);
            let vb = eval_math(&bg, env);
            let vc = eval_math(&cg, env);
            let vd = eval_math(&dg, env);
            lemma_rat_div_wf(va, vb);
            lemma_rat_div_wf(vc, vd);
            lemma_rat_div_wf(rat_div(va, vb), rat_div(vc, vd));
            lemma_rat_div_wf(rat_mul(va, vd), vb);
            lemma_rat_div_div_right(rat_div(va, vb), vc, vd);
            lemma_rat_div_mul_left(va, vb, vd);
            lemma_rat_div_congr(rat_mul(rat_div(va, vb), vd), rat_div(rat_mul(va, vd), vb), vc, vc);
            lemma_rat_div_div_left(rat_mul(va, vd), vb, vc);
            lemma_rat_div_wf(rat_mul(va, vd), rat_mul(vb, vc));
            lemma_rat_eq_trans(
                rat_div(rat_div(va, vb), rat_div(vc, vd)),
                rat_div(rat_mul(rat_div(va, vb), vd), vc),
                rat_div(rat_div(rat_mul(va, vd), vb), vc),
            );
            lemma_rat_eq_trans(
                rat_div(rat_div(va, vb), rat_div(vc, vd)),
                rat_div(rat_div(rat_mul(va, vd), vb), vc),
                rat_div(rat_mul(va, vd), rat_mul(vb, vc)),
            );
            lemma_rat_eq_sym(
                rat_div(rat_div(va, vb), rat_div(vc, vd)),
                rat_div(rat_mul(va, vd), rat_mul(vb, vc)),
            );
            lemma_eval_math_wf(&res, env);
            lemma_rat_eq_trans(
                eval_math(&res, env),
                rat_div(rat_mul(va, vd), rat_mul(vb, vc)),
                rat_div(rat_div(va, vb), rat_div(vc, vd)),
            );
        }
    }
    res
}

pub fn canon_div_div_left(a: CoreMathExpr, b: CoreMathExpr, d: CoreMathExpr) -> (res: CoreMathExpr)
    ensures
        forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_wf(&a, env) && expr_wf(&b, env) && expr_wf(&d, env) && !rat_eq(
                eval_math(&b, env),
                rat_zero(),
            ) && !rat_eq(eval_math(&d, env), rat_zero()) ==> (expr_wf(&res, env) && rat_eq(
                eval_math(&res, env),
                rat_div(rat_div(eval_math(&a, env), eval_math(&b, env)), eval_math(&d, env)),
            )),
{
    let ghost ag = a;
    let ghost bg = b;
    let ghost dg = d;
    let new_den = CoreMathExpr::Binary(CoreBinOp::Mul, Box::new(b), Box::new(d));
    let res = canon_div_flat_step(a, new_den);
    proof {
        assert forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_wf(&ag, env) && expr_wf(&bg, env) && expr_wf(&dg, env)
                && !rat_eq(eval_math(&bg, env), rat_zero()) && !rat_eq(
                eval_math(&dg, env),
                rat_zero(),
            ) implies (expr_wf(&res, env) && rat_eq(
            eval_math(&res, env),
            rat_div(rat_div(eval_math(&ag, env), eval_math(&bg, env)), eval_math(&dg, env)),
        )) by {
            lemma_eval_math_wf(&ag, env);
            lemma_eval_math_wf(&bg, env);
            lemma_eval_math_wf(&dg, env);
            let va = eval_math(&ag, env);
            let vb = eval_math(&bg, env);
            let vc = eval_math(&dg, env);
            lemma_rat_div_div_left(va, vb, vc);
            lemma_rat_eq_sym(rat_div(rat_div(va, vb), vc), rat_div(va, rat_mul(vb, vc)));
            lemma_eval_math_wf(&res, env);
            lemma_rat_div_wf(va, rat_mul(vb, vc));
            lemma_rat_div_wf(va, vb);
            lemma_rat_div_wf(rat_div(va, vb), vc);
            lemma_rat_eq_trans(
                eval_math(&res, env),
                rat_div(va, rat_mul(vb, vc)),
                rat_div(rat_div(va, vb), vc),
            );
        }
    }
    res
}

pub fn canon_div_div_right(n: CoreMathExpr, b: CoreMathExpr, c: CoreMathExpr) -> (res: CoreMathExpr)
    ensures
        forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_wf(&n, env) && expr_wf(&b, env) && expr_wf(&c, env) && !rat_eq(
                eval_math(&c, env),
                rat_zero(),
            ) && !rat_eq(rat_div(eval_math(&b, env), eval_math(&c, env)), rat_zero()) ==> (expr_wf(
                &res,
                env,
            ) && rat_eq(
                eval_math(&res, env),
                rat_div(eval_math(&n, env), rat_div(eval_math(&b, env), eval_math(&c, env))),
            )),
{
    let ghost ng = n;
    let ghost bg = b;
    let ghost cg = c;
    let new_num = CoreMathExpr::Binary(CoreBinOp::Mul, Box::new(n), Box::new(c));
    let res = canon_div_flat_step(new_num, b);
    proof {
        assert forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_wf(&ng, env) && expr_wf(&bg, env) && expr_wf(&cg, env)
                && !rat_eq(eval_math(&cg, env), rat_zero()) && !rat_eq(
                rat_div(eval_math(&bg, env), eval_math(&cg, env)),
                rat_zero(),
            ) implies (expr_wf(&res, env) && rat_eq(
            eval_math(&res, env),
            rat_div(eval_math(&ng, env), rat_div(eval_math(&bg, env), eval_math(&cg, env))),
        )) by {
            lemma_eval_math_wf(&ng, env);
            lemma_eval_math_wf(&bg, env);
            lemma_eval_math_wf(&cg, env);
            let va = eval_math(&ng, env);
            let vb = eval_math(&bg, env);
            let vc = eval_math(&cg, env);
            lemma_rat_div_div_right(va, vb, vc);
            lemma_rat_eq_sym(rat_div(va, rat_div(vb, vc)), rat_div(rat_mul(va, vc), vb));
            lemma_eval_math_wf(&res, env);
            lemma_rat_div_wf(rat_mul(va, vc), vb);
            lemma_rat_div_wf(vb, vc);
            lemma_rat_div_wf(va, rat_div(vb, vc));
            lemma_rat_eq_trans(
                eval_math(&res, env),
                rat_div(rat_mul(va, vc), vb),
                rat_div(va, rat_div(vb, vc)),
            );
        }
    }
    res
}

pub fn canon_div_step(num: CoreMathExpr, den: CoreMathExpr) -> (res: CoreMathExpr)
    ensures
        forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_wf(&num, env) && expr_wf(&den, env) && !rat_eq(
                eval_math(&den, env),
                rat_zero(),
            ) ==> (expr_wf(&res, env) && rat_eq(
                eval_math(&res, env),
                rat_div(eval_math(&num, env), eval_math(&den, env)),
            )),
{
    match (num, den) {
        (
            CoreMathExpr::Binary(CoreBinOp::Div, a, b),
            CoreMathExpr::Binary(CoreBinOp::Div, c, d),
        ) => canon_div_div_div(*a, *b, *c, *d),
        (CoreMathExpr::Binary(CoreBinOp::Div, a, b), d) => canon_div_div_left(*a, *b, d),
        (n, CoreMathExpr::Binary(CoreBinOp::Div, b, c)) => canon_div_div_right(n, *b, *c),
        (n, d) => canon_div_flat_step(n, d),
    }
}

pub fn find_mul_sigmoid_pair(factors: &Vec<CoreMathExpr>) -> (res: Option<(usize, usize)>)
    ensures
        match res {
            Some((sig_i, arg_j)) => sig_i < factors@.len() && arg_j < factors@.len() && sig_i
                != arg_j && factors@[sig_i as int] == CoreMathExpr::Unary(
                CoreUnaryOp::Sigmoid,
                Box::new(factors@[arg_j as int]),
            ),
            None => true,
        },
{
    let mut i: usize = 0;
    while i < factors.len()
        invariant
            0 <= i <= factors@.len(),
        decreases factors@.len() - i,
    {
        if let CoreMathExpr::Unary(CoreUnaryOp::Sigmoid, arg) = &factors[i] {
            let mut j: usize = 0;
            while j < factors.len()
                invariant
                    0 <= i < factors@.len(),
                    0 <= j <= factors@.len(),
                    factors@[i as int] == CoreMathExpr::Unary(CoreUnaryOp::Sigmoid, *arg),
                decreases factors@.len() - j,
            {
                if j != i && eq_core_math_expr(&factors[j], arg) {
                    return Some((i, j));
                }
                j = j + 1;
            }
        }
        i = i + 1;
    }
    None
}

pub fn try_pair_mul_sigmoid_once(factors: &Vec<CoreMathExpr>) -> (res: Option<Vec<CoreMathExpr>>)
    ensures
        match res {
            Some(next) => next@.len() + 1 == factors@.len() && (forall|env: MathEnv| #[trigger]
                math_env_wf(env) && expr_seq_wf(factors@, env) ==> (expr_seq_wf(next@, env)
                    && rat_eq(eval_mul_seq(next@, env), eval_mul_seq(factors@, env)))),
            None => true,
        },
{
    let (i, j) = match find_mul_sigmoid_pair(factors) {
        Some(p) => p,
        None => return None,
    };
    let (lo, hi) = if i < j {
        (i, j)
    } else {
        (j, i)
    };
    let silu = CoreMathExpr::Unary(CoreUnaryOp::Silu, Box::new(dup_expr(&factors[j])));
    proof {
        assert forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_seq_wf(factors@, env) implies (expr_wf(&silu, env) && rat_eq(
            eval_math(&silu, env),
            rat_mul(eval_math(&factors@[lo as int], env), eval_math(&factors@[hi as int], env)),
        )) by {
            lemma_expr_seq_wf_get(factors@, i as int, env);
            lemma_expr_seq_wf_get(factors@, j as int, env);
            lemma_eval_math_wf(&factors@[j as int], env);
            let vx = eval_math(&factors@[j as int], env);
            lemma_env_sigmoid_props(env, vx);
            lemma_env_silu_props(env, vx);
            lemma_env_silu_mul_sigmoid(env, vx);
            lemma_rat_eq_sym(rat_mul(vx, (env.sigmoid_fn)(vx)), (env.silu_fn)(vx));
            if i < j {
                lemma_rat_mul_comm(vx, (env.sigmoid_fn)(vx));
                lemma_rat_eq_trans(
                    (env.silu_fn)(vx),
                    rat_mul(vx, (env.sigmoid_fn)(vx)),
                    rat_mul((env.sigmoid_fn)(vx), vx),
                );
            }
        }
    }
    Some(replace_pair_in_mul_seq(factors, lo, hi, silu))
}

pub(super) fn canon_mul_zero_step(l: &CoreMathExpr, r: &CoreMathExpr, l_zero: bool) -> (res:
    CoreMathExpr)
    requires
        l_zero ==> (exists|c: CoreRat|
            *l == CoreMathExpr::Const(c) && core_rat_wf(c) && c.num == 0),
        !l_zero ==> (exists|c: CoreRat|
            *r == CoreMathExpr::Const(c) && core_rat_wf(c) && c.num == 0),
    ensures
        forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_wf(l, env) && expr_wf(r, env) ==> (expr_wf(&res, env)
                && rat_eq(eval_math(&res, env), rat_mul(eval_math(l, env), eval_math(r, env)))),
{
    let z = CoreMathExpr::Const(core_rat_zero());
    proof {
        assert forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_wf(l, env) && expr_wf(r, env) implies (expr_wf(&z, env)
            && rat_eq(eval_math(&z, env), rat_mul(eval_math(l, env), eval_math(r, env)))) by {
            lemma_eval_math_wf(l, env);
            lemma_eval_math_wf(r, env);
            if l_zero {
                assert(rat_eq(eval_math(l, env), rat_zero())) by {
                    reveal(rat_eq);
                    match l {
                        CoreMathExpr::Const(c) => lemma_mul_basics(c.den as int),
                        _ => {},
                    }
                }
                lemma_rat_mul_congr(
                    eval_math(l, env),
                    rat_zero(),
                    eval_math(r, env),
                    eval_math(r, env),
                );
                lemma_rat_mul_one_zero(eval_math(r, env));
                lemma_rat_eq_trans(
                    rat_mul(eval_math(l, env), eval_math(r, env)),
                    rat_mul(rat_zero(), eval_math(r, env)),
                    rat_zero(),
                );
                lemma_rat_eq_sym(rat_mul(eval_math(l, env), eval_math(r, env)), rat_zero());
            } else {
                assert(rat_eq(eval_math(r, env), rat_zero())) by {
                    reveal(rat_eq);
                    match r {
                        CoreMathExpr::Const(c) => lemma_mul_basics(c.den as int),
                        _ => {},
                    }
                }
                lemma_rat_mul_congr(
                    eval_math(l, env),
                    eval_math(l, env),
                    eval_math(r, env),
                    rat_zero(),
                );
                lemma_rat_mul_one_zero(eval_math(l, env));
                lemma_rat_eq_trans(
                    rat_mul(eval_math(l, env), eval_math(r, env)),
                    rat_mul(eval_math(l, env), rat_zero()),
                    rat_zero(),
                );
                lemma_rat_eq_sym(rat_mul(eval_math(l, env), eval_math(r, env)), rat_zero());
            }
        }
    }
    z
}

pub fn canon_mul_fuse_sigmoid(base: CoreMathExpr) -> (res: CoreMathExpr)
    ensures
        forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_wf(&base, env) ==> (expr_wf(&res, env) && rat_eq(
                eval_math(&res, env),
                eval_math(&base, env),
            )),
{
    let mut cur = flatten_mul_core(&base);
    let mut fused_any = false;
    while let Some(next) = try_pair_mul_sigmoid_once(&cur)
        invariant
            forall|env: MathEnv| #[trigger]
                math_env_wf(env) && expr_wf(&base, env) ==> (expr_seq_wf(cur@, env) && rat_eq(
                    eval_mul_seq(cur@, env),
                    eval_math(&base, env),
                )),
        decreases cur@.len(),
    {
        proof {
            assert forall|env: MathEnv| #[trigger] math_env_wf(env) && expr_wf(&base, env) implies (
            expr_seq_wf(next@, env) && rat_eq(eval_mul_seq(next@, env), eval_math(&base, env))) by {
                lemma_eval_mul_seq_wf(next@, env);
                lemma_eval_mul_seq_wf(cur@, env);
                lemma_eval_math_wf(&base, env);
                lemma_rat_eq_trans(
                    eval_mul_seq(next@, env),
                    eval_mul_seq(cur@, env),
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
    let res = rebuild_mul_core(&cur);
    proof {
        assert forall|env: MathEnv| #[trigger] math_env_wf(env) && expr_wf(&base, env) implies (
        expr_wf(&res, env) && rat_eq(eval_math(&res, env), eval_math(&base, env))) by {
            lemma_eval_math_wf(&res, env);
            lemma_eval_mul_seq_wf(cur@, env);
            lemma_eval_math_wf(&base, env);
            lemma_rat_eq_trans(
                eval_math(&res, env),
                eval_mul_seq(cur@, env),
                eval_math(&base, env),
            );
        }
    }
    res
}

pub fn canon_mul_no_div_step(l: CoreMathExpr, r: CoreMathExpr) -> (res: CoreMathExpr)
    ensures
        forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_wf(&l, env) && expr_wf(&r, env) ==> (expr_wf(&res, env)
                && rat_eq(eval_math(&res, env), rat_mul(eval_math(&l, env), eval_math(&r, env)))),
{
    let l_zero = is_const_zero(&l);
    if l_zero || is_const_zero(&r) {
        return canon_mul_zero_step(&l, &r, l_zero);
    }
    if is_const_one(&l) {
        proof {
            assert forall|env: MathEnv| #[trigger]
                math_env_wf(env) && expr_wf(&l, env) && expr_wf(&r, env) implies rat_eq(
                eval_math(&r, env),
                rat_mul(eval_math(&l, env), eval_math(&r, env)),
            ) by {
                lemma_eval_math_wf(&r, env);
                lemma_rat_mul_one_zero(eval_math(&r, env));
                lemma_rat_eq_sym(rat_mul(rat_one(), eval_math(&r, env)), eval_math(&r, env));
            }
        }
        return r;
    }
    if is_const_one(&r) {
        proof {
            assert forall|env: MathEnv| #[trigger]
                math_env_wf(env) && expr_wf(&l, env) && expr_wf(&r, env) implies rat_eq(
                eval_math(&l, env),
                rat_mul(eval_math(&l, env), eval_math(&r, env)),
            ) by {
                lemma_eval_math_wf(&l, env);
                lemma_rat_mul_one_zero(eval_math(&l, env));
                lemma_rat_eq_sym(rat_mul(eval_math(&l, env), rat_one()), eval_math(&l, env));
            }
        }
        return l;
    }
    if let (CoreMathExpr::Const(cl), CoreMathExpr::Const(cr)) = (&l, &r) {
        if cl.den > 0 && cr.den > 0 {
            if let Some(p) = core_rat_mul(*cl, *cr) {
                return CoreMathExpr::Const(p);
            }
        }
    }
    let raw = CoreMathExpr::Binary(CoreBinOp::Mul, Box::new(l), Box::new(r));
    canon_mul_fuse_sigmoid(raw)
}

pub fn canon_mul_div_div(
    a: CoreMathExpr,
    b: CoreMathExpr,
    c: CoreMathExpr,
    d: CoreMathExpr,
) -> (res: CoreMathExpr)
    ensures
        forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_wf(&a, env) && expr_wf(&b, env) && expr_wf(&c, env) && expr_wf(
                &d,
                env,
            ) && !rat_eq(eval_math(&b, env), rat_zero()) && !rat_eq(eval_math(&d, env), rat_zero())
                ==> (expr_wf(&res, env) && rat_eq(
                eval_math(&res, env),
                rat_mul(
                    rat_div(eval_math(&a, env), eval_math(&b, env)),
                    rat_div(eval_math(&c, env), eval_math(&d, env)),
                ),
            )),
{
    let ghost ag = a;
    let ghost bg = b;
    let ghost cg = c;
    let ghost dg = d;
    let num = canon_mul_no_div_step(a, c);
    let den = canon_mul_no_div_step(b, d);
    let res = canon_div_step(num, den);
    proof {
        assert forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_wf(&ag, env) && expr_wf(&bg, env) && expr_wf(&cg, env)
                && expr_wf(&dg, env) && !rat_eq(eval_math(&bg, env), rat_zero()) && !rat_eq(
                eval_math(&dg, env),
                rat_zero(),
            ) implies (expr_wf(&res, env) && rat_eq(
            eval_math(&res, env),
            rat_mul(
                rat_div(eval_math(&ag, env), eval_math(&bg, env)),
                rat_div(eval_math(&cg, env), eval_math(&dg, env)),
            ),
        )) by {
            lemma_eval_math_wf(&ag, env);
            lemma_eval_math_wf(&bg, env);
            lemma_eval_math_wf(&cg, env);
            lemma_eval_math_wf(&dg, env);
            let va = eval_math(&ag, env);
            let vb = eval_math(&bg, env);
            let vc = eval_math(&cg, env);
            let vd = eval_math(&dg, env);
            lemma_rat_mul_nonzero(vb, vd);
            lemma_eval_math_wf(&num, env);
            lemma_eval_math_wf(&den, env);
            lemma_rat_div_congr(
                rat_mul(va, vc),
                eval_math(&num, env),
                rat_mul(vb, vd),
                eval_math(&den, env),
            );
            lemma_rat_eq_sym(eval_math(&num, env), rat_mul(va, vc));
            lemma_rat_eq_sym(eval_math(&den, env), rat_mul(vb, vd));
            assert(!rat_eq(eval_math(&den, env), rat_zero()));
            lemma_rat_div_wf(va, vb);
            lemma_rat_div_wf(vc, vd);
            lemma_rat_div_wf(rat_mul(va, vc), vd);
            lemma_rat_div_mul_left(va, vb, rat_div(vc, vd));
            lemma_rat_div_mul_right(va, vc, vd);
            lemma_rat_div_congr(rat_mul(va, rat_div(vc, vd)), rat_div(rat_mul(va, vc), vd), vb, vb);
            lemma_rat_div_div_left(rat_mul(va, vc), vd, vb);
            lemma_rat_div_wf(rat_mul(va, vc), rat_mul(vd, vb));
            lemma_rat_mul_comm(vd, vb);
            lemma_rat_div_congr(rat_mul(va, vc), rat_mul(va, vc), rat_mul(vd, vb), rat_mul(vb, vd));
            lemma_rat_eq_trans(
                rat_mul(rat_div(va, vb), rat_div(vc, vd)),
                rat_div(rat_mul(va, rat_div(vc, vd)), vb),
                rat_div(rat_div(rat_mul(va, vc), vd), vb),
            );
            lemma_rat_eq_trans(
                rat_mul(rat_div(va, vb), rat_div(vc, vd)),
                rat_div(rat_div(rat_mul(va, vc), vd), vb),
                rat_div(rat_mul(va, vc), rat_mul(vd, vb)),
            );
            lemma_rat_eq_trans(
                rat_mul(rat_div(va, vb), rat_div(vc, vd)),
                rat_div(rat_mul(va, vc), rat_mul(vd, vb)),
                rat_div(rat_mul(va, vc), rat_mul(vb, vd)),
            );
            lemma_rat_eq_sym(
                rat_mul(rat_div(va, vb), rat_div(vc, vd)),
                rat_div(rat_mul(va, vc), rat_mul(vb, vd)),
            );
            lemma_rat_eq_sym(
                rat_div(rat_mul(va, vc), rat_mul(vb, vd)),
                rat_div(eval_math(&num, env), eval_math(&den, env)),
            );
            lemma_eval_math_wf(&res, env);
            lemma_rat_div_wf(eval_math(&num, env), eval_math(&den, env));
            lemma_rat_div_wf(rat_mul(va, vc), rat_mul(vb, vd));
            lemma_rat_eq_trans(
                eval_math(&res, env),
                rat_div(eval_math(&num, env), eval_math(&den, env)),
                rat_div(rat_mul(va, vc), rat_mul(vb, vd)),
            );
            lemma_rat_eq_trans(
                eval_math(&res, env),
                rat_div(rat_mul(va, vc), rat_mul(vb, vd)),
                rat_mul(rat_div(va, vb), rat_div(vc, vd)),
            );
        }
    }
    res
}

pub fn canon_mul_div_left(a: CoreMathExpr, b: CoreMathExpr, c: CoreMathExpr) -> (res: CoreMathExpr)
    ensures
        forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_wf(&a, env) && expr_wf(&b, env) && expr_wf(&c, env) && !rat_eq(
                eval_math(&b, env),
                rat_zero(),
            ) ==> (expr_wf(&res, env) && rat_eq(
                eval_math(&res, env),
                rat_mul(rat_div(eval_math(&a, env), eval_math(&b, env)), eval_math(&c, env)),
            )),
{
    let ghost ag = a;
    let ghost bg = b;
    let ghost cg = c;
    let num = canon_mul_no_div_step(a, c);
    let res = canon_div_step(num, b);
    proof {
        assert forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_wf(&ag, env) && expr_wf(&bg, env) && expr_wf(&cg, env)
                && !rat_eq(eval_math(&bg, env), rat_zero()) implies (expr_wf(&res, env) && rat_eq(
            eval_math(&res, env),
            rat_mul(rat_div(eval_math(&ag, env), eval_math(&bg, env)), eval_math(&cg, env)),
        )) by {
            lemma_eval_math_wf(&ag, env);
            lemma_eval_math_wf(&bg, env);
            lemma_eval_math_wf(&cg, env);
            lemma_eval_math_wf(&num, env);
            lemma_eval_math_wf(&res, env);
            let va = eval_math(&ag, env);
            let vb = eval_math(&bg, env);
            let vc = eval_math(&cg, env);
            lemma_rat_div_congr(eval_math(&num, env), rat_mul(va, vc), vb, vb);
            lemma_rat_div_mul_left(va, vb, vc);
            lemma_rat_eq_sym(rat_mul(rat_div(va, vb), vc), rat_div(rat_mul(va, vc), vb));
            lemma_rat_div_wf(va, vb);
            lemma_rat_eq_trans(
                eval_math(&res, env),
                rat_div(eval_math(&num, env), vb),
                rat_div(rat_mul(va, vc), vb),
            );
            lemma_rat_eq_trans(
                eval_math(&res, env),
                rat_div(rat_mul(va, vc), vb),
                rat_mul(rat_div(va, vb), vc),
            );
        }
    }
    res
}

pub fn canon_mul_div_right(c: CoreMathExpr, a: CoreMathExpr, b: CoreMathExpr) -> (res: CoreMathExpr)
    ensures
        forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_wf(&c, env) && expr_wf(&a, env) && expr_wf(&b, env) && !rat_eq(
                eval_math(&b, env),
                rat_zero(),
            ) ==> (expr_wf(&res, env) && rat_eq(
                eval_math(&res, env),
                rat_mul(eval_math(&c, env), rat_div(eval_math(&a, env), eval_math(&b, env))),
            )),
{
    let ghost cg = c;
    let ghost ag = a;
    let ghost bg = b;
    let num = canon_mul_no_div_step(c, a);
    let res = canon_div_step(num, b);
    proof {
        assert forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_wf(&cg, env) && expr_wf(&ag, env) && expr_wf(&bg, env)
                && !rat_eq(eval_math(&bg, env), rat_zero()) implies (expr_wf(&res, env) && rat_eq(
            eval_math(&res, env),
            rat_mul(eval_math(&cg, env), rat_div(eval_math(&ag, env), eval_math(&bg, env))),
        )) by {
            lemma_eval_math_wf(&cg, env);
            lemma_eval_math_wf(&ag, env);
            lemma_eval_math_wf(&bg, env);
            lemma_eval_math_wf(&num, env);
            lemma_eval_math_wf(&res, env);
            let vc = eval_math(&cg, env);
            let va = eval_math(&ag, env);
            let vb = eval_math(&bg, env);
            lemma_rat_div_congr(eval_math(&num, env), rat_mul(vc, va), vb, vb);
            lemma_rat_div_mul_right(vc, va, vb);
            lemma_rat_eq_sym(rat_mul(vc, rat_div(va, vb)), rat_div(rat_mul(vc, va), vb));
            lemma_rat_div_wf(va, vb);
            lemma_rat_eq_trans(
                eval_math(&res, env),
                rat_div(eval_math(&num, env), vb),
                rat_div(rat_mul(vc, va), vb),
            );
            lemma_rat_eq_trans(
                eval_math(&res, env),
                rat_div(rat_mul(vc, va), vb),
                rat_mul(vc, rat_div(va, vb)),
            );
        }
    }
    res
}

pub fn canon_mul_step(l: CoreMathExpr, r: CoreMathExpr) -> (res: CoreMathExpr)
    ensures
        forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_wf(&l, env) && expr_wf(&r, env) ==> (expr_wf(&res, env)
                && rat_eq(eval_math(&res, env), rat_mul(eval_math(&l, env), eval_math(&r, env)))),
{
    match (l, r) {
        (
            CoreMathExpr::Binary(CoreBinOp::Div, a, b),
            CoreMathExpr::Binary(CoreBinOp::Div, c, d),
        ) => canon_mul_div_div(*a, *b, *c, *d),
        (CoreMathExpr::Binary(CoreBinOp::Div, a, b), c) => canon_mul_div_left(*a, *b, c),
        (c, CoreMathExpr::Binary(CoreBinOp::Div, a, b)) => canon_mul_div_right(c, *a, *b),
        (x, y) => canon_mul_no_div_step(x, y),
    }
}

} // verus!
