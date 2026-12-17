//! Certified cancellation-free magnitude dual (`magnitude_dual_core`) over [`CoreMathExpr`].
use super::math::*;
use crate::numerics::rat::*;
#[cfg(verus_only)]
use vstd::arithmetic::mul::lemma_mul_basics;
use vstd::prelude::*;

verus! {

broadcast use group_rat_wf;

/// Specification of the syntactic cancellation-free magnitude dual `M(e)`.
pub open spec fn mag_dual_spec(e: CoreMathExpr) -> CoreMathExpr
    decreases e,
{
    match e {
        CoreMathExpr::Const(r) => if r.num >= 0 {
            CoreMathExpr::Const(r)
        } else if r.num != i128::MIN {
            CoreMathExpr::Const(CoreRat { num: (-r.num) as i128, den: r.den })
        } else {
            CoreMathExpr::Unary(CoreUnaryOp::Abs, Box::new(CoreMathExpr::Const(r)))
        },
        CoreMathExpr::Atom(id) => if id == CORE_LOG2E_ATOM_ID {
            CoreMathExpr::Atom(id)
        } else {
            CoreMathExpr::Unary(CoreUnaryOp::Abs, Box::new(CoreMathExpr::Atom(id)))
        },
        CoreMathExpr::Unary(op, b) => match op {
            CoreUnaryOp::Neg | CoreUnaryOp::Abs => mag_dual_spec(*b),
            CoreUnaryOp::Sqrt => CoreMathExpr::Unary(
                CoreUnaryOp::Sqrt,
                Box::new(mag_dual_spec(*b)),
            ),
            CoreUnaryOp::Exp
            | CoreUnaryOp::Exp2
            | CoreUnaryOp::Sigmoid
            | CoreUnaryOp::OpaqueNonneg(_) => CoreMathExpr::Unary(op, b),
            CoreUnaryOp::Silu
            | CoreUnaryOp::Log
            | CoreUnaryOp::Cos
            | CoreUnaryOp::Sin
            | CoreUnaryOp::Rsqrt
            | CoreUnaryOp::Load(_)
            | CoreUnaryOp::Cast(_)
            | CoreUnaryOp::Cmp(_)
            | CoreUnaryOp::OpaqueAbsBounded(_)
            | CoreUnaryOp::OpaqueSigned(_) => {
                CoreMathExpr::Unary(CoreUnaryOp::Abs, Box::new(CoreMathExpr::Unary(op, b)))
            },
        },
        CoreMathExpr::Binary(op, l, r) => match op {
            CoreBinOp::Add | CoreBinOp::Sub => CoreMathExpr::Binary(
                CoreBinOp::Add,
                Box::new(mag_dual_spec(*l)),
                Box::new(mag_dual_spec(*r)),
            ),
            CoreBinOp::Mul => CoreMathExpr::Binary(
                CoreBinOp::Mul,
                Box::new(mag_dual_spec(*l)),
                Box::new(mag_dual_spec(*r)),
            ),
            CoreBinOp::Div => CoreMathExpr::Binary(
                CoreBinOp::Div,
                Box::new(mag_dual_spec(*l)),
                Box::new(CoreMathExpr::Unary(CoreUnaryOp::Abs, r)),
            ),
            CoreBinOp::Max | CoreBinOp::Min => CoreMathExpr::Binary(
                CoreBinOp::Max,
                Box::new(mag_dual_spec(*l)),
                Box::new(mag_dual_spec(*r)),
            ),
        },
        CoreMathExpr::Fma(a, b, c) => CoreMathExpr::Binary(
            CoreBinOp::Add,
            Box::new(
                CoreMathExpr::Binary(
                    CoreBinOp::Mul,
                    Box::new(mag_dual_spec(*a)),
                    Box::new(mag_dual_spec(*b)),
                ),
            ),
            Box::new(mag_dual_spec(*c)),
        ),
        CoreMathExpr::Ite(cid, t, f) => CoreMathExpr::Ite(
            cid,
            Box::new(mag_dual_spec(*t)),
            Box::new(mag_dual_spec(*f)),
        ),
        CoreMathExpr::ReduceSum { var_id, lo, hi, body } => CoreMathExpr::ReduceSum {
            var_id,
            lo,
            hi,
            body: Box::new(mag_dual_spec(*body)),
        },
        CoreMathExpr::ReduceMax { var_id, lo, hi, body } => CoreMathExpr::ReduceMax {
            var_id,
            lo,
            hi,
            body: Box::new(mag_dual_spec(*body)),
        },
        CoreMathExpr::ReduceMin { var_id, lo, hi, body } => CoreMathExpr::ReduceMax {
            var_id,
            lo,
            hi,
            body: Box::new(mag_dual_spec(*body)),
        },
    }
}

proof fn lemma_mag_add_rats(xl: SpecRat, ml: SpecRat, xr: SpecRat, mr: SpecRat)
    requires
        rat_wf(xl),
        rat_wf(ml),
        rat_wf(xr),
        rat_wf(mr),
        rat_le(rat_zero(), ml),
        rat_le(rat_abs(xl), ml),
        rat_le(rat_zero(), mr),
        rat_le(rat_abs(xr), mr),
    ensures
        rat_le(rat_zero(), rat_add(ml, mr)),
        rat_le(rat_abs(rat_add(xl, xr)), rat_add(ml, mr)),
{
    lemma_rat_add_le_compat(rat_zero(), ml, rat_zero(), mr);
    lemma_rat_add_zero(rat_zero());
    lemma_rat_le_trans(rat_zero(), rat_add(rat_zero(), rat_zero()), rat_add(ml, mr));
    lemma_rat_abs_triangle(xl, xr);
    lemma_rat_add_le_compat(rat_abs(xl), ml, rat_abs(xr), mr);
    lemma_rat_le_trans(
        rat_abs(rat_add(xl, xr)),
        rat_add(rat_abs(xl), rat_abs(xr)),
        rat_add(ml, mr),
    );
}

proof fn lemma_mag_sub_rats(xl: SpecRat, ml: SpecRat, xr: SpecRat, mr: SpecRat)
    requires
        rat_wf(xl),
        rat_wf(ml),
        rat_wf(xr),
        rat_wf(mr),
        rat_le(rat_zero(), ml),
        rat_le(rat_abs(xl), ml),
        rat_le(rat_zero(), mr),
        rat_le(rat_abs(xr), mr),
    ensures
        rat_le(rat_zero(), rat_add(ml, mr)),
        rat_le(rat_abs(rat_sub(xl, xr)), rat_add(ml, mr)),
{
    lemma_rat_abs_props(xr, xr);
    lemma_rat_eq_le_congr(rat_abs(rat_neg(xr)), rat_abs(xr), mr, mr);
    lemma_mag_add_rats(xl, ml, rat_neg(xr), mr);
    lemma_rat_sub_as_add_neg(xl, xr);
    lemma_rat_abs_congr(rat_sub(xl, xr), rat_add(xl, rat_neg(xr)));
    lemma_rat_eq_le_congr(
        rat_abs(rat_sub(xl, xr)),
        rat_abs(rat_add(xl, rat_neg(xr))),
        rat_add(ml, mr),
        rat_add(ml, mr),
    );
}

proof fn lemma_mag_mul_rats(xl: SpecRat, ml: SpecRat, xr: SpecRat, mr: SpecRat)
    requires
        rat_wf(xl),
        rat_wf(ml),
        rat_wf(xr),
        rat_wf(mr),
        rat_le(rat_zero(), ml),
        rat_le(rat_abs(xl), ml),
        rat_le(rat_zero(), mr),
        rat_le(rat_abs(xr), mr),
    ensures
        rat_le(rat_zero(), rat_mul(ml, mr)),
        rat_le(rat_abs(rat_mul(xl, xr)), rat_mul(ml, mr)),
{
    lemma_rat_abs_props(xl, xr);
    lemma_rat_abs_props(xr, xl);
    lemma_rat_mul_le_compat_nonneg(rat_abs(xl), ml, rat_abs(xr), mr);
    lemma_rat_eq_le_congr(
        rat_abs(rat_mul(xl, xr)),
        rat_mul(rat_abs(xl), rat_abs(xr)),
        rat_mul(ml, mr),
        rat_mul(ml, mr),
    );
}

proof fn lemma_mag_div_rats(xl: SpecRat, ml: SpecRat, xr: SpecRat)
    requires
        rat_wf(xl),
        rat_wf(ml),
        rat_wf(xr),
        !rat_eq(xr, rat_zero()),
        rat_le(rat_zero(), ml),
        rat_le(rat_abs(xl), ml),
    ensures
        !rat_eq(rat_abs(xr), rat_zero()),
        rat_le(rat_zero(), rat_div(ml, rat_abs(xr))),
        rat_le(rat_abs(rat_div(xl, xr)), rat_div(ml, rat_abs(xr))),
{
    lemma_rat_div_wf(xl, xr);
    lemma_rat_abs_div(xl, xr);
    lemma_rat_div_le_nonneg_denom(rat_abs(xl), ml, rat_abs(xr));
    lemma_rat_div_nonneg(ml, rat_abs(xr));
    lemma_rat_eq_le_congr(
        rat_abs(rat_div(xl, xr)),
        rat_div(rat_abs(xl), rat_abs(xr)),
        rat_div(ml, rat_abs(xr)),
        rat_div(ml, rat_abs(xr)),
    );
}

proof fn lemma_mag_minmax_rats(xl: SpecRat, ml: SpecRat, xr: SpecRat, mr: SpecRat)
    requires
        rat_wf(xl),
        rat_wf(ml),
        rat_wf(xr),
        rat_wf(mr),
        rat_le(rat_zero(), ml),
        rat_le(rat_abs(xl), ml),
        rat_le(rat_zero(), mr),
        rat_le(rat_abs(xr), mr),
    ensures
        rat_le(rat_zero(), rat_max(ml, mr)),
        rat_le(rat_abs(rat_max(xl, xr)), rat_max(ml, mr)),
        rat_le(rat_abs(rat_min(xl, xr)), rat_max(ml, mr)),
{
    let m_both = rat_max(ml, mr);
    lemma_rat_max_min_props(ml, mr);
    lemma_rat_le_trans(rat_zero(), ml, m_both);
    if rat_le(xl, xr) {
        lemma_rat_le_trans(rat_abs(xr), mr, m_both);
        lemma_rat_le_trans(rat_abs(xl), ml, m_both);
    } else {
        lemma_rat_le_trans(rat_abs(xl), ml, m_both);
        lemma_rat_le_trans(rat_abs(xr), mr, m_both);
    }
}

proof fn lemma_mag_fma_rats(
    xa: SpecRat,
    ma: SpecRat,
    xb: SpecRat,
    mb: SpecRat,
    xc: SpecRat,
    mc: SpecRat,
)
    requires
        rat_wf(xa),
        rat_wf(ma),
        rat_wf(xb),
        rat_wf(mb),
        rat_wf(xc),
        rat_wf(mc),
        rat_le(rat_zero(), ma),
        rat_le(rat_abs(xa), ma),
        rat_le(rat_zero(), mb),
        rat_le(rat_abs(xb), mb),
        rat_le(rat_zero(), mc),
        rat_le(rat_abs(xc), mc),
    ensures
        rat_le(rat_zero(), rat_add(rat_mul(ma, mb), mc)),
        rat_le(rat_abs(rat_add(rat_mul(xa, xb), xc)), rat_add(rat_mul(ma, mb), mc)),
{
    lemma_mag_mul_rats(xa, ma, xb, mb);
    lemma_mag_add_rats(rat_mul(xa, xb), rat_mul(ma, mb), xc, mc);
}

proof fn lemma_mag_const_sound(r: CoreRat, env: MathEnv)
    requires
        core_rat_wf(r),
    ensures
        expr_wf(&mag_dual_spec(CoreMathExpr::Const(r)), env),
        rat_le(rat_zero(), eval_math(&mag_dual_spec(CoreMathExpr::Const(r)), env)),
        rat_le(
            rat_abs(eval_math(&CoreMathExpr::Const(r), env)),
            eval_math(&mag_dual_spec(CoreMathExpr::Const(r)), env),
        ),
{
    let e = CoreMathExpr::Const(r);
    let dual = mag_dual_spec(e);
    if r.num >= 0 {
        reveal(rat_le);
        reveal(rat_abs);
        lemma_mul_basics(r.num as int);
        lemma_mul_basics(r.den as int);
    } else if r.num != i128::MIN {
        reveal(rat_le);
        reveal(rat_abs);
        let pos: i128 = (-r.num) as i128;
        assert(pos as int == -r.num);
        lemma_mul_basics(pos as int);
        lemma_mul_basics(r.den as int);
    } else {
        assert(expr_wf(&e, env));
        assert(expr_wf(&dual, env));
        assert(eval_math(&e, env) == core_rat_to_spec(r));
        assert(eval_math(&dual, env) == rat_abs(core_rat_to_spec(r)));
        lemma_rat_abs_props(core_rat_to_spec(r), core_rat_to_spec(r));
    }
}

proof fn lemma_mag_atom_sound(id: u32, env: MathEnv)
    requires
        math_env_wf(env),
    ensures
        expr_wf(&mag_dual_spec(CoreMathExpr::Atom(id)), env),
        rat_le(rat_zero(), eval_math(&mag_dual_spec(CoreMathExpr::Atom(id)), env)),
        rat_le(
            rat_abs(eval_math(&CoreMathExpr::Atom(id), env)),
            eval_math(&mag_dual_spec(CoreMathExpr::Atom(id)), env),
        ),
{
    let e = CoreMathExpr::Atom(id);
    let dual = mag_dual_spec(e);
    lemma_env_atom_wf(env, id);
    if id == CORE_LOG2E_ATOM_ID {
        lemma_env_log2e(env);
        lemma_rat_eq_sym((env.atom_val)(CORE_LOG2E_ATOM_ID), env.log2e);
        lemma_rat_eq_le_congr(
            rat_zero(),
            rat_zero(),
            env.log2e,
            (env.atom_val)(CORE_LOG2E_ATOM_ID),
        );
        lemma_rat_abs_sign((env.atom_val)(CORE_LOG2E_ATOM_ID));
        lemma_rat_order_props(
            rat_abs((env.atom_val)(CORE_LOG2E_ATOM_ID)),
            (env.atom_val)(CORE_LOG2E_ATOM_ID),
        );
    } else {
        assert(expr_wf(&e, env));
        assert(expr_wf(&dual, env));
        assert(eval_math(&e, env) == (env.atom_val)(id));
        assert(eval_math(&dual, env) == rat_abs((env.atom_val)(id)));
        lemma_rat_abs_props((env.atom_val)(id), (env.atom_val)(id));
    }
}

proof fn lemma_mag_unary_sound(op: CoreUnaryOp, b: CoreMathExpr, env: MathEnv)
    requires
        math_env_wf(env),
        expr_wf(&CoreMathExpr::Unary(op, Box::new(b)), env),
        expr_wf(&mag_dual_spec(b), env),
        rat_le(rat_zero(), eval_math(&mag_dual_spec(b), env)),
        rat_le(rat_abs(eval_math(&b, env)), eval_math(&mag_dual_spec(b), env)),
    ensures
        expr_wf(&mag_dual_spec(CoreMathExpr::Unary(op, Box::new(b))), env),
        rat_le(rat_zero(), eval_math(&mag_dual_spec(CoreMathExpr::Unary(op, Box::new(b))), env)),
        rat_le(
            rat_abs(eval_math(&CoreMathExpr::Unary(op, Box::new(b)), env)),
            eval_math(&mag_dual_spec(CoreMathExpr::Unary(op, Box::new(b))), env),
        ),
{
    let e = CoreMathExpr::Unary(op, Box::new(b));
    let dual = mag_dual_spec(e);
    lemma_eval_math_wf(&b, env);
    let x = eval_math(&b, env);
    let mb = eval_math(&mag_dual_spec(b), env);
    lemma_eval_math_wf(&mag_dual_spec(b), env);
    match op {
        CoreUnaryOp::Neg => {
            lemma_rat_abs_props(x, x);
            lemma_rat_eq_le_congr(rat_abs(rat_neg(x)), rat_abs(x), mb, mb);
        },
        CoreUnaryOp::Abs => {
            lemma_rat_abs_idempotent(x);
            lemma_rat_eq_le_congr(rat_abs(rat_abs(x)), rat_abs(x), mb, mb);
        },
        CoreUnaryOp::Sqrt => {
            lemma_rat_abs_sign(x);
            lemma_rat_eq_le_congr(rat_abs(x), x, mb, mb);
            lemma_env_sqrt_props(env, x);
            lemma_env_sqrt_props(env, mb);
            lemma_env_sqrt_mono(env, x, mb);
            lemma_rat_abs_sign((env.sqrt_fn)(x));
            lemma_rat_eq_le_congr(
                rat_abs((env.sqrt_fn)(x)),
                (env.sqrt_fn)(x),
                (env.sqrt_fn)(mb),
                (env.sqrt_fn)(mb),
            );
        },
        CoreUnaryOp::Exp => {
            lemma_env_exp_props(env, x);
            lemma_rat_abs_sign((env.exp_fn)(x));
            lemma_rat_order_props(rat_abs((env.exp_fn)(x)), (env.exp_fn)(x));
        },
        CoreUnaryOp::Exp2 => {
            lemma_env_exp2_props(env, x);
            lemma_rat_abs_sign((env.exp2_fn)(x));
            lemma_rat_order_props(rat_abs((env.exp2_fn)(x)), (env.exp2_fn)(x));
        },
        CoreUnaryOp::Sigmoid => {
            lemma_env_sigmoid_props(env, x);
            lemma_rat_abs_sign((env.sigmoid_fn)(x));
            lemma_rat_order_props(rat_abs((env.sigmoid_fn)(x)), (env.sigmoid_fn)(x));
        },
        CoreUnaryOp::OpaqueNonneg(id) => {
            lemma_env_opaque_nonneg_props(env, id, x);
            lemma_rat_abs_sign((env.opaque_nonneg_fn)(id, x));
            lemma_rat_order_props(
                rat_abs((env.opaque_nonneg_fn)(id, x)),
                (env.opaque_nonneg_fn)(id, x),
            );
        },
        CoreUnaryOp::Silu
        | CoreUnaryOp::Log
        | CoreUnaryOp::Cos
        | CoreUnaryOp::Sin
        | CoreUnaryOp::Rsqrt
        | CoreUnaryOp::Load(_)
        | CoreUnaryOp::Cast(_)
        | CoreUnaryOp::Cmp(_)
        | CoreUnaryOp::OpaqueAbsBounded(_)
        | CoreUnaryOp::OpaqueSigned(_) => {
            lemma_eval_math_wf(&e, env);
            let v = eval_math(&e, env);
            lemma_rat_abs_props(v, v);
            assert(expr_wf(&dual, env));
            assert(eval_math(&dual, env) == rat_abs(v));
        },
    }
}

proof fn lemma_mag_reduce_sum_sound(var_id: u32, lo: int, hi: int, body: CoreMathExpr, env: MathEnv)
    requires
        math_env_wf(env),
        var_id != CORE_LOG2E_ATOM_ID,
        forall|i: int| lo <= i < hi ==> expr_wf(&body, #[trigger] env_bind(env, var_id, i)),
    ensures
        forall|i: int|
            lo <= i < hi ==> expr_wf(&mag_dual_spec(body), #[trigger] env_bind(env, var_id, i)),
        rat_wf(eval_reduce_sum(var_id, lo, hi, body, env)),
        rat_wf(eval_reduce_sum(var_id, lo, hi, mag_dual_spec(body), env)),
        rat_le(rat_zero(), eval_reduce_sum(var_id, lo, hi, mag_dual_spec(body), env)),
        rat_le(
            rat_abs(eval_reduce_sum(var_id, lo, hi, body, env)),
            eval_reduce_sum(var_id, lo, hi, mag_dual_spec(body), env),
        ),
    decreases
            body,
            (1int + if hi > lo {
                hi - lo
            } else {
                0int
            }),
{
    if hi <= lo {
        lemma_rat_abs_sign(rat_zero());
        lemma_rat_order_props(rat_zero(), rat_abs(rat_zero()));
    } else {
        lemma_mag_reduce_sum_sound(var_id, lo, hi - 1, body, env);
        let env_last = env_bind(env, var_id, hi - 1);
        lemma_env_bind_wf(env, var_id, hi - 1);
        lemma_magnitude_dual_sound(body, env_last);
        lemma_eval_math_wf(&body, env_last);
        lemma_eval_math_wf(&mag_dual_spec(body), env_last);
        lemma_mag_add_rats(
            eval_reduce_sum(var_id, lo, hi - 1, body, env),
            eval_reduce_sum(var_id, lo, hi - 1, mag_dual_spec(body), env),
            eval_math(&body, env_last),
            eval_math(&mag_dual_spec(body), env_last),
        );
    }
}

proof fn lemma_mag_reduce_max_sound(var_id: u32, lo: int, hi: int, body: CoreMathExpr, env: MathEnv)
    requires
        math_env_wf(env),
        var_id != CORE_LOG2E_ATOM_ID,
        lo < hi,
        forall|i: int| lo <= i < hi ==> expr_wf(&body, #[trigger] env_bind(env, var_id, i)),
    ensures
        forall|i: int|
            lo <= i < hi ==> expr_wf(&mag_dual_spec(body), #[trigger] env_bind(env, var_id, i)),
        rat_wf(eval_reduce_max(var_id, lo, hi, body, env)),
        rat_wf(eval_reduce_max(var_id, lo, hi, mag_dual_spec(body), env)),
        rat_le(rat_zero(), eval_reduce_max(var_id, lo, hi, mag_dual_spec(body), env)),
        rat_le(
            rat_abs(eval_reduce_max(var_id, lo, hi, body, env)),
            eval_reduce_max(var_id, lo, hi, mag_dual_spec(body), env),
        ),
    decreases
            body,
            (1int + if hi > lo {
                hi - lo
            } else {
                0int
            }),
{
    if hi <= lo + 1 {
        let env_lo = env_bind(env, var_id, lo);
        lemma_env_bind_wf(env, var_id, lo);
        lemma_magnitude_dual_sound(body, env_lo);
        lemma_eval_math_wf(&body, env_lo);
        lemma_eval_math_wf(&mag_dual_spec(body), env_lo);
    } else {
        lemma_mag_reduce_max_sound(var_id, lo, hi - 1, body, env);
        let env_last = env_bind(env, var_id, hi - 1);
        lemma_env_bind_wf(env, var_id, hi - 1);
        lemma_magnitude_dual_sound(body, env_last);
        lemma_eval_math_wf(&body, env_last);
        lemma_eval_math_wf(&mag_dual_spec(body), env_last);
        lemma_mag_minmax_rats(
            eval_reduce_max(var_id, lo, hi - 1, body, env),
            eval_reduce_max(var_id, lo, hi - 1, mag_dual_spec(body), env),
            eval_math(&body, env_last),
            eval_math(&mag_dual_spec(body), env_last),
        );
    }
}

proof fn lemma_mag_reduce_min_sound(var_id: u32, lo: int, hi: int, body: CoreMathExpr, env: MathEnv)
    requires
        math_env_wf(env),
        var_id != CORE_LOG2E_ATOM_ID,
        lo < hi,
        forall|i: int| lo <= i < hi ==> expr_wf(&body, #[trigger] env_bind(env, var_id, i)),
    ensures
        forall|i: int|
            lo <= i < hi ==> expr_wf(&mag_dual_spec(body), #[trigger] env_bind(env, var_id, i)),
        rat_wf(eval_reduce_min(var_id, lo, hi, body, env)),
        rat_wf(eval_reduce_max(var_id, lo, hi, mag_dual_spec(body), env)),
        rat_le(rat_zero(), eval_reduce_max(var_id, lo, hi, mag_dual_spec(body), env)),
        rat_le(
            rat_abs(eval_reduce_min(var_id, lo, hi, body, env)),
            eval_reduce_max(var_id, lo, hi, mag_dual_spec(body), env),
        ),
    decreases
            body,
            (1int + if hi > lo {
                hi - lo
            } else {
                0int
            }),
{
    if hi <= lo + 1 {
        let env_lo = env_bind(env, var_id, lo);
        lemma_env_bind_wf(env, var_id, lo);
        lemma_magnitude_dual_sound(body, env_lo);
        lemma_eval_math_wf(&body, env_lo);
        lemma_eval_math_wf(&mag_dual_spec(body), env_lo);
    } else {
        lemma_mag_reduce_min_sound(var_id, lo, hi - 1, body, env);
        let env_last = env_bind(env, var_id, hi - 1);
        lemma_env_bind_wf(env, var_id, hi - 1);
        lemma_magnitude_dual_sound(body, env_last);
        lemma_eval_math_wf(&body, env_last);
        lemma_eval_math_wf(&mag_dual_spec(body), env_last);
        lemma_mag_minmax_rats(
            eval_reduce_min(var_id, lo, hi - 1, body, env),
            eval_reduce_max(var_id, lo, hi - 1, mag_dual_spec(body), env),
            eval_math(&body, env_last),
            eval_math(&mag_dual_spec(body), env_last),
        );
    }
}

/// Quantifier-free structural induction soundness proof for `mag_dual_spec`.
pub proof fn lemma_magnitude_dual_sound(e: CoreMathExpr, env: MathEnv)
    requires
        math_env_wf(env),
        expr_wf(&e, env),
    ensures
        expr_wf(&mag_dual_spec(e), env),
        rat_le(rat_zero(), eval_math(&mag_dual_spec(e), env)),
        rat_le(rat_abs(eval_math(&e, env)), eval_math(&mag_dual_spec(e), env)),
    decreases e, 0nat,
{
    let dual = mag_dual_spec(e);
    match e {
        CoreMathExpr::Const(r) => {
            lemma_mag_const_sound(r, env);
        },
        CoreMathExpr::Atom(id) => {
            lemma_mag_atom_sound(id, env);
        },
        CoreMathExpr::Unary(op, b) => {
            lemma_magnitude_dual_sound(*b, env);
            lemma_mag_unary_sound(op, *b, env);
        },
        CoreMathExpr::Binary(op, l, r) => {
            lemma_eval_math_wf(&*l, env);
            lemma_eval_math_wf(&*r, env);
            lemma_magnitude_dual_sound(*l, env);
            lemma_eval_math_wf(&mag_dual_spec(*l), env);
            let xl = eval_math(&*l, env);
            let xr = eval_math(&*r, env);
            let ml = eval_math(&mag_dual_spec(*l), env);
            match op {
                CoreBinOp::Add => {
                    lemma_magnitude_dual_sound(*r, env);
                    lemma_eval_math_wf(&mag_dual_spec(*r), env);
                    lemma_mag_add_rats(xl, ml, xr, eval_math(&mag_dual_spec(*r), env));
                },
                CoreBinOp::Sub => {
                    lemma_magnitude_dual_sound(*r, env);
                    lemma_eval_math_wf(&mag_dual_spec(*r), env);
                    lemma_mag_sub_rats(xl, ml, xr, eval_math(&mag_dual_spec(*r), env));
                },
                CoreBinOp::Mul => {
                    lemma_magnitude_dual_sound(*r, env);
                    lemma_eval_math_wf(&mag_dual_spec(*r), env);
                    lemma_mag_mul_rats(xl, ml, xr, eval_math(&mag_dual_spec(*r), env));
                },
                CoreBinOp::Div => {
                    let abs_r = CoreMathExpr::Unary(CoreUnaryOp::Abs, r);
                    assert(expr_wf(&abs_r, env));
                    assert(eval_math(&abs_r, env) == rat_abs(xr));
                    lemma_mag_div_rats(xl, ml, xr);
                    assert(expr_wf(&dual, env));
                    assert(eval_math(&dual, env) == rat_div(ml, rat_abs(xr)));
                },
                CoreBinOp::Max | CoreBinOp::Min => {
                    lemma_magnitude_dual_sound(*r, env);
                    lemma_eval_math_wf(&mag_dual_spec(*r), env);
                    lemma_mag_minmax_rats(xl, ml, xr, eval_math(&mag_dual_spec(*r), env));
                },
            }
        },
        CoreMathExpr::Fma(a, b, c) => {
            lemma_eval_math_wf(&*a, env);
            lemma_eval_math_wf(&*b, env);
            lemma_eval_math_wf(&*c, env);
            lemma_magnitude_dual_sound(*a, env);
            lemma_magnitude_dual_sound(*b, env);
            lemma_magnitude_dual_sound(*c, env);
            lemma_eval_math_wf(&mag_dual_spec(*a), env);
            lemma_eval_math_wf(&mag_dual_spec(*b), env);
            lemma_eval_math_wf(&mag_dual_spec(*c), env);
            let ma = eval_math(&mag_dual_spec(*a), env);
            let mb = eval_math(&mag_dual_spec(*b), env);
            let mc = eval_math(&mag_dual_spec(*c), env);
            let prod = CoreMathExpr::Binary(
                CoreBinOp::Mul,
                Box::new(mag_dual_spec(*a)),
                Box::new(mag_dual_spec(*b)),
            );
            assert(expr_wf(&prod, env));
            assert(eval_math(&prod, env) == rat_mul(ma, mb));
            assert(expr_wf(&dual, env));
            assert(eval_math(&dual, env) == rat_add(rat_mul(ma, mb), mc));
            lemma_mag_fma_rats(
                eval_math(&*a, env),
                ma,
                eval_math(&*b, env),
                mb,
                eval_math(&*c, env),
                mc,
            );
        },
        CoreMathExpr::Ite(_, t, f) => {
            lemma_magnitude_dual_sound(*t, env);
            lemma_magnitude_dual_sound(*f, env);
        },
        CoreMathExpr::ReduceSum { var_id, lo, hi, body } => {
            lemma_mag_reduce_sum_sound(var_id, lo as int, hi as int, *body, env);
        },
        CoreMathExpr::ReduceMax { var_id, lo, hi, body } => {
            lemma_mag_reduce_max_sound(var_id, lo as int, hi as int, *body, env);
        },
        CoreMathExpr::ReduceMin { var_id, lo, hi, body } => {
            lemma_mag_reduce_min_sound(var_id, lo as int, hi as int, *body, env);
        },
    }
}

fn magnitude_dual_exec(e: &CoreMathExpr) -> (dual: CoreMathExpr)
    ensures
        dual == mag_dual_spec(*e),
    decreases *e,
{
    match e {
        CoreMathExpr::Const(r) => {
            if r.num >= 0 {
                CoreMathExpr::Const(*r)
            } else if r.num != i128::MIN {
                CoreMathExpr::Const(CoreRat { num: -r.num, den: r.den })
            } else {
                CoreMathExpr::Unary(CoreUnaryOp::Abs, Box::new(CoreMathExpr::Const(*r)))
            }
        },
        CoreMathExpr::Atom(id) => {
            if *id == CORE_LOG2E_ATOM_ID {
                CoreMathExpr::Atom(*id)
            } else {
                CoreMathExpr::Unary(CoreUnaryOp::Abs, Box::new(CoreMathExpr::Atom(*id)))
            }
        },
        CoreMathExpr::Unary(op, b) => match *op {
            CoreUnaryOp::Neg | CoreUnaryOp::Abs => magnitude_dual_exec(b),
            CoreUnaryOp::Sqrt => CoreMathExpr::Unary(
                CoreUnaryOp::Sqrt,
                Box::new(magnitude_dual_exec(b)),
            ),
            CoreUnaryOp::Exp
            | CoreUnaryOp::Exp2
            | CoreUnaryOp::Sigmoid
            | CoreUnaryOp::OpaqueNonneg(_) => CoreMathExpr::Unary(*op, Box::new(dup_expr(b))),
            CoreUnaryOp::Silu
            | CoreUnaryOp::Log
            | CoreUnaryOp::Cos
            | CoreUnaryOp::Sin
            | CoreUnaryOp::Rsqrt
            | CoreUnaryOp::Load(_)
            | CoreUnaryOp::Cast(_)
            | CoreUnaryOp::Cmp(_)
            | CoreUnaryOp::OpaqueAbsBounded(_)
            | CoreUnaryOp::OpaqueSigned(_) => {
                CoreMathExpr::Unary(
                    CoreUnaryOp::Abs,
                    Box::new(CoreMathExpr::Unary(*op, Box::new(dup_expr(b)))),
                )
            },
        },
        CoreMathExpr::Binary(op, l, r) => match *op {
            CoreBinOp::Add | CoreBinOp::Sub => CoreMathExpr::Binary(
                CoreBinOp::Add,
                Box::new(magnitude_dual_exec(l)),
                Box::new(magnitude_dual_exec(r)),
            ),
            CoreBinOp::Mul => CoreMathExpr::Binary(
                CoreBinOp::Mul,
                Box::new(magnitude_dual_exec(l)),
                Box::new(magnitude_dual_exec(r)),
            ),
            CoreBinOp::Div => CoreMathExpr::Binary(
                CoreBinOp::Div,
                Box::new(magnitude_dual_exec(l)),
                Box::new(CoreMathExpr::Unary(CoreUnaryOp::Abs, Box::new(dup_expr(r)))),
            ),
            CoreBinOp::Max | CoreBinOp::Min => CoreMathExpr::Binary(
                CoreBinOp::Max,
                Box::new(magnitude_dual_exec(l)),
                Box::new(magnitude_dual_exec(r)),
            ),
        },
        CoreMathExpr::Fma(a, b, c) => CoreMathExpr::Binary(
            CoreBinOp::Add,
            Box::new(
                CoreMathExpr::Binary(
                    CoreBinOp::Mul,
                    Box::new(magnitude_dual_exec(a)),
                    Box::new(magnitude_dual_exec(b)),
                ),
            ),
            Box::new(magnitude_dual_exec(c)),
        ),
        CoreMathExpr::Ite(cid, t, f) => CoreMathExpr::Ite(
            *cid,
            Box::new(magnitude_dual_exec(t)),
            Box::new(magnitude_dual_exec(f)),
        ),
        CoreMathExpr::ReduceSum { var_id, lo, hi, body } => CoreMathExpr::ReduceSum {
            var_id: *var_id,
            lo: *lo,
            hi: *hi,
            body: Box::new(magnitude_dual_exec(body)),
        },
        CoreMathExpr::ReduceMax { var_id, lo, hi, body } => CoreMathExpr::ReduceMax {
            var_id: *var_id,
            lo: *lo,
            hi: *hi,
            body: Box::new(magnitude_dual_exec(body)),
        },
        CoreMathExpr::ReduceMin { var_id, lo, hi, body } => CoreMathExpr::ReduceMax {
            var_id: *var_id,
            lo: *lo,
            hi: *hi,
            body: Box::new(magnitude_dual_exec(body)),
        },
    }
}

/// Constructs the certified cancellation-free magnitude dual `M(e)`, proving `0 <= M(e)` and
/// `|e| <= M(e)` for every well-formed [`MathEnv`].
pub fn magnitude_dual_core(e: &CoreMathExpr) -> (dual: CoreMathExpr)
    ensures
        dual == mag_dual_spec(*e),
        forall|env: MathEnv|
            math_env_wf(env) && #[trigger] expr_wf(e, env) ==> (expr_wf(&dual, env) && rat_le(
                rat_zero(),
                eval_math(&dual, env),
            ) && rat_le(rat_abs(eval_math(e, env)), eval_math(&dual, env))),
{
    let dual = magnitude_dual_exec(e);
    proof {
        assert forall|env: MathEnv| math_env_wf(env) && #[trigger] expr_wf(e, env) implies (expr_wf(
            &dual,
            env,
        ) && rat_le(rat_zero(), eval_math(&dual, env)) && rat_le(
            rat_abs(eval_math(e, env)),
            eval_math(&dual, env),
        )) by {
            lemma_magnitude_dual_sound(*e, env);
        }
    }
    dual
}

} // verus!
