//! Certificates over symbolic scalar projections of tensor programs. The caller supplies the
//! lifted stores and input bindings; this module does not decode instructions or prove those
//! bindings. Exact equalities hold on the common domain of both expressions, in `MathEnv`
//! interpretations satisfying the operator laws (including exponential addition). Loads, casts,
//! and predicates on differences are congruent functions; selects share a guard identifier.
//! Literal enclosures are not identities and cannot be composed with exact rewrites.
#[cfg(verus_only)]
use crate::algebra::canon_seq::*;
use crate::algebra::{canonicalize, math::*, poly::normalize_poly_expr, TensorExpr};
use crate::linear::pow2_u128_exec;
use crate::numerics::*;
use crate::types::{reject, CheckDomain, CheckRejection, RejectCode, RejectVerdict};
#[cfg(verus_only)]
use vstd::arithmetic::div_mod::lemma_div_is_ordered;
use vstd::prelude::*;

verus! {

broadcast use {group_rat_wf, group_dy_wf};

#[derive(Debug)]
pub enum FuncOp {
    Unary(CoreUnaryOp),
    Binary(CoreBinOp),
    Fma,
    Select(u32),
    Reduce(CoreBinOp),
}

/// Index labels mirror the arithmetic tree. Each label must be consumed exactly once.
#[derive(Debug)]
pub enum ReductionTree {
    Lane(u32),
    Join(Box<ReductionTree>, Box<ReductionTree>),
}

#[derive(Debug)]
pub enum FuncRewriteStep {
    CanonEq,
    RatPolyEq,
    Congruence { op: FuncOp, child_proofs: Vec<FuncProof> },
    Trans { mid: TensorExpr, left: Box<FuncProof>, right: Box<FuncProof> },
    Sym { inner: Box<FuncProof> },
    ExpAddMul { a: TensorExpr, b: TensorExpr },
    SiluExpand { x: TensorExpr },
    SigmoidExpand { x: TensorExpr },
    RsqrtExpand { x: TensorExpr },
    ReduceSplit { tree: ReductionTree },
    /// A counted additive loop is represented by `ReduceSum`. The scalar invariant is
    /// instantiated at each trip count, including the empty prefix and the final count.
    /// A sum invariant over the same range represents the symbolic prefix ending at the
    /// current iteration; its step proves equality of the two per-iteration contributions.
    LoopInvariant {
        iv_id: u32,
        n_iters: u32,
        inv_expr: TensorExpr,
        init_proof: Box<FuncProof>,
        step_proof: Box<FuncProof>,
        exit_proof: Box<FuncProof>,
    },
    ConstApproxEq { actual_dy: CoreDy, expected_dy: CoreDy, max_rel_ulps: u32 },
}

pub type FuncProof = FuncRewriteStep;

pub open spec fn equivalent(a: &TensorExpr, b: &TensorExpr) -> bool {
    forall|env: MathEnv| #[trigger]
        math_env_wf(env) && expr_wf(a, env) && expr_wf(b, env) ==> rat_eq(
            eval_tensor_expr(a, env),
            eval_tensor_expr(b, env),
        )
}

pub open spec fn literal_value(e: &TensorExpr, d: CoreDy) -> bool {
    match *e {
        TensorExpr::Const(r) => core_rat_wf(r) && rat_eq(core_rat_to_spec(r), dy_to_rat(d)),
        _ => false,
    }
}

/// One binary32 ULP in the binade of the reference value, with a subnormal floor.
pub open spec fn literal_enclosed(a: CoreDy, b: CoreDy, ulps: u32) -> bool {
    ulps <= 2 && exists|e: i64|
        {
            let unit = CoreDy { m: ulps as i128, e };
            &&& -149 <= e <= 104
            &&& e == -149 || rat_le(dy_int_to_rat(1, e + 23), rat_abs(dy_to_rat(b)))
            &&& rat_lt(rat_abs(dy_to_rat(b)), dy_int_to_rat(1, e + 24))
            &&& rat_le(
                rat_sub(dy_to_rat(a), dy_to_rat(b)),
                #[trigger] dy_to_rat(CoreDy { m: ulps as i128, e }),
            )
            &&& rat_le(rat_sub(dy_to_rat(b), dy_to_rat(a)), dy_to_rat(unit))
        }
}

pub open spec fn spec_func_proof_valid(
    lhs: &TensorExpr,
    rhs: &TensorExpr,
    witness: &FuncProof,
) -> bool {
    match *witness {
        FuncRewriteStep::ConstApproxEq { actual_dy, expected_dy, max_rel_ulps } => literal_value(
            lhs,
            actual_dy,
        ) && literal_value(rhs, expected_dy) && literal_enclosed(
            actual_dy,
            expected_dy,
            max_rel_ulps,
        ),
        _ => equivalent(lhs, rhs),
    }
}

pub proof fn lemma_func_proof_sound(
    lhs: &TensorExpr,
    rhs: &TensorExpr,
    witness: &FuncProof,
    env: MathEnv,
)
    requires
        spec_func_proof_valid(lhs, rhs, witness),
        !matches!(*witness,FuncRewriteStep::ConstApproxEq{..}),
        math_env_wf(env),
        expr_wf(lhs, env),
        expr_wf(rhs, env),
    ensures
        rat_eq(eval_tensor_expr(lhs, env), eval_tensor_expr(rhs, env)),
{
}

fn matches_literal(e: &TensorExpr, d: CoreDy) -> (ok: bool)
    ensures
        ok ==> literal_value(e, d),
{
    let c = match e {
        TensorExpr::Const(c) => *c,
        _ => return false,
    };
    if c.den == 0 || d.e < -127 || d.e > 126 {
        return false;
    }
    let (num, den) = if d.e < 0 {
        (d.m, pow2_u128_exec((-d.e) as u32))
    } else {
        let p = pow2_u128_exec(d.e as u32);
        if p > i128::MAX as u128 {
            return false;
        }
        match d.m.checked_mul(p as i128) {
            Some(m) => (m, 1u128),
            None => return false,
        }
    };
    let a = match core_rat_try_reduce(num, den) {
        Some(x) => x,
        None => return false,
    };
    let b = match core_rat_try_reduce(c.num, c.den) {
        Some(x) => x,
        None => return false,
    };
    if cmp_core_rat(a, b) != 0 {
        return false;
    }
    proof {
        reveal(dy_to_rat);
        reveal(dy_int_to_rat);
        assert(dy_to_rat(d) == (SpecRat { num: num as int, den: den as nat }));
        lemma_rat_eq_sym(core_rat_to_spec(b), core_rat_to_spec(c));
        lemma_rat_eq_trans(core_rat_to_spec(c), core_rat_to_spec(a), dy_to_rat(d));
    }
    true
}

fn check_ulp(a: CoreDy, b: CoreDy, ulps: u32) -> (ok: bool)
    ensures
        ok ==> literal_enclosed(a, b, ulps),
{
    if ulps > 2 {
        return false;
    }
    let mag = match dy_abs(b) {
        Some(d) => d,
        None => return false,
    };
    let mut e = -149i64;
    while e < 104 && !dy_lt(mag, CoreDy { m: 1, e: e + 24 })
        invariant
            -149 <= e <= 104,
            e == -149 || rat_le(dy_int_to_rat(1, e + 23), dy_to_rat(mag)),
        decreases 104 - e,
    {
        proof {
            reveal(dy_to_rat);
            lemma_rat_order_props(dy_to_rat(mag), dy_int_to_rat(1, e + 24));
        }
        e = e + 1;
    }
    if !dy_lt(mag, CoreDy { m: 1, e: e + 24 }) {
        return false;
    }
    let above = match dy_sub_up(a, b) {
        Some(d) => d,
        None => return false,
    };
    let below = match dy_sub_up(b, a) {
        Some(d) => d,
        None => return false,
    };
    let unit = CoreDy { m: ulps as i128, e };
    if !dy_le(above, unit) || !dy_le(below, unit) {
        return false;
    }
    proof {
        reveal(dy_to_rat);
        lemma_dy_int_wf(1, e + 23);
        lemma_dy_int_wf(1, e + 24);
        lemma_rat_eq_le_congr(
            dy_to_rat(mag),
            rat_abs(dy_to_rat(b)),
            dy_int_to_rat(1, e + 24),
            dy_int_to_rat(1, e + 24),
        );
        lemma_rat_eq_le_congr(
            dy_int_to_rat(1, e + 23),
            dy_int_to_rat(1, e + 23),
            dy_to_rat(mag),
            rat_abs(dy_to_rat(b)),
        );
        lemma_rat_le_trans(rat_sub(dy_to_rat(a), dy_to_rat(b)), dy_to_rat(above), dy_to_rat(unit));
        lemma_rat_le_trans(rat_sub(dy_to_rat(b), dy_to_rat(a)), dy_to_rat(below), dy_to_rat(unit));
    }
    true
}

fn integer(n: i64) -> (r: TensorExpr)
    ensures
        r == TensorExpr::Const(CoreRat { num: n as i128, den: 1 }),
{
    TensorExpr::Const(CoreRat { num: n as i128, den: 1 })
}

fn unary(op: CoreUnaryOp, x: TensorExpr) -> (r: TensorExpr)
    ensures
        r == TensorExpr::Unary(op, Box::new(x)),
{
    TensorExpr::Unary(op, Box::new(x))
}

fn binary(op: CoreBinOp, x: TensorExpr, y: TensorExpr) -> (r: TensorExpr)
    ensures
        r == TensorExpr::Binary(op, Box::new(x), Box::new(y)),
{
    TensorExpr::Binary(op, Box::new(x), Box::new(y))
}

/// Reject malformed literals, binders and statically undefined operations. Transitivity and
/// loop invariants additionally require a total middle expression: otherwise an undefined
/// intermediate could make both premises vacuous on valid endpoints.
fn admissible(e: &TensorExpr, require_total: bool) -> (ok: bool)
    ensures
        ok && require_total ==> forall|env: MathEnv| #[trigger]
            math_env_wf(env) ==> expr_wf(e, env),
    decreases *e,
{
    match e {
        TensorExpr::Atom(_) => true,
        TensorExpr::Const(c) => c.den != 0,
        TensorExpr::Unary(op, x) => {
            if matches!(op,CoreUnaryOp::Sqrt | CoreUnaryOp::Rsqrt) {
                if require_total
                    || matches!(&**x,TensorExpr::Const(c) if c.num < 0 || (c.num == 0 && matches!(op,CoreUnaryOp::Rsqrt))) {
                    return false;
                }
            }
            admissible(x, require_total)
        },
        TensorExpr::Binary(op, x, y) => {
            if matches!(op,CoreBinOp::Div) {
                match &**y {
                    TensorExpr::Const(c) if c.num != 0 && c.den > 0 => {
                        proof {
                            lemma_rat_nonzero_iff(core_rat_to_spec(*c));
                        }
                    },
                    TensorExpr::Const(_) => return false,
                    _ => if require_total {
                        return false;
                    },
                }
            }
            admissible(x, require_total) && admissible(y, require_total)
        },
        TensorExpr::Ite(_, x, y) => admissible(x, require_total) && admissible(y, require_total),
        TensorExpr::Fma(x, y, z) => admissible(x, require_total) && admissible(y, require_total)
            && admissible(z, require_total),
        TensorExpr::ReduceSum { var_id, lo, hi, body }
        | TensorExpr::ReduceMin { var_id, lo, hi, body }
        | TensorExpr::ReduceMax { var_id, lo, hi, body } => {
            if *var_id == CORE_LOG2E_ATOM_ID || (*lo >= *hi
                && !matches!(e,TensorExpr::ReduceSum{..})) || !admissible(body, require_total) {
                return false;
            }
            if !require_total {
                return true;
            }
            proof {
                assert forall|env: MathEnv| #[trigger] math_env_wf(env) implies expr_wf(e, env) by {
                    assert forall|k: int| *lo <= k < *hi implies expr_wf(
                        body,
                        #[trigger] env_bind(env, *var_id, k),
                    ) by {
                        lemma_env_bind_wf(env, *var_id, k);
                    }
                }
            }
            true
        },
    }
}

fn normal_forms(lhs: &TensorExpr, rhs: &TensorExpr, poly: bool) -> (ok: bool)
    ensures
        ok ==> equivalent(lhs, rhs),
{
    if eq_core_math_expr(lhs, rhs) {
        return true;
    }
    let a = if poly {
        normalize_poly_expr(lhs)
    } else {
        canonicalize(lhs)
    };
    let b = if poly {
        normalize_poly_expr(rhs)
    } else {
        canonicalize(rhs)
    };
    if !eq_core_math_expr(&a, &b) {
        return false;
    }
    proof {
        assert forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_wf(lhs, env) && expr_wf(rhs, env) implies rat_eq(
            eval_math(lhs, env),
            eval_math(rhs, env),
        ) by {
            lemma_eval_math_wf(lhs, env);
            lemma_eval_math_wf(rhs, env);
            lemma_eval_math_wf(&a, env);
            lemma_rat_eq_sym(eval_math(&a, env), eval_math(lhs, env));
            lemma_rat_eq_trans(eval_math(lhs, env), eval_math(&a, env), eval_math(rhs, env));
        }
    }
    true
}

fn exp_product(lhs: &TensorExpr, rhs: &TensorExpr, a: &TensorExpr, b: &TensorExpr) -> (ok: bool)
    ensures
        ok ==> equivalent(lhs, rhs),
{
    let sum = unary(CoreUnaryOp::Exp, binary(CoreBinOp::Add, dup_expr(a), dup_expr(b)));
    let prod = binary(
        CoreBinOp::Mul,
        unary(CoreUnaryOp::Exp, dup_expr(a)),
        unary(CoreUnaryOp::Exp, dup_expr(b)),
    );
    if !eq_core_math_expr(lhs, &sum) || !eq_core_math_expr(rhs, &prod) {
        return false;
    }
    proof {
        assert forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_wf(lhs, env) && expr_wf(rhs, env) implies rat_eq(
            eval_math(lhs, env),
            eval_math(rhs, env),
        ) by {
            reveal_with_fuel(expr_wf, 3);
            reveal_with_fuel(eval_math, 3);
            lemma_eval_math_wf(a, env);
            lemma_eval_math_wf(b, env);
            reveal(math_env_wf);
        }
    }
    true
}

fn activation(lhs: &TensorExpr, rhs: &TensorExpr, x: &TensorExpr, op: CoreUnaryOp) -> (ok: bool)
    ensures
        ok ==> equivalent(lhs, rhs),
{
    if !eq_core_math_expr(lhs, &unary(op, dup_expr(x))) {
        return false;
    }
    let den = if matches!(op,CoreUnaryOp::Rsqrt) {
        unary(CoreUnaryOp::Sqrt, dup_expr(x))
    } else {
        binary(
            CoreBinOp::Add,
            integer(1),
            unary(CoreUnaryOp::Exp, unary(CoreUnaryOp::Neg, dup_expr(x))),
        )
    };
    let inv = binary(CoreBinOp::Div, integer(1), den);
    let expanded = match op {
        CoreUnaryOp::Rsqrt | CoreUnaryOp::Sigmoid => inv,
        CoreUnaryOp::Silu => binary(CoreBinOp::Mul, dup_expr(x), inv),
        _ => return false,
    };
    if !eq_core_math_expr(rhs, &expanded) {
        return false;
    }
    proof {
        assert forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_wf(lhs, env) && expr_wf(rhs, env) implies rat_eq(
            eval_math(lhs, env),
            eval_math(rhs, env),
        ) by {
            reveal_with_fuel(expr_wf, 3);
            reveal_with_fuel(eval_math, 6);
            lemma_eval_math_wf(x, env);
            let v = eval_math(x, env);
            if matches!(op,CoreUnaryOp::Rsqrt) {
                reveal(math_env_wf);
            } else {
                lemma_env_sigmoid_def(env, v);
                if matches!(op,CoreUnaryOp::Silu) {
                    lemma_env_silu_mul_sigmoid(env, v);
                    lemma_env_sigmoid_props(env, v);
                    lemma_env_silu_props(env, v);
                    let d = rat_add(rat_one(), (env.exp_fn)(rat_neg(v)));
                    lemma_env_exp_props(env, rat_neg(v));
                    lemma_rat_div_wf(rat_one(), d);
                    lemma_rat_mul_congr(v, v, rat_div(rat_one(), d), (env.sigmoid_fn)(v));
                    lemma_rat_eq_trans(
                        eval_math(rhs, env),
                        rat_mul(v, (env.sigmoid_fn)(v)),
                        eval_math(lhs, env),
                    );
                }
                lemma_rat_eq_sym(eval_math(rhs, env), eval_math(lhs, env));
            }
        }
    }
    true
}

// Binding a loop index changes the guard stack. Reject guards and nested binders here rather
// than performing a substitution that could change a condition or capture another variable.
fn instantiate(e: &TensorExpr, id: u32, k: u32) -> (out: Option<TensorExpr>)
    ensures
        match out {
            Some(r) => forall|env: MathEnv|
                #![trigger env_bind(env,id,k as int)]
                eval_math(&r, env) == eval_math(e, env_bind(env, id, k as int)) && expr_wf(&r, env)
                    == expr_wf(e, env_bind(env, id, k as int)),
            None => true,
        },
    decreases *e,
{
    match e {
        TensorExpr::Const(c) => Some(TensorExpr::Const(*c)),
        TensorExpr::Atom(v) => if *v == id {
            Some(integer(k as i64))
        } else {
            Some(TensorExpr::Atom(*v))
        },
        TensorExpr::Unary(op, x) => Some(unary(*op, instantiate(x, id, k)?)),
        TensorExpr::Binary(op, x, y) => Some(
            binary(*op, instantiate(x, id, k)?, instantiate(y, id, k)?),
        ),
        TensorExpr::Fma(x, y, z) => Some(
            TensorExpr::Fma(
                Box::new(instantiate(x, id, k)?),
                Box::new(instantiate(y, id, k)?),
                Box::new(instantiate(z, id, k)?),
            ),
        ),
        _ => None,
    }
}

spec fn associative(op: CoreBinOp) -> bool {
    matches!(op,CoreBinOp::Add | CoreBinOp::Max | CoreBinOp::Min)
}

proof fn commute(op: CoreBinOp, a: SpecRat, b: SpecRat)
    requires
        associative(op),
        rat_wf(a),
        rat_wf(b),
    ensures
        rat_eq(eval_bin_op(op, a, b), eval_bin_op(op, b, a)),
{
    lemma_rat_add_comm(a, b);
    lemma_rat_max_comm(a, b);
    lemma_rat_min_comm(a, b);
}

proof fn combine(op: CoreBinOp, a: SpecRat, b: SpecRat, x: SpecRat, y: SpecRat)
    requires
        rat_wf(a),
        rat_wf(b),
        rat_wf(x),
        rat_wf(y),
        rat_eq(a, b),
        rat_eq(x, y),
        matches!(op,CoreBinOp::Div) ==> !rat_eq(x, rat_zero()),
    ensures
        rat_wf(eval_bin_op(op, a, x)),
        rat_wf(eval_bin_op(op, b, y)),
        rat_eq(eval_bin_op(op, a, x), eval_bin_op(op, b, y)),
{
    match op {
        CoreBinOp::Add => lemma_rat_add_congr(a, b, x, y),
        CoreBinOp::Sub => lemma_rat_sub_congr(a, b, x, y),
        CoreBinOp::Mul => lemma_rat_mul_congr(a, b, x, y),
        CoreBinOp::Div => lemma_rat_div_congr(a, b, x, y),
        CoreBinOp::Max => lemma_rat_max_congr(a, b, x, y),
        CoreBinOp::Min => lemma_rat_min_congr(a, b, x, y),
    }
}

proof fn rotate(op: CoreBinOp, a: SpecRat, b: SpecRat, c: SpecRat)
    requires
        associative(op),
        rat_wf(a),
        rat_wf(b),
        rat_wf(c),
    ensures
        rat_eq(
            eval_bin_op(op, eval_bin_op(op, a, b), c),
            eval_bin_op(op, eval_bin_op(op, a, c), b),
        ),
{
    if matches!(op,CoreBinOp::Add) {
        lemma_rat_add_rot3(a, b, c);
    } else {
        lemma_rat_order_props(a, b);
        lemma_rat_order_props(a, c);
        lemma_rat_order_props(b, c);
        lemma_rat_order_props(c, b);
        lemma_rat_order_props(c, a);
        lemma_rat_order_props(b, a);
        if rat_le(a, b) && rat_le(b, c) {
            lemma_rat_le_trans(a, b, c);
        }
        if rat_le(a, c) && rat_le(c, b) {
            lemma_rat_le_trans(a, c, b);
        }
        if rat_le(b, a) && rat_le(a, c) {
            lemma_rat_le_trans(b, a, c);
        }
        if rat_le(c, a) && rat_le(a, b) {
            lemma_rat_le_trans(c, a, b);
        }
        if rat_le(b, c) && rat_le(c, a) {
            lemma_rat_le_trans(b, c, a);
        }
        if rat_le(c, b) && rat_le(b, a) {
            lemma_rat_le_trans(c, b, a);
        }
    }
}

fn copy_tree(t: &ReductionTree) -> (r: ReductionTree)
    ensures
        r == *t,
    decreases *t,
{
    match t {
        ReductionTree::Lane(k) => ReductionTree::Lane(*k),
        ReductionTree::Join(x, y) => ReductionTree::Join(
            Box::new(copy_tree(x)),
            Box::new(copy_tree(y)),
        ),
    }
}

enum Peel {
    Missing,
    Last,
    Rest(TensorExpr, ReductionTree),
}

spec fn peeled(op: CoreBinOp, whole: &TensorExpr, term: &TensorExpr, p: Peel) -> bool {
    match p {
        Peel::Missing => true,
        Peel::Last => *whole == *term,
        Peel::Rest(rest, _) => forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_wf(whole, env) ==> expr_wf(&rest, env) && expr_wf(term, env)
                && rat_eq(
                eval_math(whole, env),
                eval_bin_op(op, eval_math(&rest, env), eval_math(term, env)),
            ),
    }
}

fn attach(
    op: CoreBinOp,
    whole: &TensorExpr,
    term: &TensorExpr,
    x: &TensorExpr,
    y: &TensorExpr,
    t: &ReductionTree,
    p: Peel,
) -> (out: Peel)
    requires
        associative(op),
        peeled(op, x, term, p),
        *whole == TensorExpr::Binary(op, Box::new(*x), Box::new(*y)) || *whole
            == TensorExpr::Binary(op, Box::new(*y), Box::new(*x)),
    ensures
        peeled(op, whole, term, out),
{
    proof {
        assert forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_wf(whole, env) implies expr_wf(x, env) && expr_wf(y, env)
            && rat_eq(eval_math(whole, env), eval_bin_op(op, eval_math(x, env), eval_math(y, env)))
            && rat_eq(
            eval_math(whole, env),
            eval_bin_op(op, eval_math(y, env), eval_math(x, env)),
        ) by {
            lemma_eval_math_wf(x, env);
            lemma_eval_math_wf(y, env);
            commute(op, eval_math(x, env), eval_math(y, env));
            commute(op, eval_math(y, env), eval_math(x, env));
        }
    }
    match p {
        Peel::Missing => Peel::Missing,
        Peel::Last => Peel::Rest(dup_expr(y), copy_tree(t)),
        Peel::Rest(r, rt) => {
            let rest = binary(op, dup_expr(&r), dup_expr(y));
            proof {
                assert forall|env: MathEnv| #[trigger]
                    math_env_wf(env) && expr_wf(whole, env) implies expr_wf(&rest, env) && expr_wf(
                    term,
                    env,
                ) && rat_eq(
                    eval_math(whole, env),
                    eval_bin_op(op, eval_math(&rest, env), eval_math(term, env)),
                ) by {
                    lemma_eval_math_wf(whole, env);
                    lemma_eval_math_wf(x, env);
                    lemma_eval_math_wf(y, env);
                    lemma_eval_math_wf(&r, env);
                    lemma_eval_math_wf(term, env);
                    let a = eval_math(&r, env);
                    let b = eval_math(term, env);
                    let c = eval_math(y, env);
                    let ab = eval_bin_op(op, a, b);
                    let ac = eval_bin_op(op, a, c);
                    combine(op, eval_math(x, env), ab, c, c);
                    lemma_rat_eq_trans(
                        eval_math(whole, env),
                        eval_bin_op(op, eval_math(x, env), c),
                        eval_bin_op(op, ab, c),
                    );
                    rotate(op, a, b, c);
                    lemma_rat_eq_trans(
                        eval_math(whole, env),
                        eval_bin_op(op, ab, c),
                        eval_bin_op(op, ac, b),
                    );
                }
            }
            Peel::Rest(rest, ReductionTree::Join(Box::new(rt), Box::new(copy_tree(t))))
        },
    }
}

fn peel(op: CoreBinOp, e: &TensorExpr, t: &ReductionTree, k: u32, term: &TensorExpr) -> (out: Peel)
    requires
        associative(op),
    ensures
        peeled(op, e, term, out),
    decreases *t,
{
    match (t, e) {
        (ReductionTree::Lane(i), _) => if *i == k && eq_core_math_expr(e, term) {
            Peel::Last
        } else {
            Peel::Missing
        },
        (ReductionTree::Join(l, r), TensorExpr::Binary(node, x, y)) if cmp_bin_op(op, *node)
            == 0 => {
            let p = peel(op, x, l, k, term);
            if matches!(p,Peel::Missing) {
                attach(op, e, term, y, x, l, peel(op, y, r, k, term))
            } else {
                attach(op, e, term, x, y, r, p)
            }
        },
        _ => Peel::Missing,
    }
}

spec fn reduced(op: CoreBinOp, id: u32, n: int, body: TensorExpr, env: MathEnv) -> SpecRat {
    match op {
        CoreBinOp::Max => eval_reduce_max(id, 0, n, body, env),
        CoreBinOp::Min => eval_reduce_min(id, 0, n, body, env),
        _ => eval_reduce_sum(id, 0, n, body, env),
    }
}

spec fn body_domain(body: &TensorExpr, id: u32, n: int, env: MathEnv) -> bool {
    forall|i: int| 0 <= i < n ==> expr_wf(body, #[trigger] env_bind(env, id, i))
}

// Remove the highest remaining index, not necessarily the rightmost leaf. Finishing with
// exactly one leaf at index zero excludes both duplicate labels and unaccounted terms.
fn check_split(
    e: &TensorExpr,
    t: &ReductionTree,
    op: CoreBinOp,
    id: u32,
    n: u32,
    body: &TensorExpr,
) -> (ok: bool)
    requires
        associative(op),
        id != CORE_LOG2E_ATOM_ID,
        n > 0,
    ensures
        ok ==> forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_wf(e, env) && body_domain(body, id, n as int, env) ==> rat_eq(
                eval_math(e, env),
                reduced(op, id, n as int, *body, env),
            ),
{
    // Keep only the residual tree: retaining one full copy per lane would require quadratic space.
    let mut current = dup_expr(e);
    let mut labels = copy_tree(t);
    let mut remaining = n;
    while remaining > 1
        invariant
            associative(op),
            id != CORE_LOG2E_ATOM_ID,
            1 <= remaining <= n,
            forall|env: MathEnv| #[trigger]
                math_env_wf(env) && expr_wf(e, env) && body_domain(body, id, n as int, env)
                    ==> expr_wf(&current, env) && (rat_eq(
                    eval_math(&current, env),
                    reduced(op, id, remaining as int, *body, env),
                ) ==> rat_eq(eval_math(e, env), reduced(op, id, n as int, *body, env))),
        decreases remaining,
    {
        let k = remaining - 1;
        let term = match instantiate(body, id, k) {
            Some(x) => x,
            None => return false,
        };
        let (rest, tree) = match peel(op, &current, &labels, k, &term) {
            Peel::Rest(r, rt) => (r, rt),
            _ => return false,
        };
        proof {
            assert forall|env: MathEnv| #[trigger]
                math_env_wf(env) && expr_wf(e, env) && body_domain(
                    body,
                    id,
                    n as int,
                    env,
                ) implies expr_wf(&rest, env) && (rat_eq(
                eval_math(&rest, env),
                reduced(op, id, k as int, *body, env),
            ) ==> rat_eq(eval_math(e, env), reduced(op, id, n as int, *body, env))) by {
                if rat_eq(eval_math(&rest, env), reduced(op, id, k as int, *body, env)) {
                    lemma_eval_math_wf(&current, env);
                    lemma_eval_math_wf(&rest, env);
                    lemma_eval_math_wf(&term, env);
                    lemma_reduce_sum_val_wf(id, 0, k as int, *body, env);
                    lemma_reduce_max_val_wf(id, 0, k as int, *body, env);
                    lemma_reduce_min_val_wf(id, 0, k as int, *body, env);
                    let v = eval_math(&term, env);
                    assert(v == eval_math(body, env_bind(env, id, k as int)));
                    combine(op, eval_math(&rest, env), reduced(op, id, k as int, *body, env), v, v);
                    lemma_rat_eq_trans(
                        eval_math(&current, env),
                        eval_bin_op(op, eval_math(&rest, env), v),
                        reduced(op, id, remaining as int, *body, env),
                    );
                }
            }
        }
        current = rest;
        labels = tree;
        remaining = k;
    }
    let first = match instantiate(body, id, 0) {
        Some(x) => x,
        None => return false,
    };
    if !matches!(peel(op,&current,&labels,0,&first),Peel::Last) {
        return false;
    }
    proof {
        assert forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_wf(e, env) && body_domain(
                body,
                id,
                n as int,
                env,
            ) implies rat_eq(eval_math(e, env), reduced(op, id, n as int, *body, env)) by {
            reveal_with_fuel(eval_reduce_sum, 2);
            let v = eval_math(&current, env);
            assert(v == eval_math(body, env_bind(env, id, 0)));
            lemma_rat_add_zero(v);
            lemma_rat_eq_sym(rat_add(rat_zero(), v), v);
            assert(rat_eq(v, reduced(op, id, 1, *body, env)));
        }
    }
    true
}

fn split(lhs: &TensorExpr, rhs: &TensorExpr, t: &ReductionTree) -> (ok: bool)
    ensures
        ok ==> equivalent(lhs, rhs),
{
    let (op, id, lo, hi, body) = match rhs {
        TensorExpr::ReduceSum { var_id, lo, hi, body } => (CoreBinOp::Add, *var_id, *lo, *hi, body),
        TensorExpr::ReduceMax { var_id, lo, hi, body } => (CoreBinOp::Max, *var_id, *lo, *hi, body),
        TensorExpr::ReduceMin { var_id, lo, hi, body } => (CoreBinOp::Min, *var_id, *lo, *hi, body),
        _ => return false,
    };
    if id == CORE_LOG2E_ATOM_ID || lo != 0 || hi <= 0 || hi > u32::MAX as i64 {
        return false;
    }
    check_split(lhs, t, op, id, hi as u32, body)
}

fn congruent(lhs: &TensorExpr, rhs: &TensorExpr, op: &FuncOp, children: &Vec<FuncProof>) -> (ok:
    bool)
    ensures
        ok ==> equivalent(lhs, rhs),
    decreases *children,
{
    match (op, lhs, rhs) {
        (FuncOp::Unary(u), TensorExpr::Unary(a, x), TensorExpr::Unary(b, y)) => {
            if cmp_unary_op(*a, *u) != 0 || cmp_unary_op(*a, *b) != 0 || children.len() != 1
                || !check_exact(x, y, &children[0]) {
                return false;
            }
            proof {
                assert forall|env: MathEnv| #[trigger]
                    math_env_wf(env) && expr_wf(lhs, env) && expr_wf(rhs, env) implies rat_eq(
                    eval_math(lhs, env),
                    eval_math(rhs, env),
                ) by {
                    lemma_eval_math_wf(x, env);
                    lemma_eval_math_wf(y, env);
                    lemma_env_unary_congr(env, *a, eval_math(x, env), eval_math(y, env));
                }
            }
            true
        },
        (FuncOp::Binary(u), TensorExpr::Binary(a, x, z), TensorExpr::Binary(b, y, w)) => {
            if cmp_bin_op(*a, *u) != 0 || cmp_bin_op(*a, *b) != 0 || children.len() != 2
                || !check_exact(x, y, &children[0]) || !check_exact(z, w, &children[1]) {
                return false;
            }
            proof {
                assert forall|env: MathEnv| #[trigger]
                    math_env_wf(env) && expr_wf(lhs, env) && expr_wf(rhs, env) implies rat_eq(
                    eval_math(lhs, env),
                    eval_math(rhs, env),
                ) by {
                    lemma_eval_math_wf(x, env);
                    lemma_eval_math_wf(y, env);
                    lemma_eval_math_wf(z, env);
                    lemma_eval_math_wf(w, env);
                    combine(
                        *a,
                        eval_math(x, env),
                        eval_math(y, env),
                        eval_math(z, env),
                        eval_math(w, env),
                    );
                }
            }
            true
        },
        (FuncOp::Select(u), TensorExpr::Ite(a, x, z), TensorExpr::Ite(b, y, w)) => {
            *u == *a && *a == *b && children.len() == 2 && check_exact(x, y, &children[0])
                && check_exact(z, w, &children[1])
        },
        (FuncOp::Fma, TensorExpr::Fma(x, z, p), TensorExpr::Fma(y, w, q)) => {
            if children.len() != 3 || !check_exact(x, y, &children[0]) || !check_exact(
                z,
                w,
                &children[1],
            ) || !check_exact(p, q, &children[2]) {
                return false;
            }
            proof {
                assert forall|env: MathEnv| #[trigger]
                    math_env_wf(env) && expr_wf(lhs, env) && expr_wf(rhs, env) implies rat_eq(
                    eval_math(lhs, env),
                    eval_math(rhs, env),
                ) by {
                    lemma_eval_math_wf(x, env);
                    lemma_eval_math_wf(y, env);
                    lemma_eval_math_wf(z, env);
                    lemma_eval_math_wf(w, env);
                    lemma_eval_math_wf(p, env);
                    lemma_eval_math_wf(q, env);
                    lemma_rat_mul_congr(
                        eval_math(x, env),
                        eval_math(y, env),
                        eval_math(z, env),
                        eval_math(w, env),
                    );
                    lemma_rat_add_congr(
                        rat_mul(eval_math(x, env), eval_math(z, env)),
                        rat_mul(eval_math(y, env), eval_math(w, env)),
                        eval_math(p, env),
                        eval_math(q, env),
                    );
                }
            }
            true
        },
        (
            FuncOp::Reduce(CoreBinOp::Add),
            TensorExpr::ReduceSum { var_id: a, lo: l, hi: h, body: x },
            TensorExpr::ReduceSum { var_id: b, lo: m, hi: n, body: y },
        )
        | (
            FuncOp::Reduce(CoreBinOp::Max),
            TensorExpr::ReduceMax { var_id: a, lo: l, hi: h, body: x },
            TensorExpr::ReduceMax { var_id: b, lo: m, hi: n, body: y },
        )
        | (
            FuncOp::Reduce(CoreBinOp::Min),
            TensorExpr::ReduceMin { var_id: a, lo: l, hi: h, body: x },
            TensorExpr::ReduceMin { var_id: b, lo: m, hi: n, body: y },
        ) => {
            if *a != *b || *l != *m || *h != *n || children.len() != 1 || !check_exact(
                x,
                y,
                &children[0],
            ) {
                return false;
            }
            proof {
                assert forall|env: MathEnv| #[trigger]
                    math_env_wf(env) && expr_wf(lhs, env) && expr_wf(rhs, env) implies rat_eq(
                    eval_math(lhs, env),
                    eval_math(rhs, env),
                ) by {
                    assert forall|i: int| *l <= i < *h implies rat_eq(
                        eval_math(x, #[trigger] env_bind(env, *a, i)),
                        eval_math(y, env_bind(env, *a, i)),
                    ) by {
                        lemma_env_bind_wf(env, *a, i);
                    }
                    lemma_eval_reduce_sum_congr(*a, *l as int, *h as int, **x, **y, env);
                    if *l < *h {
                        lemma_eval_reduce_max_congr(*a, *l as int, *h as int, **x, **y, env);
                        lemma_eval_reduce_min_congr(*a, *l as int, *h as int, **x, **y, env);
                    }
                }
            }
            true
        },
        _ => false,
    }
}

#[verifier::loop_isolation(false)]
fn counted_loop(lhs: &TensorExpr, rhs: &TensorExpr, witness: &FuncProof) -> (ok: bool)
    ensures
        ok ==> equivalent(lhs, rhs),
    decreases *witness, 0nat,
{
    let (id, n, inv, init, step, exit) = match witness {
        FuncRewriteStep::LoopInvariant {
            iv_id,
            n_iters,
            inv_expr,
            init_proof,
            step_proof,
            exit_proof,
        } => (*iv_id, *n_iters, inv_expr, init_proof, step_proof, exit_proof),
        _ => return false,
    };
    let body = match lhs {
        TensorExpr::ReduceSum { var_id, lo, hi, body } if *var_id == id && *lo == 0 && *hi
            == n as i64 => body,
        _ => return false,
    };
    if id == CORE_LOG2E_ATOM_ID || !admissible(inv, true) {
        return false;
    }
    if let TensorExpr::ReduceSum { var_id, lo, hi, body: term } = inv {
        if *var_id != id || *lo != 0 || *hi != n as i64 {
            return false;
        }
        let empty = sum(id, 0, 0, dup_expr(term));
        if !check_exact(&integer(0), &empty, init) || !check_exact(body, term, step)
            || !check_exact(inv, rhs, exit) {
            return false;
        }
        proof {
            assert forall|env: MathEnv| #[trigger]
                math_env_wf(env) && expr_wf(lhs, env) && expr_wf(inv, env) implies rat_eq(
                eval_math(lhs, env),
                eval_math(inv, env),
            ) by {
                assert forall|i: int| 0 <= i < n implies rat_eq(
                    eval_math(body, #[trigger] env_bind(env, id, i)),
                    eval_math(term, env_bind(env, id, i)),
                ) by {
                    lemma_env_bind_wf(env, id, i);
                }
                lemma_eval_reduce_sum_congr(id, 0, n as int, **body, **term, env);
            }
            transitive(lhs, inv, rhs);
        }
        return true;
    }
    let mut current = match instantiate(inv, id, 0) {
        Some(x) => x,
        None => return false,
    };
    let zero = integer(0);
    if !check_exact(&zero, &current, init) {
        return false;
    }
    let mut k = 0u32;
    proof {
        assert forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_wf(lhs, env) implies expr_wf(&current, env) && rat_eq(
            eval_reduce_sum(id, 0, 0, **body, env),
            eval_math(&current, env),
        ) by {
            lemma_env_bind_wf(env, id, 0);
        }
    }
    while k < n
        invariant
            k <= n,
            id != CORE_LOG2E_ATOM_ID,
            *witness == (FuncRewriteStep::LoopInvariant {
                iv_id: id,
                n_iters: n,
                inv_expr: *inv,
                init_proof: *init,
                step_proof: *step,
                exit_proof: *exit,
            }),
            *lhs == (TensorExpr::ReduceSum { var_id: id, lo: 0, hi: n as i64, body: *body }),
            forall|env: MathEnv| #[trigger] math_env_wf(env) ==> expr_wf(inv, env),
            forall|env: MathEnv| #[trigger]
                math_env_wf(env) && expr_wf(lhs, env) ==> expr_wf(&current, env) && rat_eq(
                    eval_reduce_sum(id, 0, k as int, **body, env),
                    eval_math(&current, env),
                ),
        decreases n - k,
    {
        let term = match instantiate(body, id, k) {
            Some(x) => x,
            None => return false,
        };
        let next = match instantiate(inv, id, k + 1) {
            Some(x) => x,
            None => return false,
        };
        let update = binary(CoreBinOp::Add, dup_expr(&current), dup_expr(&term));
        if !check_exact(&update, &next, step) {
            return false;
        }
        proof {
            assert forall|env: MathEnv| #[trigger]
                math_env_wf(env) && expr_wf(lhs, env) implies expr_wf(&next, env) && rat_eq(
                eval_reduce_sum(id, 0, k + 1, **body, env),
                eval_math(&next, env),
            ) by {
                lemma_env_bind_wf(env, id, k as int);
                lemma_env_bind_wf(env, id, k + 1);
                lemma_eval_math_wf(&current, env);
                lemma_eval_math_wf(&term, env);
                lemma_eval_math_wf(&next, env);
                lemma_reduce_sum_val_wf(id, 0, k as int, **body, env);
                lemma_rat_add_congr(
                    eval_reduce_sum(id, 0, k as int, **body, env),
                    eval_math(&current, env),
                    eval_math(&term, env),
                    eval_math(&term, env),
                );
                lemma_rat_eq_trans(
                    eval_reduce_sum(id, 0, k + 1, **body, env),
                    eval_math(&update, env),
                    eval_math(&next, env),
                );
            }
        }
        current = next;
        k = k + 1;
    }
    if !check_exact(&current, rhs, exit) {
        return false;
    }
    proof {
        transitive(lhs, &current, rhs);
    }
    true
}

proof fn transitive(lhs: &TensorExpr, mid: &TensorExpr, rhs: &TensorExpr)
    requires
        equivalent(lhs, mid),
        equivalent(mid, rhs),
        forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_wf(lhs, env) && expr_wf(rhs, env) ==> expr_wf(mid, env),
    ensures
        equivalent(lhs, rhs),
{
    assert forall|env: MathEnv| #[trigger]
        math_env_wf(env) && expr_wf(lhs, env) && expr_wf(rhs, env) implies rat_eq(
        eval_math(lhs, env),
        eval_math(rhs, env),
    ) by {
        lemma_eval_math_wf(lhs, env);
        lemma_eval_math_wf(mid, env);
        lemma_eval_math_wf(rhs, env);
        lemma_rat_eq_trans(eval_math(lhs, env), eval_math(mid, env), eval_math(rhs, env));
    }
}

fn check_exact(lhs: &TensorExpr, rhs: &TensorExpr, witness: &FuncProof) -> (ok: bool)
    ensures
        ok ==> equivalent(lhs, rhs),
    decreases *witness, 1nat,
{
    match witness {
        FuncRewriteStep::CanonEq => normal_forms(lhs, rhs, false),
        FuncRewriteStep::RatPolyEq => normal_forms(lhs, rhs, true),
        FuncRewriteStep::ExpAddMul { a, b } => exp_product(lhs, rhs, a, b),
        FuncRewriteStep::SiluExpand { x } => activation(lhs, rhs, x, CoreUnaryOp::Silu),
        FuncRewriteStep::SigmoidExpand { x } => activation(lhs, rhs, x, CoreUnaryOp::Sigmoid),
        FuncRewriteStep::RsqrtExpand { x } => activation(lhs, rhs, x, CoreUnaryOp::Rsqrt),
        FuncRewriteStep::Congruence { op, child_proofs } => congruent(lhs, rhs, op, child_proofs),
        FuncRewriteStep::ReduceSplit { tree } => split(lhs, rhs, tree),
        FuncRewriteStep::LoopInvariant { .. } => counted_loop(lhs, rhs, witness),
        FuncRewriteStep::Sym { inner } => {
            if !check_exact(rhs, lhs, inner) {
                return false;
            }
            proof {
                assert forall|env: MathEnv| #[trigger]
                    math_env_wf(env) && expr_wf(lhs, env) && expr_wf(rhs, env) implies rat_eq(
                    eval_math(lhs, env),
                    eval_math(rhs, env),
                ) by {
                    lemma_rat_eq_sym(eval_math(rhs, env), eval_math(lhs, env));
                }
            }
            true
        },
        FuncRewriteStep::Trans { mid, left, right } => {
            if !admissible(mid, true) || !check_exact(lhs, mid, left) || !check_exact(
                mid,
                rhs,
                right,
            ) {
                return false;
            }
            proof {
                transitive(lhs, mid, rhs);
            }
            true
        },
        FuncRewriteStep::ConstApproxEq { .. } => false,
    }
}

fn check_equivalence(lhs: &TensorExpr, rhs: &TensorExpr, witness: &FuncProof) -> (ok: bool)
    ensures
        ok ==> equivalent(lhs, rhs),
{
    admissible(lhs, false) && admissible(rhs, false) && check_exact(lhs, rhs, witness)
}

pub fn check_func_proof(lhs: &TensorExpr, rhs: &TensorExpr, witness: &FuncProof) -> (ok: bool)
    ensures
        ok ==> spec_func_proof_valid(lhs, rhs, witness),
{
    match witness {
        FuncRewriteStep::ConstApproxEq { actual_dy, expected_dy, max_rel_ulps } => matches_literal(
            lhs,
            *actual_dy,
        ) && matches_literal(rhs, *expected_dy) && check_ulp(
            *actual_dy,
            *expected_dy,
            *max_rel_ulps,
        ),
        _ => check_equivalence(lhs, rhs, witness),
    }
}

/// Comparator `(a,b)` places the better item on wire `a`. For either direction the
/// lower original input index wins a tie. Outputs are ordered from best to worst.
#[derive(Debug)]
pub struct TopKNetworkCert {
    pub n_inputs: u32,
    pub k: u32,
    pub largest: bool,
    pub comparators: Vec<(u32, u32)>,
    pub output_indices: Vec<u32>,
}

pub open spec fn network_shape(c: &TopKNetworkCert) -> bool {
    &&& 0 < c.k <= c.n_inputs
    &&& c.output_indices@.len() == c.k
    &&& forall|i: int| 0 <= i < c.k ==> #[trigger] c.output_indices@[i] < c.n_inputs
    &&& forall|i: int|
        0 <= i < c.comparators@.len() ==> {
            let (a, b) = #[trigger] c.comparators@[i];
            a < c.n_inputs && b < c.n_inputs && a != b
        }
}

pub open spec fn ones(bits: Seq<bool>) -> nat
    decreases bits.len(),
{
    if bits.len() == 0 {
        0
    } else {
        ones(bits.drop_last()) + if bits.last() {
            1nat
        } else {
            0nat
        }
    }
}

pub open spec fn compare_bits(c: &TopKNetworkCert, bits: Seq<bool>, i: nat) -> Seq<bool>
    decreases i,
{
    if i == 0 {
        bits
    } else {
        let wires = compare_bits(c, bits, (i - 1) as nat);
        let (a, b) = c.comparators@[i - 1];
        let x = wires[a as int];
        let y = wires[b as int];
        wires.update(a as int, x || y).update(b as int, x && y)
    }
}

pub open spec fn selects_bits(c: &TopKNetworkCert, bits: Seq<bool>) -> bool {
    let wires = compare_bits(c, bits, c.comparators@.len());
    forall|i: int|
        0 <= i < c.k ==> wires[#[trigger] c.output_indices@[i] as int] == (i < ones(bits))
}

pub open spec fn topk_valid(c: &TopKNetworkCert) -> bool {
    network_shape(c) && forall|bits: Seq<bool>|
        bits.len() == c.n_inputs ==> #[trigger] selects_bits(c, bits)
}

fn replay_bits(c: &TopKNetworkCert, bits: &Vec<bool>, n: usize) -> (ok: bool)
    requires
        network_shape(c),
        bits@.len() == c.n_inputs,
        ones(bits@) == n,
    ensures
        ok ==> selects_bits(c, bits@),
{
    let mut wires = Vec::new();
    let mut i = 0usize;
    while i < bits.len()
        invariant
            i <= bits.len(),
            wires@ == bits@.take(i as int),
        decreases bits.len() - i,
    {
        wires.push(bits[i]);
        assert(wires@ =~= bits@.take(i + 1));
        i += 1;
    }
    assert(wires@ =~= bits@);
    i = 0;
    while i < c.comparators.len()
        invariant
            network_shape(c),
            i <= c.comparators.len(),
            wires@.len() == c.n_inputs,
            wires@ == compare_bits(c, bits@, i as nat),
        decreases c.comparators.len() - i,
    {
        let (a, b) = c.comparators[i];
        let x = wires[a as usize];
        let y = wires[b as usize];
        wires.set(a as usize, x || y);
        wires.set(b as usize, x && y);
        i += 1;
    }
    i = 0;
    while i < c.output_indices.len()
        invariant
            network_shape(c),
            i <= c.output_indices.len(),
            wires@.len() == c.n_inputs,
            forall|j: int| 0 <= j < i ==> wires@[#[trigger] c.output_indices@[j] as int] == (j < n),
        decreases c.output_indices.len() - i,
    {
        if wires[c.output_indices[i] as usize] != (i < n) {
            return false;
        }
        i += 1;
    }
    true
}

fn enumerate_bits(c: &TopKNetworkCert, bits: &mut Vec<bool>, n: usize) -> (ok: bool)
    requires
        network_shape(c),
        old(bits)@.len() <= c.n_inputs,
        ones(old(bits)@) == n,
        n <= old(bits)@.len(),
    ensures
        ok ==> final(bits)@ == old(bits)@,
        ok ==> forall|v: Seq<bool>|
            v.len() == c.n_inputs && v.take(old(bits)@.len() as int) == old(bits)@
                ==> #[trigger] selects_bits(c, v),
    decreases c.n_inputs - old(bits)@.len(),
{
    let ghost prefix = bits@;
    if bits.len() == c.n_inputs as usize {
        if !replay_bits(c, bits, n) {
            return false;
        }
        proof {
            assert forall|v: Seq<bool>|
                v.len() == c.n_inputs && v.take(prefix.len() as int)
                    == prefix implies #[trigger] selects_bits(c, v) by {
                assert(v =~= prefix);
            }
        }
        return true;
    }
    bits.push(false);
    assert(bits@.drop_last() =~= prefix);
    if !enumerate_bits(c, bits, n) {
        return false;
    }
    bits.pop();
    assert(bits@ =~= prefix);
    bits.push(true);
    assert(bits@.drop_last() =~= prefix);
    if !enumerate_bits(c, bits, n + 1) {
        return false;
    }
    bits.pop();
    assert(bits@ =~= prefix);
    proof {
        assert forall|v: Seq<bool>|
            v.len() == c.n_inputs && v.take(prefix.len() as int)
                == prefix implies #[trigger] selects_bits(c, v) by {
            assert(v.take(prefix.len() as int + 1) =~= prefix.push(v[prefix.len() as int]));
            if v[prefix.len() as int] {
                assert(v.take(prefix.len() as int + 1) == prefix.push(true));
            } else {
                assert(v.take(prefix.len() as int + 1) == prefix.push(false));
            }
        }
    }
    true
}

/// Exhaustive verification is intentionally limited to small networks.
pub fn check_topk_network(c: &TopKNetworkCert) -> (ok: bool)
    ensures
        ok ==> topk_valid(c),
{
    if c.n_inputs > 16 || c.k == 0 || c.k > c.n_inputs || c.output_indices.len() != c.k as usize {
        return false;
    }
    let mut i = 0usize;
    while i < c.output_indices.len()
        invariant
            i <= c.output_indices.len(),
            forall|j: int| 0 <= j < i ==> #[trigger] c.output_indices@[j] < c.n_inputs,
        decreases c.output_indices.len() - i,
    {
        if c.output_indices[i] >= c.n_inputs {
            return false;
        }
        i += 1;
    }
    i = 0;
    while i < c.comparators.len()
        invariant
            i <= c.comparators.len(),
            forall|j: int|
                0 <= j < i ==> {
                    let (a, b) = #[trigger] c.comparators@[j];
                    a < c.n_inputs && b < c.n_inputs && a != b
                },
        decreases c.comparators.len() - i,
    {
        let (a, b) = c.comparators[i];
        if a == b || a >= c.n_inputs || b >= c.n_inputs {
            return false;
        }
        i += 1;
    }
    let mut bits = Vec::new();
    if !enumerate_bits(c, &mut bits, 0) {
        return false;
    }
    proof {
        assert forall|v: Seq<bool>| v.len() == c.n_inputs implies #[trigger] selects_bits(c, v) by {
            assert(v.take(0) =~= bits@);
        }
    }
    true
}

pub open spec fn better(x: (int, int), y: (int, int), largest: bool) -> bool {
    if x.0 == y.0 {
        x.1 < y.1
    } else if largest {
        x.0 > y.0
    } else {
        x.0 < y.0
    }
}

pub open spec fn threshold(v: Seq<(int, int)>, cut: (int, int), largest: bool) -> Seq<bool> {
    Seq::new(v.len(), |i: int| better(v[i], cut, largest))
}

pub open spec fn compare_values(c: &TopKNetworkCert, v: Seq<(int, int)>, i: nat) -> Seq<(int, int)>
    decreases i,
{
    if i == 0 {
        v
    } else {
        let w = compare_values(c, v, (i - 1) as nat);
        let (a, b) = c.comparators@[i - 1];
        let x = w[a as int];
        let y = w[b as int];
        if better(y, x, c.largest) {
            w.update(a as int, y).update(b as int, x)
        } else {
            w
        }
    }
}

proof fn threshold_commutes(c: &TopKNetworkCert, v: Seq<(int, int)>, cut: (int, int), i: nat)
    requires
        network_shape(c),
        v.len() == c.n_inputs,
        i <= c.comparators@.len(),
    ensures
        compare_values(c, v, i).len() == v.len(),
        threshold(compare_values(c, v, i), cut, c.largest) == compare_bits(
            c,
            threshold(v, cut, c.largest),
            i,
        ),
    decreases i,
{
    if i > 0 {
        threshold_commutes(c, v, cut, (i - 1) as nat);
        let w = compare_values(c, v, (i - 1) as nat);
        let (a, b) = c.comparators@[i - 1];
        let x = w[a as int];
        let y = w[b as int];
        let proj = threshold(w, cut, c.largest);
        assert(proj[a as int] == better(x, cut, c.largest));
        assert(proj[b as int] == better(y, cut, c.largest));
        assert(threshold(compare_values(c, v, i), cut, c.largest) =~= compare_bits(
            c,
            threshold(v, cut, c.largest),
            i,
        ));
    }
}

/// Zero-one principle: against every score/index cut, output i is above the cut iff at
/// least i+1 inputs are above it. The second coordinate is the original input index.
pub proof fn lemma_topk_selection(c: &TopKNetworkCert, v: Seq<(int, int)>, cut: (int, int), i: int)
    requires
        topk_valid(c),
        v.len() == c.n_inputs,
        0 <= i < c.k,
    ensures
        better(
            compare_values(c, v, c.comparators@.len())[c.output_indices@[i] as int],
            cut,
            c.largest,
        ) == (i < ones(threshold(v, cut, c.largest))),
{
    threshold_commutes(c, v, cut, c.comparators@.len());
    assert(selects_bits(c, threshold(v, cut, c.largest)));
}

/// One parallel layer. For pair number p the low wire is
/// 2*stride*(p/stride) + p%stride. Its direction is (p & mask) < width/2.
#[derive(Debug)]
pub struct BitonicLayer {
    pub width: u32,
    pub stride: u32,
    pub mask: u32,
}

#[derive(Debug)]
pub enum SelectionPlan {
    Bitonic { layers: Vec<BitonicLayer> },
    /// Each thread scans an increasing, block-strided subsequence. The two
    /// butterfly trees then combine lanes and the shared warp winners.
    Tournament { block: u32, scan_stride: u32, lane_steps: Vec<u32>, warp_steps: Vec<u32> },
    /// The input may have any length in [k,n_inputs]. Scan left to right,
    /// shifting smaller entries one place to the right, from the end down.
    Insertion { first_slot: u32, shift: u32, input_step: u32 },
}

#[derive(Debug)]
pub struct LargeTopKCert {
    pub n_inputs: u32,
    pub k: u32,
    pub min_index_ties: bool,
    pub output_indices: Vec<u32>,
    pub plan: SelectionPlan,
}

pub open spec fn dyadic(n: int) -> bool
    decreases n,
{
    n == 1 || (n > 1 && n % 2 == 0 && dyadic(n / 2))
}

// At any score/index cut a bitonic sequence has a single circular run of ones.
// Use a wrapped interval rather than integer remainder so that the split lemma
// needs only linear arithmetic, independently of the number of wires.
pub open spec fn run(n: int, start: int, count: int, i: int) -> bool {
    (start <= i < start + count) || (start <= i + n < start + count)
}

pub open spec fn half_layer(f: spec_fn(int) -> bool, h: int, high: bool) -> spec_fn(int) -> bool {
    |i: int|
        if high {
            f(i) || f(i + h)
        } else {
            f(i) && f(i + h)
        }
}

pub open spec fn merge_wire(f: spec_fn(int) -> bool, n: int, desc: bool, i: int) -> bool
    decreases n,
{
    if n <= 1 {
        f(i)
    } else {
        let h = n / 2;
        let left = i < h;
        merge_wire(
            half_layer(f, h, left == desc),
            h,
            desc,
            if left {
                i
            } else {
                i - h
            },
        )
    }
}

proof fn bitonic_merge(f: spec_fn(int) -> bool, n: int, start: int, count: int, desc: bool, i: int)
    requires
        dyadic(n),
        0 <= start < n,
        0 <= count <= n,
        0 <= i < n,
        forall|j: int| 0 <= j < n ==> #[trigger] f(j) == run(n, start, count, j),
    ensures
        merge_wire(f, n, desc, i) == (if desc {
            i < count
        } else {
            i >= n - count
        }),
    decreases n,
{
    if n > 1 {
        let h = n / 2;
        let high = (i < h) == desc;
        let g = half_layer(f, h, high);
        let a = if start >= h {
            start - h
        } else {
            start
        };
        let b = if high {
            if count < h {
                count
            } else {
                h
            }
        } else {
            if count < h {
                0
            } else {
                count - h
            }
        };
        assert forall|j: int| 0 <= j < h implies #[trigger] g(j) == run(h, a, b, j) by {
            assert(f(j) == run(n, start, count, j));
            assert(f(j + h) == run(n, start, count, j + h));
        }
        bitonic_merge(
            g,
            h,
            a,
            b,
            desc,
            if i < h {
                i
            } else {
                i - h
            },
        );
    }
}

pub open spec fn halves(left: spec_fn(int) -> bool, right: spec_fn(int) -> bool, h: int) -> spec_fn(
    int,
) -> bool {
    |j: int|
        if j < h {
            left(j)
        } else {
            right(j - h)
        }
}

pub open spec fn bitonic_sort(f: spec_fn(int) -> bool, base: int, n: int, desc: bool) -> spec_fn(
    int,
) -> bool
    decreases n,
{
    if n <= 1 {
        |i: int| f(base + i)
    } else {
        let g = halves(
            bitonic_sort(f, base, n / 2, true),
            bitonic_sort(f, base + n / 2, n / 2, false),
            n / 2,
        );
        |i: int| merge_wire(g, n, desc, i)
    }
}

pub open spec fn population(f: spec_fn(int) -> bool, base: int, n: int) -> int
    decreases n,
{
    if n <= 0 {
        0
    } else {
        population(f, base, n - 1) + if f(base + n - 1) {
            1int
        } else {
            0int
        }
    }
}

proof fn population_split(f: spec_fn(int) -> bool, base: int, l: int, r: int)
    requires
        l >= 0,
        r >= 0,
    ensures
        population(f, base, l + r) == population(f, base, l) + population(f, base + l, r),
    decreases r,
{
    if r > 0 {
        population_split(f, base, l, r - 1);
    }
}

pub proof fn lemma_bitonic_sort(f: spec_fn(int) -> bool, base: int, n: int, desc: bool, i: int)
    requires
        dyadic(n),
        n > 0,
        0 <= i < n,
    ensures
        0 <= population(f, base, n) <= n,
        bitonic_sort(f, base, n, desc)(i) == (if desc {
            i < population(f, base, n)
        } else {
            i >= n - population(f, base, n)
        }),
    decreases n,
{
    if n == 1 {
        reveal_with_fuel(population, 2);
    } else {
        let h = n / 2;
        lemma_bitonic_sort(f, base, h, true, 0);
        lemma_bitonic_sort(f, base + h, h, false, 0);
        population_split(f, base, h, h);
        let p = population(f, base, h);
        let q = population(f, base + h, h);
        let a = if q == 0 {
            0
        } else {
            n - q
        };
        let g = halves(bitonic_sort(f, base, h, true), bitonic_sort(f, base + h, h, false), h);
        assert forall|j: int| 0 <= j < n implies #[trigger] g(j) == run(n, a, p + q, j) by {
            if j < h {
                lemma_bitonic_sort(f, base, h, true, j);
            } else {
                lemma_bitonic_sort(f, base + h, h, false, j - h);
            }
        }
        bitonic_merge(g, n, a, p + q, desc, i);

    }
}

// At a cut, insertion keeps a true slot or shifts the preceding true slot
// right when the incoming element is above the cut. An empty slot is false.
pub open spec fn insertion_wire(f: spec_fn(int) -> bool, n: int, i: int) -> bool
    decreases n,
{
    n > 0 && (insertion_wire(f, n - 1, i) || (f(n - 1) && (i == 0 || insertion_wire(
        f,
        n - 1,
        i - 1,
    ))))
}

pub proof fn lemma_stable_insertion(f: spec_fn(int) -> bool, n: int, i: int)
    requires
        n >= 0,
        i >= 0,
    ensures
        population(f, 0, n) >= 0,
        insertion_wire(f, n, i) == (i < population(f, 0, n)),
    decreases n,
{
    if n > 0 {
        lemma_stable_insertion(f, n - 1, i);
        if i > 0 {
            lemma_stable_insertion(f, n - 1, i - 1);
        }
    }
}

pub open spec fn winner(a: (int, int), b: (int, int)) -> (int, int) {
    if better(b, a, true) {
        b
    } else {
        a
    }
}

pub proof fn lemma_argmax_combine(a: (int, int), b: (int, int), c: (int, int))
    ensures
        winner(winner(a, b), c) == winner(a, winner(b, c)),
        winner(a, b) == winner(b, a),
        better(winner(a, b), c, true) == (better(a, c, true) || better(b, c, true)),
{
}

// Each scan iteration and thread names a unique input. The inverse mapping
// is the quotient and remainder by the checked block stride.
pub proof fn lemma_tournament_coverage(c: &LargeTopKCert, block: int, i: int, row: int, thread: int)
    requires
        large_topk_valid(c),
        match c.plan {
            SelectionPlan::Tournament { block: b, .. } => b == block,
            _ => false,
        },
        0 <= i < c.n_inputs,
        row >= 0,
        0 <= thread < block,
    ensures
        0 <= i / block < c.n_inputs as int / block,
        0 <= i % block < block,
        i == (i / block) * block + i % block,
        i == row * block + thread ==> row == i / block && thread == i % block,
{
    use vstd::arithmetic::div_mod::*;
    let n = c.n_inputs as int;
    let d = block as int;
    lemma_fundamental_div_mod(i, d);
    lemma_mod_bound(i, d);
    lemma_div_is_ordered(0, i, d);
    lemma_div_is_ordered(i, n, d);
    lemma_fundamental_div_mod(n, d);
    if i / d == n / d {
        assert(d * (i / d) == d * (n / d));
    }
    if i == row * d + thread {
        assert(i == d * row + thread) by (nonlinear_arith)
            requires
                i == row * d + thread,
        ;
        lemma_fundamental_div_mod_converse(i, d, row, thread);
    }
    assert((i / d) * d == d * (i / d)) by (nonlinear_arith);
}

pub open spec fn butterfly_steps(s: Seq<u32>, n: int) -> bool
    decreases n,
{
    if n <= 1 {
        n == 1 && s.len() == 0
    } else {
        n % 2 == 0 && s.len() > 0 && s[0] == n / 2 && butterfly_steps(s.drop_first(), n / 2)
    }
}

// Unfold the shuffle tree from lane zero: each partner distance joins
// two adjacent equal subtrees. At a strict score/index cut, winner is OR.
pub open spec fn butterfly_cut(s: Seq<u32>, f: spec_fn(int) -> bool, base: int) -> bool
    decreases s.len(),
{
    if s.len() == 0 {
        f(base)
    } else {
        butterfly_cut(s.drop_first(), f, base) || butterfly_cut(s.drop_first(), f, base + s[0])
    }
}

proof fn butterfly_coverage(s: Seq<u32>, f: spec_fn(int) -> bool, base: int, n: int)
    requires
        butterfly_steps(s, n),
    ensures
        butterfly_cut(s, f, base) == (exists|j: int| base <= j < base + n && #[trigger] f(j)),
    decreases n,
{
    if n <= 1 {
        if f(base) {
            assert(exists|j: int| base <= j < base + n && #[trigger] f(j)) by {
                assert(f(base));
            }
        }
    } else {
        butterfly_coverage(s.drop_first(), f, base, n / 2);
        butterfly_coverage(s.drop_first(), f, base + n / 2, n / 2);
    }
}

// Each local scan takes the maximum over increasing indices, preserving
// the first index on ties. The two butterfly schedules cover exactly the
// threads of one warp and the warp winners of one block, respectively.
pub open spec fn tournament_cut(
    lanes: Seq<u32>,
    warps: Seq<u32>,
    block: int,
    n: int,
    f: spec_fn(int) -> bool,
) -> bool {
    let scan = |t: int| exists|j: int| 0 <= j < n && j % block == t && #[trigger] f(j);
    let warp = |w: int| butterfly_cut(lanes, scan, 32 * w);
    butterfly_cut(warps, warp, 0)
}

pub proof fn lemma_tournament_cut(
    lanes: Seq<u32>,
    warps: Seq<u32>,
    block: int,
    n: int,
    f: spec_fn(int) -> bool,
)
    requires
        block >= 32,
        block % 32 == 0,
        butterfly_steps(lanes, 32),
        butterfly_steps(warps, block / 32),
    ensures
        tournament_cut(lanes, warps, block, n, f) == (exists|j: int| 0 <= j < n && #[trigger] f(j)),
{
    let scan = |t: int| exists|j: int| 0 <= j < n && j % block == t && #[trigger] f(j);
    let warp = |w: int| butterfly_cut(lanes, scan, 32 * w);
    butterfly_coverage(warps, warp, 0, block / 32);
    if exists|j: int| 0 <= j < n && #[trigger] f(j) {
        let j = choose|j: int| 0 <= j < n && #[trigger] f(j);
        vstd::arithmetic::div_mod::lemma_mod_bound(j, block);
        let t = j % block;
        let w = t / 32;
        assert(scan(t));
        butterfly_coverage(lanes, scan, 32 * w, 32);
        assert(32 * w <= t < 32 * w + 32);
        assert(warp(w));
        assert(0 <= w < block / 32);
    } else if butterfly_cut(warps, warp, 0) {
        let w = choose|w: int| 0 <= w < block / 32 && #[trigger] warp(w);
        butterfly_coverage(lanes, scan, 32 * w, 32);
        let t = choose|t: int| 32 * w <= t < 32 * w + 32 && #[trigger] scan(t);
        assert(false);
    }
}

fn check_steps(s: &Vec<u32>, pos: usize, n: u32) -> (ok: bool)
    ensures
        ok ==> pos <= s.len() && butterfly_steps(s@.skip(pos as int), n as int),
    decreases n,
{
    if n <= 1 {
        return n == 1 && pos == s.len();
    }
    if n % 2 != 0 || pos >= s.len() || s[pos] != n / 2 {
        return false;
    }
    assert(s@.skip(pos as int).drop_first() =~= s@.skip(pos + 1));
    check_steps(s, pos + 1, n / 2)
}

// Consume the schedule backwards: stride 1,2,...,width/2, then the
// preceding stage. This is exactly the postorder of the parallel merges.
pub open spec fn bitonic_schedule(s: Seq<BitonicLayer>, width: int, stride: int) -> bool
    decreases s.len(),
{
    if s.len() == 0 {
        width == 1 && stride == 1
    } else {
        let layer = s.last();
        &&& width > 1 && width % 2 == 0 && 0 < stride <= width / 2
        &&& layer.width == width && layer.mask == width - 1 && layer.stride == stride
        &&& if stride == width / 2 {
            bitonic_schedule(s.drop_last(), width / 2, 1)
        } else {
            bitonic_schedule(s.drop_last(), width, 2 * stride)
        }
    }
}

fn check_schedule(s: &Vec<BitonicLayer>, len: usize, width: u32, stride: u32) -> (ok: bool)
    requires
        len <= s.len(),
        len <= 91,
    ensures
        ok ==> bitonic_schedule(s@.take(len as int), width as int, stride as int) && dyadic(
            width as int,
        ),
    decreases len,
{
    if len == 0 {
        return width == 1 && stride == 1;
    }
    let layer = &s[len - 1];
    if width <= 1 || width % 2 != 0 || stride == 0 || stride > width / 2 || layer.width != width
        || layer.stride != stride || layer.mask != width - 1 {
        return false;
    }
    assert(s@.take(len as int).drop_last() =~= s@.take(len - 1));
    if stride == width / 2 {
        check_schedule(s, len - 1, width / 2, 1)
    } else {
        check_schedule(s, len - 1, width, 2 * stride)
    }
}

pub open spec fn large_topk_valid(c: &LargeTopKCert) -> bool {
    &&& 0 < c.k <= c.n_inputs && c.min_index_ties
    &&& c.output_indices@.len() == c.k
    &&& forall|i: int| 0 <= i < c.k ==> #[trigger] c.output_indices@[i] == i
    &&& match c.plan {
        SelectionPlan::Bitonic { layers } => c.n_inputs <= 8192 && dyadic(c.n_inputs as int)
            && bitonic_schedule(layers@, c.n_inputs as int, 1),
        SelectionPlan::Tournament { block, scan_stride, lane_steps, warp_steps } => c.k == 1 && 32
            <= block <= 1024 && block % 32 == 0 && scan_stride == block && c.n_inputs % block == 0
            && butterfly_steps(lane_steps@, 32) && butterfly_steps(warp_steps@, block as int / 32),
        SelectionPlan::Insertion { first_slot, shift, input_step } => first_slot == c.k - 1 && shift
            == 1 && input_step == 1,
    }
}

pub fn check_large_topk(c: &LargeTopKCert) -> (ok: bool)
    ensures
        ok ==> large_topk_valid(c),
{
    if c.k == 0 || c.k > c.n_inputs || !c.min_index_ties || c.output_indices.len() != c.k as usize {
        return false;
    }
    let mut i = 0usize;
    while i < c.output_indices.len()
        invariant
            i <= c.output_indices.len(),
            c.output_indices.len() == c.k,
            forall|j: int| 0 <= j < i ==> #[trigger] c.output_indices@[j] == j,
        decreases c.output_indices.len() - i,
    {
        if c.output_indices[i] != i as u32 {
            return false;
        }
        i += 1;
    }
    match &c.plan {
        SelectionPlan::Bitonic { layers } => {
            assert(layers@.take(layers@.len() as int) =~= layers@);
            c.n_inputs <= 8192 && layers.len() <= 91 && check_schedule(
                layers,
                layers.len(),
                c.n_inputs,
                1,
            )
        },
        SelectionPlan::Tournament { block, scan_stride, lane_steps, warp_steps } => {
            assert(lane_steps@.skip(0) =~= lane_steps@);
            assert(warp_steps@.skip(0) =~= warp_steps@);
            c.k == 1 && *block >= 32 && *block <= 1024 && *block % 32 == 0 && *scan_stride == *block
                && c.n_inputs % *block == 0 && check_steps(lane_steps, 0, 32) && check_steps(
                warp_steps,
                0,
                *block / 32,
            )
        },
        SelectionPlan::Insertion { first_slot, shift, input_step } => *first_slot == c.k - 1
            && *shift == 1 && *input_step == 1,
    }
}

/// Interpret each comparator against a score/index cut. OR routes the better
/// item and AND routes the worse one, including the original-index tie rule.
pub proof fn lemma_large_topk_cut(c: &LargeTopKCert, v: Seq<(int, int)>, cut: (int, int), i: int)
    requires
        large_topk_valid(c),
        0 <= i < c.k,
        c.k <= v.len() <= c.n_inputs,
    ensures
        ({
            let f = |j: int| better(v[j], cut, true);
            let wire = c.output_indices@[i] as int;
            match c.plan {
                SelectionPlan::Bitonic { .. } => v.len() == c.n_inputs ==> bitonic_sort(
                    f,
                    0,
                    c.n_inputs as int,
                    true,
                )(wire) == (i < population(f, 0, v.len() as int)),
                SelectionPlan::Insertion { .. } => insertion_wire(f, v.len() as int, wire) == (i
                    < population(f, 0, v.len() as int)),
                SelectionPlan::Tournament { block, lane_steps, warp_steps, .. } => wire == 0 && (
                v.len() == c.n_inputs ==> tournament_cut(
                    lane_steps@,
                    warp_steps@,
                    block as int,
                    c.n_inputs as int,
                    f,
                ) == (exists|j: int| 0 <= j < v.len() && #[trigger] f(j))),
            }
        }),
{
    let f = |j: int| better(v[j], cut, true);
    assert(c.output_indices@[i] == i);
    match c.plan {
        SelectionPlan::Bitonic { .. } => lemma_bitonic_sort(f, 0, c.n_inputs as int, true, i),
        SelectionPlan::Insertion { .. } => lemma_stable_insertion(f, v.len() as int, i),
        SelectionPlan::Tournament { block, lane_steps, warp_steps, .. } => lemma_tournament_cut(
            lane_steps@,
            warp_steps@,
            block as int,
            c.n_inputs as int,
            f,
        ),
    }
}

/// A lifted value and an exact derivation against a checker-constructed reference.
#[derive(Debug)]
pub struct Equation {
    pub actual: TensorExpr,
    pub witness: FuncProof,
}

fn equation(row: &Equation, reference: &TensorExpr) -> (ok: bool)
    ensures
        ok ==> equivalent(&row.actual, reference),
{
    check_equivalence(&row.actual, reference, &row.witness)
}

pub open spec fn app(op: CoreUnaryOp, x: TensorExpr) -> TensorExpr {
    TensorExpr::Unary(op, Box::new(x))
}

pub open spec fn pair(op: CoreBinOp, x: TensorExpr, y: TensorExpr) -> TensorExpr {
    TensorExpr::Binary(op, Box::new(x), Box::new(y))
}

pub open spec fn sum_expr(id: u32, lo: i64, hi: i64, body: TensorExpr) -> TensorExpr {
    TensorExpr::ReduceSum { var_id: id, lo, hi, body: Box::new(body) }
}

fn sum(id: u32, lo: i64, hi: i64, body: TensorExpr) -> (r: TensorExpr)
    ensures
        r == sum_expr(id, lo, hi, body),
{
    TensorExpr::ReduceSum { var_id: id, lo, hi, body: Box::new(body) }
}

pub open spec fn flat(row: TensorExpr, width: u32, column: TensorExpr) -> TensorExpr {
    pair(
        CoreBinOp::Add,
        pair(CoreBinOp::Mul, row, TensorExpr::Const(CoreRat { num: width as i128, den: 1 })),
        column,
    )
}

fn flatten(row: TensorExpr, width: u32, column: TensorExpr) -> (r: TensorExpr)
    ensures
        r == flat(row, width, column),
{
    binary(CoreBinOp::Add, binary(CoreBinOp::Mul, row, integer(width as i64)), column)
}

/// One online update for a nonempty selected tile. Atoms 0..3 are prior max, denominator,
/// numerator and token. Buffer 0 is selected[token,rank], buffers 1 and 2 are score and
/// projected value indexed by the selected page. Rank is bound as atom 4.
#[derive(Debug)]
pub struct PagedAttentionRecurrenceCert {
    pub ranks: u32,
    pub m_next: Equation,
    pub alpha: Equation,
    pub l_next: Equation,
    pub o_next: Equation,
    pub output: Equation,
    /// Split execution emits normalized values and a natural-log mass.
    pub log_sum_exp: Option<Box<Equation>>,
}

#[verifier::opaque]
pub open spec fn attention_model(n: u32) -> (
    TensorExpr,
    TensorExpr,
    TensorExpr,
    TensorExpr,
    TensorExpr,
) {
    let page = app(CoreUnaryOp::Load(0), flat(TensorExpr::Atom(3), n, TensorExpr::Atom(4)));
    let score = app(CoreUnaryOp::Load(1), page);
    let value = app(CoreUnaryOp::Load(2), page);
    let tile_max = TensorExpr::ReduceMax { var_id: 4, lo: 0, hi: n as i64, body: Box::new(score) };
    let m = pair(CoreBinOp::Max, TensorExpr::Atom(0), tile_max);
    let alpha = app(CoreUnaryOp::Exp, pair(CoreBinOp::Sub, TensorExpr::Atom(0), m));
    let w = app(CoreUnaryOp::Exp, pair(CoreBinOp::Sub, score, m));
    let l = pair(
        CoreBinOp::Add,
        pair(CoreBinOp::Mul, alpha, TensorExpr::Atom(1)),
        sum_expr(4, 0, n as i64, w),
    );
    let o = pair(
        CoreBinOp::Add,
        pair(CoreBinOp::Mul, alpha, TensorExpr::Atom(2)),
        sum_expr(4, 0, n as i64, pair(CoreBinOp::Mul, w, value)),
    );
    (m, alpha, l, o, pair(CoreBinOp::Div, o, l))
}

fn attention_targets(n: u32) -> (r: (TensorExpr, TensorExpr, TensorExpr, TensorExpr, TensorExpr))
    ensures
        r == attention_model(n),
{
    proof {
        reveal(attention_model);
    }
    let page = unary(CoreUnaryOp::Load(0), flatten(TensorExpr::Atom(3), n, TensorExpr::Atom(4)));
    let score = unary(CoreUnaryOp::Load(1), dup_expr(&page));
    let value = unary(CoreUnaryOp::Load(2), page);
    let tile_max = TensorExpr::ReduceMax {
        var_id: 4,
        lo: 0,
        hi: n as i64,
        body: Box::new(dup_expr(&score)),
    };
    let m = binary(CoreBinOp::Max, TensorExpr::Atom(0), tile_max);
    let alpha = unary(CoreUnaryOp::Exp, binary(CoreBinOp::Sub, TensorExpr::Atom(0), dup_expr(&m)));
    let w = unary(CoreUnaryOp::Exp, binary(CoreBinOp::Sub, score, dup_expr(&m)));
    let l = binary(
        CoreBinOp::Add,
        binary(CoreBinOp::Mul, dup_expr(&alpha), TensorExpr::Atom(1)),
        sum(4, 0, n as i64, dup_expr(&w)),
    );
    let o = binary(
        CoreBinOp::Add,
        binary(CoreBinOp::Mul, dup_expr(&alpha), TensorExpr::Atom(2)),
        sum(4, 0, n as i64, binary(CoreBinOp::Mul, w, value)),
    );
    let output = binary(CoreBinOp::Div, dup_expr(&o), dup_expr(&l));
    (m, alpha, l, o, output)
}

pub open spec fn attention_valid(c: &PagedAttentionRecurrenceCert) -> bool {
    let (m, alpha, l, o, out) = attention_model(c.ranks);
    let lse = pair(CoreBinOp::Add, m, app(CoreUnaryOp::Log, l));
    (match c.log_sum_exp {
        Some(eq) => equivalent(&eq.actual, &lse),
        None => true,
    }) && c.ranks > 0 && equivalent(&c.m_next.actual, &m) && equivalent(&c.alpha.actual, &alpha)
        && equivalent(&c.l_next.actual, &l) && equivalent(&c.o_next.actual, &o) && equivalent(
        &c.output.actual,
        &out,
    )
}

pub fn check_paged_attention(c: &PagedAttentionRecurrenceCert) -> (ok: bool)
    ensures
        ok ==> attention_valid(c),
{
    if c.ranks == 0 {
        return false;
    }
    let (m, alpha, l, o, out) = attention_targets(c.ranks);
    if let Some(lse) = &c.log_sum_exp {
        let target = binary(CoreBinOp::Add, dup_expr(&m), unary(CoreUnaryOp::Log, dup_expr(&l)));
        if !equation(lse, &target) {
            return false;
        }
    }
    equation(&c.m_next, &m) && equation(&c.alpha, &alpha) && equation(&c.l_next, &l) && equation(
        &c.o_next,
        &o,
    ) && equation(&c.output, &out)
}

/// Chunk equations for one output column. Buffers 0..6 are U, W, S, Q, p, A and K_tail.
/// Atoms 0 and 3 select the token and state row, 1 and 2 bind the dot products, and 4
/// is the decay. Cast tag 16 denotes the specified rounding operator B.
#[derive(Debug)]
pub struct ChunkedWyRecurrenceCert {
    pub state_width: u32,
    pub chunk_width: u32,
    pub v_new: Equation,
    pub prior: Equation,
    pub output: Equation,
    pub s_next: Equation,
}

pub open spec fn state_dot_model(matrix: u32, row: u32, d: u32) -> TensorExpr {
    let x = app(CoreUnaryOp::Load(matrix), flat(TensorExpr::Atom(row), d, TensorExpr::Atom(1)));
    let s = app(CoreUnaryOp::Cast(16), app(CoreUnaryOp::Load(2), TensorExpr::Atom(1)));
    sum_expr(1, 0, d as i64, pair(CoreBinOp::Mul, x, s))
}

fn state_dot(matrix: u32, row: u32, d: u32) -> (r: TensorExpr)
    ensures
        r == state_dot_model(matrix, row, d),
{
    let x = unary(
        CoreUnaryOp::Load(matrix),
        flatten(TensorExpr::Atom(row), d, TensorExpr::Atom(1)),
    );
    let s = unary(CoreUnaryOp::Cast(16), unary(CoreUnaryOp::Load(2), TensorExpr::Atom(1)));
    sum(1, 0, d as i64, binary(CoreBinOp::Mul, x, s))
}

pub open spec fn new_value_model(row: u32, d: u32) -> TensorExpr {
    app(
        CoreUnaryOp::Cast(16),
        pair(
            CoreBinOp::Sub,
            app(CoreUnaryOp::Load(0), TensorExpr::Atom(row)),
            state_dot_model(1, row, d),
        ),
    )
}

fn new_value(row: u32, d: u32) -> (r: TensorExpr)
    ensures
        r == new_value_model(row, d),
{
    unary(
        CoreUnaryOp::Cast(16),
        binary(
            CoreBinOp::Sub,
            unary(CoreUnaryOp::Load(0), TensorExpr::Atom(row)),
            state_dot(1, row, d),
        ),
    )
}

pub open spec fn value_dot_model(matrix: u32, row: u32, d: u32, n: u32) -> TensorExpr {
    let x = app(CoreUnaryOp::Load(matrix), flat(TensorExpr::Atom(row), n, TensorExpr::Atom(2)));
    sum_expr(2, 0, n as i64, pair(CoreBinOp::Mul, x, new_value_model(2, d)))
}

fn value_dot(matrix: u32, row: u32, d: u32, n: u32) -> (r: TensorExpr)
    ensures
        r == value_dot_model(matrix, row, d, n),
{
    let x = unary(
        CoreUnaryOp::Load(matrix),
        flatten(TensorExpr::Atom(row), n, TensorExpr::Atom(2)),
    );
    sum(2, 0, n as i64, binary(CoreBinOp::Mul, x, new_value(2, d)))
}

#[verifier::opaque]
pub open spec fn wy_model(d: u32, n: u32) -> (TensorExpr, TensorExpr, TensorExpr, TensorExpr) {
    let gain = app(CoreUnaryOp::Exp, app(CoreUnaryOp::Load(4), TensorExpr::Atom(0)));
    let prior = app(CoreUnaryOp::Cast(16), pair(CoreBinOp::Mul, gain, state_dot_model(3, 0, d)));
    let out = app(CoreUnaryOp::Cast(16), pair(CoreBinOp::Add, prior, value_dot_model(5, 0, d, n)));
    let decayed = pair(
        CoreBinOp::Mul,
        TensorExpr::Atom(4),
        app(CoreUnaryOp::Load(2), TensorExpr::Atom(3)),
    );
    (new_value_model(0, d), prior, out, pair(CoreBinOp::Add, decayed, value_dot_model(6, 3, d, n)))
}

fn wy_targets(d: u32, n: u32) -> (r: (TensorExpr, TensorExpr, TensorExpr, TensorExpr))
    ensures
        r == wy_model(d, n),
{
    proof {
        reveal(wy_model);
    }
    let gain = unary(CoreUnaryOp::Exp, unary(CoreUnaryOp::Load(4), TensorExpr::Atom(0)));
    let prior = unary(CoreUnaryOp::Cast(16), binary(CoreBinOp::Mul, gain, state_dot(3, 0, d)));
    let out = unary(
        CoreUnaryOp::Cast(16),
        binary(CoreBinOp::Add, dup_expr(&prior), value_dot(5, 0, d, n)),
    );
    let decayed = binary(
        CoreBinOp::Mul,
        TensorExpr::Atom(4),
        unary(CoreUnaryOp::Load(2), TensorExpr::Atom(3)),
    );
    (new_value(0, d), prior, out, binary(CoreBinOp::Add, decayed, value_dot(6, 3, d, n)))
}

pub open spec fn wy_valid(c: &ChunkedWyRecurrenceCert) -> bool {
    let (v, prior, out, s) = wy_model(c.state_width, c.chunk_width);
    c.state_width > 0 && c.chunk_width > 0 && equivalent(&c.v_new.actual, &v) && equivalent(
        &c.prior.actual,
        &prior,
    ) && equivalent(&c.output.actual, &out) && equivalent(&c.s_next.actual, &s)
}

pub fn check_chunked_wy(c: &ChunkedWyRecurrenceCert) -> (ok: bool)
    ensures
        ok ==> wy_valid(c),
{
    if c.state_width == 0 || c.chunk_width == 0 {
        return false;
    }
    let (v, prior, out, s) = wy_targets(c.state_width, c.chunk_width);
    equation(&c.v_new, &v) && equation(&c.prior, &prior) && equation(&c.output, &out) && equation(
        &c.s_next,
        &s,
    )
}

#[derive(Debug,Copy,Clone,PartialEq,Eq)]
pub enum MmaFormat {
    Bf16,
    E4m3,
}

/// One ordered m16n8 fragment of the flattened K loop.
#[derive(Debug)]
pub struct MmaFragment {
    pub k_start: u32,
    pub format: MmaFormat,
    pub lhs_scale_group: u32,
    pub rhs_scale_group: u32,
}

/// Scalar projection of a grouped dot product. Buffers 0 and 1 hold the operand slices;
/// 2 and 3 hold one scale per group. Atom 0 binds the K coordinate. Cast tags 16 and 8
/// distinguish BF16 and E4M3 input conversions. Rounding of the accumulator is separate.
#[derive(Debug)]
pub struct GroupedMmaTileCert {
    pub k: u32,
    pub group_size: u32,
    pub format: MmaFormat,
    pub fragments: Vec<MmaFragment>,
    pub result: Equation,
}

pub open spec fn fragment_offset(format: MmaFormat, i: int) -> int {
    match format {
        MmaFormat::Bf16 => i * 16,
        MmaFormat::E4m3 => i * 32,
    }
}

pub open spec fn fragment_valid(c: &GroupedMmaTileCert, i: int) -> bool {
    let f = c.fragments@[i];
    let lo = fragment_offset(c.format, i);
    let hi = fragment_offset(c.format, i + 1);
    &&& f.format == c.format
    &&& f.k_start == lo
    &&& lo / (c.group_size as int) == (hi - 1) / (c.group_size as int)
    &&& f.lhs_scale_group == lo / (c.group_size as int)
    &&& f.rhs_scale_group == f.lhs_scale_group
}

#[verifier::opaque]
pub open spec fn mma_term(format: MmaFormat, g: int) -> TensorExpr {
    let cast = CoreUnaryOp::Cast(
        if matches!(format,MmaFormat::Bf16) {
            16
        } else {
            8
        },
    );
    let group = TensorExpr::Const(CoreRat { num: g as i128, den: 1 });
    let a = app(cast, app(CoreUnaryOp::Load(0), TensorExpr::Atom(0)));
    let b = app(cast, app(CoreUnaryOp::Load(1), TensorExpr::Atom(0)));
    let scales = pair(
        CoreBinOp::Mul,
        app(CoreUnaryOp::Load(2), group),
        app(CoreUnaryOp::Load(3), group),
    );
    pair(CoreBinOp::Mul, pair(CoreBinOp::Mul, a, b), scales)
}

fn fragment_body(format: MmaFormat, g: u32) -> (r: TensorExpr)
    ensures
        r == mma_term(format, g as int),
{
    proof {
        reveal(mma_term);
    }
    let cast = CoreUnaryOp::Cast(
        if matches!(format,MmaFormat::Bf16) {
            16
        } else {
            8
        },
    );
    let a = unary(cast, unary(CoreUnaryOp::Load(0), TensorExpr::Atom(0)));
    let b = unary(cast, unary(CoreUnaryOp::Load(1), TensorExpr::Atom(0)));
    let scales = binary(
        CoreBinOp::Mul,
        unary(CoreUnaryOp::Load(2), integer(g as i64)),
        unary(CoreUnaryOp::Load(3), integer(g as i64)),
    );
    binary(CoreBinOp::Mul, binary(CoreBinOp::Mul, a, b), scales)
}

/// Independent per-coordinate contraction, with no fragment or loop structure.
pub open spec fn contract_sum(format: MmaFormat, size: int, n: int, env: MathEnv) -> SpecRat
    decreases n,
{
    if n <= 0 {
        rat_zero()
    } else {
        rat_add(
            contract_sum(format, size, n - 1, env),
            eval_math(&mma_term(format, (n - 1) / size), env_bind(env, 0, n - 1)),
        )
    }
}

proof fn group_slice(format: MmaFormat, size: int, lo: int, hi: int, env: MathEnv)
    requires
        math_env_wf(env),
        0 < size,
        0 <= lo <= hi,
        rat_wf(contract_sum(format, size, lo, env)),
        lo < hi ==> lo / size == (hi - 1) / size,
    ensures
        rat_wf(contract_sum(format, size, hi, env)),
        rat_eq(
            rat_add(
                contract_sum(format, size, lo, env),
                eval_reduce_sum(0, lo, hi, mma_term(format, lo / size), env),
            ),
            contract_sum(format, size, hi, env),
        ),
    decreases hi - lo,
{
    let initial = contract_sum(format, size, lo, env);
    if lo == hi {
        lemma_rat_add_zero(initial);
        return;
    }
    let k = hi - 1;
    if k > lo {
        lemma_div_is_ordered(lo, k - 1, size);
        lemma_div_is_ordered(k - 1, k, size);
    }
    group_slice(format, size, lo, k, env);
    let body = mma_term(format, lo / size);
    assert forall|i: int| lo <= i < hi implies expr_wf(&body, #[trigger] env_bind(env, 0, i)) by {
        reveal(mma_term);
        reveal_with_fuel(expr_wf, 6);
    }
    lemma_reduce_sum_val_wf(0, lo, k, body, env);
    lemma_env_bind_wf(env, 0, k);
    lemma_eval_math_wf(&body, env_bind(env, 0, k));
    let partial = eval_reduce_sum(0, lo, k, body, env);
    let term = eval_math(&body, env_bind(env, 0, k));
    lemma_rat_add_assoc(initial, partial, term);
    lemma_rat_eq_sym(
        rat_add(rat_add(initial, partial), term),
        rat_add(initial, rat_add(partial, term)),
    );
    lemma_rat_add_congr(rat_add(initial, partial), contract_sum(format, size, k, env), term, term);
    lemma_rat_eq_trans(
        rat_add(initial, rat_add(partial, term)),
        rat_add(rat_add(initial, partial), term),
        contract_sum(format, size, hi, env),
    );
}

pub open spec fn contraction(c: &GroupedMmaTileCert, e: &TensorExpr, n: int) -> bool {
    forall|env: MathEnv| #[trigger]
        math_env_wf(env) ==> expr_wf(e, env) && rat_wf(
            contract_sum(c.format, c.group_size as int, n, env),
        ) && rat_eq(eval_math(e, env), contract_sum(c.format, c.group_size as int, n, env))
}

pub open spec fn mma_valid(c: &GroupedMmaTileCert) -> bool {
    &&& c.k > 0 && c.group_size > 0
    &&& c.k == fragment_offset(c.format, c.fragments@.len() as int)
    &&& forall|i: int| 0 <= i < c.fragments@.len() ==> #[trigger] fragment_valid(c, i)
    &&& forall|env: MathEnv| #[trigger]
        math_env_wf(env) && expr_wf(&c.result.actual, env) ==> rat_eq(
            eval_math(&c.result.actual, env),
            contract_sum(c.format, c.group_size as int, c.k as int, env),
        )
}

fn mma_target(c: &GroupedMmaTileCert) -> (out: Option<TensorExpr>)
    ensures
        match out {
            Some(r) => c.k > 0 && c.group_size > 0 && c.k == fragment_offset(
                c.format,
                c.fragments@.len() as int,
            ) && (forall|i: int| 0 <= i < c.fragments@.len() ==> #[trigger] fragment_valid(c, i))
                && contraction(c, &r, c.k as int),
            None => true,
        },
{
    if c.k == 0 || c.group_size == 0 {
        return None;
    }
    let mut i = 0usize;
    let mut start = 0u32;
    let mut acc = integer(0);
    while i < c.fragments.len()
        invariant
            i <= c.fragments.len(),
            c.k > 0,
            c.group_size > 0,
            start <= c.k,
            start == fragment_offset(c.format, i as int),
            forall|j: int| 0 <= j < i ==> #[trigger] fragment_valid(c, j),
            contraction(c, &acc, start as int),
        decreases c.fragments.len() - i,
    {
        let f = &c.fragments[i];
        let width = match (c.format, f.format) {
            (MmaFormat::Bf16, MmaFormat::Bf16) => 16u32,
            (MmaFormat::E4m3, MmaFormat::E4m3) => 32u32,
            _ => return None,
        };
        if f.k_start != start || c.k - start < width {
            return None;
        }
        let end = start + width;
        let g = start / c.group_size;
        if (end - 1) / c.group_size != g || f.lhs_scale_group != g || f.rhs_scale_group != g {
            return None;
        }
        assert(fragment_valid(c, i as int));
        let body = fragment_body(f.format, g);
        let tile = sum(0, start as i64, end as i64, dup_expr(&body));
        let next = binary(CoreBinOp::Add, dup_expr(&acc), dup_expr(&tile));
        proof {
            assert forall|env: MathEnv| #[trigger] math_env_wf(env) implies expr_wf(&next, env)
                && rat_wf(contract_sum(c.format, c.group_size as int, end as int, env)) && rat_eq(
                eval_math(&next, env),
                contract_sum(c.format, c.group_size as int, end as int, env),
            ) by {
                assert forall|j: int| start <= j < end implies expr_wf(
                    &body,
                    #[trigger] env_bind(env, 0, j),
                ) by {
                    reveal(mma_term);
                    reveal_with_fuel(expr_wf, 6);
                }
                assert(expr_wf(&tile, env));
                assert(expr_wf(&acc, env));
                assert(expr_wf(&next, env)) by {
                    reveal_with_fuel(expr_wf, 2);
                }
                lemma_eval_math_wf(&tile, env);
                lemma_eval_math_wf(&acc, env);
                let prev = contract_sum(c.format, c.group_size as int, start as int, env);
                group_slice(c.format, c.group_size as int, start as int, end as int, env);
                lemma_rat_add_congr(
                    eval_math(&acc, env),
                    prev,
                    eval_math(&tile, env),
                    eval_math(&tile, env),
                );
                lemma_rat_eq_trans(
                    eval_math(&next, env),
                    rat_add(prev, eval_math(&tile, env)),
                    contract_sum(c.format, c.group_size as int, end as int, env),
                );
            }
        }
        acc = next;
        start = end;
        i += 1;
    }
    if start != c.k {
        return None;
    }
    Some(acc)
}

pub fn check_grouped_mma(c: &GroupedMmaTileCert) -> (ok: bool)
    ensures
        ok ==> mma_valid(c),
{
    let target = match mma_target(c) {
        Some(t) => t,
        None => return false,
    };
    if !equation(&c.result, &target) {
        return false;
    }
    proof {
        assert forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_wf(&c.result.actual, env) implies rat_eq(
            eval_math(&c.result.actual, env),
            contract_sum(c.format, c.group_size as int, c.k as int, env),
        ) by {
            lemma_eval_math_wf(&c.result.actual, env);
            lemma_eval_math_wf(&target, env);
            lemma_rat_eq_trans(
                eval_math(&c.result.actual, env),
                eval_math(&target, env),
                contract_sum(c.format, c.group_size as int, c.k as int, env),
            );
        }
    }
    true
}

#[derive(Debug)]
pub enum SpecializedCert {
    TopKNetwork(TopKNetworkCert),
    LargeTopK(LargeTopKCert),
    PagedAttention(PagedAttentionRecurrenceCert),
    ChunkedWy(ChunkedWyRecurrenceCert),
    GroupedMma(GroupedMmaTileCert),
}

#[derive(Debug)]
pub struct FuncEquivCert {
    pub site_id: u32,
    pub lhs: TensorExpr,
    pub rhs: TensorExpr,
    pub witness: FuncProof,
}

#[derive(Debug)]
pub struct BatchFuncCert {
    pub stores: Vec<FuncEquivCert>,
    pub specialized: Vec<SpecializedCert>,
}

pub open spec fn specialized_valid(c: &SpecializedCert) -> bool {
    match *c {
        SpecializedCert::TopKNetwork(t) => topk_valid(&t),
        SpecializedCert::LargeTopK(t) => large_topk_valid(&t),
        SpecializedCert::PagedAttention(t) => attention_valid(&t),
        SpecializedCert::ChunkedWy(t) => wy_valid(&t),
        SpecializedCert::GroupedMma(t) => mma_valid(&t),
    }
}

pub open spec fn spec_batch_func_valid(c: &BatchFuncCert) -> bool {
    &&& c.stores@.len() + c.specialized@.len() > 0
    &&& forall|i: int|
        0 <= i < c.stores@.len() ==> equivalent(&(#[trigger] c.stores@[i]).lhs, &c.stores@[i].rhs)
    &&& forall|i: int|
        0 <= i < c.specialized@.len() ==> specialized_valid(&#[trigger] c.specialized@[i])
}

/// Returns the number of checked stores plus structured certificates. Only exact witnesses
/// may discharge a store; numerical enclosures must be checked separately.
pub fn check_batch_func_cert(cert: &BatchFuncCert) -> (res: Result<usize, CheckRejection>)
    ensures
        res.is_ok() ==> spec_batch_func_valid(cert) && res->Ok_0 == cert.stores@.len()
            + cert.specialized@.len(),
{
    let count = match cert.stores.len().checked_add(cert.specialized.len()) {
        Some(n) if n > 0 => n,
        _ => return Err(
            reject(
                RejectVerdict::Fail,
                CheckDomain::Functional,
                0,
                RejectCode::OutputCoverageIncomplete,
            ),
        ),
    };
    let mut i = 0usize;
    while i < cert.stores.len()
        invariant
            i <= cert.stores.len(),
            forall|j: int|
                0 <= j < i ==> equivalent(&(#[trigger] cert.stores@[j]).lhs, &cert.stores@[j].rhs),
        decreases cert.stores.len() - i,
    {
        let s = &cert.stores[i];
        if !check_equivalence(&s.lhs, &s.rhs, &s.witness) {
            return Err(
                reject(
                    RejectVerdict::Fail,
                    CheckDomain::Functional,
                    s.site_id,
                    RejectCode::OutputValueMismatch,
                ),
            );
        }
        i += 1;
    }
    i = 0;
    while i < cert.specialized.len()
        invariant
            i <= cert.specialized.len(),
            forall|j: int| 0 <= j < i ==> specialized_valid(&#[trigger] cert.specialized@[j]),
        decreases cert.specialized.len() - i,
    {
        let ok = match &cert.specialized[i] {
            SpecializedCert::TopKNetwork(t) => check_topk_network(t),
            SpecializedCert::LargeTopK(t) => check_large_topk(t),
            SpecializedCert::PagedAttention(t) => check_paged_attention(t),
            SpecializedCert::ChunkedWy(t) => check_chunked_wy(t),
            SpecializedCert::GroupedMma(t) => check_grouped_mma(t),
        };
        if !ok || i > u32::MAX as usize {
            return Err(
                reject(
                    RejectVerdict::Fail,
                    CheckDomain::Functional,
                    if i > u32::MAX as usize {
                        u32::MAX
                    } else {
                        i as u32
                    },
                    RejectCode::WitnessMismatch,
                ),
            );
        }
        i += 1;
    }
    Ok(count)
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;
    use CoreBinOp::{Add, Div, Max, Min, Mul, Sub};
    use CoreUnaryOp::{Cast, Exp, Load, Neg, Rsqrt, Sigmoid, Silu, Sqrt};
    use FuncRewriteStep::*;
    use TensorExpr::Atom;

    fn expansion(x: TensorExpr, negative: bool) -> TensorExpr {
        let exponent = if negative { unary(Neg, x) } else { x };
        binary(
            Div,
            integer(1),
            binary(Add, integer(1), unary(Exp, exponent)),
        )
    }

    #[test]
    fn swiglu_and_sigmoid_require_the_negative_exponent() {
        let lhs = binary(Mul, unary(Silu, Atom(1)), Atom(2));
        let proof = Congruence {
            op: FuncOp::Binary(Mul),
            child_proofs: vec![SiluExpand { x: Atom(1) }, CanonEq],
        };
        for negative in [true, false] {
            let inv = expansion(Atom(1), negative);
            assert_eq!(
                check_func_proof(
                    &unary(Sigmoid, Atom(1)),
                    &inv,
                    &SigmoidExpand { x: Atom(1) }
                ),
                negative
            );
            let rhs = binary(Mul, binary(Mul, Atom(1), inv), Atom(2));
            assert_eq!(check_func_proof(&lhs, &rhs, &proof), negative);
        }
    }

    #[test]
    fn exp_product_requires_identical_arguments_and_composes_exactly() {
        let a = || binary(Sub, Atom(1), Atom(2));
        let sum = unary(Exp, binary(Add, a(), Atom(2)));
        let product = binary(Mul, unary(Exp, a()), unary(Exp, Atom(2)));
        let expand = || ExpAddMul { a: a(), b: Atom(2) };
        assert!(check_func_proof(&sum, &product, &expand()));
        assert!(!check_func_proof(
            &sum,
            &product,
            &ExpAddMul { a: a(), b: Atom(9) }
        ));
        assert!(check_func_proof(
            &product,
            &sum,
            &Sym {
                inner: Box::new(expand())
            }
        ));
        assert!(check_func_proof(
            &sum,
            &product,
            &Trans {
                mid: dup_expr(&sum),
                left: Box::new(CanonEq),
                right: Box::new(expand())
            }
        ));
        let bad_mid = binary(Div, integer(0), integer(0));
        assert!(!check_func_proof(
            &integer(0),
            &integer(0),
            &Trans {
                mid: bad_mid,
                left: Box::new(CanonEq),
                right: Box::new(CanonEq)
            }
        ));
    }

    fn square(x: TensorExpr) -> TensorExpr {
        let v = unary(Load(1), x);
        binary(Mul, dup_expr(&v), v)
    }

    fn tree(op: CoreBinOp, labels: &[u32]) -> (TensorExpr, ReductionTree) {
        if labels.len() == 1 {
            return (
                square(integer(labels[0] as i64)),
                ReductionTree::Lane(labels[0]),
            );
        }
        let (a, b) = labels.split_at(labels.len() / 2);
        let (x, l) = tree(op, a);
        let (y, r) = tree(op, b);
        (
            binary(op, x, y),
            ReductionTree::Join(Box::new(l), Box::new(r)),
        )
    }

    #[test]
    fn rmsnorm_two_warps_and_reciprocal_square_root() {
        let indices: Vec<u32> = (0..32)
            .map(|i| 2 * i)
            .chain((0..32).map(|i| 2 * i + 1))
            .collect();
        let (lanes, labels) = tree(Add, &indices);
        let ideal = sum(5, 0, 64, square(Atom(5)));
        let norm = |e| {
            binary(
                Add,
                binary(Div, e, integer(64)),
                TensorExpr::Const(CoreRat {
                    num: 1,
                    den: 100000,
                }),
            )
        };
        let split = Congruence {
            op: FuncOp::Binary(Add),
            child_proofs: vec![
                Congruence {
                    op: FuncOp::Binary(Div),
                    child_proofs: vec![ReduceSplit { tree: labels }, CanonEq],
                },
                CanonEq,
            ],
        };
        let x = norm(ideal);
        assert!(check_func_proof(&norm(lanes), &x, &split));
        let inverse = binary(Div, integer(1), unary(Sqrt, dup_expr(&x)));
        assert!(check_func_proof(
            &unary(Rsqrt, dup_expr(&x)),
            &inverse,
            &RsqrtExpand { x }
        ));
    }

    #[test]
    fn reduction_rejects_missing_duplicate_and_mislabelled_lanes() {
        for op in [Add, Min, Max] {
            let body = Box::new(square(Atom(5)));
            let ideal = match op {
                Max => TensorExpr::ReduceMax {
                    var_id: 5,
                    lo: 0,
                    hi: 4,
                    body,
                },
                Min => TensorExpr::ReduceMin {
                    var_id: 5,
                    lo: 0,
                    hi: 4,
                    body,
                },
                _ => TensorExpr::ReduceSum {
                    var_id: 5,
                    lo: 0,
                    hi: 4,
                    body,
                },
            };
            for (indices, ok) in [
                (&[2, 0, 3, 1][..], true),
                (&[2, 0, 3], false),
                (&[2, 0, 3, 3], false),
                (&[2, 0, 3, 1, 1], false),
            ] {
                let (e, t) = tree(op, indices);
                assert_eq!(check_func_proof(&e, &ideal, &ReduceSplit { tree: t }), ok);
            }
            let (_, labels) = tree(op, &[2, 0, 3, 1]);
            let (wrong, _) = tree(op, &[2, 1, 3, 0]);
            assert!(!check_func_proof(
                &wrong,
                &ideal,
                &ReduceSplit { tree: labels }
            ));
        }
    }

    #[test]
    fn loop_invariant_checks_each_prefix_update_and_exit() {
        let count = 12;
        let witness = LoopInvariant {
            iv_id: 7,
            n_iters: count,
            inv_expr: binary(Mul, Atom(7), Atom(7)),
            init_proof: Box::new(CanonEq),
            step_proof: Box::new(RatPolyEq),
            exit_proof: Box::new(CanonEq),
        };
        let reduction = |offset| {
            sum(
                7,
                0,
                count as i64,
                binary(Add, binary(Mul, integer(2), Atom(7)), integer(offset)),
            )
        };
        assert!(check_func_proof(&reduction(1), &integer(144), &witness));
        assert!(!check_func_proof(&reduction(2), &integer(144), &witness));
        assert!(!check_func_proof(&reduction(1), &integer(143), &witness));
        assert!(!check_func_proof(
            &sum(7, 0, 11, integer(1)),
            &integer(144),
            &witness
        ));
    }

    #[test]
    fn symbolic_prefix_dot_product_checks_the_k_loop_body() {
        let dot = |left, right| {
            sum(
                5,
                0,
                4096,
                binary(Mul, unary(Load(left), Atom(5)), unary(Load(right), Atom(5))),
            )
        };
        let witness = LoopInvariant {
            iv_id: 5,
            n_iters: 4096,
            inv_expr: dot(0, 1),
            init_proof: Box::new(CanonEq),
            step_proof: Box::new(RatPolyEq),
            exit_proof: Box::new(CanonEq),
        };
        assert!(check_func_proof(&dot(1, 0), &dot(0, 1), &witness));
        assert!(!check_func_proof(&dot(1, 2), &dot(0, 1), &witness));
        assert!(!check_func_proof(&dot(1, 0), &dot(1, 2), &witness));
    }

    #[test]
    fn malformed_endpoints_cannot_be_certified_by_reflexivity() {
        for value in [
            TensorExpr::Const(CoreRat { num: 1, den: 0 }),
            binary(Div, Atom(1), integer(0)),
            unary(Sqrt, integer(-1)),
            unary(Rsqrt, integer(0)),
            sum(CORE_LOG2E_ATOM_ID, 0, 4, Atom(1)),
            TensorExpr::ReduceMax {
                var_id: 3,
                lo: 2,
                hi: 2,
                body: Box::new(Atom(3)),
            },
        ] {
            assert!(!check_func_proof(&value, &value, &CanonEq));
        }
    }

    #[test]
    fn exact_congruence_covers_typed_unaries_guards_and_reducers() {
        let distributed = || {
            binary(
                Add,
                binary(Mul, Atom(1), Atom(2)),
                binary(Mul, Atom(1), Atom(3)),
            )
        };
        let factored = || binary(Mul, Atom(1), binary(Add, Atom(2), Atom(3)));
        for op in [
            Load(4),
            Cast(16),
            CoreUnaryOp::Cmp(0),
            CoreUnaryOp::Cos,
            CoreUnaryOp::Sin,
            CoreUnaryOp::Log,
        ] {
            let witness = Congruence {
                op: FuncOp::Unary(op),
                child_proofs: vec![RatPolyEq],
            };
            assert!(check_func_proof(
                &unary(op, distributed()),
                &unary(op, factored()),
                &witness
            ));
            assert!(!check_func_proof(
                &unary(op, distributed()),
                &unary(Load(9), factored()),
                &witness
            ));
        }
        let select = |id, x| TensorExpr::Ite(id, Box::new(x), Box::new(integer(0)));
        let witness = Congruence {
            op: FuncOp::Select(8),
            child_proofs: vec![RatPolyEq, CanonEq],
        };
        assert!(check_func_proof(
            &select(8, distributed()),
            &select(8, factored()),
            &witness
        ));
        assert!(!check_func_proof(
            &select(8, distributed()),
            &select(9, factored()),
            &witness
        ));
        let reduce = Congruence {
            op: FuncOp::Reduce(Add),
            child_proofs: vec![RatPolyEq],
        };
        assert!(check_func_proof(
            &sum(2, 0, 6, distributed()),
            &sum(2, 0, 6, factored()),
            &reduce
        ));
        assert!(!check_func_proof(
            &sum(2, 0, 6, distributed()),
            &sum(2, 0, 5, factored()),
            &reduce
        ));
    }

    #[test]
    fn literal_enclosures_bind_both_endpoints_and_never_prove_identity() {
        let literal = |num| TensorExpr::Const(CoreRat { num, den: 1 << 23 });
        let reference = 12102203;
        let enclose = |delta, ulps| ConstApproxEq {
            actual_dy: CoreDy {
                m: reference + delta,
                e: -23,
            },
            expected_dy: CoreDy {
                m: reference,
                e: -23,
            },
            max_rel_ulps: ulps,
        };
        for delta in [-3, -2, -1, 0, 1, 2, 3] {
            assert_eq!(
                check_func_proof(
                    &literal(reference + delta),
                    &literal(reference),
                    &enclose(delta, 2)
                ),
                (-2..=2).contains(&delta)
            );
        }
        assert!(!check_func_proof(
            &literal(reference + 1),
            &literal(reference),
            &enclose(1, 3)
        ));
        assert!(!check_func_proof(
            &literal(reference + 2),
            &literal(reference),
            &enclose(1, 2)
        ));
        let wrong_eps = ConstApproxEq {
            actual_dy: CoreDy { m: 1, e: -20 },
            expected_dy: CoreDy { m: 1, e: -21 },
            max_rel_ulps: 2,
        };
        assert!(!check_func_proof(&literal(8), &literal(4), &wrong_eps));
        let approx = || enclose(1, 1);
        assert!(!check_func_proof(
            &literal(reference),
            &literal(reference + 1),
            &Sym {
                inner: Box::new(approx())
            }
        ));
        assert!(!check_func_proof(
            &literal(reference + 1),
            &literal(reference),
            &Trans {
                mid: literal(reference),
                left: Box::new(approx()),
                right: Box::new(CanonEq)
            }
        ));
        let store = FuncEquivCert {
            site_id: 37,
            lhs: literal(reference + 1),
            rhs: literal(reference),
            witness: approx(),
        };
        let batch = BatchFuncCert {
            stores: vec![store],
            specialized: vec![],
        };
        assert_eq!(check_batch_func_cert(&batch).unwrap_err().site_id, 37);
    }

    fn argmax() -> TopKNetworkCert {
        TopKNetworkCert {
            n_inputs: 4,
            k: 1,
            largest: true,
            comparators: vec![(0, 1), (2, 3), (0, 2)],
            output_indices: vec![0],
        }
    }

    #[test]
    fn zero_one_principle_checks_tournament_and_bitonic_networks() {
        assert!(check_topk_network(&argmax()));
        let mut bitonic = TopKNetworkCert {
            n_inputs: 4,
            k: 4,
            largest: false,
            comparators: vec![(0, 1), (3, 2), (0, 2), (1, 3), (0, 1), (2, 3)],
            output_indices: vec![0, 1, 2, 3],
        };
        assert!(check_topk_network(&bitonic));
        bitonic.output_indices.swap(0, 1);
        assert!(!check_topk_network(&bitonic));
        bitonic.output_indices.swap(0, 1);
        bitonic.comparators.pop();
        assert!(!check_topk_network(&bitonic));
        let mut broken = argmax();
        broken.comparators[2] = (0, 4);
        assert!(!check_topk_network(&broken));
        broken.comparators[2] = (0, 0);
        assert!(!check_topk_network(&broken));
    }

    fn exact(actual: TensorExpr) -> Equation {
        Equation {
            actual,
            witness: CanonEq,
        }
    }

    #[test]
    fn large_topk_rejects_schedule_tie_and_coverage_mutations() {
        let mut layers = vec![];
        for s in 1..=13 {
            for d in (0..s).rev() {
                layers.push(BitonicLayer {
                    width: 1 << s,
                    stride: 1 << d,
                    mask: (1 << s) - 1,
                });
            }
        }
        let mut c = LargeTopKCert {
            n_inputs: 8192,
            k: 8,
            min_index_ties: true,
            output_indices: (0..8).collect(),
            plan: SelectionPlan::Bitonic { layers },
        };
        assert!(check_large_topk(&c));
        c.output_indices.swap(0, 1);
        assert!(!check_large_topk(&c));
        c.output_indices.swap(0, 1);
        if let SelectionPlan::Bitonic { layers } = &mut c.plan {
            layers[63].mask -= 1;
        }
        assert!(!check_large_topk(&c));
        c.plan = SelectionPlan::Insertion {
            first_slot: 7,
            shift: 1,
            input_step: 1,
        };
        assert!(check_large_topk(&c));
        c.min_index_ties = false;
        assert!(!check_large_topk(&c));
        c.min_index_ties = true;
        c.plan = SelectionPlan::Tournament {
            block: 512,
            scan_stride: 512,
            lane_steps: vec![16, 8, 4, 2, 1],
            warp_steps: vec![8, 4, 2, 1],
        };
        c.k = 1;
        c.output_indices.truncate(1);
        assert!(check_large_topk(&c));
        c.n_inputs -= 1;
        assert!(!check_large_topk(&c));
        c.n_inputs += 1;
        if let SelectionPlan::Tournament { lane_steps, .. } = &mut c.plan {
            lane_steps[2] = 8;
        }
        assert!(!check_large_topk(&c));
    }

    fn attention() -> PagedAttentionRecurrenceCert {
        let n = 8;
        let page = || {
            unary(
                Load(0),
                binary(Add, binary(Mul, Atom(3), integer(n)), Atom(4)),
            )
        };
        let score = || unary(Load(1), page());
        let m = binary(
            Max,
            Atom(0),
            TensorExpr::ReduceMax {
                var_id: 4,
                lo: 0,
                hi: n,
                body: Box::new(score()),
            },
        );
        let alpha = unary(Exp, binary(Sub, Atom(0), dup_expr(&m)));
        let w = unary(Exp, binary(Sub, score(), dup_expr(&m)));
        let l = binary(
            Add,
            sum(4, 0, n, dup_expr(&w)),
            binary(Mul, Atom(1), dup_expr(&alpha)),
        );
        let o = binary(
            Add,
            binary(Mul, dup_expr(&alpha), Atom(2)),
            sum(4, 0, n, binary(Mul, w, unary(Load(2), page()))),
        );
        let output = binary(Div, dup_expr(&o), dup_expr(&l));
        PagedAttentionRecurrenceCert {
            ranks: n as u32,
            log_sum_exp: None,
            m_next: exact(m),
            alpha: exact(alpha),
            l_next: exact(l),
            o_next: exact(o),
            output: exact(output),
        }
    }

    #[test]
    fn paged_attention_binds_page_lookup_rescale_and_final_denominator() {
        let mut c = attention();
        assert!(check_paged_attention(&c));
        if let TensorExpr::Binary(Add, prior, _) = &mut c.o_next.actual {
            **prior = Atom(2);
        }
        assert!(!check_paged_attention(&c));
        let mut c = attention();
        c.log_sum_exp = Some(Box::new(exact(binary(
            Add,
            dup_expr(&c.m_next.actual),
            unary(CoreUnaryOp::Log, dup_expr(&c.l_next.actual)),
        ))));
        assert!(check_paged_attention(&c));
        c.log_sum_exp = Some(Box::new(exact(unary(
            CoreUnaryOp::Log,
            dup_expr(&c.l_next.actual),
        ))));
        assert!(!check_paged_attention(&c));
        let mut c = attention();
        c.ranks += 1;
        assert!(!check_paged_attention(&c));
        let mut c = attention();
        c.output = exact(binary(Div, dup_expr(&c.o_next.actual), Atom(1)));
        assert!(!check_paged_attention(&c));
    }

    #[test]
    fn chunked_wy_binds_all_rounding_and_state_updates() {
        let (v, p, o, s) = wy_targets(16, 4);
        let mut c = ChunkedWyRecurrenceCert {
            state_width: 16,
            chunk_width: 4,
            v_new: exact(v),
            prior: exact(p),
            output: exact(o),
            s_next: exact(s),
        };
        assert!(check_chunked_wy(&c));
        c.state_width = 15;
        assert!(!check_chunked_wy(&c));
        c.state_width = 16;
        c.prior = exact(unary(Exp, unary(Load(4), Atom(0))));
        assert!(!check_chunked_wy(&c));
        c.prior = exact(wy_targets(16, 4).1);
        c.s_next = exact(value_dot(6, 3, 16, 4));
        assert!(!check_chunked_wy(&c));
    }

    fn mma(format: MmaFormat) -> GroupedMmaTileCert {
        let width = if format == MmaFormat::Bf16 { 16 } else { 32 };
        let mut fragments = Vec::new();
        let mut result = integer(0);
        for i in 0..4 {
            let k_start = i * width;
            let g = i / 2;
            fragments.push(MmaFragment {
                k_start,
                format,
                lhs_scale_group: g,
                rhs_scale_group: g,
            });
            let term = fragment_body(format, g);
            result = binary(
                Add,
                result,
                sum(0, k_start as i64, (k_start + width) as i64, term),
            );
        }
        GroupedMmaTileCert {
            k: 4 * width,
            group_size: 2 * width,
            format,
            fragments,
            result: exact(result),
        }
    }

    #[test]
    fn grouped_mma_checks_width_coverage_scales_and_product() {
        for format in [MmaFormat::Bf16, MmaFormat::E4m3] {
            let mut c = mma(format);
            assert!(check_grouped_mma(&c));
            c.fragments[2].lhs_scale_group = 0;
            assert!(!check_grouped_mma(&c));
            c.fragments[2].lhs_scale_group = 1;
            c.fragments[2].k_start -= 1;
            assert!(!check_grouped_mma(&c));
            c.fragments[2].k_start += 1;
            c.fragments.pop();
            assert!(!check_grouped_mma(&c));
            let mut c = mma(format);
            c.result = exact(integer(0));
            assert!(!check_grouped_mma(&c));
        }
    }

    #[test]
    fn batch_checks_every_record_and_rejects_empty_evidence() {
        let mut c = BatchFuncCert {
            stores: vec![],
            specialized: vec![],
        };
        assert!(check_batch_func_cert(&c).is_err());
        c.stores.push(FuncEquivCert {
            site_id: 4,
            lhs: binary(Add, Atom(0), integer(0)),
            rhs: Atom(0),
            witness: CanonEq,
        });
        c.specialized.push(SpecializedCert::TopKNetwork(argmax()));
        c.specialized
            .push(SpecializedCert::PagedAttention(attention()));
        assert_eq!(check_batch_func_cert(&c), Ok(3));
        let mut invalid = argmax();
        invalid.comparators.clear();
        c.specialized.push(SpecializedCert::TopKNetwork(invalid));
        assert_eq!(check_batch_func_cert(&c).unwrap_err().site_id, 2);
    }
}
