//! Checked integer combinations. A row always denotes an expression bounded above by zero.
#[cfg(verus_only)]
use crate::lifting::{eval_linear_expr, eval_linear_terms};
#[cfg(verus_only)]
use crate::linear::{eval_linear_cmp, vars_within_bounds};
use crate::linear::{LinearCmp, LinearExpr, LinearTerm, VarIntervalBound, VarScope};
use verikernel_spec_model::CmpOp;
#[cfg(verus_only)]
use vstd::arithmetic::mul::{lemma_mul_is_associative, lemma_mul_is_distributive_add};
use vstd::prelude::*;

verus! {

pub open spec fn linear_expr_eq(a: LinearExpr, b: LinearExpr) -> bool {
    a.constant == b.constant && a.terms@ == b.terms@
}

impl LinearExpr {
    fn constant(c: i64) -> (res: Self)
        ensures
            res.constant == c,
            res.terms@.len() == 0,
    {
        LinearExpr { terms: Vec::new(), constant: c }
    }

    fn single_var(var_id: u32, scope: VarScope) -> (res: Self)
        ensures
            res.constant == 0,
            res.terms@.len() == 1,
            res.terms@[0] == (LinearTerm { coeff: 1, var_id, scope }),
    {
        let mut terms = Vec::new();
        terms.push(LinearTerm { coeff: 1, var_id, scope });
        LinearExpr { terms, constant: 0 }
    }

    fn duplicate(&self) -> (res: Self)
        ensures
            linear_expr_eq(res, *self),
    {
        let mut out: Vec<LinearTerm> = Vec::new();
        let mut i: usize = 0;
        while i < self.terms.len()
            invariant
                0 <= i <= self.terms@.len(),
                out@.len() == i,
                forall|j: int| 0 <= j < i ==> #[trigger] out@[j] == self.terms@[j],
            decreases self.terms@.len() - i,
        {
            out.push(self.terms[i]);
            i = i + 1;
        }
        proof {
            assert(out@ =~= self.terms@);
        }
        LinearExpr { terms: out, constant: self.constant }
    }
}

pub open spec fn spec_negate(op: CmpOp) -> CmpOp {
    match op {
        CmpOp::Eq => CmpOp::Ne,
        CmpOp::Ne => CmpOp::Eq,
        CmpOp::Lt => CmpOp::Ge,
        CmpOp::Le => CmpOp::Gt,
        CmpOp::Gt => CmpOp::Le,
        CmpOp::Ge => CmpOp::Lt,
    }
}

fn negate(op: CmpOp) -> (res: CmpOp)
    ensures
        res == spec_negate(op),
{
    match op {
        CmpOp::Eq => CmpOp::Ne,
        CmpOp::Ne => CmpOp::Eq,
        CmpOp::Lt => CmpOp::Ge,
        CmpOp::Le => CmpOp::Gt,
        CmpOp::Gt => CmpOp::Le,
        CmpOp::Ge => CmpOp::Lt,
    }
}

impl LinearCmp {
    fn negated(&self) -> (res: Self)
        ensures
            linear_expr_eq(res.lhs, self.lhs),
            res.op == spec_negate(self.op),
            linear_expr_eq(res.rhs, self.rhs),
    {
        LinearCmp { lhs: self.lhs.duplicate(), op: negate(self.op), rhs: self.rhs.duplicate() }
    }
}

pub open spec fn holds(rows: Seq<LinearCmp>, env: spec_fn(u32) -> int) -> bool {
    forall|i: int| 0 <= i < rows.len() ==> eval_linear_cmp(#[trigger] rows[i], env)
}

struct Sum {
    coefficients: Vec<(u32, i128)>,
    constant: i128,
}

spec fn dot(terms: Seq<(u32, i128)>, env: spec_fn(u32) -> int) -> int
    decreases terms.len(),
{
    if terms.len() == 0 {
        0
    } else {
        dot(terms.drop_last(), env) + terms.last().1 * env(terms.last().0)
    }
}

spec fn value(s: Sum, env: spec_fn(u32) -> int) -> int {
    s.constant + dot(s.coefficients@, env)
}

proof fn lemma_increase(a: Seq<(u32, i128)>, i: int, c: i128, env: spec_fn(u32) -> int)
    requires
        0 <= i < a.len(),
    ensures
        dot(a.update(i, (a[i].0, c)), env) == dot(a, env) + (c - a[i].1) * env(a[i].0),
    decreases a.len(),
{
    let b = a.update(i, (a[i].0, c));
    if i == a.len() - 1 {
        assert(b.drop_last() =~= a.drop_last());
        vstd::arithmetic::mul::lemma_mul_is_distributive_add_other_way(
            env(a[i].0),
            a[i].1 as int,
            c - a[i].1,
        );
    } else {
        assert(b.drop_last() =~= a.drop_last().update(i, (a[i].0, c)));
        lemma_increase(a.drop_last(), i, c, env);
    }
}

fn accumulate(terms: &mut Vec<(u32, i128)>, id: u32, delta: i128) -> (ok: bool)
    ensures
        ok ==> forall|env: spec_fn(u32) -> int| #[trigger]
            dot(final(terms)@, env) == dot(old(terms)@, env) + delta * env(id),
{
    let mut i = 0;
    while i < terms.len()
        invariant
            terms@ == old(terms)@,
            i <= terms.len(),
        decreases terms.len() - i,
    {
        if terms[i].0 == id {
            let Some(c) = terms[i].1.checked_add(delta) else {
                return false;
            };
            terms.set(i, (id, c));
            proof {
                assert forall|env: spec_fn(u32) -> int| #[trigger]
                    dot(terms@, env) == dot(old(terms)@, env) + delta * env(id) by {
                    lemma_increase(old(terms)@, i as int, c, env);
                }
            }
            return true;
        }
        i += 1;
    }
    terms.push((id, delta));
    assert(terms@.drop_last() =~= old(terms)@);
    true
}

fn add_scaled(s: &mut Sum, e: &LinearExpr, scale: i128) -> (ok: bool)
    ensures
        ok ==> forall|env: spec_fn(u32) -> int| #[trigger]
            value(*final(s), env) == value(*old(s), env) + scale * eval_linear_expr(*e, env),
{
    let Some(c) = scale.checked_mul(e.constant as i128) else {
        return false;
    };
    let Some(new_c) = s.constant.checked_add(c) else {
        return false;
    };
    s.constant = new_c;
    let mut i = 0;
    while i < e.terms.len()
        invariant
            i <= e.terms.len(),
            s.constant == old(s).constant + scale * e.constant,
            forall|env: spec_fn(u32) -> int| #[trigger]
                dot(s.coefficients@, env) == dot(old(s).coefficients@, env) + scale
                    * eval_linear_terms(e.terms@.take(i as int), env),
        decreases e.terms.len() - i,
    {
        let t = e.terms[i];
        let Some(dc) = scale.checked_mul(t.coeff as i128) else {
            return false;
        };
        let ghost prev = s.coefficients@;
        if !accumulate(&mut s.coefficients, t.var_id, dc) {
            return false;
        }
        proof {
            let prefix = e.terms@.take(i as int);
            assert(e.terms@.take(i + 1) =~= prefix.push(t));
            assert forall|env: spec_fn(u32) -> int| #[trigger]
                dot(s.coefficients@, env) == dot(old(s).coefficients@, env) + scale
                    * eval_linear_terms(e.terms@.take(i + 1), env) by {
                assert(dot(s.coefficients@, env) == dot(prev, env) + dc * env(t.var_id));
                crate::linear::lemma_eval_linear_terms_push(prefix, t, env);
                lemma_mul_is_associative(scale as int, t.coeff as int, env(t.var_id));
                lemma_mul_is_distributive_add(
                    scale as int,
                    eval_linear_terms(prefix, env),
                    t.coeff * env(t.var_id),
                );
            }
        }
        i += 1;
    }
    proof {
        assert(e.terms@.take(i as int) =~= e.terms@);
        assert forall|env: spec_fn(u32) -> int| #[trigger]
            value(*s, env) == value(*old(s), env) + scale * eval_linear_expr(*e, env) by {
            lemma_mul_is_distributive_add(
                scale as int,
                e.constant as int,
                eval_linear_terms(e.terms@, env),
            );
        }
    }
    true
}

fn add_row(s: &mut Sum, row: &LinearCmp, w: u64) -> (ok: bool)
    ensures
        ok ==> forall|env: spec_fn(u32) -> int|
            eval_linear_cmp(*row, env) ==> #[trigger] value(*final(s), env) <= value(*old(s), env),
{
    let (a, b) = match row.op {
        CmpOp::Le | CmpOp::Lt | CmpOp::Eq => (&row.lhs, &row.rhs),
        CmpOp::Ge | CmpOp::Gt => (&row.rhs, &row.lhs),
        CmpOp::Ne => return false,
    };
    let offset = if matches!(row.op,CmpOp::Lt|CmpOp::Gt) {
        1i128
    } else {
        0i128
    };
    if !add_scaled(s, a, w as i128) {
        return false;
    }
    let ghost first = *s;
    if !add_scaled(s, b, -(w as i128)) {
        return false;
    }
    let ghost second = *s;
    if offset == 1 {
        let Some(n) = s.constant.checked_add(w as i128) else {
            return false;
        };
        s.constant = n;
    }
    proof {
        assert forall|env: spec_fn(u32) -> int| eval_linear_cmp(*row, env) implies #[trigger] value(
            *s,
            env,
        ) <= value(*old(s), env) by {
            let x = eval_linear_expr(*a, env);
            let y = eval_linear_expr(*b, env);
            assert(x + offset <= y);
            assert(value(first, env) == value(*old(s), env) + w * x);
            assert(value(second, env) == value(first, env) + (-(w as int)) * y);
            assert(w * x + (-(w as int)) * y + w * offset <= 0) by (nonlinear_arith)
                requires
                    x + offset <= y,
                    w >= 0,
            ;
        }
    }
    true
}

fn add_bounds(
    s: &mut Sum,
    bounds: &Vec<VarIntervalBound>,
    weights: &Vec<(u32, u64)>,
    upper: bool,
) -> (ok: bool)
    ensures
        ok ==> forall|env: spec_fn(u32) -> int|
            vars_within_bounds(env, bounds@) ==> #[trigger] value(*final(s), env) <= value(
                *old(s),
                env,
            ),
{
    let mut i = 0;
    while i < weights.len()
        invariant
            i <= weights.len(),
            forall|env: spec_fn(u32) -> int|
                vars_within_bounds(env, bounds@) ==> #[trigger] value(*s, env) <= value(
                    *old(s),
                    env,
                ),
        decreases weights.len() - i,
    {
        let (id, weight) = weights[i];
        let mut j = 0;
        while j < bounds.len() && bounds[j].var_id != id
            invariant
                j <= bounds.len(),
            decreases bounds.len() - j,
        {
            j += 1;
        }
        if j == bounds.len() {
            return false;
        }
        let b = bounds[j];
        let row = LinearCmp {
            lhs: LinearExpr::single_var(id, b.scope),
            op: if upper {
                CmpOp::Le
            } else {
                CmpOp::Ge
            },
            rhs: LinearExpr::constant(
                if upper {
                    b.hi
                } else {
                    b.lo
                },
            ),
        };
        proof {
            assert forall|env: spec_fn(u32) -> int|
                vars_within_bounds(env, bounds@) implies #[trigger] eval_linear_cmp(row, env) by {
                assert(bounds@[j as int] == b);
                assert(eval_linear_expr(row.lhs, env) == env(id)) by {
                    reveal_with_fuel(eval_linear_terms, 2);
                }
            }
        }
        if !add_row(s, &row, weight) {
            return false;
        }
        i += 1;
    }
    true
}

proof fn lemma_zero_dot(terms: Seq<(u32, i128)>, env: spec_fn(u32) -> int)
    requires
        forall|j: int| 0 <= j < terms.len() ==> (#[trigger] terms[j]).1 == 0,
    ensures
        dot(terms, env) == 0,
    decreases terms.len(),
{
    if terms.len() > 0 {
        assert forall|j: int| 0 <= j < terms.drop_last().len() implies (
        #[trigger] terms.drop_last()[j]).1 == 0 by {
            assert(terms[j] == terms.drop_last()[j]);
        }
        lemma_zero_dot(terms.drop_last(), env);
    }
}

/// A non-positive weighted sum cannot be a strictly positive constant in any valuation.
proof fn lemma_farkas_unsat(s: Sum, env: spec_fn(u32) -> int)
    requires
        value(s, env) <= 0,
        s.constant > 0,
        forall|j: int| 0 <= j < s.coefficients@.len() ==> (#[trigger] s.coefficients@[j]).1 == 0,
    ensures
        false,
{
    lemma_zero_dot(s.coefficients@, env);
}

/// A true result proves the goal under the premises and bounds. False means no proof.
pub fn check_farkas(
    premises: &Vec<LinearCmp>,
    bounds: &Vec<VarIntervalBound>,
    goal: &LinearCmp,
    premise_weights: &Vec<(usize, u64)>,
    concl_weight: u64,
    var_lb_weights: &Vec<(u32, u64)>,
    var_ub_weights: &Vec<(u32, u64)>,
) -> (ok: bool)
    ensures
        ok ==> forall|env: spec_fn(u32) -> int|
            holds(premises@, env) && vars_within_bounds(env, bounds@)
                ==> #[trigger] eval_linear_cmp(*goal, env),
{
    let mut s = Sum { coefficients: Vec::new(), constant: 0 };
    if !add_bounds(&mut s, bounds, var_lb_weights, false) || !add_bounds(
        &mut s,
        bounds,
        var_ub_weights,
        true,
    ) {
        return false;
    }
    let mut i = 0;
    while i < premise_weights.len()
        invariant
            i <= premise_weights.len(),
            forall|env: spec_fn(u32) -> int|
                holds(premises@, env) && vars_within_bounds(env, bounds@) ==> #[trigger] value(
                    s,
                    env,
                ) <= 0,
        decreases premise_weights.len() - i,
    {
        let (idx, w) = premise_weights[i];
        if idx >= premises.len() || !add_row(&mut s, &premises[idx], w) {
            return false;
        }
        i += 1;
    }
    let ghost prior = s;
    let neg = goal.negated();
    if !add_row(&mut s, &neg, concl_weight) || s.constant <= 0 {
        return false;
    }
    let mut j = 0;
    while j < s.coefficients.len()
        invariant
            j <= s.coefficients.len(),
            forall|k: int| 0 <= k < j ==> (#[trigger] s.coefficients@[k]).1 == 0,
        decreases s.coefficients.len() - j,
    {
        if s.coefficients[j].1 != 0 {
            return false;
        }
        j += 1;
    }
    proof {
        assert forall|env: spec_fn(u32) -> int|
            holds(premises@, env) && vars_within_bounds(
                env,
                bounds@,
            ) implies #[trigger] eval_linear_cmp(*goal, env) by {
            if !eval_linear_cmp(*goal, env) {
                assert(eval_linear_cmp(neg, env));
                assert(value(prior, env) <= 0);
                lemma_farkas_unsat(s, env);
            }
        }
    }
    true
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weighted_rows_prove_transitivity_but_not_with_a_missing_premise() {
        let le = |x, y| LinearCmp {
            lhs: LinearExpr::single_var(x, VarScope::ThreadLocal),
            op: CmpOp::Le,
            rhs: LinearExpr::single_var(y, VarScope::ThreadLocal),
        };
        let premises = vec![le(0, 1), le(1, 2)];
        let goal = le(0, 2);
        let proves =
            |weights| check_farkas(&premises, &vec![], &goal, &weights, 1, &vec![], &vec![]);
        assert!(proves(vec![(0, 1), (1, 1)]));
        assert!(!proves(vec![(0, 1)]));
        assert!(!proves(vec![(0, 1), (2, 1)]));
    }
}
