//! Capture-free simultaneous substitution of affine integer witnesses.
#[cfg(verus_only)]
use super::farkas::holds;
use super::ir::*;
#[cfg(verus_only)]
use crate::lifting::{eval_linear_expr, eval_linear_terms};
#[cfg(verus_only)]
use crate::linear::{eval_linear_cmp, vars_within_bounds};
use crate::linear::{expr_add_checked, expr_scale_checked};
use vstd::prelude::*;

verus! {

pub open spec fn extends_env(
    vars: Seq<VarIntervalBound>,
    env: spec_fn(u32) -> int,
    w: spec_fn(u32) -> int,
) -> bool {
    vars_within_bounds(w, vars) && forall|id: u32| #[trigger]
        w(id) != env(id) ==> exists|j: int| 0 <= j < vars.len() && (#[trigger] vars[j]).var_id == id
}

pub open spec fn exists_body(
    vars: Seq<VarIntervalBound>,
    body: Seq<LinearCmp>,
    env: spec_fn(u32) -> int,
) -> bool {
    exists|w: spec_fn(u32) -> int| #[trigger] extends_env(vars, env, w) && holds(body, w)
}

pub open spec fn covers(
    vars: Seq<VarIntervalBound>,
    guards: Seq<LinearCmp>,
    write: Seq<LinearExpr>,
    target: Seq<LinearExpr>,
    env: spec_fn(u32) -> int,
) -> bool {
    0 < write.len() && write.len() == target.len() && exists|w: spec_fn(u32) -> int| #[trigger]
        extends_env(vars, env, w) && holds(guards, w) && (forall|i: int|
            0 <= i < write.len() ==> eval_linear_expr(#[trigger] write[i], w) == eval_linear_expr(
                target[i],
                env,
            ))
}

pub(super) fn push(rows: &mut Vec<LinearCmp>, row: LinearCmp)
    ensures
        final(rows)@ == old(rows)@.push(row),
        forall|env: spec_fn(u32) -> int| #[trigger]
            holds(final(rows)@, env) == (holds(old(rows)@, env) && eval_linear_cmp(row, env)),
{
    rows.push(row);
    proof {
        assert forall|env: spec_fn(u32) -> int| #[trigger]
            holds(rows@, env) == (holds(old(rows)@, env) && eval_linear_cmp(row, env)) by {
            if holds(rows@, env) {
                assert forall|j: int| 0 <= j < old(rows)@.len() implies eval_linear_cmp(
                    #[trigger] old(rows)@[j],
                    env,
                ) by {
                    assert(rows@[j] == old(rows)@[j]);
                }
                assert(rows@[old(rows)@.len() as int] == row);
            } else if holds(old(rows)@, env) && eval_linear_cmp(row, env) {
                assert forall|j: int| 0 <= j < rows@.len() implies eval_linear_cmp(
                    #[trigger] rows@[j],
                    env,
                ) by {
                    if j < old(rows)@.len() {
                        assert(rows@[j] == old(rows)@[j]);
                    }
                }
            }
        }
    }
}

pub(super) fn append(facts: &Vec<LinearCmp>, row: LinearCmp) -> (out: Vec<LinearCmp>)
    ensures
        forall|env: spec_fn(u32) -> int| #[trigger]
            holds(out@, env) == (holds(facts@, env) && eval_linear_cmp(row, env)),
{
    let mut out = duplicate_guards(facts);
    proof {
        assert forall|env: spec_fn(u32) -> int| #[trigger]
            holds(out@, env) == holds(facts@, env) by {
            if holds(out@, env) {
                assert forall|j: int| 0 <= j < facts.len() implies eval_linear_cmp(
                    #[trigger] facts@[j],
                    env,
                ) by {
                    assert(linear_cmp_eq(out@[j], facts@[j]));
                }
            } else if holds(facts@, env) {
                assert forall|j: int| 0 <= j < out.len() implies eval_linear_cmp(
                    #[trigger] out@[j],
                    env,
                ) by {
                    assert(linear_cmp_eq(out@[j], facts@[j]));
                }
            }
        }
    }
    push(&mut out, row);
    out
}

pub open spec fn lookup(subst: Seq<(u32, LinearExpr)>, id: u32, env: spec_fn(u32) -> int) -> int
    decreases subst.len(),
{
    if subst.len() == 0 {
        env(id)
    } else if subst.last().0 == id {
        eval_linear_expr(subst.last().1, env)
    } else {
        lookup(subst.drop_last(), id, env)
    }
}

pub open spec fn instantiate(subst: Seq<(u32, LinearExpr)>, env: spec_fn(u32) -> int) -> spec_fn(
    u32,
) -> int {
    |id: u32| lookup(subst, id, env)
}

pub(super) proof fn lemma_unchanged(
    subst: Seq<(u32, LinearExpr)>,
    id: u32,
    env: spec_fn(u32) -> int,
)
    requires
        forall|i: int| 0 <= i < subst.len() ==> (#[trigger] subst[i]).0 != id,
    ensures
        lookup(subst, id, env) == env(id),
    decreases subst.len(),
{
    if subst.len() > 0 {
        assert forall|i: int| 0 <= i < subst.drop_last().len() implies (
        #[trigger] subst.drop_last()[i]).0 != id by {
            assert(subst[i] == subst.drop_last()[i]);
        }
        lemma_unchanged(subst.drop_last(), id, env);
    }
}

pub(super) fn replacement(subst: &Vec<(u32, LinearExpr)>, id: u32, scope: VarScope) -> (e:
    LinearExpr)
    ensures
        forall|env: spec_fn(u32) -> int| #[trigger]
            eval_linear_expr(e, env) == instantiate(subst@, env)(id),
{
    let mut out = LinearExpr::single_var(id, scope);
    proof {
        reveal_with_fuel(eval_linear_terms, 2);
    }
    let mut i = 0;
    while i < subst.len()
        invariant
            i <= subst.len(),
            forall|env: spec_fn(u32) -> int| #[trigger]
                eval_linear_expr(out, env) == lookup(subst@.take(i as int), id, env),
        decreases subst.len() - i,
    {
        if subst[i].0 == id {
            out = subst[i].1.duplicate();
        }
        assert(subst@.take(i + 1).drop_last() =~= subst@.take(i as int));
        assert(subst@.take(i + 1).last() == subst@[i as int]);
        i += 1;
    }
    assert(subst@.take(i as int) =~= subst@);
    out
}

pub(super) fn subst_expr(e: &LinearExpr, subst: &Vec<(u32, LinearExpr)>) -> (r: Option<LinearExpr>)
    ensures
        r is Some ==> forall|env: spec_fn(u32) -> int| #[trigger]
            eval_linear_expr(r->Some_0, env) == eval_linear_expr(*e, instantiate(subst@, env)),
{
    let mut out = LinearExpr::constant(e.constant);
    let mut i = 0;
    while i < e.terms.len()
        invariant
            i <= e.terms.len(),
            forall|env: spec_fn(u32) -> int| #[trigger]
                eval_linear_expr(out, env) == e.constant + eval_linear_terms(
                    e.terms@.take(i as int),
                    instantiate(subst@, env),
                ),
        decreases e.terms.len() - i,
    {
        let t = e.terms[i];
        let x = replacement(subst, t.var_id, t.scope);
        let scaled = expr_scale_checked(&x, t.coeff)?;
        let next = expr_add_checked(&out, &scaled)?;
        proof {
            assert(e.terms@.take(i + 1) =~= e.terms@.take(i as int).push(t));
            assert forall|env: spec_fn(u32) -> int| #[trigger]
                eval_linear_expr(next, env) == e.constant + eval_linear_terms(
                    e.terms@.take(i + 1),
                    instantiate(subst@, env),
                ) by {
                let w = instantiate(subst@, env);
                crate::linear::lemma_eval_linear_terms_push(e.terms@.take(i as int), t, w);
                vstd::arithmetic::mul::lemma_mul_is_commutative(t.coeff as int, w(t.var_id));
            }
        }
        out = next;
        i += 1;
    }
    assert(e.terms@.take(i as int) =~= e.terms@);
    Some(out)
}

/// Substitutions are in binder order, are total and never mention a bound identifier.
fn well_formed(vars: &Vec<VarIntervalBound>, subst: &Vec<(u32, LinearExpr)>) -> (ok: bool)
    ensures
        ok ==> vars.len() == subst.len() && forall|i: int|
            0 <= i < vars.len() ==> (#[trigger] subst@[i]).0 == vars@[i].var_id,
{
    if vars.len() != subst.len() {
        return false;
    }
    let mut i = 0;
    while i < vars.len()
        invariant
            i <= vars.len(),
            vars.len() == subst.len(),
            forall|j: int| 0 <= j < i ==> (#[trigger] subst@[j]).0 == vars@[j].var_id,
        decreases vars.len() - i,
    {
        if vars[i].var_id != subst[i].0 || vars[i].lo > vars[i].hi {
            return false;
        }
        let mut j = 0;
        while j < vars.len()
            invariant
                j <= vars.len(),
                i < subst.len(),
            decreases vars.len() - j,
        {
            if (j != i && vars[j].var_id == subst[i].0) || !subst[i].1.free_of_var(vars[j].var_id) {
                return false;
            }
            j += 1;
        }
        i += 1;
    }
    true
}

pub(super) fn subst_rows(body: &Vec<LinearCmp>, subst: &Vec<(u32, LinearExpr)>) -> (res: Option<
    Vec<LinearCmp>,
>)
    ensures
        res is Some ==> forall|env: spec_fn(u32) -> int| #[trigger]
            holds((res->Some_0)@, env) == holds(body@, instantiate(subst@, env)),
{
    let mut out = Vec::new();
    let mut i = 0;
    while i < body.len()
        invariant
            i <= body.len(),
            out@.len() == i,
            forall|j: int, env: spec_fn(u32) -> int|
                0 <= j < i ==> #[trigger] eval_linear_cmp(out@[j], env) == eval_linear_cmp(
                    body@[j],
                    instantiate(subst@, env),
                ),
        decreases body.len() - i,
    {
        let row = &body[i];
        let lhs = subst_expr(&row.lhs, subst)?;
        let rhs = subst_expr(&row.rhs, subst)?;
        out.push(LinearCmp { lhs, op: row.op, rhs });
        i += 1;
    }
    proof {
        assert forall|env: spec_fn(u32) -> int| #[trigger]
            holds(out@, env) == holds(body@, instantiate(subst@, env)) by {
            if holds(out@, env) {
                assert forall|j: int| 0 <= j < body.len() implies eval_linear_cmp(
                    #[trigger] body@[j],
                    instantiate(subst@, env),
                ) by {
                    assert(eval_linear_cmp(out@[j], env));
                }
            } else if holds(body@, instantiate(subst@, env)) {
                assert forall|j: int| 0 <= j < out.len() implies eval_linear_cmp(
                    #[trigger] out@[j],
                    env,
                ) by {
                    assert(eval_linear_cmp(body@[j], instantiate(subst@, env)));
                }
            }
        }
    }
    Some(out)
}

/// Instantiate the body, then append both closed bounds of every witness.
pub(super) fn witness_rows(
    vars: &Vec<VarIntervalBound>,
    body: &Vec<LinearCmp>,
    subst: &Vec<(u32, LinearExpr)>,
) -> (res: Option<Vec<LinearCmp>>)
    ensures
        res is Some ==> forall|env: spec_fn(u32) -> int| #[trigger]
            holds((res->Some_0)@, env) ==> extends_env(vars@, env, instantiate(subst@, env))
                && holds(body@, instantiate(subst@, env)),
{
    if !well_formed(vars, subst) {
        return None;
    }
    let mut rows = subst_rows(body, subst)?;
    let mut i = 0;
    while i < vars.len()
        invariant
            i <= vars.len(),
            forall|env: spec_fn(u32) -> int| #[trigger]
                holds(rows@, env) ==> holds(body@, instantiate(subst@, env)) && (forall|j: int|
                    0 <= j < i ==> (#[trigger] vars@[j]).lo <= instantiate(subst@, env)(
                        vars@[j].var_id,
                    ) <= vars@[j].hi),
        decreases vars.len() - i,
    {
        let b = vars[i];
        let x = replacement(subst, b.var_id, b.scope);
        push(
            &mut rows,
            LinearCmp { lhs: LinearExpr::constant(b.lo), op: CmpOp::Le, rhs: x.duplicate() },
        );
        push(&mut rows, LinearCmp { lhs: x, op: CmpOp::Le, rhs: LinearExpr::constant(b.hi) });
        i += 1;
    }
    proof {
        assert forall|env: spec_fn(u32) -> int| #[trigger] holds(rows@, env) implies extends_env(
            vars@,
            env,
            instantiate(subst@, env),
        ) by {
            let w = instantiate(subst@, env);
            assert forall|id: u32| #[trigger] w(id) != env(id) implies exists|j: int|
                0 <= j < vars.len() && (#[trigger] vars@[j]).var_id == id by {
                if !(exists|j: int| 0 <= j < vars.len() && (#[trigger] vars@[j]).var_id == id) {
                    assert forall|j: int| 0 <= j < subst.len() implies (#[trigger] subst@[j]).0
                        != id by {
                        assert(vars@[j].var_id != id);
                    }
                    lemma_unchanged(subst@, id, env);
                }
            }
        }
    }
    Some(rows)
}

pub(super) fn coverage_rows(
    vars: &Vec<VarIntervalBound>,
    guards: &Vec<LinearCmp>,
    write: &Vec<LinearExpr>,
    target: &Vec<LinearExpr>,
    subst: &Vec<(u32, LinearExpr)>,
) -> (res: Option<Vec<LinearCmp>>)
    ensures
        res is Some ==> forall|env: spec_fn(u32) -> int| #[trigger]
            holds((res->Some_0)@, env) ==> covers(vars@, guards@, write@, target@, env),
{
    if write.is_empty() || write.len() != target.len() {
        return None;
    }
    let mut rows = witness_rows(vars, guards, subst)?;
    let mut i = 0;
    while i < write.len()
        invariant
            i <= write.len(),
            write.len() == target.len(),
            forall|env: spec_fn(u32) -> int| #[trigger]
                holds(rows@, env) ==> extends_env(vars@, env, instantiate(subst@, env)) && holds(
                    guards@,
                    instantiate(subst@, env),
                ) && (forall|j: int|
                    0 <= j < i ==> eval_linear_expr(#[trigger] write@[j], instantiate(subst@, env))
                        == eval_linear_expr(target@[j], env)),
        decreases write.len() - i,
    {
        let x = subst_expr(&write[i], subst)?;
        push(
            &mut rows,
            LinearCmp { lhs: x.duplicate(), op: CmpOp::Le, rhs: target[i].duplicate() },
        );
        push(&mut rows, LinearCmp { lhs: x, op: CmpOp::Ge, rhs: target[i].duplicate() });
        i += 1;
    }
    proof {
        assert forall|env: spec_fn(u32) -> int| #[trigger] holds(rows@, env) implies covers(
            vars@,
            guards@,
            write@,
            target@,
            env,
        ) by {
            assert(extends_env(vars@, env, instantiate(subst@, env)));
        }
    }
    Some(rows)
}

} // verus!
