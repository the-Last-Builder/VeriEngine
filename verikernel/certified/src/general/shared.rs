//! Linear shared-memory initialization and two-thread separation.
use super::arith_cert::{check_rows, ArithProofCert};
use super::ir::*;
use super::subst::{push, subst_expr, witness_rows};
#[cfg(verus_only)]
use super::{
    arith_cert::context_holds,
    farkas::holds,
    fast_prove::spec_spans_disjoint,
    subst::{extends_env, instantiate},
};
use crate::linear::expr_add_checked;
#[cfg(verus_only)]
use crate::{
    lifting::{eval_linear_expr, eval_linear_terms},
    linear::eval_linear_cmp,
};
use vstd::prelude::*;

verus! {

/// The general IR uses variable zero for the flattened CTA-local thread index.
pub const THREAD_ID: u32 = 0;

pub open spec fn contains_read(
    w: SharedWriteSpec,
    writer: spec_fn(u32) -> int,
    read: int,
    width: u32,
) -> bool {
    let base = eval_linear_expr(w.byte_offset, writer);
    !w.is_cluster && w.dest_rank is None && w.swizzle == SwizzleKind::Linear && holds(
        w.guards@,
        writer,
    ) && base <= read && read + width <= base + w.width_bytes
}

pub open spec fn initialized(
    ctx: ArithContext,
    guards: Seq<LinearCmp>,
    off: LinearExpr,
    width: u32,
    writers: Seq<SharedWriteSpec>,
) -> bool {
    width > 0 && forall|env: spec_fn(u32) -> int|
        context_holds(ctx, env) && holds(guards, env) ==> exists|i: int, w: spec_fn(u32) -> int|
            0 <= i < writers.len() && extends_env(ctx.bounds@, env, w) && #[trigger] contains_read(
                writers[i],
                w,
                eval_linear_expr(off, env),
                width,
            )
}

spec fn writer_covers(
    ctx: ArithContext,
    w: SharedWriteSpec,
    subst: Seq<(u32, LinearExpr)>,
    env: spec_fn(u32) -> int,
    off: LinearExpr,
    width: u32,
) -> bool {
    extends_env(ctx.bounds@, env, instantiate(subst, env)) && contains_read(
        w,
        instantiate(subst, env),
        eval_linear_expr(off, env),
        width,
    )
}

fn check_writer(
    ctx: &ArithContext,
    guards: &Vec<LinearCmp>,
    off: &LinearExpr,
    width: u32,
    w: &SharedWriteSpec,
    subst: &Vec<(u32, LinearExpr)>,
    cert: &ArithProofCert,
) -> (ok: bool)
    ensures
        ok ==> forall|env: spec_fn(u32) -> int|
            context_holds(*ctx, env) && holds(guards@, env) ==> #[trigger] writer_covers(
                *ctx,
                *w,
                subst@,
                env,
                *off,
                width,
            ),
{
    if w.is_cluster || w.dest_rank.is_some() || !matches!(w.swizzle,SwizzleKind::Linear) {
        return false;
    }
    // An empty substitution denotes the reader itself, not an unconstrained fresh writer.

    let empty = Vec::new();
    let vars = if subst.is_empty() {
        &empty
    } else {
        &ctx.bounds
    };
    let Some(mut rows) = witness_rows(vars, &w.guards, subst) else {
        return false;
    };
    let Some(base) = subst_expr(&w.byte_offset, subst) else {
        return false;
    };
    let Some(end) = expr_add_checked(&base, &LinearExpr::constant(w.width_bytes as i64)) else {
        return false;
    };
    let Some(read_end) = expr_add_checked(off, &LinearExpr::constant(width as i64)) else {
        return false;
    };
    let ghost witness_checks = rows@;
    push(&mut rows, LinearCmp { lhs: base, op: CmpOp::Le, rhs: off.duplicate() });
    push(&mut rows, LinearCmp { lhs: read_end, op: CmpOp::Le, rhs: end });
    if !check_rows(ctx, guards, &rows, cert) {
        return false;
    }
    proof {
        assert forall|env: spec_fn(u32) -> int|
            context_holds(*ctx, env) && holds(guards@, env) implies #[trigger] writer_covers(
            *ctx,
            *w,
            subst@,
            env,
            *off,
            width,
        ) by {
            assert(holds(rows@, env));
            assert(holds(witness_checks, env));
            if subst.len() == 0 {
                assert(instantiate(subst@, env) =~= env);
            }
        }
    }
    true
}

pub(super) fn check_initialized(
    ctx: &ArithContext,
    guards: &Vec<LinearCmp>,
    off: &LinearExpr,
    width: u32,
    writers: &Vec<SharedWriteSpec>,
    cert: &ArithProofCert,
) -> (ok: bool)
    ensures
        ok ==> initialized(*ctx, guards@, *off, width, writers@),
{
    let ArithProofCert::WitnessInst { subst, inner } = cert else {
        return false;
    };
    if width == 0 {
        return false;
    }
    let mut i = 0;
    while i < writers.len()
        invariant
            i <= writers.len(),
            width > 0,
        decreases writers.len() - i,
    {
        if check_writer(ctx, guards, off, width, &writers[i], subst, inner) {
            proof {
                assert forall|env: spec_fn(u32) -> int|
                    context_holds(*ctx, env) && holds(guards@, env) implies exists|
                    j: int,
                    w: spec_fn(u32) -> int,
                |
                    0 <= j < writers.len() && extends_env(ctx.bounds@, env, w)
                        && #[trigger] contains_read(
                        writers@[j],
                        w,
                        eval_linear_expr(*off, env),
                        width,
                    ) by {
                    assert(writer_covers(*ctx, writers@[i as int], subst@, env, *off, width));
                    assert(contains_read(
                        writers@[i as int],
                        instantiate(subst@, env),
                        eval_linear_expr(*off, env),
                        width,
                    ));
                }
            }
            return true;
        }
        i += 1;
    }
    false
}

/// Two independent valuations are essential: different threads may have different offsets.
pub open spec fn separate(a: LinearExpr, wa: u32, b: LinearExpr, wb: u32) -> bool {
    wa > 0 && wb > 0 && forall|x: spec_fn(u32) -> int, y: spec_fn(u32) -> int|
        x(THREAD_ID) != y(THREAD_ID) ==> spec_spans_disjoint(
            #[trigger] eval_linear_expr(a, x),
            wa as int,
            #[trigger] eval_linear_expr(b, y),
            wb as int,
        )
}

fn thread_offset(e: &LinearExpr, id: u32) -> (r: Option<LinearExpr>)
    ensures
        r is Some ==> forall|env: spec_fn(u32) -> int, src: spec_fn(u32) -> int|
            env(id) == src(THREAD_ID) ==> #[trigger] eval_linear_expr(r->Some_0, env)
                == #[trigger] eval_linear_expr(*e, src),
{
    let mut terms = Vec::new();
    let mut i = 0;
    while i < e.terms.len()
        invariant
            i <= e.terms.len(),
            forall|env: spec_fn(u32) -> int, src: spec_fn(u32) -> int|
                env(id) == src(THREAD_ID) ==> #[trigger] eval_linear_terms(terms@, env)
                    == #[trigger] eval_linear_terms(e.terms@.take(i as int), src),
        decreases e.terms.len() - i,
    {
        let t = e.terms[i];
        if t.var_id != THREAD_ID || !matches!(t.scope,VarScope::ThreadLocal) {
            return None;
        }
        let next = LinearTerm { var_id: id, coeff: t.coeff, scope: t.scope };
        let ghost prior = terms@;
        terms.push(next);
        proof {
            assert(e.terms@.take(i + 1) =~= e.terms@.take(i as int).push(t));
            assert forall|env: spec_fn(u32) -> int, src: spec_fn(u32) -> int|
                env(id) == src(THREAD_ID) implies #[trigger] eval_linear_terms(terms@, env)
                == #[trigger] eval_linear_terms(e.terms@.take(i + 1), src) by {
                crate::linear::lemma_eval_linear_terms_push(prior, next, env);
                crate::linear::lemma_eval_linear_terms_push(e.terms@.take(i as int), t, src);
            }
        }
        i += 1;
    }
    assert(e.terms@.take(i as int) =~= e.terms@);
    Some(LinearExpr { terms, constant: e.constant })
}

/// Refute simultaneous overlap in both orders of distinct integer thread indices. The
/// overlap rows precede the branch assumption, and the conclusion is `0 < 0`.
pub(super) fn check_separate(
    a: &LinearExpr,
    wa: u32,
    b: &LinearExpr,
    wb: u32,
    cert: &ArithProofCert,
) -> (ok: bool)
    ensures
        ok ==> separate(*a, wa, *b, wb),
{
    if wa == 0 || wb == 0 {
        return false;
    }
    let Some(first) = thread_offset(a, 0) else {
        return false;
    };
    let Some(second) = thread_offset(b, 1) else {
        return false;
    };
    let Some(end_a) = expr_add_checked(&first, &LinearExpr::constant(wa as i64)) else {
        return false;
    };
    let Some(end_b) = expr_add_checked(&second, &LinearExpr::constant(wb as i64)) else {
        return false;
    };
    let mut facts = Vec::new();
    push(&mut facts, LinearCmp { lhs: second, op: CmpOp::Lt, rhs: end_a });
    push(&mut facts, LinearCmp { lhs: first, op: CmpOp::Lt, rhs: end_b });
    let t = LinearExpr::single_var(0, VarScope::ThreadLocal);
    let u = LinearExpr::single_var(1, VarScope::ThreadLocal);
    let mut orders = Vec::new();
    orders.push(LinearCmp { lhs: t.duplicate(), op: CmpOp::Lt, rhs: u.duplicate() });
    orders.push(LinearCmp { lhs: u, op: CmpOp::Lt, rhs: t });
    let mut disjunctions = Vec::new();
    disjunctions.push(orders);
    let ctx = ArithContext { bounds: Vec::new(), definitions: Vec::new(), disjunctions };
    let mut goals = Vec::new();
    push(
        &mut goals,
        LinearCmp { lhs: LinearExpr::constant(0), op: CmpOp::Lt, rhs: LinearExpr::constant(0) },
    );
    if !check_rows(&ctx, &facts, &goals, cert) {
        return false;
    }
    proof {
        assert forall|x: spec_fn(u32) -> int, y: spec_fn(u32) -> int|
            x(THREAD_ID) != y(THREAD_ID) implies spec_spans_disjoint(
            #[trigger] eval_linear_expr(*a, x),
            wa as int,
            #[trigger] eval_linear_expr(*b, y),
            wb as int,
        ) by {
            let env = |id: u32|
                if id == 0 {
                    x(THREAD_ID)
                } else {
                    y(THREAD_ID)
                };
            assert(eval_linear_expr(first, env) == eval_linear_expr(*a, x));
            assert(eval_linear_expr(second, env) == eval_linear_expr(*b, y));
            assert(eval_linear_expr(t, env) == x(THREAD_ID) && eval_linear_expr(u, env) == y(
                THREAD_ID,
            )) by {
                reveal_with_fuel(eval_linear_terms, 2);
            }
            if x(THREAD_ID) < y(THREAD_ID) {
                assert(eval_linear_cmp(orders@[0], env));
            } else {
                assert(eval_linear_cmp(orders@[1], env));
            }
            assert forall|i: int|
                0 <= i < ctx.disjunctions@.len() implies super::arith_cert::any_holds(
                (#[trigger] ctx.disjunctions@[i])@,
                env,
            ) by {
                assert(ctx.disjunctions@[i] == orders);
                if x(THREAD_ID) < y(THREAD_ID) {
                    assert(eval_linear_cmp(ctx.disjunctions@[i]@[0], env));
                } else {
                    assert(eval_linear_cmp(ctx.disjunctions@[i]@[1], env));
                }
            }
            assert(context_holds(ctx, env));
            assert(!holds(goals@, env));
            assert(!holds(facts@, env));
        }
    }
    true
}

/// An election must select the same thread in any two active valuations.
pub open spec fn unique(ctx: ArithContext, guards: Seq<LinearCmp>, guard: LinearCmp) -> bool {
    forall|x: spec_fn(u32) -> int, y: spec_fn(u32) -> int|
        context_holds(ctx, x) && context_holds(ctx, y) && holds(guards, x) && holds(guards, y)
            && #[trigger] eval_linear_cmp(guard, x) && #[trigger] eval_linear_cmp(guard, y) ==> x(
            THREAD_ID,
        ) == y(THREAD_ID)
}

pub(super) fn check_unique(
    ctx: &ArithContext,
    guards: &Vec<LinearCmp>,
    guard: &LinearCmp,
    cert: &ArithProofCert,
) -> (ok: bool)
    ensures
        ok ==> unique(*ctx, guards@, *guard),
{
    let id = if guard.rhs.terms.is_empty() {
        guard.rhs.constant
    } else {
        guard.lhs.constant
    };
    let mut facts = super::subst::append(guards, guard.duplicate());
    if matches!(guard.op,CmpOp::Eq) {
        push(
            &mut facts,
            LinearCmp { lhs: guard.rhs.duplicate(), op: CmpOp::Le, rhs: guard.lhs.duplicate() },
        );
    }
    let thread = LinearExpr::single_var(THREAD_ID, VarScope::ThreadLocal);
    if !super::bounds::check_range(ctx, &facts, &thread, id, id, cert) {
        return false;
    }
    proof {
        assert forall|env: spec_fn(u32) -> int|
            context_holds(*ctx, env) && holds(guards@, env) && #[trigger] eval_linear_cmp(
                *guard,
                env,
            ) implies env(THREAD_ID) == id by {
            assert(holds(facts@, env));
            assert(eval_linear_expr(thread, env) == env(THREAD_ID)) by {
                reveal_with_fuel(eval_linear_terms, 2);
            }
        }
    }
    true
}

} // verus!
