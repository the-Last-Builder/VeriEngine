//! Reduce a race to inconsistency of two enabled executions and overlapping spans.
use super::context::*;
use super::ir::*;
#[cfg(verus_only)]
use super::{
    arith_cert::{any_holds, context_holds},
    farkas::holds,
    fast_prove::spec_spans_disjoint,
    writer::physical,
};
use super::{shared::THREAD_ID, subst::push};
use crate::linear::expr_add_checked;
#[cfg(verus_only)]
use crate::{lifting::eval_linear_expr, linear::eval_linear_cmp};
use vstd::prelude::*;

verus! {

pub open spec fn distinct(
    p: ProgramArithContext,
    global: bool,
    threads: bool,
    ctas: bool,
    x: spec_fn(u32) -> int,
    y: spec_fn(u32) -> int,
) -> bool {
    (!threads && !ctas) || (!ctas && x(THREAD_ID) != y(THREAD_ID)) || (global && exists|i: int|
        0 <= i < p.cta_coord_vars@.len() && x(#[trigger] p.cta_coord_vars@[i]) != y(
            p.cta_coord_vars@[i],
        ))
}

fn orders(p: &ProgramArithContext, global: bool, threads: bool, ctas: bool) -> (r: Option<
    Vec<LinearCmp>,
>)
    ensures
        r is Some ==> forall|env: spec_fn(u32) -> int|
            (threads || ctas) && distinct(
                *p,
                global,
                threads,
                ctas,
                env,
                execution(*p, true, global, env),
            ) ==> #[trigger] any_holds((r->Some_0)@, env),
{
    let mut rows = Vec::new();
    if !ctas && threads {
        let a = variable(THREAD_ID);
        let b = variable(symbol(p, THREAD_ID, true, global)?);
        rows.push(LinearCmp { lhs: a.duplicate(), op: CmpOp::Lt, rhs: b.duplicate() });
        rows.push(LinearCmp { lhs: b, op: CmpOp::Lt, rhs: a });
        proof {
            assert forall|env: spec_fn(u32) -> int|
                env(THREAD_ID) != execution(*p, true, global, env)(
                    THREAD_ID,
                ) implies #[trigger] any_holds(rows@, env) by {
                assert(eval_linear_cmp(rows@[0], env) || eval_linear_cmp(rows@[1], env));
            }
        }
    }
    if global {
        if p.cta_coord_vars.is_empty() {
            return None;
        }
        let mut i = 0;
        while i < p.cta_coord_vars.len()
            invariant
                i <= p.cta_coord_vars.len(),
                global,
                forall|env: spec_fn(u32) -> int|
                    !ctas && threads && env(THREAD_ID) != execution(*p, true, global, env)(
                        THREAD_ID,
                    ) ==> #[trigger] any_holds(rows@, env),
                forall|env: spec_fn(u32) -> int, j: int|
                    0 <= j < i && env(#[trigger] p.cta_coord_vars@[j]) != execution(
                        *p,
                        true,
                        global,
                        env,
                    )(p.cta_coord_vars@[j]) ==> #[trigger] any_holds(rows@, env),
            decreases p.cta_coord_vars.len() - i,
        {
            let id = p.cta_coord_vars[i];
            let a = variable(id);
            let b = variable(symbol(p, id, true, global)?);
            let ghost prior = rows@;
            rows.push(LinearCmp { lhs: a.duplicate(), op: CmpOp::Lt, rhs: b.duplicate() });
            rows.push(LinearCmp { lhs: b, op: CmpOp::Lt, rhs: a });
            proof {
                assert forall|env: spec_fn(u32) -> int|
                    any_holds(prior, env) || env(id) != execution(*p, true, global, env)(
                        id,
                    ) implies #[trigger] any_holds(rows@, env) by {
                    if any_holds(prior, env) {
                        let k = choose|k: int|
                            0 <= k < prior.len() && eval_linear_cmp(#[trigger] prior[k], env);
                        assert(eval_linear_cmp(rows@[k], env));
                    } else {
                        assert(eval_linear_cmp(rows@[prior.len() as int], env) || eval_linear_cmp(
                            rows@[prior.len() as int + 1],
                            env,
                        ));
                    }
                }
            }
            i += 1;
        }
    }
    Some(rows)
}

fn add_guards(
    rows: &mut Vec<LinearCmp>,
    p: &ProgramArithContext,
    guards: &Vec<LinearCmp>,
    second: bool,
    global: bool,
) -> (r: Option<()>)
    ensures
        r is Some ==> forall|env: spec_fn(u32) -> int|
            holds(old(rows)@, env) && holds(guards@, execution(*p, second, global, env))
                ==> #[trigger] holds(final(rows)@, env),
{
    let mut i = 0;
    while i < guards.len()
        invariant
            i <= guards.len(),
            forall|env: spec_fn(u32) -> int|
                holds(old(rows)@, env) && holds(guards@, execution(*p, second, global, env))
                    ==> #[trigger] holds(rows@, env),
        decreases guards.len() - i,
    {
        push(rows, comparison(p, &guards[i], second, global)?);
        i += 1;
    }
    Some(())
}

pub open spec fn overlap(
    a: LinearExpr,
    wa: u32,
    b: LinearExpr,
    wb: u32,
    x: spec_fn(u32) -> int,
    y: spec_fn(u32) -> int,
) -> bool {
    !spec_spans_disjoint(eval_linear_expr(a, x), wa as int, eval_linear_expr(b, y), wb as int)
}

fn add_overlap(
    rows: &mut Vec<LinearCmp>,
    p: &ProgramArithContext,
    global: bool,
    a: &LinearExpr,
    wa: u32,
    b: &LinearExpr,
    wb: u32,
) -> (r: Option<()>)
    ensures
        r is Some ==> forall|env: spec_fn(u32) -> int|
            holds(old(rows)@, env) && overlap(*a, wa, *b, wb, env, execution(*p, true, global, env))
                ==> #[trigger] holds(final(rows)@, env),
{
    if wa == 0 || wb == 0 {
        return None;
    }
    let first = rename(p, a, false, global)?;
    let second = rename(p, b, true, global)?;
    let ea = expr_add_checked(&first, &LinearExpr::constant(wa as i64))?;
    let eb = expr_add_checked(&second, &LinearExpr::constant(wb as i64))?;
    push(rows, LinearCmp { lhs: second, op: CmpOp::Lt, rhs: ea });
    push(rows, LinearCmp { lhs: first, op: CmpOp::Lt, rhs: eb });
    proof {
        assert forall|env: spec_fn(u32) -> int|
            holds(old(rows)@, env) && overlap(
                *a,
                wa,
                *b,
                wb,
                env,
                execution(*p, true, global, env),
            ) implies #[trigger] holds(rows@, env) by {
            assert(execution(*p, false, global, env) =~= env);
        }
    }
    Some(())
}

pub open spec fn collision(
    ob: ArithObligation,
    p: ProgramArithContext,
    threads: u32,
    env: spec_fn(u32) -> int,
) -> bool {
    let global = ob is GlobalAccessDisjoint;
    let y = execution(p, true, global, env);
    input_domain(p, threads, env) && input_domain(p, threads, y) && match ob {
        ArithObligation::GlobalAccessDisjoint {
            coords,
            box_dims,
            other_coords,
            other_box_dims,
            guards,
            other_guards,
            require_distinct_threads,
            require_distinct_ctas,
            ..
        } => {
            super::arrays::consistent(p, env, y) && super::chunks::separated(p, env, y) && distinct(
                p,
                true,
                require_distinct_threads,
                require_distinct_ctas,
                env,
                y,
            ) && holds(guards@, env) && holds(other_guards@, y) && (forall|i: int|
                0 <= i < coords@.len() ==> overlap(
                    #[trigger] coords@[i],
                    box_dims@[i],
                    other_coords@[i],
                    other_box_dims@[i],
                    env,
                    y,
                ))
        },
        ArithObligation::SharedAccessDisjoint {
            byte_offset,
            width_bytes,
            other_byte_offset,
            other_width_bytes,
            guards,
            other_guards,
            require_distinct_threads,
            swizzle,
            swizzle_row,
            other_swizzle,
            other_swizzle_row,
            ..
        } => {
            distinct(p, false, require_distinct_threads, false, env, y) && holds(guards@, env)
                && holds(other_guards@, y) && !spec_spans_disjoint(
                physical(byte_offset, swizzle, swizzle_row, env),
                width_bytes as int,
                physical(other_byte_offset, other_swizzle, other_swizzle_row, y),
                other_width_bytes as int,
            )
        },
        _ => true,
    }
}

pub open spec fn supported(ob: ArithObligation) -> bool {
    match ob {
        ArithObligation::GlobalAccessDisjoint {
            broadcast_rank_axis,
            other_broadcast_rank_axis,
            ..
        } => !broadcast_rank_axis && !other_broadcast_rank_axis,
        ArithObligation::SharedAccessDisjoint {
            is_cluster,
            swizzle,
            other_swizzle,
            ..
        } => !is_cluster,
        _ => false,
    }
}

/// First append both overlap inequalities for every axis, then the two paths.
/// Distinct execution orders and immutable input relations are separate disjunctions.
pub fn collision_rows(ob: &ArithObligation, p: &ProgramArithContext, threads: u32) -> (r: Option<
    (ArithContext, Vec<LinearCmp>),
>)
    ensures
        r is Some ==> supported(*ob) && forall|env: spec_fn(u32) -> int| #[trigger]
            collision(*ob, *p, threads, env) ==> context_holds((r->Some_0).0, env) && holds(
                (r->Some_0).1@,
                env,
            ),
{
    let mut rows = Vec::new();
    let (global, dt, dc, a, b) = match ob {
        ArithObligation::GlobalAccessDisjoint {
            coords,
            box_dims,
            other_coords,
            other_box_dims,
            guards,
            other_guards,
            require_distinct_threads,
            require_distinct_ctas,
            broadcast_rank_axis,
            other_broadcast_rank_axis,
            dims,
            ..
        } => {
            if *broadcast_rank_axis || *other_broadcast_rank_axis || coords.is_empty()
                || coords.len() != dims.len() || coords.len() != other_coords.len() || coords.len()
                != box_dims.len() || coords.len() != other_box_dims.len() {
                return None;
            }
            let mut i = 0;
            while i < coords.len()
                invariant
                    i <= coords.len() == other_coords.len() == box_dims.len()
                        == other_box_dims.len(),
                    forall|env: spec_fn(u32) -> int| #[trigger]
                        holds(rows@, env) || !(forall|j: int|
                            0 <= j < coords.len() ==> overlap(
                                #[trigger] coords@[j],
                                box_dims@[j],
                                other_coords@[j],
                                other_box_dims@[j],
                                env,
                                execution(*p, true, true, env),
                            )),
                decreases coords.len() - i,
            {
                add_overlap(
                    &mut rows,
                    p,
                    true,
                    &coords[i],
                    box_dims[i],
                    &other_coords[i],
                    other_box_dims[i],
                )?;
                i += 1;
            }
            proof {
                assert forall|env: spec_fn(u32) -> int| #[trigger]
                    collision(*ob, *p, threads, env) implies holds(rows@, env) by {}
            }
            (true, *require_distinct_threads, *require_distinct_ctas, guards, other_guards)
        },
        ArithObligation::SharedAccessDisjoint {
            byte_offset,
            width_bytes,
            other_byte_offset,
            other_width_bytes,
            guards,
            other_guards,
            require_distinct_threads,
            is_cluster,
            swizzle,
            other_swizzle,
            swizzle_row,
            other_swizzle_row,
            ..
        } => {
            if *is_cluster || !super::xor::logical_overlap(
                p,
                threads,
                byte_offset,
                *width_bytes,
                *swizzle,
                swizzle_row,
                other_byte_offset,
                *other_width_bytes,
                *other_swizzle,
                other_swizzle_row,
            ) {
                return None;
            }
            add_overlap(
                &mut rows,
                p,
                false,
                byte_offset,
                *width_bytes,
                other_byte_offset,
                *other_width_bytes,
            )?;
            (false, *require_distinct_threads, false, guards, other_guards)
        },
        _ => return None,
    };
    let ghost overlap_rows = rows@;
    add_guards(&mut rows, p, a, false, global)?;
    add_guards(&mut rows, p, b, true, global)?;
    let mut ctx = ArithContext {
        bounds: Vec::new(),
        definitions: Vec::new(),
        disjunctions: Vec::new(),
    };
    let ghost empty = ctx;
    let choices = orders(p, global, dt, dc)?;
    if dt || dc {
        add_choices(&mut ctx, choices);
    }
    let ghost initial = ctx;
    add_execution(&mut ctx, p, threads, false, global)?;
    let ghost first = ctx;
    add_execution(&mut ctx, p, threads, true, global)?;
    proof {
        assert forall|env: spec_fn(u32) -> int| #[trigger]
            collision(*ob, *p, threads, env) implies context_holds(ctx, env) && holds(
            rows@,
            env,
        ) by {
            assert(execution(*p, false, global, env) =~= env);
            assert(holds(overlap_rows, env));
            assert(context_holds(empty, env));
            if dt || dc {
                assert(any_holds(choices@, env));
            }
            assert(context_holds(initial, env));
            assert(context_holds(first, env));
        }
    }
    if global {
        super::chunks::add_separation(&mut ctx, p)?;
        super::arrays::add_relations(&mut ctx, p)?;
    }
    Some((ctx, rows))
}

} // verus!
