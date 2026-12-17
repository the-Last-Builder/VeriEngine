//! Relations on the observed elements of a shared immutable input. The domain
//! supplies the load bindings; the checker derives the clauses used by replay.
#[cfg(verus_only)]
use super::arith_cert::{any_holds, context_holds};
use super::context::*;
use super::ir::*;
#[cfg(verus_only)]
use crate::{lifting::eval_linear_expr, linear::eval_linear_cmp};
use vstd::prelude::*;

verus! {

pub(super) fn same_invariant(a: ArrayElemInvariant, b: ArrayElemInvariant) -> (yes: bool)
    ensures
        yes == (a == b),
{
    match (a, b) {
        (ArrayElemInvariant::None, ArrayElemInvariant::None)
        | (ArrayElemInvariant::Unique, ArrayElemInvariant::Unique) => true,
        (
            ArrayElemInvariant::UniqueExcept { sentinel: x },
            ArrayElemInvariant::UniqueExcept { sentinel: y },
        ) => x == y,
        _ => false,
    }
}

pub open spec fn read_only(launch: LaunchContract, id: u32) -> bool {
    exists|i: int| #[trigger]
        super::vc_gen::buffer_at(launch.buffers@, id, i) && !launch.buffers@[i].writable
            && launch.buffers@[i].elem_bytes == 4
}

pub open spec fn read_only_contract(p: ProgramArithContext, launch: LaunchContract) -> bool {
    forall|i: int|
        0 <= i < p.array_reads@.len() ==> read_only(launch, (#[trigger] p.array_reads@[i]).buf_id)
}

pub(super) fn read_only_inputs(p: &ProgramArithContext, launch: &LaunchContract) -> (ok: bool)
    ensures
        ok ==> read_only_contract(*p, *launch),
{
    let mut i = 0;
    while i < p.array_reads.len()
        invariant
            i <= p.array_reads.len(),
            forall|j: int| 0 <= j < i ==> read_only(*launch, (#[trigger] p.array_reads@[j]).buf_id),
        decreases p.array_reads.len() - i,
    {
        let id = p.array_reads[i].buf_id;
        let Some(k) = super::vc_gen::find_buffer(&launch.buffers, id) else {
            return false;
        };
        if launch.buffers[k].writable || launch.buffers[k].elem_bytes != 4 {
            return false;
        }
        assert(read_only(*launch, id));
        i += 1;
    }
    true
}

pub open spec fn related(
    a: ArrayReadDef,
    b: ArrayReadDef,
    x: spec_fn(u32) -> int,
    y: spec_fn(u32) -> int,
) -> bool {
    let same_index = eval_linear_expr(a.flat_index, x) == eval_linear_expr(b.flat_index, y);
    let u = x(a.val_var);
    let v = y(b.val_var);
    a.buf_id == b.buf_id ==> {
        &&& same_index ==> u == v
        &&& match a.invariant {
            ArrayElemInvariant::None => true,
            ArrayElemInvariant::Unique => !same_index ==> u != v,
            ArrayElemInvariant::UniqueExcept { sentinel } => !same_index && u != sentinel && v
                != sentinel ==> u != v,
        }
    }
}

pub open spec fn consistent(
    p: ProgramArithContext,
    x: spec_fn(u32) -> int,
    y: spec_fn(u32) -> int,
) -> bool {
    forall|i: int, j: int|
        0 <= i < p.array_reads@.len() && 0 <= j < p.array_reads@.len() ==> #[trigger] related(
            p.array_reads@[i],
            p.array_reads@[j],
            x,
            y,
        )
}

fn add_pair(
    ctx: &mut ArithContext,
    p: &ProgramArithContext,
    a: &ArrayReadDef,
    b: &ArrayReadDef,
) -> (r: Option<()>)
    ensures
        r is Some ==> forall|env: spec_fn(u32) -> int|
            context_holds(*old(ctx), env) && related(*a, *b, env, execution(*p, true, true, env))
                ==> #[trigger] context_holds(*final(ctx), env),
{
    if a.buf_id != b.buf_id {
        return Some(());
    }
    let i = &a.flat_index;
    let j = rename(p, &b.flat_index, true, true)?;
    let u = variable(a.val_var);
    let id = symbol(p, b.val_var, true, true)?;
    let v = variable(id);
    if !matches!(a.invariant, ArrayElemInvariant::None) {
        let mut injective = Vec::new();
        injective.push(LinearCmp { lhs: u.duplicate(), op: CmpOp::Lt, rhs: v.duplicate() });
        injective.push(LinearCmp { lhs: v.duplicate(), op: CmpOp::Lt, rhs: u.duplicate() });
        injective.push(LinearCmp { lhs: i.duplicate(), op: CmpOp::Eq, rhs: j.duplicate() });
        if let ArrayElemInvariant::UniqueExcept { sentinel } = a.invariant {
            injective.push(
                LinearCmp {
                    lhs: u.duplicate(),
                    op: CmpOp::Eq,
                    rhs: LinearExpr::constant(sentinel),
                },
            );
            injective.push(
                LinearCmp {
                    lhs: v.duplicate(),
                    op: CmpOp::Eq,
                    rhs: LinearExpr::constant(sentinel),
                },
            );
        }
        proof {
            assert forall|env: spec_fn(u32) -> int|
                related(*a, *b, env, execution(*p, true, true, env)) implies #[trigger] any_holds(
                injective@,
                env,
            ) by {
                let y = execution(*p, true, true, env);
                assert(eval_linear_expr(u, env) == env(a.val_var));
                assert(eval_linear_expr(v, env) == env(id) == y(b.val_var));
                assert(eval_linear_expr(j, env) == eval_linear_expr(b.flat_index, y));
                if env(a.val_var) != y(b.val_var) {
                    assert(eval_linear_cmp(injective@[0], env) || eval_linear_cmp(
                        injective@[1],
                        env,
                    ));
                } else if eval_linear_expr(*i, env) == eval_linear_expr(j, env) {
                    assert(eval_linear_cmp(injective@[2], env));
                } else {
                    assert(a.invariant is UniqueExcept);
                    assert(injective.len() == 5);
                    assert(eval_linear_cmp(injective@[3], env) || eval_linear_cmp(
                        injective@[4],
                        env,
                    ));
                }
            }
        }
        add_choices(ctx, injective);
    }
    let mut congruent = Vec::new();
    congruent.push(LinearCmp { lhs: u, op: CmpOp::Eq, rhs: v });
    congruent.push(LinearCmp { lhs: i.duplicate(), op: CmpOp::Lt, rhs: j.duplicate() });
    congruent.push(LinearCmp { lhs: j, op: CmpOp::Lt, rhs: i.duplicate() });
    proof {
        assert forall|env: spec_fn(u32) -> int|
            related(*a, *b, env, execution(*p, true, true, env)) implies #[trigger] any_holds(
            congruent@,
            env,
        ) by {
            assert(eval_linear_cmp(congruent@[0], env) || eval_linear_cmp(congruent@[1], env)
                || eval_linear_cmp(congruent@[2], env));
        }
    }
    add_choices(ctx, congruent);
    Some(())
}

pub(super) fn add_relations(ctx: &mut ArithContext, p: &ProgramArithContext) -> (r: Option<()>)
    ensures
        r is Some ==> forall|env: spec_fn(u32) -> int|
            context_holds(*old(ctx), env) && consistent(*p, env, execution(*p, true, true, env))
                ==> #[trigger] context_holds(*final(ctx), env),
{
    let mut i = 0;
    while i < p.array_reads.len()
        invariant
            i <= p.array_reads.len(),
            forall|env: spec_fn(u32) -> int|
                context_holds(*old(ctx), env) && consistent(*p, env, execution(*p, true, true, env))
                    ==> #[trigger] context_holds(*ctx, env),
        decreases p.array_reads.len() - i,
    {
        let mut j = 0;
        while j < p.array_reads.len()
            invariant
                i < p.array_reads.len(),
                j <= p.array_reads.len(),
                forall|env: spec_fn(u32) -> int|
                    context_holds(*old(ctx), env) && consistent(
                        *p,
                        env,
                        execution(*p, true, true, env),
                    ) ==> #[trigger] context_holds(*ctx, env),
            decreases p.array_reads.len() - j,
        {
            add_pair(ctx, p, &p.array_reads[i], &p.array_reads[j])?;
            j += 1;
        }
        i += 1;
    }
    Some(())
}

} // verus!
