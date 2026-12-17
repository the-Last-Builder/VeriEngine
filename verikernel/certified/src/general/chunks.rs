//! Instantiate the declared partition only at matched start/count reads of the
//! same sequence. Different sequences need not occur in increasing chunk order.
#[cfg(verus_only)]
use super::arith_cert::{any_holds, context_holds};
use super::context::*;
use super::ir::*;
use crate::linear::expr_add_checked;
#[cfg(verus_only)]
use crate::{lifting::eval_linear_expr, linear::eval_linear_cmp};
use vstd::prelude::*;

verus! {

#[derive(Copy, Clone)]
pub struct ChunkRead {
    pub partition: usize,
    pub start: usize,
    pub count: usize,
}

pub open spec fn matched(p: ProgramArithContext, r: ChunkRead) -> bool {
    let d = p.chunk_partitions@[r.partition as int];
    let a = p.array_reads@[r.start as int];
    let b = p.array_reads@[r.count as int];
    &&& r.partition < p.chunk_partitions.len()
    &&& r.start < p.array_reads.len() && r.count < p.array_reads.len()
    &&& a.buf_id == d.starts_buf && b.buf_id == d.counts_buf
    &&& linear_expr_eq(a.flat_index, b.flat_index)
}

pub open spec fn bounded(p: ProgramArithContext, env: spec_fn(u32) -> int) -> bool {
    forall|r: ChunkRead| #[trigger]
        matched(p, r) ==> {
            let start = env(p.array_reads@[r.start as int].val_var);
            let count = env(p.array_reads@[r.count as int].val_var);
            0 <= start && 1 <= count && start + count <= env(
                p.chunk_partitions@[r.partition as int].total_chunks_var,
            )
        }
}

pub open spec fn separated(
    p: ProgramArithContext,
    x: spec_fn(u32) -> int,
    y: spec_fn(u32) -> int,
) -> bool {
    forall|a: ChunkRead, b: ChunkRead| #[trigger]
        matched(p, a) && #[trigger] matched(p, b) && a.partition == b.partition ==> {
            let u = p.array_reads@[a.start as int];
            let v = p.array_reads@[b.start as int];
            eval_linear_expr(u.flat_index, x) != eval_linear_expr(v.flat_index, y) ==> (x(u.val_var)
                + x(p.array_reads@[a.count as int].val_var) <= y(v.val_var) || y(v.val_var) + y(
                p.array_reads@[b.count as int].val_var,
            ) <= x(u.val_var))
        }
}

fn reads(p: &ProgramArithContext) -> (out: Vec<ChunkRead>)
    ensures
        forall|i: int| 0 <= i < out.len() ==> matched(*p, #[trigger] out@[i]),
{
    let mut out = Vec::new();
    let mut k = 0;
    while k < p.chunk_partitions.len()
        invariant
            k <= p.chunk_partitions.len(),
            forall|i: int| 0 <= i < out.len() ==> matched(*p, #[trigger] out@[i]),
        decreases p.chunk_partitions.len() - k,
    {
        let d = p.chunk_partitions[k];
        let mut start = 0;
        while start < p.array_reads.len()
            invariant
                k < p.chunk_partitions.len(),
                start <= p.array_reads.len(),
                d == p.chunk_partitions@[k as int],
                forall|i: int| 0 <= i < out.len() ==> matched(*p, #[trigger] out@[i]),
            decreases p.array_reads.len() - start,
        {
            let a = &p.array_reads[start];
            if a.buf_id == d.starts_buf {
                let mut count = 0;
                while count < p.array_reads.len()
                    invariant
                        k < p.chunk_partitions.len(),
                        start < p.array_reads.len(),
                        count <= p.array_reads.len(),
                        d == p.chunk_partitions@[k as int],
                        *a == p.array_reads@[start as int],
                        a.buf_id == d.starts_buf,
                        forall|i: int| 0 <= i < out.len() ==> matched(*p, #[trigger] out@[i]),
                    decreases p.array_reads.len() - count,
                {
                    let b = &p.array_reads[count];
                    if b.buf_id == d.counts_buf && a.flat_index.structural_eq(&b.flat_index) {
                        out.push(ChunkRead { partition: k, start, count });
                    }
                    count += 1;
                }
            }
            start += 1;
        }
        k += 1;
    }
    out
}

pub(super) fn add_bounds(
    ctx: &mut ArithContext,
    p: &ProgramArithContext,
    second: bool,
    global: bool,
) -> (res: Option<()>)
    ensures
        res is Some ==> forall|env: spec_fn(u32) -> int|
            context_holds(*old(ctx), env) && bounded(*p, execution(*p, second, global, env))
                ==> #[trigger] context_holds(*final(ctx), env),
{
    let ranges = reads(p);
    let mut i = 0;
    while i < ranges.len()
        invariant
            i <= ranges.len(),
            forall|j: int| 0 <= j < ranges.len() ==> matched(*p, #[trigger] ranges@[j]),
            forall|env: spec_fn(u32) -> int|
                context_holds(*old(ctx), env) && bounded(*p, execution(*p, second, global, env))
                    ==> #[trigger] context_holds(*ctx, env),
        decreases ranges.len() - i,
    {
        let r = ranges[i];
        assert(matched(*p, r));
        let start = variable(symbol(p, p.array_reads[r.start].val_var, second, global)?);
        let count = variable(symbol(p, p.array_reads[r.count].val_var, second, global)?);
        let total = variable(
            symbol(p, p.chunk_partitions[r.partition].total_chunks_var, second, global)?,
        );
        let end = expr_add_checked(&start, &count)?;
        add_fact(ctx, LinearCmp { lhs: LinearExpr::constant(0), op: CmpOp::Le, rhs: start });
        add_fact(ctx, LinearCmp { lhs: LinearExpr::constant(1), op: CmpOp::Le, rhs: count });
        add_fact(ctx, LinearCmp { lhs: end, op: CmpOp::Le, rhs: total });
        i += 1;
    }
    Some(())
}

pub(super) fn add_separation(ctx: &mut ArithContext, p: &ProgramArithContext) -> (res: Option<()>)
    ensures
        res is Some ==> forall|env: spec_fn(u32) -> int|
            context_holds(*old(ctx), env) && separated(*p, env, execution(*p, true, true, env))
                ==> #[trigger] context_holds(*final(ctx), env),
{
    let ranges = reads(p);
    let mut i = 0;
    while i < ranges.len()
        invariant
            i <= ranges.len(),
            forall|k: int| 0 <= k < ranges.len() ==> matched(*p, #[trigger] ranges@[k]),
            forall|env: spec_fn(u32) -> int|
                context_holds(*old(ctx), env) && separated(*p, env, execution(*p, true, true, env))
                    ==> #[trigger] context_holds(*ctx, env),
        decreases ranges.len() - i,
    {
        let mut j = 0;
        while j < ranges.len()
            invariant
                i < ranges.len(),
                j <= ranges.len(),
                forall|k: int| 0 <= k < ranges.len() ==> matched(*p, #[trigger] ranges@[k]),
                forall|env: spec_fn(u32) -> int|
                    context_holds(*old(ctx), env) && separated(
                        *p,
                        env,
                        execution(*p, true, true, env),
                    ) ==> #[trigger] context_holds(*ctx, env),
            decreases ranges.len() - j,
        {
            let a = ranges[i];
            let b = ranges[j];
            assert(matched(*p, a) && matched(*p, b));
            if a.partition == b.partition {
                let first = &p.array_reads[a.start];
                let second = &p.array_reads[b.start];
                let u = variable(first.val_var);
                let v = variable(symbol(p, second.val_var, true, true)?);
                let nu = variable(p.array_reads[a.count].val_var);
                let nv = variable(symbol(p, p.array_reads[b.count].val_var, true, true)?);
                let mut choices = Vec::new();
                choices.push(
                    LinearCmp {
                        lhs: expr_add_checked(&u, &nu)?,
                        op: CmpOp::Le,
                        rhs: v.duplicate(),
                    },
                );
                choices.push(LinearCmp { lhs: expr_add_checked(&v, &nv)?, op: CmpOp::Le, rhs: u });
                choices.push(
                    LinearCmp {
                        lhs: first.flat_index.duplicate(),
                        op: CmpOp::Eq,
                        rhs: rename(p, &second.flat_index, true, true)?,
                    },
                );
                proof {
                    assert forall|env: spec_fn(u32) -> int|
                        separated(
                            *p,
                            env,
                            execution(*p, true, true, env),
                        ) implies #[trigger] any_holds(choices@, env) by {
                        assert(eval_linear_cmp(choices@[0], env) || eval_linear_cmp(
                            choices@[1],
                            env,
                        ) || eval_linear_cmp(choices@[2], env));
                    }
                }
                add_choices(ctx, choices);
            }
            j += 1;
        }
        i += 1;
    }
    Some(())
}

} // verus!
