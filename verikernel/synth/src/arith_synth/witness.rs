//! Construct bounded affine writers by solving each address equation for its binder.
use super::{Cert, cmp, constant, empty_context, farkas::prove, range, variable};
use verikernel_certified::general::{THREAD_ID, ir::*};
use verikernel_certified::linear::{
    expr_add_checked as add, expr_div_exact_checked as divide, expr_scale_checked as scale,
    expr_sub_checked as sub,
};

type Substitution = Vec<(u32, LinearExpr)>;

fn substitute(e: &LinearExpr, subst: &Substitution) -> Option<LinearExpr> {
    let mut result = constant(e.constant);
    for t in &e.terms {
        let original = LinearExpr::single_var(t.var_id, t.scope);
        let value = subst
            .iter()
            .find(|(id, _)| *id == t.var_id)
            .map_or(&original, |(_, x)| x);
        result = add(&result, &scale(value, t.coeff)?)?;
    }
    Some(result)
}

fn instantiate(
    body: &[LinearCmp],
    vars: &[VarIntervalBound],
    subst: &Substitution,
) -> Option<Vec<LinearCmp>> {
    let mut rows = vec![];
    for row in body {
        rows.push(cmp(
            substitute(&row.lhs, subst)?,
            row.op,
            substitute(&row.rhs, subst)?,
        ));
    }
    for (b, (_, x)) in vars.iter().zip(subst) {
        rows.extend(range(x, b.lo, b.hi));
    }
    Some(rows)
}

fn isolate(id: u32, left: &LinearExpr, right: &LinearExpr) -> Option<LinearExpr> {
    let mut delta = sub(right, left)?;
    let index = delta.terms.iter().position(|t| t.var_id == id)?;
    let coeff = delta.terms.remove(index).coeff.checked_neg()?;
    divide(&delta, coeff)
}

pub(super) fn existential(
    ctx: &ArithContext,
    facts: &[LinearCmp],
    vars: &[VarIntervalBound],
    body: &[LinearCmp],
    write: &[LinearExpr],
    target: &[LinearExpr],
) -> Option<Cert> {
    if write.len() != target.len() || vars.len() > 32 {
        return None;
    }
    let mut choices = vec![];
    for v in vars {
        let mut candidates = vec![];
        for (lhs, rhs) in write
            .iter()
            .zip(target)
            .chain(body.iter().map(|r| (&r.lhs, &r.rhs)))
        {
            if let Some(x) = isolate(v.var_id, lhs, rhs)
                && vars.iter().all(|b| x.free_of_var(b.var_id))
                && !candidates.contains(&x)
            {
                candidates.push(x);
            }
        }
        candidates.extend([constant(v.lo), constant(v.hi)]);
        choices.push(candidates);
    }
    let mut indices = vec![0; vars.len()];
    for _ in 0..128 {
        let subst: Substitution = vars
            .iter()
            .zip(&choices)
            .zip(&indices)
            .map(|((v, exprs), &i)| (v.var_id, exprs[i].duplicate()))
            .collect();
        let mut rows = instantiate(body, vars, &subst)?;
        for (w, t) in write.iter().zip(target) {
            let x = substitute(w, &subst)?;
            rows.push(cmp(x.duplicate(), CmpOp::Le, t.duplicate()));
            rows.push(cmp(x, CmpOp::Ge, t.duplicate()));
        }
        if let Some(inner) = prove(ctx, facts, &rows) {
            return Some(Cert::WitnessInst {
                subst,
                inner: Box::new(inner),
            });
        }
        let next = indices
            .iter()
            .zip(&choices)
            .position(|(&i, es)| i + 1 < es.len())?;
        indices[..next].fill(0);
        indices[next] += 1;
    }
    None
}

pub(super) fn initialized(
    ctx: &ArithContext,
    facts: &[LinearCmp],
    read: &LinearExpr,
    width: u32,
    writers: &[SharedWriteSpec],
) -> Option<Cert> {
    let read_end = add(read, &constant(width.into()))?;
    for writer in writers {
        if writer.is_cluster
            || writer.dest_rank.is_some()
            || writer.swizzle != SwizzleKind::Linear
            || width == 0
            || writer.width_bytes < width
        {
            continue;
        }
        let mut candidates = vec![vec![]]; // Empty substitution denotes the reader itself.
        if let [thread] = ctx.bounds.as_slice()
            && thread.var_id == THREAD_ID
        {
            if let Some(x) = isolate(THREAD_ID, &writer.byte_offset, read)
                && x.free_of_var(THREAD_ID)
            {
                candidates.push(vec![(THREAD_ID, x)]);
            }
            candidates.push(vec![(THREAD_ID, constant(thread.lo))]);
        }
        for subst in candidates {
            let vars = if subst.is_empty() {
                &[][..]
            } else {
                &ctx.bounds
            };
            let mut rows = instantiate(&writer.guards, vars, &subst)?;
            let base = substitute(&writer.byte_offset, &subst)?;
            let end = add(&base, &constant(writer.width_bytes.into()))?;
            rows.push(cmp(base, CmpOp::Le, read.duplicate()));
            rows.push(cmp(read_end.duplicate(), CmpOp::Le, end));
            if let Some(inner) = prove(ctx, facts, &rows) {
                return Some(Cert::WitnessInst {
                    subst,
                    inner: Box::new(inner),
                });
            }
        }
    }
    None
}

pub(super) fn separate(a: &LinearExpr, wa: u32, b: &LinearExpr, wb: u32) -> Option<Cert> {
    if wa == 0
        || wb == 0
        || a.terms
            .iter()
            .chain(&b.terms)
            .any(|t| t.var_id != THREAD_ID || t.scope != VarScope::ThreadLocal)
    {
        return None;
    }
    let b = b.rename_vars(&vec![(THREAD_ID, 1)]);
    let facts = [
        cmp(b.duplicate(), CmpOp::Lt, add(a, &constant(wa.into()))?),
        cmp(a.duplicate(), CmpOp::Lt, add(&b, &constant(wb.into()))?),
    ];
    let mut ctx = empty_context();
    ctx.disjunctions.push(vec![
        cmp(variable(0), CmpOp::Lt, variable(1)),
        cmp(variable(1), CmpOp::Lt, variable(0)),
    ]);
    prove(&ctx, &facts, &[cmp(constant(0), CmpOp::Lt, constant(0))])
}

pub(super) fn mapping(guards: &[LinearCmp], a: &LinearExpr, b: &LinearExpr) -> Option<Cert> {
    let mut parts = vec![];
    for lane in 0..32 {
        let mut thread = constant(lane);
        thread.terms.push(LinearTerm {
            var_id: THREAD_ID,
            coeff: 32,
            scope: VarScope::WarpUniform,
        });
        let subst = vec![(THREAD_ID, thread)];
        let facts = instantiate(guards, &[], &subst)?;
        let mut rows = vec![];
        for (e, n) in [(a, lane / 4 + 8 * (lane % 2)), (b, lane / 4)] {
            let x = substitute(e, &subst)?;
            rows.push(cmp(x.duplicate(), CmpOp::Le, constant(n)));
            rows.push(cmp(x, CmpOp::Ge, constant(n)));
        }
        parts.push(prove(&empty_context(), &facts, &rows)?);
    }
    Some(Cert::Conjunction { parts })
}
