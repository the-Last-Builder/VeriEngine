//! Find affine writer substitutions from the finite thread domain. Samples guide
//! search only; guards, complete local definitions and coverage are replayed.
use super::{Cert, ProgramArithContext, THREAD_ID, add, cmp, constant, prove, scale, variable};
use std::collections::{BTreeMap, BTreeSet};
use verikernel_certified::general::{ir::*, writer::writer_rows};
use verikernel_certified::linear::expr_interval_bounds;

type Samples = BTreeMap<u32, Vec<i64>>;
type Subst = Vec<(u32, LinearExpr)>;

fn eval(e: &LinearExpr, values: &Samples, i: usize) -> Option<i64> {
    e.terms.iter().try_fold(e.constant, |x, t| {
        x.checked_add(values.get(&t.var_id)?.get(i)?.checked_mul(t.coeff)?)
    })
}

fn active(rows: &[LinearCmp], values: &Samples, i: usize) -> bool {
    rows.iter().all(|r| {
        let (Some(x), Some(y)) = (eval(&r.lhs, values, i), eval(&r.rhs, values, i)) else {
            return true;
        };
        match r.op {
            CmpOp::Le => x <= y,
            CmpOp::Lt => x < y,
            CmpOp::Ge => x >= y,
            CmpOp::Gt => x > y,
            CmpOp::Eq => x == y,
            CmpOp::Ne => x != y,
        }
    })
}

fn sample(p: &ProgramArithContext, n: usize) -> Samples {
    let mut values = Samples::from([(THREAD_ID, (0..n as i64).collect())]);
    loop {
        let before = values.len();
        for (q, r, x, d) in &p.euclidean_defs {
            if values.contains_key(q) {
                continue;
            }
            let Ok(divisor) = i64::try_from(*d) else {
                continue;
            };
            if divisor <= 0 {
                continue;
            }
            if let Some(xs) = (0..n)
                .map(|i| eval(x, &values, i))
                .collect::<Option<Vec<_>>>()
            {
                values.insert(*q, xs.iter().map(|v| v.div_euclid(divisor)).collect());
                values.insert(*r, xs.iter().map(|v| v.rem_euclid(divisor)).collect());
            }
        }
        for (id, x) in &p.linear_defs {
            if values.contains_key(id) {
                continue;
            }
            if let Some(xs) = (0..n)
                .map(|i| eval(x, &values, i))
                .collect::<Option<Vec<_>>>()
            {
                values.insert(*id, xs);
            }
        }
        if values.len() == before {
            break;
        }
    }
    values
}

// Prefer splitting on a row index to splitting on the corresponding byte
// address. This avoids fractional row boundaries in the linear relaxation.
fn split(read: &LinearExpr, limit: i64, ctx: &ArithContext) -> Option<(LinearExpr, i64)> {
    let (index, term) = read.terms.iter().enumerate().max_by_key(|(_, t)| t.coeff)?;
    if term.coeff <= 0 {
        return None;
    }
    let mut residual = read.duplicate();
    residual.terms.remove(index);
    let (lo, hi) = expr_interval_bounds(&residual, &ctx.bounds)?;
    let bound = limit.checked_sub(lo)?.div_euclid(term.coeff);
    if bound.checked_mul(term.coeff)?.checked_add(hi)? > limit {
        return None;
    }
    Some((variable(term.var_id), bound))
}

fn fit(
    values: &Samples,
    inputs: &[usize],
    target: &[i64],
    depth: usize,
    budget: &mut usize,
) -> Option<LinearExpr> {
    *budget = budget.checked_sub(1)?;
    let first = *target.first()?;
    let Some(j) = target.iter().position(|&v| v != first) else {
        return Some(constant(first));
    };
    if depth == 0 {
        return None;
    }
    let delta = target[j].checked_sub(first)?;
    for (&id, column) in values {
        let step = column[inputs[j]].checked_sub(column[inputs[0]])?;
        if step == 0 || delta.checked_rem(step)? != 0 {
            continue;
        }
        let coeff = delta.checked_div(step)?;
        let residual = inputs
            .iter()
            .zip(target)
            .map(|(&i, y)| y.checked_sub(column[i].checked_mul(coeff)?))
            .collect::<Option<Vec<_>>>()?;
        if residual[..=j].iter().any(|&v| v != residual[0]) {
            continue;
        }
        if let Some(rest) = fit(values, inputs, &residual, depth - 1, budget) {
            return add(&rest, &scale(&variable(id), coeff)?);
        }
    }
    None
}

fn inferred(
    p: &ProgramArithContext,
    values: &Samples,
    read: &LinearExpr,
    guards: &[LinearCmp],
    writer: &SharedWriteSpec,
) -> Option<Subst> {
    let n = values.get(&THREAD_ID)?.len();
    let mut addresses = BTreeMap::new();
    for i in 0..n {
        if active(&writer.guards, values, i) {
            addresses
                .entry(eval(&writer.byte_offset, values, i)?)
                .or_insert(i);
        }
    }
    let mut inputs = vec![];
    let mut outputs = vec![];
    for i in 0..n {
        if active(guards, values, i) {
            inputs.push(i);
            outputs.push(*addresses.get(&eval(read, values, i)?)?);
        }
    }
    let mut ids = BTreeSet::from([THREAD_ID]);
    for e in std::iter::once(&writer.byte_offset)
        .chain(&writer.swizzle_row)
        .chain(writer.guards.iter().flat_map(|c| [&c.lhs, &c.rhs]))
    {
        ids.extend(e.terms.iter().map(|t| t.var_id));
    }
    loop {
        let before = ids.len();
        for (id, x) in p.linear_defs.iter().rev() {
            if ids.contains(id) {
                ids.extend(x.terms.iter().map(|t| t.var_id));
            }
        }
        for (q, r, x, _) in p.euclidean_defs.iter().rev() {
            if ids.contains(q) || ids.contains(r) {
                ids.extend([*q, *r]);
                ids.extend(x.terms.iter().map(|t| t.var_id));
            }
        }
        if ids.len() == before {
            break;
        }
    }
    let direct: Samples = read
        .terms
        .iter()
        .filter_map(|t| values.get(&t.var_id).map(|xs| (t.var_id, xs.clone())))
        .collect();
    let mut result = vec![];
    for id in ids {
        if id != THREAD_ID && !p.thread_local_vars.contains(&id) {
            continue;
        }
        let xs = values.get(&id)?;
        let target: Vec<_> = outputs.iter().map(|&i| xs[i]).collect();
        let expr = [&direct, values]
            .into_iter()
            .find_map(|xs| (1..=5).find_map(|depth| fit(xs, &inputs, &target, depth, &mut 128)))?;
        result.push((id, expr));
    }
    Some(result)
}

struct Search<'a> {
    ob: &'a ArithObligation,
    writers: &'a [SharedWriteSpec],
    ctx: &'a ArithContext,
    p: &'a ProgramArithContext,
    threads: u32,
    samples: Option<Samples>,
}

impl Search<'_> {
    fn attempt(&self, w: &SharedWriteSpec, guards: &[LinearCmp], subst: Subst) -> Option<Cert> {
        let rows = writer_rows(self.ob, self.p, self.threads, w, &subst)?;
        let inner = prove(self.ctx, guards, &rows)?;
        Some(Cert::WitnessInst {
            subst,
            inner: Box::new(inner),
        })
    }

    fn branch(&mut self, guards: &mut Vec<LinearCmp>, depth: usize) -> Option<Cert> {
        let ArithObligation::SharedReadInitialized {
            byte_offset: read,
            width_bytes,
            swizzle,
            ..
        } = self.ob
        else {
            return None;
        };
        let mut boundaries = BTreeSet::new();
        // Prefer a small complete tiling before trying later, partial writers.
        let mut stride_ends = BTreeSet::new();
        for w in self.writers {
            if w.swizzle != *swizzle || w.width_bytes < *width_bytes || w.is_cluster {
                continue;
            }
            if w.byte_offset == *read
                && let Some(c) = self.attempt(w, guards, vec![])
            {
                return Some(c);
            }
            if let Some((_, hi)) = expr_interval_bounds(&w.byte_offset, &self.ctx.bounds) {
                boundaries.insert(hi);
                if let [t] = w.byte_offset.terms.as_slice()
                    && t.var_id == THREAD_ID
                    && t.coeff == i64::from(w.width_bytes)
                {
                    stride_ends.insert(hi);
                }
            }
            if w.byte_offset.terms.iter().all(|t| t.var_id == THREAD_ID) {
                let Some(a) = verikernel_certified::linear::expr_sub_checked(
                    read,
                    &constant(w.byte_offset.constant),
                ) else {
                    continue;
                };
                if let [t] = w.byte_offset.terms.as_slice()
                    && let Some(x) =
                        verikernel_certified::linear::expr_div_exact_checked(&a, t.coeff)
                    && let Some(c) = self.attempt(w, guards, vec![(THREAD_ID, x)])
                {
                    return Some(c);
                }
                if w.byte_offset.terms.is_empty()
                    && let Some(c) = self.attempt(w, guards, vec![])
                {
                    return Some(c);
                }
            }
            let values = self
                .samples
                .get_or_insert_with(|| sample(self.p, self.threads as usize));
            if let Some(subst) = inferred(self.p, values, read, guards, w)
                && let Some(c) = self.attempt(w, guards, subst)
            {
                return Some(c);
            }
        }
        if depth == 0 || boundaries.len() < 2 {
            return None;
        }
        let (lo, hi) = expr_interval_bounds(read, &self.ctx.bounds)?;
        if stride_ends.len() > 1
            && stride_ends.iter().any(|b| {
                *b >= lo
                    && *b < hi
                    && !guards
                        .iter()
                        .any(|r| r.lhs == *read && r.rhs == constant(*b))
            })
        {
            boundaries = stride_ends;
        }
        let mut cuts: Vec<_> = boundaries
            .into_iter()
            .filter(|&b| lo <= b && b < hi)
            .map(|b| split(read, b, self.ctx).unwrap_or_else(|| (read.duplicate(), b)))
            .filter(|(x, b)| {
                !guards.iter().any(|r| {
                    r.lhs == *x
                        && r.rhs.terms.is_empty()
                        && match r.op {
                            CmpOp::Gt => r.rhs.constant >= *b,
                            CmpOp::Le => r.rhs.constant <= *b,
                            _ => false,
                        }
                })
            })
            .collect();
        if cuts.is_empty() {
            // Interleaved writers may own alternating groups of rows while
            // their overall address envelopes overlap the entire read.
            for t in &read.terms {
                let b = self.ctx.bounds.iter().find(|b| b.var_id == t.var_id)?;
                let x = variable(t.var_id);
                if b.lo < b.hi && !guards.iter().any(|g| g.lhs == x) {
                    cuts.push((x, b.lo.midpoint(b.hi)));
                }
            }
        }
        let (expr, bound) = cuts.get(cuts.len() / 2)?;
        let row = cmp(expr.duplicate(), CmpOp::Le, constant(*bound));
        guards.push(row.duplicate());
        let le = self.branch(guards, depth - 1);
        guards.pop();
        let le = le?;
        guards.push(row.negated());
        let gt = self.branch(guards, depth - 1);
        guards.pop();
        Some(Cert::CaseSplit {
            expr: expr.duplicate(),
            bound: *bound,
            le_branch: Box::new(le),
            gt_branch: Box::new(gt?),
        })
    }
}

pub(super) fn initialized(
    ob: &ArithObligation,
    ctx: &ArithContext,
    p: &ProgramArithContext,
    threads: u32,
) -> Option<Cert> {
    let ArithObligation::SharedReadInitialized {
        site_id,
        region_id,
        guards,
        writers,
        width_bytes,
        byte_offset,
        swizzle,
        addr_lanes,
        ..
    } = ob
    else {
        return None;
    };
    let mut search = Search {
        ob,
        writers,
        ctx,
        p,
        threads,
        samples: None,
    };
    let mut guards = duplicate_guards(guards);
    if let Some(c) = search.branch(&mut guards, 5) {
        return Some(c);
    }
    if *swizzle != SwizzleKind::Linear {
        return None;
    }
    let size = writers
        .iter()
        .filter(|w| w.swizzle == SwizzleKind::Linear && !w.is_cluster)
        .map(|w| w.width_bytes)
        .filter(|&n| n > 0 && n < *width_bytes && width_bytes.is_multiple_of(n))
        .max()?;
    let count = *width_bytes / size;
    if count > 32 {
        return None;
    }
    let mut parts = Vec::new();
    for i in 0..count {
        let piece = ArithObligation::SharedReadInitialized {
            site_id: *site_id,
            region_id: *region_id,
            byte_offset: add(byte_offset, &constant(i64::from(i * size)))?,
            width_bytes: size,
            swizzle: SwizzleKind::Linear,
            swizzle_row: None,
            addr_lanes: *addr_lanes,
            guards: vec![],
            writers: vec![],
        };
        let mut sub = Search {
            ob: &piece,
            writers,
            ctx,
            p,
            threads,
            samples: search.samples.take(),
        };
        parts.push(sub.branch(&mut guards, 5)?);
        search.samples = sub.samples;
    }
    Some(Cert::Conjunction { parts })
}
