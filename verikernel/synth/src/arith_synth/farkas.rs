//! Exact Fourier–Motzkin projection with a sparse derivation attached to every row.
use super::{Cert, cmp, constant, variable};
use std::collections::{BTreeMap, BTreeSet};
use verikernel_certified::general::{context::SHADOW, ir::*};

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Source {
    Premise(usize),
    Lower(u32),
    Upper(u32),
    NegatedGoal,
}

// Rows denote `terms + constant <= 0`. Keep multipliers integral throughout;
// dropping a row on overflow or exhausting the search budget cannot prove a goal.
struct Row {
    terms: BTreeMap<u32, i128>,
    constant: i128,
    weights: BTreeMap<Source, i128>,
}

fn accumulate<K: Ord + Copy>(dst: &mut BTreeMap<K, i128>, key: K, delta: i128) -> Option<()> {
    let value = dst.entry(key).or_default();
    *value = value.checked_add(delta)?;
    if *value == 0 {
        dst.remove(&key);
    }
    Some(())
}

fn gcd(mut x: i128, mut y: i128) -> i128 {
    while y != 0 {
        (x, y) = (y, x % y);
    }
    x
}

impl Row {
    fn new(c: &LinearCmp, source: Source) -> Option<Self> {
        let (a, b) = match c.op {
            CmpOp::Lt | CmpOp::Le | CmpOp::Eq => (&c.lhs, &c.rhs),
            CmpOp::Gt | CmpOp::Ge => (&c.rhs, &c.lhs),
            CmpOp::Ne => return None,
        };
        let mut terms = BTreeMap::new();
        for (expr, sign) in [(a, 1), (b, -1)] {
            for t in &expr.terms {
                accumulate(&mut terms, t.var_id, sign * i128::from(t.coeff))?;
            }
        }
        Some(Self {
            terms,
            constant: i128::from(a.constant) - i128::from(b.constant)
                + i128::from(matches!(c.op, CmpOp::Lt | CmpOp::Gt)),
            weights: BTreeMap::from([(source, 1)]),
        })
    }

    fn eliminate(&self, other: &Self, id: u32) -> Option<Self> {
        let a = self.terms[&id];
        let b = other.terms[&id].checked_neg()?;
        let g = gcd(a, b);
        let mut out = Self {
            terms: BTreeMap::new(),
            constant: 0,
            weights: BTreeMap::new(),
        };
        for (row, scale) in [(self, b / g), (other, a / g)] {
            out.constant = out.constant.checked_add(row.constant.checked_mul(scale)?)?;
            for (&key, &value) in &row.terms {
                accumulate(&mut out.terms, key, value.checked_mul(scale)?)?;
            }
            for (&key, &weight) in &row.weights {
                accumulate(&mut out.weights, key, weight.checked_mul(scale)?)?;
            }
        }
        Some(out)
    }

    fn certificate(&self) -> Option<Cert> {
        if !self.terms.is_empty() || self.constant <= 0 {
            return None;
        }
        let mut premise_weights = vec![];
        let mut concl_weight = 0;
        let mut var_lb_weights = vec![];
        let mut var_ub_weights = vec![];
        let g = self.weights.values().copied().fold(0, gcd);
        for (&key, &weight) in &self.weights {
            let w = u64::try_from(weight / g).ok()?;
            match key {
                Source::Premise(i) => premise_weights.push((i, w)),
                Source::Lower(id) => var_lb_weights.push((id, w)),
                Source::Upper(id) => var_ub_weights.push((id, w)),
                Source::NegatedGoal => concl_weight = w,
            }
        }
        Some(Cert::Farkas {
            premise_weights,
            concl_weight,
            var_lb_weights,
            var_ub_weights,
        })
    }

    // A fractional upper bound on an integral linear form suggests an exact split.
    fn cut(&self) -> Option<(LinearExpr, i64)> {
        let mut g = 0;
        for v in self.terms.values() {
            g = gcd(g, v.checked_abs()?);
        }
        if g <= 1 || self.constant % g == 0 {
            return None;
        }
        let mut expr = constant(0);
        for (&var_id, v) in &self.terms {
            expr.terms.push(LinearTerm {
                var_id,
                scope: VarScope::ThreadLocal,
                coeff: i64::try_from(v / g).ok()?,
            });
        }
        Some((
            expr,
            i64::try_from(self.constant.checked_neg()?.div_euclid(g)).ok()?,
        ))
    }
}

// Keep the tightest parallel inequality. Its original integer combination is
// retained, even when the key is normalized for comparison.
fn prune(rows: Vec<Row>) -> Vec<Row> {
    let mut index = BTreeMap::<Vec<(u32, i128)>, (i128, Row)>::new();
    for row in rows {
        let g = row
            .terms
            .values()
            .copied()
            .map(i128::saturating_abs)
            .fold(0, gcd)
            .max(1);
        let key = row.terms.iter().map(|(&k, v)| (k, v / g)).collect();
        let replace = index.get(&key).is_none_or(|(f, r)| {
            row.constant
                .checked_mul(*f)
                .zip(r.constant.checked_mul(g))
                .is_some_and(|(a, b)| a > b)
        });
        if replace {
            index.insert(key, (g, row));
        }
    }
    index.into_values().map(|(_, row)| row).collect()
}

fn project(mut rows: Vec<Row>, cuts: &mut Vec<(LinearExpr, i64)>) -> Option<Cert> {
    let mut budget = 1024usize;
    while !rows.is_empty() {
        rows = prune(rows);
        let mut counts = BTreeMap::<u32, (usize, usize)>::new();
        for row in &rows {
            if let Some(proof) = row.certificate() {
                return Some(proof);
            }
            if cuts.len() < 12
                && let Some(cut) = row.cut()
                && !cuts.contains(&cut)
            {
                cuts.push(cut);
            }
            for (&id, coeff) in &row.terms {
                let (pos, neg) = counts.entry(id).or_default();
                if *coeff > 0 { *pos += 1 } else { *neg += 1 }
            }
        }
        let (id, (pos, neg)) = counts
            .into_iter()
            .min_by_key(|(_, (a, b))| a.saturating_mul(*b))?;
        budget = budget.checked_sub(pos.checked_mul(neg)?.checked_add(1)?)?;
        let (mut positive, mut negative, mut next) = (vec![], vec![], vec![]);
        for row in rows {
            match row.terms.get(&id) {
                Some(&x) if x > 0 => positive.push(row),
                Some(_) => negative.push(row),
                None if !row.terms.is_empty() => next.push(row),
                None => {}
            }
        }
        // Substitute one equality instead of forming a quadratic cross product.
        let equality = positive.iter().enumerate().find_map(|(i, a)| {
            negative
                .iter()
                .position(|b| {
                    a.constant.checked_neg() == Some(b.constant)
                        && a.terms.len() == b.terms.len()
                        && a.terms
                            .iter()
                            .all(|(k, v)| v.checked_neg() == b.terms.get(k).copied())
                })
                .map(|j| (i, j))
        });
        for (i, a) in positive.iter().enumerate() {
            for (j, b) in negative.iter().enumerate() {
                if equality.is_some_and(|(x, y)| i != x && j != y) {
                    continue;
                }
                if let Some(row) = a.eliminate(b, id) {
                    if let Some(proof) = row.certificate() {
                        return Some(proof);
                    }
                    if !row.terms.is_empty() {
                        next.push(row);
                    }
                }
            }
        }
        rows = next;
    }
    None
}

fn interval_proof(mut row: Row, ctx: &ArithContext) -> Option<Cert> {
    for (&id, &coeff) in &row.terms {
        let b = ctx.bounds.iter().find(|b| b.var_id == id)?;
        let (source, value) = if coeff > 0 {
            (Source::Lower(id), b.lo)
        } else {
            (Source::Upper(id), b.hi)
        };
        row.constant = row.constant.checked_add(coeff.checked_mul(value.into())?)?;
        row.weights.insert(source, coeff.checked_abs()?);
    }
    row.terms.clear();
    row.certificate()
}

// Project away low digits with their declared bounds to expose integral cuts
// on the remaining high digits of a tiled or interleaved address.
fn radix_cuts(
    row: &Row,
    bounds: &[VarIntervalBound],
    cuts: &mut Vec<(LinearExpr, i64)>,
) -> Option<()> {
    if row.terms.len() < 2 {
        return Some(());
    }
    let mut coeffs: Vec<_> = row
        .terms
        .values()
        .map(|x| x.checked_abs())
        .collect::<Option<_>>()?;
    coeffs.sort_unstable();
    coeffs.dedup();
    for threshold in coeffs.into_iter().skip(1).rev() {
        let mut high = Row {
            constant: row.constant,
            terms: BTreeMap::new(),
            weights: BTreeMap::new(),
        };
        for (&id, &v) in &row.terms {
            if v.checked_abs()? >= threshold {
                high.terms.insert(id, v);
            } else {
                let b = bounds.iter().find(|b| b.var_id == id)?;
                high.constant =
                    high.constant
                        .checked_add(v.checked_mul(if v > 0 { b.lo } else { b.hi } as i128)?)?;
            }
        }
        if let Some(cut) = high.cut()
            && !cuts.contains(&cut)
        {
            cuts.push(cut);
        }
    }
    Some(())
}

// Tighten quotient cuts suggested by guarded subranges. These are only
// branch suggestions: both branches still need complete certificates.
fn guarded_bounds(ctx: &ArithContext, facts: &[LinearCmp]) -> Vec<VarIntervalBound> {
    let mut bounds = ctx.bounds.clone();

    for row in facts {
        let [x] = row.lhs.terms.as_slice() else {
            continue;
        };
        if x.coeff != 1 || !row.rhs.terms.is_empty() {
            continue;
        }
        let Some(n) = row.rhs.constant.checked_sub(row.lhs.constant) else {
            continue;
        };
        if let Some(b) = bounds.iter_mut().find(|b| b.var_id == x.var_id) {
            match row.op {
                CmpOp::Lt => b.hi = b.hi.min(n.saturating_sub(1)),
                CmpOp::Le => b.hi = b.hi.min(n),
                CmpOp::Gt => b.lo = b.lo.max(n.saturating_add(1)),
                CmpOp::Ge => b.lo = b.lo.max(n),
                CmpOp::Eq => {
                    b.lo = b.lo.max(n);
                    b.hi = b.hi.min(n);
                }
                CmpOp::Ne => (),
            }
        }
    }
    bounds
}

fn quotient_cuts(ctx: &ArithContext, facts: &[LinearCmp], cuts: &mut Vec<(LinearExpr, i64)>) {
    let bounds = guarded_bounds(ctx, facts);
    for d in &ctx.definitions {
        if !facts
            .iter()
            .any(|c| c.op == CmpOp::Eq && c.rhs.terms.iter().any(|t| t.var_id == d.q_var))
        {
            continue;
        }
        for fact in facts
            .iter()
            .filter(|f| f.op == CmpOp::Lt && f.lhs == d.dividend)
        {
            if !fact.rhs.terms.is_empty()
                && let Ok(k) = i64::try_from(d.divisor)
                && let Some(limit) =
                    verikernel_certified::linear::expr_div_exact_checked(&fact.rhs, k)
                && let Some(diff) =
                    verikernel_certified::linear::expr_sub_checked(&variable(d.q_var), &limit)
            {
                cuts.push((diff, -1));
            }
        }
        let Ok(divisor) = i64::try_from(d.divisor) else {
            continue;
        };
        if divisor == 0 {
            continue;
        }
        // A vectorized access can scale a guarded index before computing
        // the quotient. Compare in element units, not byte units.
        if let Some(first) = d.dividend.terms.first() {
            for fact in facts
                .iter()
                .filter(|f| f.op == CmpOp::Lt && f.rhs.terms.is_empty())
            {
                if let Some(t) = fact.lhs.terms.first()
                    && let Some(scale) = t.coeff.checked_div(first.coeff)
                    && scale > 1
                    && verikernel_certified::linear::expr_div_exact_checked(&fact.lhs, scale)
                        .as_ref()
                        == Some(&d.dividend)
                    && let Some(maximum) = fact.rhs.constant.checked_sub(1)
                {
                    cuts.push((
                        variable(d.q_var),
                        maximum.div_euclid(scale).div_euclid(divisor),
                    ));
                }
            }
        }
        if let Some((lo, hi)) =
            verikernel_certified::linear::expr_interval_bounds(&d.dividend, &bounds)
            && let Some(b) = bounds.iter().find(|b| b.var_id == d.q_var)
        {
            let (ql, qh) = (lo.div_euclid(divisor), hi.div_euclid(divisor));
            if qh < b.hi {
                cuts.push((variable(d.q_var), qh));
            }
            if ql > b.lo
                && let Some(k) = ql.checked_sub(1)
            {
                cuts.push((variable(d.q_var), k));
            }
        }
    }
}

// Two ways of decomposing the same index into digits can expose integer
// equalities that rational elimination loses. Compare the two expansions,
// replacing fixed low digits before looking for a common high stride.
fn digit_cuts(
    ctx: &ArithContext,
    facts: &[LinearCmp],
    active: &BTreeSet<u32>,
    cuts: &mut Vec<(LinearExpr, i64)>,
) -> Option<()> {
    let mut values = BTreeMap::new();
    let mut defs = BTreeMap::new();
    for row in facts {
        if let [t] = row.lhs.terms.as_slice()
            && t.coeff == 1
            && row.lhs.constant == 0
            && row.op == CmpOp::Eq
        {
            if row.rhs.terms.is_empty() {
                values.insert(t.var_id, row.rhs.constant);
            } else {
                defs.entry(t.var_id).or_insert(&row.rhs);
            }
        }
    }
    for d in &ctx.definitions {
        let [x] = d.dividend.terms.as_slice() else {
            continue;
        };
        if !active.contains(&d.q_var) || d.dividend.constant != 0 || x.coeff != 1 {
            continue;
        }
        let Some(rhs) = defs.get(&x.var_id) else {
            continue;
        };
        if !rhs.free_of_var(d.q_var) {
            continue;
        }
        let stride = i128::from(d.divisor);
        if stride <= 1 {
            continue;
        }
        let mut row = Row {
            constant: 0,
            terms: BTreeMap::from([(d.q_var, -stride), (d.r_var, -1)]),
            weights: BTreeMap::new(),
        };
        let mut work = vec![(1i128, *rhs)];
        for _ in 0..8 {
            let Some((k, e)) = work.pop() else {
                break;
            };
            row.constant = row
                .constant
                .checked_add(i128::from(e.constant).checked_mul(k)?)?;
            for t in &e.terms {
                let a = k.checked_mul(i128::from(t.coeff))?;
                if let Some(n) = values.get(&t.var_id) {
                    row.constant = row.constant.checked_add(i128::from(*n).checked_mul(a)?)?;
                } else if a % stride != 0
                    && let Some(next) = defs.get(&t.var_id)
                {
                    work.push((a, *next));
                } else {
                    accumulate(&mut row.terms, t.var_id, a)?;
                }
            }
        }
        if !work.is_empty() {
            continue;
        }
        let _ = radix_cuts(&row, &ctx.bounds, cuts);
        row.constant = row.constant.checked_neg()?;
        for a in row.terms.values_mut() {
            *a = a.checked_neg()?;
        }
        let _ = radix_cuts(&row, &ctx.bounds, cuts);
    }
    Some(())
}

// Array index equalities can arrive late, after expanding every local
// definition. Also compare the dividends behind overlapping remainders:
// when a guard fixes both quotients, the high digits may now be forced.
fn paired_cuts(
    ctx: &ArithContext,
    facts: &[LinearCmp],
    bounds: &[VarIntervalBound],
    cuts: &mut Vec<(LinearExpr, i64)>,
) {
    let mut compare = |a: &LinearExpr, b: &LinearExpr| {
        let difference = cmp(a.duplicate(), CmpOp::Le, b.duplicate());
        if let Some(row) = Row::new(&difference, Source::NegatedGoal) {
            let _ = radix_cuts(&row, bounds, cuts);
        }
    };
    for c in facts {
        if c.op == CmpOp::Eq
            && variables(c).any(|id| id >= SHADOW)
            && variables(c).any(|id| id < SHADOW)
        {
            compare(&c.lhs, &c.rhs);
            compare(&c.rhs, &c.lhs);
        }
        if let ([l], [r]) = (c.lhs.terms.as_slice(), c.rhs.terms.as_slice())
            && l.coeff == r.coeff
            && l.var_id != r.var_id
            && let Some(x) = ctx
                .definitions
                .iter()
                .find(|d| d.r_var == l.var_id && d.dividend.terms.len() > 1)
            && let Some(y) = ctx
                .definitions
                .iter()
                .find(|d| d.r_var == r.var_id && d.divisor == x.divisor)
        {
            compare(&x.dividend, &y.dividend);
        }
    }
}

// Renaming preserves PTX scope tags; generated arithmetic facts use the ID alone.
fn same_expr(a: &LinearExpr, b: &LinearExpr) -> bool {
    a.constant == b.constant
        && a.terms.len() == b.terms.len()
        && a.terms
            .iter()
            .zip(&b.terms)
            .all(|(x, y)| x.var_id == y.var_id && x.coeff == y.coeff)
}

fn variables(c: &LinearCmp) -> impl Iterator<Item = u32> + '_ {
    c.lhs.terms.iter().chain(&c.rhs.terms).map(|t| t.var_id)
}

fn search(
    ctx: &ArithContext,
    facts: &mut Vec<LinearCmp>,
    goal: &LinearCmp,
    disj: usize,
    depth: usize,
    budget: &mut usize,
    active: &BTreeSet<u32>,
) -> Option<Cert> {
    *budget = budget.checked_sub(1)?;
    let mut cuts = vec![];
    for reverse in [false, true] {
        if reverse && goal.op != CmpOp::Ne {
            break;
        }
        let mut neg = goal.negated();
        if reverse {
            std::mem::swap(&mut neg.lhs, &mut neg.rhs);
        }
        if let Some(cert) = interval_proof(Row::new(&neg, Source::NegatedGoal)?, ctx) {
            return Some(cert);
        }
        let mut rows = vec![Row::new(&neg, Source::NegatedGoal)?];
        rows.extend(
            facts
                .iter()
                .enumerate()
                .filter(|(_, c)| variables(c).all(|id| active.contains(&id)))
                .filter_map(|(i, c)| Row::new(c, Source::Premise(i))),
        );
        if depth > 0 && ctx.disjunctions.iter().any(|d| d.len() > 1) {
            let bounds = guarded_bounds(ctx, facts);
            paired_cuts(ctx, facts, &bounds, &mut cuts);
            for row in rows.iter().skip(1).take(10) {
                let _ = radix_cuts(row, &bounds, &mut cuts);
            }
        }
        let variables: BTreeSet<_> = rows
            .iter()
            .flat_map(|row| row.terms.keys().copied())
            .collect();
        for b in &ctx.bounds {
            if !variables.contains(&b.var_id) {
                continue;
            }
            let x = LinearExpr::single_var(b.var_id, b.scope);
            rows.push(Row::new(
                &cmp(constant(b.lo), CmpOp::Le, x.duplicate()),
                Source::Lower(b.var_id),
            )?);
            rows.push(Row::new(
                &cmp(x, CmpOp::Le, constant(b.hi)),
                Source::Upper(b.var_id),
            )?);
        }
        if let Some(cert) = project(rows, &mut cuts) {
            return Some(cert);
        }
    }
    if depth == 0 {
        return None;
    }
    let next = ctx
        .disjunctions
        .iter()
        .enumerate()
        .skip(disj)
        .find(|(_, d)| d.len() > 1 && d.iter().flat_map(variables).all(|id| active.contains(&id)));
    // A sentinel branch is immediately inconsistent with a matching path
    // disequality. Split that guard into its two strict orders for replay.
    if let Some((idx, fact)) = facts.iter().enumerate().find(|(_, f)| {
        f.op == CmpOp::Ne
            && (facts.iter().any(|c| {
                c.op == CmpOp::Eq
                    && ((same_expr(&c.lhs, &f.lhs) && same_expr(&c.rhs, &f.rhs))
                        || (same_expr(&c.lhs, &f.rhs) && same_expr(&c.rhs, &f.lhs)))
            }) || (next.is_none()
                && variables(f).any(|id| !goal.lhs.free_of_var(id) || !goal.rhs.free_of_var(id))))
    }) {
        let mut branches = vec![];
        let order = cmp(fact.lhs.duplicate(), CmpOp::Lt, fact.rhs.duplicate());
        for choice in [order.duplicate(), cmp(order.rhs, CmpOp::Lt, order.lhs)] {
            facts.push(choice);
            let branch = search(ctx, facts, goal, disj, 0, budget, active);
            facts.pop();
            branches.push(branch?);
        }
        return Some(Cert::DisjElim {
            premise_idx: ctx.disjunctions.len() + idx,
            branches,
        });
    }
    if let Some((disj, choices)) = next {
        // An integral bound implied by both executions can be proved once,
        // before distinguishing which coordinate or thread differs.
        let mut common = vec![];
        quotient_cuts(ctx, facts, &mut common);
        let _ = digit_cuts(ctx, facts, active, &mut common);
        // Standalone separation uses abstract thread IDs and no implicit
        // bounds. Keep its positional order split independent of shadow IDs.
        if !ctx.bounds.is_empty() {
            common.extend(cuts);
        }
        let bounds = guarded_bounds(ctx, facts);
        for (expr, bound) in common {
            if verikernel_certified::linear::expr_interval_bounds(&expr, &bounds)
                .is_some_and(|(_, hi)| hi <= bound)
            {
                continue;
            }
            if !expr.terms.iter().all(|t| active.contains(&t.var_id)) {
                continue;
            }
            let le = cmp(expr.duplicate(), CmpOp::Le, constant(bound));
            let gt = le.negated();
            if facts.contains(&le) || facts.contains(&gt) {
                continue;
            }
            facts.push(gt);
            let right = search(ctx, facts, goal, disj, 0, budget, active);
            facts.pop();
            let Some(right) = right else {
                continue;
            };
            facts.push(le);
            let left = search(ctx, facts, goal, disj, depth - 1, budget, active);
            facts.pop();
            return Some(Cert::CaseSplit {
                expr,
                bound,
                le_branch: Box::new(left?),
                gt_branch: Box::new(right),
            });
        }
        let mut branches = vec![];
        for choice in choices {
            let prior = facts.len();
            facts.push(choice.duplicate());
            if choice.op == CmpOp::Eq {
                facts.push(cmp(
                    choice.rhs.duplicate(),
                    CmpOp::Le,
                    choice.lhs.duplicate(),
                ));
            }
            let branch = search(ctx, facts, goal, disj + 1, depth - 1, budget, active);
            facts.truncate(prior);
            branches.push(branch?);
        }
        return Some(Cert::DisjElim {
            premise_idx: disj,
            branches,
        });
    }
    let mut bounds = vec![];
    quotient_cuts(ctx, facts, &mut bounds);
    bounds.retain(|(e, _)| e.terms.iter().all(|t| active.contains(&t.var_id)));
    bounds.append(&mut cuts);
    let mut cuts = bounds;
    if goal.op == CmpOp::Ne
        && let Some(diff) = verikernel_certified::linear::expr_sub_checked(&goal.lhs, &goal.rhs)
    {
        cuts.push((diff, -1));
    }
    for (expr, bound) in cuts {
        let left = cmp(expr.duplicate(), CmpOp::Le, constant(bound));
        let right = left.negated();
        if facts.contains(&left) || facts.contains(&right) {
            continue;
        }
        facts.push(left);
        let le = search(ctx, facts, goal, disj, depth - 1, budget, active);
        facts.pop();
        let Some(le) = le else {
            continue;
        };
        facts.push(right);
        let gt = search(ctx, facts, goal, disj, depth - 1, budget, active);
        facts.pop();
        if let Some(gt) = gt {
            return Some(Cert::CaseSplit {
                expr,
                bound,
                le_branch: Box::new(le),
                gt_branch: Box::new(gt),
            });
        }
    }
    None
}

fn goals(
    ctx: &ArithContext,
    facts: &mut Vec<LinearCmp>,
    rows: &[LinearCmp],
    active: &BTreeSet<u32>,
) -> Option<Cert> {
    if let [row] = rows {
        if row.op == CmpOp::Eq {
            let pair =
                [CmpOp::Le, CmpOp::Ge].map(|op| cmp(row.lhs.duplicate(), op, row.rhs.duplicate()));
            return goals(ctx, facts, &pair, active);
        }
        return search(ctx, facts, row, 0, 22, &mut 112, active);
    }
    let parts = rows
        .iter()
        .map(|row| goals(ctx, facts, std::slice::from_ref(row), active))
        .collect::<Option<_>>()?;
    Some(Cert::Conjunction { parts })
}

pub(super) fn prove(
    ctx: &ArithContext,
    premises: &[LinearCmp],
    conclusion: &[LinearCmp],
) -> Option<Cert> {
    let guards = premises.iter().map(LinearCmp::duplicate).collect();
    let mut facts = verikernel_certified::general::context::linear_facts(ctx, &guards);
    // Many VCs use only a handful of symbols in a large lifted program. Only
    // expand Euclidean definitions reachable from this obligation's variables.
    let mut vars: BTreeSet<_> = premises
        .iter()
        .chain(conclusion)
        .chain(
            ctx.disjunctions
                .iter()
                .filter(|d| {
                    d.len() > 1
                        && !(d.iter().any(|c| c.op == CmpOp::Eq)
                            && variables(&d[0]).any(|id| id >= SHADOW))
                })
                .flatten(),
        )
        .flat_map(variables)
        .collect();
    loop {
        let before = vars.len();
        for choices in &ctx.disjunctions {
            if let [c] = choices.as_slice() {
                if c.op == CmpOp::Eq
                    && !c.rhs.terms.is_empty()
                    && let [v] = c.lhs.terms.as_slice()
                    && !vars.contains(&v.var_id)
                {
                    continue;
                }
                vars.extend(variables(c));
            } else if let Some(first) = choices.first()
                && variables(first).all(|id| vars.contains(&id))
            {
                // Immutable input clauses start with the two values. Only pull
                // in their index expressions if the VC uses both observations.
                vars.extend(choices.iter().flat_map(variables));
            }
        }
        for d in ctx.definitions.iter().rev() {
            if vars.contains(&d.q_var) || vars.contains(&d.r_var) {
                vars.extend([d.q_var, d.r_var]);
                vars.extend(d.dividend.terms.iter().map(|t| t.var_id));
            }
        }
        if vars.len() == before {
            break;
        }
    }
    let defs: Vec<_> = ctx
        .definitions
        .iter()
        .rev()
        .filter(|d| vars.contains(&d.q_var) || vars.contains(&d.r_var))
        .collect();
    if defs.len() > 38 {
        return None;
    }
    for d in defs.iter().rev() {
        let divisor = i64::try_from(d.divisor).ok()?;
        if divisor == 0 {
            return None;
        }
        let r = variable(d.r_var);
        let mut rhs = variable(d.q_var);
        rhs.terms[0].coeff = divisor;
        rhs.terms.extend_from_slice(&r.terms);
        facts.push(cmp(d.dividend.duplicate(), CmpOp::Eq, rhs.duplicate()));
        facts.push(cmp(constant(0), CmpOp::Le, r.duplicate()));
        facts.push(cmp(r, CmpOp::Le, constant(divisor - 1)));
        facts.push(cmp(rhs, CmpOp::Le, d.dividend.duplicate()));
    }
    let mut cert = goals(ctx, &mut facts, conclusion, &vars)?;
    for d in defs {
        cert = Cert::EuclideanDef {
            dividend: d.dividend.duplicate(),
            divisor: d.divisor,
            q_var: d.q_var,
            r_var: d.r_var,
            inner: Box::new(cert),
        };
    }
    Some(cert)
}
