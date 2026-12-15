//! Scatter is a dense map from logical source updates to possibly sparse destinations.
//! Prove that each active update has a writer and that the inverse also maps every
//! execution back to that writer (in particular, don't double-count atomic adds).

use super::expr::{IdxAtom, IdxExpr, IdxGuard, RecordedStore, TensorExpr};
use super::lift::PredFormula;
use super::smt_equiv::LiaEmitter;
use super::spec_lower::SpecLowerCtx;
use crate::ptx::sym::PredVal;
use crate::ptx::{CanonicalLoopShape, LoweredKernel, Operand, Terminator, VarTable, VarUniformity};
use crate::smt::{SmtResult, SolverMode, check_checked_smt2_with_witness, fmt_int};
use crate::spec::{
    BufferAccess, BufferElemInvariant, OpSpec, ParamSpec, ScatterMode, ShapeDimExpr, TensorNode,
    normalize_axis,
};
use crate::verify::{Domain, FailureDiagnostic};
use std::collections::{BTreeMap, BTreeSet};
use verikernel_core::ir::CmpOp;

type Bindings = BTreeMap<u32, IdxExpr>;

fn substitute(e: &IdxExpr, bindings: &Bindings) -> IdxExpr {
    bindings
        .iter()
        .fold(e.clone(), |e, (&v, x)| e.subst_var(v, x))
}

fn predicate(
    p: &PredFormula,
    bindings: &Bindings,
    em: &mut LiaEmitter<'_>,
) -> Result<String, String> {
    match p {
        PredFormula::Atom(g) => em.fmt_guard(&IdxGuard::new(
            substitute(&g.lhs, bindings),
            g.op,
            substitute(&g.rhs, bindings),
        )),
        PredFormula::And(a, b) | PredFormula::Or(a, b) => {
            let op = if matches!(p, PredFormula::And(..)) {
                "and"
            } else {
                "or"
            };
            Ok(format!(
                "({op} {} {})",
                predicate(a, bindings, em)?,
                predicate(b, bindings, em)?
            ))
        }
    }
}

/// A missing Write is safe only on branches which read exactly the pre-update
/// destination. Keep the conditions symbolic, including slice/concat boundaries.
pub(super) fn unchanged(
    val: &TensorExpr,
    base: &str,
    dst: &[IdxExpr],
    em: &mut LiaEmitter<'_>,
) -> Result<String, String> {
    match val {
        TensorExpr::Load { buf, coords } if buf == base && coords.len() == dst.len() => {
            let equal: Vec<_> = coords
                .iter()
                .zip(dst)
                .map(|(a, b)| IdxGuard::new(a.clone(), CmpOp::Eq, b.clone()))
                .collect();
            em.fmt_guard_conj(&equal)
        }
        TensorExpr::Ite {
            cond,
            then_val,
            else_val,
        } => Ok(format!(
            "(ite {} {} {})",
            em.fmt_guard_conj(cond)?,
            unchanged(then_val, base, dst, em)?,
            unchanged(else_val, base, dst, em)?
        )),
        _ => Ok("false".into()),
    }
}

/// A single pre-tested comparison must describe *all* iterations. A
/// compound predicate may give the lowerer only one necessary conjunct.
pub(super) fn direct_loop_test(lowered: &LoweredKernel, header: usize) -> bool {
    let block = &lowered.cfg.blocks[header];
    matches!(
        lowered.cfg.loop_shapes.get(&header),
        Some(CanonicalLoopShape::PreTested { .. })
    ) && matches!((&block.term, block.insts(&lowered.entry).last()),
            (Terminator::CondBranch { guard, .. }, Some(test))
            if matches!(test.operands.first(), Some(Operand::Reg(r)) if *r == guard.pred_reg)
                && matches!(lowered.sites.setp_preds.get(&test.site_id), Some(PredVal::Cmp(_))))
}

fn loop_bounds(lowered: &LoweredKernel, header: usize) -> Result<(u32, i64, IdxGuard), String> {
    let vars = &lowered.var_table;
    let hdr = lowered
        .sites
        .loop_headers
        .get(&header)
        .ok_or("missing scatter loop header")?;
    let cond = hdr.cond.as_ref().ok_or("unknown scatter loop condition")?;
    let Some((init, step, iv)) = hdr.induction_vars.values().next() else {
        return Err("missing scatter loop induction variable".into());
    };
    if !direct_loop_test(lowered, header)
        || !matches!(cond.op, CmpOp::Lt | CmpOp::Le)
        || IdxExpr::from_linear(&cond.lhs) != IdxExpr::var(*iv)
        || !IdxExpr::from_linear(init).is_zero()
        || *step <= 0
        || cond.rhs.terms.iter().any(|t| {
            vars.get(t.var_id)
                .is_none_or(|v| v.uniformity != VarUniformity::Grid)
        })
    {
        return Err("unsupported scatter loop bounds".into());
    }
    Ok((*iv, *step, IdxGuard::from_linear_cmp(cond)))
}

/// Choose a *total* candidate inverse for each store independently. Never assert
/// `coordinate == source` as a premise: that would silently exclude strided holes.
pub(super) fn inverse(
    source: &[IdxExpr],
    target: &[IdxExpr],
    st: &RecordedStore,
    lowered: &LoweredKernel,
) -> Result<(Bindings, Vec<IdxGuard>), String> {
    let vars = &lowered.var_table;
    let execution = st.execution.as_ref().ok_or("unsupported scatter store")?;
    let mut bounds = Vec::new();
    let mut bindings = BTreeMap::new();
    for v in vars.all().iter().filter(|v| {
        v.is_coord()
            && matches!(
                v.name.as_str(),
                "tid.x" | "tid.y" | "tid.z" | "ctaid.x" | "ctaid.y" | "ctaid.z" | "rank"
            )
    }) {
        bindings.insert(v.id, IdxExpr::zero());
        bounds.push(IdxGuard::new(
            IdxExpr::var(v.id),
            CmpOp::Ge,
            IdxExpr::zero(),
        ));
        if v.name.starts_with("ctaid.") {
            let n = vars
                .id_of(&format!("n{}", v.name))
                .ok_or("missing launch grid extent")?;
            bounds.push(IdxGuard::new(
                IdxExpr::var(v.id),
                CmpOp::Lt,
                IdxExpr::var(n),
            ));
        } else if let Some(max) = v.max_val {
            bounds.push(IdxGuard::new(
                IdxExpr::var(v.id),
                CmpOp::Le,
                IdxExpr::constant(max),
            ));
        }
    }
    for cmp in vars.extra_cmps() {
        if cmp
            .lhs
            .terms
            .iter()
            .chain(&cmp.rhs.terms)
            .any(|t| bindings.contains_key(&t.var_id))
        {
            bounds.push(IdxGuard::from_linear_cmp(cmp));
        }
    }
    for (&v, &pin) in
        &super::coverage::extract_const_coord_pins(&st.store_guards, &BTreeSet::new(), vars)
    {
        if let Some(x) = bindings.get_mut(&v) {
            *x = IdxExpr::constant(pin);
        }
    }
    let mut steps = BTreeMap::new();
    for h in &execution.loop_headers {
        let (iv, step, cond) = loop_bounds(lowered, *h)?;
        steps.insert(iv, step);
        bindings.insert(iv, IdxExpr::zero());
        bounds.push(cond);
        bounds.push(IdxGuard::new(IdxExpr::var(iv), CmpOp::Ge, IdxExpr::zero()));
        bounds.push(IdxGuard::new(
            IdxExpr::var(iv).floor_mod(step),
            CmpOp::Eq,
            IdxExpr::zero(),
        ));
    }
    for (coord, cv) in source.iter().zip(target) {
        let mut terms = Vec::new();
        for (atom, &stride) in &coord.terms {
            if let IdxAtom::Var(v) = atom
                && bindings.contains_key(v)
                && stride > 0
            {
                // In `iv + tid.x`, the radix is the IV *step*, not its
                // coefficient. Bind the tile origin below, and tid to the remainder.
                let radix = stride
                    .checked_mul(steps.get(v).copied().unwrap_or(1))
                    .ok_or("store stride overflow")?;
                terms.push((radix, *v));
            }
        }
        terms.sort_unstable();
        for (i, &(stride, v)) in terms.iter().enumerate() {
            // Share one quotient across all vector lanes in the same tile.
            let mut x = if (0..stride).contains(&coord.constant) {
                cv.floor_div(stride)
            } else {
                cv.sub(&IdxExpr::constant(coord.constant)).floor_div(stride)
            };
            if let Some(&(next, _)) = terms.get(i + 1) {
                x = x.floor_mod(next / stride);
            }
            bindings.insert(v, x);
        }
        // A tiled loop can express its tile origin via a div/mod pair.
        let mut used = BTreeSet::new();
        coord.collect_vars(&mut used);
        for v in used {
            if let Some(&step) = steps.get(&v) {
                bindings.insert(v, cv.floor_div(step).scale(step));
            }
        }
    }
    // Every non-grid variable in the candidate must be reconstructed for
    // this source, never borrowed from an unrelated solver-chosen thread.
    let mut used = BTreeSet::new();
    for c in source {
        c.collect_vars(&mut used);
    }
    for g in &bounds {
        g.lhs.collect_vars(&mut used);
        g.rhs.collect_vars(&mut used);
    }
    fn collect_pred_vars(p: &PredFormula, used: &mut BTreeSet<u32>) {
        match p {
            PredFormula::Atom(g) => {
                g.lhs.collect_vars(used);
                g.rhs.collect_vars(used);
            }
            PredFormula::And(a, b) | PredFormula::Or(a, b) => {
                collect_pred_vars(a, used);
                collect_pred_vars(b, used);
            }
        }
    }
    for p in execution.predicates.iter().flatten() {
        collect_pred_vars(p, &mut used);
    }
    // The lowerer canonicalizes tid.x < 512 to warpgroup_id < 4 on a 1D CTA.
    // Evaluate that guard on the same thread as the candidate output store.
    if let Some(wg) = vars.id_of("warpgroup_id")
        && used.contains(&wg)
        && let Some(tid) = vars.id_of("tid.x")
        && vars.var_bounds(tid) == Some((0, i64::from(lowered.launch_contract.block_threads) - 1))
        && let Some(x) = bindings.get(&tid)
    {
        bindings.insert(wg, x.floor_div(128));
    }
    for id in used {
        if !bindings.contains_key(&id)
            && vars
                .get(id)
                .is_none_or(|v| v.uniformity != VarUniformity::Grid || v.array_read.is_some())
        {
            return Err(format!("cannot reconstruct scatter variable v{id}"));
        }
    }
    Ok((bindings, bounds))
}

pub(super) fn store_match(
    st: &RecordedStore,
    source: &[IdxExpr],
    target: &[IdxExpr],
    bounds: &[IdxGuard],
    bindings: &Bindings,
    em: &mut LiaEmitter<'_>,
) -> Result<String, String> {
    let execution = st.execution.as_ref().ok_or("unsupported scatter store")?;
    let mut conditions = Vec::new();
    for pred in &execution.predicates {
        conditions.push(predicate(
            pred.as_ref().ok_or("opaque scatter execution predicate")?,
            bindings,
            em,
        )?);
    }
    for g in bounds {
        conditions.push(em.fmt_guard(&IdxGuard::new(
            substitute(&g.lhs, bindings),
            g.op,
            substitute(&g.rhs, bindings),
        ))?);
    }
    for (c, cv) in source.iter().zip(target) {
        conditions.push(em.fmt_guard(&IdxGuard::new(
            substitute(c, bindings),
            CmpOp::Eq,
            cv.clone(),
        ))?);
    }
    Ok(format!("(and {})", conditions.join(" ")))
}

// Expanded array reads have fresh SMT symbols. Carry the same immutable
// input preconditions to these symbols, including unsigned index bounds.
pub(super) fn integer_load_bounds(em: &LiaEmitter<'_>, spec: &OpSpec) -> Vec<String> {
    let mut ranges = Vec::new();
    for (buf, sym) in em.integer_loads() {
        let Some(ParamSpec::Buffer {
            dtype,
            value_range,
            access: BufferAccess::In,
            ..
        }) = spec
            .params
            .iter()
            .find(|p| matches!(p, ParamSpec::Buffer { name, .. } if name == buf))
        else {
            continue;
        };
        if !dtype.is_float_or_quant() {
            let lo = value_range
                .map(|r| r.min)
                .or_else(|| dtype.min_finite_f64());
            let hi = value_range
                .map(|r| r.max)
                .or_else(|| dtype.max_finite_f64());
            if let Some(lo) = lo.filter(|&x| x >= i64::MIN as f64) {
                ranges.push(format!("(<= {} {sym})", fmt_int(lo.ceil() as i64)));
            }
            if let Some(hi) = hi.filter(|&x| x < i64::MAX as f64) {
                ranges.push(format!("(<= {sym} {})", fmt_int(hi.floor() as i64)));
            }
        }
    }
    ranges
}

struct ScatterQueries {
    preamble: String,
    missing: String,
    extra: String,
}

fn queries(
    node: &TensorNode,
    stores: &[(&RecordedStore, Vec<IdxExpr>)],
    ctx: &mut SpecLowerCtx<'_>,
    lowered: &LoweredKernel,
    vars: &mut VarTable,
) -> Result<ScatterQueries, String> {
    let TensorNode::Scatter {
        out,
        base,
        indices,
        axis,
        batch_dims,
        mode,
        null_index,
        ..
    } = node
    else {
        return Err("not a Scatter".into());
    };
    let in_place = out == base && super::is_inout_buf(out, ctx.spec);
    if !in_place && *mode == ScatterMode::Add {
        return Err(
            "cannot establish initialization of a separate atomic output from its base".into(),
        );
    }
    let base_shape = &ctx.inferred_shape(base).ok_or("unknown base shape")?.dims;
    let idx_shape = &ctx
        .inferred_shape(indices)
        .ok_or("unknown index shape")?
        .dims;
    let ax = normalize_axis(*axis, base_shape.len())?;
    let slice = &idx_shape[*batch_dims..];
    if *mode == ScatterMode::Write
        && !slice.iter().all(|d| {
            ctx.lower_shape_dim_expr(d)
                .is_ok_and(|e| e.as_const() == Some(1))
        })
    {
        let unique = ctx.spec.params.iter().any(|p| matches!(p,
            ParamSpec::Buffer { name, elem_invariant: Some(inv), .. } if name == indices && match inv {
                BufferElemInvariant::Unique => true,
                BufferElemInvariant::UniqueExcept { value } => Some(*value) == *null_index,
            }));
        if !unique {
            return Err(format!(
                "cannot prove unique active Write indices in `{indices}`"
            ));
        }
    }
    // A separate output has no implicit base contents. A full permutation is
    // sufficient: equal cardinalities and distinct, active indices in every batch.
    if !in_place {
        let count = slice.iter().cloned().fold(ShapeDimExpr::Const(1), |a, b| {
            ShapeDimExpr::Mul(Box::new(a), Box::new(b))
        });
        if ctx.lower_shape_dim_expr(&count)? != ctx.lower_shape_dim_expr(&base_shape[ax])? {
            return Err(
                "cannot prove that scatter writes cover the separate output's entire axis".into(),
            );
        }
    }
    // Do not infer the logical domain from `values`: it can broadcast.
    let dims = base_shape[..ax]
        .iter()
        .chain(slice)
        .chain(&base_shape[ax + 1..])
        .map(|d| ctx.lower_shape_dim_expr(d))
        .collect::<Result<Vec<_>, _>>()?;
    let target: Vec<_> = dims
        .iter()
        .map(|_| IdxExpr::var(vars.fresh("scatter_source", VarUniformity::Grid, None, None, None)))
        .collect();
    let update = ctx.lower_scatter_update(node, &target)?;
    let mut domain = Vec::new();
    for (cv, d) in target.iter().zip(dims) {
        domain.push(IdxGuard::new(cv.clone(), CmpOp::Ge, IdxExpr::zero()));
        domain.push(IdxGuard::new(cv.clone(), CmpOp::Lt, d));
    }
    let mut em = LiaEmitter::new(vars);
    let source_domain = em.fmt_guard_conj(&domain)?;
    let active = em.fmt_guard_conj(&update.active_guards)?;
    let required = if in_place || null_index.is_none() {
        active.clone()
    } else {
        // A null or out-of-bounds index would leave a hole in the permutation.
        "true".into()
    };
    let identity = if in_place && *mode == ScatterMode::Write {
        unchanged(&update.value, base, &update.dst_coords, &mut em)?
    } else {
        "false".into()
    };
    let mut writers = Vec::new();
    let mut extra = Vec::new();
    for (st, source) in stores {
        if st.width_elems != 1 || source.len() != target.len() {
            return Err("unsupported scatter store width or rank".into());
        }
        let (bindings, bounds) = inverse(source, &target, st, lowered)?;
        let candidate = store_match(st, source, &target, &bounds, &bindings, &mut em)?;
        writers.push(format!("(ite {candidate} 1 0)"));

        // The launch variables here are arbitrary, not inverse-bound. A second
        // execution of the same site for one source must violate this left inverse.
        let actual = store_match(st, source, &target, &bounds, &Bindings::new(), &mut em)?;
        let mut legal = vec![source_domain.clone(), active.clone()];
        for (&v, witness) in &bindings {
            legal.push(format!("(= v_{v} {})", em.fmt_idx(witness)?));
        }
        extra.push(format!("(and {actual} (not (and {})))", legal.join(" ")));
    }
    let count = if writers.len() == 1 {
        writers.remove(0)
    } else {
        format!("(+ {})", writers.join(" "))
    };
    extra.push(format!("(> {count} 1)"));
    Ok(ScatterQueries {
        preamble: em.build_preamble(&[], &integer_load_bounds(&em, ctx.spec)),
        missing: format!(
            "(assert (and {source_domain} {required} (not {identity}) (= {count} 0)))\n"
        ),
        extra: format!("(assert (or {}))\n", extra.join(" ")),
    })
}

#[allow(clippy::too_many_arguments)]
pub(super) fn verify_scatter_coverage(
    node: &TensorNode,
    stores: &[(&RecordedStore, Vec<IdxExpr>)],
    ctx: &mut SpecLowerCtx<'_>,
    lowered: &LoweredKernel,
    mode: SolverMode,
    timeout_ms: u64,
    checks: &mut usize,
    failures: &mut Vec<FailureDiagnostic>,
    inconclusives: &mut Vec<FailureDiagnostic>,
) -> bool {
    let TensorNode::Scatter { out, .. } = node else {
        return false;
    };
    let diag = |code: &str, reason: String, witness| FailureDiagnostic {
        domain: Domain::Functional,
        code: code.into(),
        line: stores[0].0.line,
        message: format!("Scatter `{out}`: {reason}"),
        witness,
    };
    let mut vars = lowered.var_table.clone();
    let q = match queries(node, stores, ctx, lowered, &mut vars) {
        Ok(q) => q,
        Err(reason) => {
            inconclusives.push(diag("UninvertibleOutputCoverage", reason, BTreeMap::new()));
            return false;
        }
    };
    for (query, code, reason) in [
        (
            &q.missing,
            "IncompleteOutputCoverage",
            "required source update is not covered by the store predicates",
        ),
        (
            &q.extra,
            "UnexpectedScatterUpdate",
            "overlapping or out-of-domain source update",
        ),
    ] {
        *checks += 1;
        match check_checked_smt2_with_witness(&q.preamble, query, &vars, mode, timeout_ms) {
            SmtResult::Proved => continue,
            SmtResult::Refuted { solver, witness } => failures.push(diag(
                code,
                format!("{reason} (counterexample from {solver})"),
                witness,
            )),
            SmtResult::Disagreement { z3, cvc5 } => inconclusives.push(diag(
                "SolverDisagreement",
                format!("coverage check disagreed (z3={z3}, cvc5={cvc5})"),
                BTreeMap::new(),
            )),
            SmtResult::Unknown { reason } => {
                inconclusives.push(diag("OutputCoverageInconclusive", reason, BTreeMap::new()))
            }
        }
        return false;
    }
    true
}
