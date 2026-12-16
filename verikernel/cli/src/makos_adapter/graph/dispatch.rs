//! Partition the legal shape domain at every reachable launch guard. All
//! predicates are constant throughout a cell, including its endpoints.

use super::{
    CallArg, Case, CompositionError, DimExpr, OpSpec, ProgramDecl, StepGraphIr, invalid,
    unsupported,
};
use makos_step::{CallDecl, WhenRange};
use std::collections::{BTreeMap, BTreeSet};

fn argument<'a>(call: &'a CallDecl, guard: &WhenRange) -> Result<&'a DimExpr, CompositionError> {
    match call.args.get(guard.param.index()) {
        Some(CallArg::Dim(expr @ (DimExpr::Const(_) | DimExpr::Var(_)))) => Ok(expr),
        other => Err(unsupported(format!(
            "call {} guard on {:?} requires a direct variable or constant, got {other:?}",
            call.id, guard.param
        ))),
    }
}

pub(crate) fn cases(
    ir: &StepGraphIr,
    program: &ProgramDecl,
    model: &OpSpec,
) -> Result<Vec<Case>, CompositionError> {
    let mut cuts = BTreeMap::new();
    for var in &ir.vars {
        let d = model
            .dims
            .get(&var.name)
            .ok_or_else(|| invalid(format!("missing dimension `{}`", var.name)))?;
        let (min, max) = d
            .admissible_bounds()
            .ok_or_else(|| invalid(format!("empty dimension `{}`", var.name)))?;
        cuts.insert(
            &var.name,
            (min, max, d.multiple_of.unwrap_or(1), BTreeSet::from([min])),
        );
    }
    for call in &program.calls {
        let op = ir
            .op(call.op)
            .ok_or_else(|| invalid(format!("unknown op {}", call.op)))?;
        for guard in op.launches.iter().filter_map(|l| l.when.as_ref()) {
            if let DimExpr::Var(id) = argument(call, guard)? {
                let name = &ir.vars[id.index()].name;
                let (lo, hi, _, points) = cuts
                    .get_mut(name)
                    .ok_or_else(|| invalid(format!("unknown variable {name}")))?;
                if *lo < guard.min && guard.min <= *hi {
                    points.insert(guard.min);
                }
                if *lo <= guard.max && guard.max < *hi {
                    points.insert(guard.max + 1);
                }
            }
        }
    }
    let mut domains = vec![BTreeMap::new()];
    for (name, (_, max, multiple, points)) in cuts {
        let mut intervals = Vec::new();
        let mut it = points.into_iter().peekable();
        while let Some(start) = it.next() {
            let end = it.peek().map_or(max, |n| n - 1);
            let Some(lo) = start.checked_next_multiple_of(multiple) else {
                continue;
            };
            let hi = end - end % multiple;
            if lo <= hi {
                intervals.push((lo, hi));
            }
        }
        if intervals.is_empty() {
            return Err(invalid(format!(
                "dimension `{name}` has no admissible values"
            )));
        }
        // Bound the Cartesian product before allocating it. Never sample a
        // subset and report it as coverage of the entire program.
        if domains.len().saturating_mul(intervals.len()) > 4096 {
            return Err(unsupported("more than 4096 joint dispatch regions"));
        }
        domains = domains
            .into_iter()
            .flat_map(|region| {
                intervals.iter().map(move |&interval| {
                    let mut next = region.clone();
                    next.insert(name.clone(), interval);
                    next
                })
            })
            .collect();
    }
    let mut result = Vec::new();
    let mut gaps = Vec::new();
    for bounds in domains {
        let mut active = Vec::new();
        for call in &program.calls {
            let op = ir
                .op(call.op)
                .ok_or_else(|| invalid(format!("unknown op {}", call.op)))?;
            let mut selected = Vec::new();
            for (index, launch) in op.launches.iter().enumerate() {
                if let Some(guard) = &launch.when {
                    let value = match argument(call, guard)? {
                        DimExpr::Const(v) => *v,
                        DimExpr::Var(id) => bounds[&ir.vars[id.index()].name].0,
                        other => return Err(unsupported(format!("unresolved dispatch {other:?}"))),
                    };
                    if !(guard.min..=guard.max).contains(&value) {
                        continue;
                    }
                }
                selected.push(index);
            }
            if selected.is_empty() {
                gaps.push(format!(
                    "call {} op `{}` has no active launch for {bounds:?}",
                    call.id, op.name
                ));
            }
            active.push(selected);
        }
        result.push(Case {
            bounds,
            active,
            ..Case::default()
        });
    }
    if gaps.is_empty() {
        Ok(result)
    } else {
        Err(CompositionError::Invalid(gaps))
    }
}
