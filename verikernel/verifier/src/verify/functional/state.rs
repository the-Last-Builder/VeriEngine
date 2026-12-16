//! Make the implicit rolling-history write a normal indexed output. Reuse
//! Scatter's store-value proof and its two coverage queries for active and
//! untouched slots. This derived graph is used only for functional lowering.

use super::{
    IdxExpr, LoweredKernel, OpSpec, ScatterMode, SolverMode, TensorNode, scatter,
    smt_equiv::LiaEmitter,
};
use crate::ptx::VarUniformity;
use crate::smt::{SmtResult, check_checked_smt2_with_witness};
use crate::spec::{ShapeDimExpr, dim_exprs_equivalent};
use std::borrow::Cow;
use std::collections::BTreeMap;
use std::collections::BTreeSet;

pub(super) fn explicit_updates<'a>(
    spec: &'a OpSpec,
    lowered: &LoweredKernel,
) -> Result<Cow<'a, OpSpec>, String> {
    if !spec
        .math
        .iter()
        .any(|n| matches!(n, TensorNode::CausalConv1d { .. }))
    {
        return Ok(Cow::Borrowed(spec));
    }
    let shapes = spec.infer_shapes().map_err(|e| e.message)?;
    let mut used: BTreeSet<_> = shapes
        .keys()
        .cloned()
        .chain(spec.params.iter().map(|p| p.name().to_owned()))
        .collect();
    let mut fresh = |suffix: &str| {
        let mut name = format!("history_{suffix}");
        while !used.insert(name.clone()) {
            name.push('_');
        }
        name
    };
    let mut expanded = spec.clone();
    for (i, node) in spec.math.iter().enumerate() {
        let TensorNode::CausalConv1d {
            state_inout: state,
            input,
            slot_ids,
            positions,
            weight,
            window,
            null_slot_id,
            ..
        } = node
        else {
            continue;
        };
        if spec
            .math
            .iter()
            .any(|n| n.output_names().contains(&state.as_str()))
            || spec.math[i + 1..]
                .iter()
                .any(|n| n.input_names().contains(&state.as_str()))
        {
            return Err(format!(
                "rolling state `{state}` requires a single update with no subsequent reads in the same kernel"
            ));
        }
        if lowered
            .sites
            .atomic_sites
            .values()
            .any(|site| site.buf_name.as_deref() == Some(state))
        {
            return Err(format!(
                "unsupported atomic update to rolling state `{state}`"
            ));
        }
        let dims = |name: &str| {
            shapes
                .get(name)
                .map(|s| s.dims.as_slice())
                .ok_or_else(|| format!("missing shape for `{name}`"))
        };
        let [tokens, channels] = dims(input)? else {
            return Err(format!("expected a [tokens, channels] input for `{state}`"));
        };
        let hist = window.saturating_sub(1);
        let taps = ShapeDimExpr::Const(u64::from(hist));
        let same = |a: &ShapeDimExpr, b: &ShapeDimExpr| dim_exprs_equivalent(a, b, &spec.dims);
        let flat = match dims(state)? {
            [_, t, c] if same(t, &taps) && same(c, channels) => false,
            [_, stride]
                if same(
                    stride,
                    &ShapeDimExpr::Mul(Box::new(taps), Box::new(channels.clone())),
                ) =>
            {
                true
            }
            _ => {
                return Err(format!(
                    "rolling state `{state}` must hold {hist} taps per channel and slot"
                ));
            }
        };
        if hist == 0
            || !matches!(dims(slot_ids)?,[n] if same(n,tokens))
            || !matches!(dims(positions)?,[n] if same(n,tokens))
            || !matches!(dims(weight)?,[c,w] if same(c,channels) && same(w,&ShapeDimExpr::Const(u64::from(*window))))
        {
            return Err(format!(
                "inconsistent rolling state dimensions for `{state}`"
            ));
        }
        // The update is independent of position. Old taps are masked only
        // when computing the current output, never when shifting the history.
        let mut values = input.clone();
        if !flat || hist > 1 {
            values = fresh("current");
            expanded.math.push(TensorNode::Reshape {
                out: values.clone(),
                input: input.clone(),
                shape: vec![tokens.to_string(), "1".into(), channels.to_string()],
            });
        }
        if hist > 1 {
            let mut table = state.clone();
            if flat {
                table = fresh("table");
                expanded.math.push(TensorNode::Reshape {
                    out: table.clone(),
                    input: state.clone(),
                    shape: vec![
                        dims(state)?[0].to_string(),
                        hist.to_string(),
                        channels.to_string(),
                    ],
                });
            }
            let previous = fresh("previous");
            let retained = fresh("retained");
            let next = fresh("next");
            expanded.math.extend([
                TensorNode::Gather {
                    out: previous.clone(),
                    table,
                    indices: slot_ids.clone(),
                    axis: Some(0),
                    batch_dims: 0,
                },
                TensorNode::Slice {
                    out: retained.clone(),
                    input: previous,
                    axis: 1,
                    start: "1".into(),
                    end: hist.to_string(),
                },
                TensorNode::Concat {
                    out: next.clone(),
                    inputs: vec![retained, values],
                    axis: 1,
                },
            ]);
            values = next;
            if flat {
                let packed = fresh("packed");
                expanded.math.push(TensorNode::Reshape {
                    out: packed.clone(),
                    input: values,
                    shape: vec![tokens.to_string(), dims(state)?[1].to_string()],
                });
                values = packed;
            }
        }
        expanded.math.push(TensorNode::Scatter {
            out: state.clone(),
            base: state.clone(),
            indices: slot_ids.clone(),
            values,
            axis: 0,
            batch_dims: 0,
            mode: ScatterMode::Write,
            null_index: Some(i64::from(*null_slot_id)),
        });
    }
    Ok(Cow::Owned(expanded))
}

// A lifted load denotes a pre-step value. For each store, check every read
// reachable on the same thread. Crossing a loop back edge is safe only after
// proving that different iterations of that loop touch disjoint elements.
pub(super) fn check_read_order(
    state: &str,
    lowered: &LoweredKernel,
    mode: SolverMode,
    timeout_ms: u64,
    checks: &mut usize,
) -> Result<(), String> {
    let sites = &lowered.sites;
    if sites.tma_sites.values().any(|s| s.buf_name == state)
        || sites
            .cp_async_sites
            .values()
            .any(|s| s.src_buf_name == state)
    {
        return Err(format!("unsupported indirect access to state `{state}`"));
    }
    let cfg = &lowered.cfg;
    let mut checked_loops = BTreeSet::new();
    for (origin, block) in cfg.blocks.iter().enumerate() {
        let Some(first) = block.insts(&lowered.entry).position(|inst| {
            sites
                .global_sites
                .get(&inst.site_id)
                .is_some_and(|site| site.buf_name == state && site.is_store)
        }) else {
            continue;
        };
        let mut pending = vec![(origin, first + 1, None)];
        let mut seen = BTreeSet::new();
        while let Some((id, start, crossed)) = pending.pop() {
            if !seen.insert((id, start, crossed)) {
                continue;
            }
            let block = cfg.blocks.get(id).ok_or("missing state access block")?;
            for inst in block.insts(&lowered.entry).skip(start) {
                if sites
                    .global_sites
                    .get(&inst.site_id)
                    .is_none_or(|s| s.buf_name != state || s.is_store)
                {
                    continue;
                }
                let Some(header) =
                    crossed.filter(|h| cfg.loops.get(h).is_some_and(|body| body.contains(&id)))
                else {
                    return Err(format!(
                        "load of `{state}` at line {} may follow a state write",
                        inst.line
                    ));
                };
                if checked_loops.insert(header) {
                    prove_disjoint_iterations(state, header, lowered, mode, timeout_ms, checks)?;
                }
            }
            for next in block.successors() {
                let edge = if cfg.back_edges.contains(&(id, next))
                    && cfg
                        .loops
                        .get(&next)
                        .is_some_and(|body| body.contains(&origin))
                {
                    Some(next)
                } else {
                    crossed
                };
                pending.push((next, 0, edge));
            }
        }
    }
    Ok(())
}

fn prove_disjoint_iterations(
    state: &str,
    header: usize,
    lowered: &LoweredKernel,
    mode: SolverMode,
    timeout_ms: u64,
    checks: &mut usize,
) -> Result<(), String> {
    let vars = &lowered.var_table;
    let (iv, step, cond) = scatter::loop_bounds(lowered, header)?;
    let mut em = LiaEmitter::new(vars);
    let iterations = [IdxExpr::bound(0), IdxExpr::bound(1)];
    let mut guards = Vec::new();
    for iter in &iterations {
        guards.push(em.fmt_guard(&cond.subst_var(iv, &iter.scale(step)))?);
    }
    let first = em.fmt_idx(&iterations[0])?;
    let second = em.fmt_idx(&iterations[1])?;
    let mut hits = [Vec::new(), Vec::new()];
    for &block in &lowered.cfg.loops[&header] {
        for inst in lowered.cfg.blocks[block].insts(&lowered.entry) {
            let Some(site) = lowered
                .sites
                .global_sites
                .get(&inst.site_id)
                .filter(|s| s.buf_name == state)
            else {
                continue;
            };
            if block == header
                || lowered
                    .cfg
                    .loops
                    .values()
                    .filter(|body| body.contains(&block))
                    .count()
                    > 1
            {
                return Err(format!(
                    "unsupported nested or header access to state `{state}`"
                ));
            }
            let offset = site.linear_elem_offset.as_ref().ok_or_else(|| {
                format!(
                    "unknown element offset of state `{state}` at line {}",
                    inst.line
                )
            })?;
            let which = usize::from(!site.is_store);
            let mut index =
                IdxExpr::from_linear_expanded(offset, vars, &BTreeMap::new(), &BTreeMap::new());
            // Leave mutable, indirect and unrelated loop variables independent
            // across iterations. Only grid constants and thread IDs are shared.
            let mut used = BTreeSet::new();
            index.collect_vars(&mut used);
            for id in used {
                let info = vars.get(id).ok_or("missing loop variable")?;
                if id == iv {
                    index = index.subst_var(id, &iterations[which].scale(step));
                } else if !info.is_coord() && info.uniformity != VarUniformity::Grid {
                    let fresh = id
                        .checked_mul(2)
                        .and_then(|n| n.checked_add(2 + which as u32))
                        .ok_or("too many state indices")?;
                    index = index.subst_var(id, &IdxExpr::bound(fresh));
                }
            }
            let x = em.fmt_idx(&index)?;
            let width = site.width_elems.max(1);
            hits[which].push(format!("(and (<= {x} target) (< target (+ {x} {width})))"));
        }
    }
    let [writes, reads] = hits;
    if writes.is_empty() || reads.is_empty() {
        return Err(format!(
            "incomplete loop access information for state `{state}`"
        ));
    }
    let preamble = em.build_preamble(&[], &[]);
    let alias = format!(
        "(declare-const target Int)\n(assert (and (<= 0 {first}) (< {first} {second}) {} (or {}) (or {})))\n",
        guards.join(" "),
        writes.join(" "),
        reads.join(" ")
    );
    *checks += 1;
    match check_checked_smt2_with_witness(&preamble, &alias, vars, mode, timeout_ms) {
        SmtResult::Proved => Ok(()),
        result => Err(format!(
            "load of `{state}` may follow a state write across iterations of loop {header}: {result:?}"
        )),
    }
}
