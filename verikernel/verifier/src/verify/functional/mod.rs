//! Coordinate-aware, guard-aware symbolic functional verifier (`functional` domain).
//!
//! Consumes the single-source `SiteLoweringTable` and owned `Cfg` recorded by `ptx::lower`
//! (zero duplicate PTX frontends, zero bag-of-buffers fallbacks, zero hardcoded SMT templates):
//! - Lifts every global load/store (all vector lanes), slice-aware cooperative shared memory,
//!   exact power-of-2 warp/tree reductions, loop trip counts, `@%p` predication, and `selp`.
//! - Verifies dense `Out` buffer coverage via quantifier-free constructive affine inverse
//!   witnesses (`QF_LIA` in `Z3 ∧ CVC5`).
//! - Verifies `Attention` via real K/V loop extraction, live causal/SWA guards, base-$e$/FA2-base-2
//!   scale validation, and direct AST-to-`QF_UFNRA` inductive proof in `Z3 ∧ CVC5`.
//! - Fails closed: concrete discrepancies return `Fail`; unliftable/opaque expressions or
//!   non-invertible coverage return `Inconclusive` (never false `Pass`).

mod algebra;
mod attention;
mod coverage;
mod lift;
mod matchers;
mod mma;

use super::{Domain, FailureDiagnostic, collect_core_accessed_buffers};
use crate::ptx::lower::{GlobalSiteMeta, LoweredKernel, TmaSiteMeta};
use crate::smt::SolverMode;
use crate::spec::{BufferAccess, LaunchBinding, OpSpec, ParamSpec, SpecDType, TensorNode};
use attention::verify_attention_lifted_qf_ufnra;
use coverage::{verify_dense_output_coverage_qf_lia, verify_dense_tma_output_coverage_qf_lia};
use lift::{LiftCtx, LiftState, lift_cfg_region};
use matchers::{MatchVerdict, check_stored_matches_node, node_out_name};
use std::collections::{BTreeMap, BTreeSet};

pub struct FunctionalOutcome {
    pub failures: Vec<FailureDiagnostic>,
    pub inconclusives: Vec<FailureDiagnostic>,
    pub extra_smt_checks: usize,
}

/// Verifies `OpSpec.math` functionally against the lowered PTX entry.
pub fn check_functional(
    lowered: &LoweredKernel,
    spec: &OpSpec,
    launch: &LaunchBinding,
    mode: SolverMode,
    timeout_ms: u64,
) -> FunctionalOutcome {
    let mut failures = Vec::new();
    let mut inconclusives = Vec::new();
    let mut extra_smt_checks = 0usize;

    let (read_ids, written_ids) =
        collect_core_accessed_buffers(&lowered.core_prog, &lowered.launch_contract);
    let read_names: BTreeSet<&str> = read_ids
        .iter()
        .filter_map(|id| lowered.buffer_names.get(id).map(String::as_str))
        .collect();
    let written_names: BTreeSet<&str> = written_ids
        .iter()
        .filter_map(|id| lowered.buffer_names.get(id).map(String::as_str))
        .collect();

    let mut input_param_names = BTreeSet::new();
    let mut int_in_bufs = BTreeSet::new();
    let mut dense_out_buffers = Vec::new();
    let mut output_param_names = BTreeSet::new();

    for p in &spec.params {
        if let ParamSpec::Buffer {
            name,
            dtype,
            access,
            ..
        } = p
        {
            if matches!(access, BufferAccess::In | BufferAccess::InOut) {
                input_param_names.insert(name.as_str());
            }
            if matches!(access, BufferAccess::In)
                && matches!(
                    dtype,
                    SpecDType::U32 | SpecDType::I32 | SpecDType::U64 | SpecDType::U16
                )
            {
                int_in_bufs.insert(name.as_str());
            }
            if matches!(access, BufferAccess::Out | BufferAccess::InOut) {
                output_param_names.insert(name.clone());
                if matches!(access, BufferAccess::Out) {
                    dense_out_buffers.push(name.clone());
                }
                if !written_names.contains(name.as_str()) {
                    failures.push(FailureDiagnostic {
                        domain: Domain::Functional,
                        code: "MissingOutputStore".to_string(),
                        line: 1,
                        message: format!(
                            "output buffer `{name}` is never written by any global store"
                        ),
                        witness: BTreeMap::new(),
                    });
                }
            }
        }
    }

    // Check every referenced `OpSpec.math` input buffer is actually loaded in PTX.
    for node in &spec.math {
        match node {
            TensorNode::Pointwise { inputs, .. } => {
                check_inputs_read(inputs, &input_param_names, &read_names, &mut failures);
            }
            TensorNode::Reduce { input, .. } => {
                check_inputs_read(
                    std::slice::from_ref(input),
                    &input_param_names,
                    &read_names,
                    &mut failures,
                );
            }
            TensorNode::Dequant {
                codes,
                scales,
                tensor_scale,
                ..
            } => {
                let mut refs = vec![codes.clone(), scales.clone()];
                if let Some(ts) = tensor_scale {
                    refs.push(ts.clone());
                }
                check_inputs_read(&refs, &input_param_names, &read_names, &mut failures);
            }
            TensorNode::Contract { lhs, rhs, .. } => {
                check_inputs_read(
                    &[lhs.clone(), rhs.clone()],
                    &input_param_names,
                    &read_names,
                    &mut failures,
                );
            }
            TensorNode::Attention {
                q,
                k,
                v,
                varlen_cu_seqlens,
                ..
            } => {
                let mut refs = vec![q.clone(), k.clone(), v.clone()];
                if let Some(cu) = varlen_cu_seqlens {
                    refs.push(cu.clone());
                }
                check_inputs_read(&refs, &input_param_names, &read_names, &mut failures);
            }
            TensorNode::CausalConv1d {
                state_inout,
                input,
                weight,
                slot_ids,
                positions,
                ..
            } => {
                check_inputs_read(
                    &[
                        state_inout.clone(),
                        input.clone(),
                        weight.clone(),
                        slot_ids.clone(),
                        positions.clone(),
                    ],
                    &input_param_names,
                    &read_names,
                    &mut failures,
                );
                if !written_names.contains(state_inout.as_str()) {
                    failures.push(FailureDiagnostic {
                        domain: Domain::Functional,
                        code: "MissingConvStateUpdate".to_string(),
                        line: 1,
                        message: format!(
                            "CausalConv1d rolling state `{state_inout}` is never updated"
                        ),
                        witness: BTreeMap::new(),
                    });
                }
            }
            TensorNode::Gather { table, indices, .. } => {
                check_inputs_read(
                    &[table.clone(), indices.clone()],
                    &input_param_names,
                    &read_names,
                    &mut failures,
                );
            }
        }
    }

    let cfg = &lowered.cfg;

    // Map fresh integer-load `VarInfo` IDs (`load_<id>`) back to their exact source buffer for
    // Gather detection via `v.array_read` (falling back only when `array_read` is absent AND
    // there is a unique read integer `In` buffer; never guessing when ambiguous).
    let read_int_in_bufs: Vec<&str> = int_in_bufs
        .iter()
        .copied()
        .filter(|name| read_names.contains(name))
        .collect();
    let mut int_load_bufs = BTreeMap::new();
    for v in lowered.var_table.all() {
        if !v.name.starts_with("load_") {
            continue;
        }
        if let Some(orig) = &v.array_read {
            if let Some(buf_name) = lowered.buffer_names.get(&orig.src_buf_id)
                && int_in_bufs.contains(buf_name.as_str())
            {
                int_load_bufs.insert(v.id, buf_name.clone());
            }
        } else if read_int_in_bufs.len() == 1 {
            int_load_bufs.insert(v.id, read_int_in_bufs[0].to_string());
        }
    }

    let mut ctx = LiftCtx {
        lowered,
        spec,
        stores: BTreeMap::new(),
        int_load_bufs,
        budget_exhausted: false,
    };

    // 1. Lift PTX CFG dataflow over the shared `SiteLoweringTable`.
    let mut state = LiftState::default();
    lift_cfg_region(cfg, &mut state, &mut ctx);
    if ctx.budget_exhausted {
        inconclusives.push(FailureDiagnostic {
            domain: Domain::Functional,
            code: "LiftBudgetExhausted".to_string(),
            line: 1,
            message: "functional dataflow lifter exceeded CFG traversal budget".to_string(),
            witness: BTreeMap::new(),
        });
        return FunctionalOutcome {
            failures,
            inconclusives,
            extra_smt_checks,
        };
    }

    // 2. If `spec.math` contains `Attention`, run real K/V loop + live causal/SWA + lifted-AST QF_UFNRA check.
    let mut verified_attention_outs: BTreeSet<String> = BTreeSet::new();
    for node in &spec.math {
        if let TensorNode::Attention {
            out,
            q,
            k,
            v,
            scale,
            causal,
            swa_window,
            ..
        } = node
        {
            extra_smt_checks += 1;
            let ok = verify_attention_lifted_qf_ufnra(
                cfg,
                lowered,
                out,
                q,
                k,
                v,
                *scale as f32,
                *causal,
                *swa_window,
                mode,
                timeout_ms,
                &mut failures,
                &mut inconclusives,
            );
            if ok {
                verified_attention_outs.insert(out.clone());
            }
        }
    }

    // 3. Verify every stored value for every `OpSpec.math` output buffer at its exact `(dst_row, dst_col)`.
    let nodes_by_out: BTreeMap<&str, &TensorNode> =
        spec.math.iter().map(|n| (node_out_name(n), n)).collect();

    for out_name in &output_param_names {
        let Some(&node) = nodes_by_out.get(out_name.as_str()) else {
            continue;
        };
        if verified_attention_outs.contains(out_name) {
            continue;
        }
        let Some(store_list) = ctx.stores.get(out_name) else {
            if written_names.contains(out_name.as_str()) {
                inconclusives.push(FailureDiagnostic {
                    domain: Domain::Functional,
                    code: "UnliftedOutputStore".to_string(),
                    line: 1,
                    message: format!("could not lift symbolic expression stored to `{out_name}`"),
                    witness: BTreeMap::new(),
                });
            }
            continue;
        };

        for st in store_list {
            if let TensorNode::Attention { .. } = node {
                // Attention failures/inconclusives were already emitted in step 2.
                continue;
            }
            match check_stored_matches_node(
                &st.expr,
                &st.dst_row,
                &st.dst_col,
                node,
                &nodes_by_out,
                spec,
                &lowered.var_table,
            ) {
                MatchVerdict::Matched => {}
                MatchVerdict::Opaque(reason) => {
                    inconclusives.push(FailureDiagnostic {
                        domain: Domain::Functional,
                        code: "OpaqueFunctionalExpr".to_string(),
                        line: st.line,
                        message: format!(
                            "output `{out_name}` at ({}, {}) stores unliftable expression ({reason}): `{}`",
                            st.dst_row, st.dst_col, st.expr
                        ),
                        witness: BTreeMap::new(),
                    });
                }
                MatchVerdict::Mismatch(detail) => {
                    failures.push(FailureDiagnostic {
                        domain: Domain::Functional,
                        code: "StoredExprMismatch".to_string(),
                        line: st.line,
                        message: format!(
                            "output `{out_name}` at ({}, {}) stores `{}`: {detail}",
                            st.dst_row, st.dst_col, st.expr
                        ),
                        witness: BTreeMap::new(),
                    });
                }
            }
        }
    }

    // 4. Quantifier-free constructive inverse output coverage (`QF_LIA` in `Z3 ∧ CVC5`) for dense `Out` buffers.
    if failures.is_empty() && inconclusives.is_empty() {
        for out_name in &dense_out_buffers {
            let store_sites: Vec<(u32, &GlobalSiteMeta)> = lowered
                .sites
                .global_sites
                .iter()
                .filter(|(_, g)| g.is_store && g.buf_name == *out_name)
                .map(|(&site_id, g)| (site_id, g))
                .collect();
            let Some(bc) = lowered.launch_contract.buffers.iter().find(|b| {
                lowered.buffer_names.get(&b.buf_id).map(String::as_str) == Some(out_name.as_str())
            }) else {
                continue;
            };
            if !store_sites.is_empty() {
                extra_smt_checks += 1;
                verify_dense_output_coverage_qf_lia(
                    out_name,
                    bc,
                    &store_sites,
                    lowered,
                    launch,
                    mode,
                    timeout_ms,
                    &mut failures,
                    &mut inconclusives,
                );
                continue;
            }
            let tma_store_sites: Vec<(u32, &TmaSiteMeta)> = lowered
                .sites
                .tma_sites
                .iter()
                .filter(|(_, t)| t.is_store && t.buf_name == *out_name)
                .map(|(&site_id, t)| (site_id, t))
                .collect();
            if !tma_store_sites.is_empty() {
                extra_smt_checks += 1;
                verify_dense_tma_output_coverage_qf_lia(
                    out_name,
                    bc,
                    &tma_store_sites,
                    lowered,
                    launch,
                    mode,
                    timeout_ms,
                    &mut failures,
                    &mut inconclusives,
                );
            }
        }
    }

    FunctionalOutcome {
        failures,
        inconclusives,
        extra_smt_checks,
    }
}

fn check_inputs_read(
    inputs: &[String],
    param_inputs: &BTreeSet<&str>,
    read_names: &BTreeSet<&str>,
    failures: &mut Vec<FailureDiagnostic>,
) {
    for inp in inputs {
        if param_inputs.contains(inp.as_str()) && !read_names.contains(inp.as_str()) {
            failures.push(FailureDiagnostic {
                domain: Domain::Functional,
                code: "UnusedSpecInput".to_string(),
                line: 1,
                message: format!(
                    "OpSpec input buffer `{inp}` is referenced by math DAG but never loaded in PTX"
                ),
                witness: BTreeMap::new(),
            });
        }
    }
}
