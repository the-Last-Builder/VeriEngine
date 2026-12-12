//! Online-softmax, sliding-window, 3D GQA / paged decode, and multi-warp Tensor-Core MMA
//! FlashAttention-2 functional verification (`QF_UFNRA` recurrence proof in `Z3 ∧ CVC5` + live
//! causal/SWA/softcap/LSE guard extraction + loop-body symbolic evaluator on [`TensorExpr`]).

use super::expr::{
    BinaryMathOp, IdxExpr, ScalarConst, TensorExpr, UnaryMathOp, expr_add, expr_binary, expr_div,
    expr_mul, expr_neg, expr_sub, expr_unary,
};
use crate::ptx::ast::{Operand, PtxInst};
use crate::ptx::cfg::{CanonicalLoopShape, Cfg};
use crate::ptx::lower::{LoopHeaderMeta, LoweredKernel};
use crate::smt::{SmtResult, SolverMode, check_raw_smt2};
use crate::spec::TensorNode;
use crate::verify::{Domain, FailureDiagnostic};
use std::collections::{BTreeMap, BTreeSet};
use verikernel_core::ir::CmpOp;

const LOG2_E_F32: f32 = std::f32::consts::LOG2_E;
const LN_2_F32: f32 = std::f32::consts::LN_2;

fn approx_f32(a: f32, b: f32) -> bool {
    if a == b {
        return true;
    }
    if !a.is_finite() || !b.is_finite() {
        return false;
    }
    if a == 0.0 || b == 0.0 {
        return false;
    }
    (a - b).abs() <= a.abs().max(b.abs()) * 1e-4
}

fn expr_as_f32(e: &TensorExpr) -> Option<f32> {
    if let TensorExpr::Const(sc) = e {
        Some(f32::from_bits(sc.f32_bits))
    } else {
        None
    }
}

fn collect_expr_bufs(e: &TensorExpr, out: &mut BTreeSet<String>) {
    match e {
        TensorExpr::Load { buf, .. } => {
            out.insert(buf.clone());
        }
        TensorExpr::Unary { arg, .. } => collect_expr_bufs(arg, out),
        TensorExpr::Binary { lhs, rhs, .. } => {
            collect_expr_bufs(lhs, out);
            collect_expr_bufs(rhs, out);
        }
        TensorExpr::Fma { a, b, c } => {
            collect_expr_bufs(a, out);
            collect_expr_bufs(b, out);
            collect_expr_bufs(c, out);
        }
        TensorExpr::Ite {
            then_val, else_val, ..
        } => {
            collect_expr_bufs(then_val, out);
            collect_expr_bufs(else_val, out);
        }
        TensorExpr::Reduce { body, .. } => collect_expr_bufs(body, out),
        TensorExpr::DequantElem {
            codes_buf,
            scales_buf,
            tensor_scale,
            ..
        } => {
            out.insert(codes_buf.clone());
            out.insert(scales_buf.clone());
            if let Some(ts) = tensor_scale {
                collect_expr_bufs(ts, out);
            }
        }
        TensorExpr::QuantizeCode {
            input,
            scale,
            tensor_scale,
            ..
        } => {
            collect_expr_bufs(input, out);
            collect_expr_bufs(scale, out);
            if let Some(ts) = tensor_scale {
                collect_expr_bufs(ts, out);
            }
        }
        TensorExpr::QuantizeScale {
            amax, tensor_scale, ..
        } => {
            collect_expr_bufs(amax, out);
            if let Some(ts) = tensor_scale {
                collect_expr_bufs(ts, out);
            }
        }
        TensorExpr::Const(_) | TensorExpr::ScalarParam(_) | TensorExpr::Opaque(_) => {}
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn verify_attention_lifted_qf_ufnra(
    cfg: &Cfg,
    lowered: &LoweredKernel,
    node: &TensorNode,
    mode: SolverMode,
    timeout_ms: u64,
    failures: &mut Vec<FailureDiagnostic>,
    inconclusives: &mut Vec<FailureDiagnostic>,
) -> bool {
    let TensorNode::Attention {
        out: out_name,
        q: q_name,
        k: k_name,
        v: v_name,
        scale,
        causal,
        swa_window,
        varlen_cu_seqlens,
        out_lse,
        page_table,
        kv_lens,
        score_softcap,
        score_bias,
        sinks,
    } = node
    else {
        return false;
    };
    let spec_scale = *scale as f32;

    if score_bias.is_some() || sinks.is_some() || varlen_cu_seqlens.is_some() {
        inconclusives.push(FailureDiagnostic {
            domain: Domain::Functional,
            code: "UnsupportedAttentionFeature".to_string(),
            line: 1,
            message: "Attention functional verifier does not yet discharge score_bias, sinks, or varlen_cu_seqlens"
                .to_string(),
            witness: BTreeMap::new(),
        });
        return false;
    }

    // 1. Locate the K/V online-softmax loop (must be a real canonical loop containing `max.f32` + `ex2`).
    let mut kv_loop: Option<(usize, &BTreeSet<usize>, &LoopHeaderMeta)> = None;
    for (&header, nodes) in &cfg.loops {
        if matches!(
            cfg.loop_shapes.get(&header),
            Some(CanonicalLoopShape::MbarrierSpin { .. })
        ) {
            continue;
        }
        let Some(meta) = lowered.sites.loop_headers.get(&header) else {
            continue;
        };
        let has_max_and_ex2 = nodes.iter().any(|&b| {
            cfg.blocks[b]
                .insts(&lowered.entry)
                .any(|i| i.opcode == "max" && i.has_modifier("f32"))
        }) && nodes.iter().any(|&b| {
            cfg.blocks[b]
                .insts(&lowered.entry)
                .any(|i| i.opcode == "ex2")
        });
        if has_max_and_ex2 {
            kv_loop = Some((header, nodes, meta));
            break;
        }
    }

    let Some((hdr, loop_nodes, hdr_meta)) = kv_loop else {
        failures.push(FailureDiagnostic {
            domain: Domain::Functional,
            code: "MissingAttentionKvLoop".to_string(),
            line: 1,
            message:
                "Attention kernel must execute a canonical K/V loop with online-softmax max/ex2"
                    .to_string(),
            witness: BTreeMap::new(),
        });
        return false;
    };

    let skip_header = !matches!(
        cfg.loop_shapes.get(&hdr),
        Some(CanonicalLoopShape::BottomTested {
            header_has_exit: false,
            ..
        })
    );
    let mut body_insts: Vec<&PtxInst> = Vec::new();
    for &b in loop_nodes {
        if skip_header && b == hdr_meta.header_bb {
            continue;
        }
        body_insts.extend(cfg.blocks[b].insts(&lowered.entry));
    }

    let mut post_insts: Vec<&PtxInst> = Vec::new();
    for (b_idx, bb) in cfg.blocks.iter().enumerate() {
        if !loop_nodes.contains(&b_idx) && b_idx > hdr_meta.header_bb {
            post_insts.extend(bb.insts(&lowered.entry));
        }
    }

    // Dispatch to multi-warp Tensor-Core MMA tiled FlashAttention-2 verifier when the K/V loop uses `mma`.
    let has_mma = body_insts.iter().any(|i| i.opcode == "mma");
    if has_mma {
        if page_table.is_some() || kv_lens.is_some() {
            inconclusives.push(FailureDiagnostic {
                domain: Domain::Functional,
                code: "UnsupportedAttentionFeature".to_string(),
                line: 1,
                message: "MMA FlashAttention verifier does not yet discharge paged KV cache or dynamic kv_lens"
                    .to_string(),
                witness: BTreeMap::new(),
            });
            return false;
        }
        return verify_mma_tiled_flash_attention(
            cfg,
            lowered,
            hdr_meta,
            loop_nodes,
            &body_insts,
            &post_insts,
            out_name,
            q_name,
            k_name,
            v_name,
            spec_scale,
            *causal,
            *swa_window,
            *score_softcap,
            out_lse.as_deref(),
            mode,
            timeout_ms,
            failures,
            inconclusives,
        );
    }

    // --- Path A: Scalar / Warp-Dot Online Softmax, SWA, GQA, Paged Decode Attention ---

    // 2. Identify the post-loop `out = o_reg / l_reg` (or `o_reg * rcp(l_reg)`) flowing to `st.global [out]`.
    let Some((o_reg, l_reg, store_line)) = find_post_loop_o_div_l(&post_insts, lowered, out_name)
    else {
        failures.push(FailureDiagnostic {
            domain: Domain::Functional,
            code: "StoredExprMismatch".to_string(),
            line: 1,
            message: format!(
                "Attention output `{out_name}` does not store normalized `o / l` from K/V loop accumulators"
            ),
            witness: BTreeMap::new(),
        });
        return false;
    };

    // 3. Identify `max.f32 m_new, m_old, score_reg` inside the K/V loop body.
    let Some((m_new_reg, m_old_reg, score_reg, max_site_id, max_line)) =
        body_insts.iter().find_map(|i| {
            if i.opcode == "max"
                && i.has_modifier("f32")
                && let (Some(Operand::Reg(d)), Some(Operand::Reg(a)), Some(Operand::Reg(b))) =
                    (i.operands.first(), i.operands.get(1), i.operands.get(2))
            {
                Some((
                    d.clone(),
                    a.clone(),
                    b.clone(),
                    i.site_id,
                    lowered.origins.source_line(i.site_id),
                ))
            } else {
                None
            }
        })
    else {
        failures.push(FailureDiagnostic {
            domain: Domain::Functional,
            code: "MissingOnlineSoftmaxMax".to_string(),
            line: 1,
            message: "Attention K/V loop missing `max.f32` running-maximum update".to_string(),
            witness: BTreeMap::new(),
        });
        return false;
    };

    // 4. Verify LIVE causal, SWA, and softcap guards.
    let mut ok_guards = true;
    if *causal && !check_live_causal_guard(hdr_meta, &body_insts, Some(&score_reg), lowered) {
        failures.push(FailureDiagnostic {
            domain: Domain::Functional,
            code: "MissingCausalMask".to_string(),
            line: max_line,
            message: "causal Attention lacks a live K/V loop upper bound (`kv <= q_pos`) or score causal mask"
                .to_string(),
            witness: BTreeMap::new(),
        });
        ok_guards = false;
    }
    if let Some(win) = *swa_window
        && !check_live_swa_guard(hdr_meta, &body_insts, Some(&score_reg), win, lowered)
    {
        failures.push(FailureDiagnostic {
            domain: Domain::Functional,
            code: "MissingSwaWindowBound".to_string(),
            line: max_line,
            message: format!(
                "Attention declares swa_window={win}, but neither K/V loop lower bound nor live score mask enforces window {win}"
            ),
            witness: BTreeMap::new(),
        });
        ok_guards = false;
    }

    // 5. Lift actual K/V loop body SSA expressions and verify score derives from `(q, k)` with exact `spec_scale * LOG2_E`.
    let mut sym_regs: BTreeMap<String, TensorExpr> = BTreeMap::new();
    for (b_idx, bb) in cfg.blocks.iter().enumerate() {
        if !loop_nodes.contains(&b_idx) && b_idx < hdr_meta.header_bb {
            for inst in bb.insts(&lowered.entry) {
                eval_loop_body_sym(inst, &mut sym_regs, lowered, v_name);
            }
        }
    }
    sym_regs.insert(
        m_old_reg.clone(),
        TensorExpr::ScalarParam("m_old".to_string()),
    );
    sym_regs.insert(l_reg.clone(), TensorExpr::ScalarParam("l_old".to_string()));
    sym_regs.insert(o_reg.clone(), TensorExpr::ScalarParam("o_old".to_string()));

    let mut score_expr_before_max: Option<TensorExpr> = None;
    let mut mul_log2e_regs: BTreeSet<String> = BTreeSet::new();
    let mut alpha_ex2_log2e: Option<bool> = None;
    let mut prob_ex2_log2e: Option<bool> = None;

    for inst in &body_insts {
        if inst.site_id == max_site_id {
            score_expr_before_max = sym_regs.get(&score_reg).cloned();
            sym_regs.insert(score_reg.clone(), TensorExpr::ScalarParam("s".to_string()));
        }

        if inst.opcode == "mul"
            && inst.has_modifier("f32")
            && let (Some(Operand::Reg(d)), Some(a), Some(b)) = (
                inst.operands.first(),
                inst.operands.get(1),
                inst.operands.get(2),
            )
        {
            let ea = eval_sym_op(a, &sym_regs);
            let eb = eval_sym_op(b, &sym_regs);
            if let Some(c) = expr_as_f32(&eb)
                && approx_f32(c, LOG2_E_F32)
                && matches!(
                    &ea,
                    TensorExpr::Binary {
                        op: BinaryMathOp::Sub,
                        ..
                    }
                )
            {
                mul_log2e_regs.insert(d.clone());
                sym_regs.insert(d.clone(), ea);
                continue;
            }
            if let Some(c) = expr_as_f32(&ea)
                && approx_f32(c, LOG2_E_F32)
                && matches!(
                    &eb,
                    TensorExpr::Binary {
                        op: BinaryMathOp::Sub,
                        ..
                    }
                )
            {
                mul_log2e_regs.insert(d.clone());
                sym_regs.insert(d.clone(), eb);
                continue;
            }
        }

        if inst.opcode == "ex2"
            && let Some(Operand::Reg(src_r)) = inst.operands.get(1)
        {
            let used_log2e = mul_log2e_regs.contains(src_r);
            if let Some(TensorExpr::Binary {
                op: BinaryMathOp::Sub,
                lhs,
                ..
            }) = sym_regs.get(src_r)
            {
                if matches!(lhs.as_ref(), TensorExpr::ScalarParam(s) if s == "m_old") {
                    alpha_ex2_log2e = Some(used_log2e);
                } else if matches!(lhs.as_ref(), TensorExpr::ScalarParam(s) if s == "s") {
                    prob_ex2_log2e = Some(used_log2e);
                }
            }
        }

        if let Some(Operand::Reg(d)) = inst.operands.first() {
            mul_log2e_regs.remove(d);
        }
        eval_loop_body_sym(inst, &mut sym_regs, lowered, v_name);
    }

    let (base_consistent, ex2_uses_log2e) = match (alpha_ex2_log2e, prob_ex2_log2e) {
        (Some(a_l2e), Some(p_l2e)) => (a_l2e == p_l2e, a_l2e),
        (None, Some(p_l2e)) => (true, p_l2e),
        (Some(a_l2e), None) => (true, a_l2e),
        (None, None) => (true, false),
    };

    let score_ok = base_consistent
        && score_expr_before_max.as_ref().is_some_and(|se| {
            let mut bufs = BTreeSet::new();
            collect_expr_bufs(se, &mut bufs);
            if !(bufs.contains(q_name) && bufs.contains(k_name)) {
                return false;
            }
            if let Some(cap) = *score_softcap {
                if !ex2_uses_log2e || !expr_has_softcap(se, cap as f32) {
                    return false;
                }
                let inner = extract_inner_tanh_scale(se).unwrap_or(1.0);
                approx_f32(inner * (cap as f32), spec_scale)
            } else {
                let score_scale = extract_mul_scale(se).unwrap_or(1.0);
                if ex2_uses_log2e {
                    approx_f32(score_scale, spec_scale)
                } else {
                    approx_f32(score_scale, spec_scale * LOG2_E_F32)
                }
            }
        });
    if !score_ok {
        failures.push(FailureDiagnostic {
            domain: Domain::Functional,
            code: "AttentionScaleOrBaseMismatch".to_string(),
            line: max_line,
            message: format!(
                "Attention score `{score_reg}` does not compute `(q*k)` with exact base-e scaling `scale * log2(e)` (expected {})",
                spec_scale * LOG2_E_F32
            ),
            witness: BTreeMap::new(),
        });
        return false;
    }

    // Verify optional `out_lse` epilogue store (`m_final + ln(l_final)` or `m_final * ln(2) + log2(l_final) * ln(2)`).
    if let Some(lse_name) = out_lse
        && !verify_post_loop_lse(
            &post_insts,
            lowered,
            lse_name,
            &m_old_reg,
            &m_new_reg,
            &l_reg,
        )
    {
        failures.push(FailureDiagnostic {
            domain: Domain::Functional,
            code: "StoredExprMismatch".to_string(),
            line: store_line,
            message: format!(
                "Attention LSE output `{lse_name}` does not store log-sum-exp `m + log(l)` from K/V loop accumulators"
            ),
            witness: BTreeMap::new(),
        });
        return false;
    }

    // 6. Emit the ACTUAL lifted ASTs into `QF_UFNRA` and discharge in BOTH `Z3 ∧ CVC5`.
    let Some(m_new_ast) = sym_regs.get(&m_new_reg) else {
        inconclusives.push(FailureDiagnostic {
            domain: Domain::Functional,
            code: "OnlineSoftmaxInconclusive".to_string(),
            line: max_line,
            message: "could not lift running maximum expression `m_new`".to_string(),
            witness: BTreeMap::new(),
        });
        return false;
    };
    let Some(l_new_ast) = sym_regs.get(&l_reg) else {
        inconclusives.push(FailureDiagnostic {
            domain: Domain::Functional,
            code: "OnlineSoftmaxInconclusive".to_string(),
            line: store_line,
            message: "could not lift running denominator expression `l_new`".to_string(),
            witness: BTreeMap::new(),
        });
        return false;
    };
    let Some(o_new_ast) = sym_regs.get(&o_reg) else {
        inconclusives.push(FailureDiagnostic {
            domain: Domain::Functional,
            code: "OnlineSoftmaxInconclusive".to_string(),
            line: store_line,
            message: "could not lift running output accumulator expression `o_new`".to_string(),
            witness: BTreeMap::new(),
        });
        return false;
    };

    let (Some(m_smt), Some(l_smt), Some(o_smt)) = (
        expr_to_ufnra_smt(m_new_ast),
        expr_to_ufnra_smt(l_new_ast),
        expr_to_ufnra_smt(o_new_ast),
    ) else {
        inconclusives.push(FailureDiagnostic {
            domain: Domain::Functional,
            code: "OnlineSoftmaxInconclusive".to_string(),
            line: max_line,
            message: format!(
                "could not translate lifted softmax recurrence into QF_UFNRA (m={m_new_ast}, l={l_new_ast}, o={o_new_ast})"
            ),
            witness: BTreeMap::new(),
        });
        return false;
    };

    discharge_online_softmax_ufnra(
        &m_smt,
        &l_smt,
        &o_smt,
        &format!("l_new={l_new_ast}, o_new={o_new_ast}"),
        max_line,
        ok_guards,
        mode,
        timeout_ms,
        failures,
        inconclusives,
    )
}

/// Multi-warp Tensor-Core MMA tiled FlashAttention-2 (`Br x Bc`) verifier:
/// checks QK^T & PV MMA provenance, base-`e` scaling / softcap, live causal/SWA guards,
/// post-loop `o / l` (and optional `out_lse`), and discharges the lifted `(m_new, l_new, o_new)`
/// online-softmax tile recurrence in `QF_UFNRA` (`Z3 ∧ CVC5`).
#[allow(clippy::too_many_arguments)]
fn verify_mma_tiled_flash_attention(
    cfg: &Cfg,
    lowered: &LoweredKernel,
    hdr_meta: &LoopHeaderMeta,
    loop_nodes: &BTreeSet<usize>,
    body_insts: &[&PtxInst],
    post_insts: &[&PtxInst],
    out_name: &str,
    q_name: &str,
    k_name: &str,
    v_name: &str,
    spec_scale: f32,
    causal: bool,
    swa_window: Option<u32>,
    score_softcap: Option<f64>,
    out_lse: Option<&str>,
    mode: SolverMode,
    timeout_ms: u64,
    failures: &mut Vec<FailureDiagnostic>,
    inconclusives: &mut Vec<FailureDiagnostic>,
) -> bool {
    // 1. Identify ALL post-loop normalized stores `o_reg / l_reg` to `out_name`, grouped by `l_reg`.
    let o_l_pairs = find_all_post_loop_o_div_l(post_insts, lowered, out_name);
    if o_l_pairs.is_empty() {
        failures.push(FailureDiagnostic {
            domain: Domain::Functional,
            code: "StoredExprMismatch".to_string(),
            line: 1,
            message: format!(
                "MMA FlashAttention output `{out_name}` does not store normalized `o / l` from K/V tile accumulators"
            ),
            witness: BTreeMap::new(),
        });
        return false;
    }
    let mut rows_by_l: BTreeMap<String, (Vec<String>, u32)> = BTreeMap::new();
    for (o_r, l_r, line) in &o_l_pairs {
        let entry = rows_by_l
            .entry(l_r.clone())
            .or_insert_with(|| (Vec::new(), *line));
        if !entry.0.contains(o_r) {
            entry.0.push(o_r.clone());
        }
    }

    // 2. Verify `Q`, `K`, `V` provenance across pre-loop and K/V tile loop `ld.global` / `cp.async` / `mma`.
    let mut loaded_bufs: BTreeSet<String> = BTreeSet::new();
    for s in lowered.sites.global_sites.values() {
        if !s.is_store {
            loaded_bufs.insert(s.buf_name.clone());
        }
    }
    for cp in lowered.sites.cp_async_sites.values() {
        loaded_bufs.insert(cp.src_buf_name.clone());
    }
    for tma in lowered.sites.tma_sites.values() {
        if !tma.is_store {
            loaded_bufs.insert(tma.buf_name.clone());
        }
    }
    if !(loaded_bufs.contains(q_name)
        && loaded_bufs.contains(k_name)
        && loaded_bufs.contains(v_name))
    {
        failures.push(FailureDiagnostic {
            domain: Domain::Functional,
            code: "UnusedSpecInput".to_string(),
            line: 1,
            message: format!(
                "MMA FlashAttention kernel missing loads from Q=`{q_name}`, K=`{k_name}`, or V=`{v_name}`"
            ),
            witness: BTreeMap::new(),
        });
        return false;
    }

    // 3. Locate the running-maximum `max.f32 m_new, m_old, tile_max` associated with `primary_l_reg` / `primary_o_reg`.
    let mma_count = body_insts.iter().filter(|i| i.opcode == "mma").count();
    if mma_count < 2 {
        failures.push(FailureDiagnostic {
            domain: Domain::Functional,
            code: "MissingAttentionKvLoop".to_string(),
            line: 1,
            message: "MMA FlashAttention K/V loop requires both QK^T and PV `mma` instructions"
                .to_string(),
            witness: BTreeMap::new(),
        });
        return false;
    }

    // Identify the running-max `max.f32` that updates the persistent row max `m_old` (i.e. a register
    // initialized before the loop or updated via `mov m_old, m_new` / self-update `max m_new, m_old, tile_max`
    // and consumed in `sub m_old - m_new`).
    let mut pre_regs: BTreeSet<String> = BTreeSet::new();
    for (b_idx, bb) in cfg.blocks.iter().enumerate() {
        if !loop_nodes.contains(&b_idx) && b_idx < hdr_meta.header_bb {
            for inst in bb.insts(&lowered.entry) {
                if let Some(Operand::Reg(d)) = inst.operands.first() {
                    pre_regs.insert(d.clone());
                }
            }
        }
    }
    // Collect ALL candidate `(m_old, m_new, line)` running-maximum rescale pairs in `body_insts`.
    let mut candidate_m_pairs: Vec<(String, String, u32)> = Vec::new();
    for inst in body_insts {
        if inst.opcode == "sub"
            && inst.has_modifier("f32")
            && let (Some(Operand::Reg(_)), Some(Operand::Reg(a)), Some(Operand::Reg(b))) = (
                inst.operands.first(),
                inst.operands.get(1),
                inst.operands.get(2),
            )
            && pre_regs.contains(a)
        {
            let defined_by_max = body_insts.iter().any(|mi| {
                mi.opcode == "max"
                    && mi.has_modifier("f32")
                    && matches!(mi.operands.first(), Some(Operand::Reg(d)) if d == b)
                    && (matches!(mi.operands.get(1), Some(Operand::Reg(r)) if r == a)
                        || matches!(mi.operands.get(2), Some(Operand::Reg(r)) if r == a))
            });
            if defined_by_max
                && !candidate_m_pairs
                    .iter()
                    .any(|(ma, mb, _)| ma == a && mb == b)
            {
                candidate_m_pairs.push((
                    a.clone(),
                    b.clone(),
                    lowered.origins.source_line(inst.site_id),
                ));
            }
        }
    }
    let Some(&(_, _, first_max_line)) = candidate_m_pairs.first() else {
        failures.push(FailureDiagnostic {
            domain: Domain::Functional,
            code: "MissingOnlineSoftmaxMax".to_string(),
            line: 1,
            message:
                "MMA FlashAttention K/V loop missing online-softmax `m_old - m_new` rescale path"
                    .to_string(),
            witness: BTreeMap::new(),
        });
        return false;
    };

    // 4. Verify live causal & SWA guards (allowing any score register in MMA loop).
    let mut ok_guards = true;
    if causal && !check_live_causal_guard(hdr_meta, body_insts, None, lowered) {
        failures.push(FailureDiagnostic {
            domain: Domain::Functional,
            code: "MissingCausalMask".to_string(),
            line: first_max_line,
            message: "causal MMA FlashAttention lacks a live K/V loop upper bound or causal `-Inf` score mask"
                .to_string(),
            witness: BTreeMap::new(),
        });
        ok_guards = false;
    }
    if let Some(win) = swa_window
        && !check_live_swa_guard(hdr_meta, body_insts, None, win, lowered)
    {
        failures.push(FailureDiagnostic {
            domain: Domain::Functional,
            code: "MissingSwaWindowBound".to_string(),
            line: first_max_line,
            message: format!(
                "MMA FlashAttention declares swa_window={win}, but lacks live SWA window bound {win}"
            ),
            witness: BTreeMap::new(),
        });
        ok_guards = false;
    }

    // 5. Verify EVERY distinct `(l_reg, o_regs)` row accumulator group independently:
    //    - Match `l_reg` to its own `(m_old, m_new)` rescale pair;
    //    - Verify exact `scale` / `log2(e)` / `score_softcap` along the actual QK^T score -> `ex2`
    //      dataflow (and require base consistency between `alpha` and `p`);
    //    - Require PV `mma` A-operand row slots (`{a[0], a[2]}` for `d[0..2]`, `{a[1], a[3]}` for
    //      `d[2..4]`) to trace directly to lifted `ex2(...)` (zero fabricated fallback);
    //    - Verify `out_lse` for every row if declared, and prove `(m_new, l_new, o_new)` in `QF_UFNRA`.
    let mut verified_ufnra_queries: BTreeSet<(String, String, String)> = BTreeSet::new();
    let mut all_ok = ok_guards;

    for (l_reg, (o_regs, store_line)) in &rows_by_l {
        let mut matched_lift: Option<(MmaRowLift, String, String, u32)> = None;
        for (m_old_reg, m_new_reg, max_line) in &candidate_m_pairs {
            let lifted = lift_mma_row_recurrence(
                body_insts,
                lowered,
                v_name,
                spec_scale,
                score_softcap,
                m_old_reg,
                m_new_reg,
                l_reg,
                o_regs,
            );
            if lifted.l_depends_on_row {
                matched_lift = Some((lifted, m_old_reg.clone(), m_new_reg.clone(), *max_line));
                break;
            }
        }
        let Some((lifted, m_old_reg, m_new_reg, max_line)) = matched_lift else {
            failures.push(FailureDiagnostic {
                domain: Domain::Functional,
                code: "OnlineSoftmaxRescaleViolation".to_string(),
                line: *store_line,
                message: format!(
                    "MMA FlashAttention denominator `{l_reg}` does not match any `m_old - m_new` online-softmax rescale path"
                ),
                witness: BTreeMap::new(),
            });
            return false;
        };

        if !lifted.seen_qk_mma || !lifted.seen_pv_mma {
            failures.push(FailureDiagnostic {
                domain: Domain::Functional,
                code: "OnlineSoftmaxRescaleViolation".to_string(),
                line: max_line,
                message: format!(
                    "MMA FlashAttention row `{l_reg}` missing verified QK^T -> exp2 -> PV MMA chain"
                ),
                witness: BTreeMap::new(),
            });
            return false;
        }

        if !lifted.scale_and_base_ok {
            failures.push(FailureDiagnostic {
                domain: Domain::Functional,
                code: "AttentionScaleOrBaseMismatch".to_string(),
                line: max_line,
                message: format!(
                    "MMA FlashAttention row `{l_reg}` score/ex2 dataflow lacks consistent `scale * log2(e)` factor ({}) or softcap tanh",
                    spec_scale * LOG2_E_F32
                ),
                witness: BTreeMap::new(),
            });
            return false;
        }

        if let Some(lse_name) = out_lse
            && !verify_post_loop_lse(post_insts, lowered, lse_name, &m_old_reg, &m_new_reg, l_reg)
        {
            failures.push(FailureDiagnostic {
                domain: Domain::Functional,
                code: "StoredExprMismatch".to_string(),
                line: *store_line,
                message: format!(
                    "MMA FlashAttention LSE output `{lse_name}` does not store `m + log(l)` for row `{l_reg}`"
                ),
                witness: BTreeMap::new(),
            });
            return false;
        }

        let (Some(m_new_ast), Some(l_new_ast)) = (&lifted.m_new_ast, &lifted.l_new_ast) else {
            inconclusives.push(FailureDiagnostic {
                domain: Domain::Functional,
                code: "OnlineSoftmaxInconclusive".to_string(),
                line: max_line,
                message: format!(
                    "could not lift MMA FlashAttention online-softmax recurrence for `{l_reg}`"
                ),
                witness: BTreeMap::new(),
            });
            return false;
        };
        let (Some(m_smt), Some(l_smt)) =
            (expr_to_ufnra_smt(m_new_ast), expr_to_ufnra_smt(l_new_ast))
        else {
            inconclusives.push(FailureDiagnostic {
                domain: Domain::Functional,
                code: "OnlineSoftmaxInconclusive".to_string(),
                line: max_line,
                message: format!(
                    "could not translate MMA FlashAttention row `{l_reg}` recurrence to QF_UFNRA (m={m_new_ast}, l={l_new_ast})"
                ),
                witness: BTreeMap::new(),
            });
            return false;
        };

        for o_reg in o_regs {
            let Some(o_new_ast) = lifted.o_new_asts.get(o_reg) else {
                inconclusives.push(FailureDiagnostic {
                    domain: Domain::Functional,
                    code: "OnlineSoftmaxInconclusive".to_string(),
                    line: *store_line,
                    message: format!(
                        "could not lift MMA FlashAttention output accumulator `{o_reg}` for row `{l_reg}`"
                    ),
                    witness: BTreeMap::new(),
                });
                return false;
            };
            let Some(o_smt) = expr_to_ufnra_smt(o_new_ast) else {
                inconclusives.push(FailureDiagnostic {
                    domain: Domain::Functional,
                    code: "OnlineSoftmaxInconclusive".to_string(),
                    line: *store_line,
                    message: format!(
                        "could not translate MMA FlashAttention accumulator `{o_reg}` to QF_UFNRA (o={o_new_ast})"
                    ),
                    witness: BTreeMap::new(),
                });
                return false;
            };
            let key = (m_smt.clone(), l_smt.clone(), o_smt.clone());
            if verified_ufnra_queries.insert(key) {
                let row_ok = discharge_online_softmax_ufnra(
                    &m_smt,
                    &l_smt,
                    &o_smt,
                    &format!("l_reg={l_reg}, o_reg={o_reg}, l_new={l_new_ast}, o_new={o_new_ast}"),
                    max_line,
                    ok_guards,
                    mode,
                    timeout_ms,
                    failures,
                    inconclusives,
                );
                if !row_ok {
                    all_ok = false;
                }
            }
        }
    }

    all_ok
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MmaScoreState {
    Raw,
    ScaledE,
    ScaledLog2E,
    SoftcapPreTanh,
    SoftcapPostTanh,
    SoftcappedE,
}

struct MmaRowLift {
    l_depends_on_row: bool,
    seen_qk_mma: bool,
    seen_pv_mma: bool,
    scale_and_base_ok: bool,
    m_new_ast: Option<TensorExpr>,
    l_new_ast: Option<TensorExpr>,
    o_new_asts: BTreeMap<String, TensorExpr>,
}

#[allow(clippy::too_many_arguments)]
fn lift_mma_row_recurrence(
    body_insts: &[&PtxInst],
    lowered: &LoweredKernel,
    v_name: &str,
    spec_scale: f32,
    score_softcap: Option<f64>,
    m_old_reg: &str,
    m_new_reg: &str,
    l_reg: &str,
    o_regs: &[String],
) -> MmaRowLift {
    let mut sym_regs: BTreeMap<String, TensorExpr> = BTreeMap::new();
    sym_regs.insert(
        m_old_reg.to_string(),
        TensorExpr::ScalarParam("m_old".to_string()),
    );
    sym_regs.insert(
        l_reg.to_string(),
        TensorExpr::ScalarParam("l_old".to_string()),
    );
    for o_r in o_regs {
        sym_regs.insert(o_r.clone(), TensorExpr::ScalarParam("o_old".to_string()));
    }

    let mut score_state: BTreeMap<String, MmaScoreState> = BTreeMap::new();
    let mut mul_log2e_regs: BTreeSet<String> = BTreeSet::new();
    let mut ex2_regs: BTreeSet<String> = BTreeSet::new();
    let mut packed_p_regs: BTreeMap<String, TensorExpr> = BTreeMap::new();
    let mut row_score_state: Option<MmaScoreState> = None;
    let mut alpha_used_log2e: Option<bool> = None;
    let mut prob_used_log2e: Option<bool> = None;
    let mut base_conflict = false;
    let mut seen_qk_mma = false;
    let mut seen_pv_mma = false;

    let is_row_m_new = |e: &TensorExpr| -> bool {
        matches!(
            e,
            TensorExpr::Binary {
                op: BinaryMathOp::Max,
                lhs,
                rhs,
            } if (matches!(lhs.as_ref(), TensorExpr::ScalarParam(s) if s == "m_old")
                && matches!(rhs.as_ref(), TensorExpr::ScalarParam(s) if s == "s"))
                || (matches!(rhs.as_ref(), TensorExpr::ScalarParam(s) if s == "m_old")
                    && matches!(lhs.as_ref(), TensorExpr::ScalarParam(s) if s == "s"))
        )
    };
    let is_row_prob_exp2 = |e: &TensorExpr| -> bool {
        matches!(
            e,
            TensorExpr::Unary {
                op: UnaryMathOp::Exp2,
                arg,
            } if matches!(
                arg.as_ref(),
                TensorExpr::Binary {
                    op: BinaryMathOp::Sub,
                    lhs,
                    rhs,
                } if matches!(lhs.as_ref(), TensorExpr::ScalarParam(s) if s == "s")
                    && is_row_m_new(rhs)
            )
        )
    };

    for inst in body_insts {
        let op = inst.opcode.as_str();
        if op == "mma" {
            if let (
                Some(Operand::Tuple(d_items)),
                Some(Operand::Tuple(a_items)),
                Some(Operand::Tuple(c_items)),
            ) = (
                inst.operands.first(),
                inst.operands.get(1),
                inst.operands.get(3),
            ) {
                let is_pv = a_items.iter().any(|a| {
                    matches!(a, Operand::Reg(r) if packed_p_regs.contains_key(r) || ex2_regs.contains(r))
                });
                if is_pv {
                    seen_pv_mma = true;
                    for (d_idx, (d_op, c_op)) in d_items.iter().zip(c_items).enumerate() {
                        if let Operand::Reg(dr) = d_op {
                            // For `m16n8k16`, `d[0..2]` multiply row-0 A-slots `{a[0], a[2]}` and
                            // `d[2..4]` multiply row-1 A-slots `{a[1], a[3]}`. Require genuine
                            // lifted `ex2(...)` provenance on BOTH row slots (zero fallback!).
                            let slot_indices: &[usize] = if a_items.len() >= 4 {
                                if d_idx < 2 { &[0, 2] } else { &[1, 3] }
                            } else {
                                &[0]
                            };
                            let mut slot_p: Option<TensorExpr> = None;
                            let mut slots_ok = true;
                            for &si in slot_indices {
                                let p_here = match a_items.get(si) {
                                    Some(Operand::Reg(ar)) => packed_p_regs
                                        .get(ar)
                                        .or_else(|| {
                                            ex2_regs
                                                .contains(ar)
                                                .then(|| sym_regs.get(ar))
                                                .flatten()
                                        })
                                        .cloned(),
                                    _ => None,
                                };
                                match (slot_p.as_ref(), p_here) {
                                    (None, Some(pe))
                                        if matches!(
                                            pe,
                                            TensorExpr::Unary {
                                                op: UnaryMathOp::Exp2,
                                                ..
                                            }
                                        ) =>
                                    {
                                        slot_p = Some(pe);
                                    }
                                    (Some(prev), Some(pe)) if *prev == pe => {}
                                    _ => {
                                        slots_ok = false;
                                        break;
                                    }
                                }
                            }
                            let c_e = eval_sym_op(c_op, &sym_regs);
                            if slots_ok && let Some(p_term) = slot_p {
                                let pv_add =
                                    expr_mul(p_term, TensorExpr::ScalarParam("v".to_string()));
                                sym_regs.insert(dr.clone(), expr_add(c_e, pv_add));
                            } else {
                                sym_regs.insert(
                                    dr.clone(),
                                    TensorExpr::Opaque(
                                        "PV MMA A-fragment missing verified lifted exp2 weights"
                                            .to_string(),
                                    ),
                                );
                            }
                            score_state.remove(dr);
                        }
                    }
                } else {
                    seen_qk_mma = true;
                    for d_op in d_items {
                        if let Operand::Reg(dr) = d_op {
                            sym_regs.insert(dr.clone(), TensorExpr::ScalarParam("s".to_string()));
                            score_state.insert(dr.clone(), MmaScoreState::Raw);
                        }
                    }
                }
            }
            continue;
        }

        if op == "mul"
            && inst.has_modifier("f32")
            && let (Some(Operand::Reg(d)), Some(a), Some(b)) = (
                inst.operands.first(),
                inst.operands.get(1),
                inst.operands.get(2),
            )
        {
            let ea = eval_sym_op(a, &sym_regs);
            let eb = eval_sym_op(b, &sym_regs);
            let handle_mul_const = |src_op: &Operand,
                                    src_e: &TensorExpr,
                                    c: f32,
                                    score_state: &mut BTreeMap<String, MmaScoreState>,
                                    mul_log2e_regs: &mut BTreeSet<String>,
                                    sym_regs: &mut BTreeMap<String, TensorExpr>|
             -> bool {
                // Case 1: `* LOG2_E` on `(m_old - m_new)` or `(s - m_new)` before `ex2`.
                if approx_f32(c, LOG2_E_F32)
                    && matches!(
                        src_e,
                        TensorExpr::Binary {
                            op: BinaryMathOp::Sub,
                            ..
                        }
                    )
                {
                    mul_log2e_regs.insert(d.clone());
                    score_state.remove(d);
                    sym_regs.insert(d.clone(), src_e.clone());
                    return true;
                }
                // Case 2: Score scaling / softcap transform on QK^T score registers.
                if let Operand::Reg(sr) = src_op
                    && let Some(&st_prev) = score_state.get(sr)
                {
                    let next_st = match st_prev {
                        MmaScoreState::Raw => {
                            if let Some(cap) = score_softcap {
                                let cap_f = cap as f32;
                                if approx_f32(c, spec_scale / cap_f) {
                                    Some(MmaScoreState::SoftcapPreTanh)
                                } else if approx_f32(c, spec_scale) {
                                    Some(MmaScoreState::ScaledE)
                                } else {
                                    None
                                }
                            } else if approx_f32(c, spec_scale * LOG2_E_F32) {
                                Some(MmaScoreState::ScaledLog2E)
                            } else if approx_f32(c, spec_scale) {
                                Some(MmaScoreState::ScaledE)
                            } else {
                                None
                            }
                        }
                        MmaScoreState::ScaledE => {
                            if let Some(cap) = score_softcap {
                                if approx_f32(c, 1.0 / (cap as f32)) {
                                    Some(MmaScoreState::SoftcapPreTanh)
                                } else {
                                    None
                                }
                            } else if approx_f32(c, LOG2_E_F32) {
                                Some(MmaScoreState::ScaledLog2E)
                            } else {
                                None
                            }
                        }
                        MmaScoreState::SoftcapPostTanh => score_softcap
                            .is_some_and(|cap| approx_f32(c, cap as f32))
                            .then_some(MmaScoreState::SoftcappedE),
                        _ => None,
                    };
                    if let Some(ns) = next_st {
                        score_state.insert(d.clone(), ns);
                        mul_log2e_regs.remove(d);
                        sym_regs.insert(d.clone(), src_e.clone());
                        return true;
                    }
                }
                false
            };

            if let Some(c) = expr_as_f32(&eb)
                && handle_mul_const(
                    a,
                    &ea,
                    c,
                    &mut score_state,
                    &mut mul_log2e_regs,
                    &mut sym_regs,
                )
            {
                continue;
            }
            if let Some(c) = expr_as_f32(&ea)
                && handle_mul_const(
                    b,
                    &eb,
                    c,
                    &mut score_state,
                    &mut mul_log2e_regs,
                    &mut sym_regs,
                )
            {
                continue;
            }
        }

        if op == "tanh"
            && let (Some(Operand::Reg(d)), Some(Operand::Reg(sr))) =
                (inst.operands.first(), inst.operands.get(1))
            && score_state.get(sr) == Some(&MmaScoreState::SoftcapPreTanh)
        {
            score_state.insert(d.clone(), MmaScoreState::SoftcapPostTanh);
            mul_log2e_regs.remove(d);
            sym_regs.insert(d.clone(), eval_sym_op(&Operand::Reg(sr.clone()), &sym_regs));
            continue;
        }

        if op == "selp"
            && let (Some(Operand::Reg(d)), Some(a), Some(b)) = (
                inst.operands.first(),
                inst.operands.get(1),
                inst.operands.get(2),
            )
        {
            let va = eval_sym_op(a, &sym_regs);
            let vb = eval_sym_op(b, &sym_regs);
            let is_neg_inf = |e: &TensorExpr| {
                expr_as_f32(e).is_some_and(|v| v == f32::NEG_INFINITY || v <= -1e10)
            };
            let preserved = if is_neg_inf(&va) {
                match b {
                    Operand::Reg(r) => score_state.get(r).copied(),
                    _ => None,
                }
            } else if is_neg_inf(&vb) {
                match a {
                    Operand::Reg(r) => score_state.get(r).copied(),
                    _ => None,
                }
            } else {
                None
            };
            eval_loop_body_sym(inst, &mut sym_regs, lowered, v_name);
            mul_log2e_regs.remove(d);
            if let Some(ps) = preserved {
                score_state.insert(d.clone(), ps);
            } else {
                score_state.remove(d);
            }
            continue;
        }

        if op == "shfl"
            && let (Some(dst_op), Some(Operand::Reg(sr))) =
                (inst.operands.first(), inst.operands.get(1))
        {
            let st_src = score_state.get(sr).copied();
            eval_loop_body_sym(inst, &mut sym_regs, lowered, v_name);
            if let Operand::Reg(d) | Operand::DualReg(d, _) = dst_op {
                mul_log2e_regs.remove(d);
                if let Some(ps) = st_src {
                    score_state.insert(d.clone(), ps);
                } else {
                    score_state.remove(d);
                }
            }
            continue;
        }

        if op == "max"
            && inst.has_modifier("f32")
            && let (Some(Operand::Reg(d)), Some(a), Some(b)) = (
                inst.operands.first(),
                inst.operands.get(1),
                inst.operands.get(2),
            )
        {
            let ea = eval_sym_op(a, &sym_regs);
            let eb = eval_sym_op(b, &sym_regs);
            if d == m_new_reg {
                if let Operand::Reg(rb) = b
                    && matches!(&ea, TensorExpr::ScalarParam(s) if s == "m_old")
                {
                    row_score_state = score_state.get(rb).copied();
                } else if let Operand::Reg(ra) = a
                    && matches!(&eb, TensorExpr::ScalarParam(s) if s == "m_old")
                {
                    row_score_state = score_state.get(ra).copied();
                }
            }
            if ea == eb {
                let st_a = match a {
                    Operand::Reg(r) => score_state.get(r).copied(),
                    _ => None,
                };
                let st_b = match b {
                    Operand::Reg(r) => score_state.get(r).copied(),
                    _ => None,
                };
                if st_a.is_some() && st_a == st_b {
                    if let Some(ps) = st_a {
                        score_state.insert(d.clone(), ps);
                    }
                } else {
                    score_state.remove(d);
                }
                mul_log2e_regs.remove(d);
                sym_regs.insert(d.clone(), ea);
                continue;
            }
        }

        if op == "add"
            && inst.has_modifier("f32")
            && let (Some(Operand::Reg(d)), Some(a), Some(b)) = (
                inst.operands.first(),
                inst.operands.get(1),
                inst.operands.get(2),
            )
        {
            let ea = eval_sym_op(a, &sym_regs);
            let eb = eval_sym_op(b, &sym_regs);
            if ea == eb
                && matches!(
                    &ea,
                    TensorExpr::Unary {
                        op: UnaryMathOp::Exp2,
                        ..
                    }
                )
            {
                mul_log2e_regs.remove(d);
                score_state.remove(d);
                sym_regs.insert(d.clone(), ea);
                continue;
            }
        }

        if op == "cvt"
            && inst.operands.len() >= 3
            && (inst.has_modifier("bf16x2") || inst.has_modifier("f16x2"))
            && let (Some(Operand::Reg(d)), Some(a), Some(b)) = (
                inst.operands.first(),
                inst.operands.get(1),
                inst.operands.get(2),
            )
        {
            let ea = eval_sym_op(a, &sym_regs);
            let eb = eval_sym_op(b, &sym_regs);
            mul_log2e_regs.remove(d);
            score_state.remove(d);
            if matches!(
                ea,
                TensorExpr::Unary {
                    op: UnaryMathOp::Exp2,
                    ..
                }
            ) && ea == eb
            {
                packed_p_regs.insert(d.clone(), ea.clone());
                sym_regs.insert(d.clone(), ea);
            } else {
                packed_p_regs.remove(d);
                sym_regs.insert(
                    d.clone(),
                    TensorExpr::Opaque(
                        "packed cvt operands do not match uniform exp2 weights".to_string(),
                    ),
                );
            }
            continue;
        }

        if op == "ex2"
            && let (Some(Operand::Reg(d)), Some(Operand::Reg(src_r))) =
                (inst.operands.first(), inst.operands.get(1))
        {
            let used_log2e = mul_log2e_regs.contains(src_r);
            if let Some(TensorExpr::Binary {
                op: BinaryMathOp::Sub,
                lhs,
                rhs,
            }) = sym_regs.get(src_r)
                && is_row_m_new(rhs)
            {
                if matches!(lhs.as_ref(), TensorExpr::ScalarParam(s) if s == "m_old") {
                    if alpha_used_log2e.is_some_and(|prev| prev != used_log2e) {
                        base_conflict = true;
                    }
                    alpha_used_log2e = Some(used_log2e);
                } else if matches!(lhs.as_ref(), TensorExpr::ScalarParam(s) if s == "s") {
                    if prob_used_log2e.is_some_and(|prev| prev != used_log2e) {
                        base_conflict = true;
                    }
                    prob_used_log2e = Some(used_log2e);
                }
            }
            eval_loop_body_sym(inst, &mut sym_regs, lowered, v_name);
            mul_log2e_regs.remove(d);
            score_state.remove(d);
            ex2_regs.insert(d.clone());
            continue;
        }

        if let Some(Operand::Reg(d)) = inst.operands.first() {
            mul_log2e_regs.remove(d);
            score_state.remove(d);
            packed_p_regs.remove(d);
        }
        eval_loop_body_sym(inst, &mut sym_regs, lowered, v_name);
    }

    let l_new_ast = sym_regs.get(l_reg).cloned();
    let l_depends_on_row = l_new_ast.as_ref().is_some_and(|e| {
        fn has_row_prob(e: &TensorExpr, check: &impl Fn(&TensorExpr) -> bool) -> bool {
            if check(e) {
                return true;
            }
            match e {
                TensorExpr::Unary { arg, .. } => has_row_prob(arg, check),
                TensorExpr::Binary { lhs, rhs, .. } => {
                    has_row_prob(lhs, check) || has_row_prob(rhs, check)
                }
                TensorExpr::Fma { a, b, c } => {
                    has_row_prob(a, check) || has_row_prob(b, check) || has_row_prob(c, check)
                }
                _ => false,
            }
        }
        has_row_prob(e, &is_row_prob_exp2)
    });

    let scale_and_base_ok = !base_conflict
        && match (row_score_state, alpha_used_log2e, prob_used_log2e) {
            (Some(MmaScoreState::ScaledLog2E), Some(false), Some(false)) => score_softcap.is_none(),
            (Some(MmaScoreState::ScaledE), Some(true), Some(true)) => score_softcap.is_none(),
            (Some(MmaScoreState::SoftcappedE), Some(true), Some(true)) => score_softcap.is_some(),
            _ => false,
        };

    let mut o_new_asts = BTreeMap::new();
    for o_r in o_regs {
        if let Some(ast) = sym_regs.get(o_r) {
            o_new_asts.insert(o_r.clone(), ast.clone());
        }
    }

    MmaRowLift {
        l_depends_on_row,
        seen_qk_mma,
        seen_pv_mma,
        scale_and_base_ok,
        m_new_ast: sym_regs.get(m_new_reg).cloned(),
        l_new_ast,
        o_new_asts,
    }
}

#[allow(clippy::too_many_arguments)]
fn discharge_online_softmax_ufnra(
    m_smt: &str,
    l_smt: &str,
    o_smt: &str,
    desc: &str,
    line: u32,
    ok_guards: bool,
    mode: SolverMode,
    timeout_ms: u64,
    failures: &mut Vec<FailureDiagnostic>,
    inconclusives: &mut Vec<FailureDiagnostic>,
) -> bool {
    let smt_script = format!(
        r#"(set-logic QF_UFNRA)
(declare-fun exp_v (Real) Real)
(declare-const m_old Real)
(declare-const s Real)
(declare-const l_old Real)
(declare-const o_old Real)
(declare-const v Real)
(declare-const s_sum_old Real)
(declare-const n_sum_old Real)
(define-fun m_new () Real {m_smt})
(assert (> (exp_v m_old) 0.0))
(assert (> (exp_v s) 0.0))
(assert (> (exp_v m_new) 0.0))
(assert (= (* (exp_v (- m_old m_new)) (exp_v m_new)) (exp_v m_old)))
(assert (= (* (exp_v (- s m_new)) (exp_v m_new)) (exp_v s)))
(assert (= (* l_old (exp_v m_old)) s_sum_old))
(assert (= (* o_old (exp_v m_old)) n_sum_old))
(assert (or
    (not (= (* {l_smt} (exp_v m_new)) (+ s_sum_old (exp_v s))))
    (not (= (* {o_smt} (exp_v m_new)) (+ n_sum_old (* (exp_v s) v))))))
(check-sat)
"#
    );

    match check_raw_smt2(&smt_script, mode, timeout_ms) {
        SmtResult::Proved => ok_guards,
        SmtResult::Refuted { solver, .. } => {
            failures.push(FailureDiagnostic {
                domain: Domain::Functional,
                code: "OnlineSoftmaxRescaleViolation".to_string(),
                line,
                message: format!(
                    "lifted online-softmax recurrence failed QF_UFNRA proof in {solver} ({desc})"
                ),
                witness: BTreeMap::new(),
            });
            false
        }
        SmtResult::Disagreement { z3, cvc5 } => {
            inconclusives.push(FailureDiagnostic {
                domain: Domain::Functional,
                code: "SolverDisagreement".to_string(),
                line,
                message: format!("online-softmax QF_UFNRA disagreed (z3={z3}, cvc5={cvc5})"),
                witness: BTreeMap::new(),
            });
            false
        }
        SmtResult::Unknown { reason } => {
            inconclusives.push(FailureDiagnostic {
                domain: Domain::Functional,
                code: "OnlineSoftmaxInconclusive".to_string(),
                line,
                message: format!("online-softmax QF_UFNRA check inconclusive: {reason}"),
                witness: BTreeMap::new(),
            });
            false
        }
    }
}

fn find_post_loop_o_div_l(
    post_insts: &[&PtxInst],
    lowered: &LoweredKernel,
    out_name: &str,
) -> Option<(String, String, u32)> {
    find_all_post_loop_o_div_l(post_insts, lowered, out_name)
        .into_iter()
        .next()
}

fn find_all_post_loop_o_div_l(
    post_insts: &[&PtxInst],
    lowered: &LoweredKernel,
    out_name: &str,
) -> Vec<(String, String, u32)> {
    let mut rcp_of: BTreeMap<String, String> = BTreeMap::new();
    let mut shfl_origin: BTreeMap<String, String> = BTreeMap::new();
    let mut div_pair: BTreeMap<String, (String, String)> = BTreeMap::new();
    let mut results = Vec::new();

    let resolve_den = |r: &str, shfl: &BTreeMap<String, String>| -> String {
        shfl.get(r).cloned().unwrap_or_else(|| r.to_string())
    };

    for inst in post_insts {
        match inst.opcode.as_str() {
            "shfl" => {
                if let (Some(dst_op), Some(Operand::Reg(src))) =
                    (inst.operands.first(), inst.operands.get(1))
                {
                    let root = resolve_den(src, &shfl_origin);
                    match dst_op {
                        Operand::Reg(d) | Operand::DualReg(d, _) => {
                            shfl_origin.insert(d.clone(), root);
                        }
                        _ => {}
                    }
                }
            }
            "add" => {
                if let (Some(Operand::Reg(d)), Some(Operand::Reg(a)), Some(Operand::Reg(b))) = (
                    inst.operands.first(),
                    inst.operands.get(1),
                    inst.operands.get(2),
                ) && (shfl_origin.contains_key(a) || shfl_origin.contains_key(b))
                {
                    let root = shfl_origin
                        .get(a)
                        .or_else(|| shfl_origin.get(b))
                        .cloned()
                        .unwrap_or_else(|| a.clone());
                    shfl_origin.insert(d.clone(), root);
                }
            }
            "rcp" => {
                if let (Some(Operand::Reg(d)), Some(Operand::Reg(s))) =
                    (inst.operands.first(), inst.operands.get(1))
                {
                    rcp_of.insert(d.clone(), resolve_den(s, &shfl_origin));
                }
            }
            "div" => {
                if let (Some(Operand::Reg(d)), Some(Operand::Reg(n)), Some(Operand::Reg(den))) = (
                    inst.operands.first(),
                    inst.operands.get(1),
                    inst.operands.get(2),
                ) {
                    div_pair.insert(d.clone(), (n.clone(), resolve_den(den, &shfl_origin)));
                }
            }
            "mul" => {
                if let (Some(Operand::Reg(d)), Some(Operand::Reg(a)), Some(Operand::Reg(b))) = (
                    inst.operands.first(),
                    inst.operands.get(1),
                    inst.operands.get(2),
                ) {
                    if let Some(den) = rcp_of.get(b) {
                        div_pair.insert(d.clone(), (a.clone(), den.clone()));
                    } else if let Some(den) = rcp_of.get(a) {
                        div_pair.insert(d.clone(), (b.clone(), den.clone()));
                    }
                }
            }
            "cvt" | "mov" => {
                if inst.operands.len() >= 3
                    && (inst.has_modifier("bf16x2") || inst.has_modifier("f16x2"))
                    && let (Some(Operand::Reg(d)), Some(Operand::Reg(hi)), Some(Operand::Reg(lo))) = (
                        inst.operands.first(),
                        inst.operands.get(1),
                        inst.operands.get(2),
                    )
                    && let Some(p) = div_pair.get(lo).or_else(|| div_pair.get(hi)).cloned()
                {
                    div_pair.insert(d.clone(), p);
                } else if let (Some(Operand::Reg(d)), Some(Operand::Reg(s))) =
                    (inst.operands.first(), inst.operands.get(1))
                    && let Some(p) = div_pair.get(s).cloned()
                {
                    div_pair.insert(d.clone(), p);
                }
            }
            "st" => {
                if let Some(site) = lowered.sites.global_sites.get(&inst.site_id)
                    && site.is_store
                    && site.buf_name == out_name
                    && let Some(Operand::Reg(val_r)) = inst.operands.get(1)
                    && let Some((o_r, l_r)) = div_pair.get(val_r)
                {
                    results.push((
                        o_r.clone(),
                        l_r.clone(),
                        lowered.origins.source_line(inst.site_id),
                    ));
                }
            }
            _ => {}
        }
    }
    results
}

fn verify_post_loop_lse(
    post_insts: &[&PtxInst],
    lowered: &LoweredKernel,
    lse_name: &str,
    m_old_reg: &str,
    m_new_reg: &str,
    l_reg: &str,
) -> bool {
    let mut regs: BTreeMap<String, TensorExpr> = BTreeMap::new();
    regs.insert(
        m_old_reg.to_string(),
        TensorExpr::ScalarParam("m_final".to_string()),
    );
    regs.insert(
        m_new_reg.to_string(),
        TensorExpr::ScalarParam("m_final".to_string()),
    );
    regs.insert(
        l_reg.to_string(),
        TensorExpr::ScalarParam("l_final".to_string()),
    );

    for inst in post_insts {
        match inst.opcode.as_str() {
            "lg2" => {
                if let (Some(Operand::Reg(d)), Some(s)) =
                    (inst.operands.first(), inst.operands.get(1))
                {
                    regs.insert(
                        d.clone(),
                        expr_unary(UnaryMathOp::Log2, eval_sym_op(s, &regs)),
                    );
                }
            }
            "st" => {
                if let Some(site) = lowered.sites.global_sites.get(&inst.site_id)
                    && site.is_store
                    && site.buf_name == lse_name
                    && let Some(val_op) = inst.operands.get(1)
                {
                    let e = eval_sym_op(val_op, &regs);
                    if is_valid_lse_expr(&e) {
                        return true;
                    }
                }
            }
            _ => eval_loop_body_sym(inst, &mut regs, lowered, ""),
        }
    }
    false
}

fn is_valid_lse_expr(e: &TensorExpr) -> bool {
    // Must combine `m_final` and `Log2(l_final)` (optionally scaled by `ln(2)`).
    fn scan(e: &TensorExpr, has_m: &mut bool, has_log_l: &mut bool, has_ln2: &mut bool) {
        match e {
            TensorExpr::ScalarParam(s) if s == "m_final" => *has_m = true,
            TensorExpr::Const(sc) if approx_f32(f32::from_bits(sc.f32_bits), LN_2_F32) => {
                *has_ln2 = true;
            }
            TensorExpr::Unary {
                op: UnaryMathOp::Log2 | UnaryMathOp::Log,
                arg,
            } => {
                if matches!(arg.as_ref(), TensorExpr::ScalarParam(s) if s == "l_final") {
                    *has_log_l = true;
                }
            }
            TensorExpr::Binary { lhs, rhs, .. } => {
                scan(lhs, has_m, has_log_l, has_ln2);
                scan(rhs, has_m, has_log_l, has_ln2);
            }
            TensorExpr::Fma { a, b, c } => {
                scan(a, has_m, has_log_l, has_ln2);
                scan(b, has_m, has_log_l, has_ln2);
                scan(c, has_m, has_log_l, has_ln2);
            }
            TensorExpr::Unary { arg, .. } => scan(arg, has_m, has_log_l, has_ln2),
            _ => {}
        }
    }
    let (mut has_m, mut has_log_l, mut has_ln2) = (false, false, false);
    scan(e, &mut has_m, &mut has_log_l, &mut has_ln2);
    let _ = has_ln2;
    has_m && has_log_l
}

fn check_live_causal_guard(
    hdr: &LoopHeaderMeta,
    body_insts: &[&PtxInst],
    score_reg: Option<&str>,
    lowered: &LoweredKernel,
) -> bool {
    let q_vars: BTreeSet<u32> = ["ctaid.x", "ctaid.y", "warpid", "lane_group"]
        .into_iter()
        .filter_map(|n| lowered.var_table.id_of(n))
        .collect();
    // 1. Check loop header continuation condition `kv <= q_pos` or `kv < q_pos + C`.
    if let Some(cond) = &hdr.cond {
        for (_, _, iv_id) in hdr.induction_vars.values() {
            let lhs_iv = cond.lhs.constant == 0
                && cond.lhs.terms.len() == 1
                && cond.lhs.terms[0].var_id == *iv_id
                && cond.lhs.terms[0].coeff == 1;
            let rhs_uses_q = cond
                .rhs
                .terms
                .iter()
                .any(|t| q_vars.contains(&t.var_id) && t.coeff > 0);
            if lhs_iv && rhs_uses_q && matches!(cond.op, CmpOp::Le | CmpOp::Lt) {
                return true;
            }
        }
    }
    // 2. Check live `selp` masking a score register to `-Inf` / `<= -1e10` under a verified `setp` predicate.
    for inst in body_insts {
        if inst.opcode == "selp"
            && score_reg
                .is_none_or(|sr| matches!(inst.operands.first(), Some(Operand::Reg(d)) if d == sr))
            && let Some(Operand::Reg(pred_reg)) = inst.operands.get(3)
        {
            let has_neg_inf = inst.operands.get(1..=2).is_some_and(|pair| {
                pair.iter().any(|o| match o {
                    Operand::ImmF32Bits(b) => {
                        let v = f32::from_bits(*b);
                        v == f32::NEG_INFINITY || v <= -1e10
                    }
                    _ => false,
                })
            });
            if has_neg_inf
                && body_insts.iter().any(|si| {
                    si.opcode == "setp"
                        && matches!(si.operands.first(), Some(Operand::Reg(p)) if p == pred_reg)
                        && lowered.sites.setp_cmps.contains_key(&si.site_id)
                })
            {
                return true;
            }
        }
    }
    false
}

fn check_live_swa_guard(
    hdr: &LoopHeaderMeta,
    body_insts: &[&PtxInst],
    score_reg: Option<&str>,
    win: u32,
    lowered: &LoweredKernel,
) -> bool {
    let w64 = i64::from(win);
    let q_vars: BTreeSet<u32> = ["ctaid.x", "ctaid.y", "warpid", "lane_group"]
        .into_iter()
        .filter_map(|n| lowered.var_table.id_of(n))
        .collect();
    for (init_e, _, _) in hdr.induction_vars.values() {
        let effective_init = if init_e.constant == 0
            && init_e.terms.len() == 1
            && init_e.terms[0].coeff == 1
            && let Some(raw) = lowered.sites.clamp_raw_lower.get(&init_e.terms[0].var_id)
        {
            raw
        } else {
            init_e
        };
        if effective_init
            .terms
            .iter()
            .any(|t| q_vars.contains(&t.var_id))
            && (effective_init.constant == -(w64 - 1) || effective_init.constant == -w64)
        {
            return true;
        }
    }
    for inst in body_insts {
        if inst.opcode == "selp"
            && score_reg
                .is_none_or(|sr| matches!(inst.operands.first(), Some(Operand::Reg(d)) if d == sr))
            && let Some(Operand::Reg(pred_reg)) = inst.operands.get(3)
        {
            let has_neg_inf = inst.operands.get(1..=2).is_some_and(|pair| {
                pair.iter().any(|o| match o {
                    Operand::ImmF32Bits(b) => {
                        let v = f32::from_bits(*b);
                        v == f32::NEG_INFINITY || v <= -1e10
                    }
                    _ => false,
                })
            });
            if has_neg_inf {
                for si in body_insts {
                    if si.opcode == "setp"
                        && matches!(si.operands.first(), Some(Operand::Reg(p)) if p == pred_reg)
                        && let Some(cmp) = lowered.sites.setp_cmps.get(&si.site_id)
                    {
                        let diff =
                            IdxExpr::from_linear(&cmp.lhs).sub(&IdxExpr::from_linear(&cmp.rhs));
                        if diff.constant.abs() == w64 || diff.constant.abs() == w64 - 1 {
                            return true;
                        }
                    }
                }
            }
        }
    }
    false
}

fn eval_sym_op(op: &Operand, regs: &BTreeMap<String, TensorExpr>) -> TensorExpr {
    match op {
        Operand::Reg(r) => regs
            .get(r)
            .cloned()
            .unwrap_or_else(|| TensorExpr::Opaque(format!("uninit `{r}`"))),
        Operand::ImmF32Bits(b) => TensorExpr::Const(ScalarConst::from_f32(f32::from_bits(*b))),
        Operand::ImmF64Bits(b) => TensorExpr::Const(ScalarConst::from_f64(f64::from_bits(*b))),
        Operand::ImmInt(v) => TensorExpr::Const(ScalarConst::from_int(*v)),
        _ => TensorExpr::Opaque("non-scalar".to_string()),
    }
}

fn eval_loop_body_sym(
    inst: &PtxInst,
    regs: &mut BTreeMap<String, TensorExpr>,
    lowered: &LoweredKernel,
    v_name: &str,
) {
    let op = inst.opcode.as_str();
    match op {
        "ld" => {
            if let (Some(Operand::Reg(dst)), Some(site)) = (
                inst.operands.first(),
                lowered.sites.global_sites.get(&inst.site_id),
            ) {
                let expr = if !v_name.is_empty() && site.buf_name == v_name {
                    TensorExpr::ScalarParam("v".to_string())
                } else {
                    TensorExpr::Load {
                        buf: site.buf_name.clone(),
                        coords: site.coords.iter().map(IdxExpr::from_linear).collect(),
                    }
                };
                regs.insert(dst.clone(), expr);
            }
        }
        "mov" | "cvt" => {
            if let (Some(Operand::Reg(d)), Some(s)) = (inst.operands.first(), inst.operands.get(1))
            {
                regs.insert(d.clone(), eval_sym_op(s, regs));
            }
        }
        "add" => {
            if let (Some(Operand::Reg(d)), Some(a), Some(b)) = (
                inst.operands.first(),
                inst.operands.get(1),
                inst.operands.get(2),
            ) {
                regs.insert(
                    d.clone(),
                    expr_add(eval_sym_op(a, regs), eval_sym_op(b, regs)),
                );
            }
        }
        "sub" => {
            if let (Some(Operand::Reg(d)), Some(a), Some(b)) = (
                inst.operands.first(),
                inst.operands.get(1),
                inst.operands.get(2),
            ) {
                regs.insert(
                    d.clone(),
                    expr_sub(eval_sym_op(a, regs), eval_sym_op(b, regs)),
                );
            }
        }
        "mul" => {
            if let (Some(Operand::Reg(d)), Some(a), Some(b)) = (
                inst.operands.first(),
                inst.operands.get(1),
                inst.operands.get(2),
            ) {
                regs.insert(
                    d.clone(),
                    expr_mul(eval_sym_op(a, regs), eval_sym_op(b, regs)),
                );
            }
        }
        "div" => {
            if let (Some(Operand::Reg(d)), Some(a), Some(b)) = (
                inst.operands.first(),
                inst.operands.get(1),
                inst.operands.get(2),
            ) {
                regs.insert(
                    d.clone(),
                    expr_div(eval_sym_op(a, regs), eval_sym_op(b, regs)),
                );
            }
        }
        "fma" | "mad" => {
            if let (Some(Operand::Reg(d)), Some(a), Some(b), Some(c)) = (
                inst.operands.first(),
                inst.operands.get(1),
                inst.operands.get(2),
                inst.operands.get(3),
            ) {
                regs.insert(
                    d.clone(),
                    expr_add(
                        expr_mul(eval_sym_op(a, regs), eval_sym_op(b, regs)),
                        eval_sym_op(c, regs),
                    ),
                );
            }
        }
        "max" => {
            if let (Some(Operand::Reg(d)), Some(a), Some(b)) = (
                inst.operands.first(),
                inst.operands.get(1),
                inst.operands.get(2),
            ) {
                regs.insert(
                    d.clone(),
                    expr_binary(
                        BinaryMathOp::Max,
                        eval_sym_op(a, regs),
                        eval_sym_op(b, regs),
                    ),
                );
            }
        }
        "ex2" => {
            if let (Some(Operand::Reg(d)), Some(a)) = (inst.operands.first(), inst.operands.get(1))
            {
                regs.insert(
                    d.clone(),
                    expr_unary(UnaryMathOp::Exp2, eval_sym_op(a, regs)),
                );
            }
        }
        "tanh" => {
            if let (Some(Operand::Reg(d)), Some(a)) = (inst.operands.first(), inst.operands.get(1))
            {
                regs.insert(
                    d.clone(),
                    expr_unary(UnaryMathOp::Tanh, eval_sym_op(a, regs)),
                );
            }
        }
        "neg" => {
            if let (Some(Operand::Reg(d)), Some(a)) = (inst.operands.first(), inst.operands.get(1))
            {
                regs.insert(d.clone(), expr_neg(eval_sym_op(a, regs)));
            }
        }
        "selp" => {
            if let (Some(Operand::Reg(d)), Some(a), Some(b)) = (
                inst.operands.first(),
                inst.operands.get(1),
                inst.operands.get(2),
            ) {
                let va = eval_sym_op(a, regs);
                let vb = eval_sym_op(b, regs);
                let is_neg_inf = |e: &TensorExpr| {
                    expr_as_f32(e).is_some_and(|v| v == f32::NEG_INFINITY || v <= -1e10)
                };
                if is_neg_inf(&va) {
                    regs.insert(d.clone(), vb);
                } else if is_neg_inf(&vb) {
                    regs.insert(d.clone(), va);
                } else {
                    regs.insert(
                        d.clone(),
                        TensorExpr::Opaque("non-mask selp in softmax loop".to_string()),
                    );
                }
            }
        }
        "shfl" => {
            if let (Some(dst_op), Some(src_op)) = (inst.operands.first(), inst.operands.get(1)) {
                let v = eval_sym_op(src_op, regs);
                match dst_op {
                    Operand::Reg(d) | Operand::DualReg(d, _) => {
                        regs.insert(d.clone(), v);
                    }
                    _ => {}
                }
            }
        }
        _ => {}
    }
}

fn expr_has_softcap(e: &TensorExpr, cap: f32) -> bool {
    match e {
        TensorExpr::Binary {
            op: BinaryMathOp::Mul,
            lhs,
            rhs,
        } => {
            (expr_as_f32(lhs).is_some_and(|c| approx_f32(c, cap))
                && matches!(
                    rhs.as_ref(),
                    TensorExpr::Unary {
                        op: UnaryMathOp::Tanh,
                        ..
                    }
                ))
                || (expr_as_f32(rhs).is_some_and(|c| approx_f32(c, cap))
                    && matches!(
                        lhs.as_ref(),
                        TensorExpr::Unary {
                            op: UnaryMathOp::Tanh,
                            ..
                        }
                    ))
                || expr_has_softcap(lhs, cap)
                || expr_has_softcap(rhs, cap)
        }
        TensorExpr::Unary { arg, .. } => expr_has_softcap(arg, cap),
        TensorExpr::Binary { lhs, rhs, .. } => {
            expr_has_softcap(lhs, cap) || expr_has_softcap(rhs, cap)
        }
        _ => false,
    }
}

fn extract_inner_tanh_scale(e: &TensorExpr) -> Option<f32> {
    match e {
        TensorExpr::Unary {
            op: UnaryMathOp::Tanh,
            arg,
        } => extract_mul_scale(arg),
        TensorExpr::Binary { lhs, rhs, .. } => {
            extract_inner_tanh_scale(lhs).or_else(|| extract_inner_tanh_scale(rhs))
        }
        TensorExpr::Unary { arg, .. } => extract_inner_tanh_scale(arg),
        _ => None,
    }
}

fn extract_mul_scale(e: &TensorExpr) -> Option<f32> {
    match e {
        TensorExpr::Binary {
            op: BinaryMathOp::Mul,
            lhs,
            rhs,
        } => {
            if let Some(c) = expr_as_f32(lhs) {
                Some(c * extract_mul_scale(rhs).unwrap_or(1.0))
            } else if let Some(c) = expr_as_f32(rhs) {
                Some(c * extract_mul_scale(lhs).unwrap_or(1.0))
            } else {
                extract_mul_scale(lhs).or_else(|| extract_mul_scale(rhs))
            }
        }
        TensorExpr::Binary {
            op: BinaryMathOp::Add,
            lhs,
            rhs,
        } => extract_mul_scale(lhs).or_else(|| extract_mul_scale(rhs)),
        _ => None,
    }
}

fn expr_to_ufnra_smt(e: &TensorExpr) -> Option<String> {
    match e {
        TensorExpr::ScalarParam(s) => Some(s.clone()),
        TensorExpr::Const(sc) => {
            let v = f32::from_bits(sc.f32_bits);
            if !v.is_finite() {
                return None;
            }
            if v < 0.0 {
                Some(format!("(- {:.8})", -v))
            } else {
                Some(format!("{v:.8}"))
            }
        }
        TensorExpr::Unary {
            op: UnaryMathOp::Exp | UnaryMathOp::Exp2,
            arg,
        } => Some(format!("(exp_v {})", expr_to_ufnra_smt(arg)?)),
        TensorExpr::Unary {
            op: UnaryMathOp::Neg,
            arg,
        } => Some(format!("(- {})", expr_to_ufnra_smt(arg)?)),
        TensorExpr::Binary {
            op: BinaryMathOp::Add,
            lhs,
            rhs,
        } => Some(format!(
            "(+ {} {})",
            expr_to_ufnra_smt(lhs)?,
            expr_to_ufnra_smt(rhs)?
        )),
        TensorExpr::Binary {
            op: BinaryMathOp::Sub,
            lhs,
            rhs,
        } => Some(format!(
            "(- {} {})",
            expr_to_ufnra_smt(lhs)?,
            expr_to_ufnra_smt(rhs)?
        )),
        TensorExpr::Binary {
            op: BinaryMathOp::Mul,
            lhs,
            rhs,
        } => Some(format!(
            "(* {} {})",
            expr_to_ufnra_smt(lhs)?,
            expr_to_ufnra_smt(rhs)?
        )),
        TensorExpr::Binary {
            op: BinaryMathOp::Max,
            lhs,
            rhs,
        } => {
            let sa = expr_to_ufnra_smt(lhs)?;
            let sb = expr_to_ufnra_smt(rhs)?;
            Some(format!("(ite (>= {sa} {sb}) {sa} {sb})"))
        }
        _ => None,
    }
}
