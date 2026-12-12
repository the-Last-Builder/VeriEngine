//! Online-softmax and sliding-window attention functional verification (`QF_UFNRA` recurrence
//! proof in `Z3 ∧ CVC5` + live causal/SWA guard extraction + loop-body symbolic evaluator).

use super::algebra::{
    AlgExpr, BinOp, LOG2_E, LinKey, UnOp, approx_f32, mk_add, mk_max, mk_mul, mk_sub,
};
use crate::ptx::ast::{Operand, PtxInst};
use crate::ptx::cfg::{CanonicalLoopShape, Cfg};
use crate::ptx::lower::{LoopHeaderMeta, LoweredKernel};
use crate::smt::{SmtResult, SolverMode, check_raw_smt2};
use crate::verify::{Domain, FailureDiagnostic};
use std::collections::{BTreeMap, BTreeSet};
use verikernel_core::ir::CmpOp;

#[allow(clippy::too_many_arguments)]
pub(super) fn verify_attention_lifted_qf_ufnra(
    cfg: &Cfg,
    lowered: &LoweredKernel,
    out_name: &str,
    q_name: &str,
    k_name: &str,
    v_name: &str,
    spec_scale: f32,
    causal: bool,
    swa_window: Option<u32>,
    mode: SolverMode,
    timeout_ms: u64,
    failures: &mut Vec<FailureDiagnostic>,
    inconclusives: &mut Vec<FailureDiagnostic>,
) -> bool {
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

    // Collect loop-body instructions in deterministic block order.
    // For bottom-tested `do-while` loops without a pure header exit, the header block IS part of the body.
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

    // 2. Identify the post-loop `out = o_reg / l_reg` (or `o_reg * rcp(l_reg)`) flowing to `st.global [out]`.
    let mut post_insts: Vec<&PtxInst> = Vec::new();
    for (b_idx, bb) in cfg.blocks.iter().enumerate() {
        if !loop_nodes.contains(&b_idx) {
            post_insts.extend(bb.insts(&lowered.entry));
        }
    }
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

    // 4. Verify LIVE causal & SWA bounds from `LoopHeaderMeta` (loop init/cond) OR live `selp` on `score_reg`.
    let mut ok_guards = true;
    if causal && !check_live_causal_guard(hdr_meta, &body_insts, &score_reg, lowered) {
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
    if let Some(win) = swa_window
        && !check_live_swa_guard(hdr_meta, &body_insts, &score_reg, win, lowered)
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

    // 5. Lift the ACTUAL K/V loop body SSA expressions (seeding pre-loop `q` loads plus
    //    `m_old`, `l_old`, `o_old`, `s`, `v`) and verify score uses `(q, k)` with exact `spec_scale * LOG2_E`.
    let mut sym_regs: BTreeMap<String, AlgExpr> = BTreeMap::new();
    for (b_idx, bb) in cfg.blocks.iter().enumerate() {
        if !loop_nodes.contains(&b_idx) && b_idx < hdr_meta.header_bb {
            for inst in bb.insts(&lowered.entry) {
                eval_loop_body_sym(inst, &mut sym_regs, lowered, v_name);
            }
        }
    }
    sym_regs.insert(m_old_reg.clone(), AlgExpr::SymLeaf("m_old".to_string()));
    sym_regs.insert(l_reg.clone(), AlgExpr::SymLeaf("l_old".to_string()));
    sym_regs.insert(o_reg.clone(), AlgExpr::SymLeaf("o_old".to_string()));

    let mut score_expr_before_max: Option<AlgExpr> = None;
    let mut ex2_arg_scale: f32 = 1.0;

    for inst in &body_insts {
        // Before `max.f32`, capture the actual expression computed into `score_reg`, then bind
        // `score_reg` to symbolic leaf `s` for clean `QF_UFNRA` recurrence lifting.
        if inst.site_id == max_site_id {
            score_expr_before_max = sym_regs.get(&score_reg).cloned();
            sym_regs.insert(score_reg.clone(), AlgExpr::SymLeaf("s".to_string()));
        }

        // Capture `* log2(e)` factor if applied inside `ex2` path (vs pre-scaled FA2 `score * (scale * log2(e))`).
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
            if let Some(c) = eb.as_f32()
                && approx_f32(c, LOG2_E)
                && matches!(&ea, AlgExpr::Binary(BinOp::Sub, _, _))
            {
                ex2_arg_scale = LOG2_E;
                sym_regs.insert(d.clone(), ea);
                continue;
            }
            if let Some(c) = ea.as_f32()
                && approx_f32(c, LOG2_E)
                && matches!(&eb, AlgExpr::Binary(BinOp::Sub, _, _))
            {
                ex2_arg_scale = LOG2_E;
                sym_regs.insert(d.clone(), eb);
                continue;
            }
        }

        eval_loop_body_sym(inst, &mut sym_regs, lowered, v_name);
    }

    // Verify `score_reg` actually derives from `q` and `k` AND effective exponential scaling matches `spec_scale * LOG2_E`.
    let score_ok = score_expr_before_max.as_ref().is_some_and(|se| {
        let mut bufs = BTreeSet::new();
        se.collect_bufs(&mut bufs);
        if !(bufs.contains(q_name) && bufs.contains(k_name)) {
            return false;
        }
        let score_scale = extract_mul_scale(se).unwrap_or(1.0);
        approx_f32(score_scale * ex2_arg_scale, spec_scale * LOG2_E)
    });
    if !score_ok {
        failures.push(FailureDiagnostic {
            domain: Domain::Functional,
            code: "AttentionScaleOrBaseMismatch".to_string(),
            line: max_line,
            message: format!(
                "Attention score `{score_reg}` does not compute `(q*k)` with exact base-e scaling `scale * log2(e)` (expected {})",
                spec_scale * LOG2_E
            ),
            witness: BTreeMap::new(),
        });
        return false;
    }

    // 6. Emit the ACTUAL lifted ASTs `m_new_ast`, `l_new_ast`, `o_new_ast` into `QF_UFNRA` and
    //    discharge in BOTH `Z3 ∧ CVC5`.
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
        alg_to_ufnra_smt(m_new_ast),
        alg_to_ufnra_smt(l_new_ast),
        alg_to_ufnra_smt(o_new_ast),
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
                line: max_line,
                message: format!(
                    "lifted online-softmax recurrence failed QF_UFNRA proof in {solver} (l_new={l_new_ast}, o_new={o_new_ast})"
                ),
                witness: BTreeMap::new(),
            });
            false
        }
        SmtResult::Disagreement { z3, cvc5 } => {
            inconclusives.push(FailureDiagnostic {
                domain: Domain::Functional,
                code: "SolverDisagreement".to_string(),
                line: max_line,
                message: format!("online-softmax QF_UFNRA disagreed (z3={z3}, cvc5={cvc5})"),
                witness: BTreeMap::new(),
            });
            false
        }
        SmtResult::Unknown { reason } => {
            inconclusives.push(FailureDiagnostic {
                domain: Domain::Functional,
                code: "OnlineSoftmaxInconclusive".to_string(),
                line: max_line,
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
    // Track `rcp` and `div` / `mul(o, rcp(l))` definitions in post-loop epilogue.
    let mut rcp_of: BTreeMap<String, String> = BTreeMap::new();
    let mut div_pair: BTreeMap<String, (String, String)> = BTreeMap::new();
    for inst in post_insts {
        match inst.opcode.as_str() {
            "rcp" => {
                if let (Some(Operand::Reg(d)), Some(Operand::Reg(s))) =
                    (inst.operands.first(), inst.operands.get(1))
                {
                    rcp_of.insert(d.clone(), s.clone());
                }
            }
            "div" => {
                if let (Some(Operand::Reg(d)), Some(Operand::Reg(n)), Some(Operand::Reg(den))) = (
                    inst.operands.first(),
                    inst.operands.get(1),
                    inst.operands.get(2),
                ) {
                    div_pair.insert(d.clone(), (n.clone(), den.clone()));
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
                if let (Some(Operand::Reg(d)), Some(Operand::Reg(s))) =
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
                    return Some((
                        o_r.clone(),
                        l_r.clone(),
                        lowered.origins.source_line(inst.site_id),
                    ));
                }
            }
            _ => {}
        }
    }
    None
}

fn check_live_causal_guard(
    hdr: &LoopHeaderMeta,
    body_insts: &[&PtxInst],
    score_reg: &str,
    lowered: &LoweredKernel,
) -> bool {
    let q_var = lowered.var_table.id_of("ctaid.x");
    // 1. Check loop header continuation condition `kv <= q_pos` or `kv < q_pos + 1`.
    if let Some(cond) = &hdr.cond
        && let Some(qv) = q_var
    {
        for (_, _, iv_id) in hdr.induction_vars.values() {
            let lhs_iv = cond.lhs.constant == 0
                && cond.lhs.terms.len() == 1
                && cond.lhs.terms[0].var_id == *iv_id
                && cond.lhs.terms[0].coeff == 1;
            let rhs_q = cond.rhs.terms.len() == 1
                && cond.rhs.terms[0].var_id == qv
                && cond.rhs.terms[0].coeff == 1;
            if lhs_iv
                && rhs_q
                && ((cond.op == CmpOp::Le && cond.rhs.constant == 0)
                    || (cond.op == CmpOp::Lt && cond.rhs.constant == 1))
            {
                return true;
            }
        }
    }
    // 2. Check live `selp` masking `score_reg` to `-Inf` / `<= -1e10` under a `kv > q_pos` predicate.
    for inst in body_insts {
        if inst.opcode == "selp"
            && matches!(inst.operands.first(), Some(Operand::Reg(d)) if d == score_reg)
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
    score_reg: &str,
    win: u32,
    lowered: &LoweredKernel,
) -> bool {
    let w64 = i64::from(win);
    let q_var = lowered.var_table.id_of("ctaid.x");
    // 1. Check loop IV lower bound initialized from `max(0, q_pos - (W - 1))` (or `q_pos - W + 1`),
    //    OR check a live `selp` on `score_reg` whose `setp` compares `q_pos - kv >= W` / `kv + W <= q_pos`.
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
        if let Some(qv) = q_var
            && effective_init.terms.iter().any(|t| t.var_id == qv)
            && (effective_init.constant == -(w64 - 1) || effective_init.constant == -w64)
        {
            return true;
        }
    }
    // Check live `selp` masking `score_reg` to `-Inf` using a `setp` referencing `win` or `win - 1`.
    for inst in body_insts {
        if inst.opcode == "selp"
            && matches!(inst.operands.first(), Some(Operand::Reg(d)) if d == score_reg)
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
                        let diff = LinKey::from_expr(&cmp.lhs).sub(&LinKey::from_expr(&cmp.rhs));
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

fn eval_sym_op(op: &Operand, regs: &BTreeMap<String, AlgExpr>) -> AlgExpr {
    match op {
        Operand::Reg(r) => regs
            .get(r)
            .cloned()
            .unwrap_or_else(|| AlgExpr::Opaque(format!("uninit `{r}`"))),
        Operand::ImmF32Bits(b) => AlgExpr::const_f32(f32::from_bits(*b)),
        Operand::ImmF64Bits(b) => AlgExpr::const_f32(f64::from_bits(*b) as f32),
        Operand::ImmInt(v) => AlgExpr::const_f32(*v as f32),
        _ => AlgExpr::Opaque("non-scalar".to_string()),
    }
}

fn eval_loop_body_sym(
    inst: &PtxInst,
    regs: &mut BTreeMap<String, AlgExpr>,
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
                let expr = if site.buf_name == v_name {
                    AlgExpr::SymLeaf("v".to_string())
                } else {
                    AlgExpr::Load {
                        buf: site.buf_name.clone(),
                        row: LinKey::from_expr(&site.row),
                        col: LinKey::from_expr(&site.col),
                        width_bytes: site.width_bytes,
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
                let va = eval_sym_op(a, regs);
                let vb = eval_sym_op(b, regs);
                regs.insert(d.clone(), mk_add(va, vb));
            }
        }
        "sub" => {
            if let (Some(Operand::Reg(d)), Some(a), Some(b)) = (
                inst.operands.first(),
                inst.operands.get(1),
                inst.operands.get(2),
            ) {
                let va = eval_sym_op(a, regs);
                let vb = eval_sym_op(b, regs);
                regs.insert(d.clone(), mk_sub(va, vb));
            }
        }
        "mul" => {
            if let (Some(Operand::Reg(d)), Some(a), Some(b)) = (
                inst.operands.first(),
                inst.operands.get(1),
                inst.operands.get(2),
            ) {
                let va = eval_sym_op(a, regs);
                let vb = eval_sym_op(b, regs);
                regs.insert(d.clone(), mk_mul(va, vb));
            }
        }
        "fma" | "mad" => {
            if let (Some(Operand::Reg(d)), Some(a), Some(b), Some(c)) = (
                inst.operands.first(),
                inst.operands.get(1),
                inst.operands.get(2),
                inst.operands.get(3),
            ) {
                let va = eval_sym_op(a, regs);
                let vb = eval_sym_op(b, regs);
                let vc = eval_sym_op(c, regs);
                regs.insert(d.clone(), mk_add(mk_mul(va, vb), vc));
            }
        }
        "max" => {
            if let (Some(Operand::Reg(d)), Some(a), Some(b)) = (
                inst.operands.first(),
                inst.operands.get(1),
                inst.operands.get(2),
            ) {
                let va = eval_sym_op(a, regs);
                let vb = eval_sym_op(b, regs);
                regs.insert(d.clone(), mk_max(va, vb));
            }
        }
        "ex2" => {
            if let (Some(Operand::Reg(d)), Some(a)) = (inst.operands.first(), inst.operands.get(1))
            {
                let va = eval_sym_op(a, regs);
                regs.insert(d.clone(), AlgExpr::Unary(UnOp::Exp2, Box::new(va)));
            }
        }
        "selp" => {
            // For score masking (`selp s, -Inf, s, p_mask`), keep the unmasked score `s` for scale
            // inspection (the mask predicate itself is verified by `check_live_{causal,swa}_guard`).
            if let (Some(Operand::Reg(d)), Some(a), Some(b)) = (
                inst.operands.first(),
                inst.operands.get(1),
                inst.operands.get(2),
            ) {
                let va = eval_sym_op(a, regs);
                let vb = eval_sym_op(b, regs);
                let is_neg_inf = |e: &AlgExpr| {
                    e.as_f32()
                        .is_some_and(|v| v == f32::NEG_INFINITY || v <= -1e10)
                };
                if is_neg_inf(&va) {
                    regs.insert(d.clone(), vb);
                } else if is_neg_inf(&vb) {
                    regs.insert(d.clone(), va);
                } else {
                    regs.insert(
                        d.clone(),
                        AlgExpr::Opaque("non-mask selp in softmax loop".to_string()),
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

fn extract_mul_scale(e: &AlgExpr) -> Option<f32> {
    match e {
        AlgExpr::Binary(BinOp::Mul, a, b) => {
            if let Some(c) = a.as_f32() {
                Some(c * extract_mul_scale(b).unwrap_or(1.0))
            } else if let Some(c) = b.as_f32() {
                Some(c * extract_mul_scale(a).unwrap_or(1.0))
            } else {
                extract_mul_scale(a).or_else(|| extract_mul_scale(b))
            }
        }
        AlgExpr::Binary(BinOp::Add, a, b) => extract_mul_scale(a).or_else(|| extract_mul_scale(b)),
        _ => None,
    }
}

/// Translates a lifted `AlgExpr` directly into an SMT-LIB2 `QF_UFNRA` Real expression.
fn alg_to_ufnra_smt(e: &AlgExpr) -> Option<String> {
    match e {
        AlgExpr::SymLeaf(s) => Some(s.clone()),
        AlgExpr::ConstF32(bits) => {
            let v = f32::from_bits(*bits);
            if !v.is_finite() {
                return None;
            }
            if v < 0.0 {
                Some(format!("(- {:.8})", -v))
            } else {
                Some(format!("{v:.8}"))
            }
        }
        AlgExpr::Unary(UnOp::Exp | UnOp::Exp2, a) => {
            Some(format!("(exp_v {})", alg_to_ufnra_smt(a)?))
        }
        AlgExpr::Unary(UnOp::Neg, a) => Some(format!("(- {})", alg_to_ufnra_smt(a)?)),
        AlgExpr::Binary(BinOp::Add, a, b) => Some(format!(
            "(+ {} {})",
            alg_to_ufnra_smt(a)?,
            alg_to_ufnra_smt(b)?
        )),
        AlgExpr::Binary(BinOp::Sub, a, b) => Some(format!(
            "(- {} {})",
            alg_to_ufnra_smt(a)?,
            alg_to_ufnra_smt(b)?
        )),
        AlgExpr::Binary(BinOp::Mul, a, b) => Some(format!(
            "(* {} {})",
            alg_to_ufnra_smt(a)?,
            alg_to_ufnra_smt(b)?
        )),
        AlgExpr::Binary(BinOp::Max, a, b) => {
            let sa = alg_to_ufnra_smt(a)?;
            let sb = alg_to_ufnra_smt(b)?;
            Some(format!("(ite (>= {sa} {sb}) {sa} {sb})"))
        }
        _ => None,
    }
}
