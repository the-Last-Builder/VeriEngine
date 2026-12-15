//! Online-softmax, sliding-window, 3D GQA / paged decode, and multi-warp Tensor-Core MMA
//! FlashAttention functional verification (`QF_UFNRA` recurrence proof in `Z3 ∧ CVC5` + live
//! causal/SWA/softcap/LSE guard extraction + loop-body symbolic evaluator on [`TensorExpr`]).

use super::expr::{
    BinaryMathOp, IdxExpr, ScalarConst, TensorExpr, UnaryMathOp, expr_add, expr_binary, expr_div,
    expr_mul, expr_neg, expr_sub, expr_unary,
};
use super::lift::{
    LiftCtx, gmma_tma_atom_period, smem_tile_physically_aligned_to, tma_swizzle_physical_period,
};
use crate::ptx::ast::{Operand, PtxInst};
use crate::ptx::cfg::{CanonicalLoopShape, Cfg};
use crate::ptx::lower::{LoopHeaderMeta, LoweredKernel};
use crate::smt::{
    SmtResult, SolverMode, check_checked_smt2_with_witness, check_raw_smt2, emit_var_preamble,
    fmt_int, fmt_linear_cmp, fmt_linear_expr,
};
use crate::spec::{LaunchBinding, TensorNode};
use crate::verify::{Domain, FailureDiagnostic};
use std::collections::{BTreeMap, BTreeSet};
use verikernel_core::ir::{
    CmpOp, CoreInst, CoreStmt, LinearCmp, LinearExpr, LinearTerm, LoopKind, SwizzleKind,
};
use verikernel_core::lifting::synthesize_do_while_body_guard;

mod paged_mma;
mod vector;

const LOG2_E_F32: f32 = std::f32::consts::LOG2_E;
const LN_2_F32: f32 = std::f32::consts::LN_2;

fn approx_f32(a: f32, b: f32) -> bool {
    super::basis::SpecBasis::matches_f32_ulp2(a, b)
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
        TensorExpr::Reduce { body, .. } | TensorExpr::TopK { body, .. } => {
            collect_expr_bufs(body, out);
        }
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
    ctx: &LiftCtx<'_>,
    launch: &LaunchBinding,
    node: &TensorNode,
    extra_smt_checks: &mut usize,
    nonempty_tile_max: &mut Option<u32>,
    mode: SolverMode,
    timeout_ms: u64,
    failures: &mut Vec<FailureDiagnostic>,
    inconclusives: &mut Vec<FailureDiagnostic>,
) -> bool {
    let lowered = ctx.lowered;
    let cfg = &lowered.cfg;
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

    // 1. Locate all canonical K/V online-softmax loops (containing `max.f32` + `ex2`).
    let mut kv_loops: Vec<(usize, &BTreeSet<usize>, &LoopHeaderMeta)> = Vec::new();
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
            kv_loops.push((header, nodes, meta));
        }
    }

    if kv_loops.is_empty() {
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
    }

    let collect_loop_slices =
        |hdr: usize, loop_nodes: &BTreeSet<usize>, hdr_meta: &LoopHeaderMeta| {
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
            let mut post_bbs: BTreeSet<usize> = BTreeSet::new();
            let mut work: Vec<usize> = Vec::new();
            for &lb in loop_nodes {
                for succ in cfg.blocks[lb].successors() {
                    if !loop_nodes.contains(&succ) && post_bbs.insert(succ) {
                        work.push(succ);
                    }
                }
            }
            while let Some(b) = work.pop() {
                for succ in cfg.blocks[b].successors() {
                    if !loop_nodes.contains(&succ) && post_bbs.insert(succ) {
                        work.push(succ);
                    }
                }
            }
            let mut post_insts: Vec<&PtxInst> = Vec::new();
            for b_idx in post_bbs {
                post_insts.extend(cfg.blocks[b_idx].insts(&lowered.entry));
            }
            (body_insts, post_insts)
        };

    // Dispatch to multi-warp / multi-warpgroup Tensor-Core tiled FlashAttention verifier when any
    // consumer K/V loop uses `mma` or `wgmma.mma_async`.
    let any_tensor_core = kv_loops.iter().any(|&(hdr, loop_nodes, hdr_meta)| {
        let (body_insts, _) = collect_loop_slices(hdr, loop_nodes, hdr_meta);
        body_insts
            .iter()
            .any(|i| i.opcode == "mma" || (i.opcode == "wgmma" && i.has_modifier("mma_async")))
    });
    if any_tensor_core {
        let paged = if page_table.is_some() || kv_lens.is_some() {
            *extra_smt_checks += 1;
            let Some(tile_max) = paged_mma::verify(
                ctx,
                launch,
                node,
                kv_loops[0].2,
                mode,
                timeout_ms,
                failures,
                inconclusives,
            ) else {
                return false;
            };
            Some(tile_max)
        } else {
            None
        };
        let mut all_ok = true;
        for (hdr, loop_nodes, hdr_meta) in kv_loops {
            let (body_insts, post_insts) = collect_loop_slices(hdr, loop_nodes, hdr_meta);
            let ok = verify_mma_tiled_flash_attention(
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
                *scale,
                *causal,
                *swa_window,
                *score_softcap,
                out_lse.as_deref(),
                page_table.as_deref().zip(kv_lens.as_deref()),
                mode,
                timeout_ms,
                failures,
                inconclusives,
            );
            all_ok &= ok;
        }
        if all_ok && paged.is_some() {
            *nonempty_tile_max = paged;
        }
        return all_ok;
    }

    let (hdr, loop_nodes, hdr_meta) = kv_loops[0];

    // --- Path A: Scalar / Warp-Dot Online Softmax, SWA, GQA, Paged Decode Attention ---

    // Packed element provenance, producer/consumer guards and all eight output
    // components must be proved together. Do not fall back to scalar provenance.
    if lowered.sites.global_sites.values().any(|site| {
        !site.is_store
            && site.width_bytes == 16
            && site.width_elems == 8
            && [q_name, k_name, v_name].contains(&&site.buf_name)
    }) {
        *extra_smt_checks += 1;
        return vector::verify(
            ctx,
            launch,
            node,
            hdr_meta,
            mode,
            timeout_ms,
            failures,
            inconclusives,
        );
    }

    let (body_insts, post_insts) = collect_loop_slices(hdr, loop_nodes, hdr_meta);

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

    // 3. Identify the first `max.f32 m_new, m_old, score_reg` inside the K/V loop body.
    let Some((m_new_reg, m_old_reg, score_reg, max_line)) = body_insts.iter().find_map(|i| {
        if i.opcode == "max"
            && i.has_modifier("f32")
            && let (Some(Operand::Reg(d)), Some(Operand::Reg(a)), Some(Operand::Reg(b))) =
                (i.operands.first(), i.operands.get(1), i.operands.get(2))
        {
            Some((
                d.clone(),
                a.clone(),
                b.clone(),
                lowered.origins.source_line(i.site_id),
            ))
        } else {
            None
        }
    }) else {
        failures.push(FailureDiagnostic {
            domain: Domain::Functional,
            code: "MissingOnlineSoftmaxMax".to_string(),
            line: 1,
            message: "Attention K/V loop missing `max.f32` running-maximum update".to_string(),
            witness: BTreeMap::new(),
        });
        return false;
    };

    // 4. Verify LIVE causal, SWA, and softcap guards (syntactic + semantic QF_LIA fallback).
    let mut ok_guards = true;
    if *causal
        && !check_live_causal_guard(hdr_meta, &body_insts, Some(&score_reg), false, lowered)
        && !check_live_causal_guard_smt(q_name, k_name, lowered, mode, timeout_ms)
    {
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
        && !check_live_swa_guard_smt(q_name, k_name, win, lowered, mode, timeout_ms)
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

    // 5. Lift actual K/V loop body SSA expressions (single-step `U = 1`, unrolled `U > 1`, and
    //    any peeled post-loop remainder blocks) through one unified chained online-softmax verifier,
    //    checking `(Q, K)` provenance, base-`e` scaling, softcap, `out_lse`, and `QF_UFNRA` soundness.
    let mut pre_sym_regs: BTreeMap<String, TensorExpr> = BTreeMap::new();
    for (b_idx, bb) in cfg.blocks.iter().enumerate() {
        if !loop_nodes.contains(&b_idx) && b_idx < hdr_meta.header_bb {
            for inst in bb.insts(&lowered.entry) {
                eval_loop_body_sym(inst, &mut pre_sym_regs, lowered, v_name);
            }
        }
    }

    let peeled_blocks: Vec<Vec<&PtxInst>> = cfg
        .blocks
        .iter()
        .enumerate()
        .filter(|(b_idx, bb)| {
            !loop_nodes.contains(b_idx)
                && *b_idx > hdr_meta.header_bb
                && bb
                    .insts(&lowered.entry)
                    .any(|i| i.opcode == "max" && i.has_modifier("f32"))
                && bb.insts(&lowered.entry).any(|i| i.opcode == "ex2")
        })
        .map(|(_, bb)| bb.insts(&lowered.entry).collect())
        .collect();

    let mut all_ok = verify_chained_online_softmax_block(
        &body_insts,
        &pre_sym_regs,
        &l_reg,
        &o_reg,
        q_name,
        k_name,
        v_name,
        *scale,
        *score_softcap,
        lowered,
        mode,
        timeout_ms,
        failures,
        inconclusives,
    );
    for peel in &peeled_blocks {
        all_ok &= verify_chained_online_softmax_block(
            peel,
            &pre_sym_regs,
            &l_reg,
            &o_reg,
            q_name,
            k_name,
            v_name,
            *scale,
            *score_softcap,
            lowered,
            mode,
            timeout_ms,
            failures,
            inconclusives,
        );
    }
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
    all_ok && ok_guards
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
    scale_f64: f64,
    causal: bool,
    swa_window: Option<u32>,
    score_softcap: Option<f64>,
    out_lse: Option<&str>,
    paged_inputs: Option<(&str, &str)>,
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
        && loaded_bufs.contains(v_name)
        && paged_inputs
            .is_none_or(|(table, lens)| loaded_bufs.contains(table) && loaded_bufs.contains(lens)))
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
    let uses_wgmma = body_insts
        .iter()
        .any(|i| i.opcode == "wgmma" && i.has_modifier("mma_async"));
    let mma_count = body_insts
        .iter()
        .filter(|i| i.opcode == "mma" || (i.opcode == "wgmma" && i.has_modifier("mma_async")))
        .count();
    if mma_count < 2 {
        failures.push(FailureDiagnostic {
            domain: Domain::Functional,
            code: "MissingAttentionKvLoop".to_string(),
            line: 1,
            message:
                "Tensor-Core FlashAttention K/V loop requires both QK^T and PV `mma`/`wgmma` instructions"
                    .to_string(),
            witness: BTreeMap::new(),
        });
        return false;
    }

    // Verify physical CTA shared-memory alignment for all swizzled TMA loads and stores.
    for tma in lowered.sites.tma_sites.values() {
        if matches!(tma.swizzle, SwizzleKind::Linear | SwizzleKind::Pad16B) {
            continue;
        }
        let req_period = if uses_wgmma && !tma.is_store {
            gmma_tma_atom_period(tma.swizzle)
        } else {
            tma_swizzle_physical_period(tma.swizzle)
        };
        let smem_off = IdxExpr::from_linear(&tma.smem_byte_offset);
        if !smem_tile_physically_aligned_to(
            tma.smem_region_id,
            &smem_off,
            req_period,
            &lowered.launch_contract,
            &lowered.var_table,
        ) {
            failures.push(FailureDiagnostic {
                domain: Domain::Functional,
                code: "MisalignedTmaSwizzle".to_string(),
                line: 1,
                message: format!(
                    "TMA {} on `{}` with {:?} swizzle requires {req_period}-byte physical SMEM alignment",
                    if tma.is_store { "store" } else { "load" },
                    tma.buf_name,
                    tma.swizzle,
                ),
                witness: BTreeMap::new(),
            });
            return false;
        }
    }

    // Identify the running-max `max.f32` that updates the persistent row max `m_old` (i.e. a register
    // initialized before the loop or updated via `mov m_old, m_new` / self-update `max m_new, m_old, tile_max`
    // and consumed in `sub m_old - m_new`).
    let mut pre_regs: BTreeSet<String> = BTreeSet::new();
    let mut mask_constants = BTreeMap::new();
    for (b_idx, bb) in cfg.blocks.iter().enumerate() {
        if !loop_nodes.contains(&b_idx) && b_idx < hdr_meta.header_bb {
            for inst in bb.insts(&lowered.entry) {
                if let Some(Operand::Reg(d)) = inst.operands.first() {
                    pre_regs.insert(d.clone());
                    if paged_inputs.is_some()
                        && inst.full_mnemonic() == "mov.f32"
                        && let Some(Operand::ImmF32Bits(bits)) = inst.operands.get(1)
                        && f32::from_bits(*bits) <= -1e20
                    {
                        mask_constants.insert(
                            d.clone(),
                            TensorExpr::Const(ScalarConst::from_f32(f32::from_bits(*bits))),
                        );
                    }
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

    // 4. Verify live causal & SWA guards. Tiled Tensor-Core causal attention MUST perform live
    //    intra-tile element masking (`k_col > q_row => -Inf`) feeding softmax scores; tile-level
    //    K/V loop pruning (`kv < q_cta + Br`) alone leaves upper-triangular diagonal scores unmasked.
    let mut ok_guards = true;
    if causal && !check_live_causal_guard(hdr_meta, body_insts, None, true, lowered) {
        failures.push(FailureDiagnostic {
            domain: Domain::Functional,
            code: "MissingCausalMask".to_string(),
            line: first_max_line,
            message: "causal MMA FlashAttention lacks a live intra-tile `k_col > q_row` `-Inf` score mask feeding softmax"
                .to_string(),
            witness: BTreeMap::new(),
        });
        ok_guards = false;
    }
    if let Some(win) = swa_window
        && !check_live_swa_guard(hdr_meta, body_insts, None, win, lowered)
        && !check_live_swa_guard_smt(q_name, k_name, win, lowered, mode, timeout_ms)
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
                &mask_constants,
                lowered,
                v_name,
                scale_f64,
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
                    (scale_f64 * std::f64::consts::LOG2_E) as f32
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

fn add_idempotent_pv_term(c_e: TensorExpr, pv_add: TensorExpr) -> TensorExpr {
    if c_e == pv_add
        || matches!(
            &c_e,
            TensorExpr::Binary {
                op: BinaryMathOp::Add,
                rhs,
                ..
            } if **rhs == pv_add
        )
    {
        c_e
    } else {
        expr_add(c_e, pv_add)
    }
}

#[allow(clippy::too_many_arguments)]
fn lift_mma_row_recurrence(
    body_insts: &[&PtxInst],
    mask_constants: &BTreeMap<String, TensorExpr>,
    lowered: &LoweredKernel,
    v_name: &str,
    scale_f64: f64,
    score_softcap: Option<f64>,
    m_old_reg: &str,
    m_new_reg: &str,
    l_reg: &str,
    o_regs: &[String],
) -> MmaRowLift {
    let mut sym_regs = mask_constants.clone();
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

    let apply_pv_slots =
        |d_items: &[Operand],
         a_items: &[Operand],
         c_items: Option<&[Operand]>,
         scale_d_zero: bool,
         is_wgmma: bool,
         opaque_msg: &str,
         sym_regs: &mut BTreeMap<String, TensorExpr>,
         packed_p_regs: &BTreeMap<String, TensorExpr>,
         ex2_regs: &BTreeSet<String>,
         score_state: &mut BTreeMap<String, MmaScoreState>| {
            for (d_idx, d_op) in d_items.iter().enumerate() {
                let Operand::Reg(dr) = d_op else {
                    continue;
                };
                let slot_indices: &[usize] = if a_items.len() == 4 {
                    if is_wgmma {
                        if (d_idx / 2).is_multiple_of(2) {
                            &[0, 2]
                        } else {
                            &[1, 3]
                        }
                    } else if d_idx < 2 {
                        &[0, 2]
                    } else {
                        &[1, 3]
                    }
                } else {
                    &[]
                };
                let mut slot_p: Option<TensorExpr> = None;
                let mut slots_ok = !slot_indices.is_empty();
                for &si in slot_indices {
                    let p_here = match a_items.get(si) {
                        Some(Operand::Reg(ar)) => packed_p_regs
                            .get(ar)
                            .or_else(|| ex2_regs.contains(ar).then(|| sym_regs.get(ar)).flatten())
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
                let c_e = if scale_d_zero {
                    TensorExpr::Const(ScalarConst::from_int(0))
                } else if let Some(c_op) = c_items.and_then(|cs| cs.get(d_idx)) {
                    eval_sym_op(c_op, sym_regs)
                } else {
                    eval_sym_op(d_op, sym_regs)
                };
                if slots_ok && let Some(p_term) = slot_p {
                    let pv_add = expr_mul(p_term, TensorExpr::ScalarParam("v".to_string()));
                    sym_regs.insert(dr.clone(), add_idempotent_pv_term(c_e, pv_add));
                } else {
                    sym_regs.insert(dr.clone(), TensorExpr::Opaque(opaque_msg.to_string()));
                }
                score_state.remove(dr);
            }
        };

    for inst in body_insts {
        let op = inst.opcode.as_str();
        if op == "wgmma" && inst.has_modifier("mma_async") {
            if let Some(Operand::Tuple(d_items)) = inst.operands.first() {
                if let Some(Operand::Tuple(a_items)) = inst.operands.get(1) {
                    // RS `wgmma`: `a_items` are register A-fragments. Recognize `PV` when A carries
                    // verified lifted `ex2(...)` packed probability weights.
                    let is_pv = a_items.iter().any(|a| {
                        matches!(a, Operand::Reg(r) if packed_p_regs.contains_key(r) || ex2_regs.contains(r))
                    });
                    if is_pv {
                        seen_pv_mma = true;
                        let scale_d_zero = matches!(inst.operands.get(3), Some(Operand::ImmInt(0)));
                        apply_pv_slots(
                            d_items,
                            a_items,
                            None,
                            scale_d_zero,
                            true,
                            "PV wgmma A-fragment missing verified lifted exp2 weights",
                            &mut sym_regs,
                            &packed_p_regs,
                            &ex2_regs,
                            &mut score_state,
                        );
                    } else {
                        seen_qk_mma = true;
                        for d_op in d_items {
                            if let Operand::Reg(dr) = d_op {
                                sym_regs
                                    .insert(dr.clone(), TensorExpr::ScalarParam("s".to_string()));
                                score_state.insert(dr.clone(), MmaScoreState::Raw);
                            }
                        }
                    }
                } else {
                    // SS `wgmma`: `QK^T` from SMEM `Q` and `K` descriptors.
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
                    apply_pv_slots(
                        d_items,
                        a_items,
                        Some(c_items),
                        false,
                        false,
                        "PV MMA A-fragment missing verified lifted exp2 weights",
                        &mut sym_regs,
                        &packed_p_regs,
                        &ex2_regs,
                        &mut score_state,
                    );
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
                            let spec_scale = scale_f64 as f32;
                            if let Some(cap) = score_softcap {
                                if approx_f32(c, (scale_f64 / cap) as f32) {
                                    Some(MmaScoreState::SoftcapPreTanh)
                                } else if approx_f32(c, spec_scale) {
                                    Some(MmaScoreState::ScaledE)
                                } else {
                                    None
                                }
                            } else if approx_f32(c, (scale_f64 * std::f64::consts::LOG2_E) as f32) {
                                Some(MmaScoreState::ScaledLog2E)
                            } else if approx_f32(c, spec_scale) {
                                Some(MmaScoreState::ScaledE)
                            } else {
                                None
                            }
                        }
                        MmaScoreState::ScaledE => {
                            if let Some(cap) = score_softcap {
                                if approx_f32(c, (1.0 / cap) as f32) {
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

        if op == "mov"
            && let (Some(Operand::Reg(d)), Some(Operand::Reg(sr))) =
                (inst.operands.first(), inst.operands.get(1))
        {
            let st_prev = score_state.get(sr).copied();
            let had_log2e = mul_log2e_regs.contains(sr);
            let pk_prev = packed_p_regs.get(sr).cloned();
            let had_ex2 = ex2_regs.contains(sr);
            eval_loop_body_sym(inst, &mut sym_regs, lowered, v_name);
            if let Some(ps) = st_prev {
                score_state.insert(d.clone(), ps);
            } else {
                score_state.remove(d);
            }
            if had_log2e {
                mul_log2e_regs.insert(d.clone());
            } else {
                mul_log2e_regs.remove(d);
            }
            if let Some(pk) = pk_prev {
                packed_p_regs.insert(d.clone(), pk);
            } else {
                packed_p_regs.remove(d);
            }
            if had_ex2 {
                ex2_regs.insert(d.clone());
            } else {
                ex2_regs.remove(d);
            }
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

fn expr_contains_scalar_param(e: &TensorExpr, target: &str) -> bool {
    match e {
        TensorExpr::ScalarParam(s) => s == target,
        TensorExpr::Unary { arg, .. } => expr_contains_scalar_param(arg, target),
        TensorExpr::Binary { lhs, rhs, .. } => {
            expr_contains_scalar_param(lhs, target) || expr_contains_scalar_param(rhs, target)
        }
        TensorExpr::Fma { a, b, c } => {
            expr_contains_scalar_param(a, target)
                || expr_contains_scalar_param(b, target)
                || expr_contains_scalar_param(c, target)
        }
        _ => false,
    }
}

/// Verifies a straight-line block containing `U >= 1` chained online-softmax steps
/// (e.g. a 4x-unrolled `nvcc -O3` K/V loop body or peeled 2-step / 1-step remainder block)
/// by checking every step's `(Q, K)` provenance & base-`e` scaling, exact register chaining
/// `(m_u, l_u, o_u) -> (m_{u+1}, l_{u+1}, o_{u+1})`, and discharging each 1-step recurrence
/// inductively via `discharge_online_softmax_ufnra` in `QF_UFNRA` across `Z3 ∧ CVC5`.
#[allow(clippy::too_many_arguments)]
fn verify_chained_online_softmax_block(
    insts: &[&PtxInst],
    pre_sym_regs: &BTreeMap<String, TensorExpr>,
    l_reg: &str,
    o_reg: &str,
    q_name: &str,
    k_name: &str,
    v_name: &str,
    scale_f64: f64,
    score_softcap: Option<f64>,
    lowered: &LoweredKernel,
    mode: SolverMode,
    timeout_ms: u64,
    failures: &mut Vec<FailureDiagnostic>,
    inconclusives: &mut Vec<FailureDiagnostic>,
) -> bool {
    let max_sites: Vec<(String, String, String, u32, u32)> = insts
        .iter()
        .filter_map(|i| {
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
        .collect();
    if max_sites.is_empty() {
        return false;
    }
    let u_steps = max_sites.len();
    let first_line = max_sites[0].4;
    let spec_scale = scale_f64 as f32;

    // Disambiguate initial `m_old` vs `score` for the first `max.f32 d, a, b` by checking which
    // operand is NOT defined earlier inside `insts` prior to `max_sites[0]`.
    let mut defs_before_first_max: BTreeSet<String> = BTreeSet::new();
    for inst in insts {
        if inst.site_id == max_sites[0].3 {
            break;
        }
        if let Some(Operand::Reg(d)) = inst.operands.first() {
            defs_before_first_max.insert(d.clone());
        }
    }
    let init_m_reg = if defs_before_first_max.contains(&max_sites[0].1)
        && !defs_before_first_max.contains(&max_sites[0].2)
    {
        max_sites[0].2.clone()
    } else {
        max_sites[0].1.clone()
    };

    let mut sym_regs = pre_sym_regs.clone();
    let mut cur_m_reg = init_m_reg;
    let mut cur_l_reg = l_reg.to_string();
    let mut cur_o_reg = o_reg.to_string();
    sym_regs.insert(
        cur_m_reg.clone(),
        TensorExpr::ScalarParam("m_old".to_string()),
    );
    sym_regs.insert(
        cur_l_reg.clone(),
        TensorExpr::ScalarParam("l_old".to_string()),
    );
    sym_regs.insert(
        cur_o_reg.clone(),
        TensorExpr::ScalarParam("o_old".to_string()),
    );

    let mut mul_log2e_regs: BTreeSet<String> = BTreeSet::new();
    let mut alpha_ex2_log2e: Option<bool> = None;
    let mut prob_ex2_log2e: Option<bool> = None;
    let mut base_conflict = false;
    let mut step_scores: Vec<Option<TensorExpr>> = vec![None; u_steps];
    let mut next_step = 0usize;

    let finish_step = |step_idx: usize,
                       m_dst: &str,
                       l_dst: &str,
                       o_dst: &str,
                       sym_regs: &BTreeMap<String, TensorExpr>,
                       failures: &mut Vec<FailureDiagnostic>,
                       inconclusives: &mut Vec<FailureDiagnostic>|
     -> bool {
        let step_line = max_sites[step_idx].4;
        let (Some(m_ast), Some(l_ast), Some(o_ast)) = (
            sym_regs.get(m_dst),
            sym_regs.get(l_dst),
            sym_regs.get(o_dst),
        ) else {
            inconclusives.push(FailureDiagnostic {
                domain: Domain::Functional,
                code: "OnlineSoftmaxInconclusive".to_string(),
                line: step_line,
                message: format!("could not lift chained online-softmax step {step_idx}"),
                witness: BTreeMap::new(),
            });
            return false;
        };
        let (Some(m_smt), Some(l_smt), Some(o_smt)) = (
            expr_to_ufnra_smt(m_ast),
            expr_to_ufnra_smt(l_ast),
            expr_to_ufnra_smt(o_ast),
        ) else {
            inconclusives.push(FailureDiagnostic {
                domain: Domain::Functional,
                code: "OnlineSoftmaxInconclusive".to_string(),
                line: step_line,
                message: format!(
                    "could not translate chained online-softmax step {step_idx} into QF_UFNRA"
                ),
                witness: BTreeMap::new(),
            });
            return false;
        };
        discharge_online_softmax_ufnra(
            &m_smt,
            &l_smt,
            &o_smt,
            &format!("step {step_idx}: l={l_ast}, o={o_ast}"),
            step_line,
            true,
            mode,
            timeout_ms,
            failures,
            inconclusives,
        )
    };

    for inst in insts {
        if next_step < u_steps && inst.site_id == max_sites[next_step].3 {
            let (ref d_r, ref a_r, ref b_r, _, step_line) = max_sites[next_step];
            let (m_prev_r, score_r) = {
                let mut bufs_a = BTreeSet::new();
                if let Some(ea) = sym_regs.get(a_r) {
                    collect_expr_bufs(ea, &mut bufs_a);
                }
                let mut bufs_b = BTreeSet::new();
                if let Some(eb) = sym_regs.get(b_r) {
                    collect_expr_bufs(eb, &mut bufs_b);
                }
                if bufs_a.contains(q_name)
                    && bufs_a.contains(k_name)
                    && !(bufs_b.contains(q_name) && bufs_b.contains(k_name))
                {
                    (b_r, a_r)
                } else {
                    (a_r, b_r)
                }
            };
            if next_step > 0 {
                if m_prev_r != &cur_m_reg {
                    failures.push(FailureDiagnostic {
                        domain: Domain::Functional,
                        code: "OnlineSoftmaxRescaleViolation".to_string(),
                        line: step_line,
                        message: format!(
                            "chained online-softmax step {next_step} breaks running-max register chain (expected `{cur_m_reg}`, found `{m_prev_r}`)"
                        ),
                        witness: BTreeMap::new(),
                    });
                    return false;
                }
                if !finish_step(
                    next_step - 1,
                    &cur_m_reg,
                    &cur_l_reg,
                    &cur_o_reg,
                    &sym_regs,
                    failures,
                    inconclusives,
                ) {
                    return false;
                }
                sym_regs.insert(
                    cur_m_reg.clone(),
                    TensorExpr::ScalarParam("m_old".to_string()),
                );
                sym_regs.insert(
                    cur_l_reg.clone(),
                    TensorExpr::ScalarParam("l_old".to_string()),
                );
                sym_regs.insert(
                    cur_o_reg.clone(),
                    TensorExpr::ScalarParam("o_old".to_string()),
                );
            }
            step_scores[next_step] = sym_regs.get(score_r).cloned();
            sym_regs.insert(score_r.clone(), TensorExpr::ScalarParam("s".to_string()));
            cur_m_reg = d_r.clone();
            next_step += 1;
        }

        if inst.opcode == "ld"
            && let (Some(Operand::Reg(dst)), Some(site)) = (
                inst.operands.first(),
                lowered.sites.global_sites.get(&inst.site_id),
            )
            && !v_name.is_empty()
            && site.buf_name == v_name
        {
            sym_regs.insert(dst.clone(), TensorExpr::ScalarParam("v".to_string()));
            continue;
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
                    if alpha_ex2_log2e.is_some_and(|prev| prev != used_log2e) {
                        base_conflict = true;
                    }
                    alpha_ex2_log2e = Some(used_log2e);
                } else if matches!(lhs.as_ref(), TensorExpr::ScalarParam(s) if s == "s") {
                    if prob_ex2_log2e.is_some_and(|prev| prev != used_log2e) {
                        base_conflict = true;
                    }
                    prob_ex2_log2e = Some(used_log2e);
                }
            }
        }

        if let Some(Operand::Reg(d)) = inst.operands.first() {
            mul_log2e_regs.remove(d);
        }
        eval_loop_body_sym(inst, &mut sym_regs, lowered, v_name);
        if matches!(inst.opcode.as_str(), "fma" | "mad" | "add" | "mov")
            && let Some(Operand::Reg(d)) = inst.operands.first()
            && let Some(e) = sym_regs.get(d)
        {
            if expr_contains_scalar_param(e, "l_old") {
                cur_l_reg = d.clone();
            }
            if expr_contains_scalar_param(e, "o_old") {
                cur_o_reg = d.clone();
            }
        }
    }

    if cur_l_reg != l_reg || cur_o_reg != o_reg {
        failures.push(FailureDiagnostic {
            domain: Domain::Functional,
            code: "OnlineSoftmaxRescaleViolation".to_string(),
            line: first_line,
            message: format!(
                "chained online-softmax block outputs `(l={cur_l_reg}, o={cur_o_reg})` do not feed `(l={l_reg}, o={o_reg})`"
            ),
            witness: BTreeMap::new(),
        });
        return false;
    }

    let (pair_consistent, ex2_uses_log2e) = match (alpha_ex2_log2e, prob_ex2_log2e) {
        (Some(a_l2e), Some(p_l2e)) => (a_l2e == p_l2e, a_l2e),
        (None, Some(p_l2e)) => (true, p_l2e),
        (Some(a_l2e), None) => (true, a_l2e),
        (None, None) => (true, false),
    };
    let all_scores_ok = !base_conflict
        && pair_consistent
        && step_scores.iter().all(|se_opt| {
            se_opt.as_ref().is_some_and(|se| {
                let mut bufs = BTreeSet::new();
                collect_expr_bufs(se, &mut bufs);
                if !(bufs.contains(q_name) && bufs.contains(k_name)) {
                    return false;
                }
                if let Some(cap) = score_softcap {
                    if !ex2_uses_log2e || !expr_has_softcap(se, cap as f32) {
                        return false;
                    }
                    let inner = extract_inner_tanh_scale(se).unwrap_or(1.0);
                    approx_f32(inner, (scale_f64 / cap) as f32)
                } else {
                    let score_scale = extract_mul_scale(se).unwrap_or(1.0);
                    if ex2_uses_log2e {
                        approx_f32(score_scale, spec_scale)
                    } else {
                        approx_f32(score_scale, (scale_f64 * std::f64::consts::LOG2_E) as f32)
                    }
                }
            })
        });
    if !all_scores_ok {
        failures.push(FailureDiagnostic {
            domain: Domain::Functional,
            code: "AttentionScaleOrBaseMismatch".to_string(),
            line: first_line,
            message: format!(
                "Attention score does not compute `(q*k)` with exact base-e scaling `scale * log2(e)` (expected {}, steps={u_steps})",
                (scale_f64 * std::f64::consts::LOG2_E) as f32
            ),
            witness: BTreeMap::new(),
        });
        return false;
    }

    finish_step(
        u_steps - 1,
        &cur_m_reg,
        &cur_l_reg,
        &cur_o_reg,
        &sym_regs,
        failures,
        inconclusives,
    )
}

struct CoreKvLoadSite {
    kv_row: LinearExpr,
    guards: Vec<LinearCmp>,
    loop_init_eq: Option<LinearCmp>,
}

#[allow(clippy::too_many_arguments)]
fn collect_core_q_and_k_loads(
    stmts: &[CoreStmt],
    lowered: &LoweredKernel,
    q_name: &str,
    k_name: &str,
    guards: &mut Vec<LinearCmp>,
    active_loop_init_eq: Option<&LinearCmp>,
    q_row_out: &mut Option<LinearExpr>,
    k_sites_out: &mut Vec<CoreKvLoadSite>,
) {
    for stmt in stmts {
        match stmt {
            CoreStmt::Inst {
                inst: CoreInst::GlobalLoad { buf_id, coords, .. },
                ..
            } => {
                // `CoreInst::GlobalLoad.coords` is stored innermost-first:
                // 2D `[S, D]` -> `[d, s]` (idx 1), 3D `[S, H, D]` -> `[d, h, s]` (idx 2),
                // 4D `[B, H, S, D]` -> `[d, s, h, b]` (idx 1).
                let seq_idx = if coords.len() == 4 {
                    1
                } else {
                    coords.len().saturating_sub(1)
                };
                if let Some(bname) = lowered.buffer_names.get(buf_id)
                    && let Some(row) = coords.get(seq_idx)
                {
                    if bname == q_name && q_row_out.is_none() {
                        *q_row_out = Some(row.duplicate());
                    }
                    if bname == k_name {
                        k_sites_out.push(CoreKvLoadSite {
                            kv_row: row.duplicate(),
                            guards: guards.iter().map(LinearCmp::duplicate).collect(),
                            loop_init_eq: active_loop_init_eq.map(LinearCmp::duplicate),
                        });
                    }
                }
            }
            CoreStmt::Inst {
                site_id,
                inst: CoreInst::TmaLoad { .. },
            } => {
                if let Some(tma) = lowered.sites.tma_sites.get(site_id)
                    && !tma.coords.is_empty()
                {
                    let seq_idx = if tma.coords.len() == 4 {
                        1
                    } else {
                        tma.coords.len().saturating_sub(1)
                    };
                    if let Some(row) = tma.coords.get(seq_idx) {
                        if tma.buf_name == q_name && q_row_out.is_none() {
                            *q_row_out = Some(row.duplicate());
                        }
                        if tma.buf_name == k_name {
                            k_sites_out.push(CoreKvLoadSite {
                                kv_row: row.duplicate(),
                                guards: guards.iter().map(LinearCmp::duplicate).collect(),
                                loop_init_eq: active_loop_init_eq.map(LinearCmp::duplicate),
                            });
                        }
                    }
                }
            }
            CoreStmt::If {
                cond,
                then_body,
                else_body,
                ..
            } => {
                let mark = guards.len();
                guards.extend(cond.when_true.iter().map(LinearCmp::duplicate));
                collect_core_q_and_k_loads(
                    then_body,
                    lowered,
                    q_name,
                    k_name,
                    guards,
                    active_loop_init_eq,
                    q_row_out,
                    k_sites_out,
                );
                guards.truncate(mark);
                guards.extend(cond.when_false.iter().map(LinearCmp::duplicate));
                collect_core_q_and_k_loads(
                    else_body,
                    lowered,
                    q_name,
                    k_name,
                    guards,
                    active_loop_init_eq,
                    q_row_out,
                    k_sites_out,
                );
                guards.truncate(mark);
            }
            CoreStmt::ElectOne { guard, body, .. } => {
                let mark = guards.len();
                guards.push(guard.duplicate());
                collect_core_q_and_k_loads(
                    body,
                    lowered,
                    q_name,
                    k_name,
                    guards,
                    active_loop_init_eq,
                    q_row_out,
                    k_sites_out,
                );
                guards.truncate(mark);
            }
            CoreStmt::Loop {
                loop_kind,
                cond,
                bound,
                body,
                ..
            } => {
                let mark = guards.len();
                match loop_kind {
                    LoopKind::While => {
                        guards.extend(cond.when_true.iter().map(LinearCmp::duplicate));
                    }
                    LoopKind::DoWhile => {
                        if let Some(b) = bound
                            && let Some(bg) = synthesize_do_while_body_guard(b)
                        {
                            guards.push(bg);
                        }
                    }
                }
                let init_eq = bound.as_ref().map(|b| LinearCmp {
                    lhs: LinearExpr {
                        terms: vec![LinearTerm {
                            coeff: 1,
                            var_id: b.iv_var_id,
                            scope: b.iv_scope,
                        }],
                        constant: 0,
                    },
                    op: CmpOp::Eq,
                    rhs: b.init.duplicate(),
                });
                collect_core_q_and_k_loads(
                    body,
                    lowered,
                    q_name,
                    k_name,
                    guards,
                    init_eq.as_ref().or(active_loop_init_eq),
                    q_row_out,
                    k_sites_out,
                );
                guards.truncate(mark);
            }
            CoreStmt::Inst { .. } => {}
        }
    }
}

fn check_live_causal_guard_smt(
    q_name: &str,
    k_name: &str,
    lowered: &LoweredKernel,
    mode: SolverMode,
    timeout_ms: u64,
) -> bool {
    let mut guards = Vec::new();
    let mut q_row = None;
    let mut k_sites = Vec::new();
    collect_core_q_and_k_loads(
        &lowered.core_prog.body,
        lowered,
        q_name,
        k_name,
        &mut guards,
        None,
        &mut q_row,
        &mut k_sites,
    );
    let Some(q_row) = q_row else {
        return false;
    };
    if k_sites.is_empty() {
        return false;
    }
    let preamble = emit_var_preamble(&lowered.var_table, "QF_LIA", false);
    let q_smt = fmt_linear_expr(&q_row, "");
    for site in &k_sites {
        let mut site_preamble = preamble.clone();
        for g in &site.guards {
            site_preamble.push_str(&format!("(assert {})\n", fmt_linear_cmp(g, "")));
        }
        let kv_smt = fmt_linear_expr(&site.kv_row, "");
        let neg_safety = format!("(assert (> {kv_smt} {q_smt}))\n");
        if check_checked_smt2_with_witness(
            &site_preamble,
            &neg_safety,
            &lowered.var_table,
            mode,
            timeout_ms,
        ) != SmtResult::Proved
        {
            return false;
        }
    }
    true
}

fn check_live_swa_guard_smt(
    q_name: &str,
    k_name: &str,
    win: u32,
    lowered: &LoweredKernel,
    mode: SolverMode,
    timeout_ms: u64,
) -> bool {
    if win == 0 {
        return false;
    }
    let mut guards = Vec::new();
    let mut q_row = None;
    let mut k_sites = Vec::new();
    collect_core_q_and_k_loads(
        &lowered.core_prog.body,
        lowered,
        q_name,
        k_name,
        &mut guards,
        None,
        &mut q_row,
        &mut k_sites,
    );
    let Some(q_row) = q_row else {
        return false;
    };
    if k_sites.is_empty() {
        return false;
    }
    let preamble = emit_var_preamble(&lowered.var_table, "QF_LIA", false);
    let q_smt = fmt_linear_expr(&q_row, "");
    let w_minus_1 = fmt_int(i64::from(win) - 1);
    let win_lo_smt = format!("(- {q_smt} {w_minus_1})");
    for site in &k_sites {
        let mut site_preamble = preamble.clone();
        for g in &site.guards {
            site_preamble.push_str(&format!("(assert {})\n", fmt_linear_cmp(g, "")));
        }
        let kv_smt = fmt_linear_expr(&site.kv_row, "");
        let neg_safety = format!("(assert (< {kv_smt} {win_lo_smt}))\n");
        if check_checked_smt2_with_witness(
            &site_preamble,
            &neg_safety,
            &lowered.var_table,
            mode,
            timeout_ms,
        ) != SmtResult::Proved
        {
            return false;
        }
    }
    // Tightness gate: at the first loop iteration when `q_row >= W - 1`, verify the first K load
    // begins at the exact window start `q_row - (W - 1)` (rejecting narrower windows like `W=1`).
    let Some(first_loop_site) = k_sites.iter().find(|s| s.loop_init_eq.is_some()) else {
        return false;
    };
    let mut tight_preamble = preamble;
    for g in &first_loop_site.guards {
        tight_preamble.push_str(&format!("(assert {})\n", fmt_linear_cmp(g, "")));
    }
    if let Some(init_eq) = &first_loop_site.loop_init_eq {
        tight_preamble.push_str(&format!("(assert {})\n", fmt_linear_cmp(init_eq, "")));
    }
    let kv0_smt = fmt_linear_expr(&first_loop_site.kv_row, "");
    let tight_neg = format!(
        "(assert (>= {q_smt} {w_minus_1}))\n\
         (assert (distinct {kv0_smt} {win_lo_smt}))\n"
    );
    check_checked_smt2_with_witness(
        &tight_preamble,
        &tight_neg,
        &lowered.var_table,
        mode,
        timeout_ms,
    ) == SmtResult::Proved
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
    let mut div_pairs: BTreeMap<String, Vec<(String, String)>> = BTreeMap::new();
    // Per shared-memory `region_id`, track `(optional static [lo, hi_excl) byte span, o_reg, l_reg)`
    // so distinct sub-slices of an `ExternSmemArena` cannot cross-contaminate TMA store provenance.
    type SmemDivEntry = (Option<(i64, i64)>, String, String);
    let mut smem_div_pairs: BTreeMap<u32, Vec<SmemDivEntry>> = BTreeMap::new();
    let mut results = Vec::new();

    let resolve_den = |r: &str, shfl: &BTreeMap<String, String>| -> String {
        shfl.get(r).cloned().unwrap_or_else(|| r.to_string())
    };
    let push_unique = |dst: &mut Vec<(String, String)>, pair: (String, String)| {
        if !dst.contains(&pair) {
            dst.push(pair);
        }
    };
    let push_unique_smem =
        |dst: &mut Vec<SmemDivEntry>, span: Option<(i64, i64)>, pair: (String, String)| {
            let item = (span, pair.0, pair.1);
            if !dst.contains(&item) {
                dst.push(item);
            }
        };
    let smem_span_of = |e: &LinearExpr, width: u32| -> Option<(i64, i64)> {
        let (lo, hi) = lowered.var_table.expr_bounds(e)?;
        Some((lo, hi.saturating_add(i64::from(width.max(1)))))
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
                    div_pairs.insert(d.clone(), vec![(n.clone(), resolve_den(den, &shfl_origin))]);
                }
            }
            "mul" => {
                if let (Some(Operand::Reg(d)), Some(Operand::Reg(a)), Some(Operand::Reg(b))) = (
                    inst.operands.first(),
                    inst.operands.get(1),
                    inst.operands.get(2),
                ) {
                    if let Some(den) = rcp_of.get(b) {
                        div_pairs.insert(d.clone(), vec![(a.clone(), den.clone())]);
                    } else if let Some(den) = rcp_of.get(a) {
                        div_pairs.insert(d.clone(), vec![(b.clone(), den.clone())]);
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
                {
                    let mut merged = Vec::new();
                    if let Some(ps) = div_pairs.get(lo) {
                        for p in ps {
                            push_unique(&mut merged, p.clone());
                        }
                    }
                    if let Some(ps) = div_pairs.get(hi) {
                        for p in ps {
                            push_unique(&mut merged, p.clone());
                        }
                    }
                    if !merged.is_empty() {
                        div_pairs.insert(d.clone(), merged);
                    }
                } else if let (Some(Operand::Reg(d)), Some(Operand::Reg(s))) =
                    (inst.operands.first(), inst.operands.get(1))
                    && let Some(ps) = div_pairs.get(s).cloned()
                {
                    div_pairs.insert(d.clone(), ps);
                }
            }
            "st" => {
                if let Some(site) = lowered.sites.global_sites.get(&inst.site_id)
                    && site.is_store
                    && site.buf_name == out_name
                {
                    let line = lowered.origins.source_line(inst.site_id);
                    match inst.operands.get(1) {
                        Some(Operand::Reg(val_r)) => {
                            if let Some(ps) = div_pairs.get(val_r) {
                                for (o_r, l_r) in ps {
                                    results.push((o_r.clone(), l_r.clone(), line));
                                }
                            }
                        }
                        Some(Operand::Tuple(items)) => {
                            for item in items {
                                if let Operand::Reg(val_r) = item
                                    && let Some(ps) = div_pairs.get(val_r)
                                {
                                    for (o_r, l_r) in ps {
                                        results.push((o_r.clone(), l_r.clone(), line));
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                } else if let Some(sm) = lowered.sites.shared_sites.get(&inst.site_id)
                    && sm.is_store
                {
                    let span = smem_span_of(&sm.byte_offset, sm.width_bytes);
                    let entry = smem_div_pairs.entry(sm.region_id).or_default();
                    match inst.operands.get(1) {
                        Some(Operand::Reg(val_r)) => {
                            if let Some(ps) = div_pairs.get(val_r) {
                                for p in ps {
                                    push_unique_smem(entry, span, p.clone());
                                }
                            }
                        }
                        Some(Operand::Tuple(items)) => {
                            for item in items {
                                if let Operand::Reg(val_r) = item
                                    && let Some(ps) = div_pairs.get(val_r)
                                {
                                    for p in ps {
                                        push_unique_smem(entry, span, p.clone());
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
            "stmatrix" => {
                if let Some(sm) = lowered.sites.shared_sites.get(&inst.site_id)
                    && let Some(Operand::Tuple(items)) = inst.operands.get(1)
                {
                    let span = smem_span_of(&sm.byte_offset, sm.width_bytes);
                    let entry = smem_div_pairs.entry(sm.region_id).or_default();
                    for item in items {
                        if let Operand::Reg(val_r) = item
                            && let Some(ps) = div_pairs.get(val_r)
                        {
                            for p in ps {
                                push_unique_smem(entry, span, p.clone());
                            }
                        }
                    }
                }
            }
            "cp" => {
                if let Some(tma) = lowered.sites.tma_sites.get(&inst.site_id)
                    && tma.is_store
                    && tma.buf_name == out_name
                    && let Some(ps) = smem_div_pairs.get(&tma.smem_region_id)
                {
                    let tma_span = smem_span_of(&tma.smem_byte_offset, tma.tile_bytes);
                    let line = lowered.origins.source_line(inst.site_id);
                    for (w_span, o_r, l_r) in ps {
                        let overlaps = match (w_span, tma_span) {
                            (Some((wlo, whi)), Some((tlo, thi))) => *wlo < thi && tlo < *whi,
                            _ => true,
                        };
                        if overlaps {
                            results.push((o_r.clone(), l_r.clone(), line));
                        }
                    }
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
    // Must combine `m_final` and `ln(l_final)` (or `lg2(l_final) * ln(2)`).
    fn scan(
        e: &TensorExpr,
        has_m: &mut bool,
        has_ln_l: &mut bool,
        has_lg2_l: &mut bool,
        has_ln2: &mut bool,
    ) {
        match e {
            TensorExpr::ScalarParam(s) if s == "m_final" => *has_m = true,
            TensorExpr::Const(sc) if approx_f32(f32::from_bits(sc.f32_bits), LN_2_F32) => {
                *has_ln2 = true;
            }
            TensorExpr::Unary {
                op: UnaryMathOp::Log,
                arg,
            } => {
                if matches!(arg.as_ref(), TensorExpr::ScalarParam(s) if s == "l_final") {
                    *has_ln_l = true;
                }
            }
            TensorExpr::Unary {
                op: UnaryMathOp::Log2,
                arg,
            } => {
                if matches!(arg.as_ref(), TensorExpr::ScalarParam(s) if s == "l_final") {
                    *has_lg2_l = true;
                }
            }
            TensorExpr::Binary { lhs, rhs, .. } => {
                scan(lhs, has_m, has_ln_l, has_lg2_l, has_ln2);
                scan(rhs, has_m, has_ln_l, has_lg2_l, has_ln2);
            }
            TensorExpr::Fma { a, b, c } => {
                scan(a, has_m, has_ln_l, has_lg2_l, has_ln2);
                scan(b, has_m, has_ln_l, has_lg2_l, has_ln2);
                scan(c, has_m, has_ln_l, has_lg2_l, has_ln2);
            }
            TensorExpr::Unary { arg, .. } => scan(arg, has_m, has_ln_l, has_lg2_l, has_ln2),
            _ => {}
        }
    }
    let (mut has_m, mut has_ln_l, mut has_lg2_l, mut has_ln2) = (false, false, false, false);
    scan(e, &mut has_m, &mut has_ln_l, &mut has_lg2_l, &mut has_ln2);
    has_m && (has_ln_l || (has_lg2_l && has_ln2))
}

fn check_live_causal_guard(
    hdr: &LoopHeaderMeta,
    body_insts: &[&PtxInst],
    score_reg: Option<&str>,
    is_tiled_mma: bool,
    lowered: &LoweredKernel,
) -> bool {
    let q_vars: BTreeSet<u32> = crate::ptx::sym::CTA_AXIS_NAMES
        .into_iter()
        .chain(crate::ptx::sym::CTA_AXIS_REV_NAMES)
        .chain(["warpid", "warpgroup_id", "wg_warp", "lane_group"])
        .filter_map(|n| lowered.var_table.id_of(n))
        .collect();
    let iv_vars: BTreeSet<u32> = hdr
        .induction_vars
        .values()
        .map(|(_, _, iv_id)| *iv_id)
        .collect();
    // 1. For scalar per-token attention (`Br=1, Bc=1`), loop header `kv <= q_pos` / `kv < q_pos + 1`
    //    is exact; tiled Tensor-Core MMA attention (`Br > 1` or `Bc > 1`) MUST additionally mask
    //    upper-triangular scores inside diagonal tiles via Clause 2 below.
    if !is_tiled_mma && let Some(cond) = &hdr.cond {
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
    // 2. Check live `selp` masking a score register to `-Inf` / `<= -1e10` under a verified `setp`
    //    comparing a K-loop coordinate against a Q coordinate (`q_vars`), and for tiled MMA verify
    //    that the masked register (directly or via `mov`) flows into a softmax `max.f32` instruction.
    let expr_mentions = |e: &LinearExpr, set: &BTreeSet<u32>| -> bool {
        e.terms.iter().any(|t| {
            set.contains(&t.var_id)
                || lowered
                    .var_table
                    .get(t.var_id)
                    .and_then(|vi| vi.linear_def.as_ref())
                    .is_some_and(|def| def.terms.iter().any(|dt| set.contains(&dt.var_id)))
        })
    };
    let mut masked_regs: BTreeSet<String> = BTreeSet::new();
    for inst in body_insts {
        if inst.opcode == "selp"
            && score_reg
                .is_none_or(|sr| matches!(inst.operands.first(), Some(Operand::Reg(d)) if d == sr))
            && let (Some(Operand::Reg(dst)), Some(Operand::Reg(pred_reg))) =
                (inst.operands.first(), inst.operands.get(3))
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
                        && lowered.sites.setp_cmps.get(&si.site_id).is_some_and(|cmp| {
                            if !is_tiled_mma {
                                return true;
                            }
                            let has_k = expr_mentions(&cmp.lhs, &iv_vars)
                                || expr_mentions(&cmp.rhs, &iv_vars);
                            let has_q = expr_mentions(&cmp.lhs, &q_vars)
                                || expr_mentions(&cmp.rhs, &q_vars);
                            has_k && has_q
                        })
                })
            {
                if !is_tiled_mma {
                    return true;
                }
                masked_regs.insert(dst.clone());
            }
        } else if is_tiled_mma
            && inst.opcode == "mov"
            && let (Some(Operand::Reg(dst)), Some(Operand::Reg(src))) =
                (inst.operands.first(), inst.operands.get(1))
            && masked_regs.contains(src)
        {
            masked_regs.insert(dst.clone());
        } else if is_tiled_mma
            && inst.opcode == "max"
            && inst.has_modifier("f32")
            && (matches!(inst.operands.get(1), Some(Operand::Reg(r)) if masked_regs.contains(r))
                || matches!(inst.operands.get(2), Some(Operand::Reg(r)) if masked_regs.contains(r)))
        {
            return true;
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
    let q_vars: BTreeSet<u32> = crate::ptx::sym::CTA_AXIS_NAMES
        .into_iter()
        .chain(crate::ptx::sym::CTA_AXIS_REV_NAMES)
        .chain(["warpid", "warpgroup_id", "wg_warp", "lane_group"])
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
