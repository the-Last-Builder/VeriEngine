//! Instruction dispatch, barrier, `mbarrier`, warp shuffle/vote, and synchronization lowering.

use super::dataflow::is_allowed_pure_alu;
use super::{GlobalSiteMeta, LowerCtx, LowerError};
use crate::ptx::ast::{Operand, PtxInst};
use crate::ptx::sym::{PredVal, SymEnv, SymVal, expr_as_const, expr_const, expr_scope, expr_var};
use crate::spec::BufferAccess;
use crate::verify::ExternTransportContract;
use verikernel_core::ir::{
    AddrWidth, CacheHint, CmpOp, CoreInst, CoreStmt, GlobalStoreMode, LinearCmp, LinearExpr,
    ParityMode, VarScope,
};

impl<'a> LowerCtx<'a> {
    pub(super) fn alloc_mbarrier_id(
        &mut self,
        region_id: u32,
        byte_offset: &LinearExpr,
        line: u32,
    ) -> Result<u32, LowerError> {
        if let Some(const_off) = expr_as_const(byte_offset) {
            if const_off < 0 || const_off % 8 != 0 {
                return Err(LowerError::sync(
                    line,
                    format!(
                        "mbarrier offset `{const_off}` must be non-negative and 8-byte aligned"
                    ),
                ));
            }
            if let Some(&id) = self.mbarriers_by_key.get(&(region_id, const_off)) {
                return Ok(id);
            }
            let id = self.next_mb_id;
            self.next_mb_id += 1;
            self.mbarriers_by_key.insert((region_id, const_off), id);
            return Ok(id);
        }
        // Dynamic N-stage (`2..=8`) CTA- or warpgroup-uniform mbarrier ring indexing:
        // `base + stride * stage` where every slot `s in 0..=max_stage` was previously
        // initialized via `mbarrier.init` with identical `expected_arrivals`.
        if byte_offset.terms.len() == 1 {
            let t = byte_offset.terms[0];
            if matches!(
                t.scope,
                VarScope::WorldUniform | VarScope::CtaUniform | VarScope::WarpgroupUniform
            ) && byte_offset.constant >= 0
                && byte_offset.constant % 8 == 0
                && t.coeff >= 8
                && t.coeff % 8 == 0
                && let Some((0, max_stage)) = self.var_table.var_bounds(t.var_id)
                && (1..=7).contains(&max_stage)
            {
                let anchor_exp = self
                    .mbarrier_expected_arrivals
                    .get(&(region_id, byte_offset.constant))
                    .copied();
                let all_inited = anchor_exp.is_some()
                    && (0..=max_stage).all(|s| {
                        byte_offset
                            .constant
                            .checked_add(t.coeff.saturating_mul(s))
                            .is_some_and(|off| {
                                self.mbarriers_by_key.contains_key(&(region_id, off))
                                    && self.mbarrier_expected_arrivals.get(&(region_id, off))
                                        == anchor_exp.as_ref()
                            })
                    });
                if all_inited
                    && let Some(&anchor_id) = self
                        .mbarriers_by_key
                        .get(&(region_id, byte_offset.constant))
                {
                    if self.ring_var_meta.contains_key(&t.var_id) {
                        let matched_pair =
                            self.mbarrier_ring_stage
                                .get(&anchor_id)
                                .and_then(|prev_vars| {
                                    let cur = self.ring_var_meta.get(&t.var_id)?;
                                    let (cur_root, cur_arm) = cur.wg_ctx?;
                                    prev_vars.iter().copied().find_map(|canon_var| {
                                        if canon_var == t.var_id {
                                            return None;
                                        }
                                        let canon = self.ring_var_meta.get(&canon_var)?;
                                        let (canon_root, canon_arm) = canon.wg_ctx?;
                                        if cur_root != canon_root
                                            || cur_arm == canon_arm
                                            || cur.n_stages != canon.n_stages
                                            || cur.init_val != canon.init_val
                                        {
                                            return None;
                                        }
                                        match (&cur.loop_iv, &canon.loop_iv) {
                                            (
                                                Some((iv_a, init_a, step_a, op_a, bnd_a)),
                                                Some((iv_b, init_b, step_b, op_b, bnd_b)),
                                            ) if iv_a != iv_b
                                                && init_a == init_b
                                                && step_a == step_b
                                                && op_a == op_b
                                                && bnd_a == bnd_b =>
                                            {
                                                Some((canon_var, *iv_a, *iv_b))
                                            }
                                            _ => None,
                                        }
                                    })
                                });
                        if let Some((canon_var, iv_a, iv_b)) = matched_pair {
                            let eq = (
                                expr_var(t.var_id, VarScope::WorldUniform),
                                expr_var(canon_var, VarScope::WorldUniform),
                            );
                            if !self.var_table.equalities().contains(&eq) {
                                self.var_table.add_equality(eq.0, eq.1);
                            }
                            let sc_a = self
                                .var_table
                                .get(iv_a)
                                .map(|v| v.scope())
                                .unwrap_or(VarScope::WorldUniform);
                            let sc_b = self
                                .var_table
                                .get(iv_b)
                                .map(|v| v.scope())
                                .unwrap_or(VarScope::WorldUniform);
                            let iv_eq = (expr_var(iv_a, sc_a), expr_var(iv_b, sc_b));
                            if !self.var_table.equalities().contains(&iv_eq) {
                                self.var_table.add_equality(iv_eq.0, iv_eq.1);
                            }
                        }
                        let entry = self.mbarrier_ring_stage.entry(anchor_id).or_default();
                        if !entry.contains(&t.var_id) {
                            entry.push(t.var_id);
                        }
                    }
                    return Ok(anchor_id);
                }
            }
        }
        Err(LowerError::sync(
            line,
            "canonical mbarrier address must have a static constant offset or initialized 2..=8 stage ring offset",
        ))
    }

    /// Lowers a single PTX instruction (unguarded) strictly against the canonical allowlist.
    pub(super) fn lower_inst(
        &mut self,
        inst: &PtxInst,
        env: &mut SymEnv,
        out: &mut Vec<CoreStmt>,
        in_mbarrier_spin: bool,
    ) -> Result<(), LowerError> {
        let site_id = inst.site_id;
        let line = inst.line;
        let op = inst.opcode.as_str();

        // 1. Explicit forbidden-ISA markers forwarded directly to verikernel-core.
        if op.starts_with("tcgen05") {
            out.push(CoreStmt::Inst {
                site_id,
                inst: CoreInst::ForbiddenTcgen05,
            });
            return Ok(());
        }
        if op == "alloca" {
            out.push(CoreStmt::Inst {
                site_id,
                inst: CoreInst::ForbiddenDynamicAlloca,
            });
            return Ok(());
        }

        // 2. Return / exit.
        if op == "ret" || op == "exit" {
            out.push(CoreStmt::Inst {
                site_id,
                inst: CoreInst::Return,
            });
            return Ok(());
        }

        // 3. PDL griddepcontrol.
        if op == "griddepcontrol" {
            if inst.has_modifier("wait") {
                out.push(CoreStmt::Inst {
                    site_id,
                    inst: CoreInst::GridDepWait,
                });
                return Ok(());
            }
            if inst.has_modifier("launch_dependents") {
                return Ok(());
            }
            return Err(LowerError::contract(
                line,
                format!(
                    "unsupported griddepcontrol modifier `{}`",
                    inst.full_mnemonic()
                ),
            ));
        }

        // 4. CTA, named warpgroup/warp, warp, and cluster barriers.
        if op == "bar" || op == "barrier" {
            if inst.has_modifier("cluster") {
                if inst.has_modifier("arrive") {
                    out.push(CoreStmt::Inst {
                        site_id,
                        inst: CoreInst::ClusterBarrierArrive,
                    });
                    return Ok(());
                }
                if inst.has_modifier("wait") {
                    out.push(CoreStmt::Inst {
                        site_id,
                        inst: CoreInst::ClusterBarrierWait,
                    });
                    return Ok(());
                }
                return Err(LowerError::sync(
                    line,
                    format!("unsupported cluster barrier `{}`", inst.full_mnemonic()),
                ));
            }
            if inst.has_modifier("warp") && inst.has_modifier("sync") {
                let membermask = self.extract_last_u32_imm(inst, env).ok_or_else(|| {
                    LowerError::sync(line, "bar.warp.sync requires a constant 32-bit membermask")
                })?;
                out.push(CoreStmt::Inst {
                    site_id,
                    inst: CoreInst::ShflSync {
                        membermask,
                        active_lanes_mask: env.active_lanes_mask,
                        subwarp_width: 32,
                    },
                });
                return Ok(());
            }
            if inst.has_modifier("sync") && !inst.has_modifier("warp") && inst.operands.len() == 1 {
                out.push(CoreStmt::Inst {
                    site_id,
                    inst: CoreInst::BarSync,
                });
                return Ok(());
            }
            if (inst.has_modifier("sync") || inst.has_modifier("arrive"))
                && !inst.has_modifier("warp")
                && inst.operands.len() == 2
            {
                let bar_id = inst
                    .operands
                    .first()
                    .and_then(|o| self.sym_as_linear(&self.eval_operand(o, env)))
                    .and_then(|(e, _)| expr_as_const(&e))
                    .and_then(|v| u32::try_from(v).ok())
                    .ok_or_else(|| {
                        LowerError::sync(line, "named barrier requires a constant barrier id")
                    })?;
                let thread_count = inst
                    .operands
                    .get(1)
                    .and_then(|o| self.sym_as_linear(&self.eval_operand(o, env)))
                    .and_then(|(e, _)| expr_as_const(&e))
                    .and_then(|v| u32::try_from(v).ok())
                    .ok_or_else(|| {
                        LowerError::sync(line, "named barrier requires a constant thread count")
                    })?;
                if !(1..=15).contains(&bar_id)
                    || thread_count < 32
                    || !thread_count.is_multiple_of(32)
                {
                    return Err(LowerError::sync(
                        line,
                        format!(
                            "named barrier `{}` requires barrier id in 1..=15 and warp-aligned thread_count >= 32 (got id={bar_id}, count={thread_count})",
                            inst.full_mnemonic()
                        ),
                    ));
                }
                let core_inst = if inst.has_modifier("sync") {
                    CoreInst::NamedBarSync {
                        bar_id,
                        thread_count,
                    }
                } else {
                    CoreInst::NamedBarArrive {
                        bar_id,
                        thread_count,
                    }
                };
                out.push(CoreStmt::Inst {
                    site_id,
                    inst: core_inst,
                });
                return Ok(());
            }
            return Err(LowerError::sync(
                line,
                format!(
                    "unsupported barrier `{}` in canonical PTX",
                    inst.full_mnemonic()
                ),
            ));
        }

        // 4b. Warpgroup dynamic register reallocation (`setmaxnreg.{inc,dec}.sync.aligned.u32`, sm_90a/sm_120a).
        if op == "setmaxnreg" {
            if !matches!(self.launch.target_sm.as_str(), "sm_90a" | "sm_120a") {
                return Err(LowerError::contract(
                    line,
                    format!(
                        "setmaxnreg requires target sm_90a or sm_120a, got `{}`",
                        self.launch.target_sm
                    ),
                ));
            }
            let is_inc = inst.has_modifier("inc");
            let is_dec = inst.has_modifier("dec");
            if (!is_inc && !is_dec)
                || (is_inc && is_dec)
                || !inst.has_modifier("sync")
                || !inst.has_modifier("aligned")
            {
                return Err(LowerError::contract(
                    line,
                    format!("non-canonical setmaxnreg `{}`", inst.full_mnemonic()),
                ));
            }
            let regs = self.extract_last_u32_imm(inst, env).ok_or_else(|| {
                LowerError::contract(line, "setmaxnreg requires a constant register count")
            })?;
            out.push(CoreStmt::Inst {
                site_id,
                inst: CoreInst::SetMaxNReg { regs, is_inc },
            });
            return Ok(());
        }

        // 5. Fence (`fence.mbarrier_init`, `fence.proxy.async[.shared::cta|cluster]`, `fence.proxy.alias`, or memory fence).
        if op == "fence" {
            if inst.has_modifier("mbarrier_init") {
                out.push(CoreStmt::Inst {
                    site_id,
                    inst: CoreInst::MbarrierInitFence,
                });
            } else if inst.has_modifier("proxy") && inst.has_modifier("alias") {
                out.push(CoreStmt::Inst {
                    site_id,
                    inst: CoreInst::FenceProxyAlias,
                });
            } else if inst.has_modifier("proxy")
                && inst.has_modifier("async")
                && !inst.has_modifier("global")
            {
                out.push(CoreStmt::Inst {
                    site_id,
                    inst: CoreInst::FenceProxyAsyncShared,
                });
            }
            return Ok(());
        }

        // 6. `elect.sync dst_reg|dst_pred, membermask;`
        if op == "elect" {
            if !inst.has_modifier("sync") {
                return Err(LowerError::sync(
                    line,
                    format!("unsupported elect variant `{}`", inst.full_mnemonic()),
                ));
            }
            let mask = self.extract_last_u32_imm(inst, env).ok_or_else(|| {
                LowerError::sync(line, "elect.sync requires a constant 32-bit membermask")
            })?;
            if mask == 0 || (env.active_lanes_mask & mask) != mask {
                return Err(LowerError::sync(
                    line,
                    format!(
                        "elect.sync membermask 0x{mask:08x} is not a non-empty subset of active lanes 0x{:08x}",
                        env.active_lanes_mask
                    ),
                ));
            }
            let elected_lane = i64::from(mask.trailing_zeros());
            let elected_pred = PredVal::Cmp(LinearCmp {
                lhs: expr_var(self.laneid_var, VarScope::ThreadLocal),
                op: CmpOp::Eq,
                rhs: expr_const(elected_lane),
            });
            match inst.operands.first() {
                Some(Operand::DualReg(r_mask, p_elect)) => {
                    if r_mask != "_" {
                        env.regs.insert(
                            r_mask.clone(),
                            SymVal::Linear {
                                expr: expr_const(i64::from(mask)),
                                width: AddrWidth::U64Offset,
                            },
                        );
                    }
                    if p_elect != "_" {
                        env.preds.insert(p_elect.clone(), elected_pred);
                    }
                }
                Some(Operand::Reg(p_elect)) => {
                    env.preds.insert(p_elect.clone(), elected_pred);
                }
                _ => {
                    return Err(LowerError::sync(
                        line,
                        "elect.sync missing destination register/predicate operand",
                    ));
                }
            }
            return Ok(());
        }

        // 7. `vote.sync.{any,all,uni,ballot}`
        if op == "vote" {
            if !inst.has_modifier("sync") {
                return Err(LowerError::sync(
                    line,
                    format!(
                        "non-sync vote `{}` is forbidden on Blackwell ITS",
                        inst.full_mnemonic()
                    ),
                ));
            }
            if !(inst.has_modifier("any")
                || inst.has_modifier("all")
                || inst.has_modifier("uni")
                || inst.has_modifier("ballot"))
            {
                return Err(LowerError::sync(
                    line,
                    format!("unsupported vote mode `{}`", inst.full_mnemonic()),
                ));
            }
            let membermask = self.extract_last_u32_imm(inst, env).ok_or_else(|| {
                LowerError::sync(line, "vote.sync requires a constant 32-bit membermask")
            })?;
            out.push(CoreStmt::Inst {
                site_id,
                inst: CoreInst::ShflSync {
                    membermask,
                    active_lanes_mask: env.active_lanes_mask,
                    subwarp_width: 32,
                },
            });
            let pred_v = self.eval_pred_op(inst.operands.get(1), env);
            let dst_scope = if pred_v.is_cta_uniform() {
                pred_v.scope()
            } else {
                VarScope::ThreadLocal
            };
            if let Some(dst) = inst.operands.first() {
                env.invalidate_dst(dst, dst_scope);
            }
            return Ok(());
        }

        // 8. `mbarrier.*` family (bare `try_wait` outside spin-loop is strictly forbidden!).
        if op == "mbarrier" {
            return self.lower_mbarrier(inst, env, out, in_mbarrier_spin);
        }

        // 9. `cp.async.*` and `cp.async.bulk.*` (TMA) family.
        if op == "cp" {
            if !inst.has_modifier("async") {
                return Err(LowerError::contract(
                    line,
                    format!(
                        "unsupported cp variant `{}` in canonical PTX",
                        inst.full_mnemonic()
                    ),
                ));
            }
            return self.lower_cp_async(inst, env, out);
        }

        // 10. `ld.*`, `st.*`, `multimem.*`, `call` (declared RDC extern transport), and commutative `atom.*` / `red.*`.
        if op == "ld" {
            return self.lower_load(inst, env, out);
        }
        if op == "st" {
            return self.lower_store(inst, env, out);
        }
        if op == "multimem" {
            return self.lower_multimem(inst, env, out);
        }
        if op == "call" {
            return self.lower_extern_transport_call(inst, env, out);
        }
        if op == "atom" || op == "red" {
            return self.lower_atomic(inst, env, out);
        }

        // 11. `discard.global.L2 [ptr], size` (validate writable global target without fake write).
        if op == "discard" {
            if !inst.has_modifier("global") {
                return Err(LowerError::contract(
                    line,
                    format!(
                        "unsupported discard address space `{}`",
                        inst.full_mnemonic()
                    ),
                ));
            }
            let Some(addr_op) = inst.operands.first() else {
                return Err(LowerError::memory(line, "discard missing address operand"));
            };
            let SymVal::GlobalPtr { buf_id, .. } = self.eval_operand(addr_op, env) else {
                return Err(LowerError::memory(
                    line,
                    format!(
                        "discard address `{addr_op}` does not derive from a declared global buffer"
                    ),
                ));
            };
            let Some(meta) = self.buffers_by_id.get(&buf_id) else {
                return Err(LowerError::memory(
                    line,
                    "discard targets unknown global buffer",
                ));
            };
            if !matches!(meta.access, BufferAccess::Out | BufferAccess::InOut) {
                return Err(LowerError::memory(
                    line,
                    format!("discard targets read-only buffer `{}`", meta.name),
                ));
            }
            let size = inst
                .operands
                .get(1)
                .and_then(|o| self.sym_as_linear(&self.eval_operand(o, env)))
                .and_then(|(e, _)| expr_as_const(&e))
                .and_then(|v| u32::try_from(v).ok());
            if !size.is_some_and(|s| s > 0 && s % 128 == 0) {
                return Err(LowerError::contract(
                    line,
                    "discard.global.L2 requires a positive 128-byte-multiple constant size",
                ));
            }
            return Ok(());
        }

        // 12. `shfl.sync.*`
        if op == "shfl" {
            if !inst.has_modifier("sync") {
                return Err(LowerError::sync(
                    line,
                    format!(
                        "non-sync shuffle `{}` is forbidden on Blackwell ITS",
                        inst.full_mnemonic()
                    ),
                ));
            }
            let membermask = self.extract_last_u32_imm(inst, env).ok_or_else(|| {
                LowerError::sync(line, "shfl.sync requires a constant 32-bit membermask")
            })?;
            let subwarp_width = self.extract_shfl_subwarp_width(inst, env)?;
            out.push(CoreStmt::Inst {
                site_id,
                inst: CoreInst::ShflSync {
                    membermask,
                    active_lanes_mask: env.active_lanes_mask,
                    subwarp_width,
                },
            });
            if let Some(dst) = inst.operands.first() {
                env.invalidate_dst(dst, VarScope::ThreadLocal);
            }
            return Ok(());
        }

        // 13. `ldmatrix.sync.aligned.*` and `stmatrix.sync.aligned.*`
        if op == "ldmatrix" {
            return self.lower_ldmatrix(inst, env, out);
        }
        if op == "stmatrix" {
            return self.lower_stmatrix(inst, env, out);
        }

        // 14. `mma.sync.aligned.*` and Hopper `wgmma.*`
        if op == "mma" {
            return self.lower_mma(inst, env, out);
        }
        if op == "wgmma" {
            return self.lower_wgmma(inst, env, out);
        }

        // 15. `mapa.shared::cluster` (fail-closed target rank lowering & bounds check in core).
        if op == "mapa" {
            return self.lower_mapa(inst, env, out);
        }

        // 16. `createpolicy` (CUDA L2 cache-hint policy — unsafe pre-CUDA 13.4).
        if op == "createpolicy" {
            if inst.modifiers.iter().any(|m| m.contains("L2::evict_first")) {
                if self.launch.cuda_minor_version < 4 {
                    return Err(LowerError::contract(
                        line,
                        "createpolicy L2::evict_first is unsafe before CUDA 13.4",
                    ));
                }
                if let Some(Operand::Reg(dst)) = inst.operands.first() {
                    env.regs.insert(dst.clone(), SymVal::CachePolicyEvictFirst);
                }
                return Ok(());
            }
            return Err(LowerError::contract(
                line,
                format!("unsupported createpolicy `{}`", inst.full_mnemonic()),
            ));
        }

        // 17. Strict pure-ALU allowlist (ANY other opcode fails closed!).
        if is_allowed_pure_alu(op) {
            self.update_dataflow(inst, env, out);
            return Ok(());
        }

        Err(LowerError::contract(
            line,
            format!(
                "instruction `{}` is outside the canonical sm_90/sm_120 PTX subset",
                inst.full_mnemonic()
            ),
        ))
    }

    pub(super) fn lower_mbarrier(
        &mut self,
        inst: &PtxInst,
        env: &mut SymEnv,
        out: &mut Vec<CoreStmt>,
        in_mbarrier_spin: bool,
    ) -> Result<(), LowerError> {
        let site_id = inst.site_id;
        let line = inst.line;
        if inst.has_modifier("init") {
            let (region_id, byte_offset, _, _) =
                self.resolve_shared_addr_op(inst.operands.first(), env, line)?;
            let arrive_cnt = inst
                .operands
                .get(1)
                .and_then(|o| self.sym_as_linear(&self.eval_operand(o, env)))
                .and_then(|(e, _)| expr_as_const(&e));
            let max_cnt = i64::from(self.launch.block_threads().max(1));
            let Some(cnt) = arrive_cnt.filter(|&c| c >= 1 && c <= max_cnt) else {
                return Err(LowerError::sync(
                    line,
                    format!(
                        "canonical mbarrier.init requires constant arrive count in 1..={max_cnt}"
                    ),
                ));
            };
            let mb_id = self.alloc_mbarrier_id(region_id, &byte_offset, line)?;
            if let Some(const_off) = expr_as_const(&byte_offset) {
                self.mbarrier_expected_arrivals
                    .insert((region_id, const_off), cnt as u32);
            }
            // Never overwrite the base register's `SharedPtr`! Other offsets from the same base stay distinct.
            out.push(CoreStmt::Inst {
                site_id,
                inst: CoreInst::MbarrierInit {
                    mb_id,
                    region_id,
                    byte_offset,
                    span_bytes: 8,
                    expected_arrivals: cnt as u32,
                },
            });
            return Ok(());
        }
        if inst.has_modifier("arrive") && inst.has_modifier("expect_tx") {
            let addr_op = inst
                .operands
                .iter()
                .find(|o| matches!(o, Operand::Mem { .. }))
                .or_else(|| inst.operands.get(1));
            let (region_id, byte_offset, _, _) = self.resolve_shared_addr_op(addr_op, env, line)?;
            let mb_id = self.alloc_mbarrier_id(region_id, &byte_offset, line)?;
            let tx_bytes = self.extract_last_u32_imm(inst, env).ok_or_else(|| {
                LowerError::sync(
                    line,
                    "mbarrier.arrive.expect_tx requires a constant byte count",
                )
            })?;
            out.push(CoreStmt::Inst {
                site_id,
                inst: CoreInst::MbarrierArriveExpectTx { mb_id, tx_bytes },
            });
            return Ok(());
        }
        if inst.has_modifier("arrive") {
            let addr_op = inst
                .operands
                .iter()
                .find(|o| matches!(o, Operand::Mem { .. }))
                .or_else(|| inst.operands.get(1));
            let (region_id, byte_offset, _, _) = self.resolve_shared_addr_op(addr_op, env, line)?;
            let mb_id = self.alloc_mbarrier_id(region_id, &byte_offset, line)?;
            let count = if inst.operands.len() >= 3 {
                self.extract_last_u32_imm(inst, env).ok_or_else(|| {
                    LowerError::sync(
                        line,
                        "mbarrier.arrive with explicit count requires a constant count",
                    )
                })?
            } else {
                1
            };
            if let Some(Operand::Reg(dst)) = inst.operands.first()
                && dst != "_"
            {
                env.invalidate_dst(&Operand::Reg(dst.clone()), VarScope::ThreadLocal);
            }
            out.push(CoreStmt::Inst {
                site_id,
                inst: CoreInst::MbarrierArrive { mb_id, count },
            });
            return Ok(());
        }
        if inst.has_modifier("try_wait") {
            if !in_mbarrier_spin {
                return Err(LowerError::sync(
                    line,
                    "bare mbarrier.try_wait outside a verified spin-wait loop is forbidden",
                ));
            }
            let addr_op = inst
                .operands
                .iter()
                .find(|o| matches!(o, Operand::Mem { .. }))
                .or_else(|| inst.operands.get(1));
            let (region_id, byte_offset, _, _) = self.resolve_shared_addr_op(addr_op, env, line)?;
            let mb_id = self.alloc_mbarrier_id(region_id, &byte_offset, line)?;
            let parity = match inst.operands.get(2).map(|o| self.eval_operand(o, env)) {
                Some(SymVal::ParityToggle { flipped: false, .. }) => ParityMode::Toggle,
                Some(SymVal::ParityToggle { flipped: true, .. }) => ParityMode::ToggleInverted,
                Some(SymVal::Linear { expr, .. }) => match expr_as_const(&expr) {
                    Some(0) => ParityMode::Fixed(0),
                    Some(1) => ParityMode::Fixed(1),
                    None if matches!(
                        expr_scope(&expr),
                        VarScope::WorldUniform | VarScope::CtaUniform | VarScope::WarpgroupUniform
                    ) && self
                        .var_table
                        .expr_bounds(&expr)
                        .is_some_and(|(lo, hi)| lo >= 0 && hi <= 1) =>
                    {
                        if expr.constant == 1 && expr.terms.len() == 1 && expr.terms[0].coeff == -1
                        {
                            ParityMode::ToggleInverted
                        } else {
                            ParityMode::Toggle
                        }
                    }
                    _ => {
                        return Err(LowerError::sync(
                            line,
                            "mbarrier.try_wait.parity requires constant 0/1 or loop-toggled parity",
                        ));
                    }
                },
                _ => {
                    return Err(LowerError::sync(
                        line,
                        "mbarrier.try_wait.parity has non-canonical parity operand",
                    ));
                }
            };
            if let Some(Operand::Reg(p)) = inst.operands.first() {
                let p_scope = if expr_scope(&byte_offset) == VarScope::WarpgroupUniform {
                    VarScope::WarpgroupUniform
                } else {
                    VarScope::WorldUniform
                };
                env.preds
                    .insert(p.clone(), PredVal::Opaque { scope: p_scope });
            }
            out.push(CoreStmt::Inst {
                site_id,
                inst: CoreInst::MbarrierTryWait { mb_id, parity },
            });
            return Ok(());
        }
        Err(LowerError::sync(
            line,
            format!("unsupported mbarrier variant `{}`", inst.full_mnemonic()),
        ))
    }

    fn lower_extern_transport_call(
        &mut self,
        inst: &PtxInst,
        env: &mut SymEnv,
        out: &mut Vec<CoreStmt>,
    ) -> Result<(), LowerError> {
        let site_id = inst.site_id;
        let line = inst.line;
        let Some((callee_idx, callee_name)) =
            inst.operands.iter().enumerate().find_map(|(i, op)| {
                if let Operand::Ident(name) = op {
                    Some((i, name.as_str()))
                } else {
                    None
                }
            })
        else {
            return Err(LowerError::contract(
                line,
                format!("malformed external call `{}`", inst.full_mnemonic()),
            ));
        };
        let Some(contract) = self.extern_transports.get(callee_name).cloned() else {
            return Err(LowerError::contract(
                line,
                format!("undeclared external transport call `{callee_name}`"),
            ));
        };
        let args: &[Operand] = match inst.operands.get(callee_idx + 1) {
            Some(Operand::Tuple(items)) => items.as_slice(),
            Some(single) => std::slice::from_ref(single),
            None => &[],
        };

        match contract {
            ExternTransportContract::Quiet => {
                out.push(CoreStmt::Inst {
                    site_id,
                    inst: CoreInst::RemotePutWait,
                });
            }
            ExternTransportContract::PutNbi {
                dst_buf,
                dst_rank_arg,
                dst_byte_off_arg,
                src_ptr_arg,
                bytes_arg,
            } => {
                let Some(&dst_buf_id) = self.buf_id_by_name.get(&dst_buf) else {
                    return Err(LowerError::contract(
                        line,
                        format!(
                            "extern transport `{callee_name}` references unknown OpSpec buffer `{dst_buf}`"
                        ),
                    ));
                };
                let bytes_op = args.get(bytes_arg).ok_or_else(|| {
                    LowerError::contract(
                        line,
                        format!("extern transport `{callee_name}` missing bytes arg {bytes_arg}"),
                    )
                })?;
                let width_bytes = self
                    .sym_as_linear(&self.eval_operand(bytes_op, env))
                    .and_then(|(e, _)| expr_as_const(&e))
                    .and_then(|v| u32::try_from(v).ok())
                    .filter(|&v| v > 0)
                    .ok_or_else(|| {
                        LowerError::contract(
                            line,
                            format!(
                                "extern transport `{callee_name}` requires a positive constant byte count"
                            ),
                        )
                    })?;
                let src_op = args.get(src_ptr_arg).ok_or_else(|| {
                    LowerError::contract(
                        line,
                        format!(
                            "extern transport `{callee_name}` missing src_ptr arg {src_ptr_arg}"
                        ),
                    )
                })?;
                let src_sym = self.eval_operand(src_op, env);
                let src_is_cross_rank = matches!(
                    &src_sym,
                    SymVal::GlobalPtr {
                        is_cross_rank: true,
                        ..
                    }
                );
                if !matches!(src_sym, SymVal::GlobalPtr { .. }) {
                    return Err(LowerError::memory(
                        line,
                        format!(
                            "extern transport `{callee_name}` source pointer `{src_op}` does not derive from a global buffer"
                        ),
                    ));
                }
                let (src_buf_id, _, _, src_coords, src_w_elems, src_addr_w, _) =
                    self.decompose_global_ptr(Some(src_sym), width_bytes);
                let src_core_coords: Vec<LinearExpr> =
                    src_coords.iter().rev().map(LinearExpr::duplicate).collect();
                out.push(CoreStmt::Inst {
                    site_id,
                    inst: CoreInst::GlobalLoad {
                        buf_id: src_buf_id,
                        coords: src_core_coords,
                        width_elems: src_w_elems,
                        addr_width: src_addr_w,
                        cache_hint: CacheHint::None,
                        is_multimem_reduce: false,
                        is_cross_rank: src_is_cross_rank,
                    },
                });

                let rank_op = args.get(dst_rank_arg).ok_or_else(|| {
                    LowerError::contract(
                        line,
                        format!(
                            "extern transport `{callee_name}` missing dst_rank arg {dst_rank_arg}"
                        ),
                    )
                })?;
                let (dst_rank, rank_w) = self
                    .sym_as_linear(&self.eval_operand(rank_op, env))
                    .ok_or_else(|| {
                        LowerError::memory(
                            line,
                            format!(
                                "extern transport `{callee_name}` dst_rank `{rank_op}` is non-affine"
                            ),
                        )
                    })?;
                let off_op = args.get(dst_byte_off_arg).ok_or_else(|| {
                    LowerError::contract(
                        line,
                        format!(
                            "extern transport `{callee_name}` missing dst_byte_off arg {dst_byte_off_arg}"
                        ),
                    )
                })?;
                let (dst_byte_off, off_w) = self
                    .sym_as_linear(&self.eval_operand(off_op, env))
                    .ok_or_else(|| {
                        LowerError::memory(
                            line,
                            format!(
                                "extern transport `{callee_name}` dst_byte_off `{off_op}` is non-affine"
                            ),
                        )
                    })?;
                let dst_sym = SymVal::GlobalPtr {
                    buf_id: dst_buf_id,
                    byte_offset: Some(dst_byte_off),
                    row_col: None,
                    nd_coords: None,
                    addr_width: crate::ptx::sym::combine_width(rank_w, off_w),
                    slot_expr: None,
                    rank_coord: Some(dst_rank),
                    is_multicast: false,
                    is_cross_rank: true,
                };
                let (buf_id, row, col, coords, width_elems, addr_width, slot_expr) =
                    self.decompose_global_ptr(Some(dst_sym), width_bytes);
                let core_coords: Vec<LinearExpr> =
                    coords.iter().rev().map(LinearExpr::duplicate).collect();
                let buf_name = self
                    .buffers_by_id
                    .get(&buf_id)
                    .map(|m| m.name.clone())
                    .unwrap_or_default();
                self.sites.global_sites.insert(
                    site_id,
                    GlobalSiteMeta {
                        buf_id,
                        buf_name,
                        row: row.duplicate(),
                        col: col.duplicate(),
                        coords,
                        linear_elem_offset: None,
                        width_elems,
                        width_bytes,
                        guards: self.path_guards.iter().map(LinearCmp::duplicate).collect(),
                        is_store: true,
                        is_multimem_reduce: false,
                        broadcast_rank_axis: false,
                    },
                );
                out.push(CoreStmt::Inst {
                    site_id,
                    inst: CoreInst::GlobalStore {
                        buf_id,
                        coords: core_coords,
                        width_elems,
                        addr_width,
                        atomic: None,
                        slot_expr,
                        store_mode: GlobalStoreMode::AsyncRemotePut,
                        is_cross_rank: true,
                    },
                });
            }
        }

        if callee_idx > 0
            && let Some(ret_op) = inst.operands.first()
        {
            env.invalidate_dst(ret_op, VarScope::ThreadLocal);
        }
        Ok(())
    }

    pub(super) fn extract_last_u32_imm(&self, inst: &PtxInst, env: &SymEnv) -> Option<u32> {
        let op = inst.operands.last()?;
        let (e, _) = self.sym_as_linear(&self.eval_operand(op, env))?;
        let v = expr_as_const(&e)?;
        if v >= 0 && v <= i64::from(u32::MAX) {
            Some(v as u32)
        } else if v >= i64::from(i32::MIN) && v < 0 {
            Some((v as i32) as u32)
        } else {
            None
        }
    }

    fn extract_shfl_subwarp_width(&self, inst: &PtxInst, env: &SymEnv) -> Result<u32, LowerError> {
        let Some(op) = inst.operands.get(3) else {
            return Err(LowerError::sync(
                inst.line,
                "shfl.sync missing clamp/segmask operand",
            ));
        };
        let Some((e, _)) = self.sym_as_linear(&self.eval_operand(op, env)) else {
            return Err(LowerError::sync(
                inst.line,
                "shfl.sync requires a constant clamp/segmask operand",
            ));
        };
        let Some(c) = expr_as_const(&e) else {
            return Err(LowerError::sync(
                inst.line,
                "shfl.sync requires a constant clamp/segmask operand",
            ));
        };
        let segmask = ((c >> 8) & 0x1f) as u32;
        Ok(32u32.saturating_sub(segmask))
    }
}
