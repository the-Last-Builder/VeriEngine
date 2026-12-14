//! Structured reducible CFG region lowering, loop induction discovery, and branch lifting.

use super::dataflow::{collect_dst_names, is_integer_ptx_inst, push_pred_guards};
use super::memory::parse_mem_scope;
use super::{LoopHeaderMeta, LowerCtx, LowerError};
use crate::ptx::ast::{Operand, PtxInst, ptx_load_store_bytes};
use crate::ptx::cfg::{BasicBlock, CanonicalLoopShape, Cfg, Terminator, inst_at};
use crate::ptx::sym::{
    PredVal, SymEnv, SymVal, VarKind, VarUniformity, expr_add, expr_as_const, expr_const,
    expr_div_exact, expr_scale, expr_scope, expr_sub, expr_var, flip_cmp_op,
    fold_bounded_eq_conjunction, join_sym_envs_with_cond, sym_scope_opt,
};
use std::collections::{BTreeMap, BTreeSet};
use verikernel_core::ir::{
    AtomicScope, BranchCond, CmpOp, CoreInst, CoreStmt, CrossRankSyncKind, LinearCmp, LinearExpr,
    LinearTerm, LoopBound, LoopKind, TmaGlobalSpan, VarScope, WgmmaOperandA,
};

impl<'a> LowerCtx<'a> {
    fn lower_block_insts(
        &mut self,
        bb: &BasicBlock,
        env: &mut SymEnv,
        out: &mut Vec<CoreStmt>,
    ) -> Result<(), LowerError> {
        for inst in bb.insts(self.entry) {
            if let Some(guard) = &inst.guard {
                let pred = self.eval_pred(guard, env);
                let mut then_env = env.clone();
                then_env.active_lanes_mask = self.refine_lane_mask(&pred, env.active_lanes_mask);
                let mut then_body = Vec::new();
                let gmark = self.path_guards.len();
                push_pred_guards(&pred, &mut self.path_guards);
                self.lower_inst(inst, &mut then_env, &mut then_body, false)?;
                self.path_guards.truncate(gmark);
                if !then_body.is_empty() {
                    self.emit_guarded_if(inst.site_id, &pred, then_body, Vec::new(), out);
                }
                // If guarded `ret`/`exit`, surviving threads satisfy `!pred`.
                if inst.opcode == "ret" || inst.opcode == "exit" {
                    let neg = pred.negated();
                    env.active_lanes_mask = self.refine_lane_mask(&neg, env.active_lanes_mask);
                    push_pred_guards(&neg, &mut self.path_guards);
                } else {
                    // Conservatively join register/predicate updates from the guarded inst.
                    let saved_mask = env.active_lanes_mask;
                    let cond_cmp = match &pred {
                        PredVal::Cmp(c) => Some(c),
                        _ => None,
                    };
                    *env =
                        join_sym_envs_with_cond(env, &then_env, env, cond_cmp, &mut self.var_table);
                    env.active_lanes_mask = saved_mask;
                }
            } else {
                self.lower_inst(inst, env, out, false)?;
            }
        }
        Ok(())
    }

    /// Recursively lowers reducible CFG region `[start_bb .. stop_bb)` into structured `Vec<CoreStmt>`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn lower_region(
        &mut self,
        cfg: &Cfg,
        mut cur: usize,
        stop: Option<usize>,
        active_loops: &BTreeSet<usize>,
        env: &mut SymEnv,
        out: &mut Vec<CoreStmt>,
        depth: usize,
    ) -> Result<(), LowerError> {
        if depth > 64 {
            return Err(LowerError::contract(
                1,
                "control-flow nesting exceeds canonical depth limit (64)",
            ));
        }
        let region_guard_mark = self.path_guards.len();
        let mut visited_in_region = BTreeSet::new();
        while Some(cur) != stop {
            if !visited_in_region.insert(cur) {
                self.path_guards.truncate(region_guard_mark);
                return Err(LowerError::contract(
                    1,
                    format!("unexpected cycle revisit at basic block {cur}"),
                ));
            }

            // 1. Check if `cur` is a natural loop header not yet entered.
            if let Some(loop_nodes) = cfg.loops.get(&cur)
                && !active_loops.contains(&cur)
            {
                if let Some(CanonicalLoopShape::MbarrierSpin {
                    try_wait_stmt,
                    setup_stmts,
                    exit_bb,
                }) = cfg.loop_shapes.get(&cur)
                {
                    for &sidx in setup_stmts {
                        if let Some(setup) = inst_at(self.entry, sidx) {
                            let mut scratch = Vec::new();
                            self.update_dataflow(setup, env, &mut scratch);
                        }
                    }
                    if let Some(try_wait) = inst_at(self.entry, *try_wait_stmt) {
                        self.lower_mbarrier(try_wait, env, out, true)?;
                    }
                    cur = *exit_bb;
                    continue;
                }
                if let Some(CanonicalLoopShape::FlagAcquireSpin {
                    load_stmt,
                    setup_stmts,
                    compare_stmts,
                    exit_bb,
                }) = cfg.loop_shapes.get(&cur)
                {
                    let load_stmt = *load_stmt;
                    let setup_stmts = setup_stmts.clone();
                    let compare_stmts = compare_stmts.clone();
                    let exit_bb = *exit_bb;
                    self.lower_flag_acquire_spin(
                        cfg,
                        cur,
                        load_stmt,
                        &setup_stmts,
                        &compare_stmts,
                        env,
                        out,
                    )?;
                    cur = exit_bb;
                    continue;
                }
                let exit_bb = self.lower_natural_loop(
                    cfg,
                    cur,
                    loop_nodes,
                    active_loops,
                    env,
                    out,
                    depth + 1,
                )?;
                cur = exit_bb;
                continue;
            }

            // 2. Lower non-terminator instructions in `cur`.
            let bb = &cfg.blocks[cur];
            self.lower_block_insts(bb, env, out)?;

            // 3. Follow terminator.
            match &bb.term {
                Terminator::Ret | Terminator::Exit => break,
                Terminator::Fallthrough(nxt) | Terminator::Goto(nxt) => {
                    if cfg.back_edges.contains(&(cur, *nxt)) {
                        break;
                    }
                    cur = *nxt;
                }
                Terminator::CondBranch {
                    guard,
                    line,
                    target,
                    fallthrough,
                } => {
                    let pred = self.eval_pred(guard, env);
                    let merge = cfg.immediate_postdom(cur);
                    let branch_stop = match (merge, stop) {
                        (Some(m), Some(s)) => {
                            if cfg.dag_postdom[m].contains(&s) {
                                Some(m)
                            } else {
                                Some(s)
                            }
                        }
                        (Some(m), None) => Some(m),
                        (None, s) => s,
                    };

                    let is_wg_if = {
                        let bc = pred_to_branch_cond(&pred);
                        bc.is_warpgroup_uniform() && !bc.is_cta_uniform()
                    };
                    let saved_wg_ctx = self.wg_partition_ctx;
                    let wg_root_id = if is_wg_if {
                        Some(match saved_wg_ctx {
                            Some((root, _)) => root,
                            None => {
                                let r = self.next_wg_root_if_id;
                                self.next_wg_root_if_id += 1;
                                r
                            }
                        })
                    } else {
                        None
                    };

                    let gmark = self.path_guards.len();
                    let mut then_env = env.clone();
                    then_env.active_lanes_mask =
                        self.refine_lane_mask(&pred, env.active_lanes_mask);
                    let mut then_body = Vec::new();
                    push_pred_guards(&pred, &mut self.path_guards);
                    if let Some(root_id) = wg_root_id {
                        let arm_id = self.next_wg_arm_id;
                        self.next_wg_arm_id += 1;
                        self.wg_partition_ctx = Some((root_id, arm_id));
                    }
                    let then_res = self.lower_region(
                        cfg,
                        *target,
                        branch_stop,
                        active_loops,
                        &mut then_env,
                        &mut then_body,
                        depth + 1,
                    );
                    self.wg_partition_ctx = saved_wg_ctx;
                    self.path_guards.truncate(gmark);
                    then_res?;

                    let neg_pred = pred.negated();
                    let mut else_env = env.clone();
                    else_env.active_lanes_mask =
                        self.refine_lane_mask(&neg_pred, env.active_lanes_mask);
                    let mut else_body = Vec::new();
                    push_pred_guards(&neg_pred, &mut self.path_guards);
                    if let Some(root_id) = wg_root_id {
                        let arm_id = self.next_wg_arm_id;
                        self.next_wg_arm_id += 1;
                        self.wg_partition_ctx = Some((root_id, arm_id));
                    }
                    let else_res = self.lower_region(
                        cfg,
                        *fallthrough,
                        branch_stop,
                        active_loops,
                        &mut else_env,
                        &mut else_body,
                        depth + 1,
                    );
                    self.wg_partition_ctx = saved_wg_ctx;
                    self.path_guards.truncate(gmark);
                    else_res?;

                    let then_rets = body_always_returns(&then_body);
                    let else_rets = body_always_returns(&else_body);
                    self.emit_guarded_if(*line, &pred, then_body, else_body, out);

                    if then_rets && !else_rets {
                        *env = else_env;
                        push_pred_guards(&neg_pred, &mut self.path_guards);
                    } else if !then_rets && else_rets {
                        *env = then_env;
                        push_pred_guards(&pred, &mut self.path_guards);
                    } else {
                        let cond_cmp = match &pred {
                            PredVal::Cmp(c) => Some(c),
                            _ => None,
                        };
                        *env = join_sym_envs_with_cond(
                            env,
                            &then_env,
                            &else_env,
                            cond_cmp,
                            &mut self.var_table,
                        );
                    }
                    match branch_stop {
                        Some(m) => cur = m,
                        None => break,
                    }
                }
            }
        }
        self.path_guards.truncate(region_guard_mark);
        Ok(())
    }

    fn link_ring_stage_to_iv(&mut self, b: &LoopBound, s0: u32, n_stages: i64, init_val: i64) {
        if n_stages < 2 {
            return;
        }
        let iv_uniformity = self
            .var_table
            .get(b.iv_var_id)
            .map(|v| v.uniformity)
            .unwrap_or(VarUniformity::Thread);
        if iv_uniformity > VarUniformity::Cta {
            return;
        }
        let Some(n_step) = b.step.checked_mul(n_stages) else {
            return;
        };
        let q_id = self
            .var_table
            .fresh("loop_stage_q", iv_uniformity, Some(0), None, None);
        let q_expr = expr_var(q_id, b.iv_scope);
        let s0_expr = expr_var(s0, VarScope::WorldUniform);
        let rem_expr = if init_val == 0 {
            s0_expr
        } else {
            let r_id = self.var_table.intern_ite(
                "loop_stage_rem",
                VarUniformity::Cta,
                Some(0),
                Some(n_stages - 1),
                LinearCmp {
                    lhs: s0_expr.duplicate(),
                    op: CmpOp::Ge,
                    rhs: expr_const(init_val),
                },
                expr_sub(&s0_expr, &expr_const(init_val)),
                expr_add(&s0_expr, &expr_const(n_stages - init_val)),
            );
            expr_var(r_id, VarScope::WorldUniform)
        };
        let rhs = expr_add(
            &expr_add(&b.init, &expr_scale(&q_expr, n_step)),
            &expr_scale(&rem_expr, b.step),
        );
        self.var_table
            .add_equality(expr_var(b.iv_var_id, b.iv_scope), rhs);
        if let Some(meta) = self.ring_var_meta.get_mut(&s0) {
            meta.loop_iv = Some((
                b.iv_var_id,
                b.init.duplicate(),
                b.step,
                b.op,
                b.bound.duplicate(),
            ));
        }
    }

    fn link_toggle_to_iv(&mut self, b: &LoopBound, tv: u32, init_val: i64) {
        let iv_uniformity = self
            .var_table
            .get(b.iv_var_id)
            .map(|v| v.uniformity)
            .unwrap_or(VarUniformity::Thread);
        if iv_uniformity > VarUniformity::Cta {
            return;
        }
        let Some(two_step) = b.step.checked_mul(2) else {
            return;
        };
        let q_id = self
            .var_table
            .fresh("loop_toggle_q", iv_uniformity, Some(0), None, None);
        let q_expr = expr_var(q_id, b.iv_scope);
        let tv_expr = expr_var(tv, VarScope::WorldUniform);
        let odd_term = if init_val == 0 {
            expr_scale(&tv_expr, b.step)
        } else {
            expr_scale(&expr_sub(&expr_const(1), &tv_expr), b.step)
        };
        let rhs = expr_add(
            &expr_add(&b.init, &expr_scale(&q_expr, two_step)),
            &odd_term,
        );
        self.var_table
            .add_equality(expr_var(b.iv_var_id, b.iv_scope), rhs);
    }

    fn cmp_provably_true(&self, diff: &LinearExpr, op: CmpOp) -> bool {
        match op {
            CmpOp::Lt => self.var_table.expr_max_val(diff).is_some_and(|mx| mx < 0),
            CmpOp::Le => self.var_table.expr_max_val(diff).is_some_and(|mx| mx <= 0),
            CmpOp::Gt => self.var_table.expr_min_val(diff).is_some_and(|mn| mn > 0),
            CmpOp::Ge => self.var_table.expr_min_val(diff).is_some_and(|mn| mn >= 0),
            CmpOp::Eq => expr_as_const(diff) == Some(0),
            CmpOp::Ne => {
                self.var_table.expr_max_val(diff).is_some_and(|mx| mx < 0)
                    || self.var_table.expr_min_val(diff).is_some_and(|mn| mn > 0)
            }
        }
    }

    fn cmp_provably_false(&self, diff: &LinearExpr, op: CmpOp) -> bool {
        self.cmp_provably_true(diff, op.negate())
    }

    fn path_guards_imply_cmp(&self, diff: &LinearExpr, op: CmpOp) -> bool {
        let neg_diff = expr_scale(diff, -1);
        for g in &self.path_guards {
            let gd = expr_sub(&g.lhs, &g.rhs);
            let same_dir = gd == *diff && cmp_op_implies(g.op, op);
            let flip_dir = gd == neg_diff && cmp_op_implies(flip_cmp_op(g.op), op);
            if same_dir || flip_dir {
                return true;
            }
            // `x != 0` with `x >= 0` implies `x > 0` (i.e. `-x < 0`).
            if matches!(g.op, CmpOp::Ne) && self.var_table.expr_is_provably_nonneg(&gd) {
                if gd == *diff && matches!(op, CmpOp::Gt | CmpOp::Ge | CmpOp::Ne) {
                    return true;
                }
                if gd == neg_diff && matches!(op, CmpOp::Lt | CmpOp::Le | CmpOp::Ne) {
                    return true;
                }
            }
        }
        false
    }

    fn should_attach_do_while_body_guard(
        &self,
        b: &LoopBound,
        bg: &LinearCmp,
        loop_body: &[CoreStmt],
    ) -> bool {
        if matches!(b.op, CmpOp::Ne) {
            return true;
        }
        let lhs_init = expr_scale(&b.init, b.iv_coeff);
        let diff = expr_sub(&lhs_init, &bg.rhs);
        if self.cmp_provably_false(&diff, bg.op) {
            return false;
        }
        if self.cmp_provably_true(&diff, bg.op) || self.path_guards_imply_cmp(&diff, bg.op) {
            return true;
        }
        stmts_mention_var(loop_body, b.iv_var_id)
    }

    fn patch_loop_site_guards(&mut self, stmts: &[CoreStmt], bg: &LinearCmp) {
        let mut sids = BTreeSet::new();
        collect_stmt_site_ids(stmts, &mut sids);
        for sid in sids {
            if let Some(m) = self.sites.global_sites.get_mut(&sid) {
                m.guards.push(bg.duplicate());
            }
            if let Some(m) = self.sites.cp_async_sites.get_mut(&sid) {
                m.guards.push(bg.duplicate());
            }
            if let Some(m) = self.sites.tma_sites.get_mut(&sid) {
                m.guards.push(bg.duplicate());
            }
            if let Some(m) = self.sites.atomic_sites.get_mut(&sid) {
                m.guards.push(bg.duplicate());
            }
            if let Some(m) = self.sites.wgmma_sites.get_mut(&sid) {
                m.guards.push(bg.duplicate());
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_natural_loop(
        &mut self,
        cfg: &Cfg,
        header: usize,
        loop_nodes: &BTreeSet<usize>,
        active_loops: &BTreeSet<usize>,
        env: &mut SymEnv,
        out: &mut Vec<CoreStmt>,
        depth: usize,
    ) -> Result<usize, LowerError> {
        let Some(shape) = cfg.loop_shapes.get(&header).cloned() else {
            return Err(LowerError::contract(
                1,
                "natural loop missing validated canonical loop shape",
            ));
        };

        let mut next_active = active_loops.clone();
        next_active.insert(header);

        match shape {
            CanonicalLoopShape::MbarrierSpin {
                try_wait_stmt,
                setup_stmts,
                exit_bb,
            } => {
                for sidx in setup_stmts {
                    if let Some(setup) = inst_at(self.entry, sidx) {
                        let mut scratch = Vec::new();
                        self.update_dataflow(setup, env, &mut scratch);
                    }
                }
                if let Some(try_wait) = inst_at(self.entry, try_wait_stmt) {
                    self.lower_mbarrier(try_wait, env, out, true)?;
                }
                Ok(exit_bb)
            }
            CanonicalLoopShape::FlagAcquireSpin {
                load_stmt,
                setup_stmts,
                compare_stmts,
                exit_bb,
            } => {
                self.lower_flag_acquire_spin(
                    cfg,
                    header,
                    load_stmt,
                    &setup_stmts,
                    &compare_stmts,
                    env,
                    out,
                )?;
                Ok(exit_bb)
            }
            CanonicalLoopShape::PreTested { exit_bb } => {
                let hdr_bb = &cfg.blocks[header];
                let body_start = match &hdr_bb.term {
                    Terminator::CondBranch {
                        target,
                        fallthrough,
                        ..
                    } => {
                        if *target == exit_bb {
                            *fallthrough
                        } else {
                            *target
                        }
                    }
                    _ => {
                        return Err(LowerError::contract(
                            1,
                            "expected pre-tested conditional branch in canonical loop header",
                        ));
                    }
                };

                let prep = self
                    .prepare_loop_induction_env(cfg, header, body_start, loop_nodes, env, false);
                let induction_vars = prep.recorded_ivs;
                let iv_candidates = prep.iv_candidates;
                let all_loop_iv_ids = prep.all_loop_iv_ids;
                let toggle_candidates = prep.toggle_candidates;
                let stage_var_shifts = prep.stage_var_shifts;
                let ring_stage_links = prep.ring_stage_links;
                let trip_var = prep.trip_var;
                let coupled_ivs = prep.coupled_ivs;

                let repr_mark = self.setp_cmp_reprs.len();
                let mut body_env = env.clone();
                // Header instructions were already validated as pure ALU/`setp` by `cfg.rs`.
                for inst in hdr_bb.insts(self.entry) {
                    let mut scratch = Vec::new();
                    self.update_dataflow(inst, &mut body_env, &mut scratch);
                }

                let (site_id, cont_pred, loop_cond) = match &hdr_bb.term {
                    Terminator::CondBranch {
                        guard,
                        line,
                        target,
                        ..
                    } => {
                        let pred = self.eval_pred(guard, &body_env);
                        if *target == exit_bb {
                            let cont = pred.negated();
                            body_env.active_lanes_mask =
                                self.refine_lane_mask(&cont, body_env.active_lanes_mask);
                            let bc = pred_to_branch_cond(&cont);
                            (*line, cont, bc)
                        } else {
                            body_env.active_lanes_mask =
                                self.refine_lane_mask(&pred, body_env.active_lanes_mask);
                            let bc = pred_to_branch_cond(&pred);
                            (*line, pred, bc)
                        }
                    }
                    _ => {
                        self.setp_cmp_reprs.truncate(repr_mark);
                        return Err(LowerError::contract(
                            1,
                            "expected pre-tested conditional branch in canonical loop header",
                        ));
                    }
                };

                let ring_cycles =
                    collect_ring_cycles(&stage_var_shifts, &ring_stage_links, &toggle_candidates);
                let toggle_var = toggle_candidates.first().copied();
                let loop_bound = extract_loop_bound(
                    &cont_pred,
                    &self.setp_cmp_reprs[repr_mark..],
                    &iv_candidates,
                    &all_loop_iv_ids,
                    toggle_var.map(|(v, _)| v),
                    stage_var_shifts,
                );
                self.setp_cmp_reprs.truncate(repr_mark);

                if let Some(b) = &loop_bound {
                    if let Some((tv, init_val)) = toggle_var {
                        self.link_toggle_to_iv(b, tv, init_val);
                    }
                    for &(s0, n_stages, init_val) in &ring_stage_links {
                        self.link_ring_stage_to_iv(b, s0, n_stages, init_val);
                    }
                }
                self.finalize_coupled_loop_ivs(
                    trip_var,
                    &coupled_ivs,
                    loop_bound.as_ref(),
                    LoopKind::While,
                    env,
                );

                let cond_cmp = if loop_cond.when_true.len() == 1 {
                    Some(loop_cond.when_true[0].duplicate())
                } else {
                    None
                };
                self.sites.loop_headers.insert(
                    header,
                    LoopHeaderMeta {
                        header_bb: header,
                        body_entry: body_start,
                        exit_bb,
                        cond: cond_cmp,
                        induction_vars,
                        ring_cycles,
                    },
                );

                let gmark = self.path_guards.len();
                push_pred_guards(&cont_pred, &mut self.path_guards);
                let mut loop_body = Vec::new();
                self.lower_region(
                    cfg,
                    body_start,
                    Some(exit_bb),
                    &next_active,
                    &mut body_env,
                    &mut loop_body,
                    depth + 1,
                )?;
                self.path_guards.truncate(gmark);

                out.push(CoreStmt::Loop {
                    site_id,
                    loop_kind: LoopKind::While,
                    cond: loop_cond,
                    bound: loop_bound,
                    body: loop_body,
                });
                Ok(exit_bb)
            }
            CanonicalLoopShape::BottomTested {
                latch_cond_bb,
                back_edge_src,
                exit_bb,
                header_has_exit: false,
            } => {
                let prep =
                    self.prepare_loop_induction_env(cfg, header, header, loop_nodes, env, true);
                let induction_vars = prep.recorded_ivs;
                let iv_candidates = prep.iv_candidates;
                let all_loop_iv_ids = prep.all_loop_iv_ids;
                let toggle_candidates = prep.toggle_candidates;
                let stage_var_shifts = prep.stage_var_shifts;
                let ring_stage_links = prep.ring_stage_links;
                let trip_var = prep.trip_var;
                let coupled_ivs = prep.coupled_ivs;

                let repr_mark = self.setp_cmp_reprs.len();
                let mut body_env = env.clone();
                let mut loop_body = Vec::new();
                if header != latch_cond_bb {
                    self.lower_region(
                        cfg,
                        header,
                        Some(latch_cond_bb),
                        &next_active,
                        &mut body_env,
                        &mut loop_body,
                        depth + 1,
                    )?;
                }
                self.lower_block_insts(&cfg.blocks[latch_cond_bb], &mut body_env, &mut loop_body)?;

                let continue_target = if back_edge_src == latch_cond_bb {
                    header
                } else {
                    back_edge_src
                };
                let (site_id, cont_pred, loop_cond) = match &cfg.blocks[latch_cond_bb].term {
                    Terminator::CondBranch {
                        guard,
                        line,
                        target,
                        fallthrough,
                    } if (*target == continue_target && *fallthrough == exit_bb)
                        || (*fallthrough == continue_target && *target == exit_bb) =>
                    {
                        let pred = self.eval_pred(guard, &body_env);
                        let cont = if *target == exit_bb {
                            pred.negated()
                        } else {
                            pred
                        };
                        let bc = pred_to_branch_cond(&cont);
                        (*line, cont, bc)
                    }
                    _ => {
                        self.setp_cmp_reprs.truncate(repr_mark);
                        return Err(LowerError::contract(
                            1,
                            "expected conditional latch branch in canonical bottom-tested loop",
                        ));
                    }
                };

                let ring_cycles =
                    collect_ring_cycles(&stage_var_shifts, &ring_stage_links, &toggle_candidates);
                let toggle_var = toggle_candidates.first().copied();
                let mut loop_bound = extract_loop_bound(
                    &cont_pred,
                    &self.setp_cmp_reprs[repr_mark..],
                    &iv_candidates,
                    &all_loop_iv_ids,
                    toggle_var.map(|(v, _)| v),
                    stage_var_shifts,
                );
                self.setp_cmp_reprs.truncate(repr_mark);

                if let Some(ref mut b) = loop_bound {
                    if let Some((tv, init_val)) = toggle_var {
                        self.link_toggle_to_iv(b, tv, init_val);
                    }
                    for &(s0, n_stages, init_val) in &ring_stage_links {
                        self.link_ring_stage_to_iv(b, s0, n_stages, init_val);
                    }
                    if let Some(bg) = verikernel_core::lifting::synthesize_do_while_body_guard(b)
                        && self.should_attach_do_while_body_guard(b, &bg, &loop_body)
                    {
                        self.patch_loop_site_guards(&loop_body, &bg);
                        b.body_guard = Some(bg);
                    }
                }
                self.finalize_coupled_loop_ivs(
                    trip_var,
                    &coupled_ivs,
                    loop_bound.as_ref(),
                    LoopKind::DoWhile,
                    env,
                );

                let cond_cmp = loop_bound
                    .as_ref()
                    .and_then(|b| b.body_guard.as_ref().map(LinearCmp::duplicate))
                    .or_else(|| {
                        if loop_cond.when_true.len() == 1 {
                            Some(loop_cond.when_true[0].duplicate())
                        } else {
                            None
                        }
                    });
                self.sites.loop_headers.insert(
                    header,
                    LoopHeaderMeta {
                        header_bb: header,
                        body_entry: header,
                        exit_bb,
                        cond: cond_cmp,
                        induction_vars,
                        ring_cycles,
                    },
                );

                out.push(CoreStmt::Loop {
                    site_id,
                    loop_kind: LoopKind::DoWhile,
                    cond: loop_cond,
                    bound: loop_bound,
                    body: loop_body,
                });
                Ok(exit_bb)
            }
            CanonicalLoopShape::BottomTested {
                latch_cond_bb,
                exit_bb,
                header_has_exit: true,
                ..
            } => {
                let hdr_bb = &cfg.blocks[header];
                let hdr_body_bb = match &hdr_bb.term {
                    Terminator::CondBranch {
                        target,
                        fallthrough,
                        ..
                    } => {
                        if *target == exit_bb {
                            *fallthrough
                        } else {
                            *target
                        }
                    }
                    _ => {
                        return Err(LowerError::contract(
                            1,
                            "expected conditional branch in bottom-tested loop header with early exit",
                        ));
                    }
                };

                let prep = self.prepare_loop_induction_env(
                    cfg,
                    header,
                    hdr_body_bb,
                    loop_nodes,
                    env,
                    false,
                );
                let induction_vars = prep.recorded_ivs;
                let iv_candidates = prep.iv_candidates;
                let all_loop_iv_ids = prep.all_loop_iv_ids;
                let toggle_candidates = prep.toggle_candidates;
                let stage_var_shifts = prep.stage_var_shifts;
                let ring_stage_links = prep.ring_stage_links;
                let trip_var = prep.trip_var;
                let coupled_ivs = prep.coupled_ivs;

                let repr_mark = self.setp_cmp_reprs.len();
                let mut body_env = env.clone();
                for inst in hdr_bb.insts(self.entry) {
                    let mut scratch = Vec::new();
                    self.update_dataflow(inst, &mut body_env, &mut scratch);
                }

                let (hdr_site_id, hdr_cont_pred, hdr_loop_cond) = match &hdr_bb.term {
                    Terminator::CondBranch {
                        guard,
                        line,
                        target,
                        ..
                    } => {
                        let pred = self.eval_pred(guard, &body_env);
                        let cont = if *target == exit_bb {
                            pred.negated()
                        } else {
                            pred
                        };
                        body_env.active_lanes_mask =
                            self.refine_lane_mask(&cont, body_env.active_lanes_mask);
                        let bc = pred_to_branch_cond(&cont);
                        (*line, cont, bc)
                    }
                    _ => {
                        self.setp_cmp_reprs.truncate(repr_mark);
                        return Err(LowerError::contract(
                            1,
                            "expected conditional branch in bottom-tested loop header",
                        ));
                    }
                };

                let ring_cycles =
                    collect_ring_cycles(&stage_var_shifts, &ring_stage_links, &toggle_candidates);
                let toggle_var = toggle_candidates.first().copied();
                let hdr_bound = extract_loop_bound(
                    &hdr_cont_pred,
                    &self.setp_cmp_reprs[repr_mark..],
                    &iv_candidates,
                    &all_loop_iv_ids,
                    toggle_var.map(|(v, _)| v),
                    stage_var_shifts,
                );
                self.setp_cmp_reprs.truncate(repr_mark);

                let Some(ref bound_ref) = hdr_bound else {
                    return Err(LowerError::sync(
                        hdr_site_id,
                        "bottom-tested loop with early header exit requires a verified linear header loop bound",
                    ));
                };
                if let Some((tv, init_val)) = toggle_var {
                    self.link_toggle_to_iv(bound_ref, tv, init_val);
                }
                for &(s0, n_stages, init_val) in &ring_stage_links {
                    self.link_ring_stage_to_iv(bound_ref, s0, n_stages, init_val);
                }
                self.finalize_coupled_loop_ivs(
                    trip_var,
                    &coupled_ivs,
                    hdr_bound.as_ref(),
                    LoopKind::While,
                    env,
                );

                let gmark = self.path_guards.len();
                push_pred_guards(&hdr_cont_pred, &mut self.path_guards);
                let mut loop_body = Vec::new();
                if hdr_body_bb != latch_cond_bb {
                    self.lower_region(
                        cfg,
                        hdr_body_bb,
                        Some(latch_cond_bb),
                        &next_active,
                        &mut body_env,
                        &mut loop_body,
                        depth + 1,
                    )?;
                }
                self.lower_block_insts(&cfg.blocks[latch_cond_bb], &mut body_env, &mut loop_body)?;
                self.path_guards.truncate(gmark);

                if body_contains_loop_sync(&loop_body) {
                    return Err(LowerError::sync(
                        hdr_site_id,
                        "barrier or async wait inside dual-exit bottom-tested loop is forbidden",
                    ));
                }

                let cond_cmp = if hdr_loop_cond.when_true.len() == 1 {
                    Some(hdr_loop_cond.when_true[0].duplicate())
                } else {
                    None
                };
                self.sites.loop_headers.insert(
                    header,
                    LoopHeaderMeta {
                        header_bb: header,
                        body_entry: hdr_body_bb,
                        exit_bb,
                        cond: cond_cmp,
                        induction_vars,
                        ring_cycles,
                    },
                );

                out.push(CoreStmt::Loop {
                    site_id: hdr_site_id,
                    loop_kind: LoopKind::While,
                    cond: hdr_loop_cond,
                    bound: hdr_bound,
                    body: loop_body,
                });
                Ok(exit_bb)
            }
        }
    }

    fn finalize_coupled_loop_ivs(
        &mut self,
        trip_var: u32,
        coupled_ivs: &[CoupledIvSpec],
        loop_bound: Option<&LoopBound>,
        loop_kind: LoopKind,
        env: &mut SymEnv,
    ) {
        let Some(b) = loop_bound else {
            return;
        };
        let trip_unif = match b.iv_scope {
            VarScope::WorldUniform => VarUniformity::Cta,
            VarScope::CtaUniform => VarUniformity::Rank,
            _ => VarUniformity::Thread,
        };
        self.var_table.set_uniformity(trip_var, trip_unif);
        let trip_expr = expr_var(trip_var, b.iv_scope);

        for spec in coupled_ivs {
            if let Some(iv) = spec.iv_var_id
                && let SymVal::Linear {
                    expr: ref init_e, ..
                }
                | SymVal::WidenedLinear {
                    expr: ref init_e, ..
                } = spec.init_val
            {
                if trip_unif == VarUniformity::Thread {
                    self.var_table.set_uniformity(iv, VarUniformity::Thread);
                }
                let def = expr_add(init_e, &expr_scale(&trip_expr, spec.step));
                self.var_table.set_linear_def(iv, def);
            }
        }

        if let Some(trips) = compute_exact_loop_trips(b, loop_kind, &self.var_table) {
            for spec in coupled_ivs {
                if let Some(post_val) = advance_coupled_sym_val(
                    &spec.init_val,
                    &trips,
                    spec.step,
                    spec.sym_row_step,
                    &self.buffers_by_id,
                ) {
                    env.regs.insert(spec.reg.clone(), post_val);
                }
            }
        }
    }

    fn prepare_loop_induction_env(
        &mut self,
        cfg: &Cfg,
        header: usize,
        body_start: usize,
        loop_nodes: &BTreeSet<usize>,
        env: &mut SymEnv,
        include_header: bool,
    ) -> LoopPrepResult {
        let mut recorded_ivs: BTreeMap<String, (LinearExpr, i64, u32)> = BTreeMap::new();
        let mut iv_candidates: Vec<LoopIvCandidate> = Vec::new();
        let mut ptr_trip_candidates: Vec<LoopIvCandidate> = Vec::new();
        let mut all_loop_iv_ids: BTreeSet<u32> = BTreeSet::new();
        let mut coupled_ivs: Vec<CoupledIvSpec> = Vec::new();
        let trip_var = self.var_table.fresh_with_kind(
            "loop_trip",
            VarKind::LoopTrip,
            VarUniformity::Thread,
            Some(0),
            None,
            None,
        );
        all_loop_iv_ids.insert(trip_var);
        let mut toggle_candidates: Vec<(u32, i64)> = Vec::new();
        let mut step_by_reg: BTreeMap<String, Option<(i64, Option<IvRepr>)>> = BTreeMap::new();
        let mut sym_step_by_reg: BTreeMap<String, Option<String>> = BTreeMap::new();
        let mut parity_toggles: BTreeMap<String, Option<u32>> = BTreeMap::new();
        let mut wrap_parity_candidates: BTreeMap<String, Option<(String, i64)>> = BTreeMap::new();
        let mut ring_mods: BTreeMap<String, Option<i64>> = BTreeMap::new();
        let mut all_modified_regs: BTreeSet<String> = BTreeSet::new();
        let mut all_modified_preds: BTreeSet<String> = BTreeSet::new();
        let mut uncond_only: BTreeMap<String, bool> = BTreeMap::new();

        let uncond_blocks =
            compute_uncond_body_blocks(cfg, header, body_start, loop_nodes, include_header);

        for &n in loop_nodes {
            // Track single-block SSA renames (`add/sub %tmp, %r, c; mov %r, %tmp`,
            // `xor %tmp, %r, 1; mov %r, %tmp`, and N-stage ring wraps `rem`/`and`/`selp`).
            let mut ssa_delta: BTreeMap<String, (String, i64, Option<IvRepr>)> = BTreeMap::new();
            let mut ssa_xor1: BTreeMap<String, String> = BTreeMap::new();
            // Maps predicate `%p` -> `(stage_reg, n_stages, wrap_when_true)` for `selp`-wrapped rings.
            let mut ring_cmp_preds: BTreeMap<String, (String, i64, bool)> = BTreeMap::new();
            let block_uncond = uncond_blocks.contains(&n);
            for inst in cfg.blocks[n].insts(self.entry) {
                let Some(dst_op) = inst.operands.first() else {
                    continue;
                };
                if inst.opcode == "setp" || inst.has_modifier("pred") {
                    if inst.opcode == "setp"
                        && inst.guard.is_none()
                        && block_uncond
                        && let Operand::Reg(pdst) = dst_op
                    {
                        ring_cmp_preds.remove(pdst);
                        if let (Some(Operand::Reg(lhs_r)), Some(Operand::ImmInt(c))) =
                            (inst.operands.get(1), inst.operands.get(2))
                        {
                            let is_eq_ge = inst.has_modifier("eq") || inst.has_modifier("ge");
                            let is_lt = inst.has_modifier("lt");
                            if let Some((orig, 1, _)) = ssa_delta.get(lhs_r)
                                && (2..=8).contains(c)
                            {
                                if is_eq_ge {
                                    ring_cmp_preds.insert(pdst.clone(), (orig.clone(), *c, true));
                                } else if is_lt {
                                    ring_cmp_preds.insert(pdst.clone(), (orig.clone(), *c, false));
                                }
                            } else if (1..=15).contains(c) {
                                let n_st = *c + 1;
                                if is_eq_ge {
                                    ring_cmp_preds
                                        .insert(pdst.clone(), (lhs_r.clone(), n_st, true));
                                } else if is_lt {
                                    ring_cmp_preds
                                        .insert(pdst.clone(), (lhs_r.clone(), n_st, false));
                                }
                            }
                        }
                    }
                    collect_dst_names(dst_op, &mut all_modified_preds);
                    continue;
                }
                match dst_op {
                    Operand::Reg(dst) => {
                        let prev_ssa_delta = ssa_delta.clone();
                        let prev_ssa_xor1 = ssa_xor1.clone();
                        let prev_ring_cmp_preds = ring_cmp_preds.clone();
                        ssa_delta.retain(|k, (src, _, _)| k != dst && src != dst);
                        ssa_xor1.retain(|k, src| k != dst && src != dst);
                        ring_cmp_preds.retain(|_, (src, _, _)| src != dst);

                        all_modified_regs.insert(dst.clone());
                        let is_uncond_inst = inst.guard.is_none() && block_uncond;
                        // Predicated ring-wrap parity toggle: `@%p_wrap xor.b32 par, par, 1;`
                        let wrap_pred_match = if block_uncond && inst.opcode == "xor" {
                            inst.guard.as_ref().and_then(|g| {
                                prev_ring_cmp_preds.get(&g.pred_reg).and_then(
                                    |(stage_r, n_st, wrap_on_true)| {
                                        (!g.negated == *wrap_on_true)
                                            .then(|| (stage_r.clone(), *n_st))
                                    },
                                )
                            })
                        } else {
                            None
                        };
                        let is_wrap_pred_xor = wrap_pred_match.is_some();
                        uncond_only
                            .entry(dst.clone())
                            .and_modify(|u| *u = *u && (is_uncond_inst || is_wrap_pred_xor))
                            .or_insert(is_uncond_inst || is_wrap_pred_xor);

                        if (inst.guard.is_none() || is_wrap_pred_xor) && inst.opcode == "xor" {
                            let xor1_src = match (inst.operands.get(1), inst.operands.get(2)) {
                                (Some(Operand::Reg(s)), Some(Operand::ImmInt(1)))
                                | (Some(Operand::ImmInt(1)), Some(Operand::Reg(s))) => Some(s),
                                _ => None,
                            };
                            if let Some(s) = xor1_src {
                                if s == dst && is_uncond_inst {
                                    record_parity_toggle(&mut parity_toggles, dst);
                                    wrap_parity_candidates.insert(dst.clone(), None);
                                    step_by_reg.insert(dst.clone(), None);
                                    sym_step_by_reg.insert(dst.clone(), None);
                                    ring_mods.insert(dst.clone(), None);
                                    continue;
                                } else if s == dst
                                    && let Some((stage_r, n_st)) = wrap_pred_match
                                {
                                    wrap_parity_candidates
                                        .entry(dst.clone())
                                        .and_modify(|prev| *prev = None)
                                        .or_insert(Some((stage_r, n_st)));
                                    parity_toggles.insert(dst.clone(), None);
                                    step_by_reg.insert(dst.clone(), None);
                                    sym_step_by_reg.insert(dst.clone(), None);
                                    ring_mods.insert(dst.clone(), None);
                                    continue;
                                } else if block_uncond && inst.guard.is_none() && s != dst {
                                    ssa_xor1.insert(dst.clone(), s.clone());
                                    parity_toggles.insert(dst.clone(), None);
                                    wrap_parity_candidates.insert(dst.clone(), None);
                                    step_by_reg.insert(dst.clone(), None);
                                    sym_step_by_reg.insert(dst.clone(), None);
                                    ring_mods.insert(dst.clone(), None);
                                    continue;
                                }
                            }
                        }

                        // Ring-wrap parity toggle via `selp par, xor_tmp, par, p_wrap` (or reversed polarity).
                        if is_uncond_inst
                            && inst.opcode == "selp"
                            && let (Some(op1), Some(op2), Some(Operand::Reg(preg))) = (
                                inst.operands.get(1),
                                inst.operands.get(2),
                                inst.operands.get(3),
                            )
                            && let Some((stage_r, n_st, wrap_on_true)) =
                                prev_ring_cmp_preds.get(preg)
                        {
                            let (wrap_op, keep_op) = if *wrap_on_true {
                                (op1, op2)
                            } else {
                                (op2, op1)
                            };
                            if matches!(keep_op, Operand::Reg(k) if k == dst)
                                && matches!(wrap_op, Operand::Reg(tmp) if prev_ssa_xor1.get(tmp).is_some_and(|o| o == dst))
                            {
                                wrap_parity_candidates
                                    .entry(dst.clone())
                                    .and_modify(|prev| *prev = None)
                                    .or_insert(Some((stage_r.clone(), *n_st)));
                                parity_toggles.insert(dst.clone(), None);
                                step_by_reg.insert(dst.clone(), None);
                                sym_step_by_reg.insert(dst.clone(), None);
                                ring_mods.insert(dst.clone(), None);
                                continue;
                            }
                        }

                        if inst.guard.is_none()
                            && inst.opcode == "mov"
                            && block_uncond
                            && let Some(Operand::Reg(tmp)) = inst.operands.get(1)
                            && let Some(orig_src) = ssa_xor1.get(tmp)
                            && orig_src == dst
                        {
                            record_parity_toggle(&mut parity_toggles, dst);
                            wrap_parity_candidates.insert(dst.clone(), None);
                            step_by_reg.insert(dst.clone(), None);
                            sym_step_by_reg.insert(dst.clone(), None);
                            ring_mods.insert(dst.clone(), None);
                            continue;
                        }

                        // Detect N-stage ring counter wraparound (`2 <= N <= 8`, matching `verikernel-core`):
                        // `rem.{u32,s32} r, tmp, N`, `and.b32 r, tmp, N-1` (pow2), or `selp r, 0, tmp, p`.
                        if is_uncond_inst {
                            let mut matched_ring: Option<i64> = None;
                            if inst.opcode == "rem"
                                && let (Some(Operand::Reg(tmp)), Some(Operand::ImmInt(n_st))) =
                                    (inst.operands.get(1), inst.operands.get(2))
                                && (2..=8).contains(n_st)
                                && prev_ssa_delta
                                    .get(tmp)
                                    .is_some_and(|(orig, d, _)| orig == dst && *d == 1)
                            {
                                matched_ring = Some(*n_st);
                            } else if inst.opcode == "and"
                                && let (Some(Operand::Reg(tmp)), Some(Operand::ImmInt(mask))) =
                                    (inst.operands.get(1), inst.operands.get(2))
                                && *mask >= 1
                                && ((*mask + 1) as u64).is_power_of_two()
                                && (2..=8).contains(&(*mask + 1))
                                && prev_ssa_delta
                                    .get(tmp)
                                    .is_some_and(|(orig, d, _)| orig == dst && *d == 1)
                            {
                                matched_ring = Some(*mask + 1);
                            } else if inst.opcode == "selp"
                                && let (Some(op1), Some(op2), Some(Operand::Reg(preg))) = (
                                    inst.operands.get(1),
                                    inst.operands.get(2),
                                    inst.operands.get(3),
                                )
                                && let Some((orig_r, n_st, wrap_on_true)) =
                                    prev_ring_cmp_preds.get(preg)
                                && orig_r == dst
                            {
                                let (zero_op, next_op) = if *wrap_on_true {
                                    (op1, op2)
                                } else {
                                    (op2, op1)
                                };
                                let is_zero = matches!(zero_op, Operand::ImmInt(0));
                                let is_next = match next_op {
                                    Operand::Reg(tmp) => prev_ssa_delta
                                        .get(tmp)
                                        .is_some_and(|(o, d, _)| o == dst && *d == 1),
                                    _ => false,
                                };
                                if is_zero && is_next {
                                    matched_ring = Some(*n_st);
                                }
                            }
                            if let Some(n_st) = matched_ring {
                                ring_mods
                                    .entry(dst.clone())
                                    .and_modify(|prev| *prev = None)
                                    .or_insert(Some(n_st));
                                parity_toggles.insert(dst.clone(), None);
                                wrap_parity_candidates.insert(dst.clone(), None);
                                step_by_reg.insert(dst.clone(), None);
                                sym_step_by_reg.insert(dst.clone(), None);
                                continue;
                            }
                        }

                        parity_toggles.insert(dst.clone(), None);
                        wrap_parity_candidates.insert(dst.clone(), None);
                        ring_mods.insert(dst.clone(), None);

                        if inst.guard.is_none() && is_integer_ptx_inst(inst) {
                            let upd_repr = parse_iv_repr(inst);
                            let mut matched_self: Option<i64> = None;
                            let mut matched_ssa: Option<(String, i64)> = None;
                            let mut matched_sym_self: Option<String> = None;

                            if inst.opcode == "add" {
                                match (inst.operands.get(1), inst.operands.get(2)) {
                                    (Some(Operand::Reg(s)), Some(Operand::ImmInt(c)))
                                    | (Some(Operand::ImmInt(c)), Some(Operand::Reg(s))) => {
                                        if s == dst {
                                            matched_self = Some(*c);
                                        } else if block_uncond {
                                            matched_ssa = Some((s.clone(), *c));
                                        }
                                    }
                                    (Some(Operand::Reg(s1)), Some(Operand::Reg(s2)))
                                        if is_uncond_inst =>
                                    {
                                        if s1 == dst && s2 != dst {
                                            matched_sym_self = Some(s2.clone());
                                        } else if s2 == dst && s1 != dst {
                                            matched_sym_self = Some(s1.clone());
                                        }
                                    }
                                    _ => {}
                                }
                            } else if inst.opcode == "sub"
                                && let (Some(Operand::Reg(s)), Some(Operand::ImmInt(c))) =
                                    (inst.operands.get(1), inst.operands.get(2))
                                && let Some(neg_c) = c.checked_neg()
                            {
                                if s == dst {
                                    matched_self = Some(neg_c);
                                } else if block_uncond {
                                    matched_ssa = Some((s.clone(), neg_c));
                                }
                            } else if inst.opcode == "mov"
                                && block_uncond
                                && let Some(Operand::Reg(tmp)) = inst.operands.get(1)
                                && let Some((orig_src, delta, tmp_repr)) = prev_ssa_delta.get(tmp)
                                && orig_src == dst
                            {
                                let d = *delta;
                                let r = *tmp_repr;
                                record_iv_step(&mut step_by_reg, dst, d, r);
                                sym_step_by_reg.insert(dst.clone(), None);
                                continue;
                            }

                            if let Some(step) = matched_self {
                                record_iv_step(&mut step_by_reg, dst, step, upd_repr);
                                sym_step_by_reg.insert(dst.clone(), None);
                                continue;
                            }
                            if let Some(sym_reg) = matched_sym_self {
                                sym_step_by_reg
                                    .entry(dst.clone())
                                    .and_modify(|prev| *prev = None)
                                    .or_insert(Some(sym_reg));
                                step_by_reg.insert(dst.clone(), None);
                                continue;
                            }
                            if let Some((src_reg, delta)) = matched_ssa {
                                ssa_delta.insert(dst.clone(), (src_reg, delta, upd_repr));
                                step_by_reg.insert(dst.clone(), None);
                                sym_step_by_reg.insert(dst.clone(), None);
                                continue;
                            }
                        }

                        step_by_reg.insert(dst.clone(), None);
                        sym_step_by_reg.insert(dst.clone(), None);
                    }
                    other => {
                        collect_dst_names(other, &mut all_modified_regs);
                    }
                }
            }
        }

        for p in all_modified_preds {
            env.preds.insert(
                p,
                PredVal::Opaque {
                    scope: VarScope::ThreadLocal,
                },
            );
        }

        // First group N-stage ring counters by modulus `N` so multiple counters of the same ring
        // (e.g., `read_stage` init=0 and `write_stage` init=2 mod 3) share one closed `N`-cycle.
        let mut ring_groups: BTreeMap<i64, Vec<(String, i64)>> = BTreeMap::new();
        let mut handled_ring_regs: BTreeSet<String> = BTreeSet::new();
        for reg in &all_modified_regs {
            let uncond = uncond_only.get(reg).copied().unwrap_or(false);
            if uncond
                && let Some(Some(n_st)) = ring_mods.get(reg).copied()
                && let Some((init_e, _)) = env.regs.get(reg).and_then(|v| self.sym_as_linear(v))
                && let Some(init_c) = expr_as_const(&init_e)
                && init_c >= 0
                && init_c < n_st
            {
                ring_groups
                    .entry(n_st)
                    .or_default()
                    .push((reg.clone(), init_c));
                handled_ring_regs.insert(reg.clone());
            }
        }
        let mut stage_var_shifts: Vec<(u32, u32)> = Vec::new();
        let mut ring_stage_links: Vec<(u32, i64, i64)> = Vec::new();
        for (n_st, members) in ring_groups {
            let Some(&(_, init_0)) = members.first() else {
                continue;
            };
            let mut cycle_vars: Vec<u32> = Vec::with_capacity(n_st as usize);
            let s0 = self.var_table.fresh(
                "loop_stage",
                VarUniformity::Cta,
                Some(0),
                Some(n_st - 1),
                None,
            );
            cycle_vars.push(s0);
            for k in 1..(n_st as usize) {
                let prev_e = expr_var(cycle_vars[k - 1], VarScope::WorldUniform);
                let sk = self.var_table.intern_ite(
                    "loop_stage_prev",
                    VarUniformity::Cta,
                    Some(0),
                    Some(n_st - 1),
                    LinearCmp {
                        lhs: prev_e.duplicate(),
                        op: CmpOp::Eq,
                        rhs: expr_const(0),
                    },
                    expr_const(n_st - 1),
                    expr_sub(&prev_e, &expr_const(1)),
                );
                self.var_table.set_kind(sk, VarKind::RingStagePrev);
                cycle_vars.push(sk);
            }
            for k in 0..(n_st as usize) {
                let next_k = (k + 1) % (n_st as usize);
                stage_var_shifts.push((cycle_vars[k], cycle_vars[next_k]));
            }
            ring_stage_links.push((s0, n_st, init_0));
            for (k, &cv) in cycle_vars.iter().enumerate() {
                let cv_init = (init_0 - (k as i64)).rem_euclid(n_st);
                self.ring_var_meta.insert(
                    cv,
                    super::RingStageMeta {
                        n_stages: n_st,
                        init_val: cv_init,
                        wg_ctx: self.wg_partition_ctx,
                        loop_iv: None,
                    },
                );
            }
            for (reg_name, init_j) in members {
                let idx = (init_0 - init_j).rem_euclid(n_st) as usize;
                env.regs.insert(
                    reg_name,
                    SymVal::Linear {
                        expr: expr_var(cycle_vars[idx], VarScope::WorldUniform),
                        width: verikernel_core::ir::AddrWidth::U64Offset,
                    },
                );
            }
        }

        let pre_loop_regs = env.regs.clone();
        for reg in &all_modified_regs {
            if handled_ring_regs.contains(reg) {
                continue;
            }
            let uncond = uncond_only.get(reg).copied().unwrap_or(false);
            if uncond
                && parity_toggles.get(reg) == Some(&Some(1))
                && let Some((init_e, _)) = env.regs.get(reg).and_then(|v| self.sym_as_linear(v))
                && let Some(init_c @ (0 | 1)) = expr_as_const(&init_e)
            {
                let tv =
                    self.var_table
                        .fresh("loop_toggle", VarUniformity::Cta, Some(0), Some(1), None);
                toggle_candidates.push((tv, init_c));
                env.regs.insert(
                    reg.clone(),
                    SymVal::ParityToggle {
                        var_id: tv,
                        flipped: init_c != 0,
                    },
                );
                continue;
            }
            // Ring-wrap parity toggle flips once every `n_st` iterations (`floor(trip / n_st) % 2`):
            // validate that `stage_r` is a verified `n_st`-stage ring counter, and bind as
            // `SymVal::ParityToggle` WITHOUT adding to per-iteration `toggle_candidates` (never
            // emit a false period-2 `iv % 2` axiom).
            if uncond
                && let Some(Some((stage_r, n_st))) = wrap_parity_candidates.get(reg)
                && handled_ring_regs.contains(stage_r)
                && ring_mods.get(stage_r) == Some(&Some(*n_st))
                && let Some((init_e, _)) = env.regs.get(reg).and_then(|v| self.sym_as_linear(v))
                && let Some(init_c @ (0 | 1)) = expr_as_const(&init_e)
            {
                let tv = self.var_table.fresh(
                    "loop_wrap_parity",
                    VarUniformity::Cta,
                    Some(0),
                    Some(1),
                    None,
                );
                env.regs.insert(
                    reg.clone(),
                    SymVal::ParityToggle {
                        var_id: tv,
                        flipped: init_c != 0,
                    },
                );
                continue;
            }
            let prev = env.regs.get(reg).cloned();
            if let Some(Some((step, upd_repr))) = step_by_reg.get(reg).copied()
                && step != 0
            {
                match prev.clone() {
                    Some(SymVal::Linear {
                        expr: init_e,
                        width: init_w,
                    })
                    | Some(SymVal::WidenedLinear {
                        expr: init_e,
                        width: init_w,
                    }) => {
                        let scope = expr_scope(&init_e);
                        let init_const = expr_as_const(&init_e);
                        let (min_v, max_v, mult) = if step > 0 {
                            let safe_mult = if uncond
                                && let Some(ic) = init_const
                                && ic % step == 0
                            {
                                Some(step)
                            } else {
                                None
                            };
                            let mn = if let Some(ic) = init_const {
                                Some(ic)
                            } else if self.var_table.expr_is_provably_nonneg(&init_e) {
                                Some(0)
                            } else {
                                None
                            };
                            (mn, None, safe_mult)
                        } else {
                            let mn = if upd_repr.is_some_and(IvRepr::is_unsigned)
                                && self.var_table.expr_is_provably_nonneg(&init_e)
                            {
                                Some(0)
                            } else {
                                None
                            };
                            (mn, init_const, None)
                        };
                        let iv = self.var_table.fresh_with_kind(
                            "loop_iv",
                            VarKind::LoopIv,
                            VarUniformity::from_scope(scope),
                            min_v,
                            max_v,
                            mult,
                        );
                        all_loop_iv_ids.insert(iv);
                        if step > 0 {
                            self.var_table.add_cmp(LinearCmp {
                                lhs: expr_var(iv, scope),
                                op: CmpOp::Ge,
                                rhs: init_e.duplicate(),
                            });
                        } else {
                            self.var_table.add_cmp(LinearCmp {
                                lhs: expr_var(iv, scope),
                                op: CmpOp::Le,
                                rhs: init_e.duplicate(),
                            });
                        }
                        if uncond {
                            let trip_def = expr_add(
                                &init_e,
                                &expr_scale(&expr_var(trip_var, VarScope::ThreadLocal), step),
                            );
                            self.var_table.set_linear_def(iv, trip_def);
                            iv_candidates.push(LoopIvCandidate {
                                iv_var_id: iv,
                                iv_scope: scope,
                                init: init_e.duplicate(),
                                step,
                                upd_repr,
                            });
                            coupled_ivs.push(CoupledIvSpec {
                                reg: reg.clone(),
                                init_val: SymVal::Linear {
                                    expr: init_e.duplicate(),
                                    width: init_w,
                                },
                                step,
                                iv_var_id: Some(iv),
                                sym_row_step: None,
                            });
                        }
                        recorded_ivs.insert(reg.clone(), (init_e, step, iv));
                        env.regs.insert(
                            reg.clone(),
                            SymVal::Linear {
                                expr: expr_var(iv, scope),
                                width: init_w,
                            },
                        );
                        continue;
                    }
                    Some(SymVal::GlobalPtr {
                        buf_id,
                        byte_offset,
                        row_col,
                        nd_coords,
                        addr_width,
                        slot_expr,
                        rank_coord,
                        is_multicast,
                        is_cross_rank,
                    }) => {
                        let elem_b = i64::from(
                            self.buffers_by_id
                                .get(&buf_id)
                                .map(|m| m.elem_bytes)
                                .unwrap_or(1),
                        );
                        let scope = byte_offset
                            .as_ref()
                            .map(expr_scope)
                            .or_else(|| {
                                row_col.as_ref().map(|(r, c)| {
                                    crate::ptx::sym::combine_scopes(expr_scope(r), expr_scope(c))
                                })
                            })
                            .unwrap_or(VarScope::ThreadLocal);
                        let iter_var = if uncond {
                            trip_var
                        } else {
                            let fresh = self.var_table.fresh(
                                "ptr_iter",
                                VarUniformity::from_scope(scope),
                                Some(0),
                                None,
                                None,
                            );
                            all_loop_iv_ids.insert(fresh);
                            fresh
                        };
                        let init_ptr = SymVal::GlobalPtr {
                            buf_id,
                            byte_offset: byte_offset.as_ref().map(LinearExpr::duplicate),
                            row_col: row_col
                                .as_ref()
                                .map(|(r, c)| (r.duplicate(), c.duplicate())),
                            nd_coords: nd_coords
                                .as_ref()
                                .map(|cs| cs.iter().map(LinearExpr::duplicate).collect()),
                            addr_width,
                            slot_expr: slot_expr.as_ref().map(LinearExpr::duplicate),
                            rank_coord: rank_coord.as_ref().map(LinearExpr::duplicate),
                            is_multicast,
                            is_cross_rank,
                        };
                        let delta = expr_scale(&expr_var(iter_var, scope), step);
                        let next_off = byte_offset.map(|bo| expr_add(&bo, &delta));
                        let next_rc = row_col.and_then(|(r, c)| {
                            expr_div_exact(&delta, elem_b).map(|dc| (r, expr_add(&c, &dc)))
                        });
                        let next_nd = nd_coords.and_then(|mut cs| {
                            let dc = expr_div_exact(&delta, elem_b)?;
                            if let Some(last) = cs.last_mut() {
                                *last = expr_add(last, &dc);
                                Some(cs)
                            } else {
                                None
                            }
                        });
                        if next_off.is_some() || next_rc.is_some() || next_nd.is_some() {
                            if uncond {
                                coupled_ivs.push(CoupledIvSpec {
                                    reg: reg.clone(),
                                    init_val: init_ptr,
                                    step,
                                    iv_var_id: None,
                                    sym_row_step: None,
                                });
                                if next_off.is_some() {
                                    ptr_trip_candidates.push(LoopIvCandidate {
                                        iv_var_id: trip_var,
                                        iv_scope: scope,
                                        init: expr_const(0),
                                        step: 1,
                                        upd_repr,
                                    });
                                }
                            }
                            env.regs.insert(
                                reg.clone(),
                                SymVal::GlobalPtr {
                                    buf_id,
                                    byte_offset: next_off,
                                    row_col: next_rc,
                                    nd_coords: next_nd,
                                    addr_width,
                                    slot_expr,
                                    rank_coord,
                                    is_multicast,
                                    is_cross_rank,
                                },
                            );
                            continue;
                        }
                    }
                    Some(SymVal::SharedPtr {
                        region_id,
                        byte_offset,
                        swizzle,
                        target_rank,
                    }) => {
                        let scope = expr_scope(&byte_offset);
                        let iter_var = if uncond {
                            trip_var
                        } else {
                            let fresh = self.var_table.fresh(
                                "smem_ptr_iter",
                                VarUniformity::from_scope(scope),
                                Some(0),
                                None,
                                None,
                            );
                            all_loop_iv_ids.insert(fresh);
                            fresh
                        };
                        let init_sptr = SymVal::SharedPtr {
                            region_id,
                            byte_offset: byte_offset.duplicate(),
                            swizzle: swizzle.clone(),
                            target_rank: target_rank.as_ref().map(LinearExpr::duplicate),
                        };
                        let delta = expr_scale(&expr_var(iter_var, scope), step);
                        if uncond {
                            coupled_ivs.push(CoupledIvSpec {
                                reg: reg.clone(),
                                init_val: init_sptr,
                                step,
                                iv_var_id: None,
                                sym_row_step: None,
                            });
                            if target_rank.is_none() {
                                ptr_trip_candidates.push(LoopIvCandidate {
                                    iv_var_id: trip_var,
                                    iv_scope: scope,
                                    init: expr_const(0),
                                    step: 1,
                                    upd_repr,
                                });
                            }
                        }
                        env.regs.insert(
                            reg.clone(),
                            SymVal::SharedPtr {
                                region_id,
                                byte_offset: expr_add(&byte_offset, &delta),
                                swizzle,
                                target_rank,
                            },
                        );
                        continue;
                    }
                    Some(SymVal::GmmaDesc {
                        region_id,
                        byte_offset,
                        lbo_bytes,
                        sbo_bytes,
                        swizzle,
                        encoded_const,
                    }) if step > 0 && step < 16384 => {
                        let scope = expr_scope(&byte_offset);
                        let iter_var = if uncond {
                            trip_var
                        } else {
                            let fresh = self.var_table.fresh(
                                "gmma_iter",
                                VarUniformity::from_scope(scope),
                                Some(0),
                                None,
                                None,
                            );
                            all_loop_iv_ids.insert(fresh);
                            fresh
                        };
                        let init_desc = SymVal::GmmaDesc {
                            region_id,
                            byte_offset: byte_offset.duplicate(),
                            lbo_bytes,
                            sbo_bytes,
                            swizzle,
                            encoded_const,
                        };
                        let delta = expr_scale(&expr_var(iter_var, scope), step * 16);
                        if uncond {
                            coupled_ivs.push(CoupledIvSpec {
                                reg: reg.clone(),
                                init_val: init_desc,
                                step,
                                iv_var_id: None,
                                sym_row_step: None,
                            });
                        }
                        env.regs.insert(
                            reg.clone(),
                            SymVal::GmmaDesc {
                                region_id,
                                byte_offset: expr_add(&byte_offset, &delta),
                                lbo_bytes,
                                sbo_bytes,
                                swizzle,
                                encoded_const,
                            },
                        );
                        continue;
                    }
                    _ => {}
                }
            }
            // Symbolic-stride `GlobalPtr` induction: `add.u64 %ptr, %ptr, %stride_reg` where
            // `%stride_reg` is loop-invariant and equals `C * dim_cols_var * elem_bytes`.
            if let Some(Some(sym_step_reg)) = sym_step_by_reg.get(reg)
                && !all_modified_regs.contains(sym_step_reg)
                && let Some(SymVal::GlobalPtr {
                    buf_id,
                    byte_offset: None,
                    row_col: Some((r, c)),
                    nd_coords: None,
                    addr_width,
                    slot_expr,
                    rank_coord,
                    is_multicast,
                    is_cross_rank,
                }) = prev.clone()
                && let Some(meta) = self.buffers_by_id.get(&buf_id)
                && let Some(stride_var) = meta.dim_cols_var
                && let Some(step_val) = pre_loop_regs.get(sym_step_reg)
                && let Some((step_e, _)) = self.sym_as_linear(step_val)
                && step_e.constant == 0
                && step_e.terms.len() == 1
                && step_e.terms[0].var_id == stride_var
                && step_e.terms[0].coeff % i64::from(meta.elem_bytes.max(1)) == 0
            {
                let row_step = step_e.terms[0].coeff / i64::from(meta.elem_bytes.max(1));
                let scope = crate::ptx::sym::combine_scopes(expr_scope(&r), expr_scope(&c));
                let iter_var = if uncond {
                    trip_var
                } else {
                    let fresh = self.var_table.fresh(
                        "ptr_row_iter",
                        VarUniformity::from_scope(scope),
                        Some(0),
                        None,
                        None,
                    );
                    all_loop_iv_ids.insert(fresh);
                    fresh
                };
                if uncond {
                    coupled_ivs.push(CoupledIvSpec {
                        reg: reg.clone(),
                        init_val: SymVal::GlobalPtr {
                            buf_id,
                            byte_offset: None,
                            row_col: Some((r.duplicate(), c.duplicate())),
                            nd_coords: None,
                            addr_width,
                            slot_expr: slot_expr.as_ref().map(LinearExpr::duplicate),
                            rank_coord: rank_coord.as_ref().map(LinearExpr::duplicate),
                            is_multicast,
                            is_cross_rank,
                        },
                        step: 0,
                        iv_var_id: None,
                        sym_row_step: Some(row_step),
                    });
                }
                let next_r = expr_add(&r, &expr_scale(&expr_var(iter_var, scope), row_step));
                env.regs.insert(
                    reg.clone(),
                    SymVal::GlobalPtr {
                        buf_id,
                        byte_offset: None,
                        row_col: Some((next_r, c)),
                        nd_coords: None,
                        addr_width,
                        slot_expr,
                        rank_coord,
                        is_multicast,
                        is_cross_rank,
                    },
                );
                continue;
            }
            let scope = sym_scope_opt(prev.as_ref());
            env.regs.insert(reg.clone(), SymVal::Opaque { scope });
        }
        iv_candidates.extend(ptr_trip_candidates);
        LoopPrepResult {
            recorded_ivs,
            iv_candidates,
            all_loop_iv_ids,
            toggle_candidates,
            stage_var_shifts,
            ring_stage_links,
            trip_var,
            coupled_ivs,
        }
    }

    fn emit_guarded_if(
        &self,
        site_id: u32,
        pred: &PredVal,
        then_body: Vec<CoreStmt>,
        else_body: Vec<CoreStmt>,
        out: &mut Vec<CoreStmt>,
    ) {
        if then_body.is_empty() && else_body.is_empty() {
            return;
        }
        // `ElectOne` recognition: supports both single `Cmp(Eq)` AND bounded conjunctions
        // (e.g., `warpid == 0 && laneid == 0`, `tid.x == 0 && tid.y == 0`) via exact bijection folding!
        // Only predicates with `ThreadLocal` scope can elect a single thread; warpgroup/warp-uniform
        // guards (e.g. `warpgroup_id == 0`) select 128/32 threads and lower as structured `If`.
        if else_body.is_empty()
            && pred.scope() == VarScope::ThreadLocal
            && body_contains_elect_one_op(&then_body)
        {
            if let Some(folded) = fold_bounded_eq_conjunction(pred, &self.var_table) {
                out.push(CoreStmt::ElectOne {
                    site_id,
                    guard: folded,
                    body: then_body,
                });
                return;
            }
            if let PredVal::Cmp(cmp) = pred
                && matches!(cmp.op, CmpOp::Eq)
            {
                out.push(CoreStmt::ElectOne {
                    site_id,
                    guard: cmp.duplicate(),
                    body: then_body,
                });
                return;
            }
        }
        if then_body.is_empty()
            && pred.scope() == VarScope::ThreadLocal
            && body_contains_elect_one_op(&else_body)
        {
            let neg = pred.negated();
            if let Some(folded) = fold_bounded_eq_conjunction(&neg, &self.var_table) {
                out.push(CoreStmt::ElectOne {
                    site_id,
                    guard: folded,
                    body: else_body,
                });
                return;
            }
            if let PredVal::Cmp(cmp) = &neg
                && matches!(cmp.op, CmpOp::Eq)
            {
                out.push(CoreStmt::ElectOne {
                    site_id,
                    guard: cmp.duplicate(),
                    body: else_body,
                });
                return;
            }
        }

        // Decompose `if (a && b) { then }` (empty else) into nested `If(a, [If(b, then)])`.
        if else_body.is_empty() {
            if let PredVal::And(a, b) = pred {
                let mut inner = Vec::new();
                self.emit_guarded_if(site_id, b, then_body, Vec::new(), &mut inner);
                self.emit_guarded_if(site_id, a, inner, Vec::new(), out);
                return;
            }
            if is_pure_return_body(&then_body)
                && let PredVal::Or(a, b) = pred
            {
                self.emit_guarded_if(
                    site_id,
                    a,
                    vec![CoreStmt::Inst {
                        site_id,
                        inst: CoreInst::Return,
                    }],
                    Vec::new(),
                    out,
                );
                self.emit_guarded_if(
                    site_id,
                    b,
                    vec![CoreStmt::Inst {
                        site_id,
                        inst: CoreInst::Return,
                    }],
                    Vec::new(),
                    out,
                );
                return;
            }
        }
        if then_body.is_empty() {
            let neg = pred.negated();
            self.emit_guarded_if(site_id, &neg, else_body, Vec::new(), out);
            return;
        }

        let cond = pred_to_branch_cond(pred);
        out.push(CoreStmt::If {
            site_id,
            cond,
            then_body,
            else_body,
        });
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_flag_acquire_spin(
        &mut self,
        cfg: &Cfg,
        header: usize,
        load_stmt: usize,
        setup_stmts: &[usize],
        compare_stmts: &[usize],
        env: &mut SymEnv,
        out: &mut Vec<CoreStmt>,
    ) -> Result<(), LowerError> {
        for &sidx in setup_stmts {
            if let Some(setup) = inst_at(self.entry, sidx) {
                let mut scratch = Vec::new();
                self.update_dataflow(setup, env, &mut scratch);
            }
        }
        let Some(load_inst) = inst_at(self.entry, load_stmt) else {
            return Err(LowerError::sync(
                1,
                "flag spin-wait missing load instruction",
            ));
        };
        let site_id = load_inst.site_id;
        let line = load_inst.line;
        if ptx_load_store_bytes(load_inst) != Some(4) {
            return Err(LowerError::sync(
                line,
                format!(
                    "cross-rank flag spin-wait `{}` must load a 32-bit `.u32`/`.b32` flag",
                    load_inst.full_mnemonic()
                ),
            ));
        }
        let scope = parse_mem_scope(load_inst, AtomicScope::Gpu);
        let is_acquire = load_inst.has_modifier("acquire");
        let addr_sym = load_inst.operands.get(1).map(|o| self.eval_operand(o, env));
        let (channel_id, sync_kind, load_elem_off) = match addr_sym {
            Some(SymVal::SyncMailboxLocalPtr {
                channel_id,
                byte_offset,
            }) => {
                let Some(elem_off) = expr_div_exact(&byte_offset, 4) else {
                    return Err(LowerError::sync(
                        line,
                        "sync mailbox local wait pointer offset must be a 4-byte multiple",
                    ));
                };
                (channel_id, CrossRankSyncKind::WarpParallelMailbox, elem_off)
            }
            Some(SymVal::SyncMulticastCounterPtr {
                channel_id,
                byte_offset,
                is_multicast,
            }) => {
                if is_multicast {
                    return Err(LowerError::sync(
                        line,
                        "multicast counter spin-wait must poll the local unicast counter view, not multicast",
                    ));
                }
                let Some(elem_off) = expr_div_exact(&byte_offset, 4) else {
                    return Err(LowerError::sync(
                        line,
                        "multicast counter local wait pointer offset must be a 4-byte multiple",
                    ));
                };
                (
                    channel_id,
                    CrossRankSyncKind::ElectedMulticastCounter,
                    elem_off,
                )
            }
            _ => {
                return Err(LowerError::sync(
                    line,
                    "flag spin-wait address does not derive from a declared local sync channel buffer",
                ));
            }
        };

        let Terminator::CondBranch {
            guard,
            target,
            fallthrough,
            ..
        } = &cfg.blocks[header].term
        else {
            return Err(LowerError::sync(
                line,
                "flag spin-wait header missing conditional branch terminator",
            ));
        };
        let loop_nodes = cfg.loops.get(&header);
        let target_in_loop =
            *target == header || loop_nodes.is_some_and(|nodes| nodes.contains(target));
        let fallthrough_in_loop =
            *fallthrough == header || loop_nodes.is_some_and(|nodes| nodes.contains(fallthrough));
        let continue_when_pred_true = if target_in_loop && !fallthrough_in_loop {
            !guard.negated
        } else if fallthrough_in_loop && !target_in_loop {
            guard.negated
        } else {
            return Err(LowerError::sync(
                line,
                "ambiguous branch polarity in flag spin-wait loop",
            ));
        };

        let target_op = if compare_stmts.len() == 2 {
            let Some(sub_inst) = inst_at(self.entry, compare_stmts[0]) else {
                return Err(LowerError::sync(line, "missing sub in flag spin-wait"));
            };
            let Some(setp_inst) = inst_at(self.entry, compare_stmts[1]) else {
                return Err(LowerError::sync(line, "missing setp in flag spin-wait"));
            };
            let cmp_zero = setp_inst
                .operands
                .get(2)
                .and_then(|o| self.sym_as_linear(&self.eval_operand(o, env)))
                .and_then(|(e, _)| expr_as_const(&e))
                == Some(0);
            let is_signed_lt = setp_inst.has_modifier("lt")
                && setp_inst.has_modifier("s32")
                && continue_when_pred_true;
            let is_signed_ge = setp_inst.has_modifier("ge")
                && setp_inst.has_modifier("s32")
                && !continue_when_pred_true;
            if !cmp_zero || (!is_signed_lt && !is_signed_ge) {
                return Err(LowerError::sync(
                    setp_inst.line,
                    "modular u32 wraparound-safe spin-wait requires `(s32)(obs - target) < 0` (`sub.u32` + `setp.lt.s32 _, 0`)",
                ));
            }
            sub_inst.operands.get(2)
        } else if compare_stmts.len() == 1 {
            let Some(setp_inst) = inst_at(self.entry, compare_stmts[0]) else {
                return Err(LowerError::sync(line, "missing setp in flag spin-wait"));
            };
            let is_ne = setp_inst.has_modifier("ne") && continue_when_pred_true;
            let is_eq = setp_inst.has_modifier("eq") && !continue_when_pred_true;
            if !is_ne && !is_eq {
                return Err(LowerError::sync(
                    setp_inst.line,
                    "direct spin-wait comparison must use wraparound-safe `setp.ne` or modular `sub.u32` + `setp.lt.s32` (unsigned `<` fails at u32 rollover)",
                ));
            }
            setp_inst.operands.get(2)
        } else {
            return Err(LowerError::sync(
                line,
                "malformed flag spin-wait compare chain",
            ));
        };

        let target_sym = target_op.map(|o| self.eval_operand(o, env));
        let Some(SymVal::EpochVal {
            channel_id: t_ch,
            cta_coord,
            delta,
            factor,
        }) = target_sym
        else {
            return Err(LowerError::sync(
                line,
                "flag spin-wait target must be a monotonic EpochVal derived from the same sync channel",
            ));
        };
        if t_ch != channel_id || delta == 0 {
            return Err(LowerError::sync(
                line,
                "flag spin-wait target channel or epoch step delta is invalid",
            ));
        }

        let (active_lanes, lane_var_id) = match sync_kind {
            CrossRankSyncKind::WarpParallelMailbox => {
                if factor != 1 {
                    return Err(LowerError::sync(
                        line,
                        "PeerMailbox spin-wait target must have factor 1 (`e0 + step`), not scaled by W",
                    ));
                }
                let Some(ws_c) = self.world_size_const else {
                    return Err(LowerError::sync(
                        line,
                        "PeerMailbox spin-wait requires a statically known world size stride",
                    ));
                };
                let lane_diff = expr_sub(&load_elem_off, &expr_scale(&cta_coord, i64::from(ws_c)));
                let is_unit_lane = lane_diff.constant == 0
                    && lane_diff.terms.len() == 1
                    && lane_diff.terms[0].coeff == 1
                    && matches!(lane_diff.terms[0].scope, VarScope::ThreadLocal);
                if !is_unit_lane {
                    return Err(LowerError::sync(
                        line,
                        "PeerMailbox spin-wait must poll local slot `cta_coord * W + lane`",
                    ));
                }
                (
                    self.world_size_expr.as_ref().map(LinearExpr::duplicate),
                    Some(lane_diff.terms[0].var_id),
                )
            }
            CrossRankSyncKind::ElectedMulticastCounter => {
                if load_elem_off != cta_coord {
                    return Err(LowerError::sync(
                        line,
                        "MulticastCounter spin-wait CTA offset disagrees with loaded step epoch CTA offset",
                    ));
                }
                let factor_matches_w = match self.world_size_const {
                    Some(w) => factor == w,
                    None => factor == u32::MAX,
                };
                if !factor_matches_w {
                    return Err(LowerError::sync(
                        line,
                        "MulticastCounter spin-wait target must equal `(e0 + step) * W`",
                    ));
                }
                (None, None)
            }
        };

        out.push(CoreStmt::Inst {
            site_id,
            inst: CoreInst::CrossRankWait {
                channel_id,
                sync_kind,
                cta_coord,
                scope,
                is_acquire,
                epoch_step: delta,
                active_lanes,
                lane_var_id,
            },
        });
        if let Some(dst) = load_inst.operands.first() {
            env.invalidate_dst(dst, VarScope::ThreadLocal);
        }
        for &sidx in compare_stmts {
            if let Some(ci) = inst_at(self.entry, sidx)
                && let Some(dst) = ci.operands.first()
            {
                env.invalidate_dst(dst, VarScope::ThreadLocal);
            }
        }
        Ok(())
    }
}

fn pred_to_branch_cond(pred: &PredVal) -> BranchCond {
    match pred {
        PredVal::Cmp(c) => BranchCond::linear(c.duplicate()),
        PredVal::Const(true) => BranchCond {
            when_true: Vec::new(),
            when_false: vec![LinearCmp {
                lhs: expr_const(0),
                op: CmpOp::Eq,
                rhs: expr_const(1),
            }],
            residual_scope: VarScope::WorldUniform,
            exact_partition: false,
        },
        PredVal::Const(false) => BranchCond {
            when_true: vec![LinearCmp {
                lhs: expr_const(0),
                op: CmpOp::Eq,
                rhs: expr_const(1),
            }],
            when_false: Vec::new(),
            residual_scope: VarScope::WorldUniform,
            exact_partition: false,
        },
        PredVal::And(a, b) => {
            if matches!(a.as_ref(), PredVal::Const(true)) {
                return pred_to_branch_cond(b);
            }
            if matches!(b.as_ref(), PredVal::Const(true)) {
                return pred_to_branch_cond(a);
            }
            let mut when_true = Vec::new();
            push_pred_guards(pred, &mut when_true);
            let mut when_false = Vec::new();
            push_pred_guards(&pred.negated(), &mut when_false);
            BranchCond {
                when_true,
                when_false,
                residual_scope: pred.scope(),
                exact_partition: false,
            }
        }
        PredVal::Or(a, b) => {
            if matches!(a.as_ref(), PredVal::Const(false)) {
                return pred_to_branch_cond(b);
            }
            if matches!(b.as_ref(), PredVal::Const(false)) {
                return pred_to_branch_cond(a);
            }
            let mut when_true = Vec::new();
            push_pred_guards(pred, &mut when_true);
            let mut when_false = Vec::new();
            push_pred_guards(&pred.negated(), &mut when_false);
            BranchCond {
                when_true,
                when_false,
                residual_scope: pred.scope(),
                exact_partition: false,
            }
        }
        PredVal::Opaque { scope } => BranchCond {
            when_true: Vec::new(),
            when_false: Vec::new(),
            residual_scope: *scope,
            exact_partition: false,
        },
    }
}

fn body_contains_elect_one_op(stmts: &[CoreStmt]) -> bool {
    for st in stmts {
        match st {
            CoreStmt::Inst { inst, .. } => {
                if matches!(
                    inst,
                    CoreInst::MbarrierInit { .. }
                        | CoreInst::MbarrierInitFence
                        | CoreInst::MbarrierArriveExpectTx { .. }
                        | CoreInst::MbarrierArrive { .. }
                        | CoreInst::ClusterStoreAsync { .. }
                        | CoreInst::TmaLoad { .. }
                        | CoreInst::TmaStore { .. }
                        | CoreInst::BulkCommit
                        | CoreInst::BulkWaitGroup { .. }
                        | CoreInst::CrossRankArrive {
                            sync_kind: CrossRankSyncKind::ElectedMulticastCounter,
                            ..
                        }
                        | CoreInst::CrossRankWait {
                            sync_kind: CrossRankSyncKind::ElectedMulticastCounter,
                            ..
                        }
                        | CoreInst::StepEpochCommit { .. }
                ) {
                    return true;
                }
            }
            CoreStmt::If {
                then_body,
                else_body,
                ..
            } => {
                if body_contains_elect_one_op(then_body) || body_contains_elect_one_op(else_body) {
                    return true;
                }
            }
            CoreStmt::Loop { body, .. } | CoreStmt::ElectOne { body, .. } => {
                if body_contains_elect_one_op(body) {
                    return true;
                }
            }
        }
    }
    false
}

fn body_contains_loop_sync(stmts: &[CoreStmt]) -> bool {
    for st in stmts {
        match st {
            CoreStmt::Inst { inst, .. } => {
                if matches!(
                    inst,
                    CoreInst::BarSync
                        | CoreInst::NamedBarSync { .. }
                        | CoreInst::ClusterBarrierArrive
                        | CoreInst::ClusterBarrierWait
                        | CoreInst::MbarrierTryWait { .. }
                        | CoreInst::BulkWaitGroup { .. }
                        | CoreInst::CpAsyncWaitGroup { .. }
                        | CoreInst::WgmmaWaitGroup { .. }
                        | CoreInst::CrossRankWait { .. }
                        | CoreInst::RemotePutWait
                ) {
                    return true;
                }
            }
            CoreStmt::If {
                then_body,
                else_body,
                ..
            } => {
                if body_contains_loop_sync(then_body) || body_contains_loop_sync(else_body) {
                    return true;
                }
            }
            CoreStmt::Loop { body, .. } | CoreStmt::ElectOne { body, .. } => {
                if body_contains_loop_sync(body) {
                    return true;
                }
            }
        }
    }
    false
}

fn collect_stmt_site_ids(stmts: &[CoreStmt], out: &mut BTreeSet<u32>) {
    for st in stmts {
        match st {
            CoreStmt::Inst { site_id, .. } => {
                out.insert(*site_id);
            }
            CoreStmt::If {
                then_body,
                else_body,
                ..
            } => {
                collect_stmt_site_ids(then_body, out);
                collect_stmt_site_ids(else_body, out);
            }
            CoreStmt::Loop { body, .. } | CoreStmt::ElectOne { body, .. } => {
                collect_stmt_site_ids(body, out);
            }
        }
    }
}

fn expr_mentions_var(e: &LinearExpr, var_id: u32) -> bool {
    e.terms.iter().any(|t| t.var_id == var_id)
}

fn cmp_mentions_var(c: &LinearCmp, var_id: u32) -> bool {
    expr_mentions_var(&c.lhs, var_id) || expr_mentions_var(&c.rhs, var_id)
}

fn stmts_mention_var(stmts: &[CoreStmt], var_id: u32) -> bool {
    for st in stmts {
        match st {
            CoreStmt::Inst { inst, .. } => {
                let hit = match inst {
                    CoreInst::GlobalLoad { coords, .. } => {
                        coords.iter().any(|c| expr_mentions_var(c, var_id))
                    }
                    CoreInst::GlobalStore {
                        coords, slot_expr, ..
                    } => {
                        coords.iter().any(|c| expr_mentions_var(c, var_id))
                            || slot_expr
                                .as_ref()
                                .is_some_and(|s| expr_mentions_var(s, var_id))
                    }
                    CoreInst::Int32Check { check_expr, .. } => {
                        expr_mentions_var(check_expr, var_id)
                    }
                    CoreInst::SharedLoad {
                        byte_offset,
                        swizzle_row,
                        ..
                    }
                    | CoreInst::SharedStore {
                        byte_offset,
                        swizzle_row,
                        ..
                    }
                    | CoreInst::LdMatrix {
                        byte_offset,
                        swizzle_row,
                        ..
                    }
                    | CoreInst::StMatrix {
                        byte_offset,
                        swizzle_row,
                        ..
                    } => {
                        expr_mentions_var(byte_offset, var_id)
                            || swizzle_row
                                .as_ref()
                                .is_some_and(|r| expr_mentions_var(r, var_id))
                    }
                    CoreInst::WgmmaMmaAsync {
                        op_a,
                        b_byte_offset,
                        b_swizzle_row,
                        ..
                    } => {
                        let a_hit = match op_a {
                            WgmmaOperandA::Shared {
                                byte_offset,
                                swizzle_row,
                                ..
                            } => {
                                expr_mentions_var(byte_offset, var_id)
                                    || swizzle_row
                                        .as_ref()
                                        .is_some_and(|r| expr_mentions_var(r, var_id))
                            }
                            WgmmaOperandA::Registers => false,
                        };
                        a_hit
                            || expr_mentions_var(b_byte_offset, var_id)
                            || b_swizzle_row
                                .as_ref()
                                .is_some_and(|r| expr_mentions_var(r, var_id))
                    }
                    CoreInst::SharedAtomic { byte_offset, .. }
                    | CoreInst::MbarrierInit { byte_offset, .. } => {
                        expr_mentions_var(byte_offset, var_id)
                    }
                    CoreInst::ClusterStoreAsync {
                        byte_offset,
                        swizzle_row,
                        dest_rank,
                        ..
                    } => {
                        expr_mentions_var(byte_offset, var_id)
                            || swizzle_row
                                .as_ref()
                                .is_some_and(|r| expr_mentions_var(r, var_id))
                            || dest_rank
                                .as_ref()
                                .is_some_and(|r| expr_mentions_var(r, var_id))
                    }
                    CoreInst::CpAsync {
                        src_coords,
                        dst_byte_offset,
                        dst_swizzle_row,
                        ..
                    } => {
                        src_coords.iter().any(|c| expr_mentions_var(c, var_id))
                            || expr_mentions_var(dst_byte_offset, var_id)
                            || dst_swizzle_row
                                .as_ref()
                                .is_some_and(|r| expr_mentions_var(r, var_id))
                    }
                    CoreInst::TmaLoad {
                        span,
                        dst_byte_offset,
                        dest_rank,
                        ..
                    } => {
                        tma_span_mentions_var(span, var_id)
                            || expr_mentions_var(dst_byte_offset, var_id)
                            || dest_rank
                                .as_ref()
                                .is_some_and(|r| expr_mentions_var(r, var_id))
                    }
                    CoreInst::TmaStore {
                        span,
                        src_byte_offset,
                        ..
                    } => {
                        tma_span_mentions_var(span, var_id)
                            || expr_mentions_var(src_byte_offset, var_id)
                    }
                    CoreInst::MmaSync {
                        sfa_row_expr,
                        sfb_col_expr,
                        ..
                    } => {
                        expr_mentions_var(sfa_row_expr, var_id)
                            || expr_mentions_var(sfb_col_expr, var_id)
                    }
                    _ => false,
                };
                if hit {
                    return true;
                }
            }
            CoreStmt::If {
                cond,
                then_body,
                else_body,
                ..
            } => {
                if cond.when_true.iter().any(|c| cmp_mentions_var(c, var_id))
                    || cond.when_false.iter().any(|c| cmp_mentions_var(c, var_id))
                    || stmts_mention_var(then_body, var_id)
                    || stmts_mention_var(else_body, var_id)
                {
                    return true;
                }
            }
            CoreStmt::Loop {
                cond, bound, body, ..
            } => {
                let bound_hit = bound.as_ref().is_some_and(|b| {
                    expr_mentions_var(&b.bound, var_id) || expr_mentions_var(&b.init, var_id)
                });
                if bound_hit
                    || cond.when_true.iter().any(|c| cmp_mentions_var(c, var_id))
                    || cond.when_false.iter().any(|c| cmp_mentions_var(c, var_id))
                    || stmts_mention_var(body, var_id)
                {
                    return true;
                }
            }
            CoreStmt::ElectOne { guard, body, .. } => {
                if cmp_mentions_var(guard, var_id) || stmts_mention_var(body, var_id) {
                    return true;
                }
            }
        }
    }
    false
}

fn tma_span_mentions_var(span: &TmaGlobalSpan, var_id: u32) -> bool {
    match span {
        TmaGlobalSpan::Linear { coords, .. } | TmaGlobalSpan::TensorMap { coords, .. } => {
            coords.iter().any(|c| expr_mentions_var(c, var_id))
        }
    }
}

fn is_pure_return_body(stmts: &[CoreStmt]) -> bool {
    stmts.len() == 1
        && matches!(
            stmts[0],
            CoreStmt::Inst {
                inst: CoreInst::Return,
                ..
            }
        )
}

fn body_always_returns(stmts: &[CoreStmt]) -> bool {
    stmts.iter().any(|s| match s {
        CoreStmt::Inst {
            inst: CoreInst::Return,
            ..
        } => true,
        CoreStmt::If {
            then_body,
            else_body,
            ..
        } => body_always_returns(then_body) && body_always_returns(else_body),
        _ => false,
    })
}

fn cmp_op_implies(have: CmpOp, want: CmpOp) -> bool {
    match (have, want) {
        (a, b) if a == b => true,
        (CmpOp::Lt, CmpOp::Le | CmpOp::Ne) => true,
        (CmpOp::Gt, CmpOp::Ge | CmpOp::Ne) => true,
        (CmpOp::Eq, CmpOp::Le | CmpOp::Ge) => true,
        _ => false,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum IvRepr {
    U16,
    S16,
    U32,
    S32,
    U64,
    S64,
    B32,
    B64,
}

impl IvRepr {
    fn is_unsigned(self) -> bool {
        matches!(self, Self::U16 | Self::U32 | Self::U64)
    }

    fn bounds(self) -> Option<(i64, i64)> {
        match self {
            Self::U16 => Some((0, i64::from(u16::MAX))),
            Self::S16 => Some((i64::from(i16::MIN), i64::from(i16::MAX))),
            Self::U32 => Some((0, i64::from(u32::MAX))),
            Self::S32 => Some((i64::from(i32::MIN), i64::from(i32::MAX))),
            Self::U64 => Some((0, i64::MAX)),
            Self::S64 => Some((i64::MIN, i64::MAX)),
            Self::B32 | Self::B64 => None,
        }
    }

    fn width_bits(self) -> u32 {
        match self {
            Self::U16 | Self::S16 => 16,
            Self::U32 | Self::S32 | Self::B32 => 32,
            Self::U64 | Self::S64 | Self::B64 => 64,
        }
    }
}

pub(super) fn parse_iv_repr(inst: &PtxInst) -> Option<IvRepr> {
    for m in &inst.modifiers {
        match m.as_str() {
            "u16" => return Some(IvRepr::U16),
            "s16" => return Some(IvRepr::S16),
            "u32" => return Some(IvRepr::U32),
            "s32" => return Some(IvRepr::S32),
            "u64" => return Some(IvRepr::U64),
            "s64" => return Some(IvRepr::S64),
            "b32" => return Some(IvRepr::B32),
            "b64" => return Some(IvRepr::B64),
            _ => {}
        }
    }
    None
}

fn intersect_iv_reprs(upd: Option<IvRepr>, cmp: Option<IvRepr>) -> Option<(i64, i64)> {
    let upd_r = upd?;
    let cmp_r = cmp?;
    let eff_cmp = match cmp_r {
        IvRepr::B32 | IvRepr::B64 => {
            if cmp_r.width_bits() == upd_r.width_bits() {
                upd_r
            } else {
                return None;
            }
        }
        other => other,
    };
    let eff_upd = match upd_r {
        IvRepr::B32 | IvRepr::B64 => {
            if upd_r.width_bits() == eff_cmp.width_bits() {
                eff_cmp
            } else {
                return None;
            }
        }
        other => other,
    };
    let (u_lo, u_hi) = eff_upd.bounds()?;
    let (c_lo, c_hi) = eff_cmp.bounds()?;
    let lo = u_lo.max(c_lo);
    let hi = u_hi.min(c_hi);
    (lo <= hi).then_some((lo, hi))
}

struct CoupledIvSpec {
    reg: String,
    init_val: SymVal,
    step: i64,
    iv_var_id: Option<u32>,
    sym_row_step: Option<i64>,
}

struct LoopPrepResult {
    recorded_ivs: BTreeMap<String, (LinearExpr, i64, u32)>,
    iv_candidates: Vec<LoopIvCandidate>,
    all_loop_iv_ids: BTreeSet<u32>,
    toggle_candidates: Vec<(u32, i64)>,
    stage_var_shifts: Vec<(u32, u32)>,
    ring_stage_links: Vec<(u32, i64, i64)>,
    trip_var: u32,
    coupled_ivs: Vec<CoupledIvSpec>,
}

fn compute_exact_loop_trips(
    b: &LoopBound,
    loop_kind: LoopKind,
    var_table: &crate::ptx::VarTable,
) -> Option<LinearExpr> {
    let eff_step = b.iv_coeff.checked_mul(b.step)?;
    if eff_step == 0 {
        return None;
    }
    let init_scaled = expr_scale(&b.init, b.iv_coeff);
    match loop_kind {
        LoopKind::DoWhile => {
            if !matches!(b.op, CmpOp::Ne | CmpOp::Lt | CmpOp::Gt) {
                return None;
            }
            let after_last = expr_add(&b.bound, &expr_const(eff_step));
            let span = expr_sub(&after_last, &init_scaled);
            let trips = expr_div_exact(&span, eff_step)?;
            if matches!(b.op, CmpOp::Ne)
                || var_table.expr_is_provably_nonneg(&expr_sub(&trips, &expr_const(1)))
            {
                Some(trips)
            } else {
                None
            }
        }
        LoopKind::While => {
            if !matches!(b.op, CmpOp::Ne | CmpOp::Lt | CmpOp::Gt) {
                return None;
            }
            let span = expr_sub(&b.bound, &init_scaled);
            let trips = expr_div_exact(&span, eff_step)?;
            if var_table.expr_is_provably_nonneg(&trips) {
                Some(trips)
            } else {
                None
            }
        }
    }
}

fn advance_coupled_sym_val(
    init_val: &SymVal,
    trips: &LinearExpr,
    step: i64,
    sym_row_step: Option<i64>,
    buffers_by_id: &BTreeMap<u32, super::BufferMeta>,
) -> Option<SymVal> {
    match init_val {
        SymVal::Linear { expr, width } => Some(SymVal::Linear {
            expr: expr_add(expr, &expr_scale(trips, step)),
            width: *width,
        }),
        SymVal::WidenedLinear { expr, width } => Some(SymVal::WidenedLinear {
            expr: expr_add(expr, &expr_scale(trips, step)),
            width: *width,
        }),
        SymVal::GlobalPtr {
            buf_id,
            byte_offset,
            row_col,
            nd_coords,
            addr_width,
            slot_expr,
            rank_coord,
            is_multicast,
            is_cross_rank,
        } => {
            if let Some(row_step) = sym_row_step {
                let (r, c) = row_col.as_ref()?;
                return Some(SymVal::GlobalPtr {
                    buf_id: *buf_id,
                    byte_offset: None,
                    row_col: Some((expr_add(r, &expr_scale(trips, row_step)), c.duplicate())),
                    nd_coords: None,
                    addr_width: *addr_width,
                    slot_expr: slot_expr.as_ref().map(LinearExpr::duplicate),
                    rank_coord: rank_coord.as_ref().map(LinearExpr::duplicate),
                    is_multicast: *is_multicast,
                    is_cross_rank: *is_cross_rank,
                });
            }
            let elem_b = i64::from(buffers_by_id.get(buf_id).map(|m| m.elem_bytes).unwrap_or(1));
            let delta = expr_scale(trips, step);
            let next_off = byte_offset.as_ref().map(|bo| expr_add(bo, &delta));
            let next_rc = row_col.as_ref().and_then(|(r, c)| {
                expr_div_exact(&delta, elem_b).map(|dc| (r.duplicate(), expr_add(c, &dc)))
            });
            let next_nd = nd_coords.as_ref().and_then(|cs| {
                let dc = expr_div_exact(&delta, elem_b)?;
                let mut out: Vec<LinearExpr> = cs.iter().map(LinearExpr::duplicate).collect();
                if let Some(last) = out.last_mut() {
                    *last = expr_add(last, &dc);
                    Some(out)
                } else {
                    None
                }
            });
            if next_off.is_some() || next_rc.is_some() || next_nd.is_some() {
                Some(SymVal::GlobalPtr {
                    buf_id: *buf_id,
                    byte_offset: next_off,
                    row_col: next_rc,
                    nd_coords: next_nd,
                    addr_width: *addr_width,
                    slot_expr: slot_expr.as_ref().map(LinearExpr::duplicate),
                    rank_coord: rank_coord.as_ref().map(LinearExpr::duplicate),
                    is_multicast: *is_multicast,
                    is_cross_rank: *is_cross_rank,
                })
            } else {
                None
            }
        }
        SymVal::SharedPtr {
            region_id,
            byte_offset,
            swizzle,
            target_rank,
        } => Some(SymVal::SharedPtr {
            region_id: *region_id,
            byte_offset: expr_add(byte_offset, &expr_scale(trips, step)),
            swizzle: swizzle.clone(),
            target_rank: target_rank.as_ref().map(LinearExpr::duplicate),
        }),
        SymVal::GmmaDesc {
            region_id,
            byte_offset,
            lbo_bytes,
            sbo_bytes,
            swizzle,
            encoded_const,
        } => Some(SymVal::GmmaDesc {
            region_id: *region_id,
            byte_offset: expr_add(byte_offset, &expr_scale(trips, step.saturating_mul(16))),
            lbo_bytes: *lbo_bytes,
            sbo_bytes: *sbo_bytes,
            swizzle: *swizzle,
            encoded_const: *encoded_const,
        }),
        _ => None,
    }
}

struct LoopIvCandidate {
    iv_var_id: u32,
    iv_scope: VarScope,
    init: LinearExpr,
    step: i64,
    upd_repr: Option<IvRepr>,
}

fn record_parity_toggle(parity_toggles: &mut BTreeMap<String, Option<u32>>, dst: &str) {
    parity_toggles
        .entry(dst.to_string())
        .and_modify(|prev| {
            *prev = match *prev {
                Some(cnt) => cnt.checked_add(1),
                None => None,
            };
        })
        .or_insert(Some(1));
}

fn record_iv_step(
    step_by_reg: &mut BTreeMap<String, Option<(i64, Option<IvRepr>)>>,
    dst: &str,
    step: i64,
    upd_repr: Option<IvRepr>,
) {
    step_by_reg
        .entry(dst.to_string())
        .and_modify(|prev| {
            *prev = match *prev {
                Some((a, prev_repr))
                    if a.signum() == step.signum() && a != 0 && prev_repr == upd_repr =>
                {
                    a.checked_add(step).map(|s| (s, prev_repr))
                }
                _ => None,
            };
        })
        .or_insert(Some((step, upd_repr)));
}

/// Computes blocks inside `loop_nodes` guaranteed to execute exactly once on every taken back-edge
/// iteration (strictly outside inner loops and dominating every latch via `cfg.dom`).
fn compute_uncond_body_blocks(
    cfg: &Cfg,
    header: usize,
    body_start: usize,
    loop_nodes: &BTreeSet<usize>,
    include_header: bool,
) -> BTreeSet<usize> {
    let mut inner_loop_nodes: BTreeSet<usize> = BTreeSet::new();
    for (&ih, inodes) in &cfg.loops {
        if ih != header && loop_nodes.contains(&ih) {
            inner_loop_nodes.extend(inodes.iter().copied());
        }
    }
    let latches: Vec<usize> = cfg
        .back_edges
        .iter()
        .filter_map(|&(u, h)| (h == header && loop_nodes.contains(&u)).then_some(u))
        .collect();
    if latches.is_empty() || !loop_nodes.contains(&body_start) {
        return BTreeSet::new();
    }
    loop_nodes
        .iter()
        .copied()
        .filter(|&cand| {
            (include_header || cand != header)
                && !inner_loop_nodes.contains(&cand)
                && latches.iter().all(|&l| cfg.dom[l].contains(&cand))
        })
        .collect()
}

fn collect_pred_conjuncts(pred: &PredVal, out: &mut Vec<LinearCmp>) {
    match pred {
        PredVal::Cmp(c) => out.push(c.duplicate()),
        PredVal::And(a, b) => {
            collect_pred_conjuncts(a, out);
            collect_pred_conjuncts(b, out);
        }
        PredVal::Const(_) | PredVal::Or(_, _) | PredVal::Opaque { .. } => {}
    }
}

fn collect_ring_cycles(
    stage_var_shifts: &[(u32, u32)],
    ring_stage_links: &[(u32, i64, i64)],
    toggle_candidates: &[(u32, i64)],
) -> Vec<(Vec<u32>, i64, i64)> {
    let shift_map: BTreeMap<u32, u32> = stage_var_shifts.iter().copied().collect();
    let mut out = Vec::new();
    for &(s0, n_st, init_0) in ring_stage_links {
        let mut cycle = vec![s0];
        let mut cur = s0;
        for _ in 1..(n_st as usize) {
            if let Some(&next) = shift_map.get(&cur) {
                cycle.push(next);
                cur = next;
            } else {
                break;
            }
        }
        out.push((cycle, n_st, init_0));
    }
    for &(tv, init_c) in toggle_candidates {
        out.push((vec![tv], 2, init_c));
    }
    out
}

fn extract_loop_bound(
    cont_pred: &PredVal,
    cmp_reprs: &[(LinearCmp, Option<IvRepr>)],
    iv_candidates: &[LoopIvCandidate],
    all_loop_iv_ids: &BTreeSet<u32>,
    toggle_var_id: Option<u32>,
    stage_var_shifts: Vec<(u32, u32)>,
) -> Option<LoopBound> {
    let mut conjuncts = Vec::new();
    collect_pred_conjuncts(cont_pred, &mut conjuncts);

    for cmp in &conjuncts {
        let cmp_repr = cmp_reprs
            .iter()
            .rev()
            .find(|(hc, _)| hc == cmp)
            .and_then(|(_, r)| *r);
        let diff = expr_sub(&cmp.lhs, &cmp.rhs);
        for cand in iv_candidates {
            let mut iv_coeff: i64 = 0;
            let mut rest_terms = Vec::new();
            let mut coeff_ok = true;
            for t in &diff.terms {
                if t.var_id == cand.iv_var_id {
                    match iv_coeff.checked_add(t.coeff) {
                        Some(v) => iv_coeff = v,
                        None => {
                            coeff_ok = false;
                            break;
                        }
                    }
                } else {
                    rest_terms.push(*t);
                }
            }
            if !coeff_ok || iv_coeff == 0 {
                continue;
            }
            let (norm_coeff, norm_op, bound_expr) = if iv_coeff > 0 {
                let mut neg_terms = Vec::with_capacity(rest_terms.len());
                let mut neg_ok = true;
                for t in rest_terms {
                    match t.coeff.checked_neg() {
                        Some(nc) => neg_terms.push(LinearTerm {
                            coeff: nc,
                            var_id: t.var_id,
                            scope: t.scope,
                        }),
                        None => {
                            neg_ok = false;
                            break;
                        }
                    }
                }
                let Some(neg_const) = diff.constant.checked_neg() else {
                    continue;
                };
                if !neg_ok {
                    continue;
                }
                (
                    iv_coeff,
                    cmp.op,
                    LinearExpr {
                        terms: neg_terms,
                        constant: neg_const,
                    },
                )
            } else {
                let Some(pos_coeff) = iv_coeff.checked_neg() else {
                    continue;
                };
                (
                    pos_coeff,
                    flip_cmp_op(cmp.op),
                    LinearExpr {
                        terms: rest_terms,
                        constant: diff.constant,
                    },
                )
            };

            if matches!(norm_op, CmpOp::Eq) {
                continue;
            }
            if bound_expr
                .terms
                .iter()
                .any(|t| all_loop_iv_ids.contains(&t.var_id))
            {
                continue;
            }
            if cand.init.terms.iter().any(|t| t.var_id == cand.iv_var_id) {
                continue;
            }
            let Some((min_repr, max_repr)) = intersect_iv_reprs(cand.upd_repr, cmp_repr) else {
                continue;
            };
            return Some(LoopBound {
                iv_var_id: cand.iv_var_id,
                iv_scope: cand.iv_scope,
                iv_coeff: norm_coeff,
                op: norm_op,
                bound: bound_expr,
                init: cand.init.duplicate(),
                step: cand.step,
                min_repr,
                max_repr,
                body_guard: None,
                toggle_var_id,
                stage_var_shifts,
            });
        }
    }
    None
}
