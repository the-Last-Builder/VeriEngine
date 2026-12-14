//! Affine symbolic evaluation, predicate algebra, and instruction dataflow transfer.

use super::LowerCtx;
use super::abi::{SyncParamRole, split_by_constant_stride};
use super::control::parse_iv_repr;
use crate::ptx::ast::{Operand, PredGuard, PtxInst};
use crate::ptx::sym::{
    NdStride, PredVal, SymEnv, SymVal, VarUniformity, combine_scopes, combine_width, expr_add,
    expr_add_checked, expr_as_const, expr_const, expr_div_exact, expr_normalize, expr_scale,
    expr_scale_checked, expr_scope, expr_sub, expr_sub_checked, expr_var, sym_scope, sym_scope_opt,
    verify_magic_div_s32, verify_magic_div_u32, verify_xor_swizzle,
};
use std::collections::BTreeSet;
use verikernel_core::ir::{
    AddrWidth, CmpOp, CoreInst, CoreStmt, LinearCmp, LinearExpr, LinearTerm, SwizzleKind, VarScope,
};

impl<'a> LowerCtx<'a> {
    pub(super) fn sync_param_sym(&self, channel_id: u32, role: SyncParamRole) -> SymVal {
        match role {
            SyncParamRole::Epoch => SymVal::SyncEpochPtr {
                channel_id,
                byte_offset: expr_const(0),
            },
            SyncParamRole::MailboxPeerTable => SymVal::SyncMailboxPeerTablePtr {
                channel_id,
                byte_offset: expr_const(0),
            },
            SyncParamRole::MailboxLocalBuf => SymVal::SyncMailboxLocalPtr {
                channel_id,
                byte_offset: expr_const(0),
            },
            SyncParamRole::MulticastCounter => SymVal::SyncMulticastCounterPtr {
                channel_id,
                byte_offset: expr_const(0),
                is_multicast: true,
            },
            SyncParamRole::MulticastLocalBuf => SymVal::SyncMulticastCounterPtr {
                channel_id,
                byte_offset: expr_const(0),
                is_multicast: false,
            },
        }
    }

    pub(super) fn eval_operand(&self, op: &Operand, env: &SymEnv) -> SymVal {
        match op {
            Operand::ImmInt(v) => SymVal::Linear {
                expr: expr_const(*v),
                width: AddrWidth::U64Offset,
            },
            Operand::ImmF32Bits(_)
            | Operand::ImmF64Bits(_)
            | Operand::DualReg(_, _)
            | Operand::Discard => SymVal::Opaque {
                scope: VarScope::WorldUniform,
            },
            Operand::Tuple(items) => {
                let mut scope = VarScope::WorldUniform;
                for item in items {
                    let sv = self.eval_operand(item, env);
                    scope = combine_scopes(scope, sym_scope(&sv));
                }
                SymVal::Opaque { scope }
            }
            Operand::TensorCoord { base, coords } => {
                let mut scope = if base.starts_with('%') {
                    sym_scope(&self.eval_reg(base, env))
                } else {
                    VarScope::WorldUniform
                };
                for c in coords {
                    let sv = self.eval_operand(c, env);
                    scope = combine_scopes(scope, sym_scope(&sv));
                }
                SymVal::Opaque { scope }
            }
            Operand::Ident(name) => {
                if let Some(sm) = self.smem_by_name.get(name) {
                    SymVal::SharedPtr {
                        region_id: sm.region_id,
                        byte_offset: expr_const(0),
                        swizzle: None,
                        target_rank: None,
                    }
                } else if let Some(b) = self.local_slice_buffers_by_param.get(name) {
                    SymVal::GlobalPtr {
                        buf_id: b.buf_id,
                        byte_offset: Some(expr_const(0)),
                        row_col: None,
                        nd_coords: None,
                        addr_width: AddrWidth::U64Offset,
                        slot_expr: None,
                        rank_coord: self.rank_expr.as_ref().map(LinearExpr::duplicate),
                        is_multicast: false,
                        is_cross_rank: false,
                    }
                } else if let Some(b) = self.multicast_buffers_by_param.get(name) {
                    SymVal::GlobalPtr {
                        buf_id: b.buf_id,
                        byte_offset: Some(expr_const(0)),
                        row_col: None,
                        nd_coords: None,
                        addr_width: AddrWidth::U64Offset,
                        slot_expr: None,
                        rank_coord: None,
                        is_multicast: true,
                        is_cross_rank: true,
                    }
                } else if let Some(&target_buf_id) = self.peer_tables_by_param.get(name) {
                    SymVal::PeerTablePtr {
                        target_buf_id,
                        byte_offset: expr_const(0),
                    }
                } else if let Some(&(ch_id, role)) = self.sync_params_by_param.get(name) {
                    self.sync_param_sym(ch_id, role)
                } else if let Some(b) = self
                    .buffers_by_param
                    .get(name)
                    .or_else(|| self.const_buffers_by_name.get(name))
                {
                    SymVal::GlobalPtr {
                        buf_id: b.buf_id,
                        byte_offset: Some(expr_const(0)),
                        row_col: Some((expr_const(0), expr_const(0))),
                        nd_coords: None,
                        addr_width: AddrWidth::U64Offset,
                        slot_expr: None,
                        rank_coord: None,
                        is_multicast: false,
                        is_cross_rank: false,
                    }
                } else if let Some(tm) = self.tensor_maps_by_param.get(name) {
                    SymVal::TensorMapDesc {
                        map_id: tm.map_id,
                        map_name: tm.map_name.clone(),
                        is_generic: false,
                    }
                } else if let Some(e) = self.scalars_by_param.get(name) {
                    SymVal::Linear {
                        expr: e.duplicate(),
                        width: AddrWidth::U64Offset,
                    }
                } else {
                    SymVal::Opaque {
                        scope: VarScope::WorldUniform,
                    }
                }
            }
            Operand::Reg(r) => self.eval_reg(r, env),
            Operand::Mem { base, offset } => {
                let base_val = if base.starts_with('%') {
                    self.eval_reg(base, env)
                } else if let Some(sm) = self.smem_by_name.get(base) {
                    SymVal::SharedPtr {
                        region_id: sm.region_id,
                        byte_offset: expr_const(0),
                        swizzle: None,
                        target_rank: None,
                    }
                } else if let Some(b) = self.local_slice_buffers_by_param.get(base) {
                    SymVal::GlobalPtr {
                        buf_id: b.buf_id,
                        byte_offset: Some(expr_const(0)),
                        row_col: None,
                        nd_coords: None,
                        addr_width: AddrWidth::U64Offset,
                        slot_expr: None,
                        rank_coord: self.rank_expr.as_ref().map(LinearExpr::duplicate),
                        is_multicast: false,
                        is_cross_rank: false,
                    }
                } else if let Some(b) = self.multicast_buffers_by_param.get(base) {
                    SymVal::GlobalPtr {
                        buf_id: b.buf_id,
                        byte_offset: Some(expr_const(0)),
                        row_col: None,
                        nd_coords: None,
                        addr_width: AddrWidth::U64Offset,
                        slot_expr: None,
                        rank_coord: None,
                        is_multicast: true,
                        is_cross_rank: true,
                    }
                } else if let Some(&target_buf_id) = self.peer_tables_by_param.get(base) {
                    SymVal::PeerTablePtr {
                        target_buf_id,
                        byte_offset: expr_const(0),
                    }
                } else if let Some(&(ch_id, role)) = self.sync_params_by_param.get(base) {
                    self.sync_param_sym(ch_id, role)
                } else if let Some(b) = self
                    .buffers_by_param
                    .get(base)
                    .or_else(|| self.const_buffers_by_name.get(base))
                {
                    SymVal::GlobalPtr {
                        buf_id: b.buf_id,
                        byte_offset: Some(expr_const(0)),
                        row_col: Some((expr_const(0), expr_const(0))),
                        nd_coords: None,
                        addr_width: AddrWidth::U64Offset,
                        slot_expr: None,
                        rank_coord: None,
                        is_multicast: false,
                        is_cross_rank: false,
                    }
                } else if *offset == 0
                    && let Some(tm) = self.tensor_maps_by_param.get(base)
                {
                    SymVal::TensorMapDesc {
                        map_id: tm.map_id,
                        map_name: tm.map_name.clone(),
                        is_generic: false,
                    }
                } else {
                    SymVal::Opaque {
                        scope: VarScope::ThreadLocal,
                    }
                };
                self.offset_sym(base_val, *offset)
            }
        }
    }

    pub(super) fn eval_reg(&self, r: &str, env: &SymEnv) -> SymVal {
        let u64_lin = |id, scope| SymVal::Linear {
            expr: expr_var(id, scope),
            width: AddrWidth::U64Offset,
        };
        match r {
            "%tid.x" => u64_lin(self.tid_x_var, VarScope::ThreadLocal),
            "%tid.y" => u64_lin(self.tid_y_var, VarScope::ThreadLocal),
            "%tid.z" => u64_lin(self.tid_z_var, VarScope::ThreadLocal),
            "%ntid.x" => SymVal::Linear {
                expr: expr_const(i64::from(self.launch.block[0])),
                width: AddrWidth::U64Offset,
            },
            "%ntid.y" => SymVal::Linear {
                expr: expr_const(i64::from(self.launch.block[1])),
                width: AddrWidth::U64Offset,
            },
            "%ntid.z" => SymVal::Linear {
                expr: expr_const(i64::from(self.launch.block[2])),
                width: AddrWidth::U64Offset,
            },
            "%laneid" => u64_lin(self.laneid_var, VarScope::ThreadLocal),
            "%ctaid.x" => u64_lin(self.ctaid_vars[0], VarScope::WorldUniform),
            "%ctaid.y" => u64_lin(self.ctaid_vars[1], VarScope::WorldUniform),
            "%ctaid.z" => u64_lin(self.ctaid_vars[2], VarScope::WorldUniform),
            "%nctaid.x" => u64_lin(self.nctaid_vars[0], VarScope::WorldUniform),
            "%nctaid.y" => u64_lin(self.nctaid_vars[1], VarScope::WorldUniform),
            "%nctaid.z" => u64_lin(self.nctaid_vars[2], VarScope::WorldUniform),
            "%cluster_ctarank" => u64_lin(self.cluster_rank_var, VarScope::WorldUniform),
            "%cluster_nctarank" => SymVal::Linear {
                expr: expr_const(i64::from(self.launch.cluster_ctas.max(1))),
                width: AddrWidth::U64Offset,
            },
            _ => env.regs.get(r).cloned().unwrap_or(SymVal::Opaque {
                scope: VarScope::ThreadLocal,
            }),
        }
    }

    pub(super) fn sym_as_linear(&self, v: &SymVal) -> Option<(LinearExpr, AddrWidth)> {
        match v {
            SymVal::Linear { expr, width } | SymVal::WidenedLinear { expr, width } => {
                Some((expr.duplicate(), *width))
            }
            SymVal::LoadedVal {
                scope,
                sym_var: Some(vid),
                ..
            } => Some((expr_var(*vid, *scope), AddrWidth::U64Offset)),
            SymVal::ParityToggle { var_id, flipped } => {
                let sc = self
                    .var_table
                    .get(*var_id)
                    .map(|v| v.scope())
                    .unwrap_or(VarScope::WorldUniform);
                let base = expr_var(*var_id, sc);
                let expr = if *flipped {
                    expr_sub(&expr_const(1), &base)
                } else {
                    base
                };
                Some((expr, AddrWidth::U64Offset))
            }
            SymVal::XorSwizzleTerm {
                linear_val: Some(expr),
                ..
            } => Some((expr.duplicate(), AddrWidth::U32Offset)),
            _ => None,
        }
    }

    fn offset_sym(&self, base: SymVal, delta: i64) -> SymVal {
        if delta == 0 {
            return base;
        }
        match base {
            SymVal::Linear { expr, width } => SymVal::Linear {
                expr: expr_add(&expr, &expr_const(delta)),
                width,
            },
            SymVal::SharedPtr {
                region_id,
                byte_offset,
                swizzle,
                target_rank,
            } => SymVal::SharedPtr {
                region_id,
                byte_offset: expr_add(&byte_offset, &expr_const(delta)),
                swizzle: if swizzle.is_some() && delta % 16 != 0 {
                    None
                } else {
                    swizzle
                },
                target_rank,
            },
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
                let elem_b = i64::from(
                    self.buffers_by_id
                        .get(&buf_id)
                        .map(|m| m.elem_bytes)
                        .unwrap_or(1),
                );
                let next_rc = row_col.and_then(|(r, c)| {
                    if delta % elem_b == 0 {
                        Some((r, expr_add(&c, &expr_const(delta / elem_b))))
                    } else {
                        None
                    }
                });
                let next_nd = nd_coords.and_then(|mut cs| {
                    if delta % elem_b == 0
                        && let Some(last) = cs.last_mut()
                    {
                        *last = expr_add(last, &expr_const(delta / elem_b));
                        Some(cs)
                    } else {
                        None
                    }
                });
                SymVal::GlobalPtr {
                    buf_id,
                    byte_offset: byte_offset.map(|bo| expr_add(&bo, &expr_const(delta))),
                    row_col: next_rc,
                    nd_coords: next_nd,
                    addr_width,
                    slot_expr,
                    rank_coord,
                    is_multicast,
                    is_cross_rank,
                }
            }
            SymVal::PeerTablePtr {
                target_buf_id,
                byte_offset,
            } => SymVal::PeerTablePtr {
                target_buf_id,
                byte_offset: expr_add(&byte_offset, &expr_const(delta)),
            },
            SymVal::SyncEpochPtr {
                channel_id,
                byte_offset,
            } => SymVal::SyncEpochPtr {
                channel_id,
                byte_offset: expr_add(&byte_offset, &expr_const(delta)),
            },
            SymVal::SyncMailboxPeerTablePtr {
                channel_id,
                byte_offset,
            } => SymVal::SyncMailboxPeerTablePtr {
                channel_id,
                byte_offset: expr_add(&byte_offset, &expr_const(delta)),
            },
            SymVal::SyncMailboxPeerPtr {
                channel_id,
                peer_rank,
                byte_offset,
            } => SymVal::SyncMailboxPeerPtr {
                channel_id,
                peer_rank,
                byte_offset: expr_add(&byte_offset, &expr_const(delta)),
            },
            SymVal::SyncMailboxLocalPtr {
                channel_id,
                byte_offset,
            } => SymVal::SyncMailboxLocalPtr {
                channel_id,
                byte_offset: expr_add(&byte_offset, &expr_const(delta)),
            },
            SymVal::SyncMulticastCounterPtr {
                channel_id,
                byte_offset,
                is_multicast,
            } => SymVal::SyncMulticastCounterPtr {
                channel_id,
                byte_offset: expr_add(&byte_offset, &expr_const(delta)),
                is_multicast,
            },
            other => other,
        }
    }

    pub(super) fn eval_pred(&self, guard: &PredGuard, env: &SymEnv) -> PredVal {
        let base = env
            .preds
            .get(&guard.pred_reg)
            .cloned()
            .unwrap_or(PredVal::Opaque {
                scope: VarScope::ThreadLocal,
            });
        if guard.negated { base.negated() } else { base }
    }

    pub(super) fn refine_lane_mask(&self, pred: &PredVal, cur_mask: u32) -> u32 {
        if pred.is_cta_uniform() || self.is_warp_uniform(pred) {
            return cur_mask;
        }
        if let Some(mask) = self.eval_lane_only_pred(pred) {
            return cur_mask & mask;
        }
        0
    }

    fn is_warp_uniform(&self, pred: &PredVal) -> bool {
        match pred {
            PredVal::Const(_) => true,
            PredVal::Cmp(c) => {
                self.expr_is_warp_uniform(&c.lhs) && self.expr_is_warp_uniform(&c.rhs)
            }
            PredVal::And(a, b) | PredVal::Or(a, b) => {
                self.is_warp_uniform(a) && self.is_warp_uniform(b)
            }
            PredVal::Opaque { scope } => matches!(
                scope,
                VarScope::WorldUniform
                    | VarScope::CtaUniform
                    | VarScope::WarpgroupUniform
                    | VarScope::WarpUniform
            ),
        }
    }

    fn expr_is_warp_uniform(&self, e: &LinearExpr) -> bool {
        e.terms.iter().all(|t| {
            matches!(
                t.scope,
                VarScope::WorldUniform
                    | VarScope::CtaUniform
                    | VarScope::WarpgroupUniform
                    | VarScope::WarpUniform
            ) || t.var_id == self.warpid_var
                || t.var_id == self.warpgroup_id_var
                || t.var_id == self.wg_warp_var
        })
    }

    /// Normalizes canonical 1D `tid.x` / `warpid` threshold comparisons into their mathematically
    /// equivalent `WarpgroupUniform` (`warpgroup_id`) or `WarpUniform` (`warpid`) comparisons.
    fn normalize_warpgroup_warp_cmp(
        &self,
        lhs: LinearExpr,
        op: CmpOp,
        rhs: LinearExpr,
    ) -> LinearCmp {
        let is_1d = self.launch.block[1] == 1 && self.launch.block[2] == 1;
        let try_norm =
            |var_e: &LinearExpr, cmp_op: CmpOp, const_e: &LinearExpr| -> Option<LinearCmp> {
                let c = expr_as_const(const_e)?;
                let (target_var, target_scope, stride) =
                    if is_1d && is_unit_var(var_e, self.tid_x_var) {
                        if (c % 128 == 0 && matches!(cmp_op, CmpOp::Lt | CmpOp::Ge))
                            || ((c + 1) % 128 == 0 && matches!(cmp_op, CmpOp::Le | CmpOp::Gt))
                        {
                            (self.warpgroup_id_var, VarScope::WarpgroupUniform, 128i64)
                        } else if (c % 32 == 0 && matches!(cmp_op, CmpOp::Lt | CmpOp::Ge))
                            || ((c + 1) % 32 == 0 && matches!(cmp_op, CmpOp::Le | CmpOp::Gt))
                        {
                            (self.warpid_var, VarScope::WarpUniform, 32i64)
                        } else {
                            return None;
                        }
                    } else if is_unit_var(var_e, self.warpid_var)
                        && ((c % 4 == 0 && matches!(cmp_op, CmpOp::Lt | CmpOp::Ge))
                            || ((c + 1) % 4 == 0 && matches!(cmp_op, CmpOp::Le | CmpOp::Gt)))
                    {
                        (self.warpgroup_id_var, VarScope::WarpgroupUniform, 4i64)
                    } else {
                        return None;
                    };
                let (norm_op, k) = match cmp_op {
                    CmpOp::Lt => (CmpOp::Lt, c.div_euclid(stride)),
                    CmpOp::Ge => (CmpOp::Ge, c.div_euclid(stride)),
                    CmpOp::Le => (CmpOp::Lt, (c + 1).div_euclid(stride)),
                    CmpOp::Gt => (CmpOp::Ge, (c + 1).div_euclid(stride)),
                    CmpOp::Eq | CmpOp::Ne => return None,
                };
                Some(LinearCmp {
                    lhs: expr_var(target_var, target_scope),
                    op: norm_op,
                    rhs: expr_const(k),
                })
            };
        if let Some(c) = try_norm(&lhs, op, &rhs) {
            return c;
        }
        let flipped_op = match op {
            CmpOp::Eq => CmpOp::Eq,
            CmpOp::Ne => CmpOp::Ne,
            CmpOp::Lt => CmpOp::Gt,
            CmpOp::Le => CmpOp::Ge,
            CmpOp::Gt => CmpOp::Lt,
            CmpOp::Ge => CmpOp::Le,
        };
        if let Some(c) = try_norm(&rhs, flipped_op, &lhs) {
            return c;
        }
        LinearCmp { lhs, op, rhs }
    }

    fn merge_gmma_desc_const(
        region_id: u32,
        byte_offset: LinearExpr,
        prev_encoded: u64,
        const_bits: u64,
    ) -> Option<SymVal> {
        if (const_bits & 0x3fff) != 0 {
            return None;
        }
        let encoded = prev_encoded | const_bits;
        let allowed_mask: u64 = (0x3fffu64 << 16) | (0x3fffu64 << 32) | (0x3u64 << 62);
        if (encoded & !allowed_mask) != 0 {
            return None;
        }
        let lbo_bytes = (((encoded >> 16) & 0x3fff) as u32).saturating_mul(16);
        let sbo_bytes = (((encoded >> 32) & 0x3fff) as u32).saturating_mul(16);
        let swizzle = match (encoded >> 62) & 0x3 {
            0 => SwizzleKind::Linear,
            1 => SwizzleKind::Xor128B,
            2 => SwizzleKind::Xor64B,
            3 => SwizzleKind::Xor32B,
            _ => return None,
        };
        Some(SymVal::GmmaDesc {
            region_id,
            byte_offset,
            lbo_bytes,
            sbo_bytes,
            swizzle,
            encoded_const: encoded,
        })
    }

    fn eval_lane_only_pred(&self, pred: &PredVal) -> Option<u32> {
        match pred {
            PredVal::Const(true) => Some(0xFFFF_FFFF),
            PredVal::Const(false) => Some(0),
            PredVal::And(a, b) => Some(self.eval_lane_only_pred(a)? & self.eval_lane_only_pred(b)?),
            PredVal::Or(a, b) => Some(self.eval_lane_only_pred(a)? | self.eval_lane_only_pred(b)?),
            PredVal::Cmp(c) => {
                let mut mask = 0u32;
                for lane in 0..32i64 {
                    let lv = self.eval_lane_only_expr(&c.lhs, lane)?;
                    let rv = self.eval_lane_only_expr(&c.rhs, lane)?;
                    let ok = match c.op {
                        CmpOp::Eq => lv == rv,
                        CmpOp::Ne => lv != rv,
                        CmpOp::Lt => lv < rv,
                        CmpOp::Le => lv <= rv,
                        CmpOp::Gt => lv > rv,
                        CmpOp::Ge => lv >= rv,
                    };
                    if ok {
                        mask |= 1u32 << (lane as u32);
                    }
                }
                Some(mask)
            }
            PredVal::Opaque { .. } => None,
        }
    }

    fn eval_lane_only_expr(&self, e: &LinearExpr, lane: i64) -> Option<i64> {
        let single_warp =
            self.launch.block[1] == 1 && self.launch.block[2] == 1 && self.launch.block[0] <= 32;
        let mut val = e.constant;
        for t in &e.terms {
            let term_v =
                if t.var_id == self.laneid_var || (single_warp && t.var_id == self.tid_x_var) {
                    lane
                } else if t.var_id == self.lane_group_var {
                    lane >> 2
                } else if t.var_id == self.lane_bit4_var {
                    (lane >> 4) & 1
                } else if t.var_id == self.lane_bit3_var {
                    (lane >> 3) & 1
                } else if t.var_id == self.lane_bit2_var {
                    (lane >> 2) & 1
                } else if t.var_id == self.lane_bit1_var {
                    (lane >> 1) & 1
                } else if t.var_id == self.lane_bit0_var {
                    lane & 1
                } else {
                    return None;
                };
            val = val.checked_add(t.coeff.checked_mul(term_v)?)?;
        }
        Some(val)
    }

    fn union_source_scopes(&self, operands: &[Operand], env: &SymEnv) -> VarScope {
        if operands.is_empty() {
            return VarScope::ThreadLocal;
        }
        let mut scope = VarScope::WorldUniform;
        for operand in operands {
            let sv = self.eval_operand(operand, env);
            scope = combine_scopes(scope, sym_scope(&sv));
        }
        scope
    }

    fn certify_magic_div(
        &mut self,
        base: &LinearExpr,
        magic: u64,
        signed: bool,
        shift: u32,
    ) -> Option<LinearExpr> {
        if magic == 0 || shift >= 32 || !self.var_table.expr_is_provably_nonneg(base) {
            return None;
        }
        let max_dividend: u64 = if signed {
            match self.var_table.expr_max_val(base) {
                Some(mx) if mx >= 0 && mx <= i64::from(i32::MAX) => mx as u64,
                Some(mx) if mx > i64::from(i32::MAX) => return None,
                _ => i32::MAX as u64,
            }
        } else {
            match self.var_table.expr_max_val(base) {
                Some(mx) if mx >= 0 && mx <= i64::from(u32::MAX) => mx as u64,
                Some(mx) if mx > i64::from(u32::MAX) => return None,
                _ => u64::from(u32::MAX),
            }
        };
        let p = 1u128 << (32 + shift);
        let m = u128::from(magic);
        let approx = p.div_ceil(m);
        for cand in [approx.saturating_sub(1), approx, approx.saturating_add(1)] {
            let Ok(d) = u64::try_from(cand) else {
                continue;
            };
            if d < 2 {
                continue;
            }
            let ok = if signed {
                verify_magic_div_s32(magic, shift, d, max_dividend)
            } else {
                verify_magic_div_u32(magic, shift, d, max_dividend)
            };
            if ok {
                let d_i64 = i64::try_from(d).ok()?;
                let (q, _) = self.var_table.div_mod_const(base, d_i64)?;
                return Some(q);
            }
        }
        None
    }

    fn lane_bits_linear(&self, bits: &[u32]) -> LinearExpr {
        let mut terms = Vec::with_capacity(bits.len());
        for (i, &var_id) in bits.iter().enumerate() {
            terms.push(LinearTerm {
                coeff: 1i64 << i,
                var_id,
                scope: VarScope::ThreadLocal,
            });
        }
        expr_normalize(&terms, 0)
    }

    /// Returns the bit variables `[b0, b1, ...]` of a lane-derived expression, if recognized.
    fn lane_expr_bit_vars(&self, e: &LinearExpr) -> Option<Vec<u32>> {
        let is_1d_block = self.launch.block[1] == 1 && self.launch.block[2] == 1;
        if is_unit_var(e, self.laneid_var) || (is_1d_block && is_unit_var(e, self.tid_x_var)) {
            return Some(vec![
                self.lane_bit0_var,
                self.lane_bit1_var,
                self.lane_bit2_var,
                self.lane_bit3_var,
                self.lane_bit4_var,
            ]);
        }
        if is_unit_var(e, self.lane_group_var) {
            return Some(vec![
                self.lane_bit2_var,
                self.lane_bit3_var,
                self.lane_bit4_var,
            ]);
        }
        // `laneid >> 1 == 2 * lane_group + lane_bit1`
        let shr1 = expr_normalize(
            &[
                LinearTerm {
                    coeff: 2,
                    var_id: self.lane_group_var,
                    scope: VarScope::ThreadLocal,
                },
                LinearTerm {
                    coeff: 1,
                    var_id: self.lane_bit1_var,
                    scope: VarScope::ThreadLocal,
                },
            ],
            0,
        );
        if e == &shr1 {
            return Some(vec![
                self.lane_bit1_var,
                self.lane_bit2_var,
                self.lane_bit3_var,
                self.lane_bit4_var,
            ]);
        }
        // `laneid >> 3 == 2 * lane_bit4 + lane_bit3`
        let shr3 = expr_normalize(
            &[
                LinearTerm {
                    coeff: 2,
                    var_id: self.lane_bit4_var,
                    scope: VarScope::ThreadLocal,
                },
                LinearTerm {
                    coeff: 1,
                    var_id: self.lane_bit3_var,
                    scope: VarScope::ThreadLocal,
                },
            ],
            0,
        );
        if e == &shr3 {
            return Some(vec![self.lane_bit3_var, self.lane_bit4_var]);
        }
        if is_unit_var(e, self.lane_bit4_var) {
            return Some(vec![self.lane_bit4_var]);
        }
        None
    }

    fn match_lane_and_mask(&self, e: &LinearExpr, mask: i64) -> Option<LinearExpr> {
        let k = match mask {
            1 => 1usize,
            3 => 2,
            7 => 3,
            15 => 4,
            31 => 5,
            _ => return None,
        };
        let bits = self.lane_expr_bit_vars(e)?;
        if k == 5 && bits.len() == 5 {
            return Some(expr_var(self.laneid_var, VarScope::ThreadLocal));
        }
        if k == 3 && bits.as_slice() == [self.lane_bit2_var, self.lane_bit3_var, self.lane_bit4_var]
        {
            return Some(expr_var(self.lane_group_var, VarScope::ThreadLocal));
        }
        let take = k.min(bits.len());
        Some(self.lane_bits_linear(&bits[..take]))
    }

    /// Recognizes `((lane_expr & mask) << 4)` already lowered to a linear combination of `lane_bit*`
    /// or `lane_group` so `xor.b32 SharedPtr, shifted_lane_bits` infers canonical XOR swizzles.
    fn match_lane_xor_swizzle(&self, e: &LinearExpr) -> Option<(LinearExpr, i64)> {
        let base = expr_div_exact(e, 16)?;
        let lane_e = expr_var(self.laneid_var, VarScope::ThreadLocal);
        let grp_e = expr_var(self.lane_group_var, VarScope::ThreadLocal);
        let shr1_e = expr_normalize(
            &[
                LinearTerm {
                    coeff: 2,
                    var_id: self.lane_group_var,
                    scope: VarScope::ThreadLocal,
                },
                LinearTerm {
                    coeff: 1,
                    var_id: self.lane_bit1_var,
                    scope: VarScope::ThreadLocal,
                },
            ],
            0,
        );
        let patterns: [(LinearExpr, &[u32], i64); 9] = [
            (lane_e.duplicate(), &[self.lane_bit0_var], 1),
            (
                lane_e.duplicate(),
                &[self.lane_bit0_var, self.lane_bit1_var],
                3,
            ),
            (
                lane_e,
                &[self.lane_bit0_var, self.lane_bit1_var, self.lane_bit2_var],
                7,
            ),
            (shr1_e.duplicate(), &[self.lane_bit1_var], 1),
            (
                shr1_e.duplicate(),
                &[self.lane_bit1_var, self.lane_bit2_var],
                3,
            ),
            (
                shr1_e,
                &[self.lane_bit1_var, self.lane_bit2_var, self.lane_bit3_var],
                7,
            ),
            (grp_e.duplicate(), &[self.lane_bit2_var], 1),
            (
                grp_e.duplicate(),
                &[self.lane_bit2_var, self.lane_bit3_var],
                3,
            ),
            (
                grp_e.duplicate(),
                &[self.lane_bit2_var, self.lane_bit3_var, self.lane_bit4_var],
                7,
            ),
        ];
        if base == grp_e {
            return Some((grp_e, 7));
        }
        for (row, bits, mask) in patterns {
            if base == self.lane_bits_linear(bits) {
                return Some((row, mask));
            }
        }
        None
    }

    fn are_linear_bit_disjoint(&self, hi_part: &LinearExpr, lo_part: &LinearExpr) -> bool {
        let Some((lo, hi)) = self.var_table.expr_bounds(lo_part) else {
            return false;
        };
        if lo < 0 || hi < 0 {
            return false;
        }
        if hi == 0 {
            return true;
        }
        let bits = 64 - (hi as u64).leading_zeros();
        if bits >= 62 {
            return false;
        }
        let modulus = 1i64 << bits;
        self.var_table.expr_is_provably_nonneg(hi_part)
            && self.var_table.expr_is_multiple_of(hi_part, modulus)
    }

    fn is_shared_or_bit_disjoint(
        &self,
        region_id: u32,
        byte_offset: &LinearExpr,
        lo_part: &LinearExpr,
    ) -> bool {
        let Some((lo, hi)) = self.var_table.expr_bounds(lo_part) else {
            return false;
        };
        if lo < 0 || hi < 0 {
            return false;
        }
        if hi == 0 {
            return true;
        }
        let bits = 64 - (hi as u64).leading_zeros();
        if bits >= 31 {
            return false;
        }
        let modulus = 1i64 << bits;
        let region_align = i64::from(self.smem_align_by_id.get(&region_id).copied().unwrap_or(1));
        region_align >= modulus
            && self.var_table.expr_is_provably_nonneg(byte_offset)
            && self.var_table.expr_is_multiple_of(byte_offset, modulus)
    }

    fn bounds_fit_target_int(&self, e: &LinearExpr, dst_mod: &str) -> bool {
        let Some((lo, hi)) = self.var_table.expr_bounds(e) else {
            return false;
        };
        match dst_mod {
            "u8" => lo >= 0 && hi <= i64::from(u8::MAX),
            "s8" => lo >= i64::from(i8::MIN) && hi <= i64::from(i8::MAX),
            "u16" => lo >= 0 && hi <= i64::from(u16::MAX),
            "s16" => lo >= i64::from(i16::MIN) && hi <= i64::from(i16::MAX),
            "u32" => lo >= 0 && hi <= i64::from(u32::MAX),
            "s32" => lo >= i64::from(i32::MIN) && hi <= i64::from(i32::MAX),
            _ => false,
        }
    }

    fn emit_int32_check_if_needed(
        &self,
        site_id: u32,
        e: &LinearExpr,
        signed: bool,
        out: &mut Vec<CoreStmt>,
    ) {
        let target = if signed { "s32" } else { "u32" };
        if !self.bounds_fit_target_int(e, target) {
            out.push(CoreStmt::Inst {
                site_id,
                inst: CoreInst::Int32Check {
                    check_expr: e.duplicate(),
                    signed,
                },
            });
        }
    }

    pub(super) fn update_dataflow(
        &mut self,
        inst: &PtxInst,
        env: &mut SymEnv,
        out: &mut Vec<CoreStmt>,
    ) {
        let op = inst.opcode.as_str();
        let Some(dst_op) = inst.operands.first() else {
            return;
        };
        let Operand::Reg(dst) = dst_op else {
            let scope = if inst.operands.len() > 1 {
                self.union_source_scopes(&inst.operands[1..], env)
            } else {
                VarScope::ThreadLocal
            };
            env.invalidate_dst(dst_op, scope);
            return;
        };
        let dst = dst.clone();

        match op {
            "mov" => {
                if inst.has_modifier("pred") {
                    let pv = self.eval_pred_op(inst.operands.get(1), env);
                    env.preds.insert(dst, pv);
                    return;
                }
                let Some(src_op) = inst.operands.get(1) else {
                    env.regs.insert(
                        dst,
                        SymVal::Opaque {
                            scope: VarScope::ThreadLocal,
                        },
                    );
                    return;
                };
                let v = self.eval_operand(src_op, env);
                env.regs.insert(dst, v);
            }
            "cvta" => {
                let Some(src_op) = inst.operands.get(1) else {
                    env.regs.insert(
                        dst,
                        SymVal::Opaque {
                            scope: VarScope::ThreadLocal,
                        },
                    );
                    return;
                };
                let v = self.eval_operand(src_op, env);
                let is_shared = inst
                    .modifiers
                    .iter()
                    .any(|m| m == "shared" || m.starts_with("shared::"));
                let is_global = inst.modifiers.iter().any(|m| {
                    m == "global"
                        || m.starts_with("global::")
                        || m == "const"
                        || m.starts_with("const::")
                });
                let is_param = inst
                    .modifiers
                    .iter()
                    .any(|m| m == "param" || m.starts_with("param::"));
                let is_to = inst.has_modifier("to");
                let is_global_like_ptr = matches!(
                    v,
                    SymVal::GlobalPtr { .. }
                        | SymVal::PeerTablePtr { .. }
                        | SymVal::SyncEpochPtr { .. }
                        | SymVal::SyncMailboxPeerTablePtr { .. }
                        | SymVal::SyncMailboxPeerPtr { .. }
                        | SymVal::SyncMailboxLocalPtr { .. }
                        | SymVal::SyncMulticastCounterPtr { .. }
                );
                if (is_shared && matches!(v, SymVal::SharedPtr { .. }))
                    || (is_global && is_global_like_ptr)
                    || (is_param && is_global_like_ptr)
                {
                    env.regs.insert(dst, v);
                } else if is_param
                    && !is_to
                    && let SymVal::TensorMapDesc {
                        map_id, map_name, ..
                    } = v
                {
                    env.regs.insert(
                        dst,
                        SymVal::TensorMapDesc {
                            map_id,
                            map_name,
                            is_generic: true,
                        },
                    );
                } else {
                    env.regs.insert(
                        dst,
                        SymVal::Opaque {
                            scope: sym_scope(&v),
                        },
                    );
                }
            }
            "cvt" => {
                if inst.operands.len() >= 3 {
                    let scope = self.union_source_scopes(&inst.operands[1..], env);
                    env.regs.insert(dst, SymVal::Opaque { scope });
                    return;
                }
                let Some(src_op) = inst.operands.get(1) else {
                    env.regs.insert(
                        dst,
                        SymVal::Opaque {
                            scope: VarScope::ThreadLocal,
                        },
                    );
                    return;
                };
                let v = self.eval_operand(src_op, env);
                // Preserve `SharedPtr` and `GmmaDesc` provenance across 32<->64-bit integer conversions.
                if matches!(v, SymVal::SharedPtr { .. } | SymVal::GmmaDesc { .. })
                    && inst.modifiers.windows(2).any(|w| {
                        matches!(
                            (w[0].as_str(), w[1].as_str()),
                            ("u32", "u64")
                                | ("u64", "u32")
                                | ("b32", "b64")
                                | ("b64", "b32")
                                | ("s32", "s64")
                                | ("s64", "s32")
                                | ("u32", "s64")
                                | ("s32", "u64")
                                | ("u64", "s32")
                                | ("s64", "u32")
                        )
                    })
                {
                    env.regs.insert(dst, v);
                    return;
                }
                let is_widening_u64 = inst
                    .modifiers
                    .windows(2)
                    .any(|w| w[0] == "u64" && matches!(w[1].as_str(), "u32" | "u16" | "u8"));
                let is_widening_s64 = inst
                    .modifiers
                    .windows(2)
                    .any(|w| w[0] == "s64" && matches!(w[1].as_str(), "s32" | "s16" | "s8"));
                let narrowing_dst = inst
                    .modifiers
                    .first()
                    .map(String::as_str)
                    .filter(|m| matches!(*m, "u32" | "s32" | "u16" | "s16" | "u8" | "s8"));
                if is_widening_u64 {
                    // Unsigned 32->64 widening emits `Int32Check` when not statically within u32
                    // range; `WidenedLinear` promotes to `U64Offset` inside 64-bit stride/scale
                    // chains while preserving direct-offset `U32Offset` taint.
                    if let Some((e, w)) = self.sym_as_linear(&v) {
                        if matches!(w, AddrWidth::U32Offset)
                            || !self.bounds_fit_target_int(&e, "u32")
                        {
                            self.emit_int32_check_if_needed(inst.site_id, &e, false, out);
                        }
                        if matches!(w, AddrWidth::U32Offset) {
                            env.regs.insert(
                                dst,
                                SymVal::WidenedLinear {
                                    expr: e,
                                    width: AddrWidth::U32Offset,
                                },
                            );
                        } else {
                            env.regs.insert(
                                dst,
                                SymVal::Linear {
                                    expr: e,
                                    width: AddrWidth::U64Offset,
                                },
                            );
                        }
                    } else {
                        env.regs.insert(
                            dst,
                            SymVal::Opaque {
                                scope: sym_scope(&v),
                            },
                        );
                    }
                    return;
                }
                if is_widening_s64 {
                    if let Some((e, w)) = self.sym_as_linear(&v) {
                        if matches!(w, AddrWidth::U32Offset) {
                            self.emit_int32_check_if_needed(inst.site_id, &e, true, out);
                            env.regs.insert(
                                dst,
                                SymVal::WidenedLinear {
                                    expr: e,
                                    width: AddrWidth::U32Offset,
                                },
                            );
                        } else {
                            env.regs.insert(dst, SymVal::Linear { expr: e, width: w });
                        }
                    } else {
                        env.regs.insert(
                            dst,
                            SymVal::Opaque {
                                scope: sym_scope(&v),
                            },
                        );
                    }
                    return;
                }
                if let Some(dst_ty) = narrowing_dst {
                    // Narrowing to <=32-bit taints `U32Offset` and requires statically bounded fit.
                    if let Some((e, _)) = self.sym_as_linear(&v)
                        && self.bounds_fit_target_int(&e, dst_ty)
                    {
                        env.regs.insert(
                            dst,
                            SymVal::Linear {
                                expr: e,
                                width: AddrWidth::U32Offset,
                            },
                        );
                    } else {
                        env.regs.insert(
                            dst,
                            SymVal::Opaque {
                                scope: sym_scope(&v),
                            },
                        );
                    }
                    return;
                }
                env.regs.insert(
                    dst,
                    SymVal::Opaque {
                        scope: sym_scope(&v),
                    },
                );
            }
            "add" => {
                if !is_integer_ptx_inst(inst) {
                    let scope = self.union_source_scopes(&inst.operands[1..], env);
                    env.regs.insert(dst, SymVal::Opaque { scope });
                    return;
                }
                let a = inst.operands.get(1).map(|o| self.eval_operand(o, env));
                let b = inst.operands.get(2).map(|o| self.eval_operand(o, env));
                // Handle Granlund-Montgomery signed negative-multiplier adjustment (`add.s32 hi, x`)
                // and shift=0 sign-bit correction (`add.s32 hi, 0`).
                match (&a, &b) {
                    (
                        Some(SymVal::MulHiMagic {
                            base,
                            magic,
                            signed: true,
                        }),
                        Some(other),
                    )
                    | (
                        Some(other),
                        Some(SymVal::MulHiMagic {
                            base,
                            magic,
                            signed: true,
                        }),
                    ) if *magic > i32::MAX as u64
                        && *magic <= u32::MAX as u64
                        && self.sym_as_linear(other).is_some_and(|(eb, _)| eb == *base) =>
                    {
                        env.regs.insert(
                            dst,
                            SymVal::MulHiMagic {
                                base: base.duplicate(),
                                magic: *magic,
                                signed: false,
                            },
                        );
                        return;
                    }
                    (
                        Some(SymVal::MulHiMagic {
                            base,
                            magic,
                            signed,
                        }),
                        Some(other),
                    )
                    | (
                        Some(other),
                        Some(SymVal::MulHiMagic {
                            base,
                            magic,
                            signed,
                        }),
                    ) if self
                        .sym_as_linear(other)
                        .is_some_and(|(eb, _)| expr_as_const(&eb) == Some(0)) =>
                    {
                        if let Some(q) = self.certify_magic_div(base, *magic, *signed, 0) {
                            env.regs.insert(
                                dst,
                                SymVal::Linear {
                                    expr: q,
                                    width: AddrWidth::U32Offset,
                                },
                            );
                            return;
                        }
                    }
                    _ => {}
                }
                let is_u64 = inst.has_modifier("u64") || inst.has_modifier("s64");
                let res = self.combine_add(a, b, is_u64);
                env.regs.insert(dst, res);
            }
            "sub" => {
                if !is_integer_ptx_inst(inst) {
                    let scope = self.union_source_scopes(&inst.operands[1..], env);
                    env.regs.insert(dst, SymVal::Opaque { scope });
                    return;
                }
                let a = inst.operands.get(1).map(|o| self.eval_operand(o, env));
                let b = inst.operands.get(2).map(|o| self.eval_operand(o, env));
                let is_u64 = inst.has_modifier("u64") || inst.has_modifier("s64");
                let res = match (
                    a.as_ref().and_then(|v| self.sym_as_linear(v)),
                    b.as_ref().and_then(|v| self.sym_as_linear(v)),
                ) {
                    (Some((ea, wa)), Some((eb, wb))) => {
                        let w = if is_u64 {
                            combine_width(wa, wb)
                        } else {
                            AddrWidth::U32Offset
                        };
                        match expr_sub_checked(&ea, &eb) {
                            Some(expr) => {
                                let wrapped = (0..3).find_map(|axis| {
                                    let nid = self.nctaid_vars[axis];
                                    let cid = self.ctaid_vars[axis];
                                    let is_rev = expr.constant == -1
                                        && expr.terms.len() == 2
                                        && expr
                                            .terms
                                            .iter()
                                            .any(|t| t.var_id == nid && t.coeff == 1)
                                        && expr
                                            .terms
                                            .iter()
                                            .any(|t| t.var_id == cid && t.coeff == -1);
                                    if !is_rev {
                                        return None;
                                    }
                                    let rev_name = super::super::sym::CTA_AXIS_REV_NAMES[axis];
                                    let c_info = self.var_table.get(cid)?;
                                    let uniformity = c_info.uniformity;
                                    let max_v = c_info.max_val;
                                    let scope = uniformity.var_scope();
                                    let rev_id =
                                        if let Some(existing) = self.var_table.id_of(rev_name) {
                                            existing
                                        } else {
                                            let id = self.var_table.intern(
                                                rev_name,
                                                uniformity,
                                                Some(0),
                                                max_v,
                                                None,
                                                true,
                                            );
                                            self.var_table.set_linear_def(id, expr.duplicate());
                                            id
                                        };
                                    Some(expr_var(rev_id, scope))
                                });
                                SymVal::Linear {
                                    expr: wrapped.unwrap_or(expr),
                                    width: w,
                                }
                            }
                            None => SymVal::Opaque {
                                scope: combine_scopes(expr_scope(&ea), expr_scope(&eb)),
                            },
                        }
                    }
                    _ => SymVal::Opaque {
                        scope: combine_scopes(sym_scope_opt(a.as_ref()), sym_scope_opt(b.as_ref())),
                    },
                };
                env.regs.insert(dst, res);
            }
            "neg" => {
                let a = inst.operands.get(1).map(|o| self.eval_operand(o, env));
                if is_integer_ptx_inst(inst)
                    && let Some((ea, wa)) = a.as_ref().and_then(|v| self.sym_as_linear(v))
                {
                    let is_64 = inst.has_modifier("s64")
                        || inst.has_modifier("u64")
                        || inst.has_modifier("b64");
                    let width = if is_64 { wa } else { AddrWidth::U32Offset };
                    let next_val = match expr_scale_checked(&ea, -1) {
                        Some(expr) => SymVal::Linear { expr, width },
                        None => SymVal::Opaque {
                            scope: expr_scope(&ea),
                        },
                    };
                    env.regs.insert(dst, next_val);
                    return;
                }
                env.regs.insert(
                    dst,
                    SymVal::Opaque {
                        scope: sym_scope_opt(a.as_ref()),
                    },
                );
            }
            "mul" => {
                if !is_integer_ptx_inst(inst) {
                    let scope = self.union_source_scopes(&inst.operands[1..], env);
                    env.regs.insert(dst, SymVal::Opaque { scope });
                    return;
                }
                let a = inst.operands.get(1).map(|o| self.eval_operand(o, env));
                let b = inst.operands.get(2).map(|o| self.eval_operand(o, env));
                // NEVER approximate `mul.hi` as low-half `combine_mul`!
                if inst.has_modifier("hi") {
                    let scope =
                        combine_scopes(sym_scope_opt(a.as_ref()), sym_scope_opt(b.as_ref()));
                    if inst.has_modifier("u32") || inst.has_modifier("s32") {
                        let signed = inst.has_modifier("s32");
                        if let (Some((ea, _)), Some((eb, _))) = (
                            a.as_ref().and_then(|v| self.sym_as_linear(v)),
                            b.as_ref().and_then(|v| self.sym_as_linear(v)),
                        ) {
                            match (expr_as_const(&ea), expr_as_const(&eb)) {
                                (Some(ca), Some(cb)) => {
                                    let hi = if signed {
                                        (i64::from(ca as i32) * i64::from(cb as i32)) >> 32
                                    } else {
                                        ((u64::from(ca as u32) * u64::from(cb as u32)) >> 32) as i64
                                    };
                                    env.regs.insert(
                                        dst,
                                        SymVal::Linear {
                                            expr: expr_const(hi),
                                            width: AddrWidth::U32Offset,
                                        },
                                    );
                                    return;
                                }
                                (Some(c), None) => {
                                    env.regs.insert(
                                        dst,
                                        SymVal::MulHiMagic {
                                            base: eb,
                                            magic: u64::from(c as u32),
                                            signed,
                                        },
                                    );
                                    return;
                                }
                                (None, Some(c)) => {
                                    env.regs.insert(
                                        dst,
                                        SymVal::MulHiMagic {
                                            base: ea,
                                            magic: u64::from(c as u32),
                                            signed,
                                        },
                                    );
                                    return;
                                }
                                (None, None) => {}
                            }
                        }
                    }
                    env.regs.insert(dst, SymVal::Opaque { scope });
                    return;
                }
                let is_wide = inst.has_modifier("wide");
                let is_64 = inst.has_modifier("u64") || inst.has_modifier("s64");
                let res = self.combine_mul(
                    inst.site_id,
                    a,
                    b,
                    is_wide,
                    is_64,
                    is_unsigned_ptx_inst(inst),
                    out,
                );
                env.regs.insert(dst, res);
            }
            "mad" => {
                if !is_integer_ptx_inst(inst) || inst.has_modifier("hi") {
                    let scope = self.union_source_scopes(&inst.operands[1..], env);
                    env.regs.insert(dst, SymVal::Opaque { scope });
                    return;
                }
                let a = inst.operands.get(1).map(|o| self.eval_operand(o, env));
                let b = inst.operands.get(2).map(|o| self.eval_operand(o, env));
                let c = inst.operands.get(3).map(|o| self.eval_operand(o, env));
                let is_wide = inst.has_modifier("wide");
                let is_64 = inst.has_modifier("u64") || inst.has_modifier("s64");
                let prod = self.combine_mul(
                    inst.site_id,
                    a,
                    b,
                    is_wide,
                    is_64,
                    is_unsigned_ptx_inst(inst),
                    out,
                );
                let res = self.combine_add(Some(prod), c, is_wide || is_64);
                env.regs.insert(dst, res);
            }
            "div" | "rem" => {
                let a = inst.operands.get(1).map(|o| self.eval_operand(o, env));
                let b = inst.operands.get(2).map(|o| self.eval_operand(o, env));
                if is_integer_ptx_inst(inst)
                    && let (Some((ea, wa)), Some((eb, _))) = (
                        a.as_ref().and_then(|v| self.sym_as_linear(v)),
                        b.as_ref().and_then(|v| self.sym_as_linear(v)),
                    )
                    && let Some(d) = expr_as_const(&eb)
                    && d > 0
                    && let Some((q, r)) = self.var_table.div_mod_const(&ea, d)
                {
                    let is_64 = inst.has_modifier("u64") || inst.has_modifier("s64");
                    let width = if is_64 { wa } else { AddrWidth::U32Offset };
                    env.regs.insert(
                        dst,
                        SymVal::Linear {
                            expr: if op == "div" { q } else { r },
                            width,
                        },
                    );
                    return;
                }
                let scope = combine_scopes(sym_scope_opt(a.as_ref()), sym_scope_opt(b.as_ref()));
                env.regs.insert(dst, SymVal::Opaque { scope });
            }
            "shl" => {
                let a = inst.operands.get(1).map(|o| self.eval_operand(o, env));
                let b = inst.operands.get(2).map(|o| self.eval_operand(o, env));
                let is_64 = inst.has_modifier("b64") || inst.has_modifier("u64");
                if let Some((sb, _)) = b.as_ref().and_then(|v| self.sym_as_linear(v))
                    && let Some(shift) = expr_as_const(&sb)
                {
                    // Recognize XOR swizzle shift `((row & mask) << 4)`.
                    if shift == 4
                        && let Some(SymVal::XorSwizzleTerm {
                            row,
                            mask,
                            linear_val,
                        }) = a
                    {
                        env.regs.insert(
                            dst,
                            SymVal::XorSwizzleTerm {
                                row,
                                mask,
                                linear_val: linear_val.map(|e| expr_scale(&e, 16)),
                            },
                        );
                        return;
                    }
                    if (0..31).contains(&shift) {
                        let factor = 1i64 << shift;
                        let res = self.combine_mul(
                            inst.site_id,
                            a,
                            Some(SymVal::Linear {
                                expr: expr_const(factor),
                                width: AddrWidth::U64Offset,
                            }),
                            false,
                            is_64,
                            true,
                            out,
                        );
                        env.regs.insert(dst, res);
                        return;
                    }
                }
                env.regs.insert(
                    dst,
                    SymVal::Opaque {
                        scope: combine_scopes(sym_scope_opt(a.as_ref()), sym_scope_opt(b.as_ref())),
                    },
                );
            }
            "shr" => {
                let a = inst.operands.get(1).map(|o| self.eval_operand(o, env));
                let b = inst.operands.get(2).map(|o| self.eval_operand(o, env));
                let is_64 = inst.has_modifier("b64")
                    || inst.has_modifier("u64")
                    || inst.has_modifier("s64");
                let shift_opt = b
                    .as_ref()
                    .and_then(|v| self.sym_as_linear(v))
                    .and_then(|(eb, _)| expr_as_const(&eb));
                // Hopper GMMA SMEM descriptor start-address shift: `SharedPtr >> 4`.
                if let Some(SymVal::SharedPtr {
                    region_id,
                    byte_offset,
                    swizzle,
                    target_rank: None,
                }) = a
                {
                    if shift_opt == Some(4) {
                        env.regs.insert(
                            dst,
                            SymVal::GmmaDesc {
                                region_id,
                                byte_offset,
                                lbo_bytes: 0,
                                sbo_bytes: 0,
                                swizzle: swizzle.map(|s| s.kind).unwrap_or(SwizzleKind::Linear),
                                encoded_const: 0,
                            },
                        );
                        return;
                    }
                    env.regs.insert(
                        dst,
                        SymVal::Opaque {
                            scope: expr_scope(&byte_offset),
                        },
                    );
                    return;
                }
                // Granlund-Montgomery `mul.hi` -> `shr` division certification.
                if let Some(SymVal::MulHiMagic {
                    base,
                    magic,
                    signed,
                }) = a
                {
                    if let Some(shift) = shift_opt
                        && (0..=31).contains(&shift)
                    {
                        if shift == 31
                            && (is_unsigned_ptx_inst(inst) || inst.has_modifier("b32"))
                            && !is_64
                            && signed
                            && magic <= i32::MAX as u64
                            && self.var_table.expr_is_provably_nonneg(&base)
                            && self
                                .var_table
                                .expr_max_val(&base)
                                .is_some_and(|mx| mx <= i64::from(i32::MAX))
                        {
                            env.regs.insert(
                                dst,
                                SymVal::Linear {
                                    expr: expr_const(0),
                                    width: AddrWidth::U32Offset,
                                },
                            );
                            return;
                        }
                        if let Some(q) = self.certify_magic_div(&base, magic, signed, shift as u32)
                        {
                            env.regs.insert(
                                dst,
                                SymVal::Linear {
                                    expr: q,
                                    width: AddrWidth::U32Offset,
                                },
                            );
                            return;
                        }
                    }
                    env.regs.insert(
                        dst,
                        SymVal::Opaque {
                            scope: expr_scope(&base),
                        },
                    );
                    return;
                }
                if let (Some((ea, wa)), Some(shift)) =
                    (a.as_ref().and_then(|v| self.sym_as_linear(v)), shift_opt)
                {
                    let width = if is_64 { wa } else { AddrWidth::U32Offset };
                    if shift == 0 {
                        env.regs.insert(dst, SymVal::Linear { expr: ea, width });
                        return;
                    }
                    if let Some(ca) = expr_as_const(&ea) {
                        if !is_64 && (0..32).contains(&shift) {
                            let val = if inst.has_modifier("s32") {
                                i64::from((ca as i32) >> shift)
                            } else {
                                i64::from((ca as u32) >> shift)
                            };
                            env.regs.insert(
                                dst,
                                SymVal::Linear {
                                    expr: expr_const(val),
                                    width,
                                },
                            );
                            return;
                        }
                        if is_64 && (0..64).contains(&shift) && inst.has_modifier("s64") {
                            env.regs.insert(
                                dst,
                                SymVal::Linear {
                                    expr: expr_const(ca >> shift),
                                    width,
                                },
                            );
                            return;
                        }
                    }
                    // Non-negative 32-bit sign-bit extraction (`shr.u32 %sign, %x, 31`) -> `0`.
                    if shift == 31
                        && !is_64
                        && (is_unsigned_ptx_inst(inst) || inst.has_modifier("b32"))
                        && self.var_table.expr_is_provably_nonneg(&ea)
                        && self
                            .var_table
                            .expr_max_val(&ea)
                            .is_some_and(|mx| mx <= i64::from(i32::MAX))
                    {
                        env.regs.insert(
                            dst,
                            SymVal::Linear {
                                expr: expr_const(0),
                                width: AddrWidth::U32Offset,
                            },
                        );
                        return;
                    }
                    let is_1d = self.launch.block[1] == 1 && self.launch.block[2] == 1;
                    // Exact `tid.x >> 7` (`warpgroup_id`) and `warpid >> 2` (`warpgroup_id`).
                    if (is_1d && is_unit_var(&ea, self.tid_x_var) && shift == 7)
                        || (is_unit_var(&ea, self.warpid_var) && shift == 2)
                    {
                        env.regs.insert(
                            dst,
                            SymVal::Linear {
                                expr: expr_var(self.warpgroup_id_var, VarScope::WarpgroupUniform),
                                width: AddrWidth::U64Offset,
                            },
                        );
                        return;
                    }
                    // Exact `tid.x >> {1..=5}` for 1D blocks (`tid.x == 32*warpid + laneid`).
                    if is_1d && is_unit_var(&ea, self.tid_x_var) && (1..=5).contains(&shift) {
                        let e = match shift {
                            5 => expr_var(self.warpid_var, VarScope::WarpUniform),
                            4 => expr_normalize(
                                &[
                                    LinearTerm {
                                        coeff: 2,
                                        var_id: self.warpid_var,
                                        scope: VarScope::WarpUniform,
                                    },
                                    LinearTerm {
                                        coeff: 1,
                                        var_id: self.lane_bit4_var,
                                        scope: VarScope::ThreadLocal,
                                    },
                                ],
                                0,
                            ),
                            3 => expr_normalize(
                                &[
                                    LinearTerm {
                                        coeff: 4,
                                        var_id: self.warpid_var,
                                        scope: VarScope::WarpUniform,
                                    },
                                    LinearTerm {
                                        coeff: 2,
                                        var_id: self.lane_bit4_var,
                                        scope: VarScope::ThreadLocal,
                                    },
                                    LinearTerm {
                                        coeff: 1,
                                        var_id: self.lane_bit3_var,
                                        scope: VarScope::ThreadLocal,
                                    },
                                ],
                                0,
                            ),
                            2 => expr_normalize(
                                &[
                                    LinearTerm {
                                        coeff: 8,
                                        var_id: self.warpid_var,
                                        scope: VarScope::WarpUniform,
                                    },
                                    LinearTerm {
                                        coeff: 1,
                                        var_id: self.lane_group_var,
                                        scope: VarScope::ThreadLocal,
                                    },
                                ],
                                0,
                            ),
                            1 => expr_normalize(
                                &[
                                    LinearTerm {
                                        coeff: 16,
                                        var_id: self.warpid_var,
                                        scope: VarScope::WarpUniform,
                                    },
                                    LinearTerm {
                                        coeff: 2,
                                        var_id: self.lane_group_var,
                                        scope: VarScope::ThreadLocal,
                                    },
                                    LinearTerm {
                                        coeff: 1,
                                        var_id: self.lane_bit1_var,
                                        scope: VarScope::ThreadLocal,
                                    },
                                ],
                                0,
                            ),
                            _ => expr_const(0),
                        };
                        env.regs.insert(
                            dst,
                            SymVal::Linear {
                                expr: e,
                                width: AddrWidth::U64Offset,
                            },
                        );
                        return;
                    }
                    // Exact `laneid >> {1..=4}`.
                    if is_unit_var(&ea, self.laneid_var) && (1..=4).contains(&shift) {
                        let e = match shift {
                            1 => expr_normalize(
                                &[
                                    LinearTerm {
                                        coeff: 2,
                                        var_id: self.lane_group_var,
                                        scope: VarScope::ThreadLocal,
                                    },
                                    LinearTerm {
                                        coeff: 1,
                                        var_id: self.lane_bit1_var,
                                        scope: VarScope::ThreadLocal,
                                    },
                                ],
                                0,
                            ),
                            2 => expr_var(self.lane_group_var, VarScope::ThreadLocal),
                            3 => expr_normalize(
                                &[
                                    LinearTerm {
                                        coeff: 2,
                                        var_id: self.lane_bit4_var,
                                        scope: VarScope::ThreadLocal,
                                    },
                                    LinearTerm {
                                        coeff: 1,
                                        var_id: self.lane_bit3_var,
                                        scope: VarScope::ThreadLocal,
                                    },
                                ],
                                0,
                            ),
                            4 => expr_var(self.lane_bit4_var, VarScope::ThreadLocal),
                            _ => expr_const(0),
                        };
                        env.regs.insert(
                            dst,
                            SymVal::Linear {
                                expr: e,
                                width: AddrWidth::U64Offset,
                            },
                        );
                        return;
                    }
                    // Exact `(laneid >> 3) >> 1 == lane_bit4`.
                    let shr3 = expr_normalize(
                        &[
                            LinearTerm {
                                coeff: 2,
                                var_id: self.lane_bit4_var,
                                scope: VarScope::ThreadLocal,
                            },
                            LinearTerm {
                                coeff: 1,
                                var_id: self.lane_bit3_var,
                                scope: VarScope::ThreadLocal,
                            },
                        ],
                        0,
                    );
                    if ea == shr3 && shift == 1 {
                        env.regs.insert(
                            dst,
                            SymVal::Linear {
                                expr: expr_var(self.lane_bit4_var, VarScope::ThreadLocal),
                                width: AddrWidth::U64Offset,
                            },
                        );
                        return;
                    }
                    if is_unit_var(&ea, self.lane_group_var) && (1..=2).contains(&shift) {
                        let e = if shift == 1 {
                            expr_normalize(
                                &[
                                    LinearTerm {
                                        coeff: 2,
                                        var_id: self.lane_bit4_var,
                                        scope: VarScope::ThreadLocal,
                                    },
                                    LinearTerm {
                                        coeff: 1,
                                        var_id: self.lane_bit3_var,
                                        scope: VarScope::ThreadLocal,
                                    },
                                ],
                                0,
                            )
                        } else {
                            expr_var(self.lane_bit4_var, VarScope::ThreadLocal)
                        };
                        env.regs.insert(
                            dst,
                            SymVal::Linear {
                                expr: e,
                                width: AddrWidth::U64Offset,
                            },
                        );
                        return;
                    }
                    // Non-negative value smaller than `2^shift` shifts to `0`; exact multiple divides cleanly.
                    if (1..31).contains(&shift) && self.expr_provably_nonneg(&ea) {
                        let divisor = 1i64 << shift;
                        if self
                            .var_table
                            .expr_max_val(&ea)
                            .is_some_and(|mx| mx < divisor)
                        {
                            env.regs.insert(
                                dst,
                                SymVal::Linear {
                                    expr: expr_const(0),
                                    width,
                                },
                            );
                            return;
                        }
                        if let Some(q) = expr_div_exact(&ea, divisor) {
                            env.regs.insert(dst, SymVal::Linear { expr: q, width });
                            return;
                        }
                        if let Some((q, _)) = self.var_table.div_mod_const_guarded(&ea, divisor) {
                            env.regs.insert(dst, SymVal::Linear { expr: q, width });
                            return;
                        }
                    }
                }
                env.regs.insert(
                    dst,
                    SymVal::Opaque {
                        scope: combine_scopes(sym_scope_opt(a.as_ref()), sym_scope_opt(b.as_ref())),
                    },
                );
            }
            "and" => {
                if inst.has_modifier("pred") {
                    let pa = self.eval_pred_op(inst.operands.get(1), env);
                    let pb = self.eval_pred_op(inst.operands.get(2), env);
                    env.preds
                        .insert(dst, PredVal::And(Box::new(pa), Box::new(pb)));
                    return;
                }
                let a = inst.operands.get(1).map(|o| self.eval_operand(o, env));
                let b = inst.operands.get(2).map(|o| self.eval_operand(o, env));
                // Preserve GMMA descriptor / SMEM address low-bit masks (`& 0x3fff` or `& 0x3ffff`).
                match (&a, &b) {
                    (Some(g @ SymVal::GmmaDesc { .. }), Some(other))
                    | (Some(other), Some(g @ SymVal::GmmaDesc { .. }))
                        if self
                            .sym_as_linear(other)
                            .and_then(|(e, _)| expr_as_const(&e))
                            .is_some_and(|m| (m & 0x3fff) == 0x3fff) =>
                    {
                        env.regs.insert(dst, g.clone());
                        return;
                    }
                    (Some(s @ SymVal::SharedPtr { region_id, .. }), Some(other))
                    | (Some(other), Some(s @ SymVal::SharedPtr { region_id, .. }))
                        if self
                            .sym_as_linear(other)
                            .and_then(|(e, _)| expr_as_const(&e))
                            .is_some_and(|m| (m & 0x3ffff) == 0x3ffff)
                            && self
                                .smem_by_name
                                .values()
                                .find(|sm| sm.region_id == *region_id)
                                .is_some_and(|sm| sm.size_bytes <= 0x40000) =>
                    {
                        env.regs.insert(dst, s.clone());
                        return;
                    }
                    _ => {}
                }
                if let (Some((ea, wa)), Some((eb, wb))) = (
                    a.as_ref().and_then(|v| self.sym_as_linear(v)),
                    b.as_ref().and_then(|v| self.sym_as_linear(v)),
                ) {
                    let is_64 = inst.has_modifier("b64")
                        || inst.has_modifier("u64")
                        || inst.has_modifier("s64");
                    let width = if is_64 {
                        combine_width(wa, wb)
                    } else {
                        AddrWidth::U32Offset
                    };
                    if let (Some(ca), Some(cb)) = (expr_as_const(&ea), expr_as_const(&eb)) {
                        env.regs.insert(
                            dst,
                            SymVal::Linear {
                                expr: expr_const(ca & cb),
                                width,
                            },
                        );
                        return;
                    }
                    let (val_e, mask_opt) = if let Some(m) = expr_as_const(&eb) {
                        (&ea, Some(m))
                    } else if let Some(m) = expr_as_const(&ea) {
                        (&eb, Some(m))
                    } else {
                        (&ea, None)
                    };
                    if let Some(mask) = mask_opt {
                        if mask == 0 {
                            env.regs.insert(
                                dst,
                                SymVal::Linear {
                                    expr: expr_const(0),
                                    width,
                                },
                            );
                            return;
                        }
                        if is_unit_var(val_e, self.warpid_var) && mask == 3 {
                            env.regs.insert(
                                dst,
                                SymVal::Linear {
                                    expr: expr_var(self.wg_warp_var, VarScope::WarpUniform),
                                    width: AddrWidth::U64Offset,
                                },
                            );
                            return;
                        }
                        if let Some(lane_masked) = self.match_lane_and_mask(val_e, mask) {
                            env.regs.insert(
                                dst,
                                SymVal::Linear {
                                    expr: lane_masked,
                                    width: AddrWidth::U64Offset,
                                },
                            );
                            return;
                        }
                        // Recognize XOR swizzle mask `row & {1, 3, 7}` while also retaining exact
                        // affine `row` (when `0 <= row <= mask`) or `row % (mask + 1)` (`row >= 0`).
                        if matches!(mask, 1 | 3 | 7) {
                            let linear_val = if let Some((lo, hi)) =
                                self.var_table.expr_bounds(val_e)
                                && lo >= 0
                                && hi <= mask
                            {
                                Some(val_e.duplicate())
                            } else if self.var_table.expr_is_provably_nonneg(val_e) {
                                self.var_table
                                    .div_mod_const(val_e, mask + 1)
                                    .map(|(_, r)| r)
                            } else {
                                None
                            };
                            env.regs.insert(
                                dst,
                                SymVal::XorSwizzleTerm {
                                    row: val_e.duplicate(),
                                    mask,
                                    linear_val,
                                },
                            );
                            return;
                        }
                        // `x & ((1<<k) - 1) == x` when `0 <= x <= (1<<k) - 1`.
                        if mask > 0
                            && (mask & (mask + 1)) == 0
                            && let Some((lo, hi)) = self.var_table.expr_bounds(val_e)
                            && lo >= 0
                            && hi <= mask
                        {
                            env.regs.insert(
                                dst,
                                SymVal::Linear {
                                    expr: val_e.duplicate(),
                                    width,
                                },
                            );
                            return;
                        }
                        // General power-of-two modulus `val & ((1<<k) - 1) == val % (1<<k)` for `val >= 0`.
                        if mask > 0
                            && mask <= 65_535
                            && (mask & (mask + 1)) == 0
                            && self.expr_provably_nonneg(val_e)
                            && let Some((_, rem)) =
                                self.var_table.div_mod_const_guarded(val_e, mask + 1)
                        {
                            env.regs.insert(dst, SymVal::Linear { expr: rem, width });
                            return;
                        }
                        // General contiguous bitmask `mask = ((1<<hi) - 1) - ((1<<lo) - 1)` for `val >= 0`
                        // (e.g. `and.b32 %r9, %r8, 6` or `and.b32 %r24, %r6, 12`).
                        if mask > 0 && self.var_table.expr_is_provably_nonneg(val_e) {
                            let lo = mask.trailing_zeros();
                            let shifted = mask >> lo;
                            if lo > 0 && lo < 60 && (shifted & (shifted + 1)) == 0 {
                                let hi = lo + shifted.trailing_ones();
                                if hi <= 62 {
                                    let div_lo = 1i64 << lo;
                                    let mod_hi = 1i64 << hi;
                                    let base_rem = if self
                                        .var_table
                                        .expr_max_val(val_e)
                                        .is_some_and(|mx| mx < mod_hi)
                                    {
                                        Some(val_e.duplicate())
                                    } else {
                                        self.var_table.div_mod_const(val_e, mod_hi).map(|(_, r)| r)
                                    };
                                    if let Some(rem) = base_rem
                                        && let Some((q_lo, _)) =
                                            self.var_table.div_mod_const(&rem, div_lo)
                                    {
                                        env.regs.insert(
                                            dst,
                                            SymVal::Linear {
                                                expr: expr_scale(&q_lo, div_lo),
                                                width,
                                            },
                                        );
                                        return;
                                    }
                                }
                            }
                        }
                    }
                }
                // Sound over-approximation for `x & mask` with any non-negative constant `mask >= 0`
                // (even when `x` is `Opaque` or signed, e.g. `and.b64 %rd22, %rd21, 28` for LUT offsets):
                // `(x & mask) == (1 << lo) * u` with `0 <= u <= (mask >> lo)`.
                let const_mask_and_other = match (&a, &b) {
                    (Some(other), Some(m_val))
                        if self
                            .sym_as_linear(m_val)
                            .and_then(|(e, _)| expr_as_const(&e))
                            .is_some_and(|c| c >= 0) =>
                    {
                        self.sym_as_linear(m_val)
                            .and_then(|(e, _)| expr_as_const(&e))
                            .map(|c| (other, c))
                    }
                    (Some(m_val), Some(other))
                        if self
                            .sym_as_linear(m_val)
                            .and_then(|(e, _)| expr_as_const(&e))
                            .is_some_and(|c| c >= 0) =>
                    {
                        self.sym_as_linear(m_val)
                            .and_then(|(e, _)| expr_as_const(&e))
                            .map(|c| (other, c))
                    }
                    _ => None,
                };
                if let Some((other, mask)) = const_mask_and_other
                    && !inst.has_modifier("b16")
                    && !inst.has_modifier("u16")
                    && !inst.has_modifier("s16")
                {
                    let is_64 = inst.has_modifier("b64")
                        || inst.has_modifier("u64")
                        || inst.has_modifier("s64");
                    let width = if is_64 {
                        AddrWidth::U64Offset
                    } else {
                        AddrWidth::U32Offset
                    };
                    if mask == 0 {
                        env.regs.insert(
                            dst,
                            SymVal::Linear {
                                expr: expr_const(0),
                                width,
                            },
                        );
                        return;
                    }
                    let lo = mask.trailing_zeros();
                    if lo < 62 {
                        let stride = 1i64 << lo;
                        let max_u = mask >> lo;
                        let scope = sym_scope(other);
                        let u = self.var_table.fresh(
                            "bit_and",
                            VarUniformity::from_scope(scope),
                            Some(0),
                            Some(max_u),
                            None,
                        );
                        env.regs.insert(
                            dst,
                            SymVal::Linear {
                                expr: expr_scale(&expr_var(u, scope), stride),
                                width,
                            },
                        );
                        return;
                    }
                }
                env.regs.insert(
                    dst,
                    SymVal::Opaque {
                        scope: combine_scopes(sym_scope_opt(a.as_ref()), sym_scope_opt(b.as_ref())),
                    },
                );
            }
            "or" => {
                if inst.has_modifier("pred") {
                    let pa = self.eval_pred_op(inst.operands.get(1), env);
                    let pb = self.eval_pred_op(inst.operands.get(2), env);
                    env.preds
                        .insert(dst, PredVal::Or(Box::new(pa), Box::new(pb)));
                    return;
                }
                let a = inst.operands.get(1).map(|o| self.eval_operand(o, env));
                let b = inst.operands.get(2).map(|o| self.eval_operand(o, env));
                let is_64 = inst.has_modifier("b64")
                    || inst.has_modifier("u64")
                    || inst.has_modifier("s64");
                if let (Some((ea, wa)), Some((eb, wb))) = (
                    a.as_ref().and_then(|v| self.sym_as_linear(v)),
                    b.as_ref().and_then(|v| self.sym_as_linear(v)),
                ) {
                    let width = if is_64 {
                        combine_width(wa, wb)
                    } else {
                        AddrWidth::U32Offset
                    };
                    if let (Some(ca), Some(cb)) = (expr_as_const(&ea), expr_as_const(&eb)) {
                        env.regs.insert(
                            dst,
                            SymVal::Linear {
                                expr: expr_const(ca | cb),
                                width,
                            },
                        );
                        return;
                    }
                    if expr_as_const(&eb) == Some(0) {
                        env.regs.insert(dst, SymVal::Linear { expr: ea, width });
                        return;
                    }
                    if expr_as_const(&ea) == Some(0) {
                        env.regs.insert(dst, SymVal::Linear { expr: eb, width });
                        return;
                    }
                    if self.are_linear_bit_disjoint(&ea, &eb)
                        || self.are_linear_bit_disjoint(&eb, &ea)
                    {
                        env.regs.insert(
                            dst,
                            SymVal::Linear {
                                expr: expr_add(&ea, &eb),
                                width,
                            },
                        );
                        return;
                    }
                    if self.var_table.expr_is_provably_nonneg(&ea)
                        && self.var_table.expr_is_provably_nonneg(&eb)
                    {
                        let scope = combine_scopes(expr_scope(&ea), expr_scope(&eb));
                        env.regs.insert(
                            dst,
                            SymVal::NonNegBitOr {
                                lhs: ea,
                                rhs: eb,
                                scope,
                            },
                        );
                        return;
                    }
                }
                // Hopper GMMA 64-bit SMEM descriptor upper-field merge (`or.b64 desc, addr14, const_fields`).
                if is_64 {
                    match (&a, &b) {
                        (
                            Some(SymVal::GmmaDesc {
                                region_id,
                                byte_offset,
                                encoded_const,
                                ..
                            }),
                            Some(other),
                        )
                        | (
                            Some(other),
                            Some(SymVal::GmmaDesc {
                                region_id,
                                byte_offset,
                                encoded_const,
                                ..
                            }),
                        ) => {
                            if let Some((e, _)) = self.sym_as_linear(other)
                                && let Some(cb) = expr_as_const(&e)
                                && let Some(merged) = Self::merge_gmma_desc_const(
                                    *region_id,
                                    byte_offset.duplicate(),
                                    *encoded_const,
                                    cb as u64,
                                )
                            {
                                env.regs.insert(dst, merged);
                                return;
                            }
                        }
                        _ => {}
                    }
                }
                // Shared-memory address bit-packing `(smem + aligned_off) | small_col`.
                match (&a, &b) {
                    (
                        Some(SymVal::SharedPtr {
                            region_id,
                            byte_offset,
                            swizzle: None,
                            target_rank,
                        }),
                        Some(other),
                    )
                    | (
                        Some(other),
                        Some(SymVal::SharedPtr {
                            region_id,
                            byte_offset,
                            swizzle: None,
                            target_rank,
                        }),
                    ) if self.sym_as_linear(other).is_some() => {
                        if let Some((eb, _)) = self.sym_as_linear(other)
                            && self.is_shared_or_bit_disjoint(*region_id, byte_offset, &eb)
                        {
                            env.regs.insert(
                                dst,
                                SymVal::SharedPtr {
                                    region_id: *region_id,
                                    byte_offset: expr_add(byte_offset, &eb),
                                    swizzle: None,
                                    target_rank: target_rank.as_ref().map(LinearExpr::duplicate),
                                },
                            );
                            return;
                        }
                    }
                    _ => {}
                }
                env.regs.insert(
                    dst,
                    SymVal::Opaque {
                        scope: combine_scopes(sym_scope_opt(a.as_ref()), sym_scope_opt(b.as_ref())),
                    },
                );
            }
            "not" => {
                if inst.has_modifier("pred") {
                    let pa = self.eval_pred_op(inst.operands.get(1), env);
                    env.preds.insert(dst, pa.negated());
                    return;
                }
                let a = inst.operands.get(1).map(|o| self.eval_operand(o, env));
                env.regs.insert(
                    dst,
                    SymVal::Opaque {
                        scope: sym_scope_opt(a.as_ref()),
                    },
                );
            }
            "xor" => {
                if inst.has_modifier("pred") {
                    let pa = self.eval_pred_op(inst.operands.get(1), env);
                    let pb = self.eval_pred_op(inst.operands.get(2), env);
                    let scope = if pa.is_cta_uniform() && pb.is_cta_uniform() {
                        combine_scopes(pa.scope(), pb.scope())
                    } else {
                        VarScope::ThreadLocal
                    };
                    env.preds.insert(dst, PredVal::Opaque { scope });
                    return;
                }
                let a = inst.operands.get(1).map(|o| self.eval_operand(o, env));
                let b = inst.operands.get(2).map(|o| self.eval_operand(o, env));
                match (&a, &b) {
                    (Some(SymVal::ParityToggle { var_id, flipped }), Some(other))
                    | (Some(other), Some(SymVal::ParityToggle { var_id, flipped }))
                        if self
                            .sym_as_linear(other)
                            .and_then(|(e, _)| expr_as_const(&e))
                            == Some(1) =>
                    {
                        env.regs.insert(
                            dst,
                            SymVal::ParityToggle {
                                var_id: *var_id,
                                flipped: !*flipped,
                            },
                        );
                        return;
                    }
                    (Some(SymVal::ParityToggle { var_id, flipped }), Some(other))
                    | (Some(other), Some(SymVal::ParityToggle { var_id, flipped }))
                        if self
                            .sym_as_linear(other)
                            .and_then(|(e, _)| expr_as_const(&e))
                            == Some(0) =>
                    {
                        env.regs.insert(
                            dst,
                            SymVal::ParityToggle {
                                var_id: *var_id,
                                flipped: *flipped,
                            },
                        );
                        return;
                    }
                    _ => {}
                }
                // Recognize verified shared-memory XOR swizzle: `SharedPtr ^ XorSwizzleTerm`
                // or `SharedPtr ^ ((lane_expr & {1,3,7}) << 4)`.
                let shared_xor_pair = match (&a, &b) {
                    (
                        Some(SymVal::SharedPtr {
                            region_id,
                            byte_offset,
                            target_rank,
                            ..
                        }),
                        Some(other),
                    )
                    | (
                        Some(other),
                        Some(SymVal::SharedPtr {
                            region_id,
                            byte_offset,
                            target_rank,
                            ..
                        }),
                    ) => Some((*region_id, byte_offset, target_rank, other)),
                    _ => None,
                };
                if let Some((region_id, byte_offset, target_rank, other)) = shared_xor_pair {
                    let sw_params = match other {
                        SymVal::XorSwizzleTerm { row, mask, .. } => Some((row.duplicate(), *mask)),
                        SymVal::Linear { expr, .. } => self.match_lane_xor_swizzle(expr),
                        _ => None,
                    };
                    if let Some((row, mask)) = sw_params {
                        if let Some(sw) =
                            verify_xor_swizzle(byte_offset, &row, mask, &self.var_table)
                        {
                            let period: u32 = match sw.kind {
                                SwizzleKind::Xor32B => 32,
                                SwizzleKind::Xor64B => 64,
                                SwizzleKind::Xor128B => 128,
                                SwizzleKind::Linear | SwizzleKind::Pad16B => 1,
                            };
                            let region_align =
                                self.smem_align_by_id.get(&region_id).copied().unwrap_or(1);
                            if region_align >= period {
                                env.regs.insert(
                                    dst,
                                    SymVal::SharedPtr {
                                        region_id,
                                        byte_offset: byte_offset.duplicate(),
                                        swizzle: Some(sw),
                                        target_rank: target_rank
                                            .as_ref()
                                            .map(LinearExpr::duplicate),
                                    },
                                );
                                return;
                            }
                        }
                        // Unaligned or mismatched XOR swizzle fails closed as Opaque!
                        env.regs.insert(
                            dst,
                            SymVal::Opaque {
                                scope: combine_scopes(
                                    sym_scope_opt(a.as_ref()),
                                    sym_scope_opt(b.as_ref()),
                                ),
                            },
                        );
                        return;
                    }
                }
                if let (Some((ea, wa)), Some((eb, wb))) = (
                    a.as_ref().and_then(|v| self.sym_as_linear(v)),
                    b.as_ref().and_then(|v| self.sym_as_linear(v)),
                ) {
                    let is_64 = inst.has_modifier("b64")
                        || inst.has_modifier("u64")
                        || inst.has_modifier("s64");
                    let width = if is_64 {
                        combine_width(wa, wb)
                    } else {
                        AddrWidth::U32Offset
                    };
                    if let (Some(ca), Some(cb)) = (expr_as_const(&ea), expr_as_const(&eb)) {
                        env.regs.insert(
                            dst,
                            SymVal::Linear {
                                expr: expr_const(ca ^ cb),
                                width,
                            },
                        );
                        return;
                    }
                    if expr_as_const(&eb) == Some(0) {
                        env.regs.insert(dst, SymVal::Linear { expr: ea, width });
                        return;
                    }
                    if expr_as_const(&ea) == Some(0) {
                        env.regs.insert(dst, SymVal::Linear { expr: eb, width });
                        return;
                    }
                    // Exact affine parity toggle: `xor.b32 x, 1 == 1 - x` for `x in {0, 1}`!
                    if expr_as_const(&eb) == Some(1)
                        && self
                            .var_table
                            .expr_bounds(&ea)
                            .is_some_and(|(lo, hi)| lo >= 0 && hi <= 1)
                    {
                        env.regs.insert(
                            dst,
                            SymVal::Linear {
                                expr: expr_sub(&expr_const(1), &ea),
                                width,
                            },
                        );
                        return;
                    }
                    if expr_as_const(&ea) == Some(1)
                        && self
                            .var_table
                            .expr_bounds(&eb)
                            .is_some_and(|(lo, hi)| lo >= 0 && hi <= 1)
                    {
                        env.regs.insert(
                            dst,
                            SymVal::Linear {
                                expr: expr_sub(&expr_const(1), &eb),
                                width,
                            },
                        );
                        return;
                    }
                }
                let scope = combine_scopes(sym_scope_opt(a.as_ref()), sym_scope_opt(b.as_ref()));
                env.regs.insert(dst, SymVal::Opaque { scope });
            }
            "setp" => {
                let cmp_op = inst.parse_setp_cmp();
                let a = inst.operands.get(1).map(|o| self.eval_operand(o, env));
                let b = inst.operands.get(2).map(|o| self.eval_operand(o, env));
                let is_unsigned = is_unsigned_ptx_inst(inst);
                let nonneg_or_zero_cmp = match (cmp_op, &a, &b) {
                    (
                        Some(op_k @ (CmpOp::Eq | CmpOp::Ne)),
                        Some(SymVal::NonNegBitOr { lhs, rhs, .. }),
                        Some(other),
                    )
                    | (
                        Some(op_k @ (CmpOp::Eq | CmpOp::Ne)),
                        Some(other),
                        Some(SymVal::NonNegBitOr { lhs, rhs, .. }),
                    ) if self
                        .sym_as_linear(other)
                        .and_then(|(e, _)| expr_as_const(&e))
                        == Some(0) =>
                    {
                        let c1 =
                            self.normalize_warpgroup_warp_cmp(lhs.duplicate(), op_k, expr_const(0));
                        let c2 =
                            self.normalize_warpgroup_warp_cmp(rhs.duplicate(), op_k, expr_const(0));
                        // Also record `lhs + rhs <op> 0` as a single `LinearCmp` in `setp_cmps`
                        // for downstream single-cmp consumers.
                        let sum_cmp = LinearCmp {
                            lhs: expr_add(lhs, rhs),
                            op: op_k,
                            rhs: expr_const(0),
                        };
                        self.sites.setp_cmps.insert(inst.site_id, sum_cmp);
                        Some(if op_k == CmpOp::Eq {
                            PredVal::And(Box::new(PredVal::Cmp(c1)), Box::new(PredVal::Cmp(c2)))
                        } else {
                            PredVal::Or(Box::new(PredVal::Cmp(c1)), Box::new(PredVal::Cmp(c2)))
                        })
                    }
                    _ => None,
                };
                let ptr_cmp_pair: Option<(LinearExpr, LinearExpr)> = match (&a, &b) {
                    (
                        Some(SymVal::GlobalPtr {
                            buf_id: b1,
                            byte_offset: Some(o1),
                            rank_coord: rc1,
                            is_multicast: mc1,
                            ..
                        }),
                        Some(SymVal::GlobalPtr {
                            buf_id: b2,
                            byte_offset: Some(o2),
                            rank_coord: rc2,
                            is_multicast: mc2,
                            ..
                        }),
                    ) if b1 == b2 && rc1 == rc2 && mc1 == mc2 => {
                        Some((o1.duplicate(), o2.duplicate()))
                    }
                    (
                        Some(SymVal::SharedPtr {
                            region_id: r1,
                            byte_offset: o1,
                            target_rank: None,
                            ..
                        }),
                        Some(SymVal::SharedPtr {
                            region_id: r2,
                            byte_offset: o2,
                            target_rank: None,
                            ..
                        }),
                    ) if r1 == r2 => Some((o1.duplicate(), o2.duplicate())),
                    _ => None,
                };
                let pv = if let Some(or_pv) = nonneg_or_zero_cmp {
                    or_pv
                } else if let (Some(op_k), Some((ea, eb))) = (cmp_op, ptr_cmp_pair) {
                    if !is_unsigned
                        || (self.var_table.expr_is_provably_nonneg(&ea)
                            && self.var_table.expr_is_provably_nonneg(&eb))
                    {
                        let cmp = self.normalize_warpgroup_warp_cmp(ea, op_k, eb);
                        self.sites.setp_cmps.insert(inst.site_id, cmp.duplicate());
                        let repr = parse_iv_repr(inst);
                        self.setp_cmp_reprs.push((cmp.duplicate(), repr));
                        self.setp_cmp_reprs.push((cmp.negated(), repr));
                        PredVal::Cmp(cmp)
                    } else {
                        PredVal::Opaque {
                            scope: combine_scopes(expr_scope(&ea), expr_scope(&eb)),
                        }
                    }
                } else {
                    match (
                        cmp_op,
                        a.as_ref().and_then(|v| self.sym_as_linear(v)),
                        b.as_ref().and_then(|v| self.sym_as_linear(v)),
                    ) {
                        (Some(op_k), Some((ea, _)), Some((eb, _))) => {
                            // Unsigned comparisons preserve `LinearCmp` ONLY when both sides are
                            // provably non-negative (preventing two's-complement wrap false-guards!).
                            if !is_unsigned
                                || (self.var_table.expr_is_provably_nonneg(&ea)
                                    && self.var_table.expr_is_provably_nonneg(&eb))
                            {
                                let cmp = self.normalize_warpgroup_warp_cmp(ea, op_k, eb);
                                self.sites.setp_cmps.insert(inst.site_id, cmp.duplicate());
                                let repr = parse_iv_repr(inst);
                                self.setp_cmp_reprs.push((cmp.duplicate(), repr));
                                self.setp_cmp_reprs.push((cmp.negated(), repr));
                                PredVal::Cmp(cmp)
                            } else {
                                PredVal::Opaque {
                                    scope: combine_scopes(expr_scope(&ea), expr_scope(&eb)),
                                }
                            }
                        }
                        _ => {
                            let scope = combine_scopes(
                                sym_scope_opt(a.as_ref()),
                                sym_scope_opt(b.as_ref()),
                            );
                            PredVal::Opaque { scope }
                        }
                    }
                };
                let pv = if inst.has_modifier("and") {
                    let q = self.eval_pred_op(inst.operands.get(3), env);
                    PredVal::And(Box::new(pv), Box::new(q))
                } else if inst.has_modifier("or") {
                    let q = self.eval_pred_op(inst.operands.get(3), env);
                    PredVal::Or(Box::new(pv), Box::new(q))
                } else {
                    pv
                };
                if !matches!(pv, PredVal::Opaque { .. }) {
                    self.sites.setp_preds.insert(inst.site_id, pv.clone());
                }
                env.preds.insert(dst, pv);
            }
            "min" | "max" if is_integer_ptx_inst(inst) => {
                let a = inst.operands.get(1).map(|o| self.eval_operand(o, env));
                let b = inst.operands.get(2).map(|o| self.eval_operand(o, env));
                let is_min = op == "min";
                let is_64 = inst.has_modifier("u64") || inst.has_modifier("s64");
                let is_unsigned = is_unsigned_ptx_inst(inst);
                if let (Some((ea, wa)), Some((eb, wb))) = (
                    a.as_ref().and_then(|v| self.sym_as_linear(v)),
                    b.as_ref().and_then(|v| self.sym_as_linear(v)),
                ) && (!is_unsigned
                    || (self.var_table.expr_is_provably_nonneg(&ea)
                        && self.var_table.expr_is_provably_nonneg(&eb)))
                {
                    let width = if is_64 {
                        combine_width(wa, wb)
                    } else {
                        AddrWidth::U32Offset
                    };
                    if let (Some(ca), Some(cb)) = (expr_as_const(&ea), expr_as_const(&eb)) {
                        env.regs.insert(
                            dst,
                            SymVal::Linear {
                                expr: expr_const(if is_min { ca.min(cb) } else { ca.max(cb) }),
                                width,
                            },
                        );
                        return;
                    }
                    let a_min = self.var_table.expr_min_val(&ea);
                    let a_max = self.var_table.expr_max_val(&ea);
                    let b_min = self.var_table.expr_min_val(&eb);
                    let b_max = self.var_table.expr_max_val(&eb);
                    let (min_val, max_val) = if is_min {
                        let mn = match (a_min, b_min) {
                            (Some(x), Some(y)) => Some(x.min(y)),
                            _ => None,
                        };
                        let mx = match (a_max, b_max) {
                            (Some(x), Some(y)) => Some(x.min(y)),
                            (Some(x), None) | (None, Some(x)) => Some(x),
                            (None, None) => None,
                        };
                        (mn, mx)
                    } else {
                        let mn = match (a_min, b_min) {
                            (Some(x), Some(y)) => Some(x.max(y)),
                            (Some(x), None) | (None, Some(x)) => Some(x),
                            (None, None) => None,
                        };
                        let mx = match (a_max, b_max) {
                            (Some(x), Some(y)) => Some(x.max(y)),
                            _ => None,
                        };
                        (mn, mx)
                    };
                    let uniformity = self
                        .var_table
                        .expr_uniformity(&ea)
                        .max(self.var_table.expr_uniformity(&eb));
                    let scope = uniformity.var_scope();
                    let clamp_raw = if !is_min {
                        if expr_as_const(&eb) == Some(0) {
                            Some(ea.duplicate())
                        } else if expr_as_const(&ea) == Some(0) {
                            Some(eb.duplicate())
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    let cmp = LinearCmp {
                        lhs: ea.duplicate(),
                        op: if is_min { CmpOp::Le } else { CmpOp::Ge },
                        rhs: eb.duplicate(),
                    };
                    let prefix = if clamp_raw.is_some() {
                        "clamp_nonneg"
                    } else if is_min {
                        "min_ite"
                    } else {
                        "max_ite"
                    };
                    let vid = self
                        .var_table
                        .intern_ite(prefix, uniformity, min_val, max_val, cmp, ea, eb);
                    if let Some(raw_e) = clamp_raw {
                        self.sites.clamp_raw_lower.insert(vid, raw_e);
                    }
                    env.regs.insert(
                        dst,
                        SymVal::Linear {
                            expr: expr_var(vid, scope),
                            width,
                        },
                    );
                    return;
                }
                let scope = combine_scopes(sym_scope_opt(a.as_ref()), sym_scope_opt(b.as_ref()));
                env.regs.insert(dst, SymVal::Opaque { scope });
            }
            "selp" => {
                let t = inst.operands.get(1).map(|o| self.eval_operand(o, env));
                let f = inst.operands.get(2).map(|o| self.eval_operand(o, env));
                let pred = self.eval_pred_op(inst.operands.get(3), env);
                match pred {
                    PredVal::Const(true) => {
                        if let Some(tv) = t {
                            env.regs.insert(dst, tv);
                            return;
                        }
                    }
                    PredVal::Const(false) => {
                        if let Some(fv) = f {
                            env.regs.insert(dst, fv);
                            return;
                        }
                    }
                    PredVal::Cmp(ref c) if is_integer_ptx_inst(inst) => {
                        if let (Some((et, wt)), Some((ef, wf))) = (
                            t.as_ref().and_then(|v| self.sym_as_linear(v)),
                            f.as_ref().and_then(|v| self.sym_as_linear(v)),
                        ) {
                            let is_64 = inst.has_modifier("u64")
                                || inst.has_modifier("s64")
                                || inst.has_modifier("b64");
                            let width = if is_64 {
                                combine_width(wt, wf)
                            } else {
                                AddrWidth::U32Offset
                            };
                            if et == ef {
                                env.regs.insert(dst, SymVal::Linear { expr: et, width });
                                return;
                            }
                            let min_val = match (
                                self.var_table.expr_min_val(&et),
                                self.var_table.expr_min_val(&ef),
                            ) {
                                (Some(x), Some(y)) => Some(x.min(y)),
                                _ => None,
                            };
                            let max_val = match (
                                self.var_table.expr_max_val(&et),
                                self.var_table.expr_max_val(&ef),
                            ) {
                                (Some(x), Some(y)) => Some(x.max(y)),
                                _ => None,
                            };
                            let uniformity = self
                                .var_table
                                .expr_uniformity(&c.lhs)
                                .max(self.var_table.expr_uniformity(&c.rhs))
                                .max(self.var_table.expr_uniformity(&et))
                                .max(self.var_table.expr_uniformity(&ef));
                            let scope = uniformity.var_scope();
                            let vid = self.var_table.intern_ite(
                                "selp_ite",
                                uniformity,
                                min_val,
                                max_val,
                                c.duplicate(),
                                et,
                                ef,
                            );
                            env.regs.insert(
                                dst,
                                SymVal::Linear {
                                    expr: expr_var(vid, scope),
                                    width,
                                },
                            );
                            return;
                        }
                    }
                    _ => {}
                }
                let pred_scope = if pred.is_cta_uniform() {
                    pred.scope()
                } else {
                    VarScope::ThreadLocal
                };
                let scope = combine_scopes(
                    combine_scopes(sym_scope_opt(t.as_ref()), sym_scope_opt(f.as_ref())),
                    pred_scope,
                );
                env.regs.insert(dst, SymVal::Opaque { scope });
            }
            _ => {
                // Other explicitly allowlisted pure ALU opcodes (`fma`, `rsqrt`, `ex2`, `copysign`, etc.).
                let scope = self.union_source_scopes(&inst.operands[1..], env);
                env.regs.insert(dst, SymVal::Opaque { scope });
            }
        }
    }

    fn combine_add(&self, a: Option<SymVal>, b: Option<SymVal>, is_u64: bool) -> SymVal {
        let la = a.as_ref().and_then(|v| self.sym_as_linear(v));
        let lb = b.as_ref().and_then(|v| self.sym_as_linear(v));
        if let (Some((ea, wa)), Some((eb, wb))) = (la, lb) {
            let aw_widened = matches!(a.as_ref(), Some(SymVal::WidenedLinear { .. }));
            let bw_widened = matches!(b.as_ref(), Some(SymVal::WidenedLinear { .. }));
            let w = if is_u64 {
                combine_width(wa, wb)
            } else {
                AddrWidth::U32Offset
            };
            let Some(sum_expr) = expr_add_checked(&ea, &eb) else {
                return SymVal::Opaque {
                    scope: combine_scopes(expr_scope(&ea), expr_scope(&eb)),
                };
            };
            if is_u64 && (aw_widened || bw_widened) && matches!(w, AddrWidth::U32Offset) {
                return SymVal::WidenedLinear {
                    expr: sum_expr,
                    width: w,
                };
            }
            return SymVal::Linear {
                expr: sum_expr,
                width: w,
            };
        }
        match (a, b) {
            (
                Some(SymVal::RowCol {
                    row,
                    stride_var,
                    col,
                    scale_bytes,
                    addr_width,
                }),
                Some(ref other),
            )
            | (
                Some(ref other),
                Some(SymVal::RowCol {
                    row,
                    stride_var,
                    col,
                    scale_bytes,
                    addr_width,
                }),
            ) if self.sym_as_linear(other).is_some() => {
                let Some((ec, wc)) = self.sym_as_linear(other) else {
                    return SymVal::Opaque {
                        scope: VarScope::ThreadLocal,
                    };
                };
                let eff_wc = if is_u64 && matches!(other, SymVal::WidenedLinear { .. }) {
                    AddrWidth::U64Offset
                } else {
                    wc
                };
                let w = if is_u64 {
                    combine_width(addr_width, eff_wc)
                } else {
                    AddrWidth::U32Offset
                };
                if let Some(scaled_c) = expr_div_exact(&ec, scale_bytes) {
                    return SymVal::RowCol {
                        row,
                        stride_var,
                        col: expr_add(&col, &scaled_c),
                        scale_bytes,
                        addr_width: w,
                    };
                }
                // Recognize Horner 3D upgrade when `scale_bytes = inner_const * elem_b` and `ec` is
                // divisible by `elem_b` (e.g., `(b * S + s) * 128 + d * 2` -> `[b, s, d]` with
                // strides `[Var(S), Const(64)]`, `scale_bytes = 2`).
                for eb in [8i64, 4, 2, 1] {
                    if scale_bytes > eb
                        && scale_bytes % eb == 0
                        && let Some(inner_coord) = expr_div_exact(&ec, eb)
                    {
                        return SymVal::NdIndex {
                            coords: vec![row, col, inner_coord],
                            strides: vec![
                                NdStride::Var(stride_var),
                                NdStride::Const(scale_bytes / eb),
                            ],
                            scale_bytes: eb,
                            addr_width: w,
                        };
                    }
                }
                SymVal::Opaque {
                    scope: combine_scopes(expr_scope(&row), expr_scope(&ec)),
                }
            }
            (
                Some(SymVal::NdIndex {
                    mut coords,
                    mut strides,
                    scale_bytes,
                    addr_width,
                }),
                Some(ref other),
            )
            | (
                Some(ref other),
                Some(SymVal::NdIndex {
                    mut coords,
                    mut strides,
                    scale_bytes,
                    addr_width,
                }),
            ) if self.sym_as_linear(other).is_some() => {
                let Some((ec, wc)) = self.sym_as_linear(other) else {
                    return SymVal::Opaque {
                        scope: VarScope::ThreadLocal,
                    };
                };
                let eff_wc = if is_u64 && matches!(other, SymVal::WidenedLinear { .. }) {
                    AddrWidth::U64Offset
                } else {
                    wc
                };
                let w = if is_u64 {
                    combine_width(addr_width, eff_wc)
                } else {
                    AddrWidth::U32Offset
                };
                if let Some(scaled_c) = expr_div_exact(&ec, scale_bytes) {
                    if let Some(last) = coords.last_mut() {
                        *last = expr_add(last, &scaled_c);
                    }
                    return SymVal::NdIndex {
                        coords,
                        strides,
                        scale_bytes,
                        addr_width: w,
                    };
                }
                for eb in [8i64, 4, 2, 1] {
                    if scale_bytes > eb
                        && scale_bytes % eb == 0
                        && let Some(inner_coord) = expr_div_exact(&ec, eb)
                    {
                        strides.push(NdStride::Const(scale_bytes / eb));
                        coords.push(inner_coord);
                        return SymVal::NdIndex {
                            coords,
                            strides,
                            scale_bytes: eb,
                            addr_width: w,
                        };
                    }
                }
                SymVal::Opaque {
                    scope: combine_scopes(
                        coords.iter().fold(VarScope::WorldUniform, |acc, c| {
                            combine_scopes(acc, expr_scope(c))
                        }),
                        expr_scope(&ec),
                    ),
                }
            }
            (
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
                }),
                Some(ref other),
            )
            | (
                Some(ref other),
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
                }),
            ) if self.sym_as_linear(other).is_some() => {
                let Some((off, ow)) = self.sym_as_linear(other) else {
                    return SymVal::Opaque {
                        scope: VarScope::ThreadLocal,
                    };
                };
                let next_width = if !is_u64 {
                    AddrWidth::U32Offset
                } else {
                    combine_width(addr_width, ow)
                };
                let elem_b = i64::from(
                    self.buffers_by_id
                        .get(&buf_id)
                        .map(|m| m.elem_bytes)
                        .unwrap_or(1),
                );
                let next_rc = row_col.and_then(|(r, c)| {
                    expr_div_exact(&off, elem_b).map(|dc| (r, expr_add(&c, &dc)))
                });
                let next_nd = nd_coords.and_then(|mut cs| {
                    let dc = expr_div_exact(&off, elem_b)?;
                    if let Some(last) = cs.last_mut() {
                        *last = expr_add(last, &dc);
                        Some(cs)
                    } else {
                        None
                    }
                });
                SymVal::GlobalPtr {
                    buf_id,
                    byte_offset: byte_offset.map(|bo| expr_add(&bo, &off)),
                    row_col: next_rc,
                    nd_coords: next_nd,
                    addr_width: next_width,
                    slot_expr,
                    rank_coord,
                    is_multicast,
                    is_cross_rank,
                }
            }
            (
                Some(SymVal::GlobalPtr {
                    buf_id,
                    byte_offset,
                    row_col: base_rc,
                    nd_coords: base_nd,
                    addr_width: base_w,
                    slot_expr,
                    rank_coord,
                    is_multicast,
                    is_cross_rank,
                }),
                Some(SymVal::RowCol {
                    row,
                    stride_var,
                    col,
                    scale_bytes,
                    addr_width: idx_w,
                }),
            )
            | (
                Some(SymVal::RowCol {
                    row,
                    stride_var,
                    col,
                    scale_bytes,
                    addr_width: idx_w,
                }),
                Some(SymVal::GlobalPtr {
                    buf_id,
                    byte_offset,
                    row_col: base_rc,
                    nd_coords: base_nd,
                    addr_width: base_w,
                    slot_expr,
                    rank_coord,
                    is_multicast,
                    is_cross_rank,
                }),
            ) => {
                let meta = self.buffers_by_id.get(&buf_id);
                let elem_b = i64::from(meta.map(|m| m.elem_bytes).unwrap_or(1));
                let stride_matches = meta.and_then(|m| m.dim_cols_var) == Some(stride_var);
                let final_w = combine_width(base_w, idx_w);
                let merged_rc = if stride_matches && scale_bytes == elem_b && base_nd.is_none() {
                    if let Some((r0, c0)) = base_rc {
                        Some((expr_add(&r0, &row), expr_add(&c0, &col)))
                    } else {
                        byte_offset
                            .as_ref()
                            .and_then(|bo| expr_div_exact(bo, elem_b))
                            .map(|dc| (row.duplicate(), expr_add(&col, &dc)))
                    }
                } else {
                    None
                };
                if let Some((merged_r, merged_c)) = merged_rc {
                    let next_slot = if meta.is_some_and(|m| m.is_nd_gt2) {
                        slot_expr
                    } else {
                        slot_expr.or_else(|| Some(merged_r.duplicate()))
                    };
                    SymVal::GlobalPtr {
                        buf_id,
                        byte_offset: None,
                        row_col: Some((merged_r, merged_c)),
                        nd_coords: None,
                        addr_width: final_w,
                        slot_expr: next_slot,
                        rank_coord,
                        is_multicast,
                        is_cross_rank,
                    }
                } else if let Some(m) = meta
                    && m.is_nd_gt2
                    && byte_offset.as_ref().and_then(expr_as_const) == Some(0)
                    && scale_bytes > elem_b
                    && scale_bytes % elem_b == 0
                    && let Some(resolved) = self.match_nd_coords_for_buffer(
                        m,
                        &[row.duplicate(), col.duplicate(), expr_const(0)],
                        &[
                            NdStride::Var(stride_var),
                            NdStride::Const(scale_bytes / elem_b),
                        ],
                    )
                {
                    let next_slot =
                        slot_expr.or_else(|| resolved.first().map(LinearExpr::duplicate));
                    SymVal::GlobalPtr {
                        buf_id,
                        byte_offset: None,
                        row_col: None,
                        nd_coords: Some(resolved),
                        addr_width: final_w,
                        slot_expr: next_slot,
                        rank_coord,
                        is_multicast,
                        is_cross_rank,
                    }
                } else {
                    // Fail closed: never collapse an incompatible RowCol offset back to `(0, 0)`!
                    SymVal::GlobalPtr {
                        buf_id,
                        byte_offset: None,
                        row_col: None,
                        nd_coords: None,
                        addr_width: final_w,
                        slot_expr: None,
                        rank_coord,
                        is_multicast,
                        is_cross_rank,
                    }
                }
            }
            (
                Some(SymVal::GlobalPtr {
                    buf_id,
                    byte_offset,
                    addr_width: base_w,
                    slot_expr,
                    rank_coord,
                    is_multicast,
                    is_cross_rank,
                    ..
                }),
                Some(SymVal::NdIndex {
                    coords,
                    strides,
                    scale_bytes,
                    addr_width: idx_w,
                }),
            )
            | (
                Some(SymVal::NdIndex {
                    coords,
                    strides,
                    scale_bytes,
                    addr_width: idx_w,
                }),
                Some(SymVal::GlobalPtr {
                    buf_id,
                    byte_offset,
                    addr_width: base_w,
                    slot_expr,
                    rank_coord,
                    is_multicast,
                    is_cross_rank,
                    ..
                }),
            ) => {
                let meta = self.buffers_by_id.get(&buf_id);
                let elem_b = i64::from(meta.map(|m| m.elem_bytes).unwrap_or(1));
                let final_w = combine_width(base_w, idx_w);
                if let Some(m) = meta
                    && byte_offset.as_ref().and_then(expr_as_const) == Some(0)
                {
                    let mut eff_coords: Vec<LinearExpr> =
                        coords.iter().map(LinearExpr::duplicate).collect();
                    let mut eff_strides = strides.clone();
                    let ok_scale = if scale_bytes == elem_b {
                        true
                    } else if scale_bytes > elem_b && scale_bytes % elem_b == 0 {
                        eff_strides.push(NdStride::Const(scale_bytes / elem_b));
                        eff_coords.push(expr_const(0));
                        true
                    } else {
                        false
                    };
                    if ok_scale
                        && let Some(resolved) =
                            self.match_nd_coords_for_buffer(m, &eff_coords, &eff_strides)
                    {
                        let next_slot =
                            slot_expr.or_else(|| resolved.first().map(LinearExpr::duplicate));
                        return SymVal::GlobalPtr {
                            buf_id,
                            byte_offset: None,
                            row_col: None,
                            nd_coords: Some(resolved),
                            addr_width: final_w,
                            slot_expr: next_slot,
                            rank_coord,
                            is_multicast,
                            is_cross_rank,
                        };
                    }
                }
                SymVal::GlobalPtr {
                    buf_id,
                    byte_offset: None,
                    row_col: None,
                    nd_coords: None,
                    addr_width: final_w,
                    slot_expr: None,
                    rank_coord,
                    is_multicast,
                    is_cross_rank,
                }
            }
            (
                Some(SymVal::PeerTablePtr {
                    target_buf_id,
                    byte_offset,
                }),
                Some(ref other),
            )
            | (
                Some(ref other),
                Some(SymVal::PeerTablePtr {
                    target_buf_id,
                    byte_offset,
                }),
            ) if is_u64 && self.sym_as_linear(other).is_some() => {
                let Some((off, _)) = self.sym_as_linear(other) else {
                    return SymVal::Opaque {
                        scope: VarScope::ThreadLocal,
                    };
                };
                SymVal::PeerTablePtr {
                    target_buf_id,
                    byte_offset: expr_add(&byte_offset, &off),
                }
            }
            (
                Some(SymVal::SyncEpochPtr {
                    channel_id,
                    byte_offset,
                }),
                Some(ref other),
            )
            | (
                Some(ref other),
                Some(SymVal::SyncEpochPtr {
                    channel_id,
                    byte_offset,
                }),
            ) if is_u64 && self.sym_as_linear(other).is_some() => {
                let Some((off, _)) = self.sym_as_linear(other) else {
                    return SymVal::Opaque {
                        scope: VarScope::ThreadLocal,
                    };
                };
                SymVal::SyncEpochPtr {
                    channel_id,
                    byte_offset: expr_add(&byte_offset, &off),
                }
            }
            (
                Some(SymVal::SyncMailboxPeerTablePtr {
                    channel_id,
                    byte_offset,
                }),
                Some(ref other),
            )
            | (
                Some(ref other),
                Some(SymVal::SyncMailboxPeerTablePtr {
                    channel_id,
                    byte_offset,
                }),
            ) if is_u64 && self.sym_as_linear(other).is_some() => {
                let Some((off, _)) = self.sym_as_linear(other) else {
                    return SymVal::Opaque {
                        scope: VarScope::ThreadLocal,
                    };
                };
                SymVal::SyncMailboxPeerTablePtr {
                    channel_id,
                    byte_offset: expr_add(&byte_offset, &off),
                }
            }
            (
                Some(SymVal::SyncMailboxPeerPtr {
                    channel_id,
                    peer_rank,
                    byte_offset,
                }),
                Some(ref other),
            )
            | (
                Some(ref other),
                Some(SymVal::SyncMailboxPeerPtr {
                    channel_id,
                    peer_rank,
                    byte_offset,
                }),
            ) if is_u64 && self.sym_as_linear(other).is_some() => {
                let Some((off, _)) = self.sym_as_linear(other) else {
                    return SymVal::Opaque {
                        scope: VarScope::ThreadLocal,
                    };
                };
                SymVal::SyncMailboxPeerPtr {
                    channel_id,
                    peer_rank,
                    byte_offset: expr_add(&byte_offset, &off),
                }
            }
            (
                Some(SymVal::SyncMailboxLocalPtr {
                    channel_id,
                    byte_offset,
                }),
                Some(ref other),
            )
            | (
                Some(ref other),
                Some(SymVal::SyncMailboxLocalPtr {
                    channel_id,
                    byte_offset,
                }),
            ) if is_u64 && self.sym_as_linear(other).is_some() => {
                let Some((off, _)) = self.sym_as_linear(other) else {
                    return SymVal::Opaque {
                        scope: VarScope::ThreadLocal,
                    };
                };
                SymVal::SyncMailboxLocalPtr {
                    channel_id,
                    byte_offset: expr_add(&byte_offset, &off),
                }
            }
            (
                Some(SymVal::SyncMulticastCounterPtr {
                    channel_id,
                    byte_offset,
                    is_multicast,
                }),
                Some(ref other),
            )
            | (
                Some(ref other),
                Some(SymVal::SyncMulticastCounterPtr {
                    channel_id,
                    byte_offset,
                    is_multicast,
                }),
            ) if is_u64 && self.sym_as_linear(other).is_some() => {
                let Some((off, _)) = self.sym_as_linear(other) else {
                    return SymVal::Opaque {
                        scope: VarScope::ThreadLocal,
                    };
                };
                SymVal::SyncMulticastCounterPtr {
                    channel_id,
                    byte_offset: expr_add(&byte_offset, &off),
                    is_multicast,
                }
            }
            (
                Some(SymVal::EpochVal {
                    channel_id,
                    cta_coord,
                    delta,
                    factor: 1,
                }),
                Some(ref other),
            )
            | (
                Some(ref other),
                Some(SymVal::EpochVal {
                    channel_id,
                    cta_coord,
                    delta,
                    factor: 1,
                }),
            ) if !is_u64
                && self
                    .sym_as_linear(other)
                    .and_then(|(e, _)| expr_as_const(&e))
                    .and_then(|c| u32::try_from(c).ok())
                    .is_some() =>
            {
                let Some(c) = self
                    .sym_as_linear(other)
                    .and_then(|(e, _)| expr_as_const(&e))
                    .and_then(|v| u32::try_from(v).ok())
                else {
                    return SymVal::Opaque {
                        scope: VarScope::ThreadLocal,
                    };
                };
                if let Some(next_delta) = delta.checked_add(c) {
                    SymVal::EpochVal {
                        channel_id,
                        cta_coord,
                        delta: next_delta,
                        factor: 1,
                    }
                } else {
                    SymVal::Opaque {
                        scope: expr_scope(&cta_coord),
                    }
                }
            }
            (
                Some(SymVal::SharedPtr {
                    region_id,
                    byte_offset,
                    swizzle,
                    target_rank,
                }),
                Some(ref other),
            )
            | (
                Some(ref other),
                Some(SymVal::SharedPtr {
                    region_id,
                    byte_offset,
                    swizzle,
                    target_rank,
                }),
            ) if self.sym_as_linear(other).is_some() => {
                let Some((off, _)) = self.sym_as_linear(other) else {
                    return SymVal::Opaque {
                        scope: VarScope::ThreadLocal,
                    };
                };
                SymVal::SharedPtr {
                    region_id,
                    byte_offset: expr_add(&byte_offset, &off),
                    swizzle: if swizzle.is_some()
                        && expr_as_const(&off).is_some_and(|c| c % 16 == 0)
                    {
                        swizzle
                    } else {
                        None
                    },
                    target_rank,
                }
            }
            (
                Some(SymVal::GmmaDesc {
                    region_id,
                    byte_offset,
                    lbo_bytes,
                    sbo_bytes,
                    swizzle,
                    encoded_const,
                }),
                Some(ref other),
            )
            | (
                Some(ref other),
                Some(SymVal::GmmaDesc {
                    region_id,
                    byte_offset,
                    lbo_bytes,
                    sbo_bytes,
                    swizzle,
                    encoded_const,
                }),
            ) if is_u64 && self.sym_as_linear(other).is_some() => {
                let Some((off, _)) = self.sym_as_linear(other) else {
                    return SymVal::Opaque {
                        scope: VarScope::ThreadLocal,
                    };
                };
                if let Some(c) = expr_as_const(&off) {
                    let c_u64 = c as u64;
                    if (c_u64 & 0x3fff) == 0 && (encoded_const & c_u64) == 0 {
                        if let Some(merged) = Self::merge_gmma_desc_const(
                            region_id,
                            byte_offset,
                            encoded_const,
                            c_u64,
                        ) {
                            return merged;
                        }
                        return SymVal::Opaque {
                            scope: VarScope::ThreadLocal,
                        };
                    }
                    if (0..16384).contains(&c) {
                        return SymVal::GmmaDesc {
                            region_id,
                            byte_offset: expr_add(&byte_offset, &expr_const(c * 16)),
                            lbo_bytes,
                            sbo_bytes,
                            swizzle,
                            encoded_const,
                        };
                    }
                    return SymVal::Opaque {
                        scope: expr_scope(&byte_offset),
                    };
                }
                if self
                    .var_table
                    .expr_bounds(&off)
                    .is_some_and(|(lo, hi)| lo >= 0 && hi < 16384)
                {
                    return SymVal::GmmaDesc {
                        region_id,
                        byte_offset: expr_add(&byte_offset, &expr_scale(&off, 16)),
                        lbo_bytes,
                        sbo_bytes,
                        swizzle,
                        encoded_const,
                    };
                }
                SymVal::Opaque {
                    scope: combine_scopes(expr_scope(&byte_offset), expr_scope(&off)),
                }
            }
            (a, b) => SymVal::Opaque {
                scope: combine_scopes(sym_scope_opt(a.as_ref()), sym_scope_opt(b.as_ref())),
            },
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn combine_mul(
        &self,
        site_id: u32,
        a: Option<SymVal>,
        b: Option<SymVal>,
        is_wide: bool,
        is_64: bool,
        is_unsigned: bool,
        out: &mut Vec<CoreStmt>,
    ) -> SymVal {
        let la = a.as_ref().and_then(|v| self.sym_as_linear(v));
        let lb = b.as_ref().and_then(|v| self.sym_as_linear(v));
        if let (Some((ea, wa)), Some((eb, wb))) = (la, lb) {
            let signed = !is_unsigned;
            if is_wide {
                // Hardware widens both 32-bit operands to 64-bit prior to multiplying: emit
                // decoupled 1D `Int32Check` on any wrapping 32-bit arithmetic operand (`U32Offset`)
                // or any operand not statically bounded in 32-bit range, and mark the exact
                // 64-bit product `AddrWidth::U64Offset`.
                if matches!(wa, AddrWidth::U32Offset) {
                    out.push(CoreStmt::Inst {
                        site_id,
                        inst: CoreInst::Int32Check {
                            check_expr: ea.duplicate(),
                            signed,
                        },
                    });
                } else {
                    self.emit_int32_check_if_needed(site_id, &ea, signed, out);
                }
                if matches!(wb, AddrWidth::U32Offset) {
                    out.push(CoreStmt::Inst {
                        site_id,
                        inst: CoreInst::Int32Check {
                            check_expr: eb.duplicate(),
                            signed,
                        },
                    });
                } else {
                    self.emit_int32_check_if_needed(site_id, &eb, signed, out);
                }
            }
            let a_widened = matches!(a.as_ref(), Some(SymVal::WidenedLinear { .. }));
            let b_widened = matches!(b.as_ref(), Some(SymVal::WidenedLinear { .. }));
            let width = if is_wide {
                AddrWidth::U64Offset
            } else if is_64 {
                let eff_wa = if a_widened { AddrWidth::U64Offset } else { wa };
                let eff_wb = if b_widened { AddrWidth::U64Offset } else { wb };
                combine_width(eff_wa, eff_wb)
            } else {
                AddrWidth::U32Offset
            };
            if let Some(ca) = expr_as_const(&ea) {
                return match expr_scale_checked(&eb, ca) {
                    Some(expr) => SymVal::Linear { expr, width },
                    None => SymVal::Opaque {
                        scope: combine_scopes(expr_scope(&ea), expr_scope(&eb)),
                    },
                };
            }
            if let Some(cb) = expr_as_const(&eb) {
                return match expr_scale_checked(&ea, cb) {
                    Some(expr) => SymVal::Linear { expr, width },
                    None => SymVal::Opaque {
                        scope: combine_scopes(expr_scope(&ea), expr_scope(&eb)),
                    },
                };
            }
            if let Some((row, stride_var, scale_bytes)) = self.match_stride_mul(&ea, &eb) {
                return SymVal::RowCol {
                    row,
                    stride_var,
                    col: expr_const(0),
                    scale_bytes,
                    addr_width: width,
                };
            }
            if let Some((row, stride_var, scale_bytes)) = self.match_stride_mul(&eb, &ea) {
                return SymVal::RowCol {
                    row,
                    stride_var,
                    col: expr_const(0),
                    scale_bytes,
                    addr_width: width,
                };
            }
            return SymVal::Opaque {
                scope: combine_scopes(expr_scope(&ea), expr_scope(&eb)),
            };
        }
        match (a, b) {
            (
                Some(SymVal::RowCol {
                    row,
                    stride_var,
                    col,
                    scale_bytes,
                    addr_width,
                }),
                Some(ref other),
            )
            | (
                Some(ref other),
                Some(SymVal::RowCol {
                    row,
                    stride_var,
                    col,
                    scale_bytes,
                    addr_width,
                }),
            ) if self.sym_as_linear(other).is_some() => {
                let Some((ef, wf)) = self.sym_as_linear(other) else {
                    return SymVal::Opaque {
                        scope: VarScope::ThreadLocal,
                    };
                };
                let eff_wf = if is_wide || (is_64 && matches!(other, SymVal::WidenedLinear { .. }))
                {
                    AddrWidth::U64Offset
                } else {
                    wf
                };
                let next_w = if is_wide || is_64 {
                    combine_width(addr_width, eff_wf)
                } else {
                    AddrWidth::U32Offset
                };
                if let Some(f) = expr_as_const(&ef) {
                    return SymVal::RowCol {
                        row,
                        stride_var,
                        col,
                        scale_bytes: scale_bytes.saturating_mul(f),
                        addr_width: next_w,
                    };
                }
                if scale_bytes == 1
                    && let Some((next_var, coeff)) = self.match_known_nd_stride_var(&ef)
                {
                    return SymVal::NdIndex {
                        coords: vec![row, col, expr_const(0)],
                        strides: vec![NdStride::Var(stride_var), NdStride::Var(next_var)],
                        scale_bytes: coeff,
                        addr_width: next_w,
                    };
                }
                SymVal::Opaque {
                    scope: combine_scopes(expr_scope(&row), expr_scope(&ef)),
                }
            }
            (
                Some(SymVal::NdIndex {
                    mut coords,
                    mut strides,
                    scale_bytes,
                    addr_width,
                }),
                Some(ref other),
            )
            | (
                Some(ref other),
                Some(SymVal::NdIndex {
                    mut coords,
                    mut strides,
                    scale_bytes,
                    addr_width,
                }),
            ) if self.sym_as_linear(other).is_some() => {
                let Some((ef, wf)) = self.sym_as_linear(other) else {
                    return SymVal::Opaque {
                        scope: VarScope::ThreadLocal,
                    };
                };
                let eff_wf = if is_wide || (is_64 && matches!(other, SymVal::WidenedLinear { .. }))
                {
                    AddrWidth::U64Offset
                } else {
                    wf
                };
                let next_w = if is_wide || is_64 {
                    combine_width(addr_width, eff_wf)
                } else {
                    AddrWidth::U32Offset
                };
                if let Some(f) = expr_as_const(&ef) {
                    return SymVal::NdIndex {
                        coords,
                        strides,
                        scale_bytes: scale_bytes.saturating_mul(f),
                        addr_width: next_w,
                    };
                }
                if scale_bytes == 1
                    && let Some((next_var, coeff)) = self.match_known_nd_stride_var(&ef)
                {
                    strides.push(NdStride::Var(next_var));
                    coords.push(expr_const(0));
                    return SymVal::NdIndex {
                        coords,
                        strides,
                        scale_bytes: coeff,
                        addr_width: next_w,
                    };
                }
                SymVal::Opaque {
                    scope: combine_scopes(
                        coords.iter().fold(VarScope::WorldUniform, |acc, c| {
                            combine_scopes(acc, expr_scope(c))
                        }),
                        expr_scope(&ef),
                    ),
                }
            }
            (
                Some(SymVal::EpochVal {
                    channel_id,
                    cta_coord,
                    delta,
                    factor,
                }),
                Some(ref other),
            )
            | (
                Some(ref other),
                Some(SymVal::EpochVal {
                    channel_id,
                    cta_coord,
                    delta,
                    factor,
                }),
            ) if !is_wide && !is_64 && self.sym_as_linear(other).is_some() => {
                let Some((ef, _)) = self.sym_as_linear(other) else {
                    return SymVal::Opaque {
                        scope: VarScope::ThreadLocal,
                    };
                };
                if let Some(f) = expr_as_const(&ef).and_then(|v| u32::try_from(v).ok())
                    && f > 0
                    && let Some(next_f) = factor.checked_mul(f)
                    && next_f < u32::MAX
                {
                    return SymVal::EpochVal {
                        channel_id,
                        cta_coord,
                        delta,
                        factor: next_f,
                    };
                }
                if factor == 1 && self.world_size_expr.as_ref().is_some_and(|ws| ws == &ef) {
                    return SymVal::EpochVal {
                        channel_id,
                        cta_coord,
                        delta,
                        factor: u32::MAX,
                    };
                }
                SymVal::Opaque {
                    scope: combine_scopes(expr_scope(&cta_coord), expr_scope(&ef)),
                }
            }
            (a, b) => SymVal::Opaque {
                scope: combine_scopes(sym_scope_opt(a.as_ref()), sym_scope_opt(b.as_ref())),
            },
        }
    }

    fn match_known_nd_stride_var(&self, stride_e: &LinearExpr) -> Option<(u32, i64)> {
        if stride_e.constant != 0 || stride_e.terms.len() != 1 {
            return None;
        }
        let t = stride_e.terms[0];
        if t.coeff <= 0 {
            return None;
        }
        let is_known = self.buffers_by_id.values().any(|b| {
            b.dim_cols_var == Some(t.var_id)
                || b.nd_strides
                    .iter()
                    .skip(1)
                    .any(|s| *s == Some(NdStride::Var(t.var_id)))
        });
        if is_known {
            Some((t.var_id, t.coeff))
        } else {
            None
        }
    }

    fn match_nd_coords_for_buffer(
        &self,
        meta: &super::BufferMeta,
        coords: &[LinearExpr],
        strides: &[NdStride],
    ) -> Option<Vec<LinearExpr>> {
        let rank = meta.nd_dims.len();
        if rank < 2 || coords.len() != strides.len() + 1 || coords.len() > rank {
            return None;
        }
        let tail_start = rank - strides.len();
        for (idx, s) in strides.iter().enumerate() {
            if meta.nd_strides.get(tail_start + idx).copied().flatten() != Some(*s) {
                return None;
            }
        }
        if coords.len() == rank {
            return Some(coords.iter().map(LinearExpr::duplicate).collect());
        }
        // Split flattened leading coordinate `coords[0]` across constant inner leading dims
        // `meta.nd_strides[1..tail_start]` (e.g. `shape = [B, 8, S, 64]`, `coords[0] = 8*b + h`).
        let mut lead_rem = coords[0].duplicate();
        let mut rev_lead: Vec<LinearExpr> = Vec::with_capacity(tail_start);
        for dim_idx in (1..tail_start).rev() {
            let Some(NdStride::Const(d)) = meta.nd_strides.get(dim_idx).copied().flatten() else {
                return None;
            };
            if d <= 0 {
                return None;
            }
            let (q, r) = split_by_constant_stride(&lead_rem, d);
            rev_lead.push(r);
            lead_rem = q;
        }
        rev_lead.push(lead_rem);
        rev_lead.reverse();
        for c in &coords[1..] {
            rev_lead.push(c.duplicate());
        }
        Some(rev_lead)
    }

    fn match_stride_mul(
        &self,
        row_e: &LinearExpr,
        stride_e: &LinearExpr,
    ) -> Option<(LinearExpr, u32, i64)> {
        let (var_id, coeff) = self.match_known_nd_stride_var(stride_e)?;
        Some((row_e.duplicate(), var_id, coeff))
    }

    pub(super) fn eval_pred_op(&self, op: Option<&Operand>, env: &SymEnv) -> PredVal {
        match op {
            Some(Operand::Reg(r)) => env.preds.get(r).cloned().unwrap_or(PredVal::Opaque {
                scope: VarScope::ThreadLocal,
            }),
            Some(Operand::ImmInt(v)) => PredVal::Const(*v != 0),
            _ => PredVal::Opaque {
                scope: VarScope::ThreadLocal,
            },
        }
    }
}

pub(super) fn push_pred_guards(pred: &PredVal, guards: &mut Vec<LinearCmp>) {
    match pred {
        PredVal::Cmp(c) => guards.push(c.duplicate()),
        PredVal::And(a, b) => {
            push_pred_guards(a, guards);
            push_pred_guards(b, guards);
        }
        _ => {}
    }
}

// --- Pure helpers ---

pub(super) fn is_allowed_pure_alu(op: &str) -> bool {
    matches!(
        op,
        "mov"
            | "cvt"
            | "cvta"
            | "add"
            | "sub"
            | "mul"
            | "mad"
            | "fma"
            | "div"
            | "rem"
            | "abs"
            | "neg"
            | "min"
            | "max"
            | "and"
            | "or"
            | "xor"
            | "not"
            | "shl"
            | "shr"
            | "setp"
            | "selp"
            | "rcp"
            | "rsqrt"
            | "sqrt"
            | "ex2"
            | "lg2"
            | "sin"
            | "cos"
            | "tanh"
            | "copysign"
            | "bfind"
            | "brev"
            | "clz"
            | "popc"
            | "lop3"
            | "prmt"
            | "bfe"
            | "bfi"
            | "shf"
            | "set"
            | "slct"
            | "addc"
            | "subc"
            | "dp4a"
    )
}

pub(super) fn is_unit_var(e: &LinearExpr, var_id: u32) -> bool {
    e.constant == 0 && e.terms.len() == 1 && e.terms[0].var_id == var_id && e.terms[0].coeff == 1
}

pub(super) fn collect_dst_names(op: &Operand, out: &mut BTreeSet<String>) {
    op.for_each_defined_reg(|r| {
        out.insert(r.to_owned());
    });
}

pub(super) fn is_integer_ptx_inst(inst: &PtxInst) -> bool {
    inst.modifiers.iter().any(|m| {
        matches!(
            m.as_str(),
            "u8" | "u16"
                | "u32"
                | "u64"
                | "s8"
                | "s16"
                | "s32"
                | "s64"
                | "b8"
                | "b16"
                | "b32"
                | "b64"
        )
    })
}

pub(super) fn is_unsigned_ptx_inst(inst: &PtxInst) -> bool {
    inst.modifiers
        .iter()
        .any(|m| matches!(m.as_str(), "u8" | "u16" | "u32" | "u64"))
}
