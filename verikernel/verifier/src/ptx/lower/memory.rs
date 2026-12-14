//! Memory instruction lowering (`ld`, `st`, `cp.async`, `ldmatrix`, `mma`, `mapa`, TMA, atomics).

use super::abi::split_by_constant_stride;
use super::dataflow::{is_integer_ptx_inst, is_unsigned_ptx_inst};
use super::{
    AtomicSiteMeta, CpAsyncSiteMeta, GlobalSiteMeta, LowerCtx, LowerError, SharedSiteMeta,
    TensorMapMeta, TmaSiteMeta, WgmmaSiteMeta,
};
use crate::ptx::ast::{
    MmaDescriptor, Operand, PtxInst, WgmmaDescriptor, parse_atomic_dtype,
    parse_commutative_atomic_op, ptx_load_store_bytes,
};
use crate::ptx::sym::{
    ArrayReadOrigin, InferredSwizzle, SymEnv, SymVal, VarUniformity, expr_add, expr_as_const,
    expr_const, expr_div_exact, expr_scale, expr_sub, expr_var, infer_linear_smem_row_bytes,
    sym_scope_opt,
};
use crate::spec::{BufferAccess, BufferElemInvariant, SpecDType};
use std::collections::BTreeSet;
use verikernel_core::ir::{
    AddrWidth, AtomicScope, CacheHint, CmpOp, CoreInst, CoreStmt, CrossRankSyncKind, DType,
    GlobalStoreMode, LinearCmp, LinearExpr, MmaKind, SwizzleKind, TmaGlobalSpan, VarScope,
    WgmmaInputKind, WgmmaOperandA,
};

impl<'a> LowerCtx<'a> {
    pub(super) fn lower_cp_async(
        &mut self,
        inst: &PtxInst,
        env: &SymEnv,
        out: &mut Vec<CoreStmt>,
    ) -> Result<(), LowerError> {
        if inst.has_modifier("bulk") {
            return self.lower_tma(inst, env, out);
        }
        let site_id = inst.site_id;
        let line = inst.line;
        if inst.has_modifier("commit_group") {
            out.push(CoreStmt::Inst {
                site_id,
                inst: CoreInst::CpAsyncCommit,
            });
            return Ok(());
        }
        if inst.has_modifier("wait_group") {
            let max_pending = self.extract_last_u32_imm(inst, env).ok_or_else(|| {
                LowerError::sync(
                    line,
                    "cp.async.wait_group requires a constant pending-group count",
                )
            })?;
            out.push(CoreStmt::Inst {
                site_id,
                inst: CoreInst::CpAsyncWaitGroup { max_pending },
            });
            return Ok(());
        }
        if inst.has_modifier("wait_all") {
            out.push(CoreStmt::Inst {
                site_id,
                inst: CoreInst::CpAsyncWaitGroup { max_pending: 0 },
            });
            return Ok(());
        }
        if inst.modifiers.iter().any(|m| m.contains("L2::cache_hint"))
            && self.launch.cuda_minor_version < 4
        {
            return Err(LowerError::contract(
                line,
                "cp.async L2::cache_hint is unsafe before CUDA 13.4",
            ));
        }
        if inst.operands.len() != 3 && inst.operands.len() != 4 {
            return Err(LowerError::contract(
                line,
                format!(
                    "cp.async expects 3 or 4 operands, got {}",
                    inst.operands.len()
                ),
            ));
        }
        let (dst_region_id, dst_byte_offset, dst_sw, _) =
            self.resolve_shared_addr_op(inst.operands.first(), env, line)?;
        let dst_width_bytes = match inst.operands.get(2).map(|o| self.eval_operand(o, env)) {
            Some(SymVal::Linear { expr, .. }) => expr_as_const(&expr)
                .and_then(|v| u32::try_from(v).ok())
                .filter(|&v| matches!(v, 4 | 8 | 16))
                .ok_or_else(|| {
                    LowerError::contract(
                        line,
                        "cp.async transfer size must be constant 4, 8, or 16 bytes",
                    )
                })?,
            _ => {
                return Err(LowerError::contract(
                    line,
                    "cp.async requires constant byte size operand",
                ));
            }
        };
        let mut src_guard: Option<LinearCmp> = None;
        if let Some(src_size_op) = inst.operands.get(3) {
            match src_size_op {
                Operand::Reg(_) | Operand::ImmInt(_) => {
                    if let Some((e, _)) = self.sym_as_linear(&self.eval_operand(src_size_op, env)) {
                        if let Some(c) = expr_as_const(&e) {
                            if c < 0 || c > i64::from(dst_width_bytes) {
                                return Err(LowerError::contract(
                                    line,
                                    format!(
                                        "cp.async src_size ({c}) must be within 0..={dst_width_bytes}"
                                    ),
                                ));
                            }
                            if c == 0 {
                                src_guard = Some(LinearCmp {
                                    lhs: expr_const(0),
                                    op: CmpOp::Eq,
                                    rhs: expr_const(1),
                                });
                            }
                        } else if e.constant == 0
                            && e.terms.len() == 1
                            && e.terms[0].coeff == 1
                            && let Some(info) = self.var_table.get(e.terms[0].var_id)
                            && let Some((cmp, then_e, else_e)) = &info.ite_def
                        {
                            let w_i64 = i64::from(dst_width_bytes);
                            if expr_as_const(then_e) == Some(w_i64)
                                && expr_as_const(else_e) == Some(0)
                            {
                                src_guard = Some(cmp.duplicate());
                            } else if expr_as_const(then_e) == Some(0)
                                && expr_as_const(else_e) == Some(w_i64)
                            {
                                src_guard = Some(cmp.negated());
                            }
                        }
                    }
                }
                _ => {
                    return Err(LowerError::contract(
                        line,
                        format!("invalid cp.async src_size operand `{src_size_op}`"),
                    ));
                }
            }
        }
        let src_sym = inst.operands.get(1).map(|o| self.eval_operand(o, env));
        let (buf_id, src_row, src_col, coords, width_elems, addr_width, _) =
            self.decompose_global_ptr(src_sym, dst_width_bytes);
        let src_coords: Vec<LinearExpr> = coords.iter().rev().map(LinearExpr::duplicate).collect();
        let src_buf_name = self
            .buffers_by_id
            .get(&buf_id)
            .map(|m| m.name.clone())
            .unwrap_or_default();
        let (dst_swizzle, dst_swizzle_row) = match dst_sw.as_ref() {
            Some(s) => (s.kind, s.row_expr.as_ref().map(LinearExpr::duplicate)),
            None => (SwizzleKind::Linear, None),
        };
        self.sites.cp_async_sites.insert(
            site_id,
            CpAsyncSiteMeta {
                src_buf_id: buf_id,
                src_buf_name,
                src_row: src_row.duplicate(),
                src_col: src_col.duplicate(),
                width_elems,
                dst_region_id,
                dst_byte_offset: dst_byte_offset.duplicate(),
                dst_width_bytes,
                dst_swizzle: dst_sw.as_ref().map(|s| (s.kind, s.row_bytes)),
                dst_swizzle_row: dst_swizzle_row.as_ref().map(LinearExpr::duplicate),
                src_guard: src_guard.as_ref().map(LinearCmp::duplicate),
                guards: self.path_guards.iter().map(LinearCmp::duplicate).collect(),
            },
        );
        out.push(CoreStmt::Inst {
            site_id,
            inst: CoreInst::CpAsync {
                buf_id,
                src_coords,
                width_elems,
                addr_width,
                src_guard,
                dst_region_id,
                dst_byte_offset,
                dst_width_bytes,
                dst_swizzle,
                dst_swizzle_row,
            },
        });
        Ok(())
    }

    fn resolve_tensor_coord(
        &self,
        op: Option<&Operand>,
        env: &SymEnv,
        line: u32,
    ) -> Result<(TensorMapMeta, Vec<LinearExpr>), LowerError> {
        let Some(Operand::TensorCoord { base, coords }) = op else {
            return Err(LowerError::contract(
                line,
                "TMA tensor instruction requires `[tmap, {c0, ...}]` coordinate operand",
            ));
        };
        let tm = if base.starts_with('%') {
            match self.eval_reg(base, env) {
                SymVal::TensorMapDesc {
                    map_id,
                    is_generic: true,
                    ..
                } => self
                    .tensor_maps_by_id
                    .get(&map_id)
                    .cloned()
                    .ok_or_else(|| {
                        LowerError::contract(line, format!("unknown tensor map id {map_id}"))
                    })?,
                SymVal::TensorMapDesc {
                    is_generic: false,
                    map_name,
                    ..
                } => {
                    return Err(LowerError::contract(
                        line,
                        format!(
                            "TMA descriptor `{base}` (from `.param` `{map_name}`) must be converted to generic address space via `cvta.param.u64` before `cp.async.bulk.tensor`"
                        ),
                    ));
                }
                _ => {
                    return Err(LowerError::contract(
                        line,
                        format!(
                            "TMA descriptor register `{base}` does not hold a bound CUtensorMap"
                        ),
                    ));
                }
            }
        } else {
            return Err(LowerError::contract(
                line,
                format!(
                    "TMA descriptor `{base}` must be converted to a generic 64-bit pointer via `cvta.param.u64` before `cp.async.bulk.tensor`"
                ),
            ));
        };
        if coords.len() != tm.rank {
            return Err(LowerError::contract(
                line,
                format!(
                    "TMA tensor map `{}` expects {} coordinates, got {}",
                    tm.map_name,
                    tm.rank,
                    coords.len()
                ),
            ));
        }
        let mut eval_coords = Vec::with_capacity(coords.len());
        for (idx, c) in coords.iter().enumerate() {
            let Some((e, _)) = self.sym_as_linear(&self.eval_operand(c, env)) else {
                return Err(LowerError::memory(
                    line,
                    format!("TMA coordinate[{idx}] `{c}` is non-affine or opaque"),
                ));
            };
            eval_coords.push(e);
        }
        Ok((tm, eval_coords))
    }

    fn lower_tma(
        &mut self,
        inst: &PtxInst,
        env: &SymEnv,
        out: &mut Vec<CoreStmt>,
    ) -> Result<(), LowerError> {
        let site_id = inst.site_id;
        let line = inst.line;

        // Reject sm_100a-only TMA modifiers (`cta_group::1`, `cta_group::2`) via verikernel-core's
        // certified `ForbiddenSm100aTma` marker. Hopper `.multicast::cluster` is routed through
        // `CoreInst::TmaLoad { multicast_mask: Some(..) }` and gated per-arch in `verikernel-core`.
        if inst
            .modifiers
            .iter()
            .any(|m| m == "cta_group::1" || m == "cta_group::2" || m.starts_with("cta_group::"))
        {
            out.push(CoreStmt::Inst {
                site_id,
                inst: CoreInst::ForbiddenSm100aTma,
            });
            return Ok(());
        }

        if inst.has_modifier("commit_group") {
            out.push(CoreStmt::Inst {
                site_id,
                inst: CoreInst::BulkCommit,
            });
            return Ok(());
        }

        if inst.has_modifier("wait_group") {
            let read_only = inst.has_modifier("read");
            let max_pending = self.extract_last_u32_imm(inst, env).ok_or_else(|| {
                LowerError::sync(
                    line,
                    "cp.async.bulk.wait_group requires a constant pending-group count",
                )
            })?;
            out.push(CoreStmt::Inst {
                site_id,
                inst: CoreInst::BulkWaitGroup {
                    max_pending,
                    read_only,
                },
            });
            return Ok(());
        }

        if inst.has_modifier("prefetch") {
            if inst.has_modifier("tensor") {
                let _ = self.resolve_tensor_coord(inst.operands.first(), env, line)?;
                return Ok(());
            }
            let Some(op0) = inst.operands.first() else {
                return Err(LowerError::memory(
                    line,
                    "cp.async.bulk.prefetch missing address operand",
                ));
            };
            if !matches!(self.eval_operand(op0, env), SymVal::GlobalPtr { .. }) {
                return Err(LowerError::memory(
                    line,
                    format!(
                        "cp.async.bulk.prefetch address `{op0}` does not derive from a global buffer"
                    ),
                ));
            }
            return Ok(());
        }

        if inst.modifiers.iter().any(|m| m.contains("L2::cache_hint"))
            && self.launch.cuda_minor_version < 4
        {
            return Err(LowerError::contract(
                line,
                "cp.async.bulk L2::cache_hint is unsafe before CUDA 13.4",
            ));
        }

        if inst.has_modifier("im2col") || inst.has_modifier("reduce") {
            return Err(LowerError::contract(
                line,
                format!(
                    "unsupported TMA mode in `{}` (canonical subset supports `.tile` and linear bulk transfers)",
                    inst.full_mnemonic()
                ),
            ));
        }

        let shared_pos = inst
            .modifiers
            .iter()
            .position(|m| m == "shared::cta" || m == "shared::cluster" || m == "shared");
        let global_pos = inst.modifiers.iter().position(|m| m == "global");
        let has_mbar_tx = inst
            .modifiers
            .iter()
            .any(|m| m.starts_with("mbarrier::complete_tx"));
        let has_bulk_group = inst.has_modifier("bulk_group");

        let is_g2s = match (shared_pos, global_pos) {
            (Some(sp), Some(gp)) if sp < gp => true,
            (Some(sp), Some(gp)) if gp < sp => false,
            _ if has_mbar_tx && !has_bulk_group => true,
            _ if has_bulk_group && !has_mbar_tx => false,
            _ => {
                return Err(LowerError::contract(
                    line,
                    format!(
                        "cannot determine TMA transfer direction for `{}`",
                        inst.full_mnemonic()
                    ),
                ));
            }
        };

        let is_cluster = inst.modifiers.iter().any(|m| m == "shared::cluster");
        let is_multicast = inst.has_modifier("multicast::cluster");
        if is_multicast && (!is_g2s || !is_cluster) {
            return Err(LowerError::contract(
                line,
                format!(
                    "TMA `.multicast::cluster` in `{}` requires G2S `.shared::cluster`",
                    inst.full_mnemonic()
                ),
            ));
        }
        if !is_g2s && is_cluster {
            return Err(LowerError::contract(
                line,
                format!(
                    "TMA store `{}` cannot read from `shared::cluster`",
                    inst.full_mnemonic()
                ),
            ));
        }

        if inst.has_modifier("tensor") {
            let explicit_rank = inst.modifiers.iter().find_map(|m| match m.as_str() {
                "1d" => Some(1usize),
                "2d" => Some(2),
                "3d" => Some(3),
                "4d" => Some(4),
                "5d" => Some(5),
                _ => None,
            });
            if is_g2s {
                let (dst_region_id, dst_byte_offset, _, dest_rank) =
                    self.resolve_shared_addr_op(inst.operands.first(), env, line)?;
                let (tm, coords) = self.resolve_tensor_coord(inst.operands.get(1), env, line)?;
                if let Some(er) = explicit_rank
                    && er != tm.rank
                {
                    return Err(LowerError::contract(
                        line,
                        format!(
                            "TMA `.{er}d` disagrees with tensor map `{}` rank ({})",
                            tm.map_name, tm.rank
                        ),
                    ));
                }
                let (mb_region, mb_off, _, mbar_dest_rank) =
                    self.resolve_shared_addr_op(inst.operands.get(2), env, line)?;
                if is_cluster && dest_rank != mbar_dest_rank {
                    return Err(LowerError::sync(
                        line,
                        "cluster TMA load payload and mbarrier target CTA ranks disagree",
                    ));
                }
                let multicast_mask = if is_multicast {
                    let mask = inst
                        .operands
                        .get(3)
                        .and_then(|o| self.sym_as_linear(&self.eval_operand(o, env)))
                        .and_then(|(e, _)| expr_as_const(&e))
                        .and_then(|v| u32::try_from(v).ok())
                        .filter(|&m| m > 0 && m <= 0xFFFF)
                        .ok_or_else(|| {
                            LowerError::contract(
                                line,
                                "TMA `.multicast::cluster` requires a constant non-zero 16-bit CTA mask",
                            )
                        })?;
                    Some(mask)
                } else {
                    None
                };
                let mb_id = self.alloc_mbarrier_id(mb_region, &mb_off, line)?;
                self.sites.tma_sites.insert(
                    site_id,
                    TmaSiteMeta {
                        is_store: false,
                        map_id: Some(tm.map_id),
                        map_name: Some(tm.map_name.clone()),
                        buf_id: tm.buf_id,
                        buf_name: tm.buf_name.clone(),
                        coords: coords.iter().map(LinearExpr::duplicate).collect(),
                        linear_row: None,
                        linear_col: None,
                        linear_width_elems: 0,
                        smem_region_id: dst_region_id,
                        smem_byte_offset: dst_byte_offset.duplicate(),
                        tile_bytes: tm.tile_bytes,
                        swizzle: tm.swizzle,
                        box_dims: tm.box_dims.clone(),
                        elem_bytes: tm.elem_bytes,
                        guards: self.path_guards.iter().map(LinearCmp::duplicate).collect(),
                    },
                );
                out.push(CoreStmt::Inst {
                    site_id,
                    inst: CoreInst::TmaLoad {
                        span: TmaGlobalSpan::TensorMap {
                            map_id: tm.map_id,
                            coords,
                        },
                        dst_region_id,
                        dst_byte_offset,
                        mb_id,
                        is_cluster,
                        dest_rank,
                        multicast_mask,
                    },
                });
                return Ok(());
            } else {
                let (tm, coords) = self.resolve_tensor_coord(inst.operands.first(), env, line)?;
                if let Some(er) = explicit_rank
                    && er != tm.rank
                {
                    return Err(LowerError::contract(
                        line,
                        format!(
                            "TMA `.{er}d` disagrees with tensor map `{}` rank ({})",
                            tm.map_name, tm.rank
                        ),
                    ));
                }
                let (src_region_id, src_byte_offset, _, _) =
                    self.resolve_shared_addr_op(inst.operands.get(1), env, line)?;
                self.sites.tma_sites.insert(
                    site_id,
                    TmaSiteMeta {
                        is_store: true,
                        map_id: Some(tm.map_id),
                        map_name: Some(tm.map_name.clone()),
                        buf_id: tm.buf_id,
                        buf_name: tm.buf_name.clone(),
                        coords: coords.iter().map(LinearExpr::duplicate).collect(),
                        linear_row: None,
                        linear_col: None,
                        linear_width_elems: 0,
                        smem_region_id: src_region_id,
                        smem_byte_offset: src_byte_offset.duplicate(),
                        tile_bytes: tm.tile_bytes,
                        swizzle: tm.swizzle,
                        box_dims: tm.box_dims.clone(),
                        elem_bytes: tm.elem_bytes,
                        guards: self.path_guards.iter().map(LinearCmp::duplicate).collect(),
                    },
                );
                out.push(CoreStmt::Inst {
                    site_id,
                    inst: CoreInst::TmaStore {
                        span: TmaGlobalSpan::TensorMap {
                            map_id: tm.map_id,
                            coords,
                        },
                        src_region_id,
                        src_byte_offset,
                    },
                });
                return Ok(());
            }
        }

        // Linear bulk TMA (`cp.async.bulk.{shared,global}...`).
        let transfer_bytes = inst
            .operands
            .get(2)
            .and_then(|o| self.sym_as_linear(&self.eval_operand(o, env)))
            .and_then(|(e, _)| expr_as_const(&e))
            .and_then(|v| u32::try_from(v).ok())
            .filter(|&v| v > 0)
            .ok_or_else(|| {
                LowerError::contract(
                    line,
                    "linear cp.async.bulk requires a positive constant byte size operand",
                )
            })?;

        if is_g2s {
            let (dst_region_id, dst_byte_offset, _, dest_rank) =
                self.resolve_shared_addr_op(inst.operands.first(), env, line)?;
            let src_sym = inst.operands.get(1).map(|o| self.eval_operand(o, env));
            let (buf_id, row, col, coords, width_elems, addr_width, _) =
                self.decompose_global_ptr(src_sym, transfer_bytes);
            let core_coords: Vec<LinearExpr> =
                coords.iter().rev().map(LinearExpr::duplicate).collect();
            let (mb_region, mb_off, _, mbar_dest_rank) =
                self.resolve_shared_addr_op(inst.operands.get(3), env, line)?;
            if is_cluster && dest_rank != mbar_dest_rank {
                return Err(LowerError::sync(
                    line,
                    "cluster linear TMA load payload and mbarrier target CTA ranks disagree",
                ));
            }
            let multicast_mask = if is_multicast {
                let mask = inst
                    .operands
                    .get(4)
                    .and_then(|o| self.sym_as_linear(&self.eval_operand(o, env)))
                    .and_then(|(e, _)| expr_as_const(&e))
                    .and_then(|v| u32::try_from(v).ok())
                    .filter(|&m| m > 0 && m <= 0xFFFF)
                    .ok_or_else(|| {
                        LowerError::contract(
                            line,
                            "linear TMA `.multicast::cluster` requires a constant non-zero 16-bit CTA mask",
                        )
                    })?;
                Some(mask)
            } else {
                None
            };
            let mb_id = self.alloc_mbarrier_id(mb_region, &mb_off, line)?;
            let (buf_name, elem_bytes) = self
                .buffers_by_id
                .get(&buf_id)
                .map(|m| (m.name.clone(), m.elem_bytes))
                .unwrap_or_else(|| (String::new(), 1));
            self.sites.tma_sites.insert(
                site_id,
                TmaSiteMeta {
                    is_store: false,
                    map_id: None,
                    map_name: None,
                    buf_id,
                    buf_name,
                    coords: Vec::new(),
                    linear_row: Some(row.duplicate()),
                    linear_col: Some(col.duplicate()),
                    linear_width_elems: width_elems,
                    smem_region_id: dst_region_id,
                    smem_byte_offset: dst_byte_offset.duplicate(),
                    tile_bytes: transfer_bytes,
                    swizzle: SwizzleKind::Linear,
                    box_dims: Vec::new(),
                    elem_bytes,
                    guards: self.path_guards.iter().map(LinearCmp::duplicate).collect(),
                },
            );
            out.push(CoreStmt::Inst {
                site_id,
                inst: CoreInst::TmaLoad {
                    span: TmaGlobalSpan::Linear {
                        buf_id,
                        coords: core_coords,
                        width_elems,
                        addr_width,
                        transfer_bytes,
                    },
                    dst_region_id,
                    dst_byte_offset,
                    mb_id,
                    is_cluster,
                    dest_rank,
                    multicast_mask,
                },
            });
            Ok(())
        } else {
            let dst_sym = inst.operands.first().map(|o| self.eval_operand(o, env));
            let (buf_id, row, col, coords, width_elems, addr_width, _) =
                self.decompose_global_ptr(dst_sym, transfer_bytes);
            let core_coords: Vec<LinearExpr> =
                coords.iter().rev().map(LinearExpr::duplicate).collect();
            let (src_region_id, src_byte_offset, _, _) =
                self.resolve_shared_addr_op(inst.operands.get(1), env, line)?;
            let (buf_name, elem_bytes) = self
                .buffers_by_id
                .get(&buf_id)
                .map(|m| (m.name.clone(), m.elem_bytes))
                .unwrap_or_else(|| (String::new(), 1));
            self.sites.tma_sites.insert(
                site_id,
                TmaSiteMeta {
                    is_store: true,
                    map_id: None,
                    map_name: None,
                    buf_id,
                    buf_name,
                    coords: Vec::new(),
                    linear_row: Some(row.duplicate()),
                    linear_col: Some(col.duplicate()),
                    linear_width_elems: width_elems,
                    smem_region_id: src_region_id,
                    smem_byte_offset: src_byte_offset.duplicate(),
                    tile_bytes: transfer_bytes,
                    swizzle: SwizzleKind::Linear,
                    box_dims: Vec::new(),
                    elem_bytes,
                    guards: self.path_guards.iter().map(LinearCmp::duplicate).collect(),
                },
            );
            out.push(CoreStmt::Inst {
                site_id,
                inst: CoreInst::TmaStore {
                    span: TmaGlobalSpan::Linear {
                        buf_id,
                        coords: core_coords,
                        width_elems,
                        addr_width,
                        transfer_bytes,
                    },
                    src_region_id,
                    src_byte_offset,
                },
            });
            Ok(())
        }
    }

    pub(super) fn lower_load(
        &mut self,
        inst: &PtxInst,
        env: &mut SymEnv,
        out: &mut Vec<CoreStmt>,
    ) -> Result<(), LowerError> {
        let site_id = inst.site_id;
        let line = inst.line;
        if inst.has_modifier("param") {
            let (Some(Operand::Reg(dst)), Some(Operand::Mem { base, offset })) =
                (inst.operands.first(), inst.operands.get(1))
            else {
                return Err(LowerError::contract(line, "malformed ld.param instruction"));
            };
            let base_sym = if let Some(b) = self.local_slice_buffers_by_param.get(base) {
                SymVal::GlobalPtr {
                    buf_id: b.buf_id,
                    byte_offset: Some(expr_const(*offset)),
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
                    byte_offset: Some(expr_const(*offset)),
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
                    byte_offset: expr_const(*offset),
                }
            } else if let Some(&(ch_id, role)) = self.sync_params_by_param.get(base) {
                match self.sync_param_sym(ch_id, role) {
                    SymVal::SyncEpochPtr { channel_id, .. } => SymVal::SyncEpochPtr {
                        channel_id,
                        byte_offset: expr_const(*offset),
                    },
                    SymVal::SyncMailboxPeerTablePtr { channel_id, .. } => {
                        SymVal::SyncMailboxPeerTablePtr {
                            channel_id,
                            byte_offset: expr_const(*offset),
                        }
                    }
                    SymVal::SyncMailboxLocalPtr { channel_id, .. } => SymVal::SyncMailboxLocalPtr {
                        channel_id,
                        byte_offset: expr_const(*offset),
                    },
                    SymVal::SyncMulticastCounterPtr {
                        channel_id,
                        is_multicast,
                        ..
                    } => SymVal::SyncMulticastCounterPtr {
                        channel_id,
                        byte_offset: expr_const(*offset),
                        is_multicast,
                    },
                    other => other,
                }
            } else if let Some(b) = self.buffers_by_param.get(base) {
                SymVal::GlobalPtr {
                    buf_id: b.buf_id,
                    byte_offset: Some(expr_const(*offset)),
                    row_col: Some((expr_const(0), expr_const(0))),
                    nd_coords: None,
                    addr_width: AddrWidth::U64Offset,
                    slot_expr: None,
                    rank_coord: None,
                    is_multicast: false,
                    is_cross_rank: false,
                }
            } else if let Some(sc) = self.scalars_by_param.get(base) {
                SymVal::Linear {
                    expr: sc.duplicate(),
                    width: AddrWidth::U64Offset,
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
                return Err(LowerError::contract(
                    line,
                    format!("ld.param references unknown parameter `{base}`"),
                ));
            };
            env.regs.insert(dst.clone(), base_sym);
            return Ok(());
        }

        if inst.has_modifier("local") {
            return Err(LowerError::contract(
                line,
                format!(
                    "local load `{}` is outside canonical sm_120 PTX subset",
                    inst.full_mnemonic()
                ),
            ));
        }

        let is_const = inst.has_modifier("const");
        let mut is_global = inst.has_modifier("global") || is_const;
        let is_shared = inst
            .modifiers
            .iter()
            .any(|m| m == "shared" || m.starts_with("shared::"));

        if is_const {
            let addr_sym = inst.operands.get(1).map(|o| self.eval_operand(o, env));
            let valid_const = matches!(
                addr_sym.as_ref(),
                Some(SymVal::GlobalPtr { buf_id, .. }) if self.const_buf_ids.contains(buf_id)
            );
            if !valid_const {
                return Err(LowerError::memory(
                    line,
                    format!(
                        "`{}` address does not derive from an initialized `.const`/`.global` table",
                        inst.full_mnemonic()
                    ),
                ));
            }
        }

        if !is_global && !is_shared {
            match inst.operands.get(1).map(|o| self.eval_operand(o, env)) {
                Some(
                    SymVal::GlobalPtr { .. }
                    | SymVal::PeerTablePtr { .. }
                    | SymVal::SyncEpochPtr { .. }
                    | SymVal::SyncMailboxPeerTablePtr { .. }
                    | SymVal::SyncMailboxPeerPtr { .. }
                    | SymVal::SyncMailboxLocalPtr { .. }
                    | SymVal::SyncMulticastCounterPtr { .. },
                ) => is_global = true,
                Some(SymVal::SharedPtr { .. }) => {}
                _ => {
                    out.push(CoreStmt::Inst {
                        site_id,
                        inst: CoreInst::ForbiddenGenericPointer,
                    });
                    return Ok(());
                }
            }
        }

        let width_bytes = ptx_load_store_bytes(inst).ok_or_else(|| {
            LowerError::contract(
                line,
                format!(
                    "cannot decode load byte width for `{}`",
                    inst.full_mnemonic()
                ),
            )
        })?;

        if is_global {
            let addr_sym = inst.operands.get(1).map(|o| self.eval_operand(o, env));
            match addr_sym {
                Some(SymVal::PeerTablePtr {
                    target_buf_id,
                    byte_offset,
                }) => {
                    if width_bytes != 8 {
                        return Err(LowerError::memory(
                            line,
                            format!("peer table load must be 64-bit, got {width_bytes} bytes"),
                        ));
                    }
                    let Some(peer_rank) = expr_div_exact(&byte_offset, 8) else {
                        return Err(LowerError::memory(
                            line,
                            "peer table pointer offset must be an 8-byte multiple",
                        ));
                    };
                    let Some(ws_e) = self.world_size_expr.as_ref().map(LinearExpr::duplicate)
                    else {
                        return Err(LowerError::memory(
                            line,
                            "peer table load requires multi_gpu world_size expression",
                        ));
                    };
                    out.push(CoreStmt::Inst {
                        site_id,
                        inst: CoreInst::AuxTableLoad {
                            table_id: target_buf_id,
                            index: peer_rank.duplicate(),
                            len: ws_e,
                        },
                    });
                    let is_cross_rank = self.rank_expr.as_ref().is_none_or(|r| &peer_rank != r);
                    let Some(Operand::Reg(dst)) = inst.operands.first() else {
                        return Err(LowerError::memory(
                            line,
                            "peer table load requires a scalar 64-bit destination register",
                        ));
                    };
                    env.regs.insert(
                        dst.clone(),
                        SymVal::GlobalPtr {
                            buf_id: target_buf_id,
                            byte_offset: Some(expr_const(0)),
                            row_col: None,
                            nd_coords: None,
                            addr_width: AddrWidth::U64Offset,
                            slot_expr: None,
                            rank_coord: Some(peer_rank),
                            is_multicast: false,
                            is_cross_rank,
                        },
                    );
                    return Ok(());
                }
                Some(SymVal::SyncMailboxPeerTablePtr {
                    channel_id,
                    byte_offset,
                }) => {
                    if width_bytes != 8 {
                        return Err(LowerError::sync(
                            line,
                            format!(
                                "sync mailbox peer table load must be 64-bit, got {width_bytes} bytes"
                            ),
                        ));
                    }
                    let Some(peer_rank) = expr_div_exact(&byte_offset, 8) else {
                        return Err(LowerError::sync(
                            line,
                            "sync mailbox peer table offset must be an 8-byte multiple",
                        ));
                    };
                    let Some(ws_e) = self.world_size_expr.as_ref().map(LinearExpr::duplicate)
                    else {
                        return Err(LowerError::sync(
                            line,
                            "sync mailbox peer table load requires multi_gpu world_size expression",
                        ));
                    };
                    out.push(CoreStmt::Inst {
                        site_id,
                        inst: CoreInst::AuxTableLoad {
                            table_id: 0x8000_0000 | channel_id,
                            index: peer_rank.duplicate(),
                            len: ws_e,
                        },
                    });
                    let Some(Operand::Reg(dst)) = inst.operands.first() else {
                        return Err(LowerError::sync(
                            line,
                            "sync mailbox peer table load requires a scalar destination register",
                        ));
                    };
                    env.regs.insert(
                        dst.clone(),
                        SymVal::SyncMailboxPeerPtr {
                            channel_id,
                            peer_rank,
                            byte_offset: expr_const(0),
                        },
                    );
                    return Ok(());
                }
                Some(SymVal::SyncEpochPtr {
                    channel_id,
                    byte_offset,
                }) => {
                    if width_bytes != 4 {
                        return Err(LowerError::sync(
                            line,
                            format!("step epoch load must be 32-bit, got {width_bytes} bytes"),
                        ));
                    }
                    let Some(cta_coord) = expr_div_exact(&byte_offset, 4) else {
                        return Err(LowerError::sync(
                            line,
                            "step epoch pointer offset must be a 4-byte multiple",
                        ));
                    };
                    let Some(max_ctas) = self
                        .launch
                        .multi_gpu
                        .as_ref()
                        .and_then(|mg| mg.sync_channels.values().nth(channel_id as usize))
                        .map(|c| c.max_ctas)
                    else {
                        return Err(LowerError::sync(
                            line,
                            format!("unknown sync channel id {channel_id} on step epoch load"),
                        ));
                    };
                    out.push(CoreStmt::Inst {
                        site_id,
                        inst: CoreInst::AuxTableLoad {
                            table_id: 0x8000_0000 | channel_id,
                            index: cta_coord.duplicate(),
                            len: expr_const(i64::from(max_ctas)),
                        },
                    });
                    let Some(Operand::Reg(dst)) = inst.operands.first() else {
                        return Err(LowerError::sync(
                            line,
                            "step epoch load requires a scalar destination register",
                        ));
                    };
                    env.regs.insert(
                        dst.clone(),
                        SymVal::EpochVal {
                            channel_id,
                            cta_coord,
                            delta: 0,
                            factor: 1,
                        },
                    );
                    return Ok(());
                }
                Some(
                    SymVal::SyncMailboxLocalPtr { .. }
                    | SymVal::SyncMulticastCounterPtr { .. }
                    | SymVal::SyncMailboxPeerPtr { .. },
                ) => {
                    return Err(LowerError::sync(
                        line,
                        "bare load from cross-rank sync channel outside a verified flag spin-wait loop is forbidden",
                    ));
                }
                Some(SymVal::GlobalPtr {
                    is_multicast: true, ..
                }) => {
                    return Err(LowerError::contract(
                        line,
                        "unicast ld.global cannot target a multicast buffer view; use multimem.ld_reduce",
                    ));
                }
                _ => {}
            }
            let has_evict_policy =
                inst.modifiers.iter().any(|m| m.contains("L2::cache_hint"))
                    || inst.operands.iter().skip(2).any(|o| {
                        matches!(self.eval_operand(o, env), SymVal::CachePolicyEvictFirst)
                    });
            let cache_hint = if has_evict_policy {
                CacheHint::L2EvictFirst
            } else if inst.modifiers.iter().any(|m| m.contains("L2::256B")) {
                CacheHint::L2Prefetch256B
            } else if inst.has_modifier("cs") || inst.has_modifier("lu") {
                CacheHint::NoAllocate
            } else {
                CacheHint::None
            };
            let is_cross_rank = matches!(
                addr_sym.as_ref(),
                Some(SymVal::GlobalPtr {
                    is_cross_rank: true,
                    ..
                })
            );
            let linear_elem_offset = self.extract_linear_elem_offset(addr_sym.as_ref());
            let addr_scope = sym_scope_opt(addr_sym.as_ref());
            let addr_is_resolved_ptr = matches!(
                addr_sym.as_ref(),
                Some(SymVal::GlobalPtr {
                    byte_offset,
                    row_col,
                    nd_coords,
                    ..
                }) if byte_offset.is_some() || row_col.is_some() || nd_coords.is_some()
            );
            let (buf_id, row, col, coords, width_elems, addr_width, _) =
                self.decompose_global_ptr(addr_sym, width_bytes);
            let core_coords: Vec<LinearExpr> =
                coords.iter().rev().map(LinearExpr::duplicate).collect();
            let (buf_name, buf_is_in, buf_elem_bytes, buf_int_range) = self
                .buffers_by_id
                .get(&buf_id)
                .map(|m| {
                    (
                        m.name.clone(),
                        m.access == BufferAccess::In,
                        m.elem_bytes,
                        m.int_value_range,
                    )
                })
                .unwrap_or_else(|| (String::new(), false, 0, None));
            let origin_coords: Vec<LinearExpr> = coords.iter().map(LinearExpr::duplicate).collect();
            self.sites.global_sites.insert(
                site_id,
                GlobalSiteMeta {
                    buf_id,
                    buf_name,
                    row: row.duplicate(),
                    col: col.duplicate(),
                    coords,
                    linear_elem_offset,
                    width_elems,
                    width_bytes,
                    guards: self.path_guards.iter().map(LinearCmp::duplicate).collect(),
                    is_store: false,
                    is_multimem_reduce: false,
                    broadcast_rank_axis: false,
                },
            );
            let load_coord = row.duplicate();
            out.push(CoreStmt::Inst {
                site_id,
                inst: CoreInst::GlobalLoad {
                    buf_id,
                    coords: core_coords,
                    width_elems,
                    addr_width,
                    cache_hint,
                    is_multimem_reduce: false,
                    is_cross_rank,
                },
            });
            let scope = if matches!(addr_scope, VarScope::WorldUniform | VarScope::CtaUniform) {
                addr_scope
            } else {
                VarScope::ThreadLocal
            };
            if let Some(dst_op) = inst.operands.first() {
                match dst_op {
                    Operand::Reg(dst) => {
                        let sym_var = if is_integer_ptx_inst(inst) {
                            let mut min_v = if is_unsigned_ptx_inst(inst) {
                                Some(0)
                            } else {
                                None
                            };
                            let mut max_v = None;
                            if buf_id != u32::MAX
                                && buf_is_in
                                && addr_is_resolved_ptr
                                && width_elems == 1
                                && width_bytes == buf_elem_bytes
                                && let Some((vr_min, vr_max)) = buf_int_range
                            {
                                min_v = Some(min_v.map_or(vr_min, |m| m.max(vr_min)));
                                max_v = Some(vr_max);
                            }
                            let vid = self.var_table.fresh(
                                "load",
                                VarUniformity::from_scope(scope),
                                min_v,
                                max_v,
                                None,
                            );
                            let signedness_ok = match self.var_table.buf_elem_invariant(buf_id) {
                                Some(BufferElemInvariant::UniqueExcept { value }) if value < 0 => {
                                    !is_unsigned_ptx_inst(inst)
                                }
                                _ => true,
                            };
                            if buf_id != u32::MAX
                                && buf_is_in
                                && addr_is_resolved_ptr
                                && width_elems == 1
                                && width_bytes == buf_elem_bytes
                                && signedness_ok
                            {
                                self.var_table.set_array_read(
                                    vid,
                                    ArrayReadOrigin {
                                        src_buf_id: buf_id,
                                        coords: origin_coords,
                                    },
                                );
                            }
                            Some(vid)
                        } else {
                            None
                        };
                        env.regs.insert(
                            dst.clone(),
                            SymVal::LoadedVal {
                                scope,
                                coord: Some(load_coord),
                                sym_var,
                            },
                        );
                    }
                    other => env.invalidate_dst(other, scope),
                }
            }
            return Ok(());
        }

        // Shared load
        let (region_id, byte_offset, inferred_swizzle, target_rank) =
            self.resolve_shared_addr_op(inst.operands.get(1), env, line)?;
        let addr_scope = crate::ptx::sym::expr_scope(&byte_offset);
        let (swizzle, swizzle_row) = match inferred_swizzle.as_ref() {
            Some(s) => (s.kind, s.row_expr.as_ref().map(LinearExpr::duplicate)),
            None => (SwizzleKind::Linear, None),
        };
        let load_coord =
            self.infer_shared_load_coord(region_id, &byte_offset, width_bytes, swizzle);
        self.sites.shared_sites.insert(
            site_id,
            SharedSiteMeta {
                region_id,
                byte_offset: byte_offset.duplicate(),
                width_bytes,
                swizzle: inferred_swizzle.as_ref().map(|s| (s.kind, 0, s.row_bytes)),
                swizzle_row: swizzle_row.as_ref().map(LinearExpr::duplicate),
                dest_rank: target_rank,
                mbar_dest_rank: None,
                is_store: false,
                is_cluster_async: false,
            },
        );
        out.push(CoreStmt::Inst {
            site_id,
            inst: CoreInst::SharedLoad {
                region_id,
                byte_offset,
                width_bytes,
                swizzle,
                swizzle_row,
            },
        });
        let scope = if matches!(addr_scope, VarScope::WorldUniform | VarScope::CtaUniform) {
            addr_scope
        } else {
            VarScope::ThreadLocal
        };
        if let Some(dst_op) = inst.operands.first() {
            match dst_op {
                Operand::Reg(dst) => {
                    env.regs.insert(
                        dst.clone(),
                        SymVal::LoadedVal {
                            scope,
                            coord: Some(load_coord),
                            sym_var: None,
                        },
                    );
                }
                other => env.invalidate_dst(other, scope),
            }
        }
        Ok(())
    }

    fn infer_shared_load_coord(
        &self,
        region_id: u32,
        byte_offset: &LinearExpr,
        width_bytes: u32,
        swizzle: SwizzleKind,
    ) -> LinearExpr {
        if swizzle != SwizzleKind::Linear || width_bytes == 0 {
            return byte_offset.duplicate();
        }
        let b_bounds = self.var_table.expr_bounds(byte_offset);
        let mut candidates = BTreeSet::new();
        for t in self.sites.tma_sites.values() {
            if t.is_store
                || t.smem_region_id != region_id
                || t.swizzle != SwizzleKind::Linear
                || t.box_dims.is_empty()
            {
                continue;
            }
            if let (Some((b_lo, b_hi)), Some((t_lo, t_hi))) =
                (b_bounds, self.var_table.expr_bounds(&t.smem_byte_offset))
                && !(b_lo < t_hi.saturating_add(i64::from(t.tile_bytes))
                    && t_lo < b_hi.saturating_add(i64::from(width_bytes)))
            {
                continue;
            }
            let rb = t.box_dims[0].saturating_mul(t.elem_bytes);
            if rb > 0 {
                candidates.insert(rb);
            }
        }
        // Producer/consumer warpgroup branches may lower the consumer arm before the producer arm
        // populates `self.sites.tma_sites`; fall back strictly to linear input TMA descriptors
        // pre-scanned as targeting this exact shared-memory `region_id`.
        if candidates.is_empty()
            && let Some(rbs) = self.tma_linear_row_bytes_by_region.get(&region_id)
        {
            candidates.extend(rbs.iter().copied());
        }
        if candidates.len() == 1
            && let Some(&rb_u32) = candidates.iter().next()
        {
            let rb = i64::from(rb_u32);
            if rb >= i64::from(width_bytes) {
                let (row_q, rem) = split_by_constant_stride(byte_offset, rb);
                let rem_warp_uniform = rem.terms.iter().all(|tm| {
                    matches!(
                        tm.scope,
                        VarScope::WorldUniform
                            | VarScope::CtaUniform
                            | VarScope::WarpgroupUniform
                            | VarScope::WarpUniform
                    )
                });
                if rem_warp_uniform
                    && self
                        .var_table
                        .expr_bounds(&rem)
                        .is_some_and(|(lo, hi)| lo >= 0 && hi + i64::from(width_bytes) <= rb)
                {
                    return row_q;
                }
            }
        } else if candidates.is_empty() && width_bytes > 1 {
            return expr_div_exact(byte_offset, i64::from(width_bytes))
                .unwrap_or_else(|| byte_offset.duplicate());
        }
        byte_offset.duplicate()
    }

    pub(super) fn lower_store(
        &mut self,
        inst: &PtxInst,
        env: &SymEnv,
        out: &mut Vec<CoreStmt>,
    ) -> Result<(), LowerError> {
        let site_id = inst.site_id;
        let line = inst.line;
        let mut is_global = inst.has_modifier("global");
        let is_cluster_async =
            inst.has_modifier("async") && inst.modifiers.iter().any(|m| m == "shared::cluster");
        let is_shared = inst
            .modifiers
            .iter()
            .any(|m| m == "shared" || m.starts_with("shared::"));

        if inst.has_modifier("local") || inst.has_modifier("const") || inst.has_modifier("param") {
            return Err(LowerError::contract(
                line,
                format!(
                    "memory space in store `{}` is outside canonical sm_120 PTX subset",
                    inst.full_mnemonic()
                ),
            ));
        }
        if !is_global && !is_shared {
            match inst.operands.first().map(|o| self.eval_operand(o, env)) {
                Some(
                    SymVal::GlobalPtr { .. }
                    | SymVal::PeerTablePtr { .. }
                    | SymVal::SyncEpochPtr { .. }
                    | SymVal::SyncMailboxPeerTablePtr { .. }
                    | SymVal::SyncMailboxPeerPtr { .. }
                    | SymVal::SyncMailboxLocalPtr { .. }
                    | SymVal::SyncMulticastCounterPtr { .. },
                ) => is_global = true,
                Some(SymVal::SharedPtr { .. }) => {}
                _ => {
                    out.push(CoreStmt::Inst {
                        site_id,
                        inst: CoreInst::ForbiddenGenericPointer,
                    });
                    return Ok(());
                }
            }
        }

        let width_bytes = ptx_load_store_bytes(inst).ok_or_else(|| {
            LowerError::contract(
                line,
                format!(
                    "cannot decode store byte width for `{}`",
                    inst.full_mnemonic()
                ),
            )
        })?;

        if is_cluster_async {
            let (region_id, byte_offset, inferred_swizzle, dest_rank) =
                self.resolve_shared_addr_op(inst.operands.first(), env, line)?;
            let (mb_region, mb_off, _, mbar_dest_rank) =
                self.resolve_shared_addr_op(inst.operands.last(), env, line)?;
            if dest_rank != mbar_dest_rank {
                return Err(LowerError::sync(
                    line,
                    "st.async.shared::cluster payload and mbarrier target CTA ranks disagree",
                ));
            }
            let mb_id = self.alloc_mbarrier_id(mb_region, &mb_off, line)?;
            let (swizzle, swizzle_row) = match inferred_swizzle.as_ref() {
                Some(s) => (s.kind, s.row_expr.as_ref().map(LinearExpr::duplicate)),
                None => (SwizzleKind::Linear, None),
            };
            let dest_rank_core = dest_rank.as_ref().map(LinearExpr::duplicate);
            self.sites.shared_sites.insert(
                site_id,
                SharedSiteMeta {
                    region_id,
                    byte_offset: byte_offset.duplicate(),
                    width_bytes,
                    swizzle: inferred_swizzle.as_ref().map(|s| (s.kind, 0, s.row_bytes)),
                    swizzle_row: swizzle_row.as_ref().map(LinearExpr::duplicate),
                    dest_rank,
                    mbar_dest_rank,
                    is_store: true,
                    is_cluster_async: true,
                },
            );
            out.push(CoreStmt::Inst {
                site_id,
                inst: CoreInst::ClusterStoreAsync {
                    region_id,
                    mb_id,
                    byte_offset,
                    width_bytes,
                    swizzle,
                    swizzle_row,
                    dest_rank: dest_rank_core,
                },
            });
            return Ok(());
        }

        if is_global {
            let addr_sym = inst.operands.first().map(|o| self.eval_operand(o, env));
            match addr_sym {
                Some(SymVal::SyncEpochPtr {
                    channel_id,
                    byte_offset,
                }) => {
                    if width_bytes != 4 {
                        return Err(LowerError::sync(
                            line,
                            format!("step epoch commit must be 32-bit, got {width_bytes} bytes"),
                        ));
                    }
                    let Some(cta_coord) = expr_div_exact(&byte_offset, 4) else {
                        return Err(LowerError::sync(
                            line,
                            "step epoch commit offset must be a 4-byte multiple",
                        ));
                    };
                    let val_sym = inst.operands.get(1).map(|o| self.eval_operand(o, env));
                    let Some(SymVal::EpochVal {
                        channel_id: v_ch,
                        cta_coord: v_cta,
                        delta,
                        factor: 1,
                    }) = val_sym
                    else {
                        return Err(LowerError::sync(
                            line,
                            "step epoch commit must store a monotonic EpochVal derived from the same channel",
                        ));
                    };
                    if v_ch != channel_id || v_cta != cta_coord {
                        return Err(LowerError::sync(
                            line,
                            "step epoch commit channel or CTA coordinate disagrees with loaded epoch",
                        ));
                    }
                    out.push(CoreStmt::Inst {
                        site_id,
                        inst: CoreInst::StepEpochCommit {
                            channel_id,
                            cta_coord,
                            epoch_step: delta,
                        },
                    });
                    return Ok(());
                }
                Some(SymVal::SyncMailboxPeerPtr {
                    channel_id,
                    peer_rank,
                    byte_offset,
                }) => {
                    if width_bytes != 4 {
                        return Err(LowerError::sync(
                            line,
                            format!(
                                "cross-rank mailbox arrival store must be 32-bit, got {width_bytes} bytes"
                            ),
                        ));
                    }
                    let Some(elem_off) = expr_div_exact(&byte_offset, 4) else {
                        return Err(LowerError::sync(
                            line,
                            "cross-rank mailbox arrival offset must be a 4-byte multiple",
                        ));
                    };
                    let val_sym = inst.operands.get(1).map(|o| self.eval_operand(o, env));
                    let Some(SymVal::EpochVal {
                        channel_id: v_ch,
                        cta_coord,
                        delta,
                        factor: 1,
                    }) = val_sym
                    else {
                        return Err(LowerError::sync(
                            line,
                            "cross-rank mailbox arrival must store a monotonic EpochVal (e0 + step)",
                        ));
                    };
                    if v_ch != channel_id {
                        return Err(LowerError::sync(
                            line,
                            "cross-rank mailbox arrival EpochVal comes from a different sync channel",
                        ));
                    }
                    let is_unit_lane = peer_rank.constant == 0
                        && peer_rank.terms.len() == 1
                        && peer_rank.terms[0].coeff == 1
                        && matches!(peer_rank.terms[0].scope, VarScope::ThreadLocal);
                    if !is_unit_lane {
                        return Err(LowerError::sync(
                            line,
                            "warp-parallel mailbox arrival must index peers by a unit thread/lane coordinate",
                        ));
                    }
                    let expected_slot =
                        self.expected_mailbox_slot(&cta_coord, self.rank_expr.as_ref());
                    if expected_slot.as_ref() != Some(&elem_off) {
                        return Err(LowerError::sync(
                            line,
                            "cross-rank mailbox arrival must write to slot `cta_coord * W + my_rank`",
                        ));
                    }
                    let lane_var_id = Some(peer_rank.terms[0].var_id);
                    let scope = parse_mem_scope(inst, AtomicScope::Gpu);
                    let is_release = inst.has_modifier("release");
                    out.push(CoreStmt::Inst {
                        site_id,
                        inst: CoreInst::CrossRankArrive {
                            channel_id,
                            sync_kind: CrossRankSyncKind::WarpParallelMailbox,
                            cta_coord,
                            scope,
                            is_release,
                            epoch_step: delta,
                            active_lanes: self.world_size_expr.as_ref().map(LinearExpr::duplicate),
                            lane_var_id,
                        },
                    });
                    return Ok(());
                }
                Some(SymVal::GlobalPtr {
                    is_multicast: true, ..
                }) => {
                    return Err(LowerError::contract(
                        line,
                        "unicast st.global cannot target a multicast buffer view; use multimem.st",
                    ));
                }
                Some(
                    SymVal::PeerTablePtr { .. }
                    | SymVal::SyncMailboxPeerTablePtr { .. }
                    | SymVal::SyncMailboxLocalPtr { .. }
                    | SymVal::SyncMulticastCounterPtr { .. },
                ) => {
                    return Err(LowerError::memory(
                        line,
                        "illegal unicast store to peer pointer table or local sync channel buffer",
                    ));
                }
                _ => {}
            }
            if inst.modifiers.iter().any(|m| m.contains("L2::cache_hint"))
                && self.launch.cuda_minor_version < 4
            {
                return Err(LowerError::contract(
                    line,
                    "st.global L2::cache_hint is unsafe before CUDA 13.4",
                ));
            }
            let is_cross_rank = matches!(
                addr_sym.as_ref(),
                Some(SymVal::GlobalPtr {
                    is_cross_rank: true,
                    ..
                })
            );
            let linear_elem_offset = self.extract_linear_elem_offset(addr_sym.as_ref());
            let (buf_id, row, col, coords, width_elems, addr_width, slot_expr) =
                self.decompose_global_ptr(addr_sym, width_bytes);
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
                    linear_elem_offset,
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
                    store_mode: GlobalStoreMode::Unicast,
                    is_cross_rank,
                },
            });
            return Ok(());
        }

        let (region_id, byte_offset, inferred_swizzle, target_rank) =
            self.resolve_shared_addr_op(inst.operands.first(), env, line)?;
        let (swizzle, swizzle_row) = match inferred_swizzle.as_ref() {
            Some(s) => (s.kind, s.row_expr.as_ref().map(LinearExpr::duplicate)),
            None => (SwizzleKind::Linear, None),
        };
        self.sites.shared_sites.insert(
            site_id,
            SharedSiteMeta {
                region_id,
                byte_offset: byte_offset.duplicate(),
                width_bytes,
                swizzle: inferred_swizzle.as_ref().map(|s| (s.kind, 0, s.row_bytes)),
                swizzle_row: swizzle_row.as_ref().map(LinearExpr::duplicate),
                dest_rank: target_rank,
                mbar_dest_rank: None,
                is_store: true,
                is_cluster_async: false,
            },
        );
        out.push(CoreStmt::Inst {
            site_id,
            inst: CoreInst::SharedStore {
                region_id,
                byte_offset,
                width_bytes,
                swizzle,
                swizzle_row,
            },
        });
        Ok(())
    }

    pub(super) fn lower_atomic(
        &mut self,
        inst: &PtxInst,
        env: &mut SymEnv,
        out: &mut Vec<CoreStmt>,
    ) -> Result<(), LowerError> {
        let site_id = inst.site_id;
        let line = inst.line;
        let is_reduction = inst.opcode == "red";

        if inst.has_modifier("cas") || inst.has_modifier("exch") {
            return Err(LowerError::contract(
                line,
                format!(
                    "non-commutative atomic `{}` (`cas`/`exch`) is forbidden in canonical PTX",
                    inst.full_mnemonic()
                ),
            ));
        }

        let atomic_op = parse_commutative_atomic_op(inst).ok_or_else(|| {
            LowerError::contract(
                line,
                format!(
                    "unsupported or missing atomic operation in `{}`",
                    inst.full_mnemonic()
                ),
            )
        })?;

        let (dtype_str, width_bytes, dtype_ok) =
            parse_atomic_dtype(inst, atomic_op).ok_or_else(|| {
                LowerError::contract(
                    line,
                    format!("unsupported atomic dtype in `{}`", inst.full_mnemonic()),
                )
            })?;

        if !dtype_ok {
            return Err(LowerError::contract(
                line,
                format!(
                    "atomic operation `{atomic_op:?}` is invalid for dtype `.{dtype_str}` in `{}`",
                    inst.full_mnemonic()
                ),
            ));
        }

        if inst.has_modifier("local") || inst.has_modifier("const") || inst.has_modifier("param") {
            return Err(LowerError::contract(
                line,
                format!(
                    "unsupported atomic address space in `{}`",
                    inst.full_mnemonic()
                ),
            ));
        }

        let (mem_idx, expected_ops) = if is_reduction {
            (0usize, 2usize)
        } else {
            (1, 3)
        };
        if inst.operands.len() != expected_ops {
            return Err(LowerError::contract(
                line,
                format!(
                    "`{}` expects {expected_ops} operands, got {}",
                    inst.full_mnemonic(),
                    inst.operands.len()
                ),
            ));
        }
        let Some(mem_op) = inst.operands.get(mem_idx) else {
            return Err(LowerError::memory(line, "atomic missing memory operand"));
        };
        if !matches!(mem_op, Operand::Mem { .. }) {
            return Err(LowerError::memory(
                line,
                format!("atomic address `{mem_op}` must be a memory operand"),
            ));
        }

        let mut is_global = inst.has_modifier("global");
        let is_shared = inst
            .modifiers
            .iter()
            .any(|m| m == "shared" || m.starts_with("shared::"));

        if !is_global && !is_shared {
            match self.eval_operand(mem_op, env) {
                SymVal::GlobalPtr { .. } => is_global = true,
                SymVal::SharedPtr { .. } => {}
                _ => {
                    out.push(CoreStmt::Inst {
                        site_id,
                        inst: CoreInst::ForbiddenGenericPointer,
                    });
                    return Ok(());
                }
            }
        }

        let explicit_scope = inst.modifiers.iter().find_map(|m| match m.as_str() {
            "sys" => Some(AtomicScope::Sys),
            "gpu" => Some(AtomicScope::Gpu),
            "cluster" => Some(AtomicScope::Cluster),
            "cta" => Some(AtomicScope::Cta),
            _ => None,
        });
        let scope = explicit_scope.unwrap_or(if is_global {
            AtomicScope::Gpu
        } else {
            AtomicScope::Cta
        });

        if is_global {
            let addr_sym = Some(self.eval_operand(mem_op, env));
            if matches!(
                addr_sym.as_ref(),
                Some(SymVal::GlobalPtr {
                    is_multicast: true,
                    ..
                })
            ) {
                return Err(LowerError::contract(
                    line,
                    "unicast atom/red cannot target a multicast buffer view; use multimem.red",
                ));
            }
            let is_cross_rank = matches!(
                addr_sym.as_ref(),
                Some(SymVal::GlobalPtr {
                    is_cross_rank: true,
                    ..
                })
            );
            let (buf_id, row, col, coords, width_elems, addr_width, slot_expr) =
                self.decompose_global_ptr(addr_sym, width_bytes);
            let core_coords: Vec<LinearExpr> =
                coords.iter().rev().map(LinearExpr::duplicate).collect();
            let buf_name = self
                .buffers_by_id
                .get(&buf_id)
                .map(|m| m.name.clone())
                .unwrap_or_default();
            self.sites.atomic_sites.insert(
                site_id,
                AtomicSiteMeta {
                    is_global: true,
                    op: atomic_op,
                    scope,
                    dtype: dtype_str.to_string(),
                    is_reduction,
                    buf_id: Some(buf_id),
                    buf_name: Some(buf_name),
                    row: Some(row.duplicate()),
                    col: Some(col.duplicate()),
                    region_id: None,
                    byte_offset: None,
                    width_bytes,
                    guards: self.path_guards.iter().map(LinearCmp::duplicate).collect(),
                },
            );
            out.push(CoreStmt::Inst {
                site_id,
                inst: CoreInst::GlobalStore {
                    buf_id,
                    coords: core_coords,
                    width_elems,
                    addr_width,
                    atomic: Some((atomic_op, scope)),
                    slot_expr,
                    store_mode: GlobalStoreMode::Unicast,
                    is_cross_rank,
                },
            });
        } else {
            let (region_id, byte_offset, _, target_rank) =
                self.resolve_shared_addr_op(Some(mem_op), env, line)?;
            if inst.modifiers.iter().any(|m| m == "shared::cluster") || target_rank.is_some() {
                return Err(LowerError::memory(
                    line,
                    "cluster-scoped shared atomics are unsupported in canonical PTX",
                ));
            }
            self.sites.atomic_sites.insert(
                site_id,
                AtomicSiteMeta {
                    is_global: false,
                    op: atomic_op,
                    scope,
                    dtype: dtype_str.to_string(),
                    is_reduction,
                    buf_id: None,
                    buf_name: None,
                    row: None,
                    col: None,
                    region_id: Some(region_id),
                    byte_offset: Some(byte_offset.duplicate()),
                    width_bytes,
                    guards: self.path_guards.iter().map(LinearCmp::duplicate).collect(),
                },
            );
            out.push(CoreStmt::Inst {
                site_id,
                inst: CoreInst::SharedAtomic {
                    region_id,
                    op: atomic_op,
                    byte_offset,
                    width_bytes,
                },
            });
        }

        if !is_reduction && let Some(dst) = inst.operands.first() {
            env.invalidate_dst(dst, VarScope::ThreadLocal);
        }
        Ok(())
    }

    pub(super) fn lower_ldmatrix(
        &mut self,
        inst: &PtxInst,
        env: &mut SymEnv,
        out: &mut Vec<CoreStmt>,
    ) -> Result<(), LowerError> {
        let site_id = inst.site_id;
        let line = inst.line;
        if !inst.has_modifier("sync") || !inst.has_modifier("aligned") {
            return Err(LowerError::sync(
                line,
                format!("non-canonical ldmatrix `{}`", inst.full_mnemonic()),
            ));
        }
        let (region_id, byte_offset, inferred_swizzle, target_rank) =
            self.resolve_shared_addr_op(inst.operands.get(1), env, line)?;

        // Derive swizzle strictly from PTX address arithmetic (NEVER default to Xor128B or trust hints).
        let (swizzle, row_bytes, swizzle_row) = if let Some(sw) = inferred_swizzle {
            (sw.kind, sw.row_bytes, sw.row_expr)
        } else if let Some(rb) = infer_linear_smem_row_bytes(&byte_offset, &self.var_table) {
            (SwizzleKind::Linear, rb, None)
        } else {
            return Err(LowerError::memory(
                line,
                "ldmatrix shared address has unproven row stride or unverified swizzle formula",
            ));
        };
        let (tile_rows, addr_lanes) = if inst.has_modifier("x4") {
            (16, 32)
        } else if inst.has_modifier("x2") {
            (16, 16)
        } else {
            (8, 8)
        };
        self.sites.shared_sites.insert(
            site_id,
            SharedSiteMeta {
                region_id,
                byte_offset: byte_offset.duplicate(),
                width_bytes: 16,
                swizzle: Some((swizzle, tile_rows, row_bytes)),
                swizzle_row: swizzle_row.as_ref().map(LinearExpr::duplicate),
                dest_rank: target_rank,
                mbar_dest_rank: None,
                is_store: false,
                is_cluster_async: false,
            },
        );

        out.push(CoreStmt::Inst {
            site_id,
            inst: CoreInst::LdMatrix {
                region_id,
                byte_offset,
                width_bytes: 16,
                membermask: 0xFFFF_FFFF,
                active_lanes_mask: env.active_lanes_mask,
                swizzle,
                swizzle_row,
                tile_rows,
                row_bytes,
                addr_lanes,
            },
        });
        if let Some(dst) = inst.operands.first() {
            env.invalidate_dst(dst, VarScope::ThreadLocal);
        }
        Ok(())
    }

    pub(super) fn lower_stmatrix(
        &mut self,
        inst: &PtxInst,
        env: &SymEnv,
        out: &mut Vec<CoreStmt>,
    ) -> Result<(), LowerError> {
        let site_id = inst.site_id;
        let line = inst.line;
        if !inst.has_modifier("sync")
            || !inst.has_modifier("aligned")
            || !inst.has_modifier("m8n8")
            || !inst.has_modifier("b16")
        {
            return Err(LowerError::sync(
                line,
                format!("non-canonical stmatrix `{}`", inst.full_mnemonic()),
            ));
        }
        let (region_id, byte_offset, inferred_swizzle, target_rank) =
            self.resolve_shared_addr_op(inst.operands.first(), env, line)?;
        let (swizzle, row_bytes, swizzle_row) = if let Some(sw) = inferred_swizzle {
            (sw.kind, sw.row_bytes, sw.row_expr)
        } else if let Some(rb) = infer_linear_smem_row_bytes(&byte_offset, &self.var_table) {
            (SwizzleKind::Linear, rb, None)
        } else {
            return Err(LowerError::memory(
                line,
                "stmatrix shared address has unproven row stride or unverified swizzle formula",
            ));
        };
        let tile_rows = if inst.has_modifier("x4") || inst.has_modifier("x2") {
            16
        } else {
            8
        };
        self.sites.shared_sites.insert(
            site_id,
            SharedSiteMeta {
                region_id,
                byte_offset: byte_offset.duplicate(),
                width_bytes: 16,
                swizzle: Some((swizzle, tile_rows, row_bytes)),
                swizzle_row: swizzle_row.as_ref().map(LinearExpr::duplicate),
                dest_rank: target_rank,
                mbar_dest_rank: None,
                is_store: true,
                is_cluster_async: false,
            },
        );
        out.push(CoreStmt::Inst {
            site_id,
            inst: CoreInst::StMatrix {
                region_id,
                byte_offset,
                width_bytes: 16,
                membermask: 0xFFFF_FFFF,
                active_lanes_mask: env.active_lanes_mask,
                swizzle,
                swizzle_row,
                tile_rows,
                row_bytes,
            },
        });
        Ok(())
    }

    pub(super) fn lower_wgmma(
        &mut self,
        inst: &PtxInst,
        env: &mut SymEnv,
        out: &mut Vec<CoreStmt>,
    ) -> Result<(), LowerError> {
        let site_id = inst.site_id;
        let line = inst.line;
        if !matches!(self.launch.target_sm.as_str(), "sm_90" | "sm_90a") {
            return Err(LowerError::contract(
                line,
                format!(
                    "wgmma requires Hopper target sm_90 or sm_90a, got `{}`",
                    self.launch.target_sm
                ),
            ));
        }
        if !inst.has_modifier("sync") || !inst.has_modifier("aligned") {
            return Err(LowerError::sync(
                line,
                format!("non-canonical wgmma `{}`", inst.full_mnemonic()),
            ));
        }
        if inst.has_modifier("fence") {
            out.push(CoreStmt::Inst {
                site_id,
                inst: CoreInst::WgmmaFence,
            });
            return Ok(());
        }
        if inst.has_modifier("commit_group") {
            out.push(CoreStmt::Inst {
                site_id,
                inst: CoreInst::WgmmaCommitGroup,
            });
            return Ok(());
        }
        if inst.has_modifier("wait_group") {
            let max_pending = self.extract_last_u32_imm(inst, env).ok_or_else(|| {
                LowerError::sync(
                    line,
                    "wgmma.wait_group requires a constant pending-group count",
                )
            })?;
            out.push(CoreStmt::Inst {
                site_id,
                inst: CoreInst::WgmmaWaitGroup { max_pending },
            });
            return Ok(());
        }
        let desc =
            WgmmaDescriptor::parse(inst).map_err(|message| LowerError::contract(line, message))?;
        if self.spec.numerics.min_acc_dtype == SpecDType::F32 && desc.d_dtype != DType::F32 {
            return Err(LowerError::numerics(
                line,
                format!(
                    "wgmma accumulator dtype `{:?}` is narrower than OpSpec.numerics.min_acc_dtype (f32)",
                    desc.d_dtype
                ),
            ));
        }
        let is_fp8 = matches!(desc.kind.input, WgmmaInputKind::Fp8 { .. });
        let parse_flag_imm = |op_idx: usize| -> Result<bool, LowerError> {
            let Some(op) = inst.operands.get(op_idx) else {
                return Ok(false);
            };
            let v = self
                .sym_as_linear(&self.eval_operand(op, env))
                .and_then(|(e, _)| expr_as_const(&e))
                .ok_or_else(|| {
                    LowerError::contract(line, "wgmma transpose operand must be constant 0 or 1")
                })?;
            match v {
                0 => Ok(false),
                1 => Ok(true),
                _ => Err(LowerError::contract(
                    line,
                    format!("wgmma transpose operand `{v}` must be 0 or 1"),
                )),
            }
        };
        let (trans_a, trans_b) = if is_fp8 {
            if inst.operands.len() > 6 {
                return Err(LowerError::contract(
                    line,
                    "FP8 wgmma does not accept transpose operands (must be K-major)",
                ));
            }
            (false, false)
        } else if desc.a_in_regs {
            (false, parse_flag_imm(6)?)
        } else {
            (parse_flag_imm(6)?, parse_flag_imm(7)?)
        };

        let compute_wgmma_span = |byte_offset: &LinearExpr,
                                  sbo_bytes: u32,
                                  swizzle: SwizzleKind,
                                  dim_mn: u32,
                                  is_mn_major: bool|
         -> Result<(LinearExpr, u32), LowerError> {
            let row_bytes = if sbo_bytes > 0 {
                if !sbo_bytes.is_multiple_of(8) {
                    return Err(LowerError::memory(
                        line,
                        format!("wgmma descriptor SBO ({sbo_bytes}) must be divisible by 8"),
                    ));
                }
                sbo_bytes / 8
            } else if dim_mn == 8 && !is_mn_major {
                32
            } else {
                return Err(LowerError::memory(
                    line,
                    "wgmma shared-memory descriptor requires non-zero SBO",
                ));
            };
            let (rows, slice_bytes) = if is_mn_major {
                (16u32, dim_mn.saturating_mul(2))
            } else {
                (dim_mn, 32u32)
            };
            if row_bytes < slice_bytes {
                return Err(LowerError::memory(
                    line,
                    format!(
                        "wgmma descriptor row stride ({row_bytes}B) is smaller than tile slice ({slice_bytes}B)"
                    ),
                ));
            }
            let var_only = LinearExpr {
                terms: byte_offset.terms.clone(),
                constant: 0,
            };
            if byte_offset.constant < 0
                || byte_offset.constant % 16 != 0
                || !self.var_table.expr_is_multiple_of(&var_only, 16)
            {
                return Err(LowerError::memory(
                    line,
                    "wgmma shared-memory descriptor base offset must be non-negative and 16-byte aligned",
                ));
            }
            let sw_period: i64 = match swizzle {
                SwizzleKind::Linear | SwizzleKind::Pad16B => 1,
                SwizzleKind::Xor32B => 32,
                SwizzleKind::Xor64B => 64,
                SwizzleKind::Xor128B => 128,
            };
            if sw_period > 1 {
                if i64::from(row_bytes) % sw_period != 0 {
                    return Err(LowerError::memory(
                        line,
                        format!(
                            "wgmma swizzled descriptor row stride ({row_bytes}B) must be a multiple of {sw_period}B"
                        ),
                    ));
                }
                let k_sub = byte_offset.constant.rem_euclid(sw_period);
                let atom_ok = if slice_bytes <= sw_period as u32 {
                    k_sub + i64::from(slice_bytes) <= sw_period
                } else {
                    k_sub == 0 && slice_bytes.is_multiple_of(sw_period as u32)
                };
                if k_sub % 16 != 0 || !atom_ok {
                    return Err(LowerError::memory(
                        line,
                        "wgmma swizzled descriptor sub-offset must be 16B-aligned without straddling a swizzle atom",
                    ));
                }
                let phys_base = expr_sub(byte_offset, &expr_const(k_sub));
                if !self.var_table.expr_is_multiple_of(&var_only, sw_period) {
                    return Err(LowerError::memory(
                        line,
                        format!(
                            "wgmma swizzled descriptor dynamic offset must be a multiple of {sw_period}B"
                        ),
                    ));
                }
                let span = (rows - 1)
                    .saturating_mul(row_bytes)
                    .saturating_add(slice_bytes.max(sw_period as u32));
                Ok((phys_base, span))
            } else {
                if slice_bytes > 16 || sbo_bytes != 128 {
                    return Err(LowerError::memory(
                        line,
                        "wgmma NoSwizzle (layout_type=0) uses 8x16B core-matrix LBO/SBO addressing incompatible with flat >=32B row-major tiles; use Xor32B, Xor64B, or Xor128B",
                    ));
                }
                let span = (rows - 1)
                    .saturating_mul(row_bytes)
                    .saturating_add(slice_bytes);
                Ok((byte_offset.duplicate(), span))
            }
        };

        let (op_a, a_region_id, a_byte_offset, a_lbo_bytes, a_sbo_bytes, a_swizzle) = if desc
            .a_in_regs
        {
            let Some(Operand::Tuple(regs)) = inst.operands.get(1) else {
                return Err(LowerError::contract(
                    line,
                    "RS wgmma expects a 4-register A operand tuple",
                ));
            };
            if regs.len() != 4 {
                return Err(LowerError::contract(
                    line,
                    format!("RS wgmma expects 4 A registers, got {}", regs.len()),
                ));
            }
            (
                WgmmaOperandA::Registers,
                None,
                None,
                0,
                0,
                SwizzleKind::Linear,
            )
        } else {
            let Some(a_op) = inst.operands.get(1) else {
                return Err(LowerError::memory(
                    line,
                    "wgmma missing A descriptor operand",
                ));
            };
            let SymVal::GmmaDesc {
                region_id,
                byte_offset,
                lbo_bytes,
                sbo_bytes,
                swizzle,
                ..
            } = self.eval_operand(a_op, env)
            else {
                return Err(LowerError::memory(
                    line,
                    format!(
                        "wgmma A operand `{a_op}` does not derive from a canonical GMMA shared descriptor"
                    ),
                ));
            };
            let (phys_off, phys_w) =
                compute_wgmma_span(&byte_offset, sbo_bytes, swizzle, 64, trans_a)?;
            (
                WgmmaOperandA::Shared {
                    region_id,
                    byte_offset: phys_off,
                    width_bytes: phys_w,
                    swizzle: SwizzleKind::Linear,
                    swizzle_row: None,
                },
                Some(region_id),
                Some(byte_offset),
                lbo_bytes,
                sbo_bytes,
                swizzle,
            )
        };

        let Some(b_op) = inst.operands.get(2) else {
            return Err(LowerError::memory(
                line,
                "wgmma missing B descriptor operand",
            ));
        };
        let SymVal::GmmaDesc {
            region_id: b_region_id,
            byte_offset: b_byte_offset,
            lbo_bytes: b_lbo_bytes,
            sbo_bytes: b_sbo_bytes,
            swizzle: b_swizzle,
            ..
        } = self.eval_operand(b_op, env)
        else {
            return Err(LowerError::memory(
                line,
                format!(
                    "wgmma B operand `{b_op}` does not derive from a canonical GMMA shared descriptor"
                ),
            ));
        };
        let (b_phys_off, b_phys_w) = compute_wgmma_span(
            &b_byte_offset,
            b_sbo_bytes,
            b_swizzle,
            desc.kind.n_dim,
            trans_b,
        )?;

        self.sites.wgmma_sites.insert(
            site_id,
            WgmmaSiteMeta {
                kind: desc.kind,
                d_dtype: desc.d_dtype,
                a_in_regs: desc.a_in_regs,
                a_region_id,
                a_byte_offset,
                a_lbo_bytes,
                a_sbo_bytes,
                a_swizzle,
                b_region_id,
                b_byte_offset,
                b_lbo_bytes,
                b_sbo_bytes,
                b_swizzle,
                trans_a,
                trans_b,
                guards: self.path_guards.iter().map(LinearCmp::duplicate).collect(),
            },
        );
        out.push(CoreStmt::Inst {
            site_id,
            inst: CoreInst::WgmmaMmaAsync {
                wgmma_kind: desc.kind,
                acc_dtype: desc.d_dtype,
                op_a,
                b_region_id,
                b_byte_offset: b_phys_off,
                b_width_bytes: b_phys_w,
                b_swizzle: SwizzleKind::Linear,
                b_swizzle_row: None,
            },
        });
        if let Some(dst) = inst.operands.first() {
            env.invalidate_dst(dst, VarScope::ThreadLocal);
        }
        Ok(())
    }

    pub(super) fn lower_mma(
        &mut self,
        inst: &PtxInst,
        env: &mut SymEnv,
        out: &mut Vec<CoreStmt>,
    ) -> Result<(), LowerError> {
        let site_id = inst.site_id;
        let line = inst.line;
        let desc =
            MmaDescriptor::parse(inst).map_err(|message| LowerError::contract(line, message))?;

        // Enforce `OpSpec.numerics.min_acc_dtype` policy against the positional D accumulator type.
        if self.spec.numerics.min_acc_dtype == SpecDType::F32 && desc.d_dtype != DType::F32 {
            return Err(LowerError::numerics(
                line,
                format!(
                    "MMA accumulator dtype `{:?}` is narrower than OpSpec.numerics.min_acc_dtype (f32)",
                    desc.d_dtype
                ),
            ));
        }

        let (sfa_row_expr, sfb_col_expr) = self.extract_mma_scale_exprs(inst, desc.kind, env);

        out.push(CoreStmt::Inst {
            site_id,
            inst: CoreInst::MmaSync {
                kind: desc.kind,
                membermask: 0xFFFF_FFFF,
                active_lanes_mask: env.active_lanes_mask,
                acc_dtype: desc.d_dtype,
                sfa_row_expr,
                sfb_col_expr,
            },
        });
        if let Some(dst) = inst.operands.first() {
            env.invalidate_dst(dst, VarScope::ThreadLocal);
        }
        Ok(())
    }

    fn extract_mma_scale_exprs(
        &mut self,
        inst: &PtxInst,
        kind: MmaKind,
        env: &SymEnv,
    ) -> (LinearExpr, LinearExpr) {
        if !matches!(kind, MmaKind::M16N8K32MxFp8 | MmaKind::M16N8K64NvFp4) {
            return (expr_const(0), expr_const(0));
        }
        // Extract load-coordinate provenance from scale registers `sfa` (op 4) and `sfb` (op 6).
        // If provenance is missing, emit an UNCONSTRAINED fresh variable (no fake `[0,15]` bounds!)
        // so dual-SMT fails closed rather than silently passing.
        let sfa_row = match inst.operands.get(4).map(|o| self.eval_operand(o, env)) {
            Some(SymVal::LoadedVal { coord: Some(c), .. }) => c,
            Some(SymVal::Linear { expr, .. }) => expr,
            _ => {
                let id =
                    self.var_table
                        .fresh("unk_sfa_row", VarUniformity::Thread, None, None, None);
                expr_var(id, VarScope::ThreadLocal)
            }
        };
        let sfb_col = match inst.operands.get(6).map(|o| self.eval_operand(o, env)) {
            Some(SymVal::LoadedVal { coord: Some(c), .. }) => c,
            Some(SymVal::Linear { expr, .. }) => expr,
            _ => {
                let id =
                    self.var_table
                        .fresh("unk_sfb_col", VarUniformity::Thread, None, None, None);
                expr_var(id, VarScope::ThreadLocal)
            }
        };
        (sfa_row, sfb_col)
    }

    pub(super) fn lower_multimem(
        &mut self,
        inst: &PtxInst,
        env: &mut SymEnv,
        out: &mut Vec<CoreStmt>,
    ) -> Result<(), LowerError> {
        let site_id = inst.site_id;
        let line = inst.line;
        if !inst.has_modifier("global") {
            return Err(LowerError::contract(
                line,
                format!(
                    "multimem instruction `{}` requires `.global` state space",
                    inst.full_mnemonic()
                ),
            ));
        }

        if inst.has_modifier("ld_reduce") {
            if !inst.has_modifier("add") {
                return Err(LowerError::contract(
                    line,
                    format!(
                        "unsupported multimem.ld_reduce op in `{}` (canonical subset supports `.add`)",
                        inst.full_mnemonic()
                    ),
                ));
            }
            let width_bytes = ptx_load_store_bytes(inst).ok_or_else(|| {
                LowerError::contract(
                    line,
                    format!("cannot decode byte width for `{}`", inst.full_mnemonic()),
                )
            })?;
            let addr_sym = inst.operands.get(1).map(|o| self.eval_operand(o, env));
            let Some(SymVal::GlobalPtr {
                buf_id,
                is_multicast,
                ..
            }) = addr_sym.as_ref()
            else {
                return Err(LowerError::memory(
                    line,
                    format!(
                        "`{}` address does not derive from a global buffer parameter",
                        inst.full_mnemonic()
                    ),
                ));
            };
            if !is_multicast && self.multicast_buf_ids.contains(buf_id) {
                return Err(LowerError::contract(
                    line,
                    "multimem.ld_reduce requires a multicast buffer view pointer, got unicast/local slice pointer",
                ));
            }
            let linear_elem_offset = self.extract_linear_elem_offset(addr_sym.as_ref());
            let (buf_id, row, col, coords, width_elems, addr_width, _) =
                self.decompose_global_ptr(addr_sym, width_bytes);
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
                    linear_elem_offset,
                    width_elems,
                    width_bytes,
                    guards: self.path_guards.iter().map(LinearCmp::duplicate).collect(),
                    is_store: false,
                    is_multimem_reduce: true,
                    broadcast_rank_axis: true,
                },
            );
            out.push(CoreStmt::Inst {
                site_id,
                inst: CoreInst::GlobalLoad {
                    buf_id,
                    coords: core_coords,
                    width_elems,
                    addr_width,
                    cache_hint: CacheHint::None,
                    is_multimem_reduce: true,
                    is_cross_rank: true,
                },
            });
            if let Some(dst_op) = inst.operands.first() {
                env.invalidate_dst(dst_op, VarScope::ThreadLocal);
            }
            return Ok(());
        }

        if inst.has_modifier("st") {
            let width_bytes = ptx_load_store_bytes(inst).ok_or_else(|| {
                LowerError::contract(
                    line,
                    format!("cannot decode byte width for `{}`", inst.full_mnemonic()),
                )
            })?;
            let addr_sym = inst.operands.first().map(|o| self.eval_operand(o, env));
            let Some(SymVal::GlobalPtr {
                buf_id,
                is_multicast,
                ..
            }) = addr_sym.as_ref()
            else {
                return Err(LowerError::memory(
                    line,
                    format!(
                        "`{}` address does not derive from a global buffer parameter",
                        inst.full_mnemonic()
                    ),
                ));
            };
            if !is_multicast && self.multicast_buf_ids.contains(buf_id) {
                return Err(LowerError::contract(
                    line,
                    "multimem.st requires a multicast buffer view pointer, got unicast/local slice pointer",
                ));
            }
            let linear_elem_offset = self.extract_linear_elem_offset(addr_sym.as_ref());
            let (buf_id, row, col, coords, width_elems, addr_width, slot_expr) =
                self.decompose_global_ptr(addr_sym, width_bytes);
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
                    linear_elem_offset,
                    width_elems,
                    width_bytes,
                    guards: self.path_guards.iter().map(LinearCmp::duplicate).collect(),
                    is_store: true,
                    is_multimem_reduce: false,
                    broadcast_rank_axis: true,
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
                    store_mode: GlobalStoreMode::Multicast,
                    is_cross_rank: true,
                },
            });
            return Ok(());
        }

        if inst.has_modifier("red") {
            let addr_sym = inst.operands.first().map(|o| self.eval_operand(o, env));
            if let Some(SymVal::SyncMulticastCounterPtr {
                channel_id,
                byte_offset,
                is_multicast,
            }) = addr_sym
            {
                if !is_multicast {
                    return Err(LowerError::contract(
                        line,
                        "multimem.red on sync counter requires the multicast view pointer, got local unicast pointer",
                    ));
                }
                if !inst.has_modifier("add")
                    || !(inst.has_modifier("u32") || inst.has_modifier("s32"))
                {
                    return Err(LowerError::sync(
                        line,
                        format!(
                            "multicast counter arrival `{}` must use `.add.u32`",
                            inst.full_mnemonic()
                        ),
                    ));
                }
                let inc_is_one = inst
                    .operands
                    .get(1)
                    .and_then(|o| self.sym_as_linear(&self.eval_operand(o, env)))
                    .and_then(|(e, _)| expr_as_const(&e))
                    == Some(1);
                if !inc_is_one {
                    return Err(LowerError::sync(
                        line,
                        "multicast counter arrival must add constant `1` per rank",
                    ));
                }
                let Some(cta_coord) = expr_div_exact(&byte_offset, 4) else {
                    return Err(LowerError::sync(
                        line,
                        "multicast counter pointer offset must be a 4-byte multiple",
                    ));
                };
                let scope = parse_mem_scope(inst, AtomicScope::Gpu);
                let is_release = inst.has_modifier("release");
                let step = {
                    let entry = self.mc_arrive_steps.entry(channel_id).or_insert(0);
                    *entry = entry.saturating_add(1);
                    *entry
                };
                out.push(CoreStmt::Inst {
                    site_id,
                    inst: CoreInst::CrossRankArrive {
                        channel_id,
                        sync_kind: CrossRankSyncKind::ElectedMulticastCounter,
                        cta_coord,
                        scope,
                        is_release,
                        epoch_step: step,
                        active_lanes: None,
                        lane_var_id: None,
                    },
                });
                return Ok(());
            }

            let atomic_op = parse_commutative_atomic_op(inst).ok_or_else(|| {
                LowerError::contract(
                    line,
                    format!(
                        "unsupported or missing multimem.red op in `{}`",
                        inst.full_mnemonic()
                    ),
                )
            })?;
            let (dtype_str, width_bytes, dtype_ok) = parse_atomic_dtype(inst, atomic_op)
                .ok_or_else(|| {
                    LowerError::contract(
                        line,
                        format!(
                            "unsupported multimem.red dtype in `{}`",
                            inst.full_mnemonic()
                        ),
                    )
                })?;
            if !dtype_ok {
                return Err(LowerError::contract(
                    line,
                    format!(
                        "multimem.red op `{atomic_op:?}` invalid for `.{dtype_str}` in `{}`",
                        inst.full_mnemonic()
                    ),
                ));
            }
            let Some(SymVal::GlobalPtr {
                buf_id,
                is_multicast,
                ..
            }) = addr_sym.as_ref()
            else {
                return Err(LowerError::memory(
                    line,
                    format!(
                        "`{}` address does not derive from a global buffer or multicast sync counter",
                        inst.full_mnemonic()
                    ),
                ));
            };
            if !is_multicast && self.multicast_buf_ids.contains(buf_id) {
                return Err(LowerError::contract(
                    line,
                    "multimem.red requires a multicast buffer view pointer",
                ));
            }
            let scope = parse_mem_scope(inst, AtomicScope::Sys);
            let (buf_id, row, col, coords, width_elems, addr_width, slot_expr) =
                self.decompose_global_ptr(addr_sym, width_bytes);
            let core_coords: Vec<LinearExpr> =
                coords.iter().rev().map(LinearExpr::duplicate).collect();
            let buf_name = self
                .buffers_by_id
                .get(&buf_id)
                .map(|m| m.name.clone())
                .unwrap_or_default();
            self.sites.atomic_sites.insert(
                site_id,
                AtomicSiteMeta {
                    is_global: true,
                    op: atomic_op,
                    scope,
                    dtype: dtype_str.to_string(),
                    is_reduction: true,
                    buf_id: Some(buf_id),
                    buf_name: Some(buf_name),
                    row: Some(row.duplicate()),
                    col: Some(col.duplicate()),
                    region_id: None,
                    byte_offset: None,
                    width_bytes,
                    guards: self.path_guards.iter().map(LinearCmp::duplicate).collect(),
                },
            );
            out.push(CoreStmt::Inst {
                site_id,
                inst: CoreInst::GlobalStore {
                    buf_id,
                    coords: core_coords,
                    width_elems,
                    addr_width,
                    atomic: Some((atomic_op, scope)),
                    slot_expr,
                    store_mode: GlobalStoreMode::Multicast,
                    is_cross_rank: true,
                },
            });
            return Ok(());
        }

        Err(LowerError::contract(
            line,
            format!(
                "unsupported multimem variant `{}` (expected ld_reduce, st, or red)",
                inst.full_mnemonic()
            ),
        ))
    }

    pub(super) fn expr_provably_nonneg(&self, e: &LinearExpr) -> bool {
        if self.var_table.expr_is_provably_nonneg(e) || self.path_guards_imply_ge_zero(e) {
            return true;
        }
        if let Some(dividend) = self.var_table.dividend_of_div_q(e) {
            return self.var_table.expr_is_provably_nonneg(dividend)
                || self.path_guards_imply_ge_zero(dividend);
        }
        false
    }

    fn path_guards_imply_ge_zero(&self, e: &LinearExpr) -> bool {
        let neg_e = expr_scale(e, -1);
        let e_plus_1 = expr_add(e, &expr_const(1));
        let neg_e_minus_1 = expr_scale(&e_plus_1, -1);
        for g in &self.path_guards {
            let gd = expr_sub(&g.lhs, &g.rhs);
            // `lhs >= rhs` <=> `gd >= 0`; `lhs <= rhs` <=> `-gd >= 0`
            if gd == *e && matches!(g.op, CmpOp::Ge) {
                return true;
            }
            if gd == neg_e && matches!(g.op, CmpOp::Le) {
                return true;
            }
            // `e > -1` <=> `e + 1 > 0`
            if gd == e_plus_1 && matches!(g.op, CmpOp::Gt) {
                return true;
            }
            if gd == neg_e_minus_1 && matches!(g.op, CmpOp::Lt) {
                return true;
            }
        }
        false
    }

    pub(super) fn expr_provably_in_half_open(&self, e: &LinearExpr, upper: i64) -> bool {
        if upper <= 0 || !self.expr_provably_nonneg(e) {
            return false;
        }
        if self.var_table.expr_max_val(e).is_some_and(|mx| mx < upper) {
            return true;
        }
        self.path_guards_imply_lt(e, &expr_const(upper))
    }

    fn path_guards_imply_lt(&self, lhs: &LinearExpr, rhs: &LinearExpr) -> bool {
        let diff = expr_sub(lhs, rhs);
        let neg_diff = expr_scale(&diff, -1);
        for g in &self.path_guards {
            let gd = expr_sub(&g.lhs, &g.rhs);
            if gd == diff && matches!(g.op, CmpOp::Lt) {
                return true;
            }
            if gd == neg_diff && matches!(g.op, CmpOp::Gt) {
                return true;
            }
            // `lhs <= rhs - 1` <=> `lhs - rhs + 1 <= 0`
            let diff_p1 = expr_add(&diff, &expr_const(1));
            let neg_diff_p1 = expr_scale(&diff_p1, -1);
            if gd == diff_p1 && matches!(g.op, CmpOp::Le) {
                return true;
            }
            if gd == neg_diff_p1 && matches!(g.op, CmpOp::Ge) {
                return true;
            }
        }
        false
    }

    pub(super) fn expected_mailbox_slot(
        &self,
        cta_coord: &LinearExpr,
        slot_rank: Option<&LinearExpr>,
    ) -> Option<LinearExpr> {
        let r = slot_rank?;
        let ws_c = self.world_size_const?;
        Some(expr_add(&expr_scale(cta_coord, i64::from(ws_c)), r))
    }

    pub(super) fn lower_mapa(
        &mut self,
        inst: &PtxInst,
        env: &mut SymEnv,
        out: &mut Vec<CoreStmt>,
    ) -> Result<(), LowerError> {
        let site_id = inst.site_id;
        let line = inst.line;
        let Some(Operand::Reg(dst)) = inst.operands.first() else {
            return Err(LowerError::memory(
                line,
                "mapa requires a destination register operand",
            ));
        };
        let Some(src_op) = inst.operands.get(1) else {
            return Err(LowerError::memory(
                line,
                "mapa missing source shared-memory pointer operand",
            ));
        };
        let Some(rank_op) = inst.operands.get(2) else {
            return Err(LowerError::memory(
                line,
                "mapa missing target cluster CTA rank operand",
            ));
        };
        let SymVal::SharedPtr {
            region_id,
            byte_offset,
            swizzle,
            ..
        } = self.eval_operand(src_op, env)
        else {
            return Err(LowerError::memory(
                line,
                format!("mapa source `{src_op}` does not derive from a declared .shared symbol"),
            ));
        };
        let Some((rank_expr, _)) = self.sym_as_linear(&self.eval_operand(rank_op, env)) else {
            return Err(LowerError::memory(
                line,
                format!("mapa target CTA rank `{rank_op}` is non-affine or opaque"),
            ));
        };
        out.push(CoreStmt::Inst {
            site_id,
            inst: CoreInst::ClusterRankCheck {
                target_rank: rank_expr.duplicate(),
            },
        });
        env.regs.insert(
            dst.clone(),
            SymVal::SharedPtr {
                region_id,
                byte_offset,
                swizzle,
                target_rank: Some(rank_expr),
            },
        );
        Ok(())
    }

    fn extract_linear_elem_offset(&self, sym: Option<&SymVal>) -> Option<LinearExpr> {
        let Some(SymVal::GlobalPtr {
            buf_id,
            byte_offset,
            row_col,
            nd_coords,
            ..
        }) = sym
        else {
            return None;
        };
        let meta = self.buffers_by_id.get(buf_id)?;
        let elem_b = i64::from(meta.elem_bytes.max(1));
        if let Some(bo) = byte_offset
            && let Some(eo) = expr_div_exact(bo, elem_b)
        {
            return Some(eo);
        }
        if let Some(cs) = nd_coords
            && cs.len() == meta.nd_dims.len()
            && !cs.is_empty()
        {
            let mut stride = 1i64;
            let mut acc = expr_const(0);
            let mut ok = true;
            for d in (0..cs.len()).rev() {
                acc = expr_add(&acc, &expr_scale(&cs[d], stride));
                if d > 0 {
                    if let Some(dim_v) = expr_as_const(&meta.nd_dims[d])
                        && let Some(next_s) = stride.checked_mul(dim_v)
                    {
                        stride = next_s;
                    } else {
                        ok = false;
                        break;
                    }
                }
            }
            if ok {
                return Some(acc);
            }
        }
        if let Some((r, c)) = row_col {
            if meta.nd_dims.len() == 1 {
                return Some(c.duplicate());
            }
            if let Some(dim_c) = meta.dim_cols_const
                && dim_c > 0
            {
                return Some(expr_add(&expr_scale(r, dim_c), c));
            }
        }
        None
    }

    #[allow(clippy::type_complexity)]
    pub(super) fn decompose_global_ptr(
        &mut self,
        sym: Option<SymVal>,
        width_bytes: u32,
    ) -> (
        u32,
        LinearExpr,
        LinearExpr,
        Vec<LinearExpr>,
        u32,
        AddrWidth,
        Option<LinearExpr>,
    ) {
        let make_unk_coords = |rank: usize, unk_e: &LinearExpr| -> Vec<LinearExpr> {
            let r = rank.max(1);
            let mut cs: Vec<LinearExpr> = (0..r - 1).map(|_| expr_const(0)).collect();
            cs.push(unk_e.duplicate());
            cs
        };
        match sym {
            Some(SymVal::GlobalPtr {
                buf_id,
                byte_offset,
                row_col,
                nd_coords,
                addr_width,
                slot_expr,
                rank_coord,
                is_multicast,
                ..
            }) => {
                let Some(meta) = self.buffers_by_id.get(&buf_id).cloned() else {
                    return (
                        buf_id,
                        expr_const(0),
                        expr_const(0),
                        vec![expr_const(0)],
                        width_bytes.max(1),
                        addr_width,
                        slot_expr,
                    );
                };
                let elem_b = meta.elem_bytes.max(1);
                let width_elems = (width_bytes / elem_b).max(1);
                let dim_c_opt = meta.dim_cols_const;
                let outer_stride = meta.outer_stride_elems;
                let is_nd_gt2 = meta.is_nd_gt2;
                let null_prot = meta.null_slot_protected;
                let rank = meta.nd_dims.len();

                // Multi-GPU symmetric rank-slice or multicast view decomposition.
                if rank_coord.is_some() || is_multicast {
                    let rc = rank_coord.unwrap_or_else(|| expr_const(0));
                    let elem_off_opt = byte_offset
                        .as_ref()
                        .and_then(|bo| expr_div_exact(bo, i64::from(elem_b)));
                    let outer_matches_world = self
                        .world_size_expr
                        .as_ref()
                        .is_some_and(|ws| meta.nd_dims.first() == Some(ws))
                        || (self.world_size_const.is_some()
                            && meta.nd_dims.first().and_then(expr_as_const)
                                == self.world_size_const.map(i64::from));

                    // Case A: explicit `[W, d_1, ...]` symmetric tensor.
                    if outer_matches_world {
                        if rank == 1 {
                            if elem_off_opt.as_ref().and_then(expr_as_const) == Some(0) {
                                let slot = if null_prot {
                                    slot_expr.or_else(|| Some(rc.duplicate()))
                                } else {
                                    None
                                };
                                return (
                                    buf_id,
                                    expr_const(0),
                                    rc.duplicate(),
                                    vec![rc],
                                    width_elems,
                                    addr_width,
                                    slot,
                                );
                            }
                        } else if rank == 2 {
                            let inner_col = elem_off_opt
                                .as_ref()
                                .map(LinearExpr::duplicate)
                                .or_else(|| {
                                    row_col.as_ref().and_then(|(r, c)| {
                                        if expr_as_const(r) == Some(0) {
                                            Some(c.duplicate())
                                        } else {
                                            None
                                        }
                                    })
                                });
                            if let Some(c) = inner_col {
                                let slot = if null_prot {
                                    slot_expr.or_else(|| Some(rc.duplicate()))
                                } else {
                                    None
                                };
                                return (
                                    buf_id,
                                    rc.duplicate(),
                                    c.duplicate(),
                                    vec![rc, c],
                                    width_elems,
                                    addr_width,
                                    slot,
                                );
                            }
                        } else if let Some(inner_cs) = self.decompose_slice_dims(
                            &meta.nd_dims[1..],
                            elem_off_opt.as_ref(),
                            row_col.as_ref(),
                            nd_coords.as_ref(),
                        ) {
                            let mut coords = Vec::with_capacity(rank);
                            coords.push(rc.duplicate());
                            coords.extend(inner_cs);
                            let c_last = coords
                                .last()
                                .map(LinearExpr::duplicate)
                                .unwrap_or_else(|| expr_const(0));
                            let slot = if null_prot {
                                slot_expr.or_else(|| Some(coords[0].duplicate()))
                            } else {
                                None
                            };
                            return (buf_id, rc, c_last, coords, width_elems, addr_width, slot);
                        }
                    }

                    // Case B: flattened `[W * C, d_1, ...]` sharded outer axis (e.g., MoE `[E, max_tokens, H]`).
                    if let (Some(ws_c), Some(total_0)) = (
                        self.world_size_const.map(i64::from),
                        meta.nd_dims.first().and_then(expr_as_const),
                    ) && ws_c >= 2
                        && total_0 > ws_c
                        && total_0 % ws_c == 0
                    {
                        let c_chunk = total_0 / ws_c;
                        let mut slice_dims = Vec::with_capacity(rank);
                        slice_dims.push(expr_const(c_chunk));
                        for d in &meta.nd_dims[1..] {
                            slice_dims.push(d.duplicate());
                        }
                        if let Some(mut slice_cs) = self.decompose_slice_dims(
                            &slice_dims,
                            elem_off_opt.as_ref(),
                            row_col.as_ref(),
                            nd_coords.as_ref(),
                        ) && !slice_cs.is_empty()
                        {
                            let local_outer = slice_cs[0].duplicate();
                            if self.expr_provably_in_half_open(&local_outer, c_chunk) {
                                let global_outer = self
                                    .var_table
                                    .try_recombine_div_mod(&rc, &local_outer, c_chunk)
                                    .unwrap_or_else(|| {
                                        expr_add(&expr_scale(&rc, c_chunk), &local_outer)
                                    });
                                slice_cs[0] = global_outer.duplicate();
                                let c_last = slice_cs
                                    .last()
                                    .map(LinearExpr::duplicate)
                                    .unwrap_or_else(|| expr_const(0));
                                let r_compat = if rank == 1 {
                                    expr_const(0)
                                } else {
                                    global_outer.duplicate()
                                };
                                let slot = if null_prot {
                                    slot_expr.or(Some(global_outer))
                                } else {
                                    None
                                };
                                return (
                                    buf_id,
                                    r_compat,
                                    c_last,
                                    slice_cs,
                                    width_elems,
                                    addr_width,
                                    slot,
                                );
                            }
                        }
                    }

                    // Fail closed for unresolved symmetric rank-slice pointers.
                    let unk = self.var_table.fresh_with_kind(
                        "unk_sym_coord",
                        crate::ptx::sym::VarKind::Unknown,
                        VarUniformity::Thread,
                        None,
                        None,
                        None,
                    );
                    let unk_e = expr_var(unk, VarScope::ThreadLocal);
                    let coords = make_unk_coords(rank, &unk_e);
                    return (
                        buf_id,
                        expr_const(0),
                        unk_e,
                        coords,
                        width_elems,
                        addr_width,
                        None,
                    );
                }
                let row_stride_bytes = dim_c_opt.unwrap_or(0).saturating_mul(i64::from(elem_b));
                let byte_offset = if rank >= 2 && row_stride_bytes > i64::from(elem_b) {
                    byte_offset.map(|bo| {
                        self.var_table
                            .expand_flattened_loop_ivs(&bo, row_stride_bytes)
                    })
                } else {
                    byte_offset
                };
                let row_col = if rank >= 2
                    && let Some(dim_c) = dim_c_opt
                    && dim_c > 1
                {
                    row_col.map(|(r, c)| {
                        let exp_c = self.var_table.expand_flattened_loop_ivs(&c, dim_c);
                        if exp_c == c {
                            (r, c)
                        } else {
                            let (dq, rem_c) = split_by_constant_stride(&exp_c, dim_c);
                            (expr_add(&r, &dq), rem_c)
                        }
                    })
                } else {
                    row_col
                };

                if let Some(cs) = nd_coords
                    && cs.len() == rank
                    && rank >= 3
                {
                    let r_compat = cs
                        .first()
                        .map(LinearExpr::duplicate)
                        .unwrap_or_else(|| expr_const(0));
                    let c_compat = cs
                        .last()
                        .map(LinearExpr::duplicate)
                        .unwrap_or_else(|| expr_const(0));
                    let slot = if null_prot {
                        slot_expr.or_else(|| cs.first().map(LinearExpr::duplicate))
                    } else {
                        None
                    };
                    return (
                        buf_id,
                        r_compat,
                        c_compat,
                        cs,
                        width_elems,
                        addr_width,
                        slot,
                    );
                }

                // Extract true outermost slot coordinate for 3D+ `null_slot_protected` buffers
                // (never conflating `hist * slot + k` with `slot`!).
                let extract_slot =
                    |elem_off: Option<&LinearExpr>, r_2d: &LinearExpr| -> Option<LinearExpr> {
                        if !null_prot {
                            return None;
                        }
                        if let Some(se) = slot_expr.as_ref() {
                            return Some(se.duplicate());
                        }
                        if is_nd_gt2 {
                            let stride = outer_stride?;
                            let eo = elem_off?;
                            let (outer_q, _) = split_by_constant_stride(eo, stride);
                            if outer_q.terms.is_empty() && outer_q.constant == 0 {
                                None
                            } else {
                                Some(outer_q)
                            }
                        } else {
                            Some(r_2d.duplicate())
                        }
                    };

                // Helper to split a linear element offset across constant inner dims for N-D `coords`,
                // invoking Euclidean `div_mod_const` only when the remainder is non-negative and not
                // already bounded below the stride `d`.
                let nd_dims_const: Vec<Option<i64>> =
                    meta.nd_dims.iter().map(expr_as_const).collect();
                let split_nd_from_elem = |vt: &mut crate::ptx::sym::VarTable,
                                          eo: &LinearExpr|
                 -> Option<Vec<LinearExpr>> {
                    if rank < 3 {
                        return None;
                    }
                    if expr_as_const(eo) == Some(0) {
                        return Some((0..rank).map(|_| expr_const(0)).collect());
                    }
                    let mut rem = eo.duplicate();
                    let mut rev = Vec::with_capacity(rank);
                    for &dim_opt in nd_dims_const[1..].iter().rev() {
                        let d = dim_opt?;
                        if d <= 0 {
                            return None;
                        }
                        let (mut q, mut r) = split_by_constant_stride(&rem, d);
                        if vt.expr_is_provably_nonneg(&r)
                            && vt.expr_max_val(&r).is_none_or(|mx| mx >= d)
                            && let Some((dq, dr)) = vt.div_mod_const(&r, d)
                        {
                            q = expr_add(&q, &dq);
                            r = dr;
                        }
                        rev.push(r);
                        rem = q;
                    }
                    rev.push(rem);
                    rev.reverse();
                    Some(rev)
                };

                // Helper to split a 2D `(row, col)` pair across constant middle dims for rank >= 3.
                let split_nd_from_row_col = |vt: &mut crate::ptx::sym::VarTable,
                                             r: &LinearExpr,
                                             c: &LinearExpr|
                 -> Option<Vec<LinearExpr>> {
                    if rank < 3 {
                        return None;
                    }
                    if expr_as_const(r) == Some(0) && expr_as_const(c) == Some(0) {
                        return Some((0..rank).map(|_| expr_const(0)).collect());
                    }
                    let mut rem = r.duplicate();
                    let mut rev = Vec::with_capacity(rank);
                    rev.push(c.duplicate());
                    for &dim_opt in nd_dims_const[1..rank - 1].iter().rev() {
                        let d = dim_opt?;
                        if d <= 0 {
                            return None;
                        }
                        let (mut q, mut rem_d) = split_by_constant_stride(&rem, d);
                        if vt.expr_is_provably_nonneg(&rem_d)
                            && vt.expr_max_val(&rem_d).is_none_or(|mx| mx >= d)
                            && let Some((dq, dr)) = vt.div_mod_const(&rem_d, d)
                        {
                            q = expr_add(&q, &dq);
                            rem_d = dr;
                        }
                        rev.push(rem_d);
                        rem = q;
                    }
                    rev.push(rem);
                    rev.reverse();
                    Some(rev)
                };

                let elem_off_opt = byte_offset
                    .as_ref()
                    .and_then(|bo| expr_div_exact(bo, i64::from(elem_b)));

                // Rank-1 buffers MUST NOT fold by `dim_cols_const` (which equals the full 1D size!).
                if rank == 1 {
                    let col_1d = if let Some((r, c)) = row_col {
                        if expr_as_const(&r) == Some(0) {
                            Some(c)
                        } else if let Some(dim_c) = dim_c_opt
                            && dim_c > 0
                        {
                            Some(expr_add(&expr_scale(&r, dim_c), &c))
                        } else {
                            elem_off_opt
                        }
                    } else {
                        elem_off_opt
                    };
                    if let Some(c) = col_1d {
                        let slot = if null_prot {
                            slot_expr.or_else(|| Some(c.duplicate()))
                        } else {
                            None
                        };
                        return (
                            buf_id,
                            expr_const(0),
                            c.duplicate(),
                            vec![c],
                            width_elems,
                            addr_width,
                            slot,
                        );
                    }
                    let unk = self.var_table.fresh_with_kind(
                        "unk_col",
                        crate::ptx::sym::VarKind::Unknown,
                        VarUniformity::Thread,
                        None,
                        None,
                        None,
                    );
                    let unk_e = expr_var(unk, VarScope::ThreadLocal);
                    return (
                        buf_id,
                        expr_const(0),
                        unk_e.duplicate(),
                        vec![unk_e],
                        width_elems,
                        addr_width,
                        None,
                    );
                }

                if let Some((r, c)) = row_col {
                    if let Some(dim_c) = dim_c_opt
                        && dim_c > 0
                        && expr_as_const(&r) == Some(0)
                    {
                        let (folded_r, folded_c) = split_by_constant_stride(&c, dim_c);
                        let slot = extract_slot(elem_off_opt.as_ref().or(Some(&c)), &folded_r);
                        let coords_opt = if rank == 2 {
                            Some(vec![folded_r.duplicate(), folded_c.duplicate()])
                        } else {
                            elem_off_opt
                                .as_ref()
                                .or(Some(&c))
                                .and_then(|eo| split_nd_from_elem(&mut self.var_table, eo))
                                .or_else(|| {
                                    split_nd_from_row_col(&mut self.var_table, &folded_r, &folded_c)
                                })
                        };
                        let coords = coords_opt.unwrap_or_else(|| {
                            let unk = self.var_table.fresh_with_kind(
                                "unk_col",
                                crate::ptx::sym::VarKind::Unknown,
                                VarUniformity::Thread,
                                None,
                                None,
                                None,
                            );
                            make_unk_coords(rank, &expr_var(unk, VarScope::ThreadLocal))
                        });
                        return (
                            buf_id,
                            folded_r,
                            folded_c,
                            coords,
                            width_elems,
                            addr_width,
                            slot,
                        );
                    }
                    let slot = extract_slot(elem_off_opt.as_ref(), &r);
                    let coords_opt = if rank == 2 {
                        Some(vec![r.duplicate(), c.duplicate()])
                    } else {
                        elem_off_opt
                            .as_ref()
                            .and_then(|eo| split_nd_from_elem(&mut self.var_table, eo))
                            .or_else(|| split_nd_from_row_col(&mut self.var_table, &r, &c))
                    };
                    let coords = coords_opt.unwrap_or_else(|| {
                        let unk = self.var_table.fresh_with_kind(
                            "unk_col",
                            crate::ptx::sym::VarKind::Unknown,
                            VarUniformity::Thread,
                            None,
                            None,
                            None,
                        );
                        make_unk_coords(rank, &expr_var(unk, VarScope::ThreadLocal))
                    });
                    return (buf_id, r, c, coords, width_elems, addr_width, slot);
                }

                if let Some(elem_off) = elem_off_opt {
                    if let Some(dim_c) = dim_c_opt
                        && dim_c > 0
                    {
                        let (r, c) = split_by_constant_stride(&elem_off, dim_c);
                        let slot = extract_slot(Some(&elem_off), &r);
                        let coords_opt = if rank == 2 {
                            Some(vec![r.duplicate(), c.duplicate()])
                        } else {
                            split_nd_from_elem(&mut self.var_table, &elem_off)
                                .or_else(|| split_nd_from_row_col(&mut self.var_table, &r, &c))
                        };
                        let coords = coords_opt.unwrap_or_else(|| {
                            let unk = self.var_table.fresh_with_kind(
                                "unk_col",
                                crate::ptx::sym::VarKind::Unknown,
                                VarUniformity::Thread,
                                None,
                                None,
                                None,
                            );
                            make_unk_coords(rank, &expr_var(unk, VarScope::ThreadLocal))
                        });
                        return (buf_id, r, c, coords, width_elems, addr_width, slot);
                    }
                    let r = expr_const(0);
                    let slot = extract_slot(Some(&elem_off), &r);
                    let coords_opt = if rank == 2 {
                        Some(vec![r.duplicate(), elem_off.duplicate()])
                    } else {
                        split_nd_from_elem(&mut self.var_table, &elem_off)
                            .or_else(|| split_nd_from_row_col(&mut self.var_table, &r, &elem_off))
                    };
                    let coords = coords_opt.unwrap_or_else(|| {
                        let unk = self.var_table.fresh_with_kind(
                            "unk_col",
                            crate::ptx::sym::VarKind::Unknown,
                            VarUniformity::Thread,
                            None,
                            None,
                            None,
                        );
                        make_unk_coords(rank, &expr_var(unk, VarScope::ThreadLocal))
                    });
                    return (buf_id, r, elem_off, coords, width_elems, addr_width, slot);
                }

                // Unresolved offset: fail closed via unconstrained fresh col variable (and `None` slot).
                let unk = self.var_table.fresh_with_kind(
                    "unk_col",
                    crate::ptx::sym::VarKind::Unknown,
                    VarUniformity::Thread,
                    None,
                    None,
                    None,
                );
                let unk_e = expr_var(unk, VarScope::ThreadLocal);
                let coords = make_unk_coords(rank, &unk_e);
                (
                    buf_id,
                    expr_const(0),
                    unk_e,
                    coords,
                    width_elems,
                    addr_width,
                    None,
                )
            }
            _ => (
                u32::MAX,
                expr_const(0),
                expr_const(0),
                vec![expr_const(0)],
                width_bytes.max(1),
                AddrWidth::U64Offset,
                None,
            ),
        }
    }

    fn decompose_slice_dims(
        &mut self,
        slice_dims: &[LinearExpr],
        elem_off_opt: Option<&LinearExpr>,
        row_col: Option<&(LinearExpr, LinearExpr)>,
        nd_coords: Option<&Vec<LinearExpr>>,
    ) -> Option<Vec<LinearExpr>> {
        let srank = slice_dims.len();
        if srank == 0 {
            return None;
        }
        if let Some(cs) = nd_coords
            && cs.len() == srank
        {
            return Some(cs.iter().map(LinearExpr::duplicate).collect());
        }
        if srank == 1 {
            if let Some(eo) = elem_off_opt {
                return Some(vec![eo.duplicate()]);
            }
            if let Some((r, c)) = row_col
                && expr_as_const(r) == Some(0)
            {
                return Some(vec![c.duplicate()]);
            }
            return None;
        }
        if let Some((r, c)) = row_col {
            if srank == 2 {
                if let Some(dim_c) = expr_as_const(&slice_dims[1])
                    && dim_c > 0
                    && expr_as_const(r) == Some(0)
                {
                    let (fr, fc) = split_by_constant_stride(c, dim_c);
                    return Some(vec![fr, fc]);
                }
                return Some(vec![r.duplicate(), c.duplicate()]);
            }
            let mut rem = r.duplicate();
            let mut rev = Vec::with_capacity(srank);
            rev.push(c.duplicate());
            let mut ok = true;
            for dim_e in slice_dims[1..srank - 1].iter().rev() {
                let Some(d) = expr_as_const(dim_e).filter(|&v| v > 0) else {
                    ok = false;
                    break;
                };
                let (mut q, mut rem_d) = split_by_constant_stride(&rem, d);
                if self.var_table.expr_is_provably_nonneg(&rem_d)
                    && self.var_table.expr_max_val(&rem_d).is_none_or(|mx| mx >= d)
                    && let Some((dq, dr)) = self.var_table.div_mod_const(&rem_d, d)
                {
                    q = expr_add(&q, &dq);
                    rem_d = dr;
                }
                rev.push(rem_d);
                rem = q;
            }
            if ok {
                rev.push(rem);
                rev.reverse();
                return Some(rev);
            }
        }
        let eo = elem_off_opt?;
        if expr_as_const(eo) == Some(0) {
            return Some((0..srank).map(|_| expr_const(0)).collect());
        }
        let mut rem = eo.duplicate();
        let mut rev = Vec::with_capacity(srank);
        for dim_e in slice_dims[1..].iter().rev() {
            let d = expr_as_const(dim_e).filter(|&v| v > 0)?;
            let (mut q, mut r) = split_by_constant_stride(&rem, d);
            if self.var_table.expr_is_provably_nonneg(&r)
                && self.var_table.expr_max_val(&r).is_none_or(|mx| mx >= d)
                && let Some((dq, dr)) = self.var_table.div_mod_const(&r, d)
            {
                q = expr_add(&q, &dq);
                r = dr;
            }
            rev.push(r);
            rem = q;
        }
        rev.push(rem);
        rev.reverse();
        Some(rev)
    }

    pub(super) fn resolve_shared_addr_op(
        &self,
        op: Option<&Operand>,
        env: &SymEnv,
        line: u32,
    ) -> Result<(u32, LinearExpr, Option<InferredSwizzle>, Option<LinearExpr>), LowerError> {
        let Some(op) = op else {
            return Err(LowerError::memory(
                line,
                "missing shared-memory address operand",
            ));
        };
        match self.eval_operand(op, env) {
            SymVal::SharedPtr {
                region_id,
                byte_offset,
                swizzle,
                target_rank,
            } => Ok((region_id, byte_offset, swizzle, target_rank)),
            _ => Err(LowerError::memory(
                line,
                format!(
                    "shared-memory operand `{op}` does not derive from a declared `.shared` symbol"
                ),
            )),
        }
    }
}

pub(super) fn parse_mem_scope(inst: &PtxInst, default_scope: AtomicScope) -> AtomicScope {
    inst.modifiers
        .iter()
        .find_map(|m| match m.as_str() {
            "sys" => Some(AtomicScope::Sys),
            "gpu" => Some(AtomicScope::Gpu),
            "cluster" => Some(AtomicScope::Cluster),
            "cta" => Some(AtomicScope::Cta),
            _ => None,
        })
        .unwrap_or(default_scope)
}
