//! Structured CFG symbolic lifting over the single-source `SiteLoweringTable`,
//! slice-aware cooperative shared memory, TMA G2S/S2G staging, warp butterfly / tree
//! reductions, cluster DSMEM routing, and `AtomicAdd` recording.

use super::algebra::{
    AlgExpr, CmpKey, LinKey, ReduceAlg, UnOp, cmp_implies_other, decompose_2d_elem_offset,
    div_linkey_exact, expr_equal_approx, mk_add, mk_div, mk_ex2, mk_max, mk_min, mk_mul, mk_neg,
    mk_sub,
};
use super::mma::{
    LdmatrixSource, MmaTileA, eval_ldmatrix, eval_mma, spec_buf_dtype,
    try_lift_cp_async_mma_tile_a, try_lift_st_shared_v4_mma_tile_a,
};
use crate::ptx::VarTable;
use crate::ptx::ast::{Operand, PtxInst};
use crate::ptx::cfg::{CanonicalLoopShape, Cfg, Terminator, inst_at};
use crate::ptx::lower::{LoopHeaderMeta, LoweredKernel, TmaSiteMeta};
use crate::ptx::sym::expr_as_const;
use crate::spec::OpSpec;
use std::collections::{BTreeMap, BTreeSet};
use verikernel_core::ir::{AtomicOp, CmpOp, SwizzleKind};

/// Byte span `[start, end)` within a shared-memory region (`None` = whole region).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct SmemSpan {
    range: Option<(i64, i64)>,
}

impl SmemSpan {
    fn whole() -> Self {
        Self { range: None }
    }

    fn bytes(start: i64, len: i64) -> Self {
        Self {
            range: Some((start, start.saturating_add(len.max(1)))),
        }
    }

    fn overlaps(&self, other: &Self) -> bool {
        match (self.range, other.range) {
            (Some((a0, a1)), Some((b0, b1))) => a0 < b1 && b0 < a1,
            _ => true,
        }
    }

    fn union_with(&self, other: &Self) -> Self {
        match (self.range, other.range) {
            (Some((a0, a1)), Some((b0, b1))) => Self {
                range: Some((a0.min(b0), a1.max(b1))),
            },
            _ => Self::whole(),
        }
    }
}

/// Slice-scoped shared-memory content entry (allows disjoint slices inside `.extern .shared` arenas).
#[derive(Clone, Debug, PartialEq, Eq)]
struct SmemSliceEntry {
    span: SmemSpan,
    content: SmemRegionContent,
}

/// Region-level cooperative shared-memory content representation (zero scalar-aliasing).
#[derive(Clone, Debug, PartialEq, Eq)]
enum SmemRegionContent {
    /// Small constant byte-offset map (e.g. `ElectOne` `st.async.v4.f32 [buf]`).
    ConstSlots {
        elem_bytes: i64,
        slots: BTreeMap<i64, AlgExpr>,
        synced: bool,
    },
    /// Thread-indexed 1D array: `region[stride * writer_var + base] = expr(writer_var)`.
    /// When `valid_lt == Some(n)`, only indices `0 <= idx < n` hold `expr` (e.g. tree reduction slice).
    ThreadArray1D {
        writer_var: u32,
        stride_bytes: i64,
        base_bytes: i64,
        expr: AlgExpr,
        valid_lt: Option<i64>,
        synced: bool,
    },
    /// Multi-variable affine shared-memory write (e.g. 2D CTA tile staged for `TmaStore`).
    ThreadArrayND {
        byte_offset: LinKey,
        width_bytes: u32,
        swizzle: SwizzleKind,
        expr: AlgExpr,
        synced: bool,
    },
    /// Cross-CTA DSMEM slot map written via `mapa.shared::cluster` + `st.async.weak.shared::cluster`.
    /// Each CTA `rank_var` sends `expr(rank_var)` to CTA `dest_rank(rank_var)` at byte offset
    /// `stride_bytes * rank_var + base_bytes`.
    ClusterSlotMap {
        rank_var: u32,
        dest_rank: LinKey,
        stride_bytes: i64,
        base_bytes: i64,
        expr: AlgExpr,
        synced: bool,
    },
    /// Coordinate-exact 16x16 BF16/FP16 A-operand tile staged for `ldmatrix`.
    MmaTileA(MmaTileA),
    /// Tile staged into CTA shared memory by `cp.async.bulk.tensor` or linear `cp.async.bulk`.
    TmaTile {
        buf: String,
        coords: Vec<LinKey>,
        linear_row_col: Option<(LinKey, LinKey)>,
        box_dims: Vec<u32>,
        elem_bytes: u32,
        tile_bytes: u32,
        smem_base: LinKey,
        swizzle: SwizzleKind,
        synced: bool,
    },
    Opaque(String),
}

impl SmemRegionContent {
    fn mark_synced(&mut self) {
        match self {
            Self::ConstSlots { synced, .. }
            | Self::ThreadArray1D { synced, .. }
            | Self::ThreadArrayND { synced, .. }
            | Self::ClusterSlotMap { synced, .. }
            | Self::TmaTile { synced, .. } => *synced = true,
            Self::MmaTileA(tile) => tile.synced = true,
            Self::Opaque(_) => {}
        }
    }

    fn is_elect_one_producer(&self) -> bool {
        matches!(
            self,
            Self::ConstSlots { .. } | Self::ClusterSlotMap { .. } | Self::TmaTile { .. }
        )
    }
}

#[derive(Clone, Debug)]
struct RegState {
    expr: AlgExpr,
    /// When set, this register holds the result of `shfl.sync.bfly` with XOR distance `d`.
    shfl_bfly_xor: Option<u32>,
    /// When set, this register holds a peer shared-memory value shifted by `+stride` along `var`,
    /// optionally valid ONLY under predicate label `guard_pred` (e.g. `"!%p1"`).
    peer_shift: Option<(u32, i64, Option<String>)>,
}

impl RegState {
    fn from_expr(expr: AlgExpr) -> Self {
        Self {
            expr,
            shfl_bfly_xor: None,
            peer_shift: None,
        }
    }

    fn opaque(reason: impl Into<String>) -> Self {
        Self::from_expr(AlgExpr::Opaque(reason.into()))
    }
}

#[derive(Clone, Debug, Default)]
pub(super) struct LiftState {
    regs: BTreeMap<String, RegState>,
    smem: BTreeMap<u32, Vec<SmemSliceEntry>>,
    /// True after `fence.proxy.async.shared::cta` and cleared on any generic/shared write or atomic.
    async_proxy_clean: bool,
    /// Predicates proven true or false on the current CFG path (`"%p1" -> true/false`).
    known_preds: BTreeMap<String, bool>,
    /// Linear comparisons known to hold on the current CFG path (for sound `Select` & slice checks).
    known_cmps: Vec<CmpKey>,
    /// Path-scoped `CmpKey` defining each predicate register (`"%p1" -> CmpKey`).
    pred_cmps: BTreeMap<String, CmpKey>,
}

fn align_span_for_swizzle(lo: i64, hi_end: i64, swizzle: SwizzleKind) -> (i64, i64) {
    let gran = match swizzle {
        SwizzleKind::Linear | SwizzleKind::Pad16B => return (lo, hi_end),
        SwizzleKind::Xor32B => 32i64,
        SwizzleKind::Xor64B => 64i64,
        SwizzleKind::Xor128B => 128i64,
    };
    let aligned_lo = lo.div_euclid(gran).saturating_mul(gran);
    let aligned_hi = hi_end
        .saturating_add(gran - 1)
        .div_euclid(gran)
        .saturating_mul(gran);
    (aligned_lo, aligned_hi.max(aligned_lo.saturating_add(gran)))
}

/// Computes a conservative byte span `[lo, hi)` for an affine shared-memory offset expression.
/// Falls back to `SmemSpan::whole()` when any referenced variable lacks finite bounds.
fn compute_affine_span(
    off: &LinKey,
    width_bytes: u32,
    vars: &VarTable,
    swizzle: SwizzleKind,
) -> SmemSpan {
    let mut lo = off.constant;
    let mut hi = off.constant;
    for &(vid, coeff) in &off.terms {
        let Some(info) = vars.get(vid) else {
            return SmemSpan::whole();
        };
        let (Some(vmin), Some(vmax)) = (info.min_val, info.max_val) else {
            return SmemSpan::whole();
        };
        let (Some(t0), Some(t1)) = (coeff.checked_mul(vmin), coeff.checked_mul(vmax)) else {
            return SmemSpan::whole();
        };
        let (t_lo, t_hi) = if t0 <= t1 { (t0, t1) } else { (t1, t0) };
        let (Some(nlo), Some(nhi)) = (lo.checked_add(t_lo), hi.checked_add(t_hi)) else {
            return SmemSpan::whole();
        };
        lo = nlo;
        hi = nhi;
    }
    let hi_end = hi.saturating_add(i64::from(width_bytes.max(1)));
    let (alo, ahi) = align_span_for_swizzle(lo, hi_end, swizzle);
    SmemSpan {
        range: Some((alo, ahi)),
    }
}

impl LiftState {
    fn write_smem_slice(&mut self, region_id: u32, span: SmemSpan, content: SmemRegionContent) {
        let entries = self.smem.entry(region_id).or_default();
        entries.retain(|e| !e.span.overlaps(&span));
        entries.push(SmemSliceEntry { span, content });
    }

    fn write_smem_const_slot(
        &mut self,
        region_id: u32,
        byte_offset: i64,
        elem_bytes: i64,
        expr: AlgExpr,
        synced: bool,
    ) {
        let slot_span = SmemSpan::bytes(byte_offset, elem_bytes);
        let entries = self.smem.entry(region_id).or_default();
        let has_conflicting_non_const = entries.iter().any(|e| {
            e.span.overlaps(&slot_span)
                && !matches!(e.content, SmemRegionContent::ConstSlots { .. })
        });
        if has_conflicting_non_const {
            entries.retain(|e| !e.span.overlaps(&slot_span));
        }
        if let Some(existing) = entries.iter_mut().find(|e| {
            matches!(
                &e.content,
                SmemRegionContent::ConstSlots {
                    elem_bytes: eb, ..
                } if *eb == elem_bytes
            )
        }) {
            if let SmemRegionContent::ConstSlots {
                slots,
                synced: existing_synced,
                ..
            } = &mut existing.content
            {
                slots.insert(byte_offset, expr);
                *existing_synced = synced;
                existing.span = existing.span.union_with(&slot_span);
            }
            return;
        }
        entries.retain(|e| !e.span.overlaps(&slot_span));
        let mut slots = BTreeMap::new();
        slots.insert(byte_offset, expr);
        entries.push(SmemSliceEntry {
            span: slot_span,
            content: SmemRegionContent::ConstSlots {
                elem_bytes,
                slots,
                synced,
            },
        });
    }

    fn mark_all_smem_synced(&mut self) {
        for entries in self.smem.values_mut() {
            for e in entries.iter_mut() {
                e.content.mark_synced();
            }
        }
    }

    fn find_smem_slice(&self, region_id: u32, read_span: SmemSpan) -> Option<&SmemSliceEntry> {
        let entries = self.smem.get(&region_id)?;
        let mut matched: Option<&SmemSliceEntry> = None;
        for e in entries {
            if e.span.overlaps(&read_span) {
                if matched.is_some() {
                    return None;
                }
                matched = Some(e);
            }
        }
        matched
    }

    fn tightest_upper_bound(&self, var_id: u32) -> Option<i64> {
        self.known_cmps
            .iter()
            .filter_map(|c| c.strict_upper_bound(var_id))
            .min()
    }

    fn proven_var_const(&self, var_id: u32) -> Option<i64> {
        let target = LinKey::var(var_id);
        for c in &self.known_cmps {
            if c.op == CmpOp::Eq {
                if c.lhs == target
                    && let Some(v) = c.rhs.as_const()
                {
                    return Some(v);
                }
                if c.rhs == target
                    && let Some(v) = c.lhs.as_const()
                {
                    return Some(v);
                }
            }
        }
        None
    }

    fn eval_pred_label(&self, label: &str) -> Option<bool> {
        let (neg, base) = match label.strip_prefix('!') {
            Some(b) => (true, b),
            None => (false, label),
        };
        self.known_preds
            .get(base)
            .map(|&v| if neg { !v } else { v })
    }

    fn simplify_expr(&self, e: &AlgExpr) -> AlgExpr {
        match e {
            AlgExpr::Select { pred, t_val, f_val } => {
                if let Some(truth) = self.eval_pred_label(pred) {
                    return if truth {
                        self.simplify_expr(t_val)
                    } else {
                        self.simplify_expr(f_val)
                    };
                }
                AlgExpr::Select {
                    pred: pred.clone(),
                    t_val: Box::new(self.simplify_expr(t_val)),
                    f_val: Box::new(self.simplify_expr(f_val)),
                }
            }
            AlgExpr::Unary(op, a) => AlgExpr::Unary(*op, Box::new(self.simplify_expr(a))),
            AlgExpr::Binary(op, a, b) => AlgExpr::Binary(
                *op,
                Box::new(self.simplify_expr(a)),
                Box::new(self.simplify_expr(b)),
            ),
            AlgExpr::PartialReduce {
                kind,
                base,
                reduced_var,
                covered_mask,
            } => AlgExpr::PartialReduce {
                kind: *kind,
                base: Box::new(self.simplify_expr(base)),
                reduced_var: *reduced_var,
                covered_mask: *covered_mask,
            },
            AlgExpr::Pack2 { lo, hi } => AlgExpr::Pack2 {
                lo: Box::new(self.simplify_expr(lo)),
                hi: Box::new(self.simplify_expr(hi)),
            },
            AlgExpr::AtomicAdd {
                buf,
                row,
                col,
                val,
                width_bytes,
            } => AlgExpr::AtomicAdd {
                buf: buf.clone(),
                row: row.clone(),
                col: col.clone(),
                val: Box::new(self.simplify_expr(val)),
                width_bytes: *width_bytes,
            },
            other => other.clone(),
        }
    }

    fn cta_const_eqs(&self, vars: &VarTable) -> Vec<(u32, i64)> {
        let mut out = Vec::new();
        for c in &self.known_cmps {
            if c.op != CmpOp::Eq {
                continue;
            }
            let pair = if c.lhs.terms.len() == 1
                && c.lhs.terms[0].1 == 1
                && c.lhs.constant == 0
                && let Some(val) = c.rhs.as_const()
            {
                Some((c.lhs.terms[0].0, val))
            } else if c.rhs.terms.len() == 1
                && c.rhs.terms[0].1 == 1
                && c.rhs.constant == 0
                && let Some(val) = c.lhs.as_const()
            {
                Some((c.rhs.terms[0].0, val))
            } else {
                None
            };
            if let Some((vid, val)) = pair
                && vars
                    .get(vid)
                    .is_some_and(|vi| vi.name == "cluster_ctarank" || vi.name.starts_with("ctaid."))
            {
                out.push((vid, val));
            }
        }
        out
    }

    fn simplify_linkey_with_cta_eqs(&self, k: &LinKey, vars: &VarTable) -> LinKey {
        let mut out = k.clone();
        for (vid, val) in self.cta_const_eqs(vars) {
            out = out.subst_var(vid, &LinKey::const_val(val));
        }
        out
    }

    fn simplify_with_cta_eqs(&self, e: &AlgExpr, vars: &VarTable) -> AlgExpr {
        let mut out = self.simplify_expr(e);
        for (vid, val) in self.cta_const_eqs(vars) {
            out = out.subst_coord_var(vid, &LinKey::const_val(val));
        }
        out
    }
}

#[derive(Clone, Debug)]
pub(super) struct RecordedStore {
    pub(super) line: u32,
    pub(super) dst_row: LinKey,
    pub(super) dst_col: LinKey,
    pub(super) expr: AlgExpr,
}

pub(super) struct LiftCtx<'a> {
    pub(super) lowered: &'a LoweredKernel,
    pub(super) spec: &'a OpSpec,
    pub(super) stores: BTreeMap<String, Vec<RecordedStore>>,
    /// Maps integer `Load` destination variable IDs to their exact source buffer name for Gather.
    pub(super) int_load_bufs: BTreeMap<u32, String>,
    pub(super) budget_exhausted: bool,
}

/// Lifts the full CFG starting at block `0`, populating `ctx.stores`.
pub(super) fn lift_cfg_region(cfg: &Cfg, state: &mut LiftState, ctx: &mut LiftCtx<'_>) {
    if !cfg.blocks.is_empty() {
        let _ = walk_region(cfg, 0, None, &BTreeSet::new(), state, ctx, 0);
    }
}

fn walk_region(
    cfg: &Cfg,
    start: usize,
    stop_bb: Option<usize>,
    active_loops: &BTreeSet<usize>,
    state: &mut LiftState,
    ctx: &mut LiftCtx<'_>,
    depth: usize,
) -> bool {
    if depth > 64 {
        ctx.budget_exhausted = true;
        return false;
    }
    let mut cur = start;
    let mut steps = 0usize;
    while Some(cur) != stop_bb {
        steps += 1;
        if steps > cfg.blocks.len().saturating_mul(4).saturating_add(16) {
            ctx.budget_exhausted = true;
            return false;
        }

        if cfg.loops.contains_key(&cur) && !active_loops.contains(&cur) {
            if let Some(CanonicalLoopShape::MbarrierSpin {
                setup_stmts,
                exit_bb,
                ..
            }) = cfg.loop_shapes.get(&cur)
            {
                for &stmt_idx in setup_stmts {
                    if let Some(inst) = inst_at(&ctx.lowered.entry, stmt_idx) {
                        eval_inst(inst, state, ctx, false);
                    }
                }
                state.mark_all_smem_synced();
                cur = *exit_bb;
                continue;
            }
            let Some(exit_bb) = lift_canonical_loop(cfg, cur, active_loops, state, ctx, depth)
            else {
                ctx.budget_exhausted = true;
                return false;
            };
            cur = exit_bb;
            continue;
        }

        let bb = &cfg.blocks[cur];
        for inst in bb.insts(&ctx.lowered.entry) {
            eval_inst(inst, state, ctx, true);
        }

        match &bb.term {
            Terminator::Fallthrough(next) | Terminator::Goto(next) => {
                if cfg.back_edges.contains(&(cur, *next)) {
                    return true;
                }
                cur = *next;
            }
            Terminator::CondBranch {
                guard,
                target,
                fallthrough,
                ..
            } => {
                if target == fallthrough {
                    cur = *target;
                    continue;
                }
                let join = cfg.immediate_postdom(cur).or(stop_bb);
                let mut s_then = state.clone();
                let mut s_else = state.clone();
                record_branch_pred_facts(&mut s_then, &guard.pred_reg, !guard.negated);
                record_branch_pred_facts(&mut s_else, &guard.pred_reg, guard.negated);
                let then_live = walk_region(
                    cfg,
                    *target,
                    join,
                    active_loops,
                    &mut s_then,
                    ctx,
                    depth + 1,
                );
                let else_live = walk_region(
                    cfg,
                    *fallthrough,
                    join,
                    active_loops,
                    &mut s_else,
                    ctx,
                    depth + 1,
                );
                if ctx.budget_exhausted {
                    return false;
                }

                let pred_label = if guard.negated {
                    format!("!{}", guard.pred_reg)
                } else {
                    guard.pred_reg.clone()
                };
                match (then_live, else_live) {
                    (true, true) => {
                        *state = join_lift_states(state, &s_then, &s_else, &pred_label);
                    }
                    (true, false) => *state = s_then,
                    (false, true) => *state = s_else,
                    (false, false) => return false,
                }

                match join {
                    Some(j) => cur = j,
                    None => return false,
                }
            }
            Terminator::Ret | Terminator::Exit => return false,
        }
    }
    true
}

fn join_lift_states(pre: &LiftState, a: &LiftState, b: &LiftState, pred_label: &str) -> LiftState {
    let mut regs = BTreeMap::new();
    let mut keys = BTreeSet::new();
    keys.extend(a.regs.keys());
    keys.extend(b.regs.keys());

    for k in keys {
        match (a.regs.get(k), b.regs.get(k)) {
            (Some(va), Some(vb)) if va.expr == vb.expr => {
                regs.insert(k.clone(), va.clone());
            }
            (Some(va), Some(vb)) => {
                // Explicit `Select` preserves BOTH branches soundly (never erases `0.0` or `-Inf`).
                let neg_label = pred_label
                    .strip_prefix('!')
                    .map_or_else(|| format!("!{pred_label}"), str::to_string);
                let peer_shift = match (&va.peer_shift, &vb.peer_shift) {
                    (Some((v, d, None)), None) => Some((*v, *d, Some(pred_label.to_string()))),
                    (None, Some((v, d, None))) => Some((*v, *d, Some(neg_label))),
                    _ => None,
                };
                regs.insert(
                    k.clone(),
                    RegState {
                        expr: AlgExpr::Select {
                            pred: pred_label.to_string(),
                            t_val: Box::new(va.expr.clone()),
                            f_val: Box::new(vb.expr.clone()),
                        },
                        shfl_bfly_xor: None,
                        peer_shift,
                    },
                );
            }
            (Some(_), None) | (None, Some(_)) => {
                // Register written on only ONE branch is undefined on the sibling branch -> Opaque.
                regs.insert(
                    k.clone(),
                    RegState::opaque(format!("register `{k}` defined on only one branch")),
                );
            }
            (None, None) => {}
        }
    }

    // Shared memory (slice-aware per region, partitioned by overlap components):
    // - Disjoint slices inside an `.extern .shared` arena join independently without evicting siblings.
    // - Single-thread `ElectOne` producers (`ConstSlots`, `ClusterSlotMap`, `TmaTile`) written on one
    //   branch while the sibling branch leaves the span unwritten (or unchanged from `pre` for `TmaTile`)
    //   are preserved across the join.
    // - Tree-reduction `ThreadArray1D` slice updates narrow `valid_lt` to the writer's proven upper bound.
    // - Half-tile `MmaTileA` staging (`lane < 16` vs `lane >= 16`) merges ONLY when `(buf, m_base,
    //   k_base, dst_offset, swizzle)` are identical and the two branches populate `has_lo` and `has_hi`.
    // - Any other divergent or partial shared-memory write fails closed as `Opaque`.
    let mut smem = BTreeMap::new();
    let mut skeys = BTreeSet::new();
    skeys.extend(a.smem.keys());
    skeys.extend(b.smem.keys());
    for &rid in &skeys {
        let pre_list = pre.smem.get(&rid).map(Vec::as_slice).unwrap_or(&[]);
        let a_list = a.smem.get(&rid).map(Vec::as_slice).unwrap_or(&[]);
        let b_list = b.smem.get(&rid).map(Vec::as_slice).unwrap_or(&[]);
        let joined = join_smem_slices(rid, pre_list, a_list, b_list, a, b);
        if !joined.is_empty() {
            smem.insert(rid, joined);
        }
    }
    let mut pred_cmps = BTreeMap::new();
    for (p, ca) in &a.pred_cmps {
        if b.pred_cmps.get(p) == Some(ca) {
            pred_cmps.insert(p.clone(), ca.clone());
        }
    }
    LiftState {
        regs,
        smem,
        async_proxy_clean: a.async_proxy_clean && b.async_proxy_clean,
        known_preds: pre.known_preds.clone(),
        known_cmps: pre.known_cmps.clone(),
        pred_cmps,
    }
}

fn join_single_smem_pair(
    rid: u32,
    pre_entry: Option<&SmemSliceEntry>,
    ea: &SmemSliceEntry,
    eb: &SmemSliceEntry,
    a: &LiftState,
    b: &LiftState,
) -> SmemSliceEntry {
    let span = ea.span.union_with(&eb.span);
    let sa = &ea.content;
    let sb = &eb.content;
    let pre_content = pre_entry.map(|p| &p.content);
    let content = if sa == sb
        || (pre_content == Some(sb) && matches!(sa, SmemRegionContent::TmaTile { .. }))
    {
        sa.clone()
    } else if pre_content == Some(sa) && matches!(sb, SmemRegionContent::TmaTile { .. }) {
        sb.clone()
    } else if pre_content == Some(sb)
        && let SmemRegionContent::ThreadArray1D {
            writer_var,
            stride_bytes,
            base_bytes,
            expr,
            valid_lt,
            synced,
        } = sa
        && let Some(bound) = a.tightest_upper_bound(*writer_var)
    {
        let narrowed = Some(valid_lt.map_or(bound, |v| v.min(bound)));
        SmemRegionContent::ThreadArray1D {
            writer_var: *writer_var,
            stride_bytes: *stride_bytes,
            base_bytes: *base_bytes,
            expr: expr.clone(),
            valid_lt: narrowed,
            synced: *synced,
        }
    } else if pre_content == Some(sa)
        && let SmemRegionContent::ThreadArray1D {
            writer_var,
            stride_bytes,
            base_bytes,
            expr,
            valid_lt,
            synced,
        } = sb
        && let Some(bound) = b.tightest_upper_bound(*writer_var)
    {
        let narrowed = Some(valid_lt.map_or(bound, |v| v.min(bound)));
        SmemRegionContent::ThreadArray1D {
            writer_var: *writer_var,
            stride_bytes: *stride_bytes,
            base_bytes: *base_bytes,
            expr: expr.clone(),
            valid_lt: narrowed,
            synced: *synced,
        }
    } else if let (SmemRegionContent::MmaTileA(ta), SmemRegionContent::MmaTileA(tb)) = (sa, sb)
        && ta.buf == tb.buf
        && ta.m_base == tb.m_base
        && ta.k_base == tb.k_base
        && ta.dst_offset == tb.dst_offset
        && ta.swizzle == tb.swizzle
    {
        SmemRegionContent::MmaTileA(MmaTileA {
            buf: ta.buf.clone(),
            m_base: ta.m_base.clone(),
            k_base: ta.k_base,
            dst_offset: ta.dst_offset.clone(),
            swizzle: ta.swizzle,
            has_lo: ta.has_lo || tb.has_lo,
            has_hi: ta.has_hi || tb.has_hi,
            synced: ta.synced && tb.synced,
        })
    } else {
        SmemRegionContent::Opaque(format!("divergent smem writes on region#{rid}"))
    };
    SmemSliceEntry { span, content }
}

fn join_smem_slices(
    rid: u32,
    pre_list: &[SmemSliceEntry],
    a_list: &[SmemSliceEntry],
    b_list: &[SmemSliceEntry],
    a: &LiftState,
    b: &LiftState,
) -> Vec<SmemSliceEntry> {
    if a_list == b_list {
        return a_list.to_vec();
    }
    if a_list.len() == 1 && b_list.len() == 1 {
        let pre_match = if pre_list.len() == 1 {
            Some(&pre_list[0])
        } else {
            None
        };
        return vec![join_single_smem_pair(
            rid, pre_match, &a_list[0], &b_list[0], a, b,
        )];
    }

    let mut used_a = vec![false; a_list.len()];
    let mut used_b = vec![false; b_list.len()];
    let mut out = Vec::new();

    for i in 0..a_list.len() {
        if used_a[i] {
            continue;
        }
        let mut comp_a = vec![i];
        let mut comp_b = Vec::new();
        used_a[i] = true;
        let mut changed = true;
        while changed {
            changed = false;
            for j in 0..b_list.len() {
                if !used_b[j]
                    && comp_a
                        .iter()
                        .any(|&ai| a_list[ai].span.overlaps(&b_list[j].span))
                {
                    used_b[j] = true;
                    comp_b.push(j);
                    changed = true;
                }
            }
            for k in 0..a_list.len() {
                if !used_a[k]
                    && comp_b
                        .iter()
                        .any(|&bi| b_list[bi].span.overlaps(&a_list[k].span))
                {
                    used_a[k] = true;
                    comp_a.push(k);
                    changed = true;
                }
            }
        }
        match (comp_a.len(), comp_b.len()) {
            (1, 0) => {
                let ea = &a_list[comp_a[0]];
                let pre_overlaps = pre_list.iter().any(|p| p.span.overlaps(&ea.span));
                if !pre_overlaps && ea.content.is_elect_one_producer() {
                    out.push(ea.clone());
                } else {
                    out.push(SmemSliceEntry {
                        span: ea.span,
                        content: SmemRegionContent::Opaque(format!(
                            "partial smem write on region#{rid}"
                        )),
                    });
                }
            }
            (1, 1) => {
                let ea = &a_list[comp_a[0]];
                let eb = &b_list[comp_b[0]];
                let u = ea.span.union_with(&eb.span);
                let pre_overlaps: Vec<&SmemSliceEntry> =
                    pre_list.iter().filter(|p| p.span.overlaps(&u)).collect();
                let pre_entry = if pre_overlaps.len() == 1 {
                    Some(pre_overlaps[0])
                } else {
                    None
                };
                out.push(join_single_smem_pair(rid, pre_entry, ea, eb, a, b));
            }
            _ => {
                let mut u = a_list[comp_a[0]].span;
                for &ai in &comp_a[1..] {
                    u = u.union_with(&a_list[ai].span);
                }
                for &bi in &comp_b {
                    u = u.union_with(&b_list[bi].span);
                }
                out.push(SmemSliceEntry {
                    span: u,
                    content: SmemRegionContent::Opaque(format!(
                        "overlapping divergent smem slices on region#{rid}"
                    )),
                });
            }
        }
    }

    for j in 0..b_list.len() {
        if used_b[j] {
            continue;
        }
        let eb = &b_list[j];
        let pre_overlaps = pre_list.iter().any(|p| p.span.overlaps(&eb.span));
        if !pre_overlaps && eb.content.is_elect_one_producer() {
            out.push(eb.clone());
        } else {
            out.push(SmemSliceEntry {
                span: eb.span,
                content: SmemRegionContent::Opaque(format!("partial smem write on region#{rid}")),
            });
        }
    }

    out
}

/// Records proven boolean values for `pred_reg` AND any other predicates strictly implied by its
/// `CmpKey` (e.g., `tid == 0` implies `tid < 16`, `tid < 8` implies `tid < 16`).
fn record_branch_pred_facts(st: &mut LiftState, pred_reg: &str, truth: bool) {
    st.known_preds.insert(pred_reg.to_string(), truth);
    let Some(base_cmp) = st.pred_cmps.get(pred_reg).cloned() else {
        return;
    };
    let active_cmp = if truth { base_cmp } else { base_cmp.negated() };
    st.known_cmps.push(active_cmp.clone());

    // Propagate simple monotone single-variable upper-bound implications (`v == 0` or `v < c1` => `v < c2` / `!(v >= c2)`).
    let implied_updates: Vec<(String, bool)> = st
        .pred_cmps
        .iter()
        .filter(|(other_p, _)| other_p.as_str() != pred_reg)
        .filter_map(|(other_p, other_cmp)| {
            cmp_implies_other(&active_cmp, other_cmp).map(|imp| (other_p.clone(), imp))
        })
        .collect();
    for (other_p, implied) in implied_updates {
        st.known_preds.insert(other_p, implied);
    }
}

#[allow(clippy::too_many_arguments)]
fn walk_loop_body_once(
    cfg: &Cfg,
    header: usize,
    hdr_meta: &LoopHeaderMeta,
    inner_loops: &BTreeSet<usize>,
    state: &mut LiftState,
    ctx: &mut LiftCtx<'_>,
    depth: usize,
) {
    match cfg.loop_shapes.get(&header) {
        Some(CanonicalLoopShape::BottomTested {
            latch_cond_bb,
            header_has_exit,
            ..
        }) => {
            let start_bb = if *header_has_exit {
                for inst in cfg.blocks[header].insts(&ctx.lowered.entry) {
                    eval_inst(inst, state, ctx, false);
                }
                hdr_meta.body_entry
            } else {
                header
            };
            if start_bb != *latch_cond_bb {
                let _ = walk_region(
                    cfg,
                    start_bb,
                    Some(*latch_cond_bb),
                    inner_loops,
                    state,
                    ctx,
                    depth + 1,
                );
            }
            for inst in cfg.blocks[*latch_cond_bb].insts(&ctx.lowered.entry) {
                eval_inst(inst, state, ctx, true);
            }
        }
        _ => {
            let _ = walk_region(
                cfg,
                hdr_meta.body_entry,
                Some(header),
                inner_loops,
                state,
                ctx,
                depth + 1,
            );
        }
    }
}

fn lift_canonical_loop(
    cfg: &Cfg,
    header: usize,
    active_loops: &BTreeSet<usize>,
    state: &mut LiftState,
    ctx: &mut LiftCtx<'_>,
    depth: usize,
) -> Option<usize> {
    let hdr_meta = ctx.lowered.sites.loop_headers.get(&header)?;
    let exit_bb = hdr_meta.exit_bb;

    let mut inner_loops = active_loops.clone();
    inner_loops.insert(header);

    // Determine exact verified loop trip count / covered dimension from `LoopHeaderMeta`.
    let trip_info = extract_loop_trip_info(hdr_meta, &ctx.lowered.var_table, ctx.spec);

    let pre = state.clone();
    let mut probe_ctx = LiftCtx {
        lowered: ctx.lowered,
        spec: ctx.spec,
        stores: BTreeMap::new(),
        int_load_bufs: ctx.int_load_bufs.clone(),
        budget_exhausted: false,
    };

    // Iteration 1 and 2 over loop body (with stores captured in probe_ctx).
    let mut s1 = pre.clone();
    walk_loop_body_once(
        cfg,
        header,
        hdr_meta,
        &inner_loops,
        &mut s1,
        &mut probe_ctx,
        depth,
    );
    let mut s2 = s1.clone();
    walk_loop_body_once(
        cfg,
        header,
        hdr_meta,
        &inner_loops,
        &mut s2,
        &mut probe_ctx,
        depth,
    );
    if probe_ctx.budget_exhausted {
        ctx.budget_exhausted = true;
        return None;
    }

    let mut next_state = s1.clone();
    let mut all_regs = BTreeSet::new();
    all_regs.extend(pre.regs.keys());
    all_regs.extend(s1.regs.keys());
    all_regs.extend(s2.regs.keys());

    for reg in all_regs {
        let pv = pre.regs.get(reg);
        let (Some(r1), Some(r2)) = (s1.regs.get(reg), s2.regs.get(reg)) else {
            continue;
        };

        // Fixed-point expression (e.g., MMA `Contract` accumulating across K-tiles).
        if r1.expr == r2.expr {
            if let AlgExpr::Contract { .. } = &r1.expr {
                // Verify loop trip bound covers full K dimension when contracting in a loop.
                if trip_info.is_none() {
                    next_state.regs.insert(
                        reg.clone(),
                        RegState::opaque("unverified K-loop bound on MMA contraction"),
                    );
                    continue;
                }
            }
            next_state.regs.insert(reg.clone(), r2.clone());
            continue;
        }

        // Additive recurrence: `r2 == Add(r1, step)` — NEVER drop Opaque from `r1` or `step`.
        if let Some(step) = extract_additive_step(&r1.expr, &r2.expr)
            && r1.expr.has_opaque().is_none()
            && step.has_opaque().is_none()
            && let Some((iv_var, trip_width)) = trip_info
        {
            let folded = fold_additive_recurrence(pv.map(|v| &v.expr), &step, iv_var, trip_width);
            next_state
                .regs
                .insert(reg.clone(), RegState::from_expr(folded));
            continue;
        }

        // Max recurrence: `r2 == Max(r1, step)`.
        if let Some(step) = extract_max_step(&r1.expr, &r2.expr)
            && r1.expr.has_opaque().is_none()
            && step.has_opaque().is_none()
            && let Some((iv_var, trip_width)) = trip_info
        {
            next_state.regs.insert(
                reg.clone(),
                RegState::from_expr(AlgExpr::Reduce {
                    kind: ReduceAlg::Max,
                    base: Box::new(step),
                    reduced_var: Some(iv_var),
                    width: trip_width,
                }),
            );
            continue;
        }

        // Arbitrary unliftable loop recurrence -> fail closed as Opaque.
        next_state.regs.insert(
            reg.clone(),
            RegState::opaque(format!("unliftable loop recurrence on `{reg}`")),
        );
    }

    // If loop body itself writes global outputs, capture those stores with the converged loop state.
    if !probe_ctx.stores.is_empty() {
        let mut s_store = next_state.clone();
        walk_loop_body_once(
            cfg,
            header,
            hdr_meta,
            &inner_loops,
            &mut s_store,
            ctx,
            depth,
        );
    }

    *state = next_state;
    Some(exit_bb)
}

/// Extracts `(iv_var_id, optional_static_trip_width)` ONLY when the loop starts at `0` with
/// `step > 0` and tests `iv < limit` / `iv <= limit - 1` (or bottom-tested `iv + step < limit`,
/// verifying full range `0..limit`).
fn extract_loop_trip_info(
    hdr: &LoopHeaderMeta,
    vars: &VarTable,
    spec: &OpSpec,
) -> Option<(u32, Option<u64>)> {
    let cond = hdr.cond.as_ref()?;
    for (init_e, step, iv_id) in hdr.induction_vars.values() {
        if *step <= 0 || expr_as_const(init_e) != Some(0) {
            continue;
        }
        // Match `iv < limit` / `iv <= limit - 1` / bottom-tested `iv + step < limit`.
        let lhs_is_iv = cond.lhs.terms.len() == 1
            && cond.lhs.terms[0].var_id == *iv_id
            && cond.lhs.terms[0].coeff == 1
            && (cond.lhs.constant == 0 || cond.lhs.constant == *step);
        let rhs_adj = match cond.op {
            CmpOp::Lt => 0i64,
            CmpOp::Le => 1i64,
            _ => continue,
        };
        if lhs_is_iv {
            if let Some(c_raw) = expr_as_const(&cond.rhs) {
                let Some(c) = c_raw.checked_add(rhs_adj) else {
                    continue;
                };
                if c > 0 && c % *step == 0 {
                    return Some((*iv_id, Some(c as u64)));
                }
            }
            if cond.rhs.constant.checked_add(rhs_adj) == Some(0)
                && cond.rhs.terms.len() == 1
                && cond.rhs.terms[0].coeff == 1
                && let Some(info) = vars.get(cond.rhs.terms[0].var_id)
            {
                let static_w = spec.dims.get(&info.name).and_then(|d| d.eq);
                return Some((*iv_id, static_w));
            }
        }
    }
    None
}

fn extract_additive_step(prev: &AlgExpr, next: &AlgExpr) -> Option<AlgExpr> {
    let AlgExpr::Binary(super::algebra::BinOp::Add, lhs, rhs) = next else {
        return None;
    };
    if lhs.as_ref() == prev {
        Some((**rhs).clone())
    } else if rhs.as_ref() == prev {
        Some((**lhs).clone())
    } else {
        None
    }
}

fn extract_max_step(prev: &AlgExpr, next: &AlgExpr) -> Option<AlgExpr> {
    let AlgExpr::Binary(super::algebra::BinOp::Max, lhs, rhs) = next else {
        return None;
    };
    if lhs.as_ref() == prev {
        Some((**rhs).clone())
    } else if rhs.as_ref() == prev {
        Some((**lhs).clone())
    } else {
        None
    }
}

fn fold_additive_recurrence(
    pre: Option<&AlgExpr>,
    step: &AlgExpr,
    iv_var: u32,
    trip_width: Option<u64>,
) -> AlgExpr {
    let core = match step {
        AlgExpr::Contract { .. } => step.clone(),
        AlgExpr::Binary(super::algebra::BinOp::Mul, a, b) if a != b => AlgExpr::Contract {
            lhs: a.clone(),
            rhs: b.clone(),
        },
        _ => AlgExpr::Reduce {
            kind: ReduceAlg::Sum,
            base: Box::new(step.clone()),
            reduced_var: Some(iv_var),
            width: trip_width,
        },
    };
    match pre {
        None => core,
        Some(p) if p.as_f32() == Some(0.0) => core,
        Some(p) => mk_add(p.clone(), core),
    }
}

fn eval_operand(op: &Operand, state: &LiftState) -> RegState {
    match op {
        Operand::Reg(r) => state
            .regs
            .get(r)
            .cloned()
            .map(|mut rv| {
                rv.expr = state.simplify_expr(&rv.expr);
                if let Some((v, d, Some(ref pred))) = rv.peer_shift {
                    if state.eval_pred_label(pred) == Some(true) {
                        rv.peer_shift = Some((v, d, None));
                    } else {
                        rv.peer_shift = None;
                    }
                }
                rv
            })
            .unwrap_or_else(|| RegState::opaque(format!("uninitialized reg `{r}`"))),
        Operand::ImmF32Bits(bits) => RegState::from_expr(AlgExpr::const_f32(f32::from_bits(*bits))),
        Operand::ImmF64Bits(bits) => {
            RegState::from_expr(AlgExpr::const_f32(f64::from_bits(*bits) as f32))
        }
        Operand::ImmInt(v) => RegState::from_expr(AlgExpr::const_f32(*v as f32)),
        _ => RegState::opaque("non-scalar operand"),
    }
}

fn write_reg(dst_reg: &str, val: RegState, inst: &PtxInst, state: &mut LiftState) {
    if dst_reg == "_" {
        return;
    }
    if let Some(guard) = &inst.guard {
        let prev = state
            .regs
            .get(dst_reg)
            .map(|r| r.expr.clone())
            .unwrap_or_else(|| AlgExpr::Opaque(format!("pre-guard `{dst_reg}`")));
        let pred = if guard.negated {
            format!("!{}", guard.pred_reg)
        } else {
            guard.pred_reg.clone()
        };
        state.regs.insert(
            dst_reg.to_string(),
            RegState::from_expr(AlgExpr::Select {
                pred,
                t_val: Box::new(val.expr),
                f_val: Box::new(prev),
            }),
        );
    } else {
        state.regs.insert(dst_reg.to_string(), val);
    }
}

fn emit_recorded_store(
    buf_name: &str,
    line: u32,
    dst_row: LinKey,
    dst_col: LinKey,
    per_item_elems: i64,
    expr: AlgExpr,
    ctx: &mut LiftCtx<'_>,
) {
    if per_item_elems == 2
        && let AlgExpr::Pack2 { lo, hi } = expr
    {
        let stores = ctx.stores.entry(buf_name.to_string()).or_default();
        stores.push(RecordedStore {
            line,
            dst_row: dst_row.clone(),
            dst_col: dst_col.clone(),
            expr: *lo,
        });
        stores.push(RecordedStore {
            line,
            dst_row,
            dst_col: dst_col.add_const(1),
            expr: *hi,
        });
        return;
    }
    ctx.stores
        .entry(buf_name.to_string())
        .or_default()
        .push(RecordedStore {
            line,
            dst_row,
            dst_col,
            expr,
        });
}

fn eval_inst(inst: &PtxInst, state: &mut LiftState, ctx: &mut LiftCtx<'_>, record_stores: bool) {
    let op = inst.opcode.as_str();
    let src_line = ctx.lowered.origins.source_line(inst.site_id);
    let vars = &ctx.lowered.var_table;
    match op {
        "ld" if inst.has_modifier("param") => {
            if let (Some(Operand::Reg(dst)), Some(Operand::Mem { base, .. })) =
                (inst.operands.first(), inst.operands.get(1))
            {
                let mapped = ctx
                    .lowered
                    .sites
                    .param_to_spec
                    .get(base)
                    .map(String::as_str)
                    .unwrap_or(base.as_str());
                let val = if mapped == "zero" {
                    RegState::from_expr(AlgExpr::const_f32(0.0))
                } else {
                    RegState::from_expr(AlgExpr::Scalar(mapped.to_string()))
                };
                write_reg(dst, val, inst, state);
            }
        }
        "ld" => {
            if let Some(site) = ctx.lowered.sites.global_sites.get(&inst.site_id) {
                let base_row = LinKey::from_expr(&site.row);
                let base_col = LinKey::from_expr(&site.col);
                // Detect indirect Gather when `row` depends on a freshly loaded integer index variable.
                let gather_idx_buf = base_row
                    .terms
                    .iter()
                    .find_map(|&(vid, _)| ctx.int_load_bufs.get(&vid).cloned());

                let make_lane = |lane_col_offset: i64, lane_width_bytes: u32| -> RegState {
                    let col_k = base_col.add_const(lane_col_offset);
                    let expr = if let Some(ref idx_b) = gather_idx_buf {
                        AlgExpr::Gather {
                            table: site.buf_name.clone(),
                            indices: idx_b.clone(),
                            row: base_row.clone(),
                            col: col_k,
                        }
                    } else {
                        AlgExpr::Load {
                            buf: site.buf_name.clone(),
                            row: base_row.clone(),
                            col: col_k,
                            width_bytes: lane_width_bytes,
                        }
                    };
                    RegState::from_expr(expr)
                };

                match inst.operands.first() {
                    Some(Operand::Reg(dst)) => {
                        write_reg(dst, make_lane(0, site.width_bytes), inst, state);
                    }
                    Some(Operand::Tuple(items)) if !items.is_empty() => {
                        let n = items.len() as i64;
                        let per_item_elems = (i64::from(site.width_elems) / n).max(1);
                        let per_item_bytes = (site.width_bytes / (items.len() as u32)).max(1);
                        for (k, it) in items.iter().enumerate() {
                            if let Operand::Reg(dst) = it {
                                write_reg(
                                    dst,
                                    make_lane((k as i64) * per_item_elems, per_item_bytes),
                                    inst,
                                    state,
                                );
                            }
                        }
                    }
                    _ => {}
                }
            } else if let Some(sm) = ctx.lowered.sites.shared_sites.get(&inst.site_id) {
                let base_off = LinKey::from_expr(&sm.byte_offset);
                let read_sw = sm.swizzle.map(|(k, _, _)| k).unwrap_or(SwizzleKind::Linear);
                let read_span = compute_affine_span(&base_off, sm.width_bytes, vars, read_sw);
                let slice_content = state
                    .find_smem_slice(sm.region_id, read_span)
                    .map(|e| e.content.clone());
                match inst.operands.first() {
                    Some(Operand::Reg(dst)) => {
                        let rv = match &slice_content {
                            Some(content) => read_smem_region(
                                content,
                                &base_off,
                                read_sw,
                                sm.width_bytes,
                                state,
                                vars,
                            ),
                            None => RegState::opaque("shared load from unwritten region"),
                        };
                        write_reg(dst, rv, inst, state);
                    }
                    Some(Operand::Tuple(items)) if !items.is_empty() => {
                        let per_item_bytes = (sm.width_bytes / (items.len() as u32)).max(1);
                        for (k, it) in items.iter().enumerate() {
                            if let Operand::Reg(dst) = it {
                                let item_off =
                                    base_off.add_const((k as i64) * i64::from(per_item_bytes));
                                let rv = match &slice_content {
                                    Some(content) => read_smem_region(
                                        content,
                                        &item_off,
                                        read_sw,
                                        per_item_bytes,
                                        state,
                                        vars,
                                    ),
                                    None => RegState::opaque("shared load from unwritten region"),
                                };
                                write_reg(dst, rv, inst, state);
                            }
                        }
                    }
                    _ => {}
                }
            } else {
                let reason = if inst.has_modifier("global") {
                    "unlifted global load"
                } else if inst
                    .modifiers
                    .iter()
                    .any(|m| m == "shared" || m.starts_with("shared::"))
                {
                    "shared load from unwritten region"
                } else {
                    "unlifted load"
                };
                match inst.operands.first() {
                    Some(Operand::Reg(dst)) => {
                        write_reg(dst, RegState::opaque(reason), inst, state)
                    }
                    Some(Operand::Tuple(items)) => {
                        for it in items {
                            if let Operand::Reg(dst) = it {
                                write_reg(dst, RegState::opaque(reason), inst, state);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        "st" => {
            if let Some(site) = ctx.lowered.sites.global_sites.get(&inst.site_id) {
                if !record_stores {
                    return;
                }
                let base_row =
                    state.simplify_linkey_with_cta_eqs(&LinKey::from_expr(&site.row), vars);
                let base_col =
                    state.simplify_linkey_with_cta_eqs(&LinKey::from_expr(&site.col), vars);
                let guard_wrap = |e: AlgExpr| -> AlgExpr {
                    if let Some(g) = &inst.guard {
                        let pred = if g.negated {
                            format!("!{}", g.pred_reg)
                        } else {
                            g.pred_reg.clone()
                        };
                        AlgExpr::Select {
                            pred,
                            t_val: Box::new(e),
                            f_val: Box::new(AlgExpr::Opaque(
                                "predicated global store skipped".to_string(),
                            )),
                        }
                    } else {
                        e
                    }
                };
                match inst.operands.get(1) {
                    Some(Operand::Tuple(items)) if !items.is_empty() => {
                        let per_item_elems =
                            (i64::from(site.width_elems) / (items.len() as i64)).max(1);
                        // Check EVERY vector lane `k in 0..vec_len` distinctly.
                        for (k, it) in items.iter().enumerate() {
                            let raw =
                                state.simplify_with_cta_eqs(&eval_operand(it, state).expr, vars);
                            let e = guard_wrap(raw);
                            emit_recorded_store(
                                &site.buf_name,
                                src_line,
                                base_row.clone(),
                                base_col.add_const((k as i64) * per_item_elems),
                                per_item_elems,
                                e,
                                ctx,
                            );
                        }
                    }
                    Some(val_op) => {
                        let raw =
                            state.simplify_with_cta_eqs(&eval_operand(val_op, state).expr, vars);
                        let e = guard_wrap(raw);
                        emit_recorded_store(
                            &site.buf_name,
                            src_line,
                            base_row,
                            base_col,
                            i64::from(site.width_elems.max(1)),
                            e,
                            ctx,
                        );
                    }
                    None => {}
                }
            } else if let Some(sm) = ctx.lowered.sites.shared_sites.get(&inst.site_id) {
                state.async_proxy_clean = false;
                let off_key = LinKey::from_expr(&sm.byte_offset);
                let sm_sw = sm.swizzle.map(|(k, _, _)| k).unwrap_or(SwizzleKind::Linear);
                let span = compute_affine_span(&off_key, sm.width_bytes, vars, sm_sw);
                // Async cluster and CTA shared stores remain unsynced until barrier/mbarrier wait.
                let synced = false;
                if let Some(ref dest_rank_expr) = sm.dest_rank {
                    let dest_rank = LinKey::from_expr(dest_rank_expr);
                    let content = match inst.operands.get(1) {
                        Some(val_op) => {
                            let expr = eval_operand(val_op, state).expr;
                            if let Some(rank_var) = vars.id_of("cluster_ctarank")
                                && let Some((v, stride, base)) = off_key.single_var_affine()
                                && v == rank_var
                                && stride >= i64::from(sm.width_bytes)
                            {
                                SmemRegionContent::ClusterSlotMap {
                                    rank_var,
                                    dest_rank,
                                    stride_bytes: stride,
                                    base_bytes: base,
                                    expr,
                                    synced: false,
                                }
                            } else {
                                SmemRegionContent::Opaque(
                                    "non-canonical cluster DSMEM slot offset".to_string(),
                                )
                            }
                        }
                        None => {
                            SmemRegionContent::Opaque("missing cluster store value".to_string())
                        }
                    };
                    state.write_smem_slice(sm.region_id, span, content);
                    return;
                }
                match inst.operands.get(1) {
                    Some(Operand::Tuple(items)) if !items.is_empty() => {
                        let elem_b = i64::from(sm.width_bytes) / (items.len() as i64).max(1);
                        if let Some(base_c) = off_key.as_const() {
                            let mut slots = BTreeMap::new();
                            for (k, it) in items.iter().enumerate() {
                                slots.insert(
                                    base_c + (k as i64) * elem_b,
                                    eval_operand(it, state).expr,
                                );
                            }
                            state.write_smem_slice(
                                sm.region_id,
                                SmemSpan::bytes(base_c, i64::from(sm.width_bytes)),
                                SmemRegionContent::ConstSlots {
                                    elem_bytes: elem_b,
                                    slots,
                                    synced,
                                },
                            );
                        } else if let Some(tile) = try_lift_st_shared_v4_mma_tile_a(
                            items,
                            sm,
                            &off_key,
                            &state.pred_cmps,
                            vars,
                            |op| eval_operand(op, state).expr,
                        ) {
                            state.write_smem_slice(
                                sm.region_id,
                                span,
                                SmemRegionContent::MmaTileA(tile),
                            );
                        } else {
                            state.write_smem_slice(
                                sm.region_id,
                                span,
                                SmemRegionContent::Opaque(
                                    "uninvertible vector smem store".to_string(),
                                ),
                            );
                        }
                    }
                    Some(val_op) => {
                        let expr = eval_operand(val_op, state).expr;
                        if let Some((v, stride, base)) = off_key.single_var_affine()
                            && stride > 0
                            && sm_sw == SwizzleKind::Linear
                        {
                            state.write_smem_slice(
                                sm.region_id,
                                span,
                                SmemRegionContent::ThreadArray1D {
                                    writer_var: v,
                                    stride_bytes: stride,
                                    base_bytes: base,
                                    expr,
                                    valid_lt: None,
                                    synced,
                                },
                            );
                        } else if let Some(c) = off_key.as_const()
                            && sm_sw == SwizzleKind::Linear
                        {
                            let elem_b = i64::from(sm.width_bytes).max(1);
                            state.write_smem_const_slot(sm.region_id, c, elem_b, expr, synced);
                        } else if !off_key.terms.is_empty() {
                            state.write_smem_slice(
                                sm.region_id,
                                span,
                                SmemRegionContent::ThreadArrayND {
                                    byte_offset: off_key,
                                    width_bytes: sm.width_bytes,
                                    swizzle: sm_sw,
                                    expr,
                                    synced,
                                },
                            );
                        } else {
                            state.write_smem_slice(
                                sm.region_id,
                                span,
                                SmemRegionContent::Opaque("non-affine smem store".to_string()),
                            );
                        }
                    }
                    None => {}
                }
            }
        }
        "cp" => {
            if let Some(tma) = ctx.lowered.sites.tma_sites.get(&inst.site_id) {
                let smem_base = LinKey::from_expr(&tma.smem_byte_offset);
                let span = compute_affine_span(&smem_base, tma.tile_bytes, vars, tma.swizzle);
                if !tma.is_store {
                    let coords: Vec<LinKey> = tma.coords.iter().map(LinKey::from_expr).collect();
                    let linear_row_col = match (&tma.linear_row, &tma.linear_col) {
                        (Some(r), Some(c)) => Some((LinKey::from_expr(r), LinKey::from_expr(c))),
                        _ => None,
                    };
                    state.write_smem_slice(
                        tma.smem_region_id,
                        span,
                        SmemRegionContent::TmaTile {
                            buf: tma.buf_name.clone(),
                            coords,
                            linear_row_col,
                            box_dims: tma.box_dims.clone(),
                            elem_bytes: tma.elem_bytes,
                            tile_bytes: tma.tile_bytes,
                            smem_base,
                            swizzle: tma.swizzle,
                            synced: false,
                        },
                    );
                } else if record_stores {
                    lift_tma_store(tma, src_line, &smem_base, span, state, ctx);
                }
            } else if inst.has_modifier("async")
                && !inst.has_modifier("commit_group")
                && !inst.has_modifier("wait_group")
                && !inst.has_modifier("wait_all")
                && !inst.has_modifier("prefetch")
                && let Some(cp) = ctx.lowered.sites.cp_async_sites.get(&inst.site_id)
            {
                let off_key = LinKey::from_expr(&cp.dst_byte_offset);
                let cp_sw = cp
                    .dst_swizzle
                    .map(|(k, _)| k)
                    .unwrap_or(SwizzleKind::Linear);
                let span = compute_affine_span(&off_key, cp.dst_width_bytes, vars, cp_sw);
                if let Some(tile) =
                    try_lift_cp_async_mma_tile_a(cp, &off_key, &state.known_cmps, vars)
                {
                    state.write_smem_slice(
                        cp.dst_region_id,
                        span,
                        SmemRegionContent::MmaTileA(tile),
                    );
                } else {
                    let src_expr = AlgExpr::Load {
                        buf: cp.src_buf_name.clone(),
                        row: LinKey::from_expr(&cp.src_row),
                        col: LinKey::from_expr(&cp.src_col),
                        width_bytes: cp.dst_width_bytes,
                    };
                    if let Some((v, stride, base)) = off_key.single_var_affine()
                        && stride > 0
                    {
                        state.write_smem_slice(
                            cp.dst_region_id,
                            span,
                            SmemRegionContent::ThreadArray1D {
                                writer_var: v,
                                stride_bytes: stride,
                                base_bytes: base,
                                expr: src_expr,
                                valid_lt: None,
                                synced: false,
                            },
                        );
                    } else {
                        state.write_smem_slice(
                            cp.dst_region_id,
                            span,
                            SmemRegionContent::Opaque("unrecognized cp.async layout".to_string()),
                        );
                    }
                }
            }
        }
        "ldmatrix" => {
            let frags: Option<[AlgExpr; 4]> = if let Some(sm) =
                ctx.lowered.sites.shared_sites.get(&inst.site_id)
            {
                let read_off = LinKey::from_expr(&sm.byte_offset);
                let read_sw = sm.swizzle.map(|(k, _, _)| k).unwrap_or(SwizzleKind::Linear);
                let read_span = compute_affine_span(&read_off, sm.width_bytes, vars, read_sw);
                let source = match state
                    .find_smem_slice(sm.region_id, read_span)
                    .map(|e| &e.content)
                {
                    Some(SmemRegionContent::MmaTileA(tile)) => Some(LdmatrixSource::MmaTileA(tile)),
                    Some(SmemRegionContent::TmaTile {
                        buf,
                        coords,
                        box_dims,
                        elem_bytes,
                        smem_base,
                        swizzle,
                        synced,
                        ..
                    }) => Some(LdmatrixSource::TmaTile {
                        buf: buf.as_str(),
                        coords: coords.as_slice(),
                        box_dims: box_dims.as_slice(),
                        elem_bytes: *elem_bytes,
                        smem_base,
                        swizzle: *swizzle,
                        synced: *synced,
                    }),
                    _ => None,
                };
                source.and_then(|src| eval_ldmatrix(src, sm, &read_off, read_sw, vars))
            } else {
                None
            };
            if let Some(Operand::Tuple(items)) = inst.operands.first() {
                for (idx, it) in items.iter().enumerate() {
                    if let Operand::Reg(dst) = it {
                        let rv = match (&frags, items.len()) {
                            (Some(fs), 4) => RegState::from_expr(fs[idx].clone()),
                            _ => RegState::opaque(
                                "ldmatrix missing verified synced MmaTileA/TmaTile or swizzle/offset match",
                            ),
                        };
                        write_reg(dst, rv, inst, state);
                    }
                }
            }
        }
        "atom" | "red" => {
            let is_red = op == "red";
            let val_op = if is_red {
                inst.operands.get(1)
            } else {
                inst.operands.get(2)
            };
            if let Some(site) = ctx.lowered.sites.atomic_sites.get(&inst.site_id) {
                if site.is_global {
                    if record_stores
                        && site.op == AtomicOp::Add
                        && let (Some(buf_name), Some(row_e), Some(col_e), Some(vop)) =
                            (&site.buf_name, &site.row, &site.col, val_op)
                    {
                        let dst_row =
                            state.simplify_linkey_with_cta_eqs(&LinKey::from_expr(row_e), vars);
                        let dst_col =
                            state.simplify_linkey_with_cta_eqs(&LinKey::from_expr(col_e), vars);
                        let raw_val =
                            state.simplify_with_cta_eqs(&eval_operand(vop, state).expr, vars);
                        let atomic_expr = AlgExpr::AtomicAdd {
                            buf: buf_name.clone(),
                            row: dst_row.clone(),
                            col: dst_col.clone(),
                            val: Box::new(raw_val),
                            width_bytes: site.width_bytes,
                        };
                        let final_expr = if let Some(g) = &inst.guard {
                            let pred = if g.negated {
                                format!("!{}", g.pred_reg)
                            } else {
                                g.pred_reg.clone()
                            };
                            AlgExpr::Select {
                                pred,
                                t_val: Box::new(atomic_expr),
                                f_val: Box::new(AlgExpr::Opaque(
                                    "predicated global atomic skipped".to_string(),
                                )),
                            }
                        } else {
                            atomic_expr
                        };
                        ctx.stores
                            .entry(buf_name.clone())
                            .or_default()
                            .push(RecordedStore {
                                line: src_line,
                                dst_row,
                                dst_col,
                                expr: final_expr,
                            });
                    }
                    if !is_red && let Some(Operand::Reg(dst)) = inst.operands.first() {
                        write_reg(
                            dst,
                            RegState::opaque("concurrent global atomic return value"),
                            inst,
                            state,
                        );
                    }
                } else {
                    state.async_proxy_clean = false;
                    if let (Some(rid), Some(off_e)) = (site.region_id, &site.byte_offset) {
                        let off_k = LinKey::from_expr(off_e);
                        let span = compute_affine_span(
                            &off_k,
                            site.width_bytes,
                            vars,
                            SwizzleKind::Linear,
                        );
                        state.write_smem_slice(
                            rid,
                            span,
                            SmemRegionContent::Opaque("shared atomic update".to_string()),
                        );
                    }
                    if !is_red && let Some(Operand::Reg(dst)) = inst.operands.first() {
                        write_reg(
                            dst,
                            RegState::opaque("concurrent shared atomic return value"),
                            inst,
                            state,
                        );
                    }
                }
            } else if !is_red && let Some(Operand::Reg(dst)) = inst.operands.first() {
                write_reg(dst, RegState::opaque("unlifted atomic"), inst, state);
            }
        }
        "fence" => {
            if inst.has_modifier("proxy")
                && inst.has_modifier("async")
                && inst
                    .modifiers
                    .iter()
                    .any(|m| m == "shared::cta" || m == "shared")
            {
                state.async_proxy_clean = true;
            }
        }
        "bar" | "barrier" => {
            if !inst.has_modifier("warp") {
                state.mark_all_smem_synced();
            }
        }
        "mov" => match (inst.operands.first(), inst.operands.get(1)) {
            (Some(Operand::Reg(dst)), Some(Operand::Tuple(items))) if items.len() == 2 => {
                // PTX tuple pack order: `items[0]` is LOW half, `items[1]` is HIGH half.
                let lo = eval_operand(&items[0], state).expr;
                let hi = eval_operand(&items[1], state).expr;
                write_reg(
                    dst,
                    RegState::from_expr(AlgExpr::Pack2 {
                        lo: Box::new(lo),
                        hi: Box::new(hi),
                    }),
                    inst,
                    state,
                );
            }
            (Some(Operand::Tuple(items)), Some(src)) if items.len() == 2 => {
                let sv = eval_operand(src, state).expr;
                let (lo_e, hi_e) = match sv {
                    AlgExpr::Pack2 { lo, hi } => (*lo, *hi),
                    AlgExpr::Load {
                        buf,
                        row,
                        col,
                        width_bytes: 4,
                    } if spec_buf_dtype(&buf, ctx.spec).is_some_and(|dt| dt.elem_bytes() == 2) => (
                        AlgExpr::Load {
                            buf: buf.clone(),
                            row: row.clone(),
                            col: col.clone(),
                            width_bytes: 2,
                        },
                        AlgExpr::Load {
                            buf,
                            row,
                            col: col.add_const(1),
                            width_bytes: 2,
                        },
                    ),
                    _ => (
                        AlgExpr::Opaque("unpacked mov low lane".to_string()),
                        AlgExpr::Opaque("unpacked mov high lane".to_string()),
                    ),
                };
                if let Operand::Reg(r0) = &items[0] {
                    write_reg(r0, RegState::from_expr(lo_e), inst, state);
                }
                if let Operand::Reg(r1) = &items[1] {
                    write_reg(r1, RegState::from_expr(hi_e), inst, state);
                }
            }
            (Some(Operand::Reg(dst)), Some(src)) => {
                let rv = eval_operand(src, state);
                write_reg(dst, rv, inst, state);
            }
            _ => {}
        },
        "cvt" => {
            if inst.operands.len() >= 3
                && (inst.has_modifier("bf16x2") || inst.has_modifier("f16x2"))
                && let (Some(Operand::Reg(dst)), Some(hi_op), Some(lo_op)) = (
                    inst.operands.first(),
                    inst.operands.get(1),
                    inst.operands.get(2),
                )
            {
                // PTX ISA operand order: `cvt.rn.{bf16x2,f16x2}.f32 d, a, b` places `b` (op[2])
                // in LOW 16 bits and `a` (op[1]) in HIGH 16 bits.
                let hi_raw = eval_operand(hi_op, state).expr;
                let lo_raw = eval_operand(lo_op, state).expr;
                let (lo_e, hi_e) = if inst.has_modifier("bf16x2") {
                    (
                        AlgExpr::Unary(UnOp::CastBf16, Box::new(lo_raw)),
                        AlgExpr::Unary(UnOp::CastBf16, Box::new(hi_raw)),
                    )
                } else {
                    (lo_raw, hi_raw)
                };
                write_reg(
                    dst,
                    RegState::from_expr(AlgExpr::Pack2 {
                        lo: Box::new(lo_e),
                        hi: Box::new(hi_e),
                    }),
                    inst,
                    state,
                );
            } else if let (Some(Operand::Reg(dst)), Some(src)) =
                (inst.operands.first(), inst.operands.get(1))
            {
                let sv = eval_operand(src, state);
                // Inspect the exact destination vs source dtype tokens.
                let dtypes: Vec<&str> = inst
                    .modifiers
                    .iter()
                    .map(String::as_str)
                    .filter(|m| {
                        matches!(
                            *m,
                            "f16"
                                | "bf16"
                                | "f32"
                                | "f64"
                                | "u8"
                                | "u16"
                                | "u32"
                                | "u64"
                                | "s8"
                                | "s16"
                                | "s32"
                                | "s64"
                                | "e4m3"
                                | "e2m1"
                        )
                    })
                    .collect();
                let dst_ty = dtypes.first().copied().unwrap_or("");
                let out = if dst_ty == "bf16" {
                    RegState::from_expr(AlgExpr::Unary(UnOp::CastBf16, Box::new(sv.expr)))
                } else {
                    // Widening (`cvt.f32.bf16`, `cvt.f32.f16`, integer widening) preserves exact mathematical value.
                    sv
                };
                write_reg(dst, out, inst, state);
            }
        }
        "shfl" => {
            if let (Some(dst_op), Some(src_op)) = (inst.operands.first(), inst.operands.get(1)) {
                let mut sv = eval_operand(src_op, state);
                sv.shfl_bfly_xor = if inst.has_modifier("bfly") {
                    match inst.operands.get(2) {
                        Some(Operand::ImmInt(d)) if *d > 0 && (*d as u64).is_power_of_two() => {
                            u32::try_from(*d).ok()
                        }
                        _ => None,
                    }
                } else {
                    None
                };
                sv.peer_shift = None;
                match dst_op {
                    Operand::Reg(dst) | Operand::DualReg(dst, _) => write_reg(dst, sv, inst, state),
                    _ => {}
                }
            }
        }
        "add" => {
            if let (Some(Operand::Reg(dst)), Some(a), Some(b)) = (
                inst.operands.first(),
                inst.operands.get(1),
                inst.operands.get(2),
            ) {
                let va = eval_operand(a, state);
                let vb = eval_operand(b, state);
                let expr = try_fold_peer_reduce(&va, &vb, ReduceAlg::Sum, &ctx.lowered.var_table)
                    .unwrap_or_else(|| mk_add(va.expr, vb.expr));
                write_reg(dst, RegState::from_expr(expr), inst, state);
            }
        }
        "sub" => {
            if let (Some(Operand::Reg(dst)), Some(a), Some(b)) = (
                inst.operands.first(),
                inst.operands.get(1),
                inst.operands.get(2),
            ) {
                let va = eval_operand(a, state);
                let vb = eval_operand(b, state);
                write_reg(
                    dst,
                    RegState::from_expr(mk_sub(va.expr, vb.expr)),
                    inst,
                    state,
                );
            }
        }
        "mul" => {
            if let (Some(Operand::Reg(dst)), Some(a), Some(b)) = (
                inst.operands.first(),
                inst.operands.get(1),
                inst.operands.get(2),
            ) {
                let va = eval_operand(a, state);
                let vb = eval_operand(b, state);
                write_reg(
                    dst,
                    RegState::from_expr(mk_mul(va.expr, vb.expr)),
                    inst,
                    state,
                );
            }
        }
        "fma" | "mad" => {
            if let (Some(Operand::Reg(dst)), Some(a), Some(b), Some(c)) = (
                inst.operands.first(),
                inst.operands.get(1),
                inst.operands.get(2),
                inst.operands.get(3),
            ) {
                let va = eval_operand(a, state);
                let vb = eval_operand(b, state);
                let vc = eval_operand(c, state);
                write_reg(
                    dst,
                    RegState::from_expr(mk_add(mk_mul(va.expr, vb.expr), vc.expr)),
                    inst,
                    state,
                );
            }
        }
        "div" => {
            if let (Some(Operand::Reg(dst)), Some(a), Some(b)) = (
                inst.operands.first(),
                inst.operands.get(1),
                inst.operands.get(2),
            ) {
                let va = eval_operand(a, state);
                let vb = eval_operand(b, state);
                write_reg(
                    dst,
                    RegState::from_expr(mk_div(va.expr, vb.expr)),
                    inst,
                    state,
                );
            }
        }
        "rcp" => {
            if let (Some(Operand::Reg(dst)), Some(a)) =
                (inst.operands.first(), inst.operands.get(1))
            {
                let va = eval_operand(a, state);
                write_reg(
                    dst,
                    RegState::from_expr(AlgExpr::Unary(UnOp::Rcp, Box::new(va.expr))),
                    inst,
                    state,
                );
            }
        }
        "rsqrt" => {
            if let (Some(Operand::Reg(dst)), Some(a)) =
                (inst.operands.first(), inst.operands.get(1))
            {
                let va = eval_operand(a, state);
                write_reg(
                    dst,
                    RegState::from_expr(AlgExpr::Unary(UnOp::Rsqrt, Box::new(va.expr))),
                    inst,
                    state,
                );
            }
        }
        "ex2" => {
            if let (Some(Operand::Reg(dst)), Some(a)) =
                (inst.operands.first(), inst.operands.get(1))
            {
                let va = eval_operand(a, state);
                write_reg(dst, RegState::from_expr(mk_ex2(va.expr)), inst, state);
            }
        }
        "tanh" => {
            if let (Some(Operand::Reg(dst)), Some(a)) =
                (inst.operands.first(), inst.operands.get(1))
            {
                let va = eval_operand(a, state);
                write_reg(
                    dst,
                    RegState::from_expr(AlgExpr::Unary(UnOp::Tanh, Box::new(va.expr))),
                    inst,
                    state,
                );
            }
        }
        "neg" => {
            if let (Some(Operand::Reg(dst)), Some(a)) =
                (inst.operands.first(), inst.operands.get(1))
            {
                let va = eval_operand(a, state);
                write_reg(dst, RegState::from_expr(mk_neg(va.expr)), inst, state);
            }
        }
        "max" => {
            if let (Some(Operand::Reg(dst)), Some(a), Some(b)) = (
                inst.operands.first(),
                inst.operands.get(1),
                inst.operands.get(2),
            ) {
                let va = eval_operand(a, state);
                let vb = eval_operand(b, state);
                let expr = try_fold_peer_reduce(&va, &vb, ReduceAlg::Max, &ctx.lowered.var_table)
                    .unwrap_or_else(|| mk_max(va.expr, vb.expr));
                write_reg(dst, RegState::from_expr(expr), inst, state);
            }
        }
        "min" => {
            if let (Some(Operand::Reg(dst)), Some(a), Some(b)) = (
                inst.operands.first(),
                inst.operands.get(1),
                inst.operands.get(2),
            ) {
                let va = eval_operand(a, state);
                let vb = eval_operand(b, state);
                write_reg(
                    dst,
                    RegState::from_expr(mk_min(va.expr, vb.expr)),
                    inst,
                    state,
                );
            }
        }
        "selp" => {
            // NEVER discard `0.0` or `-Inf`: always preserve explicit `Select(pred, a, b)`.
            if let (Some(Operand::Reg(dst)), Some(a), Some(b), Some(p)) = (
                inst.operands.first(),
                inst.operands.get(1),
                inst.operands.get(2),
                inst.operands.get(3),
            ) {
                let va = eval_operand(a, state);
                let vb = eval_operand(b, state);
                let expr = if va.expr == vb.expr {
                    va.expr
                } else {
                    AlgExpr::Select {
                        pred: p.to_string(),
                        t_val: Box::new(va.expr),
                        f_val: Box::new(vb.expr),
                    }
                };
                write_reg(dst, RegState::from_expr(expr), inst, state);
            }
        }
        "mma" => {
            if let Some(Operand::Tuple(d_items)) = inst.operands.first() {
                match eval_mma(inst, vars, ctx.spec, |op| eval_operand(op, state).expr) {
                    Ok(frags) => {
                        for (it, frag) in d_items.iter().zip(frags) {
                            if let Operand::Reg(r) = it {
                                write_reg(r, RegState::from_expr(frag), inst, state);
                            }
                        }
                    }
                    Err(reason) => {
                        for it in d_items {
                            if let Operand::Reg(r) = it {
                                write_reg(r, RegState::opaque(reason.clone()), inst, state);
                            }
                        }
                    }
                }
            }
        }
        "setp" => {
            if let (Some(Operand::Reg(p)), Some(cmp)) = (
                inst.operands.first(),
                ctx.lowered.sites.setp_cmps.get(&inst.site_id),
            ) {
                state
                    .pred_cmps
                    .insert(p.clone(), CmpKey::from_linear_cmp(cmp));
                state.known_preds.remove(p);
            }
        }
        "mbarrier" | "griddepcontrol" | "elect" | "ret" | "exit" | "bra" | "cvta" | "mapa"
        | "discard" => {}
        other => {
            if let Some(Operand::Reg(dst)) = inst.operands.first() {
                write_reg(
                    dst,
                    RegState::opaque(format!("unmodeled `{other}`")),
                    inst,
                    state,
                );
            }
        }
    }
}

fn map_tma_rel_elems_to_2d(
    rel_elems: &LinKey,
    coords: &[LinKey],
    linear_row_col: Option<&(LinKey, LinKey)>,
    box_dims: &[u32],
    vars: &VarTable,
) -> Option<(LinKey, LinKey)> {
    if let Some((lr, lc)) = linear_row_col {
        return Some((lr.clone(), lc.add(rel_elems)));
    }
    match (coords.len(), box_dims.len()) {
        (1, 1) => Some((LinKey::const_val(0), coords[0].add(rel_elems))),
        (2, 2) => {
            let (dr, dc) = decompose_2d_elem_offset(rel_elems, i64::from(box_dims[0]), vars)?;
            Some((coords[1].add(&dr), coords[0].add(&dc)))
        }
        _ => None,
    }
}

fn lift_tma_store(
    tma: &TmaSiteMeta,
    src_line: u32,
    smem_base: &LinKey,
    span: SmemSpan,
    state: &LiftState,
    ctx: &mut LiftCtx<'_>,
) {
    let vars = &ctx.lowered.var_table;
    let coords: Vec<LinKey> = tma.coords.iter().map(LinKey::from_expr).collect();
    let linear_row_col = match (&tma.linear_row, &tma.linear_col) {
        (Some(r), Some(c)) => Some((LinKey::from_expr(r), LinKey::from_expr(c))),
        _ => None,
    };
    let origin = map_tma_rel_elems_to_2d(
        &LinKey::const_val(0),
        &coords,
        linear_row_col.as_ref(),
        &tma.box_dims,
        vars,
    )
    .unwrap_or_else(|| (LinKey::const_val(0), LinKey::const_val(0)));
    let record_opaque = |reason: &str, ctx: &mut LiftCtx<'_>| {
        ctx.stores
            .entry(tma.buf_name.clone())
            .or_default()
            .push(RecordedStore {
                line: src_line,
                dst_row: state.simplify_linkey_with_cta_eqs(&origin.0, vars),
                dst_col: state.simplify_linkey_with_cta_eqs(&origin.1, vars),
                expr: AlgExpr::Opaque(reason.to_string()),
            });
    };

    if !state.async_proxy_clean {
        record_opaque("TMA store without fence.proxy.async.shared::cta", ctx);
        return;
    }
    let Some(slice) = state.find_smem_slice(tma.smem_region_id, span) else {
        record_opaque(
            "TMA store from unwritten or ambiguous shared memory slice",
            ctx,
        );
        return;
    };
    let elem_b = i64::from(tma.elem_bytes.max(1));
    match &slice.content {
        SmemRegionContent::ThreadArray1D {
            writer_var,
            stride_bytes,
            base_bytes,
            expr,
            synced,
            ..
        } => {
            if !synced {
                record_opaque("TMA store from unsynced ThreadArray1D slice", ctx);
                return;
            }
            if tma.swizzle != SwizzleKind::Linear {
                record_opaque(
                    "TMA store swizzle mismatch against linear ThreadArray1D",
                    ctx,
                );
                return;
            }
            let write_off = LinKey {
                terms: vec![(*writer_var, *stride_bytes)],
                constant: *base_bytes,
            };
            let rel_bytes = write_off.sub(smem_base);
            let Some(rel_elems) = div_linkey_exact(&rel_bytes, elem_b) else {
                record_opaque(
                    "TMA store misaligned against ThreadArray1D element stride",
                    ctx,
                );
                return;
            };
            let Some((dst_row, dst_col)) = map_tma_rel_elems_to_2d(
                &rel_elems,
                &coords,
                linear_row_col.as_ref(),
                &tma.box_dims,
                vars,
            ) else {
                record_opaque("TMA store coordinate decomposition failed", ctx);
                return;
            };
            let per_item_elems = (*stride_bytes / elem_b).max(1);
            emit_recorded_store(
                &tma.buf_name,
                src_line,
                state.simplify_linkey_with_cta_eqs(&dst_row, vars),
                state.simplify_linkey_with_cta_eqs(&dst_col, vars),
                per_item_elems,
                expr.clone(),
                ctx,
            );
        }
        SmemRegionContent::ThreadArrayND {
            byte_offset,
            width_bytes,
            swizzle,
            expr,
            synced,
        } => {
            if !synced {
                record_opaque("TMA store from unsynced ThreadArrayND slice", ctx);
                return;
            }
            if *swizzle != tma.swizzle {
                record_opaque("TMA store swizzle disagrees with staged ThreadArrayND", ctx);
                return;
            }
            let rel_bytes = byte_offset.sub(smem_base);
            let Some(rel_elems) = div_linkey_exact(&rel_bytes, elem_b) else {
                record_opaque("TMA store misaligned against ThreadArrayND", ctx);
                return;
            };
            let Some((dst_row, dst_col)) = map_tma_rel_elems_to_2d(
                &rel_elems,
                &coords,
                linear_row_col.as_ref(),
                &tma.box_dims,
                vars,
            ) else {
                record_opaque("TMA store 2D coordinate decomposition failed", ctx);
                return;
            };
            let per_item_elems = (i64::from(*width_bytes) / elem_b).max(1);
            emit_recorded_store(
                &tma.buf_name,
                src_line,
                state.simplify_linkey_with_cta_eqs(&dst_row, vars),
                state.simplify_linkey_with_cta_eqs(&dst_col, vars),
                per_item_elems,
                expr.clone(),
                ctx,
            );
        }
        SmemRegionContent::ConstSlots {
            elem_bytes: slot_eb,
            slots,
            synced,
        } => {
            if !synced || tma.swizzle != SwizzleKind::Linear {
                record_opaque("TMA store from unsynced or swizzled ConstSlots", ctx);
                return;
            }
            for (&off, expr) in slots {
                let rel_bytes = LinKey::const_val(off).sub(smem_base);
                let Some(rel_elems) = div_linkey_exact(&rel_bytes, elem_b) else {
                    record_opaque("TMA store misaligned ConstSlots offset", ctx);
                    return;
                };
                let Some((dst_row, dst_col)) = map_tma_rel_elems_to_2d(
                    &rel_elems,
                    &coords,
                    linear_row_col.as_ref(),
                    &tma.box_dims,
                    vars,
                ) else {
                    record_opaque("TMA store ConstSlots coordinate decomposition failed", ctx);
                    return;
                };
                emit_recorded_store(
                    &tma.buf_name,
                    src_line,
                    state.simplify_linkey_with_cta_eqs(&dst_row, vars),
                    state.simplify_linkey_with_cta_eqs(&dst_col, vars),
                    (*slot_eb / elem_b).max(1),
                    expr.clone(),
                    ctx,
                );
            }
        }
        SmemRegionContent::TmaTile {
            buf: src_buf,
            coords: src_coords,
            linear_row_col: src_linear,
            box_dims: src_box,
            elem_bytes: src_eb,
            smem_base: src_base,
            swizzle: src_sw,
            synced,
            ..
        } => {
            if !synced
                || *src_sw != tma.swizzle
                || *src_base != *smem_base
                || *src_eb != tma.elem_bytes
                || *src_box != tma.box_dims
            {
                record_opaque("TMA direct copy tile mismatch or missing sync", ctx);
                return;
            }
            let Some((src_row, src_col)) = map_tma_rel_elems_to_2d(
                &LinKey::const_val(0),
                src_coords,
                src_linear.as_ref(),
                src_box,
                vars,
            ) else {
                record_opaque(
                    "TMA direct copy source coordinate decomposition failed",
                    ctx,
                );
                return;
            };
            ctx.stores
                .entry(tma.buf_name.clone())
                .or_default()
                .push(RecordedStore {
                    line: src_line,
                    dst_row: state.simplify_linkey_with_cta_eqs(&origin.0, vars),
                    dst_col: state.simplify_linkey_with_cta_eqs(&origin.1, vars),
                    expr: AlgExpr::Load {
                        buf: src_buf.clone(),
                        row: state.simplify_linkey_with_cta_eqs(&src_row, vars),
                        col: state.simplify_linkey_with_cta_eqs(&src_col, vars),
                        width_bytes: *src_eb,
                    },
                });
        }
        SmemRegionContent::ClusterSlotMap { .. } | SmemRegionContent::MmaTileA(_) => {
            record_opaque("TMA store from unsupported shared memory tile kind", ctx);
        }
        SmemRegionContent::Opaque(r) => record_opaque(r, ctx),
    }
}

fn read_smem_region(
    content: &SmemRegionContent,
    read_off: &LinKey,
    read_sw: SwizzleKind,
    read_width_bytes: u32,
    state: &LiftState,
    vars: &VarTable,
) -> RegState {
    match content {
        SmemRegionContent::ConstSlots {
            elem_bytes,
            slots,
            synced,
        } => {
            if !synced {
                return RegState::opaque("shared load before sync");
            }
            if let Some(c) = read_off.as_const() {
                return slots
                    .get(&c)
                    .cloned()
                    .map(RegState::from_expr)
                    .unwrap_or_else(|| RegState::opaque(format!("unwritten smem offset {c}")));
            }
            // If `slots` holds uniform indexed loads `Load(buf, row, k)` for `k = 0..slots.len()` at
            // `k * elem_bytes`, invert `read_off = elem_bytes * idx_var` -> `Load(buf, row, idx_var)`.
            if let Some((idx_var, stride, base)) = read_off.single_var_affine()
                && stride == *elem_bytes
                && base == 0
                && !slots.is_empty()
            {
                let mut ref_buf: Option<(String, LinKey, u32)> = None;
                let mut uniform_ok = true;
                for k in 0..(slots.len() as i64) {
                    let expected_off = k * *elem_bytes;
                    match slots.get(&expected_off) {
                        Some(AlgExpr::Load {
                            buf,
                            row,
                            col,
                            width_bytes,
                        }) if col.as_const() == Some(k) => {
                            if let Some((rb, rr, rw)) = &ref_buf {
                                if rb != buf || rr != row || rw != width_bytes {
                                    uniform_ok = false;
                                }
                            } else {
                                ref_buf = Some((buf.clone(), row.clone(), *width_bytes));
                            }
                        }
                        _ => uniform_ok = false,
                    }
                }
                if uniform_ok && let Some((buf, row, width_bytes)) = ref_buf {
                    return RegState::from_expr(AlgExpr::Load {
                        buf,
                        row,
                        col: LinKey::var(idx_var),
                        width_bytes,
                    });
                }
            }
            RegState::opaque("non-uniform dynamic index into constant smem slots")
        }
        SmemRegionContent::ThreadArray1D {
            writer_var,
            stride_bytes,
            base_bytes,
            expr,
            valid_lt,
            synced,
        } => {
            if !synced {
                return RegState::opaque("shared load before sync");
            }
            // Invert `read_off = stride_bytes * idx + base_bytes`.
            let rel = read_off.add_const(-*base_bytes);
            if rel.constant % *stride_bytes != 0 {
                return RegState::opaque("misaligned smem read offset");
            }
            let mut idx_terms = Vec::new();
            for &(v, c) in &rel.terms {
                if c % *stride_bytes != 0 {
                    return RegState::opaque("non-divisible smem read stride");
                }
                idx_terms.push((v, c / *stride_bytes));
            }
            let idx = LinKey {
                terms: idx_terms,
                constant: rel.constant / *stride_bytes,
            };
            let writer_key = LinKey::var(*writer_var);
            let diff = idx.sub(&writer_key);
            if let Some(limit) = *valid_lt {
                let in_slice = if let Some(c) = idx.as_const() {
                    c >= 0 && c < limit
                } else if let Some(delta) = diff.as_const() {
                    delta >= 0
                        && state
                            .tightest_upper_bound(*writer_var)
                            .is_some_and(|ub| ub.saturating_add(delta) <= limit)
                } else {
                    false
                };
                if !in_slice {
                    return RegState::opaque("shared load outside active writer slice");
                }
            }
            let shifted_expr = expr.subst_coord_var(*writer_var, &idx);
            let mut rv = RegState::from_expr(shifted_expr);
            if let Some(delta) = diff.as_const()
                && delta > 0
                && (delta as u64).is_power_of_two()
            {
                rv.peer_shift = Some((*writer_var, delta, None));
            }
            rv
        }
        SmemRegionContent::ThreadArrayND {
            byte_offset,
            swizzle,
            expr,
            synced,
            ..
        } => {
            if !synced {
                return RegState::opaque("shared load before sync");
            }
            if read_sw != *swizzle {
                return RegState::opaque("shared load swizzle mismatch");
            }
            if read_off == byte_offset {
                RegState::from_expr(expr.clone())
            } else {
                RegState::opaque("uninvertible ND shared load offset")
            }
        }
        SmemRegionContent::ClusterSlotMap {
            rank_var,
            dest_rank,
            stride_bytes,
            base_bytes,
            expr,
            synced,
        } => {
            if !synced {
                return RegState::opaque("cluster DSMEM load before mbarrier wait and bar.sync");
            }
            let Some(c) = read_off.as_const() else {
                return RegState::opaque("dynamic offset read from cluster DSMEM slot map");
            };
            let rel = c - *base_bytes;
            if *stride_bytes <= 0 || rel < 0 || rel % *stride_bytes != 0 {
                return RegState::opaque("misaligned cluster DSMEM slot read");
            }
            let writer_rank = rel / *stride_bytes;
            let Some(reader_rank) = state.proven_var_const(*rank_var) else {
                return RegState::opaque(
                    "cluster DSMEM read without proven reader cluster_ctarank",
                );
            };
            let routed_to = dest_rank
                .subst_var(*rank_var, &LinKey::const_val(writer_rank))
                .as_const();
            if routed_to != Some(reader_rank) {
                return RegState::opaque(format!(
                    "cluster DSMEM slot for writer rank {writer_rank} targets {routed_to:?}, not reader rank {reader_rank}"
                ));
            }
            RegState::from_expr(expr.subst_coord_var(*rank_var, &LinKey::const_val(writer_rank)))
        }
        SmemRegionContent::TmaTile {
            buf,
            coords,
            linear_row_col,
            box_dims,
            elem_bytes,
            smem_base,
            swizzle,
            synced,
            ..
        } => {
            if !synced {
                return RegState::opaque("shared load from TMA tile before mbarrier wait");
            }
            if read_sw != *swizzle {
                return RegState::opaque("shared load swizzle disagrees with TMA tile swizzle");
            }
            let rel_bytes = read_off.sub(smem_base);
            let Some(rel_elems) = div_linkey_exact(&rel_bytes, i64::from((*elem_bytes).max(1)))
            else {
                return RegState::opaque("misaligned shared load from TMA tile");
            };
            let Some((row, col)) = map_tma_rel_elems_to_2d(
                &rel_elems,
                coords,
                linear_row_col.as_ref(),
                box_dims,
                vars,
            ) else {
                return RegState::opaque("could not invert TMA tile coordinate for shared load");
            };
            RegState::from_expr(AlgExpr::Load {
                buf: buf.clone(),
                row,
                col,
                width_bytes: read_width_bytes,
            })
        }
        SmemRegionContent::MmaTileA(_) => {
            RegState::opaque("scalar ld.shared from MmaTileA region (expected ldmatrix)")
        }
        SmemRegionContent::Opaque(r) => RegState::opaque(r.clone()),
    }
}

/// Folds ONLY genuine cross-lane butterfly XOR or power-of-2 tree reductions (tracking exact
/// `covered_mask` and `reduced_var`; rejects same-lane `x + x` and constant-slot tree adds).
fn try_fold_peer_reduce(
    a: &RegState,
    b: &RegState,
    kind: ReduceAlg,
    vars: &VarTable,
) -> Option<AlgExpr> {
    let lane_var = vars.id_of("laneid");
    // 1. Warp butterfly `shfl.sync.bfly` with power-of-2 XOR distance `d`.
    let try_shfl = |local: &RegState, peer: &RegState| -> Option<AlgExpr> {
        let d = peer.shfl_bfly_xor?;
        match (&local.expr, &peer.expr) {
            (
                AlgExpr::PartialReduce {
                    kind: k1,
                    base: b1,
                    reduced_var: v1,
                    covered_mask: m1,
                },
                AlgExpr::PartialReduce {
                    kind: k2,
                    base: b2,
                    reduced_var: v2,
                    covered_mask: m2,
                },
            ) if *k1 == kind
                && *k2 == kind
                && *v1 == *v2
                && *m1 == *m2
                && (*m1 & d) == 0
                && expr_equal_approx(b1, b2) =>
            {
                Some(AlgExpr::PartialReduce {
                    kind,
                    base: b1.clone(),
                    reduced_var: *v1,
                    covered_mask: *m1 | d,
                })
            }
            (e1, e2)
                if !matches!(e1, AlgExpr::PartialReduce { .. }) && expr_equal_approx(e1, e2) =>
            {
                Some(AlgExpr::PartialReduce {
                    kind,
                    base: Box::new(e1.clone()),
                    reduced_var: lane_var,
                    covered_mask: d,
                })
            }
            _ => None,
        }
    };
    if let Some(r) = try_shfl(a, b).or_else(|| try_shfl(b, a)) {
        return Some(r);
    }

    // 2. Shared-memory tree reduction: `local(tid)` + `peer(tid + d)` where `d` is a power of 2.
    let try_tree = |local: &RegState, peer: &RegState| -> Option<AlgExpr> {
        let (var_id, delta, guard_opt) = peer.peer_shift.as_ref()?;
        if guard_opt.is_some() {
            return None;
        }
        let d = u32::try_from(*delta).ok()?;
        let var_id = *var_id;
        let delta = *delta;
        let shifted_local = local.expr.subst_coord_var(
            var_id,
            &LinKey {
                terms: vec![(var_id, 1)],
                constant: delta,
            },
        );
        // Reject constant expressions that do not actually vary along `var_id`.
        if expr_equal_approx(&local.expr, &shifted_local)
            || !expr_equal_approx(&shifted_local, &peer.expr)
        {
            return None;
        }
        match &local.expr {
            AlgExpr::PartialReduce {
                kind: k1,
                base,
                reduced_var,
                covered_mask,
            } if *k1 == kind && *reduced_var == Some(var_id) && (*covered_mask & d) == 0 => {
                Some(AlgExpr::PartialReduce {
                    kind,
                    base: base.clone(),
                    reduced_var: Some(var_id),
                    covered_mask: *covered_mask | d,
                })
            }
            other if !matches!(other, AlgExpr::PartialReduce { .. }) => {
                Some(AlgExpr::PartialReduce {
                    kind,
                    base: Box::new(other.clone()),
                    reduced_var: Some(var_id),
                    covered_mask: d,
                })
            }
            _ => None,
        }
    };
    try_tree(a, b).or_else(|| try_tree(b, a))
}
