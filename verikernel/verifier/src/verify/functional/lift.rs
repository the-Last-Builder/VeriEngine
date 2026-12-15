//! Structured CFG symbolic lifting onto tag-free N-D [`TensorExpr`] / [`IdxExpr`] over the
//! single-source `SiteLoweringTable`: slice-aware cooperative shared memory, `N`-stage ring
//! buffers, TMA G2S/S2G staging, warp butterfly / 2-level multi-warp CTA reductions, cluster
//! DSMEM routing, `TopK` `(val, idx)` tracking, quantization idioms, and `AtomicAdd` recording.

use super::expr::{
    BinaryMathOp, ExprReduceKind, IdxAtom, IdxExpr, IdxGuard, RecordedStore, ScalarConst, StoreOp,
    TensorExpr, TopKOutputKind, TopKTieBreak, UnaryMathOp, expr_add, expr_binary, expr_div,
    expr_fma, expr_mentions_var, expr_mul, expr_neg, expr_sub, expr_unary, has_opaque,
    idx_atomic_var, idx_guard_from_linear_cmp_expanded, idx_guard_implies_other,
    idx_guard_strict_upper_bound, subst_bound, subst_var, tma_swizzle_row_matches,
};
use super::mma::{
    LdmatrixFrag8x8, LdmatrixSource, MmaOperandView, SmemTile2D, eval_ldmatrix, eval_mma,
    eval_wgmma, spec_buf_dtype, spec_buffer_ranks, try_lift_cp_async_tile,
    try_lift_st_shared_v4_tile, try_merge_adjacent_smem_tiles,
};
use super::topk::{
    FloatCondVal, SmemProbeStore, SmemTopKInit, TOPK_PRE_IDX_PREFIX, TOPK_PRE_VAL_PREFIX,
    TOPK_SMEM_IDX_PREFIX, TOPK_SMEM_VAL_PREFIX, analyze_register_topk_loop, analyze_smem_topk_loop,
    provably_idx_ge,
};
use crate::ptx::VarTable;
use crate::ptx::ast::{Operand, PtxInst};
use crate::ptx::cfg::{CanonicalLoopShape, Cfg, Terminator, inst_at};
use crate::ptx::lower::{LoopHeaderMeta, LoweredKernel, SharedSiteMeta, TmaSiteMeta};
use crate::ptx::sym::{PredVal, filter_finite_domain_values, flip_cmp_op};
use crate::spec::{BlockQuantFormat, OpSpec, SpecDType, TensorNode};
use crate::verify::SmemSpan;
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use verikernel_core::ir::{AtomicOp, CmpOp, LinearCmp, LinearExpr, SwizzleKind};

/// Slice-scoped shared-memory content entry (allows disjoint slices inside `.extern .shared` arenas).
#[derive(Clone, Debug, PartialEq, Eq)]
struct SmemSliceEntry {
    span: SmemSpan,
    content: SmemRegionContent,
}

type PackedPair = Box<(TensorExpr, TensorExpr)>;
type ThreadArrayEntry = (IdxExpr, u32, TensorExpr, Option<PackedPair>);

/// Region-level cooperative shared-memory content representation (zero scalar-aliasing).
#[derive(Clone, Debug, PartialEq, Eq)]
enum SmemRegionContent {
    ConstSlots {
        elem_bytes: i64,
        slots: BTreeMap<i64, TensorExpr>,
        synced: bool,
    },
    ThreadArray1D {
        writer_var: u32,
        stride_bytes: i64,
        base_bytes: i64,
        expr: TensorExpr,
        pack2: Option<PackedPair>,
        valid_lt: Option<i64>,
        synced: bool,
    },
    ThreadArrayND {
        byte_offset: IdxExpr,
        width_bytes: u32,
        swizzle: SwizzleKind,
        tma_swizzle_row_ok: bool,
        expr: TensorExpr,
        pack2: Option<PackedPair>,
        synced: bool,
    },
    MultiThreadArrayND {
        entries: Vec<ThreadArrayEntry>,
        swizzle: SwizzleKind,
        tma_swizzle_row_ok: bool,
        synced: bool,
    },
    ClusterSlotMap {
        rank_var: u32,
        dest_rank: IdxExpr,
        stride_bytes: i64,
        base_bytes: i64,
        expr: TensorExpr,
        synced: bool,
    },
    SmemTile2D(SmemTile2D),
    TmaTile {
        buf: String,
        coords: Vec<IdxExpr>,
        linear_row_col: Option<(IdxExpr, IdxExpr)>,
        box_dims: Vec<u32>,
        elem_bytes: u32,
        tile_bytes: u32,
        smem_base: IdxExpr,
        swizzle: SwizzleKind,
        synced: bool,
    },
    TopKArray {
        output: TopKOutputKind,
        largest: bool,
        tie_break: TopKTieBreak,
        bound_id: u32,
        lo: IdxExpr,
        hi: IdxExpr,
        cap: IdxExpr,
        body: TensorExpr,
        stride_bytes: i64,
        base_bytes: i64,
        owner_tid_const: Option<i64>,
        synced: bool,
    },
    WarpWinners {
        winner: Box<ArgMaxTrack>,
        synced: bool,
    },
    TopKProbeSlot {
        sym_expr: TensorExpr,
        sym_idx: Option<IdxExpr>,
        stride_bytes: i64,
        base_bytes: i64,
        expected_idx: IdxExpr,
    },
    Opaque(String),
}

impl SmemRegionContent {
    fn mark_synced(&mut self) {
        match self {
            Self::ConstSlots { synced, .. }
            | Self::ThreadArray1D { synced, .. }
            | Self::ThreadArrayND { synced, .. }
            | Self::MultiThreadArrayND { synced, .. }
            | Self::ClusterSlotMap { synced, .. }
            | Self::TmaTile { synced, .. }
            | Self::WarpWinners { synced, .. }
            | Self::TopKArray { synced, .. } => *synced = true,
            Self::SmemTile2D(tile) => tile.synced = true,
            Self::TopKProbeSlot { .. } | Self::Opaque(_) => {}
        }
    }

    fn is_elect_one_producer(&self) -> bool {
        matches!(
            self,
            Self::ConstSlots { .. }
                | Self::ClusterSlotMap { .. }
                | Self::TmaTile { .. }
                | Self::WarpWinners { .. }
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PeerReduceKind {
    Sum,
    Max,
    Min,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct PartialReduceState {
    kind: PeerReduceKind,
    base: TensorExpr,
    reduced_var: u32,
    covered_mask: u32,
    /// Optional path guard under which this partial reduction holds (preserved across single-branch
    /// `if (tid < d)` tree-reduction joins and cleared once re-established in `eval_operand`).
    valid_guard: Option<IdxGuard>,
}

/// Floating-point comparison provenance recorded by `setp.<op>.f32`.
#[derive(Clone, Debug, PartialEq, Eq)]
struct FloatPred {
    op: CmpOp,
    lhs: TensorExpr,
    rhs: TensorExpr,
    lhs_fc: Option<Box<FloatCondVal>>,
    rhs_fc: Option<Box<FloatCondVal>>,
    /// When `lhs` and `rhs` come from a butterfly shuffle comparison, remember the XOR distance.
    peer_xor: Option<u32>,
    compared: Option<Box<(argmax::Winners, argmax::Winners)>>,
}

mod argmax;
mod bitonic;
mod e4m3;
use argmax::ArgMaxTrack;

#[derive(Clone, Debug)]
struct RegState {
    expr: TensorExpr,
    load_width_bytes: Option<u32>,
    e4m3_load: Option<Box<e4m3::PackedLoad>>,
    pack2: Option<Box<(TensorExpr, TensorExpr)>>,
    ldmatrix_frag: Option<LdmatrixFrag8x8>,
    shfl_bfly_xor: Option<u32>,
    partial_reduce: Option<PartialReduceState>,
    peer_shift: Option<(u32, i64, Option<String>)>,
    idx_expr: Option<IdxExpr>,
    argmax_track: Option<Box<ArgMaxTrack>>,
    /// Pure float-comparison decision tree tracked for verified ranked `TopK` loop lifting.
    float_cond: Option<Box<FloatCondVal>>,
    /// True iff register holds a finite `f32` value unconditionally clamped to `[0.0, 1.0]` (`cvt.sat.f32.f32`).
    sat01: bool,
    /// When set, register holds an exact IEEE-754 magic-packed `f32` integer `1.5*2^23 + 127 + n`
    /// in `[1.5*2^23 + 1, 1.5*2^23 + 254]` whose left-shift by 23 bits equals `2^n` bit-for-bit,
    /// with `n` represented by the fresh universally quantified symbol stored here.
    magic_exp_tag: Option<String>,
}

impl RegState {
    fn from_expr(expr: TensorExpr) -> Self {
        Self {
            expr,
            load_width_bytes: None,
            e4m3_load: None,
            pack2: None,
            ldmatrix_frag: None,
            shfl_bfly_xor: None,
            partial_reduce: None,
            peer_shift: None,
            idx_expr: None,
            argmax_track: None,
            float_cond: None,
            sat01: false,
            magic_exp_tag: None,
        }
    }

    fn to_float_cond(&self, prefer_idx: bool) -> FloatCondVal {
        if let Some(ref fc) = self.float_cond {
            return (**fc).clone();
        }
        if prefer_idx && let Some(ref idx) = self.idx_expr {
            return FloatCondVal::Idx(idx.clone());
        }
        if let Some(ref idx) = self.idx_expr
            && has_opaque(&self.expr).is_some()
        {
            return FloatCondVal::Idx(idx.clone());
        }
        FloatCondVal::Expr(self.expr.clone())
    }

    fn from_load(expr: TensorExpr, width_bytes: u32) -> Self {
        let mut s = Self::from_expr(expr);
        s.load_width_bytes = Some(width_bytes);
        s
    }

    fn from_idx(idx: IdxExpr) -> Self {
        let expr = if let Some(c) = idx.as_const() {
            TensorExpr::Const(ScalarConst::from_int(c))
        } else {
            TensorExpr::Opaque(format!("int index `{idx}`"))
        };
        let mut s = Self::from_expr(expr);
        s.idx_expr = Some(idx);
        s
    }

    fn opaque(reason: impl Into<String>) -> Self {
        Self::from_expr(TensorExpr::Opaque(reason.into()))
    }
}

/// Loop-carried TMA tile stream published by a producer warpgroup loop and consumed across
/// `mbarrier` handoffs by sibling consumer warpgroups.
#[derive(Clone, Debug, PartialEq, Eq)]
struct PublishedTmaStream {
    region_id: u32,
    tile: SmemRegionContent,
    prod_iv_var: u32,
    prod_iv_lo: IdxExpr,
    prod_iv_hi: IdxExpr,
    prod_iv_step: i64,
    /// Producer ring stage variables `(var_id, modulus, init_0)` referenced by `tile`.
    prod_ring_vars: Vec<(u32, i64, i64)>,
}

/// Compound predicate formula tracked for `.pred` registers (`setp` + `and`/`or`/`not`/`mov`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum PredFormula {
    Atom(IdxGuard),
    And(Box<PredFormula>, Box<PredFormula>),
    Or(Box<PredFormula>, Box<PredFormula>),
}

impl PredFormula {
    fn negated(&self) -> Self {
        match self {
            Self::Atom(g) => Self::Atom(g.negated()),
            Self::And(a, b) => Self::Or(Box::new(a.negated()), Box::new(b.negated())),
            Self::Or(a, b) => Self::And(Box::new(a.negated()), Box::new(b.negated())),
        }
    }

    fn as_atom(&self) -> Option<&IdxGuard> {
        match self {
            Self::Atom(g) => Some(g),
            _ => None,
        }
    }

    fn as_conjunction(&self) -> Option<Vec<IdxGuard>> {
        let mut out = Vec::new();
        fn collect(f: &PredFormula, out: &mut Vec<IdxGuard>) -> bool {
            match f {
                PredFormula::Atom(g) => {
                    out.push(g.clone());
                    true
                }
                PredFormula::And(a, b) => collect(a, out) && collect(b, out),
                PredFormula::Or(_, _) => false,
            }
        }
        collect(self, &mut out).then_some(out)
    }

    fn eval_const(&self, state: &LiftState) -> Option<bool> {
        match self {
            Self::Atom(cmp) => {
                let g = state.apply_var_substs_guard(cmp);
                if let Some(v) = g.eval_const() {
                    return Some(v);
                }
                for kc in &state.known_cmps {
                    if kc.op == CmpOp::Lt && kc.rhs == g.rhs {
                        if g.op == CmpOp::Lt
                            && kc.lhs.sub(&g.lhs).as_const().is_some_and(|d| d >= 0)
                        {
                            return Some(true);
                        }
                        if g.op == CmpOp::Ge
                            && kc.lhs.sub(&g.lhs).as_const().is_some_and(|d| d >= 0)
                        {
                            return Some(false);
                        }
                    }
                    if let Some(imp) = idx_guard_implies_other(kc, &g) {
                        return Some(imp);
                    }
                }
                None
            }
            Self::And(a, b) => match (a.eval_const(state), b.eval_const(state)) {
                (Some(false), _) | (_, Some(false)) => Some(false),
                (Some(true), Some(true)) => Some(true),
                _ => None,
            },
            Self::Or(a, b) => match (a.eval_const(state), b.eval_const(state)) {
                (Some(true), _) | (_, Some(true)) => Some(true),
                (Some(false), Some(false)) => Some(false),
                _ => None,
            },
        }
    }

    fn build_ite(&self, then_val: TensorExpr, else_val: TensorExpr) -> TensorExpr {
        if let Some(cs) = self.as_conjunction() {
            return TensorExpr::Ite {
                cond: cs,
                then_val: Box::new(then_val),
                else_val: Box::new(else_val),
            };
        }
        if let Some(neg_cs) = self.negated().as_conjunction() {
            return TensorExpr::Ite {
                cond: neg_cs,
                then_val: Box::new(else_val),
                else_val: Box::new(then_val),
            };
        }
        match self {
            Self::Atom(g) => TensorExpr::Ite {
                cond: vec![g.clone()],
                then_val: Box::new(then_val),
                else_val: Box::new(else_val),
            },
            Self::Or(a, b) => a.build_ite(then_val.clone(), b.build_ite(then_val, else_val)),
            Self::And(a, b) => a.build_ite(b.build_ite(then_val, else_val.clone()), else_val),
        }
    }
}

/// Linear store guards are necessary conditions only: disjunctions and opaque
/// predicates are dropped by the safety lowering. Coverage needs the entire path.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct StoreExecution {
    pub(super) predicates: Vec<Option<PredFormula>>,
    pub(super) loop_headers: Vec<usize>,
}

#[derive(Clone, Debug, Default)]
pub(super) struct LiftState {
    track_topk: bool,
    execution: Option<StoreExecution>,
    regs: BTreeMap<String, RegState>,
    smem: BTreeMap<u32, Vec<SmemSliceEntry>>,
    published_tma_streams: Vec<PublishedTmaStream>,
    async_proxy_clean: bool,
    cluster_synced: bool,
    known_preds: BTreeMap<String, bool>,
    known_cmps: Vec<IdxGuard>,
    pred_cmps: BTreeMap<String, PredFormula>,
    float_preds: BTreeMap<String, FloatPred>,
    active_float_guards: Vec<(CmpOp, TensorExpr, TensorExpr)>,
    smem_probe_stores: Option<Vec<SmemProbeStore>>,
    /// Active concrete substitutions for loop/ring-stage probing (`var_id -> IdxExpr`).
    var_substs: BTreeMap<u32, IdxExpr>,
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

fn compute_affine_span(
    off: &IdxExpr,
    width_bytes: u32,
    vars: &VarTable,
    swizzle: SwizzleKind,
) -> SmemSpan {
    let norm = off.normalize_atomic(vars);
    let Some((lo, hi)) = norm.static_bounds(vars) else {
        return SmemSpan::whole();
    };
    let hi_end = hi.saturating_add(i64::from(width_bytes.max(1)));
    let (alo, ahi) = align_span_for_swizzle(lo, hi_end, swizzle);
    SmemSpan {
        range: Some((alo, ahi)),
    }
}

impl LiftState {
    fn record_path_predicate(&mut self, reg: &str, negated: bool) {
        if self.execution.is_none() {
            return;
        }
        let pred = pred_to_pred_formula(reg, negated, self);
        if let Some(path) = &mut self.execution {
            path.predicates.push(pred);
        }
    }

    fn store_execution(&self, inst: &PtxInst) -> Option<StoreExecution> {
        let mut path = self.execution.clone()?;
        if let Some(g) = &inst.guard {
            path.predicates
                .push(pred_to_pred_formula(&g.pred_reg, g.negated, self));
        }
        Some(path)
    }

    fn apply_var_substs_idx(&self, idx: &IdxExpr) -> IdxExpr {
        let mut cur = idx.clone();
        for (&vid, repl) in &self.var_substs {
            cur = cur.subst_var(vid, repl);
        }
        cur
    }

    fn apply_var_substs_guard(&self, g: &IdxGuard) -> IdxGuard {
        IdxGuard::new(
            self.apply_var_substs_idx(&g.lhs),
            g.op,
            self.apply_var_substs_idx(&g.rhs),
        )
    }

    fn write_smem_slice(&mut self, region_id: u32, span: SmemSpan, content: SmemRegionContent) {
        let entries = self.smem.entry(region_id).or_default();
        // If writing an adjacent non-overlapping row chunk of an existing `SmemTile2D`, merge cleanly.
        if let SmemRegionContent::SmemTile2D(ref new_tile) = content
            && let Some(pos) = entries.iter().position(|e| {
                !e.span.overlaps(&span)
                    && matches!(&e.content, SmemRegionContent::SmemTile2D(old) if try_merge_adjacent_smem_tiles(old, new_tile).is_some())
            })
            && let SmemRegionContent::SmemTile2D(ref old_tile) = entries[pos].content
            && let Some(merged) = try_merge_adjacent_smem_tiles(old_tile, new_tile)
        {
            let merged_span = entries[pos].span.union_with(&span);
            entries[pos] = SmemSliceEntry {
                span: merged_span,
                content: SmemRegionContent::SmemTile2D(merged),
            };
            return;
        }
        // Accumulate multiple `stmatrix` sub-tile writes targeting the same region and swizzle.
        if let SmemRegionContent::MultiThreadArrayND {
            entries: new_entries,
            swizzle: new_sw,
            tma_swizzle_row_ok: new_row_ok,
            synced: new_synced,
        } = &content
            && let Some(pos) = entries.iter().position(|e| {
                matches!(
                    &e.content,
                    SmemRegionContent::MultiThreadArrayND { swizzle, .. } if *swizzle == *new_sw
                )
            })
        {
            let merged_span = entries[pos].span.union_with(&span);
            if let SmemRegionContent::MultiThreadArrayND {
                entries: old_entries,
                tma_swizzle_row_ok: old_row_ok,
                synced: old_synced,
                ..
            } = &mut entries[pos].content
            {
                old_entries.extend(new_entries.iter().cloned());
                *old_row_ok = *old_row_ok && *new_row_ok;
                *old_synced = *old_synced && *new_synced;
                entries[pos].span = merged_span;
            }
            let mut idx = 0usize;
            entries.retain(|e| {
                let keep = idx == pos || !e.span.overlaps(&merged_span);
                idx += 1;
                keep
            });
            return;
        }
        entries.retain(|e| !e.span.overlaps(&span));
        entries.push(SmemSliceEntry { span, content });
    }

    fn write_smem_const_slot(
        &mut self,
        region_id: u32,
        byte_offset: i64,
        elem_bytes: i64,
        expr: TensorExpr,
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

    fn find_smem_slice(
        &self,
        region_id: u32,
        read_span: SmemSpan,
    ) -> Option<Cow<'_, SmemRegionContent>> {
        let entries = self.smem.get(&region_id)?;
        let mut matched: Vec<&SmemSliceEntry> = Vec::new();
        for e in entries {
            if e.span.overlaps(&read_span) {
                matched.push(e);
            }
        }
        match matched.len() {
            0 => None,
            1 => Some(Cow::Borrowed(&matched[0].content)),
            _ => try_merge_overlapping_tma_tiles(&matched).map(Cow::Owned),
        }
    }

    fn tightest_upper_bound(&self, var_id: u32) -> Option<i64> {
        self.known_cmps
            .iter()
            .filter_map(|c| idx_guard_strict_upper_bound(c, var_id))
            .min()
    }

    fn proven_var_const(&self, var_id: u32) -> Option<i64> {
        if let Some(repl) = self.var_substs.get(&var_id)
            && let Some(c) = repl.as_const()
        {
            return Some(c);
        }
        let target = IdxExpr::var(var_id);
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

    fn is_warp_leader_path(&self, vars: &VarTable) -> bool {
        if let Some(lane_id) = vars.id_of("laneid")
            && self.proven_var_const(lane_id) == Some(0)
        {
            return true;
        }
        if let Some(lane_norm) = idx_atomic_var(vars, "laneid") {
            return self.known_cmps.iter().any(|c| {
                c.op == CmpOp::Eq
                    && ((c.lhs.normalize_atomic(vars) == lane_norm && c.rhs.as_const() == Some(0))
                        || (c.rhs.normalize_atomic(vars) == lane_norm
                            && c.lhs.as_const() == Some(0)))
            });
        }
        false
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

    fn cta_const_eqs(&self, vars: &VarTable) -> Vec<(u32, i64)> {
        let mut out = Vec::new();
        for c in &self.known_cmps {
            if c.op != CmpOp::Eq {
                continue;
            }
            let pair = if let Some((vid, 1, 0)) = c.lhs.single_var_affine()
                && let Some(val) = c.rhs.as_const()
            {
                Some((vid, val))
            } else if let Some((vid, 1, 0)) = c.rhs.single_var_affine()
                && let Some(val) = c.lhs.as_const()
            {
                Some((vid, val))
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

    fn eval_guard_known_in_state(&self, g: &IdxGuard) -> Option<bool> {
        if let Some(c) = g.eval_const() {
            return Some(c);
        }
        for active in &self.known_cmps {
            if let Some(imp) = idx_guard_implies_other(active, g) {
                return Some(imp);
            }
        }
        None
    }

    fn simplify_expr(&self, e: &TensorExpr) -> TensorExpr {
        match e {
            TensorExpr::Ite {
                cond,
                then_val,
                else_val,
            } => {
                let mut kept = Vec::new();
                for g in cond {
                    let sg = self.apply_var_substs_guard(g);
                    match self.eval_guard_known_in_state(&sg) {
                        Some(true) => {}
                        Some(false) => return self.simplify_expr(else_val),
                        None => kept.push(sg),
                    }
                }
                if kept.is_empty() {
                    return self.simplify_expr(then_val);
                }
                TensorExpr::Ite {
                    cond: kept,
                    then_val: Box::new(self.simplify_expr(then_val)),
                    else_val: Box::new(self.simplify_expr(else_val)),
                }
            }
            TensorExpr::Unary { op, arg } => TensorExpr::Unary {
                op: *op,
                arg: Box::new(self.simplify_expr(arg)),
            },
            TensorExpr::Binary { op, lhs, rhs } => TensorExpr::Binary {
                op: *op,
                lhs: Box::new(self.simplify_expr(lhs)),
                rhs: Box::new(self.simplify_expr(rhs)),
            },
            TensorExpr::Fma { a, b, c } => TensorExpr::Fma {
                a: Box::new(self.simplify_expr(a)),
                b: Box::new(self.simplify_expr(b)),
                c: Box::new(self.simplify_expr(c)),
            },
            other => other.clone(),
        }
    }

    fn simplify_with_cta_eqs(&self, e: &TensorExpr, vars: &VarTable) -> TensorExpr {
        let mut out = self.simplify_expr(e);
        for (vid, val) in self.cta_const_eqs(vars) {
            out = subst_var(&out, vid, &IdxExpr::constant(val));
        }
        self.simplify_expr(&out)
    }

    fn simplify_idx_with_cta_eqs(&self, k: &IdxExpr, vars: &VarTable) -> IdxExpr {
        let mut out = k.clone();
        for (vid, val) in self.cta_const_eqs(vars) {
            out = out.subst_var(vid, &IdxExpr::constant(val));
        }
        out
    }
}

pub(super) struct LiftCtx<'a> {
    pub(super) lowered: &'a LoweredKernel,
    pub(super) spec: &'a OpSpec,
    pub(super) buf_ranks: BTreeMap<String, usize>,
    checked_e4m3_sites: BTreeSet<u32>,
    pub(super) stores: BTreeMap<String, Vec<RecordedStore>>,
    emitted_tma_tiles: Vec<(u32, SmemRegionContent)>,
    pub(super) next_bound_id: u32,
    next_magic_exp_id: u32,
    pub(super) budget_exhausted: bool,
}

impl<'a> LiftCtx<'a> {
    pub(super) fn new(
        lowered: &'a LoweredKernel,
        spec: &'a OpSpec,
        mode: crate::smt::SolverMode,
        timeout_ms: u64,
        extra_smt_checks: &mut usize,
    ) -> Self {
        Self {
            lowered,
            spec,
            buf_ranks: spec_buffer_ranks(spec),
            checked_e4m3_sites: e4m3::checked_sites(
                lowered,
                spec,
                mode,
                timeout_ms,
                extra_smt_checks,
            ),
            stores: BTreeMap::new(),
            emitted_tma_tiles: Vec::new(),
            next_bound_id: 10_000,
            next_magic_exp_id: 0,
            budget_exhausted: false,
        }
    }

    fn fresh_bound_id(&mut self) -> u32 {
        let id = self.next_bound_id;
        self.next_bound_id = self.next_bound_id.saturating_add(1);
        id
    }

    fn fresh_magic_exp_sym(&mut self) -> String {
        loop {
            let id = self.next_magic_exp_id;
            self.next_magic_exp_id = self.next_magic_exp_id.saturating_add(1);
            let sym = format!("__vk_magic_exp_{id}");
            if !self.spec.params.iter().any(|p| p.name() == sym) {
                return sym;
            }
        }
    }

    fn expand_linear(&self, e: &LinearExpr, state: &LiftState) -> IdxExpr {
        let raw = IdxExpr::from_linear_expanded(
            e,
            &self.lowered.var_table,
            &self.lowered.buffer_names,
            &self.buf_ranks,
        );
        state.apply_var_substs_idx(&raw)
    }

    fn expand_cmp(&self, c: &LinearCmp, state: &LiftState) -> IdxGuard {
        let raw = idx_guard_from_linear_cmp_expanded(
            c,
            &self.lowered.var_table,
            &self.lowered.buffer_names,
            &self.buf_ranks,
        );
        state.apply_var_substs_guard(&raw)
    }

    fn expand_pred_val(&self, pv: &PredVal, state: &LiftState) -> Option<PredFormula> {
        match pv {
            PredVal::Cmp(c) => Some(PredFormula::Atom(self.expand_cmp(c, state))),
            PredVal::And(a, b) => Some(PredFormula::And(
                Box::new(self.expand_pred_val(a, state)?),
                Box::new(self.expand_pred_val(b, state)?),
            )),
            PredVal::Or(a, b) => Some(PredFormula::Or(
                Box::new(self.expand_pred_val(a, state)?),
                Box::new(self.expand_pred_val(b, state)?),
            )),
            PredVal::Const(_) | PredVal::Opaque { .. } => None,
        }
    }
}

/// Lifts the full CFG starting at block `0`, populating `ctx.stores`.
pub(super) fn lift_cfg_region(cfg: &Cfg, state: &mut LiftState, ctx: &mut LiftCtx<'_>) {
    // Only ranked kernels need floating decision trees. Building those
    // trees for arbitrary reductions would duplicate their subexpressions.
    state.track_topk = ctx
        .spec
        .math
        .iter()
        .any(|n| matches!(n, TensorNode::TopK { .. }));
    if state.track_topk
        || ctx
            .spec
            .math
            .iter()
            .any(|n| matches!(n, TensorNode::Scatter { .. }))
    {
        state.execution = Some(StoreExecution::default());
    }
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
            if let Some(CanonicalLoopShape::FlagAcquireSpin {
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
        if state.track_topk && bb.insts(&ctx.lowered.entry).any(|i| i.opcode == "bar") {
            bitonic::eval_block(bb, state, ctx);
        } else {
            for inst in bb.insts(&ctx.lowered.entry) {
                eval_inst(inst, state, ctx, true);
            }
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
                // If branch predicate is already statically decided under `var_substs`, follow live branch only.
                if let Some(decided) = eval_guard_known(&guard.pred_reg, guard.negated, state) {
                    state.record_path_predicate(&guard.pred_reg, guard.negated == decided);
                    cur = if decided { *target } else { *fallthrough };
                    continue;
                }

                let join = cfg.immediate_postdom(cur).or(stop_bb);
                let mut s_then = state.clone();
                let mut s_else = state.clone();
                record_branch_pred_facts(&mut s_then, &guard.pred_reg, !guard.negated);
                record_branch_pred_facts(&mut s_else, &guard.pred_reg, guard.negated);
                if state.smem_probe_stores.is_some()
                    && !state.pred_cmps.contains_key(&guard.pred_reg)
                    && let Some(fp) = state.float_preds.get(&guard.pred_reg)
                {
                    let then_op = if guard.negated { fp.op.negate() } else { fp.op };
                    let else_op = then_op.negate();
                    s_then
                        .active_float_guards
                        .push((then_op, fp.lhs.clone(), fp.rhs.clone()));
                    s_else
                        .active_float_guards
                        .push((else_op, fp.lhs.clone(), fp.rhs.clone()));
                }
                let is_wg_split = pred_to_idx_guard(&guard.pred_reg, guard.negated, state)
                    .is_some_and(|g| {
                        let wg_v = ctx.lowered.var_table.id_of("warpgroup_id");
                        wg_v.is_some_and(|vid| {
                            g.lhs.terms.contains_key(&IdxAtom::Var(vid))
                                || g.rhs.terms.contains_key(&IdxAtom::Var(vid))
                        })
                    });
                let stores_before_then: BTreeMap<String, usize> = if is_wg_split {
                    ctx.stores
                        .iter()
                        .map(|(k, v)| (k.clone(), v.len()))
                        .collect()
                } else {
                    BTreeMap::new()
                };
                let then_live = walk_region(
                    cfg,
                    *target,
                    join,
                    active_loops,
                    &mut s_then,
                    ctx,
                    depth + 1,
                );
                let mut then_seeded_any = false;
                if is_wg_split && !ctx.budget_exhausted {
                    then_seeded_any = seed_published_tma_tiles(state, &s_then, &mut s_else);
                }
                let stores_before_else: BTreeMap<String, usize> = if is_wg_split {
                    ctx.stores
                        .iter()
                        .map(|(k, v)| (k.clone(), v.len()))
                        .collect()
                } else {
                    BTreeMap::new()
                };
                let else_live = walk_region(
                    cfg,
                    *fallthrough,
                    join,
                    active_loops,
                    &mut s_else,
                    ctx,
                    depth + 1,
                );
                let mut then_live = then_live;
                if is_wg_split && !then_seeded_any && !ctx.budget_exhausted {
                    let mut s_then_retry = state.clone();
                    record_branch_pred_facts(&mut s_then_retry, &guard.pred_reg, !guard.negated);
                    if seed_published_tma_tiles(state, &s_else, &mut s_then_retry) {
                        for (k, v) in &mut ctx.stores {
                            let start = stores_before_then.get(k).copied().unwrap_or(0);
                            let end = stores_before_else.get(k).copied().unwrap_or(start);
                            if end > start && end <= v.len() {
                                v.drain(start..end);
                            }
                        }
                        s_then = s_then_retry;
                        then_live = walk_region(
                            cfg,
                            *target,
                            join,
                            active_loops,
                            &mut s_then,
                            ctx,
                            depth + 1,
                        );
                    }
                }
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
                        *state = join_lift_states(
                            state,
                            &s_then,
                            &s_else,
                            &guard.pred_reg,
                            guard.negated,
                            &pred_label,
                            &ctx.lowered.var_table,
                        );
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

fn seed_published_tma_tiles(pre: &LiftState, prod: &LiftState, dst: &mut LiftState) -> bool {
    let mut seeded = false;
    for (&rid, entries) in &prod.smem {
        let pre_entries = pre.smem.get(&rid);
        for entry in entries {
            if !matches!(entry.content, SmemRegionContent::TmaTile { .. }) {
                continue;
            }
            let already_pre = pre_entries.is_some_and(|pe| pe.iter().any(|p| p == entry));
            if !already_pre {
                let mut cloned = entry.content.clone();
                if let SmemRegionContent::TmaTile { synced, .. } = &mut cloned {
                    *synced = false;
                }
                dst.write_smem_slice(rid, entry.span, cloned);
                seeded = true;
            }
        }
    }
    for stream in &prod.published_tma_streams {
        if !pre.published_tma_streams.contains(stream)
            && !dst.published_tma_streams.contains(stream)
        {
            dst.published_tma_streams.push(stream.clone());
            seeded = true;
        }
    }
    seeded
}

fn subst_idx_vars_simultaneous(expr: &IdxExpr, map: &BTreeMap<u32, IdxExpr>) -> IdxExpr {
    let mut acc = IdxExpr::constant(expr.constant);
    for (atom, &coeff) in &expr.terms {
        match atom {
            IdxAtom::Var(v) => {
                if let Some(repl) = map.get(v) {
                    acc = acc.add(&repl.scale(coeff));
                } else {
                    acc = acc.add(&IdxExpr::var(*v).scale(coeff));
                }
            }
            IdxAtom::Bound(b) => {
                acc = acc.add(&IdxExpr::bound(*b).scale(coeff));
            }
            IdxAtom::FloorDiv(inner, d) => {
                let ni = subst_idx_vars_simultaneous(inner, map);
                acc = acc.add(&ni.floor_div(*d).scale(coeff));
            }
            IdxAtom::FloorMod(inner, d) => {
                let ni = subst_idx_vars_simultaneous(inner, map);
                acc = acc.add(&ni.floor_mod(*d).scale(coeff));
            }
            IdxAtom::LoadInt { buf, coords } => {
                let new_coords: Vec<IdxExpr> = coords
                    .iter()
                    .map(|c| subst_idx_vars_simultaneous(c, map))
                    .collect();
                let mut t = BTreeMap::new();
                t.insert(
                    IdxAtom::LoadInt {
                        buf: buf.clone(),
                        coords: new_coords,
                    },
                    coeff,
                );
                acc = acc.add(&IdxExpr {
                    terms: t,
                    constant: 0,
                });
            }
        }
    }
    acc
}

fn eval_guard_known(pred_reg: &str, negated: bool, state: &LiftState) -> Option<bool> {
    if let Some(&v) = state.known_preds.get(pred_reg) {
        return Some(if negated { !v } else { v });
    }
    if let Some(formula) = state.pred_cmps.get(pred_reg)
        && let Some(v) = formula.eval_const(state)
    {
        return Some(if negated { !v } else { v });
    }
    None
}

fn pred_to_pred_formula(pred_reg: &str, negated: bool, state: &LiftState) -> Option<PredFormula> {
    let base = state.pred_cmps.get(pred_reg)?;
    Some(if negated {
        base.negated()
    } else {
        base.clone()
    })
}

fn pred_to_idx_guard(pred_reg: &str, negated: bool, state: &LiftState) -> Option<IdxGuard> {
    pred_to_pred_formula(pred_reg, negated, state)?
        .as_atom()
        .cloned()
}

fn eval_pred_formula_op(op: Option<&Operand>, state: &LiftState) -> Option<PredFormula> {
    match op {
        Some(Operand::Reg(r) | Operand::Ident(r)) => {
            if let Some(stripped) = r.strip_prefix('!') {
                state.pred_cmps.get(stripped).map(PredFormula::negated)
            } else {
                state.pred_cmps.get(r).cloned()
            }
        }
        _ => None,
    }
}

fn apply_cluster_rank_subst(
    mut rv: RegState,
    sm: &SharedSiteMeta,
    is_cluster_slot_map: bool,
    state: &LiftState,
    vars: &VarTable,
    ctx: &LiftCtx<'_>,
) -> RegState {
    if is_cluster_slot_map {
        return rv;
    }
    if let Some(ref dest_rank_expr) = sm.dest_rank {
        if !state.cluster_synced {
            return RegState::opaque("peer DSMEM mapa load before barrier.cluster.wait");
        }
        let peer_rank = ctx.expand_linear(dest_rank_expr, state);
        if let Some(rank_var) = vars.id_of("cluster_ctarank") {
            rv.expr = subst_var(&rv.expr, rank_var, &peer_rank);
        }
    } else if let Some(rank_var) = vars.id_of("cluster_ctarank")
        && let Some(r) = state.proven_var_const(rank_var)
    {
        rv.expr = subst_var(&rv.expr, rank_var, &IdxExpr::constant(r));
    }
    rv
}

fn join_lift_states(
    pre: &LiftState,
    a: &LiftState,
    b: &LiftState,
    pred_reg: &str,
    negated: bool,
    pred_label: &str,
    vars: &VarTable,
) -> LiftState {
    let mut regs = BTreeMap::new();
    let mut keys = BTreeSet::new();
    keys.extend(a.regs.keys());
    keys.extend(b.regs.keys());
    let formula_opt = pred_to_pred_formula(pred_reg, negated, pre);
    let guard_opt = formula_opt.as_ref().and_then(|f| f.as_atom().cloned());
    let neg_label = pred_label
        .strip_prefix('!')
        .map_or_else(|| format!("!{pred_label}"), str::to_string);

    for k in keys {
        match (a.regs.get(k), b.regs.get(k)) {
            (Some(va), Some(vb))
                if va.expr == vb.expr
                    && va.pack2 == vb.pack2
                    && va.e4m3_load == vb.e4m3_load
                    && va.float_cond == vb.float_cond
                    && va.idx_expr == vb.idx_expr
                    && va.argmax_track == vb.argmax_track =>
            {
                regs.insert(k.clone(), va.clone());
            }
            (Some(va), Some(vb)) => {
                let peer_shift = match (&va.peer_shift, &vb.peer_shift) {
                    (Some((v, d, None)), None) => Some((*v, *d, Some(pred_label.to_string()))),
                    (None, Some((v, d, None))) => Some((*v, *d, Some(neg_label.clone()))),
                    _ => None,
                };
                let joined_expr = if let Some(ref f) = formula_opt {
                    f.build_ite(va.expr.clone(), vb.expr.clone())
                } else {
                    TensorExpr::Opaque(format!("branch join on unmodeled predicate `{pred_label}`"))
                };
                let joined_pack2 = match (&va.pack2, &vb.pack2, &formula_opt) {
                    (Some(pa), Some(pb), Some(f)) => Some(Box::new((
                        f.build_ite(pa.0.clone(), pb.0.clone()),
                        f.build_ite(pa.1.clone(), pb.1.clone()),
                    ))),
                    _ => None,
                };
                let joined_partial_reduce =
                    match (&va.partial_reduce, &vb.partial_reduce, &guard_opt) {
                        (Some(pa), Some(pb), _) if pa == pb => Some(pa.clone()),
                        (Some(pa), Some(pb), Some(g))
                            if pa.kind == pb.kind
                                && pa.reduced_var == pb.reduced_var
                                && pa.base == pb.base =>
                        {
                            if (pa.covered_mask & pb.covered_mask) == pb.covered_mask
                                && pa.covered_mask != pb.covered_mask
                                && pa.valid_guard.as_ref().is_none_or(|vg| vg == g)
                            {
                                Some(PartialReduceState {
                                    valid_guard: Some(g.clone()),
                                    ..pa.clone()
                                })
                            } else if (pb.covered_mask & pa.covered_mask) == pa.covered_mask
                                && pb.covered_mask != pa.covered_mask
                            {
                                let ng = g.negated();
                                if pb.valid_guard.as_ref().is_none_or(|vg| *vg == ng) {
                                    Some(PartialReduceState {
                                        valid_guard: Some(ng),
                                        ..pb.clone()
                                    })
                                } else {
                                    None
                                }
                            } else {
                                None
                            }
                        }
                        (Some(pa), None, Some(g))
                            if pa.valid_guard.as_ref().is_none_or(|vg| vg == g) =>
                        {
                            Some(PartialReduceState {
                                valid_guard: Some(g.clone()),
                                ..pa.clone()
                            })
                        }
                        (None, Some(pb), Some(g)) => {
                            let ng = g.negated();
                            if pb.valid_guard.as_ref().is_none_or(|vg| *vg == ng) {
                                Some(PartialReduceState {
                                    valid_guard: Some(ng),
                                    ..pb.clone()
                                })
                            } else {
                                None
                            }
                        }
                        _ => None,
                    };
                regs.insert(
                    k.clone(),
                    RegState {
                        expr: joined_expr,
                        load_width_bytes: None,
                        e4m3_load: None,
                        pack2: joined_pack2,
                        ldmatrix_frag: None,
                        shfl_bfly_xor: None,
                        partial_reduce: joined_partial_reduce,
                        peer_shift,
                        idx_expr: None,
                        argmax_track: None,
                        float_cond: None,
                        sat01: va.sat01 && vb.sat01,
                        magic_exp_tag: if va.magic_exp_tag == vb.magic_exp_tag {
                            va.magic_exp_tag.clone()
                        } else {
                            None
                        },
                    },
                );
            }
            (Some(_), None) | (None, Some(_)) => {
                regs.insert(
                    k.clone(),
                    RegState::opaque(format!("register `{k}` defined on only one branch")),
                );
            }
            (None, None) => {}
        }
    }

    let mut smem = BTreeMap::new();
    let mut skeys = BTreeSet::new();
    skeys.extend(a.smem.keys());
    skeys.extend(b.smem.keys());
    for &rid in &skeys {
        let pre_list = pre.smem.get(&rid).map(Vec::as_slice).unwrap_or(&[]);
        let a_list = a.smem.get(&rid).map(Vec::as_slice).unwrap_or(&[]);
        let b_list = b.smem.get(&rid).map(Vec::as_slice).unwrap_or(&[]);
        let joined = join_smem_slices(rid, pre_list, a_list, b_list, a, b, vars);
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
    let mut float_preds = BTreeMap::new();
    for (p, fa) in &a.float_preds {
        if b.float_preds.get(p) == Some(fa) {
            float_preds.insert(p.clone(), fa.clone());
        }
    }
    let smem_probe_stores = match (&a.smem_probe_stores, &b.smem_probe_stores) {
        (Some(sa), Some(sb)) => {
            let mut merged = sa.clone();
            let base_len = pre.smem_probe_stores.as_ref().map_or(0, Vec::len);
            if sb.len() > base_len {
                merged.extend_from_slice(&sb[base_len..]);
            }
            Some(merged)
        }
        (Some(sa), None) => Some(sa.clone()),
        (None, Some(sb)) => Some(sb.clone()),
        (None, None) => None,
    };
    let mut published_tma_streams = a.published_tma_streams.clone();
    for s in &b.published_tma_streams {
        if !published_tma_streams.contains(s) {
            published_tma_streams.push(s.clone());
        }
    }
    LiftState {
        track_topk: pre.track_topk,
        regs,
        smem,
        published_tma_streams,
        async_proxy_clean: a.async_proxy_clean && b.async_proxy_clean,
        cluster_synced: a.cluster_synced && b.cluster_synced,
        execution: pre.execution.clone().map(|mut path| {
            // If an arm additionally returned some threads, reaching the join
            // is not guaranteed by the incoming path alone.
            let expected = path.predicates.len() + 1;
            if [a, b].iter().any(|s| {
                s.execution
                    .as_ref()
                    .is_none_or(|p| p.predicates.len() != expected)
            }) {
                path.predicates.push(None);
            }
            path
        }),
        known_preds: pre.known_preds.clone(),
        known_cmps: pre.known_cmps.clone(),
        pred_cmps,
        float_preds,
        active_float_guards: pre.active_float_guards.clone(),
        smem_probe_stores,
        var_substs: pre.var_substs.clone(),
    }
}

fn is_warp_leader_warpid_write(
    content: &SmemRegionContent,
    branch_state: &LiftState,
    vars: &VarTable,
) -> bool {
    let SmemRegionContent::ThreadArray1D { writer_var, .. } = content else {
        return false;
    };
    let Some(warp_id) = vars.id_of("warpid") else {
        return false;
    };
    *writer_var == warp_id
        && branch_state.is_warp_leader_path(vars)
        && branch_state.tightest_upper_bound(warp_id).is_none()
}

fn subst_thread_array_entry(
    (off, w, expr, pack2): &ThreadArrayEntry,
    var_id: u32,
    repl: &IdxExpr,
) -> ThreadArrayEntry {
    let new_off = off.subst_var(var_id, repl);
    let new_expr = subst_var(expr, var_id, repl);
    let new_pack2 = pack2
        .as_ref()
        .map(|p| Box::new((subst_var(&p.0, var_id, repl), subst_var(&p.1, var_id, repl))));
    (new_off, *w, new_expr, new_pack2)
}

fn expand_thread_array_entry_on_var(
    entry: &ThreadArrayEntry,
    var_id: u32,
    values: &[i64],
    vars: &VarTable,
) -> Vec<ThreadArrayEntry> {
    let derived_div_mods: Vec<(i64, u32, u32)> = vars
        .div_mod_entries()
        .iter()
        .filter_map(|(dividend, d, q_id, r_id)| {
            let idx = IdxExpr::from_linear(dividend);
            (idx.single_var_affine() == Some((var_id, 1, 0)) && *d > 0)
                .then_some((*d, *q_id, *r_id))
        })
        .collect();
    let mut out = Vec::with_capacity(values.len());
    for &val in values {
        let mut cur = subst_thread_array_entry(entry, var_id, &IdxExpr::constant(val));
        for &(d, q_id, r_id) in &derived_div_mods {
            cur = subst_thread_array_entry(&cur, q_id, &IdxExpr::constant(val.div_euclid(d)));
            cur = subst_thread_array_entry(&cur, r_id, &IdxExpr::constant(val.rem_euclid(d)));
        }
        cur.0 = cur.0.normalize_atomic(vars);
        out.push(cur);
    }
    out
}

fn specialize_wg_multi_thread_array(
    content: &SmemRegionContent,
    branch_state: &LiftState,
    vars: &VarTable,
) -> Option<SmemRegionContent> {
    let SmemRegionContent::MultiThreadArrayND {
        entries,
        swizzle,
        tma_swizzle_row_ok,
        synced,
    } = content
    else {
        return None;
    };
    let wg_var = vars.id_of("warpgroup_id")?;
    let target = IdxExpr::var(wg_var);
    let wg_constrained = branch_state.proven_var_const(wg_var).is_some()
        || branch_state
            .known_cmps
            .iter()
            .any(|c| c.lhs == target || c.rhs == target);
    let sub_wg_vars: Vec<u32> = [
        "tid.x",
        "tid.y",
        "tid.z",
        "laneid",
        "warpid",
        "wg_warp",
        "lane_group",
        "lane_bit0",
        "lane_bit1",
        "lane_bit2",
        "lane_bit3",
        "lane_bit4",
    ]
    .iter()
    .filter_map(|name| vars.id_of(name))
    .collect();
    let has_sub_wg_guard = branch_state.known_cmps.iter().any(|c| {
        sub_wg_vars.iter().any(|&sv| {
            let a = IdxAtom::Var(sv);
            c.lhs.terms.contains_key(&a) || c.rhs.terms.contains_key(&a)
        })
    });
    if !wg_constrained || has_sub_wg_guard {
        return None;
    }

    let surviving_wgs: Vec<i64> = if let Some(wg_val) = branch_state.proven_var_const(wg_var) {
        vec![wg_val]
    } else {
        let (lo, hi) = vars.var_bounds(wg_var)?;
        let constraints: Vec<(CmpOp, i64)> = branch_state
            .known_cmps
            .iter()
            .filter_map(|c| {
                if c.lhs == target
                    && let Some(v) = c.rhs.as_const()
                {
                    Some((c.op, v))
                } else if c.rhs == target
                    && let Some(v) = c.lhs.as_const()
                {
                    Some((flip_cmp_op(c.op), v))
                } else {
                    None
                }
            })
            .collect();
        let vals = filter_finite_domain_values(lo, hi, 16, &constraints)?;
        if vals.is_empty() {
            return None;
        }
        vals
    };

    let entries_free_of_wg = entries.iter().all(|(off, _, expr, pack2)| {
        !idx_mentions_var(off, wg_var)
            && !expr_mentions_var(expr, wg_var)
            && pack2.as_ref().is_none_or(|p| {
                !expr_mentions_var(&p.0, wg_var) && !expr_mentions_var(&p.1, wg_var)
            })
    });
    if entries_free_of_wg {
        return Some(content.clone());
    }

    let mut spec_entries = Vec::with_capacity(entries.len().saturating_mul(surviving_wgs.len()));
    for entry in entries {
        for expanded in expand_thread_array_entry_on_var(entry, wg_var, &surviving_wgs, vars) {
            if !spec_entries.contains(&expanded) {
                spec_entries.push(expanded);
            }
        }
    }
    Some(SmemRegionContent::MultiThreadArrayND {
        entries: spec_entries,
        swizzle: *swizzle,
        tma_swizzle_row_ok: *tma_swizzle_row_ok,
        synced: *synced,
    })
}

fn join_single_smem_pair(
    rid: u32,
    pre_entry: Option<&SmemSliceEntry>,
    ea: &SmemSliceEntry,
    eb: &SmemSliceEntry,
    a: &LiftState,
    b: &LiftState,
    vars: &VarTable,
) -> SmemSliceEntry {
    let span = ea.span.union_with(&eb.span);
    let sa = &ea.content;
    let sb = &eb.content;
    let pre_content = pre_entry.map(|p| &p.content);
    let content = if sa == sb
        || (pre_content == Some(sb)
            && matches!(
                sa,
                SmemRegionContent::TmaTile { .. } | SmemRegionContent::SmemTile2D(_)
            )) {
        sa.clone()
    } else if pre_content == Some(sa)
        && matches!(
            sb,
            SmemRegionContent::TmaTile { .. } | SmemRegionContent::SmemTile2D(_)
        )
    {
        sb.clone()
    } else if pre_content == Some(sb)
        && let SmemRegionContent::ThreadArray1D {
            writer_var,
            stride_bytes,
            base_bytes,
            expr,
            pack2,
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
            pack2: pack2.clone(),
            valid_lt: narrowed,
            synced: *synced,
        }
    } else if pre_content == Some(sa)
        && let SmemRegionContent::ThreadArray1D {
            writer_var,
            stride_bytes,
            base_bytes,
            expr,
            pack2,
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
            pack2: pack2.clone(),
            valid_lt: narrowed,
            synced: *synced,
        }
    } else if let (SmemRegionContent::SmemTile2D(ta), SmemRegionContent::SmemTile2D(tb)) = (sa, sb)
        && ta.half_tile_dst_offset.is_some()
        && ta.buf == tb.buf
        && ta.row_origin == tb.row_origin
        && ta.col_origin == tb.col_origin
        && ta.half_tile_dst_offset == tb.half_tile_dst_offset
        && ta.swizzle == tb.swizzle
        && ta.swizzle_row_bytes == tb.swizzle_row_bytes
        && ta.half_tile_swizzle_row == tb.half_tile_swizzle_row
    {
        SmemRegionContent::SmemTile2D(SmemTile2D {
            half_tile_mask: ta.half_tile_mask | tb.half_tile_mask,
            synced: ta.synced && tb.synced,
            ..ta.clone()
        })
    } else if pre_content == Some(sb)
        && let Some(spec_mta) = specialize_wg_multi_thread_array(sa, a, vars)
    {
        spec_mta
    } else if pre_content == Some(sa)
        && let Some(spec_mta) = specialize_wg_multi_thread_array(sb, b, vars)
    {
        spec_mta
    } else if let (
        Some(SmemRegionContent::MultiThreadArrayND {
            entries: ea_entries,
            swizzle: sw_a,
            tma_swizzle_row_ok: row_ok_a,
            synced: sync_a,
        }),
        Some(SmemRegionContent::MultiThreadArrayND {
            entries: eb_entries,
            swizzle: sw_b,
            tma_swizzle_row_ok: row_ok_b,
            synced: sync_b,
        }),
    ) = (
        specialize_wg_multi_thread_array(sa, a, vars),
        specialize_wg_multi_thread_array(sb, b, vars),
    ) && sw_a == sw_b
        && vars
            .id_of("warpgroup_id")
            .is_some_and(|wg| a.proven_var_const(wg) != b.proven_var_const(wg))
    {
        let mut merged = ea_entries;
        for entry in eb_entries {
            if !merged.contains(&entry) {
                merged.push(entry);
            }
        }
        SmemRegionContent::MultiThreadArrayND {
            entries: merged,
            swizzle: sw_a,
            tma_swizzle_row_ok: row_ok_a && row_ok_b,
            synced: sync_a && sync_b,
        }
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
    vars: &VarTable,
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
            rid, pre_match, &a_list[0], &b_list[0], a, b, vars,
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
                if !pre_overlaps
                    && let Some(spec_mta) = specialize_wg_multi_thread_array(&ea.content, a, vars)
                {
                    out.push(SmemSliceEntry {
                        span: ea.span,
                        content: spec_mta,
                    });
                } else if !pre_overlaps
                    && (ea.content.is_elect_one_producer()
                        || matches!(ea.content, SmemRegionContent::SmemTile2D(_))
                        || is_warp_leader_warpid_write(&ea.content, a, vars))
                {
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
                out.push(join_single_smem_pair(rid, pre_entry, ea, eb, a, b, vars));
            }
            _ => {
                if comp_a.len() == 1
                    && comp_b.iter().all(|&bi| pre_list.contains(&b_list[bi]))
                    && let Some(spec_mta) =
                        specialize_wg_multi_thread_array(&a_list[comp_a[0]].content, a, vars)
                {
                    out.push(SmemSliceEntry {
                        span: a_list[comp_a[0]].span,
                        content: spec_mta,
                    });
                } else if comp_b.len() == 1
                    && comp_a.iter().all(|&ai| pre_list.contains(&a_list[ai]))
                    && let Some(spec_mta) =
                        specialize_wg_multi_thread_array(&b_list[comp_b[0]].content, b, vars)
                {
                    out.push(SmemSliceEntry {
                        span: b_list[comp_b[0]].span,
                        content: spec_mta,
                    });
                } else {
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
    }

    for j in 0..b_list.len() {
        if used_b[j] {
            continue;
        }
        let eb = &b_list[j];
        let pre_overlaps = pre_list.iter().any(|p| p.span.overlaps(&eb.span));
        if !pre_overlaps
            && let Some(spec_mta) = specialize_wg_multi_thread_array(&eb.content, b, vars)
        {
            out.push(SmemSliceEntry {
                span: eb.span,
                content: spec_mta,
            });
        } else if !pre_overlaps
            && (eb.content.is_elect_one_producer()
                || matches!(eb.content, SmemRegionContent::SmemTile2D(_))
                || is_warp_leader_warpid_write(&eb.content, b, vars))
        {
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

fn record_branch_pred_facts(st: &mut LiftState, pred_reg: &str, truth: bool) {
    st.record_path_predicate(pred_reg, !truth);
    st.known_preds.insert(pred_reg.to_string(), truth);
    let Some(base_formula) = st.pred_cmps.get(pred_reg).cloned() else {
        return;
    };
    let active_formula = if truth {
        base_formula
    } else {
        base_formula.negated()
    };
    let Some(conjuncts) = active_formula.as_conjunction() else {
        return;
    };
    for active_cmp in conjuncts {
        st.known_cmps.push(active_cmp.clone());
        let implied_updates: Vec<(String, bool)> = st
            .pred_cmps
            .iter()
            .filter(|(other_p, _)| other_p.as_str() != pred_reg)
            .filter_map(|(other_p, other_f)| {
                other_f.as_atom().and_then(|other_cmp| {
                    idx_guard_implies_other(&active_cmp, other_cmp)
                        .map(|imp| (other_p.clone(), imp))
                })
            })
            .collect();
        for (other_p, implied) in implied_updates {
            st.known_preds.insert(other_p, implied);
        }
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
    if let Some(path) = &mut state.execution {
        path.loop_headers.push(header);
    }
    let num_cmps = state.known_cmps.len();
    if state.track_topk
        && matches!(
            cfg.loop_shapes.get(&header),
            Some(CanonicalLoopShape::PreTested { .. })
        )
        && let Some(cmp) = &hdr_meta.cond
    {
        let g = ctx.expand_cmp(cmp, state);
        state.known_cmps.push(g);
    }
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
    state.known_cmps.truncate(num_cmps);
    if let Some(path) = &mut state.execution {
        path.loop_headers.pop();
    }
}

/// Verified affine trip range `(iv_var_id, lo_idx, hi_idx, step)` extracted from `LoopHeaderMeta`.
#[derive(Clone, Debug)]
struct LoopTripRange {
    iv_var: u32,
    lo: IdxExpr,
    hi: IdxExpr,
    step: i64,
}

fn extract_loop_trip_range(
    hdr: &LoopHeaderMeta,
    state: &LiftState,
    ctx: &LiftCtx<'_>,
) -> Option<LoopTripRange> {
    let cond = hdr.cond.as_ref()?;
    let cond_g = ctx.expand_cmp(cond, state);
    for (init_e, step, iv_id) in hdr.induction_vars.values() {
        if *step <= 0 {
            continue;
        }
        let lo = ctx.expand_linear(init_e, state);
        let Some((lhs_vid, 1, lhs_c)) = cond_g.lhs.single_var_affine() else {
            continue;
        };
        if lhs_vid != *iv_id || (lhs_c != 0 && lhs_c != *step) {
            continue;
        }
        let rhs_adj = match cond_g.op {
            CmpOp::Lt => 0i64,
            CmpOp::Le => 1i64,
            _ => continue,
        };
        let hi = cond_g.rhs.add(&IdxExpr::constant(rhs_adj));
        if hi.mentions_bound(*iv_id) {
            continue;
        }
        return Some(LoopTripRange {
            iv_var: *iv_id,
            lo,
            hi,
            step: *step,
        });
    }
    None
}

fn idx_mentions_var(expr: &IdxExpr, vid: u32) -> bool {
    expr.terms.keys().any(|atom| match atom {
        IdxAtom::Var(v) => *v == vid,
        IdxAtom::Bound(_) => false,
        IdxAtom::FloorDiv(inner, _) | IdxAtom::FloorMod(inner, _) => idx_mentions_var(inner, vid),
        IdxAtom::LoadInt { coords, .. } => coords.iter().any(|c| idx_mentions_var(c, vid)),
    })
}

fn tma_tile_mentions_var(content: &SmemRegionContent, vid: u32) -> bool {
    let SmemRegionContent::TmaTile {
        coords,
        linear_row_col,
        smem_base,
        ..
    } = content
    else {
        return false;
    };
    idx_mentions_var(smem_base, vid)
        || coords.iter().any(|c| idx_mentions_var(c, vid))
        || linear_row_col
            .as_ref()
            .is_some_and(|(r, c)| idx_mentions_var(r, vid) || idx_mentions_var(c, vid))
}

fn subst_tma_tile(
    content: &SmemRegionContent,
    map: &BTreeMap<u32, IdxExpr>,
) -> Option<SmemRegionContent> {
    let SmemRegionContent::TmaTile {
        buf,
        coords,
        linear_row_col,
        box_dims,
        elem_bytes,
        tile_bytes,
        smem_base,
        swizzle,
        ..
    } = content
    else {
        return None;
    };
    Some(SmemRegionContent::TmaTile {
        buf: buf.clone(),
        coords: coords
            .iter()
            .map(|c| subst_idx_vars_simultaneous(c, map))
            .collect(),
        linear_row_col: linear_row_col.as_ref().map(|(r, c)| {
            (
                subst_idx_vars_simultaneous(r, map),
                subst_idx_vars_simultaneous(c, map),
            )
        }),
        box_dims: box_dims.clone(),
        elem_bytes: *elem_bytes,
        tile_bytes: *tile_bytes,
        smem_base: subst_idx_vars_simultaneous(smem_base, map),
        swizzle: *swizzle,
        synced: false,
    })
}

fn instantiate_published_tma_streams_for_loop(
    streams: &[PublishedTmaStream],
    tr: &LoopTripRange,
    hdr_meta: &LoopHeaderMeta,
    vars: &VarTable,
) -> Vec<(u32, SmemRegionContent)> {
    let tr_lo = tr.lo.normalize_atomic(vars);
    let tr_hi = tr.hi.normalize_atomic(vars);
    let mut out = Vec::new();
    for s in streams {
        if s.prod_iv_step != tr.step
            || s.prod_iv_lo.normalize_atomic(vars) != tr_lo
            || s.prod_iv_hi.normalize_atomic(vars) != tr_hi
        {
            continue;
        }
        let mut map = BTreeMap::new();
        map.insert(s.prod_iv_var, IdxExpr::var(tr.iv_var));
        let mut all_rings_matched = true;
        for &(p_var, p_mod, p_init) in &s.prod_ring_vars {
            if let Some((c_vars, _, _)) = hdr_meta
                .ring_cycles
                .iter()
                .find(|(cv, m, i0)| !cv.is_empty() && *m == p_mod && *i0 == p_init)
            {
                map.insert(p_var, IdxExpr::var(c_vars[0]));
            } else {
                all_rings_matched = false;
                break;
            }
        }
        if !all_rings_matched {
            continue;
        }
        if let Some(inst_tile) = subst_tma_tile(&s.tile, &map) {
            out.push((s.region_id, inst_tile));
        }
    }
    out
}

fn seed_tma_tiles_into_state(
    tiles: &[(u32, SmemRegionContent)],
    state: &mut LiftState,
    vars: &VarTable,
) {
    for (rid, tile) in tiles {
        let Some(concrete_tile) = subst_tma_tile(tile, &state.var_substs) else {
            continue;
        };
        if let SmemRegionContent::TmaTile {
            ref smem_base,
            tile_bytes,
            swizzle,
            ..
        } = concrete_tile
        {
            let span = compute_affine_span(smem_base, tile_bytes, vars, swizzle);
            state.write_smem_slice(*rid, span, concrete_tile);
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

    let trip = extract_loop_trip_range(hdr_meta, state, ctx);

    let loop_has_mbarrier_spin = cfg.loops.get(&header).is_some_and(|nodes| {
        nodes.iter().any(|&b| {
            matches!(
                cfg.loop_shapes.get(&b),
                Some(CanonicalLoopShape::MbarrierSpin { .. })
            )
        })
    });
    let consumer_tma_streams: Vec<(u32, SmemRegionContent)> =
        if loop_has_mbarrier_spin && !state.published_tma_streams.is_empty() {
            trip.as_ref()
                .map(|tr| {
                    instantiate_published_tma_streams_for_loop(
                        &state.published_tma_streams,
                        tr,
                        hdr_meta,
                        &ctx.lowered.var_table,
                    )
                })
                .unwrap_or_default()
        } else {
            Vec::new()
        };

    // 1. `N`-stage ring-buffered / double-buffered loop lifting (e.g. 2/3/4-stage `cp.async` or
    //    warp-specialized `mbarrier` TMA ring GEMM).
    if !hdr_meta.ring_cycles.is_empty()
        && let Some(ref tr) = trip
        && let Some(ring_state) = try_lift_ring_buffered_loop(
            cfg,
            header,
            hdr_meta,
            tr,
            &inner_loops,
            state,
            &consumer_tma_streams,
            ctx,
            depth,
        )
    {
        *state = ring_state;
        return Some(exit_bb);
    }

    let pre = state.clone();
    let mut probe_ctx = LiftCtx {
        lowered: ctx.lowered,
        spec: ctx.spec,
        buf_ranks: ctx.buf_ranks.clone(),
        checked_e4m3_sites: ctx.checked_e4m3_sites.clone(),
        stores: BTreeMap::new(),
        emitted_tma_tiles: Vec::new(),
        next_bound_id: ctx.next_bound_id,
        next_magic_exp_id: ctx.next_magic_exp_id,
        budget_exhausted: false,
    };

    // Standard 2-pass symbolic loop body evaluation.
    let mut s1 = pre.clone();
    if !consumer_tma_streams.is_empty() {
        seed_tma_tiles_into_state(&consumer_tma_streams, &mut s1, &ctx.lowered.var_table);
    }
    walk_loop_body_once(
        cfg,
        header,
        hdr_meta,
        &inner_loops,
        &mut s1,
        &mut probe_ctx,
        depth,
    );
    let emitted_tma_in_s1 = std::mem::take(&mut probe_ctx.emitted_tma_tiles);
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
    ctx.next_bound_id = probe_ctx.next_bound_id;
    if probe_ctx.budget_exhausted {
        ctx.budget_exhausted = true;
        return None;
    }

    let mut next_state = s1.clone();
    if !emitted_tma_in_s1.is_empty()
        && let Some(ref tr) = trip
    {
        for (rid, mut tile) in emitted_tma_in_s1 {
            if let SmemRegionContent::TmaTile { synced, .. } = &mut tile {
                *synced = false;
            }
            let prod_ring_vars: Vec<(u32, i64, i64)> = hdr_meta
                .ring_cycles
                .iter()
                .filter_map(|(cv, m, i0)| {
                    let v = *cv.first()?;
                    tma_tile_mentions_var(&tile, v).then_some((v, *m, *i0))
                })
                .collect();
            let stream = PublishedTmaStream {
                region_id: rid,
                tile,
                prod_iv_var: tr.iv_var,
                prod_iv_lo: tr.lo.clone(),
                prod_iv_hi: tr.hi.clone(),
                prod_iv_step: tr.step,
                prod_ring_vars,
            };
            if !next_state.published_tma_streams.contains(&stream) {
                next_state.published_tma_streams.push(stream);
            }
        }
    }
    let mut all_regs = BTreeSet::new();
    all_regs.extend(pre.regs.keys());
    all_regs.extend(s1.regs.keys());
    all_regs.extend(s2.regs.keys());

    let has_packed_load = !ctx.checked_e4m3_sites.is_empty()
        && cfg.loops.get(&header).is_some_and(|blocks| {
            let insts = || {
                blocks
                    .iter()
                    .flat_map(|&b| cfg.blocks[b].insts(&ctx.lowered.entry))
            };
            insts().any(|i| ctx.checked_e4m3_sites.contains(&i.site_id))
                && insts().any(|i| i.opcode == "cvt" && i.modifiers == ["rn", "f16x2", "e4m3x2"])
        });
    let mut has_unlifted_recurrence = false;

    for reg in all_regs {
        let pv = pre.regs.get(reg);
        let (Some(r1), Some(r2)) = (s1.regs.get(reg), s2.regs.get(reg)) else {
            continue;
        };

        if r1.expr == r2.expr
            && r1.argmax_track == r2.argmax_track
            && r1.pack2 == r2.pack2
            && r1.e4m3_load == r2.e4m3_load
            && r1.float_cond == r2.float_cond
            && r1.idx_expr == r2.idx_expr
        {
            next_state.regs.insert(reg.clone(), r2.clone());
            continue;
        }

        // Additive recurrence: `r2 == Add(r1, step)` or `Fma(a, b, r1)`.
        if let Some(step_e) = extract_additive_step(&r1.expr, &r2.expr)
            && has_opaque(&r1.expr).is_none()
            && has_opaque(&step_e).is_none()
            && let Some(ref tr) = trip
        {
            let bid = ctx.fresh_bound_id();
            let body = subst_var(&step_e, tr.iv_var, &IdxExpr::bound(bid));
            // A peeled first element gives the denominator of an exponential
            // normalization a strictly positive seed, even before the first trip.
            let peeled = state.track_topk
                && direct_ranked_loop(ctx.lowered, header, tr)
                && tr.step == 1
                && tr.lo.as_const() == Some(1)
                && provably_idx_ge(
                    &tr.hi,
                    &tr.lo,
                    &pre.known_cmps,
                    &ctx.lowered.var_table,
                    ctx.spec,
                )
                && pv.is_some_and(|p| p.expr == subst_var(&step_e, tr.iv_var, &IdxExpr::zero()));
            let sum = TensorExpr::Reduce {
                kind: ExprReduceKind::Sum,
                bound_id: bid,
                lo: if peeled {
                    IdxExpr::zero()
                } else {
                    tr.lo.clone()
                },
                hi: tr.hi.clone(),
                step: tr.step,
                body: Box::new(body),
            };
            let folded = match pv {
                _ if peeled => sum,
                None => sum,
                Some(p) if matches!(&p.expr, TensorExpr::Const(c) if c.is_zero()) => sum,
                Some(p) => expr_add(p.expr.clone(), sum),
            };
            next_state
                .regs
                .insert(reg.clone(), RegState::from_expr(folded));
            continue;
        }

        // Ranked extrema must also prove initialization and tie policy;
        // those are handled by the paired transition below.
        // Max recurrence: `r2 == Max(r1, step)`.
        if !state.track_topk
            && let Some(step_e) = extract_binary_step(&r1.expr, &r2.expr, BinaryMathOp::Max)
            && has_opaque(&r1.expr).is_none()
            && has_opaque(&step_e).is_none()
            && let Some(ref tr) = trip
        {
            let bid = ctx.fresh_bound_id();
            let body = subst_var(&step_e, tr.iv_var, &IdxExpr::bound(bid));
            next_state.regs.insert(
                reg.clone(),
                RegState::from_expr(TensorExpr::Reduce {
                    kind: ExprReduceKind::Max,
                    bound_id: bid,
                    lo: tr.lo.clone(),
                    hi: tr.hi.clone(),
                    step: tr.step,
                    body: Box::new(body),
                }),
            );
            continue;
        }

        // Min recurrence: `r2 == Min(r1, step)`.
        if !state.track_topk
            && let Some(step_e) = extract_binary_step(&r1.expr, &r2.expr, BinaryMathOp::Min)
            && has_opaque(&r1.expr).is_none()
            && has_opaque(&step_e).is_none()
            && let Some(ref tr) = trip
        {
            let bid = ctx.fresh_bound_id();
            let body = subst_var(&step_e, tr.iv_var, &IdxExpr::bound(bid));
            next_state.regs.insert(
                reg.clone(),
                RegState::from_expr(TensorExpr::Reduce {
                    kind: ExprReduceKind::Min,
                    bound_id: bid,
                    lo: tr.lo.clone(),
                    hi: tr.hi.clone(),
                    step: tr.step,
                    body: Box::new(body),
                }),
            );
            continue;
        }

        // Changing address temporaries in vector reductions are not recurrences.
        // Do not expose a probe iteration's scratch value after the loop.
        if has_packed_load && pv.is_none() && e4m3::is_loop_scratch(ctx.lowered, header, reg) {
            next_state.regs.remove(reg);
            continue;
        }
        has_unlifted_recurrence = true;
        next_state.regs.insert(
            reg.clone(),
            RegState::opaque(format!("unliftable loop recurrence on `{reg}`")),
        );
    }

    // Coupled score/index recurrence, including rank-zero ArgMax.
    if state.track_topk
        && let Some(ref tr) = trip
    {
        if has_unlifted_recurrence
            && let Some(reg_topk) = try_lift_register_topk_loop(
                cfg,
                header,
                hdr_meta,
                tr,
                &inner_loops,
                &pre,
                &s1,
                &mut probe_ctx,
                depth,
            )
        {
            let bid = ctx.fresh_bound_id();
            let body = subst_var(&reg_topk.body, tr.iv_var, &IdxExpr::bound(bid));
            let mut lifted_regs = BTreeSet::new();
            if tr.step != 1
                && let Some(ir) = &reg_topk.idx_regs[0]
                && let Some((val, idx)) = ArgMaxTrack::seed(
                    &reg_topk,
                    tr.iv_var,
                    tr.step,
                    bid,
                    &pre,
                    &ctx.lowered.var_table,
                )
            {
                next_state.regs.insert(reg_topk.val_regs[0].clone(), val);
                next_state.regs.insert(ir.clone(), idx);
            } else if reg_topk.val_regs.len() == 1
                && reg_topk.tie_break == TopKTieBreak::LowerIndex
                && tr.step == 1
            {
                let expr = |kind, body| {
                    RegState::from_expr(TensorExpr::Reduce {
                        kind,
                        bound_id: bid,
                        lo: reg_topk.lo.clone(),
                        hi: reg_topk.hi.clone(),
                        step: 1,
                        body: Box::new(body),
                    })
                };
                next_state.regs.insert(
                    reg_topk.val_regs[0].clone(),
                    expr(
                        if reg_topk.largest {
                            ExprReduceKind::Max
                        } else {
                            ExprReduceKind::Min
                        },
                        body.clone(),
                    ),
                );
                if let Some(ir) = &reg_topk.idx_regs[0] {
                    next_state.regs.insert(
                        ir.clone(),
                        expr(
                            ExprReduceKind::ArgMax,
                            if reg_topk.largest {
                                body
                            } else {
                                expr_neg(body)
                            },
                        ),
                    );
                }
            } else if tr.step == 1 {
                for (rank_i, vr) in reg_topk.val_regs.iter().enumerate() {
                    lifted_regs.insert(vr.clone());
                    next_state.regs.insert(
                        vr.clone(),
                        RegState::from_expr(TensorExpr::TopK {
                            output: TopKOutputKind::Value,
                            largest: reg_topk.largest,
                            tie_break: reg_topk.tie_break,
                            bound_id: bid,
                            lo: reg_topk.lo.clone(),
                            hi: reg_topk.hi.clone(),
                            rank: IdxExpr::constant(rank_i as i64),
                            body: Box::new(body.clone()),
                        }),
                    );
                }
                for (rank_i, opt_ir) in reg_topk.idx_regs.iter().enumerate() {
                    if let Some(ir) = opt_ir {
                        lifted_regs.insert(ir.clone());
                        next_state.regs.insert(
                            ir.clone(),
                            RegState::from_expr(TensorExpr::TopK {
                                output: TopKOutputKind::Index,
                                largest: reg_topk.largest,
                                tie_break: reg_topk.tie_break,
                                bound_id: bid,
                                lo: reg_topk.lo.clone(),
                                hi: reg_topk.hi.clone(),
                                rank: IdxExpr::constant(rank_i as i64),
                                body: Box::new(body.clone()),
                            }),
                        );
                    }
                }
            }
            if next_state
                .regs
                .iter()
                .all(|(r, rv)| lifted_regs.contains(r) || has_opaque(&rv.expr).is_none())
            {
                has_unlifted_recurrence = false;
            }
        }

        if tr.step == 1
            && let Some(smem_topk) = try_lift_smem_topk_loop(
                cfg,
                header,
                hdr_meta,
                tr,
                &inner_loops,
                &pre,
                &mut probe_ctx,
                depth,
            )
        {
            let vars = &ctx.lowered.var_table;
            // The validated nested counted loops have no side exits. The
            // insertion and shift predicates guard only the shared updates,
            // not execution of subsequent output stores.
            next_state.execution = pre.execution.clone();
            let owner_tid_const = vars.id_of("tid.x").and_then(|v| pre.proven_var_const(v));
            let bid = ctx.fresh_bound_id();
            let body = subst_var(&smem_topk.body, tr.iv_var, &IdxExpr::bound(bid));
            let best_span = smem_topk
                .cap
                .as_const()
                .map(|c| {
                    SmemSpan::bytes(smem_topk.best_base, c.saturating_mul(smem_topk.best_stride))
                })
                .unwrap_or_else(SmemSpan::whole);
            next_state.write_smem_slice(
                smem_topk.best_region,
                best_span,
                SmemRegionContent::TopKArray {
                    output: TopKOutputKind::Value,
                    largest: smem_topk.largest,
                    tie_break: smem_topk.tie_break,
                    bound_id: bid,
                    lo: smem_topk.lo.clone(),
                    hi: smem_topk.hi.clone(),
                    cap: smem_topk.cap.clone(),
                    body: body.clone(),
                    stride_bytes: smem_topk.best_stride,
                    base_bytes: smem_topk.best_base,
                    owner_tid_const,
                    synced: false,
                },
            );
            if let Some((out_rid, out_base, out_stride)) = smem_topk.out_region {
                let out_span = smem_topk
                    .cap
                    .as_const()
                    .map(|c| SmemSpan::bytes(out_base, c.saturating_mul(out_stride)))
                    .unwrap_or_else(SmemSpan::whole);
                next_state.write_smem_slice(
                    out_rid,
                    out_span,
                    SmemRegionContent::TopKArray {
                        output: TopKOutputKind::Index,
                        largest: smem_topk.largest,
                        tie_break: smem_topk.tie_break,
                        bound_id: bid,
                        lo: smem_topk.lo,
                        hi: smem_topk.hi,
                        cap: smem_topk.cap,
                        body,
                        stride_bytes: out_stride,
                        base_bytes: out_base,
                        owner_tid_const,
                        synced: false,
                    },
                );
            }
            has_unlifted_recurrence = false;
        }
    }

    // 2. Bounded constant micro-loop unrolling (`trip_count <= 32`) ONLY when the loop body
    //    indexes memory / shared memory / `ldmatrix` / `mma` (pure scalar non-linear recurrences
    //    must fail closed as `Opaque` / `Inconclusive`).
    let touches_mem_or_mma = cfg.loops.get(&header).is_some_and(|nodes| {
        nodes.iter().any(|&b| {
            cfg.blocks[b].insts(&ctx.lowered.entry).any(|i| {
                matches!(
                    i.opcode.as_str(),
                    "ld" | "st" | "cp" | "ldmatrix" | "stmatrix" | "mma" | "wgmma" | "atom" | "red"
                )
            })
        })
    });
    if has_unlifted_recurrence
        && touches_mem_or_mma
        && let Some(ref tr) = trip
        && let (Some(lo_c), Some(hi_c)) = (tr.lo.as_const(), tr.hi.as_const())
        && tr.step > 0
        && hi_c > lo_c
    {
        let trips = (hi_c - lo_c + tr.step - 1) / tr.step;
        if trips <= 32 {
            let mut unroll_state = pre;
            for t in 0..trips {
                let cur_iv = lo_c + t * tr.step;
                unroll_state
                    .var_substs
                    .insert(tr.iv_var, IdxExpr::constant(cur_iv));
                walk_loop_body_once(
                    cfg,
                    header,
                    hdr_meta,
                    &inner_loops,
                    &mut unroll_state,
                    ctx,
                    depth,
                );
                if ctx.budget_exhausted {
                    return None;
                }
            }
            unroll_state.var_substs.remove(&tr.iv_var);
            *state = unroll_state;
            return Some(exit_bb);
        }
    }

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

/// Inductively lifts an `N`-stage ring-buffered or 2-stage double-buffered loop by running
/// `N + 1` concrete stage passes (`t = 0 ..= N`), verifying every prologue stage and wraparound
/// replenishment write matches a single affine-shifted template `step(Bound(bid))`.
#[allow(clippy::too_many_arguments)]
fn try_lift_ring_buffered_loop(
    cfg: &Cfg,
    header: usize,
    hdr_meta: &LoopHeaderMeta,
    tr: &LoopTripRange,
    inner_loops: &BTreeSet<usize>,
    pre: &LiftState,
    consumer_tma_streams: &[(u32, SmemRegionContent)],
    ctx: &mut LiftCtx<'_>,
    depth: usize,
) -> Option<LiftState> {
    let max_mod = hdr_meta
        .ring_cycles
        .iter()
        .map(|(_, m, _)| *m)
        .max()
        .unwrap_or(2);
    if !(2..=16).contains(&max_mod) {
        return None;
    }
    let n_probes = (max_mod as usize) + 1;
    let mut probe_ctx = LiftCtx {
        lowered: ctx.lowered,
        spec: ctx.spec,
        buf_ranks: ctx.buf_ranks.clone(),
        checked_e4m3_sites: ctx.checked_e4m3_sites.clone(),
        stores: BTreeMap::new(),
        emitted_tma_tiles: Vec::new(),
        next_bound_id: ctx.next_bound_id,
        next_magic_exp_id: ctx.next_magic_exp_id,
        budget_exhausted: false,
    };

    let mut cur = pre.clone();
    let mut states: Vec<LiftState> = Vec::with_capacity(n_probes + 1);
    states.push(cur.clone());

    let base_known_cmps_len = cur.known_cmps.len();
    for t in 0..n_probes {
        let t_i64 = t as i64;
        let iv_val = tr.lo.add(&IdxExpr::constant(t_i64.saturating_mul(tr.step)));
        cur.var_substs.insert(tr.iv_var, iv_val.clone());
        cur.known_cmps.truncate(base_known_cmps_len);
        cur.known_cmps.push(IdxGuard::new(
            iv_val.add(&IdxExpr::constant((max_mod - 1).saturating_mul(tr.step))),
            CmpOp::Lt,
            tr.hi.clone(),
        ));
        for (cycle_vars, modulus, init_0) in &hdr_meta.ring_cycles {
            for (k, &sv) in cycle_vars.iter().enumerate() {
                let stage_val = (*init_0 - (k as i64) + t_i64).rem_euclid(*modulus);
                cur.var_substs.insert(sv, IdxExpr::constant(stage_val));
            }
        }
        if !consumer_tma_streams.is_empty() {
            seed_tma_tiles_into_state(consumer_tma_streams, &mut cur, &ctx.lowered.var_table);
        }
        walk_loop_body_once(
            cfg,
            header,
            hdr_meta,
            inner_loops,
            &mut cur,
            &mut probe_ctx,
            depth,
        );
        if probe_ctx.budget_exhausted {
            ctx.budget_exhausted = true;
            return None;
        }
        states.push(cur.clone());
    }
    ctx.next_bound_id = probe_ctx.next_bound_id;

    // Require zero internal global stores and zero TMA G2S publications inside a pure consumer accumulation loop.
    if !probe_ctx.stores.is_empty() || !probe_ctx.emitted_tma_tiles.is_empty() {
        return None;
    }

    let mut out_state = pre.clone();
    let mut all_regs = BTreeSet::new();
    for st in &states {
        all_regs.extend(st.regs.keys());
    }

    let mut lifted_any_acc = false;
    for reg in all_regs {
        let mut exprs: Vec<&TensorExpr> = Vec::with_capacity(states.len());
        let mut all_present = true;
        for st in &states {
            if let Some(rv) = st.regs.get(reg) {
                exprs.push(&rv.expr);
            } else {
                all_present = false;
                break;
            }
        }
        if !all_present {
            continue;
        }
        if exprs.windows(2).all(|w| w[0] == w[1]) {
            if let Some(rv) = states[n_probes].regs.get(reg) {
                out_state.regs.insert(reg.clone(), rv.clone());
            }
            continue;
        }

        // Extract per-step additive increments `step_0, step_1, ..., step_N`.
        let mut steps = Vec::with_capacity(n_probes);
        let mut all_add = true;
        for t in 0..n_probes {
            let prev_e = exprs[t];
            let next_e = exprs[t + 1];
            let step_opt = extract_additive_step(prev_e, next_e).or_else(|| {
                matches!(prev_e, TensorExpr::Const(c) if c.is_zero()).then(|| next_e.clone())
            });
            match step_opt {
                Some(se) if has_opaque(&se).is_none() => steps.push(se),
                _ => {
                    all_add = false;
                    break;
                }
            }
        }
        if !all_add || steps.len() < 2 {
            out_state.regs.insert(
                reg.clone(),
                RegState::opaque(format!("non-inductive ring loop recurrence on `{reg}`")),
            );
            continue;
        }

        // Synthesize affine-shifted template `template(bid)` from `(steps[0], steps[1])`
        // and verify `subst_bound(&template, bid, tr.lo + t * tr.step) == steps[t]` for EVERY `t in 0..=N`!
        let bid = ctx.fresh_bound_id();
        if let Some(template) = synthesize_affine_step_template(
            &steps[0],
            &steps[1],
            bid,
            &tr.lo,
            tr.step,
            &ctx.lowered.var_table,
        ) {
            let all_verified = steps.iter().enumerate().all(|(t, st_t)| {
                let iv_t = tr
                    .lo
                    .add(&IdxExpr::constant((t as i64).saturating_mul(tr.step)));
                let inst_t = subst_bound(&template, bid, &iv_t);
                expr_structurally_equal_norm(&inst_t, st_t, &ctx.lowered.var_table)
            });
            if all_verified {
                let sum = TensorExpr::Reduce {
                    kind: ExprReduceKind::Sum,
                    bound_id: bid,
                    lo: tr.lo.clone(),
                    hi: tr.hi.clone(),
                    step: tr.step,
                    body: Box::new(template),
                };
                let folded = if matches!(exprs[0], TensorExpr::Const(c) if c.is_zero()) {
                    sum
                } else {
                    expr_add(exprs[0].clone(), sum)
                };
                out_state
                    .regs
                    .insert(reg.clone(), RegState::from_expr(folded));
                if states[0].regs.get(reg).is_none_or(|r| r.idx_expr.is_none())
                    && !reg.starts_with("%r")
                {
                    lifted_any_acc = true;
                }
                continue;
            }
        }

        out_state.regs.insert(
            reg.clone(),
            RegState::opaque(format!("ring loop step mismatch on `{reg}`")),
        );
    }

    lifted_any_acc.then_some(out_state)
}

fn expr_structurally_equal_norm(a: &TensorExpr, b: &TensorExpr, vars: &VarTable) -> bool {
    match (a, b) {
        (TensorExpr::Const(c1), TensorExpr::Const(c2)) => c1 == c2,
        (TensorExpr::ScalarParam(s1), TensorExpr::ScalarParam(s2)) => s1 == s2,
        (
            TensorExpr::Load {
                buf: b1,
                coords: c1,
            },
            TensorExpr::Load {
                buf: b2,
                coords: c2,
            },
        ) => {
            b1 == b2
                && c1.len() == c2.len()
                && c1
                    .iter()
                    .zip(c2)
                    .all(|(x, y)| x.normalize_atomic(vars) == y.normalize_atomic(vars))
        }
        (TensorExpr::Unary { op: o1, arg: a1 }, TensorExpr::Unary { op: o2, arg: a2 }) => {
            o1 == o2 && expr_structurally_equal_norm(a1, a2, vars)
        }
        (
            TensorExpr::Binary {
                op: o1,
                lhs: l1,
                rhs: r1,
            },
            TensorExpr::Binary {
                op: o2,
                lhs: l2,
                rhs: r2,
            },
        ) => {
            o1 == o2
                && expr_structurally_equal_norm(l1, l2, vars)
                && expr_structurally_equal_norm(r1, r2, vars)
        }
        (
            TensorExpr::Fma {
                a: a1,
                b: b1,
                c: c1,
            },
            TensorExpr::Fma {
                a: a2,
                b: b2,
                c: c2,
            },
        ) => {
            expr_structurally_equal_norm(a1, a2, vars)
                && expr_structurally_equal_norm(b1, b2, vars)
                && expr_structurally_equal_norm(c1, c2, vars)
        }
        (
            TensorExpr::Ite {
                cond: c1,
                then_val: t1,
                else_val: e1,
            },
            TensorExpr::Ite {
                cond: c2,
                then_val: t2,
                else_val: e2,
            },
        ) => {
            c1.len() == c2.len()
                && c1.iter().zip(c2).all(|(g1, g2)| {
                    g1.op == g2.op
                        && g1.lhs.normalize_atomic(vars) == g2.lhs.normalize_atomic(vars)
                        && g1.rhs.normalize_atomic(vars) == g2.rhs.normalize_atomic(vars)
                })
                && expr_structurally_equal_norm(t1, t2, vars)
                && expr_structurally_equal_norm(e1, e2, vars)
        }
        (
            TensorExpr::Reduce {
                kind: k1,
                bound_id: bid1,
                lo: l1,
                hi: h1,
                step: s1,
                body: body1,
            },
            TensorExpr::Reduce {
                kind: k2,
                bound_id: bid2,
                lo: l2,
                hi: h2,
                step: s2,
                body: body2,
            },
        ) => {
            k1 == k2
                && s1 == s2
                && l1.normalize_atomic(vars) == l2.normalize_atomic(vars)
                && h1.normalize_atomic(vars) == h2.normalize_atomic(vars)
                && expr_structurally_equal_norm(
                    body1,
                    &subst_bound(body2, *bid2, &IdxExpr::bound(*bid1)),
                    vars,
                )
        }
        (
            TensorExpr::DequantElem {
                format: f1,
                codes_buf: cb1,
                code_coords: cc1,
                scales_buf: sb1,
                scale_coords: sc1,
                tensor_scale: ts1,
            },
            TensorExpr::DequantElem {
                format: f2,
                codes_buf: cb2,
                code_coords: cc2,
                scales_buf: sb2,
                scale_coords: sc2,
                tensor_scale: ts2,
            },
        ) => {
            f1 == f2
                && cb1 == cb2
                && sb1 == sb2
                && cc1.len() == cc2.len()
                && sc1.len() == sc2.len()
                && cc1
                    .iter()
                    .zip(cc2)
                    .all(|(x, y)| x.normalize_atomic(vars) == y.normalize_atomic(vars))
                && sc1
                    .iter()
                    .zip(sc2)
                    .all(|(x, y)| x.normalize_atomic(vars) == y.normalize_atomic(vars))
                && match (ts1, ts2) {
                    (None, None) => true,
                    (Some(x), Some(y)) => expr_structurally_equal_norm(x, y, vars),
                    _ => false,
                }
        }
        _ => a == b,
    }
}

fn synthesize_idx_affine(
    i0: &IdxExpr,
    i1: &IdxExpr,
    bid: u32,
    lo: &IdxExpr,
    step: i64,
    vars: &VarTable,
) -> Option<IdxExpr> {
    let n0 = i0.normalize_atomic(vars);
    let n1 = i1.normalize_atomic(vars);
    let diff = n1.sub(&n0).as_const()?;
    if diff == 0 {
        return Some(n0);
    }
    if step <= 0 || diff % step != 0 {
        return None;
    }
    let slope = diff / step;
    // `n0 + slope * (Bound(bid) - lo)`
    Some(n0.add(&IdxExpr::bound(bid).sub(lo).scale(slope)))
}

fn synthesize_affine_step_template(
    e0: &TensorExpr,
    e1: &TensorExpr,
    bid: u32,
    lo: &IdxExpr,
    step: i64,
    vars: &VarTable,
) -> Option<TensorExpr> {
    match (e0, e1) {
        (TensorExpr::Const(c0), TensorExpr::Const(c1)) if c0 == c1 => {
            Some(TensorExpr::Const(c0.clone()))
        }
        (TensorExpr::ScalarParam(s0), TensorExpr::ScalarParam(s1)) if s0 == s1 => {
            Some(TensorExpr::ScalarParam(s0.clone()))
        }
        (
            TensorExpr::Load {
                buf: b0,
                coords: c0,
            },
            TensorExpr::Load {
                buf: b1,
                coords: c1,
            },
        ) if b0 == b1 && c0.len() == c1.len() => {
            let mut cs = Vec::with_capacity(c0.len());
            for (x, y) in c0.iter().zip(c1) {
                cs.push(synthesize_idx_affine(x, y, bid, lo, step, vars)?);
            }
            Some(TensorExpr::Load {
                buf: b0.clone(),
                coords: cs,
            })
        }
        (TensorExpr::Unary { op: o0, arg: a0 }, TensorExpr::Unary { op: o1, arg: a1 })
            if o0 == o1 =>
        {
            Some(TensorExpr::Unary {
                op: *o0,
                arg: Box::new(synthesize_affine_step_template(
                    a0, a1, bid, lo, step, vars,
                )?),
            })
        }
        (
            TensorExpr::Binary {
                op: o0,
                lhs: l0,
                rhs: r0,
            },
            TensorExpr::Binary {
                op: o1,
                lhs: l1,
                rhs: r1,
            },
        ) if o0 == o1 => Some(TensorExpr::Binary {
            op: *o0,
            lhs: Box::new(synthesize_affine_step_template(
                l0, l1, bid, lo, step, vars,
            )?),
            rhs: Box::new(synthesize_affine_step_template(
                r0, r1, bid, lo, step, vars,
            )?),
        }),
        (
            TensorExpr::Fma {
                a: a0,
                b: b0,
                c: c0,
            },
            TensorExpr::Fma {
                a: a1,
                b: b1,
                c: c1,
            },
        ) => Some(TensorExpr::Fma {
            a: Box::new(synthesize_affine_step_template(
                a0, a1, bid, lo, step, vars,
            )?),
            b: Box::new(synthesize_affine_step_template(
                b0, b1, bid, lo, step, vars,
            )?),
            c: Box::new(synthesize_affine_step_template(
                c0, c1, bid, lo, step, vars,
            )?),
        }),
        (
            TensorExpr::Ite {
                cond: c0,
                then_val: t0,
                else_val: f0,
            },
            TensorExpr::Ite {
                cond: c1,
                then_val: t1,
                else_val: f1,
            },
        ) if c0.len() == c1.len() => {
            let mut cond = Vec::with_capacity(c0.len());
            for (g0, g1) in c0.iter().zip(c1) {
                if g0.op != g1.op {
                    return None;
                }
                cond.push(IdxGuard::new(
                    synthesize_idx_affine(&g0.lhs, &g1.lhs, bid, lo, step, vars)?,
                    g0.op,
                    synthesize_idx_affine(&g0.rhs, &g1.rhs, bid, lo, step, vars)?,
                ));
            }
            Some(TensorExpr::Ite {
                cond,
                then_val: Box::new(synthesize_affine_step_template(
                    t0, t1, bid, lo, step, vars,
                )?),
                else_val: Box::new(synthesize_affine_step_template(
                    f0, f1, bid, lo, step, vars,
                )?),
            })
        }
        (
            TensorExpr::Reduce {
                kind: k0,
                bound_id: b0,
                lo: l0,
                hi: h0,
                step: s0,
                body: body0,
            },
            TensorExpr::Reduce {
                kind: k1,
                bound_id: b1,
                lo: l1,
                hi: h1,
                step: s1,
                body: body1,
            },
        ) if k0 == k1 && s0 == s1 => {
            let aligned_body1 = subst_bound(body1, *b1, &IdxExpr::bound(*b0));
            let syn_lo = synthesize_idx_affine(l0, l1, bid, lo, step, vars)?;
            let syn_hi = synthesize_idx_affine(h0, h1, bid, lo, step, vars)?;
            let syn_body =
                synthesize_affine_step_template(body0, &aligned_body1, bid, lo, step, vars)?;
            Some(TensorExpr::Reduce {
                kind: *k0,
                bound_id: *b0,
                lo: syn_lo,
                hi: syn_hi,
                step: *s0,
                body: Box::new(syn_body),
            })
        }
        (
            TensorExpr::DequantElem {
                format: f0,
                codes_buf: cb0,
                code_coords: cc0,
                scales_buf: sb0,
                scale_coords: sc0,
                tensor_scale: ts0,
            },
            TensorExpr::DequantElem {
                format: f1,
                codes_buf: cb1,
                code_coords: cc1,
                scales_buf: sb1,
                scale_coords: sc1,
                tensor_scale: ts1,
            },
        ) if f0 == f1
            && cb0 == cb1
            && sb0 == sb1
            && cc0.len() == cc1.len()
            && sc0.len() == sc1.len() =>
        {
            let mut cc = Vec::with_capacity(cc0.len());
            for (x, y) in cc0.iter().zip(cc1) {
                cc.push(synthesize_idx_affine(x, y, bid, lo, step, vars)?);
            }
            let mut sc = Vec::with_capacity(sc0.len());
            for (x, y) in sc0.iter().zip(sc1) {
                sc.push(synthesize_idx_affine(x, y, bid, lo, step, vars)?);
            }
            let ts = match (ts0, ts1) {
                (None, None) => None,
                (Some(x), Some(y)) => Some(Box::new(synthesize_affine_step_template(
                    x, y, bid, lo, step, vars,
                )?)),
                _ => return None,
            };
            Some(TensorExpr::DequantElem {
                format: *f0,
                codes_buf: cb0.clone(),
                code_coords: cc,
                scales_buf: sb0.clone(),
                scale_coords: sc,
                tensor_scale: ts,
            })
        }
        _ => None,
    }
}

fn extract_additive_step(prev: &TensorExpr, next: &TensorExpr) -> Option<TensorExpr> {
    match next {
        TensorExpr::Binary {
            op: BinaryMathOp::Add,
            lhs,
            rhs,
        } => {
            if lhs.as_ref() == prev {
                Some((**rhs).clone())
            } else if rhs.as_ref() == prev {
                Some((**lhs).clone())
            } else if let Some(sub_step) = extract_additive_step(prev, lhs) {
                Some(expr_add(sub_step, (**rhs).clone()))
            } else {
                extract_additive_step(prev, rhs).map(|sub_step| expr_add((**lhs).clone(), sub_step))
            }
        }
        TensorExpr::Fma { a, b, c } => {
            if c.as_ref() == prev {
                Some(expr_mul((**a).clone(), (**b).clone()))
            } else {
                extract_additive_step(prev, c)
                    .map(|sub_step| expr_fma((**a).clone(), (**b).clone(), sub_step))
            }
        }
        _ => None,
    }
}

fn extract_binary_step(
    prev: &TensorExpr,
    next: &TensorExpr,
    target_op: BinaryMathOp,
) -> Option<TensorExpr> {
    let TensorExpr::Binary { op, lhs, rhs } = next else {
        return None;
    };
    if *op != target_op {
        return None;
    }
    if lhs.as_ref() == prev {
        Some((**rhs).clone())
    } else if rhs.as_ref() == prev {
        Some((**lhs).clone())
    } else if let Some(sub_step) = extract_binary_step(prev, lhs, target_op) {
        Some(expr_binary(target_op, sub_step, (**rhs).clone()))
    } else {
        extract_binary_step(prev, rhs, target_op)
            .map(|sub_step| expr_binary(target_op, (**lhs).clone(), sub_step))
    }
}

fn const_exact_f32(expr: &TensorExpr) -> Option<f32> {
    let TensorExpr::Const(sc) = expr else {
        return None;
    };
    let v = f32::from_bits(sc.f32_bits);
    (v.is_finite() && f64::from(v) == sc.to_f64()).then_some(v)
}

fn eval_operand(op: &Operand, state: &LiftState, vars: &VarTable) -> RegState {
    match op {
        Operand::Reg(r) => {
            if let Some(rv) = state.regs.get(r).cloned() {
                let mut rv = rv;
                rv.expr = state.simplify_expr(&rv.expr);
                if let Some(ref mut prs) = rv.partial_reduce
                    && let Some(ref vg) = prs.valid_guard
                {
                    if state
                        .known_cmps
                        .iter()
                        .any(|kc| idx_guard_implies_other(kc, vg) == Some(true))
                    {
                        prs.valid_guard = None;
                    } else {
                        rv.partial_reduce = None;
                    }
                }
                if let Some((v, d, Some(ref pred))) = rv.peer_shift {
                    if state.eval_pred_label(pred) == Some(true) {
                        rv.peer_shift = Some((v, d, None));
                    } else {
                        rv.peer_shift = None;
                    }
                }
                return rv;
            }
            if let Some(special) = r.strip_prefix('%')
                && let Some(vid) = vars.id_of(special)
            {
                let idx = state.apply_var_substs_idx(&IdxExpr::var(vid));
                return RegState::from_idx(idx);
            }
            RegState::opaque(format!("uninitialized reg `{r}`"))
        }
        Operand::ImmF32Bits(bits) => RegState::from_expr(TensorExpr::Const(ScalarConst::from_f32(
            f32::from_bits(*bits),
        ))),
        Operand::ImmF64Bits(bits) => RegState::from_expr(TensorExpr::Const(ScalarConst::from_f64(
            f64::from_bits(*bits),
        ))),
        Operand::ImmInt(v) => {
            let mut rs = RegState::from_expr(TensorExpr::Const(ScalarConst::from_int(*v)));
            rs.idx_expr = Some(IdxExpr::constant(*v));
            rs
        }
        _ => RegState::opaque("non-scalar operand"),
    }
}

fn write_reg(dst_reg: &str, val: RegState, inst: &PtxInst, state: &mut LiftState) {
    if dst_reg == "_" {
        return;
    }
    if let Some(guard) = &inst.guard {
        if let Some(decided) = eval_guard_known(&guard.pred_reg, guard.negated, state) {
            if decided {
                state.regs.insert(dst_reg.to_string(), val);
            }
            return;
        }
        let prev = state
            .regs
            .get(dst_reg)
            .map(|r| r.expr.clone())
            .unwrap_or_else(|| TensorExpr::Opaque(format!("pre-guard `{dst_reg}`")));
        if let Some(formula) = pred_to_pred_formula(&guard.pred_reg, guard.negated, state) {
            state.regs.insert(
                dst_reg.to_string(),
                RegState::from_expr(formula.build_ite(val.expr, prev)),
            );
        } else {
            state.regs.insert(
                dst_reg.to_string(),
                RegState::opaque(format!(
                    "predicated write to `{dst_reg}` on unmodeled guard"
                )),
            );
        }
    } else {
        state.regs.insert(dst_reg.to_string(), val);
    }
}

fn idx_coords_to_linear(coords: &[IdxExpr], vars: &VarTable) -> Vec<LinearExpr> {
    coords
        .iter()
        .map(|c| {
            c.to_linear_with_table(vars).unwrap_or_else(|| LinearExpr {
                terms: Vec::new(),
                constant: c.constant,
            })
        })
        .collect()
}

fn add_const_to_last_linear(coords: &[LinearExpr], delta: i64) -> Vec<LinearExpr> {
    let mut out: Vec<LinearExpr> = coords.iter().map(LinearExpr::duplicate).collect();
    if let Some(last) = out.last_mut() {
        last.constant = last.constant.saturating_add(delta);
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn emit_recorded_store(
    buf_name: &str,
    line: u32,
    dst_coords: Vec<LinearExpr>,
    store_guards: Vec<LinearCmp>,
    op: StoreOp,
    per_item_elems: i64,
    execution: Option<StoreExecution>,
    rv: RegState,
    ctx: &mut LiftCtx<'_>,
) {
    if per_item_elems == 2
        && let Some(pack) = rv.pack2
    {
        let (lo, hi) = *pack;
        let stores = ctx.stores.entry(buf_name.to_string()).or_default();
        stores.push(RecordedStore {
            execution: execution.clone(),
            dst_coords: dst_coords.iter().map(LinearExpr::duplicate).collect(),
            store_guards: store_guards.iter().map(LinearCmp::duplicate).collect(),
            op,
            val: lo,
            line,
            width_elems: 1,
        });
        stores.push(RecordedStore {
            execution,
            dst_coords: add_const_to_last_linear(&dst_coords, 1),
            store_guards,
            op,
            val: hi,
            line,
            width_elems: 1,
        });
        return;
    }
    ctx.stores
        .entry(buf_name.to_string())
        .or_default()
        .push(RecordedStore {
            execution,
            dst_coords,
            store_guards,
            op,
            val: rv.expr,
            line,
            width_elems: u32::try_from(per_item_elems.max(1)).unwrap_or(1),
        });
}

fn eval_inst(inst: &PtxInst, state: &mut LiftState, ctx: &mut LiftCtx<'_>, record_stores: bool) {
    let op = inst.opcode.as_str();
    let src_line = ctx.lowered.origins.source_line(inst.site_id);
    let vars = &ctx.lowered.var_table;
    // Do not use an old predicate definition to establish that a store executes.
    if let Some(path) = &mut state.execution
        && (op == "setp" || inst.has_modifier("pred"))
        && (inst.guard.is_some()
            || inst.has_modifier("xor")
            || !matches!(op, "setp" | "and" | "or" | "mov" | "not")
            || !matches!(inst.operands.first(), Some(Operand::Reg(_))))
    {
        path.predicates.push(None);
    }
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
                let mut val = if mapped == "zero" {
                    RegState::from_expr(TensorExpr::Const(ScalarConst::from_int(0)))
                } else {
                    RegState::from_expr(TensorExpr::ScalarParam(mapped.to_string()))
                };
                if inst.has_modifier("u32")
                    && let Some(c) = ctx.spec.params.iter().find_map(|p| match p {
                        crate::spec::ParamSpec::Scalar {
                            name,
                            binds_dim: Some(d),
                            ..
                        } if name == mapped => ctx.spec.dims.get(d)?.eq,
                        _ => None,
                    })
                {
                    val =
                        RegState::from_idx(IdxExpr::constant(i64::try_from(c).unwrap_or(i64::MAX)));
                } else if let Some(vid) = vars.id_of(mapped) {
                    val.idx_expr = Some(state.apply_var_substs_idx(&IdxExpr::var(vid)));
                }
                write_reg(dst, val, inst, state);
            }
        }
        "ld" => {
            if let Some(site) = ctx.lowered.sites.global_sites.get(&inst.site_id) {
                let base_coords: Vec<IdxExpr> = site
                    .coords
                    .iter()
                    .map(|c| ctx.expand_linear(c, state))
                    .collect();

                let make_lane = |lane_col_offset: i64,
                                 lane_width_bytes: u32,
                                 lane_elems: i64|
                 -> RegState {
                    let mut coords = base_coords.clone();
                    if lane_col_offset != 0
                        && let Some(last) = coords.last_mut()
                    {
                        let Some(col) = last.constant.checked_add(lane_col_offset) else {
                            return RegState::opaque("global load lane offset overflow");
                        };
                        last.constant = col;
                    }
                    let dt_opt = spec_buf_dtype(&site.buf_name, ctx.spec);
                    if dt_opt == Some(SpecDType::E4m3) && matches!(site.width_bytes, 2 | 4 | 16) {
                        if !ctx.checked_e4m3_sites.contains(&inst.site_id) {
                            return RegState::opaque(
                                "unproved packed E4M3 alignment or row bounds",
                            );
                        }
                        return e4m3::PackedLoad::load(inst, site, coords);
                    }
                    let expr = TensorExpr::Load {
                        buf: site.buf_name.clone(),
                        coords: coords.clone(),
                    };
                    let mut rs = RegState::from_load(expr.clone(), lane_width_bytes);
                    if lane_elems == 2
                        && lane_width_bytes == 4
                        && dt_opt.is_some_and(|dt| matches!(dt, SpecDType::Bf16 | SpecDType::F16))
                    {
                        let mut hi_coords = coords.clone();
                        if let Some(last) = hi_coords.last_mut() {
                            *last = last.add(&IdxExpr::constant(1));
                        }
                        let hi_expr = TensorExpr::Load {
                            buf: site.buf_name.clone(),
                            coords: hi_coords,
                        };
                        rs.pack2 = Some(Box::new((expr, hi_expr)));
                    }
                    if dt_opt.is_some_and(|dt| {
                        matches!(
                            dt,
                            SpecDType::U8
                                | SpecDType::U16
                                | SpecDType::U32
                                | SpecDType::I32
                                | SpecDType::U64
                        )
                    }) {
                        rs.idx_expr = Some(IdxExpr::load_int(site.buf_name.clone(), coords));
                    }
                    rs
                };

                match inst.operands.first() {
                    Some(Operand::Reg(dst)) => {
                        write_reg(
                            dst,
                            make_lane(0, site.width_bytes, i64::from(site.width_elems.max(1))),
                            inst,
                            state,
                        );
                    }
                    Some(Operand::Tuple(items)) if !items.is_empty() => {
                        let n = items.len() as i64;
                        let per_item_elems = (i64::from(site.width_elems) / n).max(1);
                        let per_item_bytes = (site.width_bytes / (items.len() as u32)).max(1);
                        for (k, it) in items.iter().enumerate() {
                            if let Operand::Reg(dst) = it {
                                write_reg(
                                    dst,
                                    make_lane(
                                        (k as i64) * per_item_elems,
                                        per_item_bytes,
                                        per_item_elems,
                                    ),
                                    inst,
                                    state,
                                );
                            }
                        }
                    }
                    _ => {}
                }
            } else if let Some(sm) = ctx.lowered.sites.shared_sites.get(&inst.site_id) {
                let base_off = ctx.expand_linear(&sm.byte_offset, state);
                let read_sw = sm.swizzle.map(|(k, _, _)| k).unwrap_or(SwizzleKind::Linear);
                let read_sw_row = sm.swizzle_row.as_ref().map(|r| ctx.expand_linear(r, state));
                let read_span = compute_affine_span(&base_off, sm.width_bytes, vars, read_sw);
                let slice_content = state
                    .find_smem_slice(sm.region_id, read_span)
                    .map(Cow::into_owned);
                let is_cluster_slot_map = matches!(
                    &slice_content,
                    Some(SmemRegionContent::ClusterSlotMap { .. })
                );
                match inst.operands.first() {
                    Some(Operand::Reg(dst)) => {
                        let rv = match &slice_content {
                            Some(content) => {
                                let raw = read_smem_region(
                                    sm.region_id,
                                    content,
                                    &base_off,
                                    read_sw,
                                    read_sw_row.as_ref(),
                                    sm.width_bytes,
                                    state,
                                    &ctx.lowered.launch_contract,
                                    vars,
                                );
                                apply_cluster_rank_subst(
                                    raw,
                                    sm,
                                    is_cluster_slot_map,
                                    state,
                                    vars,
                                    ctx,
                                )
                            }
                            None => RegState::opaque("shared load from unwritten region"),
                        };
                        write_reg(dst, rv, inst, state);
                    }
                    Some(Operand::Tuple(items)) if !items.is_empty() => {
                        let per_item_bytes = (sm.width_bytes / (items.len() as u32)).max(1);
                        for (k, it) in items.iter().enumerate() {
                            if let Operand::Reg(dst) = it {
                                let item_off = base_off.add(&IdxExpr::constant(
                                    (k as i64) * i64::from(per_item_bytes),
                                ));
                                let rv = match &slice_content {
                                    Some(content) => {
                                        let raw = read_smem_region(
                                            sm.region_id,
                                            content,
                                            &item_off,
                                            read_sw,
                                            read_sw_row.as_ref(),
                                            per_item_bytes,
                                            state,
                                            &ctx.lowered.launch_contract,
                                            vars,
                                        );
                                        apply_cluster_rank_subst(
                                            raw,
                                            sm,
                                            is_cluster_slot_map,
                                            state,
                                            vars,
                                            ctx,
                                        )
                                    }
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
                        write_reg(dst, RegState::opaque(reason), inst, state);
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
                // Respect active concrete guard evaluation (e.g. during micro-loop unrolling).
                if let Some(g) = &inst.guard
                    && eval_guard_known(&g.pred_reg, g.negated, state) == Some(false)
                {
                    return;
                }
                let base_coords: Vec<LinearExpr> = site
                    .coords
                    .iter()
                    .map(|c| {
                        let idx =
                            state.simplify_idx_with_cta_eqs(&ctx.expand_linear(c, state), vars);
                        idx.to_linear_with_table(vars)
                            .unwrap_or_else(|| c.duplicate())
                    })
                    .collect();
                let store_guards: Vec<LinearCmp> =
                    site.guards.iter().map(LinearCmp::duplicate).collect();

                match inst.operands.get(1) {
                    Some(Operand::Tuple(items)) if !items.is_empty() => {
                        let per_item_elems =
                            (i64::from(site.width_elems) / (items.len() as i64)).max(1);
                        for (k, it) in items.iter().enumerate() {
                            let mut rv = eval_operand(it, state, vars);
                            rv.expr = state.simplify_with_cta_eqs(&rv.expr, vars);
                            if let Some(ref mut p) = rv.pack2 {
                                p.0 = state.simplify_with_cta_eqs(&p.0, vars);
                                p.1 = state.simplify_with_cta_eqs(&p.1, vars);
                            }
                            emit_recorded_store(
                                &site.buf_name,
                                src_line,
                                add_const_to_last_linear(&base_coords, (k as i64) * per_item_elems),
                                store_guards.iter().map(LinearCmp::duplicate).collect(),
                                StoreOp::Write,
                                per_item_elems,
                                state.store_execution(inst),
                                rv,
                                ctx,
                            );
                        }
                    }
                    Some(val_op) => {
                        let mut rv = eval_operand(val_op, state, vars);
                        if let Some(expr) = rv
                            .argmax_track
                            .as_deref()
                            .and_then(|t| t.materialize(state, vars))
                        {
                            rv = RegState::from_expr(expr);
                        }
                        rv.expr = state.simplify_with_cta_eqs(&rv.expr, vars);
                        if let Some(ref mut p) = rv.pack2 {
                            p.0 = state.simplify_with_cta_eqs(&p.0, vars);
                            p.1 = state.simplify_with_cta_eqs(&p.1, vars);
                        }
                        emit_recorded_store(
                            &site.buf_name,
                            src_line,
                            base_coords,
                            store_guards,
                            StoreOp::Write,
                            i64::from(site.width_elems.max(1)),
                            state.store_execution(inst),
                            rv,
                            ctx,
                        );
                    }
                    None => {}
                }
            } else if let Some(sm) = ctx.lowered.sites.shared_sites.get(&inst.site_id) {
                if let Some(g) = &inst.guard
                    && eval_guard_known(&g.pred_reg, g.negated, state) == Some(false)
                {
                    return;
                }
                state.async_proxy_clean = false;
                state.cluster_synced = false;
                let off_idx = ctx.expand_linear(&sm.byte_offset, state);
                let sm_sw = sm.swizzle.map(|(k, _, _)| k).unwrap_or(SwizzleKind::Linear);
                if inst.guard.is_some() && state.track_topk {
                    state.write_smem_slice(
                        sm.region_id,
                        SmemSpan::whole(),
                        SmemRegionContent::Opaque(
                            "conditional shared write in ranked kernel".into(),
                        ),
                    );
                    return;
                }
                if state.smem_probe_stores.is_some()
                    && sm_sw == SwizzleKind::Linear
                    && sm.dest_rank.is_none()
                    && let Some(val_op) = inst.operands.get(1)
                    && !matches!(val_op, Operand::Tuple(_))
                {
                    let rv = eval_operand(val_op, state, vars);
                    if let Some(ref mut log) = state.smem_probe_stores {
                        log.push(SmemProbeStore {
                            region_id: sm.region_id,
                            offset: off_idx.clone(),
                            width_bytes: sm.width_bytes,
                            val_expr: rv.expr,
                            val_idx: rv.idx_expr,
                            float_guards: state.active_float_guards.clone(),
                            int_guards: state.known_cmps.clone(),
                        });
                    }
                    return;
                }
                let span = compute_affine_span(&off_idx, sm.width_bytes, vars, sm_sw);
                let synced = false;
                if let Some(ref dest_rank_expr) = sm.dest_rank {
                    let dest_rank = ctx.expand_linear(dest_rank_expr, state);
                    let content = match inst.operands.get(1) {
                        Some(val_op) => {
                            let expr = eval_operand(val_op, state, vars).expr;
                            if let Some(rank_var) = vars.id_of("cluster_ctarank")
                                && let Some((v, stride, base)) = off_idx.single_var_affine()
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
                        if let Some(base_c) = off_idx.as_const() {
                            let mut slots = BTreeMap::new();
                            for (k, it) in items.iter().enumerate() {
                                slots.insert(
                                    base_c + (k as i64) * elem_b,
                                    eval_operand(it, state, vars).expr,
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
                        } else if let Some(tile) = {
                            let sm_sw_row =
                                sm.swizzle_row.as_ref().map(|r| ctx.expand_linear(r, state));
                            try_lift_st_shared_v4_tile(
                                items,
                                sm,
                                &off_idx,
                                sm_sw_row.as_ref(),
                                vars,
                                ctx.spec,
                                |o| eval_operand(o, state, vars).into_mma_view(),
                            )
                        } {
                            state.write_smem_slice(
                                sm.region_id,
                                span,
                                SmemRegionContent::SmemTile2D(tile),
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
                        let rv = eval_operand(val_op, state, vars);
                        if inst.guard.is_none()
                            && sm.width_bytes == 4
                            && sm_sw == SwizzleKind::Linear
                            && let Some(content) = rv
                                .argmax_track
                                .as_deref()
                                .and_then(|t| t.publish(&off_idx, state, vars))
                        {
                            state.write_smem_slice(sm.region_id, span, content);
                        } else if let Some((v, stride, base)) = off_idx.single_var_affine()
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
                                    expr: rv.expr,
                                    pack2: rv.pack2,
                                    valid_lt: None,
                                    synced,
                                },
                            );
                        } else if let Some(c) = off_idx.as_const()
                            && sm_sw == SwizzleKind::Linear
                        {
                            let elem_b = i64::from(sm.width_bytes).max(1);
                            state.write_smem_const_slot(sm.region_id, c, elem_b, rv.expr, synced);
                        } else if !off_idx.terms.is_empty() {
                            let sm_sw_row =
                                sm.swizzle_row.as_ref().map(|r| ctx.expand_linear(r, state));
                            let tma_swizzle_row_ok = tma_swizzle_row_matches(
                                sm_sw,
                                &off_idx,
                                &IdxExpr::zero(),
                                sm_sw_row.as_ref(),
                                vars,
                            );
                            state.write_smem_slice(
                                sm.region_id,
                                span,
                                SmemRegionContent::ThreadArrayND {
                                    byte_offset: off_idx,
                                    width_bytes: sm.width_bytes,
                                    swizzle: sm_sw,
                                    tma_swizzle_row_ok,
                                    expr: rv.expr,
                                    pack2: rv.pack2,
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
                let smem_base = ctx.expand_linear(&tma.smem_byte_offset, state);
                let span = compute_affine_span(&smem_base, tma.tile_bytes, vars, tma.swizzle);
                if !tma.is_store {
                    let coords: Vec<IdxExpr> = tma
                        .coords
                        .iter()
                        .map(|c| ctx.expand_linear(c, state))
                        .collect();
                    let linear_row_col = match (&tma.linear_row, &tma.linear_col) {
                        (Some(r), Some(c)) => {
                            Some((ctx.expand_linear(r, state), ctx.expand_linear(c, state)))
                        }
                        _ => None,
                    };
                    let tile_content = SmemRegionContent::TmaTile {
                        buf: tma.buf_name.clone(),
                        coords,
                        linear_row_col,
                        box_dims: tma.box_dims.clone(),
                        elem_bytes: tma.elem_bytes,
                        tile_bytes: tma.tile_bytes,
                        smem_base,
                        swizzle: tma.swizzle,
                        synced: false,
                    };
                    ctx.emitted_tma_tiles
                        .push((tma.smem_region_id, tile_content.clone()));
                    state.write_smem_slice(tma.smem_region_id, span, tile_content);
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
                let off_idx = ctx.expand_linear(&cp.dst_byte_offset, state);
                let src_row_idx = ctx.expand_linear(&cp.src_row, state);
                let src_col_idx = ctx.expand_linear(&cp.src_col, state);
                let src_guards: Vec<IdxGuard> = cp
                    .src_guard
                    .iter()
                    .map(|g| ctx.expand_cmp(g, state))
                    .collect();
                let cp_sw = cp
                    .dst_swizzle
                    .map(|(k, _)| k)
                    .unwrap_or(SwizzleKind::Linear);
                let span = compute_affine_span(&off_idx, cp.dst_width_bytes, vars, cp_sw);
                let cp_sw_row = cp
                    .dst_swizzle_row
                    .as_ref()
                    .map(|r| ctx.expand_linear(r, state));
                if let Some(tile) = try_lift_cp_async_tile(
                    cp,
                    &off_idx,
                    cp_sw_row.as_ref(),
                    &src_row_idx,
                    &src_col_idx,
                    &src_guards,
                    &state.known_cmps,
                    vars,
                    ctx.spec,
                ) {
                    state.write_smem_slice(
                        cp.dst_region_id,
                        span,
                        SmemRegionContent::SmemTile2D(tile),
                    );
                } else {
                    let rank = ctx.buf_ranks.get(&cp.src_buf_name).copied().unwrap_or(2);
                    let load_coords = if rank == 1 {
                        vec![src_col_idx]
                    } else {
                        vec![src_row_idx, src_col_idx]
                    };
                    let raw_src = TensorExpr::Load {
                        buf: cp.src_buf_name.clone(),
                        coords: load_coords,
                    };
                    let src_expr = if src_guards.is_empty() {
                        raw_src
                    } else {
                        TensorExpr::Ite {
                            cond: src_guards,
                            then_val: Box::new(raw_src),
                            else_val: Box::new(TensorExpr::Const(ScalarConst::from_int(0))),
                        }
                    };
                    if let Some((v, stride, base)) = off_idx.single_var_affine()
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
                                pack2: None,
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
            let frags: Option<Vec<LdmatrixFrag8x8>> =
                if let Some(sm) = ctx.lowered.sites.shared_sites.get(&inst.site_id) {
                    let read_off = ctx.expand_linear(&sm.byte_offset, state);
                    let read_sw = sm.swizzle.map(|(k, _, _)| k).unwrap_or(SwizzleKind::Linear);
                    let read_sw_row = sm.swizzle_row.as_ref().map(|r| ctx.expand_linear(r, state));
                    let read_span = compute_affine_span(&read_off, sm.width_bytes, vars, read_sw);
                    let slice_cow = state.find_smem_slice(sm.region_id, read_span);
                    let source = resolve_matrix_smem_source(
                        sm.region_id,
                        slice_cow.as_deref(),
                        false,
                        &ctx.lowered.launch_contract,
                        vars,
                    );
                    source.and_then(|src| {
                        eval_ldmatrix(
                            inst,
                            src,
                            sm,
                            &read_off,
                            read_sw,
                            read_sw_row.as_ref(),
                            vars,
                        )
                    })
                } else {
                    None
                };
            if let Some(Operand::Tuple(items)) = inst.operands.first() {
                for (idx, it) in items.iter().enumerate() {
                    if let Operand::Reg(dst) = it {
                        let rv = match &frags {
                            Some(fs) if idx < fs.len() => {
                                let mut rs = RegState::opaque("ldmatrix fragment register");
                                rs.ldmatrix_frag = Some(fs[idx].clone());
                                rs
                            }
                            _ => RegState::opaque(
                                "ldmatrix missing verified synced SmemTile2D/TmaTile or swizzle/offset match",
                            ),
                        };
                        write_reg(dst, rv, inst, state);
                    }
                }
            }
        }
        "stmatrix" => {
            if let Some(sm) = ctx.lowered.sites.shared_sites.get(&inst.site_id) {
                state.async_proxy_clean = false;
                state.cluster_synced = false;
                let off_idx = ctx.expand_linear(&sm.byte_offset, state);
                let sm_sw = sm.swizzle.map(|(k, _, _)| k).unwrap_or(SwizzleKind::Linear);
                let span = compute_affine_span(&off_idx, sm.width_bytes, vars, sm_sw);
                let lifted = if !inst.has_modifier("trans")
                    && let Some(Operand::Tuple(src_ops)) = inst.operands.get(1)
                    && matches!(src_ops.len(), 1 | 2 | 4)
                    && let (
                        Some(v_lid),
                        Some(v_lg),
                        Some(v_lb4),
                        Some(v_lb3),
                        Some(v_lb2),
                        Some(v_lb1),
                        Some(v_lb0),
                    ) = (
                        vars.id_of("laneid"),
                        vars.id_of("lane_group"),
                        vars.id_of("lane_bit4"),
                        vars.id_of("lane_bit3"),
                        vars.id_of("lane_bit2"),
                        vars.id_of("lane_bit1"),
                        vars.id_of("lane_bit0"),
                    ) {
                    let norm_off = off_idx.normalize_atomic(vars);
                    let w_tid4_bytes = IdxExpr::var(v_lb1)
                        .scale(8)
                        .add(&IdxExpr::var(v_lb0).scale(4));
                    let mut entries = Vec::with_capacity(src_ops.len());
                    for (m, src_op) in src_ops.iter().enumerate() {
                        let m_i = m as i64;
                        let mut sub = BTreeMap::new();
                        sub.insert(v_lb4, IdxExpr::constant((m_i >> 1) & 1));
                        sub.insert(v_lb3, IdxExpr::constant(m_i & 1));
                        sub.insert(v_lb2, IdxExpr::var(v_lb4));
                        sub.insert(v_lb1, IdxExpr::var(v_lb3));
                        sub.insert(v_lb0, IdxExpr::var(v_lb2));
                        sub.insert(v_lg, IdxExpr::constant(2 * m_i).add(&IdxExpr::var(v_lb4)));
                        sub.insert(v_lid, IdxExpr::constant(8 * m_i).add(&IdxExpr::var(v_lg)));
                        let mapped_off =
                            subst_idx_vars_simultaneous(&norm_off, &sub).add(&w_tid4_bytes);
                        let rv = eval_operand(src_op, state, vars);
                        entries.push((mapped_off, 4u32, rv.expr, rv.pack2));
                    }
                    let sm_sw_row = sm.swizzle_row.as_ref().map(|r| ctx.expand_linear(r, state));
                    let tma_swizzle_row_ok = tma_swizzle_row_matches(
                        sm_sw,
                        &off_idx,
                        &IdxExpr::zero(),
                        sm_sw_row.as_ref(),
                        vars,
                    );
                    SmemRegionContent::MultiThreadArrayND {
                        entries,
                        swizzle: sm_sw,
                        tma_swizzle_row_ok,
                        synced: false,
                    }
                } else {
                    SmemRegionContent::Opaque("stmatrix shared tile store".to_string())
                };
                state.write_smem_slice(sm.region_id, span, lifted);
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
                        let rank = ctx.buf_ranks.get(buf_name).copied().unwrap_or(2);
                        let keep_linear_idx = |e: &LinearExpr| {
                            let raw = state.apply_var_substs_idx(&IdxExpr::from_linear(e));
                            state.simplify_idx_with_cta_eqs(&raw, vars)
                        };
                        let row_idx = keep_linear_idx(row_e);
                        let col_idx = keep_linear_idx(col_e);
                        let dst_coords = if rank == 1 {
                            idx_coords_to_linear(&[col_idx], vars)
                        } else {
                            idx_coords_to_linear(&[row_idx, col_idx], vars)
                        };
                        let raw_val =
                            state.simplify_with_cta_eqs(&eval_operand(vop, state, vars).expr, vars);
                        let store_guards: Vec<LinearCmp> =
                            site.guards.iter().map(LinearCmp::duplicate).collect();
                        ctx.stores
                            .entry(buf_name.clone())
                            .or_default()
                            .push(RecordedStore {
                                execution: state.store_execution(inst),
                                dst_coords,
                                store_guards,
                                op: StoreOp::AtomicAdd,
                                val: raw_val,
                                line: src_line,
                                width_elems: 1,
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
                        let off_idx = ctx.expand_linear(off_e, state);
                        let span = compute_affine_span(
                            &off_idx,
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
            if !inst.has_modifier("warp")
                && (!state.track_topk
                    || (inst.has_modifier("sync")
                        && inst.guard.is_none()
                        && inst.operands.len() == 1
                        && state.unconditional(vars)))
            {
                state.mark_all_smem_synced();
            }
            if inst.opcode == "barrier"
                && inst.has_modifier("cluster")
                && (inst.has_modifier("wait") || inst.has_modifier("sync"))
            {
                state.cluster_synced = true;
            }
        }
        "and" | "or" if inst.has_modifier("pred") => {
            if let Some(Operand::Reg(dst)) = inst.operands.first() {
                state.known_preds.remove(dst);
                state.float_preds.remove(dst);
                let fa = eval_pred_formula_op(inst.operands.get(1), state);
                let fb = eval_pred_formula_op(inst.operands.get(2), state);
                match (fa, fb) {
                    (Some(a), Some(b)) => {
                        let comb = if inst.opcode == "and" {
                            PredFormula::And(Box::new(a), Box::new(b))
                        } else {
                            PredFormula::Or(Box::new(a), Box::new(b))
                        };
                        state.pred_cmps.insert(dst.clone(), comb);
                    }
                    _ => {
                        state.pred_cmps.remove(dst);
                    }
                }
            }
        }
        "not" if inst.has_modifier("pred") => {
            if let Some(Operand::Reg(dst)) = inst.operands.first() {
                state.known_preds.remove(dst);
                if let Some(f) = eval_pred_formula_op(inst.operands.get(1), state) {
                    state.float_preds.remove(dst);
                    state.pred_cmps.insert(dst.clone(), f.negated());
                } else if let Some(mut fp) = eval_float_pred_op(inst.operands.get(1), state) {
                    fp.op = fp.op.negate();
                    state.pred_cmps.remove(dst);
                    state.float_preds.insert(dst.clone(), fp);
                } else {
                    state.float_preds.remove(dst);
                    state.pred_cmps.remove(dst);
                }
            }
        }
        "mov" if inst.has_modifier("pred") => {
            if let Some(Operand::Reg(dst)) = inst.operands.first() {
                state.known_preds.remove(dst);
                if let Some(f) = eval_pred_formula_op(inst.operands.get(1), state) {
                    state.float_preds.remove(dst);
                    state.pred_cmps.insert(dst.clone(), f);
                } else if let Some(fp) = eval_float_pred_op(inst.operands.get(1), state) {
                    state.pred_cmps.remove(dst);
                    state.float_preds.insert(dst.clone(), fp);
                } else {
                    state.float_preds.remove(dst);
                    state.pred_cmps.remove(dst);
                }
            }
        }
        "mov" => match (inst.operands.first(), inst.operands.get(1)) {
            (Some(Operand::Reg(dst)), Some(Operand::Tuple(items))) if items.len() == 2 => {
                let lo = eval_operand(&items[0], state, vars).expr;
                let hi = eval_operand(&items[1], state, vars).expr;
                let mut rs = RegState::from_expr(lo.clone());
                rs.pack2 = Some(Box::new((lo, hi)));
                write_reg(dst, rs, inst, state);
            }
            (Some(Operand::Tuple(items)), Some(src)) if items.len() == 2 => {
                let sv = eval_operand(src, state, vars);
                if let Some(packed) = sv.e4m3_load {
                    let halves = packed.split(inst).unwrap_or_else(|| {
                        std::array::from_fn(|_| RegState::opaque("invalid packed E4M3 split"))
                    });
                    for (item, half) in items.iter().zip(halves) {
                        if let Operand::Reg(dst) = item {
                            write_reg(dst, half, inst, state);
                        }
                    }
                    return;
                }
                let (lo_e, hi_e) = if let Some(pack) = sv.pack2 {
                    *pack
                } else if let TensorExpr::Load { buf, coords } = sv.expr
                    && sv.load_width_bytes == Some(4)
                    && spec_buf_dtype(&buf, ctx.spec).is_some_and(|dt| dt.elem_bytes() == 2)
                {
                    let mut hi_coords = coords.clone();
                    if let Some(last) = hi_coords.last_mut() {
                        *last = last.add(&IdxExpr::constant(1));
                    }
                    (
                        TensorExpr::Load {
                            buf: buf.clone(),
                            coords,
                        },
                        TensorExpr::Load {
                            buf,
                            coords: hi_coords,
                        },
                    )
                } else {
                    (
                        TensorExpr::Opaque("unpacked mov low lane".to_string()),
                        TensorExpr::Opaque("unpacked mov high lane".to_string()),
                    )
                };
                if let Operand::Reg(r0) = &items[0] {
                    write_reg(r0, RegState::from_expr(lo_e), inst, state);
                }
                if let Operand::Reg(r1) = &items[1] {
                    write_reg(r1, RegState::from_expr(hi_e), inst, state);
                }
            }
            (Some(Operand::Reg(dst)), Some(src)) => {
                let rv = eval_operand(src, state, vars);
                write_reg(dst, rv, inst, state);
            }
            _ => {}
        },
        "cvt" => {
            if inst.operands.len() >= 3
                && (inst.has_modifier("bf16x2")
                    || inst.has_modifier("f16x2")
                    || inst.has_modifier("e4m3x2")
                    || inst.has_modifier("e5m2x2")
                    || inst.has_modifier("ue8m0x2"))
                && let (Some(Operand::Reg(dst)), Some(hi_op), Some(lo_op)) = (
                    inst.operands.first(),
                    inst.operands.get(1),
                    inst.operands.get(2),
                )
            {
                let hi_raw = eval_operand(hi_op, state, vars).expr;
                let lo_raw = eval_operand(lo_op, state, vars).expr;
                let (lo_e, hi_e) = if inst.has_modifier("bf16x2") {
                    (
                        expr_unary(UnaryMathOp::RoundTo(SpecDType::Bf16), lo_raw),
                        expr_unary(UnaryMathOp::RoundTo(SpecDType::Bf16), hi_raw),
                    )
                } else if inst.has_modifier("f16x2") {
                    (
                        expr_unary(UnaryMathOp::RoundTo(SpecDType::F16), lo_raw),
                        expr_unary(UnaryMathOp::RoundTo(SpecDType::F16), hi_raw),
                    )
                } else if inst.has_modifier("e5m2x2") {
                    (
                        expr_unary(UnaryMathOp::RoundTo(SpecDType::E5m2), lo_raw),
                        expr_unary(UnaryMathOp::RoundTo(SpecDType::E5m2), hi_raw),
                    )
                } else if inst.has_modifier("ue8m0x2") {
                    if inst.has_modifier("rp") {
                        (
                            lift_quant_scale(lo_raw, BlockQuantFormat::Mxfp8Ue8m0B32),
                            lift_quant_scale(hi_raw, BlockQuantFormat::Mxfp8Ue8m0B32),
                        )
                    } else {
                        (
                            TensorExpr::Opaque(
                                "ue8m0x2 scale conversion requires .rp rounding modifier"
                                    .to_string(),
                            ),
                            TensorExpr::Opaque(
                                "ue8m0x2 scale conversion requires .rp rounding modifier"
                                    .to_string(),
                            ),
                        )
                    }
                } else {
                    (
                        lift_e4m3_quant_or_round(lo_raw),
                        lift_e4m3_quant_or_round(hi_raw),
                    )
                };
                let mut rs = RegState::from_expr(lo_e.clone());
                rs.pack2 = Some(Box::new((lo_e, hi_e)));
                write_reg(dst, rs, inst, state);
            } else if let (Some(Operand::Reg(dst)), Some(src)) =
                (inst.operands.first(), inst.operands.get(1))
            {
                let sv = eval_operand(src, state, vars);
                if let Some(packed) = sv.e4m3_load {
                    write_reg(dst, packed.widen(inst), inst, state);
                    return;
                }
                // Keep the existing two-FP32 rounding path, never reinterpret a raw load.
                if inst.has_modifier("e4m3x2")
                    && !sv.pack2.as_deref().is_some_and(e4m3::is_rounded_pair)
                {
                    write_reg(
                        dst,
                        RegState::opaque("expected a checked E4M3 pair"),
                        inst,
                        state,
                    );
                    return;
                }
                let dtypes: Vec<&str> = inst
                    .modifiers
                    .iter()
                    .map(String::as_str)
                    .filter(|m| {
                        matches!(
                            *m,
                            "f16"
                                | "f16x2"
                                | "bf16"
                                | "bf16x2"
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
                                | "e4m3x2"
                                | "e5m2"
                                | "e5m2x2"
                                | "e2m1"
                                | "ue8m0"
                                | "ue8m0x2"
                                | "ue4m3"
                        )
                    })
                    .collect();
                let dst_ty = dtypes.first().copied().unwrap_or("");
                if state.track_topk
                    && (sv.argmax_track.is_some()
                        || matches!(
                            sv.expr,
                            TensorExpr::TopK {
                                output: TopKOutputKind::Index,
                                ..
                            } | TensorExpr::Reduce {
                                kind: ExprReduceKind::ArgMax,
                                ..
                            }
                        ))
                {
                    write_reg(
                        dst,
                        RegState::opaque("unsupported conversion of ranked winner"),
                        inst,
                        state,
                    );
                    return;
                }
                let out = match dst_ty {
                    "bf16" => RegState::from_expr(expr_unary(
                        UnaryMathOp::RoundTo(SpecDType::Bf16),
                        sv.expr,
                    )),
                    "f16" => RegState::from_expr(expr_unary(
                        UnaryMathOp::RoundTo(SpecDType::F16),
                        sv.expr,
                    )),
                    "e4m3" => RegState::from_expr(lift_e4m3_quant_or_round(sv.expr)),
                    "e5m2" => RegState::from_expr(expr_unary(
                        UnaryMathOp::RoundTo(SpecDType::E5m2),
                        sv.expr,
                    )),
                    "ue8m0" | "ue8m0x2" => {
                        if inst.has_modifier("rp") {
                            RegState::from_expr(lift_quant_scale(
                                sv.expr,
                                BlockQuantFormat::Mxfp8Ue8m0B32,
                            ))
                        } else {
                            RegState::from_expr(TensorExpr::Opaque(
                                "ue8m0 scale conversion requires .rp rounding modifier".to_string(),
                            ))
                        }
                    }
                    "ue4m3" => RegState::from_expr(lift_quant_scale(
                        sv.expr,
                        BlockQuantFormat::Nvfp4Ue4m3B16,
                    )),
                    "f32"
                        if inst.has_modifier("sat")
                            && !inst
                                .modifiers
                                .iter()
                                .any(|m| matches!(m.as_str(), "rni" | "rmi" | "rpi" | "rzi")) =>
                    {
                        if inst.modifiers == ["sat", "f32", "f32"]
                            && super::topk::is_ranked_probability(&sv.expr)
                        {
                            write_reg(dst, sv, inst, state);
                            return;
                        }
                        let clamped = expr_binary(
                            BinaryMathOp::Min,
                            expr_binary(
                                BinaryMathOp::Max,
                                sv.expr,
                                TensorExpr::Const(ScalarConst::from_int(0)),
                            ),
                            TensorExpr::Const(ScalarConst::from_int(1)),
                        );
                        let mut rv = RegState::from_expr(clamped);
                        rv.sat01 = true;
                        rv
                    }
                    // Integer rounding, narrowing, or a mismatched source
                    // format can change ordering. Only an exact widening
                    // from the declared input type is transparent here.
                    _ if state.track_topk => {
                        if let TensorExpr::Load { buf, .. } = &sv.expr
                            && ((inst.modifiers == ["f32", "bf16"]
                                && spec_buf_dtype(buf, ctx.spec) == Some(SpecDType::Bf16))
                                || (inst.modifiers == ["f32", "f16"]
                                    && spec_buf_dtype(buf, ctx.spec) == Some(SpecDType::F16)))
                        {
                            sv
                        } else {
                            RegState::opaque("unsupported conversion in ranked kernel")
                        }
                    }
                    _ => sv,
                };
                write_reg(dst, out, inst, state);
            }
        }
        "shfl" => {
            if let (Some(dst_op), Some(src_op)) = (inst.operands.first(), inst.operands.get(1)) {
                let mut sv = eval_operand(src_op, state, vars);
                // A shuffle cannot preserve the source thread's packed coordinates.
                sv.e4m3_load = None;
                if sv.argmax_track.is_none()
                    && let Operand::Reg(src) = src_op
                    && let Some(t) = ArgMaxTrack::seed_warp(&sv, state, ctx)
                {
                    sv.argmax_track = Some(Box::new(t));
                    state.regs.insert(src.clone(), sv.clone());
                }
                if let Some(t) = &sv.argmax_track {
                    sv = t
                        .shuffle(inst, state, vars)
                        .unwrap_or_else(|| RegState::opaque("unsupported ArgMax shuffle"));
                } else if state.track_topk {
                    // A shuffle must not retain the sender's raw tid or load
                    // expression, even before the first recognized pair.
                    sv = RegState::opaque("untracked shuffle in ranked kernel");
                }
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
                let va = eval_operand(a, state, vars);
                let vb = eval_operand(b, state, vars);
                let is_int = inst
                    .modifiers
                    .iter()
                    .any(|m| matches!(m.as_str(), "u32" | "s32" | "u64" | "s64" | "u16" | "s16"));
                if let Some(prs) = try_fold_peer_reduce(&va, &vb, PeerReduceKind::Sum, vars) {
                    let mat = materialize_partial_reduce(&prs, vars, ctx);
                    let mut rv = RegState::from_expr(mat);
                    rv.partial_reduce = Some(prs);
                    write_reg(dst, rv, inst, state);
                } else {
                    let mut rv = RegState::from_expr(expr_add(va.expr, vb.expr));
                    if is_int && let (Some(ia), Some(ib)) = (va.idx_expr, vb.idx_expr) {
                        rv.idx_expr = Some(ia.add(&ib));
                    }
                    write_reg(dst, rv, inst, state);
                }
            }
        }
        "sub" => {
            if let (Some(Operand::Reg(dst)), Some(a), Some(b)) = (
                inst.operands.first(),
                inst.operands.get(1),
                inst.operands.get(2),
            ) {
                let va = eval_operand(a, state, vars);
                let vb = eval_operand(b, state, vars);
                let mut rv = RegState::from_expr(expr_sub(va.expr, vb.expr));
                if let (Some(ia), Some(ib)) = (va.idx_expr, vb.idx_expr) {
                    rv.idx_expr = Some(ia.sub(&ib));
                }
                write_reg(dst, rv, inst, state);
            }
        }
        "mul" => {
            if let (Some(Operand::Reg(dst)), Some(a), Some(b)) = (
                inst.operands.first(),
                inst.operands.get(1),
                inst.operands.get(2),
            ) {
                let va = eval_operand(a, state, vars);
                let vb = eval_operand(b, state, vars);
                let mut rv = RegState::from_expr(expr_mul(va.expr, vb.expr));
                if let (Some(ia), Some(ib)) = (va.idx_expr, vb.idx_expr) {
                    if let Some(c) = ia.as_const() {
                        rv.idx_expr = Some(ib.scale(c));
                    } else if let Some(c) = ib.as_const() {
                        rv.idx_expr = Some(ia.scale(c));
                    }
                }
                write_reg(dst, rv, inst, state);
            }
        }
        "fma" | "mad" => {
            if let (Some(Operand::Reg(dst)), Some(a), Some(b), Some(c)) = (
                inst.operands.first(),
                inst.operands.get(1),
                inst.operands.get(2),
                inst.operands.get(3),
            ) {
                let va = eval_operand(a, state, vars);
                let vb = eval_operand(b, state, vars);
                let vc = eval_operand(c, state, vars);
                if (op == "fma" || inst.has_modifier("f32"))
                    && inst.has_modifier("f32")
                    && !inst.has_modifier("ftz")
                    && !inst.has_modifier("sat")
                    && let Some(c_base) = const_exact_f32(&vc.expr)
                    && let Some(c_scale) = if va.sat01 {
                        const_exact_f32(&vb.expr)
                    } else if vb.sat01 {
                        const_exact_f32(&va.expr)
                    } else {
                        None
                    }
                {
                    let e0 = f64::from(c_base);
                    let e1 = f64::from(c_base) + f64::from(c_scale);
                    let lo = e0.min(e1).floor();
                    let hi = e0.max(e1).ceil();
                    // In `[1.5 * 2^23 + 1, 1.5 * 2^23 + 254]`, every IEEE-754 f32 value is an
                    // exact integer `0x4B400000 + k` (`1 <= k <= 254`), so `(bits << 23)` is
                    // bit-for-bit `2^(k - 127)` for the exact same integer `n = k - 127`.
                    if lo >= 12_582_913.0 && hi <= 12_583_166.0 {
                        let n_sym = ctx.fresh_magic_exp_sym();
                        let mut rv = RegState::from_expr(expr_add(
                            TensorExpr::Const(ScalarConst::from_int(12_583_039)),
                            TensorExpr::ScalarParam(n_sym.clone()),
                        ));
                        rv.magic_exp_tag = Some(n_sym);
                        write_reg(dst, rv, inst, state);
                        return;
                    }
                }
                let expr = if op == "fma" || inst.has_modifier("f32") || inst.has_modifier("f64") {
                    expr_fma(va.expr, vb.expr, vc.expr)
                } else {
                    expr_add(expr_mul(va.expr, vb.expr), vc.expr)
                };
                write_reg(dst, RegState::from_expr(expr), inst, state);
            }
        }
        "shl" => {
            if let (Some(Operand::Reg(dst)), Some(a), Some(b)) = (
                inst.operands.first(),
                inst.operands.get(1),
                inst.operands.get(2),
            ) {
                let va = eval_operand(a, state, vars);
                if (inst.has_modifier("b32") || inst.has_modifier("u32"))
                    && matches!(b, Operand::ImmInt(23))
                    && let Some(n_sym) = va.magic_exp_tag
                {
                    write_reg(
                        dst,
                        RegState::from_expr(expr_unary(
                            UnaryMathOp::Exp2,
                            TensorExpr::ScalarParam(n_sym),
                        )),
                        inst,
                        state,
                    );
                } else {
                    write_reg(dst, RegState::opaque("unmodeled `shl`"), inst, state);
                }
            }
        }
        "div" => {
            if let (Some(Operand::Reg(dst)), Some(a), Some(b)) = (
                inst.operands.first(),
                inst.operands.get(1),
                inst.operands.get(2),
            ) {
                let va = eval_operand(a, state, vars);
                let vb = eval_operand(b, state, vars);
                write_reg(
                    dst,
                    RegState::from_expr(expr_div(va.expr, vb.expr)),
                    inst,
                    state,
                );
            }
        }
        "rcp" => {
            if let (Some(Operand::Reg(dst)), Some(a)) =
                (inst.operands.first(), inst.operands.get(1))
            {
                let va = eval_operand(a, state, vars);
                write_reg(
                    dst,
                    RegState::from_expr(expr_div(
                        TensorExpr::Const(ScalarConst::from_int(1)),
                        va.expr,
                    )),
                    inst,
                    state,
                );
            }
        }
        "sqrt" => {
            if let (Some(Operand::Reg(dst)), Some(a)) =
                (inst.operands.first(), inst.operands.get(1))
            {
                let va = eval_operand(a, state, vars);
                write_reg(
                    dst,
                    RegState::from_expr(expr_unary(UnaryMathOp::Sqrt, va.expr)),
                    inst,
                    state,
                );
            }
        }
        "rsqrt" => {
            if let (Some(Operand::Reg(dst)), Some(a)) =
                (inst.operands.first(), inst.operands.get(1))
            {
                let va = eval_operand(a, state, vars);
                write_reg(
                    dst,
                    RegState::from_expr(expr_unary(UnaryMathOp::Rsqrt, va.expr)),
                    inst,
                    state,
                );
            }
        }
        "ex2" => {
            if let (Some(Operand::Reg(dst)), Some(a)) =
                (inst.operands.first(), inst.operands.get(1))
            {
                let va = eval_operand(a, state, vars);
                write_reg(
                    dst,
                    RegState::from_expr(expr_unary(UnaryMathOp::Exp2, va.expr)),
                    inst,
                    state,
                );
            }
        }
        "lg2" => {
            if let (Some(Operand::Reg(dst)), Some(a)) =
                (inst.operands.first(), inst.operands.get(1))
            {
                let va = eval_operand(a, state, vars);
                write_reg(
                    dst,
                    RegState::from_expr(expr_unary(UnaryMathOp::Log2, va.expr)),
                    inst,
                    state,
                );
            }
        }
        "tanh" => {
            if let (Some(Operand::Reg(dst)), Some(a)) =
                (inst.operands.first(), inst.operands.get(1))
            {
                let va = eval_operand(a, state, vars);
                write_reg(
                    dst,
                    RegState::from_expr(expr_unary(UnaryMathOp::Tanh, va.expr)),
                    inst,
                    state,
                );
            }
        }
        "sin" => {
            if let (Some(Operand::Reg(dst)), Some(a)) =
                (inst.operands.first(), inst.operands.get(1))
            {
                let va = eval_operand(a, state, vars);
                write_reg(
                    dst,
                    RegState::from_expr(expr_unary(UnaryMathOp::Sin, va.expr)),
                    inst,
                    state,
                );
            }
        }
        "cos" => {
            if let (Some(Operand::Reg(dst)), Some(a)) =
                (inst.operands.first(), inst.operands.get(1))
            {
                let va = eval_operand(a, state, vars);
                write_reg(
                    dst,
                    RegState::from_expr(expr_unary(UnaryMathOp::Cos, va.expr)),
                    inst,
                    state,
                );
            }
        }
        "abs" => {
            if let (Some(Operand::Reg(dst)), Some(a)) =
                (inst.operands.first(), inst.operands.get(1))
            {
                let va = eval_operand(a, state, vars);
                write_reg(
                    dst,
                    RegState::from_expr(expr_unary(UnaryMathOp::Abs, va.expr)),
                    inst,
                    state,
                );
            }
        }
        "neg" => {
            if let (Some(Operand::Reg(dst)), Some(a)) =
                (inst.operands.first(), inst.operands.get(1))
            {
                let va = eval_operand(a, state, vars);
                write_reg(dst, RegState::from_expr(expr_neg(va.expr)), inst, state);
            }
        }
        "max" => {
            if let (Some(Operand::Reg(dst)), Some(a), Some(b)) = (
                inst.operands.first(),
                inst.operands.get(1),
                inst.operands.get(2),
            ) {
                let va = eval_operand(a, state, vars);
                let vb = eval_operand(b, state, vars);
                if va.argmax_track.is_some() || vb.argmax_track.is_some() {
                    let rv = if inst.modifiers == ["f32"] && inst.guard.is_none() {
                        ArgMaxTrack::maximum(&va, &vb)
                    } else {
                        None
                    };
                    write_reg(
                        dst,
                        rv.unwrap_or_else(|| RegState::opaque("unpaired ArgMax max")),
                        inst,
                        state,
                    );
                    return;
                }
                let fc = if state.track_topk && inst.modifiers == ["f32"] {
                    let fa = va.to_float_cond(false);
                    let fb = vb.to_float_cond(false);
                    FloatCondVal::try_select(CmpOp::Gt, fa.clone(), fb.clone(), fa, fb)
                        .map(Box::new)
                } else {
                    None
                };
                if let Some(prs) = try_fold_peer_reduce(&va, &vb, PeerReduceKind::Max, vars) {
                    let mat = materialize_partial_reduce(&prs, vars, ctx);
                    let mut rv = RegState::from_expr(mat);
                    rv.partial_reduce = Some(prs);
                    rv.float_cond = fc;
                    write_reg(dst, rv, inst, state);
                } else {
                    let mut rv =
                        RegState::from_expr(expr_binary(BinaryMathOp::Max, va.expr, vb.expr));
                    rv.float_cond = fc;
                    write_reg(dst, rv, inst, state);
                }
            }
        }
        "min" => {
            if let (Some(Operand::Reg(dst)), Some(a), Some(b)) = (
                inst.operands.first(),
                inst.operands.get(1),
                inst.operands.get(2),
            ) {
                let va = eval_operand(a, state, vars);
                let vb = eval_operand(b, state, vars);
                if va.argmax_track.is_some() || vb.argmax_track.is_some() {
                    let rv = if inst.modifiers == ["u32"] && inst.guard.is_none() {
                        ArgMaxTrack::min_index(&va, &vb)
                    } else {
                        None
                    };
                    write_reg(
                        dst,
                        rv.unwrap_or_else(|| RegState::opaque("unpaired ArgMax min")),
                        inst,
                        state,
                    );
                    return;
                }
                let fc = if state.track_topk && inst.modifiers == ["f32"] {
                    let fa = va.to_float_cond(false);
                    let fb = vb.to_float_cond(false);
                    FloatCondVal::try_select(CmpOp::Lt, fa.clone(), fb.clone(), fa, fb)
                        .map(Box::new)
                } else {
                    None
                };
                if let Some(prs) = try_fold_peer_reduce(&va, &vb, PeerReduceKind::Min, vars) {
                    let mat = materialize_partial_reduce(&prs, vars, ctx);
                    let mut rv = RegState::from_expr(mat);
                    rv.partial_reduce = Some(prs);
                    rv.float_cond = fc;
                    write_reg(dst, rv, inst, state);
                } else {
                    let mut rv =
                        RegState::from_expr(expr_binary(BinaryMathOp::Min, va.expr, vb.expr));
                    rv.float_cond = fc;
                    write_reg(dst, rv, inst, state);
                }
            }
        }
        "selp" => {
            if let (Some(Operand::Reg(dst)), Some(a), Some(b), Some(p)) = (
                inst.operands.first(),
                inst.operands.get(1),
                inst.operands.get(2),
                inst.operands.get(3),
            ) {
                let va = eval_operand(a, state, vars);
                let vb = eval_operand(b, state, vars);
                let prefer_idx = inst.has_modifier("u32")
                    || inst.has_modifier("s32")
                    || inst.has_modifier("b32")
                    || inst.has_modifier("u64")
                    || inst.has_modifier("s64");
                let rv = if va.argmax_track.is_some() || vb.argmax_track.is_some() {
                    if let Operand::Reg(pr) = p
                        && inst.modifiers == ["u32"]
                        && inst.guard.is_none()
                        && let Some(fp) = state.float_preds.get(pr)
                        && let Some(rv) = ArgMaxTrack::select(&va, &vb, fp)
                    {
                        rv
                    } else {
                        RegState::opaque("unpaired ArgMax index selection")
                    }
                } else {
                    eval_selp(va, vb, p, prefer_idx, state)
                };
                write_reg(dst, rv, inst, state);
            }
        }
        "mma" => {
            if let Some(Operand::Tuple(d_items)) = inst.operands.first() {
                let k_bid = ctx.fresh_bound_id();
                match eval_mma(inst, vars, ctx.spec, k_bid, |o| {
                    eval_operand(o, state, vars).into_mma_view()
                }) {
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
        "wgmma" => {
            if inst.has_modifier("mma_async")
                && let Some(Operand::Tuple(d_items)) = inst.operands.first()
            {
                let res = if let Some(site) = ctx.lowered.sites.wgmma_sites.get(&inst.site_id) {
                    let b_off = ctx.expand_linear(&site.b_byte_offset, state);
                    let a_off_opt = site
                        .a_byte_offset
                        .as_ref()
                        .map(|o| ctx.expand_linear(o, state));
                    let a_cow = match (site.a_region_id, a_off_opt.as_ref()) {
                        (Some(rid), Some(a_off)) => {
                            let span = compute_affine_span(
                                a_off,
                                site.a_sbo_bytes.max(32),
                                vars,
                                site.a_swizzle,
                            );
                            state.find_smem_slice(rid, span)
                        }
                        _ => None,
                    };
                    let b_span =
                        compute_affine_span(&b_off, site.b_sbo_bytes.max(32), vars, site.b_swizzle);
                    let b_cow = state.find_smem_slice(site.b_region_id, b_span);
                    let a_src = site.a_region_id.and_then(|rid| {
                        resolve_matrix_smem_source(
                            rid,
                            a_cow.as_deref(),
                            true,
                            &ctx.lowered.launch_contract,
                            vars,
                        )
                    });
                    let b_src = resolve_matrix_smem_source(
                        site.b_region_id,
                        b_cow.as_deref(),
                        true,
                        &ctx.lowered.launch_contract,
                        vars,
                    );
                    if let Some(bs) = b_src {
                        let k_bid = ctx.fresh_bound_id();
                        eval_wgmma(
                            inst,
                            site,
                            a_src,
                            a_off_opt.as_ref(),
                            bs,
                            &b_off,
                            vars,
                            ctx.spec,
                            k_bid,
                            |o| eval_operand(o, state, vars).into_mma_view(),
                        )
                    } else {
                        Err("wgmma B operand missing verified synced SMEM tile".to_string())
                    }
                } else {
                    Err("wgmma site metadata missing".to_string())
                };
                match res {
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
            if let Some(Operand::Reg(p)) = inst.operands.first() {
                state.known_preds.remove(p);
                state.pred_cmps.remove(p);
                state.float_preds.remove(p);
                if let Some(pv) = ctx.lowered.sites.setp_preds.get(&inst.site_id)
                    && let Some(formula) = ctx.expand_pred_val(pv, state)
                {
                    state.pred_cmps.insert(p.clone(), formula);
                    state.float_preds.remove(p);
                } else if !ctx.lowered.sites.setp_preds.contains_key(&inst.site_id)
                    && let Some(cmp) = ctx.lowered.sites.setp_cmps.get(&inst.site_id)
                {
                    state
                        .pred_cmps
                        .insert(p.clone(), PredFormula::Atom(ctx.expand_cmp(cmp, state)));
                    state.float_preds.remove(p);
                } else if (inst.has_modifier("f32") || inst.has_modifier("f64"))
                    && let (Some(a), Some(b)) = (inst.operands.get(1), inst.operands.get(2))
                    && let Some(cmp_op) = inst.parse_setp_cmp()
                {
                    let va = eval_operand(a, state, vars);
                    let vb = eval_operand(b, state, vars);
                    let peer_xor = va.shfl_bfly_xor.or(vb.shfl_bfly_xor);
                    let lhs_fc = va.float_cond.clone();
                    let rhs_fc = vb.float_cond.clone();
                    state.float_preds.insert(
                        p.clone(),
                        FloatPred {
                            op: cmp_op,
                            compared: if inst.guard.is_none()
                                && inst.has_modifier("f32")
                                && inst.modifiers.len() == 2
                                && inst.operands.len() == 3
                            {
                                ArgMaxTrack::compare(&va, &vb)
                            } else {
                                None
                            },
                            lhs: va.expr,
                            rhs: vb.expr,
                            lhs_fc,
                            rhs_fc,
                            peer_xor,
                        },
                    );
                    state.pred_cmps.remove(p);
                }
            }
        }
        "multimem" => {
            if inst.has_modifier("ld_reduce") {
                let site_data = ctx.lowered.sites.global_sites.get(&inst.site_id).map(|s| {
                    (
                        s.buf_name.clone(),
                        s.coords
                            .iter()
                            .map(|c| ctx.expand_linear(c, state))
                            .collect::<Vec<_>>(),
                        s.width_elems,
                        s.width_bytes,
                    )
                });
                let ws_idx_opt = ctx
                    .lowered
                    .launch_contract
                    .world_size
                    .as_ref()
                    .map(|ws| ctx.expand_linear(ws, state));
                if let (Some((buf_name, base_coords, width_elems, width_bytes)), Some(ws_idx)) =
                    (site_data, ws_idx_opt)
                    && !base_coords.is_empty()
                {
                    let packed_round = if inst.has_modifier("bf16x2") {
                        Some(SpecDType::Bf16)
                    } else if inst.has_modifier("f16x2") {
                        Some(SpecDType::F16)
                    } else {
                        None
                    };
                    let mut make_reduce_elem = |elem_offset: i64| -> TensorExpr {
                        let bid = ctx.fresh_bound_id();
                        let mut coords = base_coords.clone();
                        coords[0] = IdxExpr::bound(bid);
                        if elem_offset != 0
                            && let Some(last) = coords.last_mut()
                        {
                            *last = last.add(&IdxExpr::constant(elem_offset));
                        }
                        let sum = TensorExpr::Reduce {
                            kind: ExprReduceKind::Sum,
                            bound_id: bid,
                            lo: IdxExpr::zero(),
                            hi: ws_idx.clone(),
                            step: 1,
                            body: Box::new(TensorExpr::Load {
                                buf: buf_name.clone(),
                                coords,
                            }),
                        };
                        if let Some(rdt) = packed_round {
                            expr_unary(UnaryMathOp::RoundTo(rdt), sum)
                        } else {
                            sum
                        }
                    };
                    match inst.operands.first() {
                        Some(Operand::Reg(dst)) => {
                            let rs = if packed_round.is_some() {
                                let lo = make_reduce_elem(0);
                                let hi = make_reduce_elem(1);
                                let mut r = RegState::from_expr(lo.clone());
                                r.pack2 = Some(Box::new((lo, hi)));
                                r
                            } else {
                                RegState::from_expr(make_reduce_elem(0))
                            };
                            write_reg(dst, rs, inst, state);
                        }
                        Some(Operand::Tuple(items)) if !items.is_empty() => {
                            let per_item_elems =
                                (i64::from(width_elems) / (items.len() as i64)).max(1);
                            let per_item_bytes = (width_bytes / (items.len() as u32)).max(1);
                            for (k, it) in items.iter().enumerate() {
                                if let Operand::Reg(dst) = it {
                                    let base_off = (k as i64) * per_item_elems;
                                    let rs = if packed_round.is_some() && per_item_elems == 2 {
                                        let lo = make_reduce_elem(base_off);
                                        let hi = make_reduce_elem(base_off + 1);
                                        let mut r = RegState::from_load(lo.clone(), per_item_bytes);
                                        r.pack2 = Some(Box::new((lo, hi)));
                                        r
                                    } else {
                                        RegState::from_load(
                                            make_reduce_elem(base_off),
                                            per_item_bytes,
                                        )
                                    };
                                    write_reg(dst, rs, inst, state);
                                }
                            }
                        }
                        _ => {}
                    }
                } else if let Some(dst_op) = inst.operands.first() {
                    match dst_op {
                        Operand::Reg(dst) => {
                            write_reg(
                                dst,
                                RegState::opaque("unlifted multimem.ld_reduce"),
                                inst,
                                state,
                            );
                        }
                        Operand::Tuple(items) => {
                            for it in items {
                                if let Operand::Reg(dst) = it {
                                    write_reg(
                                        dst,
                                        RegState::opaque("unlifted multimem.ld_reduce"),
                                        inst,
                                        state,
                                    );
                                }
                            }
                        }
                        _ => {}
                    }
                }
            } else if inst.has_modifier("st")
                && let Some(site) = ctx.lowered.sites.global_sites.get(&inst.site_id)
            {
                if !record_stores {
                    return;
                }
                if let Some(g) = &inst.guard
                    && eval_guard_known(&g.pred_reg, g.negated, state) == Some(false)
                {
                    return;
                }
                let base_coords: Vec<LinearExpr> = site
                    .coords
                    .iter()
                    .map(|c| {
                        let idx =
                            state.simplify_idx_with_cta_eqs(&ctx.expand_linear(c, state), vars);
                        idx.to_linear_with_table(vars)
                            .unwrap_or_else(|| c.duplicate())
                    })
                    .collect();
                let store_guards: Vec<LinearCmp> =
                    site.guards.iter().map(LinearCmp::duplicate).collect();
                let buf_name = site.buf_name.clone();
                let width_elems = site.width_elems;
                let broadcast_rank = site.broadcast_rank_axis && !base_coords.is_empty();
                let rank_targets: &[i64] = if broadcast_rank { &[0, 1] } else { &[0] };

                match inst.operands.get(1) {
                    Some(Operand::Tuple(items)) if !items.is_empty() => {
                        let per_item_elems = (i64::from(width_elems) / (items.len() as i64)).max(1);
                        for &target_r in rank_targets {
                            let mut tgt_base: Vec<LinearExpr> =
                                base_coords.iter().map(LinearExpr::duplicate).collect();
                            if broadcast_rank {
                                tgt_base[0] = LinearExpr::constant(target_r);
                            }
                            for (k, it) in items.iter().enumerate() {
                                let mut rv = eval_operand(it, state, vars);
                                rv.expr = state.simplify_with_cta_eqs(&rv.expr, vars);
                                if let Some(ref mut p) = rv.pack2 {
                                    p.0 = state.simplify_with_cta_eqs(&p.0, vars);
                                    p.1 = state.simplify_with_cta_eqs(&p.1, vars);
                                }
                                emit_recorded_store(
                                    &buf_name,
                                    src_line,
                                    add_const_to_last_linear(
                                        &tgt_base,
                                        (k as i64) * per_item_elems,
                                    ),
                                    store_guards.iter().map(LinearCmp::duplicate).collect(),
                                    StoreOp::Write,
                                    per_item_elems,
                                    None,
                                    rv,
                                    ctx,
                                );
                            }
                        }
                    }
                    Some(val_op) => {
                        for &target_r in rank_targets {
                            let mut tgt_base: Vec<LinearExpr> =
                                base_coords.iter().map(LinearExpr::duplicate).collect();
                            if broadcast_rank {
                                tgt_base[0] = LinearExpr::constant(target_r);
                            }
                            let mut rv = eval_operand(val_op, state, vars);
                            rv.expr = state.simplify_with_cta_eqs(&rv.expr, vars);
                            if let Some(ref mut p) = rv.pack2 {
                                p.0 = state.simplify_with_cta_eqs(&p.0, vars);
                                p.1 = state.simplify_with_cta_eqs(&p.1, vars);
                            }
                            emit_recorded_store(
                                &buf_name,
                                src_line,
                                tgt_base,
                                store_guards.iter().map(LinearCmp::duplicate).collect(),
                                StoreOp::Write,
                                i64::from(width_elems.max(1)),
                                None,
                                rv,
                                ctx,
                            );
                        }
                    }
                    None => {}
                }
            }
        }
        "ret" | "exit" => {
            if let Some(guard) = &inst.guard {
                state.record_path_predicate(&guard.pred_reg, !guard.negated);
            }
        }
        "mbarrier" | "griddepcontrol" | "elect" | "bra" | "cvta" | "mapa" | "discard"
        | "setmaxnreg" | "call" => {}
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

fn eval_selp(
    va: RegState,
    vb: RegState,
    p_op: &Operand,
    prefer_idx: bool,
    state: &LiftState,
) -> RegState {
    let is_peer_xor_pred = matches!(
        p_op,
        Operand::Reg(pr) if state.float_preds.get(pr).is_some_and(|fp| fp.peer_xor.is_some())
    );
    if !is_peer_xor_pred
        && va.expr == vb.expr
        && va.e4m3_load == vb.e4m3_load
        && va.float_cond == vb.float_cond
        && va.idx_expr == vb.idx_expr
        && va.argmax_track.is_none()
        && vb.argmax_track.is_none()
    {
        return va;
    }
    let Operand::Reg(pred_reg) = p_op else {
        return RegState::opaque("selp with non-register predicate");
    };
    if let Some(&truth) = state.known_preds.get(pred_reg) {
        return if truth { va } else { vb };
    }
    if let Some(f) = state.pred_cmps.get(pred_reg) {
        if let Some(truth) = f.eval_const(state) {
            return if truth { va } else { vb };
        }
        return RegState::from_expr(f.build_ite(va.expr, vb.expr));
    }
    if let Some(fp) = state.float_preds.get(pred_reg) {
        let selp_fc = if state.track_topk && fp.peer_xor.is_none() {
            let lhs_fc = fp
                .lhs_fc
                .as_deref()
                .cloned()
                .unwrap_or_else(|| FloatCondVal::Expr(fp.lhs.clone()));
            let rhs_fc = fp
                .rhs_fc
                .as_deref()
                .cloned()
                .unwrap_or_else(|| FloatCondVal::Expr(fp.rhs.clone()));
            FloatCondVal::try_select(
                fp.op,
                lhs_fc,
                rhs_fc,
                va.to_float_cond(prefer_idx),
                vb.to_float_cond(prefer_idx),
            )
            .map(Box::new)
        } else {
            None
        };
        // 1. Floating-point `max`/`min` via `setp.gt/lt.f32` + `selp.f32`.
        if matches!(fp.op, CmpOp::Gt | CmpOp::Ge) && fp.lhs == va.expr && fp.rhs == vb.expr {
            let mut rv = RegState::from_expr(expr_binary(BinaryMathOp::Max, vb.expr, va.expr));
            rv.float_cond = selp_fc;
            return rv;
        }
        if matches!(fp.op, CmpOp::Lt | CmpOp::Le) && fp.lhs == vb.expr && fp.rhs == va.expr {
            let mut rv = RegState::from_expr(expr_binary(BinaryMathOp::Max, vb.expr, va.expr));
            rv.float_cond = selp_fc;
            return rv;
        }
        if matches!(fp.op, CmpOp::Lt | CmpOp::Le) && fp.lhs == va.expr && fp.rhs == vb.expr {
            let mut rv = RegState::from_expr(expr_binary(BinaryMathOp::Min, vb.expr, va.expr));
            rv.float_cond = selp_fc;
            return rv;
        }
        if matches!(fp.op, CmpOp::Gt | CmpOp::Ge) && fp.lhs == vb.expr && fp.rhs == va.expr {
            let mut rv = RegState::from_expr(expr_binary(BinaryMathOp::Min, vb.expr, va.expr));
            rv.float_cond = selp_fc;
            return rv;
        }

        // 3. `PointwiseOp::Where` (`cond != 0.0 ? t : f` or `cond == 0.0 ? f : t`) matching `spec_lower`.
        if matches!(fp.op, CmpOp::Ne) && matches!(&fp.rhs, TensorExpr::Const(c) if c.is_zero()) {
            let is_zero = expr_binary(
                BinaryMathOp::CmpEq,
                fp.lhs.clone(),
                TensorExpr::Const(ScalarConst::from_int(0)),
            );
            let is_nz = expr_sub(TensorExpr::Const(ScalarConst::from_int(1)), is_zero.clone());
            return RegState::from_expr(expr_add(
                expr_mul(is_nz, va.expr),
                expr_mul(is_zero, vb.expr),
            ));
        }
        if matches!(fp.op, CmpOp::Eq) && matches!(&fp.rhs, TensorExpr::Const(c) if c.is_zero()) {
            let is_zero = expr_binary(
                BinaryMathOp::CmpEq,
                fp.lhs.clone(),
                TensorExpr::Const(ScalarConst::from_int(0)),
            );
            let is_nz = expr_sub(TensorExpr::Const(ScalarConst::from_int(1)), is_zero.clone());
            return RegState::from_expr(expr_add(
                expr_mul(is_nz, vb.expr),
                expr_mul(is_zero, va.expr),
            ));
        }

        // 4. Direct comparison-to-0/1 (`selp.f32 d, 1.0, 0.0, p`).
        if matches!(&va.expr, TensorExpr::Const(c) if c.is_one())
            && matches!(&vb.expr, TensorExpr::Const(c) if c.is_zero())
        {
            let cmp_bin = match fp.op {
                CmpOp::Eq => Some((BinaryMathOp::CmpEq, fp.lhs.clone(), fp.rhs.clone())),
                CmpOp::Lt => Some((BinaryMathOp::CmpLt, fp.lhs.clone(), fp.rhs.clone())),
                CmpOp::Le => Some((BinaryMathOp::CmpLe, fp.lhs.clone(), fp.rhs.clone())),
                CmpOp::Gt => Some((BinaryMathOp::CmpLt, fp.rhs.clone(), fp.lhs.clone())),
                CmpOp::Ge => Some((BinaryMathOp::CmpLe, fp.rhs.clone(), fp.lhs.clone())),
                CmpOp::Ne => None,
            };
            if let Some((bop, l, r)) = cmp_bin {
                let mut rv = RegState::from_expr(expr_binary(bop, l, r));
                rv.float_cond = selp_fc;
                return rv;
            }
        }
        let mut rv = RegState::opaque(format!("selp on unmodeled predicate `{pred_reg}`"));
        rv.float_cond = selp_fc;
        return rv;
    }
    RegState::opaque(format!("selp on unmodeled predicate `{pred_reg}`"))
}

fn lift_quant_scale(expr: TensorExpr, format: BlockQuantFormat) -> TensorExpr {
    let expected_max = match format {
        BlockQuantFormat::Mxfp8Ue8m0B32 => 448.0_f64,
        BlockQuantFormat::Nvfp4Ue4m3B16 => 6.0_f64,
    };
    let approx =
        |v: f64, target: f64| super::basis::SpecBasis::matches_f32_ulp2(v as f32, target as f32);
    let strip_max = |e: TensorExpr| -> Option<TensorExpr> {
        match e {
            TensorExpr::Binary {
                op: BinaryMathOp::Div,
                lhs,
                rhs,
            } if matches!(rhs.as_ref(), TensorExpr::Const(c) if approx(c.to_f64(), expected_max)) => {
                Some(*lhs)
            }
            TensorExpr::Binary {
                op: BinaryMathOp::Mul,
                lhs,
                rhs,
            } => {
                if matches!(rhs.as_ref(), TensorExpr::Const(c) if approx(c.to_f64(), 1.0 / expected_max))
                {
                    Some(*lhs)
                } else if matches!(lhs.as_ref(), TensorExpr::Const(c) if approx(c.to_f64(), 1.0 / expected_max))
                {
                    Some(*rhs)
                } else {
                    None
                }
            }
            _ => None,
        }
    };
    if let Some(amax) = strip_max(expr.clone()) {
        TensorExpr::QuantizeScale {
            format,
            amax: Box::new(amax),
            tensor_scale: None,
        }
    } else {
        expr_unary(
            UnaryMathOp::RoundTo(match format {
                BlockQuantFormat::Mxfp8Ue8m0B32 => SpecDType::Ue8m0,
                BlockQuantFormat::Nvfp4Ue4m3B16 => SpecDType::Ue4m3,
            }),
            expr,
        )
    }
}

fn lift_e4m3_quant_or_round(expr: TensorExpr) -> TensorExpr {
    // Recognize `(x / QuantizeScale)` or `(x * (1 / QuantizeScale))` -> `QuantizeCode`.
    match &expr {
        TensorExpr::Binary {
            op: BinaryMathOp::Div,
            lhs,
            rhs,
        } if matches!(rhs.as_ref(), TensorExpr::QuantizeScale { .. }) => {
            if let TensorExpr::QuantizeScale {
                format,
                tensor_scale,
                ..
            } = rhs.as_ref()
            {
                return TensorExpr::QuantizeCode {
                    format: *format,
                    input: lhs.clone(),
                    scale: rhs.clone(),
                    tensor_scale: tensor_scale.clone(),
                };
            }
        }
        TensorExpr::Binary {
            op: BinaryMathOp::Mul,
            lhs,
            rhs,
        } => {
            let check = |inp: &TensorExpr, rcp_side: &TensorExpr| -> Option<TensorExpr> {
                if let TensorExpr::Binary {
                    op: BinaryMathOp::Div,
                    lhs: one,
                    rhs: sc,
                } = rcp_side
                    && matches!(one.as_ref(), TensorExpr::Const(c) if c.is_one())
                    && let TensorExpr::QuantizeScale {
                        format,
                        tensor_scale,
                        ..
                    } = sc.as_ref()
                {
                    return Some(TensorExpr::QuantizeCode {
                        format: *format,
                        input: Box::new(inp.clone()),
                        scale: sc.clone(),
                        tensor_scale: tensor_scale.clone(),
                    });
                }
                None
            };
            if let Some(q) = check(lhs, rhs).or_else(|| check(rhs, lhs)) {
                return q;
            }
        }
        _ => {}
    }
    expr_unary(UnaryMathOp::RoundTo(SpecDType::E4m3), expr)
}

fn decompose_2d_elem_offset(
    rel_elems: &IdxExpr,
    box_cols: i64,
    vars: &VarTable,
) -> Option<(IdxExpr, IdxExpr)> {
    if box_cols <= 0 {
        return None;
    }
    let norm = rel_elems.normalize_atomic(vars);
    let dr = norm.floor_div_with_vars(box_cols, vars);
    let dc = norm.floor_mod_with_vars(box_cols, vars);
    if dr.scale(box_cols).add(&dc) == norm {
        Some((dr, dc))
    } else {
        None
    }
}

fn map_tma_rel_elems_to_coords(
    rel_elems: &IdxExpr,
    coords: &[IdxExpr],
    linear_row_col: Option<&(IdxExpr, IdxExpr)>,
    box_dims: &[u32],
    vars: &VarTable,
) -> Option<Vec<IdxExpr>> {
    if let Some((lr, lc)) = linear_row_col {
        return Some(vec![lr.clone(), lc.add(rel_elems)]);
    }
    if coords.len() != box_dims.len() || coords.is_empty() {
        return None;
    }
    if coords.len() == 1 {
        return Some(vec![coords[0].add(rel_elems)]);
    }
    if coords.len() == 2 {
        let (dr, dc) = decompose_2d_elem_offset(rel_elems, i64::from(box_dims[0]), vars)?;
        return Some(vec![coords[1].add(&dr), coords[0].add(&dc)]);
    }
    // General rank-N (`3..=5`): `coords` are innermost-first; decompose mixed-radix over `box_dims`.
    let mut rem = rel_elems.normalize_atomic(vars);
    let mut out_rev = Vec::with_capacity(coords.len());
    for (i, (&bd, c_base)) in box_dims.iter().zip(coords.iter()).enumerate() {
        let b = i64::from(bd.max(1));
        if i + 1 == coords.len() {
            out_rev.push(c_base.add(&rem));
        } else {
            let d = rem.floor_mod_with_vars(b, vars);
            let q = rem.floor_div_with_vars(b, vars);
            if q.scale(b).add(&d) != rem {
                return None;
            }
            out_rev.push(c_base.add(&d));
            rem = q;
        }
    }
    out_rev.reverse();
    Some(out_rev)
}

fn lift_tma_store(
    tma: &TmaSiteMeta,
    src_line: u32,
    smem_base: &IdxExpr,
    span: SmemSpan,
    state: &LiftState,
    ctx: &mut LiftCtx<'_>,
) {
    let vars = &ctx.lowered.var_table;
    let coords: Vec<IdxExpr> = tma
        .coords
        .iter()
        .map(|c| ctx.expand_linear(c, state))
        .collect();
    let linear_row_col = match (&tma.linear_row, &tma.linear_col) {
        (Some(r), Some(c)) => Some((ctx.expand_linear(r, state), ctx.expand_linear(c, state))),
        _ => None,
    };
    let origin = map_tma_rel_elems_to_coords(
        &IdxExpr::zero(),
        &coords,
        linear_row_col.as_ref(),
        &tma.box_dims,
        vars,
    )
    .unwrap_or_else(|| vec![IdxExpr::zero(), IdxExpr::zero()]);
    let store_guards: Vec<LinearCmp> = tma.guards.iter().map(LinearCmp::duplicate).collect();

    let record_opaque = |reason: &str, ctx: &mut LiftCtx<'_>| {
        let simp: Vec<IdxExpr> = origin
            .iter()
            .map(|c| state.simplify_idx_with_cta_eqs(c, vars))
            .collect();
        ctx.stores
            .entry(tma.buf_name.clone())
            .or_default()
            .push(RecordedStore {
                execution: None,
                dst_coords: idx_coords_to_linear(&simp, vars),
                store_guards: store_guards.iter().map(LinearCmp::duplicate).collect(),
                op: StoreOp::Write,
                val: TensorExpr::Opaque(reason.to_string()),
                line: src_line,
                width_elems: 1,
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
    match slice.as_ref() {
        SmemRegionContent::ThreadArray1D {
            writer_var,
            stride_bytes,
            base_bytes,
            expr,
            pack2,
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
            let write_off = IdxExpr::var(*writer_var)
                .scale(*stride_bytes)
                .add(&IdxExpr::constant(*base_bytes));
            let rel_bytes = write_off.sub(smem_base);
            let Some(rel_elems) = rel_bytes.div_exact(elem_b) else {
                record_opaque(
                    "TMA store misaligned against ThreadArray1D element stride",
                    ctx,
                );
                return;
            };
            let Some(dst_c) = map_tma_rel_elems_to_coords(
                &rel_elems,
                &coords,
                linear_row_col.as_ref(),
                &tma.box_dims,
                vars,
            ) else {
                record_opaque("TMA store coordinate decomposition failed", ctx);
                return;
            };
            let simp_c: Vec<IdxExpr> = dst_c
                .iter()
                .map(|c| state.simplify_idx_with_cta_eqs(c, vars))
                .collect();
            let mut rv = RegState::from_expr(state.simplify_with_cta_eqs(expr, vars));
            rv.pack2 = pack2.as_ref().map(|p| {
                Box::new((
                    state.simplify_with_cta_eqs(&p.0, vars),
                    state.simplify_with_cta_eqs(&p.1, vars),
                ))
            });
            emit_recorded_store(
                &tma.buf_name,
                src_line,
                idx_coords_to_linear(&simp_c, vars),
                store_guards,
                StoreOp::Write,
                (*stride_bytes / elem_b).max(1),
                None,
                rv,
                ctx,
            );
        }
        SmemRegionContent::ThreadArrayND {
            byte_offset,
            width_bytes,
            swizzle,
            tma_swizzle_row_ok,
            expr,
            pack2,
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
            if !*tma_swizzle_row_ok {
                record_opaque(
                    "TMA store swizzle row formula disagrees with hardware Swizzle<B,4,3>",
                    ctx,
                );
                return;
            }
            if !tma_swizzle_physically_aligned(
                tma.smem_region_id,
                smem_base,
                tma.swizzle,
                &ctx.lowered.launch_contract,
                vars,
            ) {
                record_opaque(
                    "TMA store swizzle period exceeds physical shared memory alignment",
                    ctx,
                );
                return;
            }
            let rel_bytes = byte_offset.sub(smem_base);
            let Some(rel_elems) = rel_bytes.div_exact(elem_b) else {
                record_opaque("TMA store misaligned against ThreadArrayND", ctx);
                return;
            };
            let Some(dst_c) = map_tma_rel_elems_to_coords(
                &rel_elems,
                &coords,
                linear_row_col.as_ref(),
                &tma.box_dims,
                vars,
            ) else {
                record_opaque("TMA store 2D coordinate decomposition failed", ctx);
                return;
            };
            let simp_c: Vec<IdxExpr> = dst_c
                .iter()
                .map(|c| state.simplify_idx_with_cta_eqs(c, vars))
                .collect();
            let mut rv = RegState::from_expr(state.simplify_with_cta_eqs(expr, vars));
            rv.pack2 = pack2.as_ref().map(|p| {
                Box::new((
                    state.simplify_with_cta_eqs(&p.0, vars),
                    state.simplify_with_cta_eqs(&p.1, vars),
                ))
            });
            emit_recorded_store(
                &tma.buf_name,
                src_line,
                idx_coords_to_linear(&simp_c, vars),
                store_guards,
                StoreOp::Write,
                (i64::from(*width_bytes) / elem_b).max(1),
                None,
                rv,
                ctx,
            );
        }
        SmemRegionContent::MultiThreadArrayND {
            entries,
            swizzle,
            tma_swizzle_row_ok,
            synced,
        } => {
            if !synced {
                record_opaque("TMA store from unsynced stmatrix tile", ctx);
                return;
            }
            if *swizzle != tma.swizzle {
                record_opaque("TMA store swizzle disagrees with staged stmatrix tile", ctx);
                return;
            }
            if !*tma_swizzle_row_ok {
                record_opaque(
                    "TMA store stmatrix swizzle row formula disagrees with hardware Swizzle<B,4,3>",
                    ctx,
                );
                return;
            }
            if !tma_swizzle_physically_aligned(
                tma.smem_region_id,
                smem_base,
                tma.swizzle,
                &ctx.lowered.launch_contract,
                vars,
            ) {
                record_opaque(
                    "TMA store swizzle period exceeds physical shared memory alignment",
                    ctx,
                );
                return;
            }
            let tile_bytes = i64::from(tma.tile_bytes);
            if tile_bytes <= 0 {
                record_opaque("TMA store has non-positive tile byte volume", ctx);
                return;
            }
            let wg_warp_var = vars.id_of("wg_warp");
            let warps_per_wg = i64::from((ctx.lowered.launch_contract.block_threads / 32).min(4));
            let wgw_vals: Vec<i64> = (0..warps_per_wg).collect();
            let mut candidate_entries: Vec<ThreadArrayEntry> = Vec::with_capacity(entries.len());
            for entry in entries {
                let rel_bytes = entry.0.sub(smem_base).normalize_atomic(vars);
                let Some((lo, hi)) = rel_bytes.static_bounds(vars) else {
                    record_opaque(
                        "TMA store from stmatrix tile with unbounded relative offset",
                        ctx,
                    );
                    return;
                };
                let w = i64::from(entry.1);
                if hi + w <= 0 || lo >= tile_bytes {
                    continue;
                }
                if lo >= 0 && hi + w <= tile_bytes {
                    candidate_entries.push(entry.clone());
                } else if let Some(wgw) = wg_warp_var
                    && idx_mentions_var(&rel_bytes, wgw)
                {
                    for sub_entry in expand_thread_array_entry_on_var(entry, wgw, &wgw_vals, vars) {
                        let sub_rel = sub_entry.0.sub(smem_base).normalize_atomic(vars);
                        let Some((slo, shi)) = sub_rel.static_bounds(vars) else {
                            record_opaque(
                                "TMA store from stmatrix tile with unbounded warp-specialized offset",
                                ctx,
                            );
                            return;
                        };
                        let sw = i64::from(sub_entry.1);
                        if shi + sw <= 0 || slo >= tile_bytes {
                            continue;
                        }
                        if slo < 0 || shi + sw > tile_bytes {
                            record_opaque(
                                "TMA store partially overlaps stmatrix entry after warp specialization",
                                ctx,
                            );
                            return;
                        }
                        candidate_entries.push(sub_entry);
                    }
                } else {
                    record_opaque("TMA store partially overlaps stmatrix tile", ctx);
                    return;
                }
            }
            if !verify_tma_store_full_tile_coverage(
                &candidate_entries,
                smem_base,
                tile_bytes,
                ctx.lowered.launch_contract.block_threads,
                vars,
            ) {
                record_opaque("TMA store from partially written stmatrix tile", ctx);
                return;
            }
            for (byte_offset, width_bytes, expr, pack2) in &candidate_entries {
                let rel_bytes = byte_offset.sub(smem_base).normalize_atomic(vars);
                let Some(rel_elems) = rel_bytes.div_exact(elem_b) else {
                    record_opaque("TMA store misaligned against stmatrix tile", ctx);
                    return;
                };
                let Some(dst_c) = map_tma_rel_elems_to_coords(
                    &rel_elems,
                    &coords,
                    linear_row_col.as_ref(),
                    &tma.box_dims,
                    vars,
                ) else {
                    record_opaque("TMA store 2D coordinate decomposition failed", ctx);
                    return;
                };
                let simp_c: Vec<IdxExpr> = dst_c
                    .iter()
                    .map(|c| state.simplify_idx_with_cta_eqs(c, vars))
                    .collect();
                let mut rv = RegState::from_expr(state.simplify_with_cta_eqs(expr, vars));
                rv.pack2 = pack2.as_ref().map(|p| {
                    Box::new((
                        state.simplify_with_cta_eqs(&p.0, vars),
                        state.simplify_with_cta_eqs(&p.1, vars),
                    ))
                });
                let guards_dup: Vec<LinearCmp> =
                    store_guards.iter().map(LinearCmp::duplicate).collect();
                emit_recorded_store(
                    &tma.buf_name,
                    src_line,
                    idx_coords_to_linear(&simp_c, vars),
                    guards_dup,
                    StoreOp::Write,
                    (i64::from(*width_bytes) / elem_b).max(1),
                    None,
                    rv,
                    ctx,
                );
            }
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
                let rel_bytes = IdxExpr::constant(off).sub(smem_base);
                let Some(rel_elems) = rel_bytes.div_exact(elem_b) else {
                    record_opaque("TMA store misaligned ConstSlots offset", ctx);
                    return;
                };
                let Some(dst_c) = map_tma_rel_elems_to_coords(
                    &rel_elems,
                    &coords,
                    linear_row_col.as_ref(),
                    &tma.box_dims,
                    vars,
                ) else {
                    record_opaque("TMA store ConstSlots coordinate decomposition failed", ctx);
                    return;
                };
                let simp_c: Vec<IdxExpr> = dst_c
                    .iter()
                    .map(|c| state.simplify_idx_with_cta_eqs(c, vars))
                    .collect();
                emit_recorded_store(
                    &tma.buf_name,
                    src_line,
                    idx_coords_to_linear(&simp_c, vars),
                    store_guards.iter().map(LinearCmp::duplicate).collect(),
                    StoreOp::Write,
                    (*slot_eb / elem_b).max(1),
                    None,
                    RegState::from_expr(state.simplify_with_cta_eqs(expr, vars)),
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
            let Some(src_c) = map_tma_rel_elems_to_coords(
                &IdxExpr::zero(),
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
            let simp_dst: Vec<IdxExpr> = origin
                .iter()
                .map(|c| state.simplify_idx_with_cta_eqs(c, vars))
                .collect();
            let simp_src: Vec<IdxExpr> = src_c
                .iter()
                .map(|c| state.simplify_idx_with_cta_eqs(c, vars))
                .collect();
            ctx.stores
                .entry(tma.buf_name.clone())
                .or_default()
                .push(RecordedStore {
                    execution: None,
                    dst_coords: idx_coords_to_linear(&simp_dst, vars),
                    store_guards,
                    op: StoreOp::Write,
                    val: TensorExpr::Load {
                        buf: src_buf.clone(),
                        coords: simp_src,
                    },
                    line: src_line,
                    width_elems: 1,
                });
        }
        SmemRegionContent::ClusterSlotMap { .. } | SmemRegionContent::SmemTile2D(_) => {
            record_opaque("TMA store from unsupported shared memory tile kind", ctx);
        }
        SmemRegionContent::WarpWinners { .. }
        | SmemRegionContent::TopKArray { .. }
        | SmemRegionContent::TopKProbeSlot { .. } => {
            record_opaque(
                "TMA store from TopK shared-memory array is unsupported",
                ctx,
            );
        }
        SmemRegionContent::Opaque(r) => record_opaque(r, ctx),
    }
}

#[allow(clippy::too_many_arguments)]
fn read_smem_region(
    region_id: u32,
    content: &SmemRegionContent,
    read_off: &IdxExpr,
    read_sw: SwizzleKind,
    read_sw_row: Option<&IdxExpr>,
    read_width_bytes: u32,
    state: &LiftState,
    lc: &verikernel_core::ir::LaunchContract,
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
            if let Some((idx_var, stride, base)) = read_off.single_var_affine()
                && stride == *elem_bytes
                && base == 0
                && !slots.is_empty()
            {
                let mut ref_buf: Option<(String, Vec<IdxExpr>)> = None;
                let mut uniform_ok = true;
                for k in 0..(slots.len() as i64) {
                    let expected_off = k * *elem_bytes;
                    match slots.get(&expected_off) {
                        Some(TensorExpr::Load { buf, coords })
                            if coords.last().and_then(IdxExpr::as_const) == Some(k) =>
                        {
                            let prefix = coords[..coords.len().saturating_sub(1)].to_vec();
                            if let Some((rb, rp)) = &ref_buf {
                                if rb != buf || *rp != prefix {
                                    uniform_ok = false;
                                }
                            } else {
                                ref_buf = Some((buf.clone(), prefix));
                            }
                        }
                        _ => uniform_ok = false,
                    }
                }
                if uniform_ok && let Some((buf, mut prefix)) = ref_buf {
                    prefix.push(IdxExpr::var(idx_var));
                    return RegState::from_load(
                        TensorExpr::Load {
                            buf,
                            coords: prefix,
                        },
                        read_width_bytes,
                    );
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
            ..
        } => {
            if !synced {
                return RegState::opaque("shared load before sync");
            }
            let rel = read_off.sub(&IdxExpr::constant(*base_bytes));
            let Some(idx) = rel.div_exact(*stride_bytes) else {
                return RegState::opaque("misaligned smem read offset");
            };
            let writer_key = IdxExpr::var(*writer_var);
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
            let shifted_expr = subst_var(expr, *writer_var, &idx);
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
            if read_off.normalize_atomic(vars) == byte_offset.normalize_atomic(vars) {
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
                .subst_var(*rank_var, &IdxExpr::constant(writer_rank))
                .as_const();
            if routed_to != Some(reader_rank) {
                return RegState::opaque(format!(
                    "cluster DSMEM slot for writer rank {writer_rank} targets {routed_to:?}, not reader rank {reader_rank}"
                ));
            }
            RegState::from_expr(subst_var(expr, *rank_var, &IdxExpr::constant(writer_rank)))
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
            if *swizzle != SwizzleKind::Linear
                && !tma_swizzle_physically_aligned(region_id, smem_base, *swizzle, lc, vars)
            {
                return RegState::opaque(
                    "shared load swizzle period exceeds physical shared memory alignment",
                );
            }
            if !tma_swizzle_row_matches(*swizzle, read_off, smem_base, read_sw_row, vars) {
                return RegState::opaque(
                    "shared load swizzle row formula disagrees with TMA hardware Swizzle<B,4,3>",
                );
            }
            let rel_bytes = read_off.sub(smem_base);
            let Some(rel_elems) = rel_bytes.div_exact(i64::from((*elem_bytes).max(1))) else {
                return RegState::opaque("misaligned shared load from TMA tile");
            };
            let Some(load_coords) = map_tma_rel_elems_to_coords(
                &rel_elems,
                coords,
                linear_row_col.as_ref(),
                box_dims,
                vars,
            ) else {
                return RegState::opaque("could not invert TMA tile coordinate for shared load");
            };
            RegState::from_load(
                TensorExpr::Load {
                    buf: buf.clone(),
                    coords: load_coords,
                },
                read_width_bytes,
            )
        }
        SmemRegionContent::TopKArray {
            output,
            largest,
            tie_break,
            bound_id,
            lo,
            hi,
            cap,
            body,
            stride_bytes,
            base_bytes,
            owner_tid_const,
            synced,
        } => {
            let same_owner = owner_tid_const.is_some()
                && vars.id_of("tid.x").and_then(|v| state.proven_var_const(v)) == *owner_tid_const;
            if !synced && !same_owner {
                return RegState::opaque("shared load from TopKArray before sync");
            }
            if read_sw != SwizzleKind::Linear || read_width_bytes != 4 {
                return RegState::opaque("invalid shared load from TopKArray");
            }
            let rel = read_off.sub(&IdxExpr::constant(*base_bytes));
            let Some(rank) = rel.div_exact(*stride_bytes) else {
                return RegState::opaque("misaligned TopKArray read offset");
            };
            let rank_norm = rank.normalize_atomic(vars);
            let cap_norm = cap.normalize_atomic(vars);
            let non_neg = rank_norm
                .single_var_affine()
                .is_some_and(|(id, coeff, offset)| {
                    coeff > 0
                        && offset >= 0
                        && vars
                            .get(id)
                            .and_then(|v| v.min_val)
                            .is_some_and(|lo| lo >= 0)
                })
                || rank_norm
                    .static_bounds(vars)
                    .is_some_and(|(lo_r, _)| lo_r >= 0)
                || state.known_cmps.iter().any(|kc| {
                    idx_guard_implies_other(
                        kc,
                        &IdxGuard::new(rank_norm.clone(), CmpOp::Ge, IdxExpr::zero()),
                    ) == Some(true)
                });
            let lt_cap = if let (Some(rc), Some(cc)) = (rank_norm.as_const(), cap_norm.as_const()) {
                rc < cc
            } else {
                let goal = IdxGuard::new(rank_norm.clone(), CmpOp::Lt, cap_norm.clone());
                state.known_cmps.iter().any(|kc| {
                    idx_guard_implies_other(
                        &IdxGuard::new(
                            kc.lhs.normalize_atomic(vars),
                            kc.op,
                            kc.rhs.normalize_atomic(vars),
                        ),
                        &goal,
                    ) == Some(true)
                }) || cap_norm
                    .sub(&rank_norm)
                    .static_bounds(vars)
                    .is_some_and(|(lo_d, _)| lo_d >= 1)
            };
            if !non_neg || !lt_cap {
                return RegState::opaque("TopKArray read rank not provably in [0, cap)");
            }
            RegState::from_expr(TensorExpr::TopK {
                output: *output,
                largest: *largest,
                tie_break: *tie_break,
                bound_id: *bound_id,
                lo: lo.clone(),
                hi: hi.clone(),
                rank,
                body: Box::new(body.clone()),
            })
        }
        SmemRegionContent::WarpWinners { winner, synced } => {
            if *synced
                && read_sw == SwizzleKind::Linear
                && read_width_bytes == 4
                && let Some(rv) = winner.reload(read_off, state, vars)
            {
                rv
            } else {
                RegState::opaque("invalid cross-warp ArgMax read")
            }
        }
        SmemRegionContent::TopKProbeSlot {
            sym_expr,
            sym_idx,
            stride_bytes,
            base_bytes,
            expected_idx,
        } => {
            if read_sw != SwizzleKind::Linear
                || read_width_bytes != 4
                || state
                    .smem_probe_stores
                    .as_ref()
                    .is_some_and(|stores| !stores.is_empty())
            {
                return RegState::opaque("invalid or reordered TopK probe read");
            }
            let expected_off = expected_idx
                .scale(*stride_bytes)
                .add(&IdxExpr::constant(*base_bytes))
                .normalize_atomic(vars);
            if read_off.normalize_atomic(vars) != expected_off {
                return RegState::opaque("TopK probe read offset mismatch");
            }
            let mut rv = RegState::from_expr(sym_expr.clone());
            rv.idx_expr = sym_idx.clone();
            rv
        }
        SmemRegionContent::SmemTile2D(_) | SmemRegionContent::MultiThreadArrayND { .. } => {
            RegState::opaque("scalar ld.shared from matrix-tiled SMEM region")
        }
        SmemRegionContent::Opaque(r) => RegState::opaque(r.clone()),
    }
}

fn eval_float_pred_op(op: Option<&Operand>, state: &LiftState) -> Option<FloatPred> {
    match op {
        Some(Operand::Reg(r) | Operand::Ident(r)) => {
            if let Some(stripped) = r.strip_prefix('!') {
                let mut fp = state.float_preds.get(stripped)?.clone();
                fp.op = fp.op.negate();
                Some(fp)
            } else {
                state.float_preds.get(r).cloned()
            }
        }
        _ => None,
    }
}

fn direct_ranked_loop(lowered: &LoweredKernel, header: usize, tr: &LoopTripRange) -> bool {
    // The symbolic probe starts at body_entry. Do not elide updates to
    // scores or indices in the header, including on the final exit test.
    lowered.cfg.blocks[header].inst_indices.len() == 1
        && super::scatter::direct_loop_test(lowered, header)
        && lowered.sites.loop_headers.get(&header).is_some_and(|h| {
            h.induction_vars.len() == 1
                && h.cond
                    .as_ref()
                    .is_some_and(|cmp| IdxExpr::from_linear(&cmp.lhs) == IdxExpr::var(tr.iv_var))
        })
        && !idx_mentions_var(&tr.hi, tr.iv_var)
}

/// Probes one iteration of a canonical `step == 1` loop with symbolic pre-iteration register
/// placeholders and delegates weak-order verification to `topk::analyze_register_topk_loop`.
#[allow(clippy::too_many_arguments)]
fn try_lift_register_topk_loop(
    cfg: &Cfg,
    header: usize,
    hdr_meta: &LoopHeaderMeta,
    tr: &LoopTripRange,
    inner_loops: &BTreeSet<usize>,
    pre: &LiftState,
    s1: &LiftState,
    probe_ctx: &mut LiftCtx<'_>,
    depth: usize,
) -> Option<super::topk::RegisterTopKResult> {
    if !s1.regs.values().any(|rv| rv.float_cond.is_some())
        || !direct_ranked_loop(probe_ctx.lowered, header, tr)
    {
        return None;
    }
    let vars = &probe_ctx.lowered.var_table;
    let iv_regs: BTreeSet<&String> = hdr_meta.induction_vars.keys().collect();
    let mut probe = pre.clone();
    for (iv_reg, &(_, _, iv_id)) in &hdr_meta.induction_vars {
        probe
            .regs
            .insert(iv_reg.clone(), RegState::from_idx(IdxExpr::var(iv_id)));
    }
    // Seed *all* written registers: iteration zero can leave an index unchanged
    // even though later iterations depend on its incoming value.
    let mut written = BTreeSet::new();
    for &block in cfg.loops.get(&header)? {
        if block != header && matches!(cfg.blocks[block].term, Terminator::CondBranch { .. }) {
            return None;
        }
        for inst in cfg.blocks[block].insts(&probe_ctx.lowered.entry) {
            if inst.opcode == "shfl"
                || (inst.guard.is_some() && inst.opcode != "bra")
                || (inst.opcode == "setp"
                    && (inst.operands.len() != 3 || inst.modifiers.len() != 2))
                || (matches!(inst.opcode.as_str(), "max" | "min") && inst.modifiers != ["f32"])
            {
                return None;
            }
            if let Some(dest) = inst.operands.first() {
                dest.for_each_defined_reg(|reg| {
                    written.insert(reg.to_string());
                });
            }
        }
    }
    for reg in &written {
        if iv_regs.contains(reg) {
            continue;
        }
        probe.float_preds.remove(reg);
        probe.pred_cmps.remove(reg);
        probe.known_preds.remove(reg);
        let mut sym = RegState::from_expr(TensorExpr::ScalarParam(format!(
            "{TOPK_PRE_VAL_PREFIX}{reg}"
        )));
        sym.idx_expr = Some(IdxExpr::load_int(
            format!("{TOPK_PRE_IDX_PREFIX}{reg}"),
            Vec::new(),
        ));
        probe.regs.insert(reg.clone(), sym);
    }
    walk_loop_body_once(
        cfg,
        header,
        hdr_meta,
        inner_loops,
        &mut probe,
        probe_ctx,
        depth,
    );
    if probe_ctx.budget_exhausted {
        return None;
    }

    let pre_exprs: BTreeMap<String, TensorExpr> = pre
        .regs
        .iter()
        .map(|(k, v)| (k.clone(), v.expr.clone()))
        .collect();
    let pre_fcs: BTreeMap<String, FloatCondVal> = pre
        .regs
        .iter()
        .map(|(k, v)| {
            let prefer_idx = v.idx_expr.is_some() && has_opaque(&v.expr).is_some();
            (k.clone(), v.to_float_cond(prefer_idx))
        })
        .collect();
    let probe_post_fcs: BTreeMap<String, FloatCondVal> = probe
        .regs
        .iter()
        .filter_map(|(k, v)| v.float_cond.as_deref().map(|fc| (k.clone(), fc.clone())))
        .collect();
    analyze_register_topk_loop(
        &pre_exprs,
        &pre_fcs,
        &probe_post_fcs,
        tr.iv_var,
        &tr.lo,
        &tr.hi,
        tr.step,
        &pre.known_cmps,
        vars,
        probe_ctx.spec,
    )
}

fn extract_smem_topk_init(content: &SmemRegionContent, vars: &VarTable) -> Option<SmemTopKInit> {
    match content {
        SmemRegionContent::ThreadArray1D {
            stride_bytes,
            base_bytes,
            expr: TensorExpr::Const(sc),
            writer_var,
            valid_lt: None,
            synced: true,
            pack2: None,
        } if Some(*writer_var) == vars.id_of("tid.x") && *stride_bytes == 4 => {
            let (lo, hi) = vars.var_bounds(*writer_var)?;
            let (init_lo, init_hi) = (IdxExpr::constant(lo), IdxExpr::constant(hi.checked_add(1)?));
            let f = f32::from_bits(sc.f32_bits);
            let neg_inf = if f == f32::NEG_INFINITY {
                true
            } else if f == f32::INFINITY {
                false
            } else {
                return None;
            };
            Some(SmemTopKInit::SentinelInf {
                neg_inf,
                stride_bytes: *stride_bytes,
                base_bytes: *base_bytes,
                init_lo: init_lo.normalize_atomic(vars),
                init_hi: init_hi.normalize_atomic(vars),
            })
        }
        SmemRegionContent::TopKArray {
            output,
            largest,
            tie_break,
            bound_id,
            lo,
            hi,
            cap,
            body,
            stride_bytes,
            base_bytes,
            ..
        } => Some(SmemTopKInit::PriorTopK {
            output: *output,
            largest: *largest,
            tie_break: *tie_break,
            bound_id: *bound_id,
            lo: lo.clone(),
            hi: hi.clone(),
            cap: cap.clone(),
            body: body.clone(),
            stride_bytes: *stride_bytes,
            base_bytes: *base_bytes,
        }),
        _ => None,
    }
}

/// Probes a canonical nested `(outer: b = lo..hi, inner: t = 0..cap)` shared-memory bounded
/// descending shift-insertion loop and delegates verification to `topk::analyze_smem_topk_loop`.
#[allow(clippy::too_many_arguments)]
fn try_lift_smem_topk_loop(
    cfg: &Cfg,
    header: usize,
    hdr_meta: &LoopHeaderMeta,
    tr: &LoopTripRange,
    inner_loops: &BTreeSet<usize>,
    pre: &LiftState,
    probe_ctx: &mut LiftCtx<'_>,
    depth: usize,
) -> Option<super::topk::SmemTopKResult> {
    let vars = &probe_ctx.lowered.var_table;
    let outer_nodes = cfg.loops.get(&header)?;
    // Find an immediate canonical inner loop inside `header`.
    let inner_hdr = outer_nodes
        .iter()
        .copied()
        .find(|&b| b != header && probe_ctx.lowered.sites.loop_headers.contains_key(&b))?;
    let inner_meta = probe_ctx.lowered.sites.loop_headers.get(&inner_hdr)?;
    let inner_nodes = cfg.loops.get(&inner_hdr)?;

    if !probe_ctx.spec.numerics.require_finite
        || probe_ctx.spec.numerics.mode != crate::spec::NumericsMode::ExactAlgebraic
        || !direct_ranked_loop(probe_ctx.lowered, header, tr)
        || pre.proven_var_const(vars.id_of("tid.x")?).is_none()
        || vars.var_bounds(vars.id_of("tid.y")?)? != (0, 0)
        || vars.var_bounds(vars.id_of("tid.z")?)? != (0, 0)
    {
        return None;
    }
    // A single unconditionally reached inner loop. Its only branches are
    // the insertion and shift tests. No extra stores, early exits, or
    // loop-carried temporaries may be hidden by the one-iteration probe.
    let mut pre_inner = pre.clone();
    let mut inner_written = BTreeSet::new();
    let mut branches = 0;
    for &b in outer_nodes {
        let in_inner = inner_nodes.contains(&b);
        let bb = &cfg.blocks[b];
        if b != header
            && bb
                .successors()
                .iter()
                .any(|next| !outer_nodes.contains(next))
        {
            return None;
        }
        if b != header && b != inner_hdr && matches!(bb.term, Terminator::CondBranch { .. }) {
            if !in_inner {
                return None;
            }
            branches += 1;
        }
        for inst in bb.insts(&probe_ctx.lowered.entry) {
            if inst.guard.is_some()
                || !matches!(
                    inst.opcode.as_str(),
                    "ld" | "st" | "add" | "sub" | "mad" | "mul" | "mov" | "setp" | "cvt"
                )
            {
                return None;
            }
            if inst.opcode == "setp" && (inst.modifiers.len() != 2 || inst.operands.len() != 3) {
                return None;
            }
            if let Some(site) = probe_ctx.lowered.sites.shared_sites.get(&inst.site_id) {
                if !in_inner
                    || site.width_bytes != 4
                    || site.dest_rank.is_some()
                    || site.swizzle.is_some()
                {
                    return None;
                }
            } else if inst.opcode == "st" {
                return None;
            }
            if let Some(Operand::Reg(dest)) = inst.operands.first() {
                pre_inner.regs.remove(dest);
                pre_inner.known_preds.remove(dest);
                pre_inner.float_preds.remove(dest);
                pre_inner.pred_cmps.remove(dest);
                if in_inner {
                    inner_written.insert(dest.clone());
                }
            }
        }
    }
    if branches != 2 {
        return None;
    }
    // Walk outer loop prologue up to `inner_hdr` to compute `score`.
    for (iv_reg, &(_, _, iv_id)) in &hdr_meta.induction_vars {
        pre_inner
            .regs
            .insert(iv_reg.clone(), RegState::from_idx(IdxExpr::var(iv_id)));
    }
    let _ = walk_region(
        cfg,
        hdr_meta.body_entry,
        Some(inner_hdr),
        inner_loops,
        &mut pre_inner,
        probe_ctx,
        depth + 1,
    );
    if probe_ctx.budget_exhausted {
        return None;
    }
    let inner_tr = extract_loop_trip_range(inner_meta, &pre_inner, probe_ctx)?;
    if !direct_ranked_loop(probe_ctx.lowered, inner_hdr, &inner_tr)
        || inner_tr.step != 1
        || !inner_tr.lo.normalize_atomic(vars).is_zero()
    {
        return None;
    }
    let cap = inner_tr.hi.normalize_atomic(vars);
    if idx_mentions_var(&cap, tr.iv_var)
        || !provably_idx_ge(
            &cap,
            &IdxExpr::constant(1),
            &pre_inner.known_cmps,
            vars,
            probe_ctx.spec,
        )
    {
        return None;
    }
    let j_expr = cap
        .sub(&IdxExpr::constant(1))
        .sub(&IdxExpr::var(inner_tr.iv_var).normalize_atomic(vars));

    // Collect candidate shared-memory regions written inside `inner_hdr`.
    let mut inner_smem_regions: BTreeSet<u32> = BTreeSet::new();
    for &b in inner_nodes {
        for inst in cfg.blocks[b].insts(&probe_ctx.lowered.entry) {
            if let Some(sm) = probe_ctx.lowered.sites.shared_sites.get(&inst.site_id) {
                inner_smem_regions.insert(sm.region_id);
            }
        }
    }
    if inner_smem_regions.is_empty() || inner_smem_regions.len() > 2 {
        return None;
    }

    // Identify `best_region` from `pre.smem` (initialized to `-inf`/`+inf` or prior `TopKArray(Value)`).
    let mut best_cand: Option<(u32, SmemSpan, SmemTopKInit)> = None;
    for &rid in &inner_smem_regions {
        if let Some(slices) = pre.smem.get(&rid) {
            for entry in slices {
                if let Some(init) = extract_smem_topk_init(&entry.content, vars)
                    && !matches!(
                        init,
                        SmemTopKInit::PriorTopK {
                            output: TopKOutputKind::Index,
                            ..
                        }
                    )
                {
                    best_cand = Some((rid, entry.span, init));
                    break;
                }
            }
        }
    }
    let (best_rid, best_span, best_init) = best_cand?;
    let (best_stride, best_base) = match &best_init {
        SmemTopKInit::SentinelInf {
            stride_bytes,
            base_bytes,
            ..
        }
        | SmemTopKInit::PriorTopK {
            stride_bytes,
            base_bytes,
            ..
        } => (*stride_bytes, *base_bytes),
    };

    // The companion index array must have its own shared region.
    let out_rid_opt = inner_smem_regions.iter().copied().find(|&r| r != best_rid);
    let out_init_owned: Option<(u32, SmemSpan, i64, i64, Option<SmemTopKInit>)> =
        if let Some(out_rid) = out_rid_opt {
            if let Some(slices) = pre.smem.get(&out_rid)
                && let Some(entry) = slices.first()
            {
                let prior = extract_smem_topk_init(&entry.content, vars);
                let (stride, base) = match &entry.content {
                    SmemRegionContent::ThreadArray1D {
                        stride_bytes,
                        base_bytes,
                        ..
                    }
                    | SmemRegionContent::TopKArray {
                        stride_bytes,
                        base_bytes,
                        ..
                    } => (*stride_bytes, *base_bytes),
                    SmemRegionContent::ConstSlots {
                        elem_bytes, slots, ..
                    } => (*elem_bytes, slots.keys().next().copied().unwrap_or(0)),
                    _ => (4, 0),
                };
                Some((out_rid, entry.span, stride, base, prior))
            } else {
                Some((out_rid, SmemSpan::whole(), 4, 0, None))
            }
        } else {
            None
        };

    // Seed probe slots for `best_region` and optional `out_region` and probe inner loop once.
    pre_inner.write_smem_slice(
        best_rid,
        best_span,
        SmemRegionContent::TopKProbeSlot {
            sym_expr: TensorExpr::ScalarParam(format!("{TOPK_SMEM_VAL_PREFIX}{best_rid}")),
            sym_idx: None,
            stride_bytes: best_stride,
            base_bytes: best_base,
            expected_idx: j_expr.clone(),
        },
    );
    if let Some((out_rid, out_span, out_stride, out_base, _)) = &out_init_owned {
        pre_inner.write_smem_slice(
            *out_rid,
            *out_span,
            SmemRegionContent::TopKProbeSlot {
                sym_expr: TensorExpr::Opaque(format!("smem idx `{out_rid}`")),
                sym_idx: Some(IdxExpr::load_int(
                    format!("{TOPK_SMEM_IDX_PREFIX}{out_rid}"),
                    Vec::new(),
                )),
                stride_bytes: *out_stride,
                base_bytes: *out_base,
                expected_idx: j_expr,
            },
        );
    }
    for dest in inner_written {
        pre_inner.regs.remove(&dest);
        pre_inner.known_preds.remove(&dest);
        pre_inner.float_preds.remove(&dest);
        pre_inner.pred_cmps.remove(&dest);
    }
    pre_inner.smem_probe_stores = Some(Vec::new());
    for (iv_reg, &(_, _, iv_id)) in &inner_meta.induction_vars {
        pre_inner
            .regs
            .insert(iv_reg.clone(), RegState::from_idx(IdxExpr::var(iv_id)));
    }
    let mut nested_loops = inner_loops.clone();
    nested_loops.insert(inner_hdr);
    walk_loop_body_once(
        cfg,
        inner_hdr,
        inner_meta,
        &nested_loops,
        &mut pre_inner,
        probe_ctx,
        depth + 1,
    );
    if probe_ctx.budget_exhausted {
        return None;
    }
    let stores = pre_inner.smem_probe_stores.take()?;
    let out_info_ref = out_init_owned
        .as_ref()
        .map(|(rid, _, stride, base, init)| (*rid, *stride, *base, init.as_ref()));
    analyze_smem_topk_loop(
        tr.iv_var,
        &tr.lo,
        &tr.hi,
        tr.step,
        inner_tr.iv_var,
        &inner_tr.lo,
        &cap,
        inner_tr.step,
        best_rid,
        &best_init,
        out_info_ref,
        &stores,
        &pre.known_cmps,
        vars,
        probe_ctx.spec,
    )
}

fn try_fold_peer_reduce(
    a: &RegState,
    b: &RegState,
    kind: PeerReduceKind,
    vars: &VarTable,
) -> Option<PartialReduceState> {
    let lane_var = vars.id_of("laneid")?;
    // 1. Warp butterfly `shfl.sync.bfly` with power-of-2 XOR distance `d`.
    let try_shfl = |local: &RegState, peer: &RegState| -> Option<PartialReduceState> {
        let d = peer.shfl_bfly_xor?;
        match (&local.partial_reduce, &peer.partial_reduce) {
            (Some(p1), Some(p2))
                if p1.valid_guard.is_none()
                    && p2.valid_guard.is_none()
                    && p1.kind == kind
                    && p2.kind == kind
                    && p1.reduced_var == p2.reduced_var
                    && p1.covered_mask == p2.covered_mask
                    && (p1.covered_mask & d) == 0
                    && p1.base == p2.base =>
            {
                Some(PartialReduceState {
                    kind,
                    base: p1.base.clone(),
                    reduced_var: p1.reduced_var,
                    covered_mask: p1.covered_mask | d,
                    valid_guard: None,
                })
            }
            (None, None) if local.expr == peer.expr => Some(PartialReduceState {
                kind,
                base: local.expr.clone(),
                reduced_var: lane_var,
                covered_mask: d,
                valid_guard: None,
            }),
            _ => None,
        }
    };
    if let Some(r) = try_shfl(a, b).or_else(|| try_shfl(b, a)) {
        return Some(r);
    }

    // 2. Shared-memory tree reduction: `local(tid)` op `peer(tid + d)` where `d` is a power of 2.
    let try_tree = |local: &RegState, peer: &RegState| -> Option<PartialReduceState> {
        let (var_id, delta, guard_opt) = peer.peer_shift.as_ref()?;
        if guard_opt.is_some() {
            return None;
        }
        let d = u32::try_from(*delta).ok()?;
        let var_id = *var_id;
        let delta = *delta;
        let shifted_local = subst_var(
            &local.expr,
            var_id,
            &IdxExpr::var(var_id).add(&IdxExpr::constant(delta)),
        );
        // Reject expressions that do not actually vary along `var_id`.
        if local.expr == shifted_local || shifted_local != peer.expr {
            return None;
        }
        match &local.partial_reduce {
            Some(p1)
                if p1.valid_guard.is_none()
                    && p1.kind == kind
                    && p1.reduced_var == var_id
                    && (p1.covered_mask & d) == 0 =>
            {
                Some(PartialReduceState {
                    kind,
                    base: p1.base.clone(),
                    reduced_var: var_id,
                    covered_mask: p1.covered_mask | d,
                    valid_guard: None,
                })
            }
            None => Some(PartialReduceState {
                kind,
                base: local.expr.clone(),
                reduced_var: var_id,
                covered_mask: d,
                valid_guard: None,
            }),
            _ => None,
        }
    };
    try_tree(a, b).or_else(|| try_tree(b, a))
}

/// Substitutes a reduced coordinate variable `reduced_var -> repl`, expanding `tid.x -> 32*warpid + laneid`
/// whenever reducing over `laneid` so single-warp (`warpid == 0`) and multi-warp `tid.x`-indexed loads
/// lift accurately into `Sum`/`MaxOver`/`MinOver`/`ArgMaxOver`.
fn subst_reduced_coord(
    expr: &TensorExpr,
    reduced_var: u32,
    repl: &IdxExpr,
    vars: &VarTable,
) -> TensorExpr {
    if vars.id_of("laneid") == Some(reduced_var)
        && let Some(tid_x) = vars.id_of("tid.x")
    {
        let tid_repl = match vars.id_of("warpid") {
            Some(wid) => IdxExpr::var(wid).normalize_atomic(vars).scale(32).add(repl),
            None => repl.clone(),
        };
        let step1 = subst_var(expr, tid_x, &tid_repl);
        return subst_var(&step1, reduced_var, repl);
    }
    subst_var(expr, reduced_var, repl)
}

fn materialize_partial_reduce(
    prs: &PartialReduceState,
    vars: &VarTable,
    ctx: &mut LiftCtx<'_>,
) -> TensorExpr {
    let mask = prs.covered_mask;
    let w_u64 = u64::from(mask).saturating_add(1);
    let expr_kind = match prs.kind {
        PeerReduceKind::Sum => ExprReduceKind::Sum,
        PeerReduceKind::Max => ExprReduceKind::Max,
        PeerReduceKind::Min => ExprReduceKind::Min,
    };
    let make_red =
        |bid: u32, lo: IdxExpr, hi: IdxExpr, step: i64, body: TensorExpr| TensorExpr::Reduce {
            kind: expr_kind,
            bound_id: bid,
            lo,
            hi,
            step,
            body: Box::new(body),
        };

    let v_raw = IdxExpr::var(prs.reduced_var);
    let v_expr = v_raw.normalize_atomic(vars);
    // Contiguous power-of-2 reduction `[W * floor(v / W) .. W * floor(v / W) + W)`.
    // For non-`laneid` shared-memory tree reductions, keep `v_raw` unexpanded into `lane_bit*`
    // so downstream `ThreadArray1D` reads (`subst_var(expr, writer_var, idx)`) substitute cleanly.
    if w_u64.is_power_of_two() && w_u64 >= 2 {
        let w = w_u64 as i64;
        let bid = ctx.fresh_bound_id();
        let lo = if vars.id_of("laneid") == Some(prs.reduced_var) {
            v_expr.floor_div_with_vars(w, vars).scale(w)
        } else {
            v_raw.floor_div(w).scale(w)
        };
        let hi = lo.add(&IdxExpr::constant(w));
        let body = subst_reduced_coord(&prs.base, prs.reduced_var, &IdxExpr::bound(bid), vars);
        return make_red(bid, lo, hi, 1, body);
    }

    // Missing bit 0 (`mask == (2^p - 1) & !1`, e.g. `mask = 30` skipping `d = 1`): exact parity-2 stride.
    // Keep `v_raw` unexpanded so downstream shared-memory tree shifts (`subst_var(reduced_var, v + d)`)
    // distinguish shifted peer slices cleanly across multi-stage reductions.
    let w_even = u64::from(mask | 1).saturating_add(1);
    if (mask & 1) == 0 && w_even.is_power_of_two() && w_even >= 4 {
        let w = w_even as i64;
        let bid = ctx.fresh_bound_id();
        let lo = v_raw.floor_div(w).scale(w).add(&v_raw.floor_mod(2));
        let hi = lo.add(&IdxExpr::constant(w));
        let body = subst_reduced_coord(&prs.base, prs.reduced_var, &IdxExpr::bound(bid), vars);
        return make_red(bid, lo, hi, 2, body);
    }

    // General non-contiguous butterfly/tree mask (e.g. intermediate stage `d = 16` or skipped bit).
    let tz = mask.trailing_zeros();
    let step = 1i64 << tz;
    let hi_pow = 1i64 << (32 - mask.leading_zeros()).min(10);
    let bid = ctx.fresh_bound_id();
    let lo = v_raw.floor_mod(step);
    let hi = lo.add(&IdxExpr::constant(hi_pow));
    let body = subst_reduced_coord(&prs.base, prs.reduced_var, &IdxExpr::bound(bid), vars);
    make_red(bid, lo, hi, step, body)
}

pub(super) const fn tma_swizzle_physical_period(sw: SwizzleKind) -> i64 {
    match sw {
        SwizzleKind::Linear | SwizzleKind::Pad16B => 16,
        SwizzleKind::Xor32B => 256,
        SwizzleKind::Xor64B => 512,
        SwizzleKind::Xor128B => 1024,
    }
}

/// Hardware swizzle atom alignment required when both producer (`TmaLoad`) and consumer (`wgmma`
/// GMMA descriptor) apply NVIDIA's physical-address `Swizzle<B, 4, 3>` in hardware.
pub(super) const fn gmma_tma_atom_period(sw: SwizzleKind) -> i64 {
    match sw {
        SwizzleKind::Linear | SwizzleKind::Pad16B => 16,
        SwizzleKind::Xor32B => 32,
        SwizzleKind::Xor64B => 64,
        SwizzleKind::Xor128B => 128,
    }
}

/// Resolves a staged shared-memory slice (`SmemTile2D` or `TmaTile`) for `ldmatrix` (`is_wgmma =
/// false`) or Hopper `wgmma` (`is_wgmma = true`), enforcing exact two-consumer hardware swizzle
/// physical alignment:
/// - `ldmatrix` (software tile-relative XOR) reading a `TmaTile` (hardware physical-address XOR)
///   requires full `256B`/`512B`/`1024B` physical alignment (`tma_swizzle_physical_period`).
/// - `wgmma` (hardware physical-address XOR) reading a `TmaTile` requires swizzle-atom alignment
///   (`32B`/`64B`/`128B`, `gmma_tma_atom_period`) so `start_byte % S == k_sub` and `tile_base == P`.
/// - `wgmma` reading a software-staged `SmemTile2D` requires both `256B`/`512B`/`1024B` physical
///   alignment and the `128B` row-atom `Swizzle<B, 4, 3>` formula.
fn resolve_matrix_smem_source<'a>(
    region_id: u32,
    content: Option<&'a SmemRegionContent>,
    is_wgmma: bool,
    lc: &verikernel_core::ir::LaunchContract,
    vars: &VarTable,
) -> Option<LdmatrixSource<'a>> {
    match content {
        Some(SmemRegionContent::SmemTile2D(tile)) => {
            if !is_wgmma {
                return Some(LdmatrixSource::SmemTile2D(tile));
            }
            let swizzle_formula_ok =
                matches!(tile.swizzle, SwizzleKind::Linear | SwizzleKind::Pad16B)
                    || tile.swizzle_div_bytes == Some(128);
            let phys_ok = smem_tile_physically_aligned_to(
                region_id,
                &tile.smem_base,
                tma_swizzle_physical_period(tile.swizzle),
                lc,
                vars,
            );
            (swizzle_formula_ok && phys_ok).then_some(LdmatrixSource::SmemTile2D(tile))
        }
        Some(SmemRegionContent::TmaTile {
            buf,
            coords,
            box_dims,
            elem_bytes,
            smem_base,
            swizzle,
            synced,
            ..
        }) => {
            let req_period = if is_wgmma {
                gmma_tma_atom_period(*swizzle)
            } else {
                tma_swizzle_physical_period(*swizzle)
            };
            smem_tile_physically_aligned_to(region_id, smem_base, req_period, lc, vars).then_some(
                LdmatrixSource::TmaTile {
                    buf: buf.as_str(),
                    coords: coords.as_slice(),
                    box_dims: box_dims.as_slice(),
                    elem_bytes: *elem_bytes,
                    smem_base,
                    swizzle: *swizzle,
                    synced: *synced,
                },
            )
        }
        _ => None,
    }
}

/// Checks that a shared-memory tile at `(region_id, smem_base)` has its physical CTA SMEM address
/// aligned to `period` bytes.
pub(super) fn smem_tile_physically_aligned_to(
    region_id: u32,
    smem_base: &IdxExpr,
    period: i64,
    lc: &verikernel_core::ir::LaunchContract,
    vars: &VarTable,
) -> bool {
    if period <= 16 {
        return true;
    }
    let Some(region) = lc.shared_regions.iter().find(|r| r.region_id == region_id) else {
        return false;
    };
    let region_aligned = if region.is_dynamic {
        lc.static_smem_bytes == 0 || i64::from(region.align_bytes) >= period
    } else if i64::from(region.align_bytes) >= period {
        true
    } else {
        let mut cursor: u64 = 0;
        let mut found_aligned = false;
        for r in &lc.shared_regions {
            if r.is_dynamic {
                continue;
            }
            let a = u64::from(r.align_bytes.max(1));
            cursor = (cursor.saturating_add(a - 1)) & !(a - 1);
            if r.region_id == region_id {
                found_aligned = cursor.is_multiple_of(period as u64);
                break;
            }
            cursor = cursor.saturating_add(u64::from(r.size_bytes));
        }
        found_aligned
    };
    if !region_aligned {
        return false;
    }
    smem_base
        .normalize_atomic(vars)
        .floor_mod_with_vars(period, vars)
        .as_const()
        == Some(0)
}

/// Checks that a shared-memory tile at `(region_id, smem_base)` has its physical CTA SMEM address
/// aligned to the full hardware TMA `Swizzle<B, 4, 3>` period (`256B` / `512B` / `1024B`) so that
/// tile-relative `ldmatrix`/`stmatrix` XOR addressing matches TMA's physical-address swizzle.
fn tma_swizzle_physically_aligned(
    region_id: u32,
    smem_base: &IdxExpr,
    swizzle: SwizzleKind,
    lc: &verikernel_core::ir::LaunchContract,
    vars: &VarTable,
) -> bool {
    smem_tile_physically_aligned_to(
        region_id,
        smem_base,
        tma_swizzle_physical_period(swizzle),
        lc,
        vars,
    )
}

fn eval_idx_concrete(expr: &IdxExpr, env: &BTreeMap<u32, i64>) -> Option<i64> {
    let mut acc = expr.constant;
    for (atom, &coeff) in &expr.terms {
        let v = match atom {
            IdxAtom::Var(id) => *env.get(id)?,
            IdxAtom::FloorDiv(inner, d) if *d > 0 => eval_idx_concrete(inner, env)?.div_euclid(*d),
            IdxAtom::FloorMod(inner, d) if *d > 0 => eval_idx_concrete(inner, env)?.rem_euclid(*d),
            _ => return None,
        };
        acc = acc.checked_add(v.checked_mul(coeff)?)?;
    }
    Some(acc)
}

fn verify_tma_store_full_tile_coverage(
    entries: &[ThreadArrayEntry],
    smem_base: &IdxExpr,
    tile_bytes: i64,
    block_threads: u32,
    vars: &VarTable,
) -> bool {
    if entries.is_empty() || tile_bytes <= 0 || tile_bytes > 131_072 {
        return false;
    }
    let rels: Vec<(IdxExpr, i64)> = entries
        .iter()
        .map(|(off, w, _, _)| (off.sub(smem_base).normalize_atomic(vars), i64::from(*w)))
        .collect();
    let v_lb0 = vars.id_of("lane_bit0");
    let v_lb1 = vars.id_of("lane_bit1");
    let v_lb2 = vars.id_of("lane_bit2");
    let v_lb3 = vars.id_of("lane_bit3");
    let v_lb4 = vars.id_of("lane_bit4");
    let v_lg = vars.id_of("lane_group");
    let v_lid = vars.id_of("laneid");
    let v_wgw = vars.id_of("wg_warp");
    let v_wid = vars.id_of("warpid");

    let mut used_vars = BTreeSet::new();
    for (rel, _) in &rels {
        rel.collect_vars(&mut used_vars);
    }
    let allowed: BTreeSet<u32> = [v_lb0, v_lb1, v_lb2, v_lb3, v_lb4, v_lg, v_lid, v_wgw, v_wid]
        .into_iter()
        .flatten()
        .collect();
    if !used_vars.is_subset(&allowed) {
        return false;
    }

    let uses_wgw = v_wgw.is_some_and(|v| used_vars.contains(&v));
    let uses_wid = v_wid.is_some_and(|v| used_vars.contains(&v));
    let num_warps = i64::from((block_threads / 32).max(1));
    let wgw_bound = if uses_wgw { num_warps.min(4) } else { 1 };
    let wid_bound = if uses_wid { num_warps } else { 1 };

    let mut covered = vec![false; tile_bytes as usize];
    let mut env = BTreeMap::new();
    for wid in 0..wid_bound {
        if let Some(v) = v_wid {
            env.insert(v, wid);
        }
        for wgw in 0..wgw_bound {
            if let Some(v) = v_wgw {
                env.insert(v, wgw);
            }
            for lane in 0..32i64 {
                if let Some(v) = v_lb0 {
                    env.insert(v, lane & 1);
                }
                if let Some(v) = v_lb1 {
                    env.insert(v, (lane >> 1) & 1);
                }
                if let Some(v) = v_lb2 {
                    env.insert(v, (lane >> 2) & 1);
                }
                if let Some(v) = v_lb3 {
                    env.insert(v, (lane >> 3) & 1);
                }
                if let Some(v) = v_lb4 {
                    env.insert(v, (lane >> 4) & 1);
                }
                if let Some(v) = v_lg {
                    env.insert(v, lane >> 2);
                }
                if let Some(v) = v_lid {
                    env.insert(v, lane);
                }
                for (rel, w) in &rels {
                    let Some(off) = eval_idx_concrete(rel, &env) else {
                        return false;
                    };
                    if off < 0 || off + *w > tile_bytes {
                        return false;
                    }
                    let start = off as usize;
                    let end = (off + *w) as usize;
                    for slot in &mut covered[start..end] {
                        *slot = true;
                    }
                }
            }
        }
    }
    covered.iter().all(|&b| b)
}

/// Folds `k >= 2` adjacent outer-row `TmaTile` slices (e.g. stacked `[64, 128] + [64, 128]` or
/// `[64, 64, 1, 1] + [64, 64, 1, 1]` TMA loads in a dynamic arena) on the fly into one contiguous
/// logical `TmaTile` when read across warpgroups by a unified consumer.
fn try_merge_overlapping_tma_tiles(matched: &[&SmemSliceEntry]) -> Option<SmemRegionContent> {
    if matched.len() < 2 {
        return None;
    }
    struct TmaPiece<'a> {
        rel_base: i64,
        buf: &'a str,
        coords: &'a [IdxExpr],
        box_dims: &'a [u32],
        elem_bytes: u32,
        tile_bytes: u32,
        smem_base: &'a IdxExpr,
        swizzle: SwizzleKind,
        synced: bool,
    }
    let SmemRegionContent::TmaTile {
        buf: ref_buf,
        coords: ref_coords,
        linear_row_col: None,
        box_dims: ref_box,
        elem_bytes: ref_eb,
        smem_base: ref_base,
        swizzle: ref_sw,
        synced: ref_synced,
        ..
    } = &matched[0].content
    else {
        return None;
    };
    if ref_coords.len() < 2
        || ref_box.len() != ref_coords.len()
        || !ref_box[2..].iter().all(|&d| d == 1)
    {
        return None;
    }

    let mut pieces = Vec::with_capacity(matched.len());
    for entry in matched {
        let SmemRegionContent::TmaTile {
            buf,
            coords,
            linear_row_col: None,
            box_dims,
            elem_bytes,
            tile_bytes,
            smem_base,
            swizzle,
            synced,
        } = &entry.content
        else {
            return None;
        };
        if buf != ref_buf
            || *elem_bytes != *ref_eb
            || *swizzle != *ref_sw
            || *synced != *ref_synced
            || coords.len() != ref_coords.len()
            || box_dims.len() != ref_box.len()
            || coords[0] != ref_coords[0]
            || coords[2..] != ref_coords[2..]
            || box_dims[0] != ref_box[0]
            || !box_dims[2..].iter().all(|&d| d == 1)
        {
            return None;
        }
        let rel_base = smem_base.sub(ref_base).as_const()?;
        pieces.push(TmaPiece {
            rel_base,
            buf: buf.as_str(),
            coords: coords.as_slice(),
            box_dims: box_dims.as_slice(),
            elem_bytes: *elem_bytes,
            tile_bytes: *tile_bytes,
            smem_base,
            swizzle: *swizzle,
            synced: *synced,
        });
    }
    pieces.sort_by_key(|p| p.rel_base);
    let mut total_b1 = pieces[0].box_dims[1];
    let mut total_bytes = pieces[0].tile_bytes;
    for pair in pieces.windows(2) {
        let (prev, next) = (&pair[0], &pair[1]);
        if next.rel_base.checked_sub(prev.rel_base) != Some(i64::from(prev.tile_bytes)) {
            return None;
        }
        if next.coords[1].sub(&prev.coords[1]).as_const() != Some(i64::from(prev.box_dims[1])) {
            return None;
        }
        total_b1 = total_b1.checked_add(next.box_dims[1])?;
        total_bytes = total_bytes.checked_add(next.tile_bytes)?;
    }
    let first = &pieces[0];
    let mut merged_box = first.box_dims.to_vec();
    merged_box[1] = total_b1;
    Some(SmemRegionContent::TmaTile {
        buf: first.buf.to_string(),
        coords: first.coords.to_vec(),
        linear_row_col: None,
        box_dims: merged_box,
        elem_bytes: first.elem_bytes,
        tile_bytes: total_bytes,
        smem_base: first.smem_base.clone(),
        swizzle: first.swizzle,
        synced: first.synced,
    })
}
