//! Symbolic affine, width-taint, pointer-provenance, swizzle-inference, and predicate domain
//! for canonical `sm_120`/`sm_120a` PTX lowering.

use super::ast::Operand;
use crate::spec::BufferElemInvariant;
use std::collections::{BTreeMap, BTreeSet};
use verikernel_core::ir::{
    AddrWidth, CmpOp, LinearCmp, LinearExpr, LinearTerm, SwizzleKind, VarScope,
};

/// Provenance of a scalar integer loaded from an immutable `in` global buffer (`buf[row, col]`).
#[derive(Debug, PartialEq, Eq)]
pub struct ArrayReadOrigin {
    pub src_buf_id: u32,
    pub row: LinearExpr,
    pub col: LinearExpr,
}

impl Clone for ArrayReadOrigin {
    fn clone(&self) -> Self {
        Self {
            src_buf_id: self.src_buf_id,
            row: self.row.duplicate(),
            col: self.col.duplicate(),
        }
    }
}

/// Hierarchical uniformity scope of a symbolic variable across grid, cluster, CTA, and thread.
///
/// Ordered from coarsest (`Grid`) to finest (`Thread`) so SMT cloning levels reduce to simple
/// range comparisons (`uniformity >= Cta` for cluster, `uniformity >= Cluster` for grid-wide).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum VarUniformity {
    /// Identical across every CTA and thread in the launch (`OpSpec.dims`, scalar kernel params).
    Grid,
    /// Identical across all CTAs in the same cluster (`cluster_id.x`, `ctaid.y`, `ctaid.z`).
    Cluster,
    /// Identical across all threads in the same CTA (`ctaid.x`, `cluster_ctarank`, CTA-uniform temps).
    Cta,
    /// Varies across threads inside a CTA (`tid.*`, `laneid`, `warpid`, thread-local temps).
    Thread,
}

impl VarUniformity {
    pub fn var_scope(self) -> VarScope {
        if self == Self::Thread {
            VarScope::ThreadLocal
        } else {
            VarScope::CtaUniform
        }
    }

    pub fn from_scope(scope: VarScope) -> Self {
        match scope {
            VarScope::CtaUniform => Self::Cta,
            VarScope::ThreadLocal => Self::Thread,
        }
    }
}

/// Symbolic variable metadata used by the dual-SMT discharge engine to emit domain axioms.
#[derive(Debug, PartialEq, Eq)]
pub struct VarInfo {
    pub id: u32,
    pub name: String,
    pub uniformity: VarUniformity,
    pub min_val: Option<i64>,
    pub max_val: Option<i64>,
    pub multiple_of: Option<i64>,
    /// True for hardware launch/thread coordinate variables (`tid.*`, `laneid`, `warpid`,
    /// `lane_group`, `lane_bit*`, `ctaid.*`, `cluster_ctarank`, `cluster_id.x`).
    pub is_coord: bool,
    /// Optional exact linear definition (e.g., `tid.x == 32*warpid + laneid`, `laneid == 4*lane_group + 2*lane_bit1 + lane_bit0`).
    pub linear_def: Option<LinearExpr>,
    /// Optional immutable global-buffer read provenance for 2-instance congruence and injectivity.
    pub array_read: Option<ArrayReadOrigin>,
}

impl VarInfo {
    pub fn scope(&self) -> VarScope {
        self.uniformity.var_scope()
    }

    pub fn is_thread_coord(&self) -> bool {
        self.is_coord && self.uniformity == VarUniformity::Thread
    }
}

impl Clone for VarInfo {
    fn clone(&self) -> Self {
        Self {
            id: self.id,
            name: self.name.clone(),
            uniformity: self.uniformity,
            min_val: self.min_val,
            max_val: self.max_val,
            multiple_of: self.multiple_of,
            is_coord: self.is_coord,
            linear_def: self.linear_def.as_ref().map(LinearExpr::duplicate),
            array_read: self.array_read.clone(),
        }
    }
}

/// Deterministic table of symbolic integer variables referenced by `LinearExpr` terms.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct VarTable {
    vars: Vec<VarInfo>,
    by_name: BTreeMap<String, u32>,
    extra_equalities: Vec<(LinearExpr, LinearExpr)>,
    extra_cmps: Vec<LinearCmp>,
    buf_elem_invariants: BTreeMap<u32, BufferElemInvariant>,
}

impl Clone for VarTable {
    fn clone(&self) -> Self {
        Self {
            vars: self.vars.clone(),
            by_name: self.by_name.clone(),
            extra_equalities: self
                .extra_equalities
                .iter()
                .map(|(l, r)| (l.duplicate(), r.duplicate()))
                .collect(),
            extra_cmps: self.extra_cmps.iter().map(LinearCmp::duplicate).collect(),
            buf_elem_invariants: self.buf_elem_invariants.clone(),
        }
    }
}

impl VarTable {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add_equality(&mut self, lhs: LinearExpr, rhs: LinearExpr) {
        self.extra_equalities.push((lhs, rhs));
    }

    pub fn equalities(&self) -> &[(LinearExpr, LinearExpr)] {
        &self.extra_equalities
    }

    pub fn add_cmp(&mut self, cmp: LinearCmp) {
        self.extra_cmps.push(cmp);
    }

    pub fn extra_cmps(&self) -> &[LinearCmp] {
        &self.extra_cmps
    }

    pub fn intern(
        &mut self,
        name: impl Into<String>,
        uniformity: VarUniformity,
        min_val: Option<i64>,
        max_val: Option<i64>,
        multiple_of: Option<i64>,
        is_coord: bool,
    ) -> u32 {
        let name = name.into();
        if let Some(&id) = self.by_name.get(&name) {
            return id;
        }
        let id = self.vars.len() as u32;
        self.by_name.insert(name.clone(), id);
        self.vars.push(VarInfo {
            id,
            name,
            uniformity,
            min_val,
            max_val,
            multiple_of,
            is_coord,
            linear_def: None,
            array_read: None,
        });
        id
    }

    pub fn fresh(
        &mut self,
        prefix: &str,
        uniformity: VarUniformity,
        min_val: Option<i64>,
        max_val: Option<i64>,
        multiple_of: Option<i64>,
    ) -> u32 {
        let id = self.vars.len() as u32;
        let name = format!("{prefix}_{id}");
        self.by_name.insert(name.clone(), id);
        self.vars.push(VarInfo {
            id,
            name,
            uniformity,
            min_val,
            max_val,
            multiple_of,
            is_coord: false,
            linear_def: None,
            array_read: None,
        });
        id
    }

    /// Computes the transitive closure of `seed` over `linear_def` and `array_read` dependencies so
    /// every variable derived from a cloned variable is also cloned in SMT queries.
    pub fn clone_closure(&self, mut cloned: BTreeSet<u32>) -> BTreeSet<u32> {
        let mut changed = true;
        while changed {
            changed = false;
            for v in &self.vars {
                if cloned.contains(&v.id) {
                    continue;
                }
                let def_touches = v
                    .linear_def
                    .as_ref()
                    .is_some_and(|e| e.terms.iter().any(|t| cloned.contains(&t.var_id)));
                let read_touches = v.array_read.as_ref().is_some_and(|orig| {
                    orig.row.terms.iter().any(|t| cloned.contains(&t.var_id))
                        || orig.col.terms.iter().any(|t| cloned.contains(&t.var_id))
                });
                if def_touches || read_touches {
                    cloned.insert(v.id);
                    changed = true;
                }
            }
        }
        cloned
    }

    pub fn set_array_read(&mut self, id: u32, origin: ArrayReadOrigin) {
        if let Some(v) = self.vars.get_mut(id as usize) {
            v.array_read = Some(origin);
        }
    }

    pub fn set_buf_elem_invariant(&mut self, buf_id: u32, inv: BufferElemInvariant) {
        self.buf_elem_invariants.insert(buf_id, inv);
    }

    pub fn buf_elem_invariant(&self, buf_id: u32) -> Option<BufferElemInvariant> {
        self.buf_elem_invariants.get(&buf_id).copied()
    }

    pub fn set_linear_def(&mut self, id: u32, def: LinearExpr) {
        if let Some(v) = self.vars.get_mut(id as usize) {
            v.linear_def = Some(def);
        }
    }

    pub fn get(&self, id: u32) -> Option<&VarInfo> {
        self.vars.get(id as usize)
    }

    pub fn id_of(&self, name: &str) -> Option<u32> {
        self.by_name.get(name).copied()
    }

    pub fn all(&self) -> &[VarInfo] {
        &self.vars
    }

    /// Conservatively checks whether `e` is provably non-negative (`e >= 0`) from static
    /// variable lower bounds (guards unsigned 32-bit widening & comparison soundness).
    pub fn expr_is_provably_nonneg(&self, e: &LinearExpr) -> bool {
        if e.constant < 0 {
            return false;
        }
        for t in &e.terms {
            if t.coeff < 0 {
                return false;
            }
            match self.get(t.var_id).and_then(|v| v.min_val) {
                Some(min_v) if min_v >= 0 => {}
                _ => return false,
            }
        }
        true
    }

    /// Returns static `(min, max)` bounds for a simple single variable `var == expr` if bounded.
    pub fn var_bounds(&self, var_id: u32) -> Option<(i64, i64)> {
        let info = self.get(var_id)?;
        Some((info.min_val?, info.max_val?))
    }
}

/// Verified shared-memory swizzle layout inferred directly from PTX address arithmetic.
#[derive(Debug, PartialEq, Eq)]
pub struct InferredSwizzle {
    pub kind: SwizzleKind,
    pub row_bytes: u32,
    pub row_expr: Option<LinearExpr>,
}

impl Clone for InferredSwizzle {
    fn clone(&self) -> Self {
        Self {
            kind: self.kind,
            row_bytes: self.row_bytes,
            row_expr: self.row_expr.as_ref().map(LinearExpr::duplicate),
        }
    }
}

/// Symbolic value tracked for a PTX register during lowering.
#[derive(Debug)]
pub enum SymVal {
    /// Affine integer expression carrying address-width taint (`U32Offset` vs `U64Offset`).
    Linear { expr: LinearExpr, width: AddrWidth },
    /// Bilinear index `row * stride_var + col` preserved in split-domain form for 2D bounds.
    RowCol {
        row: LinearExpr,
        stride_var: u32,
        col: LinearExpr,
        scale_bytes: i64,
        addr_width: AddrWidth,
    },
    /// Global buffer pointer with offset expression and optional 2D `(row, col)` coordinates.
    GlobalPtr {
        buf_id: u32,
        byte_offset: Option<LinearExpr>,
        row_col: Option<(LinearExpr, LinearExpr)>,
        addr_width: AddrWidth,
        slot_expr: Option<LinearExpr>,
    },
    /// Shared-memory pointer inside region `region_id` with verified swizzle provenance
    /// and optional cluster target rank from `mapa.shared::cluster`.
    SharedPtr {
        region_id: u32,
        byte_offset: LinearExpr,
        swizzle: Option<InferredSwizzle>,
        target_rank: Option<LinearExpr>,
    },
    /// Intermediate XOR swizzle offset `((row & mask) << 4)` awaiting `xor.b32` with a `SharedPtr`.
    XorSwizzleTerm { row: LinearExpr, mask: i64 },
    /// Value loaded from memory, preserving its load-coordinate provenance (for MMA scale checks)
    /// and optional fresh symbolic variable (for scalar integer guards like `slot != 0`).
    LoadedVal {
        scope: VarScope,
        coord: Option<LinearExpr>,
        sym_var: Option<u32>,
    },
    /// L2 `evict_first` cache policy handle returned by `createpolicy.fractional.L2::evict_first`.
    CachePolicyEvictFirst,
    /// Loop-carried parity bit initialized to `0` and toggled once per iteration (`xor p, p, 1`).
    ParityToggle,
    /// Non-affine value retaining uniformity scope.
    Opaque { scope: VarScope },
}

impl Clone for SymVal {
    fn clone(&self) -> Self {
        match self {
            Self::Linear { expr, width } => Self::Linear {
                expr: expr.duplicate(),
                width: *width,
            },
            Self::RowCol {
                row,
                stride_var,
                col,
                scale_bytes,
                addr_width,
            } => Self::RowCol {
                row: row.duplicate(),
                stride_var: *stride_var,
                col: col.duplicate(),
                scale_bytes: *scale_bytes,
                addr_width: *addr_width,
            },
            Self::GlobalPtr {
                buf_id,
                byte_offset,
                row_col,
                addr_width,
                slot_expr,
            } => Self::GlobalPtr {
                buf_id: *buf_id,
                byte_offset: byte_offset.as_ref().map(LinearExpr::duplicate),
                row_col: row_col
                    .as_ref()
                    .map(|(r, c)| (r.duplicate(), c.duplicate())),
                addr_width: *addr_width,
                slot_expr: slot_expr.as_ref().map(LinearExpr::duplicate),
            },
            Self::SharedPtr {
                region_id,
                byte_offset,
                swizzle,
                target_rank,
            } => Self::SharedPtr {
                region_id: *region_id,
                byte_offset: byte_offset.duplicate(),
                swizzle: swizzle.clone(),
                target_rank: target_rank.as_ref().map(LinearExpr::duplicate),
            },
            Self::XorSwizzleTerm { row, mask } => Self::XorSwizzleTerm {
                row: row.duplicate(),
                mask: *mask,
            },
            Self::LoadedVal {
                scope,
                coord,
                sym_var,
            } => Self::LoadedVal {
                scope: *scope,
                coord: coord.as_ref().map(LinearExpr::duplicate),
                sym_var: *sym_var,
            },
            Self::CachePolicyEvictFirst => Self::CachePolicyEvictFirst,
            Self::ParityToggle => Self::ParityToggle,
            Self::Opaque { scope } => Self::Opaque { scope: *scope },
        }
    }
}

/// Symbolic predicate tracked for `%p*` registers.
#[derive(Debug)]
pub enum PredVal {
    Const(bool),
    Cmp(LinearCmp),
    And(Box<PredVal>, Box<PredVal>),
    Or(Box<PredVal>, Box<PredVal>),
    Opaque { scope: VarScope },
}

impl Clone for PredVal {
    fn clone(&self) -> Self {
        match self {
            Self::Const(b) => Self::Const(*b),
            Self::Cmp(c) => Self::Cmp(c.duplicate()),
            Self::And(a, b) => Self::And(a.clone(), b.clone()),
            Self::Or(a, b) => Self::Or(a.clone(), b.clone()),
            Self::Opaque { scope } => Self::Opaque { scope: *scope },
        }
    }
}

impl PredVal {
    pub fn negated(&self) -> Self {
        match self {
            Self::Const(b) => Self::Const(!b),
            Self::Cmp(c) => Self::Cmp(c.negated()),
            Self::And(a, b) => Self::Or(Box::new(a.negated()), Box::new(b.negated())),
            Self::Or(a, b) => Self::And(Box::new(a.negated()), Box::new(b.negated())),
            Self::Opaque { scope } => Self::Opaque { scope: *scope },
        }
    }

    pub fn is_cta_uniform(&self) -> bool {
        match self {
            Self::Const(_) => true,
            Self::Cmp(c) => c.is_cta_uniform(),
            Self::And(a, b) | Self::Or(a, b) => a.is_cta_uniform() && b.is_cta_uniform(),
            Self::Opaque { scope } => *scope == VarScope::CtaUniform,
        }
    }
}

#[derive(Clone, Debug)]
pub struct SymEnv {
    pub regs: BTreeMap<String, SymVal>,
    pub preds: BTreeMap<String, PredVal>,
    pub active_lanes_mask: u32,
}

impl SymEnv {
    pub fn new() -> Self {
        Self {
            regs: BTreeMap::new(),
            preds: BTreeMap::new(),
            active_lanes_mask: 0xFFFF_FFFF,
        }
    }

    /// Invalidates every register/predicate targeted by a destination operand (`Reg`, `Tuple`, `DualReg`).
    pub fn invalidate_dst(&mut self, op: &Operand, scope: VarScope) {
        match op {
            Operand::Reg(r) => {
                if self.preds.contains_key(r) || r.starts_with("%p") {
                    self.preds.insert(r.clone(), PredVal::Opaque { scope });
                } else {
                    self.regs.insert(r.clone(), SymVal::Opaque { scope });
                }
            }
            Operand::DualReg(a, b) => {
                if a != "_" {
                    self.invalidate_dst(&Operand::Reg(a.clone()), scope);
                }
                if b != "_" {
                    self.invalidate_dst(&Operand::Reg(b.clone()), scope);
                }
            }
            Operand::Tuple(items) => {
                for item in items {
                    self.invalidate_dst(item, scope);
                }
            }
            _ => {}
        }
    }
}

impl Default for SymEnv {
    fn default() -> Self {
        Self::new()
    }
}

// --- LinearExpr helpers ---

pub fn expr_const(c: i64) -> LinearExpr {
    LinearExpr::constant(c)
}

pub fn expr_var(var_id: u32, scope: VarScope) -> LinearExpr {
    LinearExpr::single_var(var_id, scope)
}

pub fn expr_as_const(e: &LinearExpr) -> Option<i64> {
    if e.terms.is_empty() {
        Some(e.constant)
    } else {
        None
    }
}

pub fn expr_normalize(terms_in: &[LinearTerm], constant: i64) -> LinearExpr {
    let mut acc: BTreeMap<u32, (i64, VarScope)> = BTreeMap::new();
    for t in terms_in {
        if t.coeff == 0 {
            continue;
        }
        acc.entry(t.var_id)
            .and_modify(|(c, _)| *c = c.saturating_add(t.coeff))
            .or_insert((t.coeff, t.scope));
    }
    let mut terms = Vec::new();
    for (var_id, (coeff, scope)) in acc {
        if coeff != 0 {
            terms.push(LinearTerm {
                coeff,
                var_id,
                scope,
            });
        }
    }
    LinearExpr { terms, constant }
}

pub fn expr_add(a: &LinearExpr, b: &LinearExpr) -> LinearExpr {
    let mut terms = Vec::with_capacity(a.terms.len() + b.terms.len());
    terms.extend_from_slice(&a.terms);
    terms.extend_from_slice(&b.terms);
    expr_normalize(&terms, a.constant.saturating_add(b.constant))
}

pub fn expr_sub(a: &LinearExpr, b: &LinearExpr) -> LinearExpr {
    let mut terms = Vec::with_capacity(a.terms.len() + b.terms.len());
    terms.extend_from_slice(&a.terms);
    for t in &b.terms {
        terms.push(LinearTerm {
            coeff: t.coeff.saturating_neg(),
            var_id: t.var_id,
            scope: t.scope,
        });
    }
    expr_normalize(&terms, a.constant.saturating_sub(b.constant))
}

pub fn expr_scale(a: &LinearExpr, factor: i64) -> LinearExpr {
    if factor == 0 {
        return expr_const(0);
    }
    let terms: Vec<LinearTerm> = a
        .terms
        .iter()
        .map(|t| LinearTerm {
            coeff: t.coeff.saturating_mul(factor),
            var_id: t.var_id,
            scope: t.scope,
        })
        .collect();
    expr_normalize(&terms, a.constant.saturating_mul(factor))
}

pub fn expr_div_exact(a: &LinearExpr, divisor: i64) -> Option<LinearExpr> {
    if divisor <= 0 || a.constant % divisor != 0 {
        return None;
    }
    let mut terms = Vec::with_capacity(a.terms.len());
    for t in &a.terms {
        if t.coeff % divisor != 0 {
            return None;
        }
        terms.push(LinearTerm {
            coeff: t.coeff / divisor,
            var_id: t.var_id,
            scope: t.scope,
        });
    }
    Some(LinearExpr {
        terms,
        constant: a.constant / divisor,
    })
}

pub fn expr_scope(e: &LinearExpr) -> VarScope {
    if e.is_cta_uniform() {
        VarScope::CtaUniform
    } else {
        VarScope::ThreadLocal
    }
}

pub fn combine_scopes(a: VarScope, b: VarScope) -> VarScope {
    if a == VarScope::CtaUniform && b == VarScope::CtaUniform {
        VarScope::CtaUniform
    } else {
        VarScope::ThreadLocal
    }
}

pub fn combine_width(a: AddrWidth, b: AddrWidth) -> AddrWidth {
    if matches!(a, AddrWidth::U32Offset) || matches!(b, AddrWidth::U32Offset) {
        AddrWidth::U32Offset
    } else {
        AddrWidth::U64Offset
    }
}

pub fn sym_scope(v: &SymVal) -> VarScope {
    match v {
        SymVal::Linear { expr, .. } => expr_scope(expr),
        SymVal::RowCol { row, col, .. } => combine_scopes(expr_scope(row), expr_scope(col)),
        SymVal::GlobalPtr {
            byte_offset,
            row_col,
            slot_expr,
            ..
        } => {
            let mut s = byte_offset
                .as_ref()
                .map(expr_scope)
                .unwrap_or(VarScope::ThreadLocal);
            if let Some((r, c)) = row_col {
                s = combine_scopes(s, combine_scopes(expr_scope(r), expr_scope(c)));
            }
            if let Some(se) = slot_expr {
                s = combine_scopes(s, expr_scope(se));
            }
            s
        }
        SymVal::SharedPtr {
            byte_offset,
            target_rank,
            ..
        } => {
            let s = expr_scope(byte_offset);
            match target_rank {
                Some(r) => combine_scopes(s, expr_scope(r)),
                None => s,
            }
        }
        SymVal::XorSwizzleTerm { row, .. } => expr_scope(row),
        SymVal::LoadedVal { scope, .. } | SymVal::Opaque { scope } => *scope,
        SymVal::CachePolicyEvictFirst | SymVal::ParityToggle => VarScope::CtaUniform,
    }
}

pub fn sym_scope_opt(v: Option<&SymVal>) -> VarScope {
    v.map(sym_scope).unwrap_or(VarScope::ThreadLocal)
}

pub fn same_sym_val(a: &SymVal, b: &SymVal) -> bool {
    match (a, b) {
        (
            SymVal::Linear {
                expr: ea,
                width: wa,
            },
            SymVal::Linear {
                expr: eb,
                width: wb,
            },
        ) => ea == eb && wa == wb,
        (
            SymVal::RowCol {
                row: r1,
                stride_var: s1,
                col: c1,
                scale_bytes: sc1,
                addr_width: w1,
            },
            SymVal::RowCol {
                row: r2,
                stride_var: s2,
                col: c2,
                scale_bytes: sc2,
                addr_width: w2,
            },
        ) => r1 == r2 && s1 == s2 && c1 == c2 && sc1 == sc2 && w1 == w2,
        (
            SymVal::SharedPtr {
                region_id: r1,
                byte_offset: o1,
                swizzle: sw1,
                target_rank: tr1,
            },
            SymVal::SharedPtr {
                region_id: r2,
                byte_offset: o2,
                swizzle: sw2,
                target_rank: tr2,
            },
        ) => r1 == r2 && o1 == o2 && sw1 == sw2 && tr1 == tr2,
        (
            SymVal::GlobalPtr {
                buf_id: b1,
                byte_offset: o1,
                row_col: rc1,
                addr_width: w1,
                slot_expr: sl1,
            },
            SymVal::GlobalPtr {
                buf_id: b2,
                byte_offset: o2,
                row_col: rc2,
                addr_width: w2,
                slot_expr: sl2,
            },
        ) => b1 == b2 && o1 == o2 && rc1 == rc2 && w1 == w2 && sl1 == sl2,
        (
            SymVal::XorSwizzleTerm { row: r1, mask: m1 },
            SymVal::XorSwizzleTerm { row: r2, mask: m2 },
        ) => r1 == r2 && m1 == m2,
        (
            SymVal::LoadedVal {
                scope: s1,
                coord: c1,
                sym_var: v1,
            },
            SymVal::LoadedVal {
                scope: s2,
                coord: c2,
                sym_var: v2,
            },
        ) => s1 == s2 && c1 == c2 && v1 == v2,
        (SymVal::CachePolicyEvictFirst, SymVal::CachePolicyEvictFirst) => true,
        (SymVal::ParityToggle, SymVal::ParityToggle) => true,
        _ => false,
    }
}

pub fn same_pred_val(a: &PredVal, b: &PredVal) -> bool {
    match (a, b) {
        (PredVal::Const(x), PredVal::Const(y)) => x == y,
        (PredVal::Cmp(x), PredVal::Cmp(y)) => x == y,
        (PredVal::And(a1, a2), PredVal::And(b1, b2))
        | (PredVal::Or(a1, a2), PredVal::Or(b1, b2)) => {
            same_pred_val(a1, b1) && same_pred_val(a2, b2)
        }
        (PredVal::Opaque { scope: s1 }, PredVal::Opaque { scope: s2 }) => s1 == s2,
        _ => false,
    }
}

/// Joins two branch environments conservatively while preserving unmodified identical bindings.
pub fn join_sym_envs(base: &SymEnv, a: &SymEnv, b: &SymEnv) -> SymEnv {
    let mut regs = BTreeMap::new();
    for (k, va) in &a.regs {
        if let Some(vb) = b.regs.get(k) {
            if same_sym_val(va, vb) {
                regs.insert(k.clone(), va.clone());
            } else {
                regs.insert(
                    k.clone(),
                    SymVal::Opaque {
                        scope: combine_scopes(sym_scope(va), sym_scope(vb)),
                    },
                );
            }
        }
    }
    let mut preds = BTreeMap::new();
    for (k, pa) in &a.preds {
        if let Some(pb) = b.preds.get(k) {
            if same_pred_val(pa, pb) {
                preds.insert(k.clone(), pa.clone());
            } else if pa.is_cta_uniform() && pb.is_cta_uniform() {
                preds.insert(
                    k.clone(),
                    PredVal::Opaque {
                        scope: VarScope::CtaUniform,
                    },
                );
            } else {
                preds.insert(
                    k.clone(),
                    PredVal::Opaque {
                        scope: VarScope::ThreadLocal,
                    },
                );
            }
        }
    }
    SymEnv {
        regs,
        preds,
        active_lanes_mask: base.active_lanes_mask,
    }
}

/// Attempts to infer a verified linear row stride `row_bytes` from an affine shared-memory
/// offset `base + row * row_bytes + col` where the largest thread-local stride coefficient
/// is a multiple of 16 bytes.
pub fn infer_linear_smem_row_bytes(byte_offset: &LinearExpr) -> Option<u32> {
    let mut best: Option<i64> = None;
    for t in &byte_offset.terms {
        let abs_c = t.coeff.abs();
        if abs_c >= 16 && abs_c % 16 == 0 {
            best = Some(best.map_or(abs_c, |b| b.max(abs_c)));
        }
    }
    best.and_then(|v| u32::try_from(v).ok())
}

/// Verifies whether `base_off ^ ((row & mask) << 4)` is a sound canonical XOR swizzle
/// (`Xor32B` for mask=1, `Xor64B` for mask=3, `Xor128B` for mask=7), checking BOTH:
/// - `base_const % period == 0`, AND
/// - every row stride coefficient in `base_off` is divisible by `period` (or `16` for sub-row col).
pub fn verify_xor_swizzle(
    byte_offset: &LinearExpr,
    row: &LinearExpr,
    mask: i64,
) -> Option<InferredSwizzle> {
    let (kind, period) = match mask {
        1 => (SwizzleKind::Xor32B, 32i64),
        3 => (SwizzleKind::Xor64B, 64i64),
        7 => (SwizzleKind::Xor128B, 128i64),
        _ => return None,
    };
    if byte_offset.constant.rem_euclid(period) != 0 {
        return None;
    }
    let row_bytes = infer_linear_smem_row_bytes(byte_offset)?;
    if i64::from(row_bytes) % period != 0 {
        return None;
    }
    Some(InferredSwizzle {
        kind,
        row_bytes,
        row_expr: Some(row.duplicate()),
    })
}

/// Folds a conjunction of bounded equality predicates (`a == ca && b == cb`, e.g.
/// `warpid == 0 && laneid == 0` or `tid.x == 0 && tid.y == 0`) into a single mathematically
/// equivalent `LinearCmp`: `a + (max_a + 1) * b == ca + (max_a + 1) * cb`.
pub fn fold_bounded_eq_conjunction(pred: &PredVal, vars: &VarTable) -> Option<LinearCmp> {
    let mut eqs: Vec<(u32, VarScope, i64, i64)> = Vec::new();
    if !collect_bounded_var_eqs(pred, vars, &mut eqs) || eqs.is_empty() {
        return None;
    }
    let mut terms = Vec::new();
    let mut rhs_val: i64 = 0;
    let mut radix: i64 = 1;
    for (vid, scope, target_c, max_v) in eqs {
        terms.push(LinearTerm {
            coeff: radix,
            var_id: vid,
            scope,
        });
        rhs_val = rhs_val.checked_add(radix.checked_mul(target_c)?)?;
        let base = max_v.checked_add(1)?;
        radix = radix.checked_mul(base)?;
    }
    Some(LinearCmp {
        lhs: expr_normalize(&terms, 0),
        op: CmpOp::Eq,
        rhs: expr_const(rhs_val),
    })
}

fn collect_bounded_var_eqs(
    pred: &PredVal,
    vars: &VarTable,
    out: &mut Vec<(u32, VarScope, i64, i64)>,
) -> bool {
    match pred {
        PredVal::And(a, b) => {
            collect_bounded_var_eqs(a, vars, out) && collect_bounded_var_eqs(b, vars, out)
        }
        PredVal::Cmp(cmp) if matches!(cmp.op, CmpOp::Eq) => {
            if let Some((vid, scope, c, max_v)) = extract_var_eq_const(&cmp.lhs, &cmp.rhs, vars)
                .or_else(|| extract_var_eq_const(&cmp.rhs, &cmp.lhs, vars))
            {
                out.push((vid, scope, c, max_v));
                true
            } else {
                false
            }
        }
        _ => false,
    }
}

fn extract_var_eq_const(
    lhs: &LinearExpr,
    rhs: &LinearExpr,
    vars: &VarTable,
) -> Option<(u32, VarScope, i64, i64)> {
    let c = expr_as_const(rhs)?;
    if lhs.constant != 0 || lhs.terms.len() != 1 || lhs.terms[0].coeff != 1 {
        return None;
    }
    let t = lhs.terms[0];
    let (min_v, max_v) = vars.var_bounds(t.var_id)?;
    if min_v < 0 || c < min_v || c > max_v {
        return None;
    }
    Some((t.var_id, t.scope, c, max_v))
}
