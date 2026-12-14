//! Symbolic affine, width-taint, pointer-provenance, swizzle-inference, and predicate domain
//! for canonical `sm_120`/`sm_120a` PTX lowering.

use super::ast::Operand;
use crate::spec::BufferElemInvariant;
use std::collections::{BTreeMap, BTreeSet};
use verikernel_core::ir::{
    AddrWidth, CmpOp, LinearCmp, LinearExpr, LinearTerm, SwizzleKind, VarScope,
};
use verikernel_core::linear::{BoundedEqTerm, VarIntervalBound, VarPartialBound};

/// Canonical CTA grid coordinate variable names along `(x, y, z)`.
pub const CTA_AXIS_NAMES: [&str; 3] = ["ctaid.x", "ctaid.y", "ctaid.z"];

/// Canonical reversed-grid LPT coordinate variable names `(nctaid.{x,y,z} - 1) - ctaid.{x,y,z}`.
pub const CTA_AXIS_REV_NAMES: [&str; 3] = ["rev_ctaid.x", "rev_ctaid.y", "rev_ctaid.z"];

/// Provenance of a scalar integer loaded from an immutable `in` global buffer (`buf[coords...]`).
#[derive(Debug, PartialEq, Eq)]
pub struct ArrayReadOrigin {
    pub src_buf_id: u32,
    pub coords: Vec<LinearExpr>,
}

impl Clone for ArrayReadOrigin {
    fn clone(&self) -> Self {
        Self {
            src_buf_id: self.src_buf_id,
            coords: self.coords.iter().map(LinearExpr::duplicate).collect(),
        }
    }
}

/// Hierarchical uniformity scope of a symbolic variable across world, rank, cluster, CTA, and thread.
///
/// Ordered from coarsest (`Grid`, world-uniform across all ranks) to finest (`Thread`) so SMT
/// cloning levels reduce to range comparisons (`uniformity >= Cta` for cluster `_c2`,
/// `uniformity >= Rank` for multi-GPU grid-wide `_g2`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum VarUniformity {
    /// Identical across every rank, CTA, and thread in the world (`OpSpec.dims`, scalar kernel params).
    Grid,
    /// Identical across all CTAs/threads on one GPU, varies across ranks `0..W` (`rank`).
    Rank,
    /// Identical across all CTAs in the same cluster (`cluster_id.x`, `ctaid.y`, `ctaid.z`).
    Cluster,
    /// Identical across all threads in the same CTA (`ctaid.x`, `cluster_ctarank`, CTA-uniform temps).
    Cta,
    /// Varies across threads inside a CTA (`tid.*`, `laneid`, `warpid`, thread-local temps).
    Thread,
}

impl VarUniformity {
    pub fn var_scope(self) -> VarScope {
        match self {
            Self::Grid | Self::Cluster | Self::Cta => VarScope::WorldUniform,
            Self::Rank => VarScope::CtaUniform,
            Self::Thread => VarScope::ThreadLocal,
        }
    }

    pub fn from_scope(scope: VarScope) -> Self {
        match scope {
            VarScope::WorldUniform => Self::Cta,
            VarScope::CtaUniform => Self::Rank,
            VarScope::WarpgroupUniform | VarScope::WarpUniform | VarScope::ThreadLocal => {
                Self::Thread
            }
        }
    }
}

/// Semantic classification of a symbolic variable in [`VarTable`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VarKind {
    /// Hardware launch or thread coordinate (`tid.*`, `laneid`, `warpid`, `warpgroup_id`,
    /// `wg_warp`, `lane_group`, `lane_bit*`, `ctaid.*`, `cluster_ctarank`, `cluster_id.x`).
    Coord,
    /// Single loop trip counter (`0..`) coupling loop induction variables.
    LoopTrip,
    /// Scalar loop induction variable with a linear trip-counter definition.
    LoopIv,
    /// Cyclic predecessor ITE variable for an N-stage ring counter (`ite(s == 0, N-1, s-1)`).
    RingStagePrev,
    /// Fail-closed unconstrained placeholder for an unresolved address/index expression.
    Unknown,
    /// General symbolic parameter, dimension, scalar temporary, or quotient/remainder variable.
    General,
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
    pub kind: VarKind,
    /// Optional exact linear definition (e.g., `tid.x == 32*warpid + laneid`, `laneid == 4*lane_group + 2*lane_bit1 + lane_bit0`).
    pub linear_def: Option<LinearExpr>,
    /// Optional exact `ite(cmp, then_e, else_e)` definition (from `min`, `max`, `selp`).
    pub ite_def: Option<(LinearCmp, LinearExpr, LinearExpr)>,
    /// Optional immutable global-buffer read provenance for 2-instance congruence and injectivity.
    pub array_read: Option<ArrayReadOrigin>,
}

impl VarInfo {
    pub fn scope(&self) -> VarScope {
        self.uniformity.var_scope()
    }

    pub fn is_coord(&self) -> bool {
        self.kind == VarKind::Coord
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
            kind: self.kind,
            linear_def: self.linear_def.as_ref().map(LinearExpr::duplicate),
            ite_def: self
                .ite_def
                .as_ref()
                .map(|(c, t, e)| (c.duplicate(), t.duplicate(), e.duplicate())),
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
    div_mod_cache: Vec<(LinearExpr, i64, u32, u32)>,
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
            div_mod_cache: self
                .div_mod_cache
                .iter()
                .map(|(e, d, q, r)| (e.duplicate(), *d, *q, *r))
                .collect(),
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

    /// Returns the multi-GPU rank coordinate variable ID (`VarUniformity::Rank && is_coord()`),
    /// avoiding collisions with single-GPU `OpSpec` dims or scalars named `"rank"`.
    pub fn rank_var_id(&self) -> Option<u32> {
        self.vars
            .iter()
            .find(|v| v.uniformity == VarUniformity::Rank && v.is_coord())
            .map(|v| v.id)
    }

    pub fn div_mod_entries(&self) -> &[(LinearExpr, i64, u32, u32)] {
        &self.div_mod_cache
    }

    /// Recombines `divisor * quot + rem -> dividend` when `(quot, rem)` is a registered Euclidean
    /// `(dividend / divisor, dividend % divisor)` pair in `div_mod_cache`.
    pub fn try_recombine_div_mod(
        &self,
        quot: &LinearExpr,
        rem: &LinearExpr,
        divisor: i64,
    ) -> Option<LinearExpr> {
        if divisor <= 0
            || quot.constant != 0
            || rem.constant != 0
            || quot.terms.len() != 1
            || rem.terms.len() != 1
            || quot.terms[0].coeff != 1
            || rem.terms[0].coeff != 1
        {
            return None;
        }
        let q_id = quot.terms[0].var_id;
        let r_id = rem.terms[0].var_id;
        for (orig, d, q, r) in &self.div_mod_cache {
            if *d == divisor && *q == q_id && *r == r_id {
                return Some(orig.duplicate());
            }
        }
        None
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
            kind: if is_coord {
                VarKind::Coord
            } else {
                VarKind::General
            },
            linear_def: None,
            ite_def: None,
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
            kind: VarKind::General,
            linear_def: None,
            ite_def: None,
            array_read: None,
        });
        id
    }

    pub fn fresh_with_kind(
        &mut self,
        prefix: &str,
        kind: VarKind,
        uniformity: VarUniformity,
        min_val: Option<i64>,
        max_val: Option<i64>,
        multiple_of: Option<i64>,
    ) -> u32 {
        let id = self.fresh(prefix, uniformity, min_val, max_val, multiple_of);
        self.set_kind(id, kind);
        id
    }

    pub fn set_kind(&mut self, id: u32, kind: VarKind) {
        if let Some(v) = self.vars.get_mut(id as usize) {
            v.kind = kind;
        }
    }

    /// Interns a fresh symbolic variable with an exact SMT `(ite cmp then_e else_e)` definition.
    #[allow(clippy::too_many_arguments)]
    pub fn intern_ite(
        &mut self,
        prefix: &str,
        uniformity: VarUniformity,
        min_val: Option<i64>,
        max_val: Option<i64>,
        cmp: LinearCmp,
        then_e: LinearExpr,
        else_e: LinearExpr,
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
            multiple_of: None,
            kind: VarKind::General,
            linear_def: None,
            ite_def: Some((cmp, then_e, else_e)),
            array_read: None,
        });
        id
    }

    /// Computes the transitive closure of `seed` over `linear_def`, `ite_def`, and `array_read`
    /// dependencies so every variable derived from a cloned variable is also cloned in SMT queries.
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
                let ite_touches = v.ite_def.as_ref().is_some_and(|(cmp, then_e, else_e)| {
                    cmp.lhs.terms.iter().any(|t| cloned.contains(&t.var_id))
                        || cmp.rhs.terms.iter().any(|t| cloned.contains(&t.var_id))
                        || then_e.terms.iter().any(|t| cloned.contains(&t.var_id))
                        || else_e.terms.iter().any(|t| cloned.contains(&t.var_id))
                });
                let read_touches = v.array_read.as_ref().is_some_and(|orig| {
                    orig.coords
                        .iter()
                        .any(|c| c.terms.iter().any(|t| cloned.contains(&t.var_id)))
                });
                if def_touches || ite_touches || read_touches {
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

    pub fn set_uniformity(&mut self, id: u32, uniformity: VarUniformity) {
        if let Some(v) = self.vars.get_mut(id as usize) {
            v.uniformity = uniformity;
        }
    }

    pub fn tighten_min(&mut self, id: u32, lo: i64) {
        if let Some(v) = self.vars.get_mut(id as usize) {
            v.min_val = Some(match v.min_val {
                Some(cur) => cur.max(lo),
                None => lo,
            });
        }
    }

    pub fn tighten_max(&mut self, id: u32, hi: i64) {
        if let Some(v) = self.vars.get_mut(id as usize) {
            v.max_val = Some(match v.max_val {
                Some(cur) => cur.min(hi),
                None => hi,
            });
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

    /// Computes the sharpest uniformity level across all variables referenced by `e`.
    pub fn expr_uniformity(&self, e: &LinearExpr) -> VarUniformity {
        let mut u = VarUniformity::Grid;
        for t in &e.terms {
            let tu = self
                .get(t.var_id)
                .map(|v| v.uniformity)
                .unwrap_or_else(|| VarUniformity::from_scope(t.scope));
            if tu > u {
                u = tu;
            }
        }
        u
    }

    /// Conservatively computes a static lower bound for affine expression `e`, if every term is bounded.
    pub fn expr_min_val(&self, e: &LinearExpr) -> Option<i64> {
        let mut bounds = Vec::with_capacity(e.terms.len());
        for t in &e.terms {
            let info = self.get(t.var_id)?;
            bounds.push(VarPartialBound {
                var_id: t.var_id,
                scope: t.scope,
                lo: info.min_val,
                hi: info.max_val,
            });
        }
        verikernel_core::linear::expr_partial_bound(e, &bounds, false)
    }

    /// Conservatively computes a static upper bound for affine expression `e`, if every term is bounded.
    pub fn expr_max_val(&self, e: &LinearExpr) -> Option<i64> {
        let mut bounds = Vec::with_capacity(e.terms.len());
        for t in &e.terms {
            let info = self.get(t.var_id)?;
            bounds.push(VarPartialBound {
                var_id: t.var_id,
                scope: t.scope,
                lo: info.min_val,
                hi: info.max_val,
            });
        }
        verikernel_core::linear::expr_partial_bound(e, &bounds, true)
    }

    /// Conservatively computes static `(min, max)` bounds for affine expression `e`.
    pub fn expr_bounds(&self, e: &LinearExpr) -> Option<(i64, i64)> {
        let mut bounds = Vec::with_capacity(e.terms.len());
        for t in &e.terms {
            let info = self.get(t.var_id)?;
            bounds.push(VarIntervalBound {
                var_id: t.var_id,
                scope: t.scope,
                lo: info.min_val?,
                hi: info.max_val?,
            });
        }
        verikernel_core::linear::expr_interval_bounds(e, &bounds)
    }

    /// Conservatively checks whether `e` is provably divisible by `modulus > 0`.
    pub fn expr_is_multiple_of(&self, e: &LinearExpr, modulus: i64) -> bool {
        if modulus <= 0 {
            return false;
        }
        if e.constant.rem_euclid(modulus) != 0 {
            return false;
        }
        for t in &e.terms {
            let v_mult = self
                .get(t.var_id)
                .and_then(|v| v.multiple_of)
                .unwrap_or(1)
                .max(1);
            let eff = i128::from(t.coeff).saturating_mul(i128::from(v_mult));
            if eff.rem_euclid(i128::from(modulus)) != 0 {
                return false;
            }
        }
        true
    }

    /// Conservatively checks whether `e` is provably non-negative (`e >= 0`) from static
    /// variable bounds (guards unsigned 32-bit widening & comparison soundness).
    pub fn expr_is_provably_nonneg(&self, e: &LinearExpr) -> bool {
        self.expr_min_val(e).is_some_and(|m| m >= 0)
    }

    /// Returns static `(min, max)` bounds for a simple single variable `var == expr` if bounded.
    pub fn var_bounds(&self, var_id: u32) -> Option<(i64, i64)> {
        let info = self.get(var_id)?;
        Some((info.min_val?, info.max_val?))
    }

    /// Recursively expands flattened coupled loop-IV variables (`loop_iv*`) whose term coefficient
    /// is not yet divisible by `row_stride_bytes` while their affine `linear_def` carries a
    /// `loop_trip*` step divisible by `row_stride_bytes` (leaving row-index IVs like `64 * loop_iv`
    /// and launch/thread coordinates untouched so loop-IV bindings stay exact).
    pub fn expand_flattened_loop_ivs(
        &self,
        expr: &LinearExpr,
        row_stride_bytes: i64,
    ) -> LinearExpr {
        if row_stride_bytes <= 1 {
            return expr.duplicate();
        }
        let mut cur = expr.duplicate();
        for _ in 0..4 {
            let mut changed = false;
            let mut next = expr_const(cur.constant);
            for t in &cur.terms {
                let should_expand = if t.coeff.rem_euclid(row_stride_bytes) != 0
                    && let Some(info) = self.get(t.var_id)
                    && info.kind == VarKind::LoopIv
                    && info.ite_def.is_none()
                    && let Some(def) = &info.linear_def
                {
                    def.terms.iter().any(|dt| {
                        self.get(dt.var_id)
                            .is_some_and(|di| di.kind == VarKind::LoopTrip)
                            && t.coeff
                                .checked_mul(dt.coeff)
                                .is_some_and(|p| p.rem_euclid(row_stride_bytes) == 0)
                    })
                } else {
                    false
                };
                if should_expand
                    && let Some(def) = self.get(t.var_id).and_then(|i| i.linear_def.as_ref())
                {
                    next = expr_add(&next, &expr_scale(def, t.coeff));
                    changed = true;
                } else {
                    next = expr_add(
                        &next,
                        &LinearExpr {
                            terms: vec![LinearTerm {
                                coeff: t.coeff,
                                var_id: t.var_id,
                                scope: t.scope,
                            }],
                            constant: 0,
                        },
                    );
                }
            }
            cur = next;
            if !changed {
                break;
            }
        }
        cur
    }

    /// Constructs exact Euclidean quotient and remainder `(q, r)` satisfying
    /// `dividend == divisor * q + r` with `0 <= r < divisor` for non-negative `dividend` and
    /// positive `divisor`.
    pub fn div_mod_const(
        &mut self,
        dividend: &LinearExpr,
        divisor: i64,
    ) -> Option<(LinearExpr, LinearExpr)> {
        if divisor <= 0 || !self.expr_is_provably_nonneg(dividend) {
            return None;
        }
        self.div_mod_const_inner(dividend, divisor, true)
    }

    /// Constructs exact Euclidean division `dividend = divisor * q + r` (`0 <= r < divisor`)
    /// when `dividend >= 0` is guaranteed by an enclosing path guard rather than global bounds.
    /// Does not assert `q >= 0` globally when `dividend` may be negative outside the guard.
    pub fn div_mod_const_guarded(
        &mut self,
        dividend: &LinearExpr,
        divisor: i64,
    ) -> Option<(LinearExpr, LinearExpr)> {
        if divisor <= 0 {
            return None;
        }
        let nonneg_global = self.expr_is_provably_nonneg(dividend);
        self.div_mod_const_inner(dividend, divisor, nonneg_global)
    }

    fn div_mod_const_inner(
        &mut self,
        dividend: &LinearExpr,
        divisor: i64,
        nonneg_global: bool,
    ) -> Option<(LinearExpr, LinearExpr)> {
        if divisor == 1 {
            return Some((dividend.duplicate(), expr_const(0)));
        }
        if let Some(c) = expr_as_const(dividend) {
            return Some((
                expr_const(c.div_euclid(divisor)),
                expr_const(c.rem_euclid(divisor)),
            ));
        }
        if let Some(q) = expr_div_exact(dividend, divisor) {
            return Some((q, expr_const(0)));
        }
        let uniformity = self.expr_uniformity(dividend);
        let scope = uniformity.var_scope();
        for (cached_e, cached_d, q_id, r_id) in &self.div_mod_cache {
            if *cached_d == divisor && cached_e == dividend {
                return Some((expr_var(*q_id, scope), expr_var(*r_id, scope)));
            }
        }
        let q_min = self
            .expr_min_val(dividend)
            .map(|m| m.div_euclid(divisor))
            .or(if nonneg_global { Some(0) } else { None });
        let q_max = self.expr_max_val(dividend).map(|m| m.div_euclid(divisor));
        let q_id = self.fresh("div_q", uniformity, q_min, q_max, None);
        let r_id = self.fresh("div_r", uniformity, Some(0), Some(divisor - 1), None);
        let q_expr = expr_var(q_id, scope);
        let r_expr = expr_var(r_id, scope);
        let rhs = expr_add_checked(&expr_scale_checked(&q_expr, divisor)?, &r_expr)?;
        self.add_equality(dividend.duplicate(), rhs);
        self.div_mod_cache
            .push((dividend.duplicate(), divisor, q_id, r_id));
        Some((q_expr, r_expr))
    }

    /// If `expr` is a single unit `div_q` variable from `div_mod_cache`, returns its `dividend`.
    pub fn dividend_of_div_q(&self, expr: &LinearExpr) -> Option<&LinearExpr> {
        if expr.constant == 0 && expr.terms.len() == 1 && expr.terms[0].coeff == 1 {
            let vid = expr.terms[0].var_id;
            for (dividend, _, q_id, _) in &self.div_mod_cache {
                if *q_id == vid {
                    return Some(dividend);
                }
            }
        }
        None
    }

    /// Constructs exact ceiling division `ceil(dividend / divisor)` in pure `QF_LIA`
    /// (`divisor * (q - 1) < dividend <= divisor * q`) by reusing `div_mod_const(dividend + divisor - 1, divisor)`.
    pub fn ceil_div_const(&mut self, dividend: &LinearExpr, divisor: i64) -> Option<LinearExpr> {
        if divisor <= 0 || !self.expr_is_provably_nonneg(dividend) {
            return None;
        }
        if divisor == 1 {
            return Some(dividend.duplicate());
        }
        if let Some(c) = expr_as_const(dividend) {
            return Some(expr_const(
                (c.checked_add(divisor - 1)?).div_euclid(divisor),
            ));
        }
        if let Some(q) = expr_div_exact(dividend, divisor) {
            return Some(q);
        }
        let shifted = expr_add_checked(dividend, &expr_const(divisor - 1))?;
        let (q, _) = self.div_mod_const(&shifted, divisor)?;
        Some(q)
    }

    /// Returns `true` iff `var_id` is either coarser than `min_uniformity`, a launch coordinate,
    /// or uniquely functionally determined by such variables via `linear_def`, `ite_def`, or
    /// Euclidean `div_mod_cache` equations (so cross-thread existential quantification is exact).
    pub fn is_var_coord_derived(&self, var_id: u32, min_uniformity: VarUniformity) -> bool {
        let mut visiting = BTreeSet::new();
        self.is_var_coord_derived_inner(var_id, min_uniformity, &mut visiting)
    }

    fn is_var_coord_derived_inner(
        &self,
        var_id: u32,
        min_uniformity: VarUniformity,
        visiting: &mut BTreeSet<u32>,
    ) -> bool {
        let Some(info) = self.get(var_id) else {
            return false;
        };
        if info.uniformity < min_uniformity || info.is_coord() {
            return true;
        }
        if !visiting.insert(var_id) {
            return false;
        }
        let derived = info.linear_def.as_ref().is_some_and(|def| {
            def.terms
                .iter()
                .all(|t| self.is_var_coord_derived_inner(t.var_id, min_uniformity, visiting))
        }) || info.ite_def.as_ref().is_some_and(|(cmp, te, fe)| {
            cmp.lhs
                .terms
                .iter()
                .chain(cmp.rhs.terms.iter())
                .chain(te.terms.iter())
                .chain(fe.terms.iter())
                .all(|t| self.is_var_coord_derived_inner(t.var_id, min_uniformity, visiting))
        }) || self.div_mod_cache.iter().any(|(dividend, _, q_id, r_id)| {
            (*q_id == var_id || *r_id == var_id)
                && dividend
                    .terms
                    .iter()
                    .all(|t| self.is_var_coord_derived_inner(t.var_id, min_uniformity, visiting))
        });
        visiting.remove(&var_id);
        derived
    }
}

/// Flips the direction of a comparison operator (`a < b` <-> `b > a`).
pub fn flip_cmp_op(op: CmpOp) -> CmpOp {
    match op {
        CmpOp::Eq => CmpOp::Eq,
        CmpOp::Ne => CmpOp::Ne,
        CmpOp::Lt => CmpOp::Gt,
        CmpOp::Le => CmpOp::Ge,
        CmpOp::Gt => CmpOp::Lt,
        CmpOp::Ge => CmpOp::Le,
    }
}

/// Filters a bounded non-negative integer domain `[lo, hi]` (`hi - lo <= max_span`) against
/// single-variable constant comparisons `(op, rhs_const)`.
pub fn filter_finite_domain_values(
    lo: i64,
    hi: i64,
    max_span: i64,
    constraints: &[(CmpOp, i64)],
) -> Option<Vec<i64>> {
    if lo < 0 || hi < lo || hi - lo > max_span {
        return None;
    }
    Some(
        (lo..=hi)
            .filter(|&cand| {
                constraints.iter().all(|&(op, c_val)| match op {
                    CmpOp::Eq => cand == c_val,
                    CmpOp::Ne => cand != c_val,
                    CmpOp::Lt => cand < c_val,
                    CmpOp::Le => cand <= c_val,
                    CmpOp::Gt => cand > c_val,
                    CmpOp::Ge => cand >= c_val,
                })
            })
            .collect(),
    )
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

/// Stride factor between consecutive coordinates in a Horner N-D index chain.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NdStride {
    Const(i64),
    Var(u32),
}

/// Symbolic value tracked for a PTX register during lowering.
#[derive(Debug)]
pub enum SymVal {
    /// Affine integer expression carrying address-width taint (`U32Offset` vs `U64Offset`).
    Linear { expr: LinearExpr, width: AddrWidth },
    /// 32->64-bit widened affine expression whose 32-bit input already passed `CoreInst::Int32Check`:
    /// promotes to `U64Offset` inside 64-bit stride/shift arithmetic while retaining `width` on direct
    /// pointer addition.
    WidenedLinear { expr: LinearExpr, width: AddrWidth },
    /// Bilinear index `row * stride_var + col` preserved in split-domain form for 2D bounds.
    RowCol {
        row: LinearExpr,
        stride_var: u32,
        col: LinearExpr,
        scale_bytes: i64,
        addr_width: AddrWidth,
    },
    /// Horner N-D index chain `(((c_0 * S_0 + c_1) * S_1 + ...) * scale_bytes)` (`rank >= 3`).
    NdIndex {
        coords: Vec<LinearExpr>,
        strides: Vec<NdStride>,
        scale_bytes: i64,
        addr_width: AddrWidth,
    },
    /// Global buffer pointer with offset expression, optional 2D `(row, col)` and N-D coordinates,
    /// and optional multi-GPU symmetric rank-slice / multicast / cross-rank metadata.
    GlobalPtr {
        buf_id: u32,
        byte_offset: Option<LinearExpr>,
        row_col: Option<(LinearExpr, LinearExpr)>,
        nd_coords: Option<Vec<LinearExpr>>,
        addr_width: AddrWidth,
        slot_expr: Option<LinearExpr>,
        rank_coord: Option<LinearExpr>,
        is_multicast: bool,
        is_cross_rank: bool,
    },
    /// Read-only `u64[W]` peer base-pointer table (`BufferKind::Peer`) addressing `[0..W, ...]`
    /// slices of `target_buf_id`.
    PeerTablePtr {
        target_buf_id: u32,
        byte_offset: LinearExpr,
    },
    /// Pointer to a sync channel's per-CTA monotonic step-epoch array `u32[max_ctas]`.
    SyncEpochPtr {
        channel_id: u32,
        byte_offset: LinearExpr,
    },
    /// Pointer to a `PeerMailbox` sync channel's `u64[W]` peer flag-table array.
    SyncMailboxPeerTablePtr {
        channel_id: u32,
        byte_offset: LinearExpr,
    },
    /// Resolved remote peer mailbox buffer pointer for peer rank `peer_rank`.
    SyncMailboxPeerPtr {
        channel_id: u32,
        peer_rank: LinearExpr,
        byte_offset: LinearExpr,
    },
    /// Pointer to a `PeerMailbox` sync channel's local `u32[max_ctas * W]` mailbox array.
    SyncMailboxLocalPtr {
        channel_id: u32,
        byte_offset: LinearExpr,
    },
    /// Pointer to a `MulticastCounter` sync channel's multicast or local `u32[max_ctas]` counter.
    SyncMulticastCounterPtr {
        channel_id: u32,
        byte_offset: LinearExpr,
        is_multicast: bool,
    },
    /// Monotonic step-epoch value `(epoch[cta_coord] + delta) * factor` loaded from `SyncEpochPtr`.
    EpochVal {
        channel_id: u32,
        cta_coord: LinearExpr,
        delta: u32,
        factor: u32,
    },
    /// Shared-memory pointer inside region `region_id` with verified swizzle provenance
    /// and optional cluster target rank from `mapa.shared::cluster`.
    SharedPtr {
        region_id: u32,
        byte_offset: LinearExpr,
        swizzle: Option<InferredSwizzle>,
        target_rank: Option<LinearExpr>,
    },
    /// Intermediate XOR swizzle offset `row & mask` (or `(row & mask) << 4`) awaiting `xor.b32`
    /// with a `SharedPtr`, optionally retaining its exact affine value when `row >= 0`.
    XorSwizzleTerm {
        row: LinearExpr,
        mask: i64,
        linear_val: Option<LinearExpr>,
    },
    /// Value loaded from memory, preserving its load-coordinate provenance (for MMA scale checks)
    /// and optional fresh symbolic variable (for scalar integer guards like `slot != 0`).
    LoadedVal {
        scope: VarScope,
        coord: Option<LinearExpr>,
        sym_var: Option<u32>,
    },
    /// 64-bit Hopper GMMA shared-memory matrix descriptor (`(addr >> 4) | (lbo << 16) | (sbo << 32) | (layout << 62)`).
    GmmaDesc {
        region_id: u32,
        byte_offset: LinearExpr,
        lbo_bytes: u32,
        sbo_bytes: u32,
        swizzle: SwizzleKind,
        encoded_const: u64,
    },
    /// Host-encoded `CUtensorMap` descriptor handle bound to `LaunchBinding.tensor_maps[map_name]`.
    /// `is_generic` is `false` for a raw `.param` address and becomes `true` after `cvta.param.u64`.
    TensorMapDesc {
        map_id: u32,
        map_name: String,
        is_generic: bool,
    },
    /// Intermediate Granlund-Montgomery `mul.hi.{u32,s32}(base, magic)` awaiting certified `shr`.
    MulHiMagic {
        base: LinearExpr,
        magic: u64,
        signed: bool,
    },
    /// L2 `evict_first` cache policy handle returned by `createpolicy.fractional.L2::evict_first`.
    CachePolicyEvictFirst,
    /// Loop-carried `0/1` toggle bit (`var_id` in `{0, 1}`, optionally flipped to `1 - var_id`).
    ParityToggle { var_id: u32, flipped: bool },
    /// Bitwise OR of two provably non-negative affine expressions (`lhs | rhs == 0 <=> lhs == 0 && rhs == 0`).
    NonNegBitOr {
        lhs: LinearExpr,
        rhs: LinearExpr,
        scope: VarScope,
    },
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
            Self::WidenedLinear { expr, width } => Self::WidenedLinear {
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
            Self::NdIndex {
                coords,
                strides,
                scale_bytes,
                addr_width,
            } => Self::NdIndex {
                coords: coords.iter().map(LinearExpr::duplicate).collect(),
                strides: strides.clone(),
                scale_bytes: *scale_bytes,
                addr_width: *addr_width,
            },
            Self::GlobalPtr {
                buf_id,
                byte_offset,
                row_col,
                nd_coords,
                addr_width,
                slot_expr,
                rank_coord,
                is_multicast,
                is_cross_rank,
            } => Self::GlobalPtr {
                buf_id: *buf_id,
                byte_offset: byte_offset.as_ref().map(LinearExpr::duplicate),
                row_col: row_col
                    .as_ref()
                    .map(|(r, c)| (r.duplicate(), c.duplicate())),
                nd_coords: nd_coords
                    .as_ref()
                    .map(|cs| cs.iter().map(LinearExpr::duplicate).collect()),
                addr_width: *addr_width,
                slot_expr: slot_expr.as_ref().map(LinearExpr::duplicate),
                rank_coord: rank_coord.as_ref().map(LinearExpr::duplicate),
                is_multicast: *is_multicast,
                is_cross_rank: *is_cross_rank,
            },
            Self::PeerTablePtr {
                target_buf_id,
                byte_offset,
            } => Self::PeerTablePtr {
                target_buf_id: *target_buf_id,
                byte_offset: byte_offset.duplicate(),
            },
            Self::SyncEpochPtr {
                channel_id,
                byte_offset,
            } => Self::SyncEpochPtr {
                channel_id: *channel_id,
                byte_offset: byte_offset.duplicate(),
            },
            Self::SyncMailboxPeerTablePtr {
                channel_id,
                byte_offset,
            } => Self::SyncMailboxPeerTablePtr {
                channel_id: *channel_id,
                byte_offset: byte_offset.duplicate(),
            },
            Self::SyncMailboxPeerPtr {
                channel_id,
                peer_rank,
                byte_offset,
            } => Self::SyncMailboxPeerPtr {
                channel_id: *channel_id,
                peer_rank: peer_rank.duplicate(),
                byte_offset: byte_offset.duplicate(),
            },
            Self::SyncMailboxLocalPtr {
                channel_id,
                byte_offset,
            } => Self::SyncMailboxLocalPtr {
                channel_id: *channel_id,
                byte_offset: byte_offset.duplicate(),
            },
            Self::SyncMulticastCounterPtr {
                channel_id,
                byte_offset,
                is_multicast,
            } => Self::SyncMulticastCounterPtr {
                channel_id: *channel_id,
                byte_offset: byte_offset.duplicate(),
                is_multicast: *is_multicast,
            },
            Self::EpochVal {
                channel_id,
                cta_coord,
                delta,
                factor,
            } => Self::EpochVal {
                channel_id: *channel_id,
                cta_coord: cta_coord.duplicate(),
                delta: *delta,
                factor: *factor,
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
            Self::XorSwizzleTerm {
                row,
                mask,
                linear_val,
            } => Self::XorSwizzleTerm {
                row: row.duplicate(),
                mask: *mask,
                linear_val: linear_val.as_ref().map(LinearExpr::duplicate),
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
            Self::GmmaDesc {
                region_id,
                byte_offset,
                lbo_bytes,
                sbo_bytes,
                swizzle,
                encoded_const,
            } => Self::GmmaDesc {
                region_id: *region_id,
                byte_offset: byte_offset.duplicate(),
                lbo_bytes: *lbo_bytes,
                sbo_bytes: *sbo_bytes,
                swizzle: *swizzle,
                encoded_const: *encoded_const,
            },
            Self::TensorMapDesc {
                map_id,
                map_name,
                is_generic,
            } => Self::TensorMapDesc {
                map_id: *map_id,
                map_name: map_name.clone(),
                is_generic: *is_generic,
            },
            Self::MulHiMagic {
                base,
                magic,
                signed,
            } => Self::MulHiMagic {
                base: base.duplicate(),
                magic: *magic,
                signed: *signed,
            },
            Self::CachePolicyEvictFirst => Self::CachePolicyEvictFirst,
            Self::ParityToggle { var_id, flipped } => Self::ParityToggle {
                var_id: *var_id,
                flipped: *flipped,
            },
            Self::NonNegBitOr { lhs, rhs, scope } => Self::NonNegBitOr {
                lhs: lhs.duplicate(),
                rhs: rhs.duplicate(),
                scope: *scope,
            },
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

    pub fn scope(&self) -> VarScope {
        match self {
            Self::Const(_) => VarScope::WorldUniform,
            Self::Cmp(c) => combine_scopes(expr_scope(&c.lhs), expr_scope(&c.rhs)),
            Self::And(a, b) | Self::Or(a, b) => combine_scopes(a.scope(), b.scope()),
            Self::Opaque { scope } => *scope,
        }
    }

    pub fn is_cta_uniform(&self) -> bool {
        matches!(self.scope(), VarScope::WorldUniform | VarScope::CtaUniform)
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
    let input = LinearExpr {
        terms: terms_in.to_vec(),
        constant,
    };
    verikernel_core::linear::expr_normalize(&input).unwrap_or_else(|| expr_const(constant))
}

pub fn expr_add_checked(a: &LinearExpr, b: &LinearExpr) -> Option<LinearExpr> {
    verikernel_core::linear::expr_add_checked(a, b)
}

pub fn expr_sub_checked(a: &LinearExpr, b: &LinearExpr) -> Option<LinearExpr> {
    verikernel_core::linear::expr_sub_checked(a, b)
}

pub fn expr_scale_checked(a: &LinearExpr, factor: i64) -> Option<LinearExpr> {
    verikernel_core::linear::expr_scale_checked(a, factor)
}

pub fn expr_add(a: &LinearExpr, b: &LinearExpr) -> LinearExpr {
    expr_add_checked(a, b).unwrap_or_else(|| expr_const(a.constant.saturating_add(b.constant)))
}

pub fn expr_sub(a: &LinearExpr, b: &LinearExpr) -> LinearExpr {
    expr_sub_checked(a, b).unwrap_or_else(|| expr_const(a.constant.saturating_sub(b.constant)))
}

pub fn expr_scale(a: &LinearExpr, factor: i64) -> LinearExpr {
    expr_scale_checked(a, factor).unwrap_or_else(|| expr_const(a.constant.saturating_mul(factor)))
}

pub fn expr_div_exact(a: &LinearExpr, divisor: i64) -> Option<LinearExpr> {
    if divisor <= 0 {
        return None;
    }
    verikernel_core::linear::expr_div_exact_checked(a, divisor)
}

pub fn expr_subst_var(e: &LinearExpr, var_id: u32, repl: &LinearExpr) -> LinearExpr {
    let mut acc = expr_const(e.constant);
    for t in &e.terms {
        if t.var_id == var_id {
            let scaled = expr_scale(repl, t.coeff);
            acc = expr_add(&acc, &scaled);
        } else {
            let single = LinearExpr {
                terms: vec![*t],
                constant: 0,
            };
            acc = expr_add(&acc, &single);
        }
    }
    acc
}

fn var_scope_rank(s: VarScope) -> u8 {
    match s {
        VarScope::WorldUniform => 0,
        VarScope::CtaUniform => 1,
        VarScope::WarpgroupUniform => 2,
        VarScope::WarpUniform => 3,
        VarScope::ThreadLocal => 4,
    }
}

pub fn expr_scope(e: &LinearExpr) -> VarScope {
    let mut acc = VarScope::WorldUniform;
    for t in &e.terms {
        acc = combine_scopes(acc, t.scope);
    }
    acc
}

pub fn combine_scopes(a: VarScope, b: VarScope) -> VarScope {
    if var_scope_rank(a) >= var_scope_rank(b) {
        a
    } else {
        b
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
        SymVal::Linear { expr, .. } | SymVal::WidenedLinear { expr, .. } => expr_scope(expr),
        SymVal::RowCol { row, col, .. } => combine_scopes(expr_scope(row), expr_scope(col)),
        SymVal::NdIndex { coords, .. } => coords.iter().fold(VarScope::WorldUniform, |acc, c| {
            combine_scopes(acc, expr_scope(c))
        }),
        SymVal::GlobalPtr {
            byte_offset,
            row_col,
            nd_coords,
            slot_expr,
            rank_coord,
            ..
        } => {
            let mut s = byte_offset
                .as_ref()
                .map(expr_scope)
                .unwrap_or(VarScope::WorldUniform);
            if let Some(rc) = rank_coord {
                s = combine_scopes(s, expr_scope(rc));
            }
            if let Some((r, c)) = row_col {
                s = combine_scopes(s, combine_scopes(expr_scope(r), expr_scope(c)));
            }
            if let Some(cs) = nd_coords {
                for c in cs {
                    s = combine_scopes(s, expr_scope(c));
                }
            }
            if byte_offset.is_none() && row_col.is_none() && nd_coords.is_none() {
                s = VarScope::ThreadLocal;
            }
            if let Some(se) = slot_expr {
                s = combine_scopes(s, expr_scope(se));
            }
            s
        }
        SymVal::PeerTablePtr { byte_offset, .. }
        | SymVal::SyncEpochPtr { byte_offset, .. }
        | SymVal::SyncMailboxPeerTablePtr { byte_offset, .. }
        | SymVal::SyncMailboxLocalPtr { byte_offset, .. }
        | SymVal::SyncMulticastCounterPtr { byte_offset, .. } => expr_scope(byte_offset),
        SymVal::SyncMailboxPeerPtr {
            peer_rank,
            byte_offset,
            ..
        } => combine_scopes(expr_scope(peer_rank), expr_scope(byte_offset)),
        SymVal::EpochVal { cta_coord, .. } => expr_scope(cta_coord),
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
        SymVal::MulHiMagic { base, .. } => expr_scope(base),
        SymVal::LoadedVal { scope, .. }
        | SymVal::NonNegBitOr { scope, .. }
        | SymVal::Opaque { scope } => *scope,
        SymVal::GmmaDesc { byte_offset, .. } => expr_scope(byte_offset),
        SymVal::TensorMapDesc { .. }
        | SymVal::CachePolicyEvictFirst
        | SymVal::ParityToggle { .. } => VarScope::WorldUniform,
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
        )
        | (
            SymVal::WidenedLinear {
                expr: ea,
                width: wa,
            },
            SymVal::WidenedLinear {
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
            SymVal::NdIndex {
                coords: c1,
                strides: s1,
                scale_bytes: sc1,
                addr_width: w1,
            },
            SymVal::NdIndex {
                coords: c2,
                strides: s2,
                scale_bytes: sc2,
                addr_width: w2,
            },
        ) => c1 == c2 && s1 == s2 && sc1 == sc2 && w1 == w2,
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
                nd_coords: nc1,
                addr_width: w1,
                slot_expr: sl1,
                rank_coord: rk1,
                is_multicast: mc1,
                is_cross_rank: cr1,
            },
            SymVal::GlobalPtr {
                buf_id: b2,
                byte_offset: o2,
                row_col: rc2,
                nd_coords: nc2,
                addr_width: w2,
                slot_expr: sl2,
                rank_coord: rk2,
                is_multicast: mc2,
                is_cross_rank: cr2,
            },
        ) => {
            b1 == b2
                && o1 == o2
                && rc1 == rc2
                && nc1 == nc2
                && w1 == w2
                && sl1 == sl2
                && rk1 == rk2
                && mc1 == mc2
                && cr1 == cr2
        }
        (
            SymVal::PeerTablePtr {
                target_buf_id: b1,
                byte_offset: o1,
            },
            SymVal::PeerTablePtr {
                target_buf_id: b2,
                byte_offset: o2,
            },
        ) => b1 == b2 && o1 == o2,
        (
            SymVal::SyncEpochPtr {
                channel_id: c1,
                byte_offset: o1,
            },
            SymVal::SyncEpochPtr {
                channel_id: c2,
                byte_offset: o2,
            },
        )
        | (
            SymVal::SyncMailboxPeerTablePtr {
                channel_id: c1,
                byte_offset: o1,
            },
            SymVal::SyncMailboxPeerTablePtr {
                channel_id: c2,
                byte_offset: o2,
            },
        )
        | (
            SymVal::SyncMailboxLocalPtr {
                channel_id: c1,
                byte_offset: o1,
            },
            SymVal::SyncMailboxLocalPtr {
                channel_id: c2,
                byte_offset: o2,
            },
        ) => c1 == c2 && o1 == o2,
        (
            SymVal::SyncMailboxPeerPtr {
                channel_id: c1,
                peer_rank: p1,
                byte_offset: o1,
            },
            SymVal::SyncMailboxPeerPtr {
                channel_id: c2,
                peer_rank: p2,
                byte_offset: o2,
            },
        ) => c1 == c2 && p1 == p2 && o1 == o2,
        (
            SymVal::SyncMulticastCounterPtr {
                channel_id: c1,
                byte_offset: o1,
                is_multicast: m1,
            },
            SymVal::SyncMulticastCounterPtr {
                channel_id: c2,
                byte_offset: o2,
                is_multicast: m2,
            },
        ) => c1 == c2 && o1 == o2 && m1 == m2,
        (
            SymVal::EpochVal {
                channel_id: c1,
                cta_coord: ct1,
                delta: d1,
                factor: f1,
            },
            SymVal::EpochVal {
                channel_id: c2,
                cta_coord: ct2,
                delta: d2,
                factor: f2,
            },
        ) => c1 == c2 && ct1 == ct2 && d1 == d2 && f1 == f2,
        (
            SymVal::XorSwizzleTerm {
                row: r1,
                mask: m1,
                linear_val: l1,
            },
            SymVal::XorSwizzleTerm {
                row: r2,
                mask: m2,
                linear_val: l2,
            },
        ) => r1 == r2 && m1 == m2 && l1 == l2,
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
        (
            SymVal::TensorMapDesc {
                map_id: m1,
                map_name: n1,
                is_generic: g1,
            },
            SymVal::TensorMapDesc {
                map_id: m2,
                map_name: n2,
                is_generic: g2,
            },
        ) => m1 == m2 && n1 == n2 && g1 == g2,
        (
            SymVal::MulHiMagic {
                base: b1,
                magic: m1,
                signed: s1,
            },
            SymVal::MulHiMagic {
                base: b2,
                magic: m2,
                signed: s2,
            },
        ) => b1 == b2 && m1 == m2 && s1 == s2,
        (SymVal::CachePolicyEvictFirst, SymVal::CachePolicyEvictFirst) => true,
        (
            SymVal::ParityToggle {
                var_id: v1,
                flipped: f1,
            },
            SymVal::ParityToggle {
                var_id: v2,
                flipped: f2,
            },
        ) => v1 == v2 && f1 == f2,
        (
            SymVal::GmmaDesc {
                region_id: r1,
                byte_offset: o1,
                lbo_bytes: l1,
                sbo_bytes: s1,
                swizzle: sw1,
                encoded_const: c1,
            },
            SymVal::GmmaDesc {
                region_id: r2,
                byte_offset: o2,
                lbo_bytes: l2,
                sbo_bytes: s2,
                swizzle: sw2,
                encoded_const: c2,
            },
        ) => r1 == r2 && o1 == o2 && l1 == l2 && s1 == s2 && sw1 == sw2 && c1 == c2,
        (
            SymVal::NonNegBitOr {
                lhs: l1,
                rhs: r1,
                scope: s1,
            },
            SymVal::NonNegBitOr {
                lhs: l2,
                rhs: r2,
                scope: s2,
            },
        ) => l1 == l2 && r1 == r2 && s1 == s2,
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

fn intern_branch_ite_linear(
    cmp: &LinearCmp,
    ea: &LinearExpr,
    eb: &LinearExpr,
    var_table: &mut VarTable,
) -> LinearExpr {
    if ea == eb {
        return ea.duplicate();
    }
    let min_v = match (var_table.expr_min_val(ea), var_table.expr_min_val(eb)) {
        (Some(x), Some(y)) => Some(x.min(y)),
        _ => None,
    };
    let max_v = match (var_table.expr_max_val(ea), var_table.expr_max_val(eb)) {
        (Some(x), Some(y)) => Some(x.max(y)),
        _ => None,
    };
    let uniformity = var_table
        .expr_uniformity(&cmp.lhs)
        .max(var_table.expr_uniformity(&cmp.rhs))
        .max(var_table.expr_uniformity(ea))
        .max(var_table.expr_uniformity(eb));
    let scope = uniformity.var_scope();
    let vid = var_table.intern_ite(
        "phi_ite",
        uniformity,
        min_v,
        max_v,
        cmp.duplicate(),
        ea.duplicate(),
        eb.duplicate(),
    );
    expr_var(vid, scope)
}

/// Joins two branch environments using exact `(ite cmp then_e else_e)` variables when `cond` is a
/// known [`LinearCmp`], falling back conservatively to [`SymVal::Opaque`] otherwise.
pub fn join_sym_envs_with_cond(
    base: &SymEnv,
    a: &SymEnv,
    b: &SymEnv,
    cond: Option<&LinearCmp>,
    var_table: &mut VarTable,
) -> SymEnv {
    let mut regs = BTreeMap::new();
    for (k, va) in &a.regs {
        if let Some(vb) = b.regs.get(k) {
            if same_sym_val(va, vb) {
                regs.insert(k.clone(), va.clone());
            } else if let Some(cmp) = cond {
                match (va, vb) {
                    (
                        SymVal::Linear {
                            expr: ea,
                            width: wa,
                        }
                        | SymVal::WidenedLinear {
                            expr: ea,
                            width: wa,
                        },
                        SymVal::Linear {
                            expr: eb,
                            width: wb,
                        }
                        | SymVal::WidenedLinear {
                            expr: eb,
                            width: wb,
                        },
                    ) => {
                        let width = if *wa == AddrWidth::U64Offset && *wb == AddrWidth::U64Offset {
                            AddrWidth::U64Offset
                        } else {
                            AddrWidth::U32Offset
                        };
                        let joined = intern_branch_ite_linear(cmp, ea, eb, var_table);
                        regs.insert(
                            k.clone(),
                            SymVal::Linear {
                                expr: joined,
                                width,
                            },
                        );
                    }
                    (
                        SymVal::GlobalPtr {
                            buf_id: b1,
                            byte_offset: bo1,
                            row_col: rc1,
                            nd_coords: nc1,
                            addr_width: w1,
                            slot_expr: sl1,
                            rank_coord: rk1,
                            is_multicast: mc1,
                            is_cross_rank: cr1,
                        },
                        SymVal::GlobalPtr {
                            buf_id: b2,
                            byte_offset: bo2,
                            row_col: rc2,
                            nd_coords: nc2,
                            addr_width: w2,
                            slot_expr: sl2,
                            rank_coord: rk2,
                            is_multicast: mc2,
                            is_cross_rank: cr2,
                        },
                    ) if b1 == b2 && sl1 == sl2 && mc1 == mc2 => {
                        let byte_offset = match (bo1, bo2) {
                            (Some(o1), Some(o2)) => {
                                Some(intern_branch_ite_linear(cmp, o1, o2, var_table))
                            }
                            _ => None,
                        };
                        let row_col = match (rc1, rc2) {
                            (Some((r1, c1)), Some((r2, c2))) => Some((
                                intern_branch_ite_linear(cmp, r1, r2, var_table),
                                intern_branch_ite_linear(cmp, c1, c2, var_table),
                            )),
                            _ => None,
                        };
                        let nd_coords = match (nc1, nc2) {
                            (Some(v1), Some(v2)) if v1.len() == v2.len() => Some(
                                v1.iter()
                                    .zip(v2.iter())
                                    .map(|(x, y)| intern_branch_ite_linear(cmp, x, y, var_table))
                                    .collect(),
                            ),
                            _ => None,
                        };
                        let rank_coord = match (rk1, rk2) {
                            (Some(r1), Some(r2)) => {
                                Some(intern_branch_ite_linear(cmp, r1, r2, var_table))
                            }
                            (None, None) => None,
                            _ => None,
                        };
                        let rank_ok = rk1.is_some() == rk2.is_some();
                        let addr_width =
                            if *w1 == AddrWidth::U64Offset && *w2 == AddrWidth::U64Offset {
                                AddrWidth::U64Offset
                            } else {
                                AddrWidth::U32Offset
                            };
                        if rank_ok
                            && (byte_offset.is_some() || row_col.is_some() || nd_coords.is_some())
                        {
                            regs.insert(
                                k.clone(),
                                SymVal::GlobalPtr {
                                    buf_id: *b1,
                                    byte_offset,
                                    row_col,
                                    nd_coords,
                                    addr_width,
                                    slot_expr: sl1.as_ref().map(LinearExpr::duplicate),
                                    rank_coord,
                                    is_multicast: *mc1,
                                    is_cross_rank: *cr1 || *cr2,
                                },
                            );
                        } else {
                            regs.insert(
                                k.clone(),
                                SymVal::Opaque {
                                    scope: combine_scopes(sym_scope(va), sym_scope(vb)),
                                },
                            );
                        }
                    }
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
                    ) if r1 == r2 && sw1 == sw2 && tr1 == tr2 => {
                        let byte_offset = intern_branch_ite_linear(cmp, o1, o2, var_table);
                        regs.insert(
                            k.clone(),
                            SymVal::SharedPtr {
                                region_id: *r1,
                                byte_offset,
                                swizzle: sw1.clone(),
                                target_rank: tr1.as_ref().map(LinearExpr::duplicate),
                            },
                        );
                    }
                    _ => {
                        regs.insert(
                            k.clone(),
                            SymVal::Opaque {
                                scope: combine_scopes(sym_scope(va), sym_scope(vb)),
                            },
                        );
                    }
                }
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
            } else {
                preds.insert(
                    k.clone(),
                    PredVal::Opaque {
                        scope: combine_scopes(pa.scope(), pb.scope()),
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

/// Attempts to infer a verified linear intra-warp row stride `row_bytes` from an affine
/// shared-memory offset `stage_off + warp_off + row * row_bytes + col`.
///
/// Prefers the coefficient of `lane_bit0` / `laneid` (exact intra-warp row increment for
/// `ldmatrix`), then the largest intra-warp thread-local stride excluding `warpid` (so
/// CTA-uniform ring-stage strides and warp strides do not shadow the row stride), and
/// falls back to the largest multiple-of-16 coefficient across all terms.
pub fn infer_linear_smem_row_bytes(byte_offset: &LinearExpr, var_table: &VarTable) -> Option<u32> {
    let lane_bit0 = var_table.id_of("lane_bit0");
    let laneid = var_table.id_of("laneid");
    for t in &byte_offset.terms {
        if (lane_bit0 == Some(t.var_id) || laneid == Some(t.var_id))
            && t.coeff.abs() >= 16
            && t.coeff.abs() % 16 == 0
        {
            return u32::try_from(t.coeff.abs()).ok();
        }
    }
    let warpid = var_table.id_of("warpid");
    let mut lane_best: Option<i64> = None;
    for t in &byte_offset.terms {
        let abs_c = t.coeff.abs();
        if abs_c >= 16
            && abs_c % 16 == 0
            && warpid != Some(t.var_id)
            && var_table
                .get(t.var_id)
                .is_some_and(|v| v.uniformity == VarUniformity::Thread)
        {
            lane_best = Some(lane_best.map_or(abs_c, |b| b.max(abs_c)));
        }
    }
    if let Some(v) = lane_best {
        return u32::try_from(v).ok();
    }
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
/// - `base_const % 16 == 0` (so constant 16B-aligned sub-row column offsets stay within a 16B atom
///   while `region_align >= period` in `dataflow.rs` guarantees zero low-order base-address bits), AND
/// - `row_bytes % period == 0`.
pub fn verify_xor_swizzle(
    byte_offset: &LinearExpr,
    row: &LinearExpr,
    mask: i64,
    var_table: &VarTable,
) -> Option<InferredSwizzle> {
    let (kind, period) = match mask {
        1 => (SwizzleKind::Xor32B, 32i64),
        3 => (SwizzleKind::Xor64B, 64i64),
        7 => (SwizzleKind::Xor128B, 128i64),
        _ => return None,
    };
    if byte_offset.constant.rem_euclid(16) != 0 {
        return None;
    }
    let row_bytes = infer_linear_smem_row_bytes(byte_offset, var_table)?;
    if i64::from(row_bytes) % period != 0 {
        return None;
    }
    Some(InferredSwizzle {
        kind,
        row_bytes,
        row_expr: Some(row.duplicate()),
    })
}

/// Certifies via verified Granlund-Montgomery arithmetic that for all unsigned integers
/// `x in [0, max_dividend]`, `((x as u128 * magic as u128) >> (32 + shift)) == (x / divisor)`.
///
/// Supports both standard 32-bit `mul.hi.u32` + `shr` (`magic < 2^32`) and 33-bit add-shift
/// encodings (`magic = 2^32 + magic_low`).
pub fn verify_magic_div_u32(magic: u64, shift: u32, divisor: u64, max_dividend: u64) -> bool {
    verikernel_core::linear::verify_magic_div_u32(magic, shift, divisor, max_dividend)
}

/// Certifies via verified Granlund-Montgomery arithmetic that for all non-negative signed 32-bit
/// integers `x in [0, max_dividend]` (`max_dividend <= i32::MAX`) and positive 32-bit signed
/// multiplier `magic <= i32::MAX`, `((x * magic) >> (32 + shift)) == (x / divisor)`.
pub fn verify_magic_div_s32(magic: u64, shift: u32, divisor: u64, max_dividend: u64) -> bool {
    verikernel_core::linear::verify_magic_div_s32(magic, shift, divisor, max_dividend)
}

/// Folds a conjunction of bounded equality predicates (`a == ca && b == cb`, e.g.
/// `warpid == 0 && laneid == 0` or `tid.x == 0 && tid.y == 0`) into a single mathematically
/// equivalent `LinearCmp`: `a + (max_a + 1) * b == ca + (max_a + 1) * cb`.
pub fn fold_bounded_eq_conjunction(pred: &PredVal, vars: &VarTable) -> Option<LinearCmp> {
    let mut eqs: Vec<BoundedEqTerm> = Vec::new();
    if !collect_bounded_var_eqs(pred, vars, &mut eqs) || eqs.is_empty() {
        return None;
    }
    verikernel_core::linear::fold_bounded_eq_conjunction_core(&eqs)
}

fn collect_bounded_var_eqs(pred: &PredVal, vars: &VarTable, out: &mut Vec<BoundedEqTerm>) -> bool {
    match pred {
        PredVal::And(a, b) => {
            collect_bounded_var_eqs(a, vars, out) && collect_bounded_var_eqs(b, vars, out)
        }
        PredVal::Cmp(cmp) if matches!(cmp.op, CmpOp::Eq) => {
            if let Some((vid, scope, c, max_v)) = extract_var_eq_const(&cmp.lhs, &cmp.rhs, vars)
                .or_else(|| extract_var_eq_const(&cmp.rhs, &cmp.lhs, vars))
            {
                out.push(BoundedEqTerm {
                    var_id: vid,
                    scope,
                    target: c,
                    max_val: max_v,
                });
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
