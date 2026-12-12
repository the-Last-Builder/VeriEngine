//! Algebraic symbolic expression IR, affine index canonicalization, and comparison
//! normalization shared by all `verify::functional` submodules.

use crate::ptx::VarTable;
use crate::spec::BlockQuantFormat;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use verikernel_core::ir::{CmpOp, LinearCmp, LinearExpr};

pub(super) const LOG2_E: f32 = std::f32::consts::LOG2_E;

/// Canonical comparable affine key derived from `verikernel_core::ir::LinearExpr`.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct LinKey {
    pub(super) terms: Vec<(u32, i64)>,
    pub(super) constant: i64,
}

impl LinKey {
    pub(super) fn from_expr(e: &LinearExpr) -> Self {
        let mut by_var: BTreeMap<u32, i64> = BTreeMap::new();
        for t in &e.terms {
            *by_var.entry(t.var_id).or_insert(0) += t.coeff;
        }
        let terms = by_var.into_iter().filter(|&(_, c)| c != 0).collect();
        Self {
            terms,
            constant: e.constant,
        }
    }

    pub(super) fn as_const(&self) -> Option<i64> {
        self.terms.is_empty().then_some(self.constant)
    }

    pub(super) fn add_const(&self, delta: i64) -> Self {
        Self {
            terms: self.terms.clone(),
            constant: self.constant.saturating_add(delta),
        }
    }

    pub(super) fn sub(&self, other: &Self) -> Self {
        let mut by_var: BTreeMap<u32, i64> = BTreeMap::new();
        for &(v, c) in &self.terms {
            *by_var.entry(v).or_insert(0) += c;
        }
        for &(v, c) in &other.terms {
            *by_var.entry(v).or_insert(0) -= c;
        }
        Self {
            terms: by_var.into_iter().filter(|&(_, c)| c != 0).collect(),
            constant: self.constant.saturating_sub(other.constant),
        }
    }

    pub(super) fn subst_var(&self, var_id: u32, repl: &Self) -> Self {
        let mut by_var: BTreeMap<u32, i64> = BTreeMap::new();
        let mut constant = self.constant;
        for &(v, c) in &self.terms {
            if v == var_id {
                constant = constant.saturating_add(c.saturating_mul(repl.constant));
                for &(rv, rc) in &repl.terms {
                    *by_var.entry(rv).or_insert(0) += c.saturating_mul(rc);
                }
            } else {
                *by_var.entry(v).or_insert(0) += c;
            }
        }
        Self {
            terms: by_var.into_iter().filter(|&(_, c)| c != 0).collect(),
            constant,
        }
    }

    pub(super) fn const_val(c: i64) -> Self {
        Self {
            terms: Vec::new(),
            constant: c,
        }
    }

    pub(super) fn var(var_id: u32) -> Self {
        Self {
            terms: vec![(var_id, 1)],
            constant: 0,
        }
    }

    pub(super) fn scale(&self, factor: i64) -> Self {
        if factor == 0 {
            return Self::const_val(0);
        }
        Self {
            terms: self
                .terms
                .iter()
                .map(|&(v, c)| (v, c.saturating_mul(factor)))
                .collect(),
            constant: self.constant.saturating_mul(factor),
        }
    }

    pub(super) fn add(&self, other: &Self) -> Self {
        let mut by_var: BTreeMap<u32, i64> = BTreeMap::new();
        for &(v, c) in &self.terms {
            *by_var.entry(v).or_insert(0) += c;
        }
        for &(v, c) in &other.terms {
            *by_var.entry(v).or_insert(0) += c;
        }
        Self {
            terms: by_var.into_iter().filter(|&(_, c)| c != 0).collect(),
            constant: self.constant.saturating_add(other.constant),
        }
    }

    /// Expands `VarTable` `linear_def` relations (e.g. `tid.x -> 32*warpid + laneid`,
    /// `laneid -> 4*lane_group + 2*lane_bit1 + lane_bit0`) and collapses zero-range variables
    /// (`min_val == 0 && max_val == 0`) to a canonical atomic coordinate basis.
    pub(super) fn normalize_atomic(&self, vars: &VarTable) -> Self {
        let mut cur = self.clone();
        for _ in 0..4 {
            let mut next = Self::const_val(cur.constant);
            let mut changed = false;
            for &(v, c) in &cur.terms {
                if let Some(info) = vars.get(v) {
                    if info.min_val == Some(0) && info.max_val == Some(0) {
                        changed = true;
                        continue;
                    }
                    if let Some(ref def) = info.linear_def {
                        let def_key = Self::from_expr(def).scale(c);
                        next = next.add(&def_key);
                        changed = true;
                        continue;
                    }
                }
                next = next.add(&Self {
                    terms: vec![(v, c)],
                    constant: 0,
                });
            }
            cur = next;
            if !changed {
                break;
            }
        }
        cur
    }

    pub(super) fn is_cta_uniform(&self, vars: &VarTable) -> bool {
        self.terms
            .iter()
            .all(|&(vid, _)| vars.get(vid).is_some_and(|vi| !vi.is_thread_coord()))
    }

    pub(super) fn single_var_affine(&self) -> Option<(u32, i64, i64)> {
        if self.terms.len() == 1 {
            Some((self.terms[0].0, self.terms[0].1, self.constant))
        } else {
            None
        }
    }
}

impl fmt::Display for LinKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.terms.is_empty() {
            return write!(f, "{}", self.constant);
        }
        let mut first = true;
        for &(v, c) in &self.terms {
            if !first {
                write!(f, "+")?;
            }
            first = false;
            if c == 1 {
                write!(f, "v{v}")?;
            } else {
                write!(f, "{c}*v{v}")?;
            }
        }
        if self.constant != 0 {
            write!(f, "+{}", self.constant)?;
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct CmpKey {
    pub(super) lhs: LinKey,
    pub(super) op: CmpOp,
    pub(super) rhs: LinKey,
}

impl CmpKey {
    pub(super) fn from_linear_cmp(c: &LinearCmp) -> Self {
        Self {
            lhs: LinKey::from_expr(&c.lhs),
            op: c.op,
            rhs: LinKey::from_expr(&c.rhs),
        }
    }

    pub(super) fn negated(&self) -> Self {
        let op = match self.op {
            CmpOp::Eq => CmpOp::Ne,
            CmpOp::Ne => CmpOp::Eq,
            CmpOp::Lt => CmpOp::Ge,
            CmpOp::Le => CmpOp::Gt,
            CmpOp::Gt => CmpOp::Le,
            CmpOp::Ge => CmpOp::Lt,
        };
        Self {
            lhs: self.lhs.clone(),
            op,
            rhs: self.rhs.clone(),
        }
    }

    /// Returns strict upper bound `N` if this comparison implies `var_id < N`.
    pub(super) fn strict_upper_bound(&self, var_id: u32) -> Option<i64> {
        let target = LinKey {
            terms: vec![(var_id, 1)],
            constant: 0,
        };
        if self.lhs == target
            && let Some(c) = self.rhs.as_const()
        {
            return match self.op {
                CmpOp::Lt => Some(c),
                CmpOp::Le | CmpOp::Eq => c.checked_add(1),
                _ => None,
            };
        }
        if self.rhs == target
            && let Some(c) = self.lhs.as_const()
        {
            return match self.op {
                CmpOp::Gt => Some(c),
                CmpOp::Ge | CmpOp::Eq => c.checked_add(1),
                _ => None,
            };
        }
        None
    }
}

pub(super) fn cmp_implies_other(known: &CmpKey, other: &CmpKey) -> Option<bool> {
    if known.lhs != other.lhs {
        return None;
    }
    let kc = known.rhs.as_const()?;
    let oc = other.rhs.as_const()?;
    match known.op {
        CmpOp::Eq => match other.op {
            CmpOp::Lt => Some(kc < oc),
            CmpOp::Le => Some(kc <= oc),
            CmpOp::Gt => Some(kc > oc),
            CmpOp::Ge => Some(kc >= oc),
            CmpOp::Eq => Some(kc == oc),
            CmpOp::Ne => Some(kc != oc),
        },
        CmpOp::Lt => match other.op {
            CmpOp::Lt if kc <= oc => Some(true),
            CmpOp::Le if kc <= oc + 1 => Some(true),
            CmpOp::Ge if kc <= oc => Some(false),
            CmpOp::Gt if kc <= oc + 1 => Some(false),
            _ => None,
        },
        _ => None,
    }
}

pub(super) fn atomic_var_key(vars: &VarTable, name: &str) -> Option<LinKey> {
    let id = vars.id_of(name)?;
    Some(LinKey::var(id).normalize_atomic(vars))
}

pub(super) fn div_linkey_exact(k: &LinKey, divisor: i64) -> Option<LinKey> {
    if divisor <= 0 || k.constant % divisor != 0 {
        return None;
    }
    let mut terms = Vec::with_capacity(k.terms.len());
    for &(v, c) in &k.terms {
        if c % divisor != 0 {
            return None;
        }
        terms.push((v, c / divisor));
    }
    Some(LinKey {
        terms,
        constant: k.constant / divisor,
    })
}

pub(super) fn decompose_2d_elem_offset(
    rel_elems: &LinKey,
    row_stride: i64,
    vars: &VarTable,
) -> Option<(LinKey, LinKey)> {
    if row_stride <= 0 {
        return None;
    }
    if row_stride == 1 {
        return Some((rel_elems.clone(), LinKey::const_val(0)));
    }
    let mut dr_terms = Vec::new();
    let mut dc_terms = Vec::new();
    for &(vid, coeff) in &rel_elems.terms {
        if coeff % row_stride == 0 {
            dr_terms.push((vid, coeff / row_stride));
        } else {
            dc_terms.push((vid, coeff));
        }
    }
    let dr_const = rel_elems.constant.div_euclid(row_stride);
    let dc_const = rel_elems.constant.rem_euclid(row_stride);
    let dc = LinKey {
        terms: dc_terms,
        constant: dc_const,
    };
    let mut dc_lo = dc.constant;
    let mut dc_hi = dc.constant;
    for &(vid, coeff) in &dc.terms {
        let info = vars.get(vid)?;
        let (vmin, vmax) = (info.min_val?, info.max_val?);
        let t0 = coeff.checked_mul(vmin)?;
        let t1 = coeff.checked_mul(vmax)?;
        dc_lo = dc_lo.checked_add(t0.min(t1))?;
        dc_hi = dc_hi.checked_add(t0.max(t1))?;
    }
    if dc_lo < 0 || dc_hi >= row_stride {
        return None;
    }
    let dr = LinKey {
        terms: dr_terms,
        constant: dr_const,
    };
    Some((dr, dc))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum UnOp {
    Neg,
    Rsqrt,
    Exp,
    Exp2,
    Tanh,
    Silu,
    CastBf16,
    Rcp,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Max,
    Min,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum ReduceAlg {
    Sum,
    Max,
    MeanSq,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum AlgExpr {
    Load {
        buf: String,
        row: LinKey,
        col: LinKey,
        /// Loaded byte width (`0` wildcard on expected spec ASTs; exact byte width on lifted PTX loads).
        width_bytes: u32,
    },
    /// Verified `ldmatrix.m8n8.x4.shared.b16` fragment register `slot in 0..4` from `MmaTileA`.
    LdmatrixFragA {
        buf: String,
        m_base: LinKey,
        k_base: i64,
        slot: u8,
    },
    /// Verified `mma.sync.aligned.m16n8k*` output accumulator fragment `slot in 0..4`
    /// carrying exact `(m_base, n_base)` tile origin and disjoint accumulated K-ranges.
    MmaAccFrag {
        lhs: Box<AlgExpr>,
        rhs: Box<AlgExpr>,
        m_base: LinKey,
        n_base: LinKey,
        k_ranges: BTreeSet<(i64, i64)>,
        slot: u8,
    },
    Gather {
        table: String,
        indices: String,
        row: LinKey,
        col: LinKey,
    },
    ConstF32(u32),
    Scalar(String),
    /// Symbolic placeholder used while lifting loop-body ASTs into SMT-LIB2 `QF_UFNRA`.
    SymLeaf(String),
    Unary(UnOp, Box<AlgExpr>),
    Binary(BinOp, Box<AlgExpr>, Box<AlgExpr>),
    /// Explicit guarded selection (`@%p` / `selp`) — never silently discarded.
    Select {
        pred: String,
        t_val: Box<AlgExpr>,
        f_val: Box<AlgExpr>,
    },
    /// Partial butterfly or shared-memory tree reduction tracking exact covered stride bitmask
    /// and bound reduction variable (`laneid` or `tid.x`).
    PartialReduce {
        kind: ReduceAlg,
        base: Box<AlgExpr>,
        reduced_var: Option<u32>,
        covered_mask: u32,
    },
    Reduce {
        kind: ReduceAlg,
        base: Box<AlgExpr>,
        reduced_var: Option<u32>,
        width: Option<u64>,
    },
    Contract {
        lhs: Box<AlgExpr>,
        rhs: Box<AlgExpr>,
    },
    Dequant {
        codes: Box<AlgExpr>,
        scales: Box<AlgExpr>,
        format: BlockQuantFormat,
        tensor_scale: Option<Box<AlgExpr>>,
    },
    AttentionOut {
        q: String,
        k: String,
        v: String,
        scale_bits: u32,
    },
    CausalConvOut {
        state: String,
        input: String,
        weight: String,
        scale_bits: u32,
    },
    /// Packed 2-lane value (`cvt.rn.{bf16x2,f16x2}.f32 d, hi, lo` or `mov.b32 d, {lo, hi}`).
    Pack2 {
        lo: Box<AlgExpr>,
        hi: Box<AlgExpr>,
    },
    /// Atomic global addition (`atom.global.add` / `red.global.add`) accumulating `val` into `buf[row, col]`.
    AtomicAdd {
        buf: String,
        row: LinKey,
        col: LinKey,
        val: Box<AlgExpr>,
        width_bytes: u32,
    },
    Opaque(String),
}

impl AlgExpr {
    pub(super) fn const_f32(v: f32) -> Self {
        let norm = if v == 0.0 { 0.0_f32 } else { v };
        Self::ConstF32(norm.to_bits())
    }

    pub(super) fn as_f32(&self) -> Option<f32> {
        match self {
            Self::ConstF32(bits) => Some(f32::from_bits(*bits)),
            _ => None,
        }
    }

    pub(super) fn has_opaque(&self) -> Option<&str> {
        match self {
            Self::Opaque(r) => Some(r.as_str()),
            Self::Unary(_, a)
            | Self::PartialReduce { base: a, .. }
            | Self::Reduce { base: a, .. }
            | Self::AtomicAdd { val: a, .. } => a.has_opaque(),
            Self::Binary(_, a, b)
            | Self::Contract { lhs: a, rhs: b }
            | Self::MmaAccFrag { lhs: a, rhs: b, .. }
            | Self::Pack2 { lo: a, hi: b } => a.has_opaque().or_else(|| b.has_opaque()),
            Self::Select { t_val, f_val, .. } => t_val.has_opaque().or_else(|| f_val.has_opaque()),
            Self::Dequant {
                codes,
                scales,
                tensor_scale,
                ..
            } => codes
                .has_opaque()
                .or_else(|| scales.has_opaque())
                .or_else(|| tensor_scale.as_deref().and_then(Self::has_opaque)),
            Self::Load { .. }
            | Self::LdmatrixFragA { .. }
            | Self::Gather { .. }
            | Self::ConstF32(_)
            | Self::Scalar(_)
            | Self::SymLeaf(_)
            | Self::AttentionOut { .. }
            | Self::CausalConvOut { .. } => None,
        }
    }

    pub(super) fn subst_coord_var(&self, var_id: u32, repl: &LinKey) -> Self {
        match self {
            Self::Load {
                buf,
                row,
                col,
                width_bytes,
            } => Self::Load {
                buf: buf.clone(),
                row: row.subst_var(var_id, repl),
                col: col.subst_var(var_id, repl),
                width_bytes: *width_bytes,
            },
            Self::Gather {
                table,
                indices,
                row,
                col,
            } => Self::Gather {
                table: table.clone(),
                indices: indices.clone(),
                row: row.subst_var(var_id, repl),
                col: col.subst_var(var_id, repl),
            },
            Self::Unary(op, a) => Self::Unary(*op, Box::new(a.subst_coord_var(var_id, repl))),
            Self::Binary(op, a, b) => Self::Binary(
                *op,
                Box::new(a.subst_coord_var(var_id, repl)),
                Box::new(b.subst_coord_var(var_id, repl)),
            ),
            Self::Pack2 { lo, hi } => Self::Pack2 {
                lo: Box::new(lo.subst_coord_var(var_id, repl)),
                hi: Box::new(hi.subst_coord_var(var_id, repl)),
            },
            Self::AtomicAdd {
                buf,
                row,
                col,
                val,
                width_bytes,
            } => Self::AtomicAdd {
                buf: buf.clone(),
                row: row.subst_var(var_id, repl),
                col: col.subst_var(var_id, repl),
                val: Box::new(val.subst_coord_var(var_id, repl)),
                width_bytes: *width_bytes,
            },
            Self::Select { pred, t_val, f_val } => Self::Select {
                pred: pred.clone(),
                t_val: Box::new(t_val.subst_coord_var(var_id, repl)),
                f_val: Box::new(f_val.subst_coord_var(var_id, repl)),
            },
            Self::PartialReduce {
                kind,
                base,
                reduced_var,
                covered_mask,
            } => {
                // If `var_id` is the bound summation variable and `repl` does not contain `var_id`
                // (e.g. reading a shared tree reduction at constant index `c`), shift the start
                // offset to `c + var_id` while keeping `var_id` as the bound summation dummy.
                let eff_repl = if *reduced_var == Some(var_id)
                    && !repl.terms.iter().any(|&(v, _)| v == var_id)
                {
                    repl.add(&LinKey::var(var_id))
                } else {
                    repl.clone()
                };
                Self::PartialReduce {
                    kind: *kind,
                    base: Box::new(base.subst_coord_var(var_id, &eff_repl)),
                    reduced_var: *reduced_var,
                    covered_mask: *covered_mask,
                }
            }
            other => other.clone(),
        }
    }

    pub(super) fn collect_bufs<'a>(&'a self, out: &mut BTreeSet<&'a str>) {
        match self {
            Self::Load { buf, .. } | Self::LdmatrixFragA { buf, .. } => {
                out.insert(buf.as_str());
            }
            Self::AtomicAdd { buf, val, .. } => {
                out.insert(buf.as_str());
                val.collect_bufs(out);
            }
            Self::Gather { table, indices, .. } => {
                out.insert(table.as_str());
                out.insert(indices.as_str());
            }
            Self::Unary(_, a)
            | Self::PartialReduce { base: a, .. }
            | Self::Reduce { base: a, .. } => {
                a.collect_bufs(out);
            }
            Self::Binary(_, a, b)
            | Self::Contract { lhs: a, rhs: b }
            | Self::MmaAccFrag { lhs: a, rhs: b, .. }
            | Self::Pack2 { lo: a, hi: b } => {
                a.collect_bufs(out);
                b.collect_bufs(out);
            }
            Self::Select { t_val, f_val, .. } => {
                t_val.collect_bufs(out);
                f_val.collect_bufs(out);
            }
            Self::Dequant {
                codes,
                scales,
                tensor_scale,
                ..
            } => {
                codes.collect_bufs(out);
                scales.collect_bufs(out);
                if let Some(ts) = tensor_scale {
                    ts.collect_bufs(out);
                }
            }
            Self::AttentionOut { q, k, v, .. } => {
                out.insert(q.as_str());
                out.insert(k.as_str());
                out.insert(v.as_str());
            }
            Self::CausalConvOut {
                state,
                input,
                weight,
                ..
            } => {
                out.insert(state.as_str());
                out.insert(input.as_str());
                out.insert(weight.as_str());
            }
            Self::ConstF32(_) | Self::Scalar(_) | Self::SymLeaf(_) | Self::Opaque(_) => {}
        }
    }
}

impl fmt::Display for AlgExpr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Load { buf, row, col, .. } => write!(f, "{buf}[{row}, {col}]"),
            Self::LdmatrixFragA {
                buf,
                m_base,
                k_base,
                slot,
            } => write!(f, "LdmatrixFragA({buf}[{m_base}, {k_base}], slot={slot})"),
            Self::MmaAccFrag {
                lhs,
                rhs,
                m_base,
                n_base,
                k_ranges,
                slot,
            } => write!(
                f,
                "MmaAcc({lhs}, {rhs}, tile=({m_base},{n_base}), k={k_ranges:?}, slot={slot})"
            ),
            Self::Gather {
                table,
                indices,
                row,
                col,
            } => {
                write!(f, "Gather({table}[{indices}][{row}, {col}])")
            }
            Self::ConstF32(b) => write!(f, "{}", f32::from_bits(*b)),
            Self::Scalar(s) => write!(f, "${s}"),
            Self::SymLeaf(s) => write!(f, "{s}"),
            Self::Unary(op, a) => write!(f, "{op:?}({a})"),
            Self::Binary(op, a, b) => write!(f, "({a} {op:?} {b})"),
            Self::Pack2 { lo, hi } => write!(f, "Pack2({lo}, {hi})"),
            Self::AtomicAdd {
                buf, row, col, val, ..
            } => write!(f, "AtomicAdd({buf}[{row}, {col}] += {val})"),
            Self::Select { pred, t_val, f_val } => write!(f, "({pred} ? {t_val} : {f_val})"),
            Self::PartialReduce {
                kind,
                base,
                covered_mask,
                ..
            } => {
                write!(
                    f,
                    "PartialReduce::{kind:?}<mask=0x{covered_mask:x}>({base})"
                )
            }
            Self::Reduce { kind, base, .. } => write!(f, "Reduce::{kind:?}({base})"),
            Self::Contract { lhs, rhs } => write!(f, "Contract({lhs}, {rhs})"),
            Self::Dequant {
                codes,
                scales,
                format,
                ..
            } => {
                write!(f, "Dequant::{format:?}({codes}, {scales})")
            }
            Self::AttentionOut {
                q,
                k,
                v,
                scale_bits,
            } => {
                write!(
                    f,
                    "Attention({q}, {k}, {v}, scale={})",
                    f32::from_bits(*scale_bits)
                )
            }
            Self::CausalConvOut {
                state,
                input,
                weight,
                scale_bits,
            } => write!(
                f,
                "CausalConv1d({state}, {input}, {weight}, scale={})",
                f32::from_bits(*scale_bits)
            ),
            Self::Opaque(r) => write!(f, "Opaque({r})"),
        }
    }
}

/// Strict relative tolerance (`0.0` ONLY equals `0.0`; `1e-4 != 1e-6` and `0.0 != 1e-6`).
pub(super) fn approx_f32(a: f32, b: f32) -> bool {
    if a == b {
        return true;
    }
    if a == 0.0 || b == 0.0 || !a.is_finite() || !b.is_finite() {
        return false;
    }
    let scale = a.abs().max(b.abs());
    (a - b).abs() <= 1e-5 * scale
}

pub(super) fn mk_add(a: AlgExpr, b: AlgExpr) -> AlgExpr {
    if a.as_f32() == Some(0.0) {
        return b;
    }
    if b.as_f32() == Some(0.0) {
        return a;
    }
    if let (Some(x), Some(y)) = (a.as_f32(), b.as_f32()) {
        return AlgExpr::const_f32(x + y);
    }
    if let AlgExpr::Unary(UnOp::Neg, inner) = b {
        return mk_sub(a, *inner);
    }
    if let AlgExpr::Unary(UnOp::Neg, inner) = a {
        return mk_sub(b, *inner);
    }
    let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
    AlgExpr::Binary(BinOp::Add, Box::new(lo), Box::new(hi))
}

pub(super) fn mk_sub(a: AlgExpr, b: AlgExpr) -> AlgExpr {
    if b.as_f32() == Some(0.0) {
        return a;
    }
    if a.as_f32() == Some(0.0) {
        return mk_neg(b);
    }
    if let (Some(x), Some(y)) = (a.as_f32(), b.as_f32()) {
        return AlgExpr::const_f32(x - y);
    }
    AlgExpr::Binary(BinOp::Sub, Box::new(a), Box::new(b))
}

pub(super) fn mk_neg(a: AlgExpr) -> AlgExpr {
    if let Some(x) = a.as_f32() {
        return AlgExpr::const_f32(-x);
    }
    if let AlgExpr::Unary(UnOp::Neg, inner) = a {
        return *inner;
    }
    AlgExpr::Unary(UnOp::Neg, Box::new(a))
}

pub(super) fn mk_mul(a: AlgExpr, b: AlgExpr) -> AlgExpr {
    if a.as_f32() == Some(1.0) {
        return b;
    }
    if b.as_f32() == Some(1.0) {
        return a;
    }
    if a.as_f32() == Some(0.0) || b.as_f32() == Some(0.0) {
        return AlgExpr::const_f32(0.0);
    }
    if let (Some(x), Some(y)) = (a.as_f32(), b.as_f32()) {
        return AlgExpr::const_f32(x * y);
    }
    if let AlgExpr::Unary(UnOp::Rcp, denom) = b {
        return mk_div(a, *denom);
    }
    if let AlgExpr::Unary(UnOp::Rcp, denom) = a {
        return mk_div(b, *denom);
    }
    if let (Some(c2), AlgExpr::Binary(BinOp::Mul, x, y)) = (b.as_f32(), &a) {
        if let Some(c1) = x.as_f32() {
            return mk_mul(AlgExpr::const_f32(c1 * c2), (**y).clone());
        }
        if let Some(c1) = y.as_f32() {
            return mk_mul(AlgExpr::const_f32(c1 * c2), (**x).clone());
        }
    }
    if let (Some(c2), AlgExpr::Binary(BinOp::Mul, x, y)) = (a.as_f32(), &b) {
        if let Some(c1) = x.as_f32() {
            return mk_mul(AlgExpr::const_f32(c1 * c2), (**y).clone());
        }
        if let Some(c1) = y.as_f32() {
            return mk_mul(AlgExpr::const_f32(c1 * c2), (**x).clone());
        }
    }
    let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
    AlgExpr::Binary(BinOp::Mul, Box::new(lo), Box::new(hi))
}

pub(super) fn mk_div(a: AlgExpr, b: AlgExpr) -> AlgExpr {
    if b.as_f32() == Some(1.0) {
        return a;
    }
    if let (Some(x), Some(y)) = (a.as_f32(), b.as_f32())
        && y != 0.0
    {
        return AlgExpr::const_f32(x / y);
    }
    if let Some(silu_arg) = match_silu_div(&a, &b) {
        return AlgExpr::Unary(UnOp::Silu, Box::new(silu_arg));
    }
    if let Some(c) = b.as_f32()
        && c != 0.0
    {
        return mk_mul(a, AlgExpr::const_f32(1.0 / c));
    }
    AlgExpr::Binary(BinOp::Div, Box::new(a), Box::new(b))
}

fn match_silu_div(num: &AlgExpr, den: &AlgExpr) -> Option<AlgExpr> {
    let AlgExpr::Binary(BinOp::Add, lhs, rhs) = den else {
        return None;
    };
    let exp_part = if lhs.as_f32() == Some(1.0) {
        rhs.as_ref()
    } else if rhs.as_f32() == Some(1.0) {
        lhs.as_ref()
    } else {
        return None;
    };
    let AlgExpr::Unary(UnOp::Exp, inner) = exp_part else {
        return None;
    };
    let AlgExpr::Unary(UnOp::Neg, neg_arg) = inner.as_ref() else {
        return None;
    };
    if expr_equal_approx(num, neg_arg) {
        Some(num.clone())
    } else {
        None
    }
}

pub(super) fn mk_max(a: AlgExpr, b: AlgExpr) -> AlgExpr {
    let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
    AlgExpr::Binary(BinOp::Max, Box::new(lo), Box::new(hi))
}

pub(super) fn mk_min(a: AlgExpr, b: AlgExpr) -> AlgExpr {
    let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
    AlgExpr::Binary(BinOp::Min, Box::new(lo), Box::new(hi))
}

pub(super) fn mk_ex2(arg: AlgExpr) -> AlgExpr {
    if let AlgExpr::Binary(BinOp::Mul, lhs, rhs) = &arg {
        if let Some(c) = lhs.as_f32() {
            if approx_f32(c, LOG2_E) {
                return AlgExpr::Unary(UnOp::Exp, rhs.clone());
            }
            if approx_f32(c, -LOG2_E) {
                return AlgExpr::Unary(UnOp::Exp, Box::new(mk_neg((**rhs).clone())));
            }
        }
        if let Some(c) = rhs.as_f32() {
            if approx_f32(c, LOG2_E) {
                return AlgExpr::Unary(UnOp::Exp, lhs.clone());
            }
            if approx_f32(c, -LOG2_E) {
                return AlgExpr::Unary(UnOp::Exp, Box::new(mk_neg((**lhs).clone())));
            }
        }
    }
    AlgExpr::Unary(UnOp::Exp2, Box::new(arg))
}

pub(super) fn expr_equal_approx(a: &AlgExpr, b: &AlgExpr) -> bool {
    if a == b {
        return true;
    }
    match (a, b) {
        (
            AlgExpr::Load {
                buf: b1,
                row: r1,
                col: c1,
                ..
            },
            AlgExpr::Load {
                buf: b2,
                row: r2,
                col: c2,
                ..
            },
        ) => b1 == b2 && r1 == r2 && c1 == c2,
        (AlgExpr::ConstF32(x), AlgExpr::ConstF32(y)) => {
            approx_f32(f32::from_bits(*x), f32::from_bits(*y))
        }
        (AlgExpr::Unary(o1, x1), AlgExpr::Unary(o2, x2)) => o1 == o2 && expr_equal_approx(x1, x2),
        (AlgExpr::Binary(o1, x1, y1), AlgExpr::Binary(o2, x2, y2)) if o1 == o2 => match o1 {
            BinOp::Add | BinOp::Mul | BinOp::Max | BinOp::Min => {
                (expr_equal_approx(x1, x2) && expr_equal_approx(y1, y2))
                    || (expr_equal_approx(x1, y2) && expr_equal_approx(y1, x2))
            }
            BinOp::Sub | BinOp::Div => expr_equal_approx(x1, x2) && expr_equal_approx(y1, y2),
        },
        (AlgExpr::Pack2 { lo: l1, hi: h1 }, AlgExpr::Pack2 { lo: l2, hi: h2 }) => {
            expr_equal_approx(l1, l2) && expr_equal_approx(h1, h2)
        }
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
        ) => k1 == k2 && v1 == v2 && m1 == m2 && expr_equal_approx(b1, b2),
        _ => false,
    }
}
