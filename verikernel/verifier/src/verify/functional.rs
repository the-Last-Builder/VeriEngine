//! Coordinate-aware, guard-aware symbolic functional verifier (`functional` domain).
//!
//! Consumes the single-source `SiteLoweringTable` recorded by `ptx::lower` (zero duplicate PTX
//! frontends, zero bag-of-buffers fallbacks, zero hardcoded SMT templates):
//! - Lifts every global load/store (all vector lanes), `SmemRegionMap` cooperative staging,
//!   exact power-of-2 warp/tree reductions, loop trip counts, `@%p` predication, and `selp`.
//! - Verifies dense `Out` buffer coverage via quantifier-free constructive affine inverse
//!   witnesses (`QF_LIA` in `Z3 ∧ CVC5`).
//! - Verifies `Attention` via real K/V loop extraction, live causal/SWA guards, base-$e$/FA2-base-2
//!   scale validation, and direct AST-to-`QF_UFNRA` inductive proof in `Z3 ∧ CVC5`.
//! - Fails closed: concrete discrepancies return `Fail`; unliftable/opaque expressions or
//!   non-invertible coverage return `Inconclusive` (never false `Pass`).

use super::{Domain, FailureDiagnostic, collect_core_accessed_buffers};
use crate::ptx::VarTable;
use crate::ptx::ast::{Operand, PtxInst};
use crate::ptx::cfg::{Cfg, Terminator, build_and_validate_cfg, match_mbarrier_spin_loop};
use crate::ptx::lower::{LoopHeaderMeta, LoweredKernel};
use crate::ptx::sym::expr_as_const;
use crate::smt::{
    SmtResult, SolverMode, check_checked_smt2_with_witness, check_raw_smt2, fmt_int,
    fmt_linear_cmp, fmt_linear_expr,
};
use crate::spec::{
    BlockQuantFormat, BufferAccess, LaunchBinding, OpSpec, ParamSpec, PointwiseOp, ReduceKind,
    SpecDType, TensorNode,
};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fmt::Write as _;
use verikernel_core::ir::{CmpOp, LinearExpr, SwizzleKind};

const LOG2_E: f32 = std::f32::consts::LOG2_E;

pub struct FunctionalOutcome {
    pub failures: Vec<FailureDiagnostic>,
    pub inconclusives: Vec<FailureDiagnostic>,
    pub extra_smt_checks: usize,
}

/// Canonical comparable affine key derived from `verikernel_core::ir::LinearExpr`.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct LinKey {
    terms: Vec<(u32, i64)>,
    constant: i64,
}

impl LinKey {
    fn from_expr(e: &LinearExpr) -> Self {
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

    fn as_const(&self) -> Option<i64> {
        self.terms.is_empty().then_some(self.constant)
    }

    fn add_const(&self, delta: i64) -> Self {
        Self {
            terms: self.terms.clone(),
            constant: self.constant.saturating_add(delta),
        }
    }

    fn sub(&self, other: &Self) -> Self {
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

    fn subst_var(&self, var_id: u32, repl: &Self) -> Self {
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

    fn const_val(c: i64) -> Self {
        Self {
            terms: Vec::new(),
            constant: c,
        }
    }

    fn var(var_id: u32) -> Self {
        Self {
            terms: vec![(var_id, 1)],
            constant: 0,
        }
    }

    fn scale(&self, factor: i64) -> Self {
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

    fn add(&self, other: &Self) -> Self {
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
    fn normalize_atomic(&self, vars: &VarTable) -> Self {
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

    fn is_cta_uniform(&self, vars: &VarTable) -> bool {
        self.terms
            .iter()
            .all(|&(vid, _)| vars.get(vid).is_some_and(|vi| !vi.is_thread_coord()))
    }

    fn single_var_affine(&self) -> Option<(u32, i64, i64)> {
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

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum UnOp {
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
enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Max,
    Min,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum ReduceAlg {
    Sum,
    Max,
    MeanSq,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum AlgExpr {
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
    Opaque(String),
}

impl AlgExpr {
    fn const_f32(v: f32) -> Self {
        let norm = if v == 0.0 { 0.0_f32 } else { v };
        Self::ConstF32(norm.to_bits())
    }

    fn as_f32(&self) -> Option<f32> {
        match self {
            Self::ConstF32(bits) => Some(f32::from_bits(*bits)),
            _ => None,
        }
    }

    fn has_opaque(&self) -> Option<&str> {
        match self {
            Self::Opaque(r) => Some(r.as_str()),
            Self::Unary(_, a)
            | Self::PartialReduce { base: a, .. }
            | Self::Reduce { base: a, .. } => a.has_opaque(),
            Self::Binary(_, a, b)
            | Self::Contract { lhs: a, rhs: b }
            | Self::MmaAccFrag { lhs: a, rhs: b, .. } => a.has_opaque().or_else(|| b.has_opaque()),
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

    fn subst_coord_var(&self, var_id: u32, repl: &LinKey) -> Self {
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
                // offset to `c + var_id` while keeping `var_id` as the bound summation dummy!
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

    fn collect_bufs<'a>(&'a self, out: &mut BTreeSet<&'a str>) {
        match self {
            Self::Load { buf, .. } | Self::LdmatrixFragA { buf, .. } => {
                out.insert(buf.as_str());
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
            | Self::MmaAccFrag { lhs: a, rhs: b, .. } => {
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

/// Strict relative tolerance (`0.0` ONLY equals `0.0`; `1e-4 != 1e-6` and `0.0 != 1e-6`!).
fn approx_f32(a: f32, b: f32) -> bool {
    if a == b {
        return true;
    }
    if a == 0.0 || b == 0.0 || !a.is_finite() || !b.is_finite() {
        return false;
    }
    let scale = a.abs().max(b.abs());
    (a - b).abs() <= 1e-5 * scale
}

fn mk_add(a: AlgExpr, b: AlgExpr) -> AlgExpr {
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

fn mk_sub(a: AlgExpr, b: AlgExpr) -> AlgExpr {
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

fn mk_neg(a: AlgExpr) -> AlgExpr {
    if let Some(x) = a.as_f32() {
        return AlgExpr::const_f32(-x);
    }
    if let AlgExpr::Unary(UnOp::Neg, inner) = a {
        return *inner;
    }
    AlgExpr::Unary(UnOp::Neg, Box::new(a))
}

fn mk_mul(a: AlgExpr, b: AlgExpr) -> AlgExpr {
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

fn mk_div(a: AlgExpr, b: AlgExpr) -> AlgExpr {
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

fn mk_max(a: AlgExpr, b: AlgExpr) -> AlgExpr {
    let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
    AlgExpr::Binary(BinOp::Max, Box::new(lo), Box::new(hi))
}

fn mk_min(a: AlgExpr, b: AlgExpr) -> AlgExpr {
    let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
    AlgExpr::Binary(BinOp::Min, Box::new(lo), Box::new(hi))
}

fn mk_ex2(arg: AlgExpr) -> AlgExpr {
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

fn expr_equal_approx(a: &AlgExpr, b: &AlgExpr) -> bool {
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

/// Region-level cooperative shared-memory content representation (zero scalar-aliasing!).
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
    /// Coordinate-exact 16x16 BF16/FP16 A-operand tile staged for `ldmatrix.sync.aligned.m8n8.x4.shared.b16`.
    /// Both `has_lo` (lanes 0..15 -> `A[m_base + lane, k_base..+8]`) and `has_hi`
    /// (lanes 16..31 -> `A[m_base + lane - 16, k_base + 8..+8]`) must be populated and synced,
    /// and `ldmatrix` must read the exact same `(dst_offset, swizzle)`.
    MmaTileA {
        buf: String,
        m_base: LinKey,
        k_base: i64,
        dst_offset: LinKey,
        swizzle: Option<(SwizzleKind, u32)>,
        has_lo: bool,
        has_hi: bool,
        synced: bool,
    },
    Opaque(String),
}

impl SmemRegionContent {
    fn mark_synced(&mut self) {
        match self {
            Self::ConstSlots { synced, .. }
            | Self::ThreadArray1D { synced, .. }
            | Self::ClusterSlotMap { synced, .. }
            | Self::MmaTileA { synced, .. } => *synced = true,
            Self::Opaque(_) => {}
        }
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

#[derive(Clone, Debug, PartialEq, Eq)]
struct CmpKey {
    lhs: LinKey,
    op: CmpOp,
    rhs: LinKey,
}

impl CmpKey {
    fn from_linear_cmp(c: &verikernel_core::ir::LinearCmp) -> Self {
        Self {
            lhs: LinKey::from_expr(&c.lhs),
            op: c.op,
            rhs: LinKey::from_expr(&c.rhs),
        }
    }

    fn negated(&self) -> Self {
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
    fn strict_upper_bound(&self, var_id: u32) -> Option<i64> {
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

#[derive(Clone, Debug, Default)]
struct LiftState {
    regs: BTreeMap<String, RegState>,
    smem: BTreeMap<u32, SmemRegionContent>,
    /// Predicates proven true or false on the current CFG path (`"%p1" -> true/false`).
    known_preds: BTreeMap<String, bool>,
    /// Linear comparisons known to hold on the current CFG path (for sound `Select` & slice checks).
    known_cmps: Vec<CmpKey>,
    /// Path-scoped `CmpKey` defining each predicate register (`"%p1" -> CmpKey`).
    pred_cmps: BTreeMap<String, CmpKey>,
}

impl LiftState {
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
struct RecordedStore {
    line: u32,
    dst_row: LinKey,
    dst_col: LinKey,
    expr: AlgExpr,
}

struct LiftCtx<'a> {
    lowered: &'a LoweredKernel,
    spec: &'a OpSpec,
    buffer_cols: BTreeMap<String, Option<u64>>,
    stores: BTreeMap<String, Vec<RecordedStore>>,
    /// Maps integer `Load` destination registers (e.g. `slots[0]`) to the index buffer name for Gather.
    int_load_bufs: BTreeMap<u32, String>,
    budget_exhausted: bool,
}

/// Verifies `OpSpec.math` functionally against the lowered PTX entry.
pub fn check_functional(
    lowered: &LoweredKernel,
    spec: &OpSpec,
    launch: &LaunchBinding,
    mode: SolverMode,
    timeout_ms: u64,
) -> FunctionalOutcome {
    let mut failures = Vec::new();
    let mut inconclusives = Vec::new();
    let mut extra_smt_checks = 0usize;

    let (read_ids, written_ids) = collect_core_accessed_buffers(&lowered.core_prog);
    let read_names: BTreeSet<&str> = read_ids
        .iter()
        .filter_map(|id| lowered.buffer_names.get(id).map(String::as_str))
        .collect();
    let written_names: BTreeSet<&str> = written_ids
        .iter()
        .filter_map(|id| lowered.buffer_names.get(id).map(String::as_str))
        .collect();

    let mut input_param_names = BTreeSet::new();
    let mut dense_out_buffers = Vec::new();
    let mut output_param_names = BTreeSet::new();
    let mut buffer_cols: BTreeMap<String, Option<u64>> = BTreeMap::new();

    for p in &spec.params {
        if let ParamSpec::Buffer {
            name,
            shape,
            access,
            ..
        } = p
        {
            let last_dim = shape.last().and_then(|tok| resolve_static_dim(tok, spec));
            buffer_cols.insert(name.clone(), last_dim);
            if matches!(access, BufferAccess::In | BufferAccess::InOut) {
                input_param_names.insert(name.as_str());
            }
            if matches!(access, BufferAccess::Out | BufferAccess::InOut) {
                output_param_names.insert(name.clone());
                if matches!(access, BufferAccess::Out) {
                    dense_out_buffers.push(name.clone());
                }
                if !written_names.contains(name.as_str()) {
                    failures.push(FailureDiagnostic {
                        domain: Domain::Functional,
                        code: "MissingOutputStore".to_string(),
                        line: 1,
                        message: format!(
                            "output buffer `{name}` is never written by any global store"
                        ),
                        witness: BTreeMap::new(),
                    });
                }
            }
        }
    }

    // Check every referenced `OpSpec.math` input buffer is actually loaded in PTX.
    for node in &spec.math {
        match node {
            TensorNode::Pointwise { inputs, .. } => {
                check_inputs_read(inputs, &input_param_names, &read_names, &mut failures);
            }
            TensorNode::Reduce { input, .. } => {
                check_inputs_read(
                    std::slice::from_ref(input),
                    &input_param_names,
                    &read_names,
                    &mut failures,
                );
            }
            TensorNode::Dequant {
                codes,
                scales,
                tensor_scale,
                ..
            } => {
                let mut refs = vec![codes.clone(), scales.clone()];
                if let Some(ts) = tensor_scale {
                    refs.push(ts.clone());
                }
                check_inputs_read(&refs, &input_param_names, &read_names, &mut failures);
            }
            TensorNode::Contract { lhs, rhs, .. } => {
                check_inputs_read(
                    &[lhs.clone(), rhs.clone()],
                    &input_param_names,
                    &read_names,
                    &mut failures,
                );
            }
            TensorNode::Attention {
                q,
                k,
                v,
                varlen_cu_seqlens,
                ..
            } => {
                let mut refs = vec![q.clone(), k.clone(), v.clone()];
                if let Some(cu) = varlen_cu_seqlens {
                    refs.push(cu.clone());
                }
                check_inputs_read(&refs, &input_param_names, &read_names, &mut failures);
            }
            TensorNode::CausalConv1d {
                state_inout,
                input,
                weight,
                slot_ids,
                positions,
                ..
            } => {
                check_inputs_read(
                    &[
                        state_inout.clone(),
                        input.clone(),
                        weight.clone(),
                        slot_ids.clone(),
                        positions.clone(),
                    ],
                    &input_param_names,
                    &read_names,
                    &mut failures,
                );
                if !written_names.contains(state_inout.as_str()) {
                    failures.push(FailureDiagnostic {
                        domain: Domain::Functional,
                        code: "MissingConvStateUpdate".to_string(),
                        line: 1,
                        message: format!(
                            "CausalConv1d rolling state `{state_inout}` is never updated"
                        ),
                        witness: BTreeMap::new(),
                    });
                }
            }
            TensorNode::Gather { table, indices, .. } => {
                check_inputs_read(
                    &[table.clone(), indices.clone()],
                    &input_param_names,
                    &read_names,
                    &mut failures,
                );
            }
        }
    }

    let cfg = match build_and_validate_cfg(&lowered.entry) {
        Ok(c) => c,
        Err(e) => {
            inconclusives.push(FailureDiagnostic {
                domain: Domain::Functional,
                code: "CfgLiftFailed".to_string(),
                line: e.line,
                message: format!("functional lifter could not build CFG: {}", e.message),
                witness: BTreeMap::new(),
            });
            return FunctionalOutcome {
                failures,
                inconclusives,
                extra_smt_checks,
            };
        }
    };

    // Map fresh integer-load `VarInfo` IDs (`load_<id>`) back to their source buffer for Gather detection.
    let mut int_load_bufs = BTreeMap::new();
    for v in lowered.var_table.all() {
        if v.name.starts_with("load_") {
            // Find any integer buffer read in `global_sites`.
            for p in &spec.params {
                if let ParamSpec::Buffer {
                    name,
                    dtype,
                    access: BufferAccess::In,
                    ..
                } = p
                    && matches!(
                        dtype,
                        SpecDType::U32 | SpecDType::I32 | SpecDType::U64 | SpecDType::U16
                    )
                    && read_names.contains(name.as_str())
                {
                    int_load_bufs.insert(v.id, name.clone());
                }
            }
        }
    }

    let mut ctx = LiftCtx {
        lowered,
        spec,
        buffer_cols,
        stores: BTreeMap::new(),
        int_load_bufs,
        budget_exhausted: false,
    };

    // 1. Lift PTX CFG dataflow over the shared `SiteLoweringTable`.
    let mut state = LiftState::default();
    if !cfg.blocks.is_empty() {
        let _ = walk_region(&cfg, 0, None, &BTreeSet::new(), &mut state, &mut ctx, 0);
    }
    if ctx.budget_exhausted {
        inconclusives.push(FailureDiagnostic {
            domain: Domain::Functional,
            code: "LiftBudgetExhausted".to_string(),
            line: 1,
            message: "functional dataflow lifter exceeded CFG traversal budget".to_string(),
            witness: BTreeMap::new(),
        });
        return FunctionalOutcome {
            failures,
            inconclusives,
            extra_smt_checks,
        };
    }

    // 2. If `spec.math` contains `Attention`, run real K/V loop + live causal/SWA + lifted-AST QF_UFNRA check!
    let mut verified_attention_outs: BTreeMap<String, (String, String, String, u32)> =
        BTreeMap::new();
    for node in &spec.math {
        if let TensorNode::Attention {
            out,
            q,
            k,
            v,
            scale,
            causal,
            swa_window,
            ..
        } = node
        {
            extra_smt_checks += 1;
            let ok = verify_attention_lifted_qf_ufnra(
                &cfg,
                lowered,
                &ctx.stores,
                out,
                q,
                k,
                v,
                *scale as f32,
                *causal,
                *swa_window,
                mode,
                timeout_ms,
                &mut failures,
                &mut inconclusives,
            );
            if ok {
                verified_attention_outs.insert(
                    out.clone(),
                    (q.clone(), k.clone(), v.clone(), (*scale as f32).to_bits()),
                );
            }
        }
    }

    // 3. Verify every stored value for every `OpSpec.math` output buffer at its exact `(dst_row, dst_col)`.
    let nodes_by_out: BTreeMap<&str, &TensorNode> =
        spec.math.iter().map(|n| (node_out_name(n), n)).collect();

    for out_name in &output_param_names {
        let Some(&node) = nodes_by_out.get(out_name.as_str()) else {
            continue;
        };
        if verified_attention_outs.contains_key(out_name) {
            continue;
        }
        let Some(store_list) = ctx.stores.get(out_name) else {
            if written_names.contains(out_name.as_str()) {
                inconclusives.push(FailureDiagnostic {
                    domain: Domain::Functional,
                    code: "UnliftedOutputStore".to_string(),
                    line: 1,
                    message: format!("could not lift symbolic expression stored to `{out_name}`"),
                    witness: BTreeMap::new(),
                });
            }
            continue;
        };

        for st in store_list {
            if let TensorNode::Attention { .. } = node {
                // Attention failures/inconclusives were already emitted in step 2.
                continue;
            }
            match check_stored_matches_node(
                &st.expr,
                &st.dst_row,
                &st.dst_col,
                node,
                &nodes_by_out,
                spec,
                &lowered.var_table,
            ) {
                MatchVerdict::Matched => {}
                MatchVerdict::Opaque(reason) => {
                    inconclusives.push(FailureDiagnostic {
                        domain: Domain::Functional,
                        code: "OpaqueFunctionalExpr".to_string(),
                        line: st.line,
                        message: format!(
                            "output `{out_name}` at ({}, {}) stores unliftable expression ({reason}): `{}`",
                            st.dst_row, st.dst_col, st.expr
                        ),
                        witness: BTreeMap::new(),
                    });
                }
                MatchVerdict::Mismatch(detail) => {
                    failures.push(FailureDiagnostic {
                        domain: Domain::Functional,
                        code: "StoredExprMismatch".to_string(),
                        line: st.line,
                        message: format!(
                            "output `{out_name}` at ({}, {}) stores `{}`: {detail}",
                            st.dst_row, st.dst_col, st.expr
                        ),
                        witness: BTreeMap::new(),
                    });
                }
            }
        }
    }

    // 4. Quantifier-free constructive inverse output coverage (`QF_LIA` in `Z3 ∧ CVC5`) for dense `Out` buffers.
    if failures.is_empty() && inconclusives.is_empty() {
        for out_name in &dense_out_buffers {
            let store_sites: Vec<&crate::ptx::lower::GlobalSiteMeta> = lowered
                .sites
                .global_sites
                .values()
                .filter(|g| g.is_store && g.buf_name == *out_name)
                .collect();
            if store_sites.is_empty() {
                continue;
            }
            let Some(bc) = lowered.launch_contract.buffers.iter().find(|b| {
                lowered.buffer_names.get(&b.buf_id).map(String::as_str) == Some(out_name.as_str())
            }) else {
                continue;
            };
            extra_smt_checks += 1;
            verify_dense_output_coverage_qf_lia(
                out_name,
                bc,
                &store_sites,
                lowered,
                launch,
                mode,
                timeout_ms,
                &mut failures,
                &mut inconclusives,
            );
        }
    }

    FunctionalOutcome {
        failures,
        inconclusives,
        extra_smt_checks,
    }
}

fn node_out_name(n: &TensorNode) -> &str {
    match n {
        TensorNode::Pointwise { out, .. }
        | TensorNode::Reduce { out, .. }
        | TensorNode::Contract { out, .. }
        | TensorNode::Dequant { out, .. }
        | TensorNode::Attention { out, .. }
        | TensorNode::CausalConv1d { out, .. }
        | TensorNode::Gather { out, .. } => out.as_str(),
    }
}

fn resolve_static_dim(tok: &str, spec: &OpSpec) -> Option<u64> {
    if let Ok(v) = tok.trim().parse::<u64>() {
        return Some(v);
    }
    spec.dims.get(tok.trim()).and_then(|b| b.eq)
}

fn check_inputs_read(
    inputs: &[String],
    param_inputs: &BTreeSet<&str>,
    read_names: &BTreeSet<&str>,
    failures: &mut Vec<FailureDiagnostic>,
) {
    for inp in inputs {
        if param_inputs.contains(inp.as_str()) && !read_names.contains(inp.as_str()) {
            failures.push(FailureDiagnostic {
                domain: Domain::Functional,
                code: "UnusedSpecInput".to_string(),
                line: 1,
                message: format!(
                    "OpSpec input buffer `{inp}` is referenced by math DAG but never loaded in PTX"
                ),
                witness: BTreeMap::new(),
            });
        }
    }
}

enum MatchVerdict {
    Matched,
    Opaque(String),
    Mismatch(String),
}

fn infer_tensor_cols(
    name: &str,
    nodes_by_out: &BTreeMap<&str, &TensorNode>,
    spec: &OpSpec,
    depth: usize,
) -> Option<u64> {
    if depth > 16 {
        return None;
    }
    if let Some(w) = spec.params.iter().find_map(|p| match p {
        ParamSpec::Buffer {
            name: bn, shape, ..
        } if bn == name => shape.last().and_then(|t| resolve_static_dim(t, spec)),
        _ => None,
    }) {
        return Some(w);
    }
    match nodes_by_out.get(name)? {
        TensorNode::Pointwise { inputs, .. } => inputs
            .iter()
            .filter_map(|inp| infer_tensor_cols(inp, nodes_by_out, spec, depth + 1))
            .max(),
        _ => None,
    }
}

fn build_expected_at(
    name: &str,
    dst_row: &LinKey,
    dst_col: &LinKey,
    nodes_by_out: &BTreeMap<&str, &TensorNode>,
    spec: &OpSpec,
) -> AlgExpr {
    let Some(&node) = nodes_by_out.get(name) else {
        let row = if is_single_row_broadcast_buf(name, spec) {
            LinKey::const_val(0)
        } else {
            dst_row.clone()
        };
        return AlgExpr::Load {
            buf: name.to_string(),
            row,
            col: dst_col.clone(),
            width_bytes: 0,
        };
    };
    match node {
        TensorNode::Pointwise {
            func,
            inputs,
            const_f64,
            ..
        } => {
            let e0 = inputs
                .first()
                .map(|s| build_expected_at(s, dst_row, dst_col, nodes_by_out, spec))
                .unwrap_or_else(|| AlgExpr::Opaque("missing input 0".to_string()));
            let e1 = inputs
                .get(1)
                .map(|s| build_expected_at(s, dst_row, dst_col, nodes_by_out, spec))
                .unwrap_or_else(|| AlgExpr::Opaque("missing input 1".to_string()));
            match func {
                PointwiseOp::Add => mk_add(e0, e1),
                PointwiseOp::Sub => mk_sub(e0, e1),
                PointwiseOp::Mul => mk_mul(e0, e1),
                PointwiseOp::Div => mk_div(e0, e1),
                PointwiseOp::Max => mk_max(e0, e1),
                PointwiseOp::Min => mk_min(e0, e1),
                PointwiseOp::Rsqrt => AlgExpr::Unary(UnOp::Rsqrt, Box::new(e0)),
                PointwiseOp::Exp => AlgExpr::Unary(UnOp::Exp, Box::new(e0)),
                PointwiseOp::Tanh => AlgExpr::Unary(UnOp::Tanh, Box::new(e0)),
                PointwiseOp::Silu => AlgExpr::Unary(UnOp::Silu, Box::new(e0)),
                PointwiseOp::CastBf16 => AlgExpr::Unary(UnOp::CastBf16, Box::new(e0)),
                PointwiseOp::Scale => {
                    mk_mul(e0, AlgExpr::const_f32(const_f64.unwrap_or(1.0) as f32))
                }
                PointwiseOp::Softcap => {
                    let cap = const_f64.unwrap_or(1.0) as f32;
                    mk_mul(
                        AlgExpr::const_f32(cap),
                        AlgExpr::Unary(UnOp::Tanh, Box::new(mk_div(e0, AlgExpr::const_f32(cap)))),
                    )
                }
            }
        }
        TensorNode::Gather { table, indices, .. } => AlgExpr::Gather {
            table: table.clone(),
            indices: indices.clone(),
            row: dst_row.clone(),
            col: dst_col.clone(),
        },
        TensorNode::Reduce {
            input, kind, eps, ..
        } => {
            let base = build_expected_at(input, dst_row, dst_col, nodes_by_out, spec);
            let width = infer_tensor_cols(input, nodes_by_out, spec, 0);
            let red = AlgExpr::Reduce {
                kind: match kind {
                    ReduceKind::Sum => ReduceAlg::Sum,
                    ReduceKind::Max => ReduceAlg::Max,
                    ReduceKind::MeanSq => ReduceAlg::MeanSq,
                },
                base: Box::new(base),
                reduced_var: None,
                width,
            };
            if matches!(kind, ReduceKind::MeanSq)
                && let Some(ep) = eps
            {
                mk_add(red, AlgExpr::const_f32(*ep as f32))
            } else {
                red
            }
        }
        TensorNode::Dequant {
            codes,
            scales,
            format,
            tensor_scale,
            ..
        } => AlgExpr::Dequant {
            codes: Box::new(AlgExpr::Load {
                buf: codes.clone(),
                row: LinKey::const_val(0),
                col: LinKey::const_val(0),
                width_bytes: 0,
            }),
            scales: Box::new(AlgExpr::Load {
                buf: scales.clone(),
                row: LinKey::const_val(0),
                col: LinKey::const_val(0),
                width_bytes: 0,
            }),
            format: *format,
            tensor_scale: tensor_scale.as_ref().map(|ts| {
                Box::new(AlgExpr::Load {
                    buf: ts.clone(),
                    row: LinKey::const_val(0),
                    col: LinKey::const_val(0),
                    width_bytes: 0,
                })
            }),
        },
        TensorNode::Contract { lhs, rhs, .. } => {
            let l = build_expected_at(lhs, dst_row, dst_col, nodes_by_out, spec);
            let r = build_expected_at(rhs, dst_row, dst_col, nodes_by_out, spec);
            AlgExpr::Contract {
                lhs: Box::new(l),
                rhs: Box::new(r),
            }
        }
        TensorNode::CausalConv1d {
            state_inout,
            input,
            weight,
            scale,
            ..
        } => AlgExpr::CausalConvOut {
            state: state_inout.clone(),
            input: input.clone(),
            weight: weight.clone(),
            scale_bits: (*scale as f32).to_bits(),
        },
        TensorNode::Attention { q, k, v, scale, .. } => AlgExpr::AttentionOut {
            q: q.clone(),
            k: k.clone(),
            v: v.clone(),
            scale_bits: (*scale as f32).to_bits(),
        },
    }
}

fn check_stored_matches_node(
    actual: &AlgExpr,
    dst_row: &LinKey,
    dst_col: &LinKey,
    node: &TensorNode,
    nodes_by_out: &BTreeMap<&str, &TensorNode>,
    spec: &OpSpec,
    vars: &VarTable,
) -> MatchVerdict {
    if let Some(reason) = actual.has_opaque() {
        return MatchVerdict::Opaque(reason.to_string());
    }
    let expected = build_expected_at(node_out_name(node), dst_row, dst_col, nodes_by_out, spec);
    if alg_matches(actual, &expected, dst_row, dst_col, spec, vars) {
        MatchVerdict::Matched
    } else {
        MatchVerdict::Mismatch(format!("disagrees with OpSpec `{expected}`"))
    }
}

fn atomic_var_key(vars: &VarTable, name: &str) -> Option<LinKey> {
    let id = vars.id_of(name)?;
    Some(LinKey::var(id).normalize_atomic(vars))
}

fn alg_matches(
    actual: &AlgExpr,
    expected: &AlgExpr,
    dst_row: &LinKey,
    dst_col: &LinKey,
    spec: &OpSpec,
    vars: &VarTable,
) -> bool {
    if expr_equal_approx(actual, expected) {
        return true;
    }
    match (actual, expected) {
        (AlgExpr::ConstF32(a), AlgExpr::ConstF32(b)) => {
            approx_f32(f32::from_bits(*a), f32::from_bits(*b))
        }
        (AlgExpr::Unary(o1, a1), AlgExpr::Unary(o2, a2)) => {
            o1 == o2 && alg_matches(a1, a2, dst_row, dst_col, spec, vars)
        }
        (AlgExpr::Binary(o1, a1, b1), AlgExpr::Binary(o2, a2, b2)) if o1 == o2 => match o1 {
            BinOp::Add | BinOp::Mul | BinOp::Max | BinOp::Min => {
                (alg_matches(a1, a2, dst_row, dst_col, spec, vars)
                    && alg_matches(b1, b2, dst_row, dst_col, spec, vars))
                    || (alg_matches(a1, b2, dst_row, dst_col, spec, vars)
                        && alg_matches(b1, a2, dst_row, dst_col, spec, vars))
            }
            BinOp::Sub | BinOp::Div => {
                alg_matches(a1, a2, dst_row, dst_col, spec, vars)
                    && alg_matches(b1, b2, dst_row, dst_col, spec, vars)
            }
        },
        // Full `PartialReduce` promotes to `Reduce` ONLY when `covered_mask == width - 1`
        // AND the reduced base indexes unit-stride along the bound reduction variable!
        (
            AlgExpr::PartialReduce {
                kind: k1,
                base: a_base,
                reduced_var,
                covered_mask,
            },
            AlgExpr::Reduce {
                kind: k2,
                base: e_base,
                width: Some(w),
                ..
            },
        ) if k1 == k2 && w.is_power_of_two() && u64::from(*covered_mask) == *w - 1 => {
            let Some(rv) = reduced_var else {
                return false;
            };
            let basis = LinKey::var(*rv).normalize_atomic(vars);
            match_reduced_base(a_base, e_base, &basis, dst_row, vars)
        }
        (
            AlgExpr::Reduce {
                kind: k1,
                base: a_base,
                reduced_var,
                width: aw,
            },
            AlgExpr::Reduce {
                kind: k2,
                base: e_base,
                width: ew,
                ..
            },
        ) if k1 == k2 => {
            let width_ok = match (aw, ew) {
                (Some(a), Some(e)) => a == e,
                (None, None) => true,
                _ => false,
            };
            let Some(rv) = reduced_var else {
                return false;
            };
            let basis = LinKey::var(*rv).normalize_atomic(vars);
            width_ok && match_reduced_base(a_base, e_base, &basis, dst_row, vars)
        }
        // `MeanSq`: requires EXACT `1.0 / width` (no arbitrary `(0, 1]` constant!)
        // AND exact unit-stride reduction along the bound lane/thread/loop variable!
        (
            AlgExpr::Binary(BinOp::Mul, lhs, rhs),
            AlgExpr::Reduce {
                kind: ReduceAlg::MeanSq,
                base: e_base,
                width: Some(w),
                ..
            },
        ) => {
            let inv_w = 1.0_f32 / (*w as f32);
            let check = |sum_e: &AlgExpr, scale_e: &AlgExpr| {
                scale_e.as_f32().is_some_and(|c| approx_f32(c, inv_w))
                    && matches_sum_of_squares(sum_e, e_base, dst_row, *w, vars)
            };
            check(lhs, rhs) || check(rhs, lhs)
        }
        // Loop-based FMA contraction matching exact `transpose_rhs`!
        (AlgExpr::Contract { lhs: al, rhs: ar }, AlgExpr::Contract { lhs: el, rhs: er }) => {
            extract_contract_k(al, ar, el, er, dst_row, dst_col, spec).is_some()
        }
        // Coordinate-exact MMA accumulator fragment verifying slot `(dst_row, dst_col)`,
        // disjoint contiguous K-tile cover `[0, K)`, and `transpose_rhs == true`.
        (
            AlgExpr::MmaAccFrag {
                lhs: al,
                rhs: ar,
                m_base,
                n_base,
                k_ranges,
                slot,
            },
            AlgExpr::Contract { lhs: el, rhs: er },
        ) => match_mma_acc_contract(
            al, ar, m_base, n_base, k_ranges, *slot, el, er, dst_row, dst_col, spec, vars,
        ),
        // `(mma_tile) * tensor_scale` for NVFP4 global tensor scale (checking exact `[0, 0]` load!).
        (AlgExpr::Binary(BinOp::Mul, a, b), AlgExpr::Contract { lhs: el, rhs: er }) => {
            match_scaled_mma_contract(a, b, el, er, dst_row, dst_col, spec, vars)
                || match_scaled_mma_contract(b, a, el, er, dst_row, dst_col, spec, vars)
        }
        // Warp butterfly GEMV contraction (`PartialReduce(Sum, lhs * rhs, mask = K - 1)`).
        (
            AlgExpr::PartialReduce {
                kind: ReduceAlg::Sum,
                base,
                covered_mask,
                ..
            },
            AlgExpr::Contract { lhs: el, rhs: er },
        ) => match_warp_contract(base, *covered_mask, el, er, dst_row, dst_col, spec, vars),
        // 2-CTA Split-K Cluster DSMEM GEMV contraction (`half_sum[0..K/2] + half_sum[K/2..K]`).
        (AlgExpr::Binary(BinOp::Add, h0, h1), AlgExpr::Contract { lhs: el, rhs: er }) => {
            match_split_k_contract(h0, h1, el, er, dst_row, dst_col, spec, vars)
        }
        // `CausalConv1d`: verify exact tap sum + scale combining `state`, `input`, `weight` (handling guarded `pos >= 1` / `slot != 0` `Select`!).
        (
            actual_e,
            AlgExpr::CausalConvOut {
                state,
                input,
                weight,
                scale_bits,
            },
        ) => match_causal_conv_strict(
            actual_e,
            state,
            input,
            weight,
            f32::from_bits(*scale_bits),
            dst_row,
            dst_col,
        ),
        _ => false,
    }
}

fn match_reduced_base(
    actual_base: &AlgExpr,
    expected_base: &AlgExpr,
    basis_norm: &LinKey,
    dst_row: &LinKey,
    vars: &VarTable,
) -> bool {
    match (actual_base, expected_base) {
        (
            AlgExpr::Load {
                buf: ab,
                row: ar,
                col: ac,
                ..
            },
            AlgExpr::Load { buf: eb, .. },
        ) => {
            let col_ok = ac.normalize_atomic(vars).sub(basis_norm).as_const() == Some(0);
            ab == eb && ar == dst_row && col_ok
        }
        (AlgExpr::Binary(o1, a1, b1), AlgExpr::Binary(o2, a2, b2)) if o1 == o2 => {
            match_reduced_base(a1, a2, basis_norm, dst_row, vars)
                && match_reduced_base(b1, b2, basis_norm, dst_row, vars)
        }
        (AlgExpr::Unary(o1, a1), AlgExpr::Unary(o2, a2)) if o1 == o2 => {
            match_reduced_base(a1, a2, basis_norm, dst_row, vars)
        }
        _ => false,
    }
}

fn matches_sum_of_squares(
    sum_e: &AlgExpr,
    target_base: &AlgExpr,
    dst_row: &LinKey,
    w: u64,
    vars: &VarTable,
) -> bool {
    let (inner, rv) = match sum_e {
        AlgExpr::PartialReduce {
            kind: ReduceAlg::Sum,
            base,
            reduced_var: Some(rv),
            covered_mask,
        } if w.is_power_of_two() && u64::from(*covered_mask) == w - 1 => (base.as_ref(), *rv),
        AlgExpr::Reduce {
            kind: ReduceAlg::Sum,
            base,
            reduced_var: Some(rv),
            width: Some(aw),
        } if *aw == w => (base.as_ref(), *rv),
        _ => return false,
    };
    let AlgExpr::Binary(BinOp::Mul, a, b) = inner else {
        return false;
    };
    let basis = LinKey::var(rv).normalize_atomic(vars);
    expr_equal_approx(a, b) && match_reduced_base(a, target_base, &basis, dst_row, vars)
}

fn match_mma_side(actual: &AlgExpr, expected: &AlgExpr) -> bool {
    match (actual, expected) {
        (AlgExpr::Load { buf: a, .. }, AlgExpr::Load { buf: e, .. }) => a == e,
        (
            AlgExpr::Dequant {
                codes: ac,
                scales: as_,
                format: af,
                tensor_scale: ats,
            },
            AlgExpr::Dequant {
                codes: ec,
                scales: es,
                format: ef,
                tensor_scale: ets,
            },
        ) => {
            af == ef
                && match_mma_side(ac, ec)
                && match_mma_side(as_, es)
                && match (ats, ets) {
                    (None, None) => true,
                    (Some(x), Some(y)) => match_mma_side(x, y),
                    _ => false,
                }
        }
        _ => false,
    }
}

fn is_single_row_broadcast_buf(name: &str, spec: &OpSpec) -> bool {
    spec.params.iter().any(|p| match p {
        ParamSpec::Buffer {
            name: bn, shape, ..
        } if bn == name => {
            shape.len() == 1
                || (shape.len() == 2
                    && shape.first().and_then(|t| resolve_static_dim(t, spec)) == Some(1))
        }
        _ => false,
    })
}

fn contract_k_width(el: &AlgExpr, spec: &OpSpec) -> Option<u64> {
    let buf = match el {
        AlgExpr::Load { buf, .. } => buf.as_str(),
        AlgExpr::Dequant { codes, .. } => match codes.as_ref() {
            AlgExpr::Load { buf, .. } => buf.as_str(),
            _ => return None,
        },
        _ => return None,
    };
    spec.params.iter().find_map(|p| match p {
        ParamSpec::Buffer {
            name: bn, shape, ..
        } if bn == buf => shape.last().and_then(|t| resolve_static_dim(t, spec)),
        _ => None,
    })
}

fn k_ranges_cover_exact(ranges: &BTreeSet<(i64, i64)>, expected_k: i64) -> bool {
    if expected_k <= 0 || ranges.is_empty() {
        return false;
    }
    let mut cursor = 0i64;
    for &(lo, hi) in ranges {
        if lo != cursor || hi <= lo {
            return false;
        }
        cursor = hi;
    }
    cursor == expected_k
}

#[allow(clippy::too_many_arguments)]
fn match_mma_acc_contract(
    al: &AlgExpr,
    ar: &AlgExpr,
    m_base: &LinKey,
    n_base: &LinKey,
    k_ranges: &BTreeSet<(i64, i64)>,
    slot: u8,
    el: &AlgExpr,
    er: &AlgExpr,
    dst_row: &LinKey,
    dst_col: &LinKey,
    spec: &OpSpec,
    vars: &VarTable,
) -> bool {
    let transpose_rhs = spec
        .math
        .iter()
        .find_map(|n| match n {
            TensorNode::Contract { transpose_rhs, .. } => Some(*transpose_rhs),
            _ => None,
        })
        .unwrap_or(false);
    if !transpose_rhs || slot >= 4 {
        return false;
    }
    if !match_mma_side(al, el) || !match_mma_side(ar, er) {
        return false;
    }
    let Some(k_units) = contract_k_width(el, spec).and_then(|k| i64::try_from(k).ok()) else {
        return false;
    };
    if !k_ranges_cover_exact(k_ranges, k_units) {
        return false;
    }
    let Some(gid) = atomic_var_key(vars, "lane_group") else {
        return false;
    };
    let Some(b1) = atomic_var_key(vars, "lane_bit1") else {
        return false;
    };
    let Some(b0) = atomic_var_key(vars, "lane_bit0") else {
        return false;
    };
    let tid4 = b1.scale(2).add(&b0);
    let exp_row = m_base
        .normalize_atomic(vars)
        .add(&gid)
        .add_const(if slot >= 2 { 8 } else { 0 });
    let exp_col = n_base
        .normalize_atomic(vars)
        .add(&tid4.scale(2))
        .add_const(i64::from(slot % 2));
    dst_row.normalize_atomic(vars) == exp_row && dst_col.normalize_atomic(vars) == exp_col
}

#[allow(clippy::too_many_arguments)]
fn match_scaled_mma_contract(
    cand: &AlgExpr,
    scale_cand: &AlgExpr,
    el: &AlgExpr,
    er: &AlgExpr,
    dst_row: &LinKey,
    dst_col: &LinKey,
    spec: &OpSpec,
    vars: &VarTable,
) -> bool {
    let AlgExpr::MmaAccFrag {
        lhs: al,
        rhs: ar,
        m_base,
        n_base,
        k_ranges,
        slot,
    } = cand
    else {
        return false;
    };
    let AlgExpr::Load {
        buf: ts_buf,
        row: ts_row,
        col: ts_col,
        width_bytes: ts_w,
    } = scale_cand
    else {
        return false;
    };
    if *ts_w != 4 || ts_row.as_const() != Some(0) || ts_col.as_const() != Some(0) {
        return false;
    }
    let check_side = |e_side: &AlgExpr, is_lhs: bool| {
        if let AlgExpr::Dequant {
            codes,
            scales,
            format,
            tensor_scale: Some(ts),
        } = e_side
            && matches!(ts.as_ref(), AlgExpr::Load { buf, .. } if buf == ts_buf)
        {
            let stripped = AlgExpr::Dequant {
                codes: codes.clone(),
                scales: scales.clone(),
                format: *format,
                tensor_scale: None,
            };
            let (new_el, new_er) = if is_lhs {
                (&stripped, er)
            } else {
                (el, &stripped)
            };
            return match_mma_acc_contract(
                al, ar, m_base, n_base, k_ranges, *slot, new_el, new_er, dst_row, dst_col, spec,
                vars,
            );
        }
        false
    };
    check_side(el, true) || check_side(er, false)
}

#[allow(clippy::too_many_arguments)]
fn match_warp_contract(
    base: &AlgExpr,
    covered_mask: u32,
    el: &AlgExpr,
    er: &AlgExpr,
    dst_row: &LinKey,
    dst_col: &LinKey,
    spec: &OpSpec,
    vars: &VarTable,
) -> bool {
    let width = u64::from(covered_mask).saturating_add(1);
    if !width.is_power_of_two() || contract_k_width(el, spec) != Some(width) {
        return false;
    }
    let AlgExpr::Binary(BinOp::Mul, al, ar) = base else {
        return false;
    };
    let Some(k_col) = extract_contract_k(al, ar, el, er, dst_row, dst_col, spec) else {
        return false;
    };
    let Some(lane_basis) = atomic_var_key(vars, "laneid") else {
        return false;
    };
    k_col.normalize_atomic(vars).sub(&lane_basis).as_const() == Some(0)
}

#[allow(clippy::too_many_arguments)]
fn match_split_k_contract(
    h0: &AlgExpr,
    h1: &AlgExpr,
    el: &AlgExpr,
    er: &AlgExpr,
    dst_row: &LinKey,
    dst_col: &LinKey,
    spec: &OpSpec,
    vars: &VarTable,
) -> bool {
    let (
        AlgExpr::PartialReduce {
            kind: ReduceAlg::Sum,
            base: b0,
            covered_mask: m0,
            ..
        },
        AlgExpr::PartialReduce {
            kind: ReduceAlg::Sum,
            base: b1,
            covered_mask: m1,
            ..
        },
    ) = (h0, h1)
    else {
        return false;
    };
    if m0 != m1 {
        return false;
    }
    let half_k = u64::from(*m0).saturating_add(1);
    if !half_k.is_power_of_two() || contract_k_width(el, spec) != Some(half_k.saturating_mul(2)) {
        return false;
    }
    let (AlgExpr::Binary(BinOp::Mul, a0l, a0r), AlgExpr::Binary(BinOp::Mul, a1l, a1r)) =
        (b0.as_ref(), b1.as_ref())
    else {
        return false;
    };
    let Some(lane_basis) = atomic_var_key(vars, "laneid") else {
        return false;
    };
    let (Some(k0), Some(k1)) = (
        extract_contract_k(a0l, a0r, el, er, dst_row, dst_col, spec),
        extract_contract_k(a1l, a1r, el, er, dst_row, dst_col, spec),
    ) else {
        return false;
    };
    // Require exact unit-stride lane indexing with disjoint half-K offsets `{0, half_k}`!
    let Some(o0) = k0.normalize_atomic(vars).sub(&lane_basis).as_const() else {
        return false;
    };
    let Some(o1) = k1.normalize_atomic(vars).sub(&lane_basis).as_const() else {
        return false;
    };
    let hk = half_k as i64;
    (o0 == 0 && o1 == hk) || (o0 == hk && o1 == 0)
}

fn extract_contract_k(
    al: &AlgExpr,
    ar: &AlgExpr,
    el: &AlgExpr,
    er: &AlgExpr,
    dst_row: &LinKey,
    dst_col: &LinKey,
    spec: &OpSpec,
) -> Option<LinKey> {
    let transpose_rhs = spec
        .math
        .iter()
        .find_map(|n| match n {
            TensorNode::Contract { transpose_rhs, .. } => Some(*transpose_rhs),
            _ => None,
        })
        .unwrap_or(false);
    let check_pair = |lhs_a: &AlgExpr, rhs_a: &AlgExpr| -> Option<LinKey> {
        let (
            AlgExpr::Load {
                buf: lb,
                row: lr,
                col: lc,
                ..
            },
            AlgExpr::Load {
                buf: rb,
                row: rr,
                col: rc,
                ..
            },
            AlgExpr::Load { buf: elb, .. },
            AlgExpr::Load { buf: erb, .. },
        ) = (lhs_a, rhs_a, el, er)
        else {
            return None;
        };
        if lb != elb || rb != erb || lr != dst_row {
            return None;
        }
        let ok = if transpose_rhs {
            rr == dst_col && rc == lc
        } else {
            rc == dst_col && rr == lc
        };
        ok.then(|| lc.clone())
    };
    check_pair(al, ar).or_else(|| check_pair(ar, al))
}

/// Strictly verifies a `CausalConv1d` tap-sum expression: must be a weighted sum of
/// `weight[col, hist] * input[row, col]` plus history tap(s) `weight[col, k] * state[slot, col]`
/// (guarded by `Select` on `pos`/`slot`), multiplied by `scale` when `scale != 1.0`!
fn match_causal_conv_strict(
    actual: &AlgExpr,
    state_name: &str,
    input_name: &str,
    weight_name: &str,
    expected_scale: f32,
    dst_row: &LinKey,
    dst_col: &LinKey,
) -> bool {
    // Strip outer `* scale` if `scale != 1.0`.
    let core = if approx_f32(expected_scale, 1.0) {
        actual
    } else {
        match actual {
            AlgExpr::Binary(BinOp::Mul, a, b) => {
                if a.as_f32().is_some_and(|c| approx_f32(c, expected_scale)) {
                    b.as_ref()
                } else if b.as_f32().is_some_and(|c| approx_f32(c, expected_scale)) {
                    a.as_ref()
                } else {
                    return false;
                }
            }
            _ => return false,
        }
    };

    // Flatten additive terms and require BOTH:
    // (1) current-token tap `weight[dst_col, *] * input[dst_row, dst_col]`
    // (2) history tap `weight[dst_col, *] * state[slot, dst_col]` (optionally wrapped in a zero-pad `Select`).
    let mut terms = Vec::new();
    collect_add_terms(core, &mut terms);
    let mut has_cur_tap = false;
    let mut has_hist_tap = false;

    for term in terms {
        let unwrapped = unwrap_zero_select(term);
        if let AlgExpr::Binary(BinOp::Mul, a, b) = unwrapped {
            let check_tap = |w: &AlgExpr, v: &AlgExpr| {
                let w_ok = matches!(w, AlgExpr::Load { buf, row, .. } if buf == weight_name && row == dst_col);
                if !w_ok {
                    return (false, false);
                }
                let v_unw = unwrap_zero_select(v);
                let cur = matches!(v_unw, AlgExpr::Load { buf, row, col, .. } if buf == input_name && row == dst_row && col == dst_col);
                let hist = matches!(
                    v_unw,
                    AlgExpr::Load { buf, col, .. } | AlgExpr::Gather { table: buf, col, .. }
                        if buf == state_name && col == dst_col
                );
                (cur, hist)
            };
            let (c1, h1) = check_tap(a, b);
            let (c2, h2) = check_tap(b, a);
            has_cur_tap |= c1 || c2;
            has_hist_tap |= h1 || h2;
        }
    }
    has_cur_tap && has_hist_tap
}

fn collect_add_terms<'a>(e: &'a AlgExpr, out: &mut Vec<&'a AlgExpr>) {
    match e {
        AlgExpr::Binary(BinOp::Add, a, b) => {
            collect_add_terms(a, out);
            collect_add_terms(b, out);
        }
        AlgExpr::Select { t_val, f_val, .. } => {
            // If a branch adds history tap conditionally (`slot != 0 ? (cur + hist) : cur`), inspect the active branch.
            if matches!(f_val.as_f32(), Some(v) if v == 0.0) {
                collect_add_terms(t_val, out);
            } else if matches!(t_val.as_f32(), Some(v) if v == 0.0) {
                collect_add_terms(f_val, out);
            } else {
                collect_add_terms(t_val, out);
                collect_add_terms(f_val, out);
            }
        }
        other => out.push(other),
    }
}

fn unwrap_zero_select(e: &AlgExpr) -> &AlgExpr {
    match e {
        AlgExpr::Select { t_val, f_val, .. } => {
            if f_val.as_f32() == Some(0.0) {
                unwrap_zero_select(t_val)
            } else if t_val.as_f32() == Some(0.0) {
                unwrap_zero_select(f_val)
            } else {
                e
            }
        }
        _ => e,
    }
}

// --- Structured CFG Lifting over Shared SiteLoweringTable ---

fn walk_region(
    cfg: &Cfg<'_>,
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

        if let Some(loop_nodes) = cfg.loops.get(&cur)
            && !active_loops.contains(&cur)
        {
            if let Some((_wait, exit_bb)) = match_mbarrier_spin_loop(cfg, cur, loop_nodes) {
                for s in state.smem.values_mut() {
                    s.mark_synced();
                }
                cur = exit_bb;
                continue;
            }
            let Some(exit_bb) =
                lift_canonical_loop(cfg, cur, loop_nodes, active_loops, state, ctx, depth)
            else {
                ctx.budget_exhausted = true;
                return false;
            };
            cur = exit_bb;
            continue;
        }

        let bb = &cfg.blocks[cur];
        for inst in &bb.insts {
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
                // Explicit `Select` preserves BOTH branches soundly (never erases `0.0` or `-Inf`!).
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
                // Register written on only ONE branch is undefined on the sibling branch -> Opaque!
                regs.insert(
                    k.clone(),
                    RegState::opaque(format!("register `{k}` defined on only one branch")),
                );
            }
            (None, None) => {}
        }
    }

    // Shared memory:
    // - Single-thread `ElectOne` producers (`ConstSlots`, `ClusterSlotMap`) written on one branch
    //   while `pre` was unwritten are preserved across the `if (tid == 0)` join.
    // - Tree-reduction `ThreadArray1D` slice updates narrow `valid_lt` to the writer's proven upper bound.
    // - Half-tile `MmaTileA` staging (`lane < 16` vs `lane >= 16`) merges ONLY when `(buf, m_base,
    //   k_base, dst_offset, swizzle)` are identical and the two branches populate `has_lo` and `has_hi`.
    // - Any other divergent or partial shared-memory write fails closed as `Opaque`.
    let mut smem = BTreeMap::new();
    let mut skeys = BTreeSet::new();
    skeys.extend(a.smem.keys());
    skeys.extend(b.smem.keys());
    for &rid in &skeys {
        let pre_entry = pre.smem.get(&rid);
        match (a.smem.get(&rid), b.smem.get(&rid)) {
            (
                Some(
                    sa @ (SmemRegionContent::ConstSlots { .. }
                    | SmemRegionContent::ClusterSlotMap { .. }),
                ),
                None,
            ) if pre_entry.is_none() => {
                smem.insert(rid, sa.clone());
            }
            (
                None,
                Some(
                    sb @ (SmemRegionContent::ConstSlots { .. }
                    | SmemRegionContent::ClusterSlotMap { .. }),
                ),
            ) if pre_entry.is_none() => {
                smem.insert(rid, sb.clone());
            }
            (Some(sa), Some(sb)) => {
                if sa == sb {
                    smem.insert(rid, sa.clone());
                } else if pre_entry == Some(sb)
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
                    smem.insert(
                        rid,
                        SmemRegionContent::ThreadArray1D {
                            writer_var: *writer_var,
                            stride_bytes: *stride_bytes,
                            base_bytes: *base_bytes,
                            expr: expr.clone(),
                            valid_lt: narrowed,
                            synced: *synced,
                        },
                    );
                } else if pre_entry == Some(sa)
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
                    smem.insert(
                        rid,
                        SmemRegionContent::ThreadArray1D {
                            writer_var: *writer_var,
                            stride_bytes: *stride_bytes,
                            base_bytes: *base_bytes,
                            expr: expr.clone(),
                            valid_lt: narrowed,
                            synced: *synced,
                        },
                    );
                } else if let (
                    SmemRegionContent::MmaTileA {
                        buf: ba,
                        m_base: ma,
                        k_base: ka,
                        dst_offset: oa,
                        swizzle: swa,
                        has_lo: lo_a,
                        has_hi: hi_a,
                        synced: sync_a,
                    },
                    SmemRegionContent::MmaTileA {
                        buf: bb,
                        m_base: mb,
                        k_base: kb,
                        dst_offset: ob,
                        swizzle: swb,
                        has_lo: lo_b,
                        has_hi: hi_b,
                        synced: sync_b,
                    },
                ) = (sa, sb)
                    && ba == bb
                    && ma == mb
                    && ka == kb
                    && oa == ob
                    && swa == swb
                {
                    smem.insert(
                        rid,
                        SmemRegionContent::MmaTileA {
                            buf: ba.clone(),
                            m_base: ma.clone(),
                            k_base: *ka,
                            dst_offset: oa.clone(),
                            swizzle: *swa,
                            has_lo: *lo_a || *lo_b,
                            has_hi: *hi_a || *hi_b,
                            synced: *sync_a && *sync_b,
                        },
                    );
                } else {
                    smem.insert(
                        rid,
                        SmemRegionContent::Opaque(format!("divergent smem writes on region#{rid}")),
                    );
                }
            }
            _ => {
                smem.insert(
                    rid,
                    SmemRegionContent::Opaque(format!("partial smem write on region#{rid}")),
                );
            }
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
        known_preds: pre.known_preds.clone(),
        known_cmps: pre.known_cmps.clone(),
        pred_cmps,
    }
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

fn cmp_implies_other(known: &CmpKey, other: &CmpKey) -> Option<bool> {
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

fn lift_canonical_loop(
    cfg: &Cfg<'_>,
    header: usize,
    loop_nodes: &BTreeSet<usize>,
    active_loops: &BTreeSet<usize>,
    state: &mut LiftState,
    ctx: &mut LiftCtx<'_>,
    depth: usize,
) -> Option<usize> {
    let hdr_meta = ctx.lowered.sites.loop_headers.get(&header)?;
    let body_entry = hdr_meta.body_entry;
    let exit_bb = hdr_meta.exit_bb;

    let mut inner_loops = active_loops.clone();
    inner_loops.insert(header);

    // Determine exact verified loop trip count / covered dimension from `LoopHeaderMeta`.
    let trip_info = extract_loop_trip_info(hdr_meta, &ctx.lowered.var_table, ctx.spec);

    let pre = state.clone();
    let mut probe_ctx = LiftCtx {
        lowered: ctx.lowered,
        spec: ctx.spec,
        buffer_cols: ctx.buffer_cols.clone(),
        stores: BTreeMap::new(),
        int_load_bufs: ctx.int_load_bufs.clone(),
        budget_exhausted: false,
    };

    // Iteration 1 and 2 over loop body (with stores suppressed in probe_ctx).
    let mut s1 = pre.clone();
    let _ = walk_region(
        cfg,
        body_entry,
        Some(header),
        &inner_loops,
        &mut s1,
        &mut probe_ctx,
        depth + 1,
    );
    let mut s2 = s1.clone();
    let _ = walk_region(
        cfg,
        body_entry,
        Some(header),
        &inner_loops,
        &mut s2,
        &mut probe_ctx,
        depth + 1,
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
                // Verify loop trip bound covers full K dimension when contracting in a loop!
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

        // Additive recurrence: `r2 == Add(r1, step)` — NEVER drop Opaque from `r1` or `step`!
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

        // Arbitrary unliftable loop recurrence -> fail closed as Opaque!
        next_state.regs.insert(
            reg.clone(),
            RegState::opaque(format!("unliftable loop recurrence on `{reg}`")),
        );
    }

    // If loop body itself writes global outputs, capture those stores with the converged loop state.
    if !probe_ctx.stores.is_empty() {
        let mut s_store = next_state.clone();
        let _ = walk_region(
            cfg,
            body_entry,
            Some(header),
            &inner_loops,
            &mut s_store,
            ctx,
            depth + 1,
        );
    }

    let _ = loop_nodes;
    *state = next_state;
    Some(exit_bb)
}

/// Extracts `(iv_var_id, optional_static_trip_width)` ONLY when the loop starts at `0` with
/// `step > 0` and tests `iv < limit` (verifying full range `0..limit`!).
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
        // Match `iv < limit` (`cond.lhs == iv`, `cond.op == Lt`).
        let lhs_is_iv = cond.lhs.constant == 0
            && cond.lhs.terms.len() == 1
            && cond.lhs.terms[0].var_id == *iv_id
            && cond.lhs.terms[0].coeff == 1;
        if lhs_is_iv && cond.op == CmpOp::Lt {
            if let Some(c) = expr_as_const(&cond.rhs)
                && c > 0
                && c % *step == 0
            {
                return Some((*iv_id, Some(c as u64)));
            }
            if cond.rhs.constant == 0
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
    let AlgExpr::Binary(BinOp::Add, lhs, rhs) = next else {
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
    let AlgExpr::Binary(BinOp::Max, lhs, rhs) = next else {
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
        AlgExpr::Binary(BinOp::Mul, a, b) if a != b => AlgExpr::Contract {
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

fn eval_inst(inst: &PtxInst, state: &mut LiftState, ctx: &mut LiftCtx<'_>, record_stores: bool) {
    let op = inst.opcode.as_str();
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
        "ld" if inst.has_modifier("global") => {
            let Some(site) = ctx.lowered.sites.global_sites.get(&inst.line) else {
                if let Some(Operand::Reg(dst)) = inst.operands.first() {
                    write_reg(dst, RegState::opaque("unlifted global load"), inst, state);
                }
                return;
            };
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
        }
        "st" if inst.has_modifier("global") => {
            if !record_stores {
                return;
            }
            let Some(site) = ctx.lowered.sites.global_sites.get(&inst.line) else {
                return;
            };
            let base_row = state.simplify_linkey_with_cta_eqs(
                &LinKey::from_expr(&site.row),
                &ctx.lowered.var_table,
            );
            let base_col = state.simplify_linkey_with_cta_eqs(
                &LinKey::from_expr(&site.col),
                &ctx.lowered.var_table,
            );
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
                    // Check EVERY vector lane `k in 0..vec_len` distinctly!
                    for (k, it) in items.iter().enumerate() {
                        let raw = state.simplify_with_cta_eqs(
                            &eval_operand(it, state).expr,
                            &ctx.lowered.var_table,
                        );
                        let e = guard_wrap(raw);
                        ctx.stores
                            .entry(site.buf_name.clone())
                            .or_default()
                            .push(RecordedStore {
                                line: inst.line,
                                dst_row: base_row.clone(),
                                dst_col: base_col.add_const((k as i64) * per_item_elems),
                                expr: e,
                            });
                    }
                }
                Some(val_op) => {
                    let raw = state.simplify_with_cta_eqs(
                        &eval_operand(val_op, state).expr,
                        &ctx.lowered.var_table,
                    );
                    let e = guard_wrap(raw);
                    ctx.stores
                        .entry(site.buf_name.clone())
                        .or_default()
                        .push(RecordedStore {
                            line: inst.line,
                            dst_row: base_row,
                            dst_col: base_col,
                            expr: e,
                        });
                }
                None => {}
            }
        }
        "cp" if inst.has_modifier("async")
            && !inst.has_modifier("commit_group")
            && !inst.has_modifier("wait_group")
            && !inst.has_modifier("wait_all") =>
        {
            if let Some(cp) = ctx.lowered.sites.cp_async_sites.get(&inst.line) {
                let off_key = LinKey::from_expr(&cp.dst_byte_offset);
                let vars = &ctx.lowered.var_table;
                if let Some(tile) = try_lift_cp_async_mma_tile_a(cp, &off_key, state, vars) {
                    state.smem.insert(cp.dst_region_id, tile);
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
                        state.smem.insert(
                            cp.dst_region_id,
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
                        state.smem.insert(
                            cp.dst_region_id,
                            SmemRegionContent::Opaque("unrecognized cp.async layout".to_string()),
                        );
                    }
                }
            }
        }
        "st" if inst
            .modifiers
            .iter()
            .any(|m| m == "shared" || m.starts_with("shared::")) =>
        {
            if let Some(sm) = ctx.lowered.sites.shared_sites.get(&inst.line) {
                let off_key = LinKey::from_expr(&sm.byte_offset);
                let vars = &ctx.lowered.var_table;
                // Async cluster stores remain unsynced until `mbarrier.try_wait` + `bar.sync`!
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
                    state.smem.insert(sm.region_id, content);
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
                            state.smem.insert(
                                sm.region_id,
                                SmemRegionContent::ConstSlots {
                                    elem_bytes: elem_b,
                                    slots,
                                    synced,
                                },
                            );
                        } else if let Some(tile) =
                            try_lift_st_shared_v4_mma_tile_a(items, sm, &off_key, state, vars)
                        {
                            state.smem.insert(sm.region_id, tile);
                        } else {
                            state.smem.insert(
                                sm.region_id,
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
                        {
                            state.smem.insert(
                                sm.region_id,
                                SmemRegionContent::ThreadArray1D {
                                    writer_var: v,
                                    stride_bytes: stride,
                                    base_bytes: base,
                                    expr,
                                    valid_lt: None,
                                    synced,
                                },
                            );
                        } else if let Some(c) = off_key.as_const() {
                            let elem_b = i64::from(sm.width_bytes).max(1);
                            let entry = state.smem.entry(sm.region_id).or_insert_with(|| {
                                SmemRegionContent::ConstSlots {
                                    elem_bytes: elem_b,
                                    slots: BTreeMap::new(),
                                    synced,
                                }
                            });
                            if let SmemRegionContent::ConstSlots { slots, .. } = entry {
                                slots.insert(c, expr);
                            } else {
                                *entry =
                                    SmemRegionContent::Opaque("mixed smem store modes".to_string());
                            }
                        } else {
                            state.smem.insert(
                                sm.region_id,
                                SmemRegionContent::Opaque("non-affine smem store".to_string()),
                            );
                        }
                    }
                    None => {}
                }
            }
        }
        "ld" if inst
            .modifiers
            .iter()
            .any(|m| m == "shared" || m.starts_with("shared::")) =>
        {
            let rv = if let Some(sm) = ctx.lowered.sites.shared_sites.get(&inst.line)
                && let Some(content) = state.smem.get(&sm.region_id)
            {
                read_smem_region(content, &LinKey::from_expr(&sm.byte_offset), state)
            } else {
                RegState::opaque("shared load from unwritten region")
            };
            if let Some(Operand::Reg(dst)) = inst.operands.first() {
                write_reg(dst, rv, inst, state);
            }
        }
        "ldmatrix" => {
            let frags: Option<[AlgExpr; 4]> = if let Some(sm) =
                ctx.lowered.sites.shared_sites.get(&inst.line)
                && let Some(SmemRegionContent::MmaTileA {
                    buf,
                    m_base,
                    k_base,
                    dst_offset,
                    swizzle,
                    has_lo: true,
                    has_hi: true,
                    synced: true,
                }) = state.smem.get(&sm.region_id)
                && LinKey::from_expr(&sm.byte_offset) == *dst_offset
                && sm.swizzle.map(|(k, _, rb)| (k, rb)) == *swizzle
            {
                Some([0u8, 1, 2, 3].map(|slot| AlgExpr::LdmatrixFragA {
                    buf: buf.clone(),
                    m_base: m_base.clone(),
                    k_base: *k_base,
                    slot,
                }))
            } else {
                None
            };
            if let Some(Operand::Tuple(items)) = inst.operands.first() {
                for (idx, it) in items.iter().enumerate() {
                    if let Operand::Reg(dst) = it {
                        let rv = match (&frags, items.len()) {
                            (Some(fs), 4) => RegState::from_expr(fs[idx].clone()),
                            _ => RegState::opaque(
                                "ldmatrix missing verified synced MmaTileA or swizzle/offset match",
                            ),
                        };
                        write_reg(dst, rv, inst, state);
                    }
                }
            }
        }
        "bar" | "barrier" => {
            for s in state.smem.values_mut() {
                s.mark_synced();
            }
        }
        "mov" => {
            if let (Some(Operand::Reg(dst)), Some(src)) =
                (inst.operands.first(), inst.operands.get(1))
            {
                let rv = eval_operand(src, state);
                write_reg(dst, rv, inst, state);
            }
        }
        "cvt" => {
            if let (Some(Operand::Reg(dst)), Some(src)) =
                (inst.operands.first(), inst.operands.get(1))
            {
                let sv = eval_operand(src, state);
                // Inspect the exact destination vs source dtype tokens (last 2 type modifiers)!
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
            // NEVER discard `0.0` or `-Inf`! Always preserve explicit `Select(pred, a, b)`.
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
            eval_mma(inst, state, ctx);
        }
        "setp" => {
            if let (Some(Operand::Reg(p)), Some(cmp)) = (
                inst.operands.first(),
                ctx.lowered.sites.setp_cmps.get(&inst.line),
            ) {
                state
                    .pred_cmps
                    .insert(p.clone(), CmpKey::from_linear_cmp(cmp));
                state.known_preds.remove(p);
            }
        }
        "mbarrier" | "fence" | "griddepcontrol" | "elect" | "ret" | "exit" | "bra" | "cvta"
        | "mapa" => {}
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

fn read_smem_region(content: &SmemRegionContent, read_off: &LinKey, state: &LiftState) -> RegState {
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
            // `k * elem_bytes`, invert `read_off = elem_bytes * idx_var` -> `Load(buf, row, idx_var)`!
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
        SmemRegionContent::MmaTileA { .. } => {
            RegState::opaque("scalar ld.shared from MmaTileA region (expected ldmatrix)")
        }
        SmemRegionContent::Opaque(r) => RegState::opaque(r.clone()),
    }
}

/// Folds ONLY genuine cross-lane butterfly XOR or power-of-2 tree reductions (tracking exact
/// `covered_mask` and `reduced_var`; rejects same-lane `x + x` and constant-slot tree adds!).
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

    // 2. Shared-memory tree reduction: `local(tid)` + `peer(tid + d)` where `d` is a power of 2!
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
        // Reject constant expressions that do not actually vary along `var_id`!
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

/// Returns `Some(true)` if `cmp` is exact `laneid < 16`, `Some(false)` if exact `laneid >= 16`.
fn is_lane_lt_16_cmp(cmp: &CmpKey, vars: &VarTable) -> Option<bool> {
    let lane_norm = atomic_var_key(vars, "laneid")?;
    let lhs_n = cmp.lhs.normalize_atomic(vars);
    let rhs_n = cmp.rhs.normalize_atomic(vars);
    if lhs_n == lane_norm && rhs_n.as_const() == Some(16) {
        return match cmp.op {
            CmpOp::Lt => Some(true),
            CmpOp::Ge => Some(false),
            _ => None,
        };
    }
    if rhs_n == lane_norm && lhs_n.as_const() == Some(16) {
        return match cmp.op {
            CmpOp::Gt => Some(true),
            CmpOp::Le => Some(false),
            _ => None,
        };
    }
    None
}

fn try_lift_cp_async_mma_tile_a(
    cp: &crate::ptx::lower::CpAsyncSiteMeta,
    off_key: &LinKey,
    state: &LiftState,
    vars: &VarTable,
) -> Option<SmemRegionContent> {
    if cp.dst_width_bytes != 16 || cp.width_elems != 8 {
        return None;
    }
    let lane_norm = atomic_var_key(vars, "laneid")?;
    let half = state
        .known_cmps
        .iter()
        .find_map(|c| is_lane_lt_16_cmp(c, vars))?;
    let src_row_n = LinKey::from_expr(&cp.src_row).normalize_atomic(vars);
    let src_col_c = LinKey::from_expr(&cp.src_col)
        .normalize_atomic(vars)
        .as_const()?;
    if half {
        let m_base = src_row_n.sub(&lane_norm);
        if !m_base.is_cta_uniform(vars) || src_col_c < 0 {
            return None;
        }
        Some(SmemRegionContent::MmaTileA {
            buf: cp.src_buf_name.clone(),
            m_base,
            k_base: src_col_c,
            dst_offset: off_key.clone(),
            swizzle: cp.dst_swizzle,
            has_lo: true,
            has_hi: false,
            synced: false,
        })
    } else {
        let m_base = src_row_n.sub(&lane_norm).add_const(16);
        let k_base = src_col_c - 8;
        if !m_base.is_cta_uniform(vars) || k_base < 0 {
            return None;
        }
        Some(SmemRegionContent::MmaTileA {
            buf: cp.src_buf_name.clone(),
            m_base,
            k_base,
            dst_offset: off_key.clone(),
            swizzle: cp.dst_swizzle,
            has_lo: false,
            has_hi: true,
            synced: false,
        })
    }
}

fn try_lift_st_shared_v4_mma_tile_a(
    items: &[Operand],
    sm: &crate::ptx::lower::SharedSiteMeta,
    off_key: &LinKey,
    state: &LiftState,
    vars: &VarTable,
) -> Option<SmemRegionContent> {
    if sm.width_bytes != 16 || items.len() != 4 {
        return None;
    }
    let lane_norm = atomic_var_key(vars, "laneid")?;
    let mut tile_key: Option<(String, LinKey, i64)> = None;
    for (k, it) in items.iter().enumerate() {
        let AlgExpr::Select { pred, t_val, f_val } = eval_operand(it, state).expr else {
            return None;
        };
        let (neg, base_p) = match pred.strip_prefix('!') {
            Some(b) => (true, b),
            None => (false, pred.as_str()),
        };
        let base_cmp = state.pred_cmps.get(base_p)?;
        let eff_cmp = if neg {
            base_cmp.negated()
        } else {
            base_cmp.clone()
        };
        let is_lo_true = is_lane_lt_16_cmp(&eff_cmp, vars)?;
        let (lo_e, hi_e) = if is_lo_true {
            (t_val.as_ref(), f_val.as_ref())
        } else {
            (f_val.as_ref(), t_val.as_ref())
        };
        let (
            AlgExpr::Load {
                buf: b_lo,
                row: r_lo,
                col: c_lo,
                width_bytes: 4,
            },
            AlgExpr::Load {
                buf: b_hi,
                row: r_hi,
                col: c_hi,
                width_bytes: 4,
            },
        ) = (lo_e, hi_e)
        else {
            return None;
        };
        if b_lo != b_hi {
            return None;
        }
        let m_lo = r_lo.normalize_atomic(vars).sub(&lane_norm);
        let m_hi = r_hi.normalize_atomic(vars).sub(&lane_norm).add_const(16);
        if m_lo != m_hi || !m_lo.is_cta_uniform(vars) {
            return None;
        }
        let k_lo = c_lo.normalize_atomic(vars).as_const()?;
        let k_hi = c_hi.normalize_atomic(vars).as_const()?;
        let k_base = k_lo - 2 * (k as i64);
        if k_base < 0 || k_hi != k_base + 8 + 2 * (k as i64) {
            return None;
        }
        if let Some((ref eb, ref em, ek)) = tile_key {
            if eb != b_lo || em != &m_lo || ek != k_base {
                return None;
            }
        } else {
            tile_key = Some((b_lo.clone(), m_lo, k_base));
        }
    }
    let (buf, m_base, k_base) = tile_key?;
    Some(SmemRegionContent::MmaTileA {
        buf,
        m_base,
        k_base,
        dst_offset: off_key.clone(),
        swizzle: sm.swizzle.map(|(k, _, rb)| (k, rb)),
        has_lo: true,
        has_hi: true,
        synced: false,
    })
}

fn spec_buf_dtype(name: &str, spec: &OpSpec) -> Option<SpecDType> {
    spec.params.iter().find_map(|p| match p {
        ParamSpec::Buffer {
            name: bn, dtype, ..
        } if bn == name => Some(*dtype),
        _ => None,
    })
}

fn is_zero_zero_scale_selector(op: Option<&Operand>) -> bool {
    matches!(
        op,
        Some(Operand::Tuple(items))
            if items.len() == 2
                && matches!(items[0], Operand::ImmInt(0))
                && matches!(items[1], Operand::ImmInt(0))
    )
}

fn eval_mma(inst: &PtxInst, state: &mut LiftState, ctx: &LiftCtx<'_>) {
    let Some(Operand::Tuple(d_items)) = inst.operands.first() else {
        return;
    };
    let fail_d = |st: &mut LiftState, reason: &str| {
        for it in d_items {
            if let Operand::Reg(r) = it {
                write_reg(r, RegState::opaque(reason), inst, st);
            }
        }
    };

    if d_items.len() != 4 {
        fail_d(state, "mma output tuple must have 4 registers");
        return;
    }
    let (
        Some(Operand::Tuple(a_items)),
        Some(Operand::Tuple(b_items)),
        Some(Operand::Tuple(c_items)),
    ) = (
        inst.operands.get(1),
        inst.operands.get(2),
        inst.operands.get(3),
    )
    else {
        fail_d(state, "mma requires tuple A, B, and C operands");
        return;
    };
    if a_items.len() != 4 || b_items.len() != 2 || c_items.len() != 4 {
        fail_d(state, "mma operand tuple arity mismatch for m16n8");
        return;
    }
    if !inst.has_modifier("row") || !inst.has_modifier("col") {
        fail_d(state, "mma must use canonical .row.col layout");
        return;
    }

    let vars = &ctx.lowered.var_table;
    let (Some(gid), Some(b1), Some(b0)) = (
        atomic_var_key(vars, "lane_group"),
        atomic_var_key(vars, "lane_bit1"),
        atomic_var_key(vars, "lane_bit0"),
    ) else {
        fail_d(state, "missing lane coordinate basis for mma");
        return;
    };
    let tid4 = b1.scale(2).add(&b0);

    // 1. Validate MMA instruction variant and modifier contract.
    let quant_fmt = if inst.modifiers.iter().any(|m| m.contains("mxf4nvf4")) {
        let ok = inst.has_modifier("block_scale")
            && inst.modifiers.iter().any(|m| m == "scale_vec::4X")
            && inst.has_modifier("m16n8k64")
            && inst
                .modifiers
                .iter()
                .filter(|m| m.as_str() == "e2m1")
                .count()
                == 2
            && inst.has_modifier("ue4m3");
        if !ok {
            fail_d(state, "nvfp4 mma modifier mismatch");
            return;
        }
        Some(BlockQuantFormat::Nvfp4Ue4m3B16)
    } else if inst.modifiers.iter().any(|m| m.contains("mxf8f6f4")) {
        let ok = inst.has_modifier("block_scale")
            && inst.modifiers.iter().any(|m| m == "scale_vec::1X")
            && inst.has_modifier("m16n8k32")
            && inst
                .modifiers
                .iter()
                .filter(|m| m.as_str() == "e4m3")
                .count()
                == 2
            && inst.has_modifier("ue8m0");
        if !ok {
            fail_d(state, "mxfp8 mma modifier mismatch");
            return;
        }
        Some(BlockQuantFormat::Mxfp8Ue8m0B32)
    } else {
        let ok = inst.has_modifier("m16n8k16")
            && (inst
                .modifiers
                .iter()
                .filter(|m| m.as_str() == "bf16")
                .count()
                == 2
                || inst
                    .modifiers
                    .iter()
                    .filter(|m| m.as_str() == "f16")
                    .count()
                    == 2);
        if !ok {
            fail_d(
                state,
                "unsupported or malformed non-block-scaled mma modifiers",
            );
            return;
        }
        None
    };

    let (expected_elem_bytes, col_stride_tid4, col_half_step, k_tile_units) = match quant_fmt {
        None => (2u32, 2i64, 8i64, 16i64),
        Some(BlockQuantFormat::Nvfp4Ue4m3B16) | Some(BlockQuantFormat::Mxfp8Ue8m0B32) => {
            (1u32, 4i64, 16i64, 32i64)
        }
    };

    // 2. Verify all 4 A fragment registers (either exact `LdmatrixFragA[0..4]` or exact 4B global Loads).
    let a_exprs: Vec<AlgExpr> = a_items
        .iter()
        .map(|o| eval_operand(o, state).expr)
        .collect();
    let (a_buf, m_base, k_base) =
        if quant_fmt.is_none() && matches!(a_exprs[0], AlgExpr::LdmatrixFragA { .. }) {
            let AlgExpr::LdmatrixFragA {
                buf,
                m_base,
                k_base,
                slot: 0,
            } = &a_exprs[0]
            else {
                fail_d(state, "ldmatrix A fragment slot 0 mismatch");
                return;
            };
            for (idx, e) in a_exprs.iter().enumerate() {
                match e {
                    AlgExpr::LdmatrixFragA {
                        buf: b,
                        m_base: mb,
                        k_base: kb,
                        slot,
                    } if b == buf && mb == m_base && kb == k_base && usize::from(*slot) == idx => {}
                    _ => {
                        fail_d(state, "ldmatrix A fragment tuple order or tile mismatch");
                        return;
                    }
                }
            }
            (buf.clone(), m_base.clone(), *k_base)
        } else {
            let AlgExpr::Load {
                buf,
                row: r0,
                col: c0,
                width_bytes: 4,
            } = &a_exprs[0]
            else {
                fail_d(
                    state,
                    "mma A[0] must be a 4-byte global load or ldmatrix fragment",
                );
                return;
            };
            let m_base = r0.normalize_atomic(vars).sub(&gid);
            if !m_base.is_cta_uniform(vars) {
                fail_d(
                    state,
                    "mma A[0] row does not decompose as m_base + lane_group",
                );
                return;
            }
            let Some(k_base) = c0
                .normalize_atomic(vars)
                .sub(&tid4.scale(col_stride_tid4))
                .as_const()
            else {
                fail_d(
                    state,
                    "mma A[0] col does not decompose as k_base + stride*tid4",
                );
                return;
            };
            if k_base < 0 || k_base % k_tile_units != 0 {
                fail_d(state, "mma A[0] k_base is negative or unaligned to K-tile");
                return;
            }
            let expected_a = [
                (
                    m_base.add(&gid),
                    tid4.scale(col_stride_tid4).add_const(k_base),
                ),
                (
                    m_base.add(&gid).add_const(8),
                    tid4.scale(col_stride_tid4).add_const(k_base),
                ),
                (
                    m_base.add(&gid),
                    tid4.scale(col_stride_tid4)
                        .add_const(k_base + col_half_step),
                ),
                (
                    m_base.add(&gid).add_const(8),
                    tid4.scale(col_stride_tid4)
                        .add_const(k_base + col_half_step),
                ),
            ];
            for (idx, (e, (er, ec))) in a_exprs.iter().zip(&expected_a).enumerate() {
                match e {
                    AlgExpr::Load {
                        buf: b,
                        row,
                        col,
                        width_bytes: 4,
                    } if b == buf
                        && row.normalize_atomic(vars) == *er
                        && col.normalize_atomic(vars) == *ec => {}
                    _ => {
                        fail_d(
                            state,
                            &format!("mma A[{idx}] coordinate/buffer/width mismatch"),
                        );
                        return;
                    }
                }
            }
            (buf.clone(), m_base, k_base)
        };

    // Verify A buffer storage dtype matches MMA format.
    let Some(a_dtype) = spec_buf_dtype(&a_buf, ctx.spec) else {
        fail_d(state, "mma A buffer missing from OpSpec");
        return;
    };
    if a_dtype.elem_bytes() != expected_elem_bytes {
        fail_d(
            state,
            "mma A buffer element width disagrees with instruction",
        );
        return;
    }

    // 3. Verify both B fragment registers (exact 4B global Loads matching A's `k_base`!).
    let b_exprs: Vec<AlgExpr> = b_items
        .iter()
        .map(|o| eval_operand(o, state).expr)
        .collect();
    let AlgExpr::Load {
        buf: b_buf,
        row: br0,
        col: bc0,
        width_bytes: 4,
    } = &b_exprs[0]
    else {
        fail_d(state, "mma B[0] must be a 4-byte global load");
        return;
    };
    let n_base = br0.normalize_atomic(vars).sub(&gid);
    if !n_base.is_cta_uniform(vars) {
        fail_d(
            state,
            "mma B[0] row does not decompose as n_base + lane_group",
        );
        return;
    }
    let expected_b = [
        (
            n_base.add(&gid),
            tid4.scale(col_stride_tid4).add_const(k_base),
        ),
        (
            n_base.add(&gid),
            tid4.scale(col_stride_tid4)
                .add_const(k_base + col_half_step),
        ),
    ];
    if bc0.normalize_atomic(vars) != expected_b[0].1 {
        fail_d(state, "mma B[0] column disagrees with A k_base");
        return;
    }
    for (idx, (e, (er, ec))) in b_exprs.iter().zip(&expected_b).enumerate() {
        match e {
            AlgExpr::Load {
                buf: b,
                row,
                col,
                width_bytes: 4,
            } if b == b_buf
                && row.normalize_atomic(vars) == *er
                && col.normalize_atomic(vars) == *ec => {}
            _ => {
                fail_d(
                    state,
                    &format!("mma B[{idx}] coordinate/buffer/width mismatch"),
                );
                return;
            }
        }
    }
    let Some(b_dtype) = spec_buf_dtype(b_buf, ctx.spec) else {
        fail_d(state, "mma B buffer missing from OpSpec");
        return;
    };
    if b_dtype.elem_bytes() != expected_elem_bytes {
        fail_d(
            state,
            "mma B buffer element width disagrees with instruction",
        );
        return;
    }

    // 4. Construct verified LHS / RHS operands (including exact block-scale provenance & `{0, 0}` selectors).
    let (lhs_op, rhs_op) = if let Some(fmt) = quant_fmt {
        if !is_zero_zero_scale_selector(inst.operands.get(5))
            || !is_zero_zero_scale_selector(inst.operands.get(7))
        {
            fail_d(
                state,
                "block-scaled mma requires exact {0, 0} scale selectors",
            );
            return;
        }
        let (exp_code_dt, exp_scale_dt, exp_scale_w, scale_cols_per_tile) = match fmt {
            BlockQuantFormat::Nvfp4Ue4m3B16 => (SpecDType::E2m1x2, SpecDType::Ue4m3, 4u32, 4i64),
            BlockQuantFormat::Mxfp8Ue8m0B32 => (SpecDType::E4m3, SpecDType::Ue8m0, 1u32, 1i64),
        };
        if a_dtype != exp_code_dt || b_dtype != exp_code_dt {
            fail_d(state, "block-scaled mma code buffer dtype mismatch");
            return;
        }
        let sfa_e = inst
            .operands
            .get(4)
            .map(|o| eval_operand(o, state).expr)
            .unwrap_or_else(|| AlgExpr::Opaque("missing mma sfa".to_string()));
        let sfb_e = inst
            .operands
            .get(6)
            .map(|o| eval_operand(o, state).expr)
            .unwrap_or_else(|| AlgExpr::Opaque("missing mma sfb".to_string()));
        let exp_sfa_row = m_base.add(&gid).add(&b0.scale(8));
        let exp_sfb_row = n_base.add(&gid);
        let exp_scale_col = LinKey::const_val((k_base / 32) * scale_cols_per_tile);
        let AlgExpr::Load {
            buf: sfa_buf,
            row: sfa_row,
            col: sfa_col,
            width_bytes: sfa_w,
        } = &sfa_e
        else {
            fail_d(state, "block-scaled mma sfa must be a global load");
            return;
        };
        if *sfa_w != exp_scale_w
            || spec_buf_dtype(sfa_buf, ctx.spec) != Some(exp_scale_dt)
            || sfa_row.normalize_atomic(vars) != exp_sfa_row
            || sfa_col.normalize_atomic(vars) != exp_scale_col
        {
            fail_d(
                state,
                "block-scaled mma sfa coordinate/dtype/width mismatch",
            );
            return;
        }
        let AlgExpr::Load {
            buf: sfb_buf,
            row: sfb_row,
            col: sfb_col,
            width_bytes: sfb_w,
        } = &sfb_e
        else {
            fail_d(state, "block-scaled mma sfb must be a global load");
            return;
        };
        if *sfb_w != exp_scale_w
            || spec_buf_dtype(sfb_buf, ctx.spec) != Some(exp_scale_dt)
            || sfb_row.normalize_atomic(vars) != exp_sfb_row
            || sfb_col.normalize_atomic(vars) != exp_scale_col
        {
            fail_d(
                state,
                "block-scaled mma sfb coordinate/dtype/width mismatch",
            );
            return;
        }
        let mk_ref = |b: String| AlgExpr::Load {
            buf: b,
            row: LinKey::const_val(0),
            col: LinKey::const_val(0),
            width_bytes: 0,
        };
        (
            AlgExpr::Dequant {
                codes: Box::new(mk_ref(a_buf)),
                scales: Box::new(mk_ref(sfa_buf.clone())),
                format: fmt,
                tensor_scale: None,
            },
            AlgExpr::Dequant {
                codes: Box::new(mk_ref(b_buf.clone())),
                scales: Box::new(mk_ref(sfb_buf.clone())),
                format: fmt,
                tensor_scale: None,
            },
        )
    } else {
        let expected_float_dt = if inst.has_modifier("bf16") {
            SpecDType::Bf16
        } else {
            SpecDType::F16
        };
        if a_dtype != expected_float_dt || b_dtype != expected_float_dt {
            fail_d(state, "mma A/B buffer dtype disagrees with instruction");
            return;
        }
        (
            AlgExpr::Load {
                buf: a_buf,
                row: LinKey::const_val(0),
                col: LinKey::const_val(0),
                width_bytes: 0,
            },
            AlgExpr::Load {
                buf: b_buf.clone(),
                row: LinKey::const_val(0),
                col: LinKey::const_val(0),
                width_bytes: 0,
            },
        )
    };

    // 5. Inspect ALL 4 C accumulator registers (`c[0..4]`) and enforce strictly disjoint K-ranges!
    let c_exprs: Vec<AlgExpr> = c_items
        .iter()
        .map(|o| eval_operand(o, state).expr)
        .collect();
    let new_range = (k_base, k_base + k_tile_units);
    let k_ranges = if c_exprs.iter().all(|e| e.as_f32() == Some(0.0)) {
        let mut s = BTreeSet::new();
        s.insert(new_range);
        s
    } else {
        let AlgExpr::MmaAccFrag {
            lhs: c_lhs,
            rhs: c_rhs,
            m_base: c_m,
            n_base: c_n,
            k_ranges: prev_ranges,
            slot: 0,
        } = &c_exprs[0]
        else {
            fail_d(
                state,
                "mma C accumulator registers are neither zero nor matching prior MmaAccFrag",
            );
            return;
        };
        if c_lhs.as_ref() != &lhs_op
            || c_rhs.as_ref() != &rhs_op
            || c_m != &m_base
            || c_n != &n_base
        {
            fail_d(
                state,
                "mma C[0] accumulator tile/operands disagree with current mma",
            );
            return;
        }
        for (idx, ce) in c_exprs.iter().enumerate() {
            match ce {
                AlgExpr::MmaAccFrag {
                    lhs,
                    rhs,
                    m_base: mb,
                    n_base: nb,
                    k_ranges: kr,
                    slot,
                } if lhs.as_ref() == &lhs_op
                    && rhs.as_ref() == &rhs_op
                    && mb == &m_base
                    && nb == &n_base
                    && kr == prev_ranges
                    && usize::from(*slot) == idx => {}
                _ => {
                    fail_d(
                        state,
                        &format!("mma C[{idx}] accumulator register corrupted or slot-mismatched"),
                    );
                    return;
                }
            }
        }
        // Reject duplicate or overlapping K-ranges!
        if prev_ranges
            .iter()
            .any(|&(lo, hi)| !(new_range.1 <= lo || new_range.0 >= hi))
        {
            fail_d(state, "duplicate or overlapping MMA K-tile range");
            return;
        }
        let mut merged = prev_ranges.clone();
        merged.insert(new_range);
        merged
    };

    // 6. Write distinct slot-tagged `MmaAccFrag` (`slot = 0..4`) into `d[0..4]`.
    for (idx, it) in d_items.iter().enumerate() {
        if let Operand::Reg(r) = it {
            let frag = AlgExpr::MmaAccFrag {
                lhs: Box::new(lhs_op.clone()),
                rhs: Box::new(rhs_op.clone()),
                m_base: m_base.clone(),
                n_base: n_base.clone(),
                k_ranges: k_ranges.clone(),
                slot: idx as u8,
            };
            write_reg(r, RegState::from_expr(frag), inst, state);
        }
    }
}

// --- Quantifier-Free Constructive Inverse Output Coverage (`QF_LIA` in `Z3 ∧ CVC5`) ---

#[allow(clippy::too_many_arguments)]
fn verify_dense_output_coverage_qf_lia(
    out_name: &str,
    bc: &verikernel_core::ir::BufferContract,
    store_sites: &[&crate::ptx::lower::GlobalSiteMeta],
    lowered: &LoweredKernel,
    launch: &LaunchBinding,
    mode: SolverMode,
    timeout_ms: u64,
    failures: &mut Vec<FailureDiagnostic>,
    inconclusives: &mut Vec<FailureDiagnostic>,
) {
    let vars = &lowered.var_table;
    let first = store_sites[0];
    let dim_rows_smt = fmt_linear_expr(&bc.dim_rows, "");
    let dim_cols_smt = fmt_linear_expr(&bc.dim_cols, "");

    // Build constructive witness bindings mapping arbitrary `(r_cov, c_cov)` to launch vars.
    let Some(binding_stmts) = build_constructive_inverse(store_sites, bc, vars, launch) else {
        inconclusives.push(FailureDiagnostic {
            domain: Domain::Functional,
            code: "UninvertibleOutputCoverage".to_string(),
            line: first.row.constant.unsigned_abs() as u32,
            message: format!(
                "could not construct QF_LIA inverse witness proving full dense coverage of `{out_name}`"
            ),
            witness: BTreeMap::new(),
        });
        return;
    };

    // Witness MUST satisfy launch bounds AND at least one store site's guards + cover `(r_cov, c_cov)`.
    let mut site_disj = Vec::new();
    for s in store_sites {
        let mut conj = Vec::new();
        for g in &s.guards {
            conj.push(fmt_linear_cmp(g, ""));
        }
        let r_s = fmt_linear_expr(&s.row, "");
        let c_s = fmt_linear_expr(&s.col, "");
        let w_s = i64::from(s.width_elems.max(1));
        conj.push(format!("(= {r_s} r_cov)"));
        conj.push(format!("(<= {c_s} c_cov)"));
        conj.push(format!("(< c_cov (+ {c_s} {w_s}))"));
        site_disj.push(format!("(and {})", conj.join(" ")));
    }
    let covered = if site_disj.len() == 1 {
        site_disj.remove(0)
    } else {
        format!("(or {})", site_disj.join(" "))
    };

    let mut fresh_preamble = emit_non_launch_preamble(vars);
    fresh_preamble.push_str("(declare-const r_cov Int)\n(declare-const c_cov Int)\n");
    let launch_bounds = emit_launch_bounds_conj(vars);
    let mut full_neg = String::new();
    let _ = writeln!(
        full_neg,
        "(assert (and (<= 0 r_cov) (< r_cov {dim_rows_smt}) (<= 0 c_cov) (< c_cov {dim_cols_smt})))"
    );
    full_neg.push_str(&binding_stmts);
    let _ = writeln!(full_neg, "(assert (not (and {launch_bounds} {covered})))");

    match check_checked_smt2_with_witness(&fresh_preamble, &full_neg, vars, mode, timeout_ms) {
        SmtResult::Proved => {}
        SmtResult::Refuted { solver, witness } => {
            failures.push(FailureDiagnostic {
                domain: Domain::Functional,
                code: "IncompleteOutputCoverage".to_string(),
                line: 1,
                message: format!(
                    "dense output `{out_name}` is not fully covered across [0, dim_rows) x [0, dim_cols) (counterexample from {solver})"
                ),
                witness,
            });
        }
        SmtResult::Disagreement { z3, cvc5 } => {
            inconclusives.push(FailureDiagnostic {
                domain: Domain::Functional,
                code: "SolverDisagreement".to_string(),
                line: 1,
                message: format!(
                    "output coverage check on `{out_name}` disagreed (z3={z3}, cvc5={cvc5})"
                ),
                witness: BTreeMap::new(),
            });
        }
        SmtResult::Unknown { reason } => {
            inconclusives.push(FailureDiagnostic {
                domain: Domain::Functional,
                code: "OutputCoverageInconclusive".to_string(),
                line: 1,
                message: format!("output coverage check on `{out_name}` inconclusive: {reason}"),
                witness: BTreeMap::new(),
            });
        }
    }
}

/// Emits preamble where dimension/scalar vars keep their bounds, while thread/CTA witness vars
/// are declared free (so launch bounds are checked inside `(assert (not (and launch_bounds covered)))`).
fn emit_non_launch_preamble(vars: &VarTable) -> String {
    let mut out = String::new();
    out.push_str("(set-logic QF_LIA)\n");
    for v in vars.all() {
        let _ = writeln!(out, "(declare-const v_{} Int)", v.id);
    }
    for v in vars.all() {
        if v.is_coord {
            if let Some(def) = &v.linear_def {
                let _ = writeln!(out, "(assert (= v_{} {}))", v.id, fmt_linear_expr(def, ""));
            }
            continue;
        }
        if let Some(mn) = v.min_val {
            let _ = writeln!(out, "(assert (>= v_{} {}))", v.id, fmt_int(mn));
        }
        if let Some(mx) = v.max_val {
            let _ = writeln!(out, "(assert (<= v_{} {}))", v.id, fmt_int(mx));
        }
        if let Some(m) = v.multiple_of
            && m > 1
        {
            let _ = writeln!(out, "(declare-const q_cov_{} Int)", v.id);
            let _ = writeln!(
                out,
                "(assert (= v_{} (* {} q_cov_{})))",
                v.id,
                fmt_int(m),
                v.id
            );
        }
    }
    for (lhs, rhs) in vars.equalities() {
        let _ = writeln!(
            out,
            "(assert (= {} {}))",
            fmt_linear_expr(lhs, ""),
            fmt_linear_expr(rhs, "")
        );
    }
    out
}

fn emit_launch_bounds_conj(vars: &VarTable) -> String {
    let mut parts = Vec::new();
    for v in vars.all() {
        if !v.is_coord {
            continue;
        }
        if let Some(mn) = v.min_val {
            parts.push(format!("(>= v_{} {})", v.id, fmt_int(mn)));
        }
        if let Some(mx) = v.max_val {
            parts.push(format!("(<= v_{} {})", v.id, fmt_int(mx)));
        }
    }
    if parts.is_empty() {
        "true".to_string()
    } else {
        format!("(and {})", parts.join(" "))
    }
}

/// Algebraically constructs quantifier-free `QF_LIA` witness bindings from `(r_cov, c_cov)`
/// to `(ctaid.*, tid.*, lane_group, lane_bit1, lane_bit0, warpid)`.
fn build_constructive_inverse(
    sites: &[&crate::ptx::lower::GlobalSiteMeta],
    bc: &verikernel_core::ir::BufferContract,
    vars: &VarTable,
    launch: &LaunchBinding,
) -> Option<String> {
    let mut out = String::new();
    let tid_x = vars.id_of("tid.x")?;
    let cta_x = vars.id_of("ctaid.x")?;
    let cta_y = vars.id_of("ctaid.y")?;
    let tid_y = vars.id_of("tid.y")?;
    let tid_z = vars.id_of("tid.z")?;
    let cta_z = vars.id_of("ctaid.z")?;
    let lg = vars.id_of("lane_group")?;
    let lb1 = vars.id_of("lane_bit1")?;
    let lb0 = vars.id_of("lane_bit0")?;
    let wid = vars.id_of("warpid")?;
    let cluster_rank = vars.id_of("cluster_ctarank")?;

    // Case 1: Single store site (pointwise / reduce / 1D-tiled / vector store / strided store).
    if sites.len() == 1 {
        let s = sites[0];
        let rk = LinKey::from_expr(&s.row);
        let ck = LinKey::from_expr(&s.col);
        let w = i64::from(s.width_elems.max(1));

        let mut bound_vars: BTreeSet<u32> = BTreeSet::new();

        // Invert row expression -> `r_cov`.
        if let Some(c) = rk.as_const() {
            if c != 0 {
                return None;
            }
        } else if let Some((v, coeff, c0)) = rk.single_var_affine()
            && coeff > 0
        {
            let _ = writeln!(
                out,
                "(assert (= (+ (* {} v_{v}) {}) r_cov))",
                fmt_int(coeff),
                fmt_int(c0)
            );
            bound_vars.insert(v);
        } else if rk.terms.len() == 2 {
            // `BM * v_hi + 1 * v_lo` (e.g. `ctaid.y * BM + tid.y`).
            let mut sorted = rk.terms.clone();
            sorted.sort_by_key(|&(_, c)| c);
            let (v_lo, c_lo) = sorted[0];
            let (v_hi, c_hi) = sorted[1];
            if c_lo == 1 && c_hi > 1 && rk.constant == 0 {
                let _ = writeln!(
                    out,
                    "(assert (= (+ (* {} v_{v_hi}) v_{v_lo}) r_cov))",
                    fmt_int(c_hi)
                );
                let _ = writeln!(
                    out,
                    "(assert (and (<= 0 v_{v_lo}) (< v_{v_lo} {})))",
                    fmt_int(c_hi)
                );
                bound_vars.insert(v_hi);
                bound_vars.insert(v_lo);
            } else {
                return None;
            }
        } else {
            return None;
        }

        // Invert col expression -> `c_cov` (with vector width `w`).
        if let Some(c) = ck.as_const() {
            if c == 0 && expr_as_const(&bc.dim_cols) == Some(1) {
                // Scalar-per-row output (`[rows, 1]`): bind witness `tid.x = 0`!
                if !bound_vars.contains(&tid_x) {
                    let _ = writeln!(out, "(assert (= v_{tid_x} 0))");
                    bound_vars.insert(tid_x);
                }
            } else if c != 0 {
                return None;
            }
        } else if let Some((v, coeff, c0)) = ck.single_var_affine()
            && coeff > 0
            && coeff == w
            && c0 == 0
        {
            if w == 1 {
                let _ = writeln!(out, "(assert (= v_{v} c_cov))");
            } else {
                let _ = writeln!(out, "(declare-const rem_c Int)");
                let _ = writeln!(out, "(assert (and (<= 0 rem_c) (< rem_c {})))", fmt_int(w));
                let _ = writeln!(out, "(assert (= (+ (* {} v_{v}) rem_c) c_cov))", fmt_int(w));
            }
            bound_vars.insert(v);
        } else if ck.terms.len() == 2 && ck.constant == 0 {
            let mut sorted = ck.terms.clone();
            sorted.sort_by_key(|&(_, c)| c);
            let (v_lo, c_lo) = sorted[0];
            let (v_hi, c_hi) = sorted[1];
            if c_lo == w && c_hi > w && c_hi % w == 0 {
                let _ = writeln!(out, "(declare-const rem_c Int)");
                let _ = writeln!(out, "(assert (and (<= 0 rem_c) (< rem_c {})))", fmt_int(w));
                let _ = writeln!(
                    out,
                    "(assert (= (+ (* {} v_{v_hi}) (* {} v_{v_lo}) rem_c) c_cov))",
                    fmt_int(c_hi),
                    fmt_int(w)
                );
                let inner_span = c_hi / w;
                let _ = writeln!(
                    out,
                    "(assert (and (<= 0 v_{v_lo}) (< v_{v_lo} {})))",
                    fmt_int(inner_span)
                );
                bound_vars.insert(v_hi);
                bound_vars.insert(v_lo);
            } else {
                return None;
            }
        } else {
            return None;
        }

        // Bind any unused CTA/thread/cluster axis to `0` so the witness is fully deterministic.
        // When `cta_x` is bound in a multi-CTA cluster, `ctaid.x == cluster_ctas * cluster_id.x + cluster_ctarank`
        // determines `(cluster_id.x, cluster_ctarank)` uniquely, so do not pin `cluster_ctarank = 0`.
        for v in [cta_x, cta_y, cta_z, tid_x, tid_y, tid_z] {
            if !bound_vars.contains(&v) {
                let _ = writeln!(out, "(assert (= v_{v} 0))");
            }
        }
        if !bound_vars.contains(&cluster_rank) {
            if bound_vars.contains(&cta_x) && launch.cluster_ctas > 1 {
                let _ = writeln!(
                    out,
                    "(assert (and (<= 0 v_{cluster_rank}) (< v_{cluster_rank} {})))",
                    launch.cluster_ctas
                );
            } else {
                let _ = writeln!(out, "(assert (= v_{cluster_rank} 0))");
            }
        }
        // Constrain lane bit-decomposition (`lane_group`, `lane_bit1`, `lane_bit0`, `warpid`) cleanly.
        let _ = writeln!(out, "(assert (and (<= 0 v_{lg}) (<= v_{lg} 7)))");
        let _ = writeln!(out, "(assert (and (<= 0 v_{lb1}) (<= v_{lb1} 1)))");
        let _ = writeln!(out, "(assert (and (<= 0 v_{lb0}) (<= v_{lb0} 1)))");
        let _ = writeln!(
            out,
            "(assert (and (<= 0 v_{wid}) (< v_{wid} {})))",
            launch.block_threads().div_ceil(32).max(1)
        );
        return Some(out);
    }

    // Case 2: Multi-site MMA `m16n8k16` 4-register tile stores (covering `16 x 8` per warp).
    if sites.len() == 4 {
        // Bind `lane_group = r_cov mod 8`, `(2*lane_bit1 + lane_bit0) = (c_cov / 2) mod 4`,
        // `cta_y = r_cov / 16` (if used), `cta_x = c_cov / 8` (if used), `warpid = 0`.
        let uses_cta_y = sites
            .iter()
            .any(|s| s.row.terms.iter().any(|t| t.var_id == cta_y));
        let uses_cta_x = sites
            .iter()
            .any(|s| s.col.terms.iter().any(|t| t.var_id == cta_x));
        let _ = writeln!(
            out,
            "(declare-const r_half Int)\n(declare-const c_pair Int)"
        );
        let _ = writeln!(out, "(assert (and (<= 0 r_half) (<= r_half 1)))");
        let _ = writeln!(out, "(assert (and (<= 0 c_pair) (<= c_pair 1)))");
        let _ = writeln!(out, "(assert (and (<= 0 v_{lg}) (<= v_{lg} 7)))");
        let _ = writeln!(out, "(assert (and (<= 0 v_{lb1}) (<= v_{lb1} 1)))");
        let _ = writeln!(out, "(assert (and (<= 0 v_{lb0}) (<= v_{lb0} 1)))");
        let _ = writeln!(out, "(assert (= v_{wid} 0))");
        let _ = writeln!(out, "(assert (= v_{cta_z} 0))");
        let _ = writeln!(out, "(assert (= v_{tid_y} 0))");
        let _ = writeln!(out, "(assert (= v_{tid_z} 0))");
        if uses_cta_x && launch.cluster_ctas > 1 {
            let _ = writeln!(
                out,
                "(assert (and (<= 0 v_{cluster_rank}) (< v_{cluster_rank} {})))",
                launch.cluster_ctas
            );
        } else {
            let _ = writeln!(out, "(assert (= v_{cluster_rank} 0))");
        }
        if uses_cta_y {
            let _ = writeln!(
                out,
                "(assert (= (+ (* 16 v_{cta_y}) (* 8 r_half) v_{lg}) r_cov))"
            );
        } else {
            let _ = writeln!(out, "(assert (= v_{cta_y} 0))");
            let _ = writeln!(out, "(assert (= (+ (* 8 r_half) v_{lg}) r_cov))");
        }
        if uses_cta_x {
            let _ = writeln!(
                out,
                "(assert (= (+ (* 8 v_{cta_x}) (* 4 v_{lb1}) (* 2 v_{lb0}) c_pair) c_cov))"
            );
        } else {
            let _ = writeln!(out, "(assert (= v_{cta_x} 0))");
            let _ = writeln!(
                out,
                "(assert (= (+ (* 4 v_{lb1}) (* 2 v_{lb0}) c_pair) c_cov))"
            );
        }
        return Some(out);
    }

    None
}

// --- Real Lifted-AST `QF_UFNRA` Online Softmax + Live Causal/SWA Verification ---

#[allow(clippy::too_many_arguments)]
fn verify_attention_lifted_qf_ufnra(
    cfg: &Cfg<'_>,
    lowered: &LoweredKernel,
    _stores: &BTreeMap<String, Vec<RecordedStore>>,
    out_name: &str,
    q_name: &str,
    k_name: &str,
    v_name: &str,
    spec_scale: f32,
    causal: bool,
    swa_window: Option<u32>,
    mode: SolverMode,
    timeout_ms: u64,
    failures: &mut Vec<FailureDiagnostic>,
    inconclusives: &mut Vec<FailureDiagnostic>,
) -> bool {
    // 1. Locate the K/V online-softmax loop (must be a real canonical loop containing `max.f32` + `ex2`).
    let mut kv_loop: Option<(usize, &BTreeSet<usize>, &LoopHeaderMeta)> = None;
    for (&header, nodes) in &cfg.loops {
        if match_mbarrier_spin_loop(cfg, header, nodes).is_some() {
            continue;
        }
        let Some(meta) = lowered.sites.loop_headers.get(&header) else {
            continue;
        };
        let has_max_and_ex2 = nodes.iter().any(|&b| {
            cfg.blocks[b]
                .insts
                .iter()
                .any(|i| i.opcode == "max" && i.has_modifier("f32"))
        }) && nodes
            .iter()
            .any(|&b| cfg.blocks[b].insts.iter().any(|i| i.opcode == "ex2"));
        if has_max_and_ex2 {
            kv_loop = Some((header, nodes, meta));
            break;
        }
    }

    let Some((_hdr, loop_nodes, hdr_meta)) = kv_loop else {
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
    };

    // Collect loop-body instructions in deterministic block order (excluding header compare block).
    let mut body_insts: Vec<&PtxInst> = Vec::new();
    for &b in loop_nodes {
        if b == hdr_meta.header_bb {
            continue;
        }
        body_insts.extend(cfg.blocks[b].insts.iter().copied());
    }

    // 2. Identify the post-loop `out = o_reg / l_reg` (or `o_reg * rcp(l_reg)`) flowing to `st.global [out]`.
    let mut post_insts: Vec<&PtxInst> = Vec::new();
    for (b_idx, bb) in cfg.blocks.iter().enumerate() {
        if !loop_nodes.contains(&b_idx) {
            post_insts.extend(bb.insts.iter().copied());
        }
    }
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

    // 3. Identify `max.f32 m_new, m_old, score_reg` inside the K/V loop body.
    let Some((m_new_reg, m_old_reg, score_reg, max_line)) = body_insts.iter().find_map(|i| {
        if i.opcode == "max"
            && i.has_modifier("f32")
            && let (Some(Operand::Reg(d)), Some(Operand::Reg(a)), Some(Operand::Reg(b))) =
                (i.operands.first(), i.operands.get(1), i.operands.get(2))
        {
            Some((d.clone(), a.clone(), b.clone(), i.line))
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

    // 4. Verify LIVE causal & SWA bounds from `LoopHeaderMeta` (loop init/cond) OR live `selp` on `score_reg`!
    //    Dead `setp` / dead `sub 128` CANNOT pass!
    let mut ok_guards = true;
    if causal && !check_live_causal_guard(hdr_meta, &body_insts, &score_reg, lowered) {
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
    if let Some(win) = swa_window
        && !check_live_swa_guard(hdr_meta, &body_insts, &score_reg, win, lowered)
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

    // 5. Lift the ACTUAL K/V loop body SSA expressions (seeding pre-loop `q` loads plus
    //    `m_old`, `l_old`, `o_old`, `s`, `v`) and verify score uses `(q, k)` with exact `spec_scale * LOG2_E`!
    let mut sym_regs: BTreeMap<String, AlgExpr> = BTreeMap::new();
    for (b_idx, bb) in cfg.blocks.iter().enumerate() {
        if !loop_nodes.contains(&b_idx) && b_idx < hdr_meta.header_bb {
            for inst in &bb.insts {
                eval_loop_body_sym(inst, &mut sym_regs, lowered, q_name, k_name, v_name);
            }
        }
    }
    sym_regs.insert(m_old_reg.clone(), AlgExpr::SymLeaf("m_old".to_string()));
    sym_regs.insert(l_reg.clone(), AlgExpr::SymLeaf("l_old".to_string()));
    sym_regs.insert(o_reg.clone(), AlgExpr::SymLeaf("o_old".to_string()));

    let mut score_expr_before_max: Option<AlgExpr> = None;
    let mut ex2_arg_scale: f32 = 1.0;

    for inst in &body_insts {
        // Before `max.f32`, capture the actual expression computed into `score_reg`, then bind
        // `score_reg` to symbolic leaf `s` for clean `QF_UFNRA` recurrence lifting!
        if inst.line == max_line {
            score_expr_before_max = sym_regs.get(&score_reg).cloned();
            sym_regs.insert(score_reg.clone(), AlgExpr::SymLeaf("s".to_string()));
        }

        // Capture `* log2(e)` factor if applied inside `ex2` path (vs pre-scaled FA2 `score * (scale * log2(e))`).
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
            if let Some(c) = eb.as_f32()
                && approx_f32(c, LOG2_E)
                && matches!(&ea, AlgExpr::Binary(BinOp::Sub, _, _))
            {
                ex2_arg_scale = LOG2_E;
                sym_regs.insert(d.clone(), ea);
                continue;
            }
            if let Some(c) = ea.as_f32()
                && approx_f32(c, LOG2_E)
                && matches!(&eb, AlgExpr::Binary(BinOp::Sub, _, _))
            {
                ex2_arg_scale = LOG2_E;
                sym_regs.insert(d.clone(), eb);
                continue;
            }
        }

        eval_loop_body_sym(inst, &mut sym_regs, lowered, q_name, k_name, v_name);
    }

    // Verify `score_reg` actually derives from `q` and `k` AND effective exponential scaling matches `spec_scale * LOG2_E`!
    let score_ok = score_expr_before_max.as_ref().is_some_and(|se| {
        let mut bufs = BTreeSet::new();
        se.collect_bufs(&mut bufs);
        if !(bufs.contains(q_name) && bufs.contains(k_name)) {
            return false;
        }
        let score_scale = extract_mul_scale(se).unwrap_or(1.0);
        approx_f32(score_scale * ex2_arg_scale, spec_scale * LOG2_E)
    });
    if !score_ok {
        failures.push(FailureDiagnostic {
            domain: Domain::Functional,
            code: "AttentionScaleOrBaseMismatch".to_string(),
            line: max_line,
            message: format!(
                "Attention score `{score_reg}` does not compute `(q*k)` with exact base-e scaling `scale * log2(e)` (expected {})",
                spec_scale * LOG2_E
            ),
            witness: BTreeMap::new(),
        });
        return false;
    }

    // 6. Emit the ACTUAL lifted ASTs `m_new_ast`, `l_new_ast`, `o_new_ast` into `QF_UFNRA` and
    //    discharge in BOTH `Z3 ∧ CVC5`!
    let Some(m_new_ast) = sym_regs.get(&m_new_reg) else {
        inconclusives.push(FailureDiagnostic {
            domain: Domain::Functional,
            code: "OnlineSoftmaxInconclusive".to_string(),
            line: max_line,
            message: "could not lift running maximum expression `m_new`".to_string(),
            witness: BTreeMap::new(),
        });
        return false;
    };
    let Some(l_new_ast) = sym_regs.get(&l_reg) else {
        inconclusives.push(FailureDiagnostic {
            domain: Domain::Functional,
            code: "OnlineSoftmaxInconclusive".to_string(),
            line: store_line,
            message: "could not lift running denominator expression `l_new`".to_string(),
            witness: BTreeMap::new(),
        });
        return false;
    };
    let Some(o_new_ast) = sym_regs.get(&o_reg) else {
        inconclusives.push(FailureDiagnostic {
            domain: Domain::Functional,
            code: "OnlineSoftmaxInconclusive".to_string(),
            line: store_line,
            message: "could not lift running output accumulator expression `o_new`".to_string(),
            witness: BTreeMap::new(),
        });
        return false;
    };

    let (Some(m_smt), Some(l_smt), Some(o_smt)) = (
        alg_to_ufnra_smt(m_new_ast),
        alg_to_ufnra_smt(l_new_ast),
        alg_to_ufnra_smt(o_new_ast),
    ) else {
        inconclusives.push(FailureDiagnostic {
            domain: Domain::Functional,
            code: "OnlineSoftmaxInconclusive".to_string(),
            line: max_line,
            message: format!(
                "could not translate lifted softmax recurrence into QF_UFNRA (m={m_new_ast}, l={l_new_ast}, o={o_new_ast})"
            ),
            witness: BTreeMap::new(),
        });
        return false;
    };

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
                line: max_line,
                message: format!(
                    "lifted online-softmax recurrence failed QF_UFNRA proof in {solver} (l_new={l_new_ast}, o_new={o_new_ast})"
                ),
                witness: BTreeMap::new(),
            });
            false
        }
        SmtResult::Disagreement { z3, cvc5 } => {
            inconclusives.push(FailureDiagnostic {
                domain: Domain::Functional,
                code: "SolverDisagreement".to_string(),
                line: max_line,
                message: format!("online-softmax QF_UFNRA disagreed (z3={z3}, cvc5={cvc5})"),
                witness: BTreeMap::new(),
            });
            false
        }
        SmtResult::Unknown { reason } => {
            inconclusives.push(FailureDiagnostic {
                domain: Domain::Functional,
                code: "OnlineSoftmaxInconclusive".to_string(),
                line: max_line,
                message: format!("online-softmax QF_UFNRA check inconclusive: {reason}"),
                witness: BTreeMap::new(),
            });
            false
        }
    }
}

fn find_post_loop_o_div_l(
    post_insts: &[&PtxInst],
    lowered: &LoweredKernel,
    out_name: &str,
) -> Option<(String, String, u32)> {
    // Track `rcp` and `div` / `mul(o, rcp(l))` definitions in post-loop epilogue.
    let mut rcp_of: BTreeMap<String, String> = BTreeMap::new();
    let mut div_pair: BTreeMap<String, (String, String)> = BTreeMap::new();
    for inst in post_insts {
        match inst.opcode.as_str() {
            "rcp" => {
                if let (Some(Operand::Reg(d)), Some(Operand::Reg(s))) =
                    (inst.operands.first(), inst.operands.get(1))
                {
                    rcp_of.insert(d.clone(), s.clone());
                }
            }
            "div" => {
                if let (Some(Operand::Reg(d)), Some(Operand::Reg(n)), Some(Operand::Reg(den))) = (
                    inst.operands.first(),
                    inst.operands.get(1),
                    inst.operands.get(2),
                ) {
                    div_pair.insert(d.clone(), (n.clone(), den.clone()));
                }
            }
            "mul" => {
                if let (Some(Operand::Reg(d)), Some(Operand::Reg(a)), Some(Operand::Reg(b))) = (
                    inst.operands.first(),
                    inst.operands.get(1),
                    inst.operands.get(2),
                ) {
                    if let Some(den) = rcp_of.get(b) {
                        div_pair.insert(d.clone(), (a.clone(), den.clone()));
                    } else if let Some(den) = rcp_of.get(a) {
                        div_pair.insert(d.clone(), (b.clone(), den.clone()));
                    }
                }
            }
            "cvt" | "mov" => {
                if let (Some(Operand::Reg(d)), Some(Operand::Reg(s))) =
                    (inst.operands.first(), inst.operands.get(1))
                    && let Some(p) = div_pair.get(s).cloned()
                {
                    div_pair.insert(d.clone(), p);
                }
            }
            "st" if inst.has_modifier("global") => {
                if let Some(site) = lowered.sites.global_sites.get(&inst.line)
                    && site.is_store
                    && site.buf_name == out_name
                    && let Some(Operand::Reg(val_r)) = inst.operands.get(1)
                    && let Some((o_r, l_r)) = div_pair.get(val_r)
                {
                    return Some((o_r.clone(), l_r.clone(), inst.line));
                }
            }
            _ => {}
        }
    }
    None
}

fn check_live_causal_guard(
    hdr: &LoopHeaderMeta,
    body_insts: &[&PtxInst],
    score_reg: &str,
    lowered: &LoweredKernel,
) -> bool {
    let q_var = lowered.var_table.id_of("ctaid.x");
    // 1. Check loop header continuation condition `kv <= q_pos` or `kv < q_pos + 1`.
    if let Some(cond) = &hdr.cond
        && let Some(qv) = q_var
    {
        for (_, _, iv_id) in hdr.induction_vars.values() {
            let lhs_iv = cond.lhs.constant == 0
                && cond.lhs.terms.len() == 1
                && cond.lhs.terms[0].var_id == *iv_id
                && cond.lhs.terms[0].coeff == 1;
            let rhs_q = cond.rhs.terms.len() == 1
                && cond.rhs.terms[0].var_id == qv
                && cond.rhs.terms[0].coeff == 1;
            if lhs_iv
                && rhs_q
                && ((cond.op == CmpOp::Le && cond.rhs.constant == 0)
                    || (cond.op == CmpOp::Lt && cond.rhs.constant == 1))
            {
                return true;
            }
        }
    }
    // 2. Check live `selp` masking `score_reg` to `-Inf` / `<= -1e10` under a `kv > q_pos` predicate!
    for inst in body_insts {
        if inst.opcode == "selp"
            && matches!(inst.operands.first(), Some(Operand::Reg(d)) if d == score_reg)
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
            if has_neg_inf
                && body_insts.iter().any(|si| {
                    si.opcode == "setp"
                        && matches!(si.operands.first(), Some(Operand::Reg(p)) if p == pred_reg)
                        && lowered.sites.setp_cmps.contains_key(&si.line)
                })
            {
                return true;
            }
        }
    }
    false
}

fn check_live_swa_guard(
    hdr: &LoopHeaderMeta,
    body_insts: &[&PtxInst],
    score_reg: &str,
    win: u32,
    lowered: &LoweredKernel,
) -> bool {
    let w64 = i64::from(win);
    let q_var = lowered.var_table.id_of("ctaid.x");
    // 1. Check loop IV lower bound initialized from `max(0, q_pos - (W - 1))` (or `q_pos - W + 1`),
    //    OR check a live `selp` on `score_reg` whose `setp` compares `q_pos - kv >= W` / `kv + W <= q_pos`!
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
        if let Some(qv) = q_var
            && effective_init.terms.iter().any(|t| t.var_id == qv)
            && (effective_init.constant == -(w64 - 1) || effective_init.constant == -w64)
        {
            return true;
        }
    }
    // Check live `selp` masking `score_reg` to `-Inf` using a `setp` referencing `win` or `win - 1`!
    for inst in body_insts {
        if inst.opcode == "selp"
            && matches!(inst.operands.first(), Some(Operand::Reg(d)) if d == score_reg)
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
                        && let Some(cmp) = lowered.sites.setp_cmps.get(&si.line)
                    {
                        let diff = LinKey::from_expr(&cmp.lhs).sub(&LinKey::from_expr(&cmp.rhs));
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

fn eval_sym_op(op: &Operand, regs: &BTreeMap<String, AlgExpr>) -> AlgExpr {
    match op {
        Operand::Reg(r) => regs
            .get(r)
            .cloned()
            .unwrap_or_else(|| AlgExpr::Opaque(format!("uninit `{r}`"))),
        Operand::ImmF32Bits(b) => AlgExpr::const_f32(f32::from_bits(*b)),
        Operand::ImmF64Bits(b) => AlgExpr::const_f32(f64::from_bits(*b) as f32),
        Operand::ImmInt(v) => AlgExpr::const_f32(*v as f32),
        _ => AlgExpr::Opaque("non-scalar".to_string()),
    }
}

fn eval_loop_body_sym(
    inst: &PtxInst,
    regs: &mut BTreeMap<String, AlgExpr>,
    lowered: &LoweredKernel,
    q_name: &str,
    k_name: &str,
    v_name: &str,
) {
    let op = inst.opcode.as_str();
    match op {
        "ld" if inst.has_modifier("global") => {
            if let (Some(Operand::Reg(dst)), Some(site)) = (
                inst.operands.first(),
                lowered.sites.global_sites.get(&inst.line),
            ) {
                let expr = if site.buf_name == v_name {
                    AlgExpr::SymLeaf("v".to_string())
                } else {
                    AlgExpr::Load {
                        buf: site.buf_name.clone(),
                        row: LinKey::from_expr(&site.row),
                        col: LinKey::from_expr(&site.col),
                        width_bytes: site.width_bytes,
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
                let va = eval_sym_op(a, regs);
                let vb = eval_sym_op(b, regs);
                regs.insert(d.clone(), mk_add(va, vb));
            }
        }
        "sub" => {
            if let (Some(Operand::Reg(d)), Some(a), Some(b)) = (
                inst.operands.first(),
                inst.operands.get(1),
                inst.operands.get(2),
            ) {
                let va = eval_sym_op(a, regs);
                let vb = eval_sym_op(b, regs);
                regs.insert(d.clone(), mk_sub(va, vb));
            }
        }
        "mul" => {
            if let (Some(Operand::Reg(d)), Some(a), Some(b)) = (
                inst.operands.first(),
                inst.operands.get(1),
                inst.operands.get(2),
            ) {
                let va = eval_sym_op(a, regs);
                let vb = eval_sym_op(b, regs);
                regs.insert(d.clone(), mk_mul(va, vb));
            }
        }
        "fma" | "mad" => {
            if let (Some(Operand::Reg(d)), Some(a), Some(b), Some(c)) = (
                inst.operands.first(),
                inst.operands.get(1),
                inst.operands.get(2),
                inst.operands.get(3),
            ) {
                let va = eval_sym_op(a, regs);
                let vb = eval_sym_op(b, regs);
                let vc = eval_sym_op(c, regs);
                regs.insert(d.clone(), mk_add(mk_mul(va, vb), vc));
            }
        }
        "max" => {
            if let (Some(Operand::Reg(d)), Some(a), Some(b)) = (
                inst.operands.first(),
                inst.operands.get(1),
                inst.operands.get(2),
            ) {
                let va = eval_sym_op(a, regs);
                let vb = eval_sym_op(b, regs);
                regs.insert(d.clone(), mk_max(va, vb));
            }
        }
        "ex2" => {
            if let (Some(Operand::Reg(d)), Some(a)) = (inst.operands.first(), inst.operands.get(1))
            {
                let va = eval_sym_op(a, regs);
                regs.insert(d.clone(), AlgExpr::Unary(UnOp::Exp2, Box::new(va)));
            }
        }
        "selp" => {
            // For score masking (`selp s, -Inf, s, p_mask`), keep the unmasked score `s` for scale
            // inspection (the mask predicate itself is verified by `check_live_{causal,swa}_guard`).
            if let (Some(Operand::Reg(d)), Some(a), Some(b)) = (
                inst.operands.first(),
                inst.operands.get(1),
                inst.operands.get(2),
            ) {
                let va = eval_sym_op(a, regs);
                let vb = eval_sym_op(b, regs);
                let is_neg_inf = |e: &AlgExpr| {
                    e.as_f32()
                        .is_some_and(|v| v == f32::NEG_INFINITY || v <= -1e10)
                };
                if is_neg_inf(&va) {
                    regs.insert(d.clone(), vb);
                } else if is_neg_inf(&vb) {
                    regs.insert(d.clone(), va);
                } else {
                    regs.insert(
                        d.clone(),
                        AlgExpr::Opaque("non-mask selp in softmax loop".to_string()),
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
        _ => {
            let _ = (q_name, k_name);
        }
    }
}

fn extract_mul_scale(e: &AlgExpr) -> Option<f32> {
    match e {
        AlgExpr::Binary(BinOp::Mul, a, b) => {
            if let Some(c) = a.as_f32() {
                Some(c * extract_mul_scale(b).unwrap_or(1.0))
            } else if let Some(c) = b.as_f32() {
                Some(c * extract_mul_scale(a).unwrap_or(1.0))
            } else {
                extract_mul_scale(a).or_else(|| extract_mul_scale(b))
            }
        }
        AlgExpr::Binary(BinOp::Add, a, b) => extract_mul_scale(a).or_else(|| extract_mul_scale(b)),
        _ => None,
    }
}

/// Translates a lifted `AlgExpr` directly into an SMT-LIB2 `QF_UFNRA` Real expression.
fn alg_to_ufnra_smt(e: &AlgExpr) -> Option<String> {
    match e {
        AlgExpr::SymLeaf(s) => Some(s.clone()),
        AlgExpr::ConstF32(bits) => {
            let v = f32::from_bits(*bits);
            if !v.is_finite() {
                return None;
            }
            if v < 0.0 {
                Some(format!("(- {:.8})", -v))
            } else {
                Some(format!("{v:.8}"))
            }
        }
        AlgExpr::Unary(UnOp::Exp | UnOp::Exp2, a) => {
            Some(format!("(exp_v {})", alg_to_ufnra_smt(a)?))
        }
        AlgExpr::Unary(UnOp::Neg, a) => Some(format!("(- {})", alg_to_ufnra_smt(a)?)),
        AlgExpr::Binary(BinOp::Add, a, b) => Some(format!(
            "(+ {} {})",
            alg_to_ufnra_smt(a)?,
            alg_to_ufnra_smt(b)?
        )),
        AlgExpr::Binary(BinOp::Sub, a, b) => Some(format!(
            "(- {} {})",
            alg_to_ufnra_smt(a)?,
            alg_to_ufnra_smt(b)?
        )),
        AlgExpr::Binary(BinOp::Mul, a, b) => Some(format!(
            "(* {} {})",
            alg_to_ufnra_smt(a)?,
            alg_to_ufnra_smt(b)?
        )),
        AlgExpr::Binary(BinOp::Max, a, b) => {
            let sa = alg_to_ufnra_smt(a)?;
            let sb = alg_to_ufnra_smt(b)?;
            Some(format!("(ite (>= {sa} {sb}) {sa} {sb})"))
        }
        _ => None,
    }
}
