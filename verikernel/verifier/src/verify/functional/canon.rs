//! Two-tier algebraic equivalence engine:
//! - Strict `NumericsMode::ExactBitwise` structural + `QF_LIA` coordinate checker (never elides
//!   rounding, never splits/fuses FMA, never reassociates, never snaps constants).
//! - Tier-1 `NumericsMode::ExactAlgebraic` canonicalizer (Spec-Basis constant snapping, index &
//!   guard normalization, transcendental/activation rewrites, `Sum`/`MaxOver`/`MinOver` hoisting,
//!   strided re-rolling, nested tile flattening, and bounded exact rational polynomial normalization)
//!   with Tier-2 purified `QF_LIA -> QF_UFNRA` fallback via [`super::smt_equiv`].

use super::basis::SpecBasis;
use super::expr::{
    BinaryMathOp, ExactAlg, ExprReduceKind, IdxAtom, IdxExpr, IdxGuard, ScalarConst, TensorExpr,
    TopKOutputKind, TopKTieBreak, UnaryMathOp, expr_add, expr_binary, expr_div, expr_mul,
    expr_unary, has_opaque, mentions_bound, subst_bound,
};
use super::rat_poly::{ExactRat, expr_to_poly, normalize_ratpoly, poly_to_expr};
use super::smt_equiv;
use crate::ptx::VarTable;
use crate::smt::{SmtResult, SolverMode};
use crate::spec::{NumericsMode, OpSpec, ParamSpec, SpecDType};
use std::collections::{BTreeMap, BTreeSet};
use verikernel_core::algebra::{
    CORE_LOG2E_ATOM_ID, CoreBinOp, CoreMathExpr, CoreRat, CoreUnaryOp, canonicalize_algebraic_core,
    canonicalize_bitwise_core,
};
use verikernel_core::ir::{CmpOp, LinearCmp};

/// Maximum constant trip count for targeted small-sum expansion when comparing against an
/// unrolled finite sum (matches bounded micro-loop unrolling).
const MAX_SMALL_SUM_EXPAND: i64 = 32;

/// Outcome of functional algebraic equivalence checking between a lifted PTX store expression and
/// the lowered `OpSpec` target expression.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EquivVerdict {
    Proved {
        via_smt: bool,
    },
    Refuted {
        reason: String,
        witness: BTreeMap<String, i64>,
    },
    Inconclusive {
        reason: String,
    },
}

/// Checks whether `actual` and `expected` are equivalent under path `guards`, numerical `mode`,
/// and `spec` dimension/constant context.
#[cfg_attr(not(test), allow(dead_code))]
#[allow(clippy::too_many_arguments)]
pub fn check_tensor_expr_equiv(
    actual: &TensorExpr,
    expected: &TensorExpr,
    guards: &[LinearCmp],
    mode: NumericsMode,
    spec: &OpSpec,
    var_table: &VarTable,
    solver_mode: SolverMode,
    timeout_ms: u64,
) -> EquivVerdict {
    let mut cache = smt_equiv::LiaEquivCache::default();
    check_tensor_expr_equiv_cached(
        actual,
        expected,
        guards,
        mode,
        spec,
        var_table,
        solver_mode,
        timeout_ms,
        &mut cache,
    )
}

/// Checks whether `actual` and `expected` are equivalent under path `guards`, numerical `mode`,
/// and `spec` dimension/constant context, sharing `QF_LIA` index/guard results via `cache`.
#[allow(clippy::too_many_arguments)]
pub fn check_tensor_expr_equiv_cached(
    actual: &TensorExpr,
    expected: &TensorExpr,
    guards: &[LinearCmp],
    mode: NumericsMode,
    spec: &OpSpec,
    var_table: &VarTable,
    solver_mode: SolverMode,
    timeout_ms: u64,
    cache: &mut smt_equiv::LiaEquivCache,
) -> EquivVerdict {
    // 1. Fail-closed on any unliftable opaque subexpression.
    if let Some(msg) = has_opaque(actual) {
        return EquivVerdict::Inconclusive {
            reason: format!("actual expression contains opaque subexpression: {msg}"),
        };
    }
    if let Some(msg) = has_opaque(expected) {
        return EquivVerdict::Inconclusive {
            reason: format!("expected expression contains opaque subexpression: {msg}"),
        };
    }

    // 2. Strict `NumericsMode::ExactBitwise`: zero reassociation, zero FMA/rounding elision, zero ULP snap.
    if mode == NumericsMode::ExactBitwise {
        let a_bw = canonicalize_bitwise(actual, var_table);
        let e_bw = canonicalize_bitwise(expected, var_table);
        let mut used_smt = false;
        if expr_equiv_mod_lia(
            &a_bw,
            &e_bw,
            true,
            guards,
            &[],
            var_table,
            solver_mode,
            timeout_ms,
            &mut used_smt,
            cache,
        ) {
            return EquivVerdict::Proved { via_smt: used_smt };
        }
        return EquivVerdict::Refuted {
            reason: format!("ExactBitwise mismatch: actual `{a_bw}` != expected `{e_bw}`"),
            witness: BTreeMap::new(),
        };
    }

    // 3. Tier-1 `NumericsMode::ExactAlgebraic` canonicalization.
    let a_canon = canonicalize_algebraic(actual, guards, spec, var_table);
    let e_canon = canonicalize_algebraic(expected, guards, spec, var_table);

    if a_canon == e_canon {
        return EquivVerdict::Proved { via_smt: false };
    }

    // Check targeted small-sum expansion (e.g. unrolled finite taps vs small constant-bound `Sum`)
    // before invoking SMT.
    let a_small = maybe_expand_mismatched_small_sums(&a_canon, &e_canon, guards, spec, var_table);
    let e_small = maybe_expand_mismatched_small_sums(&e_canon, &a_canon, guards, spec, var_table);
    if a_small == e_small {
        return EquivVerdict::Proved { via_smt: false };
    }

    // Check structural equivalence modulo `QF_LIA` index / guard equivalence.
    let mut used_smt = false;
    if expr_equiv_mod_lia(
        &a_small,
        &e_small,
        false,
        guards,
        &[],
        var_table,
        solver_mode,
        timeout_ms,
        &mut used_smt,
        cache,
    ) {
        return EquivVerdict::Proved { via_smt: used_smt };
    }

    // The real-arithmetic fallback treats RoundTo as identity. It cannot
    // discharge a contract that explicitly requires an intermediate cast.
    if spec.has_explicit_rounding() {
        return EquivVerdict::Inconclusive {
            reason: format!(
                "explicit rounding cannot be matched: actual `{a_small}`, expected `{e_small}`"
            ),
        };
    }
    // 4. Tier-2 purified `QF_LIA -> QF_UFNRA` dual-SMT fallback with concrete witness validation.
    smt_equiv::check_equiv_smt_cached(
        &a_small,
        &e_small,
        guards,
        var_table,
        solver_mode,
        timeout_ms,
        cache,
    )
}

/// Applies strict `ExactBitwise`-preserving normalization: De Bruijn alpha-renaming, atomic
/// `IdxExpr` normalization, and verified commutative sorting of `Add`/`Mul`/`Max`/`Min` via
/// [`verikernel_core::algebra::canonicalize_bitwise_core`] (zero reassociation, zero constant
/// folding, zero `Fma`/rounding elision).
pub fn canonicalize_bitwise(expr: &TensorExpr, var_table: &VarTable) -> TensorExpr {
    let renamed = alpha_rename_debruijn(expr);
    let idx_norm = normalize_bitwise_indices(&renamed, var_table);
    apply_core_bitwise_canon(&idx_norm)
}

fn spec_dtype_tag(dt: SpecDType) -> u32 {
    match dt {
        SpecDType::U8 => 10,
        SpecDType::U16 => 11,
        SpecDType::U32 => 12,
        SpecDType::I32 => 13,
        SpecDType::U64 => 14,
        SpecDType::F16 => 15,
        SpecDType::Bf16 => 16,
        SpecDType::F32 => 17,
        SpecDType::E4m3 => 18,
        SpecDType::E2m1x2 => 19,
        SpecDType::Ue4m3 => 20,
        SpecDType::Ue8m0 => 21,
        SpecDType::E5m2 => 22,
    }
}

fn tag_to_spec_dtype(tag: u32) -> SpecDType {
    match tag {
        10 => SpecDType::U8,
        11 => SpecDType::U16,
        12 => SpecDType::U32,
        13 => SpecDType::I32,
        14 => SpecDType::U64,
        15 => SpecDType::F16,
        16 => SpecDType::Bf16,
        17 => SpecDType::F32,
        18 => SpecDType::E4m3,
        19 => SpecDType::E2m1x2,
        20 => SpecDType::Ue4m3,
        22 => SpecDType::E5m2,
        _ => SpecDType::Ue8m0,
    }
}

fn unary_to_core_op(op: UnaryMathOp) -> CoreUnaryOp {
    match op {
        UnaryMathOp::Neg => CoreUnaryOp::Neg,
        UnaryMathOp::Abs => CoreUnaryOp::Abs,
        UnaryMathOp::Sqrt => CoreUnaryOp::Sqrt,
        UnaryMathOp::Exp => CoreUnaryOp::Exp,
        UnaryMathOp::Exp2 => CoreUnaryOp::Exp2,
        UnaryMathOp::Sigmoid => CoreUnaryOp::Sigmoid,
        UnaryMathOp::Silu => CoreUnaryOp::Silu,
        UnaryMathOp::Rsqrt => CoreUnaryOp::OpaqueNonneg(0),
        UnaryMathOp::Tanh => CoreUnaryOp::OpaqueAbsBounded(0),
        UnaryMathOp::Sin => CoreUnaryOp::OpaqueAbsBounded(1),
        UnaryMathOp::Cos => CoreUnaryOp::OpaqueAbsBounded(2),
        UnaryMathOp::Log => CoreUnaryOp::OpaqueSigned(0),
        UnaryMathOp::Log2 => CoreUnaryOp::OpaqueSigned(1),
        UnaryMathOp::Gelu => CoreUnaryOp::OpaqueSigned(2),
        UnaryMathOp::RoundTo(dt) => CoreUnaryOp::OpaqueSigned(spec_dtype_tag(dt)),
    }
}

fn core_op_to_unary(op: CoreUnaryOp) -> UnaryMathOp {
    match op {
        CoreUnaryOp::Neg => UnaryMathOp::Neg,
        CoreUnaryOp::Abs => UnaryMathOp::Abs,
        CoreUnaryOp::Sqrt => UnaryMathOp::Sqrt,
        CoreUnaryOp::Exp => UnaryMathOp::Exp,
        CoreUnaryOp::Exp2 => UnaryMathOp::Exp2,
        CoreUnaryOp::Sigmoid => UnaryMathOp::Sigmoid,
        CoreUnaryOp::Silu => UnaryMathOp::Silu,
        CoreUnaryOp::OpaqueNonneg(_) => UnaryMathOp::Rsqrt,
        CoreUnaryOp::OpaqueAbsBounded(0) => UnaryMathOp::Tanh,
        CoreUnaryOp::OpaqueAbsBounded(1) => UnaryMathOp::Sin,
        CoreUnaryOp::OpaqueAbsBounded(_) => UnaryMathOp::Cos,
        CoreUnaryOp::OpaqueSigned(0) => UnaryMathOp::Log,
        CoreUnaryOp::OpaqueSigned(1) => UnaryMathOp::Log2,
        CoreUnaryOp::OpaqueSigned(2) => UnaryMathOp::Gelu,
        CoreUnaryOp::OpaqueSigned(tag) => UnaryMathOp::RoundTo(tag_to_spec_dtype(tag)),
    }
}

fn bin_to_core_op(op: BinaryMathOp) -> Option<CoreBinOp> {
    match op {
        BinaryMathOp::Add => Some(CoreBinOp::Add),
        BinaryMathOp::Sub => Some(CoreBinOp::Sub),
        BinaryMathOp::Mul => Some(CoreBinOp::Mul),
        BinaryMathOp::Div => Some(CoreBinOp::Div),
        BinaryMathOp::Max => Some(CoreBinOp::Max),
        BinaryMathOp::Min => Some(CoreBinOp::Min),
        BinaryMathOp::FloorDiv
        | BinaryMathOp::Mod
        | BinaryMathOp::CmpEq
        | BinaryMathOp::CmpLt
        | BinaryMathOp::CmpLe => None,
    }
}

fn core_op_to_bin(op: CoreBinOp) -> BinaryMathOp {
    match op {
        CoreBinOp::Add => BinaryMathOp::Add,
        CoreBinOp::Sub => BinaryMathOp::Sub,
        CoreBinOp::Mul => BinaryMathOp::Mul,
        CoreBinOp::Div => BinaryMathOp::Div,
        CoreBinOp::Max => BinaryMathOp::Max,
        CoreBinOp::Min => BinaryMathOp::Min,
    }
}

fn normalize_bitwise_indices(expr: &TensorExpr, vars: &VarTable) -> TensorExpr {
    match expr {
        TensorExpr::Const(_) | TensorExpr::ScalarParam(_) | TensorExpr::Opaque(_) => expr.clone(),
        TensorExpr::Load { buf, coords } => TensorExpr::Load {
            buf: buf.clone(),
            coords: coords.iter().map(|c| c.normalize_atomic(vars)).collect(),
        },
        TensorExpr::Unary { op, arg } => TensorExpr::Unary {
            op: *op,
            arg: Box::new(normalize_bitwise_indices(arg, vars)),
        },
        TensorExpr::Binary { op, lhs, rhs } => TensorExpr::Binary {
            op: *op,
            lhs: Box::new(normalize_bitwise_indices(lhs, vars)),
            rhs: Box::new(normalize_bitwise_indices(rhs, vars)),
        },
        TensorExpr::Fma { a, b, c } => TensorExpr::Fma {
            a: Box::new(normalize_bitwise_indices(a, vars)),
            b: Box::new(normalize_bitwise_indices(b, vars)),
            c: Box::new(normalize_bitwise_indices(c, vars)),
        },
        TensorExpr::Ite {
            cond,
            then_val,
            else_val,
        } => {
            let mut norm_cond: Vec<IdxGuard> = cond
                .iter()
                .map(|g| {
                    IdxGuard::new(
                        g.lhs.normalize_atomic(vars),
                        g.op,
                        g.rhs.normalize_atomic(vars),
                    )
                })
                .collect();
            norm_cond.sort();
            norm_cond.dedup();
            TensorExpr::Ite {
                cond: norm_cond,
                then_val: Box::new(normalize_bitwise_indices(then_val, vars)),
                else_val: Box::new(normalize_bitwise_indices(else_val, vars)),
            }
        }
        TensorExpr::Reduce {
            kind,
            bound_id,
            lo,
            hi,
            step,
            body,
        } => TensorExpr::Reduce {
            kind: *kind,
            bound_id: *bound_id,
            lo: lo.normalize_atomic(vars),
            hi: hi.normalize_atomic(vars),
            step: *step,
            body: Box::new(normalize_bitwise_indices(body, vars)),
        },
        TensorExpr::TopK {
            output,
            largest,
            tie_break,
            bound_id,
            lo,
            hi,
            rank,
            body,
        } => TensorExpr::TopK {
            output: *output,
            largest: *largest,
            tie_break: *tie_break,
            bound_id: *bound_id,
            lo: lo.normalize_atomic(vars),
            hi: hi.normalize_atomic(vars),
            rank: rank.normalize_atomic(vars),
            body: Box::new(apply_core_bitwise_canon(&normalize_bitwise_indices(
                body, vars,
            ))),
        },
        TensorExpr::DequantElem {
            format,
            codes_buf,
            code_coords,
            scales_buf,
            scale_coords,
            tensor_scale,
        } => TensorExpr::DequantElem {
            format: *format,
            codes_buf: codes_buf.clone(),
            code_coords: code_coords
                .iter()
                .map(|c| c.normalize_atomic(vars))
                .collect(),
            scales_buf: scales_buf.clone(),
            scale_coords: scale_coords
                .iter()
                .map(|c| c.normalize_atomic(vars))
                .collect(),
            tensor_scale: tensor_scale.as_ref().map(|ts| {
                Box::new(apply_core_bitwise_canon(&normalize_bitwise_indices(
                    ts, vars,
                )))
            }),
        },
        TensorExpr::QuantizeCode {
            format,
            input,
            scale,
            tensor_scale,
        } => TensorExpr::QuantizeCode {
            format: *format,
            input: Box::new(apply_core_bitwise_canon(&normalize_bitwise_indices(
                input, vars,
            ))),
            scale: Box::new(apply_core_bitwise_canon(&normalize_bitwise_indices(
                scale, vars,
            ))),
            tensor_scale: tensor_scale.as_ref().map(|ts| {
                Box::new(apply_core_bitwise_canon(&normalize_bitwise_indices(
                    ts, vars,
                )))
            }),
        },
        TensorExpr::QuantizeScale {
            format,
            amax,
            tensor_scale,
        } => TensorExpr::QuantizeScale {
            format: *format,
            amax: Box::new(apply_core_bitwise_canon(&normalize_bitwise_indices(
                amax, vars,
            ))),
            tensor_scale: tensor_scale.as_ref().map(|ts| {
                Box::new(apply_core_bitwise_canon(&normalize_bitwise_indices(
                    ts, vars,
                )))
            }),
        },
    }
}

type ReduceHeader = (u32, IdxExpr, IdxExpr, i64);

struct BitwiseCoreBridge {
    atom_ids: BTreeMap<TensorExpr, u32>,
    atoms: Vec<TensorExpr>,
    cond_ids: BTreeMap<Vec<IdxGuard>, u32>,
    conds: Vec<Vec<IdxGuard>>,
    reduce_ids: BTreeMap<ReduceHeader, u32>,
    reduces: Vec<ReduceHeader>,
}

impl BitwiseCoreBridge {
    fn from_expr(expr: &TensorExpr) -> Self {
        let mut atom_set = BTreeSet::new();
        let mut cond_set = BTreeSet::new();
        let mut reduce_set = BTreeSet::new();
        Self::collect(expr, &mut atom_set, &mut cond_set, &mut reduce_set);

        let atoms: Vec<TensorExpr> = atom_set.into_iter().collect();
        let mut atom_ids = BTreeMap::new();
        for (i, a) in atoms.iter().enumerate() {
            atom_ids.insert(a.clone(), i as u32);
        }

        let conds: Vec<Vec<IdxGuard>> = cond_set.into_iter().collect();
        let mut cond_ids = BTreeMap::new();
        for (i, c) in conds.iter().enumerate() {
            cond_ids.insert(c.clone(), i as u32);
        }

        let reduces: Vec<ReduceHeader> = reduce_set.into_iter().collect();
        let mut reduce_ids = BTreeMap::new();
        for (i, r) in reduces.iter().enumerate() {
            reduce_ids.insert(r.clone(), i as u32);
        }

        Self {
            atom_ids,
            atoms,
            cond_ids,
            conds,
            reduce_ids,
            reduces,
        }
    }

    fn collect(
        expr: &TensorExpr,
        atoms: &mut BTreeSet<TensorExpr>,
        conds: &mut BTreeSet<Vec<IdxGuard>>,
        reduces: &mut BTreeSet<ReduceHeader>,
    ) {
        match expr {
            TensorExpr::Const(_)
            | TensorExpr::ScalarParam(_)
            | TensorExpr::Load { .. }
            | TensorExpr::Opaque(_)
            | TensorExpr::TopK { .. }
            | TensorExpr::DequantElem { .. }
            | TensorExpr::QuantizeCode { .. }
            | TensorExpr::QuantizeScale { .. } => {
                atoms.insert(expr.clone());
            }
            TensorExpr::Unary { arg, .. } => Self::collect(arg, atoms, conds, reduces),
            TensorExpr::Binary { op, lhs, rhs } => {
                if bin_to_core_op(*op).is_some() {
                    Self::collect(lhs, atoms, conds, reduces);
                    Self::collect(rhs, atoms, conds, reduces);
                } else {
                    atoms.insert(expr.clone());
                }
            }
            TensorExpr::Fma { a, b, c } => {
                Self::collect(a, atoms, conds, reduces);
                Self::collect(b, atoms, conds, reduces);
                Self::collect(c, atoms, conds, reduces);
            }
            TensorExpr::Ite {
                cond,
                then_val,
                else_val,
            } => {
                conds.insert(cond.clone());
                Self::collect(then_val, atoms, conds, reduces);
                Self::collect(else_val, atoms, conds, reduces);
            }
            TensorExpr::Reduce {
                kind,
                bound_id,
                lo,
                hi,
                step,
                body,
            } => {
                if matches!(kind, ExprReduceKind::ArgMax) {
                    atoms.insert(expr.clone());
                } else {
                    reduces.insert((*bound_id, lo.clone(), hi.clone(), *step));
                    Self::collect(body, atoms, conds, reduces);
                }
            }
        }
    }

    fn intern(&self, expr: &TensorExpr) -> CoreMathExpr {
        match expr {
            TensorExpr::Const(_)
            | TensorExpr::ScalarParam(_)
            | TensorExpr::Load { .. }
            | TensorExpr::Opaque(_)
            | TensorExpr::TopK { .. }
            | TensorExpr::DequantElem { .. }
            | TensorExpr::QuantizeCode { .. }
            | TensorExpr::QuantizeScale { .. } => {
                CoreMathExpr::Atom(self.atom_ids.get(expr).copied().unwrap_or(0))
            }
            TensorExpr::Unary { op, arg } => {
                CoreMathExpr::Unary(unary_to_core_op(*op), Box::new(self.intern(arg)))
            }
            TensorExpr::Binary { op, lhs, rhs } => {
                if let Some(cop) = bin_to_core_op(*op) {
                    CoreMathExpr::Binary(
                        cop,
                        Box::new(self.intern(lhs)),
                        Box::new(self.intern(rhs)),
                    )
                } else {
                    CoreMathExpr::Atom(self.atom_ids.get(expr).copied().unwrap_or(0))
                }
            }
            TensorExpr::Fma { a, b, c } => CoreMathExpr::Fma(
                Box::new(self.intern(a)),
                Box::new(self.intern(b)),
                Box::new(self.intern(c)),
            ),
            TensorExpr::Ite {
                cond,
                then_val,
                else_val,
            } => CoreMathExpr::Ite(
                self.cond_ids.get(cond).copied().unwrap_or(0),
                Box::new(self.intern(then_val)),
                Box::new(self.intern(else_val)),
            ),
            TensorExpr::Reduce {
                kind,
                bound_id,
                lo,
                hi,
                step,
                body,
            } => {
                if matches!(kind, ExprReduceKind::ArgMax) {
                    return CoreMathExpr::Atom(self.atom_ids.get(expr).copied().unwrap_or(0));
                }
                let hdr = (*bound_id, lo.clone(), hi.clone(), *step);
                let rid = self.reduce_ids.get(&hdr).copied().unwrap_or(0);
                let core_body = Box::new(self.intern(body));
                match kind {
                    ExprReduceKind::Sum => CoreMathExpr::ReduceSum {
                        var_id: rid,
                        lo: 0,
                        hi: 1,
                        body: core_body,
                    },
                    ExprReduceKind::Max => CoreMathExpr::ReduceMax {
                        var_id: rid,
                        lo: 0,
                        hi: 1,
                        body: core_body,
                    },
                    ExprReduceKind::Min => CoreMathExpr::ReduceMin {
                        var_id: rid,
                        lo: 0,
                        hi: 1,
                        body: core_body,
                    },
                    ExprReduceKind::ArgMax => {
                        CoreMathExpr::Atom(self.atom_ids.get(expr).copied().unwrap_or(0))
                    }
                }
            }
        }
    }

    fn unintern(&self, core: &CoreMathExpr) -> TensorExpr {
        match core {
            CoreMathExpr::Const(r) => TensorExpr::Const(core_rat_to_scalar(*r)),
            CoreMathExpr::Atom(id) => self
                .atoms
                .get(*id as usize)
                .cloned()
                .unwrap_or_else(|| TensorExpr::Const(ScalarConst::from_int(0))),
            CoreMathExpr::Unary(op, arg) => expr_unary(core_op_to_unary(*op), self.unintern(arg)),
            CoreMathExpr::Binary(op, l, r) => {
                expr_binary(core_op_to_bin(*op), self.unintern(l), self.unintern(r))
            }
            CoreMathExpr::Fma(a, b, c) => TensorExpr::Fma {
                a: Box::new(self.unintern(a)),
                b: Box::new(self.unintern(b)),
                c: Box::new(self.unintern(c)),
            },
            CoreMathExpr::Ite(cid, t, f) => TensorExpr::Ite {
                cond: self.conds.get(*cid as usize).cloned().unwrap_or_default(),
                then_val: Box::new(self.unintern(t)),
                else_val: Box::new(self.unintern(f)),
            },
            CoreMathExpr::ReduceSum { var_id, body, .. } => {
                let (bound_id, lo, hi, step) = self
                    .reduces
                    .get(*var_id as usize)
                    .cloned()
                    .unwrap_or((0, IdxExpr::zero(), IdxExpr::zero(), 1));
                TensorExpr::Reduce {
                    kind: ExprReduceKind::Sum,
                    bound_id,
                    lo,
                    hi,
                    step,
                    body: Box::new(self.unintern(body)),
                }
            }
            CoreMathExpr::ReduceMax { var_id, body, .. } => {
                let (bound_id, lo, hi, step) = self
                    .reduces
                    .get(*var_id as usize)
                    .cloned()
                    .unwrap_or((0, IdxExpr::zero(), IdxExpr::zero(), 1));
                TensorExpr::Reduce {
                    kind: ExprReduceKind::Max,
                    bound_id,
                    lo,
                    hi,
                    step,
                    body: Box::new(self.unintern(body)),
                }
            }
            CoreMathExpr::ReduceMin { var_id, body, .. } => {
                let (bound_id, lo, hi, step) = self
                    .reduces
                    .get(*var_id as usize)
                    .cloned()
                    .unwrap_or((0, IdxExpr::zero(), IdxExpr::zero(), 1));
                TensorExpr::Reduce {
                    kind: ExprReduceKind::Min,
                    bound_id,
                    lo,
                    hi,
                    step,
                    body: Box::new(self.unintern(body)),
                }
            }
        }
    }
}

fn apply_core_bitwise_canon(expr: &TensorExpr) -> TensorExpr {
    let bridge = BitwiseCoreBridge::from_expr(expr);
    let core_in = bridge.intern(expr);
    let core_out = canonicalize_bitwise_core(&core_in);
    bridge.unintern(&core_out)
}

fn scalar_const_to_core_rat_alg(sc: &ScalarConst) -> Option<CoreRat> {
    if !sc.is_finite_f32() {
        return None;
    }
    let r = ExactRat::from_exact_alg(&sc.exact)?;
    if r.den <= 0 || r.num == i128::MIN {
        return None;
    }
    Some(CoreRat {
        num: r.num,
        den: r.den as u128,
    })
}

fn core_rat_to_scalar(r: CoreRat) -> ScalarConst {
    if let Ok(d) = i128::try_from(r.den)
        && d > 0
    {
        ScalarConst::from_rational(r.num, d)
    } else {
        ScalarConst::from_f64((r.num as f64) / (r.den as f64))
    }
}

const ALG_BOUND_VAR_BASE: u32 = 0x8000_0000;
const ALG_ATOM_DEP_TAG: u32 = 0x4000_0000;

struct AlgCoreBridge {
    atom_ids: BTreeMap<(TensorExpr, Vec<u32>), u32>,
    atoms: Vec<TensorExpr>,
    cond_ids: BTreeMap<Vec<IdxGuard>, u32>,
    conds: Vec<Vec<IdxGuard>>,
}

impl AlgCoreBridge {
    fn active_dep_ids(expr: &TensorExpr, active_bounds: &[u32]) -> Vec<u32> {
        let mut deps: Vec<u32> = active_bounds
            .iter()
            .copied()
            .filter(|&bid| mentions_bound(expr, bid))
            .collect();
        deps.sort_unstable();
        deps.dedup();
        deps
    }

    fn from_expr(expr: &TensorExpr) -> Self {
        let mut atom_set = BTreeSet::new();
        let mut cond_set = BTreeSet::new();
        let mut active_bounds = Vec::new();
        Self::collect(expr, &mut active_bounds, &mut atom_set, &mut cond_set);

        let atom_entries: Vec<(TensorExpr, Vec<u32>)> = atom_set.into_iter().collect();
        let mut atom_ids = BTreeMap::new();
        let mut atoms = Vec::with_capacity(atom_entries.len());
        for (i, (a, deps)) in atom_entries.into_iter().enumerate() {
            atom_ids.insert((a.clone(), deps), i as u32);
            atoms.push(a);
        }
        let conds: Vec<Vec<IdxGuard>> = cond_set.into_iter().collect();
        let mut cond_ids = BTreeMap::new();
        for (i, c) in conds.iter().enumerate() {
            cond_ids.insert(c.clone(), i as u32);
        }
        Self {
            atom_ids,
            atoms,
            cond_ids,
            conds,
        }
    }

    fn is_core_concrete_reduce(
        kind: ExprReduceKind,
        bound_id: u32,
        lo: &IdxExpr,
        hi: &IdxExpr,
        step: i64,
    ) -> Option<(i64, i64)> {
        if matches!(kind, ExprReduceKind::ArgMax) || step != 1 || bound_id >= 0x3fff_ffff {
            return None;
        }
        let l = lo.as_const()?;
        let h = hi.as_const()?;
        if matches!(kind, ExprReduceKind::Max | ExprReduceKind::Min) && h <= l {
            return None;
        }
        Some((l, h))
    }

    fn collect(
        expr: &TensorExpr,
        active_bounds: &mut Vec<u32>,
        atoms: &mut BTreeSet<(TensorExpr, Vec<u32>)>,
        conds: &mut BTreeSet<Vec<IdxGuard>>,
    ) {
        match expr {
            TensorExpr::Const(sc) => {
                if sc.exact != ExactAlg::Log2E && scalar_const_to_core_rat_alg(sc).is_none() {
                    let deps = Self::active_dep_ids(expr, active_bounds);
                    atoms.insert((expr.clone(), deps));
                }
            }
            TensorExpr::ScalarParam(_)
            | TensorExpr::Load { .. }
            | TensorExpr::Opaque(_)
            | TensorExpr::TopK { .. }
            | TensorExpr::DequantElem { .. }
            | TensorExpr::QuantizeCode { .. }
            | TensorExpr::QuantizeScale { .. } => {
                let deps = Self::active_dep_ids(expr, active_bounds);
                atoms.insert((expr.clone(), deps));
            }
            TensorExpr::Unary { arg, .. } => Self::collect(arg, active_bounds, atoms, conds),
            TensorExpr::Binary { op, lhs, rhs } => {
                if bin_to_core_op(*op).is_some() {
                    Self::collect(lhs, active_bounds, atoms, conds);
                    Self::collect(rhs, active_bounds, atoms, conds);
                } else {
                    let deps = Self::active_dep_ids(expr, active_bounds);
                    atoms.insert((expr.clone(), deps));
                }
            }
            TensorExpr::Fma { a, b, c } => {
                Self::collect(a, active_bounds, atoms, conds);
                Self::collect(b, active_bounds, atoms, conds);
                Self::collect(c, active_bounds, atoms, conds);
            }
            TensorExpr::Ite {
                cond,
                then_val,
                else_val,
            } => {
                conds.insert(cond.clone());
                Self::collect(then_val, active_bounds, atoms, conds);
                Self::collect(else_val, active_bounds, atoms, conds);
            }
            TensorExpr::Reduce {
                kind,
                bound_id,
                lo,
                hi,
                step,
                body,
            } => {
                if Self::is_core_concrete_reduce(*kind, *bound_id, lo, hi, *step).is_some() {
                    active_bounds.push(*bound_id);
                    Self::collect(body, active_bounds, atoms, conds);
                    active_bounds.pop();
                } else {
                    let deps = Self::active_dep_ids(expr, active_bounds);
                    atoms.insert((expr.clone(), deps));
                }
            }
        }
    }

    fn encode_atom(&self, expr: &TensorExpr, active_bounds: &[u32]) -> CoreMathExpr {
        let deps = Self::active_dep_ids(expr, active_bounds);
        let id = self
            .atom_ids
            .get(&(expr.clone(), deps.clone()))
            .copied()
            .unwrap_or(0);
        if deps.is_empty() {
            CoreMathExpr::Atom(id)
        } else {
            let mut dep_expr = CoreMathExpr::Atom(ALG_BOUND_VAR_BASE + deps[0]);
            for &bid in &deps[1..] {
                dep_expr = CoreMathExpr::Binary(
                    CoreBinOp::Max,
                    Box::new(dep_expr),
                    Box::new(CoreMathExpr::Atom(ALG_BOUND_VAR_BASE + bid)),
                );
            }
            CoreMathExpr::Unary(
                CoreUnaryOp::OpaqueSigned(ALG_ATOM_DEP_TAG | id),
                Box::new(dep_expr),
            )
        }
    }

    fn intern(&self, expr: &TensorExpr, active_bounds: &mut Vec<u32>) -> CoreMathExpr {
        match expr {
            TensorExpr::Const(sc) => {
                if sc.exact == ExactAlg::Log2E {
                    CoreMathExpr::Atom(CORE_LOG2E_ATOM_ID)
                } else if let Some(r) = scalar_const_to_core_rat_alg(sc) {
                    CoreMathExpr::Const(r)
                } else {
                    self.encode_atom(expr, active_bounds)
                }
            }
            TensorExpr::ScalarParam(_)
            | TensorExpr::Load { .. }
            | TensorExpr::Opaque(_)
            | TensorExpr::TopK { .. }
            | TensorExpr::DequantElem { .. }
            | TensorExpr::QuantizeCode { .. }
            | TensorExpr::QuantizeScale { .. } => self.encode_atom(expr, active_bounds),
            TensorExpr::Unary { op, arg } => CoreMathExpr::Unary(
                unary_to_core_op(*op),
                Box::new(self.intern(arg, active_bounds)),
            ),
            TensorExpr::Binary { op, lhs, rhs } => {
                if let Some(cop) = bin_to_core_op(*op) {
                    CoreMathExpr::Binary(
                        cop,
                        Box::new(self.intern(lhs, active_bounds)),
                        Box::new(self.intern(rhs, active_bounds)),
                    )
                } else {
                    self.encode_atom(expr, active_bounds)
                }
            }
            TensorExpr::Fma { a, b, c } => CoreMathExpr::Fma(
                Box::new(self.intern(a, active_bounds)),
                Box::new(self.intern(b, active_bounds)),
                Box::new(self.intern(c, active_bounds)),
            ),
            TensorExpr::Ite {
                cond,
                then_val,
                else_val,
            } => CoreMathExpr::Ite(
                self.cond_ids.get(cond).copied().unwrap_or(0),
                Box::new(self.intern(then_val, active_bounds)),
                Box::new(self.intern(else_val, active_bounds)),
            ),
            TensorExpr::Reduce {
                kind,
                bound_id,
                lo,
                hi,
                step,
                body,
            } => {
                if let Some((l, h)) = Self::is_core_concrete_reduce(*kind, *bound_id, lo, hi, *step)
                {
                    active_bounds.push(*bound_id);
                    let core_body = Box::new(self.intern(body, active_bounds));
                    active_bounds.pop();
                    let var_id = ALG_BOUND_VAR_BASE + *bound_id;
                    match kind {
                        ExprReduceKind::Sum => CoreMathExpr::ReduceSum {
                            var_id,
                            lo: l,
                            hi: h,
                            body: core_body,
                        },
                        ExprReduceKind::Max => CoreMathExpr::ReduceMax {
                            var_id,
                            lo: l,
                            hi: h,
                            body: core_body,
                        },
                        ExprReduceKind::Min => CoreMathExpr::ReduceMin {
                            var_id,
                            lo: l,
                            hi: h,
                            body: core_body,
                        },
                        ExprReduceKind::ArgMax => self.encode_atom(expr, active_bounds),
                    }
                } else {
                    self.encode_atom(expr, active_bounds)
                }
            }
        }
    }

    fn unintern(&self, core: &CoreMathExpr) -> TensorExpr {
        match core {
            CoreMathExpr::Const(r) => TensorExpr::Const(core_rat_to_scalar(*r)),
            CoreMathExpr::Atom(id) => {
                if *id == CORE_LOG2E_ATOM_ID {
                    TensorExpr::Const(ScalarConst::log2e())
                } else {
                    self.atoms
                        .get(*id as usize)
                        .cloned()
                        .unwrap_or_else(|| TensorExpr::Const(ScalarConst::from_int(0)))
                }
            }
            CoreMathExpr::Unary(CoreUnaryOp::OpaqueSigned(tag), _)
                if (*tag & ALG_ATOM_DEP_TAG) != 0 =>
            {
                let id = (*tag & !ALG_ATOM_DEP_TAG) as usize;
                self.atoms
                    .get(id)
                    .cloned()
                    .unwrap_or_else(|| TensorExpr::Const(ScalarConst::from_int(0)))
            }
            CoreMathExpr::Unary(op, arg) => expr_unary(core_op_to_unary(*op), self.unintern(arg)),
            CoreMathExpr::Binary(op, l, r) => {
                expr_binary(core_op_to_bin(*op), self.unintern(l), self.unintern(r))
            }
            CoreMathExpr::Fma(a, b, c) => TensorExpr::Fma {
                a: Box::new(self.unintern(a)),
                b: Box::new(self.unintern(b)),
                c: Box::new(self.unintern(c)),
            },
            CoreMathExpr::Ite(cid, t, f) => TensorExpr::Ite {
                cond: self.conds.get(*cid as usize).cloned().unwrap_or_default(),
                then_val: Box::new(self.unintern(t)),
                else_val: Box::new(self.unintern(f)),
            },
            CoreMathExpr::ReduceSum {
                var_id,
                lo,
                hi,
                body,
            } => TensorExpr::Reduce {
                kind: ExprReduceKind::Sum,
                bound_id: var_id.saturating_sub(ALG_BOUND_VAR_BASE),
                lo: IdxExpr::constant(*lo),
                hi: IdxExpr::constant(*hi),
                step: 1,
                body: Box::new(self.unintern(body)),
            },
            CoreMathExpr::ReduceMax {
                var_id,
                lo,
                hi,
                body,
            } => TensorExpr::Reduce {
                kind: ExprReduceKind::Max,
                bound_id: var_id.saturating_sub(ALG_BOUND_VAR_BASE),
                lo: IdxExpr::constant(*lo),
                hi: IdxExpr::constant(*hi),
                step: 1,
                body: Box::new(self.unintern(body)),
            },
            CoreMathExpr::ReduceMin {
                var_id,
                lo,
                hi,
                body,
            } => TensorExpr::Reduce {
                kind: ExprReduceKind::Min,
                bound_id: var_id.saturating_sub(ALG_BOUND_VAR_BASE),
                lo: IdxExpr::constant(*lo),
                hi: IdxExpr::constant(*hi),
                step: 1,
                body: Box::new(self.unintern(body)),
            },
        }
    }
}

fn prep_non_core_children_for_alg(expr: &TensorExpr) -> TensorExpr {
    match expr {
        TensorExpr::Const(_)
        | TensorExpr::ScalarParam(_)
        | TensorExpr::Load { .. }
        | TensorExpr::Opaque(_) => expr.clone(),
        TensorExpr::Unary { op, arg } => TensorExpr::Unary {
            op: *op,
            arg: Box::new(prep_non_core_children_for_alg(arg)),
        },
        TensorExpr::Binary { op, lhs, rhs } => {
            if bin_to_core_op(*op).is_some() {
                TensorExpr::Binary {
                    op: *op,
                    lhs: Box::new(prep_non_core_children_for_alg(lhs)),
                    rhs: Box::new(prep_non_core_children_for_alg(rhs)),
                }
            } else {
                TensorExpr::Binary {
                    op: *op,
                    lhs: Box::new(apply_core_algebraic_canon(lhs)),
                    rhs: Box::new(apply_core_algebraic_canon(rhs)),
                }
            }
        }
        TensorExpr::Fma { a, b, c } => TensorExpr::Fma {
            a: Box::new(prep_non_core_children_for_alg(a)),
            b: Box::new(prep_non_core_children_for_alg(b)),
            c: Box::new(prep_non_core_children_for_alg(c)),
        },
        TensorExpr::Ite {
            cond,
            then_val,
            else_val,
        } => TensorExpr::Ite {
            cond: cond.clone(),
            then_val: Box::new(prep_non_core_children_for_alg(then_val)),
            else_val: Box::new(prep_non_core_children_for_alg(else_val)),
        },
        TensorExpr::Reduce {
            kind,
            bound_id,
            lo,
            hi,
            step,
            body,
        } => {
            if AlgCoreBridge::is_core_concrete_reduce(*kind, *bound_id, lo, hi, *step).is_some() {
                TensorExpr::Reduce {
                    kind: *kind,
                    bound_id: *bound_id,
                    lo: lo.clone(),
                    hi: hi.clone(),
                    step: *step,
                    body: Box::new(prep_non_core_children_for_alg(body)),
                }
            } else {
                TensorExpr::Reduce {
                    kind: *kind,
                    bound_id: *bound_id,
                    lo: lo.clone(),
                    hi: hi.clone(),
                    step: *step,
                    body: Box::new(apply_core_algebraic_canon(body)),
                }
            }
        }
        TensorExpr::TopK {
            output,
            largest,
            tie_break,
            bound_id,
            lo,
            hi,
            rank,
            body,
        } => TensorExpr::TopK {
            output: *output,
            largest: *largest,
            tie_break: *tie_break,
            bound_id: *bound_id,
            lo: lo.clone(),
            hi: hi.clone(),
            rank: rank.clone(),
            body: Box::new(apply_core_algebraic_canon(body)),
        },
        TensorExpr::DequantElem {
            format,
            codes_buf,
            code_coords,
            scales_buf,
            scale_coords,
            tensor_scale,
        } => TensorExpr::DequantElem {
            format: *format,
            codes_buf: codes_buf.clone(),
            code_coords: code_coords.clone(),
            scales_buf: scales_buf.clone(),
            scale_coords: scale_coords.clone(),
            tensor_scale: tensor_scale
                .as_ref()
                .map(|ts| Box::new(apply_core_algebraic_canon(ts))),
        },
        TensorExpr::QuantizeCode {
            format,
            input,
            scale,
            tensor_scale,
        } => TensorExpr::QuantizeCode {
            format: *format,
            input: Box::new(apply_core_algebraic_canon(input)),
            scale: Box::new(apply_core_algebraic_canon(scale)),
            tensor_scale: tensor_scale
                .as_ref()
                .map(|ts| Box::new(apply_core_algebraic_canon(ts))),
        },
        TensorExpr::QuantizeScale {
            format,
            amax,
            tensor_scale,
        } => TensorExpr::QuantizeScale {
            format: *format,
            amax: Box::new(apply_core_algebraic_canon(amax)),
            tensor_scale: tensor_scale
                .as_ref()
                .map(|ts| Box::new(apply_core_algebraic_canon(ts))),
        },
    }
}

fn apply_core_algebraic_canon(expr: &TensorExpr) -> TensorExpr {
    let prepped = prep_non_core_children_for_alg(expr);
    let bridge = AlgCoreBridge::from_expr(&prepped);
    let mut active_bounds = Vec::new();
    let core_in = bridge.intern(&prepped, &mut active_bounds);
    let core_out = canonicalize_algebraic_core(&core_in);
    bridge.unintern(&core_out)
}

#[allow(clippy::too_many_arguments)]
fn expr_equiv_mod_lia(
    a: &TensorExpr,
    b: &TensorExpr,
    strict_bitwise: bool,
    guards: &[LinearCmp],
    extra: &[IdxGuard],
    vars: &VarTable,
    solver_mode: SolverMode,
    timeout_ms: u64,
    used_smt: &mut bool,
    cache: &mut smt_equiv::LiaEquivCache,
) -> bool {
    if !strict_bitwise && a == b {
        return true;
    }
    if let TensorExpr::Ite {
        cond,
        then_val,
        else_val,
    } = a
        && !matches!(b, TensorExpr::Ite { .. })
    {
        *used_smt = true;
        return match smt_equiv::check_guard_implied_qf_lia_cached(
            cond,
            guards,
            extra,
            vars,
            solver_mode,
            timeout_ms,
            cache,
        ) {
            Some(true) => expr_equiv_mod_lia(
                then_val,
                b,
                strict_bitwise,
                guards,
                extra,
                vars,
                solver_mode,
                timeout_ms,
                used_smt,
                cache,
            ),
            Some(false) => expr_equiv_mod_lia(
                else_val,
                b,
                strict_bitwise,
                guards,
                extra,
                vars,
                solver_mode,
                timeout_ms,
                used_smt,
                cache,
            ),
            None => false,
        };
    }
    if let TensorExpr::Ite {
        cond,
        then_val,
        else_val,
    } = b
        && !matches!(a, TensorExpr::Ite { .. })
    {
        *used_smt = true;
        return match smt_equiv::check_guard_implied_qf_lia_cached(
            cond,
            guards,
            extra,
            vars,
            solver_mode,
            timeout_ms,
            cache,
        ) {
            Some(true) => expr_equiv_mod_lia(
                a,
                then_val,
                strict_bitwise,
                guards,
                extra,
                vars,
                solver_mode,
                timeout_ms,
                used_smt,
                cache,
            ),
            Some(false) => expr_equiv_mod_lia(
                a,
                else_val,
                strict_bitwise,
                guards,
                extra,
                vars,
                solver_mode,
                timeout_ms,
                used_smt,
                cache,
            ),
            None => false,
        };
    }
    match (a, b) {
        (TensorExpr::Const(ca), TensorExpr::Const(cb)) => {
            if strict_bitwise {
                ca.f32_bits == cb.f32_bits
            } else {
                ca == cb
            }
        }
        (TensorExpr::ScalarParam(sa), TensorExpr::ScalarParam(sb)) => sa == sb,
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
                && coords_equiv_lia(
                    c1,
                    c2,
                    guards,
                    extra,
                    vars,
                    solver_mode,
                    timeout_ms,
                    used_smt,
                    cache,
                )
        }
        (TensorExpr::Unary { op: o1, arg: a1 }, TensorExpr::Unary { op: o2, arg: a2 }) => {
            o1 == o2
                && expr_equiv_mod_lia(
                    a1,
                    a2,
                    strict_bitwise,
                    guards,
                    extra,
                    vars,
                    solver_mode,
                    timeout_ms,
                    used_smt,
                    cache,
                )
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
        ) if o1 == o2 => {
            let direct = expr_equiv_mod_lia(
                l1,
                l2,
                strict_bitwise,
                guards,
                extra,
                vars,
                solver_mode,
                timeout_ms,
                used_smt,
                cache,
            ) && expr_equiv_mod_lia(
                r1,
                r2,
                strict_bitwise,
                guards,
                extra,
                vars,
                solver_mode,
                timeout_ms,
                used_smt,
                cache,
            );
            if direct {
                return true;
            }
            if matches!(
                o1,
                BinaryMathOp::Add | BinaryMathOp::Mul | BinaryMathOp::Max | BinaryMathOp::Min
            ) {
                expr_equiv_mod_lia(
                    l1,
                    r2,
                    strict_bitwise,
                    guards,
                    extra,
                    vars,
                    solver_mode,
                    timeout_ms,
                    used_smt,
                    cache,
                ) && expr_equiv_mod_lia(
                    r1,
                    l2,
                    strict_bitwise,
                    guards,
                    extra,
                    vars,
                    solver_mode,
                    timeout_ms,
                    used_smt,
                    cache,
                )
            } else {
                false
            }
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
            expr_equiv_mod_lia(
                c1,
                c2,
                strict_bitwise,
                guards,
                extra,
                vars,
                solver_mode,
                timeout_ms,
                used_smt,
                cache,
            ) && ((expr_equiv_mod_lia(
                a1,
                a2,
                strict_bitwise,
                guards,
                extra,
                vars,
                solver_mode,
                timeout_ms,
                used_smt,
                cache,
            ) && expr_equiv_mod_lia(
                b1,
                b2,
                strict_bitwise,
                guards,
                extra,
                vars,
                solver_mode,
                timeout_ms,
                used_smt,
                cache,
            )) || (expr_equiv_mod_lia(
                a1,
                b2,
                strict_bitwise,
                guards,
                extra,
                vars,
                solver_mode,
                timeout_ms,
                used_smt,
                cache,
            ) && expr_equiv_mod_lia(
                b1,
                a2,
                strict_bitwise,
                guards,
                extra,
                vars,
                solver_mode,
                timeout_ms,
                used_smt,
                cache,
            )))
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
            let cond_eq = if c1 == c2 {
                true
            } else {
                *used_smt = true;
                smt_equiv::check_guards_equiv_qf_lia_cached(
                    c1,
                    c2,
                    guards,
                    extra,
                    vars,
                    solver_mode,
                    timeout_ms,
                    cache,
                ) == SmtResult::Proved
            };
            if !cond_eq {
                return false;
            }
            let mut then_extra = extra.to_vec();
            then_extra.extend(c1.iter().cloned());
            expr_equiv_mod_lia(
                t1,
                t2,
                strict_bitwise,
                guards,
                &then_extra,
                vars,
                solver_mode,
                timeout_ms,
                used_smt,
                cache,
            ) && expr_equiv_mod_lia(
                e1,
                e2,
                strict_bitwise,
                guards,
                extra,
                vars,
                solver_mode,
                timeout_ms,
                used_smt,
                cache,
            )
        }
        (
            TensorExpr::Reduce {
                kind: k1,
                bound_id: b1,
                lo: l1,
                hi: h1,
                step: s1,
                body: body1,
            },
            TensorExpr::Reduce {
                kind: k2,
                bound_id: b2,
                lo: l2,
                hi: h2,
                step: s2,
                body: body2,
            },
        ) if k1 == k2 => {
            if b1 != b2
                || s1 != s2
                || !idx_equiv_lia(
                    l1,
                    l2,
                    guards,
                    extra,
                    vars,
                    solver_mode,
                    timeout_ms,
                    used_smt,
                    cache,
                )
                || !idx_equiv_lia(
                    h1,
                    h2,
                    guards,
                    extra,
                    vars,
                    solver_mode,
                    timeout_ms,
                    used_smt,
                    cache,
                )
            {
                return false;
            }
            let mut body_extra = extra.to_vec();
            body_extra.push(IdxGuard::new(IdxExpr::bound(*b1), CmpOp::Ge, l1.clone()));
            body_extra.push(IdxGuard::new(IdxExpr::bound(*b1), CmpOp::Lt, h1.clone()));
            expr_equiv_mod_lia(
                body1,
                body2,
                strict_bitwise,
                guards,
                &body_extra,
                vars,
                solver_mode,
                timeout_ms,
                used_smt,
                cache,
            )
        }
        (
            TensorExpr::TopK {
                output: o1,
                largest: lg1,
                tie_break: t1,
                bound_id: b1,
                lo: l1,
                hi: h1,
                rank: r1,
                body: body1,
            },
            TensorExpr::TopK {
                output: o2,
                largest: lg2,
                tie_break: t2,
                bound_id: b2,
                lo: l2,
                hi: h2,
                rank: r2,
                body: body2,
            },
        ) if o1 == o2
            && lg1 == lg2
            && (t1 == t2 || (!strict_bitwise && *o1 == TopKOutputKind::Value)) =>
        {
            if b1 != b2
                || !idx_equiv_lia(
                    l1,
                    l2,
                    guards,
                    extra,
                    vars,
                    solver_mode,
                    timeout_ms,
                    used_smt,
                    cache,
                )
                || !idx_equiv_lia(
                    h1,
                    h2,
                    guards,
                    extra,
                    vars,
                    solver_mode,
                    timeout_ms,
                    used_smt,
                    cache,
                )
                || !idx_equiv_lia(
                    r1,
                    r2,
                    guards,
                    extra,
                    vars,
                    solver_mode,
                    timeout_ms,
                    used_smt,
                    cache,
                )
            {
                return false;
            }
            let mut body_extra = extra.to_vec();
            body_extra.push(IdxGuard::new(IdxExpr::bound(*b1), CmpOp::Ge, l1.clone()));
            body_extra.push(IdxGuard::new(IdxExpr::bound(*b1), CmpOp::Lt, h1.clone()));
            expr_equiv_mod_lia(
                body1,
                body2,
                strict_bitwise,
                guards,
                &body_extra,
                vars,
                solver_mode,
                timeout_ms,
                used_smt,
                cache,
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
                && coords_equiv_lia(
                    cc1,
                    cc2,
                    guards,
                    extra,
                    vars,
                    solver_mode,
                    timeout_ms,
                    used_smt,
                    cache,
                )
                && coords_equiv_lia(
                    sc1,
                    sc2,
                    guards,
                    extra,
                    vars,
                    solver_mode,
                    timeout_ms,
                    used_smt,
                    cache,
                )
                && match (ts1, ts2) {
                    (None, None) => true,
                    (Some(x), Some(y)) => expr_equiv_mod_lia(
                        x,
                        y,
                        strict_bitwise,
                        guards,
                        extra,
                        vars,
                        solver_mode,
                        timeout_ms,
                        used_smt,
                        cache,
                    ),
                    _ => false,
                }
        }
        (
            TensorExpr::QuantizeCode {
                format: f1,
                input: i1,
                scale: s1,
                tensor_scale: ts1,
            },
            TensorExpr::QuantizeCode {
                format: f2,
                input: i2,
                scale: s2,
                tensor_scale: ts2,
            },
        ) => {
            f1 == f2
                && expr_equiv_mod_lia(
                    i1,
                    i2,
                    strict_bitwise,
                    guards,
                    extra,
                    vars,
                    solver_mode,
                    timeout_ms,
                    used_smt,
                    cache,
                )
                && expr_equiv_mod_lia(
                    s1,
                    s2,
                    strict_bitwise,
                    guards,
                    extra,
                    vars,
                    solver_mode,
                    timeout_ms,
                    used_smt,
                    cache,
                )
                && match (ts1, ts2) {
                    (None, None) => true,
                    (Some(x), Some(y)) => expr_equiv_mod_lia(
                        x,
                        y,
                        strict_bitwise,
                        guards,
                        extra,
                        vars,
                        solver_mode,
                        timeout_ms,
                        used_smt,
                        cache,
                    ),
                    _ => false,
                }
        }
        (
            TensorExpr::QuantizeScale {
                format: f1,
                amax: a1,
                tensor_scale: ts1,
            },
            TensorExpr::QuantizeScale {
                format: f2,
                amax: a2,
                tensor_scale: ts2,
            },
        ) => {
            f1 == f2
                && expr_equiv_mod_lia(
                    a1,
                    a2,
                    strict_bitwise,
                    guards,
                    extra,
                    vars,
                    solver_mode,
                    timeout_ms,
                    used_smt,
                    cache,
                )
                && match (ts1, ts2) {
                    (None, None) => true,
                    (Some(x), Some(y)) => expr_equiv_mod_lia(
                        x,
                        y,
                        strict_bitwise,
                        guards,
                        extra,
                        vars,
                        solver_mode,
                        timeout_ms,
                        used_smt,
                        cache,
                    ),
                    _ => false,
                }
        }
        _ => false,
    }
}

#[allow(clippy::too_many_arguments)]
fn idx_equiv_lia(
    a: &IdxExpr,
    b: &IdxExpr,
    guards: &[LinearCmp],
    extra: &[IdxGuard],
    vars: &VarTable,
    solver_mode: SolverMode,
    timeout_ms: u64,
    used_smt: &mut bool,
    cache: &mut smt_equiv::LiaEquivCache,
) -> bool {
    if a == b {
        return true;
    }
    *used_smt = true;
    smt_equiv::check_idx_equiv_qf_lia_cached(
        a,
        b,
        guards,
        extra,
        vars,
        solver_mode,
        timeout_ms,
        cache,
    ) == SmtResult::Proved
}

#[allow(clippy::too_many_arguments)]
fn coords_equiv_lia(
    a: &[IdxExpr],
    b: &[IdxExpr],
    guards: &[LinearCmp],
    extra: &[IdxGuard],
    vars: &VarTable,
    solver_mode: SolverMode,
    timeout_ms: u64,
    used_smt: &mut bool,
    cache: &mut smt_equiv::LiaEquivCache,
) -> bool {
    a.len() == b.len()
        && a.iter().zip(b.iter()).all(|(x, y)| {
            idx_equiv_lia(
                x,
                y,
                guards,
                extra,
                vars,
                solver_mode,
                timeout_ms,
                used_smt,
                cache,
            )
        })
}

// ============================================================================
// Tier-1 ExactAlgebraic Canonicalizer
// ============================================================================

/// Canonicalizes `expr` under `NumericsMode::ExactAlgebraic` to a deterministic normal form.
pub fn canonicalize_algebraic(
    expr: &TensorExpr,
    guards: &[LinearCmp],
    spec: &OpSpec,
    var_table: &VarTable,
) -> TensorExpr {
    let basis = SpecBasis::from_spec(spec);
    let empty_bounds = BTreeMap::new();
    let idx_guards: Vec<IdxGuard> = guards
        .iter()
        .map(|c| {
            let raw = IdxGuard::from_linear_cmp(c);
            canonicalize_int_guard(
                IdxGuard::new(
                    normalize_idx_with_ctx(&raw.lhs, &empty_bounds, spec, var_table),
                    raw.op,
                    normalize_idx_with_ctx(&raw.rhs, &empty_bounds, spec, var_table),
                ),
                spec,
                var_table,
            )
        })
        .collect();
    let mut cur = alpha_rename_debruijn(expr);

    for _ in 0..6 {
        let preprocessed = preprocess_algebraic(&cur, &basis);
        let idx_norm = normalize_indices_and_guards(
            &preprocessed,
            &idx_guards,
            &BTreeMap::new(),
            spec,
            var_table,
        );
        let red_norm = normalize_reductions(&idx_norm, &idx_guards, spec, var_table);
        let core_norm = apply_core_algebraic_canon(&red_norm);
        let math_norm = rewrite_transcendentals_and_divs(&core_norm);
        let poly_norm = normalize_ratpoly(&math_norm);
        let renamed = alpha_rename_debruijn(&poly_norm);
        if renamed == cur {
            break;
        }
        cur = renamed;
    }
    cur
}

fn contains_sum_node(e: &TensorExpr) -> bool {
    match e {
        TensorExpr::Reduce {
            kind: ExprReduceKind::Sum,
            ..
        } => true,
        TensorExpr::Reduce { body, .. } | TensorExpr::TopK { body, .. } => contains_sum_node(body),
        TensorExpr::Unary { arg, .. } => contains_sum_node(arg),
        TensorExpr::Binary { lhs, rhs, .. } => contains_sum_node(lhs) || contains_sum_node(rhs),
        TensorExpr::Fma { a, b, c } => {
            contains_sum_node(a) || contains_sum_node(b) || contains_sum_node(c)
        }
        TensorExpr::Ite {
            then_val, else_val, ..
        } => contains_sum_node(then_val) || contains_sum_node(else_val),
        _ => false,
    }
}

fn expand_small_const_sums(e: &TensorExpr) -> TensorExpr {
    match e {
        TensorExpr::Reduce {
            kind: ExprReduceKind::Sum,
            bound_id,
            lo,
            hi,
            step,
            body,
        } => {
            let b_exp = expand_small_const_sums(body);
            if *step > 0
                && let (Some(l), Some(h)) = (lo.as_const(), hi.as_const())
            {
                let span = h.saturating_sub(l);
                let trips = if span <= 0 { 0 } else { (span - 1) / *step + 1 };
                if trips == 0 {
                    return TensorExpr::Const(ScalarConst::from_int(0));
                }
                if trips <= MAX_SMALL_SUM_EXPAND {
                    let mut acc = subst_bound(&b_exp, *bound_id, &IdxExpr::constant(l));
                    for i in 1..trips {
                        let k_val = l + i * *step;
                        let term = subst_bound(&b_exp, *bound_id, &IdxExpr::constant(k_val));
                        acc = expr_add(acc, term);
                    }
                    return acc;
                }
            }
            TensorExpr::Reduce {
                kind: ExprReduceKind::Sum,
                bound_id: *bound_id,
                lo: lo.clone(),
                hi: hi.clone(),
                step: *step,
                body: Box::new(b_exp),
            }
        }
        TensorExpr::Unary { op, arg } => TensorExpr::Unary {
            op: *op,
            arg: Box::new(expand_small_const_sums(arg)),
        },
        TensorExpr::Binary { op, lhs, rhs } => TensorExpr::Binary {
            op: *op,
            lhs: Box::new(expand_small_const_sums(lhs)),
            rhs: Box::new(expand_small_const_sums(rhs)),
        },
        TensorExpr::Fma { a, b, c } => TensorExpr::Fma {
            a: Box::new(expand_small_const_sums(a)),
            b: Box::new(expand_small_const_sums(b)),
            c: Box::new(expand_small_const_sums(c)),
        },
        TensorExpr::Ite {
            cond,
            then_val,
            else_val,
        } => TensorExpr::Ite {
            cond: cond.clone(),
            then_val: Box::new(expand_small_const_sums(then_val)),
            else_val: Box::new(expand_small_const_sums(else_val)),
        },
        TensorExpr::TopK {
            output,
            largest,
            tie_break,
            bound_id,
            lo,
            hi,
            rank,
            body,
        } => TensorExpr::TopK {
            output: *output,
            largest: *largest,
            tie_break: *tie_break,
            bound_id: *bound_id,
            lo: lo.clone(),
            hi: hi.clone(),
            rank: rank.clone(),
            body: Box::new(expand_small_const_sums(body)),
        },
        other => other.clone(),
    }
}

fn maybe_expand_mismatched_small_sums(
    expr: &TensorExpr,
    peer: &TensorExpr,
    guards: &[LinearCmp],
    spec: &OpSpec,
    vars: &VarTable,
) -> TensorExpr {
    if contains_sum_node(expr) && !contains_sum_node(peer) {
        let expanded = expand_small_const_sums(expr);
        if expanded != *expr {
            return canonicalize_algebraic(&expanded, guards, spec, vars);
        }
    }
    expr.clone()
}

// --- De Bruijn alpha-renaming ---

fn alpha_rename_debruijn(expr: &TensorExpr) -> TensorExpr {
    let mut env = BTreeMap::new();
    alpha_rename_inner(expr, 0, &mut env)
}

fn subst_idx_env(idx: &IdxExpr, env: &BTreeMap<u32, IdxExpr>) -> IdxExpr {
    if env.is_empty() {
        return idx.clone();
    }
    let mut acc = IdxExpr::constant(idx.constant);
    for (atom, &coeff) in &idx.terms {
        let repl = match atom {
            IdxAtom::Bound(id) => env.get(id).cloned().unwrap_or_else(|| IdxExpr::bound(*id)),
            IdxAtom::FloorDiv(inner, d) => subst_idx_env(inner, env).floor_div(*d),
            IdxAtom::FloorMod(inner, d) => subst_idx_env(inner, env).floor_mod(*d),
            IdxAtom::LoadInt { buf, coords } => IdxExpr::load_int(
                buf.clone(),
                coords.iter().map(|c| subst_idx_env(c, env)).collect(),
            ),
            IdxAtom::Var(vid) => IdxExpr::var(*vid),
        };
        acc = acc.add(&repl.scale(coeff));
    }
    acc
}

fn alpha_rename_inner(
    expr: &TensorExpr,
    depth: u32,
    env: &mut BTreeMap<u32, IdxExpr>,
) -> TensorExpr {
    match expr {
        TensorExpr::Const(_) | TensorExpr::ScalarParam(_) | TensorExpr::Opaque(_) => expr.clone(),
        TensorExpr::Load { buf, coords } => TensorExpr::Load {
            buf: buf.clone(),
            coords: coords.iter().map(|c| subst_idx_env(c, env)).collect(),
        },
        TensorExpr::Unary { op, arg } => TensorExpr::Unary {
            op: *op,
            arg: Box::new(alpha_rename_inner(arg, depth, env)),
        },
        TensorExpr::Binary { op, lhs, rhs } => TensorExpr::Binary {
            op: *op,
            lhs: Box::new(alpha_rename_inner(lhs, depth, env)),
            rhs: Box::new(alpha_rename_inner(rhs, depth, env)),
        },
        TensorExpr::Fma { a, b, c } => TensorExpr::Fma {
            a: Box::new(alpha_rename_inner(a, depth, env)),
            b: Box::new(alpha_rename_inner(b, depth, env)),
            c: Box::new(alpha_rename_inner(c, depth, env)),
        },
        TensorExpr::Ite {
            cond,
            then_val,
            else_val,
        } => TensorExpr::Ite {
            cond: cond
                .iter()
                .map(|g| {
                    IdxGuard::new(subst_idx_env(&g.lhs, env), g.op, subst_idx_env(&g.rhs, env))
                })
                .collect(),
            then_val: Box::new(alpha_rename_inner(then_val, depth, env)),
            else_val: Box::new(alpha_rename_inner(else_val, depth, env)),
        },
        TensorExpr::Reduce {
            kind,
            bound_id,
            lo,
            hi,
            step,
            body,
        } => {
            let new_lo = subst_idx_env(lo, env);
            let new_hi = subst_idx_env(hi, env);
            let prev = env.insert(*bound_id, IdxExpr::bound(depth));
            let new_body = alpha_rename_inner(body, depth + 1, env);
            if let Some(old) = prev {
                env.insert(*bound_id, old);
            } else {
                env.remove(bound_id);
            }
            TensorExpr::Reduce {
                kind: *kind,
                bound_id: depth,
                lo: new_lo,
                hi: new_hi,
                step: *step,
                body: Box::new(new_body),
            }
        }
        TensorExpr::TopK {
            output,
            largest,
            tie_break,
            bound_id,
            lo,
            hi,
            rank,
            body,
        } => {
            let new_lo = subst_idx_env(lo, env);
            let new_hi = subst_idx_env(hi, env);
            let new_rank = subst_idx_env(rank, env);
            let prev = env.insert(*bound_id, IdxExpr::bound(depth));
            let new_body = alpha_rename_inner(body, depth + 1, env);
            if let Some(old) = prev {
                env.insert(*bound_id, old);
            } else {
                env.remove(bound_id);
            }
            TensorExpr::TopK {
                output: *output,
                largest: *largest,
                tie_break: *tie_break,
                bound_id: depth,
                lo: new_lo,
                hi: new_hi,
                rank: new_rank,
                body: Box::new(new_body),
            }
        }
        TensorExpr::DequantElem {
            format,
            codes_buf,
            code_coords,
            scales_buf,
            scale_coords,
            tensor_scale,
        } => TensorExpr::DequantElem {
            format: *format,
            codes_buf: codes_buf.clone(),
            code_coords: code_coords.iter().map(|c| subst_idx_env(c, env)).collect(),
            scales_buf: scales_buf.clone(),
            scale_coords: scale_coords.iter().map(|c| subst_idx_env(c, env)).collect(),
            tensor_scale: tensor_scale
                .as_ref()
                .map(|ts| Box::new(alpha_rename_inner(ts, depth, env))),
        },
        TensorExpr::QuantizeCode {
            format,
            input,
            scale,
            tensor_scale,
        } => TensorExpr::QuantizeCode {
            format: *format,
            input: Box::new(alpha_rename_inner(input, depth, env)),
            scale: Box::new(alpha_rename_inner(scale, depth, env)),
            tensor_scale: tensor_scale
                .as_ref()
                .map(|ts| Box::new(alpha_rename_inner(ts, depth, env))),
        },
        TensorExpr::QuantizeScale {
            format,
            amax,
            tensor_scale,
        } => TensorExpr::QuantizeScale {
            format: *format,
            amax: Box::new(alpha_rename_inner(amax, depth, env)),
            tensor_scale: tensor_scale
                .as_ref()
                .map(|ts| Box::new(alpha_rename_inner(ts, depth, env))),
        },
    }
}

/// Extracts `(x, c)` from a product `x * c` or `c * x` where `c` is a raw finite dyadic literal.
fn as_raw_dyadic_mul_pair<'a>(
    a: &'a TensorExpr,
    b: &'a TensorExpr,
) -> Option<(&'a TensorExpr, &'a ScalarConst)> {
    match (a, b) {
        (x, TensorExpr::Const(c))
            if matches!(c.exact, ExactAlg::Dyadic { .. }) && c.is_finite_f32() =>
        {
            Some((x, c))
        }
        (TensorExpr::Const(c), x)
            if matches!(c.exact, ExactAlg::Dyadic { .. }) && c.is_finite_f32() =>
        {
            Some((x, c))
        }
        _ => None,
    }
}

/// Combines a compensated double-single hi/lo literal pair `(c_hi, c_lo)` (where `|c_lo| < |c_hi| * 2^-16`)
/// into their exact dyadic sum before `SpecBasis` snapping, preventing premature snapping of `c_hi`
/// from double-counting the residual `c_lo`.
fn try_combine_hilo_const_pair(c1: &ScalarConst, c2: &ScalarConst) -> Option<ScalarConst> {
    let v1 = c1.to_f64();
    let v2 = c2.to_f64();
    if !v1.is_finite() || !v2.is_finite() || v1 == 0.0 || v2 == 0.0 {
        return None;
    }
    let (hi_abs, lo_abs) = if v1.abs() >= v2.abs() {
        (v1.abs(), v2.abs())
    } else {
        (v2.abs(), v1.abs())
    };
    if lo_abs >= hi_abs * (1.0 / 65536.0) {
        return None;
    }
    let d1 = crate::hw_numerics::Dy::from_f32_bits(c1.f32_bits)?;
    let d2 = crate::hw_numerics::Dy::from_f32_bits(c2.f32_bits)?;
    if f64::from(f32::from_bits(c1.f32_bits)) != v1 || f64::from(f32::from_bits(c2.f32_bits)) != v2
    {
        return None;
    }
    let sum_lo = d1.add_down(d2);
    let sum_hi = d1.add_up(d2);
    if sum_lo != sum_hi {
        return None;
    }
    let sum_f64 = v1 + v2;
    if !sum_f64.is_finite() || sum_f64 == 0.0 {
        return None;
    }
    let shift = i32::try_from(sum_lo.e).ok()?;
    Some(ScalarConst {
        f32_bits: (sum_f64 as f32).to_bits(),
        exact: ExactAlg::normalized_dyadic(sum_lo.m, shift),
    })
}

/// Algebraic preprocessing pass: snap constants against `SpecBasis`, elide implicit rounding,
/// decompose `Fma`, normalize `Sub` and `Neg` into `Add`/`Mul(-1, _)`, and factor
/// `DequantElem.tensor_scale`.
fn preprocess_algebraic(expr: &TensorExpr, basis: &SpecBasis) -> TensorExpr {
    match expr {
        TensorExpr::Const(sc) => basis.snap(sc),
        TensorExpr::ScalarParam(_) | TensorExpr::Load { .. } | TensorExpr::Opaque(_) => {
            expr.clone()
        }
        TensorExpr::Unary { op, arg } => {
            let a = preprocess_algebraic(arg, basis);
            match op {
                UnaryMathOp::RoundTo(_) if !basis.preserve_rounding => a,
                UnaryMathOp::Neg => {
                    if let TensorExpr::Const(sc) = &a
                        && let Some(r) = ExactRat::from_exact_alg(&sc.exact)
                    {
                        return TensorExpr::Const(r.neg().to_scalar_const());
                    }
                    expr_mul(TensorExpr::Const(ScalarConst::from_int(-1)), a)
                }
                other => TensorExpr::Unary {
                    op: *other,
                    arg: Box::new(a),
                },
            }
        }
        TensorExpr::Binary { op, lhs, rhs } => {
            // Fold compensated double-single pair `x * c_lo + (x * c_hi + rest)` or `x * c_lo + x * c_hi`
            // before snapping individual literals.
            if *op == BinaryMathOp::Add {
                let outer_pair = match lhs.as_ref() {
                    TensorExpr::Binary {
                        op: BinaryMathOp::Mul,
                        lhs: ml,
                        rhs: mr,
                    } => as_raw_dyadic_mul_pair(ml, mr).map(|p| (p, rhs.as_ref())),
                    _ => match rhs.as_ref() {
                        TensorExpr::Binary {
                            op: BinaryMathOp::Mul,
                            lhs: ml,
                            rhs: mr,
                        } => as_raw_dyadic_mul_pair(ml, mr).map(|p| (p, lhs.as_ref())),
                        _ => None,
                    },
                };
                if let Some(((x1, c1), other)) = outer_pair {
                    match other {
                        TensorExpr::Fma {
                            a: ia,
                            b: ib,
                            c: ic,
                        } => {
                            if let Some((x2, c2)) = as_raw_dyadic_mul_pair(ia, ib)
                                && x1 == x2
                                && let Some(c_sum) = try_combine_hilo_const_pair(c1, c2)
                            {
                                return expr_add(
                                    expr_mul(preprocess_algebraic(x1, basis), basis.snap(&c_sum)),
                                    preprocess_algebraic(ic, basis),
                                );
                            }
                        }
                        TensorExpr::Binary {
                            op: BinaryMathOp::Mul,
                            lhs: il,
                            rhs: ir,
                        } => {
                            if let Some((x2, c2)) = as_raw_dyadic_mul_pair(il, ir)
                                && x1 == x2
                                && let Some(c_sum) = try_combine_hilo_const_pair(c1, c2)
                            {
                                return expr_mul(
                                    preprocess_algebraic(x1, basis),
                                    basis.snap(&c_sum),
                                );
                            }
                        }
                        TensorExpr::Binary {
                            op: BinaryMathOp::Add,
                            lhs: il,
                            rhs: ir,
                        } => {
                            for (cand_mul, rest) in
                                [(il.as_ref(), ir.as_ref()), (ir.as_ref(), il.as_ref())]
                            {
                                if let TensorExpr::Binary {
                                    op: BinaryMathOp::Mul,
                                    lhs: ml,
                                    rhs: mr,
                                } = cand_mul
                                    && let Some((x2, c2)) = as_raw_dyadic_mul_pair(ml, mr)
                                    && x1 == x2
                                    && let Some(c_sum) = try_combine_hilo_const_pair(c1, c2)
                                {
                                    return expr_add(
                                        expr_mul(
                                            preprocess_algebraic(x1, basis),
                                            basis.snap(&c_sum),
                                        ),
                                        preprocess_algebraic(rest, basis),
                                    );
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
            let l = preprocess_algebraic(lhs, basis);
            let r = preprocess_algebraic(rhs, basis);
            match op {
                BinaryMathOp::Sub => {
                    expr_add(l, expr_mul(TensorExpr::Const(ScalarConst::from_int(-1)), r))
                }
                other => TensorExpr::Binary {
                    op: *other,
                    lhs: Box::new(l),
                    rhs: Box::new(r),
                },
            }
        }
        TensorExpr::Fma { a, b, c } => {
            // Fold compensated double-single FMA chain `fma(x, c_lo, fma(x, c_hi, rest))` (or
            // `fma(x, c_lo, x * c_hi + rest)`) before `SpecBasis::snap` snaps `c_hi` alone.
            if let Some((x1, c1)) = as_raw_dyadic_mul_pair(a, b) {
                match c.as_ref() {
                    TensorExpr::Fma {
                        a: ia,
                        b: ib,
                        c: ic,
                    } => {
                        if let Some((x2, c2)) = as_raw_dyadic_mul_pair(ia, ib)
                            && x1 == x2
                            && let Some(c_sum) = try_combine_hilo_const_pair(c1, c2)
                        {
                            return expr_add(
                                expr_mul(preprocess_algebraic(x1, basis), basis.snap(&c_sum)),
                                preprocess_algebraic(ic, basis),
                            );
                        }
                    }
                    TensorExpr::Binary {
                        op: BinaryMathOp::Mul,
                        lhs: il,
                        rhs: ir,
                    } => {
                        if let Some((x2, c2)) = as_raw_dyadic_mul_pair(il, ir)
                            && x1 == x2
                            && let Some(c_sum) = try_combine_hilo_const_pair(c1, c2)
                        {
                            return expr_mul(preprocess_algebraic(x1, basis), basis.snap(&c_sum));
                        }
                    }
                    TensorExpr::Binary {
                        op: BinaryMathOp::Add,
                        lhs: il,
                        rhs: ir,
                    } => {
                        for (cand_mul, rest) in
                            [(il.as_ref(), ir.as_ref()), (ir.as_ref(), il.as_ref())]
                        {
                            if let TensorExpr::Binary {
                                op: BinaryMathOp::Mul,
                                lhs: ml,
                                rhs: mr,
                            } = cand_mul
                                && let Some((x2, c2)) = as_raw_dyadic_mul_pair(ml, mr)
                                && x1 == x2
                                && let Some(c_sum) = try_combine_hilo_const_pair(c1, c2)
                            {
                                return expr_add(
                                    expr_mul(preprocess_algebraic(x1, basis), basis.snap(&c_sum)),
                                    preprocess_algebraic(rest, basis),
                                );
                            }
                        }
                    }
                    _ => {}
                }
            }
            let ea = preprocess_algebraic(a, basis);
            let eb = preprocess_algebraic(b, basis);
            let ec = preprocess_algebraic(c, basis);
            expr_add(expr_mul(ea, eb), ec)
        }
        TensorExpr::Ite {
            cond,
            then_val,
            else_val,
        } => TensorExpr::Ite {
            cond: cond.clone(),
            then_val: Box::new(preprocess_algebraic(then_val, basis)),
            else_val: Box::new(preprocess_algebraic(else_val, basis)),
        },
        TensorExpr::Reduce {
            kind,
            bound_id,
            lo,
            hi,
            step,
            body,
        } => TensorExpr::Reduce {
            kind: *kind,
            bound_id: *bound_id,
            lo: lo.clone(),
            hi: hi.clone(),
            step: *step,
            body: Box::new(preprocess_algebraic(body, basis)),
        },
        TensorExpr::TopK {
            output,
            largest,
            tie_break,
            bound_id,
            lo,
            hi,
            rank,
            body,
        } => TensorExpr::TopK {
            output: *output,
            largest: *largest,
            tie_break: *tie_break,
            bound_id: *bound_id,
            lo: lo.clone(),
            hi: hi.clone(),
            rank: rank.clone(),
            body: Box::new(preprocess_algebraic(body, basis)),
        },
        TensorExpr::DequantElem {
            format,
            codes_buf,
            code_coords,
            scales_buf,
            scale_coords,
            tensor_scale,
        } => {
            let core = TensorExpr::DequantElem {
                format: *format,
                codes_buf: codes_buf.clone(),
                code_coords: code_coords.clone(),
                scales_buf: scales_buf.clone(),
                scale_coords: scale_coords.clone(),
                tensor_scale: None,
            };
            if let Some(ts) = tensor_scale {
                expr_mul(core, preprocess_algebraic(ts, basis))
            } else {
                core
            }
        }
        TensorExpr::QuantizeCode {
            format,
            input,
            scale,
            tensor_scale,
        } => TensorExpr::QuantizeCode {
            format: *format,
            input: Box::new(preprocess_algebraic(input, basis)),
            scale: Box::new(preprocess_algebraic(scale, basis)),
            tensor_scale: tensor_scale
                .as_ref()
                .map(|ts| Box::new(preprocess_algebraic(ts, basis))),
        },
        TensorExpr::QuantizeScale {
            format,
            amax,
            tensor_scale,
        } => TensorExpr::QuantizeScale {
            format: *format,
            amax: Box::new(preprocess_algebraic(amax, basis)),
            tensor_scale: tensor_scale
                .as_ref()
                .map(|ts| Box::new(preprocess_algebraic(ts, basis))),
        },
    }
}

// --- Index & Guard Normalization with Static Interval Bounds ---

#[derive(Clone)]
struct BoundRange {
    lo: IdxExpr,
    hi: IdxExpr,
    step: i64,
}

fn idx_static_bounds(
    e: &IdxExpr,
    bound_ranges: &BTreeMap<u32, BoundRange>,
    vars: &VarTable,
) -> Option<(i64, i64)> {
    e.static_bounds_with(vars, &|bid| {
        let r = bound_ranges.get(&bid)?;
        let rl = r.lo.as_const()?;
        let rh = r.hi.as_const()?;
        (rh > rl).then_some((rl, rh - 1))
    })
}

fn is_unsigned_int_buf(buf: &str, spec: &OpSpec) -> bool {
    spec.params.iter().any(|p| {
        matches!(
            p,
            ParamSpec::Buffer {
                name,
                dtype: SpecDType::U8 | SpecDType::U16 | SpecDType::U32 | SpecDType::U64,
                ..
            } if name == buf
        )
    })
}

fn idx_is_provably_nonneg_with_spec(e: &IdxExpr, spec: &OpSpec, vars: &VarTable) -> bool {
    if idx_is_provably_nonneg(e, vars) {
        return true;
    }
    e.constant >= 0
        && e.terms.iter().all(|(atom, &coeff)| {
            coeff > 0
                && match atom {
                    IdxAtom::Var(vid) => vars
                        .get(*vid)
                        .and_then(|v| v.min_val)
                        .is_some_and(|m| m >= 0),
                    IdxAtom::LoadInt { buf, .. } => is_unsigned_int_buf(buf, spec),
                    IdxAtom::FloorDiv(inner, d) if *d > 0 => {
                        idx_is_provably_nonneg_with_spec(inner, spec, vars)
                    }
                    IdxAtom::FloorMod(_, d) if *d > 0 => true,
                    _ => false,
                }
        })
}

fn canonicalize_int_guard(g: IdxGuard, spec: &OpSpec, vars: &VarTable) -> IdxGuard {
    let g = match g.op {
        CmpOp::Le => IdxGuard::new(g.lhs, CmpOp::Lt, g.rhs.add(&IdxExpr::constant(1))),
        CmpOp::Gt => IdxGuard::new(g.lhs, CmpOp::Ge, g.rhs.add(&IdxExpr::constant(1))),
        _ => g,
    };
    // For provably non-negative integer expressions `x >= 0`:
    // `x != 0` <=> `x >= 1` and `x < 1` <=> `x == 0`.
    match g.op {
        CmpOp::Ne => {
            if g.rhs.is_zero() && idx_is_provably_nonneg_with_spec(&g.lhs, spec, vars) {
                return IdxGuard::new(g.lhs, CmpOp::Ge, IdxExpr::constant(1));
            }
            if g.lhs.is_zero() && idx_is_provably_nonneg_with_spec(&g.rhs, spec, vars) {
                return IdxGuard::new(g.rhs, CmpOp::Ge, IdxExpr::constant(1));
            }
            g
        }
        CmpOp::Lt => {
            if g.rhs.as_const() == Some(1) && idx_is_provably_nonneg_with_spec(&g.lhs, spec, vars) {
                return IdxGuard::new(g.lhs, CmpOp::Eq, IdxExpr::zero());
            }
            g
        }
        _ => g,
    }
}

fn idx_is_provably_nonneg(e: &IdxExpr, vars: &VarTable) -> bool {
    if let Some(c) = e.as_const() {
        return c >= 0;
    }
    if let Some((lo, _)) = idx_static_bounds(e, &BTreeMap::new(), vars)
        && lo >= 0
    {
        return true;
    }
    // Check `x - floordiv(x, d)` where `x >= 0` and `d >= 1` (always >= 0, e.g. Split-K remainder).
    if e.constant >= 0 && e.terms.len() == 2 {
        let mut items = e.terms.iter();
        if let (Some((a1, &c1)), Some((a2, &c2))) = (items.next(), items.next()) {
            let check = |pos_a: &IdxAtom, pos_c: i64, neg_a: &IdxAtom, neg_c: i64| -> bool {
                if pos_c == 1
                    && neg_c == -1
                    && let IdxAtom::FloorDiv(inner, d) = neg_a
                    && *d >= 1
                    && **inner == IdxExpr::atom(pos_a.clone())
                {
                    idx_is_provably_nonneg(inner, vars)
                } else {
                    false
                }
            };
            if check(a1, c1, a2, c2) || check(a2, c2, a1, c1) {
                return true;
            }
        }
    }
    // Sum of non-negative terms with non-negative coefficients.
    if e.constant >= 0
        && e.terms.iter().all(|(atom, &coeff)| {
            coeff > 0
                && match atom {
                    IdxAtom::Var(vid) => vars
                        .get(*vid)
                        .and_then(|v| v.min_val)
                        .is_some_and(|m| m >= 0),
                    IdxAtom::FloorDiv(inner, d) if *d > 0 => idx_is_provably_nonneg(inner, vars),
                    IdxAtom::FloorMod(_, d) if *d > 0 => true,
                    _ => false,
                }
        })
    {
        return true;
    }
    false
}

fn idx_is_multiple_of(
    e: &IdxExpr,
    divisor: i64,
    bound_ranges: &BTreeMap<u32, BoundRange>,
    spec: &OpSpec,
    vars: &VarTable,
) -> bool {
    if divisor <= 0 {
        return false;
    }
    if divisor == 1 {
        return true;
    }
    if e.constant.rem_euclid(divisor) != 0 {
        return false;
    }
    for (atom, &coeff) in &e.terms {
        if coeff.rem_euclid(divisor) == 0 {
            continue;
        }
        let atom_mult = match atom {
            IdxAtom::Var(vid) => {
                let from_vt = vars.get(*vid).and_then(|v| v.multiple_of);
                let from_spec = vars
                    .get(*vid)
                    .and_then(|v| spec.dims.get(&v.name))
                    .and_then(|b| b.multiple_of)
                    .and_then(|m| i64::try_from(m).ok());
                from_vt.or(from_spec).unwrap_or(1).max(1)
            }
            IdxAtom::Bound(bid) => {
                if let Some(r) = bound_ranges.get(bid)
                    && r.lo.is_zero()
                    && r.step > 1
                {
                    r.step
                } else {
                    1
                }
            }
            _ => 1,
        };
        let eff = i128::from(coeff).saturating_mul(i128::from(atom_mult));
        if eff.rem_euclid(i128::from(divisor)) != 0 {
            return false;
        }
    }
    true
}

fn normalize_idx_with_ctx(
    e: &IdxExpr,
    bound_ranges: &BTreeMap<u32, BoundRange>,
    spec: &OpSpec,
    vars: &VarTable,
) -> IdxExpr {
    let atomic = e.normalize_atomic(vars);
    let mut acc = IdxExpr::constant(atomic.constant);
    for (atom, &coeff) in &atomic.terms {
        match atom {
            IdxAtom::FloorDiv(inner, d) if *d > 0 => {
                let ni = normalize_idx_with_ctx(inner, bound_ranges, spec, vars);
                // If `coeff` is a multiple of `d` AND `ni` is provably divisible by `d`,
                // `d * FloorDiv(ni, d) == ni`!
                if coeff % *d == 0 && idx_is_multiple_of(&ni, *d, bound_ranges, spec, vars) {
                    acc = acc.add(&ni.scale(coeff / *d));
                    continue;
                }
                let simplified = simplify_floor_div_ctx(&ni, *d, bound_ranges, spec, vars);
                acc = acc.add(&simplified.scale(coeff));
            }
            IdxAtom::FloorMod(inner, d) if *d > 0 => {
                let ni = normalize_idx_with_ctx(inner, bound_ranges, spec, vars);
                let simplified = simplify_floor_mod_ctx(&ni, *d, bound_ranges, spec, vars);
                let scaled = simplified.scale(coeff);
                if matches!(
                    simplified.terms.first_key_value(),
                    Some((IdxAtom::FloorDiv(_, _), _))
                ) {
                    acc = acc.add(&normalize_idx_with_ctx(&scaled, bound_ranges, spec, vars));
                } else {
                    acc = acc.add(&scaled);
                }
            }
            IdxAtom::LoadInt { buf, coords } => {
                let nc: Vec<IdxExpr> = coords
                    .iter()
                    .map(|c| normalize_idx_with_ctx(c, bound_ranges, spec, vars))
                    .collect();
                acc = acc.add(&IdxExpr::load_int(buf.clone(), nc).scale(coeff));
            }
            other => {
                acc = acc.add(&IdxExpr::atom(other.clone()).scale(coeff));
            }
        }
    }
    acc
}

fn simplify_floor_div_ctx(
    inner: &IdxExpr,
    d: i64,
    bound_ranges: &BTreeMap<u32, BoundRange>,
    spec: &OpSpec,
    vars: &VarTable,
) -> IdxExpr {
    // Separate terms provably divisible by `d` (including variables with `multiple_of % d == 0`)
    // from remainder terms, then drop remainder if statically in `[0, d)`.
    let mut mult_part = IdxExpr::zero();
    let mut rem_part = IdxExpr::constant(inner.constant.rem_euclid(d));
    let mut const_q = inner.constant.div_euclid(d);

    for (atom, &coeff) in &inner.terms {
        let single = IdxExpr::atom(atom.clone()).scale(coeff);
        if coeff % d == 0 {
            mult_part = mult_part.add(&IdxExpr::atom(atom.clone()).scale(coeff / d));
        } else if idx_is_multiple_of(&single, d, bound_ranges, spec, vars) {
            mult_part = mult_part.add(&single.floor_div(d));
        } else {
            let q = coeff.div_euclid(d);
            let r = coeff.rem_euclid(d);
            if q != 0 {
                mult_part = mult_part.add(&IdxExpr::atom(atom.clone()).scale(q));
            }
            if r != 0 {
                rem_part = rem_part.add(&IdxExpr::atom(atom.clone()).scale(r));
            }
        }
    }
    let _ = &mut const_q;
    let base_q = mult_part.add(&IdxExpr::constant(const_q));

    if rem_part.is_zero() {
        return base_q;
    }
    if let Some((r_lo, r_hi)) = idx_static_bounds(&rem_part, bound_ranges, vars)
        && r_lo >= 0
        && r_hi < d
    {
        return base_q;
    }
    base_q.add(&rem_part.floor_div(d))
}

fn simplify_floor_mod_ctx(
    inner: &IdxExpr,
    d: i64,
    bound_ranges: &BTreeMap<u32, BoundRange>,
    spec: &OpSpec,
    vars: &VarTable,
) -> IdxExpr {
    let mut rem_part = IdxExpr::constant(inner.constant.rem_euclid(d));
    for (atom, &coeff) in &inner.terms {
        let single = IdxExpr::atom(atom.clone()).scale(coeff);
        if idx_is_multiple_of(&single, d, bound_ranges, spec, vars) {
            continue;
        }
        let r = coeff.rem_euclid(d);
        if r != 0 {
            rem_part = rem_part.add(&IdxExpr::atom(atom.clone()).scale(r));
        }
    }
    if let Some((r_lo, r_hi)) = idx_static_bounds(&rem_part, bound_ranges, vars)
        && r_lo >= 0
        && r_hi < d
    {
        return rem_part;
    }
    rem_part.floor_mod(d)
}

fn eval_cmp_on_interval(op: CmpOp, lo: Option<i64>, hi: Option<i64>) -> Option<bool> {
    match op {
        CmpOp::Lt if hi.is_some_and(|h| h < 0) => Some(true),
        CmpOp::Lt if lo.is_some_and(|l| l >= 0) => Some(false),
        CmpOp::Le if hi.is_some_and(|h| h <= 0) => Some(true),
        CmpOp::Le if lo.is_some_and(|l| l > 0) => Some(false),
        CmpOp::Gt if lo.is_some_and(|l| l > 0) => Some(true),
        CmpOp::Gt if hi.is_some_and(|h| h <= 0) => Some(false),
        CmpOp::Ge if lo.is_some_and(|l| l >= 0) => Some(true),
        CmpOp::Ge if hi.is_some_and(|h| h < 0) => Some(false),
        CmpOp::Eq if lo == Some(0) && hi == Some(0) => Some(true),
        CmpOp::Eq if hi.is_some_and(|h| h < 0) || lo.is_some_and(|l| l > 0) => Some(false),
        CmpOp::Ne if hi.is_some_and(|h| h < 0) || lo.is_some_and(|l| l > 0) => Some(true),
        CmpOp::Ne if lo == Some(0) && hi == Some(0) => Some(false),
        _ => None,
    }
}

/// Decides whether `active` implies or refutes `query` via their linear differences
/// `d_act = active.lhs - active.rhs` and `d_qry = query.lhs - query.rhs`.
fn guard_implies_diff(active: &IdxGuard, query: &IdxGuard) -> Option<bool> {
    let d_act = active.lhs.sub(&active.rhs);
    let d_qry = query.lhs.sub(&query.rhs);
    if active.op == CmpOp::Ne {
        if d_qry == d_act || d_qry.add(&d_act).is_zero() {
            return match query.op {
                CmpOp::Ne => Some(true),
                CmpOp::Eq => Some(false),
                _ => None,
            };
        }
        return None;
    }
    let (a_lo, a_hi): (Option<i64>, Option<i64>) = match active.op {
        CmpOp::Eq => (Some(0), Some(0)),
        CmpOp::Lt => (None, Some(-1)),
        CmpOp::Le => (None, Some(0)),
        CmpOp::Gt => (Some(1), None),
        CmpOp::Ge => (Some(0), None),
        CmpOp::Ne => return None,
    };
    if let Some(shift) = d_qry.sub(&d_act).as_const() {
        let q_lo = a_lo.and_then(|v| v.checked_add(shift));
        let q_hi = a_hi.and_then(|v| v.checked_add(shift));
        if let Some(res) = eval_cmp_on_interval(query.op, q_lo, q_hi) {
            return Some(res);
        }
    }
    if let Some(shift) = d_qry.add(&d_act).as_const() {
        let q_lo = a_hi.and_then(|v| shift.checked_sub(v));
        let q_hi = a_lo.and_then(|v| shift.checked_sub(v));
        if let Some(res) = eval_cmp_on_interval(query.op, q_lo, q_hi) {
            return Some(res);
        }
    }
    None
}

/// Evaluates whether `guard` is statically guaranteed `true` or `false` under `active_guards`,
/// `bound_ranges`, and `VarTable` static bounds.
fn eval_guard_static(
    guard: &IdxGuard,
    active_guards: &[IdxGuard],
    bound_ranges: &BTreeMap<u32, BoundRange>,
    vars: &VarTable,
) -> Option<bool> {
    if let Some(b) = guard.eval_const() {
        return Some(b);
    }
    if active_guards.contains(guard) {
        return Some(true);
    }
    if active_guards.contains(&guard.negated()) {
        return Some(false);
    }
    for ag in active_guards {
        if let Some(res) = guard_implies_diff(ag, guard) {
            return Some(res);
        }
    }

    // Check symbolic difference `diff = lhs - rhs` against static bounds.
    let diff = guard.lhs.sub(&guard.rhs);
    if let Some((lo, hi)) = idx_static_bounds(&diff, bound_ranges, vars) {
        let res = match guard.op {
            CmpOp::Lt if hi < 0 => Some(true),
            CmpOp::Lt if lo >= 0 => Some(false),
            CmpOp::Le if hi <= 0 => Some(true),
            CmpOp::Le if lo > 0 => Some(false),
            CmpOp::Gt if lo > 0 => Some(true),
            CmpOp::Gt if hi <= 0 => Some(false),
            CmpOp::Ge if lo >= 0 => Some(true),
            CmpOp::Ge if hi < 0 => Some(false),
            CmpOp::Eq if lo == 0 && hi == 0 => Some(true),
            CmpOp::Eq if hi < 0 || lo > 0 => Some(false),
            CmpOp::Ne if hi < 0 || lo > 0 => Some(true),
            CmpOp::Ne if lo == 0 && hi == 0 => Some(false),
            _ => None,
        };
        if res.is_some() {
            return res;
        }
    }

    // Check direct binder range implication: for `Bound(bid)` with `lo <= b < hi`,
    // check `b < hi`, `b >= lo`, `b <= hi - 1`, etc. even when `lo`/`hi` are symbolic!
    for (&bid, range) in bound_ranges {
        let b_expr = IdxExpr::bound(bid);
        if let Some(upper) = extract_upper_bound_guard(guard, &b_expr) {
            if let Some(d) = upper.sub(&range.hi).as_const()
                && d >= 0
            {
                return Some(true);
            }
            if let Some(d) = upper.sub(&range.lo).as_const()
                && d <= 0
            {
                return Some(false);
            }
        }
        if let Some(lower) = extract_lower_bound_guard(guard, &b_expr)
            && let Some(d) = range.lo.sub(&lower).as_const()
            && d >= 0
        {
            return Some(true);
        }
    }

    None
}

/// Normalizes a guard `lhs <op> rhs` into `target < upper` if possible, returning `upper`.
fn extract_upper_bound_guard(guard: &IdxGuard, target: &IdxExpr) -> Option<IdxExpr> {
    match guard.op {
        CmpOp::Lt => {
            // `lhs < rhs` <=> `target < rhs - (lhs - target)` when `lhs - target` is constant.
            let delta = guard.lhs.sub(target).as_const()?;
            Some(guard.rhs.sub(&IdxExpr::constant(delta)))
        }
        CmpOp::Le => {
            let delta = guard.lhs.sub(target).as_const()?;
            Some(guard.rhs.add(&IdxExpr::constant(1 - delta)))
        }
        CmpOp::Gt => {
            let delta = guard.rhs.sub(target).as_const()?;
            Some(guard.lhs.sub(&IdxExpr::constant(delta)))
        }
        CmpOp::Ge => {
            let delta = guard.rhs.sub(target).as_const()?;
            Some(guard.lhs.add(&IdxExpr::constant(1 - delta)))
        }
        CmpOp::Eq | CmpOp::Ne => None,
    }
}

/// Normalizes a guard into `target >= lower` if possible, returning `lower`.
fn extract_lower_bound_guard(guard: &IdxGuard, target: &IdxExpr) -> Option<IdxExpr> {
    match guard.op {
        CmpOp::Ge => {
            let delta = guard.lhs.sub(target).as_const()?;
            Some(guard.rhs.sub(&IdxExpr::constant(delta)))
        }
        CmpOp::Gt => {
            let delta = guard.lhs.sub(target).as_const()?;
            Some(guard.rhs.add(&IdxExpr::constant(1 - delta)))
        }
        CmpOp::Le => {
            let delta = guard.rhs.sub(target).as_const()?;
            Some(guard.lhs.sub(&IdxExpr::constant(delta)))
        }
        CmpOp::Lt => {
            let delta = guard.rhs.sub(target).as_const()?;
            Some(guard.lhs.add(&IdxExpr::constant(1 - delta)))
        }
        CmpOp::Eq | CmpOp::Ne => None,
    }
}

fn normalize_indices_and_guards(
    expr: &TensorExpr,
    active_guards: &[IdxGuard],
    bound_ranges: &BTreeMap<u32, BoundRange>,
    spec: &OpSpec,
    vars: &VarTable,
) -> TensorExpr {
    match expr {
        TensorExpr::Const(_) | TensorExpr::ScalarParam(_) | TensorExpr::Opaque(_) => expr.clone(),
        TensorExpr::Load { buf, coords } => TensorExpr::Load {
            buf: buf.clone(),
            coords: coords
                .iter()
                .map(|c| normalize_idx_with_ctx(c, bound_ranges, spec, vars))
                .collect(),
        },
        TensorExpr::Unary { op, arg } => TensorExpr::Unary {
            op: *op,
            arg: Box::new(normalize_indices_and_guards(
                arg,
                active_guards,
                bound_ranges,
                spec,
                vars,
            )),
        },
        TensorExpr::Binary { op, lhs, rhs } => TensorExpr::Binary {
            op: *op,
            lhs: Box::new(normalize_indices_and_guards(
                lhs,
                active_guards,
                bound_ranges,
                spec,
                vars,
            )),
            rhs: Box::new(normalize_indices_and_guards(
                rhs,
                active_guards,
                bound_ranges,
                spec,
                vars,
            )),
        },
        TensorExpr::Fma { a, b, c } => TensorExpr::Fma {
            a: Box::new(normalize_indices_and_guards(
                a,
                active_guards,
                bound_ranges,
                spec,
                vars,
            )),
            b: Box::new(normalize_indices_and_guards(
                b,
                active_guards,
                bound_ranges,
                spec,
                vars,
            )),
            c: Box::new(normalize_indices_and_guards(
                c,
                active_guards,
                bound_ranges,
                spec,
                vars,
            )),
        },
        TensorExpr::Ite {
            cond,
            then_val,
            else_val,
        } => {
            let mut kept = Vec::with_capacity(cond.len());
            for g in cond {
                let raw_ng = IdxGuard::new(
                    normalize_idx_with_ctx(&g.lhs, bound_ranges, spec, vars),
                    g.op,
                    normalize_idx_with_ctx(&g.rhs, bound_ranges, spec, vars),
                );
                let ng = canonicalize_int_guard(raw_ng, spec, vars);
                match eval_guard_static(&ng, active_guards, bound_ranges, vars) {
                    Some(true) => {}
                    Some(false) => {
                        return normalize_indices_and_guards(
                            else_val,
                            active_guards,
                            bound_ranges,
                            spec,
                            vars,
                        );
                    }
                    None => kept.push(ng),
                }
            }
            kept.sort();
            kept.dedup();
            if kept.is_empty() {
                return normalize_indices_and_guards(
                    then_val,
                    active_guards,
                    bound_ranges,
                    spec,
                    vars,
                );
            }
            let mut then_guards = active_guards.to_vec();
            then_guards.extend(kept.iter().cloned());
            let mut nt =
                normalize_indices_and_guards(then_val, &then_guards, bound_ranges, spec, vars);
            let mut ne =
                normalize_indices_and_guards(else_val, active_guards, bound_ranges, spec, vars);
            if nt == ne {
                return nt;
            }
            // Canonicalize single-guard `Ite([g], 0, other)` -> `Ite([!g], other, 0)` so nested
            // negated branch cascades (`slot == 0 ? 0 : (pos == 0 ? 0 : val)`) flatten cleanly.
            if kept.len() == 1
                && matches!(&nt, TensorExpr::Const(c) if c.is_zero())
                && !matches!(&ne, TensorExpr::Const(c) if c.is_zero())
            {
                let flipped = canonicalize_int_guard(kept[0].negated(), spec, vars);
                kept = vec![flipped];
                std::mem::swap(&mut nt, &mut ne);
            }
            if let TensorExpr::Ite {
                cond: inner_cond,
                then_val: inner_t,
                else_val: inner_e,
            } = &nt
                && inner_e.as_ref() == &ne
            {
                let mut merged = kept;
                merged.extend(inner_cond.iter().cloned());
                merged.sort();
                merged.dedup();
                return TensorExpr::Ite {
                    cond: merged,
                    then_val: inner_t.clone(),
                    else_val: Box::new(ne),
                };
            }
            TensorExpr::Ite {
                cond: kept,
                then_val: Box::new(nt),
                else_val: Box::new(ne),
            }
        }
        TensorExpr::Reduce {
            kind,
            bound_id,
            lo,
            hi,
            step,
            body,
        } => {
            let nlo = normalize_idx_with_ctx(lo, bound_ranges, spec, vars);
            let nhi = normalize_idx_with_ctx(hi, bound_ranges, spec, vars);
            let mut next_ranges = bound_ranges.clone();
            next_ranges.insert(
                *bound_id,
                BoundRange {
                    lo: nlo.clone(),
                    hi: nhi.clone(),
                    step: *step,
                },
            );
            let nbody = normalize_indices_and_guards(body, active_guards, &next_ranges, spec, vars);
            TensorExpr::Reduce {
                kind: *kind,
                bound_id: *bound_id,
                lo: nlo,
                hi: nhi,
                step: *step,
                body: Box::new(nbody),
            }
        }
        TensorExpr::TopK {
            output,
            largest,
            tie_break,
            bound_id,
            lo,
            hi,
            rank,
            body,
        } => {
            let nlo = normalize_idx_with_ctx(lo, bound_ranges, spec, vars);
            let nhi = normalize_idx_with_ctx(hi, bound_ranges, spec, vars);
            let nrank = normalize_idx_with_ctx(rank, bound_ranges, spec, vars);
            let mut next_ranges = bound_ranges.clone();
            next_ranges.insert(
                *bound_id,
                BoundRange {
                    lo: nlo.clone(),
                    hi: nhi.clone(),
                    step: 1,
                },
            );
            let nbody = normalize_indices_and_guards(body, active_guards, &next_ranges, spec, vars);
            TensorExpr::TopK {
                output: *output,
                largest: *largest,
                tie_break: *tie_break,
                bound_id: *bound_id,
                lo: nlo,
                hi: nhi,
                rank: nrank,
                body: Box::new(nbody),
            }
        }
        TensorExpr::DequantElem {
            format,
            codes_buf,
            code_coords,
            scales_buf,
            scale_coords,
            tensor_scale,
        } => TensorExpr::DequantElem {
            format: *format,
            codes_buf: codes_buf.clone(),
            code_coords: code_coords
                .iter()
                .map(|c| normalize_idx_with_ctx(c, bound_ranges, spec, vars))
                .collect(),
            scales_buf: scales_buf.clone(),
            scale_coords: scale_coords
                .iter()
                .map(|c| normalize_idx_with_ctx(c, bound_ranges, spec, vars))
                .collect(),
            tensor_scale: tensor_scale.as_ref().map(|ts| {
                Box::new(normalize_indices_and_guards(
                    ts,
                    active_guards,
                    bound_ranges,
                    spec,
                    vars,
                ))
            }),
        },
        TensorExpr::QuantizeCode {
            format,
            input,
            scale,
            tensor_scale,
        } => TensorExpr::QuantizeCode {
            format: *format,
            input: Box::new(normalize_indices_and_guards(
                input,
                active_guards,
                bound_ranges,
                spec,
                vars,
            )),
            scale: Box::new(normalize_indices_and_guards(
                scale,
                active_guards,
                bound_ranges,
                spec,
                vars,
            )),
            tensor_scale: tensor_scale.as_ref().map(|ts| {
                Box::new(normalize_indices_and_guards(
                    ts,
                    active_guards,
                    bound_ranges,
                    spec,
                    vars,
                ))
            }),
        },
        TensorExpr::QuantizeScale {
            format,
            amax,
            tensor_scale,
        } => TensorExpr::QuantizeScale {
            format: *format,
            amax: Box::new(normalize_indices_and_guards(
                amax,
                active_guards,
                bound_ranges,
                spec,
                vars,
            )),
            tensor_scale: tensor_scale.as_ref().map(|ts| {
                Box::new(normalize_indices_and_guards(
                    ts,
                    active_guards,
                    bound_ranges,
                    spec,
                    vars,
                ))
            }),
        },
    }
}

// --- Reduction (`Sum` / `MaxOver` / `MinOver` / `ArgMaxOver`) Normalization ---

fn normalize_reductions(
    expr: &TensorExpr,
    active_guards: &[IdxGuard],
    spec: &OpSpec,
    vars: &VarTable,
) -> TensorExpr {
    match expr {
        TensorExpr::Const(_)
        | TensorExpr::ScalarParam(_)
        | TensorExpr::Load { .. }
        | TensorExpr::Opaque(_) => expr.clone(),
        TensorExpr::Unary { op, arg } => TensorExpr::Unary {
            op: *op,
            arg: Box::new(normalize_reductions(arg, active_guards, spec, vars)),
        },
        TensorExpr::Binary { op, lhs, rhs } => {
            let l = normalize_reductions(lhs, active_guards, spec, vars);
            let r = normalize_reductions(rhs, active_guards, spec, vars);
            if *op == BinaryMathOp::Add {
                return fuse_sum_additions(expr_add(l, r), spec, vars);
            }
            TensorExpr::Binary {
                op: *op,
                lhs: Box::new(l),
                rhs: Box::new(r),
            }
        }
        TensorExpr::Fma { a, b, c } => TensorExpr::Fma {
            a: Box::new(normalize_reductions(a, active_guards, spec, vars)),
            b: Box::new(normalize_reductions(b, active_guards, spec, vars)),
            c: Box::new(normalize_reductions(c, active_guards, spec, vars)),
        },
        TensorExpr::Ite {
            cond,
            then_val,
            else_val,
        } => TensorExpr::Ite {
            cond: cond.clone(),
            then_val: Box::new(normalize_reductions(then_val, active_guards, spec, vars)),
            else_val: Box::new(normalize_reductions(else_val, active_guards, spec, vars)),
        },
        TensorExpr::Reduce {
            kind,
            bound_id,
            lo,
            hi,
            step,
            body,
        } => {
            let b = normalize_reductions(body, active_guards, spec, vars);
            match kind {
                ExprReduceKind::Sum => normalize_sum_node(
                    *bound_id,
                    lo.clone(),
                    hi.clone(),
                    *step,
                    b,
                    active_guards,
                    spec,
                    vars,
                ),
                ExprReduceKind::Max | ExprReduceKind::Min => normalize_minmax_node(
                    *kind,
                    *bound_id,
                    lo.clone(),
                    hi.clone(),
                    *step,
                    b,
                    spec,
                    vars,
                ),
                ExprReduceKind::ArgMax => TensorExpr::Reduce {
                    kind: ExprReduceKind::ArgMax,
                    bound_id: *bound_id,
                    lo: lo.clone(),
                    hi: hi.clone(),
                    step: *step,
                    body: Box::new(b),
                },
            }
        }
        TensorExpr::TopK {
            output,
            largest,
            tie_break,
            bound_id,
            lo,
            hi,
            rank,
            body,
        } => {
            let b = normalize_reductions(body, active_guards, spec, vars);
            // Under ExactAlgebraic, sorted real values do not depend on tie-breaking, whereas
            // sorted indices strictly depend on tie-breaking.
            let norm_tie = if *output == TopKOutputKind::Value {
                TopKTieBreak::LowerIndex
            } else {
                *tie_break
            };
            TensorExpr::TopK {
                output: *output,
                largest: *largest,
                tie_break: norm_tie,
                bound_id: *bound_id,
                lo: lo.clone(),
                hi: hi.clone(),
                rank: rank.clone(),
                body: Box::new(b),
            }
        }
        TensorExpr::DequantElem {
            format,
            codes_buf,
            code_coords,
            scales_buf,
            scale_coords,
            tensor_scale,
        } => TensorExpr::DequantElem {
            format: *format,
            codes_buf: codes_buf.clone(),
            code_coords: code_coords.clone(),
            scales_buf: scales_buf.clone(),
            scale_coords: scale_coords.clone(),
            tensor_scale: tensor_scale
                .as_ref()
                .map(|ts| Box::new(normalize_reductions(ts, active_guards, spec, vars))),
        },
        TensorExpr::QuantizeCode {
            format,
            input,
            scale,
            tensor_scale,
        } => TensorExpr::QuantizeCode {
            format: *format,
            input: Box::new(normalize_reductions(input, active_guards, spec, vars)),
            scale: Box::new(normalize_reductions(scale, active_guards, spec, vars)),
            tensor_scale: tensor_scale
                .as_ref()
                .map(|ts| Box::new(normalize_reductions(ts, active_guards, spec, vars))),
        },
        TensorExpr::QuantizeScale {
            format,
            amax,
            tensor_scale,
        } => TensorExpr::QuantizeScale {
            format: *format,
            amax: Box::new(normalize_reductions(amax, active_guards, spec, vars)),
            tensor_scale: tensor_scale
                .as_ref()
                .map(|ts| Box::new(normalize_reductions(ts, active_guards, spec, vars))),
        },
    }
}

#[allow(clippy::too_many_arguments)]
fn normalize_minmax_node(
    kind: ExprReduceKind,
    bound_id: u32,
    mut lo: IdxExpr,
    mut hi: IdxExpr,
    step: i64,
    mut body: TensorExpr,
    spec: &OpSpec,
    vars: &VarTable,
) -> TensorExpr {
    if step == 1 && !lo.is_zero() {
        let shifted = IdxExpr::bound(bound_id).add(&lo);
        body = subst_bound(&body, bound_id, &shifted);
        hi = hi.sub(&lo);
        lo = IdxExpr::zero();
    }
    if step > 0
        && let Some(len) = hi.sub(&lo).as_const()
        && len > 0
        && len <= step
    {
        return subst_bound(&body, bound_id, &lo);
    }
    // Flatten nested tile `MaxOver`/`MinOver` (e.g., 2-level multi-warp CTA reductions):
    // `MaxOver_{t=0..W} MaxOver_{j=0..BK} f(t, j) -> MaxOver_{k=0..W*BK} f(k/BK, k%BK)`.
    if lo.is_zero()
        && let Some((flat_hi, flat_body)) =
            try_flatten_nested_tile_minmax(kind, bound_id, &hi, step, &body, spec, vars)
    {
        return normalize_minmax_node(
            kind,
            bound_id,
            IdxExpr::zero(),
            flat_hi,
            1,
            flat_body,
            spec,
            vars,
        );
    }
    TensorExpr::Reduce {
        kind,
        bound_id,
        lo,
        hi,
        step,
        body: Box::new(body),
    }
}

fn try_flatten_nested_tile_minmax(
    kind: ExprReduceKind,
    outer_id: u32,
    outer_hi: &IdxExpr,
    outer_step: i64,
    outer_body: &TensorExpr,
    spec: &OpSpec,
    vars: &VarTable,
) -> Option<(IdxExpr, TensorExpr)> {
    let TensorExpr::Reduce {
        kind: inner_kind,
        bound_id: inner_id,
        lo: inner_lo,
        hi: inner_hi,
        step: 1,
        body: inner_body,
    } = outer_body
    else {
        return None;
    };
    if *inner_kind != kind {
        return None;
    }
    let inner_id = *inner_id;
    if !inner_lo.is_zero() || inner_id == outer_id {
        return None;
    }
    let bk = inner_hi.as_const()?;
    if bk <= 1 {
        return None;
    }
    let k_expr = IdxExpr::bound(outer_id);
    if outer_step == 1 {
        let total_k = normalize_idx_with_ctx(&outer_hi.scale(bk), &BTreeMap::new(), spec, vars);
        let q = k_expr.floor_div(bk);
        let r = k_expr.floor_mod(bk);
        let s1 = subst_bound(inner_body, outer_id, &q);
        let s2 = subst_bound(&s1, inner_id, &r);
        return Some((total_k, s2));
    }
    if outer_step == bk && idx_is_multiple_of(outer_hi, bk, &BTreeMap::new(), spec, vars) {
        let t_repl = k_expr.floor_div(bk).scale(bk);
        let j_repl = k_expr.floor_mod(bk);
        let s1 = subst_bound(inner_body, outer_id, &t_repl);
        let s2 = subst_bound(&s1, inner_id, &j_repl);
        return Some((outer_hi.clone(), s2));
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn normalize_sum_node(
    bound_id: u32,
    mut lo: IdxExpr,
    mut hi: IdxExpr,
    step: i64,
    mut body: TensorExpr,
    active_guards: &[IdxGuard],
    spec: &OpSpec,
    vars: &VarTable,
) -> TensorExpr {
    // 1. Zero body collapses immediately.
    if matches!(&body, TensorExpr::Const(c) if c.is_zero()) {
        return TensorExpr::Const(ScalarConst::from_int(0));
    }

    // 2. Shift non-zero `lo` to `0` when `step >= 1`.
    if step >= 1 && !lo.is_zero() {
        let shifted = IdxExpr::bound(bound_id).add(&lo);
        body = subst_bound(&body, bound_id, &shifted);
        hi = hi.sub(&lo);
        lo = IdxExpr::zero();
    }

    // 3. Empty or single-trip constant range folding.
    if step > 0
        && let Some(len) = hi.sub(&lo).as_const()
    {
        if len <= 0 {
            return TensorExpr::Const(ScalarConst::from_int(0));
        }
        if len <= step {
            return subst_bound(&body, bound_id, &lo);
        }
    }

    // 4. Strided loop + unrolled lane re-rolling (`step > 1`, `lo == 0`).
    if step > 1
        && lo.is_zero()
        && let Some(rerolled) = try_reroll_strided_sum(bound_id, &hi, step, &body, spec, vars)
    {
        return normalize_sum_node(
            bound_id,
            IdxExpr::zero(),
            hi,
            1,
            rerolled,
            active_guards,
            spec,
            vars,
        );
    }

    // 5. Nested tile-loop flattening (`Sum_{t} Sum_{j=0..BK} ...`).
    if lo.is_zero()
        && let Some((flat_hi, flat_body)) =
            try_flatten_nested_tile_sum(bound_id, &hi, step, &body, spec, vars)
    {
        let flat_sum = TensorExpr::Reduce {
            kind: ExprReduceKind::Sum,
            bound_id,
            lo: IdxExpr::zero(),
            hi: flat_hi,
            step: 1,
            body: Box::new(flat_body),
        };
        return normalize_indices_and_guards(
            &flat_sum,
            active_guards,
            &BTreeMap::new(),
            spec,
            vars,
        );
    }

    // 6. Loop-invariant scalar factor hoisting: `Sum_k (c * f(k)) -> c * Sum_k f(k)`,
    //    `Sum_k (f(k) / c) -> Sum_k f(k) / c`.
    if let TensorExpr::Binary {
        op: BinaryMathOp::Div,
        lhs,
        rhs,
    } = &body
        && !mentions_bound(rhs, bound_id)
    {
        let inner = normalize_sum_node(
            bound_id,
            lo,
            hi,
            step,
            (**lhs).clone(),
            active_guards,
            spec,
            vars,
        );
        return expr_div(inner, (**rhs).clone());
    }

    let mut factors = Vec::new();
    flatten_mul_factors(&body, &mut factors);
    if factors.len() >= 2 {
        let mut invariant = Vec::new();
        let mut variant = Vec::new();
        for f in factors {
            if mentions_bound(&f, bound_id) {
                variant.push(f);
            } else {
                invariant.push(f);
            }
        }
        if !invariant.is_empty() && !variant.is_empty() {
            let inv_prod = build_mul_chain(invariant);
            let var_prod = build_mul_chain(variant);
            let inner = TensorExpr::Reduce {
                kind: ExprReduceKind::Sum,
                bound_id,
                lo,
                hi,
                step,
                body: Box::new(var_prod),
            };
            return expr_mul(inv_prod, inner);
        }
    }

    TensorExpr::Reduce {
        kind: ExprReduceKind::Sum,
        bound_id,
        lo,
        hi,
        step,
        body: Box::new(body),
    }
}

/// Attempts to re-roll `Sum_{k=0, step=S}^{N} (lane_0 + lane_1 + ... + lane_{S-1})` into
/// `Sum_{k=0, step=1}^{N} f(k)` when either `N % S == 0` or every lane `j >= 1` is guarded by
/// `Ite(k + j < N, f(k + j), 0)`.
fn try_reroll_strided_sum(
    bound_id: u32,
    hi: &IdxExpr,
    step: i64,
    body: &TensorExpr,
    spec: &OpSpec,
    vars: &VarTable,
) -> Option<TensorExpr> {
    let s_usize = usize::try_from(step).ok()?;
    if !(2..=32).contains(&s_usize) {
        return None;
    }
    let mut terms = Vec::new();
    flatten_add_terms(body, &mut terms);
    if terms.len() != s_usize {
        return None;
    }

    let n_is_mult = idx_is_multiple_of(hi, step, &BTreeMap::new(), spec, vars);
    let k_expr = IdxExpr::bound(bound_id);

    // Unwrap optional `Ite([k + off < hi], val, 0)` on each lane term.
    let mut unwrapped: Vec<(TensorExpr, Option<IdxExpr>)> = Vec::with_capacity(s_usize);
    for t in &terms {
        if let TensorExpr::Ite {
            cond,
            then_val,
            else_val,
        } = t
            && matches!(else_val.as_ref(), TensorExpr::Const(c) if c.is_zero())
            && cond.len() == 1
            && let Some(upper) = extract_upper_bound_guard(&cond[0], &k_expr)
        {
            // Guard `k < upper` <=> `k + (hi - upper) < hi`.
            unwrapped.push(((**then_val).clone(), Some(hi.sub(&upper))));
        } else {
            unwrapped.push((t.clone(), None));
        }
    }

    // Try each candidate term as lane 0 (shifted by `-0`, `-1`, ..., `-(S-1)` as needed)
    // and verify that `subst_bound(template, bound_id, k + j)` matches a unique term for all `0..S`.
    for anchor_idx in 0..s_usize {
        let template = &unwrapped[anchor_idx].0;
        let mut matched_terms = vec![false; s_usize];
        let mut all_ok = true;
        for j in 0..step {
            let shifted_k = k_expr.add(&IdxExpr::constant(j));
            let expected_lane = subst_bound(template, bound_id, &shifted_k);
            let mut found = false;
            for (ti, (val, guard_off)) in unwrapped.iter().enumerate() {
                if matched_terms[ti] || *val != expected_lane {
                    continue;
                }
                let guard_ok = n_is_mult
                    || j == 0
                    || guard_off.as_ref().and_then(IdxExpr::as_const) == Some(j);
                if guard_ok {
                    matched_terms[ti] = true;
                    found = true;
                    break;
                }
            }
            if !found {
                all_ok = false;
                break;
            }
        }
        if all_ok {
            return Some(template.clone());
        }
    }
    None
}

/// Attempts to flatten nested tile loops:
/// - `Sum_{t=0..cdiv(K, BK)} Sum_{j=0..BK} Ite(t*BK + j < K, f(t, j), 0) -> Sum_{k=0..K} f(k/BK, k%BK)`
/// - `Sum_{t=0, step=BK}^{K} Sum_{j=0..BK} Ite(t + j < K, f(t, j), 0) -> Sum_{k=0..K} f(BK*(k/BK), k%BK)`
/// - Unguarded variants when `K` is an exact multiple of `BK`.
fn try_flatten_nested_tile_sum(
    outer_id: u32,
    outer_hi: &IdxExpr,
    outer_step: i64,
    outer_body: &TensorExpr,
    spec: &OpSpec,
    vars: &VarTable,
) -> Option<(IdxExpr, TensorExpr)> {
    let TensorExpr::Reduce {
        kind: ExprReduceKind::Sum,
        bound_id: inner_id,
        lo: inner_lo,
        hi: inner_hi,
        step: 1,
        body: inner_body,
    } = outer_body
    else {
        return None;
    };
    if !inner_lo.is_zero() || *inner_id == outer_id {
        return None;
    }
    let bk = inner_hi.as_const()?;
    if bk <= 1 {
        return None;
    }

    let t_expr = IdxExpr::bound(outer_id);
    let j_expr = IdxExpr::bound(*inner_id);
    let k_expr = IdxExpr::bound(outer_id);

    // Pattern A: `outer_step == 1`, `combined = t * bk + j`.
    if outer_step == 1 {
        let combined = t_expr.scale(bk).add(&j_expr);
        // Sub-case A1: guarded `Ite([t*bk + j < K], val, 0)`.
        if let TensorExpr::Ite {
            cond,
            then_val,
            else_val,
        } = inner_body.as_ref()
            && matches!(else_val.as_ref(), TensorExpr::Const(c) if c.is_zero())
            && cond.len() == 1
            && let Some(k_upper) = extract_upper_bound_guard(&cond[0], &combined)
            && !k_upper.mentions_bound(outer_id)
            && !k_upper.mentions_bound(*inner_id)
            && outer_hi_covers_tiles(outer_hi, &k_upper, bk, spec, vars)
        {
            let q = k_expr.floor_div(bk);
            let r = k_expr.floor_mod(bk);
            // Substitute `outer_id` first via temporary fresh id, or substitute `inner_id` then `outer_id`!
            // Careful: `q` and `r` mention `outer_id`, so substitute `outer_id -> q` FIRST (doesn't touch `inner_id`),
            // THEN substitute `inner_id -> r`! Wait: `q` mentions `outer_id`, not `inner_id`, so order works cleanly!
            let s1 = subst_bound(then_val, outer_id, &q);
            let s2 = subst_bound(&s1, *inner_id, &r);
            return Some((k_upper, s2));
        }

        // Sub-case A2: unguarded `Sum_{t=0..outer_hi} Sum_{j=0..bk} val`.
        let total_k = normalize_idx_with_ctx(&outer_hi.scale(bk), &BTreeMap::new(), spec, vars);
        let q = k_expr.floor_div(bk);
        let r = k_expr.floor_mod(bk);
        let s1 = subst_bound(inner_body, outer_id, &q);
        let s2 = subst_bound(&s1, *inner_id, &r);
        return Some((total_k, s2));
    }

    // Pattern B: `outer_step > 1` and `bk % outer_step == 0` (`scale = bk / outer_step >= 1`),
    // covering both 1:1 `outer_step == bk` and packed sub-byte loops (e.g. NVFP4 `E2m1x2` where
    // `outer` steps in packed bytes while inner `Sum` covers `2 * outer_step` unpacked elements).
    if outer_step > 1 && bk % outer_step == 0 {
        let scale = bk / outer_step;
        let combined = t_expr.scale(scale).add(&j_expr);
        let t_repl = k_expr.floor_div(bk).scale(outer_step);
        let j_repl = k_expr.floor_mod(bk);
        let flat_hi = if scale == 1 {
            outer_hi.clone()
        } else {
            normalize_idx_with_ctx(&outer_hi.scale(scale), &BTreeMap::new(), spec, vars)
        };

        // Sub-case B1: guarded `Ite([scale * t + j < K], val, 0)` where `K == scale * outer_hi`.
        if let TensorExpr::Ite {
            cond,
            then_val,
            else_val,
        } = inner_body.as_ref()
            && matches!(else_val.as_ref(), TensorExpr::Const(c) if c.is_zero())
            && cond.len() == 1
            && let Some(k_upper) = extract_upper_bound_guard(&cond[0], &combined)
            && k_upper == flat_hi
        {
            let s1 = subst_bound(then_val, outer_id, &t_repl);
            let s2 = subst_bound(&s1, *inner_id, &j_repl);
            return Some((k_upper, s2));
        }

        // Sub-case B2: unguarded when `outer_hi` is provably a multiple of `outer_step`.
        if idx_is_multiple_of(outer_hi, outer_step, &BTreeMap::new(), spec, vars) {
            let s1 = subst_bound(inner_body, outer_id, &t_repl);
            let s2 = subst_bound(&s1, *inner_id, &j_repl);
            return Some((flat_hi, s2));
        }
    }

    None
}

fn outer_hi_covers_tiles(
    outer_hi: &IdxExpr,
    k_upper: &IdxExpr,
    bk: i64,
    spec: &OpSpec,
    vars: &VarTable,
) -> bool {
    let cdiv = normalize_idx_with_ctx(
        &k_upper.add(&IdxExpr::constant(bk - 1)).floor_div(bk),
        &BTreeMap::new(),
        spec,
        vars,
    );
    if *outer_hi == cdiv {
        return true;
    }
    if idx_is_multiple_of(k_upper, bk, &BTreeMap::new(), spec, vars) {
        let exact = normalize_idx_with_ctx(&k_upper.floor_div(bk), &BTreeMap::new(), spec, vars);
        if *outer_hi == exact {
            return true;
        }
    }
    false
}

/// Fuses same-bounds and adjacent-range `Sum` terms inside an additive chain:
/// - `c * Sum_{0..N} f(k) + c * Sum_{0..N} g(k) -> c * Sum_{0..N} (f(k) + g(k))`
/// - `Sum_{0..B} f(k) + Sum_{0..C} f(B + k) -> Sum_{0..B+C} f(k)`
fn fuse_sum_additions(expr: TensorExpr, spec: &OpSpec, vars: &VarTable) -> TensorExpr {
    let mut terms = Vec::new();
    flatten_add_terms(&expr, &mut terms);
    if terms.len() < 2 {
        return expr;
    }

    // Extract `(scale_opt, Sum { .. })` when a term is a bare or scaled `Sum`.
    let mut result: Vec<TensorExpr> = Vec::with_capacity(terms.len());
    for term in terms {
        let Some((t_scale, t_bid, t_lo, t_hi, t_step, t_body)) = unpack_scaled_sum(&term) else {
            result.push(term);
            continue;
        };
        let mut merged = false;
        for existing in &mut result {
            let Some((e_scale, e_bid, e_lo, e_hi, e_step, e_body)) = unpack_scaled_sum(existing)
            else {
                continue;
            };
            if e_scale != t_scale || e_step != t_step {
                continue;
            }
            // Adjacent-range fusion FIRST (`step == 1`, `lo == 0`, both trip counts provably >= 0):
            // `Sum_{0..B} f(k) + Sum_{0..C} f(B + k) -> Sum_{0..B+C} f(k)`.
            // Must run before same-bounds fusion so equal-width adjacent halves (`B == C`, e.g.
            // cross-CTA cluster DSMEM splits `0..32` + `32..64`) merge into `0..64`.
            if e_step == 1
                && e_lo.is_zero()
                && t_lo.is_zero()
                && idx_is_provably_nonneg(&e_hi, vars)
                && idx_is_provably_nonneg(&t_hi, vars)
            {
                let e_shifted = subst_bound(&e_body, e_bid, &IdxExpr::bound(t_bid).add(&e_hi));
                let e_shifted_norm =
                    normalize_indices_and_guards(&e_shifted, &[], &BTreeMap::new(), spec, vars);
                let t_body_norm =
                    normalize_indices_and_guards(&t_body, &[], &BTreeMap::new(), spec, vars);
                if e_shifted_norm == t_body_norm {
                    let fused = TensorExpr::Reduce {
                        kind: ExprReduceKind::Sum,
                        bound_id: e_bid,
                        lo: IdxExpr::zero(),
                        hi: e_hi.add(&t_hi),
                        step: 1,
                        body: Box::new(e_body),
                    };
                    *existing = repack_scaled_sum(e_scale, fused);
                    merged = true;
                    break;
                }
                let t_shifted = subst_bound(&t_body, t_bid, &IdxExpr::bound(e_bid).add(&t_hi));
                let t_shifted_norm =
                    normalize_indices_and_guards(&t_shifted, &[], &BTreeMap::new(), spec, vars);
                let e_body_norm =
                    normalize_indices_and_guards(&e_body, &[], &BTreeMap::new(), spec, vars);
                if t_shifted_norm == e_body_norm {
                    let fused = TensorExpr::Reduce {
                        kind: ExprReduceKind::Sum,
                        bound_id: t_bid,
                        lo: IdxExpr::zero(),
                        hi: t_hi.add(&e_hi),
                        step: 1,
                        body: Box::new(t_body),
                    };
                    *existing = repack_scaled_sum(e_scale, fused);
                    merged = true;
                    break;
                }
            }
            // Same-bounds fusion: `Sum(f) + Sum(g) -> Sum(f + g)`.
            if e_lo == t_lo && e_hi == t_hi {
                let aligned_t = subst_bound(&t_body, t_bid, &IdxExpr::bound(e_bid));
                let fused = TensorExpr::Reduce {
                    kind: ExprReduceKind::Sum,
                    bound_id: e_bid,
                    lo: e_lo,
                    hi: e_hi,
                    step: e_step,
                    body: Box::new(expr_add(e_body, aligned_t)),
                };
                *existing = repack_scaled_sum(e_scale, fused);
                merged = true;
                break;
            }
        }
        if !merged {
            result.push(term);
        }
    }
    build_add_chain(result)
}

type UnpackedSum = (Option<TensorExpr>, u32, IdxExpr, IdxExpr, i64, TensorExpr);

fn unpack_scaled_sum(expr: &TensorExpr) -> Option<UnpackedSum> {
    match expr {
        TensorExpr::Reduce {
            kind: ExprReduceKind::Sum,
            bound_id,
            lo,
            hi,
            step,
            body,
        } => Some((
            None,
            *bound_id,
            lo.clone(),
            hi.clone(),
            *step,
            (**body).clone(),
        )),
        TensorExpr::Binary {
            op: BinaryMathOp::Mul,
            lhs,
            rhs,
        } => {
            if let TensorExpr::Reduce {
                kind: ExprReduceKind::Sum,
                bound_id,
                lo,
                hi,
                step,
                body,
            } = rhs.as_ref()
            {
                return Some((
                    Some((**lhs).clone()),
                    *bound_id,
                    lo.clone(),
                    hi.clone(),
                    *step,
                    (**body).clone(),
                ));
            }
            if let TensorExpr::Reduce {
                kind: ExprReduceKind::Sum,
                bound_id,
                lo,
                hi,
                step,
                body,
            } = lhs.as_ref()
            {
                return Some((
                    Some((**rhs).clone()),
                    *bound_id,
                    lo.clone(),
                    hi.clone(),
                    *step,
                    (**body).clone(),
                ));
            }
            None
        }
        _ => None,
    }
}

fn repack_scaled_sum(scale: Option<TensorExpr>, sum: TensorExpr) -> TensorExpr {
    match scale {
        Some(s) => expr_mul(s, sum),
        None => sum,
    }
}

// --- Transcendental, Activation & Division Canonical Rewrites ---

fn rewrite_transcendentals_and_divs(expr: &TensorExpr) -> TensorExpr {
    match expr {
        TensorExpr::Const(_)
        | TensorExpr::ScalarParam(_)
        | TensorExpr::Load { .. }
        | TensorExpr::Opaque(_) => expr.clone(),
        TensorExpr::Unary { op, arg } => {
            let a = rewrite_transcendentals_and_divs(arg);
            match op {
                UnaryMathOp::Exp => {
                    if matches!(&a, TensorExpr::Const(c) if c.is_zero()) {
                        return TensorExpr::Const(ScalarConst::from_int(1));
                    }
                    expr_unary(UnaryMathOp::Exp, a)
                }
                UnaryMathOp::Exp2 => {
                    if matches!(&a, TensorExpr::Const(c) if c.is_zero()) {
                        return TensorExpr::Const(ScalarConst::from_int(1));
                    }
                    // `exp2(x * log2(e)) -> exp(x)`
                    if let Some(stripped) =
                        strip_mul_factor(&a, &TensorExpr::Const(ScalarConst::log2e()))
                    {
                        return expr_unary(UnaryMathOp::Exp, stripped);
                    }
                    // `exp2(x / ln(2)) -> exp(x)`
                    if let TensorExpr::Binary {
                        op: BinaryMathOp::Div,
                        lhs,
                        rhs,
                    } = &a
                        && matches!(rhs.as_ref(), TensorExpr::Const(c) if c.exact == ExactAlg::Ln2)
                    {
                        return expr_unary(UnaryMathOp::Exp, (**lhs).clone());
                    }
                    expr_unary(UnaryMathOp::Exp2, a)
                }
                UnaryMathOp::Log | UnaryMathOp::Log2 => {
                    if matches!(&a, TensorExpr::Const(c) if c.is_one()) {
                        return TensorExpr::Const(ScalarConst::from_int(0));
                    }
                    expr_unary(*op, a)
                }
                UnaryMathOp::Rsqrt => {
                    if let TensorExpr::Const(c) = &a
                        && let ExactAlg::Dyadic { num, shift: 0 } = c.exact
                        && let Ok(n) = u32::try_from(num)
                        && n > 0
                    {
                        return TensorExpr::Const(ScalarConst::inv_sqrt(n));
                    }
                    expr_unary(UnaryMathOp::Rsqrt, a)
                }
                UnaryMathOp::Abs => {
                    if is_manifestly_nonneg_alg(&a) {
                        a
                    } else {
                        expr_unary(UnaryMathOp::Abs, a)
                    }
                }
                other => expr_unary(*other, a),
            }
        }
        TensorExpr::Binary { op, lhs, rhs } => {
            let l = rewrite_transcendentals_and_divs(lhs);
            let r = rewrite_transcendentals_and_divs(rhs);
            match op {
                BinaryMathOp::Div => rewrite_div(l, r),
                BinaryMathOp::Mul => rewrite_mul_activations_and_divs(l, r),
                BinaryMathOp::Add => rewrite_add_common_denom(l, r),
                BinaryMathOp::Max | BinaryMathOp::Min => {
                    if l == r {
                        return l;
                    }
                    if r < l {
                        expr_binary(*op, r, l)
                    } else {
                        expr_binary(*op, l, r)
                    }
                }
                other => expr_binary(*other, l, r),
            }
        }
        TensorExpr::Fma { a, b, c } => expr_add(
            expr_mul(
                rewrite_transcendentals_and_divs(a),
                rewrite_transcendentals_and_divs(b),
            ),
            rewrite_transcendentals_and_divs(c),
        ),
        TensorExpr::Ite {
            cond,
            then_val,
            else_val,
        } => TensorExpr::Ite {
            cond: cond.clone(),
            then_val: Box::new(rewrite_transcendentals_and_divs(then_val)),
            else_val: Box::new(rewrite_transcendentals_and_divs(else_val)),
        },
        TensorExpr::Reduce {
            kind,
            bound_id,
            lo,
            hi,
            step,
            body,
        } => TensorExpr::Reduce {
            kind: *kind,
            bound_id: *bound_id,
            lo: lo.clone(),
            hi: hi.clone(),
            step: *step,
            body: Box::new(rewrite_transcendentals_and_divs(body)),
        },
        TensorExpr::TopK {
            output,
            largest,
            tie_break,
            bound_id,
            lo,
            hi,
            rank,
            body,
        } => TensorExpr::TopK {
            output: *output,
            largest: *largest,
            tie_break: *tie_break,
            bound_id: *bound_id,
            lo: lo.clone(),
            hi: hi.clone(),
            rank: rank.clone(),
            body: Box::new(rewrite_transcendentals_and_divs(body)),
        },
        TensorExpr::DequantElem {
            format,
            codes_buf,
            code_coords,
            scales_buf,
            scale_coords,
            tensor_scale,
        } => TensorExpr::DequantElem {
            format: *format,
            codes_buf: codes_buf.clone(),
            code_coords: code_coords.clone(),
            scales_buf: scales_buf.clone(),
            scale_coords: scale_coords.clone(),
            tensor_scale: tensor_scale
                .as_ref()
                .map(|ts| Box::new(rewrite_transcendentals_and_divs(ts))),
        },
        TensorExpr::QuantizeCode {
            format,
            input,
            scale,
            tensor_scale,
        } => TensorExpr::QuantizeCode {
            format: *format,
            input: Box::new(rewrite_transcendentals_and_divs(input)),
            scale: Box::new(rewrite_transcendentals_and_divs(scale)),
            tensor_scale: tensor_scale
                .as_ref()
                .map(|ts| Box::new(rewrite_transcendentals_and_divs(ts))),
        },
        TensorExpr::QuantizeScale {
            format,
            amax,
            tensor_scale,
        } => TensorExpr::QuantizeScale {
            format: *format,
            amax: Box::new(rewrite_transcendentals_and_divs(amax)),
            tensor_scale: tensor_scale
                .as_ref()
                .map(|ts| Box::new(rewrite_transcendentals_and_divs(ts))),
        },
    }
}

fn rewrite_div(num: TensorExpr, den: TensorExpr) -> TensorExpr {
    // 1. `a / 1 -> a`, `a / (-1) -> -1 * a`, `a / (p/q) -> (q/p) * a` for exact non-zero rationals.
    if let TensorExpr::Const(c) = &den {
        if c.is_one() {
            return num;
        }
        if let Some(r) = ExactRat::from_exact_alg(&c.exact)
            && !r.is_zero()
            && let Some(inv) = r.recip()
        {
            return expr_mul(num, TensorExpr::Const(inv.to_scalar_const()));
        }
    }

    // 2. `a / sqrt(x) -> a * rsqrt(x)` and `1 / sqrt(x) -> rsqrt(x)`.
    if let TensorExpr::Unary {
        op: UnaryMathOp::Sqrt,
        arg,
    } = &den
    {
        let rsqrt = expr_unary(UnaryMathOp::Rsqrt, (**arg).clone());
        if matches!(&num, TensorExpr::Const(c) if c.is_one()) {
            return rsqrt;
        }
        return expr_mul(num, rsqrt);
    }

    // 3. `log2(x) / log2(e) -> log(x)`.
    if let TensorExpr::Unary {
        op: UnaryMathOp::Log2,
        arg,
    } = &num
        && matches!(&den, TensorExpr::Const(c) if c.exact == ExactAlg::Log2E)
    {
        return expr_unary(UnaryMathOp::Log, (**arg).clone());
    }

    // 4. `Sigmoid` and `Silu`: denominator is `1 + exp(neg_x)`.
    if let Some(exp_arg) = match_one_plus_exp(&den) {
        if matches!(&num, TensorExpr::Const(c) if c.is_one())
            && let Some(pos_x) = extract_manifest_neg(&exp_arg)
        {
            return expr_unary(UnaryMathOp::Sigmoid, pos_x);
        }
        if is_poly_neg_of(&exp_arg, &num) {
            return expr_unary(UnaryMathOp::Silu, num);
        }
        // Check factored numerator `(x * rest) / (1 + exp(-x)) -> Silu(x) * rest`.
        let mut factors = Vec::new();
        flatten_mul_factors(&num, &mut factors);
        if factors.len() >= 2
            && let Some(pos) = factors.iter().position(|f| is_poly_neg_of(&exp_arg, f))
        {
            let x = factors.remove(pos);
            let rest = build_mul_chain(factors);
            return expr_mul(expr_unary(UnaryMathOp::Silu, x), rest);
        }
        // General identity `a / (1 + exp(-x)) == a * sigmoid(x)` (always defined since `1 + exp(-x) > 1`).
        if let Some(pos_x) = extract_manifest_neg(&exp_arg) {
            return expr_mul(num, expr_unary(UnaryMathOp::Sigmoid, pos_x));
        }
    }

    // 5. Flatten nested divisions: `(a / b) / c -> a / (b * c)` and `a / (b / c) -> (a * c) / b`.
    if let TensorExpr::Binary {
        op: BinaryMathOp::Div,
        lhs: inner_num,
        rhs: inner_den,
    } = num
    {
        return rewrite_div(*inner_num, expr_mul(*inner_den, den));
    }
    if let TensorExpr::Binary {
        op: BinaryMathOp::Div,
        lhs: inner_num,
        rhs: inner_den,
    } = den
    {
        return rewrite_div(expr_mul(num, *inner_den), *inner_num);
    }

    expr_div(num, den)
}

fn rewrite_mul_activations_and_divs(lhs: TensorExpr, rhs: TensorExpr) -> TensorExpr {
    let mut factors = Vec::new();
    flatten_mul_factors(&lhs, &mut factors);
    flatten_mul_factors(&rhs, &mut factors);

    // Combine `Div` factors into a single quotient: `(a / b) * c -> (a * c) / b`.
    let mut num_factors = Vec::new();
    let mut den_factors = Vec::new();
    for f in factors {
        if let TensorExpr::Binary {
            op: BinaryMathOp::Div,
            lhs: n,
            rhs: d,
        } = f
        {
            if !matches!(n.as_ref(), TensorExpr::Const(c) if c.is_one()) {
                num_factors.push(*n);
            }
            den_factors.push(*d);
        } else {
            num_factors.push(f);
        }
    }

    // Combine `Exp2` factors via `2^a * 2^b == 2^(a + b)` and `Exp` factors via `e^a * e^b == e^(a + b)`.
    for exp_op in [UnaryMathOp::Exp2, UnaryMathOp::Exp] {
        let mut exp_args = Vec::new();
        let mut kept = Vec::with_capacity(num_factors.len());
        for f in num_factors {
            if let TensorExpr::Unary { op, arg } = f {
                if op == exp_op {
                    exp_args.push(*arg);
                } else {
                    kept.push(TensorExpr::Unary { op, arg });
                }
            } else {
                kept.push(f);
            }
        }
        if exp_args.len() >= 2 {
            let combined_arg = normalize_ratpoly(&build_add_chain(exp_args));
            let combined = rewrite_transcendentals_and_divs(&expr_unary(exp_op, combined_arg));
            kept.push(combined);
        } else if let Some(only) = exp_args.into_iter().next() {
            kept.push(expr_unary(exp_op, only));
        }
        num_factors = kept;
    }

    // Pair `x * Sigmoid(x) -> Silu(x)` inside product factors.
    let mut changed = true;
    while changed {
        changed = false;
        'outer: for i in 0..num_factors.len() {
            if let TensorExpr::Unary {
                op: UnaryMathOp::Sigmoid,
                arg,
            } = &num_factors[i]
            {
                let target = arg.clone();
                for j in 0..num_factors.len() {
                    if i != j && num_factors[j] == *target {
                        let silu = expr_unary(UnaryMathOp::Silu, *target);
                        let (hi_idx, lo_idx) = if i > j { (i, j) } else { (j, i) };
                        num_factors.remove(hi_idx);
                        num_factors.remove(lo_idx);
                        num_factors.push(silu);
                        changed = true;
                        break 'outer;
                    }
                }
            }
        }
    }

    // Pair `log2(x) * ln(2) -> log(x)`.
    if let Some(ln2_pos) = num_factors
        .iter()
        .position(|f| matches!(f, TensorExpr::Const(c) if c.exact == ExactAlg::Ln2))
        && let Some(log2_pos) = num_factors.iter().position(|f| {
            matches!(
                f,
                TensorExpr::Unary {
                    op: UnaryMathOp::Log2,
                    ..
                }
            )
        })
        && let TensorExpr::Unary { arg, .. } = &num_factors[log2_pos]
    {
        let log_e = expr_unary(UnaryMathOp::Log, (**arg).clone());
        let (hi_idx, lo_idx) = if ln2_pos > log2_pos {
            (ln2_pos, log2_pos)
        } else {
            (log2_pos, ln2_pos)
        };
        num_factors.remove(hi_idx);
        num_factors.remove(lo_idx);
        num_factors.push(log_e);
    }

    let num = if num_factors.is_empty() {
        TensorExpr::Const(ScalarConst::from_int(1))
    } else {
        build_mul_chain(num_factors)
    };
    if den_factors.is_empty() {
        num
    } else {
        let den = build_mul_chain(den_factors);
        rewrite_div(num, den)
    }
}

/// Combines additive `Div` terms sharing an identical denominator: `a / c + b / c -> (a + b) / c`.
fn rewrite_add_common_denom(lhs: TensorExpr, rhs: TensorExpr) -> TensorExpr {
    let mut terms = Vec::new();
    flatten_add_terms(&lhs, &mut terms);
    flatten_add_terms(&rhs, &mut terms);

    let mut by_denom: BTreeMap<TensorExpr, Vec<TensorExpr>> = BTreeMap::new();
    let mut plain: Vec<TensorExpr> = Vec::new();
    for t in terms {
        if let TensorExpr::Binary {
            op: BinaryMathOp::Div,
            lhs: n,
            rhs: d,
        } = t
        {
            by_denom.entry(*d).or_default().push(*n);
        } else {
            plain.push(t);
        }
    }
    for (den, nums) in by_denom {
        let combined_num = build_add_chain(nums);
        plain.push(rewrite_div(combined_num, den));
    }
    build_add_chain(plain)
}

fn is_manifestly_nonneg_alg(expr: &TensorExpr) -> bool {
    match expr {
        TensorExpr::Const(c) => match &c.exact {
            ExactAlg::Dyadic { num, .. } => *num >= 0,
            ExactAlg::Rational { num, den } => *den > 0 && *num >= 0,
            ExactAlg::InvSqrt(_) | ExactAlg::Log2E | ExactAlg::Ln2 => true,
        },
        TensorExpr::Unary {
            op:
                UnaryMathOp::Abs
                | UnaryMathOp::Exp
                | UnaryMathOp::Exp2
                | UnaryMathOp::Sigmoid
                | UnaryMathOp::Sqrt
                | UnaryMathOp::Rsqrt,
            ..
        } => true,
        TensorExpr::Binary {
            op: BinaryMathOp::Add | BinaryMathOp::Mul,
            lhs,
            rhs,
        } => is_manifestly_nonneg_alg(lhs) && is_manifestly_nonneg_alg(rhs),
        _ => false,
    }
}

fn match_one_plus_exp(den: &TensorExpr) -> Option<TensorExpr> {
    let mut terms = Vec::new();
    flatten_add_terms(den, &mut terms);
    if terms.len() != 2 {
        return None;
    }
    let is_one = |e: &TensorExpr| matches!(e, TensorExpr::Const(c) if c.is_one());
    let as_exp = |e: &TensorExpr| match e {
        TensorExpr::Unary {
            op: UnaryMathOp::Exp,
            arg,
        } => Some((**arg).clone()),
        _ => None,
    };
    if is_one(&terms[0]) {
        as_exp(&terms[1])
    } else if is_one(&terms[1]) {
        as_exp(&terms[0])
    } else {
        None
    }
}

fn strip_mul_factor(expr: &TensorExpr, target: &TensorExpr) -> Option<TensorExpr> {
    let mut factors = Vec::new();
    flatten_mul_factors(expr, &mut factors);
    let pos = factors.iter().position(|f| f == target)?;
    factors.remove(pos);
    if factors.is_empty() {
        Some(TensorExpr::Const(ScalarConst::from_int(1)))
    } else {
        Some(build_mul_chain(factors))
    }
}

fn extract_manifest_neg(expr: &TensorExpr) -> Option<TensorExpr> {
    if let TensorExpr::Unary {
        op: UnaryMathOp::Neg,
        arg,
    } = expr
    {
        return Some((**arg).clone());
    }
    if let Some(p) = expr_to_poly(expr)
        && !p.is_empty()
        && p.all_coeffs_negative()
    {
        return Some(poly_to_expr(&p.negate()));
    }
    None
}

fn is_poly_neg_of(cand_neg: &TensorExpr, pos: &TensorExpr) -> bool {
    if let (Some(pn), Some(pp)) = (expr_to_poly(cand_neg), expr_to_poly(pos))
        && let Some(sum) = pn.add(&pp)
    {
        return sum.is_empty();
    }
    false
}

fn flatten_add_terms(expr: &TensorExpr, out: &mut Vec<TensorExpr>) {
    match expr {
        TensorExpr::Binary {
            op: BinaryMathOp::Add,
            lhs,
            rhs,
        } => {
            flatten_add_terms(lhs, out);
            flatten_add_terms(rhs, out);
        }
        other => out.push(other.clone()),
    }
}

fn flatten_mul_factors(expr: &TensorExpr, out: &mut Vec<TensorExpr>) {
    match expr {
        TensorExpr::Binary {
            op: BinaryMathOp::Mul,
            lhs,
            rhs,
        } => {
            flatten_mul_factors(lhs, out);
            flatten_mul_factors(rhs, out);
        }
        other => out.push(other.clone()),
    }
}

pub(super) fn build_add_chain(terms: Vec<TensorExpr>) -> TensorExpr {
    let mut iter = terms.into_iter();
    let Some(mut acc) = iter.next() else {
        return TensorExpr::Const(ScalarConst::from_int(0));
    };
    for t in iter {
        acc = expr_add(acc, t);
    }
    acc
}

pub(super) fn build_mul_chain(factors: Vec<TensorExpr>) -> TensorExpr {
    let mut iter = factors.into_iter();
    let Some(mut acc) = iter.next() else {
        return TensorExpr::Const(ScalarConst::from_int(1));
    };
    for f in iter {
        acc = expr_mul(acc, f);
    }
    acc
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ptx::VarUniformity;
    use crate::spec::{BufferAccess, DimBound, NumericsPolicy, PointwiseOp, SpecDType, TensorNode};
    use verikernel_core::ir::{LinearExpr, VarScope};

    fn empty_spec(mode: NumericsMode, dims: BTreeMap<String, DimBound>) -> OpSpec {
        OpSpec {
            op_name: "unit_test_op".into(),
            dims,
            params: vec![ParamSpec::Buffer {
                name: "x".into(),
                dtype: SpecDType::F32,
                shape: vec!["64".into()],
                access: BufferAccess::In,
                null_slot_protected: false,
                elem_invariant: None,
                value_range: None,
                tolerance: None,
            }],
            numerics: NumericsPolicy {
                mode,
                min_acc_dtype: SpecDType::F32,
                require_finite: true,
                tolerance: None,
            },
            math: vec![TensorNode::Pointwise {
                out: "y".into(),
                func: PointwiseOp::Scale,
                inputs: vec!["x".into()],
                const_f64: Some(1.0),
            }],
        }
    }

    fn load1(buf: &str, idx: IdxExpr) -> TensorExpr {
        TensorExpr::Load {
            buf: buf.to_string(),
            coords: vec![idx],
        }
    }

    fn load2(buf: &str, r: IdxExpr, c: IdxExpr) -> TensorExpr {
        TensorExpr::Load {
            buf: buf.to_string(),
            coords: vec![r, c],
        }
    }

    #[test]
    fn exact_bitwise_rejects_fma_reassociation_rounding_elision_and_signed_zero() {
        let spec = empty_spec(NumericsMode::ExactBitwise, BTreeMap::new());
        let vt = VarTable::new();
        let a = load1("a", IdxExpr::var(0));
        let b = load1("b", IdxExpr::var(0));
        let c = load1("c", IdxExpr::var(0));

        // FMA != add(mul(a, b), c) under ExactBitwise.
        let fma_e = TensorExpr::Fma {
            a: Box::new(a.clone()),
            b: Box::new(b.clone()),
            c: Box::new(c.clone()),
        };
        let mul_add = expr_add(expr_mul(a.clone(), b.clone()), c.clone());
        assert!(matches!(
            check_tensor_expr_equiv(
                &fma_e,
                &mul_add,
                &[],
                NumericsMode::ExactBitwise,
                &spec,
                &vt,
                SolverMode::Z3,
                1000,
            ),
            EquivVerdict::Refuted { .. }
        ));

        // (a + b) + c != a + (b + c) under ExactBitwise.
        let left_assoc = expr_add(expr_add(a.clone(), b.clone()), c.clone());
        let right_assoc = expr_add(a.clone(), expr_add(b.clone(), c.clone()));
        assert!(matches!(
            check_tensor_expr_equiv(
                &left_assoc,
                &right_assoc,
                &[],
                NumericsMode::ExactBitwise,
                &spec,
                &vt,
                SolverMode::Z3,
                1000,
            ),
            EquivVerdict::Refuted { .. }
        ));

        // RoundTo(Bf16)(a) != a under ExactBitwise.
        let rounded = expr_unary(UnaryMathOp::RoundTo(SpecDType::Bf16), a.clone());
        assert!(matches!(
            check_tensor_expr_equiv(
                &rounded,
                &a,
                &[],
                NumericsMode::ExactBitwise,
                &spec,
                &vt,
                SolverMode::Z3,
                1000,
            ),
            EquivVerdict::Refuted { .. }
        ));

        // -0.0 != +0.0 under ExactBitwise.
        let neg_zero = TensorExpr::Const(ScalarConst::from_f32(-0.0));
        let pos_zero = TensorExpr::Const(ScalarConst::from_f32(0.0));
        assert!(matches!(
            check_tensor_expr_equiv(
                &neg_zero,
                &pos_zero,
                &[],
                NumericsMode::ExactBitwise,
                &spec,
                &vt,
                SolverMode::Z3,
                1000,
            ),
            EquivVerdict::Refuted { .. }
        ));

        // Exact commutativity `a + b == b + a` IS proved under ExactBitwise.
        let ab = expr_add(a.clone(), b.clone());
        let ba = expr_add(b, a);
        assert_eq!(
            check_tensor_expr_equiv(
                &ab,
                &ba,
                &[],
                NumericsMode::ExactBitwise,
                &spec,
                &vt,
                SolverMode::Z3,
                1000,
            ),
            EquivVerdict::Proved { via_smt: false }
        );
    }

    #[test]
    fn swiglu_silu_exp2_and_sigmoid_variants_prove_in_tier1() {
        let spec = empty_spec(NumericsMode::ExactAlgebraic, BTreeMap::new());
        let vt = VarTable::new();
        let gate = load1("gate", IdxExpr::var(0));
        let up = load1("up", IdxExpr::var(0));

        let expected = expr_mul(expr_unary(UnaryMathOp::Silu, gate.clone()), up.clone());

        // Form A: `up * (gate * sigmoid(gate))`.
        let via_sigmoid = expr_mul(
            up.clone(),
            expr_mul(gate.clone(), expr_unary(UnaryMathOp::Sigmoid, gate.clone())),
        );
        assert_eq!(
            check_tensor_expr_equiv(
                &via_sigmoid,
                &expected,
                &[],
                NumericsMode::ExactAlgebraic,
                &spec,
                &vt,
                SolverMode::Z3,
                1000,
            ),
            EquivVerdict::Proved { via_smt: false }
        );

        // Form B: `(gate / (1 + exp2(-gate * LOG2_E))) * up`.
        let via_exp2 = expr_mul(
            expr_div(
                gate.clone(),
                expr_add(
                    TensorExpr::Const(ScalarConst::from_f32(1.0)),
                    expr_unary(
                        UnaryMathOp::Exp2,
                        expr_mul(
                            gate.clone(),
                            TensorExpr::Const(ScalarConst::from_f32(-std::f32::consts::LOG2_E)),
                        ),
                    ),
                ),
            ),
            up,
        );
        assert_eq!(
            check_tensor_expr_equiv(
                &via_exp2,
                &expected,
                &[],
                NumericsMode::ExactAlgebraic,
                &spec,
                &vt,
                SolverMode::Z3,
                1000,
            ),
            EquivVerdict::Proved { via_smt: false }
        );
    }

    #[test]
    fn rmsnorm_factor_hoisting_and_eps_snapping_prove_in_tier1() {
        let mut dims = BTreeMap::new();
        dims.insert(
            "D".into(),
            DimBound {
                eq: Some(128),
                ..Default::default()
            },
        );
        let mut spec = empty_spec(NumericsMode::ExactAlgebraic, dims);
        spec.math.push(TensorNode::Reduce {
            out: "ms".into(),
            input: "x".into(),
            kind: crate::spec::ReduceKind::MeanSq,
            eps: Some(1e-5),
            axis: None,
            keepdims: false,
        });
        let vt = VarTable::new();
        let r = IdxExpr::var(0);
        let c = IdxExpr::var(1);

        // Spec form: `x[r, c] * rsqrt((Sum_{k=0..128} x[r, k]*x[r, k]) / 128 + 1e-5) * w[c]`.
        let sum_sq = TensorExpr::Reduce {
            kind: ExprReduceKind::Sum,
            bound_id: 0,
            lo: IdxExpr::zero(),
            hi: IdxExpr::constant(128),
            step: 1,
            body: Box::new(expr_mul(
                load2("x", r.clone(), IdxExpr::bound(0)),
                load2("x", r.clone(), IdxExpr::bound(0)),
            )),
        };
        let expected = expr_mul(
            expr_mul(
                load2("x", r.clone(), c.clone()),
                expr_unary(
                    UnaryMathOp::Rsqrt,
                    expr_add(
                        expr_div(sum_sq, TensorExpr::Const(ScalarConst::from_int(128))),
                        TensorExpr::Const(ScalarConst::from_f64(1e-5)),
                    ),
                ),
            ),
            load1("w", c.clone()),
        );

        // Lifted PTX form: factor `1/128` inside sum, BF16 cast elided, FMA, different operand order.
        let sum_scaled = TensorExpr::Reduce {
            kind: ExprReduceKind::Sum,
            bound_id: 7,
            lo: IdxExpr::zero(),
            hi: IdxExpr::constant(128),
            step: 1,
            body: Box::new(expr_mul(
                TensorExpr::Const(ScalarConst::from_f32(1.0 / 128.0)),
                expr_mul(
                    load2("x", r.clone(), IdxExpr::bound(7)),
                    load2("x", r.clone(), IdxExpr::bound(7)),
                ),
            )),
        };
        let actual = expr_unary(
            UnaryMathOp::RoundTo(SpecDType::Bf16),
            expr_mul(
                load1("w", c.clone()),
                expr_mul(
                    expr_unary(
                        UnaryMathOp::Rsqrt,
                        expr_add(
                            TensorExpr::Const(ScalarConst::from_f32(1e-5_f32)),
                            sum_scaled,
                        ),
                    ),
                    load2("x", r, c),
                ),
            ),
        );

        assert_eq!(
            check_tensor_expr_equiv(
                &actual,
                &expected,
                &[],
                NumericsMode::ExactAlgebraic,
                &spec,
                &vt,
                SolverMode::Z3,
                1000,
            ),
            EquivVerdict::Proved { via_smt: false }
        );
    }

    #[test]
    fn sum_strided_rerolling_and_nested_tile_flattening_for_symbolic_k() {
        let mut dims = BTreeMap::new();
        dims.insert(
            "K".into(),
            DimBound {
                min: Some(1),
                max: Some(4096),
                multiple_of: None,
                eq: None,
            },
        );
        let spec = empty_spec(NumericsMode::ExactAlgebraic, dims);
        let mut vt = VarTable::new();
        let k_var = vt.intern("K", VarUniformity::Grid, Some(1), Some(4096), None, false);
        let r = IdxExpr::var(vt.intern("r", VarUniformity::Thread, Some(0), Some(15), None, true));
        let c = IdxExpr::var(vt.intern("c", VarUniformity::Thread, Some(0), Some(15), None, true));
        let k_hi = IdxExpr::var(k_var);

        let expected = TensorExpr::Reduce {
            kind: ExprReduceKind::Sum,
            bound_id: 0,
            lo: IdxExpr::zero(),
            hi: k_hi.clone(),
            step: 1,
            body: Box::new(expr_mul(
                load2("a", r.clone(), IdxExpr::bound(0)),
                load2("b", c.clone(), IdxExpr::bound(0)),
            )),
        };

        // 1. Guarded 4x strided unrolled loop for arbitrary symbolic K.
        let mk_lane = |j: i64| -> TensorExpr {
            let idx = IdxExpr::bound(0).add(&IdxExpr::constant(j));
            let val = expr_mul(
                load2("a", r.clone(), idx.clone()),
                load2("b", c.clone(), idx.clone()),
            );
            TensorExpr::Ite {
                cond: vec![IdxGuard::new(idx, CmpOp::Lt, k_hi.clone())],
                then_val: Box::new(val),
                else_val: Box::new(TensorExpr::Const(ScalarConst::from_int(0))),
            }
        };
        let strided = TensorExpr::Reduce {
            kind: ExprReduceKind::Sum,
            bound_id: 0,
            lo: IdxExpr::zero(),
            hi: k_hi.clone(),
            step: 4,
            body: Box::new(expr_add(
                expr_add(mk_lane(0), mk_lane(1)),
                expr_add(mk_lane(2), mk_lane(3)),
            )),
        };
        assert_eq!(
            check_tensor_expr_equiv(
                &strided,
                &expected,
                &[],
                NumericsMode::ExactAlgebraic,
                &spec,
                &vt,
                SolverMode::Z3,
                1000,
            ),
            EquivVerdict::Proved { via_smt: false }
        );

        // 2. Guarded nested tile loop `t = 0..cdiv(K, 16), j = 0..16` for arbitrary symbolic K.
        let tiled_idx = IdxExpr::bound(10).scale(16).add(&IdxExpr::bound(11));
        let nested_tiled = TensorExpr::Reduce {
            kind: ExprReduceKind::Sum,
            bound_id: 10,
            lo: IdxExpr::zero(),
            hi: k_hi.add(&IdxExpr::constant(15)).floor_div(16),
            step: 1,
            body: Box::new(TensorExpr::Reduce {
                kind: ExprReduceKind::Sum,
                bound_id: 11,
                lo: IdxExpr::zero(),
                hi: IdxExpr::constant(16),
                step: 1,
                body: Box::new(TensorExpr::Ite {
                    cond: vec![IdxGuard::new(tiled_idx.clone(), CmpOp::Lt, k_hi.clone())],
                    then_val: Box::new(expr_mul(
                        load2("a", r.clone(), tiled_idx.clone()),
                        load2("b", c.clone(), tiled_idx),
                    )),
                    else_val: Box::new(TensorExpr::Const(ScalarConst::from_int(0))),
                }),
            }),
        };
        assert_eq!(
            check_tensor_expr_equiv(
                &nested_tiled,
                &expected,
                &[],
                NumericsMode::ExactAlgebraic,
                &spec,
                &vt,
                SolverMode::Z3,
                1000,
            ),
            EquivVerdict::Proved { via_smt: false }
        );

        // 3. Strided outer tile loop `t = 0..K step 16, j = 0..16` for arbitrary symbolic K.
        let strided_idx = IdxExpr::bound(20).add(&IdxExpr::bound(21));
        let strided_tiled = TensorExpr::Reduce {
            kind: ExprReduceKind::Sum,
            bound_id: 20,
            lo: IdxExpr::zero(),
            hi: k_hi.clone(),
            step: 16,
            body: Box::new(TensorExpr::Reduce {
                kind: ExprReduceKind::Sum,
                bound_id: 21,
                lo: IdxExpr::zero(),
                hi: IdxExpr::constant(16),
                step: 1,
                body: Box::new(TensorExpr::Ite {
                    cond: vec![IdxGuard::new(strided_idx.clone(), CmpOp::Lt, k_hi.clone())],
                    then_val: Box::new(expr_mul(
                        load2("a", r, strided_idx.clone()),
                        load2("b", c, strided_idx),
                    )),
                    else_val: Box::new(TensorExpr::Const(ScalarConst::from_int(0))),
                }),
            }),
        };
        assert_eq!(
            check_tensor_expr_equiv(
                &strided_tiled,
                &expected,
                &[],
                NumericsMode::ExactAlgebraic,
                &spec,
                &vt,
                SolverMode::Z3,
                1000,
            ),
            EquivVerdict::Proved { via_smt: false }
        );
    }

    #[test]
    fn ratpoly_distributivity_and_common_denom_prove_without_smt() {
        let spec = empty_spec(NumericsMode::ExactAlgebraic, BTreeMap::new());
        let vt = VarTable::new();
        let a = load1("a", IdxExpr::var(0));
        let b = load1("b", IdxExpr::var(0));
        let c = load1("c", IdxExpr::var(0));

        // `(a + b) * c == a * c + b * c`.
        let lhs = expr_mul(expr_add(a.clone(), b.clone()), c.clone());
        let rhs = expr_add(
            expr_mul(a.clone(), c.clone()),
            expr_mul(b.clone(), c.clone()),
        );
        assert_eq!(
            check_tensor_expr_equiv(
                &lhs,
                &rhs,
                &[],
                NumericsMode::ExactAlgebraic,
                &spec,
                &vt,
                SolverMode::Z3,
                1000,
            ),
            EquivVerdict::Proved { via_smt: false }
        );

        // `a / c + b / c == (a + b) / c`.
        let div_sum = expr_add(
            expr_div(a.clone(), c.clone()),
            expr_div(b.clone(), c.clone()),
        );
        let sum_div = expr_div(expr_add(a, b), c);
        assert_eq!(
            check_tensor_expr_equiv(
                &div_sum,
                &sum_div,
                &[],
                NumericsMode::ExactAlgebraic,
                &spec,
                &vt,
                SolverMode::Z3,
                1000,
            ),
            EquivVerdict::Proved { via_smt: false }
        );

        // `Opaque` fails closed to `Inconclusive`.
        let opq = TensorExpr::Opaque("unliftable instruction".into());
        assert!(matches!(
            check_tensor_expr_equiv(
                &opq,
                &sum_div,
                &[],
                NumericsMode::ExactAlgebraic,
                &spec,
                &vt,
                SolverMode::Z3,
                1000,
            ),
            EquivVerdict::Inconclusive { .. }
        ));

        // Smoke-check guard usage with `LinearCmp`.
        let g = LinearCmp {
            lhs: LinearExpr::single_var(0, VarScope::ThreadLocal),
            op: CmpOp::Lt,
            rhs: LinearExpr::constant(64),
        };
        assert_eq!(
            check_tensor_expr_equiv(
                &lhs,
                &rhs,
                &[g],
                NumericsMode::ExactAlgebraic,
                &spec,
                &vt,
                SolverMode::Z3,
                1000,
            ),
            EquivVerdict::Proved { via_smt: false }
        );
    }

    #[test]
    fn quantized_tiled_gemm_and_split_k_fuse_in_tier1() {
        let mut dims = BTreeMap::new();
        dims.insert(
            "K".into(),
            DimBound {
                min: Some(16),
                max: Some(4096),
                multiple_of: Some(16),
                eq: None,
            },
        );
        let spec = empty_spec(NumericsMode::ExactAlgebraic, dims);
        let mut vt = VarTable::new();
        let k_var = vt.intern(
            "K",
            VarUniformity::Grid,
            Some(16),
            Some(4096),
            Some(16),
            false,
        );
        let m = IdxExpr::var(vt.intern("m", VarUniformity::Thread, Some(0), Some(15), None, true));
        let n = IdxExpr::var(vt.intern("n", VarUniformity::Thread, Some(0), Some(15), None, true));
        let k_hi = IdxExpr::var(k_var);

        // Spec form: `Sum_{k=0..K} DequantElem(NVFP4, codes[m, k], scales[m, k/16], Some(ts[0])) * rhs[n, k]`.
        let ts = load1("ts", IdxExpr::zero());
        let expected = TensorExpr::Reduce {
            kind: ExprReduceKind::Sum,
            bound_id: 0,
            lo: IdxExpr::zero(),
            hi: k_hi.clone(),
            step: 1,
            body: Box::new(expr_mul(
                TensorExpr::DequantElem {
                    format: crate::spec::BlockQuantFormat::Nvfp4Ue4m3B16,
                    codes_buf: "codes".into(),
                    code_coords: vec![m.clone(), IdxExpr::bound(0)],
                    scales_buf: "scales".into(),
                    scale_coords: vec![m.clone(), IdxExpr::bound(0).floor_div(16)],
                    tensor_scale: Some(Box::new(ts.clone())),
                },
                load2("rhs", n.clone(), IdxExpr::bound(0)),
            )),
        };

        // Tiled kernel form with hoisted `ts[0]` outside `Sum_{t=0..K/16} Sum_{j=0..16}`!
        let tiled_k = IdxExpr::bound(0).scale(16).add(&IdxExpr::bound(1));
        let actual_tiled = expr_mul(
            ts,
            TensorExpr::Reduce {
                kind: ExprReduceKind::Sum,
                bound_id: 0,
                lo: IdxExpr::zero(),
                hi: k_hi.floor_div(16),
                step: 1,
                body: Box::new(TensorExpr::Reduce {
                    kind: ExprReduceKind::Sum,
                    bound_id: 1,
                    lo: IdxExpr::zero(),
                    hi: IdxExpr::constant(16),
                    step: 1,
                    body: Box::new(expr_mul(
                        TensorExpr::DequantElem {
                            format: crate::spec::BlockQuantFormat::Nvfp4Ue4m3B16,
                            codes_buf: "codes".into(),
                            code_coords: vec![m.clone(), tiled_k.clone()],
                            scales_buf: "scales".into(),
                            scale_coords: vec![m.clone(), IdxExpr::bound(0)],
                            tensor_scale: None,
                        },
                        load2("rhs", n.clone(), tiled_k),
                    )),
                }),
            },
        );
        assert_eq!(
            check_tensor_expr_equiv(
                &actual_tiled,
                &expected,
                &[],
                NumericsMode::ExactAlgebraic,
                &spec,
                &vt,
                SolverMode::Z3,
                1000,
            ),
            EquivVerdict::Proved { via_smt: false }
        );

        // Split-K symbolic fusion: `Sum_{k=0..K/2} f(k) + Sum_{k=K/2..K} f(k) == Sum_{k=0..K} f(k)`.
        let half_k = k_hi.floor_div(2);
        let mk_term = |bid: u32| {
            expr_mul(
                load2("a", m.clone(), IdxExpr::bound(bid)),
                load2("b", n.clone(), IdxExpr::bound(bid)),
            )
        };
        let split_k = expr_add(
            TensorExpr::Reduce {
                kind: ExprReduceKind::Sum,
                bound_id: 0,
                lo: IdxExpr::zero(),
                hi: half_k.clone(),
                step: 1,
                body: Box::new(mk_term(0)),
            },
            TensorExpr::Reduce {
                kind: ExprReduceKind::Sum,
                bound_id: 1,
                lo: half_k,
                hi: k_hi.clone(),
                step: 1,
                body: Box::new(mk_term(1)),
            },
        );
        let full_k = TensorExpr::Reduce {
            kind: ExprReduceKind::Sum,
            bound_id: 0,
            lo: IdxExpr::zero(),
            hi: k_hi,
            step: 1,
            body: Box::new(mk_term(0)),
        };
        assert_eq!(
            check_tensor_expr_equiv(
                &split_k,
                &full_k,
                &[],
                NumericsMode::ExactAlgebraic,
                &spec,
                &vt,
                SolverMode::Z3,
                1000,
            ),
            EquivVerdict::Proved { via_smt: false }
        );
    }

    #[test]
    fn alg_core_and_mag_dual_bridges_preserve_free_then_bound_and_shadowed_reduces() {
        let load_k = |buf: &str, bid: u32| TensorExpr::Load {
            buf: buf.to_owned(),
            coords: vec![IdxExpr::bound(bid)],
        };

        // 1. Free-then-bound: `a[b0] + Sum_{b0=0..4} a[b0]` must NOT hoist `a[b0]` out of `ReduceSum`
        //    nor collapse it with the outer free occurrence into `5 * a[b0]`.
        let free_and_bound = expr_add(
            load_k("a", 0),
            TensorExpr::Reduce {
                kind: ExprReduceKind::Sum,
                bound_id: 0,
                lo: IdxExpr::zero(),
                hi: IdxExpr::constant(4),
                step: 1,
                body: Box::new(load_k("a", 0)),
            },
        );
        let canon_fb = apply_core_algebraic_canon(&free_and_bound);
        let hoisted_wrong = expr_mul(TensorExpr::Const(ScalarConst::from_int(5)), load_k("a", 0));
        assert_ne!(
            canon_fb,
            apply_core_algebraic_canon(&hoisted_wrong),
            "bound load inside ReduceSum must never be hoisted or merged with outer free atom"
        );
        assert!(
            matches!(
                canon_fb,
                TensorExpr::Binary {
                    op: BinaryMathOp::Add,
                    ..
                }
            ),
            "free + bound sum must keep ReduceSum distinct from outer free atom: {canon_fb:?}"
        );

        // 2. Shadowed nested Reduce: `Sum_{b0=0..4} (a[b0] + Sum_{b0=0..2} c[b0] + b[b0])`.
        //    After exiting the inner shadowed `Reduce(0)`, `b[b0]` must remain bound to the outer
        //    `Reduce(0)` and must NOT be hoisted outside as `4 * b[b0]`.
        let shadowed = TensorExpr::Reduce {
            kind: ExprReduceKind::Sum,
            bound_id: 0,
            lo: IdxExpr::zero(),
            hi: IdxExpr::constant(4),
            step: 1,
            body: Box::new(expr_add(
                expr_add(
                    load_k("a", 0),
                    TensorExpr::Reduce {
                        kind: ExprReduceKind::Sum,
                        bound_id: 0,
                        lo: IdxExpr::zero(),
                        hi: IdxExpr::constant(2),
                        step: 1,
                        body: Box::new(load_k("c", 0)),
                    },
                ),
                load_k("b", 0),
            )),
        };
        let canon_sh = apply_core_algebraic_canon(&shadowed);
        fn has_b_under_outer_reduce(e: &TensorExpr, in_outer_reduce: bool) -> (bool, bool) {
            match e {
                TensorExpr::Load { buf, .. } if buf == "b" => (in_outer_reduce, !in_outer_reduce),
                TensorExpr::Binary { lhs, rhs, .. } => {
                    let (in1, out1) = has_b_under_outer_reduce(lhs, in_outer_reduce);
                    let (in2, out2) = has_b_under_outer_reduce(rhs, in_outer_reduce);
                    (in1 || in2, out1 || out2)
                }
                TensorExpr::Reduce {
                    kind: ExprReduceKind::Sum,
                    bound_id: 0,
                    hi,
                    body,
                    ..
                } => has_b_under_outer_reduce(body, in_outer_reduce || *hi == IdxExpr::constant(4)),
                TensorExpr::Reduce { body, .. } | TensorExpr::Unary { arg: body, .. } => {
                    has_b_under_outer_reduce(body, in_outer_reduce)
                }
                _ => (false, false),
            }
        }
        let (b_inside_outer, b_escaped_outside) = has_b_under_outer_reduce(&canon_sh, false);
        assert!(
            b_inside_outer && !b_escaped_outside,
            "outer `b[b0]` after shadowed inner `Reduce(0)` must stay inside outer `ReduceSum`: {canon_sh:?}"
        );

        // 3. `magnitude_dual` preserves nested shadowed `Reduce(0)` bounds and headers verbatim.
        let nested_sub = TensorExpr::Reduce {
            kind: ExprReduceKind::Sum,
            bound_id: 0,
            lo: IdxExpr::zero(),
            hi: IdxExpr::constant(4),
            step: 1,
            body: Box::new(expr_binary(
                BinaryMathOp::Sub,
                load_k("a", 0),
                TensorExpr::Reduce {
                    kind: ExprReduceKind::Sum,
                    bound_id: 0,
                    lo: IdxExpr::zero(),
                    hi: IdxExpr::constant(2),
                    step: 1,
                    body: Box::new(load_k("b", 0)),
                },
            )),
        };
        let dual = crate::verify::functional::magnitude_dual(&nested_sub);
        match dual {
            TensorExpr::Reduce {
                kind: ExprReduceKind::Sum,
                bound_id: 0,
                lo,
                hi,
                body,
                ..
            } => {
                assert_eq!(lo, IdxExpr::zero());
                assert_eq!(hi, IdxExpr::constant(4));
                match *body {
                    TensorExpr::Binary {
                        op: BinaryMathOp::Add,
                        rhs,
                        ..
                    } => match *rhs {
                        TensorExpr::Reduce {
                            kind: ExprReduceKind::Sum,
                            bound_id: 0,
                            lo: ilo,
                            hi: ihi,
                            ..
                        } => {
                            assert_eq!(ilo, IdxExpr::zero());
                            assert_eq!(ihi, IdxExpr::constant(2));
                        }
                        other => panic!("expected preserved inner ReduceSum, got {other:?}"),
                    },
                    other => panic!("expected Add in magnitude dual body, got {other:?}"),
                }
            }
            other => panic!("expected preserved outer ReduceSum, got {other:?}"),
        }
    }
}
