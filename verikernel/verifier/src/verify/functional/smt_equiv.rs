//! Two-sorted purified `QF_LIA -> QF_UFNRA` dual-SMT (`Z3 ∧ CVC5`) equivalence fallback
//! and pure-`QF_LIA` index/guard discharge helpers with deterministic concrete `f64` witness
//! validation.

use super::canon::EquivVerdict;
use super::expr::{
    BinaryMathOp, ExactAlg, ExprReduceKind, IdxAtom, IdxExpr, IdxGuard, ScalarConst, TensorExpr,
    TopKOutputKind, TopKTieBreak, UnaryMathOp,
};
use crate::hw_numerics::erf_f64;
use crate::ptx::VarTable;
use crate::smt::{
    SmtResult, SolverMode, check_checked_smt2_with_witness, check_raw_smt2, emit_var_preamble,
    fmt_int, fmt_linear_cmp,
};
use crate::spec::BlockQuantFormat;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use verikernel_core::ir::{CmpOp, LinearCmp};

/// Per-query solver timeout cap (ms) for algebraic equivalence subqueries.
const EQUIV_SMT_TIMEOUT_CAP_MS: u64 = 2000;

/// Maximum recursion depth for purifying nested binder (`Sum`/`MaxOver`/`MinOver`/`ArgMaxOver`) bodies.
const MAX_BINDER_PURIFY_DEPTH: usize = 3;

/// Maximum ground terms per UF family for quadratic pair axioms (prevents blowup).
const MAX_EXP_PAIR_TERMS: usize = 16;

// ============================================================================
// Part A: Pure `QF_LIA` Index & Guard Discharge (Zero `div`/`mod` Operators)
// ============================================================================

type LoadIntGroupMap = BTreeMap<(String, usize), Vec<(Vec<String>, String)>>;
type LoadClassMap = BTreeMap<(String, usize), Vec<(Vec<IdxExpr>, u32)>>;
type IdxEquivKey = (IdxExpr, IdxExpr, Vec<IdxGuard>, Vec<IdxGuard>);
type GuardImpliedKey = (Vec<IdxGuard>, Vec<IdxGuard>, Vec<IdxGuard>);
type GuardsEquivKey = (Vec<IdxGuard>, Vec<IdxGuard>, Vec<IdxGuard>, Vec<IdxGuard>);

/// Per-verification deterministic cache for pure `QF_LIA` index and guard equivalence queries
/// shared across all `RecordedStore`s of a kernel.
#[derive(Default)]
pub struct LiaEquivCache {
    idx_equiv: BTreeMap<IdxEquivKey, SmtResult>,
    guard_implied: BTreeMap<GuardImpliedKey, Option<bool>>,
    guards_equiv: BTreeMap<GuardsEquivKey, SmtResult>,
}

fn canonical_linear_guards_key(guards: &[LinearCmp]) -> Vec<IdxGuard> {
    let mut out: Vec<IdxGuard> = guards
        .iter()
        .map(|g| {
            IdxGuard::new(
                IdxExpr::from_linear(&g.lhs),
                g.op,
                IdxExpr::from_linear(&g.rhs),
            )
        })
        .collect();
    out.sort();
    out.dedup();
    out
}

fn canonical_idx_guards_key(guards: &[IdxGuard]) -> Vec<IdxGuard> {
    let mut out = guards.to_vec();
    out.sort();
    out.dedup();
    out
}

pub(super) struct LiaEmitter<'a> {
    var_table: &'a VarTable,
    extra_vars: BTreeSet<u32>,
    declared_bounds: BTreeSet<u32>,
    div_mod_map: BTreeMap<(IdxExpr, i64), (String, String)>,
    div_mod_axioms: Vec<String>,
    load_int_map: BTreeMap<(String, Vec<IdxExpr>), String>,
    load_int_by_buf: LoadIntGroupMap,
    next_id: usize,
}

impl<'a> LiaEmitter<'a> {
    pub(super) fn new(var_table: &'a VarTable) -> Self {
        Self {
            var_table,
            extra_vars: BTreeSet::new(),
            declared_bounds: BTreeSet::new(),
            div_mod_map: BTreeMap::new(),
            div_mod_axioms: Vec::new(),
            load_int_map: BTreeMap::new(),
            load_int_by_buf: BTreeMap::new(),
            next_id: 0,
        }
    }

    fn fresh_id(&mut self) -> usize {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    pub(super) fn fmt_idx(&mut self, expr: &IdxExpr) -> Result<String, String> {
        if expr.terms.is_empty() {
            return Ok(fmt_int(expr.constant));
        }
        let mut parts = Vec::with_capacity(expr.terms.len() + 1);
        if expr.constant != 0 {
            parts.push(fmt_int(expr.constant));
        }
        for (atom, &coeff) in &expr.terms {
            if coeff == 0 {
                continue;
            }
            let sym = self.fmt_atom(atom)?;
            if coeff == 1 {
                parts.push(sym);
            } else if coeff == -1 {
                parts.push(format!("(- {sym})"));
            } else {
                parts.push(format!("(* {} {sym})", fmt_int(coeff)));
            }
        }
        if parts.is_empty() {
            Ok("0".to_string())
        } else if parts.len() == 1 {
            Ok(parts.remove(0))
        } else {
            Ok(format!("(+ {})", parts.join(" ")))
        }
    }

    fn fmt_atom(&mut self, atom: &IdxAtom) -> Result<String, String> {
        match atom {
            IdxAtom::Var(vid) => {
                if self.var_table.get(*vid).is_none() {
                    self.extra_vars.insert(*vid);
                }
                Ok(format!("v_{vid}"))
            }
            IdxAtom::Bound(bid) => {
                self.declared_bounds.insert(*bid);
                Ok(format!("b_{bid}"))
            }
            IdxAtom::FloorDiv(inner, d) => {
                let (q, _) = self.intern_div_mod(inner, *d)?;
                Ok(q)
            }
            IdxAtom::FloorMod(inner, d) => {
                let (_, r) = self.intern_div_mod(inner, *d)?;
                Ok(r)
            }
            IdxAtom::LoadInt { buf, coords } => {
                let key = (buf.clone(), coords.clone());
                if let Some(existing) = self.load_int_map.get(&key) {
                    return Ok(existing.clone());
                }
                let mut smt_coords = Vec::with_capacity(coords.len());
                for c in coords {
                    smt_coords.push(self.fmt_idx(c)?);
                }
                let id = self.fresh_id();
                let sym = format!("li_{id}");
                self.load_int_map.insert(key, sym.clone());
                self.load_int_by_buf
                    .entry((buf.clone(), coords.len()))
                    .or_default()
                    .push((smt_coords, sym.clone()));
                Ok(sym)
            }
        }
    }

    fn intern_div_mod(&mut self, inner: &IdxExpr, d: i64) -> Result<(String, String), String> {
        if d <= 0 {
            return Err(format!(
                "non-positive divisor {d} in Euclidean QF_LIA encoding"
            ));
        }
        let key = (inner.clone(), d);
        if let Some(pair) = self.div_mod_map.get(&key) {
            return Ok(pair.clone());
        }
        let inner_smt = self.fmt_idx(inner)?;
        let id = self.fresh_id();
        let q = format!("euq_{id}");
        let r = format!("eur_{id}");
        let d_lit = fmt_int(d);
        self.div_mod_axioms.push(format!(
            "(declare-const {q} Int)\n(declare-const {r} Int)\n(assert (>= {r} 0))\n(assert (< {r} {d_lit}))\n(assert (= {inner_smt} (+ (* {d_lit} {q}) {r})))"
        ));
        self.div_mod_map.insert(key, (q.clone(), r.clone()));
        Ok((q, r))
    }

    pub(super) fn fmt_guard(&mut self, g: &IdxGuard) -> Result<String, String> {
        let l = self.fmt_idx(&g.lhs)?;
        let r = self.fmt_idx(&g.rhs)?;
        Ok(match g.op {
            CmpOp::Eq => format!("(= {l} {r})"),
            CmpOp::Ne => format!("(not (= {l} {r}))"),
            CmpOp::Lt => format!("(< {l} {r})"),
            CmpOp::Le => format!("(<= {l} {r})"),
            CmpOp::Gt => format!("(> {l} {r})"),
            CmpOp::Ge => format!("(>= {l} {r})"),
        })
    }

    pub(super) fn fmt_guard_conj(&mut self, gs: &[IdxGuard]) -> Result<String, String> {
        if gs.is_empty() {
            return Ok("true".to_string());
        }
        let mut parts = Vec::with_capacity(gs.len());
        for g in gs {
            parts.push(self.fmt_guard(g)?);
        }
        if parts.len() == 1 {
            Ok(parts.remove(0))
        } else {
            Ok(format!("(and {})", parts.join(" ")))
        }
    }

    pub(super) fn integer_loads(&self) -> impl Iterator<Item = (&str, &str)> {
        self.load_int_map
            .iter()
            .map(|((name, _), symbol)| (name.as_str(), symbol.as_str()))
    }

    pub(super) fn build_preamble(
        &self,
        guards: &[LinearCmp],
        extra_guard_smts: &[String],
    ) -> String {
        let mut out = emit_var_preamble(self.var_table, "QF_LIA", false);
        for &vid in &self.extra_vars {
            let _ = writeln!(out, "(declare-const v_{vid} Int)");
        }
        for &bid in &self.declared_bounds {
            let _ = writeln!(out, "(declare-const b_{bid} Int)");
        }
        for sym in self.load_int_map.values() {
            let _ = writeln!(out, "(declare-const {sym} Int)");
        }
        for ax in &self.div_mod_axioms {
            out.push_str(ax);
            out.push('\n');
        }
        // Pairwise read congruence for `LoadInt` on the same buffer and rank.
        for entries in self.load_int_by_buf.values() {
            for i in 0..entries.len() {
                for j in (i + 1)..entries.len() {
                    let (ci, si) = &entries[i];
                    let (cj, sj) = &entries[j];
                    let eq_coords: Vec<String> = ci
                        .iter()
                        .zip(cj.iter())
                        .map(|(a, b)| format!("(= {a} {b})"))
                        .collect();
                    let cond = if eq_coords.is_empty() {
                        "true".to_string()
                    } else if eq_coords.len() == 1 {
                        eq_coords[0].clone()
                    } else {
                        format!("(and {})", eq_coords.join(" "))
                    };
                    let _ = writeln!(out, "(assert (=> {cond} (= {si} {sj})))");
                }
            }
        }
        for g in guards {
            let _ = writeln!(out, "(assert {})", fmt_linear_cmp(g, ""));
        }
        for eg in extra_guard_smts {
            let _ = writeln!(out, "(assert {eg})");
        }
        out
    }
}

/// Checks whether two [`IdxExpr`] coordinates are universally equal under `guards`, `extra_guards`,
/// and `var_table` axioms in pure `QF_LIA` (`Z3 ∧ CVC5`), memoized in `cache`.
#[allow(clippy::too_many_arguments)]
pub fn check_idx_equiv_qf_lia_cached(
    a: &IdxExpr,
    b: &IdxExpr,
    guards: &[LinearCmp],
    extra_guards: &[IdxGuard],
    var_table: &VarTable,
    solver_mode: SolverMode,
    timeout_ms: u64,
    cache: &mut LiaEquivCache,
) -> SmtResult {
    if a == b {
        return SmtResult::Proved;
    }
    let (lhs, rhs) = if a <= b {
        (a.clone(), b.clone())
    } else {
        (b.clone(), a.clone())
    };
    let key = (
        lhs,
        rhs,
        canonical_linear_guards_key(guards),
        canonical_idx_guards_key(extra_guards),
    );
    if let Some(cached) = cache.idx_equiv.get(&key) {
        return cached.clone();
    }
    let res = check_idx_equiv_qf_lia(
        a,
        b,
        guards,
        extra_guards,
        var_table,
        solver_mode,
        timeout_ms,
    );
    cache.idx_equiv.insert(key, res.clone());
    res
}

/// Checks whether two [`IdxExpr`] coordinates are universally equal under `guards`, `extra_guards`,
/// and `var_table` axioms in pure `QF_LIA` (`Z3 ∧ CVC5`).
pub fn check_idx_equiv_qf_lia(
    a: &IdxExpr,
    b: &IdxExpr,
    guards: &[LinearCmp],
    extra_guards: &[IdxGuard],
    var_table: &VarTable,
    solver_mode: SolverMode,
    timeout_ms: u64,
) -> SmtResult {
    if a == b {
        return SmtResult::Proved;
    }
    let mut emitter = LiaEmitter::new(var_table);
    let mut extra_smts = Vec::with_capacity(extra_guards.len());
    for g in extra_guards {
        match emitter.fmt_guard(g) {
            Ok(s) => extra_smts.push(s),
            Err(reason) => return SmtResult::Unknown { reason },
        }
    }
    let (a_smt, b_smt) = match (emitter.fmt_idx(a), emitter.fmt_idx(b)) {
        (Ok(sa), Ok(sb)) => (sa, sb),
        (Err(reason), _) | (_, Err(reason)) => return SmtResult::Unknown { reason },
    };
    let preamble = emitter.build_preamble(guards, &extra_smts);
    let neg = format!("(assert (not (= {a_smt} {b_smt})))\n");
    check_checked_smt2_with_witness(
        &preamble,
        &neg,
        var_table,
        solver_mode,
        timeout_ms.min(EQUIV_SMT_TIMEOUT_CAP_MS),
    )
}

/// Tests whether conjunction `target` is universally implied (`Some(true)`), universally refuted
/// (`Some(false)`), or contingent (`None`) under `guards` + `extra_guards` in `QF_LIA`,
/// memoized in `cache`.
#[allow(clippy::too_many_arguments)]
pub fn check_guard_implied_qf_lia_cached(
    target: &[IdxGuard],
    guards: &[LinearCmp],
    extra_guards: &[IdxGuard],
    var_table: &VarTable,
    solver_mode: SolverMode,
    timeout_ms: u64,
    cache: &mut LiaEquivCache,
) -> Option<bool> {
    if target.is_empty() {
        return Some(true);
    }
    let key = (
        canonical_idx_guards_key(target),
        canonical_linear_guards_key(guards),
        canonical_idx_guards_key(extra_guards),
    );
    if let Some(&cached) = cache.guard_implied.get(&key) {
        return cached;
    }
    let res = check_guard_implied_qf_lia(
        target,
        guards,
        extra_guards,
        var_table,
        solver_mode,
        timeout_ms,
    );
    cache.guard_implied.insert(key, res);
    res
}

/// Tests whether conjunction `target` is universally implied (`Some(true)`), universally refuted
/// (`Some(false)`), or contingent (`None`) under `guards` + `extra_guards` in `QF_LIA`.
pub fn check_guard_implied_qf_lia(
    target: &[IdxGuard],
    guards: &[LinearCmp],
    extra_guards: &[IdxGuard],
    var_table: &VarTable,
    solver_mode: SolverMode,
    timeout_ms: u64,
) -> Option<bool> {
    if target.is_empty() {
        return Some(true);
    }
    let mut emitter = LiaEmitter::new(var_table);
    let mut extra_smts = Vec::with_capacity(extra_guards.len());
    for g in extra_guards {
        extra_smts.push(emitter.fmt_guard(g).ok()?);
    }
    let target_smt = emitter.fmt_guard_conj(target).ok()?;
    let preamble = emitter.build_preamble(guards, &extra_smts);
    let eff_t = timeout_ms.min(EQUIV_SMT_TIMEOUT_CAP_MS);

    // Check if `target` is always true (`not target` is UNSAT).
    let neg_true = format!("(assert (not {target_smt}))\n");
    if check_checked_smt2_with_witness(&preamble, &neg_true, var_table, solver_mode, eff_t)
        == SmtResult::Proved
    {
        return Some(true);
    }
    // Check if `target` is always false (`target` is UNSAT).
    let neg_false = format!("(assert {target_smt})\n");
    if check_checked_smt2_with_witness(&preamble, &neg_false, var_table, solver_mode, eff_t)
        == SmtResult::Proved
    {
        return Some(false);
    }
    None
}

/// Checks whether two guard conjunctions `g1` and `g2` are logically equivalent under `guards`
/// and `extra_guards` in pure `QF_LIA`, memoized in `cache`.
#[allow(clippy::too_many_arguments)]
pub fn check_guards_equiv_qf_lia_cached(
    g1: &[IdxGuard],
    g2: &[IdxGuard],
    guards: &[LinearCmp],
    extra_guards: &[IdxGuard],
    var_table: &VarTable,
    solver_mode: SolverMode,
    timeout_ms: u64,
    cache: &mut LiaEquivCache,
) -> SmtResult {
    if g1 == g2 {
        return SmtResult::Proved;
    }
    let k1 = canonical_idx_guards_key(g1);
    let k2 = canonical_idx_guards_key(g2);
    let (lhs, rhs) = if k1 <= k2 { (k1, k2) } else { (k2, k1) };
    let key = (
        lhs,
        rhs,
        canonical_linear_guards_key(guards),
        canonical_idx_guards_key(extra_guards),
    );
    if let Some(cached) = cache.guards_equiv.get(&key) {
        return cached.clone();
    }
    let res = check_guards_equiv_qf_lia(
        g1,
        g2,
        guards,
        extra_guards,
        var_table,
        solver_mode,
        timeout_ms,
    );
    cache.guards_equiv.insert(key, res.clone());
    res
}

/// Checks whether two guard conjunctions `g1` and `g2` are logically equivalent under `guards`
/// and `extra_guards` in pure `QF_LIA`.
pub fn check_guards_equiv_qf_lia(
    g1: &[IdxGuard],
    g2: &[IdxGuard],
    guards: &[LinearCmp],
    extra_guards: &[IdxGuard],
    var_table: &VarTable,
    solver_mode: SolverMode,
    timeout_ms: u64,
) -> SmtResult {
    if g1 == g2 {
        return SmtResult::Proved;
    }
    let mut emitter = LiaEmitter::new(var_table);
    let mut extra_smts = Vec::with_capacity(extra_guards.len());
    for g in extra_guards {
        match emitter.fmt_guard(g) {
            Ok(s) => extra_smts.push(s),
            Err(reason) => return SmtResult::Unknown { reason },
        }
    }
    let (s1, s2) = match (emitter.fmt_guard_conj(g1), emitter.fmt_guard_conj(g2)) {
        (Ok(a), Ok(b)) => (a, b),
        (Err(reason), _) | (_, Err(reason)) => return SmtResult::Unknown { reason },
    };
    let preamble = emitter.build_preamble(guards, &extra_smts);
    let neg = format!("(assert (not (= {s1} {s2})))\n");
    check_checked_smt2_with_witness(
        &preamble,
        &neg,
        var_table,
        solver_mode,
        timeout_ms.min(EQUIV_SMT_TIMEOUT_CAP_MS),
    )
}

// ============================================================================
// Part B: Stage-1 Purification (`TensorExpr` -> `Int`-Free `RealExpr`)
// ============================================================================

#[derive(Clone, Debug, PartialEq, Eq)]
enum RealExpr {
    Const(ScalarConst),
    Atom(u32),
    Param(String),
    Unary(UnaryMathOp, Box<RealExpr>),
    Binary(BinaryMathOp, Box<RealExpr>, Box<RealExpr>),
    Ite {
        cond_id: u32,
        negated: bool,
        then_val: Box<RealExpr>,
        else_val: Box<RealExpr>,
    },
}

struct BinderRep {
    kind: ExprReduceKind,
    bound_id: u32,
    lo: IdxExpr,
    hi: IdxExpr,
    step: i64,
    body: TensorExpr,
    atom_id: u32,
}

struct DequantRep {
    format: BlockQuantFormat,
    codes_buf: String,
    code_coords: Vec<IdxExpr>,
    scales_buf: String,
    scale_coords: Vec<IdxExpr>,
    tensor_scale: Option<RealExpr>,
    atom_id: u32,
}

struct TopKRep {
    output: TopKOutputKind,
    largest: bool,
    tie_break: TopKTieBreak,
    bound_id: u32,
    lo: IdxExpr,
    hi: IdxExpr,
    rank: IdxExpr,
    body: TensorExpr,
    atom_id: u32,
}

struct QuantScaleRep {
    format: BlockQuantFormat,
    amax: RealExpr,
    tensor_scale: Option<RealExpr>,
    atom_id: u32,
}

struct QuantCodeRep {
    format: BlockQuantFormat,
    input: RealExpr,
    scale: RealExpr,
    tensor_scale: Option<RealExpr>,
    atom_id: u32,
}

struct PurifyCtx<'a> {
    guards: &'a [LinearCmp],
    var_table: &'a VarTable,
    solver_mode: SolverMode,
    timeout_ms: u64,
    next_atom_id: u32,
    next_cond_id: u32,
    load_classes: LoadClassMap,
    dequant_reps: Vec<DequantRep>,
    binder_reps: Vec<BinderRep>,
    topk_reps: Vec<TopKRep>,
    quant_scale_reps: Vec<QuantScaleRep>,
    quant_code_reps: Vec<QuantCodeRep>,
    ite_conds: Vec<(Vec<IdxGuard>, u32)>,
    non_neg_atoms: BTreeSet<u32>,
    depth: usize,
    cache: &'a mut LiaEquivCache,
}

impl<'a> PurifyCtx<'a> {
    fn new(
        guards: &'a [LinearCmp],
        var_table: &'a VarTable,
        solver_mode: SolverMode,
        timeout_ms: u64,
        depth: usize,
        cache: &'a mut LiaEquivCache,
    ) -> Self {
        Self {
            guards,
            var_table,
            solver_mode,
            timeout_ms,
            next_atom_id: 0,
            next_cond_id: 0,
            load_classes: BTreeMap::new(),
            dequant_reps: Vec::new(),
            binder_reps: Vec::new(),
            topk_reps: Vec::new(),
            quant_scale_reps: Vec::new(),
            quant_code_reps: Vec::new(),
            ite_conds: Vec::new(),
            non_neg_atoms: BTreeSet::new(),
            depth,
            cache,
        }
    }

    fn fresh_atom(&mut self) -> u32 {
        let id = self.next_atom_id;
        self.next_atom_id += 1;
        id
    }

    fn fresh_cond(&mut self) -> u32 {
        let id = self.next_cond_id;
        self.next_cond_id += 1;
        id
    }

    fn coords_equiv(&mut self, c1: &[IdxExpr], c2: &[IdxExpr], extra: &[IdxGuard]) -> bool {
        if c1.len() != c2.len() {
            return false;
        }
        c1.iter().zip(c2.iter()).all(|(a, b)| {
            a == b
                || check_idx_equiv_qf_lia_cached(
                    a,
                    b,
                    self.guards,
                    extra,
                    self.var_table,
                    self.solver_mode,
                    self.timeout_ms,
                    self.cache,
                ) == SmtResult::Proved
        })
    }

    fn purify(&mut self, expr: &TensorExpr, extra: &[IdxGuard]) -> Result<RealExpr, String> {
        match expr {
            TensorExpr::Opaque(msg) => Err(format!("opaque expression: {msg}")),
            TensorExpr::Const(c) => {
                if !c.is_finite_f32() {
                    return Err(
                        "non-finite floating-point constant cannot be encoded in Real".to_string(),
                    );
                }
                Ok(RealExpr::Const(c.canonicalize_algebraic()))
            }
            TensorExpr::ScalarParam(name) => Ok(RealExpr::Param(name.clone())),
            TensorExpr::Load { buf, coords } => {
                let key = (buf.clone(), coords.len());
                if let Some(reps) = self.load_classes.get(&key).cloned() {
                    for (rep_coords, atom_id) in &reps {
                        if self.coords_equiv(coords, rep_coords, extra) {
                            return Ok(RealExpr::Atom(*atom_id));
                        }
                    }
                }
                let id = self.fresh_atom();
                self.load_classes
                    .entry(key)
                    .or_default()
                    .push((coords.clone(), id));
                Ok(RealExpr::Atom(id))
            }
            TensorExpr::Unary { op, arg } => {
                let a = self.purify(arg, extra)?;
                match op {
                    UnaryMathOp::RoundTo(_) => Ok(a),
                    other => Ok(RealExpr::Unary(*other, Box::new(a))),
                }
            }
            TensorExpr::Binary { op, lhs, rhs } => {
                let l = self.purify(lhs, extra)?;
                let r = self.purify(rhs, extra)?;
                Ok(RealExpr::Binary(*op, Box::new(l), Box::new(r)))
            }
            TensorExpr::Fma { a, b, c } => {
                let ea = self.purify(a, extra)?;
                let eb = self.purify(b, extra)?;
                let ec = self.purify(c, extra)?;
                Ok(RealExpr::Binary(
                    BinaryMathOp::Add,
                    Box::new(RealExpr::Binary(
                        BinaryMathOp::Mul,
                        Box::new(ea),
                        Box::new(eb),
                    )),
                    Box::new(ec),
                ))
            }
            TensorExpr::Ite {
                cond,
                then_val,
                else_val,
            } => {
                if let Some(val) = check_guard_implied_qf_lia_cached(
                    cond,
                    self.guards,
                    extra,
                    self.var_table,
                    self.solver_mode,
                    self.timeout_ms,
                    self.cache,
                ) {
                    return if val {
                        self.purify(then_val, extra)
                    } else {
                        self.purify(else_val, extra)
                    };
                }

                // Reuse an existing condition symbol if `QF_LIA`-equivalent or exact negation.
                let mut matched_cond: Option<(u32, bool)> = None;
                for (rep_cond, cid) in &self.ite_conds {
                    if check_guards_equiv_qf_lia_cached(
                        cond,
                        rep_cond,
                        self.guards,
                        extra,
                        self.var_table,
                        self.solver_mode,
                        self.timeout_ms,
                        self.cache,
                    ) == SmtResult::Proved
                    {
                        matched_cond = Some((*cid, false));
                        break;
                    }
                    if cond.len() == 1
                        && rep_cond.len() == 1
                        && check_guards_equiv_qf_lia_cached(
                            &[cond[0].negated()],
                            rep_cond,
                            self.guards,
                            extra,
                            self.var_table,
                            self.solver_mode,
                            self.timeout_ms,
                            self.cache,
                        ) == SmtResult::Proved
                    {
                        matched_cond = Some((*cid, true));
                        break;
                    }
                }
                let (cond_id, negated) = match matched_cond {
                    Some(pair) => pair,
                    None => {
                        let cid = self.fresh_cond();
                        self.ite_conds.push((cond.clone(), cid));
                        (cid, false)
                    }
                };

                let mut then_extra = extra.to_vec();
                then_extra.extend(cond.iter().cloned());
                let t = self.purify(then_val, &then_extra)?;

                let mut else_extra = extra.to_vec();
                if cond.len() == 1 {
                    else_extra.push(cond[0].negated());
                }
                let e = self.purify(else_val, &else_extra)?;

                Ok(RealExpr::Ite {
                    cond_id,
                    negated,
                    then_val: Box::new(t),
                    else_val: Box::new(e),
                })
            }
            TensorExpr::Reduce {
                kind,
                bound_id,
                lo,
                hi,
                step,
                body,
            } => {
                // Empty `Sum` range (`hi <= lo`) folds to 0.
                if *kind == ExprReduceKind::Sum
                    && *step > 0
                    && check_guard_implied_qf_lia_cached(
                        &[IdxGuard::new(hi.clone(), CmpOp::Le, lo.clone())],
                        self.guards,
                        extra,
                        self.var_table,
                        self.solver_mode,
                        self.timeout_ms,
                        self.cache,
                    ) == Some(true)
                {
                    return Ok(RealExpr::Const(ScalarConst::from_int(0)));
                }
                self.purify_binder(*kind, *bound_id, lo, hi, *step, body, extra)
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
            } => self.purify_topk(
                *output, *largest, *tie_break, *bound_id, lo, hi, rank, body, extra,
            ),
            TensorExpr::DequantElem {
                format,
                codes_buf,
                code_coords,
                scales_buf,
                scale_coords,
                tensor_scale,
            } => {
                let ts_p = match tensor_scale {
                    Some(ts) => Some(self.purify(ts, extra)?),
                    None => None,
                };
                for idx in 0..self.dequant_reps.len() {
                    if self.dequant_reps[idx].format == *format
                        && self.dequant_reps[idx].codes_buf == *codes_buf
                        && self.dequant_reps[idx].scales_buf == *scales_buf
                        && self.dequant_reps[idx].tensor_scale == ts_p
                    {
                        let rep_cc = self.dequant_reps[idx].code_coords.clone();
                        let rep_sc = self.dequant_reps[idx].scale_coords.clone();
                        let atom_id = self.dequant_reps[idx].atom_id;
                        if self.coords_equiv(code_coords, &rep_cc, extra)
                            && self.coords_equiv(scale_coords, &rep_sc, extra)
                        {
                            return Ok(RealExpr::Atom(atom_id));
                        }
                    }
                }
                let id = self.fresh_atom();
                self.dequant_reps.push(DequantRep {
                    format: *format,
                    codes_buf: codes_buf.clone(),
                    code_coords: code_coords.clone(),
                    scales_buf: scales_buf.clone(),
                    scale_coords: scale_coords.clone(),
                    tensor_scale: ts_p,
                    atom_id: id,
                });
                Ok(RealExpr::Atom(id))
            }
            TensorExpr::QuantizeScale {
                format,
                amax,
                tensor_scale,
            } => {
                let amax_p = self.purify(amax, extra)?;
                let ts_p = match tensor_scale {
                    Some(ts) => Some(self.purify(ts, extra)?),
                    None => None,
                };
                for rep in &self.quant_scale_reps {
                    if rep.format == *format && rep.amax == amax_p && rep.tensor_scale == ts_p {
                        return Ok(RealExpr::Atom(rep.atom_id));
                    }
                }
                let id = self.fresh_atom();
                self.non_neg_atoms.insert(id);
                self.quant_scale_reps.push(QuantScaleRep {
                    format: *format,
                    amax: amax_p,
                    tensor_scale: ts_p,
                    atom_id: id,
                });
                Ok(RealExpr::Atom(id))
            }
            TensorExpr::QuantizeCode {
                format,
                input,
                scale,
                tensor_scale,
            } => {
                let inp_p = self.purify(input, extra)?;
                let sc_p = self.purify(scale, extra)?;
                let ts_p = match tensor_scale {
                    Some(ts) => Some(self.purify(ts, extra)?),
                    None => None,
                };
                for rep in &self.quant_code_reps {
                    if rep.format == *format
                        && rep.input == inp_p
                        && rep.scale == sc_p
                        && rep.tensor_scale == ts_p
                    {
                        return Ok(RealExpr::Atom(rep.atom_id));
                    }
                }
                let id = self.fresh_atom();
                self.quant_code_reps.push(QuantCodeRep {
                    format: *format,
                    input: inp_p,
                    scale: sc_p,
                    tensor_scale: ts_p,
                    atom_id: id,
                });
                Ok(RealExpr::Atom(id))
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn purify_binder(
        &mut self,
        kind: ExprReduceKind,
        bound_id: u32,
        lo: &IdxExpr,
        hi: &IdxExpr,
        step: i64,
        body: &TensorExpr,
        extra: &[IdxGuard],
    ) -> Result<RealExpr, String> {
        for idx in 0..self.binder_reps.len() {
            if self.binder_reps[idx].kind != kind
                || self.binder_reps[idx].step != step
                || self.binder_reps[idx].bound_id != bound_id
            {
                continue;
            }
            let rep_lo = self.binder_reps[idx].lo.clone();
            let rep_hi = self.binder_reps[idx].hi.clone();
            let rep_atom_id = self.binder_reps[idx].atom_id;
            if !self.coords_equiv(
                std::slice::from_ref(lo),
                std::slice::from_ref(&rep_lo),
                extra,
            ) || !self.coords_equiv(
                std::slice::from_ref(hi),
                std::slice::from_ref(&rep_hi),
                extra,
            ) {
                continue;
            }
            if self.binder_reps[idx].body == *body {
                return Ok(RealExpr::Atom(rep_atom_id));
            }
            if self.depth < MAX_BINDER_PURIFY_DEPTH {
                let rep_body = self.binder_reps[idx].body.clone();
                let mut body_extra = extra.to_vec();
                body_extra.push(IdxGuard::new(
                    IdxExpr::bound(bound_id),
                    CmpOp::Ge,
                    lo.clone(),
                ));
                body_extra.push(IdxGuard::new(
                    IdxExpr::bound(bound_id),
                    CmpOp::Lt,
                    hi.clone(),
                ));
                let sub_verdict = check_equiv_smt_inner(
                    body,
                    &rep_body,
                    self.guards,
                    &body_extra,
                    self.var_table,
                    self.solver_mode,
                    self.timeout_ms,
                    self.depth + 1,
                    self.cache,
                );
                if matches!(sub_verdict, EquivVerdict::Proved { .. }) {
                    return Ok(RealExpr::Atom(rep_atom_id));
                }
            }
        }
        let id = self.fresh_atom();
        if is_manifestly_nonneg_binder(kind, body) {
            self.non_neg_atoms.insert(id);
        }
        self.binder_reps.push(BinderRep {
            kind,
            bound_id,
            lo: lo.clone(),
            hi: hi.clone(),
            step,
            body: body.clone(),
            atom_id: id,
        });
        Ok(RealExpr::Atom(id))
    }

    #[allow(clippy::too_many_arguments)]
    fn purify_topk(
        &mut self,
        output: TopKOutputKind,
        largest: bool,
        tie_break: TopKTieBreak,
        bound_id: u32,
        lo: &IdxExpr,
        hi: &IdxExpr,
        rank: &IdxExpr,
        body: &TensorExpr,
        extra: &[IdxGuard],
    ) -> Result<RealExpr, String> {
        let eff_tie = if output == TopKOutputKind::Value {
            TopKTieBreak::LowerIndex
        } else {
            tie_break
        };
        for idx in 0..self.topk_reps.len() {
            if self.topk_reps[idx].output != output
                || self.topk_reps[idx].largest != largest
                || self.topk_reps[idx].tie_break != eff_tie
                || self.topk_reps[idx].bound_id != bound_id
            {
                continue;
            }
            let rep_lo = self.topk_reps[idx].lo.clone();
            let rep_hi = self.topk_reps[idx].hi.clone();
            let rep_rank = self.topk_reps[idx].rank.clone();
            let rep_atom_id = self.topk_reps[idx].atom_id;
            if !self.coords_equiv(
                std::slice::from_ref(lo),
                std::slice::from_ref(&rep_lo),
                extra,
            ) || !self.coords_equiv(
                std::slice::from_ref(hi),
                std::slice::from_ref(&rep_hi),
                extra,
            ) || !self.coords_equiv(
                std::slice::from_ref(rank),
                std::slice::from_ref(&rep_rank),
                extra,
            ) {
                continue;
            }
            if self.topk_reps[idx].body == *body {
                return Ok(RealExpr::Atom(rep_atom_id));
            }
            if self.depth < MAX_BINDER_PURIFY_DEPTH {
                let rep_body = self.topk_reps[idx].body.clone();
                let mut body_extra = extra.to_vec();
                body_extra.push(IdxGuard::new(
                    IdxExpr::bound(bound_id),
                    CmpOp::Ge,
                    lo.clone(),
                ));
                body_extra.push(IdxGuard::new(
                    IdxExpr::bound(bound_id),
                    CmpOp::Lt,
                    hi.clone(),
                ));
                let sub_verdict = check_equiv_smt_inner(
                    body,
                    &rep_body,
                    self.guards,
                    &body_extra,
                    self.var_table,
                    self.solver_mode,
                    self.timeout_ms,
                    self.depth + 1,
                    self.cache,
                );
                if matches!(sub_verdict, EquivVerdict::Proved { .. }) {
                    return Ok(RealExpr::Atom(rep_atom_id));
                }
            }
        }
        let id = self.fresh_atom();
        if (output == TopKOutputKind::Value && is_manifestly_nonneg_expr(body))
            || (output == TopKOutputKind::Index && lo.as_const().is_some_and(|c| c >= 0))
        {
            self.non_neg_atoms.insert(id);
        }
        self.topk_reps.push(TopKRep {
            output,
            largest,
            tie_break: eff_tie,
            bound_id,
            lo: lo.clone(),
            hi: hi.clone(),
            rank: rank.clone(),
            body: body.clone(),
            atom_id: id,
        });
        Ok(RealExpr::Atom(id))
    }
}

fn is_manifestly_nonneg_binder(kind: ExprReduceKind, body: &TensorExpr) -> bool {
    match kind {
        ExprReduceKind::Sum | ExprReduceKind::Max => is_manifestly_nonneg_expr(body),
        ExprReduceKind::Min | ExprReduceKind::ArgMax => false,
    }
}

fn is_manifestly_nonneg_expr(e: &TensorExpr) -> bool {
    match e {
        TensorExpr::Unary {
            op:
                UnaryMathOp::Abs
                | UnaryMathOp::Exp
                | UnaryMathOp::Exp2
                | UnaryMathOp::Sqrt
                | UnaryMathOp::Rsqrt,
            ..
        } => true,
        TensorExpr::Binary {
            op: BinaryMathOp::Mul,
            lhs,
            rhs,
        } => lhs == rhs || (is_manifestly_nonneg_expr(lhs) && is_manifestly_nonneg_expr(rhs)),
        TensorExpr::Binary {
            op: BinaryMathOp::Add,
            lhs,
            rhs,
        } => is_manifestly_nonneg_expr(lhs) && is_manifestly_nonneg_expr(rhs),
        TensorExpr::Const(c) => c.is_finite_f32() && c.to_f64() >= 0.0,
        _ => false,
    }
}

// ============================================================================
// Part C: Stage-2 Pure `Int`-Free `QF_UFNRA` Emitter & Dual-SMT Runner
// ============================================================================

#[derive(Default)]
struct UfnraEmitter {
    atoms: BTreeSet<u32>,
    params: BTreeMap<String, String>,
    ite_conds: BTreeSet<u32>,
    used_ufs: BTreeSet<&'static str>,
    uses_log2e: bool,
    uses_ln2: bool,
    exp_args: BTreeSet<String>,
    exp2_args: BTreeSet<String>,
    log_args: BTreeSet<String>,
    log2_args: BTreeSet<String>,
    sqrt_args: BTreeSet<String>,
    rsqrt_args: BTreeSet<String>,
    tanh_args: BTreeSet<String>,
    sigmoid_args: BTreeSet<String>,
    silu_args: BTreeSet<String>,
    sin_args: BTreeSet<String>,
    cos_args: BTreeSet<String>,
    divisors: BTreeSet<String>,
}

impl UfnraEmitter {
    fn sanitize_param(&mut self, name: &str) -> String {
        if let Some(sym) = self.params.get(name) {
            return sym.clone();
        }
        let idx = self.params.len();
        let sym = format!("r_param_{idx}");
        self.params.insert(name.to_string(), sym.clone());
        sym
    }

    fn emit_real_const(&mut self, sc: &ScalarConst) -> Result<String, String> {
        if !sc.is_finite_f32() {
            return Err("non-finite constant in QF_UFNRA".to_string());
        }
        match &sc.exact {
            ExactAlg::Dyadic { num, shift } => Ok(fmt_dyadic_real(*num, *shift)),
            ExactAlg::Rational { num, den } => {
                if *den <= 0 {
                    return Err("non-positive denominator in Rational".to_string());
                }
                Ok(format!(
                    "(/ {} {})",
                    fmt_i128_real(*num),
                    fmt_i128_real(*den)
                ))
            }
            ExactAlg::InvSqrt(n) => {
                self.used_ufs.insert("uf_rsqrt");
                let arg = format!("{n}.0");
                self.rsqrt_args.insert(arg.clone());
                Ok(format!("(uf_rsqrt {arg})"))
            }
            ExactAlg::Log2E => {
                self.uses_log2e = true;
                Ok("c_log2e".to_string())
            }
            ExactAlg::Ln2 => {
                self.uses_ln2 = true;
                Ok("c_ln2".to_string())
            }
        }
    }

    fn emit_expr(&mut self, expr: &RealExpr) -> Result<String, String> {
        match expr {
            RealExpr::Const(c) => self.emit_real_const(c),
            RealExpr::Atom(id) => {
                self.atoms.insert(*id);
                Ok(format!("r_atom_{id}"))
            }
            RealExpr::Param(name) => Ok(self.sanitize_param(name)),
            RealExpr::Unary(op, arg) => {
                let a = self.emit_expr(arg)?;
                match op {
                    UnaryMathOp::Neg => Ok(format!("(- {a})")),
                    UnaryMathOp::Abs => Ok(format!("(ite (>= {a} 0.0) {a} (- {a}))")),
                    UnaryMathOp::RoundTo(_) => Ok(a),
                    UnaryMathOp::Exp => {
                        self.used_ufs.insert("uf_exp");
                        self.exp_args.insert(a.clone());
                        Ok(format!("(uf_exp {a})"))
                    }
                    UnaryMathOp::Exp2 => {
                        self.used_ufs.insert("uf_exp2");
                        self.exp2_args.insert(a.clone());
                        Ok(format!("(uf_exp2 {a})"))
                    }
                    UnaryMathOp::Log => {
                        self.used_ufs.insert("uf_log");
                        self.log_args.insert(a.clone());
                        Ok(format!("(uf_log {a})"))
                    }
                    UnaryMathOp::Log2 => {
                        self.used_ufs.insert("uf_log2");
                        self.log2_args.insert(a.clone());
                        Ok(format!("(uf_log2 {a})"))
                    }
                    UnaryMathOp::Sqrt => {
                        self.used_ufs.insert("uf_sqrt");
                        self.sqrt_args.insert(a.clone());
                        Ok(format!("(uf_sqrt {a})"))
                    }
                    UnaryMathOp::Rsqrt => {
                        self.used_ufs.insert("uf_rsqrt");
                        self.rsqrt_args.insert(a.clone());
                        Ok(format!("(uf_rsqrt {a})"))
                    }
                    UnaryMathOp::Tanh => {
                        self.used_ufs.insert("uf_tanh");
                        self.tanh_args.insert(a.clone());
                        Ok(format!("(uf_tanh {a})"))
                    }
                    UnaryMathOp::Sigmoid => {
                        self.used_ufs.insert("uf_sigmoid");
                        self.used_ufs.insert("uf_exp");
                        self.sigmoid_args.insert(a.clone());
                        Ok(format!("(uf_sigmoid {a})"))
                    }
                    UnaryMathOp::Silu => {
                        self.used_ufs.insert("uf_silu");
                        self.used_ufs.insert("uf_exp");
                        self.silu_args.insert(a.clone());
                        Ok(format!("(uf_silu {a})"))
                    }
                    UnaryMathOp::Gelu => {
                        self.used_ufs.insert("uf_gelu");
                        Ok(format!("(uf_gelu {a})"))
                    }
                    UnaryMathOp::Sin => {
                        self.used_ufs.insert("uf_sin");
                        self.sin_args.insert(a.clone());
                        Ok(format!("(uf_sin {a})"))
                    }
                    UnaryMathOp::Cos => {
                        self.used_ufs.insert("uf_cos");
                        self.cos_args.insert(a.clone());
                        Ok(format!("(uf_cos {a})"))
                    }
                }
            }
            RealExpr::Binary(op, lhs, rhs) => {
                let l = self.emit_expr(lhs)?;
                let r = self.emit_expr(rhs)?;
                match op {
                    BinaryMathOp::Add => Ok(format!("(+ {l} {r})")),
                    BinaryMathOp::Sub => Ok(format!("(- {l} {r})")),
                    BinaryMathOp::Mul => Ok(format!("(* {l} {r})")),
                    BinaryMathOp::Div => {
                        let is_const_zero =
                            matches!(rhs.as_ref(), RealExpr::Const(c) if c.is_zero());
                        if !is_const_zero {
                            self.divisors.insert(r.clone());
                        }
                        Ok(format!("(/ {l} {r})"))
                    }
                    BinaryMathOp::Max => Ok(format!("(ite (>= {l} {r}) {l} {r})")),
                    BinaryMathOp::Min => Ok(format!("(ite (<= {l} {r}) {l} {r})")),
                    BinaryMathOp::CmpEq => Ok(format!("(ite (= {l} {r}) 1.0 0.0)")),
                    BinaryMathOp::CmpLt => Ok(format!("(ite (< {l} {r}) 1.0 0.0)")),
                    BinaryMathOp::CmpLe => Ok(format!("(ite (<= {l} {r}) 1.0 0.0)")),
                    BinaryMathOp::FloorDiv => {
                        self.used_ufs.insert("uf_floor_div");
                        Ok(format!("(uf_floor_div {l} {r})"))
                    }
                    BinaryMathOp::Mod => {
                        self.used_ufs.insert("uf_mod");
                        Ok(format!("(uf_mod {l} {r})"))
                    }
                }
            }
            RealExpr::Ite {
                cond_id,
                negated,
                then_val,
                else_val,
            } => {
                self.ite_conds.insert(*cond_id);
                let t = self.emit_expr(then_val)?;
                let e = self.emit_expr(else_val)?;
                if *negated {
                    Ok(format!("(ite (not ite_cond_{cond_id}) {t} {e})"))
                } else {
                    Ok(format!("(ite ite_cond_{cond_id} {t} {e})"))
                }
            }
        }
    }

    fn build_preamble(&self, non_neg_atoms: &BTreeSet<u32>) -> String {
        let mut out = String::new();
        out.push_str("(set-logic QF_UFNRA)\n");

        let need_ln2_bridge = self.used_ufs.contains("uf_exp") && self.used_ufs.contains("uf_exp2");
        let need_log2e = self.uses_log2e || need_ln2_bridge;
        let need_ln2 = self.uses_ln2 || need_ln2_bridge;

        for &uf in &self.used_ufs {
            if matches!(uf, "uf_floor_div" | "uf_mod") {
                let _ = writeln!(out, "(declare-fun {uf} (Real Real) Real)");
            } else {
                let _ = writeln!(out, "(declare-fun {uf} (Real) Real)");
            }
        }
        for &cid in &self.ite_conds {
            let _ = writeln!(out, "(declare-const ite_cond_{cid} Bool)");
        }
        for &aid in &self.atoms {
            let _ = writeln!(out, "(declare-const r_atom_{aid} Real)");
        }
        for sym in self.params.values() {
            let _ = writeln!(out, "(declare-const {sym} Real)");
        }
        if need_log2e {
            out.push_str("(declare-const c_log2e Real)\n(assert (> c_log2e 0.0))\n");
        }
        if need_ln2 {
            out.push_str("(declare-const c_ln2 Real)\n(assert (> c_ln2 0.0))\n");
        }
        if need_log2e && need_ln2 {
            out.push_str("(assert (= (* c_log2e c_ln2) 1.0))\n");
        }

        for &aid in non_neg_atoms {
            if self.atoms.contains(&aid) {
                let _ = writeln!(out, "(assert (>= r_atom_{aid} 0.0))");
            }
        }
        for d in &self.divisors {
            let _ = writeln!(out, "(assert (not (= {d} 0.0)))");
        }

        // Sound ground UF axioms instantiated solely on observed ground terms.
        if self.used_ufs.contains("uf_exp") {
            out.push_str("(assert (= (uf_exp 0.0) 1.0))\n");
            for t in &self.exp_args {
                let _ = writeln!(out, "(assert (> (uf_exp {t}) 0.0))");
                let _ = writeln!(out, "(assert (= (* (uf_exp {t}) (uf_exp (- {t}))) 1.0))");
            }
            let exp_vec: Vec<&String> = self.exp_args.iter().take(MAX_EXP_PAIR_TERMS).collect();
            for (i, a) in exp_vec.iter().enumerate() {
                for b in exp_vec.iter().skip(i) {
                    let sum_s = format!("(+ {a} {b})");
                    if self.exp_args.contains(&sum_s) {
                        let _ = writeln!(
                            out,
                            "(assert (= (* (uf_exp {a}) (uf_exp {b})) (uf_exp {sum_s})))"
                        );
                    }
                    let diff_ab = format!("(- {a} {b})");
                    if self.exp_args.contains(&diff_ab) {
                        let _ = writeln!(
                            out,
                            "(assert (= (* (uf_exp {diff_ab}) (uf_exp {b})) (uf_exp {a})))"
                        );
                    }
                    let diff_ba = format!("(- {b} {a})");
                    if self.exp_args.contains(&diff_ba) {
                        let _ = writeln!(
                            out,
                            "(assert (= (* (uf_exp {diff_ba}) (uf_exp {a})) (uf_exp {b})))"
                        );
                    }
                }
            }
        }

        if self.used_ufs.contains("uf_exp2") {
            out.push_str("(assert (= (uf_exp2 0.0) 1.0))\n");
            for t in &self.exp2_args {
                let _ = writeln!(out, "(assert (> (uf_exp2 {t}) 0.0))");
                let _ = writeln!(out, "(assert (= (* (uf_exp2 {t}) (uf_exp2 (- {t}))) 1.0))");
                if need_ln2_bridge {
                    let _ = writeln!(out, "(assert (= (uf_exp2 {t}) (uf_exp (* {t} c_ln2))))");
                }
            }
            let exp2_vec: Vec<&String> = self.exp2_args.iter().take(MAX_EXP_PAIR_TERMS).collect();
            for (i, a) in exp2_vec.iter().enumerate() {
                for b in exp2_vec.iter().skip(i) {
                    let sum_s = format!("(+ {a} {b})");
                    if self.exp2_args.contains(&sum_s) {
                        let _ = writeln!(
                            out,
                            "(assert (= (* (uf_exp2 {a}) (uf_exp2 {b})) (uf_exp2 {sum_s})))"
                        );
                    }
                    let diff_ab = format!("(- {a} {b})");
                    if self.exp2_args.contains(&diff_ab) {
                        let _ = writeln!(
                            out,
                            "(assert (= (* (uf_exp2 {diff_ab}) (uf_exp2 {b})) (uf_exp2 {a})))"
                        );
                    }
                    let diff_ba = format!("(- {b} {a})");
                    if self.exp2_args.contains(&diff_ba) {
                        let _ = writeln!(
                            out,
                            "(assert (= (* (uf_exp2 {diff_ba}) (uf_exp2 {a})) (uf_exp2 {b})))"
                        );
                    }
                }
            }
        }

        for t in &self.sigmoid_args {
            let _ = writeln!(out, "(assert (> (uf_exp (- {t})) 0.0))");
            let _ = writeln!(
                out,
                "(assert (= (uf_sigmoid {t}) (/ 1.0 (+ 1.0 (uf_exp (- {t}))))))"
            );
        }

        for t in &self.silu_args {
            let _ = writeln!(out, "(assert (> (uf_exp (- {t})) 0.0))");
            let _ = writeln!(
                out,
                "(assert (= (uf_silu {t}) (/ {t} (+ 1.0 (uf_exp (- {t}))))))"
            );
            if self.used_ufs.contains("uf_sigmoid") {
                let _ = writeln!(out, "(assert (= (uf_silu {t}) (* {t} (uf_sigmoid {t}))))");
            }
        }

        for t in &self.rsqrt_args {
            let _ = writeln!(
                out,
                "(assert (=> (> {t} 0.0) (and (> (uf_rsqrt {t}) 0.0) (= (* (uf_rsqrt {t}) (uf_rsqrt {t}) {t}) 1.0))))"
            );
        }

        for t in &self.sqrt_args {
            let _ = writeln!(
                out,
                "(assert (=> (>= {t} 0.0) (and (>= (uf_sqrt {t}) 0.0) (= (* (uf_sqrt {t}) (uf_sqrt {t})) {t}))))"
            );
            if self.rsqrt_args.contains(t) {
                let _ = writeln!(
                    out,
                    "(assert (=> (> {t} 0.0) (= (* (uf_rsqrt {t}) (uf_sqrt {t})) 1.0)))"
                );
            }
        }

        if self.used_ufs.contains("uf_tanh") {
            out.push_str("(assert (= (uf_tanh 0.0) 0.0))\n");
            for t in &self.tanh_args {
                let _ = writeln!(out, "(assert (= (uf_tanh (- {t})) (- (uf_tanh {t}))))");
                let _ = writeln!(out, "(assert (< (- 1.0) (uf_tanh {t})))");
                let _ = writeln!(out, "(assert (< (uf_tanh {t}) 1.0))");
            }
        }

        if self.used_ufs.contains("uf_log") {
            out.push_str("(assert (= (uf_log 1.0) 0.0))\n");
            if self.used_ufs.contains("uf_exp") {
                for t in &self.log_args {
                    let _ = writeln!(
                        out,
                        "(assert (=> (> {t} 0.0) (= (uf_exp (uf_log {t})) {t})))"
                    );
                }
            }
        }

        if self.used_ufs.contains("uf_log2") {
            out.push_str("(assert (= (uf_log2 1.0) 0.0))\n");
            if self.used_ufs.contains("uf_exp2") {
                for t in &self.log2_args {
                    let _ = writeln!(
                        out,
                        "(assert (=> (> {t} 0.0) (= (uf_exp2 (uf_log2 {t})) {t})))"
                    );
                }
            }
        }

        if self.used_ufs.contains("uf_sin") {
            out.push_str("(assert (= (uf_sin 0.0) 0.0))\n");
            for t in &self.sin_args {
                let _ = writeln!(out, "(assert (= (uf_sin (- {t})) (- (uf_sin {t}))))");
                if self.cos_args.contains(t) {
                    let _ = writeln!(
                        out,
                        "(assert (= (+ (* (uf_sin {t}) (uf_sin {t})) (* (uf_cos {t}) (uf_cos {t}))) 1.0))"
                    );
                }
            }
        }

        if self.used_ufs.contains("uf_cos") {
            out.push_str("(assert (= (uf_cos 0.0) 1.0))\n");
            for t in &self.cos_args {
                let _ = writeln!(out, "(assert (= (uf_cos (- {t})) (uf_cos {t})))");
            }
        }

        out
    }
}

fn fmt_i128_real(v: i128) -> String {
    if v < 0 {
        format!("(- {}.0)", v.unsigned_abs())
    } else {
        format!("{v}.0")
    }
}

fn fmt_pow2_real(exp: u32) -> String {
    if exp <= 62 {
        let p = 1u64 << exp;
        format!("{p}.0")
    } else {
        let mut rem = exp;
        let mut factors = Vec::new();
        while rem > 60 {
            factors.push(format!("{}.0", 1u64 << 60));
            rem -= 60;
        }
        if rem > 0 {
            factors.push(format!("{}.0", 1u64 << rem));
        }
        format!("(* {})", factors.join(" "))
    }
}

fn fmt_dyadic_real(num: i128, shift: i32) -> String {
    if num == 0 {
        return "0.0".to_string();
    }
    if shift == 0 {
        return fmt_i128_real(num);
    }
    if shift > 0 {
        let p_str = fmt_pow2_real(shift as u32);
        if num == 1 {
            p_str
        } else if num == -1 {
            format!("(- {p_str})")
        } else {
            format!("(* {} {p_str})", fmt_i128_real(num))
        }
    } else {
        let den_str = fmt_pow2_real(shift.unsigned_abs());
        format!("(/ {} {den_str})", fmt_i128_real(num))
    }
}

/// Runs the two-stage purified `QF_LIA -> QF_UFNRA` dual-SMT equivalence fallback with mandatory
/// preamble vacuity checking and deterministic concrete `f64` witness validation, sharing `cache`.
#[allow(clippy::too_many_arguments)]
pub fn check_equiv_smt_cached(
    actual: &TensorExpr,
    expected: &TensorExpr,
    guards: &[LinearCmp],
    var_table: &VarTable,
    solver_mode: SolverMode,
    timeout_ms: u64,
    cache: &mut LiaEquivCache,
) -> EquivVerdict {
    check_equiv_smt_inner(
        actual,
        expected,
        guards,
        &[],
        var_table,
        solver_mode,
        timeout_ms,
        0,
        cache,
    )
}

/// Runs the two-stage purified `QF_LIA -> QF_UFNRA` dual-SMT equivalence fallback with mandatory
/// preamble vacuity checking and deterministic concrete `f64` witness validation.
#[cfg_attr(not(test), allow(dead_code))]
pub fn check_equiv_smt(
    actual: &TensorExpr,
    expected: &TensorExpr,
    guards: &[LinearCmp],
    var_table: &VarTable,
    solver_mode: SolverMode,
    timeout_ms: u64,
) -> EquivVerdict {
    let mut cache = LiaEquivCache::default();
    check_equiv_smt_cached(
        actual,
        expected,
        guards,
        var_table,
        solver_mode,
        timeout_ms,
        &mut cache,
    )
}

/// Proves universal real inequality `actual <= expected` under path `guards` via purified
/// `QF_LIA -> QF_UFNRA` dual-SMT (`Z3 ∧ CVC5`) with mandatory preamble vacuity checking.
///
/// Used to certify cancellation-free magnitude non-inflation (`M_ptx <= M_spec`) when
/// `ToleranceScale::Magnitude` is active and Tier-1 equality does not already match.
#[allow(clippy::too_many_arguments)]
pub fn check_expr_leq_smt_cached(
    actual: &TensorExpr,
    expected: &TensorExpr,
    guards: &[LinearCmp],
    var_table: &VarTable,
    solver_mode: SolverMode,
    timeout_ms: u64,
    cache: &mut LiaEquivCache,
) -> SmtResult {
    let eff_timeout = timeout_ms.min(EQUIV_SMT_TIMEOUT_CAP_MS);
    let mut pctx = PurifyCtx::new(guards, var_table, solver_mode, eff_timeout, 0, cache);
    let actual_r = match pctx.purify(actual, &[]) {
        Ok(r) => r,
        Err(reason) => return SmtResult::Unknown { reason },
    };
    let expected_r = match pctx.purify(expected, &[]) {
        Ok(r) => r,
        Err(reason) => return SmtResult::Unknown { reason },
    };
    if actual_r == expected_r {
        return SmtResult::Proved;
    }

    let mut emitter = UfnraEmitter::default();
    let actual_smt = match emitter.emit_expr(&actual_r) {
        Ok(s) => s,
        Err(reason) => return SmtResult::Unknown { reason },
    };
    let expected_smt = match emitter.emit_expr(&expected_r) {
        Ok(s) => s,
        Err(reason) => return SmtResult::Unknown { reason },
    };
    let preamble = emitter.build_preamble(&pctx.non_neg_atoms);

    let vacuity_script = format!("{preamble}(check-sat)\n");
    match check_raw_smt2(&vacuity_script, solver_mode, eff_timeout) {
        SmtResult::Refuted { .. } => {}
        SmtResult::Proved => {
            return SmtResult::Unknown {
                reason: "QF_UFNRA preamble vacuity check returned unsat".to_string(),
            };
        }
        other => return other,
    }

    let leq_script = format!("{preamble}(assert (> {actual_smt} {expected_smt}))\n(check-sat)\n");
    check_raw_smt2(&leq_script, solver_mode, eff_timeout)
}

#[allow(clippy::too_many_arguments)]
fn check_equiv_smt_inner(
    actual: &TensorExpr,
    expected: &TensorExpr,
    guards: &[LinearCmp],
    extra_guards: &[IdxGuard],
    var_table: &VarTable,
    solver_mode: SolverMode,
    timeout_ms: u64,
    depth: usize,
    cache: &mut LiaEquivCache,
) -> EquivVerdict {
    let eff_timeout = timeout_ms.min(EQUIV_SMT_TIMEOUT_CAP_MS);

    // Stage 1: Purify coordinates, loads, guards, and reductions via `QF_LIA`.
    let mut pctx = PurifyCtx::new(guards, var_table, solver_mode, eff_timeout, depth, cache);
    let actual_r = match pctx.purify(actual, extra_guards) {
        Ok(r) => r,
        Err(reason) => return EquivVerdict::Inconclusive { reason },
    };
    let expected_r = match pctx.purify(expected, extra_guards) {
        Ok(r) => r,
        Err(reason) => return EquivVerdict::Inconclusive { reason },
    };

    if actual_r == expected_r {
        return EquivVerdict::Proved { via_smt: true };
    }

    // Stage 2: Emit pure `Int`-free `QF_UFNRA` script.
    let mut emitter = UfnraEmitter::default();
    let actual_smt = match emitter.emit_expr(&actual_r) {
        Ok(s) => s,
        Err(reason) => return EquivVerdict::Inconclusive { reason },
    };
    let expected_smt = match emitter.emit_expr(&expected_r) {
        Ok(s) => s,
        Err(reason) => return EquivVerdict::Inconclusive { reason },
    };
    let preamble = emitter.build_preamble(&pctx.non_neg_atoms);

    // Mandatory preamble vacuity check (`check_raw_smt2` maps `sat` -> `Refuted`, `unsat` -> `Proved`).
    let vacuity_script = format!("{preamble}(check-sat)\n");
    match check_raw_smt2(&vacuity_script, solver_mode, eff_timeout) {
        SmtResult::Refuted { .. } => {
            // Preamble is satisfiable across all active solvers.
        }
        SmtResult::Proved => {
            return EquivVerdict::Inconclusive {
                reason: "QF_UFNRA preamble vacuity check returned unsat (cannot prove)".to_string(),
            };
        }
        SmtResult::Disagreement { z3, cvc5 } => {
            return EquivVerdict::Inconclusive {
                reason: format!("QF_UFNRA preamble vacuity check disagreed (z3={z3}, cvc5={cvc5})"),
            };
        }
        SmtResult::Unknown { reason } => {
            return EquivVerdict::Inconclusive {
                reason: format!("QF_UFNRA preamble vacuity check inconclusive: {reason}"),
            };
        }
    }

    // Equivalence check: `(assert (not (= actual expected)))` UNSAT => universally equivalent.
    let equiv_script =
        format!("{preamble}(assert (not (= {actual_smt} {expected_smt})))\n(check-sat)\n");
    match check_raw_smt2(&equiv_script, solver_mode, eff_timeout) {
        SmtResult::Proved => EquivVerdict::Proved { via_smt: true },
        SmtResult::Disagreement { z3, cvc5 } => EquivVerdict::Inconclusive {
            reason: format!("QF_UFNRA solver disagreement (z3={z3}, cvc5={cvc5})"),
        },
        SmtResult::Unknown { reason } => EquivVerdict::Inconclusive {
            reason: format!("QF_UFNRA equivalence check inconclusive: {reason}"),
        },
        SmtResult::Refuted { solver, .. } => {
            // Stage 3: Concrete finite `f64` witness validation distinguishes real discrepancies
            // from spurious UF counterexamples (never false Fail, never false Pass).
            validate_concrete_witness(
                &actual_r,
                &expected_r,
                &emitter.atoms,
                &emitter.params,
                &emitter.ite_conds,
                &pctx.non_neg_atoms,
                solver,
            )
        }
    }
}

// ============================================================================
// Part D: Stage-3 Deterministic Concrete `f64` Witness Validation
// ============================================================================

const SAMPLE_POOL: [f64; 13] = [
    0.37, -0.61, 1.23, 0.89, 2.11, -1.47, 0.53, 1.79, -0.29, 2.63, -0.83, 1.07, 0.41,
];

fn real_expr_has_uf(e: &RealExpr) -> bool {
    match e {
        RealExpr::Const(_) | RealExpr::Atom(_) | RealExpr::Param(_) => false,
        RealExpr::Unary(op, arg) => {
            !matches!(
                op,
                UnaryMathOp::Neg | UnaryMathOp::Abs | UnaryMathOp::RoundTo(_)
            ) || real_expr_has_uf(arg)
        }
        RealExpr::Binary(_, lhs, rhs) => real_expr_has_uf(lhs) || real_expr_has_uf(rhs),
        RealExpr::Ite {
            then_val, else_val, ..
        } => real_expr_has_uf(then_val) || real_expr_has_uf(else_val),
    }
}

fn validate_concrete_witness(
    actual: &RealExpr,
    expected: &RealExpr,
    atoms: &BTreeSet<u32>,
    params: &BTreeMap<String, String>,
    ite_conds: &BTreeSet<u32>,
    non_neg_atoms: &BTreeSet<u32>,
    solver: &'static str,
) -> EquivVerdict {
    let pure_rational = !real_expr_has_uf(actual) && !real_expr_has_uf(expected);
    // Rounds 0..2 use strictly positive samples (keeping sqrt/rsqrt/log finite);
    // rounds 2..5 use mixed-sign samples (catching sign-sensitive discrepancies like abs(x) != x);
    // round 5 scales inputs by 1024x for pure rational expressions to catch tiny constant-scale drift (`1e-6 * x != 0`).
    let total_rounds = if pure_rational { 6usize } else { 5usize };
    for round in 0usize..total_rounds {
        let positive_only = round < 2 || round == 5;
        let mag_scale = if round == 5 { 1024.0 } else { 1.0 };
        let mut atom_vals: BTreeMap<u32, f64> = BTreeMap::new();
        for (i, &aid) in atoms.iter().enumerate() {
            let base = SAMPLE_POOL[(i * 3 + round * 5 + 1) % SAMPLE_POOL.len()];
            let jitter = 0.013
                * ((i + 1) as f64)
                * if (i + round).is_multiple_of(2) {
                    1.0
                } else {
                    -1.0
                };
            let raw = (base + jitter) * mag_scale;
            let val = if positive_only || non_neg_atoms.contains(&aid) {
                raw.abs().max(0.17)
            } else {
                raw
            };
            atom_vals.insert(aid, val);
        }

        let mut param_vals: BTreeMap<String, f64> = BTreeMap::new();
        for (i, name) in params.keys().enumerate() {
            let base = SAMPLE_POOL[(i * 7 + round * 3 + 4) % SAMPLE_POOL.len()];
            let jitter = 0.019 * ((i + 1) as f64);
            let raw = (base + jitter) * mag_scale;
            let val = if positive_only {
                raw.abs().max(0.23)
            } else {
                raw
            };
            param_vals.insert(name.clone(), val);
        }

        let mut cond_vals: BTreeMap<u32, bool> = BTreeMap::new();
        for (i, &cid) in ite_conds.iter().enumerate() {
            cond_vals.insert(cid, (round + i).is_multiple_of(2));
        }

        let va = eval_real_f64(actual, &atom_vals, &param_vals, &cond_vals);
        let ve = eval_real_f64(expected, &atom_vals, &param_vals, &cond_vals);
        if va.is_finite() && ve.is_finite() {
            let rel_tol = if pure_rational { 1e-10 } else { 1e-4 };
            let tol = rel_tol * (1.0 + ve.abs());
            if (va - ve).abs() > tol {
                return EquivVerdict::Refuted {
                    reason: format!(
                        "concrete discrepancy at sample {round} (actual={va:.6}, expected={ve:.6}; QF_UFNRA sat in {solver})"
                    ),
                    witness: BTreeMap::new(),
                };
            }
        }
    }

    EquivVerdict::Inconclusive {
        reason: format!(
            "QF_UFNRA returned sat in {solver}, but all concrete f64 validation samples agreed within tolerance (unaxiomatized UF identity)"
        ),
    }
}

fn eval_real_f64(
    expr: &RealExpr,
    atoms: &BTreeMap<u32, f64>,
    params: &BTreeMap<String, f64>,
    conds: &BTreeMap<u32, bool>,
) -> f64 {
    match expr {
        RealExpr::Const(c) => c.to_f64(),
        RealExpr::Atom(id) => atoms.get(id).copied().unwrap_or(f64::NAN),
        RealExpr::Param(name) => params.get(name).copied().unwrap_or(f64::NAN),
        RealExpr::Unary(op, arg) => {
            let x = eval_real_f64(arg, atoms, params, conds);
            match op {
                UnaryMathOp::Neg => -x,
                UnaryMathOp::Abs => x.abs(),
                UnaryMathOp::Exp => x.exp(),
                UnaryMathOp::Exp2 => x.exp2(),
                UnaryMathOp::Log => x.ln(),
                UnaryMathOp::Log2 => x.log2(),
                UnaryMathOp::Sqrt => x.sqrt(),
                UnaryMathOp::Rsqrt => 1.0 / x.sqrt(),
                UnaryMathOp::Tanh => x.tanh(),
                UnaryMathOp::Sigmoid => 1.0 / (1.0 + (-x).exp()),
                UnaryMathOp::Silu => x / (1.0 + (-x).exp()),
                UnaryMathOp::Gelu => 0.5 * x * (1.0 + erf_f64(x * std::f64::consts::FRAC_1_SQRT_2)),
                UnaryMathOp::Sin => x.sin(),
                UnaryMathOp::Cos => x.cos(),
                UnaryMathOp::RoundTo(_) => x,
            }
        }
        RealExpr::Binary(op, lhs, rhs) => {
            let a = eval_real_f64(lhs, atoms, params, conds);
            let b = eval_real_f64(rhs, atoms, params, conds);
            match op {
                BinaryMathOp::Add => a + b,
                BinaryMathOp::Sub => a - b,
                BinaryMathOp::Mul => a * b,
                BinaryMathOp::Div => a / b,
                BinaryMathOp::Max => a.max(b),
                BinaryMathOp::Min => a.min(b),
                BinaryMathOp::FloorDiv => (a / b).floor(),
                BinaryMathOp::Mod => {
                    if b == 0.0 {
                        f64::NAN
                    } else {
                        a - b * (a / b).floor()
                    }
                }
                BinaryMathOp::CmpEq => {
                    if a == b {
                        1.0
                    } else {
                        0.0
                    }
                }
                BinaryMathOp::CmpLt => {
                    if a < b {
                        1.0
                    } else {
                        0.0
                    }
                }
                BinaryMathOp::CmpLe => {
                    if a <= b {
                        1.0
                    } else {
                        0.0
                    }
                }
            }
        }
        RealExpr::Ite {
            cond_id,
            negated,
            then_val,
            else_val,
        } => {
            let c = conds.get(cond_id).copied().unwrap_or(false);
            let eff = if *negated { !c } else { c };
            if eff {
                eval_real_f64(then_val, atoms, params, conds)
            } else {
                eval_real_f64(else_val, atoms, params, conds)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ptx::VarUniformity;
    use crate::verify::functional::expr::{expr_add, expr_div, expr_mul, expr_neg, expr_unary};
    use verikernel_core::ir::{LinearExpr, LinearTerm, VarScope};

    fn load1(buf: &str, idx: IdxExpr) -> TensorExpr {
        TensorExpr::Load {
            buf: buf.to_string(),
            coords: vec![idx],
        }
    }

    #[test]
    fn qf_ufnra_proves_rational_function_identity_in_dual_smt() {
        let mut vt = VarTable::new();
        let tid = vt.intern(
            "tid.x",
            VarUniformity::Thread,
            Some(0),
            Some(31),
            None,
            true,
        );
        let a = load1("a", IdxExpr::var(tid));
        let b = load1("b", IdxExpr::var(tid));
        let c = load1("c", IdxExpr::var(tid));
        let d = load1("d", IdxExpr::var(tid));

        // `a/b + c/d == (a*d + c*b) / (b*d)` requires cross-denominator rational algebra.
        let lhs = expr_add(
            expr_div(a.clone(), b.clone()),
            expr_div(c.clone(), d.clone()),
        );
        let rhs = expr_div(
            expr_add(expr_mul(a, d.clone()), expr_mul(c, b.clone())),
            expr_mul(b, d),
        );
        let verdict = check_equiv_smt(&lhs, &rhs, &[], &vt, SolverMode::Dual, 2000);
        assert_eq!(verdict, EquivVerdict::Proved { via_smt: true });
    }

    #[test]
    fn qf_ufnra_purifies_equivalent_indices_and_proves_exp_identity() {
        let mut vt = VarTable::new();
        let w = vt.intern(
            "warpid",
            VarUniformity::Thread,
            Some(0),
            Some(3),
            None,
            true,
        );
        let l = vt.intern(
            "laneid",
            VarUniformity::Thread,
            Some(0),
            Some(31),
            None,
            true,
        );
        let tid = vt.intern(
            "tid.x",
            VarUniformity::Thread,
            Some(0),
            Some(127),
            None,
            true,
        );
        vt.set_linear_def(
            tid,
            LinearExpr {
                terms: vec![
                    LinearTerm {
                        coeff: 32,
                        var_id: w,
                        scope: VarScope::ThreadLocal,
                    },
                    LinearTerm {
                        coeff: 1,
                        var_id: l,
                        scope: VarScope::ThreadLocal,
                    },
                ],
                constant: 0,
            },
        );

        let x_tid = load1("x", IdxExpr::var(tid));
        let x_wl = load1("x", IdxExpr::var(w).scale(32).add(&IdxExpr::var(l)));

        // `exp(x[tid]) * exp(-x[32*w + l]) == 1` via QF_LIA load purification + QF_UFNRA exp inverse axiom.
        let prod = expr_mul(
            expr_unary(UnaryMathOp::Exp, x_tid),
            expr_unary(UnaryMathOp::Exp, expr_neg(x_wl)),
        );
        let one = TensorExpr::Const(ScalarConst::from_int(1));
        let verdict = check_equiv_smt(&prod, &one, &[], &vt, SolverMode::Dual, 2000);
        assert_eq!(verdict, EquivVerdict::Proved { via_smt: true });
    }

    #[test]
    fn qf_ufnra_refutes_buggy_expression_with_concrete_witness() {
        let mut vt = VarTable::new();
        let tid = vt.intern(
            "tid.x",
            VarUniformity::Thread,
            Some(0),
            Some(31),
            None,
            true,
        );
        let x = load1("x", IdxExpr::var(tid));
        let y = load1("y", IdxExpr::var(tid));

        // Buggy kernel drops `+ y`: `x * y` vs `x + y`.
        let actual = expr_mul(x.clone(), y.clone());
        let expected = expr_add(x, y);
        let verdict = check_equiv_smt(&actual, &expected, &[], &vt, SolverMode::Dual, 2000);
        assert!(matches!(verdict, EquivVerdict::Refuted { .. }));
    }

    #[test]
    fn qf_ufnra_returns_inconclusive_on_unaxiomatized_true_uf_identity() {
        let mut vt = VarTable::new();
        let tid = vt.intern(
            "tid.x",
            VarUniformity::Thread,
            Some(0),
            Some(31),
            None,
            true,
        );
        let x = load1("x", IdxExpr::var(tid));
        let y = load1("y", IdxExpr::var(tid));

        // True real identity `tanh(x + y) == (tanh(x) + tanh(y)) / (1 + tanh(x)*tanh(y))`
        // is not axiomatized in QF_UFNRA: must return Inconclusive (never false Refuted, never false Proved).
        let lhs = expr_unary(UnaryMathOp::Tanh, expr_add(x.clone(), y.clone()));
        let tx = expr_unary(UnaryMathOp::Tanh, x);
        let ty = expr_unary(UnaryMathOp::Tanh, y);
        let rhs = expr_div(
            expr_add(tx.clone(), ty.clone()),
            expr_add(
                TensorExpr::Const(ScalarConst::from_int(1)),
                expr_mul(tx, ty),
            ),
        );
        let verdict = check_equiv_smt(&lhs, &rhs, &[], &vt, SolverMode::Dual, 2000);
        assert!(matches!(verdict, EquivVerdict::Inconclusive { .. }));
    }
}
