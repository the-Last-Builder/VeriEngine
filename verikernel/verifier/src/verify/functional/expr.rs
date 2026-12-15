//! Tag-free N-D symbolic tensor expression IR (`TensorExpr`), integer index algebra (`IdxExpr`),
//! exact algebraic scalar constants (`ScalarConst`), and recorded store descriptors.

use crate::hw_numerics::Dy;
use crate::ptx::VarTable;
use crate::ptx::sym::VarUniformity;
use crate::spec::{BlockQuantFormat, SpecDType};
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use verikernel_core::algebra::{
    idx_expr_in_mod_range, simplify_idx_floor_div, simplify_idx_floor_mod,
};
use verikernel_core::ir::{CmpOp, LinearCmp, LinearExpr, LinearTerm, VarScope};
use verikernel_core::linear::VarIntervalBound;

/// Atomic integer index sub-expression appearing inside an affine [`IdxExpr`].
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum IdxAtom {
    /// Symbolic integer variable registered in `VarTable`.
    Var(u32),
    /// Loop / reduction binder variable (alpha-renamed by binder depth during canonicalization).
    Bound(u32),
    /// Euclidean floor quotient `floor(inner / divisor)` with `divisor > 0`.
    FloorDiv(Box<IdxExpr>, i64),
    /// Euclidean remainder `inner mod divisor` in `[0, divisor)` with `divisor > 0`.
    FloorMod(Box<IdxExpr>, i64),
    /// Scalar integer loaded from an immutable index buffer `buf[coords...]`.
    LoadInt { buf: String, coords: Vec<IdxExpr> },
}

impl fmt::Display for IdxAtom {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Var(id) => write!(f, "v{id}"),
            Self::Bound(id) => write!(f, "b{id}"),
            Self::FloorDiv(inner, d) => write!(f, "floordiv({inner}, {d})"),
            Self::FloorMod(inner, d) => write!(f, "floormod({inner}, {d})"),
            Self::LoadInt { buf, coords } => {
                write!(f, "{buf}[")?;
                for (i, c) in coords.iter().enumerate() {
                    if i > 0 {
                        f.write_str(", ")?;
                    }
                    write!(f, "{c}")?;
                }
                f.write_str("]")
            }
        }
    }
}

/// Canonical affine integer coordinate expression `constant + sum_i coeff_i * atom_i`.
///
/// Zero-coefficient terms are never stored in `terms`.
#[derive(Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub struct IdxExpr {
    pub terms: BTreeMap<IdxAtom, i64>,
    pub constant: i64,
}

impl IdxExpr {
    pub fn constant(c: i64) -> Self {
        Self {
            terms: BTreeMap::new(),
            constant: c,
        }
    }

    pub fn zero() -> Self {
        Self::constant(0)
    }

    pub fn var(var_id: u32) -> Self {
        Self::atom(IdxAtom::Var(var_id))
    }

    pub fn bound(bound_id: u32) -> Self {
        Self::atom(IdxAtom::Bound(bound_id))
    }

    pub fn atom(atom: IdxAtom) -> Self {
        let mut terms = BTreeMap::new();
        terms.insert(atom, 1);
        Self { terms, constant: 0 }
    }

    pub fn load_int(buf: impl Into<String>, coords: Vec<IdxExpr>) -> Self {
        Self::atom(IdxAtom::LoadInt {
            buf: buf.into(),
            coords,
        })
    }

    pub fn from_linear(e: &LinearExpr) -> Self {
        let mut terms: BTreeMap<IdxAtom, i64> = BTreeMap::new();
        for t in &e.terms {
            if t.coeff == 0 {
                continue;
            }
            let entry = terms.entry(IdxAtom::Var(t.var_id)).or_insert(0);
            *entry = entry.saturating_add(t.coeff);
        }
        terms.retain(|_, c| *c != 0);
        Self {
            terms,
            constant: e.constant,
        }
    }

    /// Converts a pure `Var`-only index expression into a `LinearExpr` with exact `VarScope`s
    /// resolved from `vars`.
    pub fn to_linear_with_table(&self, vars: &VarTable) -> Option<LinearExpr> {
        let mut terms = Vec::with_capacity(self.terms.len());
        for (atom, &coeff) in &self.terms {
            let IdxAtom::Var(var_id) = atom else {
                return None;
            };
            if coeff != 0 {
                let scope = vars
                    .get(*var_id)
                    .map(|v| v.scope())
                    .unwrap_or(VarScope::ThreadLocal);
                terms.push(LinearTerm {
                    coeff,
                    var_id: *var_id,
                    scope,
                });
            }
        }
        Some(LinearExpr {
            terms,
            constant: self.constant,
        })
    }

    pub fn as_const(&self) -> Option<i64> {
        self.terms.is_empty().then_some(self.constant)
    }

    pub fn is_zero(&self) -> bool {
        self.terms.is_empty() && self.constant == 0
    }

    pub fn add(&self, other: &Self) -> Self {
        let mut terms = self.terms.clone();
        for (atom, &coeff) in &other.terms {
            let entry = terms.entry(atom.clone()).or_insert(0);
            *entry = entry.saturating_add(coeff);
        }
        terms.retain(|_, c| *c != 0);
        let raw = Self {
            terms,
            constant: self.constant.saturating_add(other.constant),
        };
        raw.fold_div_mod_recombine()
    }

    pub fn sub(&self, other: &Self) -> Self {
        let mut terms = self.terms.clone();
        for (atom, &coeff) in &other.terms {
            let entry = terms.entry(atom.clone()).or_insert(0);
            *entry = entry.saturating_sub(coeff);
        }
        terms.retain(|_, c| *c != 0);
        let raw = Self {
            terms,
            constant: self.constant.saturating_sub(other.constant),
        };
        raw.fold_div_mod_recombine()
    }

    pub fn scale(&self, factor: i64) -> Self {
        if factor == 0 {
            return Self::zero();
        }
        if factor == 1 {
            return self.clone();
        }
        let mut terms = BTreeMap::new();
        for (atom, &coeff) in &self.terms {
            let prod = coeff.saturating_mul(factor);
            if prod != 0 {
                terms.insert(atom.clone(), prod);
            }
        }
        Self {
            terms,
            constant: self.constant.saturating_mul(factor),
        }
        .fold_div_mod_recombine()
    }

    /// Recombines exact Euclidean pairs `k * d * FloorDiv(x, d) + k * FloorMod(x, d) -> k * x`.
    fn fold_div_mod_recombine(self) -> Self {
        let mut candidates: Vec<(IdxExpr, i64, i64)> = Vec::new();
        for (atom, &r_coeff) in &self.terms {
            if let IdxAtom::FloorMod(inner, d) = atom
                && *d > 0
                && let Some(q_target) = r_coeff.checked_mul(*d)
            {
                let q_atom = IdxAtom::FloorDiv(inner.clone(), *d);
                if self.terms.get(&q_atom) == Some(&q_target) {
                    candidates.push(((**inner).clone(), *d, r_coeff));
                }
            }
        }
        if candidates.is_empty() {
            return self;
        }
        let mut cur = self;
        for (inner, d, r_coeff) in candidates {
            let q_atom = IdxAtom::FloorDiv(Box::new(inner.clone()), d);
            let r_atom = IdxAtom::FloorMod(Box::new(inner.clone()), d);
            if let (Some(&qc), Some(&rc)) = (cur.terms.get(&q_atom), cur.terms.get(&r_atom))
                && rc == r_coeff
                && r_coeff.checked_mul(d) == Some(qc)
            {
                cur.terms.remove(&q_atom);
                cur.terms.remove(&r_atom);
                cur = cur.add(&inner.scale(r_coeff));
            }
        }
        cur
    }

    /// Interns `self` into a verified [`LinearExpr`] together with its atom table and sound
    /// static bounds (from `FloorMod` ranges and optional `VarTable` bounds).
    fn to_core_idx(
        &self,
        vars: Option<&VarTable>,
    ) -> (LinearExpr, Vec<IdxAtom>, Vec<VarIntervalBound>) {
        let mut atoms = Vec::with_capacity(self.terms.len());
        let mut terms = Vec::with_capacity(self.terms.len());
        let mut bounds = Vec::new();
        for (atom, &coeff) in &self.terms {
            let Ok(var_id) = u32::try_from(atoms.len()) else {
                break;
            };
            atoms.push(atom.clone());
            terms.push(LinearTerm {
                coeff,
                var_id,
                scope: VarScope::ThreadLocal,
            });
            let bound = match atom {
                IdxAtom::FloorMod(_, m) if *m > 0 => Some((0, *m - 1)),
                IdxAtom::Var(vid) => vars
                    .and_then(|vt| vt.get(*vid))
                    .and_then(|info| info.min_val.zip(info.max_val)),
                IdxAtom::FloorDiv(inner, d) if *d > 0 => vars
                    .and_then(|vt| inner.static_bounds(vt))
                    .map(|(lo, hi)| (lo.div_euclid(*d), hi.div_euclid(*d))),
                _ => None,
            };
            if let Some((lo, hi)) = bound
                && lo <= hi
            {
                bounds.push(VarIntervalBound {
                    var_id,
                    scope: VarScope::ThreadLocal,
                    lo,
                    hi,
                });
            }
        }
        (
            LinearExpr {
                terms,
                constant: self.constant,
            },
            atoms,
            bounds,
        )
    }

    fn from_core_idx(core: &LinearExpr, atoms: &[IdxAtom]) -> Self {
        let mut terms = BTreeMap::new();
        for t in &core.terms {
            if t.coeff == 0 {
                continue;
            }
            if let Some(atom) = atoms.get(t.var_id as usize) {
                let entry = terms.entry(atom.clone()).or_insert(0i64);
                *entry = entry.saturating_add(t.coeff);
            }
        }
        terms.retain(|_, c| *c != 0);
        Self {
            terms,
            constant: core.constant,
        }
    }

    fn floor_div_core(&self, divisor: i64, vars: Option<&VarTable>) -> Self {
        if divisor <= 0 {
            return Self::atom(IdxAtom::FloorDiv(Box::new(self.clone()), divisor));
        }
        if divisor == 1 {
            return self.clone();
        }
        let (core, atoms, bounds) = self.to_core_idx(vars);
        if let Some((q_core, r_core)) = simplify_idx_floor_div(&core, divisor, &bounds) {
            let acc = Self::from_core_idx(&q_core, &atoms);
            if idx_expr_in_mod_range(&r_core, divisor, &bounds) {
                return acc;
            }
            let rem = Self::from_core_idx(&r_core, &atoms);
            if rem.terms.is_empty() && rem.constant >= 0 && rem.constant < divisor {
                return acc;
            }
            // Collapse `floordiv(floordiv(x, d1), d2) -> floordiv(x, d1 * d2)` when `rem` is a bare `FloorDiv`.
            if rem.constant == 0
                && rem.terms.len() == 1
                && let Some((IdxAtom::FloorDiv(inner, d1), 1)) = rem.terms.iter().next()
                && *d1 > 0
                && let Some(prod) = d1.checked_mul(divisor)
            {
                return acc.add(&inner.floor_div_core(prod, vars));
            }
            return acc.add(&Self::atom(IdxAtom::FloorDiv(Box::new(rem), divisor)));
        }
        Self::atom(IdxAtom::FloorDiv(Box::new(self.clone()), divisor))
    }

    fn floor_mod_core(&self, divisor: i64, vars: Option<&VarTable>) -> Self {
        if divisor <= 0 {
            return Self::atom(IdxAtom::FloorMod(Box::new(self.clone()), divisor));
        }
        if divisor == 1 {
            return Self::zero();
        }
        let (core, atoms, bounds) = self.to_core_idx(vars);
        if let Some((r_core, exact)) = simplify_idx_floor_mod(&core, divisor, &bounds) {
            let rem = Self::from_core_idx(&r_core, &atoms);
            if exact {
                return rem;
            }
            // Collapse `floormod(floormod(x, m), divisor)` when `m > 0` and `m % divisor == 0`.
            if rem.constant == 0
                && rem.terms.len() == 1
                && let Some((IdxAtom::FloorMod(inner, m), 1)) = rem.terms.iter().next()
                && *m > 0
                && *m % divisor == 0
            {
                return inner.floor_mod_core(divisor, vars);
            }
            return Self::atom(IdxAtom::FloorMod(Box::new(rem), divisor));
        }
        Self::atom(IdxAtom::FloorMod(Box::new(self.clone()), divisor))
    }

    /// Euclidean floor division `floor(self / divisor)` for `divisor > 0`, delegating Euclidean
    /// quotient/remainder splitting and range-collapse to the verified core simplifier.
    pub fn floor_div(&self, divisor: i64) -> Self {
        self.floor_div_core(divisor, None)
    }

    /// Euclidean remainder `self mod divisor` in `[0, divisor)` for `divisor > 0`, delegating
    /// Euclidean modular reduction and range-collapse to the verified core simplifier.
    pub fn floor_mod(&self, divisor: i64) -> Self {
        self.floor_mod_core(divisor, None)
    }

    pub fn subst_bound(&self, bound_id: u32, repl: &IdxExpr) -> Self {
        let mut acc = Self::constant(self.constant);
        for (atom, &coeff) in &self.terms {
            let replaced = match atom {
                IdxAtom::Bound(id) if *id == bound_id => repl.clone(),
                IdxAtom::FloorDiv(inner, d) => inner.subst_bound(bound_id, repl).floor_div(*d),
                IdxAtom::FloorMod(inner, d) => inner.subst_bound(bound_id, repl).floor_mod(*d),
                IdxAtom::LoadInt { buf, coords } => Self::load_int(
                    buf.clone(),
                    coords
                        .iter()
                        .map(|c| c.subst_bound(bound_id, repl))
                        .collect(),
                ),
                other => Self::atom(other.clone()),
            };
            acc = acc.add(&replaced.scale(coeff));
        }
        acc
    }

    pub fn subst_var(&self, var_id: u32, repl: &IdxExpr) -> Self {
        let mut acc = Self::constant(self.constant);
        for (atom, &coeff) in &self.terms {
            let replaced = match atom {
                IdxAtom::Var(id) if *id == var_id => repl.clone(),
                IdxAtom::FloorDiv(inner, d) => inner.subst_var(var_id, repl).floor_div(*d),
                IdxAtom::FloorMod(inner, d) => inner.subst_var(var_id, repl).floor_mod(*d),
                IdxAtom::LoadInt { buf, coords } => Self::load_int(
                    buf.clone(),
                    coords.iter().map(|c| c.subst_var(var_id, repl)).collect(),
                ),
                other => Self::atom(other.clone()),
            };
            acc = acc.add(&replaced.scale(coeff));
        }
        acc
    }

    pub fn mentions_bound(&self, bound_id: u32) -> bool {
        self.terms.keys().any(|atom| match atom {
            IdxAtom::Bound(id) => *id == bound_id,
            IdxAtom::FloorDiv(inner, _) | IdxAtom::FloorMod(inner, _) => {
                inner.mentions_bound(bound_id)
            }
            IdxAtom::LoadInt { coords, .. } => coords.iter().any(|c| c.mentions_bound(bound_id)),
            IdxAtom::Var(_) => false,
        })
    }

    pub fn collect_vars(&self, out: &mut BTreeSet<u32>) {
        for atom in self.terms.keys() {
            match atom {
                IdxAtom::Var(id) => {
                    out.insert(*id);
                }
                IdxAtom::FloorDiv(inner, _) | IdxAtom::FloorMod(inner, _) => {
                    inner.collect_vars(out);
                }
                IdxAtom::LoadInt { coords, .. } => {
                    for c in coords {
                        c.collect_vars(out);
                    }
                }
                IdxAtom::Bound(_) => {}
            }
        }
    }

    /// Expands `VarTable` `linear_def` relations and collapses constant-bound variables
    /// (`min_val == max_val`) to a canonical atomic coordinate basis.
    pub fn normalize_atomic(&self, vars: &VarTable) -> Self {
        let mut cur = self.clone();
        for _ in 0..4 {
            let mut next = Self::constant(cur.constant);
            let mut changed = false;
            for (atom, &coeff) in &cur.terms {
                match atom {
                    IdxAtom::Var(vid) => {
                        if let Some(info) = vars.get(*vid) {
                            if let (Some(lo), Some(hi)) = (info.min_val, info.max_val)
                                && lo == hi
                            {
                                next = next.add(&Self::constant(lo.saturating_mul(coeff)));
                                changed = true;
                                continue;
                            }
                            if let Some(ref def) = info.linear_def {
                                let def_idx = Self::from_linear(def).scale(coeff);
                                next = next.add(&def_idx);
                                changed = true;
                                continue;
                            }
                        }
                        next = next.add(&Self::atom(IdxAtom::Var(*vid)).scale(coeff));
                    }
                    IdxAtom::FloorDiv(inner, d) => {
                        let norm_inner = inner.normalize_atomic(vars);
                        let reduced = norm_inner.floor_div_with_vars(*d, vars);
                        if reduced != Self::atom(IdxAtom::FloorDiv(inner.clone(), *d)) {
                            changed = true;
                        }
                        next = next.add(&reduced.scale(coeff));
                    }
                    IdxAtom::FloorMod(inner, d) => {
                        let norm_inner = inner.normalize_atomic(vars);
                        let reduced = norm_inner.floor_mod_with_vars(*d, vars);
                        if reduced != Self::atom(IdxAtom::FloorMod(inner.clone(), *d)) {
                            changed = true;
                        }
                        next = next.add(&reduced.scale(coeff));
                    }
                    IdxAtom::LoadInt { buf, coords } => {
                        let norm_coords: Vec<IdxExpr> =
                            coords.iter().map(|c| c.normalize_atomic(vars)).collect();
                        if norm_coords != *coords {
                            changed = true;
                        }
                        next = next.add(&Self::load_int(buf.clone(), norm_coords).scale(coeff));
                    }
                    IdxAtom::Bound(bid) => {
                        next = next.add(&Self::bound(*bid).scale(coeff));
                    }
                }
            }
            cur = next;
            if !changed {
                break;
            }
        }
        cur
    }

    pub fn static_bounds(&self, vars: &VarTable) -> Option<(i64, i64)> {
        self.static_bounds_with(vars, &|_| None)
    }

    pub fn static_bounds_with(
        &self,
        vars: &VarTable,
        bound_lookup: &dyn Fn(u32) -> Option<(i64, i64)>,
    ) -> Option<(i64, i64)> {
        let mut lo = self.constant;
        let mut hi = self.constant;
        for (atom, &coeff) in &self.terms {
            let (alo, ahi) = match atom {
                IdxAtom::Var(vid) => {
                    let info = vars.get(*vid)?;
                    (info.min_val?, info.max_val?)
                }
                IdxAtom::Bound(bid) => bound_lookup(*bid)?,
                IdxAtom::FloorMod(_, d) if *d > 0 => (0, *d - 1),
                IdxAtom::FloorDiv(inner, d) if *d > 0 => {
                    let (ilo, ihi) = inner.static_bounds_with(vars, bound_lookup)?;
                    (ilo.div_euclid(*d), ihi.div_euclid(*d))
                }
                _ => return None,
            };
            let p0 = coeff.checked_mul(alo)?;
            let p1 = coeff.checked_mul(ahi)?;
            let (tlo, thi) = if p0 <= p1 { (p0, p1) } else { (p1, p0) };
            lo = lo.checked_add(tlo)?;
            hi = hi.checked_add(thi)?;
        }
        Some((lo, hi))
    }

    /// Euclidean floor division using `VarTable` static bounds so any remainder expression bounded
    /// strictly inside `[0, divisor)` collapses directly to `0`.
    pub fn floor_div_with_vars(&self, divisor: i64, vars: &VarTable) -> Self {
        let base = self.floor_div_core(divisor, Some(vars));
        if divisor <= 1 {
            return base;
        }
        let mut acc = Self::constant(base.constant);
        for (atom, &coeff) in &base.terms {
            if let IdxAtom::FloorDiv(inner, d) = atom
                && *d > 0
                && let Some((lo, hi)) = inner.static_bounds(vars)
            {
                let q0 = lo.div_euclid(*d);
                let q1 = hi.div_euclid(*d);
                if q0 == q1 {
                    acc = acc.add(&Self::constant(q0.saturating_mul(coeff)));
                    continue;
                }
            }
            acc = acc.add(&Self::atom(atom.clone()).scale(coeff));
        }
        acc
    }

    /// Euclidean remainder using `VarTable` static bounds so any remainder expression bounded
    /// inside a single `[k*d, (k+1)*d)` bucket collapses directly to `inner - k*d`.
    pub fn floor_mod_with_vars(&self, divisor: i64, vars: &VarTable) -> Self {
        let base = self.floor_mod_core(divisor, Some(vars));
        if divisor <= 1 {
            return base;
        }
        if let IdxAtom::FloorMod(inner, d) = match base.terms.iter().next() {
            Some((a, &1)) if base.terms.len() == 1 && base.constant == 0 => a,
            _ => return base,
        } && *d > 0
            && let Some((lo, hi)) = inner.static_bounds(vars)
        {
            let q0 = lo.div_euclid(*d);
            let q1 = hi.div_euclid(*d);
            if q0 == q1 {
                return inner.sub(&Self::constant(q0.saturating_mul(*d)));
            }
        }
        base
    }

    /// Exact division when `divisor > 0` divides `constant` and every term coefficient.
    pub fn div_exact(&self, divisor: i64) -> Option<Self> {
        if divisor <= 0 || self.constant % divisor != 0 {
            return None;
        }
        let mut terms = BTreeMap::new();
        for (atom, &coeff) in &self.terms {
            if coeff % divisor != 0 {
                return None;
            }
            terms.insert(atom.clone(), coeff / divisor);
        }
        Some(Self {
            terms,
            constant: self.constant / divisor,
        })
    }

    /// Returns `Some((var_id, coeff, constant))` when this expression is a single-`Var` affine form.
    pub fn single_var_affine(&self) -> Option<(u32, i64, i64)> {
        if self.terms.len() != 1 {
            return None;
        }
        let (IdxAtom::Var(vid), &coeff) = self.terms.iter().next()? else {
            return None;
        };
        Some((*vid, coeff, self.constant))
    }

    /// True when every referenced `Var` has `uniformity <= Cta` (identical across all threads in a CTA)
    /// and no bound variable is present.
    pub fn is_cta_uniform(&self, vars: &VarTable) -> bool {
        self.terms
            .keys()
            .all(|atom| atom_is_cta_uniform(atom, vars))
    }

    /// Splits a normalized expression into `(cta_uniform_part, thread_varying_part)` where
    /// `self == cta_part + thread_part` and `thread_part.constant == 0`.
    pub fn split_cta_and_thread(&self, vars: &VarTable) -> (Self, Self) {
        let mut cta_terms = BTreeMap::new();
        let mut thr_terms = BTreeMap::new();
        for (atom, &coeff) in &self.terms {
            if atom_is_cta_uniform(atom, vars) {
                cta_terms.insert(atom.clone(), coeff);
            } else {
                thr_terms.insert(atom.clone(), coeff);
            }
        }
        (
            Self {
                terms: cta_terms,
                constant: self.constant,
            },
            Self {
                terms: thr_terms,
                constant: 0,
            },
        )
    }

    /// Translates a `LinearExpr` into an `IdxExpr`, expanding `VarTable` `ArrayReadOrigin`
    /// entries into `IdxAtom::LoadInt` and `div_mod_entries` into `FloorDiv`/`FloorMod`.
    pub fn from_linear_expanded(
        e: &LinearExpr,
        vars: &VarTable,
        buf_names: &BTreeMap<u32, String>,
        buf_ranks: &BTreeMap<String, usize>,
    ) -> Self {
        from_linear_expanded_inner(e, vars, buf_names, buf_ranks, 0)
    }
}

fn atom_is_cta_uniform(atom: &IdxAtom, vars: &VarTable) -> bool {
    match atom {
        IdxAtom::Var(vid) => vars
            .get(*vid)
            .is_some_and(|v| v.uniformity <= VarUniformity::Cta),
        IdxAtom::Bound(_) => false,
        IdxAtom::FloorDiv(inner, _) | IdxAtom::FloorMod(inner, _) => inner.is_cta_uniform(vars),
        IdxAtom::LoadInt { coords, .. } => coords.iter().all(|c| c.is_cta_uniform(vars)),
    }
}

fn from_linear_expanded_inner(
    e: &LinearExpr,
    vars: &VarTable,
    buf_names: &BTreeMap<u32, String>,
    buf_ranks: &BTreeMap<String, usize>,
    depth: usize,
) -> IdxExpr {
    if depth > 8 {
        return IdxExpr::from_linear(e);
    }
    let mut acc = IdxExpr::constant(e.constant);
    for t in &e.terms {
        if t.coeff == 0 {
            continue;
        }
        let expanded = expand_var_id(t.var_id, vars, buf_names, buf_ranks, depth + 1);
        acc = acc.add(&expanded.scale(t.coeff));
    }
    acc
}

fn expand_var_id(
    vid: u32,
    vars: &VarTable,
    buf_names: &BTreeMap<u32, String>,
    buf_ranks: &BTreeMap<String, usize>,
    depth: usize,
) -> IdxExpr {
    if depth > 8 {
        return IdxExpr::var(vid);
    }
    if let Some(info) = vars.get(vid)
        && let Some(ref orig) = info.array_read
        && let Some(bname) = buf_names.get(&orig.src_buf_id)
    {
        let rank = buf_ranks
            .get(bname)
            .copied()
            .unwrap_or(orig.coords.len().max(1));
        let coords: Vec<IdxExpr> = if orig.coords.len() == rank {
            orig.coords
                .iter()
                .map(|c| from_linear_expanded_inner(c, vars, buf_names, buf_ranks, depth + 1))
                .collect()
        } else if rank == 1
            && let Some(last) = orig.coords.last()
        {
            vec![from_linear_expanded_inner(
                last,
                vars,
                buf_names,
                buf_ranks,
                depth + 1,
            )]
        } else {
            orig.coords
                .iter()
                .map(|c| from_linear_expanded_inner(c, vars, buf_names, buf_ranks, depth + 1))
                .collect()
        };
        return IdxExpr::load_int(bname.clone(), coords);
    }
    for (dividend, d, q_id, r_id) in vars.div_mod_entries() {
        if *q_id == vid {
            let div_idx =
                from_linear_expanded_inner(dividend, vars, buf_names, buf_ranks, depth + 1);
            return div_idx.floor_div(*d);
        }
        if *r_id == vid {
            let div_idx =
                from_linear_expanded_inner(dividend, vars, buf_names, buf_ranks, depth + 1);
            return div_idx.floor_mod(*d);
        }
    }
    IdxExpr::var(vid)
}

/// Returns the atomic-normalized `IdxExpr` for a named coordinate variable in `vars`.
pub fn idx_atomic_var(vars: &VarTable, name: &str) -> Option<IdxExpr> {
    vars.id_of(name)
        .map(|id| IdxExpr::var(id).normalize_atomic(vars))
}

/// Translates a `LinearCmp` into an `IdxGuard` with `LoadInt` and `FloorDiv`/`FloorMod` expansion.
pub fn idx_guard_from_linear_cmp_expanded(
    cmp: &LinearCmp,
    vars: &VarTable,
    buf_names: &BTreeMap<u32, String>,
    buf_ranks: &BTreeMap<String, usize>,
) -> IdxGuard {
    IdxGuard::new(
        IdxExpr::from_linear_expanded(&cmp.lhs, vars, buf_names, buf_ranks),
        cmp.op,
        IdxExpr::from_linear_expanded(&cmp.rhs, vars, buf_names, buf_ranks),
    )
}

/// Extracts a strict constant upper bound `v < limit` from an `IdxGuard`.
pub fn idx_guard_strict_upper_bound(g: &IdxGuard, var_id: u32) -> Option<i64> {
    let target = IdxExpr::var(var_id);
    if g.lhs == target
        && let Some(c) = g.rhs.as_const()
    {
        return match g.op {
            CmpOp::Lt => Some(c),
            CmpOp::Le => c.checked_add(1),
            CmpOp::Eq => c.checked_add(1),
            _ => None,
        };
    }
    if g.rhs == target
        && let Some(c) = g.lhs.as_const()
    {
        return match g.op {
            CmpOp::Gt => Some(c),
            CmpOp::Ge => c.checked_add(1),
            CmpOp::Eq => c.checked_add(1),
            _ => None,
        };
    }
    None
}

/// Simple sound monotone single-variable upper-bound implication (`active => other`).
pub fn idx_guard_implies_other(active: &IdxGuard, other: &IdxGuard) -> Option<bool> {
    if active == other {
        return Some(true);
    }
    if *active == other.negated() {
        return Some(false);
    }
    let (v, act_ub) = if let Some((v, 1, 0)) = active.lhs.single_var_affine()
        && let Some(ub) = idx_guard_strict_upper_bound(active, v)
    {
        (v, ub)
    } else if let Some((v, 1, 0)) = active.rhs.single_var_affine()
        && let Some(ub) = idx_guard_strict_upper_bound(active, v)
    {
        (v, ub)
    } else {
        return None;
    };
    if let Some(other_ub) = idx_guard_strict_upper_bound(other, v)
        && act_ub <= other_ub
        && matches!(other.op, CmpOp::Lt | CmpOp::Le | CmpOp::Gt | CmpOp::Ge)
    {
        return Some(true);
    }
    let neg_other = other.negated();
    if let Some(neg_ub) = idx_guard_strict_upper_bound(&neg_other, v)
        && act_ub <= neg_ub
        && matches!(neg_other.op, CmpOp::Lt | CmpOp::Le | CmpOp::Gt | CmpOp::Ge)
    {
        return Some(false);
    }
    None
}

impl fmt::Display for IdxExpr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.terms.is_empty() {
            return write!(f, "{}", self.constant);
        }
        let mut first = true;
        for (atom, &coeff) in &self.terms {
            if !first {
                if coeff >= 0 {
                    f.write_str(" + ")?;
                } else {
                    f.write_str(" - ")?;
                }
                let abs_c = coeff.unsigned_abs();
                if abs_c == 1 {
                    write!(f, "{atom}")?;
                } else {
                    write!(f, "{abs_c}*{atom}")?;
                }
            } else {
                first = false;
                if coeff == 1 {
                    write!(f, "{atom}")?;
                } else if coeff == -1 {
                    write!(f, "-{atom}")?;
                } else {
                    write!(f, "{coeff}*{atom}")?;
                }
            }
        }
        if self.constant > 0 {
            write!(f, " + {}", self.constant)?;
        } else if self.constant < 0 {
            write!(f, " - {}", self.constant.unsigned_abs())?;
        }
        Ok(())
    }
}

const fn cmp_op_rank(op: CmpOp) -> u8 {
    match op {
        CmpOp::Eq => 0,
        CmpOp::Ne => 1,
        CmpOp::Lt => 2,
        CmpOp::Le => 3,
        CmpOp::Gt => 4,
        CmpOp::Ge => 5,
    }
}

/// Integer comparison guard `lhs <op> rhs` over [`IdxExpr`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IdxGuard {
    pub lhs: IdxExpr,
    pub op: CmpOp,
    pub rhs: IdxExpr,
}

impl Ord for IdxGuard {
    fn cmp(&self, other: &Self) -> Ordering {
        self.lhs
            .cmp(&other.lhs)
            .then_with(|| cmp_op_rank(self.op).cmp(&cmp_op_rank(other.op)))
            .then_with(|| self.rhs.cmp(&other.rhs))
    }
}

impl PartialOrd for IdxGuard {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl IdxGuard {
    pub fn new(lhs: IdxExpr, op: CmpOp, rhs: IdxExpr) -> Self {
        Self { lhs, op, rhs }
    }

    pub fn from_linear_cmp(c: &LinearCmp) -> Self {
        Self {
            lhs: IdxExpr::from_linear(&c.lhs),
            op: c.op,
            rhs: IdxExpr::from_linear(&c.rhs),
        }
    }

    pub fn negated(&self) -> Self {
        Self {
            lhs: self.lhs.clone(),
            op: self.op.negate(),
            rhs: self.rhs.clone(),
        }
    }

    pub fn subst_bound(&self, bound_id: u32, repl: &IdxExpr) -> Self {
        Self {
            lhs: self.lhs.subst_bound(bound_id, repl),
            op: self.op,
            rhs: self.rhs.subst_bound(bound_id, repl),
        }
    }

    pub fn subst_var(&self, var_id: u32, repl: &IdxExpr) -> Self {
        Self {
            lhs: self.lhs.subst_var(var_id, repl),
            op: self.op,
            rhs: self.rhs.subst_var(var_id, repl),
        }
    }

    pub fn mentions_bound(&self, bound_id: u32) -> bool {
        self.lhs.mentions_bound(bound_id) || self.rhs.mentions_bound(bound_id)
    }

    /// Evaluates this guard when `lhs - rhs` is statically constant.
    pub fn eval_const(&self) -> Option<bool> {
        let diff = self.lhs.sub(&self.rhs).as_const()?;
        Some(match self.op {
            CmpOp::Eq => diff == 0,
            CmpOp::Ne => diff != 0,
            CmpOp::Lt => diff < 0,
            CmpOp::Le => diff <= 0,
            CmpOp::Gt => diff > 0,
            CmpOp::Ge => diff >= 0,
        })
    }
}

impl fmt::Display for IdxGuard {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let sym = match self.op {
            CmpOp::Eq => "==",
            CmpOp::Ne => "!=",
            CmpOp::Lt => "<",
            CmpOp::Le => "<=",
            CmpOp::Gt => ">",
            CmpOp::Ge => ">=",
        };
        write!(f, "({} {sym} {})", self.lhs, self.rhs)
    }
}

/// Exact symbolic algebraic representation of a scalar constant.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum ExactAlg {
    /// Exact value `num * 2^shift`, normalized so `num` is odd or `(num == 0 && shift == 0)`.
    Dyadic { num: i128, shift: i32 },
    /// Reduced fraction `num / den` with `den > 1`, `gcd(|num|, den) == 1`, and `den` not a power of 2.
    Rational { num: i128, den: i128 },
    /// Exact reciprocal square root `1 / sqrt(n)` for non-square positive `n`.
    InvSqrt(u32),
    /// Exact `log2(e)`.
    Log2E,
    /// Exact `ln(2)`.
    Ln2,
}

pub(super) fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a.max(1)
}

impl ExactAlg {
    pub fn normalized_dyadic(mut num: i128, mut shift: i32) -> Self {
        if num == 0 {
            return Self::Dyadic { num: 0, shift: 0 };
        }
        if num == i128::MIN {
            // `-2^127` -> `-1 * 2^(shift + 127)`.
            return Self::Dyadic {
                num: -1,
                shift: shift.saturating_add(127),
            };
        }
        let tz = num.unsigned_abs().trailing_zeros();
        if tz > 0 {
            num >>= tz;
            shift = shift.saturating_add(tz as i32);
        }
        Self::Dyadic { num, shift }
    }

    pub fn normalized_rational(mut num: i128, mut den: i128) -> Self {
        if den == 0 {
            return Self::Dyadic { num: 0, shift: 0 };
        }
        if num == 0 {
            return Self::Dyadic { num: 0, shift: 0 };
        }
        if den < 0 {
            num = num.saturating_neg();
            den = den.saturating_neg();
        }
        let g = gcd_u128(num.unsigned_abs(), den.unsigned_abs());
        if let Ok(g_i) = i128::try_from(g)
            && g_i > 1
        {
            num /= g_i;
            den /= g_i;
        }
        let u_den = den.unsigned_abs();
        if u_den.is_power_of_two() {
            let pow = u_den.trailing_zeros() as i32;
            return Self::normalized_dyadic(num, -pow);
        }
        Self::Rational { num, den }
    }

    pub fn normalized_inv_sqrt(n: u32) -> Self {
        if n == 0 {
            return Self::Dyadic { num: 0, shift: 0 };
        }
        let root = (f64::from(n).sqrt().round()) as u32;
        if root > 0 && root.checked_mul(root) == Some(n) {
            return Self::normalized_rational(1, i128::from(root));
        }
        Self::InvSqrt(n)
    }

    pub fn to_f64(&self) -> f64 {
        match self {
            Self::Dyadic { num, shift } => {
                if *num == 0 {
                    return 0.0;
                }
                scale_pow2_f64(*num as f64, *shift)
            }
            Self::Rational { num, den } => {
                if *den == 0 {
                    f64::NAN
                } else {
                    (*num as f64) / (*den as f64)
                }
            }
            Self::InvSqrt(n) => 1.0 / f64::from(*n).sqrt(),
            Self::Log2E => std::f64::consts::LOG2_E,
            Self::Ln2 => std::f64::consts::LN_2,
        }
    }

    pub fn is_zero(&self) -> bool {
        matches!(self, Self::Dyadic { num: 0, .. })
    }

    pub fn is_one(&self) -> bool {
        matches!(self, Self::Dyadic { num: 1, shift: 0 })
    }
}

fn scale_pow2_f64(mut val: f64, mut shift: i32) -> f64 {
    while shift > 1000 {
        val *= 2.0_f64.powi(1000);
        shift -= 1000;
    }
    while shift < -1000 {
        val *= 2.0_f64.powi(-1000);
        shift += 1000;
    }
    val * 2.0_f64.powi(shift)
}

impl fmt::Display for ExactAlg {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Dyadic { num, shift: 0 } => write!(f, "{num}"),
            Self::Dyadic { num, shift } => write!(f, "{num}*2^{shift}"),
            Self::Rational { num, den } => write!(f, "{num}/{den}"),
            Self::InvSqrt(n) => write!(f, "1/sqrt({n})"),
            Self::Log2E => f.write_str("log2(e)"),
            Self::Ln2 => f.write_str("ln(2)"),
        }
    }
}

/// Scalar constant carrying both exact IEEE-754 `f32` bit pattern (for `ExactBitwise`) and
/// exact symbolic algebraic identity (for `ExactAlgebraic`).
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct ScalarConst {
    pub f32_bits: u32,
    pub exact: ExactAlg,
}

impl ScalarConst {
    /// Constructs a `ScalarConst` from an IEEE-754 `f32`, preserving exact `f32_bits`
    /// (including `-0.0` vs `+0.0`) while decoding its exact dyadic rational value.
    pub fn from_f32(f: f32) -> Self {
        let bits = f.to_bits();
        let exact = match Dy::from_f32_bits(bits) {
            Some(d) => ExactAlg::normalized_dyadic(d.m, d.e as i32),
            None => ExactAlg::Dyadic { num: 0, shift: 0 },
        };
        Self {
            f32_bits: bits,
            exact,
        }
    }

    /// Constructs a `ScalarConst` from an IEEE-754 `f64`, decoding its exact dyadic value.
    pub fn from_f64(f: f64) -> Self {
        let f32_bits = (f as f32).to_bits();
        let exact = match Dy::from_f64_bits(f.to_bits()) {
            Some(d) => ExactAlg::normalized_dyadic(d.m, d.e as i32),
            None => ExactAlg::Dyadic { num: 0, shift: 0 },
        };
        Self { f32_bits, exact }
    }

    pub fn from_exact(exact: ExactAlg) -> Self {
        let f = exact.to_f64() as f32;
        let norm_f = if f == 0.0 { 0.0_f32 } else { f };
        Self {
            f32_bits: norm_f.to_bits(),
            exact,
        }
    }

    pub fn from_rational(num: i128, den: i128) -> Self {
        Self::from_exact(ExactAlg::normalized_rational(num, den))
    }

    pub fn from_int(n: i64) -> Self {
        Self::from_exact(ExactAlg::normalized_dyadic(i128::from(n), 0))
    }

    pub fn log2e() -> Self {
        Self::from_exact(ExactAlg::Log2E)
    }

    pub fn ln2() -> Self {
        Self::from_exact(ExactAlg::Ln2)
    }

    pub fn inv_sqrt(n: u32) -> Self {
        Self::from_exact(ExactAlg::normalized_inv_sqrt(n))
    }

    pub fn is_finite_f32(&self) -> bool {
        f32::from_bits(self.f32_bits).is_finite()
    }

    pub fn to_f64(&self) -> f64 {
        let f = f32::from_bits(self.f32_bits);
        if !f.is_finite() {
            return f64::from(f);
        }
        self.exact.to_f64()
    }

    pub fn is_zero(&self) -> bool {
        self.is_finite_f32() && self.exact.is_zero()
    }

    pub fn is_one(&self) -> bool {
        self.is_finite_f32() && self.exact.is_one()
    }

    /// Canonicalizes `-0.0` to `+0.0` and derives `f32_bits` deterministically from `exact`
    /// for `ExactAlgebraic` comparisons.
    pub fn canonicalize_algebraic(&self) -> Self {
        if !self.is_finite_f32() {
            return self.clone();
        }
        if self.exact.is_zero() {
            return Self::from_int(0);
        }
        Self::from_exact(self.exact.clone())
    }
}

impl fmt::Display for ScalarConst {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let fv = f32::from_bits(self.f32_bits);
        if !fv.is_finite() {
            write!(f, "{fv}")
        } else {
            write!(f, "{}", self.exact)
        }
    }
}

const fn spec_dtype_rank(dt: SpecDType) -> u8 {
    match dt {
        SpecDType::U8 => 0,
        SpecDType::U16 => 1,
        SpecDType::U32 => 2,
        SpecDType::I32 => 3,
        SpecDType::U64 => 4,
        SpecDType::F16 => 5,
        SpecDType::Bf16 => 6,
        SpecDType::F32 => 7,
        SpecDType::E4m3 => 8,
        SpecDType::E5m2 => 9,
        SpecDType::E2m1x2 => 10,
        SpecDType::Ue4m3 => 11,
        SpecDType::Ue8m0 => 12,
    }
}

/// Unary scalar mathematical operator inside [`TensorExpr`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnaryMathOp {
    Neg,
    Abs,
    Exp,
    Exp2,
    Log,
    Log2,
    Sqrt,
    Rsqrt,
    Tanh,
    Sigmoid,
    Silu,
    Gelu,
    Sin,
    Cos,
    RoundTo(SpecDType),
}

impl UnaryMathOp {
    const fn ord_key(self) -> (u8, u8) {
        match self {
            Self::Neg => (0, 0),
            Self::Abs => (1, 0),
            Self::Exp => (2, 0),
            Self::Exp2 => (3, 0),
            Self::Log => (4, 0),
            Self::Log2 => (5, 0),
            Self::Sqrt => (6, 0),
            Self::Rsqrt => (7, 0),
            Self::Tanh => (8, 0),
            Self::Sigmoid => (9, 0),
            Self::Silu => (10, 0),
            Self::Gelu => (11, 0),
            Self::Sin => (12, 0),
            Self::Cos => (13, 0),
            Self::RoundTo(dt) => (14, spec_dtype_rank(dt)),
        }
    }
}

impl Ord for UnaryMathOp {
    fn cmp(&self, other: &Self) -> Ordering {
        self.ord_key().cmp(&other.ord_key())
    }
}

impl PartialOrd for UnaryMathOp {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Binary scalar mathematical operator inside [`TensorExpr`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum BinaryMathOp {
    Add,
    Sub,
    Mul,
    Div,
    Max,
    Min,
    FloorDiv,
    Mod,
    CmpEq,
    CmpLt,
    CmpLe,
}

/// Reduction operator bound by [`TensorExpr::Reduce`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum ExprReduceKind {
    Sum,
    Max,
    Min,
    ArgMax,
}

impl ExprReduceKind {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Sum => "Sum",
            Self::Max => "MaxOver",
            Self::Min => "MinOver",
            Self::ArgMax => "ArgMaxOver",
        }
    }
}

/// Selected output port of a ranked [`TensorExpr::TopK`] expression.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum TopKOutputKind {
    Value,
    Index,
}

/// Tie-breaking order for equal values in a ranked [`TensorExpr::TopK`] expression.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum TopKTieBreak {
    /// Smaller axis index wins ties (`(a > b) || (a == b && ia < ib)` for `largest`).
    LowerIndex,
    /// Larger axis index wins ties (`(a > b) || (a == b && ia > ib)` for `largest`).
    HigherIndex,
}

/// Tag-free N-D symbolic tensor expression IR shared between PTX lifting, `OpSpec` lowering,
/// algebraic canonicalization, and dual-SMT equivalence checking.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum TensorExpr {
    Const(ScalarConst),
    ScalarParam(String),
    Load {
        buf: String,
        coords: Vec<IdxExpr>,
    },
    Unary {
        op: UnaryMathOp,
        arg: Box<TensorExpr>,
    },
    Binary {
        op: BinaryMathOp,
        lhs: Box<TensorExpr>,
        rhs: Box<TensorExpr>,
    },
    /// Explicit fused multiply-add `a * b + c` preserved distinctly for `ExactBitwise`.
    Fma {
        a: Box<TensorExpr>,
        b: Box<TensorExpr>,
        c: Box<TensorExpr>,
    },
    Ite {
        cond: Vec<IdxGuard>,
        then_val: Box<TensorExpr>,
        else_val: Box<TensorExpr>,
    },
    Reduce {
        kind: ExprReduceKind,
        bound_id: u32,
        lo: IdxExpr,
        hi: IdxExpr,
        step: i64,
        body: Box<TensorExpr>,
    },
    /// Ranked Top-K order statistic (value or axis index) over `bound_id in [lo, hi)` (step 1)
    /// selecting 0-based sorted position `rank` (`0 <= rank < k <= hi - lo`).
    TopK {
        output: TopKOutputKind,
        largest: bool,
        tie_break: TopKTieBreak,
        bound_id: u32,
        lo: IdxExpr,
        hi: IdxExpr,
        rank: IdxExpr,
        body: Box<TensorExpr>,
    },
    DequantElem {
        format: BlockQuantFormat,
        codes_buf: String,
        code_coords: Vec<IdxExpr>,
        scales_buf: String,
        scale_coords: Vec<IdxExpr>,
        tensor_scale: Option<Box<TensorExpr>>,
    },
    QuantizeCode {
        format: BlockQuantFormat,
        input: Box<TensorExpr>,
        scale: Box<TensorExpr>,
        tensor_scale: Option<Box<TensorExpr>>,
    },
    QuantizeScale {
        format: BlockQuantFormat,
        amax: Box<TensorExpr>,
        tensor_scale: Option<Box<TensorExpr>>,
    },
    /// Fail-closed marker for unliftable PTX instructions (yields `Inconclusive`, never `Proved`).
    Opaque(String),
}

impl fmt::Display for TensorExpr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Const(c) => write!(f, "{c}"),
            Self::ScalarParam(s) => write!(f, "${s}"),
            Self::Load { buf, coords } => {
                write!(f, "{buf}[")?;
                for (i, c) in coords.iter().enumerate() {
                    if i > 0 {
                        f.write_str(", ")?;
                    }
                    write!(f, "{c}")?;
                }
                f.write_str("]")
            }
            Self::Unary { op, arg } => write!(f, "{op:?}({arg})"),
            Self::Binary { op, lhs, rhs } => write!(f, "({lhs} {op:?} {rhs})"),
            Self::Fma { a, b, c } => write!(f, "fma({a}, {b}, {c})"),
            Self::Ite {
                cond,
                then_val,
                else_val,
            } => {
                f.write_str("ite(")?;
                for (i, g) in cond.iter().enumerate() {
                    if i > 0 {
                        f.write_str(" && ")?;
                    }
                    write!(f, "{g}")?;
                }
                write!(f, ", {then_val}, {else_val})")
            }
            Self::Reduce {
                kind,
                bound_id,
                lo,
                hi,
                step,
                body,
            } => write!(
                f,
                "{}(b{bound_id}={lo}..{hi} step {step}: {body})",
                kind.label()
            ),
            Self::TopK {
                output,
                largest,
                tie_break,
                bound_id,
                lo,
                hi,
                rank,
                body,
            } => {
                let kind_lbl = match output {
                    TopKOutputKind::Value => "TopKVal",
                    TopKOutputKind::Index => "TopKIdx",
                };
                let dir_lbl = if *largest { "largest" } else { "smallest" };
                let tie_lbl = match tie_break {
                    TopKTieBreak::LowerIndex => "lower",
                    TopKTieBreak::HigherIndex => "higher",
                };
                write!(
                    f,
                    "{kind_lbl}(b{bound_id}={lo}..{hi}, rank={rank}, {dir_lbl}, tie={tie_lbl}: {body})"
                )
            }
            Self::DequantElem {
                format,
                codes_buf,
                code_coords,
                scales_buf,
                scale_coords,
                tensor_scale,
            } => {
                write!(f, "Dequant::{format:?}({codes_buf}[")?;
                for (i, c) in code_coords.iter().enumerate() {
                    if i > 0 {
                        f.write_str(", ")?;
                    }
                    write!(f, "{c}")?;
                }
                write!(f, "], {scales_buf}[")?;
                for (i, c) in scale_coords.iter().enumerate() {
                    if i > 0 {
                        f.write_str(", ")?;
                    }
                    write!(f, "{c}")?;
                }
                if let Some(ts) = tensor_scale {
                    write!(f, "], ts={ts})")
                } else {
                    f.write_str("])")
                }
            }
            Self::QuantizeCode {
                format,
                input,
                scale,
                tensor_scale,
            } => {
                if let Some(ts) = tensor_scale {
                    write!(f, "QuantizeCode::{format:?}({input}, {scale}, ts={ts})")
                } else {
                    write!(f, "QuantizeCode::{format:?}({input}, {scale})")
                }
            }
            Self::QuantizeScale {
                format,
                amax,
                tensor_scale,
            } => {
                if let Some(ts) = tensor_scale {
                    write!(f, "QuantizeScale::{format:?}({amax}, ts={ts})")
                } else {
                    write!(f, "QuantizeScale::{format:?}({amax})")
                }
            }
            Self::Opaque(msg) => write!(f, "Opaque({msg})"),
        }
    }
}

/// Global store kind recorded during PTX functional lifting.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum StoreOp {
    Write,
    AtomicAdd,
}

/// Symbolic global store record lifted from PTX for equivalence checking against `OpSpec`.
#[derive(Debug, PartialEq, Eq)]
pub struct RecordedStore {
    pub(super) execution: Option<super::lift::StoreExecution>,
    pub dst_coords: Vec<LinearExpr>,
    pub store_guards: Vec<LinearCmp>,
    pub op: StoreOp,
    pub val: TensorExpr,
    pub line: u32,
    pub width_elems: u32,
}

impl Clone for RecordedStore {
    fn clone(&self) -> Self {
        Self {
            execution: self.execution.clone(),
            dst_coords: self.dst_coords.iter().map(LinearExpr::duplicate).collect(),
            store_guards: self.store_guards.iter().map(LinearCmp::duplicate).collect(),
            op: self.op,
            val: self.val.clone(),
            line: self.line,
            width_elems: self.width_elems,
        }
    }
}

// --- Pure structural constructors (preserve exact AST for `ExactBitwise`) ---

pub fn expr_add(lhs: TensorExpr, rhs: TensorExpr) -> TensorExpr {
    TensorExpr::Binary {
        op: BinaryMathOp::Add,
        lhs: Box::new(lhs),
        rhs: Box::new(rhs),
    }
}

pub fn expr_sub(lhs: TensorExpr, rhs: TensorExpr) -> TensorExpr {
    TensorExpr::Binary {
        op: BinaryMathOp::Sub,
        lhs: Box::new(lhs),
        rhs: Box::new(rhs),
    }
}

pub fn expr_mul(lhs: TensorExpr, rhs: TensorExpr) -> TensorExpr {
    TensorExpr::Binary {
        op: BinaryMathOp::Mul,
        lhs: Box::new(lhs),
        rhs: Box::new(rhs),
    }
}

pub fn expr_div(lhs: TensorExpr, rhs: TensorExpr) -> TensorExpr {
    TensorExpr::Binary {
        op: BinaryMathOp::Div,
        lhs: Box::new(lhs),
        rhs: Box::new(rhs),
    }
}

pub fn expr_binary(op: BinaryMathOp, lhs: TensorExpr, rhs: TensorExpr) -> TensorExpr {
    TensorExpr::Binary {
        op,
        lhs: Box::new(lhs),
        rhs: Box::new(rhs),
    }
}

pub fn expr_fma(a: TensorExpr, b: TensorExpr, c: TensorExpr) -> TensorExpr {
    TensorExpr::Fma {
        a: Box::new(a),
        b: Box::new(b),
        c: Box::new(c),
    }
}

pub fn expr_unary(op: UnaryMathOp, arg: TensorExpr) -> TensorExpr {
    TensorExpr::Unary {
        op,
        arg: Box::new(arg),
    }
}

pub fn expr_neg(arg: TensorExpr) -> TensorExpr {
    expr_unary(UnaryMathOp::Neg, arg)
}

/// Capture-respecting substitution of bound variable `bound_id -> repl` throughout `expr`.
pub fn subst_bound(expr: &TensorExpr, bound_id: u32, repl: &IdxExpr) -> TensorExpr {
    match expr {
        TensorExpr::Const(_) | TensorExpr::ScalarParam(_) | TensorExpr::Opaque(_) => expr.clone(),
        TensorExpr::Load { buf, coords } => TensorExpr::Load {
            buf: buf.clone(),
            coords: coords
                .iter()
                .map(|c| c.subst_bound(bound_id, repl))
                .collect(),
        },
        TensorExpr::Unary { op, arg } => TensorExpr::Unary {
            op: *op,
            arg: Box::new(subst_bound(arg, bound_id, repl)),
        },
        TensorExpr::Binary { op, lhs, rhs } => TensorExpr::Binary {
            op: *op,
            lhs: Box::new(subst_bound(lhs, bound_id, repl)),
            rhs: Box::new(subst_bound(rhs, bound_id, repl)),
        },
        TensorExpr::Fma { a, b, c } => TensorExpr::Fma {
            a: Box::new(subst_bound(a, bound_id, repl)),
            b: Box::new(subst_bound(b, bound_id, repl)),
            c: Box::new(subst_bound(c, bound_id, repl)),
        },
        TensorExpr::Ite {
            cond,
            then_val,
            else_val,
        } => TensorExpr::Ite {
            cond: cond.iter().map(|g| g.subst_bound(bound_id, repl)).collect(),
            then_val: Box::new(subst_bound(then_val, bound_id, repl)),
            else_val: Box::new(subst_bound(else_val, bound_id, repl)),
        },
        TensorExpr::Reduce {
            kind,
            bound_id: bid,
            lo,
            hi,
            step,
            body,
        } => TensorExpr::Reduce {
            kind: *kind,
            bound_id: *bid,
            lo: lo.subst_bound(bound_id, repl),
            hi: hi.subst_bound(bound_id, repl),
            step: *step,
            body: if *bid == bound_id {
                body.clone()
            } else {
                Box::new(subst_bound(body, bound_id, repl))
            },
        },
        TensorExpr::TopK {
            output,
            largest,
            tie_break,
            bound_id: bid,
            lo,
            hi,
            rank,
            body,
        } => TensorExpr::TopK {
            output: *output,
            largest: *largest,
            tie_break: *tie_break,
            bound_id: *bid,
            lo: lo.subst_bound(bound_id, repl),
            hi: hi.subst_bound(bound_id, repl),
            rank: rank.subst_bound(bound_id, repl),
            body: if *bid == bound_id {
                body.clone()
            } else {
                Box::new(subst_bound(body, bound_id, repl))
            },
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
                .map(|c| c.subst_bound(bound_id, repl))
                .collect(),
            scales_buf: scales_buf.clone(),
            scale_coords: scale_coords
                .iter()
                .map(|c| c.subst_bound(bound_id, repl))
                .collect(),
            tensor_scale: tensor_scale
                .as_ref()
                .map(|ts| Box::new(subst_bound(ts, bound_id, repl))),
        },
        TensorExpr::QuantizeCode {
            format,
            input,
            scale,
            tensor_scale,
        } => TensorExpr::QuantizeCode {
            format: *format,
            input: Box::new(subst_bound(input, bound_id, repl)),
            scale: Box::new(subst_bound(scale, bound_id, repl)),
            tensor_scale: tensor_scale
                .as_ref()
                .map(|ts| Box::new(subst_bound(ts, bound_id, repl))),
        },
        TensorExpr::QuantizeScale {
            format,
            amax,
            tensor_scale,
        } => TensorExpr::QuantizeScale {
            format: *format,
            amax: Box::new(subst_bound(amax, bound_id, repl)),
            tensor_scale: tensor_scale
                .as_ref()
                .map(|ts| Box::new(subst_bound(ts, bound_id, repl))),
        },
    }
}

/// Substitutes symbolic `Var(var_id) -> repl` throughout `expr`.
pub fn subst_var(expr: &TensorExpr, var_id: u32, repl: &IdxExpr) -> TensorExpr {
    match expr {
        TensorExpr::Const(_) | TensorExpr::ScalarParam(_) | TensorExpr::Opaque(_) => expr.clone(),
        TensorExpr::Load { buf, coords } => TensorExpr::Load {
            buf: buf.clone(),
            coords: coords.iter().map(|c| c.subst_var(var_id, repl)).collect(),
        },
        TensorExpr::Unary { op, arg } => TensorExpr::Unary {
            op: *op,
            arg: Box::new(subst_var(arg, var_id, repl)),
        },
        TensorExpr::Binary { op, lhs, rhs } => TensorExpr::Binary {
            op: *op,
            lhs: Box::new(subst_var(lhs, var_id, repl)),
            rhs: Box::new(subst_var(rhs, var_id, repl)),
        },
        TensorExpr::Fma { a, b, c } => TensorExpr::Fma {
            a: Box::new(subst_var(a, var_id, repl)),
            b: Box::new(subst_var(b, var_id, repl)),
            c: Box::new(subst_var(c, var_id, repl)),
        },
        TensorExpr::Ite {
            cond,
            then_val,
            else_val,
        } => {
            let mut rem_cond = Vec::with_capacity(cond.len());
            for g in cond {
                let sg = g.subst_var(var_id, repl);
                match sg.eval_const() {
                    Some(false) => return subst_var(else_val, var_id, repl),
                    Some(true) => {}
                    None => rem_cond.push(sg),
                }
            }
            if rem_cond.is_empty() {
                return subst_var(then_val, var_id, repl);
            }
            TensorExpr::Ite {
                cond: rem_cond,
                then_val: Box::new(subst_var(then_val, var_id, repl)),
                else_val: Box::new(subst_var(else_val, var_id, repl)),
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
            lo: lo.subst_var(var_id, repl),
            hi: hi.subst_var(var_id, repl),
            step: *step,
            body: Box::new(subst_var(body, var_id, repl)),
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
            lo: lo.subst_var(var_id, repl),
            hi: hi.subst_var(var_id, repl),
            rank: rank.subst_var(var_id, repl),
            body: Box::new(subst_var(body, var_id, repl)),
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
                .map(|c| c.subst_var(var_id, repl))
                .collect(),
            scales_buf: scales_buf.clone(),
            scale_coords: scale_coords
                .iter()
                .map(|c| c.subst_var(var_id, repl))
                .collect(),
            tensor_scale: tensor_scale
                .as_ref()
                .map(|ts| Box::new(subst_var(ts, var_id, repl))),
        },
        TensorExpr::QuantizeCode {
            format,
            input,
            scale,
            tensor_scale,
        } => TensorExpr::QuantizeCode {
            format: *format,
            input: Box::new(subst_var(input, var_id, repl)),
            scale: Box::new(subst_var(scale, var_id, repl)),
            tensor_scale: tensor_scale
                .as_ref()
                .map(|ts| Box::new(subst_var(ts, var_id, repl))),
        },
        TensorExpr::QuantizeScale {
            format,
            amax,
            tensor_scale,
        } => TensorExpr::QuantizeScale {
            format: *format,
            amax: Box::new(subst_var(amax, var_id, repl)),
            tensor_scale: tensor_scale
                .as_ref()
                .map(|ts| Box::new(subst_var(ts, var_id, repl))),
        },
    }
}

/// Returns `true` iff `bound_id` occurs free inside `expr`.
pub fn mentions_bound(expr: &TensorExpr, bound_id: u32) -> bool {
    match expr {
        TensorExpr::Const(_) | TensorExpr::ScalarParam(_) | TensorExpr::Opaque(_) => false,
        TensorExpr::Load { coords, .. } => coords.iter().any(|c| c.mentions_bound(bound_id)),
        TensorExpr::Unary { arg, .. } => mentions_bound(arg, bound_id),
        TensorExpr::Binary { lhs, rhs, .. } => {
            mentions_bound(lhs, bound_id) || mentions_bound(rhs, bound_id)
        }
        TensorExpr::Fma { a, b, c } => {
            mentions_bound(a, bound_id)
                || mentions_bound(b, bound_id)
                || mentions_bound(c, bound_id)
        }
        TensorExpr::Ite {
            cond,
            then_val,
            else_val,
        } => {
            cond.iter().any(|g| g.mentions_bound(bound_id))
                || mentions_bound(then_val, bound_id)
                || mentions_bound(else_val, bound_id)
        }
        TensorExpr::Reduce {
            bound_id: bid,
            lo,
            hi,
            body,
            ..
        } => {
            lo.mentions_bound(bound_id)
                || hi.mentions_bound(bound_id)
                || (*bid != bound_id && mentions_bound(body, bound_id))
        }
        TensorExpr::TopK {
            bound_id: bid,
            lo,
            hi,
            rank,
            body,
            ..
        } => {
            lo.mentions_bound(bound_id)
                || hi.mentions_bound(bound_id)
                || rank.mentions_bound(bound_id)
                || (*bid != bound_id && mentions_bound(body, bound_id))
        }
        TensorExpr::DequantElem {
            code_coords,
            scale_coords,
            tensor_scale,
            ..
        } => {
            code_coords.iter().any(|c| c.mentions_bound(bound_id))
                || scale_coords.iter().any(|c| c.mentions_bound(bound_id))
                || tensor_scale
                    .as_deref()
                    .is_some_and(|ts| mentions_bound(ts, bound_id))
        }
        TensorExpr::QuantizeCode {
            input,
            scale,
            tensor_scale,
            ..
        } => {
            mentions_bound(input, bound_id)
                || mentions_bound(scale, bound_id)
                || tensor_scale
                    .as_deref()
                    .is_some_and(|ts| mentions_bound(ts, bound_id))
        }
        TensorExpr::QuantizeScale {
            amax, tensor_scale, ..
        } => {
            mentions_bound(amax, bound_id)
                || tensor_scale
                    .as_deref()
                    .is_some_and(|ts| mentions_bound(ts, bound_id))
        }
    }
}

/// Returns the first `Opaque` reason encountered in `expr`, if any.
pub fn has_opaque(expr: &TensorExpr) -> Option<&str> {
    match expr {
        TensorExpr::Opaque(msg) => Some(msg.as_str()),
        TensorExpr::Const(_) | TensorExpr::ScalarParam(_) | TensorExpr::Load { .. } => None,
        TensorExpr::Unary { arg, .. } => has_opaque(arg),
        TensorExpr::Binary { lhs, rhs, .. } => has_opaque(lhs).or_else(|| has_opaque(rhs)),
        TensorExpr::Fma { a, b, c } => has_opaque(a)
            .or_else(|| has_opaque(b))
            .or_else(|| has_opaque(c)),
        TensorExpr::Ite {
            then_val, else_val, ..
        } => has_opaque(then_val).or_else(|| has_opaque(else_val)),
        TensorExpr::Reduce { body, .. } | TensorExpr::TopK { body, .. } => has_opaque(body),
        TensorExpr::DequantElem { tensor_scale, .. } => {
            tensor_scale.as_deref().and_then(has_opaque)
        }
        TensorExpr::QuantizeCode {
            input,
            scale,
            tensor_scale,
            ..
        } => has_opaque(input)
            .or_else(|| has_opaque(scale))
            .or_else(|| tensor_scale.as_deref().and_then(has_opaque)),
        TensorExpr::QuantizeScale {
            amax, tensor_scale, ..
        } => has_opaque(amax).or_else(|| tensor_scale.as_deref().and_then(has_opaque)),
    }
}

/// Returns true iff `e` structurally references symbolic variable `var_id` anywhere inside its
/// load coordinates, guards, reduction bounds, or nested sub-expressions.
pub(super) fn expr_mentions_var(e: &TensorExpr, var_id: u32) -> bool {
    let idx_has = |idx: &IdxExpr| {
        let mut s = BTreeSet::new();
        idx.collect_vars(&mut s);
        s.contains(&var_id)
    };
    match e {
        TensorExpr::Const(_) | TensorExpr::ScalarParam(_) | TensorExpr::Opaque(_) => false,
        TensorExpr::Load { coords, .. } => coords.iter().any(idx_has),
        TensorExpr::Unary { arg, .. } => expr_mentions_var(arg, var_id),
        TensorExpr::Binary { lhs, rhs, .. } => {
            expr_mentions_var(lhs, var_id) || expr_mentions_var(rhs, var_id)
        }
        TensorExpr::Fma { a, b, c } => {
            expr_mentions_var(a, var_id)
                || expr_mentions_var(b, var_id)
                || expr_mentions_var(c, var_id)
        }
        TensorExpr::Ite {
            cond,
            then_val,
            else_val,
        } => {
            cond.iter().any(|g| idx_has(&g.lhs) || idx_has(&g.rhs))
                || expr_mentions_var(then_val, var_id)
                || expr_mentions_var(else_val, var_id)
        }
        TensorExpr::Reduce { lo, hi, body, .. } => {
            idx_has(lo) || idx_has(hi) || expr_mentions_var(body, var_id)
        }
        TensorExpr::TopK {
            lo, hi, rank, body, ..
        } => idx_has(lo) || idx_has(hi) || idx_has(rank) || expr_mentions_var(body, var_id),
        TensorExpr::DequantElem {
            code_coords,
            scale_coords,
            tensor_scale,
            ..
        } => {
            code_coords.iter().any(idx_has)
                || scale_coords.iter().any(idx_has)
                || tensor_scale
                    .as_deref()
                    .is_some_and(|ts| expr_mentions_var(ts, var_id))
        }
        TensorExpr::QuantizeCode {
            input,
            scale,
            tensor_scale,
            ..
        } => {
            expr_mentions_var(input, var_id)
                || expr_mentions_var(scale, var_id)
                || tensor_scale
                    .as_deref()
                    .is_some_and(|ts| expr_mentions_var(ts, var_id))
        }
        TensorExpr::QuantizeScale {
            amax, tensor_scale, ..
        } => {
            expr_mentions_var(amax, var_id)
                || tensor_scale
                    .as_deref()
                    .is_some_and(|ts| expr_mentions_var(ts, var_id))
        }
    }
}

/// Verifies that an XOR-swizzled shared-memory access's `swizzle_row` matches
/// `floor(rel_bytes / div_bytes) mod (1 << B)` for the active [`SwizzleKind`].
pub(super) fn swizzle_row_matches_div(
    swizzle: verikernel_core::ir::SwizzleKind,
    rel_bytes: &IdxExpr,
    div_bytes: i64,
    swizzle_row: Option<&IdxExpr>,
    vars: &VarTable,
) -> bool {
    let row_mod: i64 = match swizzle {
        verikernel_core::ir::SwizzleKind::Linear | verikernel_core::ir::SwizzleKind::Pad16B => {
            return true;
        }
        verikernel_core::ir::SwizzleKind::Xor32B => 2,
        verikernel_core::ir::SwizzleKind::Xor64B => 4,
        verikernel_core::ir::SwizzleKind::Xor128B => 8,
    };
    if div_bytes <= 0 {
        return false;
    }
    let Some(sw_row) = swizzle_row else {
        return false;
    };
    let expected = rel_bytes
        .normalize_atomic(vars)
        .floor_div_with_vars(div_bytes, vars);
    let actual = sw_row.normalize_atomic(vars);
    let diff = expected.sub(&actual);
    if diff.constant.rem_euclid(row_mod) != 0 {
        return false;
    }
    diff.terms.iter().all(|(atom, &c)| {
        if c.rem_euclid(row_mod) == 0 {
            return true;
        }
        if let IdxAtom::Var(v) = atom
            && let Some(m) = vars.get(*v).and_then(|vi| vi.multiple_of)
            && m > 1
            && c.saturating_mul(m).rem_euclid(row_mod) == 0
        {
            return true;
        }
        false
    })
}

/// Verifies that an XOR-swizzled shared-memory access's `swizzle_row` matches NVIDIA's hardware
/// TMA `Swizzle<B, 4, 3>` 128-byte row-atom bijection `((off - smem_base) / 128) mod (1 << B)`.
pub(super) fn tma_swizzle_row_matches(
    swizzle: verikernel_core::ir::SwizzleKind,
    off: &IdxExpr,
    smem_base: &IdxExpr,
    swizzle_row: Option<&IdxExpr>,
    vars: &VarTable,
) -> bool {
    swizzle_row_matches_div(swizzle, &off.sub(smem_base), 128, swizzle_row, vars)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn idx_floor_div_mod_and_recombine() {
        let x = IdxExpr::var(0);
        let q = x.floor_div(16);
        let r = x.floor_mod(16);
        assert_eq!(q.scale(16).add(&r), x);

        let tiled = IdxExpr::var(1).scale(16).add(&IdxExpr::constant(7));
        assert_eq!(tiled.floor_div(16), IdxExpr::var(1));
        assert_eq!(tiled.floor_mod(16), IdxExpr::constant(7));

        let neg = IdxExpr::var(1).scale(4).add(&IdxExpr::constant(-1));
        assert_eq!(
            neg.floor_div(4),
            IdxExpr::var(1).add(&IdxExpr::constant(-1))
        );
        assert_eq!(neg.floor_mod(4), IdxExpr::constant(3));

        // Nested floor division: floordiv(floordiv(x, 4), 8) == floordiv(x, 32).
        assert_eq!(x.floor_div(4).floor_div(8), x.floor_div(32));
    }

    #[test]
    fn scalar_const_dyadic_rational_and_signed_zero() {
        let p0 = ScalarConst::from_f32(0.0);
        let n0 = ScalarConst::from_f32(-0.0);
        assert_ne!(p0.f32_bits, n0.f32_bits);
        assert_ne!(p0, n0);
        assert_eq!(p0.canonicalize_algebraic(), n0.canonicalize_algebraic());

        let half_f = ScalarConst::from_f32(0.5);
        let half_r = ScalarConst::from_rational(1, 2);
        assert_eq!(half_f, half_r);
        assert_eq!(half_f.exact, ExactAlg::Dyadic { num: 1, shift: -1 });

        // Perfect-square InvSqrt reduces to exact dyadic/rational.
        assert_eq!(ScalarConst::inv_sqrt(64), ScalarConst::from_f32(0.125));
        assert_eq!(ScalarConst::inv_sqrt(128).exact, ExactAlg::InvSqrt(128));
    }

    #[test]
    fn subst_bound_respects_shadowing() {
        let inner = TensorExpr::Reduce {
            kind: ExprReduceKind::Sum,
            bound_id: 0,
            lo: IdxExpr::bound(0),
            hi: IdxExpr::constant(8),
            step: 1,
            body: Box::new(TensorExpr::Load {
                buf: "a".into(),
                coords: vec![IdxExpr::bound(0)],
            }),
        };
        let substituted = subst_bound(&inner, 0, &IdxExpr::var(5));
        let TensorExpr::Reduce {
            kind: ExprReduceKind::Sum,
            lo,
            body,
            ..
        } = substituted
        else {
            panic!("expected Sum");
        };
        assert_eq!(lo, IdxExpr::var(5));
        assert_eq!(
            *body,
            TensorExpr::Load {
                buf: "a".into(),
                coords: vec![IdxExpr::bound(0)],
            }
        );
    }
}
