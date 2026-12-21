//! Verified domain-bounded symbolic dimensions, scalar parameters (`CoreParamKind::ScalarDim`)
//! and symbolic `DimExpr` grid bounds, wired to `sym_int`, `linear`, `index`, `partition`, and `farkas`.
use crate::index::checked_div_rem_euclid_i64;
use crate::lifting::*;
use crate::linear::*;
use crate::partition::*;
use crate::sym_int::*;
use verikernel_model::ir::{KernelInst, KernelProgram, KernelStmt, SpecialReg};
use verikernel_model::launch::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::{DimBound, Extent, OpSpec, Storage};
use vstd::arithmetic::div_mod::*;
use vstd::arithmetic::mul::*;
use vstd::prelude::*;

verus! {

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SymbolicDomainError {
    InvalidDimBound { dim_id: usize },
    InvalidScalarDecl { index: usize },
    InvalidGridExpr { axis: usize },
    InvalidBlock { axis: usize },
    InvalidExtent { buffer: usize, axis: usize },
    InvalidParamAbi { index: usize },
    ParameterAreaLimit,
    InvalidParamLoad { site_id: u32, param_id: u32 },
    Unsupported,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct GridBounds {
    pub min_ctas: u64,
    pub max_ctas: u64,
    pub min_threads: u64,
    pub max_threads: u64,
}

#[derive(Debug, PartialEq, Eq)]
pub struct SymbolicSummary {
    pub dim_bounds: Vec<VarIntervalBound>,
    pub grid: GridBounds,
    pub buffer_bounds: Vec<(u64, u64)>,
}

pub open spec fn dim_env_valid(dims: Seq<DimBound>, env: spec_fn(u32) -> int) -> bool {
    forall|i: int|
        0 <= i < dims.len() && i <= u32::MAX ==> {
            let d = #[trigger] dims[i];
            &&& d.multiple_of > 0
            &&& d.min <= env(i as u32) <= d.max
            &&& env(i as u32) % (d.multiple_of as int) == 0
        }
}

pub open spec fn dim_bounds_satisfiable(dims: Seq<DimBound>) -> bool {
    exists|env: spec_fn(u32) -> int| dim_env_valid(dims, env)
}

pub open spec fn grid_expr_valid(dims: Seq<DimBound>, l: &CoreLaunch, g: GridBounds) -> bool {
    &&& 1 <= g.min_ctas <= g.max_ctas <= 2_147_483_647
    &&& 1 <= l.block[0] <= 1024
    &&& l.block[1] == 1 && l.block[2] == 1
    &&& g.min_threads == g.min_ctas * l.block[0]
    &&& g.max_threads == g.max_ctas * l.block[0]
    &&& forall|env: spec_fn(u32) -> int|
        dim_env_valid(dims, env) ==> {
            let ctas = #[trigger] spec_eval_dim_expr(l.grid[0], env);
            &&& g.min_ctas <= ctas <= g.max_ctas
            &&& spec_eval_dim_expr(l.grid[1], env) == 1
            &&& spec_eval_dim_expr(l.grid[2], env) == 1
        }
}

pub open spec fn extent_bounds_valid(dims: Seq<DimBound>, ext: Extent, lo: u64, hi: u64) -> bool {
    &&& 1 <= lo <= hi <= 4_294_967_296
    &&& forall|env: spec_fn(u32) -> int|
        dim_env_valid(dims, env) ==> lo <= #[trigger] extent(ext, env) <= hi
}

fn first_multiple(min: u64, m: u64) -> (out: Option<u64>)
    requires
        m > 0,
    ensures
        out is Some ==> {
            let v = out->Some_0 as int;
            &&& min <= v
            &&& v % (m as int) == 0
        },
{
    let rem = min % m;
    if rem == 0 {
        return Some(min);
    }
    let add = m - rem;
    let v = min.checked_add(add)?;
    proof {
        lemma_fundamental_div_mod(min as int, m as int);
        lemma_mod_bound(min as int, m as int);
        let q = min as int / m as int;
        assert(v as int == (q + 1) * (m as int)) by (nonlinear_arith)
            requires
                min as int == (m as int) * q + rem as int,
                add as int == m as int - rem as int,
                v as int == min as int + add as int,
        ;
        lemma_fundamental_div_mod_converse(v as int, m as int, q + 1, 0);
    }
    Some(v)
}

/// Validate every `DimBound`: non-empty, bounded within `u32`, `multiple_of > 0`,
/// and admitting at least one aligned integer witness in `[min, max]`.
pub fn check_dim_bounds(dims: &Vec<DimBound>) -> (out: Result<
    Vec<VarIntervalBound>,
    SymbolicDomainError,
>)
    ensures
        out is Ok ==> {
            let bounds = out->Ok_0@;
            &&& bounds.len() == dims@.len()
            &&& dim_bounds_satisfiable(dims@)
            &&& forall|i: int|
                0 <= i < dims@.len() ==> {
                    let d = #[trigger] dims@[i];
                    let b = bounds[i];
                    &&& d.multiple_of > 0
                    &&& d.min <= d.max <= u32::MAX
                    &&& b.var_id == i
                    &&& b.lo == d.min
                    &&& b.hi == d.max
                }
            &&& forall|env: spec_fn(u32) -> int| #[trigger]
                dim_env_valid(dims@, env) ==> vars_within_bounds(env, bounds)
        },
{
    if dims.len() > u32::MAX as usize {
        return Err(SymbolicDomainError::InvalidDimBound { dim_id: 0 });
    }
    let mut has_large = false;
    let mut bounds: Vec<VarIntervalBound> = Vec::with_capacity(dims.len());
    let mut witnesses: Vec<u64> = Vec::with_capacity(dims.len());
    let mut i = 0usize;
    while i < dims.len()
        invariant
            i <= dims@.len() <= u32::MAX,
            !has_large ==> bounds@.len() == i && witnesses@.len() == i,
            !has_large ==> forall|k: int|
                0 <= k < i ==> {
                    let d = #[trigger] dims@[k];
                    let b = bounds@[k];
                    let w = witnesses@[k];
                    &&& d.multiple_of > 0
                    &&& d.min <= d.max <= u32::MAX
                    &&& d.min <= w <= d.max
                    &&& (w as int) % (d.multiple_of as int) == 0
                    &&& b.var_id == k
                    &&& b.lo == d.min
                    &&& b.hi == d.max
                },
        decreases dims.len() - i,
    {
        let d = dims[i];
        if d.multiple_of == 0 || d.min > d.max {
            return Err(SymbolicDomainError::InvalidDimBound { dim_id: i });
        }
        let Some(w) = first_multiple(d.min, d.multiple_of) else {
            return Err(SymbolicDomainError::InvalidDimBound { dim_id: i });
        };
        if w > d.max {
            return Err(SymbolicDomainError::InvalidDimBound { dim_id: i });
        }
        if d.max > u32::MAX as u64 {
            has_large = true;
        } else if !has_large {
            bounds.push(
                VarIntervalBound {
                    var_id: i as u32,
                    lo: d.min as i64,
                    hi: d.max as i64,
                    scope: VarScope::WorldUniform,
                },
            );
            witnesses.push(w);
        }
        i += 1;
    }
    if has_large {
        return Err(SymbolicDomainError::Unsupported);
    }
    proof {
        let env = |id: u32|
            if (id as int) < witnesses@.len() {
                witnesses@[id as int] as int
            } else {
                0int
            };
        assert(dim_env_valid(dims@, env));
        assert(dim_bounds_satisfiable(dims@));
        assert forall|e: spec_fn(u32) -> int| dim_env_valid(dims@, e) implies vars_within_bounds(
            e,
            bounds@,
        ) by {
            assert forall|k: int| 0 <= k < bounds@.len() implies {
                let b = #[trigger] bounds@[k];
                b.lo <= e(b.var_id) <= b.hi
            } by {
                assert(dims@[k].min <= e(k as u32) <= dims@[k].max);
            }
        }
    }
    Ok(bounds)
}

fn eval_dim_expr_interval(dims: &Vec<DimBound>, expr: DimExpr, axis: usize) -> (out: Result<
    (u64, u64),
    SymbolicDomainError,
>)
    ensures
        out is Ok ==> {
            let (lo, hi) = out->Ok_0;
            &&& lo <= hi
            &&& match expr {
                DimExpr::Const { val } => lo == val && hi == val,
                DimExpr::Dim { dim_id } => dim_id < dims@.len() && hi == dims@[dim_id as int].max,
                DimExpr::DivConst { dim_id, divisor } => dim_id < dims@.len() && divisor > 0 && hi
                    == dims@[dim_id as int].max / divisor,
                DimExpr::CdivConst { dim_id, divisor } => dim_id < dims@.len() && divisor > 0 && hi
                    == (dims@[dim_id as int].max as int + divisor as int - 1) / (divisor as int),
            }
            &&& forall|env: spec_fn(u32) -> int|
                dim_env_valid(dims@, env) ==> lo <= #[trigger] spec_eval_dim_expr(expr, env) <= hi
        },
{
    match expr {
        DimExpr::Const { val } => Ok((val, val)),
        DimExpr::Dim { dim_id } => {
            let idx = dim_id as usize;
            if idx >= dims.len() {
                return Err(SymbolicDomainError::InvalidGridExpr { axis });
            }
            let d = dims[idx];
            if d.multiple_of == 0 || d.min > d.max {
                return Err(SymbolicDomainError::InvalidDimBound { dim_id: idx });
            }
            if d.max > u32::MAX as u64 {
                return Err(SymbolicDomainError::Unsupported);
            }
            Ok((d.min, d.max))
        },
        DimExpr::DivConst { dim_id, divisor } => {
            let idx = dim_id as usize;
            if divisor == 0 || idx >= dims.len() {
                return Err(SymbolicDomainError::InvalidGridExpr { axis });
            }
            let d = dims[idx];
            if d.multiple_of == 0 || d.min > d.max {
                return Err(SymbolicDomainError::InvalidDimBound { dim_id: idx });
            }
            if d.max > u32::MAX as u64 {
                return Err(SymbolicDomainError::Unsupported);
            }
            let lo = d.min / divisor;
            let hi = d.max / divisor;
            proof {
                lemma_div_is_ordered(d.min as int, d.max as int, divisor as int);
                assert forall|env: spec_fn(u32) -> int| dim_env_valid(dims@, env) implies lo
                    <= #[trigger] spec_eval_dim_expr(expr, env) <= hi by {
                    let v = env(dim_id);
                    assert(d.min <= v <= d.max);
                    lemma_div_is_ordered(d.min as int, v, divisor as int);
                    lemma_div_is_ordered(v, d.max as int, divisor as int);
                }
            }
            Ok((lo, hi))
        },
        DimExpr::CdivConst { dim_id, divisor } => {
            let idx = dim_id as usize;
            if divisor == 0 || idx >= dims.len() {
                return Err(SymbolicDomainError::InvalidGridExpr { axis });
            }
            let d = dims[idx];
            if d.multiple_of == 0 || d.min > d.max {
                return Err(SymbolicDomainError::InvalidDimBound { dim_id: idx });
            }
            if d.max > u32::MAX as u64 {
                return Err(SymbolicDomainError::Unsupported);
            }
            let bump = divisor - 1;
            let Some(num_lo) = d.min.checked_add(bump) else {
                return Err(SymbolicDomainError::InvalidGridExpr { axis });
            };
            let Some(num_hi) = d.max.checked_add(bump) else {
                return Err(SymbolicDomainError::InvalidGridExpr { axis });
            };
            let lo = num_lo / divisor;
            let hi = num_hi / divisor;
            proof {
                lemma_div_is_ordered(num_lo as int, num_hi as int, divisor as int);
                assert forall|env: spec_fn(u32) -> int| dim_env_valid(dims@, env) implies lo
                    <= #[trigger] spec_eval_dim_expr(expr, env) <= hi by {
                    let v = env(dim_id);
                    assert(d.min <= v <= d.max);
                    lemma_div_is_ordered(num_lo as int, v + bump as int, divisor as int);
                    lemma_div_is_ordered(v + bump as int, num_hi as int, divisor as int);
                }
            }
            Ok((lo, hi))
        },
    }
}

/// Validate a 1D symbolic `DimExpr` launch grid against `dims` for all legal valuations.
pub fn check_grid_expr(dims: &Vec<DimBound>, l: &CoreLaunch) -> (out: Result<
    GridBounds,
    SymbolicDomainError,
>)
    ensures
        out is Ok ==> {
            let g = out->Ok_0;
            &&& grid_expr_valid(dims@, l, g)
            &&& match l.grid[0] {
                DimExpr::Const { val } => g.max_ctas == val,
                DimExpr::Dim { dim_id } => dim_id < dims@.len() && g.max_ctas
                    == dims@[dim_id as int].max,
                DimExpr::DivConst { dim_id, divisor } => dim_id < dims@.len() && divisor > 0
                    && g.max_ctas == dims@[dim_id as int].max / divisor,
                DimExpr::CdivConst { dim_id, divisor } => dim_id < dims@.len() && divisor > 0
                    && g.max_ctas == (dims@[dim_id as int].max as int + divisor as int - 1) / (
                divisor as int),
            }
        },
{
    let b = l.block[0] as u64;
    let by = l.block[1] as u64;
    let bz = l.block[2] as u64;
    if b == 0 || b > 1024 {
        return Err(SymbolicDomainError::InvalidBlock { axis: 0 });
    }
    if by == 0 || by > 1024 {
        return Err(SymbolicDomainError::InvalidBlock { axis: 1 });
    }
    if bz == 0 || bz > 64 {
        return Err(SymbolicDomainError::InvalidBlock { axis: 2 });
    }
    let max_cta = crate::profile::hw_profile(l.target_arch).caps.max_threads_per_cta as u64;
    let Some(bxy) = b.checked_mul(by) else {
        return Err(SymbolicDomainError::InvalidBlock { axis: 0 });
    };
    let Some(bxyz) = bxy.checked_mul(bz) else {
        return Err(SymbolicDomainError::InvalidBlock { axis: 0 });
    };
    if bxyz > max_cta {
        return Err(SymbolicDomainError::InvalidBlock { axis: 0 });
    }
    let (min_ctas, max_ctas) = eval_dim_expr_interval(dims, l.grid[0], 0)?;
    if min_ctas == 0 || max_ctas > 2_147_483_647 {
        return Err(SymbolicDomainError::InvalidGridExpr { axis: 0 });
    }
    let (lo1, hi1) = eval_dim_expr_interval(dims, l.grid[1], 1)?;
    if lo1 == 0 || hi1 > 65_535 {
        return Err(SymbolicDomainError::InvalidGridExpr { axis: 1 });
    }
    let (lo2, hi2) = eval_dim_expr_interval(dims, l.grid[2], 2)?;
    if lo2 == 0 || hi2 > 65_535 {
        return Err(SymbolicDomainError::InvalidGridExpr { axis: 2 });
    }
    if by != 1 || bz != 1 || lo1 != 1 || hi1 != 1 || lo2 != 1 || hi2 != 1 {
        return Err(SymbolicDomainError::Unsupported);
    }
    proof {
        lemma_mul_inequality(max_ctas as int, 2_147_483_647, b as int);
        lemma_mul_inequality(min_ctas as int, max_ctas as int, b as int);
    }
    Ok(GridBounds { min_ctas, max_ctas, min_threads: min_ctas * b, max_threads: max_ctas * b })
}

/// Validate a symbolic tensor `Extent` against `dims` and bound it within `[1, 2^32]`.
pub fn check_extent(dims: &Vec<DimBound>, ext: &Extent, buffer: usize, axis: usize) -> (out: Result<
    (u64, u64),
    SymbolicDomainError,
>)
    ensures
        out is Ok ==> extent_bounds_valid(dims@, *ext, out->Ok_0.0, out->Ok_0.1),
    decreases ext,
{
    let (lo, hi) = match ext {
        Extent::Const { val } => (*val, *val),
        Extent::Dim { dim_id } => {
            let idx = *dim_id as usize;
            if idx >= dims.len() {
                return Err(SymbolicDomainError::InvalidExtent { buffer, axis });
            }
            let d = dims[idx];
            if d.multiple_of == 0 || d.min > d.max {
                return Err(SymbolicDomainError::InvalidDimBound { dim_id: idx });
            }
            if d.max > u32::MAX as u64 {
                return Err(SymbolicDomainError::Unsupported);
            }
            (d.min, d.max)
        },
        Extent::Div { dim_id, divisor } => {
            let idx = *dim_id as usize;
            if *divisor == 0 || idx >= dims.len() {
                return Err(SymbolicDomainError::InvalidExtent { buffer, axis });
            }
            let d = dims[idx];
            if d.multiple_of == 0 || d.min > d.max {
                return Err(SymbolicDomainError::InvalidDimBound { dim_id: idx });
            }
            // Exact division requires every valid dim valuation to be a multiple of `divisor`.

            if d.multiple_of % *divisor != 0 {
                return Err(SymbolicDomainError::InvalidExtent { buffer, axis });
            }
            if d.max > u32::MAX as u64 {
                return Err(SymbolicDomainError::Unsupported);
            }
            let lo = d.min / *divisor;
            let hi = d.max / *divisor;
            proof {
                let dv = *divisor as int;
                let mult = d.multiple_of as int;
                lemma_div_is_ordered(d.min as int, d.max as int, dv);
                assert forall|env: spec_fn(u32) -> int| dim_env_valid(dims@, env) implies lo
                    <= #[trigger] extent(*ext, env) <= hi by {
                    let v = env(*dim_id);
                    assert(d.min <= v <= d.max);
                    assert(v % mult == 0);
                    lemma_fundamental_div_mod(v, mult);
                    lemma_fundamental_div_mod(mult, dv);
                    let q1 = v / mult;
                    let q2 = mult / dv;
                    assert(v == (q1 * q2) * dv) by (nonlinear_arith)
                        requires
                            v == mult * q1,
                            mult == dv * q2,
                    ;
                    lemma_fundamental_div_mod_converse(v, dv, q1 * q2, 0);
                    assert(v % dv == 0);
                    lemma_div_is_ordered(d.min as int, v, dv);
                    lemma_div_is_ordered(v, d.max as int, dv);
                }
            }
            (lo, hi)
        },
        Extent::Cdiv { dim_id, divisor } => {
            let idx = *dim_id as usize;
            if *divisor == 0 || idx >= dims.len() {
                return Err(SymbolicDomainError::InvalidExtent { buffer, axis });
            }
            let d = dims[idx];
            if d.multiple_of == 0 || d.min > d.max {
                return Err(SymbolicDomainError::InvalidDimBound { dim_id: idx });
            }
            if d.max > u32::MAX as u64 {
                return Err(SymbolicDomainError::Unsupported);
            }
            let bump = *divisor - 1;
            let Some(num_lo) = d.min.checked_add(bump) else {
                return Err(SymbolicDomainError::InvalidExtent { buffer, axis });
            };
            let Some(num_hi) = d.max.checked_add(bump) else {
                return Err(SymbolicDomainError::InvalidExtent { buffer, axis });
            };
            let lo = num_lo / *divisor;
            let hi = num_hi / *divisor;
            proof {
                lemma_div_is_ordered(num_lo as int, num_hi as int, *divisor as int);
                assert forall|env: spec_fn(u32) -> int| dim_env_valid(dims@, env) implies lo
                    <= #[trigger] extent(*ext, env) <= hi by {
                    let v = env(*dim_id);
                    lemma_div_is_ordered(num_lo as int, v + bump as int, *divisor as int);
                    lemma_div_is_ordered(v + bump as int, num_hi as int, *divisor as int);
                }
            }
            (lo, hi)
        },
        Extent::Add(a, b) => {
            let (alo, ahi) = check_extent(dims, a, buffer, axis)?;
            let (blo, bhi) = check_extent(dims, b, buffer, axis)?;
            let Some(lo) = alo.checked_add(blo) else {
                return Err(SymbolicDomainError::InvalidExtent { buffer, axis });
            };
            let Some(hi) = ahi.checked_add(bhi) else {
                return Err(SymbolicDomainError::InvalidExtent { buffer, axis });
            };
            proof {
                assert forall|env: spec_fn(u32) -> int| dim_env_valid(dims@, env) implies lo
                    <= #[trigger] extent(*ext, env) <= hi by {
                    let va = extent(**a, env);
                    let vb = extent(**b, env);
                    assert(alo <= va <= ahi && blo <= vb <= bhi);
                }
            }
            (lo, hi)
        },
        Extent::Mul(a, b) => {
            let (alo, ahi) = check_extent(dims, a, buffer, axis)?;
            let (blo, bhi) = check_extent(dims, b, buffer, axis)?;
            let Some(lo) = alo.checked_mul(blo) else {
                return Err(SymbolicDomainError::InvalidExtent { buffer, axis });
            };
            let Some(hi) = ahi.checked_mul(bhi) else {
                return Err(SymbolicDomainError::InvalidExtent { buffer, axis });
            };
            proof {
                assert forall|env: spec_fn(u32) -> int| dim_env_valid(dims@, env) implies lo
                    <= #[trigger] extent(*ext, env) <= hi by {
                    let va = extent(**a, env);
                    let vb = extent(**b, env);
                    assert(alo <= va <= ahi && blo <= vb <= bhi);
                    lemma_mul_inequality(alo as int, va, blo as int);
                    lemma_mul_inequality(blo as int, vb, va);
                    lemma_mul_is_commutative(va, blo as int);
                    lemma_mul_is_commutative(vb, va);
                    lemma_mul_inequality(va, ahi as int, vb);
                    lemma_mul_inequality(vb, bhi as int, ahi as int);
                    lemma_mul_is_commutative(vb, ahi as int);
                    lemma_mul_is_commutative(bhi as int, ahi as int);
                }
            }
            (lo, hi)
        },
        Extent::CeilDiv(a, d) => {
            if *d == 0 {
                return Err(SymbolicDomainError::InvalidExtent { buffer, axis });
            }
            let (alo, ahi) = check_extent(dims, a, buffer, axis)?;
            let bump = *d - 1;
            let Some(num_lo) = alo.checked_add(bump) else {
                return Err(SymbolicDomainError::InvalidExtent { buffer, axis });
            };
            let Some(num_hi) = ahi.checked_add(bump) else {
                return Err(SymbolicDomainError::InvalidExtent { buffer, axis });
            };
            let lo = num_lo / *d;
            let hi = num_hi / *d;
            proof {
                lemma_div_is_ordered(num_lo as int, num_hi as int, *d as int);
                assert forall|env: spec_fn(u32) -> int| dim_env_valid(dims@, env) implies lo
                    <= #[trigger] extent(*ext, env) <= hi by {
                    let va = extent(**a, env);
                    lemma_div_is_ordered(num_lo as int, va + bump as int, *d as int);
                    lemma_div_is_ordered(va + bump as int, num_hi as int, *d as int);
                }
            }
            (lo, hi)
        },
    };
    if lo == 0 || lo > hi {
        return Err(SymbolicDomainError::InvalidExtent { buffer, axis });
    }
    if hi > 4_294_967_296 {
        return Err(SymbolicDomainError::Unsupported);
    }
    Ok((lo, hi))
}

fn check_stmt_param_loads(body: &Vec<KernelStmt>, l: &CoreLaunch) -> (out: Result<
    (),
    SymbolicDomainError,
>)
    decreases body,
{
    let mut i = 0;
    while i < body.len()
        invariant
            i <= body.len(),
        decreases body.len() - i,
    {
        match &body[i] {
            KernelStmt::Inst { site_id, inst } => match inst {
                KernelInst::LoadParamU32 { param_id, .. } => {
                    let pid = *param_id as usize;
                    if pid >= l.params.len()
                        || !matches!(l.params[pid].kind, CoreParamKind::ScalarDim { .. }) {
                        return Err(
                            SymbolicDomainError::InvalidParamLoad {
                                site_id: *site_id,
                                param_id: *param_id,
                            },
                        );
                    }
                },
                KernelInst::LoadParamU64 { param_id, .. } => {
                    let pid = *param_id as usize;
                    if pid >= l.params.len()
                        || !matches!(l.params[pid].kind, CoreParamKind::Ptr { .. }) {
                        return Err(
                            SymbolicDomainError::InvalidParamLoad {
                                site_id: *site_id,
                                param_id: *param_id,
                            },
                        );
                    }
                },
                _ => {},
            },
            KernelStmt::If { then_body, else_body, .. } => {
                check_stmt_param_loads(then_body, l)?;
                check_stmt_param_loads(else_body, l)?;
            },
            KernelStmt::WhileLtU32 { body: inner, .. } => {
                check_stmt_param_loads(inner, l)?;
            },
        }
        i += 1;
    }
    Ok(())
}

/// Validate domain-bounded symbolic dimensions, scalar parameters (`ScalarDim`),
/// `DimExpr` launch grid, symbolic rank-1 buffer extents, and `LoadParamU32`/`U64` bindings.
pub fn check_symbolic_submission(s: &OpSpec, p: &KernelProgram, l: &CoreLaunch) -> (out: Result<
    SymbolicSummary,
    SymbolicDomainError,
>)
    ensures
        out is Ok ==> {
            let res = out->Ok_0;
            &&& dim_bounds_satisfiable(s.domain.dims@)
            &&& grid_expr_valid(s.domain.dims@, l, res.grid)
            &&& res.buffer_bounds@.len() == s.domain.buffers@.len()
            &&& forall|b: int|
                0 <= b < s.domain.buffers@.len() ==> {
                    &&& (#[trigger] s.domain.buffers@[b]).shape@.len() == 1
                    &&& extent_bounds_valid(
                        s.domain.dims@,
                        s.domain.buffers@[b].shape@[0],
                        res.buffer_bounds@[b].0,
                        res.buffer_bounds@[b].1,
                    )
                }
        },
{
    let mut has_unsupported = false;
    let dim_bounds_opt = match check_dim_bounds(&s.domain.dims) {
        Ok(b) => Some(b),
        Err(SymbolicDomainError::Unsupported) => {
            has_unsupported = true;
            None
        },
        Err(e) => return Err(e),
    };
    let mut si = 0;
    while si < s.domain.scalars.len()
        invariant
            si <= s.domain.scalars.len(),
            !has_unsupported ==> dim_bounds_opt is Some && dim_bounds_satisfiable(s.domain.dims@),
        decreases s.domain.scalars.len() - si,
    {
        let sc = s.domain.scalars[si];
        if let Some(dim_id) = sc.binds_dim {
            let idx = dim_id as usize;
            if idx >= s.domain.dims.len() {
                return Err(SymbolicDomainError::InvalidScalarDecl { index: si });
            }
            if sc.positive && s.domain.dims[idx].min == 0 {
                return Err(SymbolicDomainError::InvalidScalarDecl { index: si });
            }
        }
        if !matches!(sc.dtype, Storage::U32 | Storage::U64) {
            has_unsupported = true;
        }
        si += 1;
    }
    let grid_opt = match check_grid_expr(&s.domain.dims, l) {
        Ok(g) => Some(g),
        Err(SymbolicDomainError::Unsupported) => {
            has_unsupported = true;
            None
        },
        Err(e) => return Err(e),
    };
    let mut buffer_bounds: Vec<(u64, u64)> = Vec::with_capacity(s.domain.buffers.len());
    let mut bi = 0;
    while bi < s.domain.buffers.len()
        invariant
            bi <= s.domain.buffers.len(),
            !has_unsupported ==> dim_bounds_opt is Some && dim_bounds_satisfiable(s.domain.dims@),
            !has_unsupported ==> grid_opt is Some && grid_expr_valid(
                s.domain.dims@,
                l,
                grid_opt->Some_0,
            ),
            !has_unsupported ==> buffer_bounds@.len() == bi,
            !has_unsupported ==> forall|k: int|
                0 <= k < bi ==> {
                    &&& (#[trigger] s.domain.buffers@[k]).shape@.len() == 1
                    &&& extent_bounds_valid(
                        s.domain.dims@,
                        s.domain.buffers@[k].shape@[0],
                        buffer_bounds@[k].0,
                        buffer_bounds@[k].1,
                    )
                },
        decreases s.domain.buffers.len() - bi,
    {
        let buf = &s.domain.buffers[bi];
        if buf.shape.is_empty() {
            return Err(SymbolicDomainError::InvalidExtent { buffer: bi, axis: 0 });
        }
        if buf.shape.len() != 1 {
            has_unsupported = true;
        }
        let mut ax = 0;
        while ax < buf.shape.len()
            invariant
                bi < s.domain.buffers.len(),
                buf == &s.domain.buffers@[bi as int],
                ax <= buf.shape.len(),
                !has_unsupported ==> dim_bounds_opt is Some && dim_bounds_satisfiable(
                    s.domain.dims@,
                ),
                !has_unsupported ==> grid_opt is Some && grid_expr_valid(
                    s.domain.dims@,
                    l,
                    grid_opt->Some_0,
                ),
                !has_unsupported ==> buf.shape@.len() == 1 && buffer_bounds@.len() == (if ax == 0 {
                    bi as int
                } else {
                    bi + 1
                }),
                !has_unsupported ==> forall|k: int|
                    0 <= k < bi ==> {
                        &&& (#[trigger] s.domain.buffers@[k]).shape@.len() == 1
                        &&& extent_bounds_valid(
                            s.domain.dims@,
                            s.domain.buffers@[k].shape@[0],
                            buffer_bounds@[k].0,
                            buffer_bounds@[k].1,
                        )
                    },
                !has_unsupported && ax > 0 ==> extent_bounds_valid(
                    s.domain.dims@,
                    s.domain.buffers@[bi as int].shape@[0],
                    buffer_bounds@[bi as int].0,
                    buffer_bounds@[bi as int].1,
                ),
            decreases buf.shape.len() - ax,
        {
            match check_extent(&s.domain.dims, &buf.shape[ax], bi, ax) {
                Ok(bounds) => {
                    if !has_unsupported && ax == 0 {
                        buffer_bounds.push(bounds);
                    }
                },
                Err(SymbolicDomainError::Unsupported) => {
                    has_unsupported = true;
                },
                Err(e) => return Err(e),
            }
            ax += 1;
        }
        bi += 1;
    }
    if l.params.len() > 8192 {
        return Err(SymbolicDomainError::ParameterAreaLimit);
    }
    let mut area: u64 = 0;
    let mut pi = 0;
    while pi < l.params.len()
        invariant
            pi <= l.params.len() <= 8192,
        decreases l.params.len() - pi,
    {
        let param = &l.params[pi];
        if param.param_id != pi as u32 {
            return Err(SymbolicDomainError::InvalidParamAbi { index: pi });
        }
        let (align, size): (u64, u64) = match param.kind {
            CoreParamKind::Ptr { buf_id } => {
                if buf_id as usize >= s.domain.buffers.len() {
                    return Err(SymbolicDomainError::InvalidParamAbi { index: pi });
                }
                (8, 8)
            },
            CoreParamKind::ScalarDim { dim_id } => {
                let valid = if !s.domain.dims.is_empty() {
                    (dim_id as usize) < s.domain.dims.len()
                } else {
                    (dim_id as usize) < s.domain.scalars.len()
                        && matches!(
                        s.domain.scalars[dim_id as usize].dtype,
                        Storage::U32
                    )
                };
                if !valid {
                    return Err(SymbolicDomainError::InvalidParamAbi { index: pi });
                }
                (4, 4)
            },
            CoreParamKind::TensorMap { map_id } => {
                if map_id as usize >= l.tensor_maps.len() {
                    return Err(SymbolicDomainError::InvalidParamAbi { index: pi });
                }
                (64, 128)
            },
            CoreParamKind::PeerPtrTable { .. } => {
                return Err(SymbolicDomainError::InvalidParamAbi { index: pi });
            },
        };
        let rem = area % align;
        let pad = if rem == 0 {
            0
        } else {
            align - rem
        };
        let Some(aligned) = area.checked_add(pad) else {
            return Err(SymbolicDomainError::ParameterAreaLimit);
        };
        let Some(next_area) = aligned.checked_add(size) else {
            return Err(SymbolicDomainError::ParameterAreaLimit);
        };
        if next_area > 32764 {
            return Err(SymbolicDomainError::ParameterAreaLimit);
        }
        area = next_area;
        pi += 1;
    }
    check_stmt_param_loads(&p.body, l)?;
    if has_unsupported {
        return Err(SymbolicDomainError::Unsupported);
    }
    let Some(dim_bounds) = dim_bounds_opt else {
        return Err(SymbolicDomainError::Unsupported);
    };
    let Some(grid) = grid_opt else {
        return Err(SymbolicDomainError::Unsupported);
    };
    Ok(SymbolicSummary { dim_bounds, grid, buffer_bounds })
}

/// Prove wrap-freedom of `cta_x * stride + tid_x < 2^32` over a symbolic `DimExpr` launch
/// using `linear::expr_interval_bounds` and `sym_int::launch_valuation`.
pub fn check_symbolic_linear_wrap(dims: &Vec<DimBound>, l: &CoreLaunch, stride: u32) -> (ok: bool)
    ensures
        ok ==> forall|e: IntEvalEnv| #[trigger]
            launch_valuation(e, *l, *dims) ==> 0 <= (e.special)(SpecialReg::CtaIdX) * (
            stride as int) + (e.special)(SpecialReg::TidX) < 4_294_967_296,
{
    let Ok(grid) = check_grid_expr(dims, l) else {
        return false;
    };
    let mut terms = Vec::new();
    if stride > 0 {
        terms.push(LinearTerm { coeff: stride as i64, var_id: 0, scope: VarScope::CtaUniform });
    }
    terms.push(LinearTerm { coeff: 1, var_id: 1, scope: VarScope::ThreadLocal });
    let expr = LinearExpr { terms, constant: 0 };
    let mut bounds = Vec::new();
    bounds.push(
        VarIntervalBound {
            var_id: 0,
            lo: 0,
            hi: (grid.max_ctas - 1) as i64,
            scope: VarScope::CtaUniform,
        },
    );
    bounds.push(
        VarIntervalBound {
            var_id: 1,
            lo: 0,
            hi: (l.block[0] - 1) as i64,
            scope: VarScope::ThreadLocal,
        },
    );
    let Some((lo, hi)) = expr_interval_bounds(&expr, &bounds) else {
        return false;
    };
    if lo < 0 || hi >= 4_294_967_296i64 {
        return false;
    }
    proof {
        assert forall|e: IntEvalEnv| #[trigger] launch_valuation(e, *l, *dims) implies 0 <= (
        e.special)(SpecialReg::CtaIdX) * (stride as int) + (e.special)(SpecialReg::TidX)
            < 4_294_967_296 by {
            // Prove `grid_extent(l.grid[0], e) <= grid.max_ctas` from `dims` bounds.
            let cta = (e.special)(SpecialReg::CtaIdX);
            let tid = (e.special)(SpecialReg::TidX);
            assert(0 <= tid < l.block[0]);
            assert(0 <= cta < grid_extent(l.grid[0], e));
            let ctas = grid_extent(l.grid[0], e);
            assert(ctas <= grid.max_ctas) by {
                match l.grid[0] {
                    DimExpr::Const { val } => {},
                    DimExpr::Dim { dim_id } => {
                        assert((e.dim)(dim_id) <= dims@[dim_id as int].max);
                    },
                    DimExpr::DivConst { dim_id, divisor } => {
                        let d = dims@[dim_id as int];
                        assert((e.dim)(dim_id) <= d.max);
                        lemma_div_is_ordered((e.dim)(dim_id), d.max as int, divisor as int);
                    },
                    DimExpr::CdivConst { dim_id, divisor } => {
                        let d = dims@[dim_id as int];
                        assert((e.dim)(dim_id) <= d.max);
                        lemma_div_is_ordered(
                            (e.dim)(dim_id) + divisor as int - 1,
                            d.max as int + divisor as int - 1,
                            divisor as int,
                        );
                    },
                }
            }
            let env = |vid: u32|
                if vid == 0 {
                    cta
                } else {
                    tid
                };
            assert(vars_within_bounds(env, bounds@));
            assert(lo <= eval_linear_expr(expr, env) <= hi);
            let empty = Seq::<LinearTerm>::empty();
            if stride == 0 {
                let t0 = LinearTerm { coeff: 1, var_id: 1, scope: VarScope::ThreadLocal };
                assert(expr.terms@ =~= empty.push(t0));
                crate::linear::lemma_eval_linear_terms_push(empty, t0, env);
                lemma_mul_basics(tid);
                assert(eval_linear_expr(expr, env) == tid);
                assert(cta * 0 == 0);
            } else {
                let t0 = LinearTerm {
                    coeff: stride as i64,
                    var_id: 0,
                    scope: VarScope::CtaUniform,
                };
                let t1 = LinearTerm { coeff: 1, var_id: 1, scope: VarScope::ThreadLocal };
                assert(expr.terms@ =~= empty.push(t0).push(t1));
                crate::linear::lemma_eval_linear_terms_push(empty, t0, env);
                crate::linear::lemma_eval_linear_terms_push(empty.push(t0), t1, env);
                assert(eval_linear_expr(expr, env) == (stride as int) * cta + tid);
                lemma_mul_is_commutative(stride as int, cta);
            }
        }
    }
    true
}

/// Verified ceiling trip count `(bound - start + step - 1) / step` using `index::checked_div_rem_euclid_i64`
/// and non-wrap check `start + step * trips <= u32::MAX`.
pub fn checked_loop_trips(start: u32, bound: u32, step: u32) -> (out: Option<(u32, u32)>)
    ensures
        out is Some ==> {
            let (trips, final_iv) = out->Some_0;
            &&& step > 0
            &&& trips as nat == verikernel_model::counted_loop::trips(
                start as int,
                bound as int,
                step as int,
            )
            &&& final_iv as int == verikernel_model::counted_loop::final_iv(
                start as int,
                bound as int,
                step as int,
            )
            &&& final_iv <= u32::MAX
        },
{
    if step == 0 {
        return None;
    }
    if start >= bound {
        return Some((0, start));
    }
    let dist = (bound - start - 1) as i64;
    let (q, _r) = checked_div_rem_euclid_i64(dist, step as i64)?;
    let trips_i64 = q.checked_add(1)?;
    if trips_i64 < 0 || trips_i64 > u32::MAX as i64 {
        return None;
    }
    let trips = trips_i64 as u32;
    let delta = (step as u64).checked_mul(trips as u64)?;
    let end = (start as u64).checked_add(delta)?;
    if end > u32::MAX as u64 {
        return None;
    }
    Some((trips, end as u32))
}

/// Wire `partition::check_row_partition` directly into `scalar` for multi-store coverage proofs.
pub fn check_partition_coverage(
    rows: u32,
    threads: u32,
    maps: &Vec<RowMap>,
    inverse: &Vec<usize>,
    contiguous: bool,
) -> (ok: bool)
    ensures
        ok ==> exact_partition(rows as int, threads as int, maps@, inverse@, contiguous),
{
    check_row_partition(rows, threads, maps, inverse, contiguous)
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;
    use verikernel_model::ir::{KernelInst, Reg32, Reg64};
    use verikernel_model::launch::{CoreParamDecl, TargetArch};
    use verimath_model::opspec::{
        Access, BufferDecl, Domain, Effects, Math, Mode, Numerics, ScalarDecl,
    };

    fn symbolic_spec(dims: Vec<DimBound>, ext: Extent) -> (OpSpec, KernelProgram, CoreLaunch) {
        let s = OpSpec {
            domain: Domain {
                dims,
                scalars: vec![ScalarDecl {
                    dtype: Storage::U32,
                    binds_dim: Some(0),
                    positive: true,
                    value_range: None,
                }],
                constraints: vec![],
                buffers: vec![
                    BufferDecl {
                        dtype: Storage::Bf16,
                        shape: vec![ext],
                        value_range: None,
                        elem_invariant: None,
                    },
                    BufferDecl {
                        dtype: Storage::Bf16,
                        shape: vec![Extent::Dim { dim_id: 0 }],
                        value_range: None,
                        elem_invariant: None,
                    },
                ],
            },
            math: Math {
                nodes: vec![],
                outputs: vec![],
            },
            numerics: Numerics {
                mode: Mode::ExactAlgebraic,
                min_acc_dtype: Storage::F32,
                require_finite: true,
                default_tolerance: None,
                output_tolerance: vec![None, None],
            },
            effects: Effects {
                access: vec![Access::In, Access::Out],
                null_slot_protected: vec![false, false],
            },
        };
        let p = KernelProgram {
            reg_p_count: 1,
            reg_h_count: 1,
            reg_r_count: 2,
            reg_rd_count: 2,
            reg_f_count: 1,
            body: vec![
                KernelStmt::Inst {
                    site_id: 0,
                    inst: KernelInst::LoadParamU64 {
                        dst_rd: Reg64 { id: 0 },
                        param_id: 0,
                    },
                },
                KernelStmt::Inst {
                    site_id: 1,
                    inst: KernelInst::LoadParamU32 {
                        dst_r: Reg32 { id: 0 },
                        param_id: 2,
                    },
                },
            ],
        };
        let l = CoreLaunch {
            entry_name: b"sym_grid".to_vec(),
            target_arch: TargetArch::Sm120a,
            block: [128, 1, 1],
            grid: [
                DimExpr::CdivConst {
                    dim_id: 0,
                    divisor: 128,
                },
                DimExpr::Const { val: 1 },
                DimExpr::Const { val: 1 },
            ],
            static_smem_bytes: 0,
            dynamic_smem_bytes: 0,
            max_smem_limit: 0,
            maxnreg: None,
            params: vec![
                CoreParamDecl {
                    param_id: 0,
                    name: b"x".to_vec(),
                    kind: CoreParamKind::Ptr { buf_id: 0 },
                },
                CoreParamDecl {
                    param_id: 1,
                    name: b"y".to_vec(),
                    kind: CoreParamKind::Ptr { buf_id: 1 },
                },
                CoreParamDecl {
                    param_id: 2,
                    name: b"n".to_vec(),
                    kind: CoreParamKind::ScalarDim { dim_id: 0 },
                },
            ],
            tensor_maps: vec![],
            shared_regions: vec![],
        };
        (s, p, l)
    }

    #[test]
    fn accepts_valid_symbolic_dims_scalar_param_and_cdiv_grid() {
        let dims = vec![DimBound {
            min: 128,
            max: 65536,
            multiple_of: 128,
        }];
        let (s, p, l) = symbolic_spec(
            dims.clone(),
            Extent::Div {
                dim_id: 0,
                divisor: 64,
            },
        );
        let summary = check_symbolic_submission(&s, &p, &l).unwrap();
        assert_eq!(summary.grid.min_ctas, 1);
        assert_eq!(summary.grid.max_ctas, 512);
        assert_eq!(summary.grid.min_threads, 128);
        assert_eq!(summary.grid.max_threads, 65536);
        assert_eq!(summary.buffer_bounds, vec![(2, 1024), (128, 65536)]);
        assert!(check_symbolic_linear_wrap(&dims, &l, 128));
    }

    #[test]
    fn rejects_unsatisfiable_dim_zero_divisor_and_mismatched_param_loads() {
        // [5, 7] mod 4 has no witness.
        let empty_dims = vec![DimBound {
            min: 5,
            max: 7,
            multiple_of: 4,
        }];
        assert_eq!(
            check_dim_bounds(&empty_dims),
            Err(SymbolicDomainError::InvalidDimBound { dim_id: 0 })
        );

        let dims = vec![DimBound {
            min: 128,
            max: 1024,
            multiple_of: 128,
        }];
        let (s, mut p, mut l) = symbolic_spec(
            dims,
            Extent::Div {
                dim_id: 0,
                divisor: 3,
            },
        );
        // 128 % 3 != 0 -> Div not exact across domain.
        assert_eq!(
            check_symbolic_submission(&s, &p, &l),
            Err(SymbolicDomainError::InvalidExtent { buffer: 0, axis: 0 })
        );

        let (s, _, _) = symbolic_spec(
            vec![DimBound {
                min: 128,
                max: 1024,
                multiple_of: 128,
            }],
            Extent::Dim { dim_id: 0 },
        );
        l.grid[0] = DimExpr::CdivConst {
            dim_id: 0,
            divisor: 0,
        };
        assert_eq!(
            check_symbolic_submission(&s, &p, &l),
            Err(SymbolicDomainError::InvalidGridExpr { axis: 0 })
        );

        l.grid[0] = DimExpr::DivConst {
            dim_id: 0,
            divisor: 128,
        };
        p.body[1] = KernelStmt::Inst {
            site_id: 1,
            inst: KernelInst::LoadParamU32 {
                dst_r: Reg32 { id: 0 },
                param_id: 0, // Ptr, not ScalarDim!
            },
        };
        assert_eq!(
            check_symbolic_submission(&s, &p, &l),
            Err(SymbolicDomainError::InvalidParamLoad {
                site_id: 1,
                param_id: 0
            })
        );
    }

    #[test]
    fn checked_loop_trips_handles_zero_nondivisible_and_wrap() {
        assert_eq!(checked_loop_trips(10, 5, 1), Some((0, 10)));
        assert_eq!(checked_loop_trips(0, 17, 4), Some((5, 20)));
        assert_eq!(checked_loop_trips(0, 128, 1), Some((128, 128)));
        assert_eq!(checked_loop_trips(0, 10, 0), None);
        assert_eq!(checked_loop_trips(u32::MAX - 2, u32::MAX, 4), None);
    }

    #[test]
    fn partition_coverage_checks_multi_store_maps() {
        let maps = vec![RowMap { first: 0, step: 2 }, RowMap { first: 1, step: 2 }];
        assert!(check_partition_coverage(64, 32, &maps, &vec![0, 1], true));
        assert!(!check_partition_coverage(64, 32, &maps, &vec![1, 0], true));
    }
}
