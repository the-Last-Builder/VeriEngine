//! Extent, shape-size, and coordinate interval bound evaluators.
use super::super::compose::*;
use super::super::cut_env::*;
use super::super::lemmas::*;
use super::super::rounding_err::*;
use super::super::types::*;
use super::super::well_formed::*;
use super::super::witness::*;
use super::spec::*;
use crate::model_proofs::analysis::addition::*;
use crate::model_proofs::analysis::cut as cut_proofs;
use crate::model_proofs::analysis::limits as limits_proofs;
use crate::model_proofs::analysis::quotient::*;
use crate::model_proofs::analysis::ring::*;
use crate::model_proofs::opspec::agreement;
use crate::model_proofs::opspec::quantity as quantity_proofs;
use crate::model_proofs::opspec::value as value_proofs;
use crate::numerics::policy::policy_at;
use crate::numerics::*;
use verimath_model::analysis::limits::*;
use verimath_model::analysis::*;
use verimath_model::graph::*;
use verimath_model::number::*;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::value::quantity::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use vstd::arithmetic::power2::*;
use vstd::prelude::*;

verus! {

pub(super) fn eval_extent_bounds(dims: &Vec<DimBound>, e: &Extent) -> (res: Option<(u64, u64)>)
    requires
        dims_wf(dims@),
        extent_well_formed(dims@, *e),
    ensures
        res is Some ==> {
            let (lo, hi) = res->Some_0;
            &&& 1 <= lo <= hi
            &&& forall|dim_env: spec_fn(u32) -> int|
                dim_env_ok(dims@, dim_env) ==> lo as int <= extent(*e, dim_env) && extent(
                    *e,
                    dim_env,
                ) <= hi as int
        },
    decreases e,
{
    match e {
        Extent::Const { val } => if *val >= 1 {
            Some((*val, *val))
        } else {
            None
        },
        Extent::Dim { dim_id } => {
            let d = dims[*dim_id as usize];
            if d.min >= 1 {
                proof {
                    assert forall|dim_env: spec_fn(u32) -> int|
                        dim_env_ok(dims@, dim_env) implies d.min as int <= extent(*e, dim_env)
                        && extent(*e, dim_env) <= d.max as int by {
                        let di = *dim_id as int;
                        assert(di as u32 == *dim_id);
                    };
                }
                Some((d.min, d.max))
            } else {
                None
            }
        },
        Extent::Div { dim_id, divisor } => {
            let d = dims[*dim_id as usize];
            if *divisor == 0 {
                return None;
            }
            let lo = d.min / *divisor;
            let hi = d.max / *divisor;
            if lo >= 1 && lo <= hi {
                proof {
                    assert forall|dim_env: spec_fn(u32) -> int|
                        dim_env_ok(dims@, dim_env) implies lo as int <= extent(*e, dim_env)
                        && extent(*e, dim_env) <= hi as int by {
                        let di = *dim_id as int;
                        assert(di as u32 == *dim_id);
                        let x = dim_env(*dim_id);
                        let dv = *divisor as int;
                        if d.multiple_of % *divisor != 0 {
                            assert(d.min == d.max && d.min % *divisor == 0);
                            assert(x == d.min as int);
                            assert(x % dv == 0);
                        } else {
                            vstd::arithmetic::div_mod::lemma_fundamental_div_mod(
                                x,
                                d.multiple_of as int,
                            );
                            vstd::arithmetic::div_mod::lemma_fundamental_div_mod(
                                d.multiple_of as int,
                                dv,
                            );
                            assert(x == ((d.multiple_of as int / dv) * (x / (d.multiple_of as int)))
                                * dv) by (nonlinear_arith)
                                requires
                                    x == (d.multiple_of as int) * (x / (d.multiple_of as int)),
                                    d.multiple_of as int == dv * (d.multiple_of as int / dv),
                            ;
                            vstd::arithmetic::div_mod::lemma_mod_multiples_basic(
                                (d.multiple_of as int / dv) * (x / (d.multiple_of as int)),
                                dv,
                            );
                            assert(x % dv == 0);
                        }
                        vstd::arithmetic::div_mod::lemma_div_is_ordered(d.min as int, x, dv);
                        vstd::arithmetic::div_mod::lemma_div_is_ordered(x, d.max as int, dv);
                    };
                }
                Some((lo, hi))
            } else {
                None
            }
        },
        Extent::Cdiv { dim_id, divisor } => {
            let d = dims[*dim_id as usize];
            if *divisor == 0 {
                return None;
            }
            let dv = *divisor as u128;
            let lo = ((d.min as u128) + dv - 1) / dv;
            let hi = ((d.max as u128) + dv - 1) / dv;
            if lo >= 1 && lo <= hi && hi <= u64::MAX as u128 {
                proof {
                    assert forall|dim_env: spec_fn(u32) -> int|
                        dim_env_ok(dims@, dim_env) implies lo as int <= extent(*e, dim_env)
                        && extent(*e, dim_env) <= hi as int by {
                        let di = *dim_id as int;
                        assert(di as u32 == *dim_id);
                        let x = dim_env(*dim_id);
                        vstd::arithmetic::div_mod::lemma_div_is_ordered(
                            (d.min as int) + (dv as int) - 1,
                            x + (dv as int) - 1,
                            dv as int,
                        );
                        vstd::arithmetic::div_mod::lemma_div_is_ordered(
                            x + (dv as int) - 1,
                            (d.max as int) + (dv as int) - 1,
                            dv as int,
                        );
                    };
                }
                Some((lo as u64, hi as u64))
            } else {
                None
            }
        },
        Extent::CeilDiv(inner, divisor) => {
            if *divisor == 0 {
                return None;
            }
            let (ilo, ihi) = eval_extent_bounds(dims, inner)?;
            let dv = *divisor as u128;
            let lo = ((ilo as u128) + dv - 1) / dv;
            let hi = ((ihi as u128) + dv - 1) / dv;
            if lo >= 1 && lo <= hi && hi <= u64::MAX as u128 {
                proof {
                    assert forall|dim_env: spec_fn(u32) -> int|
                        dim_env_ok(dims@, dim_env) implies lo as int <= extent(*e, dim_env)
                        && extent(*e, dim_env) <= hi as int by {
                        let n = extent(**inner, dim_env);
                        vstd::arithmetic::div_mod::lemma_div_is_ordered(
                            (ilo as int) + (dv as int) - 1,
                            n + (dv as int) - 1,
                            dv as int,
                        );
                        vstd::arithmetic::div_mod::lemma_div_is_ordered(
                            n + (dv as int) - 1,
                            (ihi as int) + (dv as int) - 1,
                            dv as int,
                        );
                    };
                }
                Some((lo as u64, hi as u64))
            } else {
                None
            }
        },
        Extent::Add(a, b) => {
            let (alo, ahi) = eval_extent_bounds(dims, a)?;
            let (blo, bhi) = eval_extent_bounds(dims, b)?;
            let lo = alo.checked_add(blo)?;
            let hi = ahi.checked_add(bhi)?;
            Some((lo, hi))
        },
        Extent::Mul(a, b) => {
            let (alo, ahi) = eval_extent_bounds(dims, a)?;
            let (blo, bhi) = eval_extent_bounds(dims, b)?;
            let lo = alo.checked_mul(blo)?;
            let hi = ahi.checked_mul(bhi)?;
            proof {
                assert(1 <= lo && lo <= hi) by (nonlinear_arith)
                    requires
                        1 <= alo <= ahi,
                        1 <= blo <= bhi,
                        lo == alo * blo,
                        hi == ahi * bhi,
                ;
                assert forall|dim_env: spec_fn(u32) -> int|
                    dim_env_ok(dims@, dim_env) implies lo as int <= extent(*e, dim_env) && extent(
                    *e,
                    dim_env,
                ) <= hi as int by {
                    let xa = extent(**a, dim_env);
                    let xb = extent(**b, dim_env);
                    assert((alo as int) * (blo as int) <= xa * xb && xa * xb <= (ahi as int) * (
                    bhi as int)) by (nonlinear_arith)
                        requires
                            1 <= alo as int <= xa <= ahi as int,
                            1 <= blo as int <= xb <= bhi as int,
                    ;
                };
            }
            Some((lo, hi))
        },
    }
}

pub(super) fn eval_shape_size_min(dims: &Vec<DimBound>, sh: &Vec<Extent>) -> (res: Option<u128>)
    requires
        dims_wf(dims@),
        shape_well_formed(dims@, sh@),
    ensures
        res is Some ==> {
            let sz_min = res->Some_0;
            sz_min >= 1 && forall|dim_env: spec_fn(u32) -> int|
                dim_env_ok(dims@, dim_env) ==> positive(shape(sh@, dim_env)) && (sz_min as nat)
                    <= size(shape(sh@, dim_env))
        },
{
    let mut mins: Vec<u64> = Vec::with_capacity(sh.len());
    let mut i = 0;
    while i < sh.len()
        invariant
            dims_wf(dims@),
            shape_well_formed(dims@, sh@),
            i <= sh.len(),
            mins.len() == i,
            forall|k: int|
                0 <= k < i ==> {
                    let m = #[trigger] mins@[k];
                    1 <= m && forall|dim_env: spec_fn(u32) -> int|
                        dim_env_ok(dims@, dim_env) ==> m as int <= extent(sh@[k], dim_env)
                },
        decreases sh.len() - i,
    {
        let (lo, _) = eval_extent_bounds(dims, &sh[i])?;
        mins.push(lo);
        i += 1;
    }
    let mut prod: u128 = 1;
    let mut j = sh.len();
    while j > 0
        invariant
            0 <= j <= sh.len(),
            mins.len() == sh.len(),
            prod >= 1,
            forall|k: int|
                0 <= k < sh.len() ==> {
                    let m = #[trigger] mins@[k];
                    1 <= m && forall|dim_env: spec_fn(u32) -> int|
                        dim_env_ok(dims@, dim_env) ==> m as int <= extent(sh@[k], dim_env)
                },
            forall|dim_env: spec_fn(u32) -> int|
                dim_env_ok(dims@, dim_env) ==> (prod as nat) <= size(
                    shape(sh@, dim_env).skip(j as int),
                ),
        decreases j,
    {
        j -= 1;
        let next_prod = prod.checked_mul(mins[j] as u128)?;
        proof {
            assert(next_prod >= 1) by (nonlinear_arith)
                requires
                    prod >= 1,
                    mins@[j as int] >= 1,
                    next_prod == prod * (mins@[j as int] as u128),
            ;
            assert forall|dim_env: spec_fn(u32) -> int| dim_env_ok(dims@, dim_env) implies (
            next_prod as nat) <= size(shape(sh@, dim_env).skip(j as int)) by {
                let s = shape(sh@, dim_env);
                let sj = s.skip(j as int);
                assert(sj.len() > 0 && sj[0] == s[j as int]);
                assert(sj.skip(1) =~= s.skip((j + 1) as int));
                assert(size(sj) == (sj[0] as nat) * size(sj.skip(1)));
                assert((mins@[j as int] as nat) <= (sj[0] as nat));
                assert((prod as nat) <= size(sj.skip(1)));
                assert((prod as nat) * (mins@[j as int] as nat) <= (sj[0] as nat) * size(
                    sj.skip(1),
                )) by (nonlinear_arith)
                    requires
                        (mins@[j as int] as nat) <= (sj[0] as nat),
                        (prod as nat) <= size(sj.skip(1)),
                ;
            };
        }
        prod = next_prod;
    }
    proof {
        assert forall|dim_env: spec_fn(u32) -> int| dim_env_ok(dims@, dim_env) implies positive(
            shape(sh@, dim_env),
        ) && (prod as nat) <= size(shape(sh@, dim_env)) by {
            let s = shape(sh@, dim_env);
            assert(s.skip(0) =~= s);
            assert forall|k: int| 0 <= k < s.len() implies #[trigger] s[k] > 0 by {
                assert(mins@[k] >= 1);
            };
        };
    }
    Some(prod)
}

pub(super) fn build_coord_bounds(dims: &Vec<DimBound>, sh: &Vec<Extent>) -> (res: Option<
    Vec<AbsInt>,
>)
    requires
        dims_wf(dims@),
        shape_well_formed(dims@, sh@),
    ensures
        res is Some ==> {
            let b = res->Some_0@;
            b.len() == sh@.len() && forall|dim_env: spec_fn(u32) -> int, p: Shape|
                dim_env_ok(dims@, dim_env) && inside(shape(sh@, dim_env), p) ==> coord_bounds_sound(
                    b,
                    p,
                )
        },
{
    let mut bounds: Vec<AbsInt> = Vec::with_capacity(sh.len());
    let mut a = 0;
    while a < sh.len()
        invariant
            dims_wf(dims@),
            shape_well_formed(dims@, sh@),
            a <= sh.len(),
            bounds.len() == a,
            forall|k: int|
                0 <= k < a ==> {
                    let ab = #[trigger] bounds@[k];
                    ab.lo == 0 && forall|dim_env: spec_fn(u32) -> int|
                        dim_env_ok(dims@, dim_env) ==> extent(sh@[k], dim_env) <= (ab.hi as int) + 1
                },
        decreases sh.len() - a,
    {
        let (_, hi) = eval_extent_bounds(dims, &sh[a])?;
        bounds.push(AbsInt { lo: 0, hi: (hi as i128) - 1 });
        a += 1;
    }
    Some(bounds)
}

} // verus!
