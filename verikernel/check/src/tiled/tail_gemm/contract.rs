//! Extract an unscaled BF16 contraction with one symbolic row dimension.
//! All K partitions use the same layout and rounding envelope.
use super::grid::*;
use super::plan::Plan;
use super::round::*;
use crate::tiled::contraction::*;
use crate::tiled::contraction_eval::*;
use verimath_check::model_proofs::number::*;
use verimath_check::model_proofs::opspec::value::*;
use verimath_check::model_proofs::rounding::*;
use verimath_check::numerics::*;
use verimath_model::number::*;
use verimath_model::CoreDy;

verus! {

pub(super) fn le(a: CoreDy, b: CoreDy) -> (ok: bool)
    ensures
        ok ==> real_dy(a) <= real_dy(b),
{
    proof {
        lemma_dy_to_rat_wf(a);
        lemma_dy_to_rat_wf(b);
        lemma_rat_compare(dy_to_rat(a), dy_to_rat(b));
    }
    dy_le(a, b)
}

pub open spec fn dot_spec(s: &OpSpec, c: &ContractionSpec, p: Plan) -> bool {
    &&& c.valid(s)
    &&& s.domain.dims@.len() == 1
    &&& s.domain.buffers@.len() == 3 && s.effects.access@.len() == 3
    &&& s.effects.null_slot_protected@.len() == 3
    &&& s.numerics.min_acc_dtype == Storage::F32
    &&& c.lhs_buf == 0 && c.rhs_buf == 1 && c.out_buf == 2
    &&& c.out_dtype == Storage::F32 && c.epilogue is Identity
    &&& c.m_dim is Sym && c.m_dim->Sym_dim_id == 0 && c.m_dim.max_val() <= 4096
    &&& c.n_dim == DimSource::Const(p.n as u64)
    &&& c.k_dim == DimSource::Const(p.k as u64)
    &&& p.splits == 1 && c.batch_dims@.len() == 0
    &&& 32 <= p.n <= 155648 && p.n % 32 == 0
    &&& 0 < p.k <= p.end <= 155648
    &&& real_dy(c.bound_lhs) <= 1real / 64real && real_dy(c.bound_rhs) <= 1real / 64real
    &&& budget(p.end as int) <= real_dy(c.abs_tol)
}

pub(super) fn parse_dot(s: &OpSpec, single_warp: bool) -> (out: Option<(ContractionSpec, Plan)>)
    ensures
        out is Some ==> dot_spec(s, &out->Some_0.0, out->Some_0.1),
{
    if s.domain.dims.len() != 1 || s.domain.buffers.len() != 3 || s.effects.access.len() != 3
        || s.effects.null_slot_protected.len() != 3
        || !matches!(s.numerics.min_acc_dtype,Storage::F32) {
        return None;
    }
    let c = match_contraction_spec(s)?;
    if c.lhs_buf != 0 || c.rhs_buf != 1 || c.out_buf != 2 || !matches!(c.out_dtype,Storage::F32)
        || !matches!(c.epilogue,EpilogueOp::Identity)
        || !matches!(c.m_dim,DimSource::Sym{dim_id:0,..}) || c.m_dim.max_u64() > 4096 {
        return None;
    }
    let DimSource::Const(n) = c.n_dim else {
        return None;
    };
    let DimSource::Const(k) = c.k_dim else {
        return None;
    };
    if n == 0 || n > 155648 || n % 32 != 0 || k == 0 || k > 155648 {
        return None;
    }
    if !c.batch_dims.is_empty() {
        return None;
    }
    let end = ((k + 15) / 16 * 16) as u32;
    let bound = CoreDy { m: 1, e: -6 };
    let error = CoreDy { m: end as i128, e: -18 };
    if !le(c.bound_lhs, bound) || !le(c.bound_rhs, bound) || !le(error, c.abs_tol) {
        return None;
    }
    proof {
        lemma_dy_scale(bound);
        lemma_dy_scale(error);
        reveal(vstd::arithmetic::power::pow);
        assert(two(-6) == 1real / 64real && two(-18) == 1real / 262144real) by (compute);
        assert(real_dy(error) == budget(end as int));
    }
    Some((c, Plan { n: n as u32, k: k as u32, end, splits: 1, single_warp }))
}

} // verus!
