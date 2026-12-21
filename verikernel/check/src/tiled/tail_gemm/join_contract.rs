//! Certify a two-plane F32 addition over [M, N] without requiring
//! any particular expression IDs, scalar contents or register hints.
use super::contract::le;
use super::grid::*;
use super::pair::*;
use super::plan::Plan;
use verimath_check::model_proofs::opspec::value::*;
use verimath_check::verigraph::check_spec_well_formed;
use verimath_model::number::*;
use verimath_model::opspec::{Extent, Mode};
use verimath_model::CoreDy;

verus! {

pub open spec fn dimensions(s: &OpSpec, n: u32) -> bool {
    let a = s.domain.buffers@[0];
    let b = s.domain.buffers@[1];
    let d = s.domain.dims@[0];
    let sc = s.domain.scalars@[0];
    let m = Extent::Dim { dim_id: 0 };
    let cols = Extent::Const { val: n as u64 };
    &&& s.domain.dims@.len() == 1 && d.min == 1 && 1 <= d.max <= 4096 && d.multiple_of == 1
    &&& s.domain.scalars@.len() == 1 && sc.dtype == Storage::U32
    &&& sc.binds_dim == Some(0u32) && sc.value_range is None
    &&& s.domain.constraints@.len() == 0
    &&& s.domain.buffers@.len() == 2
    &&& a.shape@ == seq![Extent::Const { val: 2 }, m, cols] && b.shape@ == seq![m, cols]
    &&& a.dtype == Storage::F32 && a.elem_invariant is None && b.dtype == Storage::F32
    &&& access_at(s, 0) == Some(Access::In) && access_at(s, 1) == Some(Access::Out)
    &&& !null_slot_protected_at(s, 1)
    &&& 32 <= n <= 155648 && n % 32 == 0
}

pub open spec fn join_spec(s: &OpSpec, p: Plan) -> bool {
    let vr = s.domain.buffers@[0].value_range;
    &&& well_formed(s)
    &&& dimensions(s, p.n) && p.k == 0 && p.end == 0 && p.splits == 1
    &&& vr is Some && -64real <= real_dy(vr->Some_0.lo) <= 0real <= real_dy(vr->Some_0.hi) <= 64real
    &&& s.math.outputs@.len() == 1 && s.math.outputs@[0].target == 1
    &&& formula(s, s.math.outputs@[0].body, p.n)
    &&& s.numerics.mode == Mode::ExactAlgebraic && s.numerics.min_acc_dtype == Storage::F32
    &&& match resolved_policy(s, 1) {
        Some(TolerancePolicy::Bounded { abs_tol, rel_tol, .. }) => real_dy(abs_tol) >= 1real
            / 131072real && real_dy(rel_tol) >= 0real,
        _ => false,
    }
}

fn shape_check(s: &OpSpec) -> (out: Option<u32>)
    ensures
        out is Some ==> dimensions(s, out->Some_0),
{
    let d = &s.domain;
    if d.dims.len() != 1 || d.scalars.len() != 1 || d.buffers.len() != 2
        || !d.constraints.is_empty() || s.effects.access.len() != 2
        || s.effects.null_slot_protected.len() != 2 {
        return None;
    }
    let dim = d.dims[0];
    let sc = &d.scalars[0];
    let a = &d.buffers[0];
    let b = &d.buffers[1];
    if dim.min != 1 || dim.multiple_of != 1 || dim.max < 1 || dim.max > 4096
        || !matches!(sc.dtype,Storage::U32) || !matches!(sc.binds_dim,Some(0))
        || sc.value_range.is_some() || !matches!(s.effects.access[0],Access::In)
        || !matches!(s.effects.access[1],Access::Out) || s.effects.null_slot_protected[1]
        || !matches!(a.dtype,Storage::F32) || !matches!(b.dtype,Storage::F32)
        || a.elem_invariant.is_some() || a.shape.len() != 3 || b.shape.len() != 2
        || !matches!(a.shape[0],Extent::Const{val:2}) || !matches!(a.shape[1],Extent::Dim{dim_id:0})
        || !matches!(b.shape[0],Extent::Dim{dim_id:0}) {
        return None;
    }
    let Extent::Const { val: n } = b.shape[1] else {
        return None;
    };
    let Extent::Const { val: cols } = a.shape[2] else {
        return None;
    };
    if n != cols || n == 0 || n > 155648 || n % 32 != 0 {
        return None;
    }
    proof {
        let m = Extent::Dim { dim_id: 0 };
        let col = Extent::Const { val: n };
        assert(a.shape@ =~= seq![Extent::Const { val: 2 }, m, col]);
        assert(b.shape@ =~= seq![m, col]);
    }
    Some(n as u32)
}

pub(super) fn parse_join(s: &OpSpec, single_warp: bool) -> (out: Option<Plan>)
    ensures
        out is Some ==> join_spec(s, out->Some_0),
{
    let n = shape_check(s)?;
    if !matches!(s.numerics.min_acc_dtype,Storage::F32)
        || !matches!(s.numerics.mode,Mode::ExactAlgebraic) || s.math.outputs.len() != 1
        || s.math.outputs[0].target != 1 || s.numerics.output_tolerance.len() != 2
        || check_spec_well_formed(s).is_err() || !check_pair(s, s.math.outputs[0].body, n) {
        return None;
    }
    let range = s.domain.buffers[0].value_range?;
    let policy = match s.numerics.output_tolerance[1] {
        Some(p) => p,
        None => s.numerics.default_tolerance?,
    };
    let TolerancePolicy::Bounded { abs_tol, rel_tol, .. } = policy else {
        return None;
    };
    let lo = CoreDy { m: -1, e: 6 };
    let hi = CoreDy { m: 1, e: 6 };
    let eps = CoreDy { m: 1, e: -17 };
    let zero = CoreDy { m: 0, e: 0 };
    if !le(lo, range.lo) || !le(range.lo, zero) || !le(zero, range.hi) || !le(range.hi, hi) || !le(
        eps,
        abs_tol,
    ) || !le(zero, rel_tol) {
        return None;
    }
    proof {
        lemma_dy_scale(lo);
        lemma_dy_scale(hi);
        lemma_dy_scale(eps);
        lemma_dy_scale(zero);
        reveal(vstd::arithmetic::power::pow);
        assert(two(6) == 64real && two(-17) == 1real / 131072real && two(0) == 1real) by (compute);
    }
    Some(Plan { n, k: 0, end: 0, splits: 1, single_warp })
}

} // verus!
