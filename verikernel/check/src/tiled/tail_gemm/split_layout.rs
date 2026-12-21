//! Parse BF16 input views and the two contiguous F32 output planes.
use super::contract::le;
use super::grid::*;
use super::plan::Plan;
use super::round::*;
use super::split_sum;
use verimath_check::model_proofs::opspec::value::*;
use verimath_check::verigraph::check_spec_well_formed;
use verimath_model::number::*;
use verimath_model::opspec::{Extent, Mode};
use verimath_model::CoreDy;

verus! {

pub open spec fn operand(s: &OpSpec, b: int) -> bool {
    let a = s.domain.buffers@[b];
    let vr = a.value_range;
    &&& a.dtype == Storage::Bf16 && a.elem_invariant is None
    &&& access_at(s, b) == Some(Access::In)
    &&& vr is Some && -1real / 64real <= real_dy(vr->Some_0.lo) <= 0real <= real_dy(vr->Some_0.hi)
        <= 1real / 64real
}

fn bounded(s: &OpSpec, b: usize) -> (ok: bool)
    requires
        b < s.domain.buffers@.len(),
        b < s.effects.access@.len(),
    ensures
        ok ==> operand(s, b as int),
{
    let a = &s.domain.buffers[b];
    let Some(r) = a.value_range else {
        return false;
    };
    let lo = CoreDy { m: -1, e: -6 };
    let hi = CoreDy { m: 1, e: -6 };
    let zero = CoreDy { m: 0, e: 0 };
    proof {
        lemma_dy_scale(lo);
        lemma_dy_scale(hi);
        lemma_dy_scale(zero);
        reveal(vstd::arithmetic::power::pow);
        assert(two(-6) == 1real / 64real && two(0) == 1real) by (compute);
    }
    let bf16 = matches!(a.dtype,Storage::Bf16);
    bf16 && a.elem_invariant.is_none() && matches!(s.effects.access[b],Access::In) && le(lo, r.lo)
        && le(r.lo, zero) && le(zero, r.hi) && le(r.hi, hi)
}

pub open spec fn dimensions(s: &OpSpec, p: Plan) -> bool {
    let d = s.domain.dims@[0];
    let sc = s.domain.scalars@[0];
    let m = Extent::Dim { dim_id: 0 };
    let n = Extent::Const { val: p.n as u64 };
    let k = Extent::Const { val: p.k as u64 };
    let z = Extent::Const { val: 2 };
    &&& s.domain.dims@.len() == 1 && d.min == 1 && 1 <= d.max <= 4096 && d.multiple_of == 1
    &&& s.domain.scalars@.len() == 1 && sc.dtype == Storage::U32
    &&& sc.binds_dim == Some(0u32) && sc.value_range is None
    &&& s.domain.constraints@.len() == 0 && s.domain.buffers@.len() == 3
    &&& s.domain.buffers@[0].shape@ == seq![m, z, k]
    &&& s.domain.buffers@[1].shape@ == seq![n, z, k]
    &&& s.domain.buffers@[2].shape@ == seq![z, m, n]
    &&& operand(s, 0) && operand(s, 1)
    &&& s.domain.buffers@[2].dtype == Storage::F32
    &&& access_at(s, 2) == Some(Access::Out) && !null_slot_protected_at(s, 2)
    &&& 32 <= p.n <= 155648 && p.n % 32 == 0 && 0 < p.k <= p.end <= 155648 && p.splits == 2
}

pub open spec fn split_spec(s: &OpSpec, p: Plan) -> bool {
    &&& well_formed(s)
    &&& dimensions(s, p)
    &&& s.math.outputs@.len() == 1 && s.math.outputs@[0].target == 2
    &&& split_sum::result(s, s.math.outputs@[0].body, p)
    &&& s.numerics.mode == Mode::ExactAlgebraic && s.numerics.min_acc_dtype == Storage::F32
    &&& match resolved_policy(s, 2) {
        Some(TolerancePolicy::Bounded { abs_tol, rel_tol, .. }) => real_dy(abs_tol) >= budget(
            p.end as int,
        ) && real_dy(rel_tol) >= 0real,
        _ => false,
    }
}

fn shape(s: &OpSpec, single_warp: bool) -> (out: Option<Plan>)
    ensures
        out is Some ==> dimensions(s, out->Some_0),
{
    let d = &s.domain;
    if d.dims.len() != 1 || d.scalars.len() != 1 || d.buffers.len() != 3
        || !d.constraints.is_empty() || s.effects.access.len() != 3
        || s.effects.null_slot_protected.len() != 3 || !bounded(s, 0) || !bounded(s, 1) {
        return None;
    }
    let dim = d.dims[0];
    let sc = &d.scalars[0];
    let a = &d.buffers[0].shape;
    let b = &d.buffers[1].shape;
    let c = &d.buffers[2].shape;
    if dim.min != 1 || dim.multiple_of != 1 || dim.max < 1 || dim.max > 4096
        || !matches!(sc.dtype,Storage::U32) || !matches!(sc.binds_dim,Some(0))
        || sc.value_range.is_some() || !matches!(s.effects.access[2],Access::Out)
        || s.effects.null_slot_protected[2] || !matches!(d.buffers[2].dtype,Storage::F32) || a.len()
        != 3 || b.len() != 3 || c.len() != 3 || !matches!(a[0],Extent::Dim{dim_id:0})
        || !matches!(a[1],Extent::Const{val:2}) || !matches!(b[1],Extent::Const{val:2})
        || !matches!(c[0],Extent::Const{val:2}) || !matches!(c[1],Extent::Dim{dim_id:0}) {
        return None;
    }
    let Extent::Const { val: n } = b[0] else {
        return None;
    };
    let Extent::Const { val: k } = b[2] else {
        return None;
    };
    if !matches!(c[2],Extent::Const{val} if val==n) || !matches!(a[2],Extent::Const{val} if val==k)
        || n == 0 || n % 32 != 0 || n > 155648 || k == 0 || k > 155648 {
        return None;
    }
    proof {
        let m = Extent::Dim { dim_id: 0 };
        let cols = Extent::Const { val: n };
        let depth = Extent::Const { val: k };
        let z = Extent::Const { val: 2 };
        assert(a@ =~= seq![m, z, depth]);
        assert(b@ =~= seq![cols, z, depth]);
        assert(c@ =~= seq![z, m, cols]);
    }
    Some(
        Plan { n: n as u32, k: k as u32, end: ((k + 15) / 16 * 16) as u32, splits: 2, single_warp },
    )
}

pub(super) fn parse(s: &OpSpec, single_warp: bool) -> (out: Option<Plan>)
    ensures
        out is Some ==> split_spec(s, out->Some_0),
{
    let p = shape(s, single_warp)?;
    if !matches!(s.numerics.min_acc_dtype,Storage::F32)
        || !matches!(s.numerics.mode,Mode::ExactAlgebraic) || s.math.outputs.len() != 1
        || s.math.outputs[0].target != 2 || s.numerics.output_tolerance.len() != 3
        || check_spec_well_formed(s).is_err() || !split_sum::check(s, s.math.outputs[0].body, p) {
        return None;
    }
    let policy = match s.numerics.output_tolerance[2] {
        Some(v) => v,
        None => s.numerics.default_tolerance?,
    };
    let TolerancePolicy::Bounded { abs_tol, rel_tol, .. } = policy else {
        return None;
    };
    let error = CoreDy { m: p.end as i128, e: -18 };
    let zero = CoreDy { m: 0, e: 0 };
    if !le(error, abs_tol) || !le(zero, rel_tol) {
        return None;
    }
    proof {
        lemma_dy_scale(error);
        lemma_dy_scale(zero);
        reveal(vstd::arithmetic::power::pow);
        assert(two(-18) == 1real / 262144real && two(0) == 1real) by (compute);
        assert(real_dy(error) == budget(p.end as int));
    }
    Some(p)
}

} // verus!
