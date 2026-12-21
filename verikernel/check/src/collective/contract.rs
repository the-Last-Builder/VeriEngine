//! The frozen local OpSpec describes the symmetric storage and numerical
//! policy. The cross-rank formula is selected separately by the family.
use super::layout::*;
use super::numeric::*;
use verimath_check::verigraph::check_spec_well_formed;
use verimath_model::number::*;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

pub open spec fn dtype(b: int) -> Storage {
    if b == 1 {
        Storage::U32
    } else {
        Storage::Bf16
    }
}

pub open spec fn policy(p: Plan, s: &OpSpec) -> bool {
    &&& s.numerics.mode is ExactAlgebraic
    &&& s.numerics.min_acc_dtype is F32 && s.numerics.require_finite
    &&& resolved_policy(s, 1) == Some(TolerancePolicy::ExactBits)
    &&& if p.family is AllGather {
        resolved_policy(s, 2) == Some(TolerancePolicy::ExactBits)
    } else {
        resolved_policy(s, 2) matches Some(
            TolerancePolicy::Bounded { abs_tol, rel_tol, scale: ToleranceScale::Exact },
        ) && real_dy(abs_tol) == budget(p.world_size as int) && real_dy(rel_tol) == 0real
    }
}

/// The two local projections identify the contribution and the mailbox
/// state. A different source formula cannot silently change the operation.
pub open spec fn projection(m: &Math) -> bool {
    &&& m.nodes@.len() == 4 && m.outputs@.len() == 2
    &&& m.nodes@[0] == (Expr::Coord { axis: 0 })
    &&& m.nodes@[1] == (Expr::Read { buf: 0, index: ValueId { node: 0, output: 0 } })
    &&& m.nodes@[2] == (Expr::Coord { axis: 0 })
    &&& m.nodes@[3] == (Expr::Read { buf: 1, index: ValueId { node: 2, output: 0 } })
    &&& m.outputs@[0] == (OutputDef { target: 2, body: ValueId { node: 1, output: 0 } })
    &&& m.outputs@[1] == (OutputDef { target: 1, body: ValueId { node: 3, output: 0 } })
}

fn check_projection(m: &Math) -> (ok: bool)
    ensures
        ok ==> projection(m),
{
    m.nodes.len() == 4 && m.outputs.len() == 2 && matches!(&m.nodes[0],Expr::Coord { axis:0 })
        && matches!(&m.nodes[1],Expr::Read { buf:0,index:ValueId {node:0,output:0} })
        && matches!(&m.nodes[2],Expr::Coord { axis:0 })
        && matches!(&m.nodes[3],Expr::Read { buf:1,index:ValueId {node:2,output:0} })
        && matches!(&m.outputs[0],OutputDef { target:2,body:ValueId {node:1,output:0} })
        && matches!(&m.outputs[1],OutputDef { target:1,body:ValueId {node:3,output:0} })
}

pub open spec fn storage(p: Plan, s: &OpSpec) -> bool {
    &&& well_formed(s) && policy(p, s) && projection(&s.math)
    &&& s.domain.dims@.len() == 0 && s.domain.scalars@.len() == 0
    &&& s.domain.constraints@.len() == 0 && s.domain.buffers@.len() == 3
    &&& s.effects.access@ == seq![Access::In, Access::InOut, Access::Out]
    &&& forall|b: int|
        0 <= b < 3 ==> {
            let buf = #[trigger] &s.domain.buffers@[b];
            &&& buf.dtype == dtype(b)
            &&& buf.shape@.len() == 1
            &&& buf.shape@[0] == (Extent::Const { val: (8 * p.world_size) as u64 })
            &&& buf.elem_invariant is None && !s.effects.null_slot_protected@[b]
            &&& if b == 0 && !(p.family is AllGather) {
                buf.value_range matches Some(r) && real_dy(r.lo) == -1real && real_dy(r.hi) == 1real
            } else {
                buf.value_range is None
            }
        }
}

fn check_policy(p: Plan, s: &OpSpec) -> (ok: bool)
    requires
        p.valid(),
    ensures
        ok ==> policy(p, s),
{
    let q = &s.numerics;
    if !matches!(q.mode, Mode::ExactAlgebraic) || !matches!(q.min_acc_dtype,Storage::F32)
        || !q.require_finite || q.output_tolerance.len() != 3 || q.output_tolerance[0].is_some()
        || q.output_tolerance[2].is_some()
        || !matches!(q.output_tolerance[1],Some(TolerancePolicy::ExactBits)) {
        return false;
    }
    if matches!(p.family, Family::AllGather) {
        let Some(TolerancePolicy::ExactBits) = q.default_tolerance else {
            return false;
        };
        return true;
    }
    let Some(TolerancePolicy::Bounded { abs_tol, rel_tol, scale: ToleranceScale::Exact }) =
        q.default_tolerance else {
        return false;
    };
    if abs_tol.m != 4097 * p.world_size as i128 || abs_tol.e != -20 || rel_tol.m != 0 || rel_tol.e
        != 0 {
        return false;
    }
    proof {
        reveal(dy_to_rat);
        reveal(dy_int_to_rat);
        reveal(vstd::arithmetic::power::pow);
        assert(vstd::arithmetic::power2::pow2(20) == 1048576 && vstd::arithmetic::power2::pow2(0)
            == 1) by (compute);
        assert(real_dy(abs_tol) == budget(p.world_size as int));
        assert(real_dy(CoreDy { m: 0, e: 0 }) == 0real) by (compute);
        assert(rel_tol == (CoreDy { m: 0, e: 0 }));
        assert(real_dy(rel_tol) == 0real);
        assert(policy(p, s));
    }
    true
}

pub(super) fn check(p: Plan, s: &OpSpec) -> (ok: bool)
    requires
        p.valid(),
    ensures
        ok ==> storage(p, s),
{
    if !check_projection(&s.math) || check_spec_well_formed(s).is_err() || !check_policy(p, s)
        || !s.domain.dims.is_empty() || !s.domain.scalars.is_empty()
        || !s.domain.constraints.is_empty() || s.domain.buffers.len() != 3 || s.effects.access.len()
        != 3 || s.effects.null_slot_protected.len() != 3
        || !matches!(s.effects.access[0],Access::In) || !matches!(s.effects.access[1],Access::InOut)
        || !matches!(s.effects.access[2],Access::Out) {
        return false;
    }
    assert(s.effects.access@ =~= seq![Access::In, Access::InOut, Access::Out]);
    let mut i = 0usize;
    while i < 3
        invariant
            i <= 3,
            p.valid(),
            s.domain.buffers.len() == 3,
            s.effects.null_slot_protected.len() == 3,
            forall|b: int|
                0 <= b < i ==> {
                    let buf = #[trigger] &s.domain.buffers@[b];
                    &&& buf.dtype == dtype(b)
                    &&& buf.shape@.len() == 1
                    &&& buf.shape@[0] == (Extent::Const { val: (8 * p.world_size) as u64 })
                    &&& buf.elem_invariant is None && !s.effects.null_slot_protected@[b]
                    &&& if b == 0 && !(p.family is AllGather) {
                        buf.value_range matches Some(r) && real_dy(r.lo) == -1real && real_dy(r.hi)
                            == 1real
                    } else {
                        buf.value_range is None
                    }
                },
        decreases 3 - i,
    {
        let b = &s.domain.buffers[i];
        if b.shape.len() != 1 || b.elem_invariant.is_some() || s.effects.null_slot_protected[i] || (
        i == 1 && !matches!(b.dtype,Storage::U32)) || (i != 1 && !matches!(b.dtype,Storage::Bf16)) {
            return false;
        }
        let Extent::Const { val } = &b.shape[0] else {
            return false;
        };
        if *val != 8 * p.world_size as u64 {
            return false;
        }
        if i == 0 && !matches!(p.family, Family::AllGather) {
            let Some(r) = b.value_range else {
                return false;
            };
            if r.lo.m != -1 || r.lo.e != 0 || r.hi.m != 1 || r.hi.e != 0 {
                return false;
            }
            proof {
                reveal(dy_to_rat);
                reveal(dy_int_to_rat);
                reveal(vstd::arithmetic::power::pow);
                assert(vstd::arithmetic::power2::pow2(0) == 1) by (compute);
                assert(real_dy(r.lo) == -1real && real_dy(r.hi) == 1real);
            }
        } else if b.value_range.is_some() {
            return false;
        }
        i += 1;
    }
    true
}

pub proof fn lemma_shape(p: Plan, s: &OpSpec, inp: &InputState, b: int)
    requires
        p.valid(),
        storage(p, s),
        0 <= b < 3,
    ensures
        buffer_dtype_at(s, b) == dtype(b),
        positive(buffer_shape(s, inp, b)),
        buffer_shape(s, inp, b) == seq![8 * p.world_size as int],
        size(buffer_shape(s, inp, b)) == 8 * p.world_size,
{
    let sh = buffer_shape(s, inp, b);
    let buf = &s.domain.buffers@[b];
    assert(verimath_model::opspec::tensor::extent(buf.shape@[0], inp.dims) == 8 * p.world_size);
    assert(sh =~= seq![8 * p.world_size as int]);
    assert(positive(sh));
    reveal_with_fuel(size, 2);
    assert(size(sh.skip(1)) == 1);
    assert(sh.len() == 1 && sh[0] == 8 * p.world_size);
    assert(size(sh) == (sh[0] as nat) * size(sh.skip(1)));
    assert(size(sh) == 8 * p.world_size);
}

} // verus!
