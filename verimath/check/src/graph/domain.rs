//! Static, independently sized F32 vectors. Old-value ranges require readable
//! access; other effects, output definitions and policies are checked separately.
use crate::numerics::*;
use verimath_model::number::*;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use verimath_model::rounding::*;
use vstd::prelude::*;

verus! {

pub open spec fn static_f32_buffer(b: &BufferDecl) -> bool {
    &&& b.dtype == Storage::F32
    &&& match b.value_range {
        Some(r) => real_dy(r.lo) <= 0real <= real_dy(r.hi),
        None => true,
    }
    &&& b.elem_invariant is None
    &&& b.shape@.len() == 1
    &&& b.shape@[0] is Const
    &&& 1 <= b.shape@[0]->Const_val <= 4294967296
}

/// Both buffer IDs and element indices fit in u32, including the last
/// index of a vector of length 2^32.
pub open spec fn static_f32(s: &OpSpec) -> bool {
    &&& s.domain.dims@.len() == 0
    &&& s.domain.scalars@.len() == 0
    &&& s.domain.constraints@.len() == 0
    &&& s.domain.buffers@.len() <= 4294967296
    &&& forall|bid: int|
        0 <= bid < s.domain.buffers@.len() ==> {
            let b = #[trigger] &s.domain.buffers@[bid];
            &&& static_f32_buffer(b)
            &&& b.value_range is Some ==> readable_buffer(s, bid)
        }
}

/// False means unsupported, not that the specification is invalid.
pub fn supports_static_f32(s: &OpSpec) -> (ok: bool)
    ensures
        ok == static_f32(s),
{
    let d = &s.domain;
    if !d.dims.is_empty() || !d.scalars.is_empty() || !d.constraints.is_empty()
        || d.buffers.len() as u64 > 4294967296u64 {
        return false;
    }
    let mut i = 0;
    while i < d.buffers.len()
        invariant
            d == &s.domain,
            d.dims@.len() == 0,
            d.scalars@.len() == 0,
            d.constraints@.len() == 0,
            i <= d.buffers.len() <= 4294967296,
            forall|j: int|
                0 <= j < i ==> {
                    let b = #[trigger] &d.buffers@[j];
                    &&& static_f32_buffer(b)
                    &&& b.value_range is Some ==> readable_buffer(s, j)
                },
        decreases d.buffers.len() - i,
    {
        let b = &d.buffers[i];
        if !matches!(b.dtype, Storage::F32) || b.elem_invariant.is_some() || b.shape.len() != 1 {
            return false;
        }
        if let Some(r) = &b.value_range {
            proof {
                lemma_dy_nonneg_iff(r.lo);
                lemma_dy_nonneg_iff(r.hi);
                lemma_rat_abs(rat_zero());
                lemma_rat_compare(dy_to_rat(r.lo), rat_zero());
                lemma_rat_compare(rat_zero(), dy_to_rat(r.hi));
            }
            if r.lo.m > 0 || r.hi.m < 0 || i >= s.effects.access.len()
                || !matches!(s.effects.access[i], Access::In | Access::InOut) {
                return false;
            }
        }
        match &b.shape[0] {
            Extent::Const { val } => {
                if *val == 0 || *val > 4294967296u64 {
                    return false;
                }
            },
            _ => return false,
        }
        i += 1;
    }
    true
}

pub open spec fn static_f32_len(s: &OpSpec, bid: int) -> int
    recommends
        static_f32(s),
        0 <= bid < s.domain.buffers@.len(),
{
    s.domain.buffers@[bid].shape@[0]->Const_val as int
}

/// The declared extent fixes the shape even for an Out buffer without
/// initial contents, and does not depend on any input validity premise.
pub proof fn lemma_static_f32_shape(s: &OpSpec, inp: &InputState, bid: int)
    requires
        static_f32(s),
        0 <= bid < s.domain.buffers@.len(),
    ensures
        bid as u32 == bid,
        buffer_dtype_at(s, bid) == Storage::F32,
        s.domain.buffers@[bid].shape@.len() == 1,
        s.domain.buffers@[bid].shape@[0] == (Extent::Const { val: static_f32_len(s, bid) as u64 }),
        1 <= static_f32_len(s, bid) <= 4294967296,
        buffer_shape(s, inp, bid) == seq![static_f32_len(s, bid)],
        positive(buffer_shape(s, inp, bid)),
        size(buffer_shape(s, inp, bid)) == static_f32_len(s, bid),
{
    let b = &s.domain.buffers@[bid];
    let n = static_f32_len(s, bid);
    let sh = buffer_shape(s, inp, bid);
    assert(static_f32_buffer(b));
    assert(extent(b.shape@[0], inp.dims) == n);
    assert(sh =~= seq![n]);
    assert(positive(sh));
    reveal_with_fuel(size, 2);
    assert(size(sh.skip(1)) == 1);
    vstd::arithmetic::mul::lemma_mul_basics(n);
}

/// Bridge a flat Read index to the original tensor, not to the witness
/// used for nonemptiness. Out buffers need not have finite old contents.
pub proof fn lemma_static_f32_index(s: &OpSpec, inp: &InputState, bid: int, i: int)
    requires
        static_f32(s),
        0 <= bid < s.domain.buffers@.len(),
    ensures
        inside(buffer_shape(s, inp, bid), seq![i]) == (0 <= i < static_f32_len(s, bid)),
        0 <= i < static_f32_len(s, bid) ==> coord(buffer_shape(s, inp, bid), i) == seq![i],
        input_valid(s, inp) && readable_buffer(s, bid) && 0 <= i < static_f32_len(s, bid)
            ==> Storage::F32.finite(old_bits(inp, bid, seq![i])),
{
    lemma_static_f32_shape(s, inp, bid);
    let n = static_f32_len(s, bid);
    let sh = buffer_shape(s, inp, bid);
    assert(seq![i][0] == i);
    assert(inside(sh, seq![i]) == (0 <= i < n));
    if 0 <= i < n {
        assert(size(sh.skip(1)) == 1);
        vstd::arithmetic::div_mod::lemma_small_mod(i as nat, n as nat);
        assert(coord(sh, i)[0] == i);
        assert(coord(sh, i) =~= seq![i]);
        if input_valid(s, inp) && readable_buffer(s, bid) {
            assert(buffer_input_ok(s, inp, bid));
            assert(old_bits(inp, bid, seq![i]) == ((inp.tensors)(bid as u32).at)(seq![i]));
        }
    }
}

/// An input range constrains the decoded original word, not its encoding.
pub proof fn lemma_static_f32_range(s: &OpSpec, inp: &InputState, bid: int, i: int)
    requires
        static_f32(s),
        input_valid(s, inp),
        0 <= bid < s.domain.buffers@.len(),
        0 <= i < static_f32_len(s, bid),
        readable_buffer(s, bid),
    ensures
        match s.domain.buffers@[bid].value_range {
            Some(r) => real_dy(r.lo) <= Storage::F32.decode(old_bits(inp, bid, seq![i])) <= real_dy(
                r.hi,
            ),
            None => true,
        },
{
    lemma_static_f32_index(s, inp, bid, i);
    assert(buffer_input_ok(s, inp, bid));
    assert(old_bits(inp, bid, seq![i]) == ((inp.tensors)(bid as u32).at)(seq![i]));
}

/// Every declared tensor has its own shape and contains only +0 codes.
pub open spec fn static_f32_zero_input(s: &OpSpec) -> InputState
    recommends
        static_f32(s),
{
    InputState {
        dims: |_: u32| 0int,
        scalar_bits: |_: u32| 0int,
        tensors: |bid: u32|
            bit_tensor(
                if bid < s.domain.buffers@.len() {
                    seq![static_f32_len(s, bid as int)]
                } else {
                    Seq::empty()
                },
                true,
                |_: Shape| 0int,
            ),
    }
}

pub proof fn lemma_static_f32_domain(s: &OpSpec)
    requires
        static_f32(s),
        effects_well_formed(s),
    ensures
        domain_well_formed(s),
        constraints_defined(s),
        domain_assumptions(s, &static_f32_zero_input(s)),
        constraints_hold(s, &static_f32_zero_input(s)),
{
    assert forall|bid: int|
        #![trigger s.domain.buffers@[bid]]
        0 <= bid < s.domain.buffers@.len() implies buffer_well_formed(s, bid) by {
        let b = &s.domain.buffers@[bid];
        assert(static_f32_buffer(b));
        assert(extent_well_formed(s.domain.dims@, b.shape@[0]));
        assert(shape_well_formed(s.domain.dims@, b.shape@));
    }
    assert(domain_well_formed(s));
    reveal(vstd::arithmetic::power::pow);
    assert(Storage::F32.finite(0) && Storage::F32.decode(0) == 0real) by (compute);
    assert(Storage::F32.finite(0x80000000) && Storage::F32.decode(0x80000000) == 0real)
        by (compute);
    let inp = static_f32_zero_input(s);
    assert forall|bid: int|
        #![trigger s.domain.buffers@[bid]]
        0 <= bid < s.domain.buffers@.len() implies buffer_input_ok(s, &inp, bid) by {
        lemma_static_f32_shape(s, &inp, bid);
        let range = s.domain.buffers@[bid].value_range;
        // Even a singleton [0, 0] admits both signs of zero.
        assert(input_bits_value_ok(Storage::F32, 0x80000000, range));
        assert(input_bits_value_ok(Storage::F32, 0, range));
        let t = (inp.tensors)(bid as u32);
        assert(t.defined && t.dims == buffer_shape(s, &inp, bid));
        assert forall|p: Shape| inside(t.dims, p) implies input_bits_value_ok(
            Storage::F32,
            #[trigger] (t.at)(p),
            range,
        ) by {}
    }
    assert(domain_assumptions(s, &inp));
}

/// The model additionally requires the full contract to be well formed
/// before it calls any witness a valid input.
pub proof fn lemma_static_f32_nonempty(s: &OpSpec)
    requires
        static_f32(s),
        well_formed(s),
    ensures
        input_valid(s, &static_f32_zero_input(s)),
        input_domain_nonempty(s),
{
    lemma_static_f32_domain(s);
    let inp = static_f32_zero_input(s);
    assert(domain_assumptions(s, &inp) && constraints_hold(s, &inp));
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;
    use verimath_model::{CoreDy, CoreValueRange};

    const LIMIT: u64 = 1 << 32;

    fn vectors() -> OpSpec {
        OpSpec {
            domain: Domain {
                dims: vec![],
                scalars: vec![],
                constraints: vec![],
                buffers: [1, 7, LIMIT]
                    .into_iter()
                    .map(|val| BufferDecl {
                        dtype: Storage::F32,
                        shape: vec![Extent::Const { val }],
                        value_range: None,
                        elem_invariant: None,
                    })
                    .collect(),
            },
            effects: Effects {
                access: vec![Access::In, Access::Out, Access::InOut],
                null_slot_protected: vec![false, false, true],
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
                output_tolerance: vec![],
            },
        }
    }

    #[test]
    fn independent_lengths_include_both_endpoints() {
        let mut s = vectors();
        assert!(supports_static_f32(&s));
        s.domain.buffers[2].shape[0] = Extent::Const { val: LIMIT + 1 };
        assert!(!supports_static_f32(&s));
        s.domain.buffers[2].shape[0] = Extent::Const { val: LIMIT - 1 };
        assert!(supports_static_f32(&s));
        s.domain.buffers[1].shape[0] = Extent::Const { val: 0 };
        assert!(!supports_static_f32(&s));
    }

    #[test]
    fn only_literal_rank_one_f32_shapes() {
        let mut s = vectors();
        for shape in [
            vec![],
            vec![Extent::Const { val: 1 }, Extent::Const { val: 7 }],
            vec![Extent::Dim { dim_id: 0 }],
            vec![Extent::CeilDiv(Box::new(Extent::Const { val: 7 }), 1)],
        ] {
            s.domain.buffers[1].shape = shape;
            assert!(!supports_static_f32(&s));
        }
        let mut s = vectors();
        s.domain.buffers[0].dtype = Storage::U32;
        assert!(!supports_static_f32(&s));
    }

    #[test]
    fn ranges_are_closed_on_readable_old_values_only() {
        let mut s = vectors();
        let zero = CoreDy { m: 0, e: i64::MIN };
        s.domain.buffers[2].value_range = Some(CoreValueRange { lo: zero, hi: zero });
        assert!(supports_static_f32(&s));
        for e in [0, -1, i64::MIN, i64::MAX] {
            s.domain.buffers[0].value_range = Some(CoreValueRange {
                lo: CoreDy { m: -1, e },
                hi: CoreDy { m: 1, e },
            });
            assert!(supports_static_f32(&s));
        }
        s.domain.buffers[1].value_range = s.domain.buffers[0].value_range;
        assert!(!supports_static_f32(&s));
        s.domain.buffers[1].value_range = None;
        s.effects.access.pop();
        assert!(!supports_static_f32(&s));
    }

    #[test]
    fn even_nonempty_ranges_must_include_zero() {
        let mut s = vectors();
        for (lo, hi) in [(1, 2), (-2, -1), (1, -1)] {
            s.domain.buffers[0].value_range = Some(CoreValueRange {
                lo: CoreDy { m: lo, e: -149 },
                hi: CoreDy { m: hi, e: -149 },
            });
            assert!(!supports_static_f32(&s));
        }
    }

    #[test]
    fn additional_input_declarations_are_unsupported() {
        let mut s = vectors();
        s.domain.dims.push(DimBound {
            min: 1,
            max: 7,
            multiple_of: 1,
        });
        assert!(!supports_static_f32(&s));
        s.domain.dims.clear();
        s.domain.scalars.push(ScalarDecl {
            dtype: Storage::F32,
            binds_dim: None,
            positive: false,
            value_range: None,
        });
        assert!(!supports_static_f32(&s));
        s.domain.scalars.clear();
        s.math.nodes.push(Expr::BoolLit { bool_val: true });
        s.domain.constraints.push(ValueId { node: 0, output: 0 });
        assert!(!supports_static_f32(&s));
        s.domain.constraints.clear();
        s.domain.buffers[0].elem_invariant = Some(Uniqueness::Unique);
        assert!(!supports_static_f32(&s));
    }
}
