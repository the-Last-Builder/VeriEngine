//! Static, independently sized F32 and BF16 vectors. Old-value ranges require readable
//! access; other effects, output definitions and policies are checked separately.
use crate::model_proofs::rounding as rounding_proofs;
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

pub open spec fn vector_buffer(b: &BufferDecl) -> bool {
    &&& b.dtype is F32 || b.dtype is Bf16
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
pub open spec fn static_vectors(s: &OpSpec) -> bool {
    &&& s.domain.dims@.len() == 0
    &&& s.domain.scalars@.len() == 0
    &&& s.domain.constraints@.len() == 0
    &&& s.domain.buffers@.len() <= 4294967296
    &&& forall|bid: int|
        0 <= bid < s.domain.buffers@.len() ==> {
            let b = #[trigger] &s.domain.buffers@[bid];
            &&& vector_buffer(b)
            &&& b.value_range is Some ==> readable_buffer(s, bid)
        }
}

/// F32-specific numerical counterexamples need the narrower domain.
pub open spec fn static_f32(s: &OpSpec) -> bool {
    &&& static_vectors(s)
    &&& forall|i: int|
        0 <= i < s.domain.buffers@.len() ==> (#[trigger] s.domain.buffers@[i]).dtype == Storage::F32
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VectorDomain {
    F32,
    WithBf16,
    Unsupported,
}

/// Inspect each declaration once. Unsupported does not mean invalid.
pub fn vector_domain(s: &OpSpec) -> (out: VectorDomain)
    ensures
        (out !is Unsupported) == static_vectors(s),
        (out is F32) == static_f32(s),
{
    let d = &s.domain;
    if !d.dims.is_empty() || !d.scalars.is_empty() || !d.constraints.is_empty()
        || d.buffers.len() as u64 > 4294967296u64 {
        return VectorDomain::Unsupported;
    }
    let mut i = 0;
    let mut full = true;
    while i < d.buffers.len()
        invariant
            d == &s.domain,
            d.dims@.len() == 0,
            d.scalars@.len() == 0,
            d.constraints@.len() == 0,
            i <= d.buffers.len() <= 4294967296,
            full == (forall|j: int|
                0 <= j < i ==> (#[trigger] d.buffers@[j]).dtype == Storage::F32),
            forall|j: int|
                0 <= j < i ==> {
                    let b = #[trigger] &d.buffers@[j];
                    &&& vector_buffer(b)
                    &&& b.value_range is Some ==> readable_buffer(s, j)
                },
        decreases d.buffers.len() - i,
    {
        let b = &d.buffers[i];
        if !matches!(b.dtype, Storage::F32 | Storage::Bf16) || b.elem_invariant.is_some()
            || b.shape.len() != 1 {
            return VectorDomain::Unsupported;
        }
        if let Some(r) = &b.value_range {
            proof {
                lemma_dy_nonneg_iff(r.lo);
                lemma_dy_nonneg_iff(r.hi);
                rounding_proofs::lemma_rat_abs(rat_zero());
                rounding_proofs::lemma_rat_compare(dy_to_rat(r.lo), rat_zero());
                rounding_proofs::lemma_rat_compare(rat_zero(), dy_to_rat(r.hi));
            }
            if r.lo.m > 0 || r.hi.m < 0 || i >= s.effects.access.len()
                || !matches!(s.effects.access[i], Access::In | Access::InOut) {
                return VectorDomain::Unsupported;
            }
        }
        match &b.shape[0] {
            Extent::Const { val } => {
                if *val == 0 || *val > 4294967296u64 {
                    return VectorDomain::Unsupported;
                }
            },
            _ => return VectorDomain::Unsupported,
        }
        full = full && matches!(b.dtype,Storage::F32);
        i += 1;
    }
    if full {
        VectorDomain::F32
    } else {
        VectorDomain::WithBf16
    }
}

pub open spec fn vector_len(s: &OpSpec, bid: int) -> int
    recommends
        static_vectors(s),
        0 <= bid < s.domain.buffers@.len(),
{
    s.domain.buffers@[bid].shape@[0]->Const_val as int
}

/// The declared extent fixes the shape even for an Out buffer without
/// initial contents, and does not depend on any input validity premise.
pub proof fn lemma_vector_shape(s: &OpSpec, inp: &InputState, bid: int)
    requires
        static_vectors(s),
        0 <= bid < s.domain.buffers@.len(),
    ensures
        bid as u32 == bid,
        buffer_dtype_at(s, bid) is F32 || buffer_dtype_at(s, bid) is Bf16,
        s.domain.buffers@[bid].shape@.len() == 1,
        s.domain.buffers@[bid].shape@[0] == (Extent::Const { val: vector_len(s, bid) as u64 }),
        1 <= vector_len(s, bid) <= 4294967296,
        buffer_shape(s, inp, bid) == seq![vector_len(s, bid)],
        positive(buffer_shape(s, inp, bid)),
        size(buffer_shape(s, inp, bid)) == vector_len(s, bid),
{
    let b = &s.domain.buffers@[bid];
    let n = vector_len(s, bid);
    let sh = buffer_shape(s, inp, bid);
    assert(vector_buffer(b));
    assert(extent(b.shape@[0], inp.dims) == n);
    assert(sh =~= seq![n]);
    assert(positive(sh));
    reveal_with_fuel(size, 2);
    assert(size(sh.skip(1)) == 1);
    vstd::arithmetic::mul::lemma_mul_basics(n);
}

/// Bridge a flat Read index to the original tensor, not to the witness
/// used for nonemptiness. Out buffers need not have finite old contents.
pub proof fn lemma_vector_index(s: &OpSpec, inp: &InputState, bid: int, i: int)
    requires
        static_vectors(s),
        0 <= bid < s.domain.buffers@.len(),
    ensures
        inside(buffer_shape(s, inp, bid), seq![i]) == (0 <= i < vector_len(s, bid)),
        0 <= i < vector_len(s, bid) ==> coord(buffer_shape(s, inp, bid), i) == seq![i],
        input_valid(s, inp) && readable_buffer(s, bid) && 0 <= i < vector_len(s, bid)
            ==> buffer_dtype_at(s, bid).finite(old_bits(inp, bid, seq![i])),
{
    lemma_vector_shape(s, inp, bid);
    let n = vector_len(s, bid);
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
pub proof fn lemma_vector_range(s: &OpSpec, inp: &InputState, bid: int, i: int)
    requires
        static_vectors(s),
        input_valid(s, inp),
        0 <= bid < s.domain.buffers@.len(),
        0 <= i < vector_len(s, bid),
        readable_buffer(s, bid),
    ensures
        match s.domain.buffers@[bid].value_range {
            Some(r) => real_dy(r.lo) <= buffer_dtype_at(s, bid).decode(old_bits(inp, bid, seq![i]))
                <= real_dy(r.hi),
            None => true,
        },
{
    lemma_vector_index(s, inp, bid, i);
    assert(buffer_input_ok(s, inp, bid));
    assert(old_bits(inp, bid, seq![i]) == ((inp.tensors)(bid as u32).at)(seq![i]));
}

/// Every declared tensor has its own shape and contains only +0 codes.
pub open spec fn vector_zero_input(s: &OpSpec) -> InputState
    recommends
        static_vectors(s),
{
    InputState {
        dims: |_: u32| 0int,
        scalar_bits: |_: u32| 0int,
        tensors: |bid: u32|
            bit_tensor(
                if bid < s.domain.buffers@.len() {
                    seq![vector_len(s, bid as int)]
                } else {
                    Seq::empty()
                },
                true,
                |_: Shape| 0int,
            ),
    }
}

pub proof fn lemma_vector_domain(s: &OpSpec)
    requires
        static_vectors(s),
        effects_well_formed(s),
    ensures
        domain_well_formed(s),
        constraints_defined(s),
        domain_assumptions(s, &vector_zero_input(s)),
        constraints_hold(s, &vector_zero_input(s)),
{
    assert forall|bid: int|
        #![trigger s.domain.buffers@[bid]]
        0 <= bid < s.domain.buffers@.len() implies buffer_well_formed(s, bid) by {
        let b = &s.domain.buffers@[bid];
        assert(vector_buffer(b));
        assert(extent_well_formed(s.domain.dims@, b.shape@[0]));
        assert(shape_well_formed(s.domain.dims@, b.shape@));
    }
    assert(domain_well_formed(s));
    reveal(vstd::arithmetic::power::pow);
    assert(Storage::F32.finite(0) && Storage::F32.decode(0) == 0real) by (compute);
    assert(Storage::F32.finite(0x80000000) && Storage::F32.decode(0x80000000) == 0real)
        by (compute);
    assert(Storage::Bf16.finite(0) && Storage::Bf16.decode(0) == 0real) by (compute);
    assert(Storage::Bf16.finite(0x8000) && Storage::Bf16.decode(0x8000) == 0real) by (compute);
    let inp = vector_zero_input(s);
    assert forall|bid: int|
        #![trigger s.domain.buffers@[bid]]
        0 <= bid < s.domain.buffers@.len() implies buffer_input_ok(s, &inp, bid) by {
        lemma_vector_shape(s, &inp, bid);
        let range = s.domain.buffers@[bid].value_range;
        // Even a singleton [0, 0] admits both signs of zero.
        let dtype = buffer_dtype_at(s, bid);
        assert(input_bits_value_ok(
            dtype,
            if dtype is Bf16 {
                0x8000int
            } else {
                0x80000000int
            },
            range,
        ));
        assert(input_bits_value_ok(dtype, 0, range));
        let t = (inp.tensors)(bid as u32);
        assert(t.defined && t.dims == buffer_shape(s, &inp, bid));
        assert forall|p: Shape| inside(t.dims, p) implies input_bits_value_ok(
            dtype,
            #[trigger] (t.at)(p),
            range,
        ) by {}
    }
    assert(domain_assumptions(s, &inp));
}

/// The model additionally requires the full contract to be well formed
/// before it calls any witness a valid input.
pub proof fn lemma_vector_nonempty(s: &OpSpec)
    requires
        static_vectors(s),
        well_formed(s),
    ensures
        input_valid(s, &vector_zero_input(s)),
        input_domain_nonempty(s),
{
    lemma_vector_domain(s);
    let inp = vector_zero_input(s);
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
        assert_eq!(vector_domain(&s), VectorDomain::F32);
        s.domain.buffers[2].shape[0] = Extent::Const { val: LIMIT + 1 };
        assert_eq!(vector_domain(&s), VectorDomain::Unsupported);
        s.domain.buffers[2].shape[0] = Extent::Const { val: LIMIT - 1 };
        assert_eq!(vector_domain(&s), VectorDomain::F32);
        s.domain.buffers[1].shape[0] = Extent::Const { val: 0 };
        assert_eq!(vector_domain(&s), VectorDomain::Unsupported);
    }

    #[test]
    fn only_literal_rank_one_float_shapes() {
        let mut s = vectors();
        for shape in [
            vec![],
            vec![Extent::Const { val: 1 }, Extent::Const { val: 7 }],
            vec![Extent::Dim { dim_id: 0 }],
            vec![Extent::CeilDiv(Box::new(Extent::Const { val: 7 }), 1)],
        ] {
            s.domain.buffers[1].shape = shape;
            assert_eq!(vector_domain(&s), VectorDomain::Unsupported);
        }
        let mut s = vectors();
        s.domain.buffers[0].dtype = Storage::U32;
        assert_eq!(vector_domain(&s), VectorDomain::Unsupported);
    }

    #[test]
    fn mixed_declarations_preserve_range_and_access_requirements() {
        let mut s = vectors();
        s.domain.buffers[0].dtype = Storage::Bf16;
        assert_eq!(vector_domain(&s), VectorDomain::WithBf16);
        for b in &mut s.domain.buffers {
            b.dtype = Storage::Bf16;
        }
        assert_eq!(vector_domain(&s), VectorDomain::WithBf16);
        let zero = CoreDy { m: 0, e: 0 };
        s.domain.buffers[1].value_range = Some(CoreValueRange { lo: zero, hi: zero });
        assert_eq!(vector_domain(&s), VectorDomain::Unsupported);
        s.effects.access[1] = Access::InOut;
        assert_eq!(vector_domain(&s), VectorDomain::WithBf16);
        s.domain.buffers[2].dtype = Storage::F16;
        assert_eq!(vector_domain(&s), VectorDomain::Unsupported);
    }

    #[test]
    fn ranges_are_closed_on_readable_old_values_only() {
        let mut s = vectors();
        let zero = CoreDy { m: 0, e: i64::MIN };
        s.domain.buffers[2].value_range = Some(CoreValueRange { lo: zero, hi: zero });
        assert_eq!(vector_domain(&s), VectorDomain::F32);
        for e in [0, -1, i64::MIN, i64::MAX] {
            s.domain.buffers[0].value_range = Some(CoreValueRange {
                lo: CoreDy { m: -1, e },
                hi: CoreDy { m: 1, e },
            });
            assert_eq!(vector_domain(&s), VectorDomain::F32);
        }
        s.domain.buffers[1].value_range = s.domain.buffers[0].value_range;
        assert_eq!(vector_domain(&s), VectorDomain::Unsupported);
        s.domain.buffers[1].value_range = None;
        s.effects.access.pop();
        assert_eq!(vector_domain(&s), VectorDomain::Unsupported);
    }

    #[test]
    fn even_nonempty_ranges_must_include_zero() {
        let mut s = vectors();
        for (lo, hi) in [(1, 2), (-2, -1), (1, -1)] {
            s.domain.buffers[0].value_range = Some(CoreValueRange {
                lo: CoreDy { m: lo, e: -149 },
                hi: CoreDy { m: hi, e: -149 },
            });
            assert_eq!(vector_domain(&s), VectorDomain::Unsupported);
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
        assert_eq!(vector_domain(&s), VectorDomain::Unsupported);
        s.domain.dims.clear();
        s.domain.scalars.push(ScalarDecl {
            dtype: Storage::F32,
            binds_dim: None,
            positive: false,
            value_range: None,
        });
        assert_eq!(vector_domain(&s), VectorDomain::Unsupported);
        s.domain.scalars.clear();
        s.math.nodes.push(Expr::BoolLit { bool_val: true });
        s.domain.constraints.push(ValueId { node: 0, output: 0 });
        assert_eq!(vector_domain(&s), VectorDomain::Unsupported);
        s.domain.constraints.clear();
        s.domain.buffers[0].elem_invariant = Some(Uniqueness::Unique);
        assert_eq!(vector_domain(&s), VectorDomain::Unsupported);
    }
}
