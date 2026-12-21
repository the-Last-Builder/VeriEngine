//! Runtime shapes, finite code ranges and an explicit nonempty-domain witness.
use super::binding::*;
use super::domain::*;
use super::layout::*;
use crate::tiled::tail_gemm::grid::*;
use verimath_check::model_proofs::opspec::value::*;
use verimath_model::number::*;
use vstd::arithmetic::power2::*;

verus! {

pub open spec fn values(k: Stage, b: int, w: int) -> bool {
    let d = k.dtype(b);
    let x = d.decode(w);
    &&& d.finite(w)
    &&& if k is Merge {
        if b == 0 {
            abs(x) <= 2304real
        } else if b == 1 {
            abs(x) <= 16real
        } else {
            240real <= x <= 2304real
        }
    } else if b < 3 {
        abs(x) <= 1real && (b < 2 && !(k is Direct) ==> abs(x) <= 1real / 8real)
    } else if b == 3 {
        0 <= w < 512
    } else {
        k.min_keys() <= w <= 4096
    }
}

pub proof fn bounds(k: Stage, b: int, w: int)
    requires
        0 <= b < k.inputs(),
    ensures
        values(k, b, w) == input_bits_value_ok(k.dtype(b), w, k.range(b)),
{
    let r = k.range(b)->Some_0;
    lemma_dy_scale(r.lo);
    lemma_dy_scale(r.hi);
    reveal(vstd::arithmetic::power::pow);
    assert(two(0) == 1real && two(-3) == 1real / 8real) by (compute);
    lemma2_to64();
    if k.dtype(b) is U32 && Storage::U32.finite(w) {
        assert(Storage::U32.decode(w) == w as real);
    }
    if k is Merge {
        if b == 2 {
            assert(real_dy(r.lo) == 240real);
        }
    } else if b < 2 && !(k is Direct) {
        assert(r == scaled_range());
        assert(r.lo.m == -1 && r.lo.e == -3 && r.hi.m == 1 && r.hi.e == -3);
        assert(two(r.lo.e as int) == 1real / 8real);
        assert(two(r.hi.e as int) == 1real / 8real);
        assert(real_dy(r.lo) == r.lo.m as real * (1real / 8real));
        assert(real_dy(r.hi) == r.hi.m as real * (1real / 8real));
        assert(real_dy(r.lo) == -1real / 8real);
        assert(real_dy(r.hi) == 1real / 8real);
    } else if b == 4 {
        assert(real_dy(r.lo) == k.min_keys() as real);
    }
}

pub proof fn axes_for(s: &OpSpec, k: Stage, inp: InputState, b: int)
    requires
        k.declares(s),
        1 <= (inp.dims)(0) <= 128,
        0 <= b < k.count(),
    ensures
        buffer_shape(s, &inp, b) == k.layout(b).shape((inp.dims)(0)),
        positive(buffer_shape(s, &inp, b)),
        1 <= buffer_shape(s, &inp, b).len() <= 5,
        size(buffer_shape(s, &inp, b)) <= 2097152,
        buffer_dtype_at(s, b) == k.dtype(b),
        !null_slot_protected_at(s, b),
        access_at(s, b) == Some(
            if b < k.inputs() {
                Access::In
            } else {
                Access::Out
            },
        ),
        s.domain.buffers@[b].value_range == k.range(b),
        s.domain.buffers@[b].elem_invariant is None,
        b >= k.inputs() ==> resolved_policy(s, b) == Some(policy(k.error(b))) && s.math.outputs@[b
            - k.inputs()].target == b,
{
    k.layout(b).instantiate(inp.dims);
    assert(s.domain.buffers@[b].shape@ == k.layout(b).axes());
}

pub proof fn shapes(s: &OpSpec, k: Stage, inp: InputState)
    requires
        k.declares(s),
        input_valid(s, &inp),
    ensures
        fits(s, &inp),
        forall|b: int|
            0 <= b < k.count() ==> #[trigger] buffer_shape(s, &inp, b) == k.layout(b).shape(
                (inp.dims)(0),
            ),
{
    assert(dim_assignment_ok(s, &inp, 0));
    assert forall|b: int| 0 <= b < k.count() implies {
        let sh = #[trigger] buffer_shape(s, &inp, b);
        &&& sh == k.layout(b).shape((inp.dims)(0))
        &&& 1 <= sh.len() && size(sh) <= 2097152
    } by {
        axes_for(s, k, inp, b);
    }
}

pub proof fn read(s: &OpSpec, k: Stage, inp: InputState, b: int, q: Shape)
    requires
        k.declares(s),
        input_valid(s, &inp),
        0 <= b < k.inputs(),
        inside(k.layout(b).shape((inp.dims)(0)), q),
    ensures
        values(k, b, old_bits(&inp, b, q)),
        buffer_shape(s, &inp, b) == k.layout(b).shape((inp.dims)(0)),
        buffer_dtype_at(s, b) == k.dtype(b),
        readable_buffer(s, b),
{
    assert(dim_assignment_ok(s, &inp, 0));
    axes_for(s, k, inp, b);
    assert(buffer_input_ok(s, &inp, b));
    let w = old_bits(&inp, b, q);
    bounds(k, b, w);
    assert(input_bits_value_ok(k.dtype(b), w, k.range(b)));
}

spec fn sample(k: Stage, b: int) -> int {
    if k is Merge && b == 2 {
        0x4380_0000int
    } else if !(k is Merge) && b == 4 {
        4096
    } else {
        0
    }
}

pub proof fn witness(s: &OpSpec, k: Stage)
    requires
        k.declares(s),
        well_formed(s),
    ensures
        input_domain_nonempty(s),
        constraints_defined(s),
{
    let inp = InputState {
        dims: |_: u32| 1int,
        scalar_bits: |_: u32| 1int,
        tensors: |b: u32|
            BitTensor {
                dims: k.layout(b as int).shape(1),
                defined: true,
                at: |_: Shape| sample(k, b as int),
            },
    };
    lemma2_to64();
    assert(Storage::U32.finite(1) && Storage::U32.decode(1) == 1real);
    assert(scalar_input_ok(s, &inp, 0));
    assert forall|b: int| 0 <= b < k.count() implies #[trigger] buffer_input_ok(s, &inp, b) by {
        axes_for(s, k, inp, b);
        if b < k.inputs() {
            reveal(vstd::arithmetic::power::pow);
            assert(Storage::Bf16.finite(0) && Storage::Bf16.decode(0) == 0real) by (compute);
            assert(Storage::F32.finite(0) && Storage::F32.decode(0) == 0real) by (compute);
            assert(Storage::F32.finite(0x4380_0000) && Storage::F32.decode(0x4380_0000) == 256real)
                by (compute);
            assert(values(k, b, sample(k, b)));
            bounds(k, b, sample(k, b));
        }
    }
    assert(domain_assumptions(s, &inp));
    assert(constraints_hold(s, &inp));
}

} // verus!
