//! Storage and conversion controls.
use super::*;
use verimath_model::analysis::Cut;

verus! {

// A zero has the same code and value in both 16-bit formats. Neither
// agreement nor the correct width licenses interpreting an F16 cell.
proof fn storage_controls(v: Float, at: spec_fn(Cell) -> real, ideal: Option<Cut>)
    ensures
        !stored(v, at, Storage::Bf16, 0x7f80, ideal),
{
    reveal(dy_to_rat);
    reveal(dy_int_to_rat);
    reveal(vstd::arithmetic::power::pow);
    assert({
        &&& Storage::Bf16.finite(0x8000) && Storage::Bf16.decode(0x8000) == 0real
        &&& Storage::F32.finite(0x80000000) && Storage::F32.decode(0x80000000) == 0real
        &&& Storage::F16.finite(0x8000) && Storage::F16.decode(0x8000) == 0real
        &&& !Storage::Bf16.finite(0x10000)
        &&& real_dy(CoreDy { m: 0, e: 0 }) == 0real
    }) by (compute);
    assert({
        let at = |_: Cell| 0real;
        let zero = CoreDy { m: 0, e: 0 };
        let ideal = Affine {
            variable: None,
            run: affine::Run { last: 0, stride: 1, pair: None },
            scale: zero,
            bias: zero,
        };
        let v = Float { ideal, bound: zero, error: zero };
        &&& stored(v, at, Storage::Bf16, 0x8000, Some(Cut::point(0real)))
        &&& models(v, at, 0x80000000, Some(Cut::point(0real)))
        &&& Storage::F16.finite(0x8000) && Storage::F16.decode(0x8000) == 0real
        &&& !stored(v, at, Storage::F16, 0x8000, Some(Cut::point(0real)))
        &&& !stored(v, at, Storage::Bf16, 0x10000, Some(Cut::point(0real)))
        &&& !stored(v, at, Storage::Bf16, 0, None)
    });
    assert(!Storage::Bf16.finite(0x7f80)) by (compute);
}

// The even neighbor of the midpoint above one widens to exactly one,
// but the ideal still differs by the half-ulp paid on narrowing.
proof fn midpoint(arch: TargetArch) {
    let at = |_: Cell| 0real;
    let x = 257real / 256real;
    let ideal = Affine {
        variable: None,
        run: affine::Run { last: 0, stride: 1, pair: None },
        scale: CoreDy { m: 0, e: 0 },
        bias: CoreDy { m: 257, e: -8i64 },
    };
    let r = Float { ideal, bound: CoreDy { m: 1, e: 0 }, error: CoreDy { m: 1, e: -8i64 } };
    reveal(dy_to_rat);
    reveal(dy_int_to_rat);
    reveal(vstd::arithmetic::power::pow);
    assert({
        &&& Storage::Bf16.finite(0x3f80) && Storage::Bf16.decode(0x3f80) == 1real
        &&& real_dy(CoreDy { m: 257, e: -8i64 }) == 257real / 256real
        &&& real_dy(CoreDy { m: 1, e: 0 }) == 1real
        &&& real_dy(CoreDy { m: 1, e: -8i64 }) == 1real / 256real
    }) by (compute);
    let wide = lemma_widen(arch, r, at, 0x3f80, Some(Cut::point(x)));
    assert(wide == 0x3f800000);
    assert(models(r, at, 0x3f800000, Some(Cut::point(x))));
    verimath_check::model_proofs::analysis::limits::lemma_point_order(x, 1real);
    assert(!models(r, at, 0x3f800000, Some(Cut::point(1real))));
}

} // verus!
