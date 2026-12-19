//! Distinct pairs whose joint input error exceeds the linear terms alone.
use super::*;
use verimath_model::analysis::Cut;
use verimath_model::number::*;

verus! {

spec fn sample(cell: Option<Cell>) -> Float {
    let zero = CoreDy { m: 0, e: 0 };
    let one = CoreDy { m: 1, e: 0 };
    Float {
        ideal: affine::Affine {
            variable: cell,
            run: affine::Run { last: 0, stride: 1, pair: None },
            scale: one,
            bias: zero,
        },
        bound: if cell is Some {
            one
        } else {
            zero
        },
        error: if cell is Some {
            CoreDy { m: 1, e: (-8) as i64 }
        } else {
            zero
        },
    }
}

spec fn axis(buffer: u32) -> Seq<Float> {
    Seq::new(16, |i: int| sample(Some(Cell { buffer, index: i as u32 })))
}

spec fn valuation() -> spec_fn(Cell) -> real {
    |_: Cell| 257real / 256real
}

spec fn ones() -> Bf16Dot {
    Bf16Dot { a: Seq::new(16, |_: int| 0x3f80u16), b: Seq::new(16, |_: int| 0x3f80u16), c: 0 }
}

// 16 actual ones times ones, each ideal input 1 + 2^-8. Even a device
// returning the exact decoded sum has error 16 * (2 * 2^-8 + 2^-16).
proof fn both_inputs_rounded(r: Float)
    ensures
        operands(axis(0), axis(1), sample(None), valuation(), ones()),
        ones().permits(TargetArch::Sm90, 0x41800000),
        dot_correct(TargetArch::Sm90, axis(0), axis(1), sample(None), r) ==> real_dy(r.error)
            >= 513real / 4096real,
{
    reveal(vstd::arithmetic::power::pow);
    reveal(dy_to_rat);
    reveal(dy_int_to_rat);
    reveal(rat_le);
    reveal(rat_lt);
    reveal(rat_add);
    reveal(rat_sub);
    reveal(rat_abs);
    reveal(rat_mul);
    reveal(affine::series);
    assert(ones().permits(TargetArch::Sm90, 0x41800000)) by (compute_only);
    assert(Storage::F32.decode(0x41800000) == 16real) by (compute);
    assert({
        &&& Storage::F32.finite(0) && Storage::F32.decode(0) == 0real
        &&& Storage::Bf16.finite(0x3f80) && Storage::Bf16.decode(0x3f80) == 1real
        &&& real_dy(CoreDy { m: 0, e: 0 }) == 0real
        &&& real_dy(CoreDy { m: 1, e: 0 }) == 1real
        &&& real_dy(CoreDy { m: 1, e: (-8) as i64 }) == 1real / 256real
    }) by (compute);
    assert(models(
        sample(None),
        valuation(),
        0,
        Some(Cut::point(affine::eval(sample(None).ideal, valuation()))),
    ));
    assert forall|i: int| 0 <= i < 16 implies bf16_models(
        axis(0)[i],
        valuation(),
        #[trigger] ones().a[i],
        Cut::point(affine::eval(axis(0)[i].ideal, valuation())),
    ) by {
        assert(bf16_models(
            sample(Some(Cell { buffer: 0, index: i as u32 })),
            valuation(),
            0x3f80,
            Cut::point(
                affine::eval(sample(Some(Cell { buffer: 0, index: i as u32 })).ideal, valuation()),
            ),
        ));
    }
    assert forall|i: int| 0 <= i < 16 implies bf16_models(
        axis(1)[i],
        valuation(),
        #[trigger] ones().b[i],
        Cut::point(affine::eval(axis(1)[i].ideal, valuation())),
    ) by {
        assert(bf16_models(
            sample(Some(Cell { buffer: 1, index: i as u32 })),
            valuation(),
            0x3f80,
            Cut::point(
                affine::eval(sample(Some(Cell { buffer: 1, index: i as u32 })).ideal, valuation()),
            ),
        ));
    }
    assert(operands(axis(0), axis(1), sample(None), valuation(), ones()));
    assert(ideal(axis(0), axis(1), sample(None), 16, valuation()) == 66049real / 4096real)
        by (compute);
}

} // verus!
