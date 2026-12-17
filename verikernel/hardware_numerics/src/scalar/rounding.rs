//! Finite F32 code geometry and round-to-nearest-even proofs.
use super::*;

verus! {

proof fn lemma_layout(b: int)
    ensures
        Storage::F32.sign_bit() == 0x80000000,
        Storage::F32.finite(b) == (0 <= b <= 0x7f7fffff || 0x80000000 <= b <= 0xff7fffff),
        Storage::F32.finite(b) ==> b % Storage::F32.sign_bit() == if b >= 0x80000000 {
            b - 0x80000000
        } else {
            b
        },
{
    reveal(vstd::arithmetic::power::pow);
    assert(Storage::F32.sign_bit() == 0x80000000 && pow2(Storage::F32.bits()) == 0x100000000)
        by (compute);
}

proof fn lemma_scale(k: int)
    ensures
        two(k) > 0real,
        two(k + 1) == 2real * two(k),
{
    if k >= 0 {
        lemma_pow2_pos(k as nat);
        lemma_pow2_unfold((k + 1) as nat);
    } else {
        let n = (-(k + 1)) as nat;
        lemma_pow2_pos(n);
        lemma_pow2_unfold((-k) as nat);
        let p = pow2(n) as real;
        assert(1real / (2real * p) > 0real && 1real / p == 2real * (1real / (2real * p)))
            by (nonlinear_arith)
            requires
                p > 0real,
        ;
        assert(pow2((-k) as nat) as real == 2real * p);
        assert(two(k) == 1real / (2real * p));
        if k == -1 {
            reveal(vstd::arithmetic::power::pow);
            assert(pow2(0) == 1) by (compute);
            assert(1real / 1real == 1real) by (nonlinear_arith);
        }
    }
}

spec fn magnitude(b: int) -> real {
    abs(Storage::F32.decode(b))
}

spec fn spacing(e: int) -> real {
    two(
        if e == 0 {
            -126
        } else {
            e - 127
        },
    ) / 8388608real
}

proof fn lemma_significand(b: int)
    requires
        Storage::F32.finite(b),
    ensures
        (b >= 0x80000000 ==> Storage::F32.decode(b) <= 0real),
        (b < 0x80000000 ==> Storage::F32.decode(b) >= 0real),
        ({
            let m = b % 0x80000000;
            let e = m / 8388608;
            let s = m % 8388608 + if e == 0 {
                0int
            } else {
                8388608
            };
            &&& spacing(e) > 0real
            &&& magnitude(b) == s as real * spacing(e)
            &&& e != 0 ==> 8388608real * spacing(e) <= magnitude(b)
        }),
{
    lemma_layout(b);
    assert(pow2(Storage::F32.fraction_bits()) == 8388608) by {
        reveal(vstd::arithmetic::power::pow);
        assert(pow2(Storage::F32.fraction_bits()) == 8388608) by (compute);
    }
    let m = b % 0x80000000;
    let e = m / 8388608;
    let f = (m % 8388608) as real;
    let k = if e == 0 {
        -126
    } else {
        e - 127
    };
    lemma_scale(k);
    let scale = two(k);
    assert(Storage::F32.sign_bit() / (2 * pow2(Storage::F32.fraction_bits()) as int) == 128);
    let v = if e == 0 {
        f / 8388608real * scale
    } else {
        (1real + f / 8388608real) * scale
    };
    assert(Storage::F32.decode(b) == if b >= 0x80000000 {
        -v
    } else {
        v
    });
    assert(spacing(e) > 0real) by (nonlinear_arith)
        requires
            scale > 0real,
            spacing(e) == scale / 8388608real,
    ;
    assert(f / 8388608real * scale == f * spacing(e) && 0real <= f * spacing(e) && (1real + f
        / 8388608real) * scale == (8388608real + f) * spacing(e) && (8388608real + f) * spacing(e)
        >= 8388608real * spacing(e)) by (nonlinear_arith)
        requires
            f >= 0real,
            scale > 0real,
            spacing(e) == scale / 8388608real,
    ;
}

/// The step out of a binade has the old spacing. The first normal binade
/// continues the subnormal grid without a change in spacing.
proof fn lemma_spacing(b: int)
    requires
        Storage::F32.finite(b),
        Storage::F32.finite(b + 1),
    ensures
        magnitude(b) < magnitude(b + 1),
        ({
            let gap = magnitude(b + 1) - magnitude(b);
            gap == two(-149) || 8388608real * gap <= magnitude(b)
        }),
{
    lemma_layout(b);
    lemma_layout(b + 1);
    lemma_significand(b);
    lemma_significand(b + 1);
    let m = b % 0x80000000;
    let e = m / 8388608;
    let f = m % 8388608;
    let s = f + if e == 0 {
        0int
    } else {
        8388608
    };
    assert((b + 1) % 0x80000000 == m + 1);
    if f == 8388607 {
        assert((m + 1) % 8388608 == 0 && (m + 1) / 8388608 == e + 1);
        assert(magnitude(b + 1) == 8388608real * spacing(e + 1));
        if e == 0 {
            assert(magnitude(b) == 8388607real * spacing(e));
        } else {
            lemma_scale(e - 127);
            assert(spacing(e + 1) == 2real * spacing(e));
            assert(magnitude(b) == 16777215real * spacing(e));
        }
    } else {
        assert((m + 1) % 8388608 == f + 1 && (m + 1) / 8388608 == e);
        assert((s + 1) as real * spacing(e) == s as real * spacing(e) + spacing(e))
            by (nonlinear_arith);
        assert(magnitude(b + 1) == (s + 1) as real * spacing(e));
    }
    assert(magnitude(b + 1) == magnitude(b) + spacing(e));
    if e == 0 {
        reveal(vstd::arithmetic::power::pow);
        assert(spacing(0) == two(-149)) by (compute);
    }
}

pub proof fn lemma_f32_magnitude_order(a: int, b: int)
    requires
        Storage::F32.finite(a),
        Storage::F32.finite(b),
        (a >= Storage::F32.sign_bit()) == (b >= Storage::F32.sign_bit()),
        a < b,
    ensures
        abs(Storage::F32.decode(a)) < abs(Storage::F32.decode(b)),
    decreases b - a,
{
    lemma_layout(a);
    lemma_layout(a + 1);
    lemma_layout(b);
    lemma_spacing(a);
    if a + 1 < b {
        lemma_f32_magnitude_order(a + 1, b);
    }
}

} // verus!
