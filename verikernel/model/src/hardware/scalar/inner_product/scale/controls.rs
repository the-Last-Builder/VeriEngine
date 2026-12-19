use super::*;

verus! {

spec fn opposite() -> Factors {
    Factors { left: |_: int| 1real, right: |_: int| -1real }
}

proof fn negative_prefix(end: int)
    requires
        7 <= end,
    ensures
        opposite().prefix(7, end).x == 7real - end as real,
    decreases end - 7,
{
    if end > 7 {
        negative_prefix(end - 1);
        extend(opposite(), 7, end - 1);
    }
}

// The most negative dot clears -16 and even -12, but not -11. A sentinel
// only slightly too high can replace the actual maximum of a one-key row.
proof fn near_sentinel(p: TargetArch, q: TargetArch) {
    let w = Operands { left: |_: int| 0x3f800000int, right: |_: int| 0xbf800000int };
    let xs = opposite();
    reveal(vstd::arithmetic::power::pow);
    assert({
        let t = Storage::F32;
        &&& t.finite(0x3f800000) && t.decode(0x3f800000) == 1real
        &&& t.finite(0xbf800000) && t.decode(0xbf800000) == -1real
        &&& t.finite(0xc1800000) && t.decode(0xc1800000) == -16real
        &&& t.finite(0xc1400000) && t.decode(0xc1400000) == -12real
        &&& t.finite(0xc1300000) && t.decode(0xc1300000) == -11real
    }) by (compute);
    assert(w.bounded(xs, 7, 135));
    negative_prefix(135);
    let h = lemma_exists(p, w, xs, 7, 135);
    let k = lemma_exists(q, w, xs, 7, 135);
    let y = lemma_scale(p, w, xs, 7, h);
    let z = lemma_scale(q, w, xs, 7, k);
    lemma_repeat(p, q, w, 7, h, k, y, z);
    let t = Storage::F32;
    assert(t.decode(0xc1800000) < t.decode(0xc1400000) < t.decode(y));
    signed(-128real, -128real * (23726566real / 268435456real));
    let r = ideal(-128real);
    let u = -128real * (23726566real / 268435456real) + 1real / 4096real;
    let m = choose|m: real| m < u && !r.above(m);
    analysis::lemma_separate(r, t.decode(y) - 1real / 4096real, m);
    assert(t.decode(y) < t.decode(0xc1300000));
    let short = lemma_exists(p, w, xs, 7, 134);
    assert(!w.history(p, 7, 135, short));
    assert(!w.history(p, 7, 135, h.push(h.last())));
    assert(!w.bounded(xs, 7, 136));
}

// Reversing the coefficient sign produces an allowed but opposite result
// for the modified instruction, not a second permitted choice of the first.
proof fn wrong_direction(arch: TargetArch) {
    let t = Storage::F32;
    reveal(vstd::arithmetic::power::pow);
    assert({
        let t = Storage::F32;
        &&& t.finite(0xc3000000) && t.decode(0xc3000000) == -128real
        &&& t.finite(0xbdb504f3) && t.decode(0xbdb504f3) == -23726566real / 268435456real
        &&& t.finite(0x3db504f3) && t.decode(0x3db504f3) == 23726566real / 268435456real
        &&& 12real < two(128) - two(103)
    }) by (compute);
    let bad = rounding::binary::lemma_mul_singleton(arch, 0xc3000000, 0xbdb504f3);
    assert(bad < t.sign_bit());
    assert(!mul_rn_f32(arch, 0xc3000000, 0x3db504f3).allows(bad)) by {
        let good = rounding::binary::lemma_mul_singleton(arch, 0xc3000000, 0x3db504f3);
        assert(good >= t.sign_bit());
    }
}

} // verus!
