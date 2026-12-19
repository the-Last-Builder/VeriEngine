//! Numerical views of individual RN operations, not contraction of a sequence.
use super::*;

verus! {

// Equal real values can have different rational representations. Compare
// their canonical words, respecting the instruction's exact-zero sign.
proof fn lemma_word(x: SpecRat, nz: bool, y: int)
    requires
        rat_wf(x),
        rn_cell(Storage::F32, y, x, nz),
    ensures
        y == if rat_real(x) == 0real {
            if nz {
                Storage::F32.sign_bit()
            } else {
                0
            }
        } else {
            Storage::F32.nearest(rat_real(x))
        },
{
    lemma_rat_abs(x);
    if rat_real(x) == 0real {
        let z = if nz {
            Storage::F32.sign_bit()
        } else {
            0
        };
        lemma_zero(nz);
        lemma_layout(y);
        lemma_rn_cell_nearest(y, z, x, nz);
        if y != z {
            lemma_f32_magnitude_order(z, y);
        }
    } else {
        lemma_rn_cell_canonical(x, y);
    }
}

proof fn lemma_fused_word(arch: TargetArch, a: int, b: int, c: int, x: SpecRat, y: int)
    requires
        Storage::F32.finite(a),
        Storage::F32.finite(b),
        Storage::F32.finite(c),
        rat_wf(x),
        Storage::F32.castable(rat_real(x)),
        ({
            let t = Storage::F32;
            let nz = ((a >= t.sign_bit()) != (b >= t.sign_bit())) && c >= t.sign_bit();
            &&& rat_real(x) == t.decode(a) * t.decode(b) + t.decode(c)
            &&& rn_cell(t, y, x, nz)
        }),
    ensures
        fma_rn_f32(arch, a, b, c) == ScalarResult::Finite(set![y]),
{
    let s = Storage::F32.sign_bit();
    let nz = ((a >= s) != (b >= s)) && c >= s;
    lemma_fma_exact(a, b, c);
    let w = lemma_fma_singleton(arch, a, b, c);
    lemma_word(fma_exact(a, b, c), nz, w);
    lemma_word(x, nz, y);
    lemma_singleton_result(fma_rn_f32(arch, a, b, c), w);
}

/// Each view has one rounding, with the same overflow guard and zero sign.
/// The negative zero addend preserves the sign of an exact zero product.
pub proof fn lemma_results(arch: TargetArch, a: int, b: int)
    requires
        Storage::F32.finite(a),
        Storage::F32.finite(b),
    ensures
        add_rn_f32(arch, a, b) == fma_rn_f32(arch, a, 0x3f800000, b),
        sub_rn_f32(arch, a, b) == fma_rn_f32(arch, b, 0xbf800000, a),
        mul_rn_f32(arch, a, b) == fma_rn_f32(arch, a, b, 0x80000000),
{
    reveal(vstd::arithmetic::power::pow);
    assert({
        let t = Storage::F32;
        &&& t.sign_bit() == 0x80000000
        &&& t.finite(0x3f800000) && t.decode(0x3f800000) == 1real
        &&& t.finite(0xbf800000) && t.decode(0xbf800000) == -1real
    }) by (compute);
    let t = Storage::F32;
    lemma_zero(true);
    assert(t.decode(a) * t.decode(0x3f800000) == t.decode(a) && t.decode(b) * t.decode(0xbf800000)
        == -t.decode(b)) by (nonlinear_arith)
        requires
            t.decode(0x3f800000) == 1real,
            t.decode(0xbf800000) == -1real,
    ;
    let x = binary_value(t, a);
    let y = binary_value(t, b);
    lemma_binary_overflow(arch, a, b);
    if t.castable(t.decode(a) + t.decode(b)) {
        let w = lemma_add_singleton(arch, a, b);
        lemma_fused_word(arch, a, 0x3f800000, b, rat_add(x, y), w);
    } else {
        lemma_fma_exact(a, 0x3f800000, b);
    }
    if t.castable(t.decode(a) - t.decode(b)) {
        let w = lemma_sub_singleton(arch, a, b);
        lemma_fused_word(arch, b, 0xbf800000, a, rat_sub(x, y), w);
    } else {
        lemma_fma_exact(b, 0xbf800000, a);
    }
    if t.castable(t.decode(a) * t.decode(b)) {
        let w = lemma_mul_singleton(arch, a, b);
        lemma_fused_word(arch, a, b, 0x80000000, rat_mul(x, y), w);
    } else {
        lemma_fma_exact(a, b, 0x80000000);
    }
}

proof fn product_zero(arch: TargetArch)
    ensures
        mul_rn_f32(arch, 0, 0xbf800000) == ScalarResult::Finite(set![0x80000000int]),
        fma_rn_f32(arch, 0, 0xbf800000, 0x80000000) == ScalarResult::Finite(set![0x80000000int]),
        fma_rn_f32(arch, 0, 0xbf800000, 0) == ScalarResult::Finite(set![0int]),
{
    lemma_layout(0xbf800000);
    lemma_zero(false);
    binary_zeros(arch);
    lemma_results(arch, 0, 0xbf800000);
    // With +0 as addend the same FMA instead computes 0 - 0.
    self_difference(arch, 0);
}

proof fn self_difference(arch: TargetArch, a: int)
    requires
        Storage::F32.finite(a),
    ensures
        sub_rn_f32(arch, a, a) == ScalarResult::Finite(set![0int]),
        fma_rn_f32(arch, a, 0xbf800000, a) == ScalarResult::Finite(set![0int]),
{
    lemma_layout(a);
    lemma_f32_range(a);
    lemma_scale(103);
    lemma_sub_singleton(arch, a, a);
    lemma_results(arch, a, a);
}

proof fn product_limits(arch: TargetArch)
    ensures
        fma_rn_f32(arch, 0x80000001, 0x3f000000, 0x80000000) == ScalarResult::Finite(
            set![0x80000000int],
        ),
        fma_rn_f32(arch, 0x7f7fffff, 0x40000000, 0x80000000) is Exceptional,
{
    lemma_layout(0x80000001);
    lemma_layout(0x3f000000);
    binary_midpoints(arch);
    lemma_results(arch, 0x80000001, 0x3f000000);
    lemma_layout(0x7f7fffff);
    lemma_layout(0x40000000);
    binary_limits(arch);
    lemma_results(arch, 0x7f7fffff, 0x40000000);
}

} // verus!
