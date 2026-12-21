//! Error against the real sum of the decoded BF16 inputs, including signs,
//! cancellation, both subnormal allowances and the final narrowing.
use crate::model_proofs::hardware::scalar::*;
use crate::model_proofs::hardware_packed as halves;
use crate::model_proofs::operational::scalar::*;
use crate::tiled::tc_online::cta_rescaling_ex2::*;
use crate::tiled::tc_online::shfl_aux::*;
use verikernel_model::hardware::scalar::*;
use verikernel_model::hardware::*;
use verikernel_model::launch::TargetArch;
use verikernel_model::operational::scalar::*;
use verimath_check::model_proofs::rounding::*;
use verimath_model::number::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::Storage;
use verimath_model::rounding::*;
use vstd::prelude::*;

verus! {

pub type Column = spec_fn(int) -> int;

pub open spec fn unit(x: int) -> bool {
    Storage::Bf16.finite(x) && abs(Storage::Bf16.decode(x)) <= 1real
}

pub open spec fn bounded(xs: Column, i: int, n: nat) -> bool {
    forall|k: int| i <= k < i + n ==> unit(#[trigger] xs(k))
}

/// Balanced partition of all rank contributions, with no initial zero add.
pub open spec fn ideal(xs: Column, i: int, n: nat) -> real
    decreases n,
{
    if n == 0 {
        0real
    } else if n == 1 {
        Storage::Bf16.decode(xs(i))
    } else {
        ideal(xs, i, n / 2) + ideal(xs, i + n / 2, (n - n / 2) as nat)
    }
}

pub open spec fn sum_word(arch: TargetArch, a: int, b: int) -> int {
    choose|x: int| #[trigger] add_rn_f32(arch, a, b).allows(x)
}

pub open spec fn tree(arch: TargetArch, xs: Column, i: int, n: nat) -> int
    decreases n,
{
    if n <= 1 {
        xs(i) * 65536
    } else {
        sum_word(arch, tree(arch, xs, i, n / 2), tree(arch, xs, i + n / 2, (n - n / 2) as nat))
    }
}

pub open spec fn narrow(arch: TargetArch, x: int) -> int {
    choose|b: int| #[trigger] cvt_rn_bf16_f32(arch, x).allows(b)
}

/// One unit of 2^-20 per rank covers all FP32 nodes and their contribution
/// to the final BF16 error. Each input contributes at most 1/256 more.
pub open spec fn budget(n: int) -> real {
    n as real * 4097real / 1048576real
}

pub proof fn lemma_add(arch: TargetArch, a: int, b: int)
    requires
        Storage::F32.finite(a),
        Storage::F32.finite(b),
        abs(Storage::F32.decode(a) + Storage::F32.decode(b)) <= 9real,
    ensures
        ({
            let x = sum_word(arch, a, b);
            let t = Storage::F32;
            &&& t.finite(x)
            &&& abs(t.decode(x) - (t.decode(a) + t.decode(b))) <= 1real / 1048576real
            &&& forall|request: int| #[trigger]
                spec_resolve_scalar(add_rn_f32(arch, a, b), request) == Ok(x)
        }),
{
    let y = lemma_add_rn_f32_comm_err(arch, a, b);
    let res = add_rn_f32(arch, a, b);
    assert(res.allows(y));
    assert(res.allows(sum_word(arch, a, b)));
    reveal(vstd::arithmetic::power::pow);
    assert(two(-149) <= 1real / 16777216real) by (compute);
    assert forall|request: int| #[trigger] spec_resolve_scalar(res, request) == Ok(y) by {
        lemma_resolve_scalar(res, request);
    }
}

pub proof fn lemma_tree(arch: TargetArch, xs: Column, i: int, n: nat)
    requires
        bounded(xs, i, n),
        1 <= n <= 8,
    ensures
        ({
            let t = Storage::F32;
            let y = tree(arch, xs, i, n);
            &&& t.finite(y)
            &&& abs(ideal(xs, i, n)) <= n as real
            &&& abs(t.decode(y) - ideal(xs, i, n)) <= (n - 1) as real / 1048576real
        }),
    decreases n,
{
    if n == 1 {
        assert(unit(xs(i)));
        lemma_widen(arch, xs(i));
    } else {
        let m = n / 2;
        assert(bounded(xs, i, m));
        assert(bounded(xs, i + m, (n - m) as nat));
        lemma_tree(arch, xs, i, m);
        lemma_tree(arch, xs, i + m, (n - m) as nat);
        lemma_add(arch, tree(arch, xs, i, m), tree(arch, xs, i + m, (n - m) as nat));
    }
}

pub proof fn lemma_sum_range(a: int)
    requires
        abs(Storage::F32.decode(a)) <= 9real,
    ensures
        Storage::Bf16.castable(Storage::F32.decode(a)),
{
    reveal(vstd::arithmetic::power::pow);
    assert(9real < two(128) - two(119)) by (compute);
}

proof fn lemma_copy_range(b: int)
    requires
        Storage::Bf16.finite(b),
    ensures
        Storage::Bf16.castable(Storage::Bf16.decode(b)),
{
    halves::layout(b);
    halves::layout(0x7f7f);
    halves::layout(0xff7f);
    reveal(vstd::arithmetic::power::pow);
    assert(halves::mag(0x7f7f) == halves::mag(0xff7f) && halves::mag(0x7f7f) < two(128) - two(119))
        by (compute);
    if b < 0x7f7f {
        halves::magnitude_order(b, 0x7f7f);
    } else if b > 0x7f7f && b < 0xff7f {
        halves::magnitude_order(b, 0xff7f);
    }
}

pub proof fn lemma_narrow(arch: TargetArch, a: int)
    requires
        Storage::F32.finite(a),
        Storage::Bf16.castable(Storage::F32.decode(a)),
    ensures
        ({
            let b = narrow(arch, a);
            let x = Storage::F32.decode(a);
            &&& 0 <= b < 65536 && packed::rounded(arch, a, b)
            &&& abs(Storage::Bf16.decode(b) - x) <= abs(x) / 256real + 1real / 16777216real
            &&& forall|request: int| #[trigger]
                spec_resolve_scalar(cvt_rn_bf16_f32(arch, a), request) == Ok(b)
        }),
{
    reveal(vstd::arithmetic::power::pow);
    assert(two(-134) <= 1real / 16777216real) by (compute);
    let x = binary_value(Storage::F32, a);
    lemma_binary_value(Storage::F32, a);
    let b = halves::winner(x, a >= Storage::F32.sign_bit());
    halves::profile(arch, b, x);
    halves::layout(b);
    vstd::set_lib::lemma_int_range(0, 65536);
    broadcast use lemma_from_codes;

    let res = cvt_rn_bf16_f32(arch, a);
    assert(res.allows(b));
    assert(res.allows(narrow(arch, a)));
    lemma_cvt_bf16_unique(arch, a, b, narrow(arch, a));
    let y = binary_value(Storage::Bf16, b);
    lemma_binary_value(Storage::Bf16, b);
    lemma_rat_sub(y, x);
    lemma_rat_abs(rat_sub(y, x));
    assert forall|request: int| #[trigger] spec_resolve_scalar(res, request) == Ok(b) by {
        lemma_resolve_scalar(res, request);
        lemma_cvt_bf16_unique(arch, a, b, spec_resolve_scalar(res, request)->Ok_0);
    }
}

pub proof fn lemma_reduction(arch: TargetArch, xs: Column, n: nat)
    requires
        1 <= n <= 8,
        bounded(xs, 0, n),
    ensures
        ({
            let b = narrow(arch, tree(arch, xs, 0, n));
            &&& Storage::Bf16.finite(b) && 0 <= b < 65536
            &&& abs(Storage::Bf16.decode(b) - ideal(xs, 0, n)) <= budget(n as int)
            &&& abs(Storage::Bf16.decode(b)) <= 9real
        }),
{
    lemma_tree(arch, xs, 0, n);
    lemma_sum_range(tree(arch, xs, 0, n));
    lemma_narrow(arch, tree(arch, xs, 0, n));
}

/// Widening a gathered word and narrowing it again preserves even signed zero.
pub proof fn lemma_copy(arch: TargetArch, h: int)
    requires
        Storage::Bf16.finite(h),
    ensures
        narrow(arch, h * 65536) == h,
        Storage::Bf16.castable(Storage::F32.decode(h * 65536)),
{
    let a = lemma_widen(arch, h);
    lemma_copy_range(h);
    lemma_narrow(arch, a);
    let b = narrow(arch, a);
    halves::lemma_exact(arch, a, b, h);
    halves::significand(h);
    halves::significand(b);
    halves::layout(h);
    halves::layout(b);
    lemma_binary_value(Storage::F32, a);
    let x = binary_value(Storage::F32, a);
    assert((x.num < 0) == (rat_real(x) < 0real) && (x.num == 0) == (rat_real(x) == 0real))
        by (nonlinear_arith)
        requires
            x.den > 0,
            rat_real(x) == x.num as real / x.den as real,
    ;
    if b < h {
        halves::magnitude_order(b, h);
    } else if h < b {
        halves::magnitude_order(h, b);
    }
}

} // verus!
