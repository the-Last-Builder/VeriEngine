//! Ordered F32 FMA prefixes against independent exact factors. Operand indices
//! are absolute; accumulator history starts at offset zero with the seed word.
use super::*;
use verimath_model::opspec::expr::inner_product::Factors;

pub mod scale;

verus! {

pub ghost struct Operands {
    pub left: spec_fn(int) -> int,
    pub right: spec_fn(int) -> int,
}

impl Operands {
    pub open spec fn paired(self, xs: Factors, i: int) -> bool {
        let t = Storage::F32;
        &&& t.finite((self.left)(i)) && t.finite((self.right)(i))
        &&& t.decode((self.left)(i)) == (xs.left)(i)
        &&& t.decode((self.right)(i)) == (xs.right)(i)
        &&& abs((xs.left)(i)) <= 1real && abs((xs.right)(i)) <= 1real
    }

    pub open spec fn bounded(self, xs: Factors, lo: int, end: int) -> bool {
        &&& lo <= end <= lo + 128
        &&& forall|i: int| lo <= i < end ==> #[trigger] self.paired(xs, i)
    }

    pub open spec fn step(self, arch: TargetArch, i: int, acc: int) -> ScalarResult {
        fma_rn_f32(arch, (self.left)(i), (self.right)(i), acc)
    }

    /// Only instruction membership, with no numerical invariant imposed.
    pub open spec fn history(self, arch: TargetArch, lo: int, end: int, h: Seq<int>) -> bool
        decreases h.len(),
    {
        &&& lo <= end && h.len() == end - lo + 1
        &&& if end == lo {
            h[0] == 0
        } else {
            &&& self.history(arch, lo, end - 1, h.drop_last())
            &&& self.step(arch, end - 1, h[h.len() - 2]).allows(h.last())
        }
    }
}

pub open spec fn accurate(xs: Factors, lo: int, end: int, acc: int) -> bool {
    let n = (end - lo) as real;
    let x = xs.prefix(lo, end).x;
    &&& Storage::F32.finite(acc)
    &&& abs(x) <= n
    &&& abs(Storage::F32.decode(acc) - x) <= n / 100000real
}

// The fused input can exceed 128 by the accumulated drift. Even at 129
// the relative cell bound is below 1/100000; the subnormal case is smaller.
proof fn round(arch: TargetArch, a: int, b: int, c: int) -> (y: int)
    requires
        Storage::F32.finite(a),
        Storage::F32.finite(b),
        Storage::F32.finite(c),
        abs(Storage::F32.decode(a) * Storage::F32.decode(b) + Storage::F32.decode(c)) <= 129real,
    ensures
        Storage::F32.castable(
            Storage::F32.decode(a) * Storage::F32.decode(b) + Storage::F32.decode(c),
        ),
        fma_rn_f32(arch, a, b, c).allows(y),
        forall|z: int| #[trigger] fma_rn_f32(arch, a, b, c).allows(z) ==> z == y,
        Storage::F32.finite(y),
        abs(
            Storage::F32.decode(y) - (Storage::F32.decode(a) * Storage::F32.decode(b)
                + Storage::F32.decode(c)),
        ) <= 1real / 100000real,
{
    let t = Storage::F32;
    assert(129real < two(128) - two(103) && two(-149) < 1real / 100000real) by {
        reveal(vstd::arithmetic::power::pow);
        assert(129real < two(128) - two(103) && two(-149) < 1real / 100000real) by (compute);
    }
    rounding::lemma_fma_exact(a, b, c);
    let y = rounding::lemma_fma_singleton(arch, a, b, c);
    lemma_cell_error(
        y,
        rounding::fma_exact(a, b, c),
        ((a >= t.sign_bit()) != (b >= t.sign_bit())) && c >= t.sign_bit(),
    );
    y
}

proof fn product(x: real, y: real)
    requires
        abs(x) <= 1real,
        abs(y) <= 1real,
    ensures
        -1real <= x * y <= 1real,
{
    assert(-1real <= x * y <= 1real) by (nonlinear_arith)
        requires
            -1real <= x <= 1real,
            -1real <= y <= 1real,
    ;
}

proof fn extend(xs: Factors, lo: int, i: int)
    requires
        lo <= i,
    ensures
        xs.prefix(lo, i + 1).x == xs.prefix(lo, i).x + (xs.left)(i) * (xs.right)(i),
{
}

/// Construct the unique next word before requiring any extension of the history.
pub proof fn lemma_next(
    arch: TargetArch,
    w: Operands,
    xs: Factors,
    lo: int,
    i: int,
    acc: int,
) -> (y: int)
    requires
        lo <= i < lo + 128,
        w.paired(xs, i),
        accurate(xs, lo, i, acc),
    ensures
        Storage::F32.castable((xs.left)(i) * (xs.right)(i) + Storage::F32.decode(acc)),
        w.step(arch, i, acc).allows(y),
        forall|z: int| #[trigger] w.step(arch, i, acc).allows(z) ==> z == y,
        accurate(xs, lo, i + 1, y),
{
    let x = (xs.left)(i);
    let b = (xs.right)(i);
    product(x, b);
    extend(xs, lo, i);
    round(arch, (w.left)(i), (w.right)(i), acc)
}

pub proof fn lemma_seed(xs: Factors, lo: int)
    ensures
        accurate(xs, lo, lo, 0),
{
    reveal(vstd::arithmetic::power::pow);
    assert(Storage::F32.finite(0) && Storage::F32.decode(0) == 0real) by (compute);
}

pub proof fn lemma_prefix(
    arch: TargetArch,
    w: Operands,
    xs: Factors,
    lo: int,
    end: int,
    h: Seq<int>,
)
    requires
        w.bounded(xs, lo, end),
        w.history(arch, lo, end, h),
    ensures
        accurate(xs, lo, end, h.last()),
    decreases end - lo,
{
    if end == lo {
        lemma_seed(xs, lo);
    } else {
        lemma_prefix(arch, w, xs, lo, end - 1, h.drop_last());
        assert(h.drop_last().last() == h[h.len() - 2]);
        let y = lemma_next(arch, w, xs, lo, end - 1, h.drop_last().last());
        assert(w.step(arch, end - 1, h.drop_last().last()).allows(h.last()));
        assert(y == h.last());
    }
}

pub proof fn lemma_exists(arch: TargetArch, w: Operands, xs: Factors, lo: int, end: int) -> (h: Seq<
    int,
>)
    requires
        w.bounded(xs, lo, end),
    ensures
        w.history(arch, lo, end, h),
        accurate(xs, lo, end, h.last()),
    decreases end - lo,
{
    if lo == end {
        lemma_seed(xs, lo);
        seq![0int]
    } else {
        let prior = lemma_exists(arch, w, xs, lo, end - 1);
        let y = lemma_next(arch, w, xs, lo, end - 1, prior.last());
        let h = prior.push(y);
        assert(h.drop_last() =~= prior);
        h
    }
}

// Even across targets the filter cannot select two different RN cell words.
proof fn same_word(p: TargetArch, q: TargetArch, a: int, b: int, c: int, y: int, z: int)
    requires
        fma_rn_f32(p, a, b, c).allows(y),
        fma_rn_f32(q, a, b, c).allows(z),
    ensures
        y == z,
{
    let t = Storage::F32;
    rounding::lemma_fma_exact(a, b, c);
    lemma_rn_cell_unique(
        y,
        z,
        rounding::fma_exact(a, b, c),
        ((a >= t.sign_bit()) != (b >= t.sign_bit())) && c >= t.sign_bit(),
    );
}

pub proof fn lemma_repeat(
    p: TargetArch,
    q: TargetArch,
    w: Operands,
    lo: int,
    end: int,
    h: Seq<int>,
    k: Seq<int>,
)
    requires
        w.history(p, lo, end, h),
        w.history(q, lo, end, k),
    ensures
        h == k,
    decreases h.len(),
{
    if lo < end {
        lemma_repeat(p, q, w, lo, end - 1, h.drop_last(), k.drop_last());
        assert(h[h.len() - 2] == h.drop_last().last());
        assert(k[k.len() - 2] == k.drop_last().last());
        same_word(p, q, (w.left)(end - 1), (w.right)(end - 1), h[h.len() - 2], h.last(), k.last());
        assert(h.drop_last().push(h.last()) =~= h);
        assert(k.drop_last().push(k.last()) =~= k);
    } else {
        assert(h =~= k);
    }
}

proof fn cancellation(arch: TargetArch) {
    let xs = Factors {
        left: |i: int| 1real,
        right: |i: int|
            if i == 7 {
                -1real
            } else {
                1real
            },
    };
    let w = Operands {
        left: |i: int| 0x3f800000int,
        right: |i: int|
            if i == 7 {
                0xbf800000int
            } else {
                0x3f800000int
            },
    };
    let swapped = Operands { left: w.left, right: |i: int| (w.right)(15 - i) };
    reveal(vstd::arithmetic::power::pow);
    assert({
        let t = Storage::F32;
        &&& t.finite(0x3f800000) && t.decode(0x3f800000) == 1real
        &&& t.finite(0xbf800000) && t.decode(0xbf800000) == -1real
    }) by (compute);
    assert(w.bounded(xs, 7, 135));
    assert(!swapped.paired(xs, 7));
    assert(!swapped.bounded(xs, 7, 9));
    let seed = lemma_exists(arch, w, xs, 7, 7);
    assert(seed.last() == 0);
    let h = lemma_exists(arch, w, xs, 7, 9);
    assert(xs.prefix(7, 7).x == 0real);
    extend(xs, 7, 7);
    extend(xs, 7, 8);
    let a = (xs.left)(7);
    let b = (xs.right)(7);
    let c = (xs.left)(8);
    let d = (xs.right)(8);
    assert(a * b == -1real && c * d == 1real) by (nonlinear_arith)
        requires
            a == 1real,
            b == -1real,
            c == 1real,
            d == 1real,
    ;
    assert(xs.prefix(7, 8).x == -1real);
    assert(xs.prefix(7, 9).x == 0real);
    assert(abs(Storage::F32.decode(h.last())) <= 2real / 100000real);
    let full = lemma_exists(arch, w, xs, 7, 135);
    assert(abs(Storage::F32.decode(full.last()) - xs.prefix(7, 135).x) <= 128real / 100000real);
    assert(!w.bounded(xs, 7, 136));
}

// Matching finite words are not sufficient: both factors here decode
// exactly as specified, but the first fused operation overflows.
proof fn overflow(arch: TargetArch, y: int) {
    let max = 0x7f7fffffint;
    let w = Operands { left: |i: int| max, right: |i: int| max };
    let x = Storage::F32.decode(max);
    let xs = Factors { left: |i: int| x, right: |i: int| x };
    reveal(vstd::arithmetic::power::pow);
    reveal(dy_int_to_rat);
    reveal(rat_mul);
    reveal(rat_add);
    assert({
        let t = Storage::F32;
        &&& t.finite(0) && t.finite(0x7f7fffff) && t.decode(0x7f7fffff) > 1real
        &&& !t.castable(rat_real(rounding::fma_exact(0x7f7fffff, 0x7f7fffff, 0)))
    }) by (compute);
    assert(!w.paired(xs, 0));
    assert(w.step(arch, 0, 0) is Exceptional);
    assert(!w.history(arch, 0, 1, seq![0int, y]));
}

} // verus!
