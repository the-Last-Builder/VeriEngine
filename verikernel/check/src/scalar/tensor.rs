//! One BF16 dot-accumulate cell. The caller supplies the two operands in
//! contraction order; this transfer does not select lanes or unpack fragments.
use super::float::packed::*;
use super::float::*;
use verikernel_model::hardware::tensor::{feasibility::*, *};
use verikernel_model::launch::TargetArch;
use verimath_check::numerics::affine::{self, Cell};
use verimath_check::numerics::{core_dy_zero, exact, CoreDy};
use verimath_model::opspec::value::*;
use verimath_model::opspec::Storage;
use verimath_model::rounding::*;
use vstd::prelude::*;

mod controls;
mod radius;

verus! {

pub open spec fn operands(
    a: Seq<Float>,
    b: Seq<Float>,
    c: Float,
    at: spec_fn(Cell) -> real,
    words: Bf16Dot,
) -> bool {
    &&& words.a.len() == a.len() == 16
    &&& words.b.len() == b.len() == 16
    &&& models(c, at, words.c as int, Some(affine::eval(c.ideal, at)))
    &&& forall|i: int|
        0 <= i < 16 ==> bf16_models(a[i], at, #[trigger] words.a[i], affine::eval(a[i].ideal, at))
    &&& forall|i: int|
        0 <= i < 16 ==> bf16_models(b[i], at, #[trigger] words.b[i], affine::eval(b[i].ideal, at))
}

pub open spec fn ideal(
    a: Seq<Float>,
    b: Seq<Float>,
    c: Float,
    n: nat,
    at: spec_fn(Cell) -> real,
) -> real
    recommends
        n <= a.len(),
        n <= b.len(),
{
    affine::eval(c.ideal, at) + sum(
        n,
        |i: int| exact(affine::eval(a[i].ideal, at)).times(exact(affine::eval(b[i].ideal, at))),
    ).x
}

pub open spec fn dot_correct(
    arch: TargetArch,
    a: Seq<Float>,
    b: Seq<Float>,
    c: Float,
    r: Float,
) -> bool {
    &&& a.len() == b.len() == 16
    &&& forall|at: spec_fn(Cell) -> real| #[trigger]
        affine::eval(r.ideal, at) == ideal(a, b, c, 16, at)
    &&& forall|at: spec_fn(Cell) -> real, words: Bf16Dot| #[trigger]
        operands(a, b, c, at, words) ==> {
            &&& words.has_headroom(arch)
            &&& exists|d: u32| words.permits(arch, d)
            &&& forall|d: u32| #[trigger]
                words.permits(arch, d) ==> models(r, at, d as int, Some(ideal(a, b, c, 16, at)))
        }
}

proof fn product_bound(u: real, v: real, a: real, b: real)
    requires
        abs(u) <= a,
        abs(v) <= b,
    ensures
        abs(u) * abs(v) <= a * b,
        abs(u * v) <= a * b,
{
    assert(abs(u) * abs(v) <= a * b && abs(u * v) == abs(u) * abs(v)) by (nonlinear_arith)
        requires
            abs(u) <= a,
            abs(v) <= b,
    ;
}

// With u,v actual and x,y ideal, uv - xy = u(v-y) + v(u-x) - (u-x)(v-y).
proof fn product(u: real, v: real, x: real, y: real, a: real, b: real, e: real, f: real)
    requires
        abs(u) <= a,
        abs(v) <= b,
        abs(u - x) <= e,
        abs(v - y) <= f,
    ensures
        abs(u) * abs(v) <= a * b,
        abs(u * v - x * y) <= a * f + b * e + e * f,
{
    product_bound(u, v, a, b);
    product_bound(u, v - y, a, f);
    product_bound(v, u - x, b, e);
    product_bound(u - x, v - y, e, f);
    assert(u * v - x * y == u * (v - y) + v * (u - x) - (u - x) * (v - y)) by (nonlinear_arith);
}

// No hardware rounding here. The temporary bound is the sum of magnitudes,
// not a bound obtained by taking the absolute value after cancellation.
fn extend(prev: Float, a: Float, b: Float) -> (out: Option<Float>)
    ensures
        out is Some ==> {
            let r = out->Some_0;
            &&& forall|at: spec_fn(Cell) -> real| #[trigger]
                affine::eval(r.ideal, at) == affine::eval(prev.ideal, at) + affine::eval(
                    a.ideal,
                    at,
                ) * affine::eval(b.ideal, at)
            &&& forall|at: spec_fn(Cell) -> real, i: u16, j: u16| #[trigger]
                bf16_models(a, at, i, affine::eval(a.ideal, at)) && #[trigger] bf16_models(
                    b,
                    at,
                    j,
                    affine::eval(b.ideal, at),
                ) ==> {
                    let u = Storage::Bf16.decode(i as int);
                    let v = Storage::Bf16.decode(j as int);
                    &&& real_dy(prev.bound) + abs(u) * abs(v) <= real_dy(r.bound)
                    &&& real_dy(prev.error) + abs(
                        u * v - affine::eval(a.ideal, at) * affine::eval(b.ideal, at),
                    ) <= real_dy(r.error)
                }
        },
{
    if a.error.m < 0 || b.error.m < 0 || a.bound.m < 0 || b.bound.m < 0 {
        return None;
    }
    let pair = affine::mul(a.ideal, b.ideal)?;
    let ideal = affine::add(prev.ideal, pair)?;
    let bound = add_up(prev.bound, mul_up(a.bound, b.bound)?)?;
    let linear = add_up(mul_up(a.bound, b.error)?, mul_up(b.bound, a.error)?)?;
    let error = add_up(prev.error, add_up(linear, mul_up(a.error, b.error)?)?)?;
    proof {
        assert forall|at: spec_fn(Cell) -> real| #[trigger]
            affine::eval(ideal, at) == affine::eval(prev.ideal, at) + affine::eval(a.ideal, at)
                * affine::eval(b.ideal, at) by {
            assert(affine::eval(ideal, at) == affine::eval(prev.ideal, at) + affine::eval(
                pair,
                at,
            ));
        }
        assert forall|at: spec_fn(Cell) -> real, i: u16, j: u16| #[trigger]
            bf16_models(a, at, i, affine::eval(a.ideal, at)) && #[trigger] bf16_models(
                b,
                at,
                j,
                affine::eval(b.ideal, at),
            ) implies {
            let u = Storage::Bf16.decode(i as int);
            let v = Storage::Bf16.decode(j as int);
            &&& real_dy(prev.bound) + abs(u) * abs(v) <= real_dy(bound)
            &&& real_dy(prev.error) + abs(
                u * v - affine::eval(a.ideal, at) * affine::eval(b.ideal, at),
            ) <= real_dy(error)
        } by {
            product(
                Storage::Bf16.decode(i as int),
                Storage::Bf16.decode(j as int),
                affine::eval(a.ideal, at),
                affine::eval(b.ideal, at),
                real_dy(a.bound),
                real_dy(b.bound),
                real_dy(a.error),
                real_dy(b.error),
            );
        }
    }
    Some(Float { ideal, bound, error })
}

spec fn prefix(a: Seq<Float>, b: Seq<Float>, c: Float, n: nat, r: Float) -> bool {
    &&& forall|at: spec_fn(Cell) -> real| #[trigger]
        affine::eval(r.ideal, at) == ideal(a, b, c, n, at)
    &&& forall|at: spec_fn(Cell) -> real, words: Bf16Dot| #[trigger]
        operands(a, b, c, at, words) ==> {
            &&& words.decoded(n).mag <= real_dy(r.bound)
            &&& abs(words.decoded(n).x - affine::eval(r.ideal, at)) <= real_dy(r.error)
        }
}

/// `None` means insufficient headroom, unrepresentable ideal or failed bound
/// arithmetic. A success covers every result of the target's one-step relation.
pub fn dot(arch: TargetArch, a: &[Float], b: &[Float], c: Float) -> (out: Option<Float>)
    ensures
        out is Some ==> dot_correct(arch, a@, b@, c, out->Some_0),
{
    if a.len() != 16 || b.len() != 16 || c.bound.m < 0 || c.error.m < 0 {
        return None;
    }
    let mut acc = c;
    let mut ma = core_dy_zero();
    let mut mb = ma;
    let mut n = 0usize;
    while n < 16
        invariant
            a.len() == b.len() == 16,
            n <= 16,
            prefix(a@, b@, c, n as nat, acc),
            forall|i: int| 0 <= i < n ==> real_dy(#[trigger] a@[i].bound) <= real_dy(ma),
            forall|i: int| 0 <= i < n ==> real_dy(#[trigger] b@[i].bound) <= real_dy(mb),
        decreases 16 - n,
    {
        let x = a[n];
        let y = b[n];
        let next = extend(acc, x, y)?;
        ma = radius::upper(ma, x.bound);
        mb = radius::upper(mb, y.bound);
        proof {
            let k = (n + 1) as nat;
            assert forall|at: spec_fn(Cell) -> real| #[trigger]
                affine::eval(next.ideal, at) == ideal(a@, b@, c, k, at) by {
                assert(affine::eval(acc.ideal, at) == ideal(a@, b@, c, n as nat, at));
            }
            assert forall|at: spec_fn(Cell) -> real, words: Bf16Dot| #[trigger]
                operands(a@, b@, c, at, words) implies {
                &&& words.decoded(k).mag <= real_dy(next.bound)
                &&& abs(words.decoded(k).x - affine::eval(next.ideal, at)) <= real_dy(next.error)
            } by {
                assert(bf16_models(x, at, words.a[n as int], affine::eval(x.ideal, at)));
                assert(bf16_models(y, at, words.b[n as int], affine::eval(y.ideal, at)));
            }
        }
        acc = next;
        n += 1;
    }
    let (radius, bound) = radius::checked(arch, acc.bound, ma, mb)?;
    let error = add_up(acc.error, radius)?;
    let r = Float { ideal: acc.ideal, bound, error };
    proof {
        assert forall|at: spec_fn(Cell) -> real, words: Bf16Dot| #[trigger]
            operands(a@, b@, c, at, words) implies {
            &&& words.has_headroom(arch)
            &&& exists|d: u32| words.permits(arch, d)
            &&& forall|d: u32| #[trigger]
                words.permits(arch, d) ==> models(r, at, d as int, Some(ideal(a@, b@, c, 16, at)))
        } by {
            assert(radius::bounded(words.a, ma));
            assert(radius::bounded(words.b, mb));
            assert(words.has_headroom(arch));
            lemma_dot_exists(words, arch);
            assert forall|d: u32| #[trigger] words.permits(arch, d) implies models(
                r,
                at,
                d as int,
                Some(ideal(a@, b@, c, 16, at)),
            ) by {
                lemma_dot_error(words, arch, d);
                assert(rat_real(words.radius(arch)) <= real_dy(radius));
            }
        }
    }
    Some(r)
}

} // verus!
#[cfg(test)]
mod tests;
