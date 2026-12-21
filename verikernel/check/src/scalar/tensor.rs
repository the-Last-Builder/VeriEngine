//! One BF16 dot-accumulate cell. The caller supplies the two operands in
//! contraction order; this transfer does not select lanes or unpack fragments.
use super::float::packed::*;
use super::float::*;
use crate::model_proofs::hardware_tensor::feasibility::*;
use verikernel_model::hardware::tensor::{feasibility::*, *};
use verikernel_model::launch::TargetArch;
use verimath_check::numerics::affine::{self, Affine, Cell};
use verimath_check::numerics::{core_dy_zero, exact, CoreDy};
use verimath_model::analysis::Cut;
use verimath_model::opspec::value::*;
use verimath_model::opspec::Storage;
use verimath_model::rounding::*;
use vstd::prelude::*;

mod controls;
mod radius;
pub mod warpgroup;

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
    &&& models(c, at, words.c as int, Some(Cut::point(affine::eval(c.ideal, at))))
    &&& forall|i: int|
        0 <= i < 16 ==> bf16_models(
            a[i],
            at,
            #[trigger] words.a[i],
            Cut::point(affine::eval(a[i].ideal, at)),
        )
    &&& forall|i: int|
        0 <= i < 16 ==> bf16_models(
            b[i],
            at,
            #[trigger] words.b[i],
            Cut::point(affine::eval(b[i].ideal, at)),
        )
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
                words.permits(arch, d) ==> models(
                    r,
                    at,
                    d as int,
                    Some(Cut::point(ideal(a, b, c, 16, at))),
                )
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

fn fold_pairs(a: &[Float], b: &[Float], seed: &Float) -> (out: Option<Affine>)
    requires
        a.len() == b.len(),
    ensures
        out is Some ==> forall|at: spec_fn(Cell) -> real| #[trigger]
            affine::eval(out->Some_0, at) == ideal(a@, b@, *seed, a.len() as nat, at),
{
    let mut acc = seed.ideal;
    let mut n = 0usize;
    while n < a.len()
        invariant
            a.len() == b.len(),
            n <= a.len(),
            forall|at: spec_fn(Cell) -> real| #[trigger]
                affine::eval(acc, at) == ideal(a@, b@, *seed, n as nat, at),
        decreases a.len() - n,
    {
        let pair = affine::mul(a[n].ideal, b[n].ideal)?;
        let next = affine::add(acc, pair)?;
        proof {
            assert forall|at: spec_fn(Cell) -> real| #[trigger]
                affine::eval(next, at) == ideal(a@, b@, *seed, (n + 1) as nat, at) by {
                assert(affine::eval(next, at) == affine::eval(acc, at) + affine::eval(pair, at));
            }
        }
        acc = next;
        n += 1;
    }
    Some(acc)
}

// C may cancel the first pair, so keep the original fold. Conversely, a run
// preceding C may be adjacent only once the whole segment has been formed.
// Reassociate only the real sum; the numerical pass always starts at C.
fn accumulate(a: &[Float], b: &[Float], c: &Float) -> (out: Option<Affine>)
    requires
        a.len() == b.len(),
    ensures
        out is Some ==> forall|at: spec_fn(Cell) -> real| #[trigger]
            affine::eval(out->Some_0, at) == ideal(a@, b@, *c, a.len() as nat, at),
{
    if let Some(r) = fold_pairs(a, b, c) {
        return Some(r);
    }
    let z = core_dy_zero();
    let zero = Float { ideal: affine::constant(z), bound: z, error: z };
    let segment = fold_pairs(a, b, &zero)?;
    let r = affine::add(c.ideal, segment)?;
    proof {
        assert(0real / 1real == 0real) by (nonlinear_arith);
        assert forall|at: spec_fn(Cell) -> real| #[trigger]
            affine::eval(r, at) == ideal(a@, b@, *c, a.len() as nat, at) by {
            assert(affine::eval(zero.ideal, at) == 0real);
            assert(affine::eval(segment, at) == ideal(a@, b@, zero, a.len() as nat, at));
            assert(affine::eval(r, at) == affine::eval(c.ideal, at) + affine::eval(segment, at));
        }
    }
    Some(r)
}

// No hardware rounding here. The temporary bound is the sum of magnitudes,
// not a bound obtained by taking the absolute value after cancellation.
fn extend(bound: CoreDy, error: CoreDy, a: Float, b: Float) -> (out: Option<(CoreDy, CoreDy)>)
    ensures
        out is Some ==> {
            let r = out->Some_0;
            &&& forall|at: spec_fn(Cell) -> real, i: u16, j: u16| #[trigger]
                bf16_models(a, at, i, Cut::point(affine::eval(a.ideal, at)))
                    && #[trigger] bf16_models(b, at, j, Cut::point(affine::eval(b.ideal, at))) ==> {
                    let u = Storage::Bf16.decode(i as int);
                    let v = Storage::Bf16.decode(j as int);
                    &&& real_dy(bound) + abs(u) * abs(v) <= real_dy(r.0)
                    &&& real_dy(error) + abs(
                        u * v - affine::eval(a.ideal, at) * affine::eval(b.ideal, at),
                    ) <= real_dy(r.1)
                }
        },
{
    if a.error.m < 0 || b.error.m < 0 || a.bound.m < 0 || b.bound.m < 0 {
        return None;
    }
    let next_bound = add_up(bound, mul_up(a.bound, b.bound)?)?;
    let linear = add_up(mul_up(a.bound, b.error)?, mul_up(b.bound, a.error)?)?;
    let next_error = add_up(error, add_up(linear, mul_up(a.error, b.error)?)?)?;
    proof {
        assert forall|at: spec_fn(Cell) -> real, i: u16, j: u16| #[trigger]
            bf16_models(a, at, i, Cut::point(affine::eval(a.ideal, at))) && #[trigger] bf16_models(
                b,
                at,
                j,
                Cut::point(affine::eval(b.ideal, at)),
            ) implies {
            let u = Storage::Bf16.decode(i as int);
            let v = Storage::Bf16.decode(j as int);
            &&& real_dy(bound) + abs(u) * abs(v) <= real_dy(next_bound)
            &&& real_dy(error) + abs(u * v - affine::eval(a.ideal, at) * affine::eval(b.ideal, at))
                <= real_dy(next_error)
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
    Some((next_bound, next_error))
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
    let sum = accumulate(a, b, &c)?;
    let mut mag = c.bound;
    let mut inherited = c.error;
    let mut ma = core_dy_zero();
    let mut mb = ma;
    let mut n = 0usize;
    while n < 16
        invariant
            a.len() == b.len() == 16,
            n <= 16,
            forall|at: spec_fn(Cell) -> real, words: Bf16Dot| #[trigger]
                operands(a@, b@, c, at, words) ==> {
                    &&& words.decoded(n as nat).mag <= real_dy(mag)
                    &&& abs(words.decoded(n as nat).x - ideal(a@, b@, c, n as nat, at)) <= real_dy(
                        inherited,
                    )
                },
            forall|i: int| 0 <= i < n ==> real_dy(#[trigger] a@[i].bound) <= real_dy(ma),
            forall|i: int| 0 <= i < n ==> real_dy(#[trigger] b@[i].bound) <= real_dy(mb),
        decreases 16 - n,
    {
        let x = a[n];
        let y = b[n];
        let (next_mag, next_error) = extend(mag, inherited, x, y)?;
        ma = radius::upper(ma, x.bound);
        mb = radius::upper(mb, y.bound);
        proof {
            let k = (n + 1) as nat;
            assert forall|at: spec_fn(Cell) -> real, words: Bf16Dot| #[trigger]
                operands(a@, b@, c, at, words) implies {
                &&& words.decoded(k).mag <= real_dy(next_mag)
                &&& abs(words.decoded(k).x - ideal(a@, b@, c, k, at)) <= real_dy(next_error)
            } by {
                assert(bf16_models(
                    x,
                    at,
                    words.a[n as int],
                    Cut::point(affine::eval(x.ideal, at)),
                ));
                assert(bf16_models(
                    y,
                    at,
                    words.b[n as int],
                    Cut::point(affine::eval(y.ideal, at)),
                ));
            }
        }
        mag = next_mag;
        inherited = next_error;
        n += 1;
    }
    let (radius, bound) = radius::checked(arch, mag, ma, mb)?;
    let error = add_up(inherited, radius)?;
    let r = Float { ideal: sum, bound, error };
    proof {
        assert forall|at: spec_fn(Cell) -> real, words: Bf16Dot| #[trigger]
            operands(a@, b@, c, at, words) implies {
            &&& words.has_headroom(arch)
            &&& exists|d: u32| words.permits(arch, d)
            &&& forall|d: u32| #[trigger]
                words.permits(arch, d) ==> models(
                    r,
                    at,
                    d as int,
                    Some(Cut::point(ideal(a@, b@, c, 16, at))),
                )
        } by {
            assert(radius::bounded(words.a, ma));
            assert(radius::bounded(words.b, mb));
            assert(words.has_headroom(arch));
            lemma_dot_exists(words, arch);
            assert forall|d: u32| #[trigger] words.permits(arch, d) implies models(
                r,
                at,
                d as int,
                Some(Cut::point(ideal(a@, b@, c, 16, at))),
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
mod tests {
    use super::*;
    use crate::profile::hw_profile;
    use crate::scalar::float::{immediate, input};
    use verimath_check::numerics::{dy_le, dy_lt};
    use verimath_model::CoreValueRange;

    fn dy(m: i128, e: i64) -> CoreDy {
        CoreDy { m, e }
    }

    fn imm(bits: u32) -> Float {
        immediate(bits).unwrap()
    }

    fn axis(buffer: u32, start: u32, stride: u32) -> [Float; 16] {
        std::array::from_fn(|i| {
            input(
                Cell {
                    buffer,
                    index: (start + i as u32) * stride,
                },
                Some(CoreValueRange {
                    lo: dy(-1, 0),
                    hi: dy(1, 0),
                }),
            )
        })
    }

    #[test]
    fn distinct_paired_cells_extend_an_existing_accumulator() {
        for arch in [TargetArch::Sm90a, TargetArch::Sm120a] {
            let first = dot(arch, &axis(0, 0, 1), &axis(1, 0, 8), imm(0)).unwrap();
            assert_eq!(first.ideal.run.last, 15);
            assert!(dy_lt(dy(16, 0), first.bound) && dy_lt(first.bound, dy(17, 0)));
            assert!(dy_lt(dy(1, -17), first.error) && dy_lt(first.error, dy(1, -16)));
            let second = dot(arch, &axis(0, 16, 1), &axis(1, 16, 8), first).unwrap();
            assert_eq!(
                second.ideal.variable,
                Some(Cell {
                    buffer: 0,
                    index: 0
                })
            );
            assert_eq!(second.ideal.run.last, 31);
            assert_eq!(second.ideal.run.stride, 1);
            assert_eq!(
                second.ideal.run.pair,
                Some((
                    Cell {
                        buffer: 1,
                        index: 0
                    },
                    8
                ))
            );
            assert!(dy_lt(dy(32, 0), second.bound) && dy_lt(second.bound, dy(33, 0)));
            // Includes the first update's error as well as the second radius.
            assert!(dy_lt(dy(3, -17), second.error) && dy_lt(second.error, dy(1, -14)));
        }
    }

    fn reference(start: u32, len: u32, bias: i128) -> Affine {
        Affine {
            variable: Some(Cell {
                buffer: 4,
                index: 3 * start,
            }),
            run: affine::Run {
                last: len - 1,
                stride: 3,
                pair: Some((
                    Cell {
                        buffer: 7,
                        index: 5 * start,
                    },
                    5,
                )),
            },
            scale: dy(1, 0),
            bias: dy(bias, 0),
        }
    }

    #[test]
    fn adjacent_segments_preserve_the_ideal_but_not_the_rounding_order() {
        let a = axis(4, 7, 3);
        let b = axis(7, 7, 5);
        let x = axis(4, 23, 3).map(|v| Float {
            bound: dy(16, 0),
            error: dy(1, -8),
            ..v
        });
        let y = axis(7, 23, 5);
        let c = imm(0x3f800000);
        let expected = reference(7, 32, 1);
        for arch in [TargetArch::Sm90a, TargetArch::Sm120a] {
            let early = dot(arch, &a, &b, c).unwrap();
            let late = dot(arch, &x, &y, c).unwrap();
            let forward = dot(arch, &x, &y, early).unwrap();
            let backward = dot(arch, &a, &b, late).unwrap();
            assert!(affine::equivalent(forward.ideal, expected));
            assert!(affine::equivalent(backward.ideal, expected));
            // The first step's radius contributes to both the inherited
            // error and the magnitude used by the second step.
            assert!(dy_lt(forward.error, backward.error));
            assert!(dy_lt(forward.bound, backward.bound));
            assert!(dy_lt(late.error, backward.error));
            // Renumbering the smaller segment to follow C must not change
            // any numerical work, including inherited error.
            let after = dot(arch, &axis(4, 39, 3), &axis(7, 39, 5), late).unwrap();
            assert_eq!(backward.error, after.error);
            assert_eq!(backward.bound, after.bound);
        }
    }

    #[test]
    fn a_gap_wrong_partner_or_repeated_tile_never_matches_the_reference() {
        let arch = TargetArch::Sm90;
        let a = axis(4, 23, 3);
        let b = axis(7, 23, 5);
        let c = dot(arch, &a, &b, imm(0x3f800000)).unwrap();
        let expected = reference(7, 32, 1);
        for (i, j) in [(6, 6), (7, 6), (7, 23)] {
            let result = dot(arch, &axis(4, i, 3), &axis(7, j, 5), c);
            assert!(!result.is_some_and(|r| affine::equivalent(r.ideal, expected)));
        }
        // Repeating a valid instruction is representable, but counts twice.
        let repeated = dot(arch, &a, &b, c).unwrap();
        assert!(!affine::equivalent(repeated.ideal, expected));
        let twice = Affine {
            scale: dy(2, 0),
            ..reference(23, 16, 1)
        };
        assert!(affine::equivalent(repeated.ideal, twice));
    }

    #[test]
    fn cancelling_the_first_pair_allows_an_unrelated_remaining_run() {
        let mut a = axis(4, 7, 3);
        let b = axis(7, 7, 5);
        a[0] = axis(9, 2, 1)[0];
        let pair = affine::mul(a[0].ideal, b[0].ideal).unwrap();
        let c = Float {
            ideal: affine::sub(imm(0).ideal, pair).unwrap(),
            ..imm(0x3f800000)
        };
        let r = dot(TargetArch::Sm120, &a, &b, c).unwrap();
        assert!(affine::equivalent(r.ideal, reference(8, 15, 0)));
        assert!(dy_lt(dy(17, 0), r.bound));
    }

    #[test]
    fn adjoining_a_preceding_segment_still_requires_headroom() {
        let arch = TargetArch::Sm120a;
        let left = |start| {
            axis(4, start, 3).map(|v| Float {
                bound: dy(1, 61),
                ..v
            })
        };
        let right = |start| {
            axis(7, start, 5).map(|v| Float {
                bound: dy(1, 62),
                ..v
            })
        };
        // Each 16-term segment alone has magnitude 2^127.
        let late = dot(arch, &left(23), &right(23), imm(0)).unwrap();
        let early = dot(arch, &left(7), &right(7), imm(0)).unwrap();
        assert!(dot(arch, &left(7), &right(7), late).is_none());
        assert!(dot(arch, &left(23), &right(23), early).is_none());
    }

    #[test]
    fn cross_errors_are_charged_for_each_pair() {
        let uncertain = Float {
            error: dy(1, -8),
            ..imm(0x3f800000)
        };
        let r = dot(TargetArch::Sm90, &[uncertain; 16], &[uncertain; 16], imm(0)).unwrap();
        // 16 * (2 * 2^-8 + 2^-16), plus the target allowance.
        assert!(dy_lt(dy(513, -12), r.error) && dy_lt(r.error, dy(514, -12)));
    }

    #[test]
    fn cancellation_with_c_preserves_magnitude_and_error() {
        let mut a = [imm(0); 16];
        a[0] = imm(0xbf800000);
        let r = dot(
            TargetArch::Sm120,
            &a,
            &[imm(0x3f800000); 16],
            imm(0x3f800000),
        )
        .unwrap();
        assert!(affine::equivalent(r.ideal, imm(0).ideal));
        assert!(dy_lt(dy(2, 0), r.bound));
        assert!(dy_le(dy(1, -20), r.error) && dy_lt(r.error, dy(1, -19)));
    }

    #[test]
    fn tiny_products_and_both_alignment_scales_survive_underflow() {
        let arch = TargetArch::Sm90a;
        let mut a = [imm(0); 16];
        let mut b = a;
        a[0] = imm(0x00010000); // BF16 word 1 = 2^-133.
        b[0] = a[0];
        let tiny = dot(arch, &a, &b, imm(0)).unwrap();
        assert!(affine::equivalent(
            tiny.ideal,
            affine::constant(dy(1, -266))
        ));
        assert!(dy_lt(dy(1, -148), tiny.error));
        b[0] = imm(0x3f800000);
        let nominal = dot(arch, &a, &b, imm(0)).unwrap();
        let base = hw_profile(arch).mma_bf16_step_abs;
        assert!(dy_lt(dy(base.m, base.e + 1), nominal.error));
        // Disjoint support: the maxima still give a product anchor even though
        // every paired product is zero.
        a.swap(0, 1);
        a[1] = b[0];
        let disjoint = dot(arch, &a, &b, imm(0)).unwrap();
        assert!(affine::equivalent(disjoint.ideal, imm(0).ideal));
        assert!(dy_le(dy(1, -24), disjoint.error));
    }

    #[test]
    fn rejects_incomplete_or_overfull_cells_and_insufficient_headroom() {
        let arch = TargetArch::Sm120a;
        let z = imm(0);
        let zeros = [z; 16];
        assert!(dot(arch, &zeros[..15], &zeros, z).is_none());
        assert!(dot(arch, &zeros, &[z; 17], z).is_none());
        assert!(dot(arch, &zeros, &zeros, imm(0x7f7fffff)).is_none());
        let huge = [imm(0x7f7f0000); 16];
        assert!(dot(arch, &huge, &huge, z).is_none());
    }
}
