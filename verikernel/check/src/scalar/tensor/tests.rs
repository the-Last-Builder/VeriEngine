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
