//! Update one mapped slot for all heads. Each slot holds two coordinate
//! halves followed by a value vector. Page zero is protected.
use super::*;

const HEADS: Dim = Dim::bounded(0, 1, 128);

#[function(outputs(next = state))]
#[expect(
    clippy::too_many_arguments,
    reason = "Each tensor and the symbolic head count require a separate operator port"
)]
fn pair_rotate_scatter(
    data: Value<Real, 2>,
    cos: Value<Real, 2>,
    sin: Value<Real, 2>,
    positions: Value<Int, 1>,
    sequences: Value<Int, 1>,
    pages: Value<Int, 2>,
    state: Value<Real, 4>,
    heads: Value<Int, 0>,
) -> Value<Real, 4> {
    let _ = heads;
    let d = state.domain([state.axis(0), state.axis(1), state.axis(2), state.axis(3)]);
    let pos = positions.gather([d.int(0)]);
    let sequence = sequences.gather([d.int(0)]);
    let page = pages.gather([sequence, pos.floor_div(d.int(16))]);
    let target = page * d.int(16) + pos.floor_mod(d.int(16));
    let slot = d.coord(0) * d.int(16) + d.coord(1);
    let head = d.coord(2);
    let col = d.coord(3);
    let x = data.gather([head, col]);
    let pair = (col + d.int(64)).floor_mod(d.int(128));
    let y = data.gather([head, pair]);
    let i = col.floor_mod(d.int(64));
    let c = cos.gather([pos, i]);
    let s = sin.gather([pos, i]);
    let one = d.dyadic(CoreDy { m: 1, e: 0 });
    let negative = d.dyadic(CoreDy { m: -1, e: 0 });
    let sign = col.less(d.int(64)).select(negative, one);
    let key = x * c + y * (sign * s);
    let update = col.less(d.int(128)).select(key, x);
    slot.equal(target).select(update, state)
}

#[derive(Clone, Copy, PartialEq)]
enum Variant {
    Original,
    WrongPageStride,
    WrongSlotStride,
    NeighborSlot,
    WrongSign,
    InclusiveTail,
    OverwriteOther,
    PastPositions,
    PastSequences,
    PastPages,
    ProtectedPage,
}

fn rotary(target: TargetArch, variant: Variant) -> Submission {
    use Variant::*;
    let page_stride = if variant == WrongPageStride { 9 } else { 8 };
    let slot_stride = if variant == WrongSlotStride { 257 } else { 256 };
    let positions = if variant == PastPositions { 128 } else { 127 };
    let sequences = if variant == PastSequences { 8 } else { 7 };
    let pages = match variant {
        PastPages => range(1, 17),
        ProtectedPage => range(0, 16),
        _ => range(1, 16),
    };
    let coeff = Tensor::f32([128, 64]).range(UNIT);
    let op = pair_rotate_scatter::freeze(
        pair_rotate_scatter::Tensors {
            data: Tensor::f32([1, 256]).with_dim(0, HEADS).range(UNIT),
            cos: coeff,
            sin: coeff,
            positions: Tensor::new(Storage::U32, [1]).range(range(0, positions)),
            sequences: Tensor::new(Storage::U32, [1]).range(range(0, sequences)),
            pages: Tensor::new(Storage::U32, [8, 8]).range(pages),
            state: Tensor::f32([17, 16, 1, 256])
                .with_dim(2, HEADS)
                .protect_first(),
            heads: Tensor::dim_u32(HEADS),
        },
        contract(CoreDy { m: 1, e: -20 }, ZERO),
    )
    .unwrap();
    let grid = [
        DimExpr::Const { val: 256 },
        DimExpr::CdivConst {
            dim_id: 0,
            divisor: 2,
        },
        ONE,
    ];
    let launch = LaunchConfig::new("pair_rotate_scatter", target, grid, [256, 2, 1]);
    build(&op, launch, |k, op| {
        let p = op.ports();
        let (a, b, c, d, e, f, g) = (
            k.rd()?,
            k.rd()?,
            k.rd()?,
            k.rd()?,
            k.rd()?,
            k.rd()?,
            k.rd()?,
        );
        let data = k.ld_param_u64(a, p.data)?;
        let cos = k.ld_param_u64(b, p.cos)?;
        let sin = k.ld_param_u64(c, p.sin)?;
        let positions = k.ld_param_u64(d, p.positions)?;
        let sequences = k.ld_param_u64(e, p.sequences)?;
        let pages = k.ld_param_u64(f, p.pages)?;
        let state = k.ld_param_u64(g, p.state)?;
        let (n, i, j, t) = (k.r()?, k.r()?, k.r()?, k.r()?);
        let n = k.ld_param_u32(n, p.heads)?;
        let slot = k.read_special(i, SpecialReg::CtaIdX)?;
        let slot = k.add_u32(i, slot, 16)?;
        let head = k.read_special(j, SpecialReg::CtaIdY)?;
        let col = k.read_special(t, SpecialReg::TidX)?;
        let (pos, seq, block, offset) = (k.r()?, k.r()?, k.r()?, k.r()?);
        let lane = k.read_special(pos, SpecialReg::TidY)?;
        let head = k.mad_lo_u32(j, head, 2, lane)?;
        let live = k.pred()?;
        let cmp = if variant == InclusiveTail {
            CmpOp::Le
        } else {
            CmpOp::Lt
        };
        let live = k.setp_u32(live, cmp, head, n)?;
        k.if_then(live, |k| {
            let pos = k.ld_global_u32(pos, positions)?;
            let seq = k.ld_global_u32(seq, sequences)?;
            let page = k.shr_u32(block, pos, 4)?;
            let index = k.mad_lo_u32(block, seq, page_stride, page)?;
            let pointer = address(k, pages, index, 4)?;
            let phys = k.ld_global_u32(block, pointer)?;
            // For an odd position, clearing bit zero writes the adjacent
            // in-bounds slot instead of the requested one.
            let mask = if variant == NeighborSlot { 14 } else { 15 };
            let offset = k.and_b32(offset, pos, mask)?;
            let mapped = k.mad_lo_u32(block, phys, 16, offset)?;
            let active = k.pred()?;
            let active = k.setp_u32(active, CmpOp::Eq, slot, mapped)?;
            k.if_else(
                active,
                |k| {
                    let row = k.r()?;
                    let row = k.mad_lo_u32(row, mapped, n, head)?;
                    let out = k.mad_lo_u32(row.reg(), row, slot_stride, col)?;
                    let out = address(k, state, out, 4)?;
                    let source = k.r()?;
                    let index = k.mad_lo_u32(source, head, 256, col)?;
                    let addr = address(k, data, index, 4)?;
                    let x = k.f32()?;
                    let x = k.ld_global_f32(x, addr)?;
                    let key = k.pred()?;
                    let key = k.setp_u32(key, CmpOp::Lt, col, 128)?;
                    k.if_else(
                        key,
                        |k| {
                            let other = k.r()?;
                            let partner = k.add_u32(other, col, 64)?;
                            let partner = k.and_b32(other, partner, 127)?;
                            let index = k.mad_lo_u32(other, head, 256, partner)?;
                            let addr = address(k, data, index, 4)?;
                            let y = k.f32()?;
                            let y = k.ld_global_f32(y, addr)?;
                            let coef = k.r()?;
                            let i = k.and_b32(coef, col, 63)?;
                            let i = k.mad_lo_u32(coef, pos, 64, i)?;
                            let c = address(k, cos, i, 4)?;
                            let s = address(k, sin, i, 4)?;
                            let (cf, sf, sign) = (k.f32()?, k.f32()?, k.f32()?);
                            let c = k.ld_global_f32(cf, c)?;
                            let s = k.ld_global_f32(sf, s)?;
                            let left = k.pred()?;
                            let left = k.setp_u32(left, CmpOp::Lt, col, 64)?;
                            let one = k.mov_f32(sign, 1.0_f32.to_bits())?;
                            let first = if variant == WrongSign {
                                1.0_f32
                            } else {
                                -1.0_f32
                            };
                            let sign = k.selp_f32(sign, first.to_bits(), one, left)?;
                            let signed = k.mul_rn_f32(sf, sign, s)?;
                            let proj = k.mul_rn_f32(cf, x, c)?;
                            let rotated = k.fma_rn_f32(cf, y, signed, proj)?;
                            k.st_global_f32(out, rotated)
                        },
                        |k| k.st_global_f32(out, x),
                    )
                },
                |k| {
                    // The effect contract requires one write for every unprotected
                    // cell, including unselected slots. Copy their original bits.
                    let row = k.r()?;
                    let row = k.mad_lo_u32(row, slot, n, head)?;
                    let out = k.mad_lo_u32(row.reg(), row, 256, col)?;
                    let out = address(k, state, out, 4)?;
                    let old = k.f32()?;
                    let old = k.ld_global_f32(old, out)?;
                    let saved = if variant == OverwriteOther {
                        k.mov_f32(old.reg(), 0)?
                    } else {
                        old
                    };
                    k.st_global_f32(out, saved)
                },
            )
        })
    })
    .unwrap()
}

#[test]
fn rotary_update_and_slot_frame() {
    for target in TARGETS {
        package(
            target,
            rotary(target, Variant::Original),
            &[
                "setp.lt.u32",
                "@!%p0 bra",
                "ld.global.u32",
                "shr.u32",
                "and.b32",
                "fma.rn.f32",
                "st.global.f32",
            ],
        );
    }
}

#[test]
fn rejects_wrong_page_or_slot_stride() {
    for target in TARGETS {
        let reference = rotary(target, Variant::Original);
        for change in [Variant::WrongPageStride, Variant::WrongSlotStride] {
            reject_program(&reference, rotary(target, change));
        }
    }
}

#[test]
fn rejects_writing_an_unmapped_slot() {
    for target in TARGETS {
        let reference = rotary(target, Variant::Original);
        reject_program(&reference, rotary(target, Variant::NeighborSlot));
        reject_program(&reference, rotary(target, Variant::OverwriteOther));
    }
}

#[test]
fn rejects_wrong_rotation_sign() {
    for target in TARGETS {
        let reference = rotary(target, Variant::Original);
        reject_program(&reference, rotary(target, Variant::WrongSign));
    }
}

#[test]
fn rejects_out_of_bounds_or_protected_mapping() {
    use Variant::*;
    for target in TARGETS {
        let reference = rotary(target, Original);
        for change in [PastPositions, PastSequences, PastPages, ProtectedPage] {
            reject_contract(&reference, rotary(target, change));
        }
    }
}

#[test]
fn rejects_inclusive_scatter_tail() {
    for target in TARGETS {
        let reference = rotary(target, Variant::Original);
        reject_program(&reference, rotary(target, Variant::InclusiveTail));
    }
}
