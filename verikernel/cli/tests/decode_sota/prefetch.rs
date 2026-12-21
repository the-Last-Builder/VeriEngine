//! Overlap TMA for tile t + 2 with native warp MMA for tile t.
//! Each 32 by 32 output tile is owned by one warp.
use super::matrix_core::U;
use super::package::{TARGETS, assemble, rejected};
use super::ring::product;
use super::{contract, symmetric};
use verikernel::{
    CmpOp, Def, DimExpr, Kernel, LaunchConfig, MbarrierRing, Reg64, RegF32, Result, SpecialReg,
    Submission, SwizzleKind, TargetArch, build,
};
use verimath::Tensor;

type Tile<'k> = [Def<'k, RegF32>; 32];
const SWIZZLE: SwizzleKind = SwizzleKind::Xor128B;
const N: u32 = 4096;
const K: u32 = 1024;
const BYTES: u32 = 32 * 64 * 2;
const STRIDE: u32 = 2 * BYTES;
const STAGES: u32 = 3;

fn update<'k>(
    k: &mut Kernel<'k>,
    bases: [U<'k>; 2],
    row: U<'k>,
    col: U<'k>,
    mut acc: Tile<'k>,
) -> Result<Tile<'k>> {
    let mut fragments = Vec::new();
    for _ in 0..4 {
        fragments.push([k.r()?, k.r()?, k.r()?, k.r()?]);
    }
    let (i, j, ptr) = (k.r()?, k.r()?, k.r()?);
    for part in 0..4 {
        let c = if part == 0 {
            col
        } else {
            k.add_u32(j, col, part * 32)?
        };
        let mut words = Vec::new();
        for (id, regs) in fragments.iter().enumerate() {
            let r = if id % 2 == 0 {
                row
            } else {
                k.add_u32(i, row, 16)?
            };
            let address = k.swizzled_smem_addr(ptr, bases[id / 2], r, c, 128, SWIZZLE)?;
            words.push(k.ldmatrix_x4_b16(*regs, address, false)?);
        }
        for (index, dst) in acc.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let a = words[index / 4];
            let b = words[2 + (index % 4) / 2];
            let offset = index % 2;
            let addend = *dst;
            let result = k.mma_sync_bf16_m16n8k16(
                addend.map(|v| v.reg()),
                a,
                [b[offset], b[offset + 2]],
                addend,
            )?;
            *dst = result;
        }
    }
    Ok(acc)
}

fn publish<'k>(
    k: &mut Kernel<'k>,
    origin: [U<'k>; 2],
    lane: U<'k>,
    out: Def<'k, Reg64>,
    values: Tile<'k>,
) -> Result<()> {
    let (a, b, i, j, row, col, index) = (k.r()?, k.r()?, k.r()?, k.r()?, k.r()?, k.r()?, k.r()?);
    let (off, ptr) = (k.rd()?, k.rd()?);
    let quad = k.shr_u32(a, lane, 2)?;
    let inner = k.and_b32(b, lane, 3)?;
    let pair = k.shl_b32(b, inner, 1)?;
    let m = k.add_u32(i, origin[0], quad)?;
    let n = k.add_u32(j, origin[1], pair)?;
    for (v, value) in values.into_iter().enumerate() {
        let id = v as u32;
        let dr = 16 * (id / 16) + 8 * ((id / 2) % 2);
        let dc = 8 * ((id / 4) % 4) + id % 2;
        let r = if dr == 0 { m } else { k.add_u32(row, m, dr)? };
        let c = if dc == 0 { n } else { k.add_u32(col, n, dc)? };
        let cell = k.mad_lo_u32(index, r, N, c)?;
        let delta = k.mul_wide_u32(off, cell, 2)?;
        let address = k.add_u64(ptr, out, delta)?;
        k.st_global_f32_as_bf16(address, value)?;
    }
    Ok(())
}

fn submission(arch: TargetArch, omit_wait: bool) -> Result<Submission> {
    let op = product::freeze(
        product::Tensors {
            a: Tensor::bf16([32, K.into()]).range(symmetric(-6)),
            b: Tensor::bf16([N.into(), K.into()]).range(symmetric(-6)),
            c: Tensor::bf16([32, N.into()]),
        },
        contract(1, -5),
    )
    .unwrap();
    let grid = [u64::from(N / 32), 1, 1].map(|val| DimExpr::Const { val });
    let launch = LaunchConfig::new("prefetched_projection", arch, grid, [32, 1, 1])
        .with_dynamic_smem(STAGES * STRIDE);
    build(&op, launch, |k, op| {
        let p = *op.ports();
        let (o, a, b) = (k.rd()?, k.rd()?, k.rd()?);
        let out = k.ld_param_u64(o, p.c)?;
        let left = k.tensor_map_2d(p.a, [64, 32], SWIZZLE, true)?;
        let right = k.tensor_map_2d(p.b, [64, 32], SWIZZLE, true)?;
        let ma = k.ld_param_tensor_map(a, left)?;
        let mb = k.ld_param_tensor_map(b, right)?;
        let ring = MbarrierRing::declare(k, STAGES)?;
        let arena = k.extern_shared_b8(STAGES * STRIDE, 1024)?;
        let (l, x, y, i, j) = (k.r()?, k.r()?, k.r()?, k.r()?, k.r()?);
        let lane = k.read_special(l, SpecialReg::LaneId)?;
        let bx = k.read_special(x, SpecialReg::CtaIdX)?;
        let by = k.read_special(y, SpecialReg::CtaIdY)?;
        let m = k.mul_lo_u32(i, by, 32)?;
        let n = k.mul_lo_u32(j, bx, 32)?;
        let (f, e, d) = (k.r()?, k.r()?, k.r()?);
        let full = k.smem_base(f, ring.full_region())?;
        let empty = k.smem_base(e, ring.empty_region())?;
        let base = k.smem_base(d, arena)?;
        let pred = k.pred()?;
        let leader = k.setp_u32(pred, CmpOp::Eq, lane, 0)?;
        k.if_then(leader, |k| {
            k.mbarrier_init(full, 1)?;
            k.mbarrier_init(empty, 32)?;
            for s in 1..STAGES {
                let f = k.add_u32(x, full, s * 8)?;
                k.mbarrier_init(f, 1)?;
                let e = k.add_u32(x, empty, s * 8)?;
                k.mbarrier_init(e, 32)?;
            }
            k.fence_mbarrier_init_release_cluster()
        })?;
        k.bar_sync()?;
        k.if_then(leader, |k| {
            let (a, b) = (k.r()?, k.r()?);
            for s in 0..STAGES - 1 {
                let slot = k.mov_u32(x, s)?;
                let (ready, _) = ring.slot_barriers(k, full, empty, slot)?;
                let t = k.mov_u32(y, s * 64)?;
                let sa = k.add_u32(a, base, s * STRIDE)?;
                let sb = k.add_u32(b, sa, BYTES)?;
                k.tma_load_g2s(sa, ma, [t, m], ready)?;
                k.tma_load_g2s(sb, mb, [t, n], ready)?;
                k.mbarrier_arrive_expect_tx(ready, STRIDE)?;
            }
            Ok(())
        })?;
        let (r, c) = (k.r()?, k.r()?);
        let row = k.and_b32(r, lane, 15)?;
        let half = k.shr_u32(x, lane, 4)?;
        let col = k.shl_b32(c, half, 4)?;
        let (start, end, read, par, write, phase, next) =
            (k.r()?, k.r()?, k.r()?, k.r()?, k.r()?, k.r()?, k.r()?);
        let begin = k.mov_u32(start, 0)?;
        let limit = k.mov_u32(end, K)?;
        let init = [
            k.mov_u32(read, 0)?,
            k.mov_u32(par, 0)?,
            k.mov_u32(write, 2)?,
            k.mov_u32(phase, 1)?,
            k.mov_u32(next, 128)?,
        ];
        let mut zeros = Vec::new();
        for _ in 0..32 {
            let f = k.f32()?;
            zeros.push(k.mov_f32(f, 0u32)?);
        }
        let acc: Tile<'_> = zeros.try_into().map_err(|_| verikernel::Error::Capacity)?;
        let (_, (_, values)) = k.while_lt_u32(
            begin,
            limit,
            64,
            (init, acc),
            |k, t, ([rd, rp, wr, wp, tk], acc)| {
                let (a, b, flag) = (k.r()?, k.r()?, k.pred()?);
                let more = k.setp_u32(flag, CmpOp::Lt, tk, limit)?;
                k.if_then(leader, |k| {
                    k.if_then(more, |k| {
                        let (ready, free) = ring.slot_barriers(k, full, empty, wr)?;
                        if !omit_wait {
                            k.mbarrier_wait_parity(flag, free, wp)?;
                        }
                        let sa = k.mad_lo_u32(a, wr, STRIDE, base)?;
                        let sb = k.add_u32(b, sa, BYTES)?;
                        k.tma_load_g2s(sa, ma, [tk, m], ready)?;
                        k.tma_load_g2s(sb, mb, [tk, n], ready)?;
                        k.mbarrier_arrive_expect_tx(ready, STRIDE)
                    })
                })?;
                let (ready, free) = ring.slot_barriers(k, full, empty, rd)?;
                k.mbarrier_wait_parity(flag, ready, rp)?;
                let sa = k.mad_lo_u32(a, rd, STRIDE, base)?;
                let sb = k.add_u32(b, sa, BYTES)?;
                let acc = update(k, [sa, sb], row, col, acc)?;
                k.hint(acc[0]).represents_prefix(op.math().c, t);
                k.mbarrier_arrive(free)?;
                let (rd, rp) = ring.advance_slot(k, rd, rp)?;
                let (wr, wp) = ring.advance_slot(k, wr, wp)?;
                let tk = k.add_u32(next, tk, 64)?;
                Ok(([rd, rp, wr, wp, tk], acc))
            },
        )?;
        publish(k, [m, n], lane, out, values)
    })
}

#[test]
fn prefetch_into_released_slots() {
    for arch in TARGETS {
        let sub = submission(arch, false).unwrap();
        let bytes = sub.ptx_bytes().unwrap();
        let ptx = std::str::from_utf8(&bytes).unwrap();
        assert!(!ptx.contains("wgmma."));
        assert_eq!(ptx.matches("mma.sync.aligned.m16n8k16").count(), 32);
        assert_eq!(ptx.matches("cp.async.bulk.tensor.2d").count(), 6);
        assemble(&sub, "prefetched_projection", arch);
        rejected(&sub, &submission(arch, true).unwrap());
    }
}
