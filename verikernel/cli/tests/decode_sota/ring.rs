//! Each producer slot is released after the last pending matrix update.
//! The loop wraps its three-slot ring and reuses both barrier parities.
use super::matrix_core::*;
use super::{contract, package, symmetric};
use verikernel::{
    CmpOp, DimExpr, LaunchConfig, MbarrierRing, SpecialReg, Submission, TargetArch, build,
};
use verimath::{Real, Tensor, Value, function};

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    Clobber,
    Read,
    MissingCommit,
    NoDrain,
    WrongLimit,
    Warp,
    SingleGroup,
    Staggered,
}

#[function(outputs(c))]
pub fn product(a: Value<Real, 2>, b: Value<Real, 2>) -> Value<Real, 2> {
    let out = a.domain([a.axis(0), b.axis(0)]);
    let (i, j) = (out.coord(0), out.coord(1));
    out.zero().fold_to(a.extent(1, out), |t, sum| {
        sum + a.gather([i, t]) * b.gather([j, t])
    })
}

fn submission(arch: TargetArch, mode: Mode) -> verikernel::Result<Submission> {
    let op = product::freeze(
        product::Tensors {
            a: Tensor::bf16([128, 1024]).range(symmetric(-3)),
            b: Tensor::bf16([64, 1024]).range(symmetric(-3)),
            c: Tensor::f32([128, 64]),
        },
        contract(1, -1),
    )
    .unwrap();
    let group_mode = mode != Mode::Warp;
    let (rows, threads) = if group_mode { (64, 128) } else { (16, 32) };
    let step = if group_mode { 64 } else { 32 };
    let layout = if group_mode {
        verikernel::SwizzleKind::Xor128B
    } else {
        SWIZZLE
    };
    let offset = step * 2 * rows;
    let bytes = offset + step * 2 * 16;
    let stride = bytes + if group_mode { 0 } else { 512 };
    let grid = [4, 128 / u64::from(rows), 1].map(|val| DimExpr::Const { val });
    let launch = LaunchConfig::new("ring_product", arch, grid, [threads, 1, 1])
        .with_dynamic_smem(3 * stride);
    build(&op, launch, |k, op| {
        let ports = *op.ports();
        let (out, ma, mb) = (k.rd()?, k.rd()?, k.rd()?);
        let dst = k.ld_param_u64(out, ports.c)?;
        let map_a = k.tensor_map_2d(ports.a, [step, rows], layout, true)?;
        let map_b = k.tensor_map_2d(ports.b, [step, 16], layout, true)?;
        let a = k.ld_param_tensor_map(ma, map_a)?;
        let b = k.ld_param_tensor_map(mb, map_b)?;
        let lr = k.r()?;
        let limit = k.mov_u32(lr, 1024)?;
        let ring = MbarrierRing::declare(k, 3)?;
        let arena = k.extern_shared_b8(3 * stride, if group_mode { 1024 } else { 512 })?;
        let (x, y, z, w) = (k.r()?, k.r()?, k.r()?, k.r()?);
        let id = k.read_special(x, SpecialReg::TidX)?;
        let lane = k.read_special(y, SpecialReg::LaneId)?;
        let by = k.read_special(z, SpecialReg::CtaIdY)?;
        let bx = k.read_special(w, SpecialReg::CtaIdX)?;
        let (mr, nr) = (k.r()?, k.r()?);
        let m = k.mul_lo_u32(mr, by, rows)?;
        let n = k.mul_lo_u32(nr, bx, 16)?;
        let locals = if group_mode {
            None
        } else {
            let (u, v) = (k.r()?, k.r()?);
            Some((k.and_b32(u, lane, 15)?, k.and_b32(v, lane, 16)?))
        };
        let flag = k.pred()?;
        let leader = k.setp_u32(flag, CmpOp::Eq, id, 0)?;
        k.if_then(leader, |k| ring.init(k, 1, threads))?;
        k.bar_sync()?;
        let (f, e, d) = (k.r()?, k.r()?, k.r()?);
        let full = k.smem_base(f, ring.full_region())?;
        let empty = k.smem_base(e, ring.empty_region())?;
        let base = k.smem_base(d, arena)?;
        let (ir, sr, pr, er) = (k.r()?, k.r()?, k.r()?, k.r()?);
        let start = k.mov_u32(ir, 0)?;

        let initial = [k.mov_u32(sr, 0)?, k.mov_u32(pr, 0)?, k.mov_u32(er, 1)?];
        let mut zero = Vec::new();
        for _ in 0..8 {
            let r = k.f32()?;
            zero.push(k.mov_f32(r, 0u32)?);
        }
        let acc: Acc<'_> = zero.try_into().map_err(|_| verikernel::Error::Capacity)?;
        let (_, (_, sums)) =
            k.while_lt_u32(start, limit, step, (initial, acc), |k, t, (state, acc)| {
                let (ready, release) = ring.slot_barriers(k, full, empty, state[0])?;
                let (ar, br) = (k.r()?, k.r()?);
                let sa = k.mad_lo_u32(ar, state[0], stride, base)?;
                let sb = k.add_u32(br, sa, offset)?;
                k.if_then(leader, |k| {
                    let p = k.pred()?;
                    k.mbarrier_wait_parity(p, release, state[2])?;
                    k.tma_load_g2s(sa, a, [t, m], ready)?;
                    k.tma_load_g2s(sb, b, [t, n], ready)?;
                    k.mbarrier_arrive_expect_tx(ready, bytes)
                })?;
                let p = k.pred()?;
                k.mbarrier_wait_parity(p, ready, state[1])?;
                let d = match locals {
                    Some((r, c)) => warp(k, sa, sb, r, c, acc)?,
                    None => staggered(k, sa, sb, acc, mode)?,
                };
                k.hint(d[0]).represents_prefix(op.math().c, t);
                if group_mode && mode != Mode::NoDrain {
                    k.wgmma_wait_group(0)?;
                }
                k.mbarrier_arrive(release)?;
                Ok((advance(k, state)?, d))
            })?;
        store(k, dst, [m, n], lane, group_mode.then_some(id), sums)
    })
}

#[test]
fn ring_baseline() {
    for (arch, mode) in [
        (TargetArch::Sm90a, Mode::SingleGroup),
        (TargetArch::Sm120a, Mode::Warp),
    ] {
        let sub = submission(arch, mode).unwrap();
        package::assemble(&sub, "ring_product", arch);
    }
}

#[test]
fn staggered_groups() {
    let arch = TargetArch::Sm90a;
    let sub = submission(arch, Mode::Staggered).unwrap();
    let kernel = package::checked(&sub);
    let ptx = std::str::from_utf8(kernel.emit()).unwrap();
    let (first, last) = ptx.split_once("wgmma.wait_group.sync.aligned 1;").unwrap();
    assert_eq!(first.matches("wgmma.commit_group.sync.aligned;").count(), 2);
    assert_eq!(first.matches("wgmma.mma_async").count(), 2);
    let (rest, drained) = last.split_once("wgmma.wait_group.sync.aligned 0;").unwrap();
    assert!(drained.contains("mbarrier.arrive.shared::cta.b64"));
    assert_eq!(rest.matches("wgmma.mma_async").count(), 2);
    assert_eq!(rest.matches("wgmma.commit_group.sync.aligned;").count(), 1);
    // Check the assembled loop too. A serialized stream could have the right
    // PTX and still drain the whole warpgroup before the third update.
    let out = package::Output::single(arch, "ring_product", &sub);
    let artifact = verikernel_cli::package_checked_kernel(&kernel, &out.spec("ring_product"), None)
        .expect("certified warpgroup cubin");
    let sass = package::dump(&artifact, "--dump-sass");
    let (issued, rest) = sass.split_once("WARPGROUP.DEPBAR.LE gsb0, 0x1").unwrap();
    let (forwarded, drained) = rest.split_once("WARPGROUP.DEPBAR.LE gsb0, 0x0").unwrap();
    assert_eq!(issued.matches("HGMMA.64x16x16.F32.BF16").count(), 2);
    assert!(!issued.contains("WARPGROUP.DEPBAR"));
    assert_eq!(forwarded.matches("HGMMA.64x16x16.F32.BF16").count(), 2);
    assert!(!forwarded.contains("WARPGROUP.DEPBAR"));
    assert!(!drained.contains("HGMMA."));
    package::validate(artifact, "ring_product", arch);
}

#[test]
fn ring_rejections() {
    assert!(matches!(
        submission(TargetArch::Sm120a, Mode::Staggered),
        Err(verikernel::Error::UnsupportedWgmmaTarget(
            TargetArch::Sm120a
        ))
    ));
    let control = submission(TargetArch::Sm90a, Mode::Staggered).unwrap();
    for mode in [
        Mode::Clobber,
        Mode::Read,
        Mode::MissingCommit,
        Mode::NoDrain,
        Mode::WrongLimit,
    ] {
        package::rejected(&control, &submission(TargetArch::Sm90a, mode).unwrap());
    }
}
