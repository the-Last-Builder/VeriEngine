use super::{budget, ordered_product, panel, Word};
use verikernel::{
    build, CmpOp, Def, Kernel, Launch, Reg64, Result, SpecialReg, Submission, TargetArch, WgmmaAcc,
};
use verikernel_format::{freeze_spec, lower_ptx, read_launch, read_program};
use verikernel_model::ir::{FlatPtxLine, KernelInst};
use verikernel_model::launch::{CoreParamKind, DimExpr};
use verimath::{function, Frozen, Real, Tensor, Value};
use verimath_model::{CoreDy, CoreValueRange};

#[function(outputs(y))]
pub(super) fn product64(a: Value<Real, 1>, b: Value<Real, 1>) -> Value<Real, 1> {
    ordered_product(a, b, 64, 16)
}

pub(super) fn spec() -> Frozen<product64::Definition> {
    let r = CoreValueRange {
        lo: CoreDy { m: -1, e: -3 },
        hi: CoreDy { m: 1, e: -3 },
    };
    product64::freeze(
        product64::Tensors {
            a: Tensor::f32([64 * 16]).range(r),
            b: Tensor::f32([8 * 16]).range(r),
            y: Tensor::f32([64 * 8]),
        },
        budget(-8),
    )
    .unwrap()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Mode {
    Ss,
    Rs,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Case {
    Ordered,
    MissingWait,
    MissingProxy,
    SwapOutputs,
    EarlyUse,
}

// Unswizzled K-major cores. Advancing K by eight skips 128 bytes; advancing
// the row by eight skips 256 bytes. All three fields count 16-byte units.
fn descriptor<'k>(k: &mut Kernel<'k>, base: Word<'k>) -> Result<Def<'k, Reg64>> {
    let masked = k.and_b32(base.reg(), base, 0x3ffff)?;
    let start = k.shr_u32(masked.reg(), masked, 4)?;
    let wide = k.rd()?;
    let start = k.cvt_u64_u32(wide, start)?;
    k.or_b64_imm(wide, start, (8 << 16) | (16 << 32))
}

pub(super) fn submission(
    spec: &Frozen<product64::Definition>,
    mode: Mode,
    case: Case,
) -> Submission {
    let launch = Launch {
        entry: "product64",
        target: TargetArch::Sm90a,
        grid: [1; 3],
        block: [128, 1, 1],
    };
    build(spec, launch, |k, op| {
        let (a, b, y) = (k.rd()?, k.rd()?, k.rd()?);
        let a = k.ld_param_u64(a, op.ports().a)?;
        let b = k.ld_param_u64(b, op.ports().b)?;
        let y = k.ld_param_u64(y, op.ports().y)?;

        // A warp owns sixteen rows. Each quad supplies two of these rows,
        // eight apart, and each lane within it owns an adjacent pair.
        let (tid, lane, quad, row) = (k.r()?, k.r()?, k.r()?, k.r()?);
        let tid = k.read_special(tid, SpecialReg::TidX)?;
        let lane = k.read_special(lane, SpecialReg::LaneId)?;
        let quad = k.shr_u32(quad, lane, 2)?;
        let warp = k.shr_u32(row, tid, 5)?;
        let row = k.mad_lo_u32(row, warp, 16, quad)?;
        let local = k.and_b32(lane.reg(), lane, 3)?;
        let pair = k.shl_b32(local.reg(), local, 1)?;

        let (index, bytes) = (k.r()?, k.rd()?);
        let first = k.mad_lo_u32(index, row, 16, pair)?;
        let offset = k.mul_wide_u32(bytes, first, 4)?;
        let [top_lo, top_hi] = panel(k, a, offset)?;
        let lower = k.add_u64_imm(a.reg(), a, 8 * 16 * 4)?;
        let [bottom_lo, bottom_hi] = panel(k, lower, offset)?;
        let desc_a = if mode == Mode::Ss {
            let tile = k.shared_b8(2048)?;
            let (base, addr) = (k.r()?, k.r()?);
            let base = k.smem_base(base, tile)?;
            let addr = k.mad_lo_u32(addr, tid, 16, base)?;
            // Provider lanes 0..7, 8..15, 16..23, 24..31 address four
            // consecutive 8x8 matrices in this warp's 512-byte slice.
            k.stmatrix_x4_b16(addr, [top_lo, top_hi, bottom_lo, bottom_hi], false)?;
            Some(descriptor(k, base)?)
        } else {
            None
        };

        // Only warp zero produces B. x4 writes 32 distinct rows: the first
        // two matrices supply B, the remaining two fill the unused half.
        let tile = k.shared_b8(512)?;
        let (base, pred) = (k.r()?, k.pred()?);
        let base = k.smem_base(base, tile)?;
        let producer = k.setp_u32(pred, CmpOp::Lt, tid, 32)?;
        k.if_else(
            producer,
            |k| {
                let first = k.mad_lo_u32(index, quad, 16, pair)?;
                let offset = k.mul_wide_u32(bytes, first, 4)?;
                let [lo, hi] = panel(k, b, offset)?;
                let addr = k.mad_lo_u32(index, tid, 16, base)?;
                k.stmatrix_x4_b16(addr, [lo, hi, lo, hi], false)
            },
            |_| Ok(()),
        )?;
        let desc_b = descriptor(k, base)?;
        if case != Case::MissingProxy {
            k.fence_proxy_async_shared_cta()?;
        }
        k.bar_sync()?;

        let first = k.mad_lo_u32(index, row, 8, pair)?;
        let offset = k.mul_wide_u32(bytes, first, 4)?;
        let out = k.add_u64(y.reg(), y, offset)?;
        let dst = WgmmaAcc::New([k.f32()?, k.f32()?, k.f32()?, k.f32()?]);
        k.wgmma_fence()?;
        let mut d = match desc_a {
            Some(a) => k.wgmma_mma_async_ss_bf16(dst, a, desc_b, false, false)?,
            None => {
                let a = [top_lo, bottom_lo, top_hi, bottom_hi];
                k.wgmma_mma_async_rs_bf16(dst, a, desc_b, false)?
            }
        };
        k.wgmma_commit_group()?;
        if !matches!(case, Case::MissingWait | Case::EarlyUse) {
            k.wgmma_wait_group(0)?;
        }
        if case == Case::SwapOutputs {
            d.swap(2, 3);
        }
        k.st_global_f32(out, d[0])?;
        if case == Case::EarlyUse {
            k.wgmma_wait_group(0)?;
        }
        for (cell, value) in [(1, d[1]), (64, d[2]), (65, d[3])] {
            let addr = k.add_u64_imm(bytes, out, 4 * cell)?;
            k.st_global_f32(addr, value)?;
        }
        Ok(())
    })
    .unwrap()
}

// Inspect the frozen ABI and the actual issue-to-store register order. This
// checks construction, not participation, visibility, completion or arithmetic.
fn inspect(candidate: &Submission, mode: Mode, case: Case) {
    use KernelInst::*;
    let (_, p, l) = candidate.frames();
    let launch = read_launch(l).unwrap();
    assert_eq!(launch.target_arch, TargetArch::Sm90a);
    assert_eq!(launch.grid, [DimExpr::Const { val: 1 }; 3]);
    assert_eq!(launch.block, [128, 1, 1]);
    assert_eq!(launch.params.len(), 3);
    for (id, arg) in launch.params.iter().enumerate() {
        assert_eq!(arg.param_id, id as u32);
        assert_eq!(arg.kind, CoreParamKind::Ptr { buf_id: id as u32 });
    }
    let module = lower_ptx(&launch, &read_program(p).unwrap()).unwrap();
    let mut ops = module.lines.iter().filter_map(|line| {
        let FlatPtxLine::Inst { inst } = line else {
            return None;
        };
        match inst {
            StMatrixX4B16 { .. }
            | FenceProxyAsyncSharedCta
            | BarSync
            | WgmmaFence
            | WgmmaMmaAsyncSsBf16 { .. }
            | WgmmaMmaAsyncRsBf16 { .. }
            | WgmmaCommitGroup
            | WgmmaWaitGroup { .. }
            | StGlobalF32 { .. } => Some(inst),
            _ => None,
        }
    });
    let producers = if mode == Mode::Ss { 2 } else { 1 };
    for _ in 0..producers {
        assert!(matches!(
            ops.next(),
            Some(StMatrixX4B16 { trans: false, .. })
        ));
    }
    if case != Case::MissingProxy {
        assert_eq!(ops.next(), Some(&FenceProxyAsyncSharedCta));
    }
    assert_eq!(ops.next(), Some(&BarSync));
    assert_eq!(ops.next(), Some(&WgmmaFence));
    let d = match (mode, ops.next()) {
        (
            Mode::Ss,
            Some(WgmmaMmaAsyncSsBf16 {
                d_regs,
                n_dim: 8,
                scale_d: false,
                trans_a: false,
                trans_b: false,
                ..
            }),
        ) => d_regs,
        (
            Mode::Rs,
            Some(WgmmaMmaAsyncRsBf16 {
                d_regs,
                n_dim: 8,
                scale_d: false,
                trans_b: false,
                ..
            }),
        ) => d_regs,
        other => panic!("unexpected issue: {other:?}"),
    };
    assert_eq!(d.len(), 4);
    assert_eq!(ops.next(), Some(&WgmmaCommitGroup));
    let order = if case == Case::SwapOutputs {
        [0, 1, 3, 2]
    } else {
        [0, 1, 2, 3]
    };
    let wait_before = match case {
        Case::MissingWait => None,
        Case::EarlyUse => Some(1),
        _ => Some(0),
    };
    for (store, slot) in order.into_iter().enumerate() {
        if wait_before == Some(store) {
            assert_eq!(ops.next(), Some(&WgmmaWaitGroup { max_pending: 0 }));
        }
        assert!(matches!(ops.next(), Some(StGlobalF32 { val_f, .. }) if *val_f == d[slot]));
    }
    assert_eq!(ops.next(), None);
}

pub(super) fn constructions() {
    let spec = spec();
    let approved = freeze_spec(spec.data()).unwrap();
    for mode in [Mode::Ss, Mode::Rs] {
        let good = submission(&spec, mode, Case::Ordered);
        let (s, p, l) = good.frames();
        assert_eq!(s, approved);
        inspect(&good, mode, Case::Ordered);
        for case in [
            Case::MissingWait,
            Case::MissingProxy,
            Case::SwapOutputs,
            Case::EarlyUse,
        ] {
            let twin = submission(&spec, mode, case);
            let (contract, program, launch) = twin.frames();
            assert_eq!((contract, launch), (s, l));
            assert_ne!(program, p);
            inspect(&twin, mode, case);
        }
    }
}
