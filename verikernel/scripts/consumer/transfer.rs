//! Offline assembly controls only. None of these bytes authorizes execution.
use super::{budget, panel, product};
use verikernel::{CmpOp, Launch, SpecialReg, Submission, SwizzleKind, TargetArch, build};
use verikernel_check::{Verdict, verify};
use verikernel_format::{emit::lower_and_encode_ptx, read_launch, read_program};
use verimath::{Frozen, Storage, Tensor};
use verimath_model::{CoreDy, CoreValueRange};

#[derive(Clone, Copy, PartialEq)]
enum Schedule {
    Product,
    NoWait,
    WrongBytes,
}

fn submit(
    spec: &Frozen<product::Definition>,
    target: TargetArch,
    schedule: Schedule,
) -> Submission {
    let launch = Launch {
        entry: "transfer_product",
        target,
        grid: [1; 3],
        block: [32, 1, 1],
    };
    build(spec, launch, |k, op| {
        let map = k.tensor_map(op.ports().a, [256], [1], SwizzleKind::Linear, false)?;
        let desc = k.rd()?;
        let desc = k.ld_param_tensor_map(desc, map)?;
        // Static symbols guarantee 16-byte alignment. Leave room to round
        // the physical destination up to 128 even if the linker moves it.
        let tile = k.shared_b8(512 + 112)?;
        let ready = k.shared_b8(8)?;
        let (base, barrier, coord, lane) = (k.r()?, k.r()?, k.r()?, k.r()?);
        let raw = k.smem_base(base, tile)?;
        let bias = k.add_u32(base, raw, 127)?;
        let tile = k.and_b32(base, bias, !127u32)?;
        let ready = k.smem_base(barrier, ready)?;
        let origin = k.mov_u32(coord, 0)?;
        let lane = k.read_special(lane, SpecialReg::LaneId)?;
        let pred = k.pred()?;
        let leader = k.setp_u32(pred, CmpOp::Eq, lane, 0)?;
        k.if_else(leader, |k| k.mbarrier_init(ready, 1), |_| Ok(()))?;
        k.fence_proxy_async_shared_cta()?;
        k.bar_sync()?;
        k.if_else(
            leader,
            |k| {
                k.tma_load_g2s(tile, desc, [origin], ready)?;
                let bytes = if schedule == Schedule::WrongBytes {
                    528
                } else {
                    512
                };
                k.mbarrier_arrive_expect_tx(ready, bytes)
            },
            |_| Ok(()),
        )?;
        if schedule != Schedule::NoWait {
            let done = k.pred()?;
            k.mbarrier_wait_parity(done, ready, 0)?;
        }
        k.bar_sync()?;

        // Each octet supplies eight row addresses: top left, bottom left,
        // top right, bottom right. Row stride is 32 bytes, half-row is 16.
        let (row, half) = (k.r()?, k.r()?);
        let r = k.and_b32(row, lane, 15)?;
        let start = k.mad_lo_u32(row, r, 32, tile)?;
        let col_bytes = k.and_b32(half, lane, 16)?;
        let addr = k.add_u32(row, start, col_bytes)?;
        let words = [k.r()?, k.r()?, k.r()?, k.r()?];
        let a = k.ldmatrix_x4_b16(words, addr, false)?;

        let (group, pair, index) = (k.r()?, k.r()?, k.r()?);
        let group = k.shr_u32(group, lane, 2)?;
        let local = k.and_b32(pair, lane, 3)?;
        let pair = k.shl_b32(pair, local, 1)?;
        let (ptr, offset) = (k.rd()?, k.rd()?);
        let b = k.ld_param_u64(ptr, op.ports().b)?;
        let first = k.mad_lo_u32(index, group, 16, pair)?;
        let bytes = k.mul_wide_u32(offset, first, 2)?;
        let b = panel(k, Storage::Bf16, b, bytes)?;
        let dst = [k.f32()?, k.f32()?, k.f32()?, k.f32()?];
        let zero = k.mov_f32(dst[0], 0)?;
        let d = k.mma_sync_bf16_m16n8k16(dst, a, b, [zero; 4])?;

        let y = k.ld_param_u64(ptr, op.ports().y)?;
        let first = k.mad_lo_u32(index, group, 8, pair)?;
        let bytes = k.mul_wide_u32(offset, first, 4)?;
        let y = k.add_u64(ptr, y, bytes)?;
        for (value, cell) in d.into_iter().zip([0, 1, 64, 65]) {
            let out = k.add_u64_imm(offset, y, 4 * cell)?;
            k.st_global_f32(out, value)?;
        }
        Ok(())
    })
    .unwrap()
}

fn save_control(candidate: &Submission, case: &str, arch: &str) {
    let (_, p, l) = candidate.frames();
    let (_, bytes) =
        lower_and_encode_ptx(&read_launch(l).unwrap(), &read_program(p).unwrap()).unwrap();
    std::fs::write(format!("unverified-transfer/{case}.{arch}.ptx"), bytes).unwrap();
}

pub(super) fn assemble_controls() {
    let r = CoreValueRange {
        lo: CoreDy { m: -1, e: -3 },
        hi: CoreDy { m: 1, e: -3 },
    };
    let spec = product::freeze(
        product::Tensors {
            a: Tensor::new(Storage::Bf16, [256]).range(r),
            b: Tensor::new(Storage::Bf16, [128]).range(r),
            y: Tensor::f32([128]),
        },
        budget(-8),
    )
    .unwrap();
    for (target, arch) in [
        (TargetArch::Sm90, "sm_90"),
        (TargetArch::Sm90a, "sm_90a"),
        (TargetArch::Sm120, "sm_120"),
        (TargetArch::Sm120a, "sm_120a"),
    ] {
        let candidate = submit(&spec, target, Schedule::Product);
        let (s, p, l) = candidate.frames();
        save_control(&candidate, "product", arch);
        for (schedule, case) in [
            (Schedule::NoWait, "no-wait"),
            (Schedule::WrongBytes, "wrong-bytes"),
        ] {
            let twin = submit(&spec, target, schedule);
            let (spec, program, launch) = twin.frames();
            assert_eq!((spec, launch), (s, l));
            assert_ne!(program, p);
            for hints in [None, Some(&twin.hints())] {
                assert!(
                    matches!(
                        verify(spec, program, launch, hints).verdict,
                        Verdict::Inconclusive(_) | Verdict::Fail(_)
                    ),
                    "{arch}: {case}"
                );
            }
            save_control(&twin, case, arch);
        }
    }
}
