use super::{
    Word, accepted, barrier_guard, bind_ptx, budget, element_bytes, exact_reals, identity,
    ordered_product, panel, pending_projection, write_element,
};
use verikernel::{
    CmpOp, Def, Kernel, Launch, Pred, Reg64, RegF32, Result, SpecialReg, Submission, TargetArch,
    WgmmaAcc, build,
};
use verikernel_check::{
    CheckedKernel, Pending, Verdict, Work,
    advice::{Issue as HintIssue, Reason},
    scalar::{
        compare::Mismatch,
        outputs::Issue,
        replay::{
            Stop,
            retirement::{RegisterError, proxy::Error},
        },
    },
    verify,
};
use verikernel_format::{
    freeze_spec,
    hint::{Hints, Represents},
    lower_ptx, read_launch, read_program,
};
use verikernel_model::ir::{FlatPtxLine, KernelInst, KernelStmt};
use verikernel_model::launch::{CoreParamKind, DimExpr};
use verimath::{Frozen, Real, Storage, Tensor, Value, function};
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
    SameTrip,
    OppositeTrips,
    GuardedBarrier(u32),
}

// Every thread visits the same instruction exactly once. Changing the shift
// splits the CTA between trips zero and one, without changing the visit count.
fn guarded_visit<'k>(
    k: &mut Kernel<'k>,
    tid: Word<'k>,
    shift: u32,
    visit: impl FnOnce(&mut Kernel<'k>) -> Result<()>,
) -> Result<()> {
    let (iv, limit, trip) = (k.r()?, k.r()?, k.r()?);
    let iv = k.mov_u32(iv, 0)?;
    let limit = k.mov_u32(limit, 2)?;
    let trip = k.shr_u32(trip, tid, shift)?;
    k.while_lt_u32(iv, limit, 1, ([], []), |k, i, state| {
        let p = k.pred()?;
        let guard = k.setp_u32(p, CmpOp::Eq, i, trip)?;
        k.if_else(guard, visit, |_| Ok(()))?;
        Ok(state)
    })?;
    Ok(())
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
        let [top_lo, top_hi] = panel(k, Storage::F32, a, offset)?;
        let lower = k.add_u64_imm(a.reg(), a, 8 * 16 * 4)?;
        let [bottom_lo, bottom_hi] = panel(k, Storage::F32, lower, offset)?;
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
                let [lo, hi] = panel(k, Storage::F32, b, offset)?;
                let addr = k.mad_lo_u32(index, tid, 16, base)?;
                k.stmatrix_x4_b16(addr, [lo, hi, lo, hi], false)
            },
            |_| Ok(()),
        )?;
        let desc_b = descriptor(k, base)?;
        if case != Case::MissingProxy {
            k.fence_proxy_async_shared_cta()?;
        }
        if !matches!(case, Case::GuardedBarrier(_)) {
            k.bar_sync()?;
        }

        let first = k.mad_lo_u32(index, row, 8, pair)?;
        let offset = k.mul_wide_u32(bytes, first, 4)?;
        let out = k.add_u64(y.reg(), y, offset)?;
        let dst = WgmmaAcc::New([k.f32()?, k.f32()?, k.f32()?, k.f32()?]);
        if matches!(case, Case::SameTrip | Case::OppositeTrips) {
            let shift = if case == Case::OppositeTrips { 6 } else { 7 };
            guarded_visit(k, tid, shift, Kernel::wgmma_fence)?;
        } else {
            if let Case::GuardedBarrier(shift) = case {
                guarded_visit(k, tid, shift, Kernel::bar_sync)?;
            }
            k.wgmma_fence()?;
        }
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
        for (value, cell) in d.into_iter().zip([0, 1, 64, 65]) {
            k.hint(value).represents(op.math().y, [cell]);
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

fn check_observations(candidate: &Submission) -> (CheckedKernel<'_>, Work, Work) {
    let (plain, base) = accepted(candidate, false);
    let (guided, work) = accepted(candidate, true);
    let count = candidate.hints().observations.len();
    assert!(count > 0 && work.sparse_nodes > 0);
    assert_eq!(
        (work.issue, work.unresolved, work.discarded, work.reused),
        (None, None, None, count as u64)
    );
    assert_eq!(plain.emit(), guided.emit());
    assert_bound(&plain);
    (plain, base, work)
}

fn visits(w: Work) -> u64 {
    w.sparse_nodes + w.dense_nodes + w.expanded_nodes
}

fn checked_product(candidate: &Submission) -> CheckedKernel<'_> {
    let (kernel, base, work) = check_observations(candidate);
    assert!(visits(work) < visits(base), "{base:?} vs {work:?}");
    kernel
}

fn assert_bound(kernel: &CheckedKernel<'_>) {
    let (_, p, l) = kernel.frames();
    let bytes = kernel.emit();
    assert!(
        bind_ptx(&read_launch(l).unwrap(), &read_program(p).unwrap(), bytes)
            .unwrap()
            .is_some()
    );
}

fn check_alternative(candidate: &Submission, hints: Hints<'_>) -> Work {
    let (s, p, l) = candidate.frames();
    let report = verikernel_check::verify(s, p, l, Some(&hints));
    let Verdict::Pass(kernel) = report.verdict else {
        panic!("bad hint changed the verdict")
    };
    assert_eq!(kernel.frames(), (s, p, l));
    assert_bound(&kernel);
    report.work
}

fn expect_order(candidate: &Submission, reason: Error) {
    let failure = pending_projection(candidate);
    let Pending::Warp {
        stop: Stop::Ordering { pc, reason: actual },
        ..
    } = failure
    else {
        panic!("expected {reason:?}, got {failure:?}");
    };
    assert_eq!(actual, reason);
    let (_, p, l) = candidate.frames();
    let m = lower_ptx(&read_launch(l).unwrap(), &read_program(p).unwrap()).unwrap();
    let FlatPtxLine::Inst { inst } = &m.lines[pc] else {
        panic!("ordering stop at non-instruction {pc}")
    };
    assert!(
        match actual {
            Error::MissingProxy => matches!(
                inst,
                KernelInst::WgmmaMmaAsyncSsBf16 { .. } | KernelInst::WgmmaMmaAsyncRsBf16 { .. }
            ),
            Error::Register(RegisterError::MissingWait) =>
                matches!(inst, KernelInst::StGlobalF32 { .. }),
            Error::Pending => matches!(inst, KernelInst::BarSync),
            _ => false,
        },
        "wrong attribution: {pc} {inst:?}"
    );
}

fn expect_wrong_value(candidate: &Submission, index: u32) {
    let failure = pending_projection(candidate);
    assert!(
        matches!(failure, Pending::Output(Issue::Mismatch {
        cell, mismatch: Mismatch::IdealMismatch,
    }) if cell.buffer == 2 && cell.index == index),
        "{failure:?}"
    );
}

// The two groups of four warps agree internally even on opposite trips.
// There is no WGMMA or shared transfer here to force a group-level check.
fn cta_copy(target: TargetArch, shift: u32) -> Submission {
    let t = Tensor::f32([256]);
    let spec = identity::freeze(identity::Tensors { x: t, y: t }, exact_reals()).unwrap();
    let launch = Launch {
        entry: "cta_copy",
        target,
        grid: [1; 3],
        block: [256, 1, 1],
    };
    build(&spec, launch, |k, op| {
        let (x, y, off) = (k.rd()?, k.rd()?, k.rd()?);
        let (tid, f) = (k.r()?, k.f32()?);
        let x = k.ld_param_u64(x, op.ports().x)?;
        let y = k.ld_param_u64(y, op.ports().y)?;
        let tid = k.read_special(tid, SpecialReg::TidX)?;
        let off = k.mul_wide_u32(off, tid, 4)?;
        let src = k.add_u64(x.reg(), x, off)?;
        let dst = k.add_u64(y.reg(), y, off)?;
        let word = k.ld_global_f32(f, src)?;
        k.hint(word).represents(op.math().y, [0]);
        guarded_visit(k, tid, shift, Kernel::bar_sync)?;
        k.st_global_f32(dst, word)
    })
    .unwrap()
}

fn barrier_decisions(spec: &Frozen<product64::Definition>) {
    let mut unexpected = Vec::new();
    let mut compare = |same: Submission, split: Submission, mode: Option<Mode>| {
        let (s, p, l) = split.frames();
        assert_eq!((s, l), (same.frames().0, same.frames().2));
        assert_ne!(p, same.frames().1);
        if mode.is_some() {
            checked_product(&same);
        } else {
            // An identity has no shared subexpression to eliminate. Projecting
            // one coordinate replaces a dense visit, not an entire contraction.
            let (_, base, work) = check_observations(&same);
            assert!(work.dense_nodes < base.dense_nodes && visits(work) <= visits(base));
        }

        let guard = barrier_guard(&split);
        let hints = split.hints();
        for h in [None, Some(&hints)] {
            match verify(s, p, l, h).verdict {
                Verdict::Inconclusive(reason) => assert!(
                    matches!(reason, Pending::Warp { stop: Stop::Control { pc }, .. } if pc == guard),
                    "expected divergent barrier guard at {guard}, got {reason:?}"
                ),
                Verdict::Pass(_) => {
                    let target = read_launch(l).unwrap().target_arch;
                    unexpected.push((target, mode, guard, h.is_some()));
                }
                Verdict::Fail(v) => panic!("unexpected violation: {v:?}"),
                Verdict::Invalid(e) => panic!("invalid: {e:?}"),
            }
        }
    };
    for mode in [Mode::Ss, Mode::Rs] {
        let publish = |shift| {
            let case = Case::GuardedBarrier(shift);
            let candidate = submission(spec, mode, case);
            inspect(&candidate, mode, case);
            candidate
        };
        compare(publish(7), publish(6), Some(mode));
    }
    for target in [TargetArch::Sm90, TargetArch::Sm120] {
        compare(cta_copy(target, 8), cta_copy(target, 7), None);
    }
    assert!(
        unexpected.is_empty(),
        "accepted split CTA barriers (target, mode, guard PC, guided): {unexpected:?}"
    );
}

pub(super) fn decisions() {
    let spec = spec();
    let approved = freeze_spec(spec.data()).unwrap();
    barrier_decisions(&spec);
    for mode in [Mode::Ss, Mode::Rs] {
        let good = submission(&spec, mode, Case::Ordered);
        let (s, p, l) = good.frames();
        assert_eq!(s, approved);
        inspect(&good, mode, Case::Ordered);
        checked_product(&good);
        let mut hints = good.hints();
        let mut rows: [Represents; 4] = hints.observations.try_into().unwrap();
        rows[0].result.id = 0; // An input panel register, not a destination.
        rows[1].index = 0; // d[1] does not represent d[0]'s coordinate.
        hints.observations = &rows;
        let work = check_alternative(&good, hints);
        assert_eq!(
            work.issue,
            Some(HintIssue::Row {
                index: 0,
                reason: Reason::WrongPosition
            })
        );
        assert_eq!((work.unresolved, work.reused), (Some(rows[1]), 2));
        for case in [
            Case::MissingWait,
            Case::MissingProxy,
            Case::SwapOutputs,
            Case::EarlyUse,
            Case::SameTrip,
            Case::OppositeTrips,
        ] {
            let twin = submission(&spec, mode, case);
            let (contract, program, launch) = twin.frames();
            assert_eq!((contract, launch), (s, l));
            assert_ne!(program, p);
            inspect(&twin, mode, case);
            match case {
                Case::MissingProxy => expect_order(&twin, Error::MissingProxy),
                Case::MissingWait | Case::EarlyUse => {
                    expect_order(&twin, Error::Register(RegisterError::MissingWait))
                }
                Case::SwapOutputs => expect_wrong_value(&twin, 64),
                Case::SameTrip => {
                    checked_product(&twin);
                }
                Case::OppositeTrips => {
                    let failure = pending_projection(&twin);
                    let Pending::Warp {
                        stop: Stop::Control { pc },
                        ..
                    } = failure
                    else {
                        panic!("expected divergent guard, got {failure:?}")
                    };
                    let m = lower_ptx(&read_launch(l).unwrap(), &read_program(program).unwrap())
                        .unwrap();
                    assert!(matches!(m.lines[pc], FlatPtxLine::BranchIf { .. }));
                    assert!(matches!(
                        m.lines[pc + 1],
                        FlatPtxLine::Inst {
                            inst: KernelInst::WgmmaFence
                        }
                    ));
                }
                Case::Ordered | Case::GuardedBarrier(_) => unreachable!(),
            }
        }
    }
    for storage in [Storage::F32, Storage::Bf16] {
        ring_decisions(storage);
    }
}

#[function(outputs(y))]
pub(super) fn product96(a: Value<Real, 1>, b: Value<Real, 1>) -> Value<Real, 1> {
    ordered_product(a, b, 64, 96)
}

pub(super) fn ring_spec(storage: Storage) -> Frozen<product96::Definition> {
    let r = CoreValueRange {
        lo: CoreDy { m: -1, e: -3 },
        hi: CoreDy { m: 1, e: -3 },
    };
    product96::freeze(
        product96::Tensors {
            a: Tensor::new(storage, [64 * 96]).range(r),
            b: Tensor::new(storage, [8 * 96]).range(r),
            y: Tensor::new(storage, [64 * 8]),
        },
        budget(-5),
    )
    .unwrap()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum RingCase {
    Ordered,
    MissingReuseProxy,
    MissingReuseWait,
    OmitLastPair,
    RepeatPanel4,
    WaitBeforeB,
    WaitBeforeBMissingReuseWait,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Wait {
    None,
    BeforeB,
    AfterProxy,
}

type Acc<'k> = [Def<'k, RegF32>; 4];

#[derive(Clone, Copy)]
struct Slot<'k> {
    store_a: Word<'k>,
    store_b: Word<'k>,
    desc_a: Def<'k, Reg64>,
    desc_b: Def<'k, Reg64>,
}

impl<'k> Slot<'k> {
    fn new(k: &mut Kernel<'k>, tid: Word<'k>, lane: Word<'k>) -> Result<Self> {
        // Each warp supplies four 8x8 BF16 matrices in provider order.
        // Only the first warp stores B, with two unused matrices as in SS.
        let mut region = |warps: u32, provider| -> Result<_> {
            let tile = k.shared_b8(warps * 32 * 16)?;
            let (base, addr) = (k.r()?, k.r()?);
            let base = k.smem_base(base, tile)?;
            let addr = k.mad_lo_u32(addr, provider, 16, base)?;
            Ok((addr, descriptor(k, base)?))
        };
        let (store_a, desc_a) = region(4, tid)?;
        let (store_b, desc_b) = region(1, lane)?;
        Ok(Self {
            store_a,
            store_b,
            desc_a,
            desc_b,
        })
    }

    fn issue(self, k: &mut Kernel<'k>, d: Acc<'k>, fence: bool) -> Result<Acc<'k>> {
        // Fence at the common issue site after reconvergence, rather than
        // leaving ptxas to inject warpgroup.arrive across the producer branch.
        if fence {
            k.wgmma_fence()?;
        }
        let d = k.wgmma_mma_async_ss_bf16(
            WgmmaAcc::InPlace(d),
            self.desc_a,
            self.desc_b,
            false,
            false,
        )?;
        k.wgmma_commit_group()?;
        Ok(d)
    }
}

struct Inputs<'k> {
    storage: Storage,
    top: Def<'k, Reg64>,
    bottom: Def<'k, Reg64>,
    b: Def<'k, Reg64>,
    producer: Def<'k, Pred>,
}

impl<'k> Inputs<'k> {
    fn publish(
        &self,
        k: &mut Kernel<'k>,
        slot: Slot<'k>,
        start: Word<'k>,
        wait: Wait,
        proxy: bool,
    ) -> Result<()> {
        let delta = k.rd()?;
        let delta = k.mul_wide_u32(delta, start, element_bytes(self.storage))?;
        let [top_lo, top_hi] = panel(k, self.storage, self.top, delta)?;
        let [bottom_lo, bottom_hi] = panel(k, self.storage, self.bottom, delta)?;
        k.stmatrix_x4_b16(slot.store_a, [top_lo, top_hi, bottom_lo, bottom_hi], false)?;
        // All four warps load, pack and store A. In the split schedule,
        // retire the previous slot before branching to B's sole producer.
        if wait == Wait::BeforeB {
            k.wgmma_wait_group(0)?;
        }
        k.if_else(
            self.producer,
            |k| {
                let [lo, hi] = panel(k, self.storage, self.b, delta)?;
                k.stmatrix_x4_b16(slot.store_b, [lo, hi, lo, hi], false)
            },
            |_| Ok(()),
        )?;
        if proxy {
            k.fence_proxy_async_shared_cta()?;
        }
        if wait == Wait::AfterProxy {
            k.wgmma_wait_group(0)?;
        }
        k.bar_sync()
    }
}

pub(super) fn ring_submission(spec: &Frozen<product96::Definition>, case: RingCase) -> Submission {
    build_ring(spec, case, true)
}

fn build_ring(spec: &Frozen<product96::Definition>, case: RingCase, suggest: bool) -> Submission {
    let launch = Launch {
        entry: "product96",
        target: TargetArch::Sm90a,
        grid: [1; 3],
        block: [128, 1, 1],
    };
    build(spec, launch, |k, op| {
        let storage = op.ports().a.storage();
        assert_eq!(op.ports().b.storage(), storage);
        assert_eq!(op.ports().y.storage(), storage);
        let width = element_bytes(storage);
        let (a, b, y) = (k.rd()?, k.rd()?, k.rd()?);
        let a = k.ld_param_u64(a, op.ports().a)?;
        let b = k.ld_param_u64(b, op.ports().b)?;
        let y = k.ld_param_u64(y, op.ports().y)?;

        let (tid, lane, quad, row, pair) = (k.r()?, k.r()?, k.r()?, k.r()?, k.r()?);
        let tid = k.read_special(tid, SpecialReg::TidX)?;
        let lane = k.read_special(lane, SpecialReg::LaneId)?;
        let quad = k.shr_u32(quad, lane, 2)?;
        let warp = k.shr_u32(row, tid, 5)?;
        let row = k.mad_lo_u32(row, warp, 16, quad)?;
        let local = k.and_b32(pair, lane, 3)?;
        let pair = k.shl_b32(pair, local, 1)?;
        let even = Slot::new(k, tid, lane)?;
        let odd = Slot::new(k, tid, lane)?;

        // Hoist the lane's row and pair offsets. Only the K displacement
        // changes when the same two descriptors acquire a new generation.
        let (index, bytes, lower, pred) = (k.r()?, k.rd()?, k.rd()?, k.pred()?);
        let first = k.mad_lo_u32(index, row, 96, pair)?;
        let offset = k.mul_wide_u32(bytes, first, width)?;
        let top = k.add_u64(a.reg(), a, offset)?;
        let bottom = k.add_u64_imm(lower, top, 8 * 96 * u64::from(width))?;
        let first = k.mad_lo_u32(index, quad, 96, pair)?;
        let offset = k.mul_wide_u32(bytes, first, width)?;
        let b = k.add_u64(b.reg(), b, offset)?;
        let producer = k.setp_u32(pred, CmpOp::Lt, tid, 32)?;
        let inputs = Inputs {
            storage,
            top,
            bottom,
            b,
            producer,
        };

        let (iv, limit) = (k.r()?, k.r()?);
        let iv = k.mov_u32(iv, 0)?;
        let limit = k.mov_u32(
            limit,
            if case == RingCase::OmitLastPair {
                32
            } else {
                64
            },
        )?;
        inputs.publish(k, even, iv, Wait::None, true)?;
        let dst = [k.f32()?, k.f32()?, k.f32()?, k.f32()?];
        let [p, q, r, s] = dst.map(|reg| k.mov_f32(reg, 0));
        let split = matches!(
            case,
            RingCase::WaitBeforeB | RingCase::WaitBeforeBMissingReuseWait
        );
        let wait = if split {
            Wait::BeforeB
        } else {
            k.wgmma_fence()?;
            Wait::AfterProxy
        };
        // At the head, even holds panel i/16 and D covers [0, i).
        // Fill at least A in the other slot while the group is outstanding.
        let (exit, ([], d)) =
            k.while_lt_u32(iv, limit, 32, ([], [p?, q?, r?, s?]), |k, i, ([], d)| {
                let next = k.r()?;
                let d = even.issue(k, d, split)?;
                let odd_start = k.add_u32(next, i, 16)?;
                let odd_wait = match case {
                    RingCase::MissingReuseWait | RingCase::WaitBeforeBMissingReuseWait => {
                        Wait::None
                    }
                    _ => wait,
                };
                inputs.publish(k, odd, odd_start, odd_wait, true)?;

                let d = odd.issue(k, d, split)?;
                let even_start = k.add_u32(next, i, 32)?;
                inputs.publish(
                    k,
                    even,
                    even_start,
                    wait,
                    case != RingCase::MissingReuseProxy,
                )?;
                Ok(([], d))
            })?;

        // Exit at K=64 with panel 4 ready. Refill odd one last time.
        let d = even.issue(k, d, split)?;
        let step = if case == RingCase::RepeatPanel4 {
            0
        } else {
            16
        };
        let last = k.add_u32(index, exit, step)?;
        inputs.publish(k, odd, last, wait, true)?;
        let d = odd.issue(k, d, split)?;
        k.wgmma_wait_group(0)?;
        if suggest {
            k.hint(d[0]).represents(op.math().y, [0]);
        }

        let first = k.mad_lo_u32(index, row, 8, pair)?;
        let offset = k.mul_wide_u32(bytes, first, width)?;
        let out = k.add_u64(y.reg(), y, offset)?;
        write_element(k, storage, out, d[0])?;
        for (cell, value) in [(1, d[1]), (64, d[2]), (65, d[3])] {
            let addr = k.add_u64_imm(bytes, out, u64::from(width) * cell)?;
            write_element(k, storage, addr, value)?;
        }
        Ok(())
    })
    .unwrap()
}

// Inspect the counted backedge and the static prologue, pair and drain in
// the submitted program. These checks do not establish a checker verdict.
fn inspect_ring(candidate: &Submission, case: RingCase, storage: Storage) {
    use KernelInst::*;
    use verikernel_model::ir::{KernelStmt, U32Operand};

    let (_, p, l) = candidate.frames();
    let launch = read_launch(l).unwrap();
    assert_eq!(launch.target_arch, TargetArch::Sm90a);
    assert_eq!(launch.grid, [DimExpr::Const { val: 1 }; 3]);
    assert_eq!(launch.block, [128, 1, 1]);
    assert_eq!(launch.static_smem_bytes, 2 * (2048 + 512));
    let p = read_program(p).unwrap();
    let words = p.reg_p_count + p.reg_h_count + p.reg_r_count + 2 * p.reg_rd_count + p.reg_f_count;
    assert!(words <= 255, "{case:?}: {words} virtual register words");
    let (iv, d) = p
        .body
        .iter()
        .find_map(|stmt| match stmt {
            KernelStmt::WhileLtU32 {
                iv,
                step: 32,
                loop_state_f32,
                ..
            } => Some((*iv, loop_state_f32)),
            _ => None,
        })
        .unwrap();
    assert_eq!(d.len(), 4);
    let module = lower_ptx(&launch, &p).unwrap();
    let mut ops = module.lines.iter().filter_map(|line| match line {
        FlatPtxLine::Inst { inst } => match inst {
            StMatrixX4B16 { .. }
            | FenceProxyAsyncSharedCta
            | BarSync
            | WgmmaFence
            | WgmmaMmaAsyncSsBf16 { .. }
            | WgmmaCommitGroup
            | WgmmaWaitGroup { .. }
            | StGlobalF32 { .. }
            | StGlobalF32AsBf16 { .. } => Some(inst),
            _ => None,
        },
        _ => None,
    });
    let split = matches!(
        case,
        RingCase::WaitBeforeB | RingCase::WaitBeforeBMissingReuseWait
    );
    if case == RingCase::WaitBeforeB {
        let mut pending = false;
        for line in &module.lines {
            match line {
                FlatPtxLine::Inst {
                    inst: WgmmaCommitGroup,
                } => pending = true,
                FlatPtxLine::Inst {
                    inst: WgmmaWaitGroup { max_pending: 0 },
                } => pending = false,
                FlatPtxLine::BranchIf { .. } => assert!(!pending, "branch with outstanding group"),
                _ => {}
            }
        }
    }
    let mut slots = [None; 2];
    for stage in 0..4 {
        let provider = |op: Option<&KernelInst>| match op {
            Some(StMatrixX4B16 {
                addr_r,
                trans: false,
                ..
            }) => *addr_r,
            other => panic!("{case:?}: expected provider at stage {stage}, got {other:?}"),
        };
        let wait = stage != 0
            && !(stage == 1
                && matches!(
                    case,
                    RingCase::MissingReuseWait | RingCase::WaitBeforeBMissingReuseWait
                ));
        let a = provider(ops.next());
        if wait && split {
            assert_eq!(ops.next(), Some(&WgmmaWaitGroup { max_pending: 0 }));
        }
        let stores = (a, provider(ops.next()));
        if !(stage == 2 && case == RingCase::MissingReuseProxy) {
            assert_eq!(ops.next(), Some(&FenceProxyAsyncSharedCta));
        }
        if wait && !split {
            assert_eq!(ops.next(), Some(&WgmmaWaitGroup { max_pending: 0 }));
        }
        assert_eq!(ops.next(), Some(&BarSync));
        if stage == 0 || split {
            assert_eq!(ops.next(), Some(&WgmmaFence));
        }
        let desc = match ops.next() {
            Some(WgmmaMmaAsyncSsBf16 {
                d_regs,
                desc_a,
                desc_b,
                n_dim: 8,
                scale_d: true,
                trans_a: false,
                trans_b: false,
            }) if d_regs.as_slice() == d.as_slice() => (*desc_a, *desc_b),
            other => panic!("{case:?}: unexpected issue at stage {stage}: {other:?}"),
        };
        assert_eq!(ops.next(), Some(&WgmmaCommitGroup));
        let slot = (stores, desc);
        assert_eq!(*slots[stage % 2].get_or_insert(slot), slot);
    }
    let [((a, b), (da, db)), ((c, e), (dc, de))] = slots.map(Option::unwrap);
    assert_ne!(a, c);
    assert_ne!(b, e);
    assert_ne!(da, dc);
    assert_ne!(db, de);
    assert_eq!(ops.next(), Some(&WgmmaWaitGroup { max_pending: 0 }));
    for reg in d {
        match (storage, ops.next()) {
            (Storage::F32, Some(StGlobalF32 { val_f, .. }))
            | (Storage::Bf16, Some(StGlobalF32AsBf16 { val_f, .. })) => assert_eq!(val_f, reg),
            other => panic!("{case:?}: expected an ordered {storage:?} output, got {other:?}"),
        }
    }
    assert_eq!(ops.next(), None);

    // The final producer adds its displacement to the actual exit IV.
    let delta = p.body.iter().find_map(|stmt| match stmt {
        KernelStmt::Inst {
            inst:
                AddU32 {
                    lhs_r,
                    rhs_u32: U32Operand::Imm { val },
                    ..
                },
            ..
        } if *lhs_r == iv => Some(*val),
        _ => None,
    });
    let expected = match case {
        RingCase::RepeatPanel4 => 0,
        _ => 16,
    };
    assert_eq!(delta, Some(expected));
}

fn ring_decisions(storage: Storage) {
    let spec = ring_spec(storage);
    let good = ring_submission(&spec, RingCase::Ordered);
    let (s, p, l) = good.frames();
    assert_eq!(s, freeze_spec(spec.data()).unwrap());
    inspect_ring(&good, RingCase::Ordered, storage);
    super::save_panel("wgmma", storage, &checked_product(&good));

    let split = ring_submission(&spec, RingCase::WaitBeforeB);
    let (contract, program, launch) = split.frames();
    assert_eq!((contract, launch), (s, l));
    assert_ne!(program, p);
    inspect_ring(&split, RingCase::WaitBeforeB, storage);
    let plain = build_ring(&spec, RingCase::WaitBeforeB, false);
    assert!(plain.hints().observations.is_empty());
    assert_eq!(plain.frames(), split.frames());
    super::save_panel("wgmma-split", storage, &checked_product(&split));

    let missing = ring_submission(&spec, RingCase::WaitBeforeBMissingReuseWait);
    assert_eq!((missing.frames().0, missing.frames().2), (s, l));
    assert_ne!(missing.frames().1, program);
    inspect_ring(&missing, RingCase::WaitBeforeBMissingReuseWait, storage);
    expect_order(&missing, Error::Pending);

    // The two drain issues reuse D. The earlier definition covers only
    // [0, 80), even though the same register holds the full sum at exit.
    let mut hints = good.hints();
    let mut early = hints.observations[0];
    early.statement = read_program(p)
        .unwrap()
        .body
        .iter()
        .position(|stmt| {
            matches!(
                stmt,
                KernelStmt::Inst {
                    inst: KernelInst::WgmmaMmaAsyncSsBf16 { .. },
                    ..
                }
            )
        })
        .unwrap() as u32;
    assert!(early.statement < hints.observations[0].statement);
    hints.observations = std::slice::from_ref(&early);
    let work = check_alternative(&good, hints);
    assert_eq!(
        (work.issue, work.unresolved, work.reused),
        (None, Some(early), 0)
    );
    for case in [
        RingCase::MissingReuseProxy,
        RingCase::MissingReuseWait,
        RingCase::OmitLastPair,
        RingCase::RepeatPanel4,
    ] {
        let twin = ring_submission(&spec, case);
        let (contract, program, launch) = twin.frames();
        assert_eq!((contract, launch), (s, l), "{case:?}");
        assert_ne!(program, p, "{case:?}");
        inspect_ring(&twin, case, storage);
        match case {
            RingCase::MissingReuseProxy => expect_order(&twin, Error::MissingProxy),
            RingCase::MissingReuseWait => expect_order(&twin, Error::Pending),
            RingCase::OmitLastPair => expect_wrong_value(&twin, 0),
            RingCase::RepeatPanel4 => {
                // [0,80) + [64,80) cannot be one uniform paired run.
                // All the shared reads are legal; fail at the last dot.
                let m = lower_ptx(
                    &read_launch(launch).unwrap(),
                    &read_program(program).unwrap(),
                )
                .unwrap();
                let last = m
                    .lines
                    .iter()
                    .rposition(|line| {
                        matches!(
                            line,
                            FlatPtxLine::Inst {
                                inst: KernelInst::WgmmaMmaAsyncSsBf16 { .. }
                            }
                        )
                    })
                    .unwrap();
                let pending = pending_projection(&twin);
                assert!(
                    matches!(pending, Pending::Warp { first_thread: 0, stop: Stop::Float { pc } } if pc == last),
                    "{pending:?}, expected arithmetic stop at {last}"
                );
            }
            RingCase::Ordered | RingCase::WaitBeforeB | RingCase::WaitBeforeBMissingReuseWait => {
                unreachable!()
            }
        }
    }
}
