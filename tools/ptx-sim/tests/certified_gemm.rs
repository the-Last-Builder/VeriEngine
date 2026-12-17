#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]
#![cfg(test)]

//! BF16 GEMM acceptance at the public certification and emission boundary.
//! The owner supplies the mathematical contract, not a reference instruction stream.

mod sota_dsl;

use sota_dsl::acceptance::{Corpus, assemble_without_spills, certify, corpus};
use sota_dsl::mutations::{edit, skip_tiles};
use sota_dsl::{advance_ring_slot, init_ring_mbarriers, offset};
use std::collections::{BTreeMap, BTreeSet};
use verikernel_certified::{
    CoreLaunch, CoreOpSpec, KernelProgram, KernelWitness, RejectCode, RejectVerdict,
    check_and_emit_certified_ptx,
};
use verikernel_dsl::{
    ExternSmemArena, KernelBuilder, Mbarrier, MmaAcc, Reg32, RegF32, SmemAlign, SmemRegion,
    SwizzleLayout,
};
use verikernel_sim::hw_numerics::{bf16_to_f32, f32_to_bf16_rn};
use verikernel_sim::ptx::parse_ptx;
use verikernel_sim::sim::{SimConfig, simulate_grid_with_spec};
use verikernel_sim::spec::{
    ConcreteInputs, ErrorTolerance, LaunchBinding, OpSpec, ParamSpec, ToleranceScale,
    check_output_tolerance, eval_op_spec_with_magnitude,
};
use verikernel_synth::{
    ptx_bridge::lift_ptx_to_core_program,
    synth::synthesize_witness,
    wire::{VkirProgramJson, lower_launch_and_vkir_to_core, parse_vkir_json},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Schedule {
    Baseline,
    ColumnMajor,
    LatePrefetch,
    PipelinedPacking,
    ReversePacking,
    Serpentine,
    Wgmma,
    ScheduledGemm,
    TwoSlotWgmma,
}

const FORWARD: [u32; 4] = [0, 1, 2, 3];

struct Gemm {
    schedule: Schedule,
    spec: OpSpec,
    launch: LaunchBinding,
    ir: VkirProgramJson,
    ptx: String,
    corpus_ptx: &'static str,
}

impl Gemm {
    fn lower(&self) -> (CoreOpSpec, CoreLaunch, KernelProgram) {
        let (spec, launch, program, _) =
            lower_launch_and_vkir_to_core(&self.spec, &self.launch, &self.ir)
                .expect("lower GEMM declarations and structured program");
        (spec, launch, program)
    }

    fn certify_both(&self) -> Vec<u8> {
        let schedule = self.schedule;
        let (spec, launch, direct) = self.lower();
        let lifted = lift_ptx_to_core_program(&self.ptx, &launch).expect("lift scheduled PTX");
        assert_eq!(direct, lifted, "{schedule:?}: DSL and PTX disagree");
        let emitted = certify(spec, launch, direct);
        let (spec, launch, _) = self.lower();
        assert_eq!(emitted, certify(spec, launch, lifted), "{schedule:?}");
        emitted
    }
}

struct Cta {
    lane: Reg32,
    wg: Reg32,
    warp_in_group: Reg32,
    a: Reg32,
    b: Reg32,
    full: Reg32,
    empty: Reg32,
    slots: u32,
    k_dim: Reg32,
}

impl Cta {
    // One producer waits for an empty slot; the two consumer groups collectively
    // retire it only after their last read. Both roles toggle parity on wrap.
    fn for_each_k(
        &self,
        kb: &mut KernelBuilder,
        producer: bool,
        issue: impl FnOnce(&mut KernelBuilder, Reg32, Reg32, &Mbarrier),
    ) {
        let k = kb.const_u32(0);
        let slot = kb.const_u32(0);
        let parity = kb.const_u32(u32::from(producer));
        kb.while_lt_u32_step(k, self.k_dim, 64, |kb, k| {
            let off = kb.shl_b32_imm(slot, 3);
            let full = Mbarrier::from_addr(kb.add_u32(self.full, off));
            let empty = Mbarrier::from_addr(kb.add_u32(self.empty, off));
            let wait = if producer { &empty } else { &full };
            wait.wait_parity_reg(kb, parity);
            issue(kb, k, slot, &full);
            if !producer {
                empty.arrive_cta(kb);
            }
            advance_ring_slot(kb, slot, parity, self.slots);
        });
    }
}

// Each strip stores two adjacent m16n8 accumulator tuples. Packing order can
// change independently of the order of the four source registers at stmatrix.
fn store_strips(
    kb: &mut KernelBuilder,
    schedule: Schedule,
    base: Reg32,
    swizzle: Reg32,
    values: &[RegF32; 32],
) {
    let mut pending = None;
    for strip in 0..4 {
        let reverse = schedule == Schedule::ReversePacking
            || (schedule == Schedule::Serpentine && strip % 2 == 1);
        let mut packed = [base; 4];
        for issue in 0..4 {
            let pair = if reverse { 3 - issue } else { issue };
            let lo = strip * 8 + 2 * pair;
            packed[pair] = kb.cvt_rn_bf16x2_f32(values[lo + 1], values[lo]);
        }
        if let Some((addr, regs)) = pending.take() {
            kb.stmatrix_x4_b16(addr, regs, false);
        }
        let unswizzled = offset(kb, base, strip as u32 * 32);
        let addr = kb.xor_b32(unswizzled, swizzle);
        if schedule == Schedule::PipelinedPacking && strip < 3 {
            pending = Some((addr, packed));
        } else {
            kb.stmatrix_x4_b16(addr, packed, false);
        }
    }
}

fn mma_subtile(
    kb: &mut KernelBuilder,
    schedule: Schedule,
    sub: u32,
    a: (Reg32, Reg32),
    b: (Reg32, Reg32),
    acc: &mut [MmaAcc; 32],
) {
    let load = |kb: &mut KernelBuilder, (base, swizzle), row: usize| {
        let ptr = offset(kb, base, row as u32 * 2048 + sub * 32);
        let addr = kb.xor_b32(ptr, swizzle);
        kb.ldmatrix_x4_b16(addr)
    };
    let lhs: [_; 4] = std::array::from_fn(|row| load(kb, a, row));
    let mut rhs = load(kb, b, 0);
    let column_first = matches!(schedule, Schedule::ColumnMajor | Schedule::Serpentine);
    let prefetch = if matches!(schedule, Schedule::LatePrefetch | Schedule::Serpentine) {
        4
    } else {
        0
    };
    for pair in 0..4 {
        let mut next = None;
        for issue in 0..8 {
            if issue == prefetch && pair < 3 {
                next = Some(load(kb, b, pair + 1));
            }
            let (row, col) = if column_first {
                (issue % 4, issue / 4)
            } else {
                (issue / 2, issue % 2)
            };
            let frag = [rhs[2 * col], rhs[2 * col + 1]];
            acc[row * 8 + pair * 2 + col].mma_bf16(kb, lhs[row], frag);
        }
        if let Some(next) = next {
            rhs = next;
        }
    }
}

fn blackwell(
    kb: &mut KernelBuilder,
    cta: &Cta,
    schedule: Schedule,
    subtiles: [u32; 4],
    producer: impl FnOnce(&mut KernelBuilder),
) {
    let group = kb.shr_u32_imm(cta.wg, 1);
    let half = kb.shr_u32_imm(cta.warp_in_group, 1);
    let warp_n = kb.and_b32_imm(cta.warp_in_group, 1);
    let warp_m = kb.mad_lo_u32_imm(group, 2, half);
    let mut acc = std::array::from_fn(|_| MmaAcc::zero(kb));
    let producing = kb.setp_eq_u32_imm(cta.wg, 0);
    kb.if_else(producing, producer, |kb| {
        let low16 = kb.and_b32_imm(cta.lane, 15);
        let low8 = kb.and_b32_imm(cta.lane, 7);
        let bit4 = kb.shr_u32_imm(cta.lane, 4);
        let quad = kb.shr_u32_imm(cta.lane, 3);
        let bit3 = kb.and_b32_imm(quad, 1);
        let a_col = kb.shl_b32_imm(bit4, 4);
        let b_col = kb.shl_b32_imm(bit3, 4);
        let b_lane = kb.mad_lo_u32_imm(bit4, 8, low8);
        let lane_address = |kb: &mut KernelBuilder, warp, row, col, lane| {
            let row = kb.mad_lo_u32_imm(warp, 64, row);
            let bytes = kb.mul_lo_u32_imm(row, 128);
            let addr = kb.add_u32(bytes, col);
            let bits = kb.and_b32_imm(lane, 7);
            (addr, kb.shl_b32_imm(bits, 4))
        };
        let (a_lane_off, a_swizzle) = lane_address(kb, warp_m, low16, a_col, low16);
        let (b_lane_off, b_swizzle) = lane_address(kb, warp_n, b_lane, b_col, low8);
        cta.for_each_k(kb, false, |kb, _, slot, _| {
            let a_off = kb.shl_b32_imm(slot, 15);
            let b_off = kb.shl_b32_imm(slot, 14);
            let a = kb.add_u32(cta.a, a_off);
            let b = kb.add_u32(cta.b, b_off);
            let a = (kb.add_u32(a, a_lane_off), a_swizzle);
            let b = (kb.add_u32(b, b_lane_off), b_swizzle);
            for sub in subtiles {
                mma_subtile(kb, schedule, sub, a, b, &mut acc);
            }
        });
    });

    // Reuse the A slab only after every consumer has finished the reduction.
    kb.bar_sync();
    let consuming = kb.setp_ne_u32_imm(cta.wg, 0);
    kb.if_then(consuming, |kb| {
        let tile = kb.mad_lo_u32_imm(group, 4, cta.warp_in_group);
        let low = kb.and_b32_imm(cta.lane, 7);
        let quad = kb.shr_u32_imm(cta.lane, 3);
        let row = kb.and_b32_imm(quad, 1);
        let col = kb.shr_u32_imm(quad, 1);
        let row = kb.mad_lo_u32_imm(row, 8, low);
        let col_bytes = kb.mul_lo_u32_imm(col, 16);
        let first = kb.mad_lo_u32_imm(tile, 64, row);
        for (i, tiles) in acc.as_chunks::<8>().0.iter().enumerate() {
            let row = offset(kb, first, i as u32 * 16);
            let row_bytes = kb.mul_lo_u32_imm(row, 128);
            let off = kb.add_u32(row_bytes, col_bytes);
            let base = kb.add_u32(cta.a, off);
            let bits = kb.and_b32_imm(row, 7);
            let swizzle = kb.shl_b32_imm(bits, 4);
            let values = std::array::from_fn(|j| tiles[j / 4].regs()[j % 4]);
            store_strips(kb, schedule, base, swizzle, &values);
        }
    });
}

fn hopper_consumer(
    kb: &mut KernelBuilder,
    cta: &Cta,
    schedule: Schedule,
    subtiles: [u32; 4],
    a_offset: u32,
    output: &SmemRegion,
) {
    kb.setmaxnreg_inc(88);
    let values = std::array::from_fn(|_| kb.const_f32(0.0));
    cta.for_each_k(kb, false, |kb, _, slot, _| {
        let a_off = kb.shl_b32_imm(slot, 14);
        let b_off = kb.shl_b32_imm(slot, 13);
        let early_b = (schedule == Schedule::ScheduledGemm).then(|| kb.add_u32(cta.b, b_off));
        let top = kb.add_u32(cta.a, a_off);
        let a = offset(kb, top, a_offset);
        let b = early_b.unwrap_or_else(|| kb.add_u32(cta.b, b_off));
        let da = kb.gmma_smem_desc(a, SwizzleLayout::Xor128B);
        let db = kb.gmma_smem_desc(b, SwizzleLayout::Xor128B);
        kb.wgmma_fence();
        for sub in subtiles {
            let (a, b) = if sub == 0 {
                (da, db)
            } else {
                (
                    kb.gmma_desc_add_byte_offset(da, sub * 32),
                    kb.gmma_desc_add_byte_offset(db, sub * 32),
                )
            };
            kb.wgmma_ss_bf16_f32(&values, a, b, true)
                .expect("m64n64k16");
        }
        kb.wgmma_commit_group();
        kb.wgmma_wait_group(0);
    });
    let base = kb.smem_base(output);
    let low = kb.and_b32_imm(cta.lane, 7);
    let quad = kb.shr_u32_imm(cta.lane, 3);
    let row = kb.and_b32_imm(quad, 1);
    let col = kb.shr_u32_imm(quad, 1);
    let row = kb.mad_lo_u32_imm(row, 8, low);
    let row = kb.mad_lo_u32_imm(cta.warp_in_group, 16, row);
    let row_bytes = kb.mul_lo_u32_imm(row, 128);
    let col_bytes = kb.mul_lo_u32_imm(col, 16);
    let off = kb.add_u32(row_bytes, col_bytes);
    let base = kb.add_u32(base, off);
    let bits = kb.and_b32_imm(row, 7);
    let swizzle = kb.shl_b32_imm(bits, 4);
    store_strips(kb, schedule, base, swizzle, &values);
}

// Export both the structured program and the PTX for each issue order.
fn gemm(schedule: Schedule, subtiles: [u32; 4]) -> Gemm {
    let hopper = matches!(
        schedule,
        Schedule::Wgmma | Schedule::ScheduledGemm | Schedule::TwoSlotWgmma
    );
    let Corpus {
        spec,
        mut launch,
        ptx: corpus_ptx,
    } = if hopper {
        corpus!("sota_sm90a/tiled_gemm_bf16_wgmma")
    } else {
        corpus!("sota_sm120a/tiled_gemm_bf16_mma")
    };
    let mut kb = if hopper {
        KernelBuilder::new_sm90a(&launch.entry)
    } else {
        KernelBuilder::new(&launch.entry)
    };
    let slots = if hopper && schedule != Schedule::TwoSlotWgmma {
        3
    } else {
        2
    };
    // Each slot holds two A boxes and one B box, with 64 BF16 elements per row.
    let log_rows = if hopper { 6 } else { 7 };
    let box_bytes = 128 << log_rows;
    let align = if hopper {
        SmemAlign::B128
    } else {
        SmemAlign::B1024
    };
    let mut arena = ExternSmemArena::declare_aligned(&mut kb, "smem_ab", align);
    let a = arena.alloc(2 * slots * box_bytes, align);
    let b = arena.alloc(slots * box_bytes, align);
    let map_a = kb.param_tensor_map("tmap_a");
    let map_b = kb.param_tensor_map("tmap_b");
    let map_c = kb.param_tensor_map("tmap_c");
    let k_dim = kb.param_u32("k_dim");
    let outputs = hopper.then(|| {
        ["s_c0", "s_c2"].map(|name| kb.declare_shared(name, SmemAlign::B128, "b8", 1, 8192))
    });
    let full = kb.declare_shared("full_mb", SmemAlign::B16, "b64", 8, slots);
    let empty = kb.declare_shared("empty_mb", SmemAlign::B16, "b64", 8, slots);
    let tid = kb.tid_x();
    let lane = kb.laneid();
    let warp = kb.shr_u32_imm(tid, 5);
    let wg = kb.shr_u32_imm(tid, 7);
    let warp_in_group = kb.and_b32_imm(warp, 3);
    let x = kb.ctaid_x();
    let y = kb.ctaid_y();
    let n = kb.shl_b32_imm(x, log_rows);
    let m = kb.shl_b32_imm(y, log_rows + 1);
    let bottom_m = kb.add_u32_imm(m, 1 << log_rows);
    let cta = Cta {
        lane,
        wg,
        warp_in_group,
        slots,
        k_dim,
        full: kb.smem_base(&full),
        empty: kb.smem_base(&empty),
        a: a.addr(&mut kb),
        b: b.addr(&mut kb),
    };
    let leader = kb.setp_eq_u32_imm(tid, 0);
    kb.if_then(leader, |kb| {
        init_ring_mbarriers(kb, cta.full, cta.empty, slots);
        kb.fence_mbarrier_init_release_cluster();
    });
    kb.bar_sync();
    let producer = |kb: &mut KernelBuilder| {
        if hopper {
            kb.setmaxnreg_dec(40);
        }
        cta.for_each_k(kb, true, |kb, k, slot, full| {
            kb.if_then(leader, |kb| {
                let a_off = kb.shl_b32_imm(slot, log_rows + 8);
                let b_off = kb.shl_b32_imm(slot, log_rows + 7);
                let top = kb.add_u32(cta.a, a_off);
                let bottom = kb.add_u32_imm(top, box_bytes);
                let b = kb.add_u32(cta.b, b_off);
                full.expect_tx_cta(kb, 3 * box_bytes);
                map_a.load_g2s(kb, top, &[k, m], full).expect("upper A box");
                map_a
                    .load_g2s(kb, bottom, &[k, bottom_m], full)
                    .expect("lower A box");
                map_b.load_g2s(kb, b, &[k, n], full).expect("B box");
            });
        });
    };
    if let Some([top, bottom]) = &outputs {
        let producing = kb.setp_eq_u32_imm(wg, 0);
        kb.if_else(producing, producer, |kb| {
            let upper = kb.setp_eq_u32_imm(wg, 1);
            kb.if_else(
                upper,
                |kb| hopper_consumer(kb, &cta, schedule, subtiles, 0, top),
                |kb| hopper_consumer(kb, &cta, schedule, subtiles, box_bytes, bottom),
            );
        });
    } else {
        blackwell(&mut kb, &cta, schedule, subtiles, producer);
    }
    kb.bar_sync();
    kb.fence_proxy_async_shared_cta();
    kb.if_then(leader, |kb| {
        if let Some([top, bottom]) = &outputs {
            let top = kb.smem_base(top);
            let bottom = kb.smem_base(bottom);
            map_c.store_s2g(kb, &[n, m], top).expect("upper C box");
            map_c
                .store_s2g(kb, &[n, bottom_m], bottom)
                .expect("lower C box");
        } else {
            let right_n = kb.add_u32_imm(n, 64);
            for band in 0..4 {
                let row = offset(kb, m, band * 64);
                let left = offset(kb, cta.a, band * 16384);
                let right = kb.add_u32_imm(cta.a, band * 16384 + 8192);
                map_c.store_s2g(kb, &[n, row], left).expect("left C box");
                map_c
                    .store_s2g(kb, &[right_n, row], right)
                    .expect("right C box");
            }
        }
        kb.cp_async_bulk_commit_group();
        kb.cp_async_bulk_wait_group(0);
    });
    let (json, ptx, static_bytes) = kb.finish_vkir_json().expect("BF16 DSL export");
    if schedule == Schedule::TwoSlotWgmma {
        launch.static_smem_bytes = static_bytes;
        launch.dynamic_smem_bytes = arena.total_bytes();
    } else {
        assert_eq!(launch.static_smem_bytes, static_bytes);
        assert_eq!(launch.dynamic_smem_bytes, arena.total_bytes());
    }
    if matches!(schedule, Schedule::Baseline | Schedule::Wgmma) && subtiles == FORWARD {
        assert_eq!(ptx, corpus_ptx, "{schedule:?}: DSL baseline drift");
    }
    Gemm {
        schedule,
        spec,
        launch,
        ir: parse_vkir_json(&json).expect("parse GEMM VKIR"),
        ptx,
        corpus_ptx,
    }
}

#[test]
fn sm120a_mma_schedules() {
    let mut emissions = BTreeSet::new();
    for schedule in [
        Schedule::Baseline,
        Schedule::ColumnMajor,
        Schedule::LatePrefetch,
        Schedule::PipelinedPacking,
        Schedule::ReversePacking,
        Schedule::Serpentine,
    ] {
        let bytes = gemm(schedule, FORWARD).certify_both();
        assert!(emissions.insert(bytes), "{schedule:?}: duplicate schedule");
    }
}

#[test]
fn sm90a_wgmma_schedules() {
    let baseline = gemm(Schedule::Wgmma, FORWARD).certify_both();
    let scheduled = gemm(Schedule::ScheduledGemm, FORWARD).certify_both();
    assert_ne!(baseline, scheduled);
}

#[test]
fn reversed_k_subtiles_and_two_slot_wgmma_ring() {
    for schedule in [Schedule::Baseline, Schedule::TwoSlotWgmma] {
        let alternate = gemm(schedule, [3, 2, 1, 0]);
        assert_ne!(alternate.ptx, alternate.corpus_ptx);
        if schedule == Schedule::TwoSlotWgmma {
            assert_eq!(alternate.launch.dynamic_smem_bytes, 2 * 3 * 8192);
        }
        alternate.certify_both();
    }
}

#[test]
fn certified_corpus_ptx_assembles_without_stack_or_spills() {
    for schedule in [Schedule::Baseline, Schedule::Wgmma] {
        let kernel = gemm(schedule, FORWARD);
        let (spec, launch, _) = kernel.lower();
        let program =
            lift_ptx_to_core_program(kernel.corpus_ptx, &launch).expect("lift corpus PTX");
        let bytes = certify(spec, launch, program);
        assemble_without_spills(&kernel.launch.target_sm, &bytes);
    }
}

fn bf16_input(len: usize, mut seed: u32) -> Vec<u8> {
    // Distinct deterministic streams with both signs and no repeated tile pattern.
    (0..len)
        .flat_map(|_| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let x = (seed >> 20) as f32 / 4096.0 - 0.5;
            f32_to_bf16_rn(x).to_le_bytes()
        })
        .collect()
}

#[test]
fn certified_sm120a_ptx_matches_eval_op_spec() {
    const M: usize = 256;
    const N: usize = 128;
    const K: usize = 128;
    let kernel = gemm(Schedule::Baseline, FORWARD);
    let (spec, launch, program) = kernel.lower();
    let bytes = certify(spec, launch, program);
    let module =
        parse_ptx(std::str::from_utf8(&bytes).expect("PTX text")).expect("parse certified PTX");
    let inputs = ConcreteInputs {
        dims: BTreeMap::from([("M".into(), M), ("N".into(), N), ("K".into(), K)]),
        raw_buffers: BTreeMap::from([
            ("a".into(), bf16_input(M * K, 37)),
            ("b".into(), bf16_input(N * K, 83)),
            ("c".into(), vec![0xff; 2 * M * N]), // NaNs expose unwritten elements.
        ]),
        scalars_u64: BTreeMap::from([("k_dim".into(), K as u64)]),
        ..Default::default()
    };
    let expected =
        eval_op_spec_with_magnitude(&kernel.spec, &inputs).expect("evaluate BF16 contraction");
    let launch = &kernel.launch;
    let cfg = SimConfig {
        grid: [1, 1, 1],
        block: launch.block,
        smem_bytes: (launch.static_smem_bytes.next_multiple_of(1024) + launch.dynamic_smem_bytes)
            as usize,
        buffers: inputs.raw_buffers,
        scalars: inputs.scalars_u64,
        ..Default::default()
    };
    let result = simulate_grid_with_spec(&module, &kernel.spec, launch, &inputs.dims, &cfg)
        .expect("simulate certified GEMM");
    let tol = kernel
        .spec
        .effective_tolerance("c")
        .expect("output tolerance");
    assert_eq!(
        tol,
        ErrorTolerance {
            abs_tol: 0.01,
            rel_tol: 0.015,
            scale: ToleranceScale::Magnitude
        }
    );
    assert_eq!(expected["c"].exact.len(), M * N);
    assert_eq!(result.buffers["c"].len(), 2 * M * N);
    let actual: Vec<_> = result.buffers["c"]
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&raw| f64::from(bf16_to_f32(u16::from_le_bytes(raw))))
        .collect();
    check_output_tolerance(&actual, &expected["c"], tol).expect("BF16 contraction parity");
}

fn reject(
    name: &str,
    (spec, launch, program): (CoreOpSpec, CoreLaunch, KernelProgram),
    witness: Option<KernelWitness>,
    expected: RejectCode,
) {
    // Synthesis failure is not a rejection. Exercise the public checker with
    // evidence inferred from the mutated program, not a stale program digest.
    let witness = witness.unwrap_or_else(|| {
        synthesize_witness(&spec, &launch, &program)
            .unwrap_or_else(|err| panic!("{name}: synthesis failed before checking: {err}"))
    });
    let err = check_and_emit_certified_ptx(spec, launch, program, witness).expect_err(name);
    // A conservative bound above the tolerance need not imply actual numerical drift.
    let verdict = if expected == RejectCode::ErrorExceedsTolerance {
        RejectVerdict::Inconclusive
    } else {
        RejectVerdict::Fail
    };
    assert_eq!(err.verdict, verdict, "{name}: {err:?}");
    assert_eq!(err.code, expected, "{name}: {err:?}");
}

#[test]
fn reject_sm120a_corpus_mutations() {
    use RejectCode::*;
    let kernel = gemm(Schedule::Baseline, FORWARD);
    let ptx = kernel.corpus_ptx;
    for (case, mutant, reason) in [
        (
            "skip_k_tiles",
            skip_tiles(ptx, "%r22", "%r53"),
            LoopStepMismatch,
        ),
        (
            "swap_mma_k_fragments",
            edit(ptx, "{%r89, %r90}, {%f0,", "{%r90, %r89}, {%f0,"),
            FragmentCoordMismatch,
        ),
        (
            "swap_store_rows",
            edit(
                ptx,
                "{%r270, %r271, %r272, %r273}",
                "{%r271, %r270, %r272, %r273}",
            ),
            OutputValueMismatch,
        ),
        (
            "stale_slot",
            edit(ptx, "mov.u32 %r55, 0;", "mov.u32 %r55, 1;"),
            MbarrierParityMismatch,
        ),
        (
            "overwrite_parity",
            edit(
                ptx,
                "mov.u32 %r256, 0;\n    xor.b32 %r256, %r55, 1;",
                "xor.b32 %r256, %r55, 1;\n    mov.u32 %r256, 0;",
            ),
            MbarrierParityMismatch,
        ),
        (
            "wrong_cta_band",
            edit(ptx, "[%rd1, {%r22, %r8}]", "[%rd1, {%r22, %r9}]"),
            FragmentCoordMismatch,
        ),
        (
            "swap_epilogue_accumulators",
            edit(
                ptx,
                "cvt.rn.bf16x2.f32 %r270, %f1, %f0;",
                "cvt.rn.bf16x2.f32 %r270, %f0, %f1;",
            ),
            FragmentCoordMismatch,
        ),
    ] {
        let (spec, launch, original) = kernel.lower();
        let program = lift_ptx_to_core_program(&mutant, &launch).expect("well-formed PTX mutation");
        assert_ne!(program, original, "{case} was not lifted");
        reject(case, (spec, launch, program), None, reason);
    }
}

#[test]
fn reject_duplicate_k_subtile() {
    let mutant = gemm(Schedule::Baseline, [0, 1, 2, 0]);
    reject(
        "duplicate_k_subtile",
        mutant.lower(),
        None,
        RejectCode::ReductionCoverageDuplicate,
    );
}

#[test]
fn reject_impossible_output_tolerance() {
    let mut kernel = gemm(Schedule::Baseline, FORWARD);
    let param = kernel
        .spec
        .params
        .iter_mut()
        .find(|p| p.name() == "c")
        .expect("C output");
    let ParamSpec::Buffer {
        tolerance: Some(tol),
        ..
    } = param
    else {
        panic!("missing C tolerance")
    };
    tol.abs_tol = 1e-9;
    tol.rel_tol = 0.0;
    reject(
        "impossible_tolerance",
        kernel.lower(),
        None,
        RejectCode::ErrorExceedsTolerance,
    );
}

#[test]
fn reject_attention_witness_for_gemm() {
    let Corpus { spec, launch, ptx } = corpus!("sota_sm120a/flash_attention_gqa_mma");
    // Supply only the ABI for lowering; synthesize the unrelated witness from
    // the actual attention program so the error is the operator-family mismatch.
    let mut kb = KernelBuilder::new(&launch.entry);
    kb.maxnreg(168);
    ExternSmemArena::declare_aligned(&mut kb, "smem_qkv", SmemAlign::B1024);
    for map in ["tmap_q", "tmap_k", "tmap_v", "tmap_o"] {
        kb.param_tensor_map(map);
    }
    kb.param_u32("seq_len");
    for (name, count) in [("q_mb", 1), ("full_mb", 2), ("empty_mb", 2)] {
        kb.declare_shared(name, SmemAlign::B16, "b64", 8, count);
    }
    let (json, _, _) = kb.finish_vkir_json().expect("attention declarations");
    let ir = parse_vkir_json(&json).expect("attention ABI");
    let (spec, launch, _, _) =
        lower_launch_and_vkir_to_core(&spec, &launch, &ir).expect("attention launch");
    let program = lift_ptx_to_core_program(ptx, &launch).expect("attention corpus PTX");
    let witness = synthesize_witness(&spec, &launch, &program).expect("attention witness");
    assert!(matches!(witness, KernelWitness::Attention(_)));
    reject(
        "attention_witness",
        gemm(Schedule::Baseline, FORWARD).lower(),
        Some(witness),
        RejectCode::SpecKindMismatch,
    );
}
