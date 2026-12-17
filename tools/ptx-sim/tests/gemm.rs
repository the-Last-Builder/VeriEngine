#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]

//! Generated warp-specialized BF16 GEMM: issue order, assembly and CPU experiments.

mod sota_dsl;

use sota_dsl::{
    accumulator_id, advance_ring_slot, assemble_without_spills, bf16_bytes, bf16_map,
    emitted_instructions, init_ring_mbarriers, mma_base, offset, output_values,
};
use std::collections::BTreeMap;
use verikernel_dsl::{
    ExternSmemArena, KernelBuilder, Mbarrier, MmaAcc, Reg32, RegF32, SmemAlign, SmemRegion,
    SwizzleLayout,
};
use verikernel_sim::ptx::{Operand, PtxInst, parse_ptx};
use verikernel_sim::sim::{SimConfig, simulate_grid_with_tensor_maps};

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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Control {
    Original,
    RepeatFirstTile,
    SkipSecondTile,
    SwapAccumulators,
    SwapBFragments,
}

struct Gemm {
    ptx: String,
    rows_per_box: usize,
    smem_bytes: usize,
}

struct Cta {
    control: Control,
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
        let step = if self.control == Control::SkipSecondTile {
            128
        } else {
            64
        };
        kb.while_lt_u32_step(k, self.k_dim, step, |kb, k| {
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
    control: Control,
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
            let swap = control == Control::SwapAccumulators && strip == 0 && pair == 0;
            let [hi, lo] = if swap { [lo, lo + 1] } else { [lo + 1, lo] };
            packed[pair] = kb.cvt_rn_bf16x2_f32(values[hi], values[lo]);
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
    control: Control,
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
            let mut frag = [rhs[2 * col], rhs[2 * col + 1]];
            if control == Control::SwapBFragments && (sub, pair, issue) == (0, 0, 0) {
                frag.swap(0, 1);
            }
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
                mma_subtile(kb, schedule, sub, cta.control, a, b, &mut acc);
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
            store_strips(cta.control, kb, schedule, base, swizzle, &values);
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
            // Hopper uses shared descriptors: exchange the first two B slices.
            let b_sub = if cta.control == Control::SwapBFragments && sub < 2 {
                1 - sub
            } else {
                sub
            };
            let a = if sub == 0 {
                da
            } else {
                kb.gmma_desc_add_byte_offset(da, sub * 32)
            };
            let b = if b_sub == 0 {
                db
            } else {
                kb.gmma_desc_add_byte_offset(db, b_sub * 32)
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
    store_strips(cta.control, kb, schedule, base, swizzle, &values);
}

fn gemm(schedule: Schedule, subtiles: [u32; 4], control: Control) -> Gemm {
    let hopper = matches!(
        schedule,
        Schedule::Wgmma | Schedule::ScheduledGemm | Schedule::TwoSlotWgmma
    );
    let mut kb = if hopper {
        KernelBuilder::new_sm90a("gemm")
    } else {
        KernelBuilder::new("gemm")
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
        ["s_c0", "s_c2"].map(|name| {
            kb.declare_shared(name, SmemAlign::B128, "b8", 8192)
                .expect("GEMM output tile")
        })
    });
    let full = kb
        .declare_shared("full_mb", SmemAlign::B16, "b64", slots)
        .expect("full slot barriers");
    let empty = kb
        .declare_shared("empty_mb", SmemAlign::B16, "b64", slots)
        .expect("empty slot barriers");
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
        control,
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
                // WG0 produces: its zero group index pins all three TMA loads
                // to K=0 without changing the loop step or barrier ring.
                let k = if control == Control::RepeatFirstTile {
                    wg
                } else {
                    k
                };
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
    let (ptx, static_bytes) = kb.finish();
    Gemm {
        ptx,
        rows_per_box: 1 << log_rows,
        smem_bytes: (static_bytes.next_multiple_of(1024) + arena.total_bytes()) as usize,
    }
}

fn matches_mma_schedule(insts: &[PtxInst], schedule: Schedule) -> bool {
    use Schedule::*;
    let mma: Vec<_> = insts.iter().filter(|i| i.opcode == "mma").collect();
    let (pack_positions, packs): (Vec<_>, Vec<_>) = insts
        .iter()
        .enumerate()
        .filter(|(_, i)| i.has_modifier("bf16x2"))
        .unzip();
    let stores: Vec<_> = insts
        .iter()
        .enumerate()
        .filter(|(_, i)| i.opcode == "stmatrix")
        .collect();
    assert_eq!((mma.len(), packs.len(), stores.len()), (128, 64, 16));
    // Four A fragments and one B are resident before the first multiply.
    // Early prefetch also brings in the second B fragment.
    let loads = insts
        .iter()
        .take_while(|i| i.opcode != "mma")
        .filter(|i| i.opcode == "ldmatrix")
        .count();
    let late = matches!(schedule, LatePrefetch | Serpentine);
    if loads != if late { 5 } else { 6 } {
        return false;
    }
    // One set of 32 tiles is updated four times. Each pair of columns
    // traverses four rows, with a stride of eight accumulator tuples per row.
    let order = if matches!(schedule, ColumnMajor | Serpentine) {
        [0, 8, 16, 24, 1, 9, 17, 25]
    } else {
        [0, 1, 8, 9, 16, 17, 24, 25]
    };
    let base = mma_base(mma[0]);
    for (i, group) in mma.as_chunks::<8>().0.iter().enumerate() {
        let pair = (i % 4) as u32 * 2;
        if group.map(mma_base) != order.map(|tile| base + 4 * (pair + tile)) {
            return false;
        }
    }
    for (strip, (store_position, store)) in stores.into_iter().enumerate() {
        let Operand::Tuple(src) = &store.operands[1] else {
            panic!("expected stmatrix tuple")
        };
        assert_eq!(src.len(), 4);
        let ahead = schedule == PipelinedPacking && strip % 4 != 3;
        let packed = pack_positions.partition_point(|&position| position < store_position);
        if packed != 4 * (strip + 1 + usize::from(ahead)) {
            return false;
        }
        let reverse = schedule == ReversePacking || (schedule == Serpentine && strip % 2 == 1);
        let pairs = if reverse { [3, 2, 1, 0] } else { [0, 1, 2, 3] };
        for (issue, pair) in pairs.into_iter().enumerate() {
            let args = &packs[strip * 4 + issue].operands;
            let lo = base + (strip * 8 + pair * 2) as u32;
            if args[0] != src[pair]
                || accumulator_id(&args[1]) != lo + 1
                || accumulator_id(&args[2]) != lo
            {
                return false;
            }
        }
    }
    true
}

#[test]
fn sm120a_mma_schedules() {
    use Schedule::*;
    let schedules = [
        Baseline,
        ColumnMajor,
        LatePrefetch,
        PipelinedPacking,
        ReversePacking,
        Serpentine,
    ];
    for schedule in schedules {
        let ptx = gemm(schedule, FORWARD, Control::Original).ptx;
        let insts = emitted_instructions(&ptx);
        // Every other schedule is a negative control, including ColumnMajor
        // versus ReversePacking which have identical load and pack counts.
        let matches: Vec<_> = schedules
            .into_iter()
            .filter(|&candidate| matches_mma_schedule(&insts, candidate))
            .collect();
        assert_eq!(matches, [schedule]);
    }
}

#[test]
fn sm90a_wgmma_schedules() {
    let baseline = gemm(Schedule::Wgmma, FORWARD, Control::Original).ptx;
    let scheduled = gemm(Schedule::ScheduledGemm, FORWARD, Control::Original).ptx;
    assert_ne!(baseline, scheduled);
    for (ptx, early_b) in [(&baseline, false), (&scheduled, true)] {
        let insts = emitted_instructions(ptx);
        let consumers: Vec<_> = insts
            .split(|i| i.has_modifier("try_wait"))
            .skip(2)
            .collect();
        assert_eq!(consumers.len(), 2);
        // Each consumer computes A and B slot offsets in that order. Only
        // the scheduled version forms the B address before the A address.
        for body in consumers {
            let offsets: Vec<_> = body.iter().filter(|i| i.opcode == "shl").take(2).collect();
            let first = body.iter().find(|i| i.opcode == "add").unwrap();
            assert_eq!(first.operands[2], offsets[usize::from(early_b)].operands[0]);
        }
    }
}

#[test]
fn flagship_assembles() {
    for (schedule, arch) in [(Schedule::Baseline, "sm_120a"), (Schedule::Wgmma, "sm_90a")] {
        let kernel = gemm(schedule, FORWARD, Control::Original);
        assemble_without_spills(arch, &kernel.ptx);
    }
}

const M: usize = 256;
const N: usize = 128;
const K: usize = 128;

fn simulate(kernel: &Gemm, a: &[f32], b: &[f32]) -> Vec<f64> {
    let module = parse_ptx(&kernel.ptx).expect("parse GEMM");
    let rows = kernel.rows_per_box;
    let cfg = SimConfig {
        grid: [(N / rows) as u32, (M / (2 * rows)) as u32, 1],
        block: [384, 1, 1],
        smem_bytes: kernel.smem_bytes,
        buffers: BTreeMap::from([
            ("a".into(), bf16_bytes(a)),
            ("b".into(), bf16_bytes(b)),
            ("c".into(), vec![0xff; 2 * M * N]),
        ]),
        scalars: BTreeMap::from([("k_dim".into(), K as u64)]),
        max_steps_per_cta: 20_000,
        ..Default::default()
    };
    let maps = BTreeMap::from([
        ("tmap_a".into(), bf16_map("a", [K, M], [64, rows])),
        ("tmap_b".into(), bf16_map("b", [K, N], [64, rows])),
        ("tmap_c".into(), bf16_map("c", [N, M], [64, 64])),
    ]);
    let result =
        simulate_grid_with_tensor_maps(&module, "gemm", &cfg, &maps).expect("simulate GEMM");
    output_values(&result.buffers["c"], M * N)
}

fn dense_input(len: usize, mut seed: u32) -> Vec<f32> {
    (0..len)
        .map(|_| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 24) as f32 / 256.0 - 0.5
        })
        .collect()
}

#[test]
fn dense_gemm_matches_every_dot_product_including_reversed_k_subtiles() {
    let a = dense_input(M * K, 37);
    let b = dense_input(N * K, 83);
    let mut reference = Vec::with_capacity(M * N);
    for lhs in a.as_chunks::<K>().0 {
        for rhs in b.as_chunks::<K>().0 {
            let mut dot = 0.0;
            let mut magnitude = 0.0;
            for (&x, &y) in lhs.iter().zip(rhs) {
                let term = f64::from(x) * f64::from(y);
                dot += term;
                magnitude += term.abs();
            }
            reference.push((dot, 0.01 + 0.015 * magnitude));
        }
    }
    for (schedule, order) in [
        (Schedule::Baseline, FORWARD),
        (Schedule::Wgmma, FORWARD),
        (Schedule::Baseline, [3, 2, 1, 0]),
        (Schedule::TwoSlotWgmma, [3, 2, 1, 0]),
    ] {
        let kernel = gemm(schedule, order, Control::Original);
        let actual = simulate(&kernel, &a, &b);
        for (i, (&value, &(dot, budget))) in actual.iter().zip(&reference).enumerate() {
            assert!(
                (value - dot).abs() <= budget,
                "{schedule:?} c[{i}] = {value}, expected {dot} ± {budget}"
            );
        }
    }
}

#[test]
fn two_k_tiles_distinguish_repetition_omission_and_swaps() {
    // Each K=64 tile contains a single nonzero outer product in the top-left 2x2.
    let mut a = vec![0.0; M * K];
    let mut b = vec![0.0; N * K];
    (a[0], a[K], b[0], b[K]) = (0.5, 0.25, 0.5, -0.5);
    (a[64], a[K + 64], b[64], b[K + 64]) = (0.5, -0.25, 0.25, 0.5);
    let reference = [0.375, 0.0, 0.0625, -0.25];
    for schedule in [Schedule::Baseline, Schedule::Wgmma] {
        for (control, expected) in [
            (Control::Original, reference),
            (Control::RepeatFirstTile, [0.5, -0.5, 0.25, -0.25]),
            (Control::SkipSecondTile, [0.25, -0.25, 0.125, -0.125]),
            (Control::SwapAccumulators, [0.0, 0.375, -0.25, 0.0625]),
            // The nonzero A columns now meet zero B columns in each tile.
            (Control::SwapBFragments, [0.0; 4]),
        ] {
            let kernel = gemm(schedule, FORWARD, control);
            let c = simulate(&kernel, &a, &b);
            let corner = [c[0], c[1], c[N], c[N + 1]];
            assert_eq!(corner, expected, "{schedule:?} {control:?}");
            if control != Control::Original {
                assert!((corner[0] - reference[0]).abs() > 0.01 + 0.015 * 0.375);
            }
        }
    }
}
