#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]
#![cfg(test)]

//! Certification uses only the candidate, owner contract and calibrated hardware bounds.
//! The existing schedule generators serve solely to check which candidates we exercise.

#[path = "sota_dsl/sm120a.rs"]
mod sm120a;
#[path = "sota_dsl/sm90a.rs"]
mod sm90a;
mod sota_dsl;

use sm90a::emit_stmatrix_epilogue_64x64;
use sm120a::AttentionSchedule;
use sota_dsl::acceptance::{Corpus, assemble_without_spills, certify, corpus};
use sota_dsl::mutations::{edit, skip_tiles};
use sota_dsl::{advance_ring_slot, init_ring_mbarriers, offset};
use std::array::from_fn;
use std::collections::{BTreeMap, BTreeSet};
use verikernel_certified::{
    CoreLaunch, CoreOpSpec, KernelInst, KernelProgram, KernelStmt, KernelWitness, RejectCode,
    RejectVerdict, check_and_emit_certified_ptx,
};
use verikernel_dsl::{
    ExternSmemArena, KernelBuilder, Mbarrier, MmaAcc, Pred, Reg32, RegF32, SmemAlign, SmemRegion,
    SmemSlice, SwizzleLayout, TensorMapHandle,
};
use verikernel_sim::hw_numerics::{bf16_to_f32, f32_to_bf16_rn};
use verikernel_sim::ptx::parse_ptx;
use verikernel_sim::sim::{SimConfig, SimError, SimErrorKind, SimOutput, simulate_grid_with_spec};
use verikernel_sim::spec::{BufferAccess, LaunchBinding, ParamSpec};
use verikernel_synth::{
    ptx_bridge::lift_ptx_to_core_program,
    synth::synthesize_witness,
    wire::{
        lower_launch_and_vkir_to_core, parse_proof_json, parse_vkir_json, witness_from_json,
        witness_to_json,
    },
};

fn blackwell() -> Corpus {
    corpus!("sota_sm120a/flash_attention_gqa_mma")
}

fn hopper() -> Corpus {
    corpus!("sota_sm90a/flash_attention_gqa_wgmma")
}

impl Corpus {
    fn lower(&self, json: &str) -> (CoreOpSpec, CoreLaunch, KernelProgram) {
        let ir = parse_vkir_json(json).expect("parse DSL VKIR");
        let (spec, launch, program, _) =
            lower_launch_and_vkir_to_core(&self.spec, &self.launch, &ir).unwrap();
        (spec, launch, program)
    }

    fn contract(&self) -> (CoreOpSpec, CoreLaunch) {
        // Supply just the parameter and shared declarations that launch.json leaves to PTX.
        // The bridge validates them and obtains the entire instruction tree from the input.
        let (kb, _) = declarations(&self.launch, 2);
        let (abi, _, _) = kb.finish_vkir_json().unwrap();
        let (spec, launch, _) = self.lower(&abi);
        (spec, launch)
    }

    fn emit(&self) -> Vec<u8> {
        let (spec, launch) = self.contract();
        let program = lift_ptx_to_core_program(self.ptx, &launch).unwrap();
        certify(spec, launch, program)
    }

    fn check_schedule(&self, kb: KernelBuilder, expected_ptx: &str) {
        let (json, ptx, static_bytes) = kb.finish_vkir_json().unwrap();
        assert_eq!(static_bytes, self.launch.static_smem_bytes);
        assert_eq!(ptx, expected_ptx, "different schedule from sota_dsl");
        let (spec, launch, direct) = self.lower(&json);
        let (ptx_spec, ptx_launch) = self.contract();
        assert_eq!(launch, ptx_launch);
        let lifted = lift_ptx_to_core_program(&ptx, &ptx_launch).unwrap();
        assert_eq!(
            direct, lifted,
            "DSL and PTX disagree on the structured program"
        );
        let direct_bytes = certify(spec, launch, direct);
        let lifted_bytes = certify(ptx_spec, ptx_launch, lifted);
        assert_eq!(direct_bytes, lifted_bytes);
    }
}

#[test]
fn corpus_attention_round_trips_and_assembles_without_spills() {
    for case in [blackwell(), hopper()] {
        assemble_without_spills(&case.launch.target_sm, &case.emit());
    }
}

const PLANE: usize = 128 * 128;

fn simulate_prefix(case: &Corpus, ptx: &str) -> Result<SimOutput, SimError> {
    let module = parse_ptx(ptx).expect("parse attention PTX");
    // With zero Q and K, every visible key has equal weight. The impulse exposes
    // a missing diagonal mask and the sign change exposes a skipped second tile.
    let v = (0..PLANE)
        .flat_map(|i| {
            f32_to_bf16_rn(match i / 128 {
                0 => 0.5,
                1..=63 => 0.0,
                _ => -0.5,
            })
            .to_le_bytes()
        })
        .collect();
    let dims = BTreeMap::from([
        ("B".into(), 1),
        ("H_q".into(), 4),
        ("S".into(), 128),
        ("D".into(), 128),
    ]);
    let cfg = SimConfig {
        grid: [4, 1, 1],
        block: case.launch.block,
        smem_bytes: (case.launch.static_smem_bytes.next_multiple_of(1024)
            + case.launch.dynamic_smem_bytes) as usize,
        buffers: BTreeMap::from([
            ("q".into(), vec![0; 4 * PLANE * 2]),
            ("k".into(), vec![0; PLANE * 2]),
            ("v".into(), v),
            ("out".into(), vec![0xff; 4 * PLANE * 2]),
        ]),
        scalars: BTreeMap::from([("seq_len".into(), 128)]),
        max_steps_per_cta: 20_000,
        ..Default::default()
    };
    simulate_grid_with_spec(&module, &case.spec, &case.launch, &dims, &cfg)
}

fn prefix_mean(i: usize) -> f32 {
    let n = (i / 128) % 128 + 1;
    (0.5 - 0.5 * n.saturating_sub(64) as f32) / n as f32
}

fn assert_prefix_means(result: &SimOutput) {
    let out = &result.buffers["out"];
    assert_eq!(out.len(), 4 * PLANE * 2);
    for (i, &bits) in out.as_chunks::<2>().0.iter().enumerate() {
        let mean = prefix_mean(i);
        let actual = bf16_to_f32(u16::from_le_bytes(bits));
        assert!(
            (actual - mean).abs() <= 0.05,
            "out[{i}] = {actual}, expected {mean}"
        );
    }
}

#[test]
fn certified_blackwell_attention_matches_every_causal_prefix_mean() {
    let case = blackwell();
    let bytes = case.emit();
    let result = simulate_prefix(&case, std::str::from_utf8(&bytes).unwrap()).unwrap();
    assert_prefix_means(&result);
}

// Inference failure is not a rejection. Always submit the original layout witness,
// and also any different witness that the malformed program manages to synthesize.
fn reject(
    case: &Corpus,
    name: &str,
    ptx: &str,
    edit: impl Fn(&mut KernelProgram),
    expected: RejectCode,
) {
    let (spec, launch) = case.contract();
    let original = lift_ptx_to_core_program(case.ptx, &launch).unwrap();
    let witness = synthesize_witness(&spec, &launch, &original).unwrap();
    let candidate = || {
        let mut program = lift_ptx_to_core_program(ptx, &launch).unwrap();
        edit(&mut program);
        program
    };
    let program = candidate();
    if let Ok(inferred) = synthesize_witness(&spec, &launch, &program)
        && inferred != witness
    {
        let (s, l) = case.contract();
        let error = check_and_emit_certified_ptx(s, l, candidate(), inferred).expect_err(name);
        assert_eq!(error.verdict, RejectVerdict::Fail, "{name}: {error:?}");
    }
    let error = check_and_emit_certified_ptx(spec, launch, program, witness).expect_err(name);
    assert_eq!(error.verdict, RejectVerdict::Fail, "{name}: {error:?}");
    assert_eq!(error.code, expected, "{name}: {error:?}");
}

fn attention_mutations(ptx: &str) -> [(&'static str, String, RejectCode); 6] {
    // Move rescaling past the first PV update, preserving the instruction multiset.
    let rescale = "    mul.f32 %f65, %f65, %f186;\n";
    let pv = "{%r433, %r434}, {%f65, %f66, %f67, %f68};\n";
    let late = edit(&edit(ptx, rescale, ""), pv, &format!("{pv}{rescale}"));
    [
        (
            "skip_kv_tiles",
            skip_tiles(ptx, "%r74", "%r152"),
            RejectCode::LoopStepMismatch,
        ),
        (
            "swap_pv_fragment",
            edit(ptx, "{%r390, %r391}, {%f5,", "{%r391, %r390}, {%f5,"),
            RejectCode::AttentionWeightValueMismatch,
        ),
        (
            "stale_slot",
            edit(ptx, "mov.u32 %r154, 0;", "mov.u32 %r154, 1;"),
            RejectCode::MbarrierParityMismatch,
        ),
        (
            "unmask_future",
            edit(ptx, "setp.ge.u32 %p8,", "setp.gt.u32 %p8,"),
            RejectCode::CausalMaskMismatch,
        ),
        (
            "wrong_denominator",
            edit(
                ptx,
                "rcp.approx.ftz.f32 %f311, %f2;",
                "rcp.approx.ftz.f32 %f311, %f4;",
            ),
            RejectCode::AttentionWrongDenominator,
        ),
        ("late_rescale", late, RejectCode::AttentionLateRescale),
    ]
}

#[test]
fn causal_attention_has_an_independent_prefix_mean_oracle() {
    let case = blackwell();
    assert_prefix_means(&simulate_prefix(&case, case.ptx).unwrap());
    for (name, ptx, reason) in attention_mutations(case.ptx) {
        let result = simulate_prefix(&case, &ptx);
        let index = match reason {
            RejectCode::LoopStepMismatch => 127 * 128,
            RejectCode::AttentionWeightValueMismatch
            | RejectCode::AttentionWrongDenominator
            | RejectCode::CausalMaskMismatch => 0,
            RejectCode::AttentionLateRescale => 120,
            RejectCode::MbarrierParityMismatch => {
                assert_eq!(result.unwrap_err().kind, SimErrorKind::StepLimitExceeded);
                continue;
            }
            _ => panic!("missing simulator witness for {name}"),
        };
        let bits = result.unwrap().buffers["out"].as_chunks::<2>().0[index];
        let actual = bf16_to_f32(u16::from_le_bytes(bits));
        let expected = prefix_mean(index);
        assert!(
            (actual - expected).abs() > 0.05,
            "{name}: out[{index}] = {actual}, expected {expected}"
        );
    }
}

#[test]
fn rejects_all_corpus_attention_mutations() {
    let case = blackwell();
    for (name, candidate, reason) in attention_mutations(case.ptx) {
        reject(&case, name, &candidate, |_| {}, reason);
    }
}

#[test]
fn rejects_swapped_output_pairs_and_tma_tiles() {
    let case = blackwell();
    for swap_pairs in [true, false] {
        let name = if swap_pairs {
            "packed registers"
        } else {
            "TMA output tiles"
        };
        reject(
            &case,
            name,
            case.ptx,
            |program| {
                let mut stores = program
                    .body
                    .iter_mut()
                    .filter_map(|s| match s {
                        KernelStmt::If { then_body, .. } => Some(then_body),
                        _ => None,
                    })
                    .flatten()
                    .filter_map(|s| match s {
                        KernelStmt::Inst { inst, .. } => Some(inst),
                        _ => None,
                    });
                if swap_pairs {
                    let pairs = stores
                        .find_map(|inst| match inst {
                            KernelInst::StMatrixX4B16 { vals_r4, .. } => Some(vals_r4),
                            _ => None,
                        })
                        .expect("output matrix store");
                    assert_ne!(pairs[0], pairs[1]);
                    pairs.swap(0, 1);
                } else {
                    let mut sources = stores.filter_map(|inst| match inst {
                        KernelInst::TmaStoreS2G { src_smem, .. } => Some(src_smem),
                        _ => None,
                    });
                    let a = sources.next().expect("left output tile");
                    let b = sources.next().expect("right output tile");
                    assert_ne!(a, b);
                    std::mem::swap(a, b);
                }
            },
            RejectCode::OutputValueMismatch,
        );
    }
}

#[test]
fn rejects_qk_accumulation_across_kv_iterations() {
    let case = blackwell();
    // Hoist a score accumulator reset above the loop, so the bridge also
    // recovers the additional loop-carried float from the modified PTX.
    let init = "    mov.f32 %f69, 0f00000000;\n";
    let iv = "    mov.u32 %r152, 0;";
    let ptx = edit(&edit(case.ptx, init, ""), iv, &format!("{init}{iv}"));
    reject(
        &case,
        "stale QK",
        &ptx,
        |_| {},
        RejectCode::ReductionCoverageGap,
    );
}

#[test]
fn rejects_common_softmax_shift_that_underflows_the_denominator() {
    let case = blackwell();
    // A common origin cancels in the real quotient. Subtracting 512 from every
    // base-two score instead makes all the machine weights in this row zero.
    let ptx = edit(
        case.ptx,
        "max.f32 %f184, %f1, %f183;",
        "mov.f32 %f184, 0f44000000;",
    );
    reject(
        &case,
        "arbitrary origin",
        &ptx,
        |_| {},
        RejectCode::DenominatorUnderflowRisk,
    );
}

#[test]
fn rejects_unachievable_owner_tolerance() {
    let mut case = blackwell();
    let tolerance = case
        .spec
        .params
        .iter_mut()
        .find_map(|p| match p {
            ParamSpec::Buffer {
                access: BufferAccess::Out,
                tolerance,
                ..
            } => tolerance.as_mut(),
            _ => None,
        })
        .expect("owner output tolerance");
    tolerance.abs_tol = 1e-6;
    reject(
        &case,
        "tight tolerance",
        case.ptx,
        |_| {},
        RejectCode::ErrorExceedsTolerance,
    );
}

const TILE: u32 = 64 * 64 * 2;
const SLAB: u32 = 4 * TILE;

struct Storage {
    maps: [TensorMapHandle; 4],
    seq_len: Reg32,
    query: SmemSlice,
    kv: SmemSlice,
    output: Vec<SmemRegion>,
    ready: Mbarrier,
    full: SmemRegion,
    empty: SmemRegion,
}

fn declarations(launch: &LaunchBinding, slots: u32) -> (KernelBuilder, Storage) {
    let hopper = launch.target_sm == "sm_90a";
    let (mut kb, align) = if hopper {
        (KernelBuilder::new_sm90a(&launch.entry), SmemAlign::B128)
    } else {
        let mut kb = KernelBuilder::new(&launch.entry);
        kb.maxnreg(168);
        (kb, SmemAlign::B1024)
    };
    let mut arena = ExternSmemArena::declare_aligned(&mut kb, "smem_qkv", align);
    let query = arena.alloc(SLAB, align);
    let kv = arena.alloc(slots * SLAB, align);
    assert_eq!(arena.total_bytes(), launch.dynamic_smem_bytes);
    let maps = ["tmap_q", "tmap_k", "tmap_v", "tmap_o"].map(|name| kb.param_tensor_map(name));
    let seq_len = kb.param_u32("seq_len");
    let output = (0..if hopper { 4 } else { 0 })
        .map(|i| kb.declare_shared(format!("s_o{i}"), SmemAlign::B128, "b8", 1, TILE))
        .collect();
    let ready = Mbarrier::declare(&mut kb, "q_mb");
    let full = kb.declare_shared("full_mb", SmemAlign::B16, "b64", 8, slots);
    let empty = kb.declare_shared("empty_mb", SmemAlign::B16, "b64", 8, slots);
    (
        kb,
        Storage {
            maps,
            seq_len,
            query,
            kv,
            output,
            ready,
            full,
            empty,
        },
    )
}

// The corpus DSL generators return PTX only. Build the same schedules using the
// typed export, sharing the transfer and softmax code across both architectures.
struct Threads {
    tid: Reg32,
    lane: Reg32,
    group: Reg32,
    warp: Reg32,
    row: Reg32,
    col: Reg32,
}

fn threads(kb: &mut KernelBuilder) -> Threads {
    let tid = kb.tid_x();
    let lane = kb.laneid();
    let warp_id = kb.shr_u32_imm(tid, 5);
    let group = kb.shr_u32_imm(tid, 7);
    let warp = kb.and_b32_imm(warp_id, 3);
    let row = kb.shr_u32_imm(lane, 2);
    let pair = kb.and_b32_imm(lane, 3);
    let col = kb.shl_b32_imm(pair, 1);
    Threads {
        tid,
        lane,
        group,
        warp,
        row,
        col,
    }
}

fn quadrants(kb: &mut KernelBuilder, base: Reg32) -> [Reg32; 4] {
    [0, TILE, 2 * TILE, 3 * TILE].map(|bytes| offset(kb, base, bytes))
}

struct Transfers {
    slots: u32,
    limit: Reg32,
    full: Reg32,
    empty: Reg32,
    q: Reg32,
    kv: Reg32,
    leader: Pred,
    columns: [Reg32; 2],
    head: Reg32,
    kv_head: Reg32,
    batch: Reg32,
    row: Reg32,
    bottom: Option<Reg32>,
}

impl Transfers {
    fn start(kb: &mut KernelBuilder, storage: &Storage, threads: &Threads, slots: u32) -> Self {
        let hopper = !storage.output.is_empty();
        let (tile, head, batch) = if hopper {
            (kb.ctaid_x(), kb.ctaid_y(), kb.ctaid_z())
        } else {
            let head = kb.ctaid_x();
            let batch = kb.ctaid_y();
            let index = kb.ctaid_z();
            let count = kb.nctaid_z();
            let one = kb.const_u32(1);
            let last = kb.sub_u32(count, one);
            (kb.sub_u32(last, index), head, batch)
        };
        let kv_head = kb.shr_u32_imm(head, 2);
        let row = kb.shl_b32_imm(tile, 7);
        let bottom = hopper.then(|| kb.add_u32_imm(row, 64));
        let end = kb.add_u32_imm(row, 128);
        let limit = kb.min_u32(storage.seq_len, end);
        let columns = [kb.const_u32(0), kb.const_u32(64)];
        let full = kb.smem_base(&storage.full);
        let empty = kb.smem_base(&storage.empty);
        let q = storage.query.addr(kb);
        let kv = storage.kv.addr(kb);
        let leader = kb.setp_eq_u32_imm(threads.tid, 0);
        let ready = &storage.ready;
        kb.if_then(leader, |kb| {
            ready.init_cta_nofence(kb, 1);
            init_ring_mbarriers(kb, full, empty, slots);
            kb.fence_mbarrier_init_release_cluster();
        });
        kb.bar_sync();
        kb.if_then(leader, |kb| {
            // Hopper groups Q quadrants by row, Blackwell by column.
            let rows = [row, bottom.unwrap_or_else(|| kb.add_u32_imm(row, 64))];
            if hopper {
                ready.expect_tx_cta(kb, SLAB);
            }
            let addresses = quadrants(kb, q);
            if !hopper {
                ready.expect_tx_cta(kb, SLAB);
            }
            for (i, addr) in addresses.into_iter().enumerate() {
                let (r, c) = if hopper {
                    (i / 2, i % 2)
                } else {
                    (i % 2, i / 2)
                };
                storage.maps[0]
                    .load_g2s(kb, addr, &[columns[c], rows[r], head, batch], ready)
                    .unwrap();
            }
        });
        ready.wait_parity(kb, 0);
        Self {
            slots,
            limit,
            full,
            empty,
            q,
            kv,
            leader,
            columns,
            head,
            kv_head,
            batch,
            row,
            bottom,
        }
    }

    fn barriers(&self, kb: &mut KernelBuilder, slot: Reg32) -> (Mbarrier, Mbarrier) {
        let index = kb.shl_b32_imm(slot, 3);
        (
            Mbarrier::from_addr(kb.add_u32(self.full, index)),
            Mbarrier::from_addr(kb.add_u32(self.empty, index)),
        )
    }

    fn kv_quadrants(&self, kb: &mut KernelBuilder, slot: Reg32) -> [Reg32; 4] {
        let bytes = kb.shl_b32_imm(slot, 15);
        let base = kb.add_u32(self.kv, bytes);
        quadrants(kb, base)
    }

    fn produce(&self, kb: &mut KernelBuilder, storage: &Storage) {
        let key = kb.const_u32(0);
        let slot = kb.const_u32(0);
        let parity = kb.const_u32(1);
        kb.while_lt_u32_step(key, self.limit, 64, |kb, key| {
            let (full, empty) = self.barriers(kb, slot);
            empty.wait_parity_reg(kb, parity);
            kb.if_then(self.leader, |kb| {
                let addresses = self.kv_quadrants(kb, slot);
                full.expect_tx_cta(kb, SLAB);
                for (i, addr) in addresses.into_iter().enumerate() {
                    let coords = [self.columns[i % 2], key, self.kv_head, self.batch];
                    storage.maps[1 + i / 2]
                        .load_g2s(kb, addr, &coords, &full)
                        .unwrap();
                }
            });
            advance_ring_slot(kb, slot, parity, self.slots);
        });
    }

    fn consume(
        &self,
        kb: &mut KernelBuilder,
        body: impl FnOnce(&mut KernelBuilder, Reg32, [Reg32; 4], Mbarrier),
    ) {
        let key = kb.const_u32(0);
        let slot = kb.const_u32(0);
        let parity = kb.const_u32(0);
        kb.while_lt_u32_step(key, self.limit, 64, |kb, key| {
            let (full, empty) = self.barriers(kb, slot);
            full.wait_parity_reg(kb, parity);
            let addresses = self.kv_quadrants(kb, slot);
            body(kb, key, addresses, empty);
            advance_ring_slot(kb, slot, parity, self.slots);
        });
    }

    fn store(&self, kb: &mut KernelBuilder, storage: &Storage) {
        kb.bar_sync();
        kb.fence_proxy_async_shared_cta();
        kb.if_then(self.leader, |kb| {
            let rows = [
                self.row,
                self.bottom.unwrap_or_else(|| kb.add_u32_imm(self.row, 64)),
            ];
            let addresses = if storage.output.is_empty() {
                quadrants(kb, self.q)
            } else {
                from_fn(|i| kb.smem_base(&storage.output[i]))
            };
            for (i, addr) in addresses.into_iter().enumerate() {
                let coords = [self.columns[i % 2], rows[i / 2], self.head, self.batch];
                storage.maps[3].store_s2g(kb, &coords, addr).unwrap();
            }
            kb.cp_async_bulk_commit_group();
            kb.cp_async_bulk_wait_group(0);
        });
    }
}

fn mask(
    kb: &mut KernelBuilder,
    scores: &mut [RegF32],
    rows: [Reg32; 2],
    key: Reg32,
    col: Reg32,
    conditional: bool,
) {
    let first = kb.add_u32(key, col);
    for (i, quad) in scores.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        let left = offset(kb, first, i as u32 * 8);
        let right = kb.add_u32_imm(left, 1);
        let guards: [_; 4] = from_fn(|j| kb.setp_gt_u32([left, right][j % 2], rows[j / 2]));
        let masked: [_; 4] = from_fn(|j| kb.selp_f32_imm(-1e20, quad[j], guards[j]));
        for (dst, src) in quad.iter_mut().zip(masked) {
            if conditional {
                kb.assign_f32(*dst, src);
            } else {
                *dst = src;
            }
        }
    }
}

struct Row {
    max: RegF32,
    sum: RegF32,
}

struct Update {
    max: RegF32,
    alpha: RegF32,
    weights: [RegF32; 16],
}

impl Row {
    fn new(kb: &mut KernelBuilder) -> Self {
        Self {
            max: kb.const_f32(-1e30),
            sum: kb.const_f32(0.0),
        }
    }

    fn update(
        &self,
        kb: &mut KernelBuilder,
        scores: &[RegF32],
        row: usize,
        log2_scores: bool,
        offsets: [u32; 2],
    ) -> Update {
        let reduce =
            |kb: &mut KernelBuilder,
             values: [RegF32; 16],
             combine: fn(&mut KernelBuilder, RegF32, RegF32) -> RegF32| {
                let mut acc = combine(kb, values[0], values[1]);
                for pair in values[2..].as_chunks::<2>().0 {
                    let other = combine(kb, pair[0], pair[1]);
                    acc = combine(kb, acc, other);
                }
                for delta in offsets {
                    let peer = kb.shfl_bfly_f32(acc, delta);
                    acc = combine(kb, acc, peer);
                }
                acc
            };
        let values = from_fn(|i| scores[(i / 2) * 4 + row * 2 + i % 2]);
        let tile_max = reduce(kb, values, KernelBuilder::max_f32);
        let max = kb.max_f32(self.max, tile_max);
        let mut weight = |x| {
            let delta = kb.sub_f32(x, max);
            let exponent = if log2_scores {
                delta
            } else {
                kb.mul_f32_imm(delta, std::f32::consts::LOG2_E)
            };
            kb.ex2_approx_ftz_f32(exponent)
        };
        let alpha = weight(self.max);
        let weights = values.map(weight);
        let sum = reduce(kb, weights, KernelBuilder::add_f32);
        kb.fma_f32_into(self.sum, self.sum, alpha, sum);
        Update {
            max,
            alpha,
            weights,
        }
    }
}

fn pack_weights(kb: &mut KernelBuilder, updates: &[Update; 2]) -> [[Reg32; 4]; 4] {
    from_fn(|i| {
        from_fn(|j| {
            let pair = i * 4 + j / 2 * 2;
            let w = &updates[j % 2].weights;
            kb.cvt_rn_bf16x2_f32(w[pair + 1], w[pair])
        })
    })
}

fn mma_kernel(
    launch: &LaunchBinding,
    schedule: AttentionSchedule,
    offsets: [u32; 2],
) -> KernelBuilder {
    use AttentionSchedule::*;
    let (mut kb, storage) = declarations(launch, 2);
    let t = threads(&mut kb);
    let lane16 = kb.and_b32_imm(t.lane, 15);
    let lane8 = kb.and_b32_imm(t.lane, 7);
    let bit4 = kb.shr_u32_imm(t.lane, 4);
    let upper = kb.shr_u32_imm(t.lane, 3);
    let bit3 = kb.and_b32_imm(upper, 1);
    let col_qv = kb.shl_b32_imm(bit4, 4);
    let col_k = kb.shl_b32_imm(bit3, 4);
    let row_k = kb.mad_lo_u32_imm(bit4, 8, lane8);
    let tr = Transfers::start(&mut kb, &storage, &t, 2);
    let group = kb.shr_u32_imm(t.group, 1);
    let zero = kb.const_f32(0.0);
    let packed: [[_; 16]; 2] = from_fn(|_| from_fn(|_| kb.cvt_rn_bf16x2_f32(zero, zero)));
    let producer = kb.setp_eq_u32_imm(t.group, 0);
    kb.if_else(
        producer,
        |kb| tr.produce(kb, &storage),
        |kb| {
            let q_high = kb.add_u32_imm(tr.q, 2 * TILE);
            let first = kb.shl_b32_imm(group, 6);
            let warp_row = kb.mad_lo_u32_imm(t.warp, 16, first);
            let lane_row = kb.add_u32(warp_row, lane16);
            let bytes = kb.mul_lo_u32_imm(lane_row, 128);
            let q_offset = kb.add_u32(bytes, col_qv);
            let bits = kb.and_b32_imm(lane16, 7);
            let q_swizzle = kb.shl_b32_imm(bits, 4);
            let q_bases = [tr.q, q_high].map(|base| kb.add_u32(base, q_offset));
            let bytes = kb.mul_lo_u32_imm(row_k, 128);
            let k_offset = kb.add_u32(bytes, col_k);
            let bits = kb.and_b32_imm(lane8, 7);
            let k_swizzle = kb.shl_b32_imm(bits, 4);
            let bytes = kb.mul_lo_u32_imm(lane16, 128);
            let v_offset = kb.add_u32(bytes, col_qv);
            let query = kb.add_u32(tr.row, warp_row);
            let first = kb.add_u32(query, t.row);
            let rows = [first, kb.add_u32_imm(first, 8)];
            let state = [Row::new(kb), Row::new(kb)];
            let mut out: [[_; 8]; 2] = from_fn(|_| from_fn(|_| MmaAcc::zero(kb)));
            let q = q_bases.map(|base| {
                from_fn::<_, 4, _>(|i| {
                    let addr = offset(kb, base, i as u32 * 32);
                    let addr = kb.xor_b32(addr, q_swizzle);
                    kb.ldmatrix_x4_b16(addr)
                })
            });
            tr.consume(kb, |kb, key, [kl, kh, vl, vh], empty| {
                let mut dots: [_; 8] = from_fn(|_| MmaAcc::zero(kb));
                let prefetch = matches!(schedule, PrefetchKeys | StripeKeysAndValues);
                let columns = if matches!(schedule, StripeKeys | StripeKeysAndValues) {
                    [0, 2, 1, 3]
                } else {
                    [0, 1, 2, 3]
                };
                for (base, queries) in [kl, kh].into_iter().zip(q) {
                    let base = kb.add_u32(base, k_offset);
                    for (i, query) in queries.into_iter().enumerate() {
                        for pairs in columns.chunks(if prefetch { 2 } else { 1 }) {
                            let mut keys = [[tr.columns[0]; 4]; 2];
                            for (&pair, dest) in pairs.iter().zip(&mut keys) {
                                let addr = offset(kb, base, (pair * 2048 + i * 32) as u32);
                                let addr = kb.xor_b32(addr, k_swizzle);
                                *dest = kb.ldmatrix_x4_b16(addr);
                            }
                            for (&pair, [a, b, c, d]) in pairs.iter().zip(keys) {
                                dots[pair * 2].mma_bf16(kb, query, [a, b]);
                                dots[pair * 2 + 1].mma_bf16(kb, query, [c, d]);
                            }
                        }
                    }
                }
                let mut scores: Vec<_> = dots
                    .into_iter()
                    .flat_map(|dot| dot.regs())
                    .map(|x| kb.mul_f32_imm(x, 0.127_517_43))
                    .collect();
                let boundary = kb.setp_ge_u32(key, tr.row);
                kb.if_then(boundary, |kb| mask(kb, &mut scores, rows, key, t.col, true));
                let updates: [_; 2] = from_fn(|r| state[r].update(kb, &scores, r, true, offsets));
                let rescale = |kb: &mut KernelBuilder, tile: &mut MmaAcc| {
                    tile.scale_in_place_f32(kb, updates[0].alpha, updates[1].alpha)
                };
                let interleave = matches!(schedule, InterleaveValues | StripeKeysAndValues);
                let order = if interleave {
                    [(0, 0), (1, 0), (0, 1), (1, 1)]
                } else {
                    for tile in out.iter_mut().flatten() {
                        rescale(kb, tile);
                    }
                    [(0, 0), (0, 1), (1, 0), (1, 1)]
                };
                let weights = pack_weights(kb, &updates);
                let bases = [vl, vh].map(|base| kb.add_u32(base, v_offset));
                let columns = if schedule == StripeKeysAndValues {
                    columns
                } else {
                    [0, 1, 2, 3]
                };
                for (i, quad) in weights.into_iter().enumerate() {
                    for pair in columns {
                        let addresses =
                            bases.map(|base| offset(kb, base, (i * 2048 + pair * 32) as u32));
                        let values = addresses.map(|addr| {
                            let addr = kb.xor_b32(addr, q_swizzle);
                            kb.ldmatrix_x4_trans_b16(addr)
                        });
                        for (half, col) in order {
                            let tile = &mut out[half][pair * 2 + col];
                            if interleave && i == 0 {
                                rescale(kb, tile);
                            }
                            let v = values[half];
                            tile.mma_bf16(kb, quad, [v[2 * col], v[2 * col + 1]]);
                        }
                    }
                }
                empty.arrive_cta(kb);
                for (row, update) in state.iter().zip(updates) {
                    kb.assign_f32(row.max, update.max);
                }
            });
            let inv = state.map(|row| kb.rcp_approx_ftz_f32(row.sum));
            for (tiles, dst) in out.into_iter().zip(packed) {
                for (tile, pair) in tiles.into_iter().zip(dst.as_chunks::<2>().0) {
                    let regs = tile.regs();
                    let [a, b, c, d] = from_fn(|j| kb.mul_f32(regs[j], inv[j / 2]));
                    let lo = kb.cvt_rn_bf16x2_f32(b, a);
                    let hi = kb.cvt_rn_bf16x2_f32(d, c);
                    kb.assign_u32(pair[0], lo);
                    kb.assign_u32(pair[1], hi);
                }
            }
        },
    );
    // The full CTA must release Q before the consumers reuse it for the output.
    kb.bar_sync();
    let consumer = kb.setp_ne_u32_imm(t.group, 0);
    kb.if_then(consumer, |kb| {
        let low = kb.and_b32_imm(t.lane, 7);
        let matrix = kb.shr_u32_imm(t.lane, 3);
        let r = kb.and_b32_imm(matrix, 1);
        let c = kb.shr_u32_imm(matrix, 1);
        let row = kb.mad_lo_u32_imm(r, 8, low);
        let col = kb.mul_lo_u32_imm(c, 16);
        let first = kb.shl_b32_imm(group, 7);
        let first = kb.mad_lo_u32_imm(t.warp, 16, first);
        let row = kb.add_u32(first, row);
        for (row, regs) in [row, kb.add_u32_imm(row, 64)].into_iter().zip(packed) {
            let bytes = kb.mul_lo_u32_imm(row, 128);
            let bytes = kb.add_u32(bytes, col);
            let base = kb.add_u32(tr.q, bytes);
            let bits = kb.and_b32_imm(row, 7);
            let swizzle = kb.shl_b32_imm(bits, 4);
            for (i, &quad) in regs.as_chunks::<4>().0.iter().enumerate() {
                let addr = offset(kb, base, i as u32 * 32);
                let addr = kb.xor_b32(addr, swizzle);
                kb.stmatrix_x4_b16(addr, quad, false);
            }
        }
    });
    tr.store(&mut kb, &storage);
    kb
}

fn wgmma_kernel(launch: &LaunchBinding, slots: u32, reverse_rescale: bool) -> KernelBuilder {
    let (mut kb, storage) = declarations(launch, slots);
    let t = threads(&mut kb);
    let tr = Transfers::start(&mut kb, &storage, &t, slots);
    let columns: [_; 8] = from_fn(|i| if reverse_rescale { 7 - i } else { i });
    let producer = kb.setp_eq_u32_imm(t.group, 0);
    let consumer = |kb: &mut KernelBuilder, half: usize| {
        kb.setmaxnreg_inc(168);
        let lo = offset(kb, tr.q, half as u32 * 2 * TILE);
        let hi = kb.add_u32_imm(lo, TILE);
        let q = [lo, hi].map(|base| kb.gmma_smem_desc(base, SwizzleLayout::Xor128B));
        let row = kb.add_u32([tr.row, tr.bottom.unwrap()][half], t.row);
        let row = kb.mad_lo_u32_imm(t.warp, 16, row);
        let rows = [row, kb.add_u32_imm(row, 8)];
        let state = [Row::new(kb), Row::new(kb)];
        let mut out: [[_; 32]; 2] = from_fn(|_| from_fn(|_| kb.const_f32(0.0)));
        tr.consume(kb, |kb, key, [kl, kh, vl, vh], empty| {
            let k = [kl, kh].map(|base| kb.gmma_smem_desc(base, SwizzleLayout::Xor128B));
            let mut scores: [_; 32] = from_fn(|_| kb.const_f32(0.0));
            kb.wgmma_fence();
            for i in 0..8 {
                let [a, b] = [q[i / 4], k[i / 4]].map(|base| {
                    if i % 4 == 0 {
                        base
                    } else {
                        kb.gmma_desc_add_byte_offset(base, (i % 4) as u32 * 32)
                    }
                });
                kb.wgmma_ss_bf16_f32(&scores, a, b, i != 0).unwrap();
            }
            kb.wgmma_commit_group();
            kb.wgmma_wait_group(0);
            for x in &mut scores {
                *x = kb.mul_f32_imm(*x, 0.088_388_35);
            }
            mask(kb, &mut scores, rows, key, t.col, false);
            let updates = from_fn(|r| {
                let update = state[r].update(kb, &scores, r, false, [2, 1]);
                for col in columns {
                    let i = col * 4 + r * 2;
                    for regs in &out {
                        for &x in &regs[i..i + 2] {
                            kb.mul_f32_into(x, x, update.alpha);
                        }
                    }
                }
                update
            });
            let v = [vl, vh].map(|base| kb.gmma_smem_desc(base, SwizzleLayout::Xor128B));
            let weights = pack_weights(kb, &updates);
            kb.wgmma_fence();
            for (i, quad) in weights.into_iter().enumerate() {
                let descriptors = v.map(|base| {
                    if i == 0 {
                        base
                    } else {
                        kb.gmma_desc_add_byte_offset(base, i as u32 * 2048)
                    }
                });
                for (regs, desc) in out.iter().zip(descriptors) {
                    kb.wgmma_rs_bf16_f32_trans_b(regs, quad, desc, true)
                        .unwrap();
                }
            }
            kb.wgmma_commit_group();
            kb.wgmma_wait_group(0);
            empty.arrive_cta(kb);
            for (row, update) in state.iter().zip(updates) {
                kb.assign_f32(row.max, update.max);
            }
        });
        let inv = state.map(|row| kb.rcp_approx_ftz_f32(row.sum));
        for i in 0..8 {
            for regs in &mut out {
                for (j, x) in regs[4 * i..4 * i + 4].iter_mut().enumerate() {
                    *x = kb.mul_f32(*x, inv[j / 2]);
                }
            }
        }
        for (i, regs) in out.iter().enumerate() {
            emit_stmatrix_epilogue_64x64(kb, regs, &storage.output[2 * half + i], t.warp, t.lane);
        }
    };
    kb.if_else(
        producer,
        |kb| {
            kb.setmaxnreg_dec(40);
            tr.produce(kb, &storage);
        },
        |kb| {
            let top = kb.setp_eq_u32_imm(t.group, 1);
            kb.if_else(top, |kb| consumer(kb, 0), |kb| consumer(kb, 1));
        },
    );
    tr.store(&mut kb, &storage);
    kb
}

#[test]
fn blackwell_mma_schedules_certify_from_dsl_and_ptx() {
    use AttentionSchedule::*;
    let case = blackwell();
    let mut schedules = BTreeSet::new();
    for schedule in [
        Baseline,
        PrefetchKeys,
        StripeKeys,
        InterleaveValues,
        StripeKeysAndValues,
    ] {
        let ptx = sm120a::attention_schedule(schedule);
        assert_eq!(ptx == case.ptx, schedule == Baseline, "{schedule:?}");
        case.check_schedule(mma_kernel(&case.launch, schedule, [2, 1]), &ptx);
        assert!(schedules.insert(ptx), "duplicate schedule: {schedule:?}");
    }
}

#[test]
fn hopper_wgmma_schedules_certify_from_dsl_and_ptx() {
    let case = hopper();
    for reverse in [false, true] {
        let ptx = sm90a::attention_schedule(reverse);
        assert_eq!(ptx == case.ptx, !reverse);
        case.check_schedule(wgmma_kernel(&case.launch, 2, reverse), &ptx);
    }
}

#[test]
fn striped_attention_schedule_certifies_with_serialized_witness() {
    let case = blackwell();
    let ptx = sm120a::attention_schedule(AttentionSchedule::StripeKeysAndValues);
    let (spec, launch) = case.contract();
    let program = lift_ptx_to_core_program(&ptx, &launch).unwrap();
    let witness = synthesize_witness(&spec, &launch, &program).unwrap();
    let json = serde_json::to_string(&witness_to_json(&witness)).unwrap();
    let recovered = witness_from_json(&parse_proof_json(&json).unwrap()).unwrap();
    assert_eq!(recovered, witness);
    let (checked, bytes) = check_and_emit_certified_ptx(spec, launch, program, recovered).unwrap();
    let emitted =
        lift_ptx_to_core_program(std::str::from_utf8(&bytes).unwrap(), checked.launch()).unwrap();
    assert_eq!(&emitted, checked.program());
}

#[test]
fn rejects_swapped_head_and_batch_axes_in_owner_launch() {
    let mut case = blackwell();
    let ptx = sm120a::attention_schedule(AttentionSchedule::PrefetchKeys);
    let (spec, launch) = case.contract();
    let program = lift_ptx_to_core_program(&ptx, &launch).unwrap();
    let witness = synthesize_witness(&spec, &launch, &program).unwrap();
    case.launch.grid.swap(0, 1);
    let (spec, launch) = case.contract();
    let error = check_and_emit_certified_ptx(spec, launch, program, witness).unwrap_err();
    assert_eq!(error.verdict, RejectVerdict::Inconclusive);
    assert_eq!(error.code, RejectCode::WitnessMismatch);
}

#[test]
fn rejects_incorrect_query_transfer_size_in_witness() {
    let case = hopper();
    let (spec, launch) = case.contract();
    let program = lift_ptx_to_core_program(&sm90a::attention_schedule(true), &launch).unwrap();
    let mut witness = synthesize_witness(&spec, &launch, &program).unwrap();
    let KernelWitness::Attention(attention) = &mut witness else {
        panic!("expected attention witness");
    };
    assert_eq!(attention.q_tx_bytes, SLAB);
    attention.q_tx_bytes -= TILE;
    let error = check_and_emit_certified_ptx(spec, launch, program, witness).unwrap_err();
    assert_eq!(error.verdict, RejectVerdict::Fail);
    assert_eq!(error.code, RejectCode::MbarrierTxBytesMismatch);
}

#[test]
fn blackwell_certifies_reversed_butterfly_order() {
    // Both original schedules use [2, 1] in the maximum and sum reductions.
    let case = blackwell();
    let kb = mma_kernel(&case.launch, AttentionSchedule::Baseline, [1, 2]);
    let (json, ptx, _) = kb.finish_vkir_json().unwrap();
    assert_ne!(ptx, case.ptx);
    let (spec, launch, direct) = case.lower(&json);
    certify(spec, launch, direct);
}

#[test]
fn hopper_certifies_three_slot_kv_ring() {
    // The additional KV slab fits on Hopper. Only its launch footprint changes;
    // the owner math, legal shapes and error tolerance remain untouched.
    let mut case = hopper();
    case.launch.dynamic_smem_bytes += SLAB;
    let kb = wgmma_kernel(&case.launch, 3, false);
    let (json, _, static_bytes) = kb.finish_vkir_json().unwrap();
    case.launch.static_smem_bytes = static_bytes;
    let (spec, launch, direct) = case.lower(&json);
    certify(spec, launch, direct);
}
