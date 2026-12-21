#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]

//! Generated causal grouped-query attention: issue order, assembly and CPU experiments.

mod gqa;
mod sota_dsl;

use gqa::{AttentionSchedule, Control, SLAB, mma_kernel, wgmma_kernel};
use sota_dsl::{
    accumulator_id, assemble_without_spills, bf16_bytes, bf16_map, emitted_instructions, mma_base,
    output_values,
};
use std::collections::BTreeMap;
use verikernel::PtxPreview;
use verikernel_sim::ptx::parse_ptx;
use verikernel_sim::sim::{SimConfig, simulate_grid_with_tensor_maps};

fn pv_order_after_qk(ptx: &str, schedule: AttentionSchedule) -> Vec<[u32; 16]> {
    use AttentionSchedule::*;
    let insts = emitted_instructions(ptx);
    let (mma_positions, mma): (Vec<_>, Vec<_>) = insts
        .iter()
        .enumerate()
        .filter(|(_, i)| i.opcode == "mma")
        .unzip();
    assert_eq!(mma.len(), 128);
    // Eight resident query loads, then one or two prefetched key pairs.
    let loads = insts[..mma_positions[0]]
        .iter()
        .filter(|i| i.opcode == "ldmatrix")
        .count();
    assert_eq!(
        loads,
        if matches!(schedule, PrefetchKeys | StripeKeysAndValues) {
            10
        } else {
            9
        }
    );
    // The DSL allocates consecutive accumulators in logical column order.
    let order = if matches!(schedule, StripeKeys | StripeKeysAndValues) {
        [0, 1, 4, 5, 2, 3, 6, 7]
    } else {
        [0, 1, 2, 3, 4, 5, 6, 7]
    };
    for group in mma[..64].as_chunks::<8>().0 {
        let columns = group.map(mma_base);
        assert_eq!(columns, order.map(|column| mma_base(mma[0]) + 4 * column));
    }
    let rescaled = insts[..mma_positions[64]]
        .iter()
        .filter(|i| i.full_mnemonic() == "mul.rn.f32" && i.operands[0] == i.operands[1])
        .count();
    assert_eq!(
        rescaled,
        if matches!(schedule, InterleaveValues | StripeKeysAndValues) {
            4
        } else {
            64
        }
    );
    let base = mma_base(mma[64]);
    mma[64..]
        .as_chunks::<16>()
        .0
        .iter()
        .map(|group| {
            group.map(|inst| {
                let offset = mma_base(inst) - base;
                assert_eq!(offset % 4, 0);
                offset / 4
            })
        })
        .collect()
}

#[test]
fn sm120a_mma_schedules() {
    use AttentionSchedule::*;
    let sequential = [0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15];
    let interleaved = [0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15];
    let striped = [0, 8, 1, 9, 4, 12, 5, 13, 2, 10, 3, 11, 6, 14, 7, 15];
    for schedule in [
        Baseline,
        PrefetchKeys,
        StripeKeys,
        InterleaveValues,
        StripeKeysAndValues,
    ] {
        let preview = mma_kernel(Control::Original, schedule, [2, 1]);
        let expected = match schedule {
            InterleaveValues => interleaved,
            StripeKeysAndValues => striped,
            _ => sequential,
        };
        assert_eq!(
            pv_order_after_qk(preview.ptx_text(), schedule),
            [expected; 4],
            "{schedule:?}"
        );
    }
    // Unstripe only PV. QK order, prefetch and rescaling still match the
    // striped schedule, but all four groups of PV destinations must differ.
    let preview = mma_kernel(Control::SequentialPv, StripeKeysAndValues, [2, 1]);
    let observed = pv_order_after_qk(preview.ptx_text(), StripeKeysAndValues);
    assert_eq!(observed, [interleaved; 4]);
    assert_ne!(observed, [striped; 4]);
}

#[test]
fn sm90a_wgmma_schedules() {
    for reverse in [false, true] {
        let preview = wgmma_kernel(Control::Original, 2, reverse);
        let scaled: Vec<_> = emitted_instructions(preview.ptx_text())
            .iter()
            .filter(|i| i.full_mnemonic() == "mul.rn.f32" && i.operands[0] == i.operands[1])
            .map(|i| accumulator_id(&i.operands[0]))
            .collect();
        // Two consumer groups rescale 64 accumulators each, four per column.
        assert_eq!(scaled.len(), 128);
        for row in scaled.as_chunks::<32>().0 {
            assert!(
                row.iter()
                    .step_by(4)
                    .zip(row.iter().skip(4).step_by(4))
                    .all(|(a, b)| if reverse { a > b } else { a < b })
            );
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Arch {
    Blackwell,
    Hopper,
}

const ARCHES: [Arch; 2] = [Arch::Blackwell, Arch::Hopper];

impl Arch {
    fn kernel(self, control: Control) -> PtxPreview {
        match self {
            Self::Blackwell => mma_kernel(control, AttentionSchedule::Baseline, [2, 1]),
            Self::Hopper => wgmma_kernel(control, 2, false),
        }
    }
}

#[test]
fn flagship_assembles() {
    for (arch, target) in [(Arch::Blackwell, "sm_120a"), (Arch::Hopper, "sm_90a")] {
        let preview = arch.kernel(Control::Original);
        assemble_without_spills(target, preview.ptx_text());
    }
}

const D: usize = 128;
const S: usize = 128;
const HEADS: usize = 4;
const PLANE: usize = S * D;
const BUDGET: f64 = 0.05;

struct Inputs {
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
}

impl Inputs {
    fn zero() -> Self {
        Self {
            q: vec![0.0; HEADS * PLANE],
            k: vec![0.0; PLANE],
            v: vec![0.0; PLANE],
        }
    }

    fn simulate(&self, arch: Arch, control: Control) -> Vec<f64> {
        self.run(arch, arch.kernel(control), 2)
    }

    fn run(&self, arch: Arch, kernel: PtxPreview, slots: u32) -> Vec<f64> {
        let static_bytes = kernel.static_smem_bytes();
        let module = parse_ptx(kernel.ptx_text()).expect("parse GQA");
        let cfg = SimConfig {
            grid: match arch {
                Arch::Blackwell => [HEADS as u32, 1, 1],
                Arch::Hopper => [1, HEADS as u32, 1],
            },
            block: [384, 1, 1],
            smem_bytes: (static_bytes.next_multiple_of(1024) + (1 + slots) * SLAB) as usize,
            buffers: BTreeMap::from([
                ("q".into(), bf16_bytes(&self.q)),
                ("k".into(), bf16_bytes(&self.k)),
                ("v".into(), bf16_bytes(&self.v)),
                ("out".into(), vec![0xff; HEADS * PLANE * 2]),
            ]),
            scalars: BTreeMap::from([("seq_len".into(), S as u64)]),
            max_steps_per_cta: 20_000,
            ..Default::default()
        };
        let map = |name, heads| bf16_map(name, [D, S, heads, 1], [64, 64, 1, 1]);
        let maps = BTreeMap::from([
            ("tmap_q".into(), map("q", HEADS)),
            ("tmap_k".into(), map("k", 1)),
            ("tmap_v".into(), map("v", 1)),
            ("tmap_o".into(), map("out", HEADS)),
        ]);
        let result =
            simulate_grid_with_tensor_maps(&module, "gqa", &cfg, &maps).expect("simulate GQA");
        output_values(&result.buffers["out"], HEADS * PLANE)
    }
}

#[test]
fn every_causal_prefix_mean_distinguishes_missing_mask_and_skipped_kv_tile() {
    // Equal scores: key 0 is an impulse; the second tile reverses the sign.
    let mut inputs = Inputs::zero();
    inputs.v[..D].fill(0.5);
    inputs.v[64 * D..].fill(-0.5);
    let mean = |n: usize| (0.5 - 0.5 * n.saturating_sub(64) as f64) / n as f64;
    for arch in ARCHES {
        let baseline = inputs.simulate(arch, Control::Original);
        for (i, &value) in baseline.iter().enumerate() {
            let expected = mean((i / D) % S + 1);
            assert!(
                (value - expected).abs() <= BUDGET,
                "{arch:?} out[{i}] = {value}, expected {expected}"
            );
        }
        let unmasked = inputs.simulate(arch, Control::OmitDiagonalMask);
        let skipped = inputs.simulate(arch, Control::SkipSecondKvTile);
        for head in 0..HEADS {
            let first = head * PLANE;
            let last = first + (S - 1) * D;
            assert_eq!(baseline[first], 0.5);
            assert_eq!(unmasked[first], 0.5 / 64.0);
            assert!((unmasked[first] - mean(1)).abs() > BUDGET);
            assert_eq!(skipped[last], mean(64));
            assert!((skipped[last] - mean(S)).abs() > BUDGET);
        }
    }
}

#[test]
fn swapped_pv_fragment_changes_only_the_targeted_half_of_row_zero() {
    for arch in ARCHES {
        let mut inputs = Inputs::zero();
        // Blackwell swaps V keys 0 and 8. Hopper swaps the weights of rows
        // 0 and 8 for keys 0..8 without exchanging their denominators.
        let key = if arch == Arch::Hopper { 1 } else { 0 };
        inputs.v[key * D..(key + 1) * D].fill(0.5);
        let baseline = inputs.simulate(arch, Control::Original);
        let swapped = inputs.simulate(arch, Control::SwapPvFragment);
        let expected = if key == 0 { 0.5 } else { 0.0 };
        for head in 0..HEADS {
            let first = head * PLANE;
            let affected = if arch == Arch::Hopper { 64 } else { 8 };
            for dim in 0..D {
                assert_eq!(baseline[first + dim], expected);
                let value = if dim < affected {
                    0.5 - expected
                } else {
                    expected
                };
                assert_eq!(swapped[first + dim], value, "{arch:?} dim {dim}");
            }
            assert!((swapped[first] - expected).abs() > BUDGET);
            if arch == Arch::Hopper {
                assert!((baseline[first + 8 * D] - 0.5 / 9.0).abs() < 0.001);
                assert_eq!(swapped[first + 8 * D], 0.0);
            }
        }
    }
}

#[test]
fn missing_first_qk_slice_turns_two_opposite_scores_into_equal_weights() {
    let mut inputs = Inputs::zero();
    for plane in inputs.q.as_chunks_mut::<PLANE>().0 {
        plane[D..D + 16].fill(0.5);
    }
    inputs.k[..16].fill(0.5);
    inputs.k[D..D + 16].fill(-0.5);
    inputs.v[0] = 0.5;
    inputs.v[D] = -0.5;
    let score = 16.0 * 0.25 / (D as f64).sqrt();
    let expected = 0.5 * score.tanh();
    for arch in ARCHES {
        let baseline = inputs.simulate(arch, Control::Original);
        let missing = inputs.simulate(arch, Control::OmitFirstQk);
        for head in 0..HEADS {
            let row = head * PLANE + D;
            assert!(
                (baseline[row] - expected).abs() < 0.001,
                "{arch:?} {} vs {expected}",
                baseline[row]
            );
            assert_eq!(missing[row], 0.0);
            assert!((missing[row] - expected).abs() > BUDGET);
        }
    }
}

#[test]
fn alternate_schedules_match_grouped_two_tile_softmax() {
    let mut inputs = Inputs::zero();
    let queries = [0.5, -0.5, 0.25, -0.25];
    for (plane, q) in inputs.q.as_chunks_mut::<PLANE>().0.iter_mut().zip(queries) {
        plane.fill(q);
    }
    inputs.k[..64 * D].fill(0.5);
    inputs.v[..64 * D].fill(0.5);
    inputs.v[64 * D..].fill(-0.5);
    let striped = mma_kernel(
        Control::Original,
        AttentionSchedule::StripeKeysAndValues,
        [1, 2],
    );
    let reversed = wgmma_kernel(Control::Original, 3, true);
    for (arch, kernel, slots) in [(Arch::Blackwell, striped, 2), (Arch::Hopper, reversed, 3)] {
        let actual = inputs.run(arch, kernel, slots);
        for (head, q) in queries.into_iter().enumerate() {
            // Each visible key in the first tile has the same nonzero score;
            // later keys have score zero. The heads share K and V, not Q.
            let weight = (f64::from(q) * 0.5 * (D as f64).sqrt()).exp();
            for row in 0..S {
                let first = (row + 1).min(64) as f64 * weight;
                let second = (row + 1).saturating_sub(64) as f64;
                let expected = 0.5 * (first - second) / (first + second);
                let base = head * PLANE + row * D;
                for &value in &actual[base..base + D] {
                    assert!(
                        (value - expected).abs() <= BUDGET,
                        "{arch:?} head {head}, row {row}: {value} vs {expected}"
                    );
                }
            }
        }
    }
}
