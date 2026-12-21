#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]

//! Exercise the real metadata planner, graph, checked PTX and independent
//! exact reference together, including live page zero and null slot zero.

#[path = "replay/catalog.rs"]
mod catalog;
#[path = "replay/dispatch.rs"]
mod dispatch;
#[path = "replay/execution.rs"]
mod execution;
#[path = "replay/hybrid.rs"]
mod hybrid;
#[path = "../../model-package/tests/support/speculative.rs"]
mod speculative;

use execution::{Buffers, count, execute};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use veriengine::model::{ModelPackage, StepBatch, StepInputs};
use veriengine_model_package_template::{
    BUF_LOGITS_OUT, KV_STATE_NAME, REC_STATE_NAME, ToyKernelBundle, ToyModelConfig,
    ToyModelPackage, ToyOracle, ToyWeights, pack_page_tables,
};

const FRAME: usize = 4096 / 4;

fn packed(cfg: &ToyModelConfig, first: u32, second: u32, na: u32, nb: u32) -> StepBatch {
    let positions: Vec<_> = (first..first + na)
        .chain(second..second + nb)
        .chain([0])
        .collect();
    let seqs = (0..na)
        .map(|_| 0)
        .chain((0..nb).map(|_| 1))
        .chain([2])
        .collect();
    let tokens = positions
        .iter()
        .enumerate()
        .map(|(i, p)| (p * 3 + u32::try_from(i).unwrap() * 7 + 1) % 64)
        .collect();
    let table = pack_page_tables(
        &[&[0, 5, 1, 7], &[2, 6], &[3]],
        usize::try_from(cfg.max_pages_per_seq()).unwrap(),
    );
    StepBatch {
        tokens,
        positions,
        token_seq_indices: seqs,
        seq_lens: vec![first + na, second + nb, 1],
        query_lens: vec![na, nb, 1],
        page_tables: BTreeMap::from([(KV_STATE_NAME.to_owned(), table)]),
        slot_ids: BTreeMap::from([(REC_STATE_NAME.to_owned(), vec![1, 2, 0])]),
        seq_media_spans: vec![],
        seq_custom_inputs: vec![],
    }
}

fn frame_elements(cfg: &ToyModelConfig) -> usize {
    (usize::try_from(cfg.tokens_per_page).unwrap() * 64).next_multiple_of(FRAME)
}

fn memory(graph: &Value, weights: &ToyWeights, vars: &[usize], cfg: &ToyModelConfig) -> Buffers {
    let mut data: Buffers = graph["buffers"]
        .as_array()
        .unwrap()
        .iter()
        .map(|b| {
            let values = match b["name"].as_str().unwrap() {
                "lm_head_src" => weights.lm_head_raw.clone(),
                "embed_w" => weights.embed.clone(),
                "l0_qkv_w" => [&weights.l0_wq[..], &weights.l0_wk, &weights.l0_wv].concat(),
                "l0_o_w" => weights.l0_wo.clone(),
                "l1_in_w" => weights.l1_win.clone(),
                "l1_out_w" => weights.l1_wout.clone(),
                _ => vec![f32::NAN; count(b, vars)],
            };
            assert_eq!(values.len(), count(b, vars));
            values
        })
        .collect();
    data.push(vec![-0.0; frame_elements(cfg) * 8]);
    data.push(vec![0.; FRAME * 4]);
    data
}

fn frame(before: &[Vec<f32>], after: &[Vec<f32>], batch: &StepBatch, cfg: &ToyModelConfig) {
    let per_page = usize::try_from(cfg.tokens_per_page).unwrap();
    let width = usize::try_from(cfg.max_pages_per_seq()).unwrap();
    let mut changed = BTreeSet::new();
    for (&s, &p) in batch.token_seq_indices.iter().zip(&batch.positions) {
        let pos = usize::try_from(p).unwrap();
        let page =
            batch.page_tables[KV_STATE_NAME][usize::try_from(s).unwrap() * width + pos / per_page];
        let start = usize::try_from(page).unwrap() * frame_elements(cfg) + (pos % per_page) * 64;
        changed.extend(start..start + 64);
    }
    for (i, (a, b)) in before[0].iter().zip(&after[0]).enumerate() {
        if changed.contains(&i) {
            assert!(b.is_finite());
        } else {
            assert_eq!(a.to_bits(), b.to_bits(), "unexpected page write at {i}");
        }
    }
    for (i, (a, b)) in before[1].iter().zip(&after[1]).enumerate() {
        let slot = u32::try_from(i / FRAME).unwrap();
        if slot == 0 || !batch.slot_ids[REC_STATE_NAME].contains(&slot) || i % FRAME >= 32 {
            assert_eq!(a.to_bits(), b.to_bits(), "unexpected slot write at {i}");
        } else {
            assert!(b.is_finite());
        }
    }
}

fn dimensions(graph: &Value, inputs: &StepInputs) -> Vec<usize> {
    graph["vars"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| {
            let n = inputs.vars[v["name"].as_str().unwrap()];
            assert!((v["min"].as_u64().unwrap()..=v["max"].as_u64().unwrap()).contains(&n));
            usize::try_from(n).unwrap()
        })
        .collect()
}

fn replay(cfg: ToyModelConfig, batches: impl IntoIterator<Item = StepBatch>) {
    let entries = catalog::entries();
    let pkg = ToyModelPackage::try_new(cfg.clone(), ToyKernelBundle::certified("sm_120").unwrap())
        .unwrap();
    let weights = ToyWeights::deterministic(&cfg);
    let mut oracle = ToyOracle::new(cfg.clone(), weights.clone());
    let verified = veriengine::step::verify(pkg.reference_graph()).unwrap();
    let graph = serde_json::to_value(verified.graph()).unwrap();
    let buffers = graph["buffers"].as_array().unwrap();
    let state = buffers.len();
    let output = buffers
        .iter()
        .position(|b| b["name"] == BUF_LOGITS_OUT)
        .unwrap();
    let mut mem = Buffers::new();
    for batch in batches {
        let mut inputs = StepInputs::default();
        let dispatch = pkg.plan_step(&batch, &mut inputs);
        assert_eq!(graph["programs"][2]["name"], dispatch.program_name);
        let vars = dimensions(&graph, &inputs);
        if mem.is_empty() {
            mem = memory(&graph, &weights, &vars, &cfg);
            execute(&graph, true, entries, &vars, &mut mem);
        }
        for (i, b) in buffers.iter().enumerate() {
            if b["kind"] == "Workspace" || i == output {
                mem[i] = vec![f32::NAN; count(b, &vars)];
            }
        }
        let prior = mem[state..].to_vec();
        execute(&graph, false, entries, &vars, &mut mem);
        frame(&prior, &mem[state..], &batch, &cfg);
        let expected = oracle.forward_step(&batch);
        assert_eq!(mem[output].len(), expected.len());
        let mut max_error = 0.0f32;
        for (a, b) in mem[output].iter().zip(&expected) {
            assert!(a.is_finite() && b.is_finite());
            max_error = max_error.max((a - b).abs());
        }
        eprintln!(
            "{} logits, maximum absolute error {max_error:e}",
            expected.len()
        );
        assert!(max_error < 1e-5);
    }
}

#[test]
fn checked_ptx_tracks_the_oracle_and_preserves_the_frame() {
    let cfg = ToyModelConfig::default();
    let steps = [
        packed(&cfg, 0, 0, 10, 3),
        packed(&cfg, 10, 3, 8, 6),
        packed(&cfg, 18, 9, 1, 1),
    ];
    replay(cfg, steps);
}

#[test]
fn single_page_rows_and_singleton_dimensions_follow_the_oracle() {
    for (vocab_size, tokens_per_page, max_context_tokens) in [(1, 1, 1), (7, 1, 8), (31, 5, 31)] {
        let cfg = ToyModelConfig {
            vocab_size,
            max_context_tokens,
            tokens_per_page,
            max_batch_tokens: 1,
            max_batch_seqs: 1,
            ..Default::default()
        };
        let width = usize::try_from(cfg.max_pages_per_seq()).unwrap();
        let table = [0, 7, 2, 6, 5, 1, 4, 3][..width].to_vec();
        let batches = (0..u32::try_from(max_context_tokens).unwrap()).map(|i| StepBatch {
            tokens: vec![vocab_size - 1 - i % vocab_size],
            positions: vec![i],
            token_seq_indices: vec![0],
            seq_lens: vec![i + 1],
            query_lens: vec![1],
            page_tables: BTreeMap::from([(KV_STATE_NAME.to_owned(), table.clone())]),
            slot_ids: BTreeMap::from([(REC_STATE_NAME.to_owned(), vec![1])]),
            seq_media_spans: vec![],
            seq_custom_inputs: vec![],
        });
        replay(cfg, batches);
    }
}

#[test]
fn full_context_and_partial_final_page_use_the_physical_stride() {
    for (max_context_tokens, tokens_per_page, derive_head_scale) in [(128, 16, 0.5), (65, 19, 1.)] {
        let cfg = ToyModelConfig {
            max_context_tokens,
            tokens_per_page,
            max_batch_tokens: 64,
            derive_head_scale,
            ..Default::default()
        };
        let width = usize::try_from(cfg.max_pages_per_seq()).unwrap();
        let table = [2, 0, 6, 7, 4, 5, 1, 3][..width].to_vec();
        let end = u32::try_from(max_context_tokens).unwrap();
        let steps = [(0, 64), (64, end)].map(|(start, stop)| StepBatch {
            tokens: (start..stop).map(|i| (i * 17 + 3) % 64).collect(),
            positions: (start..stop).collect(),
            token_seq_indices: vec![0; usize::try_from(stop - start).unwrap()],
            seq_lens: vec![stop],
            query_lens: vec![stop - start],
            page_tables: BTreeMap::from([(KV_STATE_NAME.to_owned(), table.clone())]),
            slot_ids: BTreeMap::from([(REC_STATE_NAME.to_owned(), vec![2])]),
            seq_media_spans: vec![],
            seq_custom_inputs: vec![],
        });
        replay(cfg, steps);
    }
}
