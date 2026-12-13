//! Checkpoint weight binding declarations and deterministic `.safetensors` fixture generator.

use std::collections::BTreeMap;
use std::path::Path;

use makos::Diagnostic;
use makos::step::DType;
use makos::weights::{ShardAxis, WeightBind, WeightBindings, WeightShard, write_safetensors};

use crate::config::ToyModelConfig;

/// Deterministic in-memory copy of all Toy model weights (shared by fixture writer & exact oracle).
#[derive(Clone, Debug)]
pub struct ToyWeights {
    /// `[vocab_size, hidden_size]`
    pub embed: Vec<f32>,
    /// `[hidden_size, hidden_size]`
    pub l0_wq: Vec<f32>,
    /// `[hidden_size, hidden_size]`
    pub l0_wk: Vec<f32>,
    /// `[hidden_size, hidden_size]`
    pub l0_wv: Vec<f32>,
    /// `[hidden_size, hidden_size]`
    pub l0_wo: Vec<f32>,
    /// `[2 * hidden_size, hidden_size]`
    pub l1_win: Vec<f32>,
    /// `[hidden_size, hidden_size]`
    pub l1_wout: Vec<f32>,
    /// Raw checkpoint tensor `[vocab_size, hidden_size]` (scaled by `derive_head_scale` in `Derive`).
    pub lm_head_raw: Vec<f32>,
}

impl ToyWeights {
    /// Generates deterministic, exact dyadic-fraction weights for `cfg`.
    pub fn deterministic(cfg: &ToyModelConfig) -> Self {
        let v = cfg.vocab_size as usize;
        let d = cfg.hidden_size as usize;
        Self {
            embed: gen_matrix(v, d, 11),
            l0_wq: gen_matrix(d, d, 23),
            l0_wk: gen_matrix(d, d, 37),
            l0_wv: gen_matrix(d, d, 53),
            l0_wo: gen_matrix(d, d, 71),
            l1_win: gen_matrix(2 * d, d, 89),
            l1_wout: gen_matrix(d, d, 107),
            lm_head_raw: gen_matrix(v, d, 131),
        }
    }

    /// Writes a standard HuggingFace `.safetensors` file to `path` for direct `SafetensorsDir` loading.
    pub fn write_safetensors_file(
        &self,
        cfg: &ToyModelConfig,
        path: impl AsRef<Path>,
    ) -> Result<(), Diagnostic> {
        let v = u64::from(cfg.vocab_size);
        let d = u64::from(cfg.hidden_size);
        let mut tensors = BTreeMap::new();
        tensors.insert(
            "model.embed.weight".to_owned(),
            (DType::F32, vec![v, d], f32_to_le_bytes(&self.embed)),
        );
        tensors.insert(
            "model.layers.0.attn.w_q.weight".to_owned(),
            (DType::F32, vec![d, d], f32_to_le_bytes(&self.l0_wq)),
        );
        tensors.insert(
            "model.layers.0.attn.w_k.weight".to_owned(),
            (DType::F32, vec![d, d], f32_to_le_bytes(&self.l0_wk)),
        );
        tensors.insert(
            "model.layers.0.attn.w_v.weight".to_owned(),
            (DType::F32, vec![d, d], f32_to_le_bytes(&self.l0_wv)),
        );
        tensors.insert(
            "model.layers.0.attn.w_o.weight".to_owned(),
            (DType::F32, vec![d, d], f32_to_le_bytes(&self.l0_wo)),
        );
        tensors.insert(
            "model.layers.1.rec.w_in.weight".to_owned(),
            (DType::F32, vec![2 * d, d], f32_to_le_bytes(&self.l1_win)),
        );
        tensors.insert(
            "model.layers.1.rec.w_out.weight".to_owned(),
            (DType::F32, vec![d, d], f32_to_le_bytes(&self.l1_wout)),
        );
        tensors.insert(
            "lm_head.weight".to_owned(),
            (DType::F32, vec![v, d], f32_to_le_bytes(&self.lm_head_raw)),
        );
        write_safetensors(path, &tensors)
    }
}

/// Declarative group-sharded QKV weight binding concatenating `[w_q, w_k, w_v]` along axis 0.
///
/// Uses `WeightShard { group: "tp", axis: ShardAxis::Row }` from day one so single-GPU runs
/// (`topology.groups["tp"] = 1`, `RankAssignment::single_gpu()`) and multi-GPU TP share one loader.
pub fn l0_qkv_weight_bind() -> WeightBind {
    let tp_row = Some(WeightShard {
        group: "tp".to_owned(),
        axis: ShardAxis::Row,
    });
    WeightBind::Concat {
        sources: vec![
            WeightBind::Tensor {
                source_name: "model.layers.0.attn.w_q.weight".to_owned(),
                shard: tp_row.clone(),
            },
            WeightBind::Tensor {
                source_name: "model.layers.0.attn.w_k.weight".to_owned(),
                shard: tp_row.clone(),
            },
            WeightBind::Tensor {
                source_name: "model.layers.0.attn.w_v.weight".to_owned(),
                shard: tp_row,
            },
        ],
        axis: 0,
    }
}

/// External checkpoint weight bindings for every `Weight(External)` and `Staging` buffer in
/// the Toy `StepGraph`.
pub fn toy_weight_bindings() -> WeightBindings {
    WeightBindings::new()
        .bind("lm_head_src", WeightBind::tensor("lm_head.weight"))
        .bind("embed_w", WeightBind::tensor("model.embed.weight"))
        .bind("l0_qkv_w", l0_qkv_weight_bind())
        .bind(
            "l0_o_w",
            WeightBind::tensor("model.layers.0.attn.w_o.weight"),
        )
        .bind(
            "l1_in_w",
            WeightBind::tensor("model.layers.1.rec.w_in.weight"),
        )
        .bind(
            "l1_out_w",
            WeightBind::tensor("model.layers.1.rec.w_out.weight"),
        )
}

/// Deterministic dyadic-fraction matrix values in `[-0.25, +0.21875]` keeping activations well-scaled.
fn gen_matrix(rows: usize, cols: usize, seed: u64) -> Vec<f32> {
    let mut out = Vec::with_capacity(rows * cols);
    for r in 0..rows {
        for c in 0..cols {
            let idx = (r * cols + c) as u64;
            let mixed = idx
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(seed.wrapping_mul(1_442_695_040_888_963_407));
            let bucket = ((mixed >> 32) % 16) as i32 - 8;
            out.push((bucket as f32) * 0.03125);
        }
    }
    out
}

fn f32_to_le_bytes(vals: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    bytes
}
