//! Pure-CPU standalone [`ModelPackage`] contract bridging independent model packages
//! with the model-agnostic shared runtime and verification harness.

use std::collections::BTreeMap;
use std::sync::Arc;

use serde::{Deserialize, Deserializer, Serialize, Serializer};
use veriengine_pool::{MediaSpan, StateSpec};
use veriengine_step::{
    BufferKind, DType, StateKind, StepGraph, VerifiedStepGraph, WeightOrigin, graph_ir,
};
use veriengine_weights::{WeightBind, WeightBindings};

mod wire_arc_custom_inputs {
    use super::*;

    type CustomInputMap = BTreeMap<String, Vec<u8>>;

    pub(super) fn serialize<S: Serializer>(
        items: &[Arc<CustomInputMap>],
        ser: S,
    ) -> Result<S::Ok, S::Error> {
        let refs: Vec<&CustomInputMap> = items.iter().map(Arc::as_ref).collect();
        refs.serialize(ser)
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(
        de: D,
    ) -> Result<Vec<Arc<CustomInputMap>>, D::Error> {
        let raw = Vec::<CustomInputMap>::deserialize(de)?;
        Ok(raw.into_iter().map(Arc::new).collect())
    }
}

use crate::bindings::ServingBindings;
use crate::types::Capabilities;

/// Declarative specification of one resident weight or load-time staging buffer.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WeightSpec {
    pub dtype: DType,
    pub size_bytes: u64,
    pub bind: Option<WeightBind>,
}

/// Complete weight and load-time staging plan derived from a [`VerifiedStepGraph`] paired with
/// external [`WeightBindings`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct WeightPlan {
    /// Persistent resident weight buffers (`BufferKind::Weight`).
    pub weights: BTreeMap<String, WeightSpec>,
    /// Temporary load-time staging buffers (`BufferKind::Staging`, freed immediately after `Init`).
    pub stagings: BTreeMap<String, WeightSpec>,
}

impl WeightPlan {
    /// Derives the canonical [`WeightPlan`] from `verified` and `bindings`.
    pub fn from_verified(verified: &VerifiedStepGraph, bindings: &WeightBindings) -> Self {
        let graph = graph_ir(verified.graph());
        let mut weights = BTreeMap::new();
        let mut stagings = BTreeMap::new();

        for decl in &graph.buffers {
            let size_bytes = decl.max_bytes(&graph.vars).unwrap_or(0);
            match decl.kind {
                BufferKind::Weight { origin } => {
                    let bind =
                        if matches!(origin, WeightOrigin::External | WeightOrigin::HostMapped) {
                            bindings.get(&decl.name).cloned()
                        } else {
                            None
                        };
                    weights.insert(
                        decl.name.clone(),
                        WeightSpec {
                            dtype: decl.dtype,
                            size_bytes,
                            bind,
                        },
                    );
                }
                BufferKind::Staging => {
                    stagings.insert(
                        decl.name.clone(),
                        WeightSpec {
                            dtype: decl.dtype,
                            size_bytes,
                            bind: bindings.get(&decl.name).cloned(),
                        },
                    );
                }
                _ => {}
            }
        }

        Self { weights, stagings }
    }
}

/// Host-side batch metadata handed to [`ModelPackage::plan_step`] before GPU enqueue.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StepBatch {
    /// Flat active token sequence fed into this step (`len == active_tokens`).
    pub tokens: Vec<u32>,
    /// Absolute logical position for each active token (`len == active_tokens`).
    pub positions: Vec<u32>,
    /// Sequence index `0..seqs` owning each active token (`len == active_tokens`).
    pub token_seq_indices: Vec<u32>,
    /// Total logical length (including tokens produced in this step) for each active sequence.
    pub seq_lens: Vec<u32>,
    /// Number of query tokens processed in this step for each active sequence.
    pub query_lens: Vec<u32>,
    /// Flattened page tables keyed by declared paged state name.
    pub page_tables: BTreeMap<String, Vec<u32>>,
    /// Per-sequence slot IDs keyed by declared `PerSeq` state name (`0` = reserved null slot).
    pub slot_ids: BTreeMap<String, Vec<u32>>,
    /// Optional per-sequence multimodal content spans aligned to each sequence's prompt positions
    /// (empty when all sequences in the step are text-only).
    #[serde(default)]
    pub seq_media_spans: Vec<Vec<MediaSpan>>,
    /// Optional per-sequence opaque custom byte payloads forwarded from [`crate::QueuedRequest`]
    /// for model-defined `InputRole::Custom` staging inside [`ModelPackage::plan_step`].
    #[serde(default, with = "wire_arc_custom_inputs")]
    pub seq_custom_inputs: Vec<Arc<BTreeMap<String, Vec<u8>>>>,
}

/// Named runtime variables and host byte payloads populated by [`ModelPackage::plan_step`].
#[derive(Clone, Debug, Default)]
pub struct StepInputs {
    /// Dynamic scalar variable assignments (`1..=var.max`).
    pub vars: BTreeMap<String, u64>,
    /// Raw little-endian byte payloads keyed by declared `Io(In | InOut)` buffer name.
    pub buffers: BTreeMap<String, Vec<u8>>,
    /// Recycled byte-buffer storage retained across [`StepInputs::clear`] calls so steady-state
    /// decode steps reuse existing heap capacities without reallocating every step.
    recycled_buffers: Vec<Vec<u8>>,
}

impl PartialEq for StepInputs {
    fn eq(&self, other: &Self) -> bool {
        self.vars == other.vars && self.buffers == other.buffers
    }
}

impl Eq for StepInputs {}

impl StepInputs {
    /// Clears all variables and input buffer payloads while retaining buffer heap allocations
    /// for subsequent steps.
    pub fn clear(&mut self) {
        self.vars.clear();
        for (_, mut buf) in std::mem::take(&mut self.buffers) {
            buf.clear();
            self.recycled_buffers.push(buf);
        }
    }

    fn take_recycled_buffer(&mut self, min_bytes: usize) -> Vec<u8> {
        let best_idx = self
            .recycled_buffers
            .iter()
            .enumerate()
            .filter(|(_, b)| b.capacity() >= min_bytes)
            .min_by_key(|(_, b)| b.capacity())
            .map(|(i, _)| i);
        let mut buf = match best_idx {
            Some(idx) => self.recycled_buffers.swap_remove(idx),
            None => self.recycled_buffers.pop().unwrap_or_default(),
        };
        buf.clear();
        if buf.capacity() < min_bytes {
            buf.reserve(min_bytes);
        }
        buf
    }

    /// Sets a dynamic scalar variable value.
    pub fn set_var(&mut self, name: impl Into<String>, value: u64) {
        self.vars.insert(name.into(), value);
    }

    /// Encodes a slice of `u32` values into little-endian bytes for input buffer `name`.
    pub fn set_u32_slice(&mut self, name: impl Into<String>, values: &[u32]) {
        let mut bytes = self.take_recycled_buffer(values.len().saturating_mul(4));
        for &v in values {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.buffers.insert(name.into(), bytes);
    }

    /// Encodes a slice of `f32` values into little-endian bytes for input buffer `name`.
    pub fn set_f32_slice(&mut self, name: impl Into<String>, values: &[f32]) {
        let mut bytes = self.take_recycled_buffer(values.len().saturating_mul(4));
        for &v in values {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.buffers.insert(name.into(), bytes);
    }

    /// Inserts raw bytes for input buffer `name`.
    pub fn set_bytes(&mut self, name: impl Into<String>, bytes: Vec<u8>) {
        self.buffers.insert(name.into(), bytes);
    }
}

/// Program selection returned by [`ModelPackage::plan_step`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StepDispatch {
    /// Declared `ProgramKind::Step` name inside the active graph.
    pub program_name: String,
}

impl StepDispatch {
    /// Selects `program_name` inside the active graph.
    #[must_use]
    pub fn program(program_name: impl Into<String>) -> Self {
        Self {
            program_name: program_name.into(),
        }
    }
}

/// Derives canonical [`StateSpec`] descriptors directly from a [`StepGraph`]'s `states`.
#[must_use]
pub fn state_specs_from_graph(graph: &StepGraph) -> Vec<StateSpec> {
    graph_ir(graph)
        .states
        .iter()
        .map(|decl| match decl.kind {
            StateKind::Paged {
                bytes_per_token,
                tokens_per_page,
            } => StateSpec::Paged {
                name: decl.name.clone(),
                bytes_per_token,
                tokens_per_page,
            },
            StateKind::PerSeq { bytes_per_seq } => StateSpec::PerSeq {
                name: decl.name.clone(),
                bytes_per_seq,
            },
        })
        .collect()
}

/// Packs per-sequence page tables into a contiguous `[seqs, max_pages_per_seq]` buffer,
/// zero-padding shorter tables and truncating tables exceeding `max_pages_per_seq`.
#[must_use]
pub fn pack_page_tables(tables: &[&[u32]], max_pages_per_seq: usize) -> Vec<u32> {
    let mut flat = vec![0u32; tables.len() * max_pages_per_seq];
    for (seq_idx, pt) in tables.iter().enumerate() {
        let count = pt.len().min(max_pages_per_seq);
        flat[seq_idx * max_pages_per_seq..seq_idx * max_pages_per_seq + count]
            .copy_from_slice(&pt[..count]);
    }
    flat
}

/// Core pure-CPU contract implemented by every standalone model package.
pub trait ModelPackage: Send + Sync {
    /// Stable model package identifier (typically `env!("CARGO_PKG_NAME")`) used to bind
    /// profile manifests to their owning standalone model package.
    fn package_id(&self) -> &str;

    /// Advertised northbound engine capabilities (sampling, logprobs, max context, parser hint).
    fn capabilities(&self) -> Capabilities;

    /// External serving-role bindings mapping `StepGraph` buffers and programs to serving roles.
    fn serving_bindings(&self) -> ServingBindings;

    /// External checkpoint weight bindings mapping `Weight(External)` and `Staging` buffers to
    /// safetensors/checkpoint source expressions.
    fn weight_bindings(&self) -> WeightBindings;

    /// Returns the package's conservative pure-data reference [`StepGraph`].
    ///
    /// Declare distinct execution modes (such as prefill vs decode) as separate
    /// `ProgramKind::Step` programs inside this single graph; persistent state specs are derived
    /// directly from `graph.states`.
    fn reference_graph(&self) -> StepGraph;

    /// Host-side dynamic control flow selecting the active step program and staging inputs.
    fn plan_step(&self, batch: &StepBatch, out: &mut StepInputs) -> StepDispatch;
}

#[cfg(test)]
mod tests {
    use veriengine_step::{Access, DimExpr, KernelArg, ModuleKind, StepBuilder};

    use super::*;

    #[test]
    fn weight_plan_derives_weights_and_stagings_from_verified_graph() {
        let sha: String = std::iter::repeat_n('e', 64).collect();
        let mut g = StepBuilder::new();
        let n_tok = g.var("n_tok", 16);
        let in_a = g.input("in_a", DType::U32, [DimExpr::var(n_tok)]);
        let src_raw = g.staging("src_raw", DType::F32, [64]);
        let w_derived = g.weight_derived("w_derived", DType::F32, [64]);
        let out_z = g.output(
            "out_z",
            DType::F32,
            [DimExpr::var(n_tok), DimExpr::Const(8)],
        );
        let m0 = g.module("m0", sha, "blobs/m0.cubin", ModuleKind::Cubin, "sm_120");
        let copy_w = g.op("copy_w", |op| {
            let s = op.buf("s", DType::F32, Access::In);
            let d = op.buf("d", DType::F32, Access::Out);
            op.kernel_1d(
                m0,
                "k_copy",
                1u64,
                64,
                vec![KernelArg::param(s), KernelArg::param(d)],
            );
        });
        let step_op = g.op("step_op", |op| {
            let a = op.buf("a", DType::U32, Access::In);
            let w = op.buf("w", DType::F32, Access::In);
            let z = op.buf("z", DType::F32, Access::Out);
            let cnt = op.dim("cnt");
            op.kernel_1d(
                m0,
                "k_step",
                cnt,
                32,
                vec![
                    KernelArg::param(a),
                    KernelArg::param(w),
                    KernelArg::param(z),
                ],
            );
        });
        g.init_program("init_weights", |p| {
            p.call(copy_w, |c| {
                c.buf(src_raw).buf(w_derived);
            });
        });
        g.step_program("forward", true, |p| {
            p.call(step_op, |c| {
                c.buf(in_a).buf(w_derived).buf(out_z).dim(n_tok);
            });
        });
        let verified = g.verify().unwrap();
        let bindings = WeightBindings::new().bind("src_raw", WeightBind::tensor("w.raw"));
        bindings.validate_against_graph(&verified).unwrap();

        let plan = WeightPlan::from_verified(&verified, &bindings);
        assert_eq!(plan.stagings["src_raw"].size_bytes, 256);
        assert_eq!(plan.weights["w_derived"].size_bytes, 256);
        assert!(plan.weights["w_derived"].bind.is_none());
        assert!(plan.stagings["src_raw"].bind.is_some());
    }

    #[test]
    fn step_graph_frame_bytes_match_veriengine_pool_recommended_frame_sizes() {
        let mut b = StepBuilder::new();
        b.paged_state("kv_l1", 1024, 16); // 16384 B
        b.paged_state("kv_l0", 300, 16); // 4800 B -> aligned to 4864 B
        b.per_seq_state("rec_a", 700); // aligned to 768 B
        b.per_seq_state("rec_b", 5000); // aligned to 5120 B
        let graph = b.build();

        let specs = state_specs_from_graph(&graph);
        let pool_paged = veriengine_pool::recommended_frame_size(&specs).unwrap() as u64;
        let pool_per_seq = veriengine_pool::recommended_per_seq_frame_size(&specs)
            .unwrap()
            .unwrap() as u64;

        assert_eq!(graph.paged_frame_bytes().unwrap(), Some(pool_paged));
        assert_eq!(graph.per_seq_frame_bytes().unwrap(), Some(pool_per_seq));
    }
}
