//! Pure-CPU standalone [`ModelPackage`] contract bridging independent model packages
//! with the model-agnostic shared runtime and verification harness.

use std::collections::BTreeMap;

use makos_pool::StateSpec;
use makos_step::{
    BufferKind, DType, StateDecl, StateKind, StepGraph, VerifiedStepGraph, WeightBind, verify,
};
use serde::{Deserialize, Serialize};

use crate::types::Capabilities;

/// Declarative specification of one resident weight or load-time source buffer.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WeightSpec {
    pub dtype: DType,
    pub size_bytes: u64,
    pub bind: Option<WeightBind>,
}

/// Complete weight and load-time source plan derived from or paired with a model's `StepGraph`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct WeightPlan {
    /// Persistent resident weight buffers (`BufferKind::Weight`).
    pub weights: BTreeMap<String, WeightSpec>,
    /// Temporary load-time source buffers (`BufferKind::Source`, freed immediately after `Derive`).
    pub sources: BTreeMap<String, WeightSpec>,
}

impl WeightPlan {
    /// Derives the canonical [`WeightPlan`] directly from a [`VerifiedStepGraph`],
    /// keeping the execution graph as the single source of truth.
    pub fn from_verified(verified: &VerifiedStepGraph) -> Self {
        let graph = verified.graph();
        let mut weights = BTreeMap::new();
        let mut sources = BTreeMap::new();

        for (name, decl) in &graph.buffers {
            let size_bytes = decl.size_bytes.max_bound(&graph.vars).unwrap_or(0);
            match &decl.kind {
                BufferKind::Weight { bind } => {
                    weights.insert(
                        name.clone(),
                        WeightSpec {
                            dtype: decl.dtype,
                            size_bytes,
                            bind: bind.clone(),
                        },
                    );
                }
                BufferKind::Source { bind } => {
                    sources.insert(
                        name.clone(),
                        WeightSpec {
                            dtype: decl.dtype,
                            size_bytes,
                            bind: Some(bind.clone()),
                        },
                    );
                }
                _ => {}
            }
        }

        Self { weights, sources }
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
}

/// Named runtime variables and host byte payloads populated by [`ModelPackage::plan_step`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StepInputs {
    /// Dynamic scalar variable assignments (`1..=var.max`).
    pub vars: BTreeMap<String, u64>,
    /// Raw little-endian byte payloads keyed by declared `Input` / `InOut` buffer name.
    pub buffers: BTreeMap<String, Vec<u8>>,
}

impl StepInputs {
    /// Clears all variables and input buffer payloads while retaining allocations.
    pub fn clear(&mut self) {
        self.vars.clear();
        self.buffers.clear();
    }

    /// Sets a dynamic scalar variable value.
    pub fn set_var(&mut self, name: impl Into<String>, value: u64) {
        self.vars.insert(name.into(), value);
    }

    /// Encodes a slice of `u32` values into little-endian bytes for input buffer `name`.
    pub fn set_u32_slice(&mut self, name: impl Into<String>, values: &[u32]) {
        let mut bytes = Vec::with_capacity(values.len().saturating_mul(4));
        for &v in values {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.buffers.insert(name.into(), bytes);
    }

    /// Encodes a slice of `f32` values into little-endian bytes for input buffer `name`.
    pub fn set_f32_slice(&mut self, name: impl Into<String>, values: &[f32]) {
        let mut bytes = Vec::with_capacity(values.len().saturating_mul(4));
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
    /// Key inside [`ModelPackage::build_reference_graphs`] identifying the active graph.
    pub graph_name: String,
    /// Declared `ProgramKind::Step` name inside the selected graph.
    pub program_name: String,
}

/// Converts a pure-CPU [`StateSpec`] into its matching [`StateKind`].
#[must_use]
pub fn state_spec_to_kind(spec: &StateSpec) -> StateKind {
    match spec {
        StateSpec::Paged {
            bytes_per_token,
            tokens_per_page,
            ..
        } => StateKind::Paged {
            bytes_per_token: *bytes_per_token,
            tokens_per_page: *tokens_per_page,
        },
        StateSpec::PerSeq { bytes_per_seq, .. } => StateKind::PerSeq {
            bytes_per_seq: *bytes_per_seq,
        },
        StateSpec::Fixed { bytes, .. } => StateKind::Fixed { bytes: *bytes },
    }
}

/// Builds a [`StateDecl`] from a [`StateSpec`] so model packages declare state layouts once
/// and reuse them directly in `StepBuilder::state(...)`.
#[must_use]
pub fn state_spec_to_decl(spec: &StateSpec, export: bool) -> StateDecl {
    StateDecl {
        kind: state_spec_to_kind(spec),
        export,
        shard: None,
    }
}

/// Derives canonical sorted [`StateSpec`] descriptors directly from a [`StepGraph`]'s `states`.
#[must_use]
pub fn state_specs_from_graph(graph: &StepGraph) -> Vec<StateSpec> {
    graph
        .states
        .iter()
        .map(|(name, decl)| match decl.kind {
            StateKind::Paged {
                bytes_per_token,
                tokens_per_page,
            } => StateSpec::Paged {
                name: name.clone(),
                bytes_per_token,
                tokens_per_page,
            },
            StateKind::PerSeq { bytes_per_seq } => StateSpec::PerSeq {
                name: name.clone(),
                bytes_per_seq,
            },
            StateKind::Fixed { bytes } => StateSpec::Fixed {
                name: name.clone(),
                bytes,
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

    /// Opaque byte-level persistent state specifications (`Paged`, `PerSeq`, `Fixed`).
    fn state_specs(&self) -> Vec<StateSpec>;

    /// Declarative checkpoint weight binding and load-time source plan.
    ///
    /// By default, derives the plan directly from [`Self::build_reference_graphs`] via
    /// [`WeightPlan::from_verified`], keeping the reference `StepGraph` as the single source of truth.
    fn weight_plan(&self) -> WeightPlan {
        let mut merged = WeightPlan::default();
        for graph in self.build_reference_graphs().into_values() {
            if let Ok(verified) = verify(graph) {
                let plan = WeightPlan::from_verified(&verified);
                merged.weights.extend(plan.weights);
                merged.sources.extend(plan.sources);
            }
        }
        merged
    }

    /// Constructs and exports conservative pure-data reference [`StepGraph`] artifacts.
    fn build_reference_graphs(&self) -> BTreeMap<String, StepGraph>;

    /// Host-side dynamic control flow selecting the active step program and staging inputs.
    fn plan_step(&self, batch: &StepBatch, out: &mut StepInputs) -> StepDispatch;
}

#[cfg(test)]
mod tests {
    use makos_step::{
        BatchRole, BufferDecl, BufferKind, CallArg, CallDecl, DType, InputRole, LaunchArg,
        LaunchDecl, LaunchTarget, ModuleDecl, ModuleKind, OpDecl, OpImpl, OpParam, OutputRole,
        ParamAccess, ParamKind, ProgramDecl, ProgramKind, ScalarExpr, StepBuilder, WeightBind,
    };

    use super::*;

    #[test]
    fn weight_plan_derives_weights_and_sources_from_verified_graph() {
        let sha: String = std::iter::repeat_n('e', 64).collect();
        let verified = StepBuilder::new()
            .var("n_tok", 16)
            .buffer(
                "in_a",
                BufferDecl {
                    kind: BufferKind::Input {
                        fill: Some(InputRole::TokenIds),
                    },
                    dtype: DType::U32,
                    size_bytes: ScalarExpr::mul_const(ScalarExpr::var("n_tok"), 4),
                    export: false,
                },
            )
            .buffer(
                "src_raw",
                BufferDecl {
                    kind: BufferKind::Source {
                        bind: WeightBind::Tensor {
                            source_name: "w.raw".to_owned(),
                            shard: None,
                        },
                    },
                    dtype: DType::F32,
                    size_bytes: ScalarExpr::constant(256),
                    export: false,
                },
            )
            .buffer(
                "w_derived",
                BufferDecl {
                    kind: BufferKind::Weight { bind: None },
                    dtype: DType::F32,
                    size_bytes: ScalarExpr::constant(256),
                    export: false,
                },
            )
            .buffer(
                "out_z",
                BufferDecl {
                    kind: BufferKind::Output {
                        role: Some(OutputRole::Logits),
                    },
                    dtype: DType::F32,
                    size_bytes: ScalarExpr::mul_const(ScalarExpr::var("n_tok"), 32),
                    export: false,
                },
            )
            .module(
                "m0",
                ModuleDecl {
                    sha256: sha,
                    source: "blobs/m0.cubin".to_owned(),
                    kind: ModuleKind::Cubin,
                    target_sm: "sm_120".to_owned(),
                },
            )
            .op(
                "copy_w",
                OpDecl {
                    params: vec![
                        OpParam {
                            name: "s".to_owned(),
                            kind: ParamKind::Buffer { dtype: DType::F32 },
                            access: ParamAccess::In,
                        },
                        OpParam {
                            name: "d".to_owned(),
                            kind: ParamKind::Buffer { dtype: DType::F32 },
                            access: ParamAccess::Out,
                        },
                    ],
                    implementation: OpImpl {
                        scratch: BTreeMap::new(),
                        launches: vec![LaunchDecl {
                            target: LaunchTarget::Kernel {
                                module: "m0".to_owned(),
                                entry: "copy_f32".to_owned(),
                            },
                            grid: [
                                ScalarExpr::constant(1),
                                ScalarExpr::constant(1),
                                ScalarExpr::constant(1),
                            ],
                            block: [64, 1, 1],
                            shared_mem: ScalarExpr::constant(0),
                            cluster: None,
                            pdl: false,
                            when: None,
                            args: vec![
                                LaunchArg::Param {
                                    name: "s".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                                LaunchArg::Param {
                                    name: "d".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                            ],
                        }],
                    },
                },
            )
            .op(
                "step_op",
                OpDecl {
                    params: vec![
                        OpParam {
                            name: "ids".to_owned(),
                            kind: ParamKind::Buffer { dtype: DType::U32 },
                            access: ParamAccess::In,
                        },
                        OpParam {
                            name: "w".to_owned(),
                            kind: ParamKind::Buffer { dtype: DType::F32 },
                            access: ParamAccess::In,
                        },
                        OpParam {
                            name: "out".to_owned(),
                            kind: ParamKind::Buffer { dtype: DType::F32 },
                            access: ParamAccess::Out,
                        },
                    ],
                    implementation: OpImpl {
                        scratch: BTreeMap::new(),
                        launches: vec![LaunchDecl {
                            target: LaunchTarget::Kernel {
                                module: "m0".to_owned(),
                                entry: "step_run".to_owned(),
                            },
                            grid: [
                                ScalarExpr::var("n_tok"),
                                ScalarExpr::constant(1),
                                ScalarExpr::constant(1),
                            ],
                            block: [32, 1, 1],
                            shared_mem: ScalarExpr::constant(0),
                            cluster: None,
                            pdl: false,
                            when: None,
                            args: vec![
                                LaunchArg::Param {
                                    name: "ids".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                                LaunchArg::Param {
                                    name: "w".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                                LaunchArg::Param {
                                    name: "out".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                            ],
                        }],
                    },
                },
            )
            .program(
                "derive_init",
                ProgramDecl {
                    kind: ProgramKind::Derive,
                    calls: vec![CallDecl {
                        op: "copy_w".to_owned(),
                        args: BTreeMap::from([
                            (
                                "s".to_owned(),
                                CallArg::Buffer {
                                    name: "src_raw".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                            ),
                            (
                                "d".to_owned(),
                                CallArg::Buffer {
                                    name: "w_derived".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                            ),
                        ]),
                        lane: 0,
                        after: vec![],
                    }],
                },
            )
            .program(
                "run_step",
                ProgramDecl {
                    kind: ProgramKind::Step {
                        graph_capture: true,
                        batch_role: Some(BatchRole {
                            tokens_var: "n_tok".to_owned(),
                            seqs_var: None,
                        }),
                    },
                    calls: vec![CallDecl {
                        op: "step_op".to_owned(),
                        args: BTreeMap::from([
                            (
                                "ids".to_owned(),
                                CallArg::Buffer {
                                    name: "in_a".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                            ),
                            (
                                "w".to_owned(),
                                CallArg::Buffer {
                                    name: "w_derived".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                            ),
                            (
                                "out".to_owned(),
                                CallArg::Buffer {
                                    name: "out_z".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                            ),
                        ]),
                        lane: 0,
                        after: vec![],
                    }],
                },
            )
            .verify()
            .unwrap();

        let plan = WeightPlan::from_verified(&verified);
        assert_eq!(plan.weights.len(), 1);
        assert_eq!(plan.sources.len(), 1);
        assert_eq!(plan.weights["w_derived"].size_bytes, 256);
        assert!(plan.weights["w_derived"].bind.is_none());
        assert_eq!(plan.sources["src_raw"].size_bytes, 256);
        assert!(plan.sources["src_raw"].bind.is_some());

        let mut inputs = StepInputs::default();
        inputs.set_var("n_tok", 2);
        inputs.set_u32_slice("in_a", &[7, 9]);
        assert_eq!(inputs.vars["n_tok"], 2);
        assert_eq!(inputs.buffers["in_a"].len(), 8);
    }

    #[test]
    fn pack_page_tables_pads_and_truncates_deterministically() {
        let t0 = [5u32, 9];
        let t1 = [1u32, 2, 3, 4];
        assert_eq!(pack_page_tables(&[&t0, &t1], 3), vec![5, 9, 0, 1, 2, 3]);
        assert!(pack_page_tables(&[], 4).is_empty());
        assert!(pack_page_tables(&[&t0], 0).is_empty());
    }
}
