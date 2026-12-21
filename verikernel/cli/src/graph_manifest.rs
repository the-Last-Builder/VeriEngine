//! JSON manifest schema for multi-cut `VeriGraph` certification and packaging.
//!
//! The manifest supplies paths to canonical frozen frames `(S, P, L[, H])` and
//! graph slot/state/call bindings. Neither verification nor packaging trusts
//! any manifest claim: every cut kernel is independently verified via
//! `verikernel_check::verify`, and every call spec is canonically bound through
//! `verikernel_check::verify_certified_graph`.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use verimath_model::graph::{CallBinding, CallCut, GraphSpec, SlotDecl, SlotKind, StateTransition};
use verimath_model::number::{CoreDy, CoreValueRange};
use verimath_model::opspec::{Extent, OpSpec, Storage};

/// Top-level graph manifest consumed by `verikernel verify-graph` and `package-graph`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GraphManifestJson {
    /// Path to the canonical frozen reference operator specification frame (`S`).
    pub ref_spec: PathBuf,
    /// Graph slot declarations in slot-ID order.
    pub slots: Vec<SlotDeclJson>,
    /// Persistent `InOut` state transitions.
    #[serde(default)]
    pub states: Vec<StateTransitionJson>,
    /// Ordered call submissions backing each `GraphSpec` cut.
    pub calls: Vec<CallSubmissionJson>,
}

/// JSON mirror of `verimath_model::graph::SlotDecl`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SlotDeclJson {
    pub kind: SlotKindJson,
    pub dtype: StorageJson,
    pub shape: Vec<ExtentJson>,
    #[serde(default)]
    pub value_range: Option<ValueRangeJson>,
}

/// JSON mirror of `verimath_model::graph::SlotKind`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SlotKindJson {
    ExternalIn { ref_buf: u32 },
    ExternalOut { ref_buf: u32 },
    State { ref_buf: u32 },
    Intermediate,
}

/// JSON mirror of `verimath_model::opspec::Storage`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum StorageJson {
    U8,
    U16,
    U32,
    I32,
    U64,
    F16,
    Bf16,
    F32,
    E4m3,
    E5m2,
    E2m1x2,
    Ue4m3,
    Ue8m0,
}

/// JSON mirror of `verimath_model::opspec::Extent`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ExtentJson {
    Const { val: u64 },
    Dim { dim_id: u32 },
    Div { dim_id: u32, divisor: u64 },
    Cdiv { dim_id: u32, divisor: u64 },
    Add(Box<ExtentJson>, Box<ExtentJson>),
    Mul(Box<ExtentJson>, Box<ExtentJson>),
    CeilDiv(Box<ExtentJson>, u64),
}

/// JSON mirror of `verimath_model::number::CoreDy`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CoreDyJson {
    pub m: i128,
    pub e: i64,
}

/// JSON mirror of `verimath_model::number::CoreValueRange`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ValueRangeJson {
    pub lo: CoreDyJson,
    pub hi: CoreDyJson,
}

/// JSON mirror of `verimath_model::graph::StateTransition`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StateTransitionJson {
    pub ref_state_buf: u32,
    pub read_slot: u32,
    pub write_slot: u32,
    pub null_slot_protected: bool,
}

/// JSON mirror of `verimath_model::graph::CallBinding`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CallBindingJson {
    #[serde(default)]
    pub dims: Vec<u32>,
    #[serde(default)]
    pub scalars: Vec<u32>,
    pub buffers: Vec<u32>,
}

/// Single cut submission inside a [`GraphManifestJson`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CallSubmissionJson {
    /// Frozen operator specification frame (`S`) submitted to `verikernel_check::verify`.
    pub spec: PathBuf,
    /// Optional separate frozen cut `S` frame placed in `GraphSpec.calls[i].spec`
    /// (defaults to `spec`; mismatches are rejected by `verify_certified_graph`).
    #[serde(default)]
    pub cut_spec: Option<PathBuf>,
    /// Frozen kernel program frame (`P`).
    pub program: PathBuf,
    /// Frozen launch metadata frame (`L`).
    pub launch: PathBuf,
    /// Optional frozen advisory hints frame (`H`).
    #[serde(default)]
    pub hints: Option<PathBuf>,
    /// Graph slot, scalar, and dim bindings for this cut.
    pub binding: CallBindingJson,
    /// Target StepGraph operator name used by `package-graph` (defaults to `call_<i>`).
    #[serde(default)]
    pub op: Option<String>,
    /// Logical module symbol name used by `package-graph` (defaults to `cand_<op>`).
    #[serde(default)]
    pub module_name: Option<String>,
    /// Optional dim-to-param overrides for `package-graph`.
    #[serde(default)]
    pub dim_params: BTreeMap<u32, u32>,
}

impl StorageJson {
    #[must_use]
    pub const fn from_model(s: Storage) -> Self {
        match s {
            Storage::U8 => Self::U8,
            Storage::U16 => Self::U16,
            Storage::U32 => Self::U32,
            Storage::I32 => Self::I32,
            Storage::U64 => Self::U64,
            Storage::F16 => Self::F16,
            Storage::Bf16 => Self::Bf16,
            Storage::F32 => Self::F32,
            Storage::E4m3 => Self::E4m3,
            Storage::E5m2 => Self::E5m2,
            Storage::E2m1x2 => Self::E2m1x2,
            Storage::Ue4m3 => Self::Ue4m3,
            Storage::Ue8m0 => Self::Ue8m0,
        }
    }

    #[must_use]
    pub const fn to_model(self) -> Storage {
        match self {
            Self::U8 => Storage::U8,
            Self::U16 => Storage::U16,
            Self::U32 => Storage::U32,
            Self::I32 => Storage::I32,
            Self::U64 => Storage::U64,
            Self::F16 => Storage::F16,
            Self::Bf16 => Storage::Bf16,
            Self::F32 => Storage::F32,
            Self::E4m3 => Storage::E4m3,
            Self::E5m2 => Storage::E5m2,
            Self::E2m1x2 => Storage::E2m1x2,
            Self::Ue4m3 => Storage::Ue4m3,
            Self::Ue8m0 => Storage::Ue8m0,
        }
    }
}

impl ExtentJson {
    #[must_use]
    pub fn from_model(ext: &Extent) -> Self {
        match ext {
            Extent::Const { val } => Self::Const { val: *val },
            Extent::Dim { dim_id } => Self::Dim { dim_id: *dim_id },
            Extent::Div { dim_id, divisor } => Self::Div {
                dim_id: *dim_id,
                divisor: *divisor,
            },
            Extent::Cdiv { dim_id, divisor } => Self::Cdiv {
                dim_id: *dim_id,
                divisor: *divisor,
            },
            Extent::Add(a, b) => {
                Self::Add(Box::new(Self::from_model(a)), Box::new(Self::from_model(b)))
            }
            Extent::Mul(a, b) => {
                Self::Mul(Box::new(Self::from_model(a)), Box::new(Self::from_model(b)))
            }
            Extent::CeilDiv(a, d) => Self::CeilDiv(Box::new(Self::from_model(a)), *d),
        }
    }

    #[must_use]
    pub fn to_model(&self) -> Extent {
        match self {
            Self::Const { val } => Extent::Const { val: *val },
            Self::Dim { dim_id } => Extent::Dim { dim_id: *dim_id },
            Self::Div { dim_id, divisor } => Extent::Div {
                dim_id: *dim_id,
                divisor: *divisor,
            },
            Self::Cdiv { dim_id, divisor } => Extent::Cdiv {
                dim_id: *dim_id,
                divisor: *divisor,
            },
            Self::Add(a, b) => Extent::Add(Box::new(a.to_model()), Box::new(b.to_model())),
            Self::Mul(a, b) => Extent::Mul(Box::new(a.to_model()), Box::new(b.to_model())),
            Self::CeilDiv(a, d) => Extent::CeilDiv(Box::new(a.to_model()), *d),
        }
    }
}

impl ValueRangeJson {
    #[must_use]
    pub const fn from_model(r: CoreValueRange) -> Self {
        Self {
            lo: CoreDyJson {
                m: r.lo.m,
                e: r.lo.e,
            },
            hi: CoreDyJson {
                m: r.hi.m,
                e: r.hi.e,
            },
        }
    }

    #[must_use]
    pub const fn to_model(self) -> CoreValueRange {
        CoreValueRange {
            lo: CoreDy {
                m: self.lo.m,
                e: self.lo.e,
            },
            hi: CoreDy {
                m: self.hi.m,
                e: self.hi.e,
            },
        }
    }
}

impl SlotDeclJson {
    #[must_use]
    pub fn from_model(slot: &SlotDecl) -> Self {
        Self {
            kind: match slot.kind {
                SlotKind::ExternalIn { ref_buf } => SlotKindJson::ExternalIn { ref_buf },
                SlotKind::ExternalOut { ref_buf } => SlotKindJson::ExternalOut { ref_buf },
                SlotKind::State { ref_buf } => SlotKindJson::State { ref_buf },
                SlotKind::Intermediate => SlotKindJson::Intermediate,
            },
            dtype: StorageJson::from_model(slot.dtype),
            shape: slot.shape.iter().map(ExtentJson::from_model).collect(),
            value_range: slot.value_range.map(ValueRangeJson::from_model),
        }
    }

    #[must_use]
    pub fn to_model(&self) -> SlotDecl {
        SlotDecl {
            kind: match self.kind {
                SlotKindJson::ExternalIn { ref_buf } => SlotKind::ExternalIn { ref_buf },
                SlotKindJson::ExternalOut { ref_buf } => SlotKind::ExternalOut { ref_buf },
                SlotKindJson::State { ref_buf } => SlotKind::State { ref_buf },
                SlotKindJson::Intermediate => SlotKind::Intermediate,
            },
            dtype: self.dtype.to_model(),
            shape: self.shape.iter().map(ExtentJson::to_model).collect(),
            value_range: self.value_range.map(ValueRangeJson::to_model),
        }
    }
}

impl StateTransitionJson {
    #[must_use]
    pub const fn from_model(st: StateTransition) -> Self {
        Self {
            ref_state_buf: st.ref_state_buf,
            read_slot: st.read_slot,
            write_slot: st.write_slot,
            null_slot_protected: st.null_slot_protected,
        }
    }

    #[must_use]
    pub const fn to_model(self) -> StateTransition {
        StateTransition {
            ref_state_buf: self.ref_state_buf,
            read_slot: self.read_slot,
            write_slot: self.write_slot,
            null_slot_protected: self.null_slot_protected,
        }
    }
}

impl GraphManifestJson {
    /// Resolve `rel` against `base_dir` when `rel` is relative.
    #[must_use]
    pub fn resolve_path(base_dir: &Path, rel: &Path) -> PathBuf {
        if rel.is_absolute() {
            rel.to_path_buf()
        } else {
            base_dir.join(rel)
        }
    }

    /// Lower manifest slot/state/call metadata paired with decoded cut `OpSpec`s
    /// into a `verimath_model::graph::GraphSpec`.
    pub fn to_graph_spec(&self, call_specs: Vec<OpSpec>) -> Result<GraphSpec, String> {
        if call_specs.len() != self.calls.len() {
            return Err(format!(
                "call spec count mismatch: expected {}, got {}",
                self.calls.len(),
                call_specs.len()
            ));
        }
        let slots = self.slots.iter().map(SlotDeclJson::to_model).collect();
        let states = self
            .states
            .iter()
            .copied()
            .map(StateTransitionJson::to_model)
            .collect();
        let calls = self
            .calls
            .iter()
            .zip(call_specs)
            .map(|(entry, spec)| CallCut {
                spec,
                binding: CallBinding {
                    dims: entry.binding.dims.clone(),
                    scalars: entry.binding.scalars.clone(),
                    buffers: entry.binding.buffers.clone(),
                },
            })
            .collect();
        Ok(GraphSpec {
            slots,
            states,
            calls,
        })
    }
}
