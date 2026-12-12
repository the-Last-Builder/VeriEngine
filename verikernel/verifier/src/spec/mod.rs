//! Immutable compositional-DAG `OpSpec` and optimizer-owned `LaunchBinding`.

pub mod eval;

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use verikernel_core::ir::{DType, TargetArch};

pub use eval::{ConcreteInputs, EvalError, eval_op_spec};

/// Immutable mathematical and framing specification owned by the operator author.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OpSpec {
    pub op_name: String,
    #[serde(default)]
    pub dims: BTreeMap<String, DimBound>,
    pub params: Vec<ParamSpec>,
    pub numerics: NumericsPolicy,
    /// Acyclic compositional DAG of pure tensor primitives defining the operator's mathematical semantics.
    pub math: Vec<TensorNode>,
}

/// Symbolic dimension precondition on a named dimension (`min`, `max`, `eq`, `multiple_of`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DimBound {
    pub min: Option<u64>,
    pub max: Option<u64>,
    pub eq: Option<u64>,
    pub multiple_of: Option<u64>,
}

/// Element storage data type in `OpSpec`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpecDType {
    U8,
    U16,
    U32,
    I32,
    U64,
    F16,
    Bf16,
    F32,
    E4m3,
    E2m1x2,
    Ue4m3,
    Ue8m0,
}

impl SpecDType {
    pub fn elem_bytes(self) -> u32 {
        match self {
            Self::U8 | Self::E4m3 | Self::E2m1x2 | Self::Ue4m3 | Self::Ue8m0 => 1,
            Self::U16 | Self::F16 | Self::Bf16 => 2,
            Self::U32 | Self::I32 | Self::F32 => 4,
            Self::U64 => 8,
        }
    }

    pub fn to_core_dtype(self) -> Option<DType> {
        match self {
            Self::F16 => Some(DType::F16),
            Self::Bf16 => Some(DType::BF16),
            Self::F32 => Some(DType::F32),
            Self::E4m3 => Some(DType::E4M3),
            Self::E2m1x2 => Some(DType::E2M1),
            Self::Ue4m3 => Some(DType::UE4M3),
            Self::Ue8m0 => Some(DType::UE8M0),
            _ => None,
        }
    }
}

/// Buffer access mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BufferAccess {
    In,
    Out,
    InOut,
}

/// Element-level uniqueness precondition on an immutable `in` integer index buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum BufferElemInvariant {
    /// All elements are pairwise distinct (`i != j => buf[i] != buf[j]`).
    Unique,
    /// All elements not equal to `value` are pairwise distinct
    /// (`i != j && buf[i] != value && buf[j] != value => buf[i] != buf[j]`).
    UniqueExcept {
        #[serde(default)]
        value: i64,
    },
}

/// Operator parameter declaration (`buffer` or `scalar`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ParamSpec {
    Buffer {
        name: String,
        dtype: SpecDType,
        /// Symbolic shape expressions (e.g. `["tokens", "hidden"]` or `["rows", "64"]`).
        shape: Vec<String>,
        access: BufferAccess,
        /// When true, writes targeting `slot_id == 0` on the outermost dimension are forbidden.
        #[serde(default)]
        null_slot_protected: bool,
        /// Optional element uniqueness invariant on immutable `in` integer index buffers.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        elem_invariant: Option<BufferElemInvariant>,
    },
    Scalar {
        name: String,
        dtype: SpecDType,
        #[serde(default)]
        binds_dim: Option<String>,
        #[serde(default)]
        positive: bool,
    },
}

impl ParamSpec {
    pub fn name(&self) -> &str {
        match self {
            Self::Buffer { name, .. } | Self::Scalar { name, .. } => name,
        }
    }
}

/// Numerical equivalence and safety policy for an operator.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NumericsPolicy {
    pub mode: NumericsMode,
    /// Minimum floating-point accumulator precision (`f16` or `f32`).
    pub min_acc_dtype: SpecDType,
    #[serde(default = "default_true")]
    pub require_finite: bool,
}

fn default_true() -> bool {
    true
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NumericsMode {
    ExactBitwise,
    ExactAlgebraic,
}

/// Elementwise algebraic operator inside `TensorNode::Pointwise`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PointwiseOp {
    Add,
    Sub,
    Mul,
    Div,
    Rsqrt,
    Exp,
    Tanh,
    Silu,
    Max,
    Min,
    CastBf16,
    Softcap,
    Scale,
}

/// Reduction kind inside `TensorNode::Reduce`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReduceKind {
    Sum,
    Max,
    MeanSq,
}

/// Block-scaled quantization format for `TensorNode::Dequant`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BlockQuantFormat {
    /// NVFP4 `e2m1` (2 elems/byte) with `ue4m3` scale per 16 elements + optional tensor scale.
    Nvfp4Ue4m3B16,
    /// MXFP8 `e4m3` (1 elem/byte) with `ue8m0` scale per 32 elements (`raw=0 -> 2^-127`).
    Mxfp8Ue8m0B32,
}

/// Closed 7-primitive compositional pure-tensor DAG defining `OpSpec.math`.
/// Quantized matrix products compose `Dequant` -> `Contract` without duplicating dequantization.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum TensorNode {
    Pointwise {
        out: String,
        func: PointwiseOp,
        inputs: Vec<String>,
        #[serde(default)]
        const_f64: Option<f64>,
    },
    Reduce {
        out: String,
        input: String,
        kind: ReduceKind,
        #[serde(default)]
        eps: Option<f64>,
    },
    /// Matrix contraction `out = lhs @ rhs` (or `lhs @ rhs^T` when `transpose_rhs == true`).
    Contract {
        out: String,
        lhs: String,
        rhs: String,
        #[serde(default)]
        transpose_rhs: bool,
    },
    Dequant {
        out: String,
        codes: String,
        scales: String,
        format: BlockQuantFormat,
        #[serde(default)]
        tensor_scale: Option<String>,
    },
    /// Scaled dot-product attention with optional causal mask, sliding window, and varlen segments.
    Attention {
        out: String,
        q: String,
        k: String,
        v: String,
        scale: f64,
        #[serde(default)]
        causal: bool,
        #[serde(default)]
        swa_window: Option<u32>,
        #[serde(default)]
        varlen_cu_seqlens: Option<String>,
    },
    /// Stateful 1D causal convolution over per-slot rolling history (`null_slot_id` state untouched).
    CausalConv1d {
        out: String,
        state_inout: String,
        input: String,
        weight: String,
        slot_ids: String,
        positions: String,
        window: u32,
        scale: f64,
        #[serde(default)]
        null_slot_id: u32,
    },
    Gather {
        out: String,
        table: String,
        indices: String,
    },
}

/// TMA shared-memory swizzle mode declared in a `CUtensorMap` descriptor binding.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TensorMapSwizzle {
    #[default]
    None,
    B32,
    B64,
    B128,
}

/// Validated constant tile geometry for a `TensorMapBinding` (single source of truth shared by
/// lowering, the CPU simulator, and the `makos` adapter).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TmaTileGeometry {
    pub rank: usize,
    pub elem_bytes: u32,
    pub box_dims: Vec<u32>,
    pub elem_strides: Vec<u32>,
    pub axis_counts: Vec<u32>,
    pub inner_bytes: u32,
    pub tile_bytes: u32,
    pub swizzle_align_bytes: u32,
}

impl TensorMapSwizzle {
    pub fn to_core_swizzle(self) -> verikernel_core::ir::SwizzleKind {
        match self {
            Self::None => verikernel_core::ir::SwizzleKind::Linear,
            Self::B32 => verikernel_core::ir::SwizzleKind::Xor32B,
            Self::B64 => verikernel_core::ir::SwizzleKind::Xor64B,
            Self::B128 => verikernel_core::ir::SwizzleKind::Xor128B,
        }
    }

    /// Required shared-memory base alignment in bytes (`16` for `None`, `32`/`64`/`128` for XOR swizzles).
    pub const fn align_bytes(self) -> u32 {
        match self {
            Self::None => 16,
            Self::B32 => 32,
            Self::B64 => 64,
            Self::B128 => 128,
        }
    }
}

/// TMA interleave mode declared in a `CUtensorMap` descriptor binding.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TensorMapInterleave {
    #[default]
    None,
    B16,
    B32,
}

/// TMA out-of-bounds fill policy declared in a `CUtensorMap` descriptor binding.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TensorMapOobFill {
    #[default]
    Zero,
    NanRequestZeroFma,
}

/// Host-encoded 128-byte `CUtensorMap` descriptor contract attached to a `LaunchBinding`.
///
/// Dimensions follow CUDA `cuTensorMapEncodeTiled` convention (innermost contiguous axis `0`
/// first, rank `1..=5`), expressed in the bound `OpSpec` buffer's `SpecDType` storage elements.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TensorMapBinding {
    /// Name of the `OpSpec` `ParamSpec::Buffer` backed by this tensor map.
    pub buffer: String,
    /// Tile box dimensions (innermost axis `0` first, rank `1..=5`, each in `1..=256`).
    pub box_dims: Vec<u32>,
    /// Element traversal strides (innermost first; empty defaults to all `1`s).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub elem_strides: Vec<u32>,
    #[serde(default)]
    pub swizzle: TensorMapSwizzle,
    #[serde(default)]
    pub interleave: TensorMapInterleave,
    #[serde(default)]
    pub oob_fill: TensorMapOobFill,
}

impl TensorMapBinding {
    /// Returns effective per-axis element strides (defaulting to all `1`s when omitted).
    pub fn effective_elem_strides(&self) -> Vec<u32> {
        if self.elem_strides.is_empty() {
            vec![1; self.box_dims.len()]
        } else {
            self.elem_strides.clone()
        }
    }

    /// Validates constant `cuTensorMapEncodeTiled` box/stride/swizzle geometry for a bound buffer
    /// of rank `rank` and element width `elem_bytes`, returning the derived `TmaTileGeometry`.
    pub fn validate_tile_geometry(
        &self,
        map_name: &str,
        rank: usize,
        elem_bytes: u32,
    ) -> Result<TmaTileGeometry, String> {
        if rank == 0 || rank > 5 {
            return Err(format!(
                "tensor map `{map_name}` rank ({rank}) must be in 1..=5"
            ));
        }
        if elem_bytes == 0 {
            return Err(format!("tensor map `{map_name}` has zero element width"));
        }
        if self.box_dims.len() != rank {
            return Err(format!(
                "tensor map `{map_name}` box_dims rank ({}) disagrees with buffer shape rank ({rank})",
                self.box_dims.len()
            ));
        }
        let elem_strides = self.effective_elem_strides();
        if elem_strides.len() != rank {
            return Err(format!(
                "tensor map `{map_name}` elem_strides rank ({}) disagrees with rank ({rank})",
                elem_strides.len()
            ));
        }
        let mut axis_counts = Vec::with_capacity(rank);
        let mut tile_elems: u64 = 1;
        for (axis, (&bd, &es)) in self.box_dims.iter().zip(elem_strides.iter()).enumerate() {
            if bd == 0 || bd > 256 {
                return Err(format!(
                    "tensor map `{map_name}` box_dims[{axis}]={bd} must be in 1..=256"
                ));
            }
            if es == 0 || es > 8 {
                return Err(format!(
                    "tensor map `{map_name}` elem_strides[{axis}]={es} must be in 1..=8"
                ));
            }
            let cnt_u64 = u64::from(bd).div_ceil(u64::from(es));
            let cnt = u32::try_from(cnt_u64).map_err(|_| {
                format!("tensor map `{map_name}` axis[{axis}] element count overflow")
            })?;
            axis_counts.push(cnt);
            tile_elems = tile_elems
                .checked_mul(cnt_u64)
                .ok_or_else(|| format!("tensor map `{map_name}` tile element count overflow"))?;
        }
        let inner_bytes_u64 = u64::from(self.box_dims[0])
            .checked_mul(u64::from(elem_bytes))
            .ok_or_else(|| format!("tensor map `{map_name}` inner byte width overflow"))?;
        let inner_bytes = u32::try_from(inner_bytes_u64)
            .map_err(|_| format!("tensor map `{map_name}` inner byte width exceeds u32"))?;
        if inner_bytes == 0 || inner_bytes % 16 != 0 {
            return Err(format!(
                "tensor map `{map_name}` innermost box byte width ({inner_bytes}) must be a positive multiple of 16"
            ));
        }
        let swizzle_align_bytes = self.swizzle.align_bytes();
        if self.swizzle != TensorMapSwizzle::None && inner_bytes > swizzle_align_bytes {
            return Err(format!(
                "tensor map `{map_name}` innermost box byte width ({inner_bytes}) exceeds swizzle period ({swizzle_align_bytes})"
            ));
        }
        let tile_bytes_u64 = tile_elems
            .checked_mul(u64::from(elem_bytes))
            .ok_or_else(|| format!("tensor map `{map_name}` tile byte volume overflow"))?;
        let tile_bytes = u32::try_from(tile_bytes_u64)
            .map_err(|_| format!("tensor map `{map_name}` tile byte volume exceeds u32"))?;
        Ok(TmaTileGeometry {
            rank,
            elem_bytes,
            box_dims: self.box_dims.clone(),
            elem_strides,
            axis_counts,
            inner_bytes,
            tile_bytes,
            swizzle_align_bytes,
        })
    }
}

/// Optimizer-owned launch and binding geometry (strictly separated from immutable `OpSpec`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LaunchBinding {
    pub entry: String,
    pub target_sm: String,
    #[serde(default)]
    pub cuda_minor_version: u32,
    pub block: [u32; 3],
    pub grid: [String; 3],
    #[serde(default)]
    pub static_smem_bytes: u32,
    #[serde(default)]
    pub dynamic_smem_bytes: u32,
    #[serde(default = "default_smem_limit")]
    pub max_smem_limit: u32,
    #[serde(default = "default_cluster")]
    pub cluster_ctas: u32,
    #[serde(default)]
    pub non_portable_cluster_optin: bool,
    #[serde(default)]
    pub pdl: bool,
    #[serde(default)]
    pub pdl_dependent: Vec<String>,
    /// Positional mapping from PTX `.param` indices to `OpSpec.params` names, `"zero"`, or
    /// `tensor_maps` keys.
    #[serde(default)]
    pub arg_map: Vec<String>,
    /// Host-encoded 128-byte `CUtensorMap` descriptors bound to `.param .align 64 .b8 [128]`
    /// kernel arguments.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub tensor_maps: BTreeMap<String, TensorMapBinding>,
}

fn default_smem_limit() -> u32 {
    49_152
}

fn default_cluster() -> u32 {
    1
}

impl LaunchBinding {
    pub fn parsed_target_arch(&self) -> Option<TargetArch> {
        match self.target_sm.as_str() {
            "sm_120" => Some(TargetArch::Sm120),
            "sm_120a" => Some(TargetArch::Sm120a),
            _ => None,
        }
    }

    pub fn block_threads(&self) -> u32 {
        self.block[0]
            .saturating_mul(self.block[1])
            .saturating_mul(self.block[2])
    }
}

/// Spec validation error.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpecError {
    pub message: String,
}

impl fmt::Display for SpecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "spec error: {}", self.message)
    }
}

impl OpSpec {
    pub fn from_json_str(s: &str) -> Result<Self, SpecError> {
        let spec: Self = serde_json::from_str(s).map_err(|e| SpecError {
            message: e.to_string(),
        })?;
        spec.validate()?;
        Ok(spec)
    }

    /// Returns the effective element-uniqueness precondition for an immutable `in` buffer,
    /// honoring explicit `ParamSpec::Buffer.elem_invariant` or single-step decode `CausalConv1d`
    /// default (`UniqueExcept { value: null_slot_id }`, enforced identically in `eval_op_spec` and
    /// PTX lowering).
    pub fn effective_elem_invariant(&self, param_name: &str) -> Option<BufferElemInvariant> {
        if let Some(inv) = self.params.iter().find_map(|p| match p {
            ParamSpec::Buffer {
                name,
                elem_invariant,
                ..
            } if name == param_name => *elem_invariant,
            _ => None,
        }) {
            return Some(inv);
        }
        self.math.iter().find_map(|node| match node {
            TensorNode::CausalConv1d {
                slot_ids,
                null_slot_id,
                ..
            } if slot_ids == param_name => Some(BufferElemInvariant::UniqueExcept {
                value: i64::from(*null_slot_id),
            }),
            _ => None,
        })
    }

    /// Collect-all-errors static validation of `OpSpec` (parameters, dims, numerics, and DAG acyclicity).
    pub fn validate(&self) -> Result<(), SpecError> {
        let mut errs = Vec::new();
        if self.op_name.trim().is_empty() {
            errs.push("op_name must be non-empty".to_string());
        }
        if self.params.is_empty() {
            errs.push("params must be non-empty".to_string());
        }
        if !matches!(self.numerics.min_acc_dtype, SpecDType::F16 | SpecDType::F32) {
            errs.push(format!(
                "numerics.min_acc_dtype must be `f16` or `f32`, got `{:?}`",
                self.numerics.min_acc_dtype
            ));
        }

        const MAX_DIM_BOUND: u64 = 1u64 << 48;
        for (dim, b) in &self.dims {
            for (label, val) in [
                ("min", b.min),
                ("max", b.max),
                ("eq", b.eq),
                ("multiple_of", b.multiple_of),
            ] {
                if let Some(v) = val
                    && v > MAX_DIM_BOUND
                {
                    errs.push(format!(
                        "dim `{dim}` {label} ({v}) exceeds maximum safe symbolic bound ({MAX_DIM_BOUND})"
                    ));
                }
            }
            if let Some(m) = b.multiple_of
                && m == 0
            {
                errs.push(format!("dim `{dim}` multiple_of cannot be 0"));
            }
            if let (Some(mn), Some(mx)) = (b.min, b.max)
                && mn > mx
            {
                errs.push(format!("dim `{dim}` has min ({mn}) > max ({mx})"));
            }
            if let Some(eq_v) = b.eq {
                if let Some(mn) = b.min
                    && eq_v < mn
                {
                    errs.push(format!("dim `{dim}` eq ({eq_v}) < min ({mn})"));
                }
                if let Some(mx) = b.max
                    && eq_v > mx
                {
                    errs.push(format!("dim `{dim}` eq ({eq_v}) > max ({mx})"));
                }
                if let Some(m) = b.multiple_of
                    && m > 0
                    && eq_v % m != 0
                {
                    errs.push(format!(
                        "dim `{dim}` eq ({eq_v}) is not divisible by multiple_of ({m})"
                    ));
                }
            } else if let (Some(mx), Some(m)) = (b.max, b.multiple_of)
                && m > 0
            {
                let lo = b.min.unwrap_or(0);
                let first_mult = lo.div_ceil(m).saturating_mul(m);
                if first_mult > mx {
                    errs.push(format!(
                        "dim `{dim}` has no multiple of {m} in [{lo}, {mx}]"
                    ));
                }
            }
        }

        let mut seen = BTreeSet::<&str>::new();
        let mut available_tensors = BTreeSet::<String>::new();
        let mut writable_outputs = BTreeSet::<String>::new();
        let mut inout_buffers = BTreeSet::<String>::new();

        for p in &self.params {
            if !seen.insert(p.name()) {
                errs.push(format!("duplicate param `{}`", p.name()));
            }
            match p {
                ParamSpec::Buffer {
                    name,
                    dtype,
                    shape,
                    access,
                    elem_invariant,
                    ..
                } => {
                    if shape.is_empty() {
                        errs.push(format!(
                            "buffer `{name}` must declare at least one dimension"
                        ));
                    }
                    if let Some(inv) = elem_invariant {
                        if *access != BufferAccess::In {
                            errs.push(format!(
                                "buffer `{name}` with elem_invariant must have `in` access"
                            ));
                        }
                        if !matches!(
                            dtype,
                            SpecDType::U8
                                | SpecDType::U16
                                | SpecDType::U32
                                | SpecDType::I32
                                | SpecDType::U64
                        ) {
                            errs.push(format!(
                                "buffer `{name}` with elem_invariant must have an integer dtype, got `{dtype:?}`"
                            ));
                        }
                        if let BufferElemInvariant::UniqueExcept { value } = inv {
                            let in_range = match dtype {
                                SpecDType::U8 => (0..=i64::from(u8::MAX)).contains(value),
                                SpecDType::U16 => (0..=i64::from(u16::MAX)).contains(value),
                                SpecDType::U32 => (0..=i64::from(u32::MAX)).contains(value),
                                SpecDType::I32 => {
                                    (i64::from(i32::MIN)..=i64::from(i32::MAX)).contains(value)
                                }
                                SpecDType::U64 => *value >= 0,
                                _ => true,
                            };
                            if !in_range {
                                errs.push(format!(
                                    "buffer `{name}` UniqueExcept value ({value}) out of range for `{dtype:?}`"
                                ));
                            }
                        }
                    }
                    for tok in shape {
                        let t = tok.trim();
                        let valid_const = t.parse::<u64>().is_ok_and(|v| v > 0);
                        if !valid_const && !self.dims.contains_key(t) {
                            errs.push(format!(
                                "buffer `{name}` references undeclared dimension `{t}`"
                            ));
                        }
                    }
                    match access {
                        BufferAccess::In => {
                            available_tensors.insert(name.clone());
                        }
                        BufferAccess::InOut => {
                            available_tensors.insert(name.clone());
                            writable_outputs.insert(name.clone());
                            inout_buffers.insert(name.clone());
                        }
                        BufferAccess::Out => {
                            writable_outputs.insert(name.clone());
                        }
                    }
                }
                ParamSpec::Scalar {
                    name, binds_dim, ..
                } => {
                    available_tensors.insert(name.clone());
                    if let Some(d) = binds_dim
                        && !self.dims.contains_key(d)
                    {
                        errs.push(format!("scalar `{name}` binds undeclared dim `{d}`"));
                    }
                }
            }
        }

        if self.math.is_empty() {
            errs.push("math DAG must contain at least one TensorNode".to_string());
        }

        // Validate topological order (acyclic DAG) and all input/output bindings.
        let mut produced = BTreeSet::<String>::new();
        for (idx, node) in self.math.iter().enumerate() {
            let (out_name, inputs): (&str, Vec<&str>) = match node {
                TensorNode::Pointwise { out, inputs, .. } => {
                    (out.as_str(), inputs.iter().map(String::as_str).collect())
                }
                TensorNode::Reduce { out, input, .. } => (out.as_str(), vec![input.as_str()]),
                TensorNode::Contract { out, lhs, rhs, .. } => {
                    (out.as_str(), vec![lhs.as_str(), rhs.as_str()])
                }
                TensorNode::Dequant {
                    out,
                    codes,
                    scales,
                    tensor_scale,
                    ..
                } => {
                    let mut v = vec![codes.as_str(), scales.as_str()];
                    if let Some(ts) = tensor_scale {
                        v.push(ts.as_str());
                    }
                    (out.as_str(), v)
                }
                TensorNode::Attention {
                    out,
                    q,
                    k,
                    v,
                    varlen_cu_seqlens,
                    ..
                } => {
                    let mut ins = vec![q.as_str(), k.as_str(), v.as_str()];
                    if let Some(cu) = varlen_cu_seqlens {
                        ins.push(cu.as_str());
                    }
                    (out.as_str(), ins)
                }
                TensorNode::CausalConv1d {
                    out,
                    state_inout,
                    input,
                    weight,
                    slot_ids,
                    positions,
                    window,
                    null_slot_id,
                    ..
                } => {
                    if *window == 0 {
                        errs.push(format!("math[{idx}] CausalConv1d window must be >= 1"));
                    }
                    if !inout_buffers.contains(state_inout) {
                        errs.push(format!(
                            "math[{idx}] CausalConv1d state_inout `{state_inout}` must be an `in_out` buffer"
                        ));
                    }
                    if let Some(ParamSpec::Buffer {
                        dtype,
                        access,
                        elem_invariant,
                        ..
                    }) = self.params.iter().find(|p| p.name() == slot_ids)
                    {
                        if *access != BufferAccess::In
                            || !matches!(
                                dtype,
                                SpecDType::U8
                                    | SpecDType::U16
                                    | SpecDType::U32
                                    | SpecDType::I32
                                    | SpecDType::U64
                            )
                        {
                            errs.push(format!(
                                "math[{idx}] CausalConv1d slot_ids `{slot_ids}` must be an `in` integer buffer"
                            ));
                        }
                        if let Some(BufferElemInvariant::UniqueExcept { value }) = elem_invariant
                            && *value != i64::from(*null_slot_id)
                        {
                            errs.push(format!(
                                "math[{idx}] CausalConv1d slot_ids `{slot_ids}` elem_invariant value ({value}) conflicts with null_slot_id ({null_slot_id})"
                            ));
                        }
                    }
                    (
                        out.as_str(),
                        vec![
                            state_inout.as_str(),
                            input.as_str(),
                            weight.as_str(),
                            slot_ids.as_str(),
                            positions.as_str(),
                        ],
                    )
                }
                TensorNode::Gather {
                    out,
                    table,
                    indices,
                } => (out.as_str(), vec![table.as_str(), indices.as_str()]),
            };

            for inp in inputs {
                if !available_tensors.contains(inp) {
                    errs.push(format!(
                        "math[{idx}] references unbound or cyclic tensor `{inp}`"
                    ));
                }
            }
            if !produced.insert(out_name.to_string()) {
                errs.push(format!("math[{idx}] redefines output tensor `{out_name}`"));
            }
            if available_tensors.contains(out_name) && !writable_outputs.contains(out_name) {
                errs.push(format!(
                    "math[{idx}] attempts to overwrite read-only input `{out_name}`"
                ));
            }
            available_tensors.insert(out_name.to_string());
        }

        if errs.is_empty() {
            Ok(())
        } else {
            Err(SpecError {
                message: errs.join("; "),
            })
        }
    }
}

impl LaunchBinding {
    pub fn from_json_str(s: &str) -> Result<Self, SpecError> {
        serde_json::from_str(s).map_err(|e| SpecError {
            message: e.to_string(),
        })
    }
}
