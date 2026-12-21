//! Deterministic `veriengine::opt::OpCandidate` JSON schema and lowering from
//! verified `OpSpec` + `CoreLaunch` metadata.

use std::collections::BTreeMap;
use std::fmt;

use serde::{Deserialize, Serialize};
use verikernel_model::launch::{
    CoreLaunch, CoreParamKind, DimExpr as LaunchDimExpr, SwizzleKind, TargetArch,
};
use verimath_model::opspec::{Extent, OpSpec, Storage};

/// Reproducibility metadata matching `veriengine::opt::PatchProvenance`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PatchProvenanceJson {
    /// Exact NVIDIA SM target tag (for example `"sm_90a"` or `"sm_120a"`).
    pub target_sm: String,
    /// Deterministic reproduction command for regenerating this artifact.
    pub repro_cmd: String,
}

/// Binary format tag matching `veriengine::step::ModuleKind`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ModuleKindJson {
    /// Standalone assembled `.cubin` artifact.
    Cubin,
}

/// Content-addressed kernel module matching `veriengine::step::ModuleDecl`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModuleDeclJson {
    /// Logical module symbol name inside the candidate patch.
    pub name: String,
    /// Lowercase 64-hex SHA-256 content digest of the `.cubin` bytes.
    pub sha256: String,
    /// Content-addressed artifact path or digest identifier.
    pub source: String,
    /// Binary container kind (`Cubin`).
    pub kind: ModuleKindJson,
    /// Exact NVIDIA SM target tag matching `provenance.target_sm`.
    pub target_sm: String,
}

/// Op-local temporary buffer declaration matching `veriengine::step::LocalTempDecl`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LocalTempDeclJson {
    /// Logical temporary buffer name.
    pub name: String,
    /// Element storage dtype.
    pub dtype: DTypeJson,
    /// Element shape dimensions.
    pub shape: Vec<DimExprJson>,
}

/// Resource handle matching `veriengine::step::OpResource`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum OpResourceJson {
    /// Formal operator parameter at zero-based index.
    Param(u32),
    /// Op-local temporary at zero-based index.
    Local(u32),
}

/// Byte-offset resource slice matching `veriengine::step::ResourceSlice`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResourceSliceJson {
    /// Underlying parameter or local resource.
    pub resource: OpResourceJson,
    /// Byte offset from the base of `resource`.
    pub byte_offset: DimExprJson,
}

impl ResourceSliceJson {
    /// Zero-offset slice pointing to formal parameter `idx`.
    #[must_use]
    pub const fn param(idx: u32) -> Self {
        Self {
            resource: OpResourceJson::Param(idx),
            byte_offset: DimExprJson::Const(0),
        }
    }
}

/// Dimension expression matching `veriengine::step::DimExpr`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum DimExprJson {
    /// Constant non-negative integer value.
    Const(u64),
    /// Formal operator dimension parameter index.
    Param(u32),
    /// Exact sum of two dimension expressions.
    Add(Box<DimExprJson>, Box<DimExprJson>),
    /// Exact product of two dimension expressions.
    Mul(Box<DimExprJson>, Box<DimExprJson>),
    /// Ceiling division `ceil(expr / divisor)`.
    CeilDiv(Box<DimExprJson>, u64),
}

/// Element dtype tag matching `veriengine::step::DType`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum DTypeJson {
    F32,
    F16,
    BF16,
    FP8E4M3,
    FP8E5M2,
    FP8E8M0,
    FP4E2M1,
    I8,
    I32,
    I64,
    U8,
    U16,
    U32,
    U64,
}

impl DTypeJson {
    /// Element width in bytes for byte-addressable tensor-map storage types.
    #[must_use]
    pub const fn byte_width(self) -> Option<u64> {
        match self {
            Self::FP4E2M1 => None,
            Self::FP8E4M3 | Self::FP8E5M2 | Self::FP8E8M0 | Self::I8 | Self::U8 => Some(1),
            Self::F16 | Self::BF16 | Self::U16 => Some(2),
            Self::F32 | Self::I32 | Self::U32 => Some(4),
            Self::I64 | Self::U64 => Some(8),
        }
    }
}

/// TMA swizzle tag matching `veriengine::step::SwizzleMode`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SwizzleModeJson {
    None,
    B32,
    B64,
    B128,
}

/// Declarative TMA tensor-map argument matching `veriengine::step::TensorMapDecl`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TensorMapDeclJson {
    /// Backing global buffer resource.
    pub base: OpResourceJson,
    /// Element storage dtype.
    pub dtype: DTypeJson,
    /// Global tensor dimensions in innermost-first order.
    pub dims: Vec<DimExprJson>,
    /// Tile box dimensions matching `dims` order.
    pub box_dims: Vec<u32>,
    /// Outer byte strides (`dims.len() - 1` entries).
    pub strides: Vec<DimExprJson>,
    /// Shared-memory swizzle mode.
    pub swizzle: SwizzleModeJson,
}

/// Kernel launch argument matching `veriengine::step::KernelArg`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum KernelArgJson {
    /// Device pointer argument with explicit byte offset.
    Slice(ResourceSliceJson),
    /// Integer dimension argument encoded as `dtype`.
    Dim { expr: DimExprJson, dtype: DTypeJson },
    /// Load-time encoded 128-byte TMA descriptor argument.
    TensorMap(TensorMapDeclJson),
}

/// Typed launch action matching `veriengine::step::LaunchAction::Kernel`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum LaunchActionJson {
    /// Bare CUDA kernel launch referencing module index `0`.
    Kernel {
        module: u32,
        entry: String,
        grid: [DimExprJson; 3],
        block: [u32; 3],
        shared_mem: DimExprJson,
        cluster: Option<[u32; 3]>,
        pdl: bool,
        args: Vec<KernelArgJson>,
    },
}

/// Launch specification matching `veriengine::step::LaunchSpec`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LaunchSpecJson {
    /// Optional runtime dispatch guard (`None` for unconditional kernel launch).
    pub when: Option<()>,
    /// Concrete GPU launch action.
    pub action: LaunchActionJson,
}

/// Standalone candidate artifact matching `veriengine::opt::OpCandidate` byte-for-byte.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct OpCandidateJson {
    /// Target operator name inside the host `StepGraph`.
    pub op: String,
    /// Target architecture and reproduction provenance.
    pub provenance: PatchProvenanceJson,
    /// Content-addressed `.cubin` module declarations.
    pub modules: Vec<ModuleDeclJson>,
    /// Op-local temporary workspace buffers.
    pub locals: Vec<LocalTempDeclJson>,
    /// Ordered kernel launches implementing `op`.
    pub launches: Vec<LaunchSpecJson>,
}

/// Candidate metadata translation errors.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CandidateError {
    /// Entry name is not valid UTF-8.
    InvalidEntryName,
    /// Symbolic dimension ID has no corresponding op parameter mapping.
    UnboundSymbolicDim(u32),
    /// Dimension expression cannot be represented exactly in `StepGraph` `DimExpr`.
    UnsupportedDimExpr(&'static str),
    /// Tensor-map references an out-of-range buffer or descriptor ID.
    MissingTensorMap(u32),
    /// Tensor-map buffer index is out of range for `OpSpec.domain.buffers`.
    MissingBuffer(u32),
    /// Buffer storage dtype has no `StepGraph` tensor-map mapping.
    UnsupportedStorage(Storage),
    /// Tensor-map swizzle mode is unsupported by `cuTensorMapEncodeTiled`.
    UnsupportedSwizzle(SwizzleKind),
    /// Tensor-map rank disagrees with backing buffer shape rank.
    TensorMapRankMismatch { expected: usize, actual: usize },
}

impl fmt::Display for CandidateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidEntryName => f.write_str("kernel entry name is not valid UTF-8"),
            Self::UnboundSymbolicDim(id) => {
                write!(f, "symbolic dim {id} has no bound scalar parameter index")
            }
            Self::UnsupportedDimExpr(detail) => {
                write!(f, "unsupported dimension expression: {detail}")
            }
            Self::MissingTensorMap(id) => write!(f, "missing tensor map declaration id={id}"),
            Self::MissingBuffer(id) => write!(f, "missing buffer declaration id={id}"),
            Self::UnsupportedStorage(st) => write!(f, "unsupported storage dtype {st:?}"),
            Self::UnsupportedSwizzle(sw) => write!(f, "unsupported tensor map swizzle {sw:?}"),
            Self::TensorMapRankMismatch { expected, actual } => write!(
                f,
                "tensor map rank mismatch (expected {expected}, got {actual})"
            ),
        }
    }
}

impl std::error::Error for CandidateError {}

/// Canonical NVIDIA `ptxas` / `StepGraph` SM architecture string for `TargetArch`.
#[must_use]
pub const fn target_arch_str(arch: TargetArch) -> &'static str {
    match arch {
        TargetArch::Sm90 => "sm_90",
        TargetArch::Sm90a => "sm_90a",
        TargetArch::Sm120 => "sm_120",
        TargetArch::Sm120a => "sm_120a",
    }
}

fn map_storage(storage: Storage) -> Result<DTypeJson, CandidateError> {
    match storage {
        Storage::U8 => Ok(DTypeJson::U8),
        Storage::U16 => Ok(DTypeJson::U16),
        Storage::U32 => Ok(DTypeJson::U32),
        Storage::I32 => Ok(DTypeJson::I32),
        Storage::U64 => Ok(DTypeJson::U64),
        Storage::F16 => Ok(DTypeJson::F16),
        Storage::Bf16 => Ok(DTypeJson::BF16),
        Storage::F32 => Ok(DTypeJson::F32),
        Storage::E4m3 => Ok(DTypeJson::FP8E4M3),
        Storage::E5m2 => Ok(DTypeJson::FP8E5M2),
        Storage::E2m1x2 => Ok(DTypeJson::FP4E2M1),
        Storage::Ue8m0 => Ok(DTypeJson::FP8E8M0),
        Storage::Ue4m3 => Err(CandidateError::UnsupportedStorage(storage)),
    }
}

fn map_swizzle(swizzle: SwizzleKind) -> Result<SwizzleModeJson, CandidateError> {
    match swizzle {
        SwizzleKind::Linear => Ok(SwizzleModeJson::None),
        SwizzleKind::Xor32B => Ok(SwizzleModeJson::B32),
        SwizzleKind::Xor64B => Ok(SwizzleModeJson::B64),
        SwizzleKind::Xor128B => Ok(SwizzleModeJson::B128),
        SwizzleKind::Pad16B => Err(CandidateError::UnsupportedSwizzle(swizzle)),
    }
}

fn resolve_dim_param(
    dim_id: u32,
    dim_param_map: &BTreeMap<u32, u32>,
) -> Result<u32, CandidateError> {
    dim_param_map
        .get(&dim_id)
        .copied()
        .ok_or(CandidateError::UnboundSymbolicDim(dim_id))
}

fn map_launch_dim(
    expr: LaunchDimExpr,
    dim_param_map: &BTreeMap<u32, u32>,
) -> Result<DimExprJson, CandidateError> {
    match expr {
        LaunchDimExpr::Const { val } => Ok(DimExprJson::Const(val)),
        LaunchDimExpr::Dim { dim_id } => Ok(DimExprJson::Param(resolve_dim_param(
            dim_id,
            dim_param_map,
        )?)),
        LaunchDimExpr::CdivConst { dim_id, divisor } => {
            if divisor == 0 {
                return Err(CandidateError::UnsupportedDimExpr("zero cdiv divisor"));
            }
            let p = resolve_dim_param(dim_id, dim_param_map)?;
            Ok(DimExprJson::CeilDiv(
                Box::new(DimExprJson::Param(p)),
                divisor,
            ))
        }
        LaunchDimExpr::DivConst { dim_id, divisor } => {
            if divisor == 1 {
                Ok(DimExprJson::Param(resolve_dim_param(
                    dim_id,
                    dim_param_map,
                )?))
            } else {
                Err(CandidateError::UnsupportedDimExpr(
                    "floor DivConst with divisor != 1 has no StepGraph DimExpr equivalent",
                ))
            }
        }
    }
}

fn map_extent(
    extent: &Extent,
    dim_param_map: &BTreeMap<u32, u32>,
) -> Result<DimExprJson, CandidateError> {
    match extent {
        Extent::Const { val } => Ok(DimExprJson::Const(*val)),
        Extent::Dim { dim_id } => Ok(DimExprJson::Param(resolve_dim_param(
            *dim_id,
            dim_param_map,
        )?)),
        Extent::Cdiv { dim_id, divisor } => {
            if *divisor == 0 {
                return Err(CandidateError::UnsupportedDimExpr("zero cdiv divisor"));
            }
            let p = resolve_dim_param(*dim_id, dim_param_map)?;
            Ok(DimExprJson::CeilDiv(
                Box::new(DimExprJson::Param(p)),
                *divisor,
            ))
        }
        Extent::Div { dim_id, divisor } => {
            if *divisor == 1 {
                Ok(DimExprJson::Param(resolve_dim_param(
                    *dim_id,
                    dim_param_map,
                )?))
            } else {
                Err(CandidateError::UnsupportedDimExpr(
                    "floor Extent::Div with divisor != 1 has no StepGraph DimExpr equivalent",
                ))
            }
        }
        Extent::Add(a, b) => Ok(DimExprJson::Add(
            Box::new(map_extent(a, dim_param_map)?),
            Box::new(map_extent(b, dim_param_map)?),
        )),
        Extent::Mul(a, b) => Ok(DimExprJson::Mul(
            Box::new(map_extent(a, dim_param_map)?),
            Box::new(map_extent(b, dim_param_map)?),
        )),
        Extent::CeilDiv(inner, divisor) => {
            if *divisor == 0 {
                return Err(CandidateError::UnsupportedDimExpr("zero ceil_div divisor"));
            }
            Ok(DimExprJson::CeilDiv(
                Box::new(map_extent(inner, dim_param_map)?),
                *divisor,
            ))
        }
    }
}

fn mul_dim_expr(lhs: DimExprJson, rhs: DimExprJson) -> DimExprJson {
    match (lhs, rhs) {
        (DimExprJson::Const(a), DimExprJson::Const(b)) => {
            if let Some(p) = a.checked_mul(b) {
                DimExprJson::Const(p)
            } else {
                DimExprJson::Mul(
                    Box::new(DimExprJson::Const(a)),
                    Box::new(DimExprJson::Const(b)),
                )
            }
        }
        (DimExprJson::Const(1), other) | (other, DimExprJson::Const(1)) => other,
        (a, b) => DimExprJson::Mul(Box::new(a), Box::new(b)),
    }
}

/// Build a schema-exact `veriengine::opt::OpCandidate` payload from verified
/// `OpSpec` + `CoreLaunch` metadata and content-addressed `.cubin` digest.
pub fn build_candidate(
    spec: &OpSpec,
    launch: &CoreLaunch,
    op_name: &str,
    module_name: &str,
    sha256: &str,
    repro_cmd: &str,
    dim_param_overrides: &BTreeMap<u32, u32>,
) -> Result<OpCandidateJson, CandidateError> {
    let entry = std::str::from_utf8(&launch.entry_name)
        .map_err(|_| CandidateError::InvalidEntryName)?
        .to_owned();
    let target_sm = target_arch_str(launch.target_arch).to_owned();

    // Default dim_id -> formal op param index from launch scalar params; caller overrides win.
    let mut dim_param_map = BTreeMap::new();
    for (idx, param) in launch.params.iter().enumerate() {
        if let CoreParamKind::ScalarDim { dim_id } = param.kind
            && let Ok(pidx) = u32::try_from(idx)
        {
            dim_param_map.entry(dim_id).or_insert(pidx);
        }
    }
    for (&dim_id, &param_idx) in dim_param_overrides {
        dim_param_map.insert(dim_id, param_idx);
    }

    let grid = [
        map_launch_dim(launch.grid[0], &dim_param_map)?,
        map_launch_dim(launch.grid[1], &dim_param_map)?,
        map_launch_dim(launch.grid[2], &dim_param_map)?,
    ];

    let mut args = Vec::with_capacity(launch.params.len());
    for (idx, param) in launch.params.iter().enumerate() {
        match param.kind {
            CoreParamKind::Ptr { buf_id } => {
                args.push(KernelArgJson::Slice(ResourceSliceJson::param(buf_id)));
            }
            CoreParamKind::ScalarDim { dim_id } => {
                let param_idx = dim_param_map
                    .get(&dim_id)
                    .copied()
                    .or_else(|| u32::try_from(idx).ok())
                    .ok_or(CandidateError::UnboundSymbolicDim(dim_id))?;
                args.push(KernelArgJson::Dim {
                    expr: DimExprJson::Param(param_idx),
                    dtype: DTypeJson::U32,
                });
            }
            CoreParamKind::TensorMap { map_id } => {
                let tm = launch
                    .tensor_maps
                    .iter()
                    .find(|m| m.map_id == map_id)
                    .ok_or(CandidateError::MissingTensorMap(map_id))?;
                let buf = spec
                    .domain
                    .buffers
                    .get(tm.buf_id as usize)
                    .ok_or(CandidateError::MissingBuffer(tm.buf_id))?;
                if buf.shape.len() != tm.box_dims.len() {
                    return Err(CandidateError::TensorMapRankMismatch {
                        expected: buf.shape.len(),
                        actual: tm.box_dims.len(),
                    });
                }
                let dtype = map_storage(buf.dtype)?;
                let elem_bytes = dtype
                    .byte_width()
                    .ok_or(CandidateError::UnsupportedStorage(buf.dtype))?;
                let swizzle = map_swizzle(tm.swizzle)?;
                let mut dims = Vec::with_capacity(buf.shape.len());
                for extent in buf.shape.iter().rev() {
                    dims.push(map_extent(extent, &dim_param_map)?);
                }
                let mut strides = Vec::with_capacity(dims.len().saturating_sub(1));
                let mut running = DimExprJson::Const(elem_bytes);
                for dim in dims.iter().take(dims.len().saturating_sub(1)) {
                    running = mul_dim_expr(running, dim.clone());
                    strides.push(running.clone());
                }
                args.push(KernelArgJson::TensorMap(TensorMapDeclJson {
                    base: OpResourceJson::Param(tm.buf_id),
                    dtype,
                    dims,
                    box_dims: tm.box_dims.clone(),
                    strides,
                    swizzle,
                }));
            }
            CoreParamKind::PeerPtrTable { buf_id, .. } => {
                if (buf_id as usize) >= spec.domain.buffers.len() {
                    return Err(CandidateError::MissingBuffer(buf_id));
                }
                let param_idx =
                    u32::try_from(idx).map_err(|_| CandidateError::MissingBuffer(buf_id))?;
                args.push(KernelArgJson::Slice(ResourceSliceJson::param(param_idx)));
            }
        }
    }

    Ok(OpCandidateJson {
        op: op_name.to_owned(),
        provenance: PatchProvenanceJson {
            target_sm: target_sm.clone(),
            repro_cmd: repro_cmd.to_owned(),
        },
        modules: vec![ModuleDeclJson {
            name: module_name.to_owned(),
            sha256: sha256.to_owned(),
            source: sha256.to_owned(),
            kind: ModuleKindJson::Cubin,
            target_sm,
        }],
        locals: vec![],
        launches: vec![LaunchSpecJson {
            when: None,
            action: LaunchActionJson::Kernel {
                module: 0,
                entry,
                grid,
                block: launch.block,
                shared_mem: DimExprJson::Const(u64::from(launch.dynamic_smem_bytes)),
                cluster: None,
                pdl: false,
                args,
            },
        }],
    })
}
