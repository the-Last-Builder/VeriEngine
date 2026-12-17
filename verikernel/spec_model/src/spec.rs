//! Physical PTX launch declarations and dyadic input ranges.
//!
//! Read `CoreLaunch` alongside, not as part of, `opspec::OpSpec`. A tensor's
//! axes describe elements; block and grid describe threads per block and blocks
//! per grid in x, y, z order. No mapping from threads to elements follows from
//! the declarations. The PTX `f32_launch_valid` predicate admits only a subset,
//! including a single thread, pointer parameters and no tensor maps or shared regions.
use crate::number::*;
use vstd::prelude::*;

verus! {

/// Supported NVIDIA Hopper (`sm_90`/`sm_90a`) and Blackwell (`sm_120`/`sm_120a`) targets.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum TargetArch {
    Sm90,
    Sm90a,
    Sm120,
    Sm120a,
}

// Family membership is weaker than instruction support: both Sm90 variants
// satisfy `spec_is_hopper`, but only Sm90a satisfies `spec_supports_wgmma`.
// The launch target also selects the numerical assumptions in `spec_hw_profile`.
impl TargetArch {
    pub open spec fn spec_is_hopper(self) -> bool {
        matches!(self, TargetArch::Sm90 | TargetArch::Sm90a)
    }

    pub open spec fn spec_is_blackwell(self) -> bool {
        matches!(self, TargetArch::Sm120 | TargetArch::Sm120a)
    }

    pub open spec fn spec_supports_wgmma(self) -> bool {
        matches!(self, TargetArch::Sm90a)
    }

    pub open spec fn spec_supports_setmaxnreg(self) -> bool {
        matches!(self, TargetArch::Sm90a | TargetArch::Sm120a)
    }
}

/// Shared-memory tile swizzle layouts.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum SwizzleKind {
    Linear,
    Pad16B,
    Xor32B,
    Xor64B,
    Xor128B,
}

/// Unsigned/float comparison predicates.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum CmpOp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

/// Element syntax kind for `.shared` declarations.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum SharedElemKind {
    B8,
    B64,
    F32,
    U32,
}

/// Symbolic launch grid extent.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum DimExpr {
    Const { val: u64 },
    Dim { dim_id: u32 },
    DivConst { dim_id: u32, divisor: u64 },
    CdivConst { dim_id: u32, divisor: u64 },
}

// `scalar_input_ok` and `input_bits_value_ok` compare decoded values, not
// storage codes. The interval [0, 0] admits both signs of floating-point zero.
/// Closed dyadic input value range `[lo, hi]`.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub struct CoreValueRange {
    pub lo: CoreDy,
    pub hi: CoreDy,
}

/// Kernel entry parameter ABI binding.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum CoreParamKind {
    Ptr { buf_id: u32 },
    ScalarDim { dim_id: u32 },
    TensorMap { map_id: u32 },
}

// Distinguish the parameter position from the object named by its kind.
// `f32_launch_valid` requires position i to have `param_id` i and point at
// buffer i; the Rust types alone do not impose that correspondence.
/// Declared entry parameter matching PTX `.param` signature order.
#[derive(PartialEq, Eq, Debug)]
pub struct CoreParamDecl {
    pub param_id: u32,
    pub name: Vec<u8>,
    pub kind: CoreParamKind,
}

// A `TensorMap` parameter names the descriptor by `map_id`; `buf_id` names
// its backing buffer. `oob_zero` is not permission for an out-of-range
// `Expr::Read` in the mathematical formula.
/// Declared TMA tensor-map descriptor bound to a global buffer.
#[derive(PartialEq, Eq, Debug)]
pub struct CoreTensorMapDecl {
    pub map_id: u32,
    pub buf_id: u32,
    pub box_dims: Vec<u32>,
    pub elem_strides: Vec<u32>,
    pub swizzle: SwizzleKind,
    pub oob_zero: bool,
}

// `count` is in elements, unlike byte alignment and element width. Keep the
// region declaration separate from the launch's aggregate byte budgets.
/// Declared static or dynamic `.extern .shared` memory region.
#[derive(PartialEq, Eq, Debug)]
pub struct CoreSharedDecl {
    pub region_id: u32,
    pub name: Vec<u8>,
    pub align_bytes: u32,
    pub elem_bytes: u32,
    pub count: u32,
    pub is_extern: bool,
    pub elem_kind: SharedElemKind,
}

/// Physical launch and ABI declarations for one entry point.
#[derive(PartialEq, Eq, Debug)]
pub struct CoreLaunch {
    pub entry_name: Vec<u8>,
    pub target_arch: TargetArch,
    pub block: [u32; 3],
    pub grid: [DimExpr; 3],
    pub static_smem_bytes: u32,
    pub dynamic_smem_bytes: u32,
    pub max_smem_limit: u32,
    pub maxnreg: Option<u32>,
    pub params: Vec<CoreParamDecl>,
    pub tensor_maps: Vec<CoreTensorMapDecl>,
    pub shared_regions: Vec<CoreSharedDecl>,
}

// For a dimension of 17 and divisor 8, DivConst gives 2 and CdivConst gives
// 3. Unlike tensor::extent for Extent::Div, DivConst does not demand an exact
// quotient. Zero divisors return a fallback zero; evaluating this function
// establishes neither a declared dimension ID nor a legal grid size.
pub open spec fn spec_eval_dim_expr(e: DimExpr, dim_env: spec_fn(u32) -> int) -> int {
    match e {
        DimExpr::Const { val } => val as int,
        DimExpr::Dim { dim_id } => dim_env(dim_id),
        DimExpr::DivConst { dim_id, divisor } => {
            if divisor == 0 {
                0
            } else {
                dim_env(dim_id) / (divisor as int)
            }
        },
        DimExpr::CdivConst { dim_id, divisor } => {
            if divisor == 0 {
                0
            } else {
                (dim_env(dim_id) + (divisor as int) - 1) / (divisor as int)
            }
        },
    }
}

} // verus!
