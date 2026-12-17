//! Untrusted witness schema and the checked capability issued by the verified checker.
pub use crate::ir_aux::CheckDomain;
pub use crate::profile::{hw_profile, target_supports_setmaxnreg, target_supports_wgmma};
#[cfg(verus_only)]
pub use verikernel_hardware_numerics::spec_hw_profile;
pub use verikernel_hardware_numerics::{HwArchCaps, HwNumericProfile};
pub use verikernel_ptx_semantics::ir::*;
pub use verikernel_spec_model::SpecRat;
pub use verikernel_spec_model::{
    CmpOp, CoreBufferSpec, CoreDimBound, CoreDy, CoreErrorEnvelope, CoreLaunch, CoreOpKind,
    CoreOpSpec, CoreParamDecl, CoreParamKind, CoreSharedDecl, CoreTensorMapDecl, CoreTolerance,
    CoreValueRange, DType, DimExpr, SharedElemKind, SwizzleKind, TargetArch,
};
use vstd::prelude::*;

verus! {

/// Logical tensor role of a shared-memory tile slice.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum TileRole {
    ContractLhs,
    ContractRhs,
    AttnQ,
    AttnK,
    AttnV,
    EpilogueOut,
}

/// Untrusted description of one tile sub-slice loaded into shared memory.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub struct StageSliceWitness {
    pub smem_region_id: u32,
    pub base_offset: u32,
    pub stage_stride: u32,
    pub tile_bytes: u32,
    pub map_id: u32,
    pub buf_id: u32,
    pub swizzle: SwizzleKind,
    pub role: TileRole,
    pub logical_rows: u32,
    pub logical_cols: u32,
    pub row_offset_in_cta: u32,
    pub col_offset_in_cta: u32,
}

/// Untrusted description of an N-stage producer/consumer `mbarrier` ring channel.
#[derive(PartialEq, Eq, Debug)]
pub struct RingChannelWitness {
    pub full_mb_region: u32,
    pub empty_mb_region: u32,
    pub n_stages: u32,
    pub consumer_threads: u32,
    pub stage_tx_bytes: u32,
    pub slices: Vec<StageSliceWitness>,
}

/// One axis of an untrusted N-D tiled output coverage certificate.
#[derive(PartialEq, Eq, Debug)]
pub struct AxisPartitionWitness {
    pub dim_expr: DimExpr,
    pub cta_axis: Option<u8>,
    pub reversed_cta: bool,
    pub tile_size: u32,
    pub sub_tiles: u32,
    pub sub_tile_order: Vec<u32>,
    pub sub_tile_inverse: Vec<u32>,
}

/// Untrusted N-D tiled output coverage certificate (checked in O(#sub_tiles) by `partition_nd`).
#[derive(PartialEq, Eq, Debug)]
pub struct TilePartitionWitness {
    pub out_buf_id: u32,
    pub axes: Vec<AxisPartitionWitness>,
}

/// Untrusted mapping of one GEMM accumulator tile register tuple to CTA-local `(m_tile, n_tile)`.
#[derive(PartialEq, Eq, Debug)]
pub struct GemmAccBinding {
    pub m_tile_idx: u32,
    pub n_tile_idx: u32,
    pub regs: Vec<RegF32>,
}

/// Untrusted witness for a looped BF16 Tensor Core GEMM kernel (`mma.sync` or `wgmma`).
#[derive(PartialEq, Eq, Debug)]
pub struct GemmWitness {
    pub tile_m: u32,
    pub tile_n: u32,
    pub tile_k: u32,
    pub producer_wg: u32,
    pub consumer_wgs: Vec<u32>,
    pub ring: RingChannelWitness,
    pub uses_wgmma: bool,
    pub acc_bindings: Vec<GemmAccBinding>,
    pub epilogue_partition: TilePartitionWitness,
}

/// Untrusted mapping of one query row's online-softmax `(m, l, O)` state inside a consumer warp/WG.
#[derive(PartialEq, Eq, Debug)]
pub struct AttnRowStateWitness {
    pub row_in_warp: u32,
    pub m_reg: RegF32,
    pub l_reg: RegF32,
    pub o_regs: Vec<RegF32>,
}

/// Untrusted witness for a 4D Causal GQA FlashAttention kernel (`mma.sync` or `wgmma`).
#[derive(PartialEq, Eq, Debug)]
pub struct AttentionWitness {
    pub tile_q: u32,
    pub tile_kv: u32,
    pub head_dim: u32,
    pub gqa_group: u32,
    pub producer_wg: u32,
    pub consumer_wgs: Vec<u32>,
    pub q_mb_region: u32,
    pub q_tx_bytes: u32,
    pub q_slices: Vec<StageSliceWitness>,
    pub kv_ring: RingChannelWitness,
    pub uses_wgmma: bool,
    pub reverse_q_cta_z: bool,
    pub scale_in_log2_domain: bool,
    pub causal_mask_neg_bits: u32,
    pub neg_init_bits: u32,
    pub row_states: Vec<AttnRowStateWitness>,
    pub epilogue_partition: TilePartitionWitness,
}

/// Untrusted witness for a 1D elementwise kernel.
#[derive(PartialEq, Eq, Debug)]
pub struct ElementwiseWitness {
    pub items_per_thread: u32,
    pub partition: TilePartitionWitness,
}

/// Top-level untrusted witness submitted alongside `(CoreOpSpec, CoreLaunch, KernelProgram)`.
#[derive(PartialEq, Eq, Debug)]
pub enum KernelWitness {
    Gemm(GemmWitness),
    Attention(AttentionWitness),
    Elementwise(ElementwiseWitness),
}

/// Rejection verdict distinguishing confirmed contract violation (`Fail`) from missing evidence
/// or unsupported construct (`Inconclusive`).
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum RejectVerdict {
    Fail,
    Inconclusive,
}

/// Structured machine-readable rejection reason across all five verification domains.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum RejectCode {
    // Contract
    InvalidEntryName,
    InvalidBlockDims,
    InvalidGridDims,
    InvalidDimBound,
    InvalidBufferSpec,
    WritableBufferAlias,
    InvalidParamBinding,
    InvalidTensorMap,
    InvalidSharedDecl,
    SmemExceedsLimit,
    UnsupportedArchFeature,
    InvalidRegisterIndex,
    InvalidAxioms,
    // Memory
    GlobalOutOfBounds,
    SharedOutOfBounds,
    SharedAlignmentViolation,
    SharedDataRace,
    SharedUninitRead,
    SwizzleLayoutMismatch,
    // Sync & Progress
    MbarrierProtocolViolation,
    MbarrierTxBytesMismatch,
    MbarrierParityMismatch,
    MissingAsyncProxyFence,
    WgmmaHazardBeforeWait,
    BulkGroupHazardBeforeWait,
    UniformBarrierDivergence,
    LoopNonTerminating,
    LoopStepMismatch,
    // Functional
    SpecKindMismatch,
    FragmentCoordMismatch,
    ReductionCoverageGap,
    ReductionCoverageDuplicate,
    CausalMaskMismatch,
    AttentionWeightValueMismatch,
    AttentionLateRescale,
    AttentionWrongDenominator,
    OutputCoverageIncomplete,
    OutputCoverageOverlap,
    OutputValueMismatch,
    // Numerics
    InsufficientAccumulatorPrecision,
    DenominatorUnderflowRisk,
    OutputNotProvablyFinite,
    ErrorExceedsTolerance,
    // Missing evidence / unsupported shape
    WitnessMismatch,
    UnsupportedInstructionPattern,
}

/// Detailed diagnostic returned when `check_certified_kernel` refuses to issue a `CheckedProgram`.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub struct CheckRejection {
    pub verdict: RejectVerdict,
    pub domain: CheckDomain,
    pub site_id: u32,
    pub code: RejectCode,
}

/// Unforgeable certified kernel capability: can only be constructed by `verikernel-certified`'s
/// verified checker after all five verification domains pass.
#[derive(PartialEq, Eq, Debug)]
pub struct CheckedProgram {
    spec: CoreOpSpec,
    launch: CoreLaunch,
    program: KernelProgram,
    profile: HwNumericProfile,
    proof_digest: u64,
}

impl CheckedProgram {
    pub closed spec fn spec_view(&self) -> CoreOpSpec {
        self.spec
    }

    pub closed spec fn launch_view(&self) -> CoreLaunch {
        self.launch
    }

    pub closed spec fn program_view(&self) -> KernelProgram {
        self.program
    }

    pub closed spec fn profile_view(&self) -> HwNumericProfile {
        self.profile
    }

    pub closed spec fn proof_digest_view(&self) -> u64 {
        self.proof_digest
    }

    /// Internal constructor restricted strictly to `verikernel-certified`.
    pub(crate) fn new_checked(
        spec: CoreOpSpec,
        launch: CoreLaunch,
        program: KernelProgram,
        profile: HwNumericProfile,
        proof_digest: u64,
    ) -> (res: Self)
        requires
            spec_reg_counts_valid(&program),
            profile == spec_hw_profile(launch.target_arch),
        ensures
            res.spec_view() == spec,
            res.launch_view() == launch,
            res.program_view() == program,
            res.profile_view() == profile,
            res.proof_digest_view() == proof_digest,
            spec_reg_counts_valid(&res.program_view()),
    {
        CheckedProgram { spec, launch, program, profile, proof_digest }
    }

    pub fn spec(&self) -> (res: &CoreOpSpec)
        ensures
            *res == self.spec_view(),
    {
        &self.spec
    }

    pub fn launch(&self) -> (res: &CoreLaunch)
        ensures
            *res == self.launch_view(),
    {
        &self.launch
    }

    pub fn program(&self) -> (res: &KernelProgram)
        ensures
            *res == self.program_view(),
    {
        &self.program
    }

    pub fn profile(&self) -> (res: &HwNumericProfile)
        ensures
            *res == self.profile_view(),
    {
        &self.profile
    }

    pub fn proof_digest(&self) -> (res: u64)
        ensures
            res == self.proof_digest_view(),
    {
        self.proof_digest
    }
}

/// Helper constructor for `CheckRejection`.
pub fn reject(verdict: RejectVerdict, domain: CheckDomain, site_id: u32, code: RejectCode) -> (res:
    CheckRejection)
    ensures
        res.verdict == verdict,
        res.domain == domain,
        res.site_id == site_id,
        res.code == code,
{
    CheckRejection { verdict, domain, site_id, code }
}

} // verus!
