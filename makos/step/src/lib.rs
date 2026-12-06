#![forbid(unsafe_code)]
#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]

//! Pure-CPU single-step GPU command buffer representation (`StepGraph`),
//! single-pass exhaustive static verifier (`VerifiedStepGraph`), and
//! structured kernel `Candidate` splicing.

pub mod builder;
pub mod candidate;
pub mod ir;
pub mod profile;
pub mod verify;
pub mod weights;

pub use builder::StepBuilder;
pub use candidate::{
    Candidate, CandidateProvenance, CandidateTarget, ProvenanceKind, splice_and_verify,
    splice_candidate, tile_and_verify, tile_op_when,
};
pub use ir::{
    BatchRole, BufferDecl, BufferKind, CallArg, CallDecl, DType, Diagnostic, ErrorCategory,
    ExternOp, InputRole, LaunchArg, LaunchDecl, LaunchTarget, ModuleDecl, ModuleKind, OpDecl,
    OpImpl, OpParam, OutputRole, PackField, PackStruct, ParamAccess, ParamKind, ProgramDecl,
    ProgramKind, ScalarExpr, ScratchDecl, ShardAxis, StateDecl, StateKind, StateShardDecl,
    StepGraph, SwizzleMode, TensorMapBase, TensorMapDecl, TopologyDecl, VarDecl, VerifyErrors,
    WeightBind, WeightShard, WhenRange,
};
pub use profile::{
    BaselineSpec, BaselineTier, MAX_PROFILE_INHERITANCE_DEPTH, ProfileGates, ProfileHeader,
    ProfileKind, ProfileManifest, ResolvedBaseline, ResolvedGraphSource, ResolvedProfile,
    parse_profile_str, resolve_profile,
};
pub use verify::{
    VerifiedStepGraph, parse_target_sm, target_sm_compatible_with_device,
    tensormap_footprint_bytes, verify,
};
pub use weights::{
    CopySegment, HostTensors, RankAssignment, ResolvedWeightPlan, SafetensorsDir, TensorMeta,
    checked_shape_product, materialize_plan_to_host, read_disjoint_ops_to_host,
    resolve_weight_bind, sha256_hex, write_safetensors,
};
