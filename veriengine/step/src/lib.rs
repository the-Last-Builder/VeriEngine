#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]
#![cfg_attr(
    not(test),
    deny(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::todo,
        clippy::unimplemented,
        clippy::unreachable,
        clippy::fn_params_excessive_bools,
        clippy::dbg_macro,
        clippy::print_stdout,
    )
)]

//! Pure-CPU minimal orthogonal single-step GPU command buffer IR (`StepGraph`),
//! single-pass exhaustive static verifier (`VerifiedStepGraph`), shared multi-lane
//! dependency analysis (`ScheduleAnalysis`), and unified workspace/local-temp arena planner.

pub mod builder;
pub mod dtype_conv;
pub mod ir;
pub mod schedule;
pub mod verify;
pub mod workspace_plan;

use sha2::{Digest, Sha256};

pub use builder::{
    CallBuilder, CollectiveLaunchBuilder, GemmLaunchBuilder, KernelLaunchBuilder, OpBuilder,
    ProgramBuilder, StepBuilder,
};
pub use dtype_conv::{bf16_to_f32, f16_to_f32, f32_to_bf16};
pub use ir::{
    Access, BufId, BufferDecl, BufferKind, CallArg, CallDecl, CallId, CollectiveOp, DType,
    Diagnostic, DimExpr, DimExprError, ErrorCategory, GroupDecl, GroupId, KernelArg, LaunchAction,
    LaunchSpec, LocalIdx, LocalTempDecl, ModuleDecl, ModuleId, ModuleKind, OpDecl, OpId, OpParam,
    OpResource, PackField, PackStruct, ParamIdx, ParamKind, ProgramDecl, ProgramId, ProgramKind,
    ResourceSlice, STATE_FRAME_ALIGNMENT_BYTES, STATE_PLANE_ALIGNMENT_BYTES, ScalarConst,
    StateDecl, StateId, StateKind, StateShardDecl, StepGraph, StepGraphIr, SwizzleMode,
    TensorMapDecl, VarDecl, VarId, VerifyErrors, WeightOrigin, WhenRange, collect_dim_groups,
    collect_dim_vars, encode_scalar_le_bytes, eval_dim_vars, eval_dim_vars_with_ranks,
    from_graph_ir, graph_ir, graph_ir_mut, into_graph_ir, max_dim_bound, max_dim_bound_with_groups,
    substitute_dim_params,
};
pub use schedule::{ScheduleAnalysis, VectorClock, derive_minimal_after};
pub use verify::{
    VerifiedStepGraph, is_valid_sha256, is_valid_target_sm, parse_target_sm,
    target_sm_compatible_with_device, target_sms_compatible, tensormap_footprint_bytes,
    tensormap_footprint_bytes_from_values, verify, verify_swap_graph_compatible,
};
pub use workspace_plan::{
    CallLocalKey, WORKSPACE_ALIGNMENT_BYTES, WorkspacePlan, WorkspaceSlot, plan_workspace_reuse,
};

/// Encodes a 32-byte digest as a lowercase 64-character hex string.
pub(crate) fn encode_hex_32(digest: &[u8; 32]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(64);
    for &byte in digest {
        out.push(HEX[(byte >> 4) as usize] as char);
        out.push(HEX[(byte & 0x0f) as usize] as char);
    }
    out
}

/// Computes a lowercase 64-character hex SHA-256 digest of `bytes`.
#[must_use]
pub fn sha256_hex(bytes: &[u8]) -> String {
    let digest: [u8; 32] = Sha256::digest(bytes).into();
    encode_hex_32(&digest)
}
