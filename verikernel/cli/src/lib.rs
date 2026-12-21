//! Certified `.cubin` assembler and `veriengine::opt::OpCandidate` packager.
//!
//! Only a proof-carrying [`verikernel_check::CheckedKernel`] produced by
//! `verikernel_check::verify` can be assembled and packaged.

#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]
#![deny(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::todo,
    clippy::unimplemented,
    clippy::dbg_macro,
    clippy::print_stdout
)]

pub mod candidate;
pub mod graph_manifest;
pub mod package;
pub mod step_graph;

pub use candidate::{
    CandidateError, DTypeJson, DimExprJson, KernelArgJson, LaunchActionJson, LaunchSpecJson,
    LocalTempDeclJson, ModuleDeclJson, ModuleKindJson, OpCandidateJson, OpResourceJson,
    PatchProvenanceJson, ResourceSliceJson, SwizzleModeJson, TensorMapDeclJson, build_candidate,
    target_arch_str,
};
pub use graph_manifest::{
    CallBindingJson, CallSubmissionJson, CoreDyJson, ExtentJson, GraphManifestJson, SlotDeclJson,
    SlotKindJson, StateTransitionJson, StorageJson, ValueRangeJson,
};
pub use package::{
    PackageError, PackageSpec, PackagedArtifact, PackagedGraph, PtxasReport, package_checked_graph,
    package_checked_kernel, parse_ptxas_report, sha256_hex,
};
