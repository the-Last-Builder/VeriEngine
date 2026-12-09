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
        clippy::dbg_macro,
        clippy::print_stdout,
    )
)]

//! Pure-CPU single-step GPU command buffer representation (`StepGraph`),
//! single-pass exhaustive static verifier (`VerifiedStepGraph`), and
//! structured kernel `Candidate` splicing.

pub mod artifact;
pub mod builder;
pub mod candidate;
pub mod dtype_conv;
pub mod ir;
pub mod manifest;
pub mod profile;
pub mod recipe;
pub mod verify;
pub mod weights;
pub mod workspace_plan;

pub use artifact::{
    check_device_sm_compatibility, check_sass_text_for_peer_multicast, decode_sha256_hex,
    extract_device_images, extract_nv_fatbin_images, load_verified_artifact_bytes,
    scan_peer_sass_forbidden, verify_artifact_sha256,
};
pub use builder::{CallBuilder, ProgramBuilder, StepBuilder};
pub use candidate::{
    Candidate, CandidateProvenance, CandidateTarget, ProvenanceKind, baseline_candidate_for_op,
    splice_and_verify, splice_candidate, tile_and_verify, tile_op_when,
};
pub use dtype_conv::{bf16_to_f32, f16_to_f32, f32_to_bf16};
pub use ir::{
    BatchRole, BufferDecl, BufferKind, CallArg, CallDecl, DType, Diagnostic, ErrorCategory,
    ExternOp, InputRole, LaunchArg, LaunchDecl, LaunchTarget, ModuleDecl, ModuleKind, OpDecl,
    OpImpl, OpParam, OutputRole, PackField, PackStruct, ParamAccess, ParamKind, ProgramDecl,
    ProgramKind, ScalarExpr, ScratchDecl, ShardAxis, StateDecl, StateKind, StateShardDecl,
    StepGraph, SwizzleMode, TensorMapBase, TensorMapDecl, TopologyDecl, VarDecl, VerifyErrors,
    WeightBind, WeightShard, WhenRange,
};
pub use manifest::{
    CompoundExprSpec, ExprSpec, ExternSpec, LaunchArgSpec, LaunchSpec, ManifestBindings,
    MaterializedManifest, ModuleManifestEntry, OffsetResourceArgSpec, OpManifest, OpManifestEntry,
    OpParamSpec, PackArgSpec, PackFieldSpec, ScalarArgSpec, ScratchSpec, StructuredLaunchArgSpec,
    TensorMapArgSpec, U64Spec, WhenSpec, load_op_manifest, parse_op_manifest_json,
    parse_op_manifest_toml,
};
pub use profile::{
    BaselineSpec, BaselineTier, MAX_PROFILE_INHERITANCE_DEPTH, ProfileGates, ProfileHeader,
    ProfileKind, ProfileManifest, ResolvedBaseline, ResolvedGraphSource, ResolvedProfile,
    parse_profile_str, resolve_profile,
};
pub use recipe::{
    CandidateSource, FusePatternSpec, PatternArgBinding, RecipeTransform, StepRecipe,
    WhenTileEntry, compile_recipe, load_recipe_file, parse_recipe_json, parse_recipe_toml,
    verify_swap_graph_compatible_cpu,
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
pub use workspace_plan::{
    WORKSPACE_ALIGNMENT_BYTES, WorkspacePlan, WorkspaceSlot, plan_workspace_reuse,
};

#[cfg(test)]
pub(crate) mod test_util {
    use std::fs;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU64, Ordering};

    static DIR_COUNTER: AtomicU64 = AtomicU64::new(0);

    pub(crate) struct TestTempDir {
        pub(crate) path: PathBuf,
    }

    impl TestTempDir {
        pub(crate) fn new(label: &str) -> Self {
            let seq = DIR_COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir()
                .join(format!("makos-step-{label}-{}-{seq}", std::process::id()));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).unwrap();
            Self { path }
        }

        pub(crate) fn join(&self, rel: impl AsRef<Path>) -> PathBuf {
            self.path.join(rel)
        }

        pub(crate) fn write(&self, rel: &str, content: &str) -> PathBuf {
            let full = self.path.join(rel);
            if let Some(parent) = full.parent() {
                fs::create_dir_all(parent).unwrap();
            }
            fs::write(&full, content).unwrap();
            full
        }
    }

    impl Drop for TestTempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }
}
