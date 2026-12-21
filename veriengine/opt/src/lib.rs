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

//! Pure-CPU unified `StepGraph` optimization engine (`OpPatch`, `GraphPass`, `OptRecipe`),
//! swap-graph compatibility enforcement, and static `profiles/*.toml` inheritance resolution.

pub mod pass;
pub mod patch;
pub mod profile;

pub use pass::{
    CallSelector, FusePatternSpec, GraphPass, LaneRule, OptRecipe, PatchSource, PatternArgBinding,
    WhenTile, apply_passes, apply_patch, compile_recipe, load_recipe_file, parse_recipe_json,
    parse_recipe_toml, tile_op,
};
pub use patch::{OpCandidate, OpPatch, PatchProvenance, baseline_patch_for_op};
pub use profile::{
    BaselineSpec, BaselineTier, MAX_PROFILE_INHERITANCE_DEPTH, ProfileGates, ProfileHeader,
    ProfileKind, ProfileManifest, ResolvedBaseline, ResolvedGraphSource, ResolvedProfile,
    parse_profile_str, resolve_profile,
};
pub use veriengine_step::verify_swap_graph_compatible;

#[cfg(test)]
pub(crate) mod test_util {
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    static DIR_COUNTER: AtomicU64 = AtomicU64::new(0);

    pub(crate) struct TestTempDir {
        pub(crate) path: PathBuf,
    }

    impl TestTempDir {
        pub(crate) fn new(label: &str) -> Self {
            let seq = DIR_COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "veriengine-opt-{label}-{}-{seq}",
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).unwrap();
            Self { path }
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
