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

//! Pure-CPU, model-agnostic benchmarking, trace recording, workload synthesis, and objective
//! CUPTI profiling core for `veriengine`.

pub mod profile;
pub mod suite;
pub mod trace;
pub mod when_dp;
pub mod workload;

pub use profile::{
    KernelBubble, OpHotspotSummary, ProfileKernelEvent, ProfileSummary, analyze_profile,
    analyze_profile_segments,
};
pub use suite::{
    BenchConfig, BenchSide, BenchSuiteReport, BucketMeasurement, CandidateBenchOutcome,
    CandidateStatus, GuardCheckSummary, GuardMeasurement, median_f64, run_bench_suite,
    run_bench_suite_with_graphs, weighted_gpu_seconds,
};
pub use trace::{StepTraceRow, StepTraceWriter, read_step_trace};
pub use when_dp::{ShapeGapWarning, SolvedWhenInterval, solve_minimal_when_intervals};
pub use workload::{
    DEFAULT_MAX_FIDELITY_REL_ERROR, WorkloadBucket, WorkloadHeader, WorkloadSpec,
    WorkloadSynthConfig, format_workload_toml, parse_workload_toml, synthesize_workload,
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
            let path = std::env::temp_dir().join(format!(
                "veriengine-bench-{label}-{}-{seq}",
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).unwrap();
            Self { path }
        }

        pub(crate) fn join(&self, rel: impl AsRef<Path>) -> PathBuf {
            self.path.join(rel)
        }
    }

    impl Drop for TestTempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }
}
