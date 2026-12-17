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

//! Pure-CPU calibrated trace-replay simulator, randomized property-testing harness, and
//! anonymized request-trace JSONL recording for generic [`veriengine_contract::SchedulerFactory`]
//! implementations.

pub mod backend;
pub mod property;
pub mod replay;
pub mod trace;

pub use backend::SimBackend;
pub use property::{
    PropertyFailure, PropertySuiteConfig, PropertySuiteReport, generate_stress_trace,
    run_scheduler_property_suite, shrink_counterexample,
};
pub use replay::{SimReport, SimRunConfig, run_trace_replay};
pub use trace::AnonymizedRequestTraceWriter;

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
                "veriengine-sim-{label}-{}-{seq}",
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
