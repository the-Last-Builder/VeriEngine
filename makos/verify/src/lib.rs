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

//! Pure-CPU, model-agnostic verification core for `makos`.
//!
//! Provides:
//! - Unified machine-friendly reporting (`PASS` / `FAIL` / `INCONCLUSIVE`);
//! - Two built-in fixed-SHA-256 conversation corpora (`smoke` / `standard`) plus custom corpus loading;
//! - Self-calibrated `e2e-logits` recording, Parquet baseline I/O, KL / SE / flip-regret scoring,
//!   and strict `batch_invariant` verification over the pure-CPU [`LogitsRunner`] abstraction;
//! - Static `StepGraph` call alignment and 64-byte write-set delta Span differential replay over
//!   the pure-CPU [`SpanDiffRunner`] abstraction.

pub mod corpus;
pub mod e2e_logits;
pub mod error;
pub mod parquet_io;
pub mod report;
pub mod runner;
pub mod span_diff;
pub mod step_trace;

pub use corpus::{
    ChatMessage, ChatRole, Corpus, CorpusEntry, CorpusTier, SMOKE_CORPUS_SHA256,
    STANDARD_CORPUS_SHA256, load_builtin_corpus, load_corpus_with_extra, parse_jsonl_entries,
    sha256_hex_bytes,
};
pub use e2e_logits::{
    BatchInvariantConfig, BatchInvariantReport, BucketStats, E2eEvalConfig, E2eEvalReport,
    FlipRecord, FlipRegretSummary, LogitsBaseline, LogitsBaselineMeta, LogitsConversationRow,
    RecordConfig, RecordOutcome, compute_step_kl_and_regret, evaluate_batch_invariant,
    evaluate_e2e_logits, record_baseline,
};
pub use error::VerifyError;
pub use parquet_io::{read_baseline_parquet, verify_file_sha256, write_baseline_parquet};
pub use report::{CommandReport, FactLine, Verdict};
pub use runner::{
    GeneratedTrajectory, LogitsRunner, RecordSampling, ResourceId, SpanDiffRunner,
    TeacherForceItem, TeacherForceResult, TeacherForceStep, TopKStep, bf16_to_f32, f16_to_f32,
    f32_to_bf16, log_softmax_teacher_force, log_softmax_top_k, sample_from_logits,
    sample_from_logits_with_params,
};
pub use span_diff::{
    AlignedRegion, DeltaChunk64, DeltaSnapshot64, GraphDiffPlan, ResourceDiffMetrics,
    SpanDiffConfig, SpanDiffOutcome, SpanDiffReport, compute_range_io_sets, diff_step_graphs,
    dtype_diff_metrics, run_span_diff,
};
pub use step_trace::{StepTraceRow, StepTraceWriter, read_step_trace_parquet};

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
                .join(format!("makos-verify-{label}-{}-{seq}", std::process::id()));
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
