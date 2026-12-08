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

//! Dev-only integration, verification, and whitebox testing facade for standalone `makos` model
//! packages (`[dev-dependencies]` only).
//!
//! Keeping this crate physically separate from `makos` prevents Cargo feature unification from
//! leaking `VeriCache`, `Pool`, `Engine`, `VmmStatePool`, or offline verification drivers into
//! model-package production `src/` targets during `cargo test`.

/// Pure-CPU `Pool` and `VeriCache` integration test helpers.
pub mod pool {
    #[doc(inline)]
    pub use makos_pool::{
        ArenaId, Checkpoint, CopyPlan, Denied, HydrateResult, KeyNamespace, Lease, NULL_SLOT_ID,
        PAGED_ARENA, PER_SEQ_ARENA, PageNode, Pool, PoolConfig, PoolError, PoolStats, PrefixIndex,
        PrefixMatch, StateSpec, TierKind, layout_fingerprint, layout_fingerprint_with_sharding,
        recommended_frame_size, recommended_per_seq_frame_size,
    };
    #[doc(inline)]
    pub use vericache::{
        ArenaConfig, CacheConfig, CacheError, DramTierConfig, EvictMode, ExternalStream,
        HostBacking, HostPinning, VeriCache,
    };

    /// Opens an in-memory pure-CPU `VeriCache` configured for `paged` and optional `per_seq`
    /// arenas matching `PoolConfig::from_specs`.
    pub fn open_cpu_test_cache(
        paged_frame_bytes: usize,
        paged_blocks: u32,
        per_seq: Option<(usize, u32)>,
    ) -> Result<VeriCache, CacheError> {
        let mut arenas = vec![ArenaConfig {
            id: PAGED_ARENA,
            name: "paged".to_owned(),
            block_size: paged_frame_bytes,
            reserved_prefix_blocks: 0,
            gpu: None,
            dram: Some(DramTierConfig {
                num_blocks: paged_blocks,
                backing: HostBacking::Owned { alignment: 4096 },
                pinning: HostPinning::None,
                rdma_capable: false,
            }),
            nvme: None,
        }];
        if let Some((slot_frame_bytes, slot_blocks)) = per_seq {
            arenas.push(ArenaConfig {
                id: PER_SEQ_ARENA,
                name: "per_seq".to_owned(),
                block_size: slot_frame_bytes,
                reserved_prefix_blocks: 1,
                gpu: None,
                dram: Some(DramTierConfig {
                    num_blocks: slot_blocks,
                    backing: HostBacking::Owned { alignment: 4096 },
                    pinning: HostPinning::None,
                    rdma_capable: false,
                }),
                nvme: None,
            });
        }
        let cfg = CacheConfig::multi_arena(0, arenas).with_version_quota(1 << 20);
        VeriCache::open(cfg)
    }

    /// Evicts and reclaims all unpinned resident blocks across the specified DRAM arenas.
    pub fn evict_and_reclaim_cpu_dram(cache: &mut VeriCache, arenas: &[ArenaId]) {
        for &arena in arenas {
            let mut entries = Vec::new();
            cache.snapshot_resident(arena, TierKind::Dram, &mut entries);
            for entry in entries {
                let _ = cache.evict(arena, entry.key, TierKind::Dram, EvictMode::IfUnpinned);
            }
            let _ = cache.reclaim(arena, TierKind::Dram, 64);
        }
    }
}

/// GPU end-to-end runners, scheduler harness, and VeriCache cascade helpers for `tests/gpu_*.rs`.
pub mod gpu {
    #[doc(inline)]
    pub use makos_cli::{
        CallTensorDump, GpuLogitsRunner, GpuSpanDiffRunner, SpanDiffLoadStats,
        dump_prompt_call_tensors,
    };
    #[doc(inline)]
    pub use makos_contract::{
        AbortFlag, FatalEngineError, FinishReason, History, QueuedRequest, RejectReason, RequestId,
        RequestUpdate, SchedulerHandle, SchedulerMetrics, StepOutputs, TenantId, TerminalState,
        TokenOutput,
    };
    #[doc(inline)]
    pub use makos_runtime::{
        GpuModelRunner, GpuSchedulerConfig, MultiTurnVeriCacheReport, ReclaimStepOutcome,
        RunTurnOutput, VeriCacheRunConfig, evict_all_cold_pages_and_wipe_vmm, prepare_gpu_capacity,
        spawn_gpu_scheduler,
    };
}

/// Verification corpora, Parquet baseline recording/evaluation, Span diffing, and step-trace I/O.
pub mod verify {
    #[doc(inline)]
    pub use makos_verify::{
        AlignedRegion, BatchInvariantConfig, BatchInvariantReport, BucketStats, CommandReport,
        Corpus, CorpusEntry, CorpusTier, DeltaChunk64, DeltaSnapshot64, E2eEvalConfig,
        E2eEvalReport, FactLine, FlipRecord, FlipRegretSummary, GeneratedTrajectory, GraphDiffPlan,
        LogitsBaseline, LogitsBaselineMeta, LogitsConversationRow, LogitsRunner, RecordConfig,
        RecordOutcome, RecordSampling, ResourceDiffMetrics, ResourceId, SMOKE_CORPUS_SHA256,
        STANDARD_CORPUS_SHA256, SpanDiffConfig, SpanDiffOutcome, SpanDiffReport, SpanDiffRunner,
        StepTraceRow, StepTraceWriter, TeacherForceItem, TeacherForceResult, TeacherForceStep,
        TopKStep, Verdict, VerifyError, bf16_to_f32, compute_range_io_sets,
        compute_step_kl_and_regret, diff_step_graphs, dtype_diff_metrics, evaluate_batch_invariant,
        evaluate_e2e_logits, f16_to_f32, f32_to_bf16, load_builtin_corpus, load_corpus_with_extra,
        log_softmax_teacher_force, log_softmax_top_k, parse_jsonl_entries, read_baseline_parquet,
        read_step_trace_parquet, record_baseline, run_span_diff, sample_from_logits,
        sample_from_logits_with_params, sha256_hex_bytes, verify_file_sha256,
        write_baseline_parquet,
    };
}

/// Whitebox CUDA engine and VMM inspection primitives for low-level reference-model GPU tests
/// (e.g., eager vs CUDA Graph parity, `swap_graph` atomicity, and per-page SHA-256 verification).
pub mod whitebox {
    #[doc(inline)]
    pub use makos_cuda::{
        BufferHandle, CudaContext, CudaError, Engine, EngineConfig, PendingStep, ProgramHandle,
        RankAssignment, ResidentCacheConfig, ResidentCacheSession, ResidentResources,
        SafetensorsDir, StatePoolCapacity, VarHandle, VmmStateLayout, VmmStatePool,
    };
}

/// Pure-CPU scheduler simulator and safetensors weight-binding verification helpers.
pub mod sim {
    #[doc(inline)]
    pub use makos_contract::{SchedulerDriver, SimConfig, SimScheduler};
    #[doc(inline)]
    pub use makos_step::{SafetensorsDir, resolve_weight_bind};
}

/// Optional HTTP/SSE serving test harness (`feature = "serve"`).
#[cfg(feature = "serve")]
pub mod serve {
    #[doc(inline)]
    pub use makos_serve::{
        DEFAULT_MAX_BODY_BYTES, EngineState, RunningServer, ServeConfig, ServeEngine, ServeError,
        TextFrontend, build_router, serve_with_handle, serve_with_scheduler,
        start_server_with_handle, start_server_with_scheduler,
    };
}
