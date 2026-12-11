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

//! Dev-only integration, verification, simulation, and whitebox testing facade for standalone
//! `makos` model packages and pure-CPU scheduling policies (`[dev-dependencies]` only).
//!
//! Default features are 100% pure-CPU and zero-CUDA (`pool`, `opt`, `verify`, `bench`, `sim`).
//! Opt into `feature = "gpu"` for live GPU integration and whitebox tests (`gpu`, `whitebox`)
//! and `feature = "serve"` for HTTP/SSE server integration tests (`serve`).
//!
//! For a compiler-verified single-file interface reference, see `makos/testing/TESTING_API.rs`.

/// Pure-CPU `Pool` and `VeriCache` integration test helpers.
pub mod pool {
    #[doc(inline)]
    pub use makos_contract::state_specs_from_graph;
    #[doc(inline)]
    pub use makos_pool::{
        ArenaId, Checkpoint, CopyPlan, HydrateResult, KeyNamespace, Lease, PAGED_ARENA,
        PER_SEQ_ARENA, PageNode, Pool, PoolConfig, PoolStats, PrefixIndex, PrefixMatch, StateShard,
        TierKind, layout_fingerprint, layout_fingerprint_with_sharding, recommended_frame_size,
        recommended_per_seq_frame_size,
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

/// Offline `StepGraph` optimization passes (`OpPatch`, `OptRecipe`), profile/kernel-index
/// validators, driver role projection, weight plan derivation, and workspace planning helpers.
pub mod opt {
    #[doc(inline)]
    pub use makos_contract::{GraphRoleBindings, ProgramRoleBindings, WeightPlan, WeightSpec};
    #[doc(inline)]
    pub use makos_opt::{
        BaselineSpec, BaselineTier, CallSelector, FusePatternSpec, GraphPass, KernelIndexFamily,
        KernelIndexManifest, KernelPickEntry, KernelVariantEntry, LaneRule, OpCandidate, OpPatch,
        OptRecipe, PatchProvenance, PatchSource, PatternArgBinding, ProfileGates, ProfileHeader,
        ProfileKind, ProfileManifest, ProvenanceKind, ResolvedBaseline, ResolvedGraphSource,
        ResolvedProfile, WhenTile, apply_passes, apply_patch, baseline_patch_for_op,
        compile_recipe, format_kernel_index_toml, load_recipe_file, parse_kernel_index_toml,
        parse_profile_str, parse_recipe_json, parse_recipe_toml, resolve_profile, tile_op,
        validate_kernel_index,
    };
    #[doc(inline)]
    pub use makos_step::{
        CallLocalKey, WORKSPACE_ALIGNMENT_BYTES, WorkspacePlan, WorkspaceSlot, plan_workspace_reuse,
    };
}

/// Correctness verification corpora, `.logits` baseline recording/evaluation, Span diffing, and
/// isolated op sandboxing.
pub mod verify {
    #[doc(inline)]
    pub use makos_verify::{
        AlignedRegion, BatchInvariantConfig, BatchInvariantReport, BucketStats, CommandReport,
        Corpus, CorpusEntry, CorpusTier, DeltaChunk64, DeltaSnapshot64, FactLine, FlipRecord,
        FlipRegretSummary, GeneratedTrajectory, GraphDiffPlan, IsolatedOpProbe, LogitsBaseline,
        LogitsBaselineMeta, LogitsConversationRow, LogitsEvalConfig, LogitsEvalReport,
        LogitsRunner, RecordConfig, RecordOutcome, RecordSampling, ResourceDiffMetrics, ResourceId,
        SMOKE_CORPUS_SHA256, STANDARD_CORPUS_SHA256, SandboxOutcome, SandboxReport, SpanDiffConfig,
        SpanDiffOutcome, SpanDiffReport, SpanDiffRunner, TeacherForceItem, TeacherForceResult,
        TeacherForceStep, TopKStep, Verdict, bf16_to_f32, boundary_var_assignments,
        build_isolated_op_probe_graph, check_buffer_bytes_finite, compute_range_io_sets,
        compute_step_kl_and_regret, diff_step_graphs, dtype_diff_metrics, evaluate_batch_invariant,
        evaluate_logits, f16_to_f32, f32_to_bf16, fill_finite_sandbox_bytes, load_builtin_corpus,
        load_corpus_with_extra, log_softmax_teacher_force, log_softmax_top_k, parse_jsonl_entries,
        read_logits_baseline, record_baseline, run_span_diff, sample_from_logits,
        sample_from_logits_with_params, verify_file_sha256, write_logits_baseline,
    };
}

/// Benchmarking suite, JSONL step-trace I/O, workload synthesis, minimal `when` DP, and objective
/// CUPTI profiling.
pub mod bench {
    #[doc(inline)]
    pub use makos_bench::{
        BenchConfig, BenchSide, BenchSuiteReport, BucketMeasurement, CandidateBenchOutcome,
        CandidateStatus, DEFAULT_MAX_FIDELITY_REL_ERROR, GuardCheckSummary, GuardMeasurement,
        KernelBubble, OpHotspotSummary, ProfileKernelEvent, ProfileSummary, ShapeGapWarning,
        SolvedWhenInterval, StepTraceRow, StepTraceWriter, WorkloadBucket, WorkloadHeader,
        WorkloadSpec, WorkloadSynthConfig, analyze_profile, analyze_profile_segments,
        format_workload_toml, median_f64, parse_workload_toml, read_step_trace, run_bench_suite,
        run_bench_suite_with_graphs, solve_minimal_when_intervals, synthesize_workload,
        weighted_gpu_seconds,
    };
    #[doc(inline)]
    pub use makos_contract::StepTraceSink;
}

/// Pure-CPU scheduler trace-replay simulation, randomized property testing, anonymized
/// request-trace recording, calibration tables, and safetensors weight-binding verification helpers.
pub mod sim {
    #[doc(inline)]
    pub use makos_contract::{
        AnonymizedRequestEvent, AnonymizedRequestTraceWriter, BenchLatencyEntry, BenchLatencyTable,
        RequestTraceSink, SchedulerDriver, SchedulerHandle, SimConfig, SimScheduler,
        VeriCacheCurve, format_request_trace_jsonl, parse_request_trace_jsonl,
    };
    #[doc(inline)]
    pub use makos_sim::{
        PropertyFailure, PropertySuiteConfig, PropertySuiteReport, SimBackend, SimReport,
        SimRunConfig, generate_stress_trace, run_scheduler_property_suite, run_trace_replay,
        shrink_counterexample,
    };
    #[doc(inline)]
    pub use makos_weights::{SafetensorsDir, resolve_weight_bind};
}

/// GPU end-to-end runners, scheduler harness, and VeriCache cascade helpers (`feature = "gpu"`).
#[cfg(feature = "gpu")]
pub mod gpu {
    #[doc(inline)]
    pub use makos_cli::{
        CallTensorDump, GpuBenchSide, GpuLogitsRunner, GpuSpanDiffRunner, SANDBOX_OUTCOME_PREFIX,
        SpanDiffLoadStats, dump_prompt_call_tensors, run_candidate_sandbox_subprocess,
        run_isolated_op_sandbox_in_process, run_sandbox_subprocess, run_sandbox_subprocess_ms,
    };
    #[doc(inline)]
    pub use makos_runtime::{
        GpuBackend, GpuModelRunner, GpuSchedulerConfig, MultiTurnVeriCacheReport,
        ReclaimStepOutcome, RunTurnOutput, ShapeBucketingConfig, VeriCacheRunConfig,
        evict_all_cold_pages_and_wipe_vmm, prepare_gpu_capacity, spawn_gpu_scheduler,
        spawn_gpu_scheduler_with,
    };
}

/// Whitebox CUDA engine and VMM inspection primitives for low-level reference-model GPU tests
/// (`feature = "gpu"`).
#[cfg(feature = "gpu")]
pub mod whitebox {
    #[doc(inline)]
    pub use makos_cuda::debug::{EngineDebug, L2CacheFlusher, StatePoolDebug};
    #[doc(inline)]
    pub use makos_cuda::{
        BufferHandle, CacheSession, CacheSessionConfig, ComputeStreamRef, CudaContext, CudaError,
        CuptiSession, CuptiTimestampSource, CuptiTraceCapture, EmptyTensors, Engine, EngineConfig,
        KernelTimingRecord, PendingStep, ProgramHandle, RankAssignment, StatePoolCapacity,
        StatePools, StateSpan, VarHandle, VmmStateLayout, VmmStatePool,
    };
    #[doc(inline)]
    pub use makos_weights::SafetensorsDir;
}

/// Optional HTTP/SSE serving test harness (`feature = "serve"`).
#[cfg(feature = "serve")]
pub mod serve {
    #[doc(inline)]
    pub use makos_serve::{
        DEFAULT_MAX_BODY_BYTES, EngineState, RunningServer, ServeConfig, ServeEngine, build_router,
        serve_with_handle, serve_with_scheduler, start_server_with_handle,
        start_server_with_scheduler,
    };
}
