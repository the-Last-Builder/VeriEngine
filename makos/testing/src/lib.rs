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
//! For compiler-verified role-scoped testing interface references, see `makos/testing/api/`
//! (`sim.rs`, `cpu.rs`, and `gpu.rs`) indexed by `makos/sdk/api/INDEX.md`.

/// Pure-CPU `Pool` and `VeriCache` integration test helpers.
pub mod pool {
    use makos_step::Diagnostic;
    use std::num::NonZeroUsize;
    use vericache::{
        ArenaConfig, CacheConfig, DramTierConfig, EvictMode, ExternalStream, HostBacking,
        HostPinning, StreamId, VeriCache,
    };

    #[doc(inline)]
    pub use makos_contract::state_specs_from_graph;
    #[doc(inline)]
    pub use makos_pool::{
        ArenaId, Checkpoint, CopyPlan, HydrateResult, KeyNamespace, Lease, PAGED_ARENA,
        PER_SEQ_ARENA, PageNode, Pool, PoolConfig, PoolStats, TierKind, layout_fingerprint,
        recommended_frame_size, recommended_per_seq_frame_size,
    };

    /// Opens an in-memory pure-CPU `VeriCache` configured for `paged` and optional `per_seq`
    /// arenas matching `PoolConfig::from_specs`.
    pub fn open_cpu_test_cache(
        paged_frame_bytes: usize,
        paged_blocks: u32,
        per_seq: Option<(usize, u32)>,
    ) -> Result<VeriCache, Diagnostic> {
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
        VeriCache::open(cfg).map_err(|err| {
            Diagnostic::verify(
                "vericache.open",
                "valid CPU test VeriCache configuration",
                err.to_string(),
                "failed to open CPU test VeriCache",
            )
        })
    }

    /// Registers a non-zero virtual stream handle on a pure-CPU test `VeriCache`.
    pub fn register_cpu_test_stream(
        cache: &mut VeriCache,
        raw_handle: usize,
    ) -> Result<StreamId, Diagnostic> {
        let nz = NonZeroUsize::new(raw_handle).ok_or_else(|| {
            Diagnostic::caller_api(
                "vericache.register_stream",
                "non-zero stream handle",
                "0",
                "CPU test stream handle must be non-zero",
            )
        })?;
        cache
            .register_stream(ExternalStream::new(nz))
            .map_err(|err| {
                Diagnostic::verify(
                    "vericache.register_stream",
                    "registered virtual stream",
                    err.to_string(),
                    "failed to register CPU test stream",
                )
            })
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

    /// Gracefully shuts down a pure-CPU test `VeriCache`.
    pub fn close_cpu_test_cache(cache: VeriCache) -> Result<(), Diagnostic> {
        cache.shutdown().map_err(|err| {
            Diagnostic::verify(
                "vericache.shutdown",
                "clean CPU test VeriCache shutdown",
                err.to_string(),
                "failed to shut down CPU test VeriCache",
            )
        })
    }
}

/// Offline `StepGraph` optimization passes (`OpPatch`, `OptRecipe`), profile manifest resolution,
/// driver role projection, weight plan derivation, and whitebox graph inspection helpers.
pub mod opt {
    use std::collections::BTreeMap;

    use makos_step::{CallId, StateKind, StepGraph, graph_ir, graph_ir_mut};

    #[doc(inline)]
    pub use makos_contract::{GraphRoleBindings, ProgramRoleBindings, WeightPlan, WeightSpec};
    #[doc(inline)]
    pub use makos_opt::{
        BaselineTier, CallSelector, FusePatternSpec, GraphPass, LaneRule, OpCandidate, OpPatch,
        OptRecipe, PatchProvenance, PatchSource, PatternArgBinding, ProfileKind, ResolvedBaseline,
        ResolvedGraphSource, ResolvedProfile, WhenTile, apply_patch, baseline_patch_for_op,
        compile_recipe, load_recipe_file, resolve_profile,
    };
    #[doc(inline)]
    pub use makos_step::{
        CallArg, LaunchAction, LaunchSpec, LocalTempDecl, ModuleDecl, OpParam, ParamKind, WhenRange,
    };

    /// Returns every declared persistent state name and its [`StateKind`] from `graph`.
    pub fn graph_state_kinds(graph: &StepGraph) -> BTreeMap<String, StateKind> {
        graph_ir(graph)
            .states
            .iter()
            .map(|s| (s.name.clone(), s.kind))
            .collect()
    }

    /// Returns `(call_id, lane, after)` entries for every call in `program`, or `None` if absent.
    pub fn program_call_schedule(
        graph: &StepGraph,
        program: &str,
    ) -> Option<Vec<(CallId, u32, Vec<CallId>)>> {
        let ir = graph_ir(graph);
        let pid = ir.program_id(program)?;
        let prog = ir.program(pid)?;
        Some(
            prog.calls
                .iter()
                .map(|c| (c.id, c.lane, c.after.clone()))
                .collect(),
        )
    }

    /// Applies `mutate` to the launch list of op `op_name` inside `graph`, returning `true` when found.
    pub fn mutate_op_launches(
        graph: &mut StepGraph,
        op_name: &str,
        mutate: impl FnOnce(&mut Vec<LaunchSpec>),
    ) -> bool {
        let Some(op_id) = graph.op_id(op_name) else {
            return false;
        };
        let Some(op) = graph_ir_mut(graph).ops.get_mut(op_id.index()) else {
            return false;
        };
        mutate(&mut op.launches);
        true
    }
}

/// Correctness verification corpora, `.logits` baseline recording/evaluation, and Span diffing.
pub mod verify {
    #[doc(inline)]
    pub use makos_verify::{
        BatchInvariantConfig, BatchInvariantReport, BucketStats, Corpus, CorpusEntry, CorpusTier,
        DivergingSpanDetail, FlipRecord, FlipRegretSummary, GeneratedTrajectory, LogitsBaseline,
        LogitsBaselineMeta, LogitsConversationRow, LogitsEvalConfig, LogitsEvalReport,
        LogitsRunner, RecordConfig, RecordOutcome, RecordSampling, ResourceDiffMetrics, ResourceId,
        SpanDiffConfig, SpanDiffOutcome, SpanDiffReport, SpanDiffRunner, TeacherForceItem,
        TeacherForceResult, TeacherForceStep, TopKStep, Verdict, evaluate_batch_invariant,
        evaluate_logits, load_builtin_corpus, read_logits_baseline, record_baseline, run_span_diff,
        write_logits_baseline,
    };
}

/// Benchmarking suite, JSONL step-trace I/O, workload synthesis, and objective CUPTI profiling.
pub mod bench {
    #[doc(inline)]
    pub use makos_bench::{
        BenchConfig, BenchSide, BenchSuiteReport, BucketMeasurement, CandidateBenchOutcome,
        CandidateStatus, GuardCheckSummary, GuardMeasurement, KernelBubble, OpHotspotSummary,
        ProfileKernelEvent, ProfileSummary, ShapeGapWarning, SolvedWhenInterval, StepTraceRow,
        StepTraceWriter, WorkloadBucket, WorkloadHeader, WorkloadSpec, WorkloadSynthConfig,
        format_workload_toml, parse_workload_toml, read_step_trace, run_bench_suite,
        synthesize_workload,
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
        RequestTraceSink, SchedulerDriver, SchedulerHandle, SimConfig, SimScheduler, SubmitHandle,
        VeriCacheCurve, parse_request_trace_jsonl,
    };
    #[doc(inline)]
    pub use makos_sim::{
        PropertyFailure, PropertySuiteConfig, PropertySuiteReport, SimReport, SimRunConfig,
        run_scheduler_property_suite, run_trace_replay,
    };
    #[doc(inline)]
    pub use makos_weights::{
        CopySegment, HostTensors, ResolvedWeightPlan, SafetensorsDir, TensorMeta,
        resolve_weight_bind,
    };
}

/// GPU end-to-end runners, scheduler harness, isolated op sandboxing, and VeriCache cascade
/// helpers (`feature = "gpu"`).
#[cfg(feature = "gpu")]
pub mod gpu {
    #[doc(inline)]
    pub use makos_cli::{
        CallTensorDump, GpuBenchSide, GpuLogitsRunner, GpuSpanDiffRunner, SpanDiffLoadStats,
        dump_prompt_call_tensors, run_candidate_sandbox_subprocess,
    };
    #[doc(inline)]
    pub use makos_runtime::{
        GpuBackend, GpuModelRunner, GpuSchedulerConfig, MultiTurnVeriCacheReport, RunTurnOutput,
        ShapeBucketingConfig, StateRuntimeLayout, VeriCacheRunConfig,
        evict_all_cold_pages_and_wipe_vmm, spawn_gpu_scheduler, spawn_gpu_scheduler_with,
    };
    #[doc(inline)]
    pub use makos_verify::{SandboxOutcome, SandboxReport};
}

/// Whitebox CUDA engine and VMM inspection primitives for low-level reference-model GPU tests
/// (`feature = "gpu"`).
#[cfg(feature = "gpu")]
pub mod whitebox {
    #[doc(inline)]
    pub use makos_cuda::debug::{EngineDebug, StatePoolDebug};
    #[doc(inline)]
    pub use makos_cuda::{
        BufferHandle, CacheSession, CacheSessionConfig, CapacityOutcome, ComputeStreamRef,
        CudaContext, CudaError, DeviceTensors, Engine, EngineConfig, PendingStep, ProgramHandle,
        StatePoolCapacity, StatePools, StateSpan, Tensors, VarHandle, VmmStateLayout, VmmStatePool,
    };
    #[doc(inline)]
    pub use makos_pool::{PagedPlaneLayout, PerSeqPlaneLayout};
    #[doc(inline)]
    pub use makos_weights::SafetensorsDir;
}

/// Optional HTTP/SSE serving test harness (`feature = "serve"`).
#[cfg(feature = "serve")]
pub mod serve {
    #[doc(inline)]
    pub use makos_serve::{RunningServer, ServeConfig, start_server_on_addr};
}
