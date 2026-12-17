//! Seeded randomized property-testing harness and deterministic counterexample shrinking for
//! [`veriengine_contract::SchedulerFactory`] implementations.

use std::collections::BTreeMap;
use std::fmt;
use std::ops::RangeInclusive;

use veriengine_contract::{
    AnonymizedRequestEvent, BenchLatencyTable, SchedulerFactory, VeriCacheCurve,
};
use veriengine_pool::StateSpec;
use veriengine_step::Diagnostic;

use crate::replay::{SimReport, SimRunConfig, run_trace_replay};

/// Configuration for [`run_scheduler_property_suite`].
#[derive(Clone, Debug)]
pub struct PropertySuiteConfig {
    pub specs: Vec<StateSpec>,
    pub seeds: RangeInclusive<u64>,
    pub events_per_seed: usize,
    pub paged_pool_pages: u32,
    pub per_seq_slots: u32,
    pub max_context_tokens: usize,
    pub max_steps: u64,
    pub max_wait_steps_limit: Option<u64>,
}

impl PropertySuiteConfig {
    /// Tight hybrid `Paged + PerSeq` stress configuration (`12` pages, `4` per-sequence slots,
    /// `20` seeds × `16` events) exercising eviction, backpressure, multi-tenant contention,
    /// `History::Boundary` checkpoints, and mid-flight client aborts.
    #[must_use]
    pub fn default_tight_hybrid() -> Self {
        Self {
            specs: vec![
                StateSpec::Paged {
                    name: "kv".to_owned(),
                    bytes_per_token: 256,
                    tokens_per_page: 16,
                },
                StateSpec::PerSeq {
                    name: "rec".to_owned(),
                    bytes_per_seq: 4096,
                },
            ],
            seeds: 1..=20,
            events_per_seed: 16,
            paged_pool_pages: 12,
            per_seq_slots: 4,
            max_context_tokens: 128,
            max_steps: 2000,
            max_wait_steps_limit: None,
        }
    }
}

/// Summary emitted by [`run_scheduler_property_suite`] when every seed passes all invariants.
#[must_use]
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PropertySuiteReport {
    pub seeds_passed: usize,
    pub total_completed: usize,
    pub total_rejected: usize,
    pub total_aborted: usize,
    pub worst_wait_steps: u64,
}

/// Failure report emitted by [`run_scheduler_property_suite`] with a delta-debugged minimal
/// counterexample trace.
#[derive(Clone, Debug)]
pub struct PropertyFailure {
    pub seed: u64,
    pub reason: String,
    pub minimal_counterexample: Vec<AnonymizedRequestEvent>,
}

impl fmt::Display for PropertyFailure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "property violation on seed={}: {} (minimal counterexample: {} events)",
            self.seed,
            self.reason,
            self.minimal_counterexample.len()
        )
    }
}

impl std::error::Error for PropertyFailure {}

/// Deterministically generates a randomized stress trace with shared prefixes, multi-tenant
/// arrivals, `History::Boundary` turn points, and mid-flight aborts.
#[must_use]
pub fn generate_stress_trace(seed: u64, count: usize) -> Vec<AnonymizedRequestEvent> {
    let mut rng = fastrand::Rng::with_seed(seed);
    let tenants = ["tenant-a", "tenant-b", "tenant-c"];
    let mut events = Vec::with_capacity(count);
    let mut t_us = 0u64;

    for idx in 0..count {
        t_us = t_us.saturating_add(rng.u64(0..800));
        let shared = rng.bool();
        let prompt_tokens = rng.usize(8..=80);
        let output_tokens = rng.usize(2..=12);
        let (shared_prefix_id, shared_prefix_tokens) = if shared {
            (Some(1001u64), 32.min(prompt_tokens))
        } else {
            (Some(2000 + rng.u64(0..8)), 16.min(prompt_tokens))
        };
        let turn_end_tokens = if prompt_tokens > 32 && rng.bool() {
            vec![16, 32]
        } else if prompt_tokens > 16 && rng.bool() {
            vec![16]
        } else {
            Vec::new()
        };
        let abort_after_tokens = match rng.u8(0..5) {
            0 => Some(rng.usize(1..output_tokens.max(2))),
            _ => None,
        };
        events.push(AnonymizedRequestEvent {
            request_id: (idx as u64) + 1,
            arrival_us: t_us,
            tenant_id: tenants[rng.usize(0..tenants.len())].to_owned(),
            prompt_tokens,
            output_tokens,
            shared_prefix_id,
            shared_prefix_tokens,
            turn_end_tokens,
            abort_after_tokens,
            media_spans: Vec::new(),
        });
    }
    events
}

fn check_single_trace<F, M>(
    make_factory: &M,
    events: &[AnonymizedRequestEvent],
    cfg: &PropertySuiteConfig,
) -> Result<SimReport, String>
where
    F: SchedulerFactory,
    M: Fn() -> Result<F, Diagnostic>,
{
    let sim_cfg = SimRunConfig {
        specs: cfg.specs.clone(),
        paged_pool_pages: cfg.paged_pool_pages,
        per_seq_slots: cfg.per_seq_slots,
        max_context_tokens: cfg.max_context_tokens,
        max_batch_tokens: 1024,
        max_batch_seqs: 64,
        max_steps: cfg.max_steps,
        graph_buckets: Vec::new(),
        latency_table: BenchLatencyTable {
            target_sm: "sm_90a".to_owned(),
            profile_name: "prop-test".to_owned(),
            entries: Vec::new(),
        },
        cache_curve: VeriCacheCurve::default(),
        cache_tenant_id: None,
        abort_after_tokens: BTreeMap::new(),
        scheduled_params_toml: BTreeMap::new(),
    };

    let factory_a = make_factory().map_err(|e| e.to_string())?;
    let rep_a = run_trace_replay(factory_a, events, &sim_cfg).map_err(|e| e.to_string())?;

    let factory_b = make_factory().map_err(|e| e.to_string())?;
    let rep_b = run_trace_replay(factory_b, events, &sim_cfg).map_err(|e| e.to_string())?;
    if rep_a != rep_b {
        return Err(format!(
            "nondeterminism detected across identical replays: run_a={rep_a:?} != run_b={rep_b:?}"
        ));
    }

    let accounted = rep_a.completed + rep_a.rejected + rep_a.aborted;
    if accounted != events.len() {
        return Err(format!(
            "deadlock/livelock: only {accounted}/{} requests terminated (steps={})",
            events.len(),
            rep_a.steps_executed
        ));
    }
    if rep_a.leaked_pages != 0 || rep_a.leaked_slots != 0 {
        return Err(format!(
            "resource leak: leaked_pages={}, leaked_slots={}",
            rep_a.leaked_pages, rep_a.leaked_slots
        ));
    }
    if let Some(limit) = cfg.max_wait_steps_limit
        && rep_a.max_wait_steps > limit
    {
        return Err(format!(
            "wait starvation: max_wait_steps={} exceeded limit={limit}",
            rep_a.max_wait_steps
        ));
    }
    Ok(rep_a)
}

/// Deterministic delta-debugging shrinker isolating a minimal failing trace subset.
#[must_use]
pub fn shrink_counterexample<F, M>(
    make_factory: &M,
    events: &[AnonymizedRequestEvent],
    cfg: &PropertySuiteConfig,
) -> Vec<AnonymizedRequestEvent>
where
    F: SchedulerFactory,
    M: Fn() -> Result<F, Diagnostic>,
{
    let mut current = events.to_vec();
    let mut changed = true;
    while changed && current.len() > 1 {
        changed = false;
        for drop_idx in 0..current.len() {
            let mut candidate = current.clone();
            let _ = candidate.remove(drop_idx);
            if check_single_trace(make_factory, &candidate, cfg).is_err() {
                current = candidate;
                changed = true;
                break;
            }
        }
    }
    current
}

/// Runs the seeded randomized property suite over `make_factory`, verifying zero deadlocks,
/// zero page/slot leaks, bounded starvation (when configured), and bit-exact determinism,
/// with automatic minimal counterexample shrinking on any failure.
pub fn run_scheduler_property_suite<F, M>(
    make_factory: M,
    cfg: &PropertySuiteConfig,
) -> Result<PropertySuiteReport, PropertyFailure>
where
    F: SchedulerFactory,
    M: Fn() -> Result<F, Diagnostic>,
{
    let mut summary = PropertySuiteReport::default();
    for seed in cfg.seeds.clone() {
        let events = generate_stress_trace(seed, cfg.events_per_seed);
        match check_single_trace(&make_factory, &events, cfg) {
            Ok(rep) => {
                summary.seeds_passed = summary.seeds_passed.saturating_add(1);
                summary.total_completed = summary.total_completed.saturating_add(rep.completed);
                summary.total_rejected = summary.total_rejected.saturating_add(rep.rejected);
                summary.total_aborted = summary.total_aborted.saturating_add(rep.aborted);
                summary.worst_wait_steps = summary.worst_wait_steps.max(rep.max_wait_steps);
            }
            Err(reason) => {
                let minimal = shrink_counterexample(&make_factory, &events, cfg);
                return Err(PropertyFailure {
                    seed,
                    reason,
                    minimal_counterexample: minimal,
                });
            }
        }
    }
    Ok(summary)
}

#[cfg(test)]
mod tests {
    use super::*;
    use veriengine_contract::{
        BaselineParams, BaselineSchedulerFactory, Capabilities, ExecutionBackend, FatalEngineError,
        FinishReason, QueuedRequest, RequestLedger, Scheduler, SchedulerMetrics,
    };

    #[test]
    fn baseline_scheduler_passes_tight_hybrid_property_suite_and_hits_dram_prefix() {
        let cfg = PropertySuiteConfig {
            seeds: 1..=10,
            events_per_seed: 14,
            ..PropertySuiteConfig::default_tight_hybrid()
        };
        let report = run_scheduler_property_suite(
            || {
                BaselineSchedulerFactory::new(BaselineParams {
                    max_batch_tokens: 128,
                    max_batch_seqs: 8,
                    max_prompt_chunk_tokens: 64,
                    min_prefix_cache_tokens: 16,
                    max_waiting_steps_before_boost: 16,
                    evict_batch_pages: 8,
                    ..BaselineParams::default()
                })
            },
            &cfg,
        )
        .expect("BaselineScheduler must pass tight hybrid property suite");
        assert_eq!(report.seeds_passed, 10);
        assert!(report.total_completed > 0);
        assert!(report.total_aborted > 0);

        let events = vec![
            AnonymizedRequestEvent {
                request_id: 1,
                arrival_us: 0,
                tenant_id: "t1".to_owned(),
                prompt_tokens: 48,
                output_tokens: 4,
                shared_prefix_id: Some(777),
                shared_prefix_tokens: 32,
                turn_end_tokens: Vec::new(),
                abort_after_tokens: None,
                media_spans: Vec::new(),
            },
            AnonymizedRequestEvent {
                request_id: 2,
                arrival_us: 5000,
                tenant_id: "t1".to_owned(),
                prompt_tokens: 48,
                output_tokens: 4,
                shared_prefix_id: Some(777),
                shared_prefix_tokens: 32,
                turn_end_tokens: Vec::new(),
                abort_after_tokens: None,
                media_spans: Vec::new(),
            },
        ];
        let sim_cfg = SimRunConfig::new(
            vec![StateSpec::Paged {
                name: "kv".to_owned(),
                bytes_per_token: 256,
                tokens_per_page: 16,
            }],
            32,
            0,
            256,
            BenchLatencyTable::default(),
            VeriCacheCurve::default(),
        );
        let rep = run_trace_replay(
            BaselineSchedulerFactory::new(BaselineParams {
                min_prefix_cache_tokens: 32,
                ..BaselineParams::default()
            })
            .unwrap(),
            &events,
            &sim_cfg,
        )
        .expect("shared prefix replay");
        assert_eq!(rep.completed, 2);
        assert_eq!(rep.leaked_pages, 0);
        assert!(rep.dram_hit_pages >= 2);
    }

    #[test]
    fn hybrid_boundary_and_tight_pool_preserve_cached_prefix_with_real_dram_hits() {
        let hybrid_events = vec![
            AnonymizedRequestEvent {
                request_id: 1,
                arrival_us: 0,
                tenant_id: "hybrid-t1".to_owned(),
                prompt_tokens: 48,
                output_tokens: 4,
                shared_prefix_id: Some(909),
                shared_prefix_tokens: 32,
                turn_end_tokens: vec![32],
                abort_after_tokens: None,
                media_spans: Vec::new(),
            },
            AnonymizedRequestEvent {
                request_id: 2,
                arrival_us: 5000,
                tenant_id: "hybrid-t1".to_owned(),
                prompt_tokens: 48,
                output_tokens: 4,
                shared_prefix_id: Some(909),
                shared_prefix_tokens: 32,
                turn_end_tokens: vec![32],
                abort_after_tokens: None,
                media_spans: Vec::new(),
            },
        ];
        let hybrid_cfg = SimRunConfig::new(
            vec![
                StateSpec::Paged {
                    name: "kv".to_owned(),
                    bytes_per_token: 256,
                    tokens_per_page: 16,
                },
                StateSpec::PerSeq {
                    name: "rec".to_owned(),
                    bytes_per_seq: 4096,
                },
            ],
            12,
            6,
            256,
            BenchLatencyTable::default(),
            VeriCacheCurve::default(),
        );
        let rep_hybrid = run_trace_replay(
            BaselineSchedulerFactory::new(BaselineParams {
                min_prefix_cache_tokens: 32,
                ..BaselineParams::default()
            })
            .unwrap(),
            &hybrid_events,
            &hybrid_cfg,
        )
        .expect("hybrid boundary replay");
        assert_eq!(rep_hybrid.completed, 2);
        assert_eq!(rep_hybrid.leaked_pages, 0);
        assert_eq!(rep_hybrid.leaked_slots, 0);
        assert!(rep_hybrid.dram_hit_pages >= 2);

        let tight_events = vec![
            AnonymizedRequestEvent {
                request_id: 10,
                arrival_us: 0,
                tenant_id: "tight".to_owned(),
                prompt_tokens: 52,
                output_tokens: 4,
                shared_prefix_id: Some(555),
                shared_prefix_tokens: 48,
                turn_end_tokens: Vec::new(),
                abort_after_tokens: None,
                media_spans: Vec::new(),
            },
            AnonymizedRequestEvent {
                request_id: 11,
                arrival_us: 5000,
                tenant_id: "tight".to_owned(),
                prompt_tokens: 64,
                output_tokens: 8,
                shared_prefix_id: Some(555),
                shared_prefix_tokens: 48,
                turn_end_tokens: Vec::new(),
                abort_after_tokens: None,
                media_spans: Vec::new(),
            },
        ];
        let tight_cfg = SimRunConfig::new(
            vec![StateSpec::Paged {
                name: "kv".to_owned(),
                bytes_per_token: 256,
                tokens_per_page: 16,
            }],
            6,
            0,
            256,
            BenchLatencyTable::default(),
            VeriCacheCurve::default(),
        );
        let rep_tight = run_trace_replay(
            BaselineSchedulerFactory::new(BaselineParams {
                min_prefix_cache_tokens: 16,
                evict_batch_pages: 16,
                ..BaselineParams::default()
            })
            .unwrap(),
            &tight_events,
            &tight_cfg,
        )
        .expect("tight pool prefix replay");
        assert_eq!(rep_tight.completed, 2);
        assert_eq!(rep_tight.leaked_pages, 0);
        assert!(rep_tight.dram_hit_pages >= 3);
        assert_eq!(rep_tight.evicted_pages, 0);
    }

    #[test]
    fn counterexample_shrinker_isolates_single_failing_event_on_stalling_scheduler() {
        struct StallingScheduler<B: ExecutionBackend> {
            backend: B,
            pending: Vec<QueuedRequest>,
            metrics: SchedulerMetrics,
        }

        impl<B: ExecutionBackend> Scheduler for StallingScheduler<B> {
            fn capabilities(&self) -> Capabilities {
                self.backend.info().capabilities.clone()
            }

            fn submit(&mut self, req: QueuedRequest) {
                self.pending.push(req);
            }

            fn step(&mut self, ledger: &mut RequestLedger) -> Result<(), FatalEngineError> {
                self.metrics.logical_step += 1;
                let mut stuck = Vec::new();
                for req in std::mem::take(&mut self.pending) {
                    if req.prompt_tokens.len() > 60 {
                        stuck.push(req);
                    } else {
                        let _ = ledger.admit(req.id);
                        let _ = ledger.finish(req.id, FinishReason::Length);
                    }
                }
                self.pending = stuck;
                self.metrics.queued = self.pending.len();
                Ok(())
            }

            fn metrics(&self) -> SchedulerMetrics {
                self.metrics
            }
        }

        struct StallingFactory;
        impl SchedulerFactory for StallingFactory {
            type Scheduler<B: ExecutionBackend> = StallingScheduler<B>;

            fn build<B: ExecutionBackend>(
                self,
                backend: B,
            ) -> Result<Self::Scheduler<B>, Diagnostic> {
                Ok(StallingScheduler {
                    backend,
                    pending: Vec::new(),
                    metrics: SchedulerMetrics::default(),
                })
            }
        }

        let cfg = PropertySuiteConfig {
            seeds: 1..=1,
            events_per_seed: 10,
            max_steps: 50,
            ..PropertySuiteConfig::default_tight_hybrid()
        };
        let err = run_scheduler_property_suite(|| Ok(StallingFactory), &cfg)
            .expect_err("stalling scheduler must trigger property failure");
        assert_eq!(err.minimal_counterexample.len(), 1);
        assert!(err.minimal_counterexample[0].prompt_tokens > 60);
    }
}
