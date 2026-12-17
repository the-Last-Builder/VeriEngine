//! Deterministic trace-replay driver ([`SimRunConfig`], [`SimReport`], [`run_trace_replay`]).

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use veriengine_contract::{
    AbortFlag, AnonymizedRequestEvent, BenchLatencyTable, FinishReason, History, QueuedRequest,
    RequestId, SamplingParams, SchedulerDriver, SchedulerFactory, TenantId, TerminalState,
    VeriCacheCurve,
};
use veriengine_pool::{MediaSpan, StateSpec};
use veriengine_step::Diagnostic;

use crate::backend::{SimBackend, SimReqTiming, SimState, lock_unpoisoned};

/// Pure-CPU trace-replay simulator configuration consuming GPU-calibrated [`BenchLatencyTable`]
/// and [`VeriCacheCurve`] measurements.
#[derive(Clone, Debug)]
pub struct SimRunConfig {
    pub specs: Vec<StateSpec>,
    pub paged_pool_pages: u32,
    pub per_seq_slots: u32,
    pub max_context_tokens: usize,
    pub max_batch_tokens: usize,
    pub max_batch_seqs: usize,
    pub max_steps: u64,
    pub graph_buckets: Vec<usize>,
    pub latency_table: BenchLatencyTable,
    pub cache_curve: VeriCacheCurve,
    /// Optional single-tenant cache filter (`None` = all tenants cache-eligible in simulation).
    pub cache_tenant_id: Option<String>,
    /// Optional request indices aborted mid-flight after generating `k` tokens (`0` = while waiting).
    pub abort_after_tokens: BTreeMap<usize, usize>,
    /// Optional step-keyed raw `params.toml` updates delivered via `poll_params_toml`.
    pub scheduled_params_toml: BTreeMap<u64, String>,
}

impl SimRunConfig {
    /// Creates a simulation configuration with sensible batching defaults.
    #[must_use]
    pub fn new(
        specs: Vec<StateSpec>,
        paged_pool_pages: u32,
        per_seq_slots: u32,
        max_context_tokens: usize,
        latency_table: BenchLatencyTable,
        cache_curve: VeriCacheCurve,
    ) -> Self {
        Self {
            specs,
            paged_pool_pages,
            per_seq_slots,
            max_context_tokens,
            max_batch_tokens: 1024,
            max_batch_seqs: 64,
            max_steps: 2000,
            graph_buckets: Vec::new(),
            latency_table,
            cache_curve,
            cache_tenant_id: None,
            abort_after_tokens: BTreeMap::new(),
            scheduled_params_toml: BTreeMap::new(),
        }
    }
}

/// Complete deterministic replay metrics emitted by [`run_trace_replay`].
#[must_use]
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SimReport {
    pub completed: usize,
    pub rejected: usize,
    pub aborted: usize,
    pub steps_executed: u64,
    pub total_sim_us: f64,
    pub total_generated_tokens: usize,
    pub throughput_tok_per_s: f64,
    pub ttft_p50_us: f64,
    pub ttft_p99_us: f64,
    pub tpot_p50_us: f64,
    pub tpot_p99_us: f64,
    pub max_wait_steps: u64,
    pub dram_hit_pages: usize,
    pub published_pages: usize,
    pub evicted_pages: usize,
    pub busy_retries: usize,
    pub leaked_pages: u32,
    pub leaked_slots: u32,
}

struct PendingArrival {
    req_id: RequestId,
    event_idx: usize,
    tenant: TenantId,
    arrival_us: u64,
    prompt_tokens: Vec<u32>,
    media_spans: Vec<MediaSpan>,
    output_tokens: usize,
    history: History,
    abort_after_tokens: Option<usize>,
}

/// Replays `events` through any generic [`SchedulerFactory`] over the pure-CPU simulation backend
/// and standard [`SchedulerDriver`], returning deterministic latency, throughput, cache-hit, and
/// leak metrics.
pub fn run_trace_replay<F: SchedulerFactory>(
    factory: F,
    events: &[AnonymizedRequestEvent],
    cfg: &SimRunConfig,
) -> Result<SimReport, Diagnostic> {
    let (mut state, info) = SimState::open(cfg)?;

    let mut arrivals: Vec<PendingArrival> = events
        .iter()
        .enumerate()
        .map(|(idx, ev)| {
            let prompt_tokens = ev.synthesize_prompt_tokens(64_000);
            let history = if ev.turn_end_tokens.is_empty() {
                History::Flat
            } else {
                History::Boundary {
                    turn_end_tokens: ev.turn_end_tokens.clone(),
                }
            };
            let abort_after_tokens = cfg
                .abort_after_tokens
                .get(&idx)
                .copied()
                .or(ev.abort_after_tokens);
            PendingArrival {
                req_id: RequestId((idx as u64) + 1),
                event_idx: idx,
                tenant: TenantId(ev.tenant_id.clone()),
                arrival_us: ev.arrival_us,
                prompt_tokens,
                media_spans: ev.media_spans.clone(),
                output_tokens: ev.output_tokens.max(1),
                history,
                abort_after_tokens,
            }
        })
        .collect();
    arrivals.sort_by_key(|a| (a.arrival_us, a.req_id));

    state.now_us = arrivals.first().map_or(0.0, |a| a.arrival_us as f64);
    let shared_state = Arc::new(Mutex::new(state));

    {
        let backend = SimBackend::new(info, Arc::clone(&shared_state));
        let scheduler = factory.build(backend)?;
        let mut driver = SchedulerDriver::new(scheduler);

        let mut next_arrival_cursor = 0usize;
        let mut sim_step: u64 = 0;
        let mut abort_trackers: BTreeMap<RequestId, (AbortFlag, Option<usize>, usize)> =
            BTreeMap::new();
        let mut waiting_since: BTreeMap<RequestId, u64> = BTreeMap::new();

        while sim_step < cfg.max_steps {
            let cur_now_us = lock_unpoisoned(&shared_state).now_us;
            while next_arrival_cursor < arrivals.len()
                && (arrivals[next_arrival_cursor].arrival_us as f64) <= cur_now_us
            {
                let a = &arrivals[next_arrival_cursor];
                {
                    let mut guard = lock_unpoisoned(&shared_state);
                    guard.req_timing.insert(
                        a.req_id,
                        SimReqTiming {
                            event_idx: a.event_idx,
                            arrival_us: a.arrival_us as f64,
                            first_token_us: None,
                            last_token_us: None,
                        },
                    );
                }
                let req = QueuedRequest {
                    id: a.req_id,
                    tenant_id: a.tenant.clone(),
                    prompt_tokens: a.prompt_tokens.clone(),
                    max_tokens: a.output_tokens,
                    history: a.history.clone(),
                    sampling: SamplingParams::greedy(),
                    want_logprobs: false,
                    logit_mask: None,
                    media_spans: a.media_spans.clone(),
                    custom_inputs: Arc::default(),
                    abort: AbortFlag::new(),
                };
                let abort_flag = driver.submit(req).map_err(|err| {
                    Diagnostic::caller_api(
                        "sim.submit",
                        "valid request submission",
                        "LedgerError",
                        format!("driver.submit failed: {err}"),
                    )
                })?;
                if a.abort_after_tokens == Some(0) {
                    abort_flag.abort();
                }
                abort_trackers.insert(a.req_id, (abort_flag, a.abort_after_tokens, 0));
                waiting_since.insert(a.req_id, sim_step);
                next_arrival_cursor += 1;
            }

            if driver.live_requests() == 0 {
                if next_arrival_cursor < arrivals.len() {
                    lock_unpoisoned(&shared_state).now_us =
                        arrivals[next_arrival_cursor].arrival_us as f64;
                    continue;
                }
                break;
            }

            {
                let mut guard = lock_unpoisoned(&shared_state);
                guard.logical_step = sim_step.saturating_add(1);
                guard.step_executed_this_tick = false;
                for &enq_step in waiting_since.values() {
                    let wait = sim_step.saturating_sub(enq_step);
                    guard.report.max_wait_steps = guard.report.max_wait_steps.max(wait);
                }
            }

            let Some(outputs) = driver.step() else {
                return Err(Diagnostic::caller_api(
                    "sim.step",
                    "live scheduler driver",
                    "None",
                    "scheduler driver terminated unexpectedly",
                ));
            };
            if let Some(fatal) = driver.fatal_error() {
                return Err(Diagnostic::new(
                    fatal.category,
                    "sim.step",
                    "error-free scheduler step",
                    fatal.to_string(),
                    format!("scheduler fatal error: {fatal}"),
                ));
            }

            let mut completed_delta = 0usize;
            let mut rejected_delta = 0usize;
            let mut aborted_delta = 0usize;
            for upd in outputs.updates {
                if upd.admitted {
                    waiting_since.remove(&upd.id);
                }
                if !upd.tokens.is_empty()
                    && let Some((flag, abort_at, emitted)) = abort_trackers.get_mut(&upd.id)
                {
                    *emitted = emitted.saturating_add(upd.tokens.len());
                    if upd.terminal.is_none()
                        && let Some(limit) = *abort_at
                        && *emitted >= limit
                    {
                        flag.abort();
                    }
                }
                if let Some(term) = upd.terminal {
                    abort_trackers.remove(&upd.id);
                    waiting_since.remove(&upd.id);
                    match term {
                        TerminalState::Finished(FinishReason::EngineError(msg)) => {
                            return Err(Diagnostic::cuda_driver(
                                format!("sim.request({})", upd.id),
                                "clean request termination",
                                msg.clone(),
                                format!("request {} failed with engine error: {msg}", upd.id),
                            ));
                        }
                        TerminalState::Finished(_) => completed_delta += 1,
                        TerminalState::Rejected(_) => rejected_delta += 1,
                        TerminalState::Aborted => aborted_delta += 1,
                        other => {
                            return Err(Diagnostic::verify(
                                format!("sim.request({})", upd.id),
                                "supported TerminalState",
                                format!("{other:?}"),
                                format!(
                                    "request {} ended with unsupported terminal state: {other:?}",
                                    upd.id
                                ),
                            ));
                        }
                    }
                }
            }

            {
                let mut guard = lock_unpoisoned(&shared_state);
                guard.report.completed = guard.report.completed.saturating_add(completed_delta);
                guard.report.rejected = guard.report.rejected.saturating_add(rejected_delta);
                guard.report.aborted = guard.report.aborted.saturating_add(aborted_delta);
                if !guard.step_executed_this_tick {
                    guard.now_us += 50.0;
                }
            }
            sim_step = sim_step.saturating_add(1);
        }
    }

    let final_state = Arc::try_unwrap(shared_state)
        .map_err(|_| {
            Diagnostic::caller_api(
                "sim.finalize",
                "unique SimState ownership after driver drop",
                "shared Arc",
                "internal simulation state still referenced after driver drop",
            )
        })?
        .into_inner()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    final_state.finalize()
}
