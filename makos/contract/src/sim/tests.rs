use std::collections::BTreeMap;
use std::sync::{Arc, Barrier};

use super::*;
use crate::scheduler::{SchedulerDriver, SubmitHandle, spawn_scheduler};
use crate::types::{AbortFlag, History, SamplingParams, TenantId, TerminalState};

fn make_req(id: u64, prompt: Vec<u32>, max_tokens: usize) -> QueuedRequest {
    QueuedRequest {
        id: RequestId(id),
        tenant_id: TenantId::default(),
        prompt_tokens: prompt,
        max_tokens,
        history: History::Flat,
        sampling: SamplingParams::greedy(),
        want_logprobs: false,
        logit_mask: None,
        media_spans: Vec::new(),
        custom_inputs: Arc::default(),
        abort: AbortFlag::new(),
    }
}

#[test]
fn sim_scheduler_handles_capabilities_history_abort_and_deterministic_generation() {
    let cfg = SimConfig {
        capabilities: Capabilities {
            supports_sampling: false,
            supports_logprobs: false,
            supports_logit_mask: false,
            max_context_tokens: 16,
            tool_parser_hint: None,
            requires_turn_boundaries: false,
            max_speculative_tokens: 0,
            supported_modalities: Vec::new(),
            batch_invariant: false,
        },
        max_active_batch: 2,
        max_queue_depth: 8,
        vocab_size: 256,
        stop_token: None,
        fail_at_step: None,
    };
    let mut driver = SchedulerDriver::new(SimScheduler::new(cfg));

    // 1. Valid multi-turn request with History::Boundary.
    let mut r1 = make_req(1, vec![10, 20, 30, 40], 3);
    r1.history = History::Boundary {
        turn_end_tokens: vec![2, 4],
    };
    driver.submit(r1).unwrap();

    // 2. Request aborted mid-flight after 1 generated token.
    let r2 = make_req(2, vec![5, 6, 7], 5);
    let r2_abort = driver.submit(r2).unwrap();

    // 3. Request with unsupported logit_mask -> rejected before admission.
    let mut r3 = make_req(3, vec![1, 2], 2);
    r3.logit_mask = Some(vec![0xff]);
    driver.submit(r3).unwrap();

    // 4. Request exceeding max_context_tokens -> rejected.
    let r4 = make_req(4, vec![1; 15], 4);
    driver.submit(r4).unwrap();

    // 5. Request with invalid non-monotonic History::Boundary -> rejected.
    let mut r5 = make_req(5, vec![1, 2, 3, 4], 1);
    r5.history = History::Boundary {
        turn_end_tokens: vec![3, 2],
    };
    driver.submit(r5).unwrap();

    // Step 1: r1 & r2 admitted + 1 token each; r3, r4, r5 rejected.
    let s1 = driver.step().unwrap();
    let by_id: BTreeMap<RequestId, _> = s1.updates.into_iter().map(|u| (u.id, u)).collect();
    assert_eq!(by_id[&RequestId(1)].tokens.len(), 1);
    assert_eq!(by_id[&RequestId(2)].tokens.len(), 1);
    assert_eq!(
        by_id[&RequestId(3)].terminal,
        Some(TerminalState::Rejected(RejectReason::UnsupportedLogitMask))
    );
    assert!(matches!(
        by_id[&RequestId(4)].terminal,
        Some(TerminalState::Rejected(RejectReason::ContextLength { .. }))
    ));
    assert!(matches!(
        by_id[&RequestId(5)].terminal,
        Some(TerminalState::Rejected(
            RejectReason::InvalidBoundary { .. }
        ))
    ));

    // Client disconnects on r2 -> silent cancel on step 2.
    r2_abort.abort();
    let s2 = driver.step().unwrap();
    let by_id: BTreeMap<RequestId, _> = s2.updates.into_iter().map(|u| (u.id, u)).collect();
    assert_eq!(by_id[&RequestId(2)].terminal, Some(TerminalState::Aborted));
    assert_eq!(by_id[&RequestId(1)].tokens.len(), 1);

    // Step 3: r1 emits 3rd token and finishes with Length.
    let s3 = driver.step().unwrap();
    assert_eq!(s3.updates.len(), 1);
    assert_eq!(
        s3.updates[0].terminal,
        Some(TerminalState::Finished(FinishReason::Length))
    );
    assert_eq!(driver.live_requests(), 0);
    assert_eq!(driver.scheduler().active_count(), 0);
}

#[test]
fn spawned_scheduler_settles_all_inflight_requests_on_fatal_error() {
    let cfg = SimConfig {
        max_active_batch: 2,
        fail_at_step: Some(2),
        ..SimConfig::default()
    };
    let handle = spawn_scheduler(SimScheduler::new(cfg));

    handle.submit(make_req(101, vec![1, 2, 3], 10)).unwrap();
    handle.submit(make_req(102, vec![4, 5, 6], 10)).unwrap();
    handle.submit(make_req(103, vec![7, 8, 9], 10)).unwrap();

    let mut terminals: BTreeMap<RequestId, TerminalState> = BTreeMap::new();
    while let Some(batch) = handle.recv_step() {
        for upd in batch.updates {
            if let Some(term) = upd.terminal {
                terminals.insert(upd.id, term);
            }
        }
        if terminals.len() == 3 {
            break;
        }
    }
    handle.shutdown();

    assert_eq!(terminals.len(), 3);
    for id in [RequestId(101), RequestId(102), RequestId(103)] {
        assert!(matches!(
            terminals.get(&id),
            Some(TerminalState::Finished(FinishReason::EngineError(_)))
        ));
    }
}

#[test]
fn aborted_waiting_request_is_evicted_immediately_and_invalid_sampling_or_mask_rejected() {
    let cfg = SimConfig {
        capabilities: Capabilities {
            supports_sampling: true,
            supports_logprobs: false,
            supports_logit_mask: false,
            max_context_tokens: 32,
            tool_parser_hint: None,
            requires_turn_boundaries: false,
            max_speculative_tokens: 0,
            supported_modalities: Vec::new(),
            batch_invariant: false,
        },
        max_active_batch: 1,
        max_queue_depth: 1,
        vocab_size: 128,
        stop_token: None,
        fail_at_step: None,
    };
    let mut driver = SchedulerDriver::new(SimScheduler::new(cfg));

    // 1. Admit r1 (fills active batch), queue r2 (fills waiting queue).
    driver.submit(make_req(1, vec![1, 2], 4)).unwrap();
    let r2_abort = driver.submit(make_req(2, vec![3, 4], 4)).unwrap();
    let s1 = driver.step().unwrap();
    assert_eq!(s1.metrics.active, 1);
    assert_eq!(s1.metrics.queued, 1);

    // 2. Abort waiting r2 and submit r3 in the same step: r2 must be cancelled BEFORE
    //    max_queue_depth is checked so r3 is accepted instead of receiving QueueFull!
    r2_abort.abort();
    driver.submit(make_req(3, vec![5, 6], 1)).unwrap();

    // 3. Submit negative temperature, NaN top_p, and logit_mask payload without flag.
    let mut r_neg = make_req(4, vec![1], 1);
    r_neg.sampling.temperature = -0.5;
    driver.submit(r_neg).unwrap();

    let mut r_nan = make_req(5, vec![1], 1);
    r_nan.sampling.top_p = f32::NAN;
    driver.submit(r_nan).unwrap();

    let mut r_mask = make_req(6, vec![1], 1);
    r_mask.logit_mask = Some(vec![0xff]);
    driver.submit(r_mask).unwrap();

    let s2 = driver.step().unwrap();
    let by_id: BTreeMap<RequestId, _> = s2.updates.into_iter().map(|u| (u.id, u)).collect();
    assert_eq!(by_id[&RequestId(2)].terminal, Some(TerminalState::Aborted));
    assert!(
        !by_id.contains_key(&RequestId(3)),
        "r3 should remain queued rather than rejected as QueueFull"
    );
    assert!(matches!(
        by_id[&RequestId(4)].terminal,
        Some(TerminalState::Rejected(
            RejectReason::InvalidSamplingParams { .. }
        ))
    ));
    assert!(matches!(
        by_id[&RequestId(5)].terminal,
        Some(TerminalState::Rejected(
            RejectReason::InvalidSamplingParams { .. }
        ))
    ));
    assert_eq!(
        by_id[&RequestId(6)].terminal,
        Some(TerminalState::Rejected(RejectReason::UnsupportedLogitMask))
    );
}

#[test]
fn spawned_scheduler_settles_on_duplicate_id_and_stalled_shutdown_without_deadlock() {
    // 1. Duplicate RequestId triggers deterministic fatal settlement instead of hanging.
    let handle = spawn_scheduler(SimScheduler::new(SimConfig::default()));
    handle.submit(make_req(1, vec![1, 2], 5)).unwrap();
    // Submitting duplicate ID 1 while 1 is live triggers fatal settlement.
    let _ = handle.submit(make_req(1, vec![3, 4], 5));
    let mut saw_engine_err = false;
    while let Some(batch) = handle.recv_step() {
        for upd in batch.updates {
            if matches!(
                upd.terminal,
                Some(TerminalState::Finished(FinishReason::EngineError(_)))
            ) {
                saw_engine_err = true;
            }
        }
    }
    handle.shutdown();
    assert!(saw_engine_err);

    // 2. Stalled scheduler (`max_active_batch = 0`) settles cleanly on shutdown without deadlock.
    let stalled = spawn_scheduler(SimScheduler::new(SimConfig {
        max_active_batch: 0,
        ..SimConfig::default()
    }));
    stalled.submit(make_req(77, vec![9, 8], 2)).unwrap();
    // Calling shutdown must terminate and join cleanly rather than spinning forever.
    stalled.shutdown();

    // 3. Racing submissions against a fatal step: EVERY request accepted by `submit()`
    //    must receive an explicit terminal EngineError before the channel closes.
    let racing = spawn_scheduler(SimScheduler::new(SimConfig {
        max_active_batch: 2,
        fail_at_step: Some(2),
        ..SimConfig::default()
    }));
    let mut accepted = Vec::new();
    for id in 200..225u64 {
        if racing.submit(make_req(id, vec![1, 2, 3], 10)).is_ok() {
            accepted.push(RequestId(id));
        }
    }
    let mut terminals: BTreeMap<RequestId, TerminalState> = BTreeMap::new();
    while let Some(batch) = racing.recv_step() {
        for upd in batch.updates {
            if let Some(term) = upd.terminal {
                terminals.insert(upd.id, term);
            }
        }
    }
    racing.shutdown();
    assert!(!accepted.is_empty());
    for id in accepted {
        assert!(
            matches!(
                terminals.get(&id),
                Some(TerminalState::Finished(FinishReason::EngineError(_)))
            ),
            "accepted request {id} was orphaned without fatal settlement"
        );
    }
}

#[test]
fn greedy_ignores_seed_context_overflow_rejected_and_stalled_abort_wakes_and_fatal_dedups() {
    // 1. Greedy decoding (`temperature == 0.0`) must be invariant to `sampling.seed`.
    let mut d1 = SchedulerDriver::new(SimScheduler::new(SimConfig::default()));
    let mut d2 = SchedulerDriver::new(SimScheduler::new(SimConfig::default()));
    let mut r1 = make_req(1, vec![1, 2, 3], 4);
    r1.sampling.seed = 111;
    let mut r2 = make_req(1, vec![1, 2, 3], 4);
    r2.sampling.seed = 222;
    d1.submit(r1).unwrap();
    d2.submit(r2).unwrap();
    let t1 = d1.step().unwrap().updates[0].tokens[0].token_id;
    let t2 = d2.step().unwrap().updates[0].tokens[0].token_id;
    assert_eq!(t1, t2);

    // 2. Context length addition overflow must be rejected instead of clamped by saturating_add.
    let max_caps = Capabilities {
        supports_sampling: true,
        supports_logprobs: false,
        supports_logit_mask: false,
        max_context_tokens: usize::MAX,
        tool_parser_hint: None,
        requires_turn_boundaries: false,
        max_speculative_tokens: 0,
        supported_modalities: Vec::new(),
        batch_invariant: false,
    };
    let overflow_req = make_req(2, vec![1, 2, 3], usize::MAX);
    assert!(matches!(
        max_caps.validate_request(&overflow_req),
        Err(RejectReason::ContextLength { .. })
    ));

    // 3. Aborting a waiting request while active == 0 must wake spawn_scheduler promptly.
    let stalled = spawn_scheduler(SimScheduler::new(SimConfig {
        max_active_batch: 0,
        ..SimConfig::default()
    }));
    let abort = stalled.submit(make_req(99, vec![1, 2], 2)).unwrap();
    abort.abort();
    let out = stalled
        .recv_step()
        .expect("aborted stalled request must wake scheduler and emit Aborted");
    assert_eq!(out.updates.len(), 1);
    assert_eq!(out.updates[0].id, RequestId(99));
    assert_eq!(out.updates[0].terminal, Some(TerminalState::Aborted));
    // Event-driven wake-on-abort must not busy-poll or inflate logical_step while stalled.
    assert!(
        out.metrics.logical_step <= 3,
        "stalled scheduler spun logical_step to {}",
        out.metrics.logical_step
    );
    stalled.shutdown();

    // 4. Fatal settlement must never emit duplicate RequestUpdate entries for the same ID
    //    even if a conflicting ID was sitting in the intake channel during a failing step.
    //    Uses Barriers instead of sleeps for 100% deterministic synchronization.
    struct FinishThenFailScheduler {
        q: Vec<QueuedRequest>,
        entered: Arc<Barrier>,
        release: Arc<Barrier>,
    }
    impl Scheduler for FinishThenFailScheduler {
        fn capabilities(&self) -> Capabilities {
            SimConfig::default().capabilities
        }
        fn submit(&mut self, req: QueuedRequest) {
            self.q.push(req);
        }
        fn step(&mut self, ledger: &mut RequestLedger) -> Result<(), FatalEngineError> {
            if let Some(req) = self.q.pop() {
                ledger.admit(req.id)?;
                ledger.finish(req.id, FinishReason::Stop)?;
            }
            self.entered.wait();
            self.release.wait();
            Err(FatalEngineError::new(
                ErrorCategory::CudaDriver,
                "injected post-finish failure",
            ))
        }
        fn metrics(&self) -> SchedulerMetrics {
            SchedulerMetrics::default()
        }
    }
    let entered = Arc::new(Barrier::new(2));
    let release = Arc::new(Barrier::new(2));
    let handle = spawn_scheduler(FinishThenFailScheduler {
        q: Vec::new(),
        entered: Arc::clone(&entered),
        release: Arc::clone(&release),
    });
    handle.submit(make_req(42, vec![1], 1)).unwrap();
    entered.wait();
    let _ = handle.submit(make_req(42, vec![1], 1));
    release.wait();
    let batch = handle
        .recv_step()
        .expect("fatal step must emit coalesced outputs");
    let count_42 = batch
        .updates
        .iter()
        .filter(|u| u.id == RequestId(42))
        .count();
    assert_eq!(
        count_42, 1,
        "duplicate RequestUpdate emitted for RequestId(42): {:?}",
        batch.updates
    );
    handle.shutdown();

    // 5. Dropping a handle with a huge in-flight max_tokens request must terminate immediately.
    let huge = spawn_scheduler(SimScheduler::new(SimConfig::default()));
    huge.submit(make_req(500, vec![7, 8], 10_000_000)).unwrap();
    let _ = huge.recv_step();
    drop(huge);
}

#[test]
fn submit_handle_is_send_sync_concurrent_and_shutdown_unblocks_silent_active_scheduler() {
    fn assert_send_sync_clone<T: Send + Sync + Clone>() {}
    assert_send_sync_clone::<SubmitHandle>();

    // 1. Concurrent producer thread using SubmitHandle + consumer thread using SchedulerHandle.
    let handle = spawn_scheduler(SimScheduler::new(SimConfig::default()));
    let submitter = handle.submitter();
    let producer = std::thread::spawn(move || {
        for id in 1..=8u64 {
            submitter
                .submit(make_req(id, vec![id as u32, 9], 2))
                .unwrap();
        }
        submitter
    });

    let mut finished = 0usize;
    while finished < 8 {
        let batch = handle.recv_step().expect("expected step outputs");
        for upd in batch.updates {
            if matches!(upd.terminal, Some(TerminalState::Finished(_))) {
                finished += 1;
            }
        }
    }
    let submitter = producer.join().unwrap();
    submitter.request_shutdown();
    assert!(handle.recv_step().is_none());
    handle.shutdown();

    // 2. Custom scheduler that keeps `active == 1` while emitting zero `updates` per step
    //    (e.g., multi-chunk prompt ingestion) must terminate immediately on shutdown
    //    AND settle cleanly on `request_shutdown()`.
    struct SilentActiveScheduler {
        intake: Vec<QueuedRequest>,
        active: usize,
        entered: Arc<Barrier>,
        signaled: bool,
    }
    impl Scheduler for SilentActiveScheduler {
        fn capabilities(&self) -> Capabilities {
            SimConfig::default().capabilities
        }
        fn submit(&mut self, req: QueuedRequest) {
            self.intake.push(req);
        }
        fn step(&mut self, ledger: &mut RequestLedger) -> Result<(), FatalEngineError> {
            while let Some(req) = self.intake.pop() {
                ledger.admit(req.id)?;
                self.active += 1;
            }
            if !self.signaled {
                self.signaled = true;
                self.entered.wait();
            }
            Ok(())
        }
        fn metrics(&self) -> SchedulerMetrics {
            SchedulerMetrics {
                active: self.active,
                ..SchedulerMetrics::default()
            }
        }
    }

    let b1 = Arc::new(Barrier::new(2));
    let silent_handle = spawn_scheduler(SilentActiveScheduler {
        intake: Vec::new(),
        active: 0,
        entered: Arc::clone(&b1),
        signaled: false,
    });
    let silent_sub = silent_handle.submitter();
    silent_sub.submit(make_req(701, vec![1, 2, 3], 10)).unwrap();
    b1.wait();
    let _ = silent_handle.recv_step(); // admitted update
    // Now every subsequent step emits `updates = []` with `active = 1`.
    // `request_shutdown()` must settle req 701 immediately and exit without spinning!
    silent_sub.request_shutdown();
    let settled = silent_handle
        .recv_step()
        .expect("request_shutdown must settle live request");
    assert_eq!(settled.updates.len(), 1);
    assert_eq!(settled.updates[0].id, RequestId(701));
    assert!(matches!(
        settled.updates[0].terminal,
        Some(TerminalState::Finished(FinishReason::EngineError(_)))
    ));
    assert!(silent_handle.recv_step().is_none());
    silent_handle.shutdown();

    // 3. Synchronous SchedulerDriver rejects submissions once a fatal error has occurred.
    let mut sync_driver = SchedulerDriver::new(SimScheduler::new(SimConfig {
        fail_at_step: Some(1),
        ..SimConfig::default()
    }));
    sync_driver.submit(make_req(1, vec![1], 2)).unwrap();
    let _ = sync_driver.step().unwrap();
    assert!(sync_driver.fatal_error().is_some());
    assert!(sync_driver.submit(make_req(2, vec![1], 2)).is_err());
}
