//! Pure-CPU northbound [`Scheduler`] trait, synchronous driver, and threaded channel driver.

use std::collections::BTreeSet;
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender, TryRecvError};
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread::{self, JoinHandle};
use std::time::Duration;

const PENDING_BACKEND_POLL_INTERVAL: Duration = Duration::from_micros(200);

use crate::ledger::{LedgerError, RequestLedger};
use crate::types::{
    AbortFlag, Capabilities, FatalEngineError, QueuedRequest, RequestId, SchedulerMetrics,
    StepOutputs,
};

fn lock_unpoisoned<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Single token-level scheduler interface exposed to frontends and CLIs (pure host, zero CUDA).
pub trait Scheduler {
    /// Advertised engine capabilities for upfront request validation.
    fn capabilities(&self) -> Capabilities;

    /// Accepts ownership of a newly submitted request without performing blocking admission.
    fn submit(&mut self, req: QueuedRequest);

    /// Advances the engine by one logical step, recording all lifecycle transitions in `ledger`.
    fn step(&mut self, ledger: &mut RequestLedger) -> Result<(), FatalEngineError>;

    /// Reports current queue depth, active batch size, and cache counters.
    fn metrics(&self) -> SchedulerMetrics;

    /// Returns `true` when the scheduler has queued requests blocked solely on asynchronous
    /// backend work (such as draining GPU stream fences / quarantined state slots) while
    /// `metrics().active == 0`, signaling event-driven loops to re-poll rather than sleep forever.
    fn has_pending_backend_work(&self) -> bool {
        false
    }

    /// Polls asynchronous backend completion queues and out-of-band control channels while the
    /// scheduler has zero live requests (`live_requests() == 0`).
    fn poll_idle(&mut self) -> Result<(), FatalEngineError> {
        Ok(())
    }
}

/// Synchronous deterministic driver pairing a [`Scheduler`] with its single-writer [`RequestLedger`].
pub struct SchedulerDriver<S: Scheduler> {
    scheduler: S,
    ledger: RequestLedger,
    step_index: u64,
    fatal: Option<FatalEngineError>,
}

impl<S: Scheduler> SchedulerDriver<S> {
    /// Creates a new synchronous driver wrapping `scheduler`.
    pub fn new(scheduler: S) -> Self {
        Self {
            scheduler,
            ledger: RequestLedger::new(),
            step_index: 0,
            fatal: None,
        }
    }

    /// Advertised engine capabilities.
    pub fn capabilities(&self) -> Capabilities {
        self.scheduler.capabilities()
    }

    /// Submits a request, registers it in the ledger, and returns its shared [`AbortFlag`].
    ///
    /// Rejects submissions once the driver has terminated with a [`FatalEngineError`].
    pub fn submit(&mut self, req: QueuedRequest) -> Result<AbortFlag, LedgerError> {
        if self.fatal.is_some() {
            return Err(LedgerError {
                request_id: req.id,
                expected: "live scheduler driver",
                actual: "terminated after fatal error",
                detail: "cannot submit request after scheduler driver terminated fatally"
                    .to_owned(),
            });
        }
        let abort = req.abort.clone();
        self.ledger.register(req.id)?;
        self.scheduler.submit(req);
        Ok(abort)
    }

    /// Executes one logical step and returns the coalesced [`StepOutputs`].
    ///
    /// If the scheduler returns [`FatalEngineError`], all remaining live requests are
    /// immediately settled in the returned [`StepOutputs`] and subsequent steps return `None`.
    pub fn step(&mut self) -> Option<StepOutputs> {
        if self.fatal.is_some() {
            return None;
        }
        self.step_index = self.step_index.saturating_add(1);
        match self.scheduler.step(&mut self.ledger) {
            Ok(()) => Some(
                self.ledger
                    .flush_step(self.step_index, self.scheduler.metrics()),
            ),
            Err(err) => {
                let settled =
                    self.ledger
                        .settle_fatal(self.step_index, &err, self.scheduler.metrics());
                self.fatal = Some(err);
                Some(settled)
            }
        }
    }

    /// Polls backend queues and out-of-band control channels while no requests are live.
    pub fn poll_idle(&mut self) -> Result<(), FatalEngineError> {
        if self.fatal.is_some() {
            return Ok(());
        }
        if let Err(err) = self.scheduler.poll_idle() {
            self.fatal = Some(err.clone());
            return Err(err);
        }
        Ok(())
    }

    /// Forces a fatal settlement of all live ledger requests plus any `extra_ids` drained
    /// from an intake channel after closing submission.
    pub fn force_fatal(&mut self, err: FatalEngineError, extra_ids: &[RequestId]) -> StepOutputs {
        self.step_index = self.step_index.saturating_add(1);
        for &id in extra_ids {
            let _ = self.ledger.register(id);
        }
        let settled = self
            .ledger
            .settle_fatal(self.step_index, &err, self.scheduler.metrics());
        self.fatal = Some(err);
        settled
    }

    /// Settles additional in-transit `extra_ids` using the already-recorded fatal error.
    pub fn settle_additional_fatal(&mut self, extra_ids: &[RequestId]) -> Option<StepOutputs> {
        let err = self.fatal.as_ref()?.clone();
        if extra_ids.is_empty() {
            return None;
        }
        for &id in extra_ids {
            let _ = self.ledger.register(id);
        }
        Some(
            self.ledger
                .settle_fatal(self.step_index, &err, self.scheduler.metrics()),
        )
    }

    /// Returns the fatal error if the engine terminated abnormally.
    pub fn fatal_error(&self) -> Option<&FatalEngineError> {
        self.fatal.as_ref()
    }

    /// Number of currently live (non-terminal) requests in the ledger.
    pub fn live_requests(&self) -> usize {
        self.ledger.live_count()
    }

    /// Borrows the underlying scheduler.
    pub fn scheduler(&self) -> &S {
        &self.scheduler
    }
}

enum ControlMsg {
    Submit(QueuedRequest),
    Wake,
    Shutdown,
}

/// Cloneable, thread-safe (`Send + Sync`) submission handle for concurrent frontends.
///
/// Frontends can share `SubmitHandle` across HTTP worker threads while a dedicated
/// demultiplexer thread owns [`SchedulerHandle`] to drain [`StepOutputs`] without locking.
#[must_use]
#[derive(Clone)]
pub struct SubmitHandle {
    capabilities: Capabilities,
    tx: Arc<Mutex<Option<Sender<ControlMsg>>>>,
}

impl SubmitHandle {
    /// Engine capabilities captured at startup.
    pub fn capabilities(&self) -> &Capabilities {
        &self.capabilities
    }

    /// Submits a request over the unbounded intake channel and returns its shared [`AbortFlag`].
    ///
    /// Attaches a wake callback to `req.abort` so cancelling the request immediately wakes
    /// a stalled scheduler thread with zero polling.
    pub fn submit(&self, req: QueuedRequest) -> Result<AbortFlag, FatalEngineError> {
        let abort = req.abort.clone();
        let weak_tx = Arc::downgrade(&self.tx);
        abort.attach_waker(Arc::new(move || {
            if let Some(shared_tx) = weak_tx.upgrade() {
                let guard = lock_unpoisoned(&shared_tx);
                if let Some(ref tx) = *guard {
                    let _ = tx.send(ControlMsg::Wake);
                }
            }
        }));
        let guard = lock_unpoisoned(&self.tx);
        let Some(ref tx) = *guard else {
            return Err(FatalEngineError::new(
                veriengine_step::ErrorCategory::CallerApi,
                "scheduler handle already shut down or terminated",
            ));
        };
        tx.send(ControlMsg::Submit(req)).map_err(|_| {
            FatalEngineError::new(
                veriengine_step::ErrorCategory::CallerApi,
                "scheduler thread terminated before accepting request",
            )
        })?;
        Ok(abort)
    }

    /// Explicitly wakes the background scheduler thread (for example, right after flipping an
    /// [`AbortFlag`] or completing an external asynchronous hydration transfer).
    pub fn wake(&self) {
        let guard = lock_unpoisoned(&self.tx);
        if let Some(ref tx) = *guard {
            let _ = tx.send(ControlMsg::Wake);
        }
    }

    /// Signals the scheduler thread to shut down promptly and settle any remaining live requests.
    pub fn request_shutdown(&self) {
        let mut guard = lock_unpoisoned(&self.tx);
        if let Some(tx) = guard.take() {
            let _ = tx.send(ControlMsg::Shutdown);
        }
    }
}

/// Handle to a dedicated background scheduler thread.
#[must_use]
pub struct SchedulerHandle {
    capabilities: Capabilities,
    tx: Arc<Mutex<Option<Sender<ControlMsg>>>>,
    rx: Option<Receiver<StepOutputs>>,
    join: Option<JoinHandle<()>>,
}

impl SchedulerHandle {
    /// Engine capabilities captured at startup.
    pub fn capabilities(&self) -> &Capabilities {
        &self.capabilities
    }

    /// Returns a cloneable `Send + Sync` [`SubmitHandle`] so producer threads can submit
    /// requests and wake the scheduler concurrently while another thread calls [`Self::recv_step`].
    pub fn submitter(&self) -> SubmitHandle {
        SubmitHandle {
            capabilities: self.capabilities.clone(),
            tx: Arc::clone(&self.tx),
        }
    }

    /// Submits a request over the unbounded intake channel and returns its shared [`AbortFlag`].
    pub fn submit(&self, req: QueuedRequest) -> Result<AbortFlag, FatalEngineError> {
        self.submitter().submit(req)
    }

    /// Explicitly wakes the background scheduler thread (for example, right after flipping an
    /// [`AbortFlag`] or completing an external asynchronous hydration transfer).
    pub fn wake(&self) {
        self.submitter().wake();
    }

    /// Blocks until the next batched [`StepOutputs`] arrives or the scheduler exits.
    pub fn recv_step(&self) -> Option<StepOutputs> {
        self.rx.as_ref()?.recv().ok()
    }

    /// Non-blocking poll for the next [`StepOutputs`].
    pub fn try_recv_step(&self) -> Option<StepOutputs> {
        self.rx.as_ref()?.try_recv().ok()
    }

    /// Requests shutdown and joins the scheduler thread.
    pub fn shutdown(mut self) {
        self.stop_inner();
    }

    fn stop_inner(&mut self) {
        {
            let mut guard = lock_unpoisoned(&self.tx);
            if let Some(tx) = guard.take() {
                let _ = tx.send(ControlMsg::Shutdown);
            }
        }
        // Disconnect the output receiver before joining so active in-flight steps exit
        // promptly instead of queuing unread outputs indefinitely during Drop/shutdown.
        let _ = self.rx.take();
        if let Some(handle) = self.join.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for SchedulerHandle {
    fn drop(&mut self) {
        self.stop_inner();
    }
}

fn close_intake_and_drain(
    intake_tx: &Arc<Mutex<Option<Sender<ControlMsg>>>>,
    ctrl_rx: &Receiver<ControlMsg>,
) -> Vec<RequestId> {
    {
        let mut guard = lock_unpoisoned(intake_tx);
        let _ = guard.take();
    }
    let mut pending = Vec::new();
    while let Ok(msg) = ctrl_rx.try_recv() {
        if let ControlMsg::Submit(req) = msg {
            pending.push(req.id);
        }
    }
    pending
}

fn settle_and_exit_on_shutdown<S: Scheduler>(
    driver: &mut SchedulerDriver<S>,
    worker_tx: &Arc<Mutex<Option<Sender<ControlMsg>>>>,
    ctrl_rx: &Receiver<ControlMsg>,
    out_tx: &Sender<StepOutputs>,
) {
    let extra = close_intake_and_drain(worker_tx, ctrl_rx);
    if driver.live_requests() > 0 || !extra.is_empty() {
        let fatal = FatalEngineError::new(
            veriengine_step::ErrorCategory::CallerApi,
            "scheduler shut down while requests were live",
        );
        let settled = driver.force_fatal(fatal, &extra);
        if !settled.updates.is_empty() {
            let _ = out_tx.send(settled);
        }
    }
}

/// Event-driven scheduler loop handle passed to [`spawn_scheduler_with`] closures.
///
/// Allows a background scheduler thread to open stack-scoped resources (such as a `VeriCache`
/// cache session) and then drive any [`Scheduler`] borrowing those stack-scoped resources.
pub struct SchedulerLoop {
    worker_tx: Arc<Mutex<Option<Sender<ControlMsg>>>>,
    ctrl_rx: Receiver<ControlMsg>,
    out_tx: Sender<StepOutputs>,
}

impl SchedulerLoop {
    /// Drives `scheduler` until shutdown or a [`FatalEngineError`], settling all live requests
    /// deterministically before returning.
    pub fn run<S: Scheduler>(self, scheduler: S) {
        self.run_with_request_observer(scheduler, |_| Ok(()));
    }

    /// Drives `scheduler` until shutdown or a [`FatalEngineError`], invoking `on_submit` for every
    /// incoming [`QueuedRequest`] before forwarding it to `scheduler`.
    pub fn run_with_request_observer<S, F>(self, scheduler: S, on_submit: F)
    where
        S: Scheduler,
        F: FnMut(&QueuedRequest) -> Result<(), FatalEngineError>,
    {
        run_scheduler_loop(
            scheduler,
            self.worker_tx,
            self.ctrl_rx,
            self.out_tx,
            on_submit,
        );
    }
}

/// Spawns a dedicated background scheduler thread whose entry closure initializes thread-local or
/// stack-scoped resources and invokes [`SchedulerLoop::run`].
pub fn spawn_scheduler_with<F>(capabilities: Capabilities, run_in_thread: F) -> SchedulerHandle
where
    F: FnOnce(SchedulerLoop) + Send + 'static,
{
    let (ctrl_tx, ctrl_rx) = mpsc::channel::<ControlMsg>();
    let (out_tx, out_rx) = mpsc::channel::<StepOutputs>();
    let shared_tx = Arc::new(Mutex::new(Some(ctrl_tx)));
    let worker_tx = Arc::clone(&shared_tx);

    let join = thread::spawn(move || {
        run_in_thread(SchedulerLoop {
            worker_tx,
            ctrl_rx,
            out_tx,
        });
    });

    SchedulerHandle {
        capabilities,
        tx: shared_tx,
        rx: Some(out_rx),
        join: Some(join),
    }
}

/// Spawns a dedicated pure-CPU scheduler loop thread draining unbounded intake into
/// [`RequestLedger`] and streaming batched [`StepOutputs`] back to the caller.
pub fn spawn_scheduler<S: Scheduler + Send + 'static>(scheduler: S) -> SchedulerHandle {
    let capabilities = scheduler.capabilities();
    spawn_scheduler_with(capabilities, move |runner| runner.run(scheduler))
}

fn run_scheduler_loop<S, F>(
    scheduler: S,
    worker_tx: Arc<Mutex<Option<Sender<ControlMsg>>>>,
    ctrl_rx: Receiver<ControlMsg>,
    out_tx: Sender<StepOutputs>,
    mut on_submit: F,
) where
    S: Scheduler,
    F: FnMut(&QueuedRequest) -> Result<(), FatalEngineError>,
{
    let mut driver = SchedulerDriver::new(scheduler);
    let mut shutting_down = false;
    let mut wait_for_event = false;
    let mut poll_pending_backend = false;

    loop {
        if shutting_down {
            settle_and_exit_on_shutdown(&mut driver, &worker_tx, &ctrl_rx, &out_tx);
            break;
        }
        // When completely idle (`live_requests == 0`) but the backend has pending async/admin
        // maintenance (e.g., the final active request just retired and unblocked a pending
        // drain-and-commit operation), drive `poll_idle()` immediately before sleeping.
        if driver.live_requests() == 0
            && driver.scheduler().has_pending_backend_work()
            && let Err(fatal) = driver.poll_idle()
        {
            let extra = close_intake_and_drain(&worker_tx, &ctrl_rx);
            let settled = driver.force_fatal(fatal, &extra);
            if !settled.updates.is_empty() {
                let _ = out_tx.send(settled);
            }
            break;
        }

        // Block event-driven whenever completely idle or when live requests are waiting with
        // zero active compute progress (e.g., pending async hydration, drain pause, or client
        // abort). Flipping any submitted `AbortFlag`, calling `SubmitHandle::wake()`, submitting a
        // new request, or shutting down wakes `ctrl_rx` immediately without spinning. When the
        // scheduler reports pending asynchronous backend work (e.g., quarantined GPU slots or an
        // in-flight off-thread prepare), bound the wait so cache polling resumes automatically.
        let pending_backend = driver.scheduler().has_pending_backend_work();
        if driver.live_requests() == 0 || wait_for_event || poll_pending_backend {
            let was_idle = driver.live_requests() == 0;
            let bounded_wait = poll_pending_backend || pending_backend;
            wait_for_event = false;
            poll_pending_backend = false;
            let msg = if bounded_wait {
                match ctrl_rx.recv_timeout(PENDING_BACKEND_POLL_INTERVAL) {
                    Ok(m) => Some(m),
                    Err(RecvTimeoutError::Timeout) => None,
                    Err(RecvTimeoutError::Disconnected) => {
                        settle_and_exit_on_shutdown(&mut driver, &worker_tx, &ctrl_rx, &out_tx);
                        break;
                    }
                }
            } else {
                match ctrl_rx.recv() {
                    Ok(m) => Some(m),
                    Err(_) => {
                        settle_and_exit_on_shutdown(&mut driver, &worker_tx, &ctrl_rx, &out_tx);
                        break;
                    }
                }
            };
            match msg {
                Some(ControlMsg::Submit(req)) => {
                    let req_id = req.id;
                    let submit_res = on_submit(&req)
                        .and_then(|()| driver.submit(req).map_err(FatalEngineError::from));
                    if let Err(fatal) = submit_res {
                        let mut extra = close_intake_and_drain(&worker_tx, &ctrl_rx);
                        extra.push(req_id);
                        let settled = driver.force_fatal(fatal, &extra);
                        let _ = out_tx.send(settled);
                        break;
                    }
                }
                Some(ControlMsg::Wake) => {
                    if was_idle {
                        if let Err(fatal) = driver.poll_idle() {
                            let extra = close_intake_and_drain(&worker_tx, &ctrl_rx);
                            let settled = driver.force_fatal(fatal, &extra);
                            if !settled.updates.is_empty() {
                                let _ = out_tx.send(settled);
                            }
                            break;
                        }
                        continue;
                    }
                }
                Some(ControlMsg::Shutdown) => {
                    settle_and_exit_on_shutdown(&mut driver, &worker_tx, &ctrl_rx, &out_tx);
                    break;
                }
                None => {
                    if was_idle {
                        if let Err(fatal) = driver.poll_idle() {
                            let extra = close_intake_and_drain(&worker_tx, &ctrl_rx);
                            let settled = driver.force_fatal(fatal, &extra);
                            if !settled.updates.is_empty() {
                                let _ = out_tx.send(settled);
                            }
                            break;
                        }
                        continue;
                    }
                }
            }
        }

        // Drain all queued submissions non-blockingly before running this step.
        let mut submit_fatal: Option<(FatalEngineError, RequestId)> = None;
        loop {
            match ctrl_rx.try_recv() {
                Ok(ControlMsg::Submit(req)) => {
                    let req_id = req.id;
                    let submit_res = on_submit(&req)
                        .and_then(|()| driver.submit(req).map_err(FatalEngineError::from));
                    if let Err(fatal) = submit_res {
                        submit_fatal = Some((fatal, req_id));
                        break;
                    }
                }
                Ok(ControlMsg::Wake) => {}
                Ok(ControlMsg::Shutdown) => {
                    shutting_down = true;
                    break;
                }
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => {
                    shutting_down = true;
                    break;
                }
            }
        }
        if let Some((fatal, failed_id)) = submit_fatal {
            let mut extra = close_intake_and_drain(&worker_tx, &ctrl_rx);
            extra.push(failed_id);
            let settled = driver.force_fatal(fatal, &extra);
            let _ = out_tx.send(settled);
            break;
        }

        if shutting_down {
            settle_and_exit_on_shutdown(&mut driver, &worker_tx, &ctrl_rx, &out_tx);
            break;
        }

        let Some(mut outputs) = driver.step() else {
            break;
        };
        let is_fatal = driver.fatal_error().is_some();
        if is_fatal {
            // Close intake atomically BEFORE draining so zero accepted requests are orphaned,
            // while deduplicating against IDs already terminated in this step's outputs.
            let extra = close_intake_and_drain(&worker_tx, &ctrl_rx);
            let emitted_ids: BTreeSet<RequestId> = outputs.updates.iter().map(|u| u.id).collect();
            let unseen: Vec<RequestId> = extra
                .into_iter()
                .filter(|id| !emitted_ids.contains(id))
                .collect::<BTreeSet<_>>()
                .into_iter()
                .collect();
            if let Some(extra_out) = driver.settle_additional_fatal(&unseen) {
                outputs.updates.extend(extra_out.updates);
                outputs.updates.sort_by_key(|u| u.id);
            }
            if !outputs.updates.is_empty() {
                let _ = out_tx.send(outputs);
            }
            break;
        }

        let no_progress = outputs.updates.is_empty() && outputs.metrics.active == 0;
        if !outputs.updates.is_empty() && out_tx.send(outputs).is_err() {
            break;
        }
        if no_progress && driver.live_requests() > 0 {
            if driver.scheduler().has_pending_backend_work() {
                poll_pending_backend = true;
            } else {
                wait_for_event = true;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sim::{SimConfig, SimScheduler};
    use crate::types::{History, SamplingParams, TenantId, TerminalState};

    #[test]
    fn scheduler_loop_request_observer_captures_submitted_requests() {
        let observed = Arc::new(Mutex::new(Vec::<(u64, usize)>::new()));
        let obs_clone = Arc::clone(&observed);
        let sim = SimScheduler::new(SimConfig {
            capabilities: Capabilities {
                supports_sampling: false,
                supports_logprobs: false,
                supports_logit_mask: false,
                max_context_tokens: 64,
                tool_parser_hint: None,
                requires_turn_boundaries: false,
                max_speculative_tokens: 0,
                supported_modalities: Vec::new(),
                batch_invariant: false,
            },
            max_active_batch: 2,
            max_queue_depth: 8,
            vocab_size: 32,
            stop_token: Some(0),
            fail_at_step: None,
        });
        let handle = spawn_scheduler_with(sim.capabilities(), move |runner| {
            runner.run_with_request_observer(sim, move |req| {
                obs_clone
                    .lock()
                    .unwrap()
                    .push((req.id.0, req.prompt_tokens.len()));
                Ok(())
            });
        });
        handle
            .submit(QueuedRequest {
                id: RequestId(7),
                tenant_id: TenantId::default(),
                prompt_tokens: vec![1, 2, 3],
                max_tokens: 2,
                history: History::Flat,
                sampling: SamplingParams::greedy(),
                want_logprobs: false,
                logit_mask: None,
                media_spans: Vec::new(),
                custom_inputs: Arc::default(),
                abort: AbortFlag::new(),
            })
            .unwrap();
        while let Some(out) = handle.recv_step() {
            if out
                .updates
                .iter()
                .any(|u| matches!(u.terminal, Some(TerminalState::Finished(_))))
            {
                break;
            }
        }
        handle.shutdown();
        assert_eq!(*observed.lock().unwrap(), vec![(7, 3)]);
    }
}
