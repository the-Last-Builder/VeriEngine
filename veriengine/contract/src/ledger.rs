//! Single-writer request lifecycle ledger enforcing monotonic closed transitions.

use std::collections::BTreeMap;
use std::fmt;

use crate::types::{
    FatalEngineError, FinishReason, RejectReason, RequestId, RequestUpdate, SchedulerMetrics,
    StepOutputs, TerminalState, TokenOutput,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RequestLifecycle {
    Submitted,
    Admitted,
}

/// Error raised when a scheduler attempts an out-of-order lifecycle transition on [`RequestLedger`].
#[must_use]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LedgerError {
    pub request_id: RequestId,
    pub expected: &'static str,
    pub actual: &'static str,
    pub detail: String,
}

impl fmt::Display for LedgerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "ledger violation for {}: {} (expected {}, got {})",
            self.request_id, self.detail, self.expected, self.actual
        )
    }
}

impl std::error::Error for LedgerError {}

/// Single-writer lifecycle ledger guaranteeing every request follows:
/// `Submitted -> (Admitted + 0..N tokens + Finished | Cancelled) | Rejected | Cancelled`.
///
/// On fatal engine termination, [`RequestLedger::settle_fatal`] deterministically closes
/// every remaining `Submitted` (`admitted = false`) and `Admitted` (`admitted = true`)
/// request with `TerminalState::Finished(FinishReason::EngineError(_))`.
///
/// Updates for each touched request within a step are coalesced into a single flat
/// [`RequestUpdate`] emitted in deterministic [`RequestId`] order on [`RequestLedger::flush_step`].
#[derive(Clone, Debug, Default)]
pub struct RequestLedger {
    live: BTreeMap<RequestId, RequestLifecycle>,
    step_updates: BTreeMap<RequestId, RequestUpdate>,
}

impl RequestLedger {
    /// Creates an empty ledger.
    pub fn new() -> Self {
        Self::default()
    }

    /// Number of currently non-terminal requests tracked by the ledger.
    pub fn live_count(&self) -> usize {
        self.live.len()
    }

    /// Registers a newly submitted request before passing it to the scheduler.
    ///
    /// Rejects duplicate registration of both currently live requests and requests that
    /// already terminated during the current unflushed step.
    pub fn register(&mut self, id: RequestId) -> Result<(), LedgerError> {
        if let Some(existing) = self.live.get(&id) {
            return Err(LedgerError {
                request_id: id,
                expected: "unregistered RequestId",
                actual: lifecycle_label(*existing),
                detail: "duplicate request registration".to_owned(),
            });
        }
        if self.step_updates.contains_key(&id) {
            return Err(LedgerError {
                request_id: id,
                expected: "RequestId unused in current unflushed step",
                actual: "already closed in current step",
                detail: "cannot re-register a RequestId before flushing the current step"
                    .to_owned(),
            });
        }
        self.live.insert(id, RequestLifecycle::Submitted);
        Ok(())
    }

    /// Transitions a `Submitted` request to `Admitted`.
    pub fn admit(&mut self, id: RequestId) -> Result<(), LedgerError> {
        let state = self.live.get_mut(&id).ok_or_else(|| LedgerError {
            request_id: id,
            expected: "Submitted",
            actual: "unknown/closed",
            detail: "cannot admit unregistered or already-terminated request".to_owned(),
        })?;
        if *state != RequestLifecycle::Submitted {
            return Err(LedgerError {
                request_id: id,
                expected: "Submitted",
                actual: lifecycle_label(*state),
                detail: "request was already admitted".to_owned(),
            });
        }
        *state = RequestLifecycle::Admitted;
        let entry = self.entry_for(id);
        entry.admitted = true;
        Ok(())
    }

    /// Appends one emitted token to an `Admitted` request in the current step batch.
    pub fn emit_token(&mut self, id: RequestId, token: TokenOutput) -> Result<(), LedgerError> {
        let state = self.live.get(&id).copied().ok_or_else(|| LedgerError {
            request_id: id,
            expected: "Admitted",
            actual: "unknown/closed",
            detail: "cannot emit token for unregistered or closed request".to_owned(),
        })?;
        if state != RequestLifecycle::Admitted {
            return Err(LedgerError {
                request_id: id,
                expected: "Admitted",
                actual: lifecycle_label(state),
                detail: "cannot emit token before admitting request".to_owned(),
            });
        }
        self.entry_for(id).tokens.push(token);
        Ok(())
    }

    /// Completes an `Admitted` request with `reason` and closes its lifecycle.
    pub fn finish(&mut self, id: RequestId, reason: FinishReason) -> Result<(), LedgerError> {
        let state = self.live.get(&id).copied().ok_or_else(|| LedgerError {
            request_id: id,
            expected: "Admitted",
            actual: "unknown/closed",
            detail: "cannot finish unregistered or already-closed request".to_owned(),
        })?;
        if state != RequestLifecycle::Admitted {
            return Err(LedgerError {
                request_id: id,
                expected: "Admitted",
                actual: lifecycle_label(state),
                detail: "cannot finish request before admission (use reject or cancel)".to_owned(),
            });
        }
        self.live.remove(&id);
        self.entry_for(id).terminal = Some(TerminalState::Finished(reason));
        Ok(())
    }

    /// Directly rejects a `Submitted` (not yet admitted) request with `reason`.
    pub fn reject(&mut self, id: RequestId, reason: RejectReason) -> Result<(), LedgerError> {
        let state = self.live.get(&id).copied().ok_or_else(|| LedgerError {
            request_id: id,
            expected: "Submitted",
            actual: "unknown/closed",
            detail: "cannot reject unregistered or already-closed request".to_owned(),
        })?;
        if state != RequestLifecycle::Submitted {
            return Err(LedgerError {
                request_id: id,
                expected: "Submitted",
                actual: lifecycle_label(state),
                detail: "cannot reject request after admission (use finish or cancel)".to_owned(),
            });
        }
        self.live.remove(&id);
        self.entry_for(id).terminal = Some(TerminalState::Rejected(reason));
        Ok(())
    }

    /// Silently cancels a `Submitted` or `Admitted` request after client abort.
    pub fn cancel(&mut self, id: RequestId) -> Result<(), LedgerError> {
        if self.live.remove(&id).is_none() {
            return Err(LedgerError {
                request_id: id,
                expected: "Submitted or Admitted",
                actual: "unknown/closed",
                detail: "cannot cancel unregistered or already-closed request".to_owned(),
            });
        }
        self.entry_for(id).terminal = Some(TerminalState::Aborted);
        Ok(())
    }

    /// Flushes all coalesced per-request updates for `step` into a batched [`StepOutputs`].
    pub fn flush_step(&mut self, step: u64, metrics: SchedulerMetrics) -> StepOutputs {
        let updates = std::mem::take(&mut self.step_updates)
            .into_values()
            .collect();
        StepOutputs {
            step,
            updates,
            metrics,
        }
    }

    /// Deterministically settles every remaining non-terminal request with an engine error so
    /// no client can ever hang if the scheduler thread terminates abnormally.
    pub fn settle_fatal(
        &mut self,
        step: u64,
        fatal: &FatalEngineError,
        metrics: SchedulerMetrics,
    ) -> StepOutputs {
        let remaining: Vec<RequestId> = self.live.keys().copied().collect();
        self.live.clear();
        for id in remaining {
            self.entry_for(id).terminal = Some(TerminalState::Finished(FinishReason::EngineError(
                fatal.to_string(),
            )));
        }
        self.flush_step(step, metrics)
    }

    fn entry_for(&mut self, id: RequestId) -> &mut RequestUpdate {
        self.step_updates
            .entry(id)
            .or_insert_with(|| RequestUpdate {
                id,
                admitted: false,
                tokens: Vec::new(),
                terminal: None,
            })
    }
}

fn lifecycle_label(state: RequestLifecycle) -> &'static str {
    match state {
        RequestLifecycle::Submitted => "Submitted",
        RequestLifecycle::Admitted => "Admitted",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use veriengine_step::ErrorCategory;

    #[test]
    fn ledger_enforces_monotonic_transitions_and_coalesces_tokens() {
        let mut ledger = RequestLedger::new();
        let r1 = RequestId(1);
        let r2 = RequestId(2);
        let r3 = RequestId(3);

        ledger.register(r1).unwrap();
        ledger.register(r2).unwrap();
        ledger.register(r3).unwrap();
        assert_eq!(ledger.live_count(), 3);

        // Emit before admit is rejected.
        assert!(
            ledger
                .emit_token(
                    r1,
                    TokenOutput {
                        token_id: 7,
                        logprob: None
                    }
                )
                .is_err()
        );
        // Finish before admit is rejected.
        assert!(ledger.finish(r1, FinishReason::Stop).is_err());

        // Valid admit + multi-token coalesce + finish in one step.
        ledger.admit(r1).unwrap();
        // Reject after admit is rejected.
        assert!(ledger.reject(r1, RejectReason::QueueFull).is_err());
        ledger
            .emit_token(
                r1,
                TokenOutput {
                    token_id: 10,
                    logprob: Some(-0.1),
                },
            )
            .unwrap();
        ledger
            .emit_token(
                r1,
                TokenOutput {
                    token_id: 11,
                    logprob: Some(-0.2),
                },
            )
            .unwrap();
        ledger.finish(r1, FinishReason::Length).unwrap();
        // Double finish is rejected.
        assert!(ledger.finish(r1, FinishReason::Stop).is_err());
        // Re-registering r1 before flush_step is rejected so step_updates is never corrupted.
        assert!(ledger.register(r1).is_err());

        // Direct rejection of r2 and cancellation of r3.
        ledger.reject(r2, RejectReason::QueueFull).unwrap();
        ledger.cancel(r3).unwrap();
        assert_eq!(ledger.live_count(), 0);

        let batch = ledger.flush_step(1, SchedulerMetrics::default());
        assert_eq!(batch.updates.len(), 3);
        assert_eq!(batch.updates[0].id, r1);
        assert!(batch.updates[0].admitted);
        assert_eq!(batch.updates[0].tokens.len(), 2);
        assert_eq!(
            batch.updates[0].terminal,
            Some(TerminalState::Finished(FinishReason::Length))
        );
        assert_eq!(
            batch.updates[1].terminal,
            Some(TerminalState::Rejected(RejectReason::QueueFull))
        );
        assert_eq!(batch.updates[2].terminal, Some(TerminalState::Aborted));
    }

    #[test]
    fn settle_fatal_closes_all_submitted_and_admitted_requests() {
        let mut ledger = RequestLedger::new();
        ledger.register(RequestId(10)).unwrap();
        ledger.register(RequestId(20)).unwrap();
        ledger.admit(RequestId(10)).unwrap();

        let err = FatalEngineError::new(ErrorCategory::CudaDriver, "device lost");
        let settled = ledger.settle_fatal(5, &err, SchedulerMetrics::default());
        assert_eq!(ledger.live_count(), 0);
        assert_eq!(settled.updates.len(), 2);
        for upd in &settled.updates {
            assert!(matches!(
                upd.terminal,
                Some(TerminalState::Finished(FinishReason::EngineError(_)))
            ));
        }
    }
}
