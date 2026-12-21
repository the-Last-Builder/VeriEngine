//! Zero-GPU deterministic [`SimScheduler`] for pure-CPU serving contract verification.

use std::collections::{BTreeMap, VecDeque};

use veriengine_pool::MediaSpan;
use veriengine_step::ErrorCategory;

use crate::ledger::RequestLedger;
use crate::scheduler::Scheduler;
use crate::types::{
    Capabilities, FatalEngineError, FinishReason, QueuedRequest, RejectReason, RequestId,
    SchedulerMetrics, TokenOutput,
};

/// Configuration for [`SimScheduler`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SimConfig {
    pub capabilities: Capabilities,
    pub max_active_batch: usize,
    pub max_queue_depth: usize,
    pub vocab_size: u32,
    /// Optional stop token ID triggering [`FinishReason::Stop`].
    pub stop_token: Option<u32>,
    /// Optional logical step index at which to inject a [`FatalEngineError`].
    pub fail_at_step: Option<u64>,
}

impl Default for SimConfig {
    fn default() -> Self {
        Self {
            capabilities: Capabilities {
                supports_sampling: true,
                supports_logprobs: false,
                supports_logit_mask: false,
                max_context_tokens: 4096,
                tool_parser_hint: None,
                requires_turn_boundaries: false,
                max_speculative_tokens: 0,
                supported_modalities: Vec::new(),
                batch_invariant: false,
            },
            max_active_batch: 4,
            max_queue_depth: 64,
            vocab_size: 1024,
            stop_token: None,
            fail_at_step: None,
        }
    }
}

struct ActiveSimRequest {
    req: QueuedRequest,
    prompt_digest: u64,
    generated: usize,
}

/// Pure-CPU deterministic scheduler emitting reproducible token sequences without a GPU.
pub struct SimScheduler {
    config: SimConfig,
    intake: VecDeque<QueuedRequest>,
    waiting: VecDeque<QueuedRequest>,
    active: BTreeMap<RequestId, ActiveSimRequest>,
    metrics: SchedulerMetrics,
}

impl SimScheduler {
    /// Creates a new deterministic [`SimScheduler`].
    pub fn new(config: SimConfig) -> Self {
        Self {
            config,
            intake: VecDeque::new(),
            waiting: VecDeque::new(),
            active: BTreeMap::new(),
            metrics: SchedulerMetrics::default(),
        }
    }

    /// Number of currently active requests (useful for zero-leak assertions after aborts).
    pub fn active_count(&self) -> usize {
        self.active.len()
    }

    fn next_token(vocab_size: u32, prompt_digest: u64, generated_idx: usize, seed: u64) -> u32 {
        let vocab = vocab_size.max(2);
        let mixed = prompt_digest
            .wrapping_add((generated_idx as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15))
            .wrapping_add(seed.wrapping_mul(0xbf58_476d_1ce4_e5b9));
        ((mixed ^ (mixed >> 29)) as u32) % vocab
    }
}

fn hash_prompt(tokens: &[u32], media_spans: &[MediaSpan]) -> u64 {
    let mut acc = 0xcbf2_9ce4_8422_2325u64;
    for &t in tokens {
        acc ^= u64::from(t);
        acc = acc.wrapping_mul(0x0000_0100_0000_01b3);
    }
    for span in media_spans {
        acc ^= u64::try_from(span.start_pos).unwrap_or(u64::MAX);
        acc = acc.wrapping_mul(0x0000_0100_0000_01b3);
        acc ^= u64::try_from(span.token_len).unwrap_or(u64::MAX);
        acc = acc.wrapping_mul(0x0000_0100_0000_01b3);
        let mod_code: u64 = match span.modality {
            veriengine_pool::MediaModality::Image => 1,
            veriengine_pool::MediaModality::Video => 2,
            veriengine_pool::MediaModality::Audio => 3,
            veriengine_pool::MediaModality::Custom(tag) => 0x1_0000 | u64::from(tag),
        };
        acc ^= mod_code;
        acc = acc.wrapping_mul(0x0000_0100_0000_01b3);
        for &b in &span.content_sha256 {
            acc ^= u64::from(b);
            acc = acc.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    acc
}

impl Scheduler for SimScheduler {
    fn capabilities(&self) -> Capabilities {
        self.config.capabilities.clone()
    }

    fn submit(&mut self, req: QueuedRequest) {
        self.intake.push_back(req);
    }

    fn step(&mut self, ledger: &mut RequestLedger) -> Result<(), FatalEngineError> {
        self.metrics.logical_step = self.metrics.logical_step.saturating_add(1);

        if let Some(fail_step) = self.config.fail_at_step
            && self.metrics.logical_step >= fail_step
        {
            return Err(FatalEngineError::new(
                ErrorCategory::CudaDriver,
                format!("injected fatal error at step {}", self.metrics.logical_step),
            ));
        }

        // 0. Evict any aborted requests sitting in `waiting` first so disconnected clients
        //    never hold waiting slots or trigger false `QueueFull` rejections.
        let waiting_len = self.waiting.len();
        for _ in 0..waiting_len {
            if let Some(req) = self.waiting.pop_front() {
                if req.abort.is_aborted() {
                    ledger.cancel(req.id)?;
                    self.metrics.aborted_total = self.metrics.aborted_total.saturating_add(1);
                } else {
                    self.waiting.push_back(req);
                }
            }
        }

        // 1. Admit already-waiting requests first (strict FIFO priority) up to `max_active_batch`.
        while self.active.len() < self.config.max_active_batch {
            let Some(req) = self.waiting.pop_front() else {
                break;
            };
            let id = req.id;
            let digest = hash_prompt(&req.prompt_tokens, &req.media_spans);
            ledger.admit(id)?;
            self.active.insert(
                id,
                ActiveSimRequest {
                    req,
                    prompt_digest: digest,
                    generated: 0,
                },
            );
        }

        // 2. Validate newly submitted intake requests: admit directly if batch headroom remains,
        //    otherwise enqueue up to `max_queue_depth`.
        while let Some(req) = self.intake.pop_front() {
            if req.abort.is_aborted() {
                ledger.cancel(req.id)?;
                self.metrics.aborted_total = self.metrics.aborted_total.saturating_add(1);
                continue;
            }
            if let Err(reason) = self.config.capabilities.validate_request(&req) {
                ledger.reject(req.id, reason)?;
                self.metrics.rejected_total = self.metrics.rejected_total.saturating_add(1);
                continue;
            }
            if self.active.len() < self.config.max_active_batch {
                let id = req.id;
                let digest = hash_prompt(&req.prompt_tokens, &req.media_spans);
                ledger.admit(id)?;
                self.active.insert(
                    id,
                    ActiveSimRequest {
                        req,
                        prompt_digest: digest,
                        generated: 0,
                    },
                );
            } else if self.waiting.len() < self.config.max_queue_depth {
                self.waiting.push_back(req);
            } else {
                ledger.reject(req.id, RejectReason::QueueFull)?;
                self.metrics.rejected_total = self.metrics.rejected_total.saturating_add(1);
            }
        }

        // 3. Advance every active request by one token (retiring cancelled or completed ones).
        let active_ids: Vec<RequestId> = self.active.keys().copied().collect();
        let mut to_remove: Vec<RequestId> = Vec::new();
        for id in active_ids {
            let Some(entry) = self.active.get_mut(&id) else {
                continue;
            };
            if entry.req.abort.is_aborted() {
                ledger.cancel(id)?;
                self.metrics.aborted_total = self.metrics.aborted_total.saturating_add(1);
                to_remove.push(id);
                continue;
            }
            if entry.req.max_tokens == 0 {
                ledger.finish(id, FinishReason::Length)?;
                self.metrics.finished_total = self.metrics.finished_total.saturating_add(1);
                to_remove.push(id);
                continue;
            }

            let effective_seed = if entry.req.sampling.is_greedy() {
                0
            } else {
                entry.req.sampling.seed
            };
            let token_id = Self::next_token(
                self.config.vocab_size,
                entry.prompt_digest,
                entry.generated,
                effective_seed,
            );
            let logprob = if entry.req.want_logprobs {
                Some(-0.25)
            } else {
                None
            };
            ledger.emit_token(id, TokenOutput { token_id, logprob })?;
            entry.generated += 1;

            if self.config.stop_token == Some(token_id) {
                ledger.finish(id, FinishReason::Stop)?;
                self.metrics.finished_total = self.metrics.finished_total.saturating_add(1);
                to_remove.push(id);
            } else if entry.generated >= entry.req.max_tokens {
                ledger.finish(id, FinishReason::Length)?;
                self.metrics.finished_total = self.metrics.finished_total.saturating_add(1);
                to_remove.push(id);
            }
        }

        for id in to_remove {
            self.active.remove(&id);
        }

        self.metrics.queued = self.waiting.len();
        self.metrics.active = self.active.len();
        Ok(())
    }

    fn metrics(&self) -> SchedulerMetrics {
        self.metrics
    }
}

#[cfg(test)]
mod tests;
