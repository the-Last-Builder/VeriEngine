//! Toy model configuration and northbound [`Capabilities`] advertisement.

use veriengine::Diagnostic;
use veriengine::model::Capabilities;

/// Configuration for the 2-layer exact-oracle Toy reference model.
#[derive(Clone, Debug, PartialEq)]
pub struct ToyModelConfig {
    pub vocab_size: u32,
    pub hidden_size: u32,
    pub tokens_per_page: u32,
    pub max_context_tokens: usize,
    pub max_batch_tokens: u64,
    pub max_batch_seqs: u64,
    pub rec_decay: f32,
    pub derive_head_scale: f32,
}

impl Default for ToyModelConfig {
    fn default() -> Self {
        Self {
            vocab_size: 64,
            hidden_size: 32,
            tokens_per_page: 8,
            max_context_tokens: 64,
            max_batch_tokens: 32,
            max_batch_seqs: 8,
            rec_decay: 0.5,
            derive_head_scale: 0.5,
        }
    }
}

impl ToyModelConfig {
    /// Maximum pages required per sequence to hold `max_context_tokens`.
    pub fn max_pages_per_seq(&self) -> u32 {
        let max_ctx = u32::try_from(self.max_context_tokens).unwrap_or(u32::MAX);
        max_ctx.div_ceil(self.tokens_per_page.max(1))
    }

    /// Validates configuration invariants required by the Toy `StepGraph` and kernels.
    pub fn validate(&self) -> Result<(), Diagnostic> {
        if self.vocab_size == 0 || self.vocab_size > 64 {
            return Err(Diagnostic::verify(
                "ToyModelConfig.vocab_size",
                "1..=64",
                self.vocab_size.to_string(),
                "head size outside certified row counts",
            ));
        }
        if self.hidden_size != 32 {
            return Err(Diagnostic::verify(
                "ToyModelConfig.hidden_size",
                "32",
                self.hidden_size.to_string(),
                format!(
                    "certified entries require 32 columns, got {}",
                    self.hidden_size
                ),
            ));
        }
        if self.tokens_per_page == 0 {
            return Err(Diagnostic::verify(
                "ToyModelConfig.tokens_per_page",
                ">= 1",
                "0",
                "tokens_per_page must be >= 1",
            ));
        }
        if self.max_context_tokens == 0 || self.max_context_tokens > 128 {
            return Err(Diagnostic::verify(
                "ToyModelConfig.max_context_tokens",
                "1..=128",
                self.max_context_tokens.to_string(),
                "max_context_tokens must be in 1..=128",
            ));
        }
        if !(1..=64).contains(&self.max_batch_tokens) || self.max_batch_seqs == 0 {
            return Err(Diagnostic::verify(
                "ToyModelConfig.max_batch",
                "1..=64 tokens and at least one sequence",
                format!(
                    "max_batch_tokens={}, max_batch_seqs={}",
                    self.max_batch_tokens, self.max_batch_seqs
                ),
                "batch size outside the certified launch range",
            ));
        }
        let page_row_bytes = u64::from(self.max_pages_per_seq()) * 4;
        if self.max_batch_seqs.checked_mul(page_row_bytes).is_none() {
            return Err(Diagnostic::verify(
                "ToyModelConfig.max_batch_seqs",
                "page table size in bytes must fit in U64",
                format!(
                    "{} sequences at {page_row_bytes} bytes each",
                    self.max_batch_seqs
                ),
                "page table size overflow",
            ));
        }
        if self.rec_decay != 0.5 || !matches!(self.derive_head_scale, 0.5 | 1.0) {
            return Err(Diagnostic::verify(
                "ToyModelConfig.scales",
                "rec_decay 0.5 and derive_head_scale 0.5 or 1.0",
                format!(
                    "rec_decay={}, derive_head_scale={}",
                    self.rec_decay, self.derive_head_scale
                ),
                "scale outside the certified kernel catalog",
            ));
        }
        Ok(())
    }

    /// Advertises model capabilities across the northbound Step Contract.
    pub fn capabilities(&self) -> Capabilities {
        Capabilities {
            supports_sampling: false,
            supports_logprobs: false,
            supports_logit_mask: false,
            max_context_tokens: self.max_context_tokens,
            tool_parser_hint: None,
            requires_turn_boundaries: true,
            max_speculative_tokens: 0,
            supported_modalities: Vec::new(),
            batch_invariant: false,
        }
    }
}
