//! Lower batch metadata to bounded launch parameters. No activation,
//! weight or state data is evaluated by the planner.
use crate::{KV_STATE_NAME, REC_STATE_NAME, ToyModelConfig};
use veriengine::model::{StepBatch, StepInputs};
use veriengine::step::{StepBuilder, VarId};

pub(crate) struct Row {
    pub token: VarId,
    pub position: VarId,
    pub page: VarId,
    pub offset: VarId,
    pub end: VarId,
    pub history: Vec<VarId>,
    pub slot: VarId,
}

impl Row {
    pub fn declare(b: &mut StepBuilder, cfg: &ToyModelConfig, context: u64, i: u64) -> Self {
        let mut dim = |field: &str, max: u64| b.var_from_zero(format!("{field}_{i}"), max.max(1));
        Self {
            token: dim("token", u64::from(cfg.vocab_size) - 1),
            position: dim("position", 16),
            page: dim("page", u64::from(u32::MAX)),
            offset: dim("offset", u64::from(cfg.tokens_per_page) - 1),
            end: dim("last", context - 1),
            history: (0..cfg.max_pages_per_seq())
                .map(|p| dim(&format!("history_{p}"), u64::from(u32::MAX)))
                .collect(),
            slot: dim("slot", u64::from(u32::MAX)),
        }
    }
}

pub(crate) fn stage(cfg: &ToyModelConfig, batch: &StepBatch, out: &mut StepInputs) {
    let pages = batch.page_tables.get(KV_STATE_NAME);
    let slots = batch.slot_ids.get(REC_STATE_NAME);
    let per_page = cfg.tokens_per_page.max(1);
    // plan_step has no error return. The engine rejects missing or invalid
    // active metadata as an out-of-domain dimension before enqueue.
    const INVALID: u64 = u64::MAX;
    let width = cfg.max_pages_per_seq();
    for (i, _) in (0..cfg.max_batch_tokens).enumerate() {
        let active = i < batch.tokens.len();
        let token = batch.tokens.get(i).copied().unwrap_or(0);
        let seq = batch.token_seq_indices.get(i).copied().unwrap_or(u32::MAX);
        let row = usize::try_from(seq).unwrap_or(usize::MAX);
        let pos = batch
            .positions
            .get(i)
            .copied()
            .unwrap_or(if active { u32::MAX } else { 0 });
        let len = batch.seq_lens.get(row).copied().unwrap_or(0);
        let end = pos.min(len.saturating_sub(1));
        let page = |p: u32| {
            if !active {
                return 0;
            }
            if p >= width
                || row >= batch.seq_lens.len()
                || usize::try_from(pos).unwrap_or(usize::MAX) >= cfg.max_context_tokens
            {
                return INVALID;
            }
            usize::try_from(u64::from(seq) * u64::from(width) + u64::from(p))
                .ok()
                .and_then(|idx| pages?.get(idx))
                .map_or(INVALID, |&id| u64::from(id))
        };
        let mut set = |name: &str, value: u64| out.set_var(format!("{name}_{i}"), value);
        set(
            "token",
            if token < cfg.vocab_size {
                u64::from(token)
            } else {
                INVALID
            },
        );
        set("position", u64::from(pos % 17));
        set("page", page(pos / per_page));
        set("offset", u64::from(pos % per_page));
        set("last", u64::from(end));
        for p in 0..width {
            // Every padded read is redirected to the first visible key.
            let source = if p * per_page <= end { p } else { 0 };
            set(&format!("history_{p}"), page(source));
        }
        let slot = slots
            .and_then(|items| items.get(row))
            .map_or(INVALID, |&id| u64::from(id));
        set("slot", if active { slot } else { 0 });
    }
}
