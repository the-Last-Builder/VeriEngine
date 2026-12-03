//! Opaque byte-level persistent state declarations (`Paged` KV + `PerSeq` recurrent slot).

use makos_pool::StateSpec;
use makos_step::{StateDecl, StateKind};

use crate::config::ToyModelConfig;

/// Name of the paged key/value state pool used by Layer 0.
pub const KV_STATE_NAME: &str = "kv_pages";
/// Name of the per-sequence recurrent state pool used by Layer 1.
pub const REC_STATE_NAME: &str = "rec_slots";

/// Bytes per token stored in `kv_pages`: `[K (hidden f32), V (hidden f32)]`.
pub fn kv_bytes_per_token(cfg: &ToyModelConfig) -> u64 {
    2 * u64::from(cfg.hidden_size) * 4
}

/// Bytes per sequence slot stored in `rec_slots`: `[hidden f32]`.
pub fn rec_bytes_per_seq(cfg: &ToyModelConfig) -> u64 {
    u64::from(cfg.hidden_size) * 4
}

/// Registers the Toy model's opaque byte-level [`StateSpec`]s with `makos-pool`.
///
/// Because this model includes a `PerSeq` recurrent state, checkpoints may only be truncated
/// or reused at exact conversation turn boundaries (`History::Boundary`).
pub fn toy_state_specs(cfg: &ToyModelConfig) -> Vec<StateSpec> {
    vec![
        StateSpec::Paged {
            name: KV_STATE_NAME.to_owned(),
            bytes_per_token: kv_bytes_per_token(cfg),
            tokens_per_page: cfg.tokens_per_page,
        },
        StateSpec::PerSeq {
            name: REC_STATE_NAME.to_owned(),
            bytes_per_seq: rec_bytes_per_seq(cfg),
        },
    ]
}

/// Matching `StepGraph` state declarations for `kv_pages` and `rec_slots`.
pub fn toy_step_state_decls(cfg: &ToyModelConfig) -> Vec<(String, StateDecl)> {
    vec![
        (
            KV_STATE_NAME.to_owned(),
            StateDecl {
                kind: StateKind::Paged {
                    bytes_per_token: kv_bytes_per_token(cfg),
                    tokens_per_page: cfg.tokens_per_page,
                },
                export: false,
                shard: None,
            },
        ),
        (
            REC_STATE_NAME.to_owned(),
            StateDecl {
                kind: StateKind::PerSeq {
                    bytes_per_seq: rec_bytes_per_seq(cfg),
                },
                export: false,
                shard: None,
            },
        ),
    ]
}
