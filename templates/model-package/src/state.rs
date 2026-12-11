//! Opaque byte-level persistent state constants and per-token / per-sequence byte geometry
//! (`Paged` KV + `PerSeq` recurrent slot).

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
