//! Anonymized request-trace format, GPU-measured latency lookup tables, and `VeriCache` media
//! performance curves shared between online serving, benchmarking, and pure-CPU policy replay.

use serde::{Deserialize, Serialize};

use makos_step::Diagnostic;

/// Single anonymized request arrival event recorded for deterministic offline policy replay.
///
/// Contains strictly structural lengths, arrival timestamps, tenant labels, and opaque shared-prefix
/// group identifiers (zero raw prompt text or sensitive payload bytes).
#[must_use]
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AnonymizedRequestEvent {
    pub request_id: u64,
    /// Arrival offset in microseconds relative to trace start.
    pub arrival_us: u64,
    pub tenant_id: String,
    pub prompt_tokens: usize,
    pub output_tokens: usize,
    /// Optional shared-prefix group identifier for deterministic synthetic token collisions.
    #[serde(default)]
    pub shared_prefix_id: Option<u64>,
    /// Number of leading prompt tokens shared across requests in `shared_prefix_id`.
    #[serde(default)]
    pub shared_prefix_tokens: usize,
    /// Optional completed conversation turn boundaries (`History::Boundary`).
    #[serde(default)]
    pub turn_end_tokens: Vec<usize>,
    /// Optional client disconnect simulation: abort after emitting this many tokens.
    #[serde(default)]
    pub abort_after_tokens: Option<usize>,
}

impl AnonymizedRequestEvent {
    /// Generates deterministic synthetic token IDs matching `prompt_tokens` and sharing identical
    /// leading tokens across all requests with the same `shared_prefix_id`.
    #[must_use]
    pub fn synthesize_prompt_tokens(&self, vocab_size: u32) -> Vec<u32> {
        let vocab = vocab_size.max(4);
        let shared = self.shared_prefix_tokens.min(self.prompt_tokens);
        let mut tokens = Vec::with_capacity(self.prompt_tokens);

        let prefix_seed = self
            .shared_prefix_id
            .unwrap_or(self.request_id.wrapping_mul(0x9e37_79b9_7f4a_7c15));
        for pos in 0..shared {
            let mixed = mix64(prefix_seed ^ (pos as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9));
            tokens.push(((mixed as u32) % (vocab - 1)) + 1);
        }

        let unique_seed = self
            .request_id
            .wrapping_mul(0x94d0_49bb_1331_11eb)
            .wrapping_add(0x517c_c1b7_2722_0a95);
        for pos in shared..self.prompt_tokens {
            let mixed = mix64(unique_seed ^ (pos as u64).wrapping_mul(0x2545_f491_4f6c_dd1d));
            tokens.push(((mixed as u32) % (vocab - 1)) + 1);
        }
        tokens
    }
}

fn mix64(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// Parses newline-delimited JSON ([`AnonymizedRequestEvent`] per non-empty line).
pub fn parse_request_trace_jsonl(
    raw: &str,
    subject: &str,
) -> Result<Vec<AnonymizedRequestEvent>, Diagnostic> {
    let mut out = Vec::new();
    for (line_idx, line) in raw.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let item: AnonymizedRequestEvent = serde_json::from_str(trimmed).map_err(|err| {
            Diagnostic::verify(
                format!("{subject}:{}", line_idx + 1),
                "valid AnonymizedRequestEvent JSON object",
                err.to_string(),
                "failed to parse anonymized request trace JSONL row",
            )
        })?;
        if item.prompt_tokens == 0 {
            return Err(Diagnostic::verify(
                format!("{subject}:{}.prompt_tokens", line_idx + 1),
                ">= 1",
                "0",
                "request trace entry must have at least 1 prompt token",
            ));
        }
        out.push(item);
    }
    Ok(out)
}

/// Formats anonymized request events as deterministic newline-delimited JSON.
pub fn format_request_trace_jsonl(events: &[AnonymizedRequestEvent]) -> Result<String, Diagnostic> {
    let mut out = String::new();
    for (idx, event) in events.iter().enumerate() {
        let line = serde_json::to_string(event).map_err(|err| {
            Diagnostic::verify(
                format!("request_trace[{idx}]"),
                "serializable AnonymizedRequestEvent",
                err.to_string(),
                "failed to serialize anonymized request trace row",
            )
        })?;
        out.push_str(&line);
        out.push('\n');
    }
    Ok(out)
}

/// Single measured bucket row inside a GPU-calibrated [`BenchLatencyTable`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BenchLatencyEntry {
    pub program: String,
    pub is_single_token_step: bool,
    pub batch_seqs: usize,
    pub query_tokens: usize,
    pub context_tokens: usize,
    pub p50_us: f64,
}

/// GPU-measured step latency lookup table exported by `makos bench` and consumed directly by
/// offline pure-CPU policy replay simulators (zero theoretical cost formulas).
#[must_use]
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct BenchLatencyTable {
    pub target_sm: String,
    pub profile_name: String,
    pub entries: Vec<BenchLatencyEntry>,
}

impl BenchLatencyTable {
    /// Estimates step latency in microseconds for `(is_single_token_step, batch_seqs, query_tokens,
    /// mean_context_tokens)` by distance-weighted inverse interpolation over measured GPU buckets.
    #[must_use]
    pub fn estimate_step_us(
        &self,
        is_single_token_step: bool,
        batch_seqs: usize,
        query_tokens: usize,
        mean_context_tokens: usize,
    ) -> f64 {
        let filtered: Vec<&BenchLatencyEntry> = self
            .entries
            .iter()
            .filter(|e| e.is_single_token_step == is_single_token_step)
            .collect();
        let pool: Vec<&BenchLatencyEntry> = if filtered.is_empty() {
            self.entries.iter().collect()
        } else {
            filtered
        };
        if pool.is_empty() {
            return 100.0;
        }

        let q = (query_tokens.max(1)) as f64;
        let s = (batch_seqs.max(1)) as f64;
        let c = (mean_context_tokens.max(1)) as f64;

        // Check exact match first.
        for e in &pool {
            if e.batch_seqs == batch_seqs
                && e.query_tokens == query_tokens
                && e.context_tokens == mean_context_tokens
            {
                return e.p50_us.max(1.0);
            }
        }

        // Log-space nearest-neighbor linear scaling from the closest measured bucket, blended
        // across up to 4 nearest neighbors for smooth interpolation without theoretical formulas.
        let mut scored: Vec<(f64, &BenchLatencyEntry)> = pool
            .into_iter()
            .map(|e| {
                let dq = (q.ln() - (e.query_tokens.max(1) as f64).ln()).abs();
                let ds = (s.ln() - (e.batch_seqs.max(1) as f64).ln()).abs();
                let dc = (c.ln() - (e.context_tokens.max(1) as f64).ln()).abs();
                let dist = (dq * dq * 2.0 + ds * ds + dc * dc * 0.5).sqrt();
                (dist, e)
            })
            .collect();
        scored.sort_by(|a, b| a.0.total_cmp(&b.0));

        let k = scored.len().min(4);
        let mut weight_sum = 0.0f64;
        let mut val_sum = 0.0f64;
        for &(dist, e) in &scored[..k] {
            let w = 1.0 / (dist + 0.05);
            // Adjust gently by token/context ratio when extrapolating outside measured bounds.
            let ratio_q = q / (e.query_tokens.max(1) as f64);
            let ratio_c = c / (e.context_tokens.max(1) as f64);
            let scaled = if is_single_token_step {
                let factor = (0.35
                    + 0.65 * (0.5 * (s / (e.batch_seqs.max(1) as f64)) + 0.5 * ratio_c))
                    .clamp(0.25, 8.0);
                e.p50_us * factor
            } else {
                let factor = (0.2 + 0.8 * ratio_q).clamp(0.2, 8.0);
                e.p50_us * factor
            };
            weight_sum += w;
            val_sum += w * scaled;
        }
        (val_sum / weight_sum.max(1e-9)).max(1.0)
    }

    /// Parses a [`BenchLatencyTable`] from JSON text.
    pub fn from_json_str(raw: &str, subject: &str) -> Result<Self, Diagnostic> {
        serde_json::from_str(raw).map_err(|err| {
            Diagnostic::verify(
                subject,
                "valid BenchLatencyTable JSON",
                err.to_string(),
                "failed to parse bench latency table JSON",
            )
        })
    }
}

/// Measured `VeriCache` tier transfer latency and bandwidth curves used by offline policy
/// simulation and `fetch-vs-recompute` gating.
#[must_use]
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VeriCacheCurve {
    /// Physical bytes per paged KV frame in the target model (used for real transfer timing even
    /// when pure-CPU simulation scales down frame byte width).
    pub real_page_bytes: usize,
    /// Fixed per-transfer dispatch latency for Host DRAM -> GPU H2D fetch (microseconds).
    pub dram_fetch_fixed_us: f64,
    /// Sustained Host DRAM -> GPU H2D bandwidth (GB/s).
    pub dram_fetch_gbps: f64,
    /// Fixed per-transfer dispatch latency for GPU -> Host DRAM publish/spill (microseconds).
    pub dram_publish_fixed_us: f64,
    /// Sustained GPU -> Host DRAM D2H bandwidth (GB/s).
    pub dram_publish_gbps: f64,
    /// Fixed per-transfer latency for Local NVMe -> Host DRAM -> GPU fetch (microseconds).
    pub nvme_fetch_fixed_us: f64,
    /// Sustained Local NVMe read bandwidth (GB/s).
    pub nvme_fetch_gbps: f64,
}

impl Default for VeriCacheCurve {
    fn default() -> Self {
        Self {
            real_page_bytes: 256 * 1024,
            dram_fetch_fixed_us: 18.0,
            dram_fetch_gbps: 42.0,
            dram_publish_fixed_us: 15.0,
            dram_publish_gbps: 38.0,
            nvme_fetch_fixed_us: 140.0,
            nvme_fetch_gbps: 5.5,
        }
    }
}

impl VeriCacheCurve {
    /// Estimates microseconds to hydrate `pages` from Host DRAM into GPU VRAM.
    #[must_use]
    pub fn estimate_dram_fetch_us(&self, pages: usize) -> f64 {
        if pages == 0 {
            return 0.0;
        }
        let bytes = (pages as f64) * (self.real_page_bytes as f64);
        let xfer_us = bytes / (self.dram_fetch_gbps.max(0.1) * 1000.0);
        self.dram_fetch_fixed_us + xfer_us
    }

    /// Estimates microseconds to publish/demote `pages` from GPU VRAM to Host DRAM.
    #[must_use]
    pub fn estimate_dram_publish_us(&self, pages: usize) -> f64 {
        if pages == 0 {
            return 0.0;
        }
        let bytes = (pages as f64) * (self.real_page_bytes as f64);
        let xfer_us = bytes / (self.dram_publish_gbps.max(0.1) * 1000.0);
        self.dram_publish_fixed_us + xfer_us
    }

    /// Estimates microseconds to hydrate `pages` from Local NVMe into GPU VRAM.
    #[must_use]
    pub fn estimate_nvme_fetch_us(&self, pages: usize) -> f64 {
        if pages == 0 {
            return 0.0;
        }
        let bytes = (pages as f64) * (self.real_page_bytes as f64);
        let xfer_us = bytes / (self.nvme_fetch_gbps.max(0.1) * 1000.0);
        self.nvme_fetch_fixed_us + xfer_us
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_prefix_events_synthesize_identical_leading_tokens_and_roundtrip_jsonl() {
        let e1 = AnonymizedRequestEvent {
            request_id: 1,
            arrival_us: 0,
            tenant_id: "t-a".to_owned(),
            prompt_tokens: 40,
            output_tokens: 16,
            shared_prefix_id: Some(77),
            shared_prefix_tokens: 24,
            turn_end_tokens: vec![24],
            abort_after_tokens: None,
        };
        let e2 = AnonymizedRequestEvent {
            request_id: 2,
            arrival_us: 500,
            tenant_id: "t-a".to_owned(),
            prompt_tokens: 36,
            output_tokens: 12,
            shared_prefix_id: Some(77),
            shared_prefix_tokens: 24,
            turn_end_tokens: vec![24],
            abort_after_tokens: Some(5),
        };
        let t1 = e1.synthesize_prompt_tokens(1024);
        let t2 = e2.synthesize_prompt_tokens(1024);
        assert_eq!(t1.len(), 40);
        assert_eq!(t2.len(), 36);
        assert_eq!(&t1[..24], &t2[..24]);
        assert_ne!(&t1[24..36], &t2[24..36]);

        let jsonl = format_request_trace_jsonl(&[e1.clone(), e2.clone()]).expect("format");
        let parsed = parse_request_trace_jsonl(&jsonl, "trace.jsonl").expect("parse");
        assert_eq!(parsed, vec![e1, e2]);
    }

    #[test]
    fn bench_latency_table_interpolates_exact_and_intermediate_shapes() {
        let table = BenchLatencyTable {
            target_sm: "sm_90a".to_owned(),
            profile_name: "reference".to_owned(),
            entries: vec![
                BenchLatencyEntry {
                    program: "forward".to_owned(),
                    is_single_token_step: true,
                    batch_seqs: 1,
                    query_tokens: 1,
                    context_tokens: 128,
                    p50_us: 120.0,
                },
                BenchLatencyEntry {
                    program: "forward".to_owned(),
                    is_single_token_step: true,
                    batch_seqs: 8,
                    query_tokens: 8,
                    context_tokens: 512,
                    p50_us: 260.0,
                },
                BenchLatencyEntry {
                    program: "forward".to_owned(),
                    is_single_token_step: false,
                    batch_seqs: 1,
                    query_tokens: 256,
                    context_tokens: 256,
                    p50_us: 1200.0,
                },
            ],
        };
        assert_eq!(table.estimate_step_us(true, 1, 1, 128), 120.0);
        let mid = table.estimate_step_us(true, 4, 4, 256);
        assert!(mid > 100.0 && mid < 350.0, "unexpected mid latency: {mid}");
        let big_prompt = table.estimate_step_us(false, 1, 512, 512);
        assert!(
            big_prompt > 1200.0,
            "larger chunk should cost more: {big_prompt}"
        );
    }
}
