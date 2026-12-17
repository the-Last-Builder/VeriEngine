//! Anonymized request-trace and step-trace JSONL formats, GPU-measured latency lookup tables,
//! and `VeriCache` media performance curves shared between online serving, benchmarking, and
//! pure-CPU policy replay.

use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use veriengine_pool::MediaSpan;
use veriengine_step::Diagnostic;

use crate::types::{RequestTraceSink, StepTraceSink};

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
    /// Optional anonymized multimodal content spans (SHA-256 digests only, zero raw media bytes).
    #[serde(default)]
    pub media_spans: Vec<MediaSpan>,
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

/// GPU-measured step latency lookup table exported by `veriengine bench` and consumed directly by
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

/// One scheduled execution step shape recorded for offline workload synthesis and fidelity checks.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StepTraceRow {
    pub step: u64,
    pub program: String,
    pub q_lens: Vec<u32>,
    pub seq_lens: Vec<u32>,
    pub step_us: u64,
}

/// Buffered JSONL writer recording per-step `(step, program, q_lens, seq_lens, step_us)` shapes
/// with minimal per-step CPU overhead.
pub struct StepTraceWriter {
    path: PathBuf,
    writer: Option<BufWriter<File>>,
    written_rows: u64,
}

impl StepTraceWriter {
    /// Creates a new step-trace JSONL file at `path` (creating parent directories if needed).
    pub fn create(path: impl Into<PathBuf>) -> Result<Self, Diagnostic> {
        let path = path.into();
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).map_err(|err| {
                Diagnostic::caller_api(
                    parent.display().to_string(),
                    "creatable trace directory",
                    err.to_string(),
                    "failed to create step trace output directory",
                )
            })?;
        }
        let file = File::create(&path).map_err(|err| {
            Diagnostic::caller_api(
                path.display().to_string(),
                "writable JSONL step trace file",
                err.to_string(),
                "failed to create step trace JSONL file",
            )
        })?;
        Ok(Self {
            path,
            writer: Some(BufWriter::new(file)),
            written_rows: 0,
        })
    }

    /// Creates `step_trace.jsonl` inside `dir`.
    pub fn create_in_dir(dir: &Path) -> Result<Self, Diagnostic> {
        Self::create(dir.join("step_trace.jsonl"))
    }

    /// Output JSONL file path.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Total rows written so far.
    pub fn total_rows(&self) -> u64 {
        self.written_rows
    }

    /// Appends one scheduled step shape as a JSONL line.
    pub fn record_step(
        &mut self,
        step: u64,
        program: &str,
        q_lens: &[u32],
        seq_lens: &[u32],
        step_us: u64,
    ) -> Result<(), Diagnostic> {
        let Some(ref mut w) = self.writer else {
            return Err(Diagnostic::caller_api(
                "StepTraceWriter::record_step",
                "open StepTraceWriter before finish()",
                "already finalized",
                "cannot record step rows after StepTraceWriter::finish()",
            ));
        };
        if q_lens.len() != seq_lens.len() {
            return Err(Diagnostic::caller_api(
                "StepTraceWriter::record_step",
                format!("q_lens.len() == seq_lens.len() ({})", seq_lens.len()),
                q_lens.len().to_string(),
                "step trace q_lens and seq_lens length mismatch",
            ));
        }
        let row = StepTraceRow {
            step,
            program: program.to_owned(),
            q_lens: q_lens.to_vec(),
            seq_lens: seq_lens.to_vec(),
            step_us,
        };
        let line = serde_json::to_string(&row).map_err(|err| {
            Diagnostic::verify(
                "step_trace.row",
                "serializable StepTraceRow",
                err.to_string(),
                "failed to serialize step trace row",
            )
        })?;
        writeln!(w, "{line}").map_err(|err| {
            Diagnostic::caller_api(
                self.path.display().to_string(),
                "writable step trace JSONL stream",
                err.to_string(),
                "failed to write step trace row",
            )
        })?;
        self.written_rows = self.written_rows.saturating_add(1);
        Ok(())
    }

    /// Flushes buffered lines to disk.
    pub fn flush(&mut self) -> Result<(), Diagnostic> {
        if let Some(ref mut w) = self.writer {
            w.flush().map_err(|err| {
                Diagnostic::caller_api(
                    self.path.display().to_string(),
                    "flushed step trace JSONL file",
                    err.to_string(),
                    "failed to flush step trace JSONL file",
                )
            })?;
        }
        Ok(())
    }

    /// Flushes remaining rows, closes the file, and returns total recorded rows.
    pub fn finish(mut self) -> Result<u64, Diagnostic> {
        self.finish_in_place()
    }

    fn finish_in_place(&mut self) -> Result<u64, Diagnostic> {
        if let Some(mut w) = self.writer.take() {
            w.flush().map_err(|err| {
                Diagnostic::caller_api(
                    self.path.display().to_string(),
                    "flushed step trace JSONL file",
                    err.to_string(),
                    "failed to finalize step trace JSONL file",
                )
            })?;
        }
        Ok(self.written_rows)
    }
}

impl StepTraceSink for StepTraceWriter {
    fn record_step(
        &mut self,
        step: u64,
        program: &str,
        q_lens: &[u32],
        seq_lens: &[u32],
        step_us: u64,
    ) -> Result<(), Diagnostic> {
        StepTraceWriter::record_step(self, step, program, q_lens, seq_lens, step_us)
    }

    fn finish(&mut self) -> Result<(), Diagnostic> {
        self.finish_in_place().map(|_| ())
    }
}

impl Drop for StepTraceWriter {
    fn drop(&mut self) {
        let _ = self.finish_in_place();
    }
}

/// Reads back all [`StepTraceRow`] records written to a JSONL step-trace file.
pub fn read_step_trace(path: &Path) -> Result<Vec<StepTraceRow>, Diagnostic> {
    let file = File::open(path).map_err(|err| {
        Diagnostic::caller_api(
            path.display().to_string(),
            "readable step_trace.jsonl file",
            err.to_string(),
            "failed to open step trace JSONL file",
        )
    })?;
    let reader = BufReader::new(file);
    let mut rows = Vec::new();
    for (idx, line_res) in reader.lines().enumerate() {
        let line = line_res.map_err(|err| {
            Diagnostic::caller_api(
                format!("{}:{}", path.display(), idx + 1),
                "valid UTF-8 JSONL line",
                err.to_string(),
                "failed to read step trace JSONL line",
            )
        })?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let row: StepTraceRow = serde_json::from_str(trimmed).map_err(|err| {
            Diagnostic::verify(
                format!("{}:{}", path.display(), idx + 1),
                "valid StepTraceRow JSON object",
                err.to_string(),
                "failed to parse step trace JSONL line",
            )
        })?;
        if row.q_lens.len() != row.seq_lens.len() {
            return Err(Diagnostic::verify(
                format!("{}:{}", path.display(), idx + 1),
                format!("q_lens.len() == seq_lens.len() ({})", row.seq_lens.len()),
                row.q_lens.len().to_string(),
                "step trace row q_lens and seq_lens length mismatch",
            ));
        }
        rows.push(row);
    }
    Ok(rows)
}

/// Buffered JSONL writer implementing [`RequestTraceSink`] for anonymized request traces.
pub struct AnonymizedRequestTraceWriter {
    path: PathBuf,
    writer: Option<BufWriter<File>>,
    written_rows: u64,
}

impl AnonymizedRequestTraceWriter {
    /// Creates an anonymized request-trace JSONL file at `path`.
    pub fn create(path: impl Into<PathBuf>) -> Result<Self, Diagnostic> {
        let path = path.into();
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).map_err(|err| {
                Diagnostic::caller_api(
                    parent.display().to_string(),
                    "creatable request trace directory",
                    err.to_string(),
                    "failed to create request trace output directory",
                )
            })?;
        }
        let file = File::create(&path).map_err(|err| {
            Diagnostic::caller_api(
                path.display().to_string(),
                "writable JSONL file",
                err.to_string(),
                "failed to create anonymized request trace file",
            )
        })?;
        Ok(Self {
            path,
            writer: Some(BufWriter::new(file)),
            written_rows: 0,
        })
    }

    /// Creates `request_trace.jsonl` inside `dir`.
    pub fn create_in_dir(dir: &Path) -> Result<Self, Diagnostic> {
        Self::create(dir.join("request_trace.jsonl"))
    }

    /// Output file path.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Total anonymized request rows written.
    pub fn total_rows(&self) -> u64 {
        self.written_rows
    }

    /// Appends one anonymized request event as a JSONL line.
    pub fn record_request(&mut self, event: &AnonymizedRequestEvent) -> Result<(), Diagnostic> {
        let Some(ref mut w) = self.writer else {
            return Err(Diagnostic::caller_api(
                "AnonymizedRequestTraceWriter::record_request",
                "open writer before finish()",
                "already finalized",
                "cannot record request events after finish()",
            ));
        };
        let line = serde_json::to_string(event).map_err(|err| {
            Diagnostic::verify(
                "request_trace.row",
                "serializable AnonymizedRequestEvent",
                err.to_string(),
                "failed to serialize request trace row",
            )
        })?;
        writeln!(w, "{line}").map_err(|err| {
            Diagnostic::caller_api(
                self.path.display().to_string(),
                "writable JSONL stream",
                err.to_string(),
                "failed to write request trace row",
            )
        })?;
        self.written_rows = self.written_rows.saturating_add(1);
        Ok(())
    }

    /// Flushes buffered lines to disk.
    pub fn flush(&mut self) -> Result<(), Diagnostic> {
        if let Some(ref mut w) = self.writer {
            w.flush().map_err(|err| {
                Diagnostic::caller_api(
                    self.path.display().to_string(),
                    "flushed request trace file",
                    err.to_string(),
                    "failed to flush anonymized request trace file",
                )
            })?;
        }
        Ok(())
    }

    /// Flushes remaining rows, closes the file, and returns total recorded rows.
    pub fn finish(mut self) -> Result<u64, Diagnostic> {
        self.finish_in_place()
    }

    fn finish_in_place(&mut self) -> Result<u64, Diagnostic> {
        if let Some(mut w) = self.writer.take() {
            w.flush().map_err(|err| {
                Diagnostic::caller_api(
                    self.path.display().to_string(),
                    "flushed request trace file",
                    err.to_string(),
                    "failed to flush anonymized request trace file",
                )
            })?;
        }
        Ok(self.written_rows)
    }
}

impl RequestTraceSink for AnonymizedRequestTraceWriter {
    fn record_request(&mut self, event: &AnonymizedRequestEvent) -> Result<(), Diagnostic> {
        AnonymizedRequestTraceWriter::record_request(self, event)
    }

    fn finish(&mut self) -> Result<(), Diagnostic> {
        self.finish_in_place().map(|_| ())
    }
}

impl Drop for AnonymizedRequestTraceWriter {
    fn drop(&mut self) {
        let _ = self.finish_in_place();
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
            media_spans: Vec::new(),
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
            media_spans: Vec::new(),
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
