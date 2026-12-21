//! Compact, zero-dependency `.logits` binary persistence for frozen [`LogitsBaseline`] files.
//!
//! Layout (inspired by safetensors):
//! - `[0..8]`                8-byte magic header `b"MKLOGIT1"`
//! - `[8..16]`               little-endian `u64` JSON header byte length
//! - `[16..16 + header_len]` UTF-8 JSON header containing `meta` and per-row lengths
//! - `[16 + header_len..]`   packed little-endian `u32`/`f32` row arrays (bit-exact `f32`)

use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};
use veriengine_step::{Diagnostic, sha256_hex};

use super::{LogitsBaseline, LogitsBaselineMeta, LogitsConversationRow};

const LOGITS_MAGIC: &[u8; 8] = b"MKLOGIT1";
const HEADER_PREFIX_BYTES: usize = 16;
const MAX_HEADER_BYTES: usize = 64 * 1024 * 1024;

#[derive(Debug, Serialize, Deserialize)]
struct LogitsFileHeader {
    meta: LogitsBaselineMeta,
    rows: Vec<LogitsRowIndex>,
}

#[derive(Debug, Serialize, Deserialize)]
struct LogitsRowIndex {
    source: String,
    prompt_len: usize,
    output_len: usize,
    has_noise: bool,
}

/// Computes the SHA-256 hex digest of the file at `path` and optionally verifies it against
/// `expected_sha256`.
pub fn verify_file_sha256(
    path: &Path,
    expected_sha256: Option<&str>,
) -> Result<String, Diagnostic> {
    let bytes = fs::read(path).map_err(|err| {
        Diagnostic::caller_api(
            path.display().to_string(),
            "readable baseline file",
            err.to_string(),
            "failed to read file for SHA-256 verification",
        )
    })?;
    let actual = sha256_hex(&bytes);
    if let Some(expected) = expected_sha256 {
        let exp_norm = expected.trim().to_ascii_lowercase();
        if actual != exp_norm {
            return Err(Diagnostic::verify(
                format!("{}.sha256", path.display()),
                exp_norm,
                actual,
                "baseline file SHA-256 digest mismatch",
            ));
        }
    }
    Ok(actual)
}

/// Serializes and writes a validated [`LogitsBaseline`] to `path` in `.logits` binary format,
/// returning the lowercase 64-hex SHA-256 digest of the written file.
pub fn write_logits_baseline(path: &Path, baseline: &LogitsBaseline) -> Result<String, Diagnostic> {
    baseline.validate()?;

    let top_k = baseline.meta.top_k.min(baseline.meta.vocab_size);
    let mut row_indices = Vec::with_capacity(baseline.rows.len());
    let mut payload_words = 0usize;
    for row in &baseline.rows {
        let out_len = row.output.len();
        let top_words = out_len.checked_mul(top_k).ok_or_else(|| {
            Diagnostic::verify(
                "logits.encode",
                "non-overflowing row element count",
                format!("{out_len} * {top_k}"),
                "baseline dimensions overflow usize",
            )
        })?;
        let row_words = row
            .prompt
            .len()
            .checked_add(out_len)
            .and_then(|v| v.checked_add(top_words))
            .and_then(|v| v.checked_add(top_words))
            .and_then(|v| v.checked_add(if row.noise.is_some() { out_len } else { 0 }))
            .ok_or_else(|| {
                Diagnostic::verify(
                    "logits.encode",
                    "non-overflowing payload size",
                    "usize overflow",
                    "baseline payload size overflow",
                )
            })?;
        payload_words = payload_words.checked_add(row_words).ok_or_else(|| {
            Diagnostic::verify(
                "logits.encode",
                "non-overflowing total payload size",
                "usize overflow",
                "baseline payload size overflow",
            )
        })?;
        row_indices.push(LogitsRowIndex {
            source: row.source.clone(),
            prompt_len: row.prompt.len(),
            output_len: out_len,
            has_noise: row.noise.is_some(),
        });
    }

    let header = LogitsFileHeader {
        meta: baseline.meta.clone(),
        rows: row_indices,
    };
    let header_bytes = serde_json::to_vec(&header).map_err(|err| {
        Diagnostic::verify(
            path.display().to_string(),
            "serializable .logits header JSON",
            err.to_string(),
            "failed to serialize .logits baseline header",
        )
    })?;
    let payload_bytes = payload_words.checked_mul(4).ok_or_else(|| {
        Diagnostic::verify(
            path.display().to_string(),
            "payload byte length within usize",
            "usize overflow",
            "baseline payload byte length overflow",
        )
    })?;

    let mut out = Vec::with_capacity(HEADER_PREFIX_BYTES + header_bytes.len() + payload_bytes);
    out.extend_from_slice(LOGITS_MAGIC);
    out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&header_bytes);

    for row in &baseline.rows {
        for &tok in &row.prompt {
            out.extend_from_slice(&tok.to_le_bytes());
        }
        for &tok in &row.output {
            out.extend_from_slice(&tok.to_le_bytes());
        }
        for step_ids in &row.top_ids {
            for &id in step_ids {
                out.extend_from_slice(&id.to_le_bytes());
            }
        }
        for step_lps in &row.top_logprobs {
            for &lp in step_lps {
                out.extend_from_slice(&lp.to_le_bytes());
            }
        }
        if let Some(ref noise) = row.noise {
            for &n in noise {
                out.extend_from_slice(&n.to_le_bytes());
            }
        }
    }

    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|err| {
            Diagnostic::caller_api(
                parent.display().to_string(),
                "creatable baseline output directory",
                err.to_string(),
                "failed to create parent directory for .logits baseline",
            )
        })?;
    }
    fs::write(path, &out).map_err(|err| {
        Diagnostic::caller_api(
            path.display().to_string(),
            "writable .logits baseline file",
            err.to_string(),
            "failed to write .logits baseline file",
        )
    })?;

    Ok(sha256_hex(&out))
}

/// Reads and fully validates a frozen `.logits` baseline from `path`, verifying its optional
/// pinned `expected_sha256` digest and returning `(baseline, actual_file_sha256)`.
pub fn read_logits_baseline(
    path: &Path,
    expected_sha256: Option<&str>,
) -> Result<(LogitsBaseline, String), Diagnostic> {
    let bytes = fs::read(path).map_err(|err| {
        Diagnostic::caller_api(
            path.display().to_string(),
            "readable .logits baseline file",
            err.to_string(),
            "failed to read .logits baseline file",
        )
    })?;
    let file_sha = sha256_hex(&bytes);
    if let Some(expected) = expected_sha256 {
        let exp_norm = expected.trim().to_ascii_lowercase();
        if file_sha != exp_norm {
            return Err(Diagnostic::verify(
                format!("{}.sha256", path.display()),
                exp_norm,
                file_sha,
                "baseline file SHA-256 digest mismatch",
            ));
        }
    }

    let subject = path.display().to_string();
    if bytes.len() < HEADER_PREFIX_BYTES {
        return Err(Diagnostic::verify(
            &subject,
            format!("at least {HEADER_PREFIX_BYTES} header prefix bytes"),
            bytes.len().to_string(),
            "truncated .logits baseline file",
        ));
    }
    if &bytes[0..8] != LOGITS_MAGIC {
        return Err(Diagnostic::verify(
            format!("{subject}.magic"),
            "MKLOGIT1",
            format!("{:?}", &bytes[0..8]),
            "invalid .logits file magic header",
        ));
    }
    let header_len_u64 = u64::from_le_bytes([
        bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15],
    ]);
    let header_len = usize::try_from(header_len_u64).map_err(|_| {
        Diagnostic::verify(
            format!("{subject}.header_len"),
            format!("<= {MAX_HEADER_BYTES}"),
            header_len_u64.to_string(),
            "invalid .logits header length",
        )
    })?;
    if header_len > MAX_HEADER_BYTES || bytes.len() - HEADER_PREFIX_BYTES < header_len {
        return Err(Diagnostic::verify(
            format!("{subject}.header_len"),
            format!(
                "<= {} bytes",
                (bytes.len() - HEADER_PREFIX_BYTES).min(MAX_HEADER_BYTES)
            ),
            header_len.to_string(),
            ".logits header length exceeds file bounds or safety limit",
        ));
    }

    let header_end = HEADER_PREFIX_BYTES + header_len;
    let header: LogitsFileHeader = serde_json::from_slice(&bytes[HEADER_PREFIX_BYTES..header_end])
        .map_err(|err| {
            Diagnostic::verify(
                format!("{subject}.header"),
                "valid UTF-8 JSON header",
                err.to_string(),
                "failed to parse .logits baseline header",
            )
        })?;

    let top_k = header.meta.top_k.min(header.meta.vocab_size);
    let mut expected_words = 0usize;
    for r in &header.rows {
        let top_words = r.output_len.checked_mul(top_k).ok_or_else(|| {
            Diagnostic::verify(
                &subject,
                "non-overflowing row dimensions",
                format!("output_len={}, top_k={top_k}", r.output_len),
                "corrupted .logits row dimensions",
            )
        })?;
        let row_words = r
            .prompt_len
            .checked_add(r.output_len)
            .and_then(|v| v.checked_add(top_words))
            .and_then(|v| v.checked_add(top_words))
            .and_then(|v| v.checked_add(if r.has_noise { r.output_len } else { 0 }))
            .ok_or_else(|| {
                Diagnostic::verify(
                    &subject,
                    "non-overflowing row payload length",
                    "usize overflow",
                    "corrupted .logits row dimensions",
                )
            })?;
        expected_words = expected_words.checked_add(row_words).ok_or_else(|| {
            Diagnostic::verify(
                &subject,
                "non-overflowing total payload length",
                "usize overflow",
                "corrupted .logits payload length",
            )
        })?;
    }
    let expected_payload_bytes = expected_words.checked_mul(4).ok_or_else(|| {
        Diagnostic::verify(
            &subject,
            "payload byte count within usize",
            "usize overflow",
            "corrupted .logits payload byte count",
        )
    })?;
    let payload = &bytes[header_end..];
    if payload.len() != expected_payload_bytes {
        return Err(Diagnostic::verify(
            format!("{subject}.payload"),
            format!("{expected_payload_bytes} bytes"),
            format!("{} bytes", payload.len()),
            ".logits binary payload length does not match header index",
        ));
    }

    let mut cursor = PayloadCursor {
        bytes: payload,
        pos: 0,
    };
    let mut rows = Vec::with_capacity(header.rows.len());
    for r in header.rows {
        let prompt = cursor.read_u32_vec(r.prompt_len);
        let output = cursor.read_u32_vec(r.output_len);
        let mut top_ids = Vec::with_capacity(r.output_len);
        for _ in 0..r.output_len {
            top_ids.push(cursor.read_u32_vec(top_k));
        }
        let mut top_logprobs = Vec::with_capacity(r.output_len);
        for _ in 0..r.output_len {
            top_logprobs.push(cursor.read_f32_vec(top_k));
        }
        let noise = if r.has_noise {
            Some(cursor.read_f32_vec(r.output_len))
        } else {
            None
        };
        rows.push(LogitsConversationRow {
            source: r.source,
            prompt,
            output,
            top_ids,
            top_logprobs,
            noise,
        });
    }

    let baseline = LogitsBaseline {
        meta: header.meta,
        rows,
    };
    baseline.validate()?;
    Ok((baseline, file_sha))
}

struct PayloadCursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl PayloadCursor<'_> {
    fn read_u32_vec(&mut self, len: usize) -> Vec<u32> {
        let byte_len = len * 4;
        let slice = &self.bytes[self.pos..self.pos + byte_len];
        self.pos += byte_len;
        slice
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| u32::from_le_bytes(c))
            .collect()
    }

    fn read_f32_vec(&mut self, len: usize) -> Vec<f32> {
        let byte_len = len * 4;
        let slice = &self.bytes[self.pos..self.pos + byte_len];
        self.pos += byte_len;
        slice
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect()
    }
}
