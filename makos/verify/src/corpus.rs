//! Two-tier pinned-SHA-256 standard conversation corpora (`smoke` 16 / `standard` 96)
//! plus optional custom domain JSONL corpus appending.

use std::collections::BTreeSet;
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::error::VerifyError;

/// Embedded 16-conversation `smoke` standard corpus JSONL payload.
const SMOKE_JSONL: &str = include_str!("../data/smoke.jsonl");
/// Embedded 96-conversation `standard` standard corpus JSONL payload.
const STANDARD_JSONL: &str = include_str!("../data/standard.jsonl");

/// Pinned SHA-256 digest of the built-in 16-entry `smoke` corpus.
pub const SMOKE_CORPUS_SHA256: &str =
    "0dacb245844226ddaa029994b7ead5e0ffcd96b9d36203b92360908fe223eb37";
/// Pinned SHA-256 digest of the built-in 96-entry `standard` corpus.
pub const STANDARD_CORPUS_SHA256: &str =
    "f0b8f492b98a5baeeb6b440d16baf38048972fe5a1730d42fc578c9942b2b977";

/// Built-in corpus tier selector.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CorpusTier {
    Smoke,
    Standard,
    Custom,
}

impl CorpusTier {
    /// Canonical lowercase tier string stored in Parquet metadata.
    pub const fn as_str(self) -> &'static str {
        match self {
            CorpusTier::Smoke => "smoke",
            CorpusTier::Standard => "standard",
            CorpusTier::Custom => "custom",
        }
    }

    /// Parses a corpus tier string (`"smoke"`, `"standard"`, or `"custom"`).
    pub fn parse(raw: &str) -> Result<Self, VerifyError> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "smoke" => Ok(CorpusTier::Smoke),
            "standard" => Ok(CorpusTier::Standard),
            "custom" => Ok(CorpusTier::Custom),
            other => Err(VerifyError::caller_api(
                "corpus.tier",
                "one of {smoke, standard, custom}",
                other,
                "unknown corpus tier",
            )),
        }
    }
}

/// Role of one message in a model-agnostic structured conversation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ChatRole {
    System,
    User,
    Assistant,
    Tool,
}

impl ChatRole {
    /// Canonical lowercase role label.
    pub const fn as_str(self) -> &'static str {
        match self {
            ChatRole::System => "system",
            ChatRole::User => "user",
            ChatRole::Assistant => "assistant",
            ChatRole::Tool => "tool",
        }
    }
}

/// Single conversation message.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: ChatRole,
    pub content: String,
}

/// Single conversation item inside a verification corpus.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CorpusEntry {
    pub id: String,
    pub category: String,
    pub messages: Vec<ChatMessage>,
    pub max_output_tokens: usize,
}

/// Validated conversation corpus together with its deterministic SHA-256 content digest.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Corpus {
    pub tier: CorpusTier,
    pub sha256: String,
    pub entries: Vec<CorpusEntry>,
}

/// Computes lowercase 64-character hex SHA-256 over arbitrary bytes.
pub fn sha256_hex_bytes(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

/// Parses and validates JSONL conversation entries from `raw`.
pub fn parse_jsonl_entries(source_label: &str, raw: &str) -> Result<Vec<CorpusEntry>, VerifyError> {
    let mut entries = Vec::new();
    let mut seen_ids = BTreeSet::new();

    for (line_idx, line) in raw.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let item: CorpusEntry = serde_json::from_str(trimmed).map_err(|err| {
            VerifyError::verify(
                format!("{source_label}:{}", line_idx + 1),
                "valid CorpusEntry JSON object",
                err.to_string(),
                "failed to parse JSONL corpus line",
            )
        })?;
        if item.id.trim().is_empty() {
            return Err(VerifyError::verify(
                format!("{source_label}:{}.id", line_idx + 1),
                "non-empty entry id",
                "empty string",
                "corpus entry id must not be empty",
            ));
        }
        if !seen_ids.insert(item.id.clone()) {
            return Err(VerifyError::verify(
                format!("{source_label}:{}.id", line_idx + 1),
                "unique corpus entry id",
                item.id,
                "duplicate corpus entry id",
            ));
        }
        if item.messages.is_empty() {
            return Err(VerifyError::verify(
                format!("{source_label}:{}.messages", line_idx + 1),
                "at least 1 message",
                "0 messages",
                "corpus entry must contain at least one message",
            ));
        }
        if item.max_output_tokens == 0 {
            return Err(VerifyError::verify(
                format!("{source_label}:{}.max_output_tokens", line_idx + 1),
                "max_output_tokens >= 1",
                "0",
                "corpus entry max_output_tokens must be positive",
            ));
        }
        entries.push(item);
    }

    if entries.is_empty() {
        return Err(VerifyError::verify(
            source_label,
            "at least 1 corpus entry",
            "0 entries",
            "corpus contains no entries",
        ));
    }

    Ok(entries)
}

/// Loads one of the two built-in fixed-SHA-256 standard corpora (`Smoke` = 16, `Standard` = 96).
pub fn load_builtin_corpus(tier: CorpusTier) -> Result<Corpus, VerifyError> {
    let (label, raw, pinned_sha, expected_count) = match tier {
        CorpusTier::Smoke => ("builtin:smoke", SMOKE_JSONL, SMOKE_CORPUS_SHA256, 16usize),
        CorpusTier::Standard => (
            "builtin:standard",
            STANDARD_JSONL,
            STANDARD_CORPUS_SHA256,
            96usize,
        ),
        CorpusTier::Custom => {
            return Err(VerifyError::caller_api(
                "load_builtin_corpus",
                "CorpusTier::Smoke or CorpusTier::Standard",
                "CorpusTier::Custom",
                "custom corpora must be loaded via load_corpus_with_extra",
            ));
        }
    };

    let actual_sha = sha256_hex_bytes(raw.as_bytes());
    if actual_sha != pinned_sha {
        return Err(VerifyError::verify(
            format!("{label}.sha256"),
            pinned_sha,
            actual_sha,
            "built-in corpus digest does not match pinned SHA-256",
        ));
    }

    let entries = parse_jsonl_entries(label, raw)?;
    if entries.len() != expected_count {
        return Err(VerifyError::verify(
            format!("{label}.count"),
            expected_count.to_string(),
            entries.len().to_string(),
            "built-in corpus entry count mismatch",
        ));
    }

    Ok(Corpus {
        tier,
        sha256: actual_sha,
        entries,
    })
}

/// Loads a base built-in corpus (optional when `tier == Some(...)`) and appends zero or more
/// extra domain JSONL corpus files, computing a canonical combined SHA-256 digest.
pub fn load_corpus_with_extra(
    base_tier: Option<CorpusTier>,
    extra_paths: &[&Path],
) -> Result<Corpus, VerifyError> {
    if base_tier.is_none() && extra_paths.is_empty() {
        return Err(VerifyError::caller_api(
            "load_corpus_with_extra",
            "base tier or at least one extra corpus path",
            "neither provided",
            "must specify a built-in corpus tier or at least one custom corpus file",
        ));
    }

    if let Some(tier) = base_tier
        && extra_paths.is_empty()
    {
        return load_builtin_corpus(tier);
    }

    let mut combined_entries = Vec::new();
    let mut seen_ids = BTreeSet::new();
    let mut hasher = Sha256::new();
    hasher.update(b"makos.verify.corpus.combined\0");

    if let Some(tier) = base_tier {
        let base = load_builtin_corpus(tier)?;
        hasher.update(tier.as_str().as_bytes());
        hasher.update(b"\0");
        hasher.update(base.sha256.as_bytes());
        hasher.update(b"\0");
        for item in base.entries {
            seen_ids.insert(item.id.clone());
            combined_entries.push(item);
        }
    }

    for path in extra_paths {
        let raw = fs::read_to_string(path).map_err(|err| {
            VerifyError::caller_api(
                path.display().to_string(),
                "readable JSONL corpus file",
                err.to_string(),
                "failed to read extra corpus file",
            )
        })?;
        let file_sha = sha256_hex_bytes(raw.as_bytes());
        hasher.update(file_sha.as_bytes());
        hasher.update(b"\0");

        let parsed = parse_jsonl_entries(&path.display().to_string(), &raw)?;
        for item in parsed {
            if !seen_ids.insert(item.id.clone()) {
                return Err(VerifyError::verify(
                    format!("{}.id", path.display()),
                    "globally unique corpus entry id across base + extra files",
                    item.id,
                    "duplicate corpus entry id across combined corpora",
                ));
            }
            combined_entries.push(item);
        }
    }

    let digest: [u8; 32] = hasher.finalize().into();
    let mut sha256 = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut sha256, "{b:02x}");
    }

    Ok(Corpus {
        tier: base_tier.unwrap_or(CorpusTier::Custom),
        sha256,
        entries: combined_entries,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builtin_smoke_and_standard_corpora_match_pinned_sha256_and_counts() {
        let smoke = load_builtin_corpus(CorpusTier::Smoke).unwrap();
        assert_eq!(smoke.entries.len(), 16);
        assert_eq!(smoke.sha256, SMOKE_CORPUS_SHA256);

        let standard = load_builtin_corpus(CorpusTier::Standard).unwrap();
        assert_eq!(standard.entries.len(), 96);
        assert_eq!(standard.sha256, STANDARD_CORPUS_SHA256);

        // Standard corpus must include deep-context multi-turn conversations and tool dialogues.
        assert!(
            standard
                .entries
                .iter()
                .any(|e| e.category == "deep_context_multi_turn"
                    && e.messages.iter().map(|m| m.content.len()).sum::<usize>() > 4000)
        );
        assert!(
            standard
                .entries
                .iter()
                .any(|e| e.messages.iter().any(|m| m.role == ChatRole::Tool))
        );
    }

    #[test]
    fn extra_corpus_appends_deterministically_and_rejects_duplicate_ids() {
        let tmp = std::env::temp_dir().join(format!("makos-verify-corpus-{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();

        let extra_ok = tmp.join("extra.jsonl");
        fs::write(
            &extra_ok,
            "{\"id\":\"custom-01\",\"category\":\"domain\",\"messages\":[{\"role\":\"user\",\"content\":\"Hello\"}],\"max_output_tokens\":16}\n",
        )
        .unwrap();

        let combined_a =
            load_corpus_with_extra(Some(CorpusTier::Smoke), &[extra_ok.as_path()]).unwrap();
        let combined_b =
            load_corpus_with_extra(Some(CorpusTier::Smoke), &[extra_ok.as_path()]).unwrap();
        assert_eq!(combined_a.entries.len(), 17);
        assert_eq!(combined_a.sha256, combined_b.sha256);
        assert_ne!(combined_a.sha256, SMOKE_CORPUS_SHA256);

        let extra_dup = tmp.join("dup.jsonl");
        fs::write(
            &extra_dup,
            "{\"id\":\"smoke-01\",\"category\":\"dup\",\"messages\":[{\"role\":\"user\",\"content\":\"Dup\"}],\"max_output_tokens\":8}\n",
        )
        .unwrap();
        assert!(load_corpus_with_extra(Some(CorpusTier::Smoke), &[extra_dup.as_path()]).is_err());

        let _ = fs::remove_dir_all(&tmp);
    }
}
