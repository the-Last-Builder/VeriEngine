//! Pure-CPU single-pass exhaustive validator for content-addressed `kernel_index/<family>.toml`
//! manifests.
//!
//! Enforces:
//! - Valid family provenance and 64-hex SHA-256 ABI capture evidence;
//! - Unique variant names and unique lowercase 64-hex SHA-256 digests;
//! - Valid NVIDIA SM architecture tags and non-zero launch block geometry;
//! - Every `[[pick]]` references an existing declared variant AND attaches a valid 64-hex
//!   `bench_report_sha256` (no unmeasured default picks);
//! - Optional on-disk `blobs/<sha256>` presence and digest verification.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};

use makos_step::{Diagnostic, VerifyErrors, parse_target_sm};

use crate::corpus::sha256_hex_bytes;

/// `[family]` provenance header inside `kernel_index/<family>.toml`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KernelIndexFamily {
    pub name: String,
    pub upstream: String,
    pub version: String,
    pub license: String,
    pub abi_evidence_sha256: String,
}

/// One `[[variant]]` kernel binary artifact inside `kernel_index/<family>.toml`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KernelVariantEntry {
    pub name: String,
    pub sha256: String,
    pub entry: String,
    pub target_sm: String,
    pub block: [u32; 3],
    #[serde(default)]
    pub shared_mem: u32,
    #[serde(default)]
    pub cluster: Option<[u32; 3]>,
    #[serde(default)]
    pub tags: BTreeMap<String, String>,
}

/// One `[[pick]]` shape selection entry inside `kernel_index/<family>.toml`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KernelPickEntry {
    pub op: String,
    pub shape: String,
    pub variant: String,
    pub bench_report_sha256: String,
}

/// Complete deserialized `kernel_index/<family>.toml` manifest.
#[must_use]
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KernelIndexManifest {
    pub family: KernelIndexFamily,
    #[serde(default, rename = "variant")]
    pub variants: Vec<KernelVariantEntry>,
    #[serde(default, rename = "pick")]
    pub picks: Vec<KernelPickEntry>,
}

/// Parses a `kernel_index/<family>.toml` string strictly.
pub fn parse_kernel_index_toml(
    raw: &str,
    subject: &str,
) -> Result<KernelIndexManifest, Diagnostic> {
    toml::from_str(raw).map_err(|err| {
        Diagnostic::verify(
            subject,
            "valid kernel_index TOML manifest",
            err.to_string(),
            "failed to parse kernel_index TOML",
        )
    })
}

/// Formats a [`KernelIndexManifest`] as canonical deterministic TOML.
pub fn format_kernel_index_toml(manifest: &KernelIndexManifest) -> Result<String, Diagnostic> {
    toml::to_string_pretty(manifest).map_err(|err| {
        Diagnostic::verify(
            "kernel_index",
            "serializable KernelIndexManifest",
            err.to_string(),
            "failed to serialize kernel_index TOML",
        )
    })
}

/// Runs single-pass exhaustive validation over `manifest`, optionally verifying on-disk blobs
/// under `blobs_root` (`<blobs_root>/<sha256>`).
pub fn validate_kernel_index(
    manifest: &KernelIndexManifest,
    subject: &str,
    blobs_root: Option<&Path>,
) -> Result<(), VerifyErrors> {
    let mut errors = VerifyErrors::new();

    if manifest.family.name.trim().is_empty() {
        errors.push(Diagnostic::verify(
            format!("{subject}.family.name"),
            "non-empty family name",
            "empty string",
            "kernel_index family.name must not be empty",
        ));
    }
    if manifest.family.upstream.trim().is_empty() {
        errors.push(Diagnostic::verify(
            format!("{subject}.family.upstream"),
            "non-empty upstream library identifier",
            "empty string",
            "kernel_index family.upstream must not be empty",
        ));
    }
    if manifest.family.version.trim().is_empty() {
        errors.push(Diagnostic::verify(
            format!("{subject}.family.version"),
            "non-empty upstream version",
            "empty string",
            "kernel_index family.version must not be empty",
        ));
    }
    if manifest.family.license.trim().is_empty() {
        errors.push(Diagnostic::verify(
            format!("{subject}.family.license"),
            "non-empty SPDX license identifier",
            "empty string",
            "kernel_index family.license must not be empty",
        ));
    }
    if !is_lowercase_sha256(&manifest.family.abi_evidence_sha256) {
        errors.push(Diagnostic::verify(
            format!("{subject}.family.abi_evidence_sha256"),
            "64 lowercase hex characters",
            &manifest.family.abi_evidence_sha256,
            "family.abi_evidence_sha256 must be a valid 64-char lowercase SHA-256 hex digest",
        ));
    }

    if manifest.variants.is_empty() {
        errors.push(Diagnostic::verify(
            format!("{subject}.variant"),
            "at least 1 declared variant",
            "0 variants",
            "kernel_index must declare at least one kernel variant",
        ));
    }

    let mut seen_names: BTreeSet<&str> = BTreeSet::new();
    let mut seen_shas: BTreeMap<&str, &str> = BTreeMap::new();

    for (idx, v) in manifest.variants.iter().enumerate() {
        let v_subj = format!("{subject}.variant[{idx}]");
        if v.name.trim().is_empty() {
            errors.push(Diagnostic::verify(
                format!("{v_subj}.name"),
                "non-empty unique variant name",
                "empty string",
                "variant name must not be empty",
            ));
        } else if !seen_names.insert(v.name.as_str()) {
            errors.push(Diagnostic::verify(
                format!("{v_subj}.name"),
                "unique variant name",
                &v.name,
                "duplicate variant name in kernel_index",
            ));
        }
        if v.entry.trim().is_empty() {
            errors.push(Diagnostic::verify(
                format!("{v_subj}.entry"),
                "non-empty CUDA kernel entry symbol",
                "empty string",
                "variant entry symbol must not be empty",
            ));
        }
        if !is_lowercase_sha256(&v.sha256) {
            errors.push(Diagnostic::verify(
                format!("{v_subj}.sha256"),
                "64 lowercase hex characters",
                &v.sha256,
                "variant sha256 must be a valid 64-char lowercase hex digest",
            ));
        } else if let Some(prev_name) = seen_shas.insert(v.sha256.as_str(), v.name.as_str()) {
            errors.push(Diagnostic::verify(
                format!("{v_subj}.sha256"),
                "unique content sha256 per variant",
                format!("{} (already used by `{prev_name}`)", v.sha256),
                "duplicate variant sha256 in kernel_index",
            ));
        } else if let Some(root) = blobs_root {
            let blob_path = root.join(&v.sha256);
            match fs::read(&blob_path) {
                Ok(bytes) => {
                    let actual = sha256_hex_bytes(&bytes);
                    if actual != v.sha256 {
                        errors.push(Diagnostic::kernel_artifact(
                            format!("{v_subj}.blob"),
                            &v.sha256,
                            actual,
                            format!("blob content SHA-256 mismatch at `{}`", blob_path.display()),
                        ));
                    }
                }
                Err(err) => {
                    errors.push(Diagnostic::kernel_artifact(
                        format!("{v_subj}.blob"),
                        format!("readable blob at `{}`", blob_path.display()),
                        err.to_string(),
                        "referenced kernel blob file missing or unreadable",
                    ));
                }
            }
        }

        if parse_target_sm(&v.target_sm).is_none() {
            errors.push(Diagnostic::verify(
                format!("{v_subj}.target_sm"),
                "valid NVIDIA SM architecture tag (e.g., sm_90a, sm_120)",
                &v.target_sm,
                "invalid variant target_sm tag",
            ));
        }
        let threads = u64::from(v.block[0])
            .saturating_mul(u64::from(v.block[1]))
            .saturating_mul(u64::from(v.block[2]));
        if v.block[0] == 0 || v.block[1] == 0 || v.block[2] == 0 || threads > 1024 {
            errors.push(Diagnostic::verify(
                format!("{v_subj}.block"),
                "positive dims with product <= 1024",
                format!("{:?} ({threads} threads)", v.block),
                "invalid CUDA block dimensions in variant",
            ));
        }
        if let Some(c) = v.cluster
            && (c[0] == 0
                || c[1] == 0
                || c[2] == 0
                || u64::from(c[0]) * u64::from(c[1]) * u64::from(c[2]) > 16)
        {
            errors.push(Diagnostic::verify(
                format!("{v_subj}.cluster"),
                "positive cluster dims with product <= 16",
                format!("{c:?}"),
                "invalid cluster dimensions in variant",
            ));
        }
    }

    let mut seen_picks: BTreeSet<(&str, &str)> = BTreeSet::new();
    for (idx, pick) in manifest.picks.iter().enumerate() {
        let p_subj = format!("{subject}.pick[{idx}]");
        if pick.op.trim().is_empty() {
            errors.push(Diagnostic::verify(
                format!("{p_subj}.op"),
                "non-empty op name",
                "empty string",
                "pick op name must not be empty",
            ));
        }
        if pick.shape.trim().is_empty() {
            errors.push(Diagnostic::verify(
                format!("{p_subj}.shape"),
                "non-empty shape selector",
                "empty string",
                "pick shape selector must not be empty",
            ));
        }
        if !seen_picks.insert((pick.op.as_str(), pick.shape.as_str())) {
            errors.push(Diagnostic::verify(
                format!("{p_subj}.shape"),
                "unique (op, shape) pick key",
                format!("({}, {})", pick.op, pick.shape),
                "duplicate (op, shape) pick entry in kernel_index",
            ));
        }
        if !seen_names.contains(pick.variant.as_str()) {
            errors.push(Diagnostic::verify(
                format!("{p_subj}.variant"),
                "declared variant name in this family",
                &pick.variant,
                "pick references an undeclared kernel variant",
            ));
        }
        if !is_lowercase_sha256(&pick.bench_report_sha256) {
            errors.push(Diagnostic::verify(
                format!("{p_subj}.bench_report_sha256"),
                "64 lowercase hex characters referencing a bench report",
                &pick.bench_report_sha256,
                "pick must attach a valid bench_report_sha256 (unmeasured picks are forbidden)",
            ));
        }
    }

    if errors.is_empty() {
        Ok(())
    } else {
        Err(errors)
    }
}

fn is_lowercase_sha256(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn valid_kernel_index_validates_roundtrips_and_verifies_blob() {
        let dir = crate::test_util::TestTempDir::new("kidx");
        let blob_bytes = b"synthetic-cubin-payload";
        let blob_sha = sha256_hex_bytes(blob_bytes);
        let blob_path = dir.join(&blob_sha);
        fs::write(&blob_path, blob_bytes).unwrap();

        let toml_text = format!(
            r#"
[family]
name = "elementwise_starter"
upstream = "internal"
version = "0.1.0"
license = "Apache-2.0"
abi_evidence_sha256 = "{ev}"

[[variant]]
name = "residual_vec4"
sha256 = "{blob_sha}"
entry = "residual_add_vec4"
target_sm = "sm_90a"
block = [128, 1, 1]
shared_mem = 0

[[pick]]
op = "residual_add"
shape = "tokens=1..=4096"
variant = "residual_vec4"
bench_report_sha256 = "{rep}"
"#,
            ev = "a".repeat(64),
            rep = "b".repeat(64),
        );

        let manifest = parse_kernel_index_toml(&toml_text, "starter.toml").expect("parse");
        validate_kernel_index(&manifest, "starter.toml", Some(&dir.path))
            .expect("valid manifest with matching blob");

        let rendered = format_kernel_index_toml(&manifest).expect("render");
        let reparsed = parse_kernel_index_toml(&rendered, "rendered.toml").expect("reparse");
        assert_eq!(reparsed, manifest);
    }

    #[test]
    fn invalid_kernel_index_collects_all_errors_in_single_pass() {
        let bad_toml = format!(
            r#"
[family]
name = ""
upstream = "test"
version = "1.0"
license = "MIT"
abi_evidence_sha256 = "short"

[[variant]]
name = "var_a"
sha256 = "{sha}"
entry = "k_a"
target_sm = "invalid_arch"
block = [0, 1, 1]

[[variant]]
name = "var_a"
sha256 = "{sha}"
entry = "k_b"
target_sm = "sm_90a"
block = [64, 1, 1]

[[pick]]
op = "rmsnorm"
shape = "all"
variant = "missing_var"
bench_report_sha256 = "not-a-sha"
"#,
            sha = "c".repeat(64),
        );
        let manifest = parse_kernel_index_toml(&bad_toml, "bad.toml").expect("parse");
        let errs =
            validate_kernel_index(&manifest, "bad.toml", None).expect_err("must reject errors");
        assert!(
            errs.len() >= 6,
            "expected all errors collected in one pass, got {}: {errs}",
            errs.len()
        );
    }
}
