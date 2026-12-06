//! Pure-CPU static Profile manifest contract, inheritance resolution, and single-pass verification.
//!
//! `profiles/*.toml` files are purely declarative manifests anchoring a standalone model package
//! to its target GPU architecture, optional offline-materialized [`StepGraph`] JSON artifact,
//! immutable frozen baseline Parquet digests (declared only on `reference` root profiles), and
//! verification gates (`batch_invariant`, `kl_budget`).

use std::collections::BTreeMap;
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::candidate::{Candidate, splice_and_verify};
use crate::ir::{Diagnostic, StepGraph, VerifyErrors};
use crate::verify::{
    VerifiedStepGraph, is_valid_sha256, is_valid_target_sm, target_sms_compatible, verify,
};

/// Maximum permitted number of inheritance hops above a profile manifest.
pub const MAX_PROFILE_INHERITANCE_DEPTH: usize = 16;

/// Role of a static profile manifest inside a model package's profile tree.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProfileKind {
    /// Root anchor profile owning package identity, target SM, and frozen reference baselines.
    Reference,
    /// Candidate optimization profile inheriting directly or transitively from a `reference` root.
    Optimized,
    /// Strict bit-identical batch-invariant profile (monotonically enforces `batch_invariant = true`).
    BatchInvariant,
}

impl ProfileKind {
    /// Canonical lowercase snake_case representation used in TOML and CLI reports.
    pub const fn as_str(self) -> &'static str {
        match self {
            ProfileKind::Reference => "reference",
            ProfileKind::Optimized => "optimized",
            ProfileKind::BatchInvariant => "batch_invariant",
        }
    }
}

impl fmt::Display for ProfileKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Closed set of frozen verification baseline tiers aligned with built-in corpus tiers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BaselineTier {
    Smoke,
    Standard,
    Custom,
}

impl BaselineTier {
    /// Canonical lowercase tier identifier.
    pub const fn as_str(self) -> &'static str {
        match self {
            BaselineTier::Smoke => "smoke",
            BaselineTier::Standard => "standard",
            BaselineTier::Custom => "custom",
        }
    }

    /// Parses a baseline tier string (`"smoke"`, `"standard"`, or `"custom"`).
    pub fn parse(raw: &str) -> Result<Self, Diagnostic> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "smoke" => Ok(BaselineTier::Smoke),
            "standard" => Ok(BaselineTier::Standard),
            "custom" => Ok(BaselineTier::Custom),
            other => Err(Diagnostic::caller_api(
                "baseline.tier",
                "one of {smoke, standard, custom}",
                other,
                "unknown baseline tier",
            )),
        }
    }
}

impl fmt::Display for BaselineTier {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Raw `[profile]` header table parsed from a `profiles/*.toml` manifest.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProfileHeader {
    pub name: String,
    pub kind: ProfileKind,
    pub package: Option<String>,
    pub inherits: Option<String>,
    pub target_sm: Option<String>,
    pub graph: Option<String>,
    pub graph_digest: Option<String>,
}

/// Raw `[baselines.<tier>]` entry requiring both a path and a pinned lowercase 64-hex SHA-256.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BaselineSpec {
    pub path: String,
    pub sha256: String,
}

/// Raw `[gates]` verification policy overrides declared in a profile manifest.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProfileGates {
    pub batch_invariant: Option<bool>,
    pub kl_budget: Option<f64>,
}

/// Complete deserialized TOML profile manifest before inheritance resolution.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProfileManifest {
    pub profile: ProfileHeader,
    #[serde(default)]
    pub baselines: BTreeMap<BaselineTier, BaselineSpec>,
    #[serde(default)]
    pub gates: ProfileGates,
    #[serde(default)]
    pub metadata: BTreeMap<String, String>,
}

/// Provenance of the active [`VerifiedStepGraph`] selected by a resolved profile.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ResolvedGraphSource {
    /// Inherited the model package's default reference graph.
    PackageDefault,
    /// Loaded from an external serialized `StepGraph` JSON file.
    File(PathBuf),
}

/// Frozen baseline Parquet reference resolved relative to its declaring `reference` profile.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResolvedBaseline {
    pub path: PathBuf,
    pub sha256: String,
    pub declared_in: PathBuf,
}

/// Fully resolved, statically verified profile ready for pure-CPU or GPU CLI consumption.
#[derive(Clone, Debug)]
pub struct ResolvedProfile {
    pub name: String,
    pub kind: ProfileKind,
    pub package: String,
    pub target_sm: String,
    pub source_path: PathBuf,
    /// Canonical ancestor profile paths ordered from immediate parent up to the `reference` root.
    pub inheritance_chain: Vec<PathBuf>,
    pub graph_source: ResolvedGraphSource,
    pub verified_graph: VerifiedStepGraph,
    pub graph_digest: String,
    pub baselines: BTreeMap<BaselineTier, ResolvedBaseline>,
    pub batch_invariant: bool,
    pub kl_budget: Option<f64>,
    pub metadata: BTreeMap<String, String>,
}

impl ResolvedProfile {
    /// Verifies that every module declared in `verified` is binary-compatible with this profile's
    /// `target_sm`, collecting all incompatibilities in a single pass.
    pub fn check_graph_target_sm(&self, verified: &VerifiedStepGraph) -> Result<(), VerifyErrors> {
        let mut errors = VerifyErrors::new();
        check_modules_target_sm(&self.target_sm, verified.graph(), &mut errors);
        if errors.is_empty() {
            Ok(())
        } else {
            Err(errors)
        }
    }

    /// Splices `candidate` onto this profile's verified graph, re-runs full static verification,
    /// and verifies that all resulting modules remain compatible with this profile's `target_sm`.
    pub fn splice_candidate(
        &self,
        candidate: &Candidate,
    ) -> Result<VerifiedStepGraph, VerifyErrors> {
        let spliced = splice_and_verify(self.verified_graph.graph(), candidate)?;
        self.check_graph_target_sm(&spliced)?;
        Ok(spliced)
    }
}

/// Parses a raw TOML profile string with strict unknown-field and closed-tier-key rejection.
pub fn parse_profile_str(raw_toml: &str, subject: &str) -> Result<ProfileManifest, Diagnostic> {
    toml::from_str(raw_toml).map_err(|err| {
        Diagnostic::verify(
            subject,
            "valid makos profile TOML manifest",
            err.to_string(),
            "failed to parse profile TOML manifest",
        )
    })
}

/// Resolves `profile_path` and its inheritance chain against `expected_package_id` and
/// `default_graph`, collecting all static violations in a single pass.
///
/// Attribution rules:
/// - Missing or unreadable top-level `profile_path` produces an [`crate::ErrorCategory::CallerApi`]
///   diagnostic.
/// - Missing or unreadable `inherits` or `graph` paths referenced inside a manifest, syntax
///   errors, inheritance violations, package mismatches, baseline policy violations, graph
///   verification failures, semantic digest mismatches, and `target_sm` incompatibilities all
///   produce [`crate::ErrorCategory::Verify`] diagnostics.
pub fn resolve_profile(
    profile_path: &Path,
    expected_package_id: &str,
    default_graph: &StepGraph,
) -> Result<ResolvedProfile, VerifyErrors> {
    let mut errors = VerifyErrors::new();

    let leaf_canonical = match fs::canonicalize(profile_path) {
        Ok(path) => path,
        Err(err) => {
            errors.push(Diagnostic::caller_api(
                profile_path.display().to_string(),
                "existing readable profile TOML file",
                err.to_string(),
                "failed to resolve profile path",
            ));
            return Err(errors);
        }
    };

    let leaf_raw = match fs::read_to_string(&leaf_canonical) {
        Ok(raw) => raw,
        Err(err) => {
            errors.push(Diagnostic::caller_api(
                leaf_canonical.display().to_string(),
                "readable profile TOML file",
                err.to_string(),
                "failed to read profile TOML file",
            ));
            return Err(errors);
        }
    };

    let leaf_manifest = match parse_profile_str(&leaf_raw, &leaf_canonical.display().to_string()) {
        Ok(m) => m,
        Err(diag) => {
            errors.push(diag);
            return Err(errors);
        }
    };

    // Walk inheritance chain from leaf up toward the reference root.
    let mut loaded: Vec<(PathBuf, ProfileManifest)> = vec![(leaf_canonical.clone(), leaf_manifest)];
    let mut visited: Vec<PathBuf> = vec![leaf_canonical.clone()];
    let mut chain_walk_aborted = false;

    while let Some((current_path, current_manifest)) = loaded.last() {
        if current_manifest.profile.kind == ProfileKind::Reference {
            break;
        }
        let Some(ref raw_inherits) = current_manifest.profile.inherits else {
            break;
        };
        if raw_inherits.trim().is_empty() {
            break;
        }

        let current_hops = loaded.len().saturating_sub(1);
        if current_hops >= MAX_PROFILE_INHERITANCE_DEPTH {
            errors.push(Diagnostic::verify(
                format!("{}.profile.inherits", current_path.display()),
                format!("inheritance depth <= {MAX_PROFILE_INHERITANCE_DEPTH}"),
                format!("> {MAX_PROFILE_INHERITANCE_DEPTH}"),
                "profile inheritance chain exceeds maximum allowed depth",
            ));
            chain_walk_aborted = true;
            break;
        }

        let parent_raw = resolve_relative_to_file(current_path, raw_inherits);
        let parent_canonical = match fs::canonicalize(&parent_raw) {
            Ok(p) => p,
            Err(err) => {
                errors.push(Diagnostic::verify(
                    format!("{}.profile.inherits", current_path.display()),
                    format!("readable inherited profile at `{}`", parent_raw.display()),
                    err.to_string(),
                    "inherited profile file not found or unreadable",
                ));
                chain_walk_aborted = true;
                break;
            }
        };

        if let Some(cycle_start) = visited.iter().position(|p| p == &parent_canonical) {
            let mut cycle_parts: Vec<String> = visited[cycle_start..]
                .iter()
                .map(|p| p.display().to_string())
                .collect();
            cycle_parts.push(parent_canonical.display().to_string());
            errors.push(Diagnostic::verify(
                format!("{}.profile.inherits", current_path.display()),
                "acyclic profile inheritance chain",
                cycle_parts.join(" -> "),
                "detected cycle in profile inheritance chain",
            ));
            chain_walk_aborted = true;
            break;
        }

        let parent_toml = match fs::read_to_string(&parent_canonical) {
            Ok(raw) => raw,
            Err(err) => {
                errors.push(Diagnostic::verify(
                    format!("{}.profile.inherits", current_path.display()),
                    format!(
                        "readable inherited profile at `{}`",
                        parent_canonical.display()
                    ),
                    err.to_string(),
                    "failed to read inherited profile TOML file",
                ));
                chain_walk_aborted = true;
                break;
            }
        };

        let parent_manifest =
            match parse_profile_str(&parent_toml, &parent_canonical.display().to_string()) {
                Ok(m) => m,
                Err(diag) => {
                    errors.push(diag);
                    chain_walk_aborted = true;
                    break;
                }
            };

        visited.push(parent_canonical.clone());
        loaded.push((parent_canonical, parent_manifest));
    }

    // Validate every loaded layer (from root down to leaf) and merge inherited properties.
    let mut effective_package: Option<String> = None;
    let mut effective_target_sm: Option<String> = None;
    let mut effective_graph_source = ResolvedGraphSource::PackageDefault;
    let mut effective_graph_subject: Option<String> = None;
    let mut effective_graph_digest: Option<(String, String)> = None;
    let mut effective_baselines: BTreeMap<BaselineTier, ResolvedBaseline> = BTreeMap::new();
    let mut effective_batch_invariant = false;
    let mut effective_kl_budget: Option<f64> = None;
    let mut effective_metadata: BTreeMap<String, String> = BTreeMap::new();

    if !chain_walk_aborted
        && let Some((root_path, root_manifest)) = loaded.last()
        && root_manifest.profile.kind != ProfileKind::Reference
    {
        errors.push(Diagnostic::verify(
            format!("{}.profile.kind", root_path.display()),
            "root profile with kind = \"reference\"",
            root_manifest.profile.kind.as_str(),
            "profile inheritance chain must terminate at a `reference` root profile",
        ));
    }

    for (path, manifest) in loaded.iter().rev() {
        let prefix = path.display().to_string();
        let header = &manifest.profile;

        // 1. Per-layer local field validation.
        if header.name.trim().is_empty() {
            errors.push(Diagnostic::verify(
                format!("{prefix}.profile.name"),
                "non-empty profile name",
                format!("{:?}", header.name),
                "profile name must not be empty",
            ));
        }

        if let Some(ref pkg) = header.package
            && pkg.trim().is_empty()
        {
            errors.push(Diagnostic::verify(
                format!("{prefix}.profile.package"),
                "non-empty package identifier",
                format!("{pkg:?}"),
                "profile package identifier must not be empty",
            ));
        }

        let mut layer_sm_valid = false;
        if let Some(ref sm) = header.target_sm {
            if is_valid_target_sm(sm) {
                layer_sm_valid = true;
            } else {
                errors.push(Diagnostic::verify(
                    format!("{prefix}.profile.target_sm"),
                    "valid NVIDIA SM architecture tag (e.g. `sm_120`, `sm_120a`)",
                    sm,
                    "invalid profile target_sm tag",
                ));
            }
        }

        if let Some(ref raw_graph) = header.graph
            && raw_graph.trim().is_empty()
        {
            errors.push(Diagnostic::verify(
                format!("{prefix}.profile.graph"),
                "non-empty path to StepGraph JSON",
                format!("{raw_graph:?}"),
                "profile graph path must not be empty",
            ));
        }

        let mut layer_digest_valid = false;
        if let Some(ref digest) = header.graph_digest {
            if is_valid_sha256(digest) {
                layer_digest_valid = true;
            } else {
                errors.push(Diagnostic::verify(
                    format!("{prefix}.profile.graph_digest"),
                    "64 lowercase hex characters",
                    digest,
                    "profile graph_digest must be a lowercase 64-character SHA-256 hex digest",
                ));
            }
        }

        match header.kind {
            ProfileKind::Reference => {
                if header.inherits.is_some() {
                    errors.push(Diagnostic::verify(
                        format!("{prefix}.profile.inherits"),
                        "omitted on reference root profiles",
                        header.inherits.as_deref().unwrap_or(""),
                        "reference profile must not declare `inherits`",
                    ));
                }
                if header.package.is_none() {
                    errors.push(Diagnostic::verify(
                        format!("{prefix}.profile.package"),
                        "required package identifier matching ModelPackage::package_id()",
                        "missing",
                        "reference profile must declare `profile.package`",
                    ));
                }
                if header.target_sm.is_none() {
                    errors.push(Diagnostic::verify(
                        format!("{prefix}.profile.target_sm"),
                        "required target SM tag (e.g. `sm_120`)",
                        "missing",
                        "reference profile must declare `profile.target_sm`",
                    ));
                }
                if manifest.gates.kl_budget.is_some() {
                    errors.push(Diagnostic::verify(
                        format!("{prefix}.gates.kl_budget"),
                        "omitted on reference root profiles",
                        format!("{:?}", manifest.gates.kl_budget),
                        "reference profile must not declare `gates.kl_budget`",
                    ));
                }
            }
            ProfileKind::Optimized | ProfileKind::BatchInvariant => {
                match header.inherits.as_deref() {
                    None => errors.push(Diagnostic::verify(
                        format!("{prefix}.profile.inherits"),
                        "relative or absolute path to parent profile",
                        "missing",
                        "non-reference profile must declare `profile.inherits`",
                    )),
                    Some(raw) if raw.trim().is_empty() => errors.push(Diagnostic::verify(
                        format!("{prefix}.profile.inherits"),
                        "non-empty path to parent profile",
                        format!("{raw:?}"),
                        "profile `inherits` path must not be empty",
                    )),
                    Some(_) => {}
                }
                if !manifest.baselines.is_empty() {
                    let tiers: Vec<&str> = manifest.baselines.keys().map(|t| t.as_str()).collect();
                    errors.push(Diagnostic::verify(
                        format!("{prefix}.baselines"),
                        "no [baselines.*] declarations on non-reference profiles",
                        tiers.join(", "),
                        "only `reference` profiles may declare frozen `[baselines.*]` entries",
                    ));
                }
            }
        }

        for (tier, spec) in &manifest.baselines {
            let mut entry_valid = true;
            if spec.path.trim().is_empty() {
                entry_valid = false;
                errors.push(Diagnostic::verify(
                    format!("{prefix}.baselines.{tier}.path"),
                    "non-empty path to frozen baseline Parquet file",
                    format!("{:?}", spec.path),
                    "baseline path must not be empty",
                ));
            }
            if !is_valid_sha256(&spec.sha256) {
                entry_valid = false;
                errors.push(Diagnostic::verify(
                    format!("{prefix}.baselines.{tier}.sha256"),
                    "64 lowercase hex characters",
                    &spec.sha256,
                    "baseline sha256 must be a lowercase 64-character hex digest",
                ));
            }
            if header.kind == ProfileKind::Reference && entry_valid {
                effective_baselines.insert(
                    *tier,
                    ResolvedBaseline {
                        path: resolve_relative_to_file(path, &spec.path),
                        sha256: spec.sha256.clone(),
                        declared_in: path.clone(),
                    },
                );
            }
        }

        if let Some(kl) = manifest.gates.kl_budget
            && (!kl.is_finite() || kl <= 0.0)
        {
            errors.push(Diagnostic::verify(
                format!("{prefix}.gates.kl_budget"),
                "finite positive f64 (> 0.0)",
                kl.to_string(),
                "gates.kl_budget must be finite and strictly positive",
            ));
        }

        if header.kind == ProfileKind::BatchInvariant
            && manifest.gates.batch_invariant == Some(false)
        {
            errors.push(Diagnostic::verify(
                format!("{prefix}.gates.batch_invariant"),
                "omitted or true for kind = \"batch_invariant\"",
                "false",
                "batch_invariant profile cannot disable `gates.batch_invariant`",
            ));
        }

        // 2. Inheritance propagation and monotonicity checks.
        if let Some(ref pkg) = header.package
            && !pkg.trim().is_empty()
        {
            if let Some(ref inherited_pkg) = effective_package {
                if inherited_pkg != pkg {
                    errors.push(Diagnostic::verify(
                        format!("{prefix}.profile.package"),
                        inherited_pkg,
                        pkg,
                        "child profile package identifier conflicts with inherited package",
                    ));
                }
            } else {
                effective_package = Some(pkg.clone());
            }
        }

        if let Some(ref sm) = header.target_sm
            && layer_sm_valid
        {
            if let Some(ref parent_sm) = effective_target_sm
                && !target_sms_compatible([parent_sm.as_str(), sm.as_str()])
            {
                errors.push(Diagnostic::verify(
                    format!("{prefix}.profile.target_sm"),
                    format!("target_sm compatible with inherited `{parent_sm}`"),
                    sm,
                    "child profile target_sm is incompatible with inherited parent target_sm",
                ));
            }
            effective_target_sm = Some(sm.clone());
        }

        if let Some(ref raw_graph) = header.graph
            && !raw_graph.trim().is_empty()
        {
            effective_graph_source =
                ResolvedGraphSource::File(resolve_relative_to_file(path, raw_graph));
            effective_graph_subject = Some(format!("{prefix}.profile.graph"));
            // Replacing the active graph clears any digest inherited from a parent graph.
            effective_graph_digest = None;
        }
        if let Some(ref digest) = header.graph_digest
            && layer_digest_valid
        {
            effective_graph_digest =
                Some((digest.clone(), format!("{prefix}.profile.graph_digest")));
        }

        if effective_batch_invariant && manifest.gates.batch_invariant == Some(false) {
            errors.push(Diagnostic::verify(
                format!("{prefix}.gates.batch_invariant"),
                "true (inherited from ancestor profile)",
                "false",
                "child profile cannot disable inherited `gates.batch_invariant = true`",
            ));
        }
        if header.kind == ProfileKind::BatchInvariant
            || manifest.gates.batch_invariant == Some(true)
        {
            effective_batch_invariant = true;
        }

        if let Some(kl) = manifest.gates.kl_budget
            && kl.is_finite()
            && kl > 0.0
        {
            effective_kl_budget = Some(kl);
        }

        for (k, v) in &manifest.metadata {
            effective_metadata.insert(k.clone(), v.clone());
        }
    }

    // 3. Package identity binding check against active ModelPackage.
    if let Some(ref resolved_pkg) = effective_package
        && resolved_pkg != expected_package_id
    {
        errors.push(Diagnostic::verify(
            format!("{}.profile.package", leaf_canonical.display()),
            expected_package_id,
            resolved_pkg,
            "profile package identifier does not match active ModelPackage::package_id()",
        ));
    }

    // 4. Load active StepGraph, run full static verification, check semantic digest and module SM compatibility.
    let loaded_graph = match &effective_graph_source {
        ResolvedGraphSource::PackageDefault => Some(default_graph.clone()),
        ResolvedGraphSource::File(graph_path) => {
            let subject = effective_graph_subject
                .clone()
                .unwrap_or_else(|| graph_path.display().to_string());
            match fs::read_to_string(graph_path) {
                Ok(raw_json) => match serde_json::from_str::<StepGraph>(&raw_json) {
                    Ok(graph) => Some(graph),
                    Err(err) => {
                        errors.push(Diagnostic::verify(
                            subject,
                            format!("valid StepGraph JSON at `{}`", graph_path.display()),
                            err.to_string(),
                            "failed to deserialize StepGraph JSON referenced by profile",
                        ));
                        None
                    }
                },
                Err(err) => {
                    errors.push(Diagnostic::verify(
                        subject,
                        format!("readable StepGraph JSON file at `{}`", graph_path.display()),
                        err.to_string(),
                        "StepGraph JSON referenced by profile not found or unreadable",
                    ));
                    None
                }
            }
        }
    };

    let mut verified_opt: Option<VerifiedStepGraph> = None;
    let mut actual_digest_opt: Option<String> = None;

    if let Some(graph) = loaded_graph {
        match verify(graph) {
            Ok(verified) => {
                let actual_digest = verified.digest_hex();
                if let Some((ref expected_digest, ref digest_subject)) = effective_graph_digest
                    && actual_digest != *expected_digest
                {
                    errors.push(Diagnostic::verify(
                        digest_subject,
                        expected_digest,
                        &actual_digest,
                        "verified StepGraph semantic digest does not match profile.graph_digest",
                    ));
                }
                if let Some(ref sm) = effective_target_sm {
                    check_modules_target_sm(sm, verified.graph(), &mut errors);
                }
                actual_digest_opt = Some(actual_digest);
                verified_opt = Some(verified);
            }
            Err(step_errs) => {
                errors.diagnostics.extend(step_errs.diagnostics);
            }
        }
    }

    if !errors.is_empty() {
        return Err(errors);
    }

    let (Some((_, leaf)), Some(package), Some(target_sm), Some(verified_graph), Some(graph_digest)) = (
        loaded.first(),
        effective_package,
        effective_target_sm,
        verified_opt,
        actual_digest_opt,
    ) else {
        errors.push(Diagnostic::verify(
            leaf_canonical.display().to_string(),
            "complete resolved profile",
            "incomplete resolution state",
            "profile resolution failed to produce required fields",
        ));
        return Err(errors);
    };

    let inheritance_chain: Vec<PathBuf> = loaded.iter().skip(1).map(|(p, _)| p.clone()).collect();

    Ok(ResolvedProfile {
        name: leaf.profile.name.clone(),
        kind: leaf.profile.kind,
        package,
        target_sm,
        source_path: leaf_canonical,
        inheritance_chain,
        graph_source: effective_graph_source,
        verified_graph,
        graph_digest,
        baselines: effective_baselines,
        batch_invariant: effective_batch_invariant,
        kl_budget: effective_kl_budget,
        metadata: effective_metadata,
    })
}

fn check_modules_target_sm(profile_sm: &str, graph: &StepGraph, errors: &mut VerifyErrors) {
    for (mod_name, decl) in &graph.modules {
        if !target_sms_compatible([profile_sm, decl.target_sm.as_str()]) {
            errors.push(Diagnostic::verify(
                format!("modules.{mod_name}.target_sm"),
                format!("target_sm compatible with profile `{profile_sm}`"),
                &decl.target_sm,
                "module target_sm is incompatible with profile target_sm",
            ));
        }
    }
}

fn resolve_relative_to_file(manifest_path: &Path, raw_rel: &str) -> PathBuf {
    let candidate = Path::new(raw_rel);
    if candidate.is_absolute() {
        candidate.to_path_buf()
    } else {
        manifest_path
            .parent()
            .map_or_else(|| candidate.to_path_buf(), |dir| dir.join(candidate))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::*;
    use crate::builder::StepBuilder;
    use crate::candidate::{CandidateProvenance, CandidateTarget, ProvenanceKind};
    use crate::ir::{
        BatchRole, BufferDecl, BufferKind, CallArg, CallDecl, DType, ErrorCategory, InputRole,
        LaunchArg, LaunchDecl, LaunchTarget, ModuleDecl, ModuleKind, OpDecl, OpImpl, OpParam,
        OutputRole, ParamAccess, ParamKind, ProgramDecl, ProgramKind, ScalarExpr,
    };

    static TEST_DIR_COUNTER: AtomicU64 = AtomicU64::new(0);

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(label: &str) -> Self {
            let seq = TEST_DIR_COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "makos-step-profile-{label}-{}-{seq}",
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).unwrap();
            Self { path }
        }

        fn write(&self, rel: &str, content: &str) -> PathBuf {
            let full = self.path.join(rel);
            if let Some(parent) = full.parent() {
                fs::create_dir_all(parent).unwrap();
            }
            fs::write(&full, content).unwrap();
            full
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    fn sha(ch: char) -> String {
        std::iter::repeat_n(ch, 64).collect()
    }

    fn sample_graph(target_sm: &str, mod_sha_char: char) -> StepGraph {
        StepBuilder::new()
            .var("n_tok", 16)
            .buffer(
                "in_ids",
                BufferDecl {
                    kind: BufferKind::Input {
                        fill: Some(InputRole::TokenIds),
                    },
                    dtype: DType::U32,
                    size_bytes: ScalarExpr::mul_const(ScalarExpr::var("n_tok"), 4),
                    export: false,
                },
            )
            .buffer(
                "out_logits",
                BufferDecl {
                    kind: BufferKind::Output {
                        role: Some(OutputRole::Logits),
                    },
                    dtype: DType::F32,
                    size_bytes: ScalarExpr::mul_const(ScalarExpr::var("n_tok"), 32),
                    export: false,
                },
            )
            .module(
                "m0",
                ModuleDecl {
                    sha256: sha(mod_sha_char),
                    source: "m0.cubin".to_owned(),
                    kind: ModuleKind::Cubin,
                    target_sm: target_sm.to_owned(),
                },
            )
            .op(
                "step_op",
                OpDecl {
                    params: vec![
                        OpParam {
                            name: "ids".to_owned(),
                            kind: ParamKind::Buffer { dtype: DType::U32 },
                            access: ParamAccess::In,
                        },
                        OpParam {
                            name: "out".to_owned(),
                            kind: ParamKind::Buffer { dtype: DType::F32 },
                            access: ParamAccess::Out,
                        },
                    ],
                    implementation: OpImpl {
                        scratch: BTreeMap::new(),
                        launches: vec![LaunchDecl {
                            target: LaunchTarget::Kernel {
                                module: "m0".to_owned(),
                                entry: "step_run".to_owned(),
                            },
                            grid: [
                                ScalarExpr::var("n_tok"),
                                ScalarExpr::constant(1),
                                ScalarExpr::constant(1),
                            ],
                            block: [32, 1, 1],
                            shared_mem: ScalarExpr::constant(0),
                            cluster: None,
                            pdl: false,
                            when: None,
                            args: vec![
                                LaunchArg::Param {
                                    name: "ids".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                                LaunchArg::Param {
                                    name: "out".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                            ],
                        }],
                    },
                },
            )
            .program(
                "forward_step",
                ProgramDecl {
                    kind: ProgramKind::Step {
                        graph_capture: true,
                        batch_role: Some(BatchRole {
                            tokens_var: "n_tok".to_owned(),
                            seqs_var: None,
                        }),
                    },
                    calls: vec![CallDecl {
                        op: "step_op".to_owned(),
                        args: BTreeMap::from([
                            (
                                "ids".to_owned(),
                                CallArg::Buffer {
                                    name: "in_ids".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                            ),
                            (
                                "out".to_owned(),
                                CallArg::Buffer {
                                    name: "out_logits".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                            ),
                        ]),
                        lane: 0,
                        after: vec![],
                    }],
                },
            )
            .build()
    }

    #[test]
    fn resolves_reference_optimized_batch_invariant_and_cross_subdir_baselines() {
        let dir = TempDir::new("happy");
        let default_graph = sample_graph("sm_120", 'a');
        let verified_default = verify(default_graph.clone()).unwrap();
        let default_digest = verified_default.digest_hex();

        let alt_graph = sample_graph("sm_120a", 'b');
        let verified_alt = verify(alt_graph.clone()).unwrap();
        let alt_digest = verified_alt.digest_hex();
        assert_ne!(default_digest, alt_digest);

        // Pretty-printed JSON and compact JSON must share the exact semantic digest.
        let alt_pretty = serde_json::to_string_pretty(&alt_graph).unwrap();
        let alt_compact = serde_json::to_string(&alt_graph).unwrap();
        dir.write("graphs/opt_pretty.json", &alt_pretty);
        dir.write("graphs/opt_compact.json", &alt_compact);

        let smoke_sha = sha('1');
        let std_sha = sha('2');

        let ref_path = dir.write(
            "profiles/reference.toml",
            &format!(
                r#"
[profile]
name = "reference"
kind = "reference"
package = "demo-model-pkg"
target_sm = "sm_120"
graph_digest = "{default_digest}"

[baselines.smoke]
path = "../baselines/ref_smoke.parquet"
sha256 = "{smoke_sha}"

[baselines.standard]
path = "../baselines/ref_standard.parquet"
sha256 = "{std_sha}"

[metadata]
dtype = "bf16"
"#
            ),
        );

        let opt_path = dir.write(
            "profiles/sub/optimized.toml",
            &format!(
                r#"
[profile]
name = "optimized"
kind = "optimized"
inherits = "../reference.toml"
target_sm = "sm_120a"
graph = "../../graphs/opt_pretty.json"
graph_digest = "{alt_digest}"

[gates]
kl_budget = 0.002

[metadata]
dtype = "fp8"
variant = "fused"
"#
            ),
        );

        let opt_compact_path = dir.write(
            "profiles/sub/optimized_compact.toml",
            &format!(
                r#"
[profile]
name = "optimized_compact"
kind = "optimized"
inherits = "../reference.toml"
graph = "../../graphs/opt_compact.json"
graph_digest = "{alt_digest}"
"#
            ),
        );

        // Overriding graph without graph_digest clears parent's graph_digest instead of failing.
        let opt_no_digest_path = dir.write(
            "profiles/sub/optimized_no_digest.toml",
            r#"
[profile]
name = "optimized_no_digest"
kind = "optimized"
inherits = "../reference.toml"
graph = "../../graphs/opt_pretty.json"
"#,
        );

        let bi_path = dir.write(
            "profiles/batch_invariant.toml",
            r#"
[profile]
name = "batch_invariant"
kind = "batch_invariant"
inherits = "reference.toml"
"#,
        );

        let ref_res = resolve_profile(&ref_path, "demo-model-pkg", &default_graph).unwrap();
        assert_eq!(ref_res.kind, ProfileKind::Reference);
        assert_eq!(ref_res.inheritance_chain.len(), 0);
        assert_eq!(ref_res.graph_source, ResolvedGraphSource::PackageDefault);
        assert_eq!(ref_res.graph_digest, default_digest);
        assert!(!ref_res.batch_invariant);
        assert_eq!(ref_res.kl_budget, None);
        assert_eq!(ref_res.baselines.len(), 2);

        let opt_res = resolve_profile(&opt_path, "demo-model-pkg", &default_graph).unwrap();
        assert_eq!(opt_res.kind, ProfileKind::Optimized);
        assert_eq!(opt_res.target_sm, "sm_120a");
        assert_eq!(opt_res.inheritance_chain.len(), 1);
        assert_eq!(opt_res.graph_digest, alt_digest);
        assert_eq!(opt_res.kl_budget, Some(0.002));
        assert_eq!(
            opt_res.metadata.get("dtype").map(String::as_str),
            Some("fp8")
        );
        assert_eq!(
            opt_res.metadata.get("variant").map(String::as_str),
            Some("fused")
        );
        // Baseline path must resolve relative to declaring `profiles/reference.toml`, NOT `profiles/sub/`.
        let expected_smoke = fs::canonicalize(&ref_path)
            .unwrap()
            .parent()
            .unwrap()
            .join("../baselines/ref_smoke.parquet");
        assert_eq!(opt_res.baselines[&BaselineTier::Smoke].path, expected_smoke);
        assert_eq!(opt_res.baselines[&BaselineTier::Smoke].sha256, smoke_sha);

        let compact_res =
            resolve_profile(&opt_compact_path, "demo-model-pkg", &default_graph).unwrap();
        assert_eq!(compact_res.graph_digest, alt_digest);

        let no_digest_res =
            resolve_profile(&opt_no_digest_path, "demo-model-pkg", &default_graph).unwrap();
        assert_eq!(no_digest_res.graph_digest, alt_digest);

        let bi_res = resolve_profile(&bi_path, "demo-model-pkg", &default_graph).unwrap();
        assert_eq!(bi_res.kind, ProfileKind::BatchInvariant);
        assert!(bi_res.batch_invariant);
        assert_eq!(bi_res.graph_digest, default_digest);
    }

    #[test]
    fn rejects_missing_top_level_as_caller_api_and_missing_inherits_or_graph_as_verify() {
        let dir = TempDir::new("missing");
        let default_graph = sample_graph("sm_120", 'a');

        let missing_top = dir.path.join("does_not_exist.toml");
        let err = resolve_profile(&missing_top, "demo-model-pkg", &default_graph).unwrap_err();
        assert_eq!(err.diagnostics[0].category, ErrorCategory::CallerApi);

        let bad_inh = dir.write(
            "profiles/bad_inh.toml",
            r#"
[profile]
name = "opt"
kind = "optimized"
inherits = "missing_parent.toml"
"#,
        );
        let err = resolve_profile(&bad_inh, "demo-model-pkg", &default_graph).unwrap_err();
        assert!(
            err.diagnostics
                .iter()
                .all(|d| d.category == ErrorCategory::Verify)
        );

        let bad_graph = dir.write(
            "profiles/bad_graph.toml",
            r#"
[profile]
name = "ref"
kind = "reference"
package = "demo-model-pkg"
target_sm = "sm_120"
graph = "../graphs/missing.json"
"#,
        );
        let err = resolve_profile(&bad_graph, "demo-model-pkg", &default_graph).unwrap_err();
        assert!(
            err.diagnostics
                .iter()
                .all(|d| d.category == ErrorCategory::Verify)
        );
    }

    #[test]
    fn detects_inheritance_cycles_and_max_depth() {
        let dir = TempDir::new("cycles");
        let default_graph = sample_graph("sm_120", 'a');

        let a = dir.write(
            "a.toml",
            r#"
[profile]
name = "a"
kind = "optimized"
inherits = "b.toml"
"#,
        );
        dir.write(
            "b.toml",
            r#"
[profile]
name = "b"
kind = "optimized"
inherits = "a.toml"
"#,
        );
        let err = resolve_profile(&a, "demo-model-pkg", &default_graph).unwrap_err();
        assert!(
            err.diagnostics
                .iter()
                .any(|d| d.message.contains("cycle") && d.actual.contains(" -> "))
        );

        // Build chain of length MAX_PROFILE_INHERITANCE_DEPTH + 1 hops (exceeds limit).
        dir.write(
            "depth/p0.toml",
            r#"
[profile]
name = "p0"
kind = "reference"
package = "demo-model-pkg"
target_sm = "sm_120"
"#,
        );
        let mut last_ok = dir.path.join("depth/p0.toml");
        for i in 1..=MAX_PROFILE_INHERITANCE_DEPTH {
            last_ok = dir.write(
                &format!("depth/p{i}.toml"),
                &format!(
                    r#"
[profile]
name = "p{i}"
kind = "optimized"
inherits = "p{}.toml"
"#,
                    i - 1
                ),
            );
        }
        let ok = resolve_profile(&last_ok, "demo-model-pkg", &default_graph).unwrap();
        assert_eq!(ok.inheritance_chain.len(), MAX_PROFILE_INHERITANCE_DEPTH);

        let too_deep = dir.write(
            &format!("depth/p{}.toml", MAX_PROFILE_INHERITANCE_DEPTH + 1),
            &format!(
                r#"
[profile]
name = "too_deep"
kind = "optimized"
inherits = "p{MAX_PROFILE_INHERITANCE_DEPTH}.toml"
"#
            ),
        );
        let err = resolve_profile(&too_deep, "demo-model-pkg", &default_graph).unwrap_err();
        assert!(
            err.diagnostics
                .iter()
                .any(|d| d.message.contains("maximum allowed depth"))
        );
    }

    #[test]
    fn rejects_unknown_fields_unknown_tiers_and_unfrozen_baselines_at_parse_time() {
        assert!(
            parse_profile_str(
                r#"
[profile]
name = "opt"
kind = "optimized"
base = "reference"
"#,
                "legacy.toml",
            )
            .is_err()
        );

        assert!(
            parse_profile_str(
                &format!(
                    r#"
[profile]
name = "ref"
kind = "reference"
package = "demo-model-pkg"
target_sm = "sm_120"

[baselines.foo]
path = "a.parquet"
sha256 = "{}"
"#,
                    sha('a')
                ),
                "bad_tier.toml",
            )
            .is_err()
        );

        assert!(
            parse_profile_str(
                r#"
[profile]
name = "ref"
kind = "reference"
package = "demo-model-pkg"
target_sm = "sm_120"

[baselines.smoke]
path = "a.parquet"
"#,
                "unfrozen.toml",
            )
            .is_err()
        );
    }

    #[test]
    fn collects_multiple_violations_in_a_single_pass() {
        let dir = TempDir::new("single_pass");
        let default_graph = sample_graph("sm_100a", 'a');

        let bad_ref = dir.write(
            "bad_ref.toml",
            r#"
[profile]
name = "   "
kind = "reference"
inherits = "other.toml"
graph_digest = "not-a-sha"

[baselines.smoke]
path = ""
sha256 = "short"

[gates]
kl_budget = -0.5
"#,
        );

        let err = resolve_profile(&bad_ref, "demo-model-pkg", &default_graph).unwrap_err();
        // Expect multiple distinct diagnostics in one pass: empty name, missing package, missing target_sm,
        // reference+inherits, reference+kl_budget, non-positive kl_budget, invalid graph_digest,
        // empty baseline path, invalid baseline sha256.
        assert!(
            err.len() >= 8,
            "expected >= 8 diagnostics in single pass, got {}: {err}",
            err.len()
        );
    }

    #[test]
    fn enforces_reference_root_package_binding_baselines_gates_digest_and_sm_rules() {
        let dir = TempDir::new("rules");
        let default_graph = sample_graph("sm_120", 'a');
        let ref_path = dir.write(
            "reference.toml",
            r#"
[profile]
name = "reference"
kind = "reference"
package = "demo-model-pkg"
target_sm = "sm_120"
"#,
        );

        // 1. Orphan optimized without inherits fails (no reference root).
        let orphan = dir.write(
            "orphan.toml",
            r#"
[profile]
name = "orphan"
kind = "optimized"
"#,
        );
        let err = resolve_profile(&orphan, "demo-model-pkg", &default_graph).unwrap_err();
        assert!(err.len() >= 2);

        // 2. Wrong expected package_id fails.
        let err = resolve_profile(&ref_path, "other-model-pkg", &default_graph).unwrap_err();
        assert!(
            err.diagnostics
                .iter()
                .any(|d| d.subject.ends_with(".profile.package"))
        );

        // 3. Child package mismatch fails.
        let bad_pkg = dir.write(
            "bad_pkg.toml",
            r#"
[profile]
name = "bad_pkg"
kind = "optimized"
inherits = "reference.toml"
package = "wrong-pkg"
"#,
        );
        let err = resolve_profile(&bad_pkg, "demo-model-pkg", &default_graph).unwrap_err();
        assert!(
            err.diagnostics
                .iter()
                .any(|d| d.message.contains("conflicts with inherited package"))
        );

        // 4. Non-reference profile declaring baselines (even with kl_budget) fails.
        let child_bl = dir.write(
            "child_bl.toml",
            &format!(
                r#"
[profile]
name = "opt_fp8"
kind = "optimized"
inherits = "reference.toml"

[gates]
kl_budget = 0.002

[baselines.smoke]
path = "sneaky.parquet"
sha256 = "{}"
"#,
                sha('c')
            ),
        );
        let err = resolve_profile(&child_bl, "demo-model-pkg", &default_graph).unwrap_err();
        assert!(
            err.diagnostics
                .iter()
                .any(|d| d.subject.ends_with(".baselines"))
        );

        // 5. NaN / inf / zero kl_budget fails.
        for bad_kl in ["0.0", "-1.0", "nan", "inf"] {
            let p = dir.write(
                &format!("bad_kl_{bad_kl}.toml"),
                &format!(
                    r#"
[profile]
name = "opt"
kind = "optimized"
inherits = "reference.toml"

[gates]
kl_budget = {bad_kl}
"#
                ),
            );
            assert!(
                resolve_profile(&p, "demo-model-pkg", &default_graph).is_err(),
                "kl_budget={bad_kl} must fail"
            );
        }

        // 6. batch_invariant = false on kind=batch_invariant OR child of batch_invariant fails.
        let bi_false = dir.write(
            "bi_false.toml",
            r#"
[profile]
name = "bi"
kind = "batch_invariant"
inherits = "reference.toml"

[gates]
batch_invariant = false
"#,
        );
        assert!(resolve_profile(&bi_false, "demo-model-pkg", &default_graph).is_err());

        dir.write(
            "bi_parent.toml",
            r#"
[profile]
name = "bi_parent"
kind = "batch_invariant"
inherits = "reference.toml"
"#,
        );
        let bi_relax = dir.write(
            "bi_relax.toml",
            r#"
[profile]
name = "bi_relax"
kind = "optimized"
inherits = "bi_parent.toml"

[gates]
batch_invariant = false
"#,
        );
        let err = resolve_profile(&bi_relax, "demo-model-pkg", &default_graph).unwrap_err();
        assert!(
            err.diagnostics
                .iter()
                .any(|d| d.message.contains("cannot disable inherited"))
        );

        // 7. Semantic graph_digest mismatch fails.
        let bad_digest = dir.write(
            "bad_digest.toml",
            &format!(
                r#"
[profile]
name = "opt"
kind = "optimized"
inherits = "reference.toml"
graph_digest = "{}"
"#,
                sha('f')
            ),
        );
        let err = resolve_profile(&bad_digest, "demo-model-pkg", &default_graph).unwrap_err();
        assert!(
            err.diagnostics
                .iter()
                .any(|d| d.subject.ends_with(".profile.graph_digest"))
        );

        // 8. Incompatible child target_sm fails.
        let bad_child_sm = dir.write(
            "bad_child_sm.toml",
            r#"
[profile]
name = "opt"
kind = "optimized"
inherits = "reference.toml"
target_sm = "sm_90a"
"#,
        );
        let err = resolve_profile(&bad_child_sm, "demo-model-pkg", &default_graph).unwrap_err();
        assert!(
            err.diagnostics
                .iter()
                .any(|d| d.subject.ends_with(".profile.target_sm"))
        );

        // 9. Incompatible module target_sm inside graph (sm_100a on sm_120 profile) fails.
        let sm100a_graph = sample_graph("sm_100a", 'd');
        let err = resolve_profile(&ref_path, "demo-model-pkg", &sm100a_graph).unwrap_err();
        assert!(
            err.diagnostics
                .iter()
                .any(|d| d.subject == "modules.m0.target_sm")
        );

        // 10. ResolvedProfile::splice_candidate also rejects SM-incompatible candidate modules.
        let ok_ref = resolve_profile(&ref_path, "demo-model-pkg", &default_graph).unwrap();
        let bad_cand = Candidate {
            target: CandidateTarget::Op("step_op".to_owned()),
            provenance: CandidateProvenance {
                kind: ProvenanceKind::Authored,
                target_sm: "sm_100a".to_owned(),
                repro_cmd: "nvcc -arch=sm_100a -cubin bad.cu".to_owned(),
            },
            modules: BTreeMap::from([(
                "m_bad".to_owned(),
                ModuleDecl {
                    sha256: sha('9'),
                    source: "m_bad.cubin".to_owned(),
                    kind: ModuleKind::Cubin,
                    target_sm: "sm_100a".to_owned(),
                },
            )]),
            implementation: OpImpl {
                scratch: BTreeMap::new(),
                launches: vec![LaunchDecl {
                    target: LaunchTarget::Kernel {
                        module: "m_bad".to_owned(),
                        entry: "step_run".to_owned(),
                    },
                    grid: [
                        ScalarExpr::var("n_tok"),
                        ScalarExpr::constant(1),
                        ScalarExpr::constant(1),
                    ],
                    block: [32, 1, 1],
                    shared_mem: ScalarExpr::constant(0),
                    cluster: None,
                    pdl: false,
                    when: None,
                    args: vec![
                        LaunchArg::Param {
                            name: "ids".to_owned(),
                            byte_offset: ScalarExpr::constant(0),
                        },
                        LaunchArg::Param {
                            name: "out".to_owned(),
                            byte_offset: ScalarExpr::constant(0),
                        },
                    ],
                }],
            },
        };
        let err = ok_ref.splice_candidate(&bad_cand).unwrap_err();
        assert!(
            err.diagnostics
                .iter()
                .any(|d| d.subject == "modules.m_bad.target_sm")
        );
    }
}
