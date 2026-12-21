//! Pure-CPU static Profile manifest contract, inheritance resolution, and single-pass verification.
//!
//! `profiles/*.toml` files are purely declarative manifests anchoring a standalone model package
//! to its target GPU architecture, optional offline-materialized [`StepGraph`] JSON artifact,
//! immutable frozen `.logits` baseline digests (declared only on `reference` root profiles), and
//! verification gates (`batch_invariant`, `kl_budget`).

use std::collections::BTreeMap;
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::pass::apply_patch;
use crate::patch::OpPatch;
use veriengine_step::{
    Diagnostic, StepGraph, VerifiedStepGraph, VerifyErrors, graph_ir, is_valid_sha256,
    is_valid_target_sm, target_sms_compatible, verify,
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

/// Frozen `.logits` baseline reference resolved relative to its declaring `reference` profile.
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

    /// Applies `patch` onto `op_name` in this profile's verified graph, re-runs full static
    /// verification, and verifies that all resulting modules remain compatible with `self.target_sm`.
    pub fn apply_patch(
        &self,
        op_name: &str,
        patch: &OpPatch,
    ) -> Result<VerifiedStepGraph, VerifyErrors> {
        let spliced = apply_patch(self.verified_graph.graph(), op_name, patch)?;
        self.check_graph_target_sm(&spliced)?;
        Ok(spliced)
    }
}

/// Parses a raw TOML profile string with strict unknown-field and closed-tier-key rejection.
pub fn parse_profile_str(raw_toml: &str, subject: &str) -> Result<ProfileManifest, Diagnostic> {
    toml::from_str(raw_toml).map_err(|err| {
        Diagnostic::verify(
            subject,
            "valid VeriEngine profile TOML manifest",
            err.to_string(),
            "failed to parse profile TOML manifest",
        )
    })
}

/// Resolves `profile_path` and its inheritance chain against `expected_package_id` and
/// `default_graph`, collecting all static violations in a single pass.
///
/// Attribution rules:
/// - Missing or unreadable top-level `profile_path` produces a [`veriengine_step::ErrorCategory::CallerApi`]
///   diagnostic.
/// - Missing or unreadable `inherits` or `graph` paths referenced inside a manifest, syntax
///   errors, inheritance violations, package mismatches, baseline policy violations, graph
///   verification failures, semantic digest mismatches, and `target_sm` incompatibilities all
///   produce [`veriengine_step::ErrorCategory::Verify`] diagnostics.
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
                    "non-empty path to frozen .logits baseline file",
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
    for decl in &graph_ir(graph).modules {
        if !target_sms_compatible([profile_sm, decl.target_sm.as_str()]) {
            errors.push(Diagnostic::verify(
                format!("modules.{}.target_sm", decl.name),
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
mod tests;
