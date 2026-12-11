use super::*;
use crate::patch::{OpPatch, PatchProvenance, ProvenanceKind};
use crate::test_util::TestTempDir as TempDir;
use makos_step::{
    Access, DType, DimExpr, ErrorCategory, KernelArg, LaunchAction, LaunchSpec, ModuleDecl,
    ModuleId, ModuleKind, ParamIdx, StepBuilder,
};

fn sha(ch: char) -> String {
    std::iter::repeat_n(ch, 64).collect()
}

fn sample_graph(target_sm: &str, mod_sha_char: char) -> StepGraph {
    let mut g = StepBuilder::new();
    let n_tok = g.var("n_tok", 16);
    let in_ids = g.input("in_ids", DType::U32, [DimExpr::var(n_tok)]);
    let out_logits = g.output(
        "out_logits",
        DType::F32,
        [DimExpr::var(n_tok), DimExpr::Const(8)],
    );
    let m0 = g.module(
        "m0",
        sha(mod_sha_char),
        "m0.cubin",
        ModuleKind::Cubin,
        target_sm,
    );
    let step_op = g.op("step_op", |op| {
        let ids = op.buf("ids", DType::U32, Access::In);
        let out = op.buf("out", DType::F32, Access::Out);
        let cnt = op.dim("cnt");
        op.kernel_1d(
            m0,
            "step_run",
            cnt,
            32,
            vec![KernelArg::param(ids), KernelArg::param(out)],
        );
    });
    g.step_program("forward_step", true, |p| {
        p.call(step_op, |c| {
            c.buf(in_ids).buf(out_logits).dim(n_tok);
        });
    });
    g.build()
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

    let compact_res = resolve_profile(&opt_compact_path, "demo-model-pkg", &default_graph).unwrap();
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

    // 10. ResolvedProfile::apply_patch also rejects SM-incompatible patch modules.
    let ok_ref = resolve_profile(&ref_path, "demo-model-pkg", &default_graph).unwrap();
    let bad_patch = OpPatch {
        provenance: PatchProvenance {
            kind: ProvenanceKind::Authored,
            target_sm: "sm_100a".to_owned(),
            repro_cmd: "nvcc -arch=sm_100a -cubin bad.cu".to_owned(),
        },
        modules: vec![ModuleDecl {
            name: "m_bad".to_owned(),
            sha256: sha('9'),
            source: "m_bad.cubin".to_owned(),
            kind: ModuleKind::Cubin,
            target_sm: "sm_100a".to_owned(),
        }],
        locals: Vec::new(),
        launches: vec![LaunchSpec {
            when: None,
            action: LaunchAction::Kernel {
                module: ModuleId(0),
                entry: "step_run".to_owned(),
                grid: [
                    DimExpr::Param(ParamIdx(2)),
                    DimExpr::Const(1),
                    DimExpr::Const(1),
                ],
                block: [32, 1, 1],
                shared_mem: DimExpr::Const(0),
                cluster: None,
                pdl: false,
                args: vec![KernelArg::param(ParamIdx(0)), KernelArg::param(ParamIdx(1))],
            },
        }],
    };
    let err = ok_ref.apply_patch("step_op", &bad_patch).unwrap_err();
    assert!(
        err.diagnostics
            .iter()
            .any(|d| d.subject == "modules.m_bad.target_sm")
    );
}
