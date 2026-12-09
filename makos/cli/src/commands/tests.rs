use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use makos_contract::{Capabilities, StepBatch, StepDispatch, StepInputs, WeightPlan};
use makos_pool::StateSpec;
use makos_step::{
    BatchRole, BufferDecl, BufferKind, CallArg, CallDecl, Candidate, CandidateProvenance,
    CandidateTarget, DType, ErrorCategory, InputRole, LaunchArg, LaunchDecl, LaunchTarget,
    ModuleDecl, ModuleKind, OpDecl, OpImpl, OpParam, OutputRole, ParamAccess, ParamKind,
    ProgramDecl, ProgramKind, ProvenanceKind, ScalarExpr, StateDecl, StateKind, StepBuilder,
    StepGraph, sha256_hex,
};
use makos_verify::{
    CorpusTier, LogitsBaseline, LogitsBaselineMeta, LogitsConversationRow, RecordSampling, Verdict,
    write_baseline_parquet,
};

use super::diff::resolve_diff_graphs;
use super::record::resolve_record_plan;
use super::resolve::{
    parse_u32_csv, parse_usize_csv, resolve_command_graph, resolve_diff_step_input,
};
use super::test::resolve_test_plan;
use super::*;

static CLI_TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(label: &str) -> Self {
        let seq = CLI_TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "makos-cli-cmd-{label}-{}-{seq}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).unwrap();
        Self { path }
    }

    fn write(&self, rel: &str, content: impl AsRef<[u8]>) -> PathBuf {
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

struct StubPackage {
    id: String,
    graph: StepGraph,
    specs: Vec<StateSpec>,
}

impl ModelPackage for StubPackage {
    fn package_id(&self) -> &str {
        &self.id
    }

    fn capabilities(&self) -> Capabilities {
        Capabilities {
            max_context_tokens: 64,
            supports_sampling: false,
            supports_logprobs: false,
            supports_logit_mask: false,
            tool_parser_hint: None,
            requires_turn_boundaries: false,
        }
    }

    fn state_specs(&self) -> Vec<StateSpec> {
        self.specs.clone()
    }

    fn weight_plan(&self) -> WeightPlan {
        WeightPlan::default()
    }

    fn build_reference_graphs(&self) -> BTreeMap<String, StepGraph> {
        BTreeMap::from([("reference".to_owned(), self.graph.clone())])
    }

    fn plan_step(&self, _batch: &StepBatch, _out: &mut StepInputs) -> StepDispatch {
        StepDispatch {
            graph_name: "reference".to_owned(),
            program_name: "forward_step".to_owned(),
        }
    }
}

fn build_stub_graph(mod_sha: String, target_sm: &str, state_bpt: u64) -> StepGraph {
    StepBuilder::new()
        .var("n_tok", 16)
        .var("n_seq", 4)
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
            "in_pt",
            BufferDecl {
                kind: BufferKind::Input {
                    fill: Some(InputRole::PageTable {
                        state: "kv".to_owned(),
                    }),
                },
                dtype: DType::U32,
                size_bytes: ScalarExpr::mul_const(ScalarExpr::var("n_seq"), 32),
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
        .state(
            "kv",
            StateDecl {
                kind: StateKind::Paged {
                    bytes_per_token: state_bpt,
                    tokens_per_page: 8,
                },
                export: false,
                shard: None,
            },
        )
        .module(
            "m0",
            ModuleDecl {
                sha256: mod_sha,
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
                        name: "pt".to_owned(),
                        kind: ParamKind::Buffer { dtype: DType::U32 },
                        access: ParamAccess::In,
                    },
                    OpParam {
                        name: "kv".to_owned(),
                        kind: ParamKind::State,
                        access: ParamAccess::InOut,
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
                                name: "pt".to_owned(),
                                byte_offset: ScalarExpr::constant(0),
                            },
                            LaunchArg::Param {
                                name: "kv".to_owned(),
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
                        seqs_var: Some("n_seq".to_owned()),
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
                            "pt".to_owned(),
                            CallArg::Buffer {
                                name: "in_pt".to_owned(),
                                byte_offset: ScalarExpr::constant(0),
                            },
                        ),
                        (
                            "kv".to_owned(),
                            CallArg::State {
                                name: "kv".to_owned(),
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

fn stub_pkg(mod_sha: String) -> StubPackage {
    StubPackage {
        id: "stub-model-pkg".to_owned(),
        graph: build_stub_graph(mod_sha, "sm_120", 128),
        specs: vec![StateSpec::Paged {
            name: "kv".to_owned(),
            bytes_per_token: 128,
            tokens_per_page: 8,
        }],
    }
}

fn write_sample_baseline(path: &Path) -> String {
    let baseline = LogitsBaseline {
        meta: LogitsBaselineMeta {
            manifest_sha256: std::iter::repeat_n('a', 64).collect(),
            corpus_tier: CorpusTier::Smoke,
            corpus_sha256: std::iter::repeat_n('b', 64).collect(),
            top_k: 2,
            vocab_size: 8,
            sampling: RecordSampling {
                temperature: 0.0,
                seed: 42,
                record_batch_size: 1,
                noise_batch_size: 1,
            },
        },
        rows: vec![LogitsConversationRow {
            source: "conv-0".to_owned(),
            prompt: vec![1, 2, 3],
            output: vec![4, 5],
            top_ids: vec![vec![4, 5], vec![5, 6]],
            top_logprobs: vec![vec![-0.1, -2.0], vec![-0.2, -1.9]],
            noise: Some(vec![0.0, 0.0]),
        }],
    };
    write_baseline_parquet(path, &baseline).unwrap()
}

fn build_candidate(mod_name: &str, mod_sha: String, target_sm: &str) -> Candidate {
    Candidate {
        target: CandidateTarget::Op("step_op".to_owned()),
        provenance: CandidateProvenance {
            kind: ProvenanceKind::Authored,
            target_sm: target_sm.to_owned(),
            repro_cmd: format!("nvcc -arch={target_sm} -cubin alt.cu"),
        },
        modules: BTreeMap::from([(
            mod_name.to_owned(),
            ModuleDecl {
                sha256: mod_sha,
                source: format!("{mod_name}.cubin"),
                kind: ModuleKind::Cubin,
                target_sm: target_sm.to_owned(),
            },
        )]),
        implementation: OpImpl {
            scratch: BTreeMap::new(),
            launches: vec![LaunchDecl {
                target: LaunchTarget::Kernel {
                    module: mod_name.to_owned(),
                    entry: "step_run_alt".to_owned(),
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
                        name: "pt".to_owned(),
                        byte_offset: ScalarExpr::constant(0),
                    },
                    LaunchArg::Param {
                        name: "kv".to_owned(),
                        byte_offset: ScalarExpr::constant(0),
                    },
                    LaunchArg::Param {
                        name: "out".to_owned(),
                        byte_offset: ScalarExpr::constant(0),
                    },
                ],
            }],
        },
    }
}

#[test]
fn parse_csv_and_cli_subcommands_work_deterministically() {
    assert_eq!(parse_u32_csv("1, 2, 3,4").unwrap(), vec![1, 2, 3, 4]);
    assert!(parse_u32_csv("  ").is_err());
    assert_eq!(parse_usize_csv("0, 14, 28").unwrap(), vec![0, 14, 28]);

    assert_eq!(
        <CliArgs as clap::CommandFactory>::command().get_name(),
        "makos"
    );
    assert_eq!(try_parse_cli_from(["makos", "--help"]).unwrap_err(), 0);
    assert_eq!(
        try_parse_cli_from(["makos", "--unknown-flag"]).unwrap_err(),
        2
    );

    let ver = try_parse_cli_from([
        "makos",
        "verify",
        "--profile",
        "profiles/optimized.toml",
        "--check-artifacts",
        "--check-baselines",
    ])
    .unwrap();
    match ver.command {
        CliCommand::Verify(v) => {
            assert_eq!(v.profile, Some(PathBuf::from("profiles/optimized.toml")));
            assert!(v.check_artifacts);
            assert!(v.check_baselines);
        }
        _ => panic!("expected Verify subcommand"),
    }

    let parsed = CliArgs::try_parse_from([
        "makos",
        "--json",
        "--eager",
        "test",
        "--baseline",
        "ref.parquet",
        "--batch-size",
        "2",
        "--batch-invariant",
    ])
    .unwrap();
    assert!(parsed.json);
    assert!(parsed.eager);
    match parsed.command {
        CliCommand::Test(t) => {
            assert_eq!(t.baseline, Some(PathBuf::from("ref.parquet")));
            assert_eq!(t.batch_size, 2);
            assert!(t.batch_invariant);
        }
        _ => panic!("expected Test subcommand"),
    }

    let rec = CliArgs::try_parse_from(["makos", "record", "--out", "out.parquet"]).unwrap();
    match rec.command {
        CliCommand::Record(r) => {
            assert_eq!(r.out, Some(PathBuf::from("out.parquet")));
            assert_eq!(r.batch_size, 4);
            assert_eq!(r.noise_batch_size, 1);
            assert_eq!(r.top_k, 20);
        }
        _ => panic!("expected Record subcommand"),
    }

    let empty_diff = DiffArgs {
        profile_a: None,
        graph_a: None,
        profile_b: None,
        graph_b: None,
        candidate: None,
        tier: None,
        program: None,
        prompt_tokens: None,
        baseline: None,
        source: None,
        step_index: 0,
        atol: 1e-4,
        rtol: 1e-3,
        export_dir: None,
    };
    assert!(resolve_diff_step_input(&empty_diff, None, None).is_err());

    let token_diff = DiffArgs {
        prompt_tokens: Some("10, 20, 30".to_owned()),
        ..empty_diff
    };
    assert_eq!(
        resolve_diff_step_input(&token_diff, None, None).unwrap(),
        (vec![10, 20, 30], Vec::new())
    );
}

#[test]
fn verify_checks_profiles_states_artifacts_baselines_and_conflicts() {
    let dir = TempDir::new("verify");
    let cubin_bytes = b"\x7fELFfake-cubin-bytes";
    let cubin_sha = sha256_hex(cubin_bytes);
    dir.write("artifacts/m0.cubin", cubin_bytes);

    let pkg = stub_pkg(cubin_sha.clone());
    let smoke_path = dir.path.join("baselines/smoke.parquet");
    let smoke_sha = write_sample_baseline(&smoke_path);

    let ref_path = dir.write(
        "profiles/reference.toml",
        format!(
            r#"
[profile]
name = "reference"
kind = "reference"
package = "stub-model-pkg"
target_sm = "sm_120"

[baselines.smoke]
path = "../baselines/smoke.parquet"
sha256 = "{smoke_sha}"
"#
        ),
    );
    let opt_path = dir.write(
        "profiles/optimized.toml",
        r#"
[profile]
name = "optimized"
kind = "optimized"
inherits = "reference.toml"
"#,
    );

    let artifact_roots = vec![dir.path.join("artifacts")];

    // 1. Full PASS with --check-artifacts and --check-baselines.
    let ok_rep = exec_verify(
        &pkg,
        "reference",
        &artifact_roots,
        &VerifyArgs {
            profile: Some(opt_path.clone()),
            graph: None,
            candidate: None,
            recipe: None,
            kernel_index: None,
            blobs_dir: None,
            check_artifacts: true,
            check_baselines: true,
        },
        Instant::now(),
    )
    .unwrap();
    assert_eq!(ok_rep.verdict, Verdict::Pass);
    assert!(
        ok_rep
            .facts
            .iter()
            .any(|f| f.section == "artifacts" && f.fields["checked"] == "true")
    );
    assert!(
        ok_rep
            .facts
            .iter()
            .any(|f| f.section == "baselines" && f.fields["checked"] == "true")
    );

    // 2. Missing cubin with --check-artifacts returns FAIL (exit 1) attributed to KernelArtifact.
    let missing_art_rep = exec_verify(
        &pkg,
        "reference",
        &[dir.path.join("empty_artifacts")],
        &VerifyArgs {
            profile: Some(opt_path.clone()),
            graph: None,
            candidate: None,
            recipe: None,
            kernel_index: None,
            blobs_dir: None,
            check_artifacts: true,
            check_baselines: false,
        },
        Instant::now(),
    )
    .unwrap();
    assert_eq!(missing_art_rep.verdict, Verdict::Fail);
    assert_eq!(missing_art_rep.verdict.exit_code(), 1);
    assert!(
        missing_art_rep
            .facts
            .iter()
            .any(|f| f.section == "error" && f.fields["category"] == "KernelArtifact")
    );

    // 3. Without --check-artifacts, missing cubin still returns PASS with checked=false.
    let unchecked_rep = exec_verify(
        &pkg,
        "reference",
        &[dir.path.join("empty_artifacts")],
        &VerifyArgs {
            profile: Some(opt_path.clone()),
            graph: None,
            candidate: None,
            recipe: None,
            kernel_index: None,
            blobs_dir: None,
            check_artifacts: false,
            check_baselines: false,
        },
        Instant::now(),
    )
    .unwrap();
    assert_eq!(unchecked_rep.verdict, Verdict::Pass);
    assert!(
        unchecked_rep
            .facts
            .iter()
            .any(|f| f.section == "artifacts" && f.fields["checked"] == "false")
    );

    // 4. External graph tampering StateDecl bytes_per_token fails StateSpec consistency check.
    let tampered_state_graph = build_stub_graph(cubin_sha.clone(), "sm_120", 256);
    let tampered_graph_path = dir.write(
        "graphs/bad_state.json",
        serde_json::to_string_pretty(&tampered_state_graph).unwrap(),
    );
    let state_fail = exec_verify(
        &pkg,
        "reference",
        &artifact_roots,
        &VerifyArgs {
            profile: None,
            graph: Some(tampered_graph_path),
            candidate: None,
            recipe: None,
            kernel_index: None,
            blobs_dir: None,
            check_artifacts: false,
            check_baselines: false,
        },
        Instant::now(),
    )
    .unwrap();
    assert_eq!(state_fail.verdict, Verdict::Fail);
    assert!(
        state_fail
            .facts
            .iter()
            .any(|f| f.section == "error" && f.fields["subject"] == "states.kv")
    );

    // 5. Tampered baseline Parquet fails --check-baselines with FAIL (exit 1).
    fs::write(&smoke_path, b"corrupted").unwrap();
    let bl_fail = exec_verify(
        &pkg,
        "reference",
        &artifact_roots,
        &VerifyArgs {
            profile: Some(ref_path.clone()),
            graph: None,
            candidate: None,
            recipe: None,
            kernel_index: None,
            blobs_dir: None,
            check_artifacts: false,
            check_baselines: true,
        },
        Instant::now(),
    )
    .unwrap();
    assert_eq!(bl_fail.verdict, Verdict::Fail);
    assert!(
        bl_fail
            .facts
            .iter()
            .any(|f| f.section == "error" && f.fields["subject"] == "baselines.smoke.sha256")
    );

    // 6. Conflict errors return Err (CallerApi -> INCONCLUSIVE exit 2).
    let err_both = exec_verify(
        &pkg,
        "reference",
        &artifact_roots,
        &VerifyArgs {
            profile: Some(ref_path),
            graph: Some(dir.path.join("any.json")),
            candidate: None,
            recipe: None,
            kernel_index: None,
            blobs_dir: None,
            check_artifacts: false,
            check_baselines: false,
        },
        Instant::now(),
    )
    .unwrap_err();
    assert_eq!(err_both.category, ErrorCategory::CallerApi);

    let err_bl_no_prof = exec_verify(
        &pkg,
        "reference",
        &artifact_roots,
        &VerifyArgs {
            profile: None,
            graph: None,
            candidate: None,
            recipe: None,
            kernel_index: None,
            blobs_dir: None,
            check_artifacts: false,
            check_baselines: true,
        },
        Instant::now(),
    )
    .unwrap_err();
    assert_eq!(err_bl_no_prof.category, ErrorCategory::CallerApi);
}

#[test]
fn profile_and_candidate_stacking_plus_record_test_diff_plans() {
    let dir = TempDir::new("plans");
    let mod_sha: String = std::iter::repeat_n('c', 64).collect();
    let pkg = stub_pkg(mod_sha.clone());

    let smoke_path = dir.path.join("baselines/smoke.parquet");
    let smoke_sha = write_sample_baseline(&smoke_path);

    let ref_unfrozen = dir.write(
        "profiles/ref_unfrozen.toml",
        r#"
[profile]
name = "reference"
kind = "reference"
package = "stub-model-pkg"
target_sm = "sm_120"
"#,
    );
    let ref_frozen = dir.write(
        "profiles/ref_frozen.toml",
        format!(
            r#"
[profile]
name = "reference"
kind = "reference"
package = "stub-model-pkg"
target_sm = "sm_120"

[baselines.smoke]
path = "../baselines/smoke.parquet"
sha256 = "{smoke_sha}"
"#
        ),
    );
    let opt_fp8 = dir.write(
        "profiles/opt_fp8.toml",
        r#"
[profile]
name = "opt_fp8"
kind = "optimized"
inherits = "ref_frozen.toml"

[gates]
kl_budget = 0.002
"#,
    );
    let bi_profile = dir.write(
        "profiles/bi.toml",
        r#"
[profile]
name = "bi"
kind = "batch_invariant"
inherits = "ref_frozen.toml"
"#,
    );

    let graph_file = dir.write(
        "graphs/base.json",
        serde_json::to_string_pretty(&pkg.graph).unwrap(),
    );
    let ok_cand = build_candidate("m_alt", std::iter::repeat_n('d', 64).collect(), "sm_120");
    let ok_cand_path = dir.write(
        "cands/ok.json",
        serde_json::to_string_pretty(&ok_cand).unwrap(),
    );
    let bad_sm_cand = build_candidate("m_bad", std::iter::repeat_n('e', 64).collect(), "sm_100a");
    let bad_sm_cand_path = dir.write(
        "cands/bad_sm.json",
        serde_json::to_string_pretty(&bad_sm_cand).unwrap(),
    );

    // --graph + --candidate and --profile + --candidate both work; bad SM candidate rejected on --profile.
    let (spliced_from_graph, _) = resolve_command_graph(
        &pkg,
        "reference",
        None,
        Some(&graph_file),
        Some(&ok_cand_path),
    )
    .unwrap();
    assert!(spliced_from_graph.graph().modules.contains_key("m_alt"));

    let (spliced_from_prof, _) =
        resolve_command_graph(&pkg, "reference", Some(&opt_fp8), None, Some(&ok_cand_path))
            .unwrap();
    assert!(spliced_from_prof.graph().modules.contains_key("m_alt"));

    assert!(
        resolve_command_graph(
            &pkg,
            "reference",
            Some(&opt_fp8),
            None,
            Some(&bad_sm_cand_path),
        )
        .is_err()
    );

    // Record plan: rejects non-reference, rejects already-frozen tier, requires --out, allows unfrozen reference.
    let base_rec = RecordArgs {
        corpus: "smoke".to_owned(),
        extra_corpus: vec![],
        out: Some(dir.path.join("out.parquet")),
        top_k: 20,
        batch_size: 4,
        noise_batch_size: 1,
        temperature: 0.0,
        seed: 42,
        max_tokens: None,
        profile: None,
        graph: None,
    };
    let err_non_ref = resolve_record_plan(
        &pkg,
        "reference",
        &RecordArgs {
            profile: Some(opt_fp8.clone()),
            ..base_rec.clone()
        },
    )
    .err()
    .unwrap();
    assert_eq!(err_non_ref.category, ErrorCategory::Verify);

    let err_frozen = resolve_record_plan(
        &pkg,
        "reference",
        &RecordArgs {
            profile: Some(ref_frozen.clone()),
            ..base_rec.clone()
        },
    )
    .err()
    .unwrap();
    assert_eq!(err_frozen.category, ErrorCategory::CallerApi);

    let err_missing_out = resolve_record_plan(
        &pkg,
        "reference",
        &RecordArgs {
            profile: Some(ref_unfrozen.clone()),
            out: None,
            ..base_rec.clone()
        },
    )
    .err()
    .unwrap();
    assert_eq!(err_missing_out.category, ErrorCategory::CallerApi);

    assert!(
        resolve_record_plan(
            &pkg,
            "reference",
            &RecordArgs {
                profile: Some(ref_unfrozen.clone()),
                ..base_rec
            },
        )
        .is_ok()
    );

    // Test plan: inherits baseline, sha256, kl_budget, batch_invariant; rejects conflicts & missing tier.
    let base_test = TestArgs {
        profile: None,
        tier: None,
        baseline: None,
        baseline_sha256: None,
        graph: None,
        candidate: None,
        batch_size: 4,
        kl: None,
        batch_invariant: false,
    };
    let tp_fp8 = resolve_test_plan(
        &pkg,
        "reference",
        &TestArgs {
            profile: Some(opt_fp8.clone()),
            ..base_test.clone()
        },
    )
    .unwrap();
    assert_eq!(tp_fp8.baseline_sha256.as_deref(), Some(smoke_sha.as_str()));
    assert_eq!(tp_fp8.effective_kl, Some(0.002));
    assert!(!tp_fp8.effective_batch_invariant);

    let tp_bi = resolve_test_plan(
        &pkg,
        "reference",
        &TestArgs {
            profile: Some(bi_profile.clone()),
            kl: Some(0.01),
            ..base_test.clone()
        },
    )
    .unwrap();
    assert!(tp_bi.effective_batch_invariant);
    assert_eq!(tp_bi.effective_kl, Some(0.01));

    // Missing standard tier fails.
    assert!(
        resolve_test_plan(
            &pkg,
            "reference",
            &TestArgs {
                profile: Some(opt_fp8.clone()),
                tier: Some("standard".to_owned()),
                ..base_test.clone()
            },
        )
        .is_err()
    );
    // --baseline + --tier fails.
    assert!(
        resolve_test_plan(
            &pkg,
            "reference",
            &TestArgs {
                baseline: Some(smoke_path.clone()),
                tier: Some("smoke".to_owned()),
                ..base_test.clone()
            },
        )
        .is_err()
    );
    // Conflicting --baseline-sha256 fails.
    assert!(
        resolve_test_plan(
            &pkg,
            "reference",
            &TestArgs {
                profile: Some(opt_fp8.clone()),
                baseline_sha256: Some(std::iter::repeat_n('0', 64).collect()),
                ..base_test.clone()
            },
        )
        .is_err()
    );
    // Missing both --baseline and --profile fails.
    assert!(resolve_test_plan(&pkg, "reference", &base_test).is_err());

    // Diff plan: 3-way B choice, profile_a + graph_a conflict, and profile baseline fallback.
    let base_diff = DiffArgs {
        profile_a: None,
        graph_a: None,
        profile_b: None,
        graph_b: None,
        candidate: None,
        tier: None,
        program: None,
        prompt_tokens: None,
        baseline: None,
        source: None,
        step_index: 1,
        atol: 1e-4,
        rtol: 1e-3,
        export_dir: None,
    };
    let (_, pa, _, pb) = resolve_diff_graphs(
        &pkg,
        "reference",
        &DiffArgs {
            profile_a: Some(ref_frozen.clone()),
            profile_b: Some(opt_fp8.clone()),
            ..base_diff.clone()
        },
    )
    .unwrap();
    let (prompt, prefix) = resolve_diff_step_input(&base_diff, pa.as_ref(), pb.as_ref()).unwrap();
    assert_eq!(prompt, vec![1, 2, 3]);
    assert_eq!(prefix, vec![4]);

    // Two B choices rejected.
    assert!(
        resolve_diff_graphs(
            &pkg,
            "reference",
            &DiffArgs {
                profile_b: Some(opt_fp8),
                candidate: Some(ok_cand_path),
                ..base_diff.clone()
            },
        )
        .is_err()
    );
    // Zero B choices rejected.
    assert!(resolve_diff_graphs(&pkg, "reference", &base_diff).is_err());
}

#[test]
fn workload_recipe_kernel_index_and_new_cli_subcommands_work_on_cpu() {
    let dir = TempDir::new("new_cmds");
    let mod_sha = sha256_hex(b"blob-bytes");
    let pkg = stub_pkg(mod_sha.clone());

    // 1. Parse all new subcommands cleanly.
    let wl_cli = try_parse_cli_from([
        "makos",
        "workload",
        "--trace",
        "step_trace.parquet",
        "--out",
        "workload.toml",
    ])
    .unwrap();
    assert!(is_weightless_command(&wl_cli.command));

    let bench_cli = try_parse_cli_from([
        "makos",
        "bench",
        "--workload",
        "workload.toml",
        "--candidate",
        "c1.json",
        "--candidate",
        "c2.json",
        "--export-table",
        "table.json",
    ])
    .unwrap();
    assert!(!is_weightless_command(&bench_cli.command));
    match bench_cli.command {
        CliCommand::Bench(b) => {
            assert_eq!(b.candidate.len(), 2);
            assert_eq!(b.export_table, Some(PathBuf::from("table.json")));
        }
        _ => panic!("expected Bench subcommand"),
    }

    let sb_cli = try_parse_cli_from([
        "makos",
        "sandbox",
        "--candidate",
        "c1.json",
        "--timeout-secs",
        "10",
    ])
    .unwrap();
    assert!(is_weightless_command(&sb_cli.command));

    // 2. End-to-end `makos workload` on CPU (StepTraceWriter -> workload.toml + fidelity PASS).
    let trace_path = dir.path.join("step_trace.parquet");
    let mut tw = makos_verify::StepTraceWriter::create(&trace_path).unwrap();
    for step in 0..8u64 {
        tw.record_step(step, "forward_step", &[1, 1], &[16, 16], 500)
            .unwrap();
    }
    tw.finish().unwrap();

    let wl_out = dir.path.join("workload.toml");
    let wl_rep = exec_workload(
        &WorkloadArgs {
            trace: trace_path,
            out: wl_out.clone(),
            max_fidelity_error: 0.05,
            allow_low_fidelity: false,
        },
        Instant::now(),
    )
    .unwrap();
    assert_eq!(wl_rep.verdict, Verdict::Pass);
    assert!(wl_out.exists());

    // 3. End-to-end `makos recipe` on CPU (`set_pdl` + swap_graph check + JSON out).
    let recipe_path = dir.write(
        "opt.toml",
        r#"
name = "enable_pdl"

[[transforms]]
kind = "set_pdl"
op = "step_op"
enable = true
"#,
    );
    let out_graph = dir.path.join("compiled.json");
    let rec_rep = exec_recipe(
        &pkg,
        "reference",
        &RecipeArgs {
            profile: None,
            graph: None,
            recipe: recipe_path.clone(),
            out: Some(out_graph.clone()),
        },
        Instant::now(),
    )
    .unwrap();
    assert_eq!(rec_rep.verdict, Verdict::Pass);
    assert!(out_graph.exists());

    // 4. `makos verify --recipe --kernel-index --blobs-dir` on CPU.
    let blob_dir = dir.path.join("blobs");
    fs::create_dir_all(&blob_dir).unwrap();
    fs::write(blob_dir.join(&mod_sha), b"blob-bytes").unwrap();
    let ki_path = dir.write(
        "kernel_index/demo.toml",
        format!(
            r#"
[family]
name = "demo"
upstream = "internal"
version = "0.1"
license = "Apache-2.0"
abi_evidence_sha256 = "{evi}"

[[variant]]
name = "v_main"
sha256 = "{mod_sha}"
entry = "step_run"
target_sm = "sm_120"
block = [32, 1, 1]

[[pick]]
op = "step_op"
shape = "tokens=1..=16"
variant = "v_main"
bench_report_sha256 = "{rep}"
"#,
            evi = "a".repeat(64),
            rep = "b".repeat(64),
        ),
    );
    let ver_rep = exec_verify(
        &pkg,
        "reference",
        &[],
        &VerifyArgs {
            profile: None,
            graph: None,
            candidate: None,
            recipe: Some(recipe_path),
            kernel_index: Some(ki_path),
            blobs_dir: Some(blob_dir),
            check_artifacts: false,
            check_baselines: false,
        },
        Instant::now(),
    )
    .unwrap();
    assert_eq!(ver_rep.verdict, Verdict::Pass);
    assert!(
        ver_rep
            .facts
            .iter()
            .any(|f| f.section == "kernel_index" && f.fields["blobs_checked"] == "true")
    );

    // 5. `--profile` (sm_120) + `--recipe` replacing the sole module with sm_100a must FAIL
    //    target_sm verification in both `makos recipe` and `makos verify`.
    let ref_prof_path = dir.write(
        "profiles/reference.toml",
        r#"
[profile]
name = "reference"
kind = "reference"
package = "stub-model-pkg"
target_sm = "sm_120"
"#,
    );
    let bad_sm_cand = build_candidate("m_sm100", std::iter::repeat_n('e', 64).collect(), "sm_100a");
    dir.write(
        "recipes/bad_sm_cand.json",
        serde_json::to_string_pretty(&bad_sm_cand).unwrap(),
    );
    let bad_sm_recipe = dir.write(
        "recipes/bad_sm.toml",
        r#"
name = "wrong_sm_replace"

[[transforms]]
kind = "replace_op"
op = "step_op"
candidate_path = "bad_sm_cand.json"
"#,
    );
    let bad_rec_rep = exec_recipe(
        &pkg,
        "reference",
        &RecipeArgs {
            profile: Some(ref_prof_path.clone()),
            graph: None,
            recipe: bad_sm_recipe.clone(),
            out: None,
        },
        Instant::now(),
    )
    .unwrap();
    assert_eq!(bad_rec_rep.verdict, Verdict::Fail);

    let bad_ver_rep = exec_verify(
        &pkg,
        "reference",
        &[],
        &VerifyArgs {
            profile: Some(ref_prof_path),
            graph: None,
            candidate: None,
            recipe: Some(bad_sm_recipe),
            kernel_index: None,
            blobs_dir: None,
            check_artifacts: false,
            check_baselines: false,
        },
        Instant::now(),
    )
    .unwrap();
    assert_eq!(bad_ver_rep.verdict, Verdict::Fail);
}
