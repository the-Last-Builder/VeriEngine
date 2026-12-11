use super::*;
use makos_opt::{OpPatch, PatchProvenance, ProvenanceKind};
use makos_step::{
    Access, DType, DimExpr, KernelArg, LaunchAction, LaunchSpec, ModuleDecl, ModuleId, ModuleKind,
    OpParam, ParamIdx, ParamKind, StepBuilder,
};

struct FakeBenchSide {
    base: VerifiedStepGraph,
    active_mod: String,
}

impl BenchSide for FakeBenchSide {
    fn target_sm(&self) -> String {
        "sm_90a".to_owned()
    }
    fn profile_name(&self) -> String {
        "fake_ref".to_owned()
    }
    fn base_graph(&self) -> &VerifiedStepGraph {
        &self.base
    }
    fn model_bounds(&self) -> (usize, usize, usize) {
        (8, 32, 64)
    }
    fn load_graph(&mut self, graph: &VerifiedStepGraph) -> Result<(), Diagnostic> {
        let g = graph.graph();
        let op0 = g.op(g.op_id("op0").unwrap()).unwrap();
        self.active_mod = match &op0.launches[0].action {
            LaunchAction::Kernel { module, .. } => g.module(*module).unwrap().name.clone(),
            _ => String::new(),
        };
        Ok(())
    }
    fn measure_workload(
        &mut self,
        buckets: &[WorkloadBucket],
    ) -> Result<Vec<BucketMeasurement>, Diagnostic> {
        let (scale, bad_logits) = match self.active_mod.as_str() {
            "fast_good" => (0.70, false),
            "fast_bad_math" => (0.40, true),
            "fast_bad_tail" => (0.60, false),
            _ => (1.0, false),
        };
        Ok(buckets
            .iter()
            .map(|b| {
                let base_us = 100.0 + (b.query_tokens as f64) * 5.0;
                let us = base_us * scale;
                BucketMeasurement {
                    bucket_id: b.id.clone(),
                    p50_us: us,
                    sample_us: vec![us],
                    actual_shape: None,
                    output_logits: if bad_logits {
                        vec![99.0, -50.0]
                    } else {
                        vec![1.0, 2.0]
                    },
                    cupti_events: Vec::new(),
                }
            })
            .collect())
    }
    fn measure_guard_shapes(
        &mut self,
        shapes: &[(usize, usize, usize)],
    ) -> Result<Vec<GuardMeasurement>, Diagnostic> {
        let tail_mult = if self.active_mod == "fast_bad_tail" {
            2.0
        } else if self.active_mod == "fast_good" {
            0.8
        } else {
            1.0
        };
        Ok(shapes
            .iter()
            .map(|&(s, q, c)| GuardMeasurement {
                batch_seqs: s,
                query_tokens: q,
                context_tokens: c,
                p50_us: (100.0 + q as f64 * 4.0) * if q >= 8 { tail_mult } else { 1.0 },
                output_logits: vec![1.0, 2.0],
            })
            .collect())
    }
}

fn make_cand(mod_name: &str, ch: char) -> OpCandidate {
    OpCandidate {
        op: "op0".to_owned(),
        patch: OpPatch {
            provenance: PatchProvenance {
                kind: ProvenanceKind::Authored,
                target_sm: "sm_90a".to_owned(),
                repro_cmd: "build".to_owned(),
            },
            modules: vec![ModuleDecl {
                name: mod_name.to_owned(),
                sha256: std::iter::repeat_n(ch, 64).collect(),
                source: format!("{mod_name}.cubin"),
                kind: ModuleKind::Cubin,
                target_sm: "sm_90a".to_owned(),
            }],
            locals: Vec::new(),
            launches: vec![LaunchSpec {
                action: LaunchAction::Kernel {
                    module: ModuleId(0),
                    entry: "k0".to_owned(),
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
                when: None,
            }],
        },
    }
}

fn build_single_op_base(max_tokens: u64) -> VerifiedStepGraph {
    let mut b = StepBuilder::new();
    let v_tok = b.var("tokens", max_tokens);
    let in_x = b.input("in_x", DType::F32, [DimExpr::from(v_tok), 16.into()]);
    let out_y = b.output("out_y", DType::F32, [DimExpr::from(v_tok), 16.into()]);
    let m = b.module(
        "base_m",
        "a".repeat(64),
        "base_m.cubin",
        ModuleKind::Cubin,
        "sm_90a",
    );
    let op0 = b.op("op0", |o| {
        let x = o.buf("x", DType::F32, Access::In);
        let y = o.buf("y", DType::F32, Access::Out);
        let n = o.dim("tokens");
        o.kernel_1d(
            m,
            "k0",
            n,
            32,
            vec![KernelArg::param(x), KernelArg::param(y)],
        );
    });
    b.step_program("main", true, |p| {
        p.call(op0, |c| {
            c.buf(in_x).buf(out_y).dim(v_tok);
        });
    });
    b.verify().expect("base graph")
}

#[test]
fn bench_suite_disqualifies_bad_math_rejects_tail_regression_and_confirms_winner() {
    let base = build_single_op_base(32);

    let mut side = FakeBenchSide {
        base,
        active_mod: "base_m".to_owned(),
    };
    let workload = WorkloadSpec::default_synthetic("main", 8, 32, 64);
    let cands = vec![
        ("bad_math".to_owned(), make_cand("fast_bad_math", 'b')),
        ("bad_tail".to_owned(), make_cand("fast_bad_tail", 'c')),
        ("good_fast".to_owned(), make_cand("fast_good", 'd')),
    ];

    let (report, confirmed) =
        run_bench_suite(&mut side, &workload, &cands, &BenchConfig::default())
            .expect("bench suite");

    assert_eq!(
        report.candidates[0].status,
        CandidateStatus::RejectedCorrectness
    );
    assert_eq!(report.candidates[1].status, CandidateStatus::RejectedGuard);
    assert_eq!(report.candidates[2].status, CandidateStatus::Accepted);
    assert!(report.guard.passed);
    assert!(report.confirmed_speedup_pct > 20.0);
    assert!(confirmed.graph().module_id("fast_good").is_some());
    assert_eq!(report.latency_table.entries.len(), workload.buckets.len());
}

#[test]
fn bench_suite_composes_when_tiled_graph_during_confirm_and_fails_on_guard_regression() {
    struct TiledFakeSide {
        base: VerifiedStepGraph,
        launches: Vec<(Option<(u64, u64)>, String)>,
    }

    impl TiledFakeSide {
        fn active_mod_for_tokens(&self, q: u64) -> &str {
            for (when, m) in &self.launches {
                match when {
                    Some((lo, hi)) if q >= *lo && q <= *hi => return m.as_str(),
                    None => return m.as_str(),
                    _ => {}
                }
            }
            "base_m"
        }

        fn cost_for(&self, q: usize) -> f64 {
            let m = self.active_mod_for_tokens(q as u64);
            let base_us = 100.0 + (q as f64) * 10.0;
            match m {
                "small_opt" => {
                    if q <= 4 {
                        base_us * 0.55
                    } else {
                        base_us * 1.15
                    }
                }
                "large_opt" => {
                    if q >= 8 {
                        base_us * 0.55
                    } else {
                        base_us * 1.15
                    }
                }
                "bad_tail" => {
                    if q <= 16 {
                        base_us * 0.70
                    } else {
                        base_us * 2.50
                    }
                }
                _ => base_us,
            }
        }
    }

    impl BenchSide for TiledFakeSide {
        fn target_sm(&self) -> String {
            "sm_90a".to_owned()
        }
        fn profile_name(&self) -> String {
            "tiled_ref".to_owned()
        }
        fn base_graph(&self) -> &VerifiedStepGraph {
            &self.base
        }
        fn model_bounds(&self) -> (usize, usize, usize) {
            (8, 32, 64)
        }
        fn load_graph(&mut self, graph: &VerifiedStepGraph) -> Result<(), Diagnostic> {
            let g = graph.graph();
            let op0 = g.op(g.op_id("op0").unwrap()).unwrap();
            self.launches = op0
                .launches
                .iter()
                .map(|l| {
                    let m = match &l.action {
                        LaunchAction::Kernel { module, .. } => {
                            g.module(*module).unwrap().name.clone()
                        }
                        _ => String::new(),
                    };
                    let w = l.when.as_ref().map(|r| (r.min, r.max));
                    (w, m)
                })
                .collect();
            Ok(())
        }
        fn measure_workload(
            &mut self,
            buckets: &[WorkloadBucket],
        ) -> Result<Vec<BucketMeasurement>, Diagnostic> {
            Ok(buckets
                .iter()
                .map(|b| {
                    let us = self.cost_for(b.query_tokens);
                    BucketMeasurement {
                        bucket_id: b.id.clone(),
                        p50_us: us,
                        sample_us: vec![us],
                        actual_shape: Some((b.batch_seqs, b.query_tokens, b.context_tokens)),
                        output_logits: vec![1.0, 2.0, 3.0],
                        cupti_events: Vec::new(),
                    }
                })
                .collect())
        }
        fn measure_guard_shapes(
            &mut self,
            shapes: &[(usize, usize, usize)],
        ) -> Result<Vec<GuardMeasurement>, Diagnostic> {
            Ok(shapes
                .iter()
                .map(|&(s, q, c)| GuardMeasurement {
                    batch_seqs: s,
                    query_tokens: q,
                    context_tokens: c,
                    p50_us: self.cost_for(q),
                    output_logits: vec![1.0, 2.0, 3.0],
                })
                .collect())
        }
    }

    let base = build_single_op_base(32);
    let workload = WorkloadSpec::default_synthetic("main", 8, 32, 64);

    let mut side = TiledFakeSide {
        base: base.clone(),
        launches: vec![(None, "base_m".to_owned())],
    };
    let cands = vec![
        ("small_opt".to_owned(), make_cand("small_opt", 'b')),
        ("large_opt".to_owned(), make_cand("large_opt", 'c')),
    ];
    let (report, confirmed) =
        run_bench_suite(&mut side, &workload, &cands, &BenchConfig::default())
            .expect("tiled bench suite");
    assert!(report.passed);
    assert_eq!(report.when_intervals.len(), 2);
    assert_eq!(report.when_intervals[0].target_op.as_deref(), Some("op0"));
    assert_eq!(report.when_intervals[0].winner, "small_opt");
    assert_eq!(report.when_intervals[1].winner, "large_opt");
    assert_eq!(report.candidates[0].status, CandidateStatus::Accepted);
    assert_eq!(report.candidates[1].status, CandidateStatus::Accepted);
    assert_eq!(
        confirmed
            .graph()
            .op(confirmed.graph().op_id("op0").unwrap())
            .unwrap()
            .launches
            .len(),
        2
    );
    assert!(report.confirmed_speedup_pct > 35.0);

    let small_wl = WorkloadSpec::default_synthetic("main", 4, 16, 64);
    let mut side_bad = TiledFakeSide {
        base,
        launches: vec![(None, "base_m".to_owned())],
    };
    let (bad_rep, _) = run_bench_suite(
        &mut side_bad,
        &small_wl,
        &[("bad_tail".to_owned(), make_cand("bad_tail", 'e'))],
        &BenchConfig::default(),
    )
    .expect("tail guard bench");
    assert_eq!(bad_rep.candidates[0].status, CandidateStatus::RejectedGuard);
    assert!(!bad_rep.passed);
    assert!(!bad_rep.guard.passed);
    assert!(bad_rep.guard.worst_regression_ratio >= 2.0);
    assert!(bad_rep.guard.failing_shape.is_some());
}

#[test]
fn bench_suite_with_graphs_evaluates_recipe_against_true_baseline_for_pass_and_fail_cases() {
    use makos_opt::{GraphPass, OptRecipe, compile_recipe};

    #[derive(Clone, Copy)]
    enum RecipeBehavior {
        FastGood,
        BadMath,
        BadTailRegression,
        NeutralBadTailLogits,
    }

    struct RecipeFakeSide {
        base: VerifiedStepGraph,
        active_mod: String,
        active_pdl: bool,
        recipe_behavior: RecipeBehavior,
    }

    impl BenchSide for RecipeFakeSide {
        fn target_sm(&self) -> String {
            "sm_120".to_owned()
        }
        fn profile_name(&self) -> String {
            "reference".to_owned()
        }
        fn base_graph(&self) -> &VerifiedStepGraph {
            &self.base
        }
        fn model_bounds(&self) -> (usize, usize, usize) {
            (8, 32, 64)
        }
        fn load_graph(&mut self, graph: &VerifiedStepGraph) -> Result<(), Diagnostic> {
            let g = graph.graph();
            let launch = &g.op(g.op_id("op0").unwrap()).unwrap().launches[0];
            match &launch.action {
                LaunchAction::Kernel { module, pdl, .. } => {
                    self.active_pdl = *pdl;
                    self.active_mod = g.module(*module).unwrap().name.clone();
                }
                _ => {
                    self.active_pdl = false;
                    self.active_mod = String::new();
                }
            }
            Ok(())
        }
        fn measure_workload(
            &mut self,
            buckets: &[WorkloadBucket],
        ) -> Result<Vec<BucketMeasurement>, Diagnostic> {
            let (scale, bad_logits) = match (self.active_pdl, self.active_mod.as_str()) {
                (false, "base_m") => (1.0, false),
                (true, "base_m") => match self.recipe_behavior {
                    RecipeBehavior::FastGood => (0.75, false),
                    RecipeBehavior::BadMath => (0.70, true),
                    RecipeBehavior::BadTailRegression => (0.80, false),
                    RecipeBehavior::NeutralBadTailLogits => (1.0, false),
                },
                (true, "cand_faster") => (0.60, false),
                (true, "cand_slower_than_recipe") => (0.85, false),
                (_, "cand_faster") => (0.80, false),
                _ => (1.0, false),
            };
            Ok(buckets
                .iter()
                .map(|b| {
                    let base_us = 100.0 + (b.query_tokens as f64) * 5.0;
                    let us = base_us * scale;
                    let kernel_name = if self.active_pdl {
                        format!("{}_pdl", self.active_mod)
                    } else {
                        self.active_mod.clone()
                    };
                    BucketMeasurement {
                        bucket_id: b.id.clone(),
                        p50_us: us,
                        sample_us: vec![us],
                        actual_shape: Some((b.batch_seqs, b.query_tokens, b.context_tokens)),
                        output_logits: if bad_logits {
                            vec![42.0, -42.0]
                        } else {
                            vec![1.0, 2.0]
                        },
                        cupti_events: vec![ProfileKernelEvent {
                            program_name: Some("main".to_owned()),
                            call_idx: Some(0),
                            op_name: Some("op0".to_owned()),
                            lane: Some(0),
                            kernel_name,
                            start_ns: 1_000,
                            end_ns: 1_000 + (us * 1_000.0) as u64,
                        }],
                    }
                })
                .collect())
        }
        fn measure_guard_shapes(
            &mut self,
            shapes: &[(usize, usize, usize)],
        ) -> Result<Vec<GuardMeasurement>, Diagnostic> {
            Ok(shapes
                .iter()
                .map(|&(s, q, c)| {
                    let base_us = 100.0 + (q as f64) * 4.0;
                    let (mult, logits) = match (self.active_pdl, self.active_mod.as_str()) {
                        (false, "base_m") => (1.0, vec![1.0, 2.0]),
                        (true, "base_m") => match self.recipe_behavior {
                            RecipeBehavior::FastGood => (0.80, vec![1.0, 2.0]),
                            RecipeBehavior::BadMath => (0.80, vec![42.0, -42.0]),
                            RecipeBehavior::BadTailRegression => {
                                (if q >= 16 { 2.0 } else { 0.85 }, vec![1.0, 2.0])
                            }
                            RecipeBehavior::NeutralBadTailLogits => (
                                1.0,
                                if q >= 16 {
                                    vec![99.0, 2.0]
                                } else {
                                    vec![1.0, 2.0]
                                },
                            ),
                        },
                        (true, "cand_faster") => (0.70, vec![1.0, 2.0]),
                        _ => (1.0, vec![1.0, 2.0]),
                    };
                    GuardMeasurement {
                        batch_seqs: s,
                        query_tokens: q,
                        context_tokens: c,
                        p50_us: base_us * mult,
                        output_logits: logits,
                    }
                })
                .collect())
        }
    }

    let base = build_single_op_base(32);
    let pdl_recipe = OptRecipe {
        name: "enable_pdl".to_owned(),
        description: "Enable PDL on op0".to_owned(),
        passes: vec![GraphPass::SetPdl {
            op: Some("op0".to_owned()),
            launch_index: None,
            enable: true,
        }],
    };
    let compiled_recipe = compile_recipe(base.graph(), &pdl_recipe, None).expect("compile recipe");
    let workload = WorkloadSpec::default_synthetic("main", 8, 32, 64);

    let mut side_ok = RecipeFakeSide {
        base: base.clone(),
        active_mod: "base_m".to_owned(),
        active_pdl: false,
        recipe_behavior: RecipeBehavior::FastGood,
    };
    let (rep_ok, confirmed_ok) = run_bench_suite_with_graphs(
        &mut side_ok,
        &workload,
        &[("recipe:enable_pdl".to_owned(), compiled_recipe.clone())],
        &[],
        &BenchConfig::default(),
    )
    .expect("recipe pass bench");
    assert!(rep_ok.passed);
    assert_eq!(rep_ok.candidates[0].status, CandidateStatus::Accepted);
    assert!((rep_ok.confirmed_speedup_pct - 25.0).abs() < 1e-6);
    assert_eq!(confirmed_ok, compiled_recipe);
    assert!(rep_ok.guard.passed);
    assert!(
        rep_ok
            .profile_summary
            .op_hotspots
            .iter()
            .any(|h| h.op_name == "op0")
    );

    let mut side_bad_math = RecipeFakeSide {
        base: base.clone(),
        active_mod: "base_m".to_owned(),
        active_pdl: false,
        recipe_behavior: RecipeBehavior::BadMath,
    };
    let (rep_math, confirmed_math) = run_bench_suite_with_graphs(
        &mut side_bad_math,
        &workload,
        &[("recipe:enable_pdl".to_owned(), compiled_recipe.clone())],
        &[],
        &BenchConfig::default(),
    )
    .expect("recipe bad math bench");
    assert!(!rep_math.passed);
    assert_eq!(
        rep_math.candidates[0].status,
        CandidateStatus::RejectedCorrectness
    );
    assert_eq!(confirmed_math, base);

    let small_wl = WorkloadSpec::default_synthetic("main", 4, 8, 64);
    let mut side_bad_tail = RecipeFakeSide {
        base: base.clone(),
        active_mod: "base_m".to_owned(),
        active_pdl: false,
        recipe_behavior: RecipeBehavior::BadTailRegression,
    };
    let (rep_tail, confirmed_tail) = run_bench_suite_with_graphs(
        &mut side_bad_tail,
        &small_wl,
        &[("recipe:enable_pdl".to_owned(), compiled_recipe.clone())],
        &[],
        &BenchConfig::default(),
    )
    .expect("recipe bad tail bench");
    assert!(!rep_tail.passed);
    assert_eq!(
        rep_tail.candidates[0].status,
        CandidateStatus::RejectedGuard
    );
    assert_eq!(confirmed_tail, base);
    assert!(!rep_tail.guard.passed);

    let mut side_tail_logits = RecipeFakeSide {
        base: base.clone(),
        active_mod: "base_m".to_owned(),
        active_pdl: false,
        recipe_behavior: RecipeBehavior::NeutralBadTailLogits,
    };
    let (rep_tail_logits, confirmed_tail_logits) = run_bench_suite_with_graphs(
        &mut side_tail_logits,
        &small_wl,
        &[("recipe:enable_pdl".to_owned(), compiled_recipe.clone())],
        &[],
        &BenchConfig::default(),
    )
    .expect("recipe neutral bad tail logits bench");
    assert!(!rep_tail_logits.passed);
    assert_eq!(
        rep_tail_logits.candidates[0].status,
        CandidateStatus::RejectedGuard
    );
    assert_eq!(confirmed_tail_logits, base);

    let mut side_comp = RecipeFakeSide {
        base,
        active_mod: "base_m".to_owned(),
        active_pdl: false,
        recipe_behavior: RecipeBehavior::FastGood,
    };
    let mut fast_pdl_cand = make_cand("cand_faster", 'f');
    if let LaunchAction::Kernel { ref mut pdl, .. } = fast_pdl_cand.patch.launches[0].action {
        *pdl = true;
    }
    let mut slower_pdl_cand = make_cand("cand_slower_than_recipe", '1');
    if let LaunchAction::Kernel { ref mut pdl, .. } = slower_pdl_cand.patch.launches[0].action {
        *pdl = true;
    }

    let (rep_comp, confirmed_comp) = run_bench_suite_with_graphs(
        &mut side_comp,
        &workload,
        &[("recipe:enable_pdl".to_owned(), compiled_recipe)],
        &[
            ("slower_than_recipe".to_owned(), slower_pdl_cand),
            ("faster_on_recipe".to_owned(), fast_pdl_cand),
        ],
        &BenchConfig::default(),
    )
    .expect("recipe + candidates composition bench");
    assert!(rep_comp.passed);
    assert_eq!(rep_comp.candidates[0].status, CandidateStatus::Accepted);
    assert_eq!(
        rep_comp.candidates[1].status,
        CandidateStatus::RejectedNoGain
    );
    assert_eq!(rep_comp.candidates[2].status, CandidateStatus::Accepted);
    assert!((rep_comp.confirmed_speedup_pct - 40.0).abs() < 1e-6);
    assert!(confirmed_comp.graph().module_id("cand_faster").is_some());
}

#[test]
fn bench_suite_with_graphs_confirms_whole_graphs_and_composes_fused_recipe_candidates() {
    use makos_opt::{FusePatternSpec, GraphPass, OptRecipe, PatternArgBinding, compile_recipe};

    struct TransientWholeSide {
        base: VerifiedStepGraph,
        active_mod: String,
        spike_calls: usize,
    }

    impl BenchSide for TransientWholeSide {
        fn target_sm(&self) -> String {
            "sm_120".to_owned()
        }
        fn profile_name(&self) -> String {
            "ref".to_owned()
        }
        fn base_graph(&self) -> &VerifiedStepGraph {
            &self.base
        }
        fn model_bounds(&self) -> (usize, usize, usize) {
            (4, 16, 32)
        }
        fn load_graph(&mut self, graph: &VerifiedStepGraph) -> Result<(), Diagnostic> {
            let g = graph.graph();
            let op0 = g.op(g.op_id("op0").unwrap()).unwrap();
            self.active_mod = match &op0.launches[0].action {
                LaunchAction::Kernel { module, .. } => g.module(*module).unwrap().name.clone(),
                _ => String::new(),
            };
            Ok(())
        }
        fn measure_workload(
            &mut self,
            buckets: &[WorkloadBucket],
        ) -> Result<Vec<BucketMeasurement>, Diagnostic> {
            let scale = match self.active_mod.as_str() {
                "spike_mod" => {
                    self.spike_calls += 1;
                    if self.spike_calls == 1 { 0.65 } else { 1.03 }
                }
                "steady_mod" => 0.80,
                _ => 1.0,
            };
            Ok(buckets
                .iter()
                .map(|b| {
                    let us = (100.0 + b.query_tokens as f64 * 5.0) * scale;
                    BucketMeasurement {
                        bucket_id: b.id.clone(),
                        p50_us: us,
                        sample_us: vec![us],
                        actual_shape: Some((b.batch_seqs, b.query_tokens, b.context_tokens)),
                        output_logits: vec![1.0, 2.0],
                        cupti_events: Vec::new(),
                    }
                })
                .collect())
        }
        fn measure_guard_shapes(
            &mut self,
            shapes: &[(usize, usize, usize)],
        ) -> Result<Vec<GuardMeasurement>, Diagnostic> {
            Ok(shapes
                .iter()
                .map(|&(s, q, c)| GuardMeasurement {
                    batch_seqs: s,
                    query_tokens: q,
                    context_tokens: c,
                    p50_us: 100.0 + q as f64 * 4.0,
                    output_logits: vec![1.0, 2.0],
                })
                .collect())
        }
    }

    let single_op_base = build_single_op_base(16);
    let spike_c = make_cand("spike_mod", 'b');
    let steady_c = make_cand("steady_mod", 'c');
    let spike_graph = apply_patch(single_op_base.graph(), &spike_c.op, &spike_c.patch).unwrap();
    let steady_graph = apply_patch(single_op_base.graph(), &steady_c.op, &steady_c.patch).unwrap();
    let wl_small = WorkloadSpec::default_synthetic("main", 4, 16, 32);

    let mut spike_side = TransientWholeSide {
        base: single_op_base,
        active_mod: "base_m".to_owned(),
        spike_calls: 0,
    };
    let (rep_confirm, confirmed_steady) = run_bench_suite_with_graphs(
        &mut spike_side,
        &wl_small,
        &[
            ("recipe:transient_spike".to_owned(), spike_graph),
            ("recipe:steady_fast".to_owned(), steady_graph.clone()),
        ],
        &[],
        &BenchConfig::default(),
    )
    .expect("whole-graph confirm fallthrough");
    assert!(rep_confirm.passed);
    assert_eq!(spike_side.spike_calls, 2);
    assert_eq!(
        rep_confirm.candidates[0].status,
        CandidateStatus::RejectedOnConfirm
    );
    assert_eq!(rep_confirm.candidates[1].status, CandidateStatus::Accepted);
    assert_eq!(confirmed_steady, steady_graph);

    let make_unary_cand = |op_name: &str, mod_name: &str, ch: char| OpCandidate {
        op: op_name.to_owned(),
        patch: OpPatch {
            provenance: PatchProvenance {
                kind: ProvenanceKind::Authored,
                target_sm: "sm_120".to_owned(),
                repro_cmd: "build".to_owned(),
            },
            modules: vec![ModuleDecl {
                name: mod_name.to_owned(),
                sha256: std::iter::repeat_n(ch, 64).collect(),
                source: format!("{mod_name}.cubin"),
                kind: ModuleKind::Cubin,
                target_sm: "sm_120".to_owned(),
            }],
            locals: Vec::new(),
            launches: vec![LaunchSpec {
                action: LaunchAction::Kernel {
                    module: ModuleId(0),
                    entry: "k_u".to_owned(),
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
                when: None,
            }],
        },
    };
    let unary_params = vec![
        OpParam {
            name: "src".to_owned(),
            kind: ParamKind::Buffer { dtype: DType::F32 },
            access: Access::In,
        },
        OpParam {
            name: "dst".to_owned(),
            kind: ParamKind::Buffer { dtype: DType::F32 },
            access: Access::Out,
        },
        OpParam {
            name: "n".to_owned(),
            kind: ParamKind::Dim,
            access: Access::In,
        },
    ];
    let two_op_base = {
        let mut b = StepBuilder::new();
        let v_tok = b.var("tokens", 16);
        let in_x = b.input("in_x", DType::F32, [DimExpr::from(v_tok), 16.into()]);
        let out_y = b.output("out_y", DType::F32, [DimExpr::from(v_tok), 16.into()]);
        let ws_mid = b.workspace("ws_mid", DType::F32, [DimExpr::from(v_tok), 16.into()]);
        let m = b.module(
            "base_ab",
            "a".repeat(64),
            "base_ab.cubin",
            ModuleKind::Cubin,
            "sm_120",
        );
        let op_a = b.op("op_a", |o| {
            let src = o.buf("src", DType::F32, Access::In);
            let dst = o.buf("dst", DType::F32, Access::Out);
            let n = o.dim("n");
            o.kernel_1d(
                m,
                "k_u",
                n,
                32,
                vec![KernelArg::param(src), KernelArg::param(dst)],
            );
        });
        let op_b = b.op("op_b", |o| {
            let src = o.buf("src", DType::F32, Access::In);
            let dst = o.buf("dst", DType::F32, Access::Out);
            let n = o.dim("n");
            o.kernel_1d(
                m,
                "k_u",
                n,
                32,
                vec![KernelArg::param(src), KernelArg::param(dst)],
            );
        });
        b.step_program("main", true, |p| {
            p.call(op_a, |c| {
                c.buf(in_x).buf(ws_mid).dim(v_tok);
            });
            p.call(op_b, |c| {
                c.buf(ws_mid).buf(out_y).dim(v_tok);
            });
        });
        b.verify().expect("two_op_base")
    };

    let fused_ref = make_unary_cand("fused_ab", "fused_ref_mod", 'd');
    let fuse_recipe = OptRecipe {
        name: "fuse_ab".to_owned(),
        description: "Fuse op_a + op_b into fused_ab".to_owned(),
        passes: vec![GraphPass::FusePattern(Box::new(FusePatternSpec {
            program: "main".to_owned(),
            op_sequence: vec!["op_a".to_owned(), "op_b".to_owned()],
            fused_op: "fused_ab".to_owned(),
            params: unary_params,
            arg_bindings: BTreeMap::from([
                (
                    "src".to_owned(),
                    PatternArgBinding::FromCall {
                        step_offset: 0,
                        param: "src".to_owned(),
                    },
                ),
                (
                    "dst".to_owned(),
                    PatternArgBinding::FromCall {
                        step_offset: 1,
                        param: "dst".to_owned(),
                    },
                ),
                (
                    "n".to_owned(),
                    PatternArgBinding::FromCall {
                        step_offset: 0,
                        param: "n".to_owned(),
                    },
                ),
            ]),
            patch: fused_ref.patch.clone(),
            all_occurrences: true,
        }))],
    };
    let compiled_fuse =
        compile_recipe(two_op_base.graph(), &fuse_recipe, None).expect("compile fuse recipe");

    #[derive(Clone, Copy)]
    enum FuseMode {
        BadMath,
        FastGood,
        NeutralRecipe,
    }

    struct FuseFakeSide {
        base: VerifiedStepGraph,
        active_mods: Vec<String>,
        mode: FuseMode,
    }

    impl BenchSide for FuseFakeSide {
        fn target_sm(&self) -> String {
            "sm_120".to_owned()
        }
        fn profile_name(&self) -> String {
            "ref".to_owned()
        }
        fn base_graph(&self) -> &VerifiedStepGraph {
            &self.base
        }
        fn model_bounds(&self) -> (usize, usize, usize) {
            (4, 16, 32)
        }
        fn load_graph(&mut self, graph: &VerifiedStepGraph) -> Result<(), Diagnostic> {
            self.active_mods = graph
                .graph()
                .modules
                .iter()
                .map(|m| m.name.clone())
                .collect();
            Ok(())
        }
        fn measure_workload(
            &mut self,
            buckets: &[WorkloadBucket],
        ) -> Result<Vec<BucketMeasurement>, Diagnostic> {
            let (scale, bad) = if self.active_mods.iter().any(|m| m == "fast_fused_mod") {
                (0.65, false)
            } else if self.active_mods.iter().any(|m| m == "fused_ref_mod") {
                match self.mode {
                    FuseMode::BadMath => (0.75, true),
                    FuseMode::FastGood => (0.80, false),
                    FuseMode::NeutralRecipe => (1.0, false),
                }
            } else if self.active_mods.iter().any(|m| m == "opt_a_mod") {
                (0.90, false)
            } else {
                (1.0, false)
            };
            Ok(buckets
                .iter()
                .map(|b| {
                    let us = (100.0 + b.query_tokens as f64 * 5.0) * scale;
                    BucketMeasurement {
                        bucket_id: b.id.clone(),
                        p50_us: us,
                        sample_us: vec![us],
                        actual_shape: Some((b.batch_seqs, b.query_tokens, b.context_tokens)),
                        output_logits: if bad {
                            vec![77.0, -77.0]
                        } else {
                            vec![1.0, 2.0]
                        },
                        cupti_events: Vec::new(),
                    }
                })
                .collect())
        }
        fn measure_guard_shapes(
            &mut self,
            shapes: &[(usize, usize, usize)],
        ) -> Result<Vec<GuardMeasurement>, Diagnostic> {
            Ok(shapes
                .iter()
                .map(|&(s, q, c)| GuardMeasurement {
                    batch_seqs: s,
                    query_tokens: q,
                    context_tokens: c,
                    p50_us: 100.0 + q as f64 * 4.0,
                    output_logits: vec![1.0, 2.0],
                })
                .collect())
        }
    }

    let cand_fast_fused = make_unary_cand("fused_ab", "fast_fused_mod", 'e');
    let cand_opt_a = make_unary_cand("op_a", "opt_a_mod", 'f');
    let cand_missing = make_unary_cand("does_not_exist", "missing_mod", '1');

    let mut side_2a = FuseFakeSide {
        base: two_op_base.clone(),
        active_mods: Vec::new(),
        mode: FuseMode::BadMath,
    };
    let (rep_2a, conf_2a) = run_bench_suite_with_graphs(
        &mut side_2a,
        &wl_small,
        &[("recipe:fuse_ab".to_owned(), compiled_fuse.clone())],
        &[("fast_fused".to_owned(), cand_fast_fused.clone())],
        &BenchConfig::default(),
    )
    .expect("failed recipe + fused-op candidate must not abort");
    assert!(!rep_2a.passed);
    assert_eq!(conf_2a, two_op_base);

    let mut side_2b = FuseFakeSide {
        base: two_op_base.clone(),
        active_mods: Vec::new(),
        mode: FuseMode::FastGood,
    };
    let (rep_2b, conf_2b) = run_bench_suite_with_graphs(
        &mut side_2b,
        &wl_small,
        &[("recipe:fuse_ab".to_owned(), compiled_fuse.clone())],
        &[("opt_a".to_owned(), cand_opt_a)],
        &BenchConfig::default(),
    )
    .expect("accepted fusing recipe + base-op candidate");
    assert!(rep_2b.passed);
    assert_eq!(conf_2b, compiled_fuse);

    let mut side_2c = FuseFakeSide {
        base: two_op_base.clone(),
        active_mods: Vec::new(),
        mode: FuseMode::NeutralRecipe,
    };
    let (rep_2c, conf_2c) = run_bench_suite_with_graphs(
        &mut side_2c,
        &wl_small,
        &[("recipe:fuse_ab".to_owned(), compiled_fuse.clone())],
        &[("fast_fused".to_owned(), cand_fast_fused)],
        &BenchConfig::default(),
    )
    .expect("neutral fuse recipe + fast fused candidate");
    assert!(rep_2c.passed);
    assert!((rep_2c.confirmed_speedup_pct - 35.0).abs() < 1e-6);
    assert!(conf_2c.graph().module_id("fast_fused_mod").is_some());

    let mut side_2d = FuseFakeSide {
        base: two_op_base,
        active_mods: Vec::new(),
        mode: FuseMode::FastGood,
    };
    assert!(
        run_bench_suite_with_graphs(
            &mut side_2d,
            &wl_small,
            &[("recipe:fuse_ab".to_owned(), compiled_fuse)],
            &[("missing".to_owned(), cand_missing)],
            &BenchConfig::default(),
        )
        .is_err()
    );
}
