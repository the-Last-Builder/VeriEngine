use makos_opt::{
    FusePatternSpec, GraphPass, OpPatch, PatchProvenance, PatternArgBinding, ProvenanceKind,
    apply_passes,
};
use makos_step::{
    Access, DType, DimExpr, KernelArg, LaunchAction, LaunchSpec, ModuleDecl, ModuleId, ModuleKind,
    OpParam, ParamIdx, ParamKind, StateKind, StepBuilder, VerifiedStepGraph,
};

use super::*;

fn sha(ch: char) -> String {
    std::iter::repeat_n(ch, 64).collect()
}

/// Builds a 4-call graph exercising separated read/write across buffers AND state:
///   call 0: op_write_mid  (in_x -> ws_mid, state_kv)
///   call 1: op_scale_mid  (ws_mid -> ws_scaled)   [reads what call 0 wrote!]
///   call 2: op_read_state (ws_scaled, state_kv -> ws_post) [reads BOTH ws_scaled & state_kv!]
///   call 3: op_finalize   (ws_post -> out_y)
fn four_stage_graph(mod_sha: char, scale_const: f32) -> VerifiedStepGraph {
    let mut b = StepBuilder::new();
    let in_x = b.input("in_x", DType::F32, [64]);
    let ws_mid = b.workspace("ws_mid", DType::F32, [64]);
    let ws_scaled = b.workspace("ws_scaled", DType::F32, [64]);
    let ws_post = b.workspace("ws_post", DType::F32, [64]);
    let out_y = b.output("out_y", DType::F32, [64]);
    let kv_st = b.state(
        "kv_st",
        StateKind::Paged {
            bytes_per_token: 64,
            tokens_per_page: 4,
        },
        false,
        None,
    );
    let m0 = b.module("m0", sha(mod_sha), "m0.cubin", ModuleKind::Cubin, "sm_120");

    let op_write_mid = b.op("op_write_mid", |o| {
        let src = o.buf("src", DType::F32, Access::In);
        let dst = o.buf("dst", DType::F32, Access::Out);
        let st = o.state("st", Access::InOut);
        o.kernel_1d(
            m0,
            "write_mid_and_state",
            1,
            32,
            vec![
                KernelArg::param(src),
                KernelArg::param(dst),
                KernelArg::param(st),
            ],
        );
    });
    let op_scale_mid = b.op("op_scale_mid", |o| {
        let src = o.buf("src", DType::F32, Access::In);
        let dst = o.buf("dst", DType::F32, Access::Out);
        o.kernel_1d(
            m0,
            "scale_mid",
            1,
            32,
            vec![
                KernelArg::param(src),
                KernelArg::param(dst),
                KernelArg::const_f32(scale_const),
            ],
        );
    });
    let op_read_state = b.op("op_read_state", |o| {
        let src = o.buf("src", DType::F32, Access::In);
        let st = o.state("st", Access::In);
        let dst = o.buf("dst", DType::F32, Access::Out);
        o.kernel_1d(
            m0,
            "combine_with_state",
            1,
            32,
            vec![
                KernelArg::param(src),
                KernelArg::param(st),
                KernelArg::param(dst),
            ],
        );
    });
    let op_finalize = b.op("op_finalize", |o| {
        let src = o.buf("src", DType::F32, Access::In);
        let dst = o.buf("dst", DType::F32, Access::Out);
        o.kernel_1d(
            m0,
            "finalize",
            1,
            32,
            vec![
                KernelArg::param(src),
                KernelArg::param(dst),
                KernelArg::const_f32(1.0),
            ],
        );
    });

    b.step_program("main_step", true, |p| {
        let c0 = p.call(op_write_mid, |c| {
            c.buf(in_x).buf(ws_mid).state(kv_st);
        });
        let c1 = p.call(op_scale_mid, |c| {
            c.buf(ws_mid).buf(ws_scaled).after([c0]);
        });
        let c2 = p.call(op_read_state, |c| {
            c.buf(ws_scaled).state(kv_st).buf(ws_post).after([c1]);
        });
        p.call(op_finalize, |c| {
            c.buf(ws_post).buf(out_y).after([c2]);
        });
    });

    b.verify().unwrap()
}

struct FakeSpanSide {
    ga: VerifiedStepGraph,
    gb: VerifiedStepGraph,
    on_b: bool,
    swapped_count: usize,
    mem: BTreeMap<ResourceId, Vec<u8>>,
    init_x: Vec<u8>,
    bug_on_b_op: Option<String>,
}

impl FakeSpanSide {
    fn new(ga: VerifiedStepGraph, gb: VerifiedStepGraph, bug_on_b_op: Option<&str>) -> Self {
        let mut init_x = Vec::with_capacity(256);
        for i in 0..64u32 {
            let v = (i as f32 + 1.0) * 0.25;
            init_x.extend_from_slice(&v.to_le_bytes());
        }
        let mut s = Self {
            ga,
            gb,
            on_b: false,
            swapped_count: 0,
            mem: BTreeMap::new(),
            init_x,
            bug_on_b_op: bug_on_b_op.map(str::to_owned),
        };
        s.reset_to_step_start().unwrap();
        s
    }

    fn read_f32(&self, res: &ResourceId) -> Vec<f32> {
        self.mem[res]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect()
    }

    fn write_f32(&mut self, res: &ResourceId, vals: &[f32]) {
        let mut bytes = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.mem.insert(res.clone(), bytes);
    }
}

impl SpanDiffRunner for FakeSpanSide {
    fn graph_a(&self) -> &VerifiedStepGraph {
        &self.ga
    }

    fn graph_b(&self) -> &VerifiedStepGraph {
        &self.gb
    }

    fn reset_to_step_start(&mut self) -> Result<(), VerifyError> {
        self.mem
            .insert(ResourceId::Buffer("in_x".to_owned()), self.init_x.clone());
        for name in ["ws_mid", "ws_scaled", "ws_post", "out_y"] {
            self.mem
                .insert(ResourceId::Buffer(name.to_owned()), vec![0u8; 256]);
        }
        // Large state pool (4096 bytes) where op_write_mid only mutates the first 256 bytes!
        self.mem
            .insert(ResourceId::State("kv_st".to_owned()), vec![0u8; 4096]);
        Ok(())
    }

    fn run_call_range(
        &mut self,
        program: &str,
        call_range: Range<usize>,
    ) -> Result<(), VerifyError> {
        let active = if self.on_b {
            self.gb.graph()
        } else {
            self.ga.graph()
        };
        let prog = active
            .program_id(program)
            .and_then(|id| active.program(id))
            .unwrap();
        let calls: Vec<String> = prog.calls[call_range]
            .iter()
            .map(|c| active.op(c.op).unwrap().name.clone())
            .collect();
        for op in calls {
            let bugged = self.on_b && self.bug_on_b_op.as_deref() == Some(op.as_str());
            match op.as_str() {
                "op_write_mid" => {
                    let x = self.read_f32(&ResourceId::Buffer("in_x".to_owned()));
                    let mid: Vec<f32> = x.iter().map(|&v| v + 1.0).collect();
                    self.write_f32(&ResourceId::Buffer("ws_mid".to_owned()), &mid);
                    // Mutate ONLY first 64 f32s (256 bytes) of the 4096-byte KV state pool!
                    let st_buf = self
                        .mem
                        .get_mut(&ResourceId::State("kv_st".to_owned()))
                        .unwrap();
                    for (i, &v) in x.iter().enumerate() {
                        let val = v * 0.5;
                        st_buf[i * 4..(i + 1) * 4].copy_from_slice(&val.to_le_bytes());
                    }
                }
                "op_scale_mid" => {
                    let mid = self.read_f32(&ResourceId::Buffer("ws_mid".to_owned()));
                    let factor = if bugged { 2.5 } else { 2.0 };
                    let out: Vec<f32> = mid.iter().map(|&v| v * factor).collect();
                    self.write_f32(&ResourceId::Buffer("ws_scaled".to_owned()), &out);
                }
                "op_read_state" => {
                    let sc = self.read_f32(&ResourceId::Buffer("ws_scaled".to_owned()));
                    let st = self.read_f32(&ResourceId::State("kv_st".to_owned()));
                    let factor = if bugged { 3.0 } else { 1.0 };
                    let out: Vec<f32> = sc
                        .iter()
                        .enumerate()
                        .map(|(i, &v)| v + factor * st[i])
                        .collect();
                    self.write_f32(&ResourceId::Buffer("ws_post".to_owned()), &out);
                }
                "op_finalize" => {
                    let post = self.read_f32(&ResourceId::Buffer("ws_post".to_owned()));
                    let out: Vec<f32> = post.iter().map(|&v| v - 0.5).collect();
                    self.write_f32(&ResourceId::Buffer("out_y".to_owned()), &out);
                }
                "fused_scale_and_state" => {
                    let mid = self.read_f32(&ResourceId::Buffer("ws_mid".to_owned()));
                    let st = self.read_f32(&ResourceId::State("kv_st".to_owned()));
                    let factor = if bugged { 2.3 } else { 2.0 };
                    let out: Vec<f32> = mid
                        .iter()
                        .enumerate()
                        .map(|(i, &v)| v * factor + st[i])
                        .collect();
                    self.write_f32(&ResourceId::Buffer("ws_post".to_owned()), &out);
                }
                other => panic!("unexpected op {other}"),
            }
        }
        Ok(())
    }

    fn read_resource(&self, res: &ResourceId) -> Result<Vec<u8>, VerifyError> {
        Ok(self.mem[res].clone())
    }

    fn write_resource_slice(
        &mut self,
        res: &ResourceId,
        byte_offset: u64,
        bytes: &[u8],
    ) -> Result<(), VerifyError> {
        let dst = self.mem.get_mut(res).unwrap();
        let off = byte_offset as usize;
        dst[off..off + bytes.len()].copy_from_slice(bytes);
        Ok(())
    }

    fn switch_to_candidate(&mut self) -> Result<(), VerifyError> {
        self.on_b = true;
        self.swapped_count += 1;
        Ok(())
    }
}

#[test]
fn span_diff_pinpoints_separated_read_write_bug_with_compact_64b_deltas() {
    let ga = four_stage_graph('a', 2.0);
    let gb = four_stage_graph('b', 2.0);
    let mut side = FakeSpanSide::new(ga, gb, Some("op_read_state"));

    let mut cfg = SpanDiffConfig::new("main_step");
    cfg.state_dtypes.insert("kv_st".to_owned(), DType::F32);
    cfg.capture_failing_tensors = true;

    let outcome = run_span_diff(&mut side, &cfg).unwrap();
    assert_eq!(side.swapped_count, 1);
    assert_eq!(outcome.report.verdict, Verdict::Fail);
    assert!(outcome.report.delta64_stored_bytes < outcome.report.delta64_scanned_bytes);

    let div = outcome.report.diverging_span.as_ref().unwrap();
    assert_eq!(div.a_call_range, 2..3);
    assert_eq!(div.b_call_range, 2..3);
    assert_eq!(div.b_ops, vec!["op_read_state".to_owned()]);
    assert!(
        div.isolated_replay_confirmed,
        "isolated replay must restore ws_scaled AND kv_st via 64B deltas and confirm call 2"
    );
    assert_eq!(outcome.exported_tensors.len(), 1);
    assert_eq!(outcome.exported_tensors[0].0, "buffers.ws_post");
}

#[test]
fn span_diff_handles_fused_call_span_pass_and_fail() {
    let ga = four_stage_graph('a', 2.0);
    // Fuse calls 1..3 (op_scale_mid + op_read_state) into one `fused_scale_and_state` op!
    let pass = GraphPass::FusePattern(Box::new(FusePatternSpec {
        program: "main_step".to_owned(),
        op_sequence: vec!["op_scale_mid".to_owned(), "op_read_state".to_owned()],
        fused_op: "fused_scale_and_state".to_owned(),
        params: vec![
            OpParam {
                name: "mid".to_owned(),
                kind: ParamKind::Buffer { dtype: DType::F32 },
                access: Access::In,
            },
            OpParam {
                name: "st".to_owned(),
                kind: ParamKind::State,
                access: Access::In,
            },
            OpParam {
                name: "post".to_owned(),
                kind: ParamKind::Buffer { dtype: DType::F32 },
                access: Access::Out,
            },
        ],
        arg_bindings: BTreeMap::from([
            (
                "mid".to_owned(),
                PatternArgBinding::FromCall {
                    step_offset: 0,
                    param: "src".to_owned(),
                },
            ),
            (
                "st".to_owned(),
                PatternArgBinding::FromCall {
                    step_offset: 1,
                    param: "st".to_owned(),
                },
            ),
            (
                "post".to_owned(),
                PatternArgBinding::FromCall {
                    step_offset: 1,
                    param: "dst".to_owned(),
                },
            ),
        ]),
        patch: OpPatch {
            provenance: PatchProvenance {
                kind: ProvenanceKind::Authored,
                target_sm: "sm_120".to_owned(),
                repro_cmd: "nvcc".to_owned(),
            },
            modules: vec![ModuleDecl {
                name: "m_fused".to_owned(),
                sha256: sha('f'),
                source: "fused.cubin".to_owned(),
                kind: ModuleKind::Cubin,
                target_sm: "sm_120".to_owned(),
            }],
            locals: Vec::new(),
            launches: vec![LaunchSpec {
                action: LaunchAction::Kernel {
                    module: ModuleId(0),
                    entry: "fused_k".to_owned(),
                    grid: [DimExpr::Const(1), DimExpr::Const(1), DimExpr::Const(1)],
                    block: [32, 1, 1],
                    shared_mem: DimExpr::Const(0),
                    cluster: None,
                    pdl: false,
                    args: vec![
                        KernelArg::param(ParamIdx(0)),
                        KernelArg::param(ParamIdx(1)),
                        KernelArg::param(ParamIdx(2)),
                    ],
                },
                when: None,
            }],
        },
        all_occurrences: true,
    }));
    let gb = apply_passes(ga.graph(), &[pass], None).unwrap();

    // Equivalent fusion -> PASS!
    let mut ok_side = FakeSpanSide::new(ga.clone(), gb.clone(), None);
    let mut cfg = SpanDiffConfig::new("main_step");
    cfg.state_dtypes.insert("kv_st".to_owned(), DType::F32);
    let ok_res = run_span_diff(&mut ok_side, &cfg).unwrap();
    assert_eq!(ok_res.report.verdict, Verdict::Pass);
    assert!(ok_res.report.diverging_span.is_none());

    // Buggy fusion -> pinpoints A calls 1..3 vs B call 1..2 (`fused_scale_and_state`)!
    let mut bad_side = FakeSpanSide::new(ga, gb, Some("fused_scale_and_state"));
    let bad_res = run_span_diff(&mut bad_side, &cfg).unwrap();
    assert_eq!(bad_res.report.verdict, Verdict::Fail);
    let div = bad_res.report.diverging_span.unwrap();
    assert_eq!(div.a_call_range, 1..3);
    assert_eq!(div.b_call_range, 1..2);
    assert_eq!(div.b_ops, vec!["fused_scale_and_state".to_owned()]);
    assert!(div.isolated_replay_confirmed);
}

#[test]
fn span_diff_kill_aware_liveness_and_reordered_independent_ops() {
    let build_graph =
        |ws_names: &[&str], ops: &[(&str, &str)], calls: &[(&str, &str, u64, &str)]| {
            let mut b = StepBuilder::new();
            let mut bufs = BTreeMap::new();
            bufs.insert("in_x", b.input("in_x", DType::F32, [16]));
            bufs.insert("out_y", b.output("out_y", DType::F32, [16]));
            for &ws in ws_names {
                bufs.insert(ws, b.workspace(ws, DType::F32, [16]));
            }
            let m0 = b.module("m0", sha('a'), "m0.cubin", ModuleKind::Cubin, "sm_120");
            let mut op_ids = BTreeMap::new();
            for &(op_name, entry) in ops {
                let oid = b.op(op_name, |o| {
                    let src = o.buf("src", DType::F32, Access::In);
                    let dst = o.buf("dst", DType::F32, Access::Out);
                    o.kernel_1d(
                        m0,
                        entry,
                        1,
                        32,
                        vec![KernelArg::param(src), KernelArg::param(dst)],
                    );
                });
                op_ids.insert(op_name, oid);
            }
            b.step_program("step", true, |p| {
                for &(op_name, src, src_off, dst) in calls {
                    p.call(op_ids[op_name], |c| {
                        c.buf_at(bufs[src], src_off).buf(bufs[dst]);
                    });
                }
            });
            b.verify().unwrap()
        };

    // 1. Multi-layer reused Workspace (`ws_tmp`): Layer 0 fuses [op_a(in_x->ws_tmp),
    //    op_b(ws_tmp->ws_h)] into op_fused(in_x->ws_h), while Layer 1 reuses `ws_tmp`.
    let ga_layers = build_graph(
        &["ws_tmp", "ws_h"],
        &[("op_a", "ka"), ("op_b", "kb")],
        &[
            ("op_a", "in_x", 0, "ws_tmp"),
            ("op_b", "ws_tmp", 0, "ws_h"),
            ("op_a", "ws_h", 0, "ws_tmp"),
            ("op_b", "ws_tmp", 0, "out_y"),
        ],
    );
    let gb_layers = build_graph(
        &["ws_tmp", "ws_h"],
        &[("op_a", "ka"), ("op_b", "kb"), ("op_fused", "kfused")],
        &[
            ("op_fused", "in_x", 0, "ws_h"),
            ("op_a", "ws_h", 0, "ws_tmp"),
            ("op_b", "ws_tmp", 0, "out_y"),
        ],
    );
    let writes_a = BTreeSet::from([
        ResourceId::Buffer("ws_tmp".to_owned()),
        ResourceId::Buffer("ws_h".to_owned()),
    ]);
    let writes_b = BTreeSet::from([ResourceId::Buffer("ws_h".to_owned())]);
    let obs = observable_shared_writes(
        ga_layers.graph(),
        gb_layers.graph(),
        "step",
        &writes_a,
        &writes_b,
        2,
        1,
    )
    .unwrap();
    assert_eq!(obs, BTreeSet::from([ResourceId::Buffer("ws_h".to_owned())]));

    // 2. Reordered independent ops must NOT split at an interior boundary (1, 1)!
    let ga_reorder = build_graph(
        &["ws_b1", "ws_b2"],
        &[("op_a", "ka"), ("op_b", "kb")],
        &[
            ("op_a", "in_x", 0, "ws_b1"),
            ("op_b", "in_x", 0, "ws_b2"),
            ("op_a", "ws_b1", 0, "out_y"),
        ],
    );
    let gb_reorder = build_graph(
        &["ws_b1", "ws_b2"],
        &[("op_a", "ka"), ("op_b", "kb")],
        &[
            ("op_b", "in_x", 0, "ws_b2"),
            ("op_a", "in_x", 0, "ws_b1"),
            ("op_a", "ws_b1", 0, "out_y"),
        ],
    );
    let plan = diff_step_graphs(&ga_reorder, &gb_reorder, "step").unwrap();
    assert!(
        !plan.boundaries.contains(&(1, 1)),
        "reordered independent ops must stay atomic, got boundaries {:?}",
        plan.boundaries
    );
    assert!(plan.boundaries.contains(&(2, 2)));
    assert!(plan.boundaries.contains(&(3, 3)));

    // 3. Sub-sliced Workspace (non-zero byte_offset access) must NOT be killed by an
    //    unconditional Out write at byte_offset=0.
    let ga_slab = build_graph(
        &["ws_slab"],
        &[("op_a", "ka"), ("op_b", "kb")],
        &[
            ("op_a", "in_x", 0, "ws_slab"),
            ("op_a", "in_x", 0, "ws_slab"),
            ("op_b", "ws_slab", 32, "out_y"),
        ],
    );
    let slab_live = compute_live_out_resources(ga_slab.graph(), "step", 1).unwrap();
    assert!(
        slab_live.contains(&ResourceId::Buffer("ws_slab".to_owned())),
        "sub-sliced workspace must remain live across offset-0 overwrite"
    );
}
