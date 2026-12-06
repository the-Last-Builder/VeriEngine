use makos_step::{
    BatchRole, BufferDecl, BufferKind, CallArg, CallDecl, Candidate, CandidateProvenance,
    CandidateTarget, DType, InputRole, LaunchArg, LaunchDecl, LaunchTarget, ModuleDecl, ModuleKind,
    OpDecl, OpImpl, OpParam, OutputRole, ParamAccess, ParamKind, ProgramDecl, ProgramKind,
    ProvenanceKind, ScalarExpr, StateDecl, StateKind, StepBuilder, VerifiedStepGraph,
    splice_and_verify,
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
    let mk_unary_op = |entry: &str, scale: f32| OpDecl {
        params: vec![
            OpParam {
                name: "src".to_owned(),
                kind: ParamKind::Buffer { dtype: DType::F32 },
                access: ParamAccess::In,
            },
            OpParam {
                name: "dst".to_owned(),
                kind: ParamKind::Buffer { dtype: DType::F32 },
                access: ParamAccess::Out,
            },
        ],
        implementation: OpImpl {
            scratch: BTreeMap::new(),
            launches: vec![LaunchDecl {
                target: LaunchTarget::Kernel {
                    module: "m0".to_owned(),
                    entry: entry.to_owned(),
                },
                grid: [
                    ScalarExpr::constant(1),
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
                        name: "src".to_owned(),
                        byte_offset: ScalarExpr::constant(0),
                    },
                    LaunchArg::Param {
                        name: "dst".to_owned(),
                        byte_offset: ScalarExpr::constant(0),
                    },
                    LaunchArg::const_f32(scale),
                ],
            }],
        },
    };

    let op_write_mid = OpDecl {
        params: vec![
            OpParam {
                name: "src".to_owned(),
                kind: ParamKind::Buffer { dtype: DType::F32 },
                access: ParamAccess::In,
            },
            OpParam {
                name: "dst".to_owned(),
                kind: ParamKind::Buffer { dtype: DType::F32 },
                access: ParamAccess::Out,
            },
            OpParam {
                name: "st".to_owned(),
                kind: ParamKind::State,
                access: ParamAccess::InOut,
            },
        ],
        implementation: OpImpl {
            scratch: BTreeMap::new(),
            launches: vec![LaunchDecl {
                target: LaunchTarget::Kernel {
                    module: "m0".to_owned(),
                    entry: "write_mid_and_state".to_owned(),
                },
                grid: [
                    ScalarExpr::constant(1),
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
                        name: "src".to_owned(),
                        byte_offset: ScalarExpr::constant(0),
                    },
                    LaunchArg::Param {
                        name: "dst".to_owned(),
                        byte_offset: ScalarExpr::constant(0),
                    },
                    LaunchArg::Param {
                        name: "st".to_owned(),
                        byte_offset: ScalarExpr::constant(0),
                    },
                ],
            }],
        },
    };

    let op_read_state = OpDecl {
        params: vec![
            OpParam {
                name: "src".to_owned(),
                kind: ParamKind::Buffer { dtype: DType::F32 },
                access: ParamAccess::In,
            },
            OpParam {
                name: "st".to_owned(),
                kind: ParamKind::State,
                access: ParamAccess::In,
            },
            OpParam {
                name: "dst".to_owned(),
                kind: ParamKind::Buffer { dtype: DType::F32 },
                access: ParamAccess::Out,
            },
        ],
        implementation: OpImpl {
            scratch: BTreeMap::new(),
            launches: vec![LaunchDecl {
                target: LaunchTarget::Kernel {
                    module: "m0".to_owned(),
                    entry: "combine_with_state".to_owned(),
                },
                grid: [
                    ScalarExpr::constant(1),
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
                        name: "src".to_owned(),
                        byte_offset: ScalarExpr::constant(0),
                    },
                    LaunchArg::Param {
                        name: "st".to_owned(),
                        byte_offset: ScalarExpr::constant(0),
                    },
                    LaunchArg::Param {
                        name: "dst".to_owned(),
                        byte_offset: ScalarExpr::constant(0),
                    },
                ],
            }],
        },
    };

    StepBuilder::new()
        .var("n_tok", 8)
        .buffer(
            "in_x",
            BufferDecl {
                kind: BufferKind::Input {
                    fill: Some(InputRole::Custom("x".to_owned())),
                },
                dtype: DType::F32,
                size_bytes: ScalarExpr::constant(256),
                export: false,
            },
        )
        .buffer(
            "ws_mid",
            BufferDecl {
                kind: BufferKind::Workspace,
                dtype: DType::F32,
                size_bytes: ScalarExpr::constant(256),
                export: false,
            },
        )
        .buffer(
            "ws_scaled",
            BufferDecl {
                kind: BufferKind::Workspace,
                dtype: DType::F32,
                size_bytes: ScalarExpr::constant(256),
                export: false,
            },
        )
        .buffer(
            "ws_post",
            BufferDecl {
                kind: BufferKind::Workspace,
                dtype: DType::F32,
                size_bytes: ScalarExpr::constant(256),
                export: false,
            },
        )
        .buffer(
            "out_y",
            BufferDecl {
                kind: BufferKind::Output {
                    role: Some(OutputRole::Logits),
                },
                dtype: DType::F32,
                size_bytes: ScalarExpr::constant(256),
                export: false,
            },
        )
        .state(
            "kv_st",
            StateDecl {
                kind: StateKind::Paged {
                    bytes_per_token: 64,
                    tokens_per_page: 4,
                },
                export: false,
                shard: None,
            },
        )
        .module(
            "m0",
            ModuleDecl {
                sha256: sha(mod_sha),
                source: "m0.cubin".to_owned(),
                kind: ModuleKind::Cubin,
                target_sm: "sm_120".to_owned(),
            },
        )
        .op("op_write_mid", op_write_mid)
        .op("op_scale_mid", mk_unary_op("scale_mid", scale_const))
        .op("op_read_state", op_read_state)
        .op("op_finalize", mk_unary_op("finalize", 1.0))
        .program(
            "main_step",
            ProgramDecl {
                kind: ProgramKind::Step {
                    graph_capture: true,
                    batch_role: Some(BatchRole {
                        tokens_var: "n_tok".to_owned(),
                        seqs_var: None,
                    }),
                },
                calls: vec![
                    CallDecl {
                        op: "op_write_mid".to_owned(),
                        args: BTreeMap::from([
                            (
                                "src".to_owned(),
                                CallArg::Buffer {
                                    name: "in_x".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                            ),
                            (
                                "dst".to_owned(),
                                CallArg::Buffer {
                                    name: "ws_mid".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                            ),
                            (
                                "st".to_owned(),
                                CallArg::State {
                                    name: "kv_st".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                            ),
                        ]),
                        lane: 0,
                        after: vec![],
                    },
                    CallDecl {
                        op: "op_scale_mid".to_owned(),
                        args: BTreeMap::from([
                            (
                                "src".to_owned(),
                                CallArg::Buffer {
                                    name: "ws_mid".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                            ),
                            (
                                "dst".to_owned(),
                                CallArg::Buffer {
                                    name: "ws_scaled".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                            ),
                        ]),
                        lane: 0,
                        after: vec![0],
                    },
                    CallDecl {
                        op: "op_read_state".to_owned(),
                        args: BTreeMap::from([
                            (
                                "src".to_owned(),
                                CallArg::Buffer {
                                    name: "ws_scaled".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                            ),
                            (
                                "st".to_owned(),
                                CallArg::State {
                                    name: "kv_st".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                            ),
                            (
                                "dst".to_owned(),
                                CallArg::Buffer {
                                    name: "ws_post".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                            ),
                        ]),
                        lane: 0,
                        after: vec![1],
                    },
                    CallDecl {
                        op: "op_finalize".to_owned(),
                        args: BTreeMap::from([
                            (
                                "src".to_owned(),
                                CallArg::Buffer {
                                    name: "ws_post".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                            ),
                            (
                                "dst".to_owned(),
                                CallArg::Buffer {
                                    name: "out_y".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                            ),
                        ]),
                        lane: 0,
                        after: vec![2],
                    },
                ],
            },
        )
        .verify()
        .unwrap()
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
        let calls: Vec<String> = active.programs[program].calls[call_range]
            .iter()
            .map(|c| c.op.clone())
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
    // Test the critical separated read/write case:
    // call 0 (`op_write_mid`) writes `ws_mid` and 256B of 4096B `kv_st`;
    // call 1 (`op_scale_mid`) reads `ws_mid` and writes `ws_scaled`;
    // call 2 (`op_read_state`) reads BOTH `ws_scaled` (from call 1) AND `kv_st` (from call 0)
    // and has an injected bug on B!
    let ga = four_stage_graph('a', 2.0);
    let gb = four_stage_graph('b', 2.0);
    let mut side = FakeSpanSide::new(ga, gb, Some("op_read_state"));

    let mut cfg = SpanDiffConfig::new("main_step");
    cfg.state_dtypes.insert("kv_st".to_owned(), DType::F32);
    cfg.capture_failing_tensors = true;

    let outcome = run_span_diff(&mut side, &cfg).unwrap();
    assert_eq!(side.swapped_count, 1);
    assert_eq!(outcome.report.verdict, Verdict::Fail);
    // 4096B kv_st had only 256B modified -> stored bytes must be much smaller than scanned bytes!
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
    let cand = Candidate {
        target: CandidateTarget::CallSpan {
            program: "main_step".to_owned(),
            start: 1,
            end: 3,
            op_name: "fused_scale_and_state".to_owned(),
            params: vec![
                OpParam {
                    name: "mid".to_owned(),
                    kind: ParamKind::Buffer { dtype: DType::F32 },
                    access: ParamAccess::In,
                },
                OpParam {
                    name: "st".to_owned(),
                    kind: ParamKind::State,
                    access: ParamAccess::In,
                },
                OpParam {
                    name: "post".to_owned(),
                    kind: ParamKind::Buffer { dtype: DType::F32 },
                    access: ParamAccess::Out,
                },
            ],
            args: BTreeMap::from([
                (
                    "mid".to_owned(),
                    CallArg::Buffer {
                        name: "ws_mid".to_owned(),
                        byte_offset: ScalarExpr::constant(0),
                    },
                ),
                (
                    "st".to_owned(),
                    CallArg::State {
                        name: "kv_st".to_owned(),
                        byte_offset: ScalarExpr::constant(0),
                    },
                ),
                (
                    "post".to_owned(),
                    CallArg::Buffer {
                        name: "ws_post".to_owned(),
                        byte_offset: ScalarExpr::constant(0),
                    },
                ),
            ]),
        },
        provenance: CandidateProvenance {
            kind: ProvenanceKind::Authored,
            target_sm: "sm_120".to_owned(),
            repro_cmd: "nvcc".to_owned(),
        },
        modules: BTreeMap::from([(
            "m_fused".to_owned(),
            ModuleDecl {
                sha256: sha('f'),
                source: "fused.cubin".to_owned(),
                kind: ModuleKind::Cubin,
                target_sm: "sm_120".to_owned(),
            },
        )]),
        implementation: OpImpl {
            scratch: BTreeMap::new(),
            launches: vec![LaunchDecl {
                target: LaunchTarget::Kernel {
                    module: "m_fused".to_owned(),
                    entry: "fused_k".to_owned(),
                },
                grid: [
                    ScalarExpr::constant(1),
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
                        name: "mid".to_owned(),
                        byte_offset: ScalarExpr::constant(0),
                    },
                    LaunchArg::Param {
                        name: "st".to_owned(),
                        byte_offset: ScalarExpr::constant(0),
                    },
                    LaunchArg::Param {
                        name: "post".to_owned(),
                        byte_offset: ScalarExpr::constant(0),
                    },
                ],
            }],
        },
    };
    let gb = splice_and_verify(ga.graph(), &cand).unwrap();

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
    let mk_unary_op = |entry: &str| OpDecl {
        params: vec![
            OpParam {
                name: "src".to_owned(),
                kind: ParamKind::Buffer { dtype: DType::F32 },
                access: ParamAccess::In,
            },
            OpParam {
                name: "dst".to_owned(),
                kind: ParamKind::Buffer { dtype: DType::F32 },
                access: ParamAccess::Out,
            },
        ],
        implementation: OpImpl {
            scratch: BTreeMap::new(),
            launches: vec![LaunchDecl {
                target: LaunchTarget::Kernel {
                    module: "m0".to_owned(),
                    entry: entry.to_owned(),
                },
                grid: [
                    ScalarExpr::constant(1),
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
                        name: "src".to_owned(),
                        byte_offset: ScalarExpr::constant(0),
                    },
                    LaunchArg::Param {
                        name: "dst".to_owned(),
                        byte_offset: ScalarExpr::constant(0),
                    },
                ],
            }],
        },
    };
    let mk_call = |op: &str, src: &str, dst: &str| CallDecl {
        op: op.to_owned(),
        args: BTreeMap::from([
            (
                "src".to_owned(),
                CallArg::Buffer {
                    name: src.to_owned(),
                    byte_offset: ScalarExpr::constant(0),
                },
            ),
            (
                "dst".to_owned(),
                CallArg::Buffer {
                    name: dst.to_owned(),
                    byte_offset: ScalarExpr::constant(0),
                },
            ),
        ]),
        lane: 0,
        after: vec![],
    };
    let build_graph = |ws_names: &[&str], ops: &[(&str, &str)], calls: Vec<CallDecl>| {
        let mut b = StepBuilder::new()
            .var("n_tok", 8)
            .buffer(
                "in_x",
                BufferDecl {
                    kind: BufferKind::Input {
                        fill: Some(InputRole::Custom("x".to_owned())),
                    },
                    dtype: DType::F32,
                    size_bytes: ScalarExpr::constant(64),
                    export: false,
                },
            )
            .buffer(
                "out_y",
                BufferDecl {
                    kind: BufferKind::Output {
                        role: Some(OutputRole::Logits),
                    },
                    dtype: DType::F32,
                    size_bytes: ScalarExpr::constant(64),
                    export: false,
                },
            )
            .module(
                "m0",
                ModuleDecl {
                    sha256: sha('a'),
                    source: "m0.cubin".to_owned(),
                    kind: ModuleKind::Cubin,
                    target_sm: "sm_120".to_owned(),
                },
            );
        for &ws in ws_names {
            b = b.buffer(
                ws,
                BufferDecl {
                    kind: BufferKind::Workspace,
                    dtype: DType::F32,
                    size_bytes: ScalarExpr::constant(64),
                    export: false,
                },
            );
        }
        for &(op_name, entry) in ops {
            b = b.op(op_name, mk_unary_op(entry));
        }
        b.program(
            "step",
            ProgramDecl {
                kind: ProgramKind::Step {
                    graph_capture: true,
                    batch_role: Some(BatchRole {
                        tokens_var: "n_tok".to_owned(),
                        seqs_var: None,
                    }),
                },
                calls,
            },
        )
        .verify()
        .unwrap()
    };

    // 1. Multi-layer reused Workspace (`ws_tmp`): Layer 0 fuses [op_a(in_x->ws_tmp),
    //    op_b(ws_tmp->ws_h)] into op_fused(in_x->ws_h), while Layer 1 reuses `ws_tmp`
    //    (writing `ws_tmp` first via op_a before reading it in op_b).
    let ga_layers = build_graph(
        &["ws_tmp", "ws_h"],
        &[("op_a", "ka"), ("op_b", "kb")],
        vec![
            mk_call("op_a", "in_x", "ws_tmp"),
            mk_call("op_b", "ws_tmp", "ws_h"),
            mk_call("op_a", "ws_h", "ws_tmp"),
            mk_call("op_b", "ws_tmp", "out_y"),
        ],
    );
    let gb_layers = build_graph(
        &["ws_tmp", "ws_h"],
        &[("op_a", "ka"), ("op_b", "kb"), ("op_fused", "kfused")],
        vec![
            mk_call("op_fused", "in_x", "ws_h"),
            mk_call("op_a", "ws_h", "ws_tmp"),
            mk_call("op_b", "ws_tmp", "out_y"),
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
    // `ws_tmp` is killed by Layer 1's `op_a(ws_h -> ws_tmp)` before any read -> MUST NOT be compared!
    assert_eq!(obs, BTreeSet::from([ResourceId::Buffer("ws_h".to_owned())]));

    // 2. Reordered independent ops `[op_a(in_x->ws_b1), op_b(in_x->ws_b2)]` vs
    //    `[op_b(in_x->ws_b2), op_a(in_x->ws_b1)]` must NOT split at an interior boundary (1, 1)!
    let ga_reorder = build_graph(
        &["ws_b1", "ws_b2"],
        &[("op_a", "ka"), ("op_b", "kb")],
        vec![
            mk_call("op_a", "in_x", "ws_b1"),
            mk_call("op_b", "in_x", "ws_b2"),
            mk_call("op_a", "ws_b1", "out_y"),
        ],
    );
    let gb_reorder = build_graph(
        &["ws_b1", "ws_b2"],
        &[("op_a", "ka"), ("op_b", "kb")],
        vec![
            mk_call("op_b", "in_x", "ws_b2"),
            mk_call("op_a", "in_x", "ws_b1"),
            mk_call("op_a", "ws_b1", "out_y"),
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
    let mut sliced_read = mk_call("op_b", "ws_slab", "out_y");
    sliced_read.args.insert(
        "src".to_owned(),
        CallArg::Buffer {
            name: "ws_slab".to_owned(),
            byte_offset: ScalarExpr::constant(32),
        },
    );
    let ga_slab = build_graph(
        &["ws_slab"],
        &[("op_a", "ka"), ("op_b", "kb")],
        vec![
            mk_call("op_a", "in_x", "ws_slab"),
            // Overwrite at offset 0 before reading offset 32:
            mk_call("op_a", "in_x", "ws_slab"),
            sliced_read,
        ],
    );
    let slab_live = compute_live_out_resources(ga_slab.graph(), "step", 1).unwrap();
    assert!(
        slab_live.contains(&ResourceId::Buffer("ws_slab".to_owned())),
        "sub-sliced workspace must remain live across offset-0 overwrite"
    );
}
