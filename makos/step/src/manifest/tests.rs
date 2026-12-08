use super::*;
use crate::builder::StepBuilder;
use crate::ir::{BatchRole, ErrorCategory, InputRole, OutputRole};
use crate::test_util::TestTempDir;

#[test]
fn toml_and_json_parse_and_materialize_identically() {
    let sha_a = "a".repeat(64);
    let sha_b = "b".repeat(64);

    let toml_src = format!(
        r#"
[modules.mod_a]
source = "kernels_a.cubin"
sha256 = "{sha_a}"
target_sm = "sm_120"

[modules.mod_b]
source = "libkernels_b.so"
sha256 = "{sha_b}"
kind = "nv_fatbin"
target_sm = "sm_120"

[ops.fused_op]
params = [
  {{ name = "inp", kind = "buffer", dtype = "bf16", access = "in" }},
  {{ name = "state_pool", kind = "state", access = "inout" }},
  {{ name = "out", kind = "buffer", dtype = "f32", access = "out" }},
  {{ name = "layer", kind = "scalar", dtype = "u32" }},
]

[ops.fused_op.scratch.tmp]
dtype = "f32"
size_bytes = {{ mul = ["var:n", "const:stride"] }}

[[ops.fused_op.launches]]
module = "mod_a"
entry = "stage_zero"
grid = [
  {{ ceil_div = [{{ mul = ["const:rows", "const:cols"] }}, 128] }},
  {{ add = ["const:q_heads", "const:kv_heads"] }},
  {{ clamp = {{ expr = "const:raw_z", start = 2, len = 5 }} }},
]
block = ["const:block_x", 1, 1]
shared_mem = {{ add = ["var:n", 64] }}
cluster = [2, 1, 1]
pdl = true
when = {{ var = "n", min = 1, max = "const:half_n" }}
args = [
  "param:inp",
  "scratch:tmp",
  "u32:var:n",
  "u32:const:cols",
  "u32:16",
  "f32:const:scale",
  "f32:0.25",
  "bf16:0x3f80",
  {{ param = {{ name = "state_pool", byte_offset = {{ mul = ["var:n", 4] }} }} }},
  {{ scratch = {{ name = "tmp", byte_offset = 64 }} }},
  {{ scalar = {{ dtype = "u32", expr = {{ ceil_div = ["var:n", "const:tile"] }} }} }},
  {{ scalar = {{ dtype = "u32", expr = {{ clamp = {{ expr = "var:n", start = 1, len = 8 }} }} }} }},
  {{ scalar = {{ dtype = "f32", expr = "const:scale" }} }},
  {{ scalar = {{ dtype = "f32", expr = "-1.5" }} }},
  {{ pack = {{ total_bytes = 16, fields = [
    {{ byte_offset = 0, width_bytes = 8, value = "param:out" }},
    {{ byte_offset = 8, width_bytes = 4, value = "param:layer" }},
    {{ byte_offset = 12, width_bytes = 4, value = "f32:const:scale" }},
  ] }} }},
  {{ tensormap = {{ base = "param:inp", dtype = "bf16", dims = ["const:cols", "const:rows"], box_dims = [64, 16], strides = ["const:row_stride"], swizzle = "b128" }} }},
]

[[ops.fused_op.launches]]
module = "mod_b"
entry = "stage_one"
grid = ["var:n", 1, 1]
block = [128, 1, 1]
when = {{ var = "n", min = "const:half_n_plus_1", max = "const:max_n" }}
args = [
  "param:out",
  "param:state_pool",
  "param:layer",
  {{ tensormap = {{ base = "scratch:tmp", dtype = "f32", dims = [64, 4], box_dims = [32, 4], strides = [256], swizzle = "b64" }} }},
  {{ tensormap = {{ base = "param:inp", dtype = "bf16", dims = [64, 4], box_dims = [32, 4], strides = [128], swizzle = "b32" }} }},
  {{ tensormap = {{ base = "param:inp", dtype = "bf16", dims = [64, 4], box_dims = [32, 4], strides = [128] }} }},
]

[ops.gemm_op]
params = [
  {{ name = "a", kind = "buffer", dtype = "bf16", access = "in" }},
  {{ name = "b", kind = "buffer", dtype = "bf16", access = "in" }},
  {{ name = "d", kind = "buffer", dtype = "f32", access = "out" }},
]
[[ops.gemm_op.launches]]
extern = {{ kind = "cublaslt_gemm", trans_b = true }}
args = ["param:a", "param:b", "param:d", "u32:var:n", "u32:const:cols", "u32:const:rows"]

[ops.comm_ops]
params = [
  {{ name = "buf", kind = "buffer", dtype = "bf16", access = "inout" }},
]
[[ops.comm_ops.launches]]
extern = {{ kind = "nccl_all_reduce", group = "tp" }}
args = ["param:buf"]
[[ops.comm_ops.launches]]
extern = {{ kind = "nccl_all_gather", group = "tp" }}
args = ["param:buf"]
[[ops.comm_ops.launches]]
extern = {{ kind = "nccl_reduce_scatter", group = "tp" }}
args = ["param:buf"]
[[ops.comm_ops.launches]]
extern = {{ kind = "nccl_all_to_all", group = "ep" }}
args = ["param:buf"]
"#
    );

    let toml_manifest =
        parse_op_manifest_toml(&toml_src, "test.toml").expect("TOML manifest must parse");
    let toml_rt_src = toml::to_string(&toml_manifest).expect("TOML compact serialize");
    let toml_rt_manifest = parse_op_manifest_toml(&toml_rt_src, "test_rt.toml")
        .expect("re-serialized compact TOML must parse");
    assert_eq!(toml_manifest, toml_rt_manifest);
    let toml_pretty_src = toml::to_string_pretty(&toml_manifest).expect("TOML pretty serialize");
    let toml_pretty_manifest = parse_op_manifest_toml(&toml_pretty_src, "test_pretty.toml")
        .expect("re-serialized pretty TOML must parse");
    assert_eq!(toml_manifest, toml_pretty_manifest);
    let json_src = serde_json::to_string_pretty(&toml_manifest).expect("JSON serialize");
    let json_manifest =
        parse_op_manifest_json(&json_src, "test.json").expect("JSON manifest must parse");
    assert_eq!(toml_manifest, json_manifest);

    let bindings = ManifestBindings::new()
        .u64("stride", 256)
        .u64("rows", 32)
        .u64("cols", 128)
        .u64("q_heads", 16)
        .u64("kv_heads", 8)
        .u64("raw_z", 10)
        .u32("block_x", 256)
        .u64("half_n", 16)
        .u64("half_n_plus_1", 17)
        .u64("max_n", 32)
        .u64("tile", 8)
        .u64("row_stride", 256)
        .f32("scale", 0.125);

    let mat_toml = toml_manifest
        .materialize(&bindings)
        .expect("TOML materialize must succeed");
    let mat_json = json_manifest
        .materialize(&bindings)
        .expect("JSON materialize must succeed");
    assert_eq!(mat_toml, mat_json);

    // Modules check.
    assert_eq!(mat_toml.modules.len(), 2);
    assert_eq!(mat_toml.modules["mod_a"].kind, ModuleKind::Cubin);
    assert_eq!(mat_toml.modules["mod_b"].kind, ModuleKind::NvFatbin);

    // Constant folding check on fused_op.launches[0].grid.
    let fused = &mat_toml.ops["fused_op"];
    assert_eq!(fused.params.len(), 4);
    assert_eq!(fused.params[3].access, ParamAccess::In);
    let l0 = &fused.implementation.launches[0];
    assert_eq!(
        l0.grid,
        [
            ScalarExpr::Const((32u64 * 128).div_ceil(128)), // 32
            ScalarExpr::Const(24),                          // 16 + 8
            ScalarExpr::Const(5),                           // (10 - 2).min(5)
        ]
    );
    assert_eq!(l0.block, [256, 1, 1]);
    assert_eq!(l0.shared_mem, ScalarExpr::var("n") + 64);
    assert_eq!(l0.cluster, Some([2, 1, 1]));
    assert!(l0.pdl);
    assert_eq!(
        l0.when,
        Some(WhenRange {
            var: "n".to_owned(),
            min: 1,
            max: 16,
        })
    );
    assert_eq!(l0.args[5], LaunchArg::const_f32(0.125));
    assert_eq!(l0.args[6], LaunchArg::const_f32(0.25));
    assert_eq!(
        l0.args[7],
        LaunchArg::Scalar {
            expr: ScalarExpr::Const(0x3f80),
            dtype: DType::BF16,
        }
    );
    assert_eq!(
        l0.args[8],
        LaunchArg::Param {
            name: "state_pool".to_owned(),
            byte_offset: ScalarExpr::var("n") * 4,
        }
    );
    assert_eq!(
        l0.args[10],
        LaunchArg::Scalar {
            expr: ScalarExpr::var("n").ceil_div(8),
            dtype: DType::U32,
        }
    );
    assert_eq!(
        l0.args[11],
        LaunchArg::Scalar {
            expr: ScalarExpr::var("n").clamp(1, 8),
            dtype: DType::U32,
        }
    );
    assert_eq!(l0.args[12], LaunchArg::const_f32(0.125));
    assert_eq!(l0.args[13], LaunchArg::const_f32(-1.5));
    assert!(matches!(l0.args[14], LaunchArg::Pack(_)));
    assert_eq!(
        l0.args[15],
        LaunchArg::TensorMap(TensorMapDecl {
            base: TensorMapBase::Param("inp".to_owned()),
            dtype: DType::BF16,
            dims: vec![128, 32],
            box_dims: vec![64, 16],
            strides: vec![256],
            swizzle: SwizzleMode::B128,
        })
    );

    // Check SwizzleModes on launch 1.
    let l1 = &fused.implementation.launches[1];
    assert!(matches!(
        l1.args[3],
        LaunchArg::TensorMap(TensorMapDecl {
            base: TensorMapBase::Scratch(_),
            swizzle: SwizzleMode::B64,
            ..
        })
    ));
    assert!(matches!(
        l1.args[4],
        LaunchArg::TensorMap(TensorMapDecl {
            swizzle: SwizzleMode::B32,
            ..
        })
    ));
    assert!(matches!(
        l1.args[5],
        LaunchArg::TensorMap(TensorMapDecl {
            swizzle: SwizzleMode::None,
            ..
        })
    ));

    // Extern defaults check.
    let gemm = &mat_toml.ops["gemm_op"];
    let gl = &gemm.implementation.launches[0];
    assert_eq!(
        gl.target,
        LaunchTarget::Extern(ExternOp::CublasLtGemm {
            trans_a: false,
            trans_b: true,
            accumulate: false,
        })
    );
    assert_eq!(
        gl.grid,
        [
            ScalarExpr::Const(1),
            ScalarExpr::Const(1),
            ScalarExpr::Const(1),
        ]
    );
    assert_eq!(gl.block, [1, 1, 1]);

    // Collective extern ops check.
    let comm = &mat_toml.ops["comm_ops"];
    assert_eq!(
        comm.implementation.launches[0].target,
        LaunchTarget::Extern(ExternOp::NcclAllReduce {
            group: "tp".to_owned()
        })
    );
    assert_eq!(
        comm.implementation.launches[1].target,
        LaunchTarget::Extern(ExternOp::NcclAllGather {
            group: "tp".to_owned()
        })
    );
    assert_eq!(
        comm.implementation.launches[2].target,
        LaunchTarget::Extern(ExternOp::NcclReduceScatter {
            group: "tp".to_owned()
        })
    );
    assert_eq!(
        comm.implementation.launches[3].target,
        LaunchTarget::Extern(ExternOp::NcclAllToAll {
            group: "ep".to_owned()
        })
    );

    // End-to-end static StepGraph verification using load_manifest + StepBuilder.
    let simple_manifest = parse_op_manifest_toml(
        &format!(
            r#"
[modules.step_mod]
source = "step.cubin"
sha256 = "{sha_a}"
target_sm = "sm_120"

[ops.copy_op]
params = [
  {{ name = "x", kind = "buffer", dtype = "u32", access = "in" }},
  {{ name = "y", kind = "buffer", dtype = "f32", access = "out" }},
]
[[ops.copy_op.launches]]
module = "step_mod"
entry = "copy_kernel"
grid = ["var:n", 1, 1]
block = [64, 1, 1]
args = ["param:x", "param:y", "u32:var:n"]
"#
        ),
        "simple.toml",
    )
    .unwrap()
    .materialize(&ManifestBindings::new())
    .unwrap();

    let verified = StepBuilder::new()
        .var("n", 16)
        .input_buf(
            "in_x",
            InputRole::TokenIds,
            DType::U32,
            ScalarExpr::var("n") * 4,
        )
        .output_buf(
            "out_y",
            OutputRole::Logits,
            DType::F32,
            ScalarExpr::var("n") * 4,
        )
        .load_manifest(simple_manifest)
        .step_program("main_step", true, Some(BatchRole::tokens("n")), |p| {
            p.call("copy_op", |c| c.bufs([("x", "in_x"), ("y", "out_y")]));
        })
        .verify()
        .expect("manifest-loaded StepGraph must pass static verification");
    assert_eq!(verified.graph().ops.len(), 1);
    assert_eq!(verified.graph().modules.len(), 1);
}

#[test]
fn materialize_op_selects_single_op_or_reports_missing() {
    let manifest = parse_op_manifest_toml(
        r#"
[ops.alpha]
params = [{ name = "x", kind = "buffer", dtype = "f32", access = "inout" }]
[[ops.alpha.launches]]
module = "m"
entry = "k_alpha"
grid = [1, 1, 1]
block = ["const:bx", 1, 1]
args = ["param:x"]

[ops.broken]
params = [{ name = "y", kind = "buffer", dtype = "f32", access = "out" }]
[[ops.broken.launches]]
module = "m"
entry = "k_broken"
grid = [1, 1, 1]
block = ["const:missing_bx", 1, 1]
args = ["param:y"]
"#,
        "partial.toml",
    )
    .unwrap();

    let bindings = ManifestBindings::new().u32("bx", 64);
    let op = manifest
        .materialize_op("alpha", &bindings)
        .expect("selective materialize_op must ignore unrelated ops");
    assert_eq!(op.implementation.launches[0].block, [64, 1, 1]);

    let missing = manifest
        .materialize_op("nonexistent", &bindings)
        .expect_err("missing op must return VerifyErrors");
    assert_eq!(missing.len(), 1);
    assert_eq!(missing.diagnostics[0].subject, "ops.nonexistent");
    assert_eq!(missing.diagnostics[0].category, ErrorCategory::Verify);
}

#[test]
fn rejects_unknown_fields_in_both_toml_and_json() {
    let cases = [
        (r#"unexpected = 1"#, r#"{"unexpected": 1}"#),
        (
            r#"[ops.a]
extra_op_field = true"#,
            r#"{"ops":{"a":{"extra_op_field":true}}}"#,
        ),
        (
            r#"[ops.a]
params = [{ name = "x", kind = "buffer", dtype = "f32", access = "in", typo = 1 }]"#,
            r#"{"ops":{"a":{"params":[{"name":"x","kind":"buffer","dtype":"f32","access":"in","typo":1}]}}}"#,
        ),
        (
            r#"[ops.a]
[[ops.a.launches]]
module = "m"
entry = "k"
unknown_launch_key = 1"#,
            r#"{"ops":{"a":{"launches":[{"module":"m","entry":"k","unknown_launch_key":1}]}}}"#,
        ),
        (
            r#"[ops.a]
[[ops.a.launches]]
extern = { kind = "cublaslt_gemm", group = "tp" }"#,
            r#"{"ops":{"a":{"launches":[{"extern":{"kind":"cublaslt_gemm","group":"tp"}}]}}}"#,
        ),
        (
            r#"[ops.a]
[[ops.a.launches]]
module = "m"
entry = "k"
grid = [{ clamp = { expr = "var:n", start = 0, len = 4, extra = 9 } }, 1, 1]
block = [1, 1, 1]"#,
            r#"{"ops":{"a":{"launches":[{"module":"m","entry":"k","grid":[{"clamp":{"expr":"var:n","start":0,"len":4,"extra":9}},1,1],"block":[1,1,1]}]}}}"#,
        ),
        (
            r#"[ops.a]
[[ops.a.launches]]
module = "m"
entry = "k"
grid = [{ mul = ["var:n", 2], extra = 1 }, 1, 1]
block = [1, 1, 1]"#,
            r#"{"ops":{"a":{"launches":[{"module":"m","entry":"k","grid":[{"mul":["var:n",2],"extra":1},1,1],"block":[1,1,1]}]}}}"#,
        ),
        (
            r#"[ops.a]
[[ops.a.launches]]
module = "m"
entry = "k"
grid = [1, 1, 1]
block = [1, 1, 1]
args = [{ unknown_arg = {} }]"#,
            r#"{"ops":{"a":{"launches":[{"module":"m","entry":"k","grid":[1,1,1],"block":[1,1,1],"args":[{"unknown_arg":{}}]}]}}}"#,
        ),
        (
            r#"[ops.a]
[[ops.a.launches]]
module = "m"
entry = "k"
grid = [1, 1, 1]
block = [1, 1, 1]
args = [{ param = { name = "x", bogus = 1 } }]"#,
            r#"{"ops":{"a":{"launches":[{"module":"m","entry":"k","grid":[1,1,1],"block":[1,1,1],"args":[{"param":{"name":"x","bogus":1}}]}]}}}"#,
        ),
    ];

    for (idx, (toml_str, json_str)) in cases.iter().enumerate() {
        let toml_err = parse_op_manifest_toml(toml_str, &format!("case_{idx}.toml"))
            .expect_err("unknown TOML field must be rejected");
        assert_eq!(toml_err.category, ErrorCategory::Verify);

        let json_err = parse_op_manifest_json(json_str, &format!("case_{idx}.json"))
            .expect_err("unknown JSON field must be rejected");
        assert_eq!(json_err.category, ErrorCategory::Verify);
    }
}

#[test]
fn collects_all_materialization_errors_in_single_pass() {
    let manifest = parse_op_manifest_toml(
        r#"
[modules.bad_mod]
source = ""
sha256 = "not-a-sha"
kind = "ptx"
target_sm = "sm_10"

[ops.empty_launches]
params = [
  { name = "", kind = "buffer", dtype = "f32", access = "in" },
  { name = "dup", kind = "buffer", dtype = "f32", access = "in" },
  { name = "dup", kind = "buffer", dtype = "f32", access = "in" },
  { name = "buf_missing", kind = "buffer" },
  { name = "state_typed", kind = "state", dtype = "f32", access = "in" },
  { name = "scalar_float", kind = "scalar", dtype = "f32", access = "out" },
  { name = "bad_kind", kind = "texture", access = "in" },
]

[ops.bad_launches]
params = [{ name = "x", kind = "buffer", dtype = "f32", access = "inout" }]

[[ops.bad_launches.launches]]
module = "m"
entry = "k"
extern = { kind = "cublaslt_gemm" }

[[ops.bad_launches.launches]]
module = "m"
entry = "k"

[[ops.bad_launches.launches]]
module = "m"
entry = "k"
grid = [
  { ceil_div = ["const:a", 0] },
  { mul = ["const:big_u64", 2] },
  { add = ["const:big_u64", 1] },
]
block = ["const:too_big_u32", "var:n", "const:missing_u64"]
cluster = ["const:too_big_u32", 1, 1]
when = { var = "", min = 0, max = 5 }
args = [
  "bogus",
  "param:",
  "scratch:a:b",
  "f32:var:n",
  "u32:const:missing_u64",
  "f32:const:missing_f32",
  "f32:const:a",
  "u32:const:some_f32",
  "u32:4294967296",
  "u32:-1",
  "f32:not_float",
  "fp8e4m3:1",
  { scalar = { dtype = "f32", expr = 1 } },
  { tensormap = { base = "bad:x", dtype = "bf16", dims = [64], box_dims = ["const:too_big_u32"], strides = [], swizzle = "b256" } },
]

[[ops.bad_launches.launches]]
extern = { kind = "nccl_all_reduce", group = "" }
when = { var = "n", min = 10, max = 5 }
"#,
        "errors.toml",
    )
    .expect("syntax is valid TOML; errors should be collected during materialize");

    let bindings = ManifestBindings::new()
        .u64("a", 8)
        .u64("big_u64", u64::MAX)
        .u64("too_big_u32", u64::from(u32::MAX) + 1)
        .f32("some_f32", 1.0);

    let errs = manifest
        .materialize(&bindings)
        .expect_err("invalid manifest must fail materialization");

    let subjects: Vec<&str> = errs
        .diagnostics
        .iter()
        .map(|d| d.subject.as_str())
        .collect();
    for expected in [
        "modules.bad_mod.source",
        "modules.bad_mod.sha256",
        "modules.bad_mod.target_sm",
        "modules.bad_mod.kind",
        "ops.empty_launches.params[0].name",
        "ops.empty_launches.params.dup",
        "ops.empty_launches.params.buf_missing.dtype",
        "ops.empty_launches.params.buf_missing.access",
        "ops.empty_launches.params.state_typed.dtype",
        "ops.empty_launches.params.scalar_float.dtype",
        "ops.empty_launches.params.scalar_float.access",
        "ops.empty_launches.params.bad_kind.kind",
        "ops.empty_launches.launches",
        "ops.bad_launches.launches[0].target",
        "ops.bad_launches.launches[1].grid",
        "ops.bad_launches.launches[1].block",
        "ops.bad_launches.launches[2].grid[0]",
        "ops.bad_launches.launches[2].grid[1]",
        "ops.bad_launches.launches[2].grid[2]",
        "ops.bad_launches.launches[2].block[0]",
        "ops.bad_launches.launches[2].block[1]",
        "ops.bad_launches.launches[2].block[2]",
        "ops.bad_launches.launches[2].cluster[0]",
        "ops.bad_launches.launches[2].when.var",
        "ops.bad_launches.launches[2].when",
        "ops.bad_launches.launches[2].args[0]",
        "ops.bad_launches.launches[2].args[12].scalar.expr",
        "ops.bad_launches.launches[2].args[13].tensormap.base",
        "ops.bad_launches.launches[2].args[13].tensormap.swizzle",
        "ops.bad_launches.launches[2].args[13].tensormap.box_dims[0]",
        "ops.bad_launches.launches[3].extern.group",
        "ops.bad_launches.launches[3].when",
    ] {
        assert!(
            subjects.contains(&expected),
            "expected diagnostic subject `{expected}` not found in {subjects:#?}"
        );
    }
    assert!(
        errs.diagnostics
            .iter()
            .all(|d| d.category == ErrorCategory::Verify)
    );
}

#[test]
fn load_op_manifest_handles_toml_json_extensions_and_missing_files() {
    let dir = TestTempDir::new("manifest");
    let toml_path = dir.write(
        "ops.toml",
        r#"
[ops.id]
params = [{ name = "x", kind = "buffer", dtype = "f32", access = "inout" }]
[[ops.id.launches]]
module = "m"
entry = "k"
grid = [1, 1, 1]
block = [1, 1, 1]
args = ["param:x"]
"#,
    );
    let m_toml = load_op_manifest(&toml_path).expect("load .toml");
    let json_path = dir.write("ops.json", &serde_json::to_string(&m_toml).unwrap());
    let m_json = load_op_manifest(&json_path).expect("load .json");
    assert_eq!(m_toml, m_json);

    let yaml_path = dir.write("ops.yaml", "ops: {}");
    let ext_err = load_op_manifest(&yaml_path).expect_err("unsupported extension must fail");
    assert_eq!(ext_err.category, ErrorCategory::Verify);

    let no_ext_path = dir.write("ops", "{}");
    let no_ext_err = load_op_manifest(&no_ext_path).expect_err("missing extension must fail");
    assert_eq!(no_ext_err.category, ErrorCategory::Verify);

    let missing_toml = dir.join("missing.toml");
    let io_err = load_op_manifest(&missing_toml).expect_err("missing file must fail");
    assert_eq!(io_err.category, ErrorCategory::CallerApi);

    let missing_json = dir.join("missing.json");
    let io_err_json = load_op_manifest(&missing_json).expect_err("missing json file must fail");
    assert_eq!(io_err_json.category, ErrorCategory::CallerApi);
}

#[test]
fn handles_u64_max_in_json_folded_scalar_overflow_and_dynamic_div_zero() {
    let json_u64_max = r#"{
      "ops": {
        "edge": {
          "params": [{"name": "x", "kind": "buffer", "dtype": "u64", "access": "inout"}],
          "launches": [{
            "module": "m",
            "entry": "k",
            "grid": [1, 1, 1],
            "block": [1, 1, 1],
            "args": [
              "param:x",
              {"scalar": {"dtype": "u64", "expr": 18446744073709551615}}
            ]
          }]
        }
      }
    }"#;
    let mat = parse_op_manifest_json(json_u64_max, "u64max.json")
        .expect("u64::MAX must parse in JSON")
        .materialize(&ManifestBindings::new())
        .expect("u64::MAX must materialize for u64 scalar");
    assert_eq!(
        mat.ops["edge"].implementation.launches[0].args[1],
        LaunchArg::Scalar {
            expr: ScalarExpr::Const(u64::MAX),
            dtype: DType::U64,
        }
    );

    let bad = parse_op_manifest_toml(
        r#"
[ops.edge_bad]
params = [{ name = "x", kind = "buffer", dtype = "f32", access = "inout" }]
[[ops.edge_bad.launches]]
module = "m"
entry = "k"
grid = [{ ceil_div = ["var:n", 0] }, 1, 1]
block = [1, 1, 1]
args = [
  "param:x",
  { scalar = { dtype = "u32", expr = { mul = ["const:half_max", 4] } } },
  "i32:2147483648",
]
"#,
        "edge_bad.toml",
    )
    .unwrap();
    let errs = bad
        .materialize(&ManifestBindings::new().u64("half_max", u64::from(u32::MAX)))
        .expect_err("dynamic div-by-zero and folded u32/i32 range overflow must fail");
    let subjects: Vec<&str> = errs
        .diagnostics
        .iter()
        .map(|d| d.subject.as_str())
        .collect();
    assert!(subjects.contains(&"ops.edge_bad.launches[0].grid[0]"));
    assert!(subjects.contains(&"ops.edge_bad.launches[0].args[1].scalar.expr"));
    assert!(subjects.contains(&"ops.edge_bad.launches[0].args[2]"));
}

#[test]
fn rejects_whitespace_smuggling_non_finite_f32_and_plus_literals_while_accepting_neg_zero_and_structured_bf16()
 {
    let valid = parse_op_manifest_toml(
        r#"
[ops.valid_edges]
params = [{ name = "x", kind = "buffer", dtype = "bf16", access = "in" }]
[[ops.valid_edges.launches]]
module = "m"
entry = "k"
grid = [1, 1, 1]
block = [1, 1, 1]
args = [
  "param:x",
  "f32:-0.0",
  "f32:const:neg_zero",
  "bf16:0x3f80",
  { scalar = { dtype = "bf16", expr = "0x3f80" } },
  { scalar = { dtype = "f16", expr = "15360" } },
  { scalar = { dtype = "f16", expr = 15360 } },
]
"#,
        "valid_edges.toml",
    )
    .unwrap();
    let mat = valid
        .materialize(&ManifestBindings::new().f32("neg_zero", -0.0))
        .expect("finite -0.0 and structured bf16/f16 hex/decimal strings must materialize");
    let args = &mat.ops["valid_edges"].implementation.launches[0].args;
    assert_eq!(
        args[1],
        LaunchArg::Scalar {
            expr: ScalarExpr::Const(0x8000_0000),
            dtype: DType::F32,
        }
    );
    assert_eq!(args[2], args[1]);
    assert_eq!(args[3], args[4]);
    assert_eq!(args[5], args[6]);

    let invalid = parse_op_manifest_toml(
        r#"
[modules.bad_kind_ws]
source = "a.cubin"
sha256 = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
kind = " cubin "
target_sm = "sm_120"

[ops.bad_ws_and_literals]
params = [
  { name = "p0", kind = " buffer ", dtype = "f32", access = "in" },
  { name = "p1", kind = "buffer", dtype = " f32 ", access = " in " },
]
[[ops.bad_ws_and_literals.launches]]
module = "m"
entry = "k"
grid = [1, 1, 1]
block = [1, 1, 1]
args = [
  " f32 :1.0",
  " u32 :var:n",
  "param: p0",
  "scratch: tmp",
  "u32:var: n",
  "u32:const: c",
  "u32:0x+10",
  "u32:+10",
  "f32:NaN",
  "f32:inf",
  "f32:-inf",
  "f32:const:bad_nan",
  "f32:const:bad_inf",
  { scalar = { dtype = "f32", expr = "NaN" } },
  { scalar = { dtype = "bf16", expr = "var:n" } },
  { tensormap = { base = "param: p0", dtype = "bf16", dims = [64], box_dims = [32], strides = [], swizzle = " b128 " } },
]
"#,
        "bad_ws_and_literals.toml",
    )
    .unwrap();
    let errs = invalid
        .materialize(
            &ManifestBindings::new()
                .u64("c", 1)
                .f32("bad_nan", f32::NAN)
                .f32("bad_inf", f32::INFINITY),
        )
        .expect_err("whitespace smuggling, + literals, and non-finite f32 must fail");
    let subjects: Vec<&str> = errs
        .diagnostics
        .iter()
        .map(|d| d.subject.as_str())
        .collect();
    for expected in [
        "modules.bad_kind_ws.kind",
        "ops.bad_ws_and_literals.params.p0.kind",
        "ops.bad_ws_and_literals.params.p1.dtype",
        "ops.bad_ws_and_literals.params.p1.access",
        "ops.bad_ws_and_literals.launches[0].args[0]",
        "ops.bad_ws_and_literals.launches[0].args[1]",
        "ops.bad_ws_and_literals.launches[0].args[2]",
        "ops.bad_ws_and_literals.launches[0].args[3]",
        "ops.bad_ws_and_literals.launches[0].args[4]",
        "ops.bad_ws_and_literals.launches[0].args[5]",
        "ops.bad_ws_and_literals.launches[0].args[6]",
        "ops.bad_ws_and_literals.launches[0].args[7]",
        "ops.bad_ws_and_literals.launches[0].args[8]",
        "ops.bad_ws_and_literals.launches[0].args[9]",
        "ops.bad_ws_and_literals.launches[0].args[10]",
        "ops.bad_ws_and_literals.launches[0].args[11]",
        "ops.bad_ws_and_literals.launches[0].args[12]",
        "ops.bad_ws_and_literals.launches[0].args[13].scalar.expr",
        "ops.bad_ws_and_literals.launches[0].args[14].scalar.expr",
        "ops.bad_ws_and_literals.launches[0].args[15].tensormap.base",
        "ops.bad_ws_and_literals.launches[0].args[15].tensormap.swizzle",
    ] {
        assert!(
            subjects.contains(&expected),
            "expected diagnostic `{expected}` not found in {subjects:#?}"
        );
    }
}

#[test]
fn reports_empty_keys_and_all_partial_or_conflicting_launch_target_errors_in_single_pass() {
    let empty_keys = parse_op_manifest_json(
        r#"{
          "modules": {"": {"source": "a.cubin", "sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", "target_sm": "sm_120"}},
          "ops": {
            "": {
              "params": [{"name": "x", "kind": "buffer", "dtype": "f32", "access": "in"}],
              "scratch": {"": {"dtype": "f32", "size_bytes": 64}},
              "launches": [
                {"module": "", "grid": [1, 1, 1], "block": [1, 1, 1], "args": ["param:x"]},
                {"entry": "", "grid": [1, 1, 1], "block": [1, 1, 1], "args": ["param:x"]},
                {"module": "", "entry": "", "extern": {"kind": "nccl_all_reduce", "group": ""}, "args": ["param:x"]}
              ]
            }
          }
        }"#,
        "empty_and_partial.json",
    )
    .unwrap();
    let errs = empty_keys
        .materialize(&ManifestBindings::new())
        .expect_err("empty keys and partial/conflicting launch targets must fail");
    let subjects: Vec<&str> = errs
        .diagnostics
        .iter()
        .map(|d| d.subject.as_str())
        .collect();
    for expected in [
        "modules.<empty>",
        "ops.<empty>",
        "ops.<empty>.scratch.<empty>",
        "ops.<empty>.launches[0].module",
        "ops.<empty>.launches[0].entry",
        "ops.<empty>.launches[1].module",
        "ops.<empty>.launches[1].entry",
        "ops.<empty>.launches[2].module",
        "ops.<empty>.launches[2].entry",
        "ops.<empty>.launches[2].extern.group",
        "ops.<empty>.launches[2].target",
    ] {
        assert!(
            subjects.contains(&expected),
            "expected diagnostic `{expected}` not found in {subjects:#?}"
        );
    }

    let missing_empty = OpManifest::default()
        .materialize_op("", &ManifestBindings::new())
        .expect_err("missing empty op name must fail");
    assert_eq!(missing_empty.diagnostics[0].subject, "ops.<empty>");
}
