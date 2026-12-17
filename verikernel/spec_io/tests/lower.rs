#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]
#![cfg(test)]

use verikernel_spec_io::{
    LaunchBinding, LaunchParam, LaunchShared, MathOp, NumericsMode, OpSpec, ParamSpec,
    lower_launch_to_core, lower_op_spec_to_core,
};
use verikernel_spec_model::{CoreOpKind, CoreParamKind};

const SPEC: &str = include_str!("../../corpus/sota_sm120a/tiled_gemm_bf16_mma/spec.json");
const LAUNCH: &str = include_str!("../../corpus/sota_sm120a/tiled_gemm_bf16_mma/launch.json");

#[test]
fn lower_op_spec_to_core_preserves_untransposed_rhs_and_absent_cast() {
    let mut spec = OpSpec::from_json_str(SPEC).unwrap();
    spec.math.pop();
    if let MathOp::Contract {
        out, transpose_rhs, ..
    } = &mut spec.math[0]
    {
        *out = "c".into();
        *transpose_rhs = false;
    }
    if let ParamSpec::Buffer { shape, .. } = &mut spec.params[1] {
        shape.swap(0, 1);
    }
    let (core, _) = lower_op_spec_to_core(&spec).unwrap();
    assert_eq!(
        core.op,
        CoreOpKind::Contract {
            lhs_buf: 0,
            rhs_buf: 1,
            out_buf: 2,
            m_dim: 1,
            n_dim: 2,
            k_dim: 0,
            transpose_rhs: false,
            out_cast: None,
        }
    );
    spec.numerics.mode = NumericsMode::ExactBitwise;
    assert!(lower_op_spec_to_core(&spec).is_err());
}

#[test]
fn lower_launch_to_core_binds_tensor_maps_in_entry_order() {
    let spec = OpSpec::from_json_str(SPEC).unwrap();
    let mut launch = LaunchBinding::from_json_str(LAUNCH).unwrap();
    let params: Vec<LaunchParam> = serde_json::from_str(
        r#"[
        {"name":"result", "kind":"tensor_map"}, {"name":"rhs", "kind":"tensor_map"},
        {"name":"lhs", "kind":"tensor_map"}, {"name":"extent", "kind":"u32"}
    ]"#,
    )
    .unwrap();
    let shared: Vec<LaunchShared> = serde_json::from_str(r#"[
        {"name":"smem_ab", "align":1024, "elem_kind":"b8", "elem_bytes":1, "count":0, "is_extern":true},
        {"name":"full_mb", "align":16, "elem_kind":"b64", "elem_bytes":8, "count":2, "is_extern":false},
        {"name":"empty_mb", "align":16, "elem_kind":"b64", "elem_bytes":8, "count":2, "is_extern":false}
    ]"#).unwrap();
    launch.arg_map.swap(0, 2);
    let (_, abi, ids) = lower_launch_to_core(&spec, &launch, &params, &shared, None).unwrap();
    assert_eq!(abi.params[0].name, b"result");
    assert_eq!(abi.params[0].kind, CoreParamKind::TensorMap { map_id: 0 });
    assert_eq!(ids.map_ids["tmap_c"], 0);
    assert_eq!(abi.tensor_maps[0].buf_id, ids.buf_ids["c"]);
    assert_eq!(abi.tensor_maps[2].buf_id, ids.buf_ids["a"]);
    launch.arg_map[0] = launch.arg_map[2].clone();
    assert!(lower_launch_to_core(&spec, &launch, &params, &shared, None).is_err());
}
