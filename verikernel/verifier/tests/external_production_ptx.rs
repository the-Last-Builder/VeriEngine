#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]

mod common;

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::process::Command;
use std::sync::OnceLock;

use verikernel::hw_numerics::{bf16_to_f32, f16_to_f32};
use verikernel::ptx::parse_ptx;
use verikernel::sim::simulate_grid_with_spec;
use verikernel::smt::SolverMode;
use verikernel::spec::{
    BufferAccess, DimBound, LaunchBinding, NumericsMode, NumericsPolicy, OpSpec, ParamSpec,
    PointwiseOp, SpecDType, TensorNode, ValueRange, eval_op_spec,
};
use verikernel::verify::{Domain, DomainStatus, Verdict, VerifyConfig, verify_ptx};

fn compile_sm120_nvcc_baselines_ptx() -> &'static str {
    static CACHED_PTX: OnceLock<String> = OnceLock::new();
    CACHED_PTX
        .get_or_init(|| {
            let cu_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../scripts/sm120_nvcc_baselines.cu");
            assert!(
                cu_path.exists(),
                "missing CUDA baseline file `{}`",
                cu_path.display()
            );
            let tmp_dir =
                std::env::temp_dir().join(format!("vk_ext_nvcc_ptx_{}", std::process::id()));
            std::fs::create_dir_all(&tmp_dir).expect("mkdir temp nvcc dir");
            let ptx_path = tmp_dir.join("sm120_nvcc_baselines.ptx");

            let out = Command::new("nvcc")
                .args(["-O3", "-arch=sm_120a", "--ptx", "-o"])
                .arg(&ptx_path)
                .arg(&cu_path)
                .output()
                .expect("nvcc must be installed in verification container (never silently skip)");
            let stderr = String::from_utf8_lossy(&out.stderr);
            assert!(
                out.status.success(),
                "nvcc -O3 -arch=sm_120a --ptx failed:\n{stderr}"
            );
            let ptx = std::fs::read_to_string(&ptx_path).expect("read nvcc-generated PTX");
            let _ = std::fs::remove_dir_all(&tmp_dir);
            ptx
        })
        .as_str()
}

fn nvcc_launch_for_flagship(spec: &OpSpec, mut launch: LaunchBinding) -> LaunchBinding {
    // nvcc emits mangled positional parameter names (`<entry>_param_0`, ...); map positionally
    // to `OpSpec.params` in exact declaration order.
    launch.arg_map = spec
        .params
        .iter()
        .map(|p| match p {
            ParamSpec::Buffer { name, .. } | ParamSpec::Scalar { name, .. } => name.clone(),
        })
        .collect();
    launch
}

fn verify_nvcc_sim_parity(name: &str, ptx: &str, spec: &OpSpec, launch: &LaunchBinding) {
    let module = parse_ptx(ptx).unwrap_or_else(|e| panic!("parse nvcc `{name}`: {e:?}"));
    let fixture = common::synthesize_flagship_inputs(name, spec, launch);

    let expected = eval_op_spec(spec, &fixture.concrete)
        .unwrap_or_else(|e| panic!("eval_op_spec failed for nvcc `{name}`: {e}"));
    let sim_out = simulate_grid_with_spec(
        &module,
        spec,
        launch,
        &fixture.concrete.dims,
        &fixture.sim_cfg,
    )
    .unwrap_or_else(|e| panic!("simulate_grid_with_spec failed for nvcc `{name}`: {e}"));

    for p in &spec.params {
        if let ParamSpec::Buffer {
            name: bname,
            dtype,
            access,
            null_slot_protected,
            ..
        } = p
            && matches!(access, BufferAccess::Out | BufferAccess::InOut)
        {
            let got_bytes = sim_out
                .buffers
                .get(bname)
                .unwrap_or_else(|| panic!("missing output `{bname}` in nvcc `{name}`"));
            if *null_slot_protected
                && let Some((ref ns_name, ref orig_slot0)) = fixture.initial_null_slot_bytes
                && ns_name == bname
            {
                assert_eq!(
                    &got_bytes[..orig_slot0.len()],
                    orig_slot0.as_slice(),
                    "null slot 0 of `{bname}` was mutated in nvcc `{name}`!"
                );
            }
            let Some(exp_vals) = expected.get(bname) else {
                continue;
            };
            let tol = match dtype {
                SpecDType::F32 => 5e-4_f64,
                SpecDType::Bf16 | SpecDType::F16 => 2e-2_f64,
                other => panic!("unsupported output dtype `{other:?}` in nvcc `{name}`"),
            };
            let elem_b = dtype.elem_bytes() as usize;
            assert_eq!(got_bytes.len(), exp_vals.len() * elem_b);
            for (idx, &exp) in exp_vals.iter().enumerate() {
                let got = match dtype {
                    SpecDType::F32 => f64::from(f32::from_le_bytes([
                        got_bytes[idx * 4],
                        got_bytes[idx * 4 + 1],
                        got_bytes[idx * 4 + 2],
                        got_bytes[idx * 4 + 3],
                    ])),
                    SpecDType::Bf16 => f64::from(bf16_to_f32(u16::from_le_bytes([
                        got_bytes[idx * 2],
                        got_bytes[idx * 2 + 1],
                    ]))),
                    SpecDType::F16 => f64::from(f16_to_f32(u16::from_le_bytes([
                        got_bytes[idx * 2],
                        got_bytes[idx * 2 + 1],
                    ]))),
                    other => panic!("unsupported output dtype `{other:?}` in nvcc `{name}`"),
                };
                let diff = (got - exp).abs();
                assert!(
                    diff <= tol * (1.0 + exp.abs()),
                    "nvcc `{name}` `{bname}`[{idx}] mismatch: sim={got}, spec={exp}, diff={diff}"
                );
            }
        }
    }
}

#[test]
fn live_nvcc_o3_production_ptx_passes_dual_smt_and_sim_parity() {
    let nvcc_ptx = compile_sm120_nvcc_baselines_ptx();

    let same_isa_nvcc = [
        "residual_rmsnorm_bf16",
        "causal_conv1d_pdl",
        "decode_gemv_bf16_pdl",
        "cluster_decode_gemv_dsmem",
        "online_softmax_swa_attn_bf16",
    ];
    let scalar_cuda_ref = [
        "tiled_gemm_bf16",
        "block_scaled_gemm_nvfp4",
        "block_scaled_gemm_mxfp8",
    ];

    let full_cfg = VerifyConfig::all_domains(SolverMode::Dual);
    let mut struct_cfg = VerifyConfig::with_domains(
        SolverMode::Dual,
        [Domain::Contract, Domain::Memory, Domain::Sync],
    );
    struct_cfg.timeout_ms = 15_000;

    for name in same_isa_nvcc {
        let (_, _, spec, raw_launch) = common::load_flagship_artifacts(name);
        let launch = nvcc_launch_for_flagship(&spec, raw_launch);

        let report = verify_ptx(nvcc_ptx, &spec, &launch, &full_cfg);
        assert_eq!(
            report.verdict,
            Verdict::Pass,
            "live nvcc -O3 `{name}` failed full 5-domain Dual SMT:\nfailures={:#?}",
            report.failures
        );
        verify_nvcc_sim_parity(name, nvcc_ptx, &spec, &launch);
    }

    for name in scalar_cuda_ref {
        let (_, _, spec, raw_launch) = common::load_flagship_artifacts(name);
        let launch = nvcc_launch_for_flagship(&spec, raw_launch);

        let report = verify_ptx(nvcc_ptx, &spec, &launch, &struct_cfg);
        assert_eq!(
            report.verdict,
            Verdict::Pass,
            "live nvcc -O3 `{name}` failed structural safety Dual SMT:\nfailures={:#?}",
            report.failures
        );
    }
}

fn flattened_3d_staged_loop_fixture() -> (String, OpSpec, LaunchBinding) {
    let ptx = "\
.version 8.7
.target sm_120a
.address_size 64
.visible .entry k_flat3d_staged(.param .u64 x, .param .u64 y, .param .u32 batches)
{
    .shared .align 128 .b8 s_buf[1024];
    .reg .pred %p<3>;
    .reg .b32 %r<10>;
    .reg .b64 %rd<8>;
    .reg .f32 %f<4>;
    ld.param.u64 %rd0, [x];
    ld.param.u64 %rd1, [y];
    ld.param.u32 %r0, [batches];
    mov.u32 %r1, %ctaid.x;
    setp.ge.u32 %p0, %r1, %r0;
    @%p0 bra L_DONE;
    mov.u32 %r2, %tid.x;
    mad.lo.u32 %r3, %r1, 128, %r2;
    mul.wide.u32 %rd2, %r3, 4;
    add.u64 %rd3, %rd0, %rd2;
    add.u64 %rd4, %rd1, %rd2;
    ld.global.f32 %f0, [%rd3];
    mov.u32 %r4, s_buf;
    shl.b32 %r5, %r2, 2;
    mov.u32 %r6, 0;
L_STAGE_LOOP:
    setp.lt.u32 %p1, %r6, 2;
    @!%p1 bra L_STAGE_DONE;
    shl.b32 %r7, %r6, 9;
    add.u32 %r8, %r4, %r7;
    add.u32 %r9, %r8, %r5;
    st.shared.f32 [%r9], %f0;
    bar.sync 0;
    ld.shared.f32 %f1, [%r9];
    bar.sync 0;
    add.u32 %r6, %r6, 1;
    bra L_STAGE_LOOP;
L_STAGE_DONE:
    neg.f32 %f2, %f0;
    st.global.f32 [%rd4], %f2;
L_DONE:
    ret;
}
"
    .to_string();

    let mut dims = BTreeMap::new();
    dims.insert(
        "B".to_string(),
        DimBound {
            min: Some(1),
            max: Some(64),
            eq: None,
            multiple_of: None,
        },
    );
    dims.insert(
        "H".to_string(),
        DimBound {
            min: Some(4),
            max: Some(4),
            eq: Some(4),
            multiple_of: None,
        },
    );
    dims.insert(
        "W".to_string(),
        DimBound {
            min: Some(32),
            max: Some(32),
            eq: Some(32),
            multiple_of: None,
        },
    );

    let spec = OpSpec {
        op_name: "flat3d_staged_neg_f32".to_string(),
        dims,
        params: vec![
            ParamSpec::Buffer {
                name: "x".to_string(),
                dtype: SpecDType::F32,
                shape: vec!["B".to_string(), "H".to_string(), "W".to_string()],
                access: BufferAccess::In,
                null_slot_protected: false,
                elem_invariant: None,
                value_range: Some(ValueRange {
                    min: -8.0,
                    max: 8.0,
                }),
                tolerance: None,
            },
            ParamSpec::Buffer {
                name: "y".to_string(),
                dtype: SpecDType::F32,
                shape: vec!["B".to_string(), "H".to_string(), "W".to_string()],
                access: BufferAccess::Out,
                null_slot_protected: false,
                elem_invariant: None,
                value_range: None,
                tolerance: None,
            },
            ParamSpec::Scalar {
                name: "batches".to_string(),
                dtype: SpecDType::U32,
                binds_dim: Some("B".to_string()),
                positive: true,
                value_range: None,
            },
        ],
        numerics: NumericsPolicy {
            mode: NumericsMode::ExactBitwise,
            min_acc_dtype: SpecDType::F32,
            require_finite: true,
            tolerance: None,
        },
        math: vec![TensorNode::Pointwise {
            out: "y".to_string(),
            func: PointwiseOp::Neg,
            inputs: vec!["x".to_string()],
            const_f64: None,
        }],
    };
    let launch = LaunchBinding {
        entry: "k_flat3d_staged".to_string(),
        target_sm: "sm_120a".to_string(),
        cuda_minor_version: 130,
        block: [128, 1, 1],
        grid: ["B".into(), "1".into(), "1".into()],
        static_smem_bytes: 1024,
        dynamic_smem_bytes: 0,
        max_smem_limit: 98_304,
        cluster_ctas: 1,
        non_portable_cluster_optin: false,
        pdl: false,
        pdl_dependent: Vec::new(),
        arg_map: vec!["x".into(), "y".into(), "batches".into()],
        tensor_maps: BTreeMap::new(),
        multi_gpu: None,
    };
    (ptx, spec, launch)
}

#[test]
fn flattened_3d_constant_stride_kernel_verifies_automatically_without_hints() {
    let (ptx, spec, launch) = flattened_3d_staged_loop_fixture();

    // 1. Flattened `128 * ctaid.x + tid.x` over `[B, 4, 32]` is split automatically via
    //    Euclidean `div_mod_const` across constant inner dims and passes all 5 domains under
    //    `SolverMode::Dual` with zero hints.
    let rep = verify_ptx(
        &ptx,
        &spec,
        &launch,
        &VerifyConfig::all_domains(SolverMode::Dual),
    );
    assert_eq!(
        rep.verdict,
        Verdict::Pass,
        "flattened 3D kernel must verify automatically across all 5 domains:\nfailures={:#?}",
        rep.failures
    );

    // 2. Negative gate: shifting the flattened element index by +1 causes an OOB access in
    //    the innermost dimension and must fail in `Domain::Memory` with a concrete witness.
    let oob_ptx = ptx.replace(
        "mad.lo.u32 %r3, %r1, 128, %r2;",
        "mad.lo.u32 %r3, %r1, 128, %r2;\n    add.u32 %r3, %r3, 1;",
    );
    assert_ne!(oob_ptx, ptx);
    let oob_rep = verify_ptx(
        &oob_ptx,
        &spec,
        &launch,
        &VerifyConfig::all_domains(SolverMode::Dual),
    );
    assert_eq!(
        oob_rep.verdict,
        Verdict::Fail,
        "shifted flattened 3D kernel must fail OOB"
    );
    assert_eq!(oob_rep.domain_status(Domain::Memory), DomainStatus::Fail);
    assert!(
        oob_rep
            .failures
            .iter()
            .any(|d| d.domain == Domain::Memory && !d.witness.is_empty()),
        "OOB flattened 3D kernel must carry a concrete witness: {:#?}",
        oob_rep.failures
    );
}

fn mutate_first_matching_line(
    ptx: &str,
    entry_name: &str,
    predicate: impl Fn(&str) -> bool,
    transform: impl Fn(&str) -> String,
    label: &str,
) -> String {
    let mut in_entry = false;
    let mut mutated = false;
    let mut out = Vec::new();
    for line in ptx.lines() {
        if line.contains(".entry") && line.contains(entry_name) {
            in_entry = true;
        }
        if in_entry && !mutated && predicate(line) {
            out.push(transform(line));
            mutated = true;
            continue;
        }
        if in_entry && line.trim() == "}" {
            in_entry = false;
        }
        out.push(line.to_string());
    }
    assert!(
        mutated,
        "mutation `{label}` could not find target instruction in `{entry_name}`"
    );
    out.join("\n") + "\n"
}

#[test]
fn mutated_nvcc_o3_production_ptx_produces_domain_defect_witnesses() {
    let nvcc_ptx = compile_sm120_nvcc_baselines_ptx();
    let full_cfg = VerifyConfig::all_domains(SolverMode::Dual);

    // 1. Memory defect: shift `st.global` address in `residual_rmsnorm_bf16` out of bounds by +65536B.
    {
        let (_, _, spec, raw_launch) = common::load_flagship_artifacts("residual_rmsnorm_bf16");
        let launch = nvcc_launch_for_flagship(&spec, raw_launch);
        let bad_ptx = mutate_first_matching_line(
            nvcc_ptx,
            "residual_rmsnorm_bf16",
            |l| l.contains("st.global."),
            |l| l.replacen("],", "+65536],", 1),
            "nvcc_oob_store",
        );
        let rep = verify_ptx(&bad_ptx, &spec, &launch, &full_cfg);
        assert_eq!(rep.verdict, Verdict::Fail, "nvcc OOB store must FAIL");
        assert_eq!(
            rep.domain_status(Domain::Memory),
            DomainStatus::Fail,
            "nvcc OOB store must fail Domain::Memory: {rep:#?}"
        );
    }

    // 2. Sync defect: strip `.sync` from `shfl.sync` in `residual_rmsnorm_bf16` (non-sync warp
    //    shuffle forbidden on Blackwell ITS -> Domain::Sync) and verify missing `griddepcontrol.wait`
    //    in `decode_gemv_bf16_pdl` fails Domain::Contract.
    {
        let (_, _, spec, raw_launch) = common::load_flagship_artifacts("residual_rmsnorm_bf16");
        let launch = nvcc_launch_for_flagship(&spec, raw_launch);
        let bad_ptx = mutate_first_matching_line(
            nvcc_ptx,
            "residual_rmsnorm_bf16",
            |l| l.contains("shfl.sync."),
            |l| l.replacen("shfl.sync.", "shfl.", 1),
            "nvcc_non_sync_shfl",
        );
        let rep = verify_ptx(&bad_ptx, &spec, &launch, &full_cfg);
        assert_eq!(rep.verdict, Verdict::Fail, "nvcc non-sync shfl must FAIL");
        assert_eq!(
            rep.domain_status(Domain::Sync),
            DomainStatus::Fail,
            "nvcc non-sync shfl must fail Domain::Sync: {rep:#?}"
        );
    }
    {
        let (_, _, spec, raw_launch) = common::load_flagship_artifacts("decode_gemv_bf16_pdl");
        let launch = nvcc_launch_for_flagship(&spec, raw_launch);
        let bad_ptx = mutate_first_matching_line(
            nvcc_ptx,
            "decode_gemv_bf16_pdl",
            |l| l.contains("griddepcontrol.wait"),
            |_| "    // deleted griddepcontrol.wait".to_string(),
            "nvcc_missing_pdl_wait",
        );
        let rep = verify_ptx(&bad_ptx, &spec, &launch, &full_cfg);
        assert_eq!(
            rep.verdict,
            Verdict::Fail,
            "nvcc missing PDL wait must FAIL"
        );
        assert_eq!(
            rep.domain_status(Domain::Contract),
            DomainStatus::Fail,
            "nvcc missing PDL wait must fail Domain::Contract: {rep:#?}"
        );
    }

    // 3. Functional defect: mutate RMSNorm epsilon `1e-6f` (`0f358637BD`) -> `1e-2f` (`0f3C23D70A`).
    let eps_1e6 = format!("0f{:08X}", 1e-6_f32.to_bits());
    {
        let (_, _, spec, raw_launch) = common::load_flagship_artifacts("residual_rmsnorm_bf16");
        let launch = nvcc_launch_for_flagship(&spec, raw_launch);
        let bad_ptx = mutate_first_matching_line(
            nvcc_ptx,
            "residual_rmsnorm_bf16",
            |l| l.contains(&eps_1e6),
            |l| l.replacen(&eps_1e6, "0f3C23D70A", 1),
            "nvcc_wrong_rmsnorm_eps",
        );
        let rep = verify_ptx(&bad_ptx, &spec, &launch, &full_cfg);
        assert_eq!(
            rep.verdict,
            Verdict::Fail,
            "nvcc wrong RMSNorm eps must FAIL"
        );
        assert_eq!(
            rep.domain_status(Domain::Functional),
            DomainStatus::Fail,
            "nvcc wrong RMSNorm eps must fail Domain::Functional: {rep:#?}"
        );
    }

    // 4. Numerics defect: mutate RMSNorm epsilon `1e-6f` -> `0.0f` (`0f00000000`), creating an
    //    unprotected `rsqrt(0.0) = +Inf` finiteness hazard.
    {
        let (_, _, spec, raw_launch) = common::load_flagship_artifacts("residual_rmsnorm_bf16");
        let launch = nvcc_launch_for_flagship(&spec, raw_launch);
        let bad_ptx = mutate_first_matching_line(
            nvcc_ptx,
            "residual_rmsnorm_bf16",
            |l| l.contains(&eps_1e6),
            |l| l.replacen(&eps_1e6, "0f00000000", 1),
            "nvcc_zero_rmsnorm_eps",
        );
        let rep = verify_ptx(&bad_ptx, &spec, &launch, &full_cfg);
        assert_eq!(
            rep.verdict,
            Verdict::Fail,
            "nvcc zero RMSNorm eps must FAIL"
        );
        assert_eq!(
            rep.domain_status(Domain::Numerics),
            DomainStatus::Fail,
            "nvcc zero RMSNorm eps must fail Domain::Numerics: {rep:#?}"
        );
    }
}
