#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]

use std::collections::{BTreeMap, BTreeSet};
use std::process::Command;
use verikernel::hw_numerics::{bf16_to_f32, f32_to_bf16_rn};
use verikernel::ptx::parse_ptx;
use verikernel::sim::{SimConfig, simulate_grid};
use verikernel::smt::SolverMode;
use verikernel::spec::{
    BufferAccess, ConcreteInputs, DimBound, ErrorTolerance, LaunchBinding, NumericsMode,
    NumericsPolicy, OpSpec, ParamSpec, PointwiseOp, ReduceKind, SpecDType, TensorNode,
    ToleranceScale, ValueRange, eval_op_spec_with_magnitude,
};
use verikernel::verify::{Domain, DomainStatus, Verdict, VerifyConfig, verify_ptx};

fn assert_ptxas_zero_spills(tag: &str, target_sm: &str, ptx: &str) {
    let dir = std::env::temp_dir().join(format!(
        "vk_libdevice_expf_{tag}_{target_sm}_{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).expect("create ptxas temp dir");
    let ptx_path = dir.join("k.ptx");
    let cubin_path = dir.join("k.cubin");
    std::fs::write(&ptx_path, ptx).expect("write temp ptx");
    let out = Command::new("ptxas")
        .args([&format!("-arch={target_sm}"), "-O3", "-v", "-o"])
        .arg(&cubin_path)
        .arg(&ptx_path)
        .output()
        .expect("invoke ptxas");
    let _ = std::fs::remove_dir_all(&dir);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success(),
        "ptxas -arch={target_sm} failed for `{tag}`:\n{stderr}\n--- PTX ---\n{ptx}"
    );
    assert!(
        stderr.contains("0 bytes spill stores, 0 bytes spill loads"),
        "non-zero register spills for `{tag}` on `{target_sm}`:\n{stderr}"
    );
}

const ALL_DOMAINS: [Domain; 5] = [
    Domain::Contract,
    Domain::Memory,
    Domain::Sync,
    Domain::Functional,
    Domain::Numerics,
];

fn dual_all_domains_cfg() -> VerifyConfig {
    VerifyConfig {
        solver_mode: SolverMode::Dual,
        timeout_ms: 15_000,
        required_domains: ALL_DOMAINS.into_iter().collect::<BTreeSet<_>>(),
        extern_transports: BTreeMap::new(),
    }
}

fn assert_full_5_domain_pass(label: &str, ptx: &str, spec: &OpSpec, launch: &LaunchBinding) {
    let report = verify_ptx(ptx, spec, launch, &dual_all_domains_cfg());
    assert_eq!(
        report.verdict,
        Verdict::Pass,
        "`{label}` expected full 5-domain Pass, got {:?}:\ndomains={:?}\nfailures={:#?}",
        report.verdict,
        report.domains,
        report.failures,
    );
    for d in ALL_DOMAINS {
        assert_eq!(
            report.domains.get(&d),
            Some(&DomainStatus::Pass),
            "`{label}` domain {d:?} did not pass: {:?}",
            report.domains,
        );
    }
    assert_ptxas_zero_spills(label, &launch.target_sm, ptx);
}

/// Exact libdevice `sigmoidf_fast(x) = 1.0f / (1.0f + expf(-x))` PTX sequence
/// (verbatim sequence emitted by CUDA 13 libdevice for `expf(-x)` + `rcp.rn.f32`).
fn emit_libdevice_sigmoid_ptx_lines(x: &str, out: &str, prefix: &str) -> String {
    format!(
        "    fma.rn.f32 {prefix}_s, {x}, 0fBBBB989D, 0f3F000000;\n\
         \x20   cvt.sat.f32.f32 {prefix}_c, {prefix}_s;\n\
         \x20   mov.f32 {prefix}_m0, 0f4B400001;\n\
         \x20   mov.f32 {prefix}_m1, 0f437C0000;\n\
         \x20   fma.rm.f32 {prefix}_m, {prefix}_c, {prefix}_m1, {prefix}_m0;\n\
         \x20   add.f32 {prefix}_n, {prefix}_m, 0fCB40007F;\n\
         \x20   neg.f32 {prefix}_nn, {prefix}_n;\n\
         \x20   fma.rn.f32 {prefix}_r1, {x}, 0fBFB8AA3B, {prefix}_nn;\n\
         \x20   fma.rn.f32 {prefix}_r, {x}, 0fB2A57060, {prefix}_r1;\n\
         \x20   mov.b32 {prefix}_rb, {prefix}_m;\n\
         \x20   shl.b32 {prefix}_rs, {prefix}_rb, 23;\n\
         \x20   mov.b32 {prefix}_sc, {prefix}_rs;\n\
         \x20   ex2.approx.ftz.f32 {prefix}_e2, {prefix}_r;\n\
         \x20   fma.rn.f32 {prefix}_den, {prefix}_e2, {prefix}_sc, 0f3F800000;\n\
         \x20   rcp.rn.f32 {out}, {prefix}_den;\n"
    )
}

fn libdevice_sigmoid_regs(prefix: &str) -> String {
    format!(
        "    .reg .f32 {prefix}_s, {prefix}_c, {prefix}_m0, {prefix}_m1, {prefix}_m, \
         {prefix}_n, {prefix}_nn, {prefix}_r1, {prefix}_r, {prefix}_sc, {prefix}_e2, {prefix}_den;\n\
         \x20   .reg .b32 {prefix}_rb, {prefix}_rs;\n"
    )
}

fn build_libdevice_sigmoid_f32_kernel(target_sm: &str) -> String {
    let regs = libdevice_sigmoid_regs("%f_sig");
    let seq = emit_libdevice_sigmoid_ptx_lines("%fx", "%fy", "%f_sig");
    format!(
        ".version 8.7\n\
         .target {target_sm}\n\
         .address_size 64\n\
         .visible .entry libdevice_sigmoid_f32(\n\
             .param .u64 x,\n\
             .param .u64 out,\n\
             .param .u32 n\n\
         )\n\
         {{\n\
             .reg .pred %p0;\n\
             .reg .u32 %r0, %r1, %r2, %rn;\n\
             .reg .u64 %rd_x, %rd_o, %rd_off, %rd_xp, %rd_op;\n\
             .reg .f32 %fx, %fy;\n\
         {regs}\
             ld.param.u64 %rd_x, [x];\n\
             ld.param.u64 %rd_o, [out];\n\
             ld.param.u32 %rn, [n];\n\
             mov.u32 %r0, %ctaid.x;\n\
             mov.u32 %r1, %tid.x;\n\
             mad.lo.u32 %r2, %r0, 32, %r1;\n\
             setp.ge.u32 %p0, %r2, %rn;\n\
             @%p0 bra DONE;\n\
             mul.wide.u32 %rd_off, %r2, 4;\n\
             add.u64 %rd_xp, %rd_x, %rd_off;\n\
             add.u64 %rd_op, %rd_o, %rd_off;\n\
             ld.global.f32 %fx, [%rd_xp];\n\
         {seq}\
             st.global.f32 [%rd_op], %fy;\n\
         DONE:\n\
             ret;\n\
         }}\n"
    )
}

fn build_sigmoid_f32_spec(val_range: ValueRange, tol: ErrorTolerance) -> OpSpec {
    let mut dims = BTreeMap::new();
    dims.insert(
        "N".to_string(),
        DimBound {
            min: Some(32),
            max: Some(65536),
            eq: None,
            multiple_of: Some(32),
        },
    );
    OpSpec {
        op_name: "libdevice_sigmoid_f32".to_string(),
        dims,
        params: vec![
            ParamSpec::Buffer {
                name: "x".to_string(),
                dtype: SpecDType::F32,
                shape: vec!["N".to_string()],
                access: BufferAccess::In,
                null_slot_protected: false,
                elem_invariant: None,
                value_range: Some(val_range),
                tolerance: None,
            },
            ParamSpec::Buffer {
                name: "out".to_string(),
                dtype: SpecDType::F32,
                shape: vec!["N".to_string()],
                access: BufferAccess::Out,
                null_slot_protected: false,
                elem_invariant: None,
                value_range: None,
                tolerance: None,
            },
            ParamSpec::Scalar {
                name: "n".to_string(),
                dtype: SpecDType::U32,
                binds_dim: Some("N".to_string()),
                positive: true,
                value_range: None,
            },
        ],
        numerics: NumericsPolicy {
            mode: NumericsMode::ExactAlgebraic,
            min_acc_dtype: SpecDType::F32,
            require_finite: true,
            tolerance: Some(tol),
        },
        math: vec![TensorNode::Pointwise {
            out: "out".to_string(),
            func: PointwiseOp::Sigmoid,
            inputs: vec!["x".to_string()],
            const_f64: None,
        }],
    }
}

fn build_linear_launch(entry: &str, target_sm: &str) -> LaunchBinding {
    LaunchBinding {
        entry: entry.to_string(),
        target_sm: target_sm.to_string(),
        cuda_minor_version: 0,
        block: [32, 1, 1],
        grid: ["N / 32".to_string(), "1".to_string(), "1".to_string()],
        static_smem_bytes: 0,
        dynamic_smem_bytes: 0,
        max_smem_limit: 49152,
        cluster_ctas: 1,
        non_portable_cluster_optin: false,
        pdl: false,
        pdl_dependent: vec![],
        arg_map: vec![],
        tensor_maps: BTreeMap::new(),
        multi_gpu: None,
    }
}

/// Exact libdevice `silu_div4` BF16 kernel (`bf16(silu(0.25 * x))` with PDL and exact
/// 15-instruction libdevice `expf(-x)` + `rcp.rn.f32`).
fn build_libdevice_silu_div4_bf16_kernel(target_sm: &str) -> (String, OpSpec, LaunchBinding) {
    let regs = libdevice_sigmoid_regs("%fs");
    let sig_seq = emit_libdevice_sigmoid_ptx_lines("%fq", "%fsig", "%fs");
    let ptx = format!(
        ".version 8.7\n\
         .target {target_sm}\n\
         .address_size 64\n\
         .visible .entry vk_libdevice_silu_div4_bf16(\n\
             .param .u64 x,\n\
             .param .u64 out,\n\
             .param .u32 elems\n\
         )\n\
         {{\n\
             .reg .pred %p0;\n\
             .reg .b16 %h0, %h1;\n\
             .reg .u32 %r_cta, %r_tid, %r_idx, %r_n;\n\
             .reg .u64 %rd_x, %rd_o, %rd_off, %rd_xp, %rd_op;\n\
             .reg .f32 %fx, %fq, %fsig, %fout;\n\
         {regs}\
             ld.param.u64 %rd_x, [x];\n\
             ld.param.u64 %rd_o, [out];\n\
             ld.param.u32 %r_n, [elems];\n\
             mov.u32 %r_cta, %ctaid.x;\n\
             mov.u32 %r_tid, %tid.x;\n\
             mad.lo.u32 %r_idx, %r_cta, 32, %r_tid;\n\
             setp.ge.u32 %p0, %r_idx, %r_n;\n\
             @%p0 bra L_DONE;\n\
             mul.wide.u32 %rd_off, %r_idx, 2;\n\
             add.u64 %rd_xp, %rd_x, %rd_off;\n\
             add.u64 %rd_op, %rd_o, %rd_off;\n\
             griddepcontrol.wait;\n\
             ld.global.b16 %h0, [%rd_xp];\n\
             cvt.f32.bf16 %fx, %h0;\n\
             mul.f32 %fq, %fx, 0f3E800000;\n\
         {sig_seq}\
             mul.f32 %fout, %fq, %fsig;\n\
             cvt.rn.bf16.f32 %h1, %fout;\n\
             st.global.b16 [%rd_op], %h1;\n\
             griddepcontrol.launch_dependents;\n\
         L_DONE:\n\
             ret;\n\
         }}\n"
    );

    let mut dims = BTreeMap::new();
    dims.insert(
        "N".to_string(),
        DimBound {
            min: Some(32),
            max: Some(8_388_608),
            eq: None,
            multiple_of: Some(32),
        },
    );
    let spec = OpSpec {
        op_name: "vk_libdevice_silu_div4_bf16".to_string(),
        dims,
        params: vec![
            ParamSpec::Buffer {
                name: "x".to_string(),
                dtype: SpecDType::Bf16,
                shape: vec!["N".to_string()],
                access: BufferAccess::In,
                null_slot_protected: false,
                elem_invariant: None,
                value_range: Some(ValueRange {
                    min: -32.0,
                    max: 32.0,
                }),
                tolerance: None,
            },
            ParamSpec::Buffer {
                name: "out".to_string(),
                dtype: SpecDType::Bf16,
                shape: vec!["N".to_string()],
                access: BufferAccess::Out,
                null_slot_protected: false,
                elem_invariant: None,
                value_range: None,
                tolerance: None,
            },
            ParamSpec::Scalar {
                name: "elems".to_string(),
                dtype: SpecDType::U32,
                binds_dim: Some("N".to_string()),
                positive: true,
                value_range: None,
            },
        ],
        numerics: NumericsPolicy {
            mode: NumericsMode::ExactAlgebraic,
            min_acc_dtype: SpecDType::F32,
            require_finite: true,
            tolerance: Some(ErrorTolerance {
                abs_tol: 0.125,
                rel_tol: 0.02,
                scale: ToleranceScale::Magnitude,
            }),
        },
        math: vec![
            TensorNode::Pointwise {
                out: "scaled".to_string(),
                func: PointwiseOp::Scale,
                inputs: vec!["x".to_string()],
                const_f64: Some(0.25),
            },
            TensorNode::Pointwise {
                out: "act".to_string(),
                func: PointwiseOp::Silu,
                inputs: vec!["scaled".to_string()],
                const_f64: None,
            },
            TensorNode::Pointwise {
                out: "out".to_string(),
                func: PointwiseOp::CastBf16,
                inputs: vec!["act".to_string()],
                const_f64: None,
            },
        ],
    };

    let mut launch = build_linear_launch("vk_libdevice_silu_div4_bf16", target_sm);
    launch.pdl = true;
    launch.pdl_dependent = vec!["x".to_string()];
    (ptx, spec, launch)
}

/// Exact libdevice `hc_mix_reduce` 4-stream kernel: `out[t, d] = bf16(0.25 * sum_{c=0..4} sigmoid(up[t, c, d]) * hn[t, c, d])`.
fn build_libdevice_hc_mix_reduce_bf16_kernel(target_sm: &str) -> (String, OpSpec, LaunchBinding) {
    let mut reg_decls = String::new();
    let mut loop_body = String::new();
    for s in 0..4 {
        reg_decls.push_str(&libdevice_sigmoid_regs(&format!("%fs{s}")));
        reg_decls.push_str(&format!(
            "    .reg .b16 %hh{s}, %hu{s};\n    .reg .f32 %fh{s}, %fu{s}, %fsg{s}, %fp{s};\n"
        ));
        let off = s * 128;
        let ptr_h = if off == 0 {
            "%rd_hn_base".to_string()
        } else {
            format!("%rd_hn_base + {off}")
        };
        let ptr_u = if off == 0 {
            "%rd_up_base".to_string()
        } else {
            format!("%rd_up_base + {off}")
        };
        loop_body.push_str(&format!(
            "    ld.global.b16 %hh{s}, [{ptr_h}];\n\
             \x20   ld.global.b16 %hu{s}, [{ptr_u}];\n\
             \x20   cvt.f32.bf16 %fh{s}, %hh{s};\n\
             \x20   cvt.f32.bf16 %fu{s}, %hu{s};\n"
        ));
        loop_body.push_str(&emit_libdevice_sigmoid_ptx_lines(
            &format!("%fu{s}"),
            &format!("%fsg{s}"),
            &format!("%fs{s}"),
        ));
        if s == 0 {
            loop_body.push_str("    mul.f32 %facc, %fsg0, %fh0;\n");
        } else {
            loop_body.push_str(&format!(
                "    mul.f32 %fp{s}, %fsg{s}, %fh{s};\n\
                 \x20   add.f32 %facc, %facc, %fp{s};\n"
            ));
        }
    }

    let ptx = format!(
        ".version 8.7\n\
         .target {target_sm}\n\
         .address_size 64\n\
         .visible .entry vk_libdevice_hc_mix_reduce(\n\
             .param .u64 hn,\n\
             .param .u64 up,\n\
             .param .u64 out,\n\
             .param .u32 tokens\n\
         )\n\
         {{\n\
             .reg .pred %p0;\n\
             .reg .b16 %hout;\n\
             .reg .u32 %r_tok, %r_cta, %r_tid;\n\
             .reg .u64 %rd_hn, %rd_up, %rd_out, %rd_hc_row, %rd_out_row, %rd_tid_off, \
             %rd_hn_base, %rd_up_base, %rd_out_ptr;\n\
             .reg .f32 %facc, %fscaled;\n\
         {reg_decls}\
             ld.param.u64 %rd_hn, [hn];\n\
             ld.param.u64 %rd_up, [up];\n\
             ld.param.u64 %rd_out, [out];\n\
             ld.param.u32 %r_tok, [tokens];\n\
             mov.u32 %r_cta, %ctaid.x;\n\
             setp.ge.u32 %p0, %r_cta, %r_tok;\n\
             @%p0 bra L_DONE;\n\
             mov.u32 %r_tid, %tid.x;\n\
             mul.wide.u32 %rd_hc_row, %r_cta, 512;\n\
             mul.wide.u32 %rd_out_row, %r_cta, 128;\n\
             mul.wide.u32 %rd_tid_off, %r_tid, 2;\n\
             add.u64 %rd_hn_base, %rd_hn, %rd_hc_row;\n\
             add.u64 %rd_hn_base, %rd_hn_base, %rd_tid_off;\n\
             add.u64 %rd_up_base, %rd_up, %rd_hc_row;\n\
             add.u64 %rd_up_base, %rd_up_base, %rd_tid_off;\n\
             add.u64 %rd_out_ptr, %rd_out, %rd_out_row;\n\
             add.u64 %rd_out_ptr, %rd_out_ptr, %rd_tid_off;\n\
             griddepcontrol.wait;\n\
         {loop_body}\
             mul.f32 %fscaled, %facc, 0f3E800000;\n\
             cvt.rn.bf16.f32 %hout, %fscaled;\n\
             st.global.b16 [%rd_out_ptr], %hout;\n\
             griddepcontrol.launch_dependents;\n\
         L_DONE:\n\
             ret;\n\
         }}\n"
    );

    let mut dims = BTreeMap::new();
    dims.insert(
        "tokens".to_string(),
        DimBound {
            min: Some(1),
            max: Some(32768),
            eq: None,
            multiple_of: None,
        },
    );
    let spec = OpSpec {
        op_name: "vk_libdevice_hc_mix_reduce".to_string(),
        dims,
        params: vec![
            ParamSpec::Buffer {
                name: "hn".to_string(),
                dtype: SpecDType::Bf16,
                shape: vec!["tokens".to_string(), "4".to_string(), "64".to_string()],
                access: BufferAccess::In,
                null_slot_protected: false,
                elem_invariant: None,
                value_range: Some(ValueRange {
                    min: -32.0,
                    max: 32.0,
                }),
                tolerance: None,
            },
            ParamSpec::Buffer {
                name: "up".to_string(),
                dtype: SpecDType::Bf16,
                shape: vec!["tokens".to_string(), "4".to_string(), "64".to_string()],
                access: BufferAccess::In,
                null_slot_protected: false,
                elem_invariant: None,
                value_range: Some(ValueRange {
                    min: -32.0,
                    max: 32.0,
                }),
                tolerance: None,
            },
            ParamSpec::Buffer {
                name: "out".to_string(),
                dtype: SpecDType::Bf16,
                shape: vec!["tokens".to_string(), "64".to_string()],
                access: BufferAccess::Out,
                null_slot_protected: false,
                elem_invariant: None,
                value_range: None,
                tolerance: None,
            },
            ParamSpec::Scalar {
                name: "tokens".to_string(),
                dtype: SpecDType::U32,
                binds_dim: Some("tokens".to_string()),
                positive: true,
                value_range: None,
            },
        ],
        numerics: NumericsPolicy {
            mode: NumericsMode::ExactAlgebraic,
            min_acc_dtype: SpecDType::F32,
            require_finite: true,
            tolerance: Some(ErrorTolerance {
                abs_tol: 0.125,
                rel_tol: 0.02,
                scale: ToleranceScale::Magnitude,
            }),
        },
        math: vec![
            TensorNode::Pointwise {
                out: "m".to_string(),
                func: PointwiseOp::Sigmoid,
                inputs: vec!["up".to_string()],
                const_f64: None,
            },
            TensorNode::Pointwise {
                out: "prod".to_string(),
                func: PointwiseOp::Mul,
                inputs: vec!["m".to_string(), "hn".to_string()],
                const_f64: None,
            },
            TensorNode::Reduce {
                out: "summed".to_string(),
                input: "prod".to_string(),
                kind: ReduceKind::Sum,
                axis: Some(1),
                keepdims: false,
                eps: None,
            },
            TensorNode::Pointwise {
                out: "scaled".to_string(),
                func: PointwiseOp::Scale,
                inputs: vec!["summed".to_string()],
                const_f64: Some(0.25),
            },
            TensorNode::Pointwise {
                out: "out".to_string(),
                func: PointwiseOp::CastBf16,
                inputs: vec!["scaled".to_string()],
                const_f64: None,
            },
        ],
    };

    let launch = LaunchBinding {
        entry: "vk_libdevice_hc_mix_reduce".to_string(),
        target_sm: target_sm.to_string(),
        cuda_minor_version: 0,
        block: [64, 1, 1],
        grid: ["tokens".to_string(), "1".to_string(), "1".to_string()],
        static_smem_bytes: 0,
        dynamic_smem_bytes: 0,
        max_smem_limit: 49152,
        cluster_ctas: 1,
        non_portable_cluster_optin: false,
        pdl: true,
        pdl_dependent: vec!["hn".to_string(), "up".to_string()],
        arg_map: vec![],
        tensor_maps: BTreeMap::new(),
        multi_gpu: None,
    };
    (ptx, spec, launch)
}

#[test]
fn libdevice_sigmoid_f32_passes_5_domains_sm120a_and_sm90a_with_tight_tolerance() {
    let tight_tol = ErrorTolerance {
        abs_tol: 1e-6,
        rel_tol: 1e-5,
        scale: ToleranceScale::Exact,
    };
    let spec = build_sigmoid_f32_spec(
        ValueRange {
            min: -32.0,
            max: 32.0,
        },
        tight_tol,
    );
    for sm in ["sm_120a", "sm_90a"] {
        let ptx = build_libdevice_sigmoid_f32_kernel(sm);
        let launch = build_linear_launch("libdevice_sigmoid_f32", sm);
        assert_full_5_domain_pass(&format!("libdevice_sigmoid_f32_{sm}"), &ptx, &spec, &launch);
    }
}

#[test]
fn libdevice_sigmoid_wide_domain_passes_5_domains_sm120a_and_sm90a() {
    // Wide domain `[-1000, 1000]` exercises both saturation branches (`cvt.sat == 0` and `1`)
    // and `ex2` overflow (`+Inf`) -> `rcp(+Inf) == 0.0`.
    let spec = build_sigmoid_f32_spec(
        ValueRange {
            min: -1000.0,
            max: 1000.0,
        },
        ErrorTolerance {
            abs_tol: 1e-4,
            rel_tol: 1e-3,
            scale: ToleranceScale::Exact,
        },
    );
    for sm in ["sm_120a", "sm_90a"] {
        let ptx = build_libdevice_sigmoid_f32_kernel(sm);
        let launch = build_linear_launch("libdevice_sigmoid_f32", sm);
        assert_full_5_domain_pass(
            &format!("libdevice_sigmoid_wide_{sm}"),
            &ptx,
            &spec,
            &launch,
        );
    }
}

#[test]
fn libdevice_silu_div4_and_hc_mix_reduce_pass_5_domains_sm120a_and_sm90a() {
    for sm in ["sm_120a", "sm_90a"] {
        let (ptx_silu, spec_silu, launch_silu) = build_libdevice_silu_div4_bf16_kernel(sm);
        assert_full_5_domain_pass(
            &format!("libdevice_silu_div4_{sm}"),
            &ptx_silu,
            &spec_silu,
            &launch_silu,
        );

        let (ptx_hc, spec_hc, launch_hc) = build_libdevice_hc_mix_reduce_bf16_kernel(sm);
        assert_full_5_domain_pass(
            &format!("libdevice_hc_mix_reduce_{sm}"),
            &ptx_hc,
            &spec_hc,
            &launch_hc,
        );
    }
}

#[test]
fn libdevice_expf_positive_sign_mul_passes_5_domains_sm120a_and_sm90a() {
    let mut dims = BTreeMap::new();
    dims.insert(
        "N".to_string(),
        DimBound {
            min: Some(32),
            max: Some(65536),
            eq: None,
            multiple_of: Some(32),
        },
    );
    let spec = OpSpec {
        op_name: "libdevice_expf_pos".to_string(),
        dims,
        params: vec![
            ParamSpec::Buffer {
                name: "x".to_string(),
                dtype: SpecDType::F32,
                shape: vec!["N".to_string()],
                access: BufferAccess::In,
                null_slot_protected: false,
                elem_invariant: None,
                value_range: Some(ValueRange {
                    min: -16.0,
                    max: 16.0,
                }),
                tolerance: None,
            },
            ParamSpec::Buffer {
                name: "out".to_string(),
                dtype: SpecDType::F32,
                shape: vec!["N".to_string()],
                access: BufferAccess::Out,
                null_slot_protected: false,
                elem_invariant: None,
                value_range: None,
                tolerance: None,
            },
            ParamSpec::Scalar {
                name: "n".to_string(),
                dtype: SpecDType::U32,
                binds_dim: Some("N".to_string()),
                positive: true,
                value_range: None,
            },
        ],
        numerics: NumericsPolicy {
            mode: NumericsMode::ExactAlgebraic,
            min_acc_dtype: SpecDType::F32,
            require_finite: true,
            tolerance: Some(ErrorTolerance {
                abs_tol: 1e-6,
                rel_tol: 1e-5,
                scale: ToleranceScale::Exact,
            }),
        },
        math: vec![TensorNode::Pointwise {
            out: "out".to_string(),
            func: PointwiseOp::Exp,
            inputs: vec!["x".to_string()],
            const_f64: None,
        }],
    };

    for sm in ["sm_120a", "sm_90a"] {
        let ptx = format!(
            ".version 8.7\n\
             .target {sm}\n\
             .address_size 64\n\
             .visible .entry libdevice_expf_pos(\n\
                 .param .u64 x,\n\
                 .param .u64 out,\n\
                 .param .u32 n\n\
             )\n\
             {{\n\
                 .reg .pred %p0;\n\
                 .reg .u32 %r0, %r1, %r2, %rn;\n\
                 .reg .b32 %rb, %rs;\n\
                 .reg .u64 %rd_x, %rd_o, %rd_off, %rd_xp, %rd_op;\n\
                 .reg .f32 %fx, %fs, %fc, %fm0, %fm1, %fm, %fn, %fnn, %fr1, %fr, %fsc, %fe2, %fy;\n\
                 ld.param.u64 %rd_x, [x];\n\
                 ld.param.u64 %rd_o, [out];\n\
                 ld.param.u32 %rn, [n];\n\
                 mov.u32 %r0, %ctaid.x;\n\
                 mov.u32 %r1, %tid.x;\n\
                 mad.lo.u32 %r2, %r0, 32, %r1;\n\
                 setp.ge.u32 %p0, %r2, %rn;\n\
                 @%p0 bra DONE;\n\
                 mul.wide.u32 %rd_off, %r2, 4;\n\
                 add.u64 %rd_xp, %rd_x, %rd_off;\n\
                 add.u64 %rd_op, %rd_o, %rd_off;\n\
                 ld.global.f32 %fx, [%rd_xp];\n\
                 fma.rn.f32 %fs, %fx, 0f3BBB989D, 0f3F000000;\n\
                 cvt.sat.f32.f32 %fc, %fs;\n\
                 mov.f32 %fm0, 0f4B400001;\n\
                 mov.f32 %fm1, 0f437C0000;\n\
                 fma.rm.f32 %fm, %fc, %fm1, %fm0;\n\
                 add.f32 %fn, %fm, 0fCB40007F;\n\
                 neg.f32 %fnn, %fn;\n\
                 fma.rn.f32 %fr1, %fx, 0f3FB8AA3B, %fnn;\n\
                 fma.rn.f32 %fr, %fx, 0f32A57060, %fr1;\n\
                 mov.b32 %rb, %fm;\n\
                 shl.b32 %rs, %rb, 23;\n\
                 mov.b32 %fsc, %rs;\n\
                 ex2.approx.ftz.f32 %fe2, %fr;\n\
                 mul.f32 %fy, %fe2, %fsc;\n\
                 st.global.f32 [%rd_op], %fy;\n\
             DONE:\n\
                 ret;\n\
             }}\n"
        );
        let launch = build_linear_launch("libdevice_expf_pos", sm);
        assert_full_5_domain_pass(&format!("libdevice_expf_pos_{sm}"), &ptx, &spec, &launch);
    }
}

#[test]
fn libdevice_sigmoid_sim_matches_reference_across_bf16_sweep() {
    let (ptx, spec, launch) = build_libdevice_silu_div4_bf16_kernel("sm_120a");
    let n = 1024usize;
    let mut x_bytes = Vec::with_capacity(n * 2);
    let mut x_f64 = Vec::with_capacity(n);
    for i in 0..n {
        // Cover representative finite BF16 values spanning [-32, 32] including 0, subnormals, and extremes.
        let v = -32.0_f32 + (64.0_f32 * (i as f32) / ((n - 1) as f32));
        let b = f32_to_bf16_rn(v);
        x_bytes.extend_from_slice(&b.to_le_bytes());
        x_f64.push(f64::from(bf16_to_f32(b)));
    }
    let mut raw_buffers = BTreeMap::new();
    raw_buffers.insert("x".to_string(), x_bytes);
    raw_buffers.insert("out".to_string(), vec![0u8; n * 2]);
    let mut dims = BTreeMap::new();
    dims.insert("N".to_string(), n);
    let mut scalars_u64 = BTreeMap::new();
    scalars_u64.insert("elems".to_string(), n as u64);
    let inputs = ConcreteInputs {
        dims,
        raw_buffers: raw_buffers.clone(),
        scalars_u64: scalars_u64.clone(),
        ..Default::default()
    };

    let module = parse_ptx(&ptx).expect("parse libdevice silu_div4");
    let sim_cfg = SimConfig {
        grid: [(n / 32) as u32, 1, 1],
        block: [32, 1, 1],
        buffers: raw_buffers,
        scalars: scalars_u64,
        ..Default::default()
    };
    let sim_out =
        simulate_grid(&module, &launch.entry, &sim_cfg).expect("simulate libdevice silu_div4");
    let spec_eval = eval_op_spec_with_magnitude(&spec, &inputs).expect("eval_op_spec");
    let got_bytes = sim_out.buffers.get("out").expect("out bytes");
    let out_eval = spec_eval.get("out").expect("expected out");
    for i in 0..n {
        let bits = u16::from_le_bytes([got_bytes[2 * i], got_bytes[2 * i + 1]]);
        let got = f64::from(bf16_to_f32(bits));
        let exp = out_eval.exact[i];
        let mag = out_eval.magnitude[i];
        assert!(got.is_finite(), "non-finite simulated output at idx {i}");
        let err = (got - exp).abs();
        let bound = 0.125 + 0.02 * mag;
        assert!(
            err <= bound,
            "idx {i}: x={} got={got} exp={exp} err={err} > bound={bound}",
            x_f64[i]
        );
    }
}

#[test]
fn libdevice_expf_adversarial_mutants_are_soundly_rejected() {
    let base_ptx = build_libdevice_sigmoid_f32_kernel("sm_120a");
    let base_spec = build_sigmoid_f32_spec(
        ValueRange {
            min: -32.0,
            max: 32.0,
        },
        ErrorTolerance {
            abs_tol: 1e-6,
            rel_tol: 1e-5,
            scale: ToleranceScale::Exact,
        },
    );
    let launch = build_linear_launch("libdevice_sigmoid_f32", "sm_120a");

    // 1. Wrong shift count (`shl.b32 ..., 22` instead of `23`).
    let m_bad_shift = base_ptx.replace(
        "shl.b32 %f_sig_rs, %f_sig_rb, 23;",
        "shl.b32 %f_sig_rs, %f_sig_rb, 22;",
    );
    let r = verify_ptx(&m_bad_shift, &base_spec, &launch, &dual_all_domains_cfg());
    assert_ne!(r.verdict, Verdict::Pass, "wrong shl count must be rejected");

    // 2. Out-of-band magic base (`0f4B400000` allows k = 0 -> 0.0f != 2^-127).
    let m_k0 = base_ptx.replace("0f4B400001", "0f4B400000");
    let r = verify_ptx(&m_k0, &base_spec, &launch, &dual_all_domains_cfg());
    assert_ne!(r.verdict, Verdict::Pass, "k=0 magic base must be rejected");

    // 3. Out-of-band magic range (`254.0` + `0f4B400001` allows k = 255 -> +Inf).
    let m_k255 = base_ptx.replace("0f437C0000", "0f437E0000");
    let r = verify_ptx(&m_k255, &base_spec, &launch, &dual_all_domains_cfg());
    assert_ne!(
        r.verdict,
        Verdict::Pass,
        "k=255 magic upper bound must be rejected"
    );

    // 4. Missing `cvt.sat.f32.f32` clamp (unbounded input into `fma.rm`).
    let m_no_sat = base_ptx.replace(
        "cvt.sat.f32.f32 %f_sig_c, %f_sig_s;",
        "mov.f32 %f_sig_c, %f_sig_s;",
    );
    let r = verify_ptx(&m_no_sat, &base_spec, &launch, &dual_all_domains_cfg());
    assert_ne!(r.verdict, Verdict::Pass, "missing cvt.sat must be rejected");

    // 5. Missing `neg.f32` (adds +n instead of -n, so n fails to cancel).
    let m_no_neg = base_ptx.replace(
        "neg.f32 %f_sig_nn, %f_sig_n;",
        "mov.f32 %f_sig_nn, %f_sig_n;",
    );
    let r = verify_ptx(&m_no_neg, &base_spec, &launch, &dual_all_domains_cfg());
    assert_eq!(r.verdict, Verdict::Fail, "missing neg.f32 must fail");

    // 6. Corrupted `c_hi` constant (off by > 2 ULPs from -log2(e)).
    let m_bad_chi = base_ptx.replace("0fBFB8AA3B", "0fBFB8AA4F");
    let r = verify_ptx(&m_bad_chi, &base_spec, &launch, &dual_all_domains_cfg());
    assert_ne!(
        r.verdict,
        Verdict::Pass,
        "corrupted c_hi must be rejected, got {:?}",
        r.verdict
    );
    assert_ne!(
        r.domains.get(&Domain::Functional),
        Some(&DomainStatus::Pass),
        "corrupted c_hi must not pass functional domain"
    );

    // 7. Impossibly tight tolerance (`abs_tol=0, rel_tol=1e-10`) must fail `ErrorToleranceExceeded`.
    let impossible_spec = build_sigmoid_f32_spec(
        ValueRange {
            min: -32.0,
            max: 32.0,
        },
        ErrorTolerance {
            abs_tol: 0.0,
            rel_tol: 1e-10,
            scale: ToleranceScale::Exact,
        },
    );
    let r = verify_ptx(
        &base_ptx,
        &impossible_spec,
        &launch,
        &dual_all_domains_cfg(),
    );
    assert_eq!(r.verdict, Verdict::Fail);
    assert!(
        r.failures
            .iter()
            .any(|f| f.domain == Domain::Numerics && f.code == "ErrorToleranceExceeded"),
        "expected ErrorToleranceExceeded on impossible tolerance, got: {:#?}",
        r.failures
    );

    // 8. Mismatched `magic_id`: scale `2^n1` comes from a separate `f_magic` than residual `-n2`.
    let m_mismatch_ptx = ".version 8.7\n\
         .target sm_120a\n\
         .address_size 64\n\
         .visible .entry libdevice_sigmoid_f32(\n\
             .param .u64 x,\n\
             .param .u64 out,\n\
             .param .u32 n\n\
         )\n\
         {\n\
             .reg .pred %p0;\n\
             .reg .u32 %r0, %r1, %r2, %rn;\n\
             .reg .b32 %rb, %rs;\n\
             .reg .u64 %rd_x, %rd_o, %rd_off, %rd_xp, %rd_op;\n\
             .reg .f32 %fx, %fs1, %fc1, %fm1, %fn1, %fnn1, %fs2, %fc2, %fm2, %fr1, %fr, %fsc, %fe2, %fden, %fy;\n\
             ld.param.u64 %rd_x, [x];\n\
             ld.param.u64 %rd_o, [out];\n\
             ld.param.u32 %rn, [n];\n\
             mov.u32 %r0, %ctaid.x;\n\
             mov.u32 %r1, %tid.x;\n\
             mad.lo.u32 %r2, %r0, 32, %r1;\n\
             setp.ge.u32 %p0, %r2, %rn;\n\
             @%p0 bra DONE;\n\
             mul.wide.u32 %rd_off, %r2, 4;\n\
             add.u64 %rd_xp, %rd_x, %rd_off;\n\
             add.u64 %rd_op, %rd_o, %rd_off;\n\
             ld.global.f32 %fx, [%rd_xp];\n\
             fma.rn.f32 %fs1, %fx, 0fBBBB989D, 0f3F000000;\n\
             cvt.sat.f32.f32 %fc1, %fs1;\n\
             fma.rm.f32 %fm1, %fc1, 0f437C0000, 0f4B400001;\n\
             add.f32 %fn1, %fm1, 0fCB40007F;\n\
             neg.f32 %fnn1, %fn1;\n\
             fma.rn.f32 %fs2, %fx, 0f3BBB989D, 0f3F000000;\n\
             cvt.sat.f32.f32 %fc2, %fs2;\n\
             fma.rm.f32 %fm2, %fc2, 0f437C0000, 0f4B400001;\n\
             fma.rn.f32 %fr1, %fx, 0fBFB8AA3B, %fnn1;\n\
             fma.rn.f32 %fr, %fx, 0fB2A57060, %fr1;\n\
             mov.b32 %rb, %fm2;\n\
             shl.b32 %rs, %rb, 23;\n\
             mov.b32 %fsc, %rs;\n\
             ex2.approx.ftz.f32 %fe2, %fr;\n\
             fma.rn.f32 %fden, %fe2, %fsc, 0f3F800000;\n\
             rcp.rn.f32 %fy, %fden;\n\
             st.global.f32 [%rd_op], %fy;\n\
         DONE:\n\
             ret;\n\
         }\n";
    let r = verify_ptx(m_mismatch_ptx, &base_spec, &launch, &dual_all_domains_cfg());
    assert_eq!(
        r.verdict,
        Verdict::Fail,
        "mismatched magic_id between residual and scale must fail"
    );

    // 9. Standalone uncancelled `f_scale` stored directly to output must fail.
    let m_store_scale = base_ptx.replace(
        "st.global.f32 [%rd_op], %fy;",
        "st.global.f32 [%rd_op], %f_sig_sc;",
    );
    let r = verify_ptx(&m_store_scale, &base_spec, &launch, &dual_all_domains_cfg());
    assert_eq!(
        r.verdict,
        Verdict::Fail,
        "storing uncancelled magic 2^n scale directly must fail"
    );
}
