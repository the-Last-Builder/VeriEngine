//! End-to-end Dual-SMT (`Z3 ∧ CVC5`), lockstep multi-rank simulation, and negative soundness
//! verification tests for multi-GPU symmetric memory, Hopper `sm_90a` NVSwitch `multimem`,
//! wraparound-safe `.sys` release-acquire barriers, and abstract RDC `.extern .func` transport.

#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]

use std::collections::{BTreeMap, BTreeSet};
use std::process::Command;
use verikernel::hw_numerics::{bf16_to_f32, f32_to_bf16_rn};
use verikernel::ptx::parse_ptx;
use verikernel::sim::{MultiGpuSimConfig, MultiGpuSimState, simulate_multigpu_with_spec};
use verikernel::smt::SolverMode;
use verikernel::spec::{
    BufferAccess, BufferElemInvariant, ConcreteInputs, DimBound, ErrorTolerance, LaunchBinding,
    MultiGpuBinding, NumericsMode, NumericsPolicy, OpSpec, ParamSpec, PointwiseOp, ReduceKind,
    SpecDType, SymmetricBufferView, SyncChannelDecl, SyncChannelKind, TensorNode, ToleranceScale,
    ValueRange, eval_op_spec,
};
use verikernel::verify::{ExternTransportContract, Verdict, VerifyConfig, verify_ptx};

fn dual_cfg() -> VerifyConfig {
    VerifyConfig::all_domains(SolverMode::Dual)
}

fn has_code(failures: &[verikernel::verify::FailureDiagnostic], needle: &str) -> bool {
    failures.iter().any(|f| f.code == needle)
}

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn bytes_to_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect()
}

fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&f32_to_bf16_rn(v).to_le_bytes());
    }
    out
}

fn bytes_to_bf16_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| bf16_to_f32(u16::from_le_bytes(c)))
        .collect()
}

// ============================================================================
// Fixture 1: P2P 1-Shot AllReduce (`f32`, `[W, N]`, `PeerMailbox`)
// ============================================================================

fn p2p_allreduce_spec_and_launch() -> (OpSpec, LaunchBinding) {
    let mut dims = BTreeMap::new();
    dims.insert(
        "W".into(),
        DimBound {
            eq: Some(4),
            ..Default::default()
        },
    );
    dims.insert(
        "N".into(),
        DimBound {
            min: Some(32),
            max: Some(4096),
            multiple_of: Some(32),
            ..Default::default()
        },
    );
    let spec = OpSpec {
        op_name: "p2p_allreduce_f32".into(),
        dims,
        params: vec![
            ParamSpec::Buffer {
                name: "x".into(),
                dtype: SpecDType::F32,
                shape: vec!["W".into(), "N".into()],
                access: BufferAccess::In,
                null_slot_protected: false,
                elem_invariant: None,
                value_range: Some(ValueRange {
                    min: -4.0,
                    max: 4.0,
                }),
                tolerance: None,
            },
            ParamSpec::Buffer {
                name: "out".into(),
                dtype: SpecDType::F32,
                shape: vec!["W".into(), "N".into()],
                access: BufferAccess::Out,
                null_slot_protected: false,
                elem_invariant: None,
                value_range: None,
                tolerance: None,
            },
            ParamSpec::Scalar {
                name: "n".into(),
                dtype: SpecDType::U32,
                positive: false,
                binds_dim: Some("N".into()),
                value_range: None,
            },
        ],
        numerics: NumericsPolicy {
            mode: NumericsMode::ExactAlgebraic,
            min_acc_dtype: SpecDType::F32,
            require_finite: true,
            tolerance: Some(ErrorTolerance {
                abs_tol: 1e-4,
                rel_tol: 1e-4,
                scale: ToleranceScale::Magnitude,
            }),
        },
        math: vec![TensorNode::Reduce {
            out: "out".into(),
            input: "x".into(),
            axis: Some(0),
            kind: ReduceKind::Sum,
            keepdims: true,
            eps: None,
        }],
    };

    let mut buffer_views = BTreeMap::new();
    buffer_views.insert(
        "p_x_peers".into(),
        SymmetricBufferView::PeerTable { buffer: "x".into() },
    );
    buffer_views.insert(
        "p_out".into(),
        SymmetricBufferView::LocalSlice {
            buffer: "out".into(),
        },
    );
    let mut sync_channels = BTreeMap::new();
    sync_channels.insert(
        "bar".into(),
        SyncChannelDecl {
            max_ctas: 128,
            epoch_param: "p_epoch".into(),
            kind: SyncChannelKind::PeerMailbox {
                peer_table_param: "p_mb_peers".into(),
                local_buf_param: "p_mb_local".into(),
            },
        },
    );
    let launch = LaunchBinding {
        entry: "k_p2p_allreduce_f32".into(),
        target_sm: "sm_90a".into(),
        cuda_minor_version: 0,
        block: [32, 1, 1],
        grid: ["N / 32".into(), "1".into(), "1".into()],
        static_smem_bytes: 0,
        dynamic_smem_bytes: 0,
        max_smem_limit: 98_304,
        cluster_ctas: 1,
        non_portable_cluster_optin: false,
        pdl: false,
        pdl_dependent: Vec::new(),
        arg_map: Vec::new(),
        tensor_maps: BTreeMap::new(),
        multi_gpu: Some(MultiGpuBinding {
            world_dim: "W".into(),
            rank_param: "p_rank".into(),
            buffer_views,
            sync_channels,
        }),
    };
    (spec, launch)
}

fn p2p_allreduce_f32_ptx() -> String {
    r#".version 8.7
.target sm_90a
.address_size 64
.visible .entry k_p2p_allreduce_f32(
    .param .u64 p_x_peers,
    .param .u64 p_out,
    .param .u32 n,
    .param .u32 p_rank,
    .param .u64 p_epoch,
    .param .u64 p_mb_peers,
    .param .u64 p_mb_local
)
{
    .reg .pred %p<6>;
    .reg .b32 %r<24>;
    .reg .b64 %rd<24>;
    .reg .f32 %f<8>;

    ld.param.u64 %rd0, [p_x_peers];
    ld.param.u64 %rd1, [p_out];
    ld.param.u32 %r0, [p_rank];
    ld.param.u64 %rd2, [p_epoch];
    ld.param.u64 %rd3, [p_mb_peers];
    ld.param.u64 %rd4, [p_mb_local];

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %tid.x;

    // Load persistent step epoch for this CTA.
    mul.wide.u32 %rd5, %r1, 4;
    add.u64 %rd6, %rd2, %rd5;
    ld.global.u32 %r3, [%rd6];
    add.u32 %r4, %r3, 1;
    add.u32 %r5, %r3, 2;

    // Entry warp-parallel PeerMailbox .sys barrier (step +1).
    bar.sync 0;
    setp.lt.u32 %p0, %r2, 4;
    @!%p0 bra L_ENTRY_DONE;
    mul.wide.u32 %rd7, %r2, 8;
    add.u64 %rd8, %rd3, %rd7;
    ld.global.u64 %rd9, [%rd8];
    mad.lo.u32 %r6, %r1, 4, %r0;
    mul.wide.u32 %rd10, %r6, 4;
    add.u64 %rd11, %rd9, %rd10;
    st.release.sys.global.u32 [%rd11], %r4;
    mad.lo.u32 %r7, %r1, 4, %r2;
    mul.wide.u32 %rd12, %r7, 4;
    add.u64 %rd13, %rd4, %rd12;
L_SPIN_ENTRY:
    ld.acquire.sys.global.u32 %r8, [%rd13];
    sub.u32 %r9, %r8, %r4;
    setp.lt.s32 %p1, %r9, 0;
    @%p1 bra L_SPIN_ENTRY;
L_ENTRY_DONE:
    bar.sync 0;

    // All-to-all peer load and FP32 sum across all 4 ranks.
    mad.lo.u32 %r10, %r1, 32, %r2;
    mul.wide.u32 %rd14, %r10, 4;
    ld.global.u64 %rd15, [%rd0 + 0];
    ld.global.u64 %rd16, [%rd0 + 8];
    ld.global.u64 %rd17, [%rd0 + 16];
    ld.global.u64 %rd18, [%rd0 + 24];
    add.u64 %rd15, %rd15, %rd14;
    add.u64 %rd16, %rd16, %rd14;
    add.u64 %rd17, %rd17, %rd14;
    add.u64 %rd18, %rd18, %rd14;
    ld.global.f32 %f0, [%rd15];
    ld.global.f32 %f1, [%rd16];
    ld.global.f32 %f2, [%rd17];
    ld.global.f32 %f3, [%rd18];
    add.rn.f32 %f4, %f0, %f1;
    add.rn.f32 %f4, %f4, %f2;
    add.rn.f32 %f4, %f4, %f3;
    add.u64 %rd19, %rd1, %rd14;
    st.global.f32 [%rd19], %f4;

    // Exit warp-parallel PeerMailbox .sys barrier (step +2) + persistent epoch commit.
    bar.sync 0;
    @!%p0 bra L_EXIT_DONE;
    mul.wide.u32 %rd7, %r2, 8;
    add.u64 %rd8, %rd3, %rd7;
    ld.global.u64 %rd9, [%rd8];
    mad.lo.u32 %r6, %r1, 4, %r0;
    mul.wide.u32 %rd10, %r6, 4;
    add.u64 %rd11, %rd9, %rd10;
    st.release.sys.global.u32 [%rd11], %r5;
    mad.lo.u32 %r7, %r1, 4, %r2;
    mul.wide.u32 %rd12, %r7, 4;
    add.u64 %rd13, %rd4, %rd12;
L_SPIN_EXIT:
    ld.acquire.sys.global.u32 %r11, [%rd13];
    sub.u32 %r12, %r11, %r5;
    setp.lt.s32 %p2, %r12, 0;
    @%p2 bra L_SPIN_EXIT;
L_EXIT_DONE:
    bar.sync 0;
    setp.eq.u32 %p3, %r2, 0;
    @!%p3 bra L_END;
    st.global.u32 [%rd6], %r5;
L_END:
    ret;
}
"#
    .to_string()
}

// ============================================================================
// Fixture 2: Hopper `sm_90a` NVLS `multimem` AllReduce (`bf16`, `[W, N]`)
// ============================================================================

fn nvls_allreduce_spec_and_launch(target_sm: &str) -> (OpSpec, LaunchBinding) {
    let mut dims = BTreeMap::new();
    dims.insert(
        "W".into(),
        DimBound {
            eq: Some(4),
            ..Default::default()
        },
    );
    dims.insert(
        "N".into(),
        DimBound {
            min: Some(1024),
            max: Some(65_536),
            multiple_of: Some(1024),
            ..Default::default()
        },
    );
    let spec = OpSpec {
        op_name: "nvls_allreduce_bf16".into(),
        dims,
        params: vec![
            ParamSpec::Buffer {
                name: "x".into(),
                dtype: SpecDType::Bf16,
                shape: vec!["W".into(), "N".into()],
                access: BufferAccess::In,
                null_slot_protected: false,
                elem_invariant: None,
                value_range: Some(ValueRange {
                    min: -4.0,
                    max: 4.0,
                }),
                tolerance: None,
            },
            ParamSpec::Buffer {
                name: "out".into(),
                dtype: SpecDType::Bf16,
                shape: vec!["W".into(), "N".into()],
                access: BufferAccess::Out,
                null_slot_protected: false,
                elem_invariant: None,
                value_range: None,
                tolerance: None,
            },
            ParamSpec::Scalar {
                name: "n".into(),
                dtype: SpecDType::U32,
                positive: false,
                binds_dim: Some("N".into()),
                value_range: None,
            },
        ],
        numerics: NumericsPolicy {
            mode: NumericsMode::ExactAlgebraic,
            min_acc_dtype: SpecDType::F32,
            require_finite: true,
            tolerance: Some(ErrorTolerance {
                abs_tol: 0.25,
                rel_tol: 0.02,
                scale: ToleranceScale::Magnitude,
            }),
        },
        math: vec![TensorNode::Reduce {
            out: "out".into(),
            input: "x".into(),
            axis: Some(0),
            kind: ReduceKind::Sum,
            keepdims: true,
            eps: None,
        }],
    };

    let mut buffer_views = BTreeMap::new();
    buffer_views.insert(
        "p_x_mc".into(),
        SymmetricBufferView::Multicast { buffer: "x".into() },
    );
    buffer_views.insert(
        "p_out_mc".into(),
        SymmetricBufferView::Multicast {
            buffer: "out".into(),
        },
    );
    let mut sync_channels = BTreeMap::new();
    sync_channels.insert(
        "mc_bar".into(),
        SyncChannelDecl {
            max_ctas: 64,
            epoch_param: "p_epoch".into(),
            kind: SyncChannelKind::MulticastCounter {
                mc_param: "p_mc_cnt".into(),
                local_buf_param: "p_cnt_local".into(),
            },
        },
    );
    let launch = LaunchBinding {
        entry: "k_nvls_allreduce_bf16".into(),
        target_sm: target_sm.into(),
        cuda_minor_version: 0,
        block: [32, 1, 1],
        grid: ["N / 1024".into(), "1".into(), "1".into()],
        static_smem_bytes: 0,
        dynamic_smem_bytes: 0,
        max_smem_limit: 98_304,
        cluster_ctas: 1,
        non_portable_cluster_optin: false,
        pdl: false,
        pdl_dependent: Vec::new(),
        arg_map: Vec::new(),
        tensor_maps: BTreeMap::new(),
        multi_gpu: Some(MultiGpuBinding {
            world_dim: "W".into(),
            rank_param: "p_rank".into(),
            buffer_views,
            sync_channels,
        }),
    };
    (spec, launch)
}

fn nvls_allreduce_bf16_ptx(target_sm: &str) -> String {
    format!(
        r#".version 8.7
.target {target_sm}
.address_size 64
.visible .entry k_nvls_allreduce_bf16(
    .param .u64 p_x_mc,
    .param .u64 p_out_mc,
    .param .u32 n,
    .param .u32 p_rank,
    .param .u64 p_epoch,
    .param .u64 p_mc_cnt,
    .param .u64 p_cnt_local
)
{{
    .reg .pred %p<6>;
    .reg .b32 %r<28>;
    .reg .b64 %rd<16>;

    ld.param.u64 %rd0, [p_x_mc];
    ld.param.u64 %rd1, [p_out_mc];
    ld.param.u32 %r0, [p_rank];
    ld.param.u64 %rd2, [p_epoch];
    ld.param.u64 %rd3, [p_mc_cnt];
    ld.param.u64 %rd4, [p_cnt_local];

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %tid.x;

    // Persistent epoch & multicast counter pointers for CTA `ctaid.x`.
    mul.wide.u32 %rd5, %r1, 4;
    add.u64 %rd6, %rd2, %rd5;
    add.u64 %rd7, %rd3, %rd5;
    add.u64 %rd8, %rd4, %rd5;
    ld.global.u32 %r3, [%rd6];
    add.u32 %r4, %r3, 1;
    add.u32 %r5, %r3, 2;
    mul.lo.u32 %r6, %r4, 4;
    mul.lo.u32 %r7, %r5, 4;

    // Entry NVSwitch MulticastCounter .sys barrier (step +1).
    bar.sync 0;
    setp.eq.u32 %p0, %r2, 0;
    @!%p0 bra L_ENTRY_DONE;
    multimem.red.release.sys.global.add.u32 [%rd7], 1;
L_SPIN_ENTRY:
    ld.acquire.sys.global.u32 %r8, [%rd8];
    sub.u32 %r9, %r8, %r6;
    setp.lt.s32 %p1, %r9, 0;
    @%p1 bra L_SPIN_ENTRY;
L_ENTRY_DONE:
    bar.sync 0;

    // Disjoint 1/W SPMD slice: each rank reduces and multicasts 256 bf16 elements per CTA
    // (32 threads * 8 bf16/thread = 256 elements; 4 ranks * 256 = 1024 elements per CTA).
    mul.lo.u32 %r10, %r1, 1024;
    mad.lo.u32 %r11, %r0, 256, %r10;
    mad.lo.u32 %r12, %r2, 8, %r11;
    mul.wide.u32 %rd9, %r12, 2;
    add.u64 %rd10, %rd0, %rd9;
    add.u64 %rd11, %rd1, %rd9;
    multimem.ld_reduce.relaxed.sys.global.add.acc::f32.v4.bf16x2 {{%r13, %r14, %r15, %r16}}, [%rd10];
    multimem.st.relaxed.sys.global.v4.bf16x2 [%rd11], {{%r13, %r14, %r15, %r16}};

    // Exit NVSwitch MulticastCounter .sys barrier (step +2) + commit epoch.
    bar.sync 0;
    @!%p0 bra L_EXIT_DONE;
    multimem.red.release.sys.global.add.u32 [%rd7], 1;
L_SPIN_EXIT:
    ld.acquire.sys.global.u32 %r17, [%rd8];
    sub.u32 %r18, %r17, %r7;
    setp.lt.s32 %p2, %r18, 0;
    @%p2 bra L_SPIN_EXIT;
    st.global.u32 [%rd6], %r5;
L_EXIT_DONE:
    bar.sync 0;
    fence.proxy.alias;
    ret;
}}
"#
    )
}

// ============================================================================
// Fixture 3: RDC `.extern .func` Inter-Node Transport (`PutNbi` + `Quiet`)
// ============================================================================

fn rdc_extern_spec_launch_contracts() -> (
    OpSpec,
    LaunchBinding,
    BTreeMap<String, ExternTransportContract>,
) {
    let mut dims = BTreeMap::new();
    dims.insert(
        "W".into(),
        DimBound {
            eq: Some(4),
            ..Default::default()
        },
    );
    dims.insert(
        "N".into(),
        DimBound {
            eq: Some(32),
            ..Default::default()
        },
    );
    let spec = OpSpec {
        op_name: "rdc_ring_exchange_f32".into(),
        dims,
        params: vec![
            ParamSpec::Buffer {
                name: "src".into(),
                dtype: SpecDType::F32,
                shape: vec!["W".into(), "N".into()],
                access: BufferAccess::In,
                null_slot_protected: false,
                elem_invariant: None,
                value_range: Some(ValueRange {
                    min: -10.0,
                    max: 10.0,
                }),
                tolerance: None,
            },
            ParamSpec::Buffer {
                name: "dst".into(),
                dtype: SpecDType::F32,
                shape: vec!["W".into(), "N".into()],
                access: BufferAccess::Out,
                null_slot_protected: false,
                elem_invariant: None,
                value_range: None,
                tolerance: None,
            },
        ],
        numerics: NumericsPolicy {
            mode: NumericsMode::ExactBitwise,
            min_acc_dtype: SpecDType::F32,
            require_finite: true,
            tolerance: None,
        },
        math: vec![TensorNode::Pointwise {
            out: "dst".into(),
            func: PointwiseOp::Scale,
            inputs: vec!["src".into()],
            const_f64: Some(1.0),
        }],
    };
    let mut buffer_views = BTreeMap::new();
    buffer_views.insert(
        "p_src".into(),
        SymmetricBufferView::LocalSlice {
            buffer: "src".into(),
        },
    );
    let mut sync_channels = BTreeMap::new();
    sync_channels.insert(
        "bar".into(),
        SyncChannelDecl {
            max_ctas: 4,
            epoch_param: "p_epoch".into(),
            kind: SyncChannelKind::PeerMailbox {
                peer_table_param: "p_mb_peers".into(),
                local_buf_param: "p_mb_local".into(),
            },
        },
    );
    let launch = LaunchBinding {
        entry: "k_rdc_put".into(),
        target_sm: "sm_90a".into(),
        cuda_minor_version: 0,
        block: [32, 1, 1],
        grid: ["1".into(), "1".into(), "1".into()],
        static_smem_bytes: 0,
        dynamic_smem_bytes: 0,
        max_smem_limit: 98_304,
        cluster_ctas: 1,
        non_portable_cluster_optin: false,
        pdl: false,
        pdl_dependent: Vec::new(),
        arg_map: Vec::new(),
        tensor_maps: BTreeMap::new(),
        multi_gpu: Some(MultiGpuBinding {
            world_dim: "W".into(),
            rank_param: "p_rank".into(),
            buffer_views,
            sync_channels,
        }),
    };
    let mut externs = BTreeMap::new();
    externs.insert(
        "dev_put_nbi".into(),
        ExternTransportContract::PutNbi {
            dst_buf: "dst".into(),
            dst_rank_arg: 0,
            dst_byte_off_arg: 1,
            src_ptr_arg: 2,
            bytes_arg: 3,
        },
    );
    externs.insert("dev_quiet".into(), ExternTransportContract::Quiet);
    (spec, launch, externs)
}

fn rdc_put_ptx(emit_quiet: bool, dst_rank_expr: &str) -> String {
    let quiet_stmt = if emit_quiet {
        "    call.uni dev_quiet, ();\n"
    } else {
        ""
    };
    format!(
        r#".version 8.7
.target sm_90a
.address_size 64
.extern .func dev_put_nbi(.param .u32 dst_rank, .param .u64 dst_off, .param .u64 src_ptr, .param .u32 nbytes);
.extern .func dev_quiet();
.visible .entry k_rdc_put(
    .param .u64 p_src,
    .param .u32 p_rank,
    .param .u64 p_epoch,
    .param .u64 p_mb_peers,
    .param .u64 p_mb_local
)
{{
    .reg .pred %p<6>;
    .reg .b32 %r<20>;
    .reg .b64 %rd<16>;

    ld.param.u64 %rd0, [p_src];
    ld.param.u32 %r0, [p_rank];
    ld.param.u64 %rd2, [p_epoch];
    ld.param.u64 %rd3, [p_mb_peers];
    ld.param.u64 %rd4, [p_mb_local];
    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %tid.x;

    ld.global.u32 %r3, [%rd2];
    add.u32 %r4, %r3, 1;
    add.u32 %r5, %r3, 2;

    // Entry barrier (step +1).
    bar.sync 0;
    setp.lt.u32 %p0, %r2, 4;
    @!%p0 bra L_E_DONE;
    mul.wide.u32 %rd5, %r2, 8;
    add.u64 %rd6, %rd3, %rd5;
    ld.global.u64 %rd7, [%rd6];
    mul.wide.u32 %rd8, %r0, 4;
    add.u64 %rd9, %rd7, %rd8;
    st.release.sys.global.u32 [%rd9], %r4;
    mul.wide.u32 %rd10, %r2, 4;
    add.u64 %rd11, %rd4, %rd10;
L_SPIN_E:
    ld.acquire.sys.global.u32 %r6, [%rd11];
    sub.u32 %r7, %r6, %r4;
    setp.lt.s32 %p1, %r7, 0;
    @%p1 bra L_SPIN_E;
L_E_DONE:
    bar.sync 0;

    // Non-blocking remote put of 4 bytes per thread to `(rank ^ 1)` (or custom expr).
    {dst_rank_expr}
    mul.wide.u32 %rd12, %r2, 4;
    add.u64 %rd13, %rd0, %rd12;
    mov.u32 %r11, 4;
    call.uni dev_put_nbi, (%r10, %rd12, %rd13, %r11);
{quiet_stmt}
    // Exit barrier (step +2) + commit epoch.
    bar.sync 0;
    @!%p0 bra L_X_DONE;
    mul.wide.u32 %rd5, %r2, 8;
    add.u64 %rd6, %rd3, %rd5;
    ld.global.u64 %rd7, [%rd6];
    mul.wide.u32 %rd8, %r0, 4;
    add.u64 %rd9, %rd7, %rd8;
    st.release.sys.global.u32 [%rd9], %r5;
    mul.wide.u32 %rd10, %r2, 4;
    add.u64 %rd11, %rd4, %rd10;
L_SPIN_X:
    ld.acquire.sys.global.u32 %r8, [%rd11];
    sub.u32 %r9, %r8, %r5;
    setp.lt.s32 %p2, %r9, 0;
    @%p2 bra L_SPIN_X;
L_X_DONE:
    bar.sync 0;
    setp.eq.u32 %p3, %r2, 0;
    @!%p3 bra L_END;
    st.global.u32 [%rd2], %r5;
L_END:
    ret;
}}
"#
    )
}

// ============================================================================
// Positive End-to-End Multi-GPU Tests
// ============================================================================

#[test]
fn p1_peer_mailbox_allreduce_dual_smt_and_rollover_simulation() {
    let (spec, launch) = p2p_allreduce_spec_and_launch();
    let ptx = p2p_allreduce_f32_ptx();
    let rep = verify_ptx(&ptx, &spec, &launch, &dual_cfg());
    assert_eq!(
        rep.verdict,
        Verdict::Pass,
        "P2P AllReduce failed Dual-SMT 5-domain verification: {:#?}",
        rep.failures
    );

    // Multi-step lockstep simulation across 2^32 u32 epoch wraparound (`u32::MAX - 2` -> +10).
    let module = parse_ptx(&ptx).expect("parse p2p allreduce");
    let mut state = MultiGpuSimState::new();
    state.set_channel_epoch("bar", 4, 128, false, u32::MAX - 2);

    let mut dims = BTreeMap::new();
    dims.insert("W".into(), 4);
    dims.insert("N".into(), 64);

    for step in 0..5usize {
        let mut x_vals = Vec::with_capacity(4 * 64);
        for r in 0..4 {
            for j in 0..64 {
                x_vals.push(((r * 13 + j * 3 + step * 7) % 19) as f32 * 0.25 - 2.0);
            }
        }
        let x_bytes = f32_bytes(&x_vals);
        let mut sim_cfg = MultiGpuSimConfig::default();
        sim_cfg.buffers.insert("x".into(), x_bytes.clone());
        sim_cfg.buffers.insert("out".into(), vec![0u8; 4 * 64 * 4]);
        sim_cfg.scalars.insert("n".into(), 64);

        let sim_out =
            simulate_multigpu_with_spec(&module, &spec, &launch, &dims, &sim_cfg, &mut state)
                .expect("P2P multi-GPU lockstep simulation must succeed across u32 rollover");

        let mut ref_in = ConcreteInputs {
            dims: dims.clone(),
            ..Default::default()
        };
        ref_in.raw_buffers.insert("x".into(), x_bytes);
        ref_in.scalars_u64.insert("n".into(), 64);
        let ref_out = eval_op_spec(&spec, &ref_in).expect("eval_op_spec p2p");

        let got = bytes_to_f32(&sim_out.buffers["out"]);
        let exp = &ref_out["out"];
        assert_eq!(got.len(), exp.len());
        for (i, (&g, &e)) in got.iter().zip(exp.iter()).enumerate() {
            assert!(
                (f64::from(g) - e).abs() <= 1e-5,
                "step {step} idx {i}: got {g}, expected {e}"
            );
        }
    }
}

#[test]
fn p2_nvls_multimem_allreduce_dual_smt_ptxas_and_rollover_simulation() {
    let (spec, launch) = nvls_allreduce_spec_and_launch("sm_90a");
    let ptx = nvls_allreduce_bf16_ptx("sm_90a");
    let rep = verify_ptx(&ptx, &spec, &launch, &dual_cfg());
    assert_eq!(
        rep.verdict,
        Verdict::Pass,
        "NVLS multimem AllReduce failed Dual-SMT 5-domain verification: {:#?}",
        rep.failures
    );

    // Verify `ptxas -arch=sm_90a -v --warn-on-spills` assembles cleanly with 0 spills.
    let tmp_dir = std::env::temp_dir();
    let ptx_path = tmp_dir.join("verikernel_test_nvls_allreduce.ptx");
    let cubin_path = tmp_dir.join("verikernel_test_nvls_allreduce.cubin");
    std::fs::write(&ptx_path, &ptx).expect("write temp ptx");
    let out = Command::new("ptxas")
        .args(["-arch=sm_90a", "-v", "--warn-on-spills"])
        .arg(&ptx_path)
        .arg("-o")
        .arg(&cubin_path)
        .output()
        .expect("run ptxas");
    let _ = std::fs::remove_file(&ptx_path);
    let _ = std::fs::remove_file(&cubin_path);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "ptxas failed:\n{stderr}");
    assert!(
        stderr.contains("0 bytes spill stores, 0 bytes spill loads"),
        "expected 0 spills from ptxas:\n{stderr}"
    );

    // Multi-step lockstep simulation across 2^32 u32 epoch wraparound.
    let module = parse_ptx(&ptx).expect("parse nvls allreduce");
    let mut state = MultiGpuSimState::new();
    state.set_channel_epoch("mc_bar", 4, 64, true, u32::MAX - 2);

    let mut dims = BTreeMap::new();
    dims.insert("W".into(), 4);
    dims.insert("N".into(), 2048);

    for step in 0..5usize {
        let mut x_vals = Vec::with_capacity(4 * 2048);
        for r in 0..4 {
            for j in 0..2048 {
                x_vals.push(((r * 17 + j * 5 + step * 11) % 23) as f32 * 0.25 - 2.5);
            }
        }
        let x_bytes = bf16_bytes(&x_vals);
        let mut sim_cfg = MultiGpuSimConfig::default();
        sim_cfg.buffers.insert("x".into(), x_bytes.clone());
        sim_cfg
            .buffers
            .insert("out".into(), vec![0u8; 4 * 2048 * 2]);
        sim_cfg.scalars.insert("n".into(), 2048);

        let sim_out =
            simulate_multigpu_with_spec(&module, &spec, &launch, &dims, &sim_cfg, &mut state)
                .expect("NVLS multi-GPU lockstep simulation must succeed across u32 rollover");

        let mut ref_in = ConcreteInputs {
            dims: dims.clone(),
            ..Default::default()
        };
        ref_in.raw_buffers.insert("x".into(), x_bytes);
        ref_in.scalars_u64.insert("n".into(), 2048);
        let ref_out = eval_op_spec(&spec, &ref_in).expect("eval_op_spec nvls");

        let got = bytes_to_bf16_f32(&sim_out.buffers["out"]);
        let exp = &ref_out["out"];
        assert_eq!(got.len(), exp.len());
        for (i, (&g, &e)) in got.iter().zip(exp.iter()).enumerate() {
            assert!(
                (f64::from(g) - e).abs() <= 0.125,
                "step {step} idx {i}: got {g}, expected {e}"
            );
        }
    }
}

#[test]
fn p3_rdc_extern_transport_put_nbi_quiet_and_simulation() {
    let (spec, launch, externs) = rdc_extern_spec_launch_contracts();
    let ptx = rdc_put_ptx(true, "sub.u32 %r10, 3, %r0;");
    let mut cfg = VerifyConfig::safety_only(SolverMode::Dual);
    cfg.extern_transports = externs.clone();

    let rep = verify_ptx(&ptx, &spec, &launch, &cfg);
    assert_eq!(
        rep.verdict,
        Verdict::Pass,
        "RDC PutNbi + Quiet failed Dual-SMT safety verification: {:#?}",
        rep.failures
    );

    let module = parse_ptx(&ptx).expect("parse rdc put");
    let mut state = MultiGpuSimState::new();
    let mut dims = BTreeMap::new();
    dims.insert("W".into(), 4);
    dims.insert("N".into(), 32);

    let mut src_vals = Vec::with_capacity(4 * 32);
    for r in 0..4 {
        for j in 0..32 {
            src_vals.push((r * 100 + j) as f32);
        }
    }
    let mut sim_cfg = MultiGpuSimConfig::default();
    sim_cfg.buffers.insert("src".into(), f32_bytes(&src_vals));
    sim_cfg.buffers.insert("dst".into(), vec![0u8; 4 * 32 * 4]);
    sim_cfg.extern_transports = externs;

    let out = simulate_multigpu_with_spec(&module, &spec, &launch, &dims, &sim_cfg, &mut state)
        .expect("RDC lockstep sim");
    let dst = bytes_to_f32(&out.buffers["dst"]);
    for r in 0..4 {
        let peer = 3 - r;
        for j in 0..32 {
            assert_eq!(dst[r * 32 + j], (peer * 100 + j) as f32);
        }
    }
}

// ============================================================================
// All 10 Negative Soundness Gates
// ============================================================================

#[test]
fn n1_rejects_rank_divergent_cross_rank_barrier() {
    let (spec, launch) = nvls_allreduce_spec_and_launch("sm_90a");
    let ptx = nvls_allreduce_bf16_ptx("sm_90a").replace(
        "    // Entry NVSwitch MulticastCounter .sys barrier (step +1).\n    bar.sync 0;",
        "    setp.eq.u32 %p5, %r0, 0;\n    @%p5 bra L_ENTRY_DONE;\n    bar.sync 0;",
    );
    let rep = verify_ptx(&ptx, &spec, &launch, &dual_cfg());
    assert_eq!(rep.verdict, Verdict::Fail);
    assert!(
        has_code(&rep.failures, "CrossRankBarrierDivergence"),
        "expected CrossRankBarrierDivergence, got: {:#?}",
        rep.failures
    );
}

#[test]
fn n2_rejects_gpu_scoped_cross_rank_sync_and_atomic() {
    let (spec, launch) = p2p_allreduce_spec_and_launch();
    // (a) `.gpu`-scoped arrive in PeerMailbox barrier.
    let ptx_gpu_sync = p2p_allreduce_f32_ptx().replace(
        "st.release.sys.global.u32 [%rd11], %r4;",
        "st.release.gpu.global.u32 [%rd11], %r4;",
    );
    let rep_sync = verify_ptx(&ptx_gpu_sync, &spec, &launch, &dual_cfg());
    assert_eq!(rep_sync.verdict, Verdict::Fail);
    assert!(
        has_code(&rep_sync.failures, "CrossRankSyncRequiresSysReleaseAcquire"),
        "expected CrossRankSyncRequiresSysReleaseAcquire, got: {:#?}",
        rep_sync.failures
    );

    // (b) `.gpu`-scoped atomic targeting a cross-rank peer pointer (`out` via PeerTable).
    let (spec_a, mut launch_a) = p2p_allreduce_spec_and_launch();
    if let Some(mg) = launch_a.multi_gpu.as_mut() {
        mg.buffer_views.insert(
            "p_out".into(),
            SymmetricBufferView::PeerTable {
                buffer: "out".into(),
            },
        );
    }
    let ptx_gpu_atom = p2p_allreduce_f32_ptx().replace(
        "    add.u64 %rd19, %rd1, %rd14;\n    st.global.f32 [%rd19], %f4;",
        "    ld.global.u64 %rd19, [%rd1 + 0];\n    add.u64 %rd19, %rd19, %rd14;\n    red.global.gpu.add.f32 [%rd19], %f4;",
    );
    let rep_atom = verify_ptx(
        &ptx_gpu_atom,
        &spec_a,
        &launch_a,
        &VerifyConfig::safety_only(SolverMode::Dual),
    );
    assert_eq!(rep_atom.verdict, Verdict::Fail);
    assert!(
        rep_atom
            .failures
            .iter()
            .any(|f| f.code == "GlobalAccessDisjoint" || f.code.contains("Atomic")),
        "expected atomic scope / cross-rank race failure for .gpu cross-rank red, got: {:#?}",
        rep_atom.failures
    );
}

#[test]
fn n3_rejects_relaxed_cross_rank_arrive_and_wait() {
    let (spec, launch) = p2p_allreduce_spec_and_launch();
    let ptx_relaxed_arr = p2p_allreduce_f32_ptx().replace(
        "st.release.sys.global.u32 [%rd11], %r4;",
        "st.relaxed.sys.global.u32 [%rd11], %r4;",
    );
    let rep_arr = verify_ptx(&ptx_relaxed_arr, &spec, &launch, &dual_cfg());
    assert_eq!(rep_arr.verdict, Verdict::Fail);
    assert!(
        has_code(&rep_arr.failures, "CrossRankSyncRequiresSysReleaseAcquire"),
        "expected CrossRankSyncRequiresSysReleaseAcquire on relaxed arrive, got: {:#?}",
        rep_arr.failures
    );

    let ptx_relaxed_wait = p2p_allreduce_f32_ptx().replace(
        "ld.acquire.sys.global.u32 %r8, [%rd13];",
        "ld.relaxed.sys.global.u32 %r8, [%rd13];",
    );
    let rep_wait = verify_ptx(&ptx_relaxed_wait, &spec, &launch, &dual_cfg());
    assert_eq!(rep_wait.verdict, Verdict::Fail);
    assert!(
        has_code(&rep_wait.failures, "CrossRankSyncRequiresSysReleaseAcquire"),
        "expected CrossRankSyncRequiresSysReleaseAcquire on relaxed wait, got: {:#?}",
        rep_wait.failures
    );
}

#[test]
fn n4_rejects_missing_pre_or_post_cta_bar_sync_on_multicast_counter() {
    let (spec, launch) = nvls_allreduce_spec_and_launch("sm_90a");

    // Missing post-wait CTA `bar.sync 0;` after entry barrier.
    let ptx_no_post = nvls_allreduce_bf16_ptx("sm_90a")
        .replace("L_ENTRY_DONE:\n    bar.sync 0;", "L_ENTRY_DONE:");
    let rep_post = verify_ptx(&ptx_no_post, &spec, &launch, &dual_cfg());
    assert_eq!(rep_post.verdict, Verdict::Fail);
    assert!(
        has_code(&rep_post.failures, "CrossRankBarrierMissingPostCtaSync"),
        "expected CrossRankBarrierMissingPostCtaSync, got: {:#?}",
        rep_post.failures
    );

    // Missing pre-arrive CTA `bar.sync 0;` before exit barrier (after multimem.st!).
    let ptx_no_pre = nvls_allreduce_bf16_ptx("sm_90a").replace(
        "    // Exit NVSwitch MulticastCounter .sys barrier (step +2) + commit epoch.\n    bar.sync 0;",
        "    // Missing pre-arrive bar.sync!",
    );
    let rep_pre = verify_ptx(&ptx_no_pre, &spec, &launch, &dual_cfg());
    assert_eq!(rep_pre.verdict, Verdict::Fail);
    assert!(
        has_code(&rep_pre.failures, "CrossRankBarrierMissingPreCtaSync"),
        "expected CrossRankBarrierMissingPreCtaSync, got: {:#?}",
        rep_pre.failures
    );
}

#[test]
fn n5_rejects_missing_entry_barrier_before_remote_or_multimem_access() {
    let (spec, launch) = nvls_allreduce_spec_and_launch("sm_90a");
    let ptx_no_entry = nvls_allreduce_bf16_ptx("sm_90a").replace(
        "    // Entry NVSwitch MulticastCounter .sys barrier (step +1).
    bar.sync 0;
    setp.eq.u32 %p0, %r2, 0;
    @!%p0 bra L_ENTRY_DONE;
    multimem.red.release.sys.global.add.u32 [%rd7], 1;
L_SPIN_ENTRY:
    ld.acquire.sys.global.u32 %r8, [%rd8];
    sub.u32 %r9, %r8, %r6;
    setp.lt.s32 %p1, %r9, 0;
    @%p1 bra L_SPIN_ENTRY;
L_ENTRY_DONE:
    bar.sync 0;",
        "    setp.eq.u32 %p0, %r2, 0;",
    );
    let rep = verify_ptx(&ptx_no_entry, &spec, &launch, &dual_cfg());
    assert_eq!(rep.verdict, Verdict::Fail);
    assert!(
        has_code(&rep.failures, "UnsynchronizedCrossRankAccessOnEntry"),
        "expected UnsynchronizedCrossRankAccessOnEntry, got: {:#?}",
        rep.failures
    );
}

#[test]
fn n6_rejects_missing_exit_barrier_after_remote_read_and_write() {
    // (a) Missing exit barrier after peer read (WAR hazard on next launch!).
    let (spec_p2p, launch_p2p) = p2p_allreduce_spec_and_launch();
    let ptx_no_exit_read = p2p_allreduce_f32_ptx().replace(
        "    // Exit warp-parallel PeerMailbox .sys barrier (step +2) + persistent epoch commit.
    bar.sync 0;
    @!%p0 bra L_EXIT_DONE;
    mul.wide.u32 %rd7, %r2, 8;
    add.u64 %rd8, %rd3, %rd7;
    ld.global.u64 %rd9, [%rd8];
    mad.lo.u32 %r6, %r1, 4, %r0;
    mul.wide.u32 %rd10, %r6, 4;
    add.u64 %rd11, %rd9, %rd10;
    st.release.sys.global.u32 [%rd11], %r5;
    mad.lo.u32 %r7, %r1, 4, %r2;
    mul.wide.u32 %rd12, %r7, 4;
    add.u64 %rd13, %rd4, %rd12;
L_SPIN_EXIT:
    ld.acquire.sys.global.u32 %r11, [%rd13];
    sub.u32 %r12, %r11, %r5;
    setp.lt.s32 %p2, %r12, 0;
    @%p2 bra L_SPIN_EXIT;
L_EXIT_DONE:
    bar.sync 0;
    setp.eq.u32 %p3, %r2, 0;
    @!%p3 bra L_END;
    st.global.u32 [%rd6], %r5;",
        "    setp.eq.u32 %p3, %r2, 0;\n    @!%p3 bra L_END;\n    st.global.u32 [%rd6], %r4;",
    );
    let rep_read = verify_ptx(&ptx_no_exit_read, &spec_p2p, &launch_p2p, &dual_cfg());
    assert_eq!(rep_read.verdict, Verdict::Fail);
    assert!(
        has_code(&rep_read.failures, "UnsynchronizedCrossRankAccessOnExit"),
        "expected UnsynchronizedCrossRankAccessOnExit after peer read (WAR), got: {:#?}",
        rep_read.failures
    );

    // (b) Missing exit barrier after multimem.st (cross-rank write).
    let (spec_nvls, launch_nvls) = nvls_allreduce_spec_and_launch("sm_90a");
    let ptx_no_exit_write = nvls_allreduce_bf16_ptx("sm_90a").replace(
        "    // Exit NVSwitch MulticastCounter .sys barrier (step +2) + commit epoch.
    bar.sync 0;
    @!%p0 bra L_EXIT_DONE;
    multimem.red.release.sys.global.add.u32 [%rd7], 1;
L_SPIN_EXIT:
    ld.acquire.sys.global.u32 %r17, [%rd8];
    sub.u32 %r18, %r17, %r7;
    setp.lt.s32 %p2, %r18, 0;
    @%p2 bra L_SPIN_EXIT;
    st.global.u32 [%rd6], %r5;
L_EXIT_DONE:
    bar.sync 0;",
        "    @%p0 st.global.u32 [%rd6], %r4;\n    bar.sync 0;",
    );
    let rep_write = verify_ptx(&ptx_no_exit_write, &spec_nvls, &launch_nvls, &dual_cfg());
    assert_eq!(rep_write.verdict, Verdict::Fail);
    assert!(
        has_code(&rep_write.failures, "UnsynchronizedCrossRankAccessOnExit"),
        "expected UnsynchronizedCrossRankAccessOnExit after multimem.st, got: {:#?}",
        rep_write.failures
    );
}

#[test]
fn n7_rejects_epoch_step_reuse_and_missing_epoch_commit() {
    let (spec, launch) = p2p_allreduce_spec_and_launch();
    // (a) Reuse step +1 (`%r4`) on the exit barrier instead of advancing to `%r5` (+2).
    let ptx_reuse = p2p_allreduce_f32_ptx()
        .replace(
            "st.release.sys.global.u32 [%rd11], %r5;",
            "st.release.sys.global.u32 [%rd11], %r4;",
        )
        .replace("sub.u32 %r12, %r11, %r5;", "sub.u32 %r12, %r11, %r4;");
    let rep_reuse = verify_ptx(&ptx_reuse, &spec, &launch, &dual_cfg());
    assert_eq!(rep_reuse.verdict, Verdict::Fail);
    assert!(
        has_code(&rep_reuse.failures, "CrossRankEpochAlias"),
        "expected CrossRankEpochAlias, got: {:#?}",
        rep_reuse.failures
    );

    // (b) Omit `StepEpochCommit` before `ret`.
    let ptx_no_commit = p2p_allreduce_f32_ptx().replace("    st.global.u32 [%rd6], %r5;\n", "");
    let rep_commit = verify_ptx(&ptx_no_commit, &spec, &launch, &dual_cfg());
    assert_eq!(rep_commit.verdict, Verdict::Fail);
    assert!(
        has_code(&rep_commit.failures, "MissingOrMismatchedEpochCommit"),
        "expected MissingOrMismatchedEpochCommit, got: {:#?}",
        rep_commit.failures
    );
}

#[test]
fn n8_rejects_multimem_on_sm120a_unicast_and_mixed_peer_multicast_views() {
    // (a) `multimem.*` on `sm_120a`.
    let (spec_120, launch_120) = nvls_allreduce_spec_and_launch("sm_120a");
    let ptx_120 = nvls_allreduce_bf16_ptx("sm_120a");
    let rep_120 = verify_ptx(&ptx_120, &spec_120, &launch_120, &dual_cfg());
    assert_eq!(rep_120.verdict, Verdict::Fail);
    assert!(
        has_code(&rep_120.failures, "MultimemRequiresSm90a")
            || rep_120
                .failures
                .iter()
                .any(|f| f.message.contains("sm_90a")),
        "expected sm_90a rejection for multimem on sm_120a, got: {:#?}",
        rep_120.failures
    );

    // (b) `multimem.*` targeting a unicast `LocalSlice` buffer view.
    let (spec_u, mut launch_u) = nvls_allreduce_spec_and_launch("sm_90a");
    if let Some(mg) = launch_u.multi_gpu.as_mut() {
        mg.buffer_views.insert(
            "p_x_mc".into(),
            SymmetricBufferView::LocalSlice { buffer: "x".into() },
        );
    }
    let rep_u = verify_ptx(
        &nvls_allreduce_bf16_ptx("sm_90a"),
        &spec_u,
        &launch_u,
        &dual_cfg(),
    );
    assert_eq!(rep_u.verdict, Verdict::Fail);
    assert!(
        has_code(&rep_u.failures, "MultimemRequiresMulticastView")
            || rep_u
                .failures
                .iter()
                .any(|f| f.message.contains("multicast")),
        "expected multicast-view rejection on unicast pointer, got: {:#?}",
        rep_u.failures
    );

    // (c) Mixing `PeerTable` and `Multicast` views in the same kernel entry.
    let (spec_m, mut launch_m) = nvls_allreduce_spec_and_launch("sm_90a");
    if let Some(mg) = launch_m.multi_gpu.as_mut() {
        mg.buffer_views.insert(
            "p_x_mc".into(),
            SymmetricBufferView::PeerTable { buffer: "x".into() },
        );
    }
    let rep_m = verify_ptx(
        &nvls_allreduce_bf16_ptx("sm_90a"),
        &spec_m,
        &launch_m,
        &dual_cfg(),
    );
    assert_eq!(rep_m.verdict, Verdict::Fail);
    assert!(
        has_code(&rep_m.failures, "MixedPeerAndMulticastViews")
            || rep_m
                .failures
                .iter()
                .any(|f| f.message.to_lowercase().contains("mix")),
        "expected mixed Peer+Multicast rejection, got: {:#?}",
        rep_m.failures
    );
}

#[test]
fn n9_rejects_missing_fence_proxy_alias() {
    let (spec, launch) = nvls_allreduce_spec_and_launch("sm_90a");
    let ptx_no_fence = nvls_allreduce_bf16_ptx("sm_90a").replace("    fence.proxy.alias;\n", "");
    let rep = verify_ptx(&ptx_no_fence, &spec, &launch, &dual_cfg());
    assert_eq!(rep.verdict, Verdict::Fail);
    assert!(
        has_code(&rep.failures, "MissingProxyAliasFence"),
        "expected MissingProxyAliasFence, got: {:#?}",
        rep.failures
    );
}

#[test]
fn n10_rejects_rdc_missing_quiet_oob_dst_rank_and_undeclared_extern() {
    let (spec, launch, externs) = rdc_extern_spec_launch_contracts();

    // (a) `PutNbi` without `Quiet` before exit `.release.sys` barrier / `ret`.
    let mut cfg_nq = VerifyConfig::safety_only(SolverMode::Dual);
    cfg_nq.extern_transports = externs.clone();
    let rep_nq = verify_ptx(
        &rdc_put_ptx(false, "sub.u32 %r10, 3, %r0;"),
        &spec,
        &launch,
        &cfg_nq,
    );
    assert_eq!(rep_nq.verdict, Verdict::Fail);
    assert!(
        has_code(&rep_nq.failures, "UnflushedAsyncRemoteWrite"),
        "expected UnflushedAsyncRemoteWrite, got: {:#?}",
        rep_nq.failures
    );

    // (b) `PutNbi` targeting OOB `dst_rank = rank + 1` (reaches `4 == W`).
    let mut cfg_oob = VerifyConfig::safety_only(SolverMode::Dual);
    cfg_oob.extern_transports = externs.clone();
    let rep_oob = verify_ptx(
        &rdc_put_ptx(true, "add.u32 %r10, %r0, 1;"),
        &spec,
        &launch,
        &cfg_oob,
    );
    assert_eq!(rep_oob.verdict, Verdict::Fail);
    assert!(
        has_code(&rep_oob.failures, "GlobalInBounds"),
        "expected GlobalInBounds on OOB dst_rank, got: {:#?}",
        rep_oob.failures
    );

    // (c) Undeclared `.extern .func` call (empty `extern_transports`).
    let cfg_empty = VerifyConfig::safety_only(SolverMode::Dual);
    let rep_undef = verify_ptx(
        &rdc_put_ptx(true, "sub.u32 %r10, 3, %r0;"),
        &spec,
        &launch,
        &cfg_empty,
    );
    assert_eq!(rep_undef.verdict, Verdict::Fail);
    assert!(
        rep_undef
            .failures
            .iter()
            .any(|f| f.message.contains("dev_put_nbi") || f.message.contains("extern")),
        "expected undeclared extern rejection, got: {:#?}",
        rep_undef.failures
    );
    let _ = BTreeSet::<u32>::new();
}

#[test]
fn n11_rejects_elect_one_or_pre_barsync_fence_proxy_alias() {
    let (spec, launch) = nvls_allreduce_spec_and_launch("sm_90a");
    let base = nvls_allreduce_bf16_ptx("sm_90a");

    // (a) `fence.proxy.alias` executed inside `if (tid.x == 0)` immediately after exit spin-wait
    //     (before the post-exit CTA `bar.sync 0`).
    let ptx_in_elect = base.replace(
        "    st.global.u32 [%rd6], %r5;\nL_EXIT_DONE:\n    bar.sync 0;\n    fence.proxy.alias;\n",
        "    st.global.u32 [%rd6], %r5;\n    fence.proxy.alias;\nL_EXIT_DONE:\n    bar.sync 0;\n",
    );
    assert_ne!(ptx_in_elect, base, "test mutation must modify PTX");
    let rep_e = verify_ptx(
        &ptx_in_elect,
        &spec,
        &launch,
        &VerifyConfig::safety_only(SolverMode::Dual),
    );
    assert_eq!(rep_e.verdict, Verdict::Fail);
    assert!(
        has_code(&rep_e.failures, "CrossRankBarrierDivergence")
            || has_code(&rep_e.failures, "CrossRankBarrierMissingPostCtaSync"),
        "expected uniform/post-barsync fence rejection, got: {:#?}",
        rep_e.failures
    );
}

#[test]
fn n12_rejects_non_injective_cta_coord_mismatched_arrive_wait_and_multi_sync_channels() {
    let (spec, mut launch) = nvls_allreduce_spec_and_launch("sm_90a");
    let base = nvls_allreduce_bf16_ptx("sm_90a");

    // (a) Constant `cta_coord = 0` on a multi-CTA grid (`N / 1024` up to 64 CTAs) collides
    //     distinct CTAs onto slot 0 of the sync channel.
    let ptx_const_cta = base.replace("    mul.wide.u32 %rd5, %r1, 4;\n", "    mov.u64 %rd5, 0;\n");
    assert_ne!(ptx_const_cta, base);
    let rep_c = verify_ptx(
        &ptx_const_cta,
        &spec,
        &launch,
        &VerifyConfig::safety_only(SolverMode::Dual),
    );
    assert_eq!(rep_c.verdict, Verdict::Fail);
    assert!(
        has_code(&rep_c.failures, "GlobalAccessDisjoint"),
        "expected multi-CTA sync slot collision rejection, got: {:#?}",
        rep_c.failures
    );

    // (b) Mismatched `cta_coord` between `multimem.red` (`mc_cnt[0]`) and `ld.acquire` (`cnt[ctaid.x]`).
    let ptx_mismatch = base.replace(
        "    add.u64 %rd7, %rd3, %rd5;\n",
        "    mov.u64 %rd7, %rd3;\n",
    );
    assert_ne!(ptx_mismatch, base);
    let rep_m = verify_ptx(
        &ptx_mismatch,
        &spec,
        &launch,
        &VerifyConfig::safety_only(SolverMode::Dual),
    );
    assert_eq!(rep_m.verdict, Verdict::Fail);
    assert!(
        has_code(&rep_m.failures, "CrossRankBarrierDivergence")
            || has_code(&rep_m.failures, "GlobalAccessDisjoint"),
        "expected mismatched Arrive/Wait cta_coord rejection, got: {:#?}",
        rep_m.failures
    );

    // (c) Declaring >1 sync channel per kernel is rejected fail-closed.
    launch
        .multi_gpu
        .as_mut()
        .expect("multi_gpu")
        .sync_channels
        .insert(
            "mc_bar2".into(),
            SyncChannelDecl {
                max_ctas: 64,
                epoch_param: "p_epoch2".into(),
                kind: SyncChannelKind::MulticastCounter {
                    mc_param: "p_mc_cnt2".into(),
                    local_buf_param: "p_cnt_local2".into(),
                },
            },
        );
    let rep_multi = verify_ptx(
        &base,
        &spec,
        &launch,
        &VerifyConfig::safety_only(SolverMode::Dual),
    );
    assert_eq!(rep_multi.verdict, Verdict::Fail);
    assert!(
        rep_multi
            .failures
            .iter()
            .any(|f| f.message.contains("at most 1 sync channel")),
        "expected >1 sync_channels contract error, got: {:#?}",
        rep_multi.failures
    );
}

#[test]
fn n13_rejects_unguarded_hoisted_peer_table_load_oob_rank() {
    let mut dims = BTreeMap::new();
    dims.insert(
        "W".into(),
        DimBound {
            eq: Some(4),
            ..Default::default()
        },
    );
    dims.insert(
        "T".into(),
        DimBound {
            min: Some(1),
            max: Some(16),
            ..Default::default()
        },
    );
    dims.insert(
        "S".into(),
        DimBound {
            eq: Some(128),
            ..Default::default()
        },
    );
    let spec = OpSpec {
        op_name: "hoisted_peer_load_oob".into(),
        dims,
        params: vec![
            ParamSpec::Buffer {
                name: "dst_slot".into(),
                dtype: SpecDType::U32,
                shape: vec!["W".into(), "T".into()],
                access: BufferAccess::In,
                null_slot_protected: false,
                elem_invariant: Some(BufferElemInvariant::Unique),
                value_range: Some(ValueRange {
                    min: 0.0,
                    max: 159.0,
                }),
                tolerance: None,
            },
            ParamSpec::Buffer {
                name: "recv".into(),
                dtype: SpecDType::F32,
                shape: vec!["S".into()],
                access: BufferAccess::InOut,
                null_slot_protected: false,
                elem_invariant: None,
                value_range: None,
                tolerance: None,
            },
            ParamSpec::Scalar {
                name: "t_tokens".into(),
                dtype: SpecDType::U32,
                positive: true,
                binds_dim: Some("T".into()),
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
            out: "recv".into(),
            func: PointwiseOp::Scale,
            inputs: vec!["recv".into()],
            const_f64: Some(1.0),
        }],
    };
    let mut buffer_views = BTreeMap::new();
    buffer_views.insert(
        "p_slot".into(),
        SymmetricBufferView::LocalSlice {
            buffer: "dst_slot".into(),
        },
    );
    buffer_views.insert(
        "p_recv_peers".into(),
        SymmetricBufferView::PeerTable {
            buffer: "recv".into(),
        },
    );
    let mut sync_channels = BTreeMap::new();
    sync_channels.insert(
        "bar".into(),
        SyncChannelDecl {
            max_ctas: 16,
            epoch_param: "p_epoch".into(),
            kind: SyncChannelKind::PeerMailbox {
                peer_table_param: "p_mb_peers".into(),
                local_buf_param: "p_mb_local".into(),
            },
        },
    );
    let launch = LaunchBinding {
        entry: "k_hoisted_peer_load".into(),
        target_sm: "sm_90a".into(),
        cuda_minor_version: 0,
        block: [32, 1, 1],
        grid: ["T".into(), "1".into(), "1".into()],
        static_smem_bytes: 0,
        dynamic_smem_bytes: 0,
        max_smem_limit: 98_304,
        cluster_ctas: 1,
        non_portable_cluster_optin: false,
        pdl: false,
        pdl_dependent: Vec::new(),
        arg_map: Vec::new(),
        tensor_maps: BTreeMap::new(),
        multi_gpu: Some(MultiGpuBinding {
            world_dim: "W".into(),
            rank_param: "p_rank".into(),
            buffer_views,
            sync_channels,
        }),
    };
    // Bug: `ld.global.u64 %rd17, [p_recv_peers + (slot >> 5) * 8]` is hoisted BEFORE
    // `setp.lt.u32 %p2, %r10, 128`, so `slot in [128, 159]` indexes `p_recv_peers[4]` (OOB)
    // even though the subsequent store IS guarded by `slot < 128`!
    let ptx = r#".version 8.7
.target sm_90a
.address_size 64
.visible .entry k_hoisted_peer_load(
    .param .u64 p_slot,
    .param .u64 p_recv_peers,
    .param .u32 t_tokens,
    .param .u32 p_rank,
    .param .u64 p_epoch,
    .param .u64 p_mb_peers,
    .param .u64 p_mb_local
)
{
    .reg .pred %p<6>;
    .reg .b32 %r<20>;
    .reg .b64 %rd<20>;

    ld.param.u64 %rd0, [p_slot];
    ld.param.u64 %rd1, [p_recv_peers];
    ld.param.u32 %r0, [p_rank];
    ld.param.u64 %rd2, [p_epoch];
    ld.param.u64 %rd3, [p_mb_peers];
    ld.param.u64 %rd4, [p_mb_local];
    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %tid.x;

    mul.wide.u32 %rd5, %r1, 4;
    add.u64 %rd6, %rd2, %rd5;
    ld.global.u32 %r3, [%rd6];
    add.u32 %r4, %r3, 1;
    add.u32 %r5, %r3, 2;

    bar.sync 0;
    setp.lt.u32 %p0, %r2, 4;
    @!%p0 bra L_E1;
    mul.wide.u32 %rd7, %r2, 8;
    add.u64 %rd8, %rd3, %rd7;
    ld.global.u64 %rd9, [%rd8];
    mad.lo.u32 %r6, %r1, 4, %r0;
    mul.wide.u32 %rd10, %r6, 4;
    add.u64 %rd11, %rd9, %rd10;
    st.release.sys.global.u32 [%rd11], %r4;
    mad.lo.u32 %r7, %r1, 4, %r2;
    mul.wide.u32 %rd12, %r7, 4;
    add.u64 %rd13, %rd4, %rd12;
L_S1:
    ld.acquire.sys.global.u32 %r8, [%rd13];
    sub.u32 %r9, %r8, %r4;
    setp.lt.s32 %p1, %r9, 0;
    @%p1 bra L_S1;
L_E1:
    bar.sync 0;

    mul.wide.u32 %rd14, %r1, 4;
    add.u64 %rd14, %rd0, %rd14;
    ld.global.u32 %r10, [%rd14];
    shr.u32 %r11, %r10, 5;
    mul.wide.u32 %rd15, %r11, 8;
    add.u64 %rd16, %rd1, %rd15;
    ld.global.u64 %rd17, [%rd16];
    setp.lt.u32 %p2, %r10, 128;
    @!%p2 bra L_SKIP;
    and.b32 %r12, %r10, 31;
    mul.wide.u32 %rd18, %r12, 4;
    add.u64 %rd19, %rd17, %rd18;
    setp.eq.u32 %p3, %r2, 0;
    @!%p3 bra L_SKIP;
    st.global.u32 [%rd19], %r1;
L_SKIP:

    bar.sync 0;
    @!%p0 bra L_E2;
    mul.wide.u32 %rd7, %r2, 8;
    add.u64 %rd8, %rd3, %rd7;
    ld.global.u64 %rd9, [%rd8];
    mad.lo.u32 %r6, %r1, 4, %r0;
    mul.wide.u32 %rd10, %r6, 4;
    add.u64 %rd11, %rd9, %rd10;
    st.release.sys.global.u32 [%rd11], %r5;
    mad.lo.u32 %r7, %r1, 4, %r2;
    mul.wide.u32 %rd12, %r7, 4;
    add.u64 %rd13, %rd4, %rd12;
L_S2:
    ld.acquire.sys.global.u32 %r13, [%rd13];
    sub.u32 %r14, %r13, %r5;
    setp.lt.s32 %p4, %r14, 0;
    @%p4 bra L_S2;
L_E2:
    bar.sync 0;
    setp.eq.u32 %p5, %r2, 0;
    @!%p5 bra L_END;
    st.global.u32 [%rd6], %r5;
L_END:
    ret;
}
"#;
    let rep = verify_ptx(
        ptx,
        &spec,
        &launch,
        &VerifyConfig::safety_only(SolverMode::Dual),
    );
    assert_eq!(rep.verdict, Verdict::Fail);
    assert!(
        has_code(&rep.failures, "GlobalInBounds"),
        "expected GlobalInBounds on unguarded hoisted PeerTablePtr load, got: {:#?}",
        rep.failures
    );
}

#[test]
fn n14_rejects_warp_parallel_mailbox_mismatched_lane_variable() {
    let (spec, mut launch) = p2p_allreduce_spec_and_launch();
    launch.block = [32, 2, 1];
    // Guard executes for `tid.x < 4`, but mailbox indexing uses `tid.y` (`0..2`) instead of `tid.x`!
    let ptx_bad_lane = p2p_allreduce_f32_ptx()
        .replace(
            "    mov.u32 %r2, %tid.x;\n",
            "    mov.u32 %r2, %tid.x;\n    mov.u32 %r15, %tid.y;\n",
        )
        .replace(
            "    mul.wide.u32 %rd7, %r2, 8;\n",
            "    mul.wide.u32 %rd7, %r15, 8;\n",
        )
        .replace(
            "    mad.lo.u32 %r7, %r1, 4, %r2;\n",
            "    mad.lo.u32 %r7, %r1, 4, %r15;\n",
        );
    let rep = verify_ptx(
        &ptx_bad_lane,
        &spec,
        &launch,
        &VerifyConfig::safety_only(SolverMode::Dual),
    );
    assert_eq!(rep.verdict, Verdict::Fail);
    assert!(
        has_code(&rep.failures, "CrossRankBarrierDivergence"),
        "expected CrossRankBarrierDivergence on wrong WarpParallelMailbox lane var, got: {:#?}",
        rep.failures
    );
}
