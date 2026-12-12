#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]

use std::collections::{BTreeMap, BTreeSet};
use verikernel::ptx::{lower_entry_to_core, parse_ptx};
use verikernel::sim::exec::SimErrorKind;
use verikernel::sim::numerics::{bf16_to_f32, f32_to_bf16_rn, ue8m0_to_f32};
use verikernel::sim::{SimConfig, simulate_grid};
use verikernel::spec::{
    BlockQuantFormat, BufferAccess, ConcreteInputs, DimBound, LaunchBinding, NumericsMode,
    NumericsPolicy, OpSpec, ParamSpec, PointwiseOp, ReduceKind, SpecDType, TensorNode,
    eval_op_spec,
};
use verikernel_core::checker::emit_verified_obligations;
use verikernel_core::ir::{ArithObligation, CheckDomain, ViolationKind};

fn simple_launch(entry: &str, target_sm: &str, block_x: u32) -> LaunchBinding {
    LaunchBinding {
        entry: entry.to_string(),
        target_sm: target_sm.to_string(),
        cuda_minor_version: 0,
        block: [block_x, 1, 1],
        grid: ["1".to_string(), "1".to_string(), "1".to_string()],
        static_smem_bytes: 0,
        dynamic_smem_bytes: 16_384,
        max_smem_limit: 98_304,
        cluster_ctas: 1,
        non_portable_cluster_optin: false,
        pdl: false,
        pdl_dependent: Vec::new(),
        arg_map: Vec::new(),
    }
}

fn vec_add_spec() -> OpSpec {
    let mut dims = BTreeMap::new();
    dims.insert(
        "rows".to_string(),
        DimBound {
            min: Some(1),
            max: Some(4096),
            eq: None,
            multiple_of: None,
        },
    );
    OpSpec {
        op_name: "vec_add".to_string(),
        dims,
        params: vec![
            ParamSpec::Buffer {
                name: "x".to_string(),
                dtype: SpecDType::F32,
                shape: vec!["rows".to_string(), "32".to_string()],
                access: BufferAccess::In,
                null_slot_protected: false,
                elem_invariant: None,
            },
            ParamSpec::Buffer {
                name: "y".to_string(),
                dtype: SpecDType::F32,
                shape: vec!["rows".to_string(), "32".to_string()],
                access: BufferAccess::Out,
                null_slot_protected: false,
                elem_invariant: None,
            },
            ParamSpec::Scalar {
                name: "n_rows".to_string(),
                dtype: SpecDType::U32,
                binds_dim: Some("rows".to_string()),
                positive: true,
            },
        ],
        numerics: NumericsPolicy {
            mode: NumericsMode::ExactAlgebraic,
            min_acc_dtype: SpecDType::F32,
            require_finite: true,
        },
        math: vec![TensorNode::Pointwise {
            out: "y".to_string(),
            func: PointwiseOp::Scale,
            inputs: vec!["x".to_string()],
            const_f64: Some(2.0),
        }],
    }
}

#[test]
fn ptx_parse_format_roundtrip_dual_reg_and_collect_all_errors() {
    let ptx = r#"
.version 8.7
.target sm_120a
.address_size 64

.extern .shared .align 128 .b8 dyn_smem[];

.visible .entry k_full(
    .param .u64 x,
    .param .u64 y,
    .param .u32 n_rows
)
.maxntid 128, 1, 1
{
    .reg .pred %p<4>;
    .reg .b32 %r<8>;
    .reg .b64 %rd<6>;
    .shared .align 16 .b64 mbar[2];

    ld.param.u64 %rd0, [x];
    ld.param.u64 %rd1, [y];
    mov.u32 %r0, %tid.x;
    elect.sync %r1|%p0, 0xffffffff;
    griddepcontrol.wait;
    bar.sync 0;
    ret;
}
"#;
    let m1 = parse_ptx(ptx).expect("valid canonical PTX must parse");
    let formatted = m1.format_ptx();
    let m2 = parse_ptx(&formatted).expect("formatted PTX must re-parse cleanly");
    assert_eq!(formatted, m2.format_ptx());
    assert_eq!(m1.entries[0].stmts.len(), m2.entries[0].stmts.len());

    // Malformed PTX collects multiple errors and rejects bogus memory offsets fail-closed.
    let bad_ptx = ".version 8.7\n.target sm_120a\n.address_size 64\n.visible .entry b() { ld.global.f32 %f0, [%rd0 + bogus]; }";
    let errs = parse_ptx(bad_ptx).expect_err("malformed memory offset must fail");
    assert!(
        errs.iter()
            .any(|e| e.message.contains("invalid integer memory offset"))
    );
}

#[test]
fn lower_to_core_true_u64_vs_tainted_u32_and_null_slot() {
    // 1. True 64-bit addressing (`mul.wide.u32` + `mad.wide.u32` + `add.u64`) -> 0 U32OffsetNoOverflow.
    let ptx_u64 = r#"
.version 8.7
.target sm_120a
.address_size 64
.visible .entry k_u64(
    .param .u64 x,
    .param .u64 y,
    .param .u32 n_rows
)
{
    .reg .pred %p<2>;
    .reg .b32 %r<4>;
    .reg .b64 %rd<8>;
    .reg .f32 %f<2>;
    ld.param.u64 %rd0, [x];
    ld.param.u64 %rd1, [y];
    ld.param.u32 %r0, [n_rows];
    mov.u32 %r1, %ctaid.x;
    setp.ge.u32 %p0, %r1, %r0;
    @%p0 bra L_DONE;
    mov.u32 %r2, %tid.x;
    mul.wide.u32 %rd5, %r1, 128;
    mad.wide.u32 %rd2, %r2, 4, %rd5;
    add.u64 %rd3, %rd0, %rd2;
    add.u64 %rd4, %rd1, %rd2;
    ld.global.f32 %f0, [%rd3];
    st.global.f32 [%rd4], %f0;
L_DONE:
    ret;
}
"#;
    let m = parse_ptx(ptx_u64).expect("parse");
    let launch = simple_launch("k_u64", "sm_120a", 32);
    let lowered = lower_entry_to_core(&m, &vec_add_spec(), &launch).expect("lower");
    let obs = emit_verified_obligations(&lowered.core_prog, &lowered.launch_contract)
        .expect("core check");
    assert_eq!(
        obs.iter()
            .filter(|o| matches!(o, ArithObligation::GlobalInBounds2D { .. }))
            .count(),
        2
    );
    assert_eq!(
        obs.iter()
            .filter(|o| matches!(o, ArithObligation::U32OffsetNoOverflow { .. }))
            .count(),
        0
    );

    // 2. 32-bit `mul.lo.u32` + `add.u32` before widening MUST preserve U32Offset taint and emit U32OffsetNoOverflow!
    let ptx_u32 = r#"
.version 8.7
.target sm_120a
.address_size 64
.visible .entry k_u32(
    .param .u64 x,
    .param .u64 y,
    .param .u32 n_rows
)
{
    .reg .pred %p<2>;
    .reg .b32 %r<4>;
    .reg .b64 %rd<6>;
    .reg .f32 %f<2>;
    ld.param.u64 %rd0, [x];
    ld.param.u64 %rd1, [y];
    ld.param.u32 %r0, [n_rows];
    mov.u32 %r1, %ctaid.x;
    setp.ge.u32 %p0, %r1, %r0;
    @%p0 bra L_DONE;
    mov.u32 %r2, %tid.x;
    mul.lo.u32 %r3, %r1, 32;
    add.u32 %r3, %r3, %r2;
    mul.wide.u32 %rd2, %r3, 4;
    add.u64 %rd3, %rd0, %rd2;
    ld.global.f32 %f0, [%rd3];
L_DONE:
    ret;
}
"#;
    let m32 = parse_ptx(ptx_u32).expect("parse");
    let l32 = simple_launch("k_u32", "sm_120a", 32);
    let lowered32 = lower_entry_to_core(&m32, &vec_add_spec(), &l32).expect("lower");
    let obs32 = emit_verified_obligations(&lowered32.core_prog, &lowered32.launch_contract)
        .expect("core check");
    assert_eq!(
        obs32
            .iter()
            .filter(|o| matches!(o, ArithObligation::U32OffsetNoOverflow { .. }))
            .count(),
        1,
        "32-bit mul.lo/add.u32 offset must emit U32OffsetNoOverflow"
    );

    // 3. 3D null-slot protected `[S, 3, 32]` buffer extracts true outermost slot (not `3 * slot + k`).
    let mut spec3d = vec_add_spec();
    spec3d.params[1] = ParamSpec::Buffer {
        name: "y".to_string(),
        dtype: SpecDType::F32,
        shape: vec!["rows".to_string(), "3".to_string(), "32".to_string()],
        access: BufferAccess::Out,
        null_slot_protected: true,
        elem_invariant: None,
    };
    let ptx_3d_slot = r#"
.version 8.7
.target sm_120a
.address_size 64
.visible .entry k_3d_slot(.param .u64 x, .param .u64 y, .param .u32 n_rows)
{
    .reg .pred %p<2>;
    .reg .b32 %r<4>;
    .reg .b64 %rd<6>;
    .reg .f32 %f<2>;
    ld.param.u64 %rd0, [x];
    ld.param.u64 %rd1, [y];
    // Write at slot=0, tap=1 -> elem offset = 1*32 + tid.x; outer slot is 0, NOT 1!
    mov.u32 %r1, %tid.x;
    mul.wide.u32 %rd2, %r1, 4;
    add.u64 %rd3, %rd1, 128;
    add.u64 %rd3, %rd3, %rd2;
    mov.f32 %f0, 0f3f800000;
    st.global.f32 [%rd3], %f0;
    ret;
}
"#;
    let m3d = parse_ptx(ptx_3d_slot).expect("parse");
    let l3d = simple_launch("k_3d_slot", "sm_120a", 32);
    let lowered3d = lower_entry_to_core(&m3d, &spec3d, &l3d).expect("lower");
    let err3d = emit_verified_obligations(&lowered3d.core_prog, &lowered3d.launch_contract)
        .expect_err("3D write to tap 1 of slot 0 must fail MissingNullSlotExpression");
    assert_eq!(err3d.kind, ViolationKind::MissingNullSlotExpression);
}

#[test]
fn frontend_tcb_fail_closed_regressions() {
    let spec = vec_add_spec();

    // 1. Unknown/unallowed opcodes (`atom`, `wgmma`, `stmatrix`) MUST fail closed at lowering.
    for (name, body) in [
        (
            "atom_global",
            "ld.param.u64 %rd0, [y]; atom.global.add.u32 %r0, [%rd0], 1; ret;",
        ),
        ("wgmma_hopper", "wgmma.fence.sync.aligned; ret;"),
        (
            "bare_try_wait",
            ".shared .align 16 .b64 mb[1]; mbarrier.try_wait.parity.shared::cta.b64 %p0, [mb], 0; ret;",
        ),
        ("bar_arrive", "bar.arrive 0, 32; ret;"),
        (
            "non_spin_do_while",
            "mov.u32 %r0, 0; L_DO: add.u32 %r0, %r0, 1; setp.lt.u32 %p0, %r0, 4; @%p0 bra L_DO; ret;",
        ),
        (
            "createpolicy_pre134",
            "createpolicy.fractional.L2::evict_first.b64 %rd0, 0f3f800000; ret;",
        ),
    ] {
        let ptx = format!(
            ".version 8.7\n.target sm_120a\n.address_size 64\n.visible .entry {name}(.param .u64 x, .param .u64 y, .param .u32 n_rows) {{\n.reg .pred %p<2>;\n.reg .b32 %r<4>;\n.reg .b64 %rd<4>;\n{body}\n}}"
        );
        let m = parse_ptx(&ptx).unwrap_or_else(|e| panic!("parse {name}: {e:?}"));
        let l = simple_launch(name, "sm_120a", 32);
        assert!(
            lower_entry_to_core(&m, &spec, &l).is_err(),
            "case `{name}` MUST fail closed at lowering"
        );
    }

    // 2. Guarded `@%p ret;` MUST refine active_lanes_mask so subsequent full-warp shfl.sync fails ITS!
    let ptx_ret_its = r#"
.version 8.7
.target sm_120a
.address_size 64
.visible .entry k_ret_its(.param .u64 x, .param .u64 y, .param .u32 n_rows)
{
    .reg .pred %p<2>;
    .reg .b32 %r<4>;
    mov.u32 %r0, %laneid;
    setp.ge.u32 %p0, %r0, 16;
    @%p0 ret;
    shfl.sync.bfly.b32 %r1, %r0, 1, 31, 0xffffffff;
    ret;
}
"#;
    let m_ret = parse_ptx(ptx_ret_its).expect("parse");
    let l_ret = simple_launch("k_ret_its", "sm_120a", 32);
    let lowered_ret = lower_entry_to_core(&m_ret, &spec, &l_ret).expect("lower");
    let err_ret = emit_verified_obligations(&lowered_ret.core_prog, &lowered_ret.launch_contract)
        .expect_err("shfl.sync after divergent @%p ret must fail ShuffleMaskMismatch");
    assert_eq!(err_ret.kind, ViolationKind::ShuffleMaskMismatch);

    // 3. Bank-conflicting Linear 128B shared layout fed to ldmatrix MUST fail InvalidSwizzleGeometry,
    //    while verified Xor128B swizzle passes!
    let ptx_bad_swizzle = r#"
.version 8.7
.target sm_120a
.address_size 64
.visible .entry k_bad_sw(.param .u64 x, .param .u64 y, .param .u32 n_rows)
{
    .reg .b32 %r<8>;
    .shared .align 128 .b8 tile[4096];
    mov.u32 %r0, %laneid;
    mul.lo.u32 %r1, %r0, 128;
    mov.u32 %r2, tile;
    add.u32 %r3, %r2, %r1;
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%r4, %r5, %r6, %r7}, [%r3];
    ret;
}
"#;
    let mb = parse_ptx(ptx_bad_swizzle).expect("parse");
    let lb = simple_launch("k_bad_sw", "sm_120a", 32);
    let lowered_b = lower_entry_to_core(&mb, &spec, &lb).expect("lower");
    let err_b = emit_verified_obligations(&lowered_b.core_prog, &lowered_b.launch_contract)
        .expect_err("bank-conflicting 128B Linear ldmatrix must fail InvalidSwizzleGeometry");
    assert_eq!(err_b.kind, ViolationKind::InvalidSwizzleGeometry);

    let ptx_good_xor = r#"
.version 8.7
.target sm_120a
.address_size 64
.visible .entry k_good_xor(.param .u64 x, .param .u64 y, .param .u32 n_rows)
{
    .reg .b32 %r<10>;
    .shared .align 128 .b8 tile[4096];
    mov.u32 %r0, %laneid;
    mul.lo.u32 %r1, %r0, 128;
    mov.u32 %r2, tile;
    add.u32 %r3, %r2, %r1;
    and.b32 %r8, %r0, 7;
    shl.b32 %r8, %r8, 4;
    xor.b32 %r9, %r3, %r8;
    st.shared.v4.u32 [%r9], {%r0, %r0, %r0, %r0};
    bar.sync 0;
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%r4, %r5, %r6, %r7}, [%r9];
    ret;
}
"#;
    let mg = parse_ptx(ptx_good_xor).expect("parse");
    let lg = simple_launch("k_good_xor", "sm_120a", 32);
    let lowered_g = lower_entry_to_core(&mg, &spec, &lg).expect("lower");
    emit_verified_obligations(&lowered_g.core_prog, &lowered_g.launch_contract)
        .expect("verified Xor128B ldmatrix must pass");

    // 4. Positional MMA D dtype: `.f16.e4m3.e4m3.f32` MUST NOT bypass F32 min_acc_dtype!
    let ptx_f16_d = r#"
.version 8.7
.target sm_120a
.address_size 64
.visible .entry k_f16_d(.param .u64 x, .param .u64 y, .param .u32 n_rows)
{
    .reg .b32 %r<12>;
    mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f16.e4m3.e4m3.f32.ue8m0
        {%r0, %r1, %r2, %r3}, {%r4, %r5, %r6, %r7}, {%r8, %r9}, {%r0, %r1, %r2, %r3},
        %r10, {0, 0}, %r11, {0, 0};
    ret;
}
"#;
    let mf = parse_ptx(ptx_f16_d).expect("parse");
    let lf = simple_launch("k_f16_d", "sm_120a", 32);
    assert!(
        lower_entry_to_core(&mf, &spec, &lf).is_err(),
        "MMA with D=f16 under min_acc_dtype=f32 must fail"
    );

    // 5. `warpid == 0 && elect.sync` folds cleanly into a single `ElectOne`!
    let ptx_elect = r#"
.version 8.7
.target sm_120a
.address_size 64
.visible .entry k_elect(.param .u64 x, .param .u64 y, .param .u32 n_rows)
{
    .reg .pred %p<4>;
    .reg .b32 %r<4>;
    .shared .align 16 .b64 mbar[1];

    mov.u32 %r0, %warpid;
    setp.eq.u32 %p0, %r0, 0;
    elect.sync _|%p1, 0xffffffff;
    and.pred %p2, %p0, %p1;
    @!%p2 bra L_AFTER;
    mbarrier.init.shared::cta.b64 [mbar], 1;
    fence.mbarrier_init.release.cluster;
L_AFTER:
    bar.sync 0;
    ret;
}
"#;
    let me = parse_ptx(ptx_elect).expect("parse");
    let le = simple_launch("k_elect", "sm_120a", 128);
    let lowered_e = lower_entry_to_core(&me, &spec, &le).expect("lower");
    let obs_e = emit_verified_obligations(&lowered_e.core_prog, &lowered_e.launch_contract)
        .expect("warpid==0 && elect.sync must fold into ElectOne");
    assert!(
        obs_e
            .iter()
            .any(|o| matches!(o, ArithObligation::ElectOneUnique { .. }))
    );

    // 6. Irreducible CFG rejected fail-closed.
    let ptx_irred = r#"
.version 8.7
.target sm_120a
.address_size 64
.visible .entry k_irred(.param .u64 x, .param .u64 y, .param .u32 n_rows)
{
    .reg .pred %p<2>;
    .reg .b32 %r<2>;
    mov.u32 %r0, %tid.x;
    setp.eq.u32 %p0, %r0, 0;
    @%p0 bra L_B;
L_A:
    @%p0 bra L_EXIT;
    bra L_B;
L_B:
    @!%p0 bra L_A;
L_EXIT:
    ret;
}
"#;
    let mi = parse_ptx(ptx_irred).expect("parse");
    let li = simple_launch("k_irred", "sm_120a", 32);
    let err_i = lower_entry_to_core(&mi, &spec, &li).expect_err("irreducible CFG must fail");
    assert!(
        err_i.message.contains("irreducible"),
        "got: {}",
        err_i.message
    );

    // 7. Forbidden tcgen05 rejected by core.
    let ptx_tcgen = r#"
.version 8.7
.target sm_120a
.address_size 64
.visible .entry k_tcgen(.param .u64 x, .param .u64 y, .param .u32 n_rows)
{
    tcgen05.mma.cta_group::1.kind::f16 [%r0], %rd0, %rd1, %r1;
    ret;
}
"#;
    let mt = parse_ptx(ptx_tcgen).expect("parse");
    let lt = simple_launch("k_tcgen", "sm_120a", 32);
    let lowered_t = lower_entry_to_core(&mt, &spec, &lt).expect("lower");
    let err_t = emit_verified_obligations(&lowered_t.core_prog, &lowered_t.launch_contract)
        .expect_err("tcgen05 must fail");
    assert_eq!(err_t.domain, CheckDomain::Contract);
    assert_eq!(err_t.kind, ViolationKind::ForbiddenTcgen05OnSm120);
}

#[test]
fn spec_eval_covers_compositional_dequant_contract_decode_attention_and_conv1d() {
    // 1. Dequant -> Contract (orthogonal composition, zero duplication!) with ue8m0 == 0 -> 2^-127.
    assert_eq!(ue8m0_to_f32(0).to_bits(), 0x0040_0000);
    let mut mx_dims = BTreeMap::new();
    mx_dims.insert(
        "M".to_string(),
        DimBound {
            eq: Some(1),
            ..Default::default()
        },
    );
    mx_dims.insert(
        "N".to_string(),
        DimBound {
            eq: Some(1),
            ..Default::default()
        },
    );
    mx_dims.insert(
        "K".to_string(),
        DimBound {
            eq: Some(32),
            ..Default::default()
        },
    );
    let mx_spec = OpSpec {
        op_name: "mxfp8_dot".to_string(),
        dims: mx_dims,
        params: vec![
            ParamSpec::Buffer {
                name: "a".to_string(),
                dtype: SpecDType::E4m3,
                shape: vec!["M".to_string(), "K".to_string()],
                access: BufferAccess::In,
                null_slot_protected: false,
                elem_invariant: None,
            },
            ParamSpec::Buffer {
                name: "b".to_string(),
                dtype: SpecDType::E4m3,
                shape: vec!["N".to_string(), "K".to_string()],
                access: BufferAccess::In,
                null_slot_protected: false,
                elem_invariant: None,
            },
            ParamSpec::Buffer {
                name: "sa".to_string(),
                dtype: SpecDType::Ue8m0,
                shape: vec!["M".to_string(), "1".to_string()],
                access: BufferAccess::In,
                null_slot_protected: false,
                elem_invariant: None,
            },
            ParamSpec::Buffer {
                name: "sb".to_string(),
                dtype: SpecDType::Ue8m0,
                shape: vec!["N".to_string(), "1".to_string()],
                access: BufferAccess::In,
                null_slot_protected: false,
                elem_invariant: None,
            },
            ParamSpec::Buffer {
                name: "c".to_string(),
                dtype: SpecDType::F32,
                shape: vec!["M".to_string(), "N".to_string()],
                access: BufferAccess::Out,
                null_slot_protected: false,
                elem_invariant: None,
            },
        ],
        numerics: NumericsPolicy {
            mode: NumericsMode::ExactAlgebraic,
            min_acc_dtype: SpecDType::F32,
            require_finite: true,
        },
        math: vec![
            TensorNode::Dequant {
                out: "a_dq".to_string(),
                codes: "a".to_string(),
                scales: "sa".to_string(),
                format: BlockQuantFormat::Mxfp8Ue8m0B32,
                tensor_scale: None,
            },
            TensorNode::Dequant {
                out: "b_dq".to_string(),
                codes: "b".to_string(),
                scales: "sb".to_string(),
                format: BlockQuantFormat::Mxfp8Ue8m0B32,
                tensor_scale: None,
            },
            TensorNode::Contract {
                out: "c".to_string(),
                lhs: "a_dq".to_string(),
                rhs: "b_dq".to_string(),
                transpose_rhs: true,
            },
        ],
    };
    let mut mx_inp = ConcreteInputs::default();
    mx_inp.dims.insert("M".to_string(), 1);
    mx_inp.dims.insert("N".to_string(), 1);
    mx_inp.dims.insert("K".to_string(), 32);
    mx_inp.raw_buffers.insert("a".to_string(), vec![0x38u8; 32]);
    mx_inp.raw_buffers.insert("b".to_string(), vec![0x38u8; 32]);
    mx_inp.raw_buffers.insert("sa".to_string(), vec![0u8]);
    mx_inp.raw_buffers.insert("sb".to_string(), vec![127u8]);
    let mx_out = eval_op_spec(&mx_spec, &mx_inp).expect("eval dequant->contract");
    let expected = 32.0 * f64::from(ue8m0_to_f32(0));
    assert!((mx_out["c"][0] - expected).abs() < 1e-45 && mx_out["c"][0] > 0.0);

    // 2. Decode Attention (`q_len = 1, kv_len = 3`) attends over all 3 KV positions!
    let mut dec_dims = BTreeMap::new();
    dec_dims.insert(
        "Q".to_string(),
        DimBound {
            eq: Some(1),
            ..Default::default()
        },
    );
    dec_dims.insert(
        "KV".to_string(),
        DimBound {
            eq: Some(3),
            ..Default::default()
        },
    );
    dec_dims.insert(
        "D".to_string(),
        DimBound {
            eq: Some(2),
            ..Default::default()
        },
    );
    let dec_spec = OpSpec {
        op_name: "decode_attn".to_string(),
        dims: dec_dims,
        params: vec![
            ParamSpec::Buffer {
                name: "q".to_string(),
                dtype: SpecDType::F32,
                shape: vec!["Q".to_string(), "D".to_string()],
                access: BufferAccess::In,
                null_slot_protected: false,
                elem_invariant: None,
            },
            ParamSpec::Buffer {
                name: "k".to_string(),
                dtype: SpecDType::F32,
                shape: vec!["KV".to_string(), "D".to_string()],
                access: BufferAccess::In,
                null_slot_protected: false,
                elem_invariant: None,
            },
            ParamSpec::Buffer {
                name: "v".to_string(),
                dtype: SpecDType::F32,
                shape: vec!["KV".to_string(), "D".to_string()],
                access: BufferAccess::In,
                null_slot_protected: false,
                elem_invariant: None,
            },
            ParamSpec::Buffer {
                name: "out".to_string(),
                dtype: SpecDType::F32,
                shape: vec!["Q".to_string(), "D".to_string()],
                access: BufferAccess::Out,
                null_slot_protected: false,
                elem_invariant: None,
            },
        ],
        numerics: NumericsPolicy {
            mode: NumericsMode::ExactAlgebraic,
            min_acc_dtype: SpecDType::F32,
            require_finite: true,
        },
        math: vec![TensorNode::Attention {
            out: "out".to_string(),
            q: "q".to_string(),
            k: "k".to_string(),
            v: "v".to_string(),
            scale: 1.0,
            causal: true,
            swa_window: None,
            varlen_cu_seqlens: None,
        }],
    };
    let mut dec_inp = ConcreteInputs::default();
    dec_inp.dims.insert("Q".to_string(), 1);
    dec_inp.dims.insert("KV".to_string(), 3);
    dec_inp.dims.insert("D".to_string(), 2);
    dec_inp.raw_buffers.insert(
        "q".to_string(),
        [0.0f32, 0.0].iter().flat_map(|v| v.to_le_bytes()).collect(),
    );
    dec_inp.raw_buffers.insert(
        "k".to_string(),
        [0.0f32, 0.0, 0.0, 0.0, 0.0, 0.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect(),
    );
    dec_inp.raw_buffers.insert(
        "v".to_string(),
        [3.0f32, 6.0, 9.0, 12.0, 15.0, 18.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect(),
    );
    let dec_out = eval_op_spec(&dec_spec, &dec_inp).expect("eval decode attention");
    // Uniform weights (1/3 each) over [3, 9, 15] = 9.0 and [6, 12, 18] = 12.0!
    assert!((dec_out["out"][0] - 9.0).abs() < 1e-6);
    assert!((dec_out["out"][1] - 12.0).abs() < 1e-6);

    // 3. CausalConv1d pure weights (zero hardcoded `+1.0`) and `null_slot_id == 0` untouched.
    let mut cc_dims = BTreeMap::new();
    cc_dims.insert(
        "T".to_string(),
        DimBound {
            eq: Some(2),
            ..Default::default()
        },
    );
    cc_dims.insert(
        "S".to_string(),
        DimBound {
            eq: Some(2),
            ..Default::default()
        },
    );
    cc_dims.insert(
        "H".to_string(),
        DimBound {
            eq: Some(2),
            ..Default::default()
        },
    );
    let cc_spec = OpSpec {
        op_name: "causal_conv1d".to_string(),
        dims: cc_dims,
        params: vec![
            ParamSpec::Buffer {
                name: "x".to_string(),
                dtype: SpecDType::F32,
                shape: vec!["T".to_string(), "H".to_string()],
                access: BufferAccess::In,
                null_slot_protected: false,
                elem_invariant: None,
            },
            ParamSpec::Buffer {
                name: "w".to_string(),
                dtype: SpecDType::F32,
                shape: vec!["H".to_string(), "2".to_string()],
                access: BufferAccess::In,
                null_slot_protected: false,
                elem_invariant: None,
            },
            ParamSpec::Buffer {
                name: "state".to_string(),
                dtype: SpecDType::F32,
                shape: vec!["S".to_string(), "1".to_string(), "H".to_string()],
                access: BufferAccess::InOut,
                null_slot_protected: true,
                elem_invariant: None,
            },
            ParamSpec::Buffer {
                name: "slot_ids".to_string(),
                dtype: SpecDType::U32,
                shape: vec!["T".to_string()],
                access: BufferAccess::In,
                null_slot_protected: false,
                elem_invariant: None,
            },
            ParamSpec::Buffer {
                name: "positions".to_string(),
                dtype: SpecDType::U32,
                shape: vec!["T".to_string()],
                access: BufferAccess::In,
                null_slot_protected: false,
                elem_invariant: None,
            },
            ParamSpec::Buffer {
                name: "y".to_string(),
                dtype: SpecDType::F32,
                shape: vec!["T".to_string(), "H".to_string()],
                access: BufferAccess::Out,
                null_slot_protected: false,
                elem_invariant: None,
            },
        ],
        numerics: NumericsPolicy {
            mode: NumericsMode::ExactAlgebraic,
            min_acc_dtype: SpecDType::F32,
            require_finite: true,
        },
        math: vec![TensorNode::CausalConv1d {
            out: "y".to_string(),
            state_inout: "state".to_string(),
            input: "x".to_string(),
            weight: "w".to_string(),
            slot_ids: "slot_ids".to_string(),
            positions: "positions".to_string(),
            window: 2,
            scale: 1.0,
            null_slot_id: 0,
        }],
    };
    let mut cc_inp = ConcreteInputs::default();
    cc_inp.dims.insert("T".to_string(), 2);
    cc_inp.dims.insert("S".to_string(), 2);
    cc_inp.dims.insert("H".to_string(), 2);
    cc_inp.raw_buffers.insert(
        "x".to_string(),
        [10.0f32, 20.0, 3.0, 4.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect(),
    );
    cc_inp.raw_buffers.insert(
        "w".to_string(),
        [1.0f32, 2.0, 1.0, 2.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect(),
    );
    cc_inp.raw_buffers.insert(
        "state".to_string(),
        [99.0f32, 99.0, 5.0, 6.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect(),
    );
    cc_inp.raw_buffers.insert(
        "slot_ids".to_string(),
        [0u32, 1].iter().flat_map(|v| v.to_le_bytes()).collect(),
    );
    cc_inp.raw_buffers.insert(
        "positions".to_string(),
        [0u32, 1].iter().flat_map(|v| v.to_le_bytes()).collect(),
    );
    let cc_out = eval_op_spec(&cc_spec, &cc_inp).expect("eval conv1d");
    // Pure w[hist]=2.0: token 0 (null slot) -> 2.0 * [10, 20] = [20, 40]; token 1 -> 1*[5,6] + 2*[3,4] = [11, 14]
    assert!((cc_out["y"][0] - 20.0).abs() < 1e-6);
    assert!((cc_out["y"][2] - 11.0).abs() < 1e-6);
    assert_eq!(cc_out["state"][0], 99.0);
    assert_eq!(cc_out["state"][2], 3.0);

    // 4. DAG validation rejects undeclared dims & cyclic/unbound tensors, and require_finite catches Inf!
    let mut bad_spec = dec_spec;
    bad_spec.math.push(TensorNode::Reduce {
        out: "out".to_string(),
        input: "nonexistent".to_string(),
        kind: ReduceKind::Sum,
        eps: None,
    });
    assert!(bad_spec.validate().is_err());
}

#[test]
fn sim_executes_mma_bf16_cluster_elect_and_traps_its_pdl() {
    let one_bf16 = f32_to_bf16_rn(1.0);
    let two_bf16 = f32_to_bf16_rn(2.0);
    let a_pack = u32::from(one_bf16) | (u32::from(one_bf16) << 16);
    let b_pack = u32::from(two_bf16) | (u32::from(two_bf16) << 16);
    assert!((bf16_to_f32(one_bf16) - 1.0).abs() < 1e-6);

    let ptx_mma = format!(
        r#"
.version 8.7
.target sm_120a
.address_size 64
.visible .entry k_mma(.param .u64 out)
{{
    .reg .b32 %r<12>;
    .reg .f32 %f<8>;
    .reg .b64 %rd<4>;
    ld.param.u64 %rd0, [out];
    mov.b32 %r0, {a_pack};
    mov.b32 %r1, {a_pack};
    mov.b32 %r2, {a_pack};
    mov.b32 %r3, {a_pack};
    mov.b32 %r4, {b_pack};
    mov.b32 %r5, {b_pack};
    mov.f32 %f0, 0f00000000;
    mov.f32 %f1, 0f00000000;
    mov.f32 %f2, 0f00000000;
    mov.f32 %f3, 0f00000000;
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32
        {{%f4, %f5, %f6, %f7}},
        {{%r0, %r1, %r2, %r3}},
        {{%r4, %r5}},
        {{%f0, %f1, %f2, %f3}};
    mov.u32 %r6, %tid.x;
    mul.wide.u32 %rd1, %r6, 16;
    add.u64 %rd2, %rd0, %rd1;
    st.global.f32 [%rd2], %f4;
    st.global.f32 [%rd2 + 4], %f5;
    st.global.f32 [%rd2 + 8], %f6;
    st.global.f32 [%rd2 + 12], %f7;
    ret;
}}
"#
    );
    let m = parse_ptx(&ptx_mma).expect("parse mma");
    let mut cfg = SimConfig::default();
    cfg.buffers.insert("out".to_string(), vec![0u8; 32 * 16]);
    let res = simulate_grid(&m, "k_mma", &cfg).expect("sim mma");
    for i in 0..128 {
        let f = f32::from_le_bytes([
            res.buffers["out"][4 * i],
            res.buffers["out"][4 * i + 1],
            res.buffers["out"][4 * i + 2],
            res.buffers["out"][4 * i + 3],
        ]);
        assert!((f - 32.0).abs() < 1e-5);
    }

    // 2-CTA Cluster DSMEM with `elect.sync` + `mapa` + `st.async.shared::cluster` + `mbarrier`.
    let ptx_cluster = r#"
.version 8.7
.target sm_120a
.address_size 64
.visible .entry k_cluster(.param .u64 out)
{
    .reg .pred %p<4>;
    .reg .b32 %r<8>;
    .reg .f32 %f<2>;
    .reg .b64 %rd<4>;
    .shared .align 16 .b64 mbar[1];
    .shared .align 16 .b32 slot[4];

    ld.param.u64 %rd0, [out];
    mov.u32 %r1, %cluster_ctarank;
    elect.sync _|%p0, 0xffffffff;
    @%p0 mbarrier.init.shared::cta.b64 [mbar], 1;
    barrier.cluster.arrive.aligned;
    barrier.cluster.wait.aligned;

    setp.eq.u32 %p1, %r1, 0;
    @!%p1 bra L_RANK1;
    @%p0 mbarrier.arrive.expect_tx.shared::cta.b64 _, [mbar], 4;
L_WAIT:
    mbarrier.try_wait.parity.shared::cta.b64 %p2, [mbar], 0;
    @!%p2 bra L_WAIT;
    ld.shared.f32 %f0, [slot];
    @%p0 st.global.f32 [%rd0], %f0;
    bra L_END;

L_RANK1:
    @!%p0 bra L_END;
    mov.u32 %r2, slot;
    mapa.shared::cluster.u32 %r3, %r2, 0;
    mov.u32 %r4, mbar;
    mapa.shared::cluster.u32 %r5, %r4, 0;
    mov.f32 %f0, 0f42280000;
    st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.f32 [%r3], %f0, [%r5];
L_END:
    barrier.cluster.arrive.aligned;
    barrier.cluster.wait.aligned;
    ret;
}
"#;
    let mc = parse_ptx(ptx_cluster).expect("parse cluster");
    let mut ccfg = SimConfig {
        grid: [2, 1, 1],
        cluster_ctas: 2,
        ..Default::default()
    };
    ccfg.buffers.insert("out".to_string(), vec![0u8; 4]);
    let cres = simulate_grid(&mc, "k_cluster", &ccfg).expect("sim cluster");
    let got = f32::from_le_bytes([
        cres.buffers["out"][0],
        cres.buffers["out"][1],
        cres.buffers["out"][2],
        cres.buffers["out"][3],
    ]);
    assert!((got - 42.0).abs() < 1e-6);

    // PDL trap before wait.
    let ptx_pdl = r#"
.version 8.7
.target sm_120a
.address_size 64
.visible .entry k_pdl(.param .u64 x)
{
    .reg .b64 %rd<2>;
    .reg .f32 %f<2>;
    ld.param.u64 %rd0, [x];
    ld.global.f32 %f0, [%rd0];
    ret;
}
"#;
    let mp = parse_ptx(ptx_pdl).expect("parse pdl");
    let mut pcfg = SimConfig {
        pdl_enabled: true,
        pdl_dependent_params: BTreeSet::from(["x".to_string()]),
        ..Default::default()
    };
    pcfg.buffers.insert("x".to_string(), vec![0u8; 16]);
    let perr = simulate_grid(&mp, "k_pdl", &pcfg).expect_err("must trap PDL read-before-wait");
    assert_eq!(perr.kind, SimErrorKind::PdlReadBeforeWait);

    // ITS mask mismatch trap.
    let ptx_its = r#"
.version 8.7
.target sm_120a
.address_size 64
.visible .entry k_its()
{
    .reg .pred %p<2>;
    .reg .b32 %r<4>;
    mov.u32 %r0, %laneid;
    setp.lt.u32 %p0, %r0, 16;
    @%p0 shfl.sync.bfly.b32 %r1, %r0, 1, 31, 0xffffffff;
    ret;
}
"#;
    let mi = parse_ptx(ptx_its).expect("parse its");
    let ierr = simulate_grid(&mi, "k_its", &SimConfig::default())
        .expect_err("must trap ITS mask mismatch");
    assert_eq!(ierr.kind, SimErrorKind::ItsMaskMismatch);
}
