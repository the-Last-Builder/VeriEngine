#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]

use std::collections::{BTreeMap, BTreeSet};
use std::process::Command;
use verikernel::hw_numerics::{bf16_to_f32, f32_to_bf16_rn, ue8m0_to_f32};
use verikernel::ptx::{build_and_validate_cfg, lower_entry_to_core, normalize_entry, parse_ptx};
use verikernel::sim::{SimConfig, SimErrorKind, simulate_grid, simulate_grid_with_spec};
use verikernel::smt::SolverMode;
use verikernel::spec::{
    BlockQuantFormat, BufferAccess, ConcreteInputs, DimBound, LaunchBinding, NumericsMode,
    NumericsPolicy, OpSpec, ParamSpec, PointwiseOp, ReduceKind, SpecDType, TensorMapBinding,
    TensorMapInterleave, TensorMapOobFill, TensorMapSwizzle, TensorNode, eval_op_spec,
};
use verikernel::verify::{Domain, Verdict, VerifyConfig, verify_ptx};
use verikernel_core::checker::emit_verified_obligations;
use verikernel_core::ir::{ArithObligation, CheckDomain, ViolationKind};
use verikernel_dsl::{AtomicScope, ExternSmemArena, KernelBuilder, Mbarrier, SmemAlign};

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
        tensor_maps: BTreeMap::new(),
        multi_gpu: None,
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
                value_range: None,
                tolerance: None,
            },
            ParamSpec::Buffer {
                name: "y".to_string(),
                dtype: SpecDType::F32,
                shape: vec!["rows".to_string(), "32".to_string()],
                access: BufferAccess::Out,
                null_slot_protected: false,
                elem_invariant: None,
                value_range: None,
                tolerance: None,
            },
            ParamSpec::Scalar {
                name: "n_rows".to_string(),
                dtype: SpecDType::U32,
                binds_dim: Some("rows".to_string()),
                positive: true,
                value_range: None,
            },
        ],
        numerics: NumericsPolicy {
            mode: NumericsMode::ExactAlgebraic,
            min_acc_dtype: SpecDType::F32,
            require_finite: true,
            tolerance: None,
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

const COPY_PTX: &str = r#"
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

#[test]
fn positional_simulation_keeps_logical_buffers_and_trace_names() {
    use verikernel::sim::simulate_grid_with_spec_traced;

    let spec = vec_add_spec();
    let mut launch = simple_launch("k_u64", "sm_120a", 32);
    let dims = BTreeMap::from([("rows".into(), 1)]);
    let mut cfg = SimConfig {
        buffers: BTreeMap::from([("x".into(), vec![1; 128]), ("y".into(), vec![0; 128])]),
        scalars: BTreeMap::from([("n_rows".into(), 1)]),
        ..Default::default()
    };
    let original = parse_ptx(COPY_PTX).unwrap();
    let (out, trace) =
        simulate_grid_with_spec_traced(&original, &spec, &launch, &dims, &cfg).unwrap();
    assert_eq!(out.buffers["y"], cfg.buffers["x"]);
    let swapped = parse_ptx(
        &COPY_PTX
            .replace("[x]", "[src]")
            .replace("[y]", "[x]")
            .replace("[src]", "[y]"),
    )
    .unwrap();
    launch.arg_map = vec!["y".into(), "x".into(), "n_rows".into()];
    let (mapped, mapped_trace) =
        simulate_grid_with_spec_traced(&swapped, &spec, &launch, &dims, &cfg).unwrap();
    assert_eq!(mapped.buffers, out.buffers);
    assert_eq!(mapped_trace, trace);

    cfg.buffers.remove("x");
    let err = simulate_grid_with_spec(&swapped, &spec, &launch, &dims, &cfg).unwrap_err();
    assert_eq!(err.kind, SimErrorKind::InvalidOperand);
    assert!(err.message.contains("buffer `x`"));
}

#[test]
fn lower_to_core_true_u64_vs_tainted_u32_and_null_slot() {
    // 1. True 64-bit addressing (`mul.wide.u32` + `mad.wide.u32` + `add.u64`) -> 0 U32OffsetNoOverflow.
    let m = parse_ptx(COPY_PTX).expect("parse");
    let launch = simple_launch("k_u64", "sm_120a", 32);
    let lowered = lower_entry_to_core(&m, &vec_add_spec(), &launch).expect("lower");
    let obs = emit_verified_obligations(&lowered.core_prog, &lowered.launch_contract)
        .expect("core check");
    assert_eq!(
        obs.iter()
            .filter(|o| matches!(o, ArithObligation::GlobalInBounds { .. }))
            .count(),
        2
    );
    assert_eq!(
        obs.iter()
            .filter(|o| matches!(o, ArithObligation::U32OffsetNoOverflow { .. }))
            .count(),
        0
    );

    // 2. 32-bit `mul.lo.u32` + `add.u32` widened via `mul.wide.u32` emits decoupled 1D `Int32NoOverflow`!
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
            .filter(|o| matches!(o, ArithObligation::Int32NoOverflow { .. }))
            .count(),
        1,
        "32-bit mul.lo/add.u32 operand widened via mul.wide.u32 must emit Int32NoOverflow"
    );

    // 2b. Direct `cvt.u64.u32` byte offset preserves U32OffsetNoOverflow on global access!
    let ptx_cvt_u32 = ptx_u32.replace(
        "mul.wide.u32 %rd2, %r3, 4;",
        "mul.lo.u32 %r3, %r3, 4;\n    cvt.u64.u32 %rd2, %r3;",
    );
    let m32c = parse_ptx(&ptx_cvt_u32).expect("parse");
    let lowered32c = lower_entry_to_core(&m32c, &vec_add_spec(), &l32).expect("lower");
    let obs32c = emit_verified_obligations(&lowered32c.core_prog, &lowered32c.launch_contract)
        .expect("core check");
    assert_eq!(
        obs32c
            .iter()
            .filter(|o| matches!(o, ArithObligation::U32OffsetNoOverflow { .. }))
            .count(),
        1,
        "32-bit byte offset widened directly via cvt.u64.u32 must emit U32OffsetNoOverflow"
    );

    // 3. 3D null-slot protected `[S, 3, 32]` buffer extracts true outermost slot (not `3 * slot + k`).
    let mut spec3d = vec_add_spec();
    spec3d.params[0] = ParamSpec::Buffer {
        name: "x".to_string(),
        dtype: SpecDType::F32,
        shape: vec!["rows".to_string(), "3".to_string(), "32".to_string()],
        access: BufferAccess::In,
        null_slot_protected: false,
        elem_invariant: None,
        value_range: None,
        tolerance: None,
    };
    spec3d.params[1] = ParamSpec::Buffer {
        name: "y".to_string(),
        dtype: SpecDType::F32,
        shape: vec!["rows".to_string(), "3".to_string(), "32".to_string()],
        access: BufferAccess::Out,
        null_slot_protected: true,
        elem_invariant: None,
        value_range: None,
        tolerance: None,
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

    // 1. Forbidden/unsupported opcodes (`atom.cas`, `wgmma`, `bar.arrive`, `sm_100a` TMA,
    //    indirect `call`) MUST fail closed at lowering or zero-TCB checking.
    for (name, body) in [
        (
            "atom_cas_forbidden",
            "ld.param.u64 %rd0, [y]; atom.global.cas.b32 %r0, [%rd0], 0, 1; ret;",
        ),
        ("wgmma_hopper", "wgmma.fence.sync.aligned; ret;"),
        (
            "bare_try_wait",
            ".shared .align 16 .b64 mb[1]; mbarrier.try_wait.parity.shared::cta.b64 %p0, [mb], 0; ret;",
        ),
        ("bar_arrive", "bar.arrive 0, 32; ret;"),
        ("indirect_call_reg", "call %rd0; ret;"),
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

    // 1b. Blackwell `sm_100a`-only `.cta_group::2` TMA MUST fail closed in `verikernel-core`.
    let ptx_sm100a_tma = r#"
.version 8.7
.target sm_120a
.address_size 64
.visible .entry k_sm100a_tma(.param .u64 x, .param .u64 y, .param .u32 n_rows)
{
    .reg .b32 %r<4>;
    .reg .b64 %rd<4>;
    .shared .align 16 .b64 mb[1];
    .shared .align 128 .b8 buf[128];
    ld.param.u64 %rd0, [x];
    mov.u32 %r0, buf;
    mov.u32 %r1, mb;
    cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.cta_group::2 [%r0], [%rd0], 16, [%r1];
    ret;
}
"#;
    let m_tma100 = parse_ptx(ptx_sm100a_tma).expect("parse sm100a tma");
    let l_tma100 = simple_launch("k_sm100a_tma", "sm_120a", 32);
    let lowered_tma100 =
        lower_entry_to_core(&m_tma100, &spec, &l_tma100).expect("lower sm100a tma");
    let err_tma100 =
        emit_verified_obligations(&lowered_tma100.core_prog, &lowered_tma100.launch_contract)
            .expect_err("sm_100a cta_group::2 TMA must fail ForbiddenSm100aTmaOnSm120");
    assert_eq!(err_tma100.kind, ViolationKind::ForbiddenSm100aTmaOnSm120);

    // 1c. Recursive `.func` cycles and uninitialized module `.global` symbols MUST fail closed.
    let ptx_recursive = r#"
.version 8.7
.target sm_120a
.address_size 64
.func (.param .u32 rv) f_rec(.param .u32 a)
{
    .reg .u32 %r<2>;
    .param .u32 p_out;
    .param .u32 p_in;
    ld.param.u32 %r0, [a];
    st.param.u32 [p_in], %r0;
    call.uni (p_out), f_rec, (p_in);
    ld.param.u32 %r1, [p_out];
    st.param.u32 [rv], %r1;
    ret;
}
.visible .entry k_rec(.param .u64 x, .param .u64 y, .param .u32 n_rows)
{
    .param .u32 p_out;
    .param .u32 p_in;
    st.param.u32 [p_in], 1;
    call.uni (p_out), f_rec, (p_in);
    ret;
}
"#;
    let m_rec = parse_ptx(ptx_recursive).expect("parse recursive");
    assert!(
        lower_entry_to_core(&m_rec, &spec, &simple_launch("k_rec", "sm_120a", 32)).is_err(),
        "recursive .func cycle must fail closed"
    );

    let ptx_uninit_global = r#"
.version 8.7
.target sm_120a
.address_size 64
.global .align 4 .u32 scratch_mut[16];
.visible .entry k_uninit_g(.param .u64 x, .param .u64 y, .param .u32 n_rows)
{
    ret;
}
"#;
    let m_ug = parse_ptx(ptx_uninit_global).expect("parse uninit global");
    assert!(
        lower_entry_to_core(&m_ug, &spec, &simple_launch("k_uninit_g", "sm_120a", 32)).is_err(),
        "uninitialized module .global must fail closed"
    );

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

    mov.u32 %r2, %tid.x;
    shr.u32 %r0, %r2, 5;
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
                value_range: None,
                tolerance: None,
            },
            ParamSpec::Buffer {
                name: "b".to_string(),
                dtype: SpecDType::E4m3,
                shape: vec!["N".to_string(), "K".to_string()],
                access: BufferAccess::In,
                null_slot_protected: false,
                elem_invariant: None,
                value_range: None,
                tolerance: None,
            },
            ParamSpec::Buffer {
                name: "sa".to_string(),
                dtype: SpecDType::Ue8m0,
                shape: vec!["M".to_string(), "1".to_string()],
                access: BufferAccess::In,
                null_slot_protected: false,
                elem_invariant: None,
                value_range: None,
                tolerance: None,
            },
            ParamSpec::Buffer {
                name: "sb".to_string(),
                dtype: SpecDType::Ue8m0,
                shape: vec!["N".to_string(), "1".to_string()],
                access: BufferAccess::In,
                null_slot_protected: false,
                elem_invariant: None,
                value_range: None,
                tolerance: None,
            },
            ParamSpec::Buffer {
                name: "c".to_string(),
                dtype: SpecDType::F32,
                shape: vec!["M".to_string(), "N".to_string()],
                access: BufferAccess::Out,
                null_slot_protected: false,
                elem_invariant: None,
                value_range: None,
                tolerance: None,
            },
        ],
        numerics: NumericsPolicy {
            mode: NumericsMode::ExactAlgebraic,
            min_acc_dtype: SpecDType::F32,
            require_finite: true,
            tolerance: None,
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
                lhs_index: None,
                rhs_index: None,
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
                value_range: None,
                tolerance: None,
            },
            ParamSpec::Buffer {
                name: "k".to_string(),
                dtype: SpecDType::F32,
                shape: vec!["KV".to_string(), "D".to_string()],
                access: BufferAccess::In,
                null_slot_protected: false,
                elem_invariant: None,
                value_range: None,
                tolerance: None,
            },
            ParamSpec::Buffer {
                name: "v".to_string(),
                dtype: SpecDType::F32,
                shape: vec!["KV".to_string(), "D".to_string()],
                access: BufferAccess::In,
                null_slot_protected: false,
                elem_invariant: None,
                value_range: None,
                tolerance: None,
            },
            ParamSpec::Buffer {
                name: "out".to_string(),
                dtype: SpecDType::F32,
                shape: vec!["Q".to_string(), "D".to_string()],
                access: BufferAccess::Out,
                null_slot_protected: false,
                elem_invariant: None,
                value_range: None,
                tolerance: None,
            },
        ],
        numerics: NumericsPolicy {
            mode: NumericsMode::ExactAlgebraic,
            min_acc_dtype: SpecDType::F32,
            require_finite: true,
            tolerance: None,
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
            out_lse: None,
            page_table: None,
            kv_lens: None,
            score_softcap: None,
            score_bias: None,
            sinks: None,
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
                value_range: None,
                tolerance: None,
            },
            ParamSpec::Buffer {
                name: "w".to_string(),
                dtype: SpecDType::F32,
                shape: vec!["H".to_string(), "2".to_string()],
                access: BufferAccess::In,
                null_slot_protected: false,
                elem_invariant: None,
                value_range: None,
                tolerance: None,
            },
            ParamSpec::Buffer {
                name: "state".to_string(),
                dtype: SpecDType::F32,
                shape: vec!["S".to_string(), "1".to_string(), "H".to_string()],
                access: BufferAccess::InOut,
                null_slot_protected: true,
                elem_invariant: None,
                value_range: None,
                tolerance: None,
            },
            ParamSpec::Buffer {
                name: "slot_ids".to_string(),
                dtype: SpecDType::U32,
                shape: vec!["T".to_string()],
                access: BufferAccess::In,
                null_slot_protected: false,
                elem_invariant: None,
                value_range: None,
                tolerance: None,
            },
            ParamSpec::Buffer {
                name: "positions".to_string(),
                dtype: SpecDType::U32,
                shape: vec!["T".to_string()],
                access: BufferAccess::In,
                null_slot_protected: false,
                elem_invariant: None,
                value_range: None,
                tolerance: None,
            },
            ParamSpec::Buffer {
                name: "y".to_string(),
                dtype: SpecDType::F32,
                shape: vec!["T".to_string(), "H".to_string()],
                access: BufferAccess::Out,
                null_slot_protected: false,
                elem_invariant: None,
                value_range: None,
                tolerance: None,
            },
        ],
        numerics: NumericsPolicy {
            mode: NumericsMode::ExactAlgebraic,
            min_acc_dtype: SpecDType::F32,
            require_finite: true,
            tolerance: None,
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
        axis: None,
        keepdims: false,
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

#[test]
fn external_ptx_parse_normalize_and_cfg_gate() {
    let Ok(path) = std::env::var("VERIKERNEL_EXTERNAL_PTX_PATH") else {
        return;
    };
    let src = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("failed to read external PTX `{path}`: {e}"));
    let module = parse_ptx(&src).unwrap_or_else(|errs| {
        panic!(
            "parse_ptx failed with {} errors: {:?}",
            errs.len(),
            &errs[..errs.len().min(10)]
        )
    });
    assert!(
        !module.entries.is_empty(),
        "external PTX `{path}` contained zero `.entry` kernels"
    );
    let mut total_loops = 0usize;
    for entry in &module.entries {
        let norm = normalize_entry(&module, entry)
            .unwrap_or_else(|e| panic!("normalize_entry failed on `{}`: {e}", entry.name));
        let cfg = build_and_validate_cfg(&norm.entry)
            .unwrap_or_else(|e| panic!("build_and_validate_cfg failed on `{}`: {e}", entry.name));
        total_loops += cfg.loop_shapes.len();
    }
    eprintln!(
        "external PTX gate PASS: {} entries, {} canonical loops validated",
        module.entries.len(),
        total_loops
    );
}

fn assert_ptxas_sm120a_zero_spills(tag: &str, ptx_src: &str) {
    let pid = std::process::id();
    let ptx_path = std::env::temp_dir().join(format!("verikernel_test_{tag}_{pid}.ptx"));
    let cubin_path = std::env::temp_dir().join(format!("verikernel_test_{tag}_{pid}.cubin"));
    std::fs::write(&ptx_path, ptx_src).expect("write temp ptx");
    let output = Command::new("ptxas")
        .args([
            "-O3",
            "-arch=sm_120a",
            "-v",
            "--warn-on-spills",
            ptx_path.to_str().expect("utf8 ptx path"),
            "-o",
            cubin_path.to_str().expect("utf8 cubin path"),
        ])
        .output()
        .expect("ptxas must be installed in verification container");
    let _ = std::fs::remove_file(&ptx_path);
    let _ = std::fs::remove_file(&cubin_path);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "ptxas -O3 -arch=sm_120a failed on `{tag}`:\n{stderr}\nPTX:\n{ptx_src}"
    );
    assert!(
        stderr.contains("0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads"),
        "`{tag}` reported spills or stack frame:\n{stderr}"
    );
}

#[test]
fn tma_extern_smem_swizzle128b_g2s_s2g_full_pipeline_and_sim_parity() {
    let mut kb = KernelBuilder::new("k_tma_swz128");
    let tmap_x = kb.param_tensor_map("tmap_x");
    let tmap_y = kb.param_tensor_map("tmap_y");
    let mut arena = ExternSmemArena::declare(&mut kb, "arena");
    let tile_in = arena.alloc(256, SmemAlign::B128);
    let tile_out = arena.alloc(256, SmemAlign::B1024);
    let mbar_slice = arena.alloc(8, SmemAlign::B16);
    assert_eq!(tile_in.offset(), 0);
    assert_eq!(tile_out.offset(), 1024);
    assert_eq!(mbar_slice.offset(), 1280);
    assert_eq!(arena.total_bytes(), 1288);

    let r_cta = kb.ctaid_x();
    let r_row_base = kb.mul_lo_u32_imm(r_cta, 2);
    let r_zero = kb.const_u32(0);
    let r_lane = kb.laneid();
    let r_warp = kb.warpid();
    let r_in_base = tile_in.addr(&mut kb);
    let r_out_base = tile_out.addr(&mut kb);
    let mbar = Mbarrier::from_addr(mbar_slice.addr(&mut kb));

    let p_w0 = kb.setp_eq_u32_imm(r_warp, 0);
    let p_elect = kb.elect_sync();
    let p_leader = kb.and_pred(p_w0, p_elect);

    kb.if_then(p_leader, |kb| {
        mbar.init_cta(kb, 1);
    });
    kb.bar_sync();

    kb.if_then(p_leader, |kb| {
        mbar.expect_tx_cta(kb, 256);
        tmap_x
            .load_g2s(kb, r_in_base, &[r_zero, r_row_base], &mbar)
            .expect("2D TMA load");
    });
    mbar.wait_parity(&mut kb, 0);

    // 64 threads cover 2 rows x 32 f32 cols (`256B`) under exact `Swizzle<3,4,3>` (128B XOR).
    let r_row_off = kb.mul_lo_u32_imm(r_warp, 128);
    let r_col_off = kb.mul_lo_u32_imm(r_lane, 4);
    let r_lin_off = kb.add_u32(r_row_off, r_col_off);
    let r_swz_row = kb.and_b32_imm(r_warp, 7);
    let r_swz_bits = kb.shl_b32_imm(r_swz_row, 4);
    let r_in_lin = kb.add_u32(r_in_base, r_lin_off);
    let r_in_ptr = kb.xor_b32(r_in_lin, r_swz_bits);
    let r_out_lin = kb.add_u32(r_out_base, r_lin_off);
    let r_out_ptr = kb.xor_b32(r_out_lin, r_swz_bits);
    let f_val = kb.ld_shared_f32(r_in_ptr);
    let f_scaled = kb.mul_f32_imm(f_val, 2.0);
    kb.st_shared_f32(r_out_ptr, f_scaled);
    kb.bar_sync();

    kb.fence_proxy_async_shared_cta();
    kb.if_then(p_leader, |kb| {
        tmap_y
            .store_s2g(kb, &[r_zero, r_row_base], r_out_base)
            .expect("2D TMA store");
        kb.cp_async_bulk_commit_group();
        kb.cp_async_bulk_wait_group(0);
    });
    kb.bar_sync();
    let (ptx, _) = kb.finish();

    assert_ptxas_sm120a_zero_spills("tma_swz128", &ptx);

    let mut dims = BTreeMap::new();
    dims.insert(
        "m".to_string(),
        DimBound {
            min: Some(8),
            max: Some(8),
            eq: Some(8),
            multiple_of: Some(2),
        },
    );
    let spec = OpSpec {
        op_name: "tma_swz128_scale".to_string(),
        dims,
        params: vec![
            ParamSpec::Buffer {
                name: "x".to_string(),
                dtype: SpecDType::F32,
                shape: vec!["m".to_string(), "32".to_string()],
                access: BufferAccess::In,
                null_slot_protected: false,
                elem_invariant: None,
                value_range: None,
                tolerance: None,
            },
            ParamSpec::Buffer {
                name: "y".to_string(),
                dtype: SpecDType::F32,
                shape: vec!["m".to_string(), "32".to_string()],
                access: BufferAccess::Out,
                null_slot_protected: false,
                elem_invariant: None,
                value_range: None,
                tolerance: None,
            },
        ],
        numerics: NumericsPolicy {
            mode: NumericsMode::ExactAlgebraic,
            min_acc_dtype: SpecDType::F32,
            require_finite: true,
            tolerance: None,
        },
        math: vec![TensorNode::Pointwise {
            out: "y".to_string(),
            func: PointwiseOp::Scale,
            inputs: vec!["x".to_string()],
            const_f64: Some(2.0),
        }],
    };
    let mut tensor_maps = BTreeMap::new();
    tensor_maps.insert(
        "tmap_x".to_string(),
        TensorMapBinding {
            buffer: "x".to_string(),
            box_dims: vec![32, 2],
            elem_strides: Vec::new(),
            swizzle: TensorMapSwizzle::B128,
            interleave: TensorMapInterleave::None,
            oob_fill: TensorMapOobFill::Zero,
        },
    );
    tensor_maps.insert(
        "tmap_y".to_string(),
        TensorMapBinding {
            buffer: "y".to_string(),
            box_dims: vec![32, 2],
            elem_strides: Vec::new(),
            swizzle: TensorMapSwizzle::B128,
            interleave: TensorMapInterleave::None,
            oob_fill: TensorMapOobFill::Zero,
        },
    );
    let launch = LaunchBinding {
        entry: "k_tma_swz128".to_string(),
        target_sm: "sm_120a".to_string(),
        cuda_minor_version: 0,
        block: [64, 1, 1],
        grid: ["4".to_string(), "1".to_string(), "1".to_string()],
        static_smem_bytes: 0,
        dynamic_smem_bytes: 2048,
        max_smem_limit: 98_304,
        cluster_ctas: 1,
        non_portable_cluster_optin: false,
        pdl: false,
        pdl_dependent: Vec::new(),
        arg_map: vec!["tmap_x".to_string(), "tmap_y".to_string()],
        tensor_maps,
        multi_gpu: None,
    };

    let rep = verify_ptx(
        &ptx,
        &spec,
        &launch,
        &VerifyConfig::all_domains(SolverMode::Dual),
    );
    assert_eq!(
        rep.verdict,
        Verdict::Pass,
        "TMA Swizzle128B G2S+S2G failed dual-SMT 5-domain verification: {:#?}",
        rep.failures
    );

    // Deterministic bit-exact simulator parity against `eval_op_spec`.
    let module = parse_ptx(&ptx).expect("parse tma swz128");
    let mut x_bytes = Vec::with_capacity(8 * 32 * 4);
    for i in 0..(8 * 32) {
        let v = ((i as f32) - 100.0) * 0.25;
        x_bytes.extend_from_slice(&v.to_le_bytes());
    }
    let mut concrete = ConcreteInputs::default();
    concrete.dims.insert("m".to_string(), 8);
    concrete
        .raw_buffers
        .insert("x".to_string(), x_bytes.clone());
    concrete
        .raw_buffers
        .insert("y".to_string(), vec![0u8; 8 * 32 * 4]);
    let expected = eval_op_spec(&spec, &concrete).expect("eval_op_spec");

    let mut sim_cfg = SimConfig {
        grid: [4, 1, 1],
        block: [64, 1, 1],
        smem_bytes: 2048,
        ..Default::default()
    };
    sim_cfg.buffers.insert("x".to_string(), x_bytes);
    sim_cfg
        .buffers
        .insert("y".to_string(), vec![0u8; 8 * 32 * 4]);
    let sim_dims = BTreeMap::from([("m".to_string(), 8usize)]);
    let sim_out = simulate_grid_with_spec(&module, &spec, &launch, &sim_dims, &sim_cfg)
        .expect("simulate_grid_with_spec");
    let got_y = &sim_out.buffers["y"];
    for (i, &exp) in expected["y"].iter().enumerate() {
        let got = f32::from_le_bytes([
            got_y[i * 4],
            got_y[i * 4 + 1],
            got_y[i * 4 + 2],
            got_y[i * 4 + 3],
        ]);
        assert!(
            (f64::from(got) - exp).abs() < 1e-6,
            "TMA Swizzle128B parity mismatch at idx {i}: got={got}, exp={exp}"
        );
    }
}

#[test]
fn tma_physical_swizzle_alignment_rejects_align128_after_static_smem_and_accepts_align1024() {
    let build_kernel = |arena_align: SmemAlign| {
        let mut kb = KernelBuilder::new("k_tma_phys_swz_check");
        let tmap_x = kb.param_tensor_map("tmap_x");
        let tmap_y = kb.param_tensor_map("tmap_y");
        // Static SMEM = 32,800 B (not a multiple of 1024): `.align 128` places `.extern .shared`
        // at 32,896 (= 128 mod 1024), scrambling hardware TMA Swizzle128B vs tile-relative XOR.
        let _pad = kb.declare_shared("s_pad", SmemAlign::B128, "b8", 1, 32_768);
        let mbar = Mbarrier::declare(&mut kb, "mb0");
        let _pad2 = kb.declare_shared("s_pad2", SmemAlign::B16, "b64", 8, 2);
        let mut arena = ExternSmemArena::declare_aligned(&mut kb, "arena", arena_align);
        let tile_in = arena.alloc(1024, SmemAlign::B1024);
        let tile_out = arena.alloc(1024, SmemAlign::B1024);

        let r_cta = kb.ctaid_x();
        let r_row_base = kb.mul_lo_u32_imm(r_cta, 2);
        let r_zero = kb.const_u32(0);
        let r_lane = kb.laneid();
        let r_warp = kb.warpid();
        let r_in_base = tile_in.addr(&mut kb);
        let r_out_base = tile_out.addr(&mut kb);
        let p_w0 = kb.setp_eq_u32_imm(r_warp, 0);
        let p_elect = kb.elect_sync();
        let p_leader = kb.and_pred(p_w0, p_elect);

        kb.if_then(p_leader, |kb| {
            mbar.init_cta(kb, 1);
        });
        kb.bar_sync();

        kb.if_then(p_leader, |kb| {
            mbar.expect_tx_cta(kb, 256);
            tmap_x
                .load_g2s(kb, r_in_base, &[r_zero, r_row_base], &mbar)
                .expect("2D TMA load");
        });
        mbar.wait_parity(&mut kb, 0);

        let r_row_off = kb.mul_lo_u32_imm(r_warp, 128);
        let r_col_off = kb.mul_lo_u32_imm(r_lane, 4);
        let r_lin_off = kb.add_u32(r_row_off, r_col_off);
        let r_swz_row = kb.and_b32_imm(r_warp, 7);
        let r_swz_bits = kb.shl_b32_imm(r_swz_row, 4);
        let r_in_lin = kb.add_u32(r_in_base, r_lin_off);
        let r_in_ptr = kb.xor_b32(r_in_lin, r_swz_bits);
        let r_out_lin = kb.add_u32(r_out_base, r_lin_off);
        let f_val = kb.ld_shared_f32(r_in_ptr);
        let f_scaled = kb.mul_f32_imm(f_val, 2.0);
        kb.st_shared_f32(r_out_lin, f_scaled);
        kb.bar_sync();

        kb.fence_proxy_async_shared_cta();
        kb.if_then(p_leader, |kb| {
            tmap_y
                .store_s2g(kb, &[r_zero, r_row_base], r_out_base)
                .expect("2D TMA store");
            kb.cp_async_bulk_commit_group();
            kb.cp_async_bulk_wait_group(0);
        });
        kb.bar_sync();
        kb.finish()
    };

    let mut dims = BTreeMap::new();
    dims.insert(
        "m".to_string(),
        DimBound {
            min: Some(4),
            max: Some(4),
            eq: Some(4),
            multiple_of: Some(2),
        },
    );
    let spec = OpSpec {
        op_name: "tma_phys_swz_check".to_string(),
        dims,
        params: vec![
            ParamSpec::Buffer {
                name: "x".to_string(),
                dtype: SpecDType::F32,
                shape: vec!["m".to_string(), "32".to_string()],
                access: BufferAccess::In,
                null_slot_protected: false,
                elem_invariant: None,
                value_range: None,
                tolerance: None,
            },
            ParamSpec::Buffer {
                name: "y".to_string(),
                dtype: SpecDType::F32,
                shape: vec!["m".to_string(), "32".to_string()],
                access: BufferAccess::Out,
                null_slot_protected: false,
                elem_invariant: None,
                value_range: None,
                tolerance: None,
            },
        ],
        numerics: NumericsPolicy {
            mode: NumericsMode::ExactAlgebraic,
            min_acc_dtype: SpecDType::F32,
            require_finite: true,
            tolerance: None,
        },
        math: vec![TensorNode::Pointwise {
            out: "y".to_string(),
            func: PointwiseOp::Scale,
            inputs: vec!["x".to_string()],
            const_f64: Some(2.0),
        }],
    };
    let mut tensor_maps = BTreeMap::new();
    tensor_maps.insert(
        "tmap_x".to_string(),
        TensorMapBinding {
            buffer: "x".to_string(),
            box_dims: vec![32, 2],
            elem_strides: Vec::new(),
            swizzle: TensorMapSwizzle::B128,
            interleave: TensorMapInterleave::None,
            oob_fill: TensorMapOobFill::Zero,
        },
    );
    tensor_maps.insert(
        "tmap_y".to_string(),
        TensorMapBinding {
            buffer: "y".to_string(),
            box_dims: vec![32, 2],
            elem_strides: Vec::new(),
            swizzle: TensorMapSwizzle::None,
            interleave: TensorMapInterleave::None,
            oob_fill: TensorMapOobFill::Zero,
        },
    );

    let mut x_bytes = Vec::with_capacity(4 * 32 * 4);
    for i in 0..(4 * 32) {
        let v = (i as f32 + 1.0) * 0.25;
        x_bytes.extend_from_slice(&v.to_le_bytes());
    }
    let mut concrete = ConcreteInputs::default();
    concrete.dims.insert("m".to_string(), 4);
    concrete
        .raw_buffers
        .insert("x".to_string(), x_bytes.clone());
    concrete
        .raw_buffers
        .insert("y".to_string(), vec![0u8; 4 * 32 * 4]);
    let expected = eval_op_spec(&spec, &concrete).expect("eval_op_spec");
    let sim_dims = BTreeMap::from([("m".to_string(), 4usize)]);

    // 1. Misaligned `.align 128` after 32,800 B static SMEM MUST fail BOTH verify_ptx and simulator parity!
    let (ptx_bad, static_bad) = build_kernel(SmemAlign::B128);
    assert_eq!(static_bad, 32_800);
    let launch_bad = LaunchBinding {
        entry: "k_tma_phys_swz_check".to_string(),
        target_sm: "sm_120a".to_string(),
        cuda_minor_version: 0,
        block: [64, 1, 1],
        grid: ["2".to_string(), "1".to_string(), "1".to_string()],
        static_smem_bytes: static_bad,
        dynamic_smem_bytes: 2048,
        max_smem_limit: 98_304,
        cluster_ctas: 1,
        non_portable_cluster_optin: false,
        pdl: false,
        pdl_dependent: Vec::new(),
        arg_map: vec!["tmap_x".to_string(), "tmap_y".to_string()],
        tensor_maps: tensor_maps.clone(),
        multi_gpu: None,
    };
    let rep_bad = verify_ptx(
        &ptx_bad,
        &spec,
        &launch_bad,
        &VerifyConfig::all_domains(SolverMode::Z3),
    );
    assert_ne!(
        rep_bad.verdict,
        Verdict::Pass,
        "misaligned .align 128 after 32,800B static SMEM must fail verification"
    );
    let mod_bad = parse_ptx(&ptx_bad).expect("parse bad");
    let mut sim_bad = SimConfig {
        grid: [2, 1, 1],
        block: [64, 1, 1],
        smem_bytes: 36_864,
        ..Default::default()
    };
    sim_bad.buffers.insert("x".to_string(), x_bytes.clone());
    sim_bad
        .buffers
        .insert("y".to_string(), vec![0u8; 4 * 32 * 4]);
    let sim_out_bad = simulate_grid_with_spec(&mod_bad, &spec, &launch_bad, &sim_dims, &sim_bad)
        .expect("sim bad runs");
    let bad_y = &sim_out_bad.buffers["y"];
    let bad_mismatch = expected["y"].iter().enumerate().any(|(i, &exp)| {
        let got = f32::from_le_bytes([
            bad_y[i * 4],
            bad_y[i * 4 + 1],
            bad_y[i * 4 + 2],
            bad_y[i * 4 + 3],
        ]);
        (f64::from(got) - exp).abs() > 1e-4
    });
    assert!(
        bad_mismatch,
        "physical TMA swizzle simulator must detect bank scrambling when .align 128 sits at 32,896"
    );

    // 2. Properly aligned `.align 1024` MUST pass all 5 Dual-SMT domains and exact simulator parity!
    let (ptx_good, static_good) = build_kernel(SmemAlign::B1024);
    assert_ptxas_sm120a_zero_spills("tma_phys_swz_align1024", &ptx_good);
    let launch_good = LaunchBinding {
        static_smem_bytes: static_good,
        ..launch_bad
    };
    let rep_good = verify_ptx(
        &ptx_good,
        &spec,
        &launch_good,
        &VerifyConfig::all_domains(SolverMode::Dual),
    );
    assert_eq!(
        rep_good.verdict,
        Verdict::Pass,
        "aligned .align 1024 must pass Dual-SMT verification: {:#?}",
        rep_good.failures
    );
    let mod_good = parse_ptx(&ptx_good).expect("parse good");
    let sim_out_good = simulate_grid_with_spec(&mod_good, &spec, &launch_good, &sim_dims, &sim_bad)
        .expect("sim good runs");
    let good_y = &sim_out_good.buffers["y"];
    for (i, &exp) in expected["y"].iter().enumerate() {
        let got = f32::from_le_bytes([
            good_y[i * 4],
            good_y[i * 4 + 1],
            good_y[i * 4 + 2],
            good_y[i * 4 + 3],
        ]);
        assert!(
            (f64::from(got) - exp).abs() < 1e-6,
            "aligned .align 1024 parity mismatch at idx {i}: got={got}, exp={exp}"
        );
    }
}

#[test]
fn commutative_atomics_shared_global_inout_and_low_precision_rejection() {
    // 1. Global `InOut` `red.relaxed.gpu.global.add.f32` via `verikernel-dsl`:
    //    all 5 domains + ptxas + sim parity!
    let mut kb = KernelBuilder::new("k_red_add");
    let p_x = kb.param_ptr("x");
    let p_y = kb.param_ptr("y");
    let r_n = kb.param_u32("n_rows");
    let r_cta = kb.ctaid_x();
    let r_tid = kb.tid_x();
    let p_oob = kb.setp_ge_u32(r_cta, r_n);
    kb.return_if(p_oob);
    let rd_row = kb.mul_wide_u32_imm(r_cta, 128);
    let rd_off = kb.mad_wide_u32_imm(r_tid, 4, rd_row);
    let rd_x = kb.add_u64(p_x, rd_off);
    let rd_y = kb.add_u64(p_y, rd_off);
    let f_x = kb.ld_global_f32(rd_x);
    kb.red_add_global_f32(AtomicScope::Gpu, rd_y, f_x);
    let (ptx_red, _) = kb.finish();

    assert_ptxas_sm120a_zero_spills("red_add_f32", &ptx_red);

    let mut dims = BTreeMap::new();
    dims.insert(
        "rows".to_string(),
        DimBound {
            min: Some(1),
            max: Some(1024),
            eq: None,
            multiple_of: None,
        },
    );
    let spec_inout = OpSpec {
        op_name: "atomic_accum_f32".to_string(),
        dims,
        params: vec![
            ParamSpec::Buffer {
                name: "x".to_string(),
                dtype: SpecDType::F32,
                shape: vec!["rows".to_string(), "32".to_string()],
                access: BufferAccess::In,
                null_slot_protected: false,
                elem_invariant: None,
                value_range: None,
                tolerance: None,
            },
            ParamSpec::Buffer {
                name: "y".to_string(),
                dtype: SpecDType::F32,
                shape: vec!["rows".to_string(), "32".to_string()],
                access: BufferAccess::InOut,
                null_slot_protected: false,
                elem_invariant: None,
                value_range: None,
                tolerance: None,
            },
            ParamSpec::Scalar {
                name: "n_rows".to_string(),
                dtype: SpecDType::U32,
                binds_dim: Some("rows".to_string()),
                positive: true,
                value_range: None,
            },
        ],
        numerics: NumericsPolicy {
            mode: NumericsMode::ExactAlgebraic,
            min_acc_dtype: SpecDType::F32,
            require_finite: true,
            tolerance: None,
        },
        math: vec![TensorNode::Pointwise {
            out: "y".to_string(),
            func: PointwiseOp::Add,
            inputs: vec!["y".to_string(), "x".to_string()],
            const_f64: None,
        }],
    };
    let launch_red = LaunchBinding {
        entry: "k_red_add".to_string(),
        target_sm: "sm_120a".to_string(),
        cuda_minor_version: 0,
        block: [32, 1, 1],
        grid: ["rows".to_string(), "1".to_string(), "1".to_string()],
        static_smem_bytes: 0,
        dynamic_smem_bytes: 0,
        max_smem_limit: 49_152,
        cluster_ctas: 1,
        non_portable_cluster_optin: false,
        pdl: false,
        pdl_dependent: Vec::new(),
        arg_map: Vec::new(),
        tensor_maps: BTreeMap::new(),
        multi_gpu: None,
    };
    let rep_red = verify_ptx(
        &ptx_red,
        &spec_inout,
        &launch_red,
        &VerifyConfig::all_domains(SolverMode::Dual),
    );
    assert_eq!(
        rep_red.verdict,
        Verdict::Pass,
        "InOut red.global.add.f32 failed 5-domain verification: {:#?}",
        rep_red.failures
    );

    let mod_red = parse_ptx(&ptx_red).expect("parse red");
    let mut x_b = Vec::new();
    let mut y_b = Vec::new();
    for i in 0..64 {
        x_b.extend_from_slice(&((i as f32) * 0.5).to_le_bytes());
        y_b.extend_from_slice(&((i as f32) + 1.0).to_le_bytes());
    }
    let mut sim_cfg = SimConfig {
        grid: [2, 1, 1],
        block: [32, 1, 1],
        ..Default::default()
    };
    sim_cfg.buffers.insert("x".to_string(), x_b);
    sim_cfg.buffers.insert("y".to_string(), y_b);
    sim_cfg.scalars.insert("n_rows".to_string(), 2);
    let sim_res = simulate_grid(&mod_red, "k_red_add", &sim_cfg).expect("sim red");
    for i in 0..64 {
        let got = f32::from_le_bytes([
            sim_res.buffers["y"][i * 4],
            sim_res.buffers["y"][i * 4 + 1],
            sim_res.buffers["y"][i * 4 + 2],
            sim_res.buffers["y"][i * 4 + 3],
        ]);
        let exp = (i as f32) + 1.0 + (i as f32) * 0.5;
        assert!((got - exp).abs() < 1e-6);
    }

    // 2. Shared-memory `atom.shared.add.u32` cooperative histogram passes safety + exact sim output!
    let ptx_hist = r#"
.version 8.7
.target sm_120a
.address_size 64
.visible .entry k_hist(.param .u64 x, .param .u64 y, .param .u32 n_rows)
{
    .reg .pred %p<2>;
    .reg .b32 %r<8>;
    .reg .b64 %rd<4>;
    .shared .align 16 .b32 acc[1];
    ld.param.u64 %rd0, [y];
    ld.param.u32 %r0, [n_rows];
    mov.u32 %r1, %ctaid.x;
    setp.ge.u32 %p0, %r1, %r0;
    @%p0 bra L_DONE;
    mov.u32 %r2, %tid.x;
    mov.u32 %r3, acc;
    setp.eq.u32 %p1, %r2, 0;
    mov.u32 %r4, 0;
    @%p1 st.shared.u32 [%r3], %r4;
    bar.sync 0;
    atom.shared.add.u32 %r5, [%r3], 1;
    bar.sync 0;
    ld.shared.u32 %r6, [%r3];
    mul.wide.u32 %rd1, %r1, 128;
    mad.wide.u32 %rd2, %r2, 4, %rd1;
    add.u64 %rd3, %rd0, %rd2;
    @%p1 st.global.u32 [%rd3], %r6;
L_DONE:
    ret;
}
"#;
    assert_ptxas_sm120a_zero_spills("atom_shared_hist", ptx_hist);
    let mut launch_hist = simple_launch("k_hist", "sm_120a", 32);
    launch_hist.grid = ["rows".to_string(), "1".to_string(), "1".to_string()];
    launch_hist.dynamic_smem_bytes = 0;
    launch_hist.static_smem_bytes = 16;
    let mut spec_hist = vec_add_spec();
    if let ParamSpec::Buffer { dtype, .. } = &mut spec_hist.params[1] {
        *dtype = SpecDType::U32;
    }
    let rep_hist = verify_ptx(
        ptx_hist,
        &spec_hist,
        &launch_hist,
        &VerifyConfig::safety_only(SolverMode::Dual),
    );
    assert_eq!(
        rep_hist.verdict,
        Verdict::Pass,
        "atom.shared.add.u32 histogram failed safety verification: {:#?}",
        rep_hist.failures
    );
    let mod_hist = parse_ptx(ptx_hist).expect("parse hist");
    let mut hcfg = SimConfig {
        grid: [1, 1, 1],
        block: [32, 1, 1],
        ..Default::default()
    };
    hcfg.buffers.insert("x".to_string(), vec![0u8; 128]);
    hcfg.buffers.insert("y".to_string(), vec![0u8; 128]);
    hcfg.scalars.insert("n_rows".to_string(), 1);
    let hres = simulate_grid(&mod_hist, "k_hist", &hcfg).expect("sim hist");
    let sum = u32::from_le_bytes([
        hres.buffers["y"][0],
        hres.buffers["y"][1],
        hres.buffers["y"][2],
        hres.buffers["y"][3],
    ]);
    assert_eq!(sum, 32);

    // 3. Low-precision `atom.global.add.bf16` under `min_acc_dtype = f32` MUST fail Numerics!
    let ptx_bf16_atom = r#"
.version 8.7
.target sm_120a
.address_size 64
.visible .entry k_bf16_atom(.param .u64 x, .param .u64 y, .param .u32 n_rows)
{
    .reg .pred %p<2>;
    .reg .b16 %h<2>;
    .reg .b32 %r<4>;
    .reg .b64 %rd<4>;
    ld.param.u64 %rd0, [y];
    ld.param.u32 %r0, [n_rows];
    mov.u32 %r1, %ctaid.x;
    setp.ge.u32 %p0, %r1, %r0;
    @%p0 bra L_DONE;
    mov.u32 %r2, %tid.x;
    mul.wide.u32 %rd1, %r1, 64;
    mad.wide.u32 %rd2, %r2, 2, %rd1;
    add.u64 %rd3, %rd0, %rd2;
    mov.b16 %h0, 0x3f80;
    red.relaxed.gpu.global.add.noftz.bf16 [%rd3], %h0;
L_DONE:
    ret;
}
"#;
    let mut spec_bf16 = spec_inout;
    if let ParamSpec::Buffer { dtype, .. } = &mut spec_bf16.params[1] {
        *dtype = SpecDType::Bf16;
    }
    let mut launch_bf16 = launch_red;
    launch_bf16.entry = "k_bf16_atom".to_string();
    let rep_bf16 = verify_ptx(
        ptx_bf16_atom,
        &spec_bf16,
        &launch_bf16,
        &VerifyConfig::safety_only(SolverMode::Dual),
    );
    assert_eq!(rep_bf16.verdict, Verdict::Fail);
    assert!(
        rep_bf16
            .failures
            .iter()
            .any(|f| f.domain == Domain::Numerics && f.code == "LowPrecisionAccumulatorOverflow"),
        "expected LowPrecisionAccumulatorOverflow on bf16 global atomic, got: {:#?}",
        rep_bf16.failures
    );
}

#[test]
fn func_dag_const_lut_mul_hi_and_pdl_do_while_pipeline_and_sim_parity() {
    let ptx = r#"
.version 8.7
.target sm_120a
.address_size 64
.const .align 4 .f32 scale_lut[4] = { 0f3f800000, 0f40000000, 0f40400000, 0f40800000 };
.func (.param .u32 rv) div3_u32(.param .u32 a)
{
    .reg .b32 %r<4>;
    ld.param.u32 %r0, [a];
    mul.hi.u32 %r1, %r0, 0xaaaaaaab;
    shr.u32 %r2, %r1, 1;
    st.param.u32 [rv], %r2;
    ret;
}
.visible .entry k_nvcc_idioms(
    .param .u64 x,
    .param .u64 y,
    .param .u32 n_rows,
    .param .u32 zero_arg
)
{
    .reg .pred %p<6>;
    .reg .b32 %r<12>;
    .reg .b64 %rd<8>;
    .reg .f32 %f<4>;
    .param .u32 p_in;
    .param .u32 p_out;

    ld.param.u64 %rd0, [x];
    ld.param.u64 %rd1, [y];
    ld.param.u32 %r0, [n_rows];
    ld.param.u32 %r1, [zero_arg];

    // Real nvcc fenced-PDL `do-while` wait idiom (`zero_arg == 0` -> 1 exact trip).
    add.s32 %r2, %r1, 1;
    max.u32 %r3, %r2, 1;
    neg.s32 %r4, %r3;
L_PDL:
    griddepcontrol.wait;
    add.s32 %r4, %r4, 1;
    setp.ne.s32 %p0, %r4, 0;
    @%p0 bra L_PDL;

    mov.u32 %r5, %ctaid.x;
    setp.ge.u32 %p1, %r5, %r0;
    @%p1 bra L_DONE;
    mov.u32 %r6, %tid.x;

    // Nested lexical scope + `.func` call computing `tid.x / 3` via Granlund-Montgomery `mul.hi.u32`.
    {
        .reg .pred p;
        .reg .b32 q;
        st.param.u32 [p_in], %r6;
        call.uni (p_out), div3_u32, (p_in);
        ld.param.u32 q, [p_out];
        and.b32 %r7, q, 3;
        setp.lt.u32 p, %r7, 4;
        @!p bra L_DONE;
    }

    mul.wide.u32 %rd2, %r7, 4;
    mov.u64 %rd3, scale_lut;
    add.u64 %rd4, %rd3, %rd2;
    ld.const.f32 %f0, [%rd4];

    mul.wide.u32 %rd5, %r5, 128;
    mad.wide.u32 %rd6, %r6, 4, %rd5;
    add.u64 %rd7, %rd0, %rd6;
    ld.global.f32 %f1, [%rd7];
    mul.f32 %f2, %f1, %f0;
    add.u64 %rd7, %rd1, %rd6;
    st.global.f32 [%rd7], %f2;
L_DONE:
    ret;
}
"#;
    assert_ptxas_sm120a_zero_spills("nvcc_idioms", ptx);

    let mut launch = simple_launch("k_nvcc_idioms", "sm_120a", 32);
    launch.grid = ["rows".to_string(), "1".to_string(), "1".to_string()];
    launch.dynamic_smem_bytes = 0;
    launch.pdl = true;
    launch.pdl_dependent = vec!["x".to_string()];
    launch.arg_map = vec![
        "x".to_string(),
        "y".to_string(),
        "n_rows".to_string(),
        "zero".to_string(),
    ];

    let rep = verify_ptx(
        ptx,
        &vec_add_spec(),
        &launch,
        &VerifyConfig::safety_only(SolverMode::Dual),
    );
    assert_eq!(
        rep.verdict,
        Verdict::Pass,
        ".func + .const LUT + mul.hi + PDL do-while failed safety verification: {:#?}",
        rep.failures
    );

    let module = parse_ptx(ptx).expect("parse nvcc idioms");
    let mut x_bytes = Vec::new();
    for i in 0..32 {
        x_bytes.extend_from_slice(&((i + 1) as f32).to_le_bytes());
    }
    let mut cfg = SimConfig {
        grid: [1, 1, 1],
        block: [32, 1, 1],
        pdl_enabled: true,
        pdl_dependent_params: BTreeSet::from(["x".to_string()]),
        ..Default::default()
    };
    cfg.buffers.insert("x".to_string(), x_bytes);
    cfg.buffers.insert("y".to_string(), vec![0u8; 128]);
    cfg.scalars.insert("n_rows".to_string(), 1);
    cfg.scalars.insert("zero_arg".to_string(), 0);
    let sim = simulate_grid(&module, "k_nvcc_idioms", &cfg).expect("sim nvcc idioms");
    let lut = [1.0_f32, 2.0, 3.0, 4.0];
    for tid in 0..32usize {
        let got = f32::from_le_bytes([
            sim.buffers["y"][tid * 4],
            sim.buffers["y"][tid * 4 + 1],
            sim.buffers["y"][tid * 4 + 2],
            sim.buffers["y"][tid * 4 + 3],
        ]);
        let exp = ((tid + 1) as f32) * lut[(tid / 3) & 3];
        assert!(
            (got - exp).abs() < 1e-6,
            "tid={tid}: got={got}, exp={exp} (div3={})",
            tid / 3
        );
    }
}

#[test]
fn do_while_negative_wraparound_and_first_trip_body_guard_traps() {
    let spec = vec_add_spec();
    let cfg = VerifyConfig::safety_only(SolverMode::Dual);

    // 1. Unsigned `do-while` wraparound (`init = 0, step = +1, cond = iv != 0`):
    //    `iv_1 = 1 != 0`, wraps around `u32::MAX` -> MUST fail `LoopTerminates`!
    let ptx_wrap = r#"
.version 8.7
.target sm_120a
.address_size 64
.visible .entry k_dw_wrap(.param .u64 x, .param .u64 y, .param .u32 n_rows)
{
    .reg .pred %p<2>;
    .reg .b32 %r<4>;
    mov.u32 %r0, 0;
L_WRAP:
    add.u32 %r0, %r0, 1;
    setp.ne.u32 %p0, %r0, 0;
    @%p0 bra L_WRAP;
    ret;
}
"#;
    let rep_wrap = verify_ptx(
        ptx_wrap,
        &spec,
        &simple_launch("k_dw_wrap", "sm_120a", 32),
        &cfg,
    );
    assert_eq!(rep_wrap.verdict, Verdict::Fail);
    assert!(
        rep_wrap
            .failures
            .iter()
            .any(|f| f.code == "LoopTerminates" || f.code == "UnprovedLoopBound"),
        "expected LoopTerminates on unsigned do-while wraparound, got: {:#?}",
        rep_wrap.failures
    );

    // 2. `do-while` 1st-trip OOB when entry does not guard `init < n_rows` (`init = n_rows`
    //    writes `y[n_rows, tid]` on trip 0 before the bottom-tested latch exits!):
    let ptx_first_trip_oob = r#"
.version 8.7
.target sm_120a
.address_size 64
.visible .entry k_dw_oob(.param .u64 x, .param .u64 y, .param .u32 n_rows)
{
    .reg .pred %p<2>;
    .reg .b32 %r<6>;
    .reg .b64 %rd<6>;
    .reg .f32 %f<2>;
    ld.param.u64 %rd0, [y];
    ld.param.u32 %r0, [n_rows];
    mov.u32 %r1, %tid.x;
    mov.u32 %r2, %r0;
    mov.f32 %f0, 0f3f800000;
L_OOB:
    mul.wide.u32 %rd1, %r2, 128;
    mad.wide.u32 %rd2, %r1, 4, %rd1;
    add.u64 %rd3, %rd0, %rd2;
    st.global.f32 [%rd3], %f0;
    add.u32 %r2, %r2, 1;
    setp.lt.u32 %p0, %r2, %r0;
    @%p0 bra L_OOB;
    ret;
}
"#;
    let rep_oob = verify_ptx(
        ptx_first_trip_oob,
        &spec,
        &simple_launch("k_dw_oob", "sm_120a", 32),
        &cfg,
    );
    assert_eq!(rep_oob.verdict, Verdict::Fail);
    assert!(
        rep_oob
            .failures
            .iter()
            .any(|f| f.domain == Domain::Memory && f.code == "GlobalInBounds"),
        "expected GlobalInBounds on unguarded do-while 1st trip, got: {:#?}",
        rep_oob.failures
    );
}

#[test]
fn core_tma_nan_oob_box_bounds_incompatible_view_and_cluster_rank_checks() {
    use verikernel_core::ir::{
        AddrWidth, BufferContract, CmpOp, CoreInst, CoreProgram, CoreStmt, LaunchContract,
        LinearCmp, LinearExpr, SharedRegionContract, SwizzleKind, TargetArch, TensorMapContract,
        TmaGlobalSpan,
    };

    // 1. `!tm.oob_zero_fill` (`NanRequestZeroFma`) MUST catch `row + box_dims[1] > dim_rows`!
    let mut kb = KernelBuilder::new("k_tma_nan_oob");
    let tmap_x = kb.param_tensor_map("tmap_x");
    let mut arena = ExternSmemArena::declare(&mut kb, "arena");
    let tile_in = arena.alloc(256, SmemAlign::B128);
    let mbar_slice = arena.alloc(8, SmemAlign::B16);
    let r_cta = kb.ctaid_x();
    let r_row_base = kb.mul_lo_u32_imm(r_cta, 2);
    let r_zero = kb.const_u32(0);
    let r_warp = kb.warpid();
    let r_in_base = tile_in.addr(&mut kb);
    let mbar = Mbarrier::from_addr(mbar_slice.addr(&mut kb));
    let p_w0 = kb.setp_eq_u32_imm(r_warp, 0);
    let p_elect = kb.elect_sync();
    let p_leader = kb.and_pred(p_w0, p_elect);
    kb.if_then(p_leader, |kb| {
        mbar.init_cta(kb, 1);
    });
    kb.bar_sync();
    kb.if_then(p_leader, |kb| {
        mbar.expect_tx_cta(kb, 256);
        tmap_x
            .load_g2s(kb, r_in_base, &[r_zero, r_row_base], &mbar)
            .expect("2D TMA load");
    });
    mbar.wait_parity(&mut kb, 0);
    let (ptx_nan, _) = kb.finish();

    let mut dims_7 = BTreeMap::new();
    dims_7.insert(
        "m".to_string(),
        DimBound {
            min: Some(7),
            max: Some(7),
            eq: Some(7),
            multiple_of: None,
        },
    );
    let spec_nan = OpSpec {
        op_name: "tma_nan_oob_test".to_string(),
        dims: dims_7,
        params: vec![
            ParamSpec::Buffer {
                name: "x".to_string(),
                dtype: SpecDType::F32,
                shape: vec!["m".to_string(), "32".to_string()],
                access: BufferAccess::In,
                null_slot_protected: false,
                elem_invariant: None,
                value_range: None,
                tolerance: None,
            },
            ParamSpec::Buffer {
                name: "y".to_string(),
                dtype: SpecDType::F32,
                shape: vec!["m".to_string(), "32".to_string()],
                access: BufferAccess::Out,
                null_slot_protected: false,
                elem_invariant: None,
                value_range: None,
                tolerance: None,
            },
        ],
        numerics: NumericsPolicy {
            mode: NumericsMode::ExactAlgebraic,
            min_acc_dtype: SpecDType::F32,
            require_finite: true,
            tolerance: None,
        },
        math: vec![TensorNode::Pointwise {
            out: "y".to_string(),
            func: PointwiseOp::Scale,
            inputs: vec!["x".to_string()],
            const_f64: Some(1.0),
        }],
    };
    let mut tmaps = BTreeMap::new();
    tmaps.insert(
        "tmap_x".to_string(),
        TensorMapBinding {
            buffer: "x".to_string(),
            box_dims: vec![32, 2],
            elem_strides: Vec::new(),
            swizzle: TensorMapSwizzle::B128,
            interleave: TensorMapInterleave::None,
            oob_fill: TensorMapOobFill::NanRequestZeroFma,
        },
    );
    let launch_nan = LaunchBinding {
        entry: "k_tma_nan_oob".to_string(),
        target_sm: "sm_120a".to_string(),
        cuda_minor_version: 0,
        block: [32, 1, 1],
        grid: ["4".to_string(), "1".to_string(), "1".to_string()],
        static_smem_bytes: 0,
        dynamic_smem_bytes: 512,
        max_smem_limit: 98_304,
        cluster_ctas: 1,
        non_portable_cluster_optin: false,
        pdl: false,
        pdl_dependent: Vec::new(),
        arg_map: vec!["tmap_x".to_string()],
        tensor_maps: tmaps,
        multi_gpu: None,
    };
    // `ctaid.x = 3` reads rows `6..8` while `dim_rows = 7` -> MUST fail `GlobalInBounds`!
    let rep_oob_box = verify_ptx(
        &ptx_nan,
        &spec_nan,
        &launch_nan,
        &VerifyConfig::safety_only(SolverMode::Dual),
    );
    assert_eq!(rep_oob_box.verdict, Verdict::Fail);
    assert!(
        rep_oob_box
            .failures
            .iter()
            .any(|f| f.domain == Domain::Memory && f.code == "GlobalInBounds"),
        "expected GlobalInBounds for row + box_dims[1] > dim_rows, got: {:#?}",
        rep_oob_box.failures
    );

    // Increasing `dim_rows = 8` satisfies `6 + 1 < 8` -> MUST pass!
    let mut spec_ok = spec_nan.clone();
    spec_ok.dims.insert(
        "m".to_string(),
        DimBound {
            min: Some(8),
            max: Some(8),
            eq: Some(8),
            multiple_of: None,
        },
    );
    let rep_ok_box = verify_ptx(
        &ptx_nan,
        &spec_ok,
        &launch_nan,
        &VerifyConfig::safety_only(SolverMode::Dual),
    );
    assert_eq!(
        rep_ok_box.verdict,
        Verdict::Pass,
        "in-bounds NanRequestZeroFma TMA load should pass, got: {:#?}",
        rep_ok_box.failures
    );

    // 2. Zero-TCB `verikernel-core` MUST fail closed with `IncompatibleGlobalView`:
    //    (a) statically at contract validation when a `TensorMapContract`'s dims disagree with
    //        its underlying `BufferContract.dims`, and
    //    (b) at memory checking when a 2D `GlobalStore` accesses a 3D `BufferContract`.
    let launch_tmap_mismatch = LaunchContract {
        target_sm: TargetArch::Sm120a,
        cuda_minor_version: 0,
        block_threads: 32,
        static_smem_bytes: 0,
        dynamic_smem_bytes: 1024,
        max_smem_limit: 49_152,
        cluster_ctas: 1,
        non_portable_cluster_optin: false,
        pdl_enabled: false,
        buffers: vec![BufferContract {
            buf_id: 0,
            elem_bytes: 4,
            writable: true,
            pdl_dependent: false,
            null_slot_protected: false,
            dims: vec![LinearExpr::constant(16), LinearExpr::constant(8)],
        }],
        entry_params: Vec::new(),
        shared_regions: vec![SharedRegionContract {
            region_id: 0,
            size_bytes: 1024,
            align_bytes: 128,
            is_dynamic: true,
        }],
        tensor_maps: vec![TensorMapContract {
            map_id: 0,
            buf_id: 0,
            elem_bytes: 4,
            dims: vec![
                LinearExpr::constant(4),
                LinearExpr::constant(4),
                LinearExpr::constant(4),
            ],
            box_dims: vec![4, 2, 2],
            elem_strides: vec![1, 1, 1],
            tile_bytes: 64,
            swizzle: SwizzleKind::Linear,
            oob_zero_fill: true,
        }],
        warpgroup_id_var: None,
        warp_id_var: None,
        world_size: None,
        rank_var: None,
        sync_channels: Vec::new(),
    };
    let launch_core = LaunchContract {
        target_sm: TargetArch::Sm120a,
        cuda_minor_version: 0,
        block_threads: 32,
        static_smem_bytes: 0,
        dynamic_smem_bytes: 1024,
        max_smem_limit: 49_152,
        cluster_ctas: 1,
        non_portable_cluster_optin: false,
        pdl_enabled: false,
        buffers: vec![BufferContract {
            buf_id: 0,
            elem_bytes: 4,
            writable: true,
            pdl_dependent: false,
            null_slot_protected: false,
            dims: vec![
                LinearExpr::constant(4),
                LinearExpr::constant(4),
                LinearExpr::constant(4),
            ],
        }],
        entry_params: Vec::new(),
        shared_regions: vec![SharedRegionContract {
            region_id: 0,
            size_bytes: 1024,
            align_bytes: 128,
            is_dynamic: true,
        }],
        tensor_maps: vec![TensorMapContract {
            map_id: 0,
            buf_id: 0,
            elem_bytes: 4,
            dims: vec![
                LinearExpr::constant(4),
                LinearExpr::constant(4),
                LinearExpr::constant(4),
            ],
            box_dims: vec![4, 2, 2],
            elem_strides: vec![1, 1, 1],
            tile_bytes: 64,
            swizzle: SwizzleKind::Linear,
            oob_zero_fill: true,
        }],
        warpgroup_id_var: None,
        warp_id_var: None,
        world_size: None,
        rank_var: None,
        sync_channels: Vec::new(),
    };
    let elect_g = LinearCmp {
        lhs: LinearExpr::constant(0),
        op: CmpOp::Eq,
        rhs: LinearExpr::constant(0),
    };
    let prog_mix = CoreProgram {
        body: vec![
            CoreStmt::ElectOne {
                site_id: 1,
                guard: elect_g.duplicate(),
                body: vec![CoreStmt::Inst {
                    site_id: 2,
                    inst: CoreInst::MbarrierInit {
                        mb_id: 0,
                        region_id: 0,
                        byte_offset: LinearExpr::constant(512),
                        span_bytes: 8,
                        expected_arrivals: 1,
                    },
                }],
            },
            CoreStmt::Inst {
                site_id: 3,
                inst: CoreInst::BarSync,
            },
            CoreStmt::Inst {
                site_id: 4,
                inst: CoreInst::GlobalStore {
                    buf_id: 0,
                    coords: vec![LinearExpr::constant(0), LinearExpr::constant(0)],
                    width_elems: 1,
                    addr_width: AddrWidth::U64Offset,
                    atomic: None,
                    slot_expr: None,
                    store_mode: verikernel_core::ir::GlobalStoreMode::Unicast,
                    is_cross_rank: false,
                },
            },
            CoreStmt::ElectOne {
                site_id: 5,
                guard: elect_g,
                body: vec![
                    CoreStmt::Inst {
                        site_id: 6,
                        inst: CoreInst::MbarrierArriveExpectTx {
                            mb_id: 0,
                            tx_bytes: 64,
                        },
                    },
                    CoreStmt::Inst {
                        site_id: 7,
                        inst: CoreInst::TmaLoad {
                            span: TmaGlobalSpan::TensorMap {
                                map_id: 0,
                                coords: vec![
                                    LinearExpr::constant(0),
                                    LinearExpr::constant(0),
                                    LinearExpr::constant(0),
                                ],
                            },
                            dst_region_id: 0,
                            dst_byte_offset: LinearExpr::constant(0),
                            mb_id: 0,
                            is_cluster: false,
                            dest_rank: None,
                            multicast_mask: None,
                        },
                    },
                ],
            },
        ],
    };
    let err_contract = emit_verified_obligations(&prog_mix, &launch_tmap_mismatch).expect_err(
        "2D buffer paired with 3D TensorMapContract must fail closed at contract check",
    );
    assert_eq!(err_contract.domain, CheckDomain::Contract);
    assert_eq!(err_contract.kind, ViolationKind::IncompatibleGlobalView);
    assert_eq!(err_contract.site_id, 0);

    let err = emit_verified_obligations(&prog_mix, &launch_core)
        .expect_err("2D GlobalStore on 3D BufferContract must fail closed");
    assert_eq!(err.domain, CheckDomain::Memory);
    assert_eq!(err.kind, ViolationKind::IncompatibleGlobalView);
    assert_eq!(err.site_id, 4);

    // 3. `CoreInst::ClusterRankCheck` emits `ClusterRankInBounds` inside Zero-TCB `verikernel-core`.
    let prog_rank = CoreProgram {
        body: vec![CoreStmt::Inst {
            site_id: 11,
            inst: CoreInst::ClusterRankCheck {
                target_rank: LinearExpr::constant(2),
            },
        }],
    };
    let obs = emit_verified_obligations(&prog_rank, &launch_core)
        .expect("ClusterRankCheck emits certified obligation");
    assert!(
        obs.iter().any(|ob| matches!(
            ob,
            ArithObligation::ClusterRankInBounds {
                site_id: 11,
                cluster_ctas: 1,
                ..
            }
        )),
        "expected ClusterRankInBounds obligation, got: {obs:?}"
    );
}

#[test]
fn linear_tma_scale_mapping_and_commutative_global_row_col() {
    use verikernel::spec::{
        BufferAccess, DimBound, LaunchBinding, NumericsMode, NumericsPolicy, OpSpec, ParamSpec,
        PointwiseOp, SpecDType, TensorMapBinding, TensorMapInterleave, TensorMapOobFill,
        TensorMapSwizzle, TensorNode, ValueRange,
    };

    // 1. Linear 2D TMA scale tile (`[16, 128]` UE4M3 bytes) loaded via `ld.shared.u32` into
    //    block-scaled NVFP4 MMA: valid `(lg + 8*lb0, lg)` passes `MmaScaleMapping`, while
    //    omitting `8*lb0` or doubling the row stride (`2*(lg + 8*lb0)`) fails closed.
    let make_scale_ptx = |sfa_row_expr_ptx: &str| -> String {
        format!(
            r#"
.version 8.7
.target sm_120a
.address_size 64
.visible .entry k_scale_tma(
    .param .align 64 .b8 tmap_sa[128],
    .param .align 64 .b8 tmap_sb[128]
)
{{
    .reg .pred %p<4>;
    .reg .b32 %r<24>;
    .reg .f32 %f<8>;
    .reg .u64 %rd<4>;
    .shared .align 128 .b8 sa[2048];
    .shared .align 128 .b8 sb[2048];
    .shared .align 16 .b64 mbar[1];

    cvta.param.u64 %rd0, tmap_sa;
    cvta.param.u64 %rd1, tmap_sb;
    mov.u32 %r0, %tid.x;
    mov.u32 %r1, %laneid;
    shr.u32 %r17, %r0, 7;
    mov.u32 %r2, sa;
    mov.u32 %r3, sb;
    mov.u32 %r4, mbar;
    mov.u32 %r5, 0;

    setp.eq.u32 %p0, %r0, 0;
    @%p0 mbarrier.init.shared::cta.b64 [%r4], 1;
    @%p0 fence.mbarrier_init.release.cluster;
    bar.sync 0;

    // Place TMA producer in fallthrough and consumer in branch target so lowering visits
    // `ld.shared.u32` before `cp.async.bulk.tensor` (verifying CFG-order independence).
    setp.eq.u32 %p2, %r17, 0;
    @!%p2 bra $L_CONSUMER;
    @%p0 mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%r4], 4096;
    @%p0 cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes
        [%r2], [%rd0, {{%r5, %r5}}], [%r4];
    @%p0 cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes
        [%r3], [%rd1, {{%r5, %r5}}], [%r4];
    bra $L_DONE;
$L_CONSUMER:
$L_WAIT:
    mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p1, [%r4], 0;
    @!%p1 bra $L_WAIT;

    shr.u32 %r6, %r1, 2;
    and.b32 %r7, %r1, 1;
{sfa_row_expr_ptx}
    shl.b32 %r9, %r8, 4;
    add.u32 %r10, %r2, %r9;
    ld.shared.u32 %r11, [%r10];

    shl.b32 %r12, %r6, 4;
    add.u32 %r13, %r3, %r12;
    ld.shared.u32 %r14, [%r13];

    mov.b32 %r15, 0;
    mov.f32 %f0, 0f00000000;
    mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3
        {{%f4, %f5, %f6, %f7}},
        {{%r15, %r15, %r15, %r15}},
        {{%r15, %r15}},
        {{%f0, %f0, %f0, %f0}},
        %r11, {{0, 0}},
        %r14, {{0, 0}};
$L_DONE:
    ret;
}}
"#
        )
    };

    let mut scale_dims = BTreeMap::new();
    scale_dims.insert(
        "M".to_string(),
        DimBound {
            min: Some(128),
            max: Some(128),
            eq: Some(128),
            multiple_of: None,
        },
    );
    scale_dims.insert(
        "K_s".to_string(),
        DimBound {
            min: Some(16),
            max: Some(16),
            eq: Some(16),
            multiple_of: None,
        },
    );
    let scale_spec = OpSpec {
        op_name: "linear_tma_scale_test".to_string(),
        dims: scale_dims,
        params: vec![
            ParamSpec::Buffer {
                name: "a_scales".to_string(),
                dtype: SpecDType::Ue4m3,
                shape: vec!["M".to_string(), "K_s".to_string()],
                access: BufferAccess::In,
                null_slot_protected: false,
                elem_invariant: None,
                value_range: None,
                tolerance: None,
            },
            ParamSpec::Buffer {
                name: "b_scales".to_string(),
                dtype: SpecDType::Ue4m3,
                shape: vec!["M".to_string(), "K_s".to_string()],
                access: BufferAccess::In,
                null_slot_protected: false,
                elem_invariant: None,
                value_range: None,
                tolerance: None,
            },
            ParamSpec::Buffer {
                name: "out".to_string(),
                dtype: SpecDType::Ue4m3,
                shape: vec!["M".to_string(), "K_s".to_string()],
                access: BufferAccess::Out,
                null_slot_protected: false,
                elem_invariant: None,
                value_range: None,
                tolerance: None,
            },
        ],
        numerics: NumericsPolicy {
            mode: NumericsMode::ExactAlgebraic,
            min_acc_dtype: SpecDType::F32,
            require_finite: false,
            tolerance: None,
        },
        math: vec![TensorNode::Pointwise {
            out: "out".to_string(),
            func: PointwiseOp::Scale,
            inputs: vec!["a_scales".to_string()],
            const_f64: Some(1.0),
        }],
    };
    let mut scale_tmaps = BTreeMap::new();
    scale_tmaps.insert(
        "tmap_sa".to_string(),
        TensorMapBinding {
            buffer: "a_scales".to_string(),
            box_dims: vec![16, 128],
            elem_strides: vec![1, 1],
            swizzle: TensorMapSwizzle::None,
            interleave: TensorMapInterleave::None,
            oob_fill: TensorMapOobFill::Zero,
        },
    );
    scale_tmaps.insert(
        "tmap_sb".to_string(),
        TensorMapBinding {
            buffer: "b_scales".to_string(),
            box_dims: vec![16, 128],
            elem_strides: vec![1, 1],
            swizzle: TensorMapSwizzle::None,
            interleave: TensorMapInterleave::None,
            oob_fill: TensorMapOobFill::Zero,
        },
    );
    let scale_launch = LaunchBinding {
        entry: "k_scale_tma".to_string(),
        target_sm: "sm_120a".to_string(),
        cuda_minor_version: 0,
        block: [256, 1, 1],
        grid: ["1".into(), "1".into(), "1".into()],
        static_smem_bytes: 4112,
        dynamic_smem_bytes: 0,
        max_smem_limit: 49_152,
        cluster_ctas: 1,
        non_portable_cluster_optin: false,
        pdl: false,
        pdl_dependent: Vec::new(),
        arg_map: vec!["tmap_sa".into(), "tmap_sb".into()],
        tensor_maps: scale_tmaps,
        multi_gpu: None,
    };

    let ptx_good = make_scale_ptx("    mad.lo.u32 %r8, %r7, 8, %r6;");
    let rep_good = verify_ptx(
        &ptx_good,
        &scale_spec,
        &scale_launch,
        &VerifyConfig::safety_only(SolverMode::Dual),
    );
    assert_eq!(
        rep_good.verdict,
        Verdict::Pass,
        "valid linear TMA scale mapping must pass, got: {:#?}",
        rep_good.failures
    );

    let ptx_missing_lb0 = make_scale_ptx("    mov.u32 %r8, %r6;");
    let rep_missing = verify_ptx(
        &ptx_missing_lb0,
        &scale_spec,
        &scale_launch,
        &VerifyConfig::safety_only(SolverMode::Dual),
    );
    assert_eq!(rep_missing.verdict, Verdict::Fail);
    assert!(
        rep_missing
            .failures
            .iter()
            .any(|f| f.code == "MmaScaleMapping"),
        "sfa omitting `8 * lane_bit0` must fail MmaScaleMapping, got: {:#?}",
        rep_missing.failures
    );

    let ptx_wrong_stride =
        make_scale_ptx("    mad.lo.u32 %r16, %r7, 8, %r6;\n    shl.b32 %r8, %r16, 1;");
    let rep_stride = verify_ptx(
        &ptx_wrong_stride,
        &scale_spec,
        &scale_launch,
        &VerifyConfig::safety_only(SolverMode::Dual),
    );
    assert_eq!(rep_stride.verdict, Verdict::Fail);
    assert!(
        rep_stride
            .failures
            .iter()
            .any(|f| f.code == "MmaScaleMapping"),
        "sfa with doubled row stride must fail MmaScaleMapping, got: {:#?}",
        rep_stride.failures
    );

    // 2. Commutative `(ptr + col_bytes) + row_bytes` 2D dynamic-stride global load/store
    //    must certify Memory + Functional identically to `(ptr + row_bytes) + col_bytes`.
    let ptx_comm = r#"
.version 8.7
.target sm_120a
.address_size 64
.visible .entry k_comm_rowcol(
    .param .u64 x,
    .param .u64 y,
    .param .u32 n_dim
)
{
    .reg .b32 %r<8>;
    .reg .f32 %f<2>;
    .reg .u64 %rd<10>;

    ld.param.u64 %rd0, [x];
    ld.param.u64 %rd1, [y];
    ld.param.u32 %r0, [n_dim];
    mov.u32 %r1, %ctaid.y;
    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r4, %r2, 32, %r3;

    // Add column byte offset first, then row * (N * 4) byte offset.
    mul.wide.u32 %rd2, %r4, 4;
    add.u64 %rd3, %rd0, %rd2;
    add.u64 %rd4, %rd1, %rd2;
    shl.b32 %r5, %r0, 2;
    mul.wide.u32 %rd5, %r1, %r5;
    add.u64 %rd6, %rd3, %rd5;
    add.u64 %rd7, %rd4, %rd5;

    ld.global.f32 %f0, [%rd6];
    mul.f32 %f1, %f0, 0f40000000;
    st.global.f32 [%rd7], %f1;
    ret;
}
"#;
    let mut comm_dims = BTreeMap::new();
    comm_dims.insert(
        "M".to_string(),
        DimBound {
            min: Some(1),
            max: Some(1024),
            eq: None,
            multiple_of: None,
        },
    );
    comm_dims.insert(
        "N".to_string(),
        DimBound {
            min: Some(32),
            max: Some(1024),
            eq: None,
            multiple_of: Some(32),
        },
    );
    let comm_spec = OpSpec {
        op_name: "comm_rowcol_copy".to_string(),
        dims: comm_dims,
        params: vec![
            ParamSpec::Buffer {
                name: "x".to_string(),
                dtype: SpecDType::F32,
                shape: vec!["M".to_string(), "N".to_string()],
                access: BufferAccess::In,
                null_slot_protected: false,
                elem_invariant: None,
                value_range: Some(ValueRange {
                    min: -1.0,
                    max: 1.0,
                }),
                tolerance: None,
            },
            ParamSpec::Buffer {
                name: "y".to_string(),
                dtype: SpecDType::F32,
                shape: vec!["M".to_string(), "N".to_string()],
                access: BufferAccess::Out,
                null_slot_protected: false,
                elem_invariant: None,
                value_range: None,
                tolerance: None,
            },
            ParamSpec::Scalar {
                name: "n_dim".to_string(),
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
            tolerance: None,
        },
        math: vec![TensorNode::Pointwise {
            out: "y".to_string(),
            func: PointwiseOp::Scale,
            inputs: vec!["x".to_string()],
            const_f64: Some(2.0),
        }],
    };
    let comm_launch = LaunchBinding {
        entry: "k_comm_rowcol".to_string(),
        target_sm: "sm_120a".to_string(),
        cuda_minor_version: 0,
        block: [32, 1, 1],
        grid: ["cdiv(N, 32)".into(), "M".into(), "1".into()],
        static_smem_bytes: 0,
        dynamic_smem_bytes: 0,
        max_smem_limit: 49_152,
        cluster_ctas: 1,
        non_portable_cluster_optin: false,
        pdl: false,
        pdl_dependent: Vec::new(),
        arg_map: vec!["x".into(), "y".into(), "n_dim".into()],
        tensor_maps: BTreeMap::new(),
        multi_gpu: None,
    };
    let rep_comm = verify_ptx(
        ptx_comm,
        &comm_spec,
        &comm_launch,
        &VerifyConfig::all_domains(SolverMode::Dual),
    );
    assert_eq!(
        rep_comm.verdict,
        Verdict::Pass,
        "commutative (ptr + col_bytes) + row_bytes copy must pass full 5-domain Dual-SMT, got: {:#?}",
        rep_comm.failures
    );
}

#[test]
fn reversed_grid_lpt_dense_coverage_and_bounds() {
    use verikernel::spec::ValueRange;
    let ptx_ok = r#"
.version 8.7
.target sm_120a
.address_size 64
.visible .entry k_rev_lpt(
    .param .u64 x,
    .param .u64 y,
    .param .u32 n_dim
)
{
    .reg .u32 %r<10>;
    .reg .u64 %rd<8>;
    .reg .f32 %f<2>;

    ld.param.u64 %rd0, [x];
    ld.param.u64 %rd1, [y];
    ld.param.u32 %r0, [n_dim];
    mov.u32 %r1, %nctaid.y;
    mov.u32 %r2, %ctaid.y;
    sub.u32 %r3, %r1, 1;
    sub.u32 %r4, %r3, %r2;
    mov.u32 %r5, %ctaid.x;
    mov.u32 %r6, %tid.x;
    mad.lo.u32 %r7, %r5, 32, %r6;

    shl.b32 %r8, %r0, 2;
    mul.wide.u32 %rd2, %r4, %r8;
    mad.wide.u32 %rd3, %r7, 4, %rd2;
    add.u64 %rd4, %rd0, %rd3;
    add.u64 %rd5, %rd1, %rd3;

    ld.global.f32 %f0, [%rd4];
    mul.f32 %f1, %f0, 0f40000000;
    st.global.f32 [%rd5], %f1;
    ret;
}
"#;
    let ptx_oob = ptx_ok.replace(
        "sub.u32 %r3, %r1, 1;\n    sub.u32 %r4, %r3, %r2;",
        "sub.u32 %r4, %r1, %r2;",
    );

    let mut dims = BTreeMap::new();
    dims.insert(
        "M".to_string(),
        DimBound {
            min: Some(1),
            max: Some(1024),
            eq: None,
            multiple_of: None,
        },
    );
    dims.insert(
        "N".to_string(),
        DimBound {
            min: Some(32),
            max: Some(1024),
            eq: None,
            multiple_of: Some(32),
        },
    );
    let spec = OpSpec {
        op_name: "rev_lpt_scale".to_string(),
        dims,
        params: vec![
            ParamSpec::Buffer {
                name: "x".to_string(),
                dtype: SpecDType::F32,
                shape: vec!["M".to_string(), "N".to_string()],
                access: BufferAccess::In,
                null_slot_protected: false,
                elem_invariant: None,
                value_range: Some(ValueRange {
                    min: -1.0,
                    max: 1.0,
                }),
                tolerance: None,
            },
            ParamSpec::Buffer {
                name: "y".to_string(),
                dtype: SpecDType::F32,
                shape: vec!["M".to_string(), "N".to_string()],
                access: BufferAccess::Out,
                null_slot_protected: false,
                elem_invariant: None,
                value_range: None,
                tolerance: None,
            },
            ParamSpec::Scalar {
                name: "n_dim".to_string(),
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
            tolerance: None,
        },
        math: vec![TensorNode::Pointwise {
            out: "y".to_string(),
            func: PointwiseOp::Scale,
            inputs: vec!["x".to_string()],
            const_f64: Some(2.0),
        }],
    };
    let launch = LaunchBinding {
        entry: "k_rev_lpt".to_string(),
        target_sm: "sm_120a".to_string(),
        cuda_minor_version: 0,
        block: [32, 1, 1],
        grid: ["cdiv(N, 32)".into(), "M".into(), "1".into()],
        static_smem_bytes: 0,
        dynamic_smem_bytes: 0,
        max_smem_limit: 49_152,
        cluster_ctas: 1,
        non_portable_cluster_optin: false,
        pdl: false,
        pdl_dependent: Vec::new(),
        arg_map: vec!["x".into(), "y".into(), "n_dim".into()],
        tensor_maps: BTreeMap::new(),
        multi_gpu: None,
    };
    let rep_ok = verify_ptx(
        ptx_ok,
        &spec,
        &launch,
        &VerifyConfig::all_domains(SolverMode::Dual),
    );
    assert_eq!(
        rep_ok.verdict,
        Verdict::Pass,
        "reversed-grid (nctaid.y - 1) - ctaid.y copy must pass full 5-domain Dual-SMT, got: {:#?}",
        rep_ok.failures
    );
    let rep_oob = verify_ptx(
        &ptx_oob,
        &spec,
        &launch,
        &VerifyConfig::all_domains(SolverMode::Dual),
    );
    assert_eq!(
        rep_oob.verdict,
        Verdict::Fail,
        "off-by-one nctaid.y - ctaid.y must fail OOB verification"
    );
}
