#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]

use std::collections::BTreeMap;
use std::process::Command;

use verikernel::hw_numerics::{
    bf16_to_f32, f32_to_bf16_rn, f32_to_e4m3_rn_satfinite, f32_to_e5m2_rn_satfinite, f32_to_f16_rn,
};
use verikernel::ptx::{lower_entry_to_core, parse_ptx};
use verikernel::sim::{SimConfig, simulate_grid_with_spec};
use verikernel::smt::SolverMode;
use verikernel::spec::{
    BufferAccess, ConcreteInputs, DimBound, ErrorTolerance, LaunchBinding, NumericsMode,
    NumericsPolicy, OpSpec, ParamSpec, PointwiseOp, SpecDType, TensorMapBinding,
    TensorMapInterleave, TensorMapOobFill, TensorMapSwizzle, TensorNode, ValueRange,
    eval_op_spec_encoded,
};
use verikernel::verify::{Domain, DomainStatus, Verdict, VerifyConfig, verify_ptx};
use verikernel_core::checker::emit_verified_obligations;
use verikernel_core::ir::{
    AddrWidth, BranchCond, BufferContract, CheckDomain, CmpOp, CoreInst, CoreProgram, CoreStmt,
    DType, LaunchContract, LinearCmp, LinearExpr, MmaKind, ParityMode, SharedRegionContract,
    TargetArch, TmaGlobalSpan, VarScope, ViolationKind,
};
use verikernel_dsl::{
    ExternSmemArena, KernelBuilder, Mbarrier, MmaAcc, MmaLaneCoords, Reg32, Reg64, RegF32,
    SmemAlign, SwizzleLayout,
};

fn assert_ptxas_sm90a_zero_spill(name: &str, ptx: &str) {
    let ptxas_check = Command::new("ptxas").arg("--version").output();
    let Ok(ver_out) = ptxas_check else {
        panic!("ptxas must be installed in verification container for sm_90a compile check");
    };
    assert!(ver_out.status.success(), "ptxas --version failed");

    let tmp_dir =
        std::env::temp_dir().join(format!("vk_hopper_ptxas_{}_{}", std::process::id(), name));
    std::fs::create_dir_all(&tmp_dir).expect("mkdir temp ptxas dir");
    let ptx_path = tmp_dir.join(format!("{name}.ptx"));
    let cubin_path = tmp_dir.join(format!("{name}.cubin"));
    std::fs::write(&ptx_path, ptx).expect("write temp ptx");

    let out = Command::new("ptxas")
        .args(["-arch=sm_90a", "-v", "-o"])
        .arg(&cubin_path)
        .arg(&ptx_path)
        .output()
        .expect("spawn ptxas");
    let _ = std::fs::remove_dir_all(&tmp_dir);

    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success(),
        "ptxas -arch=sm_90a failed for `{name}`:\n{stderr}\nPTX:\n{ptx}"
    );
    assert!(
        stderr.contains("0 bytes spill stores, 0 bytes spill loads")
            || !stderr.contains("bytes spill"),
        "ptxas reported register spills for `{name}`:\n{stderr}"
    );
}

#[allow(clippy::too_many_arguments)]
fn matmul_spec(
    name: &str,
    a_dt: SpecDType,
    b_dt: SpecDType,
    c_dt: SpecDType,
    m: u64,
    n: u64,
    k: u64,
    a_range: Option<ValueRange>,
    b_range: Option<ValueRange>,
    max_abs: f64,
) -> OpSpec {
    let mut dims = BTreeMap::new();
    for (dname, val) in [("M", m), ("N", n), ("K", k)] {
        dims.insert(
            dname.to_string(),
            DimBound {
                min: Some(val),
                max: Some(val),
                eq: Some(val),
                multiple_of: None,
            },
        );
    }
    let math = if c_dt == SpecDType::Bf16 {
        vec![
            TensorNode::Contract {
                out: "c_f32".to_string(),
                lhs: "a".to_string(),
                rhs: "b".to_string(),
                transpose_rhs: true,
                lhs_index: None,
                rhs_index: None,
            },
            TensorNode::Pointwise {
                out: "c".to_string(),
                func: PointwiseOp::CastBf16,
                inputs: vec!["c_f32".to_string()],
                const_f64: None,
            },
        ]
    } else {
        vec![TensorNode::Contract {
            out: "c".to_string(),
            lhs: "a".to_string(),
            rhs: "b".to_string(),
            transpose_rhs: true,
            lhs_index: None,
            rhs_index: None,
        }]
    };
    OpSpec {
        op_name: name.to_string(),
        dims,
        params: vec![
            ParamSpec::Buffer {
                name: "a".to_string(),
                dtype: a_dt,
                shape: vec!["M".to_string(), "K".to_string()],
                access: BufferAccess::In,
                null_slot_protected: false,
                elem_invariant: None,
                value_range: a_range,
                tolerance: None,
            },
            ParamSpec::Buffer {
                name: "b".to_string(),
                dtype: b_dt,
                shape: vec!["N".to_string(), "K".to_string()],
                access: BufferAccess::In,
                null_slot_protected: false,
                elem_invariant: None,
                value_range: b_range,
                tolerance: None,
            },
            ParamSpec::Buffer {
                name: "c".to_string(),
                dtype: c_dt,
                shape: vec!["M".to_string(), "N".to_string()],
                access: BufferAccess::Out,
                null_slot_protected: false,
                elem_invariant: None,
                value_range: None,
                tolerance: Some(ErrorTolerance {
                    abs_tol: max_abs,
                    rel_tol: 0.0,
                    scale: Default::default(),
                }),
            },
        ],
        numerics: NumericsPolicy {
            mode: NumericsMode::ExactAlgebraic,
            min_acc_dtype: SpecDType::F32,
            require_finite: true,
            tolerance: None,
        },
        math,
    }
}

fn tmap_2d(buf: &str, box_k: u32, box_m: u32, swizzle: TensorMapSwizzle) -> TensorMapBinding {
    TensorMapBinding {
        buffer: buf.to_string(),
        box_dims: vec![box_k, box_m],
        elem_strides: vec![1, 1],
        swizzle,
        interleave: TensorMapInterleave::None,
        oob_fill: TensorMapOobFill::Zero,
    }
}

fn store_wgmma_f32_tile(
    kb: &mut KernelBuilder,
    c_ptr: Reg64,
    m_origin: Reg32,
    wg_warp: Reg32,
    coords: MmaLaneCoords,
    d: &[RegF32],
    n_dim: u32,
) {
    let c_row_bytes = n_dim * 4;
    let warp_m = kb.mul_lo_u32_imm(wg_warp, 16);
    let m0 = kb.add_u32(m_origin, warp_m);
    let row0 = kb.add_u32(m0, coords.gid);
    let row8 = kb.add_u32_imm(row0, 8);
    let col_in_n8 = kb.mul_lo_u32_imm(coords.tid4, 2);

    let num_n8 = (n_dim / 8) as usize;
    for nb in 0..num_n8 {
        let col0 = if nb == 0 {
            col_in_n8
        } else {
            kb.add_u32_imm(col_in_n8, (nb * 8) as u32)
        };
        let a0 = kb.global_addr_2d(c_ptr, row0, c_row_bytes, col0, 4);
        let a1 = kb.add_u64_imm(a0, 4);
        let a2 = kb.global_addr_2d(c_ptr, row8, c_row_bytes, col0, 4);
        let a3 = kb.add_u64_imm(a2, 4);
        kb.st_global_f32(a0, d[4 * nb]);
        kb.st_global_f32(a1, d[4 * nb + 1]);
        kb.st_global_f32(a2, d[4 * nb + 2]);
        kb.st_global_f32(a3, d[4 * nb + 3]);
    }
}

fn verify_dual(ptx: &str, spec: &OpSpec, launch: &LaunchBinding, label: &str) {
    let cfg = VerifyConfig::all_domains(SolverMode::Dual);
    let report = verify_ptx(ptx, spec, launch, &cfg);
    assert_eq!(
        report.verdict,
        Verdict::Pass,
        "kernel `{label}` failed dual-SMT verification:\nfailures={:#?}\nPTX:\n{ptx}",
        report.failures,
    );
}

fn check_sim_f32_parity(
    ptx: &str,
    spec: &OpSpec,
    launch: &LaunchBinding,
    buffers: BTreeMap<String, Vec<u8>>,
    dims: BTreeMap<String, usize>,
    tol: f32,
    label: &str,
) {
    let concrete = ConcreteInputs {
        dims: dims.clone(),
        raw_buffers: buffers.clone(),
        scalars_f64: BTreeMap::new(),
        scalars_u64: BTreeMap::new(),
    };
    let expected = eval_op_spec_encoded(spec, &concrete).expect("eval_op_spec_encoded");
    let exp_bytes = expected.get("c").expect("expected c");

    let mut grid = [1u32; 3];
    for (axis, g) in grid.iter_mut().enumerate() {
        if let Ok(v) = launch.grid[axis].parse::<u32>() {
            *g = v;
        }
    }
    let sim_cfg = SimConfig {
        grid,
        block: launch.block,
        cluster_ctas: launch.cluster_ctas,
        smem_bytes: (launch.static_smem_bytes + launch.dynamic_smem_bytes).max(65_536) as usize,
        buffers,
        scalars: BTreeMap::new(),
        max_steps_per_cta: 2_000_000,
        ..Default::default()
    };
    let module = parse_ptx(ptx).expect("parse ptx for sim");
    let sim_res = simulate_grid_with_spec(&module, spec, launch, &dims, &sim_cfg)
        .unwrap_or_else(|e| panic!("sim `{label}` failed: {e:?}"));
    let got_bytes = sim_res.buffers.get("c").expect("sim c");
    assert_eq!(got_bytes.len(), exp_bytes.len(), "{label}: output byte len");
    for (idx, (&g, &e)) in got_bytes
        .as_chunks::<4>()
        .0
        .iter()
        .zip(exp_bytes.as_chunks::<4>().0.iter())
        .enumerate()
    {
        let gf = f32::from_le_bytes(g);
        let ef = f32::from_le_bytes(e);
        let diff = (gf - ef).abs();
        assert!(
            diff <= tol,
            "{label}: element[{idx}] mismatch sim={gf} vs spec={ef} (diff={diff} > tol={tol})"
        );
    }
}

fn check_sim_bf16_parity(
    ptx: &str,
    spec: &OpSpec,
    launch: &LaunchBinding,
    buffers: BTreeMap<String, Vec<u8>>,
    dims: BTreeMap<String, usize>,
    tol: f32,
    label: &str,
) {
    let concrete = ConcreteInputs {
        dims: dims.clone(),
        raw_buffers: buffers.clone(),
        scalars_f64: BTreeMap::new(),
        scalars_u64: BTreeMap::new(),
    };
    let expected = eval_op_spec_encoded(spec, &concrete).expect("eval_op_spec_encoded");
    let exp_bytes = expected.get("c").expect("expected c");

    let sim_cfg = SimConfig {
        grid: [1, 1, 1],
        block: launch.block,
        cluster_ctas: launch.cluster_ctas,
        smem_bytes: (launch.static_smem_bytes + launch.dynamic_smem_bytes).max(65_536) as usize,
        buffers,
        scalars: BTreeMap::new(),
        max_steps_per_cta: 2_000_000,
        ..Default::default()
    };
    let module = parse_ptx(ptx).expect("parse ptx for sim");
    let sim_res = simulate_grid_with_spec(&module, spec, launch, &dims, &sim_cfg)
        .unwrap_or_else(|e| panic!("sim `{label}` failed: {e:?}"));
    let got_bytes = sim_res.buffers.get("c").expect("sim c");
    assert_eq!(got_bytes.len(), exp_bytes.len(), "{label}: output byte len");
    for (idx, (&g, &e)) in got_bytes
        .as_chunks::<2>()
        .0
        .iter()
        .zip(exp_bytes.as_chunks::<2>().0.iter())
        .enumerate()
    {
        let gf = bf16_to_f32(u16::from_le_bytes(g));
        let ef = bf16_to_f32(u16::from_le_bytes(e));
        let diff = (gf - ef).abs();
        assert!(
            diff <= tol,
            "{label}: bf16 element[{idx}] mismatch sim={gf} vs spec={ef} (diff={diff} > tol={tol})"
        );
    }
}

fn synth_bf16_bytes(len: usize, seed: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(len * 2);
    for i in 0..len {
        let v = (((i * 7 + seed * 13) % 9) as f32 - 4.0) * 0.25;
        out.extend_from_slice(&f32_to_bf16_rn(v).to_le_bytes());
    }
    out
}

fn synth_f16_bytes(len: usize, seed: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(len * 2);
    for i in 0..len {
        let v = (((i * 5 + seed * 11) % 9) as f32 - 4.0) * 0.25;
        out.extend_from_slice(&f32_to_f16_rn(v).to_le_bytes());
    }
    out
}

fn synth_fp8_bytes(len: usize, seed: usize, is_e5m2: bool) -> Vec<u8> {
    let mut out = Vec::with_capacity(len);
    for i in 0..len {
        let v = (((i * 3 + seed * 7) % 7) as f32 - 3.0) * 0.5;
        let b = if is_e5m2 {
            f32_to_e5m2_rn_satfinite(v)
        } else {
            f32_to_e4m3_rn_satfinite(v)
        };
        out.push(b);
    }
    out
}

#[test]
fn hopper_wgmma_bf16_f16_fp8_ss_rs_stmatrix_tma_s2g_e2e() {
    // 1a. BF16 SS m64n64k16 + stmatrix.m8n8.x4 (Xor128B) + TMA S2G epilogue (Xor32B A/B, Xor128B C).
    {
        let mut kb = KernelBuilder::new_sm90a("k_wgmma_bf16_stmatrix_tma");
        let tmap_a = kb.param_tensor_map("tmap_a");
        let tmap_b = kb.param_tensor_map("tmap_b");
        let tmap_c = kb.param_tensor_map("tmap_c");
        let mut arena = ExternSmemArena::declare(&mut kb, "smem");
        let s_a = arena.alloc(64 * 16 * 2, SmemAlign::B128);
        let s_b = arena.alloc(64 * 16 * 2, SmemAlign::B128);
        let s_c = arena.alloc(64 * 64 * 2, SmemAlign::B128);
        let s_mb = arena.alloc(8, SmemAlign::B16);

        let tid = kb.tid_x();
        let lane = kb.laneid();
        let wid = kb.warpid();
        let p_t0 = kb.setp_eq_u32_imm(tid, 0);
        let c0 = kb.const_u32(0);

        let r_a = s_a.addr(&mut kb);
        let r_b = s_b.addr(&mut kb);
        let r_c = s_c.addr(&mut kb);
        let mbar = Mbarrier::from_addr(s_mb.addr(&mut kb));

        kb.if_then(p_t0, |kb| {
            mbar.init_cta(kb, 1);
        });
        kb.bar_sync();

        kb.if_then(p_t0, |kb| {
            mbar.expect_tx_cta(kb, 64 * 16 * 2 * 2);
            tmap_a
                .load_g2s(kb, r_a, &[c0, c0], &mbar)
                .expect("tma load a");
            tmap_b
                .load_g2s(kb, r_b, &[c0, c0], &mbar)
                .expect("tma load b");
        });
        mbar.wait_parity(&mut kb, 0);

        let a_desc = kb.gmma_smem_desc(r_a, SwizzleLayout::Xor32B);
        let b_desc = kb.gmma_smem_desc(r_b, SwizzleLayout::Xor32B);
        let d: Vec<RegF32> = (0..32).map(|_| kb.const_f32(0.0)).collect();
        kb.wgmma_fence();
        kb.wgmma_ss_bf16_f32(&d, a_desc, b_desc, false)
            .expect("wgmma m64n64k16 bf16");
        kb.wgmma_commit_group();
        kb.wgmma_wait_group(0);

        let l_r8 = kb.and_b32_imm(lane, 7);
        let l_m = kb.shr_u32_imm(lane, 3);
        let l_m_row = kb.and_b32_imm(l_m, 1);
        let l_m_col = kb.shr_u32_imm(l_m, 1);
        let r_in_warp = kb.mad_lo_u32_imm(l_m_row, 8, l_r8);
        let warp_row = kb.mad_lo_u32_imm(wid, 16, r_in_warp);
        let row_byte = kb.mul_lo_u32_imm(warp_row, 64 * 2);
        let col_byte = kb.mul_lo_u32_imm(l_m_col, 16);
        let off_in_c = kb.add_u32(row_byte, col_byte);
        let st_base = kb.add_u32(r_c, off_in_c);
        let swz_bits = kb.and_b32_imm(warp_row, 7);
        let swz_byte = kb.shl_b32_imm(swz_bits, 4);

        for strip in 0..4usize {
            let p0 = kb.cvt_rn_bf16x2_f32(d[strip * 8 + 1], d[strip * 8]);
            let p1 = kb.cvt_rn_bf16x2_f32(d[strip * 8 + 3], d[strip * 8 + 2]);
            let p2 = kb.cvt_rn_bf16x2_f32(d[strip * 8 + 5], d[strip * 8 + 4]);
            let p3 = kb.cvt_rn_bf16x2_f32(d[strip * 8 + 7], d[strip * 8 + 6]);
            let unswz_addr = if strip == 0 {
                st_base
            } else {
                kb.add_u32_imm(st_base, (strip * 32) as u32)
            };
            let addr = kb.xor_b32(unswz_addr, swz_byte);
            kb.stmatrix_x4_b16(addr, [p0, p1, p2, p3], false);
        }
        kb.bar_sync();
        kb.fence_proxy_async_shared_cta();
        kb.if_then(p_t0, |kb| {
            tmap_c.store_s2g(kb, &[c0, c0], r_c).expect("tma store c");
            kb.cp_async_bulk_commit_group();
            kb.cp_async_bulk_wait_group(0);
        });

        let (ptx, static_smem) = kb.finish();
        assert_ptxas_sm90a_zero_spill("wgmma_bf16_stmatrix_tma", &ptx);

        let spec = matmul_spec(
            "wgmma_bf16_stmatrix_tma",
            SpecDType::Bf16,
            SpecDType::Bf16,
            SpecDType::Bf16,
            64,
            64,
            16,
            Some(ValueRange {
                min: -2.0,
                max: 2.0,
            }),
            Some(ValueRange {
                min: -2.0,
                max: 2.0,
            }),
            1.0,
        );
        let mut tensor_maps = BTreeMap::new();
        tensor_maps.insert("tmap_a".into(), tmap_2d("a", 16, 64, TensorMapSwizzle::B32));
        tensor_maps.insert("tmap_b".into(), tmap_2d("b", 16, 64, TensorMapSwizzle::B32));
        tensor_maps.insert(
            "tmap_c".into(),
            tmap_2d("c", 64, 64, TensorMapSwizzle::B128),
        );
        let launch = LaunchBinding {
            entry: "k_wgmma_bf16_stmatrix_tma".to_string(),
            target_sm: "sm_90a".to_string(),
            cuda_minor_version: 0,
            block: [128, 1, 1],
            grid: ["1".into(), "1".into(), "1".into()],
            static_smem_bytes: static_smem,
            dynamic_smem_bytes: arena.total_bytes(),
            max_smem_limit: 98_304,
            cluster_ctas: 1,
            non_portable_cluster_optin: false,
            pdl: false,
            pdl_dependent: Vec::new(),
            arg_map: vec!["tmap_a".into(), "tmap_b".into(), "tmap_c".into()],
            tensor_maps,
            multi_gpu: None,
        };
        verify_dual(&ptx, &spec, &launch, "wgmma_bf16_stmatrix_tma");

        let mut bufs = BTreeMap::new();
        bufs.insert("a".into(), synth_bf16_bytes(64 * 16, 1));
        bufs.insert("b".into(), synth_bf16_bytes(64 * 16, 2));
        bufs.insert("c".into(), vec![0u8; 64 * 64 * 2]);
        let mut dims = BTreeMap::new();
        dims.insert("M".into(), 64);
        dims.insert("N".into(), 64);
        dims.insert("K".into(), 16);
        check_sim_bf16_parity(
            &ptx,
            &spec,
            &launch,
            bufs,
            dims,
            0.25,
            "wgmma_bf16_stmatrix_tma",
        );
    }

    // 1b. F16 SS m64n16k16 -> F32 global output.
    {
        let mut kb = KernelBuilder::new_sm90a("k_wgmma_f16_ss");
        let tmap_a = kb.param_tensor_map("tmap_a");
        let tmap_b = kb.param_tensor_map("tmap_b");
        let c_ptr = kb.param_ptr("c");
        let mut arena = ExternSmemArena::declare(&mut kb, "smem");
        let s_a = arena.alloc(64 * 16 * 2, SmemAlign::B128);
        let s_b = arena.alloc(16 * 16 * 2, SmemAlign::B128);
        let s_mb = arena.alloc(8, SmemAlign::B16);

        let tid = kb.tid_x();
        let lane = kb.laneid();
        let wid = kb.warpid();
        let p_t0 = kb.setp_eq_u32_imm(tid, 0);
        let c0 = kb.const_u32(0);
        let r_a = s_a.addr(&mut kb);
        let r_b = s_b.addr(&mut kb);
        let mbar = Mbarrier::from_addr(s_mb.addr(&mut kb));

        kb.if_then(p_t0, |kb| {
            mbar.init_cta(kb, 1);
        });
        kb.bar_sync();
        kb.if_then(p_t0, |kb| {
            mbar.expect_tx_cta(kb, 64 * 16 * 2 + 16 * 16 * 2);
            tmap_a.load_g2s(kb, r_a, &[c0, c0], &mbar).expect("tma a");
            tmap_b.load_g2s(kb, r_b, &[c0, c0], &mbar).expect("tma b");
        });
        mbar.wait_parity(&mut kb, 0);

        let a_desc = kb.gmma_smem_desc(r_a, SwizzleLayout::Xor32B);
        let b_desc = kb.gmma_smem_desc(r_b, SwizzleLayout::Xor32B);
        let d: Vec<RegF32> = (0..8).map(|_| kb.const_f32(0.0)).collect();
        kb.wgmma_fence();
        kb.wgmma_ss_f16_f32(&d, a_desc, b_desc, false)
            .expect("wgmma f16");
        kb.wgmma_commit_group();
        kb.wgmma_wait_group(0);

        let coords = MmaLaneCoords::from_lane(&mut kb, lane);
        store_wgmma_f32_tile(&mut kb, c_ptr, c0, wid, coords, &d, 16);

        let (ptx, static_smem) = kb.finish();
        assert_ptxas_sm90a_zero_spill("wgmma_f16_ss", &ptx);

        let spec = matmul_spec(
            "wgmma_f16_ss",
            SpecDType::F16,
            SpecDType::F16,
            SpecDType::F32,
            64,
            16,
            16,
            Some(ValueRange {
                min: -2.0,
                max: 2.0,
            }),
            Some(ValueRange {
                min: -2.0,
                max: 2.0,
            }),
            0.25,
        );
        let mut tensor_maps = BTreeMap::new();
        tensor_maps.insert("tmap_a".into(), tmap_2d("a", 16, 64, TensorMapSwizzle::B32));
        tensor_maps.insert("tmap_b".into(), tmap_2d("b", 16, 16, TensorMapSwizzle::B32));
        let launch = LaunchBinding {
            entry: "k_wgmma_f16_ss".to_string(),
            target_sm: "sm_90a".to_string(),
            cuda_minor_version: 0,
            block: [128, 1, 1],
            grid: ["1".into(), "1".into(), "1".into()],
            static_smem_bytes: static_smem,
            dynamic_smem_bytes: arena.total_bytes(),
            max_smem_limit: 98_304,
            cluster_ctas: 1,
            non_portable_cluster_optin: false,
            pdl: false,
            pdl_dependent: Vec::new(),
            arg_map: vec!["tmap_a".into(), "tmap_b".into(), "c".into()],
            tensor_maps,
            multi_gpu: None,
        };
        verify_dual(&ptx, &spec, &launch, "wgmma_f16_ss");

        let mut bufs = BTreeMap::new();
        bufs.insert("a".into(), synth_f16_bytes(64 * 16, 3));
        bufs.insert("b".into(), synth_f16_bytes(16 * 16, 4));
        bufs.insert("c".into(), vec![0u8; 64 * 16 * 4]);
        let mut dims = BTreeMap::new();
        dims.insert("M".into(), 64);
        dims.insert("N".into(), 16);
        dims.insert("K".into(), 16);
        check_sim_f32_parity(&ptx, &spec, &launch, bufs, dims, 1e-3, "wgmma_f16_ss");
    }

    // 1c. FP8 SS m64n16k32 (`e4m3×e4m3` and `e5m2×e4m3`) -> F32 output.
    for (case_name, a_e5m2, b_e5m2) in [
        ("wgmma_fp8_e4m3_e4m3", false, false),
        ("wgmma_fp8_e5m2_e4m3", true, false),
    ] {
        let mut kb = KernelBuilder::new_sm90a(case_name);
        let tmap_a = kb.param_tensor_map("tmap_a");
        let tmap_b = kb.param_tensor_map("tmap_b");
        let c_ptr = kb.param_ptr("c");
        let mut arena = ExternSmemArena::declare(&mut kb, "smem");
        let s_a = arena.alloc(64 * 32, SmemAlign::B128);
        let s_b = arena.alloc(16 * 32, SmemAlign::B128);
        let s_mb = arena.alloc(8, SmemAlign::B16);

        let tid = kb.tid_x();
        let lane = kb.laneid();
        let wid = kb.warpid();
        let p_t0 = kb.setp_eq_u32_imm(tid, 0);
        let c0 = kb.const_u32(0);
        let r_a = s_a.addr(&mut kb);
        let r_b = s_b.addr(&mut kb);
        let mbar = Mbarrier::from_addr(s_mb.addr(&mut kb));

        kb.if_then(p_t0, |kb| {
            mbar.init_cta(kb, 1);
        });
        kb.bar_sync();
        kb.if_then(p_t0, |kb| {
            mbar.expect_tx_cta(kb, 64 * 32 + 16 * 32);
            tmap_a.load_g2s(kb, r_a, &[c0, c0], &mbar).expect("tma a");
            tmap_b.load_g2s(kb, r_b, &[c0, c0], &mbar).expect("tma b");
        });
        mbar.wait_parity(&mut kb, 0);

        let a_desc = kb.gmma_smem_desc(r_a, SwizzleLayout::Xor32B);
        let b_desc = kb.gmma_smem_desc(r_b, SwizzleLayout::Xor32B);
        let d: Vec<RegF32> = (0..8).map(|_| kb.const_f32(0.0)).collect();
        kb.wgmma_fence();
        kb.wgmma_ss_fp8_f32(&d, a_desc, b_desc, a_e5m2, b_e5m2, false)
            .expect("wgmma fp8");
        kb.wgmma_commit_group();
        kb.wgmma_wait_group(0);

        let coords = MmaLaneCoords::from_lane(&mut kb, lane);
        store_wgmma_f32_tile(&mut kb, c_ptr, c0, wid, coords, &d, 16);

        let (ptx, static_smem) = kb.finish();
        assert_ptxas_sm90a_zero_spill(case_name, &ptx);

        let a_dt = if a_e5m2 {
            SpecDType::E5m2
        } else {
            SpecDType::E4m3
        };
        let b_dt = if b_e5m2 {
            SpecDType::E5m2
        } else {
            SpecDType::E4m3
        };
        let spec = matmul_spec(
            case_name,
            a_dt,
            b_dt,
            SpecDType::F32,
            64,
            16,
            32,
            Some(ValueRange {
                min: -2.0,
                max: 2.0,
            }),
            Some(ValueRange {
                min: -2.0,
                max: 2.0,
            }),
            0.6,
        );
        let mut tensor_maps = BTreeMap::new();
        tensor_maps.insert("tmap_a".into(), tmap_2d("a", 32, 64, TensorMapSwizzle::B32));
        tensor_maps.insert("tmap_b".into(), tmap_2d("b", 32, 16, TensorMapSwizzle::B32));
        let launch = LaunchBinding {
            entry: case_name.to_string(),
            target_sm: "sm_90a".to_string(),
            cuda_minor_version: 0,
            block: [128, 1, 1],
            grid: ["1".into(), "1".into(), "1".into()],
            static_smem_bytes: static_smem,
            dynamic_smem_bytes: arena.total_bytes(),
            max_smem_limit: 98_304,
            cluster_ctas: 1,
            non_portable_cluster_optin: false,
            pdl: false,
            pdl_dependent: Vec::new(),
            arg_map: vec!["tmap_a".into(), "tmap_b".into(), "c".into()],
            tensor_maps,
            multi_gpu: None,
        };
        verify_dual(&ptx, &spec, &launch, case_name);

        let mut bufs = BTreeMap::new();
        bufs.insert("a".into(), synth_fp8_bytes(64 * 32, 5, a_e5m2));
        bufs.insert("b".into(), synth_fp8_bytes(16 * 32, 6, b_e5m2));
        bufs.insert("c".into(), vec![0u8; 64 * 16 * 4]);
        let mut dims = BTreeMap::new();
        dims.insert("M".into(), 64);
        dims.insert("N".into(), 16);
        dims.insert("K".into(), 32);
        check_sim_f32_parity(&ptx, &spec, &launch, bufs, dims, 1e-2, case_name);
    }

    // 1d. BF16 RS m64n8k16 (`ldmatrix.x4` A in regs + shared B descriptor).
    {
        let mut kb = KernelBuilder::new_sm90a("k_wgmma_bf16_rs");
        let tmap_a = kb.param_tensor_map("tmap_a");
        let tmap_b = kb.param_tensor_map("tmap_b");
        let c_ptr = kb.param_ptr("c");
        let mut arena = ExternSmemArena::declare(&mut kb, "smem");
        let s_a = arena.alloc(64 * 16 * 2, SmemAlign::B128);
        let s_b = arena.alloc(8 * 16 * 2, SmemAlign::B128);
        let s_mb = arena.alloc(8, SmemAlign::B16);

        let tid = kb.tid_x();
        let lane = kb.laneid();
        let wid = kb.warpid();
        let p_t0 = kb.setp_eq_u32_imm(tid, 0);
        let c0 = kb.const_u32(0);
        let r_a = s_a.addr(&mut kb);
        let r_b = s_b.addr(&mut kb);
        let mbar = Mbarrier::from_addr(s_mb.addr(&mut kb));

        kb.if_then(p_t0, |kb| {
            mbar.init_cta(kb, 1);
        });
        kb.bar_sync();
        kb.if_then(p_t0, |kb| {
            mbar.expect_tx_cta(kb, 64 * 16 * 2 + 8 * 16 * 2);
            tmap_a.load_g2s(kb, r_a, &[c0, c0], &mbar).expect("tma a");
            tmap_b.load_g2s(kb, r_b, &[c0, c0], &mbar).expect("tma b");
        });
        mbar.wait_parity(&mut kb, 0);

        let l_r16 = kb.and_b32_imm(lane, 15);
        let l_c16 = kb.shr_u32_imm(lane, 4);
        let w_row = kb.mad_lo_u32_imm(wid, 16, l_r16);
        let row_off = kb.mul_lo_u32_imm(w_row, 32);
        let col_off = kb.mul_lo_u32_imm(l_c16, 16);
        let a_off = kb.add_u32(row_off, col_off);
        let a_ld_lin = kb.add_u32(r_a, a_off);
        let lg = kb.shr_u32_imm(lane, 2);
        let a_swz = kb.and_b32_imm(lg, 1);
        let a_swz_b = kb.shl_b32_imm(a_swz, 4);
        let a_ld_addr = kb.xor_b32(a_ld_lin, a_swz_b);
        let a_regs = kb.ldmatrix_x4_b16(a_ld_addr);

        let b_desc = kb.gmma_smem_desc(r_b, SwizzleLayout::Xor32B);
        let d: Vec<RegF32> = (0..4).map(|_| kb.const_f32(0.0)).collect();
        kb.wgmma_fence();
        kb.wgmma_rs_bf16_f32(&d, a_regs, b_desc, false)
            .expect("wgmma rs bf16");
        kb.wgmma_commit_group();
        kb.wgmma_wait_group(0);

        let coords = MmaLaneCoords::from_lane(&mut kb, lane);
        store_wgmma_f32_tile(&mut kb, c_ptr, c0, wid, coords, &d, 8);

        let (ptx, static_smem) = kb.finish();
        assert_ptxas_sm90a_zero_spill("wgmma_bf16_rs", &ptx);

        let spec = matmul_spec(
            "wgmma_bf16_rs",
            SpecDType::Bf16,
            SpecDType::Bf16,
            SpecDType::F32,
            64,
            8,
            16,
            Some(ValueRange {
                min: -2.0,
                max: 2.0,
            }),
            Some(ValueRange {
                min: -2.0,
                max: 2.0,
            }),
            0.25,
        );
        let mut tensor_maps = BTreeMap::new();
        tensor_maps.insert("tmap_a".into(), tmap_2d("a", 16, 64, TensorMapSwizzle::B32));
        tensor_maps.insert("tmap_b".into(), tmap_2d("b", 16, 8, TensorMapSwizzle::B32));
        let launch = LaunchBinding {
            entry: "k_wgmma_bf16_rs".to_string(),
            target_sm: "sm_90a".to_string(),
            cuda_minor_version: 0,
            block: [128, 1, 1],
            grid: ["1".into(), "1".into(), "1".into()],
            static_smem_bytes: static_smem,
            dynamic_smem_bytes: arena.total_bytes(),
            max_smem_limit: 98_304,
            cluster_ctas: 1,
            non_portable_cluster_optin: false,
            pdl: false,
            pdl_dependent: Vec::new(),
            arg_map: vec!["tmap_a".into(), "tmap_b".into(), "c".into()],
            tensor_maps,
            multi_gpu: None,
        };
        verify_dual(&ptx, &spec, &launch, "wgmma_bf16_rs");

        let mut bufs = BTreeMap::new();
        bufs.insert("a".into(), synth_bf16_bytes(64 * 16, 7));
        bufs.insert("b".into(), synth_bf16_bytes(8 * 16, 8));
        bufs.insert("c".into(), vec![0u8; 64 * 8 * 4]);
        let mut dims = BTreeMap::new();
        dims.insert("M".into(), 64);
        dims.insert("N".into(), 8);
        dims.insert("K".into(), 16);
        check_sim_f32_parity(&ptx, &spec, &launch, bufs, dims, 1e-3, "wgmma_bf16_rs");
    }
}

#[test]
fn hopper_warp_specialized_two_warpgroup_setmaxnreg_mbarrier_ring_e2e() {
    let mut kb = KernelBuilder::new_sm90a("k_hopper_ws_2wg");
    let tmap_a = kb.param_tensor_map("tmap_a");
    let tmap_b = kb.param_tensor_map("tmap_b");
    let c_ptr = kb.param_ptr("c");
    let mut arena = ExternSmemArena::declare(&mut kb, "smem");
    let s_a0 = arena.alloc(64 * 16 * 2, SmemAlign::B128);
    let s_b0 = arena.alloc(16 * 16 * 2, SmemAlign::B128);
    let s_a1 = arena.alloc(64 * 16 * 2, SmemAlign::B128);
    let s_b1 = arena.alloc(16 * 16 * 2, SmemAlign::B128);
    let s_mb0 = arena.alloc(8, SmemAlign::B16);
    let s_mb1 = arena.alloc(8, SmemAlign::B16);

    let tid = kb.tid_x();
    let lane = kb.laneid();
    let wid = kb.warpid();
    let wg = kb.warpgroup_id();
    let p_t0 = kb.setp_eq_u32_imm(tid, 0);
    let p_wg0 = kb.setp_eq_u32_imm(wg, 0);
    let c0 = kb.const_u32(0);
    let c16 = kb.const_u32(16);

    let r_a0 = s_a0.addr(&mut kb);
    let r_b0 = s_b0.addr(&mut kb);
    let r_a1 = s_a1.addr(&mut kb);
    let r_b1 = s_b1.addr(&mut kb);
    let mb0 = Mbarrier::from_addr(s_mb0.addr(&mut kb));
    let mb1 = Mbarrier::from_addr(s_mb1.addr(&mut kb));

    kb.if_then(p_t0, |kb| {
        mb0.init_cta(kb, 1);
        mb1.init_cta(kb, 1);
    });
    kb.bar_sync();

    kb.if_else(
        p_wg0,
        |kb| {
            kb.setmaxnreg_dec(40);
            kb.if_then(p_t0, |kb| {
                mb0.expect_tx_cta(kb, 64 * 16 * 2 + 16 * 16 * 2);
                tmap_a.load_g2s(kb, r_a0, &[c0, c0], &mb0).expect("tma a0");
                tmap_b.load_g2s(kb, r_b0, &[c0, c0], &mb0).expect("tma b0");
                mb1.expect_tx_cta(kb, 64 * 16 * 2 + 16 * 16 * 2);
                tmap_a.load_g2s(kb, r_a1, &[c16, c0], &mb1).expect("tma a1");
                tmap_b.load_g2s(kb, r_b1, &[c16, c0], &mb1).expect("tma b1");
            });
        },
        |kb| {
            kb.setmaxnreg_inc(168);
            let d: Vec<RegF32> = (0..8).map(|_| kb.const_f32(0.0)).collect();
            let a0_desc = kb.gmma_smem_desc(r_a0, SwizzleLayout::Xor32B);
            let b0_desc = kb.gmma_smem_desc(r_b0, SwizzleLayout::Xor32B);
            let a1_desc = kb.gmma_smem_desc(r_a1, SwizzleLayout::Xor32B);
            let b1_desc = kb.gmma_smem_desc(r_b1, SwizzleLayout::Xor32B);

            mb0.wait_parity(kb, 0);
            kb.wgmma_fence();
            kb.wgmma_ss_bf16_f32(&d, a0_desc, b0_desc, false)
                .expect("wgmma stage 0");
            kb.wgmma_commit_group();
            kb.wgmma_wait_group(0);

            mb1.wait_parity(kb, 0);
            kb.wgmma_fence();
            kb.wgmma_ss_bf16_f32(&d, a1_desc, b1_desc, true)
                .expect("wgmma stage 1");
            kb.wgmma_commit_group();
            kb.wgmma_wait_group(0);

            kb.bar_sync_named(1, 128);
            let wg_warp = kb.and_b32_imm(wid, 3);
            let coords = MmaLaneCoords::from_lane(kb, lane);
            store_wgmma_f32_tile(kb, c_ptr, c0, wg_warp, coords, &d, 16);
        },
    );

    let (ptx, static_smem) = kb.finish();
    assert_ptxas_sm90a_zero_spill("hopper_ws_2wg", &ptx);

    let spec = matmul_spec(
        "hopper_ws_2wg",
        SpecDType::Bf16,
        SpecDType::Bf16,
        SpecDType::F32,
        64,
        16,
        32,
        Some(ValueRange {
            min: -2.0,
            max: 2.0,
        }),
        Some(ValueRange {
            min: -2.0,
            max: 2.0,
        }),
        0.5,
    );
    let mut tensor_maps = BTreeMap::new();
    tensor_maps.insert("tmap_a".into(), tmap_2d("a", 16, 64, TensorMapSwizzle::B32));
    tensor_maps.insert("tmap_b".into(), tmap_2d("b", 16, 16, TensorMapSwizzle::B32));
    let launch = LaunchBinding {
        entry: "k_hopper_ws_2wg".to_string(),
        target_sm: "sm_90a".to_string(),
        cuda_minor_version: 0,
        block: [256, 1, 1],
        grid: ["1".into(), "1".into(), "1".into()],
        static_smem_bytes: static_smem,
        dynamic_smem_bytes: arena.total_bytes(),
        max_smem_limit: 98_304,
        cluster_ctas: 1,
        non_portable_cluster_optin: false,
        pdl: false,
        pdl_dependent: Vec::new(),
        arg_map: vec!["tmap_a".into(), "tmap_b".into(), "c".into()],
        tensor_maps,
        multi_gpu: None,
    };
    verify_dual(&ptx, &spec, &launch, "hopper_ws_2wg");

    let mut bufs = BTreeMap::new();
    bufs.insert("a".into(), synth_bf16_bytes(64 * 32, 9));
    bufs.insert("b".into(), synth_bf16_bytes(16 * 32, 10));
    bufs.insert("c".into(), vec![0u8; 64 * 16 * 4]);
    let mut dims = BTreeMap::new();
    dims.insert("M".into(), 64);
    dims.insert("N".into(), 16);
    dims.insert("K".into(), 32);
    check_sim_f32_parity(&ptx, &spec, &launch, bufs, dims, 1e-3, "hopper_ws_2wg");
}

#[test]
fn hopper_cluster_multicast_tma_wgmma_e2e() {
    let mut kb = KernelBuilder::new_sm90a("k_hopper_multicast_wgmma");
    let tmap_a = kb.param_tensor_map("tmap_a");
    let tmap_b = kb.param_tensor_map("tmap_b");
    let c_ptr = kb.param_ptr("c");
    let mut arena = ExternSmemArena::declare(&mut kb, "smem");
    let s_a = arena.alloc(64 * 16 * 2, SmemAlign::B128);
    let s_b = arena.alloc(16 * 16 * 2, SmemAlign::B128);
    let s_mba = arena.alloc(8, SmemAlign::B16);
    let s_mbb = arena.alloc(8, SmemAlign::B16);

    let tid = kb.tid_x();
    let lane = kb.laneid();
    let wid = kb.warpid();
    let cta_x = kb.ctaid_x();
    let rank = kb.cluster_ctarank();
    let p_t0 = kb.setp_eq_u32_imm(tid, 0);
    let p_r0 = kb.setp_eq_u32_imm(rank, 0);
    let p_r0_t0 = kb.and_pred(p_r0, p_t0);
    let c0 = kb.const_u32(0);
    let m_base = kb.mul_lo_u32_imm(cta_x, 64);

    let r_a = s_a.addr(&mut kb);
    let r_b = s_b.addr(&mut kb);
    let mba = Mbarrier::from_addr(s_mba.addr(&mut kb));
    let mbb = Mbarrier::from_addr(s_mbb.addr(&mut kb));

    kb.if_then(p_t0, |kb| {
        mba.init_cta(kb, 1);
        mbb.init_cta(kb, 1);
    });
    kb.cluster_sync();

    kb.if_then(p_t0, |kb| {
        mba.expect_tx_cta(kb, 64 * 16 * 2);
        tmap_a
            .load_g2s(kb, r_a, &[c0, m_base], &mba)
            .expect("tma a");
        mbb.expect_tx_cta(kb, 16 * 16 * 2);
    });
    kb.if_then(p_r0_t0, |kb| {
        tmap_b
            .load_g2s_multicast(kb, r_b, &[c0, c0], &mbb, 0b11)
            .expect("tma multicast b");
    });
    mba.wait_parity(&mut kb, 0);
    mbb.wait_parity(&mut kb, 0);

    let a_desc = kb.gmma_smem_desc(r_a, SwizzleLayout::Xor32B);
    let b_desc = kb.gmma_smem_desc(r_b, SwizzleLayout::Xor32B);
    let d: Vec<RegF32> = (0..8).map(|_| kb.const_f32(0.0)).collect();
    kb.wgmma_fence();
    kb.wgmma_ss_bf16_f32(&d, a_desc, b_desc, false)
        .expect("wgmma multicast");
    kb.wgmma_commit_group();
    kb.wgmma_wait_group(0);

    let coords = MmaLaneCoords::from_lane(&mut kb, lane);
    store_wgmma_f32_tile(&mut kb, c_ptr, m_base, wid, coords, &d, 16);
    kb.cluster_sync();

    let (ptx, static_smem) = kb.finish();
    assert_ptxas_sm90a_zero_spill("hopper_multicast_wgmma", &ptx);

    let spec = matmul_spec(
        "hopper_multicast_wgmma",
        SpecDType::Bf16,
        SpecDType::Bf16,
        SpecDType::F32,
        128,
        16,
        16,
        Some(ValueRange {
            min: -2.0,
            max: 2.0,
        }),
        Some(ValueRange {
            min: -2.0,
            max: 2.0,
        }),
        0.5,
    );
    let mut tensor_maps = BTreeMap::new();
    tensor_maps.insert("tmap_a".into(), tmap_2d("a", 16, 64, TensorMapSwizzle::B32));
    tensor_maps.insert("tmap_b".into(), tmap_2d("b", 16, 16, TensorMapSwizzle::B32));
    let launch = LaunchBinding {
        entry: "k_hopper_multicast_wgmma".to_string(),
        target_sm: "sm_90a".to_string(),
        cuda_minor_version: 0,
        block: [128, 1, 1],
        grid: ["2".into(), "1".into(), "1".into()],
        static_smem_bytes: static_smem,
        dynamic_smem_bytes: arena.total_bytes(),
        max_smem_limit: 98_304,
        cluster_ctas: 2,
        non_portable_cluster_optin: false,
        pdl: false,
        pdl_dependent: Vec::new(),
        arg_map: vec!["tmap_a".into(), "tmap_b".into(), "c".into()],
        tensor_maps,
        multi_gpu: None,
    };
    verify_dual(&ptx, &spec, &launch, "hopper_multicast_wgmma");

    let mut bufs = BTreeMap::new();
    bufs.insert("a".into(), synth_bf16_bytes(128 * 16, 11));
    bufs.insert("b".into(), synth_bf16_bytes(16 * 16, 12));
    bufs.insert("c".into(), vec![0u8; 128 * 16 * 4]);
    let mut dims = BTreeMap::new();
    dims.insert("M".into(), 128);
    dims.insert("N".into(), 16);
    dims.insert("K".into(), 16);
    check_sim_f32_parity(
        &ptx,
        &spec,
        &launch,
        bufs,
        dims,
        1e-3,
        "hopper_multicast_wgmma",
    );
}

#[test]
fn hopper_mma_fp8_e5m2_and_cvt_e5m2x2_e2e() {
    // 4a. Warp-level `mma.sync.aligned.m16n8k32.row.col.f32.e5m2.e4m3.f32`.
    {
        let mut kb = KernelBuilder::new_sm90a("k_hopper_mma_fp8");
        let a_ptr = kb.param_ptr("a");
        let b_ptr = kb.param_ptr("b");
        let c_ptr = kb.param_ptr("c");
        let lane = kb.laneid();
        let coords = MmaLaneCoords::from_lane(&mut kb, lane);
        let c0 = kb.const_u32(0);

        let r0 = coords.gid;
        let r8 = kb.add_u32_imm(r0, 8);
        let k0 = kb.mul_lo_u32_imm(coords.tid4, 4);
        let k16 = kb.add_u32_imm(k0, 16);

        let a0_addr = kb.global_addr_2d(a_ptr, r0, 32, k0, 1);
        let a1_addr = kb.global_addr_2d(a_ptr, r8, 32, k0, 1);
        let a2_addr = kb.global_addr_2d(a_ptr, r0, 32, k16, 1);
        let a3_addr = kb.global_addr_2d(a_ptr, r8, 32, k16, 1);
        let a_regs = [
            kb.ld_global_u32(a0_addr),
            kb.ld_global_u32(a1_addr),
            kb.ld_global_u32(a2_addr),
            kb.ld_global_u32(a3_addr),
        ];

        let b0_addr = kb.global_addr_2d(b_ptr, r0, 32, k0, 1);
        let b1_addr = kb.global_addr_2d(b_ptr, r0, 32, k16, 1);
        let b_regs = [kb.ld_global_u32(b0_addr), kb.ld_global_u32(b1_addr)];

        let mut acc = MmaAcc::zero(&mut kb);
        acc.mma_fp8(&mut kb, a_regs, b_regs, true, false);
        acc.store_tile_f32(&mut kb, c_ptr, c0, c0, 8 * 4, coords);

        let (ptx, static_smem) = kb.finish();
        assert_ptxas_sm90a_zero_spill("hopper_mma_fp8", &ptx);

        let spec = matmul_spec(
            "hopper_mma_fp8",
            SpecDType::E5m2,
            SpecDType::E4m3,
            SpecDType::F32,
            16,
            8,
            32,
            Some(ValueRange {
                min: -2.0,
                max: 2.0,
            }),
            Some(ValueRange {
                min: -2.0,
                max: 2.0,
            }),
            0.6,
        );
        let launch = LaunchBinding {
            entry: "k_hopper_mma_fp8".to_string(),
            target_sm: "sm_90a".to_string(),
            cuda_minor_version: 0,
            block: [32, 1, 1],
            grid: ["1".into(), "1".into(), "1".into()],
            static_smem_bytes: static_smem,
            dynamic_smem_bytes: 0,
            max_smem_limit: 98_304,
            cluster_ctas: 1,
            non_portable_cluster_optin: false,
            pdl: false,
            pdl_dependent: Vec::new(),
            arg_map: vec!["a".into(), "b".into(), "c".into()],
            tensor_maps: BTreeMap::new(),
            multi_gpu: None,
        };
        verify_dual(&ptx, &spec, &launch, "hopper_mma_fp8");

        let mut bufs = BTreeMap::new();
        bufs.insert("a".into(), synth_fp8_bytes(16 * 32, 13, true));
        bufs.insert("b".into(), synth_fp8_bytes(8 * 32, 14, false));
        bufs.insert("c".into(), vec![0u8; 16 * 8 * 4]);
        let mut dims = BTreeMap::new();
        dims.insert("M".into(), 16);
        dims.insert("N".into(), 8);
        dims.insert("K".into(), 32);
        check_sim_f32_parity(&ptx, &spec, &launch, bufs, dims, 1e-2, "hopper_mma_fp8");
    }

    // 4b. `cvt.rn.satfinite.e5m2x2.f32` cast kernel (`f32[64] -> e5m2[64]`).
    {
        let mut kb = KernelBuilder::new_sm90a("k_hopper_cvt_e5m2x2");
        let x_ptr = kb.param_ptr("x");
        let y_ptr = kb.param_ptr("y");
        let tid = kb.tid_x();
        let idx0 = kb.mul_lo_u32_imm(tid, 2);
        let idx1 = kb.add_u32_imm(idx0, 1);
        let x0_addr = kb.global_addr_1d(x_ptr, idx0, 4);
        let x1_addr = kb.global_addr_1d(x_ptr, idx1, 4);
        let v0 = kb.ld_global_f32(x0_addr);
        let v1 = kb.ld_global_f32(x1_addr);
        let y_addr = kb.global_addr_1d(y_ptr, tid, 2);
        kb.st_global_f32x2_as_e5m2x2(y_addr, v1, v0);

        let (ptx, static_smem) = kb.finish();
        assert_ptxas_sm90a_zero_spill("hopper_cvt_e5m2x2", &ptx);

        let mut dims = BTreeMap::new();
        dims.insert(
            "N".to_string(),
            DimBound {
                min: Some(64),
                max: Some(64),
                eq: Some(64),
                multiple_of: None,
            },
        );
        let spec = OpSpec {
            op_name: "hopper_cvt_e5m2x2".to_string(),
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
                    name: "y".to_string(),
                    dtype: SpecDType::E5m2,
                    shape: vec!["N".to_string()],
                    access: BufferAccess::Out,
                    null_slot_protected: false,
                    elem_invariant: None,
                    value_range: None,
                    tolerance: Some(ErrorTolerance {
                        abs_tol: 4.0,
                        rel_tol: 0.0,
                        scale: Default::default(),
                    }),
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
        let launch = LaunchBinding {
            entry: "k_hopper_cvt_e5m2x2".to_string(),
            target_sm: "sm_90a".to_string(),
            cuda_minor_version: 0,
            block: [32, 1, 1],
            grid: ["1".into(), "1".into(), "1".into()],
            static_smem_bytes: static_smem,
            dynamic_smem_bytes: 0,
            max_smem_limit: 98_304,
            cluster_ctas: 1,
            non_portable_cluster_optin: false,
            pdl: false,
            pdl_dependent: Vec::new(),
            arg_map: vec!["x".into(), "y".into()],
            tensor_maps: BTreeMap::new(),
            multi_gpu: None,
        };
        verify_dual(&ptx, &spec, &launch, "hopper_cvt_e5m2x2");

        let mut x_bytes = Vec::with_capacity(64 * 4);
        for i in 0..64 {
            let v = ((i as f32) - 32.0) * 0.25;
            x_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let mut bufs = BTreeMap::new();
        bufs.insert("x".into(), x_bytes);
        bufs.insert("y".into(), vec![0u8; 64]);
        let mut dims = BTreeMap::new();
        dims.insert("N".into(), 64);
        let expected = eval_op_spec_encoded(
            &spec,
            &ConcreteInputs {
                dims: dims.clone(),
                raw_buffers: bufs.clone(),
                scalars_f64: BTreeMap::new(),
                scalars_u64: BTreeMap::new(),
            },
        )
        .expect("eval_op_spec_encoded e5m2x2");
        let sim_cfg = SimConfig {
            grid: [1, 1, 1],
            block: [32, 1, 1],
            cluster_ctas: 1,
            buffers: bufs,
            scalars: BTreeMap::new(),
            ..Default::default()
        };
        let module = parse_ptx(&ptx).expect("parse e5m2x2");
        let sim_res =
            simulate_grid_with_spec(&module, &spec, &launch, &dims, &sim_cfg).expect("sim e5m2x2");
        assert_eq!(
            sim_res.buffers.get("y").expect("sim y"),
            expected.get("y").expect("spec y"),
            "e5m2x2 cvt must match bit-for-bit"
        );
    }
}

#[test]
fn hopper_cross_arch_and_protocol_negative_gates() {
    let base_launch =
        |target_sm: TargetArch, block_threads: u32, cluster_ctas: u32| LaunchContract {
            target_sm,
            cuda_minor_version: 0,
            block_threads,
            static_smem_bytes: 4096,
            dynamic_smem_bytes: 0,
            max_smem_limit: 98_304,
            cluster_ctas,
            non_portable_cluster_optin: false,
            pdl_enabled: false,
            buffers: vec![BufferContract {
                buf_id: 0,
                writable: false,
                pdl_dependent: false,
                null_slot_protected: false,
                elem_bytes: 2,
                dims: vec![LinearExpr::constant(64), LinearExpr::constant(16)],
            }],
            entry_params: Vec::new(),
            shared_regions: vec![
                SharedRegionContract {
                    region_id: 0,
                    size_bytes: 2048,
                    align_bytes: 128,
                    is_dynamic: false,
                },
                SharedRegionContract {
                    region_id: 1,
                    size_bytes: 16,
                    align_bytes: 16,
                    is_dynamic: false,
                },
            ],
            tensor_maps: Vec::new(),
            warpgroup_id_var: Some(0),
            warp_id_var: Some(1),
            world_size: None,
            rank_var: None,
            sync_channels: Vec::new(),
        };
    let elect_guard = || LinearCmp {
        lhs: LinearExpr::single_var(10, VarScope::ThreadLocal),
        op: CmpOp::Eq,
        rhs: LinearExpr::constant(0),
    };

    // 1. Cross-arch zero-TCB rejections: `wgmma` and `.multicast::cluster` on `sm_120a`,
    // and `setmaxnreg` on baseline `sm_120` / `sm_90`.
    for (label, target_sm, inst, in_elect_one, exp_kind) in [
        (
            "wgmma_on_sm120a",
            TargetArch::Sm120a,
            CoreInst::WgmmaFence,
            false,
            ViolationKind::WgmmaRequiresSm90a,
        ),
        (
            "setmaxnreg_on_sm120",
            TargetArch::Sm120,
            CoreInst::SetMaxNReg {
                regs: 128,
                is_inc: true,
            },
            false,
            ViolationKind::InvalidSetMaxNReg,
        ),
        (
            "setmaxnreg_on_sm90",
            TargetArch::Sm90,
            CoreInst::SetMaxNReg {
                regs: 128,
                is_inc: true,
            },
            false,
            ViolationKind::InvalidSetMaxNReg,
        ),
        (
            "tma_multicast_on_sm120a",
            TargetArch::Sm120a,
            CoreInst::TmaLoad {
                span: TmaGlobalSpan::Linear {
                    buf_id: 0,
                    coords: vec![LinearExpr::constant(0), LinearExpr::constant(0)],
                    width_elems: 64,
                    addr_width: AddrWidth::U64Offset,
                    transfer_bytes: 128,
                },
                dst_region_id: 0,
                dst_byte_offset: LinearExpr::constant(0),
                mb_id: 0,
                is_cluster: true,
                dest_rank: None,
                multicast_mask: Some(0b11),
            },
            true,
            ViolationKind::TmaMulticastRequiresSm90aCluster,
        ),
    ] {
        let target_stmt = if in_elect_one {
            CoreStmt::ElectOne {
                site_id: 8,
                guard: elect_guard(),
                body: vec![CoreStmt::Inst { site_id: 9, inst }],
            }
        } else {
            CoreStmt::Inst { site_id: 9, inst }
        };
        let prog = CoreProgram {
            body: vec![
                CoreStmt::ElectOne {
                    site_id: 1,
                    guard: elect_guard(),
                    body: vec![
                        CoreStmt::Inst {
                            site_id: 2,
                            inst: CoreInst::MbarrierInit {
                                mb_id: 0,
                                region_id: 1,
                                byte_offset: LinearExpr::constant(0),
                                span_bytes: 8,
                                expected_arrivals: 1,
                            },
                        },
                        CoreStmt::Inst {
                            site_id: 3,
                            inst: CoreInst::MbarrierInitFence,
                        },
                    ],
                },
                CoreStmt::Inst {
                    site_id: 4,
                    inst: CoreInst::ClusterBarrierArrive,
                },
                CoreStmt::Inst {
                    site_id: 5,
                    inst: CoreInst::ClusterBarrierWait,
                },
                CoreStmt::ElectOne {
                    site_id: 6,
                    guard: elect_guard(),
                    body: vec![CoreStmt::Inst {
                        site_id: 7,
                        inst: CoreInst::MbarrierArriveExpectTx {
                            mb_id: 0,
                            tx_bytes: 128,
                        },
                    }],
                },
                target_stmt,
                CoreStmt::Inst {
                    site_id: 10,
                    inst: CoreInst::Return,
                },
            ],
        };
        let vio = emit_verified_obligations(&prog, &base_launch(target_sm, 128, 2))
            .expect_err(&format!("{label} must fail on {target_sm:?}"));
        assert_eq!(vio.kind, exp_kind, "{label}: got {vio:?}");
    }

    // 2. Blackwell-only `block_scale` NVFP4/MXFP8 MMA rejected on Hopper `sm_90a`.
    for (label, kind) in [
        ("nvfp4_on_sm90a", MmaKind::M16N8K64NvFp4),
        ("mxfp8_on_sm90a", MmaKind::M16N8K32MxFp8),
    ] {
        let prog = CoreProgram {
            body: vec![
                CoreStmt::Inst {
                    site_id: 1,
                    inst: CoreInst::MmaSync {
                        kind,
                        membermask: 0xffff_ffff,
                        active_lanes_mask: 0xffff_ffff,
                        acc_dtype: DType::F32,
                        sfa_row_expr: LinearExpr::constant(0),
                        sfb_col_expr: LinearExpr::constant(0),
                    },
                },
                CoreStmt::Inst {
                    site_id: 2,
                    inst: CoreInst::Return,
                },
            ],
        };
        let vio = emit_verified_obligations(&prog, &base_launch(TargetArch::Sm90a, 32, 1))
            .expect_err(&format!("{label} must fail on Sm90a"));
        assert_eq!(
            vio.kind,
            ViolationKind::BlockScaledMmaRequiresSm120a,
            "{label}: got {vio:?}"
        );
    }

    // 3. `wgmma.mma_async` without preceding `wgmma.fence` -> `WgmmaMissingFence`.
    // 4. `wgmma.mma_async` + `commit_group` exiting without `wait_group 0` -> `WgmmaUnbalancedOnExit`.
    for (label, include_fence, include_wait, exp_kind) in [
        (
            "missing_wgmma_fence",
            false,
            true,
            ViolationKind::WgmmaMissingFence,
        ),
        (
            "unwaited_wgmma_group",
            true,
            false,
            ViolationKind::WgmmaUnbalancedOnExit,
        ),
    ] {
        let mut kb = KernelBuilder::new_sm90a(label);
        let tmap_a = kb.param_tensor_map("tmap_a");
        let tmap_b = kb.param_tensor_map("tmap_b");
        let c_ptr = kb.param_ptr("c");
        let mut arena = ExternSmemArena::declare(&mut kb, "smem");
        let s_a = arena.alloc(64 * 16 * 2, SmemAlign::B128);
        let s_b = arena.alloc(16 * 16 * 2, SmemAlign::B128);
        let s_mb = arena.alloc(8, SmemAlign::B16);
        let tid = kb.tid_x();
        let lane = kb.laneid();
        let wid = kb.warpid();
        let p_t0 = kb.setp_eq_u32_imm(tid, 0);
        let c0 = kb.const_u32(0);
        let r_a = s_a.addr(&mut kb);
        let r_b = s_b.addr(&mut kb);
        let mbar = Mbarrier::from_addr(s_mb.addr(&mut kb));

        kb.if_then(p_t0, |kb| {
            mbar.init_cta(kb, 1);
        });
        kb.bar_sync();
        kb.if_then(p_t0, |kb| {
            mbar.expect_tx_cta(kb, 64 * 16 * 2 + 16 * 16 * 2);
            tmap_a.load_g2s(kb, r_a, &[c0, c0], &mbar).expect("a");
            tmap_b.load_g2s(kb, r_b, &[c0, c0], &mbar).expect("b");
        });
        mbar.wait_parity(&mut kb, 0);
        let a_desc = kb.gmma_smem_desc(r_a, SwizzleLayout::Xor32B);
        let b_desc = kb.gmma_smem_desc(r_b, SwizzleLayout::Xor32B);
        let d: Vec<RegF32> = (0..8).map(|_| kb.const_f32(0.0)).collect();
        if include_fence {
            kb.wgmma_fence();
        }
        kb.wgmma_ss_bf16_f32(&d, a_desc, b_desc, false)
            .expect("wgmma");
        kb.wgmma_commit_group();
        if include_wait {
            kb.wgmma_wait_group(0);
        }
        let coords = MmaLaneCoords::from_lane(&mut kb, lane);
        store_wgmma_f32_tile(&mut kb, c_ptr, c0, wid, coords, &d, 16);
        let (ptx, static_smem) = kb.finish();

        let spec = matmul_spec(
            label,
            SpecDType::Bf16,
            SpecDType::Bf16,
            SpecDType::F32,
            64,
            16,
            16,
            Some(ValueRange {
                min: -2.0,
                max: 2.0,
            }),
            Some(ValueRange {
                min: -2.0,
                max: 2.0,
            }),
            0.5,
        );
        let mut tensor_maps = BTreeMap::new();
        tensor_maps.insert("tmap_a".into(), tmap_2d("a", 16, 64, TensorMapSwizzle::B32));
        tensor_maps.insert("tmap_b".into(), tmap_2d("b", 16, 16, TensorMapSwizzle::B32));
        let launch = LaunchBinding {
            entry: label.to_string(),
            target_sm: "sm_90a".to_string(),
            cuda_minor_version: 0,
            block: [128, 1, 1],
            grid: ["1".into(), "1".into(), "1".into()],
            static_smem_bytes: static_smem,
            dynamic_smem_bytes: arena.total_bytes(),
            max_smem_limit: 98_304,
            cluster_ctas: 1,
            non_portable_cluster_optin: false,
            pdl: false,
            pdl_dependent: Vec::new(),
            arg_map: vec!["tmap_a".into(), "tmap_b".into(), "c".into()],
            tensor_maps,
            multi_gpu: None,
        };
        let module = parse_ptx(&ptx).expect("parse negative wgmma");
        let lowered = lower_entry_to_core(&module, &spec, &launch).expect("lower negative wgmma");
        let vio = emit_verified_obligations(&lowered.core_prog, &lowered.launch_contract)
            .expect_err(&format!("{label} must fail zero-TCB checker"));
        assert_eq!(vio.kind, exp_kind, "{label}: got {vio:?}");
    }

    // 5. Producer warpgroup publishes `mbarrier` in `If` without consumer `MbarrierTryWait` -> `MbarrierUnbalancedOnExit`.
    {
        let wg_cond = BranchCond::linear(LinearCmp {
            lhs: LinearExpr::single_var(0, VarScope::WarpgroupUniform),
            op: CmpOp::Eq,
            rhs: LinearExpr::constant(0),
        });
        let prog = CoreProgram {
            body: vec![
                CoreStmt::ElectOne {
                    site_id: 1,
                    guard: elect_guard(),
                    body: vec![
                        CoreStmt::Inst {
                            site_id: 2,
                            inst: CoreInst::MbarrierInit {
                                mb_id: 0,
                                region_id: 1,
                                byte_offset: LinearExpr::constant(0),
                                span_bytes: 8,
                                expected_arrivals: 1,
                            },
                        },
                        CoreStmt::Inst {
                            site_id: 3,
                            inst: CoreInst::MbarrierInitFence,
                        },
                    ],
                },
                CoreStmt::Inst {
                    site_id: 4,
                    inst: CoreInst::BarSync,
                },
                CoreStmt::If {
                    site_id: 5,
                    cond: wg_cond,
                    then_body: vec![CoreStmt::ElectOne {
                        site_id: 6,
                        guard: elect_guard(),
                        body: vec![CoreStmt::Inst {
                            site_id: 7,
                            inst: CoreInst::MbarrierArriveExpectTx {
                                mb_id: 0,
                                tx_bytes: 128,
                            },
                        }],
                    }],
                    else_body: vec![],
                },
                CoreStmt::Inst {
                    site_id: 8,
                    inst: CoreInst::Return,
                },
            ],
        };
        let vio = emit_verified_obligations(&prog, &base_launch(TargetArch::Sm90a, 256, 1))
            .expect_err("unconsumed warpgroup mbarrier must fail");
        assert_eq!(vio.domain, CheckDomain::Sync);
        assert_eq!(vio.kind, ViolationKind::MbarrierUnbalancedOnExit);
    }

    // 6. Named `bar.sync 1, 64` mismatched with 128-thread active warpgroup -> `InvalidNamedBarrier`.
    {
        let wg_cond = BranchCond::linear(LinearCmp {
            lhs: LinearExpr::single_var(0, VarScope::WarpgroupUniform),
            op: CmpOp::Eq,
            rhs: LinearExpr::constant(0),
        });
        let prog = CoreProgram {
            body: vec![
                CoreStmt::If {
                    site_id: 1,
                    cond: wg_cond,
                    then_body: vec![CoreStmt::Inst {
                        site_id: 2,
                        inst: CoreInst::NamedBarSync {
                            bar_id: 1,
                            thread_count: 64,
                        },
                    }],
                    else_body: vec![],
                },
                CoreStmt::Inst {
                    site_id: 3,
                    inst: CoreInst::Return,
                },
            ],
        };
        let vio = emit_verified_obligations(&prog, &base_launch(TargetArch::Sm90a, 256, 1))
            .expect_err("mismatched named barrier thread count must fail");
        assert_eq!(vio.domain, CheckDomain::Sync);
        assert_eq!(vio.kind, ViolationKind::InvalidNamedBarrier);
    }

    // 7. Raw `.param` TMA handle (`mov.u64` without `cvta.param.u64`) faults on real Hopper/Blackwell
    //    silicon with CUDA_ERROR_MISALIGNED_ADDRESS (716) -> both verifier and simulator MUST fail closed.
    {
        let mut kb = KernelBuilder::new_sm90a("k_missing_cvta_tmap");
        let tmap_a = kb.param_tensor_map("tmap_a");
        let tmap_b = kb.param_tensor_map("tmap_b");
        let c_ptr = kb.param_ptr("c");
        let mut arena = ExternSmemArena::declare(&mut kb, "smem");
        let s_a = arena.alloc(64 * 16 * 2, SmemAlign::B128);
        let s_b = arena.alloc(16 * 16 * 2, SmemAlign::B128);
        let s_mb = arena.alloc(8, SmemAlign::B16);
        let tid = kb.tid_x();
        let lane = kb.laneid();
        let wid = kb.warpid();
        let p_t0 = kb.setp_eq_u32_imm(tid, 0);
        let c0 = kb.const_u32(0);
        let r_a = s_a.addr(&mut kb);
        let r_b = s_b.addr(&mut kb);
        let mbar = Mbarrier::from_addr(s_mb.addr(&mut kb));
        kb.if_then(p_t0, |kb| mbar.init_cta(kb, 1));
        kb.bar_sync();
        kb.if_then(p_t0, |kb| {
            mbar.expect_tx_cta(kb, 64 * 16 * 2 + 16 * 16 * 2);
            tmap_a.load_g2s(kb, r_a, &[c0, c0], &mbar).expect("a");
            tmap_b.load_g2s(kb, r_b, &[c0, c0], &mbar).expect("b");
        });
        mbar.wait_parity(&mut kb, 0);
        let a_desc = kb.gmma_smem_desc(r_a, SwizzleLayout::Xor32B);
        let b_desc = kb.gmma_smem_desc(r_b, SwizzleLayout::Xor32B);
        let d: Vec<RegF32> = (0..8).map(|_| kb.const_f32(0.0)).collect();
        kb.wgmma_fence();
        kb.wgmma_ss_bf16_f32(&d, a_desc, b_desc, false)
            .expect("wgmma");
        kb.wgmma_commit_group();
        kb.wgmma_wait_group(0);
        let coords = MmaLaneCoords::from_lane(&mut kb, lane);
        store_wgmma_f32_tile(&mut kb, c_ptr, c0, wid, coords, &d, 16);
        let (ptx_ok, static_smem) = kb.finish();
        let ptx_bad = ptx_ok.replacen("cvta.param.u64", "mov.u64", 1);
        assert_ne!(ptx_ok, ptx_bad, "expected cvta.param.u64 in DSL TMA PTX");

        let spec = matmul_spec(
            "missing_cvta_tmap",
            SpecDType::Bf16,
            SpecDType::Bf16,
            SpecDType::F32,
            64,
            16,
            16,
            None,
            None,
            0.5,
        );
        let mut tensor_maps = BTreeMap::new();
        tensor_maps.insert("tmap_a".into(), tmap_2d("a", 16, 64, TensorMapSwizzle::B32));
        tensor_maps.insert("tmap_b".into(), tmap_2d("b", 16, 16, TensorMapSwizzle::B32));
        let launch = LaunchBinding {
            entry: "k_missing_cvta_tmap".to_string(),
            target_sm: "sm_90a".to_string(),
            cuda_minor_version: 0,
            block: [128, 1, 1],
            grid: ["1".into(), "1".into(), "1".into()],
            static_smem_bytes: static_smem,
            dynamic_smem_bytes: arena.total_bytes(),
            max_smem_limit: 98_304,
            cluster_ctas: 1,
            non_portable_cluster_optin: false,
            pdl: false,
            pdl_dependent: Vec::new(),
            arg_map: vec!["tmap_a".into(), "tmap_b".into(), "c".into()],
            tensor_maps,
            multi_gpu: None,
        };
        let rep = verify_ptx(
            &ptx_bad,
            &spec,
            &launch,
            &VerifyConfig::safety_only(SolverMode::Z3),
        );
        assert_eq!(
            rep.verdict,
            Verdict::Fail,
            "raw mov.u64 TMA handle without cvta.param.u64 must fail verification"
        );
        assert!(
            rep.failures
                .iter()
                .any(|f| f.message.contains("cvta.param.u64")),
            "expected explicit cvta.param.u64 diagnostic, got: {:#?}",
            rep.failures
        );

        let mut bufs = BTreeMap::new();
        bufs.insert("a".into(), vec![0u8; 64 * 16 * 2]);
        bufs.insert("b".into(), vec![0u8; 16 * 16 * 2]);
        bufs.insert("c".into(), vec![0u8; 64 * 16 * 4]);
        let mut dims = BTreeMap::new();
        dims.insert("M".into(), 64);
        dims.insert("N".into(), 16);
        dims.insert("K".into(), 16);
        let sim_cfg = SimConfig {
            grid: [1, 1, 1],
            block: [128, 1, 1],
            cluster_ctas: 1,
            smem_bytes: 65_536,
            buffers: bufs,
            ..Default::default()
        };
        let module = parse_ptx(&ptx_bad).expect("parse ptx_bad");
        let sim_err = simulate_grid_with_spec(&module, &spec, &launch, &dims, &sim_cfg)
            .expect_err("simulator must reject raw .param TMA handle without cvta.param.u64");
        assert!(
            sim_err.message.contains("cvta.param.u64"),
            "expected explicit cvta.param.u64 simulator error, got: {sim_err}"
        );
    }

    // 8. Raw PTX `%warpid` reads a volatile physical SM warp slot rather than the logical CTA
    //    warp index (`%tid.x >> 5`) -> both verifier and simulator MUST fail closed.
    {
        let ptx_warpid = r#"
.version 8.7
.target sm_90a
.address_size 64
.visible .entry k_raw_warpid(.param .u64 a, .param .u64 b, .param .u64 c)
{
    .reg .b32 %r<4>;
    mov.u32 %r0, %warpid;
    ret;
}
"#;
        let spec = matmul_spec(
            "raw_warpid",
            SpecDType::Bf16,
            SpecDType::Bf16,
            SpecDType::F32,
            64,
            16,
            16,
            None,
            None,
            0.5,
        );
        let launch = LaunchBinding {
            entry: "k_raw_warpid".to_string(),
            target_sm: "sm_90a".to_string(),
            cuda_minor_version: 0,
            block: [128, 1, 1],
            grid: ["1".into(), "1".into(), "1".into()],
            static_smem_bytes: 0,
            dynamic_smem_bytes: 0,
            max_smem_limit: 98_304,
            cluster_ctas: 1,
            non_portable_cluster_optin: false,
            pdl: false,
            pdl_dependent: Vec::new(),
            arg_map: vec!["a".into(), "b".into(), "c".into()],
            tensor_maps: BTreeMap::new(),
            multi_gpu: None,
        };
        let rep = verify_ptx(
            ptx_warpid,
            &spec,
            &launch,
            &VerifyConfig::safety_only(SolverMode::Z3),
        );
        assert_eq!(
            rep.verdict,
            Verdict::Fail,
            "raw %warpid must fail verification"
        );
        assert!(
            rep.failures.iter().any(|f| f.message.contains("%warpid")),
            "expected explicit %warpid diagnostic, got: {:#?}",
            rep.failures
        );

        let mut bufs = BTreeMap::new();
        bufs.insert("a".into(), vec![0u8; 64 * 16 * 2]);
        bufs.insert("b".into(), vec![0u8; 16 * 16 * 2]);
        bufs.insert("c".into(), vec![0u8; 64 * 16 * 4]);
        let sim_cfg = SimConfig {
            grid: [1, 1, 1],
            block: [128, 1, 1],
            buffers: bufs,
            ..Default::default()
        };
        let module = parse_ptx(ptx_warpid).expect("parse ptx_warpid");
        let sim_err = verikernel::sim::simulate_grid(&module, "k_raw_warpid", &sim_cfg)
            .expect_err("simulator must reject raw %warpid");
        assert!(
            sim_err.message.contains("%warpid"),
            "expected explicit %warpid simulator error, got: {sim_err}"
        );
    }

    // 9. GMMA `NoSwizzle` (`layout_type=0`) paired with a flat 32B-wide TMA `Swizzle::None` tile
    //    disagrees with real Hopper 8x16B core-matrix LBO/SBO addressing -> verifier MUST fail closed.
    {
        let mut kb = KernelBuilder::new_sm90a("k_noswizzle_flat_reject");
        let tmap_a = kb.param_tensor_map("tmap_a");
        let tmap_b = kb.param_tensor_map("tmap_b");
        let c_ptr = kb.param_ptr("c");
        let mut arena = ExternSmemArena::declare(&mut kb, "smem");
        let s_a = arena.alloc(64 * 16 * 2, SmemAlign::B128);
        let s_b = arena.alloc(8 * 16 * 2, SmemAlign::B128);
        let s_mb = arena.alloc(8, SmemAlign::B16);
        let tid = kb.tid_x();
        let lane = kb.laneid();
        let wid = kb.warpid();
        let p_t0 = kb.setp_eq_u32_imm(tid, 0);
        let c0 = kb.const_u32(0);
        let r_a = s_a.addr(&mut kb);
        let r_b = s_b.addr(&mut kb);
        let mbar = Mbarrier::from_addr(s_mb.addr(&mut kb));
        kb.if_then(p_t0, |kb| mbar.init_cta(kb, 1));
        kb.bar_sync();
        kb.if_then(p_t0, |kb| {
            mbar.expect_tx_cta(kb, 64 * 16 * 2 + 8 * 16 * 2);
            tmap_a.load_g2s(kb, r_a, &[c0, c0], &mbar).expect("tma a");
            tmap_b.load_g2s(kb, r_b, &[c0, c0], &mbar).expect("tma b");
        });
        mbar.wait_parity(&mut kb, 0);
        let a_desc = kb.gmma_smem_desc(r_a, SwizzleLayout::Xor32B);
        let b_desc = kb.gmma_smem_desc(r_b, SwizzleLayout::Xor32B);
        let d: Vec<RegF32> = (0..4).map(|_| kb.const_f32(0.0)).collect();
        kb.wgmma_fence();
        kb.wgmma_ss_bf16_f32(&d, a_desc, b_desc, false)
            .expect("wgmma");
        kb.wgmma_commit_group();
        kb.wgmma_wait_group(0);
        let coords = MmaLaneCoords::from_lane(&mut kb, lane);
        store_wgmma_f32_tile(&mut kb, c_ptr, c0, wid, coords, &d, 8);
        let (ptx_orig, static_smem) = kb.finish();
        // Patch ONLY `b_desc`'s 2-bit `layout_type` from `Xor32B` (`3`) to raw PTX `NoSwizzle` (`0`)
        // to test raw untrusted PTX rejection now that `SwizzleLayout::NoSwizzle` is unrepresentable in the DSL.
        let (head, tail) = ptx_orig
            .rsplit_once("0xc000001000010000")
            .expect("b_desc Xor32B literal");
        let ptx_bad = format!("{head}0x0000001000010000{tail}");

        let spec = matmul_spec(
            "noswizzle_flat_reject",
            SpecDType::Bf16,
            SpecDType::Bf16,
            SpecDType::F32,
            64,
            8,
            16,
            None,
            None,
            0.25,
        );
        let mut tensor_maps = BTreeMap::new();
        tensor_maps.insert("tmap_a".into(), tmap_2d("a", 16, 64, TensorMapSwizzle::B32));
        tensor_maps.insert("tmap_b".into(), tmap_2d("b", 16, 8, TensorMapSwizzle::None));
        let launch = LaunchBinding {
            entry: "k_noswizzle_flat_reject".to_string(),
            target_sm: "sm_90a".to_string(),
            cuda_minor_version: 0,
            block: [128, 1, 1],
            grid: ["1".into(), "1".into(), "1".into()],
            static_smem_bytes: static_smem,
            dynamic_smem_bytes: arena.total_bytes(),
            max_smem_limit: 98_304,
            cluster_ctas: 1,
            non_portable_cluster_optin: false,
            pdl: false,
            pdl_dependent: Vec::new(),
            arg_map: vec!["tmap_a".into(), "tmap_b".into(), "c".into()],
            tensor_maps,
            multi_gpu: None,
        };
        let rep = verify_ptx(
            &ptx_bad,
            &spec,
            &launch,
            &VerifyConfig::safety_only(SolverMode::Z3),
        );
        assert_eq!(
            rep.verdict,
            Verdict::Fail,
            "NoSwizzle paired with flat 32B row-major TMA tile must fail verification"
        );
        assert!(
            rep.failures
                .iter()
                .any(|f| f.message.contains("NoSwizzle") && f.message.contains("core-matrix")),
            "expected explicit NoSwizzle 8x16B core-matrix diagnostic, got: {:#?}",
            rep.failures
        );
    }

    let _ = ParityMode::Fixed(0);
}

#[test]
fn xor64b_tma_ldmatrix_rejects_wrong_swizzle_row_formula() {
    let build = |use_wrong_swizzle_row: bool| {
        let mut kb = KernelBuilder::new_sm90a("k_xor64b_ldmatrix_check");
        let tmap_a = kb.param_tensor_map("tmap_a");
        let tmap_b = kb.param_tensor_map("tmap_b");
        let c_ptr = kb.param_ptr("c");
        let mut arena = ExternSmemArena::declare_aligned(&mut kb, "smem", SmemAlign::B512);
        let s_a = arena.alloc(64 * 32 * 2, SmemAlign::B512);
        let s_b = arena.alloc(8 * 32 * 2, SmemAlign::B512);
        let s_mb = arena.alloc(8, SmemAlign::B16);

        let tid = kb.tid_x();
        let lane = kb.laneid();
        let wid = kb.warpid();
        let p_t0 = kb.setp_eq_u32_imm(tid, 0);
        let c0 = kb.const_u32(0);
        let r_a = s_a.addr(&mut kb);
        let r_b = s_b.addr(&mut kb);
        let mbar = Mbarrier::from_addr(s_mb.addr(&mut kb));

        kb.if_then(p_t0, |kb| {
            mbar.init_cta(kb, 1);
        });
        kb.bar_sync();
        kb.if_then(p_t0, |kb| {
            mbar.expect_tx_cta(kb, 64 * 32 * 2 + 8 * 32 * 2);
            tmap_a.load_g2s(kb, r_a, &[c0, c0], &mbar).expect("tma a");
            tmap_b.load_g2s(kb, r_b, &[c0, c0], &mbar).expect("tma b");
        });
        mbar.wait_parity(&mut kb, 0);

        let l_r16 = kb.and_b32_imm(lane, 15);
        let l_c16 = kb.shr_u32_imm(lane, 4);
        let w_row = kb.mad_lo_u32_imm(wid, 16, l_r16);
        let row_off = kb.mul_lo_u32_imm(w_row, 64);
        let col_off = kb.mul_lo_u32_imm(l_c16, 16);
        let a_off = kb.add_u32(row_off, col_off);
        let a_ld0_lin = kb.add_u32(r_a, a_off);
        let a_ld1_lin = kb.add_u32_imm(a_ld0_lin, 32);

        // Hardware TMA Swizzle<2, 4, 3> uses 128B row-atom stride `((row >> 1) & 3) << 4`;
        // Swizzle<2, 4, 2> `(row & 3) << 4` disagrees on odd rows and must be rejected!
        let swz_row = if use_wrong_swizzle_row {
            kb.and_b32_imm(w_row, 3)
        } else {
            let half_row = kb.shr_u32_imm(w_row, 1);
            kb.and_b32_imm(half_row, 3)
        };
        let a_swz_b = kb.shl_b32_imm(swz_row, 4);
        let a_ptr0 = kb.xor_b32(a_ld0_lin, a_swz_b);
        let a_ptr1 = kb.xor_b32(a_ld1_lin, a_swz_b);
        let a_regs0 = kb.ldmatrix_x4_b16(a_ptr0);
        let a_regs1 = kb.ldmatrix_x4_b16(a_ptr1);

        let b_desc0 = kb.gmma_smem_desc(r_b, SwizzleLayout::Xor64B);
        let b_desc1 = kb.gmma_desc_add_byte_offset(b_desc0, 32);
        let d: Vec<RegF32> = (0..4).map(|_| kb.const_f32(0.0)).collect();
        kb.wgmma_fence();
        kb.wgmma_rs_bf16_f32(&d, a_regs0, b_desc0, false)
            .expect("wgmma rs k0");
        kb.wgmma_rs_bf16_f32(&d, a_regs1, b_desc1, true)
            .expect("wgmma rs k1");
        kb.wgmma_commit_group();
        kb.wgmma_wait_group(0);

        let coords = MmaLaneCoords::from_lane(&mut kb, lane);
        store_wgmma_f32_tile(&mut kb, c_ptr, c0, wid, coords, &d, 8);

        let (ptx, static_smem) = kb.finish();
        let spec = matmul_spec(
            "xor64b_ldmatrix_check",
            SpecDType::Bf16,
            SpecDType::Bf16,
            SpecDType::F32,
            64,
            8,
            32,
            Some(ValueRange {
                min: -2.0,
                max: 2.0,
            }),
            Some(ValueRange {
                min: -2.0,
                max: 2.0,
            }),
            0.25,
        );
        let mut tensor_maps = BTreeMap::new();
        tensor_maps.insert("tmap_a".into(), tmap_2d("a", 32, 64, TensorMapSwizzle::B64));
        tensor_maps.insert("tmap_b".into(), tmap_2d("b", 32, 8, TensorMapSwizzle::B64));
        let launch = LaunchBinding {
            entry: "k_xor64b_ldmatrix_check".to_string(),
            target_sm: "sm_90a".to_string(),
            cuda_minor_version: 0,
            block: [128, 1, 1],
            grid: ["1".into(), "1".into(), "1".into()],
            static_smem_bytes: static_smem,
            dynamic_smem_bytes: arena.total_bytes(),
            max_smem_limit: 98_304,
            cluster_ctas: 1,
            non_portable_cluster_optin: false,
            pdl: false,
            pdl_dependent: Vec::new(),
            arg_map: vec!["tmap_a".into(), "tmap_b".into(), "c".into()],
            tensor_maps,
            multi_gpu: None,
        };
        (ptx, spec, launch)
    };

    let (ptx_ok, spec_ok, launch_ok) = build(false);
    let rep_ok = verify_ptx(
        &ptx_ok,
        &spec_ok,
        &launch_ok,
        &VerifyConfig::all_domains(SolverMode::Z3),
    );
    assert_eq!(
        rep_ok.verdict,
        Verdict::Pass,
        "Xor64B TMA ldmatrix with Swizzle<2,4,3> `((row >> 1) & 3) << 4` must pass: {:#?}",
        rep_ok.failures
    );

    let (ptx_bad, spec_bad, launch_bad) = build(true);
    let rep_bad = verify_ptx(
        &ptx_bad,
        &spec_bad,
        &launch_bad,
        &VerifyConfig::all_domains(SolverMode::Z3),
    );
    assert_ne!(
        rep_bad.verdict,
        Verdict::Pass,
        "Xor64B TMA ldmatrix with Swizzle<2,4,2> `(row & 3) << 4` must fail"
    );
    assert_ne!(
        rep_bad.domains.get(&Domain::Functional),
        Some(&DomainStatus::Pass),
        "Xor64B TMA ldmatrix wrong swizzle row must reject Functional: {:#?}",
        rep_bad.failures
    );
}

#[test]
fn wgmma_rejects_misaligned_tma_and_cp_async_smem_swizzle() {
    // Subcase 1: TmaTile (Xor128B) -> wgmma requires 128B physical swizzle-atom alignment.
    let build_tma_wgmma = |arena_align: SmemAlign| {
        let mut kb = KernelBuilder::new_sm90a("k_wgmma_tma_align");
        let tmap_a = kb.param_tensor_map("tmap_a");
        let tmap_b = kb.param_tensor_map("tmap_b");
        let c_ptr = kb.param_ptr("c");
        // 64B static SMEM forces `.align 64` dynamic SMEM to physical address 64 (not 128B-aligned).
        let _pad = kb.declare_shared("s_pad", SmemAlign::B64, "b8", 1, 64);
        let mut arena = ExternSmemArena::declare_aligned(&mut kb, "smem", arena_align);
        let s_a = arena.alloc(64 * 64 * 2, SmemAlign::B128);
        let s_b = arena.alloc(8 * 64 * 2, SmemAlign::B128);
        let s_mb = arena.alloc(8, SmemAlign::B16);

        let tid = kb.tid_x();
        let lane = kb.laneid();
        let wid = kb.warpid();
        let p_t0 = kb.setp_eq_u32_imm(tid, 0);
        let c0 = kb.const_u32(0);
        let r_a = s_a.addr(&mut kb);
        let r_b = s_b.addr(&mut kb);
        let mbar = Mbarrier::from_addr(s_mb.addr(&mut kb));

        kb.if_then(p_t0, |kb| {
            mbar.init_cta(kb, 1);
        });
        kb.bar_sync();
        kb.if_then(p_t0, |kb| {
            mbar.expect_tx_cta(kb, 64 * 64 * 2 + 8 * 64 * 2);
            tmap_a.load_g2s(kb, r_a, &[c0, c0], &mbar).expect("tma a");
            tmap_b.load_g2s(kb, r_b, &[c0, c0], &mbar).expect("tma b");
        });
        mbar.wait_parity(&mut kb, 0);

        let a_desc0 = kb.gmma_smem_desc(r_a, SwizzleLayout::Xor128B);
        let b_desc0 = kb.gmma_smem_desc(r_b, SwizzleLayout::Xor128B);
        let d: Vec<RegF32> = (0..4).map(|_| kb.const_f32(0.0)).collect();
        kb.wgmma_fence();
        for sub in 0..4u32 {
            let (da, db) = if sub == 0 {
                (a_desc0, b_desc0)
            } else {
                (
                    kb.gmma_desc_add_byte_offset(a_desc0, sub * 32),
                    kb.gmma_desc_add_byte_offset(b_desc0, sub * 32),
                )
            };
            kb.wgmma_ss_bf16_f32(&d, da, db, sub > 0)
                .expect("wgmma ss bf16");
        }
        kb.wgmma_commit_group();
        kb.wgmma_wait_group(0);

        let coords = MmaLaneCoords::from_lane(&mut kb, lane);
        store_wgmma_f32_tile(&mut kb, c_ptr, c0, wid, coords, &d, 8);

        let (ptx, static_smem) = kb.finish();
        let spec = matmul_spec(
            "wgmma_tma_align",
            SpecDType::Bf16,
            SpecDType::Bf16,
            SpecDType::F32,
            64,
            8,
            64,
            Some(ValueRange {
                min: -1.0,
                max: 1.0,
            }),
            Some(ValueRange {
                min: -1.0,
                max: 1.0,
            }),
            0.25,
        );
        let mut tensor_maps = BTreeMap::new();
        tensor_maps.insert(
            "tmap_a".into(),
            tmap_2d("a", 64, 64, TensorMapSwizzle::B128),
        );
        tensor_maps.insert("tmap_b".into(), tmap_2d("b", 64, 8, TensorMapSwizzle::B128));
        let launch = LaunchBinding {
            entry: "k_wgmma_tma_align".to_string(),
            target_sm: "sm_90a".to_string(),
            cuda_minor_version: 0,
            block: [128, 1, 1],
            grid: ["1".into(), "1".into(), "1".into()],
            static_smem_bytes: static_smem,
            dynamic_smem_bytes: arena.total_bytes(),
            max_smem_limit: 98_304,
            cluster_ctas: 1,
            non_portable_cluster_optin: false,
            pdl: false,
            pdl_dependent: Vec::new(),
            arg_map: vec!["tmap_a".into(), "tmap_b".into(), "c".into()],
            tensor_maps,
            multi_gpu: None,
        };
        (ptx, spec, launch)
    };

    let (ptx_ok, spec_ok, launch_ok) = build_tma_wgmma(SmemAlign::B128);
    let rep_ok = verify_ptx(
        &ptx_ok,
        &spec_ok,
        &launch_ok,
        &VerifyConfig::all_domains(SolverMode::Z3),
    );
    assert_eq!(
        rep_ok.verdict,
        Verdict::Pass,
        "TmaTile Xor128B -> wgmma with .align 128 must pass: {:#?}",
        rep_ok.failures
    );

    let (ptx_bad, spec_bad, launch_bad) = build_tma_wgmma(SmemAlign::B64);
    let rep_bad = verify_ptx(
        &ptx_bad,
        &spec_bad,
        &launch_bad,
        &VerifyConfig::all_domains(SolverMode::Z3),
    );
    assert_ne!(
        rep_bad.verdict,
        Verdict::Pass,
        "TmaTile Xor128B -> wgmma with .align 64 after 64B static SMEM must fail"
    );
    assert_ne!(
        rep_bad.domains.get(&Domain::Functional),
        Some(&DomainStatus::Pass),
        "misaligned TmaTile Xor128B -> wgmma must reject Functional: {:#?}",
        rep_bad.failures
    );

    // Subcase 2: Software cp.async SmemTile2D (Xor32B, Swizzle<1,4,3>) -> wgmma requires 256B
    // physical alignment (`tma_swizzle_physical_period(Xor32B)`), whereas TmaTile B only needs 32B.
    let build_cp_async_wgmma = |arena_align: SmemAlign| {
        let mut kb = KernelBuilder::new_sm90a("k_wgmma_cpasync_align");
        let a_ptr = kb.param_ptr("a");
        let tmap_b = kb.param_tensor_map("tmap_b");
        let c_ptr = kb.param_ptr("c");
        // 128B static SMEM places `.align 128` dynamic SMEM at 128 (valid for TmaTile B, but NOT
        // 256B-aligned for software cp.async SmemTile2D A!).
        let _pad = kb.declare_shared("s_pad", SmemAlign::B128, "b8", 1, 128);
        let mut arena = ExternSmemArena::declare_aligned(&mut kb, "smem", arena_align);
        let s_a = arena.alloc(64 * 16 * 2, SmemAlign::B256);
        let s_b = arena.alloc(8 * 16 * 2, SmemAlign::B256);
        let s_mb = arena.alloc(8, SmemAlign::B16);

        let tid = kb.tid_x();
        let lane = kb.laneid();
        let wid = kb.warpid();
        let p_t0 = kb.setp_eq_u32_imm(tid, 0);
        let c0 = kb.const_u32(0);
        let r_a = s_a.addr(&mut kb);
        let r_b = s_b.addr(&mut kb);
        let mbar = Mbarrier::from_addr(s_mb.addr(&mut kb));

        kb.if_then(p_t0, |kb| {
            mbar.init_cta(kb, 1);
        });
        kb.bar_sync();
        kb.if_then(p_t0, |kb| {
            mbar.expect_tx_cta(kb, 8 * 16 * 2);
            tmap_b.load_g2s(kb, r_b, &[c0, c0], &mbar).expect("tma b");
        });

        // 128 threads x 1 cp.async copy all 64 rows x 2 16B chunks = 2048B of A with Swizzle<1,4,3>.
        let l_r16 = kb.and_b32_imm(lane, 15);
        let l_chunk = kb.shr_u32_imm(lane, 4);
        let a_row = kb.mad_lo_u32_imm(wid, 16, l_r16);
        let g_a = kb.global_addr_2d(a_ptr, a_row, 32, l_chunk, 16);
        let s_row_off = kb.mul_lo_u32_imm(a_row, 32);
        let chunk_b = kb.shl_b32_imm(l_chunk, 4);
        let s_off = kb.add_u32(s_row_off, chunk_b);
        let s_lin = kb.add_u32(r_a, s_off);
        let lg = kb.shr_u32_imm(lane, 2);
        let swz_r = kb.and_b32_imm(lg, 1);
        let swz = kb.shl_b32_imm(swz_r, 4);
        let s_ptr = kb.xor_b32(s_lin, swz);
        let c16 = kb.const_u32(16);
        kb.cp_async_16b_zfill(s_ptr, g_a, c16);
        kb.cp_async_commit_group();
        kb.cp_async_wait_group(0);
        mbar.wait_parity(&mut kb, 0);
        kb.bar_sync();
        kb.fence_proxy_async_shared_cta();

        let a_desc = kb.gmma_smem_desc(r_a, SwizzleLayout::Xor32B);
        let b_desc = kb.gmma_smem_desc(r_b, SwizzleLayout::Xor32B);
        let d: Vec<RegF32> = (0..4).map(|_| kb.const_f32(0.0)).collect();
        kb.wgmma_fence();
        kb.wgmma_ss_bf16_f32(&d, a_desc, b_desc, false)
            .expect("wgmma ss bf16");
        kb.wgmma_commit_group();
        kb.wgmma_wait_group(0);

        let coords = MmaLaneCoords::from_lane(&mut kb, lane);
        store_wgmma_f32_tile(&mut kb, c_ptr, c0, wid, coords, &d, 8);

        let (ptx, static_smem) = kb.finish();
        let spec = matmul_spec(
            "wgmma_cpasync_align",
            SpecDType::Bf16,
            SpecDType::Bf16,
            SpecDType::F32,
            64,
            8,
            16,
            Some(ValueRange {
                min: -1.0,
                max: 1.0,
            }),
            Some(ValueRange {
                min: -1.0,
                max: 1.0,
            }),
            0.25,
        );
        let mut tensor_maps = BTreeMap::new();
        tensor_maps.insert("tmap_b".into(), tmap_2d("b", 16, 8, TensorMapSwizzle::B32));
        let launch = LaunchBinding {
            entry: "k_wgmma_cpasync_align".to_string(),
            target_sm: "sm_90a".to_string(),
            cuda_minor_version: 0,
            block: [128, 1, 1],
            grid: ["1".into(), "1".into(), "1".into()],
            static_smem_bytes: static_smem,
            dynamic_smem_bytes: arena.total_bytes(),
            max_smem_limit: 98_304,
            cluster_ctas: 1,
            non_portable_cluster_optin: false,
            pdl: false,
            pdl_dependent: Vec::new(),
            arg_map: vec!["a".into(), "tmap_b".into(), "c".into()],
            tensor_maps,
            multi_gpu: None,
        };
        (ptx, spec, launch)
    };

    let (ptx_cp_ok, spec_cp_ok, launch_cp_ok) = build_cp_async_wgmma(SmemAlign::B256);
    let rep_cp_ok = verify_ptx(
        &ptx_cp_ok,
        &spec_cp_ok,
        &launch_cp_ok,
        &VerifyConfig::all_domains(SolverMode::Z3),
    );
    assert_eq!(
        rep_cp_ok.verdict,
        Verdict::Pass,
        "cp.async SmemTile2D Xor32B -> wgmma with .align 256 must pass: {:#?}",
        rep_cp_ok.failures
    );

    let (ptx_cp_bad, spec_cp_bad, launch_cp_bad) = build_cp_async_wgmma(SmemAlign::B128);
    let rep_cp_bad = verify_ptx(
        &ptx_cp_bad,
        &spec_cp_bad,
        &launch_cp_bad,
        &VerifyConfig::all_domains(SolverMode::Z3),
    );
    assert_ne!(
        rep_cp_bad.verdict,
        Verdict::Pass,
        "cp.async SmemTile2D Xor32B -> wgmma with .align 128 after 128B static SMEM must fail"
    );
    assert_ne!(
        rep_cp_bad.domains.get(&Domain::Functional),
        Some(&DomainStatus::Pass),
        "misaligned cp.async SmemTile2D Xor32B -> wgmma must reject Functional: {:#?}",
        rep_cp_bad.failures
    );
}

#[test]
fn wgmma_rejects_invalid_scale_d_and_zero_sbo_descriptor() {
    let mut kb = KernelBuilder::new_sm90a("k_wgmma_desc_guard");
    let tmap_a = kb.param_tensor_map("tmap_a");
    let tmap_b = kb.param_tensor_map("tmap_b");
    let c_ptr = kb.param_ptr("c");
    let mut arena = ExternSmemArena::declare(&mut kb, "smem");
    let s_a = arena.alloc(64 * 16 * 2, SmemAlign::B128);
    let s_b = arena.alloc(16 * 16 * 2, SmemAlign::B128);
    let s_mb = arena.alloc(8, SmemAlign::B16);

    let tid = kb.tid_x();
    let lane = kb.laneid();
    let wid = kb.warpid();
    let p_t0 = kb.setp_eq_u32_imm(tid, 0);
    let c0 = kb.const_u32(0);
    let r_a = s_a.addr(&mut kb);
    let r_b = s_b.addr(&mut kb);
    let mbar = Mbarrier::from_addr(s_mb.addr(&mut kb));

    kb.if_then(p_t0, |kb| {
        mbar.init_cta(kb, 1);
    });
    kb.bar_sync();
    kb.if_then(p_t0, |kb| {
        mbar.expect_tx_cta(kb, 64 * 16 * 2 + 16 * 16 * 2);
        tmap_a.load_g2s(kb, r_a, &[c0, c0], &mbar).expect("tma a");
        tmap_b.load_g2s(kb, r_b, &[c0, c0], &mbar).expect("tma b");
    });
    mbar.wait_parity(&mut kb, 0);

    let a_desc = kb.gmma_smem_desc(r_a, SwizzleLayout::Xor32B);
    let b_desc = kb.gmma_smem_desc(r_b, SwizzleLayout::Xor32B);
    let d: Vec<RegF32> = (0..8).map(|_| kb.const_f32(0.0)).collect();
    kb.wgmma_fence();
    kb.wgmma_ss_f16_f32(&d, a_desc, b_desc, false)
        .expect("wgmma f16");
    kb.wgmma_commit_group();
    kb.wgmma_wait_group(0);

    let coords = MmaLaneCoords::from_lane(&mut kb, lane);
    store_wgmma_f32_tile(&mut kb, c_ptr, c0, wid, coords, &d, 16);

    let (ptx_ok, static_smem) = kb.finish();
    let spec = matmul_spec(
        "wgmma_desc_guard",
        SpecDType::F16,
        SpecDType::F16,
        SpecDType::F32,
        64,
        16,
        16,
        Some(ValueRange {
            min: -2.0,
            max: 2.0,
        }),
        Some(ValueRange {
            min: -2.0,
            max: 2.0,
        }),
        0.25,
    );
    let mut tensor_maps = BTreeMap::new();
    tensor_maps.insert("tmap_a".into(), tmap_2d("a", 16, 64, TensorMapSwizzle::B32));
    tensor_maps.insert("tmap_b".into(), tmap_2d("b", 16, 16, TensorMapSwizzle::B32));
    let launch = LaunchBinding {
        entry: "k_wgmma_desc_guard".to_string(),
        target_sm: "sm_90a".to_string(),
        cuda_minor_version: 0,
        block: [128, 1, 1],
        grid: ["1".into(), "1".into(), "1".into()],
        static_smem_bytes: static_smem,
        dynamic_smem_bytes: arena.total_bytes(),
        max_smem_limit: 98_304,
        cluster_ctas: 1,
        non_portable_cluster_optin: false,
        pdl: false,
        pdl_dependent: Vec::new(),
        arg_map: vec!["tmap_a".into(), "tmap_b".into(), "c".into()],
        tensor_maps,
        multi_gpu: None,
    };

    let rep_ok = verify_ptx(
        &ptx_ok,
        &spec,
        &launch,
        &VerifyConfig::all_domains(SolverMode::Z3),
    );
    assert_eq!(
        rep_ok.verdict,
        Verdict::Pass,
        "baseline wgmma f16 SS must pass: {:#?}",
        rep_ok.failures
    );

    // Mutation 1: invalid `scale_d = 2` (outside {0, 1}).
    let ptx_bad_scale = ptx_ok.replacen(", 0, 1, 1, 0, 0;", ", 2, 1, 1, 0, 0;", 1);
    assert_ne!(ptx_bad_scale, ptx_ok, "expected scale_d literal in wgmma");
    let rep_scale = verify_ptx(
        &ptx_bad_scale,
        &spec,
        &launch,
        &VerifyConfig::all_domains(SolverMode::Z3),
    );
    assert_ne!(
        rep_scale.verdict,
        Verdict::Pass,
        "wgmma with invalid scale_d = 2 must fail"
    );
    assert_ne!(
        rep_scale.domains.get(&Domain::Functional),
        Some(&DomainStatus::Pass),
        "wgmma with invalid scale_d = 2 must reject Functional: {:#?}",
        rep_scale.failures
    );

    // Mutation 2: zero SBO (`bits[32..46] = 0`) in GMMA descriptor.
    let (head, tail) = ptx_ok
        .rsplit_once("0xc000001000010000")
        .expect("b_desc Xor32B literal");
    let ptx_zero_sbo = format!("{head}0xc000000000010000{tail}");
    let rep_sbo = verify_ptx(
        &ptx_zero_sbo,
        &spec,
        &launch,
        &VerifyConfig::all_domains(SolverMode::Z3),
    );
    assert_ne!(
        rep_sbo.verdict,
        Verdict::Pass,
        "wgmma with zero-SBO descriptor must fail"
    );
    assert_ne!(
        rep_sbo.domains.get(&Domain::Functional),
        Some(&DomainStatus::Pass),
        "wgmma with zero-SBO descriptor must reject Functional: {:#?}",
        rep_sbo.failures
    );
}
