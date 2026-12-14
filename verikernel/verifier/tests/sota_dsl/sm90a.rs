#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]

use super::{
    SotaKernelArtifact, advance_ring_stage, buf_param, buf_param_mag_tol, dim_range,
    emit_gated_delta_rule_step, emit_stmatrix_epilogue_64x64, flash_attention_gqa_spec,
    init_ring_mbarriers, scalar_dim, tmap_binding,
};
use std::collections::BTreeMap;
use verikernel::spec::{
    BufferAccess, LaunchBinding, NumericsMode, NumericsPolicy, OpSpec, PointwiseOp, SpecDType,
    TensorMapSwizzle, TensorNode,
};
use verikernel_dsl::{
    ExternSmemArena, KernelBuilder, Mbarrier, Reg32, RegF32, SmemAlign, SwizzleLayout,
};

#[derive(Clone, Copy, PartialEq, Eq)]
enum HopperGemmVariant {
    Bf16,
    Fp8Scaled,
    GroupedMoeBf16,
}

/// Emits all 5 Hopper (`sm_90a`) flagship compute kernels in deterministic order.
pub fn all_sm90a_kernels() -> Vec<SotaKernelArtifact> {
    vec![
        emit_three_wg_gemm_sm90a(HopperGemmVariant::Bf16),
        emit_three_wg_gemm_sm90a(HopperGemmVariant::Fp8Scaled),
        emit_flash_attention_gqa_wgmma(),
        emit_gated_delta_rule_step("sm_90a"),
        emit_three_wg_gemm_sm90a(HopperGemmVariant::GroupedMoeBf16),
    ]
}

/// Emits a 3-warpgroup (`384`-thread) Hopper `sm_90a` TMA + `wgmma` GEMM over a 3-stage dynamic
/// `.extern .shared` `Xor128B` `mbarrier` ring:
/// - `Bf16`: `128x64` tile (`2048` CTAs on `4096^2` -> `97.25%` 78-SM wave efficiency, 2 CTAs/SM),
///   `BK = 64` (`4 x m64n64k16.f32.bf16.bf16` per stage)
/// - `Fp8Scaled`: `128x64` tile (`2048` CTAs, `<= 85` regs -> 2 CTAs/SM), `BK = 128`
///   (`4 x m64n64k32.f32.e4m3.e4m3` + periodic IEEE-754 f32 promotion + `a_scale * b_scale`)
/// - `GroupedMoeBf16`: `128x128` tile, `BK = 64` 2D `x_sorted[M, K]` x 3D TMA `w[E, N, K]`
///   indexed by `tile_expert_ids[ctaid.y]`
fn emit_three_wg_gemm_sm90a(variant: HopperGemmVariant) -> SotaKernelArtifact {
    const N_STAGES: u32 = 3;
    const STAGE_A_BYTES: u32 = 16_384; // 128 rows x 128B (2 x 64-row 8192B Xor128B boxes)
    let is_n64 = matches!(
        variant,
        HopperGemmVariant::Bf16 | HopperGemmVariant::Fp8Scaled
    );
    let stage_b_bytes: u32 = if is_n64 { 8_192 } else { 16_384 };
    let stage_b_shift: u32 = if is_n64 { 13 } else { 14 };
    let stage_tx_bytes: u32 = STAGE_A_BYTES + stage_b_bytes;
    let bn: u32 = if is_n64 { 64 } else { 128 };
    let bn_shift: u32 = if is_n64 { 6 } else { 7 };
    let acc_regs: usize = if is_n64 { 32 } else { 64 };

    let (name, entry, bk) = match variant {
        HopperGemmVariant::Bf16 => ("tiled_gemm_bf16_wgmma", "k_tiled_gemm_bf16_wgmma", 64u32),
        HopperGemmVariant::Fp8Scaled => ("tiled_gemm_fp8_wgmma", "k_tiled_gemm_fp8_wgmma", 128u32),
        HopperGemmVariant::GroupedMoeBf16 => (
            "grouped_moe_gemm_bf16_wgmma",
            "k_grouped_moe_gemm_bf16_wgmma",
            64u32,
        ),
    };

    let mut kb = KernelBuilder::new_sm90a(entry);
    let mut dyn_arena = ExternSmemArena::declare(&mut kb, "smem_ab");
    let slice_a = dyn_arena.alloc(N_STAGES * STAGE_A_BYTES, SmemAlign::B128);
    let slice_b = dyn_arena.alloc(N_STAGES * stage_b_bytes, SmemAlign::B128);
    let dynamic_smem_bytes = dyn_arena.total_bytes();

    // Parameters.
    let tmap_a = kb.param_tensor_map("tmap_a");
    let tmap_b = kb.param_tensor_map("tmap_b");
    let tmap_c = kb.param_tensor_map("tmap_c");
    let fp8_scales = if variant == HopperGemmVariant::Fp8Scaled {
        let sa = kb.param_ptr("a_scale");
        let sb = kb.param_ptr("b_scale");
        Some((sa, sb))
    } else {
        None
    };
    let expert_ids_ptr = if variant == HopperGemmVariant::GroupedMoeBf16 {
        Some(kb.param_ptr("tile_expert_ids"))
    } else {
        None
    };
    let k_dim = kb.param_u32("k_dim");

    // Static SMEM: 2 (for 128x64) or 4 (for 128x128) x 8192B output tiles + 2 x 3 mbarriers.
    let s_c0 = kb.declare_shared("s_c0", SmemAlign::B128, "b8", 1, 8192);
    let s_c1 = if is_n64 {
        None
    } else {
        Some(kb.declare_shared("s_c1", SmemAlign::B128, "b8", 1, 8192))
    };
    let s_c2 = kb.declare_shared("s_c2", SmemAlign::B128, "b8", 1, 8192);
    let s_c3 = if is_n64 {
        None
    } else {
        Some(kb.declare_shared("s_c3", SmemAlign::B128, "b8", 1, 8192))
    };
    let full_mb_reg = kb.declare_shared("full_mb", SmemAlign::B16, "b64", 8, N_STAGES);
    let empty_mb_reg = kb.declare_shared("empty_mb", SmemAlign::B16, "b64", 8, N_STAGES);

    // Coordinates.
    let tid = kb.tid_x();
    let lane = kb.laneid();
    let wid = kb.shr_u32_imm(tid, 5);
    let wg = kb.shr_u32_imm(tid, 7);
    let wgw = kb.and_b32_imm(wid, 3);
    let cta_x = kb.ctaid_x();
    let cta_y = kb.ctaid_y();
    let cta_n = kb.shl_b32_imm(cta_x, bn_shift); // ctaid.x * BN
    let cta_n64 = if is_n64 {
        None
    } else {
        Some(kb.add_u32_imm(cta_n, 64))
    };
    let cta_m = kb.shl_b32_imm(cta_y, 7); // ctaid.y * 128
    let cta_m64 = kb.add_u32_imm(cta_m, 64);

    let expert_id = expert_ids_ptr.map(|ptr| {
        let addr = kb.global_addr_1d(ptr, cta_y, 4);
        kb.ld_global_u32(addr)
    });

    let fmb_base = kb.smem_base(&full_mb_reg);
    let emb_base = kb.smem_base(&empty_mb_reg);
    let sa_base = slice_a.addr(&mut kb);
    let sb_base = slice_b.addr(&mut kb);
    let p_t0 = kb.setp_eq_u32_imm(tid, 0);

    // Initialize 3 full + 3 empty mbarriers on thread 0 (empty expects 256 consumer threads).
    kb.if_then(p_t0, |kb| {
        init_ring_mbarriers(kb, fmb_base, emb_base, N_STAGES, 256);
        kb.fence_mbarrier_init_release_cluster();
    });
    kb.bar_sync();

    let p_wg0 = kb.setp_eq_u32_imm(wg, 0);
    kb.if_else(
        p_wg0,
        |kb| {
            // --- WG0: TMA Producer ---
            kb.setmaxnreg_dec(40);
            let k = kb.const_u32(0);
            let st = kb.const_u32(0);
            let par = kb.const_u32(1);
            kb.while_lt_u32_step(k, k_dim, bk, |kb, k_cur| {
                let mboff = kb.shl_b32_imm(st, 3);
                let fmb_cur = Mbarrier::from_addr(kb.add_u32(fmb_base, mboff));
                let emb_cur = Mbarrier::from_addr(kb.add_u32(emb_base, mboff));
                emb_cur.wait_parity_reg(kb, par);
                kb.if_then(p_t0, |kb| {
                    let st_off_a = kb.shl_b32_imm(st, 14); // stage * 16384
                    let st_off_b = kb.shl_b32_imm(st, stage_b_shift);
                    let sa_top = kb.add_u32(sa_base, st_off_a);
                    let sa_bot = kb.add_u32_imm(sa_top, 8192);
                    let sb_cur = kb.add_u32(sb_base, st_off_b);
                    fmb_cur.expect_tx_cta(kb, stage_tx_bytes);
                    tmap_a
                        .load_g2s(kb, sa_top, &[k_cur, cta_m], &fmb_cur)
                        .expect("2D TMA A_top");
                    tmap_a
                        .load_g2s(kb, sa_bot, &[k_cur, cta_m64], &fmb_cur)
                        .expect("2D TMA A_bot");
                    if let Some(e_reg) = expert_id {
                        tmap_b
                            .load_g2s(kb, sb_cur, &[k_cur, cta_n, e_reg], &fmb_cur)
                            .expect("3D TMA MoE W");
                    } else {
                        tmap_b
                            .load_g2s(kb, sb_cur, &[k_cur, cta_n], &fmb_cur)
                            .expect("2D TMA B");
                    }
                });
                advance_ring_stage(kb, st, par, N_STAGES);
            });
        },
        |kb| {
            // --- WG1 & WG2: WGMMA Consumers ---
            let p_wg1 = kb.setp_eq_u32_imm(wg, 1);
            let emit_consumer =
                |kb: &mut KernelBuilder,
                 use_bot_a: bool,
                 c_left: &verikernel_dsl::SmemRegion,
                 c_right: Option<&verikernel_dsl::SmemRegion>| {
                    // Hopper FP8 QGMMA promotes each BK=128 tile (4 wgmma steps) into IEEE-754 f32
                    // accumulators to prevent 14-bit QGMMA fixed-point drift across deep K loops.
                    let use_fp32_promote = variant == HopperGemmVariant::Fp8Scaled;
                    kb.setmaxnreg_inc(if is_n64 { 88 } else { 168 });
                    let mut d_regs: Vec<RegF32> = Vec::with_capacity(acc_regs);
                    for _ in 0..acc_regs {
                        d_regs.push(kb.const_f32(0.0));
                    }
                    let k = kb.const_u32(0);
                    let st = kb.const_u32(0);
                    let par = kb.const_u32(0);
                    kb.while_lt_u32_step(k, k_dim, bk, |kb, _k_cur| {
                        let mboff = kb.shl_b32_imm(st, 3);
                        let fmb_cur = Mbarrier::from_addr(kb.add_u32(fmb_base, mboff));
                        let emb_cur = Mbarrier::from_addr(kb.add_u32(emb_base, mboff));
                        fmb_cur.wait_parity_reg(kb, par);

                        let st_off_a = kb.shl_b32_imm(st, 14);
                        let st_off_b = kb.shl_b32_imm(st, stage_b_shift);
                        let sa_top = kb.add_u32(sa_base, st_off_a);
                        let sa_wg = if use_bot_a {
                            kb.add_u32_imm(sa_top, 8192)
                        } else {
                            sa_top
                        };
                        let sb_cur = kb.add_u32(sb_base, st_off_b);
                        let da0 = kb.gmma_smem_desc(sa_wg, SwizzleLayout::Xor128B);
                        let db0 = kb.gmma_smem_desc(sb_cur, SwizzleLayout::Xor128B);

                        if use_fp32_promote {
                            let tmp_regs: Vec<RegF32> =
                                (0..acc_regs).map(|_| kb.const_f32(0.0)).collect();
                            kb.wgmma_fence();
                            for sub in 0..4u32 {
                                let (da, db) = if sub == 0 {
                                    (da0, db0)
                                } else {
                                    (
                                        kb.gmma_desc_add_byte_offset(da0, sub * 32),
                                        kb.gmma_desc_add_byte_offset(db0, sub * 32),
                                    )
                                };
                                kb.wgmma_ss_fp8_f32(&tmp_regs, da, db, false, false, sub > 0)
                                    .expect("m64n64k32 fp8 wgmma");
                            }
                            kb.wgmma_commit_group();
                            kb.wgmma_wait_group(0);
                            emb_cur.arrive_cta(kb);
                            for (&d_reg, &t_reg) in d_regs.iter().zip(&tmp_regs) {
                                kb.add_f32_into(d_reg, d_reg, t_reg);
                            }
                        } else {
                            kb.wgmma_fence();
                            for sub in 0..4u32 {
                                let (da, db) = if sub == 0 {
                                    (da0, db0)
                                } else {
                                    (
                                        kb.gmma_desc_add_byte_offset(da0, sub * 32),
                                        kb.gmma_desc_add_byte_offset(db0, sub * 32),
                                    )
                                };
                                kb.wgmma_ss_bf16_f32(&d_regs, da, db, true)
                                    .expect("bf16 wgmma");
                            }
                            kb.wgmma_commit_group();
                            kb.wgmma_wait_group(0);
                            emb_cur.arrive_cta(kb);
                        }

                        advance_ring_stage(kb, st, par, N_STAGES);
                    });

                    // Apply tensor-wise FP8 epilogue scaling if requested.
                    if let Some((sa_ptr, sb_ptr)) = fp8_scales {
                        let sa_val = kb.ld_global_f32(sa_ptr);
                        let sb_val = kb.ld_global_f32(sb_ptr);
                        let sc = kb.mul_f32(sa_val, sb_val);
                        for d in &mut d_regs {
                            *d = kb.mul_f32(*d, sc);
                        }
                    }

                    emit_stmatrix_epilogue_64x64(kb, &d_regs[0..32], c_left, wgw, lane);
                    if let Some(cr) = c_right {
                        emit_stmatrix_epilogue_64x64(kb, &d_regs[32..64], cr, wgw, lane);
                    }
                };
            kb.if_else(
                p_wg1,
                |kb| emit_consumer(kb, false, &s_c0, s_c1.as_ref()),
                |kb| emit_consumer(kb, true, &s_c2, s_c3.as_ref()),
            );
        },
    );

    // Epilogue TMA S2G stores across the output tile quadrants.
    kb.bar_sync();
    kb.fence_proxy_async_shared_cta();
    kb.if_then(p_t0, |kb| {
        let sc0 = kb.smem_base(&s_c0);
        let sc2 = kb.smem_base(&s_c2);
        tmap_c
            .store_s2g(kb, &[cta_n, cta_m], sc0)
            .expect("TMA S2G c0");
        if let (Some(c1_reg), Some(n64)) = (&s_c1, cta_n64) {
            let sc1 = kb.smem_base(c1_reg);
            tmap_c
                .store_s2g(kb, &[n64, cta_m], sc1)
                .expect("TMA S2G c1");
        }
        tmap_c
            .store_s2g(kb, &[cta_n, cta_m64], sc2)
            .expect("TMA S2G c2");
        if let (Some(c3_reg), Some(n64)) = (&s_c3, cta_n64) {
            let sc3 = kb.smem_base(c3_reg);
            tmap_c
                .store_s2g(kb, &[n64, cta_m64], sc3)
                .expect("TMA S2G c3");
        }
        kb.cp_async_bulk_commit_group();
        kb.cp_async_bulk_wait_group(0);
    });

    let (ptx, static_smem_bytes) = kb.finish();

    let mut dims = BTreeMap::new();
    dims.insert("M".to_string(), dim_range(128, 16_384, Some(128)));
    dims.insert(
        "N".to_string(),
        dim_range(u64::from(bn), 16_384, Some(u64::from(bn))),
    );
    dims.insert(
        "K".to_string(),
        dim_range(u64::from(bk), 16_384, Some(u64::from(bk))),
    );
    if variant == HopperGemmVariant::GroupedMoeBf16 {
        dims.insert("E".to_string(), dim_range(1, 256, None));
    }

    let mut params = Vec::new();
    let mut math = Vec::new();
    let mut arg_map = vec![
        "tmap_a".to_string(),
        "tmap_b".to_string(),
        "tmap_c".to_string(),
    ];
    let mut tensor_maps = BTreeMap::new();

    match variant {
        HopperGemmVariant::Bf16 => {
            params.push(buf_param(
                "a",
                SpecDType::Bf16,
                &["M", "K"],
                BufferAccess::In,
                Some((-0.5, 0.5)),
                None,
            ));
            params.push(buf_param(
                "b",
                SpecDType::Bf16,
                &["N", "K"],
                BufferAccess::In,
                Some((-0.5, 0.5)),
                None,
            ));
            params.push(buf_param_mag_tol(
                "c",
                SpecDType::Bf16,
                &["M", "N"],
                BufferAccess::Out,
                1e-2,
                1.5e-2,
            ));
            params.push(scalar_dim("k_dim", "K"));
            arg_map.push("k_dim".to_string());
            math.push(TensorNode::Contract {
                out: "c_f32".to_string(),
                lhs: "a".to_string(),
                rhs: "b".to_string(),
                transpose_rhs: true,
                lhs_index: None,
                rhs_index: None,
            });
            math.push(TensorNode::Pointwise {
                out: "c".to_string(),
                func: PointwiseOp::CastBf16,
                inputs: vec!["c_f32".to_string()],
                const_f64: None,
            });
            tensor_maps.insert(
                "tmap_a".into(),
                tmap_binding("a", vec![64, 64], TensorMapSwizzle::B128),
            );
            tensor_maps.insert(
                "tmap_b".into(),
                tmap_binding("b", vec![64, 64], TensorMapSwizzle::B128),
            );
            tensor_maps.insert(
                "tmap_c".into(),
                tmap_binding("c", vec![64, 64], TensorMapSwizzle::B128),
            );
        }
        HopperGemmVariant::Fp8Scaled => {
            params.push(buf_param(
                "a",
                SpecDType::E4m3,
                &["M", "K"],
                BufferAccess::In,
                Some((-1.0, 1.0)),
                None,
            ));
            params.push(buf_param(
                "b",
                SpecDType::E4m3,
                &["N", "K"],
                BufferAccess::In,
                Some((-1.0, 1.0)),
                None,
            ));
            params.push(buf_param_mag_tol(
                "c",
                SpecDType::Bf16,
                &["M", "N"],
                BufferAccess::Out,
                2e-1,
                5e-2,
            ));
            params.push(buf_param(
                "a_scale",
                SpecDType::F32,
                &["1", "1"],
                BufferAccess::In,
                Some((0.125, 2.0)),
                None,
            ));
            params.push(buf_param(
                "b_scale",
                SpecDType::F32,
                &["1", "1"],
                BufferAccess::In,
                Some((0.125, 2.0)),
                None,
            ));
            params.push(scalar_dim("k_dim", "K"));
            arg_map.push("a_scale".to_string());
            arg_map.push("b_scale".to_string());
            arg_map.push("k_dim".to_string());
            math.push(TensorNode::Contract {
                out: "mm".to_string(),
                lhs: "a".to_string(),
                rhs: "b".to_string(),
                transpose_rhs: true,
                lhs_index: None,
                rhs_index: None,
            });
            math.push(TensorNode::Pointwise {
                out: "mm_a".to_string(),
                func: PointwiseOp::Mul,
                inputs: vec!["mm".to_string(), "a_scale".to_string()],
                const_f64: None,
            });
            math.push(TensorNode::Pointwise {
                out: "mm_ab".to_string(),
                func: PointwiseOp::Mul,
                inputs: vec!["mm_a".to_string(), "b_scale".to_string()],
                const_f64: None,
            });
            math.push(TensorNode::Pointwise {
                out: "c".to_string(),
                func: PointwiseOp::CastBf16,
                inputs: vec!["mm_ab".to_string()],
                const_f64: None,
            });
            tensor_maps.insert(
                "tmap_a".into(),
                tmap_binding("a", vec![128, 64], TensorMapSwizzle::B128),
            );
            tensor_maps.insert(
                "tmap_b".into(),
                tmap_binding("b", vec![128, 64], TensorMapSwizzle::B128),
            );
            tensor_maps.insert(
                "tmap_c".into(),
                tmap_binding("c", vec![64, 64], TensorMapSwizzle::B128),
            );
        }
        HopperGemmVariant::GroupedMoeBf16 => {
            params.push(buf_param(
                "x_sorted",
                SpecDType::Bf16,
                &["M", "K"],
                BufferAccess::In,
                Some((-0.5, 0.5)),
                None,
            ));
            params.push(buf_param(
                "w",
                SpecDType::Bf16,
                &["E", "N", "K"],
                BufferAccess::In,
                Some((-0.5, 0.5)),
                None,
            ));
            params.push(buf_param_mag_tol(
                "out",
                SpecDType::Bf16,
                &["M", "N"],
                BufferAccess::Out,
                1e-2,
                1.5e-2,
            ));
            params.push(buf_param(
                "tile_expert_ids",
                SpecDType::U32,
                &["M / 128"],
                BufferAccess::In,
                None,
                None,
            ));
            params.push(scalar_dim("k_dim", "K"));
            arg_map.push("tile_expert_ids".to_string());
            arg_map.push("k_dim".to_string());
            math.push(TensorNode::Reshape {
                out: "x_3d".to_string(),
                input: "x_sorted".to_string(),
                shape: vec!["M / 128".to_string(), "128".to_string(), "K".to_string()],
            });
            math.push(TensorNode::Gather {
                out: "w_3d".to_string(),
                table: "w".to_string(),
                indices: "tile_expert_ids".to_string(),
                axis: Some(0),
                batch_dims: 0,
            });
            math.push(TensorNode::Contract {
                out: "y_3d".to_string(),
                lhs: "x_3d".to_string(),
                rhs: "w_3d".to_string(),
                transpose_rhs: true,
                lhs_index: None,
                rhs_index: None,
            });
            math.push(TensorNode::Reshape {
                out: "y_2d".to_string(),
                input: "y_3d".to_string(),
                shape: vec!["M".to_string(), "N".to_string()],
            });
            math.push(TensorNode::Pointwise {
                out: "out".to_string(),
                func: PointwiseOp::CastBf16,
                inputs: vec!["y_2d".to_string()],
                const_f64: None,
            });
            tensor_maps.insert(
                "tmap_a".into(),
                tmap_binding("x_sorted", vec![64, 64], TensorMapSwizzle::B128),
            );
            tensor_maps.insert(
                "tmap_b".into(),
                tmap_binding("w", vec![64, 128, 1], TensorMapSwizzle::B128),
            );
            tensor_maps.insert(
                "tmap_c".into(),
                tmap_binding("out", vec![64, 64], TensorMapSwizzle::B128),
            );
        }
    }

    let spec = OpSpec {
        op_name: name.to_string(),
        dims,
        params,
        numerics: NumericsPolicy {
            mode: NumericsMode::ExactAlgebraic,
            min_acc_dtype: SpecDType::F32,
            require_finite: true,
            tolerance: None,
        },
        math,
    };

    let launch = LaunchBinding {
        entry: entry.to_string(),
        target_sm: "sm_90a".to_string(),
        cuda_minor_version: 0,
        block: [384, 1, 1],
        grid: [format!("cdiv(N, {bn})"), "cdiv(M, 128)".into(), "1".into()],
        static_smem_bytes,
        dynamic_smem_bytes,
        max_smem_limit: 232_448,
        cluster_ctas: 1,
        non_portable_cluster_optin: false,
        pdl: false,
        pdl_dependent: Vec::new(),
        arg_map,
        tensor_maps,
        multi_gpu: None,
    };

    SotaKernelArtifact {
        name,
        target_sm: "sm_90a",
        ptx,
        spec,
        launch,
    }
}

/// Emits a 3-warpgroup (`384`-thread) Hopper `sm_90a` causal GQA FlashAttention-3 kernel
/// (`B_r = 128, B_c = 64, D = 128`, 4D `[B, H_q, S, 128]` / `[B, H_q / 4, S, 128]` BF16):
/// - `WG0` (`setmaxnreg.dec 40`): 4D TMA producer for `Q_top/Q_bot` (once) and 2-stage `(K, V)` ring
/// - `WG1` & `WG2` (`setmaxnreg.inc 168`): SS `m64n64k16` `wgmma` `QK^T`, causal `-Inf` masking,
///   online softmax (`max` / `ex2.approx.ftz` / `shfl.sync.bfly`), RS `m64n64k16` `trans_b=1` `wgmma`
///   `P @ V`, and `stmatrix` + 4D `TmaStore` BF16 epilogue.
fn emit_flash_attention_gqa_wgmma() -> SotaKernelArtifact {
    const N_STAGES: u32 = 2;
    const TILE_64X64_B: u32 = 8_192; // 64 x 64 bf16 = 8192 B (Xor128B)
    const Q_WG_BYTES: u32 = 2 * TILE_64X64_B; // 64 x 128 bf16 = 16384 B
    const KV_STAGE_BYTES: u32 = 4 * TILE_64X64_B; // K_lo + K_hi + V_lo + V_hi = 32768 B
    const SCALE_F32: f32 = 0.088_388_35_f32; // 1 / sqrt(128)
    const LOG2_E: f32 = std::f32::consts::LOG2_E;
    const NEG_INIT: f32 = -1.0e30_f32;
    const CAUSAL_MASK_NEG: f32 = -1.0e20_f32;

    let mut kb = KernelBuilder::new_sm90a("k_flash_attention_gqa_wgmma");
    let mut dyn_arena = ExternSmemArena::declare(&mut kb, "smem_qkv");
    let slice_q = dyn_arena.alloc(2 * Q_WG_BYTES, SmemAlign::B128); // 32 KB (WG1 + WG2)
    let slice_kv = dyn_arena.alloc(N_STAGES * KV_STAGE_BYTES, SmemAlign::B128); // 64 KB (2 stages)
    let dynamic_smem_bytes = dyn_arena.total_bytes();

    let tmap_q = kb.param_tensor_map("tmap_q");
    let tmap_k = kb.param_tensor_map("tmap_k");
    let tmap_v = kb.param_tensor_map("tmap_v");
    let tmap_o = kb.param_tensor_map("tmap_o");
    let seq_len = kb.param_u32("seq_len");

    // Static SMEM: 4 x 8192B output quadrants + q_mb + 2 full_mb + 2 empty_mb (32,816 B <= 48 KB).
    let s_o0 = kb.declare_shared("s_o0", SmemAlign::B128, "b8", 1, 8192);
    let s_o1 = kb.declare_shared("s_o1", SmemAlign::B128, "b8", 1, 8192);
    let s_o2 = kb.declare_shared("s_o2", SmemAlign::B128, "b8", 1, 8192);
    let s_o3 = kb.declare_shared("s_o3", SmemAlign::B128, "b8", 1, 8192);
    let q_mb = Mbarrier::declare(&mut kb, "q_mb");
    let full_mb_reg = kb.declare_shared("full_mb", SmemAlign::B16, "b64", 8, N_STAGES);
    let empty_mb_reg = kb.declare_shared("empty_mb", SmemAlign::B16, "b64", 8, N_STAGES);

    let tid = kb.tid_x();
    let lane = kb.laneid();
    let wid = kb.shr_u32_imm(tid, 5);
    let wg = kb.shr_u32_imm(tid, 7);
    let wgw = kb.and_b32_imm(wid, 3);
    let gid = kb.shr_u32_imm(lane, 2);
    let tid4 = kb.and_b32_imm(lane, 3);
    let col_pair = kb.shl_b32_imm(tid4, 1);

    let q_tile_idx = kb.ctaid_x();
    let h_q = kb.ctaid_y();
    let batch = kb.ctaid_z();
    let h_kv = kb.shr_u32_imm(h_q, 2); // GQA ratio = 4 (H_q = 4 * H_kv)

    let q_cta = kb.shl_b32_imm(q_tile_idx, 7); // ctaid.x * 128
    let q_cta64 = kb.add_u32_imm(q_cta, 64);
    let q_cta128 = kb.add_u32_imm(q_cta, 128);
    let kv_limit = kb.min_u32(seq_len, q_cta128);
    let c0 = kb.const_u32(0);
    let c64 = kb.const_u32(64);

    let fmb_base = kb.smem_base(&full_mb_reg);
    let emb_base = kb.smem_base(&empty_mb_reg);
    let sq_base = slice_q.addr(&mut kb);
    let skv_base = slice_kv.addr(&mut kb);
    let p_t0 = kb.setp_eq_u32_imm(tid, 0);

    // Initialize q_mb + 2-stage KV ring mbarriers on thread 0.
    kb.if_then(p_t0, |kb| {
        q_mb.init_cta_nofence(kb, 1);
        init_ring_mbarriers(kb, fmb_base, emb_base, N_STAGES, 256);
        kb.fence_mbarrier_init_release_cluster();
    });
    kb.bar_sync();

    // Load Q tiles once via 4D TMA before splitting into producer/consumer warpgroups.
    kb.if_then(p_t0, |kb| {
        q_mb.expect_tx_cta(kb, 2 * Q_WG_BYTES);
        let sq_top_lo = sq_base;
        let sq_top_hi = kb.add_u32_imm(sq_base, TILE_64X64_B);
        let sq_bot_lo = kb.add_u32_imm(sq_base, Q_WG_BYTES);
        let sq_bot_hi = kb.add_u32_imm(sq_base, Q_WG_BYTES + TILE_64X64_B);
        tmap_q
            .load_g2s(kb, sq_top_lo, &[c0, q_cta, h_q, batch], &q_mb)
            .expect("4D TMA Q_top_lo");
        tmap_q
            .load_g2s(kb, sq_top_hi, &[c64, q_cta, h_q, batch], &q_mb)
            .expect("4D TMA Q_top_hi");
        tmap_q
            .load_g2s(kb, sq_bot_lo, &[c0, q_cta64, h_q, batch], &q_mb)
            .expect("4D TMA Q_bot_lo");
        tmap_q
            .load_g2s(kb, sq_bot_hi, &[c64, q_cta64, h_q, batch], &q_mb)
            .expect("4D TMA Q_bot_hi");
    });
    q_mb.wait_parity(&mut kb, 0);

    let p_wg0 = kb.setp_eq_u32_imm(wg, 0);
    kb.if_else(
        p_wg0,
        |kb| {
            // --- WG0: 4D TMA Producer for 2-stage K/V ring ---
            kb.setmaxnreg_dec(40);

            let kv = kb.const_u32(0);
            let st = kb.const_u32(0);
            let par = kb.const_u32(1);
            kb.while_lt_u32_step(kv, kv_limit, 64, |kb, kv_cur| {
                let mboff = kb.shl_b32_imm(st, 3);
                let fmb_cur = Mbarrier::from_addr(kb.add_u32(fmb_base, mboff));
                let emb_cur = Mbarrier::from_addr(kb.add_u32(emb_base, mboff));
                emb_cur.wait_parity_reg(kb, par);
                kb.if_then(p_t0, |kb| {
                    let st_off = kb.shl_b32_imm(st, 15); // stage * 32768
                    let sk_lo = kb.add_u32(skv_base, st_off);
                    let sk_hi = kb.add_u32_imm(sk_lo, TILE_64X64_B);
                    let sv_lo = kb.add_u32_imm(sk_lo, 2 * TILE_64X64_B);
                    let sv_hi = kb.add_u32_imm(sk_lo, 3 * TILE_64X64_B);
                    fmb_cur.expect_tx_cta(kb, KV_STAGE_BYTES);
                    tmap_k
                        .load_g2s(kb, sk_lo, &[c0, kv_cur, h_kv, batch], &fmb_cur)
                        .expect("4D TMA K_lo");
                    tmap_k
                        .load_g2s(kb, sk_hi, &[c64, kv_cur, h_kv, batch], &fmb_cur)
                        .expect("4D TMA K_hi");
                    tmap_v
                        .load_g2s(kb, sv_lo, &[c0, kv_cur, h_kv, batch], &fmb_cur)
                        .expect("4D TMA V_lo");
                    tmap_v
                        .load_g2s(kb, sv_hi, &[c64, kv_cur, h_kv, batch], &fmb_cur)
                        .expect("4D TMA V_hi");
                });
                advance_ring_stage(kb, st, par, N_STAGES);
            });
        },
        |kb| {
            // --- WG1 & WG2: WGMMA Online-Softmax Consumers ---
            let p_wg1 = kb.setp_eq_u32_imm(wg, 1);
            let emit_fa_consumer =
                |kb: &mut KernelBuilder,
                 is_bot: bool,
                 o_left: &verikernel_dsl::SmemRegion,
                 o_right: &verikernel_dsl::SmemRegion| {
                    kb.setmaxnreg_inc(168);

                    let sq_lo = if is_bot {
                        kb.add_u32_imm(sq_base, Q_WG_BYTES)
                    } else {
                        sq_base
                    };
                    let sq_hi = kb.add_u32_imm(sq_lo, TILE_64X64_B);
                    let dq_lo0 = kb.gmma_smem_desc(sq_lo, SwizzleLayout::Xor128B);
                    let dq_hi0 = kb.gmma_smem_desc(sq_hi, SwizzleLayout::Xor128B);

                    let q_base_wg = if is_bot { q_cta64 } else { q_cta };
                    let q_g = kb.add_u32(q_base_wg, gid);
                    let q_row0 = kb.mad_lo_u32_imm(wgw, 16, q_g);
                    let q_row1 = kb.add_u32_imm(q_row0, 8);

                    // Online-softmax state for 2 thread rows (`r0`, `r1`).
                    let m0 = kb.const_f32(NEG_INIT);
                    let l0 = kb.const_f32(0.0);
                    let m1 = kb.const_f32(NEG_INIT);
                    let l1 = kb.const_f32(0.0);

                    // Output accumulators `O_lo[32]` (cols 0..64) and `O_hi[32]` (cols 64..128).
                    let mut o_lo: Vec<RegF32> = (0..32).map(|_| kb.const_f32(0.0)).collect();
                    let mut o_hi: Vec<RegF32> = (0..32).map(|_| kb.const_f32(0.0)).collect();

                    let kv = kb.const_u32(0);
                    let st = kb.const_u32(0);
                    let par = kb.const_u32(0);
                    kb.while_lt_u32_step(kv, kv_limit, 64, |kb, kv_cur| {
                        let mboff = kb.shl_b32_imm(st, 3);
                        let fmb_cur = Mbarrier::from_addr(kb.add_u32(fmb_base, mboff));
                        let emb_cur = Mbarrier::from_addr(kb.add_u32(emb_base, mboff));
                        fmb_cur.wait_parity_reg(kb, par);

                        let st_off = kb.shl_b32_imm(st, 15);
                        let sk_lo = kb.add_u32(skv_base, st_off);
                        let sk_hi = kb.add_u32_imm(sk_lo, TILE_64X64_B);
                        let sv_lo = kb.add_u32_imm(sk_lo, 2 * TILE_64X64_B);
                        let sv_hi = kb.add_u32_imm(sk_lo, 3 * TILE_64X64_B);

                        // 1. QK^T via SS `wgmma.m64n64k16` (`D = 128` -> 4 steps on lo + 4 steps on hi).
                        let dk_lo0 = kb.gmma_smem_desc(sk_lo, SwizzleLayout::Xor128B);
                        let dk_hi0 = kb.gmma_smem_desc(sk_hi, SwizzleLayout::Xor128B);
                        let mut s_regs: Vec<RegF32> = (0..32).map(|_| kb.const_f32(0.0)).collect();
                        kb.wgmma_fence();
                        for sub in 0..4u32 {
                            let (dq, dk) = if sub == 0 {
                                (dq_lo0, dk_lo0)
                            } else {
                                (
                                    kb.gmma_desc_add_byte_offset(dq_lo0, sub * 32),
                                    kb.gmma_desc_add_byte_offset(dk_lo0, sub * 32),
                                )
                            };
                            kb.wgmma_ss_bf16_f32(&s_regs, dq, dk, sub > 0)
                                .expect("QK^T lo wgmma");
                        }
                        for sub in 0..4u32 {
                            let (dq, dk) = if sub == 0 {
                                (dq_hi0, dk_hi0)
                            } else {
                                (
                                    kb.gmma_desc_add_byte_offset(dq_hi0, sub * 32),
                                    kb.gmma_desc_add_byte_offset(dk_hi0, sub * 32),
                                )
                            };
                            kb.wgmma_ss_bf16_f32(&s_regs, dq, dk, true)
                                .expect("QK^T hi wgmma");
                        }
                        kb.wgmma_commit_group();
                        kb.wgmma_wait_group(0);

                        // 2. Scale by 1/sqrt(128) and apply causal `-Inf` mask (`k_col > q_row`).
                        for s in &mut s_regs {
                            *s = kb.mul_f32_imm(*s, SCALE_F32);
                        }
                        let k_base_lane = kb.add_u32(kv_cur, col_pair);
                        for nb in 0..8usize {
                            let kc0 = if nb == 0 {
                                k_base_lane
                            } else {
                                kb.add_u32_imm(k_base_lane, (nb as u32) * 8)
                            };
                            let kc1 = kb.add_u32_imm(kc0, 1);
                            let p_r0_0 = kb.setp_gt_u32(kc0, q_row0);
                            let p_r0_1 = kb.setp_gt_u32(kc1, q_row0);
                            let p_r1_0 = kb.setp_gt_u32(kc0, q_row1);
                            let p_r1_1 = kb.setp_gt_u32(kc1, q_row1);
                            s_regs[nb * 4] =
                                kb.selp_f32_imm(CAUSAL_MASK_NEG, s_regs[nb * 4], p_r0_0);
                            s_regs[nb * 4 + 1] =
                                kb.selp_f32_imm(CAUSAL_MASK_NEG, s_regs[nb * 4 + 1], p_r0_1);
                            s_regs[nb * 4 + 2] =
                                kb.selp_f32_imm(CAUSAL_MASK_NEG, s_regs[nb * 4 + 2], p_r1_0);
                            s_regs[nb * 4 + 3] =
                                kb.selp_f32_imm(CAUSAL_MASK_NEG, s_regs[nb * 4 + 3], p_r1_1);
                        }

                        // 3. Row r0 online softmax update (`nb*4`, `nb*4+1` for `nb = 0..8`).
                        let mut tmax0 = kb.max_f32(s_regs[0], s_regs[1]);
                        for nb in 1..8usize {
                            let pm = kb.max_f32(s_regs[nb * 4], s_regs[nb * 4 + 1]);
                            tmax0 = kb.max_f32(tmax0, pm);
                        }
                        let peer = kb.shfl_bfly_f32(tmax0, 2);
                        tmax0 = kb.max_f32(tmax0, peer);
                        let peer = kb.shfl_bfly_f32(tmax0, 1);
                        tmax0 = kb.max_f32(tmax0, peer);
                        let m0_new = kb.max_f32(m0, tmax0);
                        let d_m0 = kb.sub_f32(m0, m0_new);
                        let d_m0_l2 = kb.mul_f32_imm(d_m0, LOG2_E);
                        let alpha0 = kb.ex2_approx_ftz_f32(d_m0_l2);

                        let mut p0_regs = Vec::with_capacity(16);
                        for nb in 0..8usize {
                            for off in 0..2usize {
                                let diff = kb.sub_f32(s_regs[nb * 4 + off], m0_new);
                                let scaled = kb.mul_f32_imm(diff, LOG2_E);
                                p0_regs.push(kb.ex2_approx_ftz_f32(scaled));
                            }
                        }
                        let mut psum0 = kb.add_f32(p0_regs[0], p0_regs[1]);
                        for i in (2..16).step_by(2) {
                            let ps = kb.add_f32(p0_regs[i], p0_regs[i + 1]);
                            psum0 = kb.add_f32(psum0, ps);
                        }
                        let peer = kb.shfl_bfly_f32(psum0, 2);
                        psum0 = kb.add_f32(psum0, peer);
                        let peer = kb.shfl_bfly_f32(psum0, 1);
                        psum0 = kb.add_f32(psum0, peer);
                        kb.fma_f32_into(l0, l0, alpha0, psum0);
                        for nb in 0..8usize {
                            kb.mul_f32_into(o_lo[nb * 4], o_lo[nb * 4], alpha0);
                            kb.mul_f32_into(o_lo[nb * 4 + 1], o_lo[nb * 4 + 1], alpha0);
                            kb.mul_f32_into(o_hi[nb * 4], o_hi[nb * 4], alpha0);
                            kb.mul_f32_into(o_hi[nb * 4 + 1], o_hi[nb * 4 + 1], alpha0);
                        }

                        // 4. Row r1 online softmax update (`nb*4+2`, `nb*4+3` for `nb = 0..8`).
                        let mut tmax1 = kb.max_f32(s_regs[2], s_regs[3]);
                        for nb in 1..8usize {
                            let pm = kb.max_f32(s_regs[nb * 4 + 2], s_regs[nb * 4 + 3]);
                            tmax1 = kb.max_f32(tmax1, pm);
                        }
                        let peer = kb.shfl_bfly_f32(tmax1, 2);
                        tmax1 = kb.max_f32(tmax1, peer);
                        let peer = kb.shfl_bfly_f32(tmax1, 1);
                        tmax1 = kb.max_f32(tmax1, peer);
                        let m1_new = kb.max_f32(m1, tmax1);
                        let d_m1 = kb.sub_f32(m1, m1_new);
                        let d_m1_l2 = kb.mul_f32_imm(d_m1, LOG2_E);
                        let alpha1 = kb.ex2_approx_ftz_f32(d_m1_l2);

                        let mut p1_regs = Vec::with_capacity(16);
                        for nb in 0..8usize {
                            for off in 2..4usize {
                                let diff = kb.sub_f32(s_regs[nb * 4 + off], m1_new);
                                let scaled = kb.mul_f32_imm(diff, LOG2_E);
                                p1_regs.push(kb.ex2_approx_ftz_f32(scaled));
                            }
                        }
                        let mut psum1 = kb.add_f32(p1_regs[0], p1_regs[1]);
                        for i in (2..16).step_by(2) {
                            let ps = kb.add_f32(p1_regs[i], p1_regs[i + 1]);
                            psum1 = kb.add_f32(psum1, ps);
                        }
                        let peer = kb.shfl_bfly_f32(psum1, 2);
                        psum1 = kb.add_f32(psum1, peer);
                        let peer = kb.shfl_bfly_f32(psum1, 1);
                        psum1 = kb.add_f32(psum1, peer);
                        kb.fma_f32_into(l1, l1, alpha1, psum1);
                        for nb in 0..8usize {
                            kb.mul_f32_into(o_lo[nb * 4 + 2], o_lo[nb * 4 + 2], alpha1);
                            kb.mul_f32_into(o_lo[nb * 4 + 3], o_lo[nb * 4 + 3], alpha1);
                            kb.mul_f32_into(o_hi[nb * 4 + 2], o_hi[nb * 4 + 2], alpha1);
                            kb.mul_f32_into(o_hi[nb * 4 + 3], o_hi[nb * 4 + 3], alpha1);
                        }

                        // 5. Pack P into 4 RS-wgmma A-quads (`k_sub = 0, 16, 32, 48`) and issue PV `wgmma`.
                        let dv_lo0 = kb.gmma_smem_desc(sv_lo, SwizzleLayout::Xor128B);
                        let dv_hi0 = kb.gmma_smem_desc(sv_hi, SwizzleLayout::Xor128B);
                        let mut p_quads: [[Reg32; 4]; 4] = [[c0; 4]; 4];
                        for (sub, quad) in p_quads.iter_mut().enumerate() {
                            let base = sub * 4;
                            let a0 = kb.cvt_rn_bf16x2_f32(p0_regs[base + 1], p0_regs[base]);
                            let a1 = kb.cvt_rn_bf16x2_f32(p1_regs[base + 1], p1_regs[base]);
                            let a2 = kb.cvt_rn_bf16x2_f32(p0_regs[base + 3], p0_regs[base + 2]);
                            let a3 = kb.cvt_rn_bf16x2_f32(p1_regs[base + 3], p1_regs[base + 2]);
                            *quad = [a0, a1, a2, a3];
                        }
                        kb.wgmma_fence();
                        for (sub, &quad) in p_quads.iter().enumerate() {
                            let row_bytes_off = (sub as u32) * 16 * 128; // +2048 B per 16 rows
                            let (dv_lo, dv_hi) = if sub == 0 {
                                (dv_lo0, dv_hi0)
                            } else {
                                (
                                    kb.gmma_desc_add_byte_offset(dv_lo0, row_bytes_off),
                                    kb.gmma_desc_add_byte_offset(dv_hi0, row_bytes_off),
                                )
                            };
                            kb.wgmma_rs_bf16_f32_trans_b(&o_lo, quad, dv_lo, true)
                                .expect("PV lo RS wgmma");
                            kb.wgmma_rs_bf16_f32_trans_b(&o_hi, quad, dv_hi, true)
                                .expect("PV hi RS wgmma");
                        }
                        kb.wgmma_commit_group();
                        kb.wgmma_wait_group(0);
                        emb_cur.arrive_cta(kb);

                        // Commit running maxes and advance ring stage/parity.
                        kb.assign_f32(m0, m0_new);
                        kb.assign_f32(m1, m1_new);
                        advance_ring_stage(kb, st, par, N_STAGES);
                    });

                    // Post-loop normalization: O_norm = O * rcp(l), written via stmatrix -> TMA S2G.
                    let inv_l0 = kb.rcp_approx_ftz_f32(l0);
                    let inv_l1 = kb.rcp_approx_ftz_f32(l1);
                    for nb in 0..8usize {
                        o_lo[nb * 4] = kb.mul_f32(o_lo[nb * 4], inv_l0);
                        o_lo[nb * 4 + 1] = kb.mul_f32(o_lo[nb * 4 + 1], inv_l0);
                        o_lo[nb * 4 + 2] = kb.mul_f32(o_lo[nb * 4 + 2], inv_l1);
                        o_lo[nb * 4 + 3] = kb.mul_f32(o_lo[nb * 4 + 3], inv_l1);
                        o_hi[nb * 4] = kb.mul_f32(o_hi[nb * 4], inv_l0);
                        o_hi[nb * 4 + 1] = kb.mul_f32(o_hi[nb * 4 + 1], inv_l0);
                        o_hi[nb * 4 + 2] = kb.mul_f32(o_hi[nb * 4 + 2], inv_l1);
                        o_hi[nb * 4 + 3] = kb.mul_f32(o_hi[nb * 4 + 3], inv_l1);
                    }
                    emit_stmatrix_epilogue_64x64(kb, &o_lo, o_left, wgw, lane);
                    emit_stmatrix_epilogue_64x64(kb, &o_hi, o_right, wgw, lane);
                };
            kb.if_else(
                p_wg1,
                |kb| emit_fa_consumer(kb, false, &s_o0, &s_o1),
                |kb| emit_fa_consumer(kb, true, &s_o2, &s_o3),
            );
        },
    );

    // Epilogue 4D TMA S2G stores for O[b, h_q, q_cta..+128, 0..128].
    kb.bar_sync();
    kb.fence_proxy_async_shared_cta();
    kb.if_then(p_t0, |kb| {
        let so0 = kb.smem_base(&s_o0);
        let so1 = kb.smem_base(&s_o1);
        let so2 = kb.smem_base(&s_o2);
        let so3 = kb.smem_base(&s_o3);
        tmap_o
            .store_s2g(kb, &[c0, q_cta, h_q, batch], so0)
            .expect("4D TMA S2G O0");
        tmap_o
            .store_s2g(kb, &[c64, q_cta, h_q, batch], so1)
            .expect("4D TMA S2G O1");
        tmap_o
            .store_s2g(kb, &[c0, q_cta64, h_q, batch], so2)
            .expect("4D TMA S2G O2");
        tmap_o
            .store_s2g(kb, &[c64, q_cta64, h_q, batch], so3)
            .expect("4D TMA S2G O3");
        kb.cp_async_bulk_commit_group();
        kb.cp_async_bulk_wait_group(0);
    });

    let (ptx, static_smem_bytes) = kb.finish();

    let spec = flash_attention_gqa_spec("flash_attention_gqa_wgmma");

    let mut tensor_maps = BTreeMap::new();
    tensor_maps.insert(
        "tmap_q".into(),
        tmap_binding("q", vec![64, 64, 1, 1], TensorMapSwizzle::B128),
    );
    tensor_maps.insert(
        "tmap_k".into(),
        tmap_binding("k", vec![64, 64, 1, 1], TensorMapSwizzle::B128),
    );
    tensor_maps.insert(
        "tmap_v".into(),
        tmap_binding("v", vec![64, 64, 1, 1], TensorMapSwizzle::B128),
    );
    tensor_maps.insert(
        "tmap_o".into(),
        tmap_binding("out", vec![64, 64, 1, 1], TensorMapSwizzle::B128),
    );

    let launch = LaunchBinding {
        entry: "k_flash_attention_gqa_wgmma".to_string(),
        target_sm: "sm_90a".to_string(),
        cuda_minor_version: 0,
        block: [384, 1, 1],
        grid: ["cdiv(S, 128)".into(), "H_q".into(), "B".into()],
        static_smem_bytes,
        dynamic_smem_bytes,
        max_smem_limit: 232_448,
        cluster_ctas: 1,
        non_portable_cluster_optin: false,
        pdl: false,
        pdl_dependent: Vec::new(),
        arg_map: vec![
            "tmap_q".into(),
            "tmap_k".into(),
            "tmap_v".into(),
            "tmap_o".into(),
            "seq_len".into(),
        ],
        tensor_maps,
        multi_gpu: None,
    };

    SotaKernelArtifact {
        name: "flash_attention_gqa_wgmma",
        target_sm: "sm_90a",
        ptx,
        spec,
        launch,
    }
}
