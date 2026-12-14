#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]

use super::{
    SotaKernelArtifact, advance_ring_stage, buf_param, buf_param_mag_tol, dim_range,
    emit_gated_delta_rule_step, emit_stmatrix_epilogue_64x64, flash_attention_gqa_spec,
    init_ring_mbarriers, scalar_dim, tmap_binding,
};
use std::collections::BTreeMap;
use verikernel::spec::{
    BlockQuantFormat, BufferAccess, LaunchBinding, NumericsMode, NumericsPolicy, OpSpec,
    PointwiseOp, SpecDType, TensorMapSwizzle, TensorNode,
};
use verikernel_dsl::{ExternSmemArena, KernelBuilder, Mbarrier, MmaAcc, Reg32, RegF32, SmemAlign};

const SM120_MAX_SMEM_BYTES: u32 = 101_376;

/// Emits all 5 Blackwell (`sm_120a`) flagship compute kernels in deterministic order.
pub fn all_sm120a_kernels() -> Vec<SotaKernelArtifact> {
    vec![
        emit_tiled_gemm_bf16_mma(),
        emit_tiled_gemm_nvfp4_mma(),
        emit_flash_attention_gqa_mma(),
        emit_gated_delta_rule_step("sm_120a"),
        emit_grouped_moe_gemm_bf16_mma(),
    ]
}

/// Emits a 3-warpgroup (`384`-thread) Blackwell `sm_120a` `256x128x64` BF16 TMA + `ldmatrix.x4` +
/// `mma.m16n8k16` GEMM over a 2-stage `.align 1024` dynamic `Xor128B` `mbarrier` ring (`98,304` B),
/// reusing the `64 KB` `slice_a` slab for an `8 x 64x64` `stmatrix` + `TmaStore` epilogue.
fn emit_tiled_gemm_bf16_mma() -> SotaKernelArtifact {
    const N_STAGES: u32 = 2;
    const BK: u32 = 64;
    const STAGE_A_HALF_BYTES: u32 = 16_384; // 128 rows x 64 bf16 = 16,384 B (Xor128B)
    const STAGE_A_BYTES: u32 = 2 * STAGE_A_HALF_BYTES; // 256 rows x 64 bf16 = 32,768 B
    const STAGE_B_BYTES: u32 = 16_384; // 128 rows x 64 bf16 = 16,384 B
    const STAGE_TX_BYTES: u32 = STAGE_A_BYTES + STAGE_B_BYTES; // 49,152 B

    let mut kb = KernelBuilder::new("k_tiled_gemm_bf16_mma");
    let mut dyn_arena = ExternSmemArena::declare_aligned(&mut kb, "smem_ab", SmemAlign::B1024);
    let slice_a = dyn_arena.alloc(N_STAGES * STAGE_A_BYTES, SmemAlign::B1024); // 65,536 B
    let slice_b = dyn_arena.alloc(N_STAGES * STAGE_B_BYTES, SmemAlign::B1024); // 32,768 B
    let dynamic_smem_bytes = dyn_arena.total_bytes(); // 98,304 B

    let tmap_a = kb.param_tensor_map("tmap_a");
    let tmap_b = kb.param_tensor_map("tmap_b");
    let tmap_c = kb.param_tensor_map("tmap_c");
    let k_dim = kb.param_u32("k_dim");

    let full_mb_reg = kb.declare_shared("full_mb", SmemAlign::B16, "b64", 8, N_STAGES);
    let empty_mb_reg = kb.declare_shared("empty_mb", SmemAlign::B16, "b64", 8, N_STAGES);

    let tid = kb.tid_x();
    let lane = kb.laneid();
    let wid = kb.shr_u32_imm(tid, 5);
    let wg = kb.shr_u32_imm(tid, 7);
    let wgw = kb.and_b32_imm(wid, 3);
    let cta_x = kb.ctaid_x();
    let cta_y = kb.ctaid_y();
    let cta_n = kb.shl_b32_imm(cta_x, 7); // ctaid.x * 128
    let cta_m = kb.shl_b32_imm(cta_y, 8); // ctaid.y * 256
    let cta_m128 = kb.add_u32_imm(cta_m, 128);

    let fmb_base = kb.smem_base(&full_mb_reg);
    let emb_base = kb.smem_base(&empty_mb_reg);
    let sa_base = slice_a.addr(&mut kb);
    let sb_base = slice_b.addr(&mut kb);
    let p_t0 = kb.setp_eq_u32_imm(tid, 0);

    kb.if_then(p_t0, |kb| {
        init_ring_mbarriers(kb, fmb_base, emb_base, N_STAGES, 256);
        kb.fence_mbarrier_init_release_cluster();
    });
    kb.bar_sync();

    // Consumer warp coordinates (always derived from non-negative `wgw = wid & 3` and `wg >> 1`,
    // which maps `WG1 -> 0` and `WG2 -> 1` with global domain `[0, 1]` for all CTA threads).
    let wg_idx = kb.shr_u32_imm(wg, 1);
    let wg_half = kb.shr_u32_imm(wgw, 1);
    let warp_n = kb.and_b32_imm(wgw, 1);
    let warp_m = kb.mad_lo_u32_imm(wg_idx, 2, wg_half);

    // Initialize 32 `m16n8` accumulators (4 M-tiles x 8 N-tiles = 64x64 per warp) before branch
    // split so they remain live across the post-loop CTA `bar.sync` into the arena-reuse epilogue.
    let mut acc: Vec<MmaAcc> = (0..32).map(|_| MmaAcc::zero(&mut kb)).collect();

    let p_wg0 = kb.setp_eq_u32_imm(wg, 0);
    kb.if_else(
        p_wg0,
        |kb| {
            // --- WG0: 2-Stage TMA Producer ---
            let k = kb.const_u32(0);
            let st = kb.const_u32(0);
            let par = kb.const_u32(1);
            kb.while_lt_u32_step(k, k_dim, BK, |kb, k_cur| {
                let mboff = kb.shl_b32_imm(st, 3);
                let fmb_cur = Mbarrier::from_addr(kb.add_u32(fmb_base, mboff));
                let emb_cur = Mbarrier::from_addr(kb.add_u32(emb_base, mboff));
                emb_cur.wait_parity_reg(kb, par);
                kb.if_then(p_t0, |kb| {
                    let st_a_off = kb.shl_b32_imm(st, 15); // stage * 32,768
                    let st_b_off = kb.shl_b32_imm(st, 14); // stage * 16,384
                    let sa_top = kb.add_u32(sa_base, st_a_off);
                    let sa_bot = kb.add_u32_imm(sa_top, STAGE_A_HALF_BYTES);
                    let sb_cur = kb.add_u32(sb_base, st_b_off);
                    fmb_cur.expect_tx_cta(kb, STAGE_TX_BYTES);
                    tmap_a
                        .load_g2s(kb, sa_top, &[k_cur, cta_m], &fmb_cur)
                        .expect("2D TMA A_top");
                    tmap_a
                        .load_g2s(kb, sa_bot, &[k_cur, cta_m128], &fmb_cur)
                        .expect("2D TMA A_bot");
                    tmap_b
                        .load_g2s(kb, sb_cur, &[k_cur, cta_n], &fmb_cur)
                        .expect("2D TMA B");
                });
                advance_ring_stage(kb, st, par, N_STAGES);
            });
        },
        |kb| {
            // --- WG1 & WG2: 8-Warp Tensor-Core MMA Consumers (each owns 64x64) ---
            let lane_low16 = kb.and_b32_imm(lane, 15);
            let lane_low8 = kb.and_b32_imm(lane, 7);
            let b4 = kb.shr_u32_imm(lane, 4);
            let lane_shr3 = kb.shr_u32_imm(lane, 3);
            let b3 = kb.and_b32_imm(lane_shr3, 1);
            let col_b4_16 = kb.shl_b32_imm(b4, 4);
            let col_b3_16 = kb.shl_b32_imm(b3, 4);
            let lane_r2 = kb.mad_lo_u32_imm(b4, 8, lane_low8);

            // Warp-local A/B SMEM base offsets & Xor128B swizzle masks (row pitch = 128 B).
            let a_row0 = kb.mad_lo_u32_imm(warp_m, 64, lane_low16);
            let a_row0_off = kb.mul_lo_u32_imm(a_row0, 128);
            let a_lane_off = kb.add_u32(a_row0_off, col_b4_16);
            let a_swz_bits = kb.and_b32_imm(lane_low16, 7);
            let a_swz = kb.shl_b32_imm(a_swz_bits, 4);

            let b_row0 = kb.mad_lo_u32_imm(warp_n, 64, lane_r2);
            let b_row0_off = kb.mul_lo_u32_imm(b_row0, 128);
            let b_lane_off = kb.add_u32(b_row0_off, col_b3_16);
            let b_swz_bits = kb.and_b32_imm(lane_low8, 7);
            let b_swz = kb.shl_b32_imm(b_swz_bits, 4);

            let k = kb.const_u32(0);
            let st = kb.const_u32(0);
            let par = kb.const_u32(0);
            kb.while_lt_u32_step(k, k_dim, BK, |kb, _k_cur| {
                let mboff = kb.shl_b32_imm(st, 3);
                let fmb_cur = Mbarrier::from_addr(kb.add_u32(fmb_base, mboff));
                let emb_cur = Mbarrier::from_addr(kb.add_u32(emb_base, mboff));
                fmb_cur.wait_parity_reg(kb, par);

                let st_a_off = kb.shl_b32_imm(st, 15);
                let st_b_off = kb.shl_b32_imm(st, 14);
                let sa_cur = kb.add_u32(sa_base, st_a_off);
                let sb_cur = kb.add_u32(sb_base, st_b_off);
                let sa_lane_base = kb.add_u32(sa_cur, a_lane_off);
                let sb_lane_base = kb.add_u32(sb_cur, b_lane_off);

                for sub in 0..4u32 {
                    let sub_off = sub * 32;
                    let mut afs = [[a_swz; 4]; 4];
                    for (mi, dst_af) in afs.iter_mut().enumerate() {
                        let delta = (mi as u32) * 2048 + sub_off;
                        let a_unswz = if delta == 0 {
                            sa_lane_base
                        } else {
                            kb.add_u32_imm(sa_lane_base, delta)
                        };
                        let a_addr = kb.xor_b32(a_unswz, a_swz);
                        *dst_af = kb.ldmatrix_x4_b16(a_addr);
                    }

                    // Double-buffered B fragment preload across 4 N-pairs (64 N-cols).
                    let b_unswz0 = if sub_off == 0 {
                        sb_lane_base
                    } else {
                        kb.add_u32_imm(sb_lane_base, sub_off)
                    };
                    let b_addr0 = kb.xor_b32(b_unswz0, b_swz);
                    let mut bf_cur = kb.ldmatrix_x4_b16(b_addr0);
                    for npair in 0..4usize {
                        let bf_next = if npair + 1 < 4 {
                            let delta = ((npair + 1) as u32) * 2048 + sub_off;
                            let b_unswz = kb.add_u32_imm(sb_lane_base, delta);
                            let b_addr = kb.xor_b32(b_unswz, b_swz);
                            Some(kb.ldmatrix_x4_b16(b_addr))
                        } else {
                            None
                        };
                        let nb0 = npair * 2;
                        let nb1 = nb0 + 1;
                        for (mi, &af) in afs.iter().enumerate() {
                            acc[mi * 8 + nb0].mma_bf16(kb, af, [bf_cur[0], bf_cur[1]]);
                            acc[mi * 8 + nb1].mma_bf16(kb, af, [bf_cur[2], bf_cur[3]]);
                        }
                        if let Some(bn) = bf_next {
                            bf_cur = bn;
                        }
                    }
                }

                emb_cur.arrive_cta(kb);

                advance_ring_stage(kb, st, par, N_STAGES);
            });
        },
    );

    // CTA barrier clears K-loop SMEM writes before reusing `slice_a` (64 KB) for 8 x 64x64 epilogue.
    kb.bar_sync();

    let p_not_wg0 = kb.setp_ne_u32_imm(wg, 0);
    kb.if_then(p_not_wg0, |kb| {
        let q_idx = kb.mad_lo_u32_imm(wg_idx, 4, wgw);
        let lr8 = kb.and_b32_imm(lane, 7);
        let lm = kb.shr_u32_imm(lane, 3);
        let lmr = kb.and_b32_imm(lm, 1);
        let lmc = kb.shr_u32_imm(lm, 1);
        let riw = kb.mad_lo_u32_imm(lmr, 8, lr8);
        let cbyte = kb.mul_lo_u32_imm(lmc, 16);
        let q_row0 = kb.mad_lo_u32_imm(q_idx, 64, riw);

        // Use full flat row `flat_row = q_idx * 64 + mi * 16 + riw` (`0..511`, row pitch = 128 B)
        // for `Xor128B` swizzle so `byte_offset - 128 * flat_row in [0, 128)` enables exact
        // bijective swizzle elision in `SharedWriteDisjoint` SMT discharge.
        for mi in 0..4usize {
            let flat_row = if mi == 0 {
                q_row0
            } else {
                kb.add_u32_imm(q_row0, (mi as u32) * 16)
            };
            let rbyte = kb.mul_lo_u32_imm(flat_row, 128);
            let lane_off = kb.add_u32(rbyte, cbyte);
            let st_base = kb.add_u32(sa_base, lane_off);
            let swzb = kb.and_b32_imm(flat_row, 7);
            let swz = kb.shl_b32_imm(swzb, 4);
            for strip in 0..4usize {
                let r0 = acc[mi * 8 + strip * 2].regs();
                let r1 = acc[mi * 8 + strip * 2 + 1].regs();
                let pk0 = kb.cvt_rn_bf16x2_f32(r0[1], r0[0]);
                let pk1 = kb.cvt_rn_bf16x2_f32(r0[3], r0[2]);
                let pk2 = kb.cvt_rn_bf16x2_f32(r1[1], r1[0]);
                let pk3 = kb.cvt_rn_bf16x2_f32(r1[3], r1[2]);
                let unswz = if strip == 0 {
                    st_base
                } else {
                    kb.add_u32_imm(st_base, (strip as u32) * 32)
                };
                let addr = kb.xor_b32(unswz, swz);
                kb.stmatrix_x4_b16(addr, [pk0, pk1, pk2, pk3], false);
            }
        }
    });

    kb.bar_sync();
    kb.fence_proxy_async_shared_cta();
    kb.if_then(p_t0, |kb| {
        let cta_n64 = kb.add_u32_imm(cta_n, 64);
        for mr in 0..4u32 {
            let m_coord = if mr == 0 {
                cta_m
            } else {
                kb.add_u32_imm(cta_m, mr * 64)
            };
            let off_l = (mr * 2) * 8192;
            let off_r = (mr * 2 + 1) * 8192;
            let src_l = if off_l == 0 {
                sa_base
            } else {
                kb.add_u32_imm(sa_base, off_l)
            };
            let src_r = kb.add_u32_imm(sa_base, off_r);
            tmap_c
                .store_s2g(kb, &[cta_n, m_coord], src_l)
                .expect("TMA S2G C left");
            tmap_c
                .store_s2g(kb, &[cta_n64, m_coord], src_r)
                .expect("TMA S2G C right");
        }
        kb.cp_async_bulk_commit_group();
        kb.cp_async_bulk_wait_group(0);
    });

    let (ptx, static_smem_bytes) = kb.finish();

    let mut dims = BTreeMap::new();
    dims.insert("M".to_string(), dim_range(256, 16_384, Some(256)));
    dims.insert("N".to_string(), dim_range(128, 16_384, Some(128)));
    dims.insert("K".to_string(), dim_range(64, 16_384, Some(64)));

    let mut tensor_maps = BTreeMap::new();
    tensor_maps.insert(
        "tmap_a".into(),
        tmap_binding("a", vec![64, 128], TensorMapSwizzle::B128),
    );
    tensor_maps.insert(
        "tmap_b".into(),
        tmap_binding("b", vec![64, 128], TensorMapSwizzle::B128),
    );
    tensor_maps.insert(
        "tmap_c".into(),
        tmap_binding("c", vec![64, 64], TensorMapSwizzle::B128),
    );

    let spec = OpSpec {
        op_name: "tiled_gemm_bf16_mma".to_string(),
        dims,
        params: vec![
            buf_param(
                "a",
                SpecDType::Bf16,
                &["M", "K"],
                BufferAccess::In,
                Some((-0.5, 0.5)),
                None,
            ),
            buf_param(
                "b",
                SpecDType::Bf16,
                &["N", "K"],
                BufferAccess::In,
                Some((-0.5, 0.5)),
                None,
            ),
            buf_param_mag_tol(
                "c",
                SpecDType::Bf16,
                &["M", "N"],
                BufferAccess::Out,
                1e-2,
                1.5e-2,
            ),
            scalar_dim("k_dim", "K"),
        ],
        numerics: NumericsPolicy {
            mode: NumericsMode::ExactAlgebraic,
            min_acc_dtype: SpecDType::F32,
            require_finite: true,
            tolerance: None,
        },
        math: vec![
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
        ],
    };

    let launch = LaunchBinding {
        entry: "k_tiled_gemm_bf16_mma".to_string(),
        target_sm: "sm_120a".to_string(),
        cuda_minor_version: 0,
        block: [384, 1, 1],
        grid: ["cdiv(N, 128)".into(), "cdiv(M, 256)".into(), "1".into()],
        static_smem_bytes,
        dynamic_smem_bytes,
        max_smem_limit: SM120_MAX_SMEM_BYTES,
        cluster_ctas: 1,
        non_portable_cluster_optin: false,
        pdl: false,
        pdl_dependent: Vec::new(),
        arg_map: vec![
            "tmap_a".into(),
            "tmap_b".into(),
            "tmap_c".into(),
            "k_dim".into(),
        ],
        tensor_maps,
        multi_gpu: None,
    };

    SotaKernelArtifact {
        name: "tiled_gemm_bf16_mma",
        target_sm: "sm_120a",
        ptx,
        spec,
        launch,
    }
}

/// Emits a 3-warpgroup (`384`-thread, `.maxnreg 168`) Blackwell `sm_120a` `256x128` NVFP4
/// block-scaled GEMM (`k += 128` bytes = `256` FP4 elements per outer step):
/// - `WG0` (`setmaxnreg.dec 40`): 2D TMA producer over double-buffered `Xor64B` `(A_h0, B_h0)` /
///   `(A_h1, B_h1)` (`[64, 128]` tiles on static `fmb0/emb0` & `fmb1/emb1`) and a 2-stage `Linear`
///   `[16, 128]` scale TMA ring (`sfmb[2]/semb[2]`, `61,440` B dynamic SMEM).
/// - `WG1 & WG2` (`setmaxnreg.inc 232`): 8-warp `ldmatrix.x4` (`Xor64B`) + `ld.shared.u32` scales +
///   `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64` (`64x64` per warp) with a
///   direct packed `cvt.rn.bf16x2.f32` + `st.global.b32` epilogue strictly inside the consumer arm.
fn emit_tiled_gemm_nvfp4_mma() -> SotaKernelArtifact {
    const BK_OUTER: u32 = 128; // 128 bytes = 256 FP4 elems per outer iteration (2 x 64B halves)
    const A_HALF_LOAD_B: u32 = 8_192; // 128 rows x 64 B (Xor64B)
    const A_HALF_B: u32 = 2 * A_HALF_LOAD_B; // 256 rows x 64 B = 16,384 B
    const B_HALF_B: u32 = 8_192; // 128 rows x 64 B = 8,192 B
    const AB_HALF_TX_B: u32 = A_HALF_B + B_HALF_B; // 24,576 B
    const SA_HALF_B: u32 = 2_048; // 128 rows x 16 B (Linear)
    const SA_STAGE_B: u32 = 2 * SA_HALF_B; // 256 rows x 16 B = 4,096 B
    const SB_STAGE_B: u32 = 2_048; // 128 rows x 16 B = 2,048 B
    const SC_TX_B: u32 = SA_STAGE_B + SB_STAGE_B; // 6,144 B
    const SC_STAGES: u32 = 2;

    let mut kb = KernelBuilder::new("k_tiled_gemm_nvfp4_mma");
    kb.maxnreg(168);

    let mut dyn_arena = ExternSmemArena::declare_aligned(&mut kb, "smem_nvfp4", SmemAlign::B1024);
    let s_ah0 = dyn_arena.alloc(A_HALF_B, SmemAlign::B1024); // 0..16,384
    let s_bh0 = dyn_arena.alloc(B_HALF_B, SmemAlign::B1024); // 16,384..24,576
    let s_ah1 = dyn_arena.alloc(A_HALF_B, SmemAlign::B1024); // 24,576..40,960
    let s_bh1 = dyn_arena.alloc(B_HALF_B, SmemAlign::B1024); // 40,960..49,152
    let s_sa = dyn_arena.alloc(SC_STAGES * SA_STAGE_B, SmemAlign::B1024); // 49,152..57,344
    let s_sb = dyn_arena.alloc(SC_STAGES * SB_STAGE_B, SmemAlign::B1024); // 57,344..61,440
    let dynamic_smem_bytes = dyn_arena.total_bytes(); // 61,440 B

    let tmap_a = kb.param_tensor_map("tmap_a");
    let tmap_b = kb.param_tensor_map("tmap_b");
    let tmap_sa = kb.param_tensor_map("tmap_sa");
    let tmap_sb = kb.param_tensor_map("tmap_sb");
    let c_ptr = kb.param_ptr("c");
    let ts_ptr = kb.param_ptr("tensor_scale");
    let n_dim = kb.param_u32("n_dim");
    let k_bytes = kb.param_u32("k_bytes");

    let fmb0 = Mbarrier::declare(&mut kb, "fmb0");
    let emb0 = Mbarrier::declare(&mut kb, "emb0");
    let fmb1 = Mbarrier::declare(&mut kb, "fmb1");
    let emb1 = Mbarrier::declare(&mut kb, "emb1");
    let sfmb_reg = kb.declare_shared("sfmb", SmemAlign::B16, "b64", 8, SC_STAGES);
    let semb_reg = kb.declare_shared("semb", SmemAlign::B16, "b64", 8, SC_STAGES);

    let tid = kb.tid_x();
    let lane = kb.laneid();
    let wid = kb.shr_u32_imm(tid, 5);
    let wg = kb.shr_u32_imm(tid, 7);
    let wgw = kb.and_b32_imm(wid, 3);
    let cta_x = kb.ctaid_x();
    let cta_y = kb.ctaid_y();
    let cta_n = kb.shl_b32_imm(cta_x, 7); // ctaid.x * 128
    let cta_m = kb.shl_b32_imm(cta_y, 8); // ctaid.y * 256
    let cta_m128 = kb.add_u32_imm(cta_m, 128);

    let sfmb_base = kb.smem_base(&sfmb_reg);
    let semb_base = kb.smem_base(&semb_reg);
    let ah0_base = s_ah0.addr(&mut kb);
    let bh0_base = s_bh0.addr(&mut kb);
    let ah1_base = s_ah1.addr(&mut kb);
    let bh1_base = s_bh1.addr(&mut kb);
    let sa_base = s_sa.addr(&mut kb);
    let sb_base = s_sb.addr(&mut kb);
    let p_t0 = kb.setp_eq_u32_imm(tid, 0);

    kb.if_then(p_t0, |kb| {
        fmb0.init_cta_nofence(kb, 1);
        emb0.init_cta_nofence(kb, 256);
        fmb1.init_cta_nofence(kb, 1);
        emb1.init_cta_nofence(kb, 256);
        init_ring_mbarriers(kb, sfmb_base, semb_base, SC_STAGES, 256);
        kb.fence_mbarrier_init_release_cluster();
    });
    kb.bar_sync();

    let p_wg0 = kb.setp_eq_u32_imm(wg, 0);
    kb.if_else(
        p_wg0,
        |kb| {
            // --- WG0: Low-Register TMA Producer ---
            kb.setmaxnreg_dec(40);
            let ah0_bot = kb.add_u32_imm(ah0_base, A_HALF_LOAD_B);
            let ah1_bot = kb.add_u32_imm(ah1_base, A_HALF_LOAD_B);

            let k = kb.const_u32(0);
            let par_ab = kb.const_u32(1);
            let st_sc = kb.const_u32(0);
            let par_sc = kb.const_u32(1);
            kb.while_lt_u32_step(k, k_bytes, BK_OUTER, |kb, k_cur| {
                // 1. Scale ring stage (sc_k = k_cur >> 3 is always a multiple of 16 bytes).
                let sc_mboff = kb.shl_b32_imm(st_sc, 3);
                let sfmb_cur = Mbarrier::from_addr(kb.add_u32(sfmb_base, sc_mboff));
                let semb_cur = Mbarrier::from_addr(kb.add_u32(semb_base, sc_mboff));
                semb_cur.wait_parity_reg(kb, par_sc);
                kb.if_then(p_t0, |kb| {
                    let sc_k = kb.shr_u32_imm(k_cur, 3);
                    let sa_off = kb.shl_b32_imm(st_sc, 12); // st_sc * 4096
                    let sb_off = kb.shl_b32_imm(st_sc, 11); // st_sc * 2048
                    let sa_top = kb.add_u32(sa_base, sa_off);
                    let sa_bot = kb.add_u32_imm(sa_top, SA_HALF_B);
                    let sb_cur = kb.add_u32(sb_base, sb_off);
                    sfmb_cur.expect_tx_cta(kb, SC_TX_B);
                    tmap_sa
                        .load_g2s(kb, sa_top, &[sc_k, cta_m], &sfmb_cur)
                        .expect("2D TMA SA_top");
                    tmap_sa
                        .load_g2s(kb, sa_bot, &[sc_k, cta_m128], &sfmb_cur)
                        .expect("2D TMA SA_bot");
                    tmap_sb
                        .load_g2s(kb, sb_cur, &[sc_k, cta_n], &sfmb_cur)
                        .expect("2D TMA SB");
                });

                // 2. Half-step 0: k_cur + 0 (64 bytes = 128 FP4 elems).
                emb0.wait_parity_reg(kb, par_ab);
                kb.if_then(p_t0, |kb| {
                    fmb0.expect_tx_cta(kb, AB_HALF_TX_B);
                    tmap_a
                        .load_g2s(kb, ah0_base, &[k_cur, cta_m], &fmb0)
                        .expect("2D TMA A_h0_top");
                    tmap_a
                        .load_g2s(kb, ah0_bot, &[k_cur, cta_m128], &fmb0)
                        .expect("2D TMA A_h0_bot");
                    tmap_b
                        .load_g2s(kb, bh0_base, &[k_cur, cta_n], &fmb0)
                        .expect("2D TMA B_h0");
                });

                // 3. Half-step 1: k_cur + 64 (64 bytes = 128 FP4 elems).
                emb1.wait_parity_reg(kb, par_ab);
                kb.if_then(p_t0, |kb| {
                    let k_h1 = kb.add_u32_imm(k_cur, 64);
                    fmb1.expect_tx_cta(kb, AB_HALF_TX_B);
                    tmap_a
                        .load_g2s(kb, ah1_base, &[k_h1, cta_m], &fmb1)
                        .expect("2D TMA A_h1_top");
                    tmap_a
                        .load_g2s(kb, ah1_bot, &[k_h1, cta_m128], &fmb1)
                        .expect("2D TMA A_h1_bot");
                    tmap_b
                        .load_g2s(kb, bh1_base, &[k_h1, cta_n], &fmb1)
                        .expect("2D TMA B_h1");
                });

                kb.xor_b32_imm_into(par_ab, par_ab, 1);
                advance_ring_stage(kb, st_sc, par_sc, SC_STAGES);
            });
        },
        |kb| {
            // --- WG1 & WG2: High-Register NVFP4 MMA Consumers + Direct Global Epilogue ---
            kb.setmaxnreg_inc(232);

            let wg_idx = kb.shr_u32_imm(wg, 1);
            let wg_half = kb.shr_u32_imm(wgw, 1);
            let warp_n = kb.and_b32_imm(wgw, 1);
            let warp_m = kb.mad_lo_u32_imm(wg_idx, 2, wg_half);

            let lane_low16 = kb.and_b32_imm(lane, 15);
            let lane_low8 = kb.and_b32_imm(lane, 7);
            let b4 = kb.shr_u32_imm(lane, 4);
            let lane_shr3 = kb.shr_u32_imm(lane, 3);
            let b3 = kb.and_b32_imm(lane_shr3, 1);
            let col_b4_16 = kb.shl_b32_imm(b4, 4);
            let col_b3_16 = kb.shl_b32_imm(b3, 4);
            let lane_r2 = kb.mad_lo_u32_imm(b4, 8, lane_low8);

            // Xor64B swizzle on 64-byte row pitch: `((row >> 1) & 3) << 4`.
            let a_row0 = kb.mad_lo_u32_imm(warp_m, 64, lane_low16);
            let a_row0_off = kb.mul_lo_u32_imm(a_row0, 64);
            let a_lane_off = kb.add_u32(a_row0_off, col_b4_16);
            let a_swz_row = kb.shr_u32_imm(lane_low16, 1);
            let a_swz_bits = kb.and_b32_imm(a_swz_row, 3);
            let a_swz = kb.shl_b32_imm(a_swz_bits, 4);

            let b_row0 = kb.mad_lo_u32_imm(warp_n, 64, lane_r2);
            let b_row0_off = kb.mul_lo_u32_imm(b_row0, 64);
            let b_lane_off = kb.add_u32(b_row0_off, col_b3_16);
            let b_swz_row = kb.shr_u32_imm(lane_r2, 1);
            let b_swz_bits = kb.and_b32_imm(b_swz_row, 3);
            let b_swz = kb.shl_b32_imm(b_swz_bits, 4);

            // Precompute lane-constant A/B code pointers for half 0; half 1 is +24,576 B.
            let ah0_lane = kb.add_u32(ah0_base, a_lane_off);
            let bh0_lane = kb.add_u32(bh0_base, b_lane_off);

            // Precompute lane-constant linear scale SMEM offsets (16 B per row).
            let gid = kb.shr_u32_imm(lane, 2);
            let b0 = kb.and_b32_imm(lane, 1);
            let sfa_lane_dr = kb.mad_lo_u32_imm(b0, 8, gid);
            let sfa_row0 = kb.mad_lo_u32_imm(warp_m, 64, sfa_lane_dr);
            let sfa_lane_off = kb.shl_b32_imm(sfa_row0, 4); // * 16 B
            let sfb_row0 = kb.mad_lo_u32_imm(warp_n, 64, gid);
            let sfb_lane_off = kb.shl_b32_imm(sfb_row0, 4); // * 16 B

            // All 32 MmaAcc (128 %f regs) stay strictly inside the setmaxnreg.inc 232 consumer arm!
            let mut acc: Vec<MmaAcc> = (0..32).map(|_| MmaAcc::zero(kb)).collect();

            let k = kb.const_u32(0);
            let par_ab = kb.const_u32(0);
            let st_sc = kb.const_u32(0);
            let par_sc = kb.const_u32(0);
            kb.while_lt_u32_step(k, k_bytes, BK_OUTER, |kb, _k_cur| {
                let sc_mboff = kb.shl_b32_imm(st_sc, 3);
                let sfmb_cur = Mbarrier::from_addr(kb.add_u32(sfmb_base, sc_mboff));
                let semb_cur = Mbarrier::from_addr(kb.add_u32(semb_base, sc_mboff));

                sfmb_cur.wait_parity_reg(kb, par_sc);
                let sa_off = kb.shl_b32_imm(st_sc, 12);
                let sb_off = kb.shl_b32_imm(st_sc, 11);
                let sa_stage = kb.add_u32(sa_base, sa_off);
                let sb_stage = kb.add_u32(sb_base, sb_off);
                let sa_lane_base = kb.add_u32(sa_stage, sfa_lane_off);
                let sb_lane_base = kb.add_u32(sb_stage, sfb_lane_off);

                // Process 2 M-tiles per group to cap live fragment registers well below 168 (0 spills).
                let mut run_half =
                    |kb: &mut KernelBuilder, a_lane: Reg32, b_lane: Reg32, sc_half_off: u32| {
                        for sub in 0..2u32 {
                            let sub_off = sub * 32;
                            let sc_off = sc_half_off + sub * 4;
                            for mi_grp in 0..2usize {
                                let mi0 = mi_grp * 2;
                                let mut afs = [[a_swz; 4]; 2];
                                let mut sfas = [a_swz; 2];
                                for local_m in 0..2usize {
                                    let mi = mi0 + local_m;
                                    let delta = (mi as u32) * 1024 + sub_off;
                                    let a_unswz = if delta == 0 {
                                        a_lane
                                    } else {
                                        kb.add_u32_imm(a_lane, delta)
                                    };
                                    let a_addr = kb.xor_b32(a_unswz, a_swz);
                                    afs[local_m] = kb.ldmatrix_x4_b16(a_addr);
                                    let sfa_delta = (mi as u32) * 256 + sc_off;
                                    let sfa_ptr = if sfa_delta == 0 {
                                        sa_lane_base
                                    } else {
                                        kb.add_u32_imm(sa_lane_base, sfa_delta)
                                    };
                                    sfas[local_m] = kb.ld_shared_u32(sfa_ptr);
                                }
                                for npair in 0..4usize {
                                    let b_delta = (npair as u32) * 1024 + sub_off;
                                    let b_unswz = if b_delta == 0 {
                                        b_lane
                                    } else {
                                        kb.add_u32_imm(b_lane, b_delta)
                                    };
                                    let b_addr = kb.xor_b32(b_unswz, b_swz);
                                    let bf = kb.ldmatrix_x4_b16(b_addr);
                                    let nb0 = npair * 2;
                                    let nb1 = nb0 + 1;
                                    let sfb0_delta = (nb0 as u32) * 128 + sc_off;
                                    let sfb0_ptr = if sfb0_delta == 0 {
                                        sb_lane_base
                                    } else {
                                        kb.add_u32_imm(sb_lane_base, sfb0_delta)
                                    };
                                    let sfb0 = kb.ld_shared_u32(sfb0_ptr);
                                    let sfb1_ptr =
                                        kb.add_u32_imm(sb_lane_base, (nb1 as u32) * 128 + sc_off);
                                    let sfb1 = kb.ld_shared_u32(sfb1_ptr);
                                    for local_m in 0..2usize {
                                        let mi = mi0 + local_m;
                                        acc[mi * 8 + nb0].mma_nvfp4(
                                            kb,
                                            afs[local_m],
                                            [bf[0], bf[1]],
                                            sfas[local_m],
                                            sfb0,
                                        );
                                        acc[mi * 8 + nb1].mma_nvfp4(
                                            kb,
                                            afs[local_m],
                                            [bf[2], bf[3]],
                                            sfas[local_m],
                                            sfb1,
                                        );
                                    }
                                }
                            }
                        }
                    };

                fmb0.wait_parity_reg(kb, par_ab);
                run_half(kb, ah0_lane, bh0_lane, 0);
                emb0.arrive_cta(kb);

                fmb1.wait_parity_reg(kb, par_ab);
                let ah1_lane = kb.add_u32_imm(ah0_lane, A_HALF_B + B_HALF_B);
                let bh1_lane = kb.add_u32_imm(bh0_lane, A_HALF_B + B_HALF_B);
                run_half(kb, ah1_lane, bh1_lane, 8);
                emb1.arrive_cta(kb);
                semb_cur.arrive_cta(kb);

                kb.xor_b32_imm_into(par_ab, par_ab, 1);
                advance_ring_stage(kb, st_sc, par_sc, SC_STAGES);
            });

            // Direct packed BF16x2 global store epilogue (zero epilogue SMEM, zero post-loop bar.sync).
            let ts_val = kb.ld_global_f32(ts_ptr);
            let tid4 = kb.and_b32_imm(lane, 3);
            let col_pair = kb.shl_b32_imm(tid4, 1);
            let warp_c0 = kb.mad_lo_u32_imm(warp_n, 64, cta_n);
            let col_base = kb.add_u32(warp_c0, col_pair);
            let col_off_b = kb.mul_wide_u32_imm(col_base, 2);
            let n_bytes = kb.shl_b32_imm(n_dim, 1);

            let warp_r0 = kb.mad_lo_u32_imm(warp_m, 64, cta_m);
            let lane_r0 = kb.add_u32(warp_r0, gid);
            for mi in 0..4usize {
                let row0 = if mi == 0 {
                    lane_r0
                } else {
                    kb.add_u32_imm(lane_r0, (mi as u32) * 16)
                };
                let row1 = kb.add_u32_imm(row0, 8);
                let r0_off = kb.mul_wide_u32(row0, n_bytes);
                let r1_off = kb.mul_wide_u32(row1, n_bytes);
                let r0_base = kb.add_u64(c_ptr, r0_off);
                let r1_base = kb.add_u64(c_ptr, r1_off);
                let r0_ptr = kb.add_u64(r0_base, col_off_b);
                let r1_ptr = kb.add_u64(r1_base, col_off_b);
                for ni in 0..8usize {
                    let r = acc[mi * 8 + ni].regs();
                    let d0 = kb.mul_f32(r[0], ts_val);
                    let d1 = kb.mul_f32(r[1], ts_val);
                    let d2 = kb.mul_f32(r[2], ts_val);
                    let d3 = kb.mul_f32(r[3], ts_val);
                    let pk0 = kb.cvt_rn_bf16x2_f32(d1, d0);
                    let pk1 = kb.cvt_rn_bf16x2_f32(d3, d2);
                    let p0 = if ni == 0 {
                        r0_ptr
                    } else {
                        kb.add_u64_imm(r0_ptr, (ni as u64) * 16)
                    };
                    let p1 = if ni == 0 {
                        r1_ptr
                    } else {
                        kb.add_u64_imm(r1_ptr, (ni as u64) * 16)
                    };
                    kb.st_global_b32(p0, pk0);
                    kb.st_global_b32(p1, pk1);
                }
            }
        },
    );

    let (ptx, static_smem_bytes) = kb.finish();

    let mut dims = BTreeMap::new();
    dims.insert("M".to_string(), dim_range(256, 16_384, Some(256)));
    dims.insert("N".to_string(), dim_range(128, 16_384, Some(128)));
    dims.insert("K_bytes".to_string(), dim_range(128, 8_192, Some(128)));

    let mut tensor_maps = BTreeMap::new();
    tensor_maps.insert(
        "tmap_a".into(),
        tmap_binding("a_codes", vec![64, 128], TensorMapSwizzle::B64),
    );
    tensor_maps.insert(
        "tmap_b".into(),
        tmap_binding("b_codes", vec![64, 128], TensorMapSwizzle::B64),
    );
    tensor_maps.insert(
        "tmap_sa".into(),
        tmap_binding("a_scales", vec![16, 128], TensorMapSwizzle::None),
    );
    tensor_maps.insert(
        "tmap_sb".into(),
        tmap_binding("b_scales", vec![16, 128], TensorMapSwizzle::None),
    );

    let spec = OpSpec {
        op_name: "tiled_gemm_nvfp4_mma".to_string(),
        dims,
        params: vec![
            buf_param(
                "a_codes",
                SpecDType::E2m1x2,
                &["M", "K_bytes"],
                BufferAccess::In,
                Some((-1.5, 1.5)),
                None,
            ),
            buf_param(
                "a_scales",
                SpecDType::Ue4m3,
                &["M", "K_bytes / 8"],
                BufferAccess::In,
                Some((0.0, 0.5)),
                None,
            ),
            buf_param(
                "b_codes",
                SpecDType::E2m1x2,
                &["N", "K_bytes"],
                BufferAccess::In,
                Some((-1.5, 1.5)),
                None,
            ),
            buf_param(
                "b_scales",
                SpecDType::Ue4m3,
                &["N", "K_bytes / 8"],
                BufferAccess::In,
                Some((0.0, 0.5)),
                None,
            ),
            buf_param(
                "tensor_scale",
                SpecDType::F32,
                &["1"],
                BufferAccess::In,
                Some((0.125, 1.0)),
                None,
            ),
            buf_param_mag_tol(
                "c",
                SpecDType::Bf16,
                &["M", "N"],
                BufferAccess::Out,
                5e-2,
                3e-2,
            ),
            scalar_dim("n_dim", "N"),
            scalar_dim("k_bytes", "K_bytes"),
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
                codes: "a_codes".to_string(),
                scales: "a_scales".to_string(),
                format: BlockQuantFormat::Nvfp4Ue4m3B16,
                tensor_scale: Some("tensor_scale".to_string()),
            },
            TensorNode::Dequant {
                out: "b_dq".to_string(),
                codes: "b_codes".to_string(),
                scales: "b_scales".to_string(),
                format: BlockQuantFormat::Nvfp4Ue4m3B16,
                tensor_scale: None,
            },
            TensorNode::Contract {
                out: "c_f32".to_string(),
                lhs: "a_dq".to_string(),
                rhs: "b_dq".to_string(),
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
        ],
    };

    let launch = LaunchBinding {
        entry: "k_tiled_gemm_nvfp4_mma".to_string(),
        target_sm: "sm_120a".to_string(),
        cuda_minor_version: 0,
        block: [384, 1, 1],
        grid: ["cdiv(N, 128)".into(), "cdiv(M, 256)".into(), "1".into()],
        static_smem_bytes,
        dynamic_smem_bytes,
        max_smem_limit: SM120_MAX_SMEM_BYTES,
        cluster_ctas: 1,
        non_portable_cluster_optin: false,
        pdl: false,
        pdl_dependent: Vec::new(),
        arg_map: vec![
            "tmap_a".into(),
            "tmap_b".into(),
            "tmap_sa".into(),
            "tmap_sb".into(),
            "c".into(),
            "tensor_scale".into(),
            "n_dim".into(),
            "k_bytes".into(),
        ],
        tensor_maps,
        multi_gpu: None,
    };

    SotaKernelArtifact {
        name: "tiled_gemm_nvfp4_mma",
        target_sm: "sm_120a",
        ptx,
        spec,
        launch,
    }
}

/// Emits a 3-warpgroup (`384`-thread) Blackwell `sm_120a` `128x128x64` grouped sparse-MoE BF16
/// GEMM over a 2-stage `.align 1024` dynamic `Xor128B` `mbarrier` ring with 3D TMA `w[E, N, K]`.
fn emit_grouped_moe_gemm_bf16_mma() -> SotaKernelArtifact {
    const N_STAGES: u32 = 2;
    const BK: u32 = 64;
    const STAGE_A_HALF_BYTES: u32 = 8_192; // 64 rows x 128B (Xor128B)
    const STAGE_A_BYTES: u32 = 2 * STAGE_A_HALF_BYTES; // 128 rows x 128B = 16,384 B
    const STAGE_B_BYTES: u32 = 16_384; // 128 rows x 128B = 16,384 B
    const STAGE_TX_BYTES: u32 = STAGE_A_BYTES + STAGE_B_BYTES;

    let mut kb = KernelBuilder::new("k_grouped_moe_gemm_bf16_mma");
    let mut dyn_arena = ExternSmemArena::declare_aligned(&mut kb, "smem_ab", SmemAlign::B1024);
    let slice_a = dyn_arena.alloc(N_STAGES * STAGE_A_BYTES, SmemAlign::B1024);
    let slice_b = dyn_arena.alloc(N_STAGES * STAGE_B_BYTES, SmemAlign::B1024);
    let dynamic_smem_bytes = dyn_arena.total_bytes();

    let tmap_a = kb.param_tensor_map("tmap_a");
    let tmap_b = kb.param_tensor_map("tmap_b");
    let tmap_c = kb.param_tensor_map("tmap_c");
    let expert_ids_ptr = kb.param_ptr("tile_expert_ids");
    let k_limit = kb.param_u32("k_dim");

    // Static SMEM: 4 x 8192B B1024-aligned output quadrants + 2 x 2 mbarriers (32,800 B <= 48 KB).
    let s_c0 = kb.declare_shared("s_c0", SmemAlign::B1024, "b8", 1, 8192);
    let s_c1 = kb.declare_shared("s_c1", SmemAlign::B1024, "b8", 1, 8192);
    let s_c2 = kb.declare_shared("s_c2", SmemAlign::B1024, "b8", 1, 8192);
    let s_c3 = kb.declare_shared("s_c3", SmemAlign::B1024, "b8", 1, 8192);
    let full_mb_reg = kb.declare_shared("full_mb", SmemAlign::B16, "b64", 8, N_STAGES);
    let empty_mb_reg = kb.declare_shared("empty_mb", SmemAlign::B16, "b64", 8, N_STAGES);

    let tid = kb.tid_x();
    let lane = kb.laneid();
    let wid = kb.shr_u32_imm(tid, 5);
    let wg = kb.shr_u32_imm(tid, 7);
    let wgw = kb.and_b32_imm(wid, 3);
    let cta_x = kb.ctaid_x();
    let cta_y = kb.ctaid_y();
    let cta_n = kb.shl_b32_imm(cta_x, 7); // ctaid.x * 128
    let cta_n64 = kb.add_u32_imm(cta_n, 64);
    let cta_m = kb.shl_b32_imm(cta_y, 7); // ctaid.y * 128
    let cta_m64 = kb.add_u32_imm(cta_m, 64);

    let lane_low16 = kb.and_b32_imm(lane, 15);
    let lane_low8 = kb.and_b32_imm(lane, 7);
    let b4 = kb.shr_u32_imm(lane, 4);
    let lane_shr3 = kb.shr_u32_imm(lane, 3);
    let b3 = kb.and_b32_imm(lane_shr3, 1);
    let col_b4_16 = kb.shl_b32_imm(b4, 4);
    let col_b3_16 = kb.shl_b32_imm(b3, 4);
    let lane_r2 = kb.mad_lo_u32_imm(b4, 8, lane_low8);

    let eid_addr = kb.global_addr_1d(expert_ids_ptr, cta_y, 4);
    let expert_id = kb.ld_global_u32(eid_addr);

    let fmb_base = kb.smem_base(&full_mb_reg);
    let emb_base = kb.smem_base(&empty_mb_reg);
    let sa_base = slice_a.addr(&mut kb);
    let sb_base = slice_b.addr(&mut kb);
    let p_t0 = kb.setp_eq_u32_imm(tid, 0);

    kb.if_then(p_t0, |kb| {
        init_ring_mbarriers(kb, fmb_base, emb_base, N_STAGES, 256);
        kb.fence_mbarrier_init_release_cluster();
    });
    kb.bar_sync();

    let p_wg0 = kb.setp_eq_u32_imm(wg, 0);
    kb.if_else(
        p_wg0,
        |kb| {
            let k = kb.const_u32(0);
            let st = kb.const_u32(0);
            let par = kb.const_u32(1);
            kb.while_lt_u32_step(k, k_limit, BK, |kb, k_cur| {
                let mboff = kb.shl_b32_imm(st, 3);
                let fmb_cur = Mbarrier::from_addr(kb.add_u32(fmb_base, mboff));
                let emb_cur = Mbarrier::from_addr(kb.add_u32(emb_base, mboff));
                emb_cur.wait_parity_reg(kb, par);
                kb.if_then(p_t0, |kb| {
                    let st_off = kb.shl_b32_imm(st, 14);
                    let sa_top = kb.add_u32(sa_base, st_off);
                    let sa_bot = kb.add_u32_imm(sa_top, STAGE_A_HALF_BYTES);
                    let sb_cur = kb.add_u32(sb_base, st_off);
                    fmb_cur.expect_tx_cta(kb, STAGE_TX_BYTES);
                    tmap_a
                        .load_g2s(kb, sa_top, &[k_cur, cta_m], &fmb_cur)
                        .expect("2D TMA A_top");
                    tmap_a
                        .load_g2s(kb, sa_bot, &[k_cur, cta_m64], &fmb_cur)
                        .expect("2D TMA A_bot");
                    tmap_b
                        .load_g2s(kb, sb_cur, &[k_cur, cta_n, expert_id], &fmb_cur)
                        .expect("3D TMA MoE W");
                });
                advance_ring_stage(kb, st, par, N_STAGES);
            });
        },
        |kb| {
            let p_wg1 = kb.setp_eq_u32_imm(wg, 1);
            let emit_consumer =
                |kb: &mut KernelBuilder,
                 use_bot_a: bool,
                 c_left: &verikernel_dsl::SmemRegion,
                 c_right: &verikernel_dsl::SmemRegion| {
                    let mut acc: Vec<MmaAcc> = (0..16).map(|_| MmaAcc::zero(kb)).collect();

                    let a_row = kb.mad_lo_u32_imm(wgw, 16, lane_low16);
                    let a_row_off = kb.mul_lo_u32_imm(a_row, 128);
                    let a_lane_off = kb.add_u32(a_row_off, col_b4_16);
                    let a_swz_bits = kb.and_b32_imm(a_row, 7);
                    let a_swz = kb.shl_b32_imm(a_swz_bits, 4);

                    let k = kb.const_u32(0);
                    let st = kb.const_u32(0);
                    let par = kb.const_u32(0);
                    kb.while_lt_u32_step(k, k_limit, BK, |kb, _k_cur| {
                        let mboff = kb.shl_b32_imm(st, 3);
                        let fmb_cur = Mbarrier::from_addr(kb.add_u32(fmb_base, mboff));
                        let emb_cur = Mbarrier::from_addr(kb.add_u32(emb_base, mboff));
                        fmb_cur.wait_parity_reg(kb, par);

                        let st_off = kb.shl_b32_imm(st, 14);
                        let sa_top = kb.add_u32(sa_base, st_off);
                        let sa_wg = if use_bot_a {
                            kb.add_u32_imm(sa_top, STAGE_A_HALF_BYTES)
                        } else {
                            sa_top
                        };
                        let sb_cur = kb.add_u32(sb_base, st_off);
                        let sa_lane_base = kb.add_u32(sa_wg, a_lane_off);

                        for sub in 0..4u32 {
                            let a_unswz = if sub == 0 {
                                sa_lane_base
                            } else {
                                kb.add_u32_imm(sa_lane_base, sub * 32)
                            };
                            let a_addr = kb.xor_b32(a_unswz, a_swz);
                            let af = kb.ldmatrix_x4_b16(a_addr);
                            let b_col_off = if sub == 0 {
                                col_b3_16
                            } else {
                                kb.add_u32_imm(col_b3_16, sub * 32)
                            };

                            for npair in 0..8usize {
                                let b_row = if npair == 0 {
                                    lane_r2
                                } else {
                                    kb.add_u32_imm(lane_r2, (npair as u32) * 16)
                                };
                                let b_swz_bits = kb.and_b32_imm(b_row, 7);
                                let b_swz = kb.shl_b32_imm(b_swz_bits, 4);
                                let b_row_off = kb.mul_lo_u32_imm(b_row, 128);
                                let sb_row_ptr = kb.add_u32(sb_cur, b_row_off);
                                let b_unswz = kb.add_u32(sb_row_ptr, b_col_off);
                                let b_addr = kb.xor_b32(b_unswz, b_swz);
                                let bf = kb.ldmatrix_x4_b16(b_addr);

                                let nb0 = npair * 2;
                                let nb1 = nb0 + 1;
                                acc[nb0].mma_bf16(kb, af, [bf[0], bf[1]]);
                                acc[nb1].mma_bf16(kb, af, [bf[2], bf[3]]);
                            }
                        }

                        emb_cur.arrive_cta(kb);

                        advance_ring_stage(kb, st, par, N_STAGES);
                    });

                    let mut d_regs: Vec<RegF32> = Vec::with_capacity(64);
                    for tile in &acc {
                        d_regs.extend_from_slice(&tile.regs());
                    }
                    emit_stmatrix_epilogue_64x64(kb, &d_regs[0..32], c_left, wgw, lane);
                    emit_stmatrix_epilogue_64x64(kb, &d_regs[32..64], c_right, wgw, lane);
                };
            kb.if_else(
                p_wg1,
                |kb| emit_consumer(kb, false, &s_c0, &s_c1),
                |kb| emit_consumer(kb, true, &s_c2, &s_c3),
            );
        },
    );

    kb.bar_sync();
    kb.fence_proxy_async_shared_cta();
    kb.if_then(p_t0, |kb| {
        let sc0 = kb.smem_base(&s_c0);
        let sc1 = kb.smem_base(&s_c1);
        let sc2 = kb.smem_base(&s_c2);
        let sc3 = kb.smem_base(&s_c3);
        tmap_c
            .store_s2g(kb, &[cta_n, cta_m], sc0)
            .expect("TMA S2G c0");
        tmap_c
            .store_s2g(kb, &[cta_n64, cta_m], sc1)
            .expect("TMA S2G c1");
        tmap_c
            .store_s2g(kb, &[cta_n, cta_m64], sc2)
            .expect("TMA S2G c2");
        tmap_c
            .store_s2g(kb, &[cta_n64, cta_m64], sc3)
            .expect("TMA S2G c3");
        kb.cp_async_bulk_commit_group();
        kb.cp_async_bulk_wait_group(0);
    });

    let (ptx, static_smem_bytes) = kb.finish();

    let mut dims = BTreeMap::new();
    dims.insert("M".to_string(), dim_range(128, 16_384, Some(128)));
    dims.insert("N".to_string(), dim_range(128, 16_384, Some(128)));
    dims.insert("K".to_string(), dim_range(64, 16_384, Some(64)));
    dims.insert("E".to_string(), dim_range(1, 256, None));

    let mut tensor_maps = BTreeMap::new();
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

    let spec = OpSpec {
        op_name: "grouped_moe_gemm_bf16_mma".to_string(),
        dims,
        params: vec![
            buf_param(
                "x_sorted",
                SpecDType::Bf16,
                &["M", "K"],
                BufferAccess::In,
                Some((-0.5, 0.5)),
                None,
            ),
            buf_param(
                "w",
                SpecDType::Bf16,
                &["E", "N", "K"],
                BufferAccess::In,
                Some((-0.5, 0.5)),
                None,
            ),
            buf_param_mag_tol(
                "out",
                SpecDType::Bf16,
                &["M", "N"],
                BufferAccess::Out,
                1e-2,
                1.5e-2,
            ),
            buf_param(
                "tile_expert_ids",
                SpecDType::U32,
                &["M / 128"],
                BufferAccess::In,
                None,
                None,
            ),
            scalar_dim("k_dim", "K"),
        ],
        numerics: NumericsPolicy {
            mode: NumericsMode::ExactAlgebraic,
            min_acc_dtype: SpecDType::F32,
            require_finite: true,
            tolerance: None,
        },
        math: vec![
            TensorNode::Reshape {
                out: "x_3d".to_string(),
                input: "x_sorted".to_string(),
                shape: vec!["M / 128".to_string(), "128".to_string(), "K".to_string()],
            },
            TensorNode::Gather {
                out: "w_3d".to_string(),
                table: "w".to_string(),
                indices: "tile_expert_ids".to_string(),
                axis: Some(0),
                batch_dims: 0,
            },
            TensorNode::Contract {
                out: "y_3d".to_string(),
                lhs: "x_3d".to_string(),
                rhs: "w_3d".to_string(),
                transpose_rhs: true,
                lhs_index: None,
                rhs_index: None,
            },
            TensorNode::Reshape {
                out: "y_2d".to_string(),
                input: "y_3d".to_string(),
                shape: vec!["M".to_string(), "N".to_string()],
            },
            TensorNode::Pointwise {
                out: "out".to_string(),
                func: PointwiseOp::CastBf16,
                inputs: vec!["y_2d".to_string()],
                const_f64: None,
            },
        ],
    };

    let launch = LaunchBinding {
        entry: "k_grouped_moe_gemm_bf16_mma".to_string(),
        target_sm: "sm_120a".to_string(),
        cuda_minor_version: 0,
        block: [384, 1, 1],
        grid: ["cdiv(N, 128)".into(), "cdiv(M, 128)".into(), "1".into()],
        static_smem_bytes,
        dynamic_smem_bytes,
        max_smem_limit: SM120_MAX_SMEM_BYTES,
        cluster_ctas: 1,
        non_portable_cluster_optin: false,
        pdl: false,
        pdl_dependent: Vec::new(),
        arg_map: vec![
            "tmap_a".into(),
            "tmap_b".into(),
            "tmap_c".into(),
            "tile_expert_ids".into(),
            "k_dim".into(),
        ],
        tensor_maps,
        multi_gpu: None,
    };

    SotaKernelArtifact {
        name: "grouped_moe_gemm_bf16_mma",
        target_sm: "sm_120a",
        ptx,
        spec,
        launch,
    }
}

/// Emits a 3-warpgroup (`384`-thread) Blackwell `sm_120a` causal GQA FlashAttention kernel
/// (`B_r = 128, B_c = 64, D = 128`, 4D `[B, H_q, S, 128]` / `[B, H_q / 4, S, 128]` BF16):
/// - `WG0`: 4D TMA producer for `Q[128, 128]` (once) and 2-stage `(K, V)` ring (`98,304` B `.align 1024`)
/// - `WG1 & WG2`: 8-warp `ldmatrix.x4` + `mma.m16n8k16` `QK^T`, finite causal mask (`-1e20`),
///   online softmax (`max` / `ex2.approx.ftz` / `shfl.sync.bfly`), `ldmatrix.x4.trans` + `mma`
///   `P @ V`, reusing the `32 KB` `slice_q` slab for `4 x 64x64` `stmatrix` + 4D `TmaStore` epilogue.
fn emit_flash_attention_gqa_mma() -> SotaKernelArtifact {
    const N_STAGES: u32 = 2;
    const TILE_64X64_B: u32 = 8_192; // 64 x 64 bf16 = 8,192 B (Xor128B)
    const Q_CTA_BYTES: u32 = 4 * TILE_64X64_B; // 128 x 128 bf16 = 32,768 B
    const KV_STAGE_BYTES: u32 = 4 * TILE_64X64_B; // K_lo + K_hi + V_lo + V_hi = 32,768 B
    const SCALE_LOG2E: f32 = 0.127_517_43_f32; // (1 / sqrt(128)) * log2(e)
    const NEG_INIT: f32 = -1.0e30_f32;
    const CAUSAL_MASK_NEG: f32 = -1.0e20_f32;

    let mut kb = KernelBuilder::new("k_flash_attention_gqa_mma");
    kb.maxnreg(168);
    let mut dyn_arena = ExternSmemArena::declare_aligned(&mut kb, "smem_qkv", SmemAlign::B1024);
    let slice_q = dyn_arena.alloc(Q_CTA_BYTES, SmemAlign::B1024); // 32 KB (reused for 4x64x64 O)
    let slice_kv = dyn_arena.alloc(N_STAGES * KV_STAGE_BYTES, SmemAlign::B1024); // 64 KB (2 stages)
    let dynamic_smem_bytes = dyn_arena.total_bytes(); // 98,304 B

    let tmap_q = kb.param_tensor_map("tmap_q");
    let tmap_k = kb.param_tensor_map("tmap_k");
    let tmap_v = kb.param_tensor_map("tmap_v");
    let tmap_o = kb.param_tensor_map("tmap_o");
    let seq_len = kb.param_u32("seq_len");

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

    let lane_low16 = kb.and_b32_imm(lane, 15);
    let lane_low8 = kb.and_b32_imm(lane, 7);
    let b4 = kb.shr_u32_imm(lane, 4);
    let lane_shr3 = kb.shr_u32_imm(lane, 3);
    let b3 = kb.and_b32_imm(lane_shr3, 1);
    let col_b4_16 = kb.shl_b32_imm(b4, 4);
    let col_b3_16 = kb.shl_b32_imm(b3, 4);
    let lane_r2 = kb.mad_lo_u32_imm(b4, 8, lane_low8);

    let h_q = kb.ctaid_x();
    let batch = kb.ctaid_y();
    let cta_z = kb.ctaid_z();
    let ncta_z = kb.nctaid_z();
    let c1 = kb.const_u32(1);
    let last_q_tile = kb.sub_u32(ncta_z, c1);
    let q_tile_idx = kb.sub_u32(last_q_tile, cta_z); // Global LPT: heavy tail Q-tiles launch first
    let h_kv = kb.shr_u32_imm(h_q, 2); // 4 adjacent CTAs share K/V in L2 (GQA ratio = 4)

    let q_cta = kb.shl_b32_imm(q_tile_idx, 7); // q_tile_idx * 128
    let q_cta128 = kb.add_u32_imm(q_cta, 128);
    let kv_limit = kb.min_u32(seq_len, q_cta128);
    let c0 = kb.const_u32(0);
    let c64 = kb.const_u32(64);

    let fmb_base = kb.smem_base(&full_mb_reg);
    let emb_base = kb.smem_base(&empty_mb_reg);
    let sq_base = slice_q.addr(&mut kb);
    let skv_base = slice_kv.addr(&mut kb);
    let p_t0 = kb.setp_eq_u32_imm(tid, 0);

    // Initialize q_mb + 2-stage KV ring mbarriers (256 consumer threads across WG1 & WG2).
    kb.if_then(p_t0, |kb| {
        q_mb.init_cta_nofence(kb, 1);
        init_ring_mbarriers(kb, fmb_base, emb_base, N_STAGES, 256);
        kb.fence_mbarrier_init_release_cluster();
    });
    kb.bar_sync();

    // Load Q[128, 128] once: Q_lo[0..128, 0..64] at [0..16384), Q_hi[0..128, 64..128] at [16384..32768).
    kb.if_then(p_t0, |kb| {
        let q_cta64 = kb.add_u32_imm(q_cta, 64);
        let sq_lo_bot = kb.add_u32_imm(sq_base, TILE_64X64_B);
        let sq_hi_top = kb.add_u32_imm(sq_base, 2 * TILE_64X64_B);
        let sq_hi_bot = kb.add_u32_imm(sq_base, 3 * TILE_64X64_B);
        q_mb.expect_tx_cta(kb, Q_CTA_BYTES);
        tmap_q
            .load_g2s(kb, sq_base, &[c0, q_cta, h_q, batch], &q_mb)
            .expect("4D TMA Q_lo_top");
        tmap_q
            .load_g2s(kb, sq_lo_bot, &[c0, q_cta64, h_q, batch], &q_mb)
            .expect("4D TMA Q_lo_bot");
        tmap_q
            .load_g2s(kb, sq_hi_top, &[c64, q_cta, h_q, batch], &q_mb)
            .expect("4D TMA Q_hi_top");
        tmap_q
            .load_g2s(kb, sq_hi_bot, &[c64, q_cta64, h_q, batch], &q_mb)
            .expect("4D TMA Q_hi_bot");
    });
    q_mb.wait_parity(&mut kb, 0);

    // Pre-allocate 32 packed bf16x2 epilogue registers before `if_else(p_wg0)` (initialized from
    // `0.0` so both arms carry `pack2` metadata), while keeping online-softmax `(m, l, o)` and
    // `rcp(l)` normalization strictly inside the consumer arm so `l > 0` is provable for Numerics.
    let wg_idx = kb.shr_u32_imm(wg, 1);
    let z0 = kb.const_f32(0.0);
    let o_pk_lo: Vec<Reg32> = (0..16).map(|_| kb.cvt_rn_bf16x2_f32(z0, z0)).collect();
    let o_pk_hi: Vec<Reg32> = (0..16).map(|_| kb.cvt_rn_bf16x2_f32(z0, z0)).collect();

    let p_wg0 = kb.setp_eq_u32_imm(wg, 0);
    kb.if_else(
        p_wg0,
        |kb| {
            // --- WG0: 4D TMA Producer for 2-stage K/V ring ---
            let kv = kb.const_u32(0);
            let st = kb.const_u32(0);
            let par = kb.const_u32(1);
            kb.while_lt_u32_step(kv, kv_limit, 64, |kb, kv_cur| {
                let mboff = kb.shl_b32_imm(st, 3);
                let fmb_cur = Mbarrier::from_addr(kb.add_u32(fmb_base, mboff));
                let emb_cur = Mbarrier::from_addr(kb.add_u32(emb_base, mboff));
                emb_cur.wait_parity_reg(kb, par);
                kb.if_then(p_t0, |kb| {
                    let st_off = kb.shl_b32_imm(st, 15); // stage * 32,768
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
            // --- WG1 & WG2: 8-Warp Tensor-Core MMA Online-Softmax Consumers ---
            let sq_lo = sq_base;
            let sq_hi = kb.add_u32_imm(sq_base, 2 * TILE_64X64_B);

            // Q SMEM row/swizzle offset across unified 128-row Q_lo / Q_hi slabs (Xor128B, stride = 128 B).
            let q_wg_row0 = kb.shl_b32_imm(wg_idx, 6); // (wg >> 1) * 64 -> 0 (WG1) or 64 (WG2)
            let q_warp_row0 = kb.mad_lo_u32_imm(wgw, 16, q_wg_row0);
            let q_row_in_box = kb.add_u32(q_warp_row0, lane_low16);
            let q_row_off = kb.mul_lo_u32_imm(q_row_in_box, 128);
            let q_lane_off = kb.add_u32(q_row_off, col_b4_16);
            let q_swz_bits = kb.and_b32_imm(lane_low16, 7);
            let q_swz = kb.shl_b32_imm(q_swz_bits, 4);
            let sq_lo_lane = kb.add_u32(sq_lo, q_lane_off);
            let sq_hi_lane = kb.add_u32(sq_hi, q_lane_off);

            let k_row_off0 = kb.mul_lo_u32_imm(lane_r2, 128);
            let k_lane_off = kb.add_u32(k_row_off0, col_b3_16);
            let k_swz_bits = kb.and_b32_imm(lane_low8, 7);
            let k_swz = kb.shl_b32_imm(k_swz_bits, 4);

            let v_row_off0 = kb.mul_lo_u32_imm(lane_low16, 128);
            let v_lane_off0 = kb.add_u32(v_row_off0, col_b4_16);
            let v_swz = q_swz; // (lane_low16 + sub * 16) & 7 == lane_low16 & 7

            let q_cta_warp = kb.add_u32(q_cta, q_warp_row0);
            let q_row0 = kb.add_u32(q_cta_warp, gid);
            let q_row1 = kb.add_u32_imm(q_row0, 8);

            let m0 = kb.const_f32(NEG_INIT);
            let l0 = kb.const_f32(0.0);
            let m1 = kb.const_f32(NEG_INIT);
            let l1 = kb.const_f32(0.0);
            let mut o_lo_acc: Vec<MmaAcc> = (0..8).map(|_| MmaAcc::zero(kb)).collect();
            let mut o_hi_acc: Vec<MmaAcc> = (0..8).map(|_| MmaAcc::zero(kb)).collect();

            // Preload all 8 Q `ldmatrix.x4` fragments (`32` regs) once before the KV loop.
            let mut q_frags = [[c0; 4]; 8];
            for (half, sq_half_lane) in [sq_lo_lane, sq_hi_lane].into_iter().enumerate() {
                for sub in 0..4u32 {
                    let q_unswz = if sub == 0 {
                        sq_half_lane
                    } else {
                        kb.add_u32_imm(sq_half_lane, sub * 32)
                    };
                    let q_addr = kb.xor_b32(q_unswz, q_swz);
                    q_frags[half * 4 + (sub as usize)] = kb.ldmatrix_x4_b16(q_addr);
                }
            }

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

                // 1. QK^T via register-resident Q + hoisted K `ldmatrix.x4` + `mma.m16n8k16`.
                let mut s_acc: Vec<MmaAcc> = (0..8).map(|_| MmaAcc::zero(kb)).collect();
                for (half, sk_half) in [sk_lo, sk_hi].into_iter().enumerate() {
                    let sk_half_lane = kb.add_u32(sk_half, k_lane_off);
                    for sub in 0..4u32 {
                        let qf = q_frags[half * 4 + (sub as usize)];
                        for kpair in 0..4usize {
                            let delta = (kpair as u32) * 2048 + sub * 32;
                            let k_unswz = if delta == 0 {
                                sk_half_lane
                            } else {
                                kb.add_u32_imm(sk_half_lane, delta)
                            };
                            let k_addr = kb.xor_b32(k_unswz, k_swz);
                            let kf = kb.ldmatrix_x4_b16(k_addr);
                            s_acc[kpair * 2].mma_bf16(kb, qf, [kf[0], kf[1]]);
                            s_acc[kpair * 2 + 1].mma_bf16(kb, qf, [kf[2], kf[3]]);
                        }
                    }
                }

                // 2. Scale by `(1/sqrt(128)) * log2(e)` and skip causal mask on strictly interior KV tiles.
                let mut s_regs: Vec<RegF32> = Vec::with_capacity(32);
                for tile in &s_acc {
                    for r in tile.regs() {
                        s_regs.push(kb.mul_f32_imm(r, SCALE_LOG2E));
                    }
                }
                let p_need_mask = kb.setp_ge_u32(kv_cur, q_cta);
                kb.if_then(p_need_mask, |kb| {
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
                        let m00 = kb.selp_f32_imm(CAUSAL_MASK_NEG, s_regs[nb * 4], p_r0_0);
                        let m01 = kb.selp_f32_imm(CAUSAL_MASK_NEG, s_regs[nb * 4 + 1], p_r0_1);
                        let m10 = kb.selp_f32_imm(CAUSAL_MASK_NEG, s_regs[nb * 4 + 2], p_r1_0);
                        let m11 = kb.selp_f32_imm(CAUSAL_MASK_NEG, s_regs[nb * 4 + 3], p_r1_1);
                        kb.assign_f32(s_regs[nb * 4], m00);
                        kb.assign_f32(s_regs[nb * 4 + 1], m01);
                        kb.assign_f32(s_regs[nb * 4 + 2], m10);
                        kb.assign_f32(s_regs[nb * 4 + 3], m11);
                    }
                });

                // 3. Row r0 online softmax update (already in base-2 domain).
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
                let alpha0 = kb.ex2_approx_ftz_f32(d_m0);

                let mut p0_regs = Vec::with_capacity(16);
                for nb in 0..8usize {
                    for off in 0..2usize {
                        let diff = kb.sub_f32(s_regs[nb * 4 + off], m0_new);
                        p0_regs.push(kb.ex2_approx_ftz_f32(diff));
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

                // 4. Row r1 online softmax update (already in base-2 domain).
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
                let alpha1 = kb.ex2_approx_ftz_f32(d_m1);

                let mut p1_regs = Vec::with_capacity(16);
                for nb in 0..8usize {
                    for off in 2..4usize {
                        let diff = kb.sub_f32(s_regs[nb * 4 + off], m1_new);
                        p1_regs.push(kb.ex2_approx_ftz_f32(diff));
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

                for tile in &mut o_lo_acc {
                    tile.scale_in_place_f32(kb, alpha0, alpha1);
                }
                for tile in &mut o_hi_acc {
                    tile.scale_in_place_f32(kb, alpha0, alpha1);
                }

                // 5. Pack P into 4 `m16n8k16` A-quads and issue hoisted `ldmatrix.x4.trans` + `mma` PV.
                let mut p_quads: [[Reg32; 4]; 4] = [[c0; 4]; 4];
                for (sub, quad) in p_quads.iter_mut().enumerate() {
                    let base = sub * 4;
                    let a0 = kb.cvt_rn_bf16x2_f32(p0_regs[base + 1], p0_regs[base]);
                    let a1 = kb.cvt_rn_bf16x2_f32(p1_regs[base + 1], p1_regs[base]);
                    let a2 = kb.cvt_rn_bf16x2_f32(p0_regs[base + 3], p0_regs[base + 2]);
                    let a3 = kb.cvt_rn_bf16x2_f32(p1_regs[base + 3], p1_regs[base + 2]);
                    *quad = [a0, a1, a2, a3];
                }
                let sv_lo_lane0 = kb.add_u32(sv_lo, v_lane_off0);
                let sv_hi_lane0 = kb.add_u32(sv_hi, v_lane_off0);
                for (sub, &quad) in p_quads.iter().enumerate() {
                    for dpair in 0..4usize {
                        let delta = (sub as u32) * 2048 + (dpair as u32) * 32;
                        let vlo_unswz = if delta == 0 {
                            sv_lo_lane0
                        } else {
                            kb.add_u32_imm(sv_lo_lane0, delta)
                        };
                        let vhi_unswz = if delta == 0 {
                            sv_hi_lane0
                        } else {
                            kb.add_u32_imm(sv_hi_lane0, delta)
                        };
                        let vlo_addr = kb.xor_b32(vlo_unswz, v_swz);
                        let vlf = kb.ldmatrix_x4_trans_b16(vlo_addr);
                        let vhi_addr = kb.xor_b32(vhi_unswz, v_swz);
                        let vhf = kb.ldmatrix_x4_trans_b16(vhi_addr);
                        o_lo_acc[dpair * 2].mma_bf16(kb, quad, [vlf[0], vlf[1]]);
                        o_lo_acc[dpair * 2 + 1].mma_bf16(kb, quad, [vlf[2], vlf[3]]);
                        o_hi_acc[dpair * 2].mma_bf16(kb, quad, [vhf[0], vhf[1]]);
                        o_hi_acc[dpair * 2 + 1].mma_bf16(kb, quad, [vhf[2], vhf[3]]);
                    }
                }
                emb_cur.arrive_cta(kb);

                kb.assign_f32(m0, m0_new);
                kb.assign_f32(m1, m1_new);
                advance_ring_stage(kb, st, par, N_STAGES);
            });

            // Normalize O = O * rcp(l) and pack to bf16x2 strictly inside consumer (`l > 0`).
            let inv_l0 = kb.rcp_approx_ftz_f32(l0);
            let inv_l1 = kb.rcp_approx_ftz_f32(l1);
            for (idx, tile) in o_lo_acc.iter().enumerate() {
                let r = tile.regs();
                let n0 = kb.mul_f32(r[0], inv_l0);
                let n1 = kb.mul_f32(r[1], inv_l0);
                let n2 = kb.mul_f32(r[2], inv_l1);
                let n3 = kb.mul_f32(r[3], inv_l1);
                let pk0 = kb.cvt_rn_bf16x2_f32(n1, n0);
                let pk1 = kb.cvt_rn_bf16x2_f32(n3, n2);
                kb.assign_u32(o_pk_lo[idx * 2], pk0);
                kb.assign_u32(o_pk_lo[idx * 2 + 1], pk1);
            }
            for (idx, tile) in o_hi_acc.iter().enumerate() {
                let r = tile.regs();
                let n0 = kb.mul_f32(r[0], inv_l0);
                let n1 = kb.mul_f32(r[1], inv_l0);
                let n2 = kb.mul_f32(r[2], inv_l1);
                let n3 = kb.mul_f32(r[3], inv_l1);
                let pk0 = kb.cvt_rn_bf16x2_f32(n1, n0);
                let pk1 = kb.cvt_rn_bf16x2_f32(n3, n2);
                kb.assign_u32(o_pk_hi[idx * 2], pk0);
                kb.assign_u32(o_pk_hi[idx * 2 + 1], pk1);
            }
        },
    );

    // CTA barrier clears Q/KV loop SMEM writes before reusing `slice_q` (32 KB) for 4 x 64x64 O.
    kb.bar_sync();

    let p_not_wg0 = kb.setp_ne_u32_imm(wg, 0);
    kb.if_then(p_not_wg0, |kb| {
        let lr8 = kb.and_b32_imm(lane, 7);
        let lm = kb.shr_u32_imm(lane, 3);
        let lmr = kb.and_b32_imm(lm, 1);
        let lmc = kb.shr_u32_imm(lm, 1);
        let riw = kb.mad_lo_u32_imm(lmr, 8, lr8);
        let cbyte = kb.mul_lo_u32_imm(lmc, 16);
        let wg_row0 = kb.shl_b32_imm(wg_idx, 7); // wg_idx * 128 rows
        let warp_row0 = kb.mad_lo_u32_imm(wgw, 16, wg_row0);
        let flat_row_lo = kb.add_u32(warp_row0, riw); // [0..63] (WG1) or [128..191] (WG2)
        let flat_row_hi = kb.add_u32_imm(flat_row_lo, 64); // [64..127] (WG1) or [192..255] (WG2)

        for (flat_row, pks) in [(flat_row_lo, &o_pk_lo), (flat_row_hi, &o_pk_hi)] {
            let rbyte = kb.mul_lo_u32_imm(flat_row, 128);
            let lane_off = kb.add_u32(rbyte, cbyte);
            let st_base = kb.add_u32(sq_base, lane_off);
            let swzb = kb.and_b32_imm(flat_row, 7);
            let swz = kb.shl_b32_imm(swzb, 4);
            for strip in 0..4usize {
                let pk = [
                    pks[strip * 4],
                    pks[strip * 4 + 1],
                    pks[strip * 4 + 2],
                    pks[strip * 4 + 3],
                ];
                let unswz = if strip == 0 {
                    st_base
                } else {
                    kb.add_u32_imm(st_base, (strip as u32) * 32)
                };
                let addr = kb.xor_b32(unswz, swz);
                kb.stmatrix_x4_b16(addr, pk, false);
            }
        }
    });

    kb.bar_sync();
    kb.fence_proxy_async_shared_cta();
    kb.if_then(p_t0, |kb| {
        let q_cta64 = kb.add_u32_imm(q_cta, 64);
        let so1 = kb.add_u32_imm(sq_base, TILE_64X64_B);
        let so2 = kb.add_u32_imm(sq_base, 2 * TILE_64X64_B);
        let so3 = kb.add_u32_imm(sq_base, 3 * TILE_64X64_B);
        tmap_o
            .store_s2g(kb, &[c0, q_cta, h_q, batch], sq_base)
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

    let spec = flash_attention_gqa_spec("flash_attention_gqa_mma");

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
        entry: "k_flash_attention_gqa_mma".to_string(),
        target_sm: "sm_120a".to_string(),
        cuda_minor_version: 0,
        block: [384, 1, 1],
        grid: ["H_q".into(), "B".into(), "cdiv(S, 128)".into()],
        static_smem_bytes,
        dynamic_smem_bytes,
        max_smem_limit: SM120_MAX_SMEM_BYTES,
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
        name: "flash_attention_gqa_mma",
        target_sm: "sm_120a",
        ptx,
        spec,
        launch,
    }
}
