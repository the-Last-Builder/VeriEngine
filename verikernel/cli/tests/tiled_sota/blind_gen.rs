//! Blind generalization tests exercising non-canonical shapes, ranks,
//! reordered buffer IDs, `Expr::Reduce(Sum)`, scaled epilogues, symbolic
//! reduction extents, and sliding-window online reductions with zero
//! checker edits.

use verikernel::{SwizzleKind, TargetArch};
use verimath::{CoreDy, Storage};

use super::gemm_mma::{MmaFault, MmaGemmCfg, MmaLoadOrder, build_mma_gemm};
use super::gemm_wgmma::{ProducerOrder, WgmmaFault, WgmmaGemmCfg, build_wgmma_gemm};
use super::online_gqa::{MdOnlineGqaCfg, OnlineFault, build_md_online_gqa};
use super::{ContractionSpecCfg, DimCfg, OnlineGqaSpecCfg, OnlineMask, verify_pass_timed};

#[test]
fn blind_gen_3d_batched_reordered_reduce_sum_scaled_sym_k_wgmma_sm90a() {
    let spec = ContractionSpecCfg {
        batch: Some(DimCfg::Const(4)),
        m: DimCfg::Const(128),
        n: DimCfg::Const(64),
        k: DimCfg::Sym {
            dim_id: 0,
            min: 64,
            max: 256,
            multiple_of: 64,
        },
        scalar_dim_id: Some(0),
        lhs_buf: 2,
        rhs_buf: 1,
        out_buf: 0,
        out_dtype: Storage::Bf16,
        use_reduce_sum: true,
        epilogue_scale: Some(CoreDy { m: 1, e: -2 }), // 0.25
        input_bound: CoreDy { m: 1, e: 0 },
        abs_tol: CoreDy { m: 1, e: 0 },
    };
    let cfg = WgmmaGemmCfg {
        entry: "blind_3d_reordered_reduce_scaled_wgmma",
        target: TargetArch::Sm90a,
        spec,
        m_val: 128,
        n_val: 64,
        k_val: 256,
        n_dim: 64,
        k_steps: 4,
        stages: 2,
        swizzle_a: SwizzleKind::Xor128B,
        swizzle_b: SwizzleKind::Xor128B,
        swap_grid_xy: false,
        prod_order: ProducerOrder::BTxA,
        maxnreg: None,
        fault: WgmmaFault::None,
    };
    let (s, p, l) = build_wgmma_gemm(cfg);
    let _ = verify_pass_timed(
        "blind_3d_batched_reordered_reduce_sum_scaled_symk_wgmma_sm90a",
        &s,
        &p,
        &l,
    );
}

#[test]
fn blind_gen_3d_batched_reordered_scaled_mma_sm120a() {
    let spec = ContractionSpecCfg {
        batch: Some(DimCfg::Const(2)),
        m: DimCfg::Const(64),
        n: DimCfg::Const(32),
        k: DimCfg::Const(128),
        scalar_dim_id: None,
        lhs_buf: 2,
        rhs_buf: 0,
        out_buf: 1,
        out_dtype: Storage::F32,
        use_reduce_sum: true,
        epilogue_scale: Some(CoreDy { m: 1, e: -1 }), // 0.5
        input_bound: CoreDy { m: 1, e: 0 },
        abs_tol: CoreDy { m: 1, e: 0 },
    };
    let cfg = MmaGemmCfg {
        entry: "blind_3d_reordered_scaled_mma",
        target: TargetArch::Sm120a,
        spec,
        m_val: 64,
        n_val: 32,
        k_val: 128,
        m_panels: 2,
        n_panels: 2,
        k_steps: 2,
        stages: 3,
        swizzle_a: SwizzleKind::Xor64B,
        swizzle_b: SwizzleKind::Xor64B,
        swap_grid_xy: false,
        prod_order: ProducerOrder::BaTx,
        load_order: MmaLoadOrder::BBeforeA,
        maxnreg: None,
        fault: MmaFault::None,
    };
    let (s, p, l) = build_mma_gemm(cfg);
    let _ = verify_pass_timed("blind_3d_batched_reordered_scaled_mma_sm120a", &s, &p, &l);
}

#[test]
fn blind_gen_4d_reordered_sliding_window_gqa_sm120a() {
    let cfg = MdOnlineGqaCfg {
        entry: "blind_4d_reordered_sliding_win_gqa",
        target: TargetArch::Sm120a,
        spec: OnlineGqaSpecCfg {
            batch: DimCfg::Const(2),
            heads: 8,
            kv_heads: 2,
            seq: DimCfg::Const(128),
            seq_scalar_dim: None,
            q_buf: 2,
            k_buf: 3,
            v_buf: 1,
            o_buf: 0,
            out_dtype: Storage::F32,
            mask: OnlineMask::SlidingWindow(32),
            abs_tol: CoreDy { m: 51, e: -10 },
        },
        seq_const: Some(128),
        swap_xy: true,
        bc: 16,
        has_min: false,
        fault: OnlineFault::None,
    };
    let (s, p, l) = build_md_online_gqa(cfg);
    let _ = verify_pass_timed("blind_4d_reordered_sliding_window_gqa_sm120a", &s, &p, &l);
}
