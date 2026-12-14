#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::process::Command;

use verikernel::hw_numerics::{bf16_to_f32, f32_to_bf16_rn};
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
use verikernel_core::fast_prove::fast_is_proved;
use verikernel_core::ir::ArithObligation;
use verikernel_core::linear::VarIntervalBound;

fn assert_ptxas_sm90a_zero_spill(name: &str, ptx: &str) {
    let ver_out = Command::new("ptxas")
        .arg("--version")
        .output()
        .expect("ptxas must be installed in verification container for sm_90a compile check");
    assert!(ver_out.status.success(), "ptxas --version failed");

    let tmp_dir =
        std::env::temp_dir().join(format!("vk_scalable_ptxas_{}_{}", std::process::id(), name));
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

fn emit_gmma_desc_xor32b(out: &mut String, dst_rd: &str, smem_r: &str, tag: &str) {
    // Canonical Hopper GMMA descriptor: lbo=16B, sbo=256B (8 * 32B), layout_type=3 (Xor32B).
    let upper: u64 = ((16u64 >> 4) << 16) | ((256u64 >> 4) << 32) | (3u64 << 62);
    let _ = writeln!(out, "    shr.u32 %r_gsh_{tag}, {smem_r}, 4;");
    let _ = writeln!(out, "    and.b32 %r_glo_{tag}, %r_gsh_{tag}, 0x3fff;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd_glo_{tag}, %r_glo_{tag};");
    let _ = writeln!(out, "    or.b64 {dst_rd}, %rd_glo_{tag}, 0x{upper:016x};");
}

fn emit_stmatrix_epilogue_64x64(
    out: &mut String,
    tag: &str,
    d_prefix: &str,
    dst_sym: &str,
    wg_warp_reg: &str,
    lane_reg: &str,
) {
    let _ = writeln!(out, "    mov.u32 %r_ec_{tag}, {dst_sym};");
    let _ = writeln!(out, "    and.b32 %r_lr8_{tag}, {lane_reg}, 7;");
    let _ = writeln!(out, "    shr.u32 %r_lm_{tag}, {lane_reg}, 3;");
    let _ = writeln!(out, "    and.b32 %r_lmr_{tag}, %r_lm_{tag}, 1;");
    let _ = writeln!(out, "    shr.u32 %r_lmc_{tag}, %r_lm_{tag}, 1;");
    let _ = writeln!(
        out,
        "    mad.lo.u32 %r_riw_{tag}, %r_lmr_{tag}, 8, %r_lr8_{tag};"
    );
    let _ = writeln!(
        out,
        "    mad.lo.u32 %r_wrow_{tag}, {wg_warp_reg}, 16, %r_riw_{tag};"
    );
    let _ = writeln!(out, "    mul.lo.u32 %r_rbyte_{tag}, %r_wrow_{tag}, 128;");
    let _ = writeln!(out, "    mul.lo.u32 %r_cbyte_{tag}, %r_lmc_{tag}, 16;");
    let _ = writeln!(
        out,
        "    add.u32 %r_offc_{tag}, %r_rbyte_{tag}, %r_cbyte_{tag};"
    );
    let _ = writeln!(
        out,
        "    add.u32 %r_stbase_{tag}, %r_ec_{tag}, %r_offc_{tag};"
    );
    let _ = writeln!(out, "    and.b32 %r_swzb_{tag}, %r_wrow_{tag}, 7;");
    let _ = writeln!(out, "    shl.b32 %r_swz_{tag}, %r_swzb_{tag}, 4;");
    for strip in 0..4usize {
        for p in 0..4usize {
            let lo = strip * 8 + p * 2;
            let hi = lo + 1;
            let _ = writeln!(
                out,
                "    cvt.rn.bf16x2.f32 %r_pk_{tag}_{strip}_{p}, %{d_prefix}{hi}, %{d_prefix}{lo};"
            );
        }
        let unswz = if strip == 0 {
            format!("%r_stbase_{tag}")
        } else {
            let tmp = format!("%r_unswz_{tag}_{strip}");
            let _ = writeln!(out, "    add.u32 {tmp}, %r_stbase_{tag}, {};", strip * 32);
            tmp
        };
        let addr = format!("%r_saddr_{tag}_{strip}");
        let _ = writeln!(out, "    xor.b32 {addr}, {unswz}, %r_swz_{tag};");
        let _ = writeln!(
            out,
            "    stmatrix.sync.aligned.m8n8.x4.shared.b16 [{addr}], {{%r_pk_{tag}_{strip}_0, %r_pk_{tag}_{strip}_1, %r_pk_{tag}_{strip}_2, %r_pk_{tag}_{strip}_3}};"
        );
    }
}

/// Builds a 3-warpgroup (384-thread) Hopper `sm_90a` `128x128` BF16 `wgmma` GEMM with:
/// - WG0 (`setmaxnreg.dec 40`): TMA producer over a 3-stage cyclic `mbarrier` ring (`K` symbolic)
/// - WG1 & WG2 (`setmaxnreg.inc 168`): `wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16`
///   consumers cooperatively tiling `128x128` into four `64x64` sub-tiles
/// - `stmatrix.sync.aligned.m8n8.x4.shared.b16` (`Xor128B`) + 4 TMA S2G `64x64` stores
fn build_three_wg_looped_ring_gemm_ptx(
    empty_init_arrivals: u32,
    premature_empty_arrive: bool,
    omit_consumer_parity_toggle: bool,
) -> String {
    let mut out = String::new();
    out.push_str(".version 8.7\n.target sm_90a\n.address_size 64\n\n");
    out.push_str(
        ".visible .entry k_three_wg_ring_gemm(\n\
         \t.param .align 64 .b8 tmap_a[128],\n\
         \t.param .align 64 .b8 tmap_b[128],\n\
         \t.param .align 64 .b8 tmap_c[128],\n\
         \t.param .u32 k_dim\n\
         )\n{\n",
    );
    // 3 stages x 4096B (A_top 2048B + A_bot 2048B) = 12288B
    // 3 stages x 4096B (B_left 2048B + B_right 2048B) = 12288B
    // 4 epilogue 64x64 bf16 tiles = 4 x 8192B = 32768B
    // 3 full_mb + 3 empty_mb = 48B (total 57392B < 98304B)
    out.push_str("    .shared .align 128 .b8 s_a[12288];\n");
    out.push_str("    .shared .align 128 .b8 s_b[12288];\n");
    out.push_str("    .shared .align 128 .b8 s_c0[8192];\n");
    out.push_str("    .shared .align 128 .b8 s_c1[8192];\n");
    out.push_str("    .shared .align 128 .b8 s_c2[8192];\n");
    out.push_str("    .shared .align 128 .b8 s_c3[8192];\n");
    out.push_str("    .shared .align 16 .b64 full_mb[3];\n");
    out.push_str("    .shared .align 16 .b64 empty_mb[3];\n");

    // Register declarations.
    out.push_str("    .reg .pred %p_t0, %p_wg0, %p_wg1, %p_loop, %p_wait, %p_wrap;\n");
    out.push_str("    .reg .b32 %r_tid, %r_lane, %r_wid, %r_wg, %r_wgw, %r_kdim, %r_c0, %r_c64;\n");
    out.push_str("    .reg .b32 %r_fmb_base, %r_emb_base, %r_sa_base, %r_sb_base;\n");
    out.push_str("    .reg .b32 %r_fmb0, %r_fmb1, %r_fmb2, %r_emb0, %r_emb1, %r_emb2;\n");
    out.push_str(
        "    .reg .b32 %r_k, %r_st, %r_par, %r_snext, %r_pflip, %r_mboff, %r_aoff, %r_boff;\n",
    );
    out.push_str("    .reg .b32 %r_fmb_cur, %r_emb_cur, %r_sa_top, %r_sa_bot, %r_sb_l, %r_sb_r;\n");
    out.push_str("    .reg .b32 %r_sc0, %r_sc1, %r_sc2, %r_sc3;\n");
    out.push_str("    .reg .b64 %rd_ta, %rd_tb, %rd_tc, %rd_da, %rd_dbl, %rd_dbr;\n");

    for tag in ["g1a", "g1bl", "g1br", "g2a", "g2bl", "g2br"] {
        let _ = writeln!(out, "    .reg .b32 %r_gsh_{tag}, %r_glo_{tag};");
        let _ = writeln!(out, "    .reg .b64 %rd_glo_{tag};");
    }
    for tag in ["c0", "c1", "c2", "c3"] {
        let _ = writeln!(
            out,
            "    .reg .b32 %r_ec_{tag}, %r_lr8_{tag}, %r_lm_{tag}, %r_lmr_{tag}, %r_lmc_{tag}, %r_riw_{tag}, %r_wrow_{tag}, %r_rbyte_{tag}, %r_cbyte_{tag}, %r_offc_{tag}, %r_stbase_{tag}, %r_swzb_{tag}, %r_swz_{tag};"
        );
        for strip in 0..4usize {
            if strip > 0 {
                let _ = writeln!(out, "    .reg .b32 %r_unswz_{tag}_{strip};");
            }
            let _ = writeln!(
                out,
                "    .reg .b32 %r_saddr_{tag}_{strip}, %r_pk_{tag}_{strip}_0, %r_pk_{tag}_{strip}_1, %r_pk_{tag}_{strip}_2, %r_pk_{tag}_{strip}_3;"
            );
        }
    }
    out.push_str("    .reg .f32 %fl<32>, %fr<32>;\n");

    // Parameter & coordinate setup.
    out.push_str("    cvta.param.u64 %rd_ta, tmap_a;\n");
    out.push_str("    cvta.param.u64 %rd_tb, tmap_b;\n");
    out.push_str("    cvta.param.u64 %rd_tc, tmap_c;\n");
    out.push_str("    ld.param.u32 %r_kdim, [k_dim];\n");
    out.push_str("    mov.u32 %r_tid, %tid.x;\n");
    out.push_str("    mov.u32 %r_lane, %laneid;\n");
    out.push_str("    shr.u32 %r_wid, %r_tid, 5;\n");
    out.push_str("    shr.u32 %r_wg, %r_tid, 7;\n");
    out.push_str("    and.b32 %r_wgw, %r_wid, 3;\n");
    out.push_str("    mov.u32 %r_c0, 0;\n");
    out.push_str("    mov.u32 %r_c64, 64;\n");
    out.push_str("    mov.u32 %r_fmb_base, full_mb;\n");
    out.push_str("    mov.u32 %r_emb_base, empty_mb;\n");
    out.push_str("    mov.u32 %r_sa_base, s_a;\n");
    out.push_str("    mov.u32 %r_sb_base, s_b;\n");
    out.push_str("    setp.eq.u32 %p_t0, %r_tid, 0;\n");

    // Initialize 3 full + 3 empty mbarriers on thread 0.
    out.push_str("    @!%p_t0 bra L_AFTER_INIT;\n");
    out.push_str("    mov.u32 %r_fmb0, %r_fmb_base;\n");
    out.push_str("    add.u32 %r_fmb1, %r_fmb_base, 8;\n");
    out.push_str("    add.u32 %r_fmb2, %r_fmb_base, 16;\n");
    out.push_str("    mov.u32 %r_emb0, %r_emb_base;\n");
    out.push_str("    add.u32 %r_emb1, %r_emb_base, 8;\n");
    out.push_str("    add.u32 %r_emb2, %r_emb_base, 16;\n");
    out.push_str("    mbarrier.init.shared::cta.b64 [%r_fmb0], 1;\n");
    out.push_str("    mbarrier.init.shared::cta.b64 [%r_fmb1], 1;\n");
    out.push_str("    mbarrier.init.shared::cta.b64 [%r_fmb2], 1;\n");
    let _ = writeln!(
        out,
        "    mbarrier.init.shared::cta.b64 [%r_emb0], {empty_init_arrivals};"
    );
    let _ = writeln!(
        out,
        "    mbarrier.init.shared::cta.b64 [%r_emb1], {empty_init_arrivals};"
    );
    let _ = writeln!(
        out,
        "    mbarrier.init.shared::cta.b64 [%r_emb2], {empty_init_arrivals};"
    );
    out.push_str("    fence.mbarrier_init.release.cluster;\n");
    out.push_str("L_AFTER_INIT:\n");
    out.push_str("    bar.sync 0;\n");

    // Warpgroup split: WG0 = producer, WG1 = consumer top (rows 0..64), WG2 = consumer bot (rows 64..128).
    out.push_str("    setp.eq.u32 %p_wg0, %r_wg, 0;\n");
    out.push_str("    @!%p_wg0 bra L_CONSUMERS;\n");

    // --- WG0: TMA producer ---
    out.push_str("    setmaxnreg.dec.sync.aligned.u32 40;\n");
    out.push_str("    mov.u32 %r_k, 0;\n");
    out.push_str("    mov.u32 %r_st, 0;\n");
    out.push_str("    mov.u32 %r_par, 1;\n");
    out.push_str("L_PROD_LOOP:\n");
    out.push_str("    setp.lt.u32 %p_loop, %r_k, %r_kdim;\n");
    out.push_str("    @!%p_loop bra L_PROD_DONE;\n");
    out.push_str("    shl.b32 %r_mboff, %r_st, 3;\n");
    out.push_str("    add.u32 %r_fmb_cur, %r_fmb_base, %r_mboff;\n");
    out.push_str("    add.u32 %r_emb_cur, %r_emb_base, %r_mboff;\n");
    out.push_str("L_PROD_WAIT:\n");
    out.push_str("    mbarrier.try_wait.parity.shared::cta.b64 %p_wait, [%r_emb_cur], %r_par;\n");
    out.push_str("    @!%p_wait bra L_PROD_WAIT;\n");
    out.push_str("    @!%p_t0 bra L_PROD_STEP;\n");
    out.push_str("    shl.b32 %r_aoff, %r_st, 12;\n");
    out.push_str("    add.u32 %r_sa_top, %r_sa_base, %r_aoff;\n");
    out.push_str("    add.u32 %r_sa_bot, %r_sa_top, 2048;\n");
    out.push_str("    shl.b32 %r_boff, %r_st, 12;\n");
    out.push_str("    add.u32 %r_sb_l, %r_sb_base, %r_boff;\n");
    out.push_str("    add.u32 %r_sb_r, %r_sb_l, 2048;\n");
    out.push_str("    mbarrier.arrive.expect_tx.shared::cta.b64 _, [%r_fmb_cur], 8192;\n");
    out.push_str(
        "    cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%r_sa_top], [%rd_ta, {%r_k, %r_c0}], [%r_fmb_cur];\n",
    );
    out.push_str(
        "    cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%r_sa_bot], [%rd_ta, {%r_k, %r_c64}], [%r_fmb_cur];\n",
    );
    out.push_str(
        "    cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%r_sb_l], [%rd_tb, {%r_k, %r_c0}], [%r_fmb_cur];\n",
    );
    out.push_str(
        "    cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%r_sb_r], [%rd_tb, {%r_k, %r_c64}], [%r_fmb_cur];\n",
    );
    out.push_str("L_PROD_STEP:\n");
    out.push_str("    add.u32 %r_k, %r_k, 16;\n");
    out.push_str("    add.u32 %r_snext, %r_st, 1;\n");
    out.push_str("    setp.eq.u32 %p_wrap, %r_snext, 3;\n");
    out.push_str("    xor.b32 %r_pflip, %r_par, 1;\n");
    out.push_str("    selp.u32 %r_par, %r_pflip, %r_par, %p_wrap;\n");
    out.push_str("    selp.u32 %r_st, 0, %r_snext, %p_wrap;\n");
    out.push_str("    bra L_PROD_LOOP;\n");
    out.push_str("L_PROD_DONE:\n");
    out.push_str("    bra L_EPILOGUE_SYNC;\n");

    // --- WG1 & WG2: Consumers ---
    out.push_str("L_CONSUMERS:\n");
    out.push_str("    setp.eq.u32 %p_wg1, %r_wg, 1;\n");
    out.push_str("    @!%p_wg1 bra L_WG2;\n");

    // Helper closure for emitting a consumer warpgroup (WG1 or WG2).
    let emit_consumer = |out: &mut String,
                         lbl: &str,
                         use_bot_a: bool,
                         gtag_a: &str,
                         gtag_bl: &str,
                         gtag_br: &str,
                         c_left_sym: &str,
                         c_left_tag: &str,
                         c_right_sym: &str,
                         c_right_tag: &str| {
        out.push_str("    setmaxnreg.inc.sync.aligned.u32 168;\n");
        for i in 0..32 {
            let _ = writeln!(out, "    mov.f32 %fl{i}, 0f00000000;");
            let _ = writeln!(out, "    mov.f32 %fr{i}, 0f00000000;");
        }
        out.push_str("    mov.u32 %r_k, 0;\n");
        out.push_str("    mov.u32 %r_st, 0;\n");
        out.push_str("    mov.u32 %r_par, 0;\n");
        let _ = writeln!(out, "L_{lbl}_LOOP:");
        out.push_str("    setp.lt.u32 %p_loop, %r_k, %r_kdim;\n");
        let _ = writeln!(out, "    @!%p_loop bra L_{lbl}_DONE;");
        out.push_str("    shl.b32 %r_mboff, %r_st, 3;\n");
        out.push_str("    add.u32 %r_fmb_cur, %r_fmb_base, %r_mboff;\n");
        out.push_str("    add.u32 %r_emb_cur, %r_emb_base, %r_mboff;\n");
        let _ = writeln!(out, "L_{lbl}_WAIT:");
        out.push_str(
            "    mbarrier.try_wait.parity.shared::cta.b64 %p_wait, [%r_fmb_cur], %r_par;\n",
        );
        let _ = writeln!(out, "    @!%p_wait bra L_{lbl}_WAIT;");
        out.push_str("    shl.b32 %r_aoff, %r_st, 12;\n");
        out.push_str("    add.u32 %r_sa_top, %r_sa_base, %r_aoff;\n");
        let a_reg = if use_bot_a {
            out.push_str("    add.u32 %r_sa_bot, %r_sa_top, 2048;\n");
            "%r_sa_bot"
        } else {
            "%r_sa_top"
        };
        out.push_str("    shl.b32 %r_boff, %r_st, 12;\n");
        out.push_str("    add.u32 %r_sb_l, %r_sb_base, %r_boff;\n");
        out.push_str("    add.u32 %r_sb_r, %r_sb_l, 2048;\n");
        emit_gmma_desc_xor32b(out, "%rd_da", a_reg, gtag_a);
        emit_gmma_desc_xor32b(out, "%rd_dbl", "%r_sb_l", gtag_bl);
        emit_gmma_desc_xor32b(out, "%rd_dbr", "%r_sb_r", gtag_br);

        let dl_regs: String = (0..32)
            .map(|i| format!("%fl{i}"))
            .collect::<Vec<_>>()
            .join(", ");
        let dr_regs: String = (0..32)
            .map(|i| format!("%fr{i}"))
            .collect::<Vec<_>>()
            .join(", ");
        out.push_str("    wgmma.fence.sync.aligned;\n");
        let _ = writeln!(
            out,
            "    wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {{{dl_regs}}}, %rd_da, %rd_dbl, 1, 1, 1, 0, 0;"
        );
        let _ = writeln!(
            out,
            "    wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {{{dr_regs}}}, %rd_da, %rd_dbr, 1, 1, 1, 0, 0;"
        );
        out.push_str("    wgmma.commit_group.sync.aligned;\n");
        if premature_empty_arrive {
            out.push_str("    mbarrier.arrive.shared::cta.b64 _, [%r_emb_cur];\n");
            out.push_str("    wgmma.wait_group.sync.aligned 0;\n");
        } else {
            out.push_str("    wgmma.wait_group.sync.aligned 0;\n");
            out.push_str("    mbarrier.arrive.shared::cta.b64 _, [%r_emb_cur];\n");
        }
        out.push_str("    add.u32 %r_k, %r_k, 16;\n");
        out.push_str("    add.u32 %r_snext, %r_st, 1;\n");
        out.push_str("    setp.eq.u32 %p_wrap, %r_snext, 3;\n");
        if !omit_consumer_parity_toggle {
            out.push_str("    xor.b32 %r_pflip, %r_par, 1;\n");
            out.push_str("    selp.u32 %r_par, %r_pflip, %r_par, %p_wrap;\n");
        }
        out.push_str("    selp.u32 %r_st, 0, %r_snext, %p_wrap;\n");
        let _ = writeln!(out, "    bra L_{lbl}_LOOP;");
        let _ = writeln!(out, "L_{lbl}_DONE:");
        emit_stmatrix_epilogue_64x64(out, c_left_tag, "fl", c_left_sym, "%r_wgw", "%r_lane");
        emit_stmatrix_epilogue_64x64(out, c_right_tag, "fr", c_right_sym, "%r_wgw", "%r_lane");
    };

    emit_consumer(
        &mut out, "WG1", false, "g1a", "g1bl", "g1br", "s_c0", "c0", "s_c1", "c1",
    );
    out.push_str("    bra L_EPILOGUE_SYNC;\n");
    out.push_str("L_WG2:\n");
    emit_consumer(
        &mut out, "WG2", true, "g2a", "g2bl", "g2br", "s_c2", "c2", "s_c3", "c3",
    );

    // Epilogue TMA S2G stores across all 4 quadrants of the 128x128 output tile.
    out.push_str("L_EPILOGUE_SYNC:\n");
    out.push_str("    bar.sync 0;\n");
    out.push_str("    fence.proxy.async.shared::cta;\n");
    out.push_str("    @!%p_t0 bra L_DONE;\n");
    out.push_str("    mov.u32 %r_sc0, s_c0;\n");
    out.push_str("    mov.u32 %r_sc1, s_c1;\n");
    out.push_str("    mov.u32 %r_sc2, s_c2;\n");
    out.push_str("    mov.u32 %r_sc3, s_c3;\n");
    out.push_str(
        "    cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group [%rd_tc, {%r_c0, %r_c0}], [%r_sc0];\n",
    );
    out.push_str(
        "    cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group [%rd_tc, {%r_c64, %r_c0}], [%r_sc1];\n",
    );
    out.push_str(
        "    cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group [%rd_tc, {%r_c0, %r_c64}], [%r_sc2];\n",
    );
    out.push_str(
        "    cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group [%rd_tc, {%r_c64, %r_c64}], [%r_sc3];\n",
    );
    out.push_str("    cp.async.bulk.commit_group;\n");
    out.push_str("    cp.async.bulk.wait_group 0;\n");
    out.push_str("L_DONE:\n");
    out.push_str("    ret;\n}\n");
    out
}

fn three_wg_gemm_spec_and_launch() -> (OpSpec, LaunchBinding) {
    let mut dims = BTreeMap::new();
    dims.insert(
        "M".to_string(),
        DimBound {
            min: Some(128),
            max: Some(128),
            eq: Some(128),
            multiple_of: None,
        },
    );
    dims.insert(
        "N".to_string(),
        DimBound {
            min: Some(128),
            max: Some(128),
            eq: Some(128),
            multiple_of: None,
        },
    );
    dims.insert(
        "K".to_string(),
        DimBound {
            min: Some(48),
            max: Some(128),
            eq: None,
            multiple_of: Some(16),
        },
    );
    let spec = OpSpec {
        op_name: "three_wg_looped_ring_gemm_bf16".to_string(),
        dims,
        params: vec![
            ParamSpec::Buffer {
                name: "a".to_string(),
                dtype: SpecDType::Bf16,
                shape: vec!["M".to_string(), "K".to_string()],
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
                name: "b".to_string(),
                dtype: SpecDType::Bf16,
                shape: vec!["N".to_string(), "K".to_string()],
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
                name: "c".to_string(),
                dtype: SpecDType::Bf16,
                shape: vec!["M".to_string(), "N".to_string()],
                access: BufferAccess::Out,
                null_slot_protected: false,
                elem_invariant: None,
                value_range: None,
                tolerance: Some(ErrorTolerance {
                    abs_tol: 2.0,
                    rel_tol: 0.0,
                    scale: Default::default(),
                }),
            },
            ParamSpec::Scalar {
                name: "k_dim".to_string(),
                dtype: SpecDType::U32,
                binds_dim: Some("K".to_string()),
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

    let tmap_2d = |buf: &str, box_k: u32, box_m: u32, swizzle: TensorMapSwizzle| TensorMapBinding {
        buffer: buf.to_string(),
        box_dims: vec![box_k, box_m],
        elem_strides: vec![1, 1],
        swizzle,
        interleave: TensorMapInterleave::None,
        oob_fill: TensorMapOobFill::Zero,
    };
    let mut tensor_maps = BTreeMap::new();
    tensor_maps.insert("tmap_a".into(), tmap_2d("a", 16, 64, TensorMapSwizzle::B32));
    tensor_maps.insert("tmap_b".into(), tmap_2d("b", 16, 64, TensorMapSwizzle::B32));
    tensor_maps.insert(
        "tmap_c".into(),
        tmap_2d("c", 64, 64, TensorMapSwizzle::B128),
    );

    let launch = LaunchBinding {
        entry: "k_three_wg_ring_gemm".to_string(),
        target_sm: "sm_90a".to_string(),
        cuda_minor_version: 0,
        block: [384, 1, 1],
        grid: ["1".into(), "1".into(), "1".into()],
        static_smem_bytes: 57_472,
        dynamic_smem_bytes: 0,
        max_smem_limit: 98_304,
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
    (spec, launch)
}

fn synth_bf16_bytes(len: usize, seed: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(len * 2);
    for i in 0..len {
        let v = (((i * 7 + seed * 13) % 9) as f32 - 4.0) * 0.125;
        out.extend_from_slice(&f32_to_bf16_rn(v).to_le_bytes());
    }
    out
}

#[test]
fn hopper_three_warpgroup_looped_mbarrier_ring_gemm_e2e() {
    let ptx = build_three_wg_looped_ring_gemm_ptx(256, false, false);
    assert_ptxas_sm90a_zero_spill("three_wg_looped_ring_gemm", &ptx);

    let (spec, launch) = three_wg_gemm_spec_and_launch();
    let mut cfg = VerifyConfig::all_domains(SolverMode::Dual);
    cfg.timeout_ms = 15_000;
    let report = verify_ptx(&ptx, &spec, &launch, &cfg);
    if report.verdict != Verdict::Pass {
        let lines: Vec<&str> = ptx.lines().collect();
        let diag_line = report
            .failures
            .first()
            .map(|f| f.line as usize)
            .unwrap_or(0);
        let ctx_start = diag_line.saturating_sub(6);
        let ctx_end = (diag_line + 6).min(lines.len());
        let snippet: String = (ctx_start..ctx_end)
            .map(|i| format!("{:>4}: {}", i + 1, lines[i]))
            .collect::<Vec<_>>()
            .join("\n");
        panic!(
            "3-WG looped 3-stage ring GEMM must pass all 5 domains under Dual SMT:\nfailures={:#?}\nsnippet around line {diag_line}:\n{snippet}",
            report.failures
        );
    }

    // Concrete simulation with K = 64 (4 trips > 3 stages) exercising ring wraparound parity!
    let k_val = 64usize;
    let mut buffers = BTreeMap::new();
    buffers.insert("a".into(), synth_bf16_bytes(128 * k_val, 3));
    buffers.insert("b".into(), synth_bf16_bytes(128 * k_val, 5));
    buffers.insert("c".into(), vec![0u8; 128 * 128 * 2]);
    let mut dims = BTreeMap::new();
    dims.insert("M".into(), 128);
    dims.insert("N".into(), 128);
    dims.insert("K".into(), k_val);
    let mut scalars_u64 = BTreeMap::new();
    scalars_u64.insert("k_dim".into(), k_val as u64);

    let expected = eval_op_spec_encoded(
        &spec,
        &ConcreteInputs {
            dims: dims.clone(),
            raw_buffers: buffers.clone(),
            scalars_f64: BTreeMap::new(),
            scalars_u64: scalars_u64.clone(),
        },
    )
    .expect("eval_op_spec_encoded");
    let exp_bytes = expected.get("c").expect("expected c");

    let sim_cfg = SimConfig {
        grid: [1, 1, 1],
        block: launch.block,
        cluster_ctas: 1,
        smem_bytes: 98_304,
        buffers,
        scalars: scalars_u64,
        max_steps_per_cta: 20_000_000,
        ..Default::default()
    };
    let module = parse_ptx(&ptx).expect("parse 3-WG ring GEMM PTX");
    let sim_res =
        simulate_grid_with_spec(&module, &spec, &launch, &dims, &sim_cfg).expect("sim 3-WG GEMM");
    let got_bytes = sim_res.buffers.get("c").expect("sim c");
    assert_eq!(got_bytes.len(), exp_bytes.len(), "output byte length");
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
            diff <= 0.125,
            "3-WG ring GEMM element[{idx}] mismatch sim={gf} vs spec={ef} (diff={diff})"
        );
    }
}

#[test]
fn unrolled_128_store_kernel_fast_prove_discharges_over_90_percent() {
    let mut ptx = String::new();
    ptx.push_str(".version 8.7\n.target sm_120a\n.address_size 64\n");
    ptx.push_str(".visible .entry k_unrolled_128(.param .u64 x, .param .u64 y)\n{\n");
    ptx.push_str("    .reg .b32 %r_tid, %r_base;\n");
    ptx.push_str("    .reg .b64 %rd_x, %rd_y, %rd_off, %rd_px, %rd_py;\n");
    ptx.push_str("    .reg .f32 %f_v, %f_neg;\n");
    ptx.push_str("    ld.param.u64 %rd_x, [x];\n");
    ptx.push_str("    ld.param.u64 %rd_y, [y];\n");
    ptx.push_str("    mov.u32 %r_tid, %tid.x;\n");
    ptx.push_str("    mul.wide.u32 %rd_off, %r_tid, 4;\n");
    ptx.push_str("    add.u64 %rd_px, %rd_x, %rd_off;\n");
    ptx.push_str("    add.u64 %rd_py, %rd_y, %rd_off;\n");
    for i in 0..128u32 {
        let byte_off = i * 32 * 4;
        let _ = writeln!(
            out_line_fmt(&mut ptx),
            "    ld.global.f32 %f_v, [%rd_px+{byte_off}];"
        );
        let _ = writeln!(out_line_fmt(&mut ptx), "    neg.f32 %f_neg, %f_v;");
        let _ = writeln!(
            out_line_fmt(&mut ptx),
            "    st.global.f32 [%rd_py+{byte_off}], %f_neg;"
        );
    }
    ptx.push_str("    ret;\n}\n");

    let mut dims = BTreeMap::new();
    dims.insert(
        "N".to_string(),
        DimBound {
            min: Some(4096),
            max: Some(4096),
            eq: Some(4096),
            multiple_of: None,
        },
    );
    let spec = OpSpec {
        op_name: "unrolled_128_neg_f32".to_string(),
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
                    min: -10.0,
                    max: 10.0,
                }),
                tolerance: None,
            },
            ParamSpec::Buffer {
                name: "y".to_string(),
                dtype: SpecDType::F32,
                shape: vec!["N".to_string()],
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
            out: "y".to_string(),
            func: PointwiseOp::Neg,
            inputs: vec!["x".to_string()],
            const_f64: None,
        }],
    };
    let launch = LaunchBinding {
        entry: "k_unrolled_128".to_string(),
        target_sm: "sm_120a".to_string(),
        cuda_minor_version: 130,
        block: [32, 1, 1],
        grid: ["1".into(), "1".into(), "1".into()],
        static_smem_bytes: 0,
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

    let module = parse_ptx(&ptx).expect("parse 128-store PTX");
    let lowered = lower_entry_to_core(&module, &spec, &launch).expect("lower 128-store PTX");
    let obligations =
        emit_verified_obligations(&lowered.core_prog, &lowered.launch_contract).expect("emit obs");
    let var_bounds: Vec<VarIntervalBound> = lowered
        .var_table
        .all()
        .iter()
        .filter_map(|v| {
            Some(VarIntervalBound {
                var_id: v.id,
                scope: v.scope(),
                lo: v.min_val?,
                hi: v.max_val?,
            })
        })
        .collect();
    let region_limits: Vec<(u32, u32)> = lowered
        .region_limits
        .iter()
        .map(|(&k, &v)| (k, v))
        .collect();

    let mut single_thread_bounds = 0usize;
    let mut fast_proved_bounds = 0usize;
    for ob in &obligations {
        if matches!(
            ob,
            ArithObligation::GlobalInBounds { .. }
                | ArithObligation::SharedInBounds { .. }
                | ArithObligation::Int32NoOverflow { .. }
        ) {
            single_thread_bounds += 1;
            if fast_is_proved(ob, &var_bounds, &region_limits) {
                fast_proved_bounds += 1;
            }
        }
    }
    assert!(
        single_thread_bounds >= 256,
        "expected >= 256 single-thread bounds obligations, got {single_thread_bounds}"
    );
    assert!(
        fast_proved_bounds * 100 >= single_thread_bounds * 90,
        "expected fast_is_proved to discharge >= 90% of single-thread bounds ({fast_proved_bounds}/{single_thread_bounds})"
    );

    let report = verify_ptx(
        &ptx,
        &spec,
        &launch,
        &VerifyConfig::all_domains(SolverMode::Dual),
    );
    assert_eq!(
        report.verdict,
        Verdict::Pass,
        "128-store unrolled kernel must pass all 5 domains under Dual SMT: {:#?}",
        report.failures
    );
}

fn out_line_fmt(s: &mut String) -> &mut String {
    s
}

#[test]
fn three_wg_looped_ring_negative_sync_soundness_gates() {
    let (spec, launch) = three_wg_gemm_spec_and_launch();
    let cfg = VerifyConfig::with_domains(
        SolverMode::Dual,
        [Domain::Contract, Domain::Memory, Domain::Sync],
    );

    let cases = [
        (
            "wrong_empty_mb_arrival_count_128_vs_256",
            build_three_wg_looped_ring_gemm_ptx(128, false, false),
        ),
        (
            "premature_empty_mb_arrive_before_wgmma_wait_group",
            build_three_wg_looped_ring_gemm_ptx(256, true, false),
        ),
        (
            "missing_wraparound_parity_toggle",
            build_three_wg_looped_ring_gemm_ptx(256, false, true),
        ),
    ];

    for (label, bad_ptx) in cases {
        let report = verify_ptx(&bad_ptx, &spec, &launch, &cfg);
        assert_eq!(
            report.verdict,
            Verdict::Fail,
            "negative gate `{label}` must FAIL, got {report:#?}"
        );
        assert_eq!(
            report.domain_status(Domain::Sync),
            DomainStatus::Fail,
            "negative gate `{label}` must fail in Domain::Sync, got {report:#?}"
        );
    }

    // Negative gate 4: mismatched producer vs consumer loop bounds (`K - 16` vs `K`) reusing the
    // same 3-stage mbarrier ring MUST NOT unify stage/IV variables and must fail closed.
    let valid_ptx = build_three_wg_looped_ring_gemm_ptx(256, false, false);
    let mismatched_bound_ptx = valid_ptx.replacen(
        "L_PROD_LOOP:\n    setp.lt.u32 %p_loop, %r_k, %r_kdim;",
        "    sub.u32 %r_kdim, %r_kdim, 16;\nL_PROD_LOOP:\n    setp.lt.u32 %p_loop, %r_k, %r_kdim;",
        1,
    );
    assert_ne!(mismatched_bound_ptx, valid_ptx);
    let mut mem_cfg = cfg.clone();
    mem_cfg.timeout_ms = 15_000;
    let mis_rep = verify_ptx(&mismatched_bound_ptx, &spec, &launch, &mem_cfg);
    assert_eq!(
        mis_rep.verdict,
        Verdict::Fail,
        "mismatched producer/consumer ring loop bounds must fail closed, got {mis_rep:#?}"
    );
}
