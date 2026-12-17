//! Zero-dependency pure-`std` authoring eDSL for canonical NVIDIA Hopper (`sm_90`/`sm_90a`)
//! and Blackwell (`sm_120a`) PTX kernels.
//!
//! Use `KernelBuilder::finish_with_hints` to retain optional expansion candidates alongside PTX.
//! Both outputs are untrusted and require independent checking.

#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]
#![cfg_attr(
    not(test),
    deny(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::todo,
        clippy::unimplemented,
        clippy::dbg_macro,
        clippy::print_stdout,
    )
)]

mod builder;
mod primitives;

pub use builder::{
    AtomicScope, ExternSmemArena, KernelBuilder, Pred, Reg32, Reg64, RegF32, SmemAlign, SmemRegion,
    SmemSlice, TensorMapHandle,
};
pub use primitives::{Mbarrier, MmaAcc, MmaLaneCoords, SwizzleLayout, SwizzledTile};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extern_smem_arena_and_slices_emit_aligned_addresses() {
        let mut kb = KernelBuilder::new("k_arena");
        let mut arena = ExternSmemArena::declare(&mut kb, "smem");
        assert_eq!(arena.name(), "smem");

        // Idempotent re-declaration with the same name retains max(align); distinct names are
        // preserved rather than silently dropped.
        kb.declare_extern_shared("smem", SmemAlign::B16);
        kb.declare_extern_shared("smem_aux", SmemAlign::B32);

        let s0 = arena.alloc(256, SmemAlign::B128);
        let s1 = arena.alloc(12, SmemAlign::B16);
        let s2 = arena.alloc(8, SmemAlign::B16);
        assert_eq!(s0.offset(), 0);
        assert_eq!(s0.size_bytes(), 256);
        assert_eq!(s1.offset(), 256);
        assert_eq!(s1.size_bytes(), 12);
        assert_eq!(s2.offset(), 272);
        assert_eq!(s2.size_bytes(), 8);
        assert_eq!(arena.total_bytes(), 280);

        let r_base = arena.base_addr(&mut kb);
        let r_s0 = s0.addr(&mut kb);
        let r_s2 = s2.addr(&mut kb);
        let (ptx, static_smem) = kb.finish();

        assert_eq!(static_smem, 0);
        assert!(ptx.contains(".extern .shared .align 128 .b8 smem[];"));
        assert!(ptx.contains(".extern .shared .align 32 .b8 smem_aux[];"));
        assert!(ptx.contains(&format!("mov.u32 {r_base}, smem;")));
        assert!(ptx.contains(&format!("mov.u32 {r_s0}, smem;")));
        assert!(ptx.contains(&format!("add.u32 {r_s2}, %r2, 272;")));
    }

    #[test]
    fn unified_mbarrier_and_tma_methods_emit_canonical_ptx() {
        let mut kb = KernelBuilder::new("k_tma");
        let tmap_in = kb.param_tensor_map("tmap_in");
        let tmap_out = kb.param_tensor_map(String::from("tmap_out"));
        let mut arena = ExternSmemArena::declare(&mut kb, "arena");
        let tile = arena.alloc(256, SmemAlign::B128);
        let mbar_slice = arena.alloc(8, SmemAlign::B16);

        let r_tile = tile.addr(&mut kb);
        let r_mbar = mbar_slice.addr(&mut kb);
        let mbar_dyn = Mbarrier::from_addr(r_mbar);
        let mbar_static = Mbarrier::declare(&mut kb, "mb_static").expect("static barrier");

        let c0 = kb.const_u32(0);
        let c1 = kb.ctaid_x();
        let peer_rank = kb.const_u32(1);
        let v = kb.const_f32(1.0);

        mbar_dyn.init_cta(&mut kb, 1);
        mbar_dyn.expect_tx_cta(&mut kb, tile.size_bytes());
        tmap_in
            .load_g2s(&mut kb, r_tile, &[c0, c1], &mbar_dyn)
            .expect("2D TMA load");
        mbar_dyn.wait_parity(&mut kb, 0);
        mbar_dyn.st_async_f32_to_rank(&mut kb, r_tile, v, peer_rank);

        tmap_in
            .load_g2s(&mut kb, r_tile, &[c0], &mbar_static)
            .expect("1D TMA load");

        // Invalid TMA ranks (0 or > 5) must fail closed without emitting broken PTX.
        assert!(tmap_in.load_g2s(&mut kb, r_tile, &[], &mbar_dyn).is_err());
        assert!(
            tmap_in
                .load_g2s(&mut kb, r_tile, &[c0, c1, c0, c1, c0, c1], &mbar_dyn)
                .is_err()
        );
        assert!(tmap_out.store_s2g(&mut kb, &[], r_tile).is_err());
        assert!(
            tmap_out
                .store_s2g(&mut kb, &[c0, c1, c0, c1, c0, c1], r_tile)
                .is_err()
        );

        kb.fence_proxy_async_shared_cta();
        tmap_out
            .store_s2g(&mut kb, &[c0, c1], r_tile)
            .expect("2D TMA store");
        kb.cp_async_bulk_commit_group();
        kb.cp_async_bulk_wait_group_read(0);
        kb.cp_async_bulk_wait_group(0);

        let (ptx, static_smem) = kb.finish();
        assert_eq!(static_smem, 8);
        assert!(
            ptx.contains(".param .align 64 .b8 tmap_in[128], .param .align 64 .b8 tmap_out[128]")
        );
        assert!(ptx.contains(&format!("cvta.param.u64 {}, tmap_in;", tmap_in.reg())));
        assert!(ptx.contains(&format!("cvta.param.u64 {}, tmap_out;", tmap_out.reg())));
        assert!(ptx.contains(&format!("mbarrier.init.shared::cta.b64 [{r_mbar}], 1;")));
        assert!(ptx.contains("fence.mbarrier_init.release.cluster;"));
        assert!(ptx.contains(&format!(
            "mbarrier.arrive.expect_tx.shared::cta.b64 _, [{r_mbar}], 256;"
        )));
        assert!(ptx.contains(&format!(
            "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [{r_tile}], [{}, {{{c0}, {c1}}}], [{r_mbar}];",
            tmap_in.reg()
        )));
        assert!(ptx.contains(&format!(
            "cp.async.bulk.tensor.1d.shared::cta.global.tile.mbarrier::complete_tx::bytes [{r_tile}], [{}, {{{c0}}}], [mb_static];",
            tmap_in.reg()
        )));
        assert!(ptx.contains("L_1:"));
        assert!(ptx.contains("@!%p0 bra L_1;"));
        assert!(ptx.contains(&format!(
            "mbarrier.try_wait.parity.shared::cta.b64 %p0, [{r_mbar}], 0;"
        )));
        assert!(ptx.contains(&format!(
            "mapa.shared::cluster.u32 %r7, {r_mbar}, {peer_rank};"
        )));
        assert!(ptx.contains(&format!(
            "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.f32 [%r6], {v}, [%r7];"
        )));
        assert!(ptx.contains("fence.proxy.async.shared::cta;"));
        assert!(ptx.contains(&format!(
            "cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group [{}, {{{c0}, {c1}}}], [{r_tile}];",
            tmap_out.reg()
        )));
        assert!(ptx.contains("cp.async.bulk.commit_group;"));
        assert!(ptx.contains("cp.async.bulk.wait_group.read 0;"));
        assert!(ptx.contains("cp.async.bulk.wait_group 0;"));
    }

    #[test]
    fn typed_atomics_and_scopes_emit_canonical_ptx() {
        assert_eq!(AtomicScope::Cta.ptx_suffix(), ".relaxed.cta");
        assert_eq!(AtomicScope::Cluster.ptx_suffix(), ".relaxed.cluster");
        assert_eq!(AtomicScope::Gpu.ptx_suffix(), ".relaxed.gpu");
        assert_eq!(AtomicScope::Sys.ptx_suffix(), ".relaxed.sys");

        let mut kb = KernelBuilder::new("k_atomics");
        let g_ptr = kb.param_ptr("g");
        let s_reg = kb
            .declare_shared("s", SmemAlign::B16, "b32", 4)
            .expect("shared words");
        let s_addr = kb.smem_base(&s_reg);
        let f_val = kb.const_f32(1.5);
        let u_val = kb.const_u32(7);

        let f_g = kb.atom_add_global_f32(AtomicScope::Cta, g_ptr, f_val);
        let u_g = kb.atom_add_global_u32(AtomicScope::Cluster, g_ptr, u_val);
        kb.red_add_global_f32(AtomicScope::Gpu, g_ptr, f_val);
        kb.red_add_global_u32(AtomicScope::Sys, g_ptr, u_val);
        let f_s = kb.atom_add_shared_f32(s_addr, f_val);
        let u_s = kb.atom_add_shared_u32(s_addr, u_val);

        let (ptx, _) = kb.finish();
        assert!(ptx.contains(&format!(
            "atom.relaxed.cta.global.add.f32 {f_g}, [{g_ptr}], {f_val};"
        )));
        assert!(ptx.contains(&format!(
            "atom.relaxed.cluster.global.add.u32 {u_g}, [{g_ptr}], {u_val};"
        )));
        assert!(ptx.contains(&format!(
            "red.relaxed.gpu.global.add.f32 [{g_ptr}], {f_val};"
        )));
        assert!(ptx.contains(&format!(
            "red.relaxed.sys.global.add.u32 [{g_ptr}], {u_val};"
        )));
        assert!(ptx.contains(&format!("atom.shared.add.f32 {f_s}, [{s_addr}], {f_val};")));
        assert!(ptx.contains(&format!("atom.shared.add.u32 {u_s}, [{s_addr}], {u_val};")));
    }

    #[test]
    fn remaining_builder_primitives_and_smem_region_getters_emit_canonical_ptx() {
        let mut kb = KernelBuilder::new("k_primitives");
        let g_ptr = kb.param_ptr("g");
        let smem = kb
            .declare_shared("tile", SmemAlign::B128, "b8", 256)
            .expect("shared tile");
        assert_eq!(smem.name(), "tile");
        assert_eq!(smem.align(), 128);
        assert_eq!(smem.size_bytes(), 256);

        let cz = kb.ctaid_z();
        let nx = kb.nctaid_x();
        let ny = kb.nctaid_y();
        let nz = kb.nctaid_z();
        let prod = kb.mul_wide_u32(cz, nx);
        let acc = kb.mad_wide_u32(ny, nz, prod);
        let p = kb.setp_lt_u32_imm(cz, 4);
        let sel_r = kb.selp_u32(nx, ny, p);
        let sel_imm = kb.selp_u32_imm(16, 0, p);

        let f_hi = kb.const_f32(1.0);
        let f_lo = kb.const_f32(2.0);
        let packed = kb.cvt_rn_bf16x2_f32(f_hi, f_lo);
        let dst_ptr = kb.add_u64(g_ptr, acc);
        kb.st_global_b32(dst_ptr, packed);

        let s_addr = kb.smem_base(&smem);
        kb.cp_async_16b_zfill(s_addr, dst_ptr, sel_imm);
        let m2 = kb.ldmatrix_x2_b16(s_addr);
        let m2t = kb.ldmatrix_x2_trans_b16(s_addr);
        let m4t = kb.ldmatrix_x4_trans_b16(s_addr);

        let (ptx, static_smem) = kb.finish();
        assert_eq!(static_smem, smem.size_bytes());
        assert!(ptx.contains(".shared .align 128 .b8 tile[256];"));
        assert!(ptx.contains(&format!("mov.u32 {cz}, %ctaid.z;")));
        assert!(ptx.contains(&format!("mov.u32 {nx}, %nctaid.x;")));
        assert!(ptx.contains(&format!("mov.u32 {ny}, %nctaid.y;")));
        assert!(ptx.contains(&format!("mov.u32 {nz}, %nctaid.z;")));
        assert!(ptx.contains(&format!("mul.wide.u32 {prod}, {cz}, {nx};")));
        assert!(ptx.contains(&format!("mad.wide.u32 {acc}, {ny}, {nz}, {prod};")));
        assert!(ptx.contains(&format!("selp.u32 {sel_r}, {nx}, {ny}, {p};")));
        assert!(ptx.contains(&format!("selp.u32 {sel_imm}, 16, 0, {p};")));
        assert!(ptx.contains(&format!("cvt.rn.bf16x2.f32 {packed}, {f_hi}, {f_lo};")));
        assert!(ptx.contains(&format!("st.global.b32 [{dst_ptr}], {packed};")));
        assert!(ptx.contains(&format!(
            "cp.async.cg.shared.global [{s_addr}], [{dst_ptr}], 16, {sel_imm};"
        )));
        assert!(ptx.contains(&format!(
            "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {{{}, {}}}, [{s_addr}];",
            m2[0], m2[1]
        )));
        assert!(ptx.contains(&format!(
            "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {{{}, {}}}, [{s_addr}];",
            m2t[0], m2t[1]
        )));
        assert!(ptx.contains(&format!(
            "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{{}, {}, {}, {}}}, [{s_addr}];",
            m4t[0], m4t[1], m4t[2], m4t[3]
        )));
    }

    #[test]
    fn hopper_wgmma_multicast_named_bar_and_e5m2_emit_canonical_ptx() {
        assert_eq!(SwizzleLayout::Xor128B.gmma_layout_type(), 1);
        assert_eq!(SwizzleLayout::Xor64B.gmma_layout_type(), 2);
        assert_eq!(SwizzleLayout::Xor32B.gmma_layout_type(), 3);

        let mut kb = KernelBuilder::new_sm90a("k_hopper");
        let tmap = kb.param_tensor_map("tmap_a");
        let out_ptr = kb.param_ptr("out");
        let mut arena = ExternSmemArena::declare(&mut kb, "smem");
        let a_tile = arena.alloc(2048, SmemAlign::B128);
        let b_tile = arena.alloc(2048, SmemAlign::B128);
        let mb_slice = arena.alloc(8, SmemAlign::B16);

        let wg = kb.warpgroup_id();
        let r_a = a_tile.addr(&mut kb);
        let r_b = b_tile.addr(&mut kb);
        let mbar = Mbarrier::from_addr(mb_slice.addr(&mut kb));
        let c0 = kb.const_u32(0);

        kb.setmaxnreg_dec(40);
        kb.setmaxnreg_inc(168);
        mbar.init_cta(&mut kb, 128);
        mbar.expect_tx_cta(&mut kb, 2048);
        tmap.load_g2s_multicast(&mut kb, r_a, &[c0, c0], &mbar, 0b11)
            .expect("multicast TMA");
        assert!(
            tmap.load_g2s_multicast(&mut kb, r_a, &[c0, c0], &mbar, 0)
                .is_err()
        );
        mbar.arrive_cta(&mut kb);
        mbar.wait_parity_reg(&mut kb, c0);
        kb.bar_arrive_named(1, 128);
        kb.bar_sync_named(1, 128);

        let a_desc = kb.gmma_smem_desc(r_a, SwizzleLayout::Xor128B);
        let b_desc = kb.gmma_smem_desc(r_b, SwizzleLayout::Xor64B);
        let a_desc_next = kb.gmma_desc_add_byte_offset(a_desc, 32);

        let d = [
            kb.const_f32(0.0),
            kb.const_f32(0.0),
            kb.const_f32(0.0),
            kb.const_f32(0.0),
        ];
        kb.wgmma_fence();
        kb.wgmma_ss_bf16_f32(&d, a_desc, b_desc, false)
            .expect("wgmma ss bf16");
        kb.wgmma_ss_bf16_f32_trans(&d, a_desc, b_desc, true, false, true)
            .expect("wgmma ss bf16 trans");
        kb.wgmma_rs_bf16_f32(&d, [c0, c0, c0, c0], b_desc, true)
            .expect("wgmma rs bf16");
        kb.wgmma_rs_bf16_f32_trans_b(&d, [c0, c0, c0, c0], b_desc, true)
            .expect("wgmma rs bf16 trans b");
        kb.wgmma_ss_f16_f32(&d, a_desc_next, b_desc, true)
            .expect("wgmma ss f16");
        kb.wgmma_ss_f16_f32_trans(&d, a_desc_next, b_desc, true, true, false)
            .expect("wgmma ss f16 trans");
        kb.wgmma_rs_f16_f32(&d, [c0, c0, c0, c0], b_desc, true)
            .expect("wgmma rs f16");
        kb.wgmma_rs_f16_f32_trans_b(&d, [c0, c0, c0, c0], b_desc, true)
            .expect("wgmma rs f16 trans b");
        kb.wgmma_ss_fp8_f32(&d, a_desc, b_desc, true, false, true)
            .expect("wgmma ss fp8");
        kb.wgmma_rs_fp8_f32(&d, [c0, c0, c0, c0], b_desc, false, true, true)
            .expect("wgmma rs fp8");
        kb.wgmma_commit_group();
        kb.wgmma_wait_group(0);

        kb.stmatrix_x1_b16(r_a, c0, false);
        kb.stmatrix_x2_b16(r_a, [c0, c0], true);
        kb.stmatrix_x4_b16(r_a, [c0, c0, c0, c0], false);

        let mut acc = MmaAcc::zero(&mut kb);
        acc.mma_fp8(&mut kb, [c0, c0, c0, c0], [c0, c0], true, false);
        kb.st_global_f32x2_as_e5m2x2(out_ptr, d[0], d[1]);
        let _f16x2 = kb.ld_global_e5m2x2_as_f16x2(out_ptr);

        let (ptx, _) = kb.finish();
        assert!(ptx.contains(".target sm_90a"));
        assert!(ptx.contains(&format!("shr.u32 {wg},")));
        assert!(ptx.contains("setmaxnreg.dec.sync.aligned.u32 40;"));
        assert!(ptx.contains("setmaxnreg.inc.sync.aligned.u32 168;"));
        assert!(ptx.contains(".multicast::cluster"));
        assert!(ptx.contains("mbarrier.arrive.shared::cta.b64 _,"));
        assert!(ptx.contains("bar.arrive 1, 128;"));
        assert!(ptx.contains("bar.sync 1, 128;"));
        assert!(ptx.contains("wgmma.fence.sync.aligned;"));
        assert!(ptx.contains("wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16"));
        assert!(ptx.contains("wgmma.mma_async.sync.aligned.m64n8k32.f32.e5m2.e4m3"));
        assert!(ptx.contains("wgmma.commit_group.sync.aligned;"));
        assert!(ptx.contains("wgmma.wait_group.sync.aligned 0;"));
        assert!(ptx.contains("stmatrix.sync.aligned.m8n8.x4.shared.b16"));
        assert!(ptx.contains("mma.sync.aligned.m16n8k32.row.col.f32.e5m2.e4m3.f32"));
        assert!(ptx.contains("cvt.rn.satfinite.e5m2x2.f32"));
        assert!(ptx.contains("cvt.rn.f16x2.e5m2x2"));
    }

    #[test]
    fn warpid_computes_logical_cta_warp_from_tid_x() {
        let mut kb = KernelBuilder::new_sm90a("k_warpid");
        let wid = kb.warpid();
        let (ptx, _) = kb.finish();
        assert!(ptx.contains("mov.u32 %r0, %tid.x;"));
        assert!(ptx.contains(&format!("shr.u32 {wid}, %r0, 5;")));
        assert!(!ptx.contains("%warpid"));
    }

    #[test]
    fn extern_smem_arena_declare_auto_promotes_alignment_while_declare_aligned_stays_fixed() {
        let mut kb = KernelBuilder::new("k_auto_promote");
        let mut arena = ExternSmemArena::declare(&mut kb, "smem_auto");
        let s1024 = arena.alloc(1024, SmemAlign::B1024);
        let _r = s1024.addr(&mut kb);
        let (ptx, _) = kb.finish();
        assert!(ptx.contains(".extern .shared .align 1024 .b8 smem_auto[];"));

        let mut kb2 = KernelBuilder::new("k_explicit_align");
        let mut fixed = ExternSmemArena::declare_aligned(&mut kb2, "smem_fixed", SmemAlign::B128);
        let s_fixed = fixed.alloc(1024, SmemAlign::B1024);
        let _r2 = s_fixed.addr(&mut kb2);
        let (ptx2, _) = kb2.finish();
        assert!(ptx2.contains(".extern .shared .align 128 .b8 smem_fixed[];"));
    }

    #[test]
    fn multigpu_vector_sync_and_multimem_methods_emit_canonical_ptx() {
        let mut kb = KernelBuilder::new_sm90a("k_multigpu_dsl");
        let peers = kb.param_ptr("p_peers");
        let mc_x = kb.param_ptr("p_mc_x");
        let mc_cnt = kb.param_ptr("p_mc_cnt");
        let local_cnt = kb.param_ptr("p_local_cnt");
        let epoch_target = kb.param_u32("p_target");

        let peer0 = kb.ld_global_u64(peers, 0);
        let peer1 = kb.ld_global_u64(peers, 8);
        let idx_s32 = kb.ld_global_s32(peer0, 4);
        let p_valid = kb.setp_ge_s32_imm(idx_s32, 0);
        let _ = p_valid;

        let v4_b = kb.ld_global_v4_b32(peer1, 16);
        let (f_lo, f_hi) = kb.unpack_bf16x2_to_f32(v4_b[0]);
        let _ = (f_lo, f_hi);
        kb.st_global_v4_b32(peer0, 16, v4_b);

        let v4_f = kb.ld_global_v4_f32(peer0, 0);
        kb.st_global_v4_f32(peer1, 0, v4_f);

        kb.st_release_global_u32(AtomicScope::Sys, local_cnt, epoch_target);
        kb.spin_acquire_u32_at_least(AtomicScope::Sys, local_cnt, epoch_target);
        kb.multimem_red_release_add_u32(AtomicScope::Sys, mc_cnt, 1);
        let _mm_f = kb.multimem_ld_reduce_add_v4_f32(AtomicScope::Sys, mc_x);
        let mm_bf = kb.multimem_ld_reduce_add_v4_bf16x2_acc_f32(AtomicScope::Sys, mc_x);
        kb.multimem_st_v4_bf16x2(AtomicScope::Sys, mc_x, mm_bf);
        kb.fence_proxy_alias();

        let (ptx, _) = kb.finish();
        assert!(ptx.contains("ld.global.u64 %rd4, [%rd0];"));
        assert!(ptx.contains("ld.global.u64 %rd5, [%rd0 + 8];"));
        assert!(ptx.contains("ld.global.s32 %r1, [%rd4 + 4];"));
        assert!(ptx.contains("setp.ge.s32 %p0, %r1, 0;"));
        assert!(ptx.contains("ld.global.v4.b32"));
        assert!(ptx.contains("st.global.v4.b32"));
        assert!(ptx.contains("ld.global.v4.f32"));
        assert!(ptx.contains("st.global.v4.f32"));
        assert!(ptx.contains("mov.b32 {%h0, %h1},"));
        assert!(ptx.contains("cvt.f32.bf16"));
        assert!(ptx.contains("st.release.sys.global.u32"));
        assert!(ptx.contains("ld.acquire.sys.global.u32"));
        assert!(ptx.contains("sub.u32"));
        assert!(ptx.contains("setp.lt.s32"));
        assert!(ptx.contains("multimem.red.release.sys.global.add.u32"));
        assert!(ptx.contains("multimem.ld_reduce.relaxed.sys.global.add.v4.f32"));
        assert!(ptx.contains("multimem.ld_reduce.relaxed.sys.global.add.acc::f32.v4.bf16x2"));
        assert!(ptx.contains("multimem.st.relaxed.sys.global.v4.bf16x2"));
        assert!(ptx.contains("fence.proxy.alias;"));
    }
}
