//! Zero-dependency pure-`std` authoring eDSL for NVIDIA Blackwell (`sm_120a`) canonical PTX.
//!
//! Mechanically enforced by `verikernel/scripts/audit-tcb.sh` (`cargo tree` + manifest audit)
//! to carry **zero** dependencies — sharing neither verification code nor JSON schemas with
//! `verikernel-core`, `verikernel`, or `makos-*`. Emitted `.ptx` is verified independently as
//! an untrusted artifact.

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
pub mod flagship;
mod primitives;

pub use builder::{
    AtomicScope, ExternSmemArena, KernelBuilder, ParamType, Pred, Reg16, Reg32, Reg64, RegF32,
    SmemAlign, SmemRegion, SmemSlice, TensorMapHandle,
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

        // Idempotent re-declaration with the same name retains max(align).
        kb.declare_extern_shared("smem", SmemAlign::B16);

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
        let mbar_static = Mbarrier::declare(&mut kb, "mb_static");

        let c0 = kb.const_u32(0);
        let c1 = kb.ctaid_x();
        let peer_rank = kb.const_u32(1);
        let v = kb.const_f32(1.0);

        mbar_dyn.init_cta(&mut kb, 1);
        mbar_dyn.expect_tx_cta(&mut kb, tile.size_bytes());
        tmap_in.load_g2s(&mut kb, r_tile, &[c0, c1], &mbar_dyn);
        mbar_dyn.wait_parity(&mut kb, 0);
        mbar_dyn.st_async_f32_to_rank(&mut kb, r_tile, v, peer_rank);

        tmap_in.load_g2s(&mut kb, r_tile, &[c0], &mbar_static);

        kb.fence_proxy_async_shared_cta();
        tmap_out.store_s2g(&mut kb, &[c0, c1], r_tile);
        kb.cp_async_bulk_commit_group();
        kb.cp_async_bulk_wait_group_read(0);
        kb.cp_async_bulk_wait_group(0);

        let (ptx, static_smem) = kb.finish();
        assert_eq!(static_smem, 8);
        assert!(
            ptx.contains(".param .align 64 .b8 tmap_in[128], .param .align 64 .b8 tmap_out[128]")
        );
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
        assert!(ptx.contains("L_MBWAIT_0:"));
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
    fn flagship_kernels_match_checked_in_ptx_byte_for_byte() {
        let flagship_root =
            std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../corpus/flagship");
        let kernels = flagship::all_flagship_kernels();
        assert_eq!(kernels.len(), 8);
        for k in &kernels {
            let ptx_path = flagship_root.join(k.name).join("kernel.ptx");
            let disk_ptx = std::fs::read_to_string(&ptx_path)
                .unwrap_or_else(|e| panic!("read `{}`: {e}", ptx_path.display()));
            assert_eq!(
                k.ptx, disk_ptx,
                "flagship `{}` emitted PTX drifted from checked-in corpus",
                k.name
            );
        }
    }

    #[test]
    fn typed_atomics_and_scopes_emit_canonical_ptx() {
        assert_eq!(AtomicScope::Cta.ptx_suffix(), ".relaxed.cta");
        assert_eq!(AtomicScope::Cluster.ptx_suffix(), ".relaxed.cluster");
        assert_eq!(AtomicScope::Gpu.ptx_suffix(), ".relaxed.gpu");
        assert_eq!(AtomicScope::Sys.ptx_suffix(), ".relaxed.sys");

        let mut kb = KernelBuilder::new("k_atomics");
        let g_ptr = kb.param_ptr("g");
        let s_reg = kb.declare_shared("s", SmemAlign::B16, "b32", 4, 4);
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
}
