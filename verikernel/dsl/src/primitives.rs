//! Invariant-carrying `sm_120a` hardware handles (`SwizzledTile`, `Mbarrier`, `MmaAcc`, `MmaLaneCoords`).

use crate::builder::{KernelBuilder, Pred, Reg32, Reg64, RegF32, SmemAlign, SmemRegion};

/// Bank-conflict-free shared-memory XOR swizzle geometries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SwizzleLayout {
    Xor128B,
}

impl SwizzleLayout {
    pub const fn row_bytes(self) -> u32 {
        match self {
            Self::Xor128B => 128,
        }
    }

    pub const fn row_mask(self) -> u32 {
        match self {
            Self::Xor128B => 7,
        }
    }

    pub const fn align(self) -> SmemAlign {
        match self {
            Self::Xor128B => SmemAlign::B128,
        }
    }
}

/// Shared-memory tile carrying compile-time verified alignment (`align == layout.row_bytes()`)
/// and byte extent (`rows * layout.row_bytes()`).
#[derive(Clone, Debug)]
pub struct SwizzledTile {
    region: SmemRegion,
    layout: SwizzleLayout,
}

impl SwizzledTile {
    /// Declares a swizzled shared-memory tile with alignment guaranteed >= swizzle period.
    pub fn declare(
        kb: &mut KernelBuilder,
        name: impl Into<String>,
        rows: u32,
        layout: SwizzleLayout,
    ) -> Self {
        let total_bytes = rows.saturating_mul(layout.row_bytes());
        let region = kb.declare_shared(name, layout.align(), "b8", 1, total_bytes);
        Self { region, layout }
    }

    /// Emits canonical swizzled address `(base + row * row_bytes) ^ ((row & mask) << 4)`.
    /// Sound because `region.align == layout.row_bytes()` guarantees the low swizzle bits of `base` are zero.
    pub fn swizzled_addr(&self, kb: &mut KernelBuilder, row: Reg32) -> Reg32 {
        let base = kb.smem_base(&self.region);
        let row_off = kb.mul_lo_u32_imm(row, self.layout.row_bytes());
        let lin_addr = kb.add_u32(base, row_off);
        let masked = kb.and_b32_imm(row, self.layout.row_mask());
        let swiz = kb.shl_b32_imm(masked, 4);
        kb.xor_b32(lin_addr, swiz)
    }

    pub fn cp_async_16b(&self, kb: &mut KernelBuilder, dst_swiz_addr: Reg32, src_global: Reg64) {
        kb.emit_raw(format!(
            "cp.async.cg.shared.global [{dst_swiz_addr}], [{src_global}], 16;"
        ));
    }

    pub fn ldmatrix_x4_b16(&self, kb: &mut KernelBuilder, swiz_addr: Reg32) -> [Reg32; 4] {
        let dst = [kb.alloc_r(), kb.alloc_r(), kb.alloc_r(), kb.alloc_r()];
        kb.emit_raw(format!(
            "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{{}, {}, {}, {}}}, [{swiz_addr}];",
            dst[0], dst[1], dst[2], dst[3]
        ));
        dst
    }
}

/// Align-16 asynchronous transaction barrier handle (`mbarrier.shared::cta.b64`).
#[derive(Clone, Debug)]
pub struct Mbarrier {
    region: SmemRegion,
}

impl Mbarrier {
    pub fn declare(kb: &mut KernelBuilder, name: impl Into<String>) -> Self {
        let region = kb.declare_shared(name, SmemAlign::B16, "b64", 8, 1);
        Self { region }
    }

    /// Initializes the barrier on elected thread 0, issues `fence.mbarrier_init.release.cluster`,
    /// and synchronizes all CTAs in the cluster.
    pub fn init_and_cluster_sync(
        &self,
        kb: &mut KernelBuilder,
        is_t0: Pred,
        expected_arrivals: u32,
    ) {
        kb.if_then(is_t0, |kb| {
            kb.emit_raw(format!(
                "mbarrier.init.shared::cta.b64 [{}], {expected_arrivals};",
                self.region.name
            ));
            kb.emit_raw("fence.mbarrier_init.release.cluster;");
        });
        kb.cluster_sync();
    }

    pub fn expect_tx_cta(&self, kb: &mut KernelBuilder, bytes: u32) {
        kb.emit_raw(format!(
            "mbarrier.arrive.expect_tx.shared::cta.b64 _, [{}], {bytes};",
            self.region.name
        ));
    }

    /// Remaps both `local_dst_addr` and `self` to `peer_rank` via `mapa.shared::cluster.u32`
    /// and issues `st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.f32`.
    pub fn st_async_f32_to_rank(
        &self,
        kb: &mut KernelBuilder,
        local_dst_addr: Reg32,
        val: RegF32,
        peer_rank: Reg32,
    ) {
        let remote_buf = kb.alloc_r();
        kb.emit_raw(format!(
            "mapa.shared::cluster.u32 {remote_buf}, {local_dst_addr}, {peer_rank};"
        ));
        let local_mb = kb.smem_base(&self.region);
        let remote_mb = kb.alloc_r();
        kb.emit_raw(format!(
            "mapa.shared::cluster.u32 {remote_mb}, {local_mb}, {peer_rank};"
        ));
        kb.emit_raw(format!(
            "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.f32 [{remote_buf}], {val}, [{remote_mb}];"
        ));
    }

    pub fn wait_parity(&self, kb: &mut KernelBuilder, parity: u32) {
        let lbl = kb.fresh_label("MBWAIT");
        let p_ok = kb.alloc_p();
        kb.emit_label(&lbl);
        kb.emit_raw(format!(
            "mbarrier.try_wait.parity.shared::cta.b64 {p_ok}, [{}], {parity};",
            self.region.name
        ));
        kb.emit_raw(format!("@!{p_ok} bra {lbl};"));
    }
}

/// Decomposed lane coordinates (`gid = lane >> 2`, `tid4 = lane & 3`) for `m16n8` MMA tiles.
#[derive(Clone, Copy, Debug)]
pub struct MmaLaneCoords {
    pub gid: Reg32,
    pub tid4: Reg32,
}

impl MmaLaneCoords {
    pub fn from_lane(kb: &mut KernelBuilder, lane: Reg32) -> Self {
        let gid = kb.shr_u32_imm(lane, 2);
        let tid4 = kb.and_b32_imm(lane, 3);
        Self { gid, tid4 }
    }
}

/// Typed 4-register `f32` `m16n8` Tensor Core MMA accumulator tile.
#[derive(Clone, Copy, Debug)]
pub struct MmaAcc {
    regs: [RegF32; 4],
}

impl MmaAcc {
    pub fn zero(kb: &mut KernelBuilder) -> Self {
        Self {
            regs: [
                kb.const_f32(0.0),
                kb.const_f32(0.0),
                kb.const_f32(0.0),
                kb.const_f32(0.0),
            ],
        }
    }

    /// Loads `B[8, 16]` bf16 fragment registers for `mma.m16n8k16.row.col` at tile `(n_base, k_base)`.
    pub fn load_bf16_b_frag(
        kb: &mut KernelBuilder,
        b_ptr: Reg64,
        n_base: Reg32,
        k_base_bytes: u32,
        b_row_bytes: u32,
        coords: MmaLaneCoords,
    ) -> [Reg32; 2] {
        let b_row = kb.add_u32(n_base, coords.gid);
        let col_off = kb.byte_offset_2d(b_row, b_row_bytes, coords.tid4, 4);
        let addr0 = if k_base_bytes == 0 {
            kb.add_u64(b_ptr, col_off)
        } else {
            let shifted = kb.add_u64_imm(col_off, u64::from(k_base_bytes));
            kb.add_u64(b_ptr, shifted)
        };
        let r0 = kb.ld_global_u32(addr0);
        let addr1 = kb.add_u64_imm(addr0, 16);
        let r1 = kb.ld_global_u32(addr1);
        [r0, r1]
    }

    /// Accumulates `D += A * B^T` via `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`.
    pub fn mma_bf16(&mut self, kb: &mut KernelBuilder, a: [Reg32; 4], b: [Reg32; 2]) {
        let d = self.regs;
        kb.emit_raw(format!(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{{}, {}, {}, {}}}, {{{}, {}, {}, {}}}, {{{}, {}}}, {{{}, {}, {}, {}}};",
            d[0], d[1], d[2], d[3], a[0], a[1], a[2], a[3], b[0], b[1], d[0], d[1], d[2], d[3]
        ));
    }

    /// Accumulates Blackwell `sm_120a` block-scaled NVFP4 (`e2m1` + `ue4m3`, 4×16 sub-blocks) MMA.
    pub fn mma_nvfp4(
        &mut self,
        kb: &mut KernelBuilder,
        a: [Reg32; 4],
        b: [Reg32; 2],
        sfa: Reg32,
        sfb: Reg32,
    ) {
        let d = self.regs;
        kb.emit_raw(format!(
            "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 {{{}, {}, {}, {}}}, {{{}, {}, {}, {}}}, {{{}, {}}}, {{{}, {}, {}, {}}}, {sfa}, {{0, 0}}, {sfb}, {{0, 0}};",
            d[0], d[1], d[2], d[3], a[0], a[1], a[2], a[3], b[0], b[1], d[0], d[1], d[2], d[3]
        ));
    }

    /// Accumulates Blackwell `sm_120a` block-scaled MXFP8 (`e4m3` + `ue8m0`, 1×32 sub-block) MMA.
    pub fn mma_mxfp8(
        &mut self,
        kb: &mut KernelBuilder,
        a: [Reg32; 4],
        b: [Reg32; 2],
        sfa: Reg32,
        sfb: Reg32,
    ) {
        let d = self.regs;
        kb.emit_raw(format!(
            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 {{{}, {}, {}, {}}}, {{{}, {}, {}, {}}}, {{{}, {}}}, {{{}, {}, {}, {}}}, {sfa}, {{0, 0}}, {sfb}, {{0, 0}};",
            d[0], d[1], d[2], d[3], a[0], a[1], a[2], a[3], b[0], b[1], d[0], d[1], d[2], d[3]
        ));
    }

    pub fn scale_f32(&self, kb: &mut KernelBuilder, factor: RegF32) -> Self {
        Self {
            regs: [
                kb.mul_f32(self.regs[0], factor),
                kb.mul_f32(self.regs[1], factor),
                kb.mul_f32(self.regs[2], factor),
                kb.mul_f32(self.regs[3], factor),
            ],
        }
    }

    /// Stores the 4 `f32` `m16n8` output registers to `C[m_base + gid..+8, n_base + 2*tid4..+1]`.
    pub fn store_tile_f32(
        &self,
        kb: &mut KernelBuilder,
        c_ptr: Reg64,
        m_base: Reg32,
        n_base: Reg32,
        c_row_bytes: u32,
        coords: MmaLaneCoords,
    ) {
        let r0 = kb.add_u32(m_base, coords.gid);
        let r0_off = kb.mul_wide_u32_imm(r0, c_row_bytes);
        let c_base_off = kb.mad_wide_u32_imm(n_base, 4, r0_off);
        let c_off = kb.mad_wide_u32_imm(coords.tid4, 8, c_base_off);
        let base_addr = kb.add_u64(c_ptr, c_off);
        let row8_bytes = u64::from(c_row_bytes) * 8;

        kb.st_global_f32(base_addr, self.regs[0]);
        let a1 = kb.add_u64_imm(base_addr, 4);
        kb.st_global_f32(a1, self.regs[1]);
        let a2 = kb.add_u64_imm(base_addr, row8_bytes);
        kb.st_global_f32(a2, self.regs[2]);
        let a3 = kb.add_u64_imm(base_addr, row8_bytes + 4);
        kb.st_global_f32(a3, self.regs[3]);
    }
}
