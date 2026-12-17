//! Invariant-carrying Hopper (`sm_90`/`sm_90a`) and Blackwell (`sm_120a`) hardware handles (`SwizzledTile`, `Mbarrier`, `TensorMapHandle` TMA ops, `MmaAcc`, `MmaLaneCoords`).

use crate::builder::{
    KernelBuilder, Pred, Reg32, Reg64, RegF32, SmemAlign, SmemRegion, TensorMapHandle,
};
use crate::ir_export::{DslInst, MbarTarget, U32Operand};

/// Bank-conflict-free shared-memory XOR swizzle geometries and GMMA descriptor layouts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SwizzleLayout {
    /// 32-byte row pitch with 2-row XOR swizzle period (`(row & 1) << 4`).
    Xor32B,
    /// 64-byte row pitch with 4-row XOR swizzle period (`(row & 3) << 4`).
    Xor64B,
    /// 128-byte row pitch with 8-row XOR swizzle period (`(row & 7) << 4`).
    Xor128B,
}

impl SwizzleLayout {
    /// Returns the row stride in bytes for this swizzle layout.
    pub const fn row_bytes(self) -> u32 {
        match self {
            Self::Xor32B => 32,
            Self::Xor64B => 64,
            Self::Xor128B => 128,
        }
    }

    /// Returns the row-index bitmask used to compute the 16-byte XOR bank offset.
    pub const fn row_mask(self) -> u32 {
        match self {
            Self::Xor32B => 1,
            Self::Xor64B => 3,
            Self::Xor128B => 7,
        }
    }

    /// Returns the minimum required shared-memory alignment matching the swizzle row pitch.
    pub const fn align(self) -> SmemAlign {
        match self {
            Self::Xor32B => SmemAlign::B32,
            Self::Xor64B => SmemAlign::B64,
            Self::Xor128B => SmemAlign::B128,
        }
    }

    /// Returns the hardware TMA physical-address swizzle period alignment (`256B` / `512B` / `1024B`)
    /// required when combining TMA swizzled tiles with tile-relative `ldmatrix`/`stmatrix` XOR addressing.
    pub const fn tma_align(self) -> SmemAlign {
        match self {
            Self::Xor32B => SmemAlign::B256,
            Self::Xor64B => SmemAlign::B512,
            Self::Xor128B => SmemAlign::B1024,
        }
    }

    /// Returns the 2-bit Hopper GMMA descriptor `layout_type` field (`bits[62..64]`).
    pub const fn gmma_layout_type(self) -> u64 {
        match self {
            Self::Xor128B => 1,
            Self::Xor64B => 2,
            Self::Xor32B => 3,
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

    /// Issues a 16-byte cache-global async copy from `src_global` to swizzled shared address `dst_swiz_addr`.
    pub fn cp_async_16b(&self, kb: &mut KernelBuilder, dst_swiz_addr: Reg32, src_global: Reg64) {
        kb.emit_raw(format!(
            "cp.async.cg.shared.global [{dst_swiz_addr}], [{src_global}], 16;"
        ));
    }

    /// Loads four `m8n8` `b16` matrices from swizzled shared address `swiz_addr` across the warp.
    pub fn ldmatrix_x4_b16(&self, kb: &mut KernelBuilder, swiz_addr: Reg32) -> [Reg32; 4] {
        kb.ldmatrix_x4_b16(swiz_addr)
    }
}

#[derive(Clone, Debug)]
enum MbarrierBacking {
    Static(SmemRegion),
    Addr(Reg32),
}

/// Align-16 asynchronous transaction barrier handle (`mbarrier.shared::cta.b64`),
/// backed either by a statically declared `.shared` symbol or a CTA shared-memory address
/// register (e.g., from an `ExternSmemArena` `SmemSlice`).
#[derive(Clone, Debug)]
pub struct Mbarrier {
    backing: MbarrierBacking,
}

impl Mbarrier {
    /// Declares a static `.shared .align 16 .b64 <name>[1];` barrier.
    pub fn declare(kb: &mut KernelBuilder, name: impl Into<String>) -> Self {
        let region = kb.declare_shared(name, SmemAlign::B16, "b64", 8, 1);
        Self {
            backing: MbarrierBacking::Static(region),
        }
    }

    /// Wraps a CTA shared-memory address register (e.g., from `SmemSlice::addr`) as an `Mbarrier`.
    pub fn from_addr(addr: Reg32) -> Self {
        Self {
            backing: MbarrierBacking::Addr(addr),
        }
    }

    fn target(&self, kb: &mut KernelBuilder) -> MbarTarget {
        match &self.backing {
            MbarrierBacking::Static(region) => {
                MbarTarget::StaticRegion(kb.region_id(region.name()))
            }
            MbarrierBacking::Addr(reg) => MbarTarget::AddrReg(*reg),
        }
    }

    fn operand(&self) -> String {
        match &self.backing {
            MbarrierBacking::Static(region) => region.name.clone(),
            MbarrierBacking::Addr(reg) => reg.to_string(),
        }
    }

    /// Initializes the barrier with `expected_arrivals` without issuing a cluster release fence
    /// (`mbarrier.init.shared::cta.b64`), for batching multiple initializations before one
    /// `KernelBuilder::fence_mbarrier_init_release_cluster`.
    pub fn init_cta_nofence(&self, kb: &mut KernelBuilder, expected_arrivals: u32) {
        let op = self.operand();
        let target = self.target(kb);
        kb.emit_inst(
            DslInst::MbarrierInit {
                target,
                expected_arrivals,
            },
            format!("mbarrier.init.shared::cta.b64 [{op}], {expected_arrivals};"),
        );
    }

    /// Initializes the barrier with `expected_arrivals` and issues
    /// `fence.mbarrier_init.release.cluster;`.
    pub fn init_cta(&self, kb: &mut KernelBuilder, expected_arrivals: u32) {
        self.init_cta_nofence(kb, expected_arrivals);
        kb.fence_mbarrier_init_release_cluster();
    }

    /// Initializes the barrier on elected thread `is_t0`, issues
    /// `fence.mbarrier_init.release.cluster`, and synchronizes all CTAs in the cluster.
    pub fn init_and_cluster_sync(
        &self,
        kb: &mut KernelBuilder,
        is_t0: Pred,
        expected_arrivals: u32,
    ) {
        kb.if_then(is_t0, |kb| {
            self.init_cta(kb, expected_arrivals);
        });
        kb.cluster_sync();
    }

    /// Arms this CTA mbarrier to expect `bytes` of asynchronous transaction completions (`mbarrier.arrive.expect_tx.shared::cta.b64`).
    pub fn expect_tx_cta(&self, kb: &mut KernelBuilder, bytes: u32) {
        let op = self.operand();
        let target = self.target(kb);
        kb.emit_inst(
            DslInst::MbarrierArriveExpectTx {
                target,
                tx_bytes: bytes,
            },
            format!("mbarrier.arrive.expect_tx.shared::cta.b64 _, [{op}], {bytes};"),
        );
    }

    /// Signals a plain thread arrival on this CTA mbarrier without modifying expected transaction bytes (`mbarrier.arrive.shared::cta.b64`).
    pub fn arrive_cta(&self, kb: &mut KernelBuilder) {
        let op = self.operand();
        let target = self.target(kb);
        kb.emit_inst(
            DslInst::MbarrierArrive { target },
            format!("mbarrier.arrive.shared::cta.b64 _, [{op}];"),
        );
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
        let local_mb = match &self.backing {
            MbarrierBacking::Static(region) => kb.smem_base(region),
            MbarrierBacking::Addr(reg) => *reg,
        };
        let remote_mb = kb.alloc_r();
        kb.emit_raw(format!(
            "mapa.shared::cluster.u32 {remote_mb}, {local_mb}, {peer_rank};"
        ));
        kb.emit_raw(format!(
            "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.f32 [{remote_buf}], {val}, [{remote_mb}];"
        ));
    }

    /// Spins until this CTA mbarrier completes phase `parity` (`mbarrier.try_wait.parity.shared::cta.b64`).
    pub fn wait_parity(&self, kb: &mut KernelBuilder, parity: u32) {
        self.wait(kb, U32Operand::Imm(parity));
    }

    /// Spins until this CTA mbarrier completes the dynamic phase held in `parity` (`mbarrier.try_wait.parity.shared::cta.b64`).
    pub fn wait_parity_reg(&self, kb: &mut KernelBuilder, parity: Reg32) {
        self.wait(kb, U32Operand::Reg(parity));
    }

    fn wait(&self, kb: &mut KernelBuilder, parity: U32Operand) {
        let lbl = kb.fresh_label("MBWAIT");
        let p_ok = kb.alloc_p();
        let op = self.operand();
        let target = self.target(kb);
        kb.emit_label(&lbl);
        kb.emit_inst(
            DslInst::MbarrierWaitParity {
                target,
                parity,
                pred: p_ok,
            },
            format!("mbarrier.try_wait.parity.shared::cta.b64 {p_ok}, [{op}], {parity};"),
        );
        kb.emit_ptx(format!("@!{p_ok} bra {lbl};"));
    }
}

fn format_tma_coords(coords: &[Reg32]) -> String {
    coords
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join(", ")
}

impl TensorMapHandle {
    /// Emits a rank-generic (`1..=5` innermost-first coordinates) TMA global-to-shared tile load
    /// (`cp.async.bulk.tensor.{rank}d.shared::cta.global.tile.mbarrier::complete_tx::bytes`)
    /// into `dst_smem`, completing transaction bytes on `mbar`.
    ///
    /// Fails closed without emitting PTX if `coords.len()` is outside `1..=5`.
    pub fn load_g2s(
        &self,
        kb: &mut KernelBuilder,
        dst_smem: Reg32,
        coords: &[Reg32],
        mbar: &Mbarrier,
    ) -> Result<(), &'static str> {
        let rank = coords.len();
        if !(1..=5).contains(&rank) {
            return Err("TMA tensor load rank must be in 1..=5");
        }
        let coord_list = format_tma_coords(coords);
        let mbar_op = mbar.operand();
        let mbar = mbar.target(kb);
        let inst = DslInst::TmaLoadG2S {
            map_id: self.map_id,
            desc_rd: self.reg(),
            dst_smem,
            coords: coords.to_vec(),
            mbar,
        };
        kb.emit_inst(inst, format!(
            "cp.async.bulk.tensor.{rank}d.shared::cta.global.tile.mbarrier::complete_tx::bytes [{dst_smem}], [{}, {{{coord_list}}}], [{mbar_op}];",
            self.reg()
        ));
        Ok(())
    }

    /// Emits a Hopper cluster-multicast TMA global-to-shared tile load
    /// (`cp.async.bulk.tensor.{rank}d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster`)
    /// broadcasting into the CTAs selected by `cta_mask` and completing bytes on `mbar`.
    ///
    /// Fails closed without emitting PTX if `coords.len()` is outside `1..=5` or `cta_mask == 0`.
    pub fn load_g2s_multicast(
        &self,
        kb: &mut KernelBuilder,
        dst_smem: Reg32,
        coords: &[Reg32],
        mbar: &Mbarrier,
        cta_mask: u16,
    ) -> Result<(), &'static str> {
        let rank = coords.len();
        if !(1..=5).contains(&rank) {
            return Err("TMA multicast tensor load rank must be in 1..=5");
        }
        if cta_mask == 0 {
            return Err("TMA multicast cta_mask must be non-zero");
        }
        let coord_list = format_tma_coords(coords);
        let mbar_op = mbar.operand();
        let h_mask = kb.alloc_h();
        kb.emit_raw(format!("mov.b16 {h_mask}, {cta_mask};"));
        kb.emit_raw(format!(
            "cp.async.bulk.tensor.{rank}d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [{dst_smem}], [{}, {{{coord_list}}}], [{mbar_op}], {h_mask};",
            self.reg()
        ));
        Ok(())
    }

    /// Emits a rank-generic (`1..=5` innermost-first coordinates) TMA shared-to-global tile store
    /// (`cp.async.bulk.tensor.{rank}d.global.shared::cta.tile.bulk_group`) from `src_smem`.
    ///
    /// Fails closed without emitting PTX if `coords.len()` is outside `1..=5`.
    pub fn store_s2g(
        &self,
        kb: &mut KernelBuilder,
        coords: &[Reg32],
        src_smem: Reg32,
    ) -> Result<(), &'static str> {
        let rank = coords.len();
        if !(1..=5).contains(&rank) {
            return Err("TMA tensor store rank must be in 1..=5");
        }
        let coord_list = format_tma_coords(coords);
        let inst = DslInst::TmaStoreS2G {
            map_id: self.map_id,
            desc_rd: self.reg(),
            coords: coords.to_vec(),
            src_smem,
        };
        kb.emit_inst(inst, format!(
            "cp.async.bulk.tensor.{rank}d.global.shared::cta.tile.bulk_group [{}, {{{coord_list}}}], [{src_smem}];",
            self.reg()
        ));
        Ok(())
    }
}

/// Decomposed lane coordinates (`gid = lane >> 2`, `tid4 = lane & 3`) for `m16n8` MMA tiles.
#[derive(Clone, Copy, Debug)]
pub struct MmaLaneCoords {
    /// Row-group index within the warp (`lane >> 2`, range `0..8`).
    pub gid: Reg32,
    /// Thread index within the 4-lane row group (`lane & 3`, range `0..4`).
    pub tid4: Reg32,
}

impl MmaLaneCoords {
    /// Decomposes a warp lane index into `m16n8` MMA `gid` and `tid4` coordinates.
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
    /// Initializes a 4-register `f32` `m16n8` accumulator tile to `0.0`.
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
        let inst = DslInst::MmaSyncBf16M16N8K16 {
            d_f4: d,
            a_r4: a,
            b_r2: b,
            c_f4: d,
        };
        kb.emit_inst(inst, format!(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{{}, {}, {}, {}}}, {{{}, {}, {}, {}}}, {{{}, {}}}, {{{}, {}, {}, {}}};",
            d[0], d[1], d[2], d[3], a[0], a[1], a[2], a[3], b[0], b[1], d[0], d[1], d[2], d[3]
        ));
    }

    /// Accumulates unscaled FP8 `m16n8k32` MMA (`e4m3`/`e5m2` operands, `f32` accumulation).
    pub fn mma_fp8(
        &mut self,
        kb: &mut KernelBuilder,
        a: [Reg32; 4],
        b: [Reg32; 2],
        a_is_e5m2: bool,
        b_is_e5m2: bool,
    ) {
        let d = self.regs;
        let a_ty = if a_is_e5m2 { "e5m2" } else { "e4m3" };
        let b_ty = if b_is_e5m2 { "e5m2" } else { "e4m3" };
        kb.emit_raw(format!(
            "mma.sync.aligned.m16n8k32.row.col.f32.{a_ty}.{b_ty}.f32 {{{}, {}, {}, {}}}, {{{}, {}, {}, {}}}, {{{}, {}}}, {{{}, {}, {}, {}}};",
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

    /// Returns the four underlying `f32` accumulator registers `[d0, d1, d2, d3]`.
    pub const fn regs(&self) -> [RegF32; 4] {
        self.regs
    }

    /// Scales row-0 registers (`d0, d1`) by `row0_factor` and row-1 registers (`d2, d3`) by
    /// `row1_factor` in place (`mul.f32`).
    pub fn scale_in_place_f32(
        &mut self,
        kb: &mut KernelBuilder,
        row0_factor: RegF32,
        row1_factor: RegF32,
    ) {
        kb.mul_f32_into(self.regs[0], self.regs[0], row0_factor);
        kb.mul_f32_into(self.regs[1], self.regs[1], row0_factor);
        kb.mul_f32_into(self.regs[2], self.regs[2], row1_factor);
        kb.mul_f32_into(self.regs[3], self.regs[3], row1_factor);
    }

    /// Multiplies all four `f32` accumulator registers by `factor` and returns the scaled tile.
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
