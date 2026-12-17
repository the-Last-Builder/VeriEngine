// AUTO-GENERATED PUBLIC INTERFACE HEADER for `verikernel-dsl` (`tools/ptx-dsl`) — DO NOT EDIT MANUALLY.
// Regenerate via `python3 tools/ptx-dsl/gen_dsl_api.py write`.
// Verified byte-for-byte in CI by `verikernel/scripts/audit-tcb.sh` against `rustdoc` JSON.
//
// Zero-dependency pure-`std` authoring eDSL for NVIDIA Hopper (`sm_90`/`sm_90a`) and Blackwell (`sm_120a`) canonical PTX.
// Every exported type, field, variant, trait summary, and method signature is extracted
// directly from `rustdoc` JSON with all implementation bodies stripped.

// ============================================================================
// 1. Core Builder & Shared-Memory Arena
// ============================================================================

/// Deterministic structured builder for canonical Hopper (`sm_90`/`sm_90a`) and Blackwell
/// (`sm_120a`) PTX kernels.
// traits: Clone, Debug, Send, Sync
pub struct KernelBuilder { /* opaque */ }
impl KernelBuilder {
    /// Starts building a canonical `.visible .entry <entry_name>` PTX kernel targeting `sm_120a`.
    pub fn new(entry_name: impl Into<String>) -> Self;
    /// Starts building a canonical `.visible .entry <entry_name>` PTX kernel targeting Hopper `sm_90`.
    pub fn new_sm90(entry_name: impl Into<String>) -> Self;
    /// Starts building a canonical `.visible .entry <entry_name>` PTX kernel targeting Hopper `sm_90a`.
    pub fn new_sm90a(entry_name: impl Into<String>) -> Self;
    /// Sets the entry-level `.maxnreg <max_regs>` PTX launch directive (e.g. for warp-specialized
    /// kernels pairing launch-time register bounds with `setmaxnreg.dec` / `setmaxnreg.inc`).
    pub fn maxnreg(&mut self, max_regs: u32);
    /// Declares a `.param .u64` pointer parameter and loads it into a [`Reg64`] via `ld.param.u64`.
    pub fn param_ptr(&mut self, name: impl Into<String>) -> Reg64;
    /// Declares a `.param .u32` scalar parameter and loads it into a [`Reg32`] via `ld.param.u32`.
    pub fn param_u32(&mut self, name: impl Into<String>) -> Reg32;
    /// Declares a 128-byte `.param .align 64 .b8 {name}[128]` tensor-map descriptor parameter
    /// and materializes its generic 64-bit pointer into a `%rd` register via `cvta.param.u64`
    /// for `cp.async.bulk.tensor`.
    pub fn param_tensor_map(&mut self, name: impl Into<String>) -> TensorMapHandle;
    /// Declares a static `.shared` array of `count` elements of PTX type `b8`, `b16`, `b32`,
    /// `b64`, `u32` or `f32`. Unsupported types, zero counts and layouts exceeding `u32`
    /// bytes return an error without changing the builder.
    pub fn declare_shared(&mut self, name: impl Into<String>, align: SmemAlign, elem_type: impl Into<String>, count: u32) -> Result<SmemRegion, &'static str>;
    /// Returns the cumulative aligned byte footprint of all statically declared `.shared` regions.
    pub fn static_smem_bytes(&self) -> u32;
    /// Reads thread X coordinate (`mov.u32 %r, %tid.x`).
    pub fn tid_x(&mut self) -> Reg32;
    /// Reads warp lane index (`mov.u32 %r, %laneid`).
    pub fn laneid(&mut self) -> Reg32;
    /// Computes the 32-thread warp index within a 1D CTA (`%tid.x >> 5`).
    pub fn warpid(&mut self) -> Reg32;
    /// Computes the 128-thread warpgroup index within a 1D CTA (`%tid.x >> 7`).
    pub fn warpgroup_id(&mut self) -> Reg32;
    /// Elects a single active lane in the full warp (`elect.sync _|%p, 0xffffffff`).
    pub fn elect_sync(&mut self) -> Pred;
    /// Computes bitwise predicate conjunction (`and.pred`).
    pub fn and_pred(&mut self, a: Pred, b: Pred) -> Pred;
    /// Computes bitwise predicate disjunction (`or.pred`).
    pub fn or_pred(&mut self, a: Pred, b: Pred) -> Pred;
    /// Computes predicate exclusive disjunction (`xor.pred`).
    pub fn xor_pred(&mut self, a: Pred, b: Pred) -> Pred;
    /// Reads CTA X coordinate (`mov.u32 %r, %ctaid.x`).
    pub fn ctaid_x(&mut self) -> Reg32;
    /// Reads CTA Y coordinate (`mov.u32 %r, %ctaid.y`).
    pub fn ctaid_y(&mut self) -> Reg32;
    /// Reads CTA Z coordinate (`mov.u32 %r, %ctaid.z`).
    pub fn ctaid_z(&mut self) -> Reg32;
    /// Reads grid X dimension (`mov.u32 %r, %nctaid.x`).
    pub fn nctaid_x(&mut self) -> Reg32;
    /// Reads grid Y dimension (`mov.u32 %r, %nctaid.y`).
    pub fn nctaid_y(&mut self) -> Reg32;
    /// Reads grid Z dimension (`mov.u32 %r, %nctaid.z`).
    pub fn nctaid_z(&mut self) -> Reg32;
    /// Reads this CTA's linear rank within its cluster (`mov.u32 %r, %cluster_ctarank`).
    pub fn cluster_ctarank(&mut self) -> Reg32;
    /// Materializes a 32-bit unsigned immediate (`mov.u32`).
    pub fn const_u32(&mut self, v: u32) -> Reg32;
    /// Overwrites an existing 32-bit integer register `dst` with `src` (`mov.u32`).
    pub fn assign_u32(&mut self, dst: Reg32, src: Reg32);
    /// Loads the 32-bit CTA shared-memory base address of `region` (`mov.u32 %r, <symbol>`).
    pub fn smem_base(&mut self, region: &SmemRegion) -> Reg32;
    /// Adds two 32-bit unsigned registers (`add.u32`).
    pub fn add_u32(&mut self, a: Reg32, b: Reg32) -> Reg32;
    /// Adds a 32-bit unsigned immediate to `a` (`add.u32`).
    pub fn add_u32_imm(&mut self, a: Reg32, c: u32) -> Reg32;
    /// Subtracts `b` from `a` (`sub.u32`).
    pub fn sub_u32(&mut self, a: Reg32, b: Reg32) -> Reg32;
    /// Subtracts a signed 32-bit immediate from `a` (`sub.s32`).
    pub fn sub_s32_imm(&mut self, a: Reg32, c: i32) -> Reg32;
    /// Clamps signed 32-bit register `a` below at zero (`max.s32 %r, a, 0`).
    pub fn max_s32_zero(&mut self, a: Reg32) -> Reg32;
    /// Computes the unsigned minimum of `a` and `b` (`min.u32`).
    pub fn min_u32(&mut self, a: Reg32, b: Reg32) -> Reg32;
    /// Computes the low 32 bits of `a * b` (`mul.lo.u32`).
    pub fn mul_lo_u32(&mut self, a: Reg32, b: Reg32) -> Reg32;
    /// Computes the low 32 bits of `a * c` (`mul.lo.u32`).
    pub fn mul_lo_u32_imm(&mut self, a: Reg32, c: u32) -> Reg32;
    /// Computes the low 32 bits of `a * b + c` (`mad.lo.u32`).
    pub fn mad_lo_u32(&mut self, a: Reg32, b: Reg32, c: Reg32) -> Reg32;
    /// Computes the low 32 bits of `a * c + b` (`mad.lo.u32`).
    pub fn mad_lo_u32_imm(&mut self, a: Reg32, c: u32, b: Reg32) -> Reg32;
    /// Logical right-shifts `a` by `bits` (`shr.u32`).
    pub fn shr_u32_imm(&mut self, a: Reg32, bits: u32) -> Reg32;
    /// Left-shifts `a` by `bits` (`shl.b32`).
    pub fn shl_b32_imm(&mut self, a: Reg32, bits: u32) -> Reg32;
    /// Bitwise-ANDs `a` with immediate `mask` (`and.b32`).
    pub fn and_b32_imm(&mut self, a: Reg32, mask: u32) -> Reg32;
    /// Bitwise-XORs `a` and `b` (`xor.b32`).
    pub fn xor_b32(&mut self, a: Reg32, b: Reg32) -> Reg32;
    /// Bitwise-XORs `a` with immediate `mask` in place (`xor.b32`).
    pub fn xor_b32_imm_into(&mut self, dst: Reg32, a: Reg32, mask: u32);
    /// Widening unsigned multiply `u32 * u32 -> u64` (`mul.wide.u32`).
    pub fn mul_wide_u32(&mut self, a: Reg32, b: Reg32) -> Reg64;
    /// Widening unsigned multiply by immediate `c` (`cvt.u64.u32` when `c == 1`, else `mul.wide.u32`).
    pub fn mul_wide_u32_imm(&mut self, a: Reg32, c: u32) -> Reg64;
    /// Widening signed multiply `s32 * imm -> s64` (`mul.wide.s32`).
    pub fn mul_wide_s32_imm(&mut self, a: Reg32, c: i32) -> Reg64;
    /// Widening unsigned multiply-add `a * b + acc` (`mad.wide.u32`).
    pub fn mad_wide_u32(&mut self, a: Reg32, b: Reg32, acc: Reg64) -> Reg64;
    /// Widening unsigned multiply-add `a * c + acc` (`mad.wide.u32`).
    pub fn mad_wide_u32_imm(&mut self, a: Reg32, c: u32, acc: Reg64) -> Reg64;
    /// Selects `a` when predicate `p` is true, else `b` (`selp.u32`).
    pub fn selp_u32(&mut self, a: Reg32, b: Reg32, p: Pred) -> Reg32;
    /// Selects immediate `a` when predicate `p` is true, else `b` (`selp.u32`).
    pub fn selp_u32_imm(&mut self, a: u32, b: u32, p: Pred) -> Reg32;
    /// Writes `a` into `dst` when predicate `p` is true, else `b` (`selp.u32`).
    pub fn selp_u32_into(&mut self, dst: Reg32, a: Reg32, b: Reg32, p: Pred);
    /// Writes immediate `a` into `dst` when predicate `p` is true, else register `b` (`selp.u32`).
    pub fn selp_u32_imm_into(&mut self, dst: Reg32, a: u32, b: Reg32, p: Pred);
    /// Selects `a` when predicate `p` is true, else `b` (`selp.f32`).
    pub fn selp_f32(&mut self, a: RegF32, b: RegF32, p: Pred) -> RegF32;
    /// Selects bit-exact `f32` immediate `a` when predicate `p` is true, else `b` (`selp.f32`).
    pub fn selp_f32_imm(&mut self, a: f32, b: RegF32, p: Pred) -> RegF32;
    /// Adds two 64-bit unsigned registers (`add.u64`).
    pub fn add_u64(&mut self, a: Reg64, b: Reg64) -> Reg64;
    /// Adds a 64-bit unsigned immediate to `a` (`add.u64`).
    pub fn add_u64_imm(&mut self, a: Reg64, c: u64) -> Reg64;
    /// Computes `row * row_bytes + col * elem_bytes` with wrapping `u64` addition.
    pub fn byte_offset_2d(&mut self, row: Reg32, row_bytes: u32, col: Reg32, elem_bytes: u32) -> Reg64;
    /// Computes `base + row * row_bytes + col * elem_bytes` with wrapping `u64` additions.
    pub fn global_addr_2d(&mut self, base: Reg64, row: Reg32, row_bytes: u32, col: Reg32, elem_bytes: u32) -> Reg64;
    /// Computes the low 32 bits of `%ctaid.x * block_x + %tid.x` (`mad.lo.u32`).
    /// `block_x` is an explicit stride in elements, not inferred from the launch.
    pub fn global_index_1d(&mut self, block_x: u32) -> Reg32;
    /// Computes `base + idx * elem_bytes` with wrapping `u64` addition.
    pub fn global_addr_1d(&mut self, base: Reg64, idx: Reg32, elem_bytes: u32) -> Reg64;
    /// Loads one `f32` value from global memory (`ld.global.f32`).
    pub fn ld_global_f32(&mut self, addr: Reg64) -> RegF32;
    /// Loads one `bf16` value from global memory and converts it to `f32` (`ld.global.b16` + `cvt.f32.bf16`).
    pub fn ld_global_bf16_as_f32(&mut self, addr: Reg64) -> RegF32;
    /// Loads one `u32` value from global memory (`ld.global.u32`).
    pub fn ld_global_u32(&mut self, addr: Reg64) -> Reg32;
    /// Loads one `u64` value from global memory at `ptr + byte_offset` (`ld.global.u64`).
    pub fn ld_global_u64(&mut self, ptr: Reg64, byte_offset: i32) -> Reg64;
    /// Loads one signed 32-bit integer from global memory at `ptr + byte_offset` (`ld.global.s32`).
    pub fn ld_global_s32(&mut self, ptr: Reg64, byte_offset: i32) -> Reg32;
    /// Loads four 32-bit words (16 bytes) from global memory at `ptr + byte_offset` (`ld.global.v4.b32`).
    pub fn ld_global_v4_b32(&mut self, ptr: Reg64, byte_offset: i32) -> [Reg32; 4];
    /// Stores four 32-bit words (16 bytes) to global memory at `ptr + byte_offset` (`st.global.v4.b32`).
    pub fn st_global_v4_b32(&mut self, ptr: Reg64, byte_offset: i32, vals: [Reg32; 4]);
    /// Loads four `f32` values (16 bytes) from global memory at `ptr + byte_offset` (`ld.global.v4.f32`).
    pub fn ld_global_v4_f32(&mut self, ptr: Reg64, byte_offset: i32) -> [RegF32; 4];
    /// Stores four `f32` values (16 bytes) to global memory at `ptr + byte_offset` (`st.global.v4.f32`).
    pub fn st_global_v4_f32(&mut self, ptr: Reg64, byte_offset: i32, vals: [RegF32; 4]);
    /// Unpacks a packed `bf16x2` 32-bit register into `(lo, hi)` `f32` registers (`mov.b32` + `cvt.f32.bf16`).
    pub fn unpack_bf16x2_to_f32(&mut self, packed: Reg32) -> (RegF32, RegF32);
    /// Loads one zero-extended `u8` byte from global memory into a [`Reg32`] (`ld.global.u8`).
    pub fn ld_global_u8_u32(&mut self, addr: Reg64) -> Reg32;
    /// Loads one `f32` value from CTA shared memory (`ld.shared.f32`).
    pub fn ld_shared_f32(&mut self, addr: Reg32) -> RegF32;
    /// Stores one `f32` value to CTA shared memory (`st.shared.f32`).
    pub fn st_shared_f32(&mut self, addr: Reg32, val: RegF32);
    /// Loads one `u32` value from CTA shared memory (`ld.shared.u32`).
    pub fn ld_shared_u32(&mut self, addr: Reg32) -> Reg32;
    /// Stores one `u32` value to CTA shared memory (`st.shared.u32`).
    pub fn st_shared_u32(&mut self, addr: Reg32, val: Reg32);
    /// Loads one zero-extended `u8` byte from CTA shared memory into a [`Reg32`] (`ld.shared.u8`).
    pub fn ld_shared_u8_u32(&mut self, addr: Reg32) -> Reg32;
    /// Stores one `f32` value to global memory (`st.global.f32`).
    pub fn st_global_f32(&mut self, addr: Reg64, val: RegF32);
    /// Stores one 32-bit word to global memory (`st.global.b32`).
    pub fn st_global_b32(&mut self, addr: Reg64, val: Reg32);
    /// Stores one 32-bit unsigned integer to global memory (`st.global.u32`).
    pub fn st_global_u32(&mut self, addr: Reg64, val: Reg32);
    /// Packs two `f32` values into a `bf16x2` 32-bit register with round-to-nearest-even (`cvt.rn.bf16x2.f32`).
    pub fn cvt_rn_bf16x2_f32(&mut self, hi: RegF32, lo: RegF32) -> Reg32;
    /// Converts `val` to `bf16` with round-to-nearest-even and stores to global memory (`cvt.rn.bf16.f32` + `st.global.b16`).
    pub fn st_global_f32_as_bf16(&mut self, addr: Reg64, val: RegF32);
    /// Packs two `f32` values into `e4m3x2` with finite saturation and stores 2 bytes to global memory (`cvt.rn.satfinite.e4m3x2.f32` + `st.global.b16`).
    pub fn st_global_f32x2_as_e4m3x2(&mut self, addr: Reg64, hi: RegF32, lo: RegF32);
    /// Quantizes `(hi, lo)` `f32` values to `e4m3x2` with finite saturation and widens back to `(lo, hi)` `f32` (`cvt.rn.satfinite.e4m3x2.f32` + `cvt.rn.f16x2.e4m3x2` + `mov.b32` + `cvt.f32.f16`).
    pub fn round_e4m3x2_f32(&mut self, hi: RegF32, lo: RegF32) -> (RegF32, RegF32);
    /// Loads two packed `e4m3` bytes from global memory and widens them to `(lo, hi)` `f32` (`ld.global.b16` + `cvt.rn.f16x2.e4m3x2` + `mov.b32` + `cvt.f32.f16`).
    pub fn ld_global_e4m3x2_as_f32(&mut self, addr: Reg64) -> (RegF32, RegF32);
    /// Widens four packed `e4m3` bytes to `f32` in increasing byte order, least significant byte first.
    pub fn unpack_e4m3x4_to_f32(&mut self, packed: Reg32) -> [RegF32; 4];
    /// Packs two `f32` values into `e4m3x2` with finite saturation (`cvt.rn.satfinite.e4m3x2.f32`) and zero-extends into a 32-bit register (`mov.b32` pair).
    pub fn cvt_rn_satfinite_e4m3x4_f32(&mut self, v3: RegF32, v2: RegF32, v1: RegF32, v0: RegF32) -> Reg32;
    /// Packs two `f32` values into `e5m2x2` with finite saturation and stores 2 bytes to global memory (`cvt.rn.satfinite.e5m2x2.f32` + `st.global.b16`).
    pub fn st_global_f32x2_as_e5m2x2(&mut self, addr: Reg64, hi: RegF32, lo: RegF32);
    /// Loads two packed `e5m2` bytes from global memory and converts them into a packed `f16x2` 32-bit register (`ld.global.b16` + `cvt.rn.f16x2.e5m2x2`).
    pub fn ld_global_e5m2x2_as_f16x2(&mut self, addr: Reg64) -> Reg32;
    /// Stores one `m8n8` `b16` matrix from registers to shared memory across the warp (`stmatrix.sync.aligned.m8n8.x1[.trans].shared.b16`).
    pub fn stmatrix_x1_b16(&mut self, smem_addr: Reg32, r0: Reg32, trans: bool);
    /// Stores two `m8n8` `b16` matrices from registers to shared memory across the warp (`stmatrix.sync.aligned.m8n8.x2[.trans].shared.b16`).
    pub fn stmatrix_x2_b16(&mut self, smem_addr: Reg32, regs: [Reg32; 2], trans: bool);
    /// Stores four `m8n8` `b16` matrices from registers to shared memory across the warp (`stmatrix.sync.aligned.m8n8.x4[.trans].shared.b16`).
    pub fn stmatrix_x4_b16(&mut self, smem_addr: Reg32, regs: [Reg32; 4], trans: bool);
    /// Encodes a 64-bit Hopper GMMA shared-memory matrix descriptor from CTA shared address `smem_addr`
    /// and `swizzle` (using canonical `lbo_bytes = 16` and `sbo_bytes = 8 * swizzle.row_bytes()`).
    pub fn gmma_smem_desc(&mut self, smem_addr: Reg32, swizzle: SwizzleLayout) -> Reg64;
    /// Advances a 64-bit Hopper GMMA shared-memory descriptor by `byte_delta` bytes (`byte_delta >> 4` descriptor units).
    pub fn gmma_desc_add_byte_offset(&mut self, desc: Reg64, byte_delta: u32) -> Reg64;
    /// Enforces warpgroup register-to-async-MMA ordering (`wgmma.fence.sync.aligned`).
    pub fn wgmma_fence(&mut self);
    /// Commits all preceding `wgmma.mma_async` instructions into a FIFO group (`wgmma.commit_group.sync.aligned`).
    pub fn wgmma_commit_group(&mut self);
    /// Waits until at most `max_pending` committed `wgmma` groups remain in flight (`wgmma.wait_group.sync.aligned`).
    pub fn wgmma_wait_group(&mut self, max_pending: u32);
    /// Issues Hopper SS `wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16` with shared A and B descriptors (`n = d.len() * 2`).
    pub fn wgmma_ss_bf16_f32(&mut self, d: &[RegF32], a_desc: Reg64, b_desc: Reg64, scale_d: bool) -> Result<(), &'static str>;
    /// Issues Hopper SS `wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16` with explicit A/B transpose flags (`n = d.len() * 2`).
    pub fn wgmma_ss_bf16_f32_trans(&mut self, d: &[RegF32], a_desc: Reg64, b_desc: Reg64, scale_d: bool, trans_a: bool, trans_b: bool) -> Result<(), &'static str>;
    /// Issues Hopper RS `wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16` with register A fragment and K-major shared B descriptor (`n = d.len() * 2`).
    pub fn wgmma_rs_bf16_f32(&mut self, d: &[RegF32], a_regs: [Reg32; 4], b_desc: Reg64, scale_d: bool) -> Result<(), &'static str>;
    /// Issues Hopper RS `wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16` with register A fragment and transposed (MN-major) shared B descriptor (`n = d.len() * 2`).
    pub fn wgmma_rs_bf16_f32_trans_b(&mut self, d: &[RegF32], a_regs: [Reg32; 4], b_desc: Reg64, scale_d: bool) -> Result<(), &'static str>;
    /// Issues Hopper SS `wgmma.mma_async.sync.aligned.m64n{n}k16.f32.f16.f16` with shared A and B descriptors (`n = d.len() * 2`).
    pub fn wgmma_ss_f16_f32(&mut self, d: &[RegF32], a_desc: Reg64, b_desc: Reg64, scale_d: bool) -> Result<(), &'static str>;
    /// Issues Hopper SS `wgmma.mma_async.sync.aligned.m64n{n}k16.f32.f16.f16` with explicit A/B transpose flags (`n = d.len() * 2`).
    pub fn wgmma_ss_f16_f32_trans(&mut self, d: &[RegF32], a_desc: Reg64, b_desc: Reg64, scale_d: bool, trans_a: bool, trans_b: bool) -> Result<(), &'static str>;
    /// Issues Hopper RS `wgmma.mma_async.sync.aligned.m64n{n}k16.f32.f16.f16` with register A fragment and K-major shared B descriptor (`n = d.len() * 2`).
    pub fn wgmma_rs_f16_f32(&mut self, d: &[RegF32], a_regs: [Reg32; 4], b_desc: Reg64, scale_d: bool) -> Result<(), &'static str>;
    /// Issues Hopper RS `wgmma.mma_async.sync.aligned.m64n{n}k16.f32.f16.f16` with register A fragment and transposed (MN-major) shared B descriptor (`n = d.len() * 2`).
    pub fn wgmma_rs_f16_f32_trans_b(&mut self, d: &[RegF32], a_regs: [Reg32; 4], b_desc: Reg64, scale_d: bool) -> Result<(), &'static str>;
    /// Issues Hopper SS FP8 `wgmma.mma_async.sync.aligned.m64n{n}k32.f32.{e4m3|e5m2}.{e4m3|e5m2}` with shared A and B descriptors (`n = d.len() * 2`).
    pub fn wgmma_ss_fp8_f32(&mut self, d: &[RegF32], a_desc: Reg64, b_desc: Reg64, a_is_e5m2: bool, b_is_e5m2: bool, scale_d: bool) -> Result<(), &'static str>;
    /// Issues Hopper RS FP8 `wgmma.mma_async.sync.aligned.m64n{n}k32.f32.{e4m3|e5m2}.{e4m3|e5m2}` with register A fragment and shared B descriptor (`n = d.len() * 2`).
    pub fn wgmma_rs_fp8_f32(&mut self, d: &[RegF32], a_regs: [Reg32; 4], b_desc: Reg64, a_is_e5m2: bool, b_is_e5m2: bool, scale_d: bool) -> Result<(), &'static str>;
    /// Loads two `m8n8` `b16` matrices from shared memory across the warp (`ldmatrix.sync.aligned.m8n8.x2.shared.b16`).
    pub fn ldmatrix_x2_b16(&mut self, smem_addr: Reg32) -> [Reg32; 2];
    /// Loads two transposed `m8n8` `b16` matrices from shared memory across the warp (`ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16`).
    pub fn ldmatrix_x2_trans_b16(&mut self, smem_addr: Reg32) -> [Reg32; 2];
    /// Loads four `m8n8` `b16` matrices from shared memory across the warp (`ldmatrix.sync.aligned.m8n8.x4.shared.b16`).
    pub fn ldmatrix_x4_b16(&mut self, smem_addr: Reg32) -> [Reg32; 4];
    /// Loads four transposed `m8n8` `b16` matrices from shared memory across the warp (`ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16`).
    pub fn ldmatrix_x4_trans_b16(&mut self, smem_addr: Reg32) -> [Reg32; 4];
    /// Issues a 16-byte cache-global async copy with dynamic `src_size` zero-fill (`cp.async.cg.shared.global`).
    pub fn cp_async_16b_zfill(&mut self, smem_addr: Reg32, global_addr: Reg64, src_size: Reg32);
    /// Performs a relaxed scoped global `f32` atomic add and returns the previous value (`atom.<scope>.global.add.f32`).
    pub fn atom_add_global_f32(&mut self, scope: AtomicScope, addr: Reg64, val: RegF32) -> RegF32;
    /// Performs a relaxed scoped global `u32` atomic add and returns the previous value (`atom.<scope>.global.add.u32`).
    pub fn atom_add_global_u32(&mut self, scope: AtomicScope, addr: Reg64, val: Reg32) -> Reg32;
    /// Performs a relaxed scoped global `f32` reduction add without returning a value (`red.<scope>.global.add.f32`).
    pub fn red_add_global_f32(&mut self, scope: AtomicScope, addr: Reg64, val: RegF32);
    /// Performs a relaxed scoped global `u32` reduction add without returning a value (`red.<scope>.global.add.u32`).
    pub fn red_add_global_u32(&mut self, scope: AtomicScope, addr: Reg64, val: Reg32);
    /// Performs a CTA shared-memory `f32` atomic add and returns the previous value (`atom.shared.add.f32`).
    pub fn atom_add_shared_f32(&mut self, addr: Reg32, val: RegF32) -> RegF32;
    /// Performs a CTA shared-memory `u32` atomic add and returns the previous value (`atom.shared.add.u32`).
    pub fn atom_add_shared_u32(&mut self, addr: Reg32, val: Reg32) -> Reg32;
    /// Materializes a bit-exact `f32` immediate (`mov.f32 %f, 0f...`).
    pub fn const_f32(&mut self, val: f32) -> RegF32;
    /// Overwrites an existing `f32` register `dst` with `src` (`mov.f32`).
    pub fn assign_f32(&mut self, dst: RegF32, src: RegF32);
    /// Adds two `f32` registers (`add.f32`).
    pub fn add_f32(&mut self, a: RegF32, b: RegF32) -> RegF32;
    /// Adds a bit-exact `f32` immediate to `a` (`add.f32`).
    pub fn add_f32_imm(&mut self, a: RegF32, c: f32) -> RegF32;
    /// Adds `a` and `b` in place into `dst` (`add.f32`).
    pub fn add_f32_into(&mut self, dst: RegF32, a: RegF32, b: RegF32);
    /// Subtracts `b` from `a` (`sub.f32`).
    pub fn sub_f32(&mut self, a: RegF32, b: RegF32) -> RegF32;
    /// Multiplies two `f32` registers (`mul.f32`).
    pub fn mul_f32(&mut self, a: RegF32, b: RegF32) -> RegF32;
    /// Multiplies `a` and `b` in place into `dst` (`mul.f32`).
    pub fn mul_f32_into(&mut self, dst: RegF32, a: RegF32, b: RegF32);
    /// Multiplies `a` by a bit-exact `f32` immediate (`mul.f32`).
    pub fn mul_f32_imm(&mut self, a: RegF32, c: f32) -> RegF32;
    /// Computes fused multiply-add `a * b + c` with round-to-nearest-even (`fma.rn.f32`).
    pub fn fma_f32(&mut self, a: RegF32, b: RegF32, c: RegF32) -> RegF32;
    /// Computes fused multiply-add `dst = a * b + c` in place (`fma.rn.f32`).
    pub fn fma_f32_into(&mut self, dst: RegF32, a: RegF32, b: RegF32, c: RegF32);
    /// Computes fused multiply-add `a * b + c` with round-toward-negative-infinity (`fma.rm.f32`).
    pub fn fma_rm_f32(&mut self, a: RegF32, b: RegF32, c: RegF32) -> RegF32;
    /// Clamps an `f32` value to `[0.0, 1.0]` (`cvt.sat.f32.f32`).
    pub fn cvt_sat_f32(&mut self, a: RegF32) -> RegF32;
    /// Reinterprets the 32 IEEE-754 bits of an `f32` register as a `u32` register (`mov.b32`).
    pub fn f32_to_bits_u32(&mut self, a: RegF32) -> Reg32;
    /// Reinterprets a 32-bit `u32` bit pattern as an `f32` register (`mov.b32`).
    pub fn bits_u32_to_f32(&mut self, a: Reg32) -> RegF32;
    /// Computes IEEE `f32` absolute value (`abs.f32`).
    pub fn abs_f32(&mut self, a: RegF32) -> RegF32;
    /// Computes IEEE `f32` negation (`neg.f32`).
    pub fn neg_f32(&mut self, a: RegF32) -> RegF32;
    /// Computes IEEE `f32` minimum of `a` and `b` (`min.f32`).
    pub fn min_f32(&mut self, a: RegF32, b: RegF32) -> RegF32;
    /// Computes IEEE `f32` maximum of `a` and `b` (`max.f32`).
    pub fn max_f32(&mut self, a: RegF32, b: RegF32) -> RegF32;
    /// Divides `a` by `b` with round-to-nearest-even (`div.rn.f32`).
    pub fn div_rn_f32(&mut self, a: RegF32, b: RegF32) -> RegF32;
    /// Computes IEEE round-to-nearest-even reciprocal `1 / a` (`rcp.rn.f32`).
    pub fn rcp_rn_f32(&mut self, a: RegF32) -> RegF32;
    /// Computes IEEE round-to-nearest-even square root (`sqrt.rn.f32`).
    pub fn sqrt_rn_f32(&mut self, a: RegF32) -> RegF32;
    /// Converts signed 32-bit integer `a` to `f32` with round-to-nearest-even (`cvt.rn.f32.s32`).
    pub fn cvt_rn_f32_s32(&mut self, a: Reg32) -> RegF32;
    /// Converts unsigned 32-bit integer `a` to `f32` with round-to-nearest-even (`cvt.rn.f32.u32`).
    pub fn cvt_rn_f32_u32(&mut self, a: Reg32) -> RegF32;
    /// Converts `f32` to signed 32-bit integer with round-to-nearest-even (`cvt.rni.s32.f32`).
    pub fn cvt_rni_s32_f32(&mut self, a: RegF32) -> Reg32;
    /// Computes hardware approximate reciprocal square root (`rsqrt.approx.f32`).
    pub fn rsqrt_approx_f32(&mut self, a: RegF32) -> RegF32;
    /// Computes hardware approximate base-2 exponential (`ex2.approx.f32`).
    pub fn ex2_approx_f32(&mut self, a: RegF32) -> RegF32;
    /// Computes hardware approximate flush-to-zero base-2 exponential (`ex2.approx.ftz.f32`).
    pub fn ex2_approx_ftz_f32(&mut self, a: RegF32) -> RegF32;
    /// Computes hardware approximate base-2 logarithm (`lg2.approx.f32`).
    pub fn lg2_approx_f32(&mut self, a: RegF32) -> RegF32;
    /// Computes hardware approximate flush-to-zero base-2 logarithm (`lg2.approx.ftz.f32`).
    pub fn lg2_approx_ftz_f32(&mut self, a: RegF32) -> RegF32;
    /// Computes hardware approximate sine (`sin.approx.f32`).
    pub fn sin_approx_f32(&mut self, a: RegF32) -> RegF32;
    /// Computes hardware approximate flush-to-zero sine (`sin.approx.ftz.f32`).
    pub fn sin_approx_ftz_f32(&mut self, a: RegF32) -> RegF32;
    /// Computes hardware approximate cosine (`cos.approx.f32`).
    pub fn cos_approx_f32(&mut self, a: RegF32) -> RegF32;
    /// Computes hardware approximate flush-to-zero cosine (`cos.approx.ftz.f32`).
    pub fn cos_approx_ftz_f32(&mut self, a: RegF32) -> RegF32;
    /// Computes hardware approximate flush-to-zero reciprocal (`rcp.approx.ftz.f32`).
    pub fn rcp_approx_ftz_f32(&mut self, a: RegF32) -> RegF32;
    /// Exchanges one `f32` value with the warp lane at XOR distance `offset` (`shfl.sync.bfly.b32`).
    pub fn shfl_bfly_f32(&mut self, val: RegF32, offset: u32) -> RegF32;
    /// Exchanges one `u32` value with the warp lane at XOR distance `offset` (`shfl.sync.bfly.b32`).
    pub fn shfl_bfly_u32(&mut self, val: Reg32, offset: u32) -> Reg32;
    /// Shifts one `f32` value down by `offset` lanes within the full warp (`shfl.sync.down.b32`).
    pub fn shfl_down_f32(&mut self, val: RegF32, offset: u32) -> RegF32;
    /// Shifts one `u32` value down by `offset` lanes within the full warp (`shfl.sync.down.b32`).
    pub fn shfl_down_u32(&mut self, val: Reg32, offset: u32) -> Reg32;
    /// Broadcasts one `f32` value from `src_lane` across the full warp (`shfl.sync.idx.b32`).
    pub fn shfl_idx_f32(&mut self, val: RegF32, src_lane: u32) -> RegF32;
    /// Broadcasts one `u32` value from `src_lane` across the full warp (`shfl.sync.idx.b32`).
    pub fn shfl_idx_u32(&mut self, val: Reg32, src_lane: u32) -> Reg32;
    /// Full-warp (`0xffffffff`) 5-step butterfly sum reduction across all 32 lanes.
    pub fn warp_reduce_sum_f32(&mut self, val: RegF32) -> RegF32;
    /// Commits all prior `cp.async` transfers into a completion group (`cp.async.commit_group`).
    pub fn cp_async_commit_group(&mut self);
    /// Waits until at most `pending` committed `cp.async` groups remain in flight (`cp.async.wait_group`).
    pub fn cp_async_wait_group(&mut self, pending: u32);
    /// Issues `fence.proxy.async.shared::cta;` to make prior generic shared-memory writes visible
    /// to subsequent `cp.async.bulk` / `cp.async.bulk.tensor` shared-to-global transfers.
    pub fn fence_proxy_async_shared_cta(&mut self);
    /// Issues `fence.mbarrier_init.release.cluster;` to publish preceding `mbarrier.init` calls.
    pub fn fence_mbarrier_init_release_cluster(&mut self);
    /// Issues `fence.proxy.alias;` to order aliased multicast (`multimem`) and unicast generic proxies.
    pub fn fence_proxy_alias(&mut self);
    /// Performs a release-ordered scoped global `u32` store (`st.release.<scope>.global.u32`).
    pub fn st_release_global_u32(&mut self, scope: AtomicScope, addr: Reg64, val: Reg32);
    /// Emits a wraparound-safe modular `ld.acquire.<scope>.global.u32` spin-wait until `(*addr - target) >= 0` in signed 32-bit arithmetic.
    pub fn spin_acquire_u32_at_least(&mut self, scope: AtomicScope, addr: Reg64, target: Reg32);
    /// Performs a Hopper `sm_90a` NVSwitch release-ordered multicast `u32` add reduction (`multimem.red.release.<scope>.global.add.u32`).
    pub fn multimem_red_release_add_u32(&mut self, scope: AtomicScope, addr: Reg64, val: u32);
    /// Performs a Hopper `sm_90a` NVSwitch multicast 128-bit `f32` sum load-reduce (`multimem.ld_reduce.relaxed.<scope>.global.add.v4.f32`).
    pub fn multimem_ld_reduce_add_v4_f32(&mut self, scope: AtomicScope, addr: Reg64) -> [RegF32; 4];
    /// Performs a Hopper `sm_90a` NVSwitch multicast 128-bit `bf16x2` FP32-accumulated sum load-reduce (`multimem.ld_reduce.relaxed.<scope>.global.add.acc::f32.v4.bf16x2`).
    pub fn multimem_ld_reduce_add_v4_bf16x2_acc_f32(&mut self, scope: AtomicScope, addr: Reg64) -> [Reg32; 4];
    /// Performs a Hopper `sm_90a` NVSwitch multicast 128-bit `bf16x2` vector store (`multimem.st.relaxed.<scope>.global.v4.bf16x2`).
    pub fn multimem_st_v4_bf16x2(&mut self, scope: AtomicScope, addr: Reg64, vals: [Reg32; 4]);
    /// Commits all prior `bulk_group` TMA S2G transfers into one FIFO completion group.
    pub fn cp_async_bulk_commit_group(&mut self);
    /// Waits until at most `max_pending` committed `bulk_group` TMA S2G transfers remain in flight.
    pub fn cp_async_bulk_wait_group(&mut self, max_pending: u32);
    /// Waits until shared-memory reads for all but `max_pending` committed `bulk_group` S2G
    /// transfers have completed, allowing safe shared-memory reuse.
    pub fn cp_async_bulk_wait_group_read(&mut self, max_pending: u32);
    /// Waits for prior Programmatic Dependent Launch grid dependencies (`griddepcontrol.wait`).
    pub fn pdl_wait(&mut self);
    /// Signals dependent grids to launch under Programmatic Dependent Launch (`griddepcontrol.launch_dependents`).
    pub fn pdl_launch_dependents(&mut self);
    /// Synchronizes all threads within the CTA at barrier 0 (`bar.sync 0`).
    pub fn bar_sync(&mut self);
    /// Synchronizes `thread_count` threads on named barrier `bar_id` (`bar.sync {bar_id}, {thread_count}`).
    pub fn bar_sync_named(&mut self, bar_id: u32, thread_count: u32);
    /// Arrives without waiting on named barrier `bar_id` for `thread_count` participating threads (`bar.arrive {bar_id}, {thread_count}`).
    pub fn bar_arrive_named(&mut self, bar_id: u32, thread_count: u32);
    /// Increases the calling warpgroup's register budget to `reg_count` (`setmaxnreg.inc.sync.aligned.u32`).
    pub fn setmaxnreg_inc(&mut self, reg_count: u32);
    /// Decreases the calling warpgroup's register budget to `reg_count` (`setmaxnreg.dec.sync.aligned.u32`).
    pub fn setmaxnreg_dec(&mut self, reg_count: u32);
    /// Arrives at and waits on the cluster-wide CTA barrier (`barrier.cluster.arrive` + `barrier.cluster.wait`).
    pub fn cluster_sync(&mut self);
    /// Compares `f32` `a > b` into a predicate register (`setp.gt.f32`).
    pub fn setp_gt_f32(&mut self, a: RegF32, b: RegF32) -> Pred;
    /// Compares `f32` `a >= b` into a predicate register (`setp.ge.f32`).
    pub fn setp_ge_f32(&mut self, a: RegF32, b: RegF32) -> Pred;
    /// Compares `f32` `a < b` into a predicate register (`setp.lt.f32`).
    pub fn setp_lt_f32(&mut self, a: RegF32, b: RegF32) -> Pred;
    /// Compares `f32` `a <= b` into a predicate register (`setp.le.f32`).
    pub fn setp_le_f32(&mut self, a: RegF32, b: RegF32) -> Pred;
    /// Compares `f32` `a == b` into a predicate register (`setp.eq.f32`).
    pub fn setp_eq_f32(&mut self, a: RegF32, b: RegF32) -> Pred;
    /// Compares `f32` `a != b` into a predicate register (`setp.ne.f32`).
    pub fn setp_ne_f32(&mut self, a: RegF32, b: RegF32) -> Pred;
    /// Compares unsigned `a >= b` into a predicate register (`setp.ge.u32`).
    pub fn setp_ge_u32(&mut self, a: Reg32, b: Reg32) -> Pred;
    /// Compares signed `a >= imm` into a predicate register (`setp.ge.s32`).
    pub fn setp_ge_s32_imm(&mut self, a: Reg32, imm: i32) -> Pred;
    /// Compares unsigned `a < b` into a predicate register (`setp.lt.u32`).
    pub fn setp_lt_u32(&mut self, a: Reg32, b: Reg32) -> Pred;
    /// Compares unsigned `a < c` into a predicate register (`setp.lt.u32`).
    pub fn setp_lt_u32_imm(&mut self, a: Reg32, c: u32) -> Pred;
    /// Compares unsigned `a > b` into a predicate register (`setp.gt.u32`).
    pub fn setp_gt_u32(&mut self, a: Reg32, b: Reg32) -> Pred;
    /// Compares unsigned `a == b` into a predicate register (`setp.eq.u32`).
    pub fn setp_eq_u32(&mut self, a: Reg32, b: Reg32) -> Pred;
    /// Compares unsigned `a == c` into a predicate register (`setp.eq.u32`).
    pub fn setp_eq_u32_imm(&mut self, a: Reg32, c: u32) -> Pred;
    /// Compares unsigned `a != c` into a predicate register (`setp.ne.u32`).
    pub fn setp_ne_u32_imm(&mut self, a: Reg32, c: u32) -> Pred;
    /// Branches to the kernel exit label `L_DONE` when `cond` is true.
    pub fn return_if(&mut self, cond: Pred);
    /// Emits a structured conditional block executed when `cond` is true.
    pub fn if_then(&mut self, cond: Pred, body: impl FnOnce(&mut Self));
    /// Emits a structured two-branch conditional selecting `then_body` or `else_body` on `cond`.
    pub fn if_else(&mut self, cond: Pred, then_body: impl FnOnce(&mut Self), else_body: impl FnOnce(&mut Self));
    /// Emits a canonical `while (iv <= bound)` signed loop with `iv += 1` back-edge.
    pub fn while_le_s32(&mut self, iv: Reg32, bound: Reg32, body: impl FnOnce(&mut Self, Reg32));
    /// Emits a canonical `while (iv < bound)` unsigned loop with `iv += step` back-edge.
    pub fn while_lt_u32_step(&mut self, iv: Reg32, bound: Reg32, step: u32, body: impl FnOnce(&mut Self, Reg32));
    /// Returns the same PTX and static shared byte count as `finish`, plus optional untrusted
    /// JSON candidates for index, address, guard and loop expansions. No annotations are needed.
    /// Missing, ambiguous or over-budget metadata yields `None` without changing PTX.
    pub fn finish_with_hints(self) -> (String, u32, Option<String>);
    /// Finishes construction and emits deterministic canonical `.version 8.7` PTX for the configured target.
    pub fn finish(self) -> (String, u32);
}

/// Aligned sub-allocator over a module-scope `.extern .shared .align <N> .b8 <name>[]` arena.
// traits: Clone, Debug, Eq, PartialEq, Send, Sync
pub struct ExternSmemArena { /* opaque */ }
impl ExternSmemArena {
    /// Declares `.extern .shared .align 128 .b8 {name}[];` on `kb` and starts an arena at offset 0.
    /// Subsequent [`Self::alloc`] calls with stricter alignment automatically promote the emitted
    /// `.extern .shared .align` directive when [`SmemSlice::addr`] or [`Self::base_addr`] is used.
    pub fn declare(kb: &mut KernelBuilder, name: impl Into<String>) -> Self;
    /// Declares `.extern .shared .align <align> .b8 {name}[];` on `kb` with an explicit fixed
    /// arena alignment and starts an arena at offset 0.
    pub fn declare_aligned(kb: &mut KernelBuilder, name: impl Into<String>, align: SmemAlign) -> Self;
    /// Returns the PTX symbol name of this `.extern .shared` arena.
    pub fn name(&self) -> &str;
    /// Sub-allocates `bytes` aligned to `align`, returning a typed [`SmemSlice`].
    pub fn alloc(&mut self, bytes: u32, align: SmemAlign) -> SmemSlice;
    /// Total byte size reserved across all sub-allocations in this arena.
    pub fn total_bytes(&self) -> u32;
    /// Loads the 32-bit CTA shared-memory base address of this dynamic arena.
    pub fn base_addr(&self, kb: &mut KernelBuilder) -> Reg32;
}

/// Handle to a statically declared `.shared` memory symbol and its compile-time layout.
// traits: Clone, Debug, Eq, PartialEq, Send, Sync
pub struct SmemRegion { /* opaque */ }
impl SmemRegion {
    /// Returns the PTX symbol name of this shared-memory region.
    pub fn name(&self) -> &str;
    /// Returns the declared alignment of this region in bytes.
    pub fn align(&self) -> u32;
    /// Returns the total byte footprint of this region.
    pub fn size_bytes(&self) -> u32;
}

/// Typed sub-allocated slice within an [`ExternSmemArena`], carrying its arena symbol,
/// aligned byte offset, and byte size.
// traits: Clone, Debug, Eq, PartialEq, Send, Sync
pub struct SmemSlice { /* opaque */ }
impl SmemSlice {
    /// Returns the aligned byte offset of this slice from the start of its arena.
    pub fn offset(&self) -> u32;
    /// Returns the byte length reserved for this slice.
    pub fn size_bytes(&self) -> u32;
    /// Computes the 32-bit CTA shared-memory address of this slice (`arena_base + offset`).
    pub fn addr(&self, kb: &mut KernelBuilder) -> Reg32;
}

/// Handle to a 128-byte `.param .align 64 .b8 <name>[128]` tensor-map descriptor parameter,
/// materialized into a 64-bit generic pointer register (`cvta.param.u64 %rd, <name>`) as required by
/// Hopper (`sm_90a`) and Blackwell (`sm_120a`) `cp.async.bulk.tensor`.
// traits: Clone, Debug, Display, Eq, PartialEq, Send, Sync
pub struct TensorMapHandle { /* opaque */ }
impl TensorMapHandle {
    /// Returns the PTX parameter name of this tensor-map descriptor.
    pub fn name(&self) -> &str;
    /// Returns the 64-bit generic pointer register holding this descriptor's address.
    pub fn reg(&self) -> Reg64;
    /// Emits a rank-generic (`1..=5` innermost-first coordinates) TMA global-to-shared tile load
    /// (`cp.async.bulk.tensor.{rank}d.shared::cta.global.tile.mbarrier::complete_tx::bytes`)
    /// into `dst_smem`, completing transaction bytes on `mbar`.
    pub fn load_g2s(&self, kb: &mut KernelBuilder, dst_smem: Reg32, coords: &[Reg32], mbar: &Mbarrier) -> Result<(), &'static str>;
    /// Emits a Hopper cluster-multicast TMA global-to-shared tile load
    /// (`cp.async.bulk.tensor.{rank}d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster`)
    /// broadcasting into the CTAs selected by `cta_mask` and completing bytes on `mbar`.
    pub fn load_g2s_multicast(&self, kb: &mut KernelBuilder, dst_smem: Reg32, coords: &[Reg32], mbar: &Mbarrier, cta_mask: u16) -> Result<(), &'static str>;
    /// Emits a rank-generic (`1..=5` innermost-first coordinates) TMA shared-to-global tile store
    /// (`cp.async.bulk.tensor.{rank}d.global.shared::cta.tile.bulk_group`) from `src_smem`.
    pub fn store_s2g(&self, kb: &mut KernelBuilder, coords: &[Reg32], src_smem: Reg32) -> Result<(), &'static str>;
}

// ============================================================================
// 2. High-Level PTX Primitives
// ============================================================================

/// Align-16 asynchronous transaction barrier handle (`mbarrier.shared::cta.b64`),
/// backed either by a statically declared `.shared` symbol or a CTA shared-memory address
/// register (e.g., from an `ExternSmemArena` `SmemSlice`).
// traits: Clone, Debug, Send, Sync
pub struct Mbarrier { /* opaque */ }
impl Mbarrier {
    /// Declares a static `.shared .align 16 .b64 <name>[1];` barrier unless the layout overflows.
    pub fn declare(kb: &mut KernelBuilder, name: impl Into<String>) -> Result<Self, &'static str>;
    /// Wraps a CTA shared-memory address register (e.g., from `SmemSlice::addr`) as an `Mbarrier`.
    pub fn from_addr(addr: Reg32) -> Self;
    /// Initializes the barrier with `expected_arrivals` without issuing a cluster release fence
    /// (`mbarrier.init.shared::cta.b64`), for batching multiple initializations before one
    /// `KernelBuilder::fence_mbarrier_init_release_cluster`.
    pub fn init_cta_nofence(&self, kb: &mut KernelBuilder, expected_arrivals: u32);
    /// Initializes the barrier with `expected_arrivals` and issues
    /// `fence.mbarrier_init.release.cluster;`.
    pub fn init_cta(&self, kb: &mut KernelBuilder, expected_arrivals: u32);
    /// Initializes the barrier on elected thread `is_t0`, issues
    /// `fence.mbarrier_init.release.cluster`, and synchronizes all CTAs in the cluster.
    pub fn init_and_cluster_sync(&self, kb: &mut KernelBuilder, is_t0: Pred, expected_arrivals: u32);
    /// Arms this CTA mbarrier to expect `bytes` of asynchronous transaction completions (`mbarrier.arrive.expect_tx.shared::cta.b64`).
    pub fn expect_tx_cta(&self, kb: &mut KernelBuilder, bytes: u32);
    /// Signals a plain thread arrival on this CTA mbarrier without modifying expected transaction bytes (`mbarrier.arrive.shared::cta.b64`).
    pub fn arrive_cta(&self, kb: &mut KernelBuilder);
    /// Remaps both `local_dst_addr` and `self` to `peer_rank` via `mapa.shared::cluster.u32`
    /// and issues `st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.f32`.
    pub fn st_async_f32_to_rank(&self, kb: &mut KernelBuilder, local_dst_addr: Reg32, val: RegF32, peer_rank: Reg32);
    /// Spins until this CTA mbarrier completes phase `parity` (`mbarrier.try_wait.parity.shared::cta.b64`).
    pub fn wait_parity(&self, kb: &mut KernelBuilder, parity: u32);
    /// Spins until this CTA mbarrier completes the dynamic phase held in `parity` (`mbarrier.try_wait.parity.shared::cta.b64`).
    pub fn wait_parity_reg(&self, kb: &mut KernelBuilder, parity: Reg32);
}

/// Shared-memory tile aligned to its row pitch with byte extent `rows * layout.row_bytes()`.
// traits: Clone, Debug, Send, Sync
pub struct SwizzledTile { /* opaque */ }
impl SwizzledTile {
    /// Declares a swizzled tile, rejecting zero rows or an overflowing static shared layout.
    pub fn declare(kb: &mut KernelBuilder, name: impl Into<String>, rows: u32, layout: SwizzleLayout) -> Result<Self, &'static str>;
    /// Emits canonical swizzled address `(base + row * row_bytes) ^ ((row & mask) << 4)`.
    /// Sound because `region.align == layout.row_bytes()` guarantees the low swizzle bits of `base` are zero.
    pub fn swizzled_addr(&self, kb: &mut KernelBuilder, row: Reg32) -> Reg32;
    /// Issues a 16-byte cache-global async copy from `src_global` to swizzled shared address `dst_swiz_addr`.
    pub fn cp_async_16b(&self, kb: &mut KernelBuilder, dst_swiz_addr: Reg32, src_global: Reg64);
    /// Loads four `m8n8` `b16` matrices from swizzled shared address `swiz_addr` across the warp.
    pub fn ldmatrix_x4_b16(&self, kb: &mut KernelBuilder, swiz_addr: Reg32) -> [Reg32; 4];
}

/// Bank-conflict-free shared-memory XOR swizzle geometries and GMMA descriptor layouts.
// traits: Clone, Copy, Debug, Eq, PartialEq, Send, Sync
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
    pub const fn row_bytes(self) -> u32;
    /// Returns the row-index bitmask used to compute the 16-byte XOR bank offset.
    pub const fn row_mask(self) -> u32;
    /// Returns the minimum required shared-memory alignment matching the swizzle row pitch.
    pub const fn align(self) -> SmemAlign;
    /// Returns the hardware TMA physical-address swizzle period alignment (`256B` / `512B` / `1024B`)
    /// required when combining TMA swizzled tiles with tile-relative `ldmatrix`/`stmatrix` XOR addressing.
    pub const fn tma_align(self) -> SmemAlign;
    /// Returns the 2-bit Hopper GMMA descriptor `layout_type` field (`bits[62..64]`).
    pub const fn gmma_layout_type(self) -> u64;
}

/// Typed 4-register `f32` `m16n8` Tensor Core MMA accumulator tile.
// traits: Clone, Copy, Debug, Send, Sync
pub struct MmaAcc { /* opaque */ }
impl MmaAcc {
    /// Initializes a 4-register `f32` `m16n8` accumulator tile to `0.0`.
    pub fn zero(kb: &mut KernelBuilder) -> Self;
    /// Loads `B[8, 16]` bf16 fragment registers for `mma.m16n8k16.row.col` at tile `(n_base, k_base)`.
    pub fn load_bf16_b_frag(kb: &mut KernelBuilder, b_ptr: Reg64, n_base: Reg32, k_base_bytes: u32, b_row_bytes: u32, coords: MmaLaneCoords) -> [Reg32; 2];
    /// Accumulates `D += A * B^T` via `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`.
    pub fn mma_bf16(&mut self, kb: &mut KernelBuilder, a: [Reg32; 4], b: [Reg32; 2]);
    /// Accumulates unscaled FP8 `m16n8k32` MMA (`e4m3`/`e5m2` operands, `f32` accumulation).
    pub fn mma_fp8(&mut self, kb: &mut KernelBuilder, a: [Reg32; 4], b: [Reg32; 2], a_is_e5m2: bool, b_is_e5m2: bool);
    /// Accumulates Blackwell `sm_120a` block-scaled NVFP4 (`e2m1` + `ue4m3`, 4×16 sub-blocks) MMA.
    pub fn mma_nvfp4(&mut self, kb: &mut KernelBuilder, a: [Reg32; 4], b: [Reg32; 2], sfa: Reg32, sfb: Reg32);
    /// Accumulates Blackwell `sm_120a` block-scaled MXFP8 (`e4m3` + `ue8m0`, 1×32 sub-block) MMA.
    pub fn mma_mxfp8(&mut self, kb: &mut KernelBuilder, a: [Reg32; 4], b: [Reg32; 2], sfa: Reg32, sfb: Reg32);
    /// Returns the four underlying `f32` accumulator registers `[d0, d1, d2, d3]`.
    pub const fn regs(&self) -> [RegF32; 4];
    /// Scales row-0 registers (`d0, d1`) by `row0_factor` and row-1 registers (`d2, d3`) by
    /// `row1_factor` in place (`mul.f32`).
    pub fn scale_in_place_f32(&mut self, kb: &mut KernelBuilder, row0_factor: RegF32, row1_factor: RegF32);
    /// Multiplies all four `f32` accumulator registers by `factor` and returns the scaled tile.
    pub fn scale_f32(&self, kb: &mut KernelBuilder, factor: RegF32) -> Self;
    /// Stores the 4 `f32` `m16n8` output registers to `C[m_base + gid..+8, n_base + 2*tid4..+1]`.
    pub fn store_tile_f32(&self, kb: &mut KernelBuilder, c_ptr: Reg64, m_base: Reg32, n_base: Reg32, c_row_bytes: u32, coords: MmaLaneCoords);
}

/// Decomposed lane coordinates (`gid = lane >> 2`, `tid4 = lane & 3`) for `m16n8` MMA tiles.
// traits: Clone, Copy, Debug, Send, Sync
pub struct MmaLaneCoords {
    /// Row-group index within the warp (`lane >> 2`, range `0..8`).
    pub gid: Reg32,
    /// Thread index within the 4-lane row group (`lane & 3`, range `0..4`).
    pub tid4: Reg32,
}
impl MmaLaneCoords {
    /// Decomposes a warp lane index into `m16n8` MMA `gid` and `tid4` coordinates.
    pub fn from_lane(kb: &mut KernelBuilder, lane: Reg32) -> Self;
}

// ============================================================================
// 3. Enums & Typed Register Handles
// ============================================================================

/// Relaxed memory synchronization scope for global commutative atomics and reductions.
// traits: Clone, Copy, Debug, Eq, PartialEq, Send, Sync
pub enum AtomicScope {
    /// CTA-wide synchronization scope (`.relaxed.cta`).
    Cta,
    /// Cluster-wide synchronization scope (`.relaxed.cluster`).
    Cluster,
    /// Device-wide synchronization scope (`.relaxed.gpu`).
    Gpu,
    /// System-wide synchronization scope (`.relaxed.sys`).
    Sys,
}
impl AtomicScope {
    /// Returns the canonical PTX relaxed scope modifier suffix (e.g., `.relaxed.gpu`).
    pub const fn ptx_suffix(self) -> &'static str;
}

/// Compile-time power-of-2 shared-memory alignment in bytes.
// traits: Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Send, Sync
pub enum SmemAlign {
    /// 4-byte alignment.
    B4 = 4,
    /// 8-byte alignment.
    B8 = 8,
    /// 16-byte alignment.
    B16 = 16,
    /// 32-byte alignment.
    B32 = 32,
    /// 64-byte alignment.
    B64 = 64,
    /// 128-byte alignment.
    B128 = 128,
    /// 256-byte alignment (matches `Xor32B` hardware TMA physical swizzle period).
    B256 = 256,
    /// 512-byte alignment (matches `Xor64B` hardware TMA physical swizzle period).
    B512 = 512,
    /// 1024-byte alignment (matches `Xor128B` hardware TMA physical swizzle period).
    B1024 = 1024,
}
impl SmemAlign {
    /// Returns the alignment in bytes.
    pub const fn bytes(self) -> u32;
}

/// Typed 1-bit predicate virtual register handle (`%pN`).
// traits: Clone, Copy, Debug, Display, Eq, PartialEq, Ord, PartialOrd, Send, Sync
pub struct Pred(/* private */);

/// Typed 32-bit integer/bit virtual register handle (`%rN`).
// traits: Clone, Copy, Debug, Display, Eq, PartialEq, Ord, PartialOrd, Send, Sync
pub struct Reg32(/* private */);

/// Typed 64-bit integer/address virtual register handle (`%rdN`).
// traits: Clone, Copy, Debug, Display, Eq, PartialEq, Ord, PartialOrd, Send, Sync
pub struct Reg64(/* private */);

/// Typed 32-bit IEEE-754 `f32` virtual register handle (`%fN`).
// traits: Clone, Copy, Debug, Display, Eq, PartialEq, Ord, PartialOrd, Send, Sync
pub struct RegF32(/* private */);
