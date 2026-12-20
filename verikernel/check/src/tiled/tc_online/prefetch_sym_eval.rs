//! Pure arithmetic and encoding helper lemmas for `prefetch_sym_step`:
//! `Xor128B` swizzle bit-arithmetic, WGMMA descriptor encoding/offsetting,
//! and `(slot, parity)` wrap-around modular arithmetic.
use super::prefetch_layout::*;
use super::prefetch_sym::*;
use super::prefetch_sym_file::*;
use crate::model_proofs::operational_bounds::*;
use crate::tiled::pipeline::sym_arith::*;
use crate::tiled::pipeline_ring::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::launch::placement::{self, Placement};
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::opspec::semantics::InputState;
use verimath_model::opspec::{OpSpec, Storage};
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// Static environment bounds checked once during extraction and carried across pure steps.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct PfSymEnv {
    pub num_threads: u32,
    pub stages: u32,
    pub tile_m: u32,
    pub tile_n: u32,
    pub m_val: u32,
    pub n_val: u32,
    pub k_val: u32,
    pub arena_region: u32,
    pub full_region: u32,
    pub empty_region: u32,
    pub slot_stride: u32,
    pub epi_off: u32,
    pub n_blks: u32,
    pub out_buf: u32,
}

impl PfSymEnv {
    pub open spec fn valid_at(
        self,
        s: &OpSpec,
        l: &CoreLaunch,
        inp: &InputState,
        place: Placement,
        ctx: ThreadContext,
        ec: PfEvalCtx,
    ) -> bool {
        &&& (self.num_threads == 128 || self.num_threads == 32)
        &&& 2 <= self.stages <= 16 && ec.stages == self.stages as nat
        &&& ec.k_limit == self.k_val as nat
        &&& self.k_val % 64 == 0 && (self.k_val as int) >= ((self.stages - 1) as int) * 64
        &&& ec.iter * 64 <= self.k_val as nat
        &&& (ec.iter + (self.stages - 1) as nat) * 64 < 4294967296 - 64
        &&& 0 <= ctx.coords.tid_x < self.num_threads
        &&& ctx.coords.lane_id == ctx.coords.tid_x % 32
        &&& self.tile_m > 0 && self.tile_n > 0
        &&& self.m_val % self.tile_m == 0 && self.n_val % self.tile_n == 0
        &&& (ctx.coords.cta_y as int) * (self.tile_m as int) + (self.tile_m as int)
            <= self.m_val as int
        &&& (ctx.coords.cta_x as int) * (self.tile_n as int) + (self.tile_n as int)
            <= self.n_val as int
        &&& (self.num_threads == 32 ==> (self.m_val as int) * (self.n_val as int) <= u32::MAX as int
            && ctx.params_u64.dom().contains(self.out_buf) && (ctx.params_u64[self.out_buf] as int)
            + 2 * (self.m_val as int) * (self.n_val as int) <= 18446744073709551616int)
        &&& self.slot_stride % 1024 == 0 && self.epi_off % 1024 == 0
        &&& (self.stages as int) * (self.slot_stride as int) <= 1048576
        &&& (self.epi_off as int) + (self.n_blks as int) * 8192 <= 1048576
        &&& match placement::general_binding(l, place, self.arena_region) {
            Some(r) => r.base % 1024 == 0 && (r.base as int) + (r.bytes as int) <= 4294967296 && (
            r.bytes as int) >= (self.stages as int) * (self.slot_stride as int) && (r.bytes as int)
                >= (self.epi_off as int) + (self.n_blks as int) * 8192,
            None => false,
        }
        &&& match placement::general_binding(l, place, self.full_region) {
            Some(r) => r.base % 8 == 0 && (r.base as int) + (r.bytes as int) <= 4294967296 && (
            r.bytes as int) >= (self.stages as int) * 8,
            None => false,
        }
        &&& match placement::general_binding(l, place, self.empty_region) {
            Some(r) => r.base % 8 == 0 && (r.base as int) + (r.bytes as int) <= 4294967296 && (
            r.bytes as int) >= (self.stages as int) * 8,
            None => false,
        }
        &&& (forall|pid: int|
            0 <= pid < l.params@.len() && (#[trigger] l.params@[pid]).kind is TensorMap
                ==> ctx.params_u64.dom().contains(pid as u32))
    }
}

/// Proves the 4-instruction `swizzled_xor128b` bit-twiddle equals `tma_swizzle_addr(off, Xor128B)`.
pub proof fn lemma_pf_swz_xor128b(off: int)
    requires
        0 <= off < 1048576,
    ensures
        ({
            let u = off as u32;
            let swz = ((u >> 7u32) & 7u32) << 4u32;
            ((u ^ swz) as int) == tma_swizzle_addr(off, SwizzleKind::Xor128B)
        }),
{
    lemma_xor_swizzle_eq(off, SwizzleKind::Xor128B);
    let u = off as u32;
    let swz = ((u >> 7u32) & 7u32) << 4u32;
    assert(swz == (((u / 128u32) & 7u32) * 16u32)) by (bit_vector)
        requires
            u < 1048576u32,
            swz == ((u >> 7u32) & 7u32) << 4u32,
    ;
    lemma_xor_b32(u, swz);
}

/// Proves `(addr >> 4) & 0x3fff` OR'd with `Xor128B` upper bits equals `encode_general_wgmma_desc`.
pub proof fn lemma_pf_gmma_desc_encode(addr: int)
    requires
        0 <= addr < 4294967296,
        addr % 16 == 0,
    ensures
        ({
            let lo = ((addr % 262144) / 16) as u64;
            let upper: u64 = (1u64 << 16) | (64u64 << 32) | (1u64 << 62);
            &&& (lo | upper) as int == encode_general_wgmma_desc(
                addr,
                16,
                1024,
                SwizzleKind::Xor128B,
            )
            &&& spec_or_low(lo as int, upper as int, 64) == encode_general_wgmma_desc(
                addr,
                16,
                1024,
                SwizzleKind::Xor128B,
            )
        }),
{
    let lo = ((addr % 262144) / 16) as u64;
    let upper: u64 = (1u64 << 16) | (64u64 << 32) | (1u64 << 62);
    lemma_gmma_desc_or(addr, SwizzleKind::Xor128B);
    lemma_or_b64(lo, upper);
}

/// Proves adding `add_q` to a `Xor128B` WGMMA descriptor shifts its base address without 14-bit wrap.
pub proof fn lemma_pf_gmma_desc_shift(addr: int, sub_off: int, add_q: u64)
    requires
        0 <= addr && addr % 128 == 0,
        0 <= sub_off && sub_off % 16 == 0,
        add_q <= 8,
        sub_off + 16 * (add_q as int) < 128,
    ensures
        encode_general_wgmma_desc(addr + sub_off, 16, 1024, SwizzleKind::Xor128B) + (add_q as int)
            == encode_general_wgmma_desc(
            addr + sub_off + 16 * (add_q as int),
            16,
            1024,
            SwizzleKind::Xor128B,
        ),
        encode_general_wgmma_desc(addr + sub_off, 16, 1024, SwizzleKind::Xor128B) + (add_q as int)
            < 18446744073709551616,
{
    reveal(encode_general_wgmma_desc);
    let r = addr % 262144;
    lemma_fundamental_div_mod(addr, 262144);
    lemma_fundamental_div_mod(addr, 128);
    assert(r % 128 == 0 && 0 <= r <= 262144 - 128);
    assert((addr + sub_off) % 262144 == r + sub_off) by {
        lemma_fundamental_div_mod_converse(addr + sub_off, 262144, addr / 262144, r + sub_off);
    }
    assert((addr + sub_off + 16 * (add_q as int)) % 262144 == r + sub_off + 16 * (add_q as int))
        by {
        lemma_fundamental_div_mod_converse(
            addr + sub_off + 16 * (add_q as int),
            262144,
            addr / 262144,
            r + sub_off + 16 * (add_q as int),
        );
    }
    assert(((addr + sub_off + 16 * (add_q as int)) % 262144) / 16 == ((addr + sub_off) % 262144)
        / 16 + (add_q as int));
}

/// Proves `advance_slot_in` (`selp` on `slot + 1 == stages`) computes `((k + 1) % stages, ((k + 1) / stages + off) % 2)`.
pub proof fn lemma_pf_slot_advance(k: nat, stages: nat, par_off: nat)
    requires
        stages >= 2,
    ensures
        ({
            let s = k % stages;
            let p = ((k / stages) + par_off) % 2;
            let wrap = (s + 1 == stages);
            &&& (if wrap {
                0nat
            } else {
                s + 1
            }) == (k + 1) % stages
            &&& (if wrap {
                (1 - p) as nat
            } else {
                p
            }) == (((k + 1) / stages) + par_off) % 2
        }),
{
    lemma_fundamental_div_mod(k as int, stages as int);
    lemma_mod_bound(k as int, stages as int);
    let q = k / stages;
    let s = k % stages;
    if s + 1 == stages {
        assert((k as int) + 1 == ((q as int) + 1) * (stages as int)) by (nonlinear_arith)
            requires
                k as int == (stages as int) * (q as int) + (s as int),
                (s as int) + 1 == stages as int,
        ;
        lemma_fundamental_div_mod_converse((k + 1) as int, stages as int, (q + 1) as int, 0);
    } else {
        assert((k as int) + 1 == (q as int) * (stages as int) + ((s as int) + 1))
            by (nonlinear_arith)
            requires
                k as int == (stages as int) * (q as int) + (s as int),
        ;
        lemma_fundamental_div_mod_converse((k + 1) as int, stages as int, q as int, (s + 1) as int);
    }
}

/// Proves `PfSymFile::agrees` is preserved when updating `r[id]` with a matching value.
pub proof fn lemma_pf_agrees_set_r(
    st: PfSymFile,
    next: PfSymFile,
    ac: PfAgreeCtx,
    th: ThreadState,
    iv: IdealValues,
    dst: Reg32,
)
    requires
        st.agrees(ac, th, iv),
        next.r@.len() == st.r@.len() && next.rd@ == st.rd@ && next.p@ == st.p@ && next.f@ == st.f@,
        (dst.id as int) < st.r@.len(),
        forall|i: int| 0 <= i < st.r@.len() && i != dst.id as int ==> next.r@[i] == st.r@[i],
        match pf_eval_u32(&ac.l, ac.place, ac.ctx, ac.ec, next.r@[dst.id as int]) {
            Some(v) => 0 <= v < 4294967296,
            None => true,
        },
    ensures
        forall|v: int|
            0 <= v < 4294967296 && (match pf_eval_u32(
                &ac.l,
                ac.place,
                ac.ctx,
                ac.ec,
                next.r@[dst.id as int],
            ) {
                Some(ev) => v == ev,
                None => true,
            }) ==> next.agrees(ac, spec_with_pc(spec_set_r(th, dst.id, v), th.pc + 1), iv),
{
    reveal(PfSymFile::agrees);
    assert forall|v: int|
        0 <= v < 4294967296 && (match pf_eval_u32(
            &ac.l,
            ac.place,
            ac.ctx,
            ac.ec,
            next.r@[dst.id as int],
        ) {
            Some(ev) => v == ev,
            None => true,
        }) implies next.agrees(ac, spec_with_pc(spec_set_r(th, dst.id, v), th.pc + 1), iv) by {
        let th2 = spec_with_pc(spec_set_r(th, dst.id, v), th.pc + 1);
        assert forall|i: int| 0 <= i < next.f@.len() implies match pf_eval_f32(
            ac.ec,
            #[trigger] next.f@[i],
        ) {
            Some((bits, cut)) => 0 <= bits < 4294967296 && Storage::F32.finite(bits) && th2.f[i]
                == Some(bits) && ideal_reg(th2, iv, RegF32 { id: i as u32 }) == Some(cut) && (
            next.f@[i] matches PfSymF32::Acc(k) && (k as int) < ac.ec.acc_has_override.len()
                && ac.ec.acc_has_override[k as int] ==> iv.regs.get(i as u32) == Some(cut)),
            None => true,
        } by {
            assert(st.f@[i] == next.f@[i]);
            assert(ideal_reg(th2, iv, RegF32 { id: i as u32 }) == ideal_reg(
                th,
                iv,
                RegF32 { id: i as u32 },
            ));
        }
    }
}

/// Proves `PfSymFile::agrees` is preserved when updating `rd[id]`, `p[id]`, or `f[id] = Zero`.
pub proof fn lemma_pf_agrees_frame_misc(
    st: PfSymFile,
    ac: PfAgreeCtx,
    th: ThreadState,
    th2: ThreadState,
    iv: IdealValues,
    iv2: IdealValues,
)
    requires
        st.agrees(ac, th, iv),
        th2.r == th.r && th2.rd == th.rd && th2.p == th.p && th2.f == th.f,
        iv2.regs == iv.regs,
    ensures
        st.agrees(ac, th2, iv2),
{
    reveal(PfSymFile::agrees);
    assert forall|i: int| 0 <= i < st.f@.len() implies match pf_eval_f32(
        ac.ec,
        #[trigger] st.f@[i],
    ) {
        Some((bits, cut)) => 0 <= bits < 4294967296 && Storage::F32.finite(bits) && th2.f[i]
            == Some(bits) && ideal_reg(th2, iv2, RegF32 { id: i as u32 }) == Some(cut) && (
        st.f@[i] matches PfSymF32::Acc(k) && (k as int) < ac.ec.acc_has_override.len()
            && ac.ec.acc_has_override[k as int] ==> iv2.regs.get(i as u32) == Some(cut)),
        None => true,
    } by {
        assert(ideal_reg(th2, iv2, RegF32 { id: i as u32 }) == ideal_reg(
            th,
            iv,
            RegF32 { id: i as u32 },
        ));
    }
}

} // verus!
