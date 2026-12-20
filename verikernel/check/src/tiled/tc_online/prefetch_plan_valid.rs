//! Opaque structural validity predicates (`geo_valid`, `ctrl_valid`, `compute_valid`,
//! `epi_valid`) for `PrefetchPlan`, plus exact accumulator coordinate bijections
//! supporting Hopper `WgmmaSs` (`tile_n in {64, 128, 256}`) and Blackwell `MmaSync` (`32x32`).
use super::prefetch_layout::*;
use super::prefetch_plan::*;
use super::prefetch_sym::*;
use super::prefetch_sym_eval::*;
use super::prefetch_sym_file::*;
use super::prefetch_sym_step::*;
use crate::tiled::dot_error::*;
use verikernel_model::fragments::warpgroup as wg;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::opspec::{OpSpec, Storage};
use verimath_model::CoreDy;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// Symbolic match of an `MbarTarget` against `(region, slot_kind, stride, off)`.
pub open spec fn pf_mbar_matches(
    sym: PfSymFile,
    target: MbarTarget,
    region: u32,
    slot_kind: u8,
    stride: u32,
    off: u32,
) -> bool {
    match target {
        MbarTarget::StaticRegion { region_id: r } => r == region && slot_kind == 0 && off == 0,
        MbarTarget::AddrReg { addr: reg } => (reg.id as int) < sym.r@.len() && sym.r@[reg.id as int]
            == (PfSymU32::SmemAddr { region, slot_kind, stride, off }),
    }
}

/// Symbolic register-file dimension match against `KernelProgram`.
pub open spec fn pf_sym_dims_ok(sym: PfSymFile, p: &KernelProgram) -> bool {
    &&& sym.r@.len() == p.reg_r_count as nat
    &&& sym.rd@.len() == p.reg_rd_count as nat
    &&& sym.p@.len() == p.reg_p_count as nat
    &&& sym.f@.len() == p.reg_f_count as nat
}

/// Exact `%f` slot mapping at tensor-core accumulation sites (zero `%f` aliasing).
pub open spec fn pf_f_exact_acc(sym: PfSymFile, acc_regs: Seq<RegF32>) -> bool {
    &&& (forall|i: int|
        0 <= i < acc_regs.len() ==> ((#[trigger] acc_regs[i]).id as int) < sym.f@.len()
            && sym.f@[acc_regs[i].id as int] == PfSymF32::Acc(i as u32))
    &&& (forall|r: int|
        0 <= r < sym.f@.len() ==> match #[trigger] sym.f@[r] {
            PfSymF32::Acc(i) => (i as int) < acc_regs.len() && acc_regs[i as int].id == r as u32,
            PfSymF32::Unknown => true,
            PfSymF32::Zero => false,
        })
}

/// Exact local `(row, col)` inside `[0, tile_m) x [0, tile_n)` owned by `(lt, ai)`.
pub open spec fn pf_acc_local_coord(lay: PrefetchLayout, lt: int, ai: nat) -> (int, int) {
    if lay.is_tma_epi() {
        wg::d_coord(lt, ai as int)
    } else {
        let panel = (ai as int) / 4;
        let j = (ai as int) % 4;
        let mp = panel / 4;
        let np = panel % 4;
        let quad = lt / 4;
        let pair = lt % 4;
        (16 * mp + 8 * (j / 2) + quad, 8 * np + 2 * pair + (j % 2))
    }
}

/// Exact inverse of `pf_acc_local_coord(lay, lt, ai)`.
pub open spec fn pf_local_coord_owner(lay: PrefetchLayout, r_loc: int, c_loc: int) -> (int, nat) {
    if lay.is_tma_epi() {
        let (t, i) = wg::d_slot(r_loc, c_loc);
        (t, i as nat)
    } else {
        let mp = r_loc / 16;
        let r16 = r_loc % 16;
        let np = c_loc / 8;
        let c8 = c_loc % 8;
        let lt = 4 * (r16 % 8) + (c8 / 2);
        let j = 2 * (r16 / 8) + (c8 % 2);
        let ai = 4 * (mp * 4 + np) + j;
        (lt, ai as nat)
    }
}

/// Bijection proof: every local `(r_loc, c_loc)` maps to a unique `(lt, ai)` with `pf_acc_local_coord == (r_loc, c_loc)`.
pub proof fn lemma_pf_local_coord_bijection(lay: PrefetchLayout, r_loc: int, c_loc: int)
    requires
        if lay.is_tma_epi() {
            lay.num_threads == 128 && lay.tile_m == 64 && (lay.tile_n == 64 || lay.tile_n == 128
                || lay.tile_n == 256)
        } else {
            lay.num_threads == 32 && lay.tile_m == 32 && lay.tile_n == 32
        },
        0 <= r_loc < lay.tile_m as int,
        0 <= c_loc < lay.tile_n as int,
    ensures
        ({
            let (lt, ai) = pf_local_coord_owner(lay, r_loc, c_loc);
            &&& 0 <= lt < lay.num_threads as int
            &&& ai < lay.num_acc()
            &&& pf_acc_local_coord(lay, lt, ai) == (r_loc, c_loc)
        }),
{
    if lay.is_tma_epi() {
        let (t, i) = wg::d_slot(r_loc, c_loc);
        let warp = r_loc / 16;
        let r16 = r_loc % 16;
        let group = r16 / 8;
        let quad = r16 % 8;
        let blk8 = c_loc / 8;
        let c8 = c_loc % 8;
        let pair = c8 / 2;
        let sub = c8 % 2;
        assert(0 <= warp < 4 && 0 <= group < 2 && 0 <= quad < 8 && 0 <= pair < 4 && 0 <= sub < 2
            && 0 <= blk8 < (lay.tile_n as int) / 8);
        assert(t == 32 * warp + 4 * quad + pair && i == 4 * blk8 + 2 * group + sub);
        assert(t / 32 == warp && (t % 32) / 4 == quad && t % 4 == pair);
        assert(i / 4 == blk8 && (i % 4) / 2 == group && i % 2 == sub);
    } else {
        let mp = r_loc / 16;
        let r16 = r_loc % 16;
        let np = c_loc / 8;
        let c8 = c_loc % 8;
        let lt = 4 * (r16 % 8) + (c8 / 2);
        let j = 2 * (r16 / 8) + (c8 % 2);
        let panel = mp * 4 + np;
        let ai = 4 * panel + j;
        assert(0 <= mp < 2 && 0 <= np < 4 && 0 <= r16 < 16 && 0 <= c8 < 8 && 0 <= j < 4 && 0 <= lt
            < 32 && 0 <= panel < 8 && 0 <= ai < 32);
        assert(ai / 4 == panel && ai % 4 == j && panel / 4 == mp && panel % 4 == np);
    }
}

/// Injectivity proof: every `(lt, ai)` maps inside `[0, tile_m) x [0, tile_n)` with exact inverse.
pub proof fn lemma_pf_local_coord_injective(lay: PrefetchLayout, lt: int, ai: nat)
    requires
        if lay.is_tma_epi() {
            lay.num_threads == 128 && lay.tile_m == 64 && (lay.tile_n == 64 || lay.tile_n == 128
                || lay.tile_n == 256)
        } else {
            lay.num_threads == 32 && lay.tile_m == 32 && lay.tile_n == 32
        },
        0 <= lt < lay.num_threads as int,
        ai < lay.num_acc(),
    ensures
        ({
            let (r_loc, c_loc) = pf_acc_local_coord(lay, lt, ai);
            &&& 0 <= r_loc < lay.tile_m as int
            &&& 0 <= c_loc < lay.tile_n as int
            &&& pf_local_coord_owner(lay, r_loc, c_loc) == (lt, ai)
        }),
{
    let (r_loc, c_loc) = pf_acc_local_coord(lay, lt, ai);
    if lay.is_tma_epi() {
        let warp = lt / 32;
        let lane = lt % 32;
        let quad = lane / 4;
        let pair = lane % 4;
        let blk8 = (ai as int) / 4;
        let group = ((ai as int) % 4) / 2;
        let sub = (ai as int) % 2;
        assert(0 <= warp < 4 && 0 <= quad < 8 && 0 <= pair < 4 && 0 <= group < 2 && 0 <= sub < 2
            && 0 <= blk8 < (lay.tile_n as int) / 8);
        assert(r_loc == 16 * warp + 8 * group + quad && c_loc == 8 * blk8 + 2 * pair + sub);
        lemma_fundamental_div_mod_converse(r_loc, 16, warp, 8 * group + quad);
        lemma_fundamental_div_mod_converse(8 * group + quad, 8, group, quad);
        lemma_fundamental_div_mod_converse(c_loc, 8, blk8, 2 * pair + sub);
        lemma_fundamental_div_mod_converse(2 * pair + sub, 2, pair, sub);
    } else {
        let quad = lt / 4;
        let pair = lt % 4;
        let panel = (ai as int) / 4;
        let j = (ai as int) % 4;
        let mp = panel / 4;
        let np = panel % 4;
        assert(0 <= mp < 2 && 0 <= np < 4 && 0 <= quad < 8 && 0 <= pair < 4 && 0 <= j < 4);
        assert(r_loc == 16 * mp + 8 * (j / 2) + quad && c_loc == 8 * np + 2 * pair + (j % 2));
        lemma_fundamental_div_mod_converse(r_loc, 16, mp, 8 * (j / 2) + quad);
        lemma_fundamental_div_mod_converse(8 * (j / 2) + quad, 8, j / 2, quad);
        lemma_fundamental_div_mod_converse(c_loc, 8, np, 2 * pair + (j % 2));
        lemma_fundamental_div_mod_converse(2 * pair + (j % 2), 2, pair, j % 2);
    }
}

/// Loop-entry symbolic subsumption (`iter == 0`, constants & zero accumulators -> loop carries).
pub open spec fn pf_sym_loop_entry_ok(
    stages: u32,
    acc_regs: Seq<RegF32>,
    pre: PfSymFile,
    hdr: PfSymFile,
) -> bool {
    &&& pre.r@.len() == hdr.r@.len() && pre.rd@.len() == hdr.rd@.len()
    &&& pre.p@.len() == hdr.p@.len() && pre.f@.len() == hdr.f@.len()
    &&& (forall|i: int|
        0 <= i < pre.r@.len() ==> pf_sym_loop_entry_u32(stages, pre.r@[i], hdr.r@[i]))
    &&& (forall|i: int|
        0 <= i < pre.rd@.len() ==> hdr.rd@[i] == PfSymU64::Unknown || pre.rd@[i] == hdr.rd@[i])
    &&& (forall|i: int|
        0 <= i < pre.p@.len() ==> hdr.p@[i] == PfSymPred::Unknown || pre.p@[i] == hdr.p@[i])
    &&& pf_f_exact_acc(hdr, acc_regs)
    &&& (forall|i: int| 0 <= i < acc_regs.len() ==> pre.f@[acc_regs[i].id as int] == PfSymF32::Zero)
}

/// Loop-backedge symbolic subsumption (`iter -> iter + 1`).
pub open spec fn pf_sym_loop_back_ok(
    acc_regs: Seq<RegF32>,
    end: PfSymFile,
    hdr: PfSymFile,
) -> bool {
    &&& end.r@.len() == hdr.r@.len() && end.rd@.len() == hdr.rd@.len()
    &&& end.p@.len() == hdr.p@.len() && end.f@.len() == hdr.f@.len()
    &&& (forall|i: int| 0 <= i < end.r@.len() ==> pf_sym_loop_back_u32(end.r@[i], hdr.r@[i]))
    &&& (forall|i: int|
        0 <= i < end.rd@.len() ==> hdr.rd@[i] == PfSymU64::Unknown || (end.rd@[i] == hdr.rd@[i]
            && super::prefetch_sym_loop::pf_sym_u64_iter_inv(hdr.rd@[i])))
    &&& (forall|i: int|
        0 <= i < end.p@.len() ==> hdr.p@[i] == PfSymPred::Unknown || (end.p@[i] == hdr.p@[i]
            && super::prefetch_sym_loop::pf_sym_pred_iter_inv(hdr.p@[i])))
    &&& (forall|i: int|
        0 <= i < end.f@.len() ==> hdr.f@[i] == PfSymF32::Unknown || end.f@[i] == hdr.f@[i])
    &&& pf_f_exact_acc(hdr, acc_regs)
}

/// Checks `env` matches `lay` exactly.
pub open spec fn pf_env_matches_lay(env: PfSymEnv, lay: PrefetchLayout) -> bool {
    &&& env.num_threads == lay.num_threads && env.stages == lay.stages
    &&& env.tile_m == lay.tile_m && env.tile_n == lay.tile_n
    &&& env.m_val == lay.m_val && env.n_val == lay.n_val && env.k_val == lay.k_val
    &&& env.arena_region == lay.arena_region
    &&& env.full_region == lay.full_region && env.empty_region == lay.empty_region
    &&& env.slot_stride == lay.slot_stride
    &&& env.epi_off == lay.epi_off && env.n_blks == lay.n_blks
    &&& env.out_buf == lay.out_buf
}

impl PrefetchPlan {
    pub open spec fn acc_regs(&self) -> Seq<RegF32> {
        match self.flavor {
            PrefetchFlavor::WgmmaTmaEpi { acc_regs, .. } => acc_regs@,
            PrefetchFlavor::MmaScalarEpi { acc_regs, .. } => acc_regs@,
        }
    }

    /// (1) Geometry, numerical error plan, register dimensions, and flavor consistency.
    #[verifier::opaque]
    pub open spec fn geo_valid(
        &self,
        s: &OpSpec,
        p: &KernelProgram,
        l: &CoreLaunch,
        lines: Seq<FlatPtxLine>,
    ) -> bool {
        &&& self.lay.valid(s, l, &self.cs)
        &&& pf_env_matches_lay(self.env, self.lay)
        &&& self.err.sound(
            l.target_arch,
            self.cs.bound_lhs,
            self.cs.bound_rhs,
            Storage::Bf16,
            self.lay.k_val as u64,
            self.cs.abs_tol,
            false,
            CoreDy { m: 1, e: 0 },
        )
        &&& (self.flavor is WgmmaTmaEpi) == self.lay.is_tma_epi()
        &&& (self.flavor is WgmmaTmaEpi ==> !has_setmaxnreg(lines)
            && l.target_arch.spec_supports_wgmma())
        &&& self.acc_regs().len() == self.lay.num_acc()
        &&& (forall|i: int|
            0 <= i < self.acc_regs().len() ==> (self.acc_regs()[i].id as int) < p.reg_f_count)
        &&& (forall|i: int, j: int|
            0 <= i < self.acc_regs().len() && 0 <= j < self.acc_regs().len() && i != j
                ==> self.acc_regs()[i].id != self.acc_regs()[j].id)
        &&& self.ret_pc < lines.len()
        &&& lines[self.ret_pc as int] == FlatPtxLine::Ret
        &&& self.sym_at@.len() == self.ret_pc + 1
        &&& (forall|pc: int|
            0 <= pc <= self.ret_pc ==> pf_sym_dims_ok(#[trigger] self.sym_at@[pc], p))
        &&& (forall|i: int| 0 <= i < p.reg_r_count ==> self.sym_at@[0].r@[i] == PfSymU32::Unknown)
        &&& (forall|i: int| 0 <= i < p.reg_rd_count ==> self.sym_at@[0].rd@[i] == PfSymU64::Unknown)
        &&& (forall|i: int| 0 <= i < p.reg_p_count ==> self.sym_at@[0].p@[i] == PfSymPred::Unknown)
        &&& (forall|i: int| 0 <= i < p.reg_f_count ==> self.sym_at@[0].f@[i] == PfSymF32::Unknown)
        &&& (forall|k: int|
            0 <= k < self.ret_pc ==> match #[trigger] lines[k] {
                FlatPtxLine::Ret => false,
                _ => true,
            })
        &&& (forall|k: int|
            self.loop_hdr_pc <= k < self.ret_pc ==> match #[trigger] lines[k] {
                FlatPtxLine::Inst { inst: KernelInst::MovF32 { .. } } => false,
                _ => true,
            })
    }
}

} // verus!
