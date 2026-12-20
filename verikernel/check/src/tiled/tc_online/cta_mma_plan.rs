//! Isolated Blackwell (`TcBackend::MmaSync`) plan, geometry, slot disjointness,
//! array-view conversion, and closed-form Stage-1 instruction extraction lemmas.
use super::cta_ctx::*;
use super::cta_mma_pc::*;
pub use super::cta_mma_plan_s2::*;
use super::plan_epi::*;
use super::plan_extract::*;
use super::plan_mma::*;
use super::plan_pat::*;
use super::plan_prologue::*;
use super::plan_types::*;
use verikernel_model::ir::*;
use verikernel_model::satisfaction::general::*;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// Convert view-based `ldm4_at` into exact array equality on `lines[pc]`.
pub proof fn lemma_ldm4_exact(
    lines: Seq<FlatPtxLine>,
    pc: int,
    dst: [Reg32; 4],
    addr: Reg32,
    trans: bool,
)
    requires
        ldm4_at(lines, pc, dst, addr, trans),
    ensures
        lines[pc] == (FlatPtxLine::Inst {
            inst: KernelInst::LdMatrixX4B16 { dst_r4: dst, addr_r: addr, trans },
        }),
{
    match lines[pc] {
        FlatPtxLine::Inst { inst: KernelInst::LdMatrixX4B16 { dst_r4, .. } } => {
            assert(dst_r4 =~= dst);
        },
        _ => {},
    }
}

/// Convert view-based `mma_sync_at` into exact array equality on `lines[pc]`.
pub proof fn lemma_mma_sync_exact(
    lines: Seq<FlatPtxLine>,
    pc: int,
    d: [RegF32; 4],
    a: [Reg32; 4],
    b: [Reg32; 2],
)
    requires
        mma_sync_at(lines, pc, d, a, b),
    ensures
        lines[pc] == (FlatPtxLine::Inst {
            inst: KernelInst::MmaSyncBf16M16N8K16 { d_f4: d, a_r4: a, b_r2: b, c_f4: d },
        }),
{
    match lines[pc] {
        FlatPtxLine::Inst { inst: KernelInst::MmaSyncBf16M16N8K16 { d_f4, a_r4, b_r2, c_f4 } } => {
            assert(d_f4 =~= d && c_f4 =~= d && a_r4 =~= a && b_r2 =~= b);
        },
        _ => {},
    }
}

/// Extract scalar Blackwell geometry, PC ordering, and register counts (ZERO `forall`/Set chains).
pub proof fn lemma_mma_ctx_facts(ctx: TcCtaCtx)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::MmaSync,
    ensures
        ({
            let g = ctx.geo();
            let pcs = ctx.plan.pcs;
            let regs = &ctx.plan.regs;
            let lp = &ctx.plan.lp;
            &&& g.n_wgs == 1 && g.br == 64 && g.bc == 32 && g.num_threads == 128
            &&& ctx.n_threads() == 128 && ctx.members().len() == 128
            &&& (g.feat_dim == 64 || g.feat_dim == 128) && g.d_halves == g.feat_dim / 64
            &&& (g.d_halves == 1 || g.d_halves == 2) && g.max_kv_iters() <= 128
            &&& g.seq_len == ctx.sp().seq_len && g.feat_dim == ctx.sp().feat_dim
            &&& 2 <= g.stages <= 8 && g.kv_half_bytes == 4096
            &&& g.kv_tile_bytes == 4096 * g.d_halves && g.q_wg_bytes == 8192 * g.d_halves
            &&& g.q_bytes == g.q_wg_bytes && 2 * g.kv_tile_bytes <= g.slot_stride
            &&& g.slot_stride % 1024 == 0 && g.kv_ring_off % 1024 == 0
            &&& g.q_bytes <= g.kv_ring_off
            &&& g.kv_ring_off + g.stages * g.slot_stride <= g.arena_bytes <= 1_048_576
            &&& 2 <= pcs.bar0_pc < pcs.loop_hdr_pc
            &&& pcs.loop_hdr_pc + 3 == pcs.loop_body_pc
            &&& pcs.loop_body_pc < pcs.wait_full_pc
            &&& pcs.wait_full_pc + 9 == pcs.stage1_pc
            &&& pcs.after_s1_pc as int == pcs.stage1_pc as int + mma_s1_len(g.d_halves as int)
            &&& pcs.scale_pc == pcs.after_s1_pc
            &&& pcs.after_s1_pc < pcs.max_shfl0_pc < pcs.rescale_pc < pcs.ex2_pc
            &&& pcs.ex2_pc < pcs.sum_shfl0_pc < pcs.pack_pc < pcs.stage2_pc
            &&& pcs.arrive_ce_pc as int == pcs.stage2_pc as int + mma_s2_span(g.d_halves as int)
            &&& pcs.advance_pc as int == pcs.arrive_ce_pc as int + 1
            &&& pcs.advance_pc < pcs.loop_latch_pc < pcs.loop_exit_pc
            &&& pcs.loop_exit_pc < pcs.epi_bar0_pc < pcs.ret_pc < ctx.lines().len()
            &&& lp.lsc@.len() == 16 && lp.s_regs@.len() == 16
            &&& regs.o_regs@.len() == (32 * g.d_halves) as nat
            &&& regs.row1_glob is Some && regs.warp_row is Some
        }),
{
    reveal(TcCtaCtx::wf);
    reveal(tc_plan_valid);
    reveal(TcGeo::valid);
    reveal(tc_regs_disjoint);
    reveal(tc_mma_loop_valid);
    reveal(tc_prologue_valid);
    reveal(tc_epilogue_valid);
}

/// Extract `lsc[0..16]` bounds and pairwise distinctness (ZERO `persist_r_ids`/`Set::insert`).
pub proof fn lemma_mma_lsc_distinct(ctx: TcCtaCtx)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::MmaSync,
    ensures
        ctx.plan.lp.lsc@.len() == 16,
        forall|i: int| 0 <= i < 16 ==> (#[trigger] ctx.plan.lp.lsc@[i]).id < ctx.p.reg_r_count,
        forall|i: int, j: int|
            0 <= i < j < 16 ==> (#[trigger] ctx.plan.lp.lsc@[i]).id != (
            #[trigger] ctx.plan.lp.lsc@[j]).id,
{
    reveal(TcCtaCtx::wf);
    reveal(tc_plan_valid);
    reveal(tc_regs_disjoint);
}

/// Extract `s_regs`, `o_regs`, and `m0/m1/l0/l1` disjointness (ZERO `Set::insert`).
pub proof fn lemma_mma_fregs_distinct(ctx: TcCtaCtx)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::MmaSync,
    ensures
        ({
            let regs = &ctx.plan.regs;
            let lp = &ctx.plan.lp;
            &&& lp.s_regs@.len() == 16 && regs.o_regs@.len() == (32 * ctx.geo().d_halves) as nat
            &&& (forall|i: int|
                0 <= i < 16 ==> {
                    let id = (#[trigger] lp.s_regs@[i]).id;
                    &&& id < ctx.p.reg_f_count
                    &&& id != regs.m0.id && id != regs.m1.id && id != regs.l0.id && id != regs.l1.id
                    &&& (forall|oi: int|
                        0 <= oi < regs.o_regs@.len() ==> id != (#[trigger] regs.o_regs@[oi]).id)
                })
            &&& (forall|i: int, j: int|
                0 <= i < j < 16 ==> (#[trigger] lp.s_regs@[i]).id != (#[trigger] lp.s_regs@[j]).id)
            &&& (forall|i: int|
                0 <= i < regs.o_regs@.len() ==> {
                    let id = (#[trigger] regs.o_regs@[i]).id;
                    id < ctx.p.reg_f_count && id != regs.m0.id && id != regs.m1.id && id
                        != regs.l0.id && id != regs.l1.id
                })
            &&& (forall|i: int, j: int|
                0 <= i < j < regs.o_regs@.len() ==> (#[trigger] regs.o_regs@[i]).id != (
                #[trigger] regs.o_regs@[j]).id)
        }),
{
    reveal(TcCtaCtx::wf);
    reveal(tc_plan_valid);
    reveal(TcGeo::valid);
    reveal(tc_regs_disjoint);
}

/// Extract `lsc[0..16]` disjointness from `persist_r_ids` and `loop_state_r_ids` (call ONLY in persist/ld frame).
pub proof fn lemma_mma_r_persist_disjoint(ctx: TcCtaCtx)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::MmaSync,
    ensures
        forall|i: int|
            0 <= i < 16 ==> {
                let id = (#[trigger] ctx.plan.lp.lsc@[i]).id;
                id < ctx.p.reg_r_count && !persist_r_ids(&ctx.plan.regs).contains(id)
                    && !loop_state_r_ids(&ctx.plan.regs).contains(id)
            },
{
    reveal(TcCtaCtx::wf);
    reveal(tc_plan_valid);
    reveal(tc_regs_disjoint);
}

/// Arena alignment and pairwise disjointness of Q and KV ring slots `si, sj`.
pub proof fn lemma_mma_slot_disjoint(ctx: TcCtaCtx, si: nat, sj: nat)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::MmaSync,
        si < ctx.geo().stages,
        sj < ctx.geo().stages,
    ensures
        ({
            let g = ctx.geo();
            let ab = ctx.arena_base();
            let k0 = ctx.k_slot_addr(si, 0);
            let v0 = ctx.v_slot_addr(si, 0);
            &&& 0 <= ab && ab % 1024 == 0 && ab + (g.arena_bytes as int) <= 4294967296
            &&& ctx.q_tile_addr(0, 0) == ab && ctx.q_tile_addr(0, 1) == ab + 8192
            &&& ctx.q_tile_addr(0, 0) % 1024 == 0 && ctx.q_tile_addr(0, 1) % 1024 == 0
            &&& ab + (g.q_bytes as int) <= k0 && k0 % 1024 == 0 && v0 % 1024 == 0
            &&& v0 == k0 + (g.kv_tile_bytes as int)
            &&& ctx.k_slot_addr(si, 1) == k0 + 4096 && ctx.k_slot_addr(si, 1) % 1024 == 0
            &&& ctx.v_slot_addr(si, 1) == v0 + 4096 && ctx.v_slot_addr(si, 1) % 1024 == 0
            &&& k0 + 2 * (g.kv_tile_bytes as int) <= ab + (g.arena_bytes as int)
            &&& (si != sj ==> (k0 + 2 * (g.kv_tile_bytes as int) <= ctx.k_slot_addr(sj, 0)
                || ctx.k_slot_addr(sj, 0) + 2 * (g.kv_tile_bytes as int) <= k0))
        }),
{
    lemma_cta_regions_valid(ctx);
    lemma_mma_ctx_facts(ctx);
    let g = ctx.geo();
    let ab = ctx.arena_base();
    let k0 = ctx.k_slot_addr(si, 0);
    lemma_fundamental_div_mod(ab, 1024);
    lemma_fundamental_div_mod(g.kv_ring_off as int, 1024);
    lemma_fundamental_div_mod(g.slot_stride as int, 1024);
    let qk = (ab / 1024) + (g.kv_ring_off as int) / 1024 + (si as int) * ((g.slot_stride as int)
        / 1024);
    assert(k0 == qk * 1024) by (nonlinear_arith)
        requires
            ab == (ab / 1024) * 1024,
            g.kv_ring_off as int == ((g.kv_ring_off as int) / 1024) * 1024,
            g.slot_stride as int == ((g.slot_stride as int) / 1024) * 1024,
            k0 == ab + (g.kv_ring_off as int) + (si as int) * (g.slot_stride as int),
            qk == (ab / 1024) + (g.kv_ring_off as int) / 1024 + (si as int) * ((
            g.slot_stride as int) / 1024),
    ;
    lemma_mod_multiples_basic(qk, 1024);
    assert(k0 + 2 * (g.kv_tile_bytes as int) <= ab + (g.arena_bytes as int)) by (nonlinear_arith)
        requires
            si < g.stages,
            2 * g.kv_tile_bytes <= g.slot_stride,
            g.kv_ring_off + g.stages * g.slot_stride <= g.arena_bytes,
            k0 == ab + (g.kv_ring_off as int) + (si as int) * (g.slot_stride as int),
    ;
    if si != sj {
        let kj = ctx.k_slot_addr(sj, 0);
        assert(k0 + 2 * (g.kv_tile_bytes as int) <= kj || kj + 2 * (g.kv_tile_bytes as int) <= k0)
            by (nonlinear_arith)
            requires
                si != sj,
                2 * g.kv_tile_bytes <= g.slot_stride,
                k0 == ab + (g.kv_ring_off as int) + (si as int) * (g.slot_stride as int),
                kj == ab + (g.kv_ring_off as int) + (sj as int) * (g.slot_stride as int),
        ;
    }
}

} // verus!
