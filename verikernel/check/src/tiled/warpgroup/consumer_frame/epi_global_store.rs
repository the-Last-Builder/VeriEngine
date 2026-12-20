//! Model-level `GlobalStore` consumer epilogue lemmas (`StGlobalF32` / `StGlobalF32AsBf16`
//! single-thread step and `wg::d_coord` 2D output coordinate injectivity).
use super::epi_geom::WgCvtCtx;
use crate::model_proofs::operational_step::*;
use crate::tiled::cta_family::*;
use crate::tiled::pipeline::cta_wf::*;
use verikernel_model::effects::element;
use verikernel_model::fragments::warpgroup as wg;
use verikernel_model::global_effects::*;
use verikernel_model::hardware::scalar::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::analysis::Cut;
use verimath_model::opspec::Storage;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// Bundled `StGlobalF32` / `StGlobalF32AsBf16` step parameters (`<= 5` args per lemma).
pub ghost struct WgGlobalStoreArgs {
    pub t: int,
    pub out_dtype: Storage,
    pub addr_rd: Reg64,
    pub val_f: RegF32,
    pub ga: int,
    pub f_bits: int,
    pub ideal_c: Cut,
}

/// Little-endian 2-byte and 4-byte reconstruction for `le_bytes_to_bits`.
pub proof fn lemma_wg_le_bytes_roundtrip(word: int, is_bf16: bool)
    requires
        if is_bf16 {
            0 <= word < 65536
        } else {
            0 <= word < 4294967296
        },
    ensures
        if is_bf16 {
            le_bytes_to_bits(seq![word % 256, word / 256]) == word
        } else {
            le_bytes_to_bits(spec_u32_le_bytes(word)) == word
        },
{
    reveal_with_fuel(le_bytes_to_bits, 5);
    if is_bf16 {
        let bs = seq![word % 256, word / 256];
        assert(bs.skip(1) =~= seq![word / 256]);
        assert(bs.skip(1).skip(1) =~= Seq::<int>::empty());
        lemma_fundamental_div_mod(word, 256);
    } else {
        let b0 = word % 256;
        let q1 = word / 256;
        let b1 = q1 % 256;
        let q2 = word / 65536;
        let b2 = q2 % 256;
        let b3 = word / 16777216;
        let bs = spec_u32_le_bytes(word);
        assert(bs.skip(1) =~= seq![b1, b2, b3]);
        assert(bs.skip(1).skip(1) =~= seq![b2, b3]);
        assert(bs.skip(1).skip(1).skip(1) =~= seq![b3]);
        assert(bs.skip(1).skip(1).skip(1).skip(1) =~= Seq::<int>::empty());
        lemma_div_denominator(word, 256, 256);
        lemma_div_denominator(word, 65536, 256);
        lemma_fundamental_div_mod(word, 256);
        lemma_fundamental_div_mod(q1, 256);
        lemma_fundamental_div_mod(q2, 256);
        assert(word == b0 + 256 * (b1 + 256 * (b2 + 256 * b3))) by (nonlinear_arith)
            requires
                word == 256 * q1 + b0,
                q1 == 256 * q2 + b1,
                q2 == 256 * b3 + b2,
        ;
    }
}

/// Exact single-thread `cta_step_single_thread` for `StGlobalF32` / `StGlobalF32AsBf16`.
pub proof fn lemma_wg_global_store_model(
    ctx: WgCvtCtx,
    pre: CtaState,
    a: WgGlobalStoreArgs,
) -> (res: (CtaState, MemoryEvent, int))
    requires
        0 <= a.t < ctx.members.len(),
        cta_state_shapes(pre, ctx.members.len()),
        cta_threads_well_formed(pre),
        pre.pending_stores.len() == 0,
        pre.threads[a.t].pc < ctx.lines.len(),
        a.out_dtype is F32 || a.out_dtype is Bf16,
        ctx.members[a.t].target_arch == ctx.l.target_arch,
        spec_current_rd(pre.threads[a.t], a.addr_rd) == Ok(a.ga),
        spec_current_f(pre.threads[a.t], a.val_f) == Ok(a.f_bits),
        0 <= a.f_bits < 4294967296 && Storage::F32.finite(a.f_bits),
        pre.ideal_regs[a.t].get(a.val_f.id) == Some(a.ideal_c),
        ideal_reg(
            pre.threads[a.t],
            IdealValues { regs: pre.ideal_regs[a.t], words: pre.global_ideal },
            a.val_f,
        ) == Some(a.ideal_c),
        ({
            let eb = element::width(a.out_dtype) as int;
            0 <= a.ga && a.ga + eb <= 18446744073709551616 && a.ga % eb == 0
        }),
        match a.out_dtype {
            Storage::F32 => ctx.lines[pre.threads[a.t].pc as int] == (FlatPtxLine::Inst {
                inst: KernelInst::StGlobalF32 { addr_rd: a.addr_rd, val_f: a.val_f },
            }),
            Storage::Bf16 => match ctx.lines[pre.threads[a.t].pc as int] {
                FlatPtxLine::Inst {
                    inst: KernelInst::StGlobalF32AsBf16 { addr_rd: a2, val_f: v2, tmp_h },
                } => a2 == a.addr_rd && v2 == a.val_f && (tmp_h.id as int)
                    < pre.threads[a.t].h.len() && exists|b16: int| #[trigger]
                    cvt_rn_bf16_f32(ctx.l.target_arch, a.f_bits).allows(b16),
                _ => false,
            },
            _ => false,
        },
        wgmma_reg_hazard_free(
            pre.pending_wgmmas,
            a.t,
            ctx.lines[pre.threads[a.t].pc as int]->Inst_inst,
        ),
    ensures
        ({
            let (post, ev, stored_bits) = res;
            let th = pre.threads[a.t];
            let n = ctx.members.len();
            &&& cta_step_single_thread(
                &ctx.s,
                &ctx.l,
                &ctx.inp,
                ctx.place,
                ctx.lines,
                ctx.members,
                pre,
                post,
                a.t,
            )
            &&& (forall|p2: CtaState| #[trigger]
                cta_step_single_thread(
                    &ctx.s,
                    &ctx.l,
                    &ctx.inp,
                    ctx.place,
                    ctx.lines,
                    ctx.members,
                    pre,
                    p2,
                    a.t,
                ) ==> p2 == post)
            &&& cta_state_shapes(post, n) && cta_threads_well_formed(post)
            &&& post.threads[a.t].pc == th.pc + 1
            &&& post.threads[a.t].r == th.r && post.threads[a.t].rd == th.rd
            &&& post.threads[a.t].p == th.p && post.threads[a.t].f == th.f
            &&& post.threads[a.t].h.len() == th.h.len()
            &&& (forall|u: int|
                0 <= u < n && u != a.t ==> post.threads[u] == pre.threads[u] && post.events[u]
                    == pre.events[u])
            &&& post.events[a.t] == pre.events[a.t].push(ev)
            &&& post.ideal_regs == pre.ideal_regs && post.packed_regs == pre.packed_regs
            &&& post.global_ideal == pre.global_ideal.insert(a.ga, a.ideal_c)
            &&& post.smem == pre.smem && post.smem_ideal == pre.smem_ideal && post.smem_last_write
                == pre.smem_last_write && post.smem_last_reads == pre.smem_last_reads
                && post.smem_tma_sync == pre.smem_tma_sync && post.smem_unpublished_generic
                == pre.smem_unpublished_generic && post.barriers == pre.barriers
                && post.barrier_init_owner == pre.barrier_init_owner && post.barrier_released
                == pre.barrier_released && post.barrier_release_clock == pre.barrier_release_clock
                && post.barrier_phase_vclock == pre.barrier_phase_vclock && post.barrier_phase_tma
                == pre.barrier_phase_tma && post.vclock == pre.vclock && post.tma_acquired
                == pre.tma_acquired && post.consumer_cursor == pre.consumer_cursor
                && post.pending_loads == pre.pending_loads && post.pending_stores
                == pre.pending_stores && post.pending_wgmmas == pre.pending_wgmmas
                && post.wgmma_seen_fence == pre.wgmma_seen_fence
                && (forall|wg: int| 0 <= wg < pre.wgmma_unfenced_f.len() && wg != a.t / 128
                    ==> post.wgmma_unfenced_f[wg] == pre.wgmma_unfenced_f[wg])
                && post.next_wgmma_group == pre.next_wgmma_group
                && post.next_bulk_group == pre.next_bulk_group
                && post.wg_reg_cap == pre.wg_reg_cap && post.bar_epoch == pre.bar_epoch && post.block_branch_history
                == pre.block_branch_history && post.warp_branch_history == pre.warp_branch_history
                && post.wg_branch_history == pre.wg_branch_history
            &&& ev.is_write && ev.addr == a.ga && ev.width == element::width(a.out_dtype)
            &&& valid_event_data(ev) && le_bytes_to_bits(ev.bytes) == stored_bits
            &&& match a.out_dtype {
                Storage::F32 => stored_bits == a.f_bits,
                Storage::Bf16 => cvt_rn_bf16_f32(ctx.l.target_arch, a.f_bits).allows(stored_bits),
                _ => false,
            }
        }),
{
    reveal(cta_step_single_thread);
    let th = pre.threads[a.t];
    let tctx = ctx.members[a.t];
    assert(spec_state_well_formed(th));
    let inst = ctx.lines[th.pc as int]->Inst_inst;
    let step_idx = pre.events[a.t].len();
    let pre_iv = IdealValues { regs: pre.ideal_regs[a.t], words: pre.global_ideal };
    let next_iv = IdealValues {
        regs: pre.ideal_regs[a.t],
        words: pre.global_ideal.insert(a.ga, a.ideal_c),
    };
    assert(ideal_transfer(inst, th, pre_iv) == Some(next_iv));
    let (next_th, ev, stored_bits) = match a.out_dtype {
        Storage::F32 => {
            let next_th = spec_with_pc(
                ThreadState { mem: spec_store_u32_le(th.mem, a.ga, a.f_bits), ..th },
                th.pc + 1,
            );
            let ev = MemoryEvent {
                step_index: step_idx,
                pc: th.pc,
                is_write: true,
                addr: a.ga,
                width: 4,
                bytes: spec_u32_le_bytes(a.f_bits),
            };
            assert(spec_step(ctx.lines, tctx, th) == StepOutcome::Next(next_th));
            assert(spec_step_mem_event(ctx.lines, tctx, th, step_idx) == Some(ev));
            lemma_wg_le_bytes_roundtrip(a.f_bits, false);
            (next_th, ev, a.f_bits)
        },
        Storage::Bf16 => {
            let tmp_h = match inst {
                KernelInst::StGlobalF32AsBf16 { tmp_h, .. } => tmp_h,
                _ => Reg16 { id: 0 },
            };
            let res_sc = cvt_rn_bf16_f32(ctx.l.target_arch, a.f_bits);
            let b0 = choose|b16: int| #[trigger] res_sc.allows(b16);
            let req = (tctx.scalar_choices)(th.scalar_ordinal);
            let h = match verikernel_model::operational::scalar::spec_resolve_scalar(res_sc, req) {
                Ok(v) => v,
                Err(_) => 0,
            };
            assert(verikernel_model::operational::scalar::spec_resolve_scalar(res_sc, req) == Ok(h)
                && res_sc.allows(h)) by {
                assert(res_sc->Finite_0.contains(b0));
            }
            let lo = h % 256;
            let hi = h / 256;
            let next_th = spec_with_pc(
                ThreadState {
                    scalar_ordinal: th.scalar_ordinal + 1,
                    h: th.h.update(tmp_h.id as int, Some(h)),
                    mem: th.mem.insert(a.ga, lo).insert(a.ga + 1, hi),
                    ..th
                },
                th.pc + 1,
            );
            let ev = MemoryEvent {
                step_index: step_idx,
                pc: th.pc,
                is_write: true,
                addr: a.ga,
                width: 2,
                bytes: seq![lo, hi],
            };
            assert(spec_step(ctx.lines, tctx, th) == StepOutcome::Next(next_th));
            assert(spec_step_mem_event(ctx.lines, tctx, th, step_idx) == Some(ev));
            lemma_wg_le_bytes_roundtrip(h, true);
            (next_th, ev, h)
        },
        _ => (
            th,
            MemoryEvent {
                step_index: 0,
                pc: 0,
                is_write: false,
                addr: 0,
                width: 0,
                bytes: Seq::empty(),
            },
            0,
        ),
    };
    let post = CtaState {
        threads: pre.threads.update(a.t, next_th),
        ideal_regs: pre.ideal_regs.update(a.t, next_iv.regs),
        events: pre.events.update(a.t, pre.events[a.t].push(ev)),
        global_ideal: next_iv.words,
        wgmma_unfenced_f: mark_unfenced_f(pre.wgmma_unfenced_f, a.t, inst),
        wgmma_unfenced_r: mark_unfenced_r(pre.wgmma_unfenced_r, a.t, inst),
        ..pre
    };
    lemma_step_result_well_formed(ctx.lines, tctx, th);
    assert forall|u: int| 0 <= u < ctx.members.len() implies #[trigger] spec_state_well_formed(
        post.threads[u],
    ) by {
        assert(spec_state_well_formed(pre.threads[u]));
    }
    assert(pre.ideal_regs.update(a.t, pre.ideal_regs[a.t]) =~= pre.ideal_regs);
    assert(inst_dst_r(inst) is None);
    (post, ev, stored_bits)
}

/// Pure `wg::d_coord` consumer tile bijection: every `(cwg, lt, ai)` maps injectively
/// into `[0..64*cons_wgs) × [0..tile_n)`, matching `OutAddr` offsets.
pub proof fn lemma_wg_d_coord_injective(
    cons_wgs: int,
    tile_n: int,
    p1: (int, int, int),
    p2: (int, int, int),
)
    requires
        1 <= cons_wgs <= 16 && (tile_n == 32 || tile_n == 64),
        0 <= p1.0 < cons_wgs && 0 <= p1.1 < 128 && 0 <= p1.2 < tile_n / 2,
        0 <= p2.0 < cons_wgs && 0 <= p2.1 < 128 && 0 <= p2.2 < tile_n / 2,
    ensures
        ({
            let (r1, c1) = wg::d_coord(p1.1, p1.2);
            let (r2, c2) = wg::d_coord(p2.1, p2.2);
            &&& 0 <= 64 * p1.0 + r1 < 64 * cons_wgs && 0 <= c1 < tile_n
            &&& (p1 != p2 ==> (64 * p1.0 + r1 != 64 * p2.0 + r2 || c1 != c2))
        }),
{
    let (r1, c1) = wg::d_coord(p1.1, p1.2);
    let (r2, c2) = wg::d_coord(p2.1, p2.2);
    let w1 = p1.1 / 32;
    let l1 = p1.1 % 32;
    let q1 = l1 / 4;
    let m1 = l1 % 4;
    let a1d4 = p1.2 / 4;
    let a1m4 = p1.2 % 4;
    let a1r = a1m4 / 2;
    let a1b = p1.2 % 2;
    let w2 = p2.1 / 32;
    let l2 = p2.1 % 32;
    let q2 = l2 / 4;
    let m2 = l2 % 4;
    let a2d4 = p2.2 / 4;
    let a2m4 = p2.2 % 4;
    let a2r = a2m4 / 2;
    let a2b = p2.2 % 2;
    lemma_fundamental_div_mod(p1.1, 32);
    lemma_fundamental_div_mod(l1, 4);
    lemma_fundamental_div_mod(p1.2, 4);
    lemma_fundamental_div_mod(a1m4, 2);
    lemma_fundamental_div_mod(p2.1, 32);
    lemma_fundamental_div_mod(l2, 4);
    lemma_fundamental_div_mod(p2.2, 4);
    lemma_fundamental_div_mod(a2m4, 2);
    assert(a1b == a1m4 % 2 && a2b == a2m4 % 2);
    assert(r1 == 16 * w1 + q1 + 8 * a1r && c1 == 8 * a1d4 + 2 * m1 + a1b);
    assert(r2 == 16 * w2 + q2 + 8 * a2r && c2 == 8 * a2d4 + 2 * m2 + a2b);
    assert(0 <= r1 < 64 && 0 <= c1 < tile_n && 0 <= r2 < 64 && 0 <= c2 < tile_n);
    if 64 * p1.0 + r1 == 64 * p2.0 + r2 && c1 == c2 {
        assert(p1.0 == p2.0 && w1 == w2 && a1r == a2r && q1 == q2 && a1d4 == a2d4 && m1 == m2 && a1b
            == a2b) by (nonlinear_arith)
            requires
                64 * p1.0 + r1 == 64 * p2.0 + r2 && c1 == c2,
                r1 == 16 * w1 + q1 + 8 * a1r && r2 == 16 * w2 + q2 + 8 * a2r,
                c1 == 8 * a1d4 + 2 * m1 + a1b && c2 == 8 * a2d4 + 2 * m2 + a2b,
                0 <= r1 < 64 && 0 <= r2 < 64,
                0 <= w1 < 4 && 0 <= w2 < 4 && 0 <= q1 < 8 && 0 <= q2 < 8,
                0 <= a1r < 2 && 0 <= a2r < 2 && 0 <= m1 < 4 && 0 <= m2 < 4,
                0 <= a1b < 2 && 0 <= a2b < 2,
        ;
        assert(p1 == p2);
    }
}

} // verus!
