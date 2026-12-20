//! Opaque epilogue local invariant (`tc_epi_local_inv`) covering normalization
//! (`RcpApproxFtzF32` + `MulRnF32`), `Xor128B` `StMatrixX4B16` shared-memory
//! staging (`Q -> O` reuse), and leader 4D `TmaStoreS2G` commit/wait.
use super::cta_ctx::*;
use super::cta_epi_plan::*;
use super::cta_epi_st_plan::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_pat_sound::*;
use super::cta_prologue_aux::*;
use super::cta_prologue_init::*;
use super::plan_types::*;
use verikernel_model::hardware::scalar::packed as hw_packed;
use verikernel_model::hardware::scalar::*;
use verikernel_model::ideal::*;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::analysis::Cut;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

/// Closed-form count of `TmaStoreS2G` tiles issued by leader at `pc0` inside `epi_tma_stores_valid`.
pub open spec fn tc_epi_stores_issued_at(geo: TcGeo, start_pc: int, pc0: int) -> nat {
    let p1 = if geo.d_halves == 1 {
        start_pc + 1
    } else {
        start_pc + 3
    };
    if pc0 <= start_pc {
        0nat
    } else if geo.d_halves == 1 {
        if geo.n_wgs == 1 || pc0 <= p1 + 2 {
            1nat
        } else {
            2nat
        }
    } else if pc0 <= start_pc + 2 {
        1nat
    } else if geo.n_wgs == 1 || pc0 <= p1 + 2 {
        2nat
    } else if pc0 <= p1 + 4 {
        3nat
    } else {
        4nat
    }
}

/// All columns in a row share the same mass and therefore the same reciprocal.
pub open spec fn epi_norm_cell(
    ctx: TcCtaCtx,
    st: CtaState,
    g: TcCtaGhost,
    t: int,
    oi: int,
) -> bool {
    let th = st.threads[t];
    let gt = g.th[t];
    let rcp = ctx.plan.pcs.epi_rcp_pc as int;
    let regs = &ctx.plan.regs;
    let epi = ctx.plan.epi;
    let row = tc_o_row(ctx, t, oi);
    let col = tc_o_col(ctx, t, oi);
    let acc = gt.o_acc[oi];
    let rv = ctx.row_vecs(row, col, g.row_scores[row - ctx.q_cta_row0()]);
    let fold = rv.samples().fold(0, acc.k_done, acc.m_ideal);
    let iv = IdealValues { regs: st.ideal_regs[t], words: st.global_ideal };
    let first = oi % 4 < 2;
    let l = if first {
        regs.l0
    } else {
        regs.l1
    };
    let inv = if first {
        epi.inv0_r
    } else {
        epi.inv1_r
    };
    let o = regs.o_regs@[oi];
    let q = gt.o_norm_f32[oi];
    &&& spec_current_f(th, l) == Ok(acc.mass_word)
    &&& ideal_reg(th, iv, l) == Some(fold.mass)
    &&& (th.pc >= rcp + (if first {
        2int
    } else {
        3int
    }) ==> {
        &&& spec_current_f(th, inv) is Ok
        &&& rcp_approx_ftz_f32(ctx.l.target_arch, acc.mass_word).allows(
            spec_current_f(th, inv)->Ok_0,
        )
        &&& ideal_reg(th, iv, inv) == Some(Cut::point(1real).div(fold.mass))
    })
    &&& if th.pc > rcp + 3 + oi {
        &&& spec_current_f(th, o) == Ok(q)
        &&& ideal_reg(th, iv, o) == Some(tc_out_ideal(ctx, row, col))
        &&& Storage::F32.finite(q) && hw_packed::castable(q)
        &&& forall|b: int| #[trigger]
            cvt_rn_bf16_f32(ctx.l.target_arch, q).allows(b) ==> 0 <= b < 65536 && tc_out_bf16_ok(
                ctx,
                row,
                col,
                b as u16,
            )
    } else {
        &&& spec_current_f(th, o) == Ok(acc.num_word)
        &&& ideal_reg(th, iv, o) == Some(fold.numerator)
    }
}

pub open spec fn tc_epi_norm_ok(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, t: int) -> bool {
    ctx.plan.pcs.loop_exit_pc as nat <= st.threads[t].pc <= ctx.plan.pcs.epi_bar0_pc as nat
        ==> forall|oi: int|
        0 <= oi < ctx.geo().o_reg_count() ==> #[trigger] epi_norm_cell(ctx, st, g, t, oi)
}

/// Number of completed collective stores. A lane cannot cross a store alone.
pub open spec fn epi_done(ctx: TcCtaCtx, pc: nat) -> nat {
    let off = pc as int - ctx.plan.pcs.epi_st_pc as int;
    if off < 0 {
        0nat
    } else if pc >= ctx.plan.pcs.epi_fence_pc as nat {
        4 * ctx.geo().d_halves as nat
    } else {
        ((off + 1) / 12) as nat
    }
}

pub open spec fn epi_pc_is_warp(ctx: TcCtaCtx, pc: nat) -> bool {
    ctx.plan.pcs.epi_st_pc as nat <= pc < ctx.plan.pcs.epi_fence_pc as nat && (pc as int
        - ctx.plan.pcs.epi_st_pc as int) % 12 == 10
}

pub open spec fn epi_pc_is_block(ctx: TcCtaCtx, pc: nat) -> bool {
    pc == ctx.plan.pcs.epi_bar0_pc as nat || pc == ctx.plan.pcs.epi_bar1_pc as nat
}

pub open spec fn epi_pack(
    ctx: TcCtaCtx,
    st: CtaState,
    g: TcCtaGhost,
    t: int,
    ord: int,
    k: int,
) -> bool {
    let th = st.threads[t];
    let gt = g.th[t];
    let epi = ctx.plan.epi;
    let bi = ord * 8;
    let lo = gt.o_out_bf16[bi + 2 * k];
    let hi = gt.o_out_bf16[bi + 2 * k + 1];
    let r0 = tc_o_row(ctx, t, bi + 2 * k);
    let c0 = tc_o_col(ctx, t, bi + 2 * k);
    let c1 = tc_o_col(ctx, t, bi + 2 * k + 1);
    &&& spec_current_r(th, epi.v_regs[k]) == Ok((lo as int) + 65536 * (hi as int))
    &&& tc_out_bf16_ok(ctx, r0, c0, lo) && tc_out_bf16_ok(ctx, r0, c1, hi)
    &&& st.packed_regs[t].get((epi.v_regs[k].id, 0int)) == Some(tc_out_ideal(ctx, r0, c0))
    &&& st.packed_regs[t].get((epi.v_regs[k].id, 1int)) == Some(tc_out_ideal(ctx, r0, c1))
}

/// Per-thread `StMatrixX4B16` staging scratch invariant (`epi_st_pc <= pc < epi_fence_pc`).
pub open spec fn tc_epi_st_ok(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, t: int) -> bool {
    let th = st.threads[t];
    let pc = th.pc as int;
    let geo = ctx.geo();
    let pcs = ctx.plan.pcs;
    let epi = ctx.plan.epi;
    let st_pc = pcs.epi_st_pc as int;
    let gw = ctx.t_gwarp(t);
    let wg = ctx.t_wg(t);
    let warp = ctx.t_warp(t);
    let lane = ctx.t_lane(t);
    let ord = epi_st_ord(ctx, th.pc);
    let dh = ord / 4;
    let chunk = ord % 4;
    let sub = epi_st_sub(ctx, th.pc);
    let in_dh1 = dh == 1;
    &&& g.epi.warps_done[gw] == epi_done(ctx, th.pc)
    &&& (st_pc <= pc < pcs.epi_fence_pc as int ==> {
        &&& (in_dh1 && pc == st_pc + 47 ==> g.epi.warps_done[gw] == 4)
        &&& (!(in_dh1 && pc == st_pc + 47) ==> {
            let swz_off: int = if chunk == 0 {
                4
            } else {
                5
            };
            let col_b: int = chunk * 32 + (lane / 16) * 16;
            let row_w: int = warp * 16 + (lane % 16);

            let blk_addr: int = ctx.q_tile_addr(wg, dh);
            &&& g.epi.warps_done[gw] == (dh * 4 + chunk) as nat
            &&& (in_dh1 ==> spec_current_r(th, epi.blk_r) == Ok(blk_addr))
            &&& (forall|k: int|
                0 <= k < 4 && k < sub ==> #[trigger] epi_pack(ctx, st, g, t, ord, k))
            &&& (chunk > 0 && 5 <= sub < swz_off + 6 ==> spec_current_r(th, epi.col_r) == Ok(col_b))
            &&& (swz_off <= sub <= swz_off + 6 ==> swz_step_ok(
                th,
                epi.st_addr_r,
                epi.lin_r,
                epi.swz_r,
                blk_addr,
                row_w,
                col_b,
                sub - swz_off,
            ))
        })
    })
}

/// Leader `TmaStoreS2G` + `BulkCommitGroup` + `BulkWaitGroup(0)` scratch & progress invariant.
pub open spec fn tc_epi_store_ok(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost) -> bool {
    let geo = ctx.geo();
    let pcs = ctx.plan.pcs;
    let epi = ctx.plan.epi;
    let pc0 = st.threads[0].pc as int;
    let th0 = st.threads[0];
    let st_s = pcs.epi_store_if_pc as int + 1;
    let end_s = epi.store_end_pc as int;
    let n_tiles = (geo.n_wgs * geo.d_halves) as nat;
    let p1 = if geo.d_halves == 1 {
        st_s + 1
    } else {
        st_s + 3
    };
    &&& ((g.q_phase is ReusedForO) == (pc0 > pcs.epi_bar0_pc as int))
    &&& (g.q_phase is ReusedForO ==> forall|t: int|
        0 <= t < ctx.n_threads() ==> (#[trigger] st.threads[t]).pc > pcs.epi_bar0_pc as nat)
    &&& (forall|t: int|
        0 <= t < ctx.n_threads() ==> (#[trigger] g.epi.fenced[t]) == (st.threads[t].pc
            > pcs.epi_fence_pc as nat))
    &&& (g.epi.bar1_done == (st.threads[0].pc > pcs.epi_bar1_pc as nat))
    &&& (g.epi.bar1_done ==> forall|t: int|
        0 <= t < ctx.n_threads() ==> (#[trigger] st.threads[t]).pc > pcs.epi_bar1_pc as nat)
    &&& (pc0 <= st_s ==> g.epi.stores_issued == 0 && !g.epi.stores_committed)
    &&& (st_s < pc0 < end_s ==> {
        &&& g.epi.stores_issued == tc_epi_stores_issued_at(geo, st_s, pc0)
        &&& g.epi.stores_committed == (pc0 > end_s - 2)
        &&& (geo.d_halves == 2 && pc0 == st_s + 2 ==> spec_current_r(th0, epi.src_tmp_r) == Ok(
            ctx.q_tile_addr(0, 1),
        ))
        &&& (geo.n_wgs == 2 && pc0 > p1 ==> spec_current_r(th0, epi.row_tmp_r) == Ok(
            ctx.q_cta_row0() + 64,
        ))
        &&& (geo.n_wgs == 2 && pc0 == p1 + 2 ==> spec_current_r(th0, epi.src_tmp_r) == Ok(
            ctx.q_tile_addr(1, 0),
        ))
        &&& (geo.n_wgs == 2 && geo.d_halves == 2 && pc0 == p1 + 4 ==> spec_current_r(
            th0,
            epi.src_tmp_r,
        ) == Ok(ctx.q_tile_addr(1, 1)))
    })
    &&& (pc0 >= end_s ==> g.epi.stores_issued == n_tiles && g.epi.stores_committed
        && st.pending_stores.len() == 0)
}

/// A pending tile retains a unique address even if later tiles retire first.
pub open spec fn epi_queue(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost) -> bool {
    epi_queue_data(
        ctx,
        st.pending_stores,
        g.epi.stores_issued,
        g.epi.store_read,
        g.epi.store_retired,
    )
}

pub open spec fn epi_queue_data(
    ctx: TcCtaCtx,
    pending: Seq<PendingTmaStore>,
    issued: nat,
    read: Seq<bool>,
    retired: Seq<bool>,
) -> bool {
    &&& epi_ledger(ctx, pending, issued, read, retired)
    &&& forall|i: int|
        0 <= i < pending.len() ==> {
            let ps = #[trigger] pending[i];
            &&& ps.smem_read_done ==> forall|k: int|
                0 <= k < 4096 ==> {
                    let b = #[trigger] ps.snapshot_bytes[k];
                    0 <= b[0] < 256 && 0 <= b[1] < 256
                }
        }
}

pub open spec fn epi_has(p: Seq<PendingTmaStore>, a: int) -> bool {
    exists|j: int| 0 <= j < p.len() && (#[trigger] p[j]).smem_addr == a
}

pub open spec fn epi_ledger(
    ctx: TcCtaCtx,
    pending: Seq<PendingTmaStore>,
    issued: nat,
    read: Seq<bool>,
    retired: Seq<bool>,
) -> bool {
    forall|ti: int|
        0 <= ti < ctx.geo().n_wgs * ctx.geo().d_halves ==> #[trigger] epi_item(
            pending,
            ctx.arena_base(),
            issued,
            read,
            retired,
            ti,
        )
}

pub open spec fn epi_item(
    pending: Seq<PendingTmaStore>,
    base: int,
    issued: nat,
    read: Seq<bool>,
    retired: Seq<bool>,
    ti: int,
) -> bool {
    &&& (ti >= issued ==> !read[ti] && !retired[ti])
    &&& epi_has(pending, base + 8192 * ti) == (ti < issued && !retired[ti])
}

/// No pending input or matrix operation can use the storage being reassigned.
pub open spec fn epi_drained(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost) -> bool {
    &&& st.pending_loads.len() == 0 && st.pending_wgmmas.len() == 0
    &&& (forall|s: nat| s < ctx.geo().stages ==> (#[trigger] g.slots[s as int]) is Empty)
    &&& (ctx.geo().backend == TcBackend::Wgmma ==> g.vt.iter < ctx.num_iters())
}

pub open spec fn epi_written(ctx: TcCtaCtx, e: TcEpiGhost, a: int) -> bool {
    let k = tma_swizzle_addr(a, SwizzleKind::Xor128B) - ctx.arena_base();
    let tile = k / 8192;
    let h = ctx.geo().d_halves as int;
    let gw = 4 * (if h == 2 {
        tile / 2
    } else {
        tile
    }) + (k % 8192) / 2048;
    let ord = 4 * (if h == 2 {
        tile % 2
    } else {
        0int
    }) + (k % 128) / 32;
    ord < e.warps_done[gw]
}

/// Every staged byte is either awaiting a fence or carries its publication clock.
pub open spec fn epi_bytes(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost) -> bool {
    g.q_phase is ReusedForO ==> {
        &&& epi_drained(ctx, st, g)
        &&& (forall|a: int| #[trigger]
            st.smem_unpublished_generic.dom().contains(a) ==> ctx.arena_base() <= a
                < ctx.arena_base() + ctx.geo().q_bytes
                && !g.epi.fenced[st.smem_unpublished_generic[a] as int])
        &&& forall|a: int|
            ctx.arena_base() <= a < ctx.arena_base() + ctx.geo().q_bytes ==> {
                &&& #[trigger] st.smem.dom().contains(a)
                &&& st.smem_last_write.dom().contains(a) == epi_written(ctx, g.epi, a)
                &&& (st.smem_last_write.dom().contains(a) ==> {
                    let (w, clk) = st.smem_last_write[a];
                    &&& !st.smem_tma_sync.dom().contains(a)
                    &&& w < ctx.n_threads() && st.vclock[w as int][w as int] >= clk
                    &&& 0 <= st.smem[a] < 256
                })
                &&& (g.epi.bar1_done ==> smem_byte_readable(
                    st.vclock[0],
                    st.tma_acquired[0],
                    st,
                    a,
                    true,
                ) && 0 <= st.smem[a] < 256)
            }
    }
}

#[verifier::opaque]
pub open spec fn tc_epi_local_inv(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost) -> bool {
    &&& tc_epi_store_ok(ctx, st, g)
    &&& epi_queue(ctx, st, g)
    &&& epi_bytes(ctx, st, g)
    &&& forall|t: int|
        #![trigger st.threads[t]]
        #![trigger tc_epi_st_ok(ctx,st,g,t)]
        0 <= t < ctx.n_threads() ==> tc_epi_norm_ok(ctx, st, g, t) && tc_epi_st_ok(ctx, st, g, t)
}

pub proof fn lemma_epi_local_init(ctx: TcCtaCtx, g0: TcCtaGhost)
    requires
        ctx.wf(),
        g0 == tc_initial_ghost(ctx, g0.row_scores),
    ensures
        tc_epi_local_inv(ctx, cta_initial(&ctx.p, ctx.mem, ctx.n_threads()), g0),
{
    lemma_prologue_geo_facts(ctx);
    lemma_epi_layout(ctx);
    reveal(tc_epi_local_inv);
}

/// Exited lanes retain their registers and rows while other warps finish.
pub proof fn lemma_epi_local_frame(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
)
    requires
        ctx.wf(),
        tc_cta_inv(ctx, pre, g),
        tc_cta_inv(ctx, post, g2),
        tc_epi_local_inv(ctx, pre, g),
        g2.epi == g.epi,
        forall|t: int, oi: int|
            0 <= t < ctx.n_threads() && post.threads[t].pc >= ctx.plan.pcs.loop_exit_pc as nat && 0
                <= oi < ctx.geo().o_reg_count() ==> #[trigger] g2.row_scores[tc_o_row(ctx, t, oi)
                - ctx.q_cta_row0()] == g.row_scores[tc_o_row(ctx, t, oi) - ctx.q_cta_row0()],
        !(g.q_phase is ReusedForO),
        !(g2.q_phase is ReusedForO),
        forall|t: int|
            0 <= t < ctx.n_threads() ==> {
                let pc = (#[trigger] pre.threads[t]).pc;
                if pc < ctx.plan.pcs.loop_exit_pc as nat {
                    post.threads[t].pc <= ctx.plan.pcs.loop_exit_pc as nat
                } else {
                    post.threads[t] == pre.threads[t] && post.ideal_regs[t] == pre.ideal_regs[t]
                        && g2.th[t] == g.th[t]
                }
            },
    ensures
        tc_epi_local_inv(ctx, post, g2),
{
    lemma_prologue_geo_facts(ctx);
    lemma_epi_layout(ctx);
    reveal(tc_epi_local_inv);
    reveal(tc_inv_threads);
    reveal(tc_inv_shapes);
    reveal(tc_inv_pending);
    let p = ctx.plan.pcs;
    assert(pre.pending_stores.len() == 0) by {
        if pre.pending_stores.len() > 0 {
            assert(tc_pending_store_ok(ctx, g, pre.pending_stores[0]));
        }
    }
    assert(post.pending_stores.len() == 0) by {
        if post.pending_stores.len() > 0 {
            assert(tc_pending_store_ok(ctx, g2, post.pending_stores[0]));
        }
    }
    assert forall|t: int| 0 <= t < ctx.n_threads() implies {
        let pc = (#[trigger] post.threads[t]).pc;
        &&& pc <= p.epi_bar0_pc as nat
        &&& tc_epi_norm_ok(ctx, post, g2, t)
        &&& tc_epi_st_ok(ctx, post, g2, t)
    } by {
        let pc = post.threads[t].pc;
        assert(tc_epi_st_ok(ctx, pre, g, t));
        assert(pre.threads[t].pc <= p.epi_bar0_pc as nat);
        assert(pc <= p.epi_bar0_pc as nat);
        assert(tc_epi_st_ok(ctx, post, g2, t));
        if pc >= p.loop_exit_pc as nat {
            assert(tc_th_persist_ok(ctx, post, g2, t) && tc_th_epi_ok(ctx, post, g2, t));
            assert forall|oi: int|
                0 <= oi < ctx.geo().o_reg_count() implies #[trigger] epi_norm_cell(
                ctx,
                post,
                g2,
                t,
                oi,
            ) by {
                if pc > p.loop_exit_pc as nat {
                    assert(epi_norm_cell(ctx, pre, g, t, oi));
                } else {
                    let _ = g2.th[t].o_acc[oi];
                }
            }
        }
    }
    assert(pre.pending_stores =~= post.pending_stores);
    assert(epi_queue(ctx, post, g2));
    assert(tc_epi_store_ok(ctx, post, g2));
}

} // verus!
