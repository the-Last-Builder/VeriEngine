//! Per-slot ghost ownership types (`SlotPhase`, `EpiGhost`, `WgGhost`) and
//! pure helper specs shared across all 6 clauses of `wg_cta_inv`.
use super::plan_valid::*;
use super::{WgCtx, WgPcs, WgPlan};
use crate::tiled::contraction_eval::*;
use crate::tiled::pipeline::cta_inv::*;
use verikernel_model::effects::element;
use verikernel_model::fragments::warpgroup as wg;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::analysis::Cut;
use verimath_model::number::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::Storage;
use vstd::prelude::*;

verus! {

/// Per-slot ownership phase for pipeline slot `s in 0..stages`.
pub ghost enum SlotPhase {
    /// Owned by producer for generation `epoch` (`k = epoch * stages + s`); all prior
    /// consumer reads of `epoch - 1` happened-before `empty[s]` phase `epoch % 2`.
    Empty { epoch: nat },
    /// Producer leader (`t == 0`) issued TMA G2S transfers for `epoch`; not yet `Readable`.
    Filling {
        epoch: nat,
        a_issued: bool,
        b_issued: bool,
        a_done: bool,
        b_done: bool,
        tx_funded: bool,
    },
    /// TMA G2S for `epoch` completed and `full[s]` flipped to `(epoch + 1) % 2`.
    /// Slot bytes are immutable; `arrived[ct]` tracks `mbarrier_arrive(empty[s])`.
    Readable { epoch: nat, arrived: Seq<bool> },
}

/// Ghost progress of the consumer epilogue (`GlobalStore` or `TmaStoreS2g`).
pub ghost struct EpiGhost {
    /// For `TmaStoreS2g`: number of completed `stmatrix` chunks per consumer warp.
    pub warps_done: Seq<nat>,
    /// For `TmaStoreS2g`: whether each consumer thread completed `FenceProxyAsyncSharedCta`.
    pub fenced: Seq<bool>,
    /// For `TmaStoreS2g`: whether each consumer thread completed `MbarrierArrive(epi_bar)`.
    pub epi_arrived: Seq<bool>,
    /// For `GlobalStore`: number of global stores executed per consumer thread (`0..=D`).
    pub stores_done: Seq<nat>,
    /// For `GlobalStore`: per consumer thread map `acc_idx -> events[128 + ct]` index.
    pub store_ev_idx: Seq<Map<nat, int>>,
    /// For `TmaStoreS2g`: leader S2G pipeline progress.
    pub s2g_issued: bool,
    pub s2g_committed: bool,
    pub s2g_read_done: bool,
    pub s2g_retired: bool,
}

/// Complete CTA ghost witness for arbitrary warp-specialized interleavings.
pub ghost struct WgGhost {
    pub bar_done: bool,
    pub wg_reg_done: Seq<bool>,
    pub slots: Seq<SlotPhase>,
    pub prod_iter: Seq<nat>,
    pub cons_iter: Seq<nat>,
    pub wgmma_k: Seq<nat>,
    pub wgmma_committed: Seq<bool>,
    /// Logical F32 accumulator words per consumer thread (`cons_threads x num_acc`).
    pub acc_words: Seq<Seq<int>>,
    pub epi: EpiGhost,
}

/// Count of `false` entries in a boolean sequence.
pub open spec fn wg_count_false(bs: Seq<bool>) -> nat
    decreases bs.len(),
{
    if bs.len() == 0 {
        0nat
    } else {
        wg_count_false(bs.drop_last()) + if bs.last() {
            0nat
        } else {
            1nat
        }
    }
}

/// Predicate register written by `MbarrierWaitParity` at `wpc`.
pub open spec fn wg_wait_pred(lines: Seq<FlatPtxLine>, wpc: usize) -> Pred {
    match lines[wpc as int] {
        FlatPtxLine::Inst { inst: KernelInst::MbarrierWaitParity { pred, .. } } => pred,
        _ => Pred { id: 0 },
    }
}

/// True iff thread `th` passed the `MbarrierWaitParity` retry loop `(wait_pc, wait_bra_pc)`
/// within `[wait_bra_pc, end_pc]`.
pub open spec fn wg_passed_wait(
    lines: Seq<FlatPtxLine>,
    wait_pc: usize,
    wait_bra_pc: usize,
    end_pc: usize,
    th: ThreadState,
) -> bool {
    let wp = wg_wait_pred(lines, wait_pc);
    (wait_bra_pc < th.pc && th.pc <= end_pc) || (th.pc == wait_bra_pc && (wp.id as int) < th.p.len()
        && th.p[wp.id as int] == Some(true))
}

/// Logical producer issue count (increments at `prod_tx_pc`, invariant across backedge).
pub open spec fn wg_prod_issued_k(pcs: WgPcs, g: WgGhost, st: CtaState, t: int) -> nat {
    if st.threads[t].pc > pcs.prod_tx_pc && st.threads[t].pc <= pcs.prod_back_bra_pc {
        g.prod_iter[t] + 1
    } else {
        g.prod_iter[t]
    }
}

/// Logical consumer arrival count (increments at `cons_arr_empty_pc`, invariant across backedge).
pub open spec fn wg_cons_done_k(pcs: WgPcs, g: WgGhost, st: CtaState, ct: int) -> nat {
    if st.threads[128 + ct].pc > pcs.cons_arr_empty_pc && st.threads[128 + ct].pc
        <= pcs.cons_back_bra_pc {
        g.cons_iter[ct] + 1
    } else {
        g.cons_iter[ct]
    }
}

/// Logical consumer WGMMA iteration count (increments at `cons_wgmma_wait_pc`, invariant across backedge).
pub open spec fn wg_cons_wgmma_iter(pcs: WgPcs, g: WgGhost, st: CtaState, ct: int) -> nat {
    if st.threads[128 + ct].pc > pcs.cons_wgmma_wait_pc && st.threads[128 + ct].pc
        <= pcs.cons_back_bra_pc {
        g.cons_iter[ct] + 1
    } else {
        g.cons_iter[ct]
    }
}

/// Expected `consumer_cursor[t][addr]` value (defaults to `0` if absent).
pub open spec fn wg_cursor_val(cur: Map<int, nat>, addr: int) -> nat {
    if cur.dom().contains(addr) {
        cur[addr]
    } else {
        0nat
    }
}

/// Exact deterministic branch history for thread `t` at `(pc, iter)` under `scope`.
pub open spec fn wg_branch_hist_for(
    lines: Seq<FlatPtxLine>,
    plan: WgPlan,
    t: int,
    pc: nat,
    iter: nat,
    scope: CollectiveScope,
) -> Seq<(nat, bool)> {
    let pcs = plan.pcs;
    match scope {
        CollectiveScope::Block => Seq::empty(),
        CollectiveScope::Warp | CollectiveScope::Warpgroup => {
            if pc <= pcs.split_bra_pc {
                Seq::empty()
            } else if t < 128 {
                if branch_controls_scope(lines, pcs.split_bra_pc as int, scope) {
                    seq![(pcs.split_bra_pc as nat, false)]
                } else {
                    Seq::empty()
                }
            } else {
                let prefix = if branch_controls_scope(lines, pcs.split_bra_pc as int, scope) {
                    seq![(pcs.split_bra_pc as nat, true)]
                } else {
                    Seq::empty()
                };
                prefix + expected_branch_hist(
                    pcs.cons_cond_bra_pc,
                    iter,
                    pcs.cons_cond_bra_pc < pc && pc <= pcs.cons_back_bra_pc,
                    pc >= pcs.cons_exit_label_pc,
                    branch_controls_scope(lines, pcs.cons_cond_bra_pc as int, scope),
                )
            }
        },
    }
}

/// Global `(row, col)` output coordinate for consumer thread `ct` and accumulator `a`.
pub open spec fn wg_cell_coord(ctx: WgCtx, plan: WgPlan, ct: int, a: int) -> (int, int) {
    let lay = plan.layout;
    let (cwg, lt) = (ct / 128, ct % 128);
    let (dr, dc) = wg::d_coord(lt, a);
    (
        (ctx.ctx0().coords.cta_y as int) * (lay.tile_m as int) + cwg * 64 + dr,
        (ctx.ctx0().coords.cta_x as int) * (lay.tile_n as int) + dc,
    )
}

/// Global byte address of CTA output cell `(r_loc, c_loc)` in `plan.layout.out_buf`.
pub open spec fn wg_out_cell_addr(ctx: WgCtx, plan: WgPlan, r_loc: int, c_loc: int) -> int {
    let lay = plan.layout;
    cell_address(
        &ctx.s,
        &ctx.inp,
        ctx.ctx0(),
        lay.out_buf,
        seq![
            (ctx.ctx0().coords.cta_y as int) * (lay.tile_m as int) + r_loc,
            (ctx.ctx0().coords.cta_x as int) * (lay.tile_n as int) + c_loc,
        ],
    )
}

/// Total 16-wide `Bf16Dot` steps logically accumulated in `g.acc_words[ct]`.
pub open spec fn wg_cons_steps(plan: WgPlan, st: CtaState, g: WgGhost, ct: int) -> nat {
    let pcs = plan.pcs;
    let ks = plan.layout.k_steps as nat;
    let pc = st.threads[128 + ct].pc;
    let cwg = ct / 128;
    if !g.bar_done || pc < pcs.cons_hdr_pc {
        0nat
    } else if pc >= pcs.cons_exit_label_pc {
        plan.layout.trips() * ks
    } else if pc <= pcs.cons_wgmma_fence_pc {
        g.cons_iter[ct] * ks
    } else if pc <= pcs.cons_wgmma_wait_pc {
        g.cons_iter[ct] * ks + g.wgmma_k[cwg]
    } else {
        (g.cons_iter[ct] + 1) * ks
    }
}

/// Exact `DotLoopErrorPlan` + `contraction_exact_cut` accuracy invariant for one F32 accumulator.
pub open spec fn wg_acc_word_ok(
    ctx: WgCtx,
    plan: WgPlan,
    ct: int,
    a: int,
    word: int,
    ideal: Cut,
    steps: nat,
) -> bool {
    let lay = plan.layout;
    let (row, col) = wg_cell_coord(ctx, plan, ct, a);
    let exact_r = contraction_exact_real(
        &ctx.inp,
        lay.lhs_buf as int,
        lay.rhs_buf as int,
        Seq::empty(),
        row,
        col,
        16 * steps,
    );
    let exact_c = contraction_exact_cut(
        &ctx.inp,
        lay.lhs_buf as int,
        lay.rhs_buf as int,
        Seq::empty(),
        row,
        col,
        16 * steps,
    );
    &&& Storage::F32.finite(word)
    &&& ideal == exact_c
    &&& abs(Storage::F32.decode(word) - exact_r) <= (steps as real) * real_dy(plan.err.eps_step)
    &&& abs(exact_r) <= (steps as real) * real_dy(plan.err.block_mag)
}

/// Decoded output bytes at global `(row, col)` are finite and within `plan.err.total_err`.
pub open spec fn wg_out_bytes_ok(
    ctx: WgCtx,
    plan: WgPlan,
    row: int,
    col: int,
    bytes: Seq<int>,
) -> bool {
    let lay = plan.layout;
    let w = lay.elem_bytes() as nat;
    let exact_r = contraction_exact_real(
        &ctx.inp,
        lay.lhs_buf as int,
        lay.rhs_buf as int,
        Seq::empty(),
        row,
        col,
        lay.k_val as nat,
    );
    let bits = if w == 2 {
        bytes[0] + 256 * bytes[1]
    } else {
        bytes[0] + 256 * bytes[1] + 65536 * bytes[2] + 16777216 * bytes[3]
    };
    &&& bytes.len() == w
    &&& (forall|j: int| 0 <= j < w ==> 0 <= #[trigger] bytes[j] < 256)
    &&& lay.out_dtype.finite(bits)
    &&& abs(lay.out_dtype.decode(bits) - exact_r) <= real_dy(plan.err.total_err)
}

/// Tile A (`[tile_m, tile_k]` BF16) bytes & ideal values loaded in slot `k_iter % stages`
/// (preserves across consumer WGMMA reads by not constraining `smem_last_reads`).
#[verifier::opaque]
pub open spec fn wg_tile_a_loaded(ctx: WgCtx, plan: WgPlan, k_iter: nat, st: CtaState) -> bool {
    let lay = plan.layout;
    let slot = k_iter % (lay.stages as nat);
    let lap = k_iter / (lay.stages as nat);
    let base_a = lay.slot_a_addr(&ctx.l, ctx.place(), slot);
    let mb = lay.full_bar_addr(&ctx.l, ctx.place(), slot);
    &&& (forall|a: int|
        base_a <= a < base_a + (lay.a_bytes as int) ==> {
            &&& #[trigger] st.smem.dom().contains(a)
            &&& !st.smem_unpublished_generic.dom().contains(a)
            &&& !st.smem_last_write.dom().contains(a)
            &&& st.smem_tma_sync.get(a) == Some((mb, lap))
        })
    &&& (forall|row: int, kk: int|
        0 <= row < (lay.tile_m as int) && 0 <= kk < (lay.tile_k as int) ==> {
            let pos = seq![
                (ctx.ctx0().coords.cta_y as int) * (lay.tile_m as int) + row,
                (k_iter as int) * (lay.tile_k as int) + kk,
            ];
            let ga = cell_address(&ctx.s, &ctx.inp, ctx.ctx0(), lay.lhs_buf, pos);
            let phys = #[trigger] tma_swizzle_addr(
                base_a + (row * (lay.tile_k as int) + kk) * 2,
                lay.swizzle_a,
            );
            &&& base_a <= phys && phys + 2 <= base_a + (lay.a_bytes as int) && phys % 2 == 0
            &&& st.smem.get(phys) == Some(ctx.mem[ga]) && st.smem.get(phys + 1) == Some(
                ctx.mem[ga + 1],
            )
            &&& smem_ideal_typed(Storage::Bf16, st.smem_ideal, phys) == Some(
                Cut::point(Storage::Bf16.decode(element::load(Storage::Bf16, ctx.mem, ga))),
            )
        })
}

/// Tile B (`[tile_n, tile_k]` BF16) bytes & ideal values loaded in slot `k_iter % stages`.
#[verifier::opaque]
pub open spec fn wg_tile_b_loaded(ctx: WgCtx, plan: WgPlan, k_iter: nat, st: CtaState) -> bool {
    let lay = plan.layout;
    let slot = k_iter % (lay.stages as nat);
    let lap = k_iter / (lay.stages as nat);
    let base_b = lay.slot_b_addr(&ctx.l, ctx.place(), slot);
    let mb = lay.full_bar_addr(&ctx.l, ctx.place(), slot);
    &&& (forall|a: int|
        base_b <= a < base_b + (lay.b_bytes as int) ==> {
            &&& #[trigger] st.smem.dom().contains(a)
            &&& !st.smem_unpublished_generic.dom().contains(a)
            &&& !st.smem_last_write.dom().contains(a)
            &&& st.smem_tma_sync.get(a) == Some((mb, lap))
        })
    &&& (forall|col: int, kk: int|
        0 <= col < (lay.tile_n as int) && 0 <= kk < (lay.tile_k as int) ==> {
            let pos = seq![
                (ctx.ctx0().coords.cta_x as int) * (lay.tile_n as int) + col,
                (k_iter as int) * (lay.tile_k as int) + kk,
            ];
            let ga = cell_address(&ctx.s, &ctx.inp, ctx.ctx0(), lay.rhs_buf, pos);
            let phys = #[trigger] tma_swizzle_addr(
                base_b + (col * (lay.tile_k as int) + kk) * 2,
                lay.swizzle_b,
            );
            &&& base_b <= phys && phys + 2 <= base_b + (lay.b_bytes as int) && phys % 2 == 0
            &&& st.smem.get(phys) == Some(ctx.mem[ga]) && st.smem.get(phys + 1) == Some(
                ctx.mem[ga + 1],
            )
            &&& smem_ideal_typed(Storage::Bf16, st.smem_ideal, phys) == Some(
                Cut::point(Storage::Bf16.decode(element::load(Storage::Bf16, ctx.mem, ga))),
            )
        })
}

} // verus!
