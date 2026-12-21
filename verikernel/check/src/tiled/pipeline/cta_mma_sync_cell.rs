//! Isolated per-cell numerical and ideal-cut soundness proof for one `(row, col)`
//! output cell of `MmaSyncBf16M16N8K16` (`16`-element K-slice dot step).
use super::cta_common::*;
use super::cta_mma_inv::*;
use super::plan::{MmaLoadSite, MmaStepSite};
use super::ring_layout::*;
use crate::model_proofs::fragments::core as frag_laws;
use crate::tiled::contraction_eval::*;
use crate::tiled::dot_error::*;
use crate::tiled::tc_step::*;
use verikernel_model::fragments;
use verikernel_model::hardware::tensor::Bf16Dot;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::warp;
use verikernel_model::warp::product as warp_mma;
use verikernel_model::warp::rounds;
use verimath_check::model_proofs::analysis::*;
use verimath_model::analysis::Cut;
use verimath_model::number::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::Storage;
use verimath_model::CoreDy;
use vstd::prelude::*;

verus! {

/// Read-only per-warp operand context for single-cell `MmaSyncBf16M16N8K16` soundness proofs.
pub ghost struct MmaSyncCellCtx {
    pub inp: InputState,
    pub ctx0: ThreadContext,
    pub rl: RingLayout,
    pub n_panels: u32,
    pub k_steps: u32,
    pub inst: KernelInst,
    pub a_ld: MmaLoadSite,
    pub b_ld: MmaLoadSite,
    pub st: MmaStepSite,
    pub w_pre: Seq<ThreadState>,
    pub w_iv_pre: Seq<IdealValues>,
    pub w_packed: Seq<Map<(u32, int), Cut>>,
    pub k_prev: nat,
}

/// Extensionality for `quantity::sum_cuts`.
proof fn lemma_mma_sum_cuts_ext(n: nat, f: spec_fn(int) -> Cut, g: spec_fn(int) -> Cut)
    requires
        forall|j: int| 0 <= j < n ==> #[trigger] f(j) == #[trigger] g(j),
    ensures
        quantity::sum_cuts(n, f) == quantity::sum_cuts(n, g),
    decreases n,
{
    if n > 0 {
        lemma_mma_sum_cuts_ext((n - 1) as nat, f, g);
        assert(f((n - 1) as int) == g((n - 1) as int));
    }
}

/// Inductive exact real difference for a `<= 16`-element BF16 dot slice.
proof fn lemma_contraction_exact_slice_diff(
    inp: &InputState,
    lhs_buf: int,
    rhs_buf: int,
    batch: Shape,
    row: int,
    col: int,
    k_base: nat,
    dot: Bf16Dot,
    n: nat,
)
    requires
        n <= 16,
        dot.a.len() == 16 && dot.b.len() == 16,
        forall|k: int|
            #![trigger dot.a[k]]
            0 <= k < n ==> {
                let a_bits = old_bits(
                    inp,
                    lhs_buf,
                    batch.push(row).push((k_base + k as nat) as int),
                );
                let b_bits = old_bits(
                    inp,
                    rhs_buf,
                    batch.push(col).push((k_base + k as nat) as int),
                );
                dot.a[k] as int == a_bits && dot.b[k] as int == b_bits
            },
    ensures
        contraction_exact_real(inp, lhs_buf, rhs_buf, batch, row, col, k_base + n)
            == contraction_exact_real(inp, lhs_buf, rhs_buf, batch, row, col, k_base) + (
        dot.decoded(n).x - Storage::F32.decode(dot.c as int)),
    decreases n,
{
    if n > 0 {
        let prev = (n - 1) as nat;
        lemma_contraction_exact_slice_diff(
            inp,
            lhs_buf,
            rhs_buf,
            batch,
            row,
            col,
            k_base,
            dot,
            prev,
        );
        let _ = dot.a[prev as int];
    }
}

/// Exact real sum and ideal-cut sum equality for a `<= 16`-element BF16 dot slice,
/// delegated directly to `crate::tiled::tc_step::lemma_tc_ktile_slice_sum`.
pub proof fn lemma_dot_exact_and_cut(
    inp: &InputState,
    lhs_buf: int,
    rhs_buf: int,
    batch: Shape,
    row: int,
    col: int,
    k_base: nat,
    dot: Bf16Dot,
    n: nat,
    prod_fn: spec_fn(int) -> Cut,
)
    requires
        n <= 16,
        dot.a.len() == 16 && dot.b.len() == 16,
        Storage::F32.finite(dot.c as int),
        forall|k: int|
            #![trigger dot.a[k]]
            0 <= k < 16 ==> {
                let a_bits = old_bits(
                    inp,
                    lhs_buf,
                    batch.push(row).push((k_base + k as nat) as int),
                );
                let b_bits = old_bits(
                    inp,
                    rhs_buf,
                    batch.push(col).push((k_base + k as nat) as int),
                );
                &&& dot.a[k] as int == a_bits
                &&& dot.b[k] as int == b_bits
                &&& Storage::Bf16.finite(a_bits)
                &&& Storage::Bf16.finite(b_bits)
                &&& prod_fn(k) == Cut::point(Storage::Bf16.decode(a_bits)).mul(
                    Cut::point(Storage::Bf16.decode(b_bits)),
                )
            },
    ensures
        ({
            let prev_r = contraction_exact_real(inp, lhs_buf, rhs_buf, batch, row, col, k_base);
            let next_r = contraction_exact_real(inp, lhs_buf, rhs_buf, batch, row, col, k_base + n);
            &&& next_r == prev_r + (dot.decoded(n).x - Storage::F32.decode(dot.c as int))
            &&& quantity::sum_cuts(n, prod_fn) == Cut::point(next_r - prev_r)
            &&& Cut::point(prev_r).add(quantity::sum_cuts(n, prod_fn)) == Cut::point(next_r)
            &&& (forall|f: spec_fn(int) -> Cut|
                (forall|j: int| 0 <= j < n ==> #[trigger] f(j) == prod_fn(j))
                    ==> #[trigger] quantity::sum_cuts(n, f) == Cut::point(next_r - prev_r))
        }),
{
    let prev_r = contraction_exact_real(inp, lhs_buf, rhs_buf, batch, row, col, k_base);
    lemma_contraction_exact_slice_diff(inp, lhs_buf, rhs_buf, batch, row, col, k_base, dot, n);
    assert forall|k: int|
        #![trigger prod_fn(k)]
        #![trigger dot.a[k]]
        #![trigger dot.b[k]]
        0 <= k < n implies Storage::Bf16.finite(dot.a[k] as int) && Storage::Bf16.finite(
        dot.b[k] as int,
    ) && prod_fn(k) == Cut::point(Storage::Bf16.decode(dot.a[k] as int)).mul(
        Cut::point(Storage::Bf16.decode(dot.b[k] as int)),
    ) by {
        let _ = dot.a[k];
    }
    let _ = lemma_tc_ktile_slice_sum(dot, n, prev_r, prod_fn);
    assert forall|f: spec_fn(int) -> Cut|
        (forall|j: int|
            0 <= j < n ==> #[trigger] f(j) == prod_fn(j)) implies #[trigger] quantity::sum_cuts(
        n,
        f,
    ) == quantity::sum_cuts(n, prod_fn) by {
        lemma_mma_sum_cuts_ext(n, f, prod_fn);
    }
}

/// Per-`k` BF16 finiteness and magnitude bound for a single 16-element MMA slice.
pub open spec fn mma_k_slice_bounds_ok(
    inp: &InputState,
    rl: RingLayout,
    ctx0: ThreadContext,
    st: MmaStepSite,
    k_prev: nat,
    k_steps: u32,
    row: int,
    col: int,
    bound_lhs: CoreDy,
    bound_rhs: CoreDy,
    k: int,
) -> bool {
    let r_loc = 16 * (st.mp as int) + row;
    let c_loc = 8 * (st.np as int) + col;
    let g_row = rl.m_axis.eval(ctx0) * (rl.tile_m as int) + r_loc;
    let g_col = rl.n_axis.eval(ctx0) * (rl.tile_n as int) + c_loc;
    let batch = cta_batch_prefix(rl, ctx0);
    let k_base = 16 * (k_prev * (k_steps as nat) + (st.ks as nat));
    let ab = old_bits(inp, rl.lhs_buf as int, batch.push(g_row).push((k_base + k as nat) as int));
    let bb = old_bits(inp, rl.rhs_buf as int, batch.push(g_col).push((k_base + k as nat) as int));
    &&& Storage::Bf16.finite(ab) && abs(Storage::Bf16.decode(ab)) <= real_dy(bound_lhs)
    &&& Storage::Bf16.finite(bb) && abs(Storage::Bf16.decode(bb)) <= real_dy(bound_rhs)
}

/// Pure integer coordinate match between `fragments::{a_slot, b_slot}` and `mma_load_elem`.
proof fn lemma_mma_slot_elem_match(
    n_panels: u32,
    k_steps: u32,
    a_ld: MmaLoadSite,
    b_ld: MmaLoadSite,
    st: MmaStepSite,
    row: int,
    col: int,
    k: int,
)
    requires
        n_panels == 1 || n_panels == 2 || n_panels == 4,
        k_steps == 1 || k_steps == 2 || k_steps == 4,
        0 <= row < 16 && 0 <= col < 8 && 0 <= k < 16,
        (st.np as nat) < n_panels as nat,
        (st.ks as nat) < k_steps as nat,
        a_ld.is_a && a_ld.panel == st.mp && a_ld.ks == st.ks,
        !b_ld.is_a && b_ld.ks == st.ks && (if n_panels == 1 {
            b_ld.panel == 0 && st.b_half == 0
        } else {
            b_ld.panel == st.np / 2 && st.b_half == st.np % 2
        }),
    ensures
        ({
            let (la, ia, ha) = fragments::a_slot(row, k);
            let (lb, ib, hb) = fragments::b_slot(k, col);
            let b_idx = if st.b_half == 0 {
                2 * ib
            } else {
                2 * ib + 1
            };
            &&& 0 <= la < 32 && 0 <= ia < 4 && 0 <= ha < 2
            &&& 0 <= lb < 32 && 0 <= ib < 2 && 0 <= hb < 2
            &&& 0 <= b_idx < 4 && b_idx % 2 == st.b_half as int
            &&& mma_load_elem(n_panels, a_ld, la, ia, ha) == (
                16 * (st.mp as int) + row,
                16 * (st.ks as int) + k,
            )
            &&& mma_load_elem(n_panels, b_ld, lb, b_idx, hb) == (
                8 * (st.np as int) + col,
                16 * (st.ks as int) + k,
            )
        }),
{
    reveal(mma_load_elem);
    frag_laws::lemma_fragment_coverage(row, col, k);
}

/// Single `k in 0..16` fragment-slot alignment and packed-BF16 extraction lemma.
proof fn lemma_mma_sync_cell_k(mc: MmaSyncCellCtx, row: int, col: int, k: int)
    requires
        mc.rl.tile_k == 16 * mc.k_steps,
        mc.n_panels == 1 || mc.n_panels == 2 || mc.n_panels == 4,
        mc.k_steps == 1 || mc.k_steps == 2 || mc.k_steps == 4,
        0 <= row < 16 && 0 <= col < 8 && 0 <= k < 16,
        (mc.st.np as nat) < mc.n_panels as nat,
        (mc.st.ks as nat) < mc.k_steps as nat,
        mc.w_pre.len() == 32 && mc.w_packed.len() == 32,
        mc.a_ld.is_a && mc.a_ld.panel == mc.st.mp && mc.a_ld.ks == mc.st.ks,
        !mc.b_ld.is_a && mc.b_ld.ks == mc.st.ks && (if mc.n_panels == 1 {
            mc.b_ld.panel == 0 && mc.st.b_half == 0
        } else {
            mc.b_ld.panel == mc.st.np / 2 && mc.st.b_half == mc.st.np % 2
        }),
        match mc.inst {
            KernelInst::MmaSyncBf16M16N8K16 { d_f4, a_r4, b_r2, c_f4 } => {
                let exp_b = if mc.st.b_half == 0 {
                    [mc.b_ld.dst_r4[0], mc.b_ld.dst_r4[2]]
                } else {
                    [mc.b_ld.dst_r4[1], mc.b_ld.dst_r4[3]]
                };
                c_f4@ == d_f4@ && a_r4@ == mc.a_ld.dst_r4@ && b_r2@ == exp_b@
            },
            _ => false,
        },
        forall|lane: int, j: int|
            #![trigger mc.w_pre[lane], mc.a_ld.dst_r4[j]]
            0 <= lane < 32 && 0 <= j < 4 ==> {
                let rid = mc.a_ld.dst_r4[j].id;
                let (l0, k0) = mma_load_elem(mc.n_panels, mc.a_ld, lane, j, 0);
                let (l1, k1) = mma_load_elem(mc.n_panels, mc.a_ld, lane, j, 1);
                let b0 = old_bits(
                    &mc.inp,
                    mc.rl.lhs_buf as int,
                    lhs_global_pos(mc.ctx0, mc.rl, mc.k_prev, l0, k0),
                );
                let b1 = old_bits(
                    &mc.inp,
                    mc.rl.lhs_buf as int,
                    lhs_global_pos(mc.ctx0, mc.rl, mc.k_prev, l1, k1),
                );
                &&& 0 <= b0 < 65536 && 0 <= b1 < 65536
                &&& (rid as int) < mc.w_pre[lane].r.len()
                &&& mc.w_pre[lane].r[rid as int] == Some(b0 + 65536 * b1)
                &&& mc.w_packed[lane].get((rid, 0int)) == Some(Cut::point(Storage::Bf16.decode(b0)))
                &&& mc.w_packed[lane].get((rid, 1int)) == Some(Cut::point(Storage::Bf16.decode(b1)))
            },
        forall|lane: int, idx: int|
            #![trigger mc.w_pre[lane], mc.b_ld.dst_r4[idx]]
            0 <= lane < 32 && 0 <= idx < 4 && idx % 2 == mc.st.b_half as int ==> {
                let rid = mc.b_ld.dst_r4[idx].id;
                let (l0, k0) = mma_load_elem(mc.n_panels, mc.b_ld, lane, idx, 0);
                let (l1, k1) = mma_load_elem(mc.n_panels, mc.b_ld, lane, idx, 1);
                let b0 = old_bits(
                    &mc.inp,
                    mc.rl.rhs_buf as int,
                    rhs_global_pos(mc.ctx0, mc.rl, mc.k_prev, l0, k0),
                );
                let b1 = old_bits(
                    &mc.inp,
                    mc.rl.rhs_buf as int,
                    rhs_global_pos(mc.ctx0, mc.rl, mc.k_prev, l1, k1),
                );
                &&& 0 <= b0 < 65536 && 0 <= b1 < 65536
                &&& (rid as int) < mc.w_pre[lane].r.len()
                &&& mc.w_pre[lane].r[rid as int] == Some(b0 + 65536 * b1)
                &&& mc.w_packed[lane].get((rid, 0int)) == Some(Cut::point(Storage::Bf16.decode(b0)))
                &&& mc.w_packed[lane].get((rid, 1int)) == Some(Cut::point(Storage::Bf16.decode(b1)))
            },
    ensures
        ({
            let r = warp::r_bank(mc.w_pre);
            let f = warp::f_bank(mc.w_pre);
            let dot = fragments::mma_dot(mc.inst, r, f, row, col);
            let r_loc = 16 * (mc.st.mp as int) + row;
            let c_loc = 8 * (mc.st.np as int) + col;
            let g_row = mc.rl.m_axis.eval(mc.ctx0) * (mc.rl.tile_m as int) + r_loc;
            let g_col = mc.rl.n_axis.eval(mc.ctx0) * (mc.rl.tile_n as int) + c_loc;
            let batch = cta_batch_prefix(mc.rl, mc.ctx0);
            let k_base = 16 * (mc.k_prev * (mc.k_steps as nat) + (mc.st.ks as nat));
            let a_bits = old_bits(
                &mc.inp,
                mc.rl.lhs_buf as int,
                batch.push(g_row).push((k_base + k as nat) as int),
            );
            let b_bits = old_bits(
                &mc.inp,
                mc.rl.rhs_buf as int,
                batch.push(g_col).push((k_base + k as nat) as int),
            );
            &&& dot.a[k] as int == a_bits
            &&& dot.b[k] as int == b_bits
            &&& warp_mma::ideal_product(mc.inst, mc.w_packed, row, col, k) == Cut::point(
                Storage::Bf16.decode(a_bits),
            ).mul(Cut::point(Storage::Bf16.decode(b_bits)))
        }),
{
    hide(Storage::decode);
    hide(Cut::point);
    hide(old_bits);
    let inp = &mc.inp;
    let ctx0 = mc.ctx0;
    let rl = mc.rl;
    let n_panels = mc.n_panels;
    let k_steps = mc.k_steps;
    let inst = mc.inst;
    let a_ld = mc.a_ld;
    let b_ld = mc.b_ld;
    let st = mc.st;
    let w_pre = mc.w_pre;
    let k_prev = mc.k_prev;
    let r_loc = 16 * (st.mp as int) + row;
    let c_loc = 8 * (st.np as int) + col;
    let g_row = rl.m_axis.eval(ctx0) * (rl.tile_m as int) + r_loc;
    let g_col = rl.n_axis.eval(ctx0) * (rl.tile_n as int) + c_loc;
    let batch = cta_batch_prefix(rl, ctx0);
    let step_idx = k_prev * (k_steps as nat) + (st.ks as nat);
    let k_base = 16 * step_idx;
    assert(k_base as int == (k_prev as int) * (rl.tile_k as int) + 16 * (st.ks as int))
        by (nonlinear_arith)
        requires
            rl.tile_k == 16 * k_steps,
            step_idx == k_prev * (k_steps as nat) + (st.ks as nat),
            k_base == 16 * step_idx,
    ;
    lemma_mma_slot_elem_match(n_panels, k_steps, a_ld, b_ld, st, row, col, k);
    let (la, ia, ha) = fragments::a_slot(row, k);
    let (lb, ib, hb) = fragments::b_slot(k, col);
    let b_idx = if st.b_half == 0 {
        2 * ib
    } else {
        2 * ib + 1
    };
    let _ = w_pre[la];
    let _ = a_ld.dst_r4[ia];
    let _ = w_pre[lb];
    let _ = b_ld.dst_r4[b_idx];
    assert(inst->MmaSyncBf16M16N8K16_a_r4[ia] == a_ld.dst_r4[ia]
        && inst->MmaSyncBf16M16N8K16_b_r2[ib] == b_ld.dst_r4[b_idx]);
    let (la0, ka0) = mma_load_elem(n_panels, a_ld, la, ia, 0);
    let (la1, ka1) = mma_load_elem(n_panels, a_ld, la, ia, 1);
    let ba0 = old_bits(inp, rl.lhs_buf as int, lhs_global_pos(ctx0, rl, k_prev, la0, ka0));
    let ba1 = old_bits(inp, rl.lhs_buf as int, lhs_global_pos(ctx0, rl, k_prev, la1, ka1));
    frag_laws::lemma_packed_pair((ba0 + 65536 * ba1) as u32, ba0 as u16, ba1 as u16);
    let (lb0, kb0) = mma_load_elem(n_panels, b_ld, lb, b_idx, 0);
    let (lb1, kb1) = mma_load_elem(n_panels, b_ld, lb, b_idx, 1);
    let bb0 = old_bits(inp, rl.rhs_buf as int, rhs_global_pos(ctx0, rl, k_prev, lb0, kb0));
    let bb1 = old_bits(inp, rl.rhs_buf as int, rhs_global_pos(ctx0, rl, k_prev, lb1, kb1));
    frag_laws::lemma_packed_pair((bb0 + 65536 * bb1) as u32, bb0 as u16, bb1 as u16);
    assert(lhs_global_pos(ctx0, rl, k_prev, r_loc, 16 * (st.ks as int) + k) =~= batch.push(
        g_row,
    ).push((k_base + k as nat) as int));
    assert(rhs_global_pos(ctx0, rl, k_prev, c_loc, 16 * (st.ks as int) + k) =~= batch.push(
        g_col,
    ).push((k_base + k as nat) as int));
    assert(if ha == 0 {
        ba0
    } else {
        ba1
    } == old_bits(inp, rl.lhs_buf as int, batch.push(g_row).push((k_base + k as nat) as int)));
    assert(if hb == 0 {
        bb0
    } else {
        bb1
    } == old_bits(inp, rl.rhs_buf as int, batch.push(g_col).push((k_base + k as nat) as int)));
    let r = warp::r_bank(w_pre);
    assert(r[la][a_ld.dst_r4[ia].id as int] == Some((ba0 + 65536 * ba1) as u32));
    assert(r[lb][b_ld.dst_r4[b_idx].id as int] == Some((bb0 + 65536 * bb1) as u32));
}

/// Isolated per-cell numerical and ideal soundness for one `(row, col)` cell of `MmaSyncBf16M16N8K16`,
/// delegated directly to `crate::tiled::tc_step::lemma_tc_ktile_accum_step`.
pub proof fn lemma_mma_sync_cell_ok(
    mc: MmaSyncCellCtx,
    ac: TcKTileAccCtx,
    prev_word: int,
    req_word: u32,
    row: int,
    col: int,
) -> (d_word: u32)
    requires
        ac.sound(),
        mc.rl.tile_k == 16 * mc.k_steps,
        mc.n_panels == 1 || mc.n_panels == 2 || mc.n_panels == 4,
        mc.k_steps == 1 || mc.k_steps == 2 || mc.k_steps == 4,
        0 <= row < 16 && 0 <= col < 8,
        (mc.st.np as nat) < mc.n_panels as nat,
        (mc.st.ks as nat) < mc.k_steps as nat,
        mc.k_prev * (mc.k_steps as nat) + (mc.st.ks as nat) < ac.err.steps_max as nat,
        mc.w_pre.len() == 32 && mc.w_iv_pre.len() == 32 && mc.w_packed.len() == 32,
        mc.a_ld.is_a && mc.a_ld.panel == mc.st.mp && mc.a_ld.ks == mc.st.ks,
        !mc.b_ld.is_a && mc.b_ld.ks == mc.st.ks && (if mc.n_panels == 1 {
            mc.b_ld.panel == 0 && mc.st.b_half == 0
        } else {
            mc.b_ld.panel == mc.st.np / 2 && mc.st.b_half == mc.st.np % 2
        }),
        match mc.inst {
            KernelInst::MmaSyncBf16M16N8K16 { d_f4, a_r4, b_r2, c_f4 } => {
                let exp_b = if mc.st.b_half == 0 {
                    [mc.b_ld.dst_r4[0], mc.b_ld.dst_r4[2]]
                } else {
                    [mc.b_ld.dst_r4[1], mc.b_ld.dst_r4[3]]
                };
                &&& c_f4@ == d_f4@ && a_r4@ == mc.a_ld.dst_r4@ && b_r2@ == exp_b@
                &&& {
                    let (lc, ic) = fragments::cd_slot(row, col);
                    let r_loc = 16 * (mc.st.mp as int) + row;
                    let c_loc = 8 * (mc.st.np as int) + col;
                    let g_row = mc.rl.m_axis.eval(mc.ctx0) * (mc.rl.tile_m as int) + r_loc;
                    let g_col = mc.rl.n_axis.eval(mc.ctx0) * (mc.rl.tile_n as int) + c_loc;
                    let batch = cta_batch_prefix(mc.rl, mc.ctx0);
                    let step_idx = mc.k_prev * (mc.k_steps as nat) + (mc.st.ks as nat);
                    let prev_exact = contraction_exact_real(
                        &mc.inp,
                        mc.rl.lhs_buf as int,
                        mc.rl.rhs_buf as int,
                        batch,
                        g_row,
                        g_col,
                        16 * step_idx,
                    );
                    &&& 0 <= prev_word < 4294967296 && Storage::F32.finite(prev_word)
                    &&& (c_f4[ic].id as int) < mc.w_pre[lc].f.len()
                    &&& mc.w_pre[lc].f[c_f4[ic].id as int] == Some(prev_word)
                    &&& ideal_reg(mc.w_pre[lc], mc.w_iv_pre[lc], c_f4[ic]) == Some(
                        Cut::point(prev_exact),
                    )
                    &&& abs(prev_exact) <= (step_idx as real) * real_dy(ac.err.block_mag)
                    &&& abs(Storage::F32.decode(prev_word) - prev_exact) <= (step_idx as real)
                        * real_dy(ac.err.eps_step)
                }
            },
            _ => false,
        },
        forall|lane: int, j: int|
            #![trigger mc.w_pre[lane], mc.a_ld.dst_r4[j]]
            0 <= lane < 32 && 0 <= j < 4 ==> {
                let rid = mc.a_ld.dst_r4[j].id;
                let (l0, k0) = mma_load_elem(mc.n_panels, mc.a_ld, lane, j, 0);
                let (l1, k1) = mma_load_elem(mc.n_panels, mc.a_ld, lane, j, 1);
                let b0 = old_bits(
                    &mc.inp,
                    mc.rl.lhs_buf as int,
                    lhs_global_pos(mc.ctx0, mc.rl, mc.k_prev, l0, k0),
                );
                let b1 = old_bits(
                    &mc.inp,
                    mc.rl.lhs_buf as int,
                    lhs_global_pos(mc.ctx0, mc.rl, mc.k_prev, l1, k1),
                );
                &&& 0 <= b0 < 65536 && 0 <= b1 < 65536
                &&& (rid as int) < mc.w_pre[lane].r.len()
                &&& mc.w_pre[lane].r[rid as int] == Some(b0 + 65536 * b1)
                &&& mc.w_packed[lane].get((rid, 0int)) == Some(Cut::point(Storage::Bf16.decode(b0)))
                &&& mc.w_packed[lane].get((rid, 1int)) == Some(Cut::point(Storage::Bf16.decode(b1)))
            },
        forall|lane: int, idx: int|
            #![trigger mc.w_pre[lane], mc.b_ld.dst_r4[idx]]
            0 <= lane < 32 && 0 <= idx < 4 && idx % 2 == mc.st.b_half as int ==> {
                let rid = mc.b_ld.dst_r4[idx].id;
                let (l0, k0) = mma_load_elem(mc.n_panels, mc.b_ld, lane, idx, 0);
                let (l1, k1) = mma_load_elem(mc.n_panels, mc.b_ld, lane, idx, 1);
                let b0 = old_bits(
                    &mc.inp,
                    mc.rl.rhs_buf as int,
                    rhs_global_pos(mc.ctx0, mc.rl, mc.k_prev, l0, k0),
                );
                let b1 = old_bits(
                    &mc.inp,
                    mc.rl.rhs_buf as int,
                    rhs_global_pos(mc.ctx0, mc.rl, mc.k_prev, l1, k1),
                );
                &&& 0 <= b0 < 65536 && 0 <= b1 < 65536
                &&& (rid as int) < mc.w_pre[lane].r.len()
                &&& mc.w_pre[lane].r[rid as int] == Some(b0 + 65536 * b1)
                &&& mc.w_packed[lane].get((rid, 0int)) == Some(Cut::point(Storage::Bf16.decode(b0)))
                &&& mc.w_packed[lane].get((rid, 1int)) == Some(Cut::point(Storage::Bf16.decode(b1)))
            },
        forall|k: int|
            0 <= k < 16 ==> #[trigger] mma_k_slice_bounds_ok(
                &mc.inp,
                mc.rl,
                mc.ctx0,
                mc.st,
                mc.k_prev,
                mc.k_steps,
                row,
                col,
                ac.bound_a,
                ac.bound_b,
                k,
            ),
    ensures
        ({
            let r = warp::r_bank(mc.w_pre);
            let f = warp::f_bank(mc.w_pre);
            let dot = fragments::mma_dot(mc.inst, r, f, row, col);
            let r_loc = 16 * (mc.st.mp as int) + row;
            let c_loc = 8 * (mc.st.np as int) + col;
            let g_row = mc.rl.m_axis.eval(mc.ctx0) * (mc.rl.tile_m as int) + r_loc;
            let g_col = mc.rl.n_axis.eval(mc.ctx0) * (mc.rl.tile_n as int) + c_loc;
            let batch = cta_batch_prefix(mc.rl, mc.ctx0);
            let step_idx = mc.k_prev * (mc.k_steps as nat) + (mc.st.ks as nat);
            let next_exact = contraction_exact_real(
                &mc.inp,
                mc.rl.lhs_buf as int,
                mc.rl.rhs_buf as int,
                batch,
                g_row,
                g_col,
                16 * (step_idx + 1),
            );
            let w_ws = rounds::WarpState {
                threads: mc.w_pre,
                ideals: mc.w_iv_pre,
                traces: Seq::new(32, |_: int| Seq::empty()),
            };
            &&& resolve_bf16_dot(dot, ac.arch, req_word) == Some(d_word)
            &&& Storage::F32.finite(d_word as int)
            &&& abs(next_exact) <= ((step_idx + 1) as real) * real_dy(ac.err.block_mag)
            &&& abs(Storage::F32.decode(d_word as int) - next_exact) <= ((step_idx + 1) as real)
                * real_dy(ac.err.eps_step)
            &&& warp_mma::ideal_dot(mc.inst, w_ws, mc.w_packed, row, col) == Cut::point(next_exact)
        }),
{
    let inp = &mc.inp;
    let ctx0 = mc.ctx0;
    let rl = mc.rl;
    let k_steps = mc.k_steps;
    let inst = mc.inst;
    let st = mc.st;
    let w_pre = mc.w_pre;
    let w_packed = mc.w_packed;
    let k_prev = mc.k_prev;
    let r = warp::r_bank(w_pre);
    let f = warp::f_bank(w_pre);
    let dot = fragments::mma_dot(inst, r, f, row, col);
    let r_loc = 16 * (st.mp as int) + row;
    let c_loc = 8 * (st.np as int) + col;
    let g_row = rl.m_axis.eval(ctx0) * (rl.tile_m as int) + r_loc;
    let g_col = rl.n_axis.eval(ctx0) * (rl.tile_n as int) + c_loc;
    let batch = cta_batch_prefix(rl, ctx0);
    let step_idx = k_prev * (k_steps as nat) + (st.ks as nat);
    let k_base = 16 * step_idx;
    frag_laws::lemma_fragment_coverage(row, col, 0);
    assert(dot.c as int == prev_word);
    let prod_fn = |k: int| warp_mma::ideal_product(inst, w_packed, row, col, k);
    assert forall|k: int|
        #![trigger prod_fn(k)]
        #![trigger dot.a[k]]
        #![trigger dot.b[k]]
        0 <= k < 16 implies {
        let a_bits = old_bits(
            inp,
            rl.lhs_buf as int,
            batch.push(g_row).push((k_base + k as nat) as int),
        );
        let b_bits = old_bits(
            inp,
            rl.rhs_buf as int,
            batch.push(g_col).push((k_base + k as nat) as int),
        );
        &&& dot.a[k] as int == a_bits
        &&& dot.b[k] as int == b_bits
        &&& Storage::Bf16.finite(dot.a[k] as int)
        &&& abs(Storage::Bf16.decode(dot.a[k] as int)) <= real_dy(ac.bound_a)
        &&& Storage::Bf16.finite(dot.b[k] as int)
        &&& abs(Storage::Bf16.decode(dot.b[k] as int)) <= real_dy(ac.bound_b)
        &&& prod_fn(k) == Cut::point(Storage::Bf16.decode(a_bits)).mul(
            Cut::point(Storage::Bf16.decode(b_bits)),
        )
    } by {
        assert(mma_k_slice_bounds_ok(
            inp,
            rl,
            ctx0,
            st,
            k_prev,
            k_steps,
            row,
            col,
            ac.bound_a,
            ac.bound_b,
            k,
        ));
        lemma_mma_sync_cell_k(mc, row, col, k);
    }
    lemma_dot_exact_and_cut(
        inp,
        rl.lhs_buf as int,
        rl.rhs_buf as int,
        batch,
        g_row,
        g_col,
        k_base,
        dot,
        16,
        prod_fn,
    );
    let prev_exact = contraction_exact_real(
        inp,
        rl.lhs_buf as int,
        rl.rhs_buf as int,
        batch,
        g_row,
        g_col,
        k_base,
    );
    let next_exact = contraction_exact_real(
        inp,
        rl.lhs_buf as int,
        rl.rhs_buf as int,
        batch,
        g_row,
        g_col,
        k_base + 16,
    );
    assert(quantity::sum_cuts(16, |k: int| warp_mma::ideal_product(inst, w_packed, row, col, k))
        == Cut::point(next_exact - prev_exact));
    assert(16 * (step_idx + 1) == k_base + 16);
    let (d_word, _) = lemma_tc_ktile_accum_step(ac, dot, step_idx, prev_exact, prod_fn, req_word);
    d_word
}

} // verus!
