//! Output tile bounds, alignment and injectivity for both epilogues.
use super::prefetch_inv::*;
use super::prefetch_layout::*;
use super::prefetch_plan_valid::*;
use super::prefetch_ring::*;
use crate::tiled::contraction_eval::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::*;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// The layout and the binding together fix the output buffer and its alignment.
pub(super) proof fn lemma_pf_output_layout(rc: PfRingCtx)
    requires
        pf_ring_ctx_ok(rc),
    ensures
        buffer_dtype_at(&rc.s, rc.lay.out_buf as int) == Storage::Bf16,
        buffer_shape(&rc.s, &rc.inp, rc.lay.out_buf as int) == seq![
            rc.lay.m_val as int,
            rc.lay.n_val as int,
        ],
        buffer_interval(&rc.s, &rc.l, &rc.inp, rc.ctx0, rc.lay.out_buf),
        0 <= pf_row(rc, 0) && pf_row(rc, rc.lay.tile_m as int) <= rc.lay.m_val,
        0 <= pf_col(rc, 0) && pf_col(rc, rc.lay.tile_n as int) <= rc.lay.n_val,
        if rc.lay.is_tma_epi() {
            rc.lay.num_threads == 128 && rc.lay.tile_m == 64 && (rc.lay.tile_n == 64
                || rc.lay.tile_n == 128 || rc.lay.tile_n == 256) && rc.lay.tile_n == 64
                * rc.lay.n_blks
        } else {
            rc.lay.num_threads == 32 && rc.lay.tile_m == 32 && rc.lay.tile_n == 32 && rc.lay.n_blks
                == 0
        },
{
    reveal(PrefetchLayout::valid);
    reveal(binding);
    assert(eval_dims(rc.cs.batch_dims@, &rc.inp) =~= Seq::<int>::empty());
    let l = rc.lay;
    assert(0 <= pf_row(rc, 0) && pf_row(rc, l.tile_m as int) <= l.m_val) by (nonlinear_arith)
        requires
            l.tile_m > 0,
            l.m_val % l.tile_m == 0,
            rc.ctx0.coords.cta_y < l.m_val / l.tile_m,
            pf_row(rc, 0) == (rc.ctx0.coords.cta_y as int) * l.tile_m,
            pf_row(rc, l.tile_m as int) == pf_row(rc, 0) + l.tile_m,
    ;
    assert(0 <= pf_col(rc, 0) && pf_col(rc, l.tile_n as int) <= l.n_val) by (nonlinear_arith)
        requires
            l.tile_n > 0,
            l.n_val % l.tile_n == 0,
            rc.ctx0.coords.cta_x < l.n_val / l.tile_n,
            pf_col(rc, 0) == (rc.ctx0.coords.cta_x as int) * l.tile_n,
            pf_col(rc, l.tile_n as int) == pf_col(rc, 0) + l.tile_n,
    ;
}

pub(super) open spec fn pf_row(rc: PfRingCtx, r: int) -> int {
    (rc.ctx0.coords.cta_y as int) * (rc.lay.tile_m as int) + r
}

pub(super) open spec fn pf_col(rc: PfRingCtx, c: int) -> int {
    (rc.ctx0.coords.cta_x as int) * (rc.lay.tile_n as int) + c
}

pub(super) open spec fn pf_local_addr(rc: PfRingCtx, r: int, c: int) -> int {
    pf_out_cell_addr(rc, pf_row(rc, r), pf_col(rc, c))
}

pub(super) open spec fn pf_in_tile(rc: PfRingCtx, r: int, c: int) -> bool {
    0 <= r < rc.lay.tile_m && 0 <= c < rc.lay.tile_n
}

/// Connect the flattened global address to a bounded two-byte span.
pub(super) proof fn lemma_pf_cell_address(rc: PfRingCtx, r: int, c: int)
    requires
        pf_ring_ctx_ok(rc),
        pf_in_tile(rc, r, c),
    ensures
        ({
            let a = pf_local_addr(rc, r, c);
            &&& 0 <= a && a + 2 <= 18446744073709551616 && a % 2 == 0
            &&& a == rc.ctx0.params_u64[rc.lay.out_buf] as int + 2 * (pf_row(rc, r) * (
            rc.lay.n_val as int) + pf_col(rc, c))
            &&& 0 <= pf_row(rc, r) < rc.lay.m_val && 0 <= pf_col(rc, c) < rc.lay.n_val
        }),
{
    lemma_pf_output_layout(rc);
    let row = pf_row(rc, r);
    let col = pf_col(rc, c);
    let m = rc.lay.m_val as int;
    let n = rc.lay.n_val as int;
    let sh = seq![m, n];
    let pos = seq![row, col];
    reveal_with_fuel(size, 4);
    reveal_with_fuel(offset, 4);
    assert(sh.skip(1) =~= seq![n]);
    assert(pos.skip(1) =~= seq![col]);
    let s1 = sh.skip(1);
    let p1 = pos.skip(1);
    assert(s1.len() == 1 && s1[0] == n && s1.skip(1).len() == 0);
    assert(p1.len() == 1 && p1[0] == col && p1.skip(1).len() == 0);
    assert(size(s1.skip(1)) == 1 && size(s1) == n);
    assert(offset(s1.skip(1), p1.skip(1)) == 0);
    assert(offset(s1, p1) == col);
    assert(offset(sh, pos) == row * n + col);
    assert(size(sh) == m * n);
    assert(0 <= row * n + col < m * n) by (nonlinear_arith)
        requires
            0 <= row < m,
            0 <= col < n,
    ;
}

pub(super) proof fn lemma_pf_same_cell(rc: PfRingCtx, r: int, c: int, u: int, v: int)
    requires
        pf_ring_ctx_ok(rc),
        pf_in_tile(rc, r, c),
        pf_in_tile(rc, u, v),
        pf_local_addr(rc, r, c) == pf_local_addr(rc, u, v),
    ensures
        r == u && c == v,
{
    lemma_pf_cell_address(rc, r, c);
    lemma_pf_cell_address(rc, u, v);
    let n = rc.lay.n_val as int;
    let i = pf_row(rc, r) * n + pf_col(rc, c);
    lemma_fundamental_div_mod_converse(i, n, pf_row(rc, r), pf_col(rc, c));
    lemma_fundamental_div_mod_converse(i, n, pf_row(rc, u), pf_col(rc, v));
}

} // verus!
