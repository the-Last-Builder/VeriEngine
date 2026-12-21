//! Inverse lane, register and half positions for a non-transposed store.
use super::cta_ctx::*;
use super::cta_epi_inv::*;
use super::cta_inv::*;
use verikernel_model::fragments::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::warp::matrix as warp_mat;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

pub proof fn lemma_epi_lane(ctx: TcCtaCtx, gw: int, ord: int, r: int, c: int)
    requires
        0 <= r < 64,
        0 <= c < 64,
        r / 16 == gw % 4,
        c / 16 == ord % 4,
    ensures
        ({
            let lane = 4 * (r % 8) + (c % 8) / 2;
            let i = (r % 16) / 8 + 2 * ((c % 16) / 8);
            let h = c % 2;
            let t = 32 * gw + lane;
            let oi = 8 * ord + 2 * i + h;
            let p = 8 * i + lane / 4;
            &&& 0 <= lane < 32 && 0 <= i < 4 && 0 <= h < 2 && 0 <= p < 32
            &&& 16 * (gw % 4) + p % 16 == r && 16 * (ord % 4) + 8 * (p / 16) + c % 8 == c
            &&& warp_mat::matrix_coord(false, lane, i, h) == (p, c % 8)
            &&& tc_o_row(ctx, t, oi) == ctx.q_cta_row0() + 64 * (gw / 4) + r
            &&& tc_o_col(ctx, t, oi) == 64 * (ord / 4) + c
            &&& tc_o_row(ctx, t, oi) == tc_o_row(ctx, t, 8 * ord + 2 * i)
        }),
{
    hide(TcCtaCtx::q_cta_row0);
    let lane = 4 * (r % 8) + (c % 8) / 2;
    let i = (r % 16) / 8 + 2 * ((c % 16) / 8);
    let h = c % 2;
    let t = 32 * gw + lane;
    let oi = 8 * ord + 2 * i + h;
    let p = 8 * i + lane / 4;
    lemma_fundamental_div_mod_converse(lane, 4, r % 8, (c % 8) / 2);
    assert(r % 16 == 8 * ((r % 16) / 8) + r % 8);
    assert(c % 16 == 8 * ((c % 16) / 8) + c % 8);
    assert(lane / 4 == r % 8 && 2 * (lane % 4) + h == c % 8);
    lemma_fundamental_div_mod_converse(p, 16, (c % 16) / 8, r % 16);
    lemma_fundamental_div_mod_converse(t, 32, gw, lane);
    lemma_fundamental_div_mod_converse(t, 128, gw / 4, 32 * (gw % 4) + lane);
    assert(ctx.t_wg(t) == gw / 4 && ctx.t_warp(t) == gw % 4 && ctx.t_lane(t) == lane);
    lemma_fundamental_div_mod_converse(oi, 4, 2 * ord + (c % 16) / 8, 2 * ((r % 16) / 8) + h);
    assert(oi % 2 == h && (8 * ord + 2 * i) % 4 == 2 * ((r % 16) / 8));
}

pub proof fn lemma_epi_lane_value(
    ctx: TcCtaCtx,
    st: CtaState,
    g: TcCtaGhost,
    t: int,
    ord: int,
    ih: (int, int),
)
    requires
        epi_pack(ctx, st, g, t, ord, ih.0),
        0 <= ih.0 < 4,
        0 <= ih.1 < 2,
    ensures
        ({
            let (i, h) = ih;
            let oi = 8 * ord + 2 * i + h;
            let v = ctx.plan.epi.v_regs[i];
            let row = tc_o_row(ctx, t, oi);
            let col = tc_o_col(ctx, t, oi);
            &&& spec_current_r(st.threads[t], v) is Ok
            &&& tc_out_bf16_ok(
                ctx,
                row,
                col,
                bf16_half(spec_current_r(st.threads[t], v)->Ok_0 as u32, h),
            )
            &&& st.packed_regs[t].get((v.id, h)) == Some(tc_out_ideal(ctx, row, col))
        }),
{
    hide(tc_out_ideal);
    hide(tc_out_bf16_ok);
    let (i, h) = ih;
    let a = 8 * ord + 2 * i;
    let lo = g.th[t].o_out_bf16[a];
    let hi = g.th[t].o_out_bf16[a + 1];
    let x = lo as int + 65536 * (hi as int);
    assert(0 <= x < 4294967296);
    assert(tc_o_row(ctx, t, a) == tc_o_row(ctx, t, a + 1));
    if h == 0 {
        assert(bf16_half(x as u32, h) == lo);
    } else {
        assert(h == 1 && bf16_half(x as u32, h) == hi);
    }
}

} // verus!
