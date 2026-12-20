//! Choose one feasible dot chain per output register.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_rescaling_lane::*;
use super::cta_rescaling_tile::*;
use super::error_p_tile_aux::*;
use super::types::*;
use vstd::prelude::*;

verus! {

pub open spec fn output_row(ctx: TcCtaCtx, x: RescalingLane, t: int, oi: int) -> TcStage1RowVecs {
    let row = tc_o_row(ctx, t, oi);
    ctx.row_vecs(row, tc_o_col(ctx, t, oi), x.row_scores[row - ctx.q_cta_row0()])
}

pub open spec fn cell_ready(
    rv: TcStage1RowVecs,
    acc: TcOnlineAccState,
    tile: TcBf16TileStep,
) -> bool {
    &&& rv.valid() && tc_online_acc_inv(rv, acc) && tile.lo == acc.k_done
    &&& rescaled_cell(rv, acc, tile)
    &&& tile_weights_ok(rv, tile)
    &&& tile_mass_ok(rv, tile)
}

pub open spec fn cell_completed(
    rv: TcStage1RowVecs,
    acc: TcOnlineAccState,
    tile: TcBf16TileStep,
    out: TcBf16TileStep,
) -> bool {
    &&& tc_bf16_tile_valid(rv, acc, out)
    &&& out == (TcBf16TileStep {
        dots: out.dots,
        num_words: out.num_words,
        choices: out.choices,
        ..tile
    })
    &&& forall|i: int| 0 <= i < out.choices.len() ==> #[trigger] out.choices[i] == 0u32
}

/// This leaves the rescaled operands, mass, and weights untouched.
pub proof fn lemma_complete_output_tiles(ctx: TcCtaCtx, x: RescalingLane, t: int) -> (tiles: Seq<
    TcBf16TileStep,
>)
    requires
        x.gt.o_tile.len() == ctx.geo().o_reg_count(),
        x.gt.o_acc.len() == ctx.geo().o_reg_count(),
        forall|oi: int|
            0 <= oi < ctx.geo().o_reg_count() ==> cell_ready(
                output_row(ctx, x, t, oi),
                x.gt.o_acc[oi],
                #[trigger] x.gt.o_tile[oi],
            ),
    ensures
        tiles.len() == ctx.geo().o_reg_count(),
        forall|oi: int|
            0 <= oi < tiles.len() ==> cell_completed(
                output_row(ctx, x, t, oi),
                x.gt.o_acc[oi],
                x.gt.o_tile[oi],
                #[trigger] tiles[oi],
            ),
{
    let n = ctx.geo().o_reg_count();
    assert forall|oi: int| #![trigger x.gt.o_tile[oi]] 0 <= oi < n implies exists|
        out: TcBf16TileStep,
    | #[trigger]
        cell_completed(output_row(ctx, x, t, oi), x.gt.o_acc[oi], x.gt.o_tile[oi], out) by {
        let rv = output_row(ctx, x, t, oi);
        let a = x.gt.o_acc[oi];
        let tile = x.gt.o_tile[oi];
        let out = lemma_complete_tile(rv, a, tile);
        assert(cell_completed(rv, a, tile, out));
    }
    Seq::new(
        n,
        |oi: int|
            choose|out: TcBf16TileStep| #[trigger]
                cell_completed(output_row(ctx, x, t, oi), x.gt.o_acc[oi], x.gt.o_tile[oi], out),
    )
}

} // verus!
