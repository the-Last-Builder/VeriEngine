//! Pure 2D CTA-grid and tile-element owner bijections (`GlobalStore` inverse `wg::d_coord`,
//! `TmaStoreS2g` `tma_global_pos` bijection & distinctness) plus `cta_extension` chaining.
use super::super::WgCtx;
use crate::tiled::cta_family::*;
use crate::tiled::pipeline::ring_layout::*;
use verikernel_model::fragments::warpgroup as wg;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// Terminal state immediately admits a length-1 `cta_extension`.
pub proof fn lemma_cta_ext_terminal(ctx: WgCtx, st: CtaState)
    requires
        cta_terminal(ctx.lines(), st),
    ensures
        exists|ext: Seq<CtaState>| #[trigger]
            cta_extension(
                &ctx.s,
                &ctx.l,
                &ctx.inp,
                ctx.svc,
                ctx.c,
                ctx.place(),
                ctx.lines(),
                ctx.members,
                st,
                ext,
            ),
{
    let ext = seq![st];
    assert(cta_extension(
        &ctx.s,
        &ctx.l,
        &ctx.inp,
        ctx.svc,
        ctx.c,
        ctx.place(),
        ctx.lines(),
        ctx.members,
        st,
        ext,
    ));
}

/// Prepending one `cta_step` to a `cta_extension` yields a `cta_extension`.
pub proof fn lemma_cta_ext_prepend(ctx: WgCtx, st: CtaState, st2: CtaState)
    requires
        cta_step(
            &ctx.s,
            &ctx.l,
            &ctx.inp,
            ctx.svc,
            ctx.c,
            ctx.place(),
            ctx.lines(),
            ctx.members,
            st,
            st2,
        ),
        exists|ext2: Seq<CtaState>| #[trigger]
            cta_extension(
                &ctx.s,
                &ctx.l,
                &ctx.inp,
                ctx.svc,
                ctx.c,
                ctx.place(),
                ctx.lines(),
                ctx.members,
                st2,
                ext2,
            ),
    ensures
        exists|ext: Seq<CtaState>| #[trigger]
            cta_extension(
                &ctx.s,
                &ctx.l,
                &ctx.inp,
                ctx.svc,
                ctx.c,
                ctx.place(),
                ctx.lines(),
                ctx.members,
                st,
                ext,
            ),
{
    let ext2 = choose|ext2: Seq<CtaState>| #[trigger]
        cta_extension(
            &ctx.s,
            &ctx.l,
            &ctx.inp,
            ctx.svc,
            ctx.c,
            ctx.place(),
            ctx.lines(),
            ctx.members,
            st2,
            ext2,
        );
    let ext = seq![st] + ext2;
    assert forall|k: int| 0 <= k && k + 1 < ext.len() implies cta_step(
        &ctx.s,
        &ctx.l,
        &ctx.inp,
        ctx.svc,
        ctx.c,
        ctx.place(),
        ctx.lines(),
        ctx.members,
        #[trigger] ext[k],
        ext[k + 1],
    ) by {
        if k == 0 {
            assert(ext[0] == st && ext[1] == ext2[0] && ext2[0] == st2);
        } else {
            assert(ext[k] == ext2[k - 1] && ext[k + 1] == ext2[k]);
        }
    }
    assert(cta_extension(
        &ctx.s,
        &ctx.l,
        &ctx.inp,
        ctx.svc,
        ctx.c,
        ctx.place(),
        ctx.lines(),
        ctx.members,
        st,
        ext,
    ));
}

/// Inverse of `(64 * cwg + wg::d_coord(lt, ai).0, wg::d_coord(lt, ai).1)` for `GlobalStore`.
pub open spec fn wg_global_d_owner(local_row: int, local_col: int) -> (int, int, int) {
    let cwg = local_row / 64;
    let wg_row = local_row % 64;
    let warp = wg_row / 16;
    let r16 = wg_row % 16;
    let r8 = r16 / 8;
    let quad = r16 % 8;
    let lane = 4 * quad + (local_col % 8) / 2;
    let lt = 32 * warp + lane;
    let ai = 4 * (local_col / 8) + 2 * r8 + (local_col % 2);
    (cwg, lt, ai)
}

/// Exact bijection proving `wg_global_d_owner` inverts `(64*cwg + d_coord(lt, ai).0, d_coord(lt, ai).1)`.
pub proof fn lemma_wg_global_owner_bijection(
    cons_wgs: int,
    tile_n: int,
    local_row: int,
    local_col: int,
)
    requires
        1 <= cons_wgs <= 16 && (tile_n == 32 || tile_n == 64),
        0 <= local_row < 64 * cons_wgs && 0 <= local_col < tile_n,
    ensures
        ({
            let (cwg, lt, ai) = wg_global_d_owner(local_row, local_col);
            let (r, c) = wg::d_coord(lt, ai);
            &&& 0 <= cwg < cons_wgs && 0 <= lt < 128 && 0 <= ai < tile_n / 2
            &&& 64 * cwg + r == local_row && c == local_col
        }),
{
    let cwg = local_row / 64;
    let wg_row = local_row % 64;
    let warp = wg_row / 16;
    let r16 = wg_row % 16;
    let r8 = r16 / 8;
    let quad = r16 % 8;
    let col_blk = local_col / 8;
    let col_m8 = local_col % 8;
    let pair = col_m8 / 2;
    let bit = col_m8 % 2;
    let lane = 4 * quad + pair;
    let lt = 32 * warp + lane;
    let ai = 4 * col_blk + 2 * r8 + bit;
    lemma_fundamental_div_mod(local_row, 64);
    lemma_fundamental_div_mod(wg_row, 16);
    lemma_fundamental_div_mod(r16, 8);
    lemma_fundamental_div_mod(local_col, 8);
    lemma_fundamental_div_mod(col_m8, 2);
    assert(bit == local_col % 2);
    assert(0 <= cwg < cons_wgs && 0 <= warp < 4 && 0 <= r8 < 2 && 0 <= quad < 8);
    assert(0 <= col_blk < tile_n / 8 && 0 <= pair < 4 && 0 <= bit < 2);
    assert(0 <= lane < 32 && 0 <= lt < 128 && 0 <= ai < tile_n / 2);
    lemma_fundamental_div_mod_converse(lt, 32, warp, lane);
    lemma_fundamental_div_mod_converse(lane, 4, quad, pair);
    lemma_fundamental_div_mod_converse(ai, 4, col_blk, 2 * r8 + bit);
    lemma_fundamental_div_mod_converse(2 * r8 + bit, 2, r8, bit);
    assert(ai % 2 == bit);
}

/// Pure 2D TMA S2G coordinate expansion: `tma_global_pos` on `[tile_n, tile_m]` with
/// strides `[1, 1]` and coords `[n_base, m_base]` equals `seq![m_base + k / tile_n, n_base + k % tile_n]`.
pub proof fn lemma_wg_tma_s2g_pos(tile_m: u32, tile_n: u32, m_base: int, n_base: int, k: int)
    requires
        tile_m > 0 && tile_n > 0,
        0 <= k < (tile_m as int) * (tile_n as int),
    ensures
        ({
            let bd = seq![tile_n, tile_m];
            let es = seq![1u32, 1u32];
            let co = seq![n_base, m_base];
            &&& tma_box_elements(bd, es) == (tile_m as nat) * (tile_n as nat)
            &&& tma_global_pos(bd, es, co, k) =~= seq![
                m_base + k / (tile_n as int),
                n_base + k % (tile_n as int),
            ]
        }),
{
    lemma_tma_box_2d_3d(false, tile_m, tile_n, 0, 0, 0, 0, 0);
    let bd = seq![tile_n, tile_m];
    let es = seq![1u32, 1u32];
    let co = seq![n_base, m_base];
    let sh = tma_tile_shape(bd, es);
    lemma_div_basics_2(tile_m as int);
    lemma_div_basics_2(tile_n as int);
    assert(sh =~= seq![tile_m as int, tile_n as int]);
    reveal_with_fuel(size, 3);
    let s1 = sh.skip(1);
    let s2 = sh.skip(2);
    assert(s1 =~= seq![tile_n as int] && s2 =~= Seq::<int>::empty());
    assert(s1.skip(1) =~= Seq::<int>::empty());
    assert(size(s2) == 1nat && size(s1) == tile_n as nat);
    lemma_fundamental_div_mod(k, tile_n as int);
    assert(0 <= k / (tile_n as int) < tile_m as int) by (nonlinear_arith)
        requires
            0 <= k < (tile_m as int) * (tile_n as int),
            k == (tile_n as int) * (k / (tile_n as int)) + (k % (tile_n as int)),
            0 <= k % (tile_n as int) < tile_n as int,
    ;
    let rel = coord(sh, k);
    assert(rel.len() == 2 && rel[0] == (k / (tile_n as int)) % (tile_m as int) && rel[1] == (k / 1)
        % (tile_n as int));
    lemma_small_mod((k / (tile_n as int)) as nat, tile_m as nat);
    assert(rel[0] == k / (tile_n as int) && rel[1] == k % (tile_n as int));
    let pos = tma_global_pos(bd, es, co, k);
    assert(pos.len() == 2);
    assert(pos[0] == co[1] + rel[0] * 1 && pos[1] == co[0] + rel[1] * 1);
}

/// Extract `binding` from `WgCtx::wf()` without leaking other `wf()` predicates into SMT.
proof fn lemma_wg_ctx_binding(ctx: WgCtx)
    requires
        ctx.wf(),
    ensures
        binding(&ctx.s, &ctx.l, &ctx.inp, ctx.base, ctx.mem),
{
    reveal(WgCtx::wf);
}

/// Pairwise address distinctness for one concrete pair `0 <= k1 < k2 < tile_m * tile_n`.
proof fn lemma_wg_tma_s2g_pair_ne(
    ctx: WgCtx,
    tile_m: u32,
    tile_n: u32,
    out_buf: u32,
    bases: (int, int),
    ks: (int, int),
)
    requires
        binding(&ctx.s, &ctx.l, &ctx.inp, ctx.base, ctx.mem),
        tile_m > 0 && tile_n > 0,
        (out_buf as int) < ctx.s.domain.buffers@.len(),
        ctx.members.len() > 128 && ctx.members[128].params_u64 == ctx.base.params_u64,
        0 <= ks.0 < ks.1 < (tile_m as int) * (tile_n as int),
        ({
            let sh = buffer_shape(&ctx.s, &ctx.inp, out_buf as int);
            sh.len() == 2 && 0 <= bases.0 && bases.0 + (tile_m as int) <= sh[0] && 0 <= bases.1
                && bases.1 + (tile_n as int) <= sh[1]
        }),
    ensures
        ({
            let bd = seq![tile_n, tile_m];
            let es = seq![1u32, 1u32];
            let co = seq![bases.1, bases.0];
            cell_address(
                &ctx.s,
                &ctx.inp,
                ctx.members[128],
                out_buf,
                tma_global_pos(bd, es, co, ks.0),
            ) != cell_address(
                &ctx.s,
                &ctx.inp,
                ctx.members[128],
                out_buf,
                tma_global_pos(bd, es, co, ks.1),
            )
        }),
{
    let (m_base, n_base) = bases;
    let (k1, k2) = ks;
    let bd = seq![tile_n, tile_m];
    let es = seq![1u32, 1u32];
    let co = seq![n_base, m_base];
    let sh = buffer_shape(&ctx.s, &ctx.inp, out_buf as int);
    lemma_wg_tma_s2g_pos(tile_m, tile_n, m_base, n_base, k1);
    lemma_wg_tma_s2g_pos(tile_m, tile_n, m_base, n_base, k2);
    let p1 = tma_global_pos(bd, es, co, k1);
    let p2 = tma_global_pos(bd, es, co, k2);
    lemma_fundamental_div_mod(k1, tile_n as int);
    lemma_fundamental_div_mod(k2, tile_n as int);
    assert(p1 != p2) by {
        if p1 == p2 {
            assert(p1[0] == p2[0] && p1[1] == p2[1]);
            assert(k1 == k2);
        }
    }
    assert(0 <= k1 / (tile_n as int) < tile_m as int && 0 <= k2 / (tile_n as int) < tile_m as int)
        by (nonlinear_arith)
        requires
            0 <= k1 < (tile_m as int) * (tile_n as int),
            0 <= k2 < (tile_m as int) * (tile_n as int),
            k1 == (tile_n as int) * (k1 / (tile_n as int)) + (k1 % (tile_n as int)),
            k2 == (tile_n as int) * (k2 / (tile_n as int)) + (k2 % (tile_n as int)),
            0 <= k1 % (tile_n as int) < tile_n as int,
            0 <= k2 % (tile_n as int) < tile_n as int,
    ;
    assert(inside(sh, p1) && inside(sh, p2));
    lemma_binding_cells_disjoint(
        &ctx.s,
        &ctx.l,
        &ctx.inp,
        ctx.base,
        ctx.mem,
        out_buf,
        p1,
        out_buf,
        p2,
    );
    assert(cell_address(&ctx.s, &ctx.inp, ctx.members[128], out_buf, p1) == cell_address(
        &ctx.s,
        &ctx.inp,
        ctx.base,
        out_buf,
        p1,
    ));
    assert(cell_address(&ctx.s, &ctx.inp, ctx.members[128], out_buf, p2) == cell_address(
        &ctx.s,
        &ctx.inp,
        ctx.base,
        out_buf,
        p2,
    ));
    assert(verikernel_model::effects::element::width(buffer_dtype_at(&ctx.s, out_buf as int)) > 0)
        by {
        reveal(binding);
        reveal(parameters_valid);
        let _ = ctx.l.params@[out_buf as int];
        assert(verikernel_model::effects::element::supported(
            ctx.s.domain.buffers@[out_buf as int].dtype,
        ));
    }
}

/// Distinct linear indices `0 <= k1 < k2 < tile_m * tile_n` yield distinct `cell_address`es
/// for `TmaStoreS2G` (the exact precondition of `epi_tma_service::lemma_epi_tma_retire_pack`).
pub proof fn lemma_wg_tma_s2g_addrs_distinct(
    ctx: WgCtx,
    tile_m: u32,
    tile_n: u32,
    out_buf: u32,
    m_base: int,
    n_base: int,
)
    requires
        ctx.wf(),
        tile_m > 0 && tile_n > 0,
        (out_buf as int) < ctx.s.domain.buffers@.len(),
        ctx.members.len() > 128 && ctx.members[128].params_u64 == ctx.base.params_u64,
        ({
            let sh = buffer_shape(&ctx.s, &ctx.inp, out_buf as int);
            sh.len() == 2 && 0 <= m_base && m_base + (tile_m as int) <= sh[0] && 0 <= n_base
                && n_base + (tile_n as int) <= sh[1]
        }),
    ensures
        ({
            let bd = seq![tile_n, tile_m];
            let es = seq![1u32, 1u32];
            let co = seq![n_base, m_base];
            forall|k1: int, k2: int|
                0 <= k1 < k2 < (tile_m as int) * (tile_n as int) ==> cell_address(
                    &ctx.s,
                    &ctx.inp,
                    ctx.members[128],
                    out_buf,
                    #[trigger] tma_global_pos(bd, es, co, k1),
                ) != cell_address(
                    &ctx.s,
                    &ctx.inp,
                    ctx.members[128],
                    out_buf,
                    #[trigger] tma_global_pos(bd, es, co, k2),
                )
        }),
{
    lemma_wg_ctx_binding(ctx);
    let bd = seq![tile_n, tile_m];
    let es = seq![1u32, 1u32];
    let co = seq![n_base, m_base];
    assert forall|k1: int, k2: int|
        0 <= k1 < k2 < (tile_m as int) * (tile_n as int) implies cell_address(
        &ctx.s,
        &ctx.inp,
        ctx.members[128],
        out_buf,
        #[trigger] tma_global_pos(bd, es, co, k1),
    ) != cell_address(
        &ctx.s,
        &ctx.inp,
        ctx.members[128],
        out_buf,
        #[trigger] tma_global_pos(bd, es, co, k2),
    ) by {
        lemma_wg_tma_s2g_pair_ne(ctx, tile_m, tile_n, out_buf, (m_base, n_base), (k1, k2));
    }
}

/// Pure 2D CTA grid coordinate ownership for `(row, col)` in `[0..m) × [0..n)`.
pub proof fn lemma_wg_2d_cta_grid_owner(
    m: int,
    n: int,
    tile_m: int,
    tile_n: int,
    row: int,
    col: int,
)
    requires
        tile_m > 0 && tile_n > 0 && m > 0 && n > 0,
        m % tile_m == 0 && n % tile_n == 0,
        0 <= row < m && 0 <= col < n,
    ensures
        ({
            let gx = n / tile_n;
            let gy = m / tile_m;
            let cy = row / tile_m;
            let cx = col / tile_n;
            let c = cy * gx + cx;
            &&& 0 <= cx < gx && 0 <= cy < gy && 0 <= c < gx * gy
            &&& c / gx == cy && c % gx == cx
            &&& cy * tile_m + (row % tile_m) == row && cx * tile_n + (col % tile_n) == col
            &&& 0 <= row % tile_m < tile_m && 0 <= col % tile_n < tile_n
        }),
{
    let gx = n / tile_n;
    let gy = m / tile_m;
    let cy = row / tile_m;
    let cx = col / tile_n;
    lemma_fundamental_div_mod(m, tile_m);
    lemma_fundamental_div_mod(n, tile_n);
    lemma_fundamental_div_mod(row, tile_m);
    lemma_fundamental_div_mod(col, tile_n);
    assert(0 <= cy < gy && 0 <= cx < gx) by (nonlinear_arith)
        requires
            0 <= row < m && m == tile_m * gy && row == tile_m * cy + (row % tile_m),
            0 <= row % tile_m < tile_m && tile_m > 0,
            0 <= col < n && n == tile_n * gx && col == tile_n * cx + (col % tile_n),
            0 <= col % tile_n < tile_n && tile_n > 0,
    ;
    let c = cy * gx + cx;
    assert(0 <= c < gx * gy) by (nonlinear_arith)
        requires
            0 <= cx < gx && 0 <= cy < gy && c == cy * gx + cx,
    ;
    lemma_fundamental_div_mod_converse(c, gx, cy, cx);
}

} // verus!
