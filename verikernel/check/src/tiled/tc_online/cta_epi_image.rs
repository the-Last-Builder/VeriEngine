//! Tensor-map shape, tile indices and the staged output image.
use super::cta_ctx::*;
use super::cta_epi_geom::*;
use super::cta_epi_inv::*;
use super::cta_epi_plan::*;
use super::cta_epi_smem::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_prologue_aux::*;
use super::cta_terminal_geom::*;
use super::cta_tma_tiles::*;
use super::plan_extract::*;
use super::plan_types::*;
use super::spec_nd_types::*;
use crate::tiled::cta_family::*;
use verikernel_model::effects::element;
use verikernel_model::global_effects::*;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::*;
use verimath_model::analysis::Cut;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

pub open spec fn epi_tile(ctx: TcCtaCtx, w: int, d: int) -> bool {
    0 <= w < ctx.geo().n_wgs && 0 <= d < ctx.geo().d_halves
}

pub open spec fn epi_coords(ctx: TcCtaCtx, w: int, d: int) -> Seq<int> {
    seq![64 * d, ctx.q_cta_row0() + 64 * w, ctx.cta_head(), ctx.cta_batch()]
}

pub open spec fn epi_index(ctx: TcCtaCtx, w: int, d: int) -> int {
    w * (ctx.geo().d_halves as int) + d
}

pub proof fn lemma_epi_index(ctx: TcCtaCtx, w: int, d: int)
    requires
        ctx.wf(),
        epi_tile(ctx, w, d),
    ensures
        ({
            let i = epi_index(ctx, w, d);
            &&& 0 <= i < ctx.geo().n_wgs * ctx.geo().d_halves && ctx.q_tile_addr(w, d)
                == ctx.arena_base() + 8192 * i
            &&& (if ctx.geo().d_halves == 2 {
                i / 2
            } else {
                i
            }) == w
            &&& (if ctx.geo().d_halves == 2 {
                i % 2
            } else {
                0int
            }) == d
        }),
{
    lemma_prologue_geo_facts(ctx);
    lemma_q_tile_geom(ctx, w, d);
    let h = ctx.geo().d_halves as int;
    if h == 1 {
        assert(w * h == w) by (nonlinear_arith)
            requires
                h == 1,
        ;
    } else {
        assert(w * h == 2 * w) by (nonlinear_arith)
            requires
                h == 2,
        ;
    }
}

pub proof fn lemma_epi_map(ctx: TcCtaCtx)
    requires
        ctx.wf(),
    ensures
        ctx.sp().out_dtype is Bf16,
        ({
            let geo = ctx.geo();
            let m = ctx.l.tensor_maps@[geo.o_map_id as int];
            let b = ctx.sp().out_buf;
            &&& geo.o_map_id < ctx.l.tensor_maps@.len() && m.buf_id == b
            &&& (b as int) < ctx.s.domain.buffers@.len() && buffer_dtype_at(&ctx.s, b as int)
                == Storage::Bf16
            &&& element::width(buffer_dtype_at(&ctx.s, b as int)) == 2
            &&& m.swizzle == SwizzleKind::Xor128B && m.box_dims@ == seq![64u32, 64u32, 1u32, 1u32]
            &&& m.elem_strides@ == seq![1u32, 1u32, 1u32, 1u32]
            &&& tma_box_elements(m.box_dims@, m.elem_strides@) == 4096
            &&& tma_box_bytes(Storage::Bf16, m.box_dims@, m.elem_strides@) == 8192
            &&& tma_swizzle_align(m.swizzle) == 1024
            &&& tma_param_holds_map(
                &ctx.l,
                ctx.members()[0],
                geo.o_map_id,
                ctx.members()[0].params_u64[geo.o_param_id] as int,
            )
            &&& geo.heads <= 2147483647 && geo.batch <= 65535
            &&& (forall|p: Shape| !#[trigger] protected_location(&ctx.s, b as int, p))
        }),
{
    lemma_epi_dtype(ctx);
    lemma_output_shape(ctx);
    lemma_cta_regions_valid(ctx);
    lemma_prologue_geo_facts(ctx);
    reveal(TcCtaCtx::wf);
    reveal(TcOnlineSpec::valid);
    reveal(tc_plan_valid);
    reveal(TcGeo::valid);
    reveal(grid_geometry);
    let geo = ctx.geo();
    lemma_tmap_4d_facts(ctx, geo.o_param_id, geo.o_map_id, ctx.sp().out_buf, 64);
}

pub proof fn lemma_epi_position_at(ctx: TcCtaCtx, w: int, d: int, k: int)
    requires
        ctx.wf(),
        epi_tile(ctx, w, d),
        0 <= k < 4096,
    ensures
        ({
            let m = ctx.l.tensor_maps@[ctx.geo().o_map_id as int];
            let p = tc_out_pos(ctx, w, d, k);
            let b = ctx.sp().out_buf;
            let a = cell_address(&ctx.s, &ctx.inp, ctx.members()[0], b, p);
            &&& tma_global_pos(m.box_dims@, m.elem_strides@, epi_coords(ctx, w, d), k) == p
            &&& cell(&ctx.s, &ctx.inp, b, p)
            &&& 0 <= a && a + 2 <= 18446744073709551616
        }),
{
    lemma_output_shape(ctx);
    lemma_epi_map(ctx);
    lemma_cta_ctx_coords(ctx);
    lemma_prologue_geo_facts(ctx);
    lemma_epi_position(epi_coords(ctx, w, d), k);
    reveal(TcCtaCtx::wf);
    reveal(binding);
    let b = ctx.sp().out_buf;
    let sh = buffer_shape(&ctx.s, &ctx.inp, b as int);
    let p = tc_out_pos(ctx, w, d, k);
    assert(buffer_interval(&ctx.s, &ctx.l, &ctx.inp, ctx.base, b));
    assert(inside(sh, p));
    lemma_epi_offset(sh, p);
}

proof fn lemma_epi_offset(sh: Shape, p: Shape)
    requires
        inside(sh, p),
    ensures
        0 <= offset(sh, p) < size(sh) as int,
    decreases sh.len(),
{
    if sh.len() > 0 {
        let sh1 = sh.skip(1);
        let p1 = p.skip(1);
        assert(inside(sh1, p1));
        lemma_epi_offset(sh1, p1);
        assert(0 <= p[0] * (size(sh1) as int) + offset(sh1, p1) < (sh[0] as int) * (size(
            sh1,
        ) as int)) by (nonlinear_arith)
            requires
                0 <= p[0] < sh[0],
                0 <= offset(sh1, p1) < size(sh1) as int,
        ;
    }
}

pub proof fn lemma_epi_distinct(ctx: TcCtaCtx, x: (int, int, int), y: (int, int, int))
    requires
        ctx.wf(),
        epi_tile(ctx, x.0, x.1),
        epi_tile(ctx, y.0, y.1),
        0 <= x.2 < 4096,
        0 <= y.2 < 4096,
        x != y,
    ensures
        cell_address(
            &ctx.s,
            &ctx.inp,
            ctx.members()[0],
            ctx.sp().out_buf,
            tc_out_pos(ctx, x.0, x.1, x.2),
        ) != cell_address(
            &ctx.s,
            &ctx.inp,
            ctx.members()[0],
            ctx.sp().out_buf,
            tc_out_pos(ctx, y.0, y.1, y.2),
        ),
{
    lemma_epi_position_at(ctx, x.0, x.1, x.2);
    lemma_epi_position_at(ctx, y.0, y.1, y.2);
    lemma_epi_map(ctx);
    lemma_cta_ctx_coords(ctx);
    reveal(TcCtaCtx::wf);
    let b = ctx.sp().out_buf;
    let p = tc_out_pos(ctx, x.0, x.1, x.2);
    let q = tc_out_pos(ctx, y.0, y.1, y.2);
    assert(p != q) by {
        if p == q {
            assert(p[2] == q[2] && p[3] == q[3]);
            assert(x == y);
        }
    }
    lemma_binding_cells_disjoint(&ctx.s, &ctx.l, &ctx.inp, ctx.base, ctx.mem, b, p, b, q);
}

pub open spec fn epi_snapshot(ctx: TcCtaCtx, pre: CtaState, w: int, d: int, k: int) -> Seq<int> {
    let a = tc_swz_half_addr(ctx.q_tile_addr(w, d), k / 64, k % 64);
    seq![pre.smem[a], pre.smem[a + 1]]
}

pub open spec fn epi_ideal(ctx: TcCtaCtx, w: int, d: int, k: int) -> Cut {
    tc_out_ideal(ctx, ctx.q_cta_row0() + 64 * w + k / 64, 64 * d + k % 64)
}

proof fn lemma_epi_bytes2(m: Map<int, int>, a: int)
    requires
        m.dom().contains(a),
        m.dom().contains(a + 1),
    ensures
        spec_bytes_initialized(m, a, 2),
        seq![m[a], m[a + 1]] == Seq::new(2, |j: int| m[a + j]),
{
    reveal_with_fuel(spec_bytes_initialized, 3);
    assert(seq![m[a], m[a + 1]] =~= Seq::new(2, |j: int| m[a + j])) by {
        let b = seq![m[a], m[a + 1]];
        assert forall|j: int| 0 <= j < 2 implies #[trigger] b[j] == m[a + j] by {
            assert(j == 0 || j == 1);
        }
    }
}

#[verifier::rlimit(20)]
pub proof fn lemma_epi_image(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost, w: int, d: int, k: int)
    requires
        ctx.wf(),
        tc_cta_inv(ctx, pre, g),
        tc_epi_local_inv(ctx, pre, g),
        g.epi.bar1_done,
        epi_tile(ctx, w, d),
        0 <= k < 4096,
    ensures
        ({
            let base = ctx.q_tile_addr(w, d);
            let a = tma_swizzle_addr(base + 2 * k, SwizzleKind::Xor128B);
            let bytes = epi_snapshot(ctx, pre, w, d, k);
            &&& base <= a && a + 2 <= base + 8192 && spec_bytes_initialized(pre.smem, a, 2)
            &&& bytes == Seq::new(2, |j: int| pre.smem[a + j])
            &&& smem_ideal_typed(Storage::Bf16, pre.smem_ideal, a) == Some(epi_ideal(ctx, w, d, k))
            &&& 0 <= bytes[0] < 256 && 0 <= bytes[1] < 256
            &&& tc_out_bf16_ok(
                ctx,
                ctx.q_cta_row0() + 64 * w + k / 64,
                64 * d + k % 64,
                (bytes[0] + 256 * bytes[1]) as u16,
            )
        }),
{
    hide(TcCtaCtx::members);
    hide(TcCtaCtx::lines);
    hide(tma_swizzle_addr);
    hide(tc_out_ideal);
    hide(tc_out_bf16_ok);
    lemma_epi_geometry(ctx);
    lemma_epi_layout(ctx);
    lemma_q_tile_geom(ctx, w, d);
    reveal(tc_epi_local_inv);
    reveal(tc_inv_shapes);

    reveal_with_fuel(spec_bytes_initialized, 3);
    let gw = 4 * w + (k / 64) / 16;
    assert(pre.threads[32 * gw].pc > ctx.plan.pcs.epi_bar1_pc as nat);
    assert(tc_epi_st_ok(ctx, pre, g, 32 * gw));
    assert(g.epi.warps_done[gw] == 4 * ctx.geo().d_halves);
    assert(g.q_phase is ReusedForO);
    lemma_epi_cells(ctx, pre, g);
    assert(epi_cell(ctx, pre, g, (w, d, k / 64, k % 64)));
    lemma_epi_half(ctx.q_tile_addr(w, d), k / 64, k % 64);
    let a = tc_swz_half_addr(ctx.q_tile_addr(w, d), k / 64, k % 64);
    assert(pre.smem.dom().contains(a) && pre.smem.dom().contains(a + 1));
    assert(ctx.q_tile_addr(w, d) + 2 * k == ctx.q_tile_addr(w, d) + 128 * (k / 64) + 2 * (k % 64));
    lemma_epi_bytes2(pre.smem, a);
}

} // verus!
