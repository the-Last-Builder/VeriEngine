//! 4D TMA tile coordinate/swizzle geometry, `binding` memory bridge, and
//! canonical `cta_step_tma_service` completion & progress helpers.
use super::cta_ctx::*;
use super::cta_ctx_math::*;
use super::cta_inv::*;
use super::cta_prologue_aux::*;
use super::plan_extract::*;
use super::plan_types::*;
use super::spec_nd_types::*;
use crate::tiled::pipeline_ring::*;
use verikernel_model::effects::element;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::*;
use verimath_check::verigraph::lemmas::*;
use verimath_model::analysis::Cut;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// `Xor128B` swizzle keeps any byte within its aligned 128-byte row and preserves `mod 16`.
pub proof fn lemma_xor128_same_row(lin: int)
    requires
        lin >= 0,
    ensures
        tma_swizzle_addr(lin, SwizzleKind::Xor128B) >= 0,
        tma_swizzle_addr(lin, SwizzleKind::Xor128B) / 128 == lin / 128,
        tma_swizzle_addr(lin, SwizzleKind::Xor128B) % 16 == lin % 16,
{
    let chunk = lin / 16;
    let row = lin / 128;
    let off = lin % 16;
    reveal_with_fuel(xor_bits, 4);
    let xb = xor_bits(chunk % 8, row % 8, 3);
    lemma_div_denominator(lin, 16, 8);
    let y = (row * 8 + xb) * 16 + off;
    assert(0 <= xb < 8 && tma_swizzle_addr(lin, SwizzleKind::Xor128B) == y);
    lemma_fundamental_div_mod_converse(y, 16, row * 8 + xb, off);
    lemma_fundamental_div_mod_converse(y, 128, row, xb * 16 + off);
}

/// 4D `coord` evaluation on `[b, h, s, d]` for row-major linear index `((cb * h + ch) * s + ci) * d + cd`.
pub proof fn lemma_coord4_eq(dims: (int, int, int, int), idx4: (int, int, int, int))
    requires
        0 <= idx4.0 < dims.0 && 0 <= idx4.1 < dims.1 && 0 <= idx4.2 < dims.2 && 0 <= idx4.3
            < dims.3,
    ensures
        coord(
            seq![dims.0, dims.1, dims.2, dims.3],
            ((idx4.0 * dims.1 + idx4.1) * dims.2 + idx4.2) * dims.3 + idx4.3,
        ) =~= seq![idx4.0, idx4.1, idx4.2, idx4.3],
{
    let (b, h, s, d) = dims;
    let (cb, ch, ci, cd) = idx4;
    let z = Seq::<int>::empty();
    assert(coord(z, 0) =~= z);
    lemma_coord_snoc(z, b, 0, cb);
    assert(z.push(b) =~= seq![b]);
    assert(coord(seq![b], cb) =~= seq![cb]);
    lemma_coord_snoc(seq![b], h, cb, ch);
    assert(seq![b].push(h) =~= seq![b, h]);
    assert(coord(seq![b, h], cb * h + ch) =~= seq![cb, ch]);
    lemma_coord_snoc(seq![b, h], s, cb * h + ch, ci);
    assert(seq![b, h].push(s) =~= seq![b, h, s]);
    assert(coord(seq![b, h, s], (cb * h + ch) * s + ci) =~= seq![cb, ch, ci]);
    lemma_coord_snoc(seq![b, h, s], d, (cb * h + ch) * s + ci, cd);
    assert(seq![b, h, s].push(d) =~= seq![b, h, s, d]);
}

proof fn lemma_tile_sum(bd: Seq<u32>, es: Seq<u32>, origin: Seq<int>, idx: int, rc: (int, int))
    requires
        bd.len() == 4,
        es == seq![1u32, 1u32, 1u32, 1u32],
        origin.len() == 4,
        coord(tma_tile_shape(bd, es), idx) == seq![0int, 0int, rc.0, rc.1],
    ensures
        tma_global_pos(bd, es, origin, idx) == seq![
            origin[3],
            origin[2],
            origin[1] + rc.0,
            origin[0] + rc.1,
        ],
{
    let gp = tma_global_pos(bd, es, origin, idx);
    let rel = coord(tma_tile_shape(bd, es), idx);
    assert(es[0] == 1 && es[1] == 1 && es[2] == 1 && es[3] == 1);
    assert(rel[0] == 0 && rel[1] == 0 && rel[2] == rc.0 && rel[3] == rc.1);
    vstd::arithmetic::mul::lemma_mul_basics(rc.0);
    vstd::arithmetic::mul::lemma_mul_basics(rc.1);
    assert(gp[0] == origin[3] + rel[0] * es[3]);
    assert(gp[1] == origin[2] + rel[1] * es[2]);
    assert(gp[2] == origin[1] + rel[2] * es[1]);
    assert(gp[3] == origin[0] + rel[3] * es[0]);
    assert(gp.len() == 4);
    assert(gp[0] == origin[3]);
    assert(gp[1] == origin[2]);
    assert(gp[2] == origin[1] + rc.0);
    assert(gp[3] == origin[0] + rc.1);
    assert(gp =~= seq![origin[3], origin[2], origin[1] + rc.0, origin[0] + rc.1]);
}

proof fn lemma_tile_pos(rows: u32, origin: (int, int, int, int), base: int, rc: (int, int))
    requires
        rows == 32 || rows == 64,
        base >= 0 && base % 1024 == 0 && base + (rows as int) * 128 <= 4294967296,
        0 <= rc.0 < rows as int && 0 <= rc.1 < 64,
    ensures
        ({
            let (col0, row0, h, b) = origin;
            let (r, c) = rc;
            let bd = seq![64u32, rows, 1u32, 1u32];
            let es = seq![1u32, 1u32, 1u32, 1u32];
            let ei = 64 * r + c;
            let phys = tc_swz_half_addr(base, r, c);
            &&& tma_box_elements(bd, es) == 64 * (rows as int)
            &&& 0 <= ei < 64 * (rows as int)
            &&& tma_global_pos(bd, es, seq![col0, row0, h, b], ei) =~= seq![
                b,
                h,
                row0 + r,
                col0 + c,
            ]
        }),
{
    let (col0, row0, h, b) = origin;
    let (r, c) = rc;
    let bd = seq![64u32, rows, 1u32, 1u32];
    let es = seq![1u32, 1u32, 1u32, 1u32];
    let ts = tma_tile_shape(bd, es);
    assert(tma_axis_count(64, 1) == 64 && tma_axis_count(rows, 1) == rows && tma_axis_count(1, 1)
        == 1);
    assert forall|k: int| 0 <= k < 4 implies #[trigger] ts[k] == seq![
        1int,
        1int,
        rows as int,
        64int,
    ][k] by {
        if k == 0 {
        } else if k == 1 {
        } else if k == 2 {
        } else {
        }
    }
    assert(ts =~= seq![1int, 1int, rows as int, 64int]);
    lemma_shape4_size(1, 1, rows as int, 64);
    let ei = 64 * r + c;
    lemma_coord4_eq((1, 1, rows as int, 64), (0, 0, r, c));
    vstd::arithmetic::mul::lemma_mul_basics(rows as int);
    assert(((0int * 1 + 0) * (rows as int) + r) * 64 + c == ei);
    assert(coord(ts, ei) == seq![0int, 0int, r, c]);
    lemma_tile_sum(bd, es, seq![col0, row0, h, b], ei, rc);
}

/// 4D TMA tile element `ei = 64 * r + c` maps to global pos `[b, h, row0 + r, col0 + c]` and swizzled SMEM `tc_swz_half_addr(base, r, c)`.
#[verifier::rlimit(20)]
pub proof fn lemma_tma_4d_elem_geom(
    rows: u32,
    origin: (int, int, int, int),
    base: int,
    rc: (int, int),
)
    requires
        rows == 32 || rows == 64,
        base >= 0 && base % 1024 == 0 && base + (rows as int) * 128 <= 4294967296,
        0 <= rc.0 < rows as int && 0 <= rc.1 < 64,
    ensures
        ({
            let (col0, row0, h, b) = origin;
            let (r, c) = rc;
            let bd = seq![64u32, rows, 1u32, 1u32];
            let es = seq![1u32, 1u32, 1u32, 1u32];
            let ei = 64 * r + c;
            let phys = tc_swz_half_addr(base, r, c);
            &&& tma_box_elements(bd, es) == 64 * (rows as int)
            &&& 0 <= ei < 64 * (rows as int)
            &&& tma_global_pos(bd, es, seq![col0, row0, h, b], ei) =~= seq![
                b,
                h,
                row0 + r,
                col0 + c,
            ]
            &&& tma_swizzle_addr(base + ei * 2, SwizzleKind::Xor128B) == phys
            &&& base <= phys && phys + 2 <= base + (rows as int) * 128
            &&& phys % 2 == 0
            &&& tma_swizzle_addr(phys, SwizzleKind::Xor128B) == base + ei * 2
            &&& tma_swizzle_addr(phys + 1, SwizzleKind::Xor128B) == base + ei * 2 + 1
        }),
{
    hide(tma_global_pos);
    hide(tma_swizzle_addr);
    lemma_tile_pos(rows, origin, base, rc);
    let (r, c) = rc;
    let ei = 64 * r + c;
    let lin = base + ei * 2;
    assert(lin == base + 128 * r + 2 * c);
    let phys = tc_swz_half_addr(base, r, c);
    lemma_tma_swizzle_involution(SwizzleKind::Xor128B, lin);
    lemma_tma_swizzle_involution(SwizzleKind::Xor128B, lin + 1);
    lemma_xor128_same_row(lin);
    assert(lin / 128 == base / 128 + r && base <= phys && phys + 2 <= base + (rows as int) * 128
        && phys % 2 == 0);
    assert(phys + 1 == tma_swizzle_addr(lin + 1, SwizzleKind::Xor128B)) by {
        lemma_tma_swizzle_eq_lin_chunk(SwizzleKind::Xor128B, lin);
        lemma_tma_swizzle_eq_lin_chunk(SwizzleKind::Xor128B, lin + 1);
        lemma_xor128_same_row(lin + 1);
        assert((lin + 1) / 16 == lin / 16 && (lin + 1) / 128 == lin / 128 && (lin + 1) % 16 == lin
            % 16 + 1);
    }
}

proof fn lemma_qkv_shape(ctx: TcCtaCtx, buf_id: u32, heads: int, h: int)
    requires
        ctx.wf(),
        (buf_id == ctx.sp().q_buf && heads == ctx.sp().heads && h == ctx.cta_head()) || ((buf_id
            == ctx.sp().k_buf || buf_id == ctx.sp().v_buf) && heads == ctx.sp().kv_heads && h
            == ctx.kv_head()),
    ensures
        ({
            let sp = ctx.sp();
            &&& buffer_shape(&ctx.s, &ctx.inp, buf_id as int) == seq![
                sp.batch as int,
                heads,
                sp.seq_len as int,
                sp.feat_dim as int,
            ]
            &&& readable_buffer(&ctx.s, buf_id as int) && buf_id < ctx.s.domain.buffers@.len()
            &&& ctx.s.domain.buffers@[buf_id as int].dtype == Storage::Bf16
            &&& binding(&ctx.s, &ctx.l, &ctx.inp, ctx.base, ctx.mem)
            &&& 0 <= ctx.cta_batch() < sp.batch && 0 <= h < heads && ctx.n_threads() > 0
        }),
{
    lemma_cta_ctx_coords(ctx);
    let sp = ctx.sp();
    let sh = buffer_shape(&ctx.s, &ctx.inp, buf_id as int);
    assert(sh =~= seq![sp.batch as int, heads, sp.seq_len as int, sp.feat_dim as int]
        && readable_buffer(&ctx.s, buf_id as int) && (buf_id as int) < ctx.s.domain.buffers@.len()
        && ctx.s.domain.buffers@[buf_id as int].dtype == Storage::Bf16 && binding(
        &ctx.s,
        &ctx.l,
        &ctx.inp,
        ctx.base,
        ctx.mem,
    )) by {
        assert(sh =~= seq![sp.batch as int, heads, sp.seq_len as int, sp.feat_dim as int]) by {
            reveal(TcCtaCtx::wf);
            reveal(tc_plan_valid);
            reveal(TcGeo::valid);
            reveal(TcOnlineSpec::valid);
        }
        reveal(TcCtaCtx::wf);
        reveal(tc_plan_valid);
        reveal(TcGeo::valid);
        reveal(TcOnlineSpec::valid);
    }
    assert(0 <= ctx.cta_batch() < sp.batch && 0 <= h < heads && ctx.n_threads() > 0) by {
        lemma_prologue_geo_facts(ctx);
        reveal(TcCtaCtx::wf);
        reveal(tc_plan_valid);
        reveal(TcGeo::valid);
    }
}

/// Bridge `binding` + empty `global_ideal` -> `src_mem == ctx.mem` cell bytes & ideal value for `Q`/`K`/`V`.
#[verifier::rlimit(20)]
pub proof fn lemma_qkv_mem_cell(
    ctx: TcCtaCtx,
    pre: CtaState,
    buf_id: u32,
    heads: int,
    h: int,
    rc: (int, int),
)
    requires
        ctx.wf(),
        pre.global_ideal.dom().is_empty(),
        (buf_id == ctx.sp().q_buf && heads == ctx.sp().heads as int && h == ctx.cta_head()) || ((
        buf_id == ctx.sp().k_buf || buf_id == ctx.sp().v_buf) && heads == ctx.sp().kv_heads as int
            && h == ctx.kv_head()),
        0 <= rc.0 < ctx.sp().seq_len as int && 0 <= rc.1 < ctx.sp().feat_dim as int,
    ensures
        ({
            let (row, col) = rc;
            let sh = buffer_shape(&ctx.s, &ctx.inp, buf_id as int);
            let pos = seq![ctx.cta_batch(), h, row, col];
            let ga = cell_address(&ctx.s, &ctx.inp, ctx.members()[0], buf_id, pos);
            let bits = old_bits(&ctx.inp, buf_id as int, pos);
            &&& sh =~= seq![
                ctx.sp().batch as int,
                heads,
                ctx.sp().seq_len as int,
                ctx.sp().feat_dim as int,
            ]
            &&& inside(sh, pos) && readable_buffer(&ctx.s, buf_id as int)
            &&& spec_bytes_initialized(ctx.mem, ga, 2)
            &&& element::load(Storage::Bf16, ctx.mem, ga) == bits
            &&& 0 <= bits < 65536
            &&& (ctx.mem[ga] + 256 * ctx.mem[ga + 1]) as u16 == bits as u16
            &&& cell_ideal_value(
                &ctx.s,
                &ctx.inp,
                ctx.members()[0],
                ctx.mem,
                pre.global_ideal,
                buf_id,
                pos,
            ) == Cut::point(Storage::Bf16.decode(bits))
            &&& (buf_id == ctx.sp().q_buf && h == ctx.cta_head() && heads == ctx.sp().heads
                ==> bits as u16 == ctx.q_half(row, col))
            &&& (buf_id == ctx.sp().k_buf && h == ctx.kv_head() && heads == ctx.sp().kv_heads
                ==> bits as u16 == ctx.k_half(row, col))
            &&& (buf_id == ctx.sp().v_buf && h == ctx.kv_head() && heads == ctx.sp().kv_heads
                ==> bits as u16 == ctx.v_half(row, col))
        }),
{
    let (row, col) = rc;
    lemma_cta_ctx_coords(ctx);
    lemma_qkv_half_valid(ctx, row, row, col);
    let sp = ctx.sp();
    let pos = seq![ctx.cta_batch(), h, row, col];
    let sh = buffer_shape(&ctx.s, &ctx.inp, buf_id as int);
    lemma_qkv_shape(ctx, buf_id, heads, h);
    lemma_coord4_eq(
        (sp.batch as int, heads, sp.seq_len as int, sp.feat_dim as int),
        (ctx.cta_batch(), h, row, col),
    );
    assert(ctx.members()[0].params_u64 == ctx.base.params_u64);
    let ga = cell_address(&ctx.s, &ctx.inp, ctx.members()[0], buf_id, pos);
    assert(buffer_dtype_at(&ctx.s, buf_id as int) == Storage::Bf16);
    assert(ga == cell_address(&ctx.s, &ctx.inp, ctx.base, buf_id, pos));
    assert(spec_bytes_initialized(ctx.mem, ga, 2) && element::load(Storage::Bf16, ctx.mem, ga)
        == old_bits(&ctx.inp, buf_id as int, pos)) by {
        reveal(binding);
        reveal(TcCtaCtx::wf);
        assert(cell(&ctx.s, &ctx.inp, buf_id, pos));
    }
    reveal_with_fuel(spec_bytes_initialized, 3);
    assert(element::load(Storage::Bf16, ctx.mem, ga) == ctx.mem[ga] + 256 * ctx.mem[ga + 1]) by {
        reveal(TcCtaCtx::wf);
        reveal(binding);
        assert(ctx.mem.dom().contains(ga) && ctx.mem.dom().contains(ga + 1));
    }
    assert(!pre.global_ideal.dom().contains(ga));
    assert(inside(sh, pos)) by {
        assert forall|k: int| 0 <= k < sh.len() implies 0 <= #[trigger] pos[k] < sh[k] by {
            if k == 0 {
            } else if k == 1 {
            } else if k == 2 {
            } else {
            }
        }
    }
    let bits = old_bits(&ctx.inp, buf_id as int, pos);
    assert(0 <= bits < 65536);
    assert(cell_ideal_value(
        &ctx.s,
        &ctx.inp,
        ctx.members()[0],
        ctx.mem,
        pre.global_ideal,
        buf_id,
        pos,
    ) == Cut::point(Storage::Bf16.decode(bits)));

}

/// Prove `pre.threads[0].mem == ctx.mem` and `pre.global_ideal.dom().is_empty()` whenever `pending_loads` is non-empty.
pub proof fn lemma_pending_load_clean_mem(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost)
    requires
        ctx.wf(),
        tc_inv_shapes(ctx, pre, g) && tc_inv_pending(ctx, pre, g) && tc_inv_events(ctx, pre, g),
        pre.pending_loads.len() > 0,
    ensures
        !(g.q_phase is ReusedForO),
        pre.threads[0].mem == ctx.mem,
        pre.global_ideal.dom().is_empty(),
{
    lemma_prologue_geo_facts(ctx);
    let n_tiles = (ctx.geo().n_wgs * ctx.geo().d_halves) as int;
    assert(!(g.q_phase is ReusedForO) && forall|ti: int|
        0 <= ti < n_tiles ==> !#[trigger] g.epi.store_retired[ti]) by {
        reveal(tc_inv_pending);
    }
    assert(pre.threads[0].mem == ctx.mem) by {
        reveal(tc_inv_shapes);
        let _ = pre.threads[0];
    }
    assert(pre.global_ideal.dom().is_empty()) by {
        reveal(tc_inv_events);
        assert forall|a: int| !#[trigger] pre.global_ideal.dom().contains(a) by {
            if pre.global_ideal.dom().contains(a) {
                let (w, dh, k) = choose|w: int, dh: int, k: int|
                    0 <= w < ctx.geo().n_wgs as int && 0 <= dh < ctx.geo().d_halves as int && 0 <= k
                        < 4096 && g.epi.store_retired[w * (ctx.geo().d_halves as int) + dh] && a
                        == cell_address(
                        &ctx.s,
                        &ctx.inp,
                        ctx.members()[0],
                        ctx.sp().out_buf,
                        #[trigger] tc_out_pos(ctx, w, dh, k),
                    );
                assert(0 <= w * (ctx.geo().d_halves as int) + dh < n_tiles);
            }
        }
        assert(pre.global_ideal.dom() =~= Set::empty());
    }
}

} // verus!
