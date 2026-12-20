//! Tile sizes, descriptor shapes and shared-memory placement.
use super::cta_ctx::*;
use super::cta_ctx_math::*;
use super::cta_inv::*;
use super::cta_prologue_aux::*;
use super::plan_extract::*;
use super::plan_types::*;
use verikernel_model::effects::element;
use verikernel_model::launch::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::*;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// Concrete byte-size & arena-offset identities from `TcGeo::valid` (single reveal).
pub proof fn lemma_geo_byte_sizes(ctx: TcCtaCtx)
    requires
        ctx.wf(),
    ensures
        ({
            let g = ctx.geo();
            &&& g.q_wg_bytes == 64 * g.feat_dim * 2 && g.q_wg_bytes == g.d_halves * 8192
            &&& g.q_bytes == g.n_wgs * g.q_wg_bytes && g.q_bytes == (g.n_wgs * g.d_halves) * 8192
            &&& g.q_bytes <= 32768 && g.q_bytes <= 1_048_575
            &&& g.kv_half_bytes == 128 * g.bc && (g.kv_half_bytes == 4096 || g.kv_half_bytes
                == 8192)
            &&& g.kv_tile_bytes == g.d_halves * g.kv_half_bytes && 2 * g.kv_tile_bytes <= 32768
            &&& 2 * g.kv_tile_bytes <= g.slot_stride && g.slot_stride > 0 && g.slot_stride % 1024
                == 0
            &&& g.q_bytes <= g.kv_ring_off && g.kv_ring_off % 1024 == 0
            &&& g.kv_ring_off + g.stages * g.slot_stride <= g.arena_bytes
            &&& (g.backend == TcBackend::Wgmma ==> g.kv_ring_off + g.stages * g.slot_stride
                <= g.vt_off)
        }),
{
    reveal(TcCtaCtx::wf);
    reveal(tc_plan_valid);
    reveal(TcGeo::valid);
    let g = ctx.geo();
    assert(g.d_halves == 1 || g.d_halves == 2);
    assert(g.q_wg_bytes == g.d_halves * 8192);
    if g.n_wgs == 1 {
        assert(g.q_bytes == g.q_wg_bytes);
    } else {
        assert(g.n_wgs == 2 && g.q_bytes == 2 * g.q_wg_bytes);
    }
    if g.bc == 32 {
        assert(g.kv_tile_bytes == 64 * g.feat_dim && g.kv_half_bytes == 4096);
    } else {
        assert(g.bc == 64 && g.kv_tile_bytes == 128 * g.feat_dim && g.kv_half_bytes == 8192);
    }
}

/// Shared static 4D TMA descriptor facts for Q/K/V (`box = [64, rows, 1, 1]`, `Xor128B`).
pub proof fn lemma_tmap_4d_facts(
    ctx: TcCtaCtx,
    param_id: u32,
    map_id: u32,
    buf_id: u32,
    box_rows: u32,
)
    requires
        ctx.wf(),
        tmap_4d_ok(&ctx.l, param_id, map_id, buf_id, box_rows),
        box_rows == 32 || box_rows == 64,
        (buf_id as int) < ctx.s.domain.buffers@.len(),
        ctx.s.domain.buffers@[buf_id as int].dtype == Storage::Bf16,
        ctx.members()[0].params_u64.dom().contains(param_id),
    ensures
        map_id < ctx.l.tensor_maps@.len(),
        ({
            let m = ctx.l.tensor_maps@[map_id as int];
            let d = buffer_dtype_at(&ctx.s, m.buf_id as int);
            &&& m.buf_id == buf_id && m.swizzle == SwizzleKind::Xor128B
            &&& m.box_dims@ == seq![64u32, box_rows, 1u32, 1u32]
            &&& m.elem_strides@ == seq![1u32, 1u32, 1u32, 1u32]
            &&& d == Storage::Bf16
            &&& tma_tile_shape(m.box_dims@, m.elem_strides@) == seq![
                1int,
                1int,
                box_rows as int,
                64int,
            ]
            &&& tma_box_elements(m.box_dims@, m.elem_strides@) == (64 * box_rows) as nat
            &&& tma_box_bytes(d, m.box_dims@, m.elem_strides@) == (128 * box_rows) as nat
            &&& tma_swizzle_align(m.swizzle) == 1024nat
            &&& tma_param_holds_map(
                &ctx.l,
                ctx.members()[0],
                map_id,
                ctx.members()[0].params_u64[param_id] as int,
            )
        }),
{
    lemma_prologue_geo_facts(ctx);
    let m = ctx.l.tensor_maps@[map_id as int];
    assert(tma_axis_count(64, 1) == 64 && tma_axis_count(box_rows, 1) == box_rows && tma_axis_count(
        1,
        1,
    ) == 1);
    assert forall|k: int| 0 <= k < 4 implies #[trigger] tma_tile_shape(
        m.box_dims@,
        m.elem_strides@,
    )[k] == seq![1int, 1int, box_rows as int, 64int][k] by {
        assert(k == 0 || k == 1 || k == 2 || k == 3);
    }
    assert(tma_tile_shape(m.box_dims@, m.elem_strides@) =~= seq![
        1int,
        1int,
        box_rows as int,
        64int,
    ]);
    lemma_shape4_size(1, 1, box_rows as int, 64);
    assert(tma_box_elements(m.box_dims@, m.elem_strides@) == (64 * box_rows) as nat);
    assert(element::width(Storage::Bf16) == 2);
    assert((param_id as int) as u32 == param_id);
    let j = param_id as int;
    assert(ctx.l.params@[j].kind == (CoreParamKind::TensorMap { map_id }));
    assert(tma_param_holds_map(
        &ctx.l,
        ctx.members()[0],
        map_id,
        ctx.members()[0].params_u64[param_id] as int,
    )) by {
        assert(0 <= j < ctx.l.params@.len() && ctx.members()[0].params_u64.dom().contains(
            j as u32,
        ));
    }
    assert(buffer_dtype_at(&ctx.s, m.buf_id as int) == Storage::Bf16);
    assert(tma_box_bytes(Storage::Bf16, m.box_dims@, m.elem_strides@) == (128 * box_rows) as nat);
}

pub(super) proof fn lemma_arena_span(ctx: TcCtaCtx, a: int, n: nat)
    requires
        ctx.wf(),
        ctx.arena_base() <= a,
        a + n <= ctx.arena_base() + ctx.geo().arena_bytes as int,
    ensures
        smem_span_bound(&ctx.l, ctx.place(), a, n),
{
    lemma_cta_regions_valid(ctx);
    let id = choose|id: u32|
        match #[trigger] placement::general_binding(&ctx.l, ctx.place(), id) {
            Some(r) => r.base <= ctx.arena_base() && ctx.arena_base() + ctx.geo().arena_bytes as nat
                <= r.base + r.bytes,
            None => false,
        };
    assert(placement::general_binding(&ctx.l, ctx.place(), id) is Some);
}

pub(super) proof fn lemma_q_tile_geom(ctx: TcCtaCtx, w: int, dh: int)
    requires
        ctx.wf(),
        0 <= w < ctx.geo().n_wgs as int,
        0 <= dh < ctx.geo().d_halves as int,
    ensures
        ({
            let g = ctx.geo();
            let idx = w * (g.d_halves as int) + dh;
            let addr = ctx.q_tile_addr(w, dh);
            &&& 0 <= idx < g.n_wgs * g.d_halves
            &&& addr == ctx.arena_base() + idx * 8192
            &&& ctx.arena_base() <= addr && addr + 8192 <= ctx.arena_base() + g.q_bytes
            &&& addr % 1024 == 0 && smem_span_bound(&ctx.l, ctx.place(), addr, 8192)
        }),
{
    lemma_prologue_geo_facts(ctx);
    lemma_geo_byte_sizes(ctx);
    lemma_cta_regions_valid(ctx);
    let g = ctx.geo();
    let idx = w * (g.d_halves as int) + dh;
    assert(0 <= idx < g.n_wgs * g.d_halves && w * g.q_wg_bytes + dh * 8192 == idx * 8192)
        by (nonlinear_arith)
        requires
            0 <= w < g.n_wgs as int,
            0 <= dh < g.d_halves as int,
            idx == w * (g.d_halves as int) + dh,
            g.q_wg_bytes == g.d_halves * 8192,
    ;
    assert(ctx.q_tile_addr(w, dh) == ctx.arena_base() + 8192 * idx);
    lemma_mod_multiples_vanish(8 * idx, ctx.arena_base(), 1024);
    lemma_arena_span(ctx, ctx.q_tile_addr(w, dh), 8192);
}

/// Only an earlier Q tile can be pending below the ring.
pub(super) proof fn lemma_pending_q_span(ctx: TcCtaCtx, g: TcCtaGhost, pl: PendingTmaLoad)
    requires
        ctx.wf(),
        tc_pending_load_ok(ctx, g, pl),
    ensures
        pl.mbar_addr == ctx.q_bar_addr() ==> g.q_phase is Filling && pl.smem_addr + pl.total_bytes
            <= ctx.arena_base() + ctx.geo().q_bytes && pl.smem_addr + pl.total_bytes
            <= ctx.arena_base() + g.q_phase->Filling_issued * 8192,
        pl.mbar_addr != ctx.q_bar_addr() ==> ctx.arena_base() + ctx.geo().q_bytes <= pl.smem_addr,
{
    lemma_bar_addrs_disjoint(ctx);
    lemma_geo_byte_sizes(ctx);
    let geo = ctx.geo();
    if pl.mbar_addr == ctx.q_bar_addr() {
        assert(g.q_phase is Filling && pl.total_bytes == 8192);
        let (w, dh) = choose|w: int, dh: int|
            0 <= w < geo.n_wgs as int && 0 <= dh < geo.d_halves as int && w * (geo.d_halves as int)
                + dh < g.q_phase->Filling_issued as int && pl.smem_addr == ctx.q_tile_addr(w, dh)
                && pl.coords == seq![
                64 * dh,
                ctx.q_cta_row0() + 64 * w,
                ctx.cta_head(),
                ctx.cta_batch(),
            ];
        lemma_q_tile_geom(ctx, w, dh);
    } else {
        let (si, dh) = choose|si: nat, dh: int|
            si < geo.stages && 0 <= dh < geo.d_halves as int && (pl.smem_addr == ctx.k_slot_addr(
                si,
                dh,
            ) || pl.smem_addr == ctx.v_slot_addr(si, dh));
        vstd::arithmetic::mul::lemma_mul_nonnegative(si as int, geo.slot_stride as int);
        vstd::arithmetic::mul::lemma_mul_nonnegative(dh, geo.kv_half_bytes as int);
    }
}

pub(super) proof fn lemma_prefetch_bound(ctx: TcCtaCtx, s: int)
    requires
        ctx.wf(),
        s >= 0,
    ensures
        (s * (ctx.geo().bc as int) < ctx.kv_limit()) == (s < ctx.num_iters()),
        s < ctx.num_iters() ==> 0 <= s * (ctx.geo().bc as int) && s * (ctx.geo().bc as int)
            + ctx.geo().bc <= ctx.kv_limit(),
{
    lemma_prologue_geo_facts(ctx);
    lemma_cta_ctx_coords(ctx);
    if ctx.geo().bc == 32 {
        assert(ctx.kv_limit() % 32 == 0);
    } else {
        assert(ctx.geo().bc == 64 && ctx.kv_limit() % 64 == 0);
    }
}

/// Multiplication by a runtime half-tile size reduces to a constant stride.
pub(super) proof fn lemma_kv_offsets(ctx: TcCtaCtx, si: nat, d: int)
    requires
        ctx.wf(),
        0 <= d < ctx.geo().d_halves as int,
    ensures
        ({
            let geo = ctx.geo();
            let hb = geo.kv_half_bytes as int;
            let k = ctx.k_slot_addr(si, 0);
            &&& k == ctx.arena_base() + geo.kv_ring_off + si * geo.slot_stride
            &&& ctx.k_slot_addr(si, d) == k + d * hb
            &&& ctx.v_slot_addr(si, d) == k + geo.kv_tile_bytes + d * hb
            &&& 0 <= d * hb && d * hb + hb <= geo.kv_tile_bytes
            &&& d * hb == (if hb == 4096 {
                d * 4096
            } else {
                d * 8192
            })
            &&& geo.kv_tile_bytes == (if hb == 4096 {
                geo.d_halves * 4096
            } else {
                geo.d_halves * 8192
            })
            &&& ctx.k_slot_addr(si, d) % 1024 == 0 && ctx.v_slot_addr(si, d) % 1024 == 0
        }),
{
    lemma_geo_byte_sizes(ctx);
    lemma_cta_regions_valid(ctx);
    let geo = ctx.geo();
    let hb = geo.kv_half_bytes as int;
    let tiles = geo.d_halves as int;
    assert(0 * hb == 0 && 0 <= d * hb && d * hb + hb <= tiles * hb) by (nonlinear_arith)
        requires
            hb > 0,
            0 <= d < tiles,
    ;
    assert(d * hb == (if hb == 4096 {
        d * 4096
    } else {
        d * 8192
    }) && tiles * hb == (if hb == 4096 {
        tiles * 4096
    } else {
        tiles * 8192
    })) by (nonlinear_arith)
        requires
            hb == 4096 || hb == 8192,
    ;
    let ring = ctx.arena_base() + geo.kv_ring_off as int;
    let stride = geo.slot_stride as int;
    lemma_add_mod_noop(ctx.arena_base(), geo.kv_ring_off as int, 1024);
    lemma_mul_mod_noop_right(si as int, stride, 1024);
    lemma_add_mod_noop(ring, (si as int) * stride, 1024);
    assert(ctx.k_slot_addr(si, 0) % 1024 == 0);
}

/// All four descriptor strides are one, with axes in reverse storage order.
pub(super) proof fn lemma_box_bounds(sh: Seq<int>, pos: Seq<int>, rows: u32)
    requires
        sh.len() == 4,
        pos.len() == 4,
        rows > 0,
        0 <= pos[0],
        pos[0] + 64 <= sh[3],
        0 <= pos[1],
        pos[1] + rows <= sh[2],
        0 <= pos[2] < sh[1],
        0 <= pos[3] < sh[0],
    ensures
        tma_box_in_bounds(sh, pos, seq![64u32, rows, 1u32, 1u32], seq![1u32, 1u32, 1u32, 1u32]),
{
    let dims = seq![64u32, rows, 1u32, 1u32];
    let strides = seq![1u32, 1u32, 1u32, 1u32];
    assert forall|d: int| 0 <= d < 4 implies {
        let n = tma_axis_count(dims[d], strides[d]) as int;
        n >= 1 && 0 <= #[trigger] pos[d] && pos[d] + (n - 1) * (strides[d] as int) < sh[3 - d]
    } by {
        assert(d == 0 || d == 1 || d == 2 || d == 3);
        let n = tma_axis_count(dims[d], strides[d]) as int;
        assert(strides[d] == 1 && n == dims[d]);
        assert((n - 1) * (strides[d] as int) == n - 1) by (nonlinear_arith)
            requires
                strides[d] == 1,
        ;
    }
}

/// KV ring-slot alignment and containment in the shared-memory arena.
pub proof fn lemma_kv_slot_geom(ctx: TcCtaCtx, info: TcKvIssue)
    requires
        ctx.wf(),
        info.si < ctx.geo().stages && 0 <= info.dh < ctx.geo().d_halves as int,
    ensures
        ({
            let geo = ctx.geo();
            let addr = info.smem_addr(ctx);
            let k0 = ctx.k_slot_addr(info.si, 0);
            &&& geo.kv_half_bytes == 128 * geo.bc && geo.kv_tile_bytes == geo.d_halves
                * geo.kv_half_bytes
            &&& ctx.arena_base() + (geo.q_bytes as int) <= k0 && k0 <= addr
            &&& addr + (geo.kv_half_bytes as int) <= k0 + (2 * geo.kv_tile_bytes) as int
            &&& k0 + (2 * geo.kv_tile_bytes) as int <= k0 + (geo.slot_stride as int)
            &&& k0 + (geo.slot_stride as int) <= ctx.arena_base() + (geo.arena_bytes as int)
            &&& (geo.backend == TcBackend::Wgmma ==> k0 + (geo.slot_stride as int) <= ctx.vt_base())
            &&& smem_span_bound(&ctx.l, ctx.place(), addr, geo.kv_half_bytes as nat) && addr % 1024
                == 0
        }),
{
    lemma_prologue_geo_facts(ctx);
    lemma_cta_regions_valid(ctx);
    lemma_geo_byte_sizes(ctx);
    let geo = ctx.geo();
    let si = info.si as int;
    assert(0 <= si * (geo.slot_stride as int) && (si + 1) * (geo.slot_stride as int) <= (
    geo.stages as int) * (geo.slot_stride as int)) by (nonlinear_arith)
        requires
            0 <= si < geo.stages as int,
            geo.slot_stride >= 0,
    ;
    let stride = geo.slot_stride as int;
    assert(si * stride + stride == (si + 1) * stride) by (nonlinear_arith);
    lemma_kv_offsets(ctx, info.si, info.dh);
    lemma_arena_span(ctx, info.smem_addr(ctx), geo.kv_half_bytes as nat);
}

/// Tile coordinates and phase for one KV load.
pub ghost struct TcKvIssue {
    pub si: nat,
    pub ep: nat,
    pub iter: nat,
    pub dh: int,
    pub is_v: bool,
}

impl TcKvIssue {
    pub open spec fn issued(self) -> nat {
        (2 * self.dh + (if self.is_v {
            1int
        } else {
            0int
        })) as nat
    }

    pub open spec fn map_id(self, geo: TcGeo) -> u32 {
        if self.is_v {
            geo.v_map_id
        } else {
            geo.k_map_id
        }
    }

    pub open spec fn param_id(self, geo: TcGeo) -> u32 {
        if self.is_v {
            geo.v_param_id
        } else {
            geo.k_param_id
        }
    }

    pub open spec fn smem_addr(self, ctx: TcCtaCtx) -> int {
        tc_kv_tile_base(ctx, self.si, self.dh, self.is_v)
    }

    pub open spec fn ld(self, ctx: TcCtaCtx, pre: CtaState) -> PendingTmaLoad {
        let geo = ctx.geo();
        PendingTmaLoad {
            issuer: 0nat,
            issue_pc: pre.threads[0].pc,
            map_id: self.map_id(geo),
            smem_addr: self.smem_addr(ctx),
            total_bytes: geo.kv_half_bytes as nat,
            remaining_bytes: geo.kv_half_bytes as nat,
            mbar_addr: ctx.full_bar_addr(self.si),
            generation: self.ep,
            coords: seq![
                64 * self.dh,
                (self.iter as int) * (geo.bc as int),
                ctx.kv_head(),
                ctx.cta_batch(),
            ],
        }
    }
}

pub(super) proof fn lemma_slots_separate(ctx: TcCtaCtx, i: nat, j: nat)
    requires
        ctx.wf(),
        i != j,
    ensures
        ctx.k_slot_addr(i, 0) + 2 * ctx.geo().kv_tile_bytes <= ctx.k_slot_addr(j, 0)
            || ctx.k_slot_addr(j, 0) + 2 * ctx.geo().kv_tile_bytes <= ctx.k_slot_addr(i, 0),
{
    lemma_geo_byte_sizes(ctx);
    let stride = ctx.geo().slot_stride as int;
    assert(i * stride + stride <= j * stride || j * stride + stride <= i * stride)
        by (nonlinear_arith)
        requires
            i != j,
            stride > 0,
    ;
}

} // verus!
