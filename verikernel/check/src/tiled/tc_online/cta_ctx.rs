//! Read-only per-CTA execution context (`TcCtaCtx`), CTA coordinate bounds,
//! and shared-memory arena disjointness for two-stage tensor-core online rescaling.
pub use super::cta_ctx_math::*;
use super::plan_extract::*;
use super::plan_prologue::*;
use super::plan_types::*;
use super::spec_nd_types::*;
use super::types::*;
use crate::tiled::ctx::*;
use verikernel_model::ir::*;
use verikernel_model::launch::placement::{self, Placement};
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::*;
use vstd::arithmetic::div_mod::*;
use vstd::arithmetic::power2::*;
use vstd::bits::*;
use vstd::prelude::*;

verus! {

/// Bundled immutable per-CTA context keeping all Layer-2 proof lemmas `<= 6` args.
pub ghost struct TcCtaCtx {
    pub s: OpSpec,
    pub p: KernelProgram,
    pub l: CoreLaunch,
    pub inp: InputState,
    pub base: ThreadContext,
    pub mem: Map<int, int>,
    pub choices: spec_fn(nat, nat) -> int,
    pub svc: AsyncService,
    pub c: int,
    pub plan: TcOnlinePlan,
    pub pm: TcPrologueMeta,
}

impl TcCtaCtx {
    pub open spec fn geo(self) -> TcGeo {
        self.plan.geo
    }

    pub open spec fn sp(self) -> TcOnlineSpec {
        self.plan.sp
    }

    pub open spec fn lines(self) -> Seq<FlatPtxLine> {
        kernel_lines(&self.p)
    }

    pub open spec fn place(self) -> Placement {
        (self.svc.placements)(self.c)
    }

    pub open spec fn grid_ctxs(self) -> Seq<ThreadContext> {
        grid_contexts(&self.l, &self.inp, self.base, self.choices)
    }

    pub open spec fn members(self) -> Seq<ThreadContext> {
        cta_members(&self.l, self.grid_ctxs(), self.c)
    }

    pub open spec fn n_threads(self) -> nat {
        self.geo().num_threads as nat
    }

    pub open spec fn q_blocks(self) -> int {
        (self.geo().seq_len as int) / (self.geo().br as int)
    }

    pub open spec fn cta_x(self) -> int {
        self.members()[0].coords.cta_x as int
    }

    pub open spec fn cta_y(self) -> int {
        self.members()[0].coords.cta_y as int
    }

    pub open spec fn cta_z(self) -> int {
        self.members()[0].coords.cta_z as int
    }

    pub open spec fn cta_q_raw(self) -> int {
        if self.geo().swap_grid_xy {
            self.cta_y()
        } else {
            self.cta_x()
        }
    }

    pub open spec fn cta_q_tile(self) -> int {
        if self.geo().reversed_q {
            self.q_blocks() - 1 - self.cta_q_raw()
        } else {
            self.cta_q_raw()
        }
    }

    pub open spec fn cta_head(self) -> int {
        if self.geo().swap_grid_xy {
            self.cta_x()
        } else {
            self.cta_y()
        }
    }

    pub open spec fn cta_batch(self) -> int {
        self.cta_z()
    }

    pub open spec fn kv_head(self) -> int {
        self.cta_head() / (self.geo().per_group as int)
    }

    pub open spec fn q_cta_row0(self) -> int {
        self.cta_q_tile() * (self.geo().br as int)
    }

    pub open spec fn kv_limit(self) -> int {
        self.q_cta_row0() + (self.geo().br as int)
    }

    pub open spec fn num_iters(self) -> nat {
        (self.kv_limit() / (self.geo().bc as int)) as nat
    }

    pub open spec fn t_wg(self, t: int) -> int {
        t / 128
    }

    pub open spec fn t_warp(self, t: int) -> int {
        (t % 128) / 32
    }

    pub open spec fn t_gwarp(self, t: int) -> int {
        t / 32
    }

    pub open spec fn t_lane(self, t: int) -> int {
        t % 32
    }

    pub open spec fn t_row0(self, t: int) -> int {
        self.q_cta_row0() + 64 * self.t_wg(t) + 16 * self.t_warp(t) + (self.t_lane(t) / 4)
    }

    pub open spec fn t_row1(self, t: int) -> int {
        self.t_row0(t) + 8
    }

    pub open spec fn reg_base(self, rid: u32) -> int {
        placement::general_binding(&self.l, self.place(), rid)->Some_0.base as int
    }

    pub open spec fn q_bar_addr(self) -> int {
        self.reg_base(self.geo().q_bar_region)
    }

    pub open spec fn full_bar_addr(self, si: nat) -> int {
        self.reg_base(self.geo().full_region) + 8 * (si as int)
    }

    pub open spec fn empty_bar_addr(self, si: nat) -> int {
        self.reg_base(self.geo().empty_region) + 8 * (si as int)
    }

    pub open spec fn arena_base(self) -> int {
        self.reg_base(self.geo().arena_region)
    }

    pub open spec fn q_wg_smem_base(self, w: int) -> int {
        self.arena_base() + w * (self.geo().q_wg_bytes as int)
    }

    pub open spec fn q_tile_addr(self, w: int, dh: int) -> int {
        self.q_wg_smem_base(w) + dh * 8192
    }

    pub open spec fn vt_base(self) -> int {
        self.arena_base() + (self.geo().vt_off as int)
    }

    pub open spec fn k_slot_addr(self, si: nat, dh: int) -> int {
        self.arena_base() + (self.geo().kv_ring_off as int) + (si as int) * (
        self.geo().slot_stride as int) + dh * (self.geo().kv_half_bytes as int)
    }

    pub open spec fn v_slot_addr(self, si: nat, dh: int) -> int {
        self.arena_base() + (self.geo().kv_ring_off as int) + (si as int) * (
        self.geo().slot_stride as int) + (self.geo().kv_tile_bytes as int) + dh * (
        self.geo().kv_half_bytes as int)
    }

    pub open spec fn q_half(self, i: int, d: int) -> u16 {
        let sp = self.sp();
        let sh = buffer_shape(&self.s, &self.inp, sp.q_buf as int);
        let q_row = (self.cta_batch() * (sp.heads as int) + self.cta_head()) * (sp.seq_len as int)
            + i;
        old_bits(&self.inp, sp.q_buf as int, coord(sh, q_row * (sp.feat_dim as int) + d)) as u16
    }

    pub open spec fn k_half(self, j: int, d: int) -> u16 {
        let sp = self.sp();
        let sh = buffer_shape(&self.s, &self.inp, sp.k_buf as int);
        let k_row = (self.cta_batch() * (sp.kv_heads as int) + self.kv_head()) * (sp.seq_len as int)
            + j;
        old_bits(&self.inp, sp.k_buf as int, coord(sh, k_row * (sp.feat_dim as int) + d)) as u16
    }

    pub open spec fn v_half(self, j: int, d: int) -> u16 {
        let sp = self.sp();
        let sh = buffer_shape(&self.s, &self.inp, sp.v_buf as int);
        let k_row = (self.cta_batch() * (sp.kv_heads as int) + self.kv_head()) * (sp.seq_len as int)
            + j;
        old_bits(&self.inp, sp.v_buf as int, coord(sh, k_row * (sp.feat_dim as int) + d)) as u16
    }

    pub open spec fn row_dot(self, i: int, j: int) -> real {
        let sp = self.sp();
        let q_sh = buffer_shape(&self.s, &self.inp, sp.q_buf as int);
        let k_sh = buffer_shape(&self.s, &self.inp, sp.k_buf as int);
        let q_row = (self.cta_batch() * (sp.heads as int) + self.cta_head()) * (sp.seq_len as int)
            + i;
        let k_row = (self.cta_batch() * (sp.kv_heads as int) + self.kv_head()) * (sp.seq_len as int)
            + j;
        tc_flat_dot_real(
            &self.inp,
            sp.q_buf as int,
            sp.k_buf as int,
            q_sh,
            k_sh,
            q_row,
            k_row,
            sp.feat_dim as int,
            sp.feat_dim as nat,
        )
    }

    /// Construct `TcStage1RowVecs` truncated at `kv_limit` (using caller-supplied
    /// per-key scaled score words `scores` from Stage-1 execution).
    pub open spec fn row_vecs(self, i: int, d: int, scores: Seq<int>) -> TcStage1RowVecs {
        let lim = self.kv_limit() as nat;
        let v_halves = Seq::new(lim, |j: int| self.v_half(j, d));
        TcStage1RowVecs {
            base: OnlineRowVecs {
                arch: self.l.target_arch,
                seq_len: self.kv_limit(),
                t_max: self.geo().max_kv_iters() as u32,
                dots: Seq::new(lim, |j: int| self.row_dot(i, j)),
                scores,
                active: Seq::new(lim, |j: int| j <= i),
                v_words: Seq::new(lim, |j: int| (v_halves[j] as int) * 65536),
            },
            d_head: self.geo().feat_dim,
            bc: self.geo().bc,
            v_halves,
        }
    }

    #[verifier::opaque]
    pub open spec fn wf(self) -> bool {
        &&& tc_plan_valid(&self.s, &self.p, &self.l, self.lines(), &self.plan, &self.pm)
        &&& program_valid(&self.p, &self.l)
        &&& binding(&self.s, &self.l, &self.inp, self.base, self.mem)
        &&& grid_geometry(&self.s, &self.l, &self.inp)
        &&& async_service_configured(&self.l, &self.inp, self.svc)
        &&& 0 <= self.c < grid_ctas(&self.l, &self.inp)
        &&& self.members().len() == self.n_threads()
    }
}

/// Core CTA coordinate bounds and grouped-head right-shift identity (`head >> g_shift == head / per_group`).
pub proof fn lemma_cta_ctx_coords(ctx: TcCtaCtx)
    requires
        ctx.wf(),
    ensures
        0 <= ctx.cta_q_tile() < ctx.q_blocks(),
        0 <= ctx.cta_head() < ctx.geo().heads as int,
        0 <= ctx.cta_batch() < ctx.geo().batch as int,
        0 <= ctx.kv_head() < ctx.geo().kv_heads as int,
        ((ctx.cta_head() as u32) >> ctx.geo().g_shift) as int == ctx.kv_head(),
        0 <= ctx.q_cta_row0() < ctx.kv_limit() <= ctx.geo().seq_len as int,
        ctx.kv_limit() == ctx.q_cta_row0() + ctx.geo().br as int,
        ctx.kv_limit() % (ctx.geo().bc as int) == 0,
        1 <= ctx.num_iters() <= ctx.geo().max_kv_iters(),
        ctx.members().len() == ctx.n_threads(),
        forall|t: int|
            #![trigger ctx.members()[t]]
            0 <= t < ctx.n_threads() ==> {
                let m = ctx.members()[t];
                let tc = m.coords;
                &&& m.params_u64 == ctx.base.params_u64
                &&& tc.tid_x as int == t && tc.tid_y == 0 && tc.tid_z == 0
                &&& tc.lane_id as int == t % 32
                &&& tc.cta_x as int == ctx.cta_x()
                &&& tc.cta_y as int == ctx.cta_y()
                &&& tc.cta_z as int == ctx.cta_z()
            },
{
    reveal(TcCtaCtx::wf);
    reveal(tc_plan_valid);
    reveal(TcGeo::valid);
    reveal(TcOnlineSpec::valid);
    reveal(grid_geometry);
    let g = ctx.geo();
    let qb = ctx.q_blocks();
    let gx = grid_extent_at(&ctx.l, &ctx.inp, 0) as int;
    let gy = grid_extent_at(&ctx.l, &ctx.inp, 1) as int;
    let gz = grid_extent_at(&ctx.l, &ctx.inp, 2) as int;
    assert(gx == (if g.swap_grid_xy {
        g.heads as int
    } else {
        qb
    }));
    assert(gy == (if g.swap_grid_xy {
        qb
    } else {
        g.heads as int
    }));
    assert(gz == g.batch as int);
    assert(ctx.l.block[0] == g.num_threads && ctx.l.block[1] == 1 && ctx.l.block[2] == 1);
    assert(((g.num_threads as nat) * 1nat) * 1nat == g.num_threads as nat) by (nonlinear_arith);
    assert(block_threads(&ctx.l) == ctx.n_threads());
    assert(grid_ctas(&ctx.l, &ctx.inp) == (gx * gy * gz) as nat);
    assert(grid_threads(&ctx.l, &ctx.inp) == grid_ctas(&ctx.l, &ctx.inp) * ctx.n_threads());
    let b = ctx.n_threads() as int;
    assert(0 <= ctx.c * b && ctx.c * b + b <= grid_threads(&ctx.l, &ctx.inp) as int)
        by (nonlinear_arith)
        requires
            0 <= ctx.c < grid_ctas(&ctx.l, &ctx.inp) as int,
            b == ctx.n_threads() as int,
            b >= 128,
            grid_threads(&ctx.l, &ctx.inp) == grid_ctas(&ctx.l, &ctx.inp) * ctx.n_threads(),
    ;
    assert(gx > 0 && gy > 0 && gz > 0 && gx <= 2_147_483_647 && gy <= 65_535 && gz <= 65_535);
    assert(0 <= ctx.cta_z() || true);
    let cz = ctx.c / (gx * gy);
    assert(0 <= cz < gz) by (nonlinear_arith)
        requires
            gx >= 1 && gy >= 1 && gz >= 1,
            0 <= ctx.c < gx * gy * gz,
            cz == ctx.c / (gx * gy),
    ;
    let gt0 = ctx.c * b;
    assert(0 <= gt0 < grid_threads(&ctx.l, &ctx.inp) as int);
    lemma_fundamental_div_mod_converse(gt0, b, ctx.c, 0);
    assert((gt0 as nat) / (b as nat) == ctx.c as nat && (gt0 as nat) % (b as nat) == 0);
    assert(ctx.members()[0] == ctx.grid_ctxs()[gt0]);
    assert(ctx.members()[0].coords == thread_coords(&ctx.l, &ctx.inp, gt0 as nat));
    assert(ctx.cta_x() == ctx.c % gx && ctx.cta_y() == (ctx.c / gx) % gy && ctx.cta_z() == cz);
    assert forall|t: int| #![trigger ctx.members()[t]] 0 <= t < ctx.n_threads() implies {
        let m = ctx.members()[t];
        let tc = m.coords;
        &&& m.params_u64 == ctx.base.params_u64
        &&& tc.tid_x as int == t && tc.tid_y == 0 && tc.tid_z == 0
        &&& tc.lane_id as int == t % 32
        &&& tc.cta_x as int == ctx.cta_x()
        &&& tc.cta_y as int == ctx.cta_y()
        &&& tc.cta_z as int == ctx.cta_z()
    } by {
        let gt = ctx.c * b + t;
        lemma_fundamental_div_mod_converse(gt, b, ctx.c, t);
        lemma_small_mod(t as nat, b as nat);
        lemma_basic_div(t, b);
        assert((gt as nat) / (b as nat) == ctx.c as nat && (gt as nat) % (b as nat) == t as nat);
        assert((t as nat) % (b as nat) == t as nat && (t as nat) / (b as nat) == 0 && (b as nat)
            * 1nat == b as nat);
        assert(ctx.members()[t] == ctx.grid_ctxs()[gt]);
        assert(ctx.members()[t].coords == thread_coords(&ctx.l, &ctx.inp, gt as nat));
    }
    let h = ctx.cta_head() as u32;
    let sh = g.g_shift;
    lemma_pow2_pos(sh as nat);
    lemma_pow2_strictly_increases(sh as nat, 31);
    lemma2_to64();
    assert(pow2(31) == 2147483648nat && (1u32 as nat) * pow2(sh as nat) <= u32::MAX as nat);
    lemma_u32_shl_is_mul(1u32, sh);
    assert((1u32 << sh) as int == pow2(sh as nat));
    assert((h >> sh) as int == (h as int) / (pow2(sh as nat) as int)) by {
        lemma_u32_shr_is_div(h, sh);
    }
    assert(ctx.kv_head() == (h as int) / (g.per_group as int));
    assert(g.heads as int == (g.kv_heads as int) * (g.per_group as int));
    assert(0 <= ctx.kv_head() < g.kv_heads as int) by (nonlinear_arith)
        requires
            0 <= ctx.cta_head() < g.heads as int,
            g.per_group > 0,
            g.heads as int == (g.kv_heads as int) * (g.per_group as int),
            ctx.kv_head() == ctx.cta_head() / (g.per_group as int),
    ;
    lemma_fundamental_div_mod(g.seq_len as int, g.br as int);
    assert((g.seq_len as int) % (g.br as int) == 0);
    assert(ctx.q_blocks() * (g.br as int) == g.seq_len as int) by (nonlinear_arith)
        requires
            g.seq_len as int == (g.br as int) * ctx.q_blocks() + (g.seq_len as int) % (g.br as int),
            (g.seq_len as int) % (g.br as int) == 0,
    ;
    assert(qb * (g.br as int) == g.seq_len as int);
    assert((g.br == 64 && g.bc == 64) || (g.br == 128 && g.bc == 64) || (g.br == 64 && g.bc == 32));
    let fac = (g.br / g.bc) as int;
    assert(fac * (g.bc as int) == g.br as int && (fac == 1 || fac == 2));
    assert(ctx.kv_limit() == ((ctx.cta_q_tile() + 1) * fac) * (g.bc as int)) by (nonlinear_arith)
        requires
            ctx.q_cta_row0() == ctx.cta_q_tile() * (g.br as int),
            ctx.kv_limit() == ctx.q_cta_row0() + (g.br as int),
            fac * (g.bc as int) == g.br as int,
    ;
    lemma_fundamental_div_mod_converse(
        ctx.kv_limit(),
        g.bc as int,
        (ctx.cta_q_tile() + 1) * fac,
        0,
    );
    assert(g.seq_len as int == (qb * fac) * (g.bc as int)) by (nonlinear_arith)
        requires
            qb * (g.br as int) == g.seq_len as int,
            fac * (g.bc as int) == g.br as int,
    ;
    lemma_fundamental_div_mod_converse(g.seq_len as int, g.bc as int, qb * fac, 0);
    assert(1 <= ctx.num_iters() <= g.max_kv_iters()) by (nonlinear_arith)
        requires
            0 <= ctx.cta_q_tile() < qb,
            fac == 1 || fac == 2,
            ctx.num_iters() as int == (ctx.cta_q_tile() + 1) * fac,
            g.max_kv_iters() as int == qb * fac,
    ;
}

/// All declared SMEM regions (`q_bar`, `full`, `empty`, `arena`) have valid
/// pairwise-disjoint `general_binding` placements with required alignments.
pub proof fn lemma_cta_regions_valid(ctx: TcCtaCtx)
    requires
        ctx.wf(),
    ensures
        placement::general_binding(&ctx.l, ctx.place(), ctx.geo().q_bar_region) is Some,
        placement::general_binding(&ctx.l, ctx.place(), ctx.geo().full_region) is Some,
        placement::general_binding(&ctx.l, ctx.place(), ctx.geo().empty_region) is Some,
        placement::general_binding(&ctx.l, ctx.place(), ctx.geo().arena_region) is Some,
        ctx.q_bar_addr() % 8 == 0 && ctx.full_bar_addr(0) % 8 == 0 && ctx.empty_bar_addr(0) % 8
            == 0,
        ctx.arena_base() % 1024 == 0 && ctx.arena_base() % 16 == 0,
        forall|si: nat|
            #![trigger ctx.full_bar_addr(si)]
            #![trigger ctx.empty_bar_addr(si)]
            si < ctx.geo().stages ==> {
                let f = ctx.full_bar_addr(si);
                let e = ctx.empty_bar_addr(si);
                &&& f != ctx.q_bar_addr() && e != ctx.q_bar_addr() && f != e
                &&& smem_span_bound(&ctx.l, ctx.place(), f, 8)
                &&& smem_span_bound(&ctx.l, ctx.place(), e, 8)
            },
        smem_span_bound(&ctx.l, ctx.place(), ctx.q_bar_addr(), 8),
        smem_span_bound(&ctx.l, ctx.place(), ctx.arena_base(), ctx.geo().arena_bytes as nat),
        ctx.arena_base() + (ctx.geo().arena_bytes as int) <= 4294967296,
        ctx.geo().n_wgs == 1 || ctx.geo().n_wgs == 2,
        ctx.geo().num_threads == 128 * ctx.geo().n_wgs,
        ctx.geo().br == 64 * ctx.geo().n_wgs && ctx.geo().seq_len <= 4096,
        ctx.geo().q_wg_bytes == 64 * ctx.geo().feat_dim * 2 && (ctx.geo().feat_dim == 64
            || ctx.geo().feat_dim == 128),
        ctx.geo().q_bytes == ctx.geo().n_wgs * ctx.geo().q_wg_bytes && ctx.geo().q_bytes
            <= ctx.geo().arena_bytes,
        ctx.geo().g_shift < 31 && (ctx.geo().per_group as int) == pow2(ctx.geo().g_shift as nat),
        ctx.q_blocks() * (ctx.geo().br as int) == ctx.geo().seq_len as int,
        forall|t: int|
            #![trigger ctx.members()[t]]
            0 <= t < ctx.n_threads() ==> {
                let pm = ctx.members()[t].params_u64;
                pm.dom().contains(ctx.geo().q_param_id) && pm.dom().contains(ctx.geo().k_param_id)
                    && pm.dom().contains(ctx.geo().v_param_id) && pm.dom().contains(
                    ctx.geo().o_param_id,
                )
            },
{
    lemma_cta_ctx_coords(ctx);
    reveal(TcCtaCtx::wf);
    reveal(tc_plan_valid);
    reveal(TcGeo::valid);
    reveal(TcOnlineSpec::valid);
    let g = ctx.geo();
    let pl = ctx.place();
    assert(g.per_group as int == pow2(g.g_shift as nat)) by {
        lemma_pow2_strictly_increases(g.g_shift as nat, 31);
        lemma2_to64();
        lemma_u32_shl_is_mul(1u32, g.g_shift);
    }
    lemma_fundamental_div_mod(g.seq_len as int, g.br as int);
    assert((g.seq_len as int) % (g.br as int) == 0);
    assert(ctx.q_blocks() * (g.br as int) == g.seq_len as int) by (nonlinear_arith)
        requires
            g.seq_len as int == (g.br as int) * ctx.q_blocks() + (g.seq_len as int) % (g.br as int),
            (g.seq_len as int) % (g.br as int) == 0,
    ;
    assert(ctx.base.params_u64.dom().contains(g.q_param_id) && ctx.base.params_u64.dom().contains(
        g.k_param_id,
    ) && ctx.base.params_u64.dom().contains(g.v_param_id) && ctx.base.params_u64.dom().contains(
        g.o_param_id,
    )) by {
        reveal(binding);
        reveal(parameters_valid);
        let _ = (
            ctx.l.params@[g.q_param_id as int],
            ctx.l.params@[g.k_param_id as int],
            ctx.l.params@[g.v_param_id as int],
            ctx.l.params@[g.o_param_id as int],
        );
    }
    assert forall|t: int| 0 <= t < ctx.n_threads() implies {
        let pm = (#[trigger] ctx.members()[t]).params_u64;
        pm.dom().contains(g.q_param_id) && pm.dom().contains(g.k_param_id) && pm.dom().contains(
            g.v_param_id,
        ) && pm.dom().contains(g.o_param_id)
    } by {
        assert(ctx.members()[t].params_u64 == ctx.base.params_u64);
    }
    assert(placement::general_admissible(&ctx.l, pl)) by {
        reveal(async_service_configured);
    }
    reveal(placement::general_shared);
    let ds = ctx.l.shared_regions@;
    let iq = choose|i: int| #[trigger]
        placement::names(ds, g.q_bar_region, i) && placement::region_bytes(&ctx.l, ds[i]) >= 8
            && ds[i].align_bytes >= 8 && ds[i].align_bytes % 8 == 0;
    let ifu = choose|i: int| #[trigger]
        placement::names(ds, g.full_region, i) && placement::region_bytes(&ctx.l, ds[i]) >= (
        g.stages as nat) * 8 && ds[i].align_bytes >= 8 && ds[i].align_bytes % 8 == 0;
    let iem = choose|i: int| #[trigger]
        placement::names(ds, g.empty_region, i) && placement::region_bytes(&ctx.l, ds[i]) >= (
        g.stages as nat) * 8 && ds[i].align_bytes >= 8 && ds[i].align_bytes % 8 == 0;
    let iar = choose|i: int| #[trigger]
        placement::names(ds, g.arena_region, i) && placement::region_bytes(&ctx.l, ds[i])
            >= g.arena_bytes as nat && ds[i].align_bytes >= 1024 && ds[i].align_bytes % 1024 == 0;
    assert(iq != ifu && iq != iem && iq != iar && ifu != iem && ifu != iar && iem != iar);
    lemma_unique_region_idx(&ctx.l, g.q_bar_region, iq);
    lemma_unique_region_idx(&ctx.l, g.full_region, ifu);
    lemma_unique_region_idx(&ctx.l, g.empty_region, iem);
    lemma_unique_region_idx(&ctx.l, g.arena_region, iar);
    let rq = placement::general_binding(&ctx.l, pl, g.q_bar_region)->Some_0;
    let rfu = placement::general_binding(&ctx.l, pl, g.full_region)->Some_0;
    let rem = placement::general_binding(&ctx.l, pl, g.empty_region)->Some_0;
    let rar = placement::general_binding(&ctx.l, pl, g.arena_region)->Some_0;
    let _ = (pl.offsets[iq], pl.offsets[ifu], pl.offsets[iem], pl.offsets[iar]);
    assert(rq.base + rq.bytes <= rfu.base || rfu.base + rfu.bytes <= rq.base);
    assert(rq.base + rq.bytes <= rem.base || rem.base + rem.bytes <= rq.base);
    assert(rfu.base + rfu.bytes <= rem.base || rem.base + rem.bytes <= rfu.base);
    assert(rq.base % 8 == 0 && rfu.base % 8 == 0 && rem.base % 8 == 0 && rar.base % 1024 == 0
        && rar.base % 16 == 0) by {
        assert(g.q_wg_bytes == 8192 || g.q_wg_bytes == 16384);
        assert((g.q_bytes as int) == (if g.n_wgs == 1 {
            g.q_wg_bytes as int
        } else {
            2 * (g.q_wg_bytes as int)
        })) by (nonlinear_arith)
            requires
                g.q_bytes == g.n_wgs * g.q_wg_bytes,
                g.n_wgs == 1 || g.n_wgs == 2,
        ;
        assert(g.arena_bytes >= 8192);
        assert(ds[iar].align_bytes == 1024);
        assert(rar.base as int == (pl.origin as int) + (pl.offsets[iar] as int));
        assert((rar.base as int) % 1024 == 0);
        lemma_fundamental_div_mod(rar.base as int, 1024);
        assert((rar.base as int) == (((rar.base as int) / 1024) * 64) * 16) by (nonlinear_arith)
            requires
                rar.base as int == ((rar.base as int) / 1024) * 1024,
        ;
        lemma_mod_multiples_vanish(((rar.base as int) / 1024) * 64, 0, 16);
        let aq = ds[iq].align_bytes as int;
        let af = ds[ifu].align_bytes as int;
        let ae = ds[iem].align_bytes as int;
        assert(rq.base as int == (pl.origin as int) + (pl.offsets[iq] as int));
        assert(rfu.base as int == (pl.origin as int) + (pl.offsets[ifu] as int));
        assert(rem.base as int == (pl.origin as int) + (pl.offsets[iem] as int));
        lemma_fundamental_div_mod(rq.base as int, aq);
        lemma_fundamental_div_mod(aq, 8);
        lemma_fundamental_div_mod(rfu.base as int, af);
        lemma_fundamental_div_mod(af, 8);
        lemma_fundamental_div_mod(rem.base as int, ae);
        lemma_fundamental_div_mod(ae, 8);
        assert((rq.base as int) == (((rq.base as int) / aq) * (aq / 8)) * 8) by (nonlinear_arith)
            requires
                rq.base as int == ((rq.base as int) / aq) * aq,
                aq == (aq / 8) * 8,
        ;
        assert((rfu.base as int) == (((rfu.base as int) / af) * (af / 8)) * 8) by (nonlinear_arith)
            requires
                rfu.base as int == ((rfu.base as int) / af) * af,
                af == (af / 8) * 8,
        ;
        assert((rem.base as int) == (((rem.base as int) / ae) * (ae / 8)) * 8) by (nonlinear_arith)
            requires
                rem.base as int == ((rem.base as int) / ae) * ae,
                ae == (ae / 8) * 8,
        ;
        lemma_mod_multiples_vanish(((rq.base as int) / aq) * (aq / 8), 0, 8);
        lemma_mod_multiples_vanish(((rfu.base as int) / af) * (af / 8), 0, 8);
        lemma_mod_multiples_vanish(((rem.base as int) / ae) * (ae / 8), 0, 8);
    }
}

/// Uniqueness of `choose|i| placement::names(l.shared_regions@, id, i)`.
pub(super) proof fn lemma_unique_region_idx(l: &CoreLaunch, id: u32, idx: int)
    requires
        placement::names(l.shared_regions@, id, idx),
        forall|i: int, j: int|
            0 <= i < j < l.shared_regions@.len() ==> (#[trigger] l.shared_regions@[i]).region_id
                != (#[trigger] l.shared_regions@[j]).region_id,
    ensures
        (choose|i: int| placement::names(l.shared_regions@, id, i)) == idx,
{
    let ds = l.shared_regions@;
    let j = choose|i: int| placement::names(ds, id, i);
    if j < idx {
        assert(ds[j].region_id != ds[idx].region_id);
    }
    if idx < j {
        assert(ds[idx].region_id != ds[j].region_id);
    }
}

} // verus!
