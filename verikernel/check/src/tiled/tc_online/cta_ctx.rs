//! Read-only per-CTA execution context (`TcCtaCtx`), CTA coordinate bounds,
//! and shared-memory arena disjointness for two-stage tensor-core online rescaling.
pub use super::cta_ctx_bounds::*;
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

} // verus!
