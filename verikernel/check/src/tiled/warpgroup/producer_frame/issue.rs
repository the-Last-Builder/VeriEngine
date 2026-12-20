//! Bind the producer's symbolic TMA operands and construct the actual load request.
use super::super::plan_geo::*;
use super::super::slot_ownership::tma_g2s_facts::lemma_g2s_static_facts;
use super::super::slot_ownership::tma_helpers::*;
use super::super::sym::*;
use super::super::sym_eq::*;
use super::super::sym_sound::*;
use super::barriers::*;
use super::pcs_facts::*;
use super::step::*;
use super::*;
use verikernel_model::ir::MbarTarget;
use verikernel_model::operational::*;
use verimath_model::opspec::expr::{buffer_dtype_at, readable_buffer};
use verimath_model::opspec::semantics::buffer_shape;

verus! {

impl Step {
    pub open spec fn loading(self) -> bool {
        self.ring() && (self.pc() == self.plan.pcs.prod_tma_a_pc || self.pc()
            == self.plan.pcs.prod_tma_b_pc)
    }

    pub open spec fn is_a(self) -> bool {
        self.pc() == self.plan.pcs.prod_tma_a_pc
    }

    pub open spec fn load(self) -> PendingTmaLoad {
        let lay = self.plan.layout;
        let bytes = if self.is_a() {
            lay.a_bytes as nat
        } else {
            lay.b_bytes as nat
        };
        let rows = if self.is_a() {
            self.env().m_base()
        } else {
            self.env().n_base()
        };
        PendingTmaLoad {
            issuer: 0,
            issue_pc: self.pc() as nat,
            map_id: if self.is_a() {
                lay.a_map_id
            } else {
                lay.b_map_id
            },
            smem_addr: if self.is_a() {
                self.a_addr()
            } else {
                self.b_addr()
            },
            total_bytes: bytes,
            remaining_bytes: bytes,
            mbar_addr: self.full(),
            generation: self.epoch(),
            coords: seq![self.iter() * (lay.tile_k as int), rows],
        }
    }

    pub open spec fn load_post(self) -> CtaState {
        let th = self.pre.threads[0];
        CtaState {
            threads: self.pre.threads.update(0, spec_with_pc(th, th.pc + 1)),
            pending_loads: self.pre.pending_loads.push(self.load()),
            wgmma_unfenced_r: mark_unfenced_r(self.pre.wgmma_unfenced_r, 0, self.line()->Inst_inst),
            ..self.pre
        }
    }
}

proof fn lemma_load_bounds(s: Step)
    requires
        s.loading(),
    ensures
        ({
            let ld = s.load();
            let ctx = s.ctx;
            let m = ctx.l.tensor_maps@[ld.map_id as int];
            let d = buffer_dtype_at(&ctx.s, m.buf_id as int);
            let sh = buffer_shape(&ctx.s, &ctx.inp, m.buf_id as int);
            &&& ld.map_id < ctx.l.tensor_maps@.len()
            &&& readable_buffer(&ctx.s, m.buf_id as int)
            &&& tma_box_bytes(d, m.box_dims@, m.elem_strides@) == ld.total_bytes
            &&& tma_box_in_bounds(sh, ld.coords, m.box_dims@, m.elem_strides@)
            &&& ld.total_bytes > 0
            &&& 0 <= ld.coords[0] < 2147483648 && 0 <= ld.coords[1] < 2147483648
            &&& smem_span_bound(&ctx.l, ctx.place(), ld.smem_addr, ld.total_bytes)
            &&& ld.smem_addr % (tma_swizzle_align(m.swizzle) as int) == 0
        }),
{
    let (ctx, plan) = (s.ctx, s.plan);
    let lay = plan.layout;
    super::ring::lemma_ring(s);
    lemma_g2s_static_facts(ctx, plan, s.is_a());
    lemma_wg_slot_spans_disjoint(&ctx.s, &ctx.p, &ctx.l, ctx.place(), plan);
    let row = s.load().coords[1];
    let col = s.load().coords[0];
    let rows = if s.is_a() {
        lay.tile_m
    } else {
        lay.tile_n
    };
    let dim = if s.is_a() {
        lay.m_val as int
    } else {
        lay.n_val as int
    };
    assert(lay.k_val < 2147483648 && dim < 2147483648) by {
        reveal(wg_plan_valid);
        reveal(wg_layout_valid);
        assert(lay.m_val < 2147483648 && lay.n_val < 2147483648) by (nonlinear_arith)
            requires
                lay.m_val > 0,
                lay.n_val > 0,
                lay.elem_bytes() >= 2,
                (lay.m_val as int) * (lay.n_val as int) * (lay.elem_bytes() as int) < 4294967296,
        ;
    };
    assert(0 <= col && col + lay.tile_k <= lay.k_val) by (nonlinear_arith)
        requires
            s.iter() < lay.trips(),
            col == s.iter() * (lay.tile_k as int),
            (lay.trips() as int) * (lay.tile_k as int) == lay.k_val as int,
    ;
    assert(s.load().coords =~= seq![col, row]);
    lemma_tma_2d_box_in_bounds(dim, lay.k_val as int, col, row, lay.tile_k, rows);
    assert(s.load().total_bytes > 0) by (nonlinear_arith)
        requires
            s.load().total_bytes as int == 2 * (rows as int) * (lay.tile_k as int),
            rows >= 32,
            lay.tile_k >= 16,
    ;
}

proof fn lemma_map_param(s: Step)
    requires
        s.loading(),
    ensures
        ({
            let lay = s.plan.layout;
            let id = if s.is_a() {
                lay.a_param_id
            } else {
                lay.b_param_id
            };
            tma_param_holds_map(
                &s.ctx.l,
                s.ctx.ctx0(),
                s.load().map_id,
                s.ctx.ctx0().params_u64[id] as int,
            ) && lay.a_off == 0
        }),
{
    super::ring::lemma_ring(s);
    lemma_env(s);
    reveal(WgEvalEnv::valid);
    reveal(wg_plan_valid);
    reveal(wg_layout_valid);
    let lay = s.plan.layout;
    let id = if s.is_a() {
        lay.a_param_id
    } else {
        lay.b_param_id
    };
    assert(s.ctx.l.params@[id as int].kind == (verikernel_model::launch::CoreParamKind::TensorMap {
        map_id: s.load().map_id,
    }));
}

proof fn lemma_load_operands(s: Step)
    requires
        s.loading(),
    ensures
        match s.line() {
            FlatPtxLine::Inst {
                inst: KernelInst::TmaLoadG2S { map_id, desc_rd, dst_smem, coords, mbar },
            } => {
                let th = s.pre.threads[0];
                let ctx = s.ctx;
                &&& map_id == s.load().map_id
                &&& spec_current_rd(th, desc_rd) is Ok
                &&& tma_param_holds_map(
                    &ctx.l,
                    ctx.ctx0(),
                    map_id,
                    spec_current_rd(th, desc_rd)->Ok_0,
                )
                &&& spec_current_r(th, dst_smem) == Ok(s.load().smem_addr)
                &&& resolve_mbar_target(&ctx.l, ctx.place(), th, mbar) == Some(s.full())
                &&& (forall|i: int|
                    0 <= i < coords@.len() ==> spec_current_r(th, #[trigger] coords@[i]) is Ok)
                &&& s.load().coords == Seq::new(
                    coords@.len(),
                    |i: int| tma_signed_coord(spec_current_r(th, coords@[i])->Ok_0),
                )
            },
            _ => false,
        },
{
    let (ctx, plan, pre) = (s.ctx, s.plan, s.pre);
    super::ring::lemma_ring(s);
    lemma_thread(s);
    lemma_load_bounds(s);
    lemma_map_param(s);
    lemma_ring_bar(ctx, plan, s.stage());
    lemma_wg_prod_special_sites(&ctx.s, &ctx.p, &ctx.l, plan);
    lemma_wg_pcs_order(&ctx.s, &ctx.p, &ctx.l, plan);
    let sym = plan.sym_at@[s.pc()];
    let th = pre.threads[0];
    if let FlatPtxLine::Inst {
        inst: KernelInst::TmaLoadG2S {
            map_id,
            desc_rd,
            dst_smem,
            coords,
            mbar: MbarTarget::AddrReg { addr },
        },
    } = s.line() {
        lemma_matches_get_r(sym, s.env(), th, dst_smem);
        lemma_matches_get_r(sym, s.env(), th, addr);
        lemma_matches_get_rd(sym, s.env(), th, desc_rd);
        lemma_matches_get_r(sym, s.env(), th, coords@[0]);
        lemma_matches_get_r(sym, s.env(), th, coords@[1]);
        assert(spec_current_r(th, dst_smem) == Ok(s.load().smem_addr));
        assert(spec_current_r(th, addr) == Ok(s.full()));
        assert(spec_current_r(th, coords@[0]) == Ok(s.load().coords[0]));
        assert(spec_current_r(th, coords@[1]) == Ok(s.load().coords[1]));
        assert(s.load().coords =~= Seq::new(
            coords@.len(),
            |i: int| tma_signed_coord(spec_current_r(th, coords@[i])->Ok_0),
        ));
    }
}

pub proof fn lemma_issue(s: Step)
    requires
        s.loading(),
        s.pre.barriers[s.full()].generation == s.epoch(),
        ({
            let ld = s.load();
            let pre = s.pre;
            &&& smem_free_of_pending_loads(pre.pending_loads, ld.smem_addr, ld.total_bytes)
            &&& smem_free_of_unread_stores(pre.pending_stores, ld.smem_addr, ld.total_bytes)
            &&& smem_free_of_pending_wgmma(pre.pending_wgmmas, ld.smem_addr, ld.total_bytes)
            &&& (forall|a: int|
                ld.smem_addr <= a < ld.smem_addr + ld.total_bytes ==> #[trigger] smem_byte_writable(
                    pre.vclock[0],
                    pre.tma_acquired[0],
                    pre,
                    a,
                    true,
                ))
        }),
    ensures
        s.runs(s.load_post()),
        s.load().total_bytes > 0,
        s.line() is Inst,
        s.line()->Inst_inst is TmaLoadG2S,
{
    super::ring::lemma_ring(s);
    lemma_thread(s);
    lemma_load_bounds(s);
    lemma_load_operands(s);
    assert(wgmma_reg_hazard_free(s.pre.pending_wgmmas, 0, s.line()->Inst_inst));
    reveal(cta_step_single_thread);
}

} // verus!
