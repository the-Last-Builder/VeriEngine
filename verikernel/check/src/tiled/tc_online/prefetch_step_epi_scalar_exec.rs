//! Execution and symbolic address resolution for one BF16 scalar output.
use super::prefetch_inv::*;
use super::prefetch_layout::*;
use super::prefetch_plan::*;
use super::prefetch_plan_body::*;
use super::prefetch_plan_valid::*;
use super::prefetch_ring::*;
use super::prefetch_ring_init::*;
use super::prefetch_step_ctrl_aux::*;
use super::prefetch_step_epi_geometry::*;
use super::prefetch_step_epi_output::*;
use super::prefetch_step_epi_write::*;
use super::prefetch_step_frame::*;
use super::prefetch_sym::*;
use super::prefetch_sym_file::*;
use verikernel_model::global_effects::*;
use verikernel_model::hardware::scalar::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::operational::scalar::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::analysis::*;
use vstd::prelude::*;

verus! {

pub(super) open spec fn pf_scalar_site(plan: &PrefetchPlan, k: int) -> PfScalarStoreSite {
    plan.flavor->MmaScalarEpi_store_sites@[k]
}

pub(super) open spec fn pf_scalar_addr(rc: PfRingCtx, t: int, k: int) -> int {
    let (r, c) = pf_out_coord(rc.lay, rc.ctx0, t, k as nat);
    pf_out_cell_addr(rc, r, c)
}

proof fn lemma_pf_scalar_tag(se: PfStepEnv, plan: &PrefetchPlan, k: int)
    requires
        pf_epi_valid(plan, &se.rc.l, se.lines),
        plan.flavor is MmaScalarEpi,
        0 <= k < 32,
        plan.lay == se.rc.lay,
    ensures
        ({
            let rc = se.rc;
            let site = pf_scalar_site(plan, k);
            let file = plan.sym_at@[site.pc as int];
            let id = site.addr_rd.id as int;
            (id < file.rd@.len()) && file.rd@[id] == (PfSymU64::GlobalOut {
                buf_id: rc.lay.out_buf,
                tile_m: rc.lay.tile_m,
                tile_n: rc.lay.tile_n,
                r_extra: (16 * (((k / 4) / 4) as u32 as int) + 8 * ((k % 4) as u32 as int
                    / 2)) as u32,
                c_extra: (8 * (((k / 4) % 4) as u32 as int) + ((k % 4) as u32 as int % 2)) as u32,
                stride_n: rc.lay.n_val,
            })
        }),
{
    reveal(pf_epi_valid);
}

pub(super) proof fn lemma_pf_scalar_addr(
    se: PfStepEnv,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    a: CtaState,
    t: int,
    k: int,
)
    requires
        pf_step_env_ok(se),
        plan.lay == se.rc.lay,
        !plan.lay.is_tma_epi(),
        pf_epi_valid(plan, &se.rc.l, se.lines),
        pf_sym_inv(se, plan, g, a),
        plan.flavor is MmaScalarEpi,
        0 <= t < 32,
        0 <= k < 32,
        a.threads[t].pc == pf_scalar_site(plan, k).pc,
    ensures
        spec_current_rd(a.threads[t], pf_scalar_site(plan, k).addr_rd) == Ok(
            pf_scalar_addr(se.rc, t, k),
        ),
        0 <= pf_scalar_addr(se.rc, t, k) && pf_scalar_addr(se.rc, t, k) + 2 <= 18446744073709551616,
        pf_scalar_addr(se.rc, t, k) % 2 == 0,
        pf_tile_addr(se.rc, pf_scalar_addr(se.rc, t, k)),
{
    let rc = se.rc;
    lemma_pf_output_layout(rc);
    lemma_pf_local_coord_injective(rc.lay, t, k as nat);
    let (r, c) = pf_acc_local_coord(rc.lay, t, k as nat);
    lemma_pf_cell_address(rc, r, c);
    assert(pf_out_cell_addr(rc, pf_row(rc, r), pf_col(rc, c)) == pf_scalar_addr(rc, t, k));
    lemma_pf_sym_extract(se, plan, g, a, t);
    let site = pf_scalar_site(plan, k);
    let file = plan.sym_at@[site.pc as int];
    let id = site.addr_rd.id as int;
    lemma_pf_scalar_tag(se, plan, k);
    assert(se.contexts[t].coords.lane_id == t);
    assert(pf_eval_u64(&rc.l, rc.place, se.contexts[t], pf_eval_ctx(rc, g, t), file.rd@[id])
        == Some(pf_scalar_addr(rc, t, k)));
    reveal(PfSymFile::agrees);
}

/// A scalar store's thread, destination address, source word and ideal value.
pub ghost struct PfScalarValue {
    pub t: int,
    pub site: PfScalarStoreSite,
    pub ga: int,
    pub w: int,
    pub cut: Cut,
}

/// The hardware choice stream fixes the physical half. The ideal comes from the F32 source.
pub(super) proof fn lemma_pf_scalar_exec(se: PfStepEnv, a: CtaState, x: PfScalarValue) -> (b:
    CtaState)
    requires
        cta_state_shapes(a, se.contexts.len()),
        0 <= x.t < se.contexts.len(),
        a.pending_stores.len() == 0,
        a.pending_wgmmas.len() == 0,
        se.contexts.len() == 32,
        ({
            let th = a.threads[x.t];
            let s = x.site;
            &&& th.pc < se.lines.len()
            &&& se.lines[th.pc as int] == (FlatPtxLine::Inst {
                inst: KernelInst::StGlobalF32AsBf16 {
                    addr_rd: s.addr_rd,
                    tmp_h: s.tmp_h,
                    val_f: s.val_f,
                },
            })
            &&& s.tmp_h.id < th.h.len()
            &&& spec_current_rd(th, s.addr_rd) == Ok(x.ga)
            &&& spec_current_f(th, s.val_f) == Ok(x.w)
            &&& ideal_reg(
                th,
                IdealValues { regs: a.ideal_regs[x.t], words: a.global_ideal },
                s.val_f,
            ) == Some(x.cut)
            &&& 0 <= x.ga && x.ga + 2 <= 18446744073709551616 && x.ga % 2 == 0
            &&& exists|h: int| #[trigger]
                cvt_rn_bf16_f32(se.contexts[x.t].target_arch, x.w).allows(h)
        }),
    ensures
        pf_single_step(se, a, b, x.t),
        pf_write_frame(PfStepPair { pre: a, post: b }),
        b.pending_stores == a.pending_stores,
        b.global_ideal == a.global_ideal.insert(x.ga, x.cut),
        forall|u: int|
            0 <= u < 32 && u != x.t ==> (#[trigger] b.threads[u]) == a.threads[u] && b.events[u]
                == a.events[u],
        ({
            let t = x.t;
            let e = b.events[t][a.events[t].len() as int];
            &&& b.threads[t].pc == a.threads[t].pc + 1
            &&& b.threads[t].r == a.threads[t].r && b.threads[t].rd == a.threads[t].rd
            &&& b.threads[t].f == a.threads[t].f && b.threads[t].p == a.threads[t].p
            &&& (forall|z: int|
                z != x.ga && z != x.ga + 1 ==> (#[trigger] b.threads[t].mem.get(z))
                    == a.threads[t].mem.get(z))
            &&& b.events[t] == a.events[t].push(e) && valid_event_data(e)
            &&& e.is_write && e.addr == x.ga && e.width == 2
            &&& exists|h: int| #[trigger]
                cvt_rn_bf16_f32(se.contexts[t].target_arch, x.w).allows(h) && e.bytes
                    == pf_pair_bytes(h)
        }),
{
    let t = x.t;
    let th = a.threads[t];
    let ctx = se.contexts[t];
    let choices = cvt_rn_bf16_f32(ctx.target_arch, x.w);
    let h0 = choose|h: int| #[trigger] choices.allows(h);
    let chosen = spec_resolve_scalar(choices, (ctx.scalar_choices)(th.scalar_ordinal));
    let h = chosen->Ok_0;
    assert(chosen is Ok && choices.allows(h)) by {
        assert(choices is Finite && choices->Finite_0.contains(h0));
    }
    assert(0 <= h < 65536);
    let next = spec_with_pc(
        ThreadState {
            scalar_ordinal: th.scalar_ordinal + 1,
            h: th.h.update(x.site.tmp_h.id as int, Some(h)),
            mem: th.mem.insert(x.ga, h % 256).insert(x.ga + 1, h / 256),
            ..th
        },
        th.pc + 1,
    );
    let e = MemoryEvent {
        step_index: a.events[t].len(),
        pc: th.pc,
        is_write: true,
        addr: x.ga,
        width: 2,
        bytes: pf_pair_bytes(h),
    };
    let inst = se.lines[th.pc as int]->Inst_inst;
    assert(spec_step(se.lines, ctx, th) == StepOutcome::Next(next));
    assert(spec_step_mem_event(se.lines, ctx, th, a.events[t].len()) == Some(e));
    let gi = a.global_ideal.insert(x.ga, x.cut);
    assert(ideal_transfer(inst, th, IdealValues { regs: a.ideal_regs[t], words: a.global_ideal })
        == Some(IdealValues { regs: a.ideal_regs[t], words: gi }));
    let b = CtaState {
        threads: a.threads.update(t, next),
        events: a.events.update(t, a.events[t].push(e)),
        global_ideal: gi,
        ..a
    };
    assert(a.ideal_regs.update(t, a.ideal_regs[t]) =~= a.ideal_regs);
    assert(pf_single_step(se, a, b, t)) by {
        reveal(cta_step_single_thread);
        assert(cta_step_single_thread(
            &se.rc.s,
            &se.rc.l,
            &se.rc.inp,
            se.rc.place,
            se.lines,
            se.contexts,
            a,
            b,
            t,
        ));
        reveal(cta_step);
    }
    b
}

} // verus!
