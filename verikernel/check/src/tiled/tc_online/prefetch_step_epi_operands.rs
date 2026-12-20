//! Descriptor, box geometry and coordinate operands of the leader store.
use super::prefetch_inv::*;
use super::prefetch_layout::*;
use super::prefetch_plan::*;
use super::prefetch_plan_body::*;
use super::prefetch_plan_valid::*;
use super::prefetch_ring::*;
use super::prefetch_ring_init::*;
use super::prefetch_step_epi_box::*;
use super::prefetch_step_epi_frame::*;
use super::prefetch_step_epi_geometry::*;
use super::prefetch_step_epi_stores::*;
use super::prefetch_step_frame::*;
use super::prefetch_sym::*;
use super::prefetch_sym_file::*;
use super::tma_epi_store::*;
use verikernel_model::effects::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use vstd::prelude::*;

verus! {

pub(super) open spec fn pf_store_regs_ok(p: &KernelProgram, line: FlatPtxLine) -> bool {
    match line {
        FlatPtxLine::Inst {
            inst: KernelInst::TmaStoreS2G { desc_rd, src_smem, coords, .. },
        } => desc_rd.id < p.reg_rd_count && src_smem.id < p.reg_r_count
            && verikernel_model::machine::spec_r_slice_ok(coords@, p),
        _ => true,
    }
}

pub(super) open spec fn pf_store_site(plan: &PrefetchPlan, k: int) -> PfTmaStoreSite {
    plan.flavor->WgmmaTmaEpi_epi_store_sites@[k]
}

pub(super) open spec fn pf_store_args(rc: PfRingCtx, site: PfTmaStoreSite, k: int) -> TmaStoreArgs {
    TmaStoreArgs {
        leader: 0,
        map_id: rc.lay.c_map_id,
        desc_rd: site.desc_rd,
        src_smem: site.src_smem,
        box_b: pf_box(rc, k),
        coords_r: seq![site.n_coord, site.m_coord],
        coords_v: seq![pf_col(rc, 64 * k), pf_row(rc, 0)],
    }
}

pub(super) open spec fn pf_store_line(line: FlatPtxLine, a: TmaStoreArgs) -> bool {
    line matches FlatPtxLine::Inst {
        inst: KernelInst::TmaStoreS2G { map_id, desc_rd, coords, src_smem },
    } && map_id == a.map_id && desc_rd == a.desc_rd && coords@ == a.coords_r && src_smem
        == a.src_smem
}

pub(super) proof fn lemma_pf_store_shape(rc: PfRingCtx, k: int)
    requires
        pf_ring_ctx_ok(rc),
        rc.lay.is_tma_epi(),
        0 <= k < rc.lay.n_blks,
    ensures
        ({
            let m = rc.l.tensor_maps@[rc.lay.c_map_id as int];
            let sh = buffer_shape(&rc.s, &rc.inp, m.buf_id as int);
            &&& tma_box_in_bounds(
                sh,
                seq![pf_col(rc, 64 * k), pf_row(rc, 0)],
                m.box_dims@,
                m.elem_strides@,
            )
            &&& forall|r: int, c: int|
                0 <= r < 64 && 0 <= c < 64 ==> !protected_location(
                    &rc.s,
                    m.buf_id as int,
                    #[trigger] pf_box(rc, k).global_pos(r, c),
                )
        }),
{
    lemma_pf_box_layout(rc, k);
    lemma_pf_output_layout(rc);
    reveal(PrefetchLayout::valid);
    let m = rc.l.tensor_maps@[rc.lay.c_map_id as int];
    let sh = buffer_shape(&rc.s, &rc.inp, m.buf_id as int);
    let coords = seq![pf_col(rc, 64 * k), pf_row(rc, 0)];
    assert forall|d: int| 0 <= d < 2 implies {
        let cnt = tma_axis_count(m.box_dims@[d], m.elem_strides@[d]) as int;
        cnt >= 1 && 0 <= #[trigger] coords[d] && coords[d] + (cnt - 1) * (m.elem_strides@[d] as int)
            < sh[1 - d]
    } by {
        if d == 0 {
            assert(m.box_dims@[0] == 64);
        } else {
            assert(d == 1 && m.box_dims@[1] == 64);
        }
        assert(m.elem_strides@[d] == 1);
    }
}

proof fn lemma_pf_store_values(rc: PfRingCtx, k: int)
    requires
        pf_ring_ctx_ok(rc),
        rc.lay.is_tma_epi(),
        0 <= k < rc.lay.n_blks,
    ensures
        ({
            let lay = rc.lay;
            &&& rc.ctx0.params_u64.dom().contains(lay.c_param_id)
            &&& tma_param_holds_map(
                &rc.l,
                rc.ctx0,
                lay.c_map_id,
                rc.ctx0.params_u64[lay.c_param_id] as int,
            )
            &&& 0 <= pf_col(rc, 64 * k) < 2147483648 && 0 <= pf_row(rc, 0) < 2147483648
            &&& 64 * k < 4294967296 && lay.epi_off + k * 8192 < 4294967296
            &&& pf_reg_base_opt(&rc.l, rc.place, lay.arena_region) == Some(
                pf_reg_base(&rc.l, rc.place, lay.arena_region),
            )
        }),
{
    lemma_pf_output_layout(rc);
    lemma_pf_regions_disjoint(&rc.s, &rc.l, &rc.cs, rc.place, rc.lay);
    reveal(PrefetchLayout::valid);
    reveal(binding);
    assert(rc.l.params@[rc.lay.c_param_id as int].kind == CoreParamKind::TensorMap {
        map_id: rc.lay.c_map_id,
    });
}

pub(super) proof fn lemma_pf_store_operands(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    a: CtaState,
    k: int,
)
    requires
        pf_epi_entry(se, p, plan, g, a, 0),
        plan.flavor is WgmmaTmaEpi,
        0 <= k < plan.lay.n_blks,
        a.threads[0].pc == pf_store_site(plan, k).pc,
        pf_store_regs_ok(p, se.lines[a.threads[0].pc as int]),
    ensures
        ({
            let th = a.threads[0];
            let args = pf_store_args(se.rc, pf_store_site(plan, k), k);
            &&& pf_store_line(se.lines[th.pc as int], args)
            &&& pf_sym_subsumes(plan.sym_at@[th.pc as int], plan.sym_at@[th.pc as int + 1])
            &&& (spec_current_rd(th, args.desc_rd) matches Ok(d) && tma_param_holds_map(
                &se.rc.l,
                se.contexts[0],
                args.map_id,
                d,
            ))
            &&& spec_current_r(th, args.src_smem) == Ok(args.box_b.smem_base)
            &&& forall|i: int|
                0 <= i < args.coords_r.len() ==> (spec_current_r(
                    th,
                    #[trigger] args.coords_r[i],
                ) matches Ok(v) && tma_signed_coord(v) == args.coords_v[i])
        }),
{
    let rc = se.rc;
    let site = pf_store_site(plan, k);
    let th = a.threads[0];
    let sym = plan.sym_at@[th.pc as int];
    let args = pf_store_args(rc, site, k);
    let lay = rc.lay;
    lemma_pf_epi_entry(se, p, plan, g, a, 0);
    lemma_pf_box_layout(rc, k);
    lemma_pf_store_values(rc, k);
    assert(pf_sym_dims_ok(sym, p)) by {
        reveal(PrefetchPlan::geo_valid);
    }
    assert(pf_store_line(se.lines[th.pc as int], args) && pf_sym_subsumes(
        sym,
        plan.sym_at@[th.pc as int + 1],
    ) && sym.rd@[site.desc_rd.id as int] == (PfSymU64::TmaDesc {
        param_id: lay.c_param_id,
        map_id: lay.c_map_id,
    }) && sym.r@[site.n_coord.id as int] == (PfSymU32::NBasePlus {
        tile_n: lay.tile_n,
        off: (64 * k) as u32,
    }) && sym.r@[site.m_coord.id as int] == PfSymU32::MBase(lay.tile_m)
        && sym.r@[site.src_smem.id as int] == (PfSymU32::SmemAddr {
        region: lay.arena_region,
        slot_kind: 0,
        stride: 0,
        off: (lay.epi_off + k * 8192) as u32,
    })) by {
        reveal(pf_epi_valid);
    }
    assert(args.coords_r[0] == site.n_coord && args.coords_r[1] == site.m_coord);
    assert(site.m_coord.id < sym.r@.len() && site.n_coord.id < sym.r@.len());
    lemma_pf_sym_extract(se, plan, g, a, 0);
    reveal(PfSymFile::agrees);
    assert(spec_current_r(th, site.m_coord) == Ok(pf_row(rc, 0)) && spec_current_r(th, site.n_coord)
        == Ok(pf_col(rc, 64 * k)));
    assert forall|i: int| 0 <= i < args.coords_r.len() implies (spec_current_r(
        th,
        #[trigger] args.coords_r[i],
    ) matches Ok(v) && tma_signed_coord(v) == args.coords_v[i]) by {
        if i != 0 {
            assert(i == 1);
        }
    }
}

} // verus!
