//! Model-level elected `TmaStoreS2G` issue lemma at thread `128`, isolated from `WgPlan`.
use super::epi_geom::*;
use crate::tiled::pipeline::ring_layout::*;
use verikernel_model::ir::*;
use verikernel_model::launch::placement::{self, Placement};
use verikernel_model::launch::{CoreLaunch, CoreParamKind};
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::{Access, OpSpec, Storage};
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// Bundled context for TMA S2G store issue / read / retire lemmas (`<= 5` args).
pub ghost struct WgS2gCtx {
    pub s: OpSpec,
    pub l: CoreLaunch,
    pub inp: InputState,
    pub place: Placement,
    pub lines: Seq<FlatPtxLine>,
    pub members: Seq<ThreadContext>,
    pub region_id: u32,
    pub map_id: u32,
    pub param_id: u32,
    pub geom: WgEpiGeom,
}

/// Existence and determinism of elected `TmaStoreS2G` issue by thread `t == 128`.
pub proof fn lemma_epi_tma_store_step(
    sc: WgS2gCtx,
    pre: CtaState,
    desc_rd: Reg64,
    coords: Seq<Reg32>,
    src_smem: Reg32,
) -> (post: CtaState)
    requires
        sc.geom.valid(),
        cta_state_shapes(pre, sc.members.len()),
        128 < sc.members.len(),
        pre.threads[128].pc < sc.lines.len(),
        sc.lines[pre.threads[128].pc as int] matches FlatPtxLine::Inst {
            inst: KernelInst::TmaStoreS2G { map_id, desc_rd: dr, coords: cr, src_smem: ss },
        } && map_id == sc.map_id && dr == desc_rd && cr@ == coords && ss == src_smem,
        coords.len() == 2,
        wgmma_reg_hazard_free(
            pre.pending_wgmmas,
            128,
            sc.lines[pre.threads[128].pc as int]->Inst_inst,
        ),
        (sc.map_id as int) < sc.l.tensor_maps@.len(),
        (sc.param_id as int) < sc.l.params@.len() && sc.l.params@[sc.param_id as int].kind == (
        CoreParamKind::TensorMap { map_id: sc.map_id }),
        sc.members[128].params_u64.dom().contains(sc.param_id),
        spec_current_rd(pre.threads[128], desc_rd) == Ok(
            sc.members[128].params_u64[sc.param_id] as int,
        ),
        spec_current_r(pre.threads[128], src_smem) == Ok(sc.geom.epi_base),
        spec_current_r(pre.threads[128], coords[0]) is Ok && spec_current_r(
            pre.threads[128],
            coords[1],
        ) is Ok,
        ({
            let m = sc.l.tensor_maps@[sc.map_id as int];
            let sh = buffer_shape(&sc.s, &sc.inp, m.buf_id as int);
            let c0 = spec_current_r(pre.threads[128], coords[0])->Ok_0;
            let c1 = spec_current_r(pre.threads[128], coords[1])->Ok_0;
            &&& buffer_dtype_at(&sc.s, m.buf_id as int) == Storage::Bf16
            &&& (m.buf_id as int) < sc.s.domain.buffers@.len()
            &&& (match access_at(&sc.s, m.buf_id as int) {
                Some(Access::Out) | Some(Access::InOut) => true,
                _ => false,
            })
            &&& !null_slot_protected_at(&sc.s, m.buf_id as int)
            &&& m.swizzle == sc.geom.sw
            &&& m.box_dims@ =~= seq![sc.geom.tile_n as u32, sc.geom.tile_m() as u32]
            &&& m.elem_strides@ =~= seq![1u32, 1u32]
            &&& sh.len() == 2
            &&& 0 <= c0 && c0 + sc.geom.tile_n <= sh[1] && c0 < 2147483648
            &&& 0 <= c1 && c1 + sc.geom.tile_m() <= sh[0] && c1 < 2147483648
        }),
        placement::general_binding(&sc.l, sc.place, sc.region_id) matches Some(range) && range.base
            <= sc.geom.epi_base && sc.geom.epi_base + sc.geom.epi_bytes() <= range.base
            + range.bytes,
        smem_free_of_pending_loads(pre.pending_loads, sc.geom.epi_base, sc.geom.epi_bytes() as nat),
        forall|a: int|
            sc.geom.epi_base <= a < sc.geom.epi_base + sc.geom.epi_bytes()
                ==> #[trigger] smem_byte_readable(
                pre.vclock[128],
                pre.tma_acquired[128],
                pre,
                a,
                true,
            ),
        forall|row: int, col: int|
            0 <= row < sc.geom.tile_m() && 0 <= col < sc.geom.tile_n ==> smem_ideal_typed(
                Storage::Bf16,
                pre.smem_ideal,
                #[trigger] sc.geom.elem_phys(row, col),
            ) is Some,
    ensures
        cta_step_single_thread(
            &sc.s,
            &sc.l,
            &sc.inp,
            sc.place,
            sc.lines,
            sc.members,
            pre,
            post,
            128,
        ),
        forall|p2: CtaState| #[trigger]
            cta_step_single_thread(
                &sc.s,
                &sc.l,
                &sc.inp,
                sc.place,
                sc.lines,
                sc.members,
                pre,
                p2,
                128,
            ) ==> p2 == post,
        post == (CtaState {
            threads: pre.threads.update(
                128,
                spec_with_pc(pre.threads[128], pre.threads[128].pc + 1),
            ),
            pending_stores: pre.pending_stores.push(
                PendingTmaStore {
                    issuer: 128nat,
                    issue_pc: pre.threads[128].pc,
                    map_id: sc.map_id,
                    smem_addr: sc.geom.epi_base,
                    total_bytes: sc.geom.epi_bytes() as nat,
                    coords: seq![
                        spec_current_r(pre.threads[128], coords[0])->Ok_0,
                        spec_current_r(pre.threads[128], coords[1])->Ok_0,
                    ],
                    group_id: None,
                    smem_read_done: false,
                    snapshot_bytes: Seq::empty(),
                    snapshot_ideals: Seq::empty(),
                },
            ),
            wgmma_unfenced_r: post.wgmma_unfenced_r,
            ..pre
        }),
        post.wgmma_unfenced_r.len() == pre.wgmma_unfenced_r.len(),
        post.pending_stores == pre.pending_stores.push(
            PendingTmaStore {
                issuer: 128nat,
                issue_pc: pre.threads[128].pc,
                map_id: sc.map_id,
                smem_addr: sc.geom.epi_base,
                total_bytes: sc.geom.epi_bytes() as nat,
                coords: seq![
                    spec_current_r(pre.threads[128], coords[0])->Ok_0,
                    spec_current_r(pre.threads[128], coords[1])->Ok_0,
                ],
                group_id: None,
                smem_read_done: false,
                snapshot_bytes: Seq::empty(),
                snapshot_ideals: Seq::empty(),
            },
        ),
        post.threads == pre.threads.update(
            128,
            spec_with_pc(pre.threads[128], pre.threads[128].pc + 1),
        ),
{
    let th = pre.threads[128];
    let c0 = spec_current_r(th, coords[0])->Ok_0;
    let c1 = spec_current_r(th, coords[1])->Ok_0;
    let cvals = seq![c0, c1];
    let m = sc.l.tensor_maps@[sc.map_id as int];
    lemma_tma_box_2d_3d(false, sc.geom.tile_m() as u32, sc.geom.tile_n as u32, 0, c1, c0, 0, 0);
    assert(tma_box_elements(m.box_dims@, m.elem_strides@) == (sc.geom.tile_m() as nat) * (
    sc.geom.tile_n as nat));
    assert(tma_box_bytes(Storage::Bf16, m.box_dims@, m.elem_strides@)
        == sc.geom.epi_bytes() as nat);
    let elems = tma_box_elements(m.box_dims@, m.elem_strides@);
    assert forall|k: int| 0 <= k < elems implies {
        let phys = #[trigger] tma_swizzle_addr(sc.geom.epi_base + k * 2, m.swizzle);
        sc.geom.epi_base <= phys && phys + 2 <= sc.geom.epi_base + sc.geom.epi_bytes()
            && smem_ideal_typed(Storage::Bf16, pre.smem_ideal, phys) is Some
    } by {
        let (row, col) = lemma_epi_linear_elem(sc.geom, k);
        assert(sc.geom.elem_phys(row, col) == tma_swizzle_addr(
            sc.geom.epi_base + k * 2,
            m.swizzle,
        ));
    }
    let inst = sc.lines[th.pc as int]->Inst_inst;
    let post = CtaState {
        threads: pre.threads.update(128, spec_with_pc(th, th.pc + 1)),
        pending_stores: pre.pending_stores.push(
            PendingTmaStore {
                issuer: 128nat,
                issue_pc: th.pc,
                map_id: sc.map_id,
                smem_addr: sc.geom.epi_base,
                total_bytes: sc.geom.epi_bytes() as nat,
                coords: cvals,
                group_id: None,
                smem_read_done: false,
                snapshot_bytes: Seq::empty(),
                snapshot_ideals: Seq::empty(),
            },
        ),
        wgmma_unfenced_r: mark_unfenced_r(pre.wgmma_unfenced_r, 128, inst),
        ..pre
    };
    assert(tma_param_holds_map(
        &sc.l,
        sc.members[128],
        sc.map_id,
        sc.members[128].params_u64[sc.param_id] as int,
    ));
    assert(cvals =~= Seq::new(
        coords.len(),
        |k: int| tma_signed_coord(spec_current_r(th, coords[k])->Ok_0),
    ));
    let sh = buffer_shape(&sc.s, &sc.inp, m.buf_id as int);
    assert(tma_box_in_bounds(sh, cvals, m.box_dims@, m.elem_strides@)) by {
        assert forall|d: int| 0 <= d < 2 implies {
            let cnt = tma_axis_count(m.box_dims@[d], m.elem_strides@[d]) as int;
            &&& cnt >= 1
            &&& 0 <= #[trigger] cvals[d]
            &&& cvals[d] + (cnt - 1) * (m.elem_strides@[d] as int) < sh[1 - d]
        } by {
            if d == 0 {
                let b0 = m.box_dims@[0];
                assert(b0 == sc.geom.tile_n as u32 && m.elem_strides@[0] == 1u32);
                assert(b0 as int == sc.geom.tile_n);
                lemma_div_basics_2(b0 as int);
                assert(tma_axis_count(b0, 1u32) == sc.geom.tile_n as nat);
                assert(cvals[0] == c0 && 1 - d == 1 && (sc.geom.tile_n - 1) * 1 == sc.geom.tile_n
                    - 1);
            } else {
                let b1 = m.box_dims@[1];
                assert(0 < sc.geom.tile_m() <= 1024);
                assert(b1 == sc.geom.tile_m() as u32 && m.elem_strides@[1] == 1u32);
                assert(b1 as int == sc.geom.tile_m());
                lemma_div_basics_2(b1 as int);
                assert(tma_axis_count(b1, 1u32) == sc.geom.tile_m() as nat);
                assert(cvals[1] == c1 && 1 - d == 0 && (sc.geom.tile_m() - 1) * 1
                    == sc.geom.tile_m() - 1);
            }
        }
    }
    assert forall|idx: int| 0 <= idx < elems implies !protected_location(
        &sc.s,
        m.buf_id as int,
        #[trigger] tma_global_pos(m.box_dims@, m.elem_strides@, cvals, idx),
    ) by {}
    assert(smem_span_bound(&sc.l, sc.place, sc.geom.epi_base, sc.geom.epi_bytes() as nat)) by {
        assert(placement::general_binding(&sc.l, sc.place, sc.region_id) is Some);
    }
    assert(sc.geom.epi_base % (tma_swizzle_align(m.swizzle) as int) == 0);
    assert(cta_step_single_thread(
        &sc.s,
        &sc.l,
        &sc.inp,
        sc.place,
        sc.lines,
        sc.members,
        pre,
        post,
        128,
    )) by {
        reveal(cta_step_single_thread);
    }
    assert forall|p2: CtaState| #[trigger]
        cta_step_single_thread(
            &sc.s,
            &sc.l,
            &sc.inp,
            sc.place,
            sc.lines,
            sc.members,
            pre,
            p2,
            128,
        ) implies p2 == post by {
        reveal(cta_step_single_thread);
    }
    post
}

} // verus!
