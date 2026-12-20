//! Construct a matrix load and recover its effects for any shaped warp successor.
use super::prefetch_inv_parts::*;
use super::prefetch_plan::*;
use super::prefetch_ring::*;
use super::prefetch_step_mma_addr::*;
use super::prefetch_step_mma_frame::*;
use super::prefetch_step_mma_sites::*;
use super::types::*;
use super::v_transpose_step::*;
use crate::tiled::pipeline::cta_mma_inv::*;
use crate::tiled::pipeline_ring::*;
use verikernel_model::fragments::*;
use verikernel_model::ir::*;
use verikernel_model::launch::placement;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::warp::matrix;
use verimath_model::analysis::*;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

spec fn matrix_packed(x: PfMmaCtx, ld: PfLdSite, t: int) -> Map<(u32, int), Cut> {
    let d = ld.dst_r4;
    let rows = pf_matrix_rows(x, ld);
    let old = x.pre.packed_regs[t];
    let dest =
        set![(d[0].id,0int),(d[0].id,1int),(d[1].id,0int),(d[1].id,1int),
        (d[2].id,0int),(d[2].id,1int),(d[3].id,0int),(d[3].id,1int)];
    Map::new(
        old.dom().union(dest),
        |k: (u32, int)|
            {
                if dest.contains(k) {
                    let i = if k.0 == d[0].id {
                        0int
                    } else if k.0 == d[1].id {
                        1int
                    } else if k.0 == d[2].id {
                        2int
                    } else {
                        3int
                    };
                    smem_ideal_typed(
                        Storage::Bf16,
                        x.pre.smem_ideal,
                        matrix::matrix_addr(rows, false, t, i, k.1),
                    )->Some_0
                } else {
                    old[k]
                }
            },
    )
}

proof fn lemma_packed(x: PfMmaCtx, ld: PfLdSite, t: int, i: int, h: int)
    requires
        pf_matrix_ready(x, ld),
        0 <= t < 32,
        0 <= i < 4,
        0 <= h < 2,
    ensures
        ({
            let ma = matrix::matrix_addr(pf_matrix_rows(x, ld), false, t, i, h);
            &&& smem_ideal_typed(Storage::Bf16, x.pre.smem_ideal, ma) is Some
            &&& matrix_packed(x, ld, t).get((ld.dst_r4[i].id, h)) == smem_ideal_typed(
                Storage::Bf16,
                x.pre.smem_ideal,
                ma,
            )
        }),
{
    assert(pf_matrix_cell(x, ld, t, i, h));
    let d = ld.dst_r4;
    let id = d[i].id;
    assert((if id == d[0].id {
        0int
    } else if id == d[1].id {
        1int
    } else if id == d[2].id {
        2int
    } else {
        3int
    }) == i);
}

pub(super) proof fn lemma_load_exists(x: PfMmaCtx, plan: &PrefetchPlan, ld: PfLdSite) -> (post:
    CtaState)
    requires
        x.ready(plan),
        pf_matrix_ready(x, ld),
    ensures
        cta_state_shapes(post, 32),
        x.step(post),
{
    hide(matrix::loaded);
    let rc = x.se.rc;
    let pre = x.pre;
    let ws = mma_warp0_ws(pre);
    let rows = pf_matrix_rows(x, ld);
    let vc = vclock_join_range(pre.vclock, 0, 32, 32);
    let acq = tma_acq_join_range(pre.tma_acquired, 0, 32);
    lemma_vclock_join_ge(pre.vclock, 0, 32, 32, 0, 0);
    let clk = vc[0] + 1;
    let next = vc.update(0, clk);
    let d = ld.dst_r4;
    let post = CtaState {
        threads: Seq::new(
            32,
            |t: int| matrix::loaded(ws.threads[t], smem_halves(pre.smem), rows, d, false, t),
        ),
        packed_regs: Seq::new(32, |t: int| matrix_packed(x, ld, t)),
        smem_last_reads: record_smem_reads_rows(pre.smem_last_reads, int_seq_set(rows), 0, clk),
        vclock: Seq::new(32, |_: int| next),
        tma_acquired: Seq::new(32, |_: int| acq),
        ..pre
    };
    assert forall|t: int, i: int, h: int| 0 <= t < 32 && 0 <= i < 4 && 0 <= h < 2 implies {
        let ma = #[trigger] matrix::matrix_addr(rows, false, t, i, h);
        &&& smem_ideal_typed(Storage::Bf16, pre.smem_ideal, ma) is Some
        &&& post.packed_regs[t].get((d[i].id, h)) == smem_ideal_typed(
            Storage::Bf16,
            pre.smem_ideal,
            ma,
        )
    } by {
        lemma_packed(x, ld, t, i, h);
    }
    assert forall|t: int, k: (u32, int)|
        0 <= t < 32 && k.0 != d[0].id && k.0 != d[1].id && k.0 != d[2].id && k.0
            != d[3].id implies (#[trigger] post.packed_regs[t].get(k)) == pre.packed_regs[t].get(
        k,
    ) by {}
    assert(post.threads.subrange(0, 32) =~= post.threads);
    assert(ws.threads =~= pre.threads);
    assert(post.vclock =~= Seq::new(
        32,
        |t: int|
            if 0 <= t < 32 {
                next
            } else {
                pre.vclock[t]
            },
    ));
    assert(post.tma_acquired =~= Seq::new(
        32,
        |t: int|
            if 0 <= t < 32 {
                acq
            } else {
                pre.tma_acquired[t]
            },
    ));
    assert(exists|rid: u32|
        match #[trigger] placement::general_binding(&rc.l, rc.place, rid) {
            Some(ar) => matrix::valid_rows(ar, ws, ld.addr_r),
            None => false,
        }) by {
        assert(placement::general_binding(&rc.l, rc.place, rc.lay.arena_region) is Some);
    }
    reveal(cta_step_warp);
    post
}

pub(super) open spec fn pf_load_frame(x: PfMmaCtx, post: CtaState, ld: PfLdSite) -> bool {
    let pre = x.pre;
    let d = ld.dst_r4;
    &&& pf_warp_frame(x, post)
    &&& post.smem_last_reads == record_smem_reads_rows(
        pre.smem_last_reads,
        int_seq_set(pf_matrix_rows(x, ld)),
        0,
        post.vclock[0][0],
    )
    &&& post.ideal_regs == pre.ideal_regs
    &&& (forall|t: int|
        0 <= t < 32 ==> {
            let th = #[trigger] post.threads[t];
            &&& th.f == pre.threads[t].f && th.rd == pre.threads[t].rd && th.p == pre.threads[t].p
            &&& th.r.len() == pre.threads[t].r.len()
            &&& (forall|k: int|
                0 <= k < th.r.len() && k != d[0].id && k != d[1].id && k != d[2].id && k != d[3].id
                    ==> #[trigger] th.r[k] == pre.threads[t].r[k])
            &&& (forall|k: (u32, int)|
                k.0 != d[0].id && k.0 != d[1].id && k.0 != d[2].id && k.0 != d[3].id ==> (
                #[trigger] post.packed_regs[t].get(k)) == pre.packed_regs[t].get(k))
        })
}

proof fn lemma_loaded_frame(x: PfMmaCtx, ld: PfLdSite, t: int)
    requires
        pf_matrix_ready(x, ld),
        0 <= t < 32,
    ensures
        ({
            let th = mma_warp0_ws(x.pre).threads[t];
            let d = ld.dst_r4;
            let out = matrix::loaded(
                th,
                smem_halves(x.pre.smem),
                pf_matrix_rows(x, ld),
                d,
                false,
                t,
            );
            &&& out.pc == th.pc + 1 && out.mem == th.mem && out.f == th.f && out.rd == th.rd
                && out.p == th.p
            &&& out.r.len() == th.r.len()
            &&& (forall|k: int|
                0 <= k < th.r.len() && k != d[0].id && k != d[1].id && k != d[2].id && k != d[3].id
                    ==> #[trigger] out.r[k] == th.r[k])
        }),
{
    assert(ld.dst_r4[0].id < mma_warp0_ws(x.pre).threads[t].r.len());
}

pub(super) proof fn lemma_load_frame(x: PfMmaCtx, plan: &PrefetchPlan, ld: PfLdSite, post: CtaState)
    requires
        x.ready(plan),
        pf_matrix_ready(x, ld),
        cta_state_shapes(post, 32),
        x.step(post),
    ensures
        pf_load_frame(x, post, ld),
{
    hide(matrix::loaded);
    let pre = x.pre;
    let ws = mma_warp0_ws(pre);
    let rows = pf_matrix_rows(x, ld);
    let vc = vclock_join_range(pre.vclock, 0, 32, 32);
    lemma_vclock_join_ge(pre.vclock, 0, 32, 32, 0, 0);
    reveal(cta_step_warp);
    assert(post.threads.subrange(0, 32) =~= post.threads);
    assert(ws.threads =~= pre.threads);
    assert forall|t: int| 0 <= t < 32 implies #[trigger] post.ideal_regs[t]
        == pre.ideal_regs[t] by {
        assert(post.threads.subrange(0, 32)[t] == post.threads[t]);
        assert(post.threads[t] == matrix::loaded(
            ws.threads[t],
            smem_halves(pre.smem),
            rows,
            ld.dst_r4,
            false,
            t,
        ));
    }
    assert(post.ideal_regs =~= pre.ideal_regs);
    assert forall|u: int, r: int| 0 <= u < 32 && 0 <= r < 32 implies post.vclock[u][r]
        >= pre.vclock[u][r] by {
        lemma_vclock_join_ge(pre.vclock, 0, 32, 32, u, r);
    }
    assert forall|u: int, mb: int, ep: nat|
        0 <= u < 32 && tma_has_acquired(pre.tma_acquired[u], mb, ep) implies tma_has_acquired(
        post.tma_acquired[u],
        mb,
        ep,
    ) by {
        lemma_tma_acq_join_ge(pre.tma_acquired, 0, 32, u, mb, ep);
    }
    let d = ld.dst_r4;
    assert forall|t: int| 0 <= t < 32 implies {
        let th = #[trigger] post.threads[t];
        &&& th.pc == x.pc() + 1 && th.mem == pre.threads[t].mem
        &&& th.f == pre.threads[t].f && th.rd == pre.threads[t].rd && th.p == pre.threads[t].p
        &&& th.r.len() == pre.threads[t].r.len()
        &&& (forall|k: int|
            0 <= k < th.r.len() && k != d[0].id && k != d[1].id && k != d[2].id && k != d[3].id
                ==> #[trigger] th.r[k] == pre.threads[t].r[k])
    } by {
        lemma_loaded_frame(x, ld, t);
        assert(pre.threads[t].pc == x.pc());
    }
}

pub(super) open spec fn pf_fragment(
    rc: PfRingCtx,
    k: nat,
    post: CtaState,
    ld: PfLdSite,
    ks: int,
    pi: int,
) -> bool {
    forall|t: int, i: int, h: int|
        #![trigger pf_ld_frag_cell(rc,k,ks,pi,t,i,h)]
        #![trigger post.packed_regs[t].get((ld.dst_r4[i].id,h))]
        0 <= t < 32 && 0 <= i < 4 && 0 <= h < 2 ==> {
            let (bits, ideal) = pf_ld_frag_cell(rc, k, ks, pi, t, i, h);
            &&& (spec_current_r(post.threads[t], ld.dst_r4[i]) matches Ok(w) && 0 <= w <= u32::MAX
                && bf16_half(w as u32, h) as int == bits)
            &&& post.packed_regs[t].get((ld.dst_r4[i].id, h)) == Some(ideal)
        }
}

pub(super) proof fn lemma_load_fragment(
    x: PfMmaCtx,
    plan: &PrefetchPlan,
    ld: PfLdSite,
    post: CtaState,
)
    requires
        x.ready(plan),
        pf_matrix_ready(x, ld),
        cta_state_shapes(post, 32),
        x.step(post),
    ensures
        pf_fragment(
            x.se.rc,
            x.g.ring.cons_k,
            post,
            ld,
            ld.ks as int,
            ld.panel as int + if ld.is_b {
                2int
            } else {
                0int
            },
        ),
{
    hide(pf_ld_frag_cell);
    let se = x.se;
    let rc = se.rc;
    let rid = rc.lay.arena_region;
    let ar = placement::general_binding(&rc.l, rc.place, rid)->Some_0;
    let ctx = TransposeWarpCtx {
        l: rc.l,
        svc: se.svc,
        c: se.c,
        place: rc.place,
        lines: se.lines,
        contexts: se.contexts,
        g: 0,
        rid_v: rid,
        rid_vt: rid,
        range_v: ar,
        range_vt: ar,
    };
    let rows = pf_matrix_rows(x, ld);
    let args = LdMatrixStepArgs {
        pre: x.pre,
        post,
        pc: x.pc(),
        dst_r4: ld.dst_r4,
        addr_r: ld.addr_r,
        trans: false,
        row_addrs: rows,
    };
    lemma_cta_step_ldmatrix(ctx, args);
    let pi = ld.panel as int + if ld.is_b {
        2int
    } else {
        0int
    };
    assert forall|t: int, i: int, h: int|
        #![trigger post.packed_regs[t].get((ld.dst_r4[i].id,h))]
        #![trigger pf_ld_frag_cell(rc,x.g.ring.cons_k,ld.ks as int,pi,t,i,h)]
        0 <= t < 32 && 0 <= i < 4 && 0 <= h < 2 implies {
        let (bits, ideal) = pf_ld_frag_cell(rc, x.g.ring.cons_k, ld.ks as int, pi, t, i, h);
        &&& (spec_current_r(post.threads[t], ld.dst_r4[i]) matches Ok(w) && 0 <= w <= u32::MAX
            && bf16_half(w as u32, h) as int == bits)
        &&& post.packed_regs[t].get((ld.dst_r4[i].id, h)) == Some(ideal)
    } by {
        assert(pf_matrix_cell(x, ld, t, i, h));
        assert(smem_halves(x.pre.smem).dom().contains(matrix::matrix_addr(rows, false, t, i, h)));
    }
}

} // verus!
