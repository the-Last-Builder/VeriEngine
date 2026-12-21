//! Isolated `TmaStoreS2G`, `BulkCommitGroup`, and `BulkWaitGroup(0)` step proofs
//! supporting both 2D and 4D `Xor128B` `TmaEpiBox` epilogues.
use super::tma_epi_cvt::*;
use super::tma_epi_types::*;
use verikernel_model::effects::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::analysis::Cut;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::Storage;
use vstd::prelude::*;

verus! {

/// Bundled arguments for issuing one `TmaStoreS2G` on a `TmaEpiBox`.
pub ghost struct TmaStoreArgs {
    pub leader: int,
    pub map_id: u32,
    pub desc_rd: Reg64,
    pub coords_r: Seq<Reg32>,
    pub src_smem: Reg32,
    pub box_b: TmaEpiBox,
    pub coords_v: Seq<int>,
}

/// Bundled box geometry and logical cell data `(halves, ideals)` for `TmaEpiBox` reads/stores.
pub ghost struct TmaEpiBoxData {
    pub box_b: TmaEpiBox,
    pub halves: spec_fn(int, int) -> u16,
    pub ideals: spec_fn(int, int) -> Cut,
}

/// Complete SMEM content predicate for one `TmaEpiBox` before `TmaStoreS2G` / snapshot.
#[verifier::opaque]
pub open spec fn tma_epi_box_smem_ok(st: CtaState, d: TmaEpiBoxData) -> bool {
    forall|r: int, c: int|
        0 <= r < d.box_b.box_rows && 0 <= c < 64 ==> {
            let ma = #[trigger] d.box_b.cell_addr(r, c);
            let hv = (d.halves)(r, c);
            &&& st.smem.dom().contains(ma) && st.smem.dom().contains(ma + 1)
            &&& st.smem[ma] == (hv % 256) as int
            &&& st.smem[ma + 1] == (hv / 256) as int
            &&& smem_ideal_typed(Storage::Bf16, st.smem_ideal, ma) == Some((d.ideals)(r, c))
        }
}

/// Isolated `cta_step_single_thread` extraction for `TmaStoreS2G`.
pub proof fn lemma_cta_step_tma_store_s2g(
    ctx: TmaEpiCtx,
    pre: CtaState,
    post: CtaState,
    a: TmaStoreArgs,
)
    requires
        a.box_b.valid(),
        0 <= a.leader < ctx.contexts.len(),
        cta_state_shapes(pre, ctx.contexts.len()),
        cta_state_shapes(post, ctx.contexts.len()),
        pre.threads[a.leader].pc < ctx.lines.len(),
        (a.map_id as int) < ctx.l.tensor_maps@.len(),
        a.box_b.matches_map(ctx.l.tensor_maps@[a.map_id as int], a.coords_v),
        buffer_dtype_at(&ctx.s, ctx.l.tensor_maps@[a.map_id as int].buf_id as int) is Bf16,
        (ctx.lines[pre.threads[a.leader].pc as int] matches FlatPtxLine::Inst {
            inst: KernelInst::TmaStoreS2G { map_id, desc_rd, coords, src_smem },
        } && map_id == a.map_id && desc_rd == a.desc_rd && coords@ == a.coords_r && src_smem
            == a.src_smem),
        spec_current_r(pre.threads[a.leader], a.src_smem) == Ok(a.box_b.smem_base),
        a.coords_r.len() == a.coords_v.len(),
        forall|k: int|
            0 <= k < a.coords_r.len() ==> (spec_current_r(
                pre.threads[a.leader],
                #[trigger] a.coords_r[k],
            ) matches Ok(v) && tma_signed_coord(v) == a.coords_v[k]),
        cta_step_single_thread(
            &ctx.s,
            &ctx.l,
            &ctx.inp,
            ctx.place,
            ctx.lines,
            ctx.contexts,
            pre,
            post,
            a.leader,
        ),
    ensures
        post.threads[a.leader] == spec_with_pc(pre.threads[a.leader], pre.threads[a.leader].pc + 1),
        forall|u: int|
            0 <= u < ctx.contexts.len() && u != a.leader ==> post.threads[u] == pre.threads[u],
        post.pending_stores == pre.pending_stores.push(
            PendingTmaStore {
                issuer: a.leader as nat,
                issue_pc: pre.threads[a.leader].pc,
                map_id: a.map_id,
                smem_addr: a.box_b.smem_base,
                total_bytes: a.box_b.box_bytes() as nat,
                coords: a.coords_v,
                group_id: None,
                smem_read_done: false,
                snapshot_bytes: Seq::empty(),
                snapshot_ideals: Seq::empty(),
            },
        ),
        post.smem == pre.smem && post.smem_ideal == pre.smem_ideal && post.events == pre.events
            && post.global_ideal == pre.global_ideal && post.vclock == pre.vclock
            && post.tma_acquired == pre.tma_acquired && post.barriers == pre.barriers
            && post.next_bulk_group == pre.next_bulk_group && post.pending_loads
            == pre.pending_loads && post.pending_wgmmas == pre.pending_wgmmas,
{
    reveal(cta_step_single_thread);
    let m = ctx.l.tensor_maps@[a.map_id as int];
    lemma_tma_epi_global_pos(a.box_b, m, a.coords_v, 0);
    let th = pre.threads[a.leader];
    let cvals = Seq::new(
        a.coords_r.len(),
        |k: int| tma_signed_coord(spec_current_r(th, a.coords_r[k])->Ok_0),
    );
    assert(cvals =~= a.coords_v);
}

/// Existence / safety of `TmaStoreS2G` on a ready, readable, in-bounds `TmaEpiBox`.
pub proof fn lemma_cta_step_tma_store_s2g_exists(
    ctx: TmaEpiCtx,
    pre: CtaState,
    a: TmaStoreArgs,
    d: TmaEpiBoxData,
) -> (post: CtaState)
    requires
        a.box_b.valid(),
        d.box_b == a.box_b,
        0 <= a.leader < ctx.contexts.len(),
        cta_state_shapes(pre, ctx.contexts.len()),
        pre.threads[a.leader].pc < ctx.lines.len(),
        (a.map_id as int) < ctx.l.tensor_maps@.len(),
        ({
            let m = ctx.l.tensor_maps@[a.map_id as int];
            let sh = buffer_shape(&ctx.s, &ctx.inp, m.buf_id as int);
            &&& a.box_b.matches_map(m, a.coords_v)
            &&& buffer_dtype_at(&ctx.s, m.buf_id as int) is Bf16
            &&& tma_box_in_bounds(sh, a.coords_v, m.box_dims@, m.elem_strides@)
            &&& (forall|r: int, c: int|
                0 <= r < a.box_b.box_rows && 0 <= c < 64 ==> !protected_location(
                    &ctx.s,
                    m.buf_id as int,
                    a.box_b.global_pos(r, c),
                ))
        }),
        (ctx.lines[pre.threads[a.leader].pc as int] matches FlatPtxLine::Inst {
            inst: KernelInst::TmaStoreS2G { map_id, desc_rd, coords, src_smem },
        } && map_id == a.map_id && desc_rd == a.desc_rd && coords@ == a.coords_r && src_smem
            == a.src_smem),
        (spec_current_rd(pre.threads[a.leader], a.desc_rd) matches Ok(d_addr)
            && tma_param_holds_map(&ctx.l, ctx.contexts[a.leader], a.map_id, d_addr)),
        spec_current_r(pre.threads[a.leader], a.src_smem) == Ok(a.box_b.smem_base),
        a.coords_r.len() == a.coords_v.len(),
        forall|k: int|
            0 <= k < a.coords_r.len() ==> (spec_current_r(
                pre.threads[a.leader],
                #[trigger] a.coords_r[k],
            ) matches Ok(v) && tma_signed_coord(v) == a.coords_v[k]),
        smem_span_bound(&ctx.l, ctx.place, a.box_b.smem_base, a.box_b.box_bytes() as nat),
        smem_free_of_pending_loads(
            pre.pending_loads,
            a.box_b.smem_base,
            a.box_b.box_bytes() as nat,
        ),
        tma_epi_box_smem_ok(pre, d),
        forall|x: int|
            a.box_b.smem_base <= x < a.box_b.smem_base + a.box_b.box_bytes()
                ==> #[trigger] smem_byte_readable(
                pre.vclock[a.leader],
                pre.tma_acquired[a.leader],
                pre,
                x,
                true,
            ),
    ensures
        cta_step_single_thread(
            &ctx.s,
            &ctx.l,
            &ctx.inp,
            ctx.place,
            ctx.lines,
            ctx.contexts,
            pre,
            post,
            a.leader,
        ),
        cta_step(
            &ctx.s,
            &ctx.l,
            &ctx.inp,
            ctx.svc,
            ctx.c,
            ctx.place,
            ctx.lines,
            ctx.contexts,
            pre,
            post,
        ),
{
    reveal(cta_step_single_thread);
    reveal(cta_step);
    reveal(tma_epi_box_smem_ok);
    let m = ctx.l.tensor_maps@[a.map_id as int];
    let th = pre.threads[a.leader];
    lemma_tma_epi_global_pos(a.box_b, m, a.coords_v, 0);
    let cvals = Seq::new(
        a.coords_r.len(),
        |k: int| tma_signed_coord(spec_current_r(th, a.coords_r[k])->Ok_0),
    );
    assert(cvals =~= a.coords_v);
    assert forall|idx: int| 0 <= idx < a.box_b.box_elems() implies !protected_location(
        &ctx.s,
        m.buf_id as int,
        #[trigger] tma_global_pos(m.box_dims@, m.elem_strides@, cvals, idx),
    ) by {
        lemma_tma_epi_global_pos(a.box_b, m, a.coords_v, idx);
    }
    assert forall|k: int| 0 <= k < a.box_b.box_elems() implies {
        let phys = #[trigger] tma_swizzle_addr(a.box_b.smem_base + k * 2, m.swizzle);
        a.box_b.smem_base <= phys && phys + 2 <= a.box_b.smem_base + a.box_b.box_bytes()
            && smem_ideal_typed(Storage::Bf16, pre.smem_ideal, phys) is Some
    } by {
        let r = k / 64;
        let c = k % 64;
        lemma_tma_epi_cell_in_box(a.box_b, r, c);
        assert(a.box_b.cell_addr(r, c) == tma_swizzle_addr(a.box_b.smem_base + k * 2, m.swizzle));
    }
    let inst = match ctx.lines[th.pc as int] {
        FlatPtxLine::Inst { inst } => inst,
        _ => KernelInst::BulkCommitGroup,
    };
    let post = CtaState {
        threads: pre.threads.update(a.leader, spec_with_pc(th, th.pc + 1)),
        pending_stores: pre.pending_stores.push(
            PendingTmaStore {
                issuer: a.leader as nat,
                issue_pc: th.pc,
                map_id: a.map_id,
                smem_addr: a.box_b.smem_base,
                total_bytes: a.box_b.box_bytes() as nat,
                coords: cvals,
                group_id: None,
                smem_read_done: false,
                snapshot_bytes: Seq::empty(),
                snapshot_ideals: Seq::empty(),
            },
        ),
        wgmma_unfenced_r: mark_unfenced_r(pre.wgmma_unfenced_r, a.leader, inst),
        ..pre
    };
    assert(cta_state_shapes(post, ctx.contexts.len()));
    assert(wgmma_reg_hazard_free(pre.pending_wgmmas, a.leader, inst));
    assert(cta_step_single_thread(
        &ctx.s,
        &ctx.l,
        &ctx.inp,
        ctx.place,
        ctx.lines,
        ctx.contexts,
        pre,
        post,
        a.leader,
    ));
    post
}

/// Isolated `BulkCommitGroup` extraction and existence.
pub proof fn lemma_cta_step_bulk_commit(ctx: TmaEpiCtx, pre: CtaState, leader: int) -> (post:
    CtaState)
    requires
        0 <= leader < ctx.contexts.len(),
        cta_state_shapes(pre, ctx.contexts.len()),
        pre.threads[leader].pc < ctx.lines.len(),
        ctx.lines[pre.threads[leader].pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::BulkCommitGroup,
        }),
    ensures
        ({
            let gid = spec_thread_bulk_group(pre.next_bulk_group, leader as nat);
            &&& cta_step_single_thread(
                &ctx.s,
                &ctx.l,
                &ctx.inp,
                ctx.place,
                ctx.lines,
                ctx.contexts,
                pre,
                post,
                leader,
            )
            &&& cta_step(
                &ctx.s,
                &ctx.l,
                &ctx.inp,
                ctx.svc,
                ctx.c,
                ctx.place,
                ctx.lines,
                ctx.contexts,
                pre,
                post,
            )
            &&& (forall|p2: CtaState|
                cta_step_single_thread(
                    &ctx.s,
                    &ctx.l,
                    &ctx.inp,
                    ctx.place,
                    ctx.lines,
                    ctx.contexts,
                    pre,
                    p2,
                    leader,
                ) ==> p2 == post)
            &&& post.pending_stores.len() == pre.pending_stores.len()
            &&& (forall|i: int|
                0 <= i < pre.pending_stores.len() ==> post.pending_stores[i]
                    == if pre.pending_stores[i].issuer == leader as nat
                    && pre.pending_stores[i].group_id is None {
                    PendingTmaStore { group_id: Some(gid), ..pre.pending_stores[i] }
                } else {
                    pre.pending_stores[i]
                })
            &&& spec_thread_bulk_group(post.next_bulk_group, leader as nat) == gid + 1
            &&& post.threads[leader] == spec_with_pc(
                pre.threads[leader],
                pre.threads[leader].pc + 1,
            )
            &&& (forall|u: int|
                0 <= u < ctx.contexts.len() && u != leader ==> post.threads[u] == pre.threads[u])
            &&& post.smem == pre.smem && post.smem_ideal == pre.smem_ideal
            &&& post.events == pre.events && post.global_ideal == pre.global_ideal
        }),
{
    reveal(cta_step_single_thread);
    reveal(cta_step);
    reveal(spec_bulk_commit_stores);
    reveal(spec_thread_bulk_group);
    let gid = spec_thread_bulk_group(pre.next_bulk_group, leader as nat);
    let th = pre.threads[leader];
    let post = CtaState {
        threads: pre.threads.update(leader, spec_with_pc(th, th.pc + 1)),
        pending_stores: spec_bulk_commit_stores(pre.pending_stores, leader as nat, gid),
        next_bulk_group: pre.next_bulk_group.insert(leader as nat, gid + 1),
        ..pre
    };
    assert(cta_state_shapes(post, ctx.contexts.len()));
    assert(cta_step_single_thread(
        &ctx.s,
        &ctx.l,
        &ctx.inp,
        ctx.place,
        ctx.lines,
        ctx.contexts,
        pre,
        post,
        leader,
    ));
    assert(spec_step(ctx.lines, ctx.contexts[leader], th) is Faulted);
    post
}

/// Isolated `BulkWaitGroup { max_pending: 0, read_only: false }` extraction.
pub proof fn lemma_cta_step_bulk_wait_zero(
    ctx: TmaEpiCtx,
    pre: CtaState,
    post: CtaState,
    leader: int,
)
    requires
        0 <= leader < ctx.contexts.len(),
        cta_state_shapes(pre, ctx.contexts.len()),
        cta_state_shapes(post, ctx.contexts.len()),
        pre.threads[leader].pc < ctx.lines.len(),
        ctx.lines[pre.threads[leader].pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::BulkWaitGroup { max_pending: 0, read_only: false },
        }),
        cta_step_single_thread(
            &ctx.s,
            &ctx.l,
            &ctx.inp,
            ctx.place,
            ctx.lines,
            ctx.contexts,
            pre,
            post,
            leader,
        ),
    ensures
        forall|i: int|
            0 <= i < pre.pending_stores.len() && (#[trigger] pre.pending_stores[i]).issuer
                == leader as nat ==> match pre.pending_stores[i].group_id {
                Some(gid) => gid >= spec_thread_bulk_group(pre.next_bulk_group, leader as nat),
                None => true,
            },
        post.threads[leader] == spec_with_pc(pre.threads[leader], pre.threads[leader].pc + 1),
        forall|u: int|
            0 <= u < ctx.contexts.len() && u != leader ==> post.threads[u] == pre.threads[u],
        post.pending_stores == pre.pending_stores && post.events == pre.events && post.global_ideal
            == pre.global_ideal && post.smem == pre.smem && post.smem_ideal == pre.smem_ideal,
{
    reveal(cta_step_single_thread);
    let ng = spec_thread_bulk_group(pre.next_bulk_group, leader as nat);
    assert forall|i: int|
        0 <= i < pre.pending_stores.len() && (#[trigger] pre.pending_stores[i]).issuer
            == leader as nat implies match pre.pending_stores[i].group_id {
        Some(gid) => gid >= ng,
        None => true,
    } by {
        if let Some(gid) = pre.pending_stores[i].group_id {
            if gid < ng {
                assert(bulk_group_retired(pre.pending_stores, leader as nat, gid));
                assert(pre.pending_stores[i].group_id != Some(gid));
            }
        }
    }
}

/// Existence of `BulkWaitGroup { max_pending: 0, read_only: false }` once retired.
pub proof fn lemma_cta_step_bulk_wait_zero_exists(
    ctx: TmaEpiCtx,
    pre: CtaState,
    leader: int,
) -> (post: CtaState)
    requires
        0 <= leader < ctx.contexts.len(),
        cta_state_shapes(pre, ctx.contexts.len()),
        pre.threads[leader].pc < ctx.lines.len(),
        ctx.lines[pre.threads[leader].pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::BulkWaitGroup { max_pending: 0, read_only: false },
        }),
        forall|i: int|
            0 <= i < pre.pending_stores.len() ==> (#[trigger] pre.pending_stores[i]).issuer
                != leader as nat || pre.pending_stores[i].group_id is None,
    ensures
        cta_step_single_thread(
            &ctx.s,
            &ctx.l,
            &ctx.inp,
            ctx.place,
            ctx.lines,
            ctx.contexts,
            pre,
            post,
            leader,
        ),
        cta_step(
            &ctx.s,
            &ctx.l,
            &ctx.inp,
            ctx.svc,
            ctx.c,
            ctx.place,
            ctx.lines,
            ctx.contexts,
            pre,
            post,
        ),
{
    reveal(cta_step_single_thread);
    reveal(cta_step);
    let th = pre.threads[leader];
    let post = CtaState {
        threads: pre.threads.update(leader, spec_with_pc(th, th.pc + 1)),
        vclock: pre.vclock.update(leader, vclock_tick(pre.vclock[leader], leader)),
        ..pre
    };
    assert(cta_state_shapes(post, ctx.contexts.len()));
    assert(cta_step_single_thread(
        &ctx.s,
        &ctx.l,
        &ctx.inp,
        ctx.place,
        ctx.lines,
        ctx.contexts,
        pre,
        post,
        leader,
    ));
    post
}

} // verus!
