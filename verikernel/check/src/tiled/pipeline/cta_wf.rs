//! Unconditional preservation of per-thread `spec_state_well_formed` and
//! pending WGMMA result-word bounds across every `cta_step` transition.
use crate::model_proofs::operational_state::*;
use crate::model_proofs::operational_step::*;
use verikernel_model::ir::*;
use verikernel_model::launch::placement::Placement;
use verikernel_model::launch::*;
use verikernel_model::machine::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::warp::matrix as warp_mat;
use verikernel_model::warp::shuffle as warp_shfl;
use verimath_model::opspec::semantics::InputState;
use verimath_model::opspec::OpSpec;
use vstd::prelude::*;

verus! {

/// Every pending WGMMA result word fits in `[0, 2^32)` and covers 128 warpgroup threads.
pub open spec fn pending_wgmmas_words_bounded(pending: Seq<PendingWgmma>) -> bool {
    &&& (forall|pi: int|
        0 <= pi < pending.len() ==> (#[trigger] pending[pi]).result_words.len() == 128)
    &&& (forall|pi: int, lt: int, id: u32|
        0 <= pi < pending.len() && 0 <= lt < 128
            && #[trigger] pending[pi].result_words[lt].dom().contains(id) ==> 0
            <= pending[pi].result_words[lt][id] < 4294967296)
}

/// Every CTA thread state is well-formed and all pending WGMMA words are bounded.
pub open spec fn cta_threads_well_formed(st: CtaState) -> bool {
    &&& (forall|t: int|
        0 <= t < st.threads.len() ==> #[trigger] spec_state_well_formed(st.threads[t]))
    &&& pending_wgmmas_words_bounded(st.pending_wgmmas)
}

/// Initial CTA state satisfies `cta_threads_well_formed`.
pub proof fn lemma_cta_initial_well_formed(prog: &KernelProgram, mem: Map<int, int>, n: nat)
    requires
        spec_mem_well_formed(mem),
    ensures
        cta_threads_well_formed(cta_initial(prog, mem, n)),
{
    lemma_initial_state_well_formed(prog, mem);
}

proof fn lemma_wgmma_retire_threads_wf(
    pending: Seq<PendingWgmma>,
    g: int,
    cutoff: nat,
    threads: Seq<ThreadState>,
)
    requires
        forall|t: int| 0 <= t < threads.len() ==> #[trigger] spec_state_well_formed(threads[t]),
        pending_wgmmas_words_bounded(pending),
        0 <= g && 128 * g + 128 <= threads.len(),
    ensures
        wgmma_retire_threads(pending, g, cutoff, threads).len() == threads.len(),
        forall|t: int|
            0 <= t < threads.len() ==> #[trigger] spec_state_well_formed(
                wgmma_retire_threads(pending, g, cutoff, threads)[t],
            ),
    decreases pending.len(),
{
    if pending.len() > 0 {
        let prev = pending.drop_last();
        assert(pending_wgmmas_words_bounded(prev)) by {
            assert forall|pi: int| 0 <= pi < prev.len() implies (
            #[trigger] prev[pi]).result_words.len() == 128 by {
                assert(prev[pi] == pending[pi]);
            }
            assert forall|pi: int, lt: int, id: u32|
                0 <= pi < prev.len() && 0 <= lt < 128
                    && #[trigger] prev[pi].result_words[lt].dom().contains(id) implies 0
                <= prev[pi].result_words[lt][id] < 4294967296 by {
                assert(prev[pi] == pending[pi]);
            }
        }
        lemma_wgmma_retire_threads_wf(prev, g, cutoff, threads);
        let cur = wgmma_retire_threads(prev, g, cutoff, threads);
        let p = pending.last();
        assert(pending[pending.len() - 1] == p && p.result_words.len() == 128);
        if wgmma_is_retired(p, g, cutoff) {
            let res = wgmma_retire_threads(pending, g, cutoff, threads);
            assert forall|t: int| 0 <= t < threads.len() implies #[trigger] spec_state_well_formed(
                res[t],
            ) by {
                assert(spec_state_well_formed(cur[t]));
                if 128 * g <= t < 128 * g + 128 {
                    let lt = t - 128 * g;
                    let th = cur[t];
                    let rw = p.result_words[lt];
                    assert forall|id: int|
                        0 <= id < res[t].f.len() implies match #[trigger] res[t].f[id] {
                        Some(v) => 0 <= v < 4294967296,
                        None => true,
                    } by {
                        if p.d_reg_ids.contains(id as u32) && rw.dom().contains(id as u32) {
                            assert(0 <= rw[id as u32] < 4294967296);
                        } else {
                            assert(res[t].f[id] == th.f[id]);
                        }
                    }
                }
            }
        }
    }
}

proof fn lemma_cta_step_single_thread_wf(
    s: &OpSpec,
    l: &CoreLaunch,
    inp: &InputState,
    place: Placement,
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    pre: CtaState,
    post: CtaState,
    t: int,
)
    requires
        0 <= t < contexts.len(),
        cta_state_shapes(pre, contexts.len()),
        cta_threads_well_formed(pre),
        cta_step_single_thread(s, l, inp, place, lines, contexts, pre, post, t),
    ensures
        cta_threads_well_formed(post),
{
    reveal(cta_step_single_thread);
    let th = pre.threads[t];
    let ctx = contexts[t];
    assert(spec_state_well_formed(th));
    if th.pc < lines.len() && spec_step(lines, ctx, th) is Next {
        lemma_step_result_well_formed(lines, ctx, th);
    }
    assert forall|u: int| 0 <= u < post.threads.len() implies #[trigger] spec_state_well_formed(
        post.threads[u],
    ) by {
        if u != t {
            assert(post.threads[u] == pre.threads[u]);
        } else if th.pc < lines.len() {
            match lines[th.pc as int] {
                FlatPtxLine::Inst { inst: KernelInst::CvtRnBf16x2F32 { dst_r, hi_f, lo_f } } => {
                    if let (Ok(hi_b), Ok(lo_b)) = (
                        spec_current_f(th, hi_f),
                        spec_current_f(th, lo_f),
                    ) {
                        let profile = verikernel_model::hardware::scalar::cvt_rn_bf16x2_f32(
                            ctx.target_arch,
                            hi_b,
                            lo_b,
                        );
                        if let Ok(word) =
                            verikernel_model::operational::scalar::spec_resolve_scalar(
                            profile,
                            (ctx.scalar_choices)(th.scalar_ordinal),
                        ) {
                            assert(0 <= word < 4294967296);
                        }
                    }
                },
                _ => {},
            }
        }
    }
}

proof fn lemma_cta_step_warp_wf(
    l: &CoreLaunch,
    svc: AsyncService,
    c: int,
    place: Placement,
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    pre: CtaState,
    post: CtaState,
    g: int,
    pc: nat,
)
    requires
        cta_state_shapes(pre, contexts.len()),
        cta_state_shapes(post, contexts.len()),
        cta_threads_well_formed(pre),
        cta_step_warp(l, svc, c, place, lines, contexts, pre, post, g, pc),
    ensures
        cta_threads_well_formed(post),
{
    reveal(cta_step_warp);
    let n = contexts.len();
    let leader = 32 * g;
    let w_pre = pre.threads.subrange(leader, leader + 32);
    let w_post = post.threads.subrange(leader, leader + 32);
    assert forall|t: int| 0 <= t < n implies #[trigger] spec_state_well_formed(post.threads[t]) by {
        if !(leader <= t < leader + 32) {
            assert(post.threads[t] == pre.threads[t]);
        } else {
            let lane = t - leader;
            assert(post.threads[t] == w_post[lane] && pre.threads[t] == w_pre[lane]);
            assert(spec_state_well_formed(w_pre[lane]));
            match lines[pc as int] {
                FlatPtxLine::Inst {
                    inst: KernelInst::ShflSyncBflyF32 { dst_f, src_f, offset, .. },
                } => {
                    let peer = warp_shfl::shuffle_peer(lane, offset);
                    let lu = lane as u32;
                    assert((lu ^ offset) < 32u32) by (bit_vector)
                        requires
                            lu < 32u32,
                            offset < 32u32,
                    ;
                    assert(0 <= peer < 32 && spec_state_well_formed(w_pre[peer]));
                    assert(spec_state_well_formed(pre.threads[leader + peer]));
                },
                FlatPtxLine::Inst { inst: KernelInst::LdMatrixX4B16 { dst_r4, addr_r, trans } } => {
                    let halves = smem_halves(pre.smem);
                    let w_iv_pre = Seq::new(
                        32,
                        |l2: int|
                            verikernel_model::ideal::IdealValues {
                                regs: pre.ideal_regs[leader + l2],
                                words: pre.global_ideal,
                            },
                    );
                    let w_ws = verikernel_model::warp::rounds::WarpState {
                        threads: w_pre,
                        ideals: w_iv_pre,
                        traces: pre.events.subrange(leader, leader + 32),
                    };
                    let r = warp_mat::rows(w_ws, addr_r);
                    assert forall|i: int| 0 <= i < 4 implies 0 <= #[trigger] warp_mat::packed(
                        halves,
                        r,
                        trans,
                        lane,
                        i,
                    ) < 4294967296 by {
                        let a0 = warp_mat::matrix_addr(r, trans, lane, i, 0);
                        let a1 = warp_mat::matrix_addr(r, trans, lane, i, 1);
                        let lo = halves[a0] as int;
                        let hi = halves[a1] as int;
                        assert(0 <= lo < 65536 && 0 <= hi < 65536);
                    }
                },
                FlatPtxLine::Inst { inst: KernelInst::StMatrixX4B16 { .. } } => {},
                FlatPtxLine::Inst { inst: KernelInst::MmaSyncBf16M16N8K16 { .. } } => {},
                _ => {},
            }
        }
    }
}

proof fn lemma_filter_words_bounded(pending: Seq<PendingWgmma>, pred: spec_fn(PendingWgmma) -> bool)
    requires
        pending_wgmmas_words_bounded(pending),
    ensures
        pending_wgmmas_words_bounded(pending.filter(pred)),
    decreases pending.len(),
{
    reveal(Seq::filter);
    if pending.len() > 0 {
        let prev = pending.drop_last();
        assert(pending_wgmmas_words_bounded(prev)) by {
            assert forall|pi: int| 0 <= pi < prev.len() implies (
            #[trigger] prev[pi]).result_words.len() == 128 by {
                assert(prev[pi] == pending[pi]);
            }
            assert forall|pi: int, lt: int, id: u32|
                0 <= pi < prev.len() && 0 <= lt < 128
                    && #[trigger] prev[pi].result_words[lt].dom().contains(id) implies 0
                <= prev[pi].result_words[lt][id] < 4294967296 by {
                assert(prev[pi] == pending[pi]);
            }
        }
        lemma_filter_words_bounded(prev, pred);
        let rem = pending.filter(pred);
        let prev_rem = prev.filter(pred);
        assert forall|pi: int| 0 <= pi < rem.len() implies (#[trigger] rem[pi]).result_words.len()
            == 128 by {
            if pi < prev_rem.len() {
                assert(rem[pi] == prev_rem[pi]);
            } else {
                assert(rem[pi] == pending[pending.len() - 1]);
            }
        }
        assert forall|pi: int, lt: int, id: u32|
            0 <= pi < rem.len() && 0 <= lt < 128
                && #[trigger] rem[pi].result_words[lt].dom().contains(id) implies 0
            <= rem[pi].result_words[lt][id] < 4294967296 by {
            if pi < prev_rem.len() {
                assert(rem[pi] == prev_rem[pi]);
            } else {
                assert(rem[pi] == pending[pending.len() - 1]);
            }
        }
    }
}

proof fn lemma_filter_words_bounded_any(pending: Seq<PendingWgmma>)
    requires
        pending_wgmmas_words_bounded(pending),
    ensures
        forall|pred: spec_fn(PendingWgmma) -> bool|
            pending_wgmmas_words_bounded(#[trigger] pending.filter(pred)),
{
    assert forall|pred: spec_fn(PendingWgmma) -> bool|
        pending_wgmmas_words_bounded(#[trigger] pending.filter(pred)) by {
        lemma_filter_words_bounded(pending, pred);
    }
}

proof fn lemma_cta_step_warpgroup_issue_wf(
    pre: CtaState,
    post: CtaState,
    d_regs: Seq<RegF32>,
    n_dim: int,
)
    requires
        cta_threads_well_formed(pre),
        post.threads.len() == pre.threads.len(),
        forall|t: int| 0 <= t < pre.threads.len() ==> spec_state_well_formed(post.threads[t]),
        post.pending_wgmmas.len() == pre.pending_wgmmas.len() + 1,
        forall|pi: int|
            0 <= pi < pre.pending_wgmmas.len() ==> post.pending_wgmmas[pi]
                == pre.pending_wgmmas[pi],
        ({
            let pw = post.pending_wgmmas.last();
            let d_id_set = regf32_seq_set(d_regs);
            &&& pw.result_words.len() == 128
            &&& pw.d_reg_ids == d_id_set
            &&& (forall|lt: int|
                0 <= lt < 128 ==> (#[trigger] pw.result_words[lt]).dom() == d_id_set)
            &&& (forall|row: int, col: int|
                0 <= row < 64 && 0 <= col < n_dim ==> {
                    let (t, i) = #[trigger] verikernel_model::fragments::warpgroup::d_slot(
                        row,
                        col,
                    );
                    0 <= pw.result_words[t][d_regs[i].id] < 4294967296
                })
        }),
        spec_wgmma_bf16_width(n_dim),
        d_regs.len() == n_dim / 2,
    ensures
        cta_threads_well_formed(post),
{
    let pw = post.pending_wgmmas.last();
    let d_id_set = regf32_seq_set(d_regs);
    assert forall|pi: int| 0 <= pi < post.pending_wgmmas.len() implies (
    #[trigger] post.pending_wgmmas[pi]).result_words.len() == 128 by {
        if pi < pre.pending_wgmmas.len() {
            assert(post.pending_wgmmas[pi] == pre.pending_wgmmas[pi]);
        } else {
            assert(post.pending_wgmmas[pi] == pw);
        }
    }
    assert forall|pi: int, lt: int, id: u32|
        0 <= pi < post.pending_wgmmas.len() && 0 <= lt < 128
            && #[trigger] post.pending_wgmmas[pi].result_words[lt].dom().contains(id) implies 0
        <= post.pending_wgmmas[pi].result_words[lt][id] < 4294967296 by {
        if pi < pre.pending_wgmmas.len() {
            assert(post.pending_wgmmas[pi] == pre.pending_wgmmas[pi]);
        } else {
            assert(post.pending_wgmmas[pi] == pw);
            assert(pw.result_words[lt].dom() == d_id_set);
            assert(pw.d_reg_ids.contains(id));
            let idx = lemma_regf32_seq_set_elem(d_regs, id);
            let (row, col) = verikernel_model::fragments::warpgroup::d_coord(lt, idx);
            assert(0 <= row < 64 && 0 <= col < n_dim);
            assert(verikernel_model::fragments::warpgroup::d_slot(row, col) == (lt, idx));
            assert(0 <= pw.result_words[lt][d_regs[idx].id] < 4294967296);
        }
    }
}

proof fn lemma_cta_step_warpgroup_wf(
    l: &CoreLaunch,
    svc: AsyncService,
    c: int,
    place: Placement,
    lines: Seq<FlatPtxLine>,
    pre: CtaState,
    post: CtaState,
    g: int,
    pc: nat,
)
    requires
        cta_threads_well_formed(pre),
        cta_step_warpgroup(l, svc, c, place, lines, pre, post, g, pc),
    ensures
        cta_threads_well_formed(post),
{
    reveal(cta_step_warpgroup);
    let n = pre.threads.len();
    match lines[pc as int] {
        FlatPtxLine::Inst { inst: KernelInst::WgmmaWaitGroup { max_pending } } => {
            let cutoff = if pre.next_wgmma_group[g] > max_pending as nat {
                (pre.next_wgmma_group[g] - max_pending as nat) as nat
            } else {
                0nat
            };
            lemma_wgmma_retire_threads_wf(pre.pending_wgmmas, g, cutoff, pre.threads);
            lemma_filter_words_bounded_any(pre.pending_wgmmas);
            let rt0 = wgmma_retire_threads(pre.pending_wgmmas, g, cutoff, pre.threads);
            assert forall|t: int| 0 <= t < n implies #[trigger] spec_state_well_formed(
                post.threads[t],
            ) by {
                assert(spec_state_well_formed(rt0[t]));
            }
        },
        FlatPtxLine::Inst { inst: KernelInst::WgmmaCommitGroup } => {
            assert forall|t: int| 0 <= t < n implies #[trigger] spec_state_well_formed(
                post.threads[t],
            ) by {
                assert(spec_state_well_formed(pre.threads[t]));
            }
            assert(pending_wgmmas_words_bounded(post.pending_wgmmas)) by {
                assert forall|pi: int| 0 <= pi < post.pending_wgmmas.len() implies (
                #[trigger] post.pending_wgmmas[pi]).result_words.len() == 128 by {
                    assert(post.pending_wgmmas[pi].result_words
                        == pre.pending_wgmmas[pi].result_words);
                }
                assert forall|pi: int, lt: int, id: u32|
                    0 <= pi < post.pending_wgmmas.len() && 0 <= lt < 128
                        && #[trigger] post.pending_wgmmas[pi].result_words[lt].dom().contains(
                        id,
                    ) implies 0 <= post.pending_wgmmas[pi].result_words[lt][id] < 4294967296 by {
                    assert(post.pending_wgmmas[pi].result_words
                        == pre.pending_wgmmas[pi].result_words);
                }
            }
        },
        FlatPtxLine::Inst { inst } if verikernel_model::warp::retirement::issue(inst) => {
            let pw = post.pending_wgmmas.last();
            let d_regs = wgmma_d_regs(inst);
            let n_dim = wgmma_n_dim(inst);
            let d_id_set = regf32_seq_set(d_regs);
            assert forall|lt: int| 0 <= lt < 128 implies (#[trigger] pw.result_words[lt]).dom()
                == d_id_set by {
                let _ = pw.result_ideals[lt];
            }
            assert forall|t: int| 0 <= t < n implies #[trigger] spec_state_well_formed(
                post.threads[t],
            ) by {
                assert(spec_state_well_formed(pre.threads[t]));
            }
            lemma_cta_step_warpgroup_issue_wf(pre, post, d_regs, n_dim);
        },
        _ => {
            assert forall|t: int| 0 <= t < n implies #[trigger] spec_state_well_formed(
                post.threads[t],
            ) by {
                assert(spec_state_well_formed(pre.threads[t]));
            }
        },
    }
}

proof fn lemma_regf32_seq_set_elem(regs: Seq<RegF32>, id: u32) -> (idx: int)
    requires
        regf32_seq_set(regs).contains(id),
    ensures
        0 <= idx < regs.len(),
        regs[idx].id == id,
    decreases regs.len(),
{
    if regs.last().id == id {
        regs.len() - 1
    } else {
        lemma_regf32_seq_set_elem(regs.drop_last(), id)
    }
}

/// Every `cta_step` transition unconditionally preserves `cta_threads_well_formed`.
pub proof fn lemma_cta_step_preserves_well_formed(
    s: &OpSpec,
    l: &CoreLaunch,
    inp: &InputState,
    svc: AsyncService,
    c: int,
    place: Placement,
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    pre: CtaState,
    post: CtaState,
)
    requires
        cta_threads_well_formed(pre),
        pre.pending_stores.len() == 0,
        cta_step(s, l, inp, svc, c, place, lines, contexts, pre, post),
    ensures
        cta_threads_well_formed(post),
{
    reveal(cta_step);
    let n = contexts.len();
    if exists|t: int|
        0 <= t < n && #[trigger] cta_step_single_thread(
            s,
            l,
            inp,
            place,
            lines,
            contexts,
            pre,
            post,
            t,
        ) {
        let t = choose|t: int|
            0 <= t < n && #[trigger] cta_step_single_thread(
                s,
                l,
                inp,
                place,
                lines,
                contexts,
                pre,
                post,
                t,
            );
        lemma_cta_step_single_thread_wf(s, l, inp, place, lines, contexts, pre, post, t);
    } else if exists|g: int, pc: nat| #[trigger]
        cta_step_warp(l, svc, c, place, lines, contexts, pre, post, g, pc) {
        let (g, pc) = choose|g: int, pc: nat| #[trigger]
            cta_step_warp(l, svc, c, place, lines, contexts, pre, post, g, pc);
        lemma_cta_step_warp_wf(l, svc, c, place, lines, contexts, pre, post, g, pc);
    } else if exists|g: int, pc: nat| #[trigger]
        cta_step_warpgroup(l, svc, c, place, lines, pre, post, g, pc) {
        let (g, pc) = choose|g: int, pc: nat| #[trigger]
            cta_step_warpgroup(l, svc, c, place, lines, pre, post, g, pc);
        lemma_cta_step_warpgroup_wf(l, svc, c, place, lines, pre, post, g, pc);
    } else if exists|idx: int, chunk: u32, reads: Seq<MemoryEvent>| #[trigger]
        cta_step_tma_service(s, l, inp, contexts, pre, post, idx, chunk, reads) {
        let (idx, chunk, reads) = choose|idx: int, chunk: u32, reads: Seq<MemoryEvent>| #[trigger]
            cta_step_tma_service(s, l, inp, contexts, pre, post, idx, chunk, reads);
        reveal(cta_step_tma_service);
        assert(post.pending_wgmmas == pre.pending_wgmmas && post.threads == pre.threads);
    } else if exists|idx: int, snap_b: Seq<Seq<int>>, snap_i: Seq<verimath_model::analysis::Cut>|
     #[trigger]
        cta_step_tma_store_read(s, l, pre, post, idx, snap_b, snap_i) {
        let (idx, snap_b, snap_i) = choose|
            idx: int,
            snap_b: Seq<Seq<int>>,
            snap_i: Seq<verimath_model::analysis::Cut>,
        | #[trigger]
            cta_step_tma_store_read(s, l, pre, post, idx, snap_b, snap_i);
        reveal(cta_step_tma_store_read);
        assert(false);
    } else if exists|idx: int, written: Seq<MemoryEvent>| #[trigger]
        cta_step_tma_retire(s, l, inp, contexts, pre, post, idx, written) {
        let (idx, written) = choose|idx: int, written: Seq<MemoryEvent>| #[trigger]
            cta_step_tma_retire(s, l, inp, contexts, pre, post, idx, written);
        reveal(cta_step_tma_retire);
        assert(false);
    } else {
        // Must be BarSync: only updates pc, vclock, tma_acquired, bar_epoch
        assert(post.pending_wgmmas == pre.pending_wgmmas);
        assert forall|t: int| 0 <= t < n implies #[trigger] spec_state_well_formed(
            post.threads[t],
        ) by {
            assert(spec_state_well_formed(pre.threads[t]));
        }
    }
}

/// Frame facts for any `cta_step_single_thread` transition without revealing it at call sites.
pub proof fn lemma_single_thread_step_frame(
    s: &OpSpec,
    l: &CoreLaunch,
    inp: &InputState,
    place: Placement,
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    pre: CtaState,
    post: CtaState,
    t: int,
)
    requires
        0 <= t < contexts.len(),
        cta_state_shapes(pre, contexts.len()),
        cta_step_single_thread(s, l, inp, place, lines, contexts, pre, post, t),
    ensures
        post.threads.len() == pre.threads.len(),
        forall|u: int| 0 <= u < pre.threads.len() && u != t ==> post.threads[u] == pre.threads[u],
        post.pending_wgmmas == pre.pending_wgmmas,
        post.next_wgmma_group == pre.next_wgmma_group,
        post.wgmma_seen_fence == pre.wgmma_seen_fence,
        post.wgmma_ordinal == pre.wgmma_ordinal,
        post.mma_ordinal == pre.mma_ordinal,
        pre.threads[t].pc < lines.len(),
        match lines[pre.threads[t].pc as int] {
            FlatPtxLine::Label { .. } | FlatPtxLine::Inst { .. } => post.threads[t].pc
                == pre.threads[t].pc + 1,
            FlatPtxLine::Branch { target_label } => spec_find_label(lines, target_label) is Some
                && post.threads[t].pc == spec_find_label(lines, target_label)->Some_0,
            FlatPtxLine::BranchIf { target_label, .. } => post.threads[t].pc == pre.threads[t].pc
                + 1 || (spec_find_label(lines, target_label) is Some && post.threads[t].pc
                == spec_find_label(lines, target_label)->Some_0),
            FlatPtxLine::Ret => false,
        },
{
    reveal(cta_step_single_thread);
    let th = pre.threads[t];
    let ctx = contexts[t];
    match lines[th.pc as int] {
        FlatPtxLine::Label { .. }
        | FlatPtxLine::Branch { .. }
        | FlatPtxLine::BranchIf { .. }
        | FlatPtxLine::Ret => {},
        FlatPtxLine::Inst { inst } => {
            match inst {
                KernelInst::SmemBase { .. }
                | KernelInst::LoadParamTensorMap { .. }
                | KernelInst::TmaLoadG2S { .. }
                | KernelInst::TmaStoreS2G { .. }
                | KernelInst::BulkCommitGroup
                | KernelInst::BulkWaitGroup { .. }
                | KernelInst::MbarrierInit { .. }
                | KernelInst::MbarrierArrive { .. }
                | KernelInst::MbarrierArriveExpectTx { .. }
                | KernelInst::MbarrierWaitParity { .. }
                | KernelInst::FenceMbarrierInitReleaseCluster
                | KernelInst::FenceProxyAsyncSharedCta
                | KernelInst::CvtRnBf16x2F32 { .. } => {},
                _ => {
                    assert(spec_step(lines, ctx, th) is Next);
                },
            }
        },
    }
}

/// Frame facts for any `cta_step_tma_service` transition.
pub proof fn lemma_tma_service_step_frame(
    s: &OpSpec,
    l: &CoreLaunch,
    inp: &InputState,
    contexts: Seq<ThreadContext>,
    pre: CtaState,
    post: CtaState,
    idx: int,
    chunk: u32,
    reads: Seq<MemoryEvent>,
)
    requires
        cta_step_tma_service(s, l, inp, contexts, pre, post, idx, chunk, reads),
    ensures
        post.threads == pre.threads,
        post.ideal_regs == pre.ideal_regs,
        post.packed_regs == pre.packed_regs,
        post.pending_wgmmas == pre.pending_wgmmas,
        post.next_wgmma_group == pre.next_wgmma_group,
        post.wgmma_seen_fence == pre.wgmma_seen_fence,
        post.wgmma_unfenced_f == pre.wgmma_unfenced_f,
        post.wgmma_unfenced_r == pre.wgmma_unfenced_r,
        post.wgmma_ordinal == pre.wgmma_ordinal,
        post.mma_ordinal == pre.mma_ordinal,
{
    reveal(cta_step_tma_service);
}

/// Raw map-domain/value monotonicity of `tma_acq_join_range` (covers `epoch == 0`).
pub proof fn lemma_tma_acq_join_dom_ge(acq: Seq<Map<int, nat>>, lo: int, hi: int, t: int, mb: int)
    requires
        0 <= lo <= t < hi <= acq.len(),
        acq[t].dom().contains(mb),
    ensures
        tma_acq_join_range(acq, lo, hi).dom().contains(mb),
        tma_acq_join_range(acq, lo, hi)[mb] >= acq[t][mb],
    decreases hi - lo,
{
    if lo + 1 < hi {
        if t < hi - 1 {
            lemma_tma_acq_join_dom_ge(acq, lo, hi - 1, t, mb);
        }
    }
}

/// Elementwise monotonicity and length of `vclock_join_range` (pure model helper).
pub proof fn lemma_vclock_join_ge_wf(vc: Seq<Seq<nat>>, lo: int, hi: int, n: nat, t: int, r: int)
    requires
        0 <= lo <= t < hi <= vc.len(),
        forall|k: int| lo <= k < hi ==> (#[trigger] vc[k]).len() == n,
        0 <= r < n,
    ensures
        vclock_join_range(vc, lo, hi, n).len() == n,
        vclock_join_range(vc, lo, hi, n)[r] >= vc[t][r],
    decreases hi - lo,
{
    if lo + 1 < hi {
        if t < hi - 1 {
            lemma_vclock_join_ge_wf(vc, lo, hi - 1, n, t, r);
        } else {
            lemma_vclock_join_ge_wf(vc, lo, hi - 1, n, lo, r);
        }
    }
}

} // verus!
