//! Single-thread model-level epilogue steps: `CvtRnBf16x2F32`, `FenceProxyAsyncSharedCta`,
//! `BulkCommitGroup`, and `BulkWaitGroup(0)`.
use super::epi_geom::*;
use crate::spec_laws::packed::*;
use verikernel_model::fragments::*;
use verikernel_model::hardware::scalar::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::opspec::Storage;
use vstd::prelude::*;

verus! {

/// Single-thread `CvtRnBf16x2F32` step existence, determinism, BF16 rounding, and `packed_regs`.
pub proof fn lemma_epi_cvt_bf16x2_step(
    cc: WgCvtCtx,
    pre: CtaState,
    t: int,
    dst_r: Reg32,
    hi_f: RegF32,
    lo_f: RegF32,
) -> (res: (CtaState, int))
    requires
        cta_state_shapes(pre, cc.members.len()),
        0 <= t < cc.members.len(),
        pre.threads[t].pc < cc.lines.len(),
        cc.lines[pre.threads[t].pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::CvtRnBf16x2F32 { dst_r, hi_f, lo_f },
        }),
        wgmma_reg_hazard_free(
            pre.pending_wgmmas,
            t,
            KernelInst::CvtRnBf16x2F32 { dst_r, hi_f, lo_f },
        ),
        dst_r.id < pre.threads[t].r.len(),
        spec_current_f(pre.threads[t], hi_f) is Ok && spec_current_f(pre.threads[t], lo_f) is Ok,
        ({
            let hi_b = spec_current_f(pre.threads[t], hi_f)->Ok_0;
            let lo_b = spec_current_f(pre.threads[t], lo_f)->Ok_0;
            let iv = IdealValues { regs: pre.ideal_regs[t], words: pre.global_ideal };
            &&& Storage::F32.finite(hi_b) && Storage::Bf16.castable(Storage::F32.decode(hi_b))
            &&& Storage::F32.finite(lo_b) && Storage::Bf16.castable(Storage::F32.decode(lo_b))
            &&& ideal_reg(pre.threads[t], iv, hi_f) is Some
            &&& ideal_reg(pre.threads[t], iv, lo_f) is Some
        }),
    ensures
        ({
            let (post, word) = res;
            let th = pre.threads[t];
            let arch = cc.members[t].target_arch;
            let hi_b = spec_current_f(th, hi_f)->Ok_0;
            let lo_b = spec_current_f(th, lo_f)->Ok_0;
            let iv = IdealValues { regs: pre.ideal_regs[t], words: pre.global_ideal };
            &&& cta_step_single_thread(
                &cc.s,
                &cc.l,
                &cc.inp,
                cc.place,
                cc.lines,
                cc.members,
                pre,
                post,
                t,
            )
            &&& (forall|p2: CtaState| #[trigger]
                cta_step_single_thread(
                    &cc.s,
                    &cc.l,
                    &cc.inp,
                    cc.place,
                    cc.lines,
                    cc.members,
                    pre,
                    p2,
                    t,
                ) ==> p2 == post)
            &&& cta_state_shapes(post, cc.members.len())
            &&& 0 <= word < 4294967296
            &&& cvt_rn_bf16_f32(arch, lo_b).allows(bf16_half(word as u32, 0) as int)
            &&& cvt_rn_bf16_f32(arch, hi_b).allows(bf16_half(word as u32, 1) as int)
            &&& spec_current_r(post.threads[t], dst_r) == Ok(word)
            &&& post.threads[t] == (ThreadState {
                scalar_ordinal: th.scalar_ordinal + 1,
                ..spec_with_pc(spec_set_r(th, dst_r.id, word), th.pc + 1)
            })
            &&& post.threads[t].pc == th.pc + 1
            &&& post.packed_regs[t] == pre.packed_regs[t].insert(
                (dst_r.id, 0int),
                ideal_reg(th, iv, lo_f)->Some_0,
            ).insert((dst_r.id, 1int), ideal_reg(th, iv, hi_f)->Some_0)
            &&& (forall|u: int|
                0 <= u < cc.members.len() && u != t ==> post.threads[u] == pre.threads[u]
                    && post.packed_regs[u] == pre.packed_regs[u])
            &&& post.ideal_regs == pre.ideal_regs
            &&& post.smem == pre.smem && post.smem_ideal == pre.smem_ideal
            &&& post.smem_last_write == pre.smem_last_write && post.smem_last_reads
                == pre.smem_last_reads
            &&& post.smem_tma_sync == pre.smem_tma_sync && post.smem_unpublished_generic
                == pre.smem_unpublished_generic
            &&& post.barriers == pre.barriers && post.barrier_init_owner == pre.barrier_init_owner
            &&& post.barrier_released == pre.barrier_released && post.barrier_release_clock
                == pre.barrier_release_clock
            &&& post.barrier_phase_vclock == pre.barrier_phase_vclock && post.barrier_phase_tma
                == pre.barrier_phase_tma
            &&& post.events == pre.events && post.global_ideal == pre.global_ideal
            &&& post.vclock == pre.vclock && post.tma_acquired == pre.tma_acquired
            &&& post.consumer_cursor == pre.consumer_cursor && post.pending_loads
                == pre.pending_loads
            &&& post.pending_stores == pre.pending_stores && post.pending_wgmmas
                == pre.pending_wgmmas
            &&& post.wg_reg_cap == pre.wg_reg_cap && post.next_bulk_group == pre.next_bulk_group
            &&& post.bar_epoch == pre.bar_epoch && post.block_branch_history
                == pre.block_branch_history
            &&& post.warp_branch_history == pre.warp_branch_history && post.wg_branch_history
                == pre.wg_branch_history
            &&& post.wgmma_seen_fence == pre.wgmma_seen_fence
            &&& (forall|wg: int|
                0 <= wg < pre.wgmma_unfenced_f.len() && wg != t / 128 ==> post.wgmma_unfenced_f[wg]
                    == pre.wgmma_unfenced_f[wg])
            &&& post.next_wgmma_group == pre.next_wgmma_group
        }),
{
    let th = pre.threads[t];
    let ctx = cc.members[t];
    let hi_b = spec_current_f(th, hi_f)->Ok_0;
    let lo_b = spec_current_f(th, lo_f)->Ok_0;
    let iv = IdealValues { regs: pre.ideal_regs[t], words: pre.global_ideal };
    let hi_c = ideal_reg(th, iv, hi_f)->Some_0;
    let lo_c = ideal_reg(th, iv, lo_f)->Some_0;
    let w0 = lemma_packed_exists(ctx.target_arch, hi_b, lo_b);
    let profile = cvt_rn_bf16x2_f32(ctx.target_arch, hi_b, lo_b);
    let choice = (ctx.scalar_choices)(th.scalar_ordinal);
    assert(profile.allows(w0));
    let word = match verikernel_model::operational::scalar::spec_resolve_scalar(profile, choice) {
        Ok(w) => w,
        Err(_) => 0int,
    };
    assert(verikernel_model::operational::scalar::spec_resolve_scalar(profile, choice) == Ok(word));
    assert(profile.allows(word));
    lemma_packed_halves(ctx.target_arch, hi_b, lo_b, word);
    let w32: u32 = word as u32;
    assert(bf16_half(w32, 0) as u32 == w32 % 65536u32 && bf16_half(w32, 1) as u32 == w32 / 65536u32)
        by (bit_vector);
    let inst = KernelInst::CvtRnBf16x2F32 { dst_r, hi_f, lo_f };
    let post = CtaState {
        threads: pre.threads.update(
            t,
            ThreadState {
                scalar_ordinal: th.scalar_ordinal + 1,
                ..spec_with_pc(spec_set_r(th, dst_r.id, word), th.pc + 1)
            },
        ),
        packed_regs: pre.packed_regs.update(
            t,
            pre.packed_regs[t].insert((dst_r.id, 0int), lo_c).insert((dst_r.id, 1int), hi_c),
        ),
        wgmma_unfenced_f: mark_unfenced_f(pre.wgmma_unfenced_f, t, inst),
        wgmma_unfenced_r: mark_unfenced_r(pre.wgmma_unfenced_r, t, inst),
        ..pre
    };
    reveal(cta_step_single_thread);
    (post, word)
}

/// Single-thread `FenceProxyAsyncSharedCta` step: existence, determinism, clears
/// `smem_unpublished_generic` on observed bytes, and stamps `(t, clk)` into `smem_last_write`.
pub proof fn lemma_epi_fence_step(cc: WgCvtCtx, pre: CtaState, t: int) -> (res: (CtaState, nat))
    requires
        cta_state_shapes(pre, cc.members.len()),
        0 <= t < cc.members.len(),
        pre.threads[t].pc < cc.lines.len(),
        cc.lines[pre.threads[t].pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::FenceProxyAsyncSharedCta,
        }),
    ensures
        ({
            let (post, clk) = res;
            let n = cc.members.len();
            &&& cta_step_single_thread(
                &cc.s,
                &cc.l,
                &cc.inp,
                cc.place,
                cc.lines,
                cc.members,
                pre,
                post,
                t,
            )
            &&& (forall|p2: CtaState| #[trigger]
                cta_step_single_thread(
                    &cc.s,
                    &cc.l,
                    &cc.inp,
                    cc.place,
                    cc.lines,
                    cc.members,
                    pre,
                    p2,
                    t,
                ) ==> p2 == post)
            &&& cta_state_shapes(post, n)
            &&& clk == pre.vclock[t][t] + 1 && post.vclock[t][t] == clk
            &&& (forall|u: int| 0 <= u < n && u != t ==> post.vclock[u] == pre.vclock[u])
            &&& (forall|u: int, r: int|
                0 <= u < n && 0 <= r < n ==> post.vclock[u][r] >= pre.vclock[u][r])
            &&& post.threads[t] == spec_with_pc(pre.threads[t], pre.threads[t].pc + 1)
            &&& (forall|u: int| 0 <= u < n && u != t ==> post.threads[u] == pre.threads[u])
            &&& post.ideal_regs == pre.ideal_regs && post.packed_regs == pre.packed_regs
            &&& post.smem == pre.smem && post.smem_ideal == pre.smem_ideal
            &&& post.smem_tma_sync == pre.smem_tma_sync && post.smem_last_reads
                == pre.smem_last_reads
            &&& post.barriers == pre.barriers && post.barrier_init_owner == pre.barrier_init_owner
            &&& post.smem_unpublished_generic == spec_fence_next_unpub(pre, t)
            &&& post.smem_last_write == spec_fence_next_last_write(pre, t, clk)
            &&& post.barrier_released == next_barrier_released(pre, t)
            &&& post.barrier_release_clock == next_barrier_release_clock(pre, t, clk)
            &&& post.barrier_phase_vclock == pre.barrier_phase_vclock && post.barrier_phase_tma
                == pre.barrier_phase_tma
            &&& post.events == pre.events && post.global_ideal == pre.global_ideal
            &&& post.tma_acquired == pre.tma_acquired && post.consumer_cursor == pre.consumer_cursor
            &&& post.pending_loads == pre.pending_loads && post.pending_stores == pre.pending_stores
            &&& post.pending_wgmmas == pre.pending_wgmmas && post.wg_reg_cap == pre.wg_reg_cap
            &&& post.next_bulk_group == pre.next_bulk_group && post.bar_epoch == pre.bar_epoch
            &&& post.block_branch_history == pre.block_branch_history
            &&& post.warp_branch_history == pre.warp_branch_history && post.wg_branch_history
                == pre.wg_branch_history
            &&& post.wgmma_seen_fence == pre.wgmma_seen_fence && post.wgmma_unfenced_f
                == pre.wgmma_unfenced_f
            &&& post.wgmma_unfenced_r == pre.wgmma_unfenced_r && post.next_wgmma_group
                == pre.next_wgmma_group
            &&& (forall|a: int| #[trigger]
                post.smem_unpublished_generic.dom().contains(a) ==> {
                    &&& pre.smem_unpublished_generic.dom().contains(a)
                    &&& !spec_smem_write_observed(pre, t, a)
                    &&& post.smem_last_write.get(a) == pre.smem_last_write.get(a)
                })
            &&& (forall|a: int| #[trigger]
                post.smem_last_write.dom().contains(a) ==> (post.smem_last_write[a] == (
                    t as nat,
                    clk,
                ) || (pre.smem_last_write.dom().contains(a) && post.smem_last_write[a]
                    == pre.smem_last_write[a])))
        }),
{
    let th = pre.threads[t];
    let clk = pre.vclock[t][t] + 1;
    let post = CtaState {
        threads: pre.threads.update(t, spec_with_pc(th, th.pc + 1)),
        smem_last_write: spec_fence_next_last_write(pre, t, clk),
        smem_unpublished_generic: spec_fence_next_unpub(pre, t),
        barrier_released: next_barrier_released(pre, t),
        barrier_release_clock: next_barrier_release_clock(pre, t, clk),
        vclock: pre.vclock.update(t, vclock_tick(pre.vclock[t], t)),
        ..pre
    };
    reveal(cta_step_single_thread);
    reveal(spec_fence_next_unpub);
    reveal(spec_fence_next_last_write);
    (post, clk)
}

/// Existence & determinism of `BulkCommitGroup` and `BulkWaitGroup { max_pending: 0, read_only: false }` at `t == 128`.
pub proof fn lemma_epi_bulk_commit_or_wait(cc: WgCvtCtx, pre: CtaState, is_commit: bool) -> (post:
    CtaState)
    requires
        cta_state_shapes(pre, cc.members.len()),
        128 < cc.members.len(),
        pre.threads[128].pc < cc.lines.len(),
        if is_commit {
            cc.lines[pre.threads[128].pc as int] == (FlatPtxLine::Inst {
                inst: KernelInst::BulkCommitGroup,
            })
        } else {
            &&& cc.lines[pre.threads[128].pc as int] == (FlatPtxLine::Inst {
                inst: KernelInst::BulkWaitGroup { max_pending: 0, read_only: false },
            })
            &&& pre.pending_stores.len() == 0
        },
    ensures
        cta_step_single_thread(
            &cc.s,
            &cc.l,
            &cc.inp,
            cc.place,
            cc.lines,
            cc.members,
            pre,
            post,
            128,
        ),
        forall|p2: CtaState| #[trigger]
            cta_step_single_thread(
                &cc.s,
                &cc.l,
                &cc.inp,
                cc.place,
                cc.lines,
                cc.members,
                pre,
                p2,
                128,
            ) ==> p2 == post,
        post.threads == pre.threads.update(
            128,
            spec_with_pc(pre.threads[128], pre.threads[128].pc + 1),
        ),
        is_commit ==> {
            let gid = spec_thread_bulk_group(pre.next_bulk_group, 128nat);
            &&& post == (CtaState {
                threads: pre.threads.update(
                    128,
                    spec_with_pc(pre.threads[128], pre.threads[128].pc + 1),
                ),
                pending_stores: spec_bulk_commit_stores(pre.pending_stores, 128nat, gid),
                next_bulk_group: pre.next_bulk_group.insert(128nat, gid + 1),
                ..pre
            })
            &&& post.pending_stores == spec_bulk_commit_stores(pre.pending_stores, 128nat, gid)
            &&& post.next_bulk_group == pre.next_bulk_group.insert(128nat, gid + 1)
        },
        !is_commit ==> post == (CtaState {
            threads: pre.threads.update(
                128,
                spec_with_pc(pre.threads[128], pre.threads[128].pc + 1),
            ),
            vclock: pre.vclock.update(128, vclock_tick(pre.vclock[128], 128)),
            ..pre
        }) && post.pending_stores == pre.pending_stores && post.next_bulk_group
            == pre.next_bulk_group,
{
    let th = pre.threads[128];
    reveal(cta_step_single_thread);
    if is_commit {
        let gid = spec_thread_bulk_group(pre.next_bulk_group, 128nat);
        CtaState {
            threads: pre.threads.update(128, spec_with_pc(th, th.pc + 1)),
            pending_stores: spec_bulk_commit_stores(pre.pending_stores, 128nat, gid),
            next_bulk_group: pre.next_bulk_group.insert(128nat, gid + 1),
            ..pre
        }
    } else {
        CtaState {
            threads: pre.threads.update(128, spec_with_pc(th, th.pc + 1)),
            vclock: pre.vclock.update(128, vclock_tick(pre.vclock[128], 128)),
            ..pre
        }
    }
}

} // verus!
