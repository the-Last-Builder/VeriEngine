//! Warp MMA, shuffle, matrix load/store, and Hopper WGMMA descriptor,
//! readability, retirement, and numerical step transitions for `satisfaction::general`.
use super::general_contract::*;
use super::general_memory::*;
use super::*;
use crate::encoding::*;
use crate::fragments::warpgroup as wg;
use crate::hardware::scalar as hw_scalar;
use crate::hardware::tensor::*;
use crate::launch::placement::{self, *};
use crate::launch::*;
use crate::satisfaction::grouped::barrier::transaction::phase;
use crate::warp::descriptor as wgmma_desc;
use crate::warp::matrix as warp_mat;
use crate::warp::product as warp_mma;
use crate::warp::retirement as wgmma_ret;
use crate::warp::rounds;
use crate::warp::shuffle as warp_shfl;
use verimath_model::analysis::*;
use vstd::set_lib::*;

verus! {

/// Deterministic hardware rounding resolution from a universally quantified
/// request word. Honors every permitted hardware word; ignores unoffered ones.
pub open spec fn resolve_bf16_dot(dot: Bf16Dot, arch: TargetArch, requested: u32) -> Option<u32> {
    if exists|w: u32| #[trigger] dot.permits(arch, w) {
        if dot.permits(arch, requested) {
            Some(requested)
        } else {
            Some(choose|w: u32| #[trigger] dot.permits(arch, w))
        }
    } else {
        None
    }
}

/// Relocated start address inside a generalized static/dynamic shared placement,
/// matching the low 14 units (`byte % 262144`) of a Hopper WGMMA matrix descriptor.
pub open spec fn general_wgmma_matches_start(
    l: &CoreLaunch,
    place: Placement,
    start: u32,
    s: placement::descriptor::Start,
) -> bool {
    &&& placement::general_binding(l, place, s.id) == Some(s.range)
    &&& s.byte % 16 == 0
    &&& s.range.base <= s.byte && s.byte + 16 <= s.range.base + s.range.bytes
    &&& s.byte % 262144 == start
}

/// Decode a 64-bit Hopper K-major WGMMA shared-memory matrix descriptor with
/// swizzle mode bits `62:63` (`0 = Linear`, `1 = Xor128B`, `2 = Xor64B`, `3 = Xor32B`)
/// and exact zero reserved and base-offset bits (`14:15`, `30:31`, `46:61`).
pub open spec fn general_wgmma_decode(word: int) -> Option<(wgmma_desc::Descriptor, SwizzleKind)> {
    if 0 <= word < 18446744073709551616 {
        let mode = word / 4611686018427387904;
        let low = word % 4611686018427387904;
        match wgmma_desc::decode(low) {
            Some(d) => if mode == 0 {
                Some((d, SwizzleKind::Linear))
            } else if mode == 1 {
                Some((d, SwizzleKind::Xor128B))
            } else if mode == 2 {
                Some((d, SwizzleKind::Xor64B))
            } else if mode == 3 {
                Some((d, SwizzleKind::Xor32B))
            } else {
                None
            },
            None => None,
        }
    } else {
        None
    }
}

/// Resolve one K-major WGMMA descriptor row (`Linear`, `Xor32B`, `Xor64B`, or
/// `Xor128B`) against a generalized static + dynamic shared placement with
/// modulo-`2^18` start relocation matching `placement::descriptor::resolve`.
pub open spec fn general_wgmma_row(
    l: &CoreLaunch,
    place: Placement,
    word: int,
    rows: int,
    line: int,
    k: int,
) -> Option<int> {
    match general_wgmma_decode(word) {
        Some((d, swizzle)) => {
            if wgmma_desc::coordinate(rows, line, k) && (exists|s: placement::descriptor::Start|
                general_wgmma_matches_start(l, place, d.start, s)) {
                let s = choose|s: placement::descriptor::Start|
                    general_wgmma_matches_start(l, place, d.start, s);
                match swizzle {
                    SwizzleKind::Linear => {
                        let a = s.byte + 16 * (line % 8) + (line / 8) * (d.stride as int) + (k / 8)
                            * (d.leading as int);
                        if s.byte <= a && a + 16 <= s.range.base + s.range.bytes {
                            Some(a)
                        } else {
                            None
                        }
                    },
                    SwizzleKind::Xor32B | SwizzleKind::Xor64B | SwizzleKind::Xor128B => {
                        let sw_period: int = match swizzle {
                            SwizzleKind::Xor32B => 32,
                            SwizzleKind::Xor64B => 64,
                            _ => 128,
                        };
                        let k_sub = s.byte % sw_period;
                        let tile_base = s.byte - k_sub;
                        let lin_row = tile_base + line * sw_period + k_sub + 16 * (k / 8);
                        let a = tma_swizzle_addr(lin_row, swizzle);
                        if d.leading == 16 && d.stride as int == 8 * sw_period && s.range.base % 128
                            == 0 && s.range.base <= tile_base && k_sub + 16 * (k / 8) + 16
                            <= sw_period && s.range.base <= a && a + 16 <= s.range.base
                            + s.range.bytes {
                            Some(a)
                        } else {
                            None
                        }
                    },
                    SwizzleKind::Pad16B => None,
                }
            } else {
                None
            }
        },
        None => None,
    }
}

pub open spec fn general_wgmma_half_addr(
    l: &CoreLaunch,
    place: Placement,
    w: int,
    rows: int,
    line: int,
    k: int,
) -> int {
    general_wgmma_row(l, place, w, rows, line, k)->Some_0 + 2 * (k % 8)
}

pub open spec fn general_wgmma_tile_readable(
    l: &CoreLaunch,
    place: Placement,
    threads: Seq<ThreadState>,
    vc_wg: Seq<nat>,
    acq_wg: Map<int, nat>,
    st: CtaState,
    halves: Map<int, u16>,
    reg: Reg64,
    rows: int,
) -> bool {
    &&& threads.len() == 128
    &&& spec_current_rd(threads[0], reg) is Ok
    &&& ({
        let w = spec_current_rd(threads[0], reg)->Ok_0;
        &&& forall|t: int| 0 <= t < 128 ==> #[trigger] spec_current_rd(threads[t], reg) == Ok(w)
        &&& forall|line: int, k: int|
            wgmma_desc::coordinate(rows, line, k) ==> match #[trigger] general_wgmma_row(
                l,
                place,
                w,
                rows,
                line,
                k,
            ) {
                Some(a0) => {
                    let half = a0 + 2 * (k % 8);
                    &&& smem_free_of_pending_loads(st.pending_loads, a0, 16)
                    &&& halves.dom().contains(half)
                    &&& smem_ideal_typed(Storage::Bf16, st.smem_ideal, half) is Some
                    &&& forall|a: int|
                        a0 <= a < a0 + 16 ==> #[trigger] smem_byte_readable(
                            vc_wg,
                            acq_wg,
                            st,
                            a,
                            true,
                        )
                },
                None => false,
            }
    })
}

pub open spec fn wgmma_latest_pending(pending: Seq<PendingWgmma>, g: int, d_id: u32) -> Option<
    PendingWgmma,
>
    decreases pending.len(),
{
    if pending.len() == 0 {
        None
    } else {
        let last = pending.last();
        if last.warpgroup == g as nat && last.d_reg_ids.contains(d_id) {
            Some(last)
        } else {
            wgmma_latest_pending(pending.drop_last(), g, d_id)
        }
    }
}

pub open spec fn wgmma_is_retired(p: PendingWgmma, g: int, cutoff: nat) -> bool {
    p.warpgroup == g as nat && match p.group_id {
        Some(gid) => gid < cutoff,
        None => false,
    }
}

pub open spec fn apply_one_wgmma_thread(
    th: ThreadState,
    res_words: Map<u32, int>,
    d_ids: Set<u32>,
) -> ThreadState {
    ThreadState {
        f: Seq::new(
            th.f.len(),
            |id: int|
                if d_ids.contains(id as u32) && res_words.dom().contains(id as u32) {
                    Some(res_words[id as u32])
                } else {
                    th.f[id]
                },
        ),
        ..th
    }
}

pub open spec fn apply_one_wgmma_ideals(
    regs: Map<u32, Cut>,
    res_ideals: Map<u32, Cut>,
    d_ids: Set<u32>,
) -> Map<u32, Cut> {
    Map::new(
        regs.dom().union(d_ids.intersect(res_ideals.dom())),
        |id: u32|
            if d_ids.contains(id) && res_ideals.dom().contains(id) {
                res_ideals[id]
            } else {
                regs[id]
            },
    )
}

pub open spec fn wgmma_retire_threads(
    pending: Seq<PendingWgmma>,
    g: int,
    cutoff: nat,
    threads: Seq<ThreadState>,
) -> Seq<ThreadState>
    decreases pending.len(),
{
    if pending.len() == 0 {
        threads
    } else {
        let cur = wgmma_retire_threads(pending.drop_last(), g, cutoff, threads);
        let p = pending.last();
        if wgmma_is_retired(p, g, cutoff) {
            Seq::new(
                cur.len(),
                |idx: int|
                    if 128 * g <= idx < 128 * g + 128 {
                        apply_one_wgmma_thread(cur[idx], p.result_words[idx - 128 * g], p.d_reg_ids)
                    } else {
                        cur[idx]
                    },
            )
        } else {
            cur
        }
    }
}

pub open spec fn wgmma_retire_ideals(
    pending: Seq<PendingWgmma>,
    g: int,
    cutoff: nat,
    ideals: Seq<Map<u32, Cut>>,
) -> Seq<Map<u32, Cut>>
    decreases pending.len(),
{
    if pending.len() == 0 {
        ideals
    } else {
        let cur = wgmma_retire_ideals(pending.drop_last(), g, cutoff, ideals);
        let p = pending.last();
        if wgmma_is_retired(p, g, cutoff) {
            Seq::new(
                cur.len(),
                |idx: int|
                    if 128 * g <= idx < 128 * g + 128 {
                        apply_one_wgmma_ideals(
                            cur[idx],
                            p.result_ideals[idx - 128 * g],
                            p.d_reg_ids,
                        )
                    } else {
                        cur[idx]
                    },
            )
        } else {
            cur
        }
    }
}

pub open spec fn retired_wgmma_rows(pending: Seq<PendingWgmma>, g: int, cutoff: nat) -> Set<int>
    decreases pending.len(),
{
    if pending.len() == 0 {
        Set::empty()
    } else {
        let prev = retired_wgmma_rows(pending.drop_last(), g, cutoff);
        if wgmma_is_retired(pending.last(), g, cutoff) {
            prev.union(pending.last().smem_rows)
        } else {
            prev
        }
    }
}

#[verifier::opaque]
pub open spec fn cta_step_warp(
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
) -> bool {
    let n = contexts.len();
    0 <= g && 32 * g + 32 <= n && pc < lines.len() && {
        let w_pre = pre.threads.subrange(32 * g, 32 * g + 32);
        let w_post = post.threads.subrange(32 * g, 32 * g + 32);
        let w_iv_pre = Seq::new(
            32,
            |lane: int|
                IdealValues { regs: pre.ideal_regs[32 * g + lane], words: pre.global_ideal },
        );
        let w_iv_post = Seq::new(
            32,
            |lane: int|
                IdealValues { regs: post.ideal_regs[32 * g + lane], words: post.global_ideal },
        );
        let w_ws = rounds::WarpState {
            threads: w_pre,
            ideals: w_iv_pre,
            traces: pre.events.subrange(32 * g, 32 * g + 32),
        };
        let w_packed = pre.packed_regs.subrange(32 * g, 32 * g + 32);
        let halves = smem_halves(pre.smem);
        let leader = 32 * g;
        let vc_w = vclock_join_range(pre.vclock, leader, leader + 32, n);
        let acq_w = tma_acq_join_range(pre.tma_acquired, leader, leader + 32);
        let clk_w = vc_w[leader] + 1;
        let vc_after = vc_w.update(leader, clk_w);
        let next_vclock = Seq::new(
            n,
            |t: int|
                if leader <= t < leader + 32 {
                    vc_after
                } else {
                    pre.vclock[t]
                },
        );
        let next_acq = Seq::new(
            n,
            |t: int|
                if leader <= t < leader + 32 {
                    acq_w
                } else {
                    pre.tma_acquired[t]
                },
        );
        &&& (forall|lane: int|
            0 <= lane < 32 ==> (#[trigger] w_pre[lane]).pc == pc && pre.warp_branch_history[leader
                + lane] == pre.warp_branch_history[leader])
        &&& (forall|t: int|
            0 <= t < n && !(leader <= t < leader + 32) ==> (#[trigger] post.threads[t])
                == pre.threads[t] && post.ideal_regs[t] == pre.ideal_regs[t] && post.packed_regs[t]
                == pre.packed_regs[t])
        &&& match lines[pc as int] {
            FlatPtxLine::Inst { inst } => {
                let next_unf_f = mark_unfenced_f(pre.wgmma_unfenced_f, leader, inst);
                let next_unf_r = mark_unfenced_r(pre.wgmma_unfenced_r, leader, inst);
                &&& (forall|t: int|
                    leader <= t < leader + 32 ==> #[trigger] wgmma_reg_hazard_free(
                        pre.pending_wgmmas,
                        t,
                        inst,
                    ))
                &&& match inst {
                    KernelInst::ShflSyncBflyF32 { .. } => {
                        &&& warp_shfl::shuffle_step(lines, w_pre) == Some(w_post)
                        &&& warp_shfl::ideal_shuffle_step(lines, w_pre, w_iv_pre) == Some(w_iv_post)
                        &&& post == (CtaState {
                            threads: post.threads,
                            ideal_regs: post.ideal_regs,
                            vclock: next_vclock,
                            tma_acquired: next_acq,
                            wgmma_unfenced_f: next_unf_f,
                            wgmma_unfenced_r: next_unf_r,
                            ..pre
                        })
                    },
                    KernelInst::LdMatrixX4B16 { dst_r4, addr_r, trans } => {
                        let r = warp_mat::rows(w_ws, addr_r);
                        let fp = warp_mat::footprint(r);
                        let row_set = int_seq_set(r);
                        &&& (exists|rid: u32|
                            match #[trigger] placement::general_binding(l, place, rid) {
                                Some(range) => warp_mat::valid_rows(range, w_ws, addr_r),
                                None => false,
                            })
                        &&& (forall|p: int|
                            0 <= p < 32 ==> {
                                &&& smem_free_of_pending_loads(
                                    pre.pending_loads,
                                    #[trigger] r[p],
                                    16,
                                )
                                &&& forall|a: int|
                                    r[p] <= a < r[p] + 16 ==> #[trigger] smem_byte_readable(
                                        vc_w,
                                        acq_w,
                                        pre,
                                        a,
                                        false,
                                    )
                            })
                        &&& warp_mat::destinations(w_ws, dst_r4)
                        &&& fp.subset_of(halves.dom())
                        &&& (forall|lane: int|
                            0 <= lane < 32 ==> {
                                &&& (#[trigger] w_post[lane]) == warp_mat::loaded(
                                    w_pre[lane],
                                    halves,
                                    r,
                                    dst_r4,
                                    trans,
                                    lane,
                                )
                                &&& post.ideal_regs[leader + lane] == pre.ideal_regs[leader + lane]
                                &&& (forall|i: int, h: int|
                                    0 <= i < 4 && 0 <= h < 2 ==> {
                                        let ma = #[trigger] warp_mat::matrix_addr(
                                            r,
                                            trans,
                                            lane,
                                            i,
                                            h,
                                        );
                                        &&& smem_ideal_typed(
                                            Storage::Bf16,
                                            pre.smem_ideal,
                                            ma,
                                        ) is Some
                                        &&& post.packed_regs[leader + lane].get((dst_r4[i].id, h))
                                            == smem_ideal_typed(Storage::Bf16, pre.smem_ideal, ma)
                                    })
                                &&& (forall|k: (u32, int)|
                                    k.0 != dst_r4[0].id && k.0 != dst_r4[1].id && k.0
                                        != dst_r4[2].id && k.0 != dst_r4[3].id ==> (
                                    #[trigger] post.packed_regs[leader + lane].get(k))
                                        == pre.packed_regs[leader + lane].get(k))
                            })
                        &&& post == (CtaState {
                            threads: post.threads,
                            ideal_regs: post.ideal_regs,
                            packed_regs: post.packed_regs,
                            smem_last_reads: record_smem_reads_rows(
                                pre.smem_last_reads,
                                row_set,
                                leader as nat,
                                clk_w,
                            ),
                            vclock: next_vclock,
                            tma_acquired: next_acq,
                            wgmma_unfenced_f: next_unf_f,
                            wgmma_unfenced_r: next_unf_r,
                            ..pre
                        })
                    },
                    KernelInst::StMatrixX4B16 { addr_r, vals_r4, trans } => {
                        let r = warp_mat::rows(w_ws, addr_r);
                        let fp = warp_mat::footprint(r);
                        let next_halves = warp_mat::stored(w_ws, halves, r, vals_r4, trans);
                        let written_bytes = fp.union(fp.map(|a: int| a + 1));
                        let next_last_write = Map::new(
                            pre.smem_last_write.dom().union(written_bytes),
                            |a: int|
                                if written_bytes.contains(a) {
                                    (leader as nat, clk_w)
                                } else {
                                    pre.smem_last_write[a]
                                },
                        );
                        let next_last_reads = Map::new(
                            pre.smem_last_reads.dom().difference(written_bytes),
                            |a: int| pre.smem_last_reads[a],
                        );
                        let next_tma_sync = Map::new(
                            pre.smem_tma_sync.dom().difference(written_bytes),
                            |a: int| pre.smem_tma_sync[a],
                        );
                        &&& (exists|rid: u32|
                            match #[trigger] placement::general_binding(l, place, rid) {
                                Some(range) => warp_mat::valid_rows(range, w_ws, addr_r),
                                None => false,
                            })
                        &&& (forall|p: int|
                            0 <= p < 32 ==> {
                                &&& smem_free_of_pending_loads(
                                    pre.pending_loads,
                                    #[trigger] r[p],
                                    16,
                                )
                                &&& smem_free_of_unread_stores(pre.pending_stores, r[p], 16)
                                &&& smem_free_of_pending_wgmma(pre.pending_wgmmas, r[p], 16)
                                &&& forall|a: int|
                                    r[p] <= a < r[p] + 16 ==> #[trigger] smem_byte_writable(
                                        vc_w,
                                        acq_w,
                                        pre,
                                        a,
                                        false,
                                    )
                            })
                        &&& warp_mat::disjoint_rows(r) && warp_mat::sources(w_ws, vals_r4)
                        &&& (forall|lane: int|
                            0 <= lane < 32 ==> (#[trigger] w_post[lane]) == spec_with_pc(
                                w_pre[lane],
                                pc + 1,
                            ))
                        &&& (forall|a: int| #[trigger]
                            fp.contains(a) ==> post.smem.get(a) == Some(
                                (next_halves[a] % 256) as int,
                            ) && post.smem.get(a + 1) == Some((next_halves[a] / 256) as int))
                        &&& (forall|a: int|
                            !fp.contains(a) && !fp.contains(a - 1) ==> (#[trigger] post.smem.get(a))
                                == pre.smem.get(a))
                        &&& (forall|lane: int, i: int, h: int|
                            0 <= lane < 32 && 0 <= i < 4 && 0 <= h < 2 ==> {
                                let ma = #[trigger] warp_mat::matrix_addr(r, trans, lane, i, h);
                                &&& pre.packed_regs[leader + lane].dom().contains(
                                    (vals_r4[i].id, h),
                                )
                                &&& post.smem_ideal.get(ma) == Some(
                                    (
                                        Storage::Bf16,
                                        pre.packed_regs[leader + lane][(vals_r4[i].id, h)],
                                    ),
                                )
                                &&& post.smem_ideal.get(ma + 1) is None
                                &&& post.smem_unpublished_generic.get(ma) == Some(
                                    (leader + lane) as nat,
                                )
                                &&& post.smem_unpublished_generic.get(ma + 1) == Some(
                                    (leader + lane) as nat,
                                )
                            })
                        &&& (forall|a: int|
                            !fp.contains(a) && !fp.contains(a - 1) ==> (
                            #[trigger] post.smem_ideal.get(a)) == pre.smem_ideal.get(a)
                                && post.smem_unpublished_generic.get(a)
                                == pre.smem_unpublished_generic.get(a))
                        &&& post == (CtaState {
                            threads: post.threads,
                            smem: post.smem,
                            smem_ideal: post.smem_ideal,
                            smem_last_write: next_last_write,
                            smem_last_reads: next_last_reads,
                            smem_tma_sync: next_tma_sync,
                            smem_unpublished_generic: post.smem_unpublished_generic,
                            vclock: next_vclock,
                            tma_acquired: next_acq,
                            wgmma_unfenced_f: next_unf_f,
                            wgmma_unfenced_r: next_unf_r,
                            ..pre
                        })
                    },
                    KernelInst::MmaSyncBf16M16N8K16 { d_f4, .. } => {
                        let r = crate::warp::r_bank(w_pre);
                        let f = crate::warp::f_bank(w_pre);
                        let arch = contexts[leader].target_arch;
                        let ord = pre.mma_ordinal[g];
                        let w_writes = Seq::new(
                            32,
                            |lane: int|
                                Seq::new(
                                    4,
                                    |i: int|
                                        {
                                            let (row, col) = crate::fragments::cd_coord(lane, i);
                                            let dot = crate::fragments::mma_dot(
                                                inst,
                                                r,
                                                f,
                                                row,
                                                col,
                                            );
                                            let word = resolve_bf16_dot(
                                                dot,
                                                arch,
                                                (svc.mma_choices)(c, g, ord, row, col),
                                            )->Some_0;
                                            (d_f4[i], word)
                                        },
                                ),
                        );
                        &&& crate::warp::warp_ready(lines, w_pre)
                        &&& crate::fragments::mma_operands(inst, r, f)
                        &&& (forall|row: int, col: int|
                            0 <= row < 16 && 0 <= col < 8 ==> #[trigger] resolve_bf16_dot(
                                crate::fragments::mma_dot(inst, r, f, row, col),
                                arch,
                                (svc.mma_choices)(c, g, ord, row, col),
                            ) is Some)
                        &&& w_post == crate::warp::commit(w_pre, w_writes)
                        &&& warp_mma::ideal_inputs(inst, w_ws, w_packed)
                        &&& w_iv_post == warp_mma::ideal_commit(inst, w_ws, w_packed)
                        &&& post == (CtaState {
                            threads: post.threads,
                            ideal_regs: post.ideal_regs,
                            vclock: next_vclock,
                            tma_acquired: next_acq,
                            wgmma_unfenced_f: next_unf_f,
                            wgmma_unfenced_r: next_unf_r,
                            mma_ordinal: pre.mma_ordinal.update(g, ord + 1),
                            ..pre
                        })
                    },
                    _ => false,
                }
            },
            _ => false,
        }
    }
}

pub open spec fn wgmma_n_dim(inst: KernelInst) -> int {
    match inst {
        KernelInst::WgmmaMmaAsyncSsBf16 { n_dim, .. }
        | KernelInst::WgmmaMmaAsyncRsBf16 { n_dim, .. } => n_dim as int,
        _ => 0,
    }
}

pub open spec fn wgmma_d_regs(inst: KernelInst) -> Seq<RegF32> {
    match inst {
        KernelInst::WgmmaMmaAsyncSsBf16 { d_regs, .. }
        | KernelInst::WgmmaMmaAsyncRsBf16 { d_regs, .. } => d_regs@,
        _ => Seq::empty(),
    }
}

pub open spec fn wgmma_scale_d(inst: KernelInst) -> bool {
    match inst {
        KernelInst::WgmmaMmaAsyncSsBf16 { scale_d, .. }
        | KernelInst::WgmmaMmaAsyncRsBf16 { scale_d, .. } => scale_d,
        _ => false,
    }
}

pub open spec fn wgmma_desc_b(inst: KernelInst) -> Reg64 {
    match inst {
        KernelInst::WgmmaMmaAsyncSsBf16 { desc_b, .. }
        | KernelInst::WgmmaMmaAsyncRsBf16 { desc_b, .. } => desc_b,
        _ => Reg64 { id: 0 },
    }
}

#[verifier::opaque]
pub open spec fn cta_step_warpgroup(
    l: &CoreLaunch,
    svc: AsyncService,
    c: int,
    place: Placement,
    lines: Seq<FlatPtxLine>,
    pre: CtaState,
    post: CtaState,
    g: int,
    pc: nat,
) -> bool {
    let n = pre.threads.len();
    0 <= g && 128 * g + 128 <= n && pc < lines.len() && {
        let leader = 128 * g;
        let wg_pre = pre.threads.subrange(leader, leader + 128);
        let halves = smem_halves(pre.smem);
        let vc_wg = vclock_join_range(pre.vclock, leader, leader + 128, n);
        let acq_wg = tma_acq_join_range(pre.tma_acquired, leader, leader + 128);
        let clk_wg = vc_wg[leader] + 1;
        let vc_after = vc_wg.update(leader, clk_wg);
        let next_vclock = Seq::new(
            n,
            |t: int|
                if leader <= t < leader + 128 {
                    vc_after
                } else {
                    pre.vclock[t]
                },
        );
        let next_acq = Seq::new(
            n,
            |t: int|
                if leader <= t < leader + 128 {
                    acq_wg
                } else {
                    pre.tma_acquired[t]
                },
        );
        let adv_threads = Seq::new(
            n,
            |t: int|
                if leader <= t < leader + 128 {
                    spec_with_pc(pre.threads[t], pc + 1)
                } else {
                    pre.threads[t]
                },
        );
        &&& (forall|t: int|
            0 <= t < 128 ==> (#[trigger] wg_pre[t]).pc == pc && pre.wg_branch_history[leader + t]
                == pre.wg_branch_history[leader])
        &&& match lines[pc as int] {
            FlatPtxLine::Inst { inst: KernelInst::WgmmaFence } => {
                post == (CtaState {
                    threads: adv_threads,
                    vclock: next_vclock,
                    tma_acquired: next_acq,
                    wgmma_seen_fence: pre.wgmma_seen_fence.update(g, true),
                    wgmma_unfenced_f: pre.wgmma_unfenced_f.update(g, Set::empty()),
                    wgmma_unfenced_r: pre.wgmma_unfenced_r.update(g, Set::empty()),
                    ..pre
                })
            },
            FlatPtxLine::Inst { inst: KernelInst::WgmmaCommitGroup } => {
                let gid = pre.next_wgmma_group[g];
                let committed = Seq::new(
                    pre.pending_wgmmas.len(),
                    |i: int|
                        if pre.pending_wgmmas[i].warpgroup == g as nat
                            && pre.pending_wgmmas[i].group_id is None {
                            PendingWgmma { group_id: Some(gid), ..pre.pending_wgmmas[i] }
                        } else {
                            pre.pending_wgmmas[i]
                        },
                );
                post == (CtaState {
                    threads: adv_threads,
                    vclock: next_vclock,
                    tma_acquired: next_acq,
                    pending_wgmmas: committed,
                    next_wgmma_group: pre.next_wgmma_group.update(g, gid + 1),
                    ..pre
                })
            },
            FlatPtxLine::Inst { inst: KernelInst::WgmmaWaitGroup { max_pending } } => {
                let cutoff = if pre.next_wgmma_group[g] > max_pending as nat {
                    (pre.next_wgmma_group[g] - max_pending as nat) as nat
                } else {
                    0nat
                };
                let retired_threads0 = wgmma_retire_threads(
                    pre.pending_wgmmas,
                    g,
                    cutoff,
                    pre.threads,
                );
                let retired_threads = Seq::new(
                    n,
                    |t: int|
                        if leader <= t < leader + 128 {
                            spec_with_pc(retired_threads0[t], pc + 1)
                        } else {
                            retired_threads0[t]
                        },
                );
                let retired_ideals = wgmma_retire_ideals(
                    pre.pending_wgmmas,
                    g,
                    cutoff,
                    pre.ideal_regs,
                );
                let retired_rows = retired_wgmma_rows(pre.pending_wgmmas, g, cutoff);
                let remaining = pre.pending_wgmmas.filter(
                    |p: PendingWgmma| !wgmma_is_retired(p, g, cutoff),
                );
                &&& max_pending <= WGMMA_MAX_PENDING
                &&& post == (CtaState {
                    threads: retired_threads,
                    ideal_regs: retired_ideals,
                    smem_last_reads: record_smem_reads_rows(
                        pre.smem_last_reads,
                        retired_rows,
                        leader as nat,
                        clk_wg,
                    ),
                    vclock: next_vclock,
                    tma_acquired: next_acq,
                    pending_wgmmas: remaining,
                    ..pre
                })
            },
            FlatPtxLine::Inst { inst: KernelInst::SetMaxNReg { regs, is_inc } } => {
                &&& spec_setmaxnreg_pre_ok(l, pre, n, g, regs, is_inc)
                &&& post == (CtaState {
                    threads: adv_threads,
                    wg_reg_cap: pre.wg_reg_cap.insert(g as nat, regs as nat),
                    ..pre
                })
            },
            FlatPtxLine::Inst { inst } if wgmma_ret::issue(inst) => {
                let n_dim = wgmma_n_dim(inst);
                let d_regs = wgmma_d_regs(inst);
                let scale_d = wgmma_scale_d(inst);
                let desc_b = wgmma_desc_b(inst);
                let wb = spec_current_rd(wg_pre[0], desc_b)->Ok_0;
                let ord = pre.wgmma_ordinal[g];
                let d_id_set = regf32_seq_set(d_regs);
                let a_id_set = match inst {
                    KernelInst::WgmmaMmaAsyncRsBf16 { a_r4, .. } => Set::empty().insert(
                        a_r4[0].id,
                    ).insert(a_r4[1].id).insert(a_r4[2].id).insert(a_r4[3].id),
                    _ => Set::empty(),
                };
                let b_rows = set_int_range(0, 4294967296).filter(
                    |a: int|
                        exists|col: int, k: int|
                            wgmma_desc::coordinate(n_dim, col, k) && #[trigger] general_wgmma_row(
                                l,
                                place,
                                wb,
                                n_dim,
                                col,
                                k,
                            ) == Some(a),
                );
                let smem_rows = match inst {
                    KernelInst::WgmmaMmaAsyncSsBf16 { desc_a, .. } => {
                        let wa = spec_current_rd(wg_pre[0], desc_a)->Ok_0;
                        let a_rows = set_int_range(0, 4294967296).filter(
                            |a: int|
                                exists|row: int, k: int|
                                    wgmma_desc::coordinate(64, row, k)
                                        && #[trigger] general_wgmma_row(l, place, wa, 64, row, k)
                                        == Some(a),
                        );
                        a_rows.union(b_rows)
                    },
                    _ => b_rows,
                };
                &&& l.target_arch.spec_supports_wgmma()
                &&& wgmma_qualified(inst)
                &&& spec_wgmma_bf16_width(n_dim)
                &&& d_regs.len() == n_dim / 2
                &&& spec_wgmma_reg_cap_ok(l, lines, pre.wg_reg_cap, g as nat, n_dim)
                &&& pre.wgmma_seen_fence[g]
                &&& (forall|i: int|
                    0 <= i < d_regs.len() ==> !pre.wgmma_unfenced_f[g].contains(
                        (#[trigger] d_regs[i]).id,
                    ))
                &&& (forall|i: int, j: int|
                    0 <= i < j < d_regs.len() ==> (#[trigger] d_regs[i]).id != (
                    #[trigger] d_regs[j]).id)
                &&& (forall|t: int, i: int|
                    #![trigger wg_pre[t], d_regs[i]]
                    0 <= t < 128 && 0 <= i < d_regs.len() ==> d_regs[i].id < wg_pre[t].f.len())
                &&& (forall|pi: int|
                    0 <= pi < pre.pending_wgmmas.len() && (
                    #[trigger] pre.pending_wgmmas[pi]).warpgroup == g as nat ==> (forall|di: int|
                        0 <= di < d_regs.len() && pre.pending_wgmmas[pi].d_reg_ids.contains(
                            (#[trigger] d_regs[di]).id,
                        ) ==> pre.pending_wgmmas[pi].n_dim == n_dim as u32))
                &&& match inst {
                    KernelInst::WgmmaMmaAsyncSsBf16 { desc_a, trans_a, trans_b, .. } => {
                        !trans_a && !trans_b && general_wgmma_tile_readable(
                            l,
                            place,
                            wg_pre,
                            vc_wg,
                            acq_wg,
                            pre,
                            halves,
                            desc_a,
                            64,
                        )
                    },
                    KernelInst::WgmmaMmaAsyncRsBf16 { a_r4, trans_b, .. } => {
                        !trans_b && (forall|j: int|
                            0 <= j < 4 ==> !pre.wgmma_unfenced_r[g].contains(
                                (#[trigger] a_r4[j]).id,
                            )) && (forall|t: int, j: int|
                            #![trigger wg_pre[t], a_r4[j]]
                            0 <= t < 128 && 0 <= j < 4 ==> spec_current_r(wg_pre[t], a_r4[j]) is Ok
                                && warp_mma::packed_pair(pre.packed_regs[leader + t], a_r4[j].id))
                    },
                    _ => false,
                }
                &&& general_wgmma_tile_readable(
                    l,
                    place,
                    wg_pre,
                    vc_wg,
                    acq_wg,
                    pre,
                    halves,
                    desc_b,
                    n_dim,
                )
                &&& exists|pw: PendingWgmma|
                    {
                        &&& pw.warpgroup == g as nat
                        &&& pw.n_dim == n_dim as u32
                        &&& pw.group_id is None
                        &&& pw.smem_rows == smem_rows
                        &&& pw.d_reg_ids == d_id_set
                        &&& pw.a_reg_ids == a_id_set
                        &&& pw.result_words.len() == 128
                        &&& pw.result_ideals.len() == 128
                        &&& (forall|t: int|
                            0 <= t < 128 ==> (#[trigger] pw.result_words[t]).dom() == d_id_set && (
                            #[trigger] pw.result_ideals[t]).dom() == d_id_set)
                        &&& (forall|row: int, col: int|
                            0 <= row < 64 && 0 <= col < n_dim ==> {
                                let (t, i) = #[trigger] wg::d_slot(row, col);
                                let d_reg = d_regs[i];
                                let pre_iv = IdealValues {
                                    regs: pre.ideal_regs[leader + t],
                                    words: pre.global_ideal,
                                };
                                let a_seq = Seq::new(
                                    16,
                                    |k: int|
                                        match inst {
                                            KernelInst::WgmmaMmaAsyncSsBf16 { desc_a, .. } => {
                                                let wa = spec_current_rd(wg_pre[0], desc_a)->Ok_0;
                                                halves[general_wgmma_half_addr(
                                                    l,
                                                    place,
                                                    wa,
                                                    64,
                                                    row,
                                                    k,
                                                )]
                                            },
                                            KernelInst::WgmmaMmaAsyncRsBf16 { a_r4, .. } => {
                                                let (u, j, h) = wg::a_slot(row, k);
                                                crate::fragments::bf16_half(
                                                    spec_current_r(wg_pre[u], a_r4[j])->Ok_0 as u32,
                                                    h,
                                                )
                                            },
                                            _ => 0u16,
                                        },
                                );
                                let b_seq = Seq::new(
                                    16,
                                    |k: int|
                                        halves[general_wgmma_half_addr(
                                            l,
                                            place,
                                            wb,
                                            n_dim,
                                            col,
                                            k,
                                        )],
                                );
                                let (c_ok, c_bits, c_ideal_opt) = match wgmma_latest_pending(
                                    pre.pending_wgmmas,
                                    g,
                                    d_reg.id,
                                ) {
                                    Some(prev_pw) => (
                                        prev_pw.result_words[t].dom().contains(d_reg.id)
                                            && prev_pw.result_ideals[t].dom().contains(d_reg.id),
                                        if prev_pw.result_words[t].dom().contains(d_reg.id) {
                                            prev_pw.result_words[t][d_reg.id] as u32
                                        } else {
                                            0u32
                                        },
                                        prev_pw.result_ideals[t].get(d_reg.id),
                                    ),
                                    None => (
                                        spec_current_f(wg_pre[t], d_reg) is Ok,
                                        match spec_current_f(wg_pre[t], d_reg) {
                                            Ok(v) => v as u32,
                                            Err(_) => 0u32,
                                        },
                                        ideal_reg(wg_pre[t], pre_iv, d_reg),
                                    ),
                                };
                                let acc_bits = if scale_d {
                                    c_bits
                                } else {
                                    0u32
                                };
                                let acc_ideal = if scale_d {
                                    c_ideal_opt->Some_0
                                } else {
                                    Cut::point(0real)
                                };
                                let dot_ideal = acc_ideal.add(
                                    quantity::sum_cuts(
                                        16,
                                        |k: int|
                                            {
                                                let ak = match inst {
                                                    KernelInst::WgmmaMmaAsyncSsBf16 {
                                                        desc_a,
                                                        ..
                                                    } => {
                                                        let wa = spec_current_rd(
                                                            wg_pre[0],
                                                            desc_a,
                                                        )->Ok_0;
                                                        smem_ideal_typed(
                                                            Storage::Bf16,
                                                            pre.smem_ideal,
                                                            general_wgmma_half_addr(
                                                                l,
                                                                place,
                                                                wa,
                                                                64,
                                                                row,
                                                                k,
                                                            ),
                                                        )->Some_0
                                                    },
                                                    KernelInst::WgmmaMmaAsyncRsBf16 {
                                                        a_r4,
                                                        ..
                                                    } => {
                                                        let (u, j, h) = wg::a_slot(row, k);
                                                        pre.packed_regs[leader + u][(a_r4[j].id, h)]
                                                    },
                                                    _ => Cut::point(0real),
                                                };
                                                let bk = smem_ideal_typed(
                                                    Storage::Bf16,
                                                    pre.smem_ideal,
                                                    general_wgmma_half_addr(
                                                        l,
                                                        place,
                                                        wb,
                                                        n_dim,
                                                        col,
                                                        k,
                                                    ),
                                                )->Some_0;
                                                ak.mul(bk)
                                            },
                                    ),
                                );
                                let dot = Bf16Dot { a: a_seq, b: b_seq, c: acc_bits };
                                let resolved = resolve_bf16_dot(
                                    dot,
                                    l.target_arch,
                                    (svc.wgmma_choices)(c, g, ord, row, col),
                                );
                                &&& (scale_d ==> c_ok && c_ideal_opt is Some)
                                &&& resolved is Some
                                &&& pw.result_words[t][d_reg.id] == resolved->Some_0 as int
                                &&& pw.result_ideals[t][d_reg.id] == dot_ideal
                            })
                        &&& post == (CtaState {
                            threads: adv_threads,
                            vclock: next_vclock,
                            tma_acquired: next_acq,
                            pending_wgmmas: #[trigger] pre.pending_wgmmas.push(pw),
                            wgmma_ordinal: pre.wgmma_ordinal.update(g, ord + 1),
                            ..pre
                        })
                    }
            },
            _ => false,
        }
    }
}

/// Opaque precondition for `SetMaxNReg` inside `cta_step_warpgroup`: enforces architectural
/// bounds, single reallocation per warpgroup, monotonicity, and dynamic CTA pool conservation.
#[verifier::opaque]
pub open spec fn spec_setmaxnreg_pre_ok(
    l: &CoreLaunch,
    pre: CtaState,
    n: nat,
    g: int,
    regs: u32,
    is_inc: bool,
) -> bool {
    let hw = spec_hw_profile(l.target_arch);
    &&& l.target_arch.spec_supports_setmaxnreg()
    &&& n % 128 == 0
    &&& 24 <= regs <= 256 && regs % 8 == 0
    &&& l.maxnreg is Some
    &&& !pre.wg_reg_cap.dom().contains(g as nat)
    &&& {
        let base = l.maxnreg->Some_0 as nat;
        let cur = spec_wg_regs(pre.wg_reg_cap, g as nat, base);
        let next_cap = pre.wg_reg_cap.insert(g as nat, regs as nat);
        let n_wgs = (n / 128) as nat;
        &&& 24 <= base <= 256 && base % 8 == 0
        &&& if is_inc {
            regs as nat >= cur
        } else {
            regs as nat <= cur
        }
        &&& spec_cta_wg_reg_sum(next_cap, n_wgs, base) <= n_wgs * 128 * base
        &&& spec_cta_wg_reg_sum(next_cap, n_wgs, base) <= hw.caps.max_regs_per_cta as nat
    }
}

/// Opaque WGMMA accumulator register-cap floor for `setmaxnreg` programs.
#[verifier::opaque]
pub open spec fn spec_wgmma_reg_cap_ok(
    l: &CoreLaunch,
    lines: Seq<FlatPtxLine>,
    wg_reg_cap: Map<nat, nat>,
    g: nat,
    n_dim: int,
) -> bool {
    has_setmaxnreg(lines) ==> l.maxnreg is Some && spec_wg_regs(
        wg_reg_cap,
        g,
        l.maxnreg->Some_0 as nat,
    ) >= (n_dim / 2) as nat
}

} // verus!
