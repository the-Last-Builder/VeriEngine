//! Constructive Stage-1 shared operand issue.
use super::cta_wgmma_model::*;
use super::cta_wgmma_model_ss::*;
use super::cta_wgmma_model_ss_pending::*;
use crate::tiled::pipeline::cta_wf::*;
use crate::tiled::pipeline::cta_wgmma_model::*;
use verikernel_model::fragments::warpgroup as wg;
use verikernel_model::hardware::tensor::*;
use verikernel_model::hardware::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::warp::descriptor as wgmma_desc;
use verimath_model::analysis::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use vstd::prelude::*;
use vstd::set_lib::*;

verus! {

#[verifier::opaque]
spec fn wg_ss_a_seq(env: WgModelEnv, halves: Map<int, u16>, wa: int, row: int) -> Seq<u16> {
    Seq::new(16, |k: int| halves[general_wgmma_half_addr(&env.l, env.place, wa, 64, row, k)])
}

#[verifier::opaque]
spec fn wg_ss_b_seq(env: WgModelEnv, halves: Map<int, u16>, wb: int, col: int) -> Seq<u16> {
    Seq::new(16, |k: int| halves[general_wgmma_half_addr(&env.l, env.place, wb, 64, col, k)])
}

#[verifier::opaque]
spec fn wg_ss_sum_cuts(
    env: WgModelEnv,
    smem_ideal: Map<int, (Storage, Cut)>,
    wa: int,
    wb: int,
    row: int,
    col: int,
) -> Cut {
    quantity::sum_cuts(
        16,
        |k: int|
            smem_ideal_typed(
                Storage::Bf16,
                smem_ideal,
                general_wgmma_half_addr(&env.l, env.place, wa, 64, row, k),
            )->Some_0.mul(
                smem_ideal_typed(
                    Storage::Bf16,
                    smem_ideal,
                    general_wgmma_half_addr(&env.l, env.place, wb, 64, col, k),
                )->Some_0,
            ),
    )
}

/// Constructive existence of `cta_step_warpgroup` for Stage-1 `WgmmaMmaAsyncSsBf16`.
proof fn lemma_ss_pack_cell(
    env: WgModelEnv,
    a: WgSsArgs,
    pre: CtaState,
    pw: PendingWgmma,
    row: int,
    col: int,
)
    requires
        cta_state_shapes(pre, env.n),
        0 <= a.wg,
        128 * a.wg + 128 <= env.n,
        0 <= row < 64,
        0 <= col < 64,
        wgmma_ss_cell_ready(env, a, pre, row, col),
        wgmma_ss_cell_ok(env, a, pre, pw, row, col),
    ensures
        ({
            let leader = 128 * a.wg;
            let wg_pre = pre.threads.subrange(leader, leader + 128);
            let halves = smem_halves(pre.smem);
            let ord = pre.wgmma_ordinal[a.wg];
            let wa = spec_current_rd(pre.threads[leader], a.desc_a)->Ok_0;
            let wb = spec_current_rd(pre.threads[leader], a.desc_b)->Ok_0;
            let (lt, ai) = wg::d_slot(row, col);
            let d_reg = a.d_regs[ai];
            let pre_iv = IdealValues { regs: pre.ideal_regs[leader + lt], words: pre.global_ideal };
            let (c_ok, c_bits, c_ideal_opt) = if !a.scale_d {
                (true, 0u32, Some(Cut::point(0real)))
            } else {
                match wgmma_latest_pending(pre.pending_wgmmas, a.wg, d_reg.id) {
                    Some(prev) => (
                        prev.result_words[lt].dom().contains(d_reg.id)
                            && prev.result_ideals[lt].dom().contains(d_reg.id),
                        if prev.result_words[lt].dom().contains(d_reg.id) {
                            prev.result_words[lt][d_reg.id] as u32
                        } else {
                            0u32
                        },
                        prev.result_ideals[lt].get(d_reg.id),
                    ),
                    None => (
                        spec_current_f(wg_pre[lt], d_reg) is Ok,
                        match spec_current_f(wg_pre[lt], d_reg) {
                            Ok(v) => v as u32,
                            Err(_) => 0u32,
                        },
                        ideal_reg(wg_pre[lt], pre_iv, d_reg),
                    ),
                }
            };
            let dot = Bf16Dot {
                a: wg_ss_a_seq(env, halves, wa, row),
                b: wg_ss_b_seq(env, halves, wb, col),
                c: c_bits,
            };
            let res = resolve_bf16_dot(
                dot,
                env.l.target_arch,
                (env.svc.wgmma_choices)(env.c, a.wg, ord, row, col),
            );
            &&& c_ok && c_ideal_opt is Some && res is Some
            &&& pw.result_words[lt][d_reg.id] == res->Some_0 as int
            &&& pw.result_ideals[lt][d_reg.id] == c_ideal_opt->Some_0.add(
                wg_ss_sum_cuts(env, pre.smem_ideal, wa, wb, row, col),
            )
        }),
{
    hide(general_wgmma_half_addr);
    hide(smem_halves);
    hide(smem_ideal_typed);
    hide(wgmma_latest_pending);
    hide(resolve_bf16_dot);
    reveal(wg_ss_a_seq);
    reveal(wg_ss_b_seq);
    reveal(wg_ss_sum_cuts);
    reveal(wgmma_ss_cell_ready);
    reveal(wgmma_ss_cell_ok);
    lemma_d_slot_bounds(row, col, 64);
    let t = wg::d_slot(row, col).0;
    let leader = 128 * a.wg;
    assert(pre.threads.subrange(leader, leader + 128)[t] == pre.threads[leader + t]);
}

pub proof fn lemma_wg_ss_pack(env: WgModelEnv, a: WgSsArgs, pre: CtaState) -> (post: CtaState)
    requires
        cta_state_shapes(pre, env.n),
        0 <= a.wg && 128 * a.wg + 128 <= env.n && a.spc < env.lines.len(),
        env.l.target_arch.spec_supports_wgmma(),
        spec_wgmma_reg_cap_ok(&env.l, env.lines, pre.wg_reg_cap, a.wg as nat, 64),
        pre.wgmma_seen_fence[a.wg],
        a.d_regs.len() == 32,
        forall|i: int|
            0 <= i < 32 ==> !pre.wgmma_unfenced_f[a.wg].contains((#[trigger] a.d_regs[i]).id),
        forall|i: int, j: int|
            0 <= i < j < 32 ==> (#[trigger] a.d_regs[i]).id != (#[trigger] a.d_regs[j]).id,
        forall|lt: int, i: int|
            #![trigger pre.threads[128 * a.wg + lt], a.d_regs[i]]
            0 <= lt < 128 && 0 <= i < 32 ==> a.d_regs[i].id < pre.threads[128 * a.wg + lt].f.len(),
        forall|pi: int|
            0 <= pi < pre.pending_wgmmas.len() && (#[trigger] pre.pending_wgmmas[pi]).warpgroup
                == a.wg as nat ==> forall|di: int|
                0 <= di < 32 && pre.pending_wgmmas[pi].d_reg_ids.contains(
                    (#[trigger] a.d_regs[di]).id,
                ) ==> pre.pending_wgmmas[pi].n_dim == 64u32,
        forall|lt: int|
            0 <= lt < 128 ==> (#[trigger] pre.threads[128 * a.wg + lt]).pc == a.spc
                && pre.wg_branch_history[128 * a.wg + lt] == pre.wg_branch_history[128 * a.wg],
        match env.lines[a.spc as int] {
            FlatPtxLine::Inst {
                inst: KernelInst::WgmmaMmaAsyncSsBf16 {
                    d_regs: dr,
                    desc_a: da,
                    desc_b: db,
                    n_dim: 64,
                    scale_d: sd,
                    trans_a: false,
                    trans_b: false,
                },
            } => dr@ == a.d_regs && da == a.desc_a && db == a.desc_b && sd == a.scale_d,
            _ => false,
        },
        ({
            let leader = 128 * a.wg;
            let wg_pre = pre.threads.subrange(leader, leader + 128);
            let vc_wg = vclock_join_range(pre.vclock, leader, leader + 128, env.n);
            let acq_wg = tma_acq_join_range(pre.tma_acquired, leader, leader + 128);
            let halves = smem_halves(pre.smem);
            general_wgmma_tile_readable(
                &env.l,
                env.place,
                wg_pre,
                vc_wg,
                acq_wg,
                pre,
                halves,
                a.desc_a,
                64,
            ) && general_wgmma_tile_readable(
                &env.l,
                env.place,
                wg_pre,
                vc_wg,
                acq_wg,
                pre,
                halves,
                a.desc_b,
                64,
            )
        }),
        forall|row: int, col: int|
            0 <= row < 64 && 0 <= col < 64 ==> #[trigger] wgmma_ss_cell_ready(
                env,
                a,
                pre,
                row,
                col,
            ),
    ensures
        env.step_wg(pre, post, a.wg, a.spc),
{
    hide(general_wgmma_row);
    hide(general_wgmma_half_addr);
    hide(general_wgmma_tile_readable);
    hide(smem_halves);
    hide(smem_ideal_typed);
    hide(wgmma_latest_pending);
    hide(resolve_bf16_dot);
    lemma_wg_ss_pack_pw_props(env, a, pre);
    let leader = 128 * a.wg;
    let wg_pre = pre.threads.subrange(leader, leader + 128);
    let halves = smem_halves(pre.smem);
    let vc_wg = vclock_join_range(pre.vclock, leader, leader + 128, env.n);
    let acq_wg = tma_acq_join_range(pre.tma_acquired, leader, leader + 128);
    lemma_vclock_join_ge_wf(pre.vclock, leader, leader + 128, env.n, leader, leader);
    let vc_after = vc_wg.update(leader, vc_wg[leader] + 1);
    let pw = wgmma_ss_pack_pw(env, a, pre);
    let post = CtaState {
        threads: Seq::new(
            env.n,
            |t: int|
                if leader <= t < leader + 128 {
                    spec_with_pc(pre.threads[t], a.spc + 1)
                } else {
                    pre.threads[t]
                },
        ),
        vclock: Seq::new(
            env.n,
            |t: int|
                if leader <= t < leader + 128 {
                    vc_after
                } else {
                    pre.vclock[t]
                },
        ),
        tma_acquired: Seq::new(
            env.n,
            |t: int|
                if leader <= t < leader + 128 {
                    acq_wg
                } else {
                    pre.tma_acquired[t]
                },
        ),
        pending_wgmmas: pre.pending_wgmmas.push(pw),
        wgmma_ordinal: pre.wgmma_ordinal.update(a.wg, pre.wgmma_ordinal[a.wg] + 1),
        ..pre
    };
    assert(env.step_wg(pre, post, a.wg, a.spc)) by {
        reveal(cta_step_warpgroup);
        let inst = env.lines[a.spc as int]->Inst_inst;
        assert forall|t: int| 0 <= t < 128 implies (#[trigger] wg_pre[t]) == pre.threads[leader
            + t] by {}
        assert(wgmma_qualified(inst) && verikernel_model::warp::retirement::issue(inst));
        assert(wgmma_n_dim(inst) == 64 && wgmma_d_regs(inst) == a.d_regs && wgmma_scale_d(inst)
            == a.scale_d && wgmma_desc_b(inst) == a.desc_b);
        let wa = spec_current_rd(pre.threads[leader], a.desc_a)->Ok_0;
        let wb = spec_current_rd(pre.threads[leader], a.desc_b)->Ok_0;
        let a_rows = set_int_range(0, 4294967296).filter(
            |x: int|
                exists|row: int, k: int|
                    wgmma_desc::coordinate(64, row, k) && #[trigger] general_wgmma_row(
                        &env.l,
                        env.place,
                        wa,
                        64,
                        row,
                        k,
                    ) == Some(x),
        );
        let b_rows = set_int_range(0, 4294967296).filter(
            |x: int|
                exists|col: int, k: int|
                    wgmma_desc::coordinate(64, col, k) && #[trigger] general_wgmma_row(
                        &env.l,
                        env.place,
                        wb,
                        64,
                        col,
                        k,
                    ) == Some(x),
        );
        assert(pw.smem_rows =~= a_rows.union(b_rows));
        assert forall|f: spec_fn(int) -> bool|
            (forall|x: int| 0 <= x < 4294967296 ==> #[trigger] f(x) == a_rows.contains(x)) implies (
        #[trigger] set_int_range(0, 4294967296).filter(f)) == a_rows by {
            assert(set_int_range(0, 4294967296).filter(f) =~= a_rows);
        }
        assert forall|f: spec_fn(int) -> bool|
            (forall|x: int| 0 <= x < 4294967296 ==> #[trigger] f(x) == b_rows.contains(x)) implies (
        #[trigger] set_int_range(0, 4294967296).filter(f)) == b_rows by {
            assert(set_int_range(0, 4294967296).filter(f) =~= b_rows);
        }
        assert forall|f: spec_fn(int) -> ThreadState|
            (forall|k: int| 0 <= k < env.n ==> #[trigger] f(k) == post.threads[k]) implies (
        #[trigger] Seq::new(env.n, f)) == post.threads by {
            assert(Seq::new(env.n, f) =~= post.threads);
        }
        assert forall|f: spec_fn(int) -> Seq<nat>|
            (forall|k: int| 0 <= k < env.n ==> #[trigger] f(k) == post.vclock[k]) implies (
        #[trigger] Seq::new(env.n, f)) == post.vclock by {
            assert(Seq::new(env.n, f) =~= post.vclock);
        }
        assert forall|f: spec_fn(int) -> Map<int, nat>|
            (forall|k: int| 0 <= k < env.n ==> #[trigger] f(k) == post.tma_acquired[k]) implies (
        #[trigger] Seq::new(env.n, f)) == post.tma_acquired by {
            assert(Seq::new(env.n, f) =~= post.tma_acquired);
        }
        assert forall|row: int, col: int, f: spec_fn(int) -> u16|
            #![trigger wg::d_slot(row, col), Seq::new(16, f)]
            0 <= row < 64 && 0 <= col < 64 && (forall|k: int|
                0 <= k < 16 ==> #[trigger] f(k) == halves[general_wgmma_half_addr(
                    &env.l,
                    env.place,
                    wa,
                    64,
                    row,
                    k,
                )]) implies Seq::new(16, f) == wg_ss_a_seq(env, halves, wa, row) by {
            reveal(wg_ss_a_seq);
            assert(Seq::new(16, f) =~= wg_ss_a_seq(env, halves, wa, row));
        }
        assert forall|row: int, col: int, f: spec_fn(int) -> u16|
            #![trigger wg::d_slot(row, col), Seq::new(16, f)]
            0 <= row < 64 && 0 <= col < 64 && (forall|k: int|
                0 <= k < 16 ==> #[trigger] f(k) == halves[general_wgmma_half_addr(
                    &env.l,
                    env.place,
                    wb,
                    64,
                    col,
                    k,
                )]) implies Seq::new(16, f) == wg_ss_b_seq(env, halves, wb, col) by {
            reveal(wg_ss_b_seq);
            assert(Seq::new(16, f) =~= wg_ss_b_seq(env, halves, wb, col));
        }
        assert forall|row: int, col: int, f: spec_fn(int) -> Cut|
            #![trigger wg::d_slot(row, col), quantity::sum_cuts(16, f)]
            0 <= row < 64 && 0 <= col < 64 && (forall|k: int|
                0 <= k < 16 ==> #[trigger] f(k) == smem_ideal_typed(
                    Storage::Bf16,
                    pre.smem_ideal,
                    general_wgmma_half_addr(&env.l, env.place, wa, 64, row, k),
                )->Some_0.mul(
                    smem_ideal_typed(
                        Storage::Bf16,
                        pre.smem_ideal,
                        general_wgmma_half_addr(&env.l, env.place, wb, 64, col, k),
                    )->Some_0,
                )) implies quantity::sum_cuts(16, f) == wg_ss_sum_cuts(
            env,
            pre.smem_ideal,
            wa,
            wb,
            row,
            col,
        ) by {
            reveal(wg_ss_sum_cuts);
            lemma_sum_cuts_ext(
                16,
                f,
                |k: int|
                    smem_ideal_typed(
                        Storage::Bf16,
                        pre.smem_ideal,
                        general_wgmma_half_addr(&env.l, env.place, wa, 64, row, k),
                    )->Some_0.mul(
                        smem_ideal_typed(
                            Storage::Bf16,
                            pre.smem_ideal,
                            general_wgmma_half_addr(&env.l, env.place, wb, 64, col, k),
                        )->Some_0,
                    ),
            );
        }
        let ord = pre.wgmma_ordinal[a.wg];
        assert forall|row: int, col: int| 0 <= row < 64 && 0 <= col < 64 implies {
            let (lt, ai) = #[trigger] wg::d_slot(row, col);
            let d_reg = a.d_regs[ai];
            let pre_iv = IdealValues { regs: pre.ideal_regs[leader + lt], words: pre.global_ideal };
            let (c_ok, c_bits, c_ideal_opt) = if !a.scale_d {
                (true, 0u32, Some(Cut::point(0real)))
            } else {
                match wgmma_latest_pending(pre.pending_wgmmas, a.wg, d_reg.id) {
                    Some(prev) => (
                        prev.result_words[lt].dom().contains(d_reg.id)
                            && prev.result_ideals[lt].dom().contains(d_reg.id),
                        if prev.result_words[lt].dom().contains(d_reg.id) {
                            prev.result_words[lt][d_reg.id] as u32
                        } else {
                            0u32
                        },
                        prev.result_ideals[lt].get(d_reg.id),
                    ),
                    None => (
                        spec_current_f(wg_pre[lt], d_reg) is Ok,
                        match spec_current_f(wg_pre[lt], d_reg) {
                            Ok(v) => v as u32,
                            Err(_) => 0u32,
                        },
                        ideal_reg(wg_pre[lt], pre_iv, d_reg),
                    ),
                }
            };
            let dot = Bf16Dot {
                a: wg_ss_a_seq(env, halves, wa, row),
                b: wg_ss_b_seq(env, halves, wb, col),
                c: c_bits,
            };
            let res = resolve_bf16_dot(
                dot,
                env.l.target_arch,
                (env.svc.wgmma_choices)(env.c, a.wg, ord, row, col),
            );
            &&& c_ok && c_ideal_opt is Some && res is Some
            &&& pw.result_words[lt][d_reg.id] == res->Some_0 as int
            &&& pw.result_ideals[lt][d_reg.id] == c_ideal_opt->Some_0.add(
                wg_ss_sum_cuts(env, pre.smem_ideal, wa, wb, row, col),
            )
        } by {
            assert(wgmma_ss_cell_ready(env, a, pre, row, col) && wgmma_ss_cell_ok(
                env,
                a,
                pre,
                pw,
                row,
                col,
            ));
            lemma_ss_pack_cell(env, a, pre, pw, row, col);
        }
        assert(post.pending_wgmmas == pre.pending_wgmmas.push(pw));
        assert(forall|t: int, i: int|
            #![trigger wg_pre[t], a.d_regs[i]]
            0 <= t < 128 && 0 <= i < 32 ==> a.d_regs[i].id < wg_pre[t].f.len());
        assert(pw.smem_rows =~= set_int_range(0, 4294967296).filter(
            |x: int|
                exists|row: int, k: int|
                    wgmma_desc::coordinate(64, row, k) && #[trigger] general_wgmma_row(
                        &env.l,
                        env.place,
                        spec_current_rd(wg_pre[0], a.desc_a)->Ok_0,
                        64,
                        row,
                        k,
                    ) == Some(x),
        ).union(
            set_int_range(0, 4294967296).filter(
                |x: int|
                    exists|col: int, k: int|
                        wgmma_desc::coordinate(64, col, k) && #[trigger] general_wgmma_row(
                            &env.l,
                            env.place,
                            spec_current_rd(wg_pre[0], a.desc_b)->Ok_0,
                            64,
                            col,
                            k,
                        ) == Some(x),
            ),
        ));
    }
    post
}

} // verus!
