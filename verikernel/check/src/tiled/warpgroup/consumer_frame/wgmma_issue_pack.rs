//! General-warpgroup (`g >= 1`, `n = 128 * W`) constructive `WgmmaMmaAsyncSsBf16`
//! step packer (`lemma_wg_issue_pack`), isolated from `WgPlan` for fast SMT.
use super::wgmma_pack_pw::*;
use super::wgmma_queue::*;
use crate::tiled::pipeline::cta_wf::*;
use crate::tiled::pipeline::cta_wgmma_model::*;
use verikernel_model::fragments::warpgroup as wg;
use verikernel_model::hardware::tensor::Bf16Dot;
use verikernel_model::ideal::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::warp::descriptor as wgmma_desc;
use verikernel_model::*;
use verimath_model::analysis::Cut;
use verimath_model::opspec::value::quantity;
use verimath_model::opspec::Storage;
use vstd::prelude::*;
use vstd::set_lib::*;

verus! {

/// Constructive pack of `cta_step_warpgroup` for `WgmmaMmaAsyncSsBf16` on warpgroup `d.g`.
pub proof fn lemma_wg_issue_pack(d: WgWgmmaDesc, pre: CtaState) -> (post: CtaState)
    requires
        cta_state_shapes(pre, pre.threads.len()),
        0 <= d.g && 128 * d.g + 128 <= pre.threads.len(),
        wg_issue_inst_matches(d),
        d.l.target_arch.spec_supports_wgmma(),
        spec_wgmma_bf16_width(d.n_dim as int),
        d.d_regs.len() == (d.n_dim as int) / 2,
        spec_wgmma_reg_cap_ok(&d.l, d.lines, pre.wg_reg_cap, d.g as nat, d.n_dim as int),
        pre.wgmma_seen_fence[d.g],
        pre.wgmma_unfenced_f[d.g] == Set::<u32>::empty(),
        forall|i: int, j: int|
            0 <= i < j < d.d_regs.len() ==> (#[trigger] d.d_regs[i]).id != (
            #[trigger] d.d_regs[j]).id,
        forall|t: int|
            128 * d.g <= t < 128 * d.g + 128 ==> (#[trigger] pre.threads[t]).pc == d.spc
                && pre.wg_branch_history[t] == pre.wg_branch_history[128 * d.g],
        forall|t: int, i: int|
            128 * d.g <= t < 128 * d.g + 128 && 0 <= i < d.d_regs.len() ==> (
            #[trigger] d.d_regs[i]).id < (#[trigger] pre.threads[t]).f.len(),
        forall|pi: int|
            0 <= pi < pre.pending_wgmmas.len() && (#[trigger] pre.pending_wgmmas[pi]).warpgroup
                == d.g as nat ==> pre.pending_wgmmas[pi].n_dim == d.n_dim,
        ({
            let n = pre.threads.len();
            let leader = 128 * d.g;
            let wg_pre = pre.threads.subrange(leader, leader + 128);
            let halves = smem_halves(pre.smem);
            let vc_wg = vclock_join_range(pre.vclock, leader, leader + 128, n);
            let acq_wg = tma_acq_join_range(pre.tma_acquired, leader, leader + 128);
            &&& general_wgmma_tile_readable(
                &d.l,
                d.place,
                wg_pre,
                vc_wg,
                acq_wg,
                pre,
                halves,
                d.desc_a,
                64,
            )
            &&& general_wgmma_tile_readable(
                &d.l,
                d.place,
                wg_pre,
                vc_wg,
                acq_wg,
                pre,
                halves,
                d.desc_b,
                d.n_dim as int,
            )
        }),
        forall|row: int, col: int|
            0 <= row < 64 && 0 <= col < d.n_dim as int ==> #[trigger] wg_cell_ready(
                d,
                pre,
                row,
                col,
            ),
    ensures
        cta_step_warpgroup(&d.l, d.svc, d.c, d.place, d.lines, pre, post, d.g, d.spc),
{
    let n = pre.threads.len();
    let leader = 128 * d.g;
    lemma_wg_pack_pw_props(d, pre);
    let inst = d.lines[d.spc as int]->Inst_inst;
    let wg_pre = pre.threads.subrange(leader, leader + 128);
    let halves = smem_halves(pre.smem);
    let wa = spec_current_rd(pre.threads[leader], d.desc_a)->Ok_0;
    let wb = spec_current_rd(pre.threads[leader], d.desc_b)->Ok_0;
    let ord = pre.wgmma_ordinal[d.g];
    let pw = wg_pack_pw(d, pre);
    let vc_wg = vclock_join_range(pre.vclock, leader, leader + 128, n);
    let acq_wg = tma_acq_join_range(pre.tma_acquired, leader, leader + 128);
    lemma_vclock_join_ge_wf(pre.vclock, leader, leader + 128, n, leader, leader);
    let vc_after = vc_wg.update(leader, vc_wg[leader] + 1);
    let post = CtaState {
        threads: Seq::new(
            n,
            |t: int|
                if leader <= t < leader + 128 {
                    spec_with_pc(pre.threads[t], d.spc + 1)
                } else {
                    pre.threads[t]
                },
        ),
        vclock: Seq::new(
            n,
            |t: int|
                if leader <= t < leader + 128 {
                    vc_after
                } else {
                    pre.vclock[t]
                },
        ),
        tma_acquired: Seq::new(
            n,
            |t: int|
                if leader <= t < leader + 128 {
                    acq_wg
                } else {
                    pre.tma_acquired[t]
                },
        ),
        pending_wgmmas: pre.pending_wgmmas.push(pw),
        wgmma_ordinal: pre.wgmma_ordinal.update(d.g, ord + 1),
        ..pre
    };
    assert(wg_pre[0] == pre.threads[leader]);
    let a_rows_c = set_int_range(0, 4294967296).filter(
        |a: int|
            exists|row: int, k: int|
                wgmma_desc::coordinate(64, row, k) && #[trigger] general_wgmma_row(
                    &d.l,
                    d.place,
                    wa,
                    64,
                    row,
                    k,
                ) == Some(a),
    );
    let b_rows_c = set_int_range(0, 4294967296).filter(
        |a: int|
            exists|col: int, k: int|
                wgmma_desc::coordinate(d.n_dim as int, col, k) && #[trigger] general_wgmma_row(
                    &d.l,
                    d.place,
                    wb,
                    d.n_dim as int,
                    col,
                    k,
                ) == Some(a),
    );
    assert(pw.smem_rows =~= a_rows_c.union(b_rows_c));
    assert(cta_step_warpgroup(&d.l, d.svc, d.c, d.place, d.lines, pre, post, d.g, d.spc)) by {
        reveal(cta_step_warpgroup);
        assert(wgmma_qualified(inst) && verikernel_model::warp::retirement::issue(inst));
        assert forall|t: int| 0 <= t < 128 implies (#[trigger] wg_pre[t]) == pre.threads[leader
            + t] by {}
        assert forall|f: spec_fn(int) -> bool|
            (forall|a: int|
                0 <= a < 4294967296 ==> #[trigger] f(a) == a_rows_c.contains(a)) implies (
        #[trigger] set_int_range(0, 4294967296).filter(f)) == a_rows_c by {
            assert(set_int_range(0, 4294967296).filter(f) =~= a_rows_c);
        }
        assert forall|f: spec_fn(int) -> bool|
            (forall|a: int|
                0 <= a < 4294967296 ==> #[trigger] f(a) == b_rows_c.contains(a)) implies (
        #[trigger] set_int_range(0, 4294967296).filter(f)) == b_rows_c by {
            assert(set_int_range(0, 4294967296).filter(f) =~= b_rows_c);
        }
        assert forall|f: spec_fn(int) -> ThreadState|
            (forall|k: int| 0 <= k < n ==> #[trigger] f(k) == post.threads[k]) implies (
        #[trigger] Seq::new(n, f)) == post.threads by {
            assert(Seq::new(n, f) =~= post.threads);
        }
        assert forall|f: spec_fn(int) -> Seq<nat>|
            (forall|k: int| 0 <= k < n ==> #[trigger] f(k) == post.vclock[k]) implies (
        #[trigger] Seq::new(n, f)) == post.vclock by {
            assert(Seq::new(n, f) =~= post.vclock);
        }
        assert forall|f: spec_fn(int) -> Map<int, nat>|
            (forall|k: int| 0 <= k < n ==> #[trigger] f(k) == post.tma_acquired[k]) implies (
        #[trigger] Seq::new(n, f)) == post.tma_acquired by {
            assert(Seq::new(n, f) =~= post.tma_acquired);
        }
        assert forall|row: int, col: int, f: spec_fn(int) -> u16|
            #![trigger wg::d_slot(row, col), Seq::new(16, f)]
            0 <= row < 64 && 0 <= col < d.n_dim as int && (forall|k: int|
                0 <= k < 16 ==> #[trigger] f(k) == halves[general_wgmma_half_addr(
                    &d.l,
                    d.place,
                    wa,
                    64,
                    row,
                    k,
                )]) implies Seq::new(16, f) == wg_pack_a_seq(d, halves, wa, row) by {
            reveal(wg_pack_a_seq);
            assert(Seq::new(16, f) =~= wg_pack_a_seq(d, halves, wa, row));
        }
        assert forall|row: int, col: int, f: spec_fn(int) -> u16|
            #![trigger wg::d_slot(row, col), Seq::new(16, f)]
            0 <= row < 64 && 0 <= col < d.n_dim as int && (forall|k: int|
                0 <= k < 16 ==> #[trigger] f(k) == halves[general_wgmma_half_addr(
                    &d.l,
                    d.place,
                    wb,
                    d.n_dim as int,
                    col,
                    k,
                )]) implies Seq::new(16, f) == wg_pack_b_seq(d, halves, wb, col) by {
            reveal(wg_pack_b_seq);
            assert(Seq::new(16, f) =~= wg_pack_b_seq(d, halves, wb, col));
        }
        assert forall|row: int, col: int, f: spec_fn(int) -> Cut|
            #![trigger wg::d_slot(row, col), quantity::sum_cuts(16, f)]
            0 <= row < 64 && 0 <= col < d.n_dim as int && (forall|k: int|
                0 <= k < 16 ==> #[trigger] f(k) == smem_ideal_typed(
                    Storage::Bf16,
                    pre.smem_ideal,
                    general_wgmma_half_addr(&d.l, d.place, wa, 64, row, k),
                )->Some_0.mul(
                    smem_ideal_typed(
                        Storage::Bf16,
                        pre.smem_ideal,
                        general_wgmma_half_addr(&d.l, d.place, wb, d.n_dim as int, col, k),
                    )->Some_0,
                )) implies quantity::sum_cuts(16, f) == wg_pack_sum_cuts(
            d,
            pre.smem_ideal,
            wa,
            wb,
            row,
            col,
        ) by {
            reveal(wg_pack_sum_cuts);
            let t0 = |k: int|
                smem_ideal_typed(
                    Storage::Bf16,
                    pre.smem_ideal,
                    general_wgmma_half_addr(&d.l, d.place, wa, 64, row, k),
                )->Some_0.mul(
                    smem_ideal_typed(
                        Storage::Bf16,
                        pre.smem_ideal,
                        general_wgmma_half_addr(&d.l, d.place, wb, d.n_dim as int, col, k),
                    )->Some_0,
                );
            lemma_sum_cuts_ext(16, f, t0);
        }
        assert forall|row: int, col: int| 0 <= row < 64 && 0 <= col < d.n_dim as int implies {
            let (lt, ai) = #[trigger] wg::d_slot(row, col);
            let d_reg = d.d_regs[ai];
            let pre_iv = IdealValues { regs: pre.ideal_regs[leader + lt], words: pre.global_ideal };
            let (c_ok, c_bits, c_ideal_opt) = match wgmma_latest_pending(
                pre.pending_wgmmas,
                d.g,
                d_reg.id,
            ) {
                Some(prev_pw) => (
                    prev_pw.result_words[lt].dom().contains(d_reg.id)
                        && prev_pw.result_ideals[lt].dom().contains(d_reg.id),
                    if prev_pw.result_words[lt].dom().contains(d_reg.id) {
                        prev_pw.result_words[lt][d_reg.id] as u32
                    } else {
                        0u32
                    },
                    prev_pw.result_ideals[lt].get(d_reg.id),
                ),
                None => (
                    spec_current_f(wg_pre[lt], d_reg) is Ok,
                    match spec_current_f(wg_pre[lt], d_reg) {
                        Ok(v) => v as u32,
                        Err(_) => 0u32,
                    },
                    ideal_reg(wg_pre[lt], pre_iv, d_reg),
                ),
            };
            let dot = Bf16Dot {
                a: wg_pack_a_seq(d, halves, wa, row),
                b: wg_pack_b_seq(d, halves, wb, col),
                c: c_bits,
            };
            let resolved = resolve_bf16_dot(
                dot,
                d.l.target_arch,
                (d.svc.wgmma_choices)(d.c, d.g, ord, row, col),
            );
            let dot_ideal = c_ideal_opt->Some_0.add(
                wg_pack_sum_cuts(d, pre.smem_ideal, wa, wb, row, col),
            );
            &&& c_ok && c_ideal_opt is Some && resolved is Some
            &&& pw.result_words[lt][d_reg.id] == resolved->Some_0 as int
            &&& pw.result_ideals[lt][d_reg.id] == dot_ideal
        } by {
            assert(wg_cell_ready(d, pre, row, col) && wg_cell_dot_ok(d, pre, pw, row, col));
            reveal(wg_cell_ready);
            reveal(wg_cell_dot_ok);
            lemma_d_slot_bounds(row, col, d.n_dim);
            let (lt, _) = wg::d_slot(row, col);
            assert(0 <= lt < 128 && wg_pre[lt] == pre.threads[leader + lt]);
        }
        assert(post.pending_wgmmas == pre.pending_wgmmas.push(pw));
    }
    post
}

} // verus!
