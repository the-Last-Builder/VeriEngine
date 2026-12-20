//! Pure model-level unpack lemmas for Stage-1
//! `WgmmaMmaAsyncSsBf16` (`n_dim = 64`, `scale_d = false | true`, any `wg`),
//! isolated from `TcOnlinePlan` and `tc_inv_*` for fast SMT solving.
use super::cta_wgmma_model::*;
pub use super::cta_wgmma_model_ss_pack::*;
use super::cta_wgmma_seq::*;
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

/// Bundled Stage-1 `WgmmaMmaAsyncSsBf16` instruction parameters (`<= 6` args).
pub ghost struct WgSsArgs {
    pub wg: int,
    pub spc: nat,
    pub d_regs: Seq<RegF32>,
    pub desc_a: Reg64,
    pub desc_b: Reg64,
    pub scale_d: bool,
}

/// Opaque per-cell postcondition of `WgmmaMmaAsyncSsBf16` at `(row, col)`.
#[verifier::opaque]
pub open spec fn wgmma_ss_cell_ok(
    env: WgModelEnv,
    a: WgSsArgs,
    pre: CtaState,
    pw: PendingWgmma,
    row: int,
    col: int,
) -> bool {
    let leader = 128 * a.wg;
    let wa = spec_current_rd(pre.threads[leader], a.desc_a)->Ok_0;
    let wb = spec_current_rd(pre.threads[leader], a.desc_b)->Ok_0;
    let halves = smem_halves(pre.smem);
    let ord = pre.wgmma_ordinal[a.wg];
    let (lt, ai) = wg::d_slot(row, col);
    let d_reg = a.d_regs[ai];
    let a_seq = Seq::new(
        16,
        |k: int| halves[general_wgmma_half_addr(&env.l, env.place, wa, 64, row, k)],
    );
    let b_seq = Seq::new(
        16,
        |k: int| halves[general_wgmma_half_addr(&env.l, env.place, wb, 64, col, k)],
    );
    let pre_iv = IdealValues { regs: pre.ideal_regs[leader + lt], words: pre.global_ideal };
    let (c_bits, c_ideal) = if !a.scale_d {
        (0u32, Cut::point(0real))
    } else {
        match wgmma_latest_pending(pre.pending_wgmmas, a.wg, d_reg.id) {
            Some(prev_pw) => (
                prev_pw.result_words[lt][d_reg.id] as u32,
                prev_pw.result_ideals[lt][d_reg.id],
            ),
            None => (
                spec_current_f(pre.threads[leader + lt], d_reg)->Ok_0 as u32,
                ideal_reg(pre.threads[leader + lt], pre_iv, d_reg)->Some_0,
            ),
        }
    };
    let dot = Bf16Dot { a: a_seq, b: b_seq, c: c_bits };
    let resolved = resolve_bf16_dot(
        dot,
        env.l.target_arch,
        (env.svc.wgmma_choices)(env.c, a.wg, ord, row, col),
    );
    let terms = |k: int|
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
        );
    &&& resolved is Some
    &&& pw.result_words[lt][d_reg.id] == resolved->Some_0 as int
    &&& pw.result_ideals[lt][d_reg.id] == c_ideal.add(quantity::sum_cuts(16, terms))
}

/// Opaque per-cell readiness precondition for packing `WgmmaMmaAsyncSsBf16` at `(row, col)`.
#[verifier::opaque]
pub open spec fn wgmma_ss_cell_ready(
    env: WgModelEnv,
    a: WgSsArgs,
    pre: CtaState,
    row: int,
    col: int,
) -> bool {
    let leader = 128 * a.wg;
    let wa = spec_current_rd(pre.threads[leader], a.desc_a)->Ok_0;
    let wb = spec_current_rd(pre.threads[leader], a.desc_b)->Ok_0;
    let halves = smem_halves(pre.smem);
    let ord = pre.wgmma_ordinal[a.wg];
    let (lt, ai) = wg::d_slot(row, col);
    let d_reg = a.d_regs[ai];
    let pre_iv = IdealValues { regs: pre.ideal_regs[leader + lt], words: pre.global_ideal };
    let a_seq = Seq::new(
        16,
        |k: int| halves[general_wgmma_half_addr(&env.l, env.place, wa, 64, row, k)],
    );
    let b_seq = Seq::new(
        16,
        |k: int| halves[general_wgmma_half_addr(&env.l, env.place, wb, 64, col, k)],
    );
    let (c_ok, c_bits, c_ideal_opt) = match wgmma_latest_pending(
        pre.pending_wgmmas,
        a.wg,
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
            spec_current_f(pre.threads[leader + lt], d_reg) is Ok,
            match spec_current_f(pre.threads[leader + lt], d_reg) {
                Ok(v) => v as u32,
                Err(_) => 0u32,
            },
            ideal_reg(pre.threads[leader + lt], pre_iv, d_reg),
        ),
    };
    let dot = Bf16Dot {
        a: a_seq,
        b: b_seq,
        c: if a.scale_d {
            c_bits
        } else {
            0u32
        },
    };
    &&& (a.scale_d ==> c_ok && c_ideal_opt is Some)
    &&& resolve_bf16_dot(
        dot,
        env.l.target_arch,
        (env.svc.wgmma_choices)(env.c, a.wg, ord, row, col),
    ) is Some
}

proof fn lemma_wg_ss_unpack_frame(env: WgModelEnv, a: WgSsArgs, pre: CtaState, post: CtaState)
    requires
        cta_state_shapes(pre, env.n),
        0 <= a.wg && 128 * a.wg + 128 <= env.n && a.spc < env.lines.len(),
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
        env.step_wg(pre, post, a.wg, a.spc),
    ensures
        wg_issue_frame(pre, post, env.n, a.wg, a.spc),
        ({
            let leader = 128 * a.wg;
            let pw = post.pending_wgmmas.last();
            let d_set = regf32_seq_set(a.d_regs);
            let wa = spec_current_rd(pre.threads[leader], a.desc_a)->Ok_0;
            let wb = spec_current_rd(pre.threads[leader], a.desc_b)->Ok_0;
            &&& pw.warpgroup == a.wg as nat && pw.n_dim == 64 && pw.group_id is None
            &&& pw.d_reg_ids == d_set && pw.a_reg_ids == Set::<u32>::empty()
            &&& pw.result_words.len() == 128 && pw.result_ideals.len() == 128
            &&& (forall|lt: int|
                0 <= lt < 128 ==> (#[trigger] pw.result_words[lt]).dom() == d_set
                    && pw.result_ideals[lt].dom() == d_set)
            &&& (forall|r: int| #[trigger]
                pw.smem_rows.contains(r) ==> (exists|row: int, k: int|
                    wgmma_desc::coordinate(64, row, k) && #[trigger] general_wgmma_row(
                        &env.l,
                        env.place,
                        wa,
                        64,
                        row,
                        k,
                    ) == Some(r)) || (exists|col: int, k: int|
                    wgmma_desc::coordinate(64, col, k) && #[trigger] general_wgmma_row(
                        &env.l,
                        env.place,
                        wb,
                        64,
                        col,
                        k,
                    ) == Some(r)))
        }),
{
    reveal(cta_step_warpgroup);
    let leader = 128 * a.wg;
    let wg_pre = pre.threads.subrange(leader, leader + 128);
    let inst = env.lines[a.spc as int]->Inst_inst;
    assert(wg_pre[0] == pre.threads[leader] && wgmma_n_dim(inst) == 64 && wgmma_desc_b(inst)
        == a.desc_b);
    lemma_vclock_join_ge_wf(pre.vclock, leader, leader + 128, env.n, leader, leader);
    assert forall|t: int, u: int| 0 <= t < env.n && 0 <= u < env.n implies post.vclock[t][u]
        >= pre.vclock[t][u] by {
        if leader <= t < leader + 128 {
            lemma_vclock_join_ge_wf(pre.vclock, leader, leader + 128, env.n, t, u);
        }
    }
    assert forall|t: int, mb: int|
        0 <= t < env.n && #[trigger] pre.tma_acquired[t].dom().contains(
            mb,
        ) implies post.tma_acquired[t].dom().contains(mb) && post.tma_acquired[t][mb]
        >= pre.tma_acquired[t][mb] by {
        if leader <= t < leader + 128 {
            lemma_tma_acq_join_dom_ge(pre.tma_acquired, leader, leader + 128, t, mb);
        }
    }
    let pw = post.pending_wgmmas.last();
    let d_set = regf32_seq_set(a.d_regs);
    assert(post.pending_wgmmas.drop_last() =~= pre.pending_wgmmas);
    assert forall|lt: int| 0 <= lt < 128 implies (#[trigger] pw.result_words[lt]).dom() == d_set
        && pw.result_ideals[lt].dom() == d_set by {
        touch((pw.result_words[lt], pw.result_ideals[lt]));
    }
}

proof fn lemma_wg_ss_unpack_cell(
    env: WgModelEnv,
    a: WgSsArgs,
    pre: CtaState,
    post: CtaState,
    row: int,
    col: int,
)
    requires
        cta_state_shapes(pre, env.n),
        0 <= a.wg && 128 * a.wg + 128 <= env.n && a.spc < env.lines.len(),
        0 <= row < 64 && 0 <= col < 64,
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
        env.step_wg(pre, post, a.wg, a.spc),
    ensures
        wgmma_ss_cell_ok(env, a, pre, post.pending_wgmmas.last(), row, col),
{
    reveal(cta_step_warpgroup);
    reveal(wgmma_ss_cell_ok);
    lemma_d_slot_bounds(row, col, 64);
    let leader = 128 * a.wg;
    let wg_pre = pre.threads.subrange(leader, leader + 128);
    let (lt, _) = wg::d_slot(row, col);
    assert(wg_pre[0] == pre.threads[leader] && wg_pre[lt] == pre.threads[leader + lt]);
    assert forall|f1: spec_fn(int) -> u16, f2: spec_fn(int) -> u16|
        (forall|k: int| 0 <= k < 16 ==> #[trigger] f1(k) == #[trigger] f2(k)) implies (
    #[trigger] Seq::new(16, f1)) == (#[trigger] Seq::new(16, f2)) by {
        assert(Seq::new(16, f1) =~= Seq::new(16, f2));
    }
    assert forall|f1: spec_fn(int) -> Cut, f2: spec_fn(int) -> Cut|
        (forall|k: int| 0 <= k < 16 ==> #[trigger] f1(k) == #[trigger] f2(k)) implies (
    #[trigger] quantity::sum_cuts(16, f1)) == (#[trigger] quantity::sum_cuts(16, f2)) by {
        lemma_sum_cuts_ext(16, f1, f2);
    }
}

/// Complete unpack of `WgmmaMmaAsyncSsBf16` into `wg_issue_frame` + opaque `wgmma_ss_cell_ok`.
pub proof fn lemma_wg_ss_unpack(env: WgModelEnv, a: WgSsArgs, pre: CtaState, post: CtaState)
    requires
        cta_state_shapes(pre, env.n),
        0 <= a.wg && 128 * a.wg + 128 <= env.n && a.spc < env.lines.len(),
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
        env.step_wg(pre, post, a.wg, a.spc),
    ensures
        wg_issue_frame(pre, post, env.n, a.wg, a.spc),
        ({
            let leader = 128 * a.wg;
            let pw = post.pending_wgmmas.last();
            let d_set = regf32_seq_set(a.d_regs);
            let wa = spec_current_rd(pre.threads[leader], a.desc_a)->Ok_0;
            let wb = spec_current_rd(pre.threads[leader], a.desc_b)->Ok_0;
            &&& pw.warpgroup == a.wg as nat && pw.n_dim == 64 && pw.group_id is None
            &&& pw.d_reg_ids == d_set && pw.a_reg_ids == Set::<u32>::empty()
            &&& pw.result_words.len() == 128 && pw.result_ideals.len() == 128
            &&& (forall|lt: int|
                0 <= lt < 128 ==> (#[trigger] pw.result_words[lt]).dom() == d_set
                    && pw.result_ideals[lt].dom() == d_set)
            &&& (forall|r: int| #[trigger]
                pw.smem_rows.contains(r) ==> (exists|row: int, k: int|
                    wgmma_desc::coordinate(64, row, k) && #[trigger] general_wgmma_row(
                        &env.l,
                        env.place,
                        wa,
                        64,
                        row,
                        k,
                    ) == Some(r)) || (exists|col: int, k: int|
                    wgmma_desc::coordinate(64, col, k) && #[trigger] general_wgmma_row(
                        &env.l,
                        env.place,
                        wb,
                        64,
                        col,
                        k,
                    ) == Some(r)))
            &&& (forall|row: int, col: int|
                0 <= row < 64 && 0 <= col < 64 ==> #[trigger] wgmma_ss_cell_ok(
                    env,
                    a,
                    pre,
                    pw,
                    row,
                    col,
                ))
        }),
{
    lemma_wg_ss_unpack_frame(env, a, pre, post);
    let pw = post.pending_wgmmas.last();
    assert forall|row: int, col: int|
        0 <= row < 64 && 0 <= col < 64 implies #[trigger] wgmma_ss_cell_ok(
        env,
        a,
        pre,
        pw,
        row,
        col,
    ) by {
        lemma_wg_ss_unpack_cell(env, a, pre, post, row, col);
    }
}

} // verus!
