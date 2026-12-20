//! Pure model-level unpack and constructive pack lemmas for Stage-1
//! `WgmmaMmaAsyncSsBf16` (`n_dim = 64`, `scale_d = false | true`, any `wg`),
//! isolated from `TcOnlinePlan` and `tc_inv_*` for fast SMT solving.
use super::cta_wgmma_model::*;
use crate::tiled::pipeline::cta_wf::*;
use crate::tiled::pipeline::cta_wgmma_model::*;
use verikernel_model::fragments::warpgroup as wg;
use verikernel_model::hardware::tensor::Bf16Dot;
use verikernel_model::hardware::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::warp::descriptor as wgmma_desc;
use verimath_model::analysis::Cut;
use verimath_model::opspec::value::*;
use verimath_model::opspec::Storage;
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
    env: WgModelEnv, a: WgSsArgs, pre: CtaState, pw: PendingWgmma, row: int, col: int,
) -> bool {
    let leader = 128 * a.wg;
    let wa = spec_current_rd(pre.threads[leader], a.desc_a)->Ok_0;
    let wb = spec_current_rd(pre.threads[leader], a.desc_b)->Ok_0;
    let halves = smem_halves(pre.smem);
    let ord = pre.wgmma_ordinal[a.wg];
    let (lt, ai) = wg::d_slot(row, col);
    let d_reg = a.d_regs[ai];
    let a_seq = Seq::new(16, |k: int| halves[general_wgmma_half_addr(&env.l, env.place, wa, 64, row, k)]);
    let b_seq = Seq::new(16, |k: int| halves[general_wgmma_half_addr(&env.l, env.place, wb, 64, col, k)]);
    let pre_iv = IdealValues { regs: pre.ideal_regs[leader + lt], words: pre.global_ideal };
    let (c_bits, c_ideal) = if !a.scale_d {
        (0u32, Cut::point(0real))
    } else {
        match wgmma_latest_pending(pre.pending_wgmmas, a.wg, d_reg.id) {
            Some(prev_pw) => (prev_pw.result_words[lt][d_reg.id] as u32, prev_pw.result_ideals[lt][d_reg.id]),
            None => (
                spec_current_f(pre.threads[leader + lt], d_reg)->Ok_0 as u32,
                ideal_reg(pre.threads[leader + lt], pre_iv, d_reg)->Some_0,
            ),
        }
    };
    let dot = Bf16Dot { a: a_seq, b: b_seq, c: c_bits };
    let resolved = resolve_bf16_dot(dot, env.l.target_arch, (env.svc.wgmma_choices)(env.c, a.wg, ord, row, col));
    let terms = |k: int| smem_ideal_typed(
        Storage::Bf16, pre.smem_ideal, general_wgmma_half_addr(&env.l, env.place, wa, 64, row, k),
    )->Some_0.mul(smem_ideal_typed(
        Storage::Bf16, pre.smem_ideal, general_wgmma_half_addr(&env.l, env.place, wb, 64, col, k),
    )->Some_0);
    &&& resolved is Some
    &&& pw.result_words[lt][d_reg.id] == resolved->Some_0 as int
    &&& pw.result_ideals[lt][d_reg.id] == c_ideal.add(quantity::sum_cuts(16, terms))
}

/// Opaque per-cell readiness precondition for packing `WgmmaMmaAsyncSsBf16` at `(row, col)`.
#[verifier::opaque]
pub open spec fn wgmma_ss_cell_ready(
    env: WgModelEnv, a: WgSsArgs, pre: CtaState, row: int, col: int,
) -> bool {
    let leader = 128 * a.wg;
    let wa = spec_current_rd(pre.threads[leader], a.desc_a)->Ok_0;
    let wb = spec_current_rd(pre.threads[leader], a.desc_b)->Ok_0;
    let halves = smem_halves(pre.smem);
    let ord = pre.wgmma_ordinal[a.wg];
    let (lt, ai) = wg::d_slot(row, col);
    let d_reg = a.d_regs[ai];
    let pre_iv = IdealValues { regs: pre.ideal_regs[leader + lt], words: pre.global_ideal };
    let a_seq = Seq::new(16, |k: int| halves[general_wgmma_half_addr(&env.l, env.place, wa, 64, row, k)]);
    let b_seq = Seq::new(16, |k: int| halves[general_wgmma_half_addr(&env.l, env.place, wb, 64, col, k)]);
    let (c_ok, c_bits, c_ideal_opt) = match wgmma_latest_pending(pre.pending_wgmmas, a.wg, d_reg.id) {
        Some(prev_pw) => (
            prev_pw.result_words[lt].dom().contains(d_reg.id) && prev_pw.result_ideals[lt].dom().contains(d_reg.id),
            if prev_pw.result_words[lt].dom().contains(d_reg.id) { prev_pw.result_words[lt][d_reg.id] as u32 } else { 0u32 },
            prev_pw.result_ideals[lt].get(d_reg.id),
        ),
        None => (
            spec_current_f(pre.threads[leader + lt], d_reg) is Ok,
            match spec_current_f(pre.threads[leader + lt], d_reg) { Ok(v) => v as u32, Err(_) => 0u32 },
            ideal_reg(pre.threads[leader + lt], pre_iv, d_reg),
        ),
    };
    let dot = Bf16Dot { a: a_seq, b: b_seq, c: if a.scale_d { c_bits } else { 0u32 } };
    &&& (a.scale_d ==> c_ok && c_ideal_opt is Some)
    &&& resolve_bf16_dot(dot, env.l.target_arch, (env.svc.wgmma_choices)(env.c, a.wg, ord, row, col)) is Some
}

proof fn lemma_wg_ss_unpack_frame(env: WgModelEnv, a: WgSsArgs, pre: CtaState, post: CtaState)
    requires
        cta_state_shapes(pre, env.n),
        0 <= a.wg && 128 * a.wg + 128 <= env.n && a.spc < env.lines.len(),
        match env.lines[a.spc as int] {
            FlatPtxLine::Inst {
                inst: KernelInst::WgmmaMmaAsyncSsBf16 { d_regs: dr, desc_a: da, desc_b: db, n_dim: 64, scale_d: sd, trans_a: false, trans_b: false },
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
            &&& (forall|lt: int| 0 <= lt < 128 ==> (#[trigger] pw.result_words[lt]).dom() == d_set
                && pw.result_ideals[lt].dom() == d_set)
            &&& (forall|r: int| #[trigger] pw.smem_rows.contains(r) ==>
                (exists|row: int, k: int| wgmma_desc::coordinate(64, row, k)
                    && #[trigger] general_wgmma_row(&env.l, env.place, wa, 64, row, k) == Some(r))
                || (exists|col: int, k: int| wgmma_desc::coordinate(64, col, k)
                    && #[trigger] general_wgmma_row(&env.l, env.place, wb, 64, col, k) == Some(r)))
        }),
{
    reveal(cta_step_warpgroup);
    let leader = 128 * a.wg;
    let wg_pre = pre.threads.subrange(leader, leader + 128);
    let inst = env.lines[a.spc as int]->Inst_inst;
    assert(wg_pre[0] == pre.threads[leader] && wgmma_n_dim(inst) == 64 && wgmma_desc_b(inst) == a.desc_b);
    lemma_vclock_join_ge_wf(pre.vclock, leader, leader + 128, env.n, leader, leader);
    assert forall|t: int, u: int| 0 <= t < env.n && 0 <= u < env.n implies post.vclock[t][u] >= pre.vclock[t][u] by {
        if leader <= t < leader + 128 { lemma_vclock_join_ge_wf(pre.vclock, leader, leader + 128, env.n, t, u); }
    }
    assert forall|t: int, mb: int| 0 <= t < env.n && #[trigger] pre.tma_acquired[t].dom().contains(mb) implies
        post.tma_acquired[t].dom().contains(mb) && post.tma_acquired[t][mb] >= pre.tma_acquired[t][mb] by {
        if leader <= t < leader + 128 { lemma_tma_acq_join_dom_ge(pre.tma_acquired, leader, leader + 128, t, mb); }
    }
    let pw = post.pending_wgmmas.last();
    let d_set = regf32_seq_set(a.d_regs);
    assert(post.pending_wgmmas.drop_last() =~= pre.pending_wgmmas);
    assert forall|lt: int| 0 <= lt < 128 implies (#[trigger] pw.result_words[lt]).dom() == d_set
        && pw.result_ideals[lt].dom() == d_set by {
        let _ = (pw.result_words[lt], pw.result_ideals[lt]);
    }
}

proof fn lemma_wg_ss_unpack_cell(env: WgModelEnv, a: WgSsArgs, pre: CtaState, post: CtaState, row: int, col: int)
    requires
        cta_state_shapes(pre, env.n),
        0 <= a.wg && 128 * a.wg + 128 <= env.n && a.spc < env.lines.len(),
        0 <= row < 64 && 0 <= col < 64,
        match env.lines[a.spc as int] {
            FlatPtxLine::Inst {
                inst: KernelInst::WgmmaMmaAsyncSsBf16 { d_regs: dr, desc_a: da, desc_b: db, n_dim: 64, scale_d: sd, trans_a: false, trans_b: false },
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
        (forall|k: int| 0 <= k < 16 ==> #[trigger] f1(k) == #[trigger] f2(k)) implies
        (#[trigger] Seq::new(16, f1)) == (#[trigger] Seq::new(16, f2)) by {
        assert(Seq::new(16, f1) =~= Seq::new(16, f2));
    }
    assert forall|f1: spec_fn(int) -> Cut, f2: spec_fn(int) -> Cut|
        (forall|k: int| 0 <= k < 16 ==> #[trigger] f1(k) == #[trigger] f2(k)) implies
        (#[trigger] quantity::sum_cuts(16, f1)) == (#[trigger] quantity::sum_cuts(16, f2)) by {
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
                inst: KernelInst::WgmmaMmaAsyncSsBf16 { d_regs: dr, desc_a: da, desc_b: db, n_dim: 64, scale_d: sd, trans_a: false, trans_b: false },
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
            &&& (forall|lt: int| 0 <= lt < 128 ==> (#[trigger] pw.result_words[lt]).dom() == d_set
                && pw.result_ideals[lt].dom() == d_set)
            &&& (forall|r: int| #[trigger] pw.smem_rows.contains(r) ==>
                (exists|row: int, k: int| wgmma_desc::coordinate(64, row, k)
                    && #[trigger] general_wgmma_row(&env.l, env.place, wa, 64, row, k) == Some(r))
                || (exists|col: int, k: int| wgmma_desc::coordinate(64, col, k)
                    && #[trigger] general_wgmma_row(&env.l, env.place, wb, 64, col, k) == Some(r)))
            &&& (forall|row: int, col: int| 0 <= row < 64 && 0 <= col < 64 ==>
                #[trigger] wgmma_ss_cell_ok(env, a, pre, pw, row, col))
        }),
{
    lemma_wg_ss_unpack_frame(env, a, pre, post);
    let pw = post.pending_wgmmas.last();
    assert forall|row: int, col: int| 0 <= row < 64 && 0 <= col < 64 implies
        #[trigger] wgmma_ss_cell_ok(env, a, pre, pw, row, col) by {
        lemma_wg_ss_unpack_cell(env, a, pre, post, row, col);
    }
}

#[verifier::opaque]
spec fn wgmma_ss_pack_pw(env: WgModelEnv, a: WgSsArgs, pre: CtaState) -> PendingWgmma {
    let leader = 128 * a.wg;
    let halves = smem_halves(pre.smem);
    let wa = spec_current_rd(pre.threads[leader], a.desc_a)->Ok_0;
    let wb = spec_current_rd(pre.threads[leader], a.desc_b)->Ok_0;
    let ord = pre.wgmma_ordinal[a.wg];
    let d_set = regf32_seq_set(a.d_regs);
    let a_rows = set_int_range(0, 4294967296).filter(|x: int| exists|row: int, k: int|
        wgmma_desc::coordinate(64, row, k) && #[trigger] general_wgmma_row(&env.l, env.place, wa, 64, row, k) == Some(x));
    let b_rows = set_int_range(0, 4294967296).filter(|x: int| exists|col: int, k: int|
        wgmma_desc::coordinate(64, col, k) && #[trigger] general_wgmma_row(&env.l, env.place, wb, 64, col, k) == Some(x));
    let slot_of = |id: u32| choose|i: int| 0 <= i < a.d_regs.len() && a.d_regs[i].id == id;
    let cell_w = |lt: int, ai: int| -> int {
        let (row, col) = wg::d_coord(lt, ai);
        let d_reg = a.d_regs[ai];
        let a_seq = Seq::new(16, |k: int| halves[general_wgmma_half_addr(&env.l, env.place, wa, 64, row, k)]);
        let b_seq = Seq::new(16, |k: int| halves[general_wgmma_half_addr(&env.l, env.place, wb, 64, col, k)]);
        let acc = if !a.scale_d { 0u32 } else {
            match wgmma_latest_pending(pre.pending_wgmmas, a.wg, d_reg.id) {
                Some(prev) => prev.result_words[lt][d_reg.id] as u32,
                None => spec_current_f(pre.threads[leader + lt], d_reg)->Ok_0 as u32,
            }
        };
        resolve_bf16_dot(Bf16Dot { a: a_seq, b: b_seq, c: acc }, env.l.target_arch, (env.svc.wgmma_choices)(env.c, a.wg, ord, row, col))->Some_0 as int
    };
    let cell_i = |lt: int, ai: int| -> Cut {
        let (row, col) = wg::d_coord(lt, ai);
        let d_reg = a.d_regs[ai];
        let pre_iv = IdealValues { regs: pre.ideal_regs[leader + lt], words: pre.global_ideal };
        let acc = if !a.scale_d { Cut::point(0real) } else {
            match wgmma_latest_pending(pre.pending_wgmmas, a.wg, d_reg.id) {
                Some(prev) => prev.result_ideals[lt][d_reg.id],
                None => ideal_reg(pre.threads[leader + lt], pre_iv, d_reg)->Some_0,
            }
        };
        acc.add(quantity::sum_cuts(16, |k: int| smem_ideal_typed(
            Storage::Bf16, pre.smem_ideal, general_wgmma_half_addr(&env.l, env.place, wa, 64, row, k),
        )->Some_0.mul(smem_ideal_typed(
            Storage::Bf16, pre.smem_ideal, general_wgmma_half_addr(&env.l, env.place, wb, 64, col, k),
        )->Some_0)))
    };
    PendingWgmma {
        warpgroup: a.wg as nat, n_dim: 64u32, group_id: None, smem_rows: a_rows.union(b_rows),
        d_reg_ids: d_set, a_reg_ids: Set::empty(),
        result_words: Seq::new(128, |lt: int| Map::new(d_set, |id: u32| cell_w(lt, slot_of(id)))),
        result_ideals: Seq::new(128, |lt: int| Map::new(d_set, |id: u32| cell_i(lt, slot_of(id)))),
    }
}

proof fn lemma_wg_ss_pack_pw_props(env: WgModelEnv, a: WgSsArgs, pre: CtaState)
    requires
        cta_state_shapes(pre, env.n),
        0 <= a.wg && 128 * a.wg + 128 <= env.n,
        a.d_regs.len() == 32,
        forall|i: int, j: int| 0 <= i < j < 32 ==> (#[trigger] a.d_regs[i]).id != (#[trigger] a.d_regs[j]).id,
        forall|row: int, col: int| 0 <= row < 64 && 0 <= col < 64 ==> #[trigger] wgmma_ss_cell_ready(env, a, pre, row, col),
    ensures
        ({
            let leader = 128 * a.wg;
            let pw = wgmma_ss_pack_pw(env, a, pre);
            let d_set = regf32_seq_set(a.d_regs);
            let wa = spec_current_rd(pre.threads[leader], a.desc_a)->Ok_0;
            let wb = spec_current_rd(pre.threads[leader], a.desc_b)->Ok_0;
            &&& pw.warpgroup == a.wg as nat && pw.n_dim == 64 && pw.group_id is None
            &&& pw.d_reg_ids == d_set && pw.a_reg_ids == Set::<u32>::empty()
            &&& pw.result_words.len() == 128 && pw.result_ideals.len() == 128
            &&& (forall|lt: int| 0 <= lt < 128 ==> (#[trigger] pw.result_words[lt]).dom() == d_set
                && pw.result_ideals[lt].dom() == d_set)
            &&& (forall|x: int| pw.smem_rows.contains(x) <==> (0 <= x < 4294967296 && (
                (exists|row: int, k: int| wgmma_desc::coordinate(64, row, k)
                    && #[trigger] general_wgmma_row(&env.l, env.place, wa, 64, row, k) == Some(x))
                || (exists|col: int, k: int| wgmma_desc::coordinate(64, col, k)
                    && #[trigger] general_wgmma_row(&env.l, env.place, wb, 64, col, k) == Some(x)))))
            &&& (forall|row: int, col: int| 0 <= row < 64 && 0 <= col < 64 ==>
                #[trigger] wgmma_ss_cell_ok(env, a, pre, pw, row, col))
        }),
{
    reveal(wgmma_ss_pack_pw);
    let pw = wgmma_ss_pack_pw(env, a, pre);
    let d_set = regf32_seq_set(a.d_regs);
    assert forall|row: int, col: int| 0 <= row < 64 && 0 <= col < 64 implies
        #[trigger] wgmma_ss_cell_ok(env, a, pre, pw, row, col) by {
        assert(wgmma_ss_cell_ready(env, a, pre, row, col));
        reveal(wgmma_ss_cell_ready);
        reveal(wgmma_ss_cell_ok);
        lemma_d_slot_bounds(row, col, 64);
        let (lt, ai) = wg::d_slot(row, col);
        lemma_regf32_seq_set_contains(a.d_regs, ai);
        assert((choose|i: int| 0 <= i < a.d_regs.len() && a.d_regs[i].id == a.d_regs[ai].id) == ai);
    }
}

#[verifier::opaque]
spec fn wg_ss_a_seq(env: WgModelEnv, halves: Map<int, u16>, wa: int, row: int) -> Seq<u16> {
    Seq::new(16, |k: int| halves[general_wgmma_half_addr(&env.l, env.place, wa, 64, row, k)])
}

#[verifier::opaque]
spec fn wg_ss_b_seq(env: WgModelEnv, halves: Map<int, u16>, wb: int, col: int) -> Seq<u16> {
    Seq::new(16, |k: int| halves[general_wgmma_half_addr(&env.l, env.place, wb, 64, col, k)])
}

#[verifier::opaque]
spec fn wg_ss_sum_cuts(env: WgModelEnv, smem_ideal: Map<int, (Storage, Cut)>, wa: int, wb: int, row: int, col: int) -> Cut {
    quantity::sum_cuts(16, |k: int| smem_ideal_typed(
        Storage::Bf16, smem_ideal, general_wgmma_half_addr(&env.l, env.place, wa, 64, row, k),
    )->Some_0.mul(smem_ideal_typed(
        Storage::Bf16, smem_ideal, general_wgmma_half_addr(&env.l, env.place, wb, 64, col, k),
    )->Some_0))
}

/// Constructive existence of `cta_step_warpgroup` for Stage-1 `WgmmaMmaAsyncSsBf16`.
pub proof fn lemma_wg_ss_pack(env: WgModelEnv, a: WgSsArgs, pre: CtaState) -> (post: CtaState)
    requires
        cta_state_shapes(pre, env.n),
        0 <= a.wg && 128 * a.wg + 128 <= env.n && a.spc < env.lines.len(),
        env.l.target_arch.spec_supports_wgmma(),
        spec_wgmma_reg_cap_ok(&env.l, env.lines, pre.wg_reg_cap, a.wg as nat, 64),
        pre.wgmma_seen_fence[a.wg],
        a.d_regs.len() == 32,
        forall|i: int| 0 <= i < 32 ==> !pre.wgmma_unfenced_f[a.wg].contains((#[trigger] a.d_regs[i]).id),
        forall|i: int, j: int| 0 <= i < j < 32 ==> (#[trigger] a.d_regs[i]).id != (#[trigger] a.d_regs[j]).id,
        forall|lt: int, i: int| #![trigger pre.threads[128 * a.wg + lt], a.d_regs[i]]
            0 <= lt < 128 && 0 <= i < 32 ==> a.d_regs[i].id < pre.threads[128 * a.wg + lt].f.len(),
        forall|pi: int| 0 <= pi < pre.pending_wgmmas.len() && (#[trigger] pre.pending_wgmmas[pi]).warpgroup == a.wg as nat ==>
            forall|di: int| 0 <= di < 32 && pre.pending_wgmmas[pi].d_reg_ids.contains((#[trigger] a.d_regs[di]).id)
                ==> pre.pending_wgmmas[pi].n_dim == 64u32,
        forall|lt: int| 0 <= lt < 128 ==> (#[trigger] pre.threads[128 * a.wg + lt]).pc == a.spc
            && pre.wg_branch_history[128 * a.wg + lt] == pre.wg_branch_history[128 * a.wg],
        match env.lines[a.spc as int] {
            FlatPtxLine::Inst {
                inst: KernelInst::WgmmaMmaAsyncSsBf16 { d_regs: dr, desc_a: da, desc_b: db, n_dim: 64, scale_d: sd, trans_a: false, trans_b: false },
            } => dr@ == a.d_regs && da == a.desc_a && db == a.desc_b && sd == a.scale_d,
            _ => false,
        },
        ({
            let leader = 128 * a.wg;
            let wg_pre = pre.threads.subrange(leader, leader + 128);
            let vc_wg = vclock_join_range(pre.vclock, leader, leader + 128, env.n);
            let acq_wg = tma_acq_join_range(pre.tma_acquired, leader, leader + 128);
            let halves = smem_halves(pre.smem);
            general_wgmma_tile_readable(&env.l, env.place, wg_pre, vc_wg, acq_wg, pre, halves, a.desc_a, 64)
                && general_wgmma_tile_readable(&env.l, env.place, wg_pre, vc_wg, acq_wg, pre, halves, a.desc_b, 64)
        }),
        forall|row: int, col: int| 0 <= row < 64 && 0 <= col < 64 ==> #[trigger] wgmma_ss_cell_ready(env, a, pre, row, col),
    ensures
        env.step_wg(pre, post, a.wg, a.spc),
{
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
        threads: Seq::new(env.n, |t: int| if leader <= t < leader + 128 { spec_with_pc(pre.threads[t], a.spc + 1) } else { pre.threads[t] }),
        vclock: Seq::new(env.n, |t: int| if leader <= t < leader + 128 { vc_after } else { pre.vclock[t] }),
        tma_acquired: Seq::new(env.n, |t: int| if leader <= t < leader + 128 { acq_wg } else { pre.tma_acquired[t] }),
        pending_wgmmas: pre.pending_wgmmas.push(pw),
        wgmma_ordinal: pre.wgmma_ordinal.update(a.wg, pre.wgmma_ordinal[a.wg] + 1),
        ..pre
    };
    assert(env.step_wg(pre, post, a.wg, a.spc)) by {
        reveal(cta_step_warpgroup);
        let inst = env.lines[a.spc as int]->Inst_inst;
        assert forall|t: int| 0 <= t < 128 implies (#[trigger] wg_pre[t]) == pre.threads[leader + t] by {}
        assert(wgmma_qualified(inst) && verikernel_model::warp::retirement::issue(inst));
        assert(wgmma_n_dim(inst) == 64 && wgmma_d_regs(inst) == a.d_regs && wgmma_scale_d(inst) == a.scale_d && wgmma_desc_b(inst) == a.desc_b);
        let wa = spec_current_rd(pre.threads[leader], a.desc_a)->Ok_0;
        let wb = spec_current_rd(pre.threads[leader], a.desc_b)->Ok_0;
        let a_rows = set_int_range(0, 4294967296).filter(|x: int| exists|row: int, k: int|
            wgmma_desc::coordinate(64, row, k) && #[trigger] general_wgmma_row(&env.l, env.place, wa, 64, row, k) == Some(x));
        let b_rows = set_int_range(0, 4294967296).filter(|x: int| exists|col: int, k: int|
            wgmma_desc::coordinate(64, col, k) && #[trigger] general_wgmma_row(&env.l, env.place, wb, 64, col, k) == Some(x));
        assert(pw.smem_rows =~= a_rows.union(b_rows));
        assert forall|f: spec_fn(int) -> bool| (forall|x: int| 0 <= x < 4294967296 ==> #[trigger] f(x) == a_rows.contains(x))
            implies (#[trigger] set_int_range(0, 4294967296).filter(f)) == a_rows by { assert(set_int_range(0, 4294967296).filter(f) =~= a_rows); }
        assert forall|f: spec_fn(int) -> bool| (forall|x: int| 0 <= x < 4294967296 ==> #[trigger] f(x) == b_rows.contains(x))
            implies (#[trigger] set_int_range(0, 4294967296).filter(f)) == b_rows by { assert(set_int_range(0, 4294967296).filter(f) =~= b_rows); }
        assert forall|f: spec_fn(int) -> ThreadState| (forall|k: int| 0 <= k < env.n ==> #[trigger] f(k) == post.threads[k])
            implies (#[trigger] Seq::new(env.n, f)) == post.threads by { assert(Seq::new(env.n, f) =~= post.threads); }
        assert forall|f: spec_fn(int) -> Seq<nat>| (forall|k: int| 0 <= k < env.n ==> #[trigger] f(k) == post.vclock[k])
            implies (#[trigger] Seq::new(env.n, f)) == post.vclock by { assert(Seq::new(env.n, f) =~= post.vclock); }
        assert forall|f: spec_fn(int) -> Map<int, nat>| (forall|k: int| 0 <= k < env.n ==> #[trigger] f(k) == post.tma_acquired[k])
            implies (#[trigger] Seq::new(env.n, f)) == post.tma_acquired by { assert(Seq::new(env.n, f) =~= post.tma_acquired); }
        assert forall|row: int, col: int, f: spec_fn(int) -> u16|
            #![trigger wg::d_slot(row, col), Seq::new(16, f)]
            0 <= row < 64 && 0 <= col < 64 && (forall|k: int| 0 <= k < 16 ==> #[trigger] f(k) == halves[general_wgmma_half_addr(&env.l, env.place, wa, 64, row, k)])
            implies Seq::new(16, f) == wg_ss_a_seq(env, halves, wa, row) by { reveal(wg_ss_a_seq); assert(Seq::new(16, f) =~= wg_ss_a_seq(env, halves, wa, row)); }
        assert forall|row: int, col: int, f: spec_fn(int) -> u16|
            #![trigger wg::d_slot(row, col), Seq::new(16, f)]
            0 <= row < 64 && 0 <= col < 64 && (forall|k: int| 0 <= k < 16 ==> #[trigger] f(k) == halves[general_wgmma_half_addr(&env.l, env.place, wb, 64, col, k)])
            implies Seq::new(16, f) == wg_ss_b_seq(env, halves, wb, col) by { reveal(wg_ss_b_seq); assert(Seq::new(16, f) =~= wg_ss_b_seq(env, halves, wb, col)); }
        assert forall|row: int, col: int, f: spec_fn(int) -> Cut|
            #![trigger wg::d_slot(row, col), quantity::sum_cuts(16, f)]
            0 <= row < 64 && 0 <= col < 64 && (forall|k: int| 0 <= k < 16 ==> #[trigger] f(k) == smem_ideal_typed(
                Storage::Bf16, pre.smem_ideal, general_wgmma_half_addr(&env.l, env.place, wa, 64, row, k),
            )->Some_0.mul(smem_ideal_typed(
                Storage::Bf16, pre.smem_ideal, general_wgmma_half_addr(&env.l, env.place, wb, 64, col, k),
            )->Some_0))
            implies quantity::sum_cuts(16, f) == wg_ss_sum_cuts(env, pre.smem_ideal, wa, wb, row, col) by {
            reveal(wg_ss_sum_cuts);
            lemma_sum_cuts_ext(16, f, |k: int| smem_ideal_typed(
                Storage::Bf16, pre.smem_ideal, general_wgmma_half_addr(&env.l, env.place, wa, 64, row, k),
            )->Some_0.mul(smem_ideal_typed(
                Storage::Bf16, pre.smem_ideal, general_wgmma_half_addr(&env.l, env.place, wb, 64, col, k),
            )->Some_0));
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
                    Some(prev) => (prev.result_words[lt].dom().contains(d_reg.id) && prev.result_ideals[lt].dom().contains(d_reg.id),
                        if prev.result_words[lt].dom().contains(d_reg.id) { prev.result_words[lt][d_reg.id] as u32 } else { 0u32 },
                        prev.result_ideals[lt].get(d_reg.id)),
                    None => (spec_current_f(wg_pre[lt], d_reg) is Ok,
                        match spec_current_f(wg_pre[lt], d_reg) { Ok(v) => v as u32, Err(_) => 0u32 },
                        ideal_reg(wg_pre[lt], pre_iv, d_reg)),
                }
            };
            let dot = Bf16Dot { a: wg_ss_a_seq(env, halves, wa, row), b: wg_ss_b_seq(env, halves, wb, col), c: c_bits };
            let res = resolve_bf16_dot(dot, env.l.target_arch, (env.svc.wgmma_choices)(env.c, a.wg, ord, row, col));
            &&& c_ok && c_ideal_opt is Some && res is Some
            &&& pw.result_words[lt][d_reg.id] == res->Some_0 as int
            &&& pw.result_ideals[lt][d_reg.id] == c_ideal_opt->Some_0.add(wg_ss_sum_cuts(env, pre.smem_ideal, wa, wb, row, col))
        } by {
            assert(wgmma_ss_cell_ready(env, a, pre, row, col) && wgmma_ss_cell_ok(env, a, pre, pw, row, col));
            reveal(wgmma_ss_cell_ready);
            reveal(wgmma_ss_cell_ok);
            lemma_d_slot_bounds(row, col, 64);
        }
        assert(post.pending_wgmmas == pre.pending_wgmmas.push(pw));
        assert(forall|t: int, i: int| #![trigger wg_pre[t], a.d_regs[i]] 0 <= t < 128 && 0 <= i < 32 ==> a.d_regs[i].id < wg_pre[t].f.len());
        assert(pw.smem_rows =~= set_int_range(0, 4294967296).filter(|x: int| exists|row: int, k: int|
            wgmma_desc::coordinate(64, row, k) && #[trigger] general_wgmma_row(&env.l, env.place, spec_current_rd(wg_pre[0], a.desc_a)->Ok_0, 64, row, k) == Some(x),
        ).union(set_int_range(0, 4294967296).filter(|x: int| exists|col: int, k: int|
            wgmma_desc::coordinate(64, col, k) && #[trigger] general_wgmma_row(&env.l, env.place, spec_current_rd(wg_pre[0], a.desc_b)->Ok_0, 64, col, k) == Some(x),
        )));
    }
    post
}

} // verus!
