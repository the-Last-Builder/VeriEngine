//! Pure model-level constructive pack lemmas for Stage-2 `WgmmaMmaAsyncRsBf16`
//! (`n_dim in {64, 128}`, `scale_d = true`, any `wg`), isolated from
//! `TcOnlinePlan` and `tc_inv_*` for fast SMT solving.
use super::cta_wgmma_model::*;
use super::cta_wgmma_model_rs::*;
use crate::tiled::pipeline::cta_wf::*;
use crate::tiled::pipeline::cta_wgmma_model::*;
use verikernel_model::fragments::*;
use verikernel_model::fragments::warpgroup as wg;
use verikernel_model::hardware::tensor::Bf16Dot;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::warp::descriptor as wgmma_desc;
use verikernel_model::warp::product as warp_mma;
use verimath_model::analysis::Cut;
use verimath_model::opspec::value::*;
use verimath_model::opspec::Storage;
use vstd::prelude::*;
use vstd::set_lib::*;

verus! {

#[verifier::opaque]
spec fn wgmma_rs_pack_pw(env: WgModelEnv, a: WgRsArgs, pre: CtaState) -> PendingWgmma {
    let leader = 128 * a.wg;
    let halves = smem_halves(pre.smem);
    let wb = spec_current_rd(pre.threads[leader], a.desc_b)->Ok_0;
    let ord = pre.wgmma_ordinal[a.wg];
    let n_dim = a.n_dim as int;
    let d_set = regf32_seq_set(a.d_regs);
    let a_set = Set::empty().insert(a.a_r4[0].id).insert(a.a_r4[1].id).insert(a.a_r4[2].id).insert(a.a_r4[3].id);
    let b_rows = set_int_range(0, 4294967296).filter(|x: int| exists|col: int, k: int|
        wgmma_desc::coordinate(n_dim, col, k) && #[trigger] general_wgmma_row(&env.l, env.place, wb, n_dim, col, k) == Some(x));
    let slot_of = |id: u32| choose|i: int| 0 <= i < a.d_regs.len() && (#[trigger] a.d_regs[i]).id == id;
    let cell_w = |lt: int, ai: int| -> int {
        let (row, col) = wg::d_coord(lt, ai);
        let d_reg = a.d_regs[ai];
        let a_seq = Seq::new(16, |k: int| {
            let (u, j, h) = wg::a_slot(row, k);
            bf16_half(spec_current_r(pre.threads[leader + u], a.a_r4[j])->Ok_0 as u32, h)
        });
        let b_seq = Seq::new(16, |k: int| halves[general_wgmma_half_addr(&env.l, env.place, wb, n_dim, col, k)]);
        let acc = match wgmma_latest_pending(pre.pending_wgmmas, a.wg, d_reg.id) {
            Some(prev) => prev.result_words[lt][d_reg.id] as u32,
            None => spec_current_f(pre.threads[leader + lt], d_reg)->Ok_0 as u32,
        };
        resolve_bf16_dot(Bf16Dot { a: a_seq, b: b_seq, c: acc }, env.l.target_arch, (env.svc.wgmma_choices)(env.c, a.wg, ord, row, col))->Some_0 as int
    };
    let cell_i = |lt: int, ai: int| -> Cut {
        let (row, col) = wg::d_coord(lt, ai);
        let d_reg = a.d_regs[ai];
        let pre_iv = IdealValues { regs: pre.ideal_regs[leader + lt], words: pre.global_ideal };
        let acc = match wgmma_latest_pending(pre.pending_wgmmas, a.wg, d_reg.id) {
            Some(prev) => prev.result_ideals[lt][d_reg.id],
            None => ideal_reg(pre.threads[leader + lt], pre_iv, d_reg)->Some_0,
        };
        acc.add(quantity::sum_cuts(16, |k: int| {
            let (u, j, h) = wg::a_slot(row, k);
            pre.packed_regs[leader + u][(a.a_r4[j].id, h)].mul(smem_ideal_typed(
                Storage::Bf16, pre.smem_ideal, general_wgmma_half_addr(&env.l, env.place, wb, n_dim, col, k),
            )->Some_0)
        }))
    };
    PendingWgmma {
        warpgroup: a.wg as nat, n_dim: a.n_dim, group_id: None, smem_rows: b_rows,
        d_reg_ids: d_set, a_reg_ids: a_set,
        result_words: Seq::new(128, |lt: int| Map::new(d_set, |id: u32| cell_w(lt, slot_of(id)))),
        result_ideals: Seq::new(128, |lt: int| Map::new(d_set, |id: u32| cell_i(lt, slot_of(id)))),
    }
}

proof fn lemma_wg_rs_pack_pw_props(env: WgModelEnv, a: WgRsArgs, pre: CtaState)
    requires
        cta_state_shapes(pre, env.n),
        0 <= a.wg && 128 * a.wg + 128 <= env.n,
        a.n_dim == 64 || a.n_dim == 128,
        a.d_regs.len() == (a.n_dim / 2) as nat,
        forall|i: int, j: int| 0 <= i < j < a.d_regs.len() ==> (#[trigger] a.d_regs[i]).id != (#[trigger] a.d_regs[j]).id,
        forall|row: int, col: int| 0 <= row < 64 && 0 <= col < a.n_dim as int ==> #[trigger] wgmma_rs_cell_ready(env, a, pre, row, col),
    ensures
        ({
            let leader = 128 * a.wg;
            let pw = wgmma_rs_pack_pw(env, a, pre);
            let d_set = regf32_seq_set(a.d_regs);
            let a_set = Set::empty().insert(a.a_r4[0].id).insert(a.a_r4[1].id).insert(a.a_r4[2].id).insert(a.a_r4[3].id);
            let wb = spec_current_rd(pre.threads[leader], a.desc_b)->Ok_0;
            let n_dim = a.n_dim as int;
            &&& pw.warpgroup == a.wg as nat && pw.n_dim == a.n_dim && pw.group_id is None
            &&& pw.d_reg_ids == d_set && pw.a_reg_ids == a_set
            &&& pw.result_words.len() == 128 && pw.result_ideals.len() == 128
            &&& (forall|lt: int| 0 <= lt < 128 ==> (#[trigger] pw.result_words[lt]).dom() == d_set
                && pw.result_ideals[lt].dom() == d_set)
            &&& (forall|x: int| pw.smem_rows.contains(x) <==> (0 <= x < 4294967296 &&
                exists|col: int, k: int| wgmma_desc::coordinate(n_dim, col, k)
                    && #[trigger] general_wgmma_row(&env.l, env.place, wb, n_dim, col, k) == Some(x)))
            &&& (forall|row: int, col: int| 0 <= row < 64 && 0 <= col < n_dim ==>
                #[trigger] wgmma_rs_cell_ok(env, a, pre, pw, row, col))
        }),
{
    reveal(wgmma_rs_pack_pw);
    let pw = wgmma_rs_pack_pw(env, a, pre);
    assert forall|row: int, col: int| 0 <= row < 64 && 0 <= col < a.n_dim as int implies
        #[trigger] wgmma_rs_cell_ok(env, a, pre, pw, row, col) by {
        assert(wgmma_rs_cell_ready(env, a, pre, row, col));
        reveal(wgmma_rs_cell_ready);
        reveal(wgmma_rs_cell_ok);
        lemma_d_slot_bounds(row, col, a.n_dim);
        let (lt, ai) = wg::d_slot(row, col);
        lemma_regf32_seq_set_contains(a.d_regs, ai);
        assert((choose|i: int| 0 <= i < a.d_regs.len() && (#[trigger] a.d_regs[i]).id == a.d_regs[ai].id) == ai);
    }
}

#[verifier::opaque]
spec fn wg_rs_a_seq(wg_pre: Seq<ThreadState>, a_r4: [Reg32; 4], row: int) -> Seq<u16> {
    Seq::new(16, |k: int| {
        let (u, j, h) = wg::a_slot(row, k);
        bf16_half(spec_current_r(wg_pre[u], a_r4[j])->Ok_0 as u32, h)
    })
}

#[verifier::opaque]
spec fn wg_rs_b_seq(env: WgModelEnv, halves: Map<int, u16>, wb: int, n_dim: int, col: int) -> Seq<u16> {
    Seq::new(16, |k: int| halves[general_wgmma_half_addr(&env.l, env.place, wb, n_dim, col, k)])
}

#[verifier::opaque]
spec fn wg_rs_sum_cuts(env: WgModelEnv, a: WgRsArgs, pre: CtaState, wb: int, row: int, col: int) -> Cut {
    let leader = 128 * a.wg;
    quantity::sum_cuts(16, |k: int| {
        let (u, j, h) = wg::a_slot(row, k);
        pre.packed_regs[leader + u][(a.a_r4[j].id, h)].mul(smem_ideal_typed(
            Storage::Bf16, pre.smem_ideal, general_wgmma_half_addr(&env.l, env.place, wb, a.n_dim as int, col, k),
        )->Some_0)
    })
}

proof fn lemma_wg_rs_pack_cell_bridge(
    env: WgModelEnv,
    a: WgRsArgs,
    pre: CtaState,
    pw: PendingWgmma,
    rc: (int, int),
)
    requires
        cta_state_shapes(pre, env.n),
        0 <= a.wg && 128 * a.wg + 128 <= env.n,
        a.n_dim == 64 || a.n_dim == 128,
        0 <= rc.0 < 64 && 0 <= rc.1 < a.n_dim as int,
        wgmma_rs_cell_ready(env, a, pre, rc.0, rc.1),
        wgmma_rs_cell_ok(env, a, pre, pw, rc.0, rc.1),
    ensures
        ({
            let leader = 128 * a.wg;
            let wg_pre = pre.threads.subrange(leader, leader + 128);
            let halves = smem_halves(pre.smem);
            let wb = spec_current_rd(wg_pre[0], a.desc_b)->Ok_0;
            let n_dim = a.n_dim as int;
            let ord = pre.wgmma_ordinal[a.wg];
            let (lt, ai) = wg::d_slot(rc.0, rc.1);
            let d_reg = a.d_regs[ai];
            let pre_iv = IdealValues { regs: pre.ideal_regs[leader + lt], words: pre.global_ideal };
            let (c_ok, c_bits, c_ideal_opt) = match wgmma_latest_pending(pre.pending_wgmmas, a.wg, d_reg.id) {
                Some(prev) => (prev.result_words[lt].dom().contains(d_reg.id) && prev.result_ideals[lt].dom().contains(d_reg.id),
                    if prev.result_words[lt].dom().contains(d_reg.id) { prev.result_words[lt][d_reg.id] as u32 } else { 0u32 },
                    prev.result_ideals[lt].get(d_reg.id)),
                None => (spec_current_f(wg_pre[lt], d_reg) is Ok,
                    match spec_current_f(wg_pre[lt], d_reg) { Ok(v) => v as u32, Err(_) => 0u32 },
                    ideal_reg(wg_pre[lt], pre_iv, d_reg)),
            };
            let dot = Bf16Dot { a: wg_rs_a_seq(wg_pre, a.a_r4, rc.0), b: wg_rs_b_seq(env, halves, wb, n_dim, rc.1), c: c_bits };
            let res = resolve_bf16_dot(dot, env.l.target_arch, (env.svc.wgmma_choices)(env.c, a.wg, ord, rc.0, rc.1));
            &&& c_ok && c_ideal_opt is Some && res is Some
            &&& pw.result_words[lt][d_reg.id] == res->Some_0 as int
            &&& pw.result_ideals[lt][d_reg.id] == c_ideal_opt->Some_0.add(wg_rs_sum_cuts(env, a, pre, wb, rc.0, rc.1))
        }),
{
    reveal(wgmma_rs_cell_ready);
    reveal(wgmma_rs_cell_ok);
    reveal(wg_rs_a_seq);
    reveal(wg_rs_b_seq);
    reveal(wg_rs_sum_cuts);
    lemma_d_slot_bounds(rc.0, rc.1, a.n_dim);
    let leader = 128 * a.wg;
    let wg_pre = pre.threads.subrange(leader, leader + 128);
    let (lt, _) = wg::d_slot(rc.0, rc.1);
    assert(wg_pre[0] == pre.threads[leader] && wg_pre[lt] == pre.threads[leader + lt]);
    assert forall|k: int| 0 <= k < 16 implies {
        let (u, j, h) = #[trigger] wg::a_slot(rc.0, k);
        bf16_half(spec_current_r(pre.threads[leader + u], a.a_r4[j])->Ok_0 as u32, h)
            == wg_rs_a_seq(wg_pre, a.a_r4, rc.0)[k]
    } by {
        let (u, _, _) = wg::a_slot(rc.0, k);
        assert(0 <= u < 128 && wg_pre[u] == pre.threads[leader + u]);
    }
    assert(Seq::new(16, |k: int| {
        let (u, j, h) = wg::a_slot(rc.0, k);
        bf16_half(spec_current_r(pre.threads[leader + u], a.a_r4[j])->Ok_0 as u32, h)
    }) =~= wg_rs_a_seq(wg_pre, a.a_r4, rc.0));
    let halves = smem_halves(pre.smem);
    let wb = spec_current_rd(wg_pre[0], a.desc_b)->Ok_0;
    let n_dim = a.n_dim as int;
    assert(Seq::new(16, |k: int| halves[general_wgmma_half_addr(&env.l, env.place, wb, n_dim, rc.1, k)])
        =~= wg_rs_b_seq(env, halves, wb, n_dim, rc.1));
    lemma_sum_cuts_ext(
        16,
        |k: int| {
            let (u, j, h) = wg::a_slot(rc.0, k);
            pre.packed_regs[leader + u][(a.a_r4[j].id, h)].mul(smem_ideal_typed(
                Storage::Bf16, pre.smem_ideal, general_wgmma_half_addr(&env.l, env.place, wb, n_dim, rc.1, k),
            )->Some_0)
        },
        |k: int| {
            let (u, j, h) = wg::a_slot(rc.0, k);
            pre.packed_regs[leader + u][(a.a_r4[j].id, h)].mul(smem_ideal_typed(
                Storage::Bf16, pre.smem_ideal, general_wgmma_half_addr(&env.l, env.place, wb, n_dim, rc.1, k),
            )->Some_0)
        },
    );
}

/// Constructive existence of `cta_step_warpgroup` for Stage-2 `WgmmaMmaAsyncRsBf16`.
pub proof fn lemma_wg_rs_pack(env: WgModelEnv, a: WgRsArgs, pre: CtaState) -> (post: CtaState)
    requires
        cta_state_shapes(pre, env.n),
        0 <= a.wg && 128 * a.wg + 128 <= env.n && a.spc < env.lines.len(),
        a.n_dim == 64 || a.n_dim == 128,
        env.l.target_arch.spec_supports_wgmma(),
        spec_wgmma_reg_cap_ok(&env.l, env.lines, pre.wg_reg_cap, a.wg as nat, a.n_dim as int),
        pre.wgmma_seen_fence[a.wg],
        a.d_regs.len() == (a.n_dim / 2) as nat,
        forall|i: int| 0 <= i < a.d_regs.len() ==> !pre.wgmma_unfenced_f[a.wg].contains((#[trigger] a.d_regs[i]).id),
        forall|j: int| 0 <= j < 4 ==> !pre.wgmma_unfenced_r[a.wg].contains((#[trigger] a.a_r4[j]).id),
        forall|i: int, j: int| 0 <= i < j < a.d_regs.len() ==> (#[trigger] a.d_regs[i]).id != (#[trigger] a.d_regs[j]).id,
        forall|pi: int| 0 <= pi < pre.pending_wgmmas.len() && (#[trigger] pre.pending_wgmmas[pi]).warpgroup == a.wg as nat ==>
            forall|di: int| 0 <= di < a.d_regs.len() && pre.pending_wgmmas[pi].d_reg_ids.contains((#[trigger] a.d_regs[di]).id)
                ==> pre.pending_wgmmas[pi].n_dim == a.n_dim,
        ({
            let leader = 128 * a.wg;
            let wg_pre = pre.threads.subrange(leader, leader + 128);
            let vc_wg = vclock_join_range(pre.vclock, leader, leader + 128, env.n);
            let acq_wg = tma_acq_join_range(pre.tma_acquired, leader, leader + 128);
            let halves = smem_halves(pre.smem);
            &&& (forall|t: int| 0 <= t < 128 ==> (#[trigger] wg_pre[t]).pc == a.spc
                && pre.wg_branch_history[leader + t] == pre.wg_branch_history[leader])
            &&& (forall|t: int, i: int| #![trigger wg_pre[t], a.d_regs[i]]
                0 <= t < 128 && 0 <= i < a.d_regs.len() ==> a.d_regs[i].id < wg_pre[t].f.len())
            &&& (forall|t: int, j: int| #![trigger wg_pre[t], a.a_r4[j]]
                0 <= t < 128 && 0 <= j < 4 ==>
                spec_current_r(wg_pre[t], a.a_r4[j]) is Ok
                    && warp_mma::packed_pair(pre.packed_regs[leader + t], a.a_r4[j].id))
            &&& general_wgmma_tile_readable(&env.l, env.place, wg_pre, vc_wg, acq_wg, pre, halves, a.desc_b, a.n_dim as int)
        }),
        match env.lines[a.spc as int] {
            FlatPtxLine::Inst {
                inst: KernelInst::WgmmaMmaAsyncRsBf16 { d_regs: dr, a_r4: ar, desc_b: db, n_dim: nd, scale_d: true, trans_b: false },
            } => dr@ == a.d_regs && ar == a.a_r4 && db == a.desc_b && nd == a.n_dim,
            _ => false,
        },
        forall|row: int, col: int| 0 <= row < 64 && 0 <= col < a.n_dim as int ==> #[trigger] wgmma_rs_cell_ready(env, a, pre, row, col),
    ensures
        env.step_wg(pre, post, a.wg, a.spc),
{
    lemma_wg_rs_pack_pw_props(env, a, pre);
    let leader = 128 * a.wg;
    let wg_pre = pre.threads.subrange(leader, leader + 128);
    let halves = smem_halves(pre.smem);
    let vc_wg = vclock_join_range(pre.vclock, leader, leader + 128, env.n);
    let acq_wg = tma_acq_join_range(pre.tma_acquired, leader, leader + 128);
    lemma_vclock_join_ge_wf(pre.vclock, leader, leader + 128, env.n, leader, leader);
    let vc_after = vc_wg.update(leader, vc_wg[leader] + 1);
    let pw = wgmma_rs_pack_pw(env, a, pre);
    let post = CtaState {
        threads: Seq::new(env.n, |t: int| if leader <= t < leader + 128 { spec_with_pc(pre.threads[t], a.spc + 1) } else { pre.threads[t] }),
        vclock: Seq::new(env.n, |t: int| if leader <= t < leader + 128 { vc_after } else { pre.vclock[t] }),
        tma_acquired: Seq::new(env.n, |t: int| if leader <= t < leader + 128 { acq_wg } else { pre.tma_acquired[t] }),
        pending_wgmmas: pre.pending_wgmmas.push(pw),
        wgmma_ordinal: pre.wgmma_ordinal.update(a.wg, pre.wgmma_ordinal[a.wg] + 1),
        ..pre
    };
    let wb = spec_current_rd(wg_pre[0], a.desc_b)->Ok_0;
    let n_dim = a.n_dim as int;
    let ord = pre.wgmma_ordinal[a.wg];
    assert(wb == spec_current_rd(pre.threads[leader], a.desc_b)->Ok_0);
    assert forall|row: int, col: int| 0 <= row < 64 && 0 <= col < n_dim implies {
        let (lt, ai) = #[trigger] wg::d_slot(row, col);
        let d_reg = a.d_regs[ai];
        let pre_iv = IdealValues { regs: pre.ideal_regs[leader + lt], words: pre.global_ideal };
        let (c_ok, c_bits, c_ideal_opt) = match wgmma_latest_pending(pre.pending_wgmmas, a.wg, d_reg.id) {
            Some(prev) => (prev.result_words[lt].dom().contains(d_reg.id) && prev.result_ideals[lt].dom().contains(d_reg.id),
                if prev.result_words[lt].dom().contains(d_reg.id) { prev.result_words[lt][d_reg.id] as u32 } else { 0u32 },
                prev.result_ideals[lt].get(d_reg.id)),
            None => (spec_current_f(wg_pre[lt], d_reg) is Ok,
                match spec_current_f(wg_pre[lt], d_reg) { Ok(v) => v as u32, Err(_) => 0u32 },
                ideal_reg(wg_pre[lt], pre_iv, d_reg)),
        };
        let dot = Bf16Dot { a: wg_rs_a_seq(wg_pre, a.a_r4, row), b: wg_rs_b_seq(env, halves, wb, n_dim, col), c: c_bits };
        let res = resolve_bf16_dot(dot, env.l.target_arch, (env.svc.wgmma_choices)(env.c, a.wg, ord, row, col));
        &&& c_ok && c_ideal_opt is Some && res is Some
        &&& pw.result_words[lt][d_reg.id] == res->Some_0 as int
        &&& pw.result_ideals[lt][d_reg.id] == c_ideal_opt->Some_0.add(wg_rs_sum_cuts(env, a, pre, wb, row, col))
    } by {
        lemma_wg_rs_pack_cell_bridge(env, a, pre, pw, (row, col));
    }
    assert(env.step_wg(pre, post, a.wg, a.spc)) by {
        reveal(cta_step_warpgroup);
        let inst = env.lines[a.spc as int]->Inst_inst;
        assert(wgmma_qualified(inst) && verikernel_model::warp::retirement::issue(inst));
        assert(wgmma_n_dim(inst) == n_dim && wgmma_d_regs(inst) == a.d_regs && wgmma_scale_d(inst) && wgmma_desc_b(inst) == a.desc_b);
        let b_rows = set_int_range(0, 4294967296).filter(|x: int| exists|col: int, k: int|
            wgmma_desc::coordinate(n_dim, col, k) && #[trigger] general_wgmma_row(&env.l, env.place, wb, n_dim, col, k) == Some(x));
        assert(pw.smem_rows =~= b_rows);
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
            0 <= row < 64 && 0 <= col < n_dim && (forall|k: int| 0 <= k < 16 ==> {
                let (u, j, h) = wg::a_slot(row, k);
                #[trigger] f(k) == bf16_half(spec_current_r(wg_pre[u], a.a_r4[j])->Ok_0 as u32, h)
            }) implies Seq::new(16, f) == wg_rs_a_seq(wg_pre, a.a_r4, row) by {
            reveal(wg_rs_a_seq);
            assert(Seq::new(16, f) =~= wg_rs_a_seq(wg_pre, a.a_r4, row));
        }
        assert forall|row: int, col: int, f: spec_fn(int) -> u16|
            #![trigger wg::d_slot(row, col), Seq::new(16, f)]
            0 <= row < 64 && 0 <= col < n_dim && (forall|k: int| 0 <= k < 16 ==> #[trigger] f(k) == halves[general_wgmma_half_addr(&env.l, env.place, wb, n_dim, col, k)])
            implies Seq::new(16, f) == wg_rs_b_seq(env, halves, wb, n_dim, col) by {
            reveal(wg_rs_b_seq);
            assert(Seq::new(16, f) =~= wg_rs_b_seq(env, halves, wb, n_dim, col));
        }
        assert forall|row: int, col: int, f: spec_fn(int) -> Cut|
            #![trigger wg::d_slot(row, col), quantity::sum_cuts(16, f)]
            0 <= row < 64 && 0 <= col < n_dim && (forall|k: int| 0 <= k < 16 ==> {
                let (u, j, h) = wg::a_slot(row, k);
                #[trigger] f(k) == pre.packed_regs[leader + u][(a.a_r4[j].id, h)].mul(smem_ideal_typed(
                    Storage::Bf16, pre.smem_ideal, general_wgmma_half_addr(&env.l, env.place, wb, n_dim, col, k),
                )->Some_0)
            }) implies quantity::sum_cuts(16, f) == wg_rs_sum_cuts(env, a, pre, wb, row, col) by {
            reveal(wg_rs_sum_cuts);
            lemma_sum_cuts_ext(16, f, |k: int| {
                let (u, j, h) = wg::a_slot(row, k);
                pre.packed_regs[leader + u][(a.a_r4[j].id, h)].mul(smem_ideal_typed(
                    Storage::Bf16, pre.smem_ideal, general_wgmma_half_addr(&env.l, env.place, wb, n_dim, col, k),
                )->Some_0)
            });
        }
        assert(post.pending_wgmmas == pre.pending_wgmmas.push(pw));
    }
    post
}

} // verus!
