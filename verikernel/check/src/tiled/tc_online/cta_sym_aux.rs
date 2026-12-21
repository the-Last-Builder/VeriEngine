//! Helper lemmas and opaque accessors for finite symbolic prologue soundness.
use super::cta_ctx::*;
use super::cta_exec_ctrl::*;
use super::plan_prologue::*;
use super::plan_sym::*;
use super::plan_types::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::analysis::Cut;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use vstd::arithmetic::div_mod::*;
use vstd::arithmetic::power2::*;
use vstd::prelude::*;

verus! {

/// Construct the immutable `CtaStepEnv` for a `TcCtaCtx`.
pub open spec fn tc_step_env(ctx: TcCtaCtx) -> CtaStepEnv {
    CtaStepEnv {
        s: ctx.s,
        l: ctx.l,
        inp: ctx.inp,
        place: ctx.place(),
        lines: ctx.lines(),
        contexts: ctx.members(),
    }
}

/// Induction: `spec_shr_iter(a, k) == a / pow2(k)` for `a >= 0`.
pub proof fn lemma_shr_iter_div(a: int, k: nat)
    requires
        a >= 0,
    ensures
        spec_shr_iter(a, k) == a / (pow2(k) as int),
    decreases k,
{
    lemma_pow2_pos(k);
    if k == 0 {
        assert(pow2(0) == 1) by {
            lemma2_to64();
        }
    } else {
        let km1 = (k - 1) as nat;
        lemma_pow2_pos(km1);
        lemma_shr_iter_div(a / 2, km1);
        lemma_div_denominator(a, 2, pow2(km1) as int);
        lemma_pow2_adds(1, km1);
        assert(pow2(1) == 2) by {
            lemma2_to64();
        }
    }
}

/// Induction: `spec_shl_iter(a, k) == a * pow2(k)` when no 32-bit wrap occurs.
pub proof fn lemma_shl_iter_mul(a: int, k: nat)
    requires
        0 <= a,
        a * (pow2(k) as int) < 4294967296,
    ensures
        spec_shl_iter(a, k) == a * (pow2(k) as int),
    decreases k,
{
    lemma_pow2_pos(k);
    if k == 0 {
        assert(pow2(0) == 1) by {
            lemma2_to64();
        }
        assert(spec_shl_iter(a, 0) == a && a * 1 == a);
    } else {
        let km1 = (k - 1) as nat;
        lemma_pow2_pos(km1);
        lemma_pow2_adds(1, km1);
        assert(pow2(1) == 2) by {
            lemma2_to64();
        }
        assert(2 * (pow2(km1) as int) == pow2(k) as int);
        assert(0 <= a * 2 < 4294967296 && (a * 2) * (pow2(km1) as int) == a * (pow2(k) as int))
            by (nonlinear_arith)
            requires
                0 <= a,
                pow2(km1) >= 1,
                2 * (pow2(km1) as int) == pow2(k) as int,
                a * (pow2(k) as int) < 4294967296,
        ;
        lemma_small_mod((a * 2) as nat, 4294967296nat);
        assert((a * 2) % 4294967296 == a * 2);
        lemma_shl_iter_mul(a * 2, km1);
        assert(spec_shl_iter(a, k) == spec_shl_iter((a * 2) % 4294967296, km1));
    }
}

/// Soundness of `tc_sym_retain_persist` on `tc_sym_agrees`.
pub proof fn lemma_sym_retain_sound(
    ctx: TcCtaCtx,
    t: int,
    sf: TcSymView,
    th: ThreadState,
    iregs: Map<u32, Cut>,
)
    requires
        tc_sym_agrees(ctx.geo(), &ctx.l, ctx.place(), ctx.members()[t], sf, th, iregs),
    ensures
        tc_sym_agrees(
            ctx.geo(),
            &ctx.l,
            ctx.place(),
            ctx.members()[t],
            tc_sym_retain_persist(ctx.geo(), &ctx.plan.regs, sf),
            th,
            iregs,
        ),
{
    reveal(tc_sym_agrees);
    reveal(tc_sym_retain_persist);
}

/// Read an agreed `u32` register without opening `tc_sym_agrees` in caller.
pub proof fn lemma_sym_get_r(
    ctx: TcCtaCtx,
    t: int,
    sf: TcSymView,
    th: ThreadState,
    iregs: Map<u32, Cut>,
    r: Reg32,
) -> (v: int)
    requires
        tc_sym_agrees(ctx.geo(), &ctx.l, ctx.place(), ctx.members()[t], sf, th, iregs),
        (r.id as int) < sf.r.len(),
        eval_tc_u32(ctx.geo(), &ctx.l, ctx.place(), ctx.members()[t], sf.r[r.id as int]) is Some,
    ensures
        spec_current_r(th, r) == Ok(v),
        v == eval_tc_u32(
            ctx.geo(),
            &ctx.l,
            ctx.place(),
            ctx.members()[t],
            sf.r[r.id as int],
        )->Some_0,
        0 <= v <= u32::MAX as int,
        sf.r.len() == th.r.len(),
{
    reveal(tc_sym_agrees);
    let _ = sf.r[r.id as int];
    eval_tc_u32(ctx.geo(), &ctx.l, ctx.place(), ctx.members()[t], sf.r[r.id as int])->Some_0
}

/// Read an agreed `u64` register without opening `tc_sym_agrees` in caller.
pub proof fn lemma_sym_get_rd(
    ctx: TcCtaCtx,
    t: int,
    sf: TcSymView,
    th: ThreadState,
    iregs: Map<u32, Cut>,
    r: Reg64,
) -> (v: int)
    requires
        tc_sym_agrees(ctx.geo(), &ctx.l, ctx.place(), ctx.members()[t], sf, th, iregs),
        (r.id as int) < sf.rd.len(),
        eval_tc_u64(ctx.geo(), &ctx.l, ctx.place(), ctx.members()[t], sf.rd[r.id as int]) is Some,
    ensures
        spec_current_rd(th, r) == Ok(v),
        v == eval_tc_u64(
            ctx.geo(),
            &ctx.l,
            ctx.place(),
            ctx.members()[t],
            sf.rd[r.id as int],
        )->Some_0,
        0 <= v <= u64::MAX as int,
        sf.rd.len() == th.rd.len(),
{
    reveal(tc_sym_agrees);
    assert(eval_tc_u64(
        ctx.geo(),
        &ctx.l,
        ctx.place(),
        ctx.members()[t],
        sf.rd[r.id as int],
    ) is Some);
    eval_tc_u64(ctx.geo(), &ctx.l, ctx.place(), ctx.members()[t], sf.rd[r.id as int])->Some_0
}

/// Read an agreed `Pred` (`IsLeader`) without opening `tc_sym_agrees` in caller.
pub proof fn lemma_sym_get_leader(
    ctx: TcCtaCtx,
    t: int,
    sf: TcSymView,
    th: ThreadState,
    iregs: Map<u32, Cut>,
    p: Pred,
)
    requires
        tc_sym_agrees(ctx.geo(), &ctx.l, ctx.place(), ctx.members()[t], sf, th, iregs),
        (p.id as int) < sf.p.len(),
        sf.p[p.id as int] == TcSymPred::IsLeader,
    ensures
        spec_current_p(th, p) == Ok(ctx.members()[t].coords.tid_x == 0),
        sf.p.len() == th.p.len(),
{
    reveal(tc_sym_agrees);
    assert(sf.p[p.id as int] == TcSymPred::IsLeader);
}

/// Update one `u32` register in `tc_sym_agrees`.
pub proof fn lemma_sym_upd_r(
    ctx: TcCtaCtx,
    t: int,
    sf: TcSymView,
    pre: CtaState,
    post: CtaState,
    upd: (Reg32, TcSymU32, int),
)
    requires
        tc_sym_agrees(
            ctx.geo(),
            &ctx.l,
            ctx.place(),
            ctx.members()[t],
            sf,
            pre.threads[t],
            pre.ideal_regs[t],
        ),
        (upd.0.id as int) < sf.r.len(),
        post.threads[t] == spec_with_pc(
            spec_set_r(pre.threads[t], upd.0.id, upd.2),
            pre.threads[t].pc + 1,
        ),
        post.ideal_regs[t] == pre.ideal_regs[t],
        eval_tc_u32(ctx.geo(), &ctx.l, ctx.place(), ctx.members()[t], upd.1) == Some(upd.2),
        0 <= upd.2 <= u32::MAX as int,
    ensures
        tc_sym_agrees(
            ctx.geo(),
            &ctx.l,
            ctx.place(),
            ctx.members()[t],
            TcSymView { r: sf.r.update(upd.0.id as int, upd.1), ..sf },
            post.threads[t],
            post.ideal_regs[t],
        ),
{
    reveal(tc_sym_agrees);
    let sf2 = TcSymView { r: sf.r.update(upd.0.id as int, upd.1), ..sf };
    assert forall|i: int| 0 <= i < sf2.r.len() implies match eval_tc_u32(
        ctx.geo(),
        &ctx.l,
        ctx.place(),
        ctx.members()[t],
        #[trigger] sf2.r[i],
    ) {
        Some(v) => post.threads[t].r[i] == Some(v) && 0 <= v <= u32::MAX as int,
        None => true,
    } by {
        if i != upd.0.id as int {
            let _ = sf.r[i];
        }
    }
}

/// Update one `u64` / `pred` / `f32` register in `tc_sym_agrees`.
pub proof fn lemma_sym_upd_other(
    ctx: TcCtaCtx,
    t: int,
    sf: TcSymView,
    sf2: TcSymView,
    pre: CtaState,
    post: CtaState,
)
    requires
        tc_sym_agrees(
            ctx.geo(),
            &ctx.l,
            ctx.place(),
            ctx.members()[t],
            sf,
            pre.threads[t],
            pre.ideal_regs[t],
        ),
        sf2.r.len() == sf.r.len() && sf2.rd.len() == sf.rd.len() && sf2.p.len() == sf.p.len()
            && sf2.f.len() == sf.f.len(),
        post.threads[t].r == pre.threads[t].r && sf2.r == sf.r,
        (post.threads[t].rd == pre.threads[t].rd && sf2.rd == sf.rd) || exists|
            d: u32,
            sv: TcSymU64,
            v: int,
        |
            (d as int) < sf.rd.len() && sf2.rd == sf.rd.update(d as int, sv) && post.threads[t].rd
                == pre.threads[t].rd.update(d as int, Some(v)) && eval_tc_u64(
                ctx.geo(),
                &ctx.l,
                ctx.place(),
                ctx.members()[t],
                sv,
            ) == Some(v) && 0 <= v <= u64::MAX as int,
        (post.threads[t].p == pre.threads[t].p && sf2.p == sf.p) || exists|d: u32|
            (d as int) < sf.p.len() && sf2.p == sf.p.update(d as int, TcSymPred::IsLeader)
                && post.threads[t].p == pre.threads[t].p.update(
                d as int,
                Some(ctx.members()[t].coords.tid_x == 0),
            ),
        (post.threads[t].f == pre.threads[t].f && post.ideal_regs[t] == pre.ideal_regs[t] && sf2.f
            == sf.f) || exists|d: u32, bits: u32|
            (d as int) < sf.f.len() && sf2.f == sf.f.update(d as int, TcSymF32::ConstBits { bits })
                && post.threads[t].f == pre.threads[t].f.update(d as int, Some(bits as int))
                && post.ideal_regs[t] == pre.ideal_regs[t].remove(d) && Storage::F32.finite(
                bits as int,
            ),
    ensures
        tc_sym_agrees(
            ctx.geo(),
            &ctx.l,
            ctx.place(),
            ctx.members()[t],
            sf2,
            post.threads[t],
            post.ideal_regs[t],
        ),
{
    reveal(tc_sym_agrees);
    assert forall|i: int| 0 <= i < sf2.rd.len() implies match eval_tc_u64(
        ctx.geo(),
        &ctx.l,
        ctx.place(),
        ctx.members()[t],
        #[trigger] sf2.rd[i],
    ) {
        Some(v) => post.threads[t].rd[i] == Some(v) && 0 <= v <= u64::MAX as int,
        None => true,
    } by {
        let _ = sf.rd[i];
    }
    assert forall|i: int| 0 <= i < sf2.p.len() implies match #[trigger] sf2.p[i] {
        TcSymPred::IsLeader => post.threads[t].p[i] == Some(ctx.members()[t].coords.tid_x == 0),
        TcSymPred::Unknown => true,
    } by {
        let _ = sf.p[i];
    }
    assert forall|i: int| 0 <= i < sf2.f.len() implies match #[trigger] sf2.f[i] {
        TcSymF32::ConstBits { bits } => post.threads[t].f[i] == Some(bits as int)
            && Storage::F32.finite(bits as int) && !post.ideal_regs[t].dom().contains(i as u32),
        TcSymF32::Unknown => true,
    } by {
        let _ = sf.f[i];
    }
}

/// Extract intermediate symbolic snapshot at `pc` inside `tc_sym_run_spec(start..end)`.
pub proof fn lemma_tc_sym_run_prefix(
    geo: TcGeo,
    lines: Seq<FlatPtxLine>,
    start: int,
    pc: int,
    end: int,
    sf0: TcSymView,
) -> (sf_pc: TcSymView)
    requires
        0 <= start <= pc <= end <= lines.len(),
        tc_sym_run_spec(geo, lines, start, end, sf0) is Some,
    ensures
        tc_sym_run_spec(geo, lines, start, pc, sf0) == Some(sf_pc),
        tc_sym_run_spec(geo, lines, pc, end, sf_pc) == tc_sym_run_spec(geo, lines, start, end, sf0),
    decreases pc - start,
{
    if pc == start {
        sf0
    } else {
        let inst = lines[start]->Inst_inst;
        let sf1 = tc_sym_step_spec(geo, sf0, inst)->Some_0;
        lemma_tc_sym_run_prefix(geo, lines, start + 1, pc, end, sf1)
    }
}

} // verus!
