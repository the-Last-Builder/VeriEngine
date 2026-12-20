//! Symbolic register snapshots and per-thread invariants during the prologue.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::plan_prologue::*;
use super::plan_sym::*;
use super::plan_types::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

/// Symbolic snapshot entering a straight-line prologue segment `[seg_lo .. seg_hi]`.
#[verifier::opaque]
pub open spec fn tc_prologue_sf_at(ctx: TcCtaCtx, pc: nat) -> Option<TcSymView> {
    let pm = &ctx.pm;
    let lines = ctx.lines();
    let geo = ctx.geo();
    let regs = &ctx.plan.regs;
    let sf0 = TcSymView {
        r: Seq::new(ctx.p.reg_r_count as nat, |_: int| TcSymU32::Unknown),
        rd: Seq::new(ctx.p.reg_rd_count as nat, |_: int| TcSymU64::Unknown),
        p: Seq::new(ctx.p.reg_p_count as nat, |_: int| TcSymPred::Unknown),
        f: Seq::new(ctx.p.reg_f_count as nat, |_: int| TcSymF32::Unknown),
    };
    if pc <= pm.init_if_pc as nat {
        tc_sym_run_spec(geo, lines, 0, pc as int, sf0)
    } else {
        match tc_sym_run_spec(geo, lines, 0, pm.init_if_pc as int, sf0) {
            Some(sf1) => {
                let sf1k0 = tc_sym_retain_persist(geo, regs, sf1);
                let sf1k = TcSymView {
                    rd: sf1k0.rd.update(pm.desc_q.id as int, sf1.rd[pm.desc_q.id as int]),
                    ..sf1k0
                };
                if pc <= pm.bar0_pc as nat {
                    Some(sf1k)
                } else if pc <= pm.load_if_pc as nat {
                    tc_sym_run_spec(geo, lines, (pm.bar0_pc + 1) as int, pc as int, sf1k)
                } else {
                    match tc_sym_run_spec(
                        geo,
                        lines,
                        (pm.bar0_pc + 1) as int,
                        pm.load_if_pc as int,
                        sf1k,
                    ) {
                        Some(sf2) => {
                            let sf2k = tc_sym_retain_persist(geo, regs, sf2);
                            let sf2k_q = TcSymView {
                                rd: sf2k.rd.update(
                                    pm.desc_q.id as int,
                                    sf2.rd[pm.desc_q.id as int],
                                ),
                                ..sf2k
                            };
                            if pc < pm.q_wait_pc as nat {
                                Some(sf2k_q)
                            } else if pc < (pm.q_wait_pc + 3) as nat {
                                Some(sf2k)
                            } else if pc <= pm.loop_hdr_pc as nat {
                                tc_sym_run_spec(
                                    geo,
                                    lines,
                                    (pm.q_wait_pc + 3) as int,
                                    pc as int,
                                    sf2k,
                                )
                            } else {
                                None
                            }
                        },
                        None => None,
                    }
                }
            },
            None => None,
        }
    }
}

/// Prologue per-thread invariant (`pc < loop_hdr_pc`).
pub open spec fn tc_th_prologue_ok(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, t: int) -> bool {
    let th = st.threads[t];
    let gt = g.th[t];
    let pm = &ctx.pm;
    let geo = ctx.geo();
    let sf_opt = tc_prologue_sf_at(ctx, th.pc);
    &&& gt.iter == 0
    &&& sf_opt is Some
    &&& tc_sym_agrees(
        geo,
        &ctx.l,
        ctx.place(),
        ctx.members()[t],
        sf_opt->Some_0,
        th,
        st.ideal_regs[t],
    )
    &&& (th.pc < (pm.q_wait_pc + 2) as nat ==> !gt.q_waited)
    &&& (th.pc >= (pm.q_wait_pc + 3) as nat ==> gt.q_waited)
    &&& (th.pc == (pm.q_wait_pc + 2) as nat ==> spec_current_p(th, pm.top_p) == Ok(gt.q_waited))
    &&& (forall|si: nat|
        si < geo.stages ==> gt.slot_laps[si as int] == 0 && gt.empty_laps[si as int] == 0)
    &&& (t > 0 ==> !((pm.init_if_pc as nat) < th.pc && th.pc < (pm.bar0_pc - 1) as nat) && !((
    pm.load_if_pc as nat) < th.pc && th.pc < (pm.q_wait_pc - 1) as nat))
    &&& (t == 0 && th.pc == (pm.init_if_pc + 1) as nat ==> g.q_phase is Uninit)
    &&& (t == 0 && th.pc > (pm.init_if_pc + 1) as nat ==> !(g.q_phase is Uninit))
}

/// Opaque boundary for `tc_prologue_sf_at` on the barrier-init band `(init_if_pc ..= bar0_pc + 1]`.
pub proof fn lemma_prologue_sf_at_init(ctx: TcCtaCtx)
    requires
        0 < ctx.pm.init_if_pc < ctx.pm.bar0_pc < ctx.pm.load_if_pc,
        ctx.pm.bar0_pc + 1 <= ctx.lines().len(),
    ensures
        forall|pc: nat|
            (ctx.pm.init_if_pc as nat) < pc <= (ctx.pm.bar0_pc + 1) as nat
                && #[trigger] tc_prologue_sf_at(ctx, pc) is Some ==> tc_prologue_sf_at(
                ctx,
                ctx.pm.init_if_pc as nat,
            ) is Some,
        tc_prologue_sf_at(ctx, ctx.pm.init_if_pc as nat) is Some ==> ({
            let sf1 = tc_prologue_sf_at(ctx, ctx.pm.init_if_pc as nat)->Some_0;
            let sf1k0 = tc_sym_retain_persist(ctx.geo(), &ctx.plan.regs, sf1);
            let sf1k = TcSymView {
                rd: sf1k0.rd.update(ctx.pm.desc_q.id as int, sf1.rd[ctx.pm.desc_q.id as int]),
                ..sf1k0
            };
            forall|pc: nat|
                (ctx.pm.init_if_pc as nat) < pc <= (ctx.pm.bar0_pc + 1) as nat
                    ==> #[trigger] tc_prologue_sf_at(ctx, pc) == Some(sf1k)
        }),
{
    reveal(tc_prologue_sf_at);
    if tc_prologue_sf_at(ctx, ctx.pm.init_if_pc as nat) is Some {
        assert forall|pc: nat|
            (ctx.pm.init_if_pc as nat) < pc <= (ctx.pm.bar0_pc
                + 1) as nat implies #[trigger] tc_prologue_sf_at(ctx, pc) == tc_prologue_sf_at(
            ctx,
            ctx.pm.bar0_pc as nat,
        ) by {
            if pc == (ctx.pm.bar0_pc + 1) as nat {
                let sf1 = tc_prologue_sf_at(ctx, ctx.pm.init_if_pc as nat)->Some_0;
                let sf1k0 = tc_sym_retain_persist(ctx.geo(), &ctx.plan.regs, sf1);
                let sf1k = TcSymView {
                    rd: sf1k0.rd.update(ctx.pm.desc_q.id as int, sf1.rd[ctx.pm.desc_q.id as int]),
                    ..sf1k0
                };
                assert(tc_sym_run_spec(
                    ctx.geo(),
                    ctx.lines(),
                    (ctx.pm.bar0_pc + 1) as int,
                    (ctx.pm.bar0_pc + 1) as int,
                    sf1k,
                ) == Some(sf1k));
            }
        }
    }
}

/// Opaque boundary for `tc_prologue_sf_at` on the load/wait band `(load_if_pc ..= q_wait_pc + 3]`.
pub proof fn lemma_prologue_sf_at_load(ctx: TcCtaCtx)
    requires
        0 < ctx.pm.init_if_pc < ctx.pm.bar0_pc < ctx.pm.load_if_pc < ctx.pm.q_wait_pc,
        ctx.pm.q_wait_pc + 3 <= ctx.pm.loop_hdr_pc < ctx.lines().len(),
    ensures
        forall|pc: nat|
            (ctx.pm.load_if_pc as nat) < pc <= (ctx.pm.q_wait_pc + 3) as nat
                && #[trigger] tc_prologue_sf_at(ctx, pc) is Some ==> tc_prologue_sf_at(
                ctx,
                ctx.pm.load_if_pc as nat,
            ) is Some,
        tc_prologue_sf_at(ctx, ctx.pm.load_if_pc as nat) is Some ==> ({
            let sf2 = tc_prologue_sf_at(ctx, ctx.pm.load_if_pc as nat)->Some_0;
            let sf2k = tc_sym_retain_persist(ctx.geo(), &ctx.plan.regs, sf2);
            let sf2k_q = TcSymView {
                rd: sf2k.rd.update(ctx.pm.desc_q.id as int, sf2.rd[ctx.pm.desc_q.id as int]),
                ..sf2k
            };
            &&& (forall|pc: nat|
                (ctx.pm.load_if_pc as nat) < pc < (ctx.pm.q_wait_pc as nat)
                    ==> #[trigger] tc_prologue_sf_at(ctx, pc) == Some(sf2k_q))
            &&& (forall|pc: nat|
                (ctx.pm.q_wait_pc as nat) <= pc <= (ctx.pm.q_wait_pc + 3) as nat
                    ==> #[trigger] tc_prologue_sf_at(ctx, pc) == Some(sf2k))
        }),
{
    reveal(tc_prologue_sf_at);
    if tc_prologue_sf_at(ctx, ctx.pm.load_if_pc as nat) is Some {
        let sf2 = tc_prologue_sf_at(ctx, ctx.pm.load_if_pc as nat)->Some_0;
        let sf2k = tc_sym_retain_persist(ctx.geo(), &ctx.plan.regs, sf2);
        assert(tc_sym_run_spec(
            ctx.geo(),
            ctx.lines(),
            (ctx.pm.q_wait_pc + 3) as int,
            (ctx.pm.q_wait_pc + 3) as int,
            sf2k,
        ) == Some(sf2k));
    }
}

/// Opaque boundary for `tc_prologue_sf_at` on the 3 straight-line symbolic prologue segments.
pub proof fn lemma_prologue_sf_at_seg(ctx: TcCtaCtx, pc: int) -> (res: (int, int, TcSymView))
    requires
        0 < ctx.pm.init_if_pc < ctx.pm.bar0_pc < ctx.pm.load_if_pc < ctx.pm.q_wait_pc,
        ctx.pm.q_wait_pc + 3 <= ctx.pm.loop_hdr_pc < ctx.lines().len(),
        (0 <= pc < ctx.pm.init_if_pc as int) || (ctx.pm.bar0_pc as int + 1 <= pc
            < ctx.pm.load_if_pc as int) || (ctx.pm.q_wait_pc as int + 3 <= pc
            < ctx.pm.loop_hdr_pc as int),
        tc_prologue_sf_at(ctx, pc as nat) is Some,
    ensures
        res.0 <= pc < res.1,
        (res.0 == 0 && res.1 == ctx.pm.init_if_pc as int) || (res.0 == ctx.pm.bar0_pc as int + 1
            && res.1 == ctx.pm.load_if_pc as int) || (res.0 == ctx.pm.q_wait_pc as int + 3 && res.1
            == ctx.pm.loop_hdr_pc as int),
        tc_prologue_sf_at(ctx, res.0 as nat) == Some(res.2),
        tc_prologue_sf_at(ctx, pc as nat) == tc_sym_run_spec(
            ctx.geo(),
            ctx.lines(),
            res.0,
            pc,
            res.2,
        ),
        tc_prologue_sf_at(ctx, (pc + 1) as nat) == tc_sym_run_spec(
            ctx.geo(),
            ctx.lines(),
            res.0,
            pc + 1,
            res.2,
        ),
{
    reveal(tc_prologue_sf_at);
    let pm = &ctx.pm;
    let (seg_lo, seg_hi) = if pc < pm.init_if_pc as int {
        (0int, pm.init_if_pc as int)
    } else if pc < pm.load_if_pc as int {
        (pm.bar0_pc as int + 1, pm.load_if_pc as int)
    } else {
        (pm.q_wait_pc as int + 3, pm.loop_hdr_pc as int)
    };
    let sf_base = tc_prologue_sf_at(ctx, seg_lo as nat)->Some_0;
    assert(tc_sym_run_spec(ctx.geo(), ctx.lines(), seg_lo, seg_lo, sf_base) == Some(sf_base));
    (seg_lo, seg_hi, sf_base)
}

} // verus!
