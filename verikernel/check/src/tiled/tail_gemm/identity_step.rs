//! Individual reference threads may reach the identity instructions at different
//! times. Program safety supplies a defined descriptor at every such step.
use super::simulation::*;
use verikernel_model::ideal::*;

verus! {

pub open spec fn increment(x: CtaState, t: int) -> CtaState {
    CtaState { threads: x.threads.update(t, advance(x.threads[t])), ..x }
}

proof fn neutral_instruction(r: Reg64, ctx: ThreadContext, x: ThreadState)
    requires
        spec_state_well_formed(x),
    ensures
        ({
            let i = identity(r)->Inst_inst;
            spec_exec_inst(i, ctx, x) is Ok ==> spec_exec_inst(i, ctx, x) == Ok(x)
        }),
{
    let k = r.id as int;
    if k < x.rd.len() && x.rd[k] is Some {
        let v = x.rd[k]->Some_0;
        assert(0 <= v < 18446744073709551616);
        assert(spec_wrap64(v) == v);
        assert(x.rd.update(k, Some(v)) =~= x.rd);
    }
}

proof fn no_marks(x: CtaState, t: int, r: Reg64)
    requires
        cta_state_shapes(x, 128),
        0 <= t < 128,
    ensures
        ({
            let i = identity(r)->Inst_inst;
            &&& mark_unfenced_f(x.wgmma_unfenced_f, t, i) == x.wgmma_unfenced_f
            &&& mark_unfenced_r(x.wgmma_unfenced_r, t, i) == x.wgmma_unfenced_r
        }),
{
    let i = identity(r)->Inst_inst;
    let f = x.wgmma_unfenced_f;
    let a = x.wgmma_unfenced_r;
    assert(t / 128 == 0);
    assert(f[0].union(all_u32_set().filter(|id: u32| inst_touches_f(i, id))) =~= f[0]);
    assert(a[0].union(all_u32_set().filter(|id: u32| inst_touches_r(i, id))) =~= a[0]);
    assert(mark_unfenced_f(f, t, i) =~= f);
    assert(mark_unfenced_r(a, t, i) =~= a);
}

#[verifier::rlimit(30)]
pub proof fn identity_step(b: Block, r: Ring, x: CtaState, y: CtaState, t: int)
    requires
        r.valid(),
        0 <= t < 128,
        r.extra(x.threads[t].pc),
        cta_state_shapes(x, 128),
        spec_state_well_formed(x.threads[t]),
        b.single(r, x, y, t),
    ensures
        !r.scheduled(),
        y == increment(x, t),
{
    let th = x.threads[t];
    assert(r.site(x.threads[t].pc));
    reveal(cta_step_single_thread);
    if r.scheduled() {
        assert(!(spec_step(r.lines, b.ctx[t], th) is Next));
        assert(false);
    }
    let reg = choose|k: Reg64| r.at(x.threads[t].pc) == #[trigger] identity(k);
    neutral_instruction(reg, b.ctx[t], th);
    no_marks(x, t, reg);
    let i = identity(reg)->Inst_inst;
    assert(spec_step(r.lines, b.ctx[t], th) == StepOutcome::Next(advance(th)));
    assert(spec_step_mem_event(r.lines, b.ctx[t], th, x.events[t].len()) is None);
    let v = IdealValues { regs: x.ideal_regs[t], words: x.global_ideal };
    assert(ideal_transfer(i, th, v) == Some(v));
    assert(x.ideal_regs.update(t, v.regs) =~= x.ideal_regs);
    assert(x.events.update(t, x.events[t]) =~= x.events);
}

pub proof fn can_advance(b: Block, r: Ring, x: CtaState, t: int)
    requires
        b.ctx.len() == 128,
        r.valid(),
        !r.scheduled(),
        b.safe(r, x),
        0 <= t < 128,
        r.extra(x.threads[t].pc),
    ensures
        b.step(r, x, increment(x, t)),
{
    assert(r.site(x.threads[t].pc));
    reveal(cta_state_safe);
    let y = choose|y: CtaState| #[trigger]
        cta_step_single_thread(&b.s, &b.l, &b.inp, b.place(), r.lines, b.ctx, x, y, t);
    identity_step(b, r, x, y, t);
    reveal(cta_step);
}

} // verus!
