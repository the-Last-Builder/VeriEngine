//! One forward pass over the actual lowered lines. Keep only the current
//! register files and sparse write image. The proof quantifies freshly over
//! all initial images, parameter bases and scalar choice streams.
use super::guidance::Guide;
use super::{address, coverage, float::Float, image, memory, registers, Prepared};
use verikernel_model::counted_loop::*;
use verikernel_model::effects::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::launch::CoreLaunch;
use verikernel_model::operational::{prefix::*, *};
use verikernel_model::satisfaction::*;
use verimath_check::graph::domain::*;
use verimath_check::numerics::affine::Cell;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::OpSpec;
use vstd::prelude::*;

verus! {

/// A stopped replay has not established a counterexample.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stop {
    RegisterLimit,
    Control { pc: usize },
    Address { pc: usize },
    Unsupported { pc: usize },
    Memory { pc: usize },
    Float { pc: usize },
    MissingReturn,
}

struct State {
    addr: address::AddrBank,
    bank: Vec<Option<Float>>,
    writes: Vec<Cell>,
    values: Vec<Float>,
}

/// Registers are no longer needed after the terminating fetch.
pub struct Run {
    pub steps: usize,
    pub writes: Vec<Cell>,
    pub values: Vec<Float>,
}

impl Run {
    pub open spec fn returned(&self, s: &OpSpec, p: &KernelProgram, l: &CoreLaunch) -> bool {
        forall|inp: InputState, ctx: ThreadContext, mem: Map<int, int>| #[trigger]
            kernel_binding(s, l, &inp, ctx, mem) ==> {
                let n = self.steps as nat;
                let lines = kernel_lines(p);
                let init = spec_initial_state_for_program(p, mem);
                let end = spec_trace_state_after(lines, ctx, init, n);
                let events = spec_collect_trace_events(lines, ctx, init, n);
                let v = ideal_after(lines, ctx, init, n);
                &&& spec_trace_ends(lines, ctx, init, n, StepOutcome::Terminated(end))
                &&& spec_trace_outcome(lines, ctx, init, n) == StepOutcome::Terminated(end)
                &&& spec_trace_events(lines, ctx, init, n, events)
                &&& v is Some
                &&& coverage::tracking(s, &inp, ctx, events, self.writes@)
                &&& image::represented(s, &inp, ctx, end, v->Some_0, self.writes@, self.values@)
            }
    }
}

impl State {
    spec fn represents(
        &self,
        s: &OpSpec,
        inp: &InputState,
        ctx: ThreadContext,
        pre: ThreadState,
        v: IdealValues,
        events: Seq<MemoryEvent>,
    ) -> bool {
        &&& address::represented(s, &self.addr, ctx, pre)
        &&& registers::represented(self.bank@, inp, pre, v)
        &&& image::represented(s, inp, ctx, pre, v, self.writes@, self.values@)
        &&& coverage::tracking(s, inp, ctx, events, self.writes@)
    }

    spec fn prefix(&self, s: &OpSpec, p: &KernelProgram, l: &CoreLaunch, n: nat) -> bool {
        forall|inp: InputState, ctx: ThreadContext, mem: Map<int, int>| #[trigger]
            kernel_binding(s, l, &inp, ctx, mem) ==> {
                let lines = kernel_lines(p);
                let init = spec_initial_state_for_program(p, mem);
                let pre = spec_trace_state_after(lines, ctx, init, n);
                let v = ideal_after(lines, ctx, init, n);
                &&& next_prefix(lines, ctx, init, n, pre)
                &&& pre.pc == n
                &&& v is Some
                &&& self.represents(
                    s,
                    &inp,
                    ctx,
                    pre,
                    v->Some_0,
                    spec_collect_trace_events(lines, ctx, init, n),
                )
            }
    }

    spec fn transfer(&self, s: &OpSpec, t: &State, inst: KernelInst) -> bool {
        ||| (address::transfer(s, &self.addr, &t.addr, inst) && self.bank@ == t.bank@
            && self.writes@ == t.writes@ && self.values@ == t.values@)
        ||| (registers::transfer(self.bank@, t.bank@, inst) && self.addr == t.addr && self.writes@
            == t.writes@ && self.values@ == t.values@)
        ||| (memory::transfer(
            s,
            &self.addr,
            self.bank@,
            self.writes@,
            self.values@,
            t.bank@,
            t.writes@,
            t.values@,
            inst,
        ) && self.addr == t.addr)
    }

    fn advance(&mut self, s: &OpSpec, inst: &KernelInst, pc: usize) -> (out: Result<(), Stop>)
        ensures
            out is Ok ==> old(self).transfer(s, final(self), *inst),
    {
        match inst {
            KernelInst::LdGlobalF32 { .. } | KernelInst::StGlobalF32 { .. } => {
                if !memory::step(
                    s,
                    &self.addr,
                    &mut self.bank,
                    &mut self.writes,
                    &mut self.values,
                    inst,
                ) {
                    return Err(Stop::Memory { pc });
                }
            },
            KernelInst::MovF32 { .. } | KernelInst::FmaRnF32 { .. } => {
                if !registers::step(&mut self.bank, inst) {
                    return Err(Stop::Float { pc });
                }
            },
            _ => {
                match address::step(s, &mut self.addr, inst) {
                    Ok(()) => {},
                    Err(address::Issue::Unresolved) => return Err(Stop::Address { pc }),
                    Err(address::Issue::Unsupported) => return Err(Stop::Unsupported { pc }),
                }
            },
        }
        Ok(())
    }
}

proof fn lemma_step(
    s: &OpSpec,
    l: &CoreLaunch,
    a: &State,
    b: &State,
    inst: KernelInst,
    inp: &InputState,
    ctx: ThreadContext,
    mem: Map<int, int>,
    pre: ThreadState,
    v: IdealValues,
    events: Seq<MemoryEvent>,
    lines: Seq<FlatPtxLine>,
    n: nat,
)
    requires
        static_f32(s),
        kernel_binding(s, l, inp, ctx, mem),
        a.represents(s, inp, ctx, pre, v, events),
        a.transfer(s, b, inst),
        pre.pc < lines.len(),
        lines[pre.pc as int] == (FlatPtxLine::Inst { inst }),
    ensures
        spec_step(lines, ctx, pre) is Next,
        ideal_step(lines, ctx, pre, v) is Some,
        ({
            let post = spec_step(lines, ctx, pre)->Next_0;
            let u = ideal_step(lines, ctx, pre, v)->Some_0;
            let trace = match spec_step_mem_event(lines, ctx, pre, n) {
                None => events,
                Some(e) => events.push(e),
            };
            &&& post.pc == pre.pc + 1
            &&& b.represents(s, inp, ctx, post, u, trace)
        }),
{
    hide(spec_step);
    hide(ideal_step);
    hide(spec_step_mem_event);
    hide(f32_binding);
    hide(coverage::tracking);
    hide(image::represented);
    hide(registers::represented);
    let post = spec_step(lines, ctx, pre)->Next_0;
    let u = ideal_step(lines, ctx, pre, v)->Some_0;
    if memory::transfer(
        s,
        &a.addr,
        a.bank@,
        a.writes@,
        a.values@,
        b.bank@,
        b.writes@,
        b.values@,
        inst,
    ) && a.addr == b.addr {
        memory::lemma_next(
            s,
            &a.addr,
            a.bank@,
            a.writes@,
            a.values@,
            b.bank@,
            b.writes@,
            b.values@,
            inst,
            inp,
            l.params@,
            ctx,
            mem,
            pre,
            v,
            lines,
            n,
            events,
        );
    } else {
        if registers::transfer(a.bank@, b.bank@, inst) && a.addr == b.addr && a.writes@ == b.writes@
            && a.values@ == b.values@ {
            registers::lemma_next(a.bank@, b.bank@, inst, inp, ctx, pre, v, lines, n);
            address::lemma_frame(s, &a.addr, ctx, pre, post);
        } else {
            address::lemma_next(
                s,
                &a.addr,
                &b.addr,
                inst,
                inp,
                l.params@,
                ctx,
                mem,
                pre,
                v,
                lines,
                n,
            );
            registers::lemma_frame(a.bank@, inp, pre, v, post, u);
        }
        image::lemma_frame(s, inp, ctx, pre, v, post, u, a.writes@, a.values@);
    }
}

proof fn lemma_initial(s: &OpSpec, p: &KernelProgram, l: &CoreLaunch, a: &State)
    requires
        static_f32(s),
        address::blank(&a.addr, p.reg_r_count, p.reg_rd_count),
        a.bank@ == registers::uninitialized(p.reg_f_count),
        a.writes@ == Seq::<Cell>::empty(),
        a.values@ == Seq::<Float>::empty(),
    ensures
        a.prefix(s, p, l, 0),
{
    hide(f32_binding);
    hide(spec_step);
    hide(coverage::tracking);
    hide(image::represented);
    hide(registers::represented);
    assert forall|inp: InputState, ctx: ThreadContext, mem: Map<int, int>| #[trigger]
        kernel_binding(s, l, &inp, ctx, mem) implies {
        let lines = kernel_lines(p);
        let init = spec_initial_state_for_program(p, mem);
        &&& next_prefix(lines, ctx, init, 0, init)
        &&& init.pc == 0
        &&& a.represents(s, &inp, ctx, init, empty_ideal(), Seq::empty())
    } by {
        let init = spec_initial_state_for_program(p, mem);
        address::lemma_empty(s, &a.addr, ctx, init, p.reg_r_count, p.reg_rd_count);
        registers::lemma_empty(a.bank@, &inp, init, empty_ideal(), p.reg_f_count);
        image::lemma_empty(s, &inp, l.params@, ctx, mem, init);
        coverage::lemma_empty(s, &inp, ctx);
    }
}

proof fn lemma_advance(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    a: &State,
    b: &State,
    n: nat,
    inst: KernelInst,
)
    requires
        static_f32(s),
        a.prefix(s, p, l, n),
        a.transfer(s, b, inst),
        n < kernel_lines(p).len(),
        kernel_lines(p)[n as int] == (FlatPtxLine::Inst { inst }),
    ensures
        b.prefix(s, p, l, n + 1),
{
    hide(kernel_binding);
    hide(State::represents);
    hide(spec_step);
    hide(ideal_step);
    hide(spec_step_mem_event);
    hide(next_prefix);
    let lines = kernel_lines(p);
    assert forall|inp: InputState, ctx: ThreadContext, mem: Map<int, int>| #[trigger]
        kernel_binding(s, l, &inp, ctx, mem) implies {
        let init = spec_initial_state_for_program(p, mem);
        let post = spec_trace_state_after(lines, ctx, init, n + 1);
        let u = ideal_after(lines, ctx, init, n + 1);
        &&& next_prefix(lines, ctx, init, n + 1, post)
        &&& post.pc == n + 1
        &&& u is Some
        &&& b.represents(
            s,
            &inp,
            ctx,
            post,
            u->Some_0,
            spec_collect_trace_events(lines, ctx, init, n + 1),
        )
    } by {
        let init = spec_initial_state_for_program(p, mem);
        let pre = spec_trace_state_after(lines, ctx, init, n);
        let v = ideal_after(lines, ctx, init, n)->Some_0;
        let events = spec_collect_trace_events(lines, ctx, init, n);
        lemma_step(s, l, a, b, inst, &inp, ctx, mem, pre, v, events, lines, n);
        lemma_extend_prefix(lines, ctx, init, n, pre, spec_step(lines, ctx, pre)->Next_0);
        assert(ideal_after(lines, ctx, init, n + 1) == ideal_step(lines, ctx, pre, v));
    }
}

proof fn lemma_return(s: &OpSpec, p: &KernelProgram, l: &CoreLaunch, a: &State, n: nat, r: &Run)
    requires
        a.prefix(s, p, l, n),
        n < kernel_lines(p).len(),
        kernel_lines(p)[n as int] is Ret,
        r.steps == n,
        r.writes@ == a.writes@,
        r.values@ == a.values@,
    ensures
        r.returned(s, p, l),
{
    hide(kernel_binding);
    hide(spec_trace_events);
    hide(coverage::tracking);
    hide(image::represented);
    hide(next_prefix);
    let lines = kernel_lines(p);
    assert forall|inp: InputState, ctx: ThreadContext, mem: Map<int, int>| #[trigger]
        kernel_binding(s, l, &inp, ctx, mem) implies {
        let init = spec_initial_state_for_program(p, mem);
        let end = spec_trace_state_after(lines, ctx, init, n);
        let events = spec_collect_trace_events(lines, ctx, init, n);
        &&& spec_trace_ends(lines, ctx, init, n, StepOutcome::Terminated(end))
        &&& spec_trace_outcome(lines, ctx, init, n) == StepOutcome::Terminated(end)
        &&& spec_trace_events(lines, ctx, init, n, events)
    } by {
        let init = spec_initial_state_for_program(p, mem);
        let end = spec_trace_state_after(lines, ctx, init, n);
        assert(spec_step(lines, ctx, end) == StepOutcome::Terminated(end));
        lemma_terminate_prefix(lines, ctx, init, n, end);
    }
}

/// Follow the emitted line order, including Ret. No actual addresses, initial
/// register values or concrete floating-point outcomes are supplied by the caller.
pub(super) fn replay(guide: &mut Guide, k: &Prepared) -> (out: Result<Run, Stop>)
    requires
        old(guide).sound(&k.contract),
    ensures
        final(guide).sound(&k.contract),
        out is Ok && static_f32(&k.contract) && k.module.lines@ == kernel_lines(&k.program)
            ==> out->Ok_0.returned(&k.contract, &k.program, &k.launch),
{
    let p = &k.program;
    let s = &k.contract;
    let lines = &k.module.lines;
    if p.reg_r_count > 4096 || p.reg_rd_count > 4096 || p.reg_f_count > 4096 {
        return Err(Stop::RegisterLimit);
    }
    let mut a = State {
        addr: address::empty(p.reg_r_count, p.reg_rd_count),
        bank: registers::empty(p.reg_f_count),
        writes: coverage::empty(),
        values: Vec::new(),
    };
    proof {
        if static_f32(s) {
            lemma_initial(s, p, &k.launch, &a);
        }
    }
    let mut pc = 0usize;
    while pc < lines.len()
        invariant
            s == &k.contract,
            p == &k.program,
            lines == &k.module.lines,
            pc <= lines.len(),
            guide.sound(s),
            static_f32(s) && lines@ == kernel_lines(p) ==> a.prefix(s, p, &k.launch, pc as nat),
        decreases lines.len() - pc,
    {
        let ghost before = a;
        match &lines[pc] {
            FlatPtxLine::Inst { inst } => {
                if let Err(stop) = a.advance(s, inst, pc) {
                    return Err(stop);
                }
                proof {
                    if static_f32(s) && lines@ == kernel_lines(p) {
                        lemma_advance(s, p, &k.launch, &before, &a, pc as nat, *inst);
                    }
                }
                guide.observe(s, pc, &a.bank);
            },
            FlatPtxLine::Ret => {
                let r = Run { steps: pc, writes: a.writes, values: a.values };
                proof {
                    if static_f32(s) && lines@ == kernel_lines(p) {
                        lemma_return(s, p, &k.launch, &before, pc as nat, &r);
                    }
                }
                return Ok(r);
            },
            _ => return Err(Stop::Control { pc }),
        }
        pc += 1;
    }
    Err(Stop::MissingReturn)
}

} // verus!
