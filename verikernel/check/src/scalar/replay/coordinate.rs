//! One symbolic register file for a whole family of grid coordinates. Every
//! accepted instruction refines the ordinary scalar step for an arbitrary
//! thread, legal binding, initial memory and scalar stream.
use super::*;
use crate::scalar::{
    address::family as pointers, assembly, image::coordinate as cells_at,
    memory::coordinate as words,
};
use cells_at::Store;

verus! {

struct Family {
    addr: pointers::Bank,
    regs: Vec<Option<u32>>,
    stores: Vec<Store>,
}

impl Family {
    spec fn represents(
        &self,
        s: &OpSpec,
        inp: &InputState,
        ctx: ThreadContext,
        pre: ThreadState,
        v: IdealValues,
        events: Seq<MemoryEvent>,
        t: u32,
    ) -> bool {
        let w = cells_at::writes(self.stores@, t);
        let f = cells_at::values(self.stores@, t);
        &&& pointers::represented(s, &self.addr, ctx, pre)
        &&& registers::represented(cells_at::bank(self.regs@, t), formula::old_at(s, inp), pre, v)
        &&& image::represented(s, inp, ctx, pre, v, w, f)
        &&& coverage::tracking(s, inp, ctx, events, w)
    }

    spec fn prefix(&self, s: &OpSpec, p: &KernelProgram, l: &CoreLaunch, t: u32, pc: nat) -> bool {
        forall|inp: InputState, ctx: ThreadContext, mem: Map<int, int>| #[trigger]
            cells::binding(s, &inp, l.params@, ctx, mem) && ctx.target_arch == l.target_arch
                && ctx.coords == thread_coords(l, t as nat) ==> {
                let lines = kernel_lines(p);
                let init = spec_initial_state_for_program(p, mem);
                let pre = spec_trace_state_after(lines, ctx, init, pc);
                let v = ideal_after(lines, ctx, init, pc);
                &&& next_prefix(lines, ctx, init, pc, pre)
                &&& pre.pc == pc
                &&& v is Some
                &&& self.represents(
                    s,
                    &inp,
                    ctx,
                    pre,
                    v->Some_0,
                    spec_collect_trace_events(lines, ctx, init, pc),
                    t,
                )
            }
    }

    spec fn transfer(
        &self,
        s: &OpSpec,
        l: &CoreLaunch,
        next: &Family,
        inst: KernelInst,
        target: Option<u32>,
    ) -> bool {
        match inst {
            KernelInst::LdGlobalF32 { addr_rd, .. } | KernelInst::StGlobalF32 { addr_rd, .. } => {
                &&& next.addr == self.addr && target is Some
                &&& pointers::resolved(s, l, &self.addr, addr_rd, target->Some_0)
                &&& words::transfer(
                    s,
                    grid_threads(l) as u64,
                    self.regs@,
                    self.stores@,
                    next.regs@,
                    next.stores@,
                    inst,
                    target->Some_0,
                )
            },
            _ => self.regs@ == next.regs@ && self.stores@ == next.stores@ && pointers::transfer(
                s,
                l,
                &self.addr,
                &next.addr,
                inst,
            ),
        }
    }

    fn advance(&mut self, s: &OpSpec, l: &CoreLaunch, n: u64, inst: &KernelInst, pc: usize) -> (out:
        Result<Ghost<Option<u32>>, Stop>)
        requires
            static_vectors(s),
            grid_geometry(l),
            1 <= n <= 4294967296,
            n == grid_threads(l),
        ensures
            out is Ok ==> old(self).transfer(s, l, final(self), *inst, out->Ok_0@),
    {
        match inst {
            KernelInst::LdGlobalF32 { addr_rd, .. } | KernelInst::StGlobalF32 { addr_rd, .. } => {
                let Some(b) = pointers::buffer(s, l, &self.addr, *addr_rd) else {
                    return Err(Stop::Address { pc });
                };
                if !words::step(s, n, &mut self.regs, &mut self.stores, inst, b) {
                    return Err(Stop::Memory { pc });
                }
                Ok(Ghost(Some(b)))
            },
            _ => {
                if !pointers::step(s, l, &mut self.addr, inst) {
                    return Err(Stop::Unsupported { pc });
                }
                Ok(Ghost(None))
            },
        }
    }
}

proof fn lemma_initial(s: &OpSpec, p: &KernelProgram, l: &CoreLaunch, a: &Family, t: u32)
    requires
        static_vectors(s),
        pointers::blank(&a.addr, p.reg_r_count, p.reg_rd_count),
        a.regs@.len() == p.reg_f_count,
        forall|i: int| 0 <= i < a.regs@.len() ==> #[trigger] a.regs@[i] == None,
        a.stores@.len() == 0,
    ensures
        a.prefix(s, p, l, t, 0),
{
    hide(cells::binding);
    hide(spec_step);
    hide(coverage::tracking);
    hide(image::represented);
    hide(registers::represented);
    assert(cells_at::bank(a.regs@, t) =~= registers::uninitialized(p.reg_f_count));
    assert(cells_at::writes(a.stores@, t) =~= Seq::<Cell>::empty());
    assert(cells_at::values(a.stores@, t) =~= Seq::<Float>::empty());
    assert forall|inp: InputState, ctx: ThreadContext, mem: Map<int, int>| #[trigger]
        cells::binding(s, &inp, l.params@, ctx, mem) && ctx.target_arch == l.target_arch
            && ctx.coords == thread_coords(l, t as nat) implies {
        let lines = kernel_lines(p);
        let init = spec_initial_state_for_program(p, mem);
        &&& next_prefix(lines, ctx, init, 0, init)
        &&& init.pc == 0
        &&& a.represents(s, &inp, ctx, init, empty_ideal(), Seq::empty(), t)
    } by {
        let init = spec_initial_state_for_program(p, mem);
        pointers::lemma_empty(s, &a.addr, ctx, init, p.reg_r_count, p.reg_rd_count);
        registers::lemma_empty(
            cells_at::bank(a.regs@, t),
            formula::old_at(s, &inp),
            init,
            empty_ideal(),
            p.reg_f_count,
        );
        image::lemma_empty(s, &inp, l.params@, ctx, mem, init);
        coverage::lemma_empty(s, &inp, ctx);
    }
}

// Resolve the address on the physical machine before using the abstract
// register or store transfer. There is no trusted assignment of buffer IDs.
proof fn lemma_step(
    s: &OpSpec,
    l: &CoreLaunch,
    a: &Family,
    b: &Family,
    inst: KernelInst,
    target: Option<u32>,
    t: u32,
    inp: &InputState,
    ctx: ThreadContext,
    mem: Map<int, int>,
    pre: ThreadState,
    v: IdealValues,
    events: Seq<MemoryEvent>,
    lines: Seq<FlatPtxLine>,
    pc: nat,
)
    requires
        static_vectors(s),
        grid_geometry(l),
        t < grid_threads(l) <= 4294967296,
        ctx.coords == thread_coords(l, t as nat),
        cells::binding(s, inp, l.params@, ctx, mem),
        a.represents(s, inp, ctx, pre, v, events, t),
        a.transfer(s, l, b, inst, target),
        pre.pc < lines.len(),
        lines[pre.pc as int] == (FlatPtxLine::Inst { inst }),
    ensures
        spec_step(lines, ctx, pre) is Next,
        ideal_step(lines, ctx, pre, v) is Some,
        ({
            let post = spec_step(lines, ctx, pre)->Next_0;
            let u = ideal_step(lines, ctx, pre, v)->Some_0;
            let trace = match spec_step_mem_event(lines, ctx, pre, pc) {
                None => events,
                Some(e) => events.push(e),
            };
            &&& post.pc == pre.pc + 1
            &&& b.represents(s, inp, ctx, post, u, trace, t)
        }),
{
    hide(spec_step);
    hide(ideal_step);
    hide(spec_step_mem_event);
    hide(cells::binding);
    hide(coverage::tracking);
    hide(image::represented);
    hide(registers::represented);
    hide(memory::change);
    let post = spec_step(lines, ctx, pre)->Next_0;
    let u = ideal_step(lines, ctx, pre, v)->Some_0;
    let before = cells_at::bank(a.regs@, t);
    let w = cells_at::writes(a.stores@, t);
    let f = cells_at::values(a.stores@, t);
    match inst {
        KernelInst::LdGlobalF32 { addr_rd, .. } | KernelInst::StGlobalF32 { addr_rd, .. } => {
            let n = grid_threads(l) as u64;
            let buffer = target->Some_0;
            let cell = Cell { buffer, index: t };
            pointers::lemma_cell(s, l, &a.addr, ctx, pre, addr_rd, buffer, t as nat);
            assert(memory::at(s, ctx, pre, inst, cell));
            words::lemma_change(s, n, a.regs@, a.stores@, b.regs@, b.stores@, inst, buffer, t);
            memory::lemma_at(
                s,
                cell,
                before,
                w,
                f,
                cells_at::bank(b.regs@, t),
                cells_at::writes(b.stores@, t),
                cells_at::values(b.stores@, t),
                inst,
                inp,
                l.params@,
                ctx,
                mem,
                pre,
                v,
                lines,
                pc,
                events,
            );
            pointers::lemma_frame(s, &a.addr, ctx, pre, post);
        },
        _ => {
            pointers::lemma_next(
                s,
                l,
                &a.addr,
                &b.addr,
                inst,
                inp,
                ctx,
                mem,
                pre,
                v,
                lines,
                pc,
                t as nat,
            );
            registers::lemma_frame(before, formula::old_at(s, inp), pre, v, post, u);
            image::lemma_frame(s, inp, ctx, pre, v, post, u, w, f);
        },
    }
}

proof fn lemma_advance(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    a: &Family,
    b: &Family,
    pc: nat,
    inst: KernelInst,
    target: Option<u32>,
    t: u32,
)
    requires
        static_vectors(s),
        grid_geometry(l),
        t < grid_threads(l) <= 4294967296,
        a.prefix(s, p, l, t, pc),
        pc < kernel_lines(p).len(),
        kernel_lines(p)[pc as int] == (FlatPtxLine::Inst { inst }),
        a.transfer(s, l, b, inst, target),
    ensures
        b.prefix(s, p, l, t, pc + 1),
{
    hide(cells::binding);
    hide(Family::represents);
    hide(spec_step);
    hide(ideal_step);
    hide(spec_step_mem_event);
    hide(next_prefix);
    let lines = kernel_lines(p);
    assert forall|inp: InputState, ctx: ThreadContext, mem: Map<int, int>| #[trigger]
        cells::binding(s, &inp, l.params@, ctx, mem) && ctx.target_arch == l.target_arch
            && ctx.coords == thread_coords(l, t as nat) implies {
        let init = spec_initial_state_for_program(p, mem);
        let post = spec_trace_state_after(lines, ctx, init, pc + 1);
        let u = ideal_after(lines, ctx, init, pc + 1);
        &&& next_prefix(lines, ctx, init, pc + 1, post)
        &&& post.pc == pc + 1
        &&& u is Some
        &&& b.represents(
            s,
            &inp,
            ctx,
            post,
            u->Some_0,
            spec_collect_trace_events(lines, ctx, init, pc + 1),
            t,
        )
    } by {
        let init = spec_initial_state_for_program(p, mem);
        let pre = spec_trace_state_after(lines, ctx, init, pc);
        let v = ideal_after(lines, ctx, init, pc)->Some_0;
        let events = spec_collect_trace_events(lines, ctx, init, pc);
        lemma_step(s, l, a, b, inst, target, t, &inp, ctx, mem, pre, v, events, lines, pc);
        lemma_extend_prefix(lines, ctx, init, pc, pre, spec_step(lines, ctx, pre)->Next_0);
        assert(ideal_after(lines, ctx, init, pc + 1) == ideal_step(lines, ctx, pre, v));
    }
}

proof fn lemma_return(s: &OpSpec, p: &KernelProgram, l: &CoreLaunch, a: &Family, pc: nat, t: u32)
    requires
        a.prefix(s, p, l, t, pc),
        pc < kernel_lines(p).len(),
        kernel_lines(p)[pc as int] is Ret,
    ensures
        cells_at::thread(a.stores@, t, pc).returned(s, p, l, thread_coords(l, t as nat)),
{
    hide(cells::binding);
    hide(spec_trace_events);
    hide(coverage::tracking);
    hide(image::represented);
    hide(next_prefix);
    let lines = kernel_lines(p);
    assert forall|inp: InputState, ctx: ThreadContext, mem: Map<int, int>| #[trigger]
        cells::binding(s, &inp, l.params@, ctx, mem) && ctx.target_arch == l.target_arch
            && ctx.coords == thread_coords(l, t as nat) implies {
        let init = spec_initial_state_for_program(p, mem);
        let end = spec_trace_state_after(lines, ctx, init, pc);
        let events = spec_collect_trace_events(lines, ctx, init, pc);
        &&& spec_trace_ends(lines, ctx, init, pc, StepOutcome::Terminated(end))
        &&& spec_trace_outcome(lines, ctx, init, pc) == StepOutcome::Terminated(end)
        &&& spec_trace_events(lines, ctx, init, pc, events)
    } by {
        let init = spec_initial_state_for_program(p, mem);
        let end = spec_trace_state_after(lines, ctx, init, pc);
        assert(spec_step(lines, ctx, end) == StepOutcome::Terminated(end));
        lemma_terminate_prefix(lines, ctx, init, pc, end);
    }
}

/// Fetch each lowered line once. Quantification, not an execution of a
/// representative thread, accounts for the complete grid.
pub(in crate::scalar) fn run(k: &Prepared) -> (out: Result<(Vec<Store>, usize), Stop>)
    requires
        static_vectors(&k.contract),
        grid_geometry(&k.launch),
        k.threads == grid_threads(&k.launch),
        k.module.lines@ == kernel_lines(&k.program),
    ensures
        out is Ok ==> out->Ok_0.1 < k.fetch_limit,
        out is Ok ==> assembly::images_returned(
            &k.contract,
            &k.program,
            &k.launch,
            cells_at::runs(out->Ok_0.0@, k.threads, out->Ok_0.1 as nat),
        ),
{
    let s = &k.contract;
    let p = &k.program;
    let l = &k.launch;
    let n = k.threads;
    let lines = &k.module.lines;
    if n == 0 || n > 4294967296 {
        return Err(Stop::Unsupported { pc: 0 });
    }
    if p.reg_r_count > 4096 || p.reg_rd_count > 4096 || p.reg_f_count > 4096 {
        return Err(Stop::RegisterLimit);
    }
    let mut regs = Vec::with_capacity(p.reg_f_count as usize);
    while regs.len() < p.reg_f_count as usize
        invariant
            regs.len() <= p.reg_f_count,
            forall|i: int| 0 <= i < regs.len() ==> #[trigger] regs@[i] == None,
        decreases p.reg_f_count - regs.len(),
    {
        regs.push(None);
    }
    let mut a = Family {
        addr: pointers::empty(p.reg_r_count, p.reg_rd_count),
        regs,
        stores: Vec::new(),
    };
    proof {
        assert forall|t: u32| t < n implies #[trigger] a.prefix(s, p, l, t, 0) by {
            lemma_initial(s, p, l, &a, t);
        }
    }
    let mut pc = 0usize;
    while pc < lines.len()
        invariant
            s == &k.contract,
            p == &k.program,
            l == &k.launch,
            lines == &k.module.lines,
            lines@ == kernel_lines(p),
            1 <= n <= 4294967296,
            n == k.threads == grid_threads(l),
            grid_geometry(l),
            static_vectors(s),
            pc <= k.fetch_limit,
            forall|t: u32| t < n ==> #[trigger] a.prefix(s, p, l, t, pc as nat),
        decreases lines.len() - pc,
    {
        if pc == k.fetch_limit {
            return Err(Stop::Budget { pc, steps: pc });
        }
        match &lines[pc] {
            FlatPtxLine::Inst { inst } => {
                let ghost before = a;
                let target = match a.advance(s, l, n, inst, pc) {
                    Ok(b) => b,
                    Err(e) => return Err(e),
                };
                let ghost previous = pc as nat;
                pc += 1;
                proof {
                    assert forall|t: u32| t < n implies #[trigger] a.prefix(
                        s,
                        p,
                        l,
                        t,
                        pc as nat,
                    ) by {
                        lemma_advance(s, p, l, &before, &a, previous, *inst, target@, t);
                    }
                }
            },
            FlatPtxLine::Ret => {
                proof {
                    let runs = cells_at::runs(a.stores@, n, pc as nat);
                    assert forall|t: int| 0 <= t < runs.len() implies (#[trigger] runs[t]).returned(
                        s,
                        p,
                        l,
                        thread_coords(l, t as nat),
                    ) by {
                        assert(0 <= t <= u32::MAX);
                        lemma_return(s, p, l, &a, pc as nat, t as u32);
                    }
                }
                return Ok((a.stores, pc));
            },
            _ => return Err(Stop::Control { pc }),
        }
    }
    Err(Stop::MissingReturn)
}

} // verus!
