//! One forward pass over the actual lowered lines. Keep only the current
//! register files and sparse write image. The proof quantifies freshly over
//! all initial images, parameter bases and scalar choice streams.
use super::guidance::Guide;
use super::{address, control, coverage, float::Float, image, memory, registers, Prepared};
use crate::model_proofs::geometry::core::*;
use crate::model_proofs::operational::prefix::*;
use verikernel_model::counted_loop::*;
use verikernel_model::effects::element::ownership as cells;
use verikernel_model::geometry::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::launch::{CoreLaunch, DimExpr};
use verikernel_model::operational::*;
use verikernel_model::satisfaction::*;
use verimath_check::graph::{domain::*, formula};
use verimath_check::numerics::affine::Cell;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::OpSpec;
use vstd::prelude::*;

pub(super) mod arrival;
pub(super) mod banks;
pub(super) mod base;
pub mod block;
pub(super) mod coordinate;
pub mod epochs;
pub mod fragments;
pub mod group;
pub(super) mod group_dot;
pub(super) mod group_inputs;
pub(super) mod group_issue;
pub(super) mod group_outputs;
pub(super) mod issue;
pub(super) mod issue_memory;
pub(super) mod issued;
pub(super) mod matrix;
pub(super) mod monitor;
pub(in crate::scalar) mod normalized;
pub(super) mod numerical;
pub(super) mod operand_rows;
pub(super) mod packet;
pub(super) mod packet_controls;
pub(super) mod packet_values;
pub(super) mod picks;
pub(super) mod retired;
pub mod retirement;
pub(super) mod service;
mod shuffle;
pub mod witness;
pub(super) mod writeback;

verus! {

pub(super) fn unit_coords() -> (c: ThreadCoords)
    ensures
        c == single_thread_coords(),
{
    ThreadCoords {
        tid_x: 0,
        tid_y: 0,
        tid_z: 0,
        lane_id: 0,
        cta_x: 0,
        cta_y: 0,
        cta_z: 0,
        ncta_x: 1,
        ncta_y: 1,
        ncta_z: 1,
    }
}

/// Lane numbers restart at each CTA, including after a partial warp.
pub(super) fn coordinates(l: &CoreLaunch, t: u64) -> (out: Option<ThreadCoords>)
    requires
        grid_geometry(l),
    ensures
        out is Some <==> t < grid_threads(l),
        out is Some ==> out == Some(thread_coords(l, t as nat)),
{
    let DimExpr::Const { val: count } = l.grid[0] else {
        return None;
    };
    let b = l.block[0] as u64;
    proof {
        lemma_grid_threads(l);
    }
    if t >= count * b {
        return None;
    }
    proof {
        lemma_thread_coords(l, t as nat);
    }
    let tid = t % b;
    Some(
        ThreadCoords {
            tid_x: tid as u32,
            lane_id: (tid % 32) as u32,
            cta_x: (t / b) as u32,
            ncta_x: count as u32,
            ..unit_coords()
        },
    )
}

/// A stopped replay has not established a counterexample.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stop {
    RegisterLimit,
    Control { pc: usize },
    /// The selected warp stopped somewhere other than the first warp of this sweep.
    /// `None` denotes a return, not a barrier PC.
    Barrier { pc: usize, expected: Option<usize> },
    Budget { pc: usize, steps: usize },
    RowLimit { pc: usize, used: u64, requested: u64 },
    Address { pc: usize },
    Unsupported { pc: usize },
    Memory { pc: usize },
    Ordering { pc: usize, reason: retirement::proxy::Error },
    Float { pc: usize },
    MissingReturn,
}

struct State {
    // Paired load/store operations write h, but never consume a previous
    // scratch value. The actual machine still checks the destination index.
    h_count: u32,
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

/// A return witness need not be materialized as a pair of Rust vectors.
pub ghost struct ThreadImage {
    pub steps: nat,
    pub writes: Seq<Cell>,
    pub values: Seq<Float>,
}

impl Run {
    pub open spec fn image(&self) -> ThreadImage {
        ThreadImage { steps: self.steps as nat, writes: self.writes@, values: self.values@ }
    }

    pub open spec fn returned(
        &self,
        s: &OpSpec,
        p: &KernelProgram,
        l: &CoreLaunch,
        coords: ThreadCoords,
    ) -> bool {
        self.image().returned(s, p, l, coords)
    }
}

impl ThreadImage {
    pub open spec fn returned(
        &self,
        s: &OpSpec,
        p: &KernelProgram,
        l: &CoreLaunch,
        coords: ThreadCoords,
    ) -> bool {
        forall|inp: InputState, ctx: ThreadContext, mem: Map<int, int>| #[trigger]
            cells::binding(s, &inp, l.params@, ctx, mem) && ctx.target_arch == l.target_arch
                && ctx.coords == coords ==> {
                let n = self.steps;
                let lines = kernel_lines(p);
                let init = spec_initial_state_for_program(p, mem);
                let end = spec_trace_state_after(lines, ctx, init, n);
                let events = spec_collect_trace_events(lines, ctx, init, n);
                let v = ideal_after(lines, ctx, init, n);
                &&& spec_trace_ends(lines, ctx, init, n, StepOutcome::Terminated(end))
                &&& spec_trace_outcome(lines, ctx, init, n) == StepOutcome::Terminated(end)
                &&& spec_trace_events(lines, ctx, init, n, events)
                &&& v is Some
                &&& coverage::tracking(s, &inp, ctx, events, self.writes)
                &&& image::represented(s, &inp, ctx, end, v->Some_0, self.writes, self.values)
            }
    }
}

impl State {
    fn new(s: &OpSpec, p: &KernelProgram, l: &CoreLaunch, coords: ThreadCoords) -> (out: Option<
        Self,
    >)
        ensures
            out is Some ==> address::blank(
                &out->Some_0.addr,
                p.reg_r_count,
                p.reg_rd_count,
                p.reg_p_count,
            ),
            out is Some && static_vectors(s) ==> out->Some_0.prefix(s, p, l, coords, 0, 0),
    {
        if p.reg_h_count > 4096 || p.reg_r_count > 4096 || p.reg_rd_count > 4096 || p.reg_f_count
            > 4096 || p.reg_p_count > 4096 {
            return None;
        }
        let a = State {
            h_count: p.reg_h_count,
            addr: address::empty(p.reg_r_count, p.reg_rd_count, p.reg_p_count),
            bank: registers::empty(p.reg_f_count),
            writes: coverage::empty(),
            values: Vec::new(),
        };
        proof {
            if static_vectors(s) {
                lemma_initial(s, p, l, coords, &a);
            }
        }
        Some(a)
    }

    spec fn represents(
        &self,
        s: &OpSpec,
        inp: &InputState,
        ctx: ThreadContext,
        pre: ThreadState,
        v: IdealValues,
        events: Seq<MemoryEvent>,
    ) -> bool {
        &&& self.h_count == pre.h.len()
        &&& address::represented(s, &self.addr, ctx, pre)
        &&& registers::represented(self.bank@, formula::old_at(s, inp), pre, v)
        &&& image::represented(s, inp, ctx, pre, v, self.writes@, self.values@)
        &&& coverage::tracking(s, inp, ctx, events, self.writes@)
    }

    spec fn prefix(
        &self,
        s: &OpSpec,
        p: &KernelProgram,
        l: &CoreLaunch,
        coords: ThreadCoords,
        n: nat,
        pc: nat,
    ) -> bool {
        forall|inp: InputState, ctx: ThreadContext, mem: Map<int, int>| #[trigger]
            cells::binding(s, &inp, l.params@, ctx, mem) && ctx.target_arch == l.target_arch
                && ctx.coords == coords ==> {
                let lines = kernel_lines(p);
                let init = spec_initial_state_for_program(p, mem);
                let pre = spec_trace_state_after(lines, ctx, init, n);
                let v = ideal_after(lines, ctx, init, n);
                &&& next_prefix(lines, ctx, init, n, pre)
                &&& pre.pc == pc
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

    spec fn transfer(&self, s: &OpSpec, t: &State, coords: ThreadCoords, inst: KernelInst) -> bool {
        &&& self.h_count == t.h_count
        &&& memory::scratch_fits(inst, self.h_count as nat)
        &&& {
            ||| (address::transfer(s, &self.addr, &t.addr, coords, inst) && self.bank@ == t.bank@
                && self.writes@ == t.writes@ && self.values@ == t.values@)
            ||| (registers::transfer(&self.addr, self.bank@, t.bank@, inst) && self.addr == t.addr
                && self.writes@ == t.writes@ && self.values@ == t.values@)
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
    }

    fn advance(&mut self, s: &OpSpec, coords: ThreadCoords, inst: &KernelInst, pc: usize) -> (out:
        Result<(), Stop>)
        ensures
            out is Ok ==> old(self).transfer(s, final(self), coords, *inst),
    {
        if let KernelInst::LdGlobalBf16ToF32 { tmp_h, .. }
        | KernelInst::StGlobalF32AsBf16 { tmp_h, .. } = inst {
            if tmp_h.id >= self.h_count {
                return Err(Stop::Memory { pc });
            }
        }
        match inst {
            KernelInst::LdGlobalF32 { .. }
            | KernelInst::StGlobalF32 { .. }
            | KernelInst::LdGlobalBf16ToF32 { .. }
            | KernelInst::StGlobalF32AsBf16 { .. } => {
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
            KernelInst::MovF32 { .. }
            | KernelInst::SelpF32 { .. }
            | KernelInst::AddRnF32 { .. }
            | KernelInst::SubRnF32 { .. }
            | KernelInst::MulRnF32 { .. }
            | KernelInst::MaxF32 { .. }
            | KernelInst::Ex2ApproxF32 { ftz: true, .. }
            | KernelInst::RcpApproxFtzF32 { .. }
            | KernelInst::FmaRnF32 { .. } => {
                if !registers::step(&self.addr, &mut self.bank, inst) {
                    return Err(Stop::Float { pc });
                }
            },
            _ => {
                match address::step(s, &mut self.addr, coords, inst) {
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
        static_vectors(s),
        cells::binding(s, inp, l.params@, ctx, mem),
        a.represents(s, inp, ctx, pre, v, events),
        a.transfer(s, b, ctx.coords, inst),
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
            &&& forall|p: verikernel_model::launch::placement::Placement| #[trigger]
                address::placed(s, l, p, &a.addr, ctx, pre) ==> address::placed(
                    s,
                    l,
                    p,
                    &b.addr,
                    ctx,
                    post,
                )
        }),
{
    hide(spec_step);
    hide(ideal_step);
    hide(spec_step_mem_event);
    hide(cells::binding);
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
        if registers::transfer(&a.addr, a.bank@, b.bank@, inst) && a.addr == b.addr && a.writes@
            == b.writes@ && a.values@ == b.values@ {
            registers::lemma_next(s, &a.addr, a.bank@, b.bank@, inst, inp, ctx, pre, v, lines, n);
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
            registers::lemma_frame(a.bank@, formula::old_at(s, inp), pre, v, post, u);
        }
        image::lemma_frame(s, inp, ctx, pre, v, post, u, a.writes@, a.values@);
    }
}

proof fn lemma_initial(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    coords: ThreadCoords,
    a: &State,
)
    requires
        static_vectors(s),
        a.h_count == p.reg_h_count,
        address::blank(&a.addr, p.reg_r_count, p.reg_rd_count, p.reg_p_count),
        a.bank@ == registers::uninitialized(p.reg_f_count),
        a.writes@ == Seq::<Cell>::empty(),
        a.values@ == Seq::<Float>::empty(),
    ensures
        a.prefix(s, p, l, coords, 0, 0),
{
    hide(cells::binding);
    hide(spec_step);
    hide(coverage::tracking);
    hide(image::represented);
    hide(registers::represented);
    assert forall|inp: InputState, ctx: ThreadContext, mem: Map<int, int>| #[trigger]
        cells::binding(s, &inp, l.params@, ctx, mem) && ctx.target_arch == l.target_arch
            && ctx.coords == coords implies {
        let lines = kernel_lines(p);
        let init = spec_initial_state_for_program(p, mem);
        &&& next_prefix(lines, ctx, init, 0, init)
        &&& init.pc == 0
        &&& a.represents(s, &inp, ctx, init, empty_ideal(), Seq::empty())
    } by {
        let init = spec_initial_state_for_program(p, mem);
        address::lemma_empty(s, &a.addr, ctx, init, p.reg_r_count, p.reg_rd_count, p.reg_p_count);
        registers::lemma_empty(
            a.bank@,
            formula::old_at(s, &inp),
            init,
            empty_ideal(),
            p.reg_f_count,
        );
        image::lemma_empty(s, &inp, l.params@, ctx, mem, init);
        coverage::lemma_empty(s, &inp, ctx);
    }
}

// Control steps preserve registers, values and events but advance the
// dynamic trace even when the PC moves backwards or lands on a label.
proof fn lemma_jump(
    s: &OpSpec,
    l: &CoreLaunch,
    a: &State,
    inp: &InputState,
    ctx: ThreadContext,
    pre: ThreadState,
    v: IdealValues,
    events: Seq<MemoryEvent>,
    lines: Seq<FlatPtxLine>,
    n: nat,
    pc: usize,
    dest: usize,
    bit: Option<bool>,
)
    requires
        a.represents(s, inp, ctx, pre, v, events),
        pre.pc == pc,
        control::transfer(lines, pc, bit, dest),
        lines[pc as int] matches FlatPtxLine::BranchIf { pred, .. } ==> bit
            == address::predicate_value(&a.addr, pred),
    ensures
        spec_step(lines, ctx, pre) == StepOutcome::Next(spec_with_pc(pre, dest as nat)),
        ideal_step(lines, ctx, pre, v) == Some(v),
        spec_step_mem_event(lines, ctx, pre, n) == None,
        a.represents(s, inp, ctx, spec_with_pc(pre, dest as nat), v, events),
{
    hide(spec_step);
    hide(spec_step_mem_event);
    hide(ideal_step);
    hide(coverage::tracking);
    hide(registers::represented);
    hide(image::represented);
    if let FlatPtxLine::BranchIf { pred, .. } = lines[pc as int] {
        address::lemma_predicate(s, &a.addr, ctx, pre, pred);
    }
    control::lemma_next(lines, pc, bit, dest, pre, ctx, v, n);
    let post = spec_with_pc(pre, dest as nat);
    address::lemma_frame(s, &a.addr, ctx, pre, post);
    registers::lemma_frame(a.bank@, formula::old_at(s, inp), pre, v, post, v);
    image::lemma_frame(s, inp, ctx, pre, v, post, v, a.writes@, a.values@);
}

proof fn lemma_advance(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    coords: ThreadCoords,
    a: &State,
    b: &State,
    n: nat,
    pc: usize,
    dest: usize,
    bit: Option<bool>,
)
    requires
        static_vectors(s),
        a.prefix(s, p, l, coords, n, pc as nat),
        pc < kernel_lines(p).len(),
        match kernel_lines(p)[pc as int] {
            FlatPtxLine::Inst { inst } => a.transfer(s, b, coords, inst) && dest == pc + 1,
            line => {
                &&& a == b
                &&& control::transfer(kernel_lines(p), pc, bit, dest)
                &&& line matches FlatPtxLine::BranchIf { pred, .. } ==> bit
                    == address::predicate_value(&a.addr, pred)
            },
        },
    ensures
        b.prefix(s, p, l, coords, n + 1, dest as nat),
{
    hide(cells::binding);
    hide(State::represents);
    hide(spec_step);
    hide(ideal_step);
    hide(spec_step_mem_event);
    hide(next_prefix);
    let lines = kernel_lines(p);
    assert forall|inp: InputState, ctx: ThreadContext, mem: Map<int, int>| #[trigger]
        cells::binding(s, &inp, l.params@, ctx, mem) && ctx.target_arch == l.target_arch
            && ctx.coords == coords implies {
        let init = spec_initial_state_for_program(p, mem);
        let post = spec_trace_state_after(lines, ctx, init, n + 1);
        let u = ideal_after(lines, ctx, init, n + 1);
        &&& next_prefix(lines, ctx, init, n + 1, post)
        &&& post.pc == dest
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
        if let FlatPtxLine::Inst { inst } = lines[pc as int] {
            lemma_step(s, l, a, b, inst, &inp, ctx, mem, pre, v, events, lines, n);
        } else {
            lemma_jump(s, l, a, &inp, ctx, pre, v, events, lines, n, pc, dest, bit);
        }
        lemma_extend_prefix(lines, ctx, init, n, pre, spec_step(lines, ctx, pre)->Next_0);
        assert(ideal_after(lines, ctx, init, n + 1) == ideal_step(lines, ctx, pre, v));
    }
}

proof fn lemma_return(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    coords: ThreadCoords,
    a: &State,
    n: nat,
    pc: nat,
    r: &Run,
)
    requires
        a.prefix(s, p, l, coords, n, pc),
        pc < kernel_lines(p).len(),
        kernel_lines(p)[pc as int] is Ret,
        r.steps == n,
        r.writes@ == a.writes@,
        r.values@ == a.values@,
    ensures
        r.returned(s, p, l, coords),
{
    hide(cells::binding);
    hide(spec_trace_events);
    hide(coverage::tracking);
    hide(image::represented);
    hide(next_prefix);
    let lines = kernel_lines(p);
    assert forall|inp: InputState, ctx: ThreadContext, mem: Map<int, int>| #[trigger]
        cells::binding(s, &inp, l.params@, ctx, mem) && ctx.target_arch == l.target_arch
            && ctx.coords == coords implies {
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

/// Count every actual transition, not source statements or distinct PCs.
/// Fuel bounds exploration; only fetching Ret proves a complete run.
pub(super) fn replay(guide: &mut Guide, k: &Prepared, coords: ThreadCoords, limit: usize) -> (out:
    Result<Run, Stop>)
    requires
        old(guide).sound(&k.contract),
        k.jumps.bound(k.module.lines@),
    ensures
        final(guide).sound(&k.contract),
        out is Ok ==> out->Ok_0.steps < limit,
        out is Ok && static_vectors(&k.contract) && k.module.lines@ == kernel_lines(&k.program)
            ==> out->Ok_0.returned(&k.contract, &k.program, &k.launch, coords),
{
    let p = &k.program;
    let s = &k.contract;
    let lines = &k.module.lines;
    let Some(mut a) = State::new(s, p, &k.launch, coords) else {
        return Err(Stop::RegisterLimit);
    };
    let mut pc = 0usize;
    let mut steps = 0usize;
    while pc < lines.len()
        invariant
            s == &k.contract,
            p == &k.program,
            lines == &k.module.lines,
            k.jumps.bound(lines@),
            steps <= limit,
            guide.sound(s),
            static_vectors(s) && lines@ == kernel_lines(p) ==> a.prefix(
                s,
                p,
                &k.launch,
                coords,
                steps as nat,
                pc as nat,
            ),
        decreases limit - steps,
    {
        // A backward edge only schedules the next fetch. A proof of the
        // actual terminal step is required even if every output is present.
        if steps == limit {
            return Err(Stop::Budget { pc, steps });
        }
        let ghost before = a;
        let (dest, bit) = match &lines[pc] {
            FlatPtxLine::Inst { inst } => {
                if let Err(stop) = a.advance(s, coords, inst, pc) {
                    return Err(stop);
                }
                guide.observe(s, pc, &k.shifts, &a.bank);
                (pc + 1, None)
            },
            FlatPtxLine::Ret => {
                let r = Run { steps, writes: a.writes, values: a.values };
                proof {
                    if static_vectors(s) && lines@ == kernel_lines(p) {
                        lemma_return(s, p, &k.launch, coords, &before, steps as nat, pc as nat, &r);
                    }
                }
                return Ok(r);
            },
            line => {
                let bit = match line {
                    FlatPtxLine::BranchIf { pred, .. } => address::predicate(&a.addr, *pred),
                    _ => None,
                };
                let Some(dest) = control::next(&k.jumps, lines, pc, bit) else {
                    return Err(Stop::Control { pc });
                };
                if let FlatPtxLine::Label { .. } = line {
                    guide.observe(s, pc, &k.shifts, &a.bank);
                }
                (dest, bit)
            },
        };
        proof {
            if static_vectors(s) && lines@ == kernel_lines(p) {
                lemma_advance(s, p, &k.launch, coords, &before, &a, steps as nat, pc, dest, bit);
            }
        }
        pc = dest;
        steps += 1;
    }
    Err(Stop::MissingReturn)
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;
    use verikernel_model::launch::TargetArch;

    fn grid(ctas: u64, block: u32) -> CoreLaunch {
        CoreLaunch {
            entry_name: b"copy".to_vec(),
            target_arch: TargetArch::Sm90a,
            block: [block, 1, 1],
            grid: [
                DimExpr::Const { val: ctas },
                DimExpr::Const { val: 1 },
                DimExpr::Const { val: 1 },
            ],
            static_smem_bytes: 0,
            dynamic_smem_bytes: 0,
            max_smem_limit: 0,
            maxnreg: None,
            params: vec![],
            tensor_maps: vec![],
            shared_regions: vec![],
        }
    }

    #[test]
    fn partial_warps_restart_in_each_cta() {
        let l = grid(2, 33);
        for (t, cta, tid, lane) in [
            (31, 0, 31, 31),
            (32, 0, 32, 0),
            (33, 1, 0, 0),
            (65, 1, 32, 0),
        ] {
            let c = coordinates(&l, t).unwrap();
            assert_eq!((c.ncta_x, c.cta_x, c.tid_x, c.lane_id), (2, cta, tid, lane));
        }
        assert_eq!(coordinates(&l, 66), None);
    }

    #[test]
    fn full_grid_uses_wide_thread_ordinals() {
        let l = grid(2_147_483_647, 1024);
        let end = 2_147_483_647u64 * 1024;
        let last = coordinates(&l, end - 1).unwrap();
        assert_eq!(
            (last.ncta_x, last.cta_x, last.tid_x, last.lane_id),
            (2_147_483_647, 2_147_483_646, 1023, 31)
        );
        assert_eq!(coordinates(&l, end), None);
        assert_eq!(coordinates(&l, u64::MAX), None);
    }

    #[test]
    fn invalid_geometry_does_not_truncate_or_divide_by_zero() {
        for (count, block) in [
            (0, 1),
            (1, 0),
            (1, 1025),
            (2_147_483_648, 1),
            (4_294_967_297, 1),
            (u64::MAX, u32::MAX),
        ] {
            assert!(super::super::threads(&grid(count, block)).is_err());
        }
        let mut l = grid(1, 1);
        l.grid[0] = DimExpr::Dim { dim_id: 0 };
        assert!(super::super::threads(&l).is_err());
        let mut l = grid(1, 1);
        l.grid[2] = DimExpr::Const { val: 2 };
        assert!(super::super::threads(&l).is_err());
        let mut l = grid(1, 1);
        l.block[1] = 2;
        assert!(super::super::threads(&l).is_err());
    }
}
