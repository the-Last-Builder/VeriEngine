//! One symbolic register file for a whole family of grid coordinates.
//! Supports mixed F32/BF16 loads and stores, affine F32 arithmetic, constant
//! predicates/SFU, and O(1) inductive `WhileLtU32` counted accumulation loops.
use super::*;
use crate::scalar::float::symbolic::{SymCell, SymFloat};
use crate::scalar::guidance::Guide;
use crate::scalar::{
    address::family as pointers, assembly, image::coordinate as cells_at,
    memory::coordinate as words,
};
use cells_at::SymStore;
use verikernel_model::launch::CmpOp;
use verikernel_model::machine::*;
use verimath_model::opspec::Storage;

mod loop_accum;

verus! {

pub(super) open spec fn preds_represented(preds: Seq<Option<bool>>, pre: ThreadState) -> bool {
    &&& preds.len() == pre.p.len()
    &&& forall|i: int|
        0 <= i < preds.len() ==> match #[trigger] preds[i] {
            None => true,
            Some(b) => pre.p[i] == Some(b),
        }
}

pub(super) struct Family {
    pub(super) addr: pointers::Bank,
    pub(super) regs: Vec<Option<SymFloat>>,
    pub(super) preds: Vec<Option<bool>>,
    pub(super) stores: Vec<SymStore>,
    pub(super) h_count: u32,
}

#[allow(dead_code)]
ghost enum StepKind {
    Memory(SymCell),
    Float,
    Pred { dst: Pred, val: bool },
    Addr,
}

fn eval_cmp_u32(op: CmpOp, a: u32, b: u32) -> (out: bool)
    ensures
        out == spec_cmp(op, a as int, b as int),
{
    match op {
        CmpOp::Eq => a == b,
        CmpOp::Ne => a != b,
        CmpOp::Lt => a < b,
        CmpOp::Le => a <= b,
        CmpOp::Gt => a > b,
        CmpOp::Ge => a >= b,
    }
}

impl Family {
    pub(super) open spec fn addr_r_len(&self) -> nat {
        pointers::r_len(&self.addr)
    }

    pub(super) open spec fn addr_rd_len(&self) -> nat {
        pointers::rd_len(&self.addr)
    }

    pub(super) open spec fn represents(
        &self,
        s: &OpSpec,
        inp: &InputState,
        ctx: ThreadContext,
        pre: ThreadState,
        v: IdealValues,
        events: Seq<MemoryEvent>,
        t: u32,
    ) -> bool {
        let w = cells_at::sym_writes(self.stores@, t);
        let f = cells_at::sym_values(self.stores@, t);
        &&& pointers::represented(s, &self.addr, ctx, pre)
        &&& registers::represented(
            cells_at::sym_bank(self.regs@, t),
            formula::old_at(s, inp),
            pre,
            v,
        )
        &&& preds_represented(self.preds@, pre)
        &&& pre.h.len() == self.h_count
        &&& image::represented(s, inp, ctx, pre, v, w, f)
        &&& coverage::tracking(s, inp, ctx, events, w)
    }

    pub(super) open spec fn prefix(
        &self,
        s: &OpSpec,
        p: &KernelProgram,
        l: &CoreLaunch,
        t: u32,
        pc: nat,
        steps: nat,
    ) -> bool {
        forall|inp: InputState, ctx: ThreadContext, mem: Map<int, int>| #[trigger]
            cells::binding(s, &inp, l.params@, ctx, mem) && ctx.target_arch == l.target_arch
                && ctx.coords == thread_coords(l, t as nat) ==> {
                let lines = kernel_lines(p);
                let init = spec_initial_state_for_program(p, mem);
                let pre = spec_trace_state_after(lines, ctx, init, steps);
                let v = ideal_after(lines, ctx, init, steps);
                &&& next_prefix(lines, ctx, init, steps, pre)
                &&& pre.pc == pc
                &&& v is Some
                &&& self.represents(
                    s,
                    &inp,
                    ctx,
                    pre,
                    v->Some_0,
                    spec_collect_trace_events(lines, ctx, init, steps),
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
        kind: StepKind,
    ) -> bool {
        &&& next.h_count == self.h_count
        &&& match kind {
            StepKind::Memory(cell) => {
                let d = match inst {
                    KernelInst::LdGlobalF32 { .. } | KernelInst::StGlobalF32 { .. } => Storage::F32,
                    KernelInst::LdGlobalBf16ToF32 { .. } | KernelInst::StGlobalF32AsBf16 { .. } => {
                        Storage::Bf16
                    },
                    _ => Storage::U8,
                };
                &&& (inst is LdGlobalF32 || inst is LdGlobalBf16ToF32 || inst is StGlobalF32
                    || inst is StGlobalF32AsBf16)
                &&& memory::scratch_fits(inst, self.h_count as nat)
                &&& next.addr == self.addr
                &&& next.preds@ == self.preds@
                &&& match memory::operand(inst) {
                    Some((addr_rd, sd)) => sd == d && pointers::resolved_sym(
                        s,
                        l,
                        &self.addr,
                        addr_rd,
                        d,
                        cell,
                    ),
                    None => false,
                }
                &&& words::sym_transfer(
                    s,
                    grid_threads(l) as u64,
                    self.regs@,
                    self.stores@,
                    next.regs@,
                    next.stores@,
                    inst,
                    cell,
                )
            },
            StepKind::Float => {
                &&& next.addr == self.addr
                &&& next.preds@ == self.preds@
                &&& next.stores@ == self.stores@
                &&& forall|t: u32| #[trigger]
                    registers::transfer_pred(
                        registers::pred_of(self.preds@, inst),
                        cells_at::sym_bank(self.regs@, t),
                        cells_at::sym_bank(next.regs@, t),
                        inst,
                    )
            },
            StepKind::Pred { dst, val } => {
                &&& next.addr == self.addr
                &&& next.regs@ == self.regs@
                &&& next.stores@ == self.stores@
                &&& dst.id < self.preds@.len()
                &&& next.preds@ == self.preds@.update(dst.id as int, Some(val))
                &&& match inst {
                    KernelInst::SetpU32 { dst_p, op, lhs_r, rhs_u32 } => {
                        &&& dst_p == dst
                        &&& exists|lv: u32, rv: u32|
                            pointers::resolved_const_u32(&self.addr, lhs_r, lv) && match rhs_u32 {
                                U32Operand::Imm { val: iv } => rv == iv,
                                U32Operand::Reg { reg } => pointers::resolved_const_u32(
                                    &self.addr,
                                    reg,
                                    rv,
                                ),
                            } && val == spec_cmp(op, lv as int, rv as int)
                    },
                    _ => false,
                }
            },
            StepKind::Addr => {
                &&& next.regs@ == self.regs@
                &&& next.preds@ == self.preds@
                &&& next.stores@ == self.stores@
                &&& pointers::transfer(s, l, &self.addr, &next.addr, inst)
            },
        }
    }

    fn advance(&mut self, s: &OpSpec, l: &CoreLaunch, n: u64, inst: &KernelInst, pc: usize) -> (out:
        Result<Ghost<StepKind>, Stop>)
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
                let Some(cell) = pointers::resolve_sym(
                    s,
                    l,
                    &self.addr,
                    *addr_rd,
                    Storage::F32,
                ) else {
                    return Err(Stop::Address { pc });
                };
                if !words::sym_step(s, n, &mut self.regs, &mut self.stores, inst, cell) {
                    return Err(Stop::Memory { pc });
                }
                Ok(Ghost(StepKind::Memory(cell)))
            },
            KernelInst::LdGlobalBf16ToF32 { addr_rd, tmp_h, .. }
            | KernelInst::StGlobalF32AsBf16 { addr_rd, tmp_h, .. } => {
                if tmp_h.id >= self.h_count {
                    return Err(Stop::Memory { pc });
                }
                let Some(cell) = pointers::resolve_sym(
                    s,
                    l,
                    &self.addr,
                    *addr_rd,
                    Storage::Bf16,
                ) else {
                    return Err(Stop::Address { pc });
                };
                if !words::sym_step(s, n, &mut self.regs, &mut self.stores, inst, cell) {
                    return Err(Stop::Memory { pc });
                }
                Ok(Ghost(StepKind::Memory(cell)))
            },
            KernelInst::MovF32 { .. }
            | KernelInst::SelpF32 { .. }
            | KernelInst::MaxF32 { .. }
            | KernelInst::Ex2ApproxF32 { ftz: true, .. }
            | KernelInst::RcpApproxFtzF32 { .. }
            | KernelInst::FmaRnF32 { .. }
            | KernelInst::AddRnF32 { .. }
            | KernelInst::SubRnF32 { .. }
            | KernelInst::MulRnF32 { .. } => {
                if !registers::sym_step(&self.preds, &mut self.regs, inst) {
                    return Err(Stop::Unsupported { pc });
                }
                Ok(Ghost(StepKind::Float))
            },
            KernelInst::SetpU32 { dst_p, op, lhs_r, rhs_u32 } => {
                if dst_p.id as usize >= self.preds.len() {
                    return Err(Stop::Unsupported { pc });
                }
                let Some(lv) = pointers::const_u32(&self.addr, *lhs_r) else {
                    return Err(Stop::Unsupported { pc });
                };
                let rv = match rhs_u32 {
                    U32Operand::Imm { val } => *val,
                    U32Operand::Reg { reg } => match pointers::const_u32(&self.addr, *reg) {
                        Some(v) => v,
                        None => return Err(Stop::Unsupported { pc }),
                    },
                };
                let val = eval_cmp_u32(*op, lv, rv);
                self.preds.set(dst_p.id as usize, Some(val));
                Ok(Ghost(StepKind::Pred { dst: *dst_p, val }))
            },
            _ => {
                if !pointers::step(s, l, &mut self.addr, inst) {
                    return Err(Stop::Unsupported { pc });
                }
                Ok(Ghost(StepKind::Addr))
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
        a.preds@.len() == p.reg_p_count,
        forall|i: int| 0 <= i < a.preds@.len() ==> #[trigger] a.preds@[i] == None,
        a.h_count == p.reg_h_count,
        a.stores@.len() == 0,
    ensures
        a.prefix(s, p, l, t, 0, 0),
{
    hide(cells::binding);
    hide(spec_step);
    hide(coverage::tracking);
    hide(image::represented);
    hide(registers::represented);
    assert(cells_at::sym_bank(a.regs@, t) =~= registers::uninitialized(p.reg_f_count));
    assert(cells_at::sym_writes(a.stores@, t) =~= Seq::<Cell>::empty());
    assert(cells_at::sym_values(a.stores@, t) =~= Seq::<Float>::empty());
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
            cells_at::sym_bank(a.regs@, t),
            formula::old_at(s, &inp),
            init,
            empty_ideal(),
            p.reg_f_count,
        );
        image::lemma_empty(s, &inp, l.params@, ctx, mem, init);
        coverage::lemma_empty(s, &inp, ctx);
    }
}

proof fn lemma_step(
    s: &OpSpec,
    l: &CoreLaunch,
    a: &Family,
    b: &Family,
    inst: KernelInst,
    kind: StepKind,
    t: u32,
    inp: &InputState,
    ctx: ThreadContext,
    mem: Map<int, int>,
    pre: ThreadState,
    v: IdealValues,
    events: Seq<MemoryEvent>,
    lines: Seq<FlatPtxLine>,
    step_idx: nat,
)
    requires
        static_vectors(s),
        grid_geometry(l),
        (t as nat) < grid_threads(l) <= 4294967296,
        ctx.coords == thread_coords(l, t as nat),
        cells::binding(s, inp, l.params@, ctx, mem),
        a.represents(s, inp, ctx, pre, v, events, t),
        a.transfer(s, l, b, inst, kind),
        pre.pc < lines.len(),
        lines[pre.pc as int] == (FlatPtxLine::Inst { inst }),
    ensures
        spec_step(lines, ctx, pre) is Next,
        ideal_step(lines, ctx, pre, v) is Some,
        ({
            let post = spec_step(lines, ctx, pre)->Next_0;
            let u = ideal_step(lines, ctx, pre, v)->Some_0;
            let trace = match spec_step_mem_event(lines, ctx, pre, step_idx) {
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
    let before = cells_at::sym_bank(a.regs@, t);
    let w = cells_at::sym_writes(a.stores@, t);
    let f = cells_at::sym_values(a.stores@, t);
    match kind {
        StepKind::Memory(cell) => {
            let n = grid_threads(l) as u64;
            let (addr_rd, d) = memory::operand(inst)->Some_0;
            pointers::lemma_sym_cell(s, l, &a.addr, ctx, pre, addr_rd, d, cell, t);
            assert(memory::at(s, ctx, pre, inst, cell.at(t)));
            words::lemma_sym_change(s, n, a.regs@, a.stores@, b.regs@, b.stores@, inst, cell, t);
            memory::lemma_at(
                s,
                cell.at(t),
                before,
                w,
                f,
                cells_at::sym_bank(b.regs@, t),
                cells_at::sym_writes(b.stores@, t),
                cells_at::sym_values(b.stores@, t),
                inst,
                inp,
                l.params@,
                ctx,
                mem,
                pre,
                v,
                lines,
                step_idx,
                events,
            );
            pointers::lemma_frame(s, &a.addr, ctx, pre, post);
        },
        StepKind::Float => {
            let pval = registers::pred_of(a.preds@, inst);
            assert(registers::transfer_pred(pval, before, cells_at::sym_bank(b.regs@, t), inst));
            if let KernelInst::SelpF32 { pred, .. } = inst {
                registers::lemma_selp_pred_some(pval, before, cells_at::sym_bank(b.regs@, t), inst);
                assert((pred.id as int) < a.preds@.len());
                assert(a.preds@[pred.id as int] == pval);
                assert(pre.p[pred.id as int] == pval);
            }
            registers::lemma_next_pred(
                s,
                pval,
                before,
                cells_at::sym_bank(b.regs@, t),
                inst,
                inp,
                ctx,
                pre,
                v,
                lines,
                step_idx,
            );
            pointers::lemma_frame(s, &a.addr, ctx, pre, post);
            image::lemma_frame(s, inp, ctx, pre, v, post, u, w, f);
        },
        StepKind::Pred { dst, val } => {
            reveal(spec_step);
            reveal(ideal_step);
            reveal(spec_step_mem_event);
            if let KernelInst::SetpU32 { op, lhs_r, rhs_u32, .. } = inst {
                let (lv, rv) = choose|lv: u32, rv: u32|
                    pointers::resolved_const_u32(&a.addr, lhs_r, lv) && match rhs_u32 {
                        U32Operand::Imm { val: iv } => rv == iv,
                        U32Operand::Reg { reg } => pointers::resolved_const_u32(&a.addr, reg, rv),
                    } && val == spec_cmp(op, lv as int, rv as int);
                pointers::lemma_const_u32(s, &a.addr, ctx, pre, lhs_r, lv);
                if let U32Operand::Reg { reg } = rhs_u32 {
                    pointers::lemma_const_u32(s, &a.addr, ctx, pre, reg, rv);
                }
                assert(spec_exec_inst(inst, ctx, pre) == Ok(spec_set_p(pre, dst.id, val)));
                pointers::lemma_frame(s, &a.addr, ctx, pre, post);
                registers::lemma_frame(before, formula::old_at(s, inp), pre, v, post, u);
                image::lemma_frame(s, inp, ctx, pre, v, post, u, w, f);
            }
        },
        StepKind::Addr => {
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
                step_idx,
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
    steps: nat,
    inst: KernelInst,
    kind: StepKind,
    t: u32,
)
    requires
        static_vectors(s),
        grid_geometry(l),
        (t as nat) < grid_threads(l) <= 4294967296,
        a.prefix(s, p, l, t, pc, steps),
        pc < kernel_lines(p).len(),
        kernel_lines(p)[pc as int] == (FlatPtxLine::Inst { inst }),
        a.transfer(s, l, b, inst, kind),
    ensures
        b.prefix(s, p, l, t, pc + 1, steps + 1),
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
        let post = spec_trace_state_after(lines, ctx, init, steps + 1);
        let u = ideal_after(lines, ctx, init, steps + 1);
        &&& next_prefix(lines, ctx, init, steps + 1, post)
        &&& post.pc == pc + 1
        &&& u is Some
        &&& b.represents(
            s,
            &inp,
            ctx,
            post,
            u->Some_0,
            spec_collect_trace_events(lines, ctx, init, steps + 1),
            t,
        )
    } by {
        let init = spec_initial_state_for_program(p, mem);
        let pre = spec_trace_state_after(lines, ctx, init, steps);
        let v = ideal_after(lines, ctx, init, steps)->Some_0;
        let events = spec_collect_trace_events(lines, ctx, init, steps);
        lemma_step(s, l, a, b, inst, kind, t, &inp, ctx, mem, pre, v, events, lines, steps);
        lemma_extend_prefix(lines, ctx, init, steps, pre, spec_step(lines, ctx, pre)->Next_0);
        assert(ideal_after(lines, ctx, init, steps + 1) == ideal_step(lines, ctx, pre, v));
    }
}

proof fn lemma_return(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    a: &Family,
    pc: nat,
    steps: nat,
    t: u32,
)
    requires
        a.prefix(s, p, l, t, pc, steps),
        pc < kernel_lines(p).len(),
        kernel_lines(p)[pc as int] is Ret,
    ensures
        cells_at::sym_thread(a.stores@, t, steps).returned(s, p, l, thread_coords(l, t as nat)),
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
        let end = spec_trace_state_after(lines, ctx, init, steps);
        let events = spec_collect_trace_events(lines, ctx, init, steps);
        &&& spec_trace_ends(lines, ctx, init, steps, StepOutcome::Terminated(end))
        &&& spec_trace_outcome(lines, ctx, init, steps) == StepOutcome::Terminated(end)
        &&& spec_trace_events(lines, ctx, init, steps, events)
    } by {
        let init = spec_initial_state_for_program(p, mem);
        let end = spec_trace_state_after(lines, ctx, init, steps);
        assert(spec_step(lines, ctx, end) == StepOutcome::Terminated(end));
        lemma_terminate_prefix(lines, ctx, init, steps, end);
    }
}

/// Fetch each lowered line or `WhileLtU32` loop once in O(1) wrt grid size and trip count.
pub(in crate::scalar) fn run(k: &Prepared, guide: &mut Guide) -> (out: Result<
    (Vec<SymStore>, Ghost<nat>),
    Stop,
>)
    requires
        static_vectors(&k.contract),
        grid_geometry(&k.launch),
        spec_labels_unique(kernel_lines(&k.program)),
        k.threads == grid_threads(&k.launch),
        k.module.lines@ == kernel_lines(&k.program),
        old(guide).sound(&k.contract),
    ensures
        final(guide).sound(&k.contract),
        out is Ok ==> assembly::images_returned(
            &k.contract,
            &k.program,
            &k.launch,
            cells_at::sym_runs(out->Ok_0.0@, k.threads, out->Ok_0.1@),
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
    if p.reg_r_count > 4096 || p.reg_rd_count > 4096 || p.reg_f_count > 4096 || p.reg_p_count
        > 4096 {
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
    let mut preds = Vec::with_capacity(p.reg_p_count as usize);
    while preds.len() < p.reg_p_count as usize
        invariant
            preds.len() <= p.reg_p_count,
            forall|i: int| 0 <= i < preds.len() ==> #[trigger] preds@[i] == None,
        decreases p.reg_p_count - preds.len(),
    {
        preds.push(None);
    }
    let mut a = Family {
        addr: pointers::empty(p.reg_r_count, p.reg_rd_count),
        regs,
        preds,
        stores: Vec::new(),
        h_count: p.reg_h_count,
    };
    proof {
        assert forall|t: u32| (t as nat) < n implies #[trigger] a.prefix(s, p, l, t, 0, 0) by {
            lemma_initial(s, p, l, &a, t);
        }
    }
    let mut pc = 0usize;
    let mut steps: Ghost<nat> = Ghost(0nat);
    while pc < lines.len()
        invariant
            s == &k.contract,
            p == &k.program,
            l == &k.launch,
            lines == &k.module.lines,
            lines@ == kernel_lines(p),
            spec_labels_unique(lines@),
            1 <= n <= 4294967296,
            n == k.threads == grid_threads(l),
            grid_geometry(l),
            static_vectors(s),
            guide.sound(s),
            forall|t: u32| (t as nat) < n ==> #[trigger] a.prefix(s, p, l, t, pc as nat, steps@),
        decreases lines.len() - pc,
    {
        match &lines[pc] {
            FlatPtxLine::Inst { inst } => {
                let ghost before = a;
                let kind = match a.advance(s, l, n, inst, pc) {
                    Ok(k) => k,
                    Err(e) => return Err(e),
                };
                let ghost prev_pc = pc as nat;
                let ghost prev_steps = steps@;
                pc += 1;
                steps = Ghost(prev_steps + 1);
                proof {
                    assert forall|t: u32| (t as nat) < n implies #[trigger] a.prefix(
                        s,
                        p,
                        l,
                        t,
                        pc as nat,
                        steps@,
                    ) by {
                        lemma_advance(s, p, l, &before, &a, prev_pc, prev_steps, *inst, kind@, t);
                    }
                }
            },
            FlatPtxLine::Label { .. } => {
                let ghost before = a;
                let Some((latch, info)) = loop_accum::try_step(
                    s,
                    l,
                    n,
                    lines,
                    pc,
                    &mut a,
                    guide,
                ) else {
                    return Err(Stop::Control { pc });
                };
                let ghost prev_pc = pc as nat;
                let ghost prev_steps = steps@;
                pc = latch + 3;
                steps = Ghost(prev_steps + info@.extra_steps());
                proof {
                    assert forall|t: u32| (t as nat) < n implies #[trigger] a.prefix(
                        s,
                        p,
                        l,
                        t,
                        pc as nat,
                        steps@,
                    ) by {
                        loop_accum::lemma_advance_loop(
                            s,
                            p,
                            l,
                            &before,
                            &a,
                            &info@,
                            prev_pc,
                            prev_steps,
                            t,
                        );
                    }
                }
            },
            FlatPtxLine::Ret => {
                proof {
                    let runs = cells_at::sym_runs(a.stores@, n, steps@);
                    assert forall|t: int| 0 <= t < runs.len() implies (#[trigger] runs[t]).returned(
                        s,
                        p,
                        l,
                        thread_coords(l, t as nat),
                    ) by {
                        assert(0 <= t <= u32::MAX);
                        lemma_return(s, p, l, &a, pc as nat, steps@, t as u32);
                    }
                }
                return Ok((a.stores, steps));
            },
            _ => return Err(Stop::Control { pc }),
        }
    }
    Err(Stop::MissingReturn)
}

} // verus!
