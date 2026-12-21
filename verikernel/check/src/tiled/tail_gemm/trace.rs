//! Operational trace fragments shared by the predicated kernels.
//! A skipped body consumes its label and contributes no memory events.
use super::grid::*;
use crate::model_proofs::operational::{core::*, prefix::*};
use verikernel_model::counted_loop::*;

verus! {

pub open spec fn at(ec: Context, z: Trace, line: FlatPtxLine) -> bool {
    &&& ec.trace_at(z)
    &&& z.st.pc < ec.lines.len()
    &&& ec.lines[z.st.pc as int] == line
}

pub open spec fn instr(ec: Context, z: Trace, inst: KernelInst) -> bool {
    at(ec, z, FlatPtxLine::Inst { inst })
}

pub open spec fn skip(z: Trace, n: nat) -> Trace {
    Trace { k: z.k + n, st: spec_with_pc(z.st, z.st.pc + n), ..z }
}

pub open spec fn moved(z: Trace, post: ThreadState) -> Trace {
    Trace { k: z.k + 1, st: spec_with_pc(post, z.st.pc + 1), ..z }
}

pub proof fn initial(ec: Context) -> (z: Trace)
    requires
        spec_state_well_formed(ec.init),
    ensures
        ec.trace_at(z),
        z == (Trace { k: 0, st: ec.init, iv: empty_ideal(), ev: seq![] }),
{
    reveal(next_prefix);
    reveal(online_trace_at);
    Trace { k: 0, st: ec.init, iv: empty_ideal(), ev: seq![] }
}

pub proof fn state(ec: Context, z: Trace)
    requires
        ec.trace_at(z),
    ensures
        spec_state_well_formed(z.st),
{
    reveal(online_trace_at);
}

pub proof fn step(ec: Context, z: Trace, u: Trace, event: Option<MemoryEvent>)
    requires
        ec.trace_at(z),
        u.k == z.k + 1,
        spec_step(ec.lines, ec.ctx, z.st) == StepOutcome::Next(u.st),
        spec_state_well_formed(u.st),
        spec_step_mem_event(ec.lines, ec.ctx, z.st, z.k) == event,
        u.ev == (if event is Some {
            z.ev.push(event->Some_0)
        } else {
            z.ev
        }),
        ideal_step(ec.lines, ec.ctx, z.st, z.iv) == Some(u.iv),
    ensures
        ec.trace_at(u),
{
    hide(next_prefix);
    hide(spec_step);
    hide(ideal_step);
    hide(spec_step_mem_event);
    reveal(online_trace_at);
    lemma_prefix_state(ec.lines, ec.ctx, ec.init, z.k, z.st);
    lemma_extend_prefix(ec.lines, ec.ctx, ec.init, z.k, z.st, u.st);
    assert(ideal_after(ec.lines, ec.ctx, ec.init, z.k + 1) == ideal_step(
        ec.lines,
        ec.ctx,
        z.st,
        z.iv,
    ));
}

pub proof fn silent(ec: Context, z: Trace, post: ThreadState) -> (u: Trace)
    requires
        ec.trace_at(z),
        spec_step(ec.lines, ec.ctx, z.st) == StepOutcome::Next(post),
        spec_state_well_formed(post),
        spec_step_mem_event(ec.lines, ec.ctx, z.st, z.k) == None,
        ideal_step(ec.lines, ec.ctx, z.st, z.iv) == Some(z.iv),
    ensures
        ec.trace_at(u),
        u == (Trace { k: z.k + 1, st: post, ..z }),
{
    hide(spec_step);
    hide(ideal_step);
    hide(spec_step_mem_event);
    let u = Trace { k: z.k + 1, st: post, ..z };
    step(ec, z, u, None);
    u
}

pub proof fn label(ec: Context, z: Trace) -> (u: Trace)
    requires
        ec.trace_at(z),
        z.st.pc < ec.lines.len(),
        ec.lines[z.st.pc as int] is Label,
    ensures
        ec.trace_at(u),
        u == skip(z, 1),
{
    state(ec, z);
    silent(ec, z, spec_with_pc(z.st, z.st.pc + 1))
}

pub proof fn target(ec: Context, id: u32, to: nat)
    requires
        spec_labels_unique(ec.lines),
        to < ec.lines.len(),
        ec.lines[to as int] == (FlatPtxLine::Label { id }),
    ensures
        spec_find_label(ec.lines, id) == Some(to),
{
    lemma_find_label_from_complete(ec.lines, id, 0, to);
    let found = spec_find_label(ec.lines, id)->Some_0;
    lemma_find_label_sound(ec.lines, id, found);
}

pub proof fn jump(ec: Context, z: Trace, id: u32, to: nat) -> (u: Trace)
    requires
        at(ec, z, FlatPtxLine::Branch { target_label: id }),
        spec_labels_unique(ec.lines),
        to < ec.lines.len(),
        ec.lines[to as int] == (FlatPtxLine::Label { id }),
    ensures
        ec.trace_at(u),
        u == (Trace { k: z.k + 1, st: spec_with_pc(z.st, to), ..z }),
{
    state(ec, z);
    target(ec, id, to);
    silent(ec, z, spec_with_pc(z.st, to))
}

pub proof fn guard(ec: Context, z: Trace, p: u32, id: u32, to: nat, cond: bool) -> (u: Trace)
    requires
        at(ec, z, FlatPtxLine::BranchIf { pred: Pred { id: p }, negated: true, target_label: id }),
        p < z.st.p.len(),
        z.st.p[p as int] == Some(cond),
        spec_labels_unique(ec.lines),
        to < ec.lines.len(),
        ec.lines[to as int] == (FlatPtxLine::Label { id }),
    ensures
        ec.trace_at(u),
        u == (Trace {
            k: z.k + 1,
            st: spec_with_pc(
                z.st,
                if cond {
                    z.st.pc + 1
                } else {
                    to
                },
            ),
            ..z
        }),
{
    state(ec, z);
    target(ec, id, to);
    silent(
        ec,
        z,
        spec_with_pc(
            z.st,
            if cond {
                z.st.pc + 1
            } else {
                to
            },
        ),
    )
}

} // verus!
