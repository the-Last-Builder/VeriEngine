//! The three fetched instructions for a one-dimensional grid index. The immediate
//! is a program operand, not a property of the launch.
use super::*;

verus! {

pub ghost struct GridIndexRegs {
    pub cta: Reg32,
    pub tid: Reg32,
    pub index: Reg32,
}

pub open spec fn grid_index_lines(r: GridIndexRegs, stride: u32) -> Seq<FlatPtxLine> {
    seq![
        FlatPtxLine::Inst {
            inst: KernelInst::ReadSpecial { dst_r: r.cta, reg: SpecialReg::CtaIdX },
        },
        FlatPtxLine::Inst { inst: KernelInst::ReadSpecial { dst_r: r.tid, reg: SpecialReg::TidX } },
        FlatPtxLine::Inst {
            inst: KernelInst::MadLoU32 {
                dst_r: r.index,
                a_r: r.cta,
                b_u32: U32Operand::Imm { val: stride },
                c_r: r.tid,
            },
        },
    ]
}

/// The three destinations are distinct. Their prior contents need not be initialized.
pub open spec fn grid_index_at(
    lines: Seq<FlatPtxLine>,
    s: ThreadState,
    r: GridIndexRegs,
    stride: u32,
) -> bool {
    &&& r.cta.id < s.r.len() && r.tid.id < s.r.len() && r.index.id < s.r.len()
    &&& r.cta != r.tid && r.cta != r.index && r.tid != r.index
    &&& s.pc + 3 <= lines.len()
    &&& lines.subrange(s.pc as int, s.pc as int + 3) == grid_index_lines(r, stride)
}

/// Exact updates frame every other register, memory and the dynamic scalar ordinal.
pub open spec fn grid_index_transfer(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    s: ThreadState,
    r: GridIndexRegs,
    value: int,
) -> bool {
    let a = spec_trace_state_after(lines, ctx, s, 1);
    let b = spec_trace_state_after(lines, ctx, s, 2);
    let c = spec_trace_state_after(lines, ctx, s, 3);
    &&& spec_step(lines, ctx, s) == StepOutcome::Next(a)
    &&& spec_step(lines, ctx, a) == StepOutcome::Next(b)
    &&& spec_step(lines, ctx, b) == StepOutcome::Next(c)
    &&& a == spec_with_pc(spec_set_r(s, r.cta.id, ctx.coords.cta_x as int), s.pc + 1)
    &&& b == spec_with_pc(spec_set_r(a, r.tid.id, ctx.coords.tid_x as int), s.pc + 2)
    &&& c == spec_with_pc(spec_set_r(b, r.index.id, value), s.pc + 3)
    &&& spec_state_well_formed(a) && spec_state_well_formed(b) && spec_state_well_formed(c)
    &&& spec_current_r(c, r.cta) == Ok(ctx.coords.cta_x as int)
    &&& spec_current_r(c, r.tid) == Ok(ctx.coords.tid_x as int)
    &&& spec_current_r(c, r.index) == Ok(value)
    &&& forall|k: nat| #[trigger] spec_step_mem_event(lines, ctx, s, k) == None
    &&& forall|k: nat| #[trigger] spec_step_mem_event(lines, ctx, a, k) == None
    &&& forall|k: nat| #[trigger] spec_step_mem_event(lines, ctx, b, k) == None
    &&& forall|k: nat| #[trigger]
        spec_collect_trace_events_from(lines, ctx, s, k, 3) == Seq::empty()
}

} // verus!
