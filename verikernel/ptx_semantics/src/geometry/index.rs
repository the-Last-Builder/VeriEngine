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

pub proof fn lemma_grid_index_steps(
    l: &CoreLaunch,
    base: ThreadContext,
    choices: spec_fn(nat, nat) -> int,
    t: nat,
    lines: Seq<FlatPtxLine>,
    s: ThreadState,
    r: GridIndexRegs,
    stride: u32,
)
    requires
        grid_geometry(l),
        t < grid_threads(l),
        spec_state_well_formed(s),
        grid_index_at(lines, s, r, stride),
    ensures
        ({
            let ctx = grid_context(l, base, t, choices);
            let value = spec_wrap32(
                ctx.coords.cta_x as int * stride as int + ctx.coords.tid_x as int,
            );
            let result = spec_current_r(spec_trace_state_after(lines, ctx, s, 3), r.index);
            &&& grid_index_transfer(lines, ctx, s, r, value)
            &&& result == Ok(value)
            &&& stride == l.block[0] ==> value == spec_wrap32(t as int)
            &&& stride == l.block[0] && grid_threads(l) <= 4_294_967_296 ==> result == Ok(t as int)
        }),
{
    let ctx = grid_context(l, base, t, choices);
    let code = grid_index_lines(r, stride);
    assert(lines[s.pc as int] == code[0]);
    assert(lines[s.pc as int + 1] == code[1]);
    assert(lines[s.pc as int + 2] == code[2]);
    lemma_step_result_well_formed(lines, ctx, s);
    let a = spec_next_state(lines, ctx, s);
    assert(a.pc == s.pc + 1);
    lemma_step_result_well_formed(lines, ctx, a);
    let b = spec_next_state(lines, ctx, a);
    assert(b.pc == s.pc + 2);
    assert(spec_current_r(b, r.cta) == Ok(ctx.coords.cta_x as int));
    assert(spec_current_r(b, r.tid) == Ok(ctx.coords.tid_x as int));
    lemma_step_result_well_formed(lines, ctx, b);
    reveal_with_fuel(spec_trace_state_after, 4);
    reveal_with_fuel(spec_collect_trace_events_from, 4);
    lemma_thread_coords(l, t);
}

/// If all threads reach this lowering, each in-range index has exactly one producer.
/// Pre-states (including PCs) may differ. No claim is made that a kernel reaches them.
pub proof fn lemma_grid_index_bijection(
    l: &CoreLaunch,
    base: ThreadContext,
    choices: spec_fn(nat, nat) -> int,
    lines: Seq<FlatPtxLine>,
    states: spec_fn(nat) -> ThreadState,
    r: GridIndexRegs,
    i: nat,
)
    requires
        grid_geometry(l),
        i < grid_threads(l) <= 4_294_967_296,
        forall|t: nat|
            t < grid_threads(l) ==> {
                let s = #[trigger] states(t);
                spec_state_well_formed(s) && grid_index_at(lines, s, r, l.block[0])
            },
    ensures
        ({
            let producer = thread_coords(l, i);
            let result = |t: nat|
                spec_current_r(
                    spec_trace_state_after(lines, grid_context(l, base, t, choices), states(t), 3),
                    r.index,
                );
            &&& grid_index_transfer(
                lines,
                grid_context(l, base, i, choices),
                states(i),
                r,
                i as int,
            )
            &&& result(i) == Ok(i as int)
            &&& forall|t: nat|
                t < grid_threads(l) ==> {
                    let c = thread_coords(l, t);
                    &&& #[trigger] result(t) == Ok(i as int) <==> t == i
                    &&& c.cta_x == producer.cta_x && c.tid_x == producer.tid_x <==> t == i
                }
        }),
{
    hide(spec_step);
    hide(grid_index_transfer);
    let producer = thread_coords(l, i);
    lemma_thread_coords(l, i);
    lemma_grid_index(l, producer.cta_x as nat, producer.tid_x as nat);
    lemma_grid_index_steps(l, base, choices, i, lines, states(i), r, l.block[0]);
    assert forall|t: nat| t < grid_threads(l) implies {
        let ctx = grid_context(l, base, t, choices);
        spec_current_r(spec_trace_state_after(lines, ctx, #[trigger] states(t), 3), r.index) == Ok(
            t as int,
        )
    } by {
        lemma_grid_index_steps(l, base, choices, t, lines, states(t), r, l.block[0]);
    }
}

/// Both controls start with uninitialized registers and fetch the same immediate.
proof fn stride_32_result(l: &CoreLaunch, base: ThreadContext, t: nat) -> (result: Result<
    int,
    StepFault,
>)
    requires
        grid_geometry(l),
        t < grid_threads(l),
    ensures
        ({
            let r = GridIndexRegs {
                cta: Reg32 { id: 0 },
                tid: Reg32 { id: 1 },
                index: Reg32 { id: 2 },
            };
            let s = spec_initial_state_for_counts(0, 0, 3, 0, 0, Map::empty());
            let ctx = grid_context(l, base, t, |_: nat, _: nat| 0int);
            let lines = grid_index_lines(r, 32) + seq![FlatPtxLine::Ret];
            let value = spec_wrap32(ctx.coords.cta_x as int * 32 + ctx.coords.tid_x as int);
            &&& grid_index_transfer(lines, ctx, s, r, value)
            &&& result == spec_current_r(spec_trace_state_after(lines, ctx, s, 3), r.index)
            &&& result == Ok(value)
        }),
{
    hide(grid_index_transfer);
    hide(spec_trace_state_after);
    let r = GridIndexRegs { cta: Reg32 { id: 0 }, tid: Reg32 { id: 1 }, index: Reg32 { id: 2 } };
    let s = spec_initial_state_for_counts(0, 0, 3, 0, 0, Map::empty());
    assert(spec_state_well_formed(s));
    let choices = |_: nat, _: nat| 0int;
    let lines = grid_index_lines(r, 32) + seq![FlatPtxLine::Ret];
    assert(lines.subrange(0, 3) =~= grid_index_lines(r, 32));
    lemma_grid_index_steps(l, base, choices, t, lines, s, r, 32);
    spec_current_r(spec_trace_state_after(lines, grid_context(l, base, t, choices), s, 3), r.index)
}

proof fn example_wrong_stride(l: &CoreLaunch, base: ThreadContext) {
    hide(grid_index_transfer);
    hide(spec_trace_state_after);
    let one = DimExpr::Const { val: 1 };
    let grid = CoreLaunch { grid: [DimExpr::Const { val: 2 }, one, one], block: [33, 1, 1], ..*l };
    assert(grid_geometry(&grid) && grid_threads(&grid) == 66);
    let tail = thread_coords(&grid, 32);
    let next = thread_coords(&grid, 33);
    assert(tail.cta_x == 0 && tail.tid_x == 32);
    assert(next.cta_x == 1 && next.tid_x == 0);
    let a = stride_32_result(&grid, base, 32);
    let b = stride_32_result(&grid, base, 33);
    assert(a == b && b == Ok(32int));
}

/// One more CTA than the exact 32-bit domain. The stride is now correct.
proof fn example_grid_index_wrap(l: &CoreLaunch, base: ThreadContext) {
    hide(grid_index_transfer);
    hide(spec_trace_state_after);
    let one = DimExpr::Const { val: 1 };
    let large = CoreLaunch {
        grid: [DimExpr::Const { val: 134_217_729 }, one, one],
        block: [32, 1, 1],
        ..*l
    };
    let wrap = 4_294_967_296nat;
    assert(grid_geometry(&large) && grid_threads(&large) == wrap + 32);
    let first = thread_coords(&large, 0);
    let last = thread_coords(&large, wrap);
    assert(first.cta_x == 0 && first.tid_x == 0);
    assert(last.cta_x == 134_217_728 && last.tid_x == 0);
    let a = stride_32_result(&large, base, 0);
    let b = stride_32_result(&large, base, wrap);
    assert(a == b && b == Ok(0int));
}

} // verus!
