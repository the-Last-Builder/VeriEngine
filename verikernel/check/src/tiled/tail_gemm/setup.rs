//! Initialize the accumulator before the row branch. An inactive thread
//! reaches the second branch with zero and without touching global memory.
use super::arithmetic::*;
use super::floating::*;
use super::grid::*;
use super::index::*;
use super::op::*;
use super::operand::*;
use super::plan::*;
use super::prologue::*;
use super::round::*;
use super::trace::*;

verus! {

impl Lane {
    pub open spec fn output_regs(self, z: Trace) -> bool {
        &&& spec_state_reg_counts_match(z.st, &self.g.p)
        &&& z.st.p[0] == Some(self.active())
        &&& z.st.r[10] == Some(self.output_index())
        &&& z.st.rd[2] == Some(self.g.base_ptr(2))
    }

    pub open spec fn before_branch(self, z: Trace) -> bool {
        &&& self.ec().trace_at(z)
        &&& self.output_regs(z)
        &&& z.st.pc == 17
        &&& z.st.rd[0] == Some(self.g.base_ptr(0))
        &&& z.st.rd[1] == Some(self.g.base_ptr(1))
        &&& z.st.r[8] == Some(self.index(0)) && z.st.r[9] == Some(self.index(1))
        &&& z.st.mem == self.g.mem && z.ev.len() == 0
        &&& z.iv.words == Map::<int, Cut>::empty()
        &&& accumulator(z, 0, 0real)
    }

    /// The index register counts padded iterations. Only the first K
    /// iterations contribute a term or issue global loads.
    pub open spec fn running(self, z: Trace, i: int) -> bool {
        &&& self.ec().trace_at(z)
        &&& self.output_regs(z)
        &&& z.st.rd[3] == Some(self.base(0)) && z.st.rd[4] == Some(self.base(1))
        &&& z.st.r[11] == Some(i)
        &&& z.st.r[12] == Some(self.plan.end as int) && z.st.r[13] == Some(self.plan.k as int)
        &&& z.st.mem == self.g.mem && self.g.reads(z.ev)
        &&& z.iv.words == Map::<int, Cut>::empty()
    }

    pub open spec fn prefix_ok(self, z: Trace, i: int) -> bool {
        self.running(z, i) && accumulator(z, i, self.prefix_sum(i))
    }
}

pub proof fn prepare(l: Lane) -> (u: Trace)
    requires
        l.launched(),
        l.plan.k > 0,
    ensures
        l.before_branch(u),
{
    reveal(Plan::code);
    indices(l);
    limits();
    let g = l.g;
    let ec = l.ec();
    let n = l.plan.n;
    let z = prologue(l);
    let z = pointer(ec, z, Op::Pointer(0, 0), 0, g.base_ptr(0));
    let z = pointer(ec, z, Op::Pointer(1, 1), 1, g.base_ptr(1));
    let z = pointer(ec, z, Op::Pointer(2, 2), 2, g.base_ptr(2));
    let z = index(ec, z, Op::Stride(8, 7, l.plan.splits, 3), 8, l.index(0));
    let z = index(ec, z, Op::Stride(9, 6, l.plan.splits, 3), 9, l.index(1));
    let z = index(ec, z, Op::Mad(10, 3, 0, 7), 10, l.plane_row());
    let z = index(ec, z, Op::Stride(10, 10, n, 6), 10, l.output_index());
    constant(ec, z, 0, 0)
}

pub proof fn enter(l: Lane, z: Trace) -> (u: Trace)
    requires
        l.dot(),
        l.before_branch(z),
    ensures
        l.prefix_ok(u, 0),
        u.st.pc == 25,
{
    reveal(Plan::code);
    reveal(Plan::dots);
    let ec = l.ec();
    operand(l, 0, 0);
    operand(l, 1, 0);
    let stride = (2 * l.plan.k) as u32;
    let z = guard(ec, z, 0, 1, 42, true);
    let z = address(ec, z, 3, 0, 8, stride);
    let z = address(ec, z, 4, 1, 9, stride);
    let z = index(ec, z, Op::Imm(11, 0), 11, 0);
    let z = index(ec, z, Op::Imm(12, l.plan.end), 12, l.plan.end as int);
    let z = index(ec, z, Op::Imm(13, l.plan.k), 13, l.plan.k as int);
    assert(l.prefix_sum(0) == 0real);
    z
}

} // verus!
