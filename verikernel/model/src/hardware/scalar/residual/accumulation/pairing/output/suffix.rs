//! Follow the same selected words across the last three dynamic steps.
use super::*;

verus! {

pub ghost struct Tail {
    pub regs: norm::Registers,
    pub addr: Reg64,
}

impl Tail {
    /// Adjacency plus register identity rules out even an equal-valued
    /// substitute for either of the last row's two definitions.
    pub open spec fn follows(self, last: execution::Row) -> bool {
        &&& self.regs.mass == last.regs.dst_mass
        &&& self.regs.numerator == last.regs.dst_numerator
    }

    /// Check the address before either scalar choice is resolved. Only the
    /// numerator must survive the reciprocal; both sources may die at mul.
    pub open spec fn fetch(self, lines: Seq<FlatPtxLine>, s: ThreadState, address: int) -> bool {
        let regs = self.regs;
        &&& s.pc + 2 < lines.len()
        &&& lines[s.pc as int] == (FlatPtxLine::Inst { inst: regs.rcp() })
        &&& lines[s.pc as int + 1] == (FlatPtxLine::Inst { inst: regs.mul() })
        &&& lines[s.pc as int + 2] == (FlatPtxLine::Inst {
            inst: KernelInst::StGlobalF32 { addr_rd: self.addr, val_f: regs.quotient },
        })
        &&& regs.reciprocal.id != regs.numerator.id
        &&& regs.reciprocal.id < s.f.len() && regs.quotient.id < s.f.len()
        &&& spec_current_rd(s, self.addr) == Ok(address)
    }

    pub open spec fn word(self, r: Run, k: nat) -> int {
        r.before(k + 2).f[self.regs.quotient.id as int]->Some_0
    }

    pub open spec fn committed(self, r: Run, k: nat, p: Pair, address: int) -> bool {
        let s = r.before(k);
        let pre = r.before(k + 2);
        let post = r.before(k + 3);
        let q = self.word(r, k);
        &&& self.regs.committed(r.lines, r.ctx, s, p)
        &&& r.before(k + 1) == spec_next_state(r.lines, r.ctx, s)
        &&& pre == spec_next_state(r.lines, r.ctx, r.before(k + 1))
        &&& trace::path(r, k + 3)
        &&& spec_current_f(pre, self.regs.quotient) == Ok(q)
        &&& spec_current_rd(pre, self.addr) == Ok(address)
        &&& spec_step(r.lines, r.ctx, pre) == StepOutcome::Next(post)
        &&& r.event(k + 2) matches Some(ev) && {
            &&& ev == (MemoryEvent {
                step_index: k + 2,
                pc: pre.pc,
                is_write: true,
                addr: address,
                width: 4,
                bytes: spec_u32_le_bytes(q),
            })
            &&& spec_collect_trace_events(r.lines, r.ctx, r.init, k + 3)
                == spec_collect_trace_events(r.lines, r.ctx, r.init, k + 2).push(ev)
        }
        &&& post.mem == spec_store_u32_le(pre.mem, address, q)
        &&& spec_bytes_initialized(post.mem, address, 4)
        &&& spec_load_u32_le(post.mem, address) == q
    }
}

pub open spec fn budget(arch: TargetArch, steps: Seq<Step>, y: Cut, tolerance: Cut) -> bool {
    let n = steps.len() as int;
    let p = at(steps, n);
    signed(steps, n, y).abs().add(Cut::point(normalization::radius(arch, p.numerator, p.mass))).le(
        tolerance.mul(Cut::point(Storage::F32.decode(p.mass))),
    )
}

proof fn lemma_store(r: Run, k: nat, tail: Tail, p: Pair, address: int)
    requires
        trace::path(r, k),
        tail.fetch(r.lines, r.before(k), address),
        tail.regs.committed(r.lines, r.ctx, r.before(k), p),
        0 <= address && address + 4 <= 18446744073709551616,
        address % 4 == 0,
        ({
            let mid = spec_next_state(r.lines, r.ctx, r.before(k));
            let pre = spec_next_state(r.lines, r.ctx, mid);
            Storage::F32.finite(pre.f[tail.regs.quotient.id as int]->Some_0)
        }),
    ensures
        tail.committed(r, k, p, address),
{
    hide(spec_step);
    hide(spec_step_mem_event);
    hide(spec_trace_state_after);
    hide(spec_store_u32_le);
    hide(spec_load_u32_le);
    hide(spec_bytes_initialized);
    hide(rcp_approx_ftz_f32);
    hide(mul_rn_f32);
    let s = r.before(k);
    let mid = spec_next_state(r.lines, r.ctx, s);
    let pre = spec_next_state(r.lines, r.ctx, mid);
    prefix::lemma_extend_prefix(r.lines, r.ctx, r.init, k, s, mid);
    prefix::lemma_extend_prefix(r.lines, r.ctx, r.init, k + 1, mid, pre);
    let q = tail.word(r, k);
    lemma_write_event_from_store_operands(
        r.lines,
        r.ctx,
        pre,
        k + 2,
        tail.addr,
        tail.regs.quotient,
        address,
        q,
    );
    let post = spec_next_state(r.lines, r.ctx, pre);
    prefix::lemma_extend_prefix(r.lines, r.ctx, r.init, k + 2, pre, post);
    trace::lemma_path(r, k + 2);
    lemma2_to64();
    effects::store::lemma_write(Storage::F32, pre.mem, address, q);
}

/// The incoming path and words come from the committed last row. The
/// charged execution lemma itself executes both fetched scalar instructions.
pub proof fn lemma_finish(
    r: Run,
    k: nat,
    tail: Tail,
    address: int,
    steps: Seq<Step>,
    y: Cut,
    tolerance: Cut,
)
    requires
        trace::path(r, k),
        tail.fetch(r.lines, r.before(k), address),
        0 <= address && address + 4 <= 18446744073709551616,
        address % 4 == 0,
        admissible(r.ctx.target_arch, steps),
        y.wf(),
        tolerance.wf(),
        budget(r.ctx.target_arch, steps, y, tolerance),
        ({
            let p = at(steps, steps.len() as int);
            &&& spec_current_f(r.before(k), tail.regs.numerator) == Ok(p.numerator)
            &&& spec_current_f(r.before(k), tail.regs.mass) == Ok(p.mass)
            &&& norm::in_range(r.ctx.target_arch, p)
        }),
    ensures
        ({
            let n = steps.len() as int;
            let p = at(steps, n);
            let q = tail.word(r, k);
            &&& tail.regs.ready(r.lines, r.before(k), p)
            &&& tail.committed(r, k, p, address)
            &&& has_positive(steps, n)
            &&& Storage::F32.finite(q)
            &&& within_budget(steps, n, y, q, tolerance)
            &&& Cut::point(Storage::F32.decode(q)).sub(y).abs().le(tolerance)
        }),
{
    hide(spec_step);
    hide(spec_trace_state_after);
    hide(norm::Registers::committed);
    hide(norm::in_range);
    hide(trace::path);
    hide(within_budget);
    let n = steps.len() as int;
    norm::lemma_charged(r.lines, r.ctx, r.before(k), tail.regs, steps, n, y, tolerance);
    lemma_store(r, k, tail, at(steps, n), address);
}

} // verus!
