//! The consumer follows a potentially nonempty loop exit. From reciprocal
//! onward the three fetched instructions are adjacent.
use super::*;
use crate::operational::scalar as op;

pub mod ideal;
pub mod precision;

verus! {

pub ghost struct Tail {
    pub regs: norm::Registers,
    pub addr: Reg64,
    pub tmp_h: Option<Reg16>,
}

impl Tail {
    pub open spec fn follows(self, last: execution::Row) -> bool {
        &&& self.regs.mass == last.regs.dst_mass
        &&& self.regs.numerator == last.regs.dst_numerator
    }

    /// Both definitions are live immediately after the add. Even a write
    /// of the same word in the gap supersedes the reaching definition.
    pub open spec fn reaches(self, r: Run, last: execution::Row, k: nat) -> bool {
        let add = last.step_index + 1;
        &&& self.follows(last)
        &&& trace::clear(r, add, k, self.regs.mass)
        &&& trace::clear(r, add, k, self.regs.numerator)
        &&& add + 1 < k ==> trace::path(r, k)
    }

    pub open spec fn dtype(self) -> Storage {
        if self.tmp_h is Some {
            Storage::Bf16
        } else {
            Storage::F32
        }
    }

    pub open spec fn instruction(self) -> KernelInst {
        let addr_rd = self.addr;
        let val_f = self.regs.quotient;
        match self.tmp_h {
            Some(tmp_h) => KernelInst::StGlobalF32AsBf16 { addr_rd, tmp_h, val_f },
            None => KernelInst::StGlobalF32 { addr_rd, val_f },
        }
    }

    /// Check the address before either scalar choice is resolved. Only the
    /// numerator must survive the reciprocal; both sources may die at mul.
    pub open spec fn fetch(self, lines: Seq<FlatPtxLine>, s: ThreadState, address: int) -> bool {
        let regs = self.regs;
        &&& s.pc + 2 < lines.len()
        &&& lines[s.pc as int] == (FlatPtxLine::Inst { inst: regs.rcp() })
        &&& lines[s.pc as int + 1] == (FlatPtxLine::Inst { inst: regs.mul() })
        &&& lines[s.pc as int + 2] == (FlatPtxLine::Inst { inst: self.instruction() })
        &&& regs.reciprocal.id != regs.numerator.id
        &&& regs.reciprocal.id < s.f.len() && regs.quotient.id < s.f.len()
        &&& self.tmp_h matches Some(h) ==> h.id < s.h.len()
        &&& spec_current_rd(s, self.addr) == Ok(address)
    }

    pub open spec fn in_range(self, arch: TargetArch, p: Pair) -> bool {
        &&& norm::in_range(arch, p)
        &&& self.tmp_h is Some ==> narrowing::magnitude(arch, p) < two(128) - two(119)
    }

    pub open spec fn inherited(self, arch: TargetArch, p: Pair, tolerance: Cut) -> Cut {
        if self.tmp_h is Some {
            tolerance.sub(Cut::point(narrowing::reserve(arch, p)))
        } else {
            tolerance
        }
    }

    pub open spec fn word(self, r: Run, k: nat) -> int {
        r.before(k + 2).f[self.regs.quotient.id as int]->Some_0
    }

    pub open spec fn committed(self, r: Run, k: nat, p: Pair, address: int) -> bool {
        let s = r.before(k);
        let pre = r.before(k + 2);
        let post = r.before(k + 3);
        let q = self.word(r, k);
        let d = self.dtype();
        let b = element::load(d, post.mem, address);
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
                width: element::width(d),
                bytes: element::bytes(d, b),
            })
            &&& spec_collect_trace_events(r.lines, r.ctx, r.init, k + 3)
                == spec_collect_trace_events(r.lines, r.ctx, r.init, k + 2).push(ev)
        }
        &&& post.mem == effects::store::write(d, pre.mem, address, b)
        &&& spec_bytes_initialized(post.mem, address, element::width(d))
        &&& forall|i: int|
            i < address || address + element::width(d) <= i ==> #[trigger] effects::byte_unchanged(
                pre.mem,
                post.mem,
                i,
            )
        &&& match self.tmp_h {
            None => b == q && element::bytes(d, b) == spec_u32_le_bytes(q),
            Some(h) => {
                let profile = cvt_rn_bf16_f32(r.ctx.target_arch, q);
                &&& op::spec_resolve_scalar(profile, (r.ctx.scalar_choices)(pre.scalar_ordinal))
                    == Ok(b)
                &&& profile.allows(b) && packed::rounded(r.ctx.target_arch, q, b)
                &&& post.scalar_ordinal == pre.scalar_ordinal + 1
                &&& post.h[h.id as int] == Some(b)
            },
        }
    }
}

pub proof fn lemma_arrival(r: Run, last: execution::Row, k: nat, tail: Tail, p: Pair)
    requires
        tail.reaches(r, last, k),
        trace::path(r, last.step_index + 2),
        spec_current_f(r.before(last.step_index + 2), last.regs.dst_mass) == Ok(p.mass),
        spec_current_f(r.before(last.step_index + 2), last.regs.dst_numerator) == Ok(p.numerator),
    ensures
        trace::path(r, k),
        spec_current_f(r.before(k), tail.regs.mass) == Ok(p.mass),
        spec_current_f(r.before(k), tail.regs.numerator) == Ok(p.numerator),
{
    hide(spec_step);
    hide(spec_trace_state_after);
    let add = last.step_index + 1;
    assert(trace::path(r, k));
    trace::lemma_carry(r, add, k, tail.regs.mass, add + 1);
    trace::lemma_carry(r, add, k, tail.regs.numerator, add + 1);
}

pub open spec fn budget(arch: TargetArch, steps: Seq<Step>, y: Cut, tolerance: Cut) -> bool {
    let n = steps.len() as int;
    let p = at(steps, n);
    signed(steps, n, y).abs().add(Cut::point(normalization::radius(arch, p.numerator, p.mass))).le(
        tolerance.mul(Cut::point(Storage::F32.decode(p.mass))),
    )
}

// The instruction and event projections call spec_store at different event
// indices. Neither index affects resolution, scratch or the memory update.
proof fn lemma_half(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    s: ThreadState,
    i: nat,
    rd: Reg64,
    h: Reg16,
    f: RegF32,
    a: int,
    q: int,
)
    requires
        s.pc < lines.len(),
        lines[s.pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::StGlobalF32AsBf16 { addr_rd: rd, tmp_h: h, val_f: f },
        }),
        bf16::spec_address(s, h, rd) == Ok(a),
        spec_current_f(s, f) == Ok(q),
        packed::castable(q),
    ensures
        ({
            let t = spec_next_state(lines, ctx, s);
            let b = spec_load_u16_le(t.mem, a);
            let profile = cvt_rn_bf16_f32(ctx.target_arch, q);
            &&& spec_step(lines, ctx, s) == StepOutcome::Next(t)
            &&& spec_step_mem_event(lines, ctx, s, i) == Some(
                MemoryEvent {
                    step_index: i,
                    pc: s.pc,
                    is_write: true,
                    addr: a,
                    width: 2,
                    bytes: element::bytes(Storage::Bf16, b),
                },
            )
            &&& op::spec_resolve_scalar(profile, (ctx.scalar_choices)(s.scalar_ordinal)) == Ok(b)
            &&& profile.allows(b) && packed::rounded(ctx.target_arch, q, b)
            &&& t.scalar_ordinal == s.scalar_ordinal + 1 && t.h[h.id as int] == Some(b)
            &&& 0 <= b < 65536
            &&& t.mem == effects::store::write(Storage::Bf16, s.mem, a, b)
        }),
{
    hide(cvt_rn_bf16_f32);
    hide(packed::rounded);
    hide(op::spec_resolve_scalar);
    hide(spec_load_u16_le);
    bf16::lemma_store_choices(ctx, s, rd, h, f, i, 0);
    bf16::lemma_store_effects(ctx, s, rd, h, f, i);
    let (t, ev) = bf16::spec_store(ctx, s, rd, h, f, i)->Ok_0;
    let b = ev.bytes[0] + 256 * ev.bytes[1];
    assert(bf16::spec_store(ctx, s, rd, h, f, 0) matches Ok((u, _)) && u == t);
    assert(ev.bytes =~= element::bytes(Storage::Bf16, b));
}

proof fn lemma_store(r: Run, k: nat, tail: Tail, p: Pair, address: int)
    requires
        trace::path(r, k),
        tail.fetch(r.lines, r.before(k), address),
        tail.regs.committed(r.lines, r.ctx, r.before(k), p),
        0 <= address && address + element::width(tail.dtype()) <= 18446744073709551616,
        address % element::width(tail.dtype()) as int == 0,
        ({
            let mid = spec_next_state(r.lines, r.ctx, r.before(k));
            let pre = spec_next_state(r.lines, r.ctx, mid);
            let q = pre.f[tail.regs.quotient.id as int]->Some_0;
            &&& Storage::F32.finite(q)
            &&& tail.tmp_h is Some ==> packed::castable(q)
        }),
    ensures
        tail.committed(r, k, p, address),
{
    hide(spec_step);
    hide(spec_step_mem_event);
    hide(spec_trace_state_after);
    hide(spec_store_u32_le);
    hide(spec_load_u32_le);
    hide(spec_load_u16_le);
    hide(spec_bytes_initialized);
    hide(rcp_approx_ftz_f32);
    hide(mul_rn_f32);
    hide(cvt_rn_bf16_f32);
    hide(packed::rounded);
    hide(op::spec_resolve_scalar);
    let s = r.before(k);
    let mid = spec_next_state(r.lines, r.ctx, s);
    let pre = spec_next_state(r.lines, r.ctx, mid);
    prefix::lemma_extend_prefix(r.lines, r.ctx, r.init, k, s, mid);
    prefix::lemma_extend_prefix(r.lines, r.ctx, r.init, k + 1, mid, pre);
    let q = tail.word(r, k);
    let post = spec_next_state(r.lines, r.ctx, pre);
    if let Some(h) = tail.tmp_h {
        lemma_half(r.lines, r.ctx, pre, k + 2, tail.addr, h, tail.regs.quotient, address, q);
        effects::store::lemma_write(
            Storage::Bf16,
            pre.mem,
            address,
            spec_load_u16_le(post.mem, address),
        );
    } else {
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
        lemma2_to64();
        effects::store::lemma_write(Storage::F32, pre.mem, address, q);
        assert(element::bytes(Storage::F32, q) =~= spec_u32_le_bytes(q));
    }
    prefix::lemma_extend_prefix(r.lines, r.ctx, r.init, k + 2, pre, post);
    trace::lemma_path(r, k + 2);
}

/// Spend the residual and normalization radius within the inherited part
/// of the budget. An F32 destination retains the entire original budget.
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
        0 <= address && address + element::width(tail.dtype()) <= 18446744073709551616,
        address % element::width(tail.dtype()) as int == 0,
        admissible(r.ctx.target_arch, steps),
        y.wf(),
        tolerance.wf(),
        ({
            let p = at(steps, steps.len() as int);
            &&& spec_current_f(r.before(k), tail.regs.numerator) == Ok(p.numerator)
            &&& spec_current_f(r.before(k), tail.regs.mass) == Ok(p.mass)
            &&& tail.in_range(r.ctx.target_arch, p)
            &&& budget(r.ctx.target_arch, steps, y, tail.inherited(r.ctx.target_arch, p, tolerance))
        }),
    ensures
        ({
            let n = steps.len() as int;
            let p = at(steps, n);
            let q = tail.word(r, k);
            let d = tail.dtype();
            let b = element::load(d, r.before(k + 3).mem, address);
            let inherited = tail.inherited(r.ctx.target_arch, p, tolerance);
            &&& tail.regs.ready(r.lines, r.before(k), p)
            &&& tail.committed(r, k, p, address)
            &&& has_positive(steps, n)
            &&& Storage::F32.finite(q) && d.finite(b)
            &&& inherited.wf() && within_budget(steps, n, y, q, inherited)
            &&& Cut::point(Storage::F32.decode(q)).sub(y).abs().le(inherited)
            &&& Cut::point(d.decode(b)).sub(y).abs().le(tolerance)
        }),
{
    hide(spec_step);
    hide(spec_trace_state_after);
    hide(spec_step_mem_event);
    hide(spec_load_u32_le);
    hide(spec_load_u16_le);
    hide(norm::in_range);
    hide(trace::path);
    hide(within_budget);
    hide(signed);
    hide(normalization::radius);
    hide(rcp_approx_ftz_f32);
    hide(mul_rn_f32);
    hide(cvt_rn_bf16_f32);
    hide(narrowing::reserve);
    hide(narrowing::magnitude);
    let n = steps.len() as int;
    let p = at(steps, n);
    let arch = r.ctx.target_arch;
    let inherited = tail.inherited(arch, p, tolerance);
    if tail.tmp_h is Some {
        lemma_point(narrowing::reserve(arch, p));
        lemma_sub(tolerance, Cut::point(narrowing::reserve(arch, p)));
    }
    norm::lemma_charged(r.lines, r.ctx, r.before(k), tail.regs, steps, n, y, inherited);
    let mid = spec_next_state(r.lines, r.ctx, r.before(k));
    let pre = spec_next_state(r.lines, r.ctx, mid);
    let q = pre.f[tail.regs.quotient.id as int]->Some_0;
    if tail.tmp_h is Some {
        narrowing::lemma_source(arch, p, mid.f[tail.regs.reciprocal.id as int]->Some_0, q);
    }
    lemma_store(r, k, tail, p, address);
    if tail.tmp_h is Some {
        narrowing::lemma_total(
            arch,
            p,
            q,
            spec_load_u16_le(r.before(k + 3).mem, address),
            y,
            tolerance,
        );
    }
}

} // verus!
