//! Exact reads on the same successful physical prefix. A load restores the
//! original value; a zero initializer clears prior arithmetic provenance.
//! The multiply rounding the physical score is not part of its ideal value.
use super::*;
use crate::ideal::{self as model, inputs};
use verimath_model::analysis::{self, addition, ring, root};

verus! {

/// A physical word cannot stand in for a missing or failed ideal prefix.
pub open spec fn read(r: Run, at: nat, f: RegF32) -> Option<Cut> {
    match model::ideal_after(r.lines, r.ctx, r.init, at) {
        Some(v) => model::ideal_reg(r.before(at), v, f),
        None => None,
    }
}

pub proof fn carry(r: Run, src: Definition, end: nat)
    requires
        inputs::prefix(r.lines, r.ctx, r.init, end),
        trace::clear(r, src.at, end, src.reg),
    ensures
        read(r, end, src.reg) == read(r, src.at + 1, src.reg),
{
    hide(model::ideal_transfer);
    hide(model::ideal_reg);
    hide(model::ideal_after);
    inputs::lemma_prefix(r.lines, r.ctx, r.init, end);
    trace::ideal::lemma_carry(r, src.at, end, src.reg);
}

// Isolate the backward fold expansion and the actual destination's physical
// finiteness. A load or move establishes finiteness at its own call site.
proof fn transfer(r: Run, k: nat, inst: KernelInst)
    requires
        inputs::prefix(r.lines, r.ctx, r.init, k + 1),
        r.lines[r.before(k).pc as int] == (FlatPtxLine::Inst { inst }),
    ensures
        ({
            let v = model::ideal_after(r.lines, r.ctx, r.init, k);
            let w = model::ideal_after(r.lines, r.ctx, r.init, k + 1);
            &&& v is Some && inputs::valid(v->Some_0) && w is Some
            &&& model::ideal_transfer(inst, r.before(k), v->Some_0) == w
            &&& op::spec_scalar_dst(inst) matches Some(dst) ==> spec_current_f(
                r.before(k + 1),
                dst,
            ) matches Ok(word) && Storage::F32.finite(word)
        }),
{
    hide(spec_trace_state_after);
    hide(spec_exec_inst);
    hide(model::ideal_transfer);
    hide(inputs::valid);
    hide(inputs::read_only);
    inputs::lemma_prefix(r.lines, r.ctx, r.init, k + 1);
    inputs::lemma_prefix(r.lines, r.ctx, r.init, k);
    let s = r.before(k);
    assert(spec_is_next(r.lines, r.ctx, s));
    if let Some(dst) = op::spec_scalar_dst(inst) {
        op::lemma_scalar_step(r.lines, r.ctx, s, inst, dst, k);
        trace::lemma_path(r, k);
        assert(spec_step(r.lines, r.ctx, s) == StepOutcome::Next(r.before(k + 1)));
    }
}

pub proof fn lemma_zero(r: Run, seed: Definition)
    requires
        seed.zero(r),
        inputs::prefix(r.lines, r.ctx, r.init, seed.at + 1),
    ensures
        read(r, seed.at + 1, seed.reg) == Some(Cut::point(0real)),
{
    hide(spec_step);
    hide(spec_trace_state_after);
    let k = seed.at;
    assert(spec_is_next(r.lines, r.ctx, r.before(k)));
    trace::lemma_path(r, k);
    super::lemma_zero(r, seed);
    transfer(r, k, KernelInst::MovF32 { dst_f: seed.reg, src_f32: F32Operand::Bits { bits: 0 } });
    reveal(vstd::arithmetic::power::pow);
    assert(Storage::F32.finite(0) && Storage::F32.decode(0) == 0real) by (compute);
}

/// Load provenance is lost only if the actual destination is redefined.
/// The physical read must be the independently bound original BF16 cell.
pub proof fn lemma_element(r: Run, e: weighted::Environment, src: Definition, c: Cell, end: nat)
    requires
        r.bound(e),
        src.load(r, e, c, end),
        inputs::prefix(r.lines, r.ctx, r.init, end),
    ensures
        Storage::Bf16.finite(old_bits(&e.input, c.buf as int, seq![c.index])),
        read(r, end, src.reg) == Some(
            Cut::point(Storage::Bf16.decode(old_bits(&e.input, c.buf as int, seq![c.index]))),
        ),
{
    hide(spec_step);
    hide(spec_step_mem_event);
    hide(spec_trace_state_after);
    hide(input_valid);
    hide(Storage::finite);
    hide(Storage::decode);
    let k = src.at;
    let s = r.before(k);
    let inst = r.lines[s.pc as int]->Inst_inst;
    let word = old_bits(&e.input, c.buf as int, seq![c.index]);
    transfer(r, k, inst);
    assert(spec_is_next(r.lines, r.ctx, s));
    trace::lemma_path(r, k);
    assert(spec_step(r.lines, r.ctx, s) == StepOutcome::Next(r.before(k + 1)));
    let addr = inst->LdGlobalBf16ToF32_addr_rd;
    let tmp = inst->LdGlobalBf16ToF32_tmp_h;
    bf16::lemma_load(r.ctx, s, src.reg, tmp, addr, 0);
    let loaded = bf16::spec_load(r.ctx, s, src.reg, tmp, addr, 0);
    assert(loaded is Ok && r.before(k + 1) == spec_with_pc(loaded->Ok_0.0, s.pc + 1)) by {
        reveal(spec_step);
    }
    let bytes = loaded->Ok_0.1.bytes;
    let h = bytes[0] + 256 * bytes[1];
    assert(cvt_f32_bf16(r.ctx.target_arch, h).allows(h * 65536));
    assert(spec_current_f(r.before(k + 1), src.reg) is Ok);
    lemma_fetched(r, e, k, src.word(r), c);
    assert(h == word);
    lemma_widen_value(word);
    let v = model::ideal_after(r.lines, r.ctx, r.init, k)->Some_0;
    assert(v.words == Map::<int, Cut>::empty());
    assert(read(r, k + 1, src.reg) == Some(Cut::point(Storage::Bf16.decode(word))));
    carry(r, src, end);
}

proof fn factor(
    r: Run,
    e: weighted::Environment,
    d: int,
    row: indexed::Row,
    src: Definition,
    k: nat,
)
    requires
        r.bound(e),
        src.load(r, e, input::cell(row, d), k),
        inputs::prefix(r.lines, r.ctx, r.init, k),
    ensures
        read(r, k, src.reg) == Some(Cut::point(row.decoded(e, d))),
{
    hide(Run::bound);
    hide(Run::event);
    hide(Storage::decode);
    lemma_element(r, e, src, input::cell(row, d), k);
}

proof fn accumulate(r: Run, t: Term, prior: Definition, a: real, b: real, sum: real)
    requires
        t.linked(r, prior),
        inputs::prefix(r.lines, r.ctx, r.init, t.result.at + 1),
        read(r, t.result.at, t.left.reg) == Some(Cut::point(a)),
        read(r, t.result.at, t.right.reg) == Some(Cut::point(b)),
        read(r, prior.at + 1, prior.reg) == Some(Cut::point(sum)),
    ensures
        read(r, t.result.at + 1, t.result.reg) == Some(Cut::point(sum + a * b)),
{
    hide(spec_trace_state_after);
    hide(spec_step);
    hide(inputs::read_only);
    hide(Storage::finite);
    hide(model::ideal_after);
    let k = t.result.at;
    carry(r, prior, k);
    transfer(r, k, t.fma(prior));
    ring::lemma_mul_points(a, b);
    addition::lemma_add_points(a * b, sum);
}

/// The physical schedule may reuse any last-read operand as the destination
/// and hoist either load. Only the reaching definitions fix the summands.
pub proof fn lemma_dot(
    r: Run,
    e: weighted::Environment,
    left: indexed::Row,
    right: indexed::Row,
    sweep: Sweep,
    n: nat,
)
    requires
        r.bound(e),
        sweep.wired(r, e, left, right, n),
        inputs::prefix(r.lines, r.ctx, r.init, sweep.acc(n as int).at + 1),
    ensures
        read(r, sweep.acc(n as int).at + 1, sweep.acc(n as int).reg) == Some(
            Cut::point(indexed::factors(e, left, right).prefix(0, n as int).x),
        ),
    decreases n,
{
    hide(Run::bound);
    hide(Definition::zero);
    hide(Definition::load);
    hide(trace::path);
    hide(read);
    hide(inputs::read_only);
    hide(spec_step);
    hide(spec_trace_state_after);
    if n == 0 {
        lemma_zero(r, sweep.seed);
    } else {
        let d = n - 1;
        let t = sweep.terms[d];
        let k = t.result.at;
        let prior = sweep.acc(d);
        assert(t.linked(r, prior));
        assert(prior.at < k);
        lemma_dot(r, e, left, right, sweep, d as nat);
        factor(r, e, d, left, t.left, k);
        factor(r, e, d, right, t.right, k);
        let xs = indexed::factors(e, left, right);
        let x = xs.prefix(0, d).x;
        let a = left.decoded(e, d);
        let b = right.decoded(e, d);
        accumulate(r, t, prior, a, b, x);
        assert(xs.prefix(0, n as int).x == x + a * b);
    }
}

/// Physical scale matching alone accepts a raw literal with this word as
/// well. Only a checked source at this fetch justifies division by sqrt(128).
pub open spec fn annotated(r: Run, out: Definition) -> bool {
    let s = r.before(out.at);
    &&& s.pc < r.lines.len()
    &&& r.lines[s.pc as int] matches FlatPtxLine::Inst {
        inst: KernelInst::MulRnF32 {
            rhs_f32: F32Operand::Rounded { value: Constant::InvSqrt { n: 128 }, .. },
            ..
        },
    }
}

proof fn scaled(r: Run, dot: Definition, out: Definition, x: real)
    requires
        scale::linked(r, dot, out),
        annotated(r, out),
        inputs::prefix(r.lines, r.ctx, r.init, out.at + 1),
        read(r, dot.at + 1, dot.reg) == Some(Cut::point(x)),
    ensures
        read(r, out.at + 1, out.reg) == Some(Cut::point(x).div(Cut::point(128real).sqrt())),
{
    hide(spec_trace_state_after);
    hide(spec_step);
    hide(trace::path);
    hide(Storage::finite);
    hide(model::ideal_after);
    let k = out.at;
    let s = r.before(k);
    let inst = r.lines[s.pc as int]->Inst_inst;
    carry(r, dot, k);
    transfer(r, k, inst);
    analysis::lemma_point(128real);
    root::lemma_sqrt(Cut::point(128real));
    reveal(Cut::div);
}

pub proof fn lemma_score(
    r: Run,
    e: weighted::Environment,
    left: indexed::Row,
    right: indexed::Row,
    sweep: Sweep,
    out: Definition,
)
    requires
        r.bound(e),
        sweep.wired(r, e, left, right, 128),
        scale::linked(r, sweep.acc(128), out),
        annotated(r, out),
        inputs::prefix(r.lines, r.ctx, r.init, out.at + 1),
    ensures
        read(r, out.at + 1, out.reg) == Some(
            Cut::point(indexed::factors(e, left, right).prefix(0, 128).x).div(
                Cut::point(128real).sqrt(),
            ),
        ),
{
    hide(Run::bound);
    hide(Sweep::wired);
    hide(read);
    hide(spec_step);
    hide(spec_trace_state_after);
    hide(inputs::read_only);
    hide(trace::path);
    let dot = sweep.acc(128);
    assert(dot.at < out.at);
    lemma_dot(r, e, left, right, sweep, 128);
    scaled(r, dot, out, indexed::factors(e, left, right).prefix(0, 128).x);
}

} // verus!
