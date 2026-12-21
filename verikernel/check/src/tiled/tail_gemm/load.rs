//! Loads prove both byte provenance and register provenance. In particular,
//! data-dependent indices are the words in the caller's U32 tensors.
use super::grid::*;
use super::index::*;
use super::memory::*;
use super::op::*;
use super::trace::*;
use crate::model_proofs::hardware::scalar::*;
use verikernel_model::hardware::scalar::*;
use vstd::arithmetic::power2::*;

verus! {

pub open spec fn loaded(z: Trace, d: u32, w: int) -> ThreadState {
    spec_with_pc(spec_set_f(z.st, d, w), z.st.pc + 1)
}

pub open spec fn widened(z: Trace, d: u32, w: int) -> ThreadState {
    ThreadState { h: z.st.h.update(0, Some(w)), ..loaded(z, d, w * 65536) }
}

pub proof fn bf16(g: Grid, t: int, z: Trace, x: Cell, d: u32, a: u32) -> (u: Trace)
    requires
        runs(g.lane(t), z, Op::Bf16(d, a)),
        g.reading(z, x, a),
        g.dtype(x) == Storage::Bf16,
        d < z.st.f.len(),
        0 < z.st.h.len(),
        Storage::Bf16.finite(g.bits(x)),
    ensures
        g.lane(t).trace_at(u),
        g.extended(z, x, u),
        u.st == widened(z, d, g.bits(x)),
        u.iv == write_ideal_reg(z.iv, f(d), None),
        u.k == z.k + 1,
        Storage::F32.finite(g.bits(x) * 65536),
        Storage::F32.decode(g.bits(x) * 65536) == Storage::Bf16.decode(g.bits(x)),
        ideal_reg(u.st, u.iv, f(d)) == Some(Cut::point(Storage::Bf16.decode(g.bits(x)))),
{
    hide(spec_step);
    hide(ideal_step);
    hide(spec_step_mem_event);
    let ec = g.lane(t);
    let addr = g.addr(x);
    let w = g.bits(x);
    state(ec, z);
    readable(g, z, x, a);
    reveal_with_fuel(spec_bytes_initialized, 3);
    lemma_widen_value(w);
    let wide = lemma_widen(ec.ctx.target_arch, w);
    assert(cvt_f32_bf16(ec.ctx.target_arch, w).allows(wide));
    let e = MemoryEvent {
        pc: z.st.pc,
        step_index: z.k,
        is_write: false,
        addr,
        width: 2,
        bytes: seq![g.mem[addr] % 256, g.mem[addr + 1] % 256],
    };
    let post = widened(z, d, w);
    let u = Trace { k: z.k + 1, st: post, ev: z.ev.push(e), iv: write_ideal_reg(z.iv, f(d), None) };
    assert(bf16::spec_load(ec.ctx, z.st, f(d), Reg16 { id: 0 }, rd(a), z.k) == Ok(
        (spec_with_pc(post, z.st.pc), e),
    ));
    assert(spec_step(ec.lines, ec.ctx, z.st) == StepOutcome::Next(post)) by {
        reveal(spec_step);
    }
    assert(spec_step_mem_event(ec.lines, ec.ctx, z.st, z.k) == Some(e)) by {
        reveal(spec_step_mem_event);
    }
    assert(ideal_step(ec.lines, ec.ctx, z.st, z.iv) == Some(u.iv)) by {
        reveal(ideal_step);
    }
    step(ec, z, u, Some(e));
    append(g, z, x, u, e);
    u
}

pub proof fn real32(g: Grid, t: int, z: Trace, x: Cell, d: u32, a: u32) -> (u: Trace)
    requires
        runs(g.lane(t), z, Op::Read(d, a)),
        g.reading(z, x, a),
        g.dtype(x) == Storage::F32,
        d < z.st.f.len(),
        Storage::F32.finite(g.bits(x)),
    ensures
        g.lane(t).trace_at(u),
        g.extended(z, x, u),
        u.st == loaded(z, d, g.bits(x)),
        u.iv == write_ideal_reg(z.iv, f(d), None),
        u.k == z.k + 1,
        ideal_reg(u.st, u.iv, f(d)) == Some(Cut::point(Storage::F32.decode(g.bits(x)))),
{
    let ec = g.lane(t);
    let addr = g.addr(x);
    state(ec, z);
    readable(g, z, x, a);
    lemma2_to64();
    assert(0 <= g.bits(x) < 4294967296);
    let e = MemoryEvent {
        pc: z.st.pc,
        step_index: z.k,
        is_write: false,
        addr,
        width: 4,
        bytes: spec_mem_bytes_le(z.st.mem, addr),
    };
    let u = Trace {
        k: z.k + 1,
        st: loaded(z, d, g.bits(x)),
        ev: z.ev.push(e),
        iv: write_ideal_reg(z.iv, f(d), None),
    };
    step(ec, z, u, Some(e));
    append(g, z, x, u, e);
    u
}

pub proof fn integer(g: Grid, t: int, z: Trace, x: Cell, d: u32, a: u32) -> (u: Trace)
    requires
        runs(g.lane(t), z, Op::ReadInt(d, a)),
        g.reading(z, x, a),
        g.dtype(x) == Storage::U32,
        d < z.st.r.len(),
        0 <= g.bits(x) <= u32::MAX,
    ensures
        g.lane(t).trace_at(u),
        g.extended(z, x, u),
        u.st == spec_with_pc(spec_set_r(z.st, d, g.bits(x)), z.st.pc + 1),
        u.iv == z.iv,
        u.k == z.k + 1,
{
    let ec = g.lane(t);
    let addr = g.addr(x);
    state(ec, z);
    readable(g, z, x, a);
    let e = MemoryEvent {
        pc: z.st.pc,
        step_index: z.k,
        is_write: false,
        addr,
        width: 4,
        bytes: word::spec_load_bytes(z.st.mem, addr, 4),
    };
    let u = Trace { ev: z.ev.push(e), ..moved(z, spec_set_r(z.st, d, g.bits(x))) };
    assert(word::spec_read(z.st, rd(a), 4, z.k) == Ok((g.bits(x), e)));
    step(ec, z, u, Some(e));
    append(g, z, x, u, e);
    u
}

} // verus!
