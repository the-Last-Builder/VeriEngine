//! Exact (non-wrapping) index and pointer arithmetic at a trace prefix.
use super::grid::*;
use super::op::*;
use super::trace::*;
use vstd::arithmetic::div_mod::*;

verus! {

pub open spec fn uses(z: Trace, id: u32) -> bool {
    id < z.st.r.len() && z.st.r[id as int] is Some
}

pub open spec fn reg(z: Trace, id: u32) -> int {
    z.st.r[id as int]->Some_0
}

pub open spec fn ptr(z: Trace, id: u32) -> int {
    z.st.rd[id as int]->Some_0
}

pub open spec fn ready(z: Trace, id: u32) -> bool {
    id < z.st.rd.len() && z.st.rd[id as int] is Some
}

pub open spec fn runs(ec: Context, z: Trace, op: Op) -> bool {
    ec.trace_at(z) && op.at(ec.lines, z.st.pc as int)
}

pub open spec fn computes(ec: Context, z: Trace, op: Op, d: u32, v: int) -> bool {
    match op {
        Op::Imm(x, c) => d == x && v == c,
        Op::Param(x, q) => d == x && ec.ctx.params_u32.dom().contains(q) && v
            == ec.ctx.params_u32[q],
        Op::Special(x, s) => d == x && v == spec_read_special(ec.ctx.coords, s),
        Op::Add(x, a, b) => d == x && uses(z, a) && uses(z, b) && v == reg(z, a) + reg(z, b),
        Op::Sub(x, a, b) => d == x && uses(z, a) && uses(z, b) && v == reg(z, a) - reg(z, b),
        Op::Min(x, a, b) => d == x && uses(z, a) && uses(z, b) && v == if reg(z, a) <= reg(z, b) {
            reg(z, a)
        } else {
            reg(z, b)
        },
        Op::Shift(x, a, n) => d == x && uses(z, a) && v == spec_shr_u32(reg(z, a), n),
        Op::Mask(x, a, m) => d == x && uses(z, a) && v == spec_and_b32(reg(z, a), m),
        Op::Inc(x, a, c) => d == x && uses(z, a) && v == reg(z, a) + c,
        Op::Mad(x, a, b, c) => d == x && uses(z, a) && uses(z, b) && uses(z, c) && v == reg(z, a)
            * reg(z, b) + reg(z, c),
        Op::Stride(x, a, b, c) => d == x && uses(z, a) && uses(z, c) && v == reg(z, a) * b + reg(
            z,
            c,
        ),
        _ => false,
    }
}

pub proof fn index(ec: Context, z: Trace, op: Op, d: u32, v: int) -> (u: Trace)
    requires
        runs(ec, z, op),
        d < z.st.r.len(),
        0 <= v <= u32::MAX,
        computes(ec, z, op, d, v),
    ensures
        ec.trace_at(u),
        u == moved(z, spec_set_r(z.st, d, v)),
{
    state(ec, z);
    lemma_small_mod(v as nat, 4294967296);
    let post = spec_with_pc(spec_set_r(z.st, d, v), z.st.pc + 1);
    assert(spec_step(ec.lines, ec.ctx, z.st) == StepOutcome::Next(post)) by {
        match op {
            Op::Imm(..) => {},
            Op::Param(..) => {},
            Op::Special(..) => {},
            Op::Add(..) => {},
            Op::Sub(..) => {},
            Op::Min(..) => {},
            Op::Shift(..) => {},
            Op::Mask(..) => {},
            Op::Inc(..) => {},
            Op::Mad(..) => {},
            Op::Stride(..) => {},
            _ => {},
        }
    }
    silent(ec, z, post)
}

pub open spec fn points(ec: Context, z: Trace, op: Op, d: u32, v: int) -> bool {
    match op {
        Op::Pointer(x, q) => d == x && ec.ctx.params_u64.dom().contains(q) && v
            == ec.ctx.params_u64[q],
        Op::Wide(x, a, k) => d == x && uses(z, a) && v == reg(z, a) * k,
        Op::AddPtr(x, a, b) => d == x && ready(z, a) && ready(z, b) && v == ptr(z, a) + ptr(z, b),
        _ => false,
    }
}

pub proof fn pointer(ec: Context, z: Trace, op: Op, d: u32, v: int) -> (u: Trace)
    requires
        runs(ec, z, op),
        d < z.st.rd.len(),
        0 <= v <= u64::MAX,
        points(ec, z, op, d, v),
    ensures
        ec.trace_at(u),
        u == moved(z, spec_set_rd(z.st, d, v)),
{
    state(ec, z);
    lemma_small_mod(v as nat, 18446744073709551616);
    let post = spec_with_pc(spec_set_rd(z.st, d, v), z.st.pc + 1);
    assert(spec_step(ec.lines, ec.ctx, z.st) == StepOutcome::Next(post)) by {
        match op {
            Op::Pointer(..) => {},
            Op::Wide(..) => {},
            Op::AddPtr(..) => {},
            _ => {},
        }
    }
    silent(ec, z, post)
}

pub proof fn compare(ec: Context, z: Trace, p: u32, a: u32, b: u32) -> (u: Trace)
    requires
        runs(ec, z, Op::Lt(p, a, b)),
        p < z.st.p.len(),
        uses(z, a),
        uses(z, b),
    ensures
        ec.trace_at(u),
        u == moved(z, spec_set_p(z.st, p, reg(z, a) < reg(z, b))),
{
    state(ec, z);
    silent(ec, z, spec_with_pc(spec_set_p(z.st, p, reg(z, a) < reg(z, b)), z.st.pc + 1))
}

pub open spec fn address_ops(
    lines: Seq<FlatPtxLine>,
    pc: int,
    d: u32,
    base: u32,
    i: u32,
    k: u32,
) -> bool {
    Op::Wide(d, i, k).at(lines, pc) && Op::AddPtr(d, base, d).at(lines, pc + 1)
}

pub proof fn address(ec: Context, z: Trace, d: u32, base: u32, i: u32, k: u32) -> (u: Trace)
    requires
        ec.trace_at(z),
        address_ops(ec.lines, z.st.pc as int, d, base, i, k),
        d != base,
        d < z.st.rd.len(),
        ready(z, base),
        uses(z, i),
        0 <= reg(z, i) * k <= u64::MAX,
        0 <= ptr(z, base) + reg(z, i) * k <= u64::MAX,
    ensures
        ec.trace_at(u),
        u == (Trace {
            k: z.k + 2,
            st: spec_with_pc(spec_set_rd(z.st, d, ptr(z, base) + reg(z, i) * k), z.st.pc + 2),
            ..z
        }),
{
    let delta = reg(z, i) * k;
    let m = pointer(ec, z, Op::Wide(d, i, k), d, delta);
    let u = pointer(ec, m, Op::AddPtr(d, base, d), d, ptr(z, base) + delta);
    assert(u.st.rd =~= z.st.rd.update(d as int, Some(ptr(z, base) + delta)));
    u
}

} // verus!
