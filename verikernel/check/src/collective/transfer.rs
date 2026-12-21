//! Scalar BF16 reads and writes, including the view made visible by
//! the producer's release in a two-phase exchange.
use super::address::*;
use super::cell::*;
use super::image::*;
use super::journal::*;
use super::numeric::*;
use super::program::*;
use super::trace::*;
use crate::model_proofs::hardware::scalar::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::Storage;
use vstd::prelude::*;

verus! {

pub open spec fn loaded(a: Scene, op: Transfer) -> int {
    match op {
        Transfer::Input(k, j) => (a.values)(k, j),
        Transfer::Gather(j) => a.result(j),
        _ => 0,
    }
}

pub open spec fn read_view(t: Thread, op: Transfer) -> Map<int, int> {
    let a = t.a;
    let addr = op.cell(a.plan, t.rank).addr(&a.layout);
    if op is Gather {
        let b = loaded(a, op);
        a.init().insert(addr, b % 256).insert(addr + 1, b / 256)
    } else {
        a.init()
    }
}

proof fn view(t: Thread, op: Transfer, i: int)
    requires
        t.valid(),
        op.placed(t.a.plan, t.rank, i),
        op is Input || op is Gather,
    ensures
        ({
            let a = t.a;
            let addr = op.cell(a.plan, t.rank).addr(&a.layout);
            let mem = read_view(t, op);
            &&& Storage::Bf16.finite(loaded(a, op))
            &&& spec_mem_well_formed(mem)
            &&& spec_first_uninit_byte(mem, addr, 2) == None
            &&& spec_load_u16_le(mem, addr) == loaded(a, op)
            &&& spec_access_bytes(mem, addr, 2) == op.bytes(a, t.rank)
        }),
{
    let a = t.a;
    let x = op.cell(a.plan, t.rank);
    lemma_cell(&a.layout, x);
    lemma_init(a);
    if let Transfer::Gather(j) = op {
        lemma_result(a, j);
        let b = a.result(j);
        let addr = x.addr(&a.layout);
        let m = read_view(t, op);
        reveal_with_fuel(spec_first_uninit_byte, 3);
        assert forall|k: int| #[trigger] m.dom().contains(k) implies 0 <= k < 18446744073709551616
            && 0 <= m[k] < 256 by {
            if k != addr && k != addr + 1 {
                assert(a.init().dom().contains(k));
            }
        }
        assert(b == b % 256 + 256 * (b / 256));
        assert(spec_access_bytes(m, addr, 2) =~= half_bytes(b));
    } else {
        lemma_image(a, x);
        assert(x is Input);
        assert(Storage::Bf16.finite(loaded(a, op)));
    }
}

proof fn widen(t: Thread, z: Prefix, op: Transfer, dst: int) -> (out: Prefix)
    requires
        t.valid(),
        z.ready(t),
        0 <= dst < t.a.n(),
        op.placed(t.a.plan, t.rank, z.log.len() as int),
        op is Input || op is Gather,
        z.st.pc < t.ln.len(),
        t.ln[z.st.pc as int] == inst(
            KernelInst::LdGlobalBf16ToF32 { dst_f: f(dst), tmp_h: Reg16 { id: 0 }, addr_rd: rd(3) },
        ),
        z.st.rd[3] == Some(op.cell(t.a.plan, t.rank).addr(&t.a.layout)),
    ensures
        out.ready(t),
        out.st.pc == z.st.pc + 1,
        out.log == z.push(op),
        out.st.f == z.st.f.update(dst, Some(loaded(t.a, op) * 65536)),
{
    let a = t.a;
    let b = loaded(a, op);
    let key = op.cell(a.plan, t.rank);
    let st = ThreadState { mem: read_view(t, op), ..z.st };
    view(t, op, z.log.len() as int);
    lemma_cell(&a.layout, key);
    lemma_widen(a.layout.target, b);
    let u = ThreadState { f: st.f.update(dst, Some(b * 65536)), h: st.h.update(0, Some(b)), ..st };
    let e = (Entry { step: st.pc, kind: op }).access(a, t.rank).event;
    assert(bf16::spec_address(st, Reg16 { id: 0 }, rd(3)) == Ok(key.addr(&a.layout)));
    assert(bf16::spec_load(t.ctx(), st, f(dst), Reg16 { id: 0 }, rd(3), st.pc) == Ok((u, e)));
    let next = spec_with_pc(u, st.pc + 1);
    assert(spec_step(t.ln, t.ctx(), st) == StepOutcome::Next(next));
    commit(t, z, st, next, Some(op))
}

pub proof fn fetch(t: Thread, z: Prefix, op: Transfer, dst: int) -> (out: Prefix)
    requires
        t.valid(),
        z.ready(t),
        0 <= dst < t.a.n(),
        op.placed(t.a.plan, t.rank, z.log.len() as int + 1),
        match op {
            Transfer::Input(k, j) => load(t.ln, z.st.pc as int, 0, k, j, dst),
            Transfer::Gather(j) => load(t.ln, z.st.pc as int, 2, j, j, dst),
            _ => false,
        },
    ensures
        out.ready(t),
        out.st.pc == z.st.pc + 4,
        out.log.len() == z.log.len() + 2,
        z.log.is_prefix_of(out.log),
        recorded(out.log, z.log.len() as int + 1, op),
        out.st.f == z.st.f.update(dst, Some(loaded(t.a, op) * 65536)),
{
    let (b, k, j) = match op {
        Transfer::Input(k, j) => (0int, k, j),
        Transfer::Gather(j) => (2int, j, j),
        _ => (0int, 0int, 0int),
    };
    let q = resolve(t, z, b, k, 16 * j);
    let out = widen(t, q, op, dst);
    assert(z.log =~= out.log.take(z.log.len() as int));
    out
}

proof fn narrow_store(t: Thread, z: Prefix, j: int, x: int) -> (out: Prefix)
    requires
        t.valid(),
        z.ready(t),
        Transfer::Store(j).placed(t.a.plan, t.rank, z.log.len() as int),
        z.st.pc < t.ln.len(),
        t.ln[z.st.pc as int] == inst(
            KernelInst::StGlobalF32AsBf16 { addr_rd: rd(3), tmp_h: Reg16 { id: 0 }, val_f: f(0) },
        ),
        z.st.rd[3] == Some(Cell::Output(t.rank, j).addr(&t.a.layout)),
        z.st.f[0] == Some(x),
        Storage::F32.finite(x),
        Storage::Bf16.castable(Storage::F32.decode(x)),
        narrow(t.a.layout.target, x) == t.a.result(j),
    ensures
        out.ready(t),
        out.st.pc == z.st.pc + 1,
        out.log == z.push(Transfer::Store(j)),
{
    let a = t.a;
    let st = z.st;
    let b = a.result(j);
    let key = Cell::Output(t.rank, j);
    let addr = key.addr(&a.layout);
    let op = Transfer::Store(j);
    lemma_cell(&a.layout, key);
    lemma_init(a);
    lemma_narrow(a.layout.target, x);
    let u = ThreadState {
        mem: st.mem.insert(addr, b % 256).insert(addr + 1, b / 256),
        h: st.h.update(0, Some(b)),
        scalar_ordinal: st.scalar_ordinal + 1,
        ..st
    };
    let e = (Entry { step: st.pc, kind: op }).access(a, t.rank).event;
    assert(bf16::spec_address(st, Reg16 { id: 0 }, rd(3)) == Ok(addr));
    assert(bf16::spec_store(t.ctx(), st, rd(3), Reg16 { id: 0 }, f(0), st.pc) == Ok((u, e)));
    let next = spec_with_pc(u, st.pc + 1);
    assert(spec_step(t.ln, t.ctx(), st) == StepOutcome::Next(next));
    commit(t, z, st, next, Some(op))
}

pub proof fn write(t: Thread, z: Prefix, j: int, x: int) -> (out: Prefix)
    requires
        t.valid(),
        z.ready(t),
        Transfer::Store(j).placed(t.a.plan, t.rank, z.log.len() as int + 1),
        store(t.ln, z.st.pc as int, t.rank, j),
        z.st.f[0] == Some(x),
        Storage::F32.finite(x),
        Storage::Bf16.castable(Storage::F32.decode(x)),
        narrow(t.a.layout.target, x) == t.a.result(j),
    ensures
        out.ready(t),
        out.st.pc == z.st.pc + 4,
        out.log.len() == z.log.len() + 2,
        z.log.is_prefix_of(out.log),
        recorded(out.log, z.log.len() as int + 1, Transfer::Store(j)),
{
    let q = resolve(t, z, 2, t.rank, 16 * j);
    let out = narrow_store(t, q, j, x);
    assert(z.log =~= out.log.take(z.log.len() as int));
    out
}

} // verus!
