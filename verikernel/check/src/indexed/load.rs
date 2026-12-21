//! Whole-cell reads with exact input provenance. A prior store may have
//! changed other cells in this lane's memory, but never the one being read.
use super::code::*;
use super::trace::*;
use super::*;
use crate::model_proofs::hardware::scalar::*;
use crate::model_proofs::operational_state::*;

verus! {

pub open spec fn event(h: Grid, a: Run, x: Location) -> MemoryEvent {
    let addr = h.addr(x);
    let mem = a.s().mem;
    let width = x.width(&h.s);
    let bytes = if width == 2 {
        seq![mem[addr] % 256, mem[addr + 1] % 256]
    } else {
        spec_mem_bytes_le(mem, addr)
    };
    MemoryEvent { step_index: a.index(), pc: a.pc(), is_write: false, addr, width, bytes }
}

pub open spec fn available(h: Grid, a: Run, x: Location, d: Storage) -> bool {
    &&& h.bound()
    &&& h.valid(x)
    &&& readable_buffer(&h.s, x.b as int)
    &&& buffer_dtype_at(&h.s, x.b as int) == d
    &&& !a.v().words.dom().contains(h.addr(x))
    &&& a.s().mem == h.mem || forall|k: int|
        h.addr(x) <= k < h.addr(x) + x.width(&h.s) ==> #[trigger] byte_unchanged(
            h.mem,
            a.s().mem,
            k,
        )
}

proof fn fetch(h: Grid, a: Run, x: Location, d: Storage)
    requires
        available(h, a, x, d),
    ensures
        ({
            let addr = h.addr(x);
            let w = element::width(d);
            &&& 0 <= addr && addr + w <= 18446744073709551616
            &&& addr % (w as int) == 0
            &&& spec_first_uninit_byte(a.s().mem, addr, w) == None
            &&& element::load(d, a.s().mem, addr) == h.old(x)
            &&& d.finite(h.old(x))
        }),
{
    let addr = h.addr(x);
    binding::bounds(&h.s, &h.l, &h.inp, h.c(), x);
    input(h, x);
    assert(g::buffer_interval(&h.s, &h.l, &h.inp, h.c(), x.b));
    reveal_with_fuel(spec_bytes_initialized, 5);
    assert(byte_unchanged(h.mem, a.s().mem, addr));
    assert(byte_unchanged(h.mem, a.s().mem, addr + 1));
    if !(d is Bf16) {
        assert(byte_unchanged(h.mem, a.s().mem, addr + 2));
        assert(byte_unchanged(h.mem, a.s().mem, addr + 3));
    }
    lemma_first_uninit_byte_none_iff_initialized(a.s().mem, addr, element::width(d));
}

pub proof fn index(h: Grid, a: Run, x: Location, dst: u32, ptr: u32) -> (b: Run)
    requires
        available(h, a, x, Storage::U32),
        a.valid(),
        a.has(Op::LoadIndex(dst, ptr)),
        a.d(ptr, h.addr(x)),
        dst < a.s().r.len(),
    ensures
        b.after(a, 1),
        b.ev() == a.ev().push(event(h, a, x)),
        b.v() == a.v(),
        b.s() == spec_with_pc(spec_set_r(a.s(), dst, h.old(x)), a.pc() + 1),
{
    fetch(h, a, x, Storage::U32);
    let s = spec_with_pc(spec_set_r(a.s(), dst, h.old(x)), a.pc() + 1);
    commit(a, s, a.v(), a.ev().push(event(h, a, x)))
}

pub proof fn word(h: Grid, a: Run, x: Location, dst: u32, ptr: u32) -> (b: Run)
    requires
        available(h, a, x, Storage::F32),
        a.valid(),
        a.has(Op::Load(dst, ptr)),
        a.d(ptr, h.addr(x)),
        dst < a.s().f.len(),
    ensures
        b.after(a, 1),
        b.ev() == a.ev().push(event(h, a, x)),
        b.v() == write_ideal_reg(a.v(), RegF32 { id: dst }, None),
        b.s() == spec_with_pc(spec_set_f(a.s(), dst, h.old(x)), a.pc() + 1),
        b.ideal(dst) == Some(Cut::point(Storage::F32.decode(h.old(x)))),
        Storage::F32.finite(b.bits(dst)),
{
    fetch(h, a, x, Storage::F32);
    let s = spec_with_pc(spec_set_f(a.s(), dst, h.old(x)), a.pc() + 1);
    commit(a, s, write_ideal_reg(a.v(), RegF32 { id: dst }, None), a.ev().push(event(h, a, x)))
}

pub proof fn widen(h: Grid, a: Run, x: Location, dst: u32, tmp: u32, ptr: u32) -> (b: Run)
    requires
        available(h, a, x, Storage::Bf16),
        a.valid(),
        a.has(Op::Widen(dst, tmp, ptr)),
        a.d(ptr, h.addr(x)),
        dst < a.s().f.len(),
        tmp < a.s().h.len(),
    ensures
        b.after(a, 1),
        b.ev() == a.ev().push(event(h, a, x)),
        b.v() == write_ideal_reg(a.v(), RegF32 { id: dst }, None),
        b.s() == (ThreadState {
            f: a.s().f.update(dst as int, Some(h.old(x) * 65536)),
            h: a.s().h.update(tmp as int, Some(h.old(x))),
            pc: a.pc() + 1,
            ..a.s()
        }),
        b.f(dst, h.old(x) * 65536),
        Storage::F32.finite(b.bits(dst)),
        Storage::F32.decode(b.bits(dst)) == Storage::Bf16.decode(h.old(x)),
        b.ideal(dst) == Some(Cut::point(Storage::Bf16.decode(h.old(x)))),
{
    fetch(h, a, x, Storage::Bf16);
    let w = lemma_widen(a.ctx().target_arch, h.old(x));
    let s = ThreadState {
        f: a.s().f.update(dst as int, Some(w)),
        h: a.s().h.update(tmp as int, Some(h.old(x))),
        pc: a.pc() + 1,
        ..a.s()
    };
    commit(a, s, write_ideal_reg(a.v(), RegF32 { id: dst }, None), a.ev().push(event(h, a, x)))
}

} // verus!
