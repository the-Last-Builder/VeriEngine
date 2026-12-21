//! Floating stores, with the hardware narrowing relation for BF16.
use super::code::*;
use super::trace::*;
use super::*;
use crate::model_proofs::operational::bf16::*;
use verikernel_model::hardware::scalar::*;
use verikernel_model::operational::scalar::*;

verus! {

pub open spec fn event(h: Grid, a: Run, p: Shape, w: int) -> MemoryEvent {
    MemoryEvent {
        step_index: a.index(),
        pc: a.pc(),
        is_write: true,
        addr: h.addr(h.pos(p)),
        width: element::width(h.dtype()),
        bytes: element::bytes(h.dtype(), w),
    }
}

pub open spec fn written(h: Grid, a: Run, p: Shape, b: Run, w: int, z: Option<Cut>) -> bool {
    let addr = h.addr(h.pos(p));
    &&& b.after(a, 1)
    &&& b.ev() == a.ev().push(event(h, a, p, w))
    &&& b.v() == IdealValues { words: replace_override(a.v().words, addr, z), ..a.v() }
    &&& b.pc() == a.pc() + 1
    &&& b.s().p == a.s().p && b.s().r == a.s().r && b.s().rd == a.s().rd && b.s().f == a.s().f
    &&& b.s().h.len() == a.s().h.len()
    &&& forall|k: int|
        k < addr || addr + element::width(h.dtype()) <= k ==> #[trigger] byte_unchanged(
            a.s().mem,
            b.s().mem,
            k,
        )
}

pub proof fn word(h: Grid, a: Run, p: Shape, ptr: u32, src: u32) -> (b: Run)
    requires
        h.bound(),
        h.output(p),
        h.dtype() == Storage::F32,
        a.valid(),
        a.has(Op::Store(ptr, src)),
        a.d(ptr, h.addr(h.pos(p))),
        a.f(src, a.bits(src)),
    ensures
        written(h, a, p, b, a.bits(src), a.v().regs.get(src)),
{
    binding::bounds(&h.s, &h.l, &h.inp, h.c(), h.pos(p));
    let addr = h.addr(h.pos(p));
    let v = IdealValues {
        words: replace_override(a.v().words, addr, a.v().regs.get(src)),
        ..a.v()
    };
    let s = ThreadState {
        mem: spec_store_u32_le(a.s().mem, addr, a.bits(src)),
        pc: a.pc() + 1,
        ..a.s()
    };
    assert(element::bytes(h.dtype(), a.bits(src)) =~= spec_u32_le_bytes(a.bits(src)));
    commit(a, s, v, a.ev().push(event(h, a, p, a.bits(src))))
}

pub proof fn narrow(h: Grid, a: Run, p: Shape, ptr: u32, tmp: u32, src: u32) -> (pair: (Run, int))
    requires
        h.bound(),
        h.output(p),
        h.dtype() == Storage::Bf16,
        a.valid(),
        a.has(Op::Narrow(ptr, tmp, src)),
        tmp < a.s().h.len(),
        a.d(ptr, h.addr(h.pos(p))),
        a.f(src, a.bits(src)),
        a.ideal(src) is Some,
        packed::castable(a.bits(src)),
    ensures
        written(h, a, p, pair.0, pair.1, a.ideal(src)),
        packed::rounded(a.ctx().target_arch, a.bits(src), pair.1),
{
    hide(cvt_rn_bf16_f32);
    binding::bounds(&h.s, &h.l, &h.inp, h.c(), h.pos(p));
    let addr = h.addr(h.pos(p));
    let req = (a.ctx().scalar_choices)(a.s().scalar_ordinal);
    let arch = a.ctx().target_arch;
    lemma_narrowing(arch, a.bits(src), req);
    let w = spec_resolve_scalar(cvt_rn_bf16_f32(arch, a.bits(src)), req)->Ok_0;
    assert(0 <= w < 65536);
    let v = IdealValues { words: replace_override(a.v().words, addr, a.ideal(src)), ..a.v() };
    let s = ThreadState {
        scalar_ordinal: a.s().scalar_ordinal + 1,
        h: a.s().h.update(tmp as int, Some(w)),
        pc: a.pc() + 1,
        mem: a.s().mem.insert(addr, w % 256).insert(addr + 1, w / 256),
        ..a.s()
    };
    assert(element::bytes(h.dtype(), w) =~= seq![w % 256, w / 256]);
    let b = commit(a, s, v, a.ev().push(event(h, a, p, w)));
    (b, w)
}

} // verus!
