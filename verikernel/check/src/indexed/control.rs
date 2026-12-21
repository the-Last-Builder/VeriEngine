//! Select a branch from the predicate at the actual program counter.
//! A skipped arm contributes no loads or stores to the trace.
use super::code::*;
use super::trace::*;
use super::*;
use crate::model_proofs::operational_state::*;
use verikernel_model::launch::CmpOp;
use verikernel_model::machine::*;

verus! {

pub proof fn compare(a: Run, dst: u32, cmp: CmpOp, x: u32, y: u32) -> (b: Run)
    requires
        a.valid(),
        a.has(Op::Compare(dst, cmp, x, y)),
        dst < a.s().p.len(),
        a.r(x, a.val(x)),
        a.r(y, a.val(y)),
    ensures
        b.silent(a, spec_set_p(a.s(), dst, spec_cmp(cmp, a.val(x), a.val(y)))),
{
    transport(a, spec_set_p(a.s(), dst, spec_cmp(cmp, a.val(x), a.val(y))))
}

pub proof fn limit(a: Run, dst: u32, cmp: CmpOp, x: u32, k: u32) -> (b: Run)
    requires
        a.valid(),
        a.has(Op::Limit(dst, cmp, x, k)),
        dst < a.s().p.len(),
        a.r(x, a.val(x)),
    ensures
        b.silent(a, spec_set_p(a.s(), dst, spec_cmp(cmp, a.val(x), k as int))),
{
    transport(a, spec_set_p(a.s(), dst, spec_cmp(cmp, a.val(x), k as int)))
}

pub proof fn shift(a: Run, dst: u32, x: u32, k: u32) -> (b: Run)
    requires
        a.valid(),
        a.has(Op::Shift(dst, x, k)),
        dst < a.s().r.len(),
        a.r(x, a.val(x)),
    ensures
        b.silent(a, spec_set_r(a.s(), dst, spec_shr_u32(a.val(x), k))),
{
    transport(a, spec_set_r(a.s(), dst, spec_shr_u32(a.val(x), k)))
}

pub proof fn mask(a: Run, dst: u32, x: u32, k: u32) -> (b: Run)
    requires
        a.valid(),
        a.has(Op::Mask(dst, x, k)),
        dst < a.s().r.len(),
        a.r(x, a.val(x)),
    ensures
        b.silent(a, spec_set_r(a.s(), dst, spec_and_b32(a.val(x), k))),
{
    transport(a, spec_set_r(a.s(), dst, spec_and_b32(a.val(x), k)))
}

proof fn resolve(lines: Seq<FlatPtxLine>, id: u32, pc: nat)
    requires
        spec_labels_unique(lines),
        at(lines, pc as int, Op::Label(id)),
    ensures
        spec_find_label(lines, id) == Some(pc),
{
    lemma_find_label_from_complete(lines, id, 0, pc);
    let found = spec_find_label(lines, id)->Some_0;
    lemma_find_label_sound(lines, id, found);
    if found < pc || pc < found {
        assert(lines[found as int] == lines[pc as int]);
    }
}

pub proof fn label(a: Run, id: u32) -> (b: Run)
    requires
        a.valid(),
        a.has(Op::Label(id)),
    ensures
        b.silent(a, a.s()),
{
    transport(a, a.s())
}

pub proof fn jump(a: Run, id: u32, pc: nat) -> (b: Run)
    requires
        a.valid(),
        a.has(Op::Jump(id)),
        spec_labels_unique(a.lines()),
        at(a.lines(), pc as int, Op::Label(id)),
    ensures
        b.after(a, 1),
        b.s() == spec_with_pc(a.s(), pc),
        b.v() == a.v(),
        b.ev() == a.ev(),
{
    resolve(a.lines(), id, pc);
    commit(a, spec_with_pc(a.s(), pc), a.v(), a.ev())
}

pub proof fn test(a: Run, p: u32, neg: bool, id: u32, pc: nat) -> (b: Run)
    requires
        a.valid(),
        a.has(Op::Test(p, neg, id)),
        spec_labels_unique(a.lines()),
        at(a.lines(), pc as int, Op::Label(id)),
        p < a.s().p.len(),
        a.s().p[p as int] is Some,
    ensures
        b.after(a, 1),
        b.v() == a.v(),
        b.ev() == a.ev(),
        b.s() == spec_with_pc(
            a.s(),
            if a.s().p[p as int] == Some(neg) {
                a.pc() + 1
            } else {
                pc
            },
        ),
{
    resolve(a.lines(), id, pc);
    commit(
        a,
        spec_with_pc(
            a.s(),
            if a.s().p[p as int] == Some(neg) {
                a.pc() + 1
            } else {
                pc
            },
        ),
        a.v(),
        a.ev(),
    )
}

} // verus!
