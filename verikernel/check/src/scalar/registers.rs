//! F32 registers track both the ideal data flow and every allowed physical result.
use super::float::*;
use verikernel_model::hardware::scalar::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::operational::{scalar::*, *};
use verimath_check::graph::formula::*;
use verimath_check::numerics::affine::{self, Cell};
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::Storage;
use vstd::prelude::*;

verus! {

pub open spec fn uninitialized(n: u32) -> Seq<Option<Float>> {
    Seq::new(n as nat, |_: int| None)
}

pub fn empty(n: u32) -> (bank: Vec<Option<Float>>)
    ensures
        bank@ == uninitialized(n),
{
    let mut bank = Vec::with_capacity(n as usize);
    while bank.len() < n as usize
        invariant
            bank.len() <= n,
            forall|i: int| 0 <= i < bank.len() ==> #[trigger] bank@[i] == None,
        decreases n - bank.len(),
    {
        bank.push(None);
    }
    assert(bank@ =~= uninitialized(n));
    bank
}

pub fn read(bank: &Vec<Option<Float>>, reg: RegF32) -> (out: Option<Float>)
    ensures
        out is Some ==> reg.id < bank@.len() && bank@[reg.id as int] == out,
{
    if (reg.id as usize) < bank.len() {
        bank[reg.id as usize]
    } else {
        None
    }
}

pub fn put(bank: &mut Vec<Option<Float>>, reg: RegF32, f: Float) -> (ok: bool)
    ensures
        ok <==> reg.id < old(bank)@.len(),
        ok ==> final(bank)@ == old(bank)@.update(reg.id as int, Some(f)),
        !ok ==> final(bank)@ == old(bank)@,
{
    if reg.id as usize >= bank.len() {
        return false;
    }
    bank.set(reg.id as usize, Some(f));
    true
}

pub open spec fn represented(
    bank: Seq<Option<Float>>,
    inp: &InputState,
    pre: ThreadState,
    v: IdealValues,
) -> bool {
    &&& bank.len() == pre.f.len()
    &&& forall|id: u32|
        id < bank.len() ==> match #[trigger] bank[id as int] {
            None => pre.f[id as int] == None,
            Some(f) => {
                let reg = RegF32 { id };
                &&& spec_current_f(pre, reg) is Ok
                &&& models(f, old_at(inp), spec_current_f(pre, reg)->Ok_0, ideal_reg(pre, v, reg))
            },
        }
}

pub proof fn lemma_empty(
    bank: Seq<Option<Float>>,
    inp: &InputState,
    pre: ThreadState,
    v: IdealValues,
    n: u32,
)
    requires
        bank == uninitialized(n),
        pre.f == spec_uninit_ints(n),
    ensures
        represented(bank, inp, pre, v),
{
}

pub proof fn lemma_read(
    bank: Seq<Option<Float>>,
    inp: &InputState,
    pre: ThreadState,
    v: IdealValues,
    reg: RegF32,
    f: Float,
)
    requires
        represented(bank, inp, pre, v),
        reg.id < bank.len(),
        bank[reg.id as int] == Some(f),
    ensures
        spec_current_f(pre, reg) is Ok,
        models(f, old_at(inp), spec_current_f(pre, reg)->Ok_0, ideal_reg(pre, v, reg)),
{
}

pub proof fn lemma_frame(
    bank: Seq<Option<Float>>,
    inp: &InputState,
    pre: ThreadState,
    v: IdealValues,
    post: ThreadState,
    u: IdealValues,
)
    requires
        represented(bank, inp, pre, v),
        post.f == pre.f,
        u.regs == v.regs,
    ensures
        represented(bank, inp, post, u),
{
}

/// Only the destination's override may change. In particular a load can clear
/// a stale arithmetic override even when it writes the same physical bits.
pub proof fn lemma_put(
    bank: Seq<Option<Float>>,
    inp: &InputState,
    pre: ThreadState,
    v: IdealValues,
    post: ThreadState,
    u: IdealValues,
    reg: RegF32,
    f: Float,
    word: int,
)
    requires
        represented(bank, inp, pre, v),
        reg.id < bank.len(),
        post.f == pre.f.update(reg.id as int, Some(word)),
        forall|id: u32| id != reg.id ==> #[trigger] u.regs.get(id) == v.regs.get(id),
        models(f, old_at(inp), word, ideal_reg(post, u, reg)),
    ensures
        represented(bank.update(reg.id as int, Some(f)), inp, post, u),
{
}

spec fn initialized(bank: Seq<Option<Float>>, reg: RegF32) -> bool {
    reg.id < bank.len() && bank[reg.id as int] is Some
}

spec fn writes(before: Seq<Option<Float>>, after: Seq<Option<Float>>, dst: RegF32) -> bool {
    &&& dst.id < before.len()
    &&& initialized(after, dst)
    &&& after == before.update(dst.id as int, after[dst.id as int])
}

pub closed spec fn transfer(
    before: Seq<Option<Float>>,
    after: Seq<Option<Float>>,
    inst: KernelInst,
) -> bool {
    match inst {
        KernelInst::MovF32 { dst_f, src_f32 } => {
            &&& writes(before, after, dst_f)
            &&& match src_f32 {
                F32Operand::Reg { reg } => initialized(before, reg) && after[dst_f.id as int]
                    == before[reg.id as int],
                F32Operand::Bits { bits } => forall|at: spec_fn(Cell) -> real| #[trigger]
                    models(
                        after[dst_f.id as int]->Some_0,
                        at,
                        bits as int,
                        Some(Storage::F32.decode(bits as int)),
                    ),
            }
        },
        KernelInst::FmaRnF32 { dst_f, a_f, b_f, c_f } => {
            &&& writes(before, after, dst_f)
            &&& initialized(before, a_f) && initialized(before, b_f) && initialized(before, c_f)
            &&& fma_correct(
                before[a_f.id as int]->Some_0,
                before[b_f.id as int]->Some_0,
                before[c_f.id as int]->Some_0,
                after[dst_f.id as int]->Some_0,
            )
        },
        _ => false,
    }
}

/// All operands are read from the old bank, including aliased sources and destinations.
pub fn step(bank: &mut Vec<Option<Float>>, inst: &KernelInst) -> (ok: bool)
    ensures
        ok ==> transfer(old(bank)@, final(bank)@, *inst),
{
    let (dst, result) = match inst {
        KernelInst::MovF32 { dst_f, src_f32 } => (
            *dst_f,
            match src_f32 {
                F32Operand::Reg { reg } => read(bank, *reg),
                F32Operand::Bits { bits } => immediate(*bits),
            },
        ),
        KernelInst::FmaRnF32 { dst_f, a_f, b_f, c_f } => {
            let Some(a) = read(bank, *a_f) else {
                return false;
            };
            let Some(b) = read(bank, *b_f) else {
                return false;
            };
            let Some(c) = read(bank, *c_f) else {
                return false;
            };
            (*dst_f, fma(a, b, c))
        },
        _ => return false,
    };
    let Some(f) = result else {
        return false;
    };
    put(bank, dst, f)
}

// Nonemptiness ensures progress for any request. Membership then bounds the
// actual chosen word, not just the witness of nonemptiness.
proof fn lemma_fma_word(
    before: Seq<Option<Float>>,
    after: Seq<Option<Float>>,
    inp: &InputState,
    ctx: ThreadContext,
    pre: ThreadState,
    v: IdealValues,
    dst_f: RegF32,
    a_f: RegF32,
    b_f: RegF32,
    c_f: RegF32,
)
    requires
        represented(before, inp, pre, v),
        transfer(before, after, KernelInst::FmaRnF32 { dst_f, a_f, b_f, c_f }),
    ensures
        ({
            let inst = KernelInst::FmaRnF32 { dst_f, a_f, b_f, c_f };
            let word = spec_scalar_word(inst, ctx, pre);
            let r = after[dst_f.id as int]->Some_0;
            let exact = Some(affine::eval(r.ideal, old_at(inp)));
            &&& word is Ok
            &&& models(r, old_at(inp), word->Ok_0, exact)
            &&& ideal_transfer(inst, pre, v) == Some(write_ideal_reg(v, dst_f, exact))
        }),
{
    let a = before[a_f.id as int]->Some_0;
    let b = before[b_f.id as int]->Some_0;
    let c = before[c_f.id as int]->Some_0;
    lemma_read(before, inp, pre, v, a_f, a);
    lemma_read(before, inp, pre, v, b_f, b);
    lemma_read(before, inp, pre, v, c_f, c);
    let result = fma_rn_f32(
        ctx.target_arch,
        spec_current_f(pre, a_f)->Ok_0,
        spec_current_f(pre, b_f)->Ok_0,
        spec_current_f(pre, c_f)->Ok_0,
    );
    assert(exists|word: int| result.allows(word));
    lemma_resolve_scalar(result, (ctx.scalar_choices)(pre.scalar_ordinal));
    reveal(spec_scalar_result);
}

pub proof fn lemma_next(
    before: Seq<Option<Float>>,
    after: Seq<Option<Float>>,
    inst: KernelInst,
    inp: &InputState,
    ctx: ThreadContext,
    pre: ThreadState,
    v: IdealValues,
    lines: Seq<FlatPtxLine>,
    index: nat,
)
    requires
        represented(before, inp, pre, v),
        transfer(before, after, inst),
        pre.pc < lines.len(),
        lines[pre.pc as int] == (FlatPtxLine::Inst { inst }),
    ensures
        spec_step(lines, ctx, pre) is Next,
        spec_step_mem_event(lines, ctx, pre, index) == None,
        ideal_step(lines, ctx, pre, v) is Some,
        ({
            let post = spec_step(lines, ctx, pre)->Next_0;
            let u = ideal_step(lines, ctx, pre, v)->Some_0;
            &&& represented(after, inp, post, u)
            &&& post.pc == pre.pc + 1
            &&& post.r == pre.r && post.rd == pre.rd && post.p == pre.p && post.mem == pre.mem
            &&& u.words == v.words
        }),
{
    let (dst, word) = match inst {
        KernelInst::MovF32 { dst_f, src_f32 } => {
            let f = after[dst_f.id as int]->Some_0;
            match src_f32 {
                F32Operand::Reg { reg } => lemma_read(before, inp, pre, v, reg, f),
                F32Operand::Bits { bits } => {
                    assert(models(
                        f,
                        old_at(inp),
                        bits as int,
                        Some(Storage::F32.decode(bits as int)),
                    ));
                },
            }
            (dst_f, spec_read_f32_operand(src_f32, pre.f)->Ok_0)
        },
        KernelInst::FmaRnF32 { dst_f, a_f, b_f, c_f } => {
            lemma_fma_word(before, after, inp, ctx, pre, v, dst_f, a_f, b_f, c_f);
            lemma_scalar_step(lines, ctx, pre, inst, dst_f, index);
            (dst_f, spec_scalar_word(inst, ctx, pre)->Ok_0)
        },
        _ => return,
    };
    let post = spec_step(lines, ctx, pre)->Next_0;
    let u = ideal_step(lines, ctx, pre, v)->Some_0;
    lemma_put(before, inp, pre, v, post, u, dst, after[dst.id as int]->Some_0, word);
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;
    use verikernel_model::ir::KernelInst::*;
    use verimath_check::numerics::{exact, CoreDy};

    const X: RegF32 = RegF32 { id: 0 };
    const Y: RegF32 = RegF32 { id: 1 };
    const Z: RegF32 = RegF32 { id: 2 };

    fn mov(dst_f: RegF32, bits: u32) -> KernelInst {
        MovF32 {
            dst_f,
            src_f32: F32Operand::Bits { bits },
        }
    }

    #[test]
    fn copying_an_in_place_fma_survives_source_replacement() {
        let mut bank = empty(3);
        let x = input(
            Cell {
                buffer: 0,
                index: 1,
            },
            None,
        );
        assert!(put(&mut bank, X, x));
        assert!(step(&mut bank, &mov(Y, 0x3f800000)));
        assert!(step(&mut bank, &mov(Z, 0x33800000)));
        let half = read(&bank, Z).unwrap();
        assert!(step(
            &mut bank,
            &FmaRnF32 {
                dst_f: X,
                a_f: X,
                b_f: Y,
                c_f: Z
            }
        ));
        assert!(step(
            &mut bank,
            &MovF32 {
                dst_f: Z,
                src_f32: F32Operand::Reg { reg: X }
            }
        ));
        assert!(step(&mut bank, &mov(X, 0x80000000)));
        let copy = read(&bank, Z).unwrap();
        assert!(affine::equivalent(
            copy.ideal,
            affine::add(x.ideal, half.ideal).unwrap()
        ));
        assert_eq!(exact::cmp(copy.error, CoreDy { m: 1, e: -24 }), 0);
        let zero = read(&bank, X).unwrap();
        assert!(zero.ideal.variable.is_none());
        assert_eq!(zero.ideal.bias.m, 0);
        assert_eq!(zero.error.m, 0);
    }

    #[test]
    fn all_sources_can_alias_the_destination_but_must_be_modeled() {
        let mut bank = empty(1);
        let op = FmaRnF32 {
            dst_f: X,
            a_f: X,
            b_f: X,
            c_f: X,
        };
        assert!(!step(&mut bank, &op));
        assert!(!step(&mut bank, &mov(X, 0x7fc00000)));
        assert!(!step(&mut bank, &mov(Y, 0x3f800000)));
        assert!(!step(
            &mut bank,
            &MovF32 {
                dst_f: X,
                src_f32: F32Operand::Reg { reg: Y }
            }
        ));
        assert!(step(&mut bank, &mov(X, 0x3f800000)));
        assert!(step(&mut bank, &op));
        assert!(affine::equivalent(
            read(&bank, X).unwrap().ideal,
            immediate(0x40000000).unwrap().ideal
        ));
        assert!(put(
            &mut bank,
            X,
            input(
                Cell {
                    buffer: 0,
                    index: 0
                },
                None
            )
        ));
        assert!(!step(&mut bank, &op));
    }
}
