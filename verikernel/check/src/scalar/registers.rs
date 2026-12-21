//! F32 registers track both the ideal data flow and every allowed physical result.
use super::address;
use super::float::{sfu as constant_sfu, symbolic::*, *};
use super::image::coordinate::*;
use crate::model_proofs::operational::scalar::*;
use verikernel_model::hardware::scalar::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::operational::{scalar::*, *};
use verimath_check::graph::formula::*;
use verimath_check::numerics::affine::{self, Cell};
use verimath_model::analysis::Cut;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::{OpSpec, Storage};
use vstd::prelude::*;

mod maximum;
mod rounded;
mod special;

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
    original: spec_fn(Cell) -> real,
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
                &&& models(f, original, spec_current_f(pre, reg)->Ok_0, ideal_reg(pre, v, reg))
            },
        }
}

pub proof fn lemma_empty(
    bank: Seq<Option<Float>>,
    original: spec_fn(Cell) -> real,
    pre: ThreadState,
    v: IdealValues,
    n: u32,
)
    requires
        bank == uninitialized(n),
        pre.f == spec_uninit_ints(n),
    ensures
        represented(bank, original, pre, v),
{
}

pub proof fn lemma_read(
    bank: Seq<Option<Float>>,
    original: spec_fn(Cell) -> real,
    pre: ThreadState,
    v: IdealValues,
    reg: RegF32,
    f: Float,
)
    requires
        represented(bank, original, pre, v),
        reg.id < bank.len(),
        bank[reg.id as int] == Some(f),
    ensures
        spec_current_f(pre, reg) is Ok,
        models(f, original, spec_current_f(pre, reg)->Ok_0, ideal_reg(pre, v, reg)),
{
}

pub proof fn lemma_frame(
    bank: Seq<Option<Float>>,
    original: spec_fn(Cell) -> real,
    pre: ThreadState,
    v: IdealValues,
    post: ThreadState,
    u: IdealValues,
)
    requires
        represented(bank, original, pre, v),
        post.f == pre.f,
        u.regs == v.regs,
    ensures
        represented(bank, original, post, u),
{
}

/// Only the destination's override may change. In particular a load can clear
/// a stale arithmetic override even when it writes the same physical bits.
pub proof fn lemma_put(
    bank: Seq<Option<Float>>,
    original: spec_fn(Cell) -> real,
    pre: ThreadState,
    v: IdealValues,
    post: ThreadState,
    u: IdealValues,
    reg: RegF32,
    f: Float,
    word: int,
)
    requires
        represented(bank, original, pre, v),
        reg.id < bank.len(),
        post.f == pre.f.update(reg.id as int, Some(word)),
        forall|id: u32| id != reg.id ==> #[trigger] u.regs.get(id) == v.regs.get(id),
        models(f, original, word, ideal_reg(post, u, reg)),
    ensures
        represented(bank.update(reg.id as int, Some(f)), original, post, u),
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

// Both register sources and literal operands refer to the pre-instruction value.
spec fn copied(bank: Seq<Option<Float>>, src: F32Operand, x: Float) -> bool {
    match src {
        F32Operand::Reg { reg } => reg.id < bank.len() && bank[reg.id as int] == Some(x),
        F32Operand::Rounded { .. } => false,
        F32Operand::Bits { bits } => forall|at: spec_fn(Cell) -> real| #[trigger]
            models(x, at, bits as int, Some(Cut::point(Storage::F32.decode(bits as int)))),
    }
}

fn operand(bank: &Vec<Option<Float>>, src: &F32Operand) -> (out: Option<Float>)
    ensures
        out is Some ==> copied(bank@, *src, out->Some_0),
{
    match src {
        F32Operand::Reg { reg } => read(bank, *reg),
        F32Operand::Bits { bits } => immediate(*bits),
        // This affine representation can lift point values only. Never
        // substitute the decoded word for a rounded mathematical constant.
        F32Operand::Rounded { .. } => None,
    }
}

proof fn lemma_operand(
    bank: Seq<Option<Float>>,
    original: spec_fn(Cell) -> real,
    pre: ThreadState,
    v: IdealValues,
    src: F32Operand,
    x: Float,
)
    requires
        represented(bank, original, pre, v),
        copied(bank, src, x),
    ensures
        spec_read_f32_operand(src, pre.f) is Ok,
        models(
            x,
            original,
            spec_read_f32_operand(src, pre.f)->Ok_0,
            ideal_f32(spec_read_f32_operand(src, pre.f)->Ok_0, operand_override(v, src)),
        ),
{
    match src {
        F32Operand::Reg { reg } => lemma_read(bank, original, pre, v, reg, x),
        F32Operand::Rounded { .. } => {},
        F32Operand::Bits { bits } => {
            assert(models(
                x,
                original,
                bits as int,
                Some(Cut::point(Storage::F32.decode(bits as int))),
            ));
        },
    }
}

pub(in crate::scalar) closed spec fn transfer_pred(
    pred_val: Option<bool>,
    before: Seq<Option<Float>>,
    after: Seq<Option<Float>>,
    inst: KernelInst,
) -> bool {
    match inst {
        KernelInst::MovF32 { dst_f, src_f32 } => {
            &&& writes(before, after, dst_f)
            &&& copied(before, src_f32, after[dst_f.id as int]->Some_0)
        },
        KernelInst::SelpF32 { dst_f, a_f32, b_f, .. } => {
            &&& pred_val is Some
            &&& writes(before, after, dst_f)
            &&& initialized(before, b_f)
            &&& match a_f32 {
                F32Operand::Reg { reg } => initialized(before, reg),
                F32Operand::Bits { .. } | F32Operand::Rounded { .. } => true,
            }
            &&& if pred_val->Some_0 {
                copied(before, a_f32, after[dst_f.id as int]->Some_0)
            } else {
                after[dst_f.id as int] == before[b_f.id as int]
            }
        },
        KernelInst::MaxF32 { dst_f, lhs_f, rhs_f } => {
            &&& writes(before, after, dst_f)
            &&& initialized(before, lhs_f)
            &&& initialized(before, rhs_f)
            &&& maximum::correct(
                before[lhs_f.id as int]->Some_0,
                before[rhs_f.id as int]->Some_0,
                after[dst_f.id as int]->Some_0,
            )
        },
        KernelInst::Ex2ApproxF32 { dst_f, src_f, ftz: true }
        | KernelInst::RcpApproxFtzF32 { dst_f, src_f } => {
            &&& writes(before, after, dst_f)
            &&& initialized(before, src_f)
            &&& constant_sfu::correct(
                before[src_f.id as int]->Some_0,
                after[dst_f.id as int]->Some_0,
                inst is RcpApproxFtzF32,
            )
        },
        _ => rounded::transfer(before, after, inst),
    }
}

pub(in crate::scalar) proof fn lemma_selp_pred_some(
    pred_val: Option<bool>,
    before: Seq<Option<Float>>,
    after: Seq<Option<Float>>,
    inst: KernelInst,
)
    requires
        transfer_pred(pred_val, before, after, inst),
        inst is SelpF32,
    ensures
        pred_val is Some,
{
}

pub closed spec fn transfer(
    addr: &address::AddrBank,
    before: Seq<Option<Float>>,
    after: Seq<Option<Float>>,
    inst: KernelInst,
) -> bool {
    transfer_pred(
        match inst {
            KernelInst::SelpF32 { pred, .. } => address::predicate_value(addr, pred),
            _ => None,
        },
        before,
        after,
        inst,
    )
}

pub(in crate::scalar) open spec fn pred_of(preds: Seq<Option<bool>>, inst: KernelInst) -> Option<
    bool,
> {
    match inst {
        KernelInst::SelpF32 { pred, .. } => if pred.id < preds.len() {
            preds[pred.id as int]
        } else {
            None
        },
        _ => None,
    }
}

fn sym_read(bank: &Vec<Option<SymFloat>>, reg: RegF32) -> (out: Option<SymFloat>)
    ensures
        out is Some ==> reg.id < bank@.len() && bank@[reg.id as int] == out,
{
    if (reg.id as usize) < bank.len() {
        bank[reg.id as usize]
    } else {
        None
    }
}

fn sym_operand(bank: &Vec<Option<SymFloat>>, src: &F32Operand) -> (out: Option<SymFloat>)
    ensures
        out is Some ==> forall|t: u32| #[trigger]
            copied(sym_bank(bank@, t), *src, out->Some_0.at(t)),
{
    match src {
        F32Operand::Reg { reg } => sym_read(bank, *reg),
        F32Operand::Bits { bits } => sym_immediate(*bits),
        F32Operand::Rounded { .. } => None,
    }
}

/// Symbolic F32 transfer over all grid threads `t` simultaneously.
pub(in crate::scalar) fn sym_step(
    preds: &Vec<Option<bool>>,
    bank: &mut Vec<Option<SymFloat>>,
    inst: &KernelInst,
) -> (ok: bool)
    ensures
        ok ==> forall|t: u32| #[trigger]
            transfer_pred(
                pred_of(preds@, *inst),
                sym_bank(old(bank)@, t),
                sym_bank(final(bank)@, t),
                *inst,
            ),
        !ok ==> final(bank)@ == old(bank)@,
{
    match inst {
        KernelInst::MovF32 { dst_f, src_f32 } => {
            let Some(f) = sym_operand(bank, src_f32) else { return false };
            if dst_f.id as usize >= bank.len() {
                return false;
            }
            let ghost before = bank@;
            bank.set(dst_f.id as usize, Some(f));
            proof {
                assert forall|t: u32| #[trigger]
                    transfer_pred(
                        pred_of(preds@, *inst),
                        sym_bank(before, t),
                        sym_bank(bank@, t),
                        *inst,
                    ) by {
                    assert(sym_bank(bank@, t) =~= sym_bank(before, t).update(
                        dst_f.id as int,
                        Some(f.at(t)),
                    ));
                    assert(copied(sym_bank(before, t), *src_f32, f.at(t)));
                }
            }
            true
        },
        KernelInst::SelpF32 { dst_f, a_f32, b_f, pred } => {
            if (pred.id as usize) >= preds.len() || dst_f.id as usize >= bank.len() {
                return false;
            }
            let Some(bit) = preds[pred.id as usize] else { return false };
            let Some(a) = sym_operand(bank, a_f32) else { return false };
            let Some(b) = sym_read(bank, *b_f) else { return false };
            let f = if bit {
                a
            } else {
                b
            };
            let ghost before = bank@;
            bank.set(dst_f.id as usize, Some(f));
            proof {
                assert forall|t: u32| #[trigger]
                    transfer_pred(
                        pred_of(preds@, *inst),
                        sym_bank(before, t),
                        sym_bank(bank@, t),
                        *inst,
                    ) by {
                    assert(sym_bank(bank@, t) =~= sym_bank(before, t).update(
                        dst_f.id as int,
                        Some(f.at(t)),
                    ));
                    assert(copied(sym_bank(before, t), *a_f32, a.at(t)));
                    if let F32Operand::Reg { reg } = *a_f32 {
                        assert(initialized(sym_bank(before, t), reg));
                    }
                    assert(initialized(sym_bank(before, t), *b_f));
                }
            }
            true
        },
        KernelInst::MaxF32 { dst_f, lhs_f, rhs_f } => {
            let Some(a) = sym_read(bank, *lhs_f) else { return false };
            let Some(b) = sym_read(bank, *rhs_f) else { return false };
            let Some(f) = maximum::evaluate_sym(a, b) else { return false };
            if dst_f.id as usize >= bank.len() {
                return false;
            }
            let ghost before = bank@;
            bank.set(dst_f.id as usize, Some(f));
            proof {
                assert forall|t: u32| #[trigger]
                    transfer_pred(
                        pred_of(preds@, *inst),
                        sym_bank(before, t),
                        sym_bank(bank@, t),
                        *inst,
                    ) by {
                    assert(sym_bank(bank@, t) =~= sym_bank(before, t).update(
                        dst_f.id as int,
                        Some(f.at(t)),
                    ));
                    assert(maximum::correct(a.at(t), b.at(t), f.at(t)));
                }
            }
            true
        },
        KernelInst::Ex2ApproxF32 { dst_f, src_f, ftz: true }
        | KernelInst::RcpApproxFtzF32 { dst_f, src_f } => {
            let Some(a) = sym_read(bank, *src_f) else { return false };
            let Some(f) = sym_sfu(a, matches!(inst, KernelInst::RcpApproxFtzF32 { .. })) else {
                return false;
            };
            if dst_f.id as usize >= bank.len() {
                return false;
            }
            let ghost before = bank@;
            bank.set(dst_f.id as usize, Some(f));
            proof {
                assert forall|t: u32| #[trigger]
                    transfer_pred(
                        pred_of(preds@, *inst),
                        sym_bank(before, t),
                        sym_bank(bank@, t),
                        *inst,
                    ) by {
                    assert(sym_bank(bank@, t) =~= sym_bank(before, t).update(
                        dst_f.id as int,
                        Some(f.at(t)),
                    ));
                    assert(constant_sfu::correct(a.at(t), f.at(t), *inst is RcpApproxFtzF32));
                }
            }
            true
        },
        KernelInst::FmaRnF32 { dst_f, a_f, b_f, c_f } => {
            let Some(a) = sym_read(bank, *a_f) else { return false };
            let Some(b) = sym_read(bank, *b_f) else { return false };
            let Some(c) = sym_read(bank, *c_f) else { return false };
            let Some(r) = sym_fma(a, b, c) else { return false };
            if dst_f.id as usize >= bank.len() {
                return false;
            }
            let ghost before = bank@;
            bank.set(dst_f.id as usize, Some(r));
            proof {
                assert forall|t: u32| #[trigger]
                    transfer_pred(
                        pred_of(preds@, *inst),
                        sym_bank(before, t),
                        sym_bank(bank@, t),
                        *inst,
                    ) by {
                    assert(sym_bank(bank@, t) =~= sym_bank(before, t).update(
                        dst_f.id as int,
                        Some(r.at(t)),
                    ));
                    rounded::lemma_transfer_intro(
                        sym_bank(before, t),
                        sym_bank(bank@, t),
                        *inst,
                        a.at(t),
                        b.at(t),
                        c.at(t),
                        r.at(t),
                    );
                }
            }
            true
        },
        KernelInst::AddRnF32 { dst_f, lhs_f, rhs_f32 } => {
            let Some(a) = sym_read(bank, *lhs_f) else { return false };
            let Some(b) = sym_immediate(0x3f800000) else { return false };
            let Some(c) = sym_operand(bank, rhs_f32) else { return false };
            let Some(r) = sym_fma(a, b, c) else { return false };
            if dst_f.id as usize >= bank.len() {
                return false;
            }
            let ghost before = bank@;
            bank.set(dst_f.id as usize, Some(r));
            proof {
                assert forall|t: u32| #[trigger]
                    transfer_pred(
                        pred_of(preds@, *inst),
                        sym_bank(before, t),
                        sym_bank(bank@, t),
                        *inst,
                    ) by {
                    assert(sym_bank(bank@, t) =~= sym_bank(before, t).update(
                        dst_f.id as int,
                        Some(r.at(t)),
                    ));
                    rounded::lemma_transfer_intro(
                        sym_bank(before, t),
                        sym_bank(bank@, t),
                        *inst,
                        a.at(t),
                        b.at(t),
                        c.at(t),
                        r.at(t),
                    );
                }
            }
            true
        },
        KernelInst::SubRnF32 { dst_f, lhs_f, rhs_f } => {
            let Some(a) = sym_read(bank, *rhs_f) else { return false };
            let Some(b) = sym_immediate(0xbf800000) else { return false };
            let Some(c) = sym_read(bank, *lhs_f) else { return false };
            let Some(r) = sym_fma(a, b, c) else { return false };
            if dst_f.id as usize >= bank.len() {
                return false;
            }
            let ghost before = bank@;
            bank.set(dst_f.id as usize, Some(r));
            proof {
                assert forall|t: u32| #[trigger]
                    transfer_pred(
                        pred_of(preds@, *inst),
                        sym_bank(before, t),
                        sym_bank(bank@, t),
                        *inst,
                    ) by {
                    assert(sym_bank(bank@, t) =~= sym_bank(before, t).update(
                        dst_f.id as int,
                        Some(r.at(t)),
                    ));
                    rounded::lemma_transfer_intro(
                        sym_bank(before, t),
                        sym_bank(bank@, t),
                        *inst,
                        a.at(t),
                        b.at(t),
                        c.at(t),
                        r.at(t),
                    );
                }
            }
            true
        },
        KernelInst::MulRnF32 { dst_f, lhs_f, rhs_f32 } => {
            let Some(a) = sym_read(bank, *lhs_f) else { return false };
            let Some(b) = sym_operand(bank, rhs_f32) else { return false };
            let Some(c) = sym_immediate(0x80000000) else { return false };
            let Some(r) = sym_fma(a, b, c) else { return false };
            if dst_f.id as usize >= bank.len() {
                return false;
            }
            let ghost before = bank@;
            bank.set(dst_f.id as usize, Some(r));
            proof {
                assert forall|t: u32| #[trigger]
                    transfer_pred(
                        pred_of(preds@, *inst),
                        sym_bank(before, t),
                        sym_bank(bank@, t),
                        *inst,
                    ) by {
                    assert(sym_bank(bank@, t) =~= sym_bank(before, t).update(
                        dst_f.id as int,
                        Some(r.at(t)),
                    ));
                    rounded::lemma_transfer_intro(
                        sym_bank(before, t),
                        sym_bank(bank@, t),
                        *inst,
                        a.at(t),
                        b.at(t),
                        c.at(t),
                        r.at(t),
                    );
                }
            }
            true
        },
        _ => false,
    }
}

/// All operands are read from the old bank, including aliased sources and destinations.
pub fn step(addr: &address::AddrBank, bank: &mut Vec<Option<Float>>, inst: &KernelInst) -> (ok:
    bool)
    ensures
        ok ==> transfer(addr, old(bank)@, final(bank)@, *inst),
{
    let (dst, result) = match inst {
        KernelInst::MovF32 { dst_f, src_f32 } => (*dst_f, operand(bank, src_f32)),
        KernelInst::SelpF32 { dst_f, a_f32, b_f, pred } => {
            let Some(bit) = address::predicate(addr, *pred) else {
                return false;
            };
            let Some(a) = operand(bank, a_f32) else {
                return false;
            };
            let Some(b) = read(bank, *b_f) else {
                return false;
            };
            (
                *dst_f,
                Some(
                    if bit {
                        a
                    } else {
                        b
                    },
                ),
            )
        },
        KernelInst::MaxF32 { dst_f, lhs_f, rhs_f } => {
            let Some(a) = read(bank, *lhs_f) else {
                return false;
            };
            let Some(b) = read(bank, *rhs_f) else {
                return false;
            };
            (*dst_f, maximum::evaluate(a, b))
        },
        KernelInst::Ex2ApproxF32 { dst_f, src_f, ftz: true }
        | KernelInst::RcpApproxFtzF32 { dst_f, src_f } => {
            let Some(a) = read(bank, *src_f) else {
                return false;
            };
            (*dst_f, constant_sfu::evaluate(a, matches!(inst, KernelInst::RcpApproxFtzF32 { .. })))
        },
        _ => return rounded::step(bank, inst),
    };
    let Some(f) = result else {
        return false;
    };
    put(bank, dst, f)
}

pub(in crate::scalar) proof fn lemma_next_pred(
    s: &OpSpec,
    pred_val: Option<bool>,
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
        represented(before, old_at(s, inp), pre, v),
        transfer_pred(pred_val, before, after, inst),
        match inst {
            KernelInst::SelpF32 { pred, .. } => pred_val is Some && spec_current_p(pre, pred) == Ok(
                pred_val->Some_0,
            ),
            _ => true,
        },
        pre.pc < lines.len(),
        lines[pre.pc as int] == (FlatPtxLine::Inst { inst }),
    ensures
        spec_step(lines, ctx, pre) is Next,
        spec_step_mem_event(lines, ctx, pre, index) == None,
        ideal_step(lines, ctx, pre, v) is Some,
        ({
            let post = spec_step(lines, ctx, pre)->Next_0;
            let u = ideal_step(lines, ctx, pre, v)->Some_0;
            &&& represented(after, old_at(s, inp), post, u)
            &&& post.pc == pre.pc + 1
            &&& post.h == pre.h
            &&& post.r == pre.r && post.rd == pre.rd && post.p == pre.p && post.mem == pre.mem
            &&& u.words == v.words
        }),
{
    let (dst, word) = match inst {
        KernelInst::MovF32 { dst_f, src_f32 } => {
            lemma_operand(before, old_at(s, inp), pre, v, src_f32, after[dst_f.id as int]->Some_0);
            (dst_f, spec_read_f32_operand(src_f32, pre.f)->Ok_0)
        },
        KernelInst::SelpF32 { dst_f, a_f32, b_f, pred } => {
            lemma_read(before, old_at(s, inp), pre, v, b_f, before[b_f.id as int]->Some_0);
            if let F32Operand::Reg { reg } = a_f32 {
                lemma_read(before, old_at(s, inp), pre, v, reg, before[reg.id as int]->Some_0);
            }
            if pred_val->Some_0 {
                lemma_operand(
                    before,
                    old_at(s, inp),
                    pre,
                    v,
                    a_f32,
                    after[dst_f.id as int]->Some_0,
                );
            }
            (dst_f, spec_eval_selp_f32(pre, a_f32, b_f, pred)->Ok_0)
        },
        KernelInst::MaxF32 { dst_f, lhs_f, rhs_f } => {
            let a = before[lhs_f.id as int]->Some_0;
            let b = before[rhs_f.id as int]->Some_0;
            lemma_read(before, old_at(s, inp), pre, v, lhs_f, a);
            lemma_read(before, old_at(s, inp), pre, v, rhs_f, b);
            maximum::lemma_word(
                a,
                b,
                after[dst_f.id as int]->Some_0,
                old_at(s, inp),
                ctx,
                pre,
                v,
                dst_f,
                lhs_f,
                rhs_f,
            );
            lemma_scalar_step(lines, ctx, pre, inst, dst_f, index);
            (dst_f, spec_scalar_word(inst, ctx, pre)->Ok_0)
        },
        KernelInst::Ex2ApproxF32 { dst_f, src_f, ftz: true }
        | KernelInst::RcpApproxFtzF32 { dst_f, src_f } => {
            let a = before[src_f.id as int]->Some_0;
            lemma_read(before, old_at(s, inp), pre, v, src_f, a);
            special::lemma_word(
                a,
                after[dst_f.id as int]->Some_0,
                old_at(s, inp),
                ctx,
                pre,
                v,
                inst,
                dst_f,
                src_f,
            );
            lemma_scalar_step(lines, ctx, pre, inst, dst_f, index);
            (dst_f, spec_scalar_word(inst, ctx, pre)->Ok_0)
        },
        _ => {
            rounded::lemma_word(before, after, old_at(s, inp), ctx, pre, v, inst);
            let dst = spec_scalar_dst(inst)->Some_0;
            lemma_scalar_step(lines, ctx, pre, inst, dst, index);
            (dst, spec_scalar_word(inst, ctx, pre)->Ok_0)
        },
    };
    let post = spec_step(lines, ctx, pre)->Next_0;
    let u = ideal_step(lines, ctx, pre, v)->Some_0;
    lemma_put(before, old_at(s, inp), pre, v, post, u, dst, after[dst.id as int]->Some_0, word);
}

pub proof fn lemma_next(
    s: &OpSpec,
    addr: &address::AddrBank,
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
        represented(before, old_at(s, inp), pre, v),
        address::represented(s, addr, ctx, pre),
        transfer(addr, before, after, inst),
        pre.pc < lines.len(),
        lines[pre.pc as int] == (FlatPtxLine::Inst { inst }),
    ensures
        spec_step(lines, ctx, pre) is Next,
        spec_step_mem_event(lines, ctx, pre, index) == None,
        ideal_step(lines, ctx, pre, v) is Some,
        ({
            let post = spec_step(lines, ctx, pre)->Next_0;
            let u = ideal_step(lines, ctx, pre, v)->Some_0;
            &&& represented(after, old_at(s, inp), post, u)
            &&& post.pc == pre.pc + 1
            &&& post.h == pre.h
            &&& post.r == pre.r && post.rd == pre.rd && post.p == pre.p && post.mem == pre.mem
            &&& u.words == v.words
        }),
{
    let pred_val = match inst {
        KernelInst::SelpF32 { pred, .. } => {
            address::lemma_predicate(s, addr, ctx, pre, pred);
            address::predicate_value(addr, pred)
        },
        _ => None,
    };
    lemma_next_pred(s, pred_val, before, after, inst, inp, ctx, pre, v, lines, index);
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
        let addr = address::empty(0, 0, 0);
        let mut bank = empty(3);
        let x = input(
            Cell {
                buffer: 0,
                index: 1,
            },
            None,
        );
        assert!(put(&mut bank, X, x));
        assert!(step(&addr, &mut bank, &mov(Y, 0x3f800000)));
        assert!(step(&addr, &mut bank, &mov(Z, 0x33800000)));
        let half = read(&bank, Z).unwrap();
        assert!(step(
            &addr,
            &mut bank,
            &FmaRnF32 {
                dst_f: X,
                a_f: X,
                b_f: Y,
                c_f: Z
            }
        ));
        assert!(step(
            &addr,
            &mut bank,
            &MovF32 {
                dst_f: Z,
                src_f32: F32Operand::Reg { reg: X }
            }
        ));
        assert!(step(&addr, &mut bank, &mov(X, 0x80000000)));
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
    fn rounded_sum_does_not_disappear_on_cancellation() {
        let addr = address::empty(0, 0, 0);
        let mut bank = empty(2);
        assert!(step(&addr, &mut bank, &mov(X, 0x3f80_0000)));
        assert!(step(
            &addr,
            &mut bank,
            &AddRnF32 {
                dst_f: Y,
                lhs_f: X,
                rhs_f32: F32Operand::Bits { bits: 0x3380_0000 },
            }
        ));
        assert!(step(
            &addr,
            &mut bank,
            &SubRnF32 {
                dst_f: X,
                lhs_f: Y,
                rhs_f: X
            }
        ));
        let r = read(&bank, X).unwrap();
        // (1 + 2^-24) - 1 is 2^-24 ideally but zero after the first RN.
        assert!(affine::equivalent(
            r.ideal,
            immediate(0x3380_0000).unwrap().ideal
        ));
        assert!(exact::cmp(r.error, CoreDy { m: 1, e: -24 }) >= 0);
        assert!(step(&addr, &mut bank, &mov(Y, 0x8000_0000)));
        assert!(step(
            &addr,
            &mut bank,
            &MulRnF32 {
                dst_f: Y,
                lhs_f: Y,
                rhs_f32: F32Operand::Bits { bits: 0x3f80_0000 },
            }
        ));
        let zero = read(&bank, Y).unwrap();
        assert_eq!((zero.ideal.bias.m, zero.error.m), (0, 0));
    }

    #[test]
    fn all_sources_can_alias_the_destination_but_must_be_modeled() {
        let addr = address::empty(0, 0, 0);
        let mut bank = empty(1);
        let op = FmaRnF32 {
            dst_f: X,
            a_f: X,
            b_f: X,
            c_f: X,
        };
        assert!(!step(&addr, &mut bank, &op));
        assert!(!step(&addr, &mut bank, &mov(X, 0x7fc00000)));
        assert!(!step(&addr, &mut bank, &mov(Y, 0x3f800000)));
        assert!(!step(
            &addr,
            &mut bank,
            &MovF32 {
                dst_f: X,
                src_f32: F32Operand::Reg { reg: Y }
            }
        ));
        assert!(step(&addr, &mut bank, &mov(X, 0x3f800000)));
        assert!(step(&addr, &mut bank, &op));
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
        assert!(!step(&addr, &mut bank, &op));
    }
}
