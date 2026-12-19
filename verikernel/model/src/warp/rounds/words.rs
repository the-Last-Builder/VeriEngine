//! Packed mathematical halves survive genuine word transport. A computed
//! integer or shared address defines a new, untyped word, even if its bits
//! happen to equal the old contents of the destination. All sources and
//! predicates are read from the old state, including in-place selection.
use super::*;
use verimath_model::analysis::Cut;

verus! {

pub type Packed = Map<(u32, int), Cut>;

pub open spec fn start() -> Seq<Packed> {
    Seq::new(32, |_: int| Map::empty())
}

/// Only an intact register copy transfers a packed value. Conversion and
/// matrix load have their own definitions and do not use this treatment.
pub open spec fn definition(inst: KernelInst, s: ThreadState) -> Option<(Reg32, Option<Reg32>)> {
    match inst {
        KernelInst::MovU32 { dst_r, src_u32 } => Some((dst_r, operand(src_u32))),
        KernelInst::SelpU32 { dst_r, a_u32, b_u32, pred } => Some(
            (
                dst_r,
                operand(
                    if spec_current_p(s, pred) == Ok(true) {
                        a_u32
                    } else {
                        b_u32
                    },
                ),
            ),
        ),
        KernelInst::LoadParamU32 { dst_r, .. }
        | KernelInst::ReadSpecial { dst_r, .. }
        | KernelInst::SmemBase { dst_r, .. }
        | KernelInst::AddU32 { dst_r, .. }
        | KernelInst::SubU32 { dst_r, .. }
        | KernelInst::MulLoU32 { dst_r, .. }
        | KernelInst::MadLoU32 { dst_r, .. }
        | KernelInst::MinU32 { dst_r, .. }
        | KernelInst::ShlB32 { dst_r, .. }
        | KernelInst::ShrU32 { dst_r, .. }
        | KernelInst::AndB32 { dst_r, .. }
        | KernelInst::XorB32 { dst_r, .. } => Some((dst_r, None)),
        _ => None,
    }
}

pub open spec fn operand(x: U32Operand) -> Option<Reg32> {
    match x {
        U32Operand::Reg { reg } => Some(reg),
        U32Operand::Imm { .. } => None,
    }
}

pub open spec fn origin(line: FlatPtxLine, s: ThreadState, id: u32) -> Option<u32> {
    if let FlatPtxLine::Inst { inst } = line {
        if let Some((d, src)) = definition(inst, s) {
            if d.id == id {
                match src {
                    Some(r) => Some(r.id),
                    None => None,
                }
            } else {
                Some(id)
            }
        } else {
            Some(id)
        }
    } else {
        Some(id)
    }
}

pub open spec fn replace(v: Packed, dst: u32, h: int, x: Option<Cut>) -> Packed {
    match x {
        Some(x) => v.insert((dst, h), x),
        None => v.remove((dst, h)),
    }
}

pub open spec fn transfer(line: FlatPtxLine, s: ThreadState, v: Packed) -> Packed {
    match line {
        FlatPtxLine::Inst { inst } => match definition(inst, s) {
            Some((d, Some(r))) => replace(
                replace(v, d.id, 0, v.get((r.id, 0))),
                d.id,
                1,
                v.get((r.id, 1)),
            ),
            Some((d, None)) => v.remove((d.id, 0)).remove((d.id, 1)),
            None => v,
        },
        _ => v,
    }
}

pub open spec fn advance(lines: Seq<FlatPtxLine>, pre: WarpState, views: Seq<Packed>) -> Seq<Packed>
    recommends
        full(pre),
        views.len() == 32,
        forall|l: int| 0 <= l < 32 ==> (#[trigger] pre.threads[l]).pc < lines.len(),
{
    Seq::new(32, |l: int| transfer(lines[pre.threads[l].pc as int], pre.threads[l], views[l]))
}

pub proof fn lemma_half(line: FlatPtxLine, s: ThreadState, v: Packed, id: u32, h: int)
    requires
        0 <= h < 2,
    ensures
        transfer(line, s, v).get((id, h)) == match origin(line, s, id) {
            Some(r) => v.get((r, h)),
            None => None,
        },
{
    assert(h == 0 || h == 1);
}

/// Every half transmitted through a successful ordinary step has exactly
/// the physical source word selected at that step. No test of post-state
/// equality is used to decide whether to preserve an old equation.
pub proof fn lemma_word_source(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    s: ThreadState,
    t: ThreadState,
    id: u32,
    r: u32,
)
    requires
        spec_step(lines, ctx, s) == StepOutcome::Next(t),
        origin(lines[s.pc as int], s, id) == Some(r),
    ensures
        spec_current_r(t, Reg32 { id }) == spec_current_r(s, Reg32 { id: r }),
{
    hide(spec_load_global_f32);
    hide(crate::operational::scalar::spec_scalar_word);
    if let FlatPtxLine::Inst { inst } = lines[s.pc as int] {
        match inst {
            KernelInst::MovU32 { dst_r, src_u32 } => {},
            KernelInst::SelpU32 { dst_r, a_u32, b_u32, pred } => {},
            _ => {
                assert(id == r);
            },
        }
    }
}

pub proof fn lemma_round(
    lines: Seq<FlatPtxLine>,
    c: Seq<ThreadContext>,
    n: nat,
    pre: WarpState,
    post: WarpState,
    v: Seq<Packed>,
    l: int,
    id: u32,
    h: int,
)
    requires
        ordinary(lines, c, n, pre, post),
        v.len() == 32,
        0 <= l < 32,
        0 <= h < 2,
    ensures
        ({
            let s = pre.threads[l];
            let next = advance(lines, pre, v)[l];
            match origin(lines[s.pc as int], s, id) {
                Some(r) => next.get((id, h)) == v[l].get((r, h)) && spec_current_r(
                    post.threads[l],
                    Reg32 { id },
                ) == spec_current_r(s, Reg32 { id: r }),
                None => !next.dom().contains((id, h)),
            }
        }),
{
    hide(spec_exec_inst);
    hide(ideal_step);
    hide(spec_step_mem_event);
    let s = pre.threads[l];
    lemma_half(lines[s.pc as int], s, v[l], id, h);
    if let Some(r) = origin(lines[s.pc as int], s, id) {
        lemma_word_source(lines, c[l], s, post.threads[l], id, r);
    }
}

/// Same-bit moves do not justify retaining the destination's old equation.
/// A genuine copy follows the selected source; an immediate kills both halves.
proof fn same_bits(s: ThreadState, c: ThreadContext, choose_old: bool) {
    let r = Reg32 { id: 0 };
    let src = Reg32 { id: 1 };
    let pred = Pred { id: 0 };
    let t = ThreadState { pc: 0, r: seq![Some(5int), Some(5int)], p: seq![Some(choose_old)], ..s };
    let old = Map::empty().insert((0u32, 0int), Cut::point(3real)).insert(
        (0u32, 1int),
        Cut::point(4real),
    ).insert((1u32, 0int), Cut::point(1real)).insert((1u32, 1int), Cut::point(2real));
    let select = FlatPtxLine::Inst {
        inst: KernelInst::SelpU32 {
            dst_r: r,
            a_u32: U32Operand::Reg { reg: r },
            b_u32: U32Operand::Reg { reg: src },
            pred,
        },
    };
    let copy = FlatPtxLine::Inst {
        inst: KernelInst::MovU32 { dst_r: src, src_u32: U32Operand::Reg { reg: r } },
    };
    let constant = FlatPtxLine::Inst {
        inst: KernelInst::MovU32 { dst_r: r, src_u32: U32Operand::Imm { val: 5 } },
    };
    let lines = seq![select, copy, constant];
    let a = spec_with_pc(t, 1);
    let b = spec_with_pc(t, 2);
    assert(t.r.update(0, Some(5)) =~= t.r);
    assert(t.r.update(1, Some(5)) =~= t.r);
    assert(spec_step(lines, c, t) == StepOutcome::Next(a));
    assert(spec_step(lines, c, a) == StepOutcome::Next(b));
    assert(spec_step(lines, c, b) == StepOutcome::Next(spec_with_pc(t, 3)));
    let x = transfer(select, t, old);
    let y = transfer(copy, a, x);
    let z = transfer(constant, b, y);
    assert(x.get((0, 0)) == Some(
        if choose_old {
            Cut::point(3real)
        } else {
            Cut::point(1real)
        },
    ));
    assert(x.get((0, 1)) == Some(
        if choose_old {
            Cut::point(4real)
        } else {
            Cut::point(2real)
        },
    ));
    assert(y.get((1, 0)) == x.get((0, 0)) && y.get((1, 1)) == x.get((0, 1)));
    assert(!z.dom().contains((0, 0)) && !z.dom().contains((0, 1)));
    assert(z.get((1, 0)) == y.get((1, 0)) && z.get((1, 1)) == y.get((1, 1)));
}

proof fn address_overwrite(s: ThreadState, dst: Reg32, region_id: u32, v: Packed) {
    let line = FlatPtxLine::Inst { inst: KernelInst::SmemBase { dst_r: dst, region_id } };
    let after = transfer(line, s, v);
    assert(!after.dom().contains((dst.id, 0)) && !after.dom().contains((dst.id, 1)));
}

} // verus!
