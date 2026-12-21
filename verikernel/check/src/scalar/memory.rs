//! Checked global F32 and BF16 accesses. A store records the value after
//! conversion; an exact load keeps that value's ideal and accumulated error.
use super::address::AddrBank;
use super::float::{self, Float};
use super::{address, coverage, image, registers};
use crate::model_proofs::hardware::scalar::*;
use crate::model_proofs::operational::core::*;
use crate::model_proofs::operational::scalar::*;
use verikernel_model::effects::element::ownership;
use verikernel_model::effects::*;
use verikernel_model::hardware::scalar::*;
use verikernel_model::hardware::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::launch::{CoreParamDecl, TargetArch};
use verikernel_model::operational::{scalar::*, *};
use verimath_check::graph::{domain::*, formula};
use verimath_check::numerics::affine::Cell;
use verimath_model::analysis::Cut;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::{OpSpec, Storage};
use vstd::prelude::*;

pub mod coordinate;

verus! {

pub open spec fn scratch_fits(inst: KernelInst, count: nat) -> bool {
    match inst {
        KernelInst::LdGlobalBf16ToF32 { tmp_h, .. }
        | KernelInst::StGlobalF32AsBf16 { tmp_h, .. } => tmp_h.id < count,
        _ => true,
    }
}

pub open spec fn operand(inst: KernelInst) -> Option<(Reg64, Storage)> {
    match inst {
        KernelInst::LdGlobalF32 { addr_rd, .. } | KernelInst::StGlobalF32 { addr_rd, .. } => Some(
            (addr_rd, Storage::F32),
        ),
        KernelInst::LdGlobalBf16ToF32 { addr_rd, .. }
        | KernelInst::StGlobalF32AsBf16 { addr_rd, .. } => Some((addr_rd, Storage::Bf16)),
        _ => None,
    }
}

/// The current physical address selects this declared cell in the instruction's format.
pub open spec fn at(
    s: &OpSpec,
    ctx: ThreadContext,
    pre: ThreadState,
    inst: KernelInst,
    c: Cell,
) -> bool {
    match operand(inst) {
        Some((rd, d)) => {
            &&& coverage::declared(s, c)
            &&& element::supported(d)
            &&& verimath_model::opspec::expr::buffer_dtype_at(s, c.buffer as int) == d
            &&& spec_current_rd(pre, rd) == Ok(element::at(s, ctx, c.buffer, seq![c.index as int]))
        },
        None => false,
    }
}

/// The register and image update for an access to an already identified cell.
pub open spec fn change(
    s: &OpSpec,
    beforebank: Seq<Option<Float>>,
    beforew: Seq<Cell>,
    beforef: Seq<Float>,
    afterbank: Seq<Option<Float>>,
    afterw: Seq<Cell>,
    afterf: Seq<Float>,
    inst: KernelInst,
    c: Cell,
) -> bool {
    match inst {
        KernelInst::LdGlobalF32 { dst_f, .. } | KernelInst::LdGlobalBf16ToF32 { dst_f, .. } => {
            let i = dst_f.id as int;
            &&& coverage::recorded(s, beforew, c, false, afterw)
            &&& afterf == beforef
            &&& i < beforebank.len() && i < afterbank.len()
            &&& afterbank[i] is Some
            &&& image::value(s.domain.buffers@, beforew, beforef, c, afterbank[i]->Some_0)
            &&& afterbank == beforebank.update(i, afterbank[i])
        },
        KernelInst::StGlobalF32 { val_f, .. } | KernelInst::StGlobalF32AsBf16 { val_f, .. } => {
            let i = val_f.id as int;
            &&& coverage::recorded(s, beforew, c, true, afterw)
            &&& i < beforebank.len() && beforebank[i] is Some
            &&& afterbank == beforebank
            &&& afterf.len() == beforef.len() + 1
            &&& afterf == beforef.push(afterf[beforef.len() as int])
            &&& if inst is StGlobalF32AsBf16 {
                float::packed::cast_correct(
                    TargetArch::Sm90,
                    beforebank[i]->Some_0,
                    afterf[beforef.len() as int],
                )
            } else {
                afterf[beforef.len() as int] == beforebank[i]->Some_0
            }
        },
        _ => false,
    }
}

spec fn access(
    s: &OpSpec,
    addr: &AddrBank,
    beforebank: Seq<Option<Float>>,
    beforew: Seq<Cell>,
    beforef: Seq<Float>,
    afterbank: Seq<Option<Float>>,
    afterw: Seq<Cell>,
    afterf: Seq<Float>,
    inst: KernelInst,
    c: Cell,
) -> bool {
    &&& match operand(inst) {
        Some((rd, d)) => address::resolves(s, addr, rd, d, c),
        None => false,
    }
    &&& change(s, beforebank, beforew, beforef, afterbank, afterw, afterf, inst, c)
}

pub closed spec fn transfer(
    s: &OpSpec,
    addr: &AddrBank,
    beforebank: Seq<Option<Float>>,
    beforew: Seq<Cell>,
    beforef: Seq<Float>,
    afterbank: Seq<Option<Float>>,
    afterw: Seq<Cell>,
    afterf: Seq<Float>,
    inst: KernelInst,
) -> bool {
    exists|c: Cell|
        access(s, addr, beforebank, beforew, beforef, afterbank, afterw, afterf, inst, c)
}

pub fn step(
    s: &OpSpec,
    addr: &AddrBank,
    bank: &mut Vec<Option<Float>>,
    writes: &mut Vec<Cell>,
    floats: &mut Vec<Float>,
    inst: &KernelInst,
) -> (ok: bool)
    ensures
        ok ==> transfer(
            s,
            addr,
            old(bank)@,
            old(writes)@,
            old(floats)@,
            final(bank)@,
            final(writes)@,
            final(floats)@,
            *inst,
        ),
        !ok ==> final(bank)@ == old(bank)@ && final(writes)@ == old(writes)@ && final(floats)@
            == old(floats)@,
{
    let (rd, reg, d, write) = match inst {
        KernelInst::LdGlobalF32 { dst_f, addr_rd } => (*addr_rd, *dst_f, Storage::F32, false),
        KernelInst::LdGlobalBf16ToF32 { dst_f, addr_rd, .. } => (
            *addr_rd,
            *dst_f,
            Storage::Bf16,
            false,
        ),
        KernelInst::StGlobalF32 { addr_rd, val_f } => (*addr_rd, *val_f, Storage::F32, true),
        KernelInst::StGlobalF32AsBf16 { addr_rd, val_f, .. } => (
            *addr_rd,
            *val_f,
            Storage::Bf16,
            true,
        ),
        _ => return false,
    };
    let Some(c) = address::cell(s, addr, rd, d) else {
        return false;
    };
    if write {
        let Some(x) = registers::read(bank, reg) else {
            return false;
        };
        // All profiles have the same BF16 outcomes (lemma_same_cast). Finish
        // the fallible conversion before claiming the cell in the ledger.
        let value = if matches!(d, Storage::Bf16) {
            let Some(r) = float::packed::cast(TargetArch::Sm90, x) else {
                return false;
            };
            r
        } else {
            x
        };
        if writes.len() != floats.len() || !coverage::record(s, writes, c, true) {
            return false;
        }
        floats.push(value);
    } else {
        if !coverage::record(s, writes, c, false) {
            return false;
        }
        let Some(x) = image::lookup(&s.domain.buffers, writes, floats, c) else {
            return false;
        };
        if !registers::put(bank, reg, x) {
            return false;
        }
    }
    assert(access(
        s,
        addr,
        old(bank)@,
        old(writes)@,
        old(floats)@,
        bank@,
        writes@,
        floats@,
        *inst,
        c,
    ));
    true
}

// The certificate is computed once, but it must cover the actual launch
// target. Only these two fields enter the hardware conversion filter.
proof fn lemma_same_cast(arch: TargetArch, a: int, b: int)
    ensures
        cvt_rn_bf16_f32(arch, a).allows(b) == cvt_rn_bf16_f32(TargetArch::Sm90, a).allows(b),
{
    let p = spec_hw_profile(arch);
    let q = spec_hw_profile(TargetArch::Sm90);
    match arch {
        TargetArch::Sm90 | TargetArch::Sm90a => {},
        TargetArch::Sm120 | TargetArch::Sm120a => {},
    }
    assert(p.bf16_cast_rel == q.bf16_cast_rel && p.bf16_cast_abs == q.bf16_cast_abs);
    broadcast use crate::model_proofs::hardware::scalar::lemma_from_codes;

}

proof fn lemma_resolved(
    arch: TargetArch,
    request: int,
    x: Float,
    r: Float,
    old: spec_fn(Cell) -> real,
    word: int,
    ideal: Option<Cut>,
) -> (half: int)
    requires
        float::packed::cast_correct(TargetArch::Sm90, x, r),
        float::models(x, old, word, ideal),
    ensures
        spec_resolve_scalar(cvt_rn_bf16_f32(arch, word), request) == Ok(half),
        ideal is Some,
        float::stored(r, old, Storage::Bf16, half, ideal),
{
    hide(cvt_rn_bf16_f32);
    hide(spec_resolve_scalar);
    let witness = float::lemma_narrow(TargetArch::Sm90, x, r, old, word, ideal);
    let result = cvt_rn_bf16_f32(arch, word);
    lemma_same_cast(arch, word, witness);
    assert(exists|b: int| result.allows(b));
    lemma_resolve_scalar(result, request);
    let half = spec_resolve_scalar(result, request)->Ok_0;
    lemma_same_cast(arch, word, half);
    half
}

pub proof fn lemma_next(
    s: &OpSpec,
    addr: &AddrBank,
    beforebank: Seq<Option<Float>>,
    beforew: Seq<Cell>,
    beforef: Seq<Float>,
    afterbank: Seq<Option<Float>>,
    afterw: Seq<Cell>,
    afterf: Seq<Float>,
    inst: KernelInst,
    inp: &InputState,
    params: Seq<CoreParamDecl>,
    ctx: ThreadContext,
    initial: Map<int, int>,
    pre: ThreadState,
    v: IdealValues,
    lines: Seq<FlatPtxLine>,
    index: nat,
    events: Seq<MemoryEvent>,
)
    requires
        static_vectors(s),
        ownership::binding(s, inp, params, ctx, initial),
        scratch_fits(inst, pre.h.len()),
        address::represented(s, addr, ctx, pre),
        registers::represented(beforebank, formula::old_at(s, inp), pre, v),
        image::represented(s, inp, ctx, pre, v, beforew, beforef),
        coverage::tracking(s, inp, ctx, events, beforew),
        transfer(s, addr, beforebank, beforew, beforef, afterbank, afterw, afterf, inst),
        pre.pc < lines.len(),
        lines[pre.pc as int] == (FlatPtxLine::Inst { inst }),
    ensures
        spec_step(lines, ctx, pre) is Next,
        ideal_step(lines, ctx, pre, v) is Some,
        spec_step_mem_event(lines, ctx, pre, index) is Some,
        ({
            let post = spec_step(lines, ctx, pre)->Next_0;
            let u = ideal_step(lines, ctx, pre, v)->Some_0;
            let e = spec_step_mem_event(lines, ctx, pre, index)->Some_0;
            &&& post.pc == pre.pc + 1
            &&& post.h.len() == pre.h.len()
            &&& e.pc == pre.pc && e.step_index == index
            &&& address::represented(s, addr, ctx, post)
            &&& forall|
                l: &verikernel_model::launch::CoreLaunch,
                p: verikernel_model::launch::placement::Placement,
            | #[trigger]
                address::placed(s, l, p, addr, ctx, pre) ==> address::placed(
                    s,
                    l,
                    p,
                    addr,
                    ctx,
                    post,
                )
            &&& registers::represented(afterbank, formula::old_at(s, inp), post, u)
            &&& image::represented(s, inp, ctx, post, u, afterw, afterf)
            &&& coverage::tracking(s, inp, ctx, events.push(e), afterw)
        }),
{
    hide(spec_step);
    hide(ideal_step);
    hide(spec_step_mem_event);
    hide(change);
    let c = choose|c: Cell|
        access(s, addr, beforebank, beforew, beforef, afterbank, afterw, afterf, inst, c);
    let (rd, d) = operand(inst)->Some_0;
    address::lemma_cell(s, addr, ctx, pre, rd, d, c);
    lemma_at(
        s,
        c,
        beforebank,
        beforew,
        beforef,
        afterbank,
        afterw,
        afterf,
        inst,
        inp,
        params,
        ctx,
        initial,
        pre,
        v,
        lines,
        index,
        events,
    );
    address::lemma_frame(s, addr, ctx, pre, spec_step(lines, ctx, pre)->Next_0);
}

/// Advance the physical and ideal executions once the caller has resolved the cell.
pub proof fn lemma_at(
    s: &OpSpec,
    c: Cell,
    beforebank: Seq<Option<Float>>,
    beforew: Seq<Cell>,
    beforef: Seq<Float>,
    afterbank: Seq<Option<Float>>,
    afterw: Seq<Cell>,
    afterf: Seq<Float>,
    inst: KernelInst,
    inp: &InputState,
    params: Seq<CoreParamDecl>,
    ctx: ThreadContext,
    initial: Map<int, int>,
    pre: ThreadState,
    v: IdealValues,
    lines: Seq<FlatPtxLine>,
    index: nat,
    events: Seq<MemoryEvent>,
)
    requires
        static_vectors(s),
        ownership::binding(s, inp, params, ctx, initial),
        scratch_fits(inst, pre.h.len()),
        at(s, ctx, pre, inst, c),
        registers::represented(beforebank, formula::old_at(s, inp), pre, v),
        image::represented(s, inp, ctx, pre, v, beforew, beforef),
        coverage::tracking(s, inp, ctx, events, beforew),
        change(s, beforebank, beforew, beforef, afterbank, afterw, afterf, inst, c),
        pre.pc < lines.len(),
        lines[pre.pc as int] == (FlatPtxLine::Inst { inst }),
    ensures
        spec_step(lines, ctx, pre) is Next,
        ideal_step(lines, ctx, pre, v) is Some,
        spec_step_mem_event(lines, ctx, pre, index) is Some,
        ({
            let post = spec_step(lines, ctx, pre)->Next_0;
            let u = ideal_step(lines, ctx, pre, v)->Some_0;
            let e = spec_step_mem_event(lines, ctx, pre, index)->Some_0;
            &&& post.pc == pre.pc + 1
            &&& post.h.len() == pre.h.len()
            &&& e.pc == pre.pc && e.step_index == index
            &&& post.r == pre.r && post.rd == pre.rd && post.p == pre.p
            &&& registers::represented(afterbank, formula::old_at(s, inp), post, u)
            &&& image::represented(s, inp, ctx, post, u, afterw, afterf)
            &&& coverage::tracking(s, inp, ctx, events.push(e), afterw)
        }),
{
    hide(ownership::binding);
    hide(coverage::tracking);
    hide(image::represented);
    hide(cvt_rn_bf16_f32);
    hide(cvt_f32_bf16);
    hide(spec_resolve_scalar);
    hide(float::packed::cast_correct);
    hide(spec_load_u16_le);
    hide(spec_load_u32_le);
    hide(spec_store_u32_le);
    hide(spec_bytes_initialized);
    let (rd, d) = operand(inst)->Some_0;
    let p = seq![c.index as int];
    let a = element::at(s, ctx, c.buffer, p);
    let old = formula::old_at(s, inp);
    lemma_vector_index(s, inp, c.buffer as int, c.index as int);
    crate::model_proofs::effects_ownership::ownership::lemma_cell_bounds(
        s,
        inp,
        params,
        ctx,
        initial,
        c.buffer,
        p,
    );
    let post = spec_step(lines, ctx, pre)->Next_0;
    let u = ideal_step(lines, ctx, pre, v)->Some_0;
    let e = spec_step_mem_event(lines, ctx, pre, index)->Some_0;
    match inst {
        KernelInst::LdGlobalF32 { dst_f, .. } | KernelInst::LdGlobalBf16ToF32 { dst_f, .. } => {
            let x = afterbank[dst_f.id as int]->Some_0;
            image::lemma_value(s, inp, params, ctx, initial, pre, v, beforew, beforef, c, x);
            lemma_first_uninit_byte_none_iff_initialized(pre.mem, a, element::width(d));
            let bits = element::load(d, pre.mem, a);
            let ideal = ideal_cell(pre, v, d, a);
            let word = if let KernelInst::LdGlobalBf16ToF32 { tmp_h, .. } = inst {
                let wide = float::lemma_widen(ctx.target_arch, x, old, bits, ideal);
                lemma_widen_value(bits);
                assert(bf16::spec_load(ctx, pre, dst_f, tmp_h, rd, index) is Ok);
                wide
            } else {
                assert(spec_load_global_f32(pre, rd) == Ok(bits));
                bits
            };
            assert(spec_step(lines, ctx, pre) is Next);
            assert(u == write_ideal_reg(v, dst_f, v.words.get(a)));
            assert(ideal_reg(post, u, dst_f) == ideal);
            registers::lemma_put(beforebank, old, pre, v, post, u, dst_f, x, word);
            image::lemma_frame(s, inp, ctx, pre, v, post, u, beforew, beforef);
        },
        KernelInst::StGlobalF32 { val_f, .. } | KernelInst::StGlobalF32AsBf16 { val_f, .. } => {
            let x = beforebank[val_f.id as int]->Some_0;
            let r = afterf[beforef.len() as int];
            registers::lemma_read(beforebank, old, pre, v, val_f, x);
            let bits = spec_current_f(pre, val_f)->Ok_0;
            let (word, source) = if let KernelInst::StGlobalF32AsBf16 { tmp_h, .. } = inst {
                let ideal = ideal_reg(pre, v, val_f);
                let half = lemma_resolved(
                    ctx.target_arch,
                    (ctx.scalar_choices)(pre.scalar_ordinal),
                    x,
                    r,
                    old,
                    bits,
                    ideal,
                );
                assert(bf16::spec_store(ctx, pre, rd, tmp_h, val_f, index) is Ok);
                (half, ideal)
            } else {
                lemma_write_event_from_store_operands(lines, ctx, pre, index, rd, val_f, a, bits);
                (bits, v.regs.get(val_f.id))
            };
            registers::lemma_frame(beforebank, old, pre, v, post, u);
            image::lemma_store(
                s,
                inp,
                params,
                ctx,
                initial,
                pre,
                v,
                post,
                u,
                beforew,
                beforef,
                c,
                r,
                word,
                source,
            );
        },
        _ => return,
    }
    coverage::lemma_extend(s, inp, params, ctx, initial, events, beforew, c, e, afterw);
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;
    use verikernel_model::ir::KernelInst::*;
    use verimath_check::numerics::affine;
    use verimath_model::opspec::{
        Access, BufferDecl, Domain, Effects, Extent, Math, Mode, Numerics,
    };
    use verimath_model::{CoreDy, CoreValueRange};

    const X: RegF32 = RegF32 { id: 0 };
    const INPUT: Reg64 = Reg64 { id: 0 };
    const STATE: Reg64 = Reg64 { id: 1 };
    const OUTPUT: Reg64 = Reg64 { id: 2 };
    const SLOT: Reg64 = Reg64 { id: 3 };

    fn setup(state: Storage, offset: u64) -> (OpSpec, AddrBank) {
        let s = OpSpec {
            domain: Domain {
                buffers: [Storage::F32, state, Storage::F32]
                    .into_iter()
                    .map(|dtype| BufferDecl {
                        dtype,
                        shape: vec![Extent::Const { val: 2 }],
                        value_range: None,
                        elem_invariant: None,
                    })
                    .collect(),
                dims: vec![],
                scalars: vec![],
                constraints: vec![],
            },
            effects: Effects {
                access: vec![Access::In, Access::InOut, Access::Out],
                null_slot_protected: vec![false, true, false],
            },
            math: Math {
                nodes: vec![],
                outputs: vec![],
            },
            numerics: Numerics {
                mode: Mode::ExactBitwise,
                min_acc_dtype: Storage::F32,
                require_finite: true,
                default_tolerance: None,
                output_tolerance: vec![],
            },
        };
        let mut addr = address::empty(0, 4, 0);
        for dst_rd in [INPUT, STATE, OUTPUT] {
            assert_eq!(
                address::step(
                    &s,
                    &mut addr,
                    super::super::replay::unit_coords(),
                    &LoadParamU64 {
                        dst_rd,
                        param_id: dst_rd.id
                    }
                ),
                Ok(())
            );
        }
        assert_eq!(
            address::step(
                &s,
                &mut addr,
                super::super::replay::unit_coords(),
                &AddU64Imm {
                    dst_rd: SLOT,
                    lhs_rd: STATE,
                    imm64: offset
                }
            ),
            Ok(())
        );
        (s, addr)
    }

    fn load(addr_rd: Reg64) -> KernelInst {
        LdGlobalF32 { dst_f: X, addr_rd }
    }

    fn store(addr_rd: Reg64) -> KernelInst {
        StGlobalF32 { addr_rd, val_f: X }
    }

    fn widen(addr_rd: Reg64) -> KernelInst {
        LdGlobalBf16ToF32 {
            dst_f: X,
            tmp_h: Reg16 { id: 0 },
            addr_rd,
        }
    }

    fn narrow(addr_rd: Reg64) -> KernelInst {
        StGlobalF32AsBf16 {
            addr_rd,
            tmp_h: Reg16 { id: 0 },
            val_f: X,
        }
    }

    #[test]
    fn bf16_update_and_reload_keep_ideal_and_both_errors() {
        let (mut s, addr) = setup(Storage::Bf16, 2);
        s.domain.buffers[1].value_range = Some(CoreValueRange {
            lo: CoreDy { m: -1, e: 0 },
            hi: CoreDy { m: 1, e: 0 },
        });
        let mut bank = registers::empty(1);
        let mut writes = coverage::empty();
        let mut floats = vec![];
        assert!(step(
            &s,
            &addr,
            &mut bank,
            &mut writes,
            &mut floats,
            &widen(SLOT)
        ));
        let input = registers::read(&bank, X).unwrap();
        let cell = Cell {
            buffer: 1,
            index: 1,
        };
        assert_eq!(input.ideal.variable, Some(cell));
        assert_eq!(input.error.m, 0);
        let sum = float::fma(
            input,
            float::immediate(0x3f800000).unwrap(),
            float::immediate(0x33800000).unwrap(),
        )
        .unwrap();
        assert!(registers::put(&mut bank, X, sum));
        for inst in [narrow(SLOT), load(INPUT), widen(SLOT), store(OUTPUT)] {
            assert!(step(&s, &addr, &mut bank, &mut writes, &mut floats, &inst));
        }
        assert_eq!(
            writes,
            [
                cell,
                Cell {
                    buffer: 2,
                    index: 0
                }
            ]
        );
        let reload = registers::read(&bank, X).unwrap();
        for x in [floats[0], reload, floats[1]] {
            assert!(affine::equivalent(x.ideal, sum.ideal));
            assert_eq!(x.error, floats[0].error);
            assert_eq!(x.bound, floats[0].bound);
            // 2^-8 + 2^-25 covers narrowing alone, not the inherited FMA error.
            assert!(!float::eligible(
                x,
                Storage::Bf16,
                CoreDy { m: 131073, e: -25 }
            ));
            assert!(float::eligible(x, Storage::Bf16, CoreDy { m: 1, e: -7 }));
        }
    }

    #[test]
    fn reject_wrong_storage_misalignment_and_protected_halfword() {
        let (s, addr) = setup(Storage::Bf16, 1);
        let mut bank = vec![float::immediate(0x3f808000)];
        let mut writes = coverage::empty();
        let mut floats = vec![];
        for inst in [
            widen(INPUT),
            narrow(OUTPUT),
            load(STATE),
            store(STATE),
            widen(SLOT),
            narrow(SLOT),
            narrow(STATE),
        ] {
            assert!(!step(&s, &addr, &mut bank, &mut writes, &mut floats, &inst));
        }
        assert!(writes.is_empty() && floats.is_empty());
        assert!(affine::equivalent(
            registers::read(&bank, X).unwrap().ideal,
            float::immediate(0x3f808000).unwrap().ideal
        ));
    }

    #[test]
    fn unsupported_narrowing_does_not_claim_a_cell() {
        let (s, addr) = setup(Storage::Bf16, 2);
        let mut bank = registers::empty(1);
        let mut writes = coverage::empty();
        let mut floats = vec![];
        let mut run = |inst| step(&s, &addr, &mut bank, &mut writes, &mut floats, &inst);
        assert!(run(load(INPUT)));
        // An unbounded F32 input could overflow on narrowing.
        assert!(!run(narrow(SLOT)));
        assert!(run(store(OUTPUT)));
        assert_eq!(
            writes,
            [Cell {
                buffer: 2,
                index: 0
            }]
        );
        assert_eq!(
            floats[0].ideal.variable,
            Some(Cell {
                buffer: 0,
                index: 0
            })
        );
    }

    #[test]
    fn reload_uses_stored_value_after_register_reuse() {
        let (s, addr) = setup(Storage::F32, 4);
        let mut bank = registers::empty(1);
        let mut writes = coverage::empty();
        let mut floats = vec![];
        for inst in [load(INPUT), store(SLOT), load(STATE), load(SLOT)] {
            assert!(step(&s, &addr, &mut bank, &mut writes, &mut floats, &inst));
        }
        assert_eq!(
            registers::read(&bank, X).unwrap().ideal.variable,
            Some(Cell {
                buffer: 0,
                index: 0
            })
        );
        assert_eq!(
            writes,
            [Cell {
                buffer: 1,
                index: 1
            }]
        );
    }

    #[test]
    fn rejected_stores_do_not_claim_or_replace_a_cell() {
        let (s, addr) = setup(Storage::F32, 4);
        let mut bank = registers::empty(1);
        let mut writes = coverage::empty();
        let mut floats = vec![];
        let mut run = |inst| step(&s, &addr, &mut bank, &mut writes, &mut floats, &inst);
        assert!(!run(store(SLOT)));
        assert!(run(load(INPUT)));
        assert!(!run(store(STATE)));
        assert!(run(store(SLOT)));
        assert!(run(load(STATE)));
        assert!(!run(store(SLOT)));
        assert_eq!(
            writes,
            [Cell {
                buffer: 1,
                index: 1
            }]
        );
        assert_eq!(floats.len(), 1);
        assert_eq!(
            floats[0].ideal.variable,
            Some(Cell {
                buffer: 0,
                index: 0
            })
        );
    }

    #[test]
    fn output_is_not_readable_even_after_a_store() {
        let (s, addr) = setup(Storage::F32, 4);
        let mut bank = registers::empty(1);
        let mut writes = coverage::empty();
        let mut floats = vec![];
        let mut run = |inst| step(&s, &addr, &mut bank, &mut writes, &mut floats, &inst);
        assert!(!run(load(OUTPUT)));
        assert!(run(load(INPUT)));
        assert!(run(store(OUTPUT)));
        assert!(run(load(STATE)));
        assert!(!run(load(OUTPUT)));
        assert_eq!(
            registers::read(&bank, X).unwrap().ideal.variable,
            Some(Cell {
                buffer: 1,
                index: 0
            })
        );
    }
}
