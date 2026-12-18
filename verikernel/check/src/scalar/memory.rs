//! Checked global F32 accesses. Stores append one cell and its value together;
//! loads read the current image only after checking the buffer's permissions.
use super::address::AddrBank;
use super::float::Float;
use super::{address, coverage, image, registers};
use verikernel_model::effects::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::launch::CoreParamDecl;
use verikernel_model::operational::*;
use verimath_check::graph::{domain::*, formula};
use verimath_check::numerics::affine::Cell;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::{OpSpec, Storage};
use vstd::prelude::*;

verus! {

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
    match inst {
        KernelInst::LdGlobalF32 { dst_f, addr_rd } => {
            let i = dst_f.id as int;
            &&& address::resolves(s, addr, addr_rd, Storage::F32, c)
            &&& coverage::recorded(s, beforew, c, false, afterw)
            &&& afterf == beforef
            &&& i < beforebank.len() && i < afterbank.len()
            &&& afterbank[i] is Some
            &&& image::value(s.domain.buffers@, beforew, beforef, c, afterbank[i]->Some_0)
            &&& afterbank == beforebank.update(i, afterbank[i])
        },
        KernelInst::StGlobalF32 { addr_rd, val_f } => {
            let i = val_f.id as int;
            &&& address::resolves(s, addr, addr_rd, Storage::F32, c)
            &&& coverage::recorded(s, beforew, c, true, afterw)
            &&& i < beforebank.len() && beforebank[i] is Some
            &&& afterbank == beforebank
            &&& afterf == beforef.push(beforebank[i]->Some_0)
        },
        _ => false,
    }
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
    let c = match inst {
        KernelInst::LdGlobalF32 { dst_f, addr_rd } => {
            let Some(c) = address::cell(s, addr, *addr_rd, Storage::F32) else {
                return false;
            };
            if !coverage::record(s, writes, c, false) {
                return false;
            }
            let Some(x) = image::lookup(&s.domain.buffers, writes, floats, c) else {
                return false;
            };
            if !registers::put(bank, *dst_f, x) {
                return false;
            }
            c
        },
        KernelInst::StGlobalF32 { addr_rd, val_f } => {
            let Some(c) = address::cell(s, addr, *addr_rd, Storage::F32) else {
                return false;
            };
            let Some(x) = registers::read(bank, *val_f) else {
                return false;
            };
            if writes.len() != floats.len() || !coverage::record(s, writes, c, true) {
                return false;
            }
            floats.push(x);
            c
        },
        _ => return false,
    };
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
        static_f32(s),
        f32_binding(s, inp, params, ctx, initial),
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
    hide(f32_binding);
    hide(coverage::tracking);
    hide(image::represented);
    hide(spec_load_u32_le);
    hide(spec_store_u32_le);
    hide(spec_bytes_initialized);
    let c = choose|c: Cell|
        access(s, addr, beforebank, beforew, beforef, afterbank, afterw, afterf, inst, c);
    let rd = match inst {
        KernelInst::LdGlobalF32 { addr_rd, .. }
        | KernelInst::StGlobalF32 { addr_rd, .. } => addr_rd,
        _ => return,
    };
    address::lemma_cell(s, addr, ctx, pre, rd, Storage::F32, c);
    let p = seq![c.index as int];
    let a = f32_address(ctx, c.buffer, p);
    lemma_vector_index(s, inp, c.buffer as int, c.index as int);
    lemma_f32_cell_bounds(s, inp, params, ctx, initial, c.buffer, p);
    let post = spec_step(lines, ctx, pre)->Next_0;
    let u = ideal_step(lines, ctx, pre, v)->Some_0;
    let e = spec_step_mem_event(lines, ctx, pre, index)->Some_0;
    match inst {
        KernelInst::LdGlobalF32 { dst_f, .. } => {
            let x = afterbank[dst_f.id as int]->Some_0;
            image::lemma_value(s, inp, params, ctx, initial, pre, v, beforew, beforef, c, x);
            lemma_first_uninit_byte_none_iff_initialized(pre.mem, a, 4);
            let word = spec_load_u32_le(pre.mem, a);
            assert(spec_load_global_f32(pre, rd) == Ok(word));
            assert(spec_step(lines, ctx, pre) is Next);
            assert(u == write_ideal_reg(v, dst_f, v.words.get(a)));
            assert(ideal_reg(post, u, dst_f) == ideal_word(pre, v, a));
            registers::lemma_put(
                beforebank,
                formula::old_at(s, inp),
                pre,
                v,
                post,
                u,
                dst_f,
                x,
                word,
            );
            image::lemma_frame(s, inp, ctx, pre, v, post, u, beforew, beforef);
        },
        KernelInst::StGlobalF32 { val_f, .. } => {
            let x = beforebank[val_f.id as int]->Some_0;
            registers::lemma_read(beforebank, formula::old_at(s, inp), pre, v, val_f, x);
            let word = spec_current_f(pre, val_f)->Ok_0;
            lemma_write_event_from_store_operands(lines, ctx, pre, index, rd, val_f, a, word);
            registers::lemma_frame(beforebank, formula::old_at(s, inp), pre, v, post, u);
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
                x,
                word,
                v.regs.get(val_f.id),
            );
        },
        _ => return,
    }
    address::lemma_frame(s, addr, ctx, pre, post);
    coverage::lemma_extend(s, inp, params, ctx, initial, events, beforew, c, e, afterw);
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;
    use verikernel_model::ir::KernelInst::*;
    use verimath_model::opspec::{
        Access, BufferDecl, Domain, Effects, Extent, Math, Mode, Numerics,
    };

    const X: RegF32 = RegF32 { id: 0 };
    const INPUT: Reg64 = Reg64 { id: 0 };
    const STATE: Reg64 = Reg64 { id: 1 };
    const OUTPUT: Reg64 = Reg64 { id: 2 };
    const SLOT: Reg64 = Reg64 { id: 3 };

    fn setup() -> (OpSpec, AddrBank) {
        let s = OpSpec {
            domain: Domain {
                buffers: (0..3)
                    .map(|_| BufferDecl {
                        dtype: Storage::F32,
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
                    imm64: 4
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

    #[test]
    fn reload_uses_stored_value_after_register_reuse() {
        let (s, addr) = setup();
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
        let (s, addr) = setup();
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
        let (s, addr) = setup();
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
