//! Symbolic prologue execution soundness proofs.
use super::super::dot::*;
use super::super::error::*;
use super::super::geometry::*;
use super::super::spec::*;
use super::super::steps::*;
use super::spec::*;
use crate::model_proofs::hardware::scalar::*;
use crate::model_proofs::ideal::sfu::*;
use crate::model_proofs::operational::core::*;
use crate::model_proofs::operational::prefix::*;
use crate::scalar::guidance::Guide;
use verikernel_model::counted_loop::*;
use verikernel_model::effects::element;
use verikernel_model::effects::element::ownership as cells;
use verikernel_model::geometry::*;
use verikernel_model::hardware::scalar::envelope::shift::{drift, *};
use verikernel_model::hardware::scalar::inner_product::scale;
use verikernel_model::hardware::scalar::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::launch::{CmpOp, CoreLaunch, TargetArch};
use verikernel_model::machine::*;
use verikernel_model::operational::{scalar::*, *};
use verikernel_model::satisfaction::*;
use verimath_check::graph::domain::*;
use verimath_check::model_proofs::analysis::cut::*;
use verimath_check::model_proofs::analysis::weighted::*;
use verimath_check::model_proofs::opspec::grouped::*;
use verimath_model::analysis::exponential::weighted::*;
use verimath_model::analysis::{addition, ring, *};
use verimath_model::opspec::expr::weighted::application::grouped::{score, *};
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::{OpSpec, Storage};
use vstd::arithmetic::div_mod::*;
use vstd::arithmetic::mul::*;
use vstd::prelude::*;

verus! {

/// Representation of the prologue symbolic state in a concrete `ThreadState`.
pub(super) open spec fn prologue_models(
    s: &OpSpec,
    l: &CoreLaunch,
    ms: &MatchedSpec,
    ctx: ThreadContext,
    t: nat,
    st: ThreadState,
    v: IdealValues,
    pr: Seq<Option<SymU32>>,
    prd: Seq<Option<SymU64>>,
    pf: Seq<Option<u32>>,
) -> bool {
    let c = thread_coords(l, t);
    let r = ms.geom.row_at(l, t);
    &&& st.r.len() == pr.len()
    &&& st.rd.len() == prd.len()
    &&& st.f.len() == pf.len()
    &&& v.words == Map::<int, Cut>::empty()
    &&& forall|i: int|
        0 <= i < pr.len() ==> match #[trigger] pr[i] {
            None => true,
            Some(sym) => st.r[i] == Some(eval_sym_u32(sym, ms.geom, c)),
        }
    &&& forall|i: int|
        0 <= i < prd.len() ==> match #[trigger] prd[i] {
            None => true,
            Some(sym) => sym_u64_valid(sym, s.domain.buffers@.len()) && st.rd[i] == Some(
                eval_sym_u64(sym, ms, s, ctx, r),
            ),
        }
    &&& forall|i: int|
        0 <= i < pf.len() ==> match #[trigger] pf[i] {
            None => true,
            Some(bits) => Storage::F32.finite(bits as int) && st.f[i] == Some(bits as int)
                && ideal_reg(st, v, RegF32 { id: i as u32 }) == Some(
                Cut::point(Storage::F32.decode(bits as int)),
            ),
        }
}

/// Isolated geometry & address facts for one prologue step.
pub(super) proof fn lemma_prologue_facts(
    s: &OpSpec,
    l: &CoreLaunch,
    ms: &MatchedSpec,
    inp: &InputState,
    ctx: ThreadContext,
    mem: Map<int, int>,
    t: nat,
)
    requires
        ms.valid(s, l),
        spec_valid(s),
        t < grid_threads(l),
        ctx.target_arch == l.target_arch,
        ctx.coords == thread_coords(l, t),
        cells::binding(s, inp, l.params@, ctx, mem),
    ensures
        ({
            let c = thread_coords(l, t);
            let r = ms.geom.row_at(l, t);
            let q_base = ctx.params_u64[ms.q_buf] as int;
            let o_base = ctx.params_u64[ms.o_buf] as int;
            let q_row_addr = element::at(s, ctx, ms.q_buf, seq![r.query() * 128]);
            let o_row_addr = element::at(s, ctx, ms.o_buf, seq![r.query() * 128]);
            let o_addr = element::at(s, ctx, ms.o_buf, seq![r.output]);
            &&& c.cta_x as int == r.i() * (ms.geom.heads as int) + r.head()
            &&& r.head() == c.cta_x as int % ms.geom.heads as int
            &&& r.i() == c.cta_x as int / ms.geom.heads as int
            &&& 0 <= r.head() < ms.geom.heads as int
            &&& 0 <= r.i() < ms.geom.time as int
            &&& 0 <= r.group() < ms.geom.groups as int
            &&& 0 <= r.component() < 128
            &&& r.component() == c.tid_x as int
            &&& r.group() == r.head() / (ms.geom.per_group as int)
            &&& r.query() == r.head() * (ms.geom.time as int) + r.i()
            &&& 0 <= r.query() < 0x1_0000_0000
            &&& r.output == r.query() * 128 + r.component()
            &&& spec_and_b32(c.cta_x as int, (ms.geom.heads - 1) as u32) == r.head()
            &&& spec_shr_u32(c.cta_x as int, ms.geom.h_bits) == r.i()
            &&& spec_shr_u32(r.head(), ms.geom.g_shift) == r.group()
            &&& ms.geom.h_bits < 31 && ms.geom.g_shift < 31
            &&& 0 <= q_base && q_base + r.query() * 256 == q_row_addr && q_row_addr
                < 18446744073709551616
            &&& 0 <= o_base && o_base + r.query() * 256 == o_row_addr && o_row_addr
                < 18446744073709551616
            &&& o_row_addr + r.component() * 2 == o_addr && o_addr < 18446744073709551616
            &&& (forall|b: u32|
                (b as nat) < s.domain.buffers@.len() ==> ctx.params_u64.dom().contains(b))
        }),
{
    let c = thread_coords(l, t);
    let r = ms.geom.row_at(l, t);
    lemma_thread_row(ms.geom, l, t);
    assert(r.head() == c.cta_x as int % ms.geom.heads as int);
    assert(r.i() == c.cta_x as int / ms.geom.heads as int);
    lemma_fundamental_div_mod(c.cta_x as int, ms.geom.heads as int);
    lemma_mul_is_commutative(ms.geom.heads as int, r.i());
    assert(c.cta_x as int == r.i() * (ms.geom.heads as int) + r.head());
    lemma_and_b32_pow2_mask(c.cta_x as int, ms.geom.h_bits);
    assert(((vstd::arithmetic::power2::pow2(ms.geom.h_bits as nat) - 1) as u32) == ((ms.geom.heads
        - 1) as u32));
    assert(spec_and_b32(c.cta_x as int, (ms.geom.heads - 1) as u32) == r.head());
    lemma_shr_u32_pow2(c.cta_x as int, ms.geom.h_bits);
    assert(spec_shr_u32(c.cta_x as int, ms.geom.h_bits) == r.i());
    lemma_shr_u32_pow2(r.head(), ms.geom.g_shift);
    assert(spec_shr_u32(r.head(), ms.geom.g_shift) == r.group());
    lemma_domains(r, 0, 0);
    lemma_vector_shape(s, inp, ms.q_buf as int);
    lemma_vector_shape(s, inp, ms.o_buf as int);
    lemma_vector_index(s, inp, ms.q_buf as int, r.query() * 128);
    lemma_vector_index(s, inp, ms.o_buf as int, r.query() * 128);
    lemma_vector_index(s, inp, ms.o_buf as int, r.output);
    crate::model_proofs::effects_ownership::ownership::lemma_cell_bounds(
        s,
        inp,
        l.params@,
        ctx,
        mem,
        ms.q_buf,
        seq![r.query() * 128],
    );
    crate::model_proofs::effects_ownership::ownership::lemma_cell_bounds(
        s,
        inp,
        l.params@,
        ctx,
        mem,
        ms.o_buf,
        seq![r.query() * 128],
    );
    crate::model_proofs::effects_ownership::ownership::lemma_cell_bounds(
        s,
        inp,
        l.params@,
        ctx,
        mem,
        ms.o_buf,
        seq![r.output],
    );
    assert(r.output == r.query() * 128 + r.component());
    assert(ctx.params_u64[ms.q_buf] as int + r.query() * 256 == element::at(
        s,
        ctx,
        ms.q_buf,
        seq![r.query() * 128],
    ));
    assert(ctx.params_u64[ms.o_buf] as int + r.query() * 256 == element::at(
        s,
        ctx,
        ms.o_buf,
        seq![r.query() * 128],
    ));
    assert(element::at(s, ctx, ms.o_buf, seq![r.query() * 128]) + r.component() * 2 == element::at(
        s,
        ctx,
        ms.o_buf,
        seq![r.output],
    ));
    assert forall|b: u32|
        (b as nat) < s.domain.buffers@.len() implies ctx.params_u64.dom().contains(b) by {
        assert(b < l.params@.len());
    }
}

proof fn lemma_prologue_step_r(
    s: &OpSpec,
    l: &CoreLaunch,
    ms: &MatchedSpec,
    lines: Seq<FlatPtxLine>,
    inp: &InputState,
    ctx: ThreadContext,
    mem: Map<int, int>,
    init: ThreadState,
    pc: nat,
    pre: ThreadState,
    v: IdealValues,
    t: nat,
    pr: Seq<Option<SymU32>>,
    prd: Seq<Option<SymU64>>,
    pf: Seq<Option<u32>>,
    inst: KernelInst,
    pr2: Seq<Option<SymU32>>,
    prd2: Seq<Option<SymU64>>,
    pf2: Seq<Option<u32>>,
)
    requires
        ms.valid(s, l),
        spec_valid(s),
        t < grid_threads(l),
        ctx.target_arch == l.target_arch,
        ctx.coords == thread_coords(l, t),
        cells::binding(s, inp, l.params@, ctx, mem),
        pc < lines.len(),
        lines[pc as int] == (FlatPtxLine::Inst { inst }),
        inst is ReadSpecial || inst is AndB32 || inst is ShrU32 || inst is MadLoU32
            || inst is MovU32,
        prologue_step_spec(ms, s.domain.buffers@.len(), pr, prd, pf, inst) == Some(
            (pr2, prd2, pf2),
        ),
        spec_state_well_formed(pre),
        pre.pc == pc,
        pre.mem == mem,
        pf.len() <= u32::MAX,
        next_prefix(lines, ctx, init, pc, pre),
        ideal_after(lines, ctx, init, pc) == Some(v),
        spec_collect_trace_events(lines, ctx, init, pc) == Seq::<MemoryEvent>::empty(),
        prologue_models(s, l, ms, ctx, t, pre, v, pr, prd, pf),
    ensures
        ({
            let post = spec_trace_state_after(lines, ctx, init, pc + 1);
            let u = ideal_after(lines, ctx, init, pc + 1);
            &&& next_prefix(lines, ctx, init, pc + 1, post)
            &&& post.pc == pc + 1
            &&& post.mem == mem
            &&& post.h.len() == pre.h.len() && post.p.len() == pre.p.len()
            &&& spec_state_well_formed(post)
            &&& u is Some
            &&& spec_collect_trace_events(lines, ctx, init, pc + 1) == Seq::<MemoryEvent>::empty()
            &&& prologue_models(s, l, ms, ctx, t, post, u->Some_0, pr2, prd2, pf2)
        }),
{
    hide(spec_valid);
    hide(MatchedSpec::valid);
    hide(cells::binding);
    hide(next_prefix);
    hide(spec_step);
    hide(ideal_step);
    hide(spec_step_mem_event);
    hide(prologue_exec_spec);
    lemma_prologue_facts(s, l, ms, inp, ctx, mem, t);
    let c = thread_coords(l, t);
    let r = ms.geom.row_at(l, t);
    match inst {
        KernelInst::ReadSpecial { dst_r, reg } => {
            let val = match reg {
                SpecialReg::CtaIdX => c.cta_x as int,
                SpecialReg::TidX => c.tid_x as int,
                _ => 0,
            };
            let post = spec_with_pc(spec_set_r(pre, dst_r.id, val), pc + 1);
            assert(spec_step(lines, ctx, pre) == StepOutcome::Next(post)) by {
                reveal(spec_step);
            }
            assert(spec_step_mem_event(lines, ctx, pre, pc) == None) by {
                reveal(spec_step_mem_event);
            }
            assert(ideal_step(lines, ctx, pre, v) == Some(v)) by {
                reveal(ideal_step);
            }
            lemma_silent_inst_step(lines, ctx, init, pc, pre, v, Seq::empty(), post);
        },
        KernelInst::AndB32 { dst_r, src_r, mask } => {
            let post = spec_with_pc(spec_set_r(pre, dst_r.id, r.head()), pc + 1);
            assert(spec_step(lines, ctx, pre) == StepOutcome::Next(post)) by {
                reveal(spec_step);
            }
            assert(spec_step_mem_event(lines, ctx, pre, pc) == None) by {
                reveal(spec_step_mem_event);
            }
            assert(ideal_step(lines, ctx, pre, v) == Some(v)) by {
                reveal(ideal_step);
            }
            lemma_silent_inst_step(lines, ctx, init, pc, pre, v, Seq::empty(), post);
        },
        KernelInst::ShrU32 { dst_r, src_r, shift } => {
            let res = if pr[src_r.id as int] == Some(SymU32::Cta) {
                r.i()
            } else {
                r.group()
            };
            let post = spec_with_pc(spec_set_r(pre, dst_r.id, res), pc + 1);
            assert(spec_step(lines, ctx, pre) == StepOutcome::Next(post)) by {
                reveal(spec_step);
            }
            assert(spec_step_mem_event(lines, ctx, pre, pc) == None) by {
                reveal(spec_step_mem_event);
            }
            assert(ideal_step(lines, ctx, pre, v) == Some(v)) by {
                reveal(ideal_step);
            }
            lemma_silent_inst_step(lines, ctx, init, pc, pre, v, Seq::empty(), post);
        },
        KernelInst::MadLoU32 { dst_r, a_r, b_u32: U32Operand::Imm { val }, c_r } => {
            assert(pre.r[a_r.id as int] == Some(r.head()));
            assert(pre.r[c_r.id as int] == Some(r.i()));
            lemma_step_mad_lo_u32(
                lines,
                ctx,
                init,
                pc,
                pre,
                v,
                Seq::empty(),
                dst_r,
                a_r,
                val,
                c_r,
                r.head(),
                r.i(),
            );
        },
        KernelInst::MovU32 { dst_r, src_u32: U32Operand::Imm { val } } => {
            lemma_step_mov_u32(lines, ctx, init, pc, pre, v, Seq::empty(), dst_r, val);
        },
        _ => {},
    }
}

proof fn lemma_prologue_step_rd_f(
    s: &OpSpec,
    l: &CoreLaunch,
    ms: &MatchedSpec,
    lines: Seq<FlatPtxLine>,
    inp: &InputState,
    ctx: ThreadContext,
    mem: Map<int, int>,
    init: ThreadState,
    pc: nat,
    pre: ThreadState,
    v: IdealValues,
    t: nat,
    pr: Seq<Option<SymU32>>,
    prd: Seq<Option<SymU64>>,
    pf: Seq<Option<u32>>,
    inst: KernelInst,
    pr2: Seq<Option<SymU32>>,
    prd2: Seq<Option<SymU64>>,
    pf2: Seq<Option<u32>>,
)
    requires
        ms.valid(s, l),
        spec_valid(s),
        t < grid_threads(l),
        ctx.target_arch == l.target_arch,
        ctx.coords == thread_coords(l, t),
        cells::binding(s, inp, l.params@, ctx, mem),
        pc < lines.len(),
        lines[pc as int] == (FlatPtxLine::Inst { inst }),
        inst is LoadParamU64 || inst is MulWideU32 || inst is AddU64 || inst is MovF32,
        prologue_step_spec(ms, s.domain.buffers@.len(), pr, prd, pf, inst) == Some(
            (pr2, prd2, pf2),
        ),
        spec_state_well_formed(pre),
        pre.pc == pc,
        pre.mem == mem,
        pf.len() <= u32::MAX,
        next_prefix(lines, ctx, init, pc, pre),
        ideal_after(lines, ctx, init, pc) == Some(v),
        spec_collect_trace_events(lines, ctx, init, pc) == Seq::<MemoryEvent>::empty(),
        prologue_models(s, l, ms, ctx, t, pre, v, pr, prd, pf),
    ensures
        ({
            let post = spec_trace_state_after(lines, ctx, init, pc + 1);
            let u = ideal_after(lines, ctx, init, pc + 1);
            &&& next_prefix(lines, ctx, init, pc + 1, post)
            &&& post.pc == pc + 1
            &&& post.mem == mem
            &&& post.h.len() == pre.h.len() && post.p.len() == pre.p.len()
            &&& spec_state_well_formed(post)
            &&& u is Some
            &&& spec_collect_trace_events(lines, ctx, init, pc + 1) == Seq::<MemoryEvent>::empty()
            &&& prologue_models(s, l, ms, ctx, t, post, u->Some_0, pr2, prd2, pf2)
        }),
{
    hide(spec_valid);
    hide(MatchedSpec::valid);
    hide(cells::binding);
    hide(next_prefix);
    hide(spec_step);
    hide(ideal_step);
    hide(spec_step_mem_event);
    hide(prologue_exec_spec);
    lemma_prologue_facts(s, l, ms, inp, ctx, mem, t);
    let r = ms.geom.row_at(l, t);
    match inst {
        KernelInst::LoadParamU64 { dst_rd, param_id } => {
            let post = spec_with_pc(
                spec_set_rd(pre, dst_rd.id, ctx.params_u64[param_id] as int),
                pc + 1,
            );
            assert(spec_step(lines, ctx, pre) == StepOutcome::Next(post)) by {
                reveal(spec_step);
            }
            assert(spec_step_mem_event(lines, ctx, pre, pc) == None) by {
                reveal(spec_step_mem_event);
            }
            assert(ideal_step(lines, ctx, pre, v) == Some(v)) by {
                reveal(ideal_step);
            }
            lemma_silent_inst_step(lines, ctx, init, pc, pre, v, Seq::empty(), post);
        },
        KernelInst::MulWideU32 { dst_rd, lhs_r, rhs_u32: U32Operand::Imm { val } } => {
            let lv = if pr[lhs_r.id as int] == Some(SymU32::Query) {
                r.query()
            } else {
                r.component()
            };
            lemma_step_mul_wide(lines, ctx, init, pc, pre, v, Seq::empty(), dst_rd, lhs_r, val, lv);
        },
        KernelInst::AddU64 { dst_rd, lhs_rd, rhs_rd } => {
            let lv = eval_sym_u64(prd[lhs_rd.id as int]->Some_0, ms, s, ctx, r);
            let rv = eval_sym_u64(prd[rhs_rd.id as int]->Some_0, ms, s, ctx, r);
            lemma_step_add_u64(
                lines,
                ctx,
                init,
                pc,
                pre,
                v,
                Seq::empty(),
                dst_rd,
                lhs_rd,
                rhs_rd,
                lv,
                rv,
            );
            let post = spec_trace_state_after(lines, ctx, init, pc + 1);
            assert(lv + rv == eval_sym_u64(prd2[dst_rd.id as int]->Some_0, ms, s, ctx, r));
            assert(post.rd[dst_rd.id as int] == Some(
                eval_sym_u64(prd2[dst_rd.id as int]->Some_0, ms, s, ctx, r),
            ));
        },
        KernelInst::MovF32 { dst_f, src_f32: F32Operand::Bits { bits } } => {
            assert(Storage::F32.finite(bits as int)) by {
                reveal(vstd::arithmetic::power::pow);
                assert(Storage::F32.finite(0) && Storage::F32.finite(0xc180_0000)) by (compute);
            }
            lemma_step_mov_f32_bits(lines, ctx, init, pc, pre, v, Seq::empty(), dst_f, bits);
            let post = spec_trace_state_after(lines, ctx, init, pc + 1);
            let u = ideal_after(lines, ctx, init, pc + 1)->Some_0;
            assert forall|i: int| 0 <= i < pf2.len() implies match #[trigger] pf2[i] {
                None => true,
                Some(b) => Storage::F32.finite(b as int) && post.f[i] == Some(b as int)
                    && ideal_reg(post, u, RegF32 { id: i as u32 }) == Some(
                    Cut::point(Storage::F32.decode(b as int)),
                ),
            } by {
                if i != dst_f.id as int {
                    assert(pf[i] == pf2[i]);
                    assert((i as u32) != dst_f.id);
                    assert(u.regs.get(i as u32) == v.regs.get(i as u32));
                }
            }
        },
        _ => {},
    }
}

proof fn lemma_prologue_step(
    s: &OpSpec,
    l: &CoreLaunch,
    ms: &MatchedSpec,
    lines: Seq<FlatPtxLine>,
    inp: &InputState,
    ctx: ThreadContext,
    mem: Map<int, int>,
    init: ThreadState,
    pc: nat,
    pre: ThreadState,
    v: IdealValues,
    t: nat,
    pr: Seq<Option<SymU32>>,
    prd: Seq<Option<SymU64>>,
    pf: Seq<Option<u32>>,
    inst: KernelInst,
    pr2: Seq<Option<SymU32>>,
    prd2: Seq<Option<SymU64>>,
    pf2: Seq<Option<u32>>,
)
    requires
        ms.valid(s, l),
        spec_valid(s),
        t < grid_threads(l),
        ctx.target_arch == l.target_arch,
        ctx.coords == thread_coords(l, t),
        cells::binding(s, inp, l.params@, ctx, mem),
        pc < lines.len(),
        lines[pc as int] == (FlatPtxLine::Inst { inst }),
        prologue_step_spec(ms, s.domain.buffers@.len(), pr, prd, pf, inst) == Some(
            (pr2, prd2, pf2),
        ),
        spec_state_well_formed(pre),
        pre.pc == pc,
        pre.mem == mem,
        pf.len() <= u32::MAX,
        next_prefix(lines, ctx, init, pc, pre),
        ideal_after(lines, ctx, init, pc) == Some(v),
        spec_collect_trace_events(lines, ctx, init, pc) == Seq::<MemoryEvent>::empty(),
        prologue_models(s, l, ms, ctx, t, pre, v, pr, prd, pf),
    ensures
        ({
            let post = spec_trace_state_after(lines, ctx, init, pc + 1);
            let u = ideal_after(lines, ctx, init, pc + 1);
            &&& next_prefix(lines, ctx, init, pc + 1, post)
            &&& post.pc == pc + 1
            &&& post.mem == mem
            &&& post.h.len() == pre.h.len() && post.p.len() == pre.p.len()
            &&& spec_state_well_formed(post)
            &&& u is Some
            &&& spec_collect_trace_events(lines, ctx, init, pc + 1) == Seq::<MemoryEvent>::empty()
            &&& prologue_models(s, l, ms, ctx, t, post, u->Some_0, pr2, prd2, pf2)
        }),
{
    hide(spec_valid);
    hide(MatchedSpec::valid);
    hide(cells::binding);
    hide(next_prefix);
    hide(prologue_exec_spec);
    match inst {
        KernelInst::ReadSpecial { .. }
        | KernelInst::AndB32 { .. }
        | KernelInst::ShrU32 { .. }
        | KernelInst::MadLoU32 { .. }
        | KernelInst::MovU32 { .. } => {
            lemma_prologue_step_r(
                s,
                l,
                ms,
                lines,
                inp,
                ctx,
                mem,
                init,
                pc,
                pre,
                v,
                t,
                pr,
                prd,
                pf,
                inst,
                pr2,
                prd2,
                pf2,
            );
        },
        _ => {
            lemma_prologue_step_rd_f(
                s,
                l,
                ms,
                lines,
                inp,
                ctx,
                mem,
                init,
                pc,
                pre,
                v,
                t,
                pr,
                prd,
                pf,
                inst,
                pr2,
                prd2,
                pf2,
            );
        },
    }
}

pub(super) proof fn lemma_prologue(
    s: &OpSpec,
    l: &CoreLaunch,
    ms: &MatchedSpec,
    p: &KernelProgram,
    inp: &InputState,
    ctx: ThreadContext,
    mem: Map<int, int>,
    t: nat,
    end: nat,
)
    requires
        ms.valid(s, l),
        spec_valid(s),
        t < grid_threads(l),
        ctx.target_arch == l.target_arch,
        ctx.coords == thread_coords(l, t),
        cells::binding(s, inp, l.params@, ctx, mem),
        prologue_exec_spec(ms, s.domain.buffers@.len(), p, kernel_lines(p), end) is Some,
    ensures
        ({
            let lines = kernel_lines(p);
            let init = spec_initial_state_for_program(p, mem);
            let post = spec_trace_state_after(lines, ctx, init, end);
            let u = ideal_after(lines, ctx, init, end);
            let (pr, prd, pf) = prologue_exec_spec(
                ms,
                s.domain.buffers@.len(),
                p,
                lines,
                end,
            )->Some_0;
            &&& next_prefix(lines, ctx, init, end, post)
            &&& post.pc == end
            &&& post.mem == mem
            &&& post.r.len() == p.reg_r_count && post.rd.len() == p.reg_rd_count
            &&& post.f.len() == p.reg_f_count && post.h.len() == p.reg_h_count && post.p.len()
                == p.reg_p_count
            &&& spec_state_well_formed(post)
            &&& u is Some
            &&& spec_collect_trace_events(lines, ctx, init, end) == Seq::<MemoryEvent>::empty()
            &&& prologue_models(s, l, ms, ctx, t, post, u->Some_0, pr, prd, pf)
        }),
    decreases end,
{
    hide(cells::binding);
    hide(next_prefix);
    let lines = kernel_lines(p);
    let init = spec_initial_state_for_program(p, mem);
    if end == 0 {
        reveal(next_prefix);
        assert(spec_mem_well_formed(mem)) by {
            reveal(cells::binding);
        }
        lemma_initial_state_well_formed(p, mem);
    } else {
        let prev = (end - 1) as nat;
        lemma_prologue(s, l, ms, p, inp, ctx, mem, t, prev);
        let pre = spec_trace_state_after(lines, ctx, init, prev);
        let v = ideal_after(lines, ctx, init, prev)->Some_0;
        let (pr, prd, pf) = prologue_exec_spec(ms, s.domain.buffers@.len(), p, lines, prev)->Some_0;
        let (pr2, prd2, pf2) = prologue_exec_spec(
            ms,
            s.domain.buffers@.len(),
            p,
            lines,
            end,
        )->Some_0;
        let inst = lines[prev as int]->Inst_inst;
        lemma_prologue_step(
            s,
            l,
            ms,
            lines,
            inp,
            ctx,
            mem,
            init,
            prev,
            pre,
            v,
            t,
            pr,
            prd,
            pf,
            inst,
            pr2,
            prd2,
            pf2,
        );
    }
}

} // verus!
