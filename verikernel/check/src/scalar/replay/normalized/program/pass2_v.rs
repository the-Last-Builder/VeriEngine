//! Pass-2 V-element load facts and address-derivation proofs.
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

/// Isolated V-buffer cell & address facts for Pass 2 iteration `k`.
pub(super) proof fn lemma_pass2_v_facts(
    s: &OpSpec,
    l: &CoreLaunch,
    ms: &MatchedSpec,
    inp: &InputState,
    ctx: ThreadContext,
    mem: Map<int, int>,
    t: nat,
    k: int,
)
    requires
        ms.valid(s, l),
        spec_valid(s),
        t < grid_threads(l),
        ctx.target_arch == l.target_arch,
        ctx.coords == thread_coords(l, t),
        cells::binding(s, inp, l.params@, ctx, mem),
        0 <= k < ms.geom.time,
    ensures
        ({
            let r = ms.geom.row_at(l, t);
            let dots = row_dots(s, inp, ms, r);
            let scores = row_scores(inp, ms, l.target_arch, r);
            let active = row_active(ms, r);
            let vw = row_v_words(inp, ms, r);
            let sh = make_shift(l.target_arch, scores, active);
            let v_base = ctx.params_u64[ms.v_buf] as int;
            let v_off = r.key(k) * 256;
            let v_row_addr = element::at(s, ctx, ms.v_buf, seq![r.key(k) * 128]);
            let v_addr = element::at(s, ctx, ms.v_buf, seq![r.position(k)]);
            &&& sh.shifted(k)
            &&& sh.ready(32real)
            &&& 0 < ms.geom.time <= 65536
            &&& 0 <= r.key(k) < 0x1_0000_0000
            &&& 0 <= r.component() < 128
            &&& 0 <= v_base && v_base + v_off == v_row_addr && v_row_addr + r.component() * 2
                == v_addr
            &&& 0 <= v_addr && v_addr + 2 <= 18446744073709551616 && v_addr % 2 == 0
            &&& spec_bytes_initialized(mem, v_addr, 2)
            &&& element::load(Storage::Bf16, mem, v_addr) == old_bits(
                inp,
                ms.v_buf as int,
                seq![r.position(k)],
            )
            &&& Storage::Bf16.finite(old_bits(inp, ms.v_buf as int, seq![r.position(k)]))
            &&& Storage::F32.finite(vw[k]) && abs(Storage::F32.decode(vw[k])) <= 1real
            &&& verikernel_model::effects::f32_cell(s, inp, ms.v_buf, seq![r.position(k)])
            &&& verimath_model::opspec::expr::readable_buffer(s, ms.v_buf as int)
            &&& verimath_model::opspec::expr::buffer_dtype_at(s, ms.v_buf as int) == Storage::Bf16
            &&& forall|j: int|
                0 <= j < ms.geom.time ==> #[trigger] scale::scaled(dots[j], scores[j])
            &&& forall|j: int|
                0 <= j < ms.geom.time ==> Storage::F32.finite(#[trigger] vw[j]) && abs(
                    Storage::F32.decode(vw[j]),
                ) <= 1real
            &&& active[0]
        }),
{
    lemma_thread_row(ms.geom, l, t);
    lemma_row_samples_eq(s, l, ms, inp, t);
    let r = ms.geom.row_at(l, t);
    let dots = row_dots(s, inp, ms, r);
    let scores = row_scores(inp, ms, l.target_arch, r);
    let active = row_active(ms, r);
    let sh = make_shift(l.target_arch, scores, active);
    lemma_shift_ready(l.target_arch, active, dots, scores);
    let _ks = crate::model_proofs::hardware_envelope::shift::lemma_shift(sh, 32real);
    lemma_domains(r, k, 0);
    lemma_vector_shape(s, inp, ms.v_buf as int);
    lemma_vector_index(s, inp, ms.v_buf as int, r.key(k) * 128);
    lemma_vector_index(s, inp, ms.v_buf as int, r.position(k));
    lemma_vector_range(s, inp, ms.v_buf as int, r.position(k));
    crate::model_proofs::effects_ownership::ownership::lemma_cell_bounds(
        s,
        inp,
        l.params@,
        ctx,
        mem,
        ms.v_buf,
        seq![r.key(k) * 128],
    );
    crate::model_proofs::effects_ownership::ownership::lemma_cell_bounds(
        s,
        inp,
        l.params@,
        ctx,
        mem,
        ms.v_buf,
        seq![r.position(k)],
    );
    assert(verikernel_model::effects::f32_cell(s, inp, ms.v_buf, seq![r.position(k)]));
    assert(verimath_model::opspec::expr::readable_buffer(s, ms.v_buf as int));
    assert(spec_bytes_initialized(mem, element::at(s, ctx, ms.v_buf, seq![r.position(k)]), 2));
}

/// Pass 2 body part 1 (4 steps): V address calculation + BF16 widening load.
pub(super) proof fn lemma_pass2_v_load(
    s: &OpSpec,
    l: &CoreLaunch,
    ms: &MatchedSpec,
    p: &KernelProgram,
    mp: &MatchedProgram,
    inp: &InputState,
    ctx: ThreadContext,
    mem: Map<int, int>,
    init: ThreadState,
    k_step: nat,
    pre: ThreadState,
    v: IdealValues,
    events: Seq<MemoryEvent>,
    t: nat,
    k: int,
)
    requires
        ms.valid(s, l),
        spec_valid(s),
        t < grid_threads(l),
        ctx.target_arch == l.target_arch,
        ctx.coords == thread_coords(l, t),
        cells::binding(s, inp, l.params@, ctx, mem),
        mp.valid(s, p, ms, kernel_lines(p)),
        0 <= k < ms.geom.time,
        spec_state_well_formed(pre),
        pre.pc == mp.p2_hdr + 22,
        pre.r.len() == p.reg_r_count && pre.rd.len() == p.reg_rd_count && pre.f.len()
            == p.reg_f_count && pre.h.len() == p.reg_h_count && pre.p.len() == p.reg_p_count,
        pre.mem == mem,
        v.words == Map::<int, Cut>::empty(),
        ({
            let r = ms.geom.row_at(l, t);
            &&& pre.rd[mp.v_ptr.id as int] == Some(ctx.params_u64[ms.v_buf] as int)
            &&& pre.rd[mp.comp.id as int] == Some(r.component() * 2)
            &&& pre.r[mp.dot2.key_r.id as int] == Some(r.key(k))
        }),
        next_prefix(kernel_lines(p), ctx, init, k_step, pre),
        ideal_after(kernel_lines(p), ctx, init, k_step) == Some(v),
        spec_collect_trace_events(kernel_lines(p), ctx, init, k_step) == events,
        cells::accesses_allowed(s, inp, ctx, events),
        forall|ei: int| 0 <= ei < events.len() ==> !(#[trigger] events[ei]).is_write,
    ensures
        ({
            let lines = kernel_lines(p);
            let s4 = spec_trace_state_after(lines, ctx, init, k_step + 4);
            let u4 = ideal_after(lines, ctx, init, k_step + 4);
            let ev4 = spec_collect_trace_events(lines, ctx, init, k_step + 4);
            let r = ms.geom.row_at(l, t);
            let dots = row_dots(s, inp, ms, r);
            let active = row_active(ms, r);
            let vw = row_v_words(inp, ms, r);
            let xs = make_samples(dots, active, vw);
            &&& next_prefix(lines, ctx, init, k_step + 4, s4)
            &&& s4.pc == mp.p2_hdr + 26
            &&& spec_state_well_formed(s4)
            &&& s4.mem == mem && s4.r == pre.r && s4.p == pre.p
            &&& s4.rd.len() == pre.rd.len() && s4.f.len() == pre.f.len() && s4.h.len()
                == pre.h.len()
            &&& (forall|id: int|
                0 <= id < pre.rd.len() && mp.live_rd(id as u32) ==> s4.rd[id] == pre.rd[id])
            &&& (forall|id: int|
                0 <= id < pre.f.len() && id != mp.v_f.id as int ==> s4.f[id] == pre.f[id])
            &&& s4.f[mp.v_f.id as int] == Some(vw[k])
            &&& u4 is Some && u4->Some_0.words == Map::<int, Cut>::empty()
            &&& (forall|id: u32|
                id != mp.v_f.id ==> #[trigger] u4->Some_0.regs.get(id) == v.regs.get(id))
            &&& ideal_reg(s4, u4->Some_0, mp.v_f) == Some(xs.values[k])
            &&& cells::accesses_allowed(s, inp, ctx, ev4)
            &&& (forall|ei: int| 0 <= ei < ev4.len() ==> !(#[trigger] ev4[ei]).is_write)
        }),
{
    hide(spec_valid);
    hide(MatchedSpec::valid);
    hide(cells::binding);
    hide(cells::accesses_allowed);
    hide(spec_step);
    hide(ideal_step);
    hide(spec_step_mem_event);
    hide(next_prefix);
    reveal(MatchedProgram::valid_pass2);
    lemma_pass2_v_facts(s, l, ms, inp, ctx, mem, t, k);
    let lines = kernel_lines(p);
    let r = ms.geom.row_at(l, t);
    let v_base = ctx.params_u64[ms.v_buf] as int;
    let v_off = r.key(k) * 256;
    let v_row_addr = element::at(s, ctx, ms.v_buf, seq![r.key(k) * 128]);
    let v_addr = element::at(s, ctx, ms.v_buf, seq![r.position(k)]);

    lemma_step_mul_wide(
        lines,
        ctx,
        init,
        k_step,
        pre,
        v,
        events,
        mp.voff_rd,
        mp.dot2.key_r,
        256,
        r.key(k),
    );
    let s1 = spec_trace_state_after(lines, ctx, init, k_step + 1);
    if !mp.vrow_comm {
        lemma_step_add_u64(
            lines,
            ctx,
            init,
            k_step + 1,
            s1,
            v,
            events,
            mp.vrow_rd,
            mp.v_ptr,
            mp.voff_rd,
            v_base,
            v_off,
        );
    } else {
        lemma_step_add_u64(
            lines,
            ctx,
            init,
            k_step + 1,
            s1,
            v,
            events,
            mp.vrow_rd,
            mp.voff_rd,
            mp.v_ptr,
            v_off,
            v_base,
        );
    }
    let s2 = spec_trace_state_after(lines, ctx, init, k_step + 2);
    if !mp.vaddr_comm {
        lemma_step_add_u64(
            lines,
            ctx,
            init,
            k_step + 2,
            s2,
            v,
            events,
            mp.vaddr_rd,
            mp.vrow_rd,
            mp.comp,
            v_row_addr,
            r.component() * 2,
        );
    } else {
        lemma_step_add_u64(
            lines,
            ctx,
            init,
            k_step + 2,
            s2,
            v,
            events,
            mp.vaddr_rd,
            mp.comp,
            mp.vrow_rd,
            r.component() * 2,
            v_row_addr,
        );
    }
    let s3 = spec_trace_state_after(lines, ctx, init, k_step + 3);
    lemma_step_ld_bf16(
        lines,
        ctx,
        init,
        k_step + 3,
        s3,
        v,
        events,
        mp.v_f,
        mp.v_h,
        mp.vaddr_rd,
        v_addr,
    );
    let s4 = spec_trace_state_after(lines, ctx, init, k_step + 4);
    let ev4 = spec_collect_trace_events(lines, ctx, init, k_step + 4);
    assert(cells::accesses_allowed(s, inp, ctx, ev4)) by {
        reveal(cells::accesses_allowed);
        assert(cells::permitted_at(s, inp, ctx, ev4.last(), ms.v_buf, seq![r.position(k)]));
    }
}

} // verus!
