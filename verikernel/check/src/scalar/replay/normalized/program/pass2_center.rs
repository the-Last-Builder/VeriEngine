//! Pass-2 score centering proofs.
use super::super::dot::*;
use super::super::error::*;
use super::super::geometry::*;
use super::super::spec::*;
use super::super::steps::*;
use super::pass2_v::*;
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

/// Isolated minimal shift facts for Pass 2 `selp` + `sub` (no `forall` quantifiers!).
proof fn lemma_pass2_center_facts(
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
            let sh = make_shift(l.target_arch, scores, active);
            &&& sh.shifted(k)
            &&& scale::scaled(dots[k], scores[k])
            &&& sub_rn_f32(l.target_arch, sh.source(k), sh.maximum()) == ScalarResult::Finite(
                set![sh.delta(k)],
            )
            &&& sh.source(k) == (if k > r.i() {
                sh.maximum()
            } else {
                scores[k]
            })
        }),
{
    lemma_pass2_v_facts(s, l, ms, inp, ctx, mem, t, k);
}

/// Pass 2 body part 2a (2 steps): causal mask selp + sub.
pub(super) proof fn lemma_pass2_center(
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
    s4: ThreadState,
    v4: IdealValues,
    ev4: Seq<MemoryEvent>,
    t: nat,
    k: int,
    m_ideal: Cut,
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
        m_ideal.wf(),
        spec_state_well_formed(s4),
        s4.pc == mp.p2_hdr + 26,
        s4.r.len() == p.reg_r_count && s4.rd.len() == p.reg_rd_count && s4.f.len() == p.reg_f_count
            && s4.h.len() == p.reg_h_count && s4.p.len() == p.reg_p_count,
        s4.mem == mem,
        v4.words == Map::<int, Cut>::empty(),
        ({
            let r = ms.geom.row_at(l, t);
            let dots = row_dots(s, inp, ms, r);
            let scores = row_scores(inp, ms, l.target_arch, r);
            let active = row_active(ms, r);
            let sh = make_shift(l.target_arch, scores, active);
            &&& s4.f[mp.dot2.score_f.id as int] == Some(scores[k])
            &&& ideal_reg(s4, v4, mp.dot2.score_f) == Some(scale::ideal(dots[k]))
            &&& s4.p[mp.dot2.mask_p.id as int] == Some(k > r.i())
            &&& s4.f[mp.max_f.id as int] == Some(sh.maximum())
            &&& ideal_reg(s4, v4, mp.max_f) == Some(m_ideal)
        }),
        next_prefix(kernel_lines(p), ctx, init, k_step, s4),
        ideal_after(kernel_lines(p), ctx, init, k_step) == Some(v4),
        spec_collect_trace_events(kernel_lines(p), ctx, init, k_step) == ev4,
    ensures
        ({
            let lines = kernel_lines(p);
            let s6 = spec_trace_state_after(lines, ctx, init, k_step + 2);
            let u6 = ideal_after(lines, ctx, init, k_step + 2);
            let r = ms.geom.row_at(l, t);
            let dots = row_dots(s, inp, ms, r);
            let scores = row_scores(inp, ms, l.target_arch, r);
            let active = row_active(ms, r);
            let sh = make_shift(l.target_arch, scores, active);
            let pres_ideal = if k > r.i() {
                m_ideal
            } else {
                scale::ideal(dots[k])
            };
            &&& next_prefix(lines, ctx, init, k_step + 2, s6)
            &&& s6.pc == mp.p2_hdr + 28
            &&& spec_state_well_formed(s6)
            &&& s6.mem == mem && s6.r == s4.r && s6.rd == s4.rd && s6.h == s4.h && s6.p == s4.p
            &&& s6.f.len() == s4.f.len()
            &&& s6.f[mp.max_f.id as int] == s4.f[mp.max_f.id as int]
            &&& s6.f[mp.num_f.id as int] == s4.f[mp.num_f.id as int]
            &&& s6.f[mp.mass_f.id as int] == s4.f[mp.mass_f.id as int]
            &&& s6.f[mp.v_f.id as int] == s4.f[mp.v_f.id as int]
            &&& s6.f[mp.cent_f.id as int] == Some(sh.delta(k))
            &&& u6 is Some && u6->Some_0.words == Map::<int, Cut>::empty()
            &&& ideal_reg(s6, u6->Some_0, mp.max_f) == ideal_reg(s4, v4, mp.max_f)
            &&& ideal_reg(s6, u6->Some_0, mp.num_f) == ideal_reg(s4, v4, mp.num_f)
            &&& ideal_reg(s6, u6->Some_0, mp.mass_f) == ideal_reg(s4, v4, mp.mass_f)
            &&& ideal_reg(s6, u6->Some_0, mp.v_f) == ideal_reg(s4, v4, mp.v_f)
            &&& ideal_reg(s6, u6->Some_0, mp.cent_f) == Some(pres_ideal.sub(m_ideal))
            &&& spec_collect_trace_events(lines, ctx, init, k_step + 2) == ev4
        }),
{
    hide(spec_valid);
    hide(MatchedSpec::valid);
    hide(cells::binding);
    hide(spec_step);
    hide(ideal_step);
    hide(spec_step_mem_event);
    hide(next_prefix);
    reveal(MatchedProgram::valid_pass2);
    lemma_pass2_center_facts(s, l, ms, inp, ctx, mem, t, k);
    let lines = kernel_lines(p);
    let r = ms.geom.row_at(l, t);
    let dots = row_dots(s, inp, ms, r);
    let scores = row_scores(inp, ms, l.target_arch, r);
    let active = row_active(ms, r);
    let sh = make_shift(l.target_arch, scores, active);

    let sc_ideal = scale::ideal(dots[k]);
    let pres_ideal = if k > r.i() {
        m_ideal
    } else {
        sc_ideal
    };
    lemma_step_selp_reg(
        lines,
        ctx,
        init,
        k_step,
        s4,
        v4,
        ev4,
        mp.pres2_f,
        mp.max_f,
        mp.dot2.score_f,
        mp.dot2.mask_p,
        k > r.i(),
        sh.maximum(),
        scores[k],
        m_ideal,
        sc_ideal,
    );
    let s5 = spec_trace_state_after(lines, ctx, init, k_step + 1);
    let v5 = ideal_after(lines, ctx, init, k_step + 1)->Some_0;
    assert(v5.regs.get(mp.max_f.id) == v4.regs.get(mp.max_f.id));
    assert(v5.regs.get(mp.num_f.id) == v4.regs.get(mp.num_f.id));
    assert(v5.regs.get(mp.mass_f.id) == v4.regs.get(mp.mass_f.id));
    assert(v5.regs.get(mp.v_f.id) == v4.regs.get(mp.v_f.id));

    let sub_inst = lines[mp.p2_hdr as int + 27]->Inst_inst;
    let res_sub = sub_rn_f32(l.target_arch, sh.source(k), sh.maximum());
    assert(res_sub.allows(sh.delta(k)));
    assert(spec_scalar_result(sub_inst, l.target_arch, s5) == Ok(res_sub)) by {
        reveal(spec_scalar_result);
    }
    let cent_ideal = pres_ideal.sub(m_ideal);
    assert(ideal_transfer(sub_inst, s5, v5) == Some(
        write_ideal_reg(v5, mp.cent_f, Some(cent_ideal)),
    ));
    lemma_step_scalar_arith(
        lines,
        ctx,
        init,
        k_step + 1,
        s5,
        v5,
        ev4,
        sub_inst,
        mp.cent_f,
        res_sub,
        cent_ideal,
    );
    let s6 = spec_trace_state_after(lines, ctx, init, k_step + 2);
    let u6 = ideal_after(lines, ctx, init, k_step + 2)->Some_0;
    assert(res_sub.allows(s6.f[mp.cent_f.id as int]->Some_0));
    assert(s6.f[mp.cent_f.id as int] == Some(sh.delta(k)));
    assert(u6.regs.get(mp.max_f.id) == v4.regs.get(mp.max_f.id));
    assert(u6.regs.get(mp.num_f.id) == v4.regs.get(mp.num_f.id));
    assert(u6.regs.get(mp.mass_f.id) == v4.regs.get(mp.mass_f.id));
    assert(u6.regs.get(mp.v_f.id) == v4.regs.get(mp.v_f.id));
}

} // verus!
