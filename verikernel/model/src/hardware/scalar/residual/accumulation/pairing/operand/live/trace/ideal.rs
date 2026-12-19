//! Carry an exact register value along the same fetched path as its physical word.
use super::*;
use crate::ideal::{self as exact_trace, IdealValues};
use verimath_model::analysis;
use verimath_model::rounding::interval::completed;

verus! {

// Only the destination matters. A store may change words, and a write to
// another register may install or remove an override there.
proof fn frame_step(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    pre: ThreadState,
    v: IdealValues,
    w: IdealValues,
    reg: RegF32,
)
    requires
        exact_trace::ideal_step(lines, ctx, pre, v) == Some(w),
        destination(lines[pre.pc as int]) != Some(reg),
    ensures
        v.regs.get(reg.id) == w.regs.get(reg.id),
{
    hide(spec_step);
    hide(exact_trace::ideal_reg);
    hide(exact_trace::ideal_f32);
    hide(exact_trace::operand_override);
    hide(exact_trace::store_provenance);
    if let FlatPtxLine::Inst { inst } = lines[pre.pc as int] {
        assert(exact_trace::ideal_transfer(inst, pre, v) == Some(w));
        match inst {
            KernelInst::MovF32 { dst_f, .. }
            | KernelInst::SelpF32 { dst_f, .. }
            | KernelInst::LdGlobalF32 { dst_f, .. }
            | KernelInst::LdGlobalBf16ToF32 { dst_f, .. }
            | KernelInst::AddRnF32 { dst_f, .. }
            | KernelInst::SubRnF32 { dst_f, .. }
            | KernelInst::MulRnF32 { dst_f, .. }
            | KernelInst::FmaRnF32 { dst_f, .. }
            | KernelInst::MaxF32 { dst_f, .. }
            | KernelInst::Ex2ApproxF32 { dst_f, ftz: true, .. }
            | KernelInst::RcpApproxFtzF32 { dst_f, .. } => {
                assert(dst_f.id != reg.id);
            },
            _ => assert(w.regs == v.regs),
        }
    }
}

/// No ideal step is required at the use itself. Equality includes missing
/// overrides, reads falling back to the physical word, and failed reads.
pub proof fn lemma_carry(r: Run, def: nat, use_at: nat, reg: RegF32)
    requires
        clear(r, def, use_at, reg),
        exact_trace::ideal_after(r.lines, r.ctx, r.init, use_at) is Some,
    ensures
        exact_trace::ideal_after(r.lines, r.ctx, r.init, def + 1) is Some,
        ({
            let v = exact_trace::ideal_after(r.lines, r.ctx, r.init, def + 1)->Some_0;
            let w = exact_trace::ideal_after(r.lines, r.ctx, r.init, use_at)->Some_0;
            &&& v.regs.get(reg.id) == w.regs.get(reg.id)
            &&& exact_trace::ideal_reg(r.before(def + 1), v, reg) == exact_trace::ideal_reg(
                r.before(use_at),
                w,
                reg,
            )
        }),
    decreases use_at - def,
{
    hide(spec_step);
    hide(spec_trace_state_after);
    hide(exact_trace::ideal_transfer);
    hide(exact_trace::ideal_f32);
    if def + 1 < use_at {
        let k = (use_at - 1) as nat;
        exact_trace::lemma_ideal_prefix(r.lines, r.ctx, r.init, use_at, k);
        lemma_carry(r, def, k, reg);
        let v = exact_trace::ideal_after(r.lines, r.ctx, r.init, k)->Some_0;
        let w = exact_trace::ideal_after(r.lines, r.ctx, r.init, use_at)->Some_0;
        frame_step(r.lines, r.ctx, r.before(k), v, w, reg);
        // The override is only half the lookup. In particular, None must
        // decode the same physical bits (or encounter the same read error).
        lemma_path(r, k);
        super::lemma_carry(r, def, use_at, reg, k);
    }
}

// A legitimate rounded literal whose exact value lies above its encoding.
proof fn inexact_scale()
    ensures
        (Constant::InvSqrt { n: 128 }).rounds_to(0x3db504f3),
        Storage::F32.finite(0x3db504f3),
        (Constant::InvSqrt { n: 128 }).exact() != Cut::point(Storage::F32.decode(0x3db504f3)),
{
    completed::lemma_inverse_root_nearest();
    let q = 11863283real / 134217728real;
    reveal(vstd::arithmetic::power::pow);
    assert(Storage::F32.finite(0x3db504f3) && Storage::F32.decode(0x3db504f3) == 11863283real
        / 134217728real) by (compute);
    analysis::lemma_point(128real);
    analysis::root::lemma_inverse_root_order(Cut::point(128real), q);
    assert(128real < 1real / (q * q)) by (nonlinear_arith)
        requires
            q == 11863283real / 134217728real,
    ;
    assert(Cut::point(128real).below(1real / (q * q))) by {
        assert(!Cut::point(128real).above(128real));
    }
    assert((Constant::InvSqrt { n: 128 }).exact().above(q));
    assert(!Cut::point(q).above(q));
}

// Overwriting the scale with raw bits preserves its physical word but
// changes both projections of ideal provenance. A distinct destination
// carries the scale, and the untouched slot remains uninitialized.
proof fn same_word(ctx: ThreadContext, overwrite: bool) {
    hide(Storage::finite);
    hide(Storage::decode);
    inexact_scale();
    let reg = RegF32 { id: 0 };
    let untouched = RegF32 { id: 2 };
    let bits = 0x3db504f3u32;
    let value = Constant::InvSqrt { n: 128 };
    let lines = seq![
        FlatPtxLine::Inst {
            inst: KernelInst::MovF32 { dst_f: reg, src_f32: F32Operand::Rounded { value, bits } },
        },
        FlatPtxLine::Inst {
            inst: KernelInst::MovF32 {
                dst_f: if overwrite {
                    reg
                } else {
                    RegF32 { id: 1 }
                },
                src_f32: F32Operand::Bits { bits },
            },
        },
    ];
    let init = spec_initial_state_for_counts(0, 0, 0, 0, 3, Map::empty());
    let r = Run { params: seq![], lines, ctx, init };
    reveal_with_fuel(spec_trace_state_after, 3);
    reveal_with_fuel(exact_trace::ideal_after, 3);
    assert(r.before(1).pc == 1);
    assert(spec_current_f(r.before(1), reg) == Ok(bits as int));
    assert(spec_current_f(r.before(2), reg) == Ok(bits as int));
    assert(exact_trace::ideal_after(lines, ctx, init, 1) is Some);
    assert(exact_trace::ideal_after(lines, ctx, init, 2) is Some);
    let v = exact_trace::ideal_after(lines, ctx, init, 1)->Some_0;
    let w = exact_trace::ideal_after(lines, ctx, init, 2)->Some_0;
    assert(v.regs.get(reg.id) == Some(value.exact()));
    assert(exact_trace::ideal_reg(r.before(1), v, reg) == Some(value.exact()));
    if overwrite {
        assert(!clear(r, 0, 2, reg));
        assert(w.regs.get(reg.id) == None);
        assert(exact_trace::ideal_reg(r.before(2), w, reg) != Some(value.exact()));
    } else {
        lemma_carry(r, 0, 2, reg);
        assert(exact_trace::ideal_reg(r.before(2), w, reg) == Some(value.exact()));
    }
    lemma_carry(r, 0, 2, untouched);
    assert(v.regs.get(untouched.id) == None);
    assert(exact_trace::ideal_reg(r.before(1), v, untouched) == None);
    assert(exact_trace::ideal_reg(r.before(2), w, untouched) == None);
}

} // verus!
