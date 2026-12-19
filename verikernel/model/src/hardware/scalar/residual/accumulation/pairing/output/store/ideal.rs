//! The final store carries the exact quotient, including through BF16 narrowing.
use super::*;
use crate::ideal::{self, IdealValues};

verus! {

proof fn advance(r: Run, k: nat, inst: KernelInst, v: IdealValues, next: IdealValues)
    requires
        ideal::ideal_after(r.lines, r.ctx, r.init, k) == Some(v),
        r.before(k).pc < r.lines.len(),
        r.lines[r.before(k).pc as int] == (FlatPtxLine::Inst { inst }),
        spec_step(r.lines, r.ctx, r.before(k)) == StepOutcome::Next(r.before(k + 1)),
        ideal::ideal_transfer(inst, r.before(k), v) == Some(next),
    ensures
        ideal::ideal_after(r.lines, r.ctx, r.init, k + 1) == Some(next),
{
    hide(spec_step);
    hide(spec_trace_state_after);
    hide(ideal::ideal_transfer);
    assert(ideal::ideal_step(r.lines, r.ctx, r.before(k), v) == Some(next));
}

pub proof fn lemma_quotient(
    r: Run,
    k: nat,
    tail: Tail,
    p: Pair,
    address: int,
    v: IdealValues,
    m: Cut,
    z: Cut,
)
    requires
        tail.fetch(r.lines, r.before(k), address),
        tail.committed(r, k, p, address),
        address % element::width(tail.dtype()) as int == 0,
        tail.dtype().finite(element::load(tail.dtype(), r.before(k + 3).mem, address)),
        ideal::ideal_after(r.lines, r.ctx, r.init, k) == Some(v),
        m.wf(),
        m.above(0real),
        z.wf(),
        ideal::ideal_reg(r.before(k), v, tail.regs.mass) == Some(m),
        ideal::ideal_reg(r.before(k), v, tail.regs.numerator) == Some(z),
    ensures
        ideal::ideal_after(r.lines, r.ctx, r.init, k + 3) matches Some(ending) && {
            let exact = z.mul(m.reciprocal());
            &&& ending.words.get(address) == Some(exact)
            &&& ideal::ideal_cell(r.before(k + 3), ending, tail.dtype(), address) == Some(exact)
        },
{
    hide(spec_step);
    hide(spec_trace_state_after);
    hide(spec_step_mem_event);
    hide(spec_bytes_initialized);
    hide(spec_load_u32_le);
    hide(spec_load_u16_le);
    hide(Storage::finite);
    hide(Storage::decode);
    hide(rcp_approx_ftz_f32);
    hide(mul_rn_f32);
    hide(cvt_rn_bf16_f32);
    hide(op::spec_resolve_scalar);
    hide(packed::rounded);
    hide(trace::path);
    hide(ideal::ideal_after);
    let regs = tail.regs;
    let s = r.before(k);
    let mid = r.before(k + 1);
    let pre = r.before(k + 2);
    let reciprocal = mid.f[regs.reciprocal.id as int]->Some_0;
    normalization::lemma_radius(
        r.ctx.target_arch,
        p.numerator,
        p.mass,
        reciprocal,
        tail.word(r, k),
    );
    ideal::sfu::lemma_reciprocal(s, v, regs.mass, regs.reciprocal, m);
    let first = ideal::write_ideal_reg(v, regs.reciprocal, Some(m.reciprocal()));
    advance(r, k, regs.rcp(), v, first);

    // Read both operands before replacing either possible multiply destination.
    assert(spec_current_f(mid, regs.numerator) == spec_current_f(s, regs.numerator));
    assert(ideal::ideal_reg(mid, first, regs.numerator) == Some(z));
    assert(ideal::ideal_reg(mid, first, regs.reciprocal) == Some(m.reciprocal()));
    let exact = z.mul(m.reciprocal());
    let second = ideal::write_ideal_reg(first, regs.quotient, Some(exact));
    advance(r, k + 1, regs.mul(), first, second);
    assert(ideal::ideal_reg(pre, second, regs.quotient) == Some(exact));
    assert(ideal::store_provenance(tail.instruction(), pre, second) == Some(Some(exact)));
    let ending = IdealValues { words: second.words.insert(address, exact), ..second };
    advance(r, k + 2, tail.instruction(), second, ending);
    assert(ending.words.get(address) == Some(exact));
}

} // verus!
