//! Bound the selected definition before any consumer needs to execute.
use super::*;

verus! {

/// Read the SFU result before the select can overwrite its register, even
/// on a masked visit. Only the selected definition feeds the fold.
pub proof fn lemma_selection(
    r: Run,
    e: weighted::Environment,
    row: grouped::Row,
    b: Inputs,
    s: Schedule,
    x: Shift,
    j: int,
) -> (raw: int)
    requires
        s.wired(r, e, row, b),
        s.ready(r, e, row, b, x),
        0 <= j < row.time,
    ensures
        s.observed(r, x, j),
        ({
            let v = s.visits[j];
            let m = v.result();
            let w = m.word(r);
            let a = x.argument(j);
            let t = Storage::F32;
            &&& spec_current_f(r.before(m.at), v.wiring.regs.exponential) == Ok(raw)
            &&& ex2_approx_ftz_f32(r.ctx.target_arch, a).allows(raw)
            &&& envelope::flushed(a).num <= 0
            &&& t.finite(raw) && 0real <= t.decode(raw) <= 129real / 128real
            &&& envelope::flushed(a).num == 0 ==> raw == 0x3f800000
            &&& m.written(r) && spec_current_f(r.before(m.at + 1), m.reg) == Ok(w)
            &&& w == (if x.active[j] {
                raw
            } else {
                0int
            })
            &&& t.finite(w) && 0real <= t.decode(w) <= 129real / 128real
            &&& x.active[j] && envelope::flushed(a).num == 0 ==> w == 0x3f800000
            &&& x.active[j] && t.decode(x.scores[j]) == t.decode(x.maximum()) ==> w == 0x3f800000
        }),
{
    hide(Schedule::wired);
    hide(Schedule::ready);
    hide(maximum::Pass::observed);
    hide(Definition::reaches);
    hide(Definition::written);
    hide(Definition::word);
    hide(predicate::aligned);
    hide(argument::Wiring::executed);
    hide(argument::Wiring::fetched);
    hide(weight::Input::prepared);
    hide(spec_trace_state_after);
    hide(spec_step);
    hide(trace::path);
    hide(envelope::RationalRange::contains);
    hide(sub_rn_f32);
    hide(mul_rn_f32);
    hide(ex2_approx_ftz_f32);
    lemma_visit(r, e, row, b, s, x, j);
    let v = s.visits[j];
    let m = v.result();
    let raw = r.before(m.at).f[v.wiring.regs.exponential.id as int]->Some_0;
    let a = x.argument(j);
    let q = envelope::flushed(a);
    lemma_binary_value(Storage::F32, a);
    assert(rat_real(rat_zero()) == 0real) by (compute);
    lemma_rat_abs(q);
    assert(q.num <= 0);
    envelope::weight::precision::lemma_precision(r.ctx.target_arch, a, raw);
    if !x.active[j] {
        assert(Storage::F32.finite(0) && Storage::F32.decode(0) == 0real) by (compute);
    }
    raw
}

} // verus!
