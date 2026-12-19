//! The rounded scale carries mathematical provenance. The physical block
//! alone also accepts a raw word, which need not denote the same real.
use super::*;
use crate::ideal::{self, IdealValues};
use verimath_model::analysis;

verus! {

pub open spec fn annotated(line: FlatPtxLine) -> bool {
    line matches FlatPtxLine::Inst {
        inst: KernelInst::MulRnF32 {
            rhs_f32: F32Operand::Rounded { value: Constant::InvLog { n: 2 }, .. },
            ..
        },
    }
}

proof fn same_word(dst: RegF32, src: RegF32, bits: u32)
    ensures
        ({
            let raw = FlatPtxLine::Inst {
                inst: KernelInst::MulRnF32 {
                    dst_f: dst,
                    lhs_f: src,
                    rhs_f32: F32Operand::Bits { bits },
                },
            };
            let rounded = FlatPtxLine::Inst {
                inst: KernelInst::MulRnF32 {
                    dst_f: dst,
                    lhs_f: src,
                    rhs_f32: F32Operand::Rounded { value: Constant::InvLog { n: 2 }, bits },
                },
            };
            &&& scales(raw, dst, src, bits) && scales(rounded, dst, src, bits)
            &&& !annotated(raw) && annotated(rounded)
        }),
{
}

proof fn advance(r: Run, j: nat, end: nat, inst: KernelInst, v: IdealValues, out: IdealValues)
    requires
        trace::path(r, end),
        j < end,
        r.before(j).pc < r.lines.len(),
        r.lines[r.before(j).pc as int] == (FlatPtxLine::Inst { inst }),
        ideal::ideal_after(r.lines, r.ctx, r.init, j) == Some(v),
        ideal::ideal_transfer(inst, r.before(j), v) == Some(out),
    ensures
        ideal::ideal_after(r.lines, r.ctx, r.init, j + 1) == Some(out),
{
    hide(spec_step);
    hide(spec_trace_state_after);
    hide(ideal::ideal_transfer);
    assert(spec_step(r.lines, r.ctx, r.before(j)) == StepOutcome::Next(r.before(j + 1)));
    assert(ideal::ideal_step(r.lines, r.ctx, r.before(j), v) == Some(out));
}

proof fn center(
    r: Run,
    n: nat,
    w: Wiring,
    x: shift::Shift,
    i: int,
    v: IdealValues,
    a: Cut,
    h: Cut,
) -> (d: IdealValues)
    requires
        w.fetched(r, n, x, i),
        w.executed(r, n, x, i),
        x.shifted(i),
        ideal::ideal_after(r.lines, r.ctx, r.init, n) == Some(v),
        ideal::ideal_reg(r.before(n), v, w.maximum) == Some(h),
        x.active[i] ==> ideal::ideal_reg(r.before(n), v, w.score) == Some(a),
    ensures
        ideal::ideal_after(r.lines, r.ctx, r.init, n + 2) == Some(d),
        ideal::ideal_reg(r.before(n + 2), d, w.delta) == Some(
            (if x.active[i] {
                a
            } else {
                h
            }).sub(h),
        ),
{
    hide(spec_step);
    hide(spec_trace_state_after);
    hide(Storage::finite);
    hide(Storage::decode);
    hide(sub_rn_f32);
    hide(mul_rn_f32);
    hide(ex2_approx_ftz_f32);
    let src = if x.active[i] {
        w.score
    } else {
        w.maximum
    };
    let score = if x.active[i] {
        a
    } else {
        h
    };
    let p = ideal::write_ideal_reg(v, w.present, v.regs.get(src.id));
    advance(r, n, n + 5, w.choose_score(), v, p);
    assert(w.present.id != w.maximum.id);
    assert(p.regs.get(w.present.id) == v.regs.get(src.id));
    assert(ideal::ideal_reg(r.before(n + 1), p, w.present) == Some(score));
    assert(ideal::ideal_reg(r.before(n + 1), p, w.maximum) == Some(h));
    let d = ideal::write_ideal_reg(p, w.delta, Some(score.sub(h)));
    advance(r, n + 1, n + 5, w.subtract(), p, d);
    d
}

/// No ideal score is needed on the masked arm. It still computes the
/// exponential of h - h before the literal +0 clears the last override.
pub proof fn lemma_weight(
    r: Run,
    n: nat,
    w: Wiring,
    x: shift::Shift,
    span: real,
    i: int,
    v: IdealValues,
    a: Cut,
    h: Cut,
) -> (out: IdealValues)
    requires
        x.ready(span),
        0 <= i < x.scores.len(),
        w.fetched(r, n, x, i),
        annotated(r.lines[r.before(n).pc as int + 2]),
        ideal::ideal_after(r.lines, r.ctx, r.init, n) == Some(v),
        h.wf(),
        ideal::ideal_reg(r.before(n), v, w.maximum) == Some(h),
        x.active[i] ==> a.wf() && ideal::ideal_reg(r.before(n), v, w.score) == Some(a),
    ensures
        ideal::ideal_after(r.lines, r.ctx, r.init, n + 5) == Some(out),
        ({
            let y = if x.active[i] {
                a.sub(h).exp()
            } else {
                Cut::point(0real)
            };
            &&& ideal::ideal_reg(r.before(n + 5), out, w.regs.weight) == Some(y)
            &&& y.wf() && y.above(0real) == x.active[i]
            &&& !x.active[i] ==> !out.regs.contains_key(w.regs.weight.id)
        }),
{
    hide(spec_step);
    hide(spec_trace_state_after);
    hide(sub_rn_f32);
    hide(mul_rn_f32);
    hide(ex2_approx_ftz_f32);
    hide(Cut::wf);
    hide(Input::range);
    super::lemma_execute(r, n, w, x, span, i);
    let d = center(r, n, w, x, i, v, a, h);
    let score = if x.active[i] {
        a
    } else {
        h
    };
    let regs = w.regs;
    let scale = Constant::InvLog { n: 2 };
    let bits = x.scale as u32;
    lemma2_to64();
    assert(bits as int == x.scale);
    let mul = KernelInst::MulRnF32 {
        dst_f: regs.src,
        lhs_f: w.delta,
        rhs_f32: F32Operand::Rounded { value: scale, bits },
    };
    assert(r.lines[r.before(n + 2).pc as int] == (FlatPtxLine::Inst { inst: mul }));
    ideal::sfu::lemma_scaled_exponent(
        r.before(n + 2),
        r.before(n + 3),
        d,
        w.delta,
        regs.src,
        regs.exponential,
        bits,
        score,
        h,
    );
    let delta = score.sub(h);
    let product = ideal::write_ideal_reg(d, regs.src, Some(delta.mul(scale.exact())));
    advance(r, n + 2, n + 5, mul, d, product);
    let e = ideal::write_ideal_reg(product, regs.exponential, Some(delta.exp()));
    advance(r, n + 3, n + 5, regs.exp(), product, e);
    let out = ideal::write_ideal_reg(
        e,
        regs.weight,
        if x.active[i] {
            Some(delta.exp())
        } else {
            None
        },
    );
    assert(spec_current_p(r.before(n + 4), regs.mask) == Ok(!x.active[i]));
    advance(r, n + 4, n + 5, regs.select(), e, out);
    if !x.active[i] {
        analysis::lemma_point(0real);
        reveal(vstd::arithmetic::power::pow);
        assert(Storage::F32.decode(0) == 0real) by (compute);
    }
    out
}

} // verus!
