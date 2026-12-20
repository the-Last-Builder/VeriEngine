//! Output accuracy bridge (`DotLoopErrorPlan` -> `reference_finite_storable`,
//! `quantity::agrees`, and `value_within`) shared by `GlobalStore` and `TmaStoreS2g` epilogues.
use crate::tiled::contraction_eval::*;
use crate::tiled::dot_error::*;
use verikernel_model::hardware::scalar::*;
use verikernel_model::launch::TargetArch;
use verikernel_model::satisfaction::*;
use verimath_model::analysis::Cut;
use verimath_model::number::*;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::{OpSpec, Storage, TolerancePolicy};
use verimath_model::CoreDy;
use vstd::prelude::*;

verus! {

/// Bundled 2D output accuracy arguments (`<= 5` args per lemma).
pub ghost struct WgOutAccArgs {
    pub arch: TargetArch,
    pub cs: ContractionSpec,
    pub err: DotLoopErrorPlan,
    pub row: int,
    pub col: int,
    pub k_full: nat,
    pub steps: nat,
    pub f32_bits: int,
}

/// Bridges a finished `Bf16Dot` accumulator (`steps <= err.steps_max`, `16 * steps == k_full`,
/// unscaled 2D contraction) to `reference_finite_storable`, `quantity::agrees`, and `value_within`.
pub proof fn lemma_wg_dot_output_ok(s: &OpSpec, inp: &InputState, a: WgOutAccArgs)
    requires
        a.cs.valid(s),
        input_valid(s, inp),
        a.cs.batch_dims@.len() == 0,
        a.cs.epilogue is Identity,
        a.cs.out_dtype is F32 || a.cs.out_dtype is Bf16,
        0 <= a.row < a.cs.m_dim.eval(inp) && 0 <= a.col < a.cs.n_dim.eval(inp),
        a.k_full == a.cs.k_dim.eval(inp) as nat,
        16nat * a.steps == a.k_full && a.steps <= a.err.steps_max,
        a.err.sound(
            a.arch,
            a.cs.bound_lhs,
            a.cs.bound_rhs,
            a.cs.out_dtype,
            a.cs.k_dim.max_val(),
            a.cs.abs_tol,
            false,
            CoreDy { m: 1, e: 0 },
        ),
        Storage::F32.finite(a.f32_bits),
        ({
            let raw = contraction_exact_real(
                inp,
                a.cs.lhs_buf as int,
                a.cs.rhs_buf as int,
                Seq::empty(),
                a.row,
                a.col,
                a.k_full,
            );
            &&& abs(raw) <= (a.steps as real) * real_dy(a.err.block_mag)
            &&& abs(Storage::F32.decode(a.f32_bits) - raw) <= (a.steps as real) * real_dy(
                a.err.eps_step,
            )
        }),
    ensures
        ({
            let pos = seq![a.row, a.col];
            let raw = contraction_exact_real(
                inp,
                a.cs.lhs_buf as int,
                a.cs.rhs_buf as int,
                Seq::empty(),
                a.row,
                a.col,
                a.k_full,
            );
            let ideal_c = Cut::point(raw);
            let ref_v = eval_expr(s, inp, pos, Seq::empty(), &s.math.outputs@[0].body);
            let pol = TolerancePolicy::Bounded {
                abs_tol: a.cs.abs_tol,
                rel_tol: a.cs.rel_tol,
                scale: a.cs.scale,
            };
            &&& inside(buffer_shape(s, inp, a.cs.out_buf as int), pos)
            &&& reference_finite_storable(a.cs.out_dtype, ref_v)
            &&& quantity::agrees(ref_v, Some(ideal_c))
            &&& if a.cs.out_dtype is Bf16 {
                &&& Storage::Bf16.castable(Storage::F32.decode(a.f32_bits))
                &&& (exists|b16: int| #[trigger] cvt_rn_bf16_f32(a.arch, a.f32_bits).allows(b16))
                &&& (forall|b16: int| #[trigger]
                    cvt_rn_bf16_f32(a.arch, a.f32_bits).allows(b16) ==> Storage::Bf16.finite(b16)
                        && abs(Storage::Bf16.decode(b16) - raw) <= real_dy(a.err.total_err)
                        && value_within(&pol, Storage::Bf16.decode(b16), ref_v))
            } else {
                &&& abs(Storage::F32.decode(a.f32_bits) - raw) <= real_dy(a.err.total_err)
                &&& value_within(&pol, Storage::F32.decode(a.f32_bits), ref_v)
            }
        }),
{
    let pos = seq![a.row, a.col];
    let inp_v = *inp;
    assert(eval_dims(a.cs.batch_dims@, &inp_v) =~= Seq::<int>::empty());
    let out_sh = buffer_shape(s, &inp_v, a.cs.out_buf as int);
    assert(out_sh =~= seq![a.cs.m_dim.eval(&inp_v), a.cs.n_dim.eval(&inp_v)]);
    assert(inside(out_sh, pos));
    assert(pos.subrange(0, 0) =~= Seq::<int>::empty());
    let ev = out_expr_eval(s, &inp_v, pos);
    let raw = contraction_exact_real(
        &inp_v,
        a.cs.lhs_buf as int,
        a.cs.rhs_buf as int,
        Seq::empty(),
        a.row,
        a.col,
        a.k_full,
    );
    assert(ev is Real && ev->Real_0.valid && ev->Real_0.mag >= 0real && ev->Real_0.x == raw);
    let exact_mag = ev->Real_0.mag;
    assert(ev == Value::Real(Number { x: raw, mag: exact_mag, valid: true }));
    let bm = real_dy(a.err.block_mag);
    let es = real_dy(a.err.eps_step);
    let mc = real_dy(a.err.mag_cap);
    let omc = real_dy(a.err.out_mag_cap);
    let v = Storage::F32.decode(a.f32_bits);
    assert(abs(raw) <= omc && abs(v) <= omc && abs(v - raw) <= (a.err.steps_max as real) * es)
        by (nonlinear_arith)
        requires
            0 <= a.steps <= a.err.steps_max,
            bm >= 0real && es >= 0real && mc >= 0real && omc >= 0real,
            abs(raw) <= (a.steps as real) * bm,
            abs(v - raw) <= (a.steps as real) * es,
            (a.err.steps_max as real) * bm + (a.err.steps_max as real) * es + bm <= mc,
            1real * mc + 0real <= omc,
            abs(v) <= abs(raw) + abs(v - raw),
    ;
    let zero_dy = CoreDy { m: 0, e: 0 };
    assert(real_dy(zero_dy) == 0real) by {
        verimath_check::model_proofs::opspec::value::lemma_dy_scale(zero_dy);
        assert((0 as real) * two(0) == 0real) by (nonlinear_arith);
    }
    assert(real_dy(a.err.total_err) >= 0real) by {
        let p = verikernel_model::hardware::spec_hw_profile(a.arch);
        match a.arch {
            TargetArch::Sm90 | TargetArch::Sm90a => {},
            TargetArch::Sm120 | TargetArch::Sm120a => {},
        }
        verimath_check::model_proofs::opspec::value::lemma_dy_scale(p.bf16_cast_rel);
        verimath_check::model_proofs::opspec::value::lemma_dy_scale(p.bf16_cast_abs);
        verimath_check::model_proofs::rounding::lemma_scale(p.bf16_cast_rel.e as int);
        verimath_check::model_proofs::rounding::lemma_scale(p.bf16_cast_abs.e as int);
        assert(real_dy(p.bf16_cast_rel) >= 0real && real_dy(p.bf16_cast_abs) >= 0real)
            by (nonlinear_arith)
            requires
                real_dy(p.bf16_cast_rel) == (p.bf16_cast_rel.m as real) * two(
                    p.bf16_cast_rel.e as int,
                ),
                real_dy(p.bf16_cast_abs) == (p.bf16_cast_abs.m as real) * two(
                    p.bf16_cast_abs.e as int,
                ),
                p.bf16_cast_rel.m >= 0 && p.bf16_cast_abs.m >= 0,
                two(p.bf16_cast_rel.e as int) > 0real,
                two(p.bf16_cast_abs.e as int) > 0real,
        ;
        assert((a.err.steps_max as real) * es >= 0real && real_dy(p.bf16_cast_rel) * omc >= 0real)
            by (nonlinear_arith)
            requires
                es >= 0real && omc >= 0real && real_dy(p.bf16_cast_rel) >= 0real,
        ;
    }
    lemma_dot_output_ok(
        &a.err,
        a.arch,
        a.cs.bound_lhs,
        a.cs.bound_rhs,
        a.cs.out_dtype,
        a.cs.k_dim.max_val(),
        a.cs.abs_tol,
        a.cs.rel_tol,
        a.cs.scale,
        false,
        CoreDy { m: 1, e: 0 },
        a.f32_bits,
        raw,
        exact_mag,
    );
    lemma_dot_output_ok(
        &a.err,
        a.arch,
        a.cs.bound_lhs,
        a.cs.bound_rhs,
        a.cs.out_dtype,
        a.cs.k_dim.max_val(),
        a.err.total_err,
        zero_dy,
        a.cs.scale,
        false,
        CoreDy { m: 1, e: 0 },
        a.f32_bits,
        raw,
        exact_mag,
    );
}

/// Bridges `abs(out_dtype.decode(bits) - raw) <= total_err` (from `wg_out_bytes_ok`)
/// to `reference_finite_storable`, `quantity::agrees`, and `value_within` for `cta_family`.
pub proof fn lemma_wg_out_err_to_spec(s: &OpSpec, inp: &InputState, a: WgOutAccArgs, bits: int)
    requires
        a.cs.valid(s),
        input_valid(s, inp),
        a.cs.batch_dims@.len() == 0 && a.cs.epilogue is Identity,
        a.cs.out_dtype is F32 || a.cs.out_dtype is Bf16,
        0 <= a.row < a.cs.m_dim.eval(inp) && 0 <= a.col < a.cs.n_dim.eval(inp),
        a.k_full == a.cs.k_dim.eval(inp) as nat && 16nat * a.steps == a.k_full && a.steps
            <= a.err.steps_max,
        a.err.sound(
            a.arch,
            a.cs.bound_lhs,
            a.cs.bound_rhs,
            a.cs.out_dtype,
            a.cs.k_dim.max_val(),
            a.cs.abs_tol,
            false,
            CoreDy { m: 1, e: 0 },
        ),
        a.cs.out_dtype.finite(bits),
        ({
            let raw = contraction_exact_real(
                inp,
                a.cs.lhs_buf as int,
                a.cs.rhs_buf as int,
                Seq::empty(),
                a.row,
                a.col,
                a.k_full,
            );
            &&& abs(raw) <= (a.steps as real) * real_dy(a.err.block_mag)
            &&& abs(a.cs.out_dtype.decode(bits) - raw) <= real_dy(a.err.total_err)
        }),
    ensures
        ({
            let pos = seq![a.row, a.col];
            let raw = contraction_exact_real(
                inp,
                a.cs.lhs_buf as int,
                a.cs.rhs_buf as int,
                Seq::empty(),
                a.row,
                a.col,
                a.k_full,
            );
            let ref_v = eval_expr(s, inp, pos, Seq::empty(), &s.math.outputs@[0].body);
            let pol = TolerancePolicy::Bounded {
                abs_tol: a.cs.abs_tol,
                rel_tol: a.cs.rel_tol,
                scale: a.cs.scale,
            };
            &&& inside(buffer_shape(s, inp, a.cs.out_buf as int), pos)
            &&& reference_finite_storable(a.cs.out_dtype, ref_v)
            &&& quantity::agrees(ref_v, Some(Cut::point(raw)))
            &&& value_within(&pol, a.cs.out_dtype.decode(bits), ref_v)
        }),
{
    let pos = seq![a.row, a.col];
    let inp_v = *inp;
    assert(eval_dims(a.cs.batch_dims@, &inp_v) =~= Seq::<int>::empty());
    let out_sh = buffer_shape(s, &inp_v, a.cs.out_buf as int);
    assert(out_sh =~= seq![a.cs.m_dim.eval(&inp_v), a.cs.n_dim.eval(&inp_v)]);
    assert(inside(out_sh, pos));
    assert(pos.subrange(0, 0) =~= Seq::<int>::empty());
    let ev = out_expr_eval(s, &inp_v, pos);
    let raw = contraction_exact_real(
        &inp_v,
        a.cs.lhs_buf as int,
        a.cs.rhs_buf as int,
        Seq::empty(),
        a.row,
        a.col,
        a.k_full,
    );
    assert(ev is Real && ev->Real_0.valid && ev->Real_0.mag >= 0real && ev->Real_0.x == raw);
    let bm = real_dy(a.err.block_mag);
    let es = real_dy(a.err.eps_step);
    let mc = real_dy(a.err.mag_cap);
    let omc = real_dy(a.err.out_mag_cap);
    assert(abs(raw) <= omc) by (nonlinear_arith)
        requires
            0 <= a.steps <= a.err.steps_max,
            bm >= 0real && es >= 0real && mc >= 0real && omc >= 0real,
            abs(raw) <= (a.steps as real) * bm,
            (a.err.steps_max as real) * bm + (a.err.steps_max as real) * es + bm <= mc,
            1real * mc + 0real <= omc,
    ;
    let sc = match a.cs.scale {
        verimath_model::opspec::ToleranceScale::Exact => abs(raw),
        verimath_model::opspec::ToleranceScale::Magnitude => ev->Real_0.mag,
    };
    assert(real_dy(a.cs.rel_tol) * sc >= 0real) by (nonlinear_arith)
        requires
            real_dy(a.cs.rel_tol) >= 0real && sc >= 0real,
    ;
}

} // verus!
