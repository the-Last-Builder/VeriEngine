//! Lift an exact affine argument through the actual FTZ relation, not a
//! selected approximation. The hardware request never supplies the ideal.
use super::*;
use verikernel_model::hardware;
use verikernel_model::launch::TargetArch;
use verimath_model::analysis;
use verimath_model::opspec::value::*;

verus! {

proof fn outputs(
    a: Float,
    r: Float,
    inverse: bool,
    at: spec_fn(Cell) -> real,
    arch: TargetArch,
    word: int,
    source: Option<Cut>,
    result: ScalarResult,
)
    requires
        constant_sfu::correct(a, r, inverse),
        models(a, at, word, source),
        result == if inverse {
            rcp_approx_ftz_f32(arch, word)
        } else {
            ex2_approx_ftz_f32(arch, word)
        },
    ensures
        ({
            let x = source->Some_0;
            let z = Cut::point(affine::eval(r.ideal, at));
            &&& source is Some && x.wf()
            &&& if inverse {
                x != Cut::point(0real) && Cut::point(1real).div(x) == z
            } else {
                ex2::exp2(x) == z
            }
            &&& exists|y: int| #[trigger] result.allows(y)
            &&& forall|y: int| #[trigger] result.allows(y) ==> models(r, at, y, Some(z))
        }),
{
    hide(rcp_approx_ftz_f32);
    hide(ex2_approx_ftz_f32);
    hide(ex2::exp2);
    hide(hardware::spec_hw_profile);
    assert(constant_sfu::correct_at(a, r, inverse, at));
    let e = choose|e: int| constant_sfu::at_exponent(a, r, inverse, at, e);
    let x = affine::eval(a.ideal, at);
    let z = affine::eval(r.ideal, at);
    verimath_check::model_proofs::rounding::lemma_scale(
        if inverse {
            -e
        } else {
            e
        },
    );
    assert(z > 0real);
    let t = Storage::F32;
    assert(t.decode(word) == x);
    let p = hardware::spec_hw_profile(arch);
    if inverse {
        crate::model_proofs::hardware_envelope::normalization_power::lemma_power(arch, word, e);
        assert(real_dy(r.error) >= real_dy(p.rcp_approx_rel) * z + real_dy(p.rcp_approx_abs));
        assert forall|y: int| #[trigger] rcp_approx_ftz_f32(arch, word).allows(y) implies models(
            r,
            at,
            y,
            Some(Cut::point(z)),
        ) by {
            assert(abs(t.decode(y) - z) <= real_dy(r.error));
            assert(abs(t.decode(y)) <= real_dy(r.bound));
        }
    } else {
        verimath_check::model_proofs::analysis::lemma_point(x);
        crate::model_proofs::hardware_ex2::integer::lemma_integer(arch, word, e);
        if e == 0 {
            reveal(vstd::arithmetic::power::pow);
            assert(two(0) == 1real) by (compute);
        } else {
            assert(real_dy(r.error) >= real_dy(p.ex2_approx_rel) * z + real_dy(p.ex2_approx_abs));
        }
        assert forall|y: int| #[trigger] ex2_approx_ftz_f32(arch, word).allows(y) implies models(
            r,
            at,
            y,
            Some(Cut::point(z)),
        ) by {
            assert(abs(t.decode(y) - z) <= real_dy(r.error));
            assert(abs(t.decode(y)) <= real_dy(r.bound));
        }
    }
}

pub(super) proof fn lemma_word(
    a: Float,
    r: Float,
    at: spec_fn(Cell) -> real,
    ctx: ThreadContext,
    pre: ThreadState,
    v: IdealValues,
    inst: KernelInst,
    dst_f: RegF32,
    src_f: RegF32,
)
    requires
        inst == (KernelInst::Ex2ApproxF32 { dst_f, src_f, ftz: true }) || inst == (
        KernelInst::RcpApproxFtzF32 { dst_f, src_f }),
        constant_sfu::correct(a, r, inst is RcpApproxFtzF32),
        spec_current_f(pre, src_f) is Ok,
        models(a, at, spec_current_f(pre, src_f)->Ok_0, ideal_reg(pre, v, src_f)),
    ensures
        ({
            let word = spec_scalar_word(inst, ctx, pre);
            let exact = Some(Cut::point(affine::eval(r.ideal, at)));
            &&& word is Ok
            &&& models(r, at, word->Ok_0, exact)
            &&& ideal_transfer(inst, pre, v) == Some(write_ideal_reg(v, dst_f, exact))
        }),
{
    hide(rcp_approx_ftz_f32);
    hide(ex2_approx_ftz_f32);
    hide(ex2::exp2);
    let inverse = inst is RcpApproxFtzF32;
    let x = spec_current_f(pre, src_f)->Ok_0;
    let arch = ctx.target_arch;
    reveal(spec_scalar_result);
    let result = spec_scalar_result(inst, arch, pre)->Ok_0;
    outputs(a, r, inverse, at, arch, x, ideal_reg(pre, v, src_f), result);
    lemma_resolve_scalar(result, (ctx.scalar_choices)(pre.scalar_ordinal));
    assert(spec_scalar_result(inst, arch, pre) == Ok(result));
    let word = spec_scalar_word(inst, ctx, pre);
    assert(word is Ok && result.allows(word->Ok_0));
    let z = Some(Cut::point(affine::eval(r.ideal, at)));
    assert(models(r, at, word->Ok_0, z));
    assert(ideal_transfer(inst, pre, v) == Some(write_ideal_reg(v, dst_f, z)));
}

} // verus!
