//! Keep rounded bits and the exact computation paired across register updates.
use super::grid::*;
use super::index::*;
use super::op::*;
use super::store::*;
use super::trace::*;
use crate::model_proofs::operational::scalar::*;
use verikernel_model::hardware::scalar::ScalarResult;
use verikernel_model::operational::scalar::*;
use vstd::arithmetic::power2::*;

verus! {

pub open spec fn represents(z: Trace, d: u32, x: real) -> bool {
    &&& defined(z, d)
    &&& Storage::F32.finite(word_at(z, d))
    &&& ideal_reg(z.st, z.iv, f(d)) == Some(Cut::point(x))
}

pub open spec fn actual(z: Trace, d: u32) -> real {
    Storage::F32.decode(word_at(z, d))
}

pub proof fn constant(ec: Context, z: Trace, d: u32, b: u32) -> (u: Trace)
    requires
        runs(ec, z, Op::Const(d, b)),
        d < z.st.f.len(),
        Storage::F32.finite(b as int),
    ensures
        ec.trace_at(u),
        u == (Trace {
            iv: write_ideal_reg(z.iv, f(d), None),
            ..moved(z, spec_set_f(z.st, d, b as int))
        }),
        represents(u, d, Storage::F32.decode(b as int)),
{
    state(ec, z);
    let u = Trace {
        iv: write_ideal_reg(z.iv, f(d), None),
        ..moved(z, spec_set_f(z.st, d, b as int))
    };
    step(ec, z, u, None);
    u
}

pub open spec fn computed(z: Trace, d: u32, w: int, x: Cut) -> Trace {
    let post = ThreadState { scalar_ordinal: z.st.scalar_ordinal + 1, ..spec_set_f(z.st, d, w) };
    Trace { iv: write_ideal_reg(z.iv, f(d), Some(x)), ..moved(z, post) }
}

pub proof fn arithmetic(
    ec: Context,
    z: Trace,
    inst: KernelInst,
    d: u32,
    res: ScalarResult,
    x: Cut,
) -> (u: Trace)
    requires
        instr(ec, z, inst),
        d < z.st.f.len(),
        spec_scalar_result(inst, ec.ctx.target_arch, z.st) == Ok(res),
        exists|w: int| res.allows(w),
        spec_scalar_dst(inst) == Some(f(d)),
        ideal_transfer(inst, z.st, z.iv) == Some(write_ideal_reg(z.iv, f(d), Some(x))),
    ensures
        ec.trace_at(u),
        defined(u, d),
        res.allows(word_at(u, d)),
        u == computed(z, d, word_at(u, d), x),
        Storage::F32.finite(word_at(u, d)),
        ideal_reg(u.st, u.iv, f(d)) == Some(x),
{
    hide(spec_step);
    hide(spec_step_mem_event);
    hide(ideal_step);
    hide(ideal_transfer);
    state(ec, z);
    lemma_resolve_scalar(res, (ec.ctx.scalar_choices)(z.st.scalar_ordinal));
    lemma_scalar_step(ec.lines, ec.ctx, z.st, inst, f(d), z.k);
    assert(spec_is_next(ec.lines, ec.ctx, z.st));
    let w = spec_scalar_word(inst, ec.ctx, z.st)->Ok_0;
    let u = computed(z, d, w, x);
    assert(u.st == spec_next_state(ec.lines, ec.ctx, z.st));
    assert(Storage::F32.finite(w));
    lemma2_to64();
    assert(0 <= w < 4294967296);
    assert(ideal_step(ec.lines, ec.ctx, z.st, z.iv) == Some(u.iv)) by {
        reveal(ideal_step);
    }
    step(ec, z, u, None);
    u
}

} // verus!
