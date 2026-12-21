//! Lift the mass bounds to physical additions and their matching ideal writes.
use super::cta_exec_ctrl::*;
use super::cta_exec_f32::*;
use super::cta_rescaling_factor::*;
use super::cta_rescaling_reduce::*;
use super::cta_rescaling_sum::*;
use super::cta_rescaling_tile::*;
use super::types::*;
use verikernel_model::hardware::scalar::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::analysis::Cut;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

pub open spec fn mass_operands(
    env: CtaStepEnv,
    pre: CtaState,
    t: int,
    regs: (RegF32, RegF32),
    a: (int, Cut),
    b: (int, Cut),
) -> bool {
    let th = pre.threads[t];
    let iv = IdealValues { regs: pre.ideal_regs[t], words: pre.global_ideal };
    let inst = KernelInst::AddRnF32 {
        dst_f: regs.0,
        lhs_f: regs.0,
        rhs_f32: F32Operand::Reg { reg: regs.1 },
    };
    &&& cta_state_shapes(pre, env.contexts.len()) && 0 <= t < env.contexts.len()
    &&& th.pc < env.lines.len() && env.lines[th.pc as int] == (FlatPtxLine::Inst { inst })
    &&& wgmma_reg_hazard_free(pre.pending_wgmmas, t, inst)
    &&& spec_current_f(th, regs.0) == Ok(a.0) && ideal_reg(th, iv, regs.0) == Some(a.1)
    &&& spec_current_f(th, regs.1) == Ok(b.0) && ideal_reg(th, iv, regs.1) == Some(b.1)
}

pub open spec fn mass_result(
    env: CtaStepEnv,
    pre: CtaState,
    t: int,
    dst: RegF32,
    out: (CtaState, int),
    ideal: Cut,
) -> bool {
    let iv = IdealValues { regs: out.0.ideal_regs[t], words: out.0.global_ideal };
    &&& env.step_single(pre, out.0, t)
    &&& (forall|p: CtaState| #[trigger] env.step_single(pre, p, t) ==> p == out.0)
    &&& f32_write(pre, out.0, t, dst, out.1, ideal)
    &&& spec_current_f(out.0.threads[t], dst) == Ok(out.1)
    &&& ideal_reg(out.0.threads[t], iv, dst) == Some(ideal)
}

proof fn lemma_mass_write(
    env: CtaStepEnv,
    pre: CtaState,
    t: int,
    regs: (RegF32, RegF32),
    args: ((int, Cut), (int, Cut)),
    w: int,
) -> (out: (CtaState, int))
    requires
        mass_operands(env, pre, t, regs, args.0, args.1),
        add_rn_f32(env.contexts[t].target_arch, args.0.0, args.1.0) == ScalarResult::Finite(
            set![w],
        ),
        Storage::F32.finite(w),
    ensures
        out.1 == w,
        mass_result(env, pre, t, regs.0, out, args.0.1.add(args.1.1)),
{
    hide(add_rn_f32);
    let (a, b) = args;
    assert(regs.0.id < pre.threads[t].f.len());
    let (post, x) = lemma_exec_f32_bin(env, pre, t, regs.0, w, a.1.add(b.1));
    assert(x == w);
    (post, x)
}

pub proof fn lemma_local_mass_step(
    env: CtaStepEnv,
    pre: CtaState,
    t: int,
    regs: (RegF32, RegF32),
    inputs: ((Mass, int), (Mass, int)),
    k: nat,
) -> (out: (CtaState, int))
    requires
        ({
            let ((a, u), (b, v)) = inputs;
            &&& mass_operands(env, pre, t, regs, (u, a.ideal), (v, b.ideal))
            &&& k < 16 && a.accum(u, k, k) && a.exact <= 2real * k as real
            &&& b.ideal.wf() && Storage::F32.finite(v)
            &&& b.exact == Storage::F32.decode(v) && 0real <= b.exact <= 2real
            &&& (b.hit ==> b.exact == 1real)
        }),
    ensures
        ({
            let sum = inputs.0.0.plus(inputs.1.0);
            &&& mass_result(env, pre, t, regs.0, out, sum.ideal)
            &&& sum.accum(out.1, k + 1, k + 1) && sum.exact <= 2real * (k + 1) as real
        }),
{
    let ((a, u), (b, v)) = inputs;
    let w = lemma_mass_local(env.contexts[t].target_arch, (a, u), (b, v), k);
    lemma_mass_write(env, pre, t, regs, ((u, a.ideal), (v, b.ideal)), w)
}

pub proof fn lemma_butterfly_mass_step(
    env: CtaStepEnv,
    pre: CtaState,
    t: int,
    regs: (RegF32, RegF32),
    inputs: ((Mass, int), (Mass, int)),
    size: (nat, nat),
) -> (out: (CtaState, int))
    requires
        ({
            let ((a, u), (b, v)) = inputs;
            let (d, k) = size;
            &&& mass_operands(env, pre, t, regs, (u, a.ideal), (v, b.ideal))
            &&& d <= 17 && k <= 33 && a.accum(u, d, k) && b.accum(v, d, k)
            &&& a.exact <= 2real * k as real && b.exact <= 2real * k as real
        }),
    ensures
        ({
            let sum = inputs.0.0.plus(inputs.1.0);
            let (d, k) = size;
            &&& mass_result(env, pre, t, regs.0, out, sum.ideal)
            &&& sum == inputs.1.0.plus(inputs.0.0)
            &&& sum.accum(out.1, d + 1, 2 * k + 1) && sum.exact <= 2real * (2 * k + 1) as real
        }),
{
    let ((a, u), (b, v)) = inputs;
    let w = lemma_mass_butterfly(env.contexts[t].target_arch, (a, u), (b, v), size.0, size.1);
    lemma_mass_write(env, pre, t, regs, ((u, a.ideal), (v, b.ideal)), w)
}

pub proof fn lemma_running_mass_step(
    env: CtaStepEnv,
    pre: CtaState,
    t: int,
    regs: (RegF32, RegF32),
    rv: TcStage1RowVecs,
    inputs: (TcBf16TileStep, int),
) -> (out: (CtaState, int))
    requires
        ({
            let (tile, v) = inputs;
            let a = tile_row_mass(rv, tile);
            let bc = tile.hi - tile.lo;
            let prev = rv.samples().fold(0, tile.lo, tile.m_new_ideal).mass;
            &&& mass_operands(env, pre, t, regs, (tile.mass_rescaled, prev), (v, a.ideal))
            &&& rv.base.arch == env.contexts[t].target_arch && rv.valid() && tile_weights_ok(
                rv,
                tile,
            )
            &&& tile.m_new_ideal.wf() && Storage::F32.finite(tile.mass_rescaled)
            &&& 0real <= Storage::F32.decode(tile.mass_rescaled) <= 10000real
            &&& a.accum(v, (bc / 4 + 2) as nat, (bc + 3) as nat)
            &&& a.exact <= 2real * (bc + 3) as real
        }),
    ensures
        ({
            let tile = inputs.0;
            &&& mass_result(
                env,
                pre,
                t,
                regs.0,
                out,
                rv.samples().fold(0, tile.hi, tile.m_new_ideal).mass,
            )
            &&& tile_mass_ok(rv, TcBf16TileStep { mass_next: out.1, ..tile })
        }),
{
    let (tile, v) = inputs;
    let a = tile_row_mass(rv, tile);
    let prev = rv.samples().fold(0, tile.lo, tile.m_new_ideal).mass;
    let w = lemma_mass_update(rv, tile, v);
    lemma_mass_write(env, pre, t, regs, ((tile.mass_rescaled, prev), (v, a.ideal)), w)
}

} // verus!
