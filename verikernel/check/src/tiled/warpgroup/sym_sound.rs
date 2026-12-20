//! Soundness proofs lifting `wg_step_sym_inst` and control-flow lines to
//! `cta_step_single_thread` for warp-specialized WGMMA kernels.
use super::sym::*;
use super::WgLayout;
use crate::swizzle::*;
use crate::tiled::pipeline::sym_arith::*;
use crate::tiled::pipeline::sym_val::*;
use verikernel_model::ir::*;
use verikernel_model::launch::placement::{self, Placement};
use verikernel_model::launch::{CmpOp, CoreLaunch, SwizzleKind};
use verikernel_model::machine::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::opspec::semantics::InputState;
use verimath_model::opspec::OpSpec;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// Bundled pure-step context (`<= 6` args per lemma).
pub ghost struct WgSymStepCtx {
    pub s: OpSpec,
    pub l: CoreLaunch,
    pub inp: InputState,
    pub place: Placement,
    pub lines: Seq<FlatPtxLine>,
    pub contexts: Seq<ThreadContext>,
    pub env: WgEvalEnv,
    pub t: int,
}

/// Frame update: modifying register `r[dst]` preserves `matches_thread` for all other slots.
pub proof fn lemma_matches_update_r(
    pre_sym: WgSymFile,
    post_sym: WgSymFile,
    env: WgEvalEnv,
    th: ThreadState,
    dst: u32,
    sym_v: WgSymU32,
    val: int,
    next_pc: nat,
)
    requires
        pre_sym.matches_thread(env, th),
        (dst as int) < pre_sym.r.len(),
        post_sym == (WgSymFile { r: pre_sym.r.update(dst as int, sym_v), ..pre_sym }),
        match sym_v.eval(env) {
            Some(v) => v == val,
            None => true,
        },
    ensures
        post_sym.matches_thread(env, spec_with_pc(spec_set_r(th, dst, val), next_pc)),
{
    reveal(WgSymFile::matches_thread);
}

/// Frame update: modifying register `rd[dst]` preserves `matches_thread` for all other slots.
pub proof fn lemma_matches_update_rd(
    pre_sym: WgSymFile,
    post_sym: WgSymFile,
    env: WgEvalEnv,
    th: ThreadState,
    dst: u32,
    sym_v: WgSymU64,
    val: int,
    next_pc: nat,
)
    requires
        pre_sym.matches_thread(env, th),
        (dst as int) < pre_sym.rd.len(),
        post_sym == (WgSymFile { rd: pre_sym.rd.update(dst as int, sym_v), ..pre_sym }),
        match sym_v.eval(env) {
            Some(v) => v == val,
            None => true,
        },
    ensures
        post_sym.matches_thread(env, spec_with_pc(spec_set_rd(th, dst, val), next_pc)),
{
    reveal(WgSymFile::matches_thread);
}

/// Frame update: modifying predicate `p[dst]` preserves `matches_thread` for all other slots.
pub proof fn lemma_matches_update_p(
    pre_sym: WgSymFile,
    post_sym: WgSymFile,
    env: WgEvalEnv,
    th: ThreadState,
    dst: u32,
    sym_v: WgSymPred,
    val: bool,
    next_pc: nat,
)
    requires
        pre_sym.matches_thread(env, th),
        (dst as int) < pre_sym.p.len(),
        post_sym == (WgSymFile { p: pre_sym.p.update(dst as int, sym_v), ..pre_sym }),
        match sym_v.eval(env) {
            Some(v) => v == val,
            None => true,
        },
    ensures
        post_sym.matches_thread(env, spec_with_pc(spec_set_p(th, dst, val), next_pc)),
{
    reveal(WgSymFile::matches_thread);
}

/// Subsumption preserves `matches_thread` without changing thread state.
pub proof fn lemma_matches_subsumes(
    strong: WgSymFile,
    weak: WgSymFile,
    env: WgEvalEnv,
    th: ThreadState,
)
    requires
        strong.matches_thread(env, th),
        wg_sym_subsumes(strong, weak),
    ensures
        weak.matches_thread(env, th),
{
    reveal(WgSymFile::matches_thread);
}

} // verus!
