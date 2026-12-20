//! Tight tile-bounded `Xor128B` swizzle step (`rows in {32, 64}`) for Blackwell (`MmaSync`).
use super::cta_exec_ctrl::*;
use super::cta_pat_sound::*;
use super::cta_sym_sound::*;
use super::plan_pat::*;
use super::v_transpose_addr::*;
use crate::tiled::pipeline::sym_arith::*;
use crate::tiled::pipeline_ring::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::arithmetic::div_mod::*;
use vstd::arithmetic::power2::*;
use vstd::prelude::*;

verus! {

/// Tight tile-bounded `swizzled_xor128b_at` step (`rows in {32, 64}`, exact
/// `base + rows * 128 <= 2^32` bound and full `spec_state_well_formed` postcondition).
pub proof fn lemma_mma_swz_step(
    env: CtaStepEnv,
    pre: CtaState,
    t: int,
    pc0: int,
    regs: [Reg32; 6],  // [dst, lin, swz, base, row, col]
    vals: (int, int, int, int),  // (base_v, row_v, col_v, rows)
) -> (post: CtaState)
    requires
        cta_state_shapes(pre, env.contexts.len()),
        0 <= t < env.contexts.len(),
        swizzled_xor128b_at(env.lines, pc0, regs[0], regs[1], regs[2], regs[3], regs[4], regs[5]),
        pc0 <= pre.threads[t].pc < pc0 + 6,
        pre.pending_wgmmas.len() == 0,
        spec_state_well_formed(pre.threads[t]),
        regs[1].id != regs[2].id,
        (regs[0].id as int) < pre.threads[t].r.len(),
        (regs[1].id as int) < pre.threads[t].r.len(),
        (regs[2].id as int) < pre.threads[t].r.len(),
        spec_current_r(pre.threads[t], regs[3]) == Ok(vals.0),
        spec_current_r(pre.threads[t], regs[4]) == Ok(vals.1),
        spec_current_r(pre.threads[t], regs[5]) == Ok(vals.2),
        0 <= vals.0 && vals.0 % 1024 == 0 && (vals.3 == 32 || vals.3 == 64),
        0 <= vals.1 < vals.3 && 0 <= vals.2 < 128 && vals.2 % 16 == 0,
        vals.0 + vals.3 * 128 <= 4294967296,
        swz_step_ok(
            pre.threads[t],
            regs[0],
            regs[1],
            regs[2],
            vals.0,
            vals.1,
            vals.2,
            pre.threads[t].pc as int - pc0,
        ),
    ensures
        env.step_single(pre, post, t),
        forall|p2: CtaState| #[trigger] env.step_single(pre, p2, t) ==> p2 == post,
        cta_nonbranch_frame(pre, post, t),
        post.threads[t].pc == pre.threads[t].pc + 1,
        spec_state_well_formed(post.threads[t]) && spec_same_register_shape(
            pre.threads[t],
            post.threads[t],
        ),
        post.threads[t].mem == pre.threads[t].mem && post.threads[t].rd == pre.threads[t].rd
            && post.threads[t].p == pre.threads[t].p && post.threads[t].f == pre.threads[t].f,
        post.ideal_regs[t] == pre.ideal_regs[t],
        forall|k: (u32, int)|
            k.0 != regs[0].id && k.0 != regs[1].id && k.0 != regs[2].id
                ==> #[trigger] post.packed_regs[t].get(k) == pre.packed_regs[t].get(k),
        swz_step_ok(
            post.threads[t],
            regs[0],
            regs[1],
            regs[2],
            vals.0,
            vals.1,
            vals.2,
            post.threads[t].pc as int - pc0,
        ),
        forall|id: int|
            0 <= id < pre.threads[t].r.len() && id != regs[0].id && id != regs[1].id && id
                != regs[2].id ==> post.threads[t].r[id] == pre.threads[t].r[id],
{
    let k = pre.threads[t].pc as int - pc0;
    let off = vals.1 * 128 + vals.2;
    lemma2_to64();
    let post = if k == 0 {
        lemma_small_mod(off as nat, 4294967296nat);
        lemma_exec_u32_alu(env, pre, t, regs[1], off)
    } else if k == 1 {
        lemma_shr_iter_div(off, 7);
        lemma_small_mod((off / 128) as nat, 4294967296nat);
        lemma_exec_u32_alu(env, pre, t, regs[2], off / 128)
    } else if k == 2 {
        let u = (off / 128) as u32;
        lemma_and_b32(u, 7);
        lemma_and_mask_props(u);
        lemma_exec_u32_alu(env, pre, t, regs[2], (off / 128) % 8)
    } else if k == 3 {
        let m = (off / 128) % 8;
        lemma_shl_iter_mul(m, 4);
        lemma_small_mod((m * 16) as nat, 4294967296nat);
        lemma_exec_u32_alu(env, pre, t, regs[2], m * 16)
    } else if k == 4 {
        let u = (off / 128) as u32;
        lemma_and_mask_props(u);
        lemma_xor_swizzle_eq(off, SwizzleKind::Xor128B);
        lemma_tma_swizzle_bound_128(off, SwizzleKind::Xor128B);
        lemma_exec_u32_alu(env, pre, t, regs[1], tma_swizzle_addr(off, SwizzleKind::Xor128B))
    } else {
        lemma_swizzle_row_in_range(SwizzleKind::Xor128B, vals.0, vals.3, 64, vals.1, vals.2 / 2);
        lemma_xor128b_base_add(vals.0, off);
        let sw = tma_swizzle_addr(off, SwizzleKind::Xor128B);
        lemma_small_mod((vals.0 + sw) as nat, 4294967296nat);
        lemma_exec_u32_alu(env, pre, t, regs[0], vals.0 + sw)
    };
    assert(spec_opt_seq_bounded(post.threads[t].r, 4294967296));
    post
}

} // verus!
