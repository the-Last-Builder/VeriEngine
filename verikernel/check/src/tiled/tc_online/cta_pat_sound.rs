//! Per-instruction soundness lemmas for flat-PTX micro-sequences (`swizzled_xor128b_at`,
//! `slot_bars_at`, `advance_slot_at`, `gmma_desc_xor128b_at`) over `cta_exec_ctrl`.
use super::cta_exec_ctrl::*;
use super::plan_pat::*;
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

/// Helper: for `base % 1024 == 0` and `off >= 0`, `Xor128B` swizzle commutes with `+ base`.
pub proof fn lemma_xor128b_base_add(base: int, off: int)
    requires
        base >= 0 && base % 1024 == 0,
        off >= 0,
    ensures
        tma_swizzle_addr(base + off, SwizzleKind::Xor128B) == base + tma_swizzle_addr(
            off,
            SwizzleKind::Xor128B,
        ),
{
    let q = base / 1024;
    lemma_fundamental_div_mod(base, 1024);
    assert(base == q * 1024);
    assert((base + off) % 16 == off % 16) by {
        assert(base + off == (q * 64) * 16 + off);
        lemma_mod_multiples_vanish(q * 64, off, 16);
    }
    assert((base + off) / 16 == q * 64 + off / 16) by {
        lemma_fundamental_div_mod(off, 16);
        lemma_fundamental_div_mod_converse(base + off, 16, q * 64 + off / 16, off % 16);
    }
    assert((base + off) / 128 == q * 8 + off / 128) by {
        lemma_fundamental_div_mod(off, 128);
        lemma_fundamental_div_mod_converse(base + off, 128, q * 8 + off / 128, off % 128);
    }
    let ch = off / 16;
    let rw = off / 128;
    let ch2 = q * 64 + ch;
    let rw2 = q * 8 + rw;
    lemma_mod_multiples_vanish(q * 8, ch, 8);
    lemma_mod_multiples_vanish(q, rw, 8);
    assert(ch2 % 8 == ch % 8 && rw2 % 8 == rw % 8);
    lemma_fundamental_div_mod(ch, 8);
    lemma_fundamental_div_mod_converse(ch2, 8, q * 8 + ch / 8, ch % 8);
}

/// Logical state along the 6-instruction `swizzled_xor128b_at` sequence (`k in 0..=6`).
pub open spec fn swz_step_ok(
    th: ThreadState,
    dst: Reg32,
    lin: Reg32,
    swz: Reg32,
    base_v: int,
    row_v: int,
    col_v: int,
    k: int,
) -> bool {
    let off = row_v * 128 + col_v;
    if k == 0 {
        true
    } else if k == 1 {
        spec_current_r(th, lin) == Ok(off)
    } else if k == 2 {
        spec_current_r(th, lin) == Ok(off) && spec_current_r(th, swz) == Ok(off / 128)
    } else if k == 3 {
        spec_current_r(th, lin) == Ok(off) && spec_current_r(th, swz) == Ok((off / 128) % 8)
    } else if k == 4 {
        spec_current_r(th, lin) == Ok(off) && spec_current_r(th, swz) == Ok(((off / 128) % 8) * 16)
    } else if k == 5 {
        spec_current_r(th, lin) == Ok(tma_swizzle_addr(off, SwizzleKind::Xor128B))
    } else {
        spec_current_r(th, dst) == Ok(tma_swizzle_addr(base_v + off, SwizzleKind::Xor128B))
    }
}

/// Step one instruction `k in 0..6` of `swizzled_xor128b_at` on thread `t`.
pub proof fn lemma_swz_step(
    env: CtaStepEnv,
    pre: CtaState,
    t: int,
    pc0: int,
    regs: [Reg32; 6],  // [dst, lin, swz, base, row, col]
    vals: (int, int, int),  // (base_v, row_v, col_v)
) -> (post: CtaState)
    requires
        cta_state_shapes(pre, env.contexts.len()),
        0 <= t < env.contexts.len(),
        swizzled_xor128b_at(env.lines, pc0, regs[0], regs[1], regs[2], regs[3], regs[4], regs[5]),
        pc0 <= pre.threads[t].pc < pc0 + 6,
        pre.pending_wgmmas.len() == 0,
        regs[1].id != regs[2].id,
        (regs[0].id as int) < pre.threads[t].r.len(),
        (regs[1].id as int) < pre.threads[t].r.len(),
        (regs[2].id as int) < pre.threads[t].r.len(),
        spec_current_r(pre.threads[t], regs[3]) == Ok(vals.0),
        spec_current_r(pre.threads[t], regs[4]) == Ok(vals.1),
        spec_current_r(pre.threads[t], regs[5]) == Ok(vals.2),
        0 <= vals.0 && vals.0 % 1024 == 0,
        0 <= vals.1 * 128 + vals.2 < 1048576,
        vals.0 + vals.1 * 128 + vals.2 + 128 <= 4294967296,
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
        forall|id: u32|
            (id as int) < pre.threads[t].r.len() && id != regs[0].id && id != regs[1].id && id
                != regs[2].id ==> post.threads[t].r[id as int] == pre.threads[t].r[id as int],
{
    let k = pre.threads[t].pc as int - pc0;
    let off = vals.1 * 128 + vals.2;
    lemma2_to64();
    if k == 0 {
        lemma_small_mod(off as nat, 4294967296nat);
        lemma_exec_u32_alu(env, pre, t, regs[1], off)
    } else if k == 1 {
        super::cta_sym_sound::lemma_shr_iter_div(off, 7);
        lemma_small_mod((off / 128) as nat, 4294967296nat);
        lemma_exec_u32_alu(env, pre, t, regs[2], off / 128)
    } else if k == 2 {
        let u = (off / 128) as u32;
        lemma_and_b32(u, 7);
        lemma_and_mask_props(u);
        lemma_exec_u32_alu(env, pre, t, regs[2], (off / 128) % 8)
    } else if k == 3 {
        let m = (off / 128) % 8;
        super::cta_sym_sound::lemma_shl_iter_mul(m, 4);
        lemma_small_mod((m * 16) as nat, 4294967296nat);
        lemma_exec_u32_alu(env, pre, t, regs[2], m * 16)
    } else if k == 4 {
        let u = (off / 128) as u32;
        lemma_and_mask_props(u);
        lemma_xor_swizzle_eq(off, SwizzleKind::Xor128B);
        lemma_exec_u32_alu(env, pre, t, regs[1], tma_swizzle_addr(off, SwizzleKind::Xor128B))
    } else {
        lemma_tma_swizzle_bound_128(off, SwizzleKind::Xor128B);
        lemma_xor128b_base_add(vals.0, off);
        let sw = tma_swizzle_addr(off, SwizzleKind::Xor128B);
        lemma_small_mod((vals.0 + sw) as nat, 4294967296nat);
        lemma_exec_u32_alu(env, pre, t, regs[0], vals.0 + sw)
    }
}

/// Step one instruction `k in 0..3` of `slot_bars_at` on thread `t`.
pub proof fn lemma_slot_bars_step(
    env: CtaStepEnv,
    pre: CtaState,
    t: int,
    pc0: int,
    regs: [Reg32; 5],  // [f_reg, e_reg, full_base, empty_base, slot]
    vals: (int, int, int),  // (full_v, empty_v, slot_v)
) -> (post: CtaState)
    requires
        cta_state_shapes(pre, env.contexts.len()),
        0 <= t < env.contexts.len(),
        slot_bars_at(env.lines, pc0, regs[0], regs[1], regs[2], regs[3], regs[4]),
        pc0 <= pre.threads[t].pc < pc0 + 3,
        pre.pending_wgmmas.len() == 0,
        regs[0].id != regs[1].id,
        (regs[0].id as int) < pre.threads[t].r.len() && (regs[1].id as int)
            < pre.threads[t].r.len(),
        spec_current_r(pre.threads[t], regs[2]) == Ok(vals.0),
        spec_current_r(pre.threads[t], regs[3]) == Ok(vals.1),
        spec_current_r(pre.threads[t], regs[4]) == Ok(vals.2),
        0 <= vals.2 < 8 && 0 <= vals.0 && vals.0 + 64 <= 4294967296 && 0 <= vals.1 && vals.1 + 64
            <= 4294967296,
        pre.threads[t].pc as int == pc0 + 1 ==> spec_current_r(pre.threads[t], regs[0]) == Ok(
            8 * vals.2,
        ),
        pre.threads[t].pc as int == pc0 + 2 ==> spec_current_r(pre.threads[t], regs[0]) == Ok(
            8 * vals.2,
        ) && spec_current_r(pre.threads[t], regs[1]) == Ok(vals.1 + 8 * vals.2),
    ensures
        env.step_single(pre, post, t),
        forall|p2: CtaState| #[trigger] env.step_single(pre, p2, t) ==> p2 == post,
        cta_nonbranch_frame(pre, post, t),
        post.threads[t].pc == pre.threads[t].pc + 1,
        post.threads[t].pc as int == pc0 + 1 ==> spec_current_r(post.threads[t], regs[0]) == Ok(
            8 * vals.2,
        ),
        post.threads[t].pc as int == pc0 + 2 ==> spec_current_r(post.threads[t], regs[0]) == Ok(
            8 * vals.2,
        ) && spec_current_r(post.threads[t], regs[1]) == Ok(vals.1 + 8 * vals.2),
        post.threads[t].pc as int == pc0 + 3 ==> spec_current_r(post.threads[t], regs[0]) == Ok(
            vals.0 + 8 * vals.2,
        ) && spec_current_r(post.threads[t], regs[1]) == Ok(vals.1 + 8 * vals.2),
        forall|id: u32|
            (id as int) < pre.threads[t].r.len() && id != regs[0].id && id != regs[1].id
                ==> post.threads[t].r[id as int] == pre.threads[t].r[id as int],
{
    let k = pre.threads[t].pc as int - pc0;
    lemma2_to64();
    if k == 0 {
        super::cta_sym_sound::lemma_shl_iter_mul(vals.2, 3);
        lemma_small_mod((8 * vals.2) as nat, 4294967296nat);
        lemma_exec_u32_alu(env, pre, t, regs[0], 8 * vals.2)
    } else if k == 1 {
        lemma_small_mod((vals.1 + 8 * vals.2) as nat, 4294967296nat);
        lemma_exec_u32_alu(env, pre, t, regs[1], vals.1 + 8 * vals.2)
    } else {
        lemma_small_mod((vals.0 + 8 * vals.2) as nat, 4294967296nat);
        lemma_exec_u32_alu(env, pre, t, regs[0], vals.0 + 8 * vals.2)
    }
}

/// Step one instruction `k in 0..5` of `advance_slot_at` on thread `t`.
pub proof fn lemma_advance_slot_step(
    env: CtaStepEnv,
    pre: CtaState,
    t: int,
    cfg: (int, u32),  // (pc0, stages)
    regs: (Reg32, Reg32, Pred, Reg32, Reg32),  // (next_r, flip_r, wrap_p, slot, par)
    vals: (int, int),  // (slot_v, par_v)
) -> (post: CtaState)
    requires
        cta_state_shapes(pre, env.contexts.len()),
        0 <= t < env.contexts.len(),
        advance_slot_at(env.lines, cfg.0, cfg.1, regs.0, regs.1, regs.2, regs.3, regs.4),
        cfg.0 <= pre.threads[t].pc < cfg.0 + 5,
        pre.pending_wgmmas.len() == 0,
        2 <= cfg.1 <= 8 && 0 <= vals.0 < cfg.1 as int && (vals.1 == 0 || vals.1 == 1),
        regs.0.id != regs.1.id && regs.0.id != regs.3.id && regs.0.id != regs.4.id && regs.1.id
            != regs.3.id && regs.1.id != regs.4.id && regs.3.id != regs.4.id,
        (regs.0.id as int) < pre.threads[t].r.len() && (regs.1.id as int) < pre.threads[t].r.len()
            && (regs.3.id as int) < pre.threads[t].r.len() && (regs.4.id as int)
            < pre.threads[t].r.len() && (regs.2.id as int) < pre.threads[t].p.len(),
        pre.threads[t].pc as int <= cfg.0 + 3 ==> spec_current_r(pre.threads[t], regs.4) == Ok(
            vals.1,
        ),
        pre.threads[t].pc as int <= cfg.0 + 4 ==> spec_current_r(pre.threads[t], regs.3) == Ok(
            vals.0,
        ),
        pre.threads[t].pc as int >= cfg.0 + 1 ==> spec_current_r(pre.threads[t], regs.0) == Ok(
            vals.0 + 1,
        ),
        pre.threads[t].pc as int >= cfg.0 + 2 ==> spec_current_p(pre.threads[t], regs.2) == Ok(
            vals.0 + 1 == cfg.1 as int,
        ),
        pre.threads[t].pc as int >= cfg.0 + 3 ==> spec_current_r(pre.threads[t], regs.1) == Ok(
            1 - vals.1,
        ),
        pre.threads[t].pc as int == cfg.0 + 4 ==> spec_current_r(pre.threads[t], regs.4) == Ok(
            if vals.0 + 1 == cfg.1 as int {
                1 - vals.1
            } else {
                vals.1
            },
        ),
    ensures
        env.step_single(pre, post, t),
        forall|p2: CtaState| #[trigger] env.step_single(pre, p2, t) ==> p2 == post,
        cta_nonbranch_frame(pre, post, t),
        post.threads[t].pc == pre.threads[t].pc + 1,
        post.threads[t].pc as int == cfg.0 + 5 ==> {
            let wrap = vals.0 + 1 == cfg.1 as int;
            &&& spec_current_r(post.threads[t], regs.3) == Ok(
                if wrap {
                    0
                } else {
                    vals.0 + 1
                },
            )
            &&& spec_current_r(post.threads[t], regs.4) == Ok(
                if wrap {
                    1 - vals.1
                } else {
                    vals.1
                },
            )
        },
        forall|id: u32|
            (id as int) < pre.threads[t].r.len() && id != regs.0.id && id != regs.1.id && id
                != regs.3.id && id != regs.4.id ==> post.threads[t].r[id as int]
                == pre.threads[t].r[id as int],
{
    let pc0 = cfg.0;
    let stages = cfg.1;
    let k = pre.threads[t].pc as int - pc0;
    let wrap = vals.0 + 1 == stages as int;
    if k == 0 {
        lemma_small_mod((vals.0 + 1) as nat, 4294967296nat);
        lemma_exec_u32_alu(env, pre, t, regs.0, vals.0 + 1)
    } else if k == 1 {
        lemma_exec_setp_u32(env, pre, t, regs.2, wrap)
    } else if k == 2 {
        lemma_xor_b32(vals.1 as u32, 1u32);
        assert(((0u32 ^ 1u32) == 1u32) && ((1u32 ^ 1u32) == 0u32)) by (bit_vector);
        lemma_exec_u32_alu(env, pre, t, regs.1, 1 - vals.1)
    } else if k == 3 {
        lemma_exec_u32_alu(
            env,
            pre,
            t,
            regs.4,
            if wrap {
                1 - vals.1
            } else {
                vals.1
            },
        )
    } else {
        lemma_exec_u32_alu(
            env,
            pre,
            t,
            regs.3,
            if wrap {
                0
            } else {
                vals.0 + 1
            },
        )
    }
}

/// Step one instruction `k in 0..4` of `gmma_desc_xor128b_at` on thread `t`.
pub proof fn lemma_gmma_desc_step(
    env: CtaStepEnv,
    pre: CtaState,
    t: int,
    pc0: int,
    regs: (Reg64, Reg32, Reg32),  // (dst, tmp_r, smem_addr)
    addr_v: int,
) -> (post: CtaState)
    requires
        cta_state_shapes(pre, env.contexts.len()),
        0 <= t < env.contexts.len(),
        gmma_desc_xor128b_at(env.lines, pc0, regs.0, regs.1, regs.2),
        pc0 <= pre.threads[t].pc < pc0 + 4,
        pre.pending_wgmmas.len() == 0,
        (regs.0.id as int) < pre.threads[t].rd.len() && (regs.1.id as int) < pre.threads[t].r.len(),
        0 <= addr_v < 4294967296 && addr_v % 16 == 0,
        pre.threads[t].pc as int == pc0 ==> spec_current_r(pre.threads[t], regs.2) == Ok(addr_v),
        pre.threads[t].pc as int == pc0 + 1 ==> spec_current_r(pre.threads[t], regs.1) == Ok(
            addr_v / 16,
        ),
        pre.threads[t].pc as int == pc0 + 2 ==> spec_current_r(pre.threads[t], regs.1) == Ok(
            (addr_v / 16) % 16384,
        ),
        pre.threads[t].pc as int == pc0 + 3 ==> spec_current_rd(pre.threads[t], regs.0) == Ok(
            (addr_v / 16) % 16384,
        ),
    ensures
        env.step_single(pre, post, t),
        forall|p2: CtaState| #[trigger] env.step_single(pre, p2, t) ==> p2 == post,
        cta_nonbranch_frame(pre, post, t),
        post.threads[t].pc == pre.threads[t].pc + 1,
        post.threads[t].pc as int == pc0 + 1 ==> spec_current_r(post.threads[t], regs.1) == Ok(
            addr_v / 16,
        ),
        post.threads[t].pc as int == pc0 + 2 ==> spec_current_r(post.threads[t], regs.1) == Ok(
            (addr_v / 16) % 16384,
        ),
        post.threads[t].pc as int == pc0 + 3 ==> spec_current_rd(post.threads[t], regs.0) == Ok(
            (addr_v / 16) % 16384,
        ),
        post.threads[t].pc as int == pc0 + 4 ==> spec_current_rd(post.threads[t], regs.0) == Ok(
            encode_general_wgmma_desc(addr_v, 16, 1024, SwizzleKind::Xor128B),
        ),
{
    let k = pre.threads[t].pc as int - pc0;
    lemma2_to64();
    if k == 0 {
        super::cta_sym_sound::lemma_shr_iter_div(addr_v, 4);
        lemma_small_mod((addr_v / 16) as nat, 4294967296nat);
        lemma_exec_u32_alu(env, pre, t, regs.1, addr_v / 16)
    } else if k == 1 {
        let u = (addr_v / 16) as u32;
        lemma_and_b32(u, 0x3fff);
        lemma_and_mask_props(u);
        lemma_exec_u32_alu(env, pre, t, regs.1, (addr_v / 16) % 16384)
    } else if k == 2 {
        lemma_exec_u64(env, pre, t, regs.0, (addr_v / 16) % 16384)
    } else {
        lemma_div_denominator(addr_v, 16, 16384);
        lemma_fundamental_div_mod(addr_v, 262144);
        assert((addr_v / 16) % 16384 == (addr_v % 262144) / 16) by (nonlinear_arith)
            requires
                addr_v >= 0,
                addr_v % 16 == 0,
                addr_v == 262144 * (addr_v / 262144) + (addr_v % 262144),
                0 <= addr_v % 262144 < 262144,
        ;
        lemma_gmma_desc_or(addr_v, SwizzleKind::Xor128B);
        assert(crate::tiled::pipeline::sym_val::wgmma_desc_upper_imm(SwizzleKind::Xor128B)
            == WGMMA_XOR128B_UPPER) by (bit_vector);
        assert(crate::tiled::pipeline::sym_val::swizzle_period_bytes(SwizzleKind::Xor128B) == 128);
        let enc = encode_general_wgmma_desc(addr_v, 16, 1024, SwizzleKind::Xor128B);
        lemma_exec_u64(env, pre, t, regs.0, enc)
    }
}

} // verus!
