//! Soundness proofs for `wg_step_sym_u32_alu` (`<= 5` args/fn, `<= 10` pfs, `< 1s` SMT).
//! Each opcode lemma isolates `spec_exec_inst` via `lemma_exec_u32_alu_commit` and
//! reveals opaque `wg_step_sym_u32_alu` only after matching `inst`.
use super::sym::*;
use super::sym_eq::*;
use super::sym_step::*;
use crate::tiled::pipeline::sym_arith::*;
use verikernel_model::ir::*;
use verikernel_model::machine::*;
use verikernel_model::operational::*;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

proof fn lemma_add_smem_imm_sound(
    env: WgEvalEnv,
    th: ThreadState,
    pre_sym: WgSymFile,
    inst: KernelInst,
    post_sym: WgSymFile,
)
    requires
        env.valid(),
        wg_sym_file_wf(env.layout, env.epi_off, pre_sym),
        pre_sym.matches_thread(env, th),
        wg_step_sym_u32_alu(env.layout, env.epi_off, pre_sym, inst, post_sym),
        match inst {
            KernelInst::AddU32 { lhs_r, rhs_u32, .. } => pre_sym.r[lhs_r.id as int] is SmemAddr
                && rhs_u32 is Imm,
            _ => false,
        },
    ensures
        wg_sym_file_wf(env.layout, env.epi_off, post_sym),
        spec_exec_inst(inst, env.ctx, th) is Ok,
        ({
            let next_th = spec_exec_inst(inst, env.ctx, th)->Ok_0;
            next_th.mem == th.mem && next_th.pc == th.pc && post_sym.matches_thread(
                env,
                spec_with_pc(next_th, th.pc + 1),
            )
        }),
{
    reveal(wg_step_sym_u32_alu);
    lemma_env_bounds(env);
    lemma_gmma_addr_bounds(env);
    let (lay, epi_off) = (env.layout, env.epi_off);
    match inst {
        KernelInst::AddU32 { dst_r, lhs_r, rhs_u32: U32Operand::Imm { val } } => {
            lemma_matches_get_r(pre_sym, env, th, lhs_r);
            lemma_wf_get_r(lay, epi_off, pre_sym, lhs_r);
            let lval = pre_sym.r[lhs_r.id as int].eval(env)->Some_0;
            let res_sym = post_sym.r[dst_r.id as int];
            let res_val = res_sym.eval(env)->Some_0;
            assert(spec_wrap32(lval + (val as int)) == res_val);
            lemma_exec_u32_alu_commit(env.ctx, th, inst, dst_r.id, res_val);
            lemma_wf_update_r(lay, epi_off, pre_sym, dst_r.id, res_sym);
            lemma_matches_update_r(pre_sym, env, th, dst_r.id, res_sym, res_val);
        },
        _ => {},
    }
}

proof fn lemma_add_smem_reg_sound(
    env: WgEvalEnv,
    th: ThreadState,
    pre_sym: WgSymFile,
    inst: KernelInst,
    post_sym: WgSymFile,
)
    requires
        env.valid(),
        wg_sym_file_wf(env.layout, env.epi_off, pre_sym),
        pre_sym.matches_thread(env, th),
        wg_step_sym_u32_alu(env.layout, env.epi_off, pre_sym, inst, post_sym),
        match inst {
            KernelInst::AddU32 { lhs_r, rhs_u32, .. } => pre_sym.r[lhs_r.id as int] is SmemAddr
                && rhs_u32 is Reg,
            _ => false,
        },
    ensures
        wg_sym_file_wf(env.layout, env.epi_off, post_sym),
        spec_exec_inst(inst, env.ctx, th) is Ok,
        ({
            let next_th = spec_exec_inst(inst, env.ctx, th)->Ok_0;
            next_th.mem == th.mem && next_th.pc == th.pc && post_sym.matches_thread(
                env,
                spec_with_pc(next_th, th.pc + 1),
            )
        }),
{
    reveal(wg_step_sym_u32_alu);
    lemma_env_bounds(env);
    let (lay, epi_off) = (env.layout, env.epi_off);
    match inst {
        KernelInst::AddU32 { dst_r, lhs_r, rhs_u32: U32Operand::Reg { reg } } => {
            lemma_matches_get_r(pre_sym, env, th, lhs_r);
            lemma_wf_get_r(lay, epi_off, pre_sym, lhs_r);
            lemma_wf_get_r(lay, epi_off, pre_sym, reg);
            let lv = pre_sym.r[lhs_r.id as int];
            let rv = pre_sym.r[reg.id as int];
            let res_sym = post_sym.r[dst_r.id as int];
            let (lval, rval, res_val) = (
                lv.eval(env)->Some_0,
                rv.eval(env)->Some_0,
                res_sym.eval(env)->Some_0,
            );
            lemma_u32_operand_eval(pre_sym, env, th, U32Operand::Reg { reg }, rval);
            match rv {
                WgSymU32::RingSlotOff8 => {
                    assert(0 <= lval + rval < 4294967296);
                    assert(spec_wrap32(lval + rval) == res_val);
                },
                WgSymU32::AWgOff => {
                    lemma_gmma_addr_bounds(env);
                    assert(0 <= lval + rval < 4294967296);
                    assert(spec_wrap32(lval + rval) == res_val);
                },
                WgSymU32::EpiSwzOff { col_off, swizzle } => {
                    assert(epi_off > 0);
                    let (sr, tm, tn, cb) = (
                        env.st_row(),
                        lay.tile_m as int,
                        lay.tile_n as int,
                        (env.lane() / 16) * 16 + (col_off as int),
                    );
                    assert(0 <= sr < tm && 0 <= cb < 2 * tn);
                    let lin = sr * (2 * tn) + cb;
                    assert(0 <= lin < 2 * tm * tn && (2 * tm * tn) % 128 == 0) by (nonlinear_arith)
                        requires
                            0 <= sr < tm,
                            0 <= cb < 2 * tn,
                            lin == sr * (2 * tn) + cb,
                            tm == 64 * (lay.cons_wgs as int),
                            tn == 32 || tn == 64,
                    ;
                    lemma_swizzle_within_128_limit(lin, 2 * tm * tn, swizzle);
                    assert(0 <= lval + rval < 4294967296);
                    assert(spec_wrap32(lval + rval) == res_val);
                },
                WgSymU32::EpiLinOff(col_off) => {
                    assert(epi_off > 0);
                    let (sr, tm, tn, cb) = (
                        env.st_row(),
                        lay.tile_m as int,
                        lay.tile_n as int,
                        (env.lane() / 16) * 16 + (col_off as int),
                    );
                    assert(0 <= sr < tm && 0 <= cb < 2 * tn);
                    assert(0 <= sr * (2 * tn) + cb < 2 * tm * tn) by (nonlinear_arith)
                        requires
                            0 <= sr < tm,
                            0 <= cb < 2 * tn,
                    ;
                    assert(0 <= lval + rval < 4294967296);
                    assert(spec_wrap32(lval + rval) == res_val);
                },
                _ => assert(false),
            }
            lemma_exec_u32_alu_commit(env.ctx, th, inst, dst_r.id, res_val);
            lemma_wf_update_r(lay, epi_off, pre_sym, dst_r.id, res_sym);
            lemma_matches_update_r(pre_sym, env, th, dst_r.id, res_sym, res_val);
        },
        _ => {},
    }
}

proof fn lemma_add_coord_sound(
    env: WgEvalEnv,
    th: ThreadState,
    pre_sym: WgSymFile,
    inst: KernelInst,
    post_sym: WgSymFile,
)
    requires
        env.valid(),
        wg_sym_file_wf(env.layout, env.epi_off, pre_sym),
        pre_sym.matches_thread(env, th),
        wg_step_sym_u32_alu(env.layout, env.epi_off, pre_sym, inst, post_sym),
        match inst {
            KernelInst::AddU32 { lhs_r, .. } => !(pre_sym.r[lhs_r.id as int] is SmemAddr),
            _ => false,
        },
    ensures
        wg_sym_file_wf(env.layout, env.epi_off, post_sym),
        spec_exec_inst(inst, env.ctx, th) is Ok,
        ({
            let next_th = spec_exec_inst(inst, env.ctx, th)->Ok_0;
            next_th.mem == th.mem && next_th.pc == th.pc && post_sym.matches_thread(
                env,
                spec_with_pc(next_th, th.pc + 1),
            )
        }),
{
    hide(spec_exec_inst);
    reveal(wg_step_sym_u32_alu);
    lemma_env_coord_bounds(env);
    let (lay, epi_off) = (env.layout, env.epi_off);
    match inst {
        KernelInst::AddU32 { dst_r, lhs_r, rhs_u32 } => {
            lemma_matches_get_r(pre_sym, env, th, lhs_r);
            lemma_wf_get_r(lay, epi_off, pre_sym, lhs_r);
            let lv = pre_sym.r[lhs_r.id as int];
            let lval = lv.eval(env)->Some_0;
            let rval: int = match rhs_u32 {
                U32Operand::Imm { val } => val as int,
                U32Operand::Reg { reg } => pre_sym.r[reg.id as int].eval(env)->Some_0,
            };
            lemma_u32_operand_eval(pre_sym, env, th, rhs_u32, rval);
            let res_sym = post_sym.r[dst_r.id as int];
            let res_val = res_sym.eval(env)->Some_0;
            let (cy, cx, tm, tn, mv, nv) = (
                env.ctx.coords.cta_y as int,
                env.ctx.coords.cta_x as int,
                lay.tile_m as int,
                lay.tile_n as int,
                lay.m_val as int,
                lay.n_val as int,
            );
            let (cwg, cwgs, it, tk, kv) = (
                env.cons_wg(),
                lay.cons_wgs as int,
                env.iter as int,
                lay.tile_k as int,
                lay.k_val as int,
            );
            assert(0 <= cy * tm + tm <= mv && 0 <= cx * tn + tn <= nv && (cwg + 1) * 64 <= tm && it
                * tk <= kv && (it + 1) * tk == it * tk + tk) by (nonlinear_arith)
                requires
                    0 <= cy,
                    (cy + 1) * tm <= mv,
                    0 <= cx,
                    (cx + 1) * tn <= nv,
                    0 <= cwg < cwgs,
                    tm == 64 * cwgs,
                    0 <= it <= kv / tk,
                    tk > 0,
                    tm > 0,
                    tn > 0,
            ;
            assert(lval + rval == res_val);
            assert(0 <= res_val < 4294967296);
            assert(spec_wrap32(lval + rval) == res_val);
            lemma_exec_u32_alu_commit(env.ctx, th, inst, dst_r.id, res_val);
            lemma_wf_update_r(lay, epi_off, pre_sym, dst_r.id, res_sym);
            lemma_matches_update_r(pre_sym, env, th, dst_r.id, res_sym, res_val);
        },
        _ => {},
    }
}

proof fn lemma_sub_mul_sound(
    env: WgEvalEnv,
    th: ThreadState,
    pre_sym: WgSymFile,
    inst: KernelInst,
    post_sym: WgSymFile,
)
    requires
        env.valid(),
        wg_sym_file_wf(env.layout, env.epi_off, pre_sym),
        pre_sym.matches_thread(env, th),
        wg_step_sym_u32_alu(env.layout, env.epi_off, pre_sym, inst, post_sym),
        inst is SubU32 || inst is MulLoU32,
        inst is SubU32 ==> !env.is_producer,
    ensures
        wg_sym_file_wf(env.layout, env.epi_off, post_sym),
        spec_exec_inst(inst, env.ctx, th) is Ok,
        ({
            let next_th = spec_exec_inst(inst, env.ctx, th)->Ok_0;
            next_th.mem == th.mem && next_th.pc == th.pc && post_sym.matches_thread(
                env,
                spec_with_pc(next_th, th.pc + 1),
            )
        }),
{
    reveal(wg_step_sym_u32_alu);
    lemma_env_coord_bounds(env);
    lemma_gmma_addr_bounds(env);
    let (lay, epi_off) = (env.layout, env.epi_off);
    match inst {
        KernelInst::SubU32 { dst_r, lhs_r, .. } => {
            lemma_matches_get_r(pre_sym, env, th, lhs_r);
            lemma_exec_u32_alu_commit(env.ctx, th, inst, dst_r.id, env.wg() - 1);
            lemma_wf_update_r(lay, epi_off, pre_sym, dst_r.id, WgSymU32::ConsWg);
            lemma_matches_update_r(pre_sym, env, th, dst_r.id, WgSymU32::ConsWg, env.wg() - 1);
        },
        KernelInst::MulLoU32 { dst_r, lhs_r, rhs_u32: U32Operand::Imm { val } } => {
            lemma_matches_get_r(pre_sym, env, th, lhs_r);
            let lval = pre_sym.r[lhs_r.id as int].eval(env)->Some_0;
            let res_sym = post_sym.r[dst_r.id as int];
            let res_val = res_sym.eval(env)->Some_0;
            let (cy, cx, tm, tn, mv, nv) = (
                env.ctx.coords.cta_y as int,
                env.ctx.coords.cta_x as int,
                lay.tile_m as int,
                lay.tile_n as int,
                lay.m_val as int,
                lay.n_val as int,
            );
            assert(0 <= cy * tm <= mv && 0 <= cx * tn <= nv) by (nonlinear_arith)
                requires
                    0 <= cy,
                    (cy + 1) * tm <= mv,
                    0 <= cx,
                    (cx + 1) * tn <= nv,
                    tm > 0,
                    tn > 0,
            ;
            assert(spec_wrap32(lval * (val as int)) == res_val);
            lemma_exec_u32_alu_commit(env.ctx, th, inst, dst_r.id, res_val);
            lemma_wf_update_r(lay, epi_off, pre_sym, dst_r.id, res_sym);
            lemma_matches_update_r(pre_sym, env, th, dst_r.id, res_sym, res_val);
        },
        _ => {},
    }
}

#[verifier::rlimit(60)]
proof fn lemma_mad_sound(
    env: WgEvalEnv,
    th: ThreadState,
    pre_sym: WgSymFile,
    inst: KernelInst,
    post_sym: WgSymFile,
)
    requires
        env.valid(),
        wg_sym_file_wf(env.layout, env.epi_off, pre_sym),
        pre_sym.matches_thread(env, th),
        wg_step_sym_u32_alu(env.layout, env.epi_off, pre_sym, inst, post_sym),
        inst is MadLoU32,
    ensures
        wg_sym_file_wf(env.layout, env.epi_off, post_sym),
        spec_exec_inst(inst, env.ctx, th) is Ok,
        ({
            let next_th = spec_exec_inst(inst, env.ctx, th)->Ok_0;
            next_th.mem == th.mem && next_th.pc == th.pc && post_sym.matches_thread(
                env,
                spec_with_pc(next_th, th.pc + 1),
            )
        }),
{
    reveal(wg_step_sym_u32_alu);
    lemma_env_coord_bounds(env);
    let (lay, epi_off) = (env.layout, env.epi_off);
    match inst {
        KernelInst::MadLoU32 { dst_r, a_r, b_u32: U32Operand::Imm { val }, c_r } => {
            lemma_matches_get_r(pre_sym, env, th, a_r);
            lemma_matches_get_r(pre_sym, env, th, c_r);
            lemma_wf_get_r(lay, epi_off, pre_sym, a_r);
            lemma_wf_get_r(lay, epi_off, pre_sym, c_r);
            let av = pre_sym.r[a_r.id as int].eval(env)->Some_0;
            let cv = pre_sym.r[c_r.id as int].eval(env)->Some_0;
            let res_sym = post_sym.r[dst_r.id as int];
            let res_val = res_sym.eval(env)->Some_0;
            match pre_sym.r[a_r.id as int] {
                WgSymU32::RingSlot => {
                    lemma_env_bounds(env);
                    lemma_gmma_addr_bounds(env);
                    assert(spec_wrap32(av * (val as int) + cv) == res_val);
                },
                WgSymU32::WgWarp => assert(spec_wrap32(av * (val as int) + cv) == res_val),
                WgSymU32::GlobalRow(_) => {
                    let (cy, cx, tm, tn, mv, nv) = (
                        env.ctx.coords.cta_y as int,
                        env.ctx.coords.cta_x as int,
                        lay.tile_m as int,
                        lay.tile_n as int,
                        lay.m_val as int,
                        lay.n_val as int,
                    );
                    let (cwg, cwgs, eb) = (
                        env.cons_wg(),
                        lay.cons_wgs as int,
                        lay.elem_bytes() as int,
                    );
                    assert(0 <= cy * tm + tm <= mv && 0 <= cx * tn + tn <= nv && (cwg + 1) * 64
                        <= tm && mv * nv < 4294967296) by (nonlinear_arith)
                        requires
                            0 <= cy,
                            (cy + 1) * tm <= mv,
                            0 <= cx,
                            (cx + 1) * tn <= nv,
                            0 <= cwg < cwgs,
                            tm == 64 * cwgs,
                            mv * nv * eb < 4294967296,
                            eb >= 2,
                            tm > 0,
                            tn > 0,
                    ;
                    assert(av * nv + cv < mv * nv) by (nonlinear_arith)
                        requires
                            0 <= av < mv,
                            0 <= cv < nv,
                    ;
                    assert(spec_wrap32(av * (val as int) + cv) == res_val);
                },
                WgSymU32::StRow | WgSymU32::WarpStRow => {
                    let (tm, tn) = (lay.tile_m as int, lay.tile_n as int);
                    assert(av * (2 * tn) + cv < 2 * tm * tn) by (nonlinear_arith)
                        requires
                            0 <= av < tm,
                            0 <= cv < 2 * tn,
                    ;
                    assert(spec_wrap32(av * (val as int) + cv) == res_val);
                },
                _ => assert(false),
            }
            lemma_exec_u32_alu_commit(env.ctx, th, inst, dst_r.id, res_val);
            lemma_wf_update_r(lay, epi_off, pre_sym, dst_r.id, res_sym);
            lemma_matches_update_r(pre_sym, env, th, dst_r.id, res_sym, res_val);
        },
        _ => {},
    }
}

proof fn lemma_shl_sound(
    env: WgEvalEnv,
    th: ThreadState,
    pre_sym: WgSymFile,
    inst: KernelInst,
    post_sym: WgSymFile,
)
    requires
        env.valid(),
        wg_sym_file_wf(env.layout, env.epi_off, pre_sym),
        pre_sym.matches_thread(env, th),
        wg_step_sym_u32_alu(env.layout, env.epi_off, pre_sym, inst, post_sym),
        inst is ShlB32,
    ensures
        wg_sym_file_wf(env.layout, env.epi_off, post_sym),
        spec_exec_inst(inst, env.ctx, th) is Ok,
        ({
            let next_th = spec_exec_inst(inst, env.ctx, th)->Ok_0;
            next_th.mem == th.mem && next_th.pc == th.pc && post_sym.matches_thread(
                env,
                spec_with_pc(next_th, th.pc + 1),
            )
        }),
{
    reveal(wg_step_sym_u32_alu);
    lemma_env_coord_bounds(env);
    let (lay, epi_off) = (env.layout, env.epi_off);
    match inst {
        KernelInst::ShlB32 { dst_r, src_r, shift } => {
            lemma_matches_get_r(pre_sym, env, th, src_r);
            lemma_wf_get_r(lay, epi_off, pre_sym, src_r);
            let sv = pre_sym.r[src_r.id as int].eval(env)->Some_0;
            let res_sym = post_sym.r[dst_r.id as int];
            let res_val = res_sym.eval(env)->Some_0;
            match pre_sym.r[src_r.id as int] {
                WgSymU32::ConsWg => lemma_shl6_and_mask_lt8(sv, 0u32, 1u32),
                WgSymU32::EpiSwzMask { col_off, mask } => {
                    let (sr, tm, tn, cb) = (
                        env.st_row(),
                        lay.tile_m as int,
                        lay.tile_n as int,
                        (env.lane() / 16) * 16 + (col_off as int),
                    );
                    assert(0 <= sr * (2 * tn) + cb < 2 * tm * tn) by (nonlinear_arith)
                        requires
                            0 <= sr < tm,
                            0 <= cb < 2 * tn,
                    ;
                    lemma_shl6_and_mask_lt8(0, (env.epi_lin(col_off) / 128) as u32, mask);
                    lemma_shl_small(sv);
                },
                WgSymU32::RingSlot | WgSymU32::LaneMod4 | WgSymU32::LaneHi16 => lemma_shl_small(sv),
                _ => assert(false),
            }
            assert(spec_shl_b32(sv, shift) == res_val);
            lemma_exec_u32_alu_commit(env.ctx, th, inst, dst_r.id, res_val);
            lemma_wf_update_r(lay, epi_off, pre_sym, dst_r.id, res_sym);
            lemma_matches_update_r(pre_sym, env, th, dst_r.id, res_sym, res_val);
        },
        _ => {},
    }
}

proof fn lemma_shr_sound(
    env: WgEvalEnv,
    th: ThreadState,
    pre_sym: WgSymFile,
    inst: KernelInst,
    post_sym: WgSymFile,
)
    requires
        env.valid(),
        wg_sym_file_wf(env.layout, env.epi_off, pre_sym),
        pre_sym.matches_thread(env, th),
        wg_step_sym_u32_alu(env.layout, env.epi_off, pre_sym, inst, post_sym),
        inst is ShrU32,
    ensures
        wg_sym_file_wf(env.layout, env.epi_off, post_sym),
        spec_exec_inst(inst, env.ctx, th) is Ok,
        ({
            let next_th = spec_exec_inst(inst, env.ctx, th)->Ok_0;
            next_th.mem == th.mem && next_th.pc == th.pc && post_sym.matches_thread(
                env,
                spec_with_pc(next_th, th.pc + 1),
            )
        }),
{
    reveal(wg_step_sym_u32_alu);
    lemma_env_coord_bounds(env);
    let (lay, epi_off) = (env.layout, env.epi_off);
    match inst {
        KernelInst::ShrU32 { dst_r, src_r, shift } => {
            lemma_matches_get_r(pre_sym, env, th, src_r);
            lemma_wf_get_r(lay, epi_off, pre_sym, src_r);
            let sv = pre_sym.r[src_r.id as int].eval(env)->Some_0;
            let res_sym = post_sym.r[dst_r.id as int];
            let res_val = res_sym.eval(env)->Some_0;
            match pre_sym.r[src_r.id as int] {
                WgSymU32::EpiLinOff(c) => {
                    let (sr, tm, tn, cb) = (
                        env.st_row(),
                        lay.tile_m as int,
                        lay.tile_n as int,
                        (env.lane() / 16) * 16 + (c as int),
                    );
                    assert(0 <= sv < 2 * tm * tn) by (nonlinear_arith)
                        requires
                            0 <= sr < tm,
                            0 <= cb < 2 * tn,
                            sv == sr * (2 * tn) + cb,
                    ;
                },
                WgSymU32::SmemAddr { region, slot_stride, wg_a_off, const_off } => {
                    lemma_env_bounds(env);
                    lemma_gmma_addr_bounds(env);
                    if const_off == lay.b_off && !wg_a_off {
                        assert(sv == env.slot_gmma_addr(true));
                    } else {
                        assert(const_off == lay.a_off && (wg_a_off || lay.cons_wgs == 1));
                        if !wg_a_off {
                            assert(env.cons_wg() == 0);
                        }
                        assert(sv == env.slot_gmma_addr(false));
                    }
                },
                WgSymU32::TidX | WgSymU32::WgTid | WgSymU32::LaneId => {},
                _ => assert(false),
            }
            lemma_shr_small(sv);
            assert(spec_shr_u32(sv, shift) == res_val);
            lemma_exec_u32_alu_commit(env.ctx, th, inst, dst_r.id, res_val);
            lemma_wf_update_r(lay, epi_off, pre_sym, dst_r.id, res_sym);
            lemma_matches_update_r(pre_sym, env, th, dst_r.id, res_sym, res_val);
        },
        _ => {},
    }
}

proof fn lemma_and_sound(
    env: WgEvalEnv,
    th: ThreadState,
    pre_sym: WgSymFile,
    inst: KernelInst,
    post_sym: WgSymFile,
)
    requires
        env.valid(),
        wg_sym_file_wf(env.layout, env.epi_off, pre_sym),
        pre_sym.matches_thread(env, th),
        wg_step_sym_u32_alu(env.layout, env.epi_off, pre_sym, inst, post_sym),
        inst is AndB32,
    ensures
        wg_sym_file_wf(env.layout, env.epi_off, post_sym),
        spec_exec_inst(inst, env.ctx, th) is Ok,
        ({
            let next_th = spec_exec_inst(inst, env.ctx, th)->Ok_0;
            next_th.mem == th.mem && next_th.pc == th.pc && post_sym.matches_thread(
                env,
                spec_with_pc(next_th, th.pc + 1),
            )
        }),
{
    reveal(wg_step_sym_u32_alu);
    lemma_env_coord_bounds(env);
    let (lay, epi_off) = (env.layout, env.epi_off);
    match inst {
        KernelInst::AndB32 { dst_r, src_r, mask } => {
            lemma_matches_get_r(pre_sym, env, th, src_r);
            lemma_wf_get_r(lay, epi_off, pre_sym, src_r);
            let sv = pre_sym.r[src_r.id as int].eval(env)->Some_0;
            let res_sym = post_sym.r[dst_r.id as int];
            let res_val = res_sym.eval(env)->Some_0;
            match pre_sym.r[src_r.id as int] {
                WgSymU32::TidX => {
                    let u: u32 = sv as u32;
                    lemma_and_b32(u, mask);
                    lemma_shl6_and_mask_lt8(0, u, 1u32);
                },
                WgSymU32::LaneId => {
                    let u: u32 = sv as u32;
                    lemma_and_b32(u, mask);
                    lemma_and_mask_props(u);
                },
                WgSymU32::GmmaAddrShr4 { is_b } => {
                    lemma_gmma_addr_bounds(env);
                    lemma_and_gmma_lo14(env.slot_gmma_addr(is_b));
                },
                WgSymU32::EpiSwzShr7(c) => {
                    let (sr, tm, tn, cb) = (
                        env.st_row(),
                        lay.tile_m as int,
                        lay.tile_n as int,
                        (env.lane() / 16) * 16 + (c as int),
                    );
                    let lin = sr * (2 * tn) + cb;
                    assert(0 <= lin < 2 * tm * tn) by (nonlinear_arith)
                        requires
                            0 <= sr < tm,
                            0 <= cb < 2 * tn,
                            lin == sr * (2 * tn) + cb,
                    ;
                    lemma_and_b32((lin / 128) as u32, mask);
                },
                _ => assert(false),
            }
            assert(spec_and_b32(sv, mask) == res_val);
            lemma_exec_u32_alu_commit(env.ctx, th, inst, dst_r.id, res_val);
            lemma_wf_update_r(lay, epi_off, pre_sym, dst_r.id, res_sym);
            lemma_matches_update_r(pre_sym, env, th, dst_r.id, res_sym, res_val);
        },
        _ => {},
    }
}

proof fn lemma_xor_sound(
    env: WgEvalEnv,
    th: ThreadState,
    pre_sym: WgSymFile,
    inst: KernelInst,
    post_sym: WgSymFile,
)
    requires
        env.valid(),
        wg_sym_file_wf(env.layout, env.epi_off, pre_sym),
        pre_sym.matches_thread(env, th),
        wg_step_sym_u32_alu(env.layout, env.epi_off, pre_sym, inst, post_sym),
        inst is XorB32,
    ensures
        wg_sym_file_wf(env.layout, env.epi_off, post_sym),
        spec_exec_inst(inst, env.ctx, th) is Ok,
        ({
            let next_th = spec_exec_inst(inst, env.ctx, th)->Ok_0;
            next_th.mem == th.mem && next_th.pc == th.pc && post_sym.matches_thread(
                env,
                spec_with_pc(next_th, th.pc + 1),
            )
        }),
{
    reveal(wg_step_sym_u32_alu);
    lemma_env_coord_bounds(env);
    let (lay, epi_off) = (env.layout, env.epi_off);
    match inst {
        KernelInst::XorB32 { dst_r, lhs_r, rhs_u32 } => {
            lemma_matches_get_r(pre_sym, env, th, lhs_r);
            lemma_wf_get_r(lay, epi_off, pre_sym, lhs_r);
            let lv = pre_sym.r[lhs_r.id as int].eval(env)->Some_0;
            let rv = match rhs_u32 {
                U32Operand::Imm { val } => val as int,
                U32Operand::Reg { reg } => pre_sym.r[reg.id as int].eval(env)->Some_0,
            };
            lemma_u32_operand_eval(pre_sym, env, th, rhs_u32, rv);
            let res_sym = post_sym.r[dst_r.id as int];
            let res_val = res_sym.eval(env)->Some_0;
            match pre_sym.r[lhs_r.id as int] {
                WgSymU32::RingParity => {
                    lemma_xor_b32(lv as u32, 1u32);
                    assert((0u32 ^ 1u32) == 1u32 && (1u32 ^ 1u32) == 0u32) by (bit_vector);
                },
                WgSymU32::EpiLinOff(c) => {
                    let (sr, tm, tn, cb) = (
                        env.st_row(),
                        lay.tile_m as int,
                        lay.tile_n as int,
                        (env.lane() / 16) * 16 + (c as int),
                    );
                    assert(0 <= lv < 2 * tm * tn) by (nonlinear_arith)
                        requires
                            0 <= sr < tm,
                            0 <= cb < 2 * tn,
                            lv == sr * (2 * tn) + cb,
                    ;
                    match rhs_u32 {
                        U32Operand::Reg { reg } => {
                            lemma_wf_get_r(lay, epi_off, pre_sym, reg);
                            match res_sym {
                                WgSymU32::EpiSwzOff { swizzle, .. } => lemma_xor_swizzle_eq(
                                    lv,
                                    swizzle,
                                ),
                                _ => {},
                            }
                        },
                        _ => {},
                    }
                },
                _ => assert(false),
            }
            assert(spec_xor_b32(lv, rv) == res_val);
            lemma_exec_u32_alu_commit(env.ctx, th, inst, dst_r.id, res_val);
            lemma_wf_update_r(lay, epi_off, pre_sym, dst_r.id, res_sym);
            lemma_matches_update_r(pre_sym, env, th, dst_r.id, res_sym, res_val);
        },
        _ => {},
    }
}

proof fn lemma_selp_sound(
    env: WgEvalEnv,
    th: ThreadState,
    pre_sym: WgSymFile,
    inst: KernelInst,
    post_sym: WgSymFile,
)
    requires
        env.valid(),
        wg_sym_file_wf(env.layout, env.epi_off, pre_sym),
        pre_sym.matches_thread(env, th),
        wg_step_sym_u32_alu(env.layout, env.epi_off, pre_sym, inst, post_sym),
        inst is SelpU32,
    ensures
        wg_sym_file_wf(env.layout, env.epi_off, post_sym),
        spec_exec_inst(inst, env.ctx, th) is Ok,
        ({
            let next_th = spec_exec_inst(inst, env.ctx, th)->Ok_0;
            next_th.mem == th.mem && next_th.pc == th.pc && post_sym.matches_thread(
                env,
                spec_with_pc(next_th, th.pc + 1),
            )
        }),
{
    reveal(wg_step_sym_u32_alu);
    lemma_env_coord_bounds(env);
    let (lay, epi_off) = (env.layout, env.epi_off);
    match inst {
        KernelInst::SelpU32 { dst_r, a_u32, b_u32, pred } => {
            reveal(WgSymFile::matches_thread);
            let cond = pre_sym.p[pred.id as int].eval(env)->Some_0;
            let av = match a_u32 {
                U32Operand::Imm { val } => val as int,
                U32Operand::Reg { reg } => pre_sym.r[reg.id as int].eval(env)->Some_0,
            };
            let bv = match b_u32 {
                U32Operand::Imm { val } => val as int,
                U32Operand::Reg { reg } => pre_sym.r[reg.id as int].eval(env)->Some_0,
            };
            lemma_u32_operand_eval(pre_sym, env, th, a_u32, av);
            lemma_u32_operand_eval(pre_sym, env, th, b_u32, bv);
            let res_sym = post_sym.r[dst_r.id as int];
            let res_val = res_sym.eval(env)->Some_0;
            assert((if cond {
                av
            } else {
                bv
            }) == res_val) by {
                let (stgs, it) = (lay.stages as int, env.iter as int);
                let (q, r) = (it / stgs, it % stgs);
                lemma_fundamental_div_mod(it, stgs);
                vstd::arithmetic::mul::lemma_mul_is_commutative(q, stgs);
                lemma_mod_bound(it, stgs);
                if r + 1 == stgs {
                    assert(it + 1 == (q + 1) * stgs) by (nonlinear_arith)
                        requires
                            it == q * stgs + r,
                            r + 1 == stgs,
                    ;
                    lemma_div_multiples_vanish(q + 1, stgs);
                    lemma_mod_multiples_basic(q + 1, stgs);
                    let p0: int = if env.is_producer {
                        1
                    } else {
                        0
                    };
                    assert(1 - ((p0 + q) % 2) == (p0 + q + 1) % 2);
                } else {
                    lemma_fundamental_div_mod_converse(it + 1, stgs, q, r + 1);
                }
            };
            lemma_exec_u32_alu_commit(env.ctx, th, inst, dst_r.id, res_val);
            lemma_wf_update_r(lay, epi_off, pre_sym, dst_r.id, res_sym);
            lemma_matches_update_r(pre_sym, env, th, dst_r.id, res_sym, res_val);
        },
        _ => {},
    }
}

/// Unified soundness dispatcher for `wg_step_sym_u32_alu`.
pub proof fn lemma_wg_alu_sound(
    env: WgEvalEnv,
    th: ThreadState,
    pre_sym: WgSymFile,
    inst: KernelInst,
    post_sym: WgSymFile,
)
    requires
        env.valid(),
        wg_sym_file_wf(env.layout, env.epi_off, pre_sym),
        pre_sym.matches_thread(env, th),
        wg_step_sym_u32_alu(env.layout, env.epi_off, pre_sym, inst, post_sym),
        inst is SubU32 ==> !env.is_producer,
    ensures
        wg_sym_file_wf(env.layout, env.epi_off, post_sym),
        spec_exec_inst(inst, env.ctx, th) is Ok,
        ({
            let next_th = spec_exec_inst(inst, env.ctx, th)->Ok_0;
            next_th.mem == th.mem && next_th.pc == th.pc && post_sym.matches_thread(
                env,
                spec_with_pc(next_th, th.pc + 1),
            )
        }),
{
    reveal(wg_step_sym_u32_alu);
    match inst {
        KernelInst::AddU32 { lhs_r, rhs_u32, .. } => {
            if pre_sym.r[lhs_r.id as int] is SmemAddr {
                if rhs_u32 is Imm {
                    lemma_add_smem_imm_sound(env, th, pre_sym, inst, post_sym);
                } else {
                    lemma_add_smem_reg_sound(env, th, pre_sym, inst, post_sym);
                }
            } else {
                lemma_add_coord_sound(env, th, pre_sym, inst, post_sym);
            }
        },
        KernelInst::SubU32 { .. } | KernelInst::MulLoU32 { .. } => lemma_sub_mul_sound(
            env,
            th,
            pre_sym,
            inst,
            post_sym,
        ),
        KernelInst::MadLoU32 { .. } => lemma_mad_sound(env, th, pre_sym, inst, post_sym),
        KernelInst::ShlB32 { .. } => lemma_shl_sound(env, th, pre_sym, inst, post_sym),
        KernelInst::ShrU32 { .. } => lemma_shr_sound(env, th, pre_sym, inst, post_sym),
        KernelInst::AndB32 { .. } => lemma_and_sound(env, th, pre_sym, inst, post_sym),
        KernelInst::XorB32 { .. } => lemma_xor_sound(env, th, pre_sym, inst, post_sym),
        _ => lemma_selp_sound(env, th, pre_sym, inst, post_sym),
    }
}

} // verus!
