//! Soundness proofs lifting `wg_step_sym_inst` and control-flow lines to
//! `cta_step_single_thread` for warp-specialized WGMMA kernels (`<= 6` args/fn).
use super::sym::*;
use super::sym_alu_sound::*;
use super::sym_eq::*;
use super::sym_step::*;
use crate::tiled::pipeline::cta_wf::*;
use crate::tiled::pipeline::sym_arith::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::launch::placement::{self, Placement};
use verikernel_model::launch::CoreLaunch;
use verikernel_model::machine::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::opspec::semantics::InputState;
use verimath_model::opspec::OpSpec;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// Bundled pure-step CTA context (`<= 6` args per lemma).
pub ghost struct WgSymStepCtx {
    pub s: OpSpec,
    pub l: CoreLaunch,
    pub inp: InputState,
    pub place: Placement,
    pub lines: Seq<FlatPtxLine>,
    pub contexts: Seq<ThreadContext>,
    pub env: WgEvalEnv,
    pub c_param_id: Option<u32>,
    pub t: int,
}

impl WgSymStepCtx {
    pub open spec fn wf(self, pre: CtaState) -> bool {
        &&& self.env.valid()
        &&& self.env.s == self.s && self.env.l == self.l
        &&& self.env.inp == self.inp && self.env.place == self.place
        &&& 0 <= self.t < self.contexts.len()
        &&& self.contexts[self.t] == self.env.ctx
        &&& cta_state_shapes(pre, self.contexts.len())
        &&& cta_threads_well_formed(pre)
        &&& match self.c_param_id {
            Some(pid) => self.env.ctx.params_u64.dom().contains(pid),
            None => true,
        }
    }
}

proof fn lemma_wg_misc_sound(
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
        wg_step_sym_inst(env.layout, env.epi_off, None, pre_sym, inst, post_sym),
        inst is ReadSpecial || inst is MovU32 || inst is MovF32 || inst is SetpU32,
        inst is MovF32 ==> match inst {
            KernelInst::MovF32 { dst_f, .. } => (dst_f.id as int) < th.f.len(),
            _ => true,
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
    reveal(WgEvalEnv::valid);
    reveal(WgSymFile::matches_thread);
    let lay = env.layout;
    match inst {
        KernelInst::ReadSpecial { dst_r, .. } => {
            let res_sym = post_sym.r[dst_r.id as int];
            lemma_wf_update_r(lay, env.epi_off, pre_sym, dst_r.id, res_sym);
            lemma_matches_update_r(pre_sym, env, th, dst_r.id, res_sym, res_sym.eval(env)->Some_0);
        },
        KernelInst::MovU32 { dst_r, src_u32: U32Operand::Imm { val } } => {
            lemma_wf_update_r(lay, env.epi_off, pre_sym, dst_r.id, WgSymU32::Const(val));
            lemma_matches_update_r(pre_sym, env, th, dst_r.id, WgSymU32::Const(val), val as int);
        },
        KernelInst::MovF32 { .. } => {},
        KernelInst::SetpU32 { dst_p, op, lhs_r, rhs_u32 } => {
            let lv = pre_sym.r[lhs_r.id as int].eval(env)->Some_0;
            let rv = match rhs_u32 {
                U32Operand::Imm { val } => val as int,
                U32Operand::Reg { reg } => pre_sym.r[reg.id as int].eval(env)->Some_0,
            };
            lemma_u32_operand_eval(pre_sym, env, th, rhs_u32, rv);
            let res_sym = post_sym.p[dst_p.id as int];
            let res_val = res_sym.eval(env)->Some_0;
            match pre_sym.r[lhs_r.id as int] {
                WgSymU32::LoopK => {
                    let (it, tk, tr, kv) = (
                        env.iter as int,
                        lay.tile_k as int,
                        lay.trips() as int,
                        lay.k_val as int,
                    );
                    lemma_fundamental_div_mod(kv, tk);
                    assert((it < tr) == (it * tk < kv)) by (nonlinear_arith)
                        requires
                            tk > 0,
                            tr == kv / tk,
                            kv == tr * tk,
                            0 <= it,
                    ;
                },
                _ => {},
            }
            assert(spec_cmp(op, lv, rv) == res_val);
            lemma_wf_update_p(lay, env.epi_off, pre_sym, dst_p.id, res_sym);
            lemma_matches_update_p(pre_sym, env, th, dst_p.id, res_sym, res_val);
        },
        _ => {},
    }
}

/// Frame helpers for `rd`/`p` updates, `rd` reads, subsumption, and isolated descriptor commit.
pub proof fn lemma_matches_get_rd(pre_sym: WgSymFile, env: WgEvalEnv, th: ThreadState, reg: Reg64)
    requires
        pre_sym.matches_thread(env, th),
        (reg.id as int) < pre_sym.rd.len(),
        pre_sym.rd[reg.id as int].eval(env) is Some,
    ensures
        pre_sym.rd.len() == th.rd.len(),
        spec_current_rd(th, reg) == Ok(pre_sym.rd[reg.id as int].eval(env)->Some_0),
{
    reveal(WgSymFile::matches_thread);
}

pub proof fn lemma_matches_update_rd(
    pre_sym: WgSymFile,
    env: WgEvalEnv,
    th: ThreadState,
    dst: u32,
    sym_v: WgSymU64,
    val: int,
)
    requires
        pre_sym.matches_thread(env, th),
        (dst as int) < pre_sym.rd.len(),
        match sym_v.eval(env) {
            Some(v) => v == val,
            None => true,
        },
    ensures
        (WgSymFile { rd: pre_sym.rd.update(dst as int, sym_v), ..pre_sym }).matches_thread(
            env,
            spec_with_pc(spec_set_rd(th, dst, val), th.pc + 1),
        ),
{
    reveal(WgSymFile::matches_thread);
}

pub proof fn lemma_matches_update_p(
    pre_sym: WgSymFile,
    env: WgEvalEnv,
    th: ThreadState,
    dst: u32,
    sym_v: WgSymPred,
    val: bool,
)
    requires
        pre_sym.matches_thread(env, th),
        (dst as int) < pre_sym.p.len(),
        match sym_v.eval(env) {
            Some(v) => v == val,
            None => true,
        },
    ensures
        (WgSymFile { p: pre_sym.p.update(dst as int, sym_v), ..pre_sym }).matches_thread(
            env,
            spec_with_pc(spec_set_p(th, dst, val), th.pc + 1),
        ),
{
    reveal(WgSymFile::matches_thread);
}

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

proof fn lemma_exec_desc_commit(
    ctx: ThreadContext,
    th: ThreadState,
    inst: KernelInst,
    dst: u32,
    val: int,
)
    requires
        (dst as int) < th.rd.len(),
        match inst {
            KernelInst::CvtU64U32 { dst_rd, src_r } => dst_rd.id == dst && spec_current_r(th, src_r)
                == Ok(val),
            KernelInst::OrB64Imm { dst_rd, src_rd, imm64 } => dst_rd.id == dst && spec_current_rd(
                th,
                src_rd,
            ) is Ok && spec_or_low(spec_current_rd(th, src_rd)->Ok_0, imm64 as int, 64) == val,
            KernelInst::AddU64Imm { dst_rd, lhs_rd, imm64 } => dst_rd.id == dst && spec_current_rd(
                th,
                lhs_rd,
            ) is Ok && spec_wrap64(spec_current_rd(th, lhs_rd)->Ok_0 + (imm64 as int)) == val,
            _ => false,
        },
    ensures
        spec_exec_inst(inst, ctx, th) == Ok::<ThreadState, StepFault>(spec_set_rd(th, dst, val)),
{
}

proof fn lemma_wg_desc_sound(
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
        wg_step_sym_inst(env.layout, env.epi_off, None, pre_sym, inst, post_sym),
        inst is CvtU64U32 || inst is OrB64Imm || inst is AddU64Imm,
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
    lemma_env_bounds(env);
    lemma_gmma_addr_bounds(env);
    let lay = env.layout;
    match inst {
        KernelInst::CvtU64U32 { dst_rd, src_r } => {
            lemma_matches_get_r(pre_sym, env, th, src_r);
            let sv = pre_sym.r[src_r.id as int].eval(env)->Some_0;
            let res_sym = post_sym.rd[dst_rd.id as int];
            lemma_exec_desc_commit(env.ctx, th, inst, dst_rd.id, sv);
            lemma_wf_update_rd(lay, env.epi_off, pre_sym, dst_rd.id, res_sym);
            lemma_matches_update_rd(pre_sym, env, th, dst_rd.id, res_sym, sv);
        },
        KernelInst::OrB64Imm { dst_rd, src_rd, .. } => {
            lemma_matches_get_rd(pre_sym, env, th, src_rd);
            match pre_sym.rd[src_rd.id as int] {
                WgSymU64::GmmaDescLo { is_b } => {
                    let sw = if is_b {
                        lay.swizzle_b
                    } else {
                        lay.swizzle_a
                    };
                    lemma_gmma_desc_or(env.slot_gmma_addr(is_b), sw);
                    let res_sym = WgSymU64::GmmaDesc { is_b, byte_delta: 0 };
                    let rv = res_sym.eval(env)->Some_0;
                    lemma_exec_desc_commit(env.ctx, th, inst, dst_rd.id, rv);
                    lemma_wf_update_rd(lay, env.epi_off, pre_sym, dst_rd.id, res_sym);
                    lemma_matches_update_rd(pre_sym, env, th, dst_rd.id, res_sym, rv);
                },
                _ => {},
            }
        },
        KernelInst::AddU64Imm { dst_rd, lhs_rd, imm64 } => {
            lemma_matches_get_rd(pre_sym, env, th, lhs_rd);
            lemma_wf_get_rd(lay, env.epi_off, pre_sym, lhs_rd);
            match pre_sym.rd[lhs_rd.id as int] {
                WgSymU64::GmmaDesc { is_b, byte_delta } => {
                    let sw = if is_b {
                        lay.swizzle_b
                    } else {
                        lay.swizzle_a
                    };
                    lemma_gmma_desc_add_offset(
                        env.slot_gmma_addr(is_b),
                        byte_delta as int,
                        imm64,
                        sw,
                    );
                    let res_sym = post_sym.rd[dst_rd.id as int];
                    let rv = res_sym.eval(env)->Some_0;
                    lemma_exec_desc_commit(env.ctx, th, inst, dst_rd.id, rv);
                    lemma_wf_update_rd(lay, env.epi_off, pre_sym, dst_rd.id, res_sym);
                    lemma_matches_update_rd(pre_sym, env, th, dst_rd.id, res_sym, rv);
                },
                _ => {},
            }
        },
        _ => {},
    }
}

proof fn lemma_wg_addr64_sound(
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
        wg_step_sym_inst(env.layout, env.epi_off, None, pre_sym, inst, post_sym),
        inst is LoadParamU64 || inst is MulWideU32 || inst is AddU64,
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
    reveal(WgEvalEnv::valid);
    reveal(WgSymFile::matches_thread);
    let lay = env.layout;
    let epi_off = env.epi_off;
    let (cy, cx, tm, tn, mv, nv) = (
        env.ctx.coords.cta_y as int,
        env.ctx.coords.cta_x as int,
        lay.tile_m as int,
        lay.tile_n as int,
        lay.m_val as int,
        lay.n_val as int,
    );
    assert(0 <= cy * tm + tm <= mv) by (nonlinear_arith)
        requires
            0 <= cy,
            (cy + 1) * tm <= mv,
            tm > 0,
    ;
    assert(0 <= cx * tn + tn <= nv) by (nonlinear_arith)
        requires
            0 <= cx,
            (cx + 1) * tn <= nv,
            tn > 0,
    ;
    match inst {
        KernelInst::LoadParamU64 { dst_rd, param_id } => {
            lemma_wf_update_rd(lay, epi_off, pre_sym, dst_rd.id, WgSymU64::OutPtr);
            lemma_matches_update_rd(
                pre_sym,
                env,
                th,
                dst_rd.id,
                WgSymU64::OutPtr,
                env.ctx.params_u64[param_id] as int,
            );
        },
        KernelInst::MulWideU32 { dst_rd, lhs_r, rhs_u32: U32Operand::Imm { val } } => {
            let lv = pre_sym.r[lhs_r.id as int].eval(env)->Some_0;
            let res_sym = post_sym.rd[dst_rd.id as int];
            let res_val = res_sym.eval(env)->Some_0;
            lemma_wf_get_r(lay, epi_off, pre_sym, lhs_r);
            match pre_sym.r[lhs_r.id as int] {
                WgSymU32::FlatOut { row_off, col_off } => {
                    let r = env.wg_m_base() + env.wg_warp() * 16 + (env.lane() / 4) + (
                    row_off as int);
                    let c = env.n_base() + 2 * (env.lane() % 4) + (col_off as int);
                    assert(r * nv + c < mv * nv) by (nonlinear_arith)
                        requires
                            0 <= r < mv,
                            0 <= c < nv,
                    ;
                },
                _ => {},
            }
            assert(0 <= res_val < 4294967296) by (nonlinear_arith)
                requires
                    0 <= lv < mv * nv,
                    res_val == lv * (val as int),
                    mv * nv * (val as int) < 4294967296,
                    val > 0,
            ;
            lemma_wf_update_rd(lay, epi_off, pre_sym, dst_rd.id, res_sym);
            lemma_matches_update_rd(pre_sym, env, th, dst_rd.id, res_sym, res_val);
        },
        KernelInst::AddU64 { dst_rd, lhs_rd, rhs_rd } => {
            lemma_wf_get_rd(lay, epi_off, pre_sym, rhs_rd);
            let lv = pre_sym.rd[lhs_rd.id as int].eval(env)->Some_0;
            let rv = pre_sym.rd[rhs_rd.id as int].eval(env)->Some_0;
            let res_sym = post_sym.rd[dst_rd.id as int];
            let res_val = res_sym.eval(env)->Some_0;
            match pre_sym.rd[rhs_rd.id as int] {
                WgSymU64::ByteOff { row_off, col_off, elem_bytes } => {
                    let r = env.wg_m_base() + env.wg_warp() * 16 + (env.lane() / 4) + (
                    row_off as int);
                    let c = env.n_base() + 2 * (env.lane() % 4) + (col_off as int);
                    assert(r * nv + c < mv * nv) by (nonlinear_arith)
                        requires
                            0 <= r < mv,
                            0 <= c < nv,
                    ;
                    assert(0 <= rv < mv * nv * (elem_bytes as int)) by (nonlinear_arith)
                        requires
                            0 <= r * nv + c < mv * nv,
                            rv == (r * nv + c) * (elem_bytes as int),
                            elem_bytes > 0,
                    ;
                },
                _ => {},
            }
            assert(spec_wrap64(lv + rv) == res_val);
            lemma_wf_update_rd(lay, epi_off, pre_sym, dst_rd.id, res_sym);
            lemma_matches_update_rd(pre_sym, env, th, dst_rd.id, res_sym, res_val);
        },
        _ => {},
    }
}

/// Lift any pure `wg_step_sym_inst` transition into a `cta_step_single_thread`
/// witness preserving `matches_thread` and framing all CTA memory, barriers,
/// async queues, register caps, and other threads.
pub proof fn lemma_wg_pure_step_cta(
    c: WgSymStepCtx,
    pre: CtaState,
    pre_sym: WgSymFile,
    post_sym: WgSymFile,
) -> (post: CtaState)
    requires
        c.wf(pre),
        wg_sym_file_wf(c.env.layout, c.env.epi_off, pre_sym),
        pre_sym.matches_thread(c.env, pre.threads[c.t]),
        pre.threads[c.t].pc < c.lines.len(),
        c.lines[pre.threads[c.t].pc as int] is Inst,
        ({
            let inst = c.lines[pre.threads[c.t].pc as int]->Inst_inst;
            &&& wg_step_sym_inst(c.env.layout, c.env.epi_off, c.c_param_id, pre_sym, inst, post_sym)
            &&& wgmma_reg_hazard_free(pre.pending_wgmmas, c.t, inst)
            &&& (inst is SubU32 ==> !c.env.is_producer)
            &&& (inst is MovF32 ==> match inst {
                KernelInst::MovF32 { dst_f, .. } => (dst_f.id as int) < pre.threads[c.t].f.len(),
                _ => true,
            })
        }),
    ensures
        cta_step_single_thread(&c.s, &c.l, &c.inp, c.place, c.lines, c.contexts, pre, post, c.t),
        wg_sym_file_wf(c.env.layout, c.env.epi_off, post_sym),
        post_sym.matches_thread(c.env, post.threads[c.t]),
        post.threads[c.t].pc == pre.threads[c.t].pc + 1,
        post.threads[c.t].mem == pre.threads[c.t].mem,
        forall|u: int| 0 <= u < pre.threads.len() && u != c.t ==> post.threads[u] == pre.threads[u],
        post.threads.len() == pre.threads.len(),
        post.events == pre.events && post.smem == pre.smem && post.smem_ideal == pre.smem_ideal,
        post.barriers == pre.barriers && post.barrier_released == pre.barrier_released,
        post.barrier_init_owner == pre.barrier_init_owner && post.barrier_release_clock
            == pre.barrier_release_clock,
        post.barrier_phase_vclock == pre.barrier_phase_vclock && post.barrier_phase_tma
            == pre.barrier_phase_tma,
        post.pending_loads == pre.pending_loads && post.pending_stores == pre.pending_stores,
        post.pending_wgmmas == pre.pending_wgmmas && post.next_wgmma_group == pre.next_wgmma_group,
        post.wg_reg_cap == pre.wg_reg_cap && post.next_bulk_group == pre.next_bulk_group,
        post.tma_acquired == pre.tma_acquired && post.smem_tma_sync == pre.smem_tma_sync,
        post.smem_unpublished_generic == pre.smem_unpublished_generic,
        post.smem_last_write == pre.smem_last_write && post.smem_last_reads == pre.smem_last_reads,
        post.vclock == pre.vclock && post.consumer_cursor == pre.consumer_cursor,
        post.wgmma_seen_fence == pre.wgmma_seen_fence && post.bar_epoch == pre.bar_epoch,
        post.block_branch_history == pre.block_branch_history && post.warp_branch_history
            == pre.warp_branch_history && post.wg_branch_history == pre.wg_branch_history,
        post.global_ideal == pre.global_ideal,
{
    reveal(cta_step_single_thread);
    reveal(WgEvalEnv::valid);
    reveal(WgSymFile::matches_thread);
    let th = pre.threads[c.t];
    let inst = c.lines[th.pc as int]->Inst_inst;
    match inst {
        KernelInst::SmemBase { dst_r, region_id } => {
            let r = placement::general_binding(&c.l, c.place, region_id)->Some_0;
            let next_th = spec_with_pc(spec_set_r(th, dst_r.id, r.base as int), th.pc + 1);
            let sym_v = WgSymU32::SmemAddr {
                region: region_id,
                slot_stride: 0,
                wg_a_off: false,
                const_off: 0,
            };
            lemma_wf_update_r(c.env.layout, c.env.epi_off, pre_sym, dst_r.id, sym_v);
            lemma_matches_update_r(pre_sym, c.env, th, dst_r.id, sym_v, r.base as int);
            CtaState {
                threads: pre.threads.update(c.t, next_th),
                packed_regs: pre.packed_regs.update(
                    c.t,
                    clear_packed_reg(pre.packed_regs[c.t], dst_r.id),
                ),
                wgmma_unfenced_r: mark_unfenced_r(pre.wgmma_unfenced_r, c.t, inst),
                ..pre
            }
        },
        KernelInst::LoadParamTensorMap { dst_rd, param_id } => {
            let val = c.env.ctx.params_u64[param_id] as int;
            let next_th = spec_with_pc(spec_set_rd(th, dst_rd.id, val), th.pc + 1);
            lemma_wf_update_rd(
                c.env.layout,
                c.env.epi_off,
                pre_sym,
                dst_rd.id,
                WgSymU64::TensorMap(param_id),
            );
            lemma_matches_update_rd(
                pre_sym,
                c.env,
                th,
                dst_rd.id,
                WgSymU64::TensorMap(param_id),
                val,
            );
            CtaState { threads: pre.threads.update(c.t, next_th), ..pre }
        },
        _ => {
            if inst is ReadSpecial || inst is MovU32 || inst is MovF32 || inst is SetpU32 {
                lemma_wg_misc_sound(c.env, th, pre_sym, inst, post_sym);
            } else if inst is CvtU64U32 || inst is OrB64Imm || inst is AddU64Imm {
                lemma_wg_desc_sound(c.env, th, pre_sym, inst, post_sym);
            } else if inst is LoadParamU64 || inst is MulWideU32 || inst is AddU64 {
                lemma_wg_addr64_sound(c.env, th, pre_sym, inst, post_sym);
            } else {
                lemma_wg_alu_sound(c.env, th, pre_sym, inst, post_sym);
            }
            let next_th = spec_with_pc(spec_exec_inst(inst, c.env.ctx, th)->Ok_0, th.pc + 1);
            let iv = IdealValues { regs: pre.ideal_regs[c.t], words: pre.global_ideal };
            let next_iv = ideal_transfer(inst, th, iv)->Some_0;
            let next_packed = match inst_dst_r(inst) {
                Some(id) => pre.packed_regs.update(c.t, clear_packed_reg(pre.packed_regs[c.t], id)),
                None => pre.packed_regs,
            };
            assert(pre.events.update(c.t, pre.events[c.t]) =~= pre.events);
            CtaState {
                threads: pre.threads.update(c.t, next_th),
                ideal_regs: pre.ideal_regs.update(c.t, next_iv.regs),
                packed_regs: next_packed,
                wgmma_unfenced_f: mark_unfenced_f(pre.wgmma_unfenced_f, c.t, inst),
                wgmma_unfenced_r: mark_unfenced_r(pre.wgmma_unfenced_r, c.t, inst),
                ..pre
            }
        },
    }
}

/// Lift `Label`, `Branch`, or `BranchIf` into `cta_step_single_thread`.
pub proof fn lemma_wg_ctrl_step_cta(c: WgSymStepCtx, pre: CtaState, sym: WgSymFile) -> (post:
    CtaState)
    requires
        c.wf(pre),
        sym.matches_thread(c.env, pre.threads[c.t]),
        pre.threads[c.t].pc < c.lines.len(),
        match c.lines[pre.threads[c.t].pc as int] {
            FlatPtxLine::Label { .. } => true,
            FlatPtxLine::Branch { target_label } => spec_find_label(c.lines, target_label) is Some,
            FlatPtxLine::BranchIf { pred, target_label, .. } => {
                (pred.id as int) < sym.p.len() && sym.p[pred.id as int].eval(c.env) is Some
                    && spec_find_label(c.lines, target_label) is Some
            },
            _ => false,
        },
    ensures
        cta_step_single_thread(&c.s, &c.l, &c.inp, c.place, c.lines, c.contexts, pre, post, c.t),
        sym.matches_thread(c.env, post.threads[c.t]),
        forall|u: int| 0 <= u < pre.threads.len() && u != c.t ==> post.threads[u] == pre.threads[u],
        post.events == pre.events && post.smem == pre.smem && post.smem_ideal == pre.smem_ideal,
        post.barriers == pre.barriers && post.barrier_released == pre.barrier_released,
        post.pending_loads == pre.pending_loads && post.pending_stores == pre.pending_stores,
        post.pending_wgmmas == pre.pending_wgmmas && post.wg_reg_cap == pre.wg_reg_cap,
        post.tma_acquired == pre.tma_acquired && post.smem_tma_sync == pre.smem_tma_sync,
        post.smem_unpublished_generic == pre.smem_unpublished_generic,
        post.smem_last_write == pre.smem_last_write && post.smem_last_reads == pre.smem_last_reads,
        post.vclock == pre.vclock && post.consumer_cursor == pre.consumer_cursor,
        post.next_bulk_group == pre.next_bulk_group && post.global_ideal == pre.global_ideal,
        match c.lines[pre.threads[c.t].pc as int] {
            FlatPtxLine::Label { .. } => post.threads[c.t].pc == pre.threads[c.t].pc + 1,
            FlatPtxLine::Branch { target_label } => post.threads[c.t].pc == spec_find_label(
                c.lines,
                target_label,
            )->Some_0,
            FlatPtxLine::BranchIf { pred, negated, target_label } => {
                let pval = sym.p[pred.id as int].eval(c.env)->Some_0;
                let taken = if negated {
                    !pval
                } else {
                    pval
                };
                post.threads[c.t].pc == (if taken {
                    spec_find_label(c.lines, target_label)->Some_0
                } else {
                    pre.threads[c.t].pc + 1
                })
            },
            _ => false,
        },
{
    reveal(cta_step_single_thread);
    reveal(WgSymFile::matches_thread);
    let th = pre.threads[c.t];
    let line = c.lines[th.pc as int];
    let (next_th, next_bhist, next_whist, next_wghist) = match line {
        FlatPtxLine::Label { .. } => (
            spec_with_pc(th, th.pc + 1),
            pre.block_branch_history,
            pre.warp_branch_history,
            pre.wg_branch_history,
        ),
        FlatPtxLine::Branch { target_label } => (
            spec_with_pc(th, spec_find_label(c.lines, target_label)->Some_0),
            pre.block_branch_history,
            pre.warp_branch_history,
            pre.wg_branch_history,
        ),
        FlatPtxLine::BranchIf { pred, negated, target_label } => {
            let pval = sym.p[pred.id as int].eval(c.env)->Some_0;
            let taken = if negated {
                !pval
            } else {
                pval
            };
            (
                spec_with_pc(
                    th,
                    if taken {
                        spec_find_label(c.lines, target_label)->Some_0
                    } else {
                        th.pc + 1
                    },
                ),
                record_branch_history(
                    c.lines,
                    pre.block_branch_history,
                    c.t,
                    th.pc,
                    taken,
                    CollectiveScope::Block,
                ),
                record_branch_history(
                    c.lines,
                    pre.warp_branch_history,
                    c.t,
                    th.pc,
                    taken,
                    CollectiveScope::Warp,
                ),
                record_branch_history(
                    c.lines,
                    pre.wg_branch_history,
                    c.t,
                    th.pc,
                    taken,
                    CollectiveScope::Warpgroup,
                ),
            )
        },
        _ => (th, pre.block_branch_history, pre.warp_branch_history, pre.wg_branch_history),
    };
    assert(pre.events.update(c.t, pre.events[c.t]) =~= pre.events);
    assert(pre.ideal_regs.update(c.t, pre.ideal_regs[c.t]) =~= pre.ideal_regs);
    CtaState {
        threads: pre.threads.update(c.t, next_th),
        block_branch_history: next_bhist,
        warp_branch_history: next_whist,
        wg_branch_history: next_wghist,
        ..pre
    }
}

} // verus!
