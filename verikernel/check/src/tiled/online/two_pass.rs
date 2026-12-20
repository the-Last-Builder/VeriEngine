//! Two-pass rescaled-monoid reduction matcher and O(1) thread execution proof
//! (matches `causal.rs` verbatim as well as generalized `Full`/`SlidingWindow`,
//! symbolic `S`, `G = 2^g >= 1`, and `Bf16 | F32` two-pass kernels).
use super::dot_match::*;
use super::err::*;
use super::err_online::*;
use super::loop_acc::*;
use super::loop_acc_match::*;
use super::loop_epilogue::*;
use super::loop_max::*;
use super::loop_max_match::*;
use super::prologue::*;
use super::prologue_sym::*;
use super::spec_types::*;
use super::steps::*;
use verikernel_model::counted_loop::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::launch::CmpOp;
use verikernel_model::machine::*;
use verikernel_model::operational::*;
use verimath_check::model_proofs::rounding::*;
use verimath_model::analysis::Cut;
use verimath_model::opspec::value::*;
use verimath_model::opspec::Storage;
use verimath_model::rounding::*;
use verimath_model::CoreDy;
use vstd::prelude::*;

pub(super) use super::two_pass_match::*;

verus! {

/// Matched two-pass kernel program:
/// prologue -> `m = -16.0` -> `MaxLoopProg(0..S)` -> `(j2=0, num=0, mass=0)` ->
/// `AccLoopProg(0..S)` -> `EpilogueProg`.
pub struct TwoPassProg {
    pub env: PrologueEnv,
    pub p_end: usize,
    pub sym_r: Ghost<Seq<SymU32>>,
    pub sym_rd: Ghost<Seq<SymU64>>,
    pub init_j1_after_m: bool,
    pub m_f: RegF32,
    pub max_loop: MaxLoopProg,
    pub j2_before_nf: bool,
    pub num_f: RegF32,
    pub mass_f: RegF32,
    pub acc_loop: AccLoopProg,
    pub epilogue: EpilogueProg,
}

impl TwoPassProg {
    pub(super) open spec fn valid_in(
        &self,
        lines: Seq<FlatPtxLine>,
        mask_kind: MaskKind,
        r_len: nat,
        rd_len: nat,
        f_len: nat,
        h_len: nat,
        p_len: nat,
    ) -> bool {
        let pe = self.p_end as nat;
        let max_pc = pe + (if self.init_j1_after_m {
            2nat
        } else {
            1nat
        });
        let mid_pc = self.max_loop.end_pc();
        let acc_pc = mid_pc + 3;
        let ep_pc = self.acc_loop.end_pc();
        let sr = self.sym_r@;
        let srd = self.sym_rd@;
        &&& pe + 2 <= lines.len()
        &&& sym_run_spec(self.env, lines, pe, r_len, rd_len) == Some((sr, srd))
        &&& sr.len() == r_len && srd.len() == rd_len
        // Register bounds
        &&& self.m_f.id < f_len && self.num_f.id < f_len && self.mass_f.id < f_len
        &&& self.max_loop.j_r.id < r_len && self.max_loop.end_r.id < r_len
            && self.max_loop.dot.row_r.id < r_len && self.max_loop.dot.d_r.id < r_len
            && self.max_loop.dot.width_r.id < r_len && self.max_loop.dot.i_r.id < r_len
        &&& self.max_loop.dot.k_ptr_rd.id < rd_len && self.max_loop.dot.q_row_rd.id < rd_len
            && self.max_loop.dot.k_bytes_rd.id < rd_len && self.max_loop.dot.k_row_rd.id < rd_len
            && self.max_loop.dot.off_rd.id < rd_len && self.max_loop.dot.q_addr_rd.id < rd_len
            && self.max_loop.dot.k_addr_rd.id < rd_len
        &&& self.max_loop.dot.dot_f.id < f_len && self.max_loop.dot.q_f.id < f_len
            && self.max_loop.dot.k_f.id < f_len && self.max_loop.dot.score_f.id < f_len
        &&& self.max_loop.dot.q_tmp_h.id < h_len && self.max_loop.dot.k_tmp_h.id < h_len
        &&& self.max_loop.loop_p.id < p_len && self.max_loop.dot.loop_p.id < p_len
        &&& match self.max_loop.selp_dst {
            Some(sf) => sf.id < f_len,
            None => true,
        }
        &&& match self.max_loop.dot.mask {
            MaskProg::Full => true,
            MaskProg::CausalGt { mask_p } | MaskProg::CausalLt { mask_p } => mask_p.id < p_len,
            MaskProg::WindowGe { tmp_r, mask_p, .. } | MaskProg::WindowGt { tmp_r, mask_p, .. } => {
                tmp_r.id < r_len && mask_p.id < p_len
            },
        }
        &&& self.acc_loop.j_r.id < r_len && self.acc_loop.end_r.id < r_len
            && self.acc_loop.dot.row_r.id < r_len && self.acc_loop.dot.d_r.id < r_len
            && self.acc_loop.dot.width_r.id < r_len && self.acc_loop.dot.i_r.id < r_len
        &&& self.acc_loop.v_ptr_rd.id < rd_len && self.acc_loop.comp_rd.id < rd_len
            && self.acc_loop.v_bytes_rd.id < rd_len && self.acc_loop.v_row_rd.id < rd_len
            && self.acc_loop.v_addr_rd.id < rd_len && self.acc_loop.dot.k_ptr_rd.id < rd_len
            && self.acc_loop.dot.q_row_rd.id < rd_len && self.acc_loop.dot.k_bytes_rd.id < rd_len
            && self.acc_loop.dot.k_row_rd.id < rd_len && self.acc_loop.dot.off_rd.id < rd_len
            && self.acc_loop.dot.q_addr_rd.id < rd_len && self.acc_loop.dot.k_addr_rd.id < rd_len
        &&& self.acc_loop.v_f.id < f_len && self.acc_loop.diff_f.id < f_len
            && self.acc_loop.arg_f.id < f_len && self.acc_loop.exp_f.id < f_len
            && self.acc_loop.dot.dot_f.id < f_len && self.acc_loop.dot.q_f.id < f_len
            && self.acc_loop.dot.k_f.id < f_len && self.acc_loop.dot.score_f.id < f_len
        &&& self.acc_loop.v_tmp_h.id < h_len && self.acc_loop.dot.q_tmp_h.id < h_len
            && self.acc_loop.dot.k_tmp_h.id < h_len
        &&& self.acc_loop.loop_p.id < p_len && self.acc_loop.dot.loop_p.id < p_len
        &&& match self.acc_loop.selp_present {
            Some(sf) => sf.id < f_len,
            None => true,
        }
        &&& match self.acc_loop.selp_zero {
            Some(sf) => sf.id < f_len,
            None => true,
        }
        &&& match self.acc_loop.dot.mask {
            MaskProg::Full => true,
            MaskProg::CausalGt { mask_p } | MaskProg::CausalLt { mask_p } => mask_p.id < p_len,
            MaskProg::WindowGe { tmp_r, mask_p, .. } | MaskProg::WindowGt { tmp_r, mask_p, .. } => {
                tmp_r.id < r_len && mask_p.id < p_len
            },
        }
        &&& self.epilogue.out_rd.id < rd_len && self.epilogue.inv_f.id < f_len
            && self.epilogue.res_f.id < f_len
        &&& match self.epilogue.st_tmp_h {
            Some(th) => th.id < h_len,
            None => true,
        }
        // Prologue symbolic register bindings
        &&& (!self.init_j1_after_m ==> sr[self.max_loop.j_r.id as int] == SymU32::Const(0))
        &&& sym_is_seq_len(self.env, sr[self.max_loop.end_r.id as int])
        &&& sr[self.max_loop.dot.width_r.id as int] == SymU32::Const(128)
        &&& sr[self.max_loop.dot.i_r.id as int] == SymU32::QueryI
        &&& srd[self.max_loop.dot.k_ptr_rd.id as int] == SymU64::KPtr
        &&& srd[self.max_loop.dot.q_row_rd.id as int] == SymU64::QRowPtr
        &&& match self.max_loop.dot.key_row_calc {
            KeyRowCalc::Mad { kv_head_r, seq_op } => {
                &&& kv_head_r.id < r_len && sym_is_kv_head(self.env, sr[kv_head_r.id as int])
                &&& match seq_op {
                    SeqOperand::Imm(v) => self.env.seq_const == Some(v),
                    SeqOperand::Reg(r) => r.id < r_len && sym_is_seq_len(self.env, sr[r.id as int]),
                }
            },
            KeyRowCalc::Add { .. } => false,
        }
        &&& sym_is_seq_len(self.env, sr[self.acc_loop.end_r.id as int])
        &&& sr[self.acc_loop.dot.width_r.id as int] == SymU32::Const(128)
        &&& sr[self.acc_loop.dot.i_r.id as int] == SymU32::QueryI
        &&& srd[self.acc_loop.dot.k_ptr_rd.id as int] == SymU64::KPtr
        &&& srd[self.acc_loop.dot.q_row_rd.id as int] == SymU64::QRowPtr
        &&& srd[self.acc_loop.v_ptr_rd.id as int] == SymU64::VPtr
        &&& srd[self.acc_loop.comp_rd.id as int] == SymU64::CompBytes2
        &&& srd[self.epilogue.out_rd.id as int] == SymU64::OutElemPtr
        &&& match self.acc_loop.dot.key_row_calc {
            KeyRowCalc::Mad { kv_head_r, seq_op } => {
                &&& kv_head_r.id < r_len && sym_is_kv_head(self.env, sr[kv_head_r.id as int])
                &&& !self.max_loop.clobbers_r(kv_head_r.id)
                &&& match seq_op {
                    SeqOperand::Imm(v) => self.env.seq_const == Some(v),
                    SeqOperand::Reg(r) => r.id < r_len && sym_is_seq_len(self.env, sr[r.id as int])
                        && !self.max_loop.clobbers_r(r.id),
                }
            },
            KeyRowCalc::Add { .. } => false,
        }
        // Preservation across max_loop and acc_loop
        &&& !self.max_loop.clobbers_r(self.acc_loop.end_r.id)
        &&& !self.max_loop.clobbers_r(self.acc_loop.dot.width_r.id)
        &&& !self.max_loop.clobbers_r(self.acc_loop.dot.i_r.id)
        &&& !self.max_loop.clobbers_rd(self.acc_loop.dot.k_ptr_rd.id)
        &&& !self.max_loop.clobbers_rd(self.acc_loop.dot.q_row_rd.id)
        &&& !self.max_loop.clobbers_rd(self.acc_loop.v_ptr_rd.id)
        &&& !self.max_loop.clobbers_rd(self.acc_loop.comp_rd.id)
        &&& !self.max_loop.clobbers_rd(self.epilogue.out_rd.id)
        &&& !self.acc_loop.clobbers_rd(
            self.epilogue.out_rd.id,
        )
        // Init & loop placement
        &&& lines[pe as int] == (FlatPtxLine::Inst {
            inst: KernelInst::MovF32 {
                dst_f: self.m_f,
                src_f32: F32Operand::Bits { bits: 0xc180_0000 },
            },
        })
        &&& (self.init_j1_after_m ==> lines[pe as int + 1] == (FlatPtxLine::Inst {
            inst: KernelInst::MovU32 {
                dst_r: self.max_loop.j_r,
                src_u32: U32Operand::Imm { val: 0 },
            },
        }))
        &&& self.max_loop.start_pc as nat == max_pc && self.max_loop.m_f == self.m_f
        &&& self.max_loop.valid_in(lines, mask_kind)
        &&& mid_pc + 3 <= lines.len()
        &&& self.num_f.id != self.m_f.id && self.mass_f.id != self.m_f.id && self.num_f.id
            != self.mass_f.id
        &&& if self.j2_before_nf {
            &&& lines[mid_pc as int] == (FlatPtxLine::Inst {
                inst: KernelInst::MovU32 {
                    dst_r: self.acc_loop.j_r,
                    src_u32: U32Operand::Imm { val: 0 },
                },
            })
            &&& lines[mid_pc as int + 1] == (FlatPtxLine::Inst {
                inst: KernelInst::MovF32 {
                    dst_f: self.num_f,
                    src_f32: F32Operand::Bits { bits: 0 },
                },
            })
            &&& lines[mid_pc as int + 2] == (FlatPtxLine::Inst {
                inst: KernelInst::MovF32 {
                    dst_f: self.mass_f,
                    src_f32: F32Operand::Bits { bits: 0 },
                },
            })
        } else {
            &&& lines[mid_pc as int] == (FlatPtxLine::Inst {
                inst: KernelInst::MovF32 {
                    dst_f: self.num_f,
                    src_f32: F32Operand::Bits { bits: 0 },
                },
            })
            &&& lines[mid_pc as int + 1] == (FlatPtxLine::Inst {
                inst: KernelInst::MovF32 {
                    dst_f: self.mass_f,
                    src_f32: F32Operand::Bits { bits: 0 },
                },
            })
            &&& lines[mid_pc as int + 2] == (FlatPtxLine::Inst {
                inst: KernelInst::MovU32 {
                    dst_r: self.acc_loop.j_r,
                    src_u32: U32Operand::Imm { val: 0 },
                },
            })
        }
        &&& self.acc_loop.start_pc as nat == acc_pc && self.acc_loop.m_f == self.m_f
            && self.acc_loop.num_f == self.num_f && self.acc_loop.mass_f == self.mass_f
        &&& self.acc_loop.valid_in(lines, mask_kind)
        &&& self.epilogue.start_pc as nat == ep_pc && self.epilogue.num_f == self.num_f
            && self.epilogue.mass_f == self.mass_f && self.epilogue.out_dtype == self.env.out_dtype
        &&& self.epilogue.valid_in(lines)
    }
}

/// Complete O(1) per-thread correctness proof for `TwoPassProg`.
pub(super) proof fn lemma_exec_two_pass(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    init: ThreadState,
    view: ThreadMemView,
    tp: &TwoPassProg,
    mask_kind: MaskKind,
    s_max: u32,
    abs_tol: CoreDy,
) -> (n_end: nat)
    requires
        spec_labels_unique(lines),
        view.valid(),
        tp.env.matches_view(view, ctx),
        mask_kind.well_formed(),
        0 < view.seq_len as int <= s_max as int <= 65536,
        real_dy(online_budget_dy(s_max, 0, view.out_dtype)) <= real_dy(abs_tol),
        spec_state_well_formed(init),
        init.pc == 0 && init.mem == view.mem,
        tp.valid_in(
            lines,
            mask_kind,
            init.r.len(),
            init.rd.len(),
            init.f.len(),
            init.h.len(),
            init.p.len(),
        ),
    ensures
        ({
            let (b, h, i, comp) = tp.env.layout.thread_coords_tuple(view, ctx);
            let q_row = (b * (view.heads as int) + h) * (view.seq_len as int) + i;
            let kv_head = b * (view.kv_heads as int) + h / (view.per_group as int);
            thread_run_ok(
                lines,
                ctx,
                init,
                view,
                mask_kind,
                abs_tol,
                q_row,
                kv_head,
                i,
                comp,
                n_end,
            )
        }),
{
    hide(spec_step);
    hide(spec_trace_state_after);
    hide(spec_collect_trace_events);
    hide(spec_trace_ends);
    hide(ideal_after);
    hide(next_prefix);
    hide(spec_state_well_formed);
    hide(online_acc_inv);
    hide(DotBlock::valid_in);
    hide(MaxLoopProg::valid_in);
    hide(AccLoopProg::valid_in);
    hide(EpilogueProg::valid_in);
    hide(ThreadMemView::valid);
    hide(PrologueEnv::matches_view);
    hide(view_samples);
    let (b, h, i, comp) = tp.env.layout.thread_coords_tuple(view, ctx);
    let g = h / (view.per_group as int);
    let q_row = (b * (view.heads as int) + h) * (view.seq_len as int) + i;
    let kv_head = b * (view.kv_heads as int) + g;
    let pe = tp.p_end as nat;
    let ev0 = Seq::<MemoryEvent>::empty();
    let v0 = empty_ideal();

    let s_p = lemma_exec_prologue(lines, ctx, init, view, tp.env, pe, tp.sym_r@, tp.sym_rd@);
    lemma_prologue_coords_and_key_calc(
        view,
        tp.env,
        ctx,
        s_p,
        tp.sym_r@,
        tp.sym_rd@,
        tp.max_loop.dot.key_row_calc,
    );
    lemma_prologue_coords_and_key_calc(
        view,
        tp.env,
        ctx,
        s_p,
        tp.sym_r@,
        tp.sym_rd@,
        tp.acc_loop.dot.key_row_calc,
    );
    assert(s_p.r[tp.max_loop.end_r.id as int] == Some(view.seq_len as int)
        && s_p.r[tp.acc_loop.end_r.id as int] == Some(view.seq_len as int)
        && s_p.r[tp.max_loop.dot.width_r.id as int] == Some(128)
        && s_p.r[tp.max_loop.dot.i_r.id as int] == Some(i)
        && s_p.r[tp.acc_loop.dot.width_r.id as int] == Some(128)
        && s_p.r[tp.acc_loop.dot.i_r.id as int] == Some(i) && (!tp.init_j1_after_m
        ==> s_p.r[tp.max_loop.j_r.id as int] == Some(0))
        && s_p.rd[tp.max_loop.dot.k_ptr_rd.id as int] == Some(view.k_base)
        && s_p.rd[tp.max_loop.dot.q_row_rd.id as int] == Some(view.q_base + 2 * (q_row * 128))
        && s_p.rd[tp.acc_loop.dot.k_ptr_rd.id as int] == Some(view.k_base)
        && s_p.rd[tp.acc_loop.dot.q_row_rd.id as int] == Some(view.q_base + 2 * (q_row * 128))
        && s_p.rd[tp.acc_loop.v_ptr_rd.id as int] == Some(view.v_base)
        && s_p.rd[tp.acc_loop.comp_rd.id as int] == Some(comp * 2)
        && s_p.rd[tp.epilogue.out_rd.id as int] == Some(
        view.out_base + (verikernel_model::effects::element::width(view.out_dtype) as int) * (q_row
            * 128 + comp),
    )) by {
        reveal(PrologueEnv::matches_view);
        assert(tp.sym_r@[tp.max_loop.end_r.id as int] != SymU32::Unknown);
        assert(tp.sym_r@[tp.acc_loop.end_r.id as int] != SymU32::Unknown);
        assert(tp.sym_r@[tp.max_loop.dot.width_r.id as int] != SymU32::Unknown);
        assert(tp.sym_r@[tp.max_loop.dot.i_r.id as int] != SymU32::Unknown);
        assert(tp.sym_r@[tp.acc_loop.dot.width_r.id as int] != SymU32::Unknown);
        assert(tp.sym_r@[tp.acc_loop.dot.i_r.id as int] != SymU32::Unknown);
        if !tp.init_j1_after_m {
            assert(tp.sym_r@[tp.max_loop.j_r.id as int] != SymU32::Unknown);
        }
        assert(tp.sym_rd@[tp.max_loop.dot.k_ptr_rd.id as int] != SymU64::Unknown);
        assert(tp.sym_rd@[tp.max_loop.dot.q_row_rd.id as int] != SymU64::Unknown);
        assert(tp.sym_rd@[tp.acc_loop.dot.k_ptr_rd.id as int] != SymU64::Unknown);
        assert(tp.sym_rd@[tp.acc_loop.dot.q_row_rd.id as int] != SymU64::Unknown);
        assert(tp.sym_rd@[tp.acc_loop.v_ptr_rd.id as int] != SymU64::Unknown);
        assert(tp.sym_rd@[tp.acc_loop.comp_rd.id as int] != SymU64::Unknown);
        assert(tp.sym_rd@[tp.epilogue.out_rd.id as int] != SymU64::Unknown);
    }
    assert(tp.max_loop.j_r.id != tp.max_loop.dot.width_r.id && tp.max_loop.j_r.id
        != tp.max_loop.dot.i_r.id && tp.max_loop.j_r.id != tp.max_loop.end_r.id
        && tp.acc_loop.j_r.id != tp.acc_loop.dot.width_r.id && tp.acc_loop.j_r.id
        != tp.acc_loop.dot.i_r.id && tp.acc_loop.j_r.id != tp.acc_loop.end_r.id
        && match tp.max_loop.dot.key_row_calc {
        KeyRowCalc::Mad { kv_head_r, seq_op } => kv_head_r.id != tp.max_loop.j_r.id
            && match seq_op {
            SeqOperand::Imm(_) => true,
            SeqOperand::Reg(sr) => sr.id != tp.max_loop.j_r.id,
        },
        KeyRowCalc::Add { .. } => false,
    } && match tp.acc_loop.dot.key_row_calc {
        KeyRowCalc::Mad { kv_head_r, seq_op } => kv_head_r.id != tp.acc_loop.j_r.id
            && match seq_op {
            SeqOperand::Imm(_) => true,
            SeqOperand::Reg(sr) => sr.id != tp.acc_loop.j_r.id,
        },
        KeyRowCalc::Add { .. } => false,
    }) by {
        reveal(MaxLoopProg::valid_in);
        reveal(AccLoopProg::valid_in);
    }

    assert(Storage::F32.finite(0xc180_0000) && Storage::F32.decode(0xc180_0000) == -16real) by {
        reveal(vstd::arithmetic::power::pow);
        assert(Storage::F32.finite(0xc180_0000) && Storage::F32.decode(0xc180_0000) == -16real)
            by (compute);
    }
    assert(Storage::F32.finite(0) && Storage::F32.decode(0) == 0real) by {
        lemma_zero(false);
    }
    lemma_step_mov_f32_bits(lines, ctx, init, pe, s_p, v0, ev0, tp.m_f, 0xc180_0000);
    let s_m0 = spec_with_pc(spec_set_f(s_p, tp.m_f.id, 0xc180_0000), pe + 1);
    let v_m0 = write_ideal_reg(v0, tp.m_f, None);
    let (k1, s_max_in) = if tp.init_j1_after_m {
        lemma_step_mov_u32(
            lines,
            ctx,
            init,
            pe + 1,
            s_m0,
            v_m0,
            ev0,
            tp.max_loop.j_r,
            U32Operand::Imm { val: 0 },
            0,
        );
        (pe + 2, spec_with_pc(spec_set_r(s_m0, tp.max_loop.j_r.id, 0), pe + 2))
    } else {
        (pe + 1, s_m0)
    };
    verimath_check::model_proofs::analysis::lemma_point(-16real);
    let (d_max, s_mid, v_mid, ev_mid, m_word, m_ideal) = lemma_exec_max_loop(
        lines,
        ctx,
        init,
        view,
        tp.max_loop,
        mask_kind,
        q_row,
        kv_head,
        i,
        0,
        view.seq_len as int,
        0xc180_0000,
        Cut::point(-16real),
        k1,
        s_max_in,
        v_m0,
        ev0,
    );
    let k_mid = k1 + d_max;
    let mid_pc = tp.max_loop.end_pc();
    let (s_acc_in, v_acc_in) = if tp.j2_before_nf {
        lemma_step_mov_u32(
            lines,
            ctx,
            init,
            k_mid,
            s_mid,
            v_mid,
            ev_mid,
            tp.acc_loop.j_r,
            U32Operand::Imm { val: 0 },
            0,
        );
        let sa1 = spec_with_pc(spec_set_r(s_mid, tp.acc_loop.j_r.id, 0), mid_pc + 1);
        lemma_step_mov_f32_bits(lines, ctx, init, k_mid + 1, sa1, v_mid, ev_mid, tp.num_f, 0);
        let sa2 = spec_with_pc(spec_set_f(sa1, tp.num_f.id, 0), mid_pc + 2);
        let va2 = write_ideal_reg(v_mid, tp.num_f, None);
        lemma_step_mov_f32_bits(lines, ctx, init, k_mid + 2, sa2, va2, ev_mid, tp.mass_f, 0);
        (
            spec_with_pc(spec_set_f(sa2, tp.mass_f.id, 0), mid_pc + 3),
            write_ideal_reg(va2, tp.mass_f, None),
        )
    } else {
        lemma_step_mov_f32_bits(lines, ctx, init, k_mid, s_mid, v_mid, ev_mid, tp.num_f, 0);
        let sa1 = spec_with_pc(spec_set_f(s_mid, tp.num_f.id, 0), mid_pc + 1);
        let va1 = write_ideal_reg(v_mid, tp.num_f, None);
        lemma_step_mov_f32_bits(lines, ctx, init, k_mid + 1, sa1, va1, ev_mid, tp.mass_f, 0);
        let sa2 = spec_with_pc(spec_set_f(sa1, tp.mass_f.id, 0), mid_pc + 2);
        let va2 = write_ideal_reg(va1, tp.mass_f, None);
        lemma_step_mov_u32(
            lines,
            ctx,
            init,
            k_mid + 2,
            sa2,
            va2,
            ev_mid,
            tp.acc_loop.j_r,
            U32Operand::Imm { val: 0 },
            0,
        );
        (spec_with_pc(spec_set_r(sa2, tp.acc_loop.j_r.id, 0), mid_pc + 3), va2)
    };
    let dots = view_dots(view, q_row, kv_head);
    let scores = view_scores(view, ctx.target_arch, q_row, kv_head);
    let active = view_active(view, mask_kind, i);
    let v_words = view_v_words(view, kv_head, comp);
    lemma_view_row_ready(view, ctx.target_arch, mask_kind, q_row, kv_head, i, comp);
    lemma_online_init(
        ctx.target_arch,
        view.seq_len as int,
        0,
        dots,
        scores,
        active,
        v_words,
        m_word,
    );
    assert(make_samples(dots, active, v_words) == view_samples(
        view,
        q_row,
        kv_head,
        mask_kind,
        i,
        comp,
    )) by {
        reveal(view_samples);
    }
    assert(verikernel_model::hardware::scalar::inner_product::scale::scaled(dots[i], scores[i]));
    assert(Storage::F32.decode(scores[i]) > -12real);
    assert(Storage::F32.decode(m_word) > -16real);

    let (d_acc, s_ep, v_ep, ev_ep, num_end, mass_end, mg_end) = lemma_exec_acc_loop(
        lines,
        ctx,
        init,
        view,
        tp.acc_loop,
        mask_kind,
        0,
        q_row,
        kv_head,
        i,
        comp,
        0,
        0,
        view.seq_len as int,
        m_word,
        m_ideal,
        0,
        0,
        false,
        k_mid + 3,
        s_acc_in,
        v_acc_in,
        ev_mid,
    );
    assert(mg_end);
    lemma_exec_epilogue(
        lines,
        ctx,
        init,
        view,
        tp.epilogue,
        mask_kind,
        s_max,
        0,
        abs_tol,
        q_row,
        kv_head,
        i,
        comp,
        0,
        m_word,
        m_ideal,
        num_end,
        mass_end,
        k_mid + 3 + d_acc,
        s_ep,
        v_ep,
        ev_ep,
    )
}

} // verus!
