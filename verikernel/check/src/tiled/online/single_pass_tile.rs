//! Single-tile O(1) execution proof for `SinglePassProg`, split cleanly into
//! Phase 1 (`lemma_single_pass_tile_max`: outer header, tile bound, `m_prev`,
//! max loop) and Phase 2 (`lemma_single_pass_tile_step`: rescale, acc loop,
//! outer latch), threaded through `OnlineStepCtx`, `OnlineRowCtx`, `AccState`,
//! and `OnlineTraceAt`.
use super::dot_match::*;
use super::err_online::*;
use super::loop_acc::*;
use super::loop_epilogue::*;
use super::loop_max::*;
use super::prologue_sym::*;
use super::single_pass_match::*;
use super::spec_types::*;
use super::steps::*;
use crate::tiled::ctx::*;
use verikernel_model::counted_loop::*;
use verikernel_model::effects::element;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::machine::*;
use verikernel_model::operational::*;
use verimath_model::analysis::Cut;
use verimath_model::opspec::Storage;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

pub(super) open spec fn tile_inv(
    oc: OnlineStepCtx,
    sp: &SinglePassProg,
    rc: OnlineRowCtx,
    acc: AccState,
    tr: OnlineTraceAt,
) -> bool {
    let bc = sp.bc as int;
    let seq_len = oc.view.seq_len as int;
    let k_done = if acc.t * bc <= seq_len {
        acc.t * bc
    } else {
        seq_len
    };
    let has_act = exists|j: int| 0 <= j < k_done && rc.mask_kind.active(rc.i_val, j);
    let xs = view_samples(oc.view, rc.q_row, rc.kv_head, rc.mask_kind, rc.i_val, rc.comp);
    let fk = xs.fold(0, k_done, acc.m_ideal);
    let out_w = element::width(oc.view.out_dtype) as int;
    let st = tr.st;
    let v = tr.iv;
    &&& 0 <= acc.t <= sp.t_max as int
    &&& (acc.t > 0 ==> (acc.t - 1) * bc < seq_len)
    &&& acc.mg == has_act
    &&& oc.trace_at(tr)
    &&& st.pc == sp.outer_pc() && st.mem == oc.view.mem
    &&& st.r.len() == oc.init.r.len() && st.rd.len() == oc.init.rd.len() && st.f.len()
        == oc.init.f.len() && st.h.len() == oc.init.h.len() && st.p.len() == oc.init.p.len()
    &&& v.words == Map::<int, Cut>::empty()
    &&& st.r[sp.tile_j_r.id as int] == Some(acc.t * bc)
    &&& st.r[sp.end_r.id as int] == Some(seq_len)
    &&& st.r[sp.max_loop.dot.width_r.id as int] == Some(128)
    &&& st.r[sp.max_loop.dot.i_r.id as int] == Some(rc.i_val)
    &&& st.r[sp.acc_loop.dot.width_r.id as int] == Some(128)
    &&& st.r[sp.acc_loop.dot.i_r.id as int] == Some(rc.i_val)
    &&& match sp.max_loop.dot.key_row_calc {
        KeyRowCalc::Mad { kv_head_r, seq_op } => st.r[kv_head_r.id as int] == Some(rc.kv_head)
            && seq_op.holds(st, seq_len),
        KeyRowCalc::Add { .. } => false,
    }
    &&& match sp.acc_loop.dot.key_row_calc {
        KeyRowCalc::Mad { kv_head_r, seq_op } => st.r[kv_head_r.id as int] == Some(rc.kv_head)
            && seq_op.holds(st, seq_len),
        KeyRowCalc::Add { .. } => false,
    }
    &&& st.rd[sp.max_loop.dot.k_ptr_rd.id as int] == Some(oc.view.k_base)
    &&& st.rd[sp.max_loop.dot.q_row_rd.id as int] == Some(oc.view.q_base + 2 * (rc.q_row * 128))
    &&& st.rd[sp.acc_loop.dot.k_ptr_rd.id as int] == Some(oc.view.k_base)
    &&& st.rd[sp.acc_loop.dot.q_row_rd.id as int] == Some(oc.view.q_base + 2 * (rc.q_row * 128))
    &&& st.rd[sp.acc_loop.v_ptr_rd.id as int] == Some(oc.view.v_base)
    &&& st.rd[sp.acc_loop.comp_rd.id as int] == Some(rc.comp * 2)
    &&& st.rd[sp.epilogue.out_rd.id as int] == Some(
        oc.view.out_base + out_w * (rc.q_row * 128 + rc.comp),
    )
    &&& Storage::F32.finite(acc.m_word) && -16real <= Storage::F32.decode(acc.m_word) <= 16real
    &&& (!has_act ==> Storage::F32.decode(acc.m_word) == -16real)
    &&& acc.m_ideal.wf()
    &&& st.f[sp.m_f.id as int] == Some(acc.m_word)
    &&& st.f[sp.num_f.id as int] == Some(acc.num)
    &&& st.f[sp.mass_f.id as int] == Some(acc.mass)
    &&& ideal_reg(st, v, sp.m_f) == Some(acc.m_ideal)
    &&& ideal_reg(st, v, sp.num_f) == Some(fk.numerator)
    &&& ideal_reg(st, v, sp.mass_f) == Some(fk.mass)
    &&& online_acc_inv(
        oc.ctx.target_arch,
        seq_len,
        sp.t_max,
        xs,
        acc.t,
        k_done,
        acc.m_word,
        acc.num,
        acc.mass,
        has_act,
    )
    &&& oc.view.all_reads_valid(tr.ev)
}

proof fn lemma_single_pass_tile_max(
    oc: OnlineStepCtx,
    sp: &SinglePassProg,
    rc: OnlineRowCtx,
    seq_mult: u64,
    acc: AccState,
    tr0: OnlineTraceAt,
) -> (out: (OnlineTraceAt, int, Cut))
    requires
        spec_labels_unique(oc.lines),
        oc.view.valid(),
        rc.in_bounds(oc.view),
        seq_mult > 0 && (oc.view.seq_len as int) % (seq_mult as int) == 0,
        sp.valid_in(
            oc.lines,
            rc.mask_kind,
            seq_mult,
            oc.init.r.len(),
            oc.init.rd.len(),
            oc.init.f.len(),
            oc.init.h.len(),
            oc.init.p.len(),
        ),
        acc.t * (sp.bc as int) < oc.view.seq_len as int,
        acc.t < sp.t_max as int,
        tile_inv(oc, sp, rc, acc, tr0),
    ensures
        ({
            let (tr6, m1, mi1) = out;
            let s6 = tr6.st;
            let v6 = tr6.iv;
            let lo = acc.t * (sp.bc as int);
            let seq_len = oc.view.seq_len as int;
            let hi = if lo + sp.bc as int <= seq_len {
                lo + sp.bc as int
            } else {
                seq_len
            };
            let xs = view_samples(oc.view, rc.q_row, rc.kv_head, rc.mask_kind, rc.i_val, rc.comp);
            let fl = xs.fold(0, lo, acc.m_ideal);
            let scores = view_scores(oc.view, oc.ctx.target_arch, rc.q_row, rc.kv_head);
            let out_w = element::width(oc.view.out_dtype) as int;
            &&& oc.trace_at(tr6)
            &&& s6.pc == sp.max_loop.end_pc() && s6.mem == oc.view.mem
            &&& s6.r.len() == oc.init.r.len() && s6.rd.len() == oc.init.rd.len() && s6.f.len()
                == oc.init.f.len() && s6.h.len() == oc.init.h.len() && s6.p.len() == oc.init.p.len()
            &&& v6.words == Map::<int, Cut>::empty()
            &&& s6.r[sp.tile_j_r.id as int] == Some(lo)
            &&& s6.r[sp.tile_end_r.id as int] == Some(hi)
            &&& s6.r[sp.end_r.id as int] == Some(seq_len)
            &&& s6.r[sp.max_loop.dot.width_r.id as int] == Some(128)
            &&& s6.r[sp.max_loop.dot.i_r.id as int] == Some(rc.i_val)
            &&& s6.r[sp.acc_loop.dot.width_r.id as int] == Some(128)
            &&& s6.r[sp.acc_loop.dot.i_r.id as int] == Some(rc.i_val)
            &&& match sp.max_loop.dot.key_row_calc {
                KeyRowCalc::Mad { kv_head_r, seq_op } => s6.r[kv_head_r.id as int] == Some(
                    rc.kv_head,
                ) && seq_op.holds(s6, seq_len),
                KeyRowCalc::Add { .. } => false,
            }
            &&& match sp.acc_loop.dot.key_row_calc {
                KeyRowCalc::Mad { kv_head_r, seq_op } => s6.r[kv_head_r.id as int] == Some(
                    rc.kv_head,
                ) && seq_op.holds(s6, seq_len),
                KeyRowCalc::Add { .. } => false,
            }
            &&& s6.rd[sp.max_loop.dot.k_ptr_rd.id as int] == Some(oc.view.k_base)
            &&& s6.rd[sp.max_loop.dot.q_row_rd.id as int] == Some(
                oc.view.q_base + 2 * (rc.q_row * 128),
            )
            &&& s6.rd[sp.acc_loop.dot.k_ptr_rd.id as int] == Some(oc.view.k_base)
            &&& s6.rd[sp.acc_loop.dot.q_row_rd.id as int] == Some(
                oc.view.q_base + 2 * (rc.q_row * 128),
            )
            &&& s6.rd[sp.acc_loop.v_ptr_rd.id as int] == Some(oc.view.v_base)
            &&& s6.rd[sp.acc_loop.comp_rd.id as int] == Some(rc.comp * 2)
            &&& s6.rd[sp.epilogue.out_rd.id as int] == Some(
                oc.view.out_base + out_w * (rc.q_row * 128 + rc.comp),
            )
            &&& s6.f[sp.m_prev_f.id as int] == Some(acc.m_word)
            &&& s6.f[sp.m_f.id as int] == Some(m1)
            &&& s6.f[sp.num_f.id as int] == Some(acc.num)
            &&& s6.f[sp.mass_f.id as int] == Some(acc.mass)
            &&& ideal_reg(s6, v6, sp.m_prev_f) == Some(acc.m_ideal)
            &&& ideal_reg(s6, v6, sp.m_f) == Some(mi1)
            &&& ideal_reg(s6, v6, sp.num_f) == Some(fl.numerator)
            &&& ideal_reg(s6, v6, sp.mass_f) == Some(fl.mass)
            &&& mi1.wf() && Storage::F32.finite(m1)
            &&& Storage::F32.decode(acc.m_word) <= Storage::F32.decode(m1) <= 16real
            &&& (forall|j: int|
                lo <= j < hi && rc.mask_kind.active(rc.i_val, j) ==> Storage::F32.decode(
                    #[trigger] scores[j],
                ) <= Storage::F32.decode(m1))
            &&& (Storage::F32.decode(m1) == Storage::F32.decode(acc.m_word) || exists|j: int|
                lo <= j < hi && rc.mask_kind.active(rc.i_val, j) && Storage::F32.decode(
                    #[trigger] scores[j],
                ) == Storage::F32.decode(m1))
            &&& oc.view.all_reads_valid(tr6.ev)
        }),
{
    let ec = oc.exec();
    let bc = sp.bc as int;
    let seq_len = oc.view.seq_len as int;
    let lo = acc.t * bc;
    let hi = if lo + bc <= seq_len {
        lo + bc
    } else {
        seq_len
    };
    let opc = sp.outer_pc();
    let spc = sp.save_pc();
    let latch_pc = sp.acc_loop.end_pc();
    let cl = CountedLoop {
        header: opc,
        latch: latch_pc,
        label: sp.l_outer_head,
        iv: sp.tile_j_r,
        limit: sp.end_r,
        cond_pred: sp.outer_p,
        step: sp.bc,
    };
    assert(opc + 3 <= spc && spc + 2 < sp.max_loop.end_pc() && sp.max_loop.end_pc() + 6 < latch_pc
        && latch_pc + 3 <= oc.lines.len() && 0 < seq_len <= 65536 && sp.max_loop.j_r.id
        != sp.max_loop.dot.width_r.id && sp.max_loop.j_r.id != sp.max_loop.dot.i_r.id
        && sp.max_loop.j_r.id != sp.tile_end_r.id) by {
        reveal(MaxLoopProg::valid_in);
        reveal(AccLoopProg::valid_in);
        reveal(DotBlock::valid_in);
        reveal(ThreadMemView::valid);
    }
    let tr1 = lemma_header_enter(ec, cl, tr0, lo, seq_len);
    let tr2 = lemma_step_add_u32_imm(ec, tr1, sp.tile_end_r, sp.tile_j_r, sp.bc, lo);
    let tr3 = if sp.has_min {
        let ml = if sp.min_comm {
            sp.end_r
        } else {
            sp.tile_end_r
        };
        let mr = if sp.min_comm {
            sp.tile_end_r
        } else {
            sp.end_r
        };
        let mlv = if sp.min_comm {
            seq_len
        } else {
            lo + bc
        };
        let mrv = if sp.min_comm {
            lo + bc
        } else {
            seq_len
        };
        lemma_step_min_u32(ec, tr2, sp.tile_end_r, ml, mr, mlv, mrv)
    } else {
        assert(lo + bc <= seq_len) by {
            lemma_mod_multiples_basic(acc.t, bc);
            assert(seq_len % bc == 0) by {
                lemma_fundamental_div_mod(seq_len, seq_mult as int);
                lemma_fundamental_div_mod(seq_mult as int, bc);
                assert(seq_len == ((seq_len / (seq_mult as int)) * ((seq_mult as int) / bc)) * bc)
                    by (nonlinear_arith)
                    requires
                        seq_len == (seq_mult as int) * (seq_len / (seq_mult as int)),
                        seq_mult as int == bc * ((seq_mult as int) / bc),
                ;
                lemma_mod_multiples_basic(
                    (seq_len / (seq_mult as int)) * ((seq_mult as int) / bc),
                    bc,
                );
            }
            lemma_fundamental_div_mod(seq_len, bc);
            assert(acc.t < seq_len / bc) by (nonlinear_arith)
                requires
                    lo == acc.t * bc,
                    lo < seq_len,
                    seq_len == bc * (seq_len / bc),
                    bc > 0,
            ;
            assert(lo + bc <= seq_len) by (nonlinear_arith)
                requires
                    lo == acc.t * bc,
                    acc.t + 1 <= seq_len / bc,
                    seq_len == bc * (seq_len / bc),
                    bc > 0,
            ;
        }
        tr2
    };
    let tr4 = lemma_step_mov_f32_reg(ec, tr3, sp.m_prev_f, sp.m_f, acc.m_word, acc.m_ideal);
    let tr5 = lemma_step_mov_u32(
        ec,
        tr4,
        sp.max_loop.j_r,
        U32Operand::Reg { reg: sp.tile_j_r },
        lo,
    );
    let (tr6, m1, mi1) = lemma_exec_max_loop(
        oc,
        sp.max_loop,
        rc,
        lo,
        hi,
        acc.m_word,
        acc.m_ideal,
        tr5,
    );
    assert(tr6.iv.regs.get(sp.m_prev_f.id) == tr4.iv.regs.get(sp.m_prev_f.id) && tr6.iv.regs.get(
        sp.num_f.id,
    ) == tr4.iv.regs.get(sp.num_f.id) && tr6.iv.regs.get(sp.mass_f.id) == tr4.iv.regs.get(
        sp.mass_f.id,
    ));
    (tr6, m1, mi1)
}

pub(super) proof fn lemma_single_pass_tile_step(
    oc: OnlineStepCtx,
    sp: &SinglePassProg,
    rc: OnlineRowCtx,
    seq_mult: u64,
    acc: AccState,
    tr0: OnlineTraceAt,
) -> (out: (OnlineTraceAt, AccState))
    requires
        spec_labels_unique(oc.lines),
        oc.view.valid(),
        rc.in_bounds(oc.view),
        seq_mult > 0 && (oc.view.seq_len as int) % (seq_mult as int) == 0,
        sp.valid_in(
            oc.lines,
            rc.mask_kind,
            seq_mult,
            oc.init.r.len(),
            oc.init.rd.len(),
            oc.init.f.len(),
            oc.init.h.len(),
            oc.init.p.len(),
        ),
        acc.t * (sp.bc as int) < oc.view.seq_len as int,
        acc.t < sp.t_max as int,
        tile_inv(oc, sp, rc, acc, tr0),
    ensures
        ({
            let (tr_end, acc1) = out;
            acc1.t == acc.t + 1 && tile_inv(oc, sp, rc, acc1, tr_end)
        }),
{
    let ec = oc.exec();
    let bc = sp.bc as int;
    let seq_len = oc.view.seq_len as int;
    let lo = acc.t * bc;
    let hi = if lo + bc <= seq_len {
        lo + bc
    } else {
        seq_len
    };
    let opc = sp.outer_pc();
    let latch_pc = sp.acc_loop.end_pc();
    let cl = CountedLoop {
        header: opc,
        latch: latch_pc,
        label: sp.l_outer_head,
        iv: sp.tile_j_r,
        limit: sp.end_r,
        cond_pred: sp.outer_p,
        step: sp.bc,
    };
    assert(opc + 3 <= sp.save_pc() && sp.save_pc() + 2 < sp.max_loop.end_pc()
        && sp.max_loop.end_pc() + 6 < latch_pc && latch_pc + 3 <= oc.lines.len() && 0 < seq_len
        <= 65536 && sp.acc_loop.j_r.id != sp.acc_loop.dot.width_r.id && sp.acc_loop.j_r.id
        != sp.acc_loop.dot.i_r.id && sp.acc_loop.j_r.id != sp.tile_end_r.id) by {
        reveal(MaxLoopProg::valid_in);
        reveal(AccLoopProg::valid_in);
        reveal(DotBlock::valid_in);
        reveal(ThreadMemView::valid);
    }
    let (tr6, m1, mi1) = lemma_single_pass_tile_max(oc, sp, rc, seq_mult, acc, tr0);
    let has_act0 = acc.mg;
    let (tr7, num_r, mass_r) = lemma_exec_rescale(
        oc,
        sp.rescale,
        rc,
        sp.t_max,
        lo,
        acc,
        m1,
        mi1,
        tr6,
    );
    let tr8 = lemma_step_mov_u32(
        ec,
        tr7,
        sp.acc_loop.j_r,
        U32Operand::Reg { reg: sp.tile_j_r },
        lo,
    );
    let mg_mid = has_act0 && Storage::F32.decode(acc.m_word) == Storage::F32.decode(m1);
    let acc_mid = AccState {
        t: acc.t + 1,
        m_word: m1,
        m_ideal: mi1,
        num: num_r,
        mass: mass_r,
        mg: mg_mid,
    };
    let (tr9, num1, mass1, mg1) = lemma_exec_acc_loop(
        oc,
        sp.acc_loop,
        rc,
        sp.t_max,
        lo,
        hi,
        acc_mid,
        tr8,
    );
    let tr10 = lemma_latch_back(ec, cl, tr9, lo, seq_len);

    let has_act1 = exists|j: int| 0 <= j < hi && rc.mask_kind.active(rc.i_val, j);
    lemma_view_row_ready(
        oc.view,
        oc.ctx.target_arch,
        rc.mask_kind,
        rc.q_row,
        rc.kv_head,
        rc.i_val,
        rc.comp,
    );
    let scores = view_scores(oc.view, oc.ctx.target_arch, rc.q_row, rc.kv_head);
    assert(mg1 == has_act1 && (!has_act1 ==> Storage::F32.decode(m1) == -16real)) by {
        if Storage::F32.decode(m1) == Storage::F32.decode(acc.m_word) {
            if has_act0 {
                assert(mg_mid && mg1 && has_act1);
            } else {
                assert(Storage::F32.decode(acc.m_word) == -16real);
                if has_act1 {
                    let jw = choose|j: int| 0 <= j < hi && rc.mask_kind.active(rc.i_val, j);
                    assert(lo <= jw < hi);
                    assert(verikernel_model::hardware::scalar::inner_product::scale::scaled(
                        view_dots(oc.view, rc.q_row, rc.kv_head)[jw],
                        scores[jw],
                    ));
                    assert(Storage::F32.decode(scores[jw]) > -12real);
                    assert(Storage::F32.decode(scores[jw]) <= Storage::F32.decode(m1));
                    assert(false);
                }
                assert(!mg1);
            }
        } else {
            let jw = choose|j: int|
                lo <= j < hi && rc.mask_kind.active(rc.i_val, j) && Storage::F32.decode(
                    #[trigger] scores[j],
                ) == Storage::F32.decode(m1);
            assert(0 <= jw < hi && rc.mask_kind.active(rc.i_val, jw));
            assert(has_act1 && mg1);
        }
    }
    let acc1 = AccState { t: acc.t + 1, m_word: m1, m_ideal: mi1, num: num1, mass: mass1, mg: mg1 };
    (tr10, acc1)
}

} // verus!
