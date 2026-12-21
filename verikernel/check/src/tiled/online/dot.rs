//! O(1) inductive execution proofs for `DotBlock` (128-wide BF16 inner product,
//! `1/sqrt(128)` scale, and `Full`/`Causal`/`SlidingWindow` mask predicate),
//! threaded through `OnlineStepCtx`, `OnlineRowCtx`, and opaque `online_trace_at`.
use super::dot_loop::*;
pub use super::dot_match::*;
use super::spec_types::*;
use super::steps::*;
use super::steps_mem::*;
use crate::model_proofs::hardware::scalar::*;
use crate::model_proofs::hardware_inner_product::inner_product as hw_ip_proof;
use crate::model_proofs::hardware_inner_product::scale as hw_scale_proof;
use crate::tiled::ctx::*;
use verikernel_model::counted_loop::*;
use verikernel_model::hardware::scalar::inner_product::scale;
use verikernel_model::hardware::scalar::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::launch::{CmpOp, TargetArch};
use verikernel_model::machine::*;
use verikernel_model::operational::*;
use verikernel_model::scalar::*;
use verimath_check::model_proofs::analysis::*;
use verimath_check::model_proofs::rounding::*;
use verimath_model::analysis::Cut;
use verimath_model::number::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::Storage;
use verimath_model::rounding::*;
use vstd::prelude::*;

verus! {

/// Canonical BF16 dot-product history and `1/sqrt(128)` scaled score proof.
pub(super) proof fn lemma_canonical_dot_score(
    view: ThreadMemView,
    arch: TargetArch,
    q_row: int,
    k_row: int,
)
    requires
        view.valid(),
        0 <= q_row < (view.batch_prod * view.heads * view.seq_len) as int,
        0 <= k_row < (view.batch_prod * view.kv_heads * view.seq_len) as int,
    ensures
        ({
            let xs = view.factors(q_row, k_row);
            let w = view.operands(q_row, k_row);
            let h = view.dot_history(arch, q_row, k_row);
            let y = view.score_word(arch, q_row, k_row);
            &&& w.bounded(xs, 0, 128)
            &&& w.history(arch, 0, 128, h)
            &&& h.len() == 129
            &&& mul_rn_f32(arch, h.last(), 0x3db5_04f3) == ScalarResult::Finite(set![y])
            &&& scale::scaled(view.dot_real(q_row, k_row), y)
            &&& abs(view.dot_real(q_row, k_row)) <= 128real
        }),
{
    reveal(ThreadMemView::valid);
    let xs = view.factors(q_row, k_row);
    let w = view.operands(q_row, k_row);
    assert(w.bounded(xs, 0, 128)) by {
        assert forall|d: int| 0 <= d < 128 implies #[trigger] w.paired(xs, d) by {
            assert(0 <= q_row * 128 + d < view.q_elems() as int) by (nonlinear_arith)
                requires
                    0 <= q_row < (view.batch_prod * view.heads * view.seq_len) as int,
                    0 <= d < 128,
                    view.q_elems() == view.batch_prod * view.heads * view.seq_len * 128,
            ;
            assert(0 <= k_row * 128 + d < view.kv_elems() as int) by (nonlinear_arith)
                requires
                    0 <= k_row < (view.batch_prod * view.kv_heads * view.seq_len) as int,
                    0 <= d < 128,
                    view.kv_elems() == view.batch_prod * view.kv_heads * view.seq_len * 128,
            ;
            lemma_widen_value((view.q_bits)(q_row * 128 + d));
            lemma_widen_value((view.k_bits)(k_row * 128 + d));
        }
    }
    let h0 = hw_ip_proof::lemma_exists(arch, w, xs, 0, 128);
    assert(w.history(arch, 0, 128, h0));
    let h = view.dot_history(arch, q_row, k_row);
    assert(w.history(arch, 0, 128, h));
    let y0 = hw_scale_proof::lemma_scale(arch, w, xs, 0, h);
    let y = view.score_word(arch, q_row, k_row);
    assert(y == y0);
    hw_ip_proof::lemma_prefix(arch, w, xs, 0, 128, h);
}

proof fn lemma_step_mask_prog(
    ec: OnlineExecCtx,
    mask: MaskProg,
    mask_kind: MaskKind,
    i_r: Reg32,
    j_r: Reg32,
    i_val: int,
    j_val: int,
    tr0: OnlineTraceAt,
) -> (tr_end: OnlineTraceAt)
    requires
        mask.matches_mask_kind(mask_kind),
        mask.lines_match(ec.lines, tr0.st.pc, i_r, j_r),
        tr0.st.pc + mask.len() <= ec.lines.len(),
        ec.trace_at(tr0),
        0 <= i_val < 65536 && 0 <= j_val < 65536,
        i_r.id < tr0.st.r.len() && j_r.id < tr0.st.r.len(),
        tr0.st.r[i_r.id as int] == Some(i_val),
        tr0.st.r[j_r.id as int] == Some(j_val),
        match mask {
            MaskProg::Full => true,
            MaskProg::CausalGt { mask_p } | MaskProg::CausalLt { mask_p } => mask_p.id
                < tr0.st.p.len(),
            MaskProg::WindowGe { tmp_r, mask_p, .. } | MaskProg::WindowGt { tmp_r, mask_p, .. } => {
                tmp_r.id < tr0.st.r.len() && mask_p.id < tr0.st.p.len()
            },
        },
    ensures
        ({
            let pre = tr0.st;
            let post = tr_end.st;
            &&& ec.trace_at(tr_end)
            &&& tr_end.iv == tr0.iv && tr_end.ev == tr0.ev
            &&& post.pc == pre.pc + mask.len()
            &&& post.rd == pre.rd && post.f == pre.f && post.h == pre.h && post.mem == pre.mem
            &&& post.r.len() == pre.r.len() && post.p.len() == pre.p.len()
            &&& (forall|id: int|
                0 <= id < pre.r.len() && !mask.clobbers_r(id as u32) ==> post.r[id] == pre.r[id])
            &&& (forall|id: int|
                0 <= id < pre.p.len() && !mask.clobbers_p(id as u32) ==> post.p[id] == pre.p[id])
            &&& match mask.mask_pred() {
                Some(mp) => post.p[mp.id as int] == Some(!mask_kind.active(i_val, j_val)),
                None => mask_kind.active(i_val, j_val),
            }
        }),
{
    match mask {
        MaskProg::Full => tr0,
        MaskProg::CausalGt { mask_p } => {
            lemma_step_setp_u32(
                ec,
                tr0,
                mask_p,
                CmpOp::Gt,
                j_r,
                U32Operand::Reg { reg: i_r },
                j_val,
                i_val,
            )
        },
        MaskProg::CausalLt { mask_p } => {
            lemma_step_setp_u32(
                ec,
                tr0,
                mask_p,
                CmpOp::Lt,
                i_r,
                U32Operand::Reg { reg: j_r },
                i_val,
                j_val,
            )
        },
        MaskProg::WindowGe { tmp_r, mask_p, window } => {
            let tr1 = lemma_step_sub_u32_reg(ec, tr0, tmp_r, i_r, j_r, i_val, j_val);
            let diff = if i_val >= j_val {
                i_val - j_val
            } else {
                i_val - j_val + 4294967296
            };
            let tr2 = lemma_step_setp_u32(
                ec,
                tr1,
                mask_p,
                CmpOp::Ge,
                tmp_r,
                U32Operand::Imm { val: window },
                diff,
                window as int,
            );
            assert((diff >= window as int) == !mask_kind.active(i_val, j_val));
            tr2
        },
        MaskProg::WindowGt { tmp_r, mask_p, window } => {
            let tr1 = lemma_step_sub_u32_reg(ec, tr0, tmp_r, i_r, j_r, i_val, j_val);
            let diff = if i_val >= j_val {
                i_val - j_val
            } else {
                i_val - j_val + 4294967296
            };
            let tr2 = lemma_step_setp_u32(
                ec,
                tr1,
                mask_p,
                CmpOp::Gt,
                tmp_r,
                U32Operand::Imm { val: (window - 1) as u32 },
                diff,
                (window - 1) as int,
            );
            assert((diff > (window - 1) as int) == !mask_kind.active(i_val, j_val));
            tr2
        },
    }
}

proof fn lemma_dot_block_setup(
    oc: OnlineStepCtx,
    db: DotBlock,
    mask_kind: MaskKind,
    kv_head: int,
    j_val: int,
    tr0: OnlineTraceAt,
) -> (tr5: OnlineTraceAt)
    requires
        spec_labels_unique(oc.lines),
        db.valid_in(oc.lines, mask_kind),
        oc.view.valid(),
        0 <= kv_head < (oc.view.batch_prod * oc.view.kv_heads) as int,
        0 <= j_val < oc.view.seq_len as int,
        oc.trace_at(tr0),
        tr0.st.pc == db.start_pc as nat,
        tr0.st.mem == oc.view.mem,
        tr0.iv.words == Map::<int, Cut>::empty(),
        db.row_r.id < tr0.st.r.len() && db.d_r.id < tr0.st.r.len() && db.j_r.id < tr0.st.r.len(),
        db.k_ptr_rd.id < tr0.st.rd.len() && db.k_bytes_rd.id < tr0.st.rd.len() && db.k_row_rd.id
            < tr0.st.rd.len(),
        db.dot_f.id < tr0.st.f.len(),
        match db.key_row_calc {
            KeyRowCalc::Mad { kv_head_r, seq_op } => kv_head_r.id < tr0.st.r.len()
                && tr0.st.r[kv_head_r.id as int] == Some(kv_head) && seq_op.holds(
                tr0.st,
                oc.view.seq_len as int,
            ),
            KeyRowCalc::Add { kv_base_r } => kv_base_r.id < tr0.st.r.len()
                && tr0.st.r[kv_base_r.id as int] == Some(kv_head * (oc.view.seq_len as int)),
        },
        tr0.st.r[db.j_r.id as int] == Some(j_val),
        tr0.st.rd[db.k_ptr_rd.id as int] == Some(oc.view.k_base),
    ensures
        ({
            let pre = tr0.st;
            let v0 = tr0.iv;
            let s5 = tr5.st;
            let v5 = tr5.iv;
            let k_row = kv_head * (oc.view.seq_len as int) + j_val;
            &&& 0 <= k_row < (oc.view.batch_prod * oc.view.kv_heads * oc.view.seq_len) as int
            &&& tr5.k == tr0.k + 5 && tr5.ev == tr0.ev
            &&& oc.trace_at(tr5)
            &&& s5.pc == db.start_pc as nat + 5
            &&& s5.mem == oc.view.mem && s5.h == pre.h && s5.p == pre.p
            &&& v5.words == Map::<int, Cut>::empty()
            &&& s5.r.len() == pre.r.len() && s5.rd.len() == pre.rd.len() && s5.f.len()
                == pre.f.len()
            &&& s5.r[db.row_r.id as int] == Some(k_row)
            &&& s5.r[db.d_r.id as int] == Some(0)
            &&& s5.rd[db.k_row_rd.id as int] == Some(oc.view.k_base + 2 * (k_row * 128))
            &&& s5.f[db.dot_f.id as int] == Some(0)
            &&& ideal_reg(s5, v5, db.dot_f) == Some(Cut::point(0real))
            &&& (forall|id: int|
                0 <= id < pre.r.len() && id != db.row_r.id as int && id != db.d_r.id as int
                    ==> s5.r[id] == pre.r[id])
            &&& (forall|id: int|
                0 <= id < pre.rd.len() && !db.clobbers_rd(id as u32) ==> s5.rd[id] == pre.rd[id])
            &&& (forall|id: int|
                0 <= id < pre.f.len() && !db.clobbers_f(id as u32) ==> s5.f[id] == pre.f[id])
            &&& (forall|id: u32|
                !db.clobbers_f(id) ==> #[trigger] v5.regs.get(id) == v0.regs.get(id))
        }),
{
    reveal(DotBlock::valid_in);
    reveal(ThreadMemView::valid);
    let view = oc.view;
    let ec = oc.exec();
    let pc = db.start_pc as nat;
    let k_row = kv_head * (view.seq_len as int) + j_val;
    assert(0 <= k_row < (view.batch_prod * view.kv_heads * view.seq_len) as int && k_row
        < 16_777_216) by (nonlinear_arith)
        requires
            0 <= kv_head < (view.batch_prod * view.kv_heads) as int,
            0 <= j_val < view.seq_len as int,
            view.heads == view.kv_heads * view.per_group,
            view.per_group > 0,
            view.batch_prod * view.heads * view.seq_len <= 16_777_216,
            k_row == kv_head * (view.seq_len as int) + j_val,
    ;
    let tr1 = match db.key_row_calc {
        KeyRowCalc::Mad { kv_head_r, seq_op } => {
            lemma_step_mad_lo_u32(
                ec,
                tr0,
                db.row_r,
                kv_head_r,
                seq_op.to_u32_op(),
                db.j_r,
                kv_head,
                view.seq_len as int,
                j_val,
            )
        },
        KeyRowCalc::Add { kv_base_r } => {
            lemma_trace_at_wf(ec, tr0);
            let post0 = spec_with_pc(spec_set_r(tr0.st, db.row_r.id, k_row), pc + 1);
            assert(spec_step(ec.lines, ec.ctx, tr0.st) == StepOutcome::Next(post0)) by {
                reveal(spec_step);
                assert(spec_wrap32(k_row) == k_row);
            }
            lemma_silent_step(ec, tr0, post0)
        },
    };
    let tr2 = lemma_step_mul_wide(ec, tr1, db.k_bytes_rd, db.row_r, 256, k_row);
    let kl = if db.k_add_comm {
        db.k_bytes_rd
    } else {
        db.k_ptr_rd
    };
    let kr = if db.k_add_comm {
        db.k_ptr_rd
    } else {
        db.k_bytes_rd
    };
    let klv = if db.k_add_comm {
        k_row * 256
    } else {
        view.k_base
    };
    let krv = if db.k_add_comm {
        view.k_base
    } else {
        k_row * 256
    };
    assert(view.k_base + k_row * 256 == view.k_base + 2 * (k_row * 128) && view.k_base + k_row * 256
        < 18446744073709551616) by (nonlinear_arith)
        requires
            0 <= k_row < (view.batch_prod * view.kv_heads * view.seq_len) as int,
            view.kv_elems() == view.batch_prod * view.kv_heads * view.seq_len * 128,
            view.k_base + 2 * (view.kv_elems() as int) <= 18446744073709551616,
    ;
    let tr3 = lemma_step_add_u64(ec, tr2, db.k_row_rd, kl, kr, klv, krv);
    let tr4 = lemma_step_mov_u32(ec, tr3, db.d_r, U32Operand::Imm { val: 0 }, 0);
    assert(Storage::F32.finite(0) && Storage::F32.decode(0) == 0real) by {
        lemma_zero(false);
    }
    lemma_step_mov_f32_bits(ec, tr4, db.dot_f, 0)
}

proof fn lemma_dot_block_scale(
    oc: OnlineStepCtx,
    db: DotBlock,
    mask_kind: MaskKind,
    q_row: int,
    k_row: int,
    tr7: OnlineTraceAt,
) -> (tr8: OnlineTraceAt)
    requires
        spec_labels_unique(oc.lines),
        db.valid_in(oc.lines, mask_kind),
        oc.view.valid(),
        0 <= q_row < (oc.view.batch_prod * oc.view.heads * oc.view.seq_len) as int,
        0 <= k_row < (oc.view.batch_prod * oc.view.kv_heads * oc.view.seq_len) as int,
        oc.trace_at(tr7),
        tr7.st.pc == db.start_pc as nat + 17,
        db.dot_f.id < tr7.st.f.len() && db.score_f.id < tr7.st.f.len(),
        tr7.st.f[db.dot_f.id as int] == Some(
            oc.view.dot_history(oc.ctx.target_arch, q_row, k_row)[128],
        ),
        ideal_reg(tr7.st, tr7.iv, db.dot_f) == Some(Cut::point(oc.view.dot_real(q_row, k_row))),
    ensures
        ({
            let s7 = tr7.st;
            let v6 = tr7.iv;
            let s8 = tr8.st;
            let v8 = tr8.iv;
            let y = oc.view.score_word(oc.ctx.target_arch, q_row, k_row);
            &&& tr8.k == tr7.k + 1 && tr8.ev == tr7.ev
            &&& oc.trace_at(tr8)
            &&& s8.pc == db.start_pc as nat + 18
            &&& s8.r == s7.r && s8.rd == s7.rd && s8.h == s7.h && s8.p == s7.p && s8.mem == s7.mem
            &&& s8.f.len() == s7.f.len() && v8.words == v6.words
            &&& s8.f[db.score_f.id as int] == Some(y)
            &&& ideal_reg(s8, v8, db.score_f) == Some(scale::ideal(oc.view.dot_real(q_row, k_row)))
            &&& scale::scaled(oc.view.dot_real(q_row, k_row), y)
            &&& (forall|id: int|
                0 <= id < s7.f.len() && id != db.score_f.id as int ==> s8.f[id] == s7.f[id])
            &&& (forall|id: u32|
                id != db.score_f.id ==> #[trigger] v8.regs.get(id) == v6.regs.get(id))
        }),
{
    reveal(DotBlock::valid_in);
    let view = oc.view;
    let pc = db.start_pc as nat;
    let arch = oc.ctx.target_arch;
    let s7 = tr7.st;
    let v6 = tr7.iv;
    lemma_canonical_dot_score(view, arch, q_row, k_row);
    let h = view.dot_history(arch, q_row, k_row);
    let y = view.score_word(arch, q_row, k_row);
    let mul_inst = oc.lines[pc as int + 17]->Inst_inst;
    let mul_res = mul_rn_f32(arch, h[128], 0x3db5_04f3);
    assert(h.last() == h[128]);
    assert(mul_res.allows(y));
    assert(spec_scalar_result(mul_inst, arch, s7) == Ok(mul_res)) by {
        reveal(spec_scalar_result);
    }
    let sc_cut = scale::ideal(view.dot_real(q_row, k_row));
    assert(ideal_transfer(mul_inst, s7, v6) == Some(write_ideal_reg(v6, db.score_f, Some(sc_cut))))
        by {
        assert(Storage::F32.finite(0x3db5_04f3)) by {
            reveal(vstd::arithmetic::power::pow);
            assert(Storage::F32.finite(0x3db5_04f3)) by (compute);
        }
        assert(Constant::InvSqrt { n: 128 }.exact() == Cut::point(128real).sqrt().reciprocal());
    }
    let tr8 = lemma_step_scalar_arith(oc.exec(), tr7, mul_inst, db.score_f, mul_res, sc_cut);
    let w8 = spec_scalar_word(mul_inst, oc.ctx, s7)->Ok_0;
    assert(w8 == y);
    tr8
}

/// Complete O(1) execution lemma for `DotBlock`: executes key-row address,
/// 128-wide BF16 inner product, `1/sqrt(128)` scale, and mask predicate.
pub(super) proof fn lemma_exec_dot_block(
    oc: OnlineStepCtx,
    db: DotBlock,
    rc: OnlineRowCtx,
    j_val: int,
    tr0: OnlineTraceAt,
) -> (tr_end: OnlineTraceAt)
    requires
        spec_labels_unique(oc.lines),
        db.valid_in(oc.lines, rc.mask_kind),
        oc.view.valid(),
        0 <= rc.q_row < (oc.view.batch_prod * oc.view.heads * oc.view.seq_len) as int,
        0 <= rc.kv_head < (oc.view.batch_prod * oc.view.kv_heads) as int,
        0 <= rc.i_val < oc.view.seq_len as int,
        0 <= j_val < oc.view.seq_len as int,
        oc.trace_at(tr0),
        tr0.st.pc == db.start_pc as nat,
        tr0.st.mem == oc.view.mem,
        tr0.iv.words == Map::<int, Cut>::empty(),
        db.row_r.id < tr0.st.r.len() && db.d_r.id < tr0.st.r.len() && db.width_r.id < tr0.st.r.len()
            && db.i_r.id < tr0.st.r.len() && db.j_r.id < tr0.st.r.len(),
        db.k_ptr_rd.id < tr0.st.rd.len() && db.q_row_rd.id < tr0.st.rd.len() && db.k_bytes_rd.id
            < tr0.st.rd.len() && db.k_row_rd.id < tr0.st.rd.len() && db.off_rd.id < tr0.st.rd.len()
            && db.q_addr_rd.id < tr0.st.rd.len() && db.k_addr_rd.id < tr0.st.rd.len(),
        db.dot_f.id < tr0.st.f.len() && db.q_f.id < tr0.st.f.len() && db.k_f.id < tr0.st.f.len()
            && db.score_f.id < tr0.st.f.len(),
        db.q_tmp_h.id < tr0.st.h.len() && db.k_tmp_h.id < tr0.st.h.len(),
        db.loop_p.id < tr0.st.p.len(),
        match db.mask {
            MaskProg::Full => true,
            MaskProg::CausalGt { mask_p } | MaskProg::CausalLt { mask_p } => mask_p.id
                < tr0.st.p.len(),
            MaskProg::WindowGe { tmp_r, mask_p, .. } | MaskProg::WindowGt { tmp_r, mask_p, .. } => {
                tmp_r.id < tr0.st.r.len() && mask_p.id < tr0.st.p.len()
            },
        },
        match db.key_row_calc {
            KeyRowCalc::Mad { kv_head_r, seq_op } => kv_head_r.id < tr0.st.r.len()
                && tr0.st.r[kv_head_r.id as int] == Some(rc.kv_head) && seq_op.holds(
                tr0.st,
                oc.view.seq_len as int,
            ),
            KeyRowCalc::Add { kv_base_r } => kv_base_r.id < tr0.st.r.len()
                && tr0.st.r[kv_base_r.id as int] == Some(rc.kv_head * (oc.view.seq_len as int)),
        },
        tr0.st.r[db.width_r.id as int] == Some(128),
        tr0.st.r[db.i_r.id as int] == Some(rc.i_val),
        tr0.st.r[db.j_r.id as int] == Some(j_val),
        tr0.st.rd[db.k_ptr_rd.id as int] == Some(oc.view.k_base),
        tr0.st.rd[db.q_row_rd.id as int] == Some(oc.view.q_base + 2 * (rc.q_row * 128)),
        oc.view.all_reads_valid(tr0.ev),
    ensures
        ({
            let pre = tr0.st;
            let v0 = tr0.iv;
            let end = tr_end.st;
            let vend = tr_end.iv;
            let evend = tr_end.ev;
            let k_row = rc.kv_head * (oc.view.seq_len as int) + j_val;
            let y = oc.view.score_word(oc.ctx.target_arch, rc.q_row, k_row);
            &&& oc.trace_at(tr_end)
            &&& end.pc == db.end_pc()
            &&& end.mem == oc.view.mem && end.h.len() == pre.h.len()
            &&& vend.words == Map::<int, Cut>::empty()
            &&& end.r.len() == pre.r.len() && end.rd.len() == pre.rd.len() && end.f.len()
                == pre.f.len() && end.p.len() == pre.p.len()
            &&& end.r[db.row_r.id as int] == Some(k_row)
            &&& end.f[db.score_f.id as int] == Some(y)
            &&& ideal_reg(end, vend, db.score_f) == Some(
                scale::ideal(oc.view.dot_real(rc.q_row, k_row)),
            )
            &&& scale::scaled(oc.view.dot_real(rc.q_row, k_row), y)
            &&& match db.mask.mask_pred() {
                Some(mp) => end.p[mp.id as int] == Some(!rc.mask_kind.active(rc.i_val, j_val)),
                None => rc.mask_kind.active(rc.i_val, j_val),
            }
            &&& (forall|id: int|
                0 <= id < pre.r.len() && !db.clobbers_r(id as u32) ==> end.r[id] == pre.r[id])
            &&& (forall|id: int|
                0 <= id < pre.rd.len() && !db.clobbers_rd(id as u32) ==> end.rd[id] == pre.rd[id])
            &&& (forall|id: int|
                0 <= id < pre.f.len() && !db.clobbers_f(id as u32) ==> end.f[id] == pre.f[id])
            &&& (forall|id: int|
                0 <= id < pre.p.len() && !db.clobbers_p(id as u32) ==> end.p[id] == pre.p[id])
            &&& (forall|id: u32|
                !db.clobbers_f(id) ==> #[trigger] vend.regs.get(id) == v0.regs.get(id))
            &&& oc.view.all_reads_valid(evend)
        }),
{
    let pc = db.start_pc as nat;
    let k_row = rc.kv_head * (oc.view.seq_len as int) + j_val;
    let tr5 = lemma_dot_block_setup(oc, db, rc.mask_kind, rc.kv_head, j_val, tr0);
    assert(db.d_r.id != db.width_r.id && db.row_r.id != db.width_r.id && db.row_r.id != db.i_r.id
        && db.row_r.id != db.j_r.id && db.d_r.id != db.i_r.id && db.d_r.id != db.j_r.id && db.d_r.id
        != db.row_r.id && !db.mask.clobbers_r(db.row_r.id) && !db.clobbers_rd(db.q_row_rd.id)
        && db.mask.matches_mask_kind(rc.mask_kind) && db.mask.lines_match(
        oc.lines,
        pc + 18,
        db.i_r,
        db.j_r,
    ) && pc + 18 + db.mask.len() <= oc.lines.len()) by {
        reveal(DotBlock::valid_in);
    }
    let tr6 = lemma_dot_inner_loop(oc, db, rc.mask_kind, rc.q_row, k_row, 128, tr5);
    let cl = CountedLoop {
        header: pc + 5,
        latch: pc + 14,
        label: db.l_head,
        iv: db.d_r,
        limit: db.width_r,
        cond_pred: db.loop_p,
        step: 1,
    };
    assert(verikernel_model::counted_loop::loop_layout(oc.lines, cl) && oc.lines[pc as int + 16]
        == (FlatPtxLine::Label { id: db.l_exit }) && db.l_exit == (db.l_head + 1) as u32) by {
        reveal(DotBlock::valid_in);
    }
    let tr7 = lemma_header_exit(oc.exec(), cl, tr6, 128, 128);
    let tr8 = lemma_dot_block_scale(oc, db, rc.mask_kind, rc.q_row, k_row, tr7);
    assert(0 <= rc.i_val < 65536 && 0 <= j_val < 65536) by {
        reveal(ThreadMemView::valid);
    }
    lemma_step_mask_prog(oc.exec(), db.mask, rc.mask_kind, db.i_r, db.j_r, rc.i_val, j_val, tr8)
}

} // verus!
