//! O(1) inductive execution proofs for `DotBlock` (128-wide BF16 inner product,
//! `1/sqrt(128)` scale, and `Full`/`Causal`/`SlidingWindow` mask predicate).
pub use super::dot_match::*;
use super::spec_types::*;
use super::steps::*;
use super::steps_mem::*;
use crate::model_proofs::hardware::scalar::*;
use crate::model_proofs::hardware_inner_product::inner_product as hw_ip_proof;
use crate::model_proofs::hardware_inner_product::scale as hw_scale_proof;
use verikernel_model::counted_loop::*;
use verikernel_model::hardware::scalar::inner_product::{self as hw_ip, scale};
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
use vstd::arithmetic::mul::*;
use vstd::prelude::*;

use super::dot_loop::*;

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
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    init: ThreadState,
    mask: MaskProg,
    mask_kind: MaskKind,
    i_r: Reg32,
    j_r: Reg32,
    i_val: int,
    j_val: int,
    k0: nat,
    pre: ThreadState,
    v0: IdealValues,
    ev0: Seq<MemoryEvent>,
) -> (out: (nat, ThreadState))
    requires
        mask.matches_mask_kind(mask_kind),
        mask.lines_match(lines, pre.pc, i_r, j_r),
        pre.pc + mask.len() <= lines.len(),
        spec_state_well_formed(pre),
        0 <= i_val < 65536 && 0 <= j_val < 65536,
        i_r.id < pre.r.len() && j_r.id < pre.r.len(),
        pre.r[i_r.id as int] == Some(i_val),
        pre.r[j_r.id as int] == Some(j_val),
        match mask {
            MaskProg::Full => true,
            MaskProg::CausalGt { mask_p } | MaskProg::CausalLt { mask_p } => mask_p.id
                < pre.p.len(),
            MaskProg::WindowGe { tmp_r, mask_p, .. } | MaskProg::WindowGt { tmp_r, mask_p, .. } => {
                tmp_r.id < pre.r.len() && mask_p.id < pre.p.len()
            },
        },
        next_prefix(lines, ctx, init, k0, pre),
        spec_trace_state_after(lines, ctx, init, k0) == pre,
        ideal_after(lines, ctx, init, k0) == Some(v0),
        spec_collect_trace_events(lines, ctx, init, k0) == ev0,
    ensures
        ({
            let (dk, post) = out;
            &&& next_prefix(lines, ctx, init, k0 + dk, post)
            &&& spec_trace_state_after(lines, ctx, init, k0 + dk) == post
            &&& ideal_after(lines, ctx, init, k0 + dk) == Some(v0)
            &&& spec_collect_trace_events(lines, ctx, init, k0 + dk) == ev0
            &&& spec_state_well_formed(post)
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
    hide(spec_step);
    hide(spec_trace_state_after);
    hide(spec_collect_trace_events);
    hide(ideal_after);
    hide(next_prefix);
    match mask {
        MaskProg::Full => (0, pre),
        MaskProg::CausalGt { mask_p } => {
            lemma_step_setp_u32(
                lines,
                ctx,
                init,
                k0,
                pre,
                v0,
                ev0,
                mask_p,
                CmpOp::Gt,
                j_r,
                U32Operand::Reg { reg: i_r },
                j_val,
                i_val,
            );
            (1, spec_with_pc(spec_set_p(pre, mask_p.id, j_val > i_val), pre.pc + 1))
        },
        MaskProg::CausalLt { mask_p } => {
            lemma_step_setp_u32(
                lines,
                ctx,
                init,
                k0,
                pre,
                v0,
                ev0,
                mask_p,
                CmpOp::Lt,
                i_r,
                U32Operand::Reg { reg: j_r },
                i_val,
                j_val,
            );
            (1, spec_with_pc(spec_set_p(pre, mask_p.id, i_val < j_val), pre.pc + 1))
        },
        MaskProg::WindowGe { tmp_r, mask_p, window } => {
            lemma_step_sub_u32_reg(
                lines,
                ctx,
                init,
                k0,
                pre,
                v0,
                ev0,
                tmp_r,
                i_r,
                j_r,
                i_val,
                j_val,
            );
            let diff = if i_val >= j_val {
                i_val - j_val
            } else {
                i_val - j_val + 4294967296
            };
            let s1 = spec_with_pc(spec_set_r(pre, tmp_r.id, diff), pre.pc + 1);
            lemma_step_setp_u32(
                lines,
                ctx,
                init,
                k0 + 1,
                s1,
                v0,
                ev0,
                mask_p,
                CmpOp::Ge,
                tmp_r,
                U32Operand::Imm { val: window },
                diff,
                window as int,
            );
            let b = diff >= window as int;
            assert(b == !mask_kind.active(i_val, j_val));
            (2, spec_with_pc(spec_set_p(s1, mask_p.id, b), pre.pc + 2))
        },
        MaskProg::WindowGt { tmp_r, mask_p, window } => {
            lemma_step_sub_u32_reg(
                lines,
                ctx,
                init,
                k0,
                pre,
                v0,
                ev0,
                tmp_r,
                i_r,
                j_r,
                i_val,
                j_val,
            );
            let diff = if i_val >= j_val {
                i_val - j_val
            } else {
                i_val - j_val + 4294967296
            };
            let s1 = spec_with_pc(spec_set_r(pre, tmp_r.id, diff), pre.pc + 1);
            lemma_step_setp_u32(
                lines,
                ctx,
                init,
                k0 + 1,
                s1,
                v0,
                ev0,
                mask_p,
                CmpOp::Gt,
                tmp_r,
                U32Operand::Imm { val: (window - 1) as u32 },
                diff,
                (window - 1) as int,
            );
            let b = diff > (window - 1) as int;
            assert(b == !mask_kind.active(i_val, j_val));
            (2, spec_with_pc(spec_set_p(s1, mask_p.id, b), pre.pc + 2))
        },
    }
}

proof fn lemma_dot_block_setup(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    init: ThreadState,
    view: ThreadMemView,
    db: DotBlock,
    mask_kind: MaskKind,
    kv_head: int,
    j_val: int,
    k0: nat,
    pre: ThreadState,
    v0: IdealValues,
    ev0: Seq<MemoryEvent>,
) -> (out: (ThreadState, IdealValues))
    requires
        spec_labels_unique(lines),
        db.valid_in(lines, mask_kind),
        view.valid(),
        0 <= kv_head < (view.batch_prod * view.kv_heads) as int,
        0 <= j_val < view.seq_len as int,
        spec_state_well_formed(pre),
        pre.pc == db.start_pc as nat,
        pre.mem == view.mem,
        v0.words == Map::<int, Cut>::empty(),
        db.row_r.id < pre.r.len() && db.d_r.id < pre.r.len() && db.j_r.id < pre.r.len(),
        db.k_ptr_rd.id < pre.rd.len() && db.k_bytes_rd.id < pre.rd.len() && db.k_row_rd.id
            < pre.rd.len(),
        db.dot_f.id < pre.f.len(),
        match db.key_row_calc {
            KeyRowCalc::Mad { kv_head_r, seq_op } => kv_head_r.id < pre.r.len()
                && pre.r[kv_head_r.id as int] == Some(kv_head) && seq_op.holds(
                pre,
                view.seq_len as int,
            ),
            KeyRowCalc::Add { kv_base_r } => kv_base_r.id < pre.r.len()
                && pre.r[kv_base_r.id as int] == Some(kv_head * (view.seq_len as int)),
        },
        pre.r[db.j_r.id as int] == Some(j_val),
        pre.rd[db.k_ptr_rd.id as int] == Some(view.k_base),
        next_prefix(lines, ctx, init, k0, pre),
        ideal_after(lines, ctx, init, k0) == Some(v0),
        spec_collect_trace_events(lines, ctx, init, k0) == ev0,
    ensures
        ({
            let (s5, v5) = out;
            let k_row = kv_head * (view.seq_len as int) + j_val;
            &&& 0 <= k_row < (view.batch_prod * view.kv_heads * view.seq_len) as int
            &&& next_prefix(lines, ctx, init, k0 + 5, s5)
            &&& spec_trace_state_after(lines, ctx, init, k0 + 5) == s5
            &&& ideal_after(lines, ctx, init, k0 + 5) == Some(v5)
            &&& spec_collect_trace_events(lines, ctx, init, k0 + 5) == ev0
            &&& spec_state_well_formed(s5)
            &&& s5.pc == db.start_pc as nat + 5
            &&& s5.mem == view.mem && s5.h == pre.h && s5.p == pre.p
            &&& v5.words == Map::<int, Cut>::empty()
            &&& s5.r.len() == pre.r.len() && s5.rd.len() == pre.rd.len() && s5.f.len()
                == pre.f.len()
            &&& s5.r[db.row_r.id as int] == Some(k_row)
            &&& s5.r[db.d_r.id as int] == Some(0)
            &&& s5.rd[db.k_row_rd.id as int] == Some(view.k_base + 2 * (k_row * 128))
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
    hide(spec_labels_unique);
    hide(spec_step);
    hide(spec_trace_state_after);
    hide(spec_collect_trace_events);
    hide(ideal_after);
    hide(next_prefix);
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
    match db.key_row_calc {
        KeyRowCalc::Mad { kv_head_r, seq_op } => {
            lemma_step_mad_lo_u32(
                lines,
                ctx,
                init,
                k0,
                pre,
                v0,
                ev0,
                db.row_r,
                kv_head_r,
                seq_op.to_u32_op(),
                db.j_r,
                kv_head,
                view.seq_len as int,
                j_val,
            );
        },
        KeyRowCalc::Add { kv_base_r } => {
            let post0 = spec_with_pc(spec_set_r(pre, db.row_r.id, k_row), pc + 1);
            assert(spec_step(lines, ctx, pre) == StepOutcome::Next(post0)) by {
                reveal(spec_step);
                assert(spec_wrap32(k_row) == k_row);
            }
            lemma_silent_step(lines, ctx, init, k0, pre, v0, ev0, post0);
        },
    }
    let s1 = spec_with_pc(spec_set_r(pre, db.row_r.id, k_row), pc + 1);
    lemma_step_mul_wide(lines, ctx, init, k0 + 1, s1, v0, ev0, db.k_bytes_rd, db.row_r, 256, k_row);
    let s2 = spec_with_pc(spec_set_rd(s1, db.k_bytes_rd.id, k_row * 256), pc + 2);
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
    lemma_step_add_u64(lines, ctx, init, k0 + 2, s2, v0, ev0, db.k_row_rd, kl, kr, klv, krv);
    let s3 = spec_with_pc(spec_set_rd(s2, db.k_row_rd.id, view.k_base + 2 * (k_row * 128)), pc + 3);

    lemma_step_mov_u32(
        lines,
        ctx,
        init,
        k0 + 3,
        s3,
        v0,
        ev0,
        db.d_r,
        U32Operand::Imm { val: 0 },
        0,
    );
    let s4 = spec_with_pc(spec_set_r(s3, db.d_r.id, 0), pc + 4);
    assert(Storage::F32.finite(0) && Storage::F32.decode(0) == 0real) by {
        lemma_zero(false);
    }
    lemma_step_mov_f32_bits(lines, ctx, init, k0 + 4, s4, v0, ev0, db.dot_f, 0);
    let s5 = spec_with_pc(spec_set_f(s4, db.dot_f.id, 0), pc + 5);
    let v5 = write_ideal_reg(v0, db.dot_f, None);
    (s5, v5)
}

proof fn lemma_dot_block_scale(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    init: ThreadState,
    view: ThreadMemView,
    db: DotBlock,
    mask_kind: MaskKind,
    q_row: int,
    k_row: int,
    k7: nat,
    s7: ThreadState,
    v6: IdealValues,
    ev6: Seq<MemoryEvent>,
) -> (out: (ThreadState, IdealValues))
    requires
        spec_labels_unique(lines),
        db.valid_in(lines, mask_kind),
        view.valid(),
        0 <= q_row < (view.batch_prod * view.heads * view.seq_len) as int,
        0 <= k_row < (view.batch_prod * view.kv_heads * view.seq_len) as int,
        spec_state_well_formed(s7),
        s7.pc == db.start_pc as nat + 17,
        db.dot_f.id < s7.f.len() && db.score_f.id < s7.f.len(),
        s7.f[db.dot_f.id as int] == Some(view.dot_history(ctx.target_arch, q_row, k_row)[128]),
        ideal_reg(s7, v6, db.dot_f) == Some(Cut::point(view.dot_real(q_row, k_row))),
        next_prefix(lines, ctx, init, k7, s7),
        ideal_after(lines, ctx, init, k7) == Some(v6),
        spec_collect_trace_events(lines, ctx, init, k7) == ev6,
    ensures
        ({
            let (s8, v8) = out;
            let y = view.score_word(ctx.target_arch, q_row, k_row);
            &&& next_prefix(lines, ctx, init, k7 + 1, s8)
            &&& spec_trace_state_after(lines, ctx, init, k7 + 1) == s8
            &&& ideal_after(lines, ctx, init, k7 + 1) == Some(v8)
            &&& spec_collect_trace_events(lines, ctx, init, k7 + 1) == ev6
            &&& spec_state_well_formed(s8)
            &&& s8.pc == db.start_pc as nat + 18
            &&& s8.r == s7.r && s8.rd == s7.rd && s8.h == s7.h && s8.p == s7.p && s8.mem == s7.mem
            &&& s8.f.len() == s7.f.len() && v8.words == v6.words
            &&& s8.f[db.score_f.id as int] == Some(y)
            &&& ideal_reg(s8, v8, db.score_f) == Some(scale::ideal(view.dot_real(q_row, k_row)))
            &&& scale::scaled(view.dot_real(q_row, k_row), y)
            &&& (forall|id: int|
                0 <= id < s7.f.len() && id != db.score_f.id as int ==> s8.f[id] == s7.f[id])
            &&& (forall|id: u32|
                id != db.score_f.id ==> #[trigger] v8.regs.get(id) == v6.regs.get(id))
        }),
{
    hide(spec_labels_unique);
    hide(spec_step);
    hide(spec_trace_state_after);
    hide(spec_collect_trace_events);
    hide(ideal_after);
    hide(next_prefix);
    hide(ThreadMemView::valid);
    let pc = db.start_pc as nat;
    let arch = ctx.target_arch;
    lemma_canonical_dot_score(view, arch, q_row, k_row);
    let h = view.dot_history(arch, q_row, k_row);
    let y = view.score_word(arch, q_row, k_row);
    let mul_inst = lines[pc as int + 17]->Inst_inst;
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
    let v8 = write_ideal_reg(v6, db.score_f, Some(sc_cut));
    lemma_step_scalar_arith(
        lines,
        ctx,
        init,
        k7,
        s7,
        v6,
        ev6,
        mul_inst,
        db.score_f,
        mul_res,
        sc_cut,
    );
    let w8 = spec_scalar_word(mul_inst, ctx, s7)->Ok_0;
    assert(w8 == y);
    let s8 = spec_with_pc(
        ThreadState { scalar_ordinal: s7.scalar_ordinal + 1, ..spec_set_f(s7, db.score_f.id, y) },
        pc + 18,
    );
    (s8, v8)
}

/// Complete O(1) execution lemma for `DotBlock`: executes key-row address,
/// 128-wide BF16 inner product, `1/sqrt(128)` scale, and mask predicate.
pub(super) proof fn lemma_exec_dot_block(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    init: ThreadState,
    view: ThreadMemView,
    db: DotBlock,
    mask_kind: MaskKind,
    q_row: int,
    kv_head: int,
    i_val: int,
    j_val: int,
    k0: nat,
    pre: ThreadState,
    v0: IdealValues,
    ev0: Seq<MemoryEvent>,
) -> (out: (nat, ThreadState, IdealValues, Seq<MemoryEvent>))
    requires
        spec_labels_unique(lines),
        db.valid_in(lines, mask_kind),
        view.valid(),
        0 <= q_row < (view.batch_prod * view.heads * view.seq_len) as int,
        0 <= kv_head < (view.batch_prod * view.kv_heads) as int,
        0 <= i_val < view.seq_len as int,
        0 <= j_val < view.seq_len as int,
        spec_state_well_formed(pre),
        pre.pc == db.start_pc as nat,
        pre.mem == view.mem,
        v0.words == Map::<int, Cut>::empty(),
        db.row_r.id < pre.r.len() && db.d_r.id < pre.r.len() && db.width_r.id < pre.r.len()
            && db.i_r.id < pre.r.len() && db.j_r.id < pre.r.len(),
        db.k_ptr_rd.id < pre.rd.len() && db.q_row_rd.id < pre.rd.len() && db.k_bytes_rd.id
            < pre.rd.len() && db.k_row_rd.id < pre.rd.len() && db.off_rd.id < pre.rd.len()
            && db.q_addr_rd.id < pre.rd.len() && db.k_addr_rd.id < pre.rd.len(),
        db.dot_f.id < pre.f.len() && db.q_f.id < pre.f.len() && db.k_f.id < pre.f.len()
            && db.score_f.id < pre.f.len(),
        db.q_tmp_h.id < pre.h.len() && db.k_tmp_h.id < pre.h.len(),
        db.loop_p.id < pre.p.len(),
        match db.mask {
            MaskProg::Full => true,
            MaskProg::CausalGt { mask_p } | MaskProg::CausalLt { mask_p } => mask_p.id
                < pre.p.len(),
            MaskProg::WindowGe { tmp_r, mask_p, .. } | MaskProg::WindowGt { tmp_r, mask_p, .. } => {
                tmp_r.id < pre.r.len() && mask_p.id < pre.p.len()
            },
        },
        match db.key_row_calc {
            KeyRowCalc::Mad { kv_head_r, seq_op } => kv_head_r.id < pre.r.len()
                && pre.r[kv_head_r.id as int] == Some(kv_head) && seq_op.holds(
                pre,
                view.seq_len as int,
            ),
            KeyRowCalc::Add { kv_base_r } => kv_base_r.id < pre.r.len()
                && pre.r[kv_base_r.id as int] == Some(kv_head * (view.seq_len as int)),
        },
        pre.r[db.width_r.id as int] == Some(128),
        pre.r[db.i_r.id as int] == Some(i_val),
        pre.r[db.j_r.id as int] == Some(j_val),
        pre.rd[db.k_ptr_rd.id as int] == Some(view.k_base),
        pre.rd[db.q_row_rd.id as int] == Some(view.q_base + 2 * (q_row * 128)),
        next_prefix(lines, ctx, init, k0, pre),
        ideal_after(lines, ctx, init, k0) == Some(v0),
        spec_collect_trace_events(lines, ctx, init, k0) == ev0,
        view.all_reads_valid(ev0),
    ensures
        ({
            let (dk, end, vend, evend) = out;
            let k_row = kv_head * (view.seq_len as int) + j_val;
            let y = view.score_word(ctx.target_arch, q_row, k_row);
            &&& next_prefix(lines, ctx, init, k0 + dk, end)
            &&& spec_trace_state_after(lines, ctx, init, k0 + dk) == end
            &&& ideal_after(lines, ctx, init, k0 + dk) == Some(vend)
            &&& spec_collect_trace_events(lines, ctx, init, k0 + dk) == evend
            &&& spec_state_well_formed(end)
            &&& end.pc == db.end_pc()
            &&& end.mem == view.mem && end.h.len() == pre.h.len()
            &&& vend.words == Map::<int, Cut>::empty()
            &&& end.r.len() == pre.r.len() && end.rd.len() == pre.rd.len() && end.f.len()
                == pre.f.len() && end.p.len() == pre.p.len()
            &&& end.r[db.row_r.id as int] == Some(k_row)
            &&& end.f[db.score_f.id as int] == Some(y)
            &&& ideal_reg(end, vend, db.score_f) == Some(scale::ideal(view.dot_real(q_row, k_row)))
            &&& scale::scaled(view.dot_real(q_row, k_row), y)
            &&& match db.mask.mask_pred() {
                Some(mp) => end.p[mp.id as int] == Some(!mask_kind.active(i_val, j_val)),
                None => mask_kind.active(i_val, j_val),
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
            &&& view.all_reads_valid(evend)
        }),
{
    hide(spec_labels_unique);
    hide(spec_step);
    hide(spec_trace_state_after);
    hide(spec_collect_trace_events);
    hide(ideal_after);
    hide(next_prefix);
    hide(ThreadMemView::valid);
    hide(DotBlock::valid_in);
    let pc = db.start_pc as nat;
    let k_row = kv_head * (view.seq_len as int) + j_val;
    let (s5, v5) = lemma_dot_block_setup(
        lines,
        ctx,
        init,
        view,
        db,
        mask_kind,
        kv_head,
        j_val,
        k0,
        pre,
        v0,
        ev0,
    );
    assert(db.d_r.id != db.width_r.id && db.row_r.id != db.width_r.id && db.row_r.id != db.i_r.id
        && db.row_r.id != db.j_r.id && db.d_r.id != db.i_r.id && db.d_r.id != db.j_r.id && db.d_r.id
        != db.row_r.id && !db.mask.clobbers_r(db.row_r.id) && !db.clobbers_rd(db.q_row_rd.id)
        && db.mask.matches_mask_kind(mask_kind) && db.mask.lines_match(
        lines,
        pc + 18,
        db.i_r,
        db.j_r,
    ) && pc + 18 + db.mask.len() <= lines.len()) by {
        reveal(DotBlock::valid_in);
    }
    let (s6, v6, ev6) = lemma_dot_inner_loop(
        lines,
        ctx,
        init,
        view,
        db,
        mask_kind,
        q_row,
        k_row,
        128,
        k0 + 5,
        s5,
        v5,
        ev0,
    );
    let k6 = k0 + 5 + 11 * 128;
    let cl = CountedLoop {
        header: pc + 5,
        latch: pc + 14,
        label: db.l_head,
        iv: db.d_r,
        limit: db.width_r,
        cond_pred: db.loop_p,
        step: 1,
    };
    assert(verikernel_model::counted_loop::loop_layout(lines, cl) && lines[pc as int + 16] == (
    FlatPtxLine::Label { id: db.l_exit }) && db.l_exit == (db.l_head + 1) as u32) by {
        reveal(DotBlock::valid_in);
    }
    lemma_header_exit(lines, ctx, cl, init, k6, s6, v6, ev6, 128, 128);
    let s7 = spec_with_pc(spec_set_p(s6, db.loop_p.id, false), pc + 17);
    let (s8, v8) = lemma_dot_block_scale(
        lines,
        ctx,
        init,
        view,
        db,
        mask_kind,
        q_row,
        k_row,
        k6 + 4,
        s7,
        v6,
        ev6,
    );
    assert(0 <= i_val < 65536 && 0 <= j_val < 65536) by {
        reveal(ThreadMemView::valid);
    }
    let (dm, s9) = lemma_step_mask_prog(
        lines,
        ctx,
        init,
        db.mask,
        mask_kind,
        db.i_r,
        db.j_r,
        i_val,
        j_val,
        k6 + 5,
        s8,
        v8,
        ev6,
    );
    (5 + 11 * 128 + 5 + dm, s9, v8, ev6)
}

} // verus!
