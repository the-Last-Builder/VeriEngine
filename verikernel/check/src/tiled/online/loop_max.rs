//! O(1) proofs for `MaxLoopProg` plus row-vector specs, `AccState` bundle,
//! hardware F32 commutativity helper, and unified `thread_run_ok` postcondition.
use super::dot::*;
use super::dot_match::*;
use super::err::*;
pub use super::loop_max_match::*;
use super::spec_types::*;
use super::steps::*;
use super::steps_mem::*;
use crate::model_proofs::hardware_rounding::rounding::*;
use crate::tiled::ctx::*;
use verikernel_model::counted_loop::*;
use verikernel_model::effects::element;
use verikernel_model::hardware::scalar::inner_product::scale;
use verikernel_model::hardware::scalar::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::launch::TargetArch;
use verikernel_model::machine::*;
use verikernel_model::operational::*;
use verikernel_model::scalar::*;
use verimath_model::analysis::Cut;
use verimath_model::number::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::Storage;
use verimath_model::rounding::*;
use verimath_model::CoreDy;
use vstd::arithmetic::mul::*;
use vstd::prelude::*;

verus! {

/// Bundled online accumulator state `(t, m_word, m_ideal, num, mass, mg)` shared
/// across `loop_acc_weight`, `loop_acc`, `loop_epilogue`, `single_pass_tile`,
/// `single_pass`, and `two_pass`.
pub ghost struct AccState {
    pub t: int,
    pub m_word: int,
    pub m_ideal: Cut,
    pub num: int,
    pub mass: int,
    pub mg: bool,
}

/// Per-row sequence projections derived purely from `ThreadMemView`.
pub(super) open spec fn view_dots(view: ThreadMemView, q_row: int, kv_head: int) -> Seq<real> {
    Seq::new(view.seq_len, |j: int| view.dot_real(q_row, kv_head * (view.seq_len as int) + j))
}

pub(super) open spec fn view_scores(
    view: ThreadMemView,
    arch: TargetArch,
    q_row: int,
    kv_head: int,
) -> Seq<int> {
    Seq::new(
        view.seq_len,
        |j: int| view.score_word(arch, q_row, kv_head * (view.seq_len as int) + j),
    )
}

pub(super) open spec fn view_active(view: ThreadMemView, mask: MaskKind, i_val: int) -> Seq<bool> {
    Seq::new(view.seq_len, |j: int| mask.active(i_val, j))
}

pub(super) open spec fn view_v_words(view: ThreadMemView, kv_head: int, comp: int) -> Seq<int> {
    Seq::new(
        view.seq_len,
        |j: int| (view.v_bits)((kv_head * (view.seq_len as int) + j) * 128 + comp) * 65536,
    )
}

pub(super) open spec fn view_row_vecs(
    view: ThreadMemView,
    arch: TargetArch,
    t_max: u32,
    mask: MaskKind,
    q_row: int,
    kv_head: int,
    i_val: int,
    comp: int,
) -> OnlineRowVecs {
    OnlineRowVecs {
        arch,
        seq_len: view.seq_len as int,
        t_max,
        dots: view_dots(view, q_row, kv_head),
        scores: view_scores(view, arch, q_row, kv_head),
        active: view_active(view, mask, i_val),
        v_words: view_v_words(view, kv_head, comp),
    }
}

#[verifier::opaque]
pub(super) open spec fn view_samples(
    view: ThreadMemView,
    q_row: int,
    kv_head: int,
    mask: MaskKind,
    i_val: int,
    comp: int,
) -> verimath_model::analysis::exponential::weighted::Samples {
    make_samples(
        view_dots(view, q_row, kv_head),
        view_active(view, mask, i_val),
        view_v_words(view, kv_head, comp),
    )
}

/// Unified postcondition produced by BOTH `two_pass` and `single_pass` thread runs.
#[verifier::opaque]
pub(super) open spec fn thread_run_ok(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    init: ThreadState,
    view: ThreadMemView,
    mask: MaskKind,
    abs_tol: CoreDy,
    q_row: int,
    kv_head: int,
    i_val: int,
    comp: int,
    n: nat,
) -> bool {
    let out_w = element::width(view.out_dtype) as int;
    let out_idx = q_row * 128 + comp;
    let out_addr = view.out_base + out_w * out_idx;
    let end = spec_trace_state_after(lines, ctx, init, n);
    let events = spec_collect_trace_events(lines, ctx, init, n);
    let u = ideal_after(lines, ctx, init, n);
    let xs = view_samples(view, q_row, kv_head, mask, i_val, comp);
    let exact0 = xs.fold(0, view.seq_len as int, Cut::point(0real));
    let y = exact0.numerator.div(exact0.mass);
    let out_bits = element::load(view.out_dtype, end.mem, out_addr);
    &&& spec_trace_ends(lines, ctx, init, n, StepOutcome::Terminated(end))
    &&& events.len() >= 1
    &&& view.all_reads_valid(events.drop_last())
    &&& events.last().is_write && events.last().addr == out_addr && events.last().width == out_w
    &&& events.last().bytes.len() == out_w
    &&& (forall|k: int| 0 <= k < out_w ==> events.last().bytes[k] == end.mem[out_addr + k])
    &&& u is Some
    &&& u->Some_0.words == Map::<int, Cut>::empty().insert(out_addr, y)
    &&& exact0.normalized() == Some(y)
    &&& y.wf()
    &&& view.out_dtype.finite(out_bits)
    &&& Cut::point(view.out_dtype.decode(out_bits)).sub(y).abs().le(Cut::point(real_dy(abs_tol)))
}

/// Prove all row-level numeric hypotheses (`scale::scaled`, `v_words` finite in `[-1, 1]`,
/// active witness `j = i_val`) once per thread.
pub(super) proof fn lemma_view_row_ready(
    view: ThreadMemView,
    arch: TargetArch,
    mask: MaskKind,
    q_row: int,
    kv_head: int,
    i_val: int,
    comp: int,
)
    requires
        view.valid(),
        mask.well_formed(),
        0 <= q_row < (view.batch_prod * view.heads * view.seq_len) as int,
        0 <= kv_head < (view.batch_prod * view.kv_heads) as int,
        0 <= i_val < view.seq_len as int,
        0 <= comp < 128,
    ensures
        ({
            let dots = view_dots(view, q_row, kv_head);
            let scores = view_scores(view, arch, q_row, kv_head);
            let active = view_active(view, mask, i_val);
            let v_words = view_v_words(view, kv_head, comp);
            &&& active[i_val]
            &&& exists|j: int| 0 <= j < view.seq_len as int && active[j]
            &&& forall|j: int|
                0 <= j < view.seq_len as int ==> #[trigger] scale::scaled(dots[j], scores[j])
            &&& forall|j: int|
                0 <= j < view.seq_len as int ==> Storage::F32.finite(#[trigger] v_words[j]) && abs(
                    Storage::F32.decode(v_words[j]),
                ) <= 1real
            &&& forall|t_max: u32|
                t_max <= 64 ==> (#[trigger] view_row_vecs(
                    view,
                    arch,
                    t_max,
                    mask,
                    q_row,
                    kv_head,
                    i_val,
                    comp,
                )).valid()
        }),
{
    reveal(ThreadMemView::valid);
    let dots = view_dots(view, q_row, kv_head);
    let scores = view_scores(view, arch, q_row, kv_head);
    let active = view_active(view, mask, i_val);
    let v_words = view_v_words(view, kv_head, comp);
    assert(active[i_val]);
    assert forall|j: int| 0 <= j < view.seq_len as int implies #[trigger] scale::scaled(
        dots[j],
        scores[j],
    ) by {
        let k_row = kv_head * (view.seq_len as int) + j;
        assert(0 <= k_row < (view.batch_prod * view.kv_heads * view.seq_len) as int)
            by (nonlinear_arith)
            requires
                0 <= kv_head < (view.batch_prod * view.kv_heads) as int,
                0 <= j < view.seq_len as int,
                k_row == kv_head * (view.seq_len as int) + j,
        ;
        lemma_canonical_dot_score(view, arch, q_row, k_row);
    }
    assert forall|j: int| 0 <= j < view.seq_len as int implies Storage::F32.finite(
        #[trigger] v_words[j],
    ) && abs(Storage::F32.decode(v_words[j])) <= 1real by {
        let k_row = kv_head * (view.seq_len as int) + j;
        assert(0 <= k_row * 128 + comp < view.kv_elems() as int) by (nonlinear_arith)
            requires
                0 <= kv_head < (view.batch_prod * view.kv_heads) as int,
                0 <= j < view.seq_len as int,
                0 <= comp < 128,
                k_row == kv_head * (view.seq_len as int) + j,
                view.kv_elems() == view.batch_prod * view.kv_heads * view.seq_len * 128,
        ;
        crate::model_proofs::hardware::scalar::lemma_widen_value((view.v_bits)(k_row * 128 + comp));
    }
    assert forall|t_max: u32| t_max <= 64 implies (#[trigger] view_row_vecs(
        view,
        arch,
        t_max,
        mask,
        q_row,
        kv_head,
        i_val,
        comp,
    )).valid() by {
        reveal(OnlineRowVecs::valid);
    }
}

/// Commutativity of hardware `mul_rn_f32`, `add_rn_f32`, and `fma_rn_f32`.
pub(super) proof fn lemma_f32_ops_comm(arch: TargetArch, a: int, b: int, c: int)
    ensures
        mul_rn_f32(arch, b, a) == mul_rn_f32(arch, a, b),
        add_rn_f32(arch, b, a) == add_rn_f32(arch, a, b),
        fma_rn_f32(arch, b, a, c) == fma_rn_f32(arch, a, b, c),
{
    let xa = binary_value(Storage::F32, a);
    let xb = binary_value(Storage::F32, b);
    reveal(rat_mul);
    reveal(rat_add);
    lemma_mul_is_commutative(xb.num, xa.num);
    lemma_mul_is_commutative(xb.den as int, xa.den as int);
    lemma_mul_is_commutative(xb.num, xa.den as int);
    lemma_mul_is_commutative(xa.num, xb.den as int);
    assert(rat_mul(xb, xa) == rat_mul(xa, xb));
    assert(rat_add(xb, xa) == rat_add(xa, xb));
    broadcast use crate::model_proofs::hardware::scalar::lemma_from_codes;

}

proof fn lemma_exec_max_iter(
    oc: OnlineStepCtx,
    ml: MaxLoopProg,
    rc: OnlineRowCtx,
    j_val: int,
    hi: int,
    m0: int,
    m_ideal0: Cut,
    tr0: OnlineTraceAt,
) -> (out: (OnlineTraceAt, int, Cut))
    requires
        spec_labels_unique(oc.lines),
        ml.valid_in(oc.lines, rc.mask_kind),
        oc.view.valid(),
        rc.mask_kind.well_formed(),
        0 <= rc.q_row < (oc.view.batch_prod * oc.view.heads * oc.view.seq_len) as int,
        0 <= rc.kv_head < (oc.view.batch_prod * oc.view.kv_heads) as int,
        0 <= rc.i_val < oc.view.seq_len as int,
        0 <= j_val < hi <= oc.view.seq_len as int,
        Storage::F32.finite(m0) && -16real <= Storage::F32.decode(m0) <= 16real,
        m_ideal0.wf(),
        oc.trace_at(tr0),
        tr0.st.pc == ml.start_pc as nat && tr0.st.mem == oc.view.mem,
        tr0.iv.words == Map::<int, Cut>::empty(),
        ml.j_r.id < tr0.st.r.len() && ml.end_r.id < tr0.st.r.len() && ml.dot.row_r.id
            < tr0.st.r.len() && ml.dot.d_r.id < tr0.st.r.len() && ml.dot.width_r.id < tr0.st.r.len()
            && ml.dot.i_r.id < tr0.st.r.len(),
        ml.dot.k_ptr_rd.id < tr0.st.rd.len() && ml.dot.q_row_rd.id < tr0.st.rd.len()
            && ml.dot.k_bytes_rd.id < tr0.st.rd.len() && ml.dot.k_row_rd.id < tr0.st.rd.len()
            && ml.dot.off_rd.id < tr0.st.rd.len() && ml.dot.q_addr_rd.id < tr0.st.rd.len()
            && ml.dot.k_addr_rd.id < tr0.st.rd.len(),
        ml.m_f.id < tr0.st.f.len() && ml.dot.dot_f.id < tr0.st.f.len() && ml.dot.q_f.id
            < tr0.st.f.len() && ml.dot.k_f.id < tr0.st.f.len() && ml.dot.score_f.id
            < tr0.st.f.len(),
        ml.dot.q_tmp_h.id < tr0.st.h.len() && ml.dot.k_tmp_h.id < tr0.st.h.len(),
        ml.loop_p.id < tr0.st.p.len() && ml.dot.loop_p.id < tr0.st.p.len(),
        match ml.selp_dst {
            Some(sf) => sf.id < tr0.st.f.len(),
            None => true,
        },
        match ml.dot.mask {
            MaskProg::Full => true,
            MaskProg::CausalGt { mask_p } | MaskProg::CausalLt { mask_p } => mask_p.id
                < tr0.st.p.len(),
            MaskProg::WindowGe { tmp_r, mask_p, .. } | MaskProg::WindowGt { tmp_r, mask_p, .. } => {
                tmp_r.id < tr0.st.r.len() && mask_p.id < tr0.st.p.len()
            },
        },
        match ml.dot.key_row_calc {
            KeyRowCalc::Mad { kv_head_r, seq_op } => kv_head_r.id < tr0.st.r.len()
                && tr0.st.r[kv_head_r.id as int] == Some(rc.kv_head) && seq_op.holds(
                tr0.st,
                oc.view.seq_len as int,
            ),
            KeyRowCalc::Add { kv_base_r } => kv_base_r.id < tr0.st.r.len()
                && tr0.st.r[kv_base_r.id as int] == Some(rc.kv_head * (oc.view.seq_len as int)),
        },
        tr0.st.r[ml.j_r.id as int] == Some(j_val),
        tr0.st.r[ml.end_r.id as int] == Some(hi),
        tr0.st.r[ml.dot.width_r.id as int] == Some(128),
        tr0.st.r[ml.dot.i_r.id as int] == Some(rc.i_val),
        tr0.st.rd[ml.dot.k_ptr_rd.id as int] == Some(oc.view.k_base),
        tr0.st.rd[ml.dot.q_row_rd.id as int] == Some(oc.view.q_base + 2 * (rc.q_row * 128)),
        tr0.st.f[ml.m_f.id as int] == Some(m0),
        ideal_reg(tr0.st, tr0.iv, ml.m_f) == Some(m_ideal0),
        oc.view.all_reads_valid(tr0.ev),
    ensures
        ({
            let (tr_end, m1, m_ideal1) = out;
            let pre = tr0.st;
            let v0 = tr0.iv;
            let end = tr_end.st;
            let vend = tr_end.iv;
            let evend = tr_end.ev;
            let sc = view_scores(oc.view, oc.ctx.target_arch, rc.q_row, rc.kv_head)[j_val];
            &&& oc.trace_at(tr_end)
            &&& end.pc == ml.start_pc as nat && end.mem == oc.view.mem && end.h.len() == pre.h.len()
            &&& vend.words == Map::<int, Cut>::empty()
            &&& end.r.len() == pre.r.len() && end.rd.len() == pre.rd.len() && end.f.len()
                == pre.f.len() && end.p.len() == pre.p.len()
            &&& end.r[ml.j_r.id as int] == Some(j_val + 1)
            &&& end.f[ml.m_f.id as int] == Some(m1)
            &&& ideal_reg(end, vend, ml.m_f) == Some(m_ideal1)
            &&& m_ideal1.wf()
            &&& Storage::F32.finite(m1)
            &&& Storage::F32.decode(m0) <= Storage::F32.decode(m1) <= 16real
            &&& (rc.mask_kind.active(rc.i_val, j_val) ==> Storage::F32.decode(sc)
                <= Storage::F32.decode(m1))
            &&& (Storage::F32.decode(m1) == Storage::F32.decode(m0) || (rc.mask_kind.active(
                rc.i_val,
                j_val,
            ) && Storage::F32.decode(m1) == Storage::F32.decode(sc)))
            &&& (forall|id: int|
                0 <= id < pre.r.len() && !ml.clobbers_r(id as u32) ==> end.r[id] == pre.r[id])
            &&& (forall|id: int|
                0 <= id < pre.rd.len() && !ml.clobbers_rd(id as u32) ==> end.rd[id] == pre.rd[id])
            &&& (forall|id: int|
                0 <= id < pre.f.len() && !ml.clobbers_f(id as u32) ==> end.f[id] == pre.f[id])
            &&& (forall|id: int|
                0 <= id < pre.p.len() && !ml.clobbers_p(id as u32) ==> end.p[id] == pre.p[id])
            &&& (forall|id: u32|
                !ml.clobbers_f(id) ==> #[trigger] vend.regs.get(id) == v0.regs.get(id))
            &&& oc.view.all_reads_valid(evend)
        }),
{
    hide(ideal_transfer);
    hide(max_f32);
    let view = oc.view;
    let ec = oc.exec();
    assert(0 < view.seq_len <= 65536) by {
        reveal(ThreadMemView::valid);
    }
    reveal(MaxLoopProg::valid_in);
    let pc = ml.start_pc as nat;
    let d_end = ml.dot.end_pc();
    let max_pc = d_end + ml.selp_len();
    let cl = CountedLoop {
        header: pc,
        latch: max_pc + 1,
        label: ml.l_head,
        iv: ml.j_r,
        limit: ml.end_r,
        cond_pred: ml.loop_p,
        step: 1,
    };
    let tr1 = lemma_header_enter(ec, cl, tr0, j_val, hi);
    let tr2 = lemma_exec_dot_block(oc, ml.dot, rc, j_val, tr1);
    let s2 = tr2.st;
    let v2 = tr2.iv;
    let k_row = rc.kv_head * (view.seq_len as int) + j_val;
    lemma_view_row_ready(view, oc.ctx.target_arch, rc.mask_kind, rc.q_row, rc.kv_head, rc.i_val, 0);
    let scores = view_scores(view, oc.ctx.target_arch, rc.q_row, rc.kv_head);
    let dots = view_dots(view, rc.q_row, rc.kv_head);
    let sc = view.score_word(oc.ctx.target_arch, rc.q_row, k_row);
    let sc_ideal = scale::ideal(view.dot_real(rc.q_row, k_row));
    assert(scores[j_val] == sc && dots[j_val] == view.dot_real(rc.q_row, k_row));
    assert(scale::scaled(dots[j_val], scores[j_val]));
    assert(sc_ideal.wf() && Storage::F32.finite(sc) && -12real < Storage::F32.decode(sc) <= 12real);
    let act = rc.mask_kind.active(rc.i_val, j_val);
    assert(!ml.dot.clobbers_f(ml.m_f.id));
    assert(v2.regs.get(ml.m_f.id) == tr0.iv.regs.get(ml.m_f.id));
    assert(ideal_reg(s2, v2, ml.m_f) == Some(m_ideal0));
    let (tr3, val_f, val_w, val_ideal) = match ml.selp_dst {
        Some(sf) => {
            let mp = ml.dot.mask.mask_pred()->Some_0;
            let tr_s = lemma_step_selp_reg(
                ec,
                tr2,
                sf,
                ml.m_f,
                ml.dot.score_f,
                mp,
                !act,
                m0,
                sc,
                m_ideal0,
                sc_ideal,
            );
            let vw = if !act {
                m0
            } else {
                sc
            };
            let vi = if !act {
                m_ideal0
            } else {
                sc_ideal
            };
            (tr_s, sf, vw, vi)
        },
        None => (tr2, ml.dot.score_f, sc, sc_ideal),
    };
    let s3 = tr3.st;
    let v3 = tr3.iv;
    let arch = oc.ctx.target_arch;
    let lhs_w = if ml.max_comm {
        val_w
    } else {
        m0
    };
    let rhs_w = if ml.max_comm {
        m0
    } else {
        val_w
    };
    let lhs_i = if ml.max_comm {
        val_ideal
    } else {
        m_ideal0
    };
    let rhs_i = if ml.max_comm {
        m_ideal0
    } else {
        val_ideal
    };
    let m1 = lemma_max_singleton(arch, lhs_w, rhs_w);
    let max_inst = oc.lines[max_pc as int]->Inst_inst;
    let max_res = max_f32(arch, lhs_w, rhs_w);
    assert(max_res.allows(m1));
    assert(spec_scalar_result(max_inst, arch, s3) == Ok(max_res)) by {
        reveal(spec_scalar_result);
    }
    let m_ideal1 = if lhs_i.le(rhs_i) {
        rhs_i
    } else {
        lhs_i
    };
    assert(ideal_transfer(max_inst, s3, v3) == Some(write_ideal_reg(v3, ml.m_f, Some(m_ideal1))))
        by {
        reveal(ideal_transfer);
    }
    let tr4 = lemma_step_scalar_arith(ec, tr3, max_inst, ml.m_f, max_res, m_ideal1);
    let w_got = spec_scalar_word(max_inst, oc.ctx, s3)->Ok_0;
    assert(w_got == m1);
    let tr5 = lemma_latch_back(ec, cl, tr4, j_val, hi);
    assert forall|id: u32| !ml.clobbers_f(id) implies #[trigger] tr5.iv.regs.get(id)
        == tr0.iv.regs.get(id) by {
        assert(v2.regs.get(id) == tr0.iv.regs.get(id));
        assert(v3.regs.get(id) == v2.regs.get(id));
    }
    (tr5, m1, m_ideal1)
}

/// O(1) inductive execution of `MaxLoopProg` over `lo..hi` (including loop exit).
pub(super) proof fn lemma_exec_max_loop(
    oc: OnlineStepCtx,
    ml: MaxLoopProg,
    rc: OnlineRowCtx,
    lo: int,
    hi: int,
    m0: int,
    m_ideal0: Cut,
    tr0: OnlineTraceAt,
) -> (out: (OnlineTraceAt, int, Cut))
    requires
        spec_labels_unique(oc.lines),
        ml.valid_in(oc.lines, rc.mask_kind),
        oc.view.valid(),
        rc.mask_kind.well_formed(),
        0 <= rc.q_row < (oc.view.batch_prod * oc.view.heads * oc.view.seq_len) as int,
        0 <= rc.kv_head < (oc.view.batch_prod * oc.view.kv_heads) as int,
        0 <= rc.i_val < oc.view.seq_len as int,
        0 <= lo <= hi <= oc.view.seq_len as int,
        Storage::F32.finite(m0) && -16real <= Storage::F32.decode(m0) <= 16real,
        m_ideal0.wf(),
        oc.trace_at(tr0),
        tr0.st.pc == ml.start_pc as nat && tr0.st.mem == oc.view.mem,
        tr0.iv.words == Map::<int, Cut>::empty(),
        ml.j_r.id < tr0.st.r.len() && ml.end_r.id < tr0.st.r.len() && ml.dot.row_r.id
            < tr0.st.r.len() && ml.dot.d_r.id < tr0.st.r.len() && ml.dot.width_r.id < tr0.st.r.len()
            && ml.dot.i_r.id < tr0.st.r.len(),
        ml.dot.k_ptr_rd.id < tr0.st.rd.len() && ml.dot.q_row_rd.id < tr0.st.rd.len()
            && ml.dot.k_bytes_rd.id < tr0.st.rd.len() && ml.dot.k_row_rd.id < tr0.st.rd.len()
            && ml.dot.off_rd.id < tr0.st.rd.len() && ml.dot.q_addr_rd.id < tr0.st.rd.len()
            && ml.dot.k_addr_rd.id < tr0.st.rd.len(),
        ml.m_f.id < tr0.st.f.len() && ml.dot.dot_f.id < tr0.st.f.len() && ml.dot.q_f.id
            < tr0.st.f.len() && ml.dot.k_f.id < tr0.st.f.len() && ml.dot.score_f.id
            < tr0.st.f.len(),
        ml.dot.q_tmp_h.id < tr0.st.h.len() && ml.dot.k_tmp_h.id < tr0.st.h.len(),
        ml.loop_p.id < tr0.st.p.len() && ml.dot.loop_p.id < tr0.st.p.len(),
        match ml.selp_dst {
            Some(sf) => sf.id < tr0.st.f.len(),
            None => true,
        },
        match ml.dot.mask {
            MaskProg::Full => true,
            MaskProg::CausalGt { mask_p } | MaskProg::CausalLt { mask_p } => mask_p.id
                < tr0.st.p.len(),
            MaskProg::WindowGe { tmp_r, mask_p, .. } | MaskProg::WindowGt { tmp_r, mask_p, .. } => {
                tmp_r.id < tr0.st.r.len() && mask_p.id < tr0.st.p.len()
            },
        },
        match ml.dot.key_row_calc {
            KeyRowCalc::Mad { kv_head_r, seq_op } => kv_head_r.id < tr0.st.r.len()
                && tr0.st.r[kv_head_r.id as int] == Some(rc.kv_head) && seq_op.holds(
                tr0.st,
                oc.view.seq_len as int,
            ),
            KeyRowCalc::Add { kv_base_r } => kv_base_r.id < tr0.st.r.len()
                && tr0.st.r[kv_base_r.id as int] == Some(rc.kv_head * (oc.view.seq_len as int)),
        },
        tr0.st.r[ml.j_r.id as int] == Some(lo),
        tr0.st.r[ml.end_r.id as int] == Some(hi),
        tr0.st.r[ml.dot.width_r.id as int] == Some(128),
        tr0.st.r[ml.dot.i_r.id as int] == Some(rc.i_val),
        tr0.st.rd[ml.dot.k_ptr_rd.id as int] == Some(oc.view.k_base),
        tr0.st.rd[ml.dot.q_row_rd.id as int] == Some(oc.view.q_base + 2 * (rc.q_row * 128)),
        tr0.st.f[ml.m_f.id as int] == Some(m0),
        ideal_reg(tr0.st, tr0.iv, ml.m_f) == Some(m_ideal0),
        oc.view.all_reads_valid(tr0.ev),
    ensures
        ({
            let (tr_end, m_end, m_ideal_end) = out;
            let pre = tr0.st;
            let v0 = tr0.iv;
            let end = tr_end.st;
            let vend = tr_end.iv;
            let evend = tr_end.ev;
            let scores = view_scores(oc.view, oc.ctx.target_arch, rc.q_row, rc.kv_head);
            &&& oc.trace_at(tr_end)
            &&& end.pc == ml.end_pc() && end.mem == oc.view.mem && end.h.len() == pre.h.len()
            &&& vend.words == Map::<int, Cut>::empty()
            &&& end.r.len() == pre.r.len() && end.rd.len() == pre.rd.len() && end.f.len()
                == pre.f.len() && end.p.len() == pre.p.len()
            &&& end.f[ml.m_f.id as int] == Some(m_end)
            &&& ideal_reg(end, vend, ml.m_f) == Some(m_ideal_end)
            &&& m_ideal_end.wf()
            &&& Storage::F32.finite(m_end)
            &&& Storage::F32.decode(m0) <= Storage::F32.decode(m_end) <= 16real
            &&& (forall|j: int|
                lo <= j < hi && rc.mask_kind.active(rc.i_val, j) ==> Storage::F32.decode(
                    #[trigger] scores[j],
                ) <= Storage::F32.decode(m_end))
            &&& (Storage::F32.decode(m_end) == Storage::F32.decode(m0) || exists|j: int|
                lo <= j < hi && rc.mask_kind.active(rc.i_val, j) && Storage::F32.decode(
                    #[trigger] scores[j],
                ) == Storage::F32.decode(m_end))
            &&& (forall|id: int|
                0 <= id < pre.r.len() && !ml.clobbers_r(id as u32) ==> end.r[id] == pre.r[id])
            &&& (forall|id: int|
                0 <= id < pre.rd.len() && !ml.clobbers_rd(id as u32) ==> end.rd[id] == pre.rd[id])
            &&& (forall|id: int|
                0 <= id < pre.f.len() && !ml.clobbers_f(id as u32) ==> end.f[id] == pre.f[id])
            &&& (forall|id: int|
                0 <= id < pre.p.len() && !ml.clobbers_p(id as u32) ==> end.p[id] == pre.p[id])
            &&& (forall|id: u32|
                !ml.clobbers_f(id) ==> #[trigger] vend.regs.get(id) == v0.regs.get(id))
            &&& oc.view.all_reads_valid(evend)
        }),
    decreases hi - lo,
{
    reveal(MaxLoopProg::valid_in);
    let pc = ml.start_pc as nat;
    let max_pc = ml.dot.end_pc() + ml.selp_len();
    let cl = CountedLoop {
        header: pc,
        latch: max_pc + 1,
        label: ml.l_head,
        iv: ml.j_r,
        limit: ml.end_r,
        cond_pred: ml.loop_p,
        step: 1,
    };
    if lo == hi {
        let tr_exit = lemma_header_exit(oc.exec(), cl, tr0, hi, hi);
        (tr_exit, m0, m_ideal0)
    } else {
        let (tr_mid, m1, mi1) = lemma_exec_max_iter(oc, ml, rc, lo, hi, m0, m_ideal0, tr0);
        lemma_exec_max_loop(oc, ml, rc, lo + 1, hi, m1, mi1, tr_mid)
    }
}

} // verus!
