//! O(1) proofs for `MaxLoopProg` plus row-vector specs, hardware F32
//! commutativity helper, and unified `thread_run_ok` postcondition.
use super::dot::*;
use super::dot_match::*;
use super::err::*;
pub use super::loop_max_match::*;
use super::spec_types::*;
use super::steps::*;
use super::steps_mem::*;
use crate::model_proofs::hardware_rounding::rounding::*;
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
        }),
{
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
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    init: ThreadState,
    view: ThreadMemView,
    ml: MaxLoopProg,
    mask_kind: MaskKind,
    q_row: int,
    kv_head: int,
    i_val: int,
    j_val: int,
    hi: int,
    m0: int,
    m_ideal0: Cut,
    k0: nat,
    pre: ThreadState,
    v0: IdealValues,
    ev0: Seq<MemoryEvent>,
) -> (out: (nat, ThreadState, IdealValues, Seq<MemoryEvent>, int, Cut))
    requires
        spec_labels_unique(lines),
        ml.valid_in(lines, mask_kind),
        view.valid(),
        mask_kind.well_formed(),
        0 <= q_row < (view.batch_prod * view.heads * view.seq_len) as int,
        0 <= kv_head < (view.batch_prod * view.kv_heads) as int,
        0 <= i_val < view.seq_len as int,
        0 <= j_val < hi <= view.seq_len as int,
        Storage::F32.finite(m0) && -16real <= Storage::F32.decode(m0) <= 16real,
        m_ideal0.wf(),
        spec_state_well_formed(pre),
        pre.pc == ml.start_pc as nat && pre.mem == view.mem,
        v0.words == Map::<int, Cut>::empty(),
        ml.j_r.id < pre.r.len() && ml.end_r.id < pre.r.len() && ml.dot.row_r.id < pre.r.len()
            && ml.dot.d_r.id < pre.r.len() && ml.dot.width_r.id < pre.r.len() && ml.dot.i_r.id
            < pre.r.len(),
        ml.dot.k_ptr_rd.id < pre.rd.len() && ml.dot.q_row_rd.id < pre.rd.len()
            && ml.dot.k_bytes_rd.id < pre.rd.len() && ml.dot.k_row_rd.id < pre.rd.len()
            && ml.dot.off_rd.id < pre.rd.len() && ml.dot.q_addr_rd.id < pre.rd.len()
            && ml.dot.k_addr_rd.id < pre.rd.len(),
        ml.m_f.id < pre.f.len() && ml.dot.dot_f.id < pre.f.len() && ml.dot.q_f.id < pre.f.len()
            && ml.dot.k_f.id < pre.f.len() && ml.dot.score_f.id < pre.f.len(),
        ml.dot.q_tmp_h.id < pre.h.len() && ml.dot.k_tmp_h.id < pre.h.len(),
        ml.loop_p.id < pre.p.len() && ml.dot.loop_p.id < pre.p.len(),
        match ml.selp_dst {
            Some(sf) => sf.id < pre.f.len(),
            None => true,
        },
        match ml.dot.mask {
            MaskProg::Full => true,
            MaskProg::CausalGt { mask_p } | MaskProg::CausalLt { mask_p } => mask_p.id
                < pre.p.len(),
            MaskProg::WindowGe { tmp_r, mask_p, .. } | MaskProg::WindowGt { tmp_r, mask_p, .. } => {
                tmp_r.id < pre.r.len() && mask_p.id < pre.p.len()
            },
        },
        match ml.dot.key_row_calc {
            KeyRowCalc::Mad { kv_head_r, seq_op } => kv_head_r.id < pre.r.len()
                && pre.r[kv_head_r.id as int] == Some(kv_head) && seq_op.holds(
                pre,
                view.seq_len as int,
            ),
            KeyRowCalc::Add { kv_base_r } => kv_base_r.id < pre.r.len()
                && pre.r[kv_base_r.id as int] == Some(kv_head * (view.seq_len as int)),
        },
        pre.r[ml.j_r.id as int] == Some(j_val),
        pre.r[ml.end_r.id as int] == Some(hi),
        pre.r[ml.dot.width_r.id as int] == Some(128),
        pre.r[ml.dot.i_r.id as int] == Some(i_val),
        pre.rd[ml.dot.k_ptr_rd.id as int] == Some(view.k_base),
        pre.rd[ml.dot.q_row_rd.id as int] == Some(view.q_base + 2 * (q_row * 128)),
        pre.f[ml.m_f.id as int] == Some(m0),
        ideal_reg(pre, v0, ml.m_f) == Some(m_ideal0),
        next_prefix(lines, ctx, init, k0, pre),
        ideal_after(lines, ctx, init, k0) == Some(v0),
        spec_collect_trace_events(lines, ctx, init, k0) == ev0,
        view.all_reads_valid(ev0),
    ensures
        ({
            let (dk, end, vend, evend, m1, m_ideal1) = out;
            let sc = view_scores(view, ctx.target_arch, q_row, kv_head)[j_val];
            let act = mask_kind.active(i_val, j_val);
            &&& next_prefix(lines, ctx, init, k0 + dk, end)
            &&& spec_trace_state_after(lines, ctx, init, k0 + dk) == end
            &&& ideal_after(lines, ctx, init, k0 + dk) == Some(vend)
            &&& spec_collect_trace_events(lines, ctx, init, k0 + dk) == evend
            &&& spec_state_well_formed(end)
            &&& end.pc == ml.start_pc as nat && end.mem == view.mem && end.h.len() == pre.h.len()
            &&& vend.words == Map::<int, Cut>::empty()
            &&& end.r.len() == pre.r.len() && end.rd.len() == pre.rd.len() && end.f.len()
                == pre.f.len() && end.p.len() == pre.p.len()
            &&& end.r[ml.j_r.id as int] == Some(j_val + 1)
            &&& end.f[ml.m_f.id as int] == Some(m1)
            &&& ideal_reg(end, vend, ml.m_f) == Some(m_ideal1)
            &&& m_ideal1.wf()
            &&& Storage::F32.finite(m1)
            &&& Storage::F32.decode(m0) <= Storage::F32.decode(m1) <= 16real
            &&& (act ==> Storage::F32.decode(sc) <= Storage::F32.decode(m1))
            &&& (Storage::F32.decode(m1) == Storage::F32.decode(m0) || (act && Storage::F32.decode(
                m1,
            ) == Storage::F32.decode(sc)))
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
            &&& view.all_reads_valid(evend)
        }),
{
    hide(spec_step);
    hide(spec_trace_state_after);
    hide(spec_collect_trace_events);
    hide(ideal_after);
    hide(ideal_step);
    hide(ideal_transfer);
    hide(next_prefix);
    hide(spec_state_well_formed);
    hide(max_f32);
    hide(DotBlock::valid_in);
    hide(ThreadMemView::valid);
    assert(0 < view.seq_len <= 65536) by {
        reveal(ThreadMemView::valid);
    }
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
    lemma_header_enter(lines, ctx, cl, init, k0, pre, v0, ev0, j_val, hi);
    let s1 = spec_with_pc(spec_set_p(pre, ml.loop_p.id, true), pc + 3);
    let (dd, s2, v2, ev2) = lemma_exec_dot_block(
        lines,
        ctx,
        init,
        view,
        ml.dot,
        mask_kind,
        q_row,
        kv_head,
        i_val,
        j_val,
        k0 + 3,
        s1,
        v0,
        ev0,
    );
    let k_row = kv_head * (view.seq_len as int) + j_val;
    lemma_view_row_ready(view, ctx.target_arch, mask_kind, q_row, kv_head, i_val, 0);
    let scores = view_scores(view, ctx.target_arch, q_row, kv_head);
    let dots = view_dots(view, q_row, kv_head);
    let sc = view.score_word(ctx.target_arch, q_row, k_row);
    let sc_ideal = scale::ideal(view.dot_real(q_row, k_row));
    assert(scores[j_val] == sc && dots[j_val] == view.dot_real(q_row, k_row));
    assert(scale::scaled(dots[j_val], scores[j_val]));
    assert(sc_ideal.wf() && Storage::F32.finite(sc) && -12real < Storage::F32.decode(sc) <= 12real);
    let act = mask_kind.active(i_val, j_val);
    assert(!ml.dot.clobbers_f(ml.m_f.id));
    assert(v2.regs.get(ml.m_f.id) == v0.regs.get(ml.m_f.id));
    assert(ideal_reg(s2, v2, ml.m_f) == Some(m_ideal0));
    let (ds, s3, v3, val_f, val_w, val_ideal) = match ml.selp_dst {
        Some(sf) => {
            let mp = ml.dot.mask.mask_pred()->Some_0;
            lemma_step_selp_reg(
                lines,
                ctx,
                init,
                k0 + 3 + dd,
                s2,
                v2,
                ev2,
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
            let s_next = spec_with_pc(spec_set_f(s2, sf.id, vw), d_end + 1);
            let v_next = ideal_step(lines, ctx, s2, v2)->Some_0;
            (1nat, s_next, v_next, sf, vw, vi)
        },
        None => (0nat, s2, v2, ml.dot.score_f, sc, sc_ideal),
    };
    let arch = ctx.target_arch;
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
    let max_inst = lines[max_pc as int]->Inst_inst;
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
    lemma_step_scalar_arith(
        lines,
        ctx,
        init,
        k0 + 3 + dd + ds,
        s3,
        v3,
        ev2,
        max_inst,
        ml.m_f,
        max_res,
        m_ideal1,
    );
    let w_got = spec_scalar_word(max_inst, ctx, s3)->Ok_0;
    assert(w_got == m1);
    let s4 = spec_with_pc(
        ThreadState { scalar_ordinal: s3.scalar_ordinal + 1, ..spec_set_f(s3, ml.m_f.id, m1) },
        max_pc + 1,
    );
    let v4 = write_ideal_reg(v3, ml.m_f, Some(m_ideal1));
    lemma_latch_back(lines, ctx, cl, init, k0 + 3 + dd + ds + 1, s4, v4, ev2, j_val, hi);
    let s5 = spec_with_pc(spec_set_r(s4, ml.j_r.id, j_val + 1), pc);
    assert forall|id: u32| !ml.clobbers_f(id) implies #[trigger] v4.regs.get(id) == v0.regs.get(
        id,
    ) by {
        assert(v2.regs.get(id) == v0.regs.get(id));
        assert(v3.regs.get(id) == v2.regs.get(id));
    }
    (3 + dd + ds + 3, s5, v4, ev2, m1, m_ideal1)
}

/// O(1) inductive execution of `MaxLoopProg` over `lo..hi` (including loop exit).
pub(super) proof fn lemma_exec_max_loop(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    init: ThreadState,
    view: ThreadMemView,
    ml: MaxLoopProg,
    mask_kind: MaskKind,
    q_row: int,
    kv_head: int,
    i_val: int,
    lo: int,
    hi: int,
    m0: int,
    m_ideal0: Cut,
    k0: nat,
    pre: ThreadState,
    v0: IdealValues,
    ev0: Seq<MemoryEvent>,
) -> (out: (nat, ThreadState, IdealValues, Seq<MemoryEvent>, int, Cut))
    requires
        spec_labels_unique(lines),
        ml.valid_in(lines, mask_kind),
        view.valid(),
        mask_kind.well_formed(),
        0 <= q_row < (view.batch_prod * view.heads * view.seq_len) as int,
        0 <= kv_head < (view.batch_prod * view.kv_heads) as int,
        0 <= i_val < view.seq_len as int,
        0 <= lo <= hi <= view.seq_len as int,
        Storage::F32.finite(m0) && -16real <= Storage::F32.decode(m0) <= 16real,
        m_ideal0.wf(),
        spec_state_well_formed(pre),
        pre.pc == ml.start_pc as nat && pre.mem == view.mem,
        v0.words == Map::<int, Cut>::empty(),
        ml.j_r.id < pre.r.len() && ml.end_r.id < pre.r.len() && ml.dot.row_r.id < pre.r.len()
            && ml.dot.d_r.id < pre.r.len() && ml.dot.width_r.id < pre.r.len() && ml.dot.i_r.id
            < pre.r.len(),
        ml.dot.k_ptr_rd.id < pre.rd.len() && ml.dot.q_row_rd.id < pre.rd.len()
            && ml.dot.k_bytes_rd.id < pre.rd.len() && ml.dot.k_row_rd.id < pre.rd.len()
            && ml.dot.off_rd.id < pre.rd.len() && ml.dot.q_addr_rd.id < pre.rd.len()
            && ml.dot.k_addr_rd.id < pre.rd.len(),
        ml.m_f.id < pre.f.len() && ml.dot.dot_f.id < pre.f.len() && ml.dot.q_f.id < pre.f.len()
            && ml.dot.k_f.id < pre.f.len() && ml.dot.score_f.id < pre.f.len(),
        ml.dot.q_tmp_h.id < pre.h.len() && ml.dot.k_tmp_h.id < pre.h.len(),
        ml.loop_p.id < pre.p.len() && ml.dot.loop_p.id < pre.p.len(),
        match ml.selp_dst {
            Some(sf) => sf.id < pre.f.len(),
            None => true,
        },
        match ml.dot.mask {
            MaskProg::Full => true,
            MaskProg::CausalGt { mask_p } | MaskProg::CausalLt { mask_p } => mask_p.id
                < pre.p.len(),
            MaskProg::WindowGe { tmp_r, mask_p, .. } | MaskProg::WindowGt { tmp_r, mask_p, .. } => {
                tmp_r.id < pre.r.len() && mask_p.id < pre.p.len()
            },
        },
        match ml.dot.key_row_calc {
            KeyRowCalc::Mad { kv_head_r, seq_op } => kv_head_r.id < pre.r.len()
                && pre.r[kv_head_r.id as int] == Some(kv_head) && seq_op.holds(
                pre,
                view.seq_len as int,
            ),
            KeyRowCalc::Add { kv_base_r } => kv_base_r.id < pre.r.len()
                && pre.r[kv_base_r.id as int] == Some(kv_head * (view.seq_len as int)),
        },
        pre.r[ml.j_r.id as int] == Some(lo),
        pre.r[ml.end_r.id as int] == Some(hi),
        pre.r[ml.dot.width_r.id as int] == Some(128),
        pre.r[ml.dot.i_r.id as int] == Some(i_val),
        pre.rd[ml.dot.k_ptr_rd.id as int] == Some(view.k_base),
        pre.rd[ml.dot.q_row_rd.id as int] == Some(view.q_base + 2 * (q_row * 128)),
        pre.f[ml.m_f.id as int] == Some(m0),
        ideal_reg(pre, v0, ml.m_f) == Some(m_ideal0),
        next_prefix(lines, ctx, init, k0, pre),
        ideal_after(lines, ctx, init, k0) == Some(v0),
        spec_collect_trace_events(lines, ctx, init, k0) == ev0,
        view.all_reads_valid(ev0),
    ensures
        ({
            let (dk, end, vend, evend, m_end, m_ideal_end) = out;
            let scores = view_scores(view, ctx.target_arch, q_row, kv_head);
            &&& next_prefix(lines, ctx, init, k0 + dk, end)
            &&& spec_trace_state_after(lines, ctx, init, k0 + dk) == end
            &&& ideal_after(lines, ctx, init, k0 + dk) == Some(vend)
            &&& spec_collect_trace_events(lines, ctx, init, k0 + dk) == evend
            &&& spec_state_well_formed(end)
            &&& end.pc == ml.end_pc() && end.mem == view.mem && end.h.len() == pre.h.len()
            &&& vend.words == Map::<int, Cut>::empty()
            &&& end.r.len() == pre.r.len() && end.rd.len() == pre.rd.len() && end.f.len()
                == pre.f.len() && end.p.len() == pre.p.len()
            &&& end.f[ml.m_f.id as int] == Some(m_end)
            &&& ideal_reg(end, vend, ml.m_f) == Some(m_ideal_end)
            &&& m_ideal_end.wf()
            &&& Storage::F32.finite(m_end)
            &&& Storage::F32.decode(m0) <= Storage::F32.decode(m_end) <= 16real
            &&& (forall|j: int|
                lo <= j < hi && mask_kind.active(i_val, j) ==> Storage::F32.decode(
                    #[trigger] scores[j],
                ) <= Storage::F32.decode(m_end))
            &&& (Storage::F32.decode(m_end) == Storage::F32.decode(m0) || exists|j: int|
                lo <= j < hi && mask_kind.active(i_val, j) && Storage::F32.decode(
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
            &&& view.all_reads_valid(evend)
        }),
    decreases hi - lo,
{
    hide(spec_step);
    hide(spec_trace_state_after);
    hide(spec_collect_trace_events);
    hide(ideal_after);
    hide(next_prefix);
    hide(spec_state_well_formed);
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
        lemma_header_exit(lines, ctx, cl, init, k0, pre, v0, ev0, hi, hi);
        let post = spec_with_pc(spec_set_p(pre, ml.loop_p.id, false), ml.end_pc());
        (4, post, v0, ev0, m0, m_ideal0)
    } else {
        let (d1, mid, vmid, evmid, m1, mi1) = lemma_exec_max_iter(
            lines,
            ctx,
            init,
            view,
            ml,
            mask_kind,
            q_row,
            kv_head,
            i_val,
            lo,
            hi,
            m0,
            m_ideal0,
            k0,
            pre,
            v0,
            ev0,
        );
        let (d2, end, vend, evend, m_end, mi_end) = lemma_exec_max_loop(
            lines,
            ctx,
            init,
            view,
            ml,
            mask_kind,
            q_row,
            kv_head,
            i_val,
            lo + 1,
            hi,
            m1,
            mi1,
            k0 + d1,
            mid,
            vmid,
            evmid,
        );
        (d1 + d2, end, vend, evend, m_end, mi_end)
    }
}

} // verus!
