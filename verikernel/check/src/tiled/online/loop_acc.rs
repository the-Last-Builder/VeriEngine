//! O(1) inductive execution proof for `AccLoopProg` (weighted accumulation loop
//! over `lo..hi` against a fixed running maximum `m_f`, advancing `online_acc_inv`
//! and exact `weighted::Samples::fold` ideal values), threaded through
//! `OnlineStepCtx`, `OnlineRowCtx`, `AccState`, and opaque `online_trace_at`.
use super::dot_match::*;
use super::err_online::*;
use super::err_step::*;
pub use super::loop_acc_match::*;
use super::loop_acc_weight::*;
use super::loop_max::*;
use super::spec_types::*;
use super::steps::*;
use super::steps_mem::*;
use crate::model_proofs::hardware::scalar::*;
use crate::tiled::ctx::*;
use verikernel_model::counted_loop::*;
use verikernel_model::hardware::scalar::inner_product::scale;
use verikernel_model::hardware::scalar::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::machine::*;
use verikernel_model::operational::*;
use verikernel_model::scalar::*;
use verimath_check::model_proofs::analysis::weighted::*;
use verimath_check::model_proofs::analysis::*;
use verimath_model::analysis::exponential::weighted::*;
use verimath_model::analysis::Cut;
use verimath_model::opspec::Storage;
use vstd::prelude::*;

verus! {

proof fn lemma_exec_acc_iter(
    oc: OnlineStepCtx,
    al: AccLoopProg,
    rc: OnlineRowCtx,
    t_max: u32,
    j_val: int,
    hi: int,
    acc: AccState,
    tr0: OnlineTraceAt,
) -> (out: (OnlineTraceAt, int, int))
    requires
        acc_iter_pre(oc, al, rc, j_val, hi, acc, tr0),
        0 <= acc.t <= t_max as int <= 64,
        online_acc_inv(
            oc.ctx.target_arch,
            oc.view.seq_len as int,
            t_max,
            view_samples(oc.view, rc.q_row, rc.kv_head, rc.mask_kind, rc.i_val, rc.comp),
            acc.t,
            j_val,
            acc.m_word,
            acc.num,
            acc.mass,
            acc.mg,
        ),
        ({
            let fj = view_samples(
                oc.view,
                rc.q_row,
                rc.kv_head,
                rc.mask_kind,
                rc.i_val,
                rc.comp,
            ).fold(0, j_val, acc.m_ideal);
            ideal_reg(tr0.st, tr0.iv, al.num_f) == Some(fj.numerator) && ideal_reg(
                tr0.st,
                tr0.iv,
                al.mass_f,
            ) == Some(fj.mass)
        }),
    ensures
        ({
            let (tr_end, num1, mass1) = out;
            let pre = tr0.st;
            let v0 = tr0.iv;
            let end = tr_end.st;
            let vend = tr_end.iv;
            let evend = tr_end.ev;
            let xs = view_samples(oc.view, rc.q_row, rc.kv_head, rc.mask_kind, rc.i_val, rc.comp);
            let scores = view_scores(oc.view, oc.ctx.target_arch, rc.q_row, rc.kv_head);
            let fj1 = xs.fold(0, j_val + 1, acc.m_ideal);
            &&& oc.trace_at(tr_end)
            &&& end.pc == al.start_pc as nat && end.mem == oc.view.mem && end.h.len() == pre.h.len()
            &&& vend.words == Map::<int, Cut>::empty()
            &&& end.r.len() == pre.r.len() && end.rd.len() == pre.rd.len() && end.f.len()
                == pre.f.len() && end.p.len() == pre.p.len()
            &&& end.r[al.j_r.id as int] == Some(j_val + 1)
            &&& end.f[al.m_f.id as int] == Some(acc.m_word)
            &&& end.f[al.num_f.id as int] == Some(num1)
            &&& end.f[al.mass_f.id as int] == Some(mass1)
            &&& ideal_reg(end, vend, al.m_f) == Some(acc.m_ideal)
            &&& ideal_reg(end, vend, al.num_f) == Some(fj1.numerator)
            &&& ideal_reg(end, vend, al.mass_f) == Some(fj1.mass)
            &&& online_acc_inv(
                oc.ctx.target_arch,
                oc.view.seq_len as int,
                t_max,
                xs,
                acc.t,
                j_val + 1,
                acc.m_word,
                num1,
                mass1,
                acc.mg || (rc.mask_kind.active(rc.i_val, j_val) && Storage::F32.decode(
                    scores[j_val],
                ) == Storage::F32.decode(acc.m_word)),
            )
            &&& (forall|id: int|
                0 <= id < pre.r.len() && !al.clobbers_r(id as u32) ==> end.r[id] == pre.r[id])
            &&& (forall|id: int|
                0 <= id < pre.rd.len() && !al.clobbers_rd(id as u32) ==> end.rd[id] == pre.rd[id])
            &&& (forall|id: int|
                0 <= id < pre.f.len() && !al.clobbers_f(id as u32) ==> end.f[id] == pre.f[id])
            &&& (forall|id: int|
                0 <= id < pre.p.len() && !al.clobbers_p(id as u32) ==> end.p[id] == pre.p[id])
            &&& (forall|id: u32|
                !al.clobbers_f(id) ==> #[trigger] vend.regs.get(id) == v0.regs.get(id))
            &&& oc.view.all_reads_valid(evend)
        }),
{
    hide(ideal_transfer);
    hide(add_rn_f32);
    hide(fma_rn_f32);
    let view = oc.view;
    let ec = oc.exec();
    let arch = oc.ctx.target_arch;
    let pc = al.start_pc as nat;
    let w_pc = al.w_pc();
    let cl = CountedLoop {
        header: pc,
        latch: w_pc + 2,
        label: al.l_head,
        iv: al.j_r,
        limit: al.end_r,
        cond_pred: al.loop_p,
        step: 1,
    };
    assert(0 < view.seq_len <= 65536) by {
        reveal(ThreadMemView::valid);
    }
    reveal(AccLoopProg::valid_in);
    reveal(view_samples);
    let (tr11, v_bits, ww, wi) = lemma_exec_acc_iter_weight(oc, al, rc, j_val, hi, acc, tr0);
    let s11 = tr11.st;
    let v11 = tr11.iv;
    let vw = v_bits * 65536;
    let dots = view_dots(view, rc.q_row, rc.kv_head);
    let scores = view_scores(view, arch, rc.q_row, rc.kv_head);
    let active = view_active(view, rc.mask_kind, rc.i_val);
    let v_words = view_v_words(view, rc.kv_head, rc.comp);
    let xs = view_samples(view, rc.q_row, rc.kv_head, rc.mask_kind, rc.i_val, rc.comp);
    let act = active[j_val];
    lemma_view_row_ready(view, arch, rc.mask_kind, rc.q_row, rc.kv_head, rc.i_val, rc.comp);

    let rv = view_row_vecs(
        view,
        arch,
        t_max,
        rc.mask_kind,
        rc.q_row,
        rc.kv_head,
        rc.i_val,
        rc.comp,
    );
    lemma_online_key_step(rv, acc.t, j_val, acc.m_word, acc.num, acc.mass, ww, acc.mg);
    lemma_f32_ops_comm(arch, ww, vw, acc.num);
    lemma_f32_ops_comm(arch, acc.mass, ww, 0);
    lemma_widen_value(v_bits);
    assert(xs.wf()) by {
        assert forall|j: int| 0 <= j < view.seq_len as int implies (#[trigger] xs.scores[j]).wf()
            && xs.values[j].wf() by {
            assert(scale::scaled(dots[j], scores[j]));
            lemma_point(Storage::F32.decode(v_words[j]));
        }
    }
    lemma_fold(xs, 0, j_val, acc.m_ideal);
    lemma_term(xs, j_val, acc.m_ideal);
    let fj = xs.fold(0, j_val, acc.m_ideal);
    let fj1 = xs.fold(0, j_val + 1, acc.m_ideal);
    let v_cut = Cut::point(Storage::Bf16.decode(v_bits));
    assert(wi.mul(v_cut).add(fj.numerator) == fj1.numerator && v_cut.mul(wi).add(fj.numerator)
        == fj1.numerator && fj.mass.add(wi) == fj1.mass && wi.add(fj.mass) == fj1.mass) by {
        lemma_point(0real);
        lemma_point(Storage::Bf16.decode(v_bits));
        if act {
            assert(scale::scaled(dots[j_val], scores[j_val]));
            addition::lemma_sub(scale::ideal(dots[j_val]), acc.m_ideal);
            verimath_check::model_proofs::analysis::exponential::lemma_exp(
                scale::ideal(dots[j_val]).sub(acc.m_ideal),
            );
            ring::lemma_mul(wi, v_cut);
            addition::lemma_add(fj.mass, wi);
            addition::lemma_add(fj.numerator, wi.mul(v_cut));
        } else {
            ring::lemma_mul_zero(v_cut);
            ring::lemma_mul(Cut::point(0real), v_cut);
            addition::lemma_add_zero(fj.numerator);
            addition::lemma_add(Cut::point(0real), fj.numerator);
            addition::lemma_add_zero(fj.mass);
            addition::lemma_add(Cut::point(0real), fj.mass);
        }
    }

    let fma_inst = oc.lines[w_pc as int]->Inst_inst;
    let fma_res = fma_rn_f32(arch, ww, vw, acc.num);
    assert(spec_scalar_result(fma_inst, arch, s11) == Ok(fma_res)) by {
        reveal(spec_scalar_result);
    }
    assert(ideal_transfer(fma_inst, s11, v11) == Some(
        write_ideal_reg(v11, al.num_f, Some(fj1.numerator)),
    )) by {
        reveal(ideal_transfer);
    }
    let tr12 = lemma_step_scalar_arith(ec, tr11, fma_inst, al.num_f, fma_res, fj1.numerator);
    let num1 = spec_scalar_word(fma_inst, oc.ctx, s11)->Ok_0;
    let s12 = tr12.st;
    let v12 = tr12.iv;

    let add_inst = oc.lines[w_pc as int + 1]->Inst_inst;
    let add_res = add_rn_f32(arch, acc.mass, ww);
    assert(spec_scalar_result(add_inst, arch, s12) == Ok(add_res)) by {
        reveal(spec_scalar_result);
    }
    assert(ideal_transfer(add_inst, s12, v12) == Some(
        write_ideal_reg(v12, al.mass_f, Some(fj1.mass)),
    )) by {
        reveal(ideal_transfer);
    }
    let tr13 = lemma_step_scalar_arith(ec, tr12, add_inst, al.mass_f, add_res, fj1.mass);
    let mass1 = spec_scalar_word(add_inst, oc.ctx, s12)->Ok_0;
    let tr14 = lemma_latch_back(ec, cl, tr13, j_val, hi);
    assert forall|id: u32| !al.clobbers_f(id) implies #[trigger] tr14.iv.regs.get(id)
        == tr0.iv.regs.get(id) by {
        assert(v11.regs.get(id) == tr0.iv.regs.get(id));
        assert(v12.regs.get(id) == v11.regs.get(id));
    }
    (tr14, num1, mass1)
}

/// O(1) inductive execution of `AccLoopProg` over `lo..hi` (including loop exit).
pub(super) proof fn lemma_exec_acc_loop(
    oc: OnlineStepCtx,
    al: AccLoopProg,
    rc: OnlineRowCtx,
    t_max: u32,
    lo: int,
    hi: int,
    acc: AccState,
    tr0: OnlineTraceAt,
) -> (out: (OnlineTraceAt, int, int, bool))
    requires
        spec_labels_unique(oc.lines),
        al.valid_in(oc.lines, rc.mask_kind),
        oc.view.valid(),
        rc.in_bounds(oc.view),
        0 <= acc.t <= t_max as int <= 64,
        0 <= lo <= hi <= oc.view.seq_len as int,
        Storage::F32.finite(acc.m_word) && -16real <= Storage::F32.decode(acc.m_word) <= 16real,
        forall|j: int|
            lo <= j < hi && rc.mask_kind.active(rc.i_val, j) ==> Storage::F32.decode(
                #[trigger] view_scores(oc.view, oc.ctx.target_arch, rc.q_row, rc.kv_head)[j],
            ) <= Storage::F32.decode(acc.m_word),
        acc.m_ideal.wf(),
        online_acc_inv(
            oc.ctx.target_arch,
            oc.view.seq_len as int,
            t_max,
            view_samples(oc.view, rc.q_row, rc.kv_head, rc.mask_kind, rc.i_val, rc.comp),
            acc.t,
            lo,
            acc.m_word,
            acc.num,
            acc.mass,
            acc.mg,
        ),
        oc.trace_at(tr0),
        tr0.st.pc == al.start_pc as nat && tr0.st.mem == oc.view.mem,
        tr0.iv.words == Map::<int, Cut>::empty(),
        al.j_r.id < tr0.st.r.len() && al.end_r.id < tr0.st.r.len() && al.dot.row_r.id
            < tr0.st.r.len() && al.dot.d_r.id < tr0.st.r.len() && al.dot.width_r.id < tr0.st.r.len()
            && al.dot.i_r.id < tr0.st.r.len(),
        al.v_ptr_rd.id < tr0.st.rd.len() && al.comp_rd.id < tr0.st.rd.len() && al.v_bytes_rd.id
            < tr0.st.rd.len() && al.v_row_rd.id < tr0.st.rd.len() && al.v_addr_rd.id
            < tr0.st.rd.len() && al.dot.k_ptr_rd.id < tr0.st.rd.len() && al.dot.q_row_rd.id
            < tr0.st.rd.len() && al.dot.k_bytes_rd.id < tr0.st.rd.len() && al.dot.k_row_rd.id
            < tr0.st.rd.len() && al.dot.off_rd.id < tr0.st.rd.len() && al.dot.q_addr_rd.id
            < tr0.st.rd.len() && al.dot.k_addr_rd.id < tr0.st.rd.len(),
        al.m_f.id < tr0.st.f.len() && al.num_f.id < tr0.st.f.len() && al.mass_f.id < tr0.st.f.len()
            && al.v_f.id < tr0.st.f.len() && al.diff_f.id < tr0.st.f.len() && al.arg_f.id
            < tr0.st.f.len() && al.exp_f.id < tr0.st.f.len() && al.dot.dot_f.id < tr0.st.f.len()
            && al.dot.q_f.id < tr0.st.f.len() && al.dot.k_f.id < tr0.st.f.len() && al.dot.score_f.id
            < tr0.st.f.len(),
        al.v_tmp_h.id < tr0.st.h.len() && al.dot.q_tmp_h.id < tr0.st.h.len() && al.dot.k_tmp_h.id
            < tr0.st.h.len(),
        al.loop_p.id < tr0.st.p.len() && al.dot.loop_p.id < tr0.st.p.len(),
        match al.selp_present {
            Some(sf) => sf.id < tr0.st.f.len(),
            None => true,
        },
        match al.selp_zero {
            Some(sf) => sf.id < tr0.st.f.len(),
            None => true,
        },
        match al.dot.mask {
            MaskProg::Full => true,
            MaskProg::CausalGt { mask_p } | MaskProg::CausalLt { mask_p } => mask_p.id
                < tr0.st.p.len(),
            MaskProg::WindowGe { tmp_r, mask_p, .. } | MaskProg::WindowGt { tmp_r, mask_p, .. } => {
                tmp_r.id < tr0.st.r.len() && mask_p.id < tr0.st.p.len()
            },
        },
        match al.dot.key_row_calc {
            KeyRowCalc::Mad { kv_head_r, seq_op } => kv_head_r.id < tr0.st.r.len()
                && tr0.st.r[kv_head_r.id as int] == Some(rc.kv_head) && seq_op.holds(
                tr0.st,
                oc.view.seq_len as int,
            ),
            KeyRowCalc::Add { kv_base_r } => kv_base_r.id < tr0.st.r.len()
                && tr0.st.r[kv_base_r.id as int] == Some(rc.kv_head * (oc.view.seq_len as int)),
        },
        tr0.st.r[al.j_r.id as int] == Some(lo),
        tr0.st.r[al.end_r.id as int] == Some(hi),
        tr0.st.r[al.dot.width_r.id as int] == Some(128),
        tr0.st.r[al.dot.i_r.id as int] == Some(rc.i_val),
        tr0.st.rd[al.dot.k_ptr_rd.id as int] == Some(oc.view.k_base),
        tr0.st.rd[al.dot.q_row_rd.id as int] == Some(oc.view.q_base + 2 * (rc.q_row * 128)),
        tr0.st.rd[al.v_ptr_rd.id as int] == Some(oc.view.v_base),
        tr0.st.rd[al.comp_rd.id as int] == Some(rc.comp * 2),
        tr0.st.f[al.m_f.id as int] == Some(acc.m_word),
        tr0.st.f[al.num_f.id as int] == Some(acc.num),
        tr0.st.f[al.mass_f.id as int] == Some(acc.mass),
        ideal_reg(tr0.st, tr0.iv, al.m_f) == Some(acc.m_ideal),
        ({
            let fl = view_samples(
                oc.view,
                rc.q_row,
                rc.kv_head,
                rc.mask_kind,
                rc.i_val,
                rc.comp,
            ).fold(0, lo, acc.m_ideal);
            ideal_reg(tr0.st, tr0.iv, al.num_f) == Some(fl.numerator) && ideal_reg(
                tr0.st,
                tr0.iv,
                al.mass_f,
            ) == Some(fl.mass)
        }),
        oc.view.all_reads_valid(tr0.ev),
    ensures
        ({
            let (tr_end, num_end, mass_end, mg_end) = out;
            let pre = tr0.st;
            let v0 = tr0.iv;
            let end = tr_end.st;
            let vend = tr_end.iv;
            let evend = tr_end.ev;
            let xs = view_samples(oc.view, rc.q_row, rc.kv_head, rc.mask_kind, rc.i_val, rc.comp);
            let scores = view_scores(oc.view, oc.ctx.target_arch, rc.q_row, rc.kv_head);
            let fh = xs.fold(0, hi, acc.m_ideal);
            &&& oc.trace_at(tr_end)
            &&& end.pc == al.end_pc() && end.mem == oc.view.mem && end.h.len() == pre.h.len()
            &&& vend.words == Map::<int, Cut>::empty()
            &&& end.r.len() == pre.r.len() && end.rd.len() == pre.rd.len() && end.f.len()
                == pre.f.len() && end.p.len() == pre.p.len()
            &&& end.f[al.m_f.id as int] == Some(acc.m_word)
            &&& end.f[al.num_f.id as int] == Some(num_end)
            &&& end.f[al.mass_f.id as int] == Some(mass_end)
            &&& ideal_reg(end, vend, al.m_f) == Some(acc.m_ideal)
            &&& ideal_reg(end, vend, al.num_f) == Some(fh.numerator)
            &&& ideal_reg(end, vend, al.mass_f) == Some(fh.mass)
            &&& mg_end == (acc.mg || exists|j: int|
                lo <= j < hi && rc.mask_kind.active(rc.i_val, j) && Storage::F32.decode(
                    #[trigger] scores[j],
                ) == Storage::F32.decode(acc.m_word))
            &&& online_acc_inv(
                oc.ctx.target_arch,
                oc.view.seq_len as int,
                t_max,
                xs,
                acc.t,
                hi,
                acc.m_word,
                num_end,
                mass_end,
                mg_end,
            )
            &&& (forall|id: int|
                0 <= id < pre.r.len() && !al.clobbers_r(id as u32) ==> end.r[id] == pre.r[id])
            &&& (forall|id: int|
                0 <= id < pre.rd.len() && !al.clobbers_rd(id as u32) ==> end.rd[id] == pre.rd[id])
            &&& (forall|id: int|
                0 <= id < pre.f.len() && !al.clobbers_f(id as u32) ==> end.f[id] == pre.f[id])
            &&& (forall|id: int|
                0 <= id < pre.p.len() && !al.clobbers_p(id as u32) ==> end.p[id] == pre.p[id])
            &&& (forall|id: u32|
                !al.clobbers_f(id) ==> #[trigger] vend.regs.get(id) == v0.regs.get(id))
            &&& oc.view.all_reads_valid(evend)
        }),
    decreases hi - lo,
{
    reveal(AccLoopProg::valid_in);
    let pc = al.start_pc as nat;
    let cl = CountedLoop {
        header: pc,
        latch: al.w_pc() + 2,
        label: al.l_head,
        iv: al.j_r,
        limit: al.end_r,
        cond_pred: al.loop_p,
        step: 1,
    };
    if lo == hi {
        let tr_exit = lemma_header_exit(oc.exec(), cl, tr0, hi, hi);
        (tr_exit, acc.num, acc.mass, acc.mg)
    } else {
        let (tr_mid, n1, m1) = lemma_exec_acc_iter(oc, al, rc, t_max, lo, hi, acc, tr0);
        let scores = view_scores(oc.view, oc.ctx.target_arch, rc.q_row, rc.kv_head);
        let mg1 = acc.mg || (rc.mask_kind.active(rc.i_val, lo) && Storage::F32.decode(scores[lo])
            == Storage::F32.decode(acc.m_word));
        let acc1 = AccState { num: n1, mass: m1, mg: mg1, ..acc };
        lemma_exec_acc_loop(oc, al, rc, t_max, lo + 1, hi, acc1, tr_mid)
    }
}

} // verus!
