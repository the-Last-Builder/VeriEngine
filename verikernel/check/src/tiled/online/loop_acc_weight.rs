//! First half of one `AccLoopProg` iteration: dot-product score, V-entry load,
//! mask selection, and `ex2.approx.ftz` weight computation (`start_pc -> w_pc`),
//! threaded through `OnlineStepCtx`, `OnlineRowCtx`, `AccState`, and `OnlineTraceAt`.
use super::dot::*;
use super::dot_match::*;
use super::err_exp::*;
use super::loop_acc_match::*;
use super::loop_max::*;
use super::spec_types::*;
use super::steps::*;
use super::steps_mem::*;
use crate::model_proofs::ideal::sfu::*;
use crate::tiled::ctx::*;
use verikernel_model::counted_loop::*;
use verikernel_model::hardware::scalar::inner_product::scale;
use verikernel_model::hardware::scalar::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::machine::*;
use verikernel_model::operational::*;
use verikernel_model::scalar::*;
use verimath_model::analysis::*;
use verimath_model::opspec::Storage;
use vstd::prelude::*;

verus! {

pub(super) open spec fn acc_iter_pre(
    oc: OnlineStepCtx,
    al: AccLoopProg,
    rc: OnlineRowCtx,
    j_val: int,
    hi: int,
    acc: AccState,
    tr0: OnlineTraceAt,
) -> bool {
    let view = oc.view;
    let pre = tr0.st;
    let v0 = tr0.iv;
    &&& spec_labels_unique(oc.lines)
    &&& al.valid_in(oc.lines, rc.mask_kind)
    &&& view.valid()
    &&& rc.in_bounds(view)
    &&& 0 <= j_val < hi <= view.seq_len as int
    &&& Storage::F32.finite(acc.m_word) && -16real <= Storage::F32.decode(acc.m_word) <= 16real
    &&& (rc.mask_kind.active(rc.i_val, j_val) ==> Storage::F32.decode(
        view_scores(view, oc.ctx.target_arch, rc.q_row, rc.kv_head)[j_val],
    ) <= Storage::F32.decode(acc.m_word))
    &&& acc.m_ideal.wf()
    &&& oc.trace_at(tr0)
    &&& pre.pc == al.start_pc as nat && pre.mem == view.mem
    &&& v0.words == Map::<int, Cut>::empty()
    &&& al.j_r.id < pre.r.len() && al.end_r.id < pre.r.len() && al.dot.row_r.id < pre.r.len()
        && al.dot.d_r.id < pre.r.len() && al.dot.width_r.id < pre.r.len() && al.dot.i_r.id
        < pre.r.len()
    &&& al.v_ptr_rd.id < pre.rd.len() && al.comp_rd.id < pre.rd.len() && al.v_bytes_rd.id
        < pre.rd.len() && al.v_row_rd.id < pre.rd.len() && al.v_addr_rd.id < pre.rd.len()
        && al.dot.k_ptr_rd.id < pre.rd.len() && al.dot.q_row_rd.id < pre.rd.len()
        && al.dot.k_bytes_rd.id < pre.rd.len() && al.dot.k_row_rd.id < pre.rd.len()
        && al.dot.off_rd.id < pre.rd.len() && al.dot.q_addr_rd.id < pre.rd.len()
        && al.dot.k_addr_rd.id < pre.rd.len()
    &&& al.m_f.id < pre.f.len() && al.num_f.id < pre.f.len() && al.mass_f.id < pre.f.len()
        && al.v_f.id < pre.f.len() && al.diff_f.id < pre.f.len() && al.arg_f.id < pre.f.len()
        && al.exp_f.id < pre.f.len() && al.dot.dot_f.id < pre.f.len() && al.dot.q_f.id < pre.f.len()
        && al.dot.k_f.id < pre.f.len() && al.dot.score_f.id < pre.f.len()
    &&& al.v_tmp_h.id < pre.h.len() && al.dot.q_tmp_h.id < pre.h.len() && al.dot.k_tmp_h.id
        < pre.h.len()
    &&& al.loop_p.id < pre.p.len() && al.dot.loop_p.id < pre.p.len()
    &&& match al.selp_present {
        Some(sf) => sf.id < pre.f.len(),
        None => true,
    }
    &&& match al.selp_zero {
        Some(sf) => sf.id < pre.f.len(),
        None => true,
    }
    &&& match al.dot.mask {
        MaskProg::Full => true,
        MaskProg::CausalGt { mask_p } | MaskProg::CausalLt { mask_p } => mask_p.id < pre.p.len(),
        MaskProg::WindowGe { tmp_r, mask_p, .. } | MaskProg::WindowGt { tmp_r, mask_p, .. } => {
            tmp_r.id < pre.r.len() && mask_p.id < pre.p.len()
        },
    }
    &&& match al.dot.key_row_calc {
        KeyRowCalc::Mad { kv_head_r, seq_op } => kv_head_r.id < pre.r.len()
            && pre.r[kv_head_r.id as int] == Some(rc.kv_head) && seq_op.holds(
            pre,
            view.seq_len as int,
        ),
        KeyRowCalc::Add { kv_base_r } => kv_base_r.id < pre.r.len() && pre.r[kv_base_r.id as int]
            == Some(rc.kv_head * (view.seq_len as int)),
    }
    &&& pre.r[al.j_r.id as int] == Some(j_val)
    &&& pre.r[al.end_r.id as int] == Some(hi)
    &&& pre.r[al.dot.width_r.id as int] == Some(128)
    &&& pre.r[al.dot.i_r.id as int] == Some(rc.i_val)
    &&& pre.rd[al.dot.k_ptr_rd.id as int] == Some(view.k_base)
    &&& pre.rd[al.dot.q_row_rd.id as int] == Some(view.q_base + 2 * (rc.q_row * 128))
    &&& pre.rd[al.v_ptr_rd.id as int] == Some(view.v_base)
    &&& pre.rd[al.comp_rd.id as int] == Some(rc.comp * 2)
    &&& pre.f[al.m_f.id as int] == Some(acc.m_word)
    &&& pre.f[al.num_f.id as int] == Some(acc.num)
    &&& pre.f[al.mass_f.id as int] == Some(acc.mass)
    &&& ideal_reg(pre, v0, al.m_f) == Some(acc.m_ideal)
    &&& view.all_reads_valid(tr0.ev)
}

proof fn lemma_exec_acc_iter_weight_exp(
    oc: OnlineStepCtx,
    al: AccLoopProg,
    rc: OnlineRowCtx,
    j_val: int,
    hi: int,
    acc: AccState,
    v_bits: int,
    tr6: OnlineTraceAt,
) -> (out: (OnlineTraceAt, int, Cut))
    requires
        spec_labels_unique(oc.lines),
        al.valid_in(oc.lines, rc.mask_kind),
        oc.view.valid(),
        rc.in_bounds(oc.view),
        0 <= j_val < hi <= oc.view.seq_len as int,
        Storage::F32.finite(acc.m_word) && -16real <= Storage::F32.decode(acc.m_word) <= 16real,
        rc.mask_kind.active(rc.i_val, j_val) ==> Storage::F32.decode(
            view_scores(oc.view, oc.ctx.target_arch, rc.q_row, rc.kv_head)[j_val],
        ) <= Storage::F32.decode(acc.m_word),
        acc.m_ideal.wf(),
        oc.trace_at(tr6),
        tr6.st.pc == al.dot.end_pc() + 4 && tr6.st.mem == oc.view.mem,
        tr6.iv.words == Map::<int, Cut>::empty(),
        al.j_r.id < tr6.st.r.len() && al.end_r.id < tr6.st.r.len(),
        al.m_f.id < tr6.st.f.len() && al.num_f.id < tr6.st.f.len() && al.mass_f.id < tr6.st.f.len()
            && al.v_f.id < tr6.st.f.len() && al.diff_f.id < tr6.st.f.len() && al.arg_f.id
            < tr6.st.f.len() && al.exp_f.id < tr6.st.f.len() && al.dot.score_f.id < tr6.st.f.len(),
        match al.selp_present {
            Some(sf) => sf.id < tr6.st.f.len(),
            None => true,
        },
        match al.selp_zero {
            Some(sf) => sf.id < tr6.st.f.len(),
            None => true,
        },
        match al.dot.mask {
            MaskProg::Full => rc.mask_kind.active(rc.i_val, j_val),
            MaskProg::CausalGt { mask_p }
            | MaskProg::CausalLt { mask_p }
            | MaskProg::WindowGe { mask_p, .. }
            | MaskProg::WindowGt { mask_p, .. } => mask_p.id < tr6.st.p.len()
                && tr6.st.p[mask_p.id as int] == Some(!rc.mask_kind.active(rc.i_val, j_val)),
        },
        tr6.st.r[al.j_r.id as int] == Some(j_val),
        tr6.st.r[al.end_r.id as int] == Some(hi),
        tr6.st.f[al.m_f.id as int] == Some(acc.m_word),
        tr6.st.f[al.num_f.id as int] == Some(acc.num),
        tr6.st.f[al.mass_f.id as int] == Some(acc.mass),
        tr6.st.f[al.v_f.id as int] == Some(v_bits * 65536),
        tr6.st.f[al.dot.score_f.id as int] == Some(
            view_scores(oc.view, oc.ctx.target_arch, rc.q_row, rc.kv_head)[j_val],
        ),
        ideal_reg(tr6.st, tr6.iv, al.m_f) == Some(acc.m_ideal),
        ideal_reg(tr6.st, tr6.iv, al.dot.score_f) == Some(
            scale::ideal(view_dots(oc.view, rc.q_row, rc.kv_head)[j_val]),
        ),
        tr6.iv.regs.get(al.v_f.id) == None,
    ensures
        ({
            let (tr11, ww, wi) = out;
            let s6 = tr6.st;
            let v6 = tr6.iv;
            let s11 = tr11.st;
            let v11 = tr11.iv;
            let w_f = match al.selp_zero {
                Some(sf) => sf,
                None => al.exp_f,
            };
            let dot = view_dots(oc.view, rc.q_row, rc.kv_head)[j_val];
            let sc = view_scores(oc.view, oc.ctx.target_arch, rc.q_row, rc.kv_head)[j_val];
            let act = rc.mask_kind.active(rc.i_val, j_val);
            &&& oc.trace_at(tr11)
            &&& tr11.ev == tr6.ev
            &&& s11.pc == al.w_pc() && s11.mem == oc.view.mem && s11.h.len() == s6.h.len()
            &&& v11.words == Map::<int, Cut>::empty()
            &&& s11.r.len() == s6.r.len() && s11.rd.len() == s6.rd.len() && s11.f.len()
                == s6.f.len() && s11.p.len() == s6.p.len()
            &&& s11.r == s6.r && s11.rd == s6.rd && s11.p == s6.p && s11.h == s6.h
            &&& s11.f[al.m_f.id as int] == Some(acc.m_word)
            &&& s11.f[al.num_f.id as int] == Some(acc.num)
            &&& s11.f[al.mass_f.id as int] == Some(acc.mass)
            &&& s11.f[al.v_f.id as int] == Some(v_bits * 65536)
            &&& s11.f[w_f.id as int] == Some(ww)
            &&& ideal_reg(s11, v11, al.m_f) == Some(acc.m_ideal)
            &&& ideal_reg(s11, v11, al.num_f) == ideal_reg(s6, v6, al.num_f)
            &&& ideal_reg(s11, v11, al.mass_f) == ideal_reg(s6, v6, al.mass_f)
            &&& v11.regs.get(al.v_f.id) == None
            &&& ideal_reg(s11, v11, w_f) == Some(wi)
            &&& (act ==> {
                let e = scale::ideal(dot).sub(Cut::point(Storage::F32.decode(acc.m_word))).exp();
                &&& wi == scale::ideal(dot).sub(acc.m_ideal).exp()
                &&& Storage::F32.finite(ww)
                &&& 0real <= Storage::F32.decode(ww) <= 129real / 128real
                &&& (Storage::F32.decode(sc) == Storage::F32.decode(acc.m_word) ==> ww
                    == 0x3f80_0000 && Storage::F32.decode(ww) == 1real)
                &&& Cut::point(Storage::F32.decode(ww)).sub(e).abs().le(
                    Cut::point((3real / 1024real) * Storage::F32.decode(ww) + 1real / 4194304real),
                )
            })
            &&& (!act ==> ww == 0 && wi == Cut::point(0real))
            &&& (forall|id: int|
                0 <= id < s6.f.len() && !al.clobbers_f(id as u32) ==> s11.f[id] == s6.f[id])
            &&& (forall|id: u32|
                !al.clobbers_f(id) ==> #[trigger] v11.regs.get(id) == v6.regs.get(id))
        }),
{
    hide(ideal_transfer);
    hide(sub_rn_f32);
    hide(mul_rn_f32);
    hide(ex2_approx_ftz_f32);
    reveal(AccLoopProg::valid_in);
    let view = oc.view;
    let ec = oc.exec();
    let arch = oc.ctx.target_arch;
    let p_pc = al.dot.end_pc() + 4;
    let sub_pc = p_pc + (if al.masked() {
        1nat
    } else {
        0nat
    });
    let dots = view_dots(view, rc.q_row, rc.kv_head);
    let scores = view_scores(view, arch, rc.q_row, rc.kv_head);
    let active = view_active(view, rc.mask_kind, rc.i_val);
    lemma_view_row_ready(view, arch, rc.mask_kind, rc.q_row, rc.kv_head, rc.i_val, rc.comp);
    let sc = scores[j_val];
    let sc_ideal = scale::ideal(dots[j_val]);
    let act = active[j_val];
    assert(scale::scaled(dots[j_val], sc));
    let (tr7, pres_w, pres_i) = match al.selp_present {
        Some(sp) => {
            let mp = al.dot.mask.mask_pred()->Some_0;
            let tr_s = lemma_step_selp_reg(
                ec,
                tr6,
                sp,
                al.m_f,
                al.dot.score_f,
                mp,
                !act,
                acc.m_word,
                sc,
                acc.m_ideal,
                sc_ideal,
            );
            let pw = if !act {
                acc.m_word
            } else {
                sc
            };
            let pi = if !act {
                acc.m_ideal
            } else {
                sc_ideal
            };
            (tr_s, pw, pi)
        },
        None => (tr6, sc, sc_ideal),
    };
    let s7 = tr7.st;
    let v7 = tr7.iv;
    let (dw, aw) = if act {
        lemma_weight_error_at_max(arch, acc.m_word, dots[j_val], sc)
    } else {
        lemma_rescale_factor_error(arch, acc.m_word, acc.m_word)
    };
    let sub_inst = oc.lines[sub_pc as int]->Inst_inst;
    let sub_res = sub_rn_f32(arch, pres_w, acc.m_word);
    assert(sub_res.allows(dw));
    assert(spec_scalar_result(sub_inst, arch, s7) == Ok(sub_res)) by {
        reveal(spec_scalar_result);
    }
    let diff_cut = pres_i.sub(acc.m_ideal);
    assert(ideal_transfer(sub_inst, s7, v7) == Some(write_ideal_reg(v7, al.diff_f, Some(diff_cut))))
        by {
        reveal(ideal_transfer);
    }
    let tr8 = lemma_step_scalar_arith(ec, tr7, sub_inst, al.diff_f, sub_res, diff_cut);
    assert(spec_scalar_word(sub_inst, oc.ctx, s7)->Ok_0 == dw);
    let s8 = tr8.st;
    let v8 = tr8.iv;
    assert(Storage::F32.finite(0x3fb8_aa3b)) by {
        reveal(vstd::arithmetic::power::pow);
        assert(Storage::F32.finite(0x3fb8_aa3b)) by (compute);
    }
    let mul_inst = oc.lines[sub_pc as int + 1]->Inst_inst;
    let mul_res = mul_rn_f32(arch, dw, 0x3fb8_aa3b);
    assert(mul_res.allows(aw));
    assert(spec_scalar_result(mul_inst, arch, s8) == Ok(mul_res)) by {
        reveal(spec_scalar_result);
    }
    let s9_exp = spec_with_pc(
        ThreadState { scalar_ordinal: s8.scalar_ordinal + 1, ..spec_set_f(s8, al.arg_f.id, aw) },
        sub_pc + 2,
    );
    lemma_scaled_exponent(
        s8,
        s9_exp,
        v8,
        al.diff_f,
        al.arg_f,
        al.exp_f,
        0x3fb8_aa3b,
        pres_i,
        acc.m_ideal,
    );
    let arg_cut = diff_cut.mul(Constant::InvLog { n: 2 }.exact());
    let tr9 = lemma_step_scalar_arith(ec, tr8, mul_inst, al.arg_f, mul_res, arg_cut);
    assert(spec_scalar_word(mul_inst, oc.ctx, s8)->Ok_0 == aw);
    let s9 = tr9.st;
    let v9 = tr9.iv;
    let ex2_inst = oc.lines[sub_pc as int + 2]->Inst_inst;
    let ex2_res = ex2_approx_ftz_f32(arch, aw);
    assert(spec_scalar_result(ex2_inst, arch, s9) == Ok(ex2_res)) by {
        reveal(spec_scalar_result);
    }
    let exp_cut = diff_cut.exp();
    let tr10 = lemma_step_scalar_arith(ec, tr9, ex2_inst, al.exp_f, ex2_res, exp_cut);
    let ew = spec_scalar_word(ex2_inst, oc.ctx, s9)->Ok_0;
    let v10 = tr10.iv;
    let (tr11, ww, wi) = match al.selp_zero {
        Some(sz) => {
            let mp = al.dot.mask.mask_pred()->Some_0;
            let tr_z = lemma_step_selp_zero(ec, tr10, sz, al.exp_f, mp, !act, ew, exp_cut);
            let w_out = if !act {
                0int
            } else {
                ew
            };
            let wi_out = if !act {
                Cut::point(0real)
            } else {
                exp_cut
            };
            (tr_z, w_out, wi_out)
        },
        None => (tr10, ew, exp_cut),
    };
    let v11 = tr11.iv;
    assert forall|id: u32| !al.clobbers_f(id) implies #[trigger] v11.regs.get(id)
        == tr6.iv.regs.get(id) by {
        assert(v7.regs.get(id) == tr6.iv.regs.get(id));
        assert(v8.regs.get(id) == v7.regs.get(id));
        assert(v9.regs.get(id) == v8.regs.get(id));
        assert(v10.regs.get(id) == v9.regs.get(id));
    }
    assert(v11.regs.get(al.num_f.id) == tr6.iv.regs.get(al.num_f.id) && v11.regs.get(al.mass_f.id)
        == tr6.iv.regs.get(al.mass_f.id) && v11.regs.get(al.m_f.id) == tr6.iv.regs.get(al.m_f.id)
        && v11.regs.get(al.v_f.id) == None) by {
        assert(v7.regs.get(al.num_f.id) == tr6.iv.regs.get(al.num_f.id));
        assert(v7.regs.get(al.mass_f.id) == tr6.iv.regs.get(al.mass_f.id));
        assert(v7.regs.get(al.m_f.id) == tr6.iv.regs.get(al.m_f.id));
        assert(v7.regs.get(al.v_f.id) == None);
        assert(v8.regs.get(al.v_f.id) == None && v9.regs.get(al.v_f.id) == None);
        assert(v10.regs.get(al.num_f.id) == v7.regs.get(al.num_f.id));
        assert(v10.regs.get(al.mass_f.id) == v7.regs.get(al.mass_f.id));
        assert(v10.regs.get(al.m_f.id) == v7.regs.get(al.m_f.id));
        assert(v10.regs.get(al.v_f.id) == None);
    }
    (tr11, ww, wi)
}

pub(super) proof fn lemma_exec_acc_iter_weight(
    oc: OnlineStepCtx,
    al: AccLoopProg,
    rc: OnlineRowCtx,
    j_val: int,
    hi: int,
    acc: AccState,
    tr0: OnlineTraceAt,
) -> (out: (OnlineTraceAt, int, int, Cut))
    requires
        acc_iter_pre(oc, al, rc, j_val, hi, acc, tr0),
    ensures
        ({
            let (tr11, v_bits, ww, wi) = out;
            let pre = tr0.st;
            let v0 = tr0.iv;
            let s11 = tr11.st;
            let v11 = tr11.iv;
            let ev6 = tr11.ev;
            let w_f = match al.selp_zero {
                Some(sf) => sf,
                None => al.exp_f,
            };
            let dot = view_dots(oc.view, rc.q_row, rc.kv_head)[j_val];
            let sc = view_scores(oc.view, oc.ctx.target_arch, rc.q_row, rc.kv_head)[j_val];
            let act = rc.mask_kind.active(rc.i_val, j_val);
            &&& oc.trace_at(tr11)
            &&& s11.pc == al.w_pc() && s11.mem == oc.view.mem && s11.h.len() == pre.h.len()
            &&& v11.words == Map::<int, Cut>::empty()
            &&& s11.r.len() == pre.r.len() && s11.rd.len() == pre.rd.len() && s11.f.len()
                == pre.f.len() && s11.p.len() == pre.p.len()
            &&& s11.r[al.j_r.id as int] == Some(j_val)
            &&& s11.r[al.end_r.id as int] == Some(hi)
            &&& s11.f[al.m_f.id as int] == Some(acc.m_word)
            &&& s11.f[al.num_f.id as int] == Some(acc.num)
            &&& s11.f[al.mass_f.id as int] == Some(acc.mass)
            &&& s11.f[al.v_f.id as int] == Some(v_bits * 65536)
            &&& s11.f[w_f.id as int] == Some(ww)
            &&& ideal_reg(s11, v11, al.m_f) == Some(acc.m_ideal)
            &&& ideal_reg(s11, v11, al.num_f) == ideal_reg(pre, v0, al.num_f)
            &&& ideal_reg(s11, v11, al.mass_f) == ideal_reg(pre, v0, al.mass_f)
            &&& ideal_reg(s11, v11, al.v_f) == Some(Cut::point(Storage::Bf16.decode(v_bits)))
            &&& ideal_reg(s11, v11, w_f) == Some(wi)
            &&& v_bits == (oc.view.v_bits)(
                (rc.kv_head * (oc.view.seq_len as int) + j_val) * 128 + rc.comp,
            )
            &&& Storage::Bf16.finite(v_bits)
            &&& (act ==> {
                let e = scale::ideal(dot).sub(Cut::point(Storage::F32.decode(acc.m_word))).exp();
                &&& wi == scale::ideal(dot).sub(acc.m_ideal).exp()
                &&& Storage::F32.finite(ww)
                &&& 0real <= Storage::F32.decode(ww) <= 129real / 128real
                &&& (Storage::F32.decode(sc) == Storage::F32.decode(acc.m_word) ==> ww
                    == 0x3f80_0000 && Storage::F32.decode(ww) == 1real)
                &&& Cut::point(Storage::F32.decode(ww)).sub(e).abs().le(
                    Cut::point((3real / 1024real) * Storage::F32.decode(ww) + 1real / 4194304real),
                )
            })
            &&& (!act ==> ww == 0 && wi == Cut::point(0real))
            &&& (forall|id: int|
                0 <= id < pre.r.len() && !al.clobbers_r(id as u32) ==> s11.r[id] == pre.r[id])
            &&& (forall|id: int|
                0 <= id < pre.rd.len() && !al.clobbers_rd(id as u32) ==> s11.rd[id] == pre.rd[id])
            &&& (forall|id: int|
                0 <= id < pre.f.len() && !al.clobbers_f(id as u32) ==> s11.f[id] == pre.f[id])
            &&& (forall|id: int|
                0 <= id < pre.p.len() && !al.clobbers_p(id as u32) ==> s11.p[id] == pre.p[id])
            &&& (forall|id: u32|
                !al.clobbers_f(id) ==> #[trigger] v11.regs.get(id) == v0.regs.get(id))
            &&& oc.view.all_reads_valid(ev6)
        }),
{
    reveal(AccLoopProg::valid_in);
    reveal(ThreadMemView::valid);
    let view = oc.view;
    let ec = oc.exec();
    let pc = al.start_pc as nat;
    let d_end = al.dot.end_pc();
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
    let tr1 = lemma_header_enter(ec, cl, tr0, j_val, hi);
    let tr2 = lemma_exec_dot_block(oc, al.dot, rc, j_val, tr1);
    let k_row = rc.kv_head * (view.seq_len as int) + j_val;
    let v_idx = k_row * 128 + rc.comp;
    let v_row_addr = view.v_base + k_row * 256;
    let v_addr = view.v_base + 2 * v_idx;
    let v_bits = (view.v_bits)(v_idx);
    assert(0 < view.seq_len <= 65536 && 0 <= k_row < (view.batch_prod * view.kv_heads
        * view.seq_len) as int && k_row < 16_777_216 && 0 <= v_idx < view.kv_elems() as int && 0
        <= v_row_addr && v_row_addr + rc.comp * 2 == v_addr && v_addr + 2 <= 18446744073709551616
        && v_addr % 2 == 0 && view.v_base <= v_addr && v_addr < view.v_base + 2 * (
    view.kv_elems() as int) && (v_addr - view.v_base) % 2 == 0 && spec_bytes_initialized(
        view.mem,
        v_addr,
        2,
    ) && Storage::Bf16.finite(v_bits) && verikernel_model::effects::element::load(
        Storage::Bf16,
        view.mem,
        v_addr,
    ) == v_bits) by {
        assert(0 <= k_row < (view.batch_prod * view.kv_heads * view.seq_len) as int && k_row
            < 16_777_216 && 0 <= v_idx < view.kv_elems() as int) by (nonlinear_arith)
            requires
                0 <= rc.kv_head < (view.batch_prod * view.kv_heads) as int,
                0 <= j_val < view.seq_len as int,
                0 <= rc.comp < 128,
                view.heads == view.kv_heads * view.per_group,
                view.per_group > 0,
                view.batch_prod * view.heads * view.seq_len <= 16_777_216,
                k_row == rc.kv_head * (view.seq_len as int) + j_val,
                v_idx == k_row * 128 + rc.comp,
                view.kv_elems() == view.batch_prod * view.kv_heads * view.seq_len * 128,
        ;
        assert(0 <= v_row_addr && v_row_addr + rc.comp * 2 == v_addr && v_addr + 2
            <= 18446744073709551616 && v_addr % 2 == 0 && (v_addr - view.v_base) % 2 == 0)
            by (nonlinear_arith)
            requires
                0 <= v_idx < view.kv_elems() as int,
                0 <= rc.comp < 128,
                v_idx == k_row * 128 + rc.comp,
                v_row_addr == view.v_base + k_row * 256,
                v_addr == view.v_base + 2 * v_idx,
                0 <= view.v_base && view.v_base % 2 == 0 && view.v_base + 2 * (
                view.kv_elems() as int) <= 18446744073709551616,
        ;
    }
    let tr3 = lemma_step_mul_wide(ec, tr2, al.v_bytes_rd, al.dot.row_r, 256, k_row);
    let vl = if al.v_add_comm {
        al.v_bytes_rd
    } else {
        al.v_ptr_rd
    };
    let vr = if al.v_add_comm {
        al.v_ptr_rd
    } else {
        al.v_bytes_rd
    };
    let vlv = if al.v_add_comm {
        k_row * 256
    } else {
        view.v_base
    };
    let vrv = if al.v_add_comm {
        view.v_base
    } else {
        k_row * 256
    };
    let tr4 = lemma_step_add_u64(ec, tr3, al.v_row_rd, vl, vr, vlv, vrv);
    let va_l = if al.v_add2_comm {
        al.comp_rd
    } else {
        al.v_row_rd
    };
    let va_r = if al.v_add2_comm {
        al.v_row_rd
    } else {
        al.comp_rd
    };
    let va_lv = if al.v_add2_comm {
        rc.comp * 2
    } else {
        v_row_addr
    };
    let va_rv = if al.v_add2_comm {
        v_row_addr
    } else {
        rc.comp * 2
    };
    let tr5 = lemma_step_add_u64(ec, tr4, al.v_addr_rd, va_l, va_r, va_lv, va_rv);
    let tr6 = lemma_step_ld_bf16(ec, tr5, al.v_f, al.v_tmp_h, al.v_addr_rd, v_addr);
    assert(view.all_reads_valid(tr6.ev)) by {
        assert(view.read_event_valid(tr6.ev.last()));
    }

    assert(!al.dot.clobbers_f(al.m_f.id));
    assert(tr2.iv.regs.get(al.m_f.id) == tr0.iv.regs.get(al.m_f.id));
    assert(tr6.iv.regs.get(al.m_f.id) == tr0.iv.regs.get(al.m_f.id) && tr6.st.f[al.m_f.id as int]
        == tr0.st.f[al.m_f.id as int]);
    assert(ideal_reg(tr6.st, tr6.iv, al.m_f) == Some(acc.m_ideal));
    assert(tr6.iv.regs.get(al.dot.score_f.id) == tr2.iv.regs.get(al.dot.score_f.id));
    assert(tr2.iv.regs.get(al.num_f.id) == tr0.iv.regs.get(al.num_f.id) && tr2.iv.regs.get(
        al.mass_f.id,
    ) == tr0.iv.regs.get(al.mass_f.id));
    assert(tr6.iv.regs.get(al.num_f.id) == tr0.iv.regs.get(al.num_f.id) && tr6.iv.regs.get(
        al.mass_f.id,
    ) == tr0.iv.regs.get(al.mass_f.id));
    let (tr11, ww, wi) = lemma_exec_acc_iter_weight_exp(oc, al, rc, j_val, hi, acc, v_bits, tr6);
    assert forall|id: u32| !al.clobbers_f(id) implies #[trigger] tr11.iv.regs.get(id)
        == tr0.iv.regs.get(id) by {
        assert(tr2.iv.regs.get(id) == tr0.iv.regs.get(id));
        assert(tr6.iv.regs.get(id) == tr2.iv.regs.get(id));
    }
    assert(tr11.iv.regs.get(al.v_f.id) == None);
    (tr11, v_bits, ww, wi)
}

} // verus!
