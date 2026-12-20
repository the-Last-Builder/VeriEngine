//! First half of one `AccLoopProg` iteration: dot-product score, V-entry load,
//! mask selection, and `ex2.approx.ftz` weight computation (`start_pc -> w_pc`).
use super::dot::*;
use super::dot_match::*;
use super::err_exp::*;
use super::loop_acc_match::*;
use super::loop_max::*;
use super::spec_types::*;
use super::steps::*;
use super::steps_mem::*;
use crate::model_proofs::ideal::sfu::*;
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
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    init: ThreadState,
    view: ThreadMemView,
    al: AccLoopProg,
    mask_kind: MaskKind,
    q_row: int,
    kv_head: int,
    i_val: int,
    comp: int,
    j_val: int,
    hi: int,
    m_word: int,
    m_ideal: Cut,
    num0: int,
    mass0: int,
    k0: nat,
    pre: ThreadState,
    v0: IdealValues,
    ev0: Seq<MemoryEvent>,
) -> bool {
    &&& spec_labels_unique(lines)
    &&& al.valid_in(lines, mask_kind)
    &&& view.valid()
    &&& mask_kind.well_formed()
    &&& 0 <= q_row < (view.batch_prod * view.heads * view.seq_len) as int
    &&& 0 <= kv_head < (view.batch_prod * view.kv_heads) as int
    &&& 0 <= i_val < view.seq_len as int && 0 <= comp < 128
    &&& 0 <= j_val < hi <= view.seq_len as int
    &&& Storage::F32.finite(m_word) && -16real <= Storage::F32.decode(m_word) <= 16real
    &&& (mask_kind.active(i_val, j_val) ==> Storage::F32.decode(
        view_scores(view, ctx.target_arch, q_row, kv_head)[j_val],
    ) <= Storage::F32.decode(m_word))
    &&& m_ideal.wf()
    &&& spec_state_well_formed(pre)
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
            && pre.r[kv_head_r.id as int] == Some(kv_head) && seq_op.holds(
            pre,
            view.seq_len as int,
        ),
        KeyRowCalc::Add { kv_base_r } => kv_base_r.id < pre.r.len() && pre.r[kv_base_r.id as int]
            == Some(kv_head * (view.seq_len as int)),
    }
    &&& pre.r[al.j_r.id as int] == Some(j_val)
    &&& pre.r[al.end_r.id as int] == Some(hi)
    &&& pre.r[al.dot.width_r.id as int] == Some(128)
    &&& pre.r[al.dot.i_r.id as int] == Some(i_val)
    &&& pre.rd[al.dot.k_ptr_rd.id as int] == Some(view.k_base)
    &&& pre.rd[al.dot.q_row_rd.id as int] == Some(view.q_base + 2 * (q_row * 128))
    &&& pre.rd[al.v_ptr_rd.id as int] == Some(view.v_base)
    &&& pre.rd[al.comp_rd.id as int] == Some(comp * 2)
    &&& pre.f[al.m_f.id as int] == Some(m_word)
    &&& pre.f[al.num_f.id as int] == Some(num0)
    &&& pre.f[al.mass_f.id as int] == Some(mass0)
    &&& ideal_reg(pre, v0, al.m_f) == Some(m_ideal)
    &&& next_prefix(lines, ctx, init, k0, pre)
    &&& ideal_after(lines, ctx, init, k0) == Some(v0)
    &&& spec_collect_trace_events(lines, ctx, init, k0) == ev0
    &&& view.all_reads_valid(ev0)
}

proof fn lemma_exec_acc_iter_weight_exp(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    init: ThreadState,
    view: ThreadMemView,
    al: AccLoopProg,
    mask_kind: MaskKind,
    q_row: int,
    kv_head: int,
    i_val: int,
    comp: int,
    j_val: int,
    hi: int,
    m_word: int,
    m_ideal: Cut,
    num0: int,
    mass0: int,
    v_bits: int,
    k6: nat,
    s6: ThreadState,
    v6: IdealValues,
    ev6: Seq<MemoryEvent>,
) -> (out: (nat, ThreadState, IdealValues, int, Cut))
    requires
        spec_labels_unique(lines),
        al.valid_in(lines, mask_kind),
        view.valid(),
        mask_kind.well_formed(),
        0 <= q_row < (view.batch_prod * view.heads * view.seq_len) as int,
        0 <= kv_head < (view.batch_prod * view.kv_heads) as int,
        0 <= i_val < view.seq_len as int && 0 <= comp < 128,
        0 <= j_val < hi <= view.seq_len as int,
        Storage::F32.finite(m_word) && -16real <= Storage::F32.decode(m_word) <= 16real,
        mask_kind.active(i_val, j_val) ==> Storage::F32.decode(
            view_scores(view, ctx.target_arch, q_row, kv_head)[j_val],
        ) <= Storage::F32.decode(m_word),
        m_ideal.wf(),
        spec_state_well_formed(s6),
        s6.pc == al.dot.end_pc() + 4 && s6.mem == view.mem,
        v6.words == Map::<int, Cut>::empty(),
        al.j_r.id < s6.r.len() && al.end_r.id < s6.r.len(),
        al.m_f.id < s6.f.len() && al.num_f.id < s6.f.len() && al.mass_f.id < s6.f.len() && al.v_f.id
            < s6.f.len() && al.diff_f.id < s6.f.len() && al.arg_f.id < s6.f.len() && al.exp_f.id
            < s6.f.len() && al.dot.score_f.id < s6.f.len(),
        match al.selp_present {
            Some(sf) => sf.id < s6.f.len(),
            None => true,
        },
        match al.selp_zero {
            Some(sf) => sf.id < s6.f.len(),
            None => true,
        },
        match al.dot.mask {
            MaskProg::Full => mask_kind.active(i_val, j_val),
            MaskProg::CausalGt { mask_p }
            | MaskProg::CausalLt { mask_p }
            | MaskProg::WindowGe { mask_p, .. }
            | MaskProg::WindowGt { mask_p, .. } => mask_p.id < s6.p.len() && s6.p[mask_p.id as int]
                == Some(!mask_kind.active(i_val, j_val)),
        },
        s6.r[al.j_r.id as int] == Some(j_val),
        s6.r[al.end_r.id as int] == Some(hi),
        s6.f[al.m_f.id as int] == Some(m_word),
        s6.f[al.num_f.id as int] == Some(num0),
        s6.f[al.mass_f.id as int] == Some(mass0),
        s6.f[al.v_f.id as int] == Some(v_bits * 65536),
        s6.f[al.dot.score_f.id as int] == Some(
            view_scores(view, ctx.target_arch, q_row, kv_head)[j_val],
        ),
        ideal_reg(s6, v6, al.m_f) == Some(m_ideal),
        ideal_reg(s6, v6, al.dot.score_f) == Some(
            scale::ideal(view_dots(view, q_row, kv_head)[j_val]),
        ),
        v6.regs.get(al.v_f.id) == None,
        next_prefix(lines, ctx, init, k6, s6),
        ideal_after(lines, ctx, init, k6) == Some(v6),
        spec_collect_trace_events(lines, ctx, init, k6) == ev6,
    ensures
        ({
            let (dk, s11, v11, ww, wi) = out;
            let w_f = match al.selp_zero {
                Some(sf) => sf,
                None => al.exp_f,
            };
            let dot = view_dots(view, q_row, kv_head)[j_val];
            let sc = view_scores(view, ctx.target_arch, q_row, kv_head)[j_val];
            let act = mask_kind.active(i_val, j_val);
            &&& next_prefix(lines, ctx, init, k6 + dk, s11)
            &&& spec_trace_state_after(lines, ctx, init, k6 + dk) == s11
            &&& ideal_after(lines, ctx, init, k6 + dk) == Some(v11)
            &&& spec_collect_trace_events(lines, ctx, init, k6 + dk) == ev6
            &&& spec_state_well_formed(s11)
            &&& s11.pc == al.w_pc() && s11.mem == view.mem && s11.h.len() == s6.h.len()
            &&& v11.words == Map::<int, Cut>::empty()
            &&& s11.r.len() == s6.r.len() && s11.rd.len() == s6.rd.len() && s11.f.len()
                == s6.f.len() && s11.p.len() == s6.p.len()
            &&& s11.r == s6.r && s11.rd == s6.rd && s11.p == s6.p && s11.h == s6.h
            &&& s11.f[al.m_f.id as int] == Some(m_word)
            &&& s11.f[al.num_f.id as int] == Some(num0)
            &&& s11.f[al.mass_f.id as int] == Some(mass0)
            &&& s11.f[al.v_f.id as int] == Some(v_bits * 65536)
            &&& s11.f[w_f.id as int] == Some(ww)
            &&& ideal_reg(s11, v11, al.m_f) == Some(m_ideal)
            &&& ideal_reg(s11, v11, al.num_f) == ideal_reg(s6, v6, al.num_f)
            &&& ideal_reg(s11, v11, al.mass_f) == ideal_reg(s6, v6, al.mass_f)
            &&& v11.regs.get(al.v_f.id) == None
            &&& ideal_reg(s11, v11, w_f) == Some(wi)
            &&& (act ==> {
                let e = scale::ideal(dot).sub(Cut::point(Storage::F32.decode(m_word))).exp();
                &&& wi == scale::ideal(dot).sub(m_ideal).exp()
                &&& Storage::F32.finite(ww)
                &&& 0real <= Storage::F32.decode(ww) <= 129real / 128real
                &&& (Storage::F32.decode(sc) == Storage::F32.decode(m_word) ==> ww == 0x3f80_0000
                    && Storage::F32.decode(ww) == 1real)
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
    hide(spec_trace_state_after);
    hide(spec_collect_trace_events);
    hide(ideal_after);
    hide(ideal_step);
    hide(ideal_transfer);
    hide(next_prefix);
    hide(spec_state_well_formed);
    hide(sub_rn_f32);
    hide(mul_rn_f32);
    hide(ex2_approx_ftz_f32);
    hide(ThreadMemView::valid);
    let arch = ctx.target_arch;
    let p_pc = al.dot.end_pc() + 4;
    let sub_pc = p_pc + (if al.masked() {
        1nat
    } else {
        0nat
    });
    let w_pc = al.w_pc();
    let dots = view_dots(view, q_row, kv_head);
    let scores = view_scores(view, arch, q_row, kv_head);
    let active = view_active(view, mask_kind, i_val);
    lemma_view_row_ready(view, arch, mask_kind, q_row, kv_head, i_val, comp);
    let sc = scores[j_val];
    let sc_ideal = scale::ideal(dots[j_val]);
    let act = active[j_val];
    assert(scale::scaled(dots[j_val], sc));
    let (dp, s7, v7, pres_w, pres_i) = match al.selp_present {
        Some(sp) => {
            let mp = al.dot.mask.mask_pred()->Some_0;
            lemma_step_selp_reg(
                lines,
                ctx,
                init,
                k6,
                s6,
                v6,
                ev6,
                sp,
                al.m_f,
                al.dot.score_f,
                mp,
                !act,
                m_word,
                sc,
                m_ideal,
                sc_ideal,
            );
            let pw = if !act {
                m_word
            } else {
                sc
            };
            let pi = if !act {
                m_ideal
            } else {
                sc_ideal
            };
            let sn = spec_with_pc(spec_set_f(s6, sp.id, pw), p_pc + 1);
            let vn = ideal_step(lines, ctx, s6, v6)->Some_0;
            (1nat, sn, vn, pw, pi)
        },
        None => (0nat, s6, v6, sc, sc_ideal),
    };
    let k7 = k6 + dp;
    let (dw, aw) = if act {
        lemma_weight_error_at_max(arch, m_word, dots[j_val], sc)
    } else {
        lemma_rescale_factor_error(arch, m_word, m_word)
    };
    let sub_inst = lines[sub_pc as int]->Inst_inst;
    let sub_res = sub_rn_f32(arch, pres_w, m_word);
    assert(sub_res.allows(dw));
    assert(spec_scalar_result(sub_inst, arch, s7) == Ok(sub_res)) by {
        reveal(spec_scalar_result);
    }
    let diff_cut = pres_i.sub(m_ideal);
    assert(ideal_transfer(sub_inst, s7, v7) == Some(write_ideal_reg(v7, al.diff_f, Some(diff_cut))))
        by {
        reveal(ideal_transfer);
    }
    lemma_step_scalar_arith(
        lines,
        ctx,
        init,
        k7,
        s7,
        v7,
        ev6,
        sub_inst,
        al.diff_f,
        sub_res,
        diff_cut,
    );
    assert(spec_scalar_word(sub_inst, ctx, s7)->Ok_0 == dw);
    let s8 = spec_with_pc(
        ThreadState { scalar_ordinal: s7.scalar_ordinal + 1, ..spec_set_f(s7, al.diff_f.id, dw) },
        sub_pc + 1,
    );
    let v8 = write_ideal_reg(v7, al.diff_f, Some(diff_cut));
    assert(Storage::F32.finite(0x3fb8_aa3b)) by {
        reveal(vstd::arithmetic::power::pow);
        assert(Storage::F32.finite(0x3fb8_aa3b)) by (compute);
    }
    let mul_inst = lines[sub_pc as int + 1]->Inst_inst;
    let mul_res = mul_rn_f32(arch, dw, 0x3fb8_aa3b);
    assert(mul_res.allows(aw));
    assert(spec_scalar_result(mul_inst, arch, s8) == Ok(mul_res)) by {
        reveal(spec_scalar_result);
    }
    let s9 = spec_with_pc(
        ThreadState { scalar_ordinal: s8.scalar_ordinal + 1, ..spec_set_f(s8, al.arg_f.id, aw) },
        sub_pc + 2,
    );
    lemma_scaled_exponent(s8, s9, v8, al.diff_f, al.arg_f, al.exp_f, 0x3fb8_aa3b, pres_i, m_ideal);
    let arg_cut = diff_cut.mul(Constant::InvLog { n: 2 }.exact());
    lemma_step_scalar_arith(
        lines,
        ctx,
        init,
        k7 + 1,
        s8,
        v8,
        ev6,
        mul_inst,
        al.arg_f,
        mul_res,
        arg_cut,
    );
    assert(spec_scalar_word(mul_inst, ctx, s8)->Ok_0 == aw);
    let v9 = write_ideal_reg(v8, al.arg_f, Some(arg_cut));
    let ex2_inst = lines[sub_pc as int + 2]->Inst_inst;
    let ex2_res = ex2_approx_ftz_f32(arch, aw);
    assert(spec_scalar_result(ex2_inst, arch, s9) == Ok(ex2_res)) by {
        reveal(spec_scalar_result);
    }
    let exp_cut = diff_cut.exp();
    lemma_step_scalar_arith(
        lines,
        ctx,
        init,
        k7 + 2,
        s9,
        v9,
        ev6,
        ex2_inst,
        al.exp_f,
        ex2_res,
        exp_cut,
    );
    let ew = spec_scalar_word(ex2_inst, ctx, s9)->Ok_0;
    let s10 = spec_with_pc(
        ThreadState { scalar_ordinal: s9.scalar_ordinal + 1, ..spec_set_f(s9, al.exp_f.id, ew) },
        sub_pc + 3,
    );
    let v10 = write_ideal_reg(v9, al.exp_f, Some(exp_cut));
    let (dz, s11, v11, ww, wi) = match al.selp_zero {
        Some(sz) => {
            let mp = al.dot.mask.mask_pred()->Some_0;
            lemma_step_selp_zero(
                lines,
                ctx,
                init,
                k7 + 3,
                s10,
                v10,
                ev6,
                sz,
                al.exp_f,
                mp,
                !act,
                ew,
                exp_cut,
            );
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
            let sn = spec_with_pc(spec_set_f(s10, sz.id, w_out), w_pc);
            let vn = ideal_step(lines, ctx, s10, v10)->Some_0;
            (1nat, sn, vn, w_out, wi_out)
        },
        None => (0nat, s10, v10, ew, exp_cut),
    };
    let k11 = k7 + 3 + dz;
    assert forall|id: u32| !al.clobbers_f(id) implies #[trigger] v11.regs.get(id) == v6.regs.get(
        id,
    ) by {
        assert(v7.regs.get(id) == v6.regs.get(id));
        assert(v8.regs.get(id) == v7.regs.get(id));
        assert(v9.regs.get(id) == v8.regs.get(id));
        assert(v10.regs.get(id) == v9.regs.get(id));
    }
    assert(v11.regs.get(al.num_f.id) == v6.regs.get(al.num_f.id) && v11.regs.get(al.mass_f.id)
        == v6.regs.get(al.mass_f.id) && v11.regs.get(al.m_f.id) == v6.regs.get(al.m_f.id)
        && v11.regs.get(al.v_f.id) == None) by {
        assert(v7.regs.get(al.num_f.id) == v6.regs.get(al.num_f.id));
        assert(v7.regs.get(al.mass_f.id) == v6.regs.get(al.mass_f.id));
        assert(v7.regs.get(al.m_f.id) == v6.regs.get(al.m_f.id));
        assert(v7.regs.get(al.v_f.id) == None);
        assert(v8.regs.get(al.v_f.id) == None && v9.regs.get(al.v_f.id) == None);
        assert(v10.regs.get(al.num_f.id) == v7.regs.get(al.num_f.id));
        assert(v10.regs.get(al.mass_f.id) == v7.regs.get(al.mass_f.id));
        assert(v10.regs.get(al.m_f.id) == v7.regs.get(al.m_f.id));
        assert(v10.regs.get(al.v_f.id) == None);
    }
    ((k11 - k6) as nat, s11, v11, ww, wi)
}

pub(super) proof fn lemma_exec_acc_iter_weight(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    init: ThreadState,
    view: ThreadMemView,
    al: AccLoopProg,
    mask_kind: MaskKind,
    q_row: int,
    kv_head: int,
    i_val: int,
    comp: int,
    j_val: int,
    hi: int,
    m_word: int,
    m_ideal: Cut,
    num0: int,
    mass0: int,
    k0: nat,
    pre: ThreadState,
    v0: IdealValues,
    ev0: Seq<MemoryEvent>,
) -> (out: (nat, ThreadState, IdealValues, Seq<MemoryEvent>, int, int, Cut))
    requires
        acc_iter_pre(
            lines,
            ctx,
            init,
            view,
            al,
            mask_kind,
            q_row,
            kv_head,
            i_val,
            comp,
            j_val,
            hi,
            m_word,
            m_ideal,
            num0,
            mass0,
            k0,
            pre,
            v0,
            ev0,
        ),
    ensures
        ({
            let (dk, s11, v11, ev6, v_bits, ww, wi) = out;
            let w_f = match al.selp_zero {
                Some(sf) => sf,
                None => al.exp_f,
            };
            let dot = view_dots(view, q_row, kv_head)[j_val];
            let sc = view_scores(view, ctx.target_arch, q_row, kv_head)[j_val];
            let act = mask_kind.active(i_val, j_val);
            &&& next_prefix(lines, ctx, init, k0 + dk, s11)
            &&& spec_trace_state_after(lines, ctx, init, k0 + dk) == s11
            &&& ideal_after(lines, ctx, init, k0 + dk) == Some(v11)
            &&& spec_collect_trace_events(lines, ctx, init, k0 + dk) == ev6
            &&& spec_state_well_formed(s11)
            &&& s11.pc == al.w_pc() && s11.mem == view.mem && s11.h.len() == pre.h.len()
            &&& v11.words == Map::<int, Cut>::empty()
            &&& s11.r.len() == pre.r.len() && s11.rd.len() == pre.rd.len() && s11.f.len()
                == pre.f.len() && s11.p.len() == pre.p.len()
            &&& s11.r[al.j_r.id as int] == Some(j_val)
            &&& s11.r[al.end_r.id as int] == Some(hi)
            &&& s11.f[al.m_f.id as int] == Some(m_word)
            &&& s11.f[al.num_f.id as int] == Some(num0)
            &&& s11.f[al.mass_f.id as int] == Some(mass0)
            &&& s11.f[al.v_f.id as int] == Some(v_bits * 65536)
            &&& s11.f[w_f.id as int] == Some(ww)
            &&& ideal_reg(s11, v11, al.m_f) == Some(m_ideal)
            &&& ideal_reg(s11, v11, al.num_f) == ideal_reg(pre, v0, al.num_f)
            &&& ideal_reg(s11, v11, al.mass_f) == ideal_reg(pre, v0, al.mass_f)
            &&& ideal_reg(s11, v11, al.v_f) == Some(Cut::point(Storage::Bf16.decode(v_bits)))
            &&& ideal_reg(s11, v11, w_f) == Some(wi)
            &&& v_bits == (view.v_bits)((kv_head * (view.seq_len as int) + j_val) * 128 + comp)
            &&& Storage::Bf16.finite(v_bits)
            &&& (act ==> {
                let e = scale::ideal(dot).sub(Cut::point(Storage::F32.decode(m_word))).exp();
                &&& wi == scale::ideal(dot).sub(m_ideal).exp()
                &&& Storage::F32.finite(ww)
                &&& 0real <= Storage::F32.decode(ww) <= 129real / 128real
                &&& (Storage::F32.decode(sc) == Storage::F32.decode(m_word) ==> ww == 0x3f80_0000
                    && Storage::F32.decode(ww) == 1real)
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
            &&& view.all_reads_valid(ev6)
        }),
{
    hide(spec_trace_state_after);
    hide(spec_collect_trace_events);
    hide(ideal_after);
    hide(ideal_step);
    hide(ideal_transfer);
    hide(next_prefix);
    hide(spec_state_well_formed);
    hide(sub_rn_f32);
    hide(mul_rn_f32);
    hide(ex2_approx_ftz_f32);
    hide(ThreadMemView::valid);
    let pc = al.start_pc as nat;
    let d_end = al.dot.end_pc();
    let p_pc = d_end + 4;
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
    lemma_header_enter(lines, ctx, cl, init, k0, pre, v0, ev0, j_val, hi);
    let s1 = spec_with_pc(spec_set_p(pre, al.loop_p.id, true), pc + 3);
    let (dd, s2, v2, ev2) = lemma_exec_dot_block(
        lines,
        ctx,
        init,
        view,
        al.dot,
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
    let v_idx = k_row * 128 + comp;
    let v_row_addr = view.v_base + k_row * 256;
    let v_addr = view.v_base + 2 * v_idx;
    let v_bits = (view.v_bits)(v_idx);
    assert(0 < view.seq_len <= 65536 && 0 <= k_row < (view.batch_prod * view.kv_heads
        * view.seq_len) as int && k_row < 16_777_216 && 0 <= v_idx < view.kv_elems() as int && 0
        <= v_row_addr && v_row_addr + comp * 2 == v_addr && v_addr + 2 <= 18446744073709551616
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
        reveal(ThreadMemView::valid);
        assert(0 <= k_row < (view.batch_prod * view.kv_heads * view.seq_len) as int && k_row
            < 16_777_216 && 0 <= v_idx < view.kv_elems() as int) by (nonlinear_arith)
            requires
                0 <= kv_head < (view.batch_prod * view.kv_heads) as int,
                0 <= j_val < view.seq_len as int,
                0 <= comp < 128,
                view.heads == view.kv_heads * view.per_group,
                view.per_group > 0,
                view.batch_prod * view.heads * view.seq_len <= 16_777_216,
                k_row == kv_head * (view.seq_len as int) + j_val,
                v_idx == k_row * 128 + comp,
                view.kv_elems() == view.batch_prod * view.kv_heads * view.seq_len * 128,
        ;
        assert(0 <= v_row_addr && v_row_addr + comp * 2 == v_addr && v_addr + 2
            <= 18446744073709551616 && v_addr % 2 == 0 && (v_addr - view.v_base) % 2 == 0)
            by (nonlinear_arith)
            requires
                0 <= v_idx < view.kv_elems() as int,
                0 <= comp < 128,
                v_idx == k_row * 128 + comp,
                v_row_addr == view.v_base + k_row * 256,
                v_addr == view.v_base + 2 * v_idx,
                0 <= view.v_base && view.v_base % 2 == 0 && view.v_base + 2 * (
                view.kv_elems() as int) <= 18446744073709551616,
        ;
    }
    let k2 = k0 + 3 + dd;
    lemma_step_mul_wide(lines, ctx, init, k2, s2, v2, ev2, al.v_bytes_rd, al.dot.row_r, 256, k_row);
    let s3 = spec_with_pc(spec_set_rd(s2, al.v_bytes_rd.id, k_row * 256), d_end + 1);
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
    lemma_step_add_u64(lines, ctx, init, k2 + 1, s3, v2, ev2, al.v_row_rd, vl, vr, vlv, vrv);
    let s4 = spec_with_pc(spec_set_rd(s3, al.v_row_rd.id, v_row_addr), d_end + 2);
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
        comp * 2
    } else {
        v_row_addr
    };
    let va_rv = if al.v_add2_comm {
        v_row_addr
    } else {
        comp * 2
    };
    lemma_step_add_u64(
        lines,
        ctx,
        init,
        k2 + 2,
        s4,
        v2,
        ev2,
        al.v_addr_rd,
        va_l,
        va_r,
        va_lv,
        va_rv,
    );
    let s5 = spec_with_pc(spec_set_rd(s4, al.v_addr_rd.id, v_addr), d_end + 3);
    let vw = v_bits * 65536;
    lemma_step_ld_bf16(
        lines,
        ctx,
        init,
        k2 + 3,
        s5,
        v2,
        ev2,
        al.v_f,
        al.v_tmp_h,
        al.v_addr_rd,
        v_addr,
    );
    let s6 = spec_with_pc(
        ThreadState {
            h: s5.h.update(al.v_tmp_h.id as int, Some(v_bits)),
            f: s5.f.update(al.v_f.id as int, Some(vw)),
            ..s5
        },
        p_pc,
    );
    let v6 = write_ideal_reg(v2, al.v_f, None);
    let ev6 = ev2.push(
        MemoryEvent {
            step_index: k2 + 3,
            pc: d_end + 3,
            is_write: false,
            addr: v_addr,
            width: 2,
            bytes: seq![view.mem[v_addr] % 256, view.mem[v_addr + 1] % 256],
        },
    );
    assert(view.all_reads_valid(ev6)) by {
        assert(view.read_event_valid(ev6.last()));
    }

    assert(!al.dot.clobbers_f(al.m_f.id));
    assert(v2.regs.get(al.m_f.id) == v0.regs.get(al.m_f.id));
    assert(v6.regs.get(al.m_f.id) == v0.regs.get(al.m_f.id) && s6.f[al.m_f.id as int]
        == pre.f[al.m_f.id as int]);
    assert(ideal_reg(s6, v6, al.m_f) == Some(m_ideal));
    assert(v6.regs.get(al.dot.score_f.id) == v2.regs.get(al.dot.score_f.id));
    assert(v2.regs.get(al.num_f.id) == v0.regs.get(al.num_f.id) && v2.regs.get(al.mass_f.id)
        == v0.regs.get(al.mass_f.id));
    assert(v6.regs.get(al.num_f.id) == v0.regs.get(al.num_f.id) && v6.regs.get(al.mass_f.id)
        == v0.regs.get(al.mass_f.id));
    let (d_exp, s11, v11, ww, wi) = lemma_exec_acc_iter_weight_exp(
        lines,
        ctx,
        init,
        view,
        al,
        mask_kind,
        q_row,
        kv_head,
        i_val,
        comp,
        j_val,
        hi,
        m_word,
        m_ideal,
        num0,
        mass0,
        v_bits,
        k2 + 4,
        s6,
        v6,
        ev6,
    );
    assert forall|id: u32| !al.clobbers_f(id) implies #[trigger] v11.regs.get(id) == v0.regs.get(
        id,
    ) by {
        assert(v2.regs.get(id) == v0.regs.get(id));
        assert(v6.regs.get(id) == v2.regs.get(id));
    }
    assert(v11.regs.get(al.v_f.id) == None);
    ((3 + dd + 4 + d_exp) as nat, s11, v11, ev6, v_bits, ww, wi)
}

} // verus!
