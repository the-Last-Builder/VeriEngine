//! O(1) proofs for `RescaleProg` (once-per-tile `ex2` rescaling of `(num, mass)`)
//! and `EpilogueProg` (`rcp.approx.ftz` -> `mul.rn` -> `st.global` -> `ret`),
//! threaded through `OnlineStepCtx`, `OnlineRowCtx`, `AccState`, and `OnlineTraceAt`.
use super::dot_match::*;
use super::err::*;
use super::err_exp::*;
use super::err_online::*;
use super::err_step::*;
use super::loop_max::*;
use super::loop_max_match::*;
use super::spec_types::*;
use super::steps::*;
use super::steps_mem::*;
use crate::model_proofs::ideal::sfu::*;
use crate::tiled::ctx::*;
use verikernel_model::effects::element;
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
use verimath_model::opspec::value::*;
use verimath_model::opspec::Storage;
use verimath_model::CoreDy;
use vstd::prelude::*;

verus! {

/// O(1) execution of `RescaleProg` (`(t, k, m_prev) -> (t + 1, k, m_new)`).
pub(super) proof fn lemma_exec_rescale(
    oc: OnlineStepCtx,
    rp: RescaleProg,
    rc: OnlineRowCtx,
    t_max: u32,
    k_idx: int,
    acc: AccState,
    m_new: int,
    m_ideal_new: Cut,
    tr0: OnlineTraceAt,
) -> (out: (OnlineTraceAt, int, int))
    requires
        rp.valid_in(oc.lines),
        oc.view.valid(),
        rc.in_bounds(oc.view),
        0 <= acc.t < t_max as int <= 64 && 0 <= k_idx <= oc.view.seq_len as int,
        Storage::F32.finite(acc.m_word) && Storage::F32.finite(m_new),
        -16real <= Storage::F32.decode(acc.m_word) <= Storage::F32.decode(m_new) <= 16real,
        acc.m_ideal.wf() && m_ideal_new.wf(),
        online_acc_inv(
            oc.ctx.target_arch,
            oc.view.seq_len as int,
            t_max,
            view_samples(oc.view, rc.q_row, rc.kv_head, rc.mask_kind, rc.i_val, rc.comp),
            acc.t,
            k_idx,
            acc.m_word,
            acc.num,
            acc.mass,
            acc.mg,
        ),
        oc.trace_at(tr0),
        tr0.st.pc == rp.start_pc as nat && tr0.st.mem == oc.view.mem,
        tr0.iv.words == Map::<int, Cut>::empty(),
        rp.m_prev_f.id < tr0.st.f.len() && rp.m_f.id < tr0.st.f.len() && rp.num_f.id
            < tr0.st.f.len() && rp.mass_f.id < tr0.st.f.len() && rp.diff_f.id < tr0.st.f.len()
            && rp.arg_f.id < tr0.st.f.len() && rp.alpha_f.id < tr0.st.f.len(),
        tr0.st.f[rp.m_prev_f.id as int] == Some(acc.m_word),
        tr0.st.f[rp.m_f.id as int] == Some(m_new),
        tr0.st.f[rp.num_f.id as int] == Some(acc.num),
        tr0.st.f[rp.mass_f.id as int] == Some(acc.mass),
        ideal_reg(tr0.st, tr0.iv, rp.m_prev_f) == Some(acc.m_ideal),
        ideal_reg(tr0.st, tr0.iv, rp.m_f) == Some(m_ideal_new),
        ({
            let f_prev = view_samples(
                oc.view,
                rc.q_row,
                rc.kv_head,
                rc.mask_kind,
                rc.i_val,
                rc.comp,
            ).fold(0, k_idx, acc.m_ideal);
            ideal_reg(tr0.st, tr0.iv, rp.num_f) == Some(f_prev.numerator) && ideal_reg(
                tr0.st,
                tr0.iv,
                rp.mass_f,
            ) == Some(f_prev.mass)
        }),
    ensures
        ({
            let (tr_end, num1, mass1) = out;
            let pre = tr0.st;
            let end = tr_end.st;
            let vend = tr_end.iv;
            let xs = view_samples(oc.view, rc.q_row, rc.kv_head, rc.mask_kind, rc.i_val, rc.comp);
            let f_new = xs.fold(0, k_idx, m_ideal_new);
            &&& tr_end.k == tr0.k + 5 && tr_end.ev == tr0.ev
            &&& oc.trace_at(tr_end)
            &&& end.pc == rp.start_pc as nat + 5 && end.mem == oc.view.mem && end.h == pre.h
                && end.r == pre.r && end.rd == pre.rd && end.p == pre.p
            &&& vend.words == Map::<int, Cut>::empty()
            &&& end.f.len() == pre.f.len()
            &&& end.f[rp.m_f.id as int] == Some(m_new)
            &&& end.f[rp.num_f.id as int] == Some(num1)
            &&& end.f[rp.mass_f.id as int] == Some(mass1)
            &&& ideal_reg(end, vend, rp.m_f) == Some(m_ideal_new)
            &&& ideal_reg(end, vend, rp.num_f) == Some(f_new.numerator)
            &&& ideal_reg(end, vend, rp.mass_f) == Some(f_new.mass)
            &&& online_acc_inv(
                oc.ctx.target_arch,
                oc.view.seq_len as int,
                t_max,
                xs,
                acc.t + 1,
                k_idx,
                m_new,
                num1,
                mass1,
                acc.mg && Storage::F32.decode(acc.m_word) == Storage::F32.decode(m_new),
            )
        }),
{
    hide(ideal_transfer);
    hide(sub_rn_f32);
    hide(mul_rn_f32);
    hide(ex2_approx_ftz_f32);
    reveal(RescaleProg::valid_in);
    reveal(view_samples);
    let view = oc.view;
    let ec = oc.exec();
    assert(0 < view.seq_len <= 65536) by {
        reveal(ThreadMemView::valid);
    }
    let arch = oc.ctx.target_arch;
    let pc = rp.start_pc as nat;
    let pre = tr0.st;
    let v0 = tr0.iv;
    let dots = view_dots(view, rc.q_row, rc.kv_head);
    let scores = view_scores(view, arch, rc.q_row, rc.kv_head);
    let v_words = view_v_words(view, rc.kv_head, rc.comp);
    let xs = view_samples(view, rc.q_row, rc.kv_head, rc.mask_kind, rc.i_val, rc.comp);
    lemma_view_row_ready(view, arch, rc.mask_kind, rc.q_row, rc.kv_head, rc.i_val, rc.comp);
    assert(xs.wf()) by {
        assert forall|j: int| 0 <= j < view.seq_len as int implies (#[trigger] xs.scores[j]).wf()
            && xs.values[j].wf() by {
            assert(scale::scaled(dots[j], scores[j]));
            lemma_point(Storage::F32.decode(v_words[j]));
        }
    }
    lemma_fold(xs, 0, k_idx, acc.m_ideal);
    lemma_shift(xs, 0, k_idx, acc.m_ideal, m_ideal_new);

    let (dw, aw) = lemma_rescale_factor_error(arch, acc.m_word, m_new);
    let sub_inst = oc.lines[pc as int]->Inst_inst;
    let sub_res = sub_rn_f32(arch, acc.m_word, m_new);
    assert(sub_res.allows(dw));
    assert(spec_scalar_result(sub_inst, arch, pre) == Ok(sub_res)) by {
        reveal(spec_scalar_result);
    }
    let diff_cut = acc.m_ideal.sub(m_ideal_new);
    assert(ideal_transfer(sub_inst, pre, v0) == Some(
        write_ideal_reg(v0, rp.diff_f, Some(diff_cut)),
    )) by {
        reveal(ideal_transfer);
    }
    let tr1 = lemma_step_scalar_arith(ec, tr0, sub_inst, rp.diff_f, sub_res, diff_cut);
    assert(spec_scalar_word(sub_inst, oc.ctx, pre)->Ok_0 == dw);
    let s1 = tr1.st;
    let v1 = tr1.iv;

    assert(Storage::F32.finite(0x3fb8_aa3b)) by {
        reveal(vstd::arithmetic::power::pow);
        assert(Storage::F32.finite(0x3fb8_aa3b)) by (compute);
    }
    let mul_inst = oc.lines[pc as int + 1]->Inst_inst;
    let mul_res = mul_rn_f32(arch, dw, 0x3fb8_aa3b);
    assert(mul_res.allows(aw));
    assert(spec_scalar_result(mul_inst, arch, s1) == Ok(mul_res)) by {
        reveal(spec_scalar_result);
    }
    let s2_exp = spec_with_pc(
        ThreadState { scalar_ordinal: s1.scalar_ordinal + 1, ..spec_set_f(s1, rp.arg_f.id, aw) },
        pc + 2,
    );
    lemma_scaled_exponent(
        s1,
        s2_exp,
        v1,
        rp.diff_f,
        rp.arg_f,
        rp.alpha_f,
        0x3fb8_aa3b,
        acc.m_ideal,
        m_ideal_new,
    );
    let arg_cut = diff_cut.mul(Constant::InvLog { n: 2 }.exact());
    let tr2 = lemma_step_scalar_arith(ec, tr1, mul_inst, rp.arg_f, mul_res, arg_cut);
    assert(spec_scalar_word(mul_inst, oc.ctx, s1)->Ok_0 == aw);
    let s2 = tr2.st;

    let ex2_inst = oc.lines[pc as int + 2]->Inst_inst;
    let ex2_res = ex2_approx_ftz_f32(arch, aw);
    assert(spec_scalar_result(ex2_inst, arch, s2) == Ok(ex2_res)) by {
        reveal(spec_scalar_result);
    }
    let exp_cut = diff_cut.exp();
    let tr3 = lemma_step_scalar_arith(ec, tr2, ex2_inst, rp.alpha_f, ex2_res, exp_cut);
    let alpha = spec_scalar_word(ex2_inst, oc.ctx, s2)->Ok_0;
    let s3 = tr3.st;
    let v3 = tr3.iv;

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
    lemma_online_rescale_step(
        rv,
        acc.t,
        k_idx,
        acc.m_word,
        m_new,
        alpha,
        acc.num,
        acc.mass,
        acc.mg,
    );
    lemma_f32_ops_comm(arch, acc.num, alpha, 0);
    lemma_f32_ops_comm(arch, acc.mass, alpha, 0);
    let f_prev = xs.fold(0, k_idx, acc.m_ideal);
    let f_new = xs.fold(0, k_idx, m_ideal_new);
    ring::lemma_mul(exp_cut, f_prev.numerator);
    ring::lemma_mul(exp_cut, f_prev.mass);

    let mn_inst = oc.lines[pc as int + 3]->Inst_inst;
    let mn_res = mul_rn_f32(arch, acc.num, alpha);
    assert(spec_scalar_result(mn_inst, arch, s3) == Ok(mn_res)) by {
        reveal(spec_scalar_result);
    }
    assert(ideal_transfer(mn_inst, s3, v3) == Some(
        write_ideal_reg(v3, rp.num_f, Some(f_new.numerator)),
    )) by {
        reveal(ideal_transfer);
    }
    let tr4 = lemma_step_scalar_arith(ec, tr3, mn_inst, rp.num_f, mn_res, f_new.numerator);
    let num1 = spec_scalar_word(mn_inst, oc.ctx, s3)->Ok_0;
    let s4 = tr4.st;
    let v4 = tr4.iv;

    let mm_inst = oc.lines[pc as int + 4]->Inst_inst;
    let mm_res = mul_rn_f32(arch, acc.mass, alpha);
    assert(spec_scalar_result(mm_inst, arch, s4) == Ok(mm_res)) by {
        reveal(spec_scalar_result);
    }
    assert(ideal_transfer(mm_inst, s4, v4) == Some(
        write_ideal_reg(v4, rp.mass_f, Some(f_new.mass)),
    )) by {
        reveal(ideal_transfer);
    }
    let tr5 = lemma_step_scalar_arith(ec, tr4, mm_inst, rp.mass_f, mm_res, f_new.mass);
    let mass1 = spec_scalar_word(mm_inst, oc.ctx, s4)->Ok_0;
    (tr5, num1, mass1)
}

#[verifier::rlimit(30)]
proof fn lemma_epilogue_store_and_ret(
    oc: OnlineStepCtx,
    ep: EpilogueProg,
    rc: OnlineRowCtx,
    abs_tol: CoreDy,
    tr2: OnlineTraceAt,
    q: int,
    y: Cut,
    out_addr: int,
) -> (n_end: nat)
    requires
        ep.valid_in(oc.lines),
        ep.out_dtype == oc.view.out_dtype,
        oc.view.out_dtype is Bf16 || oc.view.out_dtype is F32,
        oc.trace_at(tr2),
        tr2.st.pc == ep.start_pc as nat + 2 && tr2.st.mem == oc.view.mem,
        tr2.iv.words == Map::<int, Cut>::empty(),
        ep.out_rd.id < tr2.st.rd.len() && ep.res_f.id < tr2.st.f.len(),
        match ep.st_tmp_h {
            Some(th) => th.id < tr2.st.h.len(),
            None => true,
        },
        out_addr == oc.view.out_base + (element::width(oc.view.out_dtype) as int) * (rc.q_row * 128
            + rc.comp),
        0 <= out_addr && out_addr + element::width(oc.view.out_dtype) as int <= 18446744073709551616
            && out_addr % (element::width(oc.view.out_dtype) as int) == 0,
        tr2.st.rd[ep.out_rd.id as int] == Some(out_addr),
        tr2.st.f[ep.res_f.id as int] == Some(q),
        tr2.iv.regs.get(ep.res_f.id) == Some(y),
        oc.view.all_reads_valid(tr2.ev),
        ({
            let xs = view_samples(oc.view, rc.q_row, rc.kv_head, rc.mask_kind, rc.i_val, rc.comp);
            let exact0 = xs.fold(0, oc.view.seq_len as int, Cut::point(0real));
            &&& y == exact0.numerator.div(exact0.mass)
            &&& exact0.normalized() == Some(y)
            &&& y.wf()
        }),
        Storage::F32.finite(q),
        oc.view.out_dtype is F32 ==> Cut::point(Storage::F32.decode(q)).sub(y).abs().le(
            Cut::point(real_dy(abs_tol)),
        ),
        oc.view.out_dtype is Bf16 ==> {
            &&& packed::castable(q)
            &&& exists|b: int| #[trigger] cvt_rn_bf16_f32(oc.ctx.target_arch, q).allows(b)
            &&& forall|b: int| #[trigger]
                cvt_rn_bf16_f32(oc.ctx.target_arch, q).allows(b) ==> {
                    &&& Storage::Bf16.finite(b)
                    &&& 0 <= b < 65536
                    &&& Cut::point(Storage::Bf16.decode(b)).sub(y).abs().le(
                        Cut::point(real_dy(abs_tol)),
                    )
                }
        },
    ensures
        thread_run_ok(
            oc.lines,
            oc.ctx,
            oc.init,
            oc.view,
            rc.mask_kind,
            abs_tol,
            rc.q_row,
            rc.kv_head,
            rc.i_val,
            rc.comp,
            n_end,
        ),
{
    hide(spec_trace_state_after);
    hide(spec_collect_trace_events);
    hide(ideal_after);
    reveal(EpilogueProg::valid_in);
    let ec = oc.exec();
    match ep.out_dtype {
        Storage::Bf16 => {
            let tmp_h = ep.st_tmp_h->Some_0;
            let tr3 = lemma_step_st_bf16(ec, tr2, ep.out_rd, ep.res_f, tmp_h, out_addr, q, y);
            assert(tr3.ev.drop_last() =~= tr2.ev);
            lemma_step_ret(ec, tr3);
            assert(thread_run_ok(
                oc.lines,
                oc.ctx,
                oc.init,
                oc.view,
                rc.mask_kind,
                abs_tol,
                rc.q_row,
                rc.kv_head,
                rc.i_val,
                rc.comp,
                tr3.k,
            )) by {
                reveal(thread_run_ok);
            }
            tr3.k
        },
        Storage::F32 => {
            let tr3 = lemma_step_st_f32(ec, tr2, ep.out_rd, ep.res_f, out_addr, q, y);
            assert(tr3.ev.drop_last() =~= tr2.ev);
            lemma_step_ret(ec, tr3);
            assert(thread_run_ok(
                oc.lines,
                oc.ctx,
                oc.init,
                oc.view,
                rc.mask_kind,
                abs_tol,
                rc.q_row,
                rc.kv_head,
                rc.i_val,
                rc.comp,
                tr3.k,
            )) by {
                reveal(thread_run_ok);
            }
            tr3.k
        },
        _ => tr2.k,
    }
}

/// O(1) execution of `EpilogueProg`, establishing unified `thread_run_ok`.
pub(super) proof fn lemma_exec_epilogue(
    oc: OnlineStepCtx,
    ep: EpilogueProg,
    rc: OnlineRowCtx,
    s_max: u32,
    t_max: u32,
    abs_tol: CoreDy,
    acc: AccState,
    tr0: OnlineTraceAt,
) -> (n_end: nat)
    requires
        ep.valid_in(oc.lines),
        ep.out_dtype == oc.view.out_dtype,
        oc.view.valid(),
        rc.in_bounds(oc.view),
        0 < oc.view.seq_len as int <= s_max as int <= 65536,
        0 <= acc.t <= t_max as int <= 64,
        real_dy(online_budget_dy(s_max, t_max, oc.view.out_dtype)) <= real_dy(abs_tol),
        acc.m_ideal.wf(),
        online_acc_inv(
            oc.ctx.target_arch,
            oc.view.seq_len as int,
            t_max,
            view_samples(oc.view, rc.q_row, rc.kv_head, rc.mask_kind, rc.i_val, rc.comp),
            acc.t,
            oc.view.seq_len as int,
            acc.m_word,
            acc.num,
            acc.mass,
            true,
        ),
        oc.trace_at(tr0),
        tr0.st.pc == ep.start_pc as nat && tr0.st.mem == oc.view.mem,
        tr0.iv.words == Map::<int, Cut>::empty(),
        ep.out_rd.id < tr0.st.rd.len(),
        ep.num_f.id < tr0.st.f.len() && ep.mass_f.id < tr0.st.f.len() && ep.inv_f.id
            < tr0.st.f.len() && ep.res_f.id < tr0.st.f.len(),
        match ep.st_tmp_h {
            Some(th) => th.id < tr0.st.h.len(),
            None => true,
        },
        tr0.st.rd[ep.out_rd.id as int] == Some(
            oc.view.out_base + (element::width(oc.view.out_dtype) as int) * (rc.q_row * 128
                + rc.comp),
        ),
        tr0.st.f[ep.num_f.id as int] == Some(acc.num),
        tr0.st.f[ep.mass_f.id as int] == Some(acc.mass),
        ({
            let fm = view_samples(
                oc.view,
                rc.q_row,
                rc.kv_head,
                rc.mask_kind,
                rc.i_val,
                rc.comp,
            ).fold(0, oc.view.seq_len as int, acc.m_ideal);
            ideal_reg(tr0.st, tr0.iv, ep.num_f) == Some(fm.numerator) && ideal_reg(
                tr0.st,
                tr0.iv,
                ep.mass_f,
            ) == Some(fm.mass)
        }),
        oc.view.all_reads_valid(tr0.ev),
    ensures
        thread_run_ok(
            oc.lines,
            oc.ctx,
            oc.init,
            oc.view,
            rc.mask_kind,
            abs_tol,
            rc.q_row,
            rc.kv_head,
            rc.i_val,
            rc.comp,
            n_end,
        ),
{
    hide(ideal_transfer);
    hide(mul_rn_f32);
    hide(rcp_approx_ftz_f32);
    reveal(EpilogueProg::valid_in);
    let view = oc.view;
    let ec = oc.exec();
    let arch = oc.ctx.target_arch;
    let pc = ep.start_pc as nat;
    let pre = tr0.st;
    let v0 = tr0.iv;
    let dots = view_dots(view, rc.q_row, rc.kv_head);
    let scores = view_scores(view, arch, rc.q_row, rc.kv_head);
    let v_words = view_v_words(view, rc.kv_head, rc.comp);
    let xs = view_samples(view, rc.q_row, rc.kv_head, rc.mask_kind, rc.i_val, rc.comp);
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
    assert(rv.samples() == xs) by {
        reveal(view_samples);
    }
    lemma_online_epilogue(rv, s_max, view.out_dtype, acc.t, acc.m_word, acc.num, acc.mass, abs_tol);
    assert(xs.wf() && xs.has_active(0, view.seq_len as int)) by {
        reveal(view_samples);
        assert forall|j: int| 0 <= j < view.seq_len as int implies (#[trigger] xs.scores[j]).wf()
            && xs.values[j].wf() by {
            assert(scale::scaled(dots[j], scores[j]));
            lemma_point(Storage::F32.decode(v_words[j]));
        }
    }
    lemma_point(0real);
    lemma_fold(xs, 0, view.seq_len as int, acc.m_ideal);
    lemma_normalized(xs, 0, view.seq_len as int, Cut::point(0real));
    lemma_normalized(xs, 0, view.seq_len as int, acc.m_ideal);
    let fm = xs.fold(0, view.seq_len as int, acc.m_ideal);
    let exact0 = xs.fold(0, view.seq_len as int, Cut::point(0real));
    let y = exact0.numerator.div(exact0.mass);

    let rcp_inst = oc.lines[pc as int]->Inst_inst;
    let rcp_res = rcp_approx_ftz_f32(arch, acc.mass);
    assert(spec_scalar_result(rcp_inst, arch, pre) == Ok(rcp_res)) by {
        reveal(spec_scalar_result);
    }
    lemma_reciprocal(pre, v0, ep.mass_f, ep.inv_f, fm.mass);
    let inv_cut = fm.mass.reciprocal();
    let tr1 = lemma_step_scalar_arith(ec, tr0, rcp_inst, ep.inv_f, rcp_res, inv_cut);
    let r = spec_scalar_word(rcp_inst, oc.ctx, pre)->Ok_0;
    let s1 = tr1.st;
    let v1 = tr1.iv;

    lemma_f32_ops_comm(arch, acc.num, r, 0);
    let mul_inst = oc.lines[pc as int + 1]->Inst_inst;
    let mul_res = mul_rn_f32(arch, acc.num, r);
    assert(spec_scalar_result(mul_inst, arch, s1) == Ok(mul_res)) by {
        reveal(spec_scalar_result);
    }
    assert(fm.numerator.mul(inv_cut) == y && inv_cut.mul(fm.numerator) == y) by {
        reveal(Cut::div);
        ring::lemma_mul(fm.numerator, inv_cut);
    }
    assert(ideal_transfer(mul_inst, s1, v1) == Some(write_ideal_reg(v1, ep.res_f, Some(y)))) by {
        reveal(ideal_transfer);
    }
    let tr2 = lemma_step_scalar_arith(ec, tr1, mul_inst, ep.res_f, mul_res, y);
    let q = spec_scalar_word(mul_inst, oc.ctx, s1)->Ok_0;

    let out_w = element::width(view.out_dtype) as int;
    let out_idx = rc.q_row * 128 + rc.comp;
    let out_addr = view.out_base + out_w * out_idx;
    assert((view.out_dtype is Bf16 || view.out_dtype is F32) && 0 <= view.out_base && view.out_base
        % out_w == 0 && view.out_base + out_w * (view.q_elems() as int) <= 18446744073709551616)
        by {
        reveal(ThreadMemView::valid);
    }
    assert(0 <= out_idx < view.q_elems() as int && 0 <= out_addr && out_addr + out_w
        <= 18446744073709551616 && out_addr % out_w == 0) by (nonlinear_arith)
        requires
            0 <= rc.q_row < (view.batch_prod * view.heads * view.seq_len) as int,
            0 <= rc.comp < 128,
            out_idx == rc.q_row * 128 + rc.comp,
            view.q_elems() == view.batch_prod * view.heads * view.seq_len * 128,
            out_w == (if view.out_dtype is Bf16 {
                2int
            } else {
                4int
            }),
            0 <= view.out_base && view.out_base % out_w == 0,
            view.out_base + out_w * (view.q_elems() as int) <= 18446744073709551616,
            out_addr == view.out_base + out_w * out_idx,
    ;

    lemma_epilogue_store_and_ret(oc, ep, rc, abs_tol, tr2, q, y, out_addr)
}

} // verus!
