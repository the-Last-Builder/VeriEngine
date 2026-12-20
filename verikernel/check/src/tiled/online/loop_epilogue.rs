//! O(1) proofs for `RescaleProg` (once-per-tile `ex2` rescaling of `(num, mass)`)
//! and `EpilogueProg` (`rcp.approx.ftz` -> `mul.rn` -> `st.global` -> `ret`).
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
use verikernel_model::counted_loop::*;
use verikernel_model::effects::element;
use verikernel_model::hardware::scalar::inner_product::scale;
use verikernel_model::hardware::scalar::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::machine::*;
use verikernel_model::operational::*;
use verikernel_model::scalar::*;
use verimath_model::analysis::exponential::weighted::*;
use verimath_check::model_proofs::analysis::weighted::*;
use verimath_check::model_proofs::analysis::*;
use verimath_model::analysis::Cut;
use verimath_model::opspec::value::*;
use verimath_model::opspec::Storage;
use verimath_model::CoreDy;
use vstd::prelude::*;

verus! {

/// O(1) execution of `RescaleProg` (`(t, k, m_prev) -> (t + 1, k, m_new)`).
pub(super) proof fn lemma_exec_rescale(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    init: ThreadState,
    view: ThreadMemView,
    rp: RescaleProg,
    mask_kind: MaskKind,
    t_max: u32,
    q_row: int,
    kv_head: int,
    i_val: int,
    comp: int,
    t: int,
    k_idx: int,
    m_prev: int,
    m_new: int,
    m_ideal_prev: Cut,
    m_ideal_new: Cut,
    num0: int,
    mass0: int,
    mass_ge_one: bool,
    k0: nat,
    pre: ThreadState,
    v0: IdealValues,
    ev0: Seq<MemoryEvent>,
) -> (out: (ThreadState, IdealValues, int, int))
    requires
        rp.valid_in(lines),
        view.valid(),
        mask_kind.well_formed(),
        0 <= q_row < (view.batch_prod * view.heads * view.seq_len) as int,
        0 <= kv_head < (view.batch_prod * view.kv_heads) as int,
        0 <= i_val < view.seq_len as int && 0 <= comp < 128,
        0 <= t < t_max as int <= 64 && 0 <= k_idx <= view.seq_len as int,
        Storage::F32.finite(m_prev) && Storage::F32.finite(m_new),
        -16real <= Storage::F32.decode(m_prev) <= Storage::F32.decode(m_new) <= 16real,
        m_ideal_prev.wf() && m_ideal_new.wf(),
        online_acc_inv(
            ctx.target_arch,
            view.seq_len as int,
            t_max,
            view_samples(view, q_row, kv_head, mask_kind, i_val, comp),
            t,
            k_idx,
            m_prev,
            num0,
            mass0,
            mass_ge_one,
        ),
        spec_state_well_formed(pre),
        pre.pc == rp.start_pc as nat && pre.mem == view.mem,
        v0.words == Map::<int, Cut>::empty(),
        rp.m_prev_f.id < pre.f.len() && rp.m_f.id < pre.f.len() && rp.num_f.id < pre.f.len()
            && rp.mass_f.id < pre.f.len() && rp.diff_f.id < pre.f.len() && rp.arg_f.id < pre.f.len()
            && rp.alpha_f.id < pre.f.len(),
        pre.f[rp.m_prev_f.id as int] == Some(m_prev),
        pre.f[rp.m_f.id as int] == Some(m_new),
        pre.f[rp.num_f.id as int] == Some(num0),
        pre.f[rp.mass_f.id as int] == Some(mass0),
        ideal_reg(pre, v0, rp.m_prev_f) == Some(m_ideal_prev),
        ideal_reg(pre, v0, rp.m_f) == Some(m_ideal_new),
        ({
            let f_prev = view_samples(view, q_row, kv_head, mask_kind, i_val, comp).fold(
                0,
                k_idx,
                m_ideal_prev,
            );
            ideal_reg(pre, v0, rp.num_f) == Some(f_prev.numerator) && ideal_reg(pre, v0, rp.mass_f)
                == Some(f_prev.mass)
        }),
        next_prefix(lines, ctx, init, k0, pre),
        ideal_after(lines, ctx, init, k0) == Some(v0),
        spec_collect_trace_events(lines, ctx, init, k0) == ev0,
    ensures
        ({
            let (end, vend, num1, mass1) = out;
            let xs = view_samples(view, q_row, kv_head, mask_kind, i_val, comp);
            let f_new = xs.fold(0, k_idx, m_ideal_new);
            &&& next_prefix(lines, ctx, init, k0 + 5, end)
            &&& spec_trace_state_after(lines, ctx, init, k0 + 5) == end
            &&& ideal_after(lines, ctx, init, k0 + 5) == Some(vend)
            &&& spec_collect_trace_events(lines, ctx, init, k0 + 5) == ev0
            &&& spec_state_well_formed(end)
            &&& end.pc == rp.start_pc as nat + 5 && end.mem == view.mem && end.h == pre.h && end.r
                == pre.r && end.rd == pre.rd && end.p == pre.p
            &&& vend.words == Map::<int, Cut>::empty()
            &&& end.f.len() == pre.f.len()
            &&& end.f[rp.m_f.id as int] == Some(m_new)
            &&& end.f[rp.num_f.id as int] == Some(num1)
            &&& end.f[rp.mass_f.id as int] == Some(mass1)
            &&& ideal_reg(end, vend, rp.m_f) == Some(m_ideal_new)
            &&& ideal_reg(end, vend, rp.num_f) == Some(f_new.numerator)
            &&& ideal_reg(end, vend, rp.mass_f) == Some(f_new.mass)
            &&& online_acc_inv(
                ctx.target_arch,
                view.seq_len as int,
                t_max,
                xs,
                t + 1,
                k_idx,
                m_new,
                num1,
                mass1,
                mass_ge_one && Storage::F32.decode(m_prev) == Storage::F32.decode(m_new),
            )
        }),
{
    hide(spec_step);
    hide(spec_trace_state_after);
    hide(spec_collect_trace_events);
    hide(ideal_after);
    hide(ideal_transfer);
    hide(next_prefix);
    hide(spec_state_well_formed);
    hide(online_acc_inv);
    hide(sub_rn_f32);
    hide(mul_rn_f32);
    hide(ex2_approx_ftz_f32);
    let arch = ctx.target_arch;
    let pc = rp.start_pc as nat;
    let dots = view_dots(view, q_row, kv_head);
    let scores = view_scores(view, arch, q_row, kv_head);
    let active = view_active(view, mask_kind, i_val);
    let v_words = view_v_words(view, kv_head, comp);
    let xs = view_samples(view, q_row, kv_head, mask_kind, i_val, comp);
    lemma_view_row_ready(view, arch, mask_kind, q_row, kv_head, i_val, comp);
    assert(xs.wf()) by {
        assert forall|j: int| 0 <= j < view.seq_len as int implies (#[trigger] xs.scores[j]).wf()
            && xs.values[j].wf() by {
            assert(scale::scaled(dots[j], scores[j]));
            lemma_point(Storage::F32.decode(v_words[j]));
        }
    }
    lemma_fold(xs, 0, k_idx, m_ideal_prev);
    lemma_shift(xs, 0, k_idx, m_ideal_prev, m_ideal_new);

    let (dw, aw) = lemma_rescale_factor_error(arch, m_prev, m_new);
    let sub_inst = lines[pc as int]->Inst_inst;
    let sub_res = sub_rn_f32(arch, m_prev, m_new);
    assert(sub_res.allows(dw));
    assert(spec_scalar_result(sub_inst, arch, pre) == Ok(sub_res)) by {
        reveal(spec_scalar_result);
    }
    let diff_cut = m_ideal_prev.sub(m_ideal_new);
    assert(ideal_transfer(sub_inst, pre, v0) == Some(
        write_ideal_reg(v0, rp.diff_f, Some(diff_cut)),
    )) by {
        reveal(ideal_transfer);
    }
    lemma_step_scalar_arith(
        lines,
        ctx,
        init,
        k0,
        pre,
        v0,
        ev0,
        sub_inst,
        rp.diff_f,
        sub_res,
        diff_cut,
    );
    assert(spec_scalar_word(sub_inst, ctx, pre)->Ok_0 == dw);
    let s1 = spec_with_pc(
        ThreadState { scalar_ordinal: pre.scalar_ordinal + 1, ..spec_set_f(pre, rp.diff_f.id, dw) },
        pc + 1,
    );
    let v1 = write_ideal_reg(v0, rp.diff_f, Some(diff_cut));

    assert(Storage::F32.finite(0x3fb8_aa3b)) by {
        reveal(vstd::arithmetic::power::pow);
        assert(Storage::F32.finite(0x3fb8_aa3b)) by (compute);
    }
    let mul_inst = lines[pc as int + 1]->Inst_inst;
    let mul_res = mul_rn_f32(arch, dw, 0x3fb8_aa3b);
    assert(mul_res.allows(aw));
    assert(spec_scalar_result(mul_inst, arch, s1) == Ok(mul_res)) by {
        reveal(spec_scalar_result);
    }
    let s2 = spec_with_pc(
        ThreadState { scalar_ordinal: s1.scalar_ordinal + 1, ..spec_set_f(s1, rp.arg_f.id, aw) },
        pc + 2,
    );
    lemma_scaled_exponent(
        s1,
        s2,
        v1,
        rp.diff_f,
        rp.arg_f,
        rp.alpha_f,
        0x3fb8_aa3b,
        m_ideal_prev,
        m_ideal_new,
    );
    let arg_cut = diff_cut.mul(Constant::InvLog { n: 2 }.exact());
    lemma_step_scalar_arith(
        lines,
        ctx,
        init,
        k0 + 1,
        s1,
        v1,
        ev0,
        mul_inst,
        rp.arg_f,
        mul_res,
        arg_cut,
    );
    assert(spec_scalar_word(mul_inst, ctx, s1)->Ok_0 == aw);
    let v2 = write_ideal_reg(v1, rp.arg_f, Some(arg_cut));

    let ex2_inst = lines[pc as int + 2]->Inst_inst;
    let ex2_res = ex2_approx_ftz_f32(arch, aw);
    assert(spec_scalar_result(ex2_inst, arch, s2) == Ok(ex2_res)) by {
        reveal(spec_scalar_result);
    }
    let exp_cut = diff_cut.exp();
    lemma_step_scalar_arith(
        lines,
        ctx,
        init,
        k0 + 2,
        s2,
        v2,
        ev0,
        ex2_inst,
        rp.alpha_f,
        ex2_res,
        exp_cut,
    );
    let alpha = spec_scalar_word(ex2_inst, ctx, s2)->Ok_0;
    let s3 = spec_with_pc(
        ThreadState {
            scalar_ordinal: s2.scalar_ordinal + 1,
            ..spec_set_f(s2, rp.alpha_f.id, alpha)
        },
        pc + 3,
    );
    let v3 = write_ideal_reg(v2, rp.alpha_f, Some(exp_cut));

    lemma_online_rescale_step(
        arch,
        view.seq_len as int,
        t_max,
        dots,
        scores,
        active,
        v_words,
        t,
        k_idx,
        m_prev,
        m_new,
        alpha,
        num0,
        mass0,
        mass_ge_one,
    );
    lemma_f32_ops_comm(arch, num0, alpha, 0);
    lemma_f32_ops_comm(arch, mass0, alpha, 0);
    let f_prev = xs.fold(0, k_idx, m_ideal_prev);
    let f_new = xs.fold(0, k_idx, m_ideal_new);
    ring::lemma_mul(exp_cut, f_prev.numerator);
    ring::lemma_mul(exp_cut, f_prev.mass);

    let mn_inst = lines[pc as int + 3]->Inst_inst;
    let mn_res = mul_rn_f32(arch, num0, alpha);
    assert(spec_scalar_result(mn_inst, arch, s3) == Ok(mn_res)) by {
        reveal(spec_scalar_result);
    }
    assert(ideal_transfer(mn_inst, s3, v3) == Some(
        write_ideal_reg(v3, rp.num_f, Some(f_new.numerator)),
    )) by {
        reveal(ideal_transfer);
    }
    lemma_step_scalar_arith(
        lines,
        ctx,
        init,
        k0 + 3,
        s3,
        v3,
        ev0,
        mn_inst,
        rp.num_f,
        mn_res,
        f_new.numerator,
    );
    let num1 = spec_scalar_word(mn_inst, ctx, s3)->Ok_0;
    let s4 = spec_with_pc(
        ThreadState { scalar_ordinal: s3.scalar_ordinal + 1, ..spec_set_f(s3, rp.num_f.id, num1) },
        pc + 4,
    );
    let v4 = write_ideal_reg(v3, rp.num_f, Some(f_new.numerator));

    let mm_inst = lines[pc as int + 4]->Inst_inst;
    let mm_res = mul_rn_f32(arch, mass0, alpha);
    assert(spec_scalar_result(mm_inst, arch, s4) == Ok(mm_res)) by {
        reveal(spec_scalar_result);
    }
    assert(ideal_transfer(mm_inst, s4, v4) == Some(
        write_ideal_reg(v4, rp.mass_f, Some(f_new.mass)),
    )) by {
        reveal(ideal_transfer);
    }
    lemma_step_scalar_arith(
        lines,
        ctx,
        init,
        k0 + 4,
        s4,
        v4,
        ev0,
        mm_inst,
        rp.mass_f,
        mm_res,
        f_new.mass,
    );
    let mass1 = spec_scalar_word(mm_inst, ctx, s4)->Ok_0;
    let s5 = spec_with_pc(
        ThreadState {
            scalar_ordinal: s4.scalar_ordinal + 1,
            ..spec_set_f(s4, rp.mass_f.id, mass1)
        },
        pc + 5,
    );
    let v5 = write_ideal_reg(v4, rp.mass_f, Some(f_new.mass));
    (s5, v5, num1, mass1)
}

/// O(1) execution of `EpilogueProg`, establishing unified `thread_run_ok`.
pub(super) proof fn lemma_exec_epilogue(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    init: ThreadState,
    view: ThreadMemView,
    ep: EpilogueProg,
    mask_kind: MaskKind,
    s_max: u32,
    t_max: u32,
    abs_tol: CoreDy,
    q_row: int,
    kv_head: int,
    i_val: int,
    comp: int,
    t_final: int,
    m_word: int,
    m_ideal: Cut,
    num: int,
    mass: int,
    k0: nat,
    pre: ThreadState,
    v0: IdealValues,
    ev0: Seq<MemoryEvent>,
) -> (n_end: nat)
    requires
        ep.valid_in(lines),
        ep.out_dtype == view.out_dtype,
        view.valid(),
        mask_kind.well_formed(),
        0 < view.seq_len as int <= s_max as int <= 65536,
        0 <= t_final <= t_max as int <= 64,
        real_dy(online_budget_dy(s_max, t_max, view.out_dtype)) <= real_dy(abs_tol),
        0 <= q_row < (view.batch_prod * view.heads * view.seq_len) as int,
        0 <= kv_head < (view.batch_prod * view.kv_heads) as int,
        0 <= i_val < view.seq_len as int && 0 <= comp < 128,
        m_ideal.wf(),
        online_acc_inv(
            ctx.target_arch,
            view.seq_len as int,
            t_max,
            view_samples(view, q_row, kv_head, mask_kind, i_val, comp),
            t_final,
            view.seq_len as int,
            m_word,
            num,
            mass,
            true,
        ),
        spec_state_well_formed(pre),
        pre.pc == ep.start_pc as nat && pre.mem == view.mem,
        v0.words == Map::<int, Cut>::empty(),
        ep.out_rd.id < pre.rd.len(),
        ep.num_f.id < pre.f.len() && ep.mass_f.id < pre.f.len() && ep.inv_f.id < pre.f.len()
            && ep.res_f.id < pre.f.len(),
        match ep.st_tmp_h {
            Some(th) => th.id < pre.h.len(),
            None => true,
        },
        pre.rd[ep.out_rd.id as int] == Some(
            view.out_base + (element::width(view.out_dtype) as int) * (q_row * 128 + comp),
        ),
        pre.f[ep.num_f.id as int] == Some(num),
        pre.f[ep.mass_f.id as int] == Some(mass),
        ({
            let fm = view_samples(view, q_row, kv_head, mask_kind, i_val, comp).fold(
                0,
                view.seq_len as int,
                m_ideal,
            );
            ideal_reg(pre, v0, ep.num_f) == Some(fm.numerator) && ideal_reg(pre, v0, ep.mass_f)
                == Some(fm.mass)
        }),
        next_prefix(lines, ctx, init, k0, pre),
        ideal_after(lines, ctx, init, k0) == Some(v0),
        spec_collect_trace_events(lines, ctx, init, k0) == ev0,
        view.all_reads_valid(ev0),
    ensures
        thread_run_ok(
            lines,
            ctx,
            init,
            view,
            mask_kind,
            abs_tol,
            q_row,
            kv_head,
            i_val,
            comp,
            n_end,
        ),
{
    hide(spec_step);
    hide(spec_trace_state_after);
    hide(spec_collect_trace_events);
    hide(spec_trace_ends);
    hide(ideal_after);
    hide(ideal_transfer);
    hide(next_prefix);
    hide(spec_state_well_formed);
    hide(online_acc_inv);
    hide(mul_rn_f32);
    hide(rcp_approx_ftz_f32);
    let arch = ctx.target_arch;
    let pc = ep.start_pc as nat;
    let dots = view_dots(view, q_row, kv_head);
    let scores = view_scores(view, arch, q_row, kv_head);
    let active = view_active(view, mask_kind, i_val);
    let v_words = view_v_words(view, kv_head, comp);
    let xs = view_samples(view, q_row, kv_head, mask_kind, i_val, comp);
    lemma_view_row_ready(view, arch, mask_kind, q_row, kv_head, i_val, comp);
    lemma_online_epilogue(
        arch,
        view.seq_len as int,
        s_max,
        t_max,
        view.out_dtype,
        dots,
        scores,
        active,
        v_words,
        t_final,
        m_word,
        num,
        mass,
        abs_tol,
    );
    assert(xs.wf()) by {
        assert forall|j: int| 0 <= j < view.seq_len as int implies (#[trigger] xs.scores[j]).wf()
            && xs.values[j].wf() by {
            assert(scale::scaled(dots[j], scores[j]));
            lemma_point(Storage::F32.decode(v_words[j]));
        }
    }
    assert(xs.has_active(0, view.seq_len as int));
    lemma_point(0real);
    lemma_fold(xs, 0, view.seq_len as int, m_ideal);
    lemma_normalized(xs, 0, view.seq_len as int, Cut::point(0real));
    lemma_normalized(xs, 0, view.seq_len as int, m_ideal);
    let fm = xs.fold(0, view.seq_len as int, m_ideal);
    let exact0 = xs.fold(0, view.seq_len as int, Cut::point(0real));
    let y = exact0.numerator.div(exact0.mass);

    let rcp_inst = lines[pc as int]->Inst_inst;
    let rcp_res = rcp_approx_ftz_f32(arch, mass);
    assert(spec_scalar_result(rcp_inst, arch, pre) == Ok(rcp_res)) by {
        reveal(spec_scalar_result);
    }
    lemma_reciprocal(pre, v0, ep.mass_f, ep.inv_f, fm.mass);
    let inv_cut = fm.mass.reciprocal();
    lemma_step_scalar_arith(
        lines,
        ctx,
        init,
        k0,
        pre,
        v0,
        ev0,
        rcp_inst,
        ep.inv_f,
        rcp_res,
        inv_cut,
    );
    let r = spec_scalar_word(rcp_inst, ctx, pre)->Ok_0;
    let s1 = spec_with_pc(
        ThreadState { scalar_ordinal: pre.scalar_ordinal + 1, ..spec_set_f(pre, ep.inv_f.id, r) },
        pc + 1,
    );
    let v1 = write_ideal_reg(v0, ep.inv_f, Some(inv_cut));

    lemma_f32_ops_comm(arch, num, r, 0);
    let mul_inst = lines[pc as int + 1]->Inst_inst;
    let mul_res = mul_rn_f32(arch, num, r);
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
    lemma_step_scalar_arith(lines, ctx, init, k0 + 1, s1, v1, ev0, mul_inst, ep.res_f, mul_res, y);
    let q = spec_scalar_word(mul_inst, ctx, s1)->Ok_0;
    let s2 = spec_with_pc(
        ThreadState { scalar_ordinal: s1.scalar_ordinal + 1, ..spec_set_f(s1, ep.res_f.id, q) },
        pc + 2,
    );
    let v2 = write_ideal_reg(v1, ep.res_f, Some(y));

    let out_w = element::width(view.out_dtype) as int;
    let out_idx = q_row * 128 + comp;
    let out_addr = view.out_base + out_w * out_idx;
    assert(0 <= out_idx < view.q_elems() as int && 0 <= out_addr && out_addr + out_w
        <= 18446744073709551616 && out_addr % out_w == 0) by (nonlinear_arith)
        requires
            0 <= q_row < (view.batch_prod * view.heads * view.seq_len) as int,
            0 <= comp < 128,
            out_idx == q_row * 128 + comp,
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

    match ep.out_dtype {
        Storage::Bf16 => {
            let tmp_h = ep.st_tmp_h->Some_0;
            lemma_step_st_bf16(
                lines,
                ctx,
                init,
                k0 + 2,
                s2,
                v2,
                ev0,
                ep.out_rd,
                ep.res_f,
                tmp_h,
                out_addr,
                q,
                y,
            );
            let s3 = spec_trace_state_after(lines, ctx, init, k0 + 3);
            let ev3 = spec_collect_trace_events(lines, ctx, init, k0 + 3);
            assert(ev3.drop_last() =~= ev0);
            lemma_step_ret(lines, ctx, init, k0 + 3, s3);
            k0 + 3
        },
        Storage::F32 => {
            lemma_step_st_f32(
                lines,
                ctx,
                init,
                k0 + 2,
                s2,
                v2,
                ev0,
                ep.out_rd,
                ep.res_f,
                out_addr,
                q,
                y,
            );
            let s3 = spec_trace_state_after(lines, ctx, init, k0 + 3);
            let ev3 = spec_collect_trace_events(lines, ctx, init, k0 + 3);
            assert(ev3.drop_last() =~= ev0);
            lemma_step_ret(lines, ctx, init, k0 + 3, s3);
            k0 + 3
        },
        _ => k0,
    }
}

} // verus!
