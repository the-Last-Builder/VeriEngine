//! O(1) inductive execution proof for `AccLoopProg` (weighted accumulation loop
//! over `lo..hi` against a fixed running maximum `m_f`, advancing `online_acc_inv`
//! and exact `weighted::Samples::fold` ideal values).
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
use verikernel_model::counted_loop::*;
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
use verimath_model::opspec::Storage;
use vstd::prelude::*;

verus! {

proof fn lemma_exec_acc_iter(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    init: ThreadState,
    view: ThreadMemView,
    al: AccLoopProg,
    mask_kind: MaskKind,
    t_max: u32,
    q_row: int,
    kv_head: int,
    i_val: int,
    comp: int,
    t: int,
    j_val: int,
    hi: int,
    m_word: int,
    m_ideal: Cut,
    num0: int,
    mass0: int,
    mg0: bool,
    k0: nat,
    pre: ThreadState,
    v0: IdealValues,
    ev0: Seq<MemoryEvent>,
) -> (out: (nat, ThreadState, IdealValues, Seq<MemoryEvent>, int, int))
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
        0 <= t <= t_max as int <= 64,
        online_acc_inv(
            ctx.target_arch,
            view.seq_len as int,
            t_max,
            view_samples(view, q_row, kv_head, mask_kind, i_val, comp),
            t,
            j_val,
            m_word,
            num0,
            mass0,
            mg0,
        ),
        ({
            let fj = view_samples(view, q_row, kv_head, mask_kind, i_val, comp).fold(
                0,
                j_val,
                m_ideal,
            );
            ideal_reg(pre, v0, al.num_f) == Some(fj.numerator) && ideal_reg(pre, v0, al.mass_f)
                == Some(fj.mass)
        }),
    ensures
        ({
            let (dk, end, vend, evend, num1, mass1) = out;
            let xs = view_samples(view, q_row, kv_head, mask_kind, i_val, comp);
            let scores = view_scores(view, ctx.target_arch, q_row, kv_head);
            let fj1 = xs.fold(0, j_val + 1, m_ideal);
            &&& next_prefix(lines, ctx, init, k0 + dk, end)
            &&& spec_trace_state_after(lines, ctx, init, k0 + dk) == end
            &&& ideal_after(lines, ctx, init, k0 + dk) == Some(vend)
            &&& spec_collect_trace_events(lines, ctx, init, k0 + dk) == evend
            &&& spec_state_well_formed(end)
            &&& end.pc == al.start_pc as nat && end.mem == view.mem && end.h.len() == pre.h.len()
            &&& vend.words == Map::<int, Cut>::empty()
            &&& end.r.len() == pre.r.len() && end.rd.len() == pre.rd.len() && end.f.len()
                == pre.f.len() && end.p.len() == pre.p.len()
            &&& end.r[al.j_r.id as int] == Some(j_val + 1)
            &&& end.f[al.m_f.id as int] == Some(m_word)
            &&& end.f[al.num_f.id as int] == Some(num1)
            &&& end.f[al.mass_f.id as int] == Some(mass1)
            &&& ideal_reg(end, vend, al.m_f) == Some(m_ideal)
            &&& ideal_reg(end, vend, al.num_f) == Some(fj1.numerator)
            &&& ideal_reg(end, vend, al.mass_f) == Some(fj1.mass)
            &&& online_acc_inv(
                ctx.target_arch,
                view.seq_len as int,
                t_max,
                xs,
                t,
                j_val + 1,
                m_word,
                num1,
                mass1,
                mg0 || (mask_kind.active(i_val, j_val) && Storage::F32.decode(scores[j_val])
                    == Storage::F32.decode(m_word)),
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
            &&& view.all_reads_valid(evend)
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
    hide(add_rn_f32);
    hide(fma_rn_f32);
    hide(DotBlock::valid_in);
    hide(ThreadMemView::valid);
    let arch = ctx.target_arch;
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
    let (dw_steps, s11, v11, ev6, v_bits, ww, wi) = lemma_exec_acc_iter_weight(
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
    );
    let k11 = k0 + dw_steps;
    let vw = v_bits * 65536;
    let dots = view_dots(view, q_row, kv_head);
    let scores = view_scores(view, arch, q_row, kv_head);
    let active = view_active(view, mask_kind, i_val);
    let v_words = view_v_words(view, kv_head, comp);
    let xs = view_samples(view, q_row, kv_head, mask_kind, i_val, comp);
    let act = active[j_val];
    lemma_view_row_ready(view, arch, mask_kind, q_row, kv_head, i_val, comp);

    lemma_online_key_step(
        arch,
        view.seq_len as int,
        t_max,
        dots,
        scores,
        active,
        v_words,
        t,
        j_val,
        m_word,
        num0,
        mass0,
        ww,
        mg0,
    );
    lemma_f32_ops_comm(arch, ww, vw, num0);
    lemma_f32_ops_comm(arch, mass0, ww, 0);
    lemma_widen_value(v_bits);
    assert(xs.wf()) by {
        assert forall|j: int| 0 <= j < view.seq_len as int implies (#[trigger] xs.scores[j]).wf()
            && xs.values[j].wf() by {
            assert(scale::scaled(dots[j], scores[j]));
            lemma_point(Storage::F32.decode(v_words[j]));
        }
    }
    lemma_fold(xs, 0, j_val, m_ideal);
    let fj = xs.fold(0, j_val, m_ideal);
    let fj1 = xs.fold(0, j_val + 1, m_ideal);
    let v_cut = Cut::point(Storage::Bf16.decode(v_bits));
    assert(wi.mul(v_cut).add(fj.numerator) == fj1.numerator && v_cut.mul(wi).add(fj.numerator)
        == fj1.numerator && fj.mass.add(wi) == fj1.mass && wi.add(fj.mass) == fj1.mass) by {
        lemma_point(0real);
        lemma_point(Storage::Bf16.decode(v_bits));
        if act {
            assert(scale::scaled(dots[j_val], scores[j_val]));
            addition::lemma_sub(scale::ideal(dots[j_val]), m_ideal);
            verimath_check::model_proofs::analysis::exponential::lemma_exp(
                scale::ideal(dots[j_val]).sub(m_ideal),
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

    let fma_inst = lines[w_pc as int]->Inst_inst;
    let fma_res = fma_rn_f32(arch, ww, vw, num0);
    assert(spec_scalar_result(fma_inst, arch, s11) == Ok(fma_res)) by {
        reveal(spec_scalar_result);
    }
    assert(ideal_transfer(fma_inst, s11, v11) == Some(
        write_ideal_reg(v11, al.num_f, Some(fj1.numerator)),
    )) by {
        reveal(ideal_transfer);
    }
    lemma_step_scalar_arith(
        lines,
        ctx,
        init,
        k11,
        s11,
        v11,
        ev6,
        fma_inst,
        al.num_f,
        fma_res,
        fj1.numerator,
    );
    let num1 = spec_scalar_word(fma_inst, ctx, s11)->Ok_0;
    let s12 = spec_with_pc(
        ThreadState {
            scalar_ordinal: s11.scalar_ordinal + 1,
            ..spec_set_f(s11, al.num_f.id, num1)
        },
        w_pc + 1,
    );
    let v12 = write_ideal_reg(v11, al.num_f, Some(fj1.numerator));

    let add_inst = lines[w_pc as int + 1]->Inst_inst;
    let add_res = add_rn_f32(arch, mass0, ww);
    assert(spec_scalar_result(add_inst, arch, s12) == Ok(add_res)) by {
        reveal(spec_scalar_result);
    }
    assert(ideal_transfer(add_inst, s12, v12) == Some(
        write_ideal_reg(v12, al.mass_f, Some(fj1.mass)),
    )) by {
        reveal(ideal_transfer);
    }
    lemma_step_scalar_arith(
        lines,
        ctx,
        init,
        k11 + 1,
        s12,
        v12,
        ev6,
        add_inst,
        al.mass_f,
        add_res,
        fj1.mass,
    );
    let mass1 = spec_scalar_word(add_inst, ctx, s12)->Ok_0;
    let s13 = spec_with_pc(
        ThreadState {
            scalar_ordinal: s12.scalar_ordinal + 1,
            ..spec_set_f(s12, al.mass_f.id, mass1)
        },
        w_pc + 2,
    );
    let v13 = write_ideal_reg(v12, al.mass_f, Some(fj1.mass));

    lemma_latch_back(lines, ctx, cl, init, k11 + 2, s13, v13, ev6, j_val, hi);
    let s14 = spec_with_pc(spec_set_r(s13, al.j_r.id, j_val + 1), pc);
    assert forall|id: u32| !al.clobbers_f(id) implies #[trigger] v13.regs.get(id) == v0.regs.get(
        id,
    ) by {
        assert(v11.regs.get(id) == v0.regs.get(id));
        assert(v12.regs.get(id) == v11.regs.get(id));
    }
    ((k11 + 4 - k0) as nat, s14, v13, ev6, num1, mass1)
}

/// O(1) inductive execution of `AccLoopProg` over `lo..hi` (including loop exit).
pub(super) proof fn lemma_exec_acc_loop(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    init: ThreadState,
    view: ThreadMemView,
    al: AccLoopProg,
    mask_kind: MaskKind,
    t_max: u32,
    q_row: int,
    kv_head: int,
    i_val: int,
    comp: int,
    t: int,
    lo: int,
    hi: int,
    m_word: int,
    m_ideal: Cut,
    num0: int,
    mass0: int,
    mg0: bool,
    k0: nat,
    pre: ThreadState,
    v0: IdealValues,
    ev0: Seq<MemoryEvent>,
) -> (out: (nat, ThreadState, IdealValues, Seq<MemoryEvent>, int, int, bool))
    requires
        spec_labels_unique(lines),
        al.valid_in(lines, mask_kind),
        view.valid(),
        mask_kind.well_formed(),
        0 <= q_row < (view.batch_prod * view.heads * view.seq_len) as int,
        0 <= kv_head < (view.batch_prod * view.kv_heads) as int,
        0 <= i_val < view.seq_len as int && 0 <= comp < 128,
        0 <= t <= t_max as int <= 64,
        0 <= lo <= hi <= view.seq_len as int,
        Storage::F32.finite(m_word) && -16real <= Storage::F32.decode(m_word) <= 16real,
        forall|j: int|
            lo <= j < hi && mask_kind.active(i_val, j) ==> Storage::F32.decode(
                #[trigger] view_scores(view, ctx.target_arch, q_row, kv_head)[j],
            ) <= Storage::F32.decode(m_word),
        m_ideal.wf(),
        online_acc_inv(
            ctx.target_arch,
            view.seq_len as int,
            t_max,
            view_samples(view, q_row, kv_head, mask_kind, i_val, comp),
            t,
            lo,
            m_word,
            num0,
            mass0,
            mg0,
        ),
        spec_state_well_formed(pre),
        pre.pc == al.start_pc as nat && pre.mem == view.mem,
        v0.words == Map::<int, Cut>::empty(),
        al.j_r.id < pre.r.len() && al.end_r.id < pre.r.len() && al.dot.row_r.id < pre.r.len()
            && al.dot.d_r.id < pre.r.len() && al.dot.width_r.id < pre.r.len() && al.dot.i_r.id
            < pre.r.len(),
        al.v_ptr_rd.id < pre.rd.len() && al.comp_rd.id < pre.rd.len() && al.v_bytes_rd.id
            < pre.rd.len() && al.v_row_rd.id < pre.rd.len() && al.v_addr_rd.id < pre.rd.len()
            && al.dot.k_ptr_rd.id < pre.rd.len() && al.dot.q_row_rd.id < pre.rd.len()
            && al.dot.k_bytes_rd.id < pre.rd.len() && al.dot.k_row_rd.id < pre.rd.len()
            && al.dot.off_rd.id < pre.rd.len() && al.dot.q_addr_rd.id < pre.rd.len()
            && al.dot.k_addr_rd.id < pre.rd.len(),
        al.m_f.id < pre.f.len() && al.num_f.id < pre.f.len() && al.mass_f.id < pre.f.len()
            && al.v_f.id < pre.f.len() && al.diff_f.id < pre.f.len() && al.arg_f.id < pre.f.len()
            && al.exp_f.id < pre.f.len() && al.dot.dot_f.id < pre.f.len() && al.dot.q_f.id
            < pre.f.len() && al.dot.k_f.id < pre.f.len() && al.dot.score_f.id < pre.f.len(),
        al.v_tmp_h.id < pre.h.len() && al.dot.q_tmp_h.id < pre.h.len() && al.dot.k_tmp_h.id
            < pre.h.len(),
        al.loop_p.id < pre.p.len() && al.dot.loop_p.id < pre.p.len(),
        match al.selp_present {
            Some(sf) => sf.id < pre.f.len(),
            None => true,
        },
        match al.selp_zero {
            Some(sf) => sf.id < pre.f.len(),
            None => true,
        },
        match al.dot.mask {
            MaskProg::Full => true,
            MaskProg::CausalGt { mask_p } | MaskProg::CausalLt { mask_p } => mask_p.id
                < pre.p.len(),
            MaskProg::WindowGe { tmp_r, mask_p, .. } | MaskProg::WindowGt { tmp_r, mask_p, .. } => {
                tmp_r.id < pre.r.len() && mask_p.id < pre.p.len()
            },
        },
        match al.dot.key_row_calc {
            KeyRowCalc::Mad { kv_head_r, seq_op } => kv_head_r.id < pre.r.len()
                && pre.r[kv_head_r.id as int] == Some(kv_head) && seq_op.holds(
                pre,
                view.seq_len as int,
            ),
            KeyRowCalc::Add { kv_base_r } => kv_base_r.id < pre.r.len()
                && pre.r[kv_base_r.id as int] == Some(kv_head * (view.seq_len as int)),
        },
        pre.r[al.j_r.id as int] == Some(lo),
        pre.r[al.end_r.id as int] == Some(hi),
        pre.r[al.dot.width_r.id as int] == Some(128),
        pre.r[al.dot.i_r.id as int] == Some(i_val),
        pre.rd[al.dot.k_ptr_rd.id as int] == Some(view.k_base),
        pre.rd[al.dot.q_row_rd.id as int] == Some(view.q_base + 2 * (q_row * 128)),
        pre.rd[al.v_ptr_rd.id as int] == Some(view.v_base),
        pre.rd[al.comp_rd.id as int] == Some(comp * 2),
        pre.f[al.m_f.id as int] == Some(m_word),
        pre.f[al.num_f.id as int] == Some(num0),
        pre.f[al.mass_f.id as int] == Some(mass0),
        ideal_reg(pre, v0, al.m_f) == Some(m_ideal),
        ({
            let fl = view_samples(view, q_row, kv_head, mask_kind, i_val, comp).fold(
                0,
                lo,
                m_ideal,
            );
            ideal_reg(pre, v0, al.num_f) == Some(fl.numerator) && ideal_reg(pre, v0, al.mass_f)
                == Some(fl.mass)
        }),
        next_prefix(lines, ctx, init, k0, pre),
        ideal_after(lines, ctx, init, k0) == Some(v0),
        spec_collect_trace_events(lines, ctx, init, k0) == ev0,
        view.all_reads_valid(ev0),
    ensures
        ({
            let (dk, end, vend, evend, num_end, mass_end, mg_end) = out;
            let xs = view_samples(view, q_row, kv_head, mask_kind, i_val, comp);
            let scores = view_scores(view, ctx.target_arch, q_row, kv_head);
            let fh = xs.fold(0, hi, m_ideal);
            &&& next_prefix(lines, ctx, init, k0 + dk, end)
            &&& spec_trace_state_after(lines, ctx, init, k0 + dk) == end
            &&& ideal_after(lines, ctx, init, k0 + dk) == Some(vend)
            &&& spec_collect_trace_events(lines, ctx, init, k0 + dk) == evend
            &&& spec_state_well_formed(end)
            &&& end.pc == al.end_pc() && end.mem == view.mem && end.h.len() == pre.h.len()
            &&& vend.words == Map::<int, Cut>::empty()
            &&& end.r.len() == pre.r.len() && end.rd.len() == pre.rd.len() && end.f.len()
                == pre.f.len() && end.p.len() == pre.p.len()
            &&& end.f[al.m_f.id as int] == Some(m_word)
            &&& end.f[al.num_f.id as int] == Some(num_end)
            &&& end.f[al.mass_f.id as int] == Some(mass_end)
            &&& ideal_reg(end, vend, al.m_f) == Some(m_ideal)
            &&& ideal_reg(end, vend, al.num_f) == Some(fh.numerator)
            &&& ideal_reg(end, vend, al.mass_f) == Some(fh.mass)
            &&& mg_end == (mg0 || exists|j: int|
                lo <= j < hi && mask_kind.active(i_val, j) && Storage::F32.decode(
                    #[trigger] scores[j],
                ) == Storage::F32.decode(m_word))
            &&& online_acc_inv(
                ctx.target_arch,
                view.seq_len as int,
                t_max,
                xs,
                t,
                hi,
                m_word,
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
    hide(online_acc_inv);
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
        lemma_header_exit(lines, ctx, cl, init, k0, pre, v0, ev0, hi, hi);
        let post = spec_with_pc(spec_set_p(pre, al.loop_p.id, false), al.end_pc());
        (4, post, v0, ev0, num0, mass0, mg0)
    } else {
        let (d1, mid, vmid, evmid, n1, m1) = lemma_exec_acc_iter(
            lines,
            ctx,
            init,
            view,
            al,
            mask_kind,
            t_max,
            q_row,
            kv_head,
            i_val,
            comp,
            t,
            lo,
            hi,
            m_word,
            m_ideal,
            num0,
            mass0,
            mg0,
            k0,
            pre,
            v0,
            ev0,
        );
        let scores = view_scores(view, ctx.target_arch, q_row, kv_head);
        let mg1 = mg0 || (mask_kind.active(i_val, lo) && Storage::F32.decode(scores[lo])
            == Storage::F32.decode(m_word));
        let (d2, end, vend, evend, n_end, m_end, mg_end) = lemma_exec_acc_loop(
            lines,
            ctx,
            init,
            view,
            al,
            mask_kind,
            t_max,
            q_row,
            kv_head,
            i_val,
            comp,
            t,
            lo + 1,
            hi,
            m_word,
            m_ideal,
            n1,
            m1,
            mg1,
            k0 + d1,
            mid,
            vmid,
            evmid,
        );
        (d1 + d2, end, vend, evend, n_end, m_end, mg_end)
    }
}

} // verus!
