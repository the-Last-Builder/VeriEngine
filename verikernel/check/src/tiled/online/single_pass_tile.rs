//! Single-tile O(1) execution proof for `SinglePassProg`, split cleanly into
//! Phase 1 (`lemma_single_pass_tile_max`: outer header, tile bound, `m_prev`,
//! max loop) and Phase 2 (`lemma_single_pass_tile_step`: rescale, acc loop,
//! outer latch).
use super::dot_match::*;
use super::err_online::*;
use super::loop_acc::*;
use super::loop_epilogue::*;
use super::loop_max::*;
use super::prologue_sym::*;
use super::single_pass_match::*;
use super::spec_types::*;
use super::steps::*;
use verikernel_model::counted_loop::*;
use verikernel_model::effects::element;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::machine::*;
use verikernel_model::operational::*;
use verimath_model::analysis::Cut;
use verimath_model::opspec::Storage;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

pub(super) open spec fn tile_inv(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    init: ThreadState,
    view: ThreadMemView,
    sp: &SinglePassProg,
    mask_kind: MaskKind,
    q_row: int,
    kv_head: int,
    i_val: int,
    comp: int,
    t: int,
    m_word: int,
    m_ideal: Cut,
    num: int,
    mass: int,
    k0: nat,
    st: ThreadState,
    v: IdealValues,
    ev: Seq<MemoryEvent>,
) -> bool {
    let bc = sp.bc as int;
    let seq_len = view.seq_len as int;
    let k_done = if t * bc <= seq_len {
        t * bc
    } else {
        seq_len
    };
    let has_act = exists|j: int| 0 <= j < k_done && mask_kind.active(i_val, j);
    let xs = view_samples(view, q_row, kv_head, mask_kind, i_val, comp);
    let fk = xs.fold(0, k_done, m_ideal);
    let out_w = element::width(view.out_dtype) as int;
    &&& 0 <= t <= sp.t_max as int
    &&& (t > 0 ==> (t - 1) * bc < seq_len)
    &&& spec_state_well_formed(st)
    &&& st.pc == sp.outer_pc() && st.mem == view.mem
    &&& st.r.len() == init.r.len() && st.rd.len() == init.rd.len() && st.f.len() == init.f.len()
        && st.h.len() == init.h.len() && st.p.len() == init.p.len()
    &&& v.words == Map::<int, Cut>::empty()
    &&& st.r[sp.tile_j_r.id as int] == Some(t * bc)
    &&& st.r[sp.end_r.id as int] == Some(seq_len)
    &&& st.r[sp.max_loop.dot.width_r.id as int] == Some(128)
    &&& st.r[sp.max_loop.dot.i_r.id as int] == Some(i_val)
    &&& st.r[sp.acc_loop.dot.width_r.id as int] == Some(128)
    &&& st.r[sp.acc_loop.dot.i_r.id as int] == Some(i_val)
    &&& match sp.max_loop.dot.key_row_calc {
        KeyRowCalc::Mad { kv_head_r, seq_op } => st.r[kv_head_r.id as int] == Some(kv_head)
            && seq_op.holds(st, seq_len),
        KeyRowCalc::Add { .. } => false,
    }
    &&& match sp.acc_loop.dot.key_row_calc {
        KeyRowCalc::Mad { kv_head_r, seq_op } => st.r[kv_head_r.id as int] == Some(kv_head)
            && seq_op.holds(st, seq_len),
        KeyRowCalc::Add { .. } => false,
    }
    &&& st.rd[sp.max_loop.dot.k_ptr_rd.id as int] == Some(view.k_base)
    &&& st.rd[sp.max_loop.dot.q_row_rd.id as int] == Some(view.q_base + 2 * (q_row * 128))
    &&& st.rd[sp.acc_loop.dot.k_ptr_rd.id as int] == Some(view.k_base)
    &&& st.rd[sp.acc_loop.dot.q_row_rd.id as int] == Some(view.q_base + 2 * (q_row * 128))
    &&& st.rd[sp.acc_loop.v_ptr_rd.id as int] == Some(view.v_base)
    &&& st.rd[sp.acc_loop.comp_rd.id as int] == Some(comp * 2)
    &&& st.rd[sp.epilogue.out_rd.id as int] == Some(view.out_base + out_w * (q_row * 128 + comp))
    &&& Storage::F32.finite(m_word) && -16real <= Storage::F32.decode(m_word) <= 16real
    &&& (!has_act ==> Storage::F32.decode(m_word) == -16real)
    &&& m_ideal.wf()
    &&& st.f[sp.m_f.id as int] == Some(m_word)
    &&& st.f[sp.num_f.id as int] == Some(num)
    &&& st.f[sp.mass_f.id as int] == Some(mass)
    &&& ideal_reg(st, v, sp.m_f) == Some(m_ideal)
    &&& ideal_reg(st, v, sp.num_f) == Some(fk.numerator)
    &&& ideal_reg(st, v, sp.mass_f) == Some(fk.mass)
    &&& online_acc_inv(
        ctx.target_arch,
        seq_len,
        sp.t_max,
        xs,
        t,
        k_done,
        m_word,
        num,
        mass,
        has_act,
    )
    &&& next_prefix(lines, ctx, init, k0, st)
    &&& ideal_after(lines, ctx, init, k0) == Some(v)
    &&& spec_collect_trace_events(lines, ctx, init, k0) == ev
    &&& view.all_reads_valid(ev)
}

proof fn lemma_single_pass_tile_max(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    init: ThreadState,
    view: ThreadMemView,
    sp: &SinglePassProg,
    mask_kind: MaskKind,
    seq_mult: u64,
    q_row: int,
    kv_head: int,
    i_val: int,
    comp: int,
    t: int,
    m0: int,
    mi0: Cut,
    num0: int,
    mass0: int,
    k0: nat,
    pre: ThreadState,
    v0: IdealValues,
    ev0: Seq<MemoryEvent>,
) -> (out: (nat, ThreadState, IdealValues, Seq<MemoryEvent>, int, Cut))
    requires
        spec_labels_unique(lines),
        view.valid(),
        mask_kind.well_formed(),
        seq_mult > 0 && (view.seq_len as int) % (seq_mult as int) == 0,
        sp.valid_in(
            lines,
            mask_kind,
            seq_mult,
            init.r.len(),
            init.rd.len(),
            init.f.len(),
            init.h.len(),
            init.p.len(),
        ),
        0 <= q_row < (view.batch_prod * view.heads * view.seq_len) as int,
        0 <= kv_head < (view.batch_prod * view.kv_heads) as int,
        0 <= i_val < view.seq_len as int && 0 <= comp < 128,
        t * (sp.bc as int) < view.seq_len as int,
        t < sp.t_max as int,
        tile_inv(
            lines,
            ctx,
            init,
            view,
            sp,
            mask_kind,
            q_row,
            kv_head,
            i_val,
            comp,
            t,
            m0,
            mi0,
            num0,
            mass0,
            k0,
            pre,
            v0,
            ev0,
        ),
    ensures
        ({
            let (dk1, s6, v6, ev6, m1, mi1) = out;
            let lo = t * (sp.bc as int);
            let seq_len = view.seq_len as int;
            let hi = if lo + sp.bc as int <= seq_len {
                lo + sp.bc as int
            } else {
                seq_len
            };
            let xs = view_samples(view, q_row, kv_head, mask_kind, i_val, comp);
            let fl = xs.fold(0, lo, mi0);
            let scores = view_scores(view, ctx.target_arch, q_row, kv_head);
            let out_w = element::width(view.out_dtype) as int;
            &&& next_prefix(lines, ctx, init, k0 + dk1, s6)
            &&& spec_trace_state_after(lines, ctx, init, k0 + dk1) == s6
            &&& ideal_after(lines, ctx, init, k0 + dk1) == Some(v6)
            &&& spec_collect_trace_events(lines, ctx, init, k0 + dk1) == ev6
            &&& spec_state_well_formed(s6)
            &&& s6.pc == sp.max_loop.end_pc() && s6.mem == view.mem
            &&& s6.r.len() == init.r.len() && s6.rd.len() == init.rd.len() && s6.f.len()
                == init.f.len() && s6.h.len() == init.h.len() && s6.p.len() == init.p.len()
            &&& v6.words == Map::<int, Cut>::empty()
            &&& s6.r[sp.tile_j_r.id as int] == Some(lo)
            &&& s6.r[sp.tile_end_r.id as int] == Some(hi)
            &&& s6.r[sp.end_r.id as int] == Some(seq_len)
            &&& s6.r[sp.max_loop.dot.width_r.id as int] == Some(128)
            &&& s6.r[sp.max_loop.dot.i_r.id as int] == Some(i_val)
            &&& s6.r[sp.acc_loop.dot.width_r.id as int] == Some(128)
            &&& s6.r[sp.acc_loop.dot.i_r.id as int] == Some(i_val)
            &&& match sp.max_loop.dot.key_row_calc {
                KeyRowCalc::Mad { kv_head_r, seq_op } => s6.r[kv_head_r.id as int] == Some(kv_head)
                    && seq_op.holds(s6, seq_len),
                KeyRowCalc::Add { .. } => false,
            }
            &&& match sp.acc_loop.dot.key_row_calc {
                KeyRowCalc::Mad { kv_head_r, seq_op } => s6.r[kv_head_r.id as int] == Some(kv_head)
                    && seq_op.holds(s6, seq_len),
                KeyRowCalc::Add { .. } => false,
            }
            &&& s6.rd[sp.max_loop.dot.k_ptr_rd.id as int] == Some(view.k_base)
            &&& s6.rd[sp.max_loop.dot.q_row_rd.id as int] == Some(view.q_base + 2 * (q_row * 128))
            &&& s6.rd[sp.acc_loop.dot.k_ptr_rd.id as int] == Some(view.k_base)
            &&& s6.rd[sp.acc_loop.dot.q_row_rd.id as int] == Some(view.q_base + 2 * (q_row * 128))
            &&& s6.rd[sp.acc_loop.v_ptr_rd.id as int] == Some(view.v_base)
            &&& s6.rd[sp.acc_loop.comp_rd.id as int] == Some(comp * 2)
            &&& s6.rd[sp.epilogue.out_rd.id as int] == Some(
                view.out_base + out_w * (q_row * 128 + comp),
            )
            &&& s6.f[sp.m_prev_f.id as int] == Some(m0)
            &&& s6.f[sp.m_f.id as int] == Some(m1)
            &&& s6.f[sp.num_f.id as int] == Some(num0)
            &&& s6.f[sp.mass_f.id as int] == Some(mass0)
            &&& ideal_reg(s6, v6, sp.m_prev_f) == Some(mi0)
            &&& ideal_reg(s6, v6, sp.m_f) == Some(mi1)
            &&& ideal_reg(s6, v6, sp.num_f) == Some(fl.numerator)
            &&& ideal_reg(s6, v6, sp.mass_f) == Some(fl.mass)
            &&& mi1.wf() && Storage::F32.finite(m1)
            &&& Storage::F32.decode(m0) <= Storage::F32.decode(m1) <= 16real
            &&& (forall|j: int|
                lo <= j < hi && mask_kind.active(i_val, j) ==> Storage::F32.decode(
                    #[trigger] scores[j],
                ) <= Storage::F32.decode(m1))
            &&& (Storage::F32.decode(m1) == Storage::F32.decode(m0) || exists|j: int|
                lo <= j < hi && mask_kind.active(i_val, j) && Storage::F32.decode(
                    #[trigger] scores[j],
                ) == Storage::F32.decode(m1))
            &&& view.all_reads_valid(ev6)
        }),
{
    hide(spec_step);
    hide(spec_trace_state_after);
    hide(spec_collect_trace_events);
    hide(ideal_after);
    hide(ideal_step);
    hide(next_prefix);
    hide(spec_state_well_formed);
    hide(online_acc_inv);
    hide(DotBlock::valid_in);
    hide(MaxLoopProg::valid_in);
    hide(RescaleProg::valid_in);
    hide(AccLoopProg::valid_in);
    hide(EpilogueProg::valid_in);
    hide(ThreadMemView::valid);
    hide(view_samples);
    let bc = sp.bc as int;
    let seq_len = view.seq_len as int;
    let lo = t * bc;
    let hi = if lo + bc <= seq_len {
        lo + bc
    } else {
        seq_len
    };
    let opc = sp.outer_pc();
    let spc = sp.save_pc();
    let latch_pc = sp.acc_loop.end_pc();
    let cl = CountedLoop {
        header: opc,
        latch: latch_pc,
        label: sp.l_outer_head,
        iv: sp.tile_j_r,
        limit: sp.end_r,
        cond_pred: sp.outer_p,
        step: sp.bc,
    };
    assert(opc + 3 <= spc && spc + 2 < sp.max_loop.end_pc() && sp.max_loop.end_pc() + 6 < latch_pc
        && latch_pc + 3 <= lines.len() && 0 < seq_len <= 65536 && sp.max_loop.j_r.id
        != sp.max_loop.dot.width_r.id && sp.max_loop.j_r.id != sp.max_loop.dot.i_r.id
        && sp.max_loop.j_r.id != sp.tile_end_r.id) by {
        reveal(MaxLoopProg::valid_in);
        reveal(AccLoopProg::valid_in);
        reveal(DotBlock::valid_in);
        reveal(ThreadMemView::valid);
    }
    lemma_header_enter(lines, ctx, cl, init, k0, pre, v0, ev0, lo, seq_len);
    let s1 = spec_with_pc(spec_set_p(pre, sp.outer_p.id, true), opc + 3);
    lemma_step_add_u32_imm(
        lines,
        ctx,
        init,
        k0 + 3,
        s1,
        v0,
        ev0,
        sp.tile_end_r,
        sp.tile_j_r,
        sp.bc,
        lo,
    );
    let s2 = spec_with_pc(spec_set_r(s1, sp.tile_end_r.id, lo + bc), opc + 4);
    let (dm, s3) = if sp.has_min {
        let ml = if sp.min_comm {
            sp.end_r
        } else {
            sp.tile_end_r
        };
        let mr = if sp.min_comm {
            sp.tile_end_r
        } else {
            sp.end_r
        };
        let mlv = if sp.min_comm {
            seq_len
        } else {
            lo + bc
        };
        let mrv = if sp.min_comm {
            lo + bc
        } else {
            seq_len
        };
        lemma_step_min_u32(lines, ctx, init, k0 + 4, s2, v0, ev0, sp.tile_end_r, ml, mr, mlv, mrv);
        (1nat, spec_with_pc(spec_set_r(s2, sp.tile_end_r.id, hi), spc))
    } else {
        assert(lo + bc <= seq_len) by {
            lemma_mod_multiples_basic(t, bc);
            assert(seq_len % bc == 0) by {
                lemma_fundamental_div_mod(seq_len, seq_mult as int);
                lemma_fundamental_div_mod(seq_mult as int, bc);
                assert(seq_len == ((seq_len / (seq_mult as int)) * ((seq_mult as int) / bc)) * bc)
                    by (nonlinear_arith)
                    requires
                        seq_len == (seq_mult as int) * (seq_len / (seq_mult as int)),
                        seq_mult as int == bc * ((seq_mult as int) / bc),
                ;
                lemma_mod_multiples_basic(
                    (seq_len / (seq_mult as int)) * ((seq_mult as int) / bc),
                    bc,
                );
            }
            lemma_fundamental_div_mod(seq_len, bc);
            assert(t < seq_len / bc) by (nonlinear_arith)
                requires
                    lo == t * bc,
                    lo < seq_len,
                    seq_len == bc * (seq_len / bc),
                    bc > 0,
            ;
            assert(lo + bc <= seq_len) by (nonlinear_arith)
                requires
                    lo == t * bc,
                    t + 1 <= seq_len / bc,
                    seq_len == bc * (seq_len / bc),
                    bc > 0,
            ;
        }
        (0nat, s2)
    };
    let k3 = k0 + 4 + dm;
    lemma_step_mov_f32_reg(lines, ctx, init, k3, s3, v0, ev0, sp.m_prev_f, sp.m_f, m0, mi0);
    let s4 = spec_with_pc(spec_set_f(s3, sp.m_prev_f.id, m0), spc + 1);
    let v4 = write_ideal_reg(v0, sp.m_prev_f, v0.regs.get(sp.m_f.id));
    lemma_step_mov_u32(
        lines,
        ctx,
        init,
        k3 + 1,
        s4,
        v4,
        ev0,
        sp.max_loop.j_r,
        U32Operand::Reg { reg: sp.tile_j_r },
        lo,
    );
    let s5 = spec_with_pc(spec_set_r(s4, sp.max_loop.j_r.id, lo), spc + 2);
    let (d_max, s6, v6, ev6, m1, mi1) = lemma_exec_max_loop(
        lines,
        ctx,
        init,
        view,
        sp.max_loop,
        mask_kind,
        q_row,
        kv_head,
        i_val,
        lo,
        hi,
        m0,
        mi0,
        k3 + 2,
        s5,
        v4,
        ev0,
    );
    assert(v6.regs.get(sp.m_prev_f.id) == v4.regs.get(sp.m_prev_f.id) && v6.regs.get(sp.num_f.id)
        == v4.regs.get(sp.num_f.id) && v6.regs.get(sp.mass_f.id) == v4.regs.get(sp.mass_f.id));
    ((k3 + 2 + d_max - k0) as nat, s6, v6, ev6, m1, mi1)
}

pub(super) proof fn lemma_single_pass_tile_step(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    init: ThreadState,
    view: ThreadMemView,
    sp: &SinglePassProg,
    mask_kind: MaskKind,
    seq_mult: u64,
    q_row: int,
    kv_head: int,
    i_val: int,
    comp: int,
    t: int,
    m0: int,
    mi0: Cut,
    num0: int,
    mass0: int,
    k0: nat,
    pre: ThreadState,
    v0: IdealValues,
    ev0: Seq<MemoryEvent>,
) -> (out: (nat, ThreadState, IdealValues, Seq<MemoryEvent>, int, Cut, int, int))
    requires
        spec_labels_unique(lines),
        view.valid(),
        mask_kind.well_formed(),
        seq_mult > 0 && (view.seq_len as int) % (seq_mult as int) == 0,
        sp.valid_in(
            lines,
            mask_kind,
            seq_mult,
            init.r.len(),
            init.rd.len(),
            init.f.len(),
            init.h.len(),
            init.p.len(),
        ),
        0 <= q_row < (view.batch_prod * view.heads * view.seq_len) as int,
        0 <= kv_head < (view.batch_prod * view.kv_heads) as int,
        0 <= i_val < view.seq_len as int && 0 <= comp < 128,
        t * (sp.bc as int) < view.seq_len as int,
        t < sp.t_max as int,
        tile_inv(
            lines,
            ctx,
            init,
            view,
            sp,
            mask_kind,
            q_row,
            kv_head,
            i_val,
            comp,
            t,
            m0,
            mi0,
            num0,
            mass0,
            k0,
            pre,
            v0,
            ev0,
        ),
    ensures
        ({
            let (dk, end, vend, evend, m1, mi1, num1, mass1) = out;
            tile_inv(
                lines,
                ctx,
                init,
                view,
                sp,
                mask_kind,
                q_row,
                kv_head,
                i_val,
                comp,
                t + 1,
                m1,
                mi1,
                num1,
                mass1,
                k0 + dk,
                end,
                vend,
                evend,
            )
        }),
{
    hide(spec_step);
    hide(spec_trace_state_after);
    hide(spec_collect_trace_events);
    hide(ideal_after);
    hide(ideal_step);
    hide(next_prefix);
    hide(spec_state_well_formed);
    hide(online_acc_inv);
    hide(DotBlock::valid_in);
    hide(MaxLoopProg::valid_in);
    hide(RescaleProg::valid_in);
    hide(AccLoopProg::valid_in);
    hide(EpilogueProg::valid_in);
    hide(ThreadMemView::valid);
    hide(view_samples);
    let bc = sp.bc as int;
    let seq_len = view.seq_len as int;
    let lo = t * bc;
    let hi = if lo + bc <= seq_len {
        lo + bc
    } else {
        seq_len
    };
    let opc = sp.outer_pc();
    let latch_pc = sp.acc_loop.end_pc();
    let cl = CountedLoop {
        header: opc,
        latch: latch_pc,
        label: sp.l_outer_head,
        iv: sp.tile_j_r,
        limit: sp.end_r,
        cond_pred: sp.outer_p,
        step: sp.bc,
    };
    assert(opc + 3 <= sp.save_pc() && sp.save_pc() + 2 < sp.max_loop.end_pc()
        && sp.max_loop.end_pc() + 6 < latch_pc && latch_pc + 3 <= lines.len() && 0 < seq_len
        <= 65536 && sp.acc_loop.j_r.id != sp.acc_loop.dot.width_r.id && sp.acc_loop.j_r.id
        != sp.acc_loop.dot.i_r.id && sp.acc_loop.j_r.id != sp.tile_end_r.id) by {
        reveal(MaxLoopProg::valid_in);
        reveal(AccLoopProg::valid_in);
        reveal(DotBlock::valid_in);
        reveal(ThreadMemView::valid);
    }
    let (dk1, s6, v6, ev6, m1, mi1) = lemma_single_pass_tile_max(
        lines,
        ctx,
        init,
        view,
        sp,
        mask_kind,
        seq_mult,
        q_row,
        kv_head,
        i_val,
        comp,
        t,
        m0,
        mi0,
        num0,
        mass0,
        k0,
        pre,
        v0,
        ev0,
    );
    let k6 = k0 + dk1;
    let has_act0 = exists|j: int| 0 <= j < lo && mask_kind.active(i_val, j);
    let (s7, v7, num_r, mass_r) = lemma_exec_rescale(
        lines,
        ctx,
        init,
        view,
        sp.rescale,
        mask_kind,
        sp.t_max,
        q_row,
        kv_head,
        i_val,
        comp,
        t,
        lo,
        m0,
        m1,
        mi0,
        mi1,
        num0,
        mass0,
        has_act0,
        k6,
        s6,
        v6,
        ev6,
    );
    lemma_step_mov_u32(
        lines,
        ctx,
        init,
        k6 + 5,
        s7,
        v7,
        ev6,
        sp.acc_loop.j_r,
        U32Operand::Reg { reg: sp.tile_j_r },
        lo,
    );
    let s8 = spec_with_pc(spec_set_r(s7, sp.acc_loop.j_r.id, lo), sp.max_loop.end_pc() + 6);
    let mg_mid = has_act0 && Storage::F32.decode(m0) == Storage::F32.decode(m1);
    let (d_acc, s9, v9, ev9, num1, mass1, mg1) = lemma_exec_acc_loop(
        lines,
        ctx,
        init,
        view,
        sp.acc_loop,
        mask_kind,
        sp.t_max,
        q_row,
        kv_head,
        i_val,
        comp,
        t + 1,
        lo,
        hi,
        m1,
        mi1,
        num_r,
        mass_r,
        mg_mid,
        k6 + 6,
        s8,
        v7,
        ev6,
    );
    let k9 = k6 + 6 + d_acc;
    lemma_latch_back(lines, ctx, cl, init, k9, s9, v9, ev9, lo, seq_len);
    let s10 = spec_with_pc(spec_set_r(s9, sp.tile_j_r.id, lo + bc), opc);

    let has_act1 = exists|j: int| 0 <= j < hi && mask_kind.active(i_val, j);
    lemma_view_row_ready(view, ctx.target_arch, mask_kind, q_row, kv_head, i_val, comp);
    let scores = view_scores(view, ctx.target_arch, q_row, kv_head);
    assert(mg1 == has_act1 && (!has_act1 ==> Storage::F32.decode(m1) == -16real)) by {
        if Storage::F32.decode(m1) == Storage::F32.decode(m0) {
            if has_act0 {
                assert(mg_mid && mg1 && has_act1);
            } else {
                assert(Storage::F32.decode(m0) == -16real);
                if has_act1 {
                    let jw = choose|j: int| 0 <= j < hi && mask_kind.active(i_val, j);
                    assert(lo <= jw < hi);
                    assert(verikernel_model::hardware::scalar::inner_product::scale::scaled(
                        view_dots(view, q_row, kv_head)[jw],
                        scores[jw],
                    ));
                    assert(Storage::F32.decode(scores[jw]) > -12real);
                    assert(Storage::F32.decode(scores[jw]) <= Storage::F32.decode(m1));
                    assert(false);
                }
                assert(!mg1);
            }
        } else {
            let jw = choose|j: int|
                lo <= j < hi && mask_kind.active(i_val, j) && Storage::F32.decode(
                    #[trigger] scores[j],
                ) == Storage::F32.decode(m1);
            assert(0 <= jw < hi && mask_kind.active(i_val, jw));
            assert(has_act1 && mg1);
        }
    }
    ((k9 + 2 - k0) as nat, s10, v9, ev9, m1, mi1, num1, mass1)
}

} // verus!
