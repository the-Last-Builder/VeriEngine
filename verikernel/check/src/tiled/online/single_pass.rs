//! O(1) outer-tile inductive proof for `SinglePassProg`, calling `prologue`,
//! `single_pass_tile`, and `loop_epilogue::lemma_exec_epilogue` to establish
//! unified `thread_run_ok`.
use super::dot_match::*;
use super::err::*;
use super::err_online::*;
use super::loop_acc::*;
use super::loop_epilogue::*;
use super::loop_max::*;
use super::prologue::*;
use super::prologue_sym::*;
pub use super::single_pass_match::*;
use super::single_pass_tile::*;
use super::spec_types::*;
use super::steps::*;
use verikernel_model::counted_loop::*;
use verikernel_model::effects::element;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::machine::*;
use verikernel_model::operational::*;
use verimath_check::model_proofs::rounding::*;
use verimath_model::analysis::Cut;
use verimath_model::opspec::value::*;
use verimath_model::opspec::Storage;
use verimath_model::rounding::*;
use verimath_model::CoreDy;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

proof fn lemma_single_pass_tiles(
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
) -> (out: (nat, ThreadState, IdealValues, Seq<MemoryEvent>, int, int, Cut, int, int))
    requires
        spec_labels_unique(lines),
        view.valid(),
        mask_kind.well_formed(),
        seq_mult > 0 && (view.seq_len as int) % (seq_mult as int) == 0,
        (view.seq_len as int + sp.bc as int - 1) / (sp.bc as int) <= sp.t_max as int,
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
            let (dk, end, vend, evend, t_end, m_end, mi_end, num_end, mass_end) = out;
            &&& t_end * (sp.bc as int) >= view.seq_len as int
            &&& tile_inv(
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
                t_end,
                m_end,
                mi_end,
                num_end,
                mass_end,
                k0 + dk,
                end,
                vend,
                evend,
            )
        }),
    decreases sp.t_max as int - t,
{
    hide(spec_step);
    hide(spec_trace_state_after);
    hide(spec_collect_trace_events);
    hide(ideal_after);
    hide(next_prefix);
    hide(spec_state_well_formed);
    hide(online_acc_inv);
    let bc = sp.bc as int;
    let seq_len = view.seq_len as int;
    if t * bc >= seq_len {
        (0, pre, v0, ev0, t, m0, mi0, num0, mass0)
    } else {
        assert(t < sp.t_max as int) by {
            lemma_fundamental_div_mod(seq_len + bc - 1, bc);
            lemma_mod_bound(seq_len + bc - 1, bc);
            assert(t < (seq_len + bc - 1) / bc) by (nonlinear_arith)
                requires
                    t * bc < seq_len,
                    bc > 0,
                    seq_len + bc - 1 == bc * ((seq_len + bc - 1) / bc) + (seq_len + bc - 1) % bc,
                    0 <= (seq_len + bc - 1) % bc < bc,
            ;
        }
        let (d1, mid, vmid, evmid, m1, mi1, num1, mass1) = lemma_single_pass_tile_step(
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
        let (d2, end, vend, evend, t_end, m_end, mi_end, num_end, mass_end) =
            lemma_single_pass_tiles(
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
            t + 1,
            m1,
            mi1,
            num1,
            mass1,
            k0 + d1,
            mid,
            vmid,
            evmid,
        );
        (d1 + d2, end, vend, evend, t_end, m_end, mi_end, num_end, mass_end)
    }
}

/// Complete O(1) per-thread execution proof for a matched `SinglePassProg`.
pub(super) proof fn lemma_exec_single_pass(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    init: ThreadState,
    view: ThreadMemView,
    sp: &SinglePassProg,
    mask_kind: MaskKind,
    s_max: u32,
    seq_mult: u64,
    abs_tol: CoreDy,
) -> (n_end: nat)
    requires
        spec_labels_unique(lines),
        view.valid(),
        sp.env.matches_view(view, ctx),
        mask_kind.well_formed(),
        0 < view.seq_len as int <= s_max as int <= 65536,
        seq_mult > 0 && (view.seq_len as int) % (seq_mult as int) == 0,
        (s_max as int + sp.bc as int - 1) / (sp.bc as int) <= sp.t_max as int,
        real_dy(online_budget_dy(s_max, sp.t_max, view.out_dtype)) <= real_dy(abs_tol),
        spec_state_well_formed(init),
        init.pc == 0 && init.mem == view.mem,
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
    ensures
        ({
            let (b, h, i, comp) = sp.env.layout.thread_coords_tuple(view, ctx);
            let q_row = (b * (view.heads as int) + h) * (view.seq_len as int) + i;
            let kv_head = b * (view.kv_heads as int) + h / (view.per_group as int);
            thread_run_ok(
                lines,
                ctx,
                init,
                view,
                mask_kind,
                abs_tol,
                q_row,
                kv_head,
                i,
                comp,
                n_end,
            )
        }),
{
    hide(spec_step);
    hide(spec_trace_state_after);
    hide(spec_collect_trace_events);
    hide(spec_trace_ends);
    hide(ideal_after);
    hide(next_prefix);
    hide(spec_state_well_formed);
    hide(online_acc_inv);
    hide(DotBlock::valid_in);
    hide(MaxLoopProg::valid_in);
    hide(RescaleProg::valid_in);
    hide(AccLoopProg::valid_in);
    hide(EpilogueProg::valid_in);
    hide(ThreadMemView::valid);
    hide(PrologueEnv::matches_view);
    hide(view_samples);
    let (b, h, i, comp) = sp.env.layout.thread_coords_tuple(view, ctx);
    let g = h / (view.per_group as int);
    let q_row = (b * (view.heads as int) + h) * (view.seq_len as int) + i;
    let kv_head = b * (view.kv_heads as int) + g;
    let pe = sp.p_end as nat;
    let ev0 = Seq::<MemoryEvent>::empty();
    let v0 = empty_ideal();

    let s_p = lemma_exec_prologue(lines, ctx, init, view, sp.env, pe, sp.sym_r@, sp.sym_rd@);
    lemma_prologue_coords_and_key_calc(
        view,
        sp.env,
        ctx,
        s_p,
        sp.sym_r@,
        sp.sym_rd@,
        sp.max_loop.dot.key_row_calc,
    );
    lemma_prologue_coords_and_key_calc(
        view,
        sp.env,
        ctx,
        s_p,
        sp.sym_r@,
        sp.sym_rd@,
        sp.acc_loop.dot.key_row_calc,
    );
    assert(s_p.r[sp.end_r.id as int] == Some(view.seq_len as int)
        && s_p.r[sp.max_loop.dot.width_r.id as int] == Some(128)
        && s_p.r[sp.max_loop.dot.i_r.id as int] == Some(i)
        && s_p.r[sp.acc_loop.dot.width_r.id as int] == Some(128)
        && s_p.r[sp.acc_loop.dot.i_r.id as int] == Some(i) && (!sp.init_tj_after_f
        ==> s_p.r[sp.tile_j_r.id as int] == Some(0)) && s_p.rd[sp.max_loop.dot.k_ptr_rd.id as int]
        == Some(view.k_base) && s_p.rd[sp.max_loop.dot.q_row_rd.id as int] == Some(
        view.q_base + 2 * (q_row * 128),
    ) && s_p.rd[sp.acc_loop.dot.k_ptr_rd.id as int] == Some(view.k_base)
        && s_p.rd[sp.acc_loop.dot.q_row_rd.id as int] == Some(view.q_base + 2 * (q_row * 128))
        && s_p.rd[sp.acc_loop.v_ptr_rd.id as int] == Some(view.v_base)
        && s_p.rd[sp.acc_loop.comp_rd.id as int] == Some(comp * 2)
        && s_p.rd[sp.epilogue.out_rd.id as int] == Some(
        view.out_base + (element::width(view.out_dtype) as int) * (q_row * 128 + comp),
    )) by {
        reveal(PrologueEnv::matches_view);
        assert(sp.sym_r@[sp.end_r.id as int] != SymU32::Unknown);
        assert(sp.sym_r@[sp.max_loop.dot.width_r.id as int] != SymU32::Unknown);
        assert(sp.sym_r@[sp.max_loop.dot.i_r.id as int] != SymU32::Unknown);
        assert(sp.sym_r@[sp.acc_loop.dot.width_r.id as int] != SymU32::Unknown);
        assert(sp.sym_r@[sp.acc_loop.dot.i_r.id as int] != SymU32::Unknown);
        if !sp.init_tj_after_f {
            assert(sp.sym_r@[sp.tile_j_r.id as int] != SymU32::Unknown);
        }
        assert(sp.sym_rd@[sp.max_loop.dot.k_ptr_rd.id as int] != SymU64::Unknown);
        assert(sp.sym_rd@[sp.max_loop.dot.q_row_rd.id as int] != SymU64::Unknown);
        assert(sp.sym_rd@[sp.acc_loop.dot.k_ptr_rd.id as int] != SymU64::Unknown);
        assert(sp.sym_rd@[sp.acc_loop.dot.q_row_rd.id as int] != SymU64::Unknown);
        assert(sp.sym_rd@[sp.acc_loop.v_ptr_rd.id as int] != SymU64::Unknown);
        assert(sp.sym_rd@[sp.acc_loop.comp_rd.id as int] != SymU64::Unknown);
        assert(sp.sym_rd@[sp.epilogue.out_rd.id as int] != SymU64::Unknown);
    }

    assert(Storage::F32.finite(0xc180_0000) && Storage::F32.decode(0xc180_0000) == -16real) by {
        reveal(vstd::arithmetic::power::pow);
        assert(Storage::F32.finite(0xc180_0000) && Storage::F32.decode(0xc180_0000) == -16real)
            by (compute);
    }
    assert(Storage::F32.finite(0) && Storage::F32.decode(0) == 0real) by {
        lemma_zero(false);
    }
    lemma_step_mov_f32_bits(lines, ctx, init, pe, s_p, v0, ev0, sp.m_f, 0xc180_0000);
    let s1 = spec_with_pc(spec_set_f(s_p, sp.m_f.id, 0xc180_0000), pe + 1);
    let v1 = write_ideal_reg(v0, sp.m_f, None);
    lemma_step_mov_f32_bits(lines, ctx, init, pe + 1, s1, v1, ev0, sp.num_f, 0);
    let s2 = spec_with_pc(spec_set_f(s1, sp.num_f.id, 0), pe + 2);
    let v2 = write_ideal_reg(v1, sp.num_f, None);
    lemma_step_mov_f32_bits(lines, ctx, init, pe + 2, s2, v2, ev0, sp.mass_f, 0);
    let s3 = spec_with_pc(spec_set_f(s2, sp.mass_f.id, 0), pe + 3);
    let v3 = write_ideal_reg(v2, sp.mass_f, None);
    let (k_out, s_out) = if sp.init_tj_after_f {
        lemma_step_mov_u32(
            lines,
            ctx,
            init,
            pe + 3,
            s3,
            v3,
            ev0,
            sp.tile_j_r,
            U32Operand::Imm { val: 0 },
            0,
        );
        (pe + 4, spec_with_pc(spec_set_r(s3, sp.tile_j_r.id, 0), pe + 4))
    } else {
        (pe + 3, s3)
    };
    verimath_check::model_proofs::analysis::lemma_point(-16real);
    let dots = view_dots(view, q_row, kv_head);
    let scores = view_scores(view, ctx.target_arch, q_row, kv_head);
    let active = view_active(view, mask_kind, i);
    let v_words = view_v_words(view, kv_head, comp);
    lemma_view_row_ready(view, ctx.target_arch, mask_kind, q_row, kv_head, i, comp);
    lemma_online_init(
        ctx.target_arch,
        view.seq_len as int,
        sp.t_max,
        dots,
        scores,
        active,
        v_words,
        0xc180_0000,
    );
    assert(make_samples(dots, active, v_words) == view_samples(
        view,
        q_row,
        kv_head,
        mask_kind,
        i,
        comp,
    )) by {
        reveal(view_samples);
    }
    assert(ideal_reg(s_out, v3, sp.m_f) == Some(Cut::point(-16real)) && ideal_reg(
        s_out,
        v3,
        sp.num_f,
    ) == Some(Cut::point(0real)) && ideal_reg(s_out, v3, sp.mass_f) == Some(Cut::point(0real)));
    let f0 = view_samples(view, q_row, kv_head, mask_kind, i, comp).fold(0, 0, Cut::point(-16real));
    assert(f0.numerator == Cut::point(0real) && f0.mass == Cut::point(0real)) by {
        verimath_check::model_proofs::analysis::lemma_point(0real);
    }
    assert(sp.outer_pc() + 3 <= sp.save_pc() && sp.save_pc() + 2 < sp.max_loop.end_pc()
        && sp.max_loop.end_pc() + 6 < sp.acc_loop.end_pc() && sp.acc_loop.end_pc() + 3
        <= lines.len()) by {
        reveal(MaxLoopProg::valid_in);
        reveal(AccLoopProg::valid_in);
        reveal(DotBlock::valid_in);
    }
    assert((view.seq_len as int + sp.bc as int - 1) / (sp.bc as int) <= sp.t_max as int) by {
        lemma_div_is_ordered(
            view.seq_len as int + sp.bc as int - 1,
            s_max as int + sp.bc as int - 1,
            sp.bc as int,
        );
    }

    let (dt, s_done, v_done, ev_done, t_end, m_end, mi_end, num_end, mass_end) =
        lemma_single_pass_tiles(
        lines,
        ctx,
        init,
        view,
        sp,
        mask_kind,
        seq_mult,
        q_row,
        kv_head,
        i,
        comp,
        0,
        0xc180_0000,
        Cut::point(-16real),
        0,
        0,
        k_out,
        s_out,
        v3,
        ev0,
    );
    let cl = CountedLoop {
        header: sp.outer_pc(),
        latch: sp.acc_loop.end_pc(),
        label: sp.l_outer_head,
        iv: sp.tile_j_r,
        limit: sp.end_r,
        cond_pred: sp.outer_p,
        step: sp.bc,
    };
    lemma_header_exit(
        lines,
        ctx,
        cl,
        init,
        k_out + dt,
        s_done,
        v_done,
        ev_done,
        t_end * (sp.bc as int),
        view.seq_len as int,
    );
    let s_ep = spec_with_pc(spec_set_p(s_done, sp.outer_p.id, false), sp.acc_loop.end_pc() + 3);
    assert(exists|j: int| 0 <= j < view.seq_len as int && mask_kind.active(i, j)) by {
        assert(mask_kind.active(i, i));
    }
    lemma_exec_epilogue(
        lines,
        ctx,
        init,
        view,
        sp.epilogue,
        mask_kind,
        s_max,
        sp.t_max,
        abs_tol,
        q_row,
        kv_head,
        i,
        comp,
        t_end,
        m_end,
        mi_end,
        num_end,
        mass_end,
        k_out + dt + 4,
        s_ep,
        v_done,
        ev_done,
    )
}

} // verus!
