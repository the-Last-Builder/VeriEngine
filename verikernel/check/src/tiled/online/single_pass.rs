//! O(1) outer-tile inductive proof for `SinglePassProg`, calling `prologue`,
//! `single_pass_tile`, and `loop_epilogue::lemma_exec_epilogue` to establish
//! unified `thread_run_ok`, threaded through `OnlineStepCtx`, `OnlineRowCtx`,
//! `AccState`, and `OnlineTraceAt`.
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
use crate::tiled::ctx::*;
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
    oc: OnlineStepCtx,
    sp: &SinglePassProg,
    rc: OnlineRowCtx,
    seq_mult: u64,
    acc: AccState,
    tr0: OnlineTraceAt,
) -> (out: (OnlineTraceAt, AccState))
    requires
        spec_labels_unique(oc.lines),
        oc.view.valid(),
        rc.in_bounds(oc.view),
        seq_mult > 0 && (oc.view.seq_len as int) % (seq_mult as int) == 0,
        (oc.view.seq_len as int + sp.bc as int - 1) / (sp.bc as int) <= sp.t_max as int,
        sp.valid_in(
            oc.lines,
            rc.mask_kind,
            seq_mult,
            oc.init.r.len(),
            oc.init.rd.len(),
            oc.init.f.len(),
            oc.init.h.len(),
            oc.init.p.len(),
        ),
        tile_inv(oc, sp, rc, acc, tr0),
    ensures
        ({
            let (tr_end, acc_end) = out;
            &&& acc_end.t * (sp.bc as int) >= oc.view.seq_len as int
            &&& tile_inv(oc, sp, rc, acc_end, tr_end)
        }),
    decreases sp.t_max as int - acc.t,
{
    let bc = sp.bc as int;
    let seq_len = oc.view.seq_len as int;
    if acc.t * bc >= seq_len {
        (tr0, acc)
    } else {
        assert(acc.t < sp.t_max as int) by {
            lemma_fundamental_div_mod(seq_len + bc - 1, bc);
            lemma_mod_bound(seq_len + bc - 1, bc);
            assert(acc.t < (seq_len + bc - 1) / bc) by (nonlinear_arith)
                requires
                    acc.t * bc < seq_len,
                    bc > 0,
                    seq_len + bc - 1 == bc * ((seq_len + bc - 1) / bc) + (seq_len + bc - 1) % bc,
                    0 <= (seq_len + bc - 1) % bc < bc,
            ;
        }
        let (tr_mid, acc_mid) = lemma_single_pass_tile_step(oc, sp, rc, seq_mult, acc, tr0);
        lemma_single_pass_tiles(oc, sp, rc, seq_mult, acc_mid, tr_mid)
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
    hide(PrologueEnv::matches_view);
    let oc = OnlineStepCtx { lines, ctx, init, view };
    let ec = oc.exec();
    let (b, h, i, comp) = sp.env.layout.thread_coords_tuple(view, ctx);
    let g = h / (view.per_group as int);
    let q_row = (b * (view.heads as int) + h) * (view.seq_len as int) + i;
    let kv_head = b * (view.kv_heads as int) + g;
    let rc = OnlineRowCtx { mask_kind, q_row, kv_head, i_val: i, comp };
    let pe = sp.p_end as nat;

    let tr_p = lemma_exec_prologue(oc, sp.env, pe, sp.sym_r@, sp.sym_rd@);
    let s_p = tr_p.st;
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
    let tr1 = lemma_step_mov_f32_bits(ec, tr_p, sp.m_f, 0xc180_0000);
    let tr2 = lemma_step_mov_f32_bits(ec, tr1, sp.num_f, 0);
    let tr3 = lemma_step_mov_f32_bits(ec, tr2, sp.mass_f, 0);
    let tr_out = if sp.init_tj_after_f {
        lemma_step_mov_u32(ec, tr3, sp.tile_j_r, U32Operand::Imm { val: 0 }, 0)
    } else {
        tr3
    };
    verimath_check::model_proofs::analysis::lemma_point(-16real);
    let dots = view_dots(view, q_row, kv_head);
    let active = view_active(view, mask_kind, i);
    let v_words = view_v_words(view, kv_head, comp);
    lemma_view_row_ready(view, ctx.target_arch, mask_kind, q_row, kv_head, i, comp);
    let rv = view_row_vecs(view, ctx.target_arch, sp.t_max, mask_kind, q_row, kv_head, i, comp);
    lemma_online_init(rv, 0xc180_0000);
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
    assert(ideal_reg(tr_out.st, tr_out.iv, sp.m_f) == Some(Cut::point(-16real)) && ideal_reg(
        tr_out.st,
        tr_out.iv,
        sp.num_f,
    ) == Some(Cut::point(0real)) && ideal_reg(tr_out.st, tr_out.iv, sp.mass_f) == Some(
        Cut::point(0real),
    ));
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

    let acc0 = AccState {
        t: 0,
        m_word: 0xc180_0000,
        m_ideal: Cut::point(-16real),
        num: 0,
        mass: 0,
        mg: false,
    };
    let (tr_done, acc_end) = lemma_single_pass_tiles(oc, sp, rc, seq_mult, acc0, tr_out);
    let cl = CountedLoop {
        header: sp.outer_pc(),
        latch: sp.acc_loop.end_pc(),
        label: sp.l_outer_head,
        iv: sp.tile_j_r,
        limit: sp.end_r,
        cond_pred: sp.outer_p,
        step: sp.bc,
    };
    let tr_ep = lemma_header_exit(ec, cl, tr_done, acc_end.t * (sp.bc as int), view.seq_len as int);
    assert(exists|j: int| 0 <= j < view.seq_len as int && mask_kind.active(i, j)) by {
        assert(mask_kind.active(i, i));
    }
    lemma_exec_epilogue(oc, sp.epilogue, rc, s_max, sp.t_max, abs_tol, acc_end, tr_ep)
}

} // verus!
