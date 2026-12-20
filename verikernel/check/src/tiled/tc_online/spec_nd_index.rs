//! Horner indexing and coordinate recovery for four-dimensional buffers.
use super::spec_nd_types::*;
use crate::tiled::contraction_eval::*;
use crate::tiled::online::spec_eval::*;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::{Extent, Sort, ValueId};
use vstd::prelude::*;

verus! {

/// Bundled parameters for a 4D Horner index evaluation.
pub ghost struct Idx4dArgs {
    pub idx_id: ValueId,
    pub buf: u32,
    pub h_dim: u32,
    pub hg_val: int,
    pub pos_val: int,
    pub comp_val: int,
}

/// Bundled predicate callbacks for `lemma_eval_4d_idx` (`<= 6` args total).
pub ghost struct Idx4dPreds {
    pub hg_ok: spec_fn(ValueId) -> bool,
    pub pos_ok: spec_fn(ValueId) -> bool,
    pub comp_ok: spec_fn(ValueId) -> bool,
}

/// Explicit 4D Horner flattening identity.
pub proof fn lemma_horner_4d(d0: int, d1: int, d2: int, d3: int, cs: Shape)
    requires
        d0 > 0 && d1 > 0 && d2 > 0 && d3 > 0,
        cs.len() == 4,
        0 <= cs[0] < d0 && 0 <= cs[1] < d1 && 0 <= cs[2] < d2 && 0 <= cs[3] < d3,
    ensures
        ({
            let sh = seq![d0, d1, d2, d3];
            let flat = ((cs[0] * d1 + cs[1]) * d2 + cs[2]) * d3 + cs[3];
            &&& inside(sh, cs) && horner_flat(sh, cs) == flat
            &&& offset(sh, cs) == flat && 0 <= flat < size(sh) as int && coord(sh, flat) =~= cs
        }),
{
    let sh1 = seq![d0];
    let cs1 = seq![cs[0]];
    let sh2 = seq![d0, d1];
    let cs2 = seq![cs[0], cs[1]];
    let sh3 = seq![d0, d1, d2];
    let cs3 = seq![cs[0], cs[1], cs[2]];
    let sh4 = seq![d0, d1, d2, d3];
    assert(sh2.drop_last() =~= sh1 && cs2.drop_last() =~= cs1);
    assert(sh3.drop_last() =~= sh2 && cs3.drop_last() =~= cs2);
    assert(sh4.drop_last() =~= sh3 && cs.drop_last() =~= cs3);
    assert(horner_flat(sh1, cs1) == cs[0]);
    assert(horner_flat(sh2, cs2) == cs[0] * d1 + cs[1]);
    assert(horner_flat(sh3, cs3) == (cs[0] * d1 + cs[1]) * d2 + cs[2]);
    assert(horner_flat(sh4, cs) == ((cs[0] * d1 + cs[1]) * d2 + cs[2]) * d3 + cs[3]);
    assert(inside(sh4, cs));
    lemma_horner_coord(sh4, cs);
    lemma_horner_eq_offset(sh4, cs);
}

/// Evaluate a 4D Horner index node and prove its `coord` bijection.
pub proof fn lemma_eval_4d_idx(
    ec: TcNdEvalCtx,
    locals: Seq<Value>,
    lsorts: Seq<Sort>,
    a: Idx4dArgs,
    pr: Idx4dPreds,
)
    requires
        tc_spec_buffers_ok(&ec.s, &ec.sp),
        ec.p.len() == 4 && 0 <= ec.p[0] < ec.sp.batch as int,
        (a.buf as int) < ec.s.domain.buffers@.len(),
        ec.s.domain.buffers@[a.buf as int].shape@ == seq![
            Extent::Const { val: ec.sp.batch },
            Extent::Const { val: a.h_dim as u64 },
            Extent::Const { val: ec.sp.seq_len },
            Extent::Const { val: ec.sp.feat_dim as u64 },
        ],
        0 <= a.hg_val < a.h_dim as int,
        0 <= a.pos_val < ec.sp.seq_len as int,
        0 <= a.comp_val < ec.sp.feat_dim as int,
        idx_4d_ok(
            ec.s.math.nodes@,
            a.idx_id,
            a.h_dim,
            ec.sp.seq_len,
            ec.sp.feat_dim,
            a.buf,
            pr.hg_ok,
            pr.pos_ok,
            pr.comp_ok,
        ),
        forall|x: ValueId| #[trigger]
            (pr.hg_ok)(x) ==> expr_sort(&ec.s, 4, lsorts, &x) == Some(Sort::Int) && eval_node(
                &ec.s,
                ec.s.math.nodes@,
                &ec.inp,
                ec.p,
                locals,
                &x,
            ) == Value::Int(a.hg_val),
        forall|x: ValueId| #[trigger]
            (pr.pos_ok)(x) ==> expr_sort(&ec.s, 4, lsorts, &x) == Some(Sort::Int) && eval_node(
                &ec.s,
                ec.s.math.nodes@,
                &ec.inp,
                ec.p,
                locals,
                &x,
            ) == Value::Int(a.pos_val),
        forall|x: ValueId| #[trigger]
            (pr.comp_ok)(x) ==> expr_sort(&ec.s, 4, lsorts, &x) == Some(Sort::Int) && eval_node(
                &ec.s,
                ec.s.math.nodes@,
                &ec.inp,
                ec.p,
                locals,
                &x,
            ) == Value::Int(a.comp_val),
    ensures
        ({
            let sh = seq![
                ec.sp.batch as int,
                a.h_dim as int,
                ec.sp.seq_len as int,
                ec.sp.feat_dim as int,
            ];
            let cs = seq![ec.p[0], a.hg_val, a.pos_val, a.comp_val];
            let flat = ((ec.p[0] * (a.h_dim as int) + a.hg_val) * (ec.sp.seq_len as int)
                + a.pos_val) * (ec.sp.feat_dim as int) + a.comp_val;
            &&& buffer_shape(&ec.s, &ec.inp, a.buf as int) =~= sh
            &&& expr_sort(&ec.s, 4, lsorts, &a.idx_id) == Some(Sort::Int)
            &&& eval_node(&ec.s, ec.s.math.nodes@, &ec.inp, ec.p, locals, &a.idx_id) == Value::Int(
                flat,
            )
            &&& inside(sh, cs) && 0 <= flat < size(sh) as int && coord(sh, flat) =~= cs
        }),
{
    let sh = seq![ec.sp.batch as int, a.h_dim as int, ec.sp.seq_len as int, ec.sp.feat_dim as int];
    let cs = seq![ec.p[0], a.hg_val, a.pos_val, a.comp_val];
    assert(buffer_shape(&ec.s, &ec.inp, a.buf as int) =~= sh);
    lemma_horner_4d(
        ec.sp.batch as int,
        a.h_dim as int,
        ec.sp.seq_len as int,
        ec.sp.feat_dim as int,
        cs,
    );
    match node_at(ec.s.math.nodes@, a.idx_id) {
        Some(verimath_model::opspec::Expr::Binary { lhs: mul_d, rhs: comp_id, .. }) => {
            match node_at(ec.s.math.nodes@, mul_d) {
                Some(verimath_model::opspec::Expr::Binary { lhs: row_id, rhs: d_lit, .. }) => {
                    match node_at(ec.s.math.nodes@, row_id) {
                        Some(
                            verimath_model::opspec::Expr::Binary { lhs: mul_s, rhs: pos_id, .. },
                        ) => {
                            match node_at(ec.s.math.nodes@, mul_s) {
                                Some(
                                    verimath_model::opspec::Expr::Binary {
                                        lhs: bh_id,
                                        rhs: s_lit,
                                        ..
                                    },
                                ) => {
                                    match node_at(ec.s.math.nodes@, bh_id) {
                                        Some(
                                            verimath_model::opspec::Expr::Binary {
                                                lhs: mul_h,
                                                rhs: hg_id,
                                                ..
                                            },
                                        ) => {
                                            match node_at(ec.s.math.nodes@, mul_h) {
                                                Some(
                                                    verimath_model::opspec::Expr::Binary {
                                                        lhs: b_id,
                                                        rhs: h_lit,
                                                        ..
                                                    },
                                                ) => {
                                                    assert(eval_node(
                                                        &ec.s,
                                                        ec.s.math.nodes@,
                                                        &ec.inp,
                                                        ec.p,
                                                        locals,
                                                        &b_id,
                                                    ) == Value::Int(ec.p[0]));
                                                    assert(eval_node(
                                                        &ec.s,
                                                        ec.s.math.nodes@,
                                                        &ec.inp,
                                                        ec.p,
                                                        locals,
                                                        &h_lit,
                                                    ) == Value::Int(a.h_dim as int));
                                                    assert(eval_node(
                                                        &ec.s,
                                                        ec.s.math.nodes@,
                                                        &ec.inp,
                                                        ec.p,
                                                        locals,
                                                        &mul_h,
                                                    ) == Value::Int(ec.p[0] * (a.h_dim as int)));
                                                    assert(eval_node(
                                                        &ec.s,
                                                        ec.s.math.nodes@,
                                                        &ec.inp,
                                                        ec.p,
                                                        locals,
                                                        &bh_id,
                                                    ) == Value::Int(
                                                        ec.p[0] * (a.h_dim as int) + a.hg_val,
                                                    ));
                                                    assert(eval_node(
                                                        &ec.s,
                                                        ec.s.math.nodes@,
                                                        &ec.inp,
                                                        ec.p,
                                                        locals,
                                                        &s_lit,
                                                    ) == Value::Int(ec.sp.seq_len as int));
                                                    assert(eval_node(
                                                        &ec.s,
                                                        ec.s.math.nodes@,
                                                        &ec.inp,
                                                        ec.p,
                                                        locals,
                                                        &mul_s,
                                                    ) == Value::Int(
                                                        (ec.p[0] * (a.h_dim as int) + a.hg_val) * (
                                                        ec.sp.seq_len as int),
                                                    ));
                                                    assert(eval_node(
                                                        &ec.s,
                                                        ec.s.math.nodes@,
                                                        &ec.inp,
                                                        ec.p,
                                                        locals,
                                                        &row_id,
                                                    ) == Value::Int(
                                                        (ec.p[0] * (a.h_dim as int) + a.hg_val) * (
                                                        ec.sp.seq_len as int) + a.pos_val,
                                                    ));
                                                    assert(eval_node(
                                                        &ec.s,
                                                        ec.s.math.nodes@,
                                                        &ec.inp,
                                                        ec.p,
                                                        locals,
                                                        &d_lit,
                                                    ) == Value::Int(ec.sp.feat_dim as int));
                                                    assert(eval_node(
                                                        &ec.s,
                                                        ec.s.math.nodes@,
                                                        &ec.inp,
                                                        ec.p,
                                                        locals,
                                                        &mul_d,
                                                    ) == Value::Int(
                                                        ((ec.p[0] * (a.h_dim as int) + a.hg_val) * (
                                                        ec.sp.seq_len as int) + a.pos_val) * (
                                                        ec.sp.feat_dim as int),
                                                    ));
                                                    assert(eval_node(
                                                        &ec.s,
                                                        ec.s.math.nodes@,
                                                        &ec.inp,
                                                        ec.p,
                                                        locals,
                                                        &a.idx_id,
                                                    ) == Value::Int(
                                                        ((ec.p[0] * (a.h_dim as int) + a.hg_val) * (
                                                        ec.sp.seq_len as int) + a.pos_val) * (
                                                        ec.sp.feat_dim as int) + a.comp_val,
                                                    ));
                                                    assert(expr_sort(&ec.s, 4, lsorts, &b_id)
                                                        == Some(Sort::Int));
                                                    assert(expr_sort(&ec.s, 4, lsorts, &h_lit)
                                                        == Some(Sort::Int));
                                                    assert(expr_sort(&ec.s, 4, lsorts, &mul_h)
                                                        == Some(Sort::Int));
                                                    assert(expr_sort(&ec.s, 4, lsorts, &bh_id)
                                                        == Some(Sort::Int));
                                                    assert(expr_sort(&ec.s, 4, lsorts, &s_lit)
                                                        == Some(Sort::Int));
                                                    assert(expr_sort(&ec.s, 4, lsorts, &mul_s)
                                                        == Some(Sort::Int));
                                                    assert(expr_sort(&ec.s, 4, lsorts, &row_id)
                                                        == Some(Sort::Int));
                                                    assert(expr_sort(&ec.s, 4, lsorts, &d_lit)
                                                        == Some(Sort::Int));
                                                    assert(expr_sort(&ec.s, 4, lsorts, &mul_d)
                                                        == Some(Sort::Int));
                                                    assert(expr_sort(&ec.s, 4, lsorts, &a.idx_id)
                                                        == Some(Sort::Int));
                                                    let _ = (hg_id, pos_id, comp_id);
                                                },
                                                _ => {},
                                            }
                                        },
                                        _ => {},
                                    }
                                },
                                _ => {},
                            }
                        },
                        _ => {},
                    }
                },
                _ => {},
            }
        },
        _ => {},
    }
}

} // verus!
