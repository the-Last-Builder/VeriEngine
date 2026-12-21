//! One-step `eval_node` / `expr_sort` micro-lemmas for 4D causal online specs.
use super::spec_nd_eval::*;
use super::spec_nd_types::*;
use crate::tiled::contraction_eval::*;
use verimath_check::model_proofs::analysis::*;
use verimath_check::model_proofs::opspec::value::*;
use verimath_check::model_proofs::opspec::*;
use verimath_model::analysis::Cut;
use verimath_model::number::*;
use verimath_model::opspec::expr::weighted as expr_w;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::value::quantity::Quantity;
use verimath_model::opspec::value::*;
use verimath_model::opspec::{Expr, Sort, Storage, ValueId};
use verimath_model::CoreDy;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// One-step `eval_node` and `expr_sort` lemma for `Expr::Read` on a valid BF16 input buffer.
pub proof fn lemma_read_step(
    ec: TcNdEvalCtx,
    locals: Seq<Value>,
    lsorts: Seq<Sort>,
    read_id: ValueId,
    buf: u32,
    idx_id: ValueId,
)
    requires
        domain_assumptions(&ec.s, &ec.inp),
        node_at(ec.s.math.nodes@, read_id) == Some(Expr::Read { buf, index: idx_id }),
        (buf as int) < ec.s.domain.buffers@.len(),
        readable_buffer(&ec.s, buf as int),
        ec.s.domain.buffers@[buf as int].dtype == Storage::Bf16,
        ec.s.domain.buffers@[buf as int].value_range is Some,
        expr_sort(&ec.s, 4, lsorts, &idx_id) == Some(Sort::Int),
        eval_node(&ec.s, ec.s.math.nodes@, &ec.inp, ec.p, locals, &idx_id) is Int,
        ({
            let flat = eval_node(&ec.s, ec.s.math.nodes@, &ec.inp, ec.p, locals, &idx_id)->Int_0;
            let sh = buffer_shape(&ec.s, &ec.inp, buf as int);
            0 <= flat < size(sh) as int
        }),
    ensures
        ({
            let flat = eval_node(&ec.s, ec.s.math.nodes@, &ec.inp, ec.p, locals, &idx_id)->Int_0;
            let sh = buffer_shape(&ec.s, &ec.inp, buf as int);
            let bits = old_bits(&ec.inp, buf as int, coord(sh, flat));
            &&& expr_sort(&ec.s, 4, lsorts, &read_id) == Some(Sort::Real)
            &&& eval_node(&ec.s, ec.s.math.nodes@, &ec.inp, ec.p, locals, &read_id) == Value::Real(
                exact(Storage::Bf16.decode(bits)),
            )
        }),
{
    assert(buffer_input_ok(&ec.s, &ec.inp, buf as int));
    let flat = eval_node(&ec.s, ec.s.math.nodes@, &ec.inp, ec.p, locals, &idx_id)->Int_0;
    let sh = buffer_shape(&ec.s, &ec.inp, buf as int);
    let p = coord(sh, flat);
    verimath_check::verigraph::lemmas::lemma_coord_inside(sh, flat);
    let _tb = tensor_bits(&ec.inp, buf as int, p);
    assert(old_bits(&ec.inp, buf as int, p) == _tb);
    assert(Storage::Bf16.finite(_tb));
}

/// Evaluate `Coord(1)` or `Coord(1) / per_group` for non-negative `ec.p[1]`.
pub proof fn lemma_group_step(ec: TcNdEvalCtx, locals: Seq<Value>, lsorts: Seq<Sort>, id: ValueId)
    requires
        ec.p.len() == 4 && 0 <= ec.p[1] && ec.sp.per_group > 0,
        group_head_ok(ec.s.math.nodes@, id, ec.sp.per_group),
    ensures
        expr_sort(&ec.s, 4, lsorts, &id) == Some(Sort::Int),
        eval_node(&ec.s, ec.s.math.nodes@, &ec.inp, ec.p, locals, &id) == Value::Int(
            ec.p[1] / (ec.sp.per_group as int),
        ),
{
    if ec.sp.per_group == 1 && node_at(ec.s.math.nodes@, id) == Some(Expr::Coord { axis: 1 }) {
        assert(ec.p[1] / 1 == ec.p[1]);
    } else {
        match node_at(ec.s.math.nodes@, id) {
            Some(Expr::Binary { lhs, rhs, .. }) => {
                assert(eval_node(&ec.s, ec.s.math.nodes@, &ec.inp, ec.p, locals, &lhs)
                    == Value::Int(ec.p[1]));
                assert(eval_node(&ec.s, ec.s.math.nodes@, &ec.inp, ec.p, locals, &rhs)
                    == Value::Int(ec.sp.per_group as int));
                assert(expr_sort(&ec.s, 4, lsorts, &lhs) == Some(Sort::Int));
                assert(expr_sort(&ec.s, 4, lsorts, &rhs) == Some(Sort::Int));
                let lv = ec.p[1];
                let rv = ec.sp.per_group as int;
                lemma_fundamental_div_mod(lv, rv);
                lemma_mod_bound(lv, rv);
                let q = lv / rv;
                let rem = lv % rv;
                assert(((q as real) <= (lv as real) / (rv as real)) && ((lv as real) / (rv as real)
                    < ((q + 1) as real))) by (nonlinear_arith)
                    requires
                        rv > 0,
                        lv == rv * q + rem,
                        0 <= rem < rv,
                ;
                assert(verimath_model::opspec::expr::int_floor_div(lv, rv) == q);
            },
            _ => {},
        }
    }
}

/// One-step `exp(dot / sqrt(feat_dim))` sort & eval helper.
proof fn lemma_exp_node_step(ec: TcNdEvalCtx, frame: Seq<Value>)
    requires
        tc_spec_buffers_ok(&ec.s, &ec.sp),
        ec.ast.shape(ec.s.math.nodes@, &ec.sp),
        ec.p.len() == 4,
        frame.len() == 2,
        expr_sort(&ec.s, 4, seq![Sort::Int, Sort::Real], &ec.ast.dot_id) == Some(Sort::Real),
    ensures
        ({
            let dot_v = eval_node(&ec.s, ec.s.math.nodes@, &ec.inp, ec.p, frame, &ec.ast.dot_id);
            let div_v = eval_unary(
                verimath_model::opspec::UnaryOp::Sqrt,
                Value::Real(exact(ec.sp.feat_dim as real)),
            );
            let sc_v = eval_binary(verimath_model::opspec::BinaryOp::Div, dot_v, div_v);
            let exp_v = eval_unary(verimath_model::opspec::UnaryOp::Exp, sc_v);
            &&& expr_sort(&ec.s, 4, seq![Sort::Int, Sort::Real], &ec.ast.exp_id) == Some(Sort::Real)
            &&& eval_node(&ec.s, ec.s.math.nodes@, &ec.inp, ec.p, frame, &ec.ast.exp_id) == exp_v
        }),
{
    reveal(TcNdAst::shape);
    let os = seq![Sort::Int, Sort::Real];
    let dot_v = eval_node(&ec.s, ec.s.math.nodes@, &ec.inp, ec.p, frame, &ec.ast.dot_id);
    let div_v = eval_unary(
        verimath_model::opspec::UnaryOp::Sqrt,
        Value::Real(exact(ec.sp.feat_dim as real)),
    );
    let sc_v = eval_binary(verimath_model::opspec::BinaryOp::Div, dot_v, div_v);
    assert(expr_sort(&ec.s, 4, os, &ec.ast.feat_w) == Some(Sort::Int));
    assert(expr_sort(&ec.s, 4, os, &ec.ast.dim_id) == Some(Sort::Real));
    assert(expr_sort(&ec.s, 4, os, &ec.ast.div_id) == Some(Sort::Real));
    assert(expr_sort(&ec.s, 4, os, &ec.ast.score_id) == Some(Sort::Real));
    assert(eval_node(&ec.s, ec.s.math.nodes@, &ec.inp, ec.p, frame, &ec.ast.feat_w) == Value::Int(
        ec.sp.feat_dim as int,
    ));
    assert(eval_node(&ec.s, ec.s.math.nodes@, &ec.inp, ec.p, frame, &ec.ast.dim_id) == Value::Real(
        exact(ec.sp.feat_dim as real),
    ));
    assert(eval_node(&ec.s, ec.s.math.nodes@, &ec.inp, ec.p, frame, &ec.ast.div_id) == div_v);
    assert(eval_node(&ec.s, ec.s.math.nodes@, &ec.inp, ec.p, frame, &ec.ast.score_id) == sc_v);
}

/// `real_dy(CoreDy { m: 0, e: 0 }) == 0real`.
pub proof fn lemma_zero_dy()
    ensures
        real_dy(CoreDy { m: 0, e: 0 }) == 0real,
{
    let z = CoreDy { m: 0, e: 0 };
    lemma_dy_scale(z);
    assert(0real * two(0) == 0real) by (nonlinear_arith);
}

/// One-step causal `If` mask sort & eval helper.
proof fn lemma_mask_node_step(ec: TcNdEvalCtx, frame: Seq<Value>, j: int)
    requires
        ec.ast.shape(ec.s.math.nodes@, &ec.sp),
        ec.p.len() == 4,
        frame.len() == 2 && frame[0] == Value::Int(j),
        expr_sort(&ec.s, 4, seq![Sort::Int, Sort::Real], &ec.ast.exp_id) == Some(Sort::Real),
    ensures
        ({
            let exp_v = eval_node(&ec.s, ec.s.math.nodes@, &ec.inp, ec.p, frame, &ec.ast.exp_id);
            &&& expr_sort(&ec.s, 4, seq![Sort::Int, Sort::Real], &ec.ast.weight_id) == Some(
                Sort::Real,
            )
            &&& eval_node(&ec.s, ec.s.math.nodes@, &ec.inp, ec.p, frame, &ec.ast.weight_id) == (if j
                > ec.p[2] {
                Value::Real(exact(0real))
            } else {
                exp_v
            })
        }),
{
    reveal(TcNdAst::shape);
    let os = seq![Sort::Int, Sort::Real];
    assert(expr_sort(&ec.s, 4, os, &ec.ast.i_coord) == Some(Sort::Int));
    assert(expr_sort(&ec.s, 4, os, &ec.ast.j_outer) == Some(Sort::Int));
    assert(expr_sort(&ec.s, 4, os, &ec.ast.mask_cond) == Some(Sort::Bool));
    assert(expr_sort(&ec.s, 4, os, &ec.ast.zero_w) == Some(Sort::Real));
    assert(eval_node(&ec.s, ec.s.math.nodes@, &ec.inp, ec.p, frame, &ec.ast.i_coord) == Value::Int(
        ec.p[2],
    ));
    assert(eval_node(&ec.s, ec.s.math.nodes@, &ec.inp, ec.p, frame, &ec.ast.j_outer) == Value::Int(
        j,
    ));
    assert(eval_node(&ec.s, ec.s.math.nodes@, &ec.inp, ec.p, frame, &ec.ast.mask_cond)
        == Value::Bool(j > ec.p[2]));
    lemma_zero_dy();
    assert(eval_node(&ec.s, ec.s.math.nodes@, &ec.inp, ec.p, frame, &ec.ast.zero_w) == Value::Real(
        exact(0real),
    ));
}

/// One-step inner `dot_id` `Fold` sort and `eval_steps` reduction lemma.
pub proof fn lemma_dot_fold_node_step(ec: TcNdEvalCtx, frame: Seq<Value>)
    requires
        tc_spec_buffers_ok(&ec.s, &ec.sp),
        ec.ast.shape(ec.s.math.nodes@, &ec.sp),
        ec.p.len() == 4,
        frame.len() == 2,
        expr_sort(
            &ec.s,
            4,
            seq![Sort::Int, Sort::Real] + seq![Sort::Int, Sort::Real],
            &ec.ast.q_read,
        ) == Some(Sort::Real),
        expr_sort(
            &ec.s,
            4,
            seq![Sort::Int, Sort::Real] + seq![Sort::Int, Sort::Real],
            &ec.ast.k_read,
        ) == Some(Sort::Real),
    ensures
        expr_sort(&ec.s, 4, seq![Sort::Int, Sort::Real], &ec.ast.dot_id) == Some(Sort::Real),
        eval_node(&ec.s, ec.s.math.nodes@, &ec.inp, ec.p, frame, &ec.ast.dot_id) == eval_steps(
            &ec.s,
            ec.s.math.nodes@,
            &ec.inp,
            ec.p,
            frame,
            None,
            ec.ast.dot_step,
            0,
            ec.sp.feat_dim as int,
            Value::Real(exact(0real)),
        ),
{
    reveal(TcNdAst::shape);
    lemma_zero_dy();
    let os = seq![Sort::Int, Sort::Real];
    let is = seq![Sort::Int, Sort::Real] + os;
    assert(expr_sort(&ec.s, 4, is, &ec.ast.dot_acc) == Some(Sort::Real));
    assert(expr_sort(&ec.s, 4, is, &ec.ast.dot_term) == Some(Sort::Real));
    assert(expr_sort(&ec.s, 4, is, &ec.ast.dot_step) == Some(Sort::Real));
    match node_at(ec.s.math.nodes@, ec.ast.dot_id) {
        Some(Expr::Fold { init, lo, hi, .. }) => {
            assert(eval_node(&ec.s, ec.s.math.nodes@, &ec.inp, ec.p, frame, &init) == Value::Real(
                exact(0real),
            ));
            assert(eval_node(&ec.s, ec.s.math.nodes@, &ec.inp, ec.p, frame, &lo) == Value::Int(0));
            assert(eval_node(&ec.s, ec.s.math.nodes@, &ec.inp, ec.p, frame, &hi) == Value::Int(
                ec.sp.feat_dim as int,
            ));
            assert(expr_sort(&ec.s, 4, os, &init) == Some(Sort::Real));
            assert(expr_sort(&ec.s, 4, os, &lo) == Some(Sort::Int));
            assert(expr_sort(&ec.s, 4, os, &hi) == Some(Sort::Int));
        },
        _ => {},
    }
}

/// One-step causal weight evaluation from the evaluated inner dot value.
pub proof fn lemma_weight_step(ec: TcNdEvalCtx, frame: Seq<Value>, j: int)
    requires
        tc_spec_buffers_ok(&ec.s, &ec.sp),
        ec.ast.shape(ec.s.math.nodes@, &ec.sp),
        ec.p.len() == 4 && 0 <= ec.p[2] < ec.sp.seq_len as int && 0 <= j < ec.sp.seq_len as int,
        frame.len() == 2 && frame[0] == Value::Int(j),
        expr_sort(&ec.s, 4, seq![Sort::Int, Sort::Real], &ec.ast.dot_id) == Some(Sort::Real),
        ({
            let dv = eval_node(&ec.s, ec.s.math.nodes@, &ec.inp, ec.p, frame, &ec.ast.dot_id);
            let xs = tc_nd_row_samples(&ec.s, &ec.inp, &ec.sp, ec.p[0], ec.p[1], ec.p[2], ec.p[3]);
            &&& dv is Real && dv->Real_0.valid && abs(dv->Real_0.x) <= dv->Real_0.mag
            &&& Cut::point(dv->Real_0.x).mul(Cut::point(ec.sp.feat_dim as real).sqrt().reciprocal())
                == xs.scores[j]
            &&& xs.wf()
        }),
    ensures
        ({
            let xs = tc_nd_row_samples(&ec.s, &ec.inp, &ec.sp, ec.p[0], ec.p[1], ec.p[2], ec.p[3]);
            let wv = eval_node(&ec.s, ec.s.math.nodes@, &ec.inp, ec.p, frame, &ec.ast.weight_id);
            &&& expr_sort(&ec.s, 4, seq![Sort::Int, Sort::Real], &ec.ast.weight_id) == Some(
                Sort::Real,
            )
            &&& Quantity::read(wv) == Some(Quantity::exact(xs.term(j, Cut::point(0real)).mass))
            &&& expr_w::denotes(wv, xs.term(j, Cut::point(0real)).mass)
        }),
{
    hide(eval_node);
    hide(expr_sort);
    let dot_v = eval_node(&ec.s, ec.s.math.nodes@, &ec.inp, ec.p, frame, &ec.ast.dot_id);
    lemma_tc_eval_scaled_exp(ec.sp.feat_dim, dot_v);
    lemma_exp_node_step(ec, frame);
    lemma_mask_node_step(ec, frame, j);
    let xs = tc_nd_row_samples(&ec.s, &ec.inp, &ec.sp, ec.p[0], ec.p[1], ec.p[2], ec.p[3]);
    lemma_point(0real);
    verimath_check::model_proofs::analysis::weighted::lemma_term(xs, j, Cut::point(0real));
    if j > ec.p[2] {
        verimath_check::model_proofs::opspec::quantity::lemma_value(
            Quantity::exact(Cut::point(0real)),
        );
    } else {
        assert(xs.active[j]);
    }
}

/// One-step `Fold` + outer `Div` sort and seeding lemma for `lemma_tc_nd_eval_out`.
pub proof fn lemma_outer_folds_seeded(ec: TcNdEvalCtx)
    requires
        tc_spec_buffers_ok(&ec.s, &ec.sp),
        ec.ast.shape(ec.s.math.nodes@, &ec.sp),
        expr_sort(&ec.s, 4, seq![Sort::Int, Sort::Real], &ec.ast.v_read) == Some(Sort::Real),
        expr_sort(&ec.s, 4, seq![Sort::Int, Sort::Real], &ec.ast.weight_id) == Some(Sort::Real),
    ensures
        ({
            let env = expr_w::Environment {
                op: ec.s,
                nodes: ec.s.math.nodes@,
                input: ec.inp,
                coords: ec.p,
                locals: Seq::empty(),
            };
            &&& expr_sort(&ec.s, 4, Seq::empty(), &ec.sp.root) == Some(Sort::Real)
            &&& env.seeded(ec.ast.mass_fold, ec.ast.mass_step, 0, ec.sp.seq_len as int)
            &&& env.seeded(ec.ast.num_fold, ec.ast.num_step, 0, ec.sp.seq_len as int)
        }),
{
    hide(eval_node);
    hide(expr_sort);
    reveal(TcNdAst::shape);
    let os = seq![Sort::Int, Sort::Real];
    let es = Seq::<Sort>::empty();
    assert(os + es =~= os);
    assert(buffer_shape(&ec.s, &ec.inp, ec.sp.out_buf as int)[2] == ec.sp.seq_len as int);
    assert(expr_sort(&ec.s, 4, os, &ec.ast.mass_step) == Some(Sort::Real) && expr_sort(
        &ec.s,
        4,
        os,
        &ec.ast.num_step,
    ) == Some(Sort::Real)) by {
        reveal(expr_sort);
        assert(expr_sort(&ec.s, 4, os, &ec.ast.mass_acc) == Some(Sort::Real));
        assert(expr_sort(&ec.s, 4, os, &ec.ast.num_acc) == Some(Sort::Real));
        assert(expr_sort(&ec.s, 4, os, &ec.ast.num_term) == Some(Sort::Real));
    }
    lemma_zero_dy();
    assert(expr_sort(&ec.s, 4, es, &ec.ast.mass_fold) == Some(Sort::Real) && eval_node(
        &ec.s,
        ec.s.math.nodes@,
        &ec.inp,
        ec.p,
        Seq::empty(),
        &ec.ast.s_hi_mass,
    ) == Value::Int(ec.sp.seq_len as int)) by {
        reveal(eval_node);
        reveal(expr_sort);
        match node_at(ec.s.math.nodes@, ec.ast.mass_fold) {
            Some(Expr::Fold { init, lo, hi, .. }) => {
                assert(expr_sort(&ec.s, 4, es, &init) == Some(Sort::Real));
                assert(expr_sort(&ec.s, 4, es, &lo) == Some(Sort::Int));
                assert(expr_sort(&ec.s, 4, es, &hi) == Some(Sort::Int));
                assert(eval_node(&ec.s, ec.s.math.nodes@, &ec.inp, ec.p, Seq::empty(), &init)
                    == Value::Real(exact(0real)));
                assert(eval_node(&ec.s, ec.s.math.nodes@, &ec.inp, ec.p, Seq::empty(), &lo)
                    == Value::Int(0));
            },
            _ => {},
        }
    }
    assert(expr_sort(&ec.s, 4, es, &ec.ast.num_fold) == Some(Sort::Real) && eval_node(
        &ec.s,
        ec.s.math.nodes@,
        &ec.inp,
        ec.p,
        Seq::empty(),
        &ec.ast.s_hi_num,
    ) == Value::Int(ec.sp.seq_len as int)) by {
        reveal(eval_node);
        reveal(expr_sort);
        match node_at(ec.s.math.nodes@, ec.ast.num_fold) {
            Some(Expr::Fold { init, lo, hi, .. }) => {
                assert(expr_sort(&ec.s, 4, es, &init) == Some(Sort::Real));
                assert(expr_sort(&ec.s, 4, es, &lo) == Some(Sort::Int));
                assert(expr_sort(&ec.s, 4, es, &hi) == Some(Sort::Int));
                assert(eval_node(&ec.s, ec.s.math.nodes@, &ec.inp, ec.p, Seq::empty(), &init)
                    == Value::Real(exact(0real)));
                assert(eval_node(&ec.s, ec.s.math.nodes@, &ec.inp, ec.p, Seq::empty(), &lo)
                    == Value::Int(0));
            },
            _ => {},
        }
    }
    assert(expr_sort(&ec.s, 4, es, &ec.sp.root) == Some(Sort::Real)) by {
        reveal(expr_sort);
    }
    reveal(eval_node);
}

} // verus!
