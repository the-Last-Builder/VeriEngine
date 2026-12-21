//! Scaled exponential and dot-fold evaluation for feature dimensions 64 and 128.
pub use super::spec_nd_index::*;
use super::spec_nd_types::*;
use crate::tiled::contraction_eval::*;
use crate::tiled::online::spec_eval::*;
use verimath_check::model_proofs::analysis::*;
use verimath_check::model_proofs::opspec::*;
use verimath_model::analysis::Cut;
use verimath_model::number::*;
use verimath_model::opspec::expr::weighted as expr_w;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::value::quantity::Quantity;
use verimath_model::opspec::value::*;
use verimath_model::opspec::{Extent, Sort, Storage, UnaryOp, ValueId};
use vstd::prelude::*;

verus! {

/// Evaluate `exp(dot / sqrt(to_real(feat_dim)))` for `feat_dim in {64, 128}`.
pub proof fn lemma_tc_eval_scaled_exp(feat_dim: u32, dot_val: Value)
    requires
        feat_dim == 64 || feat_dim == 128,
        dot_val is Real && dot_val->Real_0.valid && abs(dot_val->Real_0.x) <= dot_val->Real_0.mag,
    ensures
        ({
            let d = eval_unary(UnaryOp::Sqrt, Value::Real(exact(feat_dim as real)));
            let sc = eval_binary(verimath_model::opspec::BinaryOp::Div, dot_val, d);
            let ex = eval_unary(UnaryOp::Exp, sc);
            let ideal = Cut::point(dot_val->Real_0.x).mul(
                Cut::point(feat_dim as real).sqrt().reciprocal(),
            );
            let y = ideal.exp();
            &&& value_valid(d) && value_valid(sc) && value_valid(ex)
            &&& Quantity::read(ex) == Some(Quantity::exact(y))
            &&& y.wf() && y.above(0real) && expr_w::denotes(ex, y)
        }),
{
    let n = dot_val->Real_0;
    let x = Cut::point(n.x);
    let m = Cut::point(n.mag);
    let t = Cut::point(feat_dim as real);
    let r = t.sqrt();
    lemma_point(n.x);
    lemma_point(n.mag);
    lemma_point(feat_dim as real);
    lemma_point(0real);
    limits::lemma_point_order(0real, feat_dim as real);
    root::lemma_sqrt(t);
    root::lemma_square_order(r, 0real);
    let d = eval_unary(UnaryOp::Sqrt, Value::Real(exact(feat_dim as real)));
    verimath_check::model_proofs::opspec::quantity::lemma_value(Quantity { x: r, mag: r });
    ring::quotient::lemma_abs_point(n.x);
    limits::lemma_point_order(abs(n.x), n.mag);
    ring::quotient::lemma_div(x, r);
    ring::quotient::lemma_div_bound(x, r, m);
    let q_sc = Quantity { x: x.div(r), mag: m.div(r.abs()) };
    let sc = eval_binary(verimath_model::opspec::BinaryOp::Div, dot_val, d);
    agreement::lemma_binary(verimath_model::opspec::BinaryOp::Div, dot_val, d);
    verimath_check::model_proofs::opspec::quantity::lemma_value(q_sc);
    reveal(Cut::div);
    let ideal = x.mul(r.reciprocal());
    assert(x.div(r) == ideal);
    let y = ideal.exp();
    verimath_check::model_proofs::analysis::exponential::lemma_exp(ideal);
    let ex = eval_unary(UnaryOp::Exp, sc);
    verimath_check::model_proofs::opspec::quantity::lemma_value(Quantity::exact(y));
    ring::quotient::lemma_abs(y);
}

/// Inner dot-fold local frame helper (clean quantifier trigger).
pub open spec fn nd_dot_frame(d: int, a: Value, outer: Seq<Value>) -> Seq<Value> {
    seq![Value::Int(d), a] + outer
}

/// Evaluate the inner `feat_dim`-step BF16 dot fold.
pub proof fn lemma_eval_dot_steps(
    ec: TcNdEvalCtx,
    outer_locals: Seq<Value>,
    j: int,
    d_start: int,
    acc: Value,
)
    requires
        tc_spec_buffers_ok(&ec.s, &ec.sp),
        ec.ast.shape(ec.s.math.nodes@, &ec.sp),
        ec.p.len() == 4 && 0 <= ec.p[0] < ec.sp.batch as int && 0 <= ec.p[1] < ec.sp.heads as int
            && 0 <= ec.p[2] < ec.sp.seq_len as int && 0 <= j < ec.sp.seq_len as int,
        0 <= d_start <= ec.sp.feat_dim as int,
        acc is Real && acc->Real_0.valid && abs(acc->Real_0.x) <= acc->Real_0.mag,
        ({
            let group = ec.p[1] / (ec.sp.per_group as int);
            let q_row = (ec.p[0] * (ec.sp.heads as int) + ec.p[1]) * (ec.sp.seq_len as int)
                + ec.p[2];
            let k_row = (ec.p[0] * (ec.sp.kv_heads as int) + group) * (ec.sp.seq_len as int) + j;
            let q_sh = buffer_shape(&ec.s, &ec.inp, ec.sp.q_buf as int);
            let k_sh = buffer_shape(&ec.s, &ec.inp, ec.sp.k_buf as int);
            &&& acc->Real_0.x == tc_flat_dot_real(
                &ec.inp,
                ec.sp.q_buf as int,
                ec.sp.k_buf as int,
                q_sh,
                k_sh,
                q_row,
                k_row,
                ec.sp.feat_dim as int,
                d_start as nat,
            )
            &&& forall|d: int, a: Value|
                0 <= d < ec.sp.feat_dim as int && value_valid(a) ==> {
                    let frame = #[trigger] nd_dot_frame(d, a, outer_locals);
                    let qb = old_bits(
                        &ec.inp,
                        ec.sp.q_buf as int,
                        coord(q_sh, q_row * (ec.sp.feat_dim as int) + d),
                    );
                    let kb = old_bits(
                        &ec.inp,
                        ec.sp.k_buf as int,
                        coord(k_sh, k_row * (ec.sp.feat_dim as int) + d),
                    );
                    &&& eval_node(&ec.s, ec.s.math.nodes@, &ec.inp, ec.p, frame, &ec.ast.q_read)
                        == Value::Real(exact(Storage::Bf16.decode(qb)))
                    &&& eval_node(&ec.s, ec.s.math.nodes@, &ec.inp, ec.p, frame, &ec.ast.k_read)
                        == Value::Real(exact(Storage::Bf16.decode(kb)))
                }
        }),
    ensures
        ({
            let group = ec.p[1] / (ec.sp.per_group as int);
            let q_row = (ec.p[0] * (ec.sp.heads as int) + ec.p[1]) * (ec.sp.seq_len as int)
                + ec.p[2];
            let k_row = (ec.p[0] * (ec.sp.kv_heads as int) + group) * (ec.sp.seq_len as int) + j;
            let q_sh = buffer_shape(&ec.s, &ec.inp, ec.sp.q_buf as int);
            let k_sh = buffer_shape(&ec.s, &ec.inp, ec.sp.k_buf as int);
            let res = eval_steps(
                &ec.s,
                ec.s.math.nodes@,
                &ec.inp,
                ec.p,
                outer_locals,
                None,
                ec.ast.dot_step,
                d_start,
                ec.sp.feat_dim as int,
                acc,
            );
            &&& res is Real && res->Real_0.valid && abs(res->Real_0.x) <= res->Real_0.mag
            &&& res->Real_0.x == tc_flat_dot_real(
                &ec.inp,
                ec.sp.q_buf as int,
                ec.sp.k_buf as int,
                q_sh,
                k_sh,
                q_row,
                k_row,
                ec.sp.feat_dim as int,
                ec.sp.feat_dim as nat,
            )
        }),
    decreases ec.sp.feat_dim as int - d_start,
{
    reveal(TcNdAst::shape);
    if d_start < ec.sp.feat_dim as int {
        let group = ec.p[1] / (ec.sp.per_group as int);
        let q_row = (ec.p[0] * (ec.sp.heads as int) + ec.p[1]) * (ec.sp.seq_len as int) + ec.p[2];
        let k_row = (ec.p[0] * (ec.sp.kv_heads as int) + group) * (ec.sp.seq_len as int) + j;
        let q_sh = buffer_shape(&ec.s, &ec.inp, ec.sp.q_buf as int);
        let k_sh = buffer_shape(&ec.s, &ec.inp, ec.sp.k_buf as int);
        let frame = nd_dot_frame(d_start, acc, outer_locals);
        assert(frame[1] == acc);
        let qv = Storage::Bf16.decode(
            old_bits(
                &ec.inp,
                ec.sp.q_buf as int,
                coord(q_sh, q_row * (ec.sp.feat_dim as int) + d_start),
            ),
        );
        let kv = Storage::Bf16.decode(
            old_bits(
                &ec.inp,
                ec.sp.k_buf as int,
                coord(k_sh, k_row * (ec.sp.feat_dim as int) + d_start),
            ),
        );
        let prod_n = exact(qv).times(exact(kv));
        let next_n = acc->Real_0.plus(prod_n);
        assert(eval_node(&ec.s, ec.s.math.nodes@, &ec.inp, ec.p, frame, &ec.ast.dot_acc) == acc);
        assert(eval_node(&ec.s, ec.s.math.nodes@, &ec.inp, ec.p, frame, &ec.ast.q_read)
            == Value::Real(exact(qv)));
        assert(eval_node(&ec.s, ec.s.math.nodes@, &ec.inp, ec.p, frame, &ec.ast.k_read)
            == Value::Real(exact(kv)));
        assert(eval_node(&ec.s, ec.s.math.nodes@, &ec.inp, ec.p, frame, &ec.ast.dot_term)
            == Value::Real(prod_n));
        assert(eval_node(&ec.s, ec.s.math.nodes@, &ec.inp, ec.p, frame, &ec.ast.dot_step)
            == Value::Real(next_n));
        assert(abs(qv * kv) == abs(qv) * abs(kv)) by (nonlinear_arith)
            requires
                abs(qv) == if qv >= 0real {
                    qv
                } else {
                    -qv
                },
                abs(kv) == if kv >= 0real {
                    kv
                } else {
                    -kv
                },
                abs(qv * kv) == if qv * kv >= 0real {
                    qv * kv
                } else {
                    -(qv * kv)
                },
        ;
        assert(next_n.valid && abs(next_n.x) <= next_n.mag);
        lemma_eval_dot_steps(ec, outer_locals, j, d_start + 1, Value::Real(next_n));
    }
}

} // verus!
