//! Shared evaluation and tolerance-bridge proof lemmas for online
//! rescaled-monoid specifications (`Flat1D` and `MultiDim`).
use super::spec_types::*;
use crate::tiled::contraction_eval::*;
use verikernel_model::hardware::scalar::inner_product::scale;
use verimath_check::model_proofs::analysis::*;
use verimath_check::model_proofs::opspec::*;
use verimath_check::model_proofs::rounding::*;
use verimath_model::analysis::exponential::weighted::*;
use verimath_model::analysis::Cut;
use verimath_model::number::*;
use verimath_model::opspec::expr::weighted::{self as expr_w, *};
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::value::quantity::Quantity;
use verimath_model::opspec::value::*;
use verimath_model::opspec::{
    BinaryOp, Expr, OpSpec, Sort, Storage, TolerancePolicy, ToleranceScale, UnaryOp, ValueId,
};
use verimath_model::rounding::*;
use verimath_model::CoreDy;
use vstd::arithmetic::power2::*;
use vstd::prelude::*;

pub use super::spec_eval_out::*;

verus! {

/// Prove `horner_flat(sh, cs) == offset(sh, cs)` for any rank `>= 1`.
pub proof fn lemma_horner_eq_offset(sh: Shape, cs: Shape)
    requires
        sh.len() >= 1,
        sh.len() == cs.len(),
        inside(sh, cs),
    ensures
        horner_flat(sh, cs) == offset(sh, cs),
    decreases sh.len(),
{
    if sh.len() == 1 {
        assert(sh.skip(1) =~= Seq::<int>::empty());
        assert(cs.skip(1) =~= Seq::<int>::empty());
        assert(sh.skip(1).len() == 0);
        assert(size(sh.skip(1)) == 1nat);
        assert(offset(sh.skip(1), cs.skip(1)) == 0);
        assert(offset(sh, cs) == cs[0] * (size(sh.skip(1)) as int) + offset(
            sh.skip(1),
            cs.skip(1),
        ));
        assert(offset(sh, cs) == cs[0]);
    } else {
        lemma_horner_eq_offset(sh.drop_last(), cs.drop_last());
        lemma_offset_drop_last(sh, cs);
    }
}

proof fn lemma_offset_drop_last(sh: Shape, cs: Shape)
    requires
        sh.len() >= 2,
        sh.len() == cs.len(),
        inside(sh, cs),
    ensures
        offset(sh, cs) == offset(sh.drop_last(), cs.drop_last()) * sh.last() + cs.last(),
    decreases sh.len(),
{
    assert(positive(sh)) by {
        assert forall|j: int| 0 <= j < sh.len() implies sh[j] > 0 by {
            assert(0 <= cs[j] < sh[j]);
        }
    }
    if sh.len() == 2 {
        let s1 = sh.skip(1);
        let c1 = cs.skip(1);
        assert(s1 =~= seq![sh[1]] && c1 =~= seq![cs[1]]);
        assert(s1.skip(1) =~= Seq::<int>::empty());
        assert(c1.skip(1) =~= Seq::<int>::empty());
        assert(s1.skip(1).len() == 0);
        assert(size(s1.skip(1)) == 1nat);
        assert(size(s1) == (s1[0] as nat) * size(s1.skip(1)));
        assert(size(s1) == sh[1] as nat);
        assert(offset(s1.skip(1), c1.skip(1)) == 0);
        assert(offset(s1, c1) == c1[0] * (size(s1.skip(1)) as int) + offset(
            s1.skip(1),
            c1.skip(1),
        ));
        assert(offset(s1, c1) == cs[1]);
        let dsh = sh.drop_last();
        let dcs = cs.drop_last();
        assert(dsh =~= seq![sh[0]] && dcs =~= seq![cs[0]]);
        assert(dsh.skip(1) =~= Seq::<int>::empty());
        assert(dcs.skip(1) =~= Seq::<int>::empty());
        assert(size(dsh.skip(1)) == 1nat);
        assert(offset(dsh.skip(1), dcs.skip(1)) == 0);
        assert(offset(dsh, dcs) == cs[0]);
    } else {
        let tail_sh = sh.skip(1);
        let tail_cs = cs.skip(1);
        assert(inside(tail_sh, tail_cs));
        lemma_offset_drop_last(tail_sh, tail_cs);
        lemma_size_drop_last(tail_sh);
        assert(tail_sh.drop_last() =~= sh.drop_last().skip(1));
        assert(tail_cs.drop_last() =~= cs.drop_last().skip(1));
        assert(tail_sh.last() == sh.last() && tail_cs.last() == cs.last());
        let head = cs[0];
        let st = size(tail_sh.drop_last()) as int;
        let last = sh.last();
        let ot = offset(tail_sh.drop_last(), tail_cs.drop_last());
        assert(offset(sh, cs) == head * (st * last) + (ot * last + cs.last())) by (nonlinear_arith)
            requires
                offset(sh, cs) == head * (size(tail_sh) as int) + offset(tail_sh, tail_cs),
                size(tail_sh) as int == st * last,
                offset(tail_sh, tail_cs) == ot * last + cs.last(),
        ;
        assert(offset(sh.drop_last(), cs.drop_last()) == head * st + ot);
        assert(head * (st * last) + (ot * last + cs.last()) == (head * st + ot) * last + cs.last())
            by (nonlinear_arith);
    }
}

/// Evaluate `MaskAst` when `i_id` evaluates to `i` and `j_id` evaluates to `j`.
pub proof fn lemma_eval_mask_ast(
    s: &OpSpec,
    inp: &InputState,
    coords: Shape,
    locals: Seq<Value>,
    lsorts: Seq<Sort>,
    rank: int,
    mask: MaskKind,
    ast: MaskAst,
    i_id: ValueId,
    j_id: ValueId,
    i: int,
    j: int,
)
    requires
        mask.well_formed(),
        ast.shape(s.math.nodes@, mask, i_id, j_id),
        !(mask is Full),
        expr_sort(s, rank, lsorts, &i_id) == Some(Sort::Int),
        expr_sort(s, rank, lsorts, &j_id) == Some(Sort::Int),
        eval_node(s, s.math.nodes@, inp, coords, locals, &i_id) == Value::Int(i),
        eval_node(s, s.math.nodes@, inp, coords, locals, &j_id) == Value::Int(j),
    ensures
        expr_sort(s, rank, lsorts, &ast.cond_id()) == Some(Sort::Bool),
        eval_node(s, s.math.nodes@, inp, coords, locals, &ast.cond_id()) == Value::Bool(
            !mask.active(i, j),
        ),
{
    match (ast, mask) {
        (MaskAst::CausalLt { cond, .. }, MaskKind::Causal) => {
            assert(expr_sort(s, rank, lsorts, &cond) == Some(Sort::Bool));
            assert(eval_node(s, s.math.nodes@, inp, coords, locals, &cond) == Value::Bool(i < j));
        },
        (MaskAst::CausalGt { cond, .. }, MaskKind::Causal) => {
            assert(expr_sort(s, rank, lsorts, &cond) == Some(Sort::Bool));
            assert(eval_node(s, s.math.nodes@, inp, coords, locals, &cond) == Value::Bool(j > i));
        },
        (
            MaskAst::Window { cond, causal_id, causal_gt, win_id, win_gt, sub_id, w_lit, .. },
            MaskKind::SlidingWindow { window },
        ) => {
            assert(expr_sort(s, rank, lsorts, &causal_id) == Some(Sort::Bool));
            assert(expr_sort(s, rank, lsorts, &sub_id) == Some(Sort::Int));
            assert(expr_sort(s, rank, lsorts, &w_lit) == Some(Sort::Int));
            assert(expr_sort(s, rank, lsorts, &win_id) == Some(Sort::Bool));
            assert(expr_sort(s, rank, lsorts, &cond) == Some(Sort::Bool));
            if causal_gt {
                assert(eval_node(s, s.math.nodes@, inp, coords, locals, &causal_id) == Value::Bool(
                    j > i,
                ));
            } else {
                assert(eval_node(s, s.math.nodes@, inp, coords, locals, &causal_id) == Value::Bool(
                    i < j,
                ));
            }
            assert(eval_node(s, s.math.nodes@, inp, coords, locals, &sub_id) == Value::Int(i - j));
            if win_gt {
                assert(eval_node(s, s.math.nodes@, inp, coords, locals, &w_lit) == Value::Int(
                    (window as int) - 1,
                ));
                assert(eval_node(s, s.math.nodes@, inp, coords, locals, &win_id) == Value::Bool(
                    i - j > (window as int) - 1,
                ));
            } else {
                assert(eval_node(s, s.math.nodes@, inp, coords, locals, &w_lit) == Value::Int(
                    window as int,
                ));
                assert(eval_node(s, s.math.nodes@, inp, coords, locals, &win_id) == Value::Bool(
                    i - j >= window as int,
                ));
            }
            assert(eval_node(s, s.math.nodes@, inp, coords, locals, &cond) == Value::Bool(
                (i < j) || (i - j >= window as int),
            ));
        },
        _ => {},
    }
}

/// Evaluate `exp(dot / sqrt(to_real(128)))` for any valid `Number` dot value.
pub proof fn lemma_eval_scaled_exp(dot_val: Value)
    requires
        dot_val is Real,
        dot_val->Real_0.valid,
        abs(dot_val->Real_0.x) <= dot_val->Real_0.mag,
    ensures
        ({
            let d = eval_unary(UnaryOp::Sqrt, Value::Real(exact(128real)));
            let sc = eval_binary(BinaryOp::Div, dot_val, d);
            let ex = eval_unary(UnaryOp::Exp, sc);
            let y = scale::ideal(dot_val->Real_0.x).exp();
            &&& value_valid(d) && value_valid(sc) && value_valid(ex)
            &&& Quantity::read(ex) == Some(Quantity::exact(y))
            &&& y.wf() && y.above(0real)
            &&& expr_w::denotes(sc, scale::ideal(dot_val->Real_0.x))
            &&& expr_w::denotes(ex, y)
        }),
{
    let n = dot_val->Real_0;
    let x = Cut::point(n.x);
    let m = Cut::point(n.mag);
    let t = Cut::point(128real);
    let r = t.sqrt();
    lemma_point(n.x);
    lemma_point(n.mag);
    lemma_point(128real);
    lemma_point(0real);
    limits::lemma_point_order(0real, 128real);
    root::lemma_sqrt(t);
    root::lemma_square_order(r, 0real);
    assert(r.above(0real) && r != Cut::point(0real));

    let d = eval_unary(UnaryOp::Sqrt, Value::Real(exact(128real)));
    verimath_check::model_proofs::opspec::quantity::lemma_value(Quantity { x: r, mag: r });
    assert(Quantity::read(d) == Some(Quantity { x: r, mag: r }));
    assert(value_valid(d));

    ring::quotient::lemma_abs_point(n.x);
    limits::lemma_point_order(abs(n.x), n.mag);
    ring::quotient::lemma_div(x, r);
    ring::quotient::lemma_div_bound(x, r, m);
    let q_sc = Quantity { x: x.div(r), mag: m.div(r.abs()) };
    assert(q_sc.valid());
    let sc = eval_binary(BinaryOp::Div, dot_val, d);
    agreement::lemma_binary(BinaryOp::Div, dot_val, d);
    verimath_check::model_proofs::opspec::quantity::lemma_value(q_sc);
    assert(Quantity::read(sc) == Some(q_sc));
    assert(value_valid(sc));

    reveal(Cut::div);
    assert(x.div(r) == scale::ideal(n.x));
    let y = scale::ideal(n.x).exp();
    verimath_check::model_proofs::analysis::exponential::lemma_exp(scale::ideal(n.x));
    let ex = eval_unary(UnaryOp::Exp, sc);
    verimath_check::model_proofs::opspec::quantity::lemma_value(Quantity::exact(y));
    assert(Quantity::read(ex) == Some(Quantity::exact(y)));
    assert(value_valid(ex));
    ring::quotient::lemma_abs(y);
}

/// Evaluate a 128-term `Fold(0, 0, 128, acc + q_d * k_d)` given per-index Q and K reads.
pub proof fn lemma_eval_dot_fold_steps(
    s: &OpSpec,
    inp: &InputState,
    coords: Shape,
    outer_locals: Seq<Value>,
    step_id: ValueId,
    acc_id: ValueId,
    term_id: ValueId,
    lhs_id: ValueId,
    rhs_id: ValueId,
    q_buf: int,
    k_buf: int,
    q_sh: Shape,
    k_sh: Shape,
    q_row: int,
    k_row: int,
    d_start: int,
    acc: Value,
)
    requires
        node_at(s.math.nodes@, acc_id) == Some(Expr::Local { depth: 1 }),
        node_at(s.math.nodes@, step_id) == Some(
            Expr::Binary { binary_op: BinaryOp::Add, lhs: acc_id, rhs: term_id },
        ),
        node_at(s.math.nodes@, term_id) == Some(
            Expr::Binary { binary_op: BinaryOp::Mul, lhs: lhs_id, rhs: rhs_id },
        ),
        0 <= d_start <= 128,
        acc is Real && acc->Real_0.valid && abs(acc->Real_0.x) <= acc->Real_0.mag,
        acc->Real_0.x == flat_dot_real(inp, q_buf, k_buf, q_sh, k_sh, q_row, k_row, d_start as nat),
        forall|d: int, a: Value|
            0 <= d < 128 && value_valid(a) ==> {
                let frame = #[trigger] dot_frame(d, a, outer_locals);
                let qb = old_bits(inp, q_buf, coord(q_sh, q_row * 128 + d));
                let kb = old_bits(inp, k_buf, coord(k_sh, k_row * 128 + d));
                &&& eval_node(s, s.math.nodes@, inp, coords, frame, &lhs_id) == Value::Real(
                    exact(Storage::Bf16.decode(qb)),
                )
                &&& eval_node(s, s.math.nodes@, inp, coords, frame, &rhs_id) == Value::Real(
                    exact(Storage::Bf16.decode(kb)),
                )
            },
    ensures
        ({
            let res = eval_steps(
                s,
                s.math.nodes@,
                inp,
                coords,
                outer_locals,
                None,
                step_id,
                d_start,
                128,
                acc,
            );
            &&& res is Real && res->Real_0.valid && abs(res->Real_0.x) <= res->Real_0.mag
            &&& res->Real_0.x == flat_dot_real(inp, q_buf, k_buf, q_sh, k_sh, q_row, k_row, 128)
        }),
    decreases 128 - d_start,
{
    if d_start < 128 {
        let frame = dot_frame(d_start, acc, outer_locals);
        assert(frame[1] == acc);
        let qb = old_bits(inp, q_buf, coord(q_sh, q_row * 128 + d_start));
        let kb = old_bits(inp, k_buf, coord(k_sh, k_row * 128 + d_start));
        let qv = Storage::Bf16.decode(qb);
        let kv = Storage::Bf16.decode(kb);
        assert(eval_node(s, s.math.nodes@, inp, coords, frame, &acc_id) == acc);
        assert(eval_node(s, s.math.nodes@, inp, coords, frame, &lhs_id) == Value::Real(exact(qv)));
        assert(eval_node(s, s.math.nodes@, inp, coords, frame, &rhs_id) == Value::Real(exact(kv)));
        let prod_n = exact(qv).times(exact(kv));
        assert(eval_binary(BinaryOp::Mul, Value::Real(exact(qv)), Value::Real(exact(kv)))
            == Value::Real(prod_n));
        assert(eval_node(s, s.math.nodes@, inp, coords, frame, &term_id) == Value::Real(prod_n));
        let next_n = acc->Real_0.plus(prod_n);
        assert(eval_binary(BinaryOp::Add, acc, Value::Real(prod_n)) == Value::Real(next_n));
        assert(eval_node(s, s.math.nodes@, inp, coords, frame, &step_id) == Value::Real(next_n));
        assert(abs(qv * kv) == abs(qv) * abs(kv)) by {
            let aq = if qv >= 0real {
                qv
            } else {
                -qv
            };
            let ak = if kv >= 0real {
                kv
            } else {
                -kv
            };
            if qv >= 0real && kv >= 0real {
                assert(qv * kv >= 0real && qv * kv == aq * ak) by (nonlinear_arith)
                    requires
                        qv >= 0real && kv >= 0real && aq == qv && ak == kv,
                ;
            } else if qv >= 0real && kv < 0real {
                assert(qv * kv <= 0real && -(qv * kv) == aq * ak) by (nonlinear_arith)
                    requires
                        qv >= 0real && kv < 0real && aq == qv && ak == -kv,
                ;
            } else if qv < 0real && kv >= 0real {
                assert(qv * kv <= 0real && -(qv * kv) == aq * ak) by (nonlinear_arith)
                    requires
                        qv < 0real && kv >= 0real && aq == -qv && ak == kv,
                ;
            } else {
                assert(qv * kv >= 0real && qv * kv == aq * ak) by (nonlinear_arith)
                    requires
                        qv < 0real && kv < 0real && aq == -qv && ak == -kv,
                ;
            }
        }
        assert(next_n.valid && abs(next_n.x) <= next_n.mag);
        lemma_eval_dot_fold_steps(
            s,
            inp,
            coords,
            outer_locals,
            step_id,
            acc_id,
            term_id,
            lhs_id,
            rhs_id,
            q_buf,
            k_buf,
            q_sh,
            k_sh,
            q_row,
            k_row,
            d_start + 1,
            Value::Real(next_n),
        );
    }
}

/// Evaluate a `dim_or_len_matches` node to `Value::Int(d.eval(inp))` and sort `Sort::Int`.
pub proof fn lemma_eval_dim_or_len(
    s: &OpSpec,
    inp: &InputState,
    coords: Shape,
    locals: Seq<Value>,
    lsorts: Seq<Sort>,
    rank: int,
    id: ValueId,
    d: DimSource,
    buf: u32,
    axis: u32,
)
    requires
        d.valid_in(s.domain.dims@),
        (buf as int) < s.domain.buffers@.len(),
        (axis as int) < s.domain.buffers@[buf as int].shape@.len(),
        d.matches_extent(s.domain.buffers@[buf as int].shape@[axis as int]),
        dim_or_len_matches(s.math.nodes@, id, d, buf, axis),
    ensures
        expr_sort(s, rank, lsorts, &id) == Some(Sort::Int),
        eval_node(s, s.math.nodes@, inp, coords, locals, &id) == Value::Int(d.eval(inp)),
{
    if dim_expr_matches(s.math.nodes@, id, d) {
        lemma_dim_expr_eval(s, inp, coords, locals, lsorts, rank, id, d);
    } else {
        assert(node_at(s.math.nodes@, id) == Some(Expr::Length { buf, axis }));
        assert(buffer_shape(s, inp, buf as int)[axis as int] == d.eval(inp));
    }
}

/// Evaluate a multi-dimensional `md_index_matches` Horner index node.
pub proof fn lemma_eval_md_index(
    s: &OpSpec,
    inp: &InputState,
    coords: Shape,
    locals: Seq<Value>,
    lsorts: Seq<Sort>,
    batch_dims: Seq<DimSource>,
    h_or_kv: u32,
    seq_dim: DimSource,
    buf: u32,
    idx_id: ValueId,
    hg_check: spec_fn(ValueId) -> bool,
    pos_check: spec_fn(ValueId) -> bool,
    comp_check: spec_fn(ValueId) -> bool,
    hg_val: int,
    pos_val: int,
    comp_val: int,
)
    requires
        (buf as int) < s.domain.buffers@.len(),
        batch_dims.len() < 60,
        s.domain.buffers@[buf as int].shape@.len() == batch_dims.len() + 3,
        coords.len() == batch_dims.len() + 3,
        h_or_kv > 0,
        seq_dim.valid_in(s.domain.dims@),
        seq_dim.matches_extent(s.domain.buffers@[buf as int].shape@[(batch_dims.len() + 1) as int]),
        DimSource::Const(h_or_kv as u64).matches_extent(
            s.domain.buffers@[buf as int].shape@[batch_dims.len() as int],
        ),
        DimSource::Const(128).matches_extent(
            s.domain.buffers@[buf as int].shape@[(batch_dims.len() + 2) as int],
        ),
        forall|j: int|
            0 <= j < batch_dims.len() ==> (#[trigger] batch_dims[j]).valid_in(s.domain.dims@),
        md_index_matches(
            s.math.nodes@,
            idx_id,
            batch_dims,
            h_or_kv,
            seq_dim,
            buf,
            hg_check,
            pos_check,
            comp_check,
        ),
        forall|id: ValueId| #[trigger]
            hg_check(id) ==> expr_sort(s, coords.len() as int, lsorts, &id) == Some(Sort::Int)
                && eval_node(s, s.math.nodes@, inp, coords, locals, &id) == Value::Int(hg_val),
        forall|id: ValueId| #[trigger]
            pos_check(id) ==> expr_sort(s, coords.len() as int, lsorts, &id) == Some(Sort::Int)
                && eval_node(s, s.math.nodes@, inp, coords, locals, &id) == Value::Int(pos_val),
        forall|id: ValueId| #[trigger]
            comp_check(id) ==> expr_sort(s, coords.len() as int, lsorts, &id) == Some(Sort::Int)
                && eval_node(s, s.math.nodes@, inp, coords, locals, &id) == Value::Int(comp_val),
    ensures
        expr_sort(s, coords.len() as int, lsorts, &idx_id) == Some(Sort::Int),
        ({
            let r = batch_dims.len() as int;
            let bsh = eval_dims(batch_dims, inp);
            let b_flat = if r == 0 {
                0
            } else {
                horner_flat(bsh, coords.subrange(0, r))
            };
            let seq_len = seq_dim.eval(inp);
            eval_node(s, s.math.nodes@, inp, coords, locals, &idx_id) == Value::Int(
                ((b_flat * (h_or_kv as int) + hg_val) * seq_len + pos_val) * 128 + comp_val,
            )
        }),
{
    hide(eval_node);
    hide(expr_sort);
    let r = batch_dims.len();
    let rank = coords.len() as int;
    let bsh = eval_dims(batch_dims, inp);
    let b_flat = if r == 0 {
        0
    } else {
        horner_flat(bsh, coords.subrange(0, r as int))
    };
    let seq_len = seq_dim.eval(inp);
    let (mul_d, comp_id) = match node_at(s.math.nodes@, idx_id) {
        Some(Expr::Binary { binary_op: BinaryOp::Add, lhs, rhs }) => (lhs, rhs),
        _ => return,
    };
    let (row_id, d_lit) = match node_at(s.math.nodes@, mul_d) {
        Some(Expr::Binary { binary_op: BinaryOp::Mul, lhs, rhs }) => (lhs, rhs),
        _ => return,
    };
    let (mul_s, pos_id) = match node_at(s.math.nodes@, row_id) {
        Some(Expr::Binary { binary_op: BinaryOp::Add, lhs, rhs }) => (lhs, rhs),
        _ => return,
    };
    let (bh_id, s_id) = match node_at(s.math.nodes@, mul_s) {
        Some(Expr::Binary { binary_op: BinaryOp::Mul, lhs, rhs }) => (lhs, rhs),
        _ => return,
    };
    lemma_eval_dim_or_len(
        s,
        inp,
        coords,
        locals,
        lsorts,
        rank,
        d_lit,
        DimSource::Const(128),
        buf,
        (r + 2) as u32,
    );
    lemma_eval_dim_or_len(s, inp, coords, locals, lsorts, rank, s_id, seq_dim, buf, (r + 1) as u32);
    if r == 0 {
        assert(hg_check(bh_id));
    } else {
        let (mul_h, hg_id) = match node_at(s.math.nodes@, bh_id) {
            Some(Expr::Binary { binary_op: BinaryOp::Add, lhs, rhs }) => (lhs, rhs),
            _ => return,
        };
        let (b_pref, h_lit) = match node_at(s.math.nodes@, mul_h) {
            Some(Expr::Binary { binary_op: BinaryOp::Mul, lhs, rhs }) => (lhs, rhs),
            _ => return,
        };
        lemma_eval_dim_or_len(
            s,
            inp,
            coords,
            locals,
            lsorts,
            rank,
            h_lit,
            DimSource::Const(h_or_kv as u64),
            buf,
            r as u32,
        );
        let axes = Seq::new(r, |ax: int| ax as u32);
        lemma_horner_prefix_eval(s, inp, coords, locals, lsorts, batch_dims, axes, r, b_pref);
        assert(Seq::new(r, |j: int| batch_dims[j].eval(inp)) =~= eval_dims(batch_dims, inp));
        assert(Seq::new(r, |j: int| coords[axes[j] as int]) =~= coords.subrange(0, r as int));
        assert(expr_sort(s, rank, lsorts, &mul_h) == Some(Sort::Int) && eval_node(
            s,
            s.math.nodes@,
            inp,
            coords,
            locals,
            &mul_h,
        ) == Value::Int(b_flat * (h_or_kv as int))) by {
            reveal(expr_sort);
            reveal(eval_node);
        }
        assert(hg_check(hg_id));
        assert(expr_sort(s, rank, lsorts, &bh_id) == Some(Sort::Int) && eval_node(
            s,
            s.math.nodes@,
            inp,
            coords,
            locals,
            &bh_id,
        ) == Value::Int(b_flat * (h_or_kv as int) + hg_val)) by {
            reveal(expr_sort);
            reveal(eval_node);
        }
    }
    let bh_val = b_flat * (h_or_kv as int) + hg_val;
    assert(expr_sort(s, rank, lsorts, &mul_s) == Some(Sort::Int) && eval_node(
        s,
        s.math.nodes@,
        inp,
        coords,
        locals,
        &mul_s,
    ) == Value::Int(bh_val * seq_len)) by {
        reveal(expr_sort);
        reveal(eval_node);
    }
    assert(pos_check(pos_id));
    assert(expr_sort(s, rank, lsorts, &row_id) == Some(Sort::Int) && eval_node(
        s,
        s.math.nodes@,
        inp,
        coords,
        locals,
        &row_id,
    ) == Value::Int(bh_val * seq_len + pos_val)) by {
        reveal(expr_sort);
        reveal(eval_node);
    }
    assert(expr_sort(s, rank, lsorts, &mul_d) == Some(Sort::Int) && eval_node(
        s,
        s.math.nodes@,
        inp,
        coords,
        locals,
        &mul_d,
    ) == Value::Int((bh_val * seq_len + pos_val) * 128)) by {
        reveal(expr_sort);
        reveal(eval_node);
    }
    assert(comp_check(comp_id));
    assert(expr_sort(s, rank, lsorts, &idx_id) == Some(Sort::Int) && eval_node(
        s,
        s.math.nodes@,
        inp,
        coords,
        locals,
        &idx_id,
    ) == Value::Int((bh_val * seq_len + pos_val) * 128 + comp_val)) by {
        reveal(expr_sort);
        reveal(eval_node);
    }
}

/// Prove `coord(bsh + [H, S, 128], ((b_flat * H + h) * S + i) * 128 + d) == b_coords + [h, i, d]`.
pub proof fn lemma_md_horner_flat(
    bsh: Shape,
    b_coords: Shape,
    h_dim: int,
    s_dim: int,
    h: int,
    i: int,
    d: int,
)
    requires
        bsh.len() == b_coords.len(),
        inside(bsh, b_coords),
        0 <= h < h_dim,
        0 <= i < s_dim,
        0 <= d < 128,
    ensures
        ({
            let sh = bsh.push(h_dim).push(s_dim).push(128);
            let cs = b_coords.push(h).push(i).push(d);
            let b_flat = if bsh.len() == 0 {
                0
            } else {
                horner_flat(bsh, b_coords)
            };
            let idx = ((b_flat * h_dim + h) * s_dim + i) * 128 + d;
            &&& inside(sh, cs)
            &&& horner_flat(sh, cs) == idx
            &&& offset(sh, cs) == idx
            &&& 0 <= idx < size(sh) as int
            &&& coord(sh, idx) =~= cs
        }),
{
    let sh1 = bsh.push(h_dim);
    let sh2 = sh1.push(s_dim);
    let sh3 = sh2.push(128);
    let cs1 = b_coords.push(h);
    let cs2 = cs1.push(i);
    let cs3 = cs2.push(d);
    assert(sh3.drop_last() =~= sh2 && sh2.drop_last() =~= sh1 && sh1.drop_last() =~= bsh);
    assert(cs3.drop_last() =~= cs2 && cs2.drop_last() =~= cs1 && cs1.drop_last() =~= b_coords);
    assert(sh1.len() == bsh.len() + 1 && cs1.len() == b_coords.len() + 1);
    assert(sh1.last() == h_dim && cs1.last() == h);
    assert(sh2.last() == s_dim && cs2.last() == i);
    assert(sh3.last() == 128 && cs3.last() == d);
    let b_flat = if bsh.len() == 0 {
        0
    } else {
        horner_flat(bsh, b_coords)
    };
    if bsh.len() == 0 {
        assert(sh1 =~= seq![h_dim] && cs1 =~= seq![h]);
        assert(horner_flat(sh1, cs1) == h);
    } else {
        assert(horner_flat(sh1, cs1) == b_flat * h_dim + h);
    }
    assert(horner_flat(sh2, cs2) == (b_flat * h_dim + h) * s_dim + i);
    assert(horner_flat(sh3, cs3) == ((b_flat * h_dim + h) * s_dim + i) * 128 + d);
    assert(inside(sh3, cs3));
    lemma_horner_coord(sh3, cs3);
    lemma_horner_eq_offset(sh3, cs3);
}

} // verus!
