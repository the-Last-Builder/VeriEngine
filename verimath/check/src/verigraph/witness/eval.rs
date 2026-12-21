//! Verified concrete dyadic interval evaluator over arbitrary-rank tensors.
use super::super::lemmas::*;
use super::super::well_formed::*;
use super::construct::*;
use super::lemmas::*;
use crate::model_proofs::analysis::addition::*;
use crate::model_proofs::analysis::cut as cut_proofs;
use crate::model_proofs::analysis::limits as limits_proofs;
use crate::model_proofs::analysis::positive::*;
use crate::model_proofs::analysis::quotient::*;
use crate::model_proofs::analysis::ring::*;
use crate::model_proofs::analysis::root::*;
use crate::model_proofs::opspec::agreement;
use crate::model_proofs::opspec::quantity as quantity_proofs;
use crate::numerics::*;
use verimath_model::analysis::limits::*;
use verimath_model::analysis::*;
use verimath_model::number::*;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::value::quantity::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use vstd::arithmetic::div_mod::*;
use vstd::arithmetic::power2::*;
use vstd::prelude::*;

verus! {

broadcast use {group_rat_wf, group_dy_wf, group_rat_order};

proof fn lemma_eval_val_matches_point(d: CoreDy)
    ensures
        eval_val_matches(
            EvalVal::Real(CoreValueRange { lo: d, hi: d }),
            Value::Real(exact(real_dy(d))),
        ),
{
    let x = real_dy(d);
    cut_proofs::lemma_point(x);
    cut_proofs::lemma_point(abs(x));
    lemma_abs_point(x);
    limits_proofs::lemma_point_order(abs(x), abs(x));
    limits_proofs::lemma_endpoints(Cut::point(x), x);
}

fn eval_interval_leaf(
    ref_spec: &OpSpec,
    nodes: &Vec<Expr>,
    w: &WitnessInput,
    coords: &Vec<u64>,
    ev_locals: &Vec<EvalVal>,
    e: ValueId,
    op: Expr,
) -> (res: Option<EvalVal>)
    requires
        well_formed(ref_spec),
        graph_ordered(nodes@),
        before(e, nodes@.len() as int),
        nodes@[e.node as int] == op,
        w.wf(ref_spec),
        matches!(
            op,
            Expr::BoolLit { .. }
                | Expr::IntLit { .. }
                | Expr::RealLit { .. }
                | Expr::Dim { .. }
                | Expr::Scalar { .. }
                | Expr::Coord { .. }
                | Expr::Local { .. }
                | Expr::Length { .. }
        ),
    ensures
        res is Some ==> forall|locals: Seq<Value>|
            eval_locals_match(ev_locals@, locals) ==> eval_val_matches(
                res->Some_0,
                eval_node(
                    ref_spec,
                    nodes@,
                    &w.to_input_state(ref_spec),
                    coords_seq(coords@),
                    locals,
                    &e,
                ),
            ),
{
    match op {
        Expr::BoolLit { bool_val } => Some(EvalVal::Bool(bool_val)),
        Expr::IntLit { int_val } => Some(EvalVal::Int(int_val as i128)),
        Expr::RealLit { real_val } => {
            proof {
                lemma_eval_val_matches_point(real_val);
            }
            Some(EvalVal::Real(CoreValueRange { lo: real_val, hi: real_val }))
        },
        Expr::Dim { id } => {
            if (id as usize) < w.dims.len() {
                Some(EvalVal::Int(w.dims[id as usize] as i128))
            } else {
                None
            }
        },
        Expr::Scalar { id } => {
            let si = id as usize;
            if si >= w.scalars.len() {
                return None;
            }
            let sc = ref_spec.domain.scalars[si];
            let (_, val) = w.scalars[si];
            if is_integer_storage(sc.dtype) {
                None
            } else {
                proof {
                    lemma_eval_val_matches_point(val);
                }
                Some(EvalVal::Real(CoreValueRange { lo: val, hi: val }))
            }
        },
        Expr::Coord { axis } => {
            if (axis as usize) < coords.len() {
                Some(EvalVal::Int(coords[axis as usize] as i128))
            } else {
                None
            }
        },
        Expr::Local { depth } => {
            let d = depth as usize;
            if d < ev_locals.len() {
                let res_v = ev_locals[ev_locals.len() - 1 - d];
                proof {
                    assert forall|locals: Seq<Value>|
                        eval_locals_match(ev_locals@, locals) implies eval_val_matches(
                        res_v,
                        locals[d as int],
                    ) by {
                        assert(ev_locals@[ev_locals@.len() - 1 - (d as int)] == res_v);
                    };
                }
                Some(res_v)
            } else {
                None
            }
        },
        Expr::Length { buf, axis } => {
            let b = buf as usize;
            let a = axis as usize;
            if b < ref_spec.domain.buffers.len() && a < ref_spec.domain.buffers[b].shape.len() {
                let sh = eval_shape_concrete(&w.dims, &ref_spec.domain.buffers[b].shape)?;
                Some(EvalVal::Int(sh[a] as i128))
            } else {
                None
            }
        },
        _ => None,
    }
}

pub(super) fn compute_shape_total_and_stride(
    sh: &Vec<u64>,
    watch_axis: Option<usize>,
    s: Ghost<Shape>,
) -> (res: Option<(u128, u128)>)
    requires
        sh@.len() > 0,
        s@.len() == sh@.len(),
        forall|k: int| 0 <= k < sh@.len() ==> (#[trigger] sh@[k]) > 0 && s@[k] == sh@[k] as int,
        match watch_axis {
            Some(ax) => (ax as int) < sh@.len(),
            None => true,
        },
    ensures
        res is Some ==> {
            let (total, axis_stride) = res->Some_0;
            &&& total >= 1
            &&& axis_stride >= 1
            &&& total as nat == size(s@)
            &&& match watch_axis {
                Some(ax) => axis_stride as nat == size(s@.skip((ax + 1) as int)),
                None => true,
            }
        },
{
    let rank = sh.len();
    let mut total: u128 = 1;
    let mut axis_stride: u128 = 1;
    let mut j = rank;
    while j > 0
        invariant
            0 <= j <= rank,
            rank == sh@.len(),
            s@.len() == rank,
            forall|k: int| 0 <= k < rank ==> (#[trigger] sh@[k]) > 0 && s@[k] == sh@[k] as int,
            total >= 1,
            axis_stride >= 1,
            match watch_axis {
                Some(ax) => (ax as int) < rank,
                None => true,
            },
            total as nat == size(s@.skip(j as int)),
            match watch_axis {
                Some(ax) if j <= ax + 1 => axis_stride as nat == size(s@.skip((ax + 1) as int)),
                _ => true,
            },
        decreases j,
    {
        j -= 1;
        let next_total = total.checked_mul(sh[j] as u128)?;
        proof {
            let sj = s@.skip(j as int);
            assert(sj.len() > 0 && sj[0] == s@[j as int]);
            assert(sj.skip(1) =~= s@.skip((j + 1) as int));
            assert(size(sj) == (sj[0] as nat) * size(sj.skip(1)));
            assert(next_total as nat == (sh@[j as int] as nat) * (total as nat))
                by (nonlinear_arith)
                requires
                    next_total == total * (sh@[j as int] as u128),
            ;
            assert(next_total >= 1) by (nonlinear_arith)
                requires
                    total >= 1,
                    sh@[j as int] > 0,
                    next_total == total * (sh@[j as int] as u128),
            ;
        }
        total = next_total;
        if let Some(ax) = watch_axis {
            if j == ax + 1 {
                axis_stride = total;
            }
        }
    }
    proof {
        assert(s@.skip(0) =~= s@);
    }
    Some((total, axis_stride))
}

proof fn lemma_eval_read_witness_sound(
    ref_spec: &OpSpec,
    nodes: Seq<Expr>,
    w: &WitnessInput,
    coords: Seq<u64>,
    locals: Seq<Value>,
    e: ValueId,
    buf: u32,
    index: ValueId,
    idx: int,
    sh: Seq<u64>,
    total: u128,
    axis_stride: u128,
    val: CoreDy,
)
    requires
        well_formed(ref_spec),
        graph_ordered(nodes),
        before(e, nodes.len() as int),
        nodes[e.node as int] == (Expr::Read { buf, index }),
        before(index, e.node as int),
        w.wf(ref_spec),
        (buf as int) < ref_spec.domain.buffers@.len(),
        readable_buffer(ref_spec, buf as int),
        !ref_spec.domain.buffers@[buf as int].dtype.integer(),
        eval_node(ref_spec, nodes, &w.to_input_state(ref_spec), coords_seq(coords), locals, &index)
            == Value::Int(idx),
        0 <= idx < total as int,
        sh.len() == ref_spec.domain.buffers@[buf as int].shape@.len(),
        sh.len() > 0,
        positive(shape(ref_spec.domain.buffers@[buf as int].shape@, witness_dims_fn(w.dims@))),
        forall|k: int|
            0 <= k < sh.len() ==> shape(
                ref_spec.domain.buffers@[buf as int].shape@,
                witness_dims_fn(w.dims@),
            )[k] == (#[trigger] sh[k]) as int,
        total as nat == size(
            shape(ref_spec.domain.buffers@[buf as int].shape@, witness_dims_fn(w.dims@)),
        ),
        match w.buffers@[buf as int] {
            BufPattern::Const { val: v, .. } => val == v,
            BufPattern::AxisTwo { axis, val0, val1, .. } => {
                if (axis as int) < sh.len() {
                    axis_stride as nat == size(
                        shape(
                            ref_spec.domain.buffers@[buf as int].shape@,
                            witness_dims_fn(w.dims@),
                        ).skip((axis as int) + 1),
                    ) && val == if ((idx / (axis_stride as int)) % (sh[axis as int] as int)) == 0 {
                        val0
                    } else {
                        val1
                    }
                } else {
                    val == val1
                }
            },
        },
    ensures
        eval_val_matches(
            EvalVal::Real(CoreValueRange { lo: val, hi: val }),
            eval_node(ref_spec, nodes, &w.to_input_state(ref_spec), coords_seq(coords), locals, &e),
        ),
{
    reveal(super::indices::index_bits);
    let inp = w.to_input_state(ref_spec);
    let s = shape(ref_spec.domain.buffers@[buf as int].shape@, inp.dims);
    lemma_coord_inside(s, idx);
    let p = coord(s, idx);
    if let BufPattern::AxisTwo { axis, .. } = w.buffers@[buf as int] {
        if (axis as int) < s.len() {
            assert(p[axis as int] == (idx / (axis_stride as int)) % (sh[axis as int] as int));
        }
    }
    lemma_eval_val_matches_point(val);
}

fn eval_interval_read(
    ref_spec: &OpSpec,
    nodes: &Vec<Expr>,
    w: &WitnessInput,
    coords: &Vec<u64>,
    ev_locals: &mut Vec<EvalVal>,
    e: ValueId,
    buf: u32,
    index: ValueId,
) -> (res: Option<EvalVal>)
    requires
        well_formed(ref_spec),
        graph_ordered(nodes@),
        before(e, nodes@.len() as int),
        nodes@[e.node as int] == (Expr::Read { buf, index }),
        before(index, e.node as int),
        w.wf(ref_spec),
    ensures
        final(ev_locals)@ == old(ev_locals)@,
        res is Some ==> forall|locals: Seq<Value>|
            eval_locals_match(old(ev_locals)@, locals) ==> eval_val_matches(
                res->Some_0,
                eval_node(
                    ref_spec,
                    nodes@,
                    &w.to_input_state(ref_spec),
                    coords_seq(coords@),
                    locals,
                    &e,
                ),
            ),
    decreases e.node, 0nat,
{
    let b = buf as usize;
    if b >= ref_spec.domain.buffers.len()
        || !matches!(ref_spec.effects.access[b], Access::In | Access::InOut) || is_integer_storage(
        ref_spec.domain.buffers[b].dtype,
    ) {
        return None;
    }
    let Some(EvalVal::Int(idx)) = eval_interval_node(
        ref_spec,
        nodes,
        w,
        coords,
        ev_locals,
        index,
    ) else {
        return None;
    };
    if idx < 0 {
        return None;
    }
    let sh = eval_shape_concrete(&w.dims, &ref_spec.domain.buffers[b].shape)?;
    let rank = sh.len();
    if rank == 0 {
        return None;
    }
    let watch_axis: Option<usize> = match w.buffers[b] {
        BufPattern::AxisTwo { axis, .. } => if (axis as usize) < rank {
            Some(axis as usize)
        } else {
            None
        },
        BufPattern::Const { .. } => None,
    };
    let ghost s_g = shape(ref_spec.domain.buffers@[b as int].shape@, witness_dims_fn(w.dims@));
    let (total, axis_stride) = compute_shape_total_and_stride(&sh, watch_axis, Ghost(s_g))?;
    if (idx as u128) >= total {
        return None;
    }
    let val = match w.buffers[b] {
        BufPattern::Const { val, .. } => val,
        BufPattern::AxisTwo { axis, val0, val1, .. } => {
            let ax = axis as usize;
            if ax < rank {
                let ax_coord = ((idx as u128) / axis_stride) % (sh[ax] as u128);
                if ax_coord == 0 {
                    val0
                } else {
                    val1
                }
            } else {
                val1
            }
        },
    };
    proof {
        assert forall|locals: Seq<Value>|
            eval_locals_match(old(ev_locals)@, locals) implies eval_val_matches(
            EvalVal::Real(CoreValueRange { lo: val, hi: val }),
            eval_node(
                ref_spec,
                nodes@,
                &w.to_input_state(ref_spec),
                coords_seq(coords@),
                locals,
                &e,
            ),
        ) by {
            lemma_eval_read_witness_sound(
                ref_spec,
                nodes@,
                w,
                coords@,
                locals,
                e,
                buf,
                index,
                idx as int,
                sh@,
                total,
                axis_stride,
                val,
            );
        };
    }
    Some(EvalVal::Real(CoreValueRange { lo: val, hi: val }))
}

proof fn lemma_eval_unary_neg_sound(v: Value, r: CoreValueRange, lo: CoreDy, hi: CoreDy)
    requires
        eval_val_matches(EvalVal::Real(r), v),
        rat_le(dy_to_rat(lo), rat_sub(dy_to_rat(CoreDy { m: 0, e: 0 }), dy_to_rat(r.hi))),
        rat_le(rat_sub(dy_to_rat(CoreDy { m: 0, e: 0 }), dy_to_rat(r.lo)), dy_to_rat(hi)),
    ensures
        eval_val_matches(EvalVal::Real(CoreValueRange { lo, hi }), eval_unary(UnaryOp::Neg, v)),
{
    let z = CoreDy { m: 0, e: 0 };
    cut_proofs::lemma_point(0real);
    lemma_real_dy_mul_two(0, 0);
    match v {
        Value::Real(n) => {
            cut_proofs::lemma_point(n.x);
            cut_proofs::lemma_point(-n.x);
            cut_proofs::lemma_point(n.mag);
            lemma_abs_point(-n.x);
            lemma_abs_point(n.x);
            limits_proofs::lemma_point_order(abs(-n.x), n.mag);
            lemma_add_points(n.x, 0real);
            assert(Cut::point(-n.x) == Cut::point(n.x).neg());
            lemma_cut_interval_sub(
                Cut::point(0real),
                Cut::point(n.x),
                CoreValueRange { lo: z, hi: z },
                r,
                lo,
                hi,
            );
            lemma_neg(Cut::point(n.x));
            lemma_add_zero(Cut::point(n.x).neg());
            lemma_add(Cut::point(0real), Cut::point(n.x).neg());
        },
        Value::Completed(q) => {
            lemma_neg(q.x);
            lemma_abs(q.x);
            let qout = Quantity { x: q.x.neg(), mag: q.mag };
            quantity_proofs::lemma_value(qout);
            lemma_cut_interval_sub(
                Cut::point(0real),
                q.x,
                CoreValueRange { lo: z, hi: z },
                r,
                lo,
                hi,
            );
            lemma_add_zero(q.x.neg());
            lemma_add(Cut::point(0real), q.x.neg());
        },
        _ => {},
    }
}

proof fn lemma_eval_unary_rsqrt_sound(v: Value, r: CoreValueRange, out_r: CoreValueRange)
    requires
        eval_val_matches(EvalVal::Real(r), v),
        real_dy(r.lo) > 0real,
        forall|x: Cut|
            x.wf() && !x.below(real_dy(r.lo)) && !x.above(real_dy(r.hi)) ==> {
                let y = Cut::point(1real).div(x.sqrt());
                &&& y.wf()
                &&& !y.below(real_dy(out_r.lo))
                &&& !y.above(real_dy(out_r.hi))
            },
    ensures
        eval_val_matches(EvalVal::Real(out_r), eval_unary(UnaryOp::Rsqrt, v)),
{
    if let Some(q) = Quantity::read(v) {
        lemma_cut_in_range_iff(q.x, real_dy(r.lo), real_dy(r.hi));
        cut_proofs::lemma_point(real_dy(r.lo));
        assert(Cut::point(real_dy(r.lo)).above(0real));
        assert(q.x.above(0real));
        let y = Cut::point(1real).div(q.x.sqrt());
        let qout = Quantity::exact(y);
        lemma_abs(y);
        quantity_proofs::lemma_value(qout);
    }
}

fn eval_interval_unary(
    ref_spec: &OpSpec,
    nodes: &Vec<Expr>,
    w: &WitnessInput,
    coords: &Vec<u64>,
    ev_locals: &mut Vec<EvalVal>,
    e: ValueId,
    unary_op: UnaryOp,
    arg: ValueId,
) -> (res: Option<EvalVal>)
    requires
        well_formed(ref_spec),
        graph_ordered(nodes@),
        before(e, nodes@.len() as int),
        nodes@[e.node as int] == (Expr::Unary { unary_op, arg }),
        before(arg, e.node as int),
        w.wf(ref_spec),
    ensures
        final(ev_locals)@ == old(ev_locals)@,
        res is Some ==> forall|locals: Seq<Value>|
            eval_locals_match(old(ev_locals)@, locals) ==> eval_val_matches(
                res->Some_0,
                eval_node(
                    ref_spec,
                    nodes@,
                    &w.to_input_state(ref_spec),
                    coords_seq(coords@),
                    locals,
                    &e,
                ),
            ),
    decreases e.node, 0nat,
{
    let av = eval_interval_node(ref_spec, nodes, w, coords, ev_locals, arg)?;
    match (unary_op, av) {
        (UnaryOp::Neg, EvalVal::Real(r)) => {
            let z = core_dy_zero();
            let lo = dy_sub_down(z, r.hi)?;
            let hi = dy_sub_up(z, r.lo)?;
            proof {
                assert forall|locals: Seq<Value>|
                    eval_locals_match(old(ev_locals)@, locals) implies eval_val_matches(
                    EvalVal::Real(CoreValueRange { lo, hi }),
                    eval_node(
                        ref_spec,
                        nodes@,
                        &w.to_input_state(ref_spec),
                        coords_seq(coords@),
                        locals,
                        &e,
                    ),
                ) by {
                    let v = eval_node(
                        ref_spec,
                        nodes@,
                        &w.to_input_state(ref_spec),
                        coords_seq(coords@),
                        locals,
                        &arg,
                    );
                    lemma_eval_unary_neg_sound(v, r, lo, hi);
                };
            }
            Some(EvalVal::Real(CoreValueRange { lo, hi }))
        },
        (UnaryOp::ToReal, EvalVal::Int(i)) if i >= i64::MIN as i128 && i <= i64::MAX as i128 => {
            let d = core_dy_from_int(i as i64);
            proof {
                lemma2_to64();
                lemma_real_dy_mul_two(i, 0);
                assert(d == (CoreDy { m: i, e: 0 }));
                assert(two(0) == 1real);
                assert(real_dy(d) == i as real) by (nonlinear_arith)
                    requires
                        real_dy(d) == (i as real) * 1real,
                ;
                lemma_eval_val_matches_point(d);
            }
            Some(EvalVal::Real(CoreValueRange { lo: d, hi: d }))
        },
        (UnaryOp::Rsqrt, EvalVal::Real(r)) => {
            let z = core_dy_zero();
            if !dy_lt(z, r.lo) || !dy_le(r.lo, r.hi) {
                return None;
            }
            let out_r = dy_rsqrt_interval(r.lo, r.hi)?;
            proof {
                lemma_dy_lt_real(z, r.lo);
                lemma_real_dy_mul_two(0, 0);
                assert forall|locals: Seq<Value>|
                    eval_locals_match(old(ev_locals)@, locals) implies eval_val_matches(
                    EvalVal::Real(out_r),
                    eval_node(
                        ref_spec,
                        nodes@,
                        &w.to_input_state(ref_spec),
                        coords_seq(coords@),
                        locals,
                        &e,
                    ),
                ) by {
                    let v = eval_node(
                        ref_spec,
                        nodes@,
                        &w.to_input_state(ref_spec),
                        coords_seq(coords@),
                        locals,
                        &arg,
                    );
                    lemma_eval_unary_rsqrt_sound(v, r, out_r);
                };
            }
            Some(EvalVal::Real(out_r))
        },
        _ => None,
    }
}

proof fn lemma_eval_binary_real_sound(
    op: BinaryOp,
    vl: Value,
    vr: Value,
    r1: CoreValueRange,
    r2: CoreValueRange,
    out_r: CoreValueRange,
)
    requires
        eval_val_matches(EvalVal::Real(r1), vl),
        eval_val_matches(EvalVal::Real(r2), vr),
        match op {
            BinaryOp::Add => forall|a: Cut, b: Cut|
                a.wf() && b.wf() && !a.below(real_dy(r1.lo)) && !a.above(real_dy(r1.hi))
                    && !b.below(real_dy(r2.lo)) && !b.above(real_dy(r2.hi)) ==> a.add(b).wf()
                    && !a.add(b).below(real_dy(out_r.lo)) && !a.add(b).above(real_dy(out_r.hi)),
            BinaryOp::Sub => forall|a: Cut, b: Cut|
                a.wf() && b.wf() && !a.below(real_dy(r1.lo)) && !a.above(real_dy(r1.hi))
                    && !b.below(real_dy(r2.lo)) && !b.above(real_dy(r2.hi)) ==> a.sub(b).wf()
                    && !a.sub(b).below(real_dy(out_r.lo)) && !a.sub(b).above(real_dy(out_r.hi)),
            BinaryOp::Mul => forall|a: Cut, b: Cut|
                a.wf() && b.wf() && !a.below(real_dy(r1.lo)) && !a.above(real_dy(r1.hi))
                    && !b.below(real_dy(r2.lo)) && !b.above(real_dy(r2.hi)) ==> a.mul(b).wf()
                    && !a.mul(b).below(real_dy(out_r.lo)) && !a.mul(b).above(real_dy(out_r.hi)),
            BinaryOp::Div => forall|a: Cut, b: Cut|
                a.wf() && b.wf() && !a.below(real_dy(r1.lo)) && !a.above(real_dy(r1.hi))
                    && !b.below(real_dy(r2.lo)) && !b.above(real_dy(r2.hi)) ==> b != Cut::point(
                    0real,
                ) && a.div(b).wf() && !a.div(b).below(real_dy(out_r.lo)) && !a.div(b).above(
                    real_dy(out_r.hi),
                ),
            _ => false,
        },
    ensures
        eval_val_matches(EvalVal::Real(out_r), eval_binary(op, vl, vr)),
{
    let qa = Quantity::read(vl)->Some_0;
    let qb = Quantity::read(vr)->Some_0;
    agreement::lemma_binary(op, vl, vr);
    match op {
        BinaryOp::Add => lemma_eval_binary_real_add_valid(qa, qb),
        BinaryOp::Sub => lemma_eval_binary_real_sub_valid(qa, qb),
        BinaryOp::Mul => lemma_eval_binary_real_mul_valid(qa, qb),
        BinaryOp::Div => {
            lemma_div_bound(qa.x, qb.x, qa.mag);
            lemma_div(qa.x, qb.x);
            let qout = Quantity { x: qa.x.div(qb.x), mag: qa.mag.div(qb.x.abs()) };
            quantity_proofs::lemma_value(qout);
        },
        _ => {},
    }
}

fn eval_interval_binary(
    ref_spec: &OpSpec,
    nodes: &Vec<Expr>,
    w: &WitnessInput,
    coords: &Vec<u64>,
    ev_locals: &mut Vec<EvalVal>,
    e: ValueId,
    binary_op: BinaryOp,
    lhs: ValueId,
    rhs: ValueId,
) -> (res: Option<EvalVal>)
    requires
        well_formed(ref_spec),
        graph_ordered(nodes@),
        before(e, nodes@.len() as int),
        nodes@[e.node as int] == (Expr::Binary { binary_op, lhs, rhs }),
        before(lhs, e.node as int),
        before(rhs, e.node as int),
        w.wf(ref_spec),
    ensures
        final(ev_locals)@ == old(ev_locals)@,
        res is Some ==> forall|locals: Seq<Value>|
            eval_locals_match(old(ev_locals)@, locals) ==> eval_val_matches(
                res->Some_0,
                eval_node(
                    ref_spec,
                    nodes@,
                    &w.to_input_state(ref_spec),
                    coords_seq(coords@),
                    locals,
                    &e,
                ),
            ),
    decreases e.node, 0nat,
{
    let lv = eval_interval_node(ref_spec, nodes, w, coords, ev_locals, lhs)?;
    let rv = eval_interval_node(ref_spec, nodes, w, coords, ev_locals, rhs)?;
    match (binary_op, lv, rv) {
        (BinaryOp::Add, EvalVal::Int(a), EvalVal::Int(b)) => match a.checked_add(b) {
            Some(s) => Some(EvalVal::Int(s)),
            None => None,
        },
        (BinaryOp::Sub, EvalVal::Int(a), EvalVal::Int(b)) => match a.checked_sub(b) {
            Some(s) => Some(EvalVal::Int(s)),
            None => None,
        },
        (BinaryOp::Mul, EvalVal::Int(a), EvalVal::Int(b)) => match a.checked_mul(b) {
            Some(s) => Some(EvalVal::Int(s)),
            None => None,
        },
        (BinaryOp::FloorDiv, EvalVal::Int(a), EvalVal::Int(b)) if a >= 0 && b > 0 => {
            proof {
                lemma_int_floor_div(a as int, b as int);
            }
            Some(EvalVal::Int(a / b))
        },
        (BinaryOp::Add, EvalVal::Real(r1), EvalVal::Real(r2)) => {
            let out_r = interval_add(r1, r2)?;
            proof {
                assert forall|locals: Seq<Value>|
                    eval_locals_match(old(ev_locals)@, locals) implies eval_val_matches(
                    EvalVal::Real(out_r),
                    eval_node(
                        ref_spec,
                        nodes@,
                        &w.to_input_state(ref_spec),
                        coords_seq(coords@),
                        locals,
                        &e,
                    ),
                ) by {
                    let vl = eval_node(
                        ref_spec,
                        nodes@,
                        &w.to_input_state(ref_spec),
                        coords_seq(coords@),
                        locals,
                        &lhs,
                    );
                    let vr = eval_node(
                        ref_spec,
                        nodes@,
                        &w.to_input_state(ref_spec),
                        coords_seq(coords@),
                        locals,
                        &rhs,
                    );
                    lemma_eval_binary_real_sound(BinaryOp::Add, vl, vr, r1, r2, out_r);
                };
            }
            Some(EvalVal::Real(out_r))
        },
        (BinaryOp::Sub, EvalVal::Real(r1), EvalVal::Real(r2)) => {
            let out_r = interval_sub(r1, r2)?;
            proof {
                assert forall|locals: Seq<Value>|
                    eval_locals_match(old(ev_locals)@, locals) implies eval_val_matches(
                    EvalVal::Real(out_r),
                    eval_node(
                        ref_spec,
                        nodes@,
                        &w.to_input_state(ref_spec),
                        coords_seq(coords@),
                        locals,
                        &e,
                    ),
                ) by {
                    let vl = eval_node(
                        ref_spec,
                        nodes@,
                        &w.to_input_state(ref_spec),
                        coords_seq(coords@),
                        locals,
                        &lhs,
                    );
                    let vr = eval_node(
                        ref_spec,
                        nodes@,
                        &w.to_input_state(ref_spec),
                        coords_seq(coords@),
                        locals,
                        &rhs,
                    );
                    lemma_eval_binary_real_sound(BinaryOp::Sub, vl, vr, r1, r2, out_r);
                };
            }
            Some(EvalVal::Real(out_r))
        },
        (BinaryOp::Mul, EvalVal::Real(r1), EvalVal::Real(r2)) => {
            let out_r = interval_mul(r1, r2)?;
            proof {
                assert forall|locals: Seq<Value>|
                    eval_locals_match(old(ev_locals)@, locals) implies eval_val_matches(
                    EvalVal::Real(out_r),
                    eval_node(
                        ref_spec,
                        nodes@,
                        &w.to_input_state(ref_spec),
                        coords_seq(coords@),
                        locals,
                        &e,
                    ),
                ) by {
                    let vl = eval_node(
                        ref_spec,
                        nodes@,
                        &w.to_input_state(ref_spec),
                        coords_seq(coords@),
                        locals,
                        &lhs,
                    );
                    let vr = eval_node(
                        ref_spec,
                        nodes@,
                        &w.to_input_state(ref_spec),
                        coords_seq(coords@),
                        locals,
                        &rhs,
                    );
                    lemma_eval_binary_real_sound(BinaryOp::Mul, vl, vr, r1, r2, out_r);
                };
            }
            Some(EvalVal::Real(out_r))
        },
        (BinaryOp::Div, EvalVal::Real(r1), EvalVal::Real(r2)) => {
            let out_r = interval_div_pos(r1, r2)?;
            proof {
                assert forall|locals: Seq<Value>|
                    eval_locals_match(old(ev_locals)@, locals) implies eval_val_matches(
                    EvalVal::Real(out_r),
                    eval_node(
                        ref_spec,
                        nodes@,
                        &w.to_input_state(ref_spec),
                        coords_seq(coords@),
                        locals,
                        &e,
                    ),
                ) by {
                    let vl = eval_node(
                        ref_spec,
                        nodes@,
                        &w.to_input_state(ref_spec),
                        coords_seq(coords@),
                        locals,
                        &lhs,
                    );
                    let vr = eval_node(
                        ref_spec,
                        nodes@,
                        &w.to_input_state(ref_spec),
                        coords_seq(coords@),
                        locals,
                        &rhs,
                    );
                    lemma_eval_binary_real_sound(BinaryOp::Div, vl, vr, r1, r2, out_r);
                };
            }
            Some(EvalVal::Real(out_r))
        },
        _ => None,
    }
}

proof fn lemma_cut_triangle(a: Cut, b: Cut)
    requires
        a.wf(),
        b.wf(),
    ensures
        a.add(b).abs().le(a.abs().add(b.abs())),
{
    lemma_abs(a);
    lemma_abs(b);
    lemma_add(a, b);
    lemma_add(a.abs(), b.abs());
    lemma_neg(a);
    lemma_neg(b);
    lemma_add(a.neg(), b.neg());
    // `a <= |a|`, `b <= |b|` => `a + b <= |a| + |b|`, and `-a <= |a|`, `-b <= |b|` => `-(a+b) <= |a|+|b|`.
    assert(a.le(a.abs()) && a.neg().le(a.abs())) by {
        cut_proofs::lemma_point(0real);
        if a.nonnegative() {
            lemma_add_zero(a.neg());
            lemma_sub_order(Cut::point(0real), a);
        } else {
            lemma_add_zero(a.neg());
            lemma_sub_order(Cut::point(0real), a);
            cut_proofs::lemma_order(Cut::point(0real), a);
        }
    };
    assert(b.le(b.abs()) && b.neg().le(b.abs())) by {
        cut_proofs::lemma_point(0real);
        if b.nonnegative() {
            lemma_add_zero(b.neg());
            lemma_sub_order(Cut::point(0real), b);
        } else {
            lemma_add_zero(b.neg());
            lemma_sub_order(Cut::point(0real), b);
            cut_proofs::lemma_order(Cut::point(0real), b);
        }
    };
    lemma_add_order(a, a.abs(), b);
    lemma_add_order(b, b.abs(), a.abs());
    lemma_add(b, a.abs());
    lemma_add(b.abs(), a.abs());
    lemma_add_order(a.neg(), a.abs(), b.neg());
    lemma_add_order(b.neg(), b.abs(), a.abs());
    lemma_add(b.neg(), a.abs());
    lemma_neg_add(a, b);
}

proof fn lemma_eval_binary_real_add_valid(qa: Quantity, qb: Quantity)
    requires
        qa.valid(),
        qb.valid(),
    ensures
        ({
            let q = Quantity { x: qa.x.add(qb.x), mag: qa.mag.add(qb.mag) };
            q.valid() && Quantity::read(q.value()) == Some(q)
        }),
{
    lemma_add(qa.x, qb.x);
    lemma_add(qa.mag, qb.mag);
    lemma_cut_triangle(qa.x, qb.x);
    lemma_abs(qa.x);
    lemma_abs(qb.x);
    lemma_add_order(qa.x.abs(), qa.mag, qb.x.abs());
    lemma_add_order(qb.x.abs(), qb.mag, qa.mag);
    lemma_add(qb.x.abs(), qa.mag);
    lemma_add(qb.mag, qa.mag);
    let q = Quantity { x: qa.x.add(qb.x), mag: qa.mag.add(qb.mag) };
    quantity_proofs::lemma_value(q);
}

proof fn lemma_eval_binary_real_sub_valid(qa: Quantity, qb: Quantity)
    requires
        qa.valid(),
        qb.valid(),
    ensures
        ({
            let q = Quantity { x: qa.x.sub(qb.x), mag: qa.mag.add(qb.mag) };
            q.valid() && Quantity::read(q.value()) == Some(q)
        }),
{
    lemma_neg(qb.x);
    lemma_abs(qb.x);
    lemma_eval_binary_real_add_valid(qa, Quantity { x: qb.x.neg(), mag: qb.mag });
}

proof fn lemma_eval_binary_real_mul_valid(qa: Quantity, qb: Quantity)
    requires
        qa.valid(),
        qb.valid(),
    ensures
        ({
            let q = Quantity { x: qa.x.mul(qb.x), mag: qa.mag.mul(qb.mag) };
            q.valid() && Quantity::read(q.value()) == Some(q)
        }),
{
    lemma_mul(qa.x, qb.x);
    lemma_mul(qa.mag, qb.mag);
    lemma_abs(qa.x);
    lemma_abs(qb.x);
    lemma_abs(qa.x.mul(qb.x));
    lemma_mul(qa.x.abs(), qb.x.abs());
    lemma_mul_neg(qa.x, qb.x);
    assert(qa.x.mul(qb.x).abs() == qa.x.abs().mul(qb.x.abs()));
    assert(qb.mag.nonnegative()) by {
        cut_proofs::lemma_point(0real);
        assert(Cut::point(0real).le(qb.x.abs()));
    };
    lemma_mul_order(qa.x.abs(), qa.mag, qb.x.abs());
    lemma_mul_order(qb.x.abs(), qb.mag, qa.mag);
    lemma_mul(qb.x.abs(), qa.mag);
    lemma_mul(qb.mag, qa.mag);
    let q = Quantity { x: qa.x.mul(qb.x), mag: qa.mag.mul(qb.mag) };
    quantity_proofs::lemma_value(q);
}

proof fn lemma_eval_val_matches_valid(ev: EvalVal, v: Value)
    requires
        eval_val_matches(ev, v),
    ensures
        value_valid(v),
{
    match ev {
        EvalVal::Bool(_) | EvalVal::Int(_) => {},
        EvalVal::Real(_) => match v {
            Value::Real(n) => {
                lemma_abs_point(n.x);
                limits_proofs::lemma_point_order(abs(n.x), n.mag);
            },
            Value::Completed(_) => {},
            _ => {},
        },
    }
}

proof fn lemma_push_local_match(orig_ev: Seq<EvalVal>, locals: Seq<Value>, ev: EvalVal, v: Value)
    requires
        eval_locals_match(orig_ev, locals),
        eval_val_matches(ev, v),
    ensures
        eval_locals_match(orig_ev.push(ev), seq![v] + locals),
{
    let ev2 = orig_ev.push(ev);
    let fr = seq![v] + locals;
    assert forall|d: int| 0 <= d < ev2.len() implies eval_val_matches(
        #[trigger] ev2[ev2.len() - 1 - d],
        fr[d],
    ) by {
        if d == 0 {
            assert(ev2[ev2.len() - 1] == ev);
            assert(fr[0] == v);
        } else {
            assert(ev2[ev2.len() - 1 - d] == orig_ev[orig_ev.len() - 1 - (d - 1)]);
            assert(fr[d] == locals[d - 1]);
        }
    };
}

fn sum_interval_terms(
    ref_spec: &OpSpec,
    nodes: &Vec<Expr>,
    w: &WitnessInput,
    coords: &Vec<u64>,
    orig_ev: Ghost<Seq<EvalVal>>,
    body: ValueId,
    l: i128,
    h: i128,
    terms: &Vec<CoreValueRange>,
) -> (res: Option<CoreValueRange>)
    requires
        well_formed(ref_spec),
        graph_ordered(nodes@),
        before(body, nodes@.len() as int),
        w.wf(ref_spec),
        l < h,
        terms@.len() == (h - l) as int,
        0 < terms@.len() <= 4096,
        forall|k: int|
            0 <= k < terms@.len() ==> forall|locals: Seq<Value>|
                eval_locals_match(orig_ev@, locals) ==> eval_val_matches(
                    EvalVal::Real(#[trigger] terms@[k]),
                    eval_node(
                        ref_spec,
                        nodes@,
                        &w.to_input_state(ref_spec),
                        coords_seq(coords@),
                        seq![Value::Int(l as int + k)] + locals,
                        &body,
                    ),
                ),
    ensures
        res is Some ==> forall|locals: Seq<Value>|
            eval_locals_match(orig_ev@, locals) ==> {
                let first = eval_node(
                    ref_spec,
                    nodes@,
                    &w.to_input_state(ref_spec),
                    coords_seq(coords@),
                    seq![Value::Int(l as int)] + locals,
                    &body,
                );
                value_valid(first) && eval_val_matches(
                    EvalVal::Real(res->Some_0),
                    eval_steps(
                        ref_spec,
                        nodes@,
                        &w.to_input_state(ref_spec),
                        coords_seq(coords@),
                        locals,
                        Some(ReduceKind::Sum),
                        body,
                        l as int + 1,
                        h as int,
                        first,
                    ),
                )
            },
{
    let mut sum_r = terms[0];
    proof {
        assert forall|locals: Seq<Value>| eval_locals_match(orig_ev@, locals) implies {
            let first = eval_node(
                ref_spec,
                nodes@,
                &w.to_input_state(ref_spec),
                coords_seq(coords@),
                seq![Value::Int(l as int)] + locals,
                &body,
            );
            value_valid(first) && eval_val_matches(
                EvalVal::Real(sum_r),
                eval_steps(
                    ref_spec,
                    nodes@,
                    &w.to_input_state(ref_spec),
                    coords_seq(coords@),
                    locals,
                    Some(ReduceKind::Sum),
                    body,
                    l as int + 1,
                    l as int + 1,
                    first,
                ),
            )
        } by {
            let first = eval_node(
                ref_spec,
                nodes@,
                &w.to_input_state(ref_spec),
                coords_seq(coords@),
                seq![Value::Int(l as int)] + locals,
                &body,
            );
            assert(eval_val_matches(EvalVal::Real(terms@[0]), first));
            lemma_eval_val_matches_valid(EvalVal::Real(terms@[0]), first);
        };
    }
    let mut idx: usize = 1;
    while idx < terms.len()
        invariant
            1 <= idx <= terms.len(),
            terms@.len() == (h - l) as int,
            0 < terms@.len() <= 4096,
            forall|k: int|
                0 <= k < terms@.len() ==> forall|locals: Seq<Value>|
                    eval_locals_match(orig_ev@, locals) ==> eval_val_matches(
                        EvalVal::Real(#[trigger] terms@[k]),
                        eval_node(
                            ref_spec,
                            nodes@,
                            &w.to_input_state(ref_spec),
                            coords_seq(coords@),
                            seq![Value::Int(l as int + k)] + locals,
                            &body,
                        ),
                    ),
            forall|locals: Seq<Value>|
                eval_locals_match(orig_ev@, locals) ==> {
                    let first = eval_node(
                        ref_spec,
                        nodes@,
                        &w.to_input_state(ref_spec),
                        coords_seq(coords@),
                        seq![Value::Int(l as int)] + locals,
                        &body,
                    );
                    value_valid(first) && eval_val_matches(
                        EvalVal::Real(sum_r),
                        eval_steps(
                            ref_spec,
                            nodes@,
                            &w.to_input_state(ref_spec),
                            coords_seq(coords@),
                            locals,
                            Some(ReduceKind::Sum),
                            body,
                            l as int + 1,
                            l as int + idx as int,
                            first,
                        ),
                    )
                },
        decreases terms.len() - idx,
    {
        let next_r = interval_add(sum_r, terms[idx])?;
        proof {
            assert forall|locals: Seq<Value>| eval_locals_match(orig_ev@, locals) implies {
                let first = eval_node(
                    ref_spec,
                    nodes@,
                    &w.to_input_state(ref_spec),
                    coords_seq(coords@),
                    seq![Value::Int(l as int)] + locals,
                    &body,
                );
                value_valid(first) && eval_val_matches(
                    EvalVal::Real(next_r),
                    eval_steps(
                        ref_spec,
                        nodes@,
                        &w.to_input_state(ref_spec),
                        coords_seq(coords@),
                        locals,
                        Some(ReduceKind::Sum),
                        body,
                        l as int + 1,
                        l as int + (idx + 1) as int,
                        first,
                    ),
                )
            } by {
                let inp = w.to_input_state(ref_spec);
                let first = eval_node(
                    ref_spec,
                    nodes@,
                    &inp,
                    coords_seq(coords@),
                    seq![Value::Int(l as int)] + locals,
                    &body,
                );
                lemma_eval_steps_snoc(
                    ref_spec,
                    nodes@,
                    &inp,
                    coords_seq(coords@),
                    locals,
                    ReduceKind::Sum,
                    body,
                    l as int + 1,
                    l as int + idx as int,
                    first,
                );
                let prev_v = eval_steps(
                    ref_spec,
                    nodes@,
                    &inp,
                    coords_seq(coords@),
                    locals,
                    Some(ReduceKind::Sum),
                    body,
                    l as int + 1,
                    l as int + idx as int,
                    first,
                );
                let term_v = eval_node(
                    ref_spec,
                    nodes@,
                    &inp,
                    coords_seq(coords@),
                    seq![Value::Int(l as int + idx as int)] + locals,
                    &body,
                );
                assert(eval_val_matches(EvalVal::Real(terms@[idx as int]), term_v));
                lemma_eval_val_matches_valid(EvalVal::Real(sum_r), prev_v);
                lemma_eval_val_matches_valid(EvalVal::Real(terms@[idx as int]), term_v);
                lemma_eval_binary_real_sound(
                    BinaryOp::Add,
                    prev_v,
                    term_v,
                    sum_r,
                    terms@[idx as int],
                    next_r,
                );
                lemma_eval_val_matches_valid(
                    EvalVal::Real(next_r),
                    eval_binary(BinaryOp::Add, prev_v, term_v),
                );
            };
        }
        sum_r = next_r;
        idx += 1;
    }
    Some(sum_r)
}

fn eval_interval_reduce(
    ref_spec: &OpSpec,
    nodes: &Vec<Expr>,
    w: &WitnessInput,
    coords: &Vec<u64>,
    ev_locals: &mut Vec<EvalVal>,
    e: ValueId,
    kind: ReduceKind,
    lo: ValueId,
    hi: ValueId,
    body: ValueId,
) -> (res: Option<EvalVal>)
    requires
        well_formed(ref_spec),
        graph_ordered(nodes@),
        before(e, nodes@.len() as int),
        nodes@[e.node as int] == (Expr::Reduce { kind, lo, hi, body }),
        before(lo, e.node as int),
        before(hi, e.node as int),
        before(body, e.node as int),
        w.wf(ref_spec),
    ensures
        final(ev_locals)@ == old(ev_locals)@,
        res is Some ==> forall|locals: Seq<Value>|
            eval_locals_match(old(ev_locals)@, locals) ==> eval_val_matches(
                res->Some_0,
                eval_node(
                    ref_spec,
                    nodes@,
                    &w.to_input_state(ref_spec),
                    coords_seq(coords@),
                    locals,
                    &e,
                ),
            ),
    decreases e.node, 0nat,
{
    hide(WitnessInput::wf);
    hide(WitnessInput::to_input_state);
    hide(well_formed);
    hide(eval_node);
    hide(eval_steps);
    if !matches!(kind, ReduceKind::Sum) {
        return None;
    }
    let Some(EvalVal::Int(l)) = eval_interval_node(ref_spec, nodes, w, coords, ev_locals, lo) else {
        return None;
    };
    let Some(EvalVal::Int(h)) = eval_interval_node(ref_spec, nodes, w, coords, ev_locals, hi) else {
        return None;
    };
    if l >= h {
        return None;
    }
    let Some(span) = h.checked_sub(l) else {
        return None;
    };
    if span <= 0 || span > 4096 {
        return None;
    }
    let ghost orig_ev = ev_locals@;
    ev_locals.push(EvalVal::Int(l));
    let first_opt = eval_interval_node(ref_spec, nodes, w, coords, ev_locals, body);
    let _ = ev_locals.pop();
    assert(ev_locals@ =~= orig_ev);
    let Some(EvalVal::Real(acc)) = first_opt else {
        return None;
    };
    let mut cur: i128 = l + 1;
    let count: usize = span as usize;
    let mut terms: Vec<CoreValueRange> = Vec::with_capacity(count);
    terms.push(acc);
    proof {
        assert forall|locals: Seq<Value>|
            eval_locals_match(orig_ev, locals) implies eval_val_matches(
            EvalVal::Real(terms@[0]),
            eval_node(
                ref_spec,
                nodes@,
                &w.to_input_state(ref_spec),
                coords_seq(coords@),
                seq![Value::Int(l as int)] + locals,
                &body,
            ),
        ) by {
            lemma_push_local_match(orig_ev, locals, EvalVal::Int(l), Value::Int(l as int));
        };
    }
    while cur < h
        invariant
            well_formed(ref_spec),
            graph_ordered(nodes@),
            before(body, e.node as int),
            before(e, nodes@.len() as int),
            w.wf(ref_spec),
            ev_locals@ == orig_ev,
            orig_ev == old(ev_locals)@,
            l < cur <= h,
            h - l == span,
            0 < span <= 4096,
            terms.len() == (cur - l) as usize,
            forall|k: int|
                0 <= k < terms@.len() ==> forall|locals: Seq<Value>|
                    eval_locals_match(orig_ev, locals) ==> eval_val_matches(
                        EvalVal::Real(#[trigger] terms@[k]),
                        eval_node(
                            ref_spec,
                            nodes@,
                            &w.to_input_state(ref_spec),
                            coords_seq(coords@),
                            seq![Value::Int(l as int + k)] + locals,
                            &body,
                        ),
                    ),
        decreases h - cur,
    {
        ev_locals.push(EvalVal::Int(cur));
        let t_opt = eval_interval_node(ref_spec, nodes, w, coords, ev_locals, body);
        let _ = ev_locals.pop();
        assert(ev_locals@ =~= orig_ev);
        let Some(EvalVal::Real(tr)) = t_opt else {
            return None;
        };
        proof {
            assert forall|locals: Seq<Value>|
                eval_locals_match(orig_ev, locals) implies eval_val_matches(
                EvalVal::Real(tr),
                eval_node(
                    ref_spec,
                    nodes@,
                    &w.to_input_state(ref_spec),
                    coords_seq(coords@),
                    seq![Value::Int(cur as int)] + locals,
                    &body,
                ),
            ) by {
                lemma_push_local_match(orig_ev, locals, EvalVal::Int(cur), Value::Int(cur as int));
            };
        }
        terms.push(tr);
        cur += 1;
    }
    let sum_r = sum_interval_terms(ref_spec, nodes, w, coords, Ghost(orig_ev), body, l, h, &terms)?;
    proof {
        assert forall|locals: Seq<Value>|
            eval_locals_match(orig_ev, locals) implies eval_val_matches(
            EvalVal::Real(sum_r),
            eval_node(
                ref_spec,
                nodes@,
                &w.to_input_state(ref_spec),
                coords_seq(coords@),
                locals,
                &e,
            ),
        ) by {
            reveal(eval_node);
            reveal(eval_steps);
            let inp = w.to_input_state(ref_spec);
            let p = coords_seq(coords@);
            assert(eval_node(ref_spec, nodes@, &inp, p, locals, &lo) == Value::Int(l as int));
            assert(eval_node(ref_spec, nodes@, &inp, p, locals, &hi) == Value::Int(h as int));
            let first = eval_node(
                ref_spec,
                nodes@,
                &inp,
                p,
                seq![Value::Int(l as int)] + locals,
                &body,
            );
            assert(value_valid(first));
            assert(eval_val_matches(
                EvalVal::Real(sum_r),
                eval_steps(
                    ref_spec,
                    nodes@,
                    &inp,
                    p,
                    locals,
                    Some(ReduceKind::Sum),
                    body,
                    l as int + 1,
                    h as int,
                    first,
                ),
            ));
            if l as int + 1 >= h as int {
                assert(eval_steps(
                    ref_spec,
                    nodes@,
                    &inp,
                    p,
                    locals,
                    Some(ReduceKind::Sum),
                    body,
                    l as int + 1,
                    h as int,
                    first,
                ) == first);
            }
        };
    }
    Some(EvalVal::Real(sum_r))
}

proof fn lemma_eval_steps_snoc(
    s: &OpSpec,
    nodes: Seq<Expr>,
    inp: &InputState,
    coords: Seq<int>,
    locals: Seq<Value>,
    kind: ReduceKind,
    step: ValueId,
    i: int,
    hi: int,
    acc: Value,
)
    requires
        i <= hi,
    ensures
        ({
            let prev = eval_steps(s, nodes, inp, coords, locals, Some(kind), step, i, hi, acc);
            let term = eval_node(s, nodes, inp, coords, seq![Value::Int(hi)] + locals, &step);
            let full = eval_steps(s, nodes, inp, coords, locals, Some(kind), step, i, hi + 1, acc);
            value_valid(prev) && value_valid(term) && value_valid(combine_reduce(kind, prev, term))
                ==> full == combine_reduce(kind, prev, term)
        }),
    decreases
            if hi > i {
                hi - i
            } else {
                0int
            },
{
    if i < hi {
        let frame = seq![Value::Int(i)] + locals;
        let t = eval_node(s, nodes, inp, coords, frame, &step);
        if value_valid(t) {
            let next = combine_reduce(kind, acc, t);
            if value_valid(next) {
                lemma_eval_steps_snoc(s, nodes, inp, coords, locals, kind, step, i + 1, hi, next);
            } else {
                assert(eval_steps(s, nodes, inp, coords, locals, Some(kind), step, i, hi, acc)
                    == Value::Invalid);
            }
        } else {
            assert(eval_steps(s, nodes, inp, coords, locals, Some(kind), step, i, hi, acc)
                == Value::Invalid);
        }
    } else {
        assert(i == hi);
        let prev = eval_steps(s, nodes, inp, coords, locals, Some(kind), step, hi, hi, acc);
        assert(prev == acc);
        let term = eval_node(s, nodes, inp, coords, seq![Value::Int(hi)] + locals, &step);
        if value_valid(prev) && value_valid(term) && value_valid(combine_reduce(kind, prev, term)) {
            let next = combine_reduce(kind, acc, term);
            assert(eval_steps(s, nodes, inp, coords, locals, Some(kind), step, hi + 1, hi + 1, next)
                == next);
        }
    }
}

pub(crate) fn eval_interval_node(
    ref_spec: &OpSpec,
    nodes: &Vec<Expr>,
    w: &WitnessInput,
    coords: &Vec<u64>,
    ev_locals: &mut Vec<EvalVal>,
    e: ValueId,
) -> (res: Option<EvalVal>)
    requires
        well_formed(ref_spec),
        graph_ordered(nodes@),
        before(e, nodes@.len() as int),
        w.wf(ref_spec),
    ensures
        final(ev_locals)@ == old(ev_locals)@,
        res is Some ==> forall|locals: Seq<Value>|
            eval_locals_match(old(ev_locals)@, locals) ==> eval_val_matches(
                res->Some_0,
                eval_node(
                    ref_spec,
                    nodes@,
                    &w.to_input_state(ref_spec),
                    coords_seq(coords@),
                    locals,
                    &e,
                ),
            ),
    decreases e.node, 1nat,
{
    let op = nodes[e.node as usize];
    assert(operands_before(op, e.node as int));
    match op {
        Expr::BoolLit { .. }
        | Expr::IntLit { .. }
        | Expr::RealLit { .. }
        | Expr::Dim { .. }
        | Expr::Scalar { .. }
        | Expr::Coord { .. }
        | Expr::Local { .. }
        | Expr::Length { .. } => eval_interval_leaf(ref_spec, nodes, w, coords, ev_locals, e, op),
        Expr::Read { buf, index } => eval_interval_read(
            ref_spec,
            nodes,
            w,
            coords,
            ev_locals,
            e,
            buf,
            index,
        ),
        Expr::Unary { unary_op, arg } => eval_interval_unary(
            ref_spec,
            nodes,
            w,
            coords,
            ev_locals,
            e,
            unary_op,
            arg,
        ),
        Expr::Binary { binary_op, lhs, rhs } => eval_interval_binary(
            ref_spec,
            nodes,
            w,
            coords,
            ev_locals,
            e,
            binary_op,
            lhs,
            rhs,
        ),
        Expr::Reduce { kind, lo, hi, body } => eval_interval_reduce(
            ref_spec,
            nodes,
            w,
            coords,
            ev_locals,
            e,
            kind,
            lo,
            hi,
            body,
        ),
        Expr::Let { value, body } => {
            let vv = eval_interval_node(ref_spec, nodes, w, coords, ev_locals, value)?;
            let ghost orig_ev = ev_locals@;
            ev_locals.push(vv);
            let bv = eval_interval_node(ref_spec, nodes, w, coords, ev_locals, body);
            let _ = ev_locals.pop();
            assert(ev_locals@ =~= orig_ev);
            if let Some(res_v) = bv {
                proof {
                    assert forall|locals: Seq<Value>|
                        eval_locals_match(orig_ev, locals) implies eval_val_matches(
                        res_v,
                        eval_node(
                            ref_spec,
                            nodes@,
                            &w.to_input_state(ref_spec),
                            coords_seq(coords@),
                            locals,
                            &e,
                        ),
                    ) by {
                        let v_eval = eval_node(
                            ref_spec,
                            nodes@,
                            &w.to_input_state(ref_spec),
                            coords_seq(coords@),
                            locals,
                            &value,
                        );
                        lemma_eval_val_matches_valid(vv, v_eval);
                        lemma_push_local_match(orig_ev, locals, vv, v_eval);
                    };
                }
                Some(res_v)
            } else {
                None
            }
        },
        _ => None,
    }
}

} // verus!
