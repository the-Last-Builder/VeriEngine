//! Coordinate algebra lemmas, positive extent checks, and extent expression emission.
use super::super::lemmas::*;
use super::super::types::*;
use super::super::well_formed::*;
use super::types::*;
use crate::model_proofs::number as number_proofs;
use crate::numerics::*;
use verimath_model::analysis::Cut;
use verimath_model::graph::*;
use verimath_model::number::*;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::value::quantity::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use vstd::arithmetic::div_mod::*;
use vstd::arithmetic::mul::*;
use vstd::prelude::*;

verus! {

pub(crate) proof fn lemma_coord_rank1(sh: Shape, i: int)
    requires
        sh.len() == 1,
        sh[0] > 0,
        0 <= i < sh[0],
    ensures
        positive(sh),
        size(sh) == sh[0] as nat,
        0 <= i < size(sh) as int,
        coord(sh, i) =~= seq![i],
        inside(sh, coord(sh, i)),
{
    assert(sh.skip(1).len() == 0);
    assert(size(sh.skip(1)) == 1nat);
    assert(size(sh) == (sh[0] as nat) * 1nat);
    assert((sh[0] as nat) * 1nat == sh[0] as nat);
    lemma_small_mod(i as nat, sh[0] as nat);
    assert((i / 1) % sh[0] == i);
}

pub(crate) proof fn lemma_coord_rank2(sh: Shape, i0: int, i1: int)
    requires
        sh.len() == 2,
        sh[0] > 0,
        sh[1] > 0,
        0 <= i0 < sh[0],
        0 <= i1 < sh[1],
    ensures
        positive(sh),
        size(sh) == (sh[0] as nat) * (sh[1] as nat),
        0 <= i0 * sh[1] + i1 < size(sh) as int,
        coord(sh, i0 * sh[1] + i1) =~= seq![i0, i1],
        inside(sh, coord(sh, i0 * sh[1] + i1)),
{
    let d0 = sh[0];
    let d1 = sh[1];
    assert(sh.skip(1) =~= seq![d1]);
    assert(sh.skip(2).len() == 0);
    assert(size(sh.skip(2)) == 1nat);
    assert(sh.skip(1).skip(1).len() == 0);
    assert(size(sh.skip(1).skip(1)) == 1nat);
    assert(size(sh.skip(1)) == (d1 as nat) * 1nat);
    assert(size(sh.skip(1)) == d1 as nat);
    assert(size(sh) == (d0 as nat) * (d1 as nat));
    let idx = i0 * d1 + i1;
    assert(0 <= idx && idx < d0 * d1) by (nonlinear_arith)
        requires
            0 <= i0 < d0,
            0 <= i1 < d1,
            idx == i0 * d1 + i1,
    ;
    lemma_fundamental_div_mod_converse(idx, d1, i0, i1);
    assert(idx / d1 == i0);
    assert(idx % d1 == i1);
    lemma_small_mod(i0 as nat, d0 as nat);
    assert((idx / (size(sh.skip(1)) as int)) % d0 == i0);
    assert((idx / (size(sh.skip(2)) as int)) % d1 == i1);
}

pub(super) proof fn lemma_mod_trans(x: int, m: int, dv: int)
    requires
        m > 0,
        dv > 0,
        x % m == 0,
        m % dv == 0,
    ensures
        x % dv == 0,
{
    lemma_fundamental_div_mod(x, m);
    lemma_fundamental_div_mod(m, dv);
    let q = (x / m) * (m / dv);
    assert(x == q * dv) by (nonlinear_arith)
        requires
            x == m * (x / m) + 0,
            m == dv * (m / dv) + 0,
            q == (x / m) * (m / dv),
    ;
    lemma_mod_multiples_basic(q, dv);
}

pub(crate) fn check_extent_positive(dims: &Vec<DimBound>, e: &Extent) -> (ok: bool)
    requires
        dims@.len() <= u32::MAX,
        forall|i: int| 0 <= i < dims@.len() ==> dim_bound_well_formed(#[trigger] dims@[i]),
    ensures
        ok ==> forall|dim_env: spec_fn(u32) -> int|
            (forall|d: u32|
                (d as int) < dims@.len() ==> dims@[d as int].min as int <= #[trigger] dim_env(d)
                    <= dims@[d as int].max as int && dim_env(d) % (
                dims@[d as int].multiple_of as int) == 0) ==> extent(*e, dim_env) > 0,
    decreases e,
{
    match e {
        Extent::Const { val } => *val > 0,
        Extent::Dim { dim_id } => {
            let d = *dim_id as usize;
            if d < dims.len() && dims[d].min > 0 {
                proof {
                    assert forall|dim_env: spec_fn(u32) -> int|
                        (forall|k: u32|
                            (k as int) < dims@.len() ==> dims@[k as int].min as int
                                <= #[trigger] dim_env(k) <= dims@[k as int].max as int && dim_env(k)
                                % (dims@[k as int].multiple_of as int) == 0) implies extent(
                        *e,
                        dim_env,
                    ) > 0 by {
                        assert(dim_env(*dim_id) >= dims@[d as int].min as int);
                    };
                }
                true
            } else {
                false
            }
        },
        Extent::Div { dim_id, divisor } => {
            let d = *dim_id as usize;
            if d >= dims.len() || *divisor == 0 {
                return false;
            }
            let b = dims[d];
            let div_ok = (b.min == b.max && b.min % *divisor == 0) || b.multiple_of % *divisor == 0;
            if !div_ok || b.min < *divisor {
                return false;
            }
            proof {
                assert forall|dim_env: spec_fn(u32) -> int|
                    (forall|k: u32|
                        (k as int) < dims@.len() ==> dims@[k as int].min as int
                            <= #[trigger] dim_env(k) <= dims@[k as int].max as int && dim_env(k) % (
                        dims@[k as int].multiple_of as int) == 0) implies extent(*e, dim_env)
                    > 0 by {
                    let x = dim_env(*dim_id);
                    let dv = *divisor as int;
                    if b.multiple_of % *divisor == 0 {
                        lemma_mod_trans(x, b.multiple_of as int, dv);
                    } else {
                        assert(x == b.min as int);
                        assert(x % dv == 0);
                    }
                    lemma_div_is_ordered(dv, x, dv);
                    lemma_div_by_self(dv);
                };
            }
            true
        },
        Extent::Cdiv { dim_id, divisor } => {
            let d = *dim_id as usize;
            if d >= dims.len() || *divisor == 0 || dims[d].min == 0 {
                return false;
            }
            proof {
                assert forall|dim_env: spec_fn(u32) -> int|
                    (forall|k: u32|
                        (k as int) < dims@.len() ==> dims@[k as int].min as int
                            <= #[trigger] dim_env(k) <= dims@[k as int].max as int && dim_env(k) % (
                        dims@[k as int].multiple_of as int) == 0) implies extent(*e, dim_env)
                    > 0 by {
                    let x = dim_env(*dim_id);
                    let dv = *divisor as int;
                    lemma_div_is_ordered(dv, x + dv - 1, dv);
                    lemma_div_by_self(dv);
                };
            }
            true
        },
        Extent::CeilDiv(inner, divisor) => {
            if *divisor == 0 || !check_extent_positive(dims, inner) {
                return false;
            }
            proof {
                assert forall|dim_env: spec_fn(u32) -> int|
                    (forall|k: u32|
                        (k as int) < dims@.len() ==> dims@[k as int].min as int
                            <= #[trigger] dim_env(k) <= dims@[k as int].max as int && dim_env(k) % (
                        dims@[k as int].multiple_of as int) == 0) implies extent(*e, dim_env)
                    > 0 by {
                    let n = extent(**inner, dim_env);
                    let dv = *divisor as int;
                    lemma_div_is_ordered(dv, n + dv - 1, dv);
                    lemma_div_by_self(dv);
                };
            }
            true
        },
        Extent::Add(a, b) => {
            if !check_extent_positive(dims, a) || !check_extent_positive(dims, b) {
                return false;
            }
            proof {
                assert forall|dim_env: spec_fn(u32) -> int|
                    (forall|k: u32|
                        (k as int) < dims@.len() ==> dims@[k as int].min as int
                            <= #[trigger] dim_env(k) <= dims@[k as int].max as int && dim_env(k) % (
                        dims@[k as int].multiple_of as int) == 0) implies extent(*e, dim_env)
                    > 0 by {
                    assert(extent(**a, dim_env) > 0 && extent(**b, dim_env) > 0);
                };
            }
            true
        },
        Extent::Mul(a, b) => {
            if !check_extent_positive(dims, a) || !check_extent_positive(dims, b) {
                return false;
            }
            proof {
                assert forall|dim_env: spec_fn(u32) -> int|
                    (forall|k: u32|
                        (k as int) < dims@.len() ==> dims@[k as int].min as int
                            <= #[trigger] dim_env(k) <= dims@[k as int].max as int && dim_env(k) % (
                        dims@[k as int].multiple_of as int) == 0) implies extent(*e, dim_env)
                    > 0 by {
                    lemma_mul_strictly_positive(extent(**a, dim_env), extent(**b, dim_env));
                };
            }
            true
        },
    }
}

pub(crate) fn check_shape_positive_dims(dims: &Vec<DimBound>, sh: &Vec<Extent>) -> (ok: bool)
    requires
        dims@.len() <= u32::MAX,
        forall|i: int| 0 <= i < dims@.len() ==> dim_bound_well_formed(#[trigger] dims@[i]),
    ensures
        ok ==> forall|dim_env: spec_fn(u32) -> int|
            (forall|d: u32|
                (d as int) < dims@.len() ==> dims@[d as int].min as int <= #[trigger] dim_env(d)
                    <= dims@[d as int].max as int && dim_env(d) % (
                dims@[d as int].multiple_of as int) == 0) ==> positive(
                #[trigger] shape(sh@, dim_env),
            ),
{
    let mut i = 0;
    while i < sh.len()
        invariant
            dims@.len() <= u32::MAX,
            forall|j: int| 0 <= j < dims@.len() ==> dim_bound_well_formed(#[trigger] dims@[j]),
            i <= sh.len(),
            forall|k: int, dim_env: spec_fn(u32) -> int|
                0 <= k < i && (forall|d: u32|
                    (d as int) < dims@.len() ==> dims@[d as int].min as int <= #[trigger] dim_env(d)
                        <= dims@[d as int].max as int && dim_env(d) % (
                    dims@[d as int].multiple_of as int) == 0) ==> #[trigger] extent(sh@[k], dim_env)
                    > 0,
        decreases sh.len() - i,
    {
        if !check_extent_positive(dims, &sh[i]) {
            return false;
        }
        i += 1;
    }
    true
}

pub(crate) fn check_shape_positive(ref_spec: &OpSpec, sh: &Vec<Extent>) -> (ok: bool)
    requires
        well_formed(ref_spec),
    ensures
        ok ==> forall|inp: InputState|
            input_valid(ref_spec, &inp) ==> positive(#[trigger] shape(sh@, inp.dims)),
{
    if ref_spec.domain.dims.len() > u32::MAX as usize {
        return false;
    }
    let mut i = 0;
    while i < sh.len()
        invariant
            well_formed(ref_spec),
            ref_spec.domain.dims@.len() <= u32::MAX,
            i <= sh.len(),
            forall|k: int, inp: InputState|
                0 <= k < i && input_valid(ref_spec, &inp) ==> #[trigger] extent(sh@[k], inp.dims)
                    > 0,
        decreases sh.len() - i,
    {
        if !check_extent_positive(&ref_spec.domain.dims, &sh[i]) {
            return false;
        }
        proof {
            assert forall|inp: InputState| input_valid(ref_spec, &inp) implies extent(
                sh@[i as int],
                inp.dims,
            ) > 0 by {
                assert forall|d: u32|
                    (d as int)
                        < ref_spec.domain.dims@.len() implies ref_spec.domain.dims@[d as int].min as int
                    <= #[trigger] (inp.dims)(d) <= ref_spec.domain.dims@[d as int].max as int && (
                inp.dims)(d) % (ref_spec.domain.dims@[d as int].multiple_of as int) == 0 by {
                    assert(dim_assignment_ok(ref_spec, &inp, d as int));
                };
            };
        }
        i += 1;
    }
    true
}

pub(crate) fn push_node(nodes: &mut Vec<Expr>, op: Expr) -> (res: Result<
    ValueId,
    UnsupportedReason,
>)
    requires
        graph_ordered(old(nodes)@),
        operands_before(op, old(nodes)@.len() as int),
    ensures
        res is Err ==> final(nodes)@ == old(nodes)@,
        res is Ok ==> {
            let v = res->Ok_0;
            &&& graph_ordered(final(nodes)@)
            &&& final(nodes)@.len() == old(nodes)@.len() + 1
            &&& v == (ValueId { node: old(nodes)@.len() as u32, output: 0 })
            &&& before(v, final(nodes)@.len() as int)
            &&& final(nodes)@[old(nodes)@.len() as int] == op
            &&& forall|i: int| 0 <= i < old(nodes)@.len() ==> final(nodes)@[i] == old(nodes)@[i]
        },
{
    if nodes.len() as u64 >= u32::MAX as u64 {
        return Err(UnsupportedReason::ArithmeticOverflow);
    }
    let id = ValueId { node: nodes.len() as u32, output: 0 };
    nodes.push(op);
    Ok(id)
}

proof fn lemma_extent_nonneg(ref_spec: &OpSpec, inp: &InputState, e: Extent)
    requires
        well_formed(ref_spec),
        input_valid(ref_spec, inp),
        extent_well_formed(ref_spec.domain.dims@, e),
    ensures
        extent(e, inp.dims) >= 0,
    decreases e,
{
    match e {
        Extent::Const { .. } => {},
        Extent::Dim { dim_id } => {
            assert(dim_assignment_ok(ref_spec, inp, dim_id as int));
        },
        Extent::Div { dim_id, divisor } => {
            assert(dim_assignment_ok(ref_spec, inp, dim_id as int));
            let b = ref_spec.domain.dims@[dim_id as int];
            let x = (inp.dims)(dim_id);
            let dv = divisor as int;
            if b.multiple_of % divisor == 0 {
                lemma_mod_trans(x, b.multiple_of as int, dv);
            } else {
                assert(b.min == b.max && x == b.min as int);
            }
            assert(x % dv == 0);
            lemma_div_is_ordered(0, x, dv);
            assert(0int / dv == 0int) by (nonlinear_arith)
                requires
                    dv > 0,
            ;
        },
        Extent::Cdiv { dim_id, divisor } => {
            assert(dim_assignment_ok(ref_spec, inp, dim_id as int));
            let dv = divisor as int;
            lemma_div_is_ordered(0, (inp.dims)(dim_id) + dv - 1, dv);
            assert(0int / dv == 0int) by (nonlinear_arith)
                requires
                    dv > 0,
            ;
        },
        Extent::CeilDiv(a, divisor) => {
            lemma_extent_nonneg(ref_spec, inp, *a);
            let dv = divisor as int;
            lemma_div_is_ordered(0, extent(*a, inp.dims) + dv - 1, dv);
            assert(0int / dv == 0int) by (nonlinear_arith)
                requires
                    dv > 0,
            ;
        },
        Extent::Add(a, b) => {
            lemma_extent_nonneg(ref_spec, inp, *a);
            lemma_extent_nonneg(ref_spec, inp, *b);
        },
        Extent::Mul(a, b) => {
            lemma_extent_nonneg(ref_spec, inp, *a);
            lemma_extent_nonneg(ref_spec, inp, *b);
            assert(extent(*a, inp.dims) * extent(*b, inp.dims) >= 0) by (nonlinear_arith)
                requires
                    extent(*a, inp.dims) >= 0,
                    extent(*b, inp.dims) >= 0,
            ;
        },
    }
}

fn emit_extent_floor_div(
    _ref_spec: &OpSpec,
    nodes: &mut Vec<Expr>,
    num: ValueId,
    divisor: u64,
    num_spec: Ghost<spec_fn(InputState) -> int>,
) -> (res: Result<ValueId, UnsupportedReason>)
    requires
        well_formed(_ref_spec),
        graph_ordered(old(nodes)@),
        before(num, old(nodes)@.len() as int),
        divisor > 0,
        forall|inp: InputState, coords: Seq<int>, locals: Seq<Value>|
            input_valid(_ref_spec, &inp) ==> eval_node(
                _ref_spec,
                old(nodes)@,
                &inp,
                coords,
                locals,
                &num,
            ) == Value::Int(num_spec@(inp)),
    ensures
        res is Ok ==> {
            &&& graph_ordered(final(nodes)@)
            &&& final(nodes)@.len() >= old(nodes)@.len()
            &&& forall|i: int| 0 <= i < old(nodes)@.len() ==> final(nodes)@[i] == old(nodes)@[i]
            &&& before(res->Ok_0, final(nodes)@.len() as int)
            &&& forall|inp: InputState, coords: Seq<int>, locals: Seq<Value>|
                input_valid(_ref_spec, &inp) ==> eval_node(
                    _ref_spec,
                    final(nodes)@,
                    &inp,
                    coords,
                    locals,
                    &res->Ok_0,
                ) == Value::Int(num_spec@(inp) / (divisor as int))
        },
{
    if divisor > i64::MAX as u64 {
        return Err(UnsupportedReason::ArithmeticOverflow);
    }
    let ghost n0 = nodes@;
    let vdiv = push_node(nodes, Expr::IntLit { int_val: divisor as i64 })?;
    let ghost n1 = nodes@;
    let out = push_node(
        nodes,
        Expr::Binary { binary_op: BinaryOp::FloorDiv, lhs: num, rhs: vdiv },
    )?;
    proof {
        assert forall|inp: InputState, coords: Seq<int>, locals: Seq<Value>|
            input_valid(_ref_spec, &inp) implies eval_node(
            _ref_spec,
            nodes@,
            &inp,
            coords,
            locals,
            &out,
        ) == Value::Int(num_spec@(inp) / (divisor as int)) by {
            lemma_eval_node_prefix(_ref_spec, n0, nodes@, &inp, coords, locals, num);
            lemma_eval_node_prefix(_ref_spec, n1, nodes@, &inp, coords, locals, vdiv);
            lemma_int_floor_div(num_spec@(inp), divisor as int);
        };
    }
    Ok(out)
}

fn emit_extent_ceil_div_from(
    _ref_spec: &OpSpec,
    nodes: &mut Vec<Expr>,
    inner: ValueId,
    divisor: u64,
    inner_spec: Ghost<spec_fn(InputState) -> int>,
) -> (res: Result<ValueId, UnsupportedReason>)
    requires
        well_formed(_ref_spec),
        graph_ordered(old(nodes)@),
        before(inner, old(nodes)@.len() as int),
        divisor > 0,
        forall|inp: InputState, coords: Seq<int>, locals: Seq<Value>|
            input_valid(_ref_spec, &inp) ==> eval_node(
                _ref_spec,
                old(nodes)@,
                &inp,
                coords,
                locals,
                &inner,
            ) == Value::Int(inner_spec@(inp)),
    ensures
        res is Ok ==> {
            &&& graph_ordered(final(nodes)@)
            &&& final(nodes)@.len() >= old(nodes)@.len()
            &&& forall|i: int| 0 <= i < old(nodes)@.len() ==> final(nodes)@[i] == old(nodes)@[i]
            &&& before(res->Ok_0, final(nodes)@.len() as int)
            &&& forall|inp: InputState, coords: Seq<int>, locals: Seq<Value>|
                input_valid(_ref_spec, &inp) ==> eval_node(
                    _ref_spec,
                    final(nodes)@,
                    &inp,
                    coords,
                    locals,
                    &res->Ok_0,
                ) == Value::Int((inner_spec@(inp) + (divisor as int) - 1) / (divisor as int))
        },
{
    if divisor > i64::MAX as u64 {
        return Err(UnsupportedReason::ArithmeticOverflow);
    }
    let ghost n0 = nodes@;
    let vdm1 = push_node(nodes, Expr::IntLit { int_val: (divisor - 1) as i64 })?;
    let ghost n1 = nodes@;
    let vnum = push_node(nodes, Expr::Binary { binary_op: BinaryOp::Add, lhs: inner, rhs: vdm1 })?;
    proof {
        assert forall|inp: InputState, coords: Seq<int>, locals: Seq<Value>|
            input_valid(_ref_spec, &inp) implies eval_node(
            _ref_spec,
            nodes@,
            &inp,
            coords,
            locals,
            &vnum,
        ) == Value::Int(inner_spec@(inp) + (divisor as int) - 1) by {
            lemma_eval_node_prefix(_ref_spec, n0, nodes@, &inp, coords, locals, inner);
            lemma_eval_node_prefix(_ref_spec, n1, nodes@, &inp, coords, locals, vdm1);
        };
    }
    emit_extent_floor_div(
        _ref_spec,
        nodes,
        vnum,
        divisor,
        Ghost(|inp: InputState| inner_spec@(inp) + (divisor as int) - 1),
    )
}

/// Emit an `Expr` evaluating identically to `extent(e, inp.dims)` for all `input_valid(ref_spec, inp)`.
pub(super) fn emit_extent_expr(_ref_spec: &OpSpec, nodes: &mut Vec<Expr>, e: &Extent) -> (res:
    Result<ValueId, UnsupportedReason>)
    requires
        well_formed(_ref_spec),
        graph_ordered(old(nodes)@),
        extent_well_formed(_ref_spec.domain.dims@, *e),
    ensures
        res is Ok ==> {
            &&& graph_ordered(final(nodes)@)
            &&& final(nodes)@.len() >= old(nodes)@.len()
            &&& forall|i: int| 0 <= i < old(nodes)@.len() ==> final(nodes)@[i] == old(nodes)@[i]
            &&& before(res->Ok_0, final(nodes)@.len() as int)
            &&& forall|inp: InputState, coords: Seq<int>, locals: Seq<Value>|
                input_valid(_ref_spec, &inp) ==> eval_node(
                    _ref_spec,
                    final(nodes)@,
                    &inp,
                    coords,
                    locals,
                    &res->Ok_0,
                ) == Value::Int(extent(*e, inp.dims))
        },
    decreases e,
{
    match e {
        Extent::Const { val } => {
            if *val > i64::MAX as u64 {
                return Err(UnsupportedReason::ArithmeticOverflow);
            }
            push_node(nodes, Expr::IntLit { int_val: *val as i64 })
        },
        Extent::Dim { dim_id } => push_node(nodes, Expr::Dim { id: *dim_id }),
        Extent::Add(a, b) => {
            let va = emit_extent_expr(_ref_spec, nodes, a)?;
            let ghost mid_nodes = nodes@;
            let vb = emit_extent_expr(_ref_spec, nodes, b)?;
            let ghost pre_nodes = nodes@;
            let out = push_node(
                nodes,
                Expr::Binary { binary_op: BinaryOp::Add, lhs: va, rhs: vb },
            )?;
            proof {
                assert forall|inp: InputState, coords: Seq<int>, locals: Seq<Value>|
                    input_valid(_ref_spec, &inp) implies eval_node(
                    _ref_spec,
                    nodes@,
                    &inp,
                    coords,
                    locals,
                    &out,
                ) == Value::Int(extent(*e, inp.dims)) by {
                    lemma_eval_node_prefix(_ref_spec, mid_nodes, nodes@, &inp, coords, locals, va);
                    lemma_eval_node_prefix(_ref_spec, pre_nodes, nodes@, &inp, coords, locals, vb);
                    lemma_extent_nonneg(_ref_spec, &inp, **a);
                    lemma_extent_nonneg(_ref_spec, &inp, **b);
                };
            }
            Ok(out)
        },
        Extent::Mul(a, b) => {
            let va = emit_extent_expr(_ref_spec, nodes, a)?;
            let ghost mid_nodes = nodes@;
            let vb = emit_extent_expr(_ref_spec, nodes, b)?;
            let ghost pre_nodes = nodes@;
            let out = push_node(
                nodes,
                Expr::Binary { binary_op: BinaryOp::Mul, lhs: va, rhs: vb },
            )?;
            proof {
                assert forall|inp: InputState, coords: Seq<int>, locals: Seq<Value>|
                    input_valid(_ref_spec, &inp) implies eval_node(
                    _ref_spec,
                    nodes@,
                    &inp,
                    coords,
                    locals,
                    &out,
                ) == Value::Int(extent(*e, inp.dims)) by {
                    lemma_eval_node_prefix(_ref_spec, mid_nodes, nodes@, &inp, coords, locals, va);
                    lemma_eval_node_prefix(_ref_spec, pre_nodes, nodes@, &inp, coords, locals, vb);
                    lemma_extent_nonneg(_ref_spec, &inp, **a);
                    lemma_extent_nonneg(_ref_spec, &inp, **b);
                };
            }
            Ok(out)
        },
        Extent::Div { dim_id, divisor } => {
            if *divisor == 0 {
                return Err(UnsupportedReason::ArithmeticOverflow);
            }
            let vd = push_node(nodes, Expr::Dim { id: *dim_id })?;
            let out = emit_extent_floor_div(
                _ref_spec,
                nodes,
                vd,
                *divisor,
                Ghost(|inp: InputState| (inp.dims)(*dim_id)),
            )?;
            proof {
                assert forall|inp: InputState, coords: Seq<int>, locals: Seq<Value>|
                    input_valid(_ref_spec, &inp) implies eval_node(
                    _ref_spec,
                    nodes@,
                    &inp,
                    coords,
                    locals,
                    &out,
                ) == Value::Int(extent(*e, inp.dims)) by {
                    assert(dim_assignment_ok(_ref_spec, &inp, *dim_id as int));
                    let b = _ref_spec.domain.dims@[*dim_id as int];
                    let x = (inp.dims)(*dim_id);
                    let dv = *divisor as int;
                    if b.multiple_of % *divisor == 0 {
                        lemma_mod_trans(x, b.multiple_of as int, dv);
                    } else {
                        assert(b.min == b.max && x == b.min as int);
                    }
                };
            }
            Ok(out)
        },
        Extent::Cdiv { dim_id, divisor } => {
            if *divisor == 0 {
                return Err(UnsupportedReason::ArithmeticOverflow);
            }
            let vd = push_node(nodes, Expr::Dim { id: *dim_id })?;
            let out = emit_extent_ceil_div_from(
                _ref_spec,
                nodes,
                vd,
                *divisor,
                Ghost(|inp: InputState| (inp.dims)(*dim_id)),
            )?;
            proof {
                assert forall|inp: InputState, coords: Seq<int>, locals: Seq<Value>|
                    input_valid(_ref_spec, &inp) implies eval_node(
                    _ref_spec,
                    nodes@,
                    &inp,
                    coords,
                    locals,
                    &out,
                ) == Value::Int(extent(*e, inp.dims)) by {
                    assert(dim_assignment_ok(_ref_spec, &inp, *dim_id as int));
                };
            }
            Ok(out)
        },
        Extent::CeilDiv(inner, divisor) => {
            if *divisor == 0 {
                return Err(UnsupportedReason::ArithmeticOverflow);
            }
            let vi = emit_extent_expr(_ref_spec, nodes, inner)?;
            let out = emit_extent_ceil_div_from(
                _ref_spec,
                nodes,
                vi,
                *divisor,
                Ghost(|inp: InputState| extent(**inner, inp.dims)),
            )?;
            proof {
                assert forall|inp: InputState, coords: Seq<int>, locals: Seq<Value>|
                    input_valid(_ref_spec, &inp) implies eval_node(
                    _ref_spec,
                    nodes@,
                    &inp,
                    coords,
                    locals,
                    &out,
                ) == Value::Int(extent(*e, inp.dims)) by {
                    lemma_extent_nonneg(_ref_spec, &inp, **inner);
                };
            }
            Ok(out)
        },
    }
}

} // verus!
