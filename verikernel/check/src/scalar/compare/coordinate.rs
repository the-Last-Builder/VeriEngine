//! A rank-one Read at the output coordinate denotes the original source cell
//! for every index. The stored value must independently establish that ideal.
use super::*;
use crate::scalar::float::symbolic::{SymCell, SymFloat, SymRun};
use verimath_check::model_proofs::rounding::*;
use verimath_check::numerics::{exact as dy_exact, *};
use verimath_model::number::*;
use verimath_model::opspec::value::*;
use verimath_model::rounding::*;
use verimath_model::CoreDy;
use vstd::arithmetic::mul::*;

verus! {

pub open spec fn verified(s: &OpSpec, target: u32, body: ValueId, source: u32, n: u64) -> bool {
    &&& static_vectors(s)
    &&& 1 <= n <= 4294967296
    &&& source < s.domain.buffers@.len()
    &&& readable_buffer(s, source as int)
    &&& buffer_dtype_at(s, source as int) == Storage::F32
    &&& vector_len(s, source as int) == n
    &&& target < s.domain.buffers@.len()
    &&& out_or_inout_at(s, target as int)
    &&& buffer_dtype_at(s, target as int) == Storage::F32
    &&& vector_len(s, target as int) == n
    &&& s.math.outputs@.contains(OutputDef { target, body })
    &&& output_def_well_formed(s, target, &body)
    &&& forall|i: u32, inp: InputState|
        i < n && input_valid(s, &inp) ==> #[trigger] eval_expr(
            s,
            &inp,
            seq![i as int],
            Seq::empty(),
            &body,
        ) == Value::Real(exact(old_at(s, &inp)(Cell { buffer: source, index: i })))
    &&& s.numerics.mode is ExactAlgebraic
    &&& match resolved_policy(s, target as int) {
        Some(TolerancePolicy::Bounded { abs_tol, rel_tol, .. }) => {
            &&& 0real <= real_dy(abs_tol)
            &&& 0real <= real_dy(rel_tol)
        },
        _ => false,
    }
}

fn f32_vector(s: &OpSpec, buffer: u32, n: u64) -> (ok: bool)
    ensures
        ok && static_vectors(s) ==> {
            &&& buffer < s.domain.buffers@.len()
            &&& buffer_dtype_at(s, buffer as int) == Storage::F32
            &&& vector_len(s, buffer as int) == n
        },
{
    let b = buffer as usize;
    if b >= s.domain.buffers.len() {
        return false;
    }
    let decl = &s.domain.buffers[b];
    matches!(decl.dtype, Storage::F32) && decl.shape.len() == 1
        && matches!(&decl.shape[0], Extent::Const { val } if *val == n)
}

fn has_output(s: &OpSpec, target: u32, body: ValueId) -> (ok: bool)
    ensures
        ok ==> s.math.outputs@.contains(OutputDef { target, body }),
{
    let outputs = &s.math.outputs;
    let mut i = 0;
    while i < outputs.len()
        invariant
            outputs == &s.math.outputs,
            i <= outputs.len(),
        decreases outputs.len() - i,
    {
        let o = &outputs[i];
        if o.target == target && o.body.node == body.node && o.body.output == body.output {
            assert(outputs@[i as int] == (OutputDef { target, body }));
            return true;
        }
        i += 1;
    }
    false
}

/// Check only the selected definition and its operands. The global graph,
/// domain and policy checks are shared across outputs.
pub fn check(s: &OpSpec, target: u32, body: ValueId, source: u32, n: u64) -> (ok: bool)
    ensures
        ok && static_vectors(s) && graph_ordered(s.math.nodes@) && numerics_well_formed(s) && 1 <= n
            <= 4294967296 ==> verified(s, target, body, source, n),
{
    let b = source as usize;
    let t = target as usize;
    let access = &s.effects.access;
    if n == 0 || n > 4294967296u64 || !f32_vector(s, source, n) || !f32_vector(s, target, n) || b
        >= access.len() || !matches!(access[b], Access::In | Access::InOut) || t >= access.len()
        || !matches!(access[t], Access::Out | Access::InOut) {
        return false;
    }
    let nodes = &s.math.nodes;
    if body.output != 0 || body.node as usize >= nodes.len() {
        return false;
    }
    let Expr::Read { buf, index } = nodes[body.node as usize] else {
        return false;
    };
    if buf != source || index.output != 0 || index.node >= body.node
        || !matches!(nodes[index.node as usize], Expr::Coord { axis: 0 }) {
        return false;
    }
    if !matches!(s.numerics.mode, Mode::ExactAlgebraic)
        || !matches!(policy::policy_at(s, t), Some(TolerancePolicy::Bounded { .. })) || !has_output(
        s,
        target,
        body,
    ) {
        return false;
    }
    proof {
        if static_vectors(s) && graph_ordered(nodes@) && numerics_well_formed(s) {
            assert(node_at(nodes@, index) == Some(Expr::Coord { axis: 0 }));
            assert(node_at(nodes@, body) == Some(Expr::Read { buf, index }));
            assert(expr_sort(s, 1, Seq::empty(), &index) == Some(Sort::Int));
            assert(vector_buffer(&s.domain.buffers@[t as int]));
            assert(output_def_well_formed(s, target, &body));
            assert forall|i: u32, inp: InputState|
                i < n && input_valid(s, &inp) implies #[trigger] eval_expr(
                s,
                &inp,
                seq![i as int],
                Seq::empty(),
                &body,
            ) == Value::Real(exact(old_at(s, &inp)(Cell { buffer: source, index: i }))) by {
                lemma_vector_shape(s, &inp, b as int);
                lemma_vector_index(s, &inp, b as int, i as int);
                assert(buffer_input_ok(s, &inp, b as int));
                assert(eval_expr(s, &inp, seq![i as int], Seq::empty(), &index) == Value::Int(
                    i as int,
                ));
            }
        }
    }
    true
}

pub proof fn lemma_proved(
    s: &OpSpec,
    target: u32,
    body: ValueId,
    source: u32,
    n: u64,
    index: u32,
    v: Float,
)
    requires
        verified(s, target, body, source, n),
        index < n,
        real_dy(v.error) == 0real,
        forall|at: spec_fn(Cell) -> real| #[trigger]
            affine::eval(v.ideal, at) == at(Cell { buffer: source, index }),
    ensures
        proved(s, Cell { buffer: target, index }, body, v),
{
    let d = Storage::F32;
    assert forall|inp: InputState| #[trigger] input_valid(s, &inp) implies {
        let r = eval_expr(s, &inp, seq![index as int], Seq::empty(), &body);
        &&& r is Real
        &&& reference_value_defined(d, r)
        &&& value_to_number(r).x == affine::eval(v.ideal, old_at(s, &inp))
    } by {
        assert(affine::eval(v.ideal, old_at(s, &inp)) == old_at(s, &inp)(
            Cell { buffer: source, index },
        ));
    }
    // A finite word with zero decoded error puts the ideal strictly inside
    // the cast threshold. This does not determine the bit pattern of zero.
    assert forall|at: spec_fn(Cell) -> real, bits: int, ideal: Option<Cut>| #[trigger]
        float::stored(v, at, d, bits, ideal) implies d.castable(affine::eval(v.ideal, at)) by {
        assert(d.decode(bits) == affine::eval(v.ideal, at));
        verimath_check::model_proofs::rounding::lemma_f32_range(bits);
        verimath_check::model_proofs::rounding::lemma_scale(103);
    }
}

/// Symbolic coordinate-indexed specification matching `SymFloat` across F32/BF16,
/// affine arithmetic, `At` coordinate remapping, and `Reduce::Sum` / `Fold` linear
/// sums and dot products.
pub open spec fn verified_sym(
    s: &OpSpec,
    target: u32,
    body: ValueId,
    val: SymFloat,
    n: u64,
) -> bool {
    let d = buffer_dtype_at(s, target as int);
    &&& static_vectors(s)
    &&& 1 <= n <= 4294967296
    &&& target < s.domain.buffers@.len()
    &&& out_or_inout_at(s, target as int)
    &&& (d == Storage::F32 || d == Storage::Bf16)
    &&& vector_len(s, target as int) == n
    &&& s.math.outputs@.contains(OutputDef { target, body })
    &&& output_def_well_formed(s, target, &body)
    &&& forall|i: u32, inp: InputState|
        (i as nat) < n && input_valid(s, &inp) ==> {
            let r = #[trigger] eval_expr(s, &inp, seq![i as int], Seq::empty(), &body);
            &&& r is Real
            &&& reference_value_defined(d, r)
            &&& value_to_number(r).x == affine::eval(val.at(i).ideal, old_at(s, &inp))
        }
    &&& s.numerics.mode is ExactAlgebraic
    &&& match resolved_policy(s, target as int) {
        Some(TolerancePolicy::Bounded { abs_tol, rel_tol, .. }) => {
            &&& 0real <= real_dy(rel_tol)
            &&& 0real <= real_dy(val.error) <= real_dy(abs_tol)
            &&& match d {
                Storage::F32 => real_dy(val.error) < two(103),
                Storage::Bf16 => real_dy(val.error) < two(119),
                _ => false,
            }
        },
        _ => false,
    }
}

#[derive(Copy, Clone, Debug)]
struct SymIdx {
    scale: u32,
    k_stride: u32,
    bias: u32,
}

impl SymIdx {
    spec fn eval(self, coord: int, k: int) -> int {
        self.scale as int * coord + self.k_stride as int * k + self.bias as int
    }
}

fn match_idx(
    s: &OpSpec,
    id: ValueId,
    _locals_sorts: Ghost<Seq<Sort>>,
    has_k: bool,
    depth: u32,
) -> (out: Option<SymIdx>)
    requires
        has_k ==> _locals_sorts@.len() >= 1 && _locals_sorts@[0] == Sort::Int,
    ensures
        out is Some && graph_ordered(s.math.nodes@) ==> {
            let idx = out->Some_0;
            &&& !has_k ==> idx.k_stride == 0
            &&& expr_sort(s, 1, _locals_sorts@, &id) == Some(Sort::Int)
            &&& forall|inp: InputState, c: int, locals: Seq<Value>|
                (has_k ==> locals.len() >= 1 && locals[0] is Int) ==> #[trigger] eval_node(
                    s,
                    s.math.nodes@,
                    &inp,
                    seq![c],
                    locals,
                    &id,
                ) == Value::Int(
                    idx.eval(
                        c,
                        if has_k {
                            locals[0]->Int_0
                        } else {
                            0
                        },
                    ),
                )
        },
    decreases depth,
{
    let nodes = &s.math.nodes;
    if depth == 0 || id.output != 0 || id.node as usize >= nodes.len() {
        return None;
    }
    match nodes[id.node as usize] {
        Expr::Coord { axis: 0 } => {
            let out = SymIdx { scale: 1, k_stride: 0, bias: 0 };
            proof {
                assert forall|inp: InputState, c: int, locals: Seq<Value>|
                    (has_k ==> locals.len() >= 1 && locals[0] is Int) implies #[trigger] eval_node(
                    s,
                    nodes@,
                    &inp,
                    seq![c],
                    locals,
                    &id,
                ) == Value::Int(
                    out.eval(
                        c,
                        if has_k {
                            locals[0]->Int_0
                        } else {
                            0
                        },
                    ),
                ) by {
                    let k = if has_k {
                        locals[0]->Int_0
                    } else {
                        0
                    };
                    lemma_mul_basics(c);
                    lemma_mul_basics(k);
                }
            }
            Some(out)
        },
        Expr::IntLit { int_val } => {
            if int_val < 0 || int_val > u32::MAX as i64 {
                None
            } else {
                let out = SymIdx { scale: 0, k_stride: 0, bias: int_val as u32 };
                proof {
                    assert forall|inp: InputState, c: int, locals: Seq<Value>|
                        (has_k ==> locals.len() >= 1
                            && locals[0] is Int) implies #[trigger] eval_node(
                        s,
                        nodes@,
                        &inp,
                        seq![c],
                        locals,
                        &id,
                    ) == Value::Int(
                        out.eval(
                            c,
                            if has_k {
                                locals[0]->Int_0
                            } else {
                                0
                            },
                        ),
                    ) by {
                        let k = if has_k {
                            locals[0]->Int_0
                        } else {
                            0
                        };
                        lemma_mul_basics(c);
                        lemma_mul_basics(k);
                    }
                }
                Some(out)
            }
        },
        Expr::Local { depth: 0 } => {
            if has_k {
                let out = SymIdx { scale: 0, k_stride: 1, bias: 0 };
                proof {
                    assert forall|inp: InputState, c: int, locals: Seq<Value>|
                        (has_k ==> locals.len() >= 1
                            && locals[0] is Int) implies #[trigger] eval_node(
                        s,
                        nodes@,
                        &inp,
                        seq![c],
                        locals,
                        &id,
                    ) == Value::Int(out.eval(c, locals[0]->Int_0)) by {
                        lemma_mul_basics(c);
                        lemma_mul_basics(locals[0]->Int_0);
                    }
                }
                Some(out)
            } else {
                None
            }
        },
        Expr::Binary { binary_op: BinaryOp::Add, lhs, rhs } => {
            if lhs.node >= id.node || rhs.node >= id.node {
                return None;
            }
            let a = match_idx(s, lhs, _locals_sorts, has_k, depth - 1)?;
            let b = match_idx(s, rhs, _locals_sorts, has_k, depth - 1)?;
            let out = SymIdx {
                scale: a.scale.checked_add(b.scale)?,
                k_stride: a.k_stride.checked_add(b.k_stride)?,
                bias: a.bias.checked_add(b.bias)?,
            };
            proof {
                assert forall|inp: InputState, c: int, locals: Seq<Value>|
                    graph_ordered(nodes@) && (has_k ==> locals.len() >= 1
                        && locals[0] is Int) implies #[trigger] eval_node(
                    s,
                    nodes@,
                    &inp,
                    seq![c],
                    locals,
                    &id,
                ) == Value::Int(
                    out.eval(
                        c,
                        if has_k {
                            locals[0]->Int_0
                        } else {
                            0
                        },
                    ),
                ) by {
                    let k = if has_k {
                        locals[0]->Int_0
                    } else {
                        0
                    };
                    assert(eval_node(s, nodes@, &inp, seq![c], locals, &lhs) == Value::Int(
                        a.eval(c, k),
                    ));
                    assert(eval_node(s, nodes@, &inp, seq![c], locals, &rhs) == Value::Int(
                        b.eval(c, k),
                    ));
                    assert(out.eval(c, k) == a.eval(c, k) + b.eval(c, k)) by (nonlinear_arith)
                        requires
                            out.eval(c, k) == out.scale as int * c + out.k_stride as int * k
                                + out.bias as int,
                            a.eval(c, k) == a.scale as int * c + a.k_stride as int * k
                                + a.bias as int,
                            b.eval(c, k) == b.scale as int * c + b.k_stride as int * k
                                + b.bias as int,
                            out.scale == a.scale + b.scale,
                            out.k_stride == a.k_stride + b.k_stride,
                            out.bias == a.bias + b.bias,
                    ;
                }
                if graph_ordered(nodes@) {
                    assert(expr_sort(s, 1, _locals_sorts@, &id) == Some(Sort::Int));
                }
            }
            Some(out)
        },
        Expr::Binary { binary_op: BinaryOp::Mul, lhs, rhs } => {
            if lhs.node >= id.node || rhs.node >= id.node {
                return None;
            }
            let a = match_idx(s, lhs, _locals_sorts, has_k, depth - 1)?;
            let b = match_idx(s, rhs, _locals_sorts, has_k, depth - 1)?;
            let (base, factor) = if b.scale == 0 && b.k_stride == 0 {
                (a, b.bias)
            } else if a.scale == 0 && a.k_stride == 0 {
                (b, a.bias)
            } else {
                return None;
            };
            let out = SymIdx {
                scale: base.scale.checked_mul(factor)?,
                k_stride: base.k_stride.checked_mul(factor)?,
                bias: base.bias.checked_mul(factor)?,
            };
            proof {
                assert forall|inp: InputState, c: int, locals: Seq<Value>|
                    graph_ordered(nodes@) && (has_k ==> locals.len() >= 1
                        && locals[0] is Int) implies #[trigger] eval_node(
                    s,
                    nodes@,
                    &inp,
                    seq![c],
                    locals,
                    &id,
                ) == Value::Int(
                    out.eval(
                        c,
                        if has_k {
                            locals[0]->Int_0
                        } else {
                            0
                        },
                    ),
                ) by {
                    let k = if has_k {
                        locals[0]->Int_0
                    } else {
                        0
                    };
                    assert(eval_node(s, nodes@, &inp, seq![c], locals, &lhs) == Value::Int(
                        a.eval(c, k),
                    ));
                    assert(eval_node(s, nodes@, &inp, seq![c], locals, &rhs) == Value::Int(
                        b.eval(c, k),
                    ));
                    if b.scale == 0 && b.k_stride == 0 {
                        let (s0, k0, b0, f) = (
                            a.scale as int,
                            a.k_stride as int,
                            a.bias as int,
                            b.bias as int,
                        );
                        assert((s0 * f) * c + (k0 * f) * k + b0 * f == (s0 * c + k0 * k + b0) * (
                        0int * c + 0int * k + f)) by (nonlinear_arith);
                    } else {
                        let (s0, k0, b0, f) = (
                            b.scale as int,
                            b.k_stride as int,
                            b.bias as int,
                            a.bias as int,
                        );
                        assert((s0 * f) * c + (k0 * f) * k + b0 * f == (0int * c + 0int * k + f) * (
                        s0 * c + k0 * k + b0)) by (nonlinear_arith);
                    }
                }
                if graph_ordered(nodes@) {
                    assert(expr_sort(s, 1, _locals_sorts@, &id) == Some(Sort::Int));
                }
            }
            Some(out)
        },
        _ => None,
    }
}

#[derive(Copy, Clone, Debug)]
struct SymSpec {
    variable: Option<SymCell>,
    run: SymRun,
    scale: CoreDy,
    bias: CoreDy,
}

impl SymSpec {
    spec fn ideal_at(self, i: u32) -> Affine {
        Affine {
            variable: match self.variable {
                Some(c) => Some(c.at(i)),
                None => None,
            },
            run: match self.variable {
                Some(_) => self.run.at(i),
                None => affine::Run { last: 0, stride: 1, pair: None },
            },
            scale: self.scale,
            bias: self.bias,
        }
    }
}

fn neg_dy(d: CoreDy) -> (out: Option<CoreDy>)
    ensures
        out is Some ==> real_dy(out->Some_0) == -real_dy(d),
{
    let r = dy_neg(d)?;
    proof {
        let x = dy_to_rat(d);
        lemma_dy_to_rat_wf(d);
        lemma_rat_wf_ops(x, x);
        lemma_rat_order_props(dy_to_rat(r), rat_neg(x));
        lemma_rat_compare(dy_to_rat(r), rat_neg(x));
        lemma_rat_compare(rat_neg(x), dy_to_rat(r));
        reveal(verimath_model::number::rat_neg);
        assert((-x.num) as real / x.den as real == -(x.num as real / x.den as real))
            by (nonlinear_arith)
            requires
                x.den > 0,
        ;
    }
    Some(r)
}

fn same_sym_cell(a: SymCell, b: SymCell) -> (eq: bool)
    ensures
        eq == (a == b),
{
    a.buffer == b.buffer && a.scale == b.scale && a.bias == b.bias
}

fn same_sym_run(a: SymRun, b: SymRun) -> (eq: bool)
    ensures
        eq == (a == b),
{
    a.last == b.last && a.stride == b.stride && match (a.pair, b.pair) {
        (Some((c, s)), Some((d, t))) => s == t && same_sym_cell(c, d),
        (None, None) => true,
        _ => false,
    }
}

fn sym_spec_add(a: SymSpec, b: SymSpec) -> (out: Option<SymSpec>)
    ensures
        out is Some ==> forall|i: u32, at: spec_fn(Cell) -> real|
            #![trigger affine::eval(out->Some_0.ideal_at(i), at)]
            affine::eval(out->Some_0.ideal_at(i), at) == affine::eval(a.ideal_at(i), at)
                + affine::eval(b.ideal_at(i), at),
{
    let bias = dy_exact::add(a.bias, b.bias)?;
    let (variable, run, scale) = match (a.variable, b.variable) {
        (None, None) => (None, SymRun { last: 0, stride: 1, pair: None }, core_dy_zero()),
        (Some(c), None) => (Some(c), a.run, a.scale),
        (None, Some(c)) => (Some(c), b.run, b.scale),
        (Some(c), Some(d)) => {
            if same_sym_cell(c, d) && same_sym_run(a.run, b.run) {
                let s = dy_exact::add(a.scale, b.scale)?;
                if s.m == 0 {
                    proof {
                        verimath_check::model_proofs::opspec::value::lemma_dy_scale(s);
                        assert(real_dy(s) == 0real) by (nonlinear_arith)
                            requires
                                s.m == 0,
                                real_dy(s) == s.m as real * two(s.e as int),
                        ;
                    }
                    (None, SymRun { last: 0, stride: 1, pair: None }, core_dy_zero())
                } else {
                    (Some(c), a.run, s)
                }
            } else {
                return None;
            }
        },
    };
    let out = SymSpec { variable, run, scale, bias };
    proof {
        assert forall|i: u32, at: spec_fn(Cell) -> real|
            #![trigger affine::eval(out.ideal_at(i), at)]
            affine::eval(out.ideal_at(i), at) == affine::eval(a.ideal_at(i), at) + affine::eval(
                b.ideal_at(i),
                at,
            ) by {
            if let (Some(c), Some(_)) = (a.variable, b.variable) {
                let s = affine::series(c.at(i), a.run.at(i), a.run.last as nat, at);
                assert(real_dy(a.scale) * s + real_dy(b.scale) * s == (real_dy(a.scale) + real_dy(
                    b.scale,
                )) * s) by (nonlinear_arith);
            }
        }
    }
    Some(out)
}

fn sym_spec_neg(a: SymSpec) -> (out: Option<SymSpec>)
    ensures
        out is Some ==> forall|i: u32, at: spec_fn(Cell) -> real|
            #![trigger affine::eval(out->Some_0.ideal_at(i), at)]
            affine::eval(out->Some_0.ideal_at(i), at) == -affine::eval(a.ideal_at(i), at),
{
    let scale = neg_dy(a.scale)?;
    let bias = neg_dy(a.bias)?;
    let out = SymSpec { variable: a.variable, run: a.run, scale, bias };
    proof {
        assert forall|i: u32, at: spec_fn(Cell) -> real|
            #![trigger affine::eval(out.ideal_at(i), at)]
            affine::eval(out.ideal_at(i), at) == -affine::eval(a.ideal_at(i), at) by {
            if let Some(c) = a.variable {
                let s = affine::series(c.at(i), a.run.at(i), a.run.last as nat, at);
                assert((-real_dy(a.scale)) * s + (-real_dy(a.bias)) == -(real_dy(a.scale) * s
                    + real_dy(a.bias))) by (nonlinear_arith);
            }
        }
    }
    Some(out)
}

fn sym_spec_mul(a: SymSpec, b: SymSpec) -> (out: Option<SymSpec>)
    ensures
        out is Some ==> forall|i: u32, at: spec_fn(Cell) -> real|
            #![trigger affine::eval(out->Some_0.ideal_at(i), at)]
            affine::eval(out->Some_0.ideal_at(i), at) == affine::eval(a.ideal_at(i), at)
                * affine::eval(b.ideal_at(i), at),
{
    let bias = dy_exact::mul(a.bias, b.bias)?;
    let (variable, run, scale) = match (a.variable, b.variable) {
        (None, None) => (None, SymRun { last: 0, stride: 1, pair: None }, core_dy_zero()),
        (Some(c), None) => {
            if b.bias.m == 0 {
                proof {
                    verimath_check::model_proofs::opspec::value::lemma_dy_scale(b.bias);
                    assert(real_dy(b.bias) == 0real) by (nonlinear_arith)
                        requires
                            b.bias.m == 0,
                            real_dy(b.bias) == b.bias.m as real * two(b.bias.e as int),
                    ;
                }
                (None, SymRun { last: 0, stride: 1, pair: None }, core_dy_zero())
            } else {
                (Some(c), a.run, dy_exact::mul(a.scale, b.bias)?)
            }
        },
        (None, Some(c)) => {
            if a.bias.m == 0 {
                proof {
                    verimath_check::model_proofs::opspec::value::lemma_dy_scale(a.bias);
                    assert(real_dy(a.bias) == 0real) by (nonlinear_arith)
                        requires
                            a.bias.m == 0,
                            real_dy(a.bias) == a.bias.m as real * two(a.bias.e as int),
                    ;
                }
                (None, SymRun { last: 0, stride: 1, pair: None }, core_dy_zero())
            } else {
                (Some(c), b.run, dy_exact::mul(a.bias, b.scale)?)
            }
        },
        (Some(c), Some(d)) => {
            if a.bias.m != 0 || b.bias.m != 0 || a.run.last != 0 || b.run.last != 0
                || a.run.pair.is_some() || b.run.pair.is_some() {
                return None;
            }
            proof {
                verimath_check::model_proofs::opspec::value::lemma_dy_scale(a.bias);
                verimath_check::model_proofs::opspec::value::lemma_dy_scale(b.bias);
                assert(real_dy(a.bias) == 0real && real_dy(b.bias) == 0real) by (nonlinear_arith)
                    requires
                        a.bias.m == 0 && b.bias.m == 0,
                        real_dy(a.bias) == a.bias.m as real * two(a.bias.e as int),
                        real_dy(b.bias) == b.bias.m as real * two(b.bias.e as int),
                ;
            }
            let s = dy_exact::mul(a.scale, b.scale)?;
            (Some(c), SymRun { last: 0, stride: 1, pair: Some((d, 1)) }, s)
        },
    };
    let out = SymSpec { variable, run, scale, bias };
    proof {
        reveal(affine::series);
        assert forall|i: u32, at: spec_fn(Cell) -> real|
            #![trigger affine::eval(out.ideal_at(i), at)]
            affine::eval(out.ideal_at(i), at) == affine::eval(a.ideal_at(i), at) * affine::eval(
                b.ideal_at(i),
                at,
            ) by {
            match (a.variable, b.variable) {
                (None, None) => {},
                (Some(c), None) => {
                    let s = affine::series(c.at(i), a.run.at(i), a.run.last as nat, at);
                    assert((real_dy(a.scale) * s + real_dy(a.bias)) * real_dy(b.bias) == (real_dy(
                        a.scale,
                    ) * real_dy(b.bias)) * s + real_dy(a.bias) * real_dy(b.bias))
                        by (nonlinear_arith);
                },
                (None, Some(c)) => {
                    let s = affine::series(c.at(i), b.run.at(i), b.run.last as nat, at);
                    assert(real_dy(a.bias) * (real_dy(b.scale) * s + real_dy(b.bias)) == (real_dy(
                        a.bias,
                    ) * real_dy(b.scale)) * s + real_dy(a.bias) * real_dy(b.bias))
                        by (nonlinear_arith);
                },
                (Some(c), Some(d)) => {
                    assert(affine::offset(c.at(i), a.run.stride, 0) == c.at(i));
                    assert(affine::offset(d.at(i), b.run.stride, 0) == d.at(i));
                    assert(affine::offset(c.at(i), 1, 0) == c.at(i));
                    assert(affine::offset(d.at(i), 1, 0) == d.at(i));
                    let x = at(c.at(i));
                    let y = at(d.at(i));
                    assert((real_dy(a.scale) * x) * (real_dy(b.scale) * y) == (real_dy(a.scale)
                        * real_dy(b.scale)) * (x * y)) by (nonlinear_arith);
                },
            }
        }
    }
    Some(out)
}

fn match_read_indexed(
    s: &OpSpec,
    id: ValueId,
    n: u64,
    max_k: u32,
    locals_sorts: Ghost<Seq<Sort>>,
    has_k: bool,
    depth: u32,
) -> (out: Option<(SymCell, u32)>)
    requires
        1 <= n <= 4294967296,
        has_k ==> locals_sorts@.len() >= 1 && locals_sorts@[0] == Sort::Int,
    ensures
        out is Some && static_vectors(s) && graph_ordered(s.math.nodes@) ==> {
            let (cell, stride) = out->Some_0;
            &&& !has_k ==> stride == 0
            &&& cell.buffer < s.domain.buffers@.len()
            &&& readable_buffer(s, cell.buffer as int)
            &&& expr_sort(s, 1, locals_sorts@, &id) == Some(Sort::Real)
            &&& forall|i: u32, inp: InputState, locals: Seq<Value>|
                (i as nat) < n && (has_k ==> locals.len() >= 1 && locals[0] is Int && 0
                    <= locals[0]->Int_0 <= max_k) && input_valid(s, &inp) ==> {
                    let k = if has_k {
                        locals[0]->Int_0 as nat
                    } else {
                        0nat
                    };
                    let r = #[trigger] eval_node(
                        s,
                        s.math.nodes@,
                        &inp,
                        seq![i as int],
                        locals,
                        &id,
                    );
                    &&& r is Real
                    &&& value_valid(r)
                    &&& value_to_number(r).x == old_at(s, &inp)(
                        affine::offset(cell.at(i), stride, k),
                    )
                }
        },
{
    let nodes = &s.math.nodes;
    if id.output != 0 || id.node as usize >= nodes.len() {
        return None;
    }
    let Expr::Read { buf, index } = nodes[id.node as usize] else { return None };
    if index.node >= id.node {
        return None;
    }
    let b = buf as usize;
    if b >= s.domain.buffers.len() || b >= s.effects.access.len()
        || !matches!(
        s.effects.access[b],
        Access::In | Access::InOut
    ) {
        return None;
    }
    let decl = &s.domain.buffers[b];
    if !matches!(decl.dtype, Storage::F32 | Storage::Bf16) || decl.shape.len() != 1 {
        return None;
    }
    let Extent::Const { val: len } = decl.shape[0] else { return None };
    let idx = match_idx(s, index, locals_sorts, has_k, depth)?;
    let last_i = (n - 1).checked_mul(idx.scale as u64)?;
    let last_k = (if has_k {
        max_k as u64
    } else {
        0u64
    }).checked_mul(idx.k_stride as u64)?;
    let max_pos = last_i.checked_add(last_k)?.checked_add(idx.bias as u64)?;
    if max_pos >= len || max_pos > u32::MAX as u64 {
        return None;
    }
    let cell = SymCell { buffer: buf, scale: idx.scale, bias: idx.bias };
    let stride = idx.k_stride;
    proof {
        if static_vectors(s) && graph_ordered(nodes@) {
            assert(vector_buffer(&s.domain.buffers@[b as int]));
            assert(vector_len(s, b as int) == len);
            assert(scalar_sort(decl.dtype) == Sort::Real) by {
                match decl.dtype {
                    Storage::F32 | Storage::Bf16 => {},
                    _ => {},
                }
            }
            assert(expr_sort(s, 1, locals_sorts@, &id) == Some(Sort::Real));
            assert forall|i: u32, inp: InputState, locals: Seq<Value>|
                (i as nat) < n && (has_k ==> locals.len() >= 1 && locals[0] is Int && 0
                    <= locals[0]->Int_0 <= max_k) && input_valid(s, &inp) implies {
                let k = if has_k {
                    locals[0]->Int_0 as nat
                } else {
                    0nat
                };
                let r = #[trigger] eval_node(s, nodes@, &inp, seq![i as int], locals, &id);
                &&& r is Real
                &&& value_valid(r)
                &&& value_to_number(r).x == old_at(s, &inp)(affine::offset(cell.at(i), stride, k))
            } by {
                let k = if has_k {
                    locals[0]->Int_0 as nat
                } else {
                    0nat
                };
                lemma_mul_inequality(0, i as int, idx.scale as int);
                lemma_mul_inequality(i as int, (n - 1) as int, idx.scale as int);
                lemma_mul_is_commutative(i as int, idx.scale as int);
                lemma_mul_is_commutative((n - 1) as int, idx.scale as int);
                lemma_mul_inequality(0, k as int, stride as int);
                lemma_mul_inequality(
                    k as int,
                    if has_k {
                        max_k as int
                    } else {
                        0int
                    },
                    stride as int,
                );
                lemma_mul_is_commutative(k as int, stride as int);
                lemma_mul_is_commutative(
                    if has_k {
                        max_k as int
                    } else {
                        0int
                    },
                    stride as int,
                );
                let pos = idx.eval(i as int, k as int);
                assert(0 <= pos <= max_pos as int);
                assert(pos < len && pos <= u32::MAX);
                assert(affine::offset(cell.at(i), stride, k) == Cell {
                    buffer: buf,
                    index: pos as u32,
                });
                lemma_vector_shape(s, &inp, b as int);
                lemma_vector_index(s, &inp, b as int, pos);
                assert(buffer_input_ok(s, &inp, b as int));
                assert(eval_node(s, nodes@, &inp, seq![i as int], locals, &index) == Value::Int(
                    pos,
                ));
                let bits = old_bits(&inp, b as int, seq![pos]);
                assert(decl.dtype.finite(bits));
                assert(decode_bits_value(decl.dtype, bits) == Value::Real(
                    exact(decl.dtype.decode(bits)),
                )) by {
                    match decl.dtype {
                        Storage::F32 | Storage::Bf16 => {},
                        _ => {},
                    }
                }
            }
        }
    }
    Some((cell, stride))
}

type SymRunTerms = (SymCell, u32, Option<(SymCell, u32)>);

fn match_series_term(
    s: &OpSpec,
    id: ValueId,
    n: u64,
    max_k: u32,
    locals_sorts: Ghost<Seq<Sort>>,
    depth: u32,
) -> (out: Option<SymRunTerms>)
    requires
        1 <= n <= 4294967296,
        locals_sorts@.len() >= 1 && locals_sorts@[0] == Sort::Int,
    ensures
        out is Some && static_vectors(s) && graph_ordered(s.math.nodes@) ==> {
            let (a, sa, pair) = out->Some_0;
            &&& expr_sort(s, 1, locals_sorts@, &id) == Some(Sort::Real)
            &&& forall|i: u32, inp: InputState, locals: Seq<Value>|
                (i as nat) < n && locals.len() >= 1 && locals[0] is Int && 0 <= locals[0]->Int_0
                    <= max_k && input_valid(s, &inp) ==> {
                    let k = locals[0]->Int_0 as nat;
                    let r = #[trigger] eval_node(
                        s,
                        s.math.nodes@,
                        &inp,
                        seq![i as int],
                        locals,
                        &id,
                    );
                    let expected = match pair {
                        None => old_at(s, &inp)(affine::offset(a.at(i), sa, k)),
                        Some((b, sb)) => old_at(s, &inp)(affine::offset(a.at(i), sa, k)) * old_at(
                            s,
                            &inp,
                        )(affine::offset(b.at(i), sb, k)),
                    };
                    &&& r is Real
                    &&& value_valid(r)
                    &&& value_to_number(r).x == expected
                }
        },
{
    let nodes = &s.math.nodes;
    if id.output != 0 || id.node as usize >= nodes.len() {
        return None;
    }
    match nodes[id.node as usize] {
        Expr::Read { .. } => {
            let (a, sa) = match_read_indexed(s, id, n, max_k, locals_sorts, true, depth)?;
            Some((a, sa, None))
        },
        Expr::Binary { binary_op: BinaryOp::Mul, lhs, rhs } => {
            if lhs.node >= id.node || rhs.node >= id.node {
                return None;
            }
            let (a, sa) = match_read_indexed(s, lhs, n, max_k, locals_sorts, true, depth)?;
            let (b, sb) = match_read_indexed(s, rhs, n, max_k, locals_sorts, true, depth)?;
            proof {
                if static_vectors(s) && graph_ordered(nodes@) {
                    assert forall|i: u32, inp: InputState, locals: Seq<Value>|
                        (i as nat) < n && locals.len() >= 1 && locals[0] is Int && 0
                            <= locals[0]->Int_0 <= max_k && input_valid(s, &inp) implies {
                        let k = locals[0]->Int_0 as nat;
                        let r = #[trigger] eval_node(s, nodes@, &inp, seq![i as int], locals, &id);
                        &&& r is Real
                        &&& value_valid(r)
                        &&& value_to_number(r).x == old_at(s, &inp)(affine::offset(a.at(i), sa, k))
                            * old_at(s, &inp)(affine::offset(b.at(i), sb, k))
                    } by {
                        let k = locals[0]->Int_0 as nat;
                        let lv = eval_node(s, nodes@, &inp, seq![i as int], locals, &lhs);
                        let rv = eval_node(s, nodes@, &inp, seq![i as int], locals, &rhs);
                        let nl = value_to_number(lv);
                        let nr = value_to_number(rv);
                        assert(nl.mag >= 0real && abs(nl.x) <= nl.mag);
                        assert(nr.mag >= 0real && abs(nr.x) <= nr.mag);
                        assert(nl.mag * nr.mag >= 0real && abs(nl.x * nr.x) <= nl.mag * nr.mag)
                            by (nonlinear_arith)
                            requires
                                nl.mag >= 0real && abs(nl.x) <= nl.mag,
                                nr.mag >= 0real && abs(nr.x) <= nr.mag,
                        ;
                    }
                }
            }
            Some((a, sa, Some((b, sb))))
        },
        _ => None,
    }
}

spec fn step_frame(reduction: Option<ReduceKind>, j: int, cur: Number) -> Seq<Value> {
    match reduction {
        Some(_) => seq![Value::Int(j)],
        None => seq![Value::Int(j), Value::Real(cur)],
    }
}

proof fn lemma_eval_steps_series(
    s: &OpSpec,
    inp: &InputState,
    i: u32,
    reduction: Option<ReduceKind>,
    step: ValueId,
    a: SymCell,
    sa: u32,
    pair: Option<(SymCell, u32)>,
    k: int,
    hi: int,
    acc: Number,
    seed: real,
)
    requires
        0 < hi <= u32::MAX as int + 1,
        0 <= k <= hi,
        value_valid(Value::Real(acc)),
        reduction is None || reduction == Some(ReduceKind::Sum),
        if k == 0 {
            acc.x == seed
        } else {
            let run = affine::Run {
                last: (hi - 1) as u32,
                stride: sa,
                pair: match pair {
                    Some((b, sb)) => Some((b.at(i), sb)),
                    None => None,
                },
            };
            acc.x == affine::series(a.at(i), run, (k - 1) as nat, old_at(s, inp)) + seed
        },
        forall|j: nat, cur: Number|
            k <= j < hi && value_valid(Value::Real(cur)) ==> {
                let term = #[trigger] eval_node(
                    s,
                    s.math.nodes@,
                    inp,
                    seq![i as int],
                    step_frame(reduction, j as int, cur),
                    &step,
                );
                let delta = match pair {
                    None => old_at(s, inp)(affine::offset(a.at(i), sa, j)),
                    Some((b, sb)) => old_at(s, inp)(affine::offset(a.at(i), sa, j)) * old_at(
                        s,
                        inp,
                    )(affine::offset(b.at(i), sb, j)),
                };
                &&& term is Real
                &&& value_valid(term)
                &&& value_to_number(term).x == match reduction {
                    Some(_) => delta,
                    None => cur.x + delta,
                }
            },
    ensures
        ({
            let res = eval_steps(
                s,
                s.math.nodes@,
                inp,
                seq![i as int],
                Seq::empty(),
                reduction,
                step,
                k,
                hi,
                Value::Real(acc),
            );
            let run = affine::Run {
                last: (hi - 1) as u32,
                stride: sa,
                pair: match pair {
                    Some((b, sb)) => Some((b.at(i), sb)),
                    None => None,
                },
            };
            &&& res is Real
            &&& value_valid(res)
            &&& value_to_number(res).x == affine::series(
                a.at(i),
                run,
                (hi - 1) as nat,
                old_at(s, inp),
            ) + seed
        }),
    decreases hi - k,
{
    reveal(affine::series);
    if k < hi {
        let frame = step_frame(reduction, k, acc);
        assert(frame =~= match reduction {
            Some(_) => seq![Value::Int(k)] + Seq::<Value>::empty(),
            None => seq![Value::Int(k), Value::Real(acc)] + Seq::<Value>::empty(),
        });
        let term = eval_node(s, s.math.nodes@, inp, seq![i as int], frame, &step);
        let next_val = match reduction {
            Some(kind) => combine_reduce(kind, Value::Real(acc), term),
            None => term,
        };
        let next = value_to_number(next_val);
        let run = affine::Run {
            last: (hi - 1) as u32,
            stride: sa,
            pair: match pair {
                Some((b, sb)) => Some((b.at(i), sb)),
                None => None,
            },
        };
        assert(value_valid(next_val));
        assert(next.x == affine::series(a.at(i), run, k as nat, old_at(s, inp)) + seed);
        lemma_eval_steps_series(s, inp, i, reduction, step, a, sa, pair, k + 1, hi, next, seed);
    }
}

fn compose_sym_cell(c: SymCell, idx: SymIdx) -> (out: Option<SymCell>)
    ensures
        out is Some ==> {
            let r = out->Some_0;
            &&& r.buffer == c.buffer
            &&& r.scale == c.scale * idx.scale
            &&& r.bias == c.scale * idx.bias + c.bias
        },
{
    let sc = c.scale.checked_mul(idx.scale)?;
    let bi = c.scale.checked_mul(idx.bias)?.checked_add(c.bias)?;
    Some(SymCell { buffer: c.buffer, scale: sc, bias: bi })
}

fn match_at(
    s: &OpSpec,
    id: ValueId,
    value: ValueId,
    extent: u64,
    index: ValueId,
    n: u64,
    depth: u32,
) -> (out: Option<SymSpec>)
    requires
        1 <= n <= 4294967296,
        depth > 0,
        id.output == 0 && id.node < s.math.nodes@.len(),
        s.math.nodes@[id.node as int] == (Expr::At { value, extent, index }),
    ensures
        out is Some && static_vectors(s) && graph_ordered(s.math.nodes@) ==> {
            let spec = out->Some_0;
            &&& expr_sort(s, 1, Seq::empty(), &id) == Some(Sort::Real)
            &&& forall|i: u32, inp: InputState|
                (i as nat) < n && input_valid(s, &inp) ==> {
                    let r = #[trigger] eval_node(
                        s,
                        s.math.nodes@,
                        &inp,
                        seq![i as int],
                        Seq::empty(),
                        &id,
                    );
                    &&& r is Real
                    &&& value_valid(r)
                    &&& value_to_number(r).x == affine::eval(spec.ideal_at(i), old_at(s, &inp))
                }
        },
    decreases depth, 0nat,
{
    let nodes = &s.math.nodes;
    if value.node >= id.node || index.node >= id.node {
        return None;
    }
    let idx = match_idx(s, index, Ghost(Seq::empty()), false, depth - 1)?;
    let max_pos = (n - 1).checked_mul(idx.scale as u64)?.checked_add(idx.bias as u64)?;
    if max_pos >= extent || max_pos >= 4294967296 {
        return None;
    }
    let inner = match_real(s, value, max_pos + 1, depth - 1)?;
    let variable = match inner.variable {
        None => None,
        Some(c) => Some(compose_sym_cell(c, idx)?),
    };
    let pair = match inner.run.pair {
        None => None,
        Some((d, step)) => Some((compose_sym_cell(d, idx)?, step)),
    };
    let out = SymSpec {
        variable,
        run: SymRun { last: inner.run.last, stride: inner.run.stride, pair },
        scale: inner.scale,
        bias: inner.bias,
    };
    proof {
        if static_vectors(s) && graph_ordered(nodes@) {
            assert forall|i: u32, inp: InputState| (i as nat) < n && input_valid(s, &inp) implies {
                let r = #[trigger] eval_node(s, nodes@, &inp, seq![i as int], Seq::empty(), &id);
                &&& r is Real
                &&& value_valid(r)
                &&& value_to_number(r).x == affine::eval(out.ideal_at(i), old_at(s, &inp))
            } by {
                lemma_mul_inequality(0, i as int, idx.scale as int);
                lemma_mul_inequality(i as int, (n - 1) as int, idx.scale as int);
                lemma_mul_is_commutative(i as int, idx.scale as int);
                lemma_mul_is_commutative((n - 1) as int, idx.scale as int);
                let j = idx.eval(i as int, 0);
                assert(0 <= j <= max_pos as int);
                assert(eval_node(s, nodes@, &inp, seq![i as int], Seq::empty(), &index)
                    == Value::Int(j));
                assert(eval_node(s, nodes@, &inp, seq![j], Seq::empty(), &value) == eval_node(
                    s,
                    nodes@,
                    &inp,
                    seq![(j as u32) as int],
                    Seq::empty(),
                    &value,
                ));
                assert(out.ideal_at(i) == inner.ideal_at(j as u32)) by {
                    if let Some(c) = inner.variable {
                        let sc = variable->Some_0;
                        assert(sc.scale as int * i as int + sc.bias as int == c.scale as int * j
                            + c.bias as int) by (nonlinear_arith)
                            requires
                                sc.scale == c.scale * idx.scale,
                                sc.bias == c.scale * idx.bias + c.bias,
                                j == idx.scale as int * i as int + idx.bias as int,
                        ;
                        assert(sc.at(i) == c.at(j as u32));
                    }
                    if let Some((d, _)) = inner.run.pair {
                        let (sd, _) = pair->Some_0;
                        assert(sd.scale as int * i as int + sd.bias as int == d.scale as int * j
                            + d.bias as int) by (nonlinear_arith)
                            requires
                                sd.scale == d.scale * idx.scale,
                                sd.bias == d.scale * idx.bias + d.bias,
                                j == idx.scale as int * i as int + idx.bias as int,
                        ;
                        assert(sd.at(i) == d.at(j as u32));
                    }
                    assert(out.run.at(i) == inner.run.at(j as u32));
                }
            }
        }
    }
    Some(out)
}

fn match_reduce_sum(
    s: &OpSpec,
    id: ValueId,
    lo: ValueId,
    hi: ValueId,
    rbody: ValueId,
    n: u64,
    depth: u32,
) -> (out: Option<SymSpec>)
    requires
        1 <= n <= 4294967296,
        depth > 0,
        id.output == 0 && id.node < s.math.nodes@.len(),
        s.math.nodes@[id.node as int] == (Expr::Reduce {
            kind: ReduceKind::Sum,
            lo,
            hi,
            body: rbody,
        }),
    ensures
        out is Some && static_vectors(s) && graph_ordered(s.math.nodes@) ==> {
            let spec = out->Some_0;
            &&& expr_sort(s, 1, Seq::empty(), &id) == Some(Sort::Real)
            &&& forall|i: u32, inp: InputState|
                (i as nat) < n && input_valid(s, &inp) ==> {
                    let r = #[trigger] eval_node(
                        s,
                        s.math.nodes@,
                        &inp,
                        seq![i as int],
                        Seq::empty(),
                        &id,
                    );
                    &&& r is Real
                    &&& value_valid(r)
                    &&& value_to_number(r).x == affine::eval(spec.ideal_at(i), old_at(s, &inp))
                }
        },
{
    let nodes = &s.math.nodes;
    if lo.output != 0 || hi.output != 0 || lo.node >= id.node || hi.node >= id.node || rbody.node
        >= id.node {
        return None;
    }
    let Expr::IntLit { int_val: 0 } = nodes[lo.node as usize] else { return None };
    let Expr::IntLit { int_val: k_len } = nodes[hi.node as usize] else { return None };
    if k_len <= 0 || k_len > u32::MAX as i64 {
        return None;
    }
    let max_k = (k_len - 1) as u32;
    let ghost inner_sorts = seq![Sort::Int];
    let (a, sa, pair) = match_series_term(s, rbody, n, max_k, Ghost(inner_sorts), depth - 1)?;
    let one = core_dy_one();
    let zero = core_dy_zero();
    let out = SymSpec {
        variable: Some(a),
        run: SymRun { last: max_k, stride: sa, pair },
        scale: one,
        bias: zero,
    };
    proof {
        verimath_check::numerics::lemma_dy_zero_one_rat();
        assert(real_dy(one) == 1real && real_dy(zero) == 0real) by {
            assert(1real / 1real == 1real && 0real / 1real == 0real) by (nonlinear_arith);
        }
        if static_vectors(s) && graph_ordered(nodes@) {
            assert(node_at(nodes@, lo) == Some(Expr::IntLit { int_val: 0 }));
            assert(node_at(nodes@, hi) == Some(Expr::IntLit { int_val: k_len }));
            assert(expr_sort(s, 1, Seq::empty(), &lo) == Some(Sort::Int));
            assert(expr_sort(s, 1, Seq::empty(), &hi) == Some(Sort::Int));
            assert(seq![Sort::Int] + Seq::<Sort>::empty() =~= seq![Sort::Int]);
            assert(expr_sort(s, 1, Seq::empty(), &id) == Some(Sort::Real));
            assert forall|i: u32, inp: InputState| (i as nat) < n && input_valid(s, &inp) implies {
                let r = #[trigger] eval_node(s, nodes@, &inp, seq![i as int], Seq::empty(), &id);
                &&& r is Real
                &&& value_valid(r)
                &&& value_to_number(r).x == affine::eval(out.ideal_at(i), old_at(s, &inp))
            } by {
                assert(eval_node(s, nodes@, &inp, seq![i as int], Seq::empty(), &lo) == Value::Int(
                    0,
                ));
                assert(eval_node(s, nodes@, &inp, seq![i as int], Seq::empty(), &hi) == Value::Int(
                    k_len as int,
                ));
                let frame0 = seq![Value::Int(0)] + Seq::<Value>::empty();
                assert(frame0 =~= seq![Value::Int(0)]);
                let first = eval_node(s, nodes@, &inp, seq![i as int], frame0, &rbody);
                let n0 = value_to_number(first);
                reveal(affine::series);
                if k_len == 1 {
                    assert(affine::eval(out.ideal_at(i), old_at(s, &inp)) == n0.x);
                } else {
                    lemma_eval_steps_series(
                        s,
                        &inp,
                        i,
                        Some(ReduceKind::Sum),
                        rbody,
                        a,
                        sa,
                        pair,
                        1,
                        k_len as int,
                        n0,
                        0real,
                    );
                }
            }
        }
    }
    Some(out)
}

proof fn lemma_fold_sum_eval(
    s: &OpSpec,
    id: ValueId,
    init: ValueId,
    lo: ValueId,
    hi: ValueId,
    step: ValueId,
    lhs: ValueId,
    rhs: ValueId,
    acc_id: ValueId,
    term_id: ValueId,
    seed: CoreDy,
    k_len: i64,
    a: SymCell,
    sa: u32,
    pair: Option<(SymCell, u32)>,
    out: SymSpec,
    n: u64,
    i: u32,
    inp: &InputState,
)
    requires
        1 <= n <= 4294967296,
        (i as nat) < n,
        0 <= k_len <= u32::MAX as i64,
        input_valid(s, inp),
        static_vectors(s),
        graph_ordered(s.math.nodes@),
        node_at(s.math.nodes@, id) == Some(Expr::Fold { init, lo, hi, step }),
        node_at(s.math.nodes@, init) == Some(Expr::RealLit { real_val: seed }),
        node_at(s.math.nodes@, lo) == Some(Expr::IntLit { int_val: 0 }),
        node_at(s.math.nodes@, hi) == Some(Expr::IntLit { int_val: k_len }),
        node_at(s.math.nodes@, step) == Some(Expr::Binary { binary_op: BinaryOp::Add, lhs, rhs }),
        (acc_id == lhs && term_id == rhs) || (acc_id == rhs && term_id == lhs),
        node_at(s.math.nodes@, acc_id) == Some(Expr::Local { depth: 1 }),
        k_len == 0 ==> out.variable is None && out.bias == seed,
        k_len > 0 ==> out.variable == Some(a) && out.run == (SymRun {
            last: (k_len - 1) as u32,
            stride: sa,
            pair,
        }) && real_dy(out.scale) == 1real && out.bias == seed,
        forall|locals: Seq<Value>|
            locals.len() >= 1 && locals[0] is Int && 0 <= locals[0]->Int_0 <= (if k_len == 0 {
                0int
            } else {
                k_len - 1
            }) ==> {
                let k = locals[0]->Int_0 as nat;
                let r = #[trigger] eval_node(
                    s,
                    s.math.nodes@,
                    inp,
                    seq![i as int],
                    locals,
                    &term_id,
                );
                let expected = match pair {
                    None => old_at(s, inp)(affine::offset(a.at(i), sa, k)),
                    Some((b, sb)) => old_at(s, inp)(affine::offset(a.at(i), sa, k)) * old_at(
                        s,
                        inp,
                    )(affine::offset(b.at(i), sb, k)),
                };
                &&& r is Real
                &&& value_valid(r)
                &&& value_to_number(r).x == expected
            },
    ensures
        ({
            let r = eval_node(s, s.math.nodes@, inp, seq![i as int], Seq::empty(), &id);
            &&& r is Real
            &&& value_valid(r)
            &&& value_to_number(r).x == affine::eval(out.ideal_at(i), old_at(s, inp))
        }),
{
    let nodes = s.math.nodes@;
    assert(eval_node(s, nodes, inp, seq![i as int], Seq::empty(), &init) == Value::Real(
        exact(real_dy(seed)),
    ));
    assert(eval_node(s, nodes, inp, seq![i as int], Seq::empty(), &lo) == Value::Int(0));
    assert(eval_node(s, nodes, inp, seq![i as int], Seq::empty(), &hi) == Value::Int(k_len as int));
    if k_len > 0 {
        assert forall|j: nat, cur: Number| 0 <= j < k_len && value_valid(Value::Real(cur)) implies {
            let term = #[trigger] eval_node(
                s,
                nodes,
                inp,
                seq![i as int],
                step_frame(None, j as int, cur),
                &step,
            );
            let delta = match pair {
                None => old_at(s, inp)(affine::offset(a.at(i), sa, j)),
                Some((b, sb)) => old_at(s, inp)(affine::offset(a.at(i), sa, j)) * old_at(s, inp)(
                    affine::offset(b.at(i), sb, j),
                ),
            };
            &&& term is Real
            &&& value_valid(term)
            &&& value_to_number(term).x == cur.x + delta
        } by {
            let fr = step_frame(None, j as int, cur);
            assert(eval_node(s, nodes, inp, seq![i as int], fr, &acc_id) == Value::Real(cur));
            let tv = eval_node(s, nodes, inp, seq![i as int], fr, &term_id);
            assert(tv is Real && value_valid(tv));
            let nt = value_to_number(tv);
            assert(abs(cur.x + nt.x) <= cur.mag + nt.mag);
        }
        lemma_eval_steps_series(
            s,
            inp,
            i,
            None,
            step,
            a,
            sa,
            pair,
            0,
            k_len as int,
            exact(real_dy(seed)),
            real_dy(seed),
        );
    }
}

fn match_fold_sum(
    s: &OpSpec,
    id: ValueId,
    init: ValueId,
    lo: ValueId,
    hi: ValueId,
    step: ValueId,
    n: u64,
    depth: u32,
) -> (out: Option<SymSpec>)
    requires
        1 <= n <= 4294967296,
        depth > 0,
        id.output == 0 && id.node < s.math.nodes@.len(),
        s.math.nodes@[id.node as int] == (Expr::Fold { init, lo, hi, step }),
    ensures
        out is Some && static_vectors(s) && graph_ordered(s.math.nodes@) ==> {
            let spec = out->Some_0;
            &&& expr_sort(s, 1, Seq::empty(), &id) == Some(Sort::Real)
            &&& forall|i: u32, inp: InputState|
                (i as nat) < n && input_valid(s, &inp) ==> {
                    let r = #[trigger] eval_node(
                        s,
                        s.math.nodes@,
                        &inp,
                        seq![i as int],
                        Seq::empty(),
                        &id,
                    );
                    &&& r is Real
                    &&& value_valid(r)
                    &&& value_to_number(r).x == affine::eval(spec.ideal_at(i), old_at(s, &inp))
                }
        },
{
    let nodes = &s.math.nodes;
    if init.output != 0 || lo.output != 0 || hi.output != 0 || init.node >= id.node || lo.node
        >= id.node || hi.node >= id.node || step.output != 0 || step.node >= id.node {
        return None;
    }
    let Expr::RealLit { real_val: seed } = nodes[init.node as usize] else { return None };
    let Expr::IntLit { int_val: 0 } = nodes[lo.node as usize] else { return None };
    let Expr::IntLit { int_val: k_len } = nodes[hi.node as usize] else { return None };
    if k_len < 0 || k_len > u32::MAX as i64 {
        return None;
    }
    let Expr::Binary { binary_op: BinaryOp::Add, lhs, rhs } = nodes[step.node as usize] else {
        return None;
    };
    if lhs.output != 0 || rhs.output != 0 || lhs.node >= step.node || rhs.node >= step.node {
        return None;
    }
    let (acc_id, term_id) = if matches!(nodes[lhs.node as usize], Expr::Local { depth: 1 }) {
        (lhs, rhs)
    } else if matches!(nodes[rhs.node as usize], Expr::Local { depth: 1 }) {
        (rhs, lhs)
    } else {
        return None;
    };
    let max_k = if k_len == 0 {
        0u32
    } else {
        (k_len - 1) as u32
    };
    let ghost fold_sorts = seq![Sort::Int, Sort::Real];
    let (a, sa, pair) = match_series_term(s, term_id, n, max_k, Ghost(fold_sorts), depth - 1)?;
    let one = core_dy_one();
    let zero = core_dy_zero();
    let out = if k_len == 0 {
        SymSpec {
            variable: None,
            run: SymRun { last: 0, stride: 1, pair: None },
            scale: zero,
            bias: seed,
        }
    } else {
        SymSpec {
            variable: Some(a),
            run: SymRun { last: max_k, stride: sa, pair },
            scale: one,
            bias: seed,
        }
    };
    proof {
        verimath_check::numerics::lemma_dy_zero_one_rat();
        assert(real_dy(one) == 1real) by {
            assert(1real / 1real == 1real) by (nonlinear_arith);
        }
        if static_vectors(s) && graph_ordered(nodes@) {
            assert(node_at(nodes@, init) == Some(Expr::RealLit { real_val: seed }));
            assert(node_at(nodes@, lo) == Some(Expr::IntLit { int_val: 0 }));
            assert(node_at(nodes@, hi) == Some(Expr::IntLit { int_val: k_len }));
            assert(expr_sort(s, 1, Seq::empty(), &init) == Some(Sort::Real));
            assert(expr_sort(s, 1, Seq::empty(), &lo) == Some(Sort::Int));
            assert(expr_sort(s, 1, Seq::empty(), &hi) == Some(Sort::Int));
            assert(seq![Sort::Int, Sort::Real] + Seq::<Sort>::empty() =~= fold_sorts);
            assert(node_at(nodes@, acc_id) == Some(Expr::Local { depth: 1 }));
            assert(expr_sort(s, 1, fold_sorts, &acc_id) == Some(Sort::Real));
            assert(node_at(nodes@, step) == Some(
                Expr::Binary { binary_op: BinaryOp::Add, lhs, rhs },
            ));
            assert(expr_sort(s, 1, fold_sorts, &step) == Some(Sort::Real));
            assert(expr_sort(s, 1, Seq::empty(), &id) == Some(Sort::Real));
            assert forall|i: u32, inp: InputState| (i as nat) < n && input_valid(s, &inp) implies {
                let r = #[trigger] eval_node(s, nodes@, &inp, seq![i as int], Seq::empty(), &id);
                &&& r is Real
                &&& value_valid(r)
                &&& value_to_number(r).x == affine::eval(out.ideal_at(i), old_at(s, &inp))
            } by {
                lemma_fold_sum_eval(
                    s,
                    id,
                    init,
                    lo,
                    hi,
                    step,
                    lhs,
                    rhs,
                    acc_id,
                    term_id,
                    seed,
                    k_len,
                    a,
                    sa,
                    pair,
                    out,
                    n,
                    i,
                    &inp,
                );
            }
        }
    }
    Some(out)
}

proof fn lemma_match_real_neg(
    s: &OpSpec,
    id: ValueId,
    arg: ValueId,
    n: u64,
    a: SymSpec,
    out: SymSpec,
)
    requires
        static_vectors(s),
        graph_ordered(s.math.nodes@),
        id.output == 0 && (id.node as int) < s.math.nodes@.len(),
        arg.node < id.node,
        s.math.nodes@[id.node as int] == (Expr::Unary { unary_op: UnaryOp::Neg, arg }),
        expr_sort(s, 1, Seq::empty(), &arg) == Some(Sort::Real),
        forall|i: u32, inp: InputState|
            (i as nat) < n && input_valid(s, &inp) ==> {
                let r = #[trigger] eval_node(
                    s,
                    s.math.nodes@,
                    &inp,
                    seq![i as int],
                    Seq::empty(),
                    &arg,
                );
                &&& r is Real
                &&& value_valid(r)
                &&& value_to_number(r).x == affine::eval(a.ideal_at(i), old_at(s, &inp))
            },
        forall|i: u32, at: spec_fn(Cell) -> real|
            #![trigger affine::eval(out.ideal_at(i), at)]
            affine::eval(out.ideal_at(i), at) == -affine::eval(a.ideal_at(i), at),
    ensures
        expr_sort(s, 1, Seq::empty(), &id) == Some(Sort::Real),
        forall|i: u32, inp: InputState|
            (i as nat) < n && input_valid(s, &inp) ==> {
                let r = #[trigger] eval_node(
                    s,
                    s.math.nodes@,
                    &inp,
                    seq![i as int],
                    Seq::empty(),
                    &id,
                );
                &&& r is Real
                &&& value_valid(r)
                &&& value_to_number(r).x == affine::eval(out.ideal_at(i), old_at(s, &inp))
            },
{
    assert forall|i: u32, inp: InputState| (i as nat) < n && input_valid(s, &inp) implies {
        let r = #[trigger] eval_node(s, s.math.nodes@, &inp, seq![i as int], Seq::empty(), &id);
        &&& r is Real
        &&& value_valid(r)
        &&& value_to_number(r).x == affine::eval(out.ideal_at(i), old_at(s, &inp))
    } by {
        let av = eval_node(s, s.math.nodes@, &inp, seq![i as int], Seq::empty(), &arg);
        assert(av is Real && value_valid(av));
    }
}

proof fn lemma_match_real_bin(
    s: &OpSpec,
    id: ValueId,
    op: BinaryOp,
    lhs: ValueId,
    rhs: ValueId,
    n: u64,
    a: SymSpec,
    b: SymSpec,
    out: SymSpec,
)
    requires
        static_vectors(s),
        graph_ordered(s.math.nodes@),
        id.output == 0 && (id.node as int) < s.math.nodes@.len(),
        lhs.node < id.node && rhs.node < id.node,
        op == BinaryOp::Add || op == BinaryOp::Sub || op == BinaryOp::Mul,
        s.math.nodes@[id.node as int] == (Expr::Binary { binary_op: op, lhs, rhs }),
        expr_sort(s, 1, Seq::empty(), &lhs) == Some(Sort::Real),
        expr_sort(s, 1, Seq::empty(), &rhs) == Some(Sort::Real),
        forall|i: u32, inp: InputState|
            (i as nat) < n && input_valid(s, &inp) ==> {
                let r = #[trigger] eval_node(
                    s,
                    s.math.nodes@,
                    &inp,
                    seq![i as int],
                    Seq::empty(),
                    &lhs,
                );
                &&& r is Real
                &&& value_valid(r)
                &&& value_to_number(r).x == affine::eval(a.ideal_at(i), old_at(s, &inp))
            },
        forall|i: u32, inp: InputState|
            (i as nat) < n && input_valid(s, &inp) ==> {
                let r = #[trigger] eval_node(
                    s,
                    s.math.nodes@,
                    &inp,
                    seq![i as int],
                    Seq::empty(),
                    &rhs,
                );
                &&& r is Real
                &&& value_valid(r)
                &&& value_to_number(r).x == affine::eval(b.ideal_at(i), old_at(s, &inp))
            },
        forall|i: u32, at: spec_fn(Cell) -> real|
            #![trigger affine::eval(out.ideal_at(i), at)]
            affine::eval(out.ideal_at(i), at) == match op {
                BinaryOp::Add => affine::eval(a.ideal_at(i), at) + affine::eval(b.ideal_at(i), at),
                BinaryOp::Sub => affine::eval(a.ideal_at(i), at) - affine::eval(b.ideal_at(i), at),
                _ => affine::eval(a.ideal_at(i), at) * affine::eval(b.ideal_at(i), at),
            },
    ensures
        expr_sort(s, 1, Seq::empty(), &id) == Some(Sort::Real),
        forall|i: u32, inp: InputState|
            (i as nat) < n && input_valid(s, &inp) ==> {
                let r = #[trigger] eval_node(
                    s,
                    s.math.nodes@,
                    &inp,
                    seq![i as int],
                    Seq::empty(),
                    &id,
                );
                &&& r is Real
                &&& value_valid(r)
                &&& value_to_number(r).x == affine::eval(out.ideal_at(i), old_at(s, &inp))
            },
{
    assert forall|i: u32, inp: InputState| (i as nat) < n && input_valid(s, &inp) implies {
        let r = #[trigger] eval_node(s, s.math.nodes@, &inp, seq![i as int], Seq::empty(), &id);
        &&& r is Real
        &&& value_valid(r)
        &&& value_to_number(r).x == affine::eval(out.ideal_at(i), old_at(s, &inp))
    } by {
        let lv = eval_node(s, s.math.nodes@, &inp, seq![i as int], Seq::empty(), &lhs);
        let rv = eval_node(s, s.math.nodes@, &inp, seq![i as int], Seq::empty(), &rhs);
        let nl = value_to_number(lv);
        let nr = value_to_number(rv);
        if op == BinaryOp::Mul {
            assert(nl.mag * nr.mag >= 0real && abs(nl.x * nr.x) <= nl.mag * nr.mag)
                by (nonlinear_arith)
                requires
                    nl.mag >= 0real && abs(nl.x) <= nl.mag,
                    nr.mag >= 0real && abs(nr.x) <= nr.mag,
            ;
        } else {
            assert(abs(nl.x + nr.x) <= nl.mag + nr.mag);
            assert(abs(nl.x - nr.x) <= nl.mag + nr.mag);
        }
    }
}

fn match_real(s: &OpSpec, id: ValueId, n: u64, depth: u32) -> (out: Option<SymSpec>)
    requires
        1 <= n <= 4294967296,
    ensures
        out is Some && static_vectors(s) && graph_ordered(s.math.nodes@) ==> {
            let spec = out->Some_0;
            &&& expr_sort(s, 1, Seq::empty(), &id) == Some(Sort::Real)
            &&& forall|i: u32, inp: InputState|
                (i as nat) < n && input_valid(s, &inp) ==> {
                    let r = #[trigger] eval_node(
                        s,
                        s.math.nodes@,
                        &inp,
                        seq![i as int],
                        Seq::empty(),
                        &id,
                    );
                    &&& r is Real
                    &&& value_valid(r)
                    &&& value_to_number(r).x == affine::eval(spec.ideal_at(i), old_at(s, &inp))
                }
        },
    decreases depth, 1nat,
{
    let nodes = &s.math.nodes;
    if depth == 0 || id.output != 0 || id.node as usize >= nodes.len() {
        return None;
    }
    match nodes[id.node as usize] {
        Expr::RealLit { real_val } => Some(
            SymSpec {
                variable: None,
                run: SymRun { last: 0, stride: 1, pair: None },
                scale: core_dy_zero(),
                bias: real_val,
            },
        ),
        Expr::Read { .. } => {
            let (cell, _) = match_read_indexed(s, id, n, 0, Ghost(Seq::empty()), false, depth)?;
            let one = core_dy_one();
            let zero = core_dy_zero();
            let out = SymSpec {
                variable: Some(cell),
                run: SymRun { last: 0, stride: 1, pair: None },
                scale: one,
                bias: zero,
            };
            proof {
                verimath_check::numerics::lemma_dy_zero_one_rat();
                reveal(affine::series);
                assert(real_dy(one) == 1real && real_dy(zero) == 0real) by {
                    assert(1real / 1real == 1real && 0real / 1real == 0real) by (nonlinear_arith);
                }
                if static_vectors(s) && graph_ordered(nodes@) {
                    assert forall|i: u32, inp: InputState|
                        (i as nat) < n && input_valid(s, &inp) implies {
                        let r = #[trigger] eval_node(
                            s,
                            nodes@,
                            &inp,
                            seq![i as int],
                            Seq::empty(),
                            &id,
                        );
                        &&& r is Real
                        &&& value_valid(r)
                        &&& value_to_number(r).x == affine::eval(out.ideal_at(i), old_at(s, &inp))
                    } by {
                        assert(affine::offset(cell.at(i), 0, 0) == cell.at(i));
                        assert(affine::offset(cell.at(i), 1, 0) == cell.at(i));
                    }
                }
            }
            Some(out)
        },
        Expr::Unary { unary_op: UnaryOp::Neg, arg } => {
            if arg.node >= id.node {
                return None;
            }
            let a = match_real(s, arg, n, depth - 1)?;
            let out = sym_spec_neg(a)?;
            proof {
                if static_vectors(s) && graph_ordered(nodes@) {
                    lemma_match_real_neg(s, id, arg, n, a, out);
                }
            }
            Some(out)
        },
        Expr::Binary { binary_op: BinaryOp::Add, lhs, rhs } => {
            if lhs.node >= id.node || rhs.node >= id.node {
                return None;
            }
            let a = match_real(s, lhs, n, depth - 1)?;
            let b = match_real(s, rhs, n, depth - 1)?;
            let out = sym_spec_add(a, b)?;
            proof {
                if static_vectors(s) && graph_ordered(nodes@) {
                    lemma_match_real_bin(s, id, BinaryOp::Add, lhs, rhs, n, a, b, out);
                }
            }
            Some(out)
        },
        Expr::Binary { binary_op: BinaryOp::Sub, lhs, rhs } => {
            if lhs.node >= id.node || rhs.node >= id.node {
                return None;
            }
            let a = match_real(s, lhs, n, depth - 1)?;
            let br = match_real(s, rhs, n, depth - 1)?;
            let b = sym_spec_neg(br)?;
            let out = sym_spec_add(a, b)?;
            proof {
                if static_vectors(s) && graph_ordered(nodes@) {
                    lemma_match_real_bin(s, id, BinaryOp::Sub, lhs, rhs, n, a, br, out);
                }
            }
            Some(out)
        },
        Expr::Binary { binary_op: BinaryOp::Mul, lhs, rhs } => {
            if lhs.node >= id.node || rhs.node >= id.node {
                return None;
            }
            let a = match_real(s, lhs, n, depth - 1)?;
            let b = match_real(s, rhs, n, depth - 1)?;
            let out = sym_spec_mul(a, b)?;
            proof {
                if static_vectors(s) && graph_ordered(nodes@) {
                    lemma_match_real_bin(s, id, BinaryOp::Mul, lhs, rhs, n, a, b, out);
                }
            }
            Some(out)
        },
        Expr::At { value, extent, index } => match_at(s, id, value, extent, index, n, depth),
        Expr::Reduce { kind: ReduceKind::Sum, lo, hi, body: rbody } => {
            match_reduce_sum(s, id, lo, hi, rbody, n, depth)
        },
        Expr::Fold { init, lo, hi, step } => match_fold_sum(s, id, init, lo, hi, step, n, depth),
        _ => None,
    }
}

fn sym_equivalent(expected: SymSpec, val: SymFloat) -> (ok: bool)
    ensures
        ok ==> forall|i: u32, at: spec_fn(Cell) -> real|
            #![trigger affine::eval(val.at(i).ideal, at)]
            affine::eval(expected.ideal_at(i), at) == affine::eval(val.at(i).ideal, at),
{
    if dy_exact::cmp(expected.bias, val.bias) != 0 {
        return false;
    }
    let sv = if expected.variable.is_some() && expected.scale.m != 0 {
        expected.variable
    } else {
        None
    };
    let vv = if val.variable.is_some() && val.scale.m != 0 {
        val.variable
    } else {
        None
    };
    let ok = match (sv, vv) {
        (None, None) => true,
        (Some(c), Some(d)) => {
            same_sym_cell(c, d) && same_sym_run(expected.run, val.run) && dy_exact::cmp(
                expected.scale,
                val.scale,
            ) == 0
        },
        _ => false,
    };
    proof {
        if ok {
            if expected.scale.m == 0 {
                verimath_check::model_proofs::opspec::value::lemma_dy_scale(expected.scale);
                assert(real_dy(expected.scale) == 0real) by (nonlinear_arith)
                    requires
                        expected.scale.m == 0,
                        real_dy(expected.scale) == expected.scale.m as real * two(
                            expected.scale.e as int,
                        ),
                ;
            }
            if val.scale.m == 0 {
                verimath_check::model_proofs::opspec::value::lemma_dy_scale(val.scale);
                assert(real_dy(val.scale) == 0real) by (nonlinear_arith)
                    requires
                        val.scale.m == 0,
                        real_dy(val.scale) == val.scale.m as real * two(val.scale.e as int),
                ;
            }
            assert forall|i: u32, at: spec_fn(Cell) -> real|
                #![trigger affine::eval(val.at(i).ideal, at)]
                affine::eval(expected.ideal_at(i), at) == affine::eval(val.at(i).ideal, at) by {
                if let Some(c) = expected.variable {
                    if expected.scale.m == 0 {
                        let ss = affine::series(
                            c.at(i),
                            expected.run.at(i),
                            expected.run.last as nat,
                            at,
                        );
                        assert(real_dy(expected.scale) * ss == 0real) by (nonlinear_arith)
                            requires
                                real_dy(expected.scale) == 0real,
                        ;
                    }
                }
                if let Some(d) = val.variable {
                    if val.scale.m == 0 {
                        let vs = affine::series(d.at(i), val.run.at(i), val.run.last as nat, at);
                        assert(real_dy(val.scale) * vs == 0real) by (nonlinear_arith)
                            requires
                                real_dy(val.scale) == 0real,
                        ;
                    }
                }
            }
        }
    }
    ok
}

/// Verify an output definition against a symbolic thread-parametric float value
/// in O(|OpSpec|) time independently of the grid size `n`.
pub fn check_sym(s: &OpSpec, target: u32, body: ValueId, val: SymFloat, n: u64) -> (ok: bool)
    ensures
        ok && static_vectors(s) && graph_ordered(s.math.nodes@) && numerics_well_formed(s) && 1 <= n
            <= 4294967296 ==> verified_sym(s, target, body, val, n),
{
    let t = target as usize;
    if n == 0 || n > 4294967296u64 || t >= s.domain.buffers.len() || t >= s.effects.access.len()
        || !matches!(s.effects.access[t], Access::Out | Access::InOut) {
        return false;
    }
    let decl = &s.domain.buffers[t];
    if !matches!(decl.dtype, Storage::F32 | Storage::Bf16) || decl.shape.len() != 1
        || !matches!(&decl.shape[0], Extent::Const { val: len } if *len == n) {
        return false;
    }
    if !matches!(s.numerics.mode, Mode::ExactAlgebraic) || !has_output(s, target, body) {
        return false;
    }
    let Some(TolerancePolicy::Bounded { abs_tol, .. }) = policy::policy_at(s, t) else {
        return false;
    };
    if !float::eligible(val.at_zero(), decl.dtype, abs_tol) {
        return false;
    }
    let Some(spec_expr) = match_real(s, body, n, 32) else {
        return false;
    };
    if !sym_equivalent(spec_expr, val) {
        return false;
    }
    proof {
        if static_vectors(s) && graph_ordered(s.math.nodes@) && numerics_well_formed(s) {
            assert(vector_buffer(&s.domain.buffers@[t as int]));
            assert(output_def_well_formed(s, target, &body));
            assert forall|i: u32, inp: InputState| (i as nat) < n && input_valid(s, &inp) implies {
                let r = #[trigger] eval_expr(s, &inp, seq![i as int], Seq::empty(), &body);
                &&& r is Real
                &&& reference_value_defined(decl.dtype, r)
                &&& value_to_number(r).x == affine::eval(val.at(i).ideal, old_at(s, &inp))
            } by {
                let r = eval_expr(s, &inp, seq![i as int], Seq::empty(), &body);
                assert(r is Real && value_valid(r));
                assert(reference_value_defined(decl.dtype, r)) by {
                    match decl.dtype {
                        Storage::F32 | Storage::Bf16 => {},
                        _ => {},
                    }
                }
                assert(affine::eval(spec_expr.ideal_at(i), old_at(s, &inp)) == affine::eval(
                    val.at(i).ideal,
                    old_at(s, &inp),
                ));
            }
        }
    }
    true
}

pub proof fn lemma_proved_sym(
    s: &OpSpec,
    target: u32,
    body: ValueId,
    val: SymFloat,
    n: u64,
    index: u32,
)
    requires
        verified_sym(s, target, body, val, n),
        (index as nat) < n,
    ensures
        proved(s, Cell { buffer: target, index }, body, val.at(index)),
{
    let d = buffer_dtype_at(s, target as int);
    let v = val.at(index);
    assert(v.error == val.error);
    assert forall|at: spec_fn(Cell) -> real, bits: int, ideal: Option<Cut>| #[trigger]
        float::stored(v, at, d, bits, ideal) implies d.castable(affine::eval(v.ideal, at)) && abs(
        d.decode(bits) - affine::eval(v.ideal, at),
    ) <= real_dy(
        match resolved_policy(s, target as int) {
            Some(TolerancePolicy::Bounded { abs_tol, .. }) => abs_tol,
            _ => CoreDy { m: 0, e: 0 },
        },
    ) by {
        if d == Storage::F32 {
            lemma_f32_range(bits);
            lemma_scale(103);
        } else {
            float::lemma_bf16_range(bits);
        }
    }
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;
    use verimath_model::CoreDy;

    const N: u64 = 1 << 32;
    const COORD: ValueId = ValueId { node: 1, output: 0 };
    const BODY: ValueId = ValueId { node: 3, output: 0 };

    fn contract() -> OpSpec {
        let buffer = || BufferDecl {
            dtype: Storage::F32,
            shape: vec![Extent::Const { val: N }],
            value_range: None,
            elem_invariant: None,
        };
        let zero = CoreDy { m: 0, e: 0 };
        OpSpec {
            domain: Domain {
                dims: vec![],
                scalars: vec![],
                constraints: vec![],
                buffers: vec![buffer(), buffer(), buffer()],
            },
            effects: Effects {
                access: vec![Access::In, Access::InOut, Access::Out],
                null_slot_protected: vec![false; 3],
            },
            math: Math {
                nodes: vec![
                    Expr::IntLit { int_val: 0 },
                    Expr::Coord { axis: 0 },
                    Expr::Read {
                        buf: 1,
                        index: COORD,
                    },
                    Expr::Read {
                        buf: 0,
                        index: COORD,
                    },
                ],
                outputs: vec![
                    OutputDef {
                        target: 1,
                        body: ValueId { node: 2, output: 0 },
                    },
                    OutputDef {
                        target: 2,
                        body: BODY,
                    },
                ],
            },
            numerics: Numerics {
                mode: Mode::ExactAlgebraic,
                min_acc_dtype: Storage::F32,
                require_finite: true,
                default_tolerance: Some(TolerancePolicy::Bounded {
                    abs_tol: zero,
                    rel_tol: zero,
                    scale: ToleranceScale::Exact,
                }),
                output_tolerance: vec![None; 3],
            },
        }
    }

    #[test]
    fn binds_both_ports_and_the_original_read() {
        let mut s = contract();
        assert!(check(&s, 2, BODY, 0, N));
        assert!(check(&s, 1, s.math.outputs[0].body, 1, N));
        assert!(!check(&s, 2, BODY, 1, N));
        assert!(!check(&s, 1, BODY, 0, N));
        s.effects.access[0] = Access::Out;
        assert!(!check(&s, 2, BODY, 0, N));
        s.effects.access[0] = Access::In;
        s.effects.access[2] = Access::In;
        assert!(!check(&s, 2, BODY, 0, N));
    }

    #[test]
    fn requires_the_coordinate_and_valid_projections() {
        let mut s = contract();
        s.math.outputs[1].body.output = 1;
        assert!(!check(&s, 2, s.math.outputs[1].body, 0, N));
        s.math.outputs[1].body = BODY;
        for index in [
            ValueId { node: 0, output: 0 },
            ValueId { output: 1, ..COORD },
        ] {
            s.math.nodes[BODY.node as usize] = Expr::Read { buf: 0, index };
            assert!(!check(&s, 2, BODY, 0, N));
        }
        s.math.nodes[BODY.node as usize] = Expr::Read {
            buf: 0,
            index: COORD,
        };
        s.math.nodes[COORD.node as usize] = Expr::Coord { axis: 1 };
        assert!(!check(&s, 2, BODY, 0, N));
    }

    #[test]
    fn both_declarations_fix_the_full_f32_domain() {
        assert!(!check(&contract(), 2, BODY, 0, N - 1));
        for b in [0, 2] {
            let mut s = contract();
            s.domain.buffers[b].shape[0] = Extent::Const { val: N - 1 };
            assert!(!check(&s, 2, BODY, 0, N));
            s.domain.buffers[b].shape[0] = Extent::Const { val: N };
            s.domain.buffers[b].dtype = Storage::Bf16;
            assert!(!check(&s, 2, BODY, 0, N));
        }
    }

    #[test]
    fn only_the_selected_bounded_policy_counts() {
        let mut s = contract();
        s.numerics.output_tolerance[1] = Some(TolerancePolicy::ExactBits);
        assert!(check(&s, 2, BODY, 0, N));
        s.numerics.output_tolerance[2] = Some(TolerancePolicy::ExactBits);
        assert!(!check(&s, 2, BODY, 0, N));
        s.numerics.output_tolerance.pop();
        assert!(!check(&s, 2, BODY, 0, N));
    }
}
