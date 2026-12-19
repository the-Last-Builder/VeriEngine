//! Machine-checked satisfiable examples and rejected counterexamples for the generic OpSpec
//! semantics. These are verified constructible examples and focused proof checks.
use crate::model_proofs::number as number_proofs;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use verimath_model::CoreDy;
use vstd::prelude::*;

use vstd::arithmetic::power::lemma_pow0;
use vstd::arithmetic::power2::{lemma2_to64, lemma_pow2, lemma_pow2_unfold, pow2};

verus! {

// Only the concrete witnesses choose table positions. Layouts follow the roots
// and accept any ordered table, including shared operands and unused nodes.
fn int_math(int_val: i64) -> (math: Math)
    ensures
        graph_ordered(math.nodes@),
        math.outputs@.len() == 1,
        math.outputs@[0].target == 0,
        node_at(math.nodes@, math.outputs@[0].body) == Some(Expr::IntLit { int_val }),
{
    Math {
        nodes: vec![Expr::IntLit { int_val }],
        outputs: vec![OutputDef { target: 0, body: ValueId { node: 0, output: 0 } }],
    }
}

pub open spec fn is_one_real_expr(nodes: Seq<Expr>, e: ValueId) -> bool {
    node_at(nodes, e) == Some(Expr::RealLit { real_val: CoreDy { m: 1, e: 0 } })
}

pub open spec fn is_cancel_one_expr(nodes: Seq<Expr>, e: ValueId) -> bool {
    match node_at(nodes, e) {
        Some(Expr::Binary { binary_op: BinaryOp::Sub, lhs, rhs }) => is_one_real_expr(nodes, lhs)
            && is_one_real_expr(nodes, rhs),
        _ => false,
    }
}

pub open spec fn cancel_layout(
    s: &OpSpec,
    abs_m: i128,
    rel_m: i128,
    scale: ToleranceScale,
) -> bool {
    let tol = TolerancePolicy::Bounded {
        abs_tol: CoreDy { m: abs_m, e: 0 },
        rel_tol: CoreDy { m: rel_m, e: 0 },
        scale,
    };
    &&& (abs_m == 0 || abs_m == 1)
    &&& (rel_m == 0 || rel_m == 1)
    &&& policy_well_formed(&tol)
    &&& s.domain.dims@.len() == 0
    &&& s.domain.scalars@.len() == 0
    &&& s.domain.constraints@.len() == 0
    &&& s.domain.buffers@.len() == 1
    &&& s.domain.buffers@[0].dtype == Storage::Ue8m0
    &&& s.domain.buffers@[0].shape@.len() == 1
    &&& s.domain.buffers@[0].shape@[0] == Extent::Const { val: 1 }
    &&& s.domain.buffers@[0].value_range is None
    &&& s.domain.buffers@[0].elem_invariant is None
    &&& s.effects.access@.len() == 1
    &&& s.effects.access@[0] == Access::Out
    &&& s.effects.null_slot_protected@.len() == 1
    &&& s.effects.null_slot_protected@[0] == false
    &&& s.math.outputs@.len() == 1
    &&& s.math.outputs@[0].target == 0
    &&& graph_ordered(s.math.nodes@)
    &&& is_cancel_one_expr(s.math.nodes@, s.math.outputs@[0].body)
    &&& s.numerics.mode == Mode::ExactAlgebraic
    &&& s.numerics.min_acc_dtype == Storage::F32
    &&& s.numerics.require_finite
    &&& s.numerics.default_tolerance == Some(tol)
    &&& s.numerics.output_tolerance@.len() == 1
    &&& s.numerics.output_tolerance@[0] is None
}

fn cancel_spec(abs_m: i128, rel_m: i128, scale: ToleranceScale) -> (s: OpSpec)
    requires
        abs_m == 0 || abs_m == 1,
        rel_m == 0 || rel_m == 1,
    ensures
        cancel_layout(&s, abs_m, rel_m, scale),
        well_formed(&s),
        spec_valid(&s),
{
    let tol = TolerancePolicy::Bounded {
        abs_tol: CoreDy { m: abs_m, e: 0 },
        rel_tol: CoreDy { m: rel_m, e: 0 },
        scale,
    };
    let s = OpSpec {
        domain: Domain {
            dims: vec![],
            scalars: vec![],
            buffers:
                vec![BufferDecl {
                dtype: Storage::Ue8m0,
                shape: vec![Extent::Const { val: 1 }],
                value_range: None,
                elem_invariant: None,
            }],
            constraints: vec![],
        },
        math: Math {
            nodes:
                vec![
                Expr::RealLit { real_val: CoreDy { m: 1, e: 0 } },
                Expr::Binary {
                    binary_op: BinaryOp::Sub,
                    lhs: ValueId { node: 0, output: 0 },
                    rhs: ValueId { node: 0, output: 0 },
                },
            ],
            outputs: vec![OutputDef { target: 0, body: ValueId { node: 1, output: 0 } }],
        },
        numerics: Numerics {
            mode: Mode::ExactAlgebraic,
            min_acc_dtype: Storage::F32,
            require_finite: true,
            default_tolerance: Some(tol),
            output_tolerance: vec![None],
        },
        effects: Effects { access: vec![Access::Out], null_slot_protected: vec![false] },
    };
    proof {
        lemma_real_dy_small();
        if abs_m == 0 {
            assert(real_dy(CoreDy { m: abs_m, e: 0 }) == 0real);
        } else {
            assert(abs_m == 1);
            assert(real_dy(CoreDy { m: abs_m, e: 0 }) == 1real);
        }
        if rel_m == 0 {
            assert(real_dy(CoreDy { m: rel_m, e: 0 }) == 0real);
        } else {
            assert(rel_m == 1);
            assert(real_dy(CoreDy { m: rel_m, e: 0 }) == 1real);
        }
        assert(graph_ordered(s.math.nodes@));
        assert(cancel_layout(&s, abs_m, rel_m, scale));
        lemma_cancel_spec_valid(&s, abs_m, rel_m, scale);
    }
    s
}

proof fn lemma_cancel_body_props(s: &OpSpec, inp: &InputState, p: Shape)
    requires
        is_cancel_one_expr(s.math.nodes@, s.math.outputs@[0].body),
    ensures
        expr_sort(s, 1, Seq::empty(), &s.math.outputs@[0].body) == Some(Sort::Real),
        eval_expr(s, inp, p, Seq::empty(), &s.math.outputs@[0].body) == Value::Real(
            Number { x: 0real, mag: 2real, valid: true },
        ),
{
    lemma_real_dy_small();
    reveal_with_fuel(expr_sort, 2);
    reveal_with_fuel(eval_node, 2);
    let nodes = s.math.nodes@;
    match node_at(nodes, s.math.outputs@[0].body) {
        Some(Expr::Binary { binary_op, lhs, rhs }) => {
            assert(binary_op == BinaryOp::Sub);
            assert(is_one_real_expr(nodes, lhs));
            assert(is_one_real_expr(nodes, rhs));
            assert(expr_sort(s, 1, Seq::empty(), &lhs) == Some(Sort::Real));
            assert(expr_sort(s, 1, Seq::empty(), &rhs) == Some(Sort::Real));
            assert(eval_expr(s, inp, p, Seq::empty(), &lhs) == Value::Real(
                Number { x: 1real, mag: 1real, valid: true },
            ));
            assert(eval_expr(s, inp, p, Seq::empty(), &rhs) == Value::Real(
                Number { x: 1real, mag: 1real, valid: true },
            ));
        },
        _ => {
            assert(false);
        },
    }
    assert(expr_sort(s, 1, Seq::empty(), &s.math.outputs@[0].body) == Some(Sort::Real));
    assert(eval_expr(s, inp, p, Seq::empty(), &s.math.outputs@[0].body) == Value::Real(
        Number { x: 0real, mag: 2real, valid: true },
    ));
}

proof fn lemma_cancel_one_shape(
    s: &OpSpec,
    inp: &InputState,
    abs_m: i128,
    rel_m: i128,
    scale: ToleranceScale,
)
    requires
        cancel_layout(s, abs_m, rel_m, scale),
    ensures
        buffer_shape(s, inp, 0) =~= seq![1int],
        positive(buffer_shape(s, inp, 0)),
{
    assert(s.domain.buffers@[0].shape@ == seq![Extent::Const { val: 1 }]);
    assert(buffer_shape(s, inp, 0) =~= seq![1int]);
    assert(positive(buffer_shape(s, inp, 0)));
}

proof fn lemma_cancel_spec_valid(s: &OpSpec, abs_m: i128, rel_m: i128, scale: ToleranceScale)
    requires
        cancel_layout(s, abs_m, rel_m, scale),
    ensures
        well_formed(s),
        spec_valid(s),
{
    let dummy = InputState {
        dims: |id: u32| 0int,
        scalar_bits: |id: u32| 0int,
        tensors: |id: u32| bit_tensor(Seq::empty(), true, |p: Shape| 0int),
    };
    // Structural facts are parameter-independent.
    lemma_cancel_well_formed(s, abs_m, rel_m, scale);
    // Input domain non-empty: only an Out buffer with constant shape [1].
    lemma_cancel_one_shape(s, &dummy, abs_m, rel_m, scale);
    assert(domain_assumptions(s, &dummy));
    assert(constraints_hold(s, &dummy));
    assert(input_domain_nonempty(s));
    assert(constraints_defined(s));
    assert forall|inp: InputState|
        domain_assumptions(s, &inp) && constraints_hold(s, &inp) implies outputs_defined(
        s,
        &inp,
    ) by {
        lemma_cancel_outputs_defined(s, &inp, abs_m, rel_m, scale);
    }
    assert(formula_defined(s));
    assert(spec_valid(s));
}

proof fn lemma_cancel_well_formed(s: &OpSpec, abs_m: i128, rel_m: i128, scale: ToleranceScale)
    requires
        cancel_layout(s, abs_m, rel_m, scale),
    ensures
        well_formed(s),
{
    lemma_cancel_domain_wf(s, abs_m, rel_m, scale);
    lemma_cancel_math_wf(s, abs_m, rel_m, scale);
    lemma_cancel_numerics_wf(s, abs_m, rel_m, scale);
    lemma_cancel_effects_wf(s, abs_m, rel_m, scale);
    assert(well_formed(s));
}

proof fn lemma_cancel_domain_wf(s: &OpSpec, abs_m: i128, rel_m: i128, scale: ToleranceScale)
    requires
        cancel_layout(s, abs_m, rel_m, scale),
    ensures
        domain_well_formed(s),
{
    assert(extent_well_formed(s.domain.dims@, Extent::Const { val: 1 }));
    assert(shape_well_formed(s.domain.dims@, s.domain.buffers@[0].shape@));
    assert(buffer_well_formed(s, 0));
    assert forall|bid: int|
        #![trigger s.domain.buffers@[bid]]
        0 <= bid < s.domain.buffers@.len() implies buffer_well_formed(s, bid) by {
        assert(bid == 0);
    }
    assert forall|id: int|
        #![trigger s.domain.dims@[id]]
        0 <= id < s.domain.dims@.len() implies dim_bound_well_formed(s.domain.dims@[id]) by {}
    assert forall|sid: int|
        #![trigger s.domain.scalars@[sid]]
        0 <= sid < s.domain.scalars@.len() implies scalar_well_formed(s, sid) by {}
    assert forall|ci: int|
        #![trigger s.domain.constraints@[ci]]
        0 <= ci < s.domain.constraints@.len() implies expr_sort(
        s,
        0,
        Seq::empty(),
        &s.domain.constraints@[ci],
    ) == Some(Sort::Bool) by {}
    assert(domain_well_formed(s));
}

proof fn lemma_cancel_math_wf(s: &OpSpec, abs_m: i128, rel_m: i128, scale: ToleranceScale)
    requires
        cancel_layout(s, abs_m, rel_m, scale),
    ensures
        math_well_formed(s),
{
    let dummy = InputState {
        dims: |id: u32| 0int,
        scalar_bits: |id: u32| 0int,
        tensors: |id: u32| bit_tensor(Seq::empty(), true, |p: Shape| 0int),
    };
    lemma_cancel_body_props(s, &dummy, seq![0int]);
    assert(output_def_well_formed(s, 0, &s.math.outputs@[0].body));
    assert forall|oi: int|
        #![trigger s.math.outputs@[oi]]
        0 <= oi < s.math.outputs@.len() implies output_def_well_formed(
        s,
        s.math.outputs@[oi].target,
        &s.math.outputs@[oi].body,
    ) by {
        assert(oi == 0);
    }
    assert forall|oi: int, oj: int|
        #![trigger s.math.outputs@[oi], s.math.outputs@[oj]]
        0 <= oi < s.math.outputs@.len() && 0 <= oj < s.math.outputs@.len() && oi
            != oj implies s.math.outputs@[oi].target != s.math.outputs@[oj].target by {}
    assert forall|bid: int|
        #![trigger s.domain.buffers@[bid]]
        0 <= bid < s.domain.buffers@.len() implies match access_at(s, bid) {
        Some(Access::Out) | Some(Access::InOut) => exists|oi: int|
            0 <= oi < s.math.outputs@.len() && s.math.outputs@[oi].target == bid,
        Some(Access::In) => true,
        None => false,
    } by {
        assert(bid == 0);
        assert(exists|oi: int|
            0 <= oi < s.math.outputs@.len() && s.math.outputs@[oi].target == bid);
    }
    assert(math_well_formed(s));
}

proof fn lemma_cancel_numerics_wf(s: &OpSpec, abs_m: i128, rel_m: i128, scale: ToleranceScale)
    requires
        cancel_layout(s, abs_m, rel_m, scale),
    ensures
        numerics_well_formed(s),
{
    assert(s.numerics.output_tolerance@[0] is None);
    assert(policy_allowed_for_output(
        Mode::ExactAlgebraic,
        Storage::Ue8m0,
        &match s.numerics.default_tolerance {
            Some(p) => p,
            None => TolerancePolicy::ExactBits,
        },
    ));
    assert forall|bid: int|
        #![trigger s.domain.buffers@[bid], s.numerics.output_tolerance@[bid]]
        0 <= bid < s.domain.buffers@.len() implies {
        let b = &s.domain.buffers@[bid];
        match access_at(s, bid) {
            Some(Access::In) => s.numerics.output_tolerance@[bid] is None,
            Some(Access::Out) | Some(Access::InOut) => {
                match s.numerics.output_tolerance@[bid] {
                    Some(p) => policy_well_formed(&p) && policy_allowed_for_output(
                        s.numerics.mode,
                        b.dtype,
                        &p,
                    ),
                    None => match s.numerics.default_tolerance {
                        Some(p) => policy_allowed_for_output(s.numerics.mode, b.dtype, &p),
                        None => false,
                    },
                }
            },
            None => false,
        }
    } by {
        assert(bid == 0);
        match s.numerics.default_tolerance {
            Some(p) => {
                assert(policy_allowed_for_output(Mode::ExactAlgebraic, Storage::Ue8m0, &p));
            },
            None => assert(false),
        }
    }
    assert(numerics_well_formed(s));
}

proof fn lemma_cancel_effects_wf(s: &OpSpec, abs_m: i128, rel_m: i128, scale: ToleranceScale)
    requires
        cancel_layout(s, abs_m, rel_m, scale),
    ensures
        effects_well_formed(s),
{
    assert forall|bid: int|
        #![trigger s.domain.buffers@[bid], s.effects.null_slot_protected@[bid]]
        0 <= bid < s.domain.buffers@.len() implies {
        let b = &s.domain.buffers@[bid];
        match access_at(s, bid) {
            Some(acc) => !null_slot_protected_at(s, bid) || (b.shape@.len() > 0
                && !matches!(
                    acc,
                    Access::In,
                )),
            None => false,
        }
    } by {
        assert(bid == 0);
    }
    assert(effects_well_formed(s));
}

proof fn lemma_cancel_outputs_defined(
    s: &OpSpec,
    inp: &InputState,
    abs_m: i128,
    rel_m: i128,
    scale: ToleranceScale,
)
    requires
        cancel_layout(s, abs_m, rel_m, scale),
    ensures
        outputs_defined(s, inp),
{
    lemma_cancel_one_shape(s, inp, abs_m, rel_m, scale);
    lemma_cancel_body_props(s, inp, seq![0int]);
    lemma_real_dy_small();
    assert(reference_value_defined(
        Storage::Ue8m0,
        Value::Real(Number { x: 0real, mag: 2real, valid: true }),
    ));
    assert(positive(buffer_shape(s, inp, 0)));
    assert forall|p: Shape| inside(buffer_shape(s, inp, 0), p) implies reference_value_defined(
        Storage::Ue8m0,
        eval_expr(s, inp, p, Seq::empty(), &s.math.outputs@[0].body),
    ) by {
        lemma_cancel_body_props(s, inp, p);
    }
    assert forall|oi: int| #![trigger s.math.outputs@[oi]] 0 <= oi < s.math.outputs@.len() implies {
        let o = s.math.outputs@[oi];
        if 0 <= o.target < s.domain.buffers@.len() {
            let b = &s.domain.buffers@[o.target as int];
            let sh = buffer_shape(s, inp, o.target as int);
            positive(sh) && forall|p: Shape|
                inside(sh, p) ==> reference_value_defined(
                    b.dtype,
                    eval_expr(s, inp, p, Seq::empty(), &o.body),
                )
        } else {
            false
        }
    } by {
        assert(oi == 0);
    }
}

proof fn lemma_cancel_coord_zero_inside(s: &OpSpec, inp: &InputState)
    requires
        cancel_layout(s, 0, 0, ToleranceScale::Exact),
    ensures
        inside(buffer_shape(s, inp, 0), seq![0int]),
        !protected_location(s, 0, seq![0int]),
{
    lemma_cancel_one_shape(s, inp, 0, 0, ToleranceScale::Exact);
    assert(inside(seq![1int], seq![0int]));
}

proof fn lemma_cancel_effects(
    s: &OpSpec,
    inp: &InputState,
    exec: &Execution,
    abs_m: i128,
    rel_m: i128,
    scale: ToleranceScale,
)
    requires
        cancel_layout(s, abs_m, rel_m, scale),
        forall|id: u32, coords: Shape|
            #![trigger (exec.writes)(id, coords)]
            (exec.writes)(id, coords) == (if id == 0u32 && coords.len() == 1 && coords[0] == 0 {
                1nat
            } else {
                0nat
            }),
    ensures
        effects_satisfied(s, inp, exec),
{
    lemma_cancel_one_shape(s, inp, abs_m, rel_m, scale);
    assert(access_at(s, 0) == Some(Access::Out));
    assert(null_slot_protected_at(s, 0) == false);
    assert forall|bi: u32, coords: Shape|
        #![trigger (exec.writes)(bi, coords)]
        {
            let w = (exec.writes)(bi, coords);
            if (bi as int) < s.domain.buffers@.len() {
                let sh = buffer_shape(s, inp, bi as int);
                if inside(sh, coords) {
                    match access_at(s, bi as int) {
                        Some(Access::In) => w == 0nat && (exec.bits)(bi, coords) == old_bits(
                            inp,
                            bi as int,
                            coords,
                        ),
                        Some(Access::Out) => if null_slot_protected_at(s, bi as int) && coords.len()
                            > 0 && coords[0] == 0 {
                            w == 0nat
                        } else {
                            w == 1nat
                        },
                        Some(Access::InOut) => if null_slot_protected_at(s, bi as int)
                            && coords.len() > 0 && coords[0] == 0 {
                            w == 0nat && (exec.bits)(bi, coords) == old_bits(inp, bi as int, coords)
                        } else {
                            w == 1nat
                        },
                        None => false,
                    }
                } else {
                    w == 0nat
                }
            } else {
                w == 0nat
            }
        } by {
        if bi == 0u32 {
            assert(buffer_shape(s, inp, 0) == seq![1int]);
            if inside(buffer_shape(s, inp, 0), coords) {
                assert(coords.len() == 1 && coords[0] == 0);
                assert((exec.writes)(0u32, coords) == 1nat);
            } else {
                assert((exec.writes)(0u32, coords) == 0nat);
            }
        } else {
            assert((bi as int) >= s.domain.buffers@.len());
            assert((exec.writes)(bi, coords) == 0nat);
        }
    }
}

proof fn lemma_cancel_value_ok(
    s: &OpSpec,
    inp: &InputState,
    exec: &Execution,
    abs_m: i128,
    rel_m: i128,
    scale: ToleranceScale,
    p: Shape,
)
    requires
        cancel_layout(s, abs_m, rel_m, scale),
        inside(buffer_shape(s, inp, 0), p),
        !protected_location(s, 0, p),
        (exec.bits)(0u32, p) == 127,
        abs_m >= 0,
        rel_m >= 0,
        abs_m <= 1,
        rel_m <= 1,
        abs_m + rel_m * (if scale == ToleranceScale::Magnitude {
            2i128
        } else {
            0i128
        }) >= 1i128,
    ensures
        output_value_ok(s, inp, exec, 0, p, &s.math.outputs@[0].body),
{
    lemma_cancel_body_props(s, inp, p);
    lemma_ue8m0_decode();
    lemma_real_dy_small();
    assert(eval_expr(s, inp, p, Seq::empty(), &s.math.outputs@[0].body) == Value::Real(
        Number { x: 0real, mag: 2real, valid: true },
    ));
    assert(resolved_policy(s, 0) == Some(
        TolerancePolicy::Bounded {
            abs_tol: CoreDy { m: abs_m, e: 0 },
            rel_tol: CoreDy { m: rel_m, e: 0 },
            scale,
        },
    ));
    if abs_m == 0 {
        assert(real_dy(CoreDy { m: abs_m, e: 0 }) == 0real);
    } else {
        assert(abs_m == 1);
        assert(real_dy(CoreDy { m: abs_m, e: 0 }) == 1real);
    }
    if rel_m == 0 {
        assert(real_dy(CoreDy { m: rel_m, e: 0 }) == 0real);
    } else {
        assert(rel_m == 1);
        assert(real_dy(CoreDy { m: rel_m, e: 0 }) == 1real);
    }
    assert(Storage::Ue8m0.finite(127));
    assert(Storage::Ue8m0.decode(127) == 1real);
    assert(reference_finite_storable(
        Storage::Ue8m0,
        Value::Real(Number { x: 0real, mag: 2real, valid: true }),
    ));
    if scale == ToleranceScale::Magnitude {
        assert(abs(1real - 0real) <= real_dy(CoreDy { m: abs_m, e: 0 }) + real_dy(
            CoreDy { m: rel_m, e: 0 },
        ) * 2real);
    } else {
        assert(abs(1real - 0real) <= real_dy(CoreDy { m: abs_m, e: 0 }) + real_dy(
            CoreDy { m: rel_m, e: 0 },
        ) * 0real);
    }
    assert(tolerance_holds(
        &TolerancePolicy::Bounded {
            abs_tol: CoreDy { m: abs_m, e: 0 },
            rel_tol: CoreDy { m: rel_m, e: 0 },
            scale,
        },
        1real,
        Number { x: 0real, mag: 2real, valid: true },
    ));
    assert(output_value_ok(s, inp, exec, 0, p, &s.math.outputs@[0].body));
}

proof fn lemma_cancel_outputs_ok(
    s: &OpSpec,
    inp: &InputState,
    exec: &Execution,
    abs_m: i128,
    rel_m: i128,
    scale: ToleranceScale,
)
    requires
        cancel_layout(s, abs_m, rel_m, scale),
        forall|id: u32, coords: Shape|
            #![trigger (exec.bits)(id, coords)]
            (exec.bits)(id, coords) == 127,
        abs_m >= 0,
        rel_m >= 0,
        abs_m <= 1,
        rel_m <= 1,
        abs_m + rel_m * (if scale == ToleranceScale::Magnitude {
            2i128
        } else {
            0i128
        }) >= 1i128,
    ensures
        outputs_numeric_satisfied(s, inp, exec),
{
    lemma_cancel_one_shape(s, inp, abs_m, rel_m, scale);
    assert forall|oi: int| #![trigger s.math.outputs@[oi]] 0 <= oi < s.math.outputs@.len() implies {
        let o = s.math.outputs@[oi];
        if 0 <= o.target < s.domain.buffers@.len() {
            let sh = buffer_shape(s, inp, o.target as int);
            forall|p: Shape|
                inside(sh, p) ==> output_value_ok(s, inp, exec, o.target as int, p, &o.body)
        } else {
            false
        }
    } by {
        assert(oi == 0);
        assert forall|p: Shape| inside(buffer_shape(s, inp, 0), p) implies output_value_ok(
            s,
            inp,
            exec,
            0,
            p,
            &s.math.outputs@[0].body,
        ) by {
            assert(!protected_location(s, 0, p));
            lemma_cancel_value_ok(s, inp, exec, abs_m, rel_m, scale, p);
        }
    }
}

proof fn lemma_cancel_value_fails(
    s: &OpSpec,
    inp: &InputState,
    exec: &Execution,
    abs_m: i128,
    rel_m: i128,
    scale: ToleranceScale,
)
    requires
        cancel_layout(s, abs_m, rel_m, scale),
        (exec.bits)(0u32, seq![0int]) == 127,
        abs_m == 0,
        rel_m == 0 || (rel_m == 1 && scale == ToleranceScale::Exact),
    ensures
        !output_value_ok(s, inp, exec, 0, seq![0int], &s.math.outputs@[0].body),
        !outputs_numeric_satisfied(s, inp, exec),
{
    lemma_cancel_one_shape(s, inp, abs_m, rel_m, scale);
    assert(buffer_shape(s, inp, 0) == seq![1int]);
    assert(inside(buffer_shape(s, inp, 0), seq![0int]));
    assert(!protected_location(s, 0, seq![0int]));
    lemma_cancel_body_props(s, inp, seq![0int]);
    lemma_ue8m0_decode();
    lemma_real_dy_small();
    assert(eval_expr(s, inp, seq![0int], Seq::empty(), &s.math.outputs@[0].body) == Value::Real(
        Number { x: 0real, mag: 2real, valid: true },
    ));
    assert(resolved_policy(s, 0) == Some(
        TolerancePolicy::Bounded {
            abs_tol: CoreDy { m: abs_m, e: 0 },
            rel_tol: CoreDy { m: rel_m, e: 0 },
            scale,
        },
    ));
    assert(real_dy(CoreDy { m: abs_m, e: 0 }) == 0real);
    if rel_m == 0 {
        assert(real_dy(CoreDy { m: rel_m, e: 0 }) == 0real);
    } else {
        assert(real_dy(CoreDy { m: rel_m, e: 0 }) == 1real);
    }
    assert(!tolerance_holds(
        &TolerancePolicy::Bounded {
            abs_tol: CoreDy { m: abs_m, e: 0 },
            rel_tol: CoreDy { m: rel_m, e: 0 },
            scale,
        },
        1real,
        Number { x: 0real, mag: 2real, valid: true },
    ));
    assert(!output_value_ok(s, inp, exec, 0, seq![0int], &s.math.outputs@[0].body));
    if outputs_numeric_satisfied(s, inp, exec) {
        assert(0 <= 0 && 0 < s.math.outputs@.len());
        assert(s.math.outputs@[0].target == 0);
        assert(inside(buffer_shape(s, inp, 0), seq![0int]));
        assert(output_value_ok(s, inp, exec, 0, seq![0int], &s.math.outputs@[0].body));
        assert(false);
    }
    assert(!outputs_numeric_satisfied(s, inp, exec));
}

pub open spec fn multi_layout(s: &OpSpec) -> bool {
    &&& s.domain.dims@.len() == 0
    &&& s.domain.scalars@.len() == 0
    &&& s.domain.constraints@.len() == 0
    &&& s.domain.buffers@.len() == 4
    &&& s.domain.buffers@[0].dtype == Storage::U8
    &&& s.domain.buffers@[0].shape@ == seq![Extent::Const { val: 1 }]
    &&& s.domain.buffers@[0].value_range is None
    &&& s.domain.buffers@[0].elem_invariant is None
    &&& s.domain.buffers@[1].dtype == Storage::U8
    &&& s.domain.buffers@[1].shape@ == seq![Extent::Const { val: 2 }]
    &&& s.domain.buffers@[1].value_range is None
    &&& s.domain.buffers@[1].elem_invariant is None
    &&& s.domain.buffers@[2].dtype == Storage::U8
    &&& s.domain.buffers@[2].shape@ == seq![Extent::Const { val: 1 }]
    &&& s.domain.buffers@[2].value_range is None
    &&& s.domain.buffers@[2].elem_invariant is None
    &&& s.domain.buffers@[3].dtype == Storage::U8
    &&& s.domain.buffers@[3].shape@ == seq![Extent::Const { val: 1 }]
    &&& s.domain.buffers@[3].value_range is None
    &&& s.domain.buffers@[3].elem_invariant is None
    &&& s.effects.access@.len() == 4
    &&& s.effects.access@[0] == Access::In
    &&& s.effects.access@[1] == Access::InOut
    &&& s.effects.access@[2] == Access::Out
    &&& s.effects.access@[3] == Access::InOut
    &&& s.effects.null_slot_protected@.len() == 4
    &&& s.effects.null_slot_protected@[0] == false
    &&& s.effects.null_slot_protected@[1] == true
    &&& s.effects.null_slot_protected@[2] == false
    &&& s.effects.null_slot_protected@[3] == false
    &&& s.math.outputs@.len() == 3
    &&& s.math.outputs@[0].target == 1
    &&& graph_ordered(s.math.nodes@)
    &&& node_at(s.math.nodes@, s.math.outputs@[0].body) == Some(Expr::IntLit { int_val: 5 })
    &&& s.math.outputs@[1].target == 2
    &&& node_at(s.math.nodes@, s.math.outputs@[1].body) == Some(Expr::IntLit { int_val: 7 })
    &&& s.math.outputs@[2].target == 3
    &&& node_at(s.math.nodes@, s.math.outputs@[2].body) == Some(Expr::IntLit { int_val: 9 })
    &&& s.numerics.mode == Mode::ExactAlgebraic
    &&& s.numerics.min_acc_dtype == Storage::F32
    &&& s.numerics.require_finite
    &&& match s.numerics.default_tolerance {
        Some(TolerancePolicy::ExactBits) => true,
        _ => false,
    }
    &&& s.numerics.output_tolerance@.len() == 4
    &&& s.numerics.output_tolerance@[0] is None
    &&& s.numerics.output_tolerance@[1] is None
    &&& s.numerics.output_tolerance@[2] is None
    &&& s.numerics.output_tolerance@[3] is None
}

fn multi_spec() -> (s: OpSpec)
    ensures
        multi_layout(&s),
        well_formed(&s),
        spec_valid(&s),
{
    let s = OpSpec {
        domain: Domain {
            dims: vec![],
            scalars: vec![],
            buffers:
                vec![
                BufferDecl {
                    dtype: Storage::U8,
                    shape: vec![Extent::Const { val: 1 }],
                    value_range: None,
                    elem_invariant: None,
                },
                BufferDecl {
                    dtype: Storage::U8,
                    shape: vec![Extent::Const { val: 2 }],
                    value_range: None,
                    elem_invariant: None,
                },
                BufferDecl {
                    dtype: Storage::U8,
                    shape: vec![Extent::Const { val: 1 }],
                    value_range: None,
                    elem_invariant: None,
                },
                BufferDecl {
                    dtype: Storage::U8,
                    shape: vec![Extent::Const { val: 1 }],
                    value_range: None,
                    elem_invariant: None,
                },
            ],
            constraints: vec![],
        },
        math: Math {
            nodes:
                vec![
                Expr::IntLit { int_val: 5 },
                Expr::IntLit { int_val: 7 },
                Expr::IntLit { int_val: 9 },
            ],
            outputs:
                vec![
                OutputDef { target: 1, body: ValueId { node: 0, output: 0 } },
                OutputDef { target: 2, body: ValueId { node: 1, output: 0 } },
                OutputDef { target: 3, body: ValueId { node: 2, output: 0 } },
            ],
        },
        numerics: Numerics {
            mode: Mode::ExactAlgebraic,
            min_acc_dtype: Storage::F32,
            require_finite: true,
            default_tolerance: Some(TolerancePolicy::ExactBits),
            output_tolerance: vec![None, None, None, None],
        },
        effects: Effects {
            access: vec![Access::In, Access::InOut, Access::Out, Access::InOut],
            null_slot_protected: vec![false, true, false, false],
        },
    };
    proof {
        assert(s.domain.buffers@.len() == 4);
        assert(s.domain.buffers@[0].shape@ == seq![Extent::Const { val: 1 }]);
        assert(s.domain.buffers@[1].shape@ == seq![Extent::Const { val: 2 }]);
        assert(s.domain.buffers@[2].shape@ == seq![Extent::Const { val: 1 }]);
        assert(s.domain.buffers@[3].shape@ == seq![Extent::Const { val: 1 }]);
        assert(s.effects.access@.len() == 4);
        assert(s.effects.access@[0] == Access::In);
        assert(s.effects.access@[1] == Access::InOut);
        assert(s.effects.access@[2] == Access::Out);
        assert(s.effects.access@[3] == Access::InOut);
        assert(s.effects.null_slot_protected@[1] == true);
        assert(s.math.outputs@.len() == 3);
        assert(s.math.outputs@[0].target == 1);
        assert(s.math.outputs@[1].target == 2);
        assert(s.math.outputs@[2].target == 3);
        assert(graph_ordered(s.math.nodes@));
        assert(node_at(s.math.nodes@, s.math.outputs@[0].body) == Some(
            Expr::IntLit { int_val: 5 },
        ));
        assert(node_at(s.math.nodes@, s.math.outputs@[1].body) == Some(
            Expr::IntLit { int_val: 7 },
        ));
        assert(node_at(s.math.nodes@, s.math.outputs@[2].body) == Some(
            Expr::IntLit { int_val: 9 },
        ));
        assert(s.numerics.output_tolerance@.len() == 4);
        assert(multi_layout(&s));
        lemma_pow2_small();
        lemma_multi_spec_valid(&s);
    }
    s
}

proof fn lemma_multi_shapes(s: &OpSpec, inp: &InputState)
    requires
        multi_layout(s),
    ensures
        buffer_shape(s, inp, 0) =~= seq![1int],
        buffer_shape(s, inp, 1) =~= seq![2int],
        buffer_shape(s, inp, 2) =~= seq![1int],
        buffer_shape(s, inp, 3) =~= seq![1int],
        positive(buffer_shape(s, inp, 0)),
        positive(buffer_shape(s, inp, 1)),
        positive(buffer_shape(s, inp, 2)),
        positive(buffer_shape(s, inp, 3)),
{
    assert(buffer_shape(s, inp, 0) =~= seq![1int]);
    assert(buffer_shape(s, inp, 1) =~= seq![2int]);
    assert(buffer_shape(s, inp, 2) =~= seq![1int]);
    assert(buffer_shape(s, inp, 3) =~= seq![1int]);
}

proof fn lemma_multi_domain_wf(s: &OpSpec)
    requires
        multi_layout(s),
    ensures
        domain_well_formed(s),
{
    assert forall|bid: int|
        #![trigger s.domain.buffers@[bid]]
        0 <= bid < s.domain.buffers@.len() implies buffer_well_formed(s, bid) by {
        if bid == 0 {
            assert(extent_well_formed(s.domain.dims@, Extent::Const { val: 1 }));
            assert(shape_well_formed(s.domain.dims@, s.domain.buffers@[0].shape@));
        } else if bid == 1 {
            assert(extent_well_formed(s.domain.dims@, Extent::Const { val: 2 }));
            assert(shape_well_formed(s.domain.dims@, s.domain.buffers@[1].shape@));
        } else if bid == 2 {
            assert(extent_well_formed(s.domain.dims@, Extent::Const { val: 1 }));
            assert(shape_well_formed(s.domain.dims@, s.domain.buffers@[2].shape@));
        } else {
            assert(bid == 3);
            assert(extent_well_formed(s.domain.dims@, Extent::Const { val: 1 }));
            assert(shape_well_formed(s.domain.dims@, s.domain.buffers@[3].shape@));
        }
    }
    assert forall|id: int|
        #![trigger s.domain.dims@[id]]
        0 <= id < s.domain.dims@.len() implies dim_bound_well_formed(s.domain.dims@[id]) by {}
    assert forall|sid: int|
        #![trigger s.domain.scalars@[sid]]
        0 <= sid < s.domain.scalars@.len() implies scalar_well_formed(s, sid) by {}
    assert forall|ci: int|
        #![trigger s.domain.constraints@[ci]]
        0 <= ci < s.domain.constraints@.len() implies expr_sort(
        s,
        0,
        Seq::empty(),
        &s.domain.constraints@[ci],
    ) == Some(Sort::Bool) by {}
    assert(domain_well_formed(s));
}

proof fn lemma_multi_math_wf(s: &OpSpec)
    requires
        multi_layout(s),
    ensures
        math_well_formed(s),
{
    reveal_with_fuel(expr_sort, 2);
    assert(expr_sort(s, 1, Seq::empty(), &s.math.outputs@[0].body) == Some(Sort::Int));
    assert(expr_sort(s, 1, Seq::empty(), &s.math.outputs@[1].body) == Some(Sort::Int));
    assert(expr_sort(s, 2, Seq::empty(), &s.math.outputs@[2].body) == Some(Sort::Int));
    assert(output_def_well_formed(s, 1, &s.math.outputs@[0].body));
    assert(output_def_well_formed(s, 2, &s.math.outputs@[1].body));
    assert(output_def_well_formed(s, 3, &s.math.outputs@[2].body));
    assert forall|oi: int|
        #![trigger s.math.outputs@[oi]]
        0 <= oi < s.math.outputs@.len() implies output_def_well_formed(
        s,
        s.math.outputs@[oi].target,
        &s.math.outputs@[oi].body,
    ) by {
        if oi == 0 {
        } else if oi == 1 {
        } else {
            assert(oi == 2);
        }
    }
    assert forall|oi: int, oj: int|
        #![trigger s.math.outputs@[oi], s.math.outputs@[oj]]
        0 <= oi < s.math.outputs@.len() && 0 <= oj < s.math.outputs@.len() && oi
            != oj implies s.math.outputs@[oi].target != s.math.outputs@[oj].target by {}
    assert forall|bid: int|
        #![trigger s.domain.buffers@[bid]]
        0 <= bid < s.domain.buffers@.len() implies match access_at(s, bid) {
        Some(Access::Out) | Some(Access::InOut) => exists|oi: int|
            0 <= oi < s.math.outputs@.len() && s.math.outputs@[oi].target == bid,
        Some(Access::In) => true,
        None => false,
    } by {
        if bid == 0 {
        } else if bid == 1 {
            assert(exists|oi: int|
                0 <= oi < s.math.outputs@.len() && s.math.outputs@[oi].target == bid);
        } else if bid == 2 {
            assert(exists|oi: int|
                0 <= oi < s.math.outputs@.len() && s.math.outputs@[oi].target == bid);
        } else {
            assert(bid == 3);
            assert(exists|oi: int|
                0 <= oi < s.math.outputs@.len() && s.math.outputs@[oi].target == bid);
        }
    }
    assert(math_well_formed(s));
}

proof fn lemma_multi_numerics_wf(s: &OpSpec)
    requires
        multi_layout(s),
    ensures
        numerics_well_formed(s),
{
    assert forall|bid: int|
        #![trigger s.domain.buffers@[bid], s.numerics.output_tolerance@[bid]]
        0 <= bid < s.domain.buffers@.len() implies {
        let b = &s.domain.buffers@[bid];
        match access_at(s, bid) {
            Some(Access::In) => s.numerics.output_tolerance@[bid] is None,
            Some(Access::Out) | Some(Access::InOut) => {
                match s.numerics.output_tolerance@[bid] {
                    Some(p) => policy_well_formed(&p) && policy_allowed_for_output(
                        s.numerics.mode,
                        b.dtype,
                        &p,
                    ),
                    None => match s.numerics.default_tolerance {
                        Some(p) => policy_allowed_for_output(s.numerics.mode, b.dtype, &p),
                        None => false,
                    },
                }
            },
            None => false,
        }
    } by {
        if bid == 0 {
        } else if bid == 1 {
            assert(policy_allowed_for_output(
                Mode::ExactAlgebraic,
                Storage::U8,
                &TolerancePolicy::ExactBits,
            ));
        } else if bid == 2 {
            assert(policy_allowed_for_output(
                Mode::ExactAlgebraic,
                Storage::U8,
                &TolerancePolicy::ExactBits,
            ));
        } else {
            assert(bid == 3);
            assert(policy_allowed_for_output(
                Mode::ExactAlgebraic,
                Storage::U8,
                &TolerancePolicy::ExactBits,
            ));
        }
    }
    assert(numerics_well_formed(s));
}

proof fn lemma_multi_effects_wf(s: &OpSpec)
    requires
        multi_layout(s),
    ensures
        effects_well_formed(s),
{
    assert forall|bid: int|
        #![trigger s.domain.buffers@[bid], s.effects.null_slot_protected@[bid]]
        0 <= bid < s.domain.buffers@.len() implies {
        let b = &s.domain.buffers@[bid];
        match access_at(s, bid) {
            Some(acc) => !null_slot_protected_at(s, bid) || (b.shape@.len() > 0
                && !matches!(
                    acc,
                    Access::In,
                )),
            None => false,
        }
    } by {
        if bid == 1 {
            assert(s.effects.access@[1] == Access::InOut);
        }
    }
    assert(effects_well_formed(s));
}

proof fn lemma_multi_wf(s: &OpSpec)
    requires
        multi_layout(s),
    ensures
        well_formed(s),
{
    lemma_multi_domain_wf(s);
    lemma_multi_math_wf(s);
    lemma_multi_numerics_wf(s);
    lemma_multi_effects_wf(s);
    assert(well_formed(s));
}

proof fn lemma_multi_outputs_defined(s: &OpSpec, inp: &InputState)
    requires
        multi_layout(s),
        domain_assumptions(s, inp),
    ensures
        outputs_defined(s, inp),
{
    lemma_multi_shapes(s, inp);
    reveal_with_fuel(eval_node, 2);
    assert(eval_expr(s, inp, seq![0int], Seq::empty(), &s.math.outputs@[0].body) == Value::Int(5));
    assert(eval_expr(s, inp, seq![0int], Seq::empty(), &s.math.outputs@[1].body) == Value::Int(7));
    assert(eval_expr(s, inp, seq![0int], Seq::empty(), &s.math.outputs@[2].body) == Value::Int(9));
    assert(reference_value_defined(Storage::U8, Value::Int(5)));
    assert(reference_value_defined(Storage::U8, Value::Int(7)));
    assert(reference_value_defined(Storage::U8, Value::Int(9)));
    assert(buffer_input_ok(s, inp, 1));
    assert(buffer_input_ok(s, inp, 2));
    assert(buffer_input_ok(s, inp, 3));
    assert(positive(buffer_shape(s, inp, 1)));
    assert(positive(buffer_shape(s, inp, 2)));
    assert(positive(buffer_shape(s, inp, 3)));
    assert forall|p: Shape| inside(buffer_shape(s, inp, 1), p) implies reference_value_defined(
        Storage::U8,
        eval_expr(s, inp, p, Seq::empty(), &s.math.outputs@[0].body),
    ) by {}
    assert forall|p: Shape| inside(buffer_shape(s, inp, 2), p) implies reference_value_defined(
        Storage::U8,
        eval_expr(s, inp, p, Seq::empty(), &s.math.outputs@[1].body),
    ) by {}
    assert forall|p: Shape| inside(buffer_shape(s, inp, 3), p) implies reference_value_defined(
        Storage::U8,
        eval_expr(s, inp, p, Seq::empty(), &s.math.outputs@[2].body),
    ) by {}
    assert forall|oi: int| #![trigger s.math.outputs@[oi]] 0 <= oi < s.math.outputs@.len() implies {
        let o = s.math.outputs@[oi];
        if 0 <= o.target < s.domain.buffers@.len() {
            let b = &s.domain.buffers@[o.target as int];
            let sh = buffer_shape(s, inp, o.target as int);
            positive(sh) && forall|p: Shape|
                inside(sh, p) ==> reference_value_defined(
                    b.dtype,
                    eval_expr(s, inp, p, Seq::empty(), &o.body),
                )
        } else {
            false
        }
    } by {
        if oi == 0 {
        } else if oi == 1 {
        } else {
            assert(oi == 2);
        }
    }
}

proof fn lemma_multi_spec_valid(s: &OpSpec)
    requires
        multi_layout(s),
    ensures
        well_formed(s),
        spec_valid(s),
{
    lemma_multi_wf(s);
    lemma_pow2_small();
    let inp = InputState {
        dims: |id: u32| 0int,
        scalar_bits: |id: u32| 0int,
        tensors: |id: u32|
            if id == 0u32 {
                bit_tensor(seq![1int], true, |p: Shape| 4int)
            } else if id == 1u32 {
                bit_tensor(seq![2int], true, |p: Shape| 5int)
            } else if id == 3u32 {
                bit_tensor(seq![1int], true, |p: Shape| 9int)
            } else {
                bit_tensor(seq![1int], true, |p: Shape| 0int)
            },
    };
    lemma_multi_shapes(s, &inp);
    assert(input_bits_value_ok(Storage::U8, 4, None));
    assert(input_bits_value_ok(Storage::U8, 5, None));
    assert(input_bits_value_ok(Storage::U8, 9, None));
    assert forall|p: Shape| inside(buffer_shape(s, &inp, 0), p) implies input_bits_value_ok(
        Storage::U8,
        #[trigger] ((inp.tensors)(0u32).at)(p),
        None,
    ) by {}
    assert forall|p: Shape| inside(buffer_shape(s, &inp, 1), p) implies input_bits_value_ok(
        Storage::U8,
        #[trigger] ((inp.tensors)(1u32).at)(p),
        None,
    ) by {}
    assert forall|p: Shape| inside(buffer_shape(s, &inp, 3), p) implies input_bits_value_ok(
        Storage::U8,
        #[trigger] ((inp.tensors)(3u32).at)(p),
        None,
    ) by {}
    assert(buffer_input_ok(s, &inp, 0));
    assert(buffer_input_ok(s, &inp, 1));
    assert(buffer_input_ok(s, &inp, 2));
    assert(buffer_input_ok(s, &inp, 3));
    assert forall|bid: int|
        #![trigger s.domain.buffers@[bid]]
        0 <= bid < s.domain.buffers@.len() implies buffer_input_ok(s, &inp, bid) by {
        if bid == 0 {
        } else if bid == 1 {
        } else if bid == 2 {
        } else {
            assert(bid == 3);
        }
    }
    assert forall|id: int|
        #![trigger s.domain.dims@[id]]
        0 <= id < s.domain.dims@.len() implies dim_assignment_ok(s, &inp, id) by {}
    assert forall|sid: int|
        #![trigger s.domain.scalars@[sid]]
        0 <= sid < s.domain.scalars@.len() implies scalar_input_ok(s, &inp, sid) by {}
    assert(domain_assumptions(s, &inp));
    assert(constraints_hold(s, &inp));
    assert(input_domain_nonempty(s));
    assert(constraints_defined(s));
    assert forall|any: InputState|
        domain_assumptions(s, &any) && constraints_hold(s, &any) implies outputs_defined(
        s,
        &any,
    ) by {
        lemma_multi_outputs_defined(s, &any);
    }
    assert(formula_defined(s));
    assert(spec_valid(s));
}

pub open spec fn multi_input() -> InputState {
    InputState {
        dims: |id: u32| 0int,
        scalar_bits: |id: u32| 0int,
        tensors: |id: u32|
            if id == 0u32 {
                bit_tensor(seq![1int], true, |p: Shape| 4int)
            } else if id == 1u32 {
                bit_tensor(seq![2int], true, |p: Shape| 5int)
            } else if id == 3u32 {
                bit_tensor(seq![1int], true, |p: Shape| 9int)
            } else {
                bit_tensor(seq![1int], true, |p: Shape| 0int)
            },
    }
}

pub open spec fn multi_exec_complete() -> Execution {
    Execution {
        acc_dtype: Storage::F32,
        bits: |id: u32, coords: Seq<int>|
            if id == 0u32 {
                4int
            } else if id == 1u32 {
                5int
            } else if id == 2u32 {
                7int
            } else if id == 3u32 {
                9int
            } else {
                0int
            },
        writes: |id: u32, coords: Seq<int>|
            if id == 1u32 && coords.len() == 1 && coords[0] == 1 {
                1nat
            } else if (id == 2u32 || id == 3u32) && coords.len() == 1 && coords[0] == 0 {
                1nat
            } else {
                0nat
            },
    }
}

pub open spec fn multi_exec_protected() -> Execution {
    Execution {
        acc_dtype: Storage::F32,
        bits: |id: u32, coords: Seq<int>|
            if id == 0u32 {
                4int
            } else if id == 1u32 {
                5int
            } else if id == 2u32 {
                7int
            } else if id == 3u32 {
                9int
            } else {
                0int
            },
        writes: |id: u32, coords: Seq<int>|
            if id == 1u32 && coords.len() == 1 && coords[0] == 1 {
                1nat
            } else if (id == 2u32 || id == 3u32) && coords.len() == 1 && coords[0] == 0 {
                1nat
            } else if id == 1u32 && coords.len() == 1 && coords[0] == 0 {
                1nat
            } else {
                0nat
            },
    }
}

pub open spec fn multi_exec_missing_inout() -> Execution {
    Execution {
        acc_dtype: Storage::F32,
        bits: |id: u32, coords: Seq<int>|
            if id == 0u32 {
                4int
            } else if id == 1u32 {
                5int
            } else if id == 2u32 {
                7int
            } else if id == 3u32 {
                9int
            } else {
                0int
            },
        writes: |id: u32, coords: Seq<int>|
            if id == 1u32 && coords.len() == 1 && coords[0] == 1 {
                1nat
            } else if id == 2u32 && coords.len() == 1 && coords[0] == 0 {
                1nat
            } else {
                0nat
            },
    }
}

proof fn lemma_multi_input_ok(s: &OpSpec)
    requires
        multi_layout(s),
    ensures
        domain_assumptions(s, &multi_input()),
        constraints_hold(s, &multi_input()),
{
    lemma_pow2_small();
    lemma_multi_shapes(s, &multi_input());
    assert(input_bits_value_ok(Storage::U8, 4, None));
    assert(input_bits_value_ok(Storage::U8, 5, None));
    assert(input_bits_value_ok(Storage::U8, 9, None));
    assert(((multi_input().tensors)(0u32).dims) == seq![1int]);
    assert(((multi_input().tensors)(1u32).dims) == seq![2int]);
    assert(((multi_input().tensors)(3u32).dims) == seq![1int]);
    assert(((multi_input().tensors)(0u32).defined));
    assert(((multi_input().tensors)(1u32).defined));
    assert(((multi_input().tensors)(3u32).defined));
    assert forall|p: Shape|
        inside(buffer_shape(s, &multi_input(), 0), p) implies input_bits_value_ok(
        Storage::U8,
        #[trigger] ((multi_input().tensors)(0u32).at)(p),
        None,
    ) by {}
    assert forall|p: Shape|
        inside(buffer_shape(s, &multi_input(), 1), p) implies input_bits_value_ok(
        Storage::U8,
        #[trigger] ((multi_input().tensors)(1u32).at)(p),
        None,
    ) by {}
    assert forall|p: Shape|
        inside(buffer_shape(s, &multi_input(), 3), p) implies input_bits_value_ok(
        Storage::U8,
        #[trigger] ((multi_input().tensors)(3u32).at)(p),
        None,
    ) by {}
    assert(buffer_input_ok(s, &multi_input(), 0));
    assert(buffer_input_ok(s, &multi_input(), 1));
    assert(buffer_input_ok(s, &multi_input(), 2));
    assert(buffer_input_ok(s, &multi_input(), 3));
    assert forall|bid: int|
        #![trigger s.domain.buffers@[bid]]
        0 <= bid < s.domain.buffers@.len() implies buffer_input_ok(s, &multi_input(), bid) by {
        if bid == 0 {
        } else if bid == 1 {
        } else if bid == 2 {
        } else {
            assert(bid == 3);
        }
    }
    assert forall|id: int|
        #![trigger s.domain.dims@[id]]
        0 <= id < s.domain.dims@.len() implies dim_assignment_ok(s, &multi_input(), id) by {}
    assert forall|sid: int|
        #![trigger s.domain.scalars@[sid]]
        0 <= sid < s.domain.scalars@.len() implies scalar_input_ok(s, &multi_input(), sid) by {}
    assert forall|ci: int|
        #![trigger s.domain.constraints@[ci]]
        0 <= ci < s.domain.constraints@.len() implies eval_expr(
        s,
        &multi_input(),
        Seq::empty(),
        Seq::empty(),
        &s.domain.constraints@[ci],
    ) == Value::Bool(true) by {}
}

proof fn lemma_multi_effects_ok(s: &OpSpec, inp: &InputState, exec: &Execution)
    requires
        multi_layout(s),
        forall|p: Shape|
            #![trigger (exec.bits)(0u32, p)]
            inside(buffer_shape(s, inp, 0), p) ==> (exec.bits)(0u32, p) == old_bits(inp, 0, p),
        forall|p: Shape|
            #![trigger (exec.bits)(1u32, p)]
            inside(buffer_shape(s, inp, 1), p) ==> (exec.bits)(1u32, p) == old_bits(inp, 1, p),
        forall|id: u32, coords: Shape|
            #![trigger (exec.writes)(id, coords)]
            (exec.writes)(id, coords) == (if id == 1u32 && coords.len() == 1 && coords[0] == 1 {
                1nat
            } else if (id == 2u32 || id == 3u32) && coords.len() == 1 && coords[0] == 0 {
                1nat
            } else {
                0nat
            }),
    ensures
        effects_satisfied(s, inp, exec),
{
    lemma_multi_shapes(s, inp);
    assert forall|bi: u32, coords: Shape|
        #![trigger (exec.writes)(bi, coords)]
        {
            let w = (exec.writes)(bi, coords);
            if (bi as int) < s.domain.buffers@.len() {
                let sh = buffer_shape(s, inp, bi as int);
                if inside(sh, coords) {
                    match access_at(s, bi as int) {
                        Some(Access::In) => w == 0nat && (exec.bits)(bi, coords) == old_bits(
                            inp,
                            bi as int,
                            coords,
                        ),
                        Some(Access::Out) => if null_slot_protected_at(s, bi as int) && coords.len()
                            > 0 && coords[0] == 0 {
                            w == 0nat
                        } else {
                            w == 1nat
                        },
                        Some(Access::InOut) => if null_slot_protected_at(s, bi as int)
                            && coords.len() > 0 && coords[0] == 0 {
                            w == 0nat && (exec.bits)(bi, coords) == old_bits(inp, bi as int, coords)
                        } else {
                            w == 1nat
                        },
                        None => false,
                    }
                } else {
                    w == 0nat
                }
            } else {
                w == 0nat
            }
        } by {
        if bi == 0u32 {
            assert(buffer_shape(s, inp, 0) == seq![1int]);
            if inside(buffer_shape(s, inp, 0), coords) {
                assert((exec.writes)(0u32, coords) == 0nat);
                assert((exec.bits)(0u32, coords) == old_bits(inp, 0, coords));
            } else {
                assert((exec.writes)(0u32, coords) == 0nat);
            }
        } else if bi == 1u32 {
            assert(buffer_shape(s, inp, 1) == seq![2int]);
            if inside(buffer_shape(s, inp, 1), coords) {
                assert(coords.len() == 1 && 0 <= coords[0] && coords[0] < 2);
                if coords[0] == 0 {
                    assert(protected_location(s, 1, coords));
                    assert((exec.writes)(1u32, coords) == 0nat);
                    assert((exec.bits)(1u32, coords) == old_bits(inp, 1, coords));
                } else {
                    assert(coords[0] == 1);
                    assert(!protected_location(s, 1, coords));
                    assert((exec.writes)(1u32, coords) == 1nat);
                }
            } else {
                assert((exec.writes)(1u32, coords) == 0nat);
            }
        } else if bi == 2u32 {
            assert(buffer_shape(s, inp, 2) == seq![1int]);
            if inside(buffer_shape(s, inp, 2), coords) {
                assert(coords.len() == 1 && coords[0] == 0);
                assert((exec.writes)(2u32, coords) == 1nat);
            } else {
                assert((exec.writes)(2u32, coords) == 0nat);
            }
        } else if bi == 3u32 {
            assert(buffer_shape(s, inp, 3) == seq![1int]);
            if inside(buffer_shape(s, inp, 3), coords) {
                assert(coords.len() == 1 && coords[0] == 0);
                assert((exec.writes)(3u32, coords) == 1nat);
            } else {
                assert((exec.writes)(3u32, coords) == 0nat);
            }
        } else {
            assert((bi as int) >= s.domain.buffers@.len());
            assert((exec.writes)(bi, coords) == 0nat);
        }
    }
}

proof fn lemma_multi_numeric_ok(s: &OpSpec, inp: &InputState, exec: &Execution)
    requires
        multi_layout(s),
        forall|p: Shape| #![trigger (exec.bits)(1u32, p)] (exec.bits)(1u32, p) == 5,
        forall|p: Shape| #![trigger (exec.bits)(2u32, p)] (exec.bits)(2u32, p) == 7,
        forall|p: Shape| #![trigger (exec.bits)(3u32, p)] (exec.bits)(3u32, p) == 9,
    ensures
        outputs_numeric_satisfied(s, inp, exec),
{
    lemma_pow2_small();
    lemma_multi_shapes(s, inp);
    reveal_with_fuel(eval_node, 2);
    assert(eval_expr(s, inp, seq![0int], Seq::empty(), &s.math.outputs@[0].body) == Value::Int(5));
    assert(eval_expr(s, inp, seq![0int], Seq::empty(), &s.math.outputs@[1].body) == Value::Int(7));
    assert(eval_expr(s, inp, seq![0int], Seq::empty(), &s.math.outputs@[2].body) == Value::Int(9));
    assert forall|oi: int| #![trigger s.math.outputs@[oi]] 0 <= oi < s.math.outputs@.len() implies {
        let o = s.math.outputs@[oi];
        if 0 <= o.target < s.domain.buffers@.len() {
            let sh = buffer_shape(s, inp, o.target as int);
            forall|p: Shape|
                inside(sh, p) ==> output_value_ok(s, inp, exec, o.target as int, p, &o.body)
        } else {
            false
        }
    } by {
        if oi == 0 {
            assert(buffer_shape(s, inp, 1) == seq![2int]);
            assert forall|p: Shape| inside(buffer_shape(s, inp, 1), p) implies output_value_ok(
                s,
                inp,
                exec,
                1,
                p,
                &s.math.outputs@[0].body,
            ) by {
                assert(inside(seq![2int], p));
                assert(eval_expr(s, inp, p, Seq::empty(), &s.math.outputs@[0].body) == Value::Int(
                    5,
                ));
                assert((exec.bits)(1u32, p) == 5);
                assert(reference_bits_defined(Storage::U8, Value::Int(5)));
                assert(reference_bits(Storage::U8, Value::Int(5)) == 5);
                assert(resolved_policy(s, 1) == Some(TolerancePolicy::ExactBits));
                assert(Storage::U8.finite(5));
                assert(reference_finite_storable(Storage::U8, Value::Int(5)));
            }
        } else if oi == 1 {
            assert(buffer_shape(s, inp, 2) == seq![1int]);
            assert forall|p: Shape| inside(buffer_shape(s, inp, 2), p) implies output_value_ok(
                s,
                inp,
                exec,
                2,
                p,
                &s.math.outputs@[1].body,
            ) by {
                assert(inside(seq![1int], p));
                assert(p.len() == 1 && p[0] == 0);
                assert(eval_expr(s, inp, p, Seq::empty(), &s.math.outputs@[1].body) == Value::Int(
                    7,
                ));
                assert((exec.bits)(2u32, p) == 7);
                assert(reference_bits_defined(Storage::U8, Value::Int(7)));
                assert(reference_bits(Storage::U8, Value::Int(7)) == 7);
                assert(resolved_policy(s, 2) == Some(TolerancePolicy::ExactBits));
                assert(Storage::U8.finite(7));
                assert(reference_finite_storable(Storage::U8, Value::Int(7)));
            }
        } else {
            assert(oi == 2);
            assert(buffer_shape(s, inp, 3) == seq![1int]);
            assert forall|p: Shape| inside(buffer_shape(s, inp, 3), p) implies output_value_ok(
                s,
                inp,
                exec,
                3,
                p,
                &s.math.outputs@[2].body,
            ) by {
                assert(inside(seq![1int], p));
                assert(p.len() == 1 && p[0] == 0);
                assert(eval_expr(s, inp, p, Seq::empty(), &s.math.outputs@[2].body) == Value::Int(
                    9,
                ));
                assert((exec.bits)(3u32, p) == 9);
                assert(reference_bits_defined(Storage::U8, Value::Int(9)));
                assert(reference_bits(Storage::U8, Value::Int(9)) == 9);
                assert(resolved_policy(s, 3) == Some(TolerancePolicy::ExactBits));
                assert(Storage::U8.finite(9));
                assert(reference_finite_storable(Storage::U8, Value::Int(9)));
            }
        }
    }
}

pub open spec fn empty_layout(s: &OpSpec) -> bool {
    &&& s.domain.dims@.len() == 1
    &&& s.domain.dims@[0].min == 0
    &&& s.domain.dims@[0].max == 0
    &&& s.domain.dims@[0].multiple_of == 1
    &&& s.domain.scalars@.len() == 0
    &&& s.domain.constraints@.len() == 0
    &&& s.domain.buffers@.len() == 1
    &&& s.domain.buffers@[0].dtype == Storage::U8
    &&& s.domain.buffers@[0].shape@.len() == 1
    &&& s.domain.buffers@[0].shape@[0] == Extent::Dim { dim_id: 0 }
    &&& s.domain.buffers@[0].value_range is None
    &&& s.domain.buffers@[0].elem_invariant is None
    &&& s.effects.access@.len() == 1
    &&& s.effects.access@[0] == Access::Out
    &&& s.effects.null_slot_protected@.len() == 1
    &&& s.effects.null_slot_protected@[0] == false
    &&& s.math.outputs@.len() == 1
    &&& s.math.outputs@[0].target == 0
    &&& graph_ordered(s.math.nodes@)
    &&& node_at(s.math.nodes@, s.math.outputs@[0].body) == Some(Expr::IntLit { int_val: 3 })
    &&& s.numerics.mode == Mode::ExactAlgebraic
    &&& s.numerics.min_acc_dtype == Storage::F32
    &&& s.numerics.require_finite
    &&& match s.numerics.default_tolerance {
        Some(TolerancePolicy::ExactBits) => true,
        _ => false,
    }
    &&& s.numerics.output_tolerance@.len() == 1
    &&& s.numerics.output_tolerance@[0] is None
}

fn empty_spec() -> (s: OpSpec)
    ensures
        empty_layout(&s),
        well_formed(&s),
{
    let s = OpSpec {
        domain: Domain {
            dims: vec![DimBound { min: 0, max: 0, multiple_of: 1 }],
            scalars: vec![],
            buffers:
                vec![BufferDecl {
                dtype: Storage::U8,
                shape: vec![Extent::Dim { dim_id: 0 }],
                value_range: None,
                elem_invariant: None,
            }],
            constraints: vec![],
        },
        math: int_math(3),
        numerics: Numerics {
            mode: Mode::ExactAlgebraic,
            min_acc_dtype: Storage::F32,
            require_finite: true,
            default_tolerance: Some(TolerancePolicy::ExactBits),
            output_tolerance: vec![None],
        },
        effects: Effects { access: vec![Access::Out], null_slot_protected: vec![false] },
    };
    proof {
        assert(empty_layout(&s));
        lemma_empty_well_formed(&s);
    }
    s
}

proof fn lemma_empty_domain_wf(s: &OpSpec)
    requires
        empty_layout(s),
    ensures
        domain_well_formed(s),
{
    assert(extent_well_formed(s.domain.dims@, Extent::Dim { dim_id: 0 }));
    assert(shape_well_formed(s.domain.dims@, s.domain.buffers@[0].shape@));
    assert(buffer_well_formed(s, 0));
    assert forall|bid: int|
        #![trigger s.domain.buffers@[bid]]
        0 <= bid < s.domain.buffers@.len() implies buffer_well_formed(s, bid) by {
        assert(bid == 0);
    }
    assert forall|id: int|
        #![trigger s.domain.dims@[id]]
        0 <= id < s.domain.dims@.len() implies dim_bound_well_formed(s.domain.dims@[id]) by {
        assert(id == 0);
    }
    assert forall|sid: int|
        #![trigger s.domain.scalars@[sid]]
        0 <= sid < s.domain.scalars@.len() implies scalar_well_formed(s, sid) by {}
    assert forall|ci: int|
        #![trigger s.domain.constraints@[ci]]
        0 <= ci < s.domain.constraints@.len() implies expr_sort(
        s,
        0,
        Seq::empty(),
        &s.domain.constraints@[ci],
    ) == Some(Sort::Bool) by {}
    assert(domain_well_formed(s));
}

proof fn lemma_empty_math_wf(s: &OpSpec)
    requires
        empty_layout(s),
    ensures
        math_well_formed(s),
{
    reveal_with_fuel(expr_sort, 2);
    assert(scalar_sort(Storage::U8) == Sort::Int);
    assert(expr_sort(s, 1, Seq::empty(), &s.math.outputs@[0].body) == Some(Sort::Int));
    assert(output_def_well_formed(s, 0, &s.math.outputs@[0].body));
    assert forall|oi: int|
        #![trigger s.math.outputs@[oi]]
        0 <= oi < s.math.outputs@.len() implies output_def_well_formed(
        s,
        s.math.outputs@[oi].target,
        &s.math.outputs@[oi].body,
    ) by {
        assert(oi == 0);
    }
    assert forall|oi: int, oj: int|
        #![trigger s.math.outputs@[oi], s.math.outputs@[oj]]
        0 <= oi < s.math.outputs@.len() && 0 <= oj < s.math.outputs@.len() && oi
            != oj implies s.math.outputs@[oi].target != s.math.outputs@[oj].target by {}
    assert forall|bid: int|
        #![trigger s.domain.buffers@[bid]]
        0 <= bid < s.domain.buffers@.len() implies match access_at(s, bid) {
        Some(Access::Out) | Some(Access::InOut) => exists|oi: int|
            0 <= oi < s.math.outputs@.len() && s.math.outputs@[oi].target == bid,
        Some(Access::In) => true,
        None => false,
    } by {
        assert(bid == 0);
        assert(exists|oi: int|
            0 <= oi < s.math.outputs@.len() && s.math.outputs@[oi].target == bid);
    }
    assert(math_well_formed(s));
}

proof fn lemma_empty_numerics_wf(s: &OpSpec)
    requires
        empty_layout(s),
    ensures
        numerics_well_formed(s),
{
    assert(policy_allowed_for_output(
        Mode::ExactAlgebraic,
        Storage::U8,
        &TolerancePolicy::ExactBits,
    ));
    assert forall|bid: int|
        #![trigger s.domain.buffers@[bid], s.numerics.output_tolerance@[bid]]
        0 <= bid < s.domain.buffers@.len() implies {
        let b = &s.domain.buffers@[bid];
        match access_at(s, bid) {
            Some(Access::In) => s.numerics.output_tolerance@[bid] is None,
            Some(Access::Out) | Some(Access::InOut) => {
                match s.numerics.output_tolerance@[bid] {
                    Some(p) => policy_well_formed(&p) && policy_allowed_for_output(
                        s.numerics.mode,
                        b.dtype,
                        &p,
                    ),
                    None => match s.numerics.default_tolerance {
                        Some(p) => policy_allowed_for_output(s.numerics.mode, b.dtype, &p),
                        None => false,
                    },
                }
            },
            None => false,
        }
    } by {
        assert(bid == 0);
    }
    assert(numerics_well_formed(s));
}

proof fn lemma_empty_effects_wf(s: &OpSpec)
    requires
        empty_layout(s),
    ensures
        effects_well_formed(s),
{
    assert forall|bid: int|
        #![trigger s.domain.buffers@[bid], s.effects.null_slot_protected@[bid]]
        0 <= bid < s.domain.buffers@.len() implies {
        let b = &s.domain.buffers@[bid];
        match access_at(s, bid) {
            Some(acc) => !null_slot_protected_at(s, bid) || (b.shape@.len() > 0
                && !matches!(
                    acc,
                    Access::In,
                )),
            None => false,
        }
    } by {
        assert(bid == 0);
    }
    assert(effects_well_formed(s));
}

proof fn lemma_empty_well_formed(s: &OpSpec)
    requires
        empty_layout(s),
    ensures
        well_formed(s),
{
    lemma_empty_domain_wf(s);
    lemma_empty_math_wf(s);
    lemma_empty_numerics_wf(s);
    lemma_empty_effects_wf(s);
    assert(well_formed(s));
}

pub fn check_empty_input_domain_rejected() -> (ok: bool)
    ensures
        ok,
{
    let s = empty_spec();
    proof {
        assert(well_formed(&s));
        assert forall|inp: InputState|
            !(domain_assumptions(&s, &inp) && constraints_hold(&s, &inp)) by {
            if domain_assumptions(&s, &inp) && constraints_hold(&s, &inp) {
                assert(s.domain.dims@[0].min == 0);
                assert(s.domain.dims@[0].max == 0);
                assert(s.domain.dims@[0].multiple_of == 1);
                assert(dim_assignment_ok(&s, &inp, 0));
                assert((inp.dims)(0u32) == 0);
                assert(buffer_shape(&s, &inp, 0) == seq![0int]);
                if positive(seq![0int]) {
                    assert(seq![0int][0] == 0);
                    assert(0 > 0);
                    assert(false);
                }
                assert(!positive(seq![0int]));
                assert(buffer_input_ok(&s, &inp, 0));
                assert(positive(buffer_shape(&s, &inp, 0)));
                assert(false);
            }
        }
        assert(!input_domain_nonempty(&s));
        assert(!spec_valid(&s));
    }
    true
}

pub open spec fn undef_layout(s: &OpSpec) -> bool {
    &&& s.domain.dims@.len() == 0
    &&& s.domain.scalars@.len() == 0
    &&& s.domain.constraints@.len() == 0
    &&& s.domain.buffers@.len() == 2
    &&& s.domain.buffers@[0].dtype == Storage::U8
    &&& s.domain.buffers@[0].shape@ == seq![Extent::Const { val: 1 }]
    &&& s.domain.buffers@[0].value_range is None
    &&& s.domain.buffers@[0].elem_invariant is None
    &&& s.domain.buffers@[1].dtype == Storage::U8
    &&& s.domain.buffers@[1].shape@ == seq![Extent::Const { val: 1 }]
    &&& s.domain.buffers@[1].value_range is None
    &&& s.domain.buffers@[1].elem_invariant is None
    &&& s.effects.access@.len() == 2
    &&& s.effects.access@[0] == Access::In
    &&& s.effects.access@[1] == Access::Out
    &&& s.effects.null_slot_protected@.len() == 2
    &&& s.effects.null_slot_protected@[0] == false
    &&& s.effects.null_slot_protected@[1] == false
    &&& s.math.outputs@.len() == 1
    &&& s.math.outputs@[0].target == 1
    &&& graph_ordered(s.math.nodes@)
    &&& match node_at(s.math.nodes@, s.math.outputs@[0].body) {
        Some(Expr::Read { buf, index }) => buf == 0 && node_at(s.math.nodes@, index) == Some(
            Expr::IntLit { int_val: 1 },
        ),
        _ => false,
    }
    &&& s.numerics.mode == Mode::ExactAlgebraic
    &&& s.numerics.min_acc_dtype == Storage::F32
    &&& s.numerics.require_finite
    &&& match s.numerics.default_tolerance {
        Some(TolerancePolicy::ExactBits) => true,
        _ => false,
    }
    &&& s.numerics.output_tolerance@.len() == 2
    &&& s.numerics.output_tolerance@[0] is None
    &&& s.numerics.output_tolerance@[1] is None
}

fn undef_spec() -> (s: OpSpec)
    ensures
        undef_layout(&s),
        well_formed(&s),
{
    let s = OpSpec {
        domain: Domain {
            dims: vec![],
            scalars: vec![],
            buffers:
                vec![
                BufferDecl {
                    dtype: Storage::U8,
                    shape: vec![Extent::Const { val: 1 }],
                    value_range: None,
                    elem_invariant: None,
                },
                BufferDecl {
                    dtype: Storage::U8,
                    shape: vec![Extent::Const { val: 1 }],
                    value_range: None,
                    elem_invariant: None,
                },
            ],
            constraints: vec![],
        },
        math: Math {
            nodes:
                vec![
                Expr::IntLit { int_val: 1 },
                Expr::Read { buf: 0, index: ValueId { node: 0, output: 0 } },
            ],
            outputs: vec![OutputDef { target: 1, body: ValueId { node: 1, output: 0 } }],
        },
        numerics: Numerics {
            mode: Mode::ExactAlgebraic,
            min_acc_dtype: Storage::F32,
            require_finite: true,
            default_tolerance: Some(TolerancePolicy::ExactBits),
            output_tolerance: vec![None, None],
        },
        effects: Effects {
            access: vec![Access::In, Access::Out],
            null_slot_protected: vec![false, false],
        },
    };
    proof {
        assert(s.domain.buffers@.len() == 2);
        assert(s.domain.buffers@[0].shape@ == seq![Extent::Const { val: 1 }]);
        assert(s.domain.buffers@[1].shape@ == seq![Extent::Const { val: 1 }]);
        assert(s.effects.access@[0] == Access::In);
        assert(s.effects.access@[1] == Access::Out);
        assert(s.math.outputs@.len() == 1);
        assert(s.math.outputs@[0].target == 1);
        assert(graph_ordered(s.math.nodes@));
        assert(node_at(s.math.nodes@, s.math.outputs@[0].body) == Some(
            Expr::Read { buf: 0, index: ValueId { node: 0, output: 0 } },
        ));
        assert(undef_layout(&s));
        lemma_undef_well_formed(&s);
    }
    s
}

proof fn lemma_undef_domain_wf(s: &OpSpec)
    requires
        undef_layout(s),
    ensures
        domain_well_formed(s),
{
    assert(extent_well_formed(s.domain.dims@, Extent::Const { val: 1 }));
    assert(shape_well_formed(s.domain.dims@, s.domain.buffers@[0].shape@));
    assert(shape_well_formed(s.domain.dims@, s.domain.buffers@[1].shape@));
    assert(buffer_well_formed(s, 0));
    assert(buffer_well_formed(s, 1));
    assert forall|bid: int|
        #![trigger s.domain.buffers@[bid]]
        0 <= bid < s.domain.buffers@.len() implies buffer_well_formed(s, bid) by {
        assert(bid == 0 || bid == 1);
    }
    assert forall|id: int|
        #![trigger s.domain.dims@[id]]
        0 <= id < s.domain.dims@.len() implies dim_bound_well_formed(s.domain.dims@[id]) by {}
    assert forall|sid: int|
        #![trigger s.domain.scalars@[sid]]
        0 <= sid < s.domain.scalars@.len() implies scalar_well_formed(s, sid) by {}
    assert forall|ci: int|
        #![trigger s.domain.constraints@[ci]]
        0 <= ci < s.domain.constraints@.len() implies expr_sort(
        s,
        0,
        Seq::empty(),
        &s.domain.constraints@[ci],
    ) == Some(Sort::Bool) by {}
    assert(domain_well_formed(s));
}

proof fn lemma_undef_math_wf(s: &OpSpec)
    requires
        undef_layout(s),
    ensures
        math_well_formed(s),
{
    reveal_with_fuel(expr_sort, 2);
    assert(scalar_sort(Storage::U8) == Sort::Int);
    assert(expr_sort(s, 1, Seq::empty(), &s.math.outputs@[0].body) == Some(Sort::Int));
    assert(output_def_well_formed(s, 1, &s.math.outputs@[0].body));
    assert forall|oi: int|
        #![trigger s.math.outputs@[oi]]
        0 <= oi < s.math.outputs@.len() implies output_def_well_formed(
        s,
        s.math.outputs@[oi].target,
        &s.math.outputs@[oi].body,
    ) by {
        assert(oi == 0);
    }
    assert forall|oi: int, oj: int|
        #![trigger s.math.outputs@[oi], s.math.outputs@[oj]]
        0 <= oi < s.math.outputs@.len() && 0 <= oj < s.math.outputs@.len() && oi
            != oj implies s.math.outputs@[oi].target != s.math.outputs@[oj].target by {}
    assert forall|bid: int|
        #![trigger s.domain.buffers@[bid]]
        0 <= bid < s.domain.buffers@.len() implies match access_at(s, bid) {
        Some(Access::Out) | Some(Access::InOut) => exists|oi: int|
            0 <= oi < s.math.outputs@.len() && s.math.outputs@[oi].target == bid,
        Some(Access::In) => true,
        None => false,
    } by {
        assert(bid == 0 || bid == 1);
        if bid == 1 {
            assert(exists|oi: int|
                0 <= oi < s.math.outputs@.len() && s.math.outputs@[oi].target == bid);
        }
    }
    assert(math_well_formed(s));
}

proof fn lemma_undef_rest_wf(s: &OpSpec)
    requires
        undef_layout(s),
    ensures
        numerics_well_formed(s),
        effects_well_formed(s),
{
    assert(policy_allowed_for_output(
        Mode::ExactAlgebraic,
        Storage::U8,
        &TolerancePolicy::ExactBits,
    ));
    assert forall|bid: int|
        #![trigger s.domain.buffers@[bid], s.numerics.output_tolerance@[bid]]
        0 <= bid < s.domain.buffers@.len() implies {
        let b = &s.domain.buffers@[bid];
        match access_at(s, bid) {
            Some(Access::In) => s.numerics.output_tolerance@[bid] is None,
            Some(Access::Out) | Some(Access::InOut) => {
                match s.numerics.output_tolerance@[bid] {
                    Some(p) => policy_well_formed(&p) && policy_allowed_for_output(
                        s.numerics.mode,
                        b.dtype,
                        &p,
                    ),
                    None => match s.numerics.default_tolerance {
                        Some(p) => policy_allowed_for_output(s.numerics.mode, b.dtype, &p),
                        None => false,
                    },
                }
            },
            None => false,
        }
    } by {
        assert(bid == 0 || bid == 1);
    }
    assert(numerics_well_formed(s));
    assert forall|bid: int|
        #![trigger s.domain.buffers@[bid], s.effects.null_slot_protected@[bid]]
        0 <= bid < s.domain.buffers@.len() implies {
        let b = &s.domain.buffers@[bid];
        match access_at(s, bid) {
            Some(acc) => !null_slot_protected_at(s, bid) || (b.shape@.len() > 0
                && !matches!(
                    acc,
                    Access::In,
                )),
            None => false,
        }
    } by {
        assert(bid == 0 || bid == 1);
    }
    assert(effects_well_formed(s));
}

proof fn lemma_undef_well_formed(s: &OpSpec)
    requires
        undef_layout(s),
    ensures
        well_formed(s),
{
    lemma_undef_domain_wf(s);
    lemma_undef_math_wf(s);
    lemma_undef_rest_wf(s);
    assert(well_formed(s));
}

pub open spec fn undef_input() -> InputState {
    InputState {
        dims: |id: u32| 0int,
        scalar_bits: |id: u32| 0int,
        tensors: |id: u32| bit_tensor(seq![1int], true, |p: Shape| 0int),
    }
}

proof fn lemma_undef_input_valid(s: &OpSpec)
    requires
        undef_layout(s),
    ensures
        input_valid(s, &undef_input()),
{
    lemma_undef_well_formed(s);
    lemma_pow2_small();
    assert(buffer_shape(s, &undef_input(), 0) == seq![1int]);
    assert(buffer_shape(s, &undef_input(), 1) == seq![1int]);
    assert(positive(buffer_shape(s, &undef_input(), 0)));
    assert(positive(buffer_shape(s, &undef_input(), 1)));
    assert(((undef_input().tensors)(0u32).defined));
    assert(((undef_input().tensors)(0u32).dims) == seq![1int]);
    assert(input_bits_value_ok(Storage::U8, 0, None));
    assert forall|p: Shape|
        inside(buffer_shape(s, &undef_input(), 0), p) implies input_bits_value_ok(
        Storage::U8,
        #[trigger] ((undef_input().tensors)(0u32).at)(p),
        None,
    ) by {}
    assert(buffer_input_ok(s, &undef_input(), 0));
    assert(buffer_input_ok(s, &undef_input(), 1));
    assert forall|bid: int|
        #![trigger s.domain.buffers@[bid]]
        0 <= bid < s.domain.buffers@.len() implies buffer_input_ok(s, &undef_input(), bid) by {
        assert(bid == 0 || bid == 1);
    }
    assert forall|id: int|
        #![trigger s.domain.dims@[id]]
        0 <= id < s.domain.dims@.len() implies dim_assignment_ok(s, &undef_input(), id) by {}
    assert forall|sid: int|
        #![trigger s.domain.scalars@[sid]]
        0 <= sid < s.domain.scalars@.len() implies scalar_input_ok(s, &undef_input(), sid) by {}
    assert(domain_assumptions(s, &undef_input()));
    assert(constraints_hold(s, &undef_input()));
    assert(input_valid(s, &undef_input()));
}

proof fn lemma_undef_eval_invalid(s: &OpSpec, inp: &InputState)
    requires
        undef_layout(s),
    ensures
        eval_expr(s, inp, seq![0int], Seq::empty(), &s.math.outputs@[0].body) == Value::Invalid,
{
    assert(buffer_shape(s, inp, 0) == seq![1int]);
    reveal_with_fuel(eval_node, 2);
    reveal_with_fuel(size, 2);
    assert(size(seq![1int]) == 1nat);
    assert(!(0 <= 1 && 1 < size(seq![1int])));
    assert(eval_expr(s, inp, seq![0int], Seq::empty(), &s.math.outputs@[0].body) == Value::Invalid);
}

proof fn lemma_undef_outputs_false(s: &OpSpec, inp: &InputState)
    requires
        undef_layout(s),
    ensures
        !outputs_defined(s, inp),
{
    assert(buffer_shape(s, inp, 1) == seq![1int]);
    assert(positive(buffer_shape(s, inp, 1)));
    assert(inside(buffer_shape(s, inp, 1), seq![0int]));
    lemma_undef_eval_invalid(s, inp);
    assert(!reference_value_defined(
        Storage::U8,
        eval_expr(s, inp, seq![0int], Seq::empty(), &s.math.outputs@[0].body),
    ));
    assert(!outputs_defined(s, inp)) by {
        if outputs_defined(s, inp) {
            assert(0 <= 0 && 0 < s.math.outputs@.len());
            assert(s.math.outputs@[0].target == 1);
            assert(inside(buffer_shape(s, inp, 1), seq![0int]));
            assert(reference_value_defined(
                Storage::U8,
                eval_expr(s, inp, seq![0int], Seq::empty(), &s.math.outputs@[0].body),
            ));
            assert(false);
        }
    }
}

proof fn lemma_undef_formula_false(s: &OpSpec, inp: &InputState)
    requires
        undef_layout(s),
        input_valid(s, inp),
    ensures
        !formula_defined(s),
{
    lemma_undef_outputs_false(s, inp);
    if formula_defined(s) {
        assert(outputs_defined(s, inp));
        assert(false);
    }
}

pub fn check_undefined_input_read_rejected() -> (ok: bool)
    ensures
        ok,
{
    let s = undef_spec();
    proof {
        lemma_undef_well_formed(&s);
        lemma_undef_input_valid(&s);
        let inp = undef_input();
        assert(input_valid(&s, &inp));
        assert(input_domain_nonempty(&s));
        lemma_undef_formula_false(&s, &inp);
        assert(!formula_defined(&s));
        assert(!spec_valid(&s));
    }
    true
}

proof fn lemma_pow2_small()
    ensures
        pow2(0) == 1nat,
        pow2(1) == 2nat,
        pow2(2) == 4nat,
        pow2(3) == 8nat,
        pow2(4) == 16nat,
        pow2(5) == 32nat,
        pow2(6) == 64nat,
        pow2(7) == 128nat,
        pow2(8) == 256nat,
{
    broadcast use vstd::arithmetic::power::lemma_pow0;

    lemma_pow2(0);
    assert(pow2(0) == 1nat);
    lemma_pow2_unfold(1);
    assert(pow2(1) == 2nat);
    lemma_pow2_unfold(2);
    assert(pow2(2) == 4nat);
    lemma_pow2_unfold(3);
    assert(pow2(3) == 8nat);
    lemma_pow2_unfold(4);
    assert(pow2(4) == 16nat);
    lemma_pow2_unfold(5);
    assert(pow2(5) == 32nat);
    lemma_pow2_unfold(6);
    assert(pow2(6) == 64nat);
    lemma_pow2_unfold(7);
    assert(pow2(7) == 128nat);
    lemma_pow2_unfold(8);
    assert(pow2(8) == 256nat);
}

proof fn lemma_real_dy_small()
    ensures
        real_dy(CoreDy { m: 0, e: 0 }) == 0real,
        real_dy(CoreDy { m: 1, e: 0 }) == 1real,
        real_dy(CoreDy { m: 2, e: 0 }) == 2real,
{
    lemma_pow2_small();
    let d0 = CoreDy { m: 0, e: 0 };
    let d1 = CoreDy { m: 1, e: 0 };
    let d2 = CoreDy { m: 2, e: 0 };
    number_proofs::lemma_dy_to_rat_def(d0);
    number_proofs::lemma_dy_to_rat_def(d1);
    number_proofs::lemma_dy_to_rat_def(d2);
    let r0 = verimath_model::dy_to_rat(d0);
    let r1 = verimath_model::dy_to_rat(d1);
    let r2 = verimath_model::dy_to_rat(d2);
    assert(r0.num == 0 && r0.den == 1nat);
    assert(r1.num == 1 && r1.den == 1nat);
    assert(r2.num == 2 && r2.den == 1nat);
    assert(real_dy(d0) == r0.num as real / r0.den as real);
    assert(real_dy(d1) == r1.num as real / r1.den as real);
    assert(real_dy(d2) == r2.num as real / r2.den as real);
    assert(r0.num as real == 0real && r0.den as real == 1real);
    assert(r1.num as real == 1real && r1.den as real == 1real);
    assert(r2.num as real == 2real && r2.den as real == 1real);
    assert(real_dy(d0) == 0real);
    assert(real_dy(d1) == 1real);
    assert(real_dy(d2) == 2real);
}

proof fn lemma_ue8m0_decode()
    ensures
        Storage::Ue8m0.decode(127) == 1real,
        Storage::Ue8m0.decode(128) == 2real,
        Storage::Ue8m0.finite(127),
        Storage::Ue8m0.finite(128),
{
    lemma_pow2_small();
    assert(two(0) == 1real);
    assert(two(1) == 2real);
    assert(Storage::Ue8m0.decode(127) == 1real);
    assert(Storage::Ue8m0.decode(128) == 2real);
    assert(Storage::Ue8m0.finite(127));
    assert(Storage::Ue8m0.finite(128));
}

pub open spec fn const_out_layout(s: &OpSpec) -> bool {
    &&& s.domain.dims@.len() == 0
    &&& s.domain.scalars@.len() == 0
    &&& s.domain.constraints@.len() == 0
    &&& s.domain.buffers@.len() == 1
    &&& s.domain.buffers@[0].dtype == Storage::U8
    &&& s.domain.buffers@[0].shape@.len() == 1
    &&& s.domain.buffers@[0].shape@[0] == Extent::Const { val: 1 }
    &&& s.domain.buffers@[0].value_range is None
    &&& s.domain.buffers@[0].elem_invariant is None
    &&& s.effects.access@.len() == 1
    &&& s.effects.access@[0] == Access::Out
    &&& s.effects.null_slot_protected@.len() == 1
    &&& s.effects.null_slot_protected@[0] == false
    &&& s.math.outputs@.len() == 1
    &&& s.math.outputs@[0].target == 0
    &&& graph_ordered(s.math.nodes@)
    &&& node_at(s.math.nodes@, s.math.outputs@[0].body) == Some(Expr::IntLit { int_val: 3 })
    &&& s.numerics.mode == Mode::ExactAlgebraic
    &&& s.numerics.min_acc_dtype == Storage::F32
    &&& s.numerics.require_finite
    &&& match s.numerics.default_tolerance {
        Some(TolerancePolicy::ExactBits) => true,
        _ => false,
    }
    &&& s.numerics.output_tolerance@.len() == 1
    &&& s.numerics.output_tolerance@[0] is None
}

fn const_out_spec() -> (s: OpSpec)
    ensures
        const_out_layout(&s),
        well_formed(&s),
{
    let s = OpSpec {
        domain: Domain {
            dims: vec![],
            scalars: vec![],
            buffers:
                vec![BufferDecl {
                dtype: Storage::U8,
                shape: vec![Extent::Const { val: 1 }],
                value_range: None,
                elem_invariant: None,
            }],
            constraints: vec![],
        },
        math: int_math(3),
        numerics: Numerics {
            mode: Mode::ExactAlgebraic,
            min_acc_dtype: Storage::F32,
            require_finite: true,
            default_tolerance: Some(TolerancePolicy::ExactBits),
            output_tolerance: vec![None],
        },
        effects: Effects { access: vec![Access::Out], null_slot_protected: vec![false] },
    };
    proof {
        assert(const_out_layout(&s));
        lemma_const_well_formed(&s);
    }
    s
}

proof fn lemma_const_well_formed(s: &OpSpec)
    requires
        const_out_layout(s),
    ensures
        well_formed(s),
{
    lemma_const_domain_wf(s);
    lemma_const_math_wf(s);
    lemma_const_numerics_wf(s);
    lemma_const_effects_wf(s);
    assert(well_formed(s));
}

proof fn lemma_one_shape(s: &OpSpec, inp: &InputState)
    requires
        const_out_layout(s),
    ensures
        buffer_shape(s, inp, 0) == seq![1int],
        positive(buffer_shape(s, inp, 0)),
{
    assert(s.domain.buffers@[0].shape@ == seq![Extent::Const { val: 1 }]);
    assert(buffer_shape(s, inp, 0) =~= seq![1int]);
    assert(positive(buffer_shape(s, inp, 0)));
}

proof fn lemma_const_domain_wf(s: &OpSpec)
    requires
        const_out_layout(s),
    ensures
        domain_well_formed(s),
{
    assert(s.domain.buffers@[0].shape@[0] == Extent::Const { val: 1 });
    assert(extent_well_formed(s.domain.dims@, Extent::Const { val: 1 }));
    assert(shape_well_formed(s.domain.dims@, s.domain.buffers@[0].shape@));
    assert(buffer_well_formed(s, 0));
    assert forall|bid: int|
        #![trigger s.domain.buffers@[bid]]
        0 <= bid < s.domain.buffers@.len() implies buffer_well_formed(s, bid) by {
        assert(bid == 0);
    }
    assert forall|id: int| 0 <= id < s.domain.dims@.len() implies dim_bound_well_formed(
        s.domain.dims@[id],
    ) by {}
    assert forall|sid: int| 0 <= sid < s.domain.scalars@.len() implies scalar_well_formed(
        s,
        sid,
    ) by {}
    assert forall|ci: int| 0 <= ci < s.domain.constraints@.len() implies expr_sort(
        s,
        0,
        Seq::empty(),
        &s.domain.constraints@[ci],
    ) == Some(Sort::Bool) by {}
    assert(domain_well_formed(s));
}

proof fn lemma_const_math_wf(s: &OpSpec)
    requires
        const_out_layout(s),
    ensures
        math_well_formed(s),
{
    reveal_with_fuel(expr_sort, 2);
    assert(scalar_sort(Storage::U8) == Sort::Int);
    assert(expr_sort(s, 1, Seq::empty(), &s.math.outputs@[0].body) == Some(Sort::Int));
    assert(output_def_well_formed(s, 0, &s.math.outputs@[0].body));
    assert forall|oi: int| 0 <= oi < s.math.outputs@.len() implies output_def_well_formed(
        s,
        s.math.outputs@[oi].target,
        &s.math.outputs@[oi].body,
    ) by {
        assert(oi == 0);
    }
    assert forall|oi: int, oj: int|
        0 <= oi < s.math.outputs@.len() && 0 <= oj < s.math.outputs@.len() && oi
            != oj implies s.math.outputs@[oi].target != s.math.outputs@[oj].target by {}
    assert forall|bid: int|
        #![trigger s.domain.buffers@[bid]]
        0 <= bid < s.domain.buffers@.len() implies match access_at(s, bid) {
        Some(Access::Out) | Some(Access::InOut) => exists|oi: int|
            0 <= oi < s.math.outputs@.len() && s.math.outputs@[oi].target == bid,
        Some(Access::In) => true,
        None => false,
    } by {
        assert(bid == 0);
        assert(exists|oi: int|
            0 <= oi < s.math.outputs@.len() && s.math.outputs@[oi].target == bid);
    }
    assert(math_well_formed(s));
}

proof fn lemma_const_numerics_wf(s: &OpSpec)
    requires
        const_out_layout(s),
    ensures
        numerics_well_formed(s),
{
    assert(s.domain.buffers@[0].dtype == Storage::U8);
    assert(s.numerics.output_tolerance@[0] is None);
    assert(s.numerics.default_tolerance is Some);
    assert(policy_allowed_for_output(
        Mode::ExactAlgebraic,
        Storage::U8,
        &TolerancePolicy::ExactBits,
    ));
    assert forall|bid: int|
        #![trigger s.domain.buffers@[bid], s.numerics.output_tolerance@[bid]]
        0 <= bid < s.domain.buffers@.len() implies {
        let b = &s.domain.buffers@[bid];
        match access_at(s, bid) {
            Some(Access::In) => s.numerics.output_tolerance@[bid] is None,
            Some(Access::Out) | Some(Access::InOut) => {
                match s.numerics.output_tolerance@[bid] {
                    Some(p) => policy_well_formed(&p) && policy_allowed_for_output(
                        s.numerics.mode,
                        b.dtype,
                        &p,
                    ),
                    None => match s.numerics.default_tolerance {
                        Some(p) => policy_allowed_for_output(s.numerics.mode, b.dtype, &p),
                        None => false,
                    },
                }
            },
            None => false,
        }
    } by {
        assert(bid == 0);
    }
    assert(numerics_well_formed(s));
}

proof fn lemma_const_effects_wf(s: &OpSpec)
    requires
        const_out_layout(s),
    ensures
        effects_well_formed(s),
{
    assert forall|bid: int|
        #![trigger s.domain.buffers@[bid], s.effects.null_slot_protected@[bid]]
        0 <= bid < s.domain.buffers@.len() implies {
        let b = &s.domain.buffers@[bid];
        match access_at(s, bid) {
            Some(acc) => !null_slot_protected_at(s, bid) || (b.shape@.len() > 0
                && !matches!(
                    acc,
                    Access::In,
                )),
            None => false,
        }
    } by {
        assert(bid == 0);
    }
    assert(effects_well_formed(s));
}

proof fn lemma_const_domain_assumptions(s: &OpSpec, inp: &InputState)
    requires
        const_out_layout(s),
    ensures
        domain_assumptions(s, inp),
        constraints_hold(s, inp),
{
    lemma_one_shape(s, inp);
    assert(buffer_input_ok(s, inp, 0));
    assert forall|bid: int|
        #![trigger s.domain.buffers@[bid]]
        0 <= bid < s.domain.buffers@.len() implies buffer_input_ok(s, inp, bid) by {
        assert(bid == 0);
    }
    assert forall|id: int|
        #![trigger s.domain.dims@[id]]
        0 <= id < s.domain.dims@.len() implies dim_assignment_ok(s, inp, id) by {}
    assert forall|sid: int|
        #![trigger s.domain.scalars@[sid]]
        0 <= sid < s.domain.scalars@.len() implies scalar_input_ok(s, inp, sid) by {}
    assert forall|ci: int|
        #![trigger s.domain.constraints@[ci]]
        0 <= ci < s.domain.constraints@.len() implies eval_expr(
        s,
        inp,
        Seq::empty(),
        Seq::empty(),
        &s.domain.constraints@[ci],
    ) == Value::Bool(true) by {}
}

proof fn lemma_const_outputs_defined(s: &OpSpec, inp: &InputState)
    requires
        const_out_layout(s),
    ensures
        outputs_defined(s, inp),
{
    lemma_one_shape(s, inp);
    reveal_with_fuel(eval_node, 2);
    assert(eval_expr(s, inp, seq![0int], Seq::empty(), &s.math.outputs@[0].body) == Value::Int(3));
    assert(reference_value_defined(Storage::U8, Value::Int(3)));
    assert(positive(buffer_shape(s, inp, 0)));
    assert forall|p: Shape| inside(buffer_shape(s, inp, 0), p) implies reference_value_defined(
        Storage::U8,
        eval_expr(s, inp, p, Seq::empty(), &s.math.outputs@[0].body),
    ) by {}
    assert(0 <= 0u32 && 0u32 < s.domain.buffers@.len());
    assert forall|oi: int| #![trigger s.math.outputs@[oi]] 0 <= oi < s.math.outputs@.len() implies {
        let o = s.math.outputs@[oi];
        if 0 <= o.target < s.domain.buffers@.len() {
            let b = &s.domain.buffers@[o.target as int];
            let sh = buffer_shape(s, inp, o.target as int);
            positive(sh) && forall|p: Shape|
                inside(sh, p) ==> reference_value_defined(
                    b.dtype,
                    eval_expr(s, inp, p, Seq::empty(), &o.body),
                )
        } else {
            false
        }
    } by {
        assert(oi == 0);
    }
}

proof fn lemma_const_spec_valid(s: &OpSpec)
    requires
        const_out_layout(s),
    ensures
        well_formed(s),
        spec_valid(s),
{
    lemma_const_well_formed(s);
    let inp = InputState {
        dims: |id: u32| 0int,
        scalar_bits: |id: u32| 0int,
        tensors: |id: u32| bit_tensor(Seq::empty(), true, |p: Shape| 0int),
    };
    lemma_const_domain_assumptions(s, &inp);
    assert(input_domain_nonempty(s));
    assert(constraints_defined(s));
    assert forall|any: InputState|
        domain_assumptions(s, &any) && constraints_hold(s, &any) implies outputs_defined(
        s,
        &any,
    ) by {
        lemma_const_outputs_defined(s, &any);
    }
    assert(formula_defined(s));
    assert(spec_valid(s));
}

pub fn check_const_valid() -> (ok: bool)
    ensures
        ok,
{
    let s = const_out_spec();
    proof {
        lemma_const_spec_valid(&s);
    }
    true
}

proof fn lemma_const_exec_effects(s: &OpSpec, inp: &InputState, exec: &Execution)
    requires
        const_out_layout(s),
        forall|id: u32, coords: Shape|
            #![trigger (exec.writes)(id, coords)]
            (exec.writes)(id, coords) == (if id == 0u32 && coords.len() == 1 && coords[0] == 0 {
                1nat
            } else {
                0nat
            }),
    ensures
        effects_satisfied(s, inp, exec),
{
    lemma_one_shape(s, inp);
    assert(access_at(s, 0) == Some(Access::Out));
    assert(null_slot_protected_at(s, 0) == false);
    assert forall|bi: u32, coords: Shape|
        #![trigger (exec.writes)(bi, coords)]
        {
            let w = (exec.writes)(bi, coords);
            if (bi as int) < s.domain.buffers@.len() {
                let sh = buffer_shape(s, inp, bi as int);
                if inside(sh, coords) {
                    match access_at(s, bi as int) {
                        Some(Access::In) => w == 0nat && (exec.bits)(bi, coords) == old_bits(
                            inp,
                            bi as int,
                            coords,
                        ),
                        Some(Access::Out) => if null_slot_protected_at(s, bi as int) && coords.len()
                            > 0 && coords[0] == 0 {
                            w == 0nat
                        } else {
                            w == 1nat
                        },
                        Some(Access::InOut) => if null_slot_protected_at(s, bi as int)
                            && coords.len() > 0 && coords[0] == 0 {
                            w == 0nat && (exec.bits)(bi, coords) == old_bits(inp, bi as int, coords)
                        } else {
                            w == 1nat
                        },
                        None => false,
                    }
                } else {
                    w == 0nat
                }
            } else {
                w == 0nat
            }
        } by {
        if bi == 0u32 {
            assert(buffer_shape(s, inp, 0) == seq![1int]);
            if inside(buffer_shape(s, inp, 0), coords) {
                assert(coords.len() == 1 && coords[0] == 0);
                assert((exec.writes)(0u32, coords) == 1nat);
            } else {
                assert((exec.writes)(0u32, coords) == 0nat);
            }
        } else {
            assert((bi as int) >= s.domain.buffers@.len());
            assert((exec.writes)(bi, coords) == 0nat);
        }
    }
}

proof fn lemma_const_output_value_ok(s: &OpSpec, inp: &InputState, exec: &Execution, p: Shape)
    requires
        const_out_layout(s),
        inside(buffer_shape(s, inp, 0), p),
        !protected_location(s, 0, p),
        (exec.bits)(0u32, p) == 3,
    ensures
        output_value_ok(s, inp, exec, 0, p, &s.math.outputs@[0].body),
{
    reveal_with_fuel(eval_node, 2);
    assert(eval_expr(s, inp, p, Seq::empty(), &s.math.outputs@[0].body) == Value::Int(3));
    assert(resolved_policy(s, 0) == Some(TolerancePolicy::ExactBits));
    assert(reference_bits_defined(Storage::U8, Value::Int(3)));
    assert(reference_bits(Storage::U8, Value::Int(3)) == 3);
    assert(reference_value_defined(Storage::U8, Value::Int(3)));
    lemma_pow2_small();
    assert(Storage::U8.finite(3));
    assert(reference_finite_storable(Storage::U8, Value::Int(3)));
}

proof fn lemma_const_exec_numeric(s: &OpSpec, inp: &InputState, exec: &Execution)
    requires
        const_out_layout(s),
        forall|id: u32, coords: Shape|
            #![trigger (exec.bits)(id, coords)]
            (exec.bits)(id, coords) == 3,
    ensures
        outputs_numeric_satisfied(s, inp, exec),
{
    lemma_one_shape(s, inp);
    assert(s.math.outputs@[0].target == 0);
    assert forall|oi: int| #![trigger s.math.outputs@[oi]] 0 <= oi < s.math.outputs@.len() implies {
        let o = s.math.outputs@[oi];
        if 0 <= o.target < s.domain.buffers@.len() {
            let sh = buffer_shape(s, inp, o.target as int);
            forall|p: Shape|
                inside(sh, p) ==> output_value_ok(s, inp, exec, o.target as int, p, &o.body)
        } else {
            false
        }
    } by {
        assert(oi == 0);
        assert forall|p: Shape| inside(buffer_shape(s, inp, 0), p) implies output_value_ok(
            s,
            inp,
            exec,
            0,
            p,
            &s.math.outputs@[0].body,
        ) by {
            assert(!protected_location(s, 0, p));
            lemma_const_output_value_ok(s, inp, exec, p);
        }
    }
}

pub fn check_const_satisfiable() -> (ok: bool)
    ensures
        ok,
{
    let s = const_out_spec();
    proof {
        let inp = InputState {
            dims: |id: u32| 0int,
            scalar_bits: |id: u32| 0int,
            tensors: |id: u32| bit_tensor(Seq::empty(), true, |p: Shape| 0int),
        };
        let exec = Execution {
            acc_dtype: Storage::F32,
            bits: |id: u32, coords: Seq<int>| 3,
            writes: |id: u32, coords: Seq<int>|
                if id == 0u32 && coords.len() == 1 && coords[0] == 0 {
                    1nat
                } else {
                    0nat
                },
        };
        lemma_const_spec_valid(&s);
        lemma_const_domain_assumptions(&s, &inp);
        assert(input_valid(&s, &inp));
        assert(acc_dtype_satisfied(&s, &exec));
        assert forall|id: u32, coords: Shape|
            #![trigger (exec.writes)(id, coords)]
            (exec.writes)(id, coords) == (if id == 0u32 && coords.len() == 1 && coords[0] == 0 {
                1nat
            } else {
                0nat
            }) by {}
        assert forall|id: u32, coords: Shape|
            #![trigger (exec.bits)(id, coords)]
            (exec.bits)(id, coords) == 3 by {}
        lemma_const_exec_effects(&s, &inp, &exec);
        lemma_const_exec_numeric(&s, &inp, &exec);
        assert(run_obligations(&s, &inp, &exec));
        assert(satisfies(&s, &inp, &exec));
    }
    true
}

pub fn check_tolerance_magnitude_satisfiable() -> (ok: bool)
    ensures
        ok,
{
    let s = cancel_spec(0, 1, ToleranceScale::Magnitude);
    proof {
        let inp = InputState {
            dims: |id: u32| 0int,
            scalar_bits: |id: u32| 0int,
            tensors: |id: u32| bit_tensor(Seq::empty(), true, |p: Shape| 0int),
        };
        let exec = Execution {
            acc_dtype: Storage::F32,
            bits: |id: u32, coords: Seq<int>| 127,
            writes: |id: u32, coords: Seq<int>|
                if id == 0u32 && coords.len() == 1 && coords[0] == 0 {
                    1nat
                } else {
                    0nat
                },
        };
        assert forall|id: u32, coords: Shape|
            #![trigger (exec.writes)(id, coords)]
            (exec.writes)(id, coords) == (if id == 0u32 && coords.len() == 1 && coords[0] == 0 {
                1nat
            } else {
                0nat
            }) by {}
        assert forall|id: u32, coords: Shape|
            #![trigger (exec.bits)(id, coords)]
            (exec.bits)(id, coords) == 127 by {}
        lemma_cancel_effects(&s, &inp, &exec, 0, 1, ToleranceScale::Magnitude);
        lemma_cancel_outputs_ok(&s, &inp, &exec, 0, 1, ToleranceScale::Magnitude);
        assert(acc_dtype_satisfied(&s, &exec));
        assert(run_obligations(&s, &inp, &exec));
        assert(spec_valid(&s));
        assert(satisfies(&s, &inp, &exec));
    }
    true
}

pub fn check_tolerance_loose_satisfiable() -> (ok: bool)
    ensures
        ok,
{
    let s = cancel_spec(1, 0, ToleranceScale::Exact);
    proof {
        let inp = InputState {
            dims: |id: u32| 0int,
            scalar_bits: |id: u32| 0int,
            tensors: |id: u32| bit_tensor(Seq::empty(), true, |p: Shape| 0int),
        };
        let exec = Execution {
            acc_dtype: Storage::F32,
            bits: |id: u32, coords: Seq<int>| 127,
            writes: |id: u32, coords: Seq<int>|
                if id == 0u32 && coords.len() == 1 && coords[0] == 0 {
                    1nat
                } else {
                    0nat
                },
        };
        assert forall|id: u32, coords: Shape|
            #![trigger (exec.writes)(id, coords)]
            (exec.writes)(id, coords) == (if id == 0u32 && coords.len() == 1 && coords[0] == 0 {
                1nat
            } else {
                0nat
            }) by {}
        assert forall|id: u32, coords: Shape|
            #![trigger (exec.bits)(id, coords)]
            (exec.bits)(id, coords) == 127 by {}
        lemma_cancel_effects(&s, &inp, &exec, 1, 0, ToleranceScale::Exact);
        lemma_cancel_outputs_ok(&s, &inp, &exec, 1, 0, ToleranceScale::Exact);
        assert(acc_dtype_satisfied(&s, &exec));
        assert(run_obligations(&s, &inp, &exec));
        assert(spec_valid(&s));
        assert(satisfies(&s, &inp, &exec));
    }
    true
}

pub fn check_tolerance_tight_fails() -> (ok: bool)
    ensures
        ok,
{
    let s = cancel_spec(0, 0, ToleranceScale::Exact);
    proof {
        let inp = InputState {
            dims: |id: u32| 0int,
            scalar_bits: |id: u32| 0int,
            tensors: |id: u32| bit_tensor(Seq::empty(), true, |p: Shape| 0int),
        };
        let exec = Execution {
            acc_dtype: Storage::F32,
            bits: |id: u32, coords: Seq<int>| 127,
            writes: |id: u32, coords: Seq<int>|
                if id == 0u32 && coords.len() == 1 && coords[0] == 0 {
                    1nat
                } else {
                    0nat
                },
        };
        assert forall|id: u32, coords: Shape|
            #![trigger (exec.writes)(id, coords)]
            (exec.writes)(id, coords) == (if id == 0u32 && coords.len() == 1 && coords[0] == 0 {
                1nat
            } else {
                0nat
            }) by {}
        assert((exec.bits)(0u32, seq![0int]) == 127);
        lemma_cancel_spec_valid(&s, 0, 0, ToleranceScale::Exact);
        lemma_cancel_effects(&s, &inp, &exec, 0, 0, ToleranceScale::Exact);
        lemma_cancel_value_fails(&s, &inp, &exec, 0, 0, ToleranceScale::Exact);
        assert(!outputs_numeric_satisfied(&s, &inp, &exec));
        assert(!run_obligations(&s, &inp, &exec));
        assert(!satisfies(&s, &inp, &exec));
    }
    true
}

pub fn check_tolerance_exact_scale_fails() -> (ok: bool)
    ensures
        ok,
{
    let s = cancel_spec(0, 1, ToleranceScale::Exact);
    proof {
        let inp = InputState {
            dims: |id: u32| 0int,
            scalar_bits: |id: u32| 0int,
            tensors: |id: u32| bit_tensor(Seq::empty(), true, |p: Shape| 0int),
        };
        let exec = Execution {
            acc_dtype: Storage::F32,
            bits: |id: u32, coords: Seq<int>| 127,
            writes: |id: u32, coords: Seq<int>|
                if id == 0u32 && coords.len() == 1 && coords[0] == 0 {
                    1nat
                } else {
                    0nat
                },
        };
        assert forall|id: u32, coords: Shape|
            #![trigger (exec.writes)(id, coords)]
            (exec.writes)(id, coords) == (if id == 0u32 && coords.len() == 1 && coords[0] == 0 {
                1nat
            } else {
                0nat
            }) by {}
        assert((exec.bits)(0u32, seq![0int]) == 127);
        lemma_cancel_spec_valid(&s, 0, 1, ToleranceScale::Exact);
        lemma_cancel_effects(&s, &inp, &exec, 0, 1, ToleranceScale::Exact);
        lemma_cancel_value_fails(&s, &inp, &exec, 0, 1, ToleranceScale::Exact);
        assert(!outputs_numeric_satisfied(&s, &inp, &exec));
        assert(!run_obligations(&s, &inp, &exec));
        assert(!satisfies(&s, &inp, &exec));
    }
    true
}

proof fn lemma_const_bad_output_fails(s: &OpSpec, inp: &InputState, exec: &Execution)
    requires
        const_out_layout(s),
        (exec.bits)(0u32, seq![0int]) == 4,
    ensures
        !output_value_ok(s, inp, exec, 0, seq![0int], &s.math.outputs@[0].body),
        !outputs_numeric_satisfied(s, inp, exec),
{
    lemma_one_shape(s, inp);
    assert(buffer_shape(s, inp, 0) == seq![1int]);
    assert(inside(buffer_shape(s, inp, 0), seq![0int]));
    assert(!protected_location(s, 0, seq![0int]));
    reveal_with_fuel(eval_node, 2);
    assert(eval_expr(s, inp, seq![0int], Seq::empty(), &s.math.outputs@[0].body) == Value::Int(3));
    assert(resolved_policy(s, 0) == Some(TolerancePolicy::ExactBits));
    assert(reference_bits_defined(Storage::U8, Value::Int(3)));
    assert(reference_bits(Storage::U8, Value::Int(3)) == 3);
    assert(!output_value_ok(s, inp, exec, 0, seq![0int], &s.math.outputs@[0].body));
    if outputs_numeric_satisfied(s, inp, exec) {
        assert(0 <= 0 && 0 < s.math.outputs@.len());
        assert(s.math.outputs@[0].target == 0);
        assert(inside(buffer_shape(s, inp, 0), seq![0int]));
        assert(output_value_ok(s, inp, exec, 0, seq![0int], &s.math.outputs@[0].body));
        assert(false);
    }
    assert(!outputs_numeric_satisfied(s, inp, exec));
}

pub fn check_wrong_output_fails() -> (ok: bool)
    ensures
        ok,
{
    let s = const_out_spec();
    proof {
        let inp = InputState {
            dims: |id: u32| 0int,
            scalar_bits: |id: u32| 0int,
            tensors: |id: u32| bit_tensor(Seq::empty(), true, |p: Shape| 0int),
        };
        let exec = Execution {
            acc_dtype: Storage::F32,
            bits: |id: u32, coords: Seq<int>| 4,
            writes: |id: u32, coords: Seq<int>|
                if id == 0u32 && coords.len() == 1 && coords[0] == 0 {
                    1nat
                } else {
                    0nat
                },
        };
        assert forall|id: u32, coords: Shape|
            #![trigger (exec.bits)(id, coords)]
            (exec.bits)(id, coords) == 4 by {}
        assert forall|id: u32, coords: Shape|
            #![trigger (exec.writes)(id, coords)]
            (exec.writes)(id, coords) == (if id == 0u32 && coords.len() == 1 && coords[0] == 0 {
                1nat
            } else {
                0nat
            }) by {}
        lemma_const_spec_valid(&s);
        lemma_const_exec_effects(&s, &inp, &exec);
        lemma_const_bad_output_fails(&s, &inp, &exec);
        assert(!outputs_numeric_satisfied(&s, &inp, &exec));
        assert(!run_obligations(&s, &inp, &exec));
        assert(!satisfies(&s, &inp, &exec));
    }
    true
}

proof fn lemma_const_missing_write_fails(s: &OpSpec, inp: &InputState, exec: &Execution)
    requires
        const_out_layout(s),
        forall|id: u32, coords: Shape|
            #![trigger (exec.writes)(id, coords)]
            (exec.writes)(id, coords) == 0nat,
    ensures
        !effects_satisfied(s, inp, exec),
{
    lemma_one_shape(s, inp);
    assert(buffer_shape(s, inp, 0) == seq![1int]);
    assert(inside(buffer_shape(s, inp, 0), seq![0int]));
    assert((exec.writes)(0u32, seq![0int]) == 0nat);
    assert(access_at(s, 0) == Some(Access::Out));
    assert(null_slot_protected_at(s, 0) == false);
    if effects_satisfied(s, inp, exec) {
        assert((exec.writes)(0u32, seq![0int]) == 1nat);
        assert(false);
    }
    assert(!effects_satisfied(s, inp, exec));
}

pub fn check_missing_write_fails() -> (ok: bool)
    ensures
        ok,
{
    let s = const_out_spec();
    proof {
        let inp = InputState {
            dims: |id: u32| 0int,
            scalar_bits: |id: u32| 0int,
            tensors: |id: u32| bit_tensor(Seq::empty(), true, |p: Shape| 0int),
        };
        let exec = Execution {
            acc_dtype: Storage::F32,
            bits: |id: u32, coords: Seq<int>| 3,
            writes: |id: u32, coords: Seq<int>| 0nat,
        };
        assert forall|id: u32, coords: Shape|
            #![trigger (exec.writes)(id, coords)]
            (exec.writes)(id, coords) == 0nat by {}
        assert forall|id: u32, coords: Shape|
            #![trigger (exec.bits)(id, coords)]
            (exec.bits)(id, coords) == 3 by {}
        lemma_const_spec_valid(&s);
        lemma_const_exec_numeric(&s, &inp, &exec);
        lemma_const_missing_write_fails(&s, &inp, &exec);
        assert(!effects_satisfied(&s, &inp, &exec));
        assert(!run_obligations(&s, &inp, &exec));
        assert(!satisfies(&s, &inp, &exec));
    }
    true
}

pub fn check_accumulator_fails() -> (ok: bool)
    ensures
        ok,
{
    let s = const_out_spec();
    proof {
        let inp = InputState {
            dims: |id: u32| 0int,
            scalar_bits: |id: u32| 0int,
            tensors: |id: u32| bit_tensor(Seq::empty(), true, |p: Shape| 0int),
        };
        let exec = Execution {
            acc_dtype: Storage::F16,
            bits: |id: u32, coords: Seq<int>| 3,
            writes: |id: u32, coords: Seq<int>|
                if id == 0u32 && coords.len() == 1 && coords[0] == 0 {
                    1nat
                } else {
                    0nat
                },
        };
        assert forall|id: u32, coords: Shape|
            #![trigger (exec.bits)(id, coords)]
            (exec.bits)(id, coords) == 3 by {}
        assert forall|id: u32, coords: Shape|
            #![trigger (exec.writes)(id, coords)]
            (exec.writes)(id, coords) == (if id == 0u32 && coords.len() == 1 && coords[0] == 0 {
                1nat
            } else {
                0nat
            }) by {}
        lemma_const_spec_valid(&s);
        lemma_const_exec_effects(&s, &inp, &exec);
        lemma_const_exec_numeric(&s, &inp, &exec);
        assert(!acc_dtype_ok(Storage::F16, Storage::F32));
        assert(!acc_dtype_satisfied(&s, &exec));
        assert(!run_obligations(&s, &inp, &exec));
        assert(!satisfies(&s, &inp, &exec));
    }
    true
}

pub fn check_multi_output_inout_satisfiable() -> (ok: bool)
    ensures
        ok,
{
    let s = multi_spec();
    proof {
        let inp = multi_input();
        let exec = multi_exec_complete();
        lemma_multi_input_ok(&s);
        assert(domain_assumptions(&s, &inp));
        assert(constraints_hold(&s, &inp));
        assert(input_valid(&s, &inp));
        assert forall|p: Shape|
            #![trigger (exec.bits)(0u32, p)]
            inside(buffer_shape(&s, &inp, 0), p) ==> (exec.bits)(0u32, p) == old_bits(
                &inp,
                0,
                p,
            ) by {
            assert(buffer_shape(&s, &inp, 0) == seq![1int]);
            if inside(seq![1int], p) {
                assert(p.len() == 1 && p[0] == 0);
                assert(old_bits(&inp, 0, p) == 4);
            }
        }
        assert forall|p: Shape|
            #![trigger (exec.bits)(1u32, p)]
            inside(buffer_shape(&s, &inp, 1), p) ==> (exec.bits)(1u32, p) == old_bits(
                &inp,
                1,
                p,
            ) by {
            assert(buffer_shape(&s, &inp, 1) == seq![2int]);
            if inside(seq![2int], p) {
                assert(old_bits(&inp, 1, p) == 5);
            }
        }
        assert forall|id: u32, coords: Shape|
            #![trigger (exec.writes)(id, coords)]
            (exec.writes)(id, coords) == (if id == 1u32 && coords.len() == 1 && coords[0] == 1 {
                1nat
            } else if (id == 2u32 || id == 3u32) && coords.len() == 1 && coords[0] == 0 {
                1nat
            } else {
                0nat
            }) by {}
        assert forall|p: Shape| #![trigger (exec.bits)(1u32, p)] (exec.bits)(1u32, p) == 5 by {}
        assert forall|p: Shape| #![trigger (exec.bits)(2u32, p)] (exec.bits)(2u32, p) == 7 by {}
        assert forall|p: Shape| #![trigger (exec.bits)(3u32, p)] (exec.bits)(3u32, p) == 9 by {}
        lemma_multi_effects_ok(&s, &inp, &exec);
        lemma_multi_numeric_ok(&s, &inp, &exec);
        assert(acc_dtype_satisfied(&s, &exec));
        assert(run_obligations(&s, &inp, &exec));
        assert(spec_valid(&s));
        assert(satisfies(&s, &inp, &exec));
    }
    true
}

pub fn check_protected_write_fails() -> (ok: bool)
    ensures
        ok,
{
    let s = multi_spec();
    proof {
        let inp = multi_input();
        let exec = multi_exec_protected();
        lemma_multi_input_ok(&s);
        lemma_multi_shapes(&s, &inp);
        assert(buffer_shape(&s, &inp, 1) == seq![2int]);
        assert(inside(seq![2int], seq![0int]));
        assert(protected_location(&s, 1, seq![0int]));
        assert((exec.writes)(1u32, seq![0int]) == 1nat);
        assert forall|p: Shape| #![trigger (exec.bits)(1u32, p)] (exec.bits)(1u32, p) == 5 by {}
        assert forall|p: Shape| #![trigger (exec.bits)(2u32, p)] (exec.bits)(2u32, p) == 7 by {}
        assert forall|p: Shape| #![trigger (exec.bits)(3u32, p)] (exec.bits)(3u32, p) == 9 by {}
        lemma_multi_numeric_ok(&s, &inp, &exec);
        if effects_satisfied(&s, &inp, &exec) {
            assert((exec.writes)(1u32, seq![0int]) == 0nat);
            assert(false);
        }
        assert(!effects_satisfied(&s, &inp, &exec));
        assert(!run_obligations(&s, &inp, &exec));
        assert(spec_valid(&s));
        assert(!satisfies(&s, &inp, &exec));
    }
    true
}

pub fn check_missing_inout_write_fails() -> (ok: bool)
    ensures
        ok,
{
    let s = multi_spec();
    proof {
        let inp = multi_input();
        let exec = multi_exec_missing_inout();
        lemma_multi_input_ok(&s);
        lemma_multi_shapes(&s, &inp);
        assert(buffer_shape(&s, &inp, 3) == seq![1int]);
        assert(inside(seq![1int], seq![0int]));
        assert(old_bits(&inp, 3, seq![0int]) == 9);
        assert((exec.bits)(3u32, seq![0int]) == 9);
        assert((exec.writes)(3u32, seq![0int]) == 0nat);
        assert forall|p: Shape| #![trigger (exec.bits)(1u32, p)] (exec.bits)(1u32, p) == 5 by {}
        assert forall|p: Shape| #![trigger (exec.bits)(2u32, p)] (exec.bits)(2u32, p) == 7 by {}
        assert forall|p: Shape| #![trigger (exec.bits)(3u32, p)] (exec.bits)(3u32, p) == 9 by {}
        lemma_multi_numeric_ok(&s, &inp, &exec);
        if effects_satisfied(&s, &inp, &exec) {
            assert(!protected_location(&s, 3, seq![0int]));
            assert((exec.writes)(3u32, seq![0int]) == 1nat);
            assert(false);
        }
        assert(!effects_satisfied(&s, &inp, &exec));
        assert(!run_obligations(&s, &inp, &exec));
        assert(spec_valid(&s));
        assert(!satisfies(&s, &inp, &exec));
    }
    true
}

fn missing_tolerance_spec() -> (s: OpSpec)
    ensures
        !well_formed(&s),
{
    let s = OpSpec {
        domain: Domain {
            dims: vec![],
            scalars: vec![],
            buffers:
                vec![BufferDecl {
                dtype: Storage::U8,
                shape: vec![Extent::Const { val: 1 }],
                value_range: None,
                elem_invariant: None,
            }],
            constraints: vec![],
        },
        math: int_math(3),
        numerics: Numerics {
            mode: Mode::ExactAlgebraic,
            min_acc_dtype: Storage::F32,
            require_finite: true,
            default_tolerance: None,
            output_tolerance: vec![None],
        },
        effects: Effects { access: vec![Access::Out], null_slot_protected: vec![false] },
    };
    proof {
        assert(s.numerics.default_tolerance is None);
        assert(!numerics_well_formed(&s));
        assert(!well_formed(&s));
    }
    s
}

pub fn check_missing_tolerance_rejected() -> (ok: bool)
    ensures
        ok,
{
    let _s = missing_tolerance_spec();
    true
}

fn bad_reference_spec() -> (s: OpSpec)
    ensures
        !well_formed(&s),
{
    let s = OpSpec {
        domain: Domain {
            dims: vec![],
            scalars: vec![],
            buffers:
                vec![
                BufferDecl {
                    dtype: Storage::U8,
                    shape: vec![Extent::Const { val: 1 }],
                    value_range: None,
                    elem_invariant: None,
                },
                BufferDecl {
                    dtype: Storage::U8,
                    shape: vec![Extent::Const { val: 1 }],
                    value_range: None,
                    elem_invariant: None,
                },
            ],
            constraints: vec![],
        },
        math: Math {
            nodes:
                vec![
                Expr::IntLit { int_val: 0 },
                Expr::Read { buf: 7, index: ValueId { node: 0, output: 0 } },
            ],
            outputs: vec![OutputDef { target: 1, body: ValueId { node: 1, output: 0 } }],
        },
        numerics: Numerics {
            mode: Mode::ExactAlgebraic,
            min_acc_dtype: Storage::F32,
            require_finite: true,
            default_tolerance: Some(TolerancePolicy::ExactBits),
            output_tolerance: vec![None, None],
        },
        effects: Effects {
            access: vec![Access::In, Access::Out],
            null_slot_protected: vec![false, false],
        },
    };
    proof {
        reveal_with_fuel(expr_sort, 2);
        assert(graph_ordered(s.math.nodes@));
        assert(node_at(s.math.nodes@, s.math.outputs@[0].body) == Some(
            Expr::Read { buf: 7, index: ValueId { node: 0, output: 0 } },
        ));
        assert(expr_sort(&s, 1, Seq::empty(), &s.math.outputs@[0].body) == None);
        assert(!output_def_well_formed(&s, 1, &s.math.outputs@[0].body));
        if math_well_formed(&s) {
            assert(0 <= 0 && 0 < s.math.outputs@.len());
            assert(s.math.outputs@[0].target == 1);
            assert(output_def_well_formed(&s, 1, &s.math.outputs@[0].body));
            assert(false);
        }
        assert(!math_well_formed(&s));
        assert(!well_formed(&s));
    }
    s
}

pub fn check_undefined_reference_rejected() -> (ok: bool)
    ensures
        ok,
{
    let _s = bad_reference_spec();
    true
}

proof fn lemma_real_dy_zero_exp(v: i128)
    ensures
        real_dy(CoreDy { m: v, e: 0i64 }) == v as real,
{
    lemma_pow2_small();
    let d = CoreDy { m: v, e: 0i64 };
    number_proofs::lemma_dy_to_rat_def(d);
    let r = verimath_model::dy_to_rat(d);
    assert(r.num == (v as int) * (pow2(0) as int));
    assert(r.den == 1nat);
    assert(pow2(0) as int == 1);
    assert(r.num == v as int);
    assert(r.num as real == v as real);
    assert(r.den as real == 1real);
    assert(real_dy(d) == r.num as real / r.den as real);
    assert(r.num as real / r.den as real == v as real);
}

proof fn lemma_real_dy_neg_quarter()
    ensures
        real_dy(CoreDy { m: -1i128, e: -2i64 }) == -0.25real,
{
    lemma_pow2_small();
    let d = CoreDy { m: -1i128, e: -2i64 };
    number_proofs::lemma_dy_to_rat_def(d);
    let r = verimath_model::dy_to_rat(d);
    assert(r.num == -1);
    assert(r.den == 4nat);
    assert(r.num as real == -1real);
    assert(r.den as real == 4real);
    assert(real_dy(d) == r.num as real / r.den as real);
    assert(r.num as real / r.den as real == (-1real) / 4real);
    assert((-1real) / 4real == -0.25real);
}

proof fn lemma_u8_nearest_boundaries()
    ensures
        Storage::U8.nearest_ok(200real),
        Storage::U8.nearest(200real) == 200,
        Storage::U8.nearest_ok(255real),
        Storage::U8.nearest(255real) == 255,
        Storage::U8.nearest_ok(-1real),
        Storage::U8.nearest(-1real) == 0,
        Storage::U8.nearest_candidate(200, 200real),
        Storage::U8.nearest_candidate(255, 255real),
        Storage::U8.nearest_candidate(0, -1real),
        forall|c: int| #[trigger] Storage::U8.nearest_candidate(c, 200real) ==> c == 200,
        forall|c: int| #[trigger] Storage::U8.nearest_candidate(c, 255real) ==> c == 255,
        forall|c: int| #[trigger] Storage::U8.nearest_candidate(c, -1real) ==> c == 0,
{
    lemma_pow2_small();
    assert(Storage::U8.integer());
    assert(Storage::U8.finite(200));
    assert(Storage::U8.finite(255));
    assert(Storage::U8.finite(0));
    assert(Storage::U8.decode(200) == 200real);
    assert(Storage::U8.decode(255) == 255real);
    assert(Storage::U8.decode(0) == 0real);
    assert(Storage::U8.nearest_candidate(200, 200real));
    assert(Storage::U8.nearest_candidate(255, 255real));
    assert(Storage::U8.nearest_candidate(0, -1real));
    assert forall|c: int| #[trigger] Storage::U8.nearest_candidate(c, 200real) implies c == 200 by {
        assert(0 <= c < 256);
        assert(Storage::U8.decode(c) == c as real);
        assert(abs(c as real - 200real) <= 0real);
    }
    assert forall|c: int| #[trigger] Storage::U8.nearest_candidate(c, 255real) implies c == 255 by {
        assert(0 <= c < 256);
        assert(Storage::U8.decode(c) == c as real);
        assert(abs(c as real - 255real) <= 0real);
    }
    assert forall|c: int| #[trigger] Storage::U8.nearest_candidate(c, -1real) implies c == 0 by {
        assert(0 <= c < 256);
        assert(Storage::U8.decode(c) == c as real);
        assert(abs(c as real + 1real) <= 1real);
    }
    assert(Storage::U8.nearest(200real) == 200);
    assert(Storage::U8.nearest(255real) == 255);
    assert(Storage::U8.nearest(-1real) == 0);
    assert(Storage::U8.nearest_ok(200real));
    assert(Storage::U8.nearest_ok(255real));
    assert(Storage::U8.nearest_ok(-1real));
}

proof fn lemma_i32_nearest_zero()
    ensures
        Storage::I32.nearest_ok(-0.25real),
        Storage::I32.nearest(-0.25real) == 0,
        Storage::I32.decode(Storage::I32.nearest(-0.25real)) == 0real,
        Storage::I32.nearest_candidate(0, -0.25real),
        forall|c: int| #[trigger] Storage::I32.nearest_candidate(c, -0.25real) ==> c == 0,
{
    lemma2_to64();
    assert(pow2(31) == 0x80000000);
    assert(pow2(32) == 0x100000000);
    assert(Storage::I32.sign_bit() == 0x80000000);
    assert(Storage::I32.integer());
    assert(Storage::I32.finite(0));
    assert(Storage::I32.decode(0) == 0real);
    assert forall|c: int| Storage::I32.finite(c) implies abs(Storage::I32.decode(0) - (-0.25real))
        <= abs(Storage::I32.decode(c) - (-0.25real)) && (abs(Storage::I32.decode(0) - (-0.25real))
        == abs(Storage::I32.decode(c) - (-0.25real)) && c % 2 == 0 ==> 0int % 2 == 0) by {
        let db = abs(Storage::I32.decode(0) - (-0.25real));
        let dc = abs(Storage::I32.decode(c) - (-0.25real));
        assert(0 <= c < 0x100000000);
        if c >= 0x80000000 {
            assert(Storage::I32.decode(c) == (c - 0x100000000) as real);
            assert(c - 0x100000000 <= -1);
            assert(dc >= 0.75real);
        } else {
            assert(Storage::I32.decode(c) == c as real);
            assert(c >= 0);
            assert(dc >= 0.25real);
        }
    }
    assert(Storage::I32.nearest_candidate(0, -0.25real));
    assert forall|c: int| #[trigger] Storage::I32.nearest_candidate(c, -0.25real) implies c
        == 0 by {
        assert(Storage::I32.finite(c));
        assert(Storage::I32.decode(c) == c as real || Storage::I32.decode(c) == (c
            - 0x100000000) as real);
        if c >= 0x80000000 {
            assert(Storage::I32.decode(c) == (c - 0x100000000) as real);
            assert(c - 0x100000000 <= -1);
            assert(abs(Storage::I32.decode(c) + 0.25real) <= 0.25real);
            assert(false);
        } else {
            assert(Storage::I32.decode(c) == c as real);
            assert(abs(c as real + 0.25real) <= 0.25real);
            assert(c == 0);
        }
    }
    assert(Storage::I32.nearest(-0.25real) == 0);
    assert(Storage::I32.nearest_ok(-0.25real));
}

pub open spec fn no_tensor_input() -> InputState {
    InputState {
        dims: |id: u32| 0int,
        scalar_bits: |id: u32| 0int,
        tensors: |id: u32| bit_tensor(Seq::empty(), true, |p: Shape| 0int),
    }
}

spec fn result(node: u32) -> ValueId {
    ValueId { node, output: 0 }
}

pub fn check_integer_quantize_cast_boundaries() -> (ok: bool)
    ensures
        ok,
{
    let s = const_out_spec();
    proof {
        let nodes = seq![
            Expr::RealLit { real_val: CoreDy { m: 255, e: 0 } },
            Expr::RealLit { real_val: CoreDy { m: -1i128, e: 0 } },
            Expr::RealLit { real_val: CoreDy { m: -1i128, e: -2i64 } },
            Expr::Quantize { to: Storage::U8, arg: result(0) },
            Expr::Quantize { to: Storage::U8, arg: result(1) },
            Expr::Quantize { to: Storage::I32, arg: result(2) },
            Expr::Cast { to: Storage::U8, arg: result(0) },
            Expr::Cast { to: Storage::U8, arg: result(1) },
            Expr::Cast { to: Storage::I32, arg: result(2) },
        ];
        assert(graph_ordered(nodes));
        lemma_real_dy_zero_exp(255i128);
        lemma_real_dy_zero_exp(-1i128);
        lemma_real_dy_neg_quarter();
        lemma_u8_nearest_boundaries();
        lemma_i32_nearest_zero();
        let inp = no_tensor_input();
        let coords = seq![0int];
        reveal_with_fuel(eval_node, 2);
        assert(eval_node(&s, nodes, &inp, coords, Seq::empty(), &result(3)) == Value::Int(255));
        assert(eval_node(&s, nodes, &inp, coords, Seq::empty(), &result(4)) == Value::Int(0));
        assert(eval_node(&s, nodes, &inp, coords, Seq::empty(), &result(5)) == Value::Int(0));
        assert(eval_node(&s, nodes, &inp, coords, Seq::empty(), &result(6)) == Value::Real(
            Number { x: 255real, mag: 255real, valid: true },
        ));
        assert(eval_node(&s, nodes, &inp, coords, Seq::empty(), &result(7)) == Value::Real(
            Number { x: 0real, mag: 1real, valid: true },
        ));
        assert(eval_node(&s, nodes, &inp, coords, Seq::empty(), &result(8)) == Value::Real(
            Number { x: 0real, mag: 0.25real, valid: true },
        ));
        assert(reference_value_defined(Storage::U8, Value::Int(255)));
        assert(reference_bits_defined(Storage::U8, Value::Int(255)));
        assert(reference_bits(Storage::U8, Value::Int(255)) == 255);
    }
    true
}

pub open spec fn empty_math_layout(s: &OpSpec) -> bool {
    &&& s.domain.dims@.len() == 0
    &&& s.domain.scalars@.len() == 0
    &&& s.domain.buffers@.len() == 0
    &&& s.domain.constraints@.len() == 0
    &&& graph_ordered(s.math.nodes@)
    &&& s.math.outputs@.len() == 0
    &&& s.numerics.mode == Mode::ExactAlgebraic
    &&& s.numerics.min_acc_dtype == Storage::F32
    &&& s.numerics.require_finite
    &&& s.numerics.default_tolerance == Some(TolerancePolicy::ExactBits)
    &&& s.numerics.output_tolerance@.len() == 0
    &&& s.effects.access@.len() == 0
    &&& s.effects.null_slot_protected@.len() == 0
}

fn empty_math_spec() -> (s: OpSpec)
    ensures
        empty_math_layout(&s),
{
    OpSpec {
        domain: Domain { dims: vec![], scalars: vec![], buffers: vec![], constraints: vec![] },
        math: Math { nodes: vec![], outputs: vec![] },
        numerics: Numerics {
            mode: Mode::ExactAlgebraic,
            min_acc_dtype: Storage::F32,
            require_finite: true,
            default_tolerance: Some(TolerancePolicy::ExactBits),
            output_tolerance: vec![],
        },
        effects: Effects { access: vec![], null_slot_protected: vec![] },
    }
}

pub fn check_empty_math_rejected() -> (ok: bool)
    ensures
        ok,
{
    let s = empty_math_spec();
    proof {
        assert(empty_math_layout(&s));
        assert(domain_well_formed(&s));
        assert(numerics_well_formed(&s));
        assert(effects_well_formed(&s));
        assert(!math_well_formed(&s));
        assert(!well_formed(&s));
        assert(!spec_valid(&s));
        let inp = no_tensor_input();
        let exec = Execution {
            acc_dtype: Storage::F32,
            bits: |id: u32, coords: Seq<int>| 0int,
            writes: |id: u32, coords: Seq<int>| 0nat,
        };
        assert(!input_valid(&s, &inp));
        assert(forall|bi: u32, coords: Shape|
            #![trigger (exec.writes)(bi, coords)]
            (exec.writes)(bi, coords) == 0nat);
        assert(run_obligations(&s, &inp, &exec));
        assert(!satisfies(&s, &inp, &exec));
    }
    true
}

pub fn check_undeclared_write_fails() -> (ok: bool)
    ensures
        ok,
{
    let s = const_out_spec();
    proof {
        let inp = no_tensor_input();
        let exec = Execution {
            acc_dtype: Storage::F32,
            bits: |id: u32, coords: Seq<int>| 3,
            writes: |id: u32, coords: Seq<int>|
                if id == 0u32 && coords.len() == 1 && coords[0] == 0 {
                    1nat
                } else if id == 1u32 && coords.len() == 1 && coords[0] == 0 {
                    1nat
                } else {
                    0nat
                },
        };
        lemma_const_spec_valid(&s);
        lemma_const_exec_numeric(&s, &inp, &exec);
        assert(forall|p: Shape| #![trigger (exec.bits)(0u32, p)] (exec.bits)(0u32, p) == 3);
        assert((exec.writes)(1u32, seq![0int]) == 1nat);
        if effects_satisfied(&s, &inp, &exec) {
            assert((1u32 as int) >= s.domain.buffers@.len());
            assert((exec.writes)(1u32, seq![0int]) == 0nat);
            assert(false);
        }
        assert(!effects_satisfied(&s, &inp, &exec));
        assert(!run_obligations(&s, &inp, &exec));
        assert(!satisfies(&s, &inp, &exec));
    }
    true
}

pub fn check_protected_out_rejected() -> (ok: bool)
    ensures
        ok,
{
    let s = OpSpec {
        domain: Domain {
            dims: vec![],
            scalars: vec![],
            buffers:
                vec![BufferDecl {
                dtype: Storage::U8,
                shape: vec![Extent::Const { val: 1 }],
                value_range: None,
                elem_invariant: None,
            }],
            constraints: vec![],
        },
        math: int_math(5),
        numerics: Numerics {
            mode: Mode::ExactAlgebraic,
            min_acc_dtype: Storage::F32,
            require_finite: true,
            default_tolerance: Some(TolerancePolicy::ExactBits),
            output_tolerance: vec![None],
        },
        effects: Effects { access: vec![Access::Out], null_slot_protected: vec![true] },
    };
    proof {
        assert(s.effects.access@[0] == Access::Out);
        assert(null_slot_protected_at(&s, 0));
        assert(s.domain.buffers@[0].shape@.len() > 0);
        assert(!effects_well_formed(&s));
        assert(!well_formed(&s));
        assert(!spec_valid(&s));
    }
    true
}

pub open spec fn protected_inout_layout(s: &OpSpec) -> bool {
    &&& s.domain.dims@.len() == 0
    &&& s.domain.scalars@.len() == 0
    &&& s.domain.constraints@.len() == 0
    &&& s.domain.buffers@.len() == 1
    &&& s.domain.buffers@[0].dtype == Storage::U8
    &&& s.domain.buffers@[0].shape@.len() == 1
    &&& s.domain.buffers@[0].shape@[0] == Extent::Const { val: 1 }
    &&& s.domain.buffers@[0].value_range is None
    &&& s.domain.buffers@[0].elem_invariant is None
    &&& s.effects.access@.len() == 1
    &&& s.effects.access@[0] == Access::InOut
    &&& s.effects.null_slot_protected@.len() == 1
    &&& s.effects.null_slot_protected@[0] == true
    &&& s.math.outputs@.len() == 1
    &&& s.math.outputs@[0].target == 0
    &&& graph_ordered(s.math.nodes@)
    &&& node_at(s.math.nodes@, s.math.outputs@[0].body) == Some(Expr::IntLit { int_val: 9 })
    &&& s.numerics.mode == Mode::ExactAlgebraic
    &&& s.numerics.min_acc_dtype == Storage::F32
    &&& s.numerics.require_finite
    &&& match s.numerics.default_tolerance {
        Some(TolerancePolicy::ExactBits) => true,
        _ => false,
    }
    &&& s.numerics.output_tolerance@.len() == 1
    &&& s.numerics.output_tolerance@[0] is None
}

fn protected_inout_spec() -> (s: OpSpec)
    ensures
        protected_inout_layout(&s),
        well_formed(&s),
        spec_valid(&s),
{
    let s = OpSpec {
        domain: Domain {
            dims: vec![],
            scalars: vec![],
            buffers:
                vec![BufferDecl {
                dtype: Storage::U8,
                shape: vec![Extent::Const { val: 1 }],
                value_range: None,
                elem_invariant: None,
            }],
            constraints: vec![],
        },
        math: int_math(9),
        numerics: Numerics {
            mode: Mode::ExactAlgebraic,
            min_acc_dtype: Storage::F32,
            require_finite: true,
            default_tolerance: Some(TolerancePolicy::ExactBits),
            output_tolerance: vec![None],
        },
        effects: Effects { access: vec![Access::InOut], null_slot_protected: vec![true] },
    };
    proof {
        assert(s.domain.buffers@[0].shape@.len() == 1);
        assert(s.domain.buffers@[0].shape@[0] == Extent::Const { val: 1 });
        assert(protected_inout_layout(&s));
        lemma_pi_spec_valid(&s);
    }
    s
}

pub open spec fn pi_input(v: int) -> InputState {
    InputState {
        dims: |id: u32| 0int,
        scalar_bits: |id: u32| 0int,
        tensors: |id: u32| bit_tensor(seq![1int], true, |p: Shape| v),
    }
}

proof fn lemma_pi_well_formed(s: &OpSpec)
    requires
        protected_inout_layout(s),
    ensures
        well_formed(s),
{
    assert(extent_well_formed(s.domain.dims@, Extent::Const { val: 1 }));
    assert(shape_well_formed(s.domain.dims@, s.domain.buffers@[0].shape@));
    assert(buffer_well_formed(s, 0));
    assert forall|bid: int|
        #![trigger s.domain.buffers@[bid]]
        0 <= bid < s.domain.buffers@.len() implies buffer_well_formed(s, bid) by {
        assert(bid == 0);
    }
    assert forall|id: int|
        #![trigger s.domain.dims@[id]]
        0 <= id < s.domain.dims@.len() implies dim_bound_well_formed(s.domain.dims@[id]) by {}
    assert forall|sid: int|
        #![trigger s.domain.scalars@[sid]]
        0 <= sid < s.domain.scalars@.len() implies scalar_well_formed(s, sid) by {}
    assert forall|ci: int|
        #![trigger s.domain.constraints@[ci]]
        0 <= ci < s.domain.constraints@.len() implies expr_sort(
        s,
        0,
        Seq::empty(),
        &s.domain.constraints@[ci],
    ) == Some(Sort::Bool) by {}
    assert(domain_well_formed(s));
    reveal_with_fuel(expr_sort, 2);
    assert(scalar_sort(Storage::U8) == Sort::Int);
    assert(expr_sort(s, 1, Seq::empty(), &s.math.outputs@[0].body) == Some(Sort::Int));
    assert(output_def_well_formed(s, 0, &s.math.outputs@[0].body));
    assert(s.math.outputs@.len() > 0);
    assert forall|oi: int|
        #![trigger s.math.outputs@[oi]]
        0 <= oi < s.math.outputs@.len() implies output_def_well_formed(
        s,
        s.math.outputs@[oi].target,
        &s.math.outputs@[oi].body,
    ) by {
        assert(oi == 0);
    }
    assert forall|oi: int, oj: int|
        #![trigger s.math.outputs@[oi], s.math.outputs@[oj]]
        0 <= oi < s.math.outputs@.len() && 0 <= oj < s.math.outputs@.len() && oi
            != oj implies s.math.outputs@[oi].target != s.math.outputs@[oj].target by {}
    assert forall|bid: int|
        #![trigger s.domain.buffers@[bid]]
        0 <= bid < s.domain.buffers@.len() implies match access_at(s, bid) {
        Some(Access::Out) | Some(Access::InOut) => exists|oi: int|
            0 <= oi < s.math.outputs@.len() && s.math.outputs@[oi].target == bid,
        Some(Access::In) => true,
        None => false,
    } by {
        assert(bid == 0);
        assert(exists|oi: int|
            0 <= oi < s.math.outputs@.len() && s.math.outputs@[oi].target == bid);
    }
    assert(math_well_formed(s));
    assert(policy_well_formed(&TolerancePolicy::ExactBits));
    assert(policy_allowed_for_mode(Mode::ExactAlgebraic, &TolerancePolicy::ExactBits));
    assert(policy_allowed_for_output(
        Mode::ExactAlgebraic,
        Storage::U8,
        &TolerancePolicy::ExactBits,
    ));
    assert forall|bid: int|
        #![trigger s.domain.buffers@[bid], s.numerics.output_tolerance@[bid]]
        0 <= bid < s.domain.buffers@.len() implies {
        let b = &s.domain.buffers@[bid];
        match access_at(s, bid) {
            Some(Access::In) => s.numerics.output_tolerance@[bid] is None,
            Some(Access::Out) | Some(Access::InOut) => {
                match s.numerics.output_tolerance@[bid] {
                    Some(p) => policy_well_formed(&p) && policy_allowed_for_output(
                        s.numerics.mode,
                        b.dtype,
                        &p,
                    ),
                    None => match s.numerics.default_tolerance {
                        Some(p) => policy_allowed_for_output(s.numerics.mode, b.dtype, &p),
                        None => false,
                    },
                }
            },
            None => false,
        }
    } by {
        assert(bid == 0);
    }
    assert(numerics_well_formed(s));
    assert forall|bid: int|
        #![trigger s.domain.buffers@[bid], s.effects.null_slot_protected@[bid]]
        0 <= bid < s.domain.buffers@.len() implies {
        let b = &s.domain.buffers@[bid];
        match access_at(s, bid) {
            Some(acc) => !null_slot_protected_at(s, bid) || (b.shape@.len() > 0
                && matches!(
                acc,
                Access::InOut,
            )),
            None => false,
        }
    } by {
        assert(bid == 0);
        assert(s.effects.access@[0] == Access::InOut);
    }
    assert(effects_well_formed(s));
    assert(well_formed(s));
}

proof fn lemma_pi_input_ok(s: &OpSpec, v: int)
    requires
        protected_inout_layout(s),
        0 <= v < 256,
    ensures
        domain_assumptions(s, &pi_input(v)),
        constraints_hold(s, &pi_input(v)),
{
    lemma_pow2_small();
    assert(buffer_shape(s, &pi_input(v), 0) =~= seq![1int]);
    assert(positive(buffer_shape(s, &pi_input(v), 0)));
    assert(((pi_input(v).tensors)(0u32)).defined);
    assert(((pi_input(v).tensors)(0u32)).dims == seq![1int]);
    assert(input_bits_value_ok(Storage::U8, v, None));
    assert forall|p: Shape| inside(buffer_shape(s, &pi_input(v), 0), p) implies input_bits_value_ok(
        Storage::U8,
        #[trigger] ((pi_input(v).tensors)(0u32).at)(p),
        None,
    ) by {
        assert(((pi_input(v).tensors)(0u32).at)(p) == v);
    }
    assert(buffer_input_ok(s, &pi_input(v), 0));
    assert forall|bid: int|
        #![trigger s.domain.buffers@[bid]]
        0 <= bid < s.domain.buffers@.len() implies buffer_input_ok(s, &pi_input(v), bid) by {
        assert(bid == 0);
    }
    assert forall|id: int|
        #![trigger s.domain.dims@[id]]
        0 <= id < s.domain.dims@.len() implies dim_assignment_ok(s, &pi_input(v), id) by {}
    assert forall|sid: int|
        #![trigger s.domain.scalars@[sid]]
        0 <= sid < s.domain.scalars@.len() implies scalar_input_ok(s, &pi_input(v), sid) by {}
    assert(domain_assumptions(s, &pi_input(v)));
    assert(constraints_hold(s, &pi_input(v)));
}

proof fn lemma_pi_spec_valid(s: &OpSpec)
    requires
        protected_inout_layout(s),
    ensures
        well_formed(s),
        spec_valid(s),
{
    lemma_pi_well_formed(s);
    lemma_pow2_small();
    lemma_pi_input_ok(s, 4);
    assert(domain_assumptions(s, &pi_input(4)));
    assert(constraints_hold(s, &pi_input(4)));
    assert(input_domain_nonempty(s));
    assert(constraints_defined(s));
    assert forall|inp: InputState|
        domain_assumptions(s, &inp) && constraints_hold(s, &inp) implies outputs_defined(
        s,
        &inp,
    ) by {
        assert(buffer_input_ok(s, &inp, 0));
        assert(buffer_shape(s, &inp, 0) =~= seq![1int]);
        assert(positive(buffer_shape(s, &inp, 0)));
        reveal_with_fuel(eval_node, 2);
        assert(eval_expr(s, &inp, seq![0int], Seq::empty(), &s.math.outputs@[0].body) == Value::Int(
            9,
        ));
        assert(reference_value_defined(Storage::U8, Value::Int(9)));
        assert forall|p: Shape| inside(buffer_shape(s, &inp, 0), p) implies reference_value_defined(
            Storage::U8,
            eval_expr(s, &inp, p, Seq::empty(), &s.math.outputs@[0].body),
        ) by {
            assert(eval_expr(s, &inp, p, Seq::empty(), &s.math.outputs@[0].body) == Value::Int(9));
        }
        assert forall|oi: int|
            #![trigger s.math.outputs@[oi]]
            0 <= oi < s.math.outputs@.len() implies {
            let o = s.math.outputs@[oi];
            if 0 <= o.target < s.domain.buffers@.len() {
                let b = &s.domain.buffers@[o.target as int];
                let sh = buffer_shape(s, &inp, o.target as int);
                positive(sh) && forall|p: Shape|
                    inside(sh, p) ==> reference_value_defined(
                        b.dtype,
                        eval_expr(s, &inp, p, Seq::empty(), &o.body),
                    )
            } else {
                false
            }
        } by {
            assert(oi == 0);
        }
        assert(outputs_defined(s, &inp));
    }
    assert(formula_defined(s));
    assert(spec_valid(s));
}

proof fn lemma_pi_old_bits(v: int)
    ensures
        forall|p: Shape| inside(seq![1int], p) ==> #[trigger] old_bits(&pi_input(v), 0, p) == v,
{
    assert forall|p: Shape| inside(seq![1int], p) implies old_bits(&pi_input(v), 0, p) == v by {
        assert(((pi_input(v).tensors)(0u32)).defined);
        assert(((pi_input(v).tensors)(0u32)).dims == seq![1int]);
        assert(((pi_input(v).tensors)(0u32).at)(p) == v);
    }
}

proof fn lemma_pi_effects_zero(s: &OpSpec, inp: &InputState, exec: &Execution, v: int)
    requires
        protected_inout_layout(s),
        forall|p: Shape| #![trigger (exec.bits)(0u32, p)] (exec.bits)(0u32, p) == v,
        forall|p: Shape| inside(seq![1int], p) ==> #[trigger] old_bits(inp, 0, p) == v,
        forall|id: u32, coords: Shape|
            #![trigger (exec.writes)(id, coords)]
            (exec.writes)(id, coords) == 0nat,
    ensures
        effects_satisfied(s, inp, exec),
{
    assert(buffer_shape(s, inp, 0) =~= seq![1int]);
    assert(access_at(s, 0) == Some(Access::InOut));
    assert(null_slot_protected_at(s, 0));
    assert forall|bi: u32, coords: Shape|
        #![trigger (exec.writes)(bi, coords)]
        {
            let w = (exec.writes)(bi, coords);
            if (bi as int) < s.domain.buffers@.len() {
                let sh = buffer_shape(s, inp, bi as int);
                if inside(sh, coords) {
                    match access_at(s, bi as int) {
                        Some(Access::In) => w == 0nat && (exec.bits)(bi, coords) == old_bits(
                            inp,
                            bi as int,
                            coords,
                        ),
                        Some(Access::Out) => if null_slot_protected_at(s, bi as int) && coords.len()
                            > 0 && coords[0] == 0 {
                            w == 0nat
                        } else {
                            w == 1nat
                        },
                        Some(Access::InOut) => if null_slot_protected_at(s, bi as int)
                            && coords.len() > 0 && coords[0] == 0 {
                            w == 0nat && (exec.bits)(bi, coords) == old_bits(inp, bi as int, coords)
                        } else {
                            w == 1nat
                        },
                        None => false,
                    }
                } else {
                    w == 0nat
                }
            } else {
                w == 0nat
            }
        } by {
        assert((exec.writes)(bi, coords) == 0nat);
        if (bi as int) < s.domain.buffers@.len() {
            assert(bi == 0u32);
            assert(buffer_shape(s, inp, 0) == seq![1int]);
            if inside(buffer_shape(s, inp, 0), coords) {
                assert(coords.len() == 1 && coords[0] == 0);
                assert(null_slot_protected_at(s, bi as int) && coords.len() > 0 && coords[0] == 0);
                assert((exec.bits)(bi, coords) == v);
                assert(old_bits(inp, bi as int, coords) == v);
            }
        }
    }
}

proof fn lemma_pi_mismatch_numeric_fails(s: &OpSpec, inp: &InputState, exec: &Execution)
    requires
        protected_inout_layout(s),
        (exec.bits)(0u32, seq![0int]) == 4,
    ensures
        !output_value_ok(s, inp, exec, 0, seq![0int], &s.math.outputs@[0].body),
        !outputs_numeric_satisfied(s, inp, exec),
{
    lemma_pow2_small();
    assert(buffer_shape(s, inp, 0) =~= seq![1int]);
    assert(inside(buffer_shape(s, inp, 0), seq![0int]));
    reveal_with_fuel(eval_node, 2);
    assert(eval_expr(s, inp, seq![0int], Seq::empty(), &s.math.outputs@[0].body) == Value::Int(9));
    assert(resolved_policy(s, 0) == Some(TolerancePolicy::ExactBits));
    assert(reference_bits_defined(Storage::U8, Value::Int(9)));
    assert(reference_bits(Storage::U8, Value::Int(9)) == 9);
    assert((exec.bits)(0u32, seq![0int]) == 4);
    assert(!output_value_ok(s, inp, exec, 0, seq![0int], &s.math.outputs@[0].body));
    if outputs_numeric_satisfied(s, inp, exec) {
        assert(0 <= 0 && 0 < s.math.outputs@.len());
        assert(s.math.outputs@[0].target == 0);
        assert(inside(buffer_shape(s, inp, 0), seq![0int]));
        assert(output_value_ok(s, inp, exec, 0, seq![0int], &s.math.outputs@[0].body));
        assert(false);
    }
    assert(!outputs_numeric_satisfied(s, inp, exec));
}

proof fn lemma_pi_match_numeric_ok(s: &OpSpec, inp: &InputState, exec: &Execution)
    requires
        protected_inout_layout(s),
        forall|p: Shape| #![trigger (exec.bits)(0u32, p)] (exec.bits)(0u32, p) == 9,
    ensures
        outputs_numeric_satisfied(s, inp, exec),
{
    lemma_pow2_small();
    assert(buffer_shape(s, inp, 0) =~= seq![1int]);
    reveal_with_fuel(eval_node, 2);
    assert forall|oi: int| #![trigger s.math.outputs@[oi]] 0 <= oi < s.math.outputs@.len() implies {
        let o = s.math.outputs@[oi];
        if 0 <= o.target < s.domain.buffers@.len() {
            let sh = buffer_shape(s, inp, o.target as int);
            forall|p: Shape|
                inside(sh, p) ==> output_value_ok(s, inp, exec, o.target as int, p, &o.body)
        } else {
            false
        }
    } by {
        assert(oi == 0);
        assert(buffer_shape(s, inp, 0) == seq![1int]);
        assert forall|p: Shape| inside(buffer_shape(s, inp, 0), p) implies output_value_ok(
            s,
            inp,
            exec,
            0,
            p,
            &s.math.outputs@[0].body,
        ) by {
            assert(inside(seq![1int], p));
            assert(p.len() == 1 && p[0] == 0);
            assert(eval_expr(s, inp, p, Seq::empty(), &s.math.outputs@[0].body) == Value::Int(9));
            assert((exec.bits)(0u32, p) == 9);
            assert(reference_bits_defined(Storage::U8, Value::Int(9)));
            assert(reference_bits(Storage::U8, Value::Int(9)) == 9);
            assert(resolved_policy(s, 0) == Some(TolerancePolicy::ExactBits));
            assert(Storage::U8.finite(9));
            assert(reference_finite_storable(Storage::U8, Value::Int(9)));
        }
    }
    assert(outputs_numeric_satisfied(s, inp, exec));
}

pub fn check_protected_inout_mismatch_fails() -> (ok: bool)
    ensures
        ok,
{
    let s = protected_inout_spec();
    proof {
        let inp = pi_input(4);
        let exec = Execution {
            acc_dtype: Storage::F32,
            bits: |id: u32, coords: Seq<int>| 4,
            writes: |id: u32, coords: Seq<int>| 0nat,
        };
        lemma_pi_input_ok(&s, 4);
        assert(input_valid(&s, &inp));
        lemma_pi_old_bits(4);
        assert forall|p: Shape| #![trigger (exec.bits)(0u32, p)] (exec.bits)(0u32, p) == 4 by {}
        assert forall|id: u32, coords: Shape|
            #![trigger (exec.writes)(id, coords)]
            (exec.writes)(id, coords) == 0nat by {}
        lemma_pi_effects_zero(&s, &inp, &exec, 4);
        lemma_pi_mismatch_numeric_fails(&s, &inp, &exec);
        assert(acc_dtype_satisfied(&s, &exec));
        assert(effects_satisfied(&s, &inp, &exec));
        assert(!outputs_numeric_satisfied(&s, &inp, &exec));
        assert(!run_obligations(&s, &inp, &exec));
        assert(spec_valid(&s));
        assert(input_valid(&s, &inp));
        assert(!satisfies(&s, &inp, &exec));
    }
    true
}

pub fn check_protected_inout_matching_satisfiable() -> (ok: bool)
    ensures
        ok,
{
    let s = protected_inout_spec();
    proof {
        let inp = pi_input(9);
        let exec = Execution {
            acc_dtype: Storage::F32,
            bits: |id: u32, coords: Seq<int>| 9,
            writes: |id: u32, coords: Seq<int>| 0nat,
        };
        lemma_pi_spec_valid(&s);
        lemma_pi_input_ok(&s, 9);
        assert(input_valid(&s, &inp));
        lemma_pi_old_bits(9);
        assert forall|p: Shape| #![trigger (exec.bits)(0u32, p)] (exec.bits)(0u32, p) == 9 by {}
        assert forall|id: u32, coords: Shape|
            #![trigger (exec.writes)(id, coords)]
            (exec.writes)(id, coords) == 0nat by {}
        lemma_pi_effects_zero(&s, &inp, &exec, 9);
        lemma_pi_match_numeric_ok(&s, &inp, &exec);
        assert(acc_dtype_satisfied(&s, &exec));
        assert(run_obligations(&s, &inp, &exec));
        assert(satisfies(&s, &inp, &exec));
    }
    true
}

pub open spec fn is_quantized_zero_read(s: &OpSpec, e: &ValueId, storage: Storage) -> bool {
    match node_at(s.math.nodes@, *e) {
        Some(Expr::Read { buf, index }) => {
            buf < s.domain.buffers@.len() && readable_buffer(s, buf as int)
                && s.domain.buffers@[buf as int].dtype == storage && !storage.integer() && node_at(
                s.math.nodes@,
                index,
            ) == Some(Expr::IntLit { int_val: 0 })
        },
        _ => false,
    }
}

pub open spec fn is_double_decode_of_zero_read(s: &OpSpec, e: &ValueId, storage: Storage) -> bool {
    match node_at(s.math.nodes@, *e) {
        Some(Expr::Decode { from, bits }) => from == storage && is_quantized_zero_read(
            s,
            &bits,
            storage,
        ),
        _ => false,
    }
}

pub open spec fn is_zero_code_decode(s: &OpSpec, e: &ValueId, storage: Storage) -> bool {
    match node_at(s.math.nodes@, *e) {
        Some(Expr::Decode { from, bits }) => from == storage && node_at(s.math.nodes@, bits)
            == Some(Expr::IntLit { int_val: 0 }),
        _ => false,
    }
}

/// A typed read from a quantized buffer already decodes storage bits to an ideal real.
proof fn lemma_quantized_zero_read_has_real_sort(s: &OpSpec, e: &ValueId, storage: Storage)
    requires
        is_quantized_zero_read(s, e, storage),
    ensures
        expr_sort(s, 1, Seq::empty(), e) == Some(Sort::Real),
{
    match node_at(s.math.nodes@, *e) {
        Some(Expr::Read { buf, index }) => {
            assert(buf < s.domain.buffers@.len());
            assert(readable_buffer(s, buf as int));
            assert(s.domain.buffers@[buf as int].dtype == storage);
            assert(buffer_dtype_at(s, buf as int) == storage);
            assert(!storage.integer());
            assert(scalar_sort(storage) == Sort::Real);
            assert(expr_sort(s, 1, Seq::empty(), &index) == Some(Sort::Int));
            reveal_with_fuel(expr_sort, 2);
            assert(expr_sort(s, 1, Seq::empty(), e) == Some(Sort::Real));
        },
        _ => {
            assert(false);
        },
    }
}

/// Wrapping `Decode` around a quantized typed read is ill-typed because `Decode` requires
/// an integer bit code, not a decoded ideal real.
proof fn lemma_double_decode_quantized_read_rejected(s: &OpSpec, e: &ValueId, storage: Storage)
    requires
        is_double_decode_of_zero_read(s, e, storage),
    ensures
        expr_sort(s, 1, Seq::empty(), e) == None,
{
    match node_at(s.math.nodes@, *e) {
        Some(Expr::Decode { from, bits }) => {
            assert(from == storage);
            assert(is_quantized_zero_read(s, &bits, storage));
            lemma_quantized_zero_read_has_real_sort(s, &bits, storage);
            assert(expr_sort(s, 1, Seq::empty(), &bits) == Some(Sort::Real));
            reveal_with_fuel(expr_sort, 2);
            assert(expr_sort(s, 1, Seq::empty(), e) == None);
        },
        _ => {
            assert(false);
        },
    }
}

/// `Decode` is for integer bit codes; a literal code has the storage's scalar sort.
proof fn lemma_zero_code_decode_has_real_sort(s: &OpSpec, e: &ValueId, storage: Storage)
    requires
        is_zero_code_decode(s, e, storage),
        !storage.integer(),
    ensures
        expr_sort(s, 1, Seq::empty(), e) == Some(Sort::Real),
{
    match node_at(s.math.nodes@, *e) {
        Some(Expr::Decode { from, bits }) => {
            assert(from == storage);
            assert(expr_sort(s, 1, Seq::empty(), &bits) == Some(Sort::Int));
            assert(scalar_sort(storage) == Sort::Real);
            reveal_with_fuel(expr_sort, 2);
            assert(expr_sort(s, 1, Seq::empty(), e) == Some(Sort::Real));
        },
        _ => {
            assert(false);
        },
    }
}

/// Canonical coordinates of `Storage::E2m1x2` are logical four-bit lanes. A legacy rank-one
/// packed `E2m1x2` `InOut` buffer with one packed byte maps to canonical logical shape `[2]`.
/// Slot-0 protection covers only lane `[0]`; lane `[1]` is unprotected and requires a physical
/// write, so whole-byte preservation fails `effects_satisfied`. Legacy conversion must therefore
/// reject protected rank-one packed `InOut` buffers instead of applying this mapping.
proof fn lemma_packed_rank_one_protected_two_lane_conflict(
    s: &OpSpec,
    inp: &InputState,
    exec: &Execution,
)
    requires
        0 < s.domain.buffers@.len(),
        s.domain.buffers@[0].dtype == Storage::E2m1x2,
        s.domain.buffers@[0].shape@.len() == 1,
        s.domain.buffers@[0].shape@[0] == (Extent::Const { val: 2 }),
        access_at(s, 0) == Some(Access::InOut),
        null_slot_protected_at(s, 0),
        forall|id: u32, coords: Shape|
            #![trigger (exec.writes)(id, coords)]
            (exec.writes)(id, coords) == 0nat,
    ensures
        protected_location(s, 0, seq![0int]),
        !protected_location(s, 0, seq![1int]),
        buffer_shape(s, inp, 0) =~= seq![2int],
        !effects_satisfied(s, inp, exec),
{
    assert(buffer_shape(s, inp, 0) =~= seq![2int]);
    assert(null_slot_protected_at(s, 0));
    assert(protected_location(s, 0, seq![0int]));
    assert(!protected_location(s, 0, seq![1int]));
    assert(inside(seq![2int], seq![1int]));
    assert(access_at(s, 0) == Some(Access::InOut));
    assert((exec.writes)(0u32, seq![1int]) == 0nat);
    if effects_satisfied(s, inp, exec) {
        assert((exec.writes)(0u32, seq![1int]) == 1nat);
        assert(false);
    }
    assert(!effects_satisfied(s, inp, exec));
}

proof fn lemma_u32_id_round_trip(i: int)
    requires
        0 <= i < 4294967296,
    ensures
        (i as u32) as int == i,
{
}

proof fn lemma_admitted_id_lookup_lossless(i: int, j: int)
    requires
        0 <= i < 4294967296,
        0 <= j < 4294967296,
        (i as u32) == (j as u32),
    ensures
        i == j,
{
    lemma_u32_id_round_trip(i);
    lemma_u32_id_round_trip(j);
}

proof fn lemma_declared_dim_index_round_trips(s: &OpSpec, id: int)
    requires
        domain_well_formed(s),
        0 <= id < s.domain.dims@.len(),
    ensures
        (id as u32) as int == id,
{
    assert(s.domain.dims@.len() <= 4294967296);
    lemma_u32_id_round_trip(id);
}

proof fn lemma_declared_scalar_index_round_trips(s: &OpSpec, sid: int)
    requires
        domain_well_formed(s),
        0 <= sid < s.domain.scalars@.len(),
    ensures
        (sid as u32) as int == sid,
{
    assert(s.domain.scalars@.len() <= 4294967296);
    lemma_u32_id_round_trip(sid);
}

proof fn lemma_declared_buffer_index_round_trips(s: &OpSpec, bid: int)
    requires
        domain_well_formed(s),
        0 <= bid < s.domain.buffers@.len(),
    ensures
        (bid as u32) as int == bid,
{
    assert(s.domain.buffers@.len() <= 4294967296);
    lemma_u32_id_round_trip(bid);
}

proof fn lemma_declared_dim_lookup_lossless(s: &OpSpec, i: int, j: int)
    requires
        domain_well_formed(s),
        0 <= i < s.domain.dims@.len(),
        0 <= j < s.domain.dims@.len(),
        (i as u32) == (j as u32),
    ensures
        i == j,
{
    lemma_declared_dim_index_round_trips(s, i);
    lemma_declared_dim_index_round_trips(s, j);
}

proof fn lemma_declared_scalar_lookup_lossless(s: &OpSpec, i: int, j: int)
    requires
        domain_well_formed(s),
        0 <= i < s.domain.scalars@.len(),
        0 <= j < s.domain.scalars@.len(),
        (i as u32) == (j as u32),
    ensures
        i == j,
{
    lemma_declared_scalar_index_round_trips(s, i);
    lemma_declared_scalar_index_round_trips(s, j);
}

proof fn lemma_declared_buffer_lookup_lossless(s: &OpSpec, i: int, j: int)
    requires
        domain_well_formed(s),
        0 <= i < s.domain.buffers@.len(),
        0 <= j < s.domain.buffers@.len(),
        (i as u32) == (j as u32),
    ensures
        i == j,
{
    lemma_declared_buffer_index_round_trips(s, i);
    lemma_declared_buffer_index_round_trips(s, j);
}

proof fn lemma_oversized_declaration_table_rejected(s: &OpSpec)
    requires
        s.domain.dims@.len() > 4294967296,
    ensures
        !domain_well_formed(s),
        !well_formed(s),
        !spec_valid(s),
{
    assert(s.domain.dims@.len() > 4294967296);
    assert(!(s.domain.dims@.len() <= 4294967296));
    assert(!domain_well_formed(s));
    assert(!well_formed(s));
    assert(!spec_valid(s));
}

proof fn lemma_oversized_scalar_table_rejected(s: &OpSpec)
    requires
        s.domain.scalars@.len() > 4294967296,
    ensures
        !domain_well_formed(s),
        !well_formed(s),
        !spec_valid(s),
{
    assert(s.domain.scalars@.len() > 4294967296);
    assert(!(s.domain.scalars@.len() <= 4294967296));
    assert(!domain_well_formed(s));
    assert(!well_formed(s));
    assert(!spec_valid(s));
}

proof fn lemma_oversized_buffer_table_rejected(s: &OpSpec)
    requires
        s.domain.buffers@.len() > 4294967296,
    ensures
        !domain_well_formed(s),
        !well_formed(s),
        !spec_valid(s),
{
    assert(s.domain.buffers@.len() > 4294967296);
    assert(!(s.domain.buffers@.len() <= 4294967296));
    assert(!domain_well_formed(s));
    assert(!well_formed(s));
    assert(!spec_valid(s));
}

} // verus!
