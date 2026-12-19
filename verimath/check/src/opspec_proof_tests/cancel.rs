//! Cancellation and tolerance boundary satisfiability and rejection proof tests.
use super::shared::*;
use crate::model_proofs::number as number_proofs;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use verimath_model::CoreDy;
use vstd::arithmetic::power::lemma_pow0;
use vstd::arithmetic::power2::{lemma2_to64, lemma_pow2, lemma_pow2_unfold, pow2};
use vstd::prelude::*;

verus! {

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

} // verus!
