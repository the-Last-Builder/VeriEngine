//! Empty-domain, undefined-read, missing-tolerance, and malformed-spec rejection proofs.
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

} // verus!
