//! Multi-output InOut OpSpec fixture and well-formedness proofs.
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

pub(super) fn multi_spec() -> (s: OpSpec)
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

pub(super) proof fn lemma_multi_shapes(s: &OpSpec, inp: &InputState)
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

} // verus!
