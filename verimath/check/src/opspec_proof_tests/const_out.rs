//! Constant-output OpSpec validity, satisfiability, and failure proof tests.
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

pub(super) fn const_out_spec() -> (s: OpSpec)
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

} // verus!
