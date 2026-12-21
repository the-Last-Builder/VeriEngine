//! Well-formedness, `input_valid`, and `run_obligations` invariance under `same_spec`.
use super::same_spec_eval::*;
use verikernel_format::operator::*;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

proof fn lemma_same_spec_well_formed_dir(a: &OpSpec, b: &OpSpec)
    requires
        same_spec(*a, *b),
        well_formed(a),
    ensures
        well_formed(b),
{
    assert forall|bid: int|
        #![trigger b.domain.buffers@[bid]]
        0 <= bid < b.domain.buffers@.len() implies buffer_well_formed(b, bid) by {
        assert(buffer_well_formed(a, bid));
        assert(a.domain.buffers@[bid].dtype == b.domain.buffers@[bid].dtype);
        assert(a.domain.buffers@[bid].shape@ == b.domain.buffers@[bid].shape@);
        assert(a.domain.buffers@[bid].value_range == b.domain.buffers@[bid].value_range);
        assert(a.domain.buffers@[bid].elem_invariant == b.domain.buffers@[bid].elem_invariant);
    };
    assert forall|ci: int|
        #![trigger b.domain.constraints@[ci]]
        0 <= ci < b.domain.constraints@.len() implies expr_sort(
        b,
        0,
        Seq::empty(),
        &b.domain.constraints@[ci],
    ) == Some(Sort::Bool) by {
        assert(expr_sort(a, 0, Seq::empty(), &a.domain.constraints@[ci]) == Some(Sort::Bool));
        lemma_same_spec_expr_sort(a, b, 0, Seq::empty(), a.domain.constraints@[ci]);
    };
    assert(domain_well_formed(b));
    assert forall|oi: int|
        #![trigger b.math.outputs@[oi]]
        0 <= oi < b.math.outputs@.len() implies output_def_well_formed(
        b,
        b.math.outputs@[oi].target,
        &b.math.outputs@[oi].body,
    ) by {
        let o = a.math.outputs@[oi];
        assert(output_def_well_formed(a, o.target, &o.body));
        assert(a.domain.buffers@[o.target as int].dtype
            == b.domain.buffers@[o.target as int].dtype);
        assert(a.domain.buffers@[o.target as int].shape@
            == b.domain.buffers@[o.target as int].shape@);
        lemma_same_spec_expr_sort(
            a,
            b,
            a.domain.buffers@[o.target as int].shape@.len() as int,
            Seq::empty(),
            o.body,
        );
    };
    assert forall|oi: int, oj: int|
        #![trigger b.math.outputs@[oi], b.math.outputs@[oj]]
        0 <= oi < b.math.outputs@.len() && 0 <= oj < b.math.outputs@.len() && oi
            != oj implies b.math.outputs@[oi].target != b.math.outputs@[oj].target by {
        assert(a.math.outputs@[oi] == b.math.outputs@[oi]);
        assert(a.math.outputs@[oj] == b.math.outputs@[oj]);
    };
    assert(graph_ordered(b.math.nodes@));
    assert(b.math.outputs@.len() > 0);
    assert forall|bid: int|
        #![trigger access_at(b, bid)]
        0 <= bid < b.domain.buffers@.len() implies match access_at(b, bid) {
        Some(Access::Out) | Some(Access::InOut) => exists|oi: int|
            0 <= oi < b.math.outputs@.len() && (#[trigger] b.math.outputs@[oi]).target == bid,
        Some(Access::In) => true,
        None => false,
    } by {
        assert(a.domain.buffers@[bid].dtype == b.domain.buffers@[bid].dtype);
        match access_at(a, bid) {
            Some(Access::Out) | Some(Access::InOut) => {
                let oi = choose|oi: int|
                    0 <= oi < a.math.outputs@.len() && (#[trigger] a.math.outputs@[oi]).target
                        == bid;
                assert(b.math.outputs@[oi].target == bid);
            },
            _ => {},
        }
    };
    assert(math_well_formed(b));
    assert forall|bid: int|
        #![trigger b.domain.buffers@[bid], b.numerics.output_tolerance@[bid]]
        0 <= bid < b.domain.buffers@.len() implies {
        let buf = &b.domain.buffers@[bid];
        match access_at(b, bid) {
            Some(Access::In) => b.numerics.output_tolerance@[bid] is None,
            Some(Access::Out) | Some(Access::InOut) => match b.numerics.output_tolerance@[bid] {
                Some(p) => policy_well_formed(&p) && policy_allowed_for_output(
                    b.numerics.mode,
                    buf.dtype,
                    &p,
                ),
                None => match b.numerics.default_tolerance {
                    Some(p) => policy_allowed_for_output(b.numerics.mode, buf.dtype, &p),
                    None => false,
                },
            },
            None => false,
        }
    } by {
        assert(a.domain.buffers@[bid].dtype == b.domain.buffers@[bid].dtype);
        assert(a.numerics.output_tolerance@[bid] == b.numerics.output_tolerance@[bid]);
    };
    assert(numerics_well_formed(b));
    assert forall|bid: int|
        #![trigger b.domain.buffers@[bid], b.effects.null_slot_protected@[bid]]
        0 <= bid < b.domain.buffers@.len() implies match access_at(b, bid) {
        Some(acc) => !null_slot_protected_at(b, bid) || (b.domain.buffers@[bid].shape@.len() > 0
            && matches!(acc, Access::InOut)),
        None => false,
    } by {
        assert(a.domain.buffers@[bid].shape@ == b.domain.buffers@[bid].shape@);
        assert(a.effects.null_slot_protected@[bid] == b.effects.null_slot_protected@[bid]);
    };
    assert(effects_well_formed(b));
}

proof fn lemma_same_spec_effects_dir(a: &OpSpec, b: &OpSpec, inp: &InputState, exec: &Execution)
    requires
        same_spec(*a, *b),
        effects_satisfied(a, inp, exec),
    ensures
        effects_satisfied(b, inp, exec),
{
    hide(buffer_shape);
    hide(inside);
    hide(null_slot_protected_at);
    hide(old_bits);
    assert(a.domain.buffers@.len() == b.domain.buffers@.len());
    assert forall|bi: u32| (bi as int) < b.domain.buffers@.len() implies #[trigger] buffer_shape(
        b,
        inp,
        bi as int,
    ) == buffer_shape(a, inp, bi as int) by {
        reveal(buffer_shape);
        assert(a.domain.buffers@[bi as int].shape@ == b.domain.buffers@[bi as int].shape@);
    };
    assert forall|bi: u32| #[trigger]
        null_slot_protected_at(b, bi as int) == null_slot_protected_at(a, bi as int) by {
        reveal(null_slot_protected_at);
    };
    assert forall|bi: u32| #[trigger] access_at(b, bi as int) == access_at(a, bi as int) by {};
    assert forall|bi: u32, coords: Shape|
        (bi as int) < b.domain.buffers@.len() && #[trigger] inside(
            buffer_shape(b, inp, bi as int),
            coords,
        ) implies access_at(b, bi as int) is Some by {
        if (exec.writes)(bi, coords) == 0nat {
            assert(access_at(a, bi as int) is Some);
        } else {
            assert(access_at(a, bi as int) is Some);
        }
    };
}

pub(super) proof fn lemma_same_spec_input_valid(a: &OpSpec, b: &OpSpec, inp: &InputState)
    requires
        same_spec(*a, *b),
        input_valid(b, inp),
    ensures
        input_valid(a, inp),
{
    assert(same_spec(*b, *a)) by {
        assert forall|i: int| 0 <= i < a.domain.buffers@.len() implies (
        #[trigger] a.domain.buffers@[i]).dtype == b.domain.buffers@[i].dtype
            && a.domain.buffers@[i].shape@ == b.domain.buffers@[i].shape@
            && a.domain.buffers@[i].value_range == b.domain.buffers@[i].value_range
            && a.domain.buffers@[i].elem_invariant == b.domain.buffers@[i].elem_invariant by {};
    };
    lemma_same_spec_well_formed_dir(b, a);
    assert forall|bid: int|
        #![trigger a.domain.buffers@[bid]]
        0 <= bid < a.domain.buffers@.len() implies buffer_input_ok(a, inp, bid) by {
        assert(buffer_input_ok(b, inp, bid));
        assert(a.domain.buffers@[bid].dtype == b.domain.buffers@[bid].dtype);
        assert(a.domain.buffers@[bid].shape@ == b.domain.buffers@[bid].shape@);
        assert(a.domain.buffers@[bid].value_range == b.domain.buffers@[bid].value_range);
        assert(a.domain.buffers@[bid].elem_invariant == b.domain.buffers@[bid].elem_invariant);
    };
    assert forall|ci: int|
        #![trigger a.domain.constraints@[ci]]
        0 <= ci < a.domain.constraints@.len() implies eval_expr(
        a,
        inp,
        Seq::empty(),
        Seq::empty(),
        &a.domain.constraints@[ci],
    ) == Value::Bool(true) by {
        assert(eval_expr(b, inp, Seq::empty(), Seq::empty(), &b.domain.constraints@[ci])
            == Value::Bool(true));
        lemma_same_spec_eval_node(a, b, inp, Seq::empty(), Seq::empty(), a.domain.constraints@[ci]);
    };
}

pub(super) proof fn lemma_same_spec_run_obligations(
    a: &OpSpec,
    b: &OpSpec,
    inp: &InputState,
    exec: &Execution,
)
    requires
        same_spec(*a, *b),
        run_obligations(a, inp, exec),
    ensures
        run_obligations(b, inp, exec),
{
    lemma_same_spec_effects_dir(a, b, inp, exec);
    assert(acc_dtype_satisfied(b, exec));
    assert forall|oi: int| #![trigger b.math.outputs@[oi]] 0 <= oi < b.math.outputs@.len() implies {
        let o = b.math.outputs@[oi];
        if 0 <= o.target < b.domain.buffers@.len() {
            let sh = buffer_shape(b, inp, o.target as int);
            forall|p: Shape| #[trigger]
                inside(sh, p) ==> output_value_ok(b, inp, exec, o.target as int, p, &o.body)
        } else {
            false
        }
    } by {
        let o = a.math.outputs@[oi];
        assert(o == b.math.outputs@[oi]);
        if 0 <= o.target < b.domain.buffers@.len() {
            assert(a.domain.buffers@[o.target as int].dtype
                == b.domain.buffers@[o.target as int].dtype);
            assert(a.domain.buffers@[o.target as int].shape@
                == b.domain.buffers@[o.target as int].shape@);
            let sh = buffer_shape(b, inp, o.target as int);
            assert(sh == buffer_shape(a, inp, o.target as int));
            assert forall|p: Shape| #[trigger] inside(sh, p) implies output_value_ok(
                b,
                inp,
                exec,
                o.target as int,
                p,
                &o.body,
            ) by {
                assert(output_value_ok(a, inp, exec, o.target as int, p, &o.body));
                lemma_same_spec_eval_node(a, b, inp, p, Seq::empty(), o.body);
            };
        }
    };
}

} // verus!
