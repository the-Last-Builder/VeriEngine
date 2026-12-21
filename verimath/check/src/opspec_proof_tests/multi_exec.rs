//! Multi-output InOut execution, protection, and missing-write proof tests.
use super::multi_wf::*;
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

} // verus!
