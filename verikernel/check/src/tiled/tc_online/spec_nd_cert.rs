//! Certification proof assembling `TcOnlineSpec::valid(s)` from matched 4D AST.
use super::spec_nd_leaf::*;
use super::spec_nd_match::*;
use super::spec_nd_types::*;
use crate::tiled::contraction_eval::*;
use crate::tiled::online::spec_domain::*;
use verimath_model::analysis::Cut;
use verimath_model::opspec::expr::weighted as expr_w;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::{Access, Extent, Mode, OpSpec, Storage, TolerancePolicy, ValueId};
use vstd::prelude::*;

verus! {

proof fn lemma_math_wf_one(s: &OpSpec, out_buf: u32, root: ValueId)
    requires
        graph_ordered(s.math.nodes@),
        s.math.outputs@.len() == 1,
        s.math.outputs@[0].target == out_buf,
        s.math.outputs@[0].body == root,
        (out_buf as int) < s.domain.buffers@.len(),
        s.effects.access@.len() == s.domain.buffers@.len(),
        s.effects.access@[out_buf as int] == Access::Out,
        forall|bid: int|
            0 <= bid < s.domain.buffers@.len() && bid != out_buf as int ==> (
            #[trigger] s.effects.access@[bid]) == Access::In,
        output_def_well_formed(s, out_buf, &root),
    ensures
        math_well_formed(s),
{
    assert forall|oi: int|
        #![trigger s.math.outputs@[oi]]
        0 <= oi < s.math.outputs@.len() implies output_def_well_formed(
        s,
        s.math.outputs@[oi].target,
        &s.math.outputs@[oi].body,
    ) by {
        assert(oi == 0);
    }
    assert forall|bid: int|
        #![trigger s.domain.buffers@[bid]]
        0 <= bid < s.domain.buffers@.len() implies match access_at(s, bid) {
        Some(Access::Out) | Some(Access::InOut) => exists|oi: int|
            0 <= oi < s.math.outputs@.len() && s.math.outputs@[oi].target == bid,
        Some(Access::In) => true,
        None => false,
    } by {
        if bid == out_buf as int {
            assert(0 <= 0int < s.math.outputs@.len() && s.math.outputs@[0].target == bid);
        } else {
            assert(s.effects.access@[bid] == Access::In);
        }
    }
}

pub proof fn lemma_certify_tc_online_spec(
    s: &OpSpec,
    sp: TcOnlineSpec,
    ast: TcNdAst,
    dims_w: Seq<u64>,
)
    requires
        s.domain.constraints@.len() == 0 && s.domain.scalars@.len() == 0,
        s.domain.dims@.len() <= 64 && dims_w.len() == s.domain.dims@.len(),
        s.domain.buffers@.len() == 4 && s.effects.access@.len() == 4
            && s.effects.null_slot_protected@.len() == 4 && s.numerics.output_tolerance@.len() == 4,
        s.numerics.mode == Mode::ExactAlgebraic && graph_ordered(s.math.nodes@)
            && numerics_well_formed(s),
        s.math.outputs@.len() == 1 && s.math.outputs@[0].target == sp.out_buf
            && s.math.outputs@[0].body == sp.root,
        (sp.out_buf as int) < 4 && s.effects.access@[sp.out_buf as int] == Access::Out,
        sp.out_dtype is Bf16 || sp.out_dtype is F32,
        tc_spec_buffers_ok(s, &sp),
        ast.shape(s.math.nodes@, &sp),
        resolved_policy(s, sp.out_buf as int) == Some(
            TolerancePolicy::Bounded { abs_tol: sp.abs_tol, rel_tol: sp.rel_tol, scale: sp.scale },
        ),
        real_dy(sp.abs_tol) >= 0real && real_dy(sp.rel_tol) >= 0real,
        forall|i: int|
            0 <= i < s.domain.dims@.len() ==> {
                let d = #[trigger] s.domain.dims@[i];
                &&& d.min > 0 && d.min <= d.max && d.multiple_of > 0
                &&& d.min <= dims_w[i] && dims_w[i] <= d.max
                &&& (dims_w[i] as int) % (d.multiple_of as int) == 0
            },
        forall|k: int|
            0 <= k < 4 ==> {
                let buf = #[trigger] s.domain.buffers@[k];
                &&& buf.elem_invariant is None && buf.shape@.len() == 4
                &&& !s.effects.null_slot_protected@[k]
                &&& (buf.dtype is Bf16 || buf.dtype is F32)
                &&& (k == sp.out_buf as int ==> buf.value_range is None)
                &&& (k != sp.out_buf as int ==> s.effects.access@[k] == Access::In && buf.dtype
                    == Storage::Bf16 && unit_range_with_zero(buf.value_range))
                &&& (forall|a: int|
                    0 <= a < 4 ==> match #[trigger] buf.shape@[a] {
                        Extent::Const { val } => 0 < val <= u32::MAX as u64,
                        _ => false,
                    })
            },
    ensures
        sp.valid(s),
{
    reveal(TcOnlineSpec::valid);
    assert(s.domain.buffers@[sp.q_buf as int].shape@.len() == 4);
    assert(s.domain.buffers@[sp.k_buf as int].shape@.len() == 4);
    assert(s.domain.buffers@[sp.v_buf as int].shape@.len() == 4);
    let inp0 = lemma_zero_input_valid(s, dims_w);
    lemma_tc_nd_eval_out(TcNdEvalCtx { s: *s, inp: inp0, sp, ast, p: seq![0, 0, 0, 0] });
    assert(domain_well_formed(s)) by {
        assert forall|bid: int| 0 <= bid < s.domain.buffers@.len() implies buffer_well_formed(
            s,
            bid,
        ) by {
            assert(s.domain.buffers@[bid].shape@.len() == 4);
        }
    }
    assert(effects_well_formed(s));
    assert forall|bid: int| 0 <= bid < s.domain.buffers@.len() && bid != sp.out_buf as int implies (
    #[trigger] s.effects.access@[bid]) == Access::In by {
        assert(s.domain.buffers@[bid].shape@.len() == 4);
    }
    lemma_math_wf_one(s, sp.out_buf, sp.root);
    assert(well_formed(s));
    assert(input_domain_nonempty(s));
    assert forall|inp: InputState| #[trigger] input_valid(s, &inp) implies {
        &&& (forall|cs: Shape|
            inside(buffer_shape(s, &inp, sp.q_buf as int), cs) ==> {
                let bits = #[trigger] tensor_bits(&inp, sp.q_buf as int, cs);
                Storage::Bf16.finite(bits) && abs(Storage::Bf16.decode(bits)) <= 1real
            })
        &&& (forall|cs: Shape|
            inside(buffer_shape(s, &inp, sp.k_buf as int), cs) ==> {
                let bits = #[trigger] tensor_bits(&inp, sp.k_buf as int, cs);
                Storage::Bf16.finite(bits) && abs(Storage::Bf16.decode(bits)) <= 1real
            })
        &&& (forall|cs: Shape|
            inside(buffer_shape(s, &inp, sp.v_buf as int), cs) ==> {
                let bits = #[trigger] tensor_bits(&inp, sp.v_buf as int, cs);
                Storage::Bf16.finite(bits) && abs(Storage::Bf16.decode(bits)) <= 1real
            })
        &&& (forall|p: Shape|
            inside(buffer_shape(s, &inp, sp.out_buf as int), p) ==> {
                let ev = #[trigger] out_expr_eval(s, &inp, p);
                let xs = tc_nd_row_samples(s, &inp, &sp, p[0], p[1], p[2], p[3]);
                let exact0 = xs.fold(0, sp.seq_len as int, Cut::point(0real));
                let y = exact0.numerator.div(exact0.mass);
                &&& p.len() == 4 && exact0.normalized() == Some(y)
                &&& y.wf() && y.abs().le(Cut::point(1real))
                &&& expr_w::denotes(ev, y) && reference_value_defined(sp.out_dtype, ev)
            })
    } by {
        assert(buffer_input_ok(s, &inp, sp.q_buf as int));
        assert(buffer_input_ok(s, &inp, sp.k_buf as int));
        assert(buffer_input_ok(s, &inp, sp.v_buf as int));
        assert forall|p: Shape| inside(buffer_shape(s, &inp, sp.out_buf as int), p) implies {
            let ev = #[trigger] out_expr_eval(s, &inp, p);
            let xs = tc_nd_row_samples(s, &inp, &sp, p[0], p[1], p[2], p[3]);
            let exact0 = xs.fold(0, sp.seq_len as int, Cut::point(0real));
            let y = exact0.numerator.div(exact0.mass);
            &&& p.len() == 4 && exact0.normalized() == Some(y)
            &&& y.wf() && y.abs().le(Cut::point(1real))
            &&& expr_w::denotes(ev, y) && reference_value_defined(sp.out_dtype, ev)
        } by {
            lemma_tc_nd_eval_out(TcNdEvalCtx { s: *s, inp, sp, ast, p });
        }
    }
    assert(formula_defined(s)) by {
        assert(constraints_defined(s));
        assert forall|inp: InputState|
            domain_assumptions(s, &inp) && constraints_hold(s, &inp) implies outputs_defined(
            s,
            &inp,
        ) by {
            assert(input_valid(s, &inp));
            assert(s.math.outputs@[0].target == sp.out_buf && s.math.outputs@[0].body == sp.root);
            assert(positive(buffer_shape(s, &inp, sp.out_buf as int)));
            assert forall|oi: int| 0 <= oi < s.math.outputs@.len() implies {
                let o = #[trigger] s.math.outputs@[oi];
                let b = &s.domain.buffers@[o.target as int];
                let sh = buffer_shape(s, &inp, o.target as int);
                positive(sh) && forall|p: Shape|
                    inside(sh, p) ==> reference_value_defined(
                        b.dtype,
                        eval_expr(s, &inp, p, Seq::empty(), &o.body),
                    )
            } by {
                assert(oi == 0);
                assert forall|p: Shape|
                    #![trigger inside(buffer_shape(s, &inp, sp.out_buf as int), p)]
                    inside(
                        buffer_shape(s, &inp, sp.out_buf as int),
                        p,
                    ) implies reference_value_defined(
                    sp.out_dtype,
                    eval_expr(s, &inp, p, Seq::empty(), &sp.root),
                ) by {
                    assert(out_expr_eval(s, &inp, p) == eval_expr(
                        s,
                        &inp,
                        p,
                        Seq::empty(),
                        &sp.root,
                    ));
                }
            }
        }
    }
}

} // verus!
