//! The combine kernel sees stored words. Decode each input at its actual
//! split index and establish the bounded pair required by the division proof.
use super::accuracy;
use super::check::*;
use super::distance::*;
use super::domain::*;
use super::inputs::*;
use super::layout::*;
use super::merge::*;
use super::nodes::*;
use super::normalize::*;
use super::number::*;
use super::ratio::*;
use super::reference;
use super::split_index::*;
use super::values;
use verimath_model::opspec::expr::weighted::*;

verus! {

pub open spec fn word(inp: InputState, p: Shape, z: int, b: int) -> int {
    old_bits(&inp, b, source(p, z, b))
}

pub open spec fn read_part(inp: InputState, p: Shape, z: int) -> Partial {
    Partial {
        peak: pt(val(word(inp, p, z, 1))),
        sum: Totals { numerator: pt(val(word(inp, p, z, 0))), mass: pt(val(word(inp, p, z, 2))) },
    }
}

pub open spec fn pair(inp: InputState, p: Shape) -> Pair {
    Pair { a: read_part(inp, p, 0), b: read_part(inp, p, 1) }
}

pub open spec fn contract(s: &OpSpec) -> bool {
    Stage::Merge.declares(s) && well_formed(s) && combines(s)
}

pub proof fn part(s: &OpSpec, inp: InputState, p: Shape, z: int)
    requires
        Stage::Merge.declares(s),
        input_valid(s, &inp),
        inside(Layout::Query.shape((inp.dims)(0)), p),
        0 <= z < 2,
    ensures
        read_part(inp, p, z).legal(),
        forall|b: int| 0 <= b < 3 ==> values(Stage::Merge, b, #[trigger] word(inp, p, z, b)),
{
    assert(dim_assignment_ok(s, &inp, 0));
    assert forall|b: int| 0 <= b < 3 implies values(
        Stage::Merge,
        b,
        #[trigger] word(inp, p, z, b),
    ) by {
        inside_source(p, (inp.dims)(0), z, b);
        read(s, Stage::Merge, inp, b, source(p, z, b));
    }
    let n = val(word(inp, p, z, 0));
    let m = val(word(inp, p, z, 1));
    let d = val(word(inp, p, z, 2));
    native(n, n, 2304real);
    native(m, m, 16real);
    native(d, d, 2304real);
    lemma_point_order(240real, d);
}

pub proof fn evaluation(s: &OpSpec, inp: InputState, p: Shape)
    requires
        contract(s),
        input_valid(s, &inp),
        inside(buffer_shape(s, &inp, 3), p),
    ensures
        pair(inp, p).legal(),
        denotes(reference::output(s, inp, p, 0), pair(inp, p).out()),
        reference_value_defined(Storage::F32, reference::output(s, inp, p, 0)),
{
    hide(eval_node);
    let k = Stage::Merge;
    assert(dim_assignment_ok(s, &inp, 0));
    axes_for(s, k, inp, 3);
    part(s, inp, p, 0);
    part(s, inp, p, 1);
    let e = Frame { arg: Evaluation { inp, pos: p, locals: seq![] }, ideal: None };
    let r = pair(inp, p);
    let u = Instance { frame: e, pair: r };
    assert forall|b: u32| b < 3 implies {
        let t = #[trigger] e.tensor(s, b);
        &&& t.defined && t.dims == k.layout(b as int).shape((inp.dims)(0))
        &&& forall|z: int|
            0 <= z < 2 ==> denotes(#[trigger] (t.at)(source(p, z, b as int)), r.item(z, b as int))
    } by {
        axes_for(s, k, inp, b as int);
        assert(buffer_input_ok(s, &inp, b as int));
        let t = e.tensor(s, b);
        assert forall|z: int| 0 <= z < 2 implies denotes(
            #[trigger] (t.at)(source(p, z, b as int)),
            r.item(z, b as int),
        ) by {
            let w = word(inp, p, z, b as int);
            values::real_value(val(w));
            assert(values(k, b as int, w));
            assert((t.at)(source(p, z, b as int)) == Value::Real(exact(val(w))));
            assert(r.item(z, b as int) == pt(val(w)));
        }
    }
    assert(u.valid(s));
    assert(denotes(u.frame.eval(s, s.math.outputs@[0].body), r.out()));
    accuracy::policy_bound(reference::output(s, inp, p, 0), r.out(), -5i64, 0);
}

pub(super) fn check(s: &OpSpec) -> (ok: bool)
    ensures
        ok ==> contract(s) && spec_valid(s),
{
    let k = Stage::Merge;
    if !check_domain(s, k) || !recognize(s) {
        return false;
    }
    proof {
        witness(s, k);
        assert forall|inp: InputState|
            domain_assumptions(s, &inp) && constraints_hold(s, &inp) implies outputs_defined(
            s,
            &inp,
        ) by {
            assert(dim_assignment_ok(s, &inp, 0));
            axes_for(s, k, inp, 3);
            let sh = buffer_shape(s, &inp, 3);
            assert(declared(s, k, 3));
            assert forall|p: Shape| #[trigger] inside(sh, p) implies reference_value_defined(
                Storage::F32,
                reference::output(s, inp, p, 0),
            ) by {
                evaluation(s, inp, p);
            }
        }
    }
    true
}

} // verus!
