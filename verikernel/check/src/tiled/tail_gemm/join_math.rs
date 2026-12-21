//! Establish totality of the pair sum and the two source word bounds.
use super::expression::*;
use super::grid::*;
use super::join_contract::*;
use super::pair::*;
use super::plan::*;
use super::round::*;

verus! {

pub proof fn shapes(s: &OpSpec, p: Plan, inp: InputState)
    requires
        dimensions(s, p.n),
    ensures
        buffer_shape(s, &inp, 0) == seq![2int, (inp.dims)(0), p.n as int],
        buffer_shape(s, &inp, 1) == seq![(inp.dims)(0), p.n as int],
{
    let m = (inp.dims)(0);
    assert(buffer_shape(s, &inp, 0) =~= seq![2int, m, p.n as int]);
    assert(buffer_shape(s, &inp, 1) =~= seq![m, p.n as int]);
}

/// Zero in both input planes, one legal row and a matching scalar.
proof fn witness(s: &OpSpec, p: Plan)
    requires
        join_spec(s, p),
    ensures
        input_domain_nonempty(s),
{
    let inp = InputState {
        dims: |_: u32| 1int,
        scalar_bits: |_: u32| 1int,
        tensors: |_: u32|
            BitTensor { dims: seq![2int, 1int, p.n as int], defined: true, at: |_: Shape| 0int },
    };
    shapes(s, p, inp);
    limits();
    vstd::arithmetic::power2::lemma2_to64();
    assert(Storage::U32.finite(1) && Storage::U32.decode(1) == 1real);
    assert(scalar_input_ok(s, &inp, 0));
    assert(positive(buffer_shape(s, &inp, 0))) by {
        assert forall|i: int| 0 <= i < 3 implies #[trigger] buffer_shape(s, &inp, 0)[i] > 0 by {
            assert(i == 0 || i == 1 || i == 2);
        }
    }
    assert(positive(buffer_shape(s, &inp, 1))) by {
        assert forall|i: int| 0 <= i < 2 implies #[trigger] buffer_shape(s, &inp, 1)[i] > 0 by {
            assert(i == 0 || i == 1);
        }
    }
    assert(buffer_input_ok(s, &inp, 0) && buffer_input_ok(s, &inp, 1));
    assert(domain_assumptions(s, &inp));
    assert(constraints_hold(s, &inp));
}

pub proof fn evaluation(s: &OpSpec, p: Plan, inp: InputState, q: Shape)
    requires
        join_spec(s, p),
        input_valid(s, &inp),
        inside(buffer_shape(s, &inp, 1), q),
    ensures
        ({
            let v = eval_expr(s, &inp, q, seq![], &s.math.outputs@[0].body);
            let e = Evaluation { inp, pos: q, locals: seq![] };
            &&& reference_value_defined(Storage::F32, v)
            &&& v is Real && v->Real_0.x == item(e, 0) + item(e, 1)
        }),
{
    shapes(s, p, inp);
    let e = Evaluation { inp, pos: q, locals: seq![] };
    assert(domain(s, e, p.n));
    assert(e.eval(s, s.math.outputs@[0].body) == pair_value(e));
    let x = item(e, 0);
    let y = item(e, 1);
    assert(abs(x + y) <= abs(x) + abs(y));
}

pub proof fn valid(s: &OpSpec, p: Plan)
    requires
        join_spec(s, p),
    ensures
        spec_valid(s),
{
    witness(s, p);
    assert forall|inp: InputState|
        domain_assumptions(s, &inp) && constraints_hold(s, &inp) implies outputs_defined(
        s,
        &inp,
    ) by {
        assert(input_valid(s, &inp));
        assert(buffer_input_ok(s, &inp, 1));
        let sh = buffer_shape(s, &inp, 1);
        assert forall|q: Shape| #[trigger] inside(sh, q) implies reference_value_defined(
            Storage::F32,
            eval_expr(s, &inp, q, seq![], &s.math.outputs@[0].body),
        ) by {
            evaluation(s, p, inp, q);
        }
    }
}

pub proof fn layout(g: Grid, p: Plan)
    requires
        join_spec(&g.s, p),
        input_valid(&g.s, &g.inp),
    ensures
        p.matrix(g),
{
    shapes(&g.s, p, g.inp);
    let h = p.tile(g.inp);
    assert(h.output() =~= seq![h.m, h.n]);
    assert(dim_assignment_ok(&g.s, &g.inp, 0));
    assert(h.valid());
}

pub proof fn range(g: Grid, p: Plan, x: Cell)
    requires
        join_spec(&g.s, p),
        input_valid(&g.s, &g.inp),
        g.input(x),
    ensures
        g.dtype(x) == Storage::F32,
        Storage::F32.finite(g.bits(x)),
        abs(val(g.bits(x))) <= 64real,
{
    let inp = &g.inp;
    let s = &g.s;
    assert(x.b == 0);
    assert(buffer_input_ok(s, inp, 0));
    assert(((inp.tensors)(0).at)(x.pos) == g.bits(x));
    assert(input_bits_value_ok(Storage::F32, g.bits(x), s.domain.buffers@[0].value_range));
}

} // verus!
