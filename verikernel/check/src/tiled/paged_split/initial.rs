//! Both evaluators read the same external tensors and row dimension.
//! Output slots begin uninitialized, including in the exact evaluator.
use super::inputs;
use super::producers;
use super::wiring::*;

verus! {

pub ghost struct Request {
    pub c: Chain,
    pub inp: InputState,
}

impl Request {
    pub open spec fn valid(self) -> bool {
        self.c.wired() && input_valid(&self.c.r, &self.inp)
    }

    pub open spec fn rows(self) -> int {
        (self.inp.dims)(0)
    }

    pub open spec fn initial(self) -> GraphMem {
        init_graph_mem(&self.c.r, &self.c.g, &self.inp)
    }

    pub open spec fn start(self) -> InputState {
        call_input_state(&self.c.r, &self.c.g, &self.inp, &self.initial(), 0)
    }

    pub open spec fn ideal(self, i: int) -> IdealMem {
        eval_graph_ideal(&self.c.r, &self.c.g, &self.inp, i)
    }

    pub open spec fn tensors(self, i: int) -> spec_fn(u32) -> IdealTensor {
        call_ideal_bufs(&self.c.g, &self.ideal(i), i)
    }
}

pub proof fn arguments(x: Request, i: int, mem: GraphMem)
    requires
        x.valid(),
        0 <= i <= 1,
    ensures
        1 <= x.rows() <= 128,
        ({
            let arg = call_input_state(&x.c.r, &x.c.g, &x.inp, &mem, i);
            let s = x.c.g.calls@[i].spec;
            &&& (arg.dims)(0) == x.rows() && (arg.scalar_bits)(0) == (x.inp.scalar_bits)(0)
            &&& dim_assignment_ok(&s, &arg, 0) && scalar_input_ok(&s, &arg, 0)
        }),
{
    hide(well_formed);
    hide(graph_well_formed);
    hide(spec_valid);
    hide(eval_node);
    hide(eval_node_ideal);
    assert(dim_assignment_ok(&x.c.r, &x.inp, 0));
    assert(scalar_input_ok(&x.c.r, &x.inp, 0));
    assert(i == 0 || i == 1);
}

pub proof fn begin(x: Request)
    requires
        x.valid(),
    ensures
        1 <= x.rows() <= 128,
        call_inputs_ready(&x.c.g, &x.initial(), 0),
        call_ideal_inputs_ready(&x.c.g, &x.ideal(0), 0),
        input_valid(&x.c.first(), &x.start()),
        (x.start().dims)(0) == x.rows(),
        forall|b: u32| b < 5 ==> #[trigger] (x.start().tensors)(b) == (x.inp.tensors)(b),
{
    hide(well_formed);
    hide(graph_well_formed);
    hide(spec_valid);
    hide(eval_node);
    hide(eval_node_ideal);
    let c = x.c;
    let s = c.first();
    let a = x.start();
    let v = c.g.calls@[0].binding.buffers@;
    arguments(x, 0, x.initial());
    assert forall|i: int| 0 <= i < 8 && readable_buffer(&s, i) implies (#[trigger] v[i]) == i && (
    x.initial().init)(v[i]) && (x.ideal(0).init)(v[i]) by {
        producers::field(&s, Stage::Parts, i);
        assert(i == 0 || i == 1 || i == 2 || i == 3 || i == 4);
        assert(slot_ok(c.g.slots@[i], i));
    }
    assert forall|b: u32| b < 5 implies #[trigger] (a.tensors)(b) == (x.inp.tensors)(b) by {
        producers::field(&s, Stage::Parts, b as int);
        assert(v[b as int] == b);
    }
    assert forall|i: int| 0 <= i < 8 implies #[trigger] buffer_input_ok(&s, &a, i) by {
        inputs::axes_for(&s, Stage::Parts, a, i);
        if i < 5 {
            inputs::axes_for(&c.r, Stage::Reference, x.inp, i);
            assert(buffer_input_ok(&c.r, &x.inp, i));
            assert((a.tensors)(i as u32) == (x.inp.tensors)(i as u32));
        }
    }
    assert(domain_assumptions(&s, &a));
}

pub proof fn decoded(x: Request)
    requires
        x.valid(),
    ensures
        forall|b: u32|
            b < 8 ==> #[trigger] (x.tensors(0))(b) == decode_ideal_tensor(
                x.c.first().domain.buffers@[b as int].dtype,
                (x.start().tensors)(b),
            ),
{
    hide(well_formed);
    hide(graph_well_formed);
    hide(spec_valid);
    hide(eval_node);
    hide(eval_node_ideal);
    begin(x);
    let c = x.c;
    let a = x.start();
    let v = c.g.calls@[0].binding.buffers@;
    assert forall|b: u32| b < 8 implies #[trigger] (x.tensors(0))(b) == decode_ideal_tensor(
        c.first().domain.buffers@[b as int].dtype,
        (a.tensors)(b),
    ) by {
        let i = b as int;
        inputs::axes_for(&c.first(), Stage::Parts, a, i);
        if i < 5 {
            assert(i == 0 || i == 1 || i == 2 || i == 3 || i == 4);
            assert(v[i] == b);
            assert(slot_ok(c.g.slots@[i], i));
        } else {
            assert(i == 5 || i == 6 || i == 7);
            assert(v[i] == i + 1);
            assert(slot_ok(c.g.slots@[i + 1], i + 1));
            let t = (x.tensors(0))(b);
            let d = decode_ideal_tensor(Storage::F32, (a.tensors)(b));
            assert(decode_bits_value(Storage::F32, -1) == Value::Invalid);
            assert(t.at =~= d.at);
        }
    }
}

} // verus!
