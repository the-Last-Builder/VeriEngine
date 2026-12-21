//! Project the two concrete observations onto the original buffers.
//! No call may update external inputs. The combine call owns every output.
use super::initial::*;
use super::wiring::*;
use super::{ideal_graph, inputs, producers, propagation};

verus! {

pub ghost struct Run {
    pub x: Request,
    pub a: Execution,
    pub b: Execution,
}

impl Run {
    pub open spec fn valid(self) -> bool {
        self.x.partials(self.a) && run_obligations(
            &self.x.c.second(),
            &self.x.next(self.a),
            &self.b,
        )
    }

    pub open spec fn final_mem(self) -> GraphMem {
        let x = self.x;
        apply_call_exec(&x.c.r, &x.c.g, &x.inp, 1, &x.saved(self.a), &self.b)
    }

    pub open spec fn view(self) -> Execution {
        projected_execution(&self.x.c.r, &self.x.c.g, &self.final_mem())
    }
}

proof fn slot(c: Chain, b: u32)
    requires
        c.wired(),
    ensures
        slot_for_ref_buf(&c.g, b) == if b < 6 {
            Some(b)
        } else {
            None
        },
{
    hide(well_formed);
    hide(graph_well_formed);
    hide(spec_valid);
    hide(eval_node);
    hide(eval_node_ideal);
    assert forall|i: int| 0 <= i < 9 implies slot_ref_buf(#[trigger] c.g.slots@[i].kind) == if i
        < 6 {
        Some(i as u32)
    } else {
        None
    } by {
        assert(slot_ok(c.g.slots@[i], i));
    }
    if b < 6 {
        assert(slot_ref_buf(c.g.slots@[b as int].kind) == Some(b));
    }
}

pub proof fn stores(r: Run)
    requires
        r.valid(),
    ensures
        (r.final_mem().init)(5),
        forall|b: u32| b < 5 ==> #[trigger] (r.final_mem().tensors)(b) == (r.x.inp.tensors)(b),
        forall|b: u32, p: Shape| #[trigger]
            (r.final_mem().writes)(b, p) == if b == 5 {
                (r.b.writes)(3, p)
            } else if b < 5 {
                0nat
            } else {
                (r.x.saved(r.a).writes)(b, p)
            },
        forall|p: Shape|
            inside(Layout::Query.shape(r.x.rows()), p) ==> #[trigger] (r.view().bits)(5, p) == (
            r.b.bits)(3, p),
{
    hide(well_formed);
    hide(graph_well_formed);
    hide(spec_valid);
    hide(eval_node);
    hide(eval_node_ideal);
    let x = r.x;
    let c = x.c;
    let m = r.final_mem();
    producers::first(c, 5);
    producers::second(c, 5);
    ideal_graph::shape_of(x, 5);
    slot(c, 5);
    assert forall|b: u32| b < 5 implies #[trigger] (m.tensors)(b) == (x.inp.tensors)(b) by {
        producers::first(c, b);
        producers::second(c, b);
        assert(slot_ok(c.g.slots@[b as int], b as int));
    }
    assert forall|b: u32, p: Shape| #[trigger]
        (m.writes)(b, p) == if b == 5 {
            (r.b.writes)(3, p)
        } else if b < 5 {
            0nat
        } else {
            (x.saved(r.a).writes)(b, p)
        } by {
        if b < 9 {
            producers::first(c, b);
            producers::second(c, b);
        } else {
            let v = c.g.calls@[1].binding.buffers@;
            assert forall|i: int| 0 <= i < 4 implies #[trigger] v[i] != b by {
                assert(i == 0 || i == 1 || i == 2 || i == 3);
            }
        }
    }
}

pub proof fn effects(r: Run)
    requires
        r.valid(),
    ensures
        effects_satisfied(&r.x.c.r, &r.x.inp, &r.view()),
        forall|i: int|
            0 <= i < 5 ==> {
                let sh = #[trigger] buffer_shape(&r.x.c.r, &r.x.inp, i);
                forall|p: Shape|
                    inside(sh, p) ==> (r.final_mem().writes)(i as u32, p) == 0 && (
                    r.final_mem().tensors)(i as u32).get(p) == old_bits(&r.x.inp, i, p)
            },
{
    hide(well_formed);
    hide(graph_well_formed);
    hide(spec_valid);
    hide(eval_node);
    hide(eval_node_ideal);
    let x = r.x;
    let s = &x.c.r;
    let t = &x.c.second();
    let a = x.next(r.a);
    let obs = r.view();
    propagation::ready(x, r.a);
    stores(r);
    inputs::axes_for(t, Stage::Merge, a, 3);
    inputs::axes_for(s, Stage::Reference, x.inp, 5);
    assert(s.domain.buffers@.len() == 6);
    assert forall|i: int| 0 <= i < 6 implies #[trigger] access_at(s, i) == Some(Access::In) || (
    access_at(s, i) == Some(Access::Out) && !null_slot_protected_at(s, i)) by {
        inputs::axes_for(s, Stage::Reference, x.inp, i);
    }
    assert forall|b: u32, p: Shape|
        #![trigger (obs.writes)(b,p)]
        (obs.writes)(b, p) == if b < s.domain.buffers@.len() && inside(
            buffer_shape(s, &x.inp, b as int),
            p,
        ) && access_at(s, b as int) == Some(Access::Out) {
            1nat
        } else {
            0nat
        } by {
        slot(x.c, b);
        if b < 6 {
            inputs::axes_for(s, Stage::Reference, x.inp, b as int);
        }
        if b == 5 {
            assert((obs.writes)(b, p) == (r.b.writes)(3, p));
            assert(buffer_shape(s, &x.inp, 5) == buffer_shape(t, &a, 3));
        }
    }
    assert forall|b: u32, p: Shape|
        b < s.domain.buffers@.len() && inside(buffer_shape(s, &x.inp, b as int), p) && access_at(
            s,
            b as int,
        ) == Some(Access::In) implies #[trigger] (obs.bits)(b, p) == old_bits(
        &x.inp,
        b as int,
        p,
    ) by {
        inputs::axes_for(s, Stage::Reference, x.inp, b as int);
        slot(x.c, b);
        assert((r.final_mem().tensors)(b) == (x.inp.tensors)(b));
    }
    crate::tiled::tail_gemm::effects::pack(s, &x.inp, obs);
}

} // verus!
