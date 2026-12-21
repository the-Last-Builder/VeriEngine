//! Specialize the exact contraction theorem to the physical matrix layout.
use super::contract::*;
use super::geometry::*;
use super::grid::*;
use super::plan::*;
use super::round::*;
use super::{split_layout, split_math, split_read};
use crate::tiled::contraction_eval::*;
use verimath_model::opspec::ToleranceScale;

verus! {

impl Grid {
    pub open spec fn target(self, x: Cell, y: real, allowance: real) -> bool {
        let v = out_expr_eval(&self.s, &self.inp, x.pos);
        &&& self.s.math.outputs@.len() == 1 && self.s.math.outputs@[0].target == x.b
        &&& reference_value_defined(Storage::F32, v)
        &&& v is Real && v->Real_0.x == y
        &&& match resolved_policy(&self.s, x.b as int) {
            Some(TolerancePolicy::Bounded { abs_tol, rel_tol, .. }) => real_dy(abs_tol) >= allowance
                && real_dy(rel_tol) >= 0real,
            _ => false,
        }
    }
}

pub proof fn meets(g: Grid, x: Cell, y: real, w: int, v: Option<Cut>, allowance: real)
    requires
        g.target(x, y, allowance),
        Storage::F32.finite(w),
        ideal_f32(w, v) == Some(Cut::point(y)),
        abs(y) <= 128real,
        abs(val(w) - y) <= allowance,
    ensures
        g.value(x, w, v),
{
    limits();
    let ev = out_expr_eval(&g.s, &g.inp, x.pos);
    let po = resolved_policy(&g.s, x.b as int)->Some_0;
    let r = real_dy(po->Bounded_rel_tol);
    let s = if po->Bounded_scale is Exact {
        abs(y)
    } else {
        ev->Real_0.mag
    };
    assert(r * s >= 0real) by (nonlinear_arith)
        requires
            r >= 0real,
            s >= 0real,
    ;
    assert(value_within(&po, val(w), ev));
    assert(reference_finite_storable(Storage::F32, ev));
    assert(quantity::agrees(ev, ideal_f32(w, v)));
}

impl Plan {
    pub open spec fn sum(self, inp: InputState, p: Point, i: int) -> real {
        let h = self.tile(inp);
        let len = if i < self.k {
            i as nat
        } else {
            self.k as nat
        };
        if self.splits == 2 {
            split_read::factors(inp, h.pos(p)).prefix(0, len as int).x
        } else {
            contraction_exact_real(&inp, 0, 1, seq![], p.row, p.col, len)
        }
    }

    pub open spec fn input(self, rows: int) -> Shape {
        if self.splits == 2 {
            split_read::input_shape(rows, self.k as int)
        } else {
            seq![rows, self.k as int]
        }
    }

    #[verifier::opaque]
    pub open spec fn dots(self, g: Grid) -> bool {
        let h = self.tile(g.inp);
        &&& self.matrix(g)
        &&& 0 < self.k <= self.end <= 155648
        &&& buffer_shape(&g.s, &g.inp, 0) == self.input(h.m)
        &&& buffer_shape(&g.s, &g.inp, 1) == self.input(h.n)
        &&& forall|x: Cell| #[trigger]
            g.input(x) ==> {
                &&& g.dtype(x) == Storage::Bf16 && Storage::Bf16.finite(g.bits(x))
                &&& abs(Storage::Bf16.decode(g.bits(x))) <= 1real / 64real
            }
        &&& forall|p: Point|
            h.contains(p) && p.row < h.m ==> {
                let x = Cell { b: 2, pos: #[trigger] h.pos(p) };
                g.target(x, self.sum(g.inp, p, self.end as int), budget(self.end as int))
            }
    }
}

pub proof fn math(g: Grid, c: ContractionSpec, p: Plan)
    requires
        dot_spec(&g.s, &c, p),
        input_valid(&g.s, &g.inp),
    ensures
        p.dots(g),
        p.matrix(g),
{
    reveal(Plan::dots);
    let s = &g.s;
    let inp = &g.inp;
    let h = p.tile(g.inp);
    let sh = eval_dims(c.batch_dims@, inp);
    assert(sh =~= seq![]);
    assert(p.input(h.m) =~= sh.push(h.m).push(p.k as int));
    assert(p.input(h.n) =~= sh.push(h.n).push(p.k as int));
    assert(h.valid());
    assert(p.matrix(g));
    assert forall|x: Cell| #[trigger] g.input(x) implies {
        &&& g.dtype(x) == Storage::Bf16 && Storage::Bf16.finite(g.bits(x))
        &&& abs(Storage::Bf16.decode(g.bits(x))) <= 1real / 64real
    } by {
        assert(x.b == 0 || x.b == 1);
        assert(tensor_bits(inp, x.b as int, x.pos) == g.bits(x));
    }
    assert(outputs_defined(s, inp));
    assert forall|z: Point| h.contains(z) && z.row < h.m implies {
        let x = Cell { b: 2, pos: #[trigger] h.pos(z) };
        g.target(x, p.sum(g.inp, z, p.end as int), budget(p.end as int))
    } by {
        let q = h.pos(z);
        let r = sh.len() as int;
        decode(h, z);
        owner_cell(h, h.thread(z));
        assert(q.subrange(0, r) =~= h.prefix(z.split));
        assert(q[r] == z.row && q[r + 1] == z.col);
        let ev = out_expr_eval(s, inp, q);
        assert(reference_value_defined(Storage::F32, ev));
        assert(ev is Real && ev->Real_0.x == p.sum(g.inp, z, p.end as int));
    }
}

pub proof fn split(g: Grid, p: Plan)
    requires
        split_layout::split_spec(&g.s, p),
        input_valid(&g.s, &g.inp),
    ensures
        p.dots(g),
        p.matrix(g),
{
    reveal(Plan::dots);
    let s = &g.s;
    let inp = &g.inp;
    let h = p.tile(g.inp);
    split_math::shapes(s, p, *inp);
    assert(h.output() =~= seq![2int, h.m, h.n]);
    assert(dim_assignment_ok(s, inp, 0));
    assert(h.valid());
    assert(p.matrix(g));
    assert forall|x: Cell| #[trigger] g.input(x) implies {
        &&& g.dtype(x) == Storage::Bf16 && Storage::Bf16.finite(g.bits(x))
        &&& abs(Storage::Bf16.decode(g.bits(x))) <= 1real / 64real
    } by {
        assert(x.b == 0 || x.b == 1);
        let b = x.b as int;
        assert(super::split_layout::operand(s, b));
        assert(buffer_input_ok(s, inp, b));
        assert(((inp.tensors)(x.b).at)(x.pos) == g.bits(x));
        assert(input_bits_value_ok(Storage::Bf16, g.bits(x), s.domain.buffers@[b].value_range));
    }
    assert forall|z: Point| h.contains(z) && z.row < h.m implies {
        let x = Cell { b: 2, pos: #[trigger] h.pos(z) };
        g.target(x, p.sum(*inp, z, p.end as int), budget(p.end as int))
    } by {
        decode(h, z);
        owner_cell(h, h.thread(z));
        assert(inside(buffer_shape(s, inp, 2), h.pos(z)));
        split_math::evaluate(s, p, *inp, h.pos(z));
    }
}

} // verus!
