//! Revisit the input stripe and fetch the corresponding channel gain.
//! Writes from earlier iterations are already in lane-local memory.
use super::super::float::*;
use super::state::*;
use super::*;
use verimath_check::model_proofs::analysis::addition::*;

verus! {

impl Row {
    pub open spec fn writing(self, l: int, n: nat, a: Run) -> bool {
        &&& a.valid() && self.registers(l, a) && a.r(1, l + 32 * n)
        &&& refinement::factor(self, a) && self.progress(l, n, a)
    }

    pub open spec fn loaded(self, l: int, n: nat, a: Run) -> bool {
        let j = l + 32 * n;
        let g = self.c.weight_reg();
        &&& self.writing(l, n, a)
        &&& a.r(4, flat(self.h, self.output(j)))
        &&& observed(a, self.c.data_reg(), self.input(j).x)
        &&& operand(a, g) && real_at(a, g) == self.gain(j) && exact_at(a, g) == Cut::point(
            self.gain(j),
        )
    }
}

#[verifier::rlimit(30)]
proof fn data(r: Row, l: int, n: nat, a: Run) -> (b: Run)
    requires
        r.ready(),
        0 <= l < 32,
        n < r.c.trips(),
        r.writing(l, n, a),
        a.pc() == r.c.second_loop() + 3,
    ensures
        ({
            let j = l + 32 * n;
            &&& b.after(
                a,
                if r.c.add {
                    8nat
                } else {
                    4nat
                },
            ) && b.pc() + 10 == r.c.last()
            &&& r.writing(l, n, b) && b.r(4, flat(r.h, r.output(j)))
            &&& observed(b, r.c.data_reg(), r.input(j).x)
        }),
{
    hide(Op::line);
    hide(graph::graph);
    hide(well_formed);
    hide(Storage::decode);
    hide(Row::history);
    hide(Row::intact);
    hide(mean::accurate);
    hide(root::inverse);
    let h = r.h;
    let c = r.c;
    let j = l + 32 * n;
    let x = r.data(0, j);
    let f = c.data_reg();
    let d = if c.add {
        6u32
    } else {
        4u32
    };
    row::addressable(r, j);
    row::range(r, j);
    assert(a.val(0) * c.width + a.val(1) == flat(h, x));
    let a = integer::mad(a, 4, 0, c.width, 1);
    let a = address::compute(h, a, x, d, 4);
    history::record(r, l, n, a, x);
    let a = load::widen(h, a, x, f, 0, d);
    assert(r.writing(l, n, a));
    assert(operand(a, f) && real_at(a, f) == r.real(0, j));
    if c.add {
        let y = r.data(2, j);
        let a = address::compute(h, a, y, 7, 4);
        history::record(r, l, n, a, y);
        let a = load::widen(h, a, y, 7, 0, 7);
        budget::small(r.input(j).x);
        lemma_add_points(r.real(0, j), r.real(2, j));
        float::add(a, 6, 6, 7)
    } else {
        a
    }
}

pub proof fn operands(r: Row, l: int, n: nat, a: Run) -> (b: Run)
    requires
        r.ready(),
        0 <= l < 32,
        n < r.c.trips(),
        r.writing(l, n, a),
        a.pc() == r.c.second_loop() + 3,
    ensures
        b.after(
            a,
            if r.c.add {
                11nat
            } else {
                7nat
            },
        ),
        b.pc() + 7 == r.c.last(),
        r.loaded(l, n, b),
{
    hide(Op::line);
    hide(graph::graph);
    hide(well_formed);
    hide(Storage::decode);
    hide(Row::history);
    hide(Row::intact);
    hide(mean::accurate);
    hide(root::inverse);
    let j = l + 32 * n;
    row::addressable(r, j);
    let a = data(r, l, n, a);
    let g = r.weight(j);
    let d = if r.c.add {
        8u32
    } else {
        5u32
    };
    let a = address::compute(r.h, a, g, d, 1);
    history::record(r, l, n, a, g);
    load::widen(r.h, a, g, r.c.weight_reg(), 0, d)
}

} // verus!
