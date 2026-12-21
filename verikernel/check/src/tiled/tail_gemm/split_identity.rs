//! The two mathematical cut results sum to the standard full-width
//! contraction. Flattening a row is a view and preserves its cell order.
use super::grid::*;
use super::plan::*;
use super::split_layout::*;
use super::{split_math, split_read};
use crate::tiled::contraction_eval::*;

verus! {

pub ghost struct Pair {
    pub p: Plan,
    pub inp: InputState,
    pub row: int,
    pub col: int,
}

impl Pair {
    pub open spec fn valid(self) -> bool {
        &&& self.p.k > 0
        &&& 0 <= self.row < (self.inp.dims)(0)
        &&& 0 <= self.col < self.p.n
    }

    pub open spec fn q(self, z: int) -> Shape {
        seq![z, self.row, self.col]
    }

    pub open spec fn flattened(self) -> InputState {
        let k = self.p.k as int;
        InputState {
            tensors: |b: u32|
                BitTensor {
                    defined: true,
                    dims: seq![
                        if b == 0 {
                            (self.inp.dims)(0)
                        } else {
                            self.p.n as int
                        },
                        2 * k,
                    ],
                    at: |q: Shape|
                        {
                            let z = if q[1] < k {
                                0int
                            } else {
                                1int
                            };
                            old_bits(&self.inp, b as int, seq![q[0], z, q[1] - z * k])
                        },
                },
            ..self.inp
        }
    }

    pub open spec fn dense(self, i: int) -> real {
        contraction_exact_real(&self.flattened(), 0, 1, seq![], self.row, self.col, i as nat)
    }

    pub open spec fn part(self, z: int, i: int) -> real {
        split_read::factors(self.inp, self.q(z)).prefix(0, i).x
    }

    pub open spec fn cell(self, b: u32, j: int) -> Shape {
        seq![
            if b == 0 {
                self.row
            } else {
                self.col
            },
            j,
        ]
    }
}

proof fn operand(x: Pair, b: u32, z: int, i: int)
    requires
        x.valid(),
        b < 2,
        0 <= z < 2,
        0 <= i < x.p.k,
    ensures
        ({
            let j = z * x.p.k + i;
            let r = x.cell(b, j);
            let word = old_bits(&x.flattened(), b as int, r);
            &&& Storage::Bf16.decode(word) == split_read::item(x.inp, x.q(z), b, i)
            &&& r[0] * (2 * x.p.k) + j == (r[0] * 2 + z) * x.p.k + i
        }),
{
    let k = x.p.k as int;
    let j = z * k + i;
    let t = (x.flattened().tensors)(b);
    let r = x.cell(b, j);
    assert(z == 0 || z == 1);
    assert(z * k == if z == 0 {
        0int
    } else {
        k
    });
    assert(b == 0 || b == 1);
    assert(inside(t.dims, r)) by {
        assert forall|a: int| 0 <= a < 2 implies 0 <= #[trigger] r[a] < t.dims[a] by {
            assert(a == 0 || a == 1);
        }
    }
    assert(t.get(r) == (t.at)(r));
    assert(split_read::location(x.q(z), b, i) =~= seq![r[0], z, i]);
    assert(r[0] * (2 * k) + j == (r[0] * 2 + z) * k + i) by (nonlinear_arith)
        requires
            j == z * k + i,
    ;
}

proof fn partition(x: Pair, z: int, i: int)
    requires
        x.valid(),
        0 <= z < 2,
        0 <= i <= x.p.k,
    ensures
        x.dense(z * x.p.k + i) == x.dense(z * x.p.k) + x.part(z, i),
    decreases i,
{
    let k = x.p.k as int;
    if i == 0 {
        assert(x.part(z, 0) == 0real);
    } else {
        partition(x, z, i - 1);
        operand(x, 0, z, i - 1);
        operand(x, 1, z, i - 1);
        let j = z * k + i - 1;
        assert(z == 0 || z == 1);
        assert(j >= 0);
        assert(seq![].push(x.row).push(j) =~= x.cell(0, j));
        assert(seq![].push(x.col).push(j) =~= x.cell(1, j));
        let xs = split_read::factors(x.inp, x.q(z));
        let term = (xs.left)(i - 1) * (xs.right)(i - 1);
        assert(x.dense(j + 1) == x.dense(j) + term);
        assert(x.part(z, i) == x.part(z, i - 1) + term);
    }
}

/// In exact arithmetic, a split followed by addition agrees with the
/// unpartitioned dot product for every legal input and output position.
pub proof fn projection(s: &OpSpec, x: Pair)
    requires
        split_spec(s, x.p),
        input_valid(s, &x.inp),
        x.valid(),
    ensures
        ({
            let a = out_expr_eval(s, &x.inp, x.q(0));
            let b = out_expr_eval(s, &x.inp, x.q(1));
            &&& a is Real && b is Real
            &&& a->Real_0.x + b->Real_0.x == x.dense(2 * x.p.k)
        }),
{
    let k = x.p.k as int;
    split_math::shapes(s, x.p, x.inp);
    let sh = buffer_shape(s, &x.inp, 2);
    assert forall|z: int| 0 <= z < 2 implies inside(sh, #[trigger] x.q(z)) by {
        assert forall|i: int| 0 <= i < 3 implies 0 <= #[trigger] x.q(z)[i] < sh[i] by {
            assert(i == 0 || i == 1 || i == 2);
        }
    }
    split_math::evaluate(s, x.p, x.inp, x.q(0));
    split_math::evaluate(s, x.p, x.inp, x.q(1));
    partition(x, 0, k);
    partition(x, 1, k);
    assert(x.dense(0) == 0real);
}

} // verus!
