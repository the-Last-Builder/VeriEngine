//! One linear index per box cell. A missing global address is a zero fill,
//! never a read at a wrapped coordinate and never a store to a padding cell.
use super::*;
use vstd::arithmetic::div_mod::*;
use vstd::arithmetic::mul::*;

verus! {

pub open spec fn position(q: Request, i: int) -> Shape {
    let x = q.x + i % q.cols();
    if q.shape.len() == 1 {
        seq![x]
    } else {
        seq![q.y + i / q.cols(), x]
    }
}

pub open spec fn shared(q: Request, i: int) -> int {
    q.shared + i * q.width()
}

pub open spec fn global(q: Request, i: int) -> Option<int> {
    let pos = position(q, i);
    if inside(q.shape, pos) {
        Some(q.allocation.base + offset(q.shape, pos) * q.width())
    } else {
        None
    }
}

pub proof fn lemma_bytes(q: Request)
    requires
        q.supported(),
    ensures
        q.width() == 2 || q.width() == 4,
        1 <= q.count() <= 65536,
        0 < q.bytes() <= 1048575 && q.bytes() % 16 == 0,
{
    let w = q.width();
    let c = q.cols();
    let r = q.rows();
    assert(1 <= r * c <= 65536) by (nonlinear_arith)
        requires
            1 <= r <= 256,
            1 <= c <= 256,
    ;
    assert(r * c * w == 16 * (r * ((c * w) / 16))) by (nonlinear_arith)
        requires
            c * w == 16 * ((c * w) / 16),
    ;
}

proof fn split(i: int, pitch: int, rows: int)
    requires
        0 < pitch,
        0 <= i < rows * pitch,
    ensures
        0 <= i % pitch < pitch,
        0 <= i / pitch < rows,
        i == (i / pitch) * pitch + i % pitch,
{
    lemma_fundamental_div_mod(i, pitch);
    lemma_mod_bound(i, pitch);
    lemma_mul_is_commutative(pitch, i / pitch);
    if i / pitch >= rows {
        lemma_mul_inequality(rows, i / pitch, pitch);
    }
    if i / pitch < 0 {
        lemma_mul_inequality(i / pitch, -1, pitch);
    }
}

/// Every point in the box, including the final column of the final row,
/// has exactly one index. No rounding down to a complete global row.
pub proof fn lemma_box(q: Request, col: int, row: int) -> (i: int)
    requires
        q.supported(),
        0 <= col < q.cols(),
        0 <= row < q.rows(),
    ensures
        i == row * q.cols() + col && 0 <= i < q.count(),
        position(q, i) == if q.shape.len() == 1 {
            seq![q.x + col]
        } else {
            seq![q.y + row, q.x + col]
        },
        forall|j: int| 0 <= j < q.count() && #[trigger] position(q, j) == position(q, i) ==> j == i,
{
    let i = row * q.cols() + col;
    lemma_mul_inequality(0, row, q.cols());
    lemma_mul_inequality(row + 1, q.rows(), q.cols());
    lemma_mul_is_distributive_add_other_way(q.cols(), row, 1);
    lemma_fundamental_div_mod_converse(i, q.cols(), row, col);
    assert forall|j: int|
        0 <= j < q.count() && #[trigger] position(q, j) == position(q, i) implies j == i by {
        split(j, q.cols(), q.rows());
        if q.shape.len() == 1 {
            assert(position(q, j)[0] == q.x + col);
        } else {
            assert(position(q, j)[0] == q.y + row && position(q, j)[1] == q.x + col);
        }
        assert(j % q.cols() == col && j / q.cols() == row);
    }
    i
}

/// The shared footprint is exactly the charged interval, with no holes.
pub proof fn lemma_byte(q: Request, a: int) -> (i: int)
    requires
        q.supported(),
        q.shared <= a < q.shared + q.bytes(),
    ensures
        0 <= i < q.count(),
        shared(q, i) <= a < shared(q, i) + q.width(),
        forall|j: int| #[trigger] shared(q, j) <= a < shared(q, j) + q.width() ==> j == i,
{
    lemma_bytes(q);
    split(a - q.shared, q.width(), q.count());
    (a - q.shared) / q.width()
}

proof fn last_axis(s: Shape, p: Shape)
    requires
        s.len() == 1,
        p.len() == 1,
        s[0] > 0,
    ensures
        size(s) == s[0],
        offset(s, p) == p[0],
{
    reveal_with_fuel(size, 2);
    reveal_with_fuel(offset, 2);
    assert(size(s.skip(1)) == 1);
    assert(offset(s.skip(1), p.skip(1)) == 0);
    lemma_mul_basics(s[0]);
    lemma_mul_basics(p[0]);
}

/// The existing row-major math offset is computed only for a valid point.
proof fn linear(q: Request, i: int)
    requires
        q.supported(),
        0 <= i < q.count(),
        inside(q.shape, position(q, i)),
    ensures
        ({
            let k = offset(q.shape, position(q, i));
            &&& 0 <= k < q.height() * q.pitch()
            &&& k == (q.y + i / q.cols()) * q.pitch() + (q.x + i % q.cols())
            &&& k % q.pitch() == q.x + i % q.cols()
            &&& k / q.pitch() == q.y + i / q.cols()
        }),
{
    split(i, q.cols(), q.rows());
    let x = q.x + i % q.cols();
    let y = q.y + i / q.cols();
    lemma_mul_basics(q.pitch());
    if q.shape.len() == 1 {
        assert(position(q, i)[0] == x);
        last_axis(q.shape, position(q, i));
        assert(y == 0);
    } else {
        assert(position(q, i)[0] == y && position(q, i)[1] == x);
        assert(q.shape.skip(1)[0] == q.pitch());
        assert(position(q, i).skip(1)[0] == x);
        last_axis(q.shape.skip(1), position(q, i).skip(1));
        assert(offset(q.shape, position(q, i)) == position(q, i)[0] * size(q.shape.skip(1))
            + offset(q.shape.skip(1), position(q, i).skip(1)));
        assert(size(q.shape.skip(1)) == q.pitch());
        assert(position(q, i)[0] * size(q.shape.skip(1)) == y * q.pitch());
    }
    assert(0 <= x < q.pitch() && 0 <= y < q.height());
    assert(offset(q.shape, position(q, i)) == y * q.pitch() + x);
    lemma_fundamental_div_mod_converse(y * q.pitch() + x, q.pitch(), y, x);
    lemma_mul_inequality(0, y, q.pitch());
    lemma_mul_inequality(y + 1, q.height(), q.pitch());
    lemma_mul_is_distributive_add_other_way(q.pitch(), y, 1);
}

pub proof fn lemma_element(q: Request, i: int)
    requires
        q.supported(),
        0 <= i < q.count(),
    ensures
        q.shared <= shared(q, i) && shared(q, i) + q.width() <= q.shared + q.bytes(),
        shared(q, i) % q.width() == 0,
        match global(q, i) {
            Some(a) => {
                &&& inside(q.shape, position(q, i))
                &&& a == q.allocation.base + offset(q.shape, position(q, i)) * q.width()
                &&& a == q.allocation.base + ((q.y + i / q.cols()) * q.pitch() + (q.x + i
                    % q.cols())) * q.width()
                &&& a % q.width() == 0 && q.allocation.base <= a
                &&& a + q.width() <= q.allocation.base + q.allocation.bytes <= 18446744073709551616
            },
            None => q.barrier is Some && q.desc.map.oob_zero && !inside(q.shape, position(q, i)),
        },
{
    lemma_bytes(q);
    split(i, q.cols(), q.rows());
    if inside(q.shape, position(q, i)) {
        linear(q, i);
    } else if q.barrier is None || !q.desc.map.oob_zero {
        assert forall|j: int| 0 <= j < q.shape.len() implies 0 <= #[trigger] position(q, i)[j]
            < q.shape[j] by {
            assert(j == 0 || j == 1);
        }
        assert(false);
    }
}

/// Distinct cells do not overwrite one another, even on partial loads.
pub proof fn lemma_distinct(q: Request, i: int, j: int)
    requires
        q.supported(),
        0 <= i < j < q.count(),
    ensures
        shared(q, i) + q.width() <= shared(q, j),
        match (global(q, i), global(q, j)) {
            (Some(a), Some(b)) => a + q.width() <= b || b + q.width() <= a,
            _ => true,
        },
{
    lemma_bytes(q);
    if inside(q.shape, position(q, i)) && inside(q.shape, position(q, j)) {
        linear(q, i);
        linear(q, j);
        split(i, q.cols(), q.rows());
        split(j, q.cols(), q.rows());
        assert(offset(q.shape, position(q, i)) != offset(q.shape, position(q, j)));
    }
}

} // verus!
