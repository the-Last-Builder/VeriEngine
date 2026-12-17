//! Two-sided inverses for tile coordinates and Cartesian products of axes.
use crate::partition::{check_row_partition, RowMap};
#[cfg(verus_only)]
use crate::partition::{exact_partition, row_at, writer};
#[cfg(verus_only)]
use crate::swizzle::lemma_flatten_2d_in_bounds;
#[cfg(verus_only)]
use vstd::arithmetic::div_mod::{
    lemma_div_pos_is_pos, lemma_fundamental_div_mod, lemma_fundamental_div_mod_converse,
    lemma_mod_bound, lemma_mod_mod, lemma_multiply_divide_lt,
};
#[cfg(verus_only)]
use vstd::arithmetic::mul::{lemma_mul_is_commutative, lemma_mul_is_distributive_sub_other_way};
use vstd::prelude::*;

verus! {

pub open spec fn spec_perm_bijection(order: Seq<u32>, inv: Seq<u32>) -> bool {
    &&& order.len() == inv.len()
    &&& forall|i: int|
        0 <= i < order.len() ==> {
            let k = #[trigger] order[i] as int;
            &&& 0 <= k < inv.len()
            &&& inv[k] == i
        }
    &&& forall|k: int|
        0 <= k < inv.len() ==> {
            let i = #[trigger] inv[k] as int;
            &&& 0 <= i < order.len()
            &&& order[i] == k
        }
}

pub proof fn lemma_perm_bijection_complete_and_unique(order: Seq<u32>, inv: Seq<u32>, k: int)
    requires
        spec_perm_bijection(order, inv),
        0 <= k < order.len(),
    ensures
        0 <= inv[k] < order.len(),
        order[inv[k] as int] == k,
        forall|i: int| 0 <= i < order.len() && #[trigger] order[i] == k ==> i == inv[k],
{
}

/// A permutation is a row partition with one thread and one unit-stride map per slot.
proof fn lemma_unit_rows(order: Seq<u32>, inv: Seq<u32>, maps: Seq<RowMap>, inverse: Seq<usize>)
    requires
        order.len() == inv.len() == maps.len() == inverse.len(),
        forall|i: int| 0 <= i < order.len() ==> #[trigger] maps[i].first == order[i],
        forall|i: int| 0 <= i < order.len() ==> #[trigger] inverse[i] == inv[i],
        exact_partition(order.len() as int, 1, maps, inverse, false),
    ensures
        spec_perm_bijection(order, inv),
{
    assert forall|i: int| 0 <= i < order.len() implies {
        let k = #[trigger] order[i] as int;
        &&& 0 <= k < inv.len()
        &&& inv[k] == i
    } by {
        let k = row_at(maps, i, 0);
        assert(k == order[i]);
        assert(writer(1, maps, inverse, false, k) == (i, 0int));
    }
    assert forall|k: int| 0 <= k < inv.len() implies {
        let i = #[trigger] inv[k] as int;
        &&& 0 <= i < order.len()
        &&& order[i] == k
    } by {
        let p = writer(1, maps, inverse, false, k);
        assert(row_at(maps, p.0, p.1) == k);
        assert(p.0 == inv[k]);
        assert(p.1 == 0);
        vstd::arithmetic::mul::lemma_mul_basics(maps[p.0].step as int);
        assert(maps[p.0].first == order[p.0]);
    }
}

pub fn check_perm_inverse(order: &Vec<u32>, inv: &Vec<u32>) -> (ok: bool)
    ensures
        ok ==> order@.len() > 0 && spec_perm_bijection(order@, inv@),
{
    if order.is_empty() || order.len() != inv.len() || order.len() > u32::MAX as usize {
        return false;
    }
    let mut maps: Vec<RowMap> = Vec::new();
    let mut inverse = Vec::new();
    let mut i = 0usize;
    while i < order.len()
        invariant
            i == maps.len() == inverse.len() <= order.len() == inv.len(),
            forall|j: int| 0 <= j < i ==> #[trigger] maps@[j].first == order@[j],
            forall|j: int| 0 <= j < i ==> #[trigger] inverse@[j] == inv@[j],
        decreases order.len() - i,
    {
        maps.push(RowMap { first: order[i], step: 1 });
        inverse.push(inv[i] as usize);
        i = i + 1;
    }
    if !check_row_partition(order.len() as u32, 1, &maps, &inverse, false) {
        return false;
    }
    proof {
        lemma_unit_rows(order@, inv@, maps@, inverse@);
    }
    true
}

pub open spec fn tile_index(n: int, reversed: bool, cta: int) -> int {
    if reversed {
        (n - 1) - cta
    } else {
        cta
    }
}

pub proof fn lemma_reversed_cta_bijection(n_ctas: int, cta: int)
    requires
        0 <= cta < n_ctas,
    ensures
        0 <= tile_index(n_ctas, true, cta) < n_ctas,
        tile_index(n_ctas, true, tile_index(n_ctas, true, cta)) == cta,
{
}

pub open spec fn cta_writer(n: int, tile: int, reversed: bool, coord: int) -> (int, int) {
    (tile_index(n, reversed, coord / tile), coord % tile)
}

pub open spec fn cta_coord(n: int, tile: int, reversed: bool, p: (int, int)) -> int {
    tile_index(n, reversed, p.0) * tile + p.1
}

/// A partial last tile denotes only stores satisfying `coord < dim_len`.
pub open spec fn spec_cta_tile_bijection(
    dim_len: int,
    n_ctas: int,
    tile_size: int,
    reversed: bool,
) -> bool {
    &&& n_ctas > 0 && tile_size > 0
    &&& (n_ctas - 1) * tile_size < dim_len <= n_ctas * tile_size
    &&& forall|x: int|
        0 <= x < dim_len ==> {
            let p = #[trigger] cta_writer(n_ctas, tile_size, reversed, x);
            &&& 0 <= p.0 < n_ctas && 0 <= p.1 < tile_size
            &&& cta_coord(n_ctas, tile_size, reversed, p) == x
        }
    &&& forall|p: (int, int)|
        0 <= p.0 < n_ctas && 0 <= p.1 < tile_size ==> {
            let x = #[trigger] cta_coord(n_ctas, tile_size, reversed, p);
            &&& 0 <= x < n_ctas * tile_size
            &&& cta_writer(n_ctas, tile_size, reversed, x) == p
        }
}

pub proof fn lemma_cta_tile_bijection(dim: int, n: int, tile: int, rev: bool)
    requires
        n > 0,
        tile > 0,
        (n - 1) * tile < dim <= n * tile,
    ensures
        spec_cta_tile_bijection(dim, n, tile, rev),
{
    assert forall|x: int| 0 <= x < dim implies {
        let p = #[trigger] cta_writer(n, tile, rev, x);
        &&& 0 <= p.0 < n && 0 <= p.1 < tile
        &&& cta_coord(n, tile, rev, p) == x
    } by {
        lemma_mul_is_commutative(n, tile);
        lemma_multiply_divide_lt(x, tile, n);
        lemma_div_pos_is_pos(x, tile);
        lemma_mod_bound(x, tile);
        lemma_fundamental_div_mod(x, tile);
        lemma_mul_is_commutative(tile, x / tile);
        lemma_reversed_cta_bijection(n, x / tile);
    }
    assert forall|p: (int, int)| 0 <= p.0 < n && 0 <= p.1 < tile implies {
        let x = #[trigger] cta_coord(n, tile, rev, p);
        &&& 0 <= x < n * tile
        &&& cta_writer(n, tile, rev, x) == p
    } by {
        lemma_reversed_cta_bijection(n, p.0);
        let q = tile_index(n, rev, p.0);
        lemma_flatten_2d_in_bounds(q, p.1, 1, n, tile);
        lemma_mul_is_commutative(q, tile);
        lemma_fundamental_div_mod_converse(cta_coord(n, tile, rev, p), tile, q, p.1);
    }
}

pub ghost struct TileAxis {
    pub cta_axis: Option<u8>,
    pub reversed_cta: bool,
    pub tile_size: u32,
    pub sub_tiles: u32,
    pub sub_tile_order: Seq<u32>,
    pub sub_tile_inverse: Seq<u32>,
}

pub open spec fn sub_tile_span(a: TileAxis) -> int {
    a.tile_size as int / a.sub_tiles as int
}

/// Writer components are CTA id, store slot (before permutation), and item within the slot.
pub open spec fn axis_writer(a: TileAxis, n: int, x: int) -> (int, int, int) {
    let p = cta_writer(n, a.tile_size as int, a.reversed_cta, x);
    let q = cta_writer(a.sub_tiles as int, sub_tile_span(a), false, p.1);
    (p.0, a.sub_tile_inverse[q.0] as int, q.1)
}

pub open spec fn axis_coord(a: TileAxis, n: int, p: (int, int, int)) -> int {
    let offset = a.sub_tile_order[p.1] as int * sub_tile_span(a) + p.2;
    cta_coord(n, a.tile_size as int, a.reversed_cta, (p.0, offset))
}

pub open spec fn axis_writer_valid(a: TileAxis, n: int, p: (int, int, int)) -> bool {
    0 <= p.0 < n && 0 <= p.1 < a.sub_tiles && 0 <= p.2 < sub_tile_span(a)
}

pub open spec fn spec_axis_partition_exact(axis: TileAxis, dim_len: int, n_ctas: int) -> bool {
    &&& match axis.cta_axis {
        Some(g) => g < 3,
        None => n_ctas == 1 && !axis.reversed_cta,
    }
    &&& axis.sub_tiles == axis.sub_tile_order.len() > 0
    &&& spec_perm_bijection(axis.sub_tile_order, axis.sub_tile_inverse)
    &&& sub_tile_span(axis) > 0
    &&& axis.tile_size == axis.sub_tiles as int * sub_tile_span(axis)
    &&& dim_len == n_ctas * axis.tile_size as int
    &&& spec_cta_tile_bijection(dim_len, n_ctas, axis.tile_size as int, axis.reversed_cta)
    &&& forall|x: int|
        0 <= x < dim_len ==> {
            let p = #[trigger] axis_writer(axis, n_ctas, x);
            &&& axis_writer_valid(axis, n_ctas, p)
            &&& axis_coord(axis, n_ctas, p) == x
        }
    &&& forall|p: (int, int, int)|
        axis_writer_valid(axis, n_ctas, p) ==> {
            let x = #[trigger] axis_coord(axis, n_ctas, p);
            &&& 0 <= x < dim_len
            &&& axis_writer(axis, n_ctas, x) == p
        }
}

pub proof fn lemma_axis_partition(a: TileAxis, dim: int, n: int)
    requires
        a.sub_tiles == a.sub_tile_order.len() > 0,
        spec_perm_bijection(a.sub_tile_order, a.sub_tile_inverse),
        sub_tile_span(a) > 0,
        a.tile_size == a.sub_tiles as int * sub_tile_span(a) > 0,
        dim == n * a.tile_size as int,
        n > 0,
        match a.cta_axis {
            Some(g) => g < 3,
            None => n == 1 && !a.reversed_cta,
        },
    ensures
        spec_axis_partition_exact(a, dim, n),
{
    let t = a.tile_size as int;
    let s = a.sub_tiles as int;
    let span = sub_tile_span(a);
    lemma_mul_is_distributive_sub_other_way(t, n, 1);
    lemma_mul_is_distributive_sub_other_way(span, s, 1);
    lemma_cta_tile_bijection(dim, n, t, a.reversed_cta);
    lemma_cta_tile_bijection(t, s, span, false);
    assert forall|x: int| 0 <= x < dim implies {
        let p = #[trigger] axis_writer(a, n, x);
        &&& axis_writer_valid(a, n, p)
        &&& axis_coord(a, n, p) == x
    } by {
        let outer = cta_writer(n, t, a.reversed_cta, x);
        let inner = cta_writer(s, span, false, outer.1);
        assert(0 <= outer.1 < t);
        assert(cta_coord(s, span, false, inner) == outer.1);
        lemma_perm_bijection_complete_and_unique(a.sub_tile_order, a.sub_tile_inverse, inner.0);
    }
    assert forall|p: (int, int, int)| axis_writer_valid(a, n, p) implies {
        let x = #[trigger] axis_coord(a, n, p);
        &&& 0 <= x < dim
        &&& axis_writer(a, n, x) == p
    } by {
        let k = a.sub_tile_order[p.1] as int;
        assert(a.sub_tile_inverse[k] == p.1);
        let offset = cta_coord(s, span, false, (k, p.2));
        assert(0 <= offset < t);
        assert(cta_writer(s, span, false, offset) == (k, p.2));
        assert(cta_writer(n, t, a.reversed_cta, axis_coord(a, n, p)) == (p.0, offset));
    }
}

/// CTA ids are in output-axis order. Unmapped output axes have only the id zero.
pub open spec fn axis_ctas(a: TileAxis, grid: Seq<int>) -> int {
    match a.cta_axis {
        None => 1,
        Some(g) => grid[g as int],
    }
}

pub open spec fn grid_used(axes: Seq<TileAxis>, g: int) -> bool {
    exists|i: int| 0 <= i < axes.len() && #[trigger] axes[i].cta_axis == Some(g as u8)
}

pub open spec fn grid_unique(axes: Seq<TileAxis>, g: int) -> bool {
    forall|i: int, j: int|
        0 <= i < j < axes.len() && #[trigger] axes[i].cta_axis == Some(g as u8)
            ==> #[trigger] axes[j].cta_axis != Some(g as u8)
}

pub open spec fn grid_mapped(axes: Seq<TileAxis>, grid: Seq<int>) -> bool {
    &&& grid.len() == 3
    &&& forall|i: int|
        0 <= i < axes.len() ==> match #[trigger] axes[i].cta_axis {
            Some(g) => g < 3,
            None => true,
        }
    &&& forall|g: int|
        0 <= g < 3 ==> grid_unique(axes, g) && (grid_used(axes, g) || #[trigger] grid[g] == 1)
}

pub open spec fn in_shape(coords: Seq<int>, dims: Seq<int>) -> bool {
    &&& coords.len() == dims.len()
    &&& forall|i: int| 0 <= i < dims.len() ==> 0 <= #[trigger] coords[i] < dims[i]
}

pub open spec fn nd_writer_valid(
    axes: Seq<TileAxis>,
    grid: Seq<int>,
    p: Seq<(int, int, int)>,
) -> bool {
    &&& p.len() == axes.len()
    &&& forall|i: int|
        0 <= i < p.len() ==> axis_writer_valid(axes[i], axis_ctas(axes[i], grid), #[trigger] p[i])
}

pub open spec fn nd_writer(axes: Seq<TileAxis>, grid: Seq<int>, coords: Seq<int>) -> Seq<
    (int, int, int),
> {
    Seq::new(axes.len(), |i: int| axis_writer(axes[i], axis_ctas(axes[i], grid), coords[i]))
}

pub open spec fn nd_coords(axes: Seq<TileAxis>, grid: Seq<int>, p: Seq<(int, int, int)>) -> Seq<
    int,
> {
    Seq::new(axes.len(), |i: int| axis_coord(axes[i], axis_ctas(axes[i], grid), p[i]))
}

pub open spec fn spec_nd_partition_exact(
    axes: Seq<TileAxis>,
    dim_lens: Seq<int>,
    grid_lens: Seq<int>,
) -> bool {
    &&& 1 <= axes.len() == dim_lens.len() <= 4
    &&& grid_mapped(axes, grid_lens)
    &&& forall|i: int|
        0 <= i < axes.len() ==> spec_axis_partition_exact(
            #[trigger] axes[i],
            dim_lens[i],
            axis_ctas(axes[i], grid_lens),
        )
    &&& forall|x: Seq<int>|
        in_shape(x, dim_lens) ==> {
            let p = #[trigger] nd_writer(axes, grid_lens, x);
            &&& nd_writer_valid(axes, grid_lens, p)
            &&& nd_coords(axes, grid_lens, p) == x
        }
    &&& forall|p: Seq<(int, int, int)>|
        nd_writer_valid(axes, grid_lens, p) ==> {
            let x = #[trigger] nd_coords(axes, grid_lens, p);
            &&& in_shape(x, dim_lens)
            &&& nd_writer(axes, grid_lens, x) == p
        }
}

pub proof fn lemma_cartesian_bijection(axes: Seq<TileAxis>, dims: Seq<int>, grid: Seq<int>)
    requires
        1 <= axes.len() == dims.len() <= 4,
        grid_mapped(axes, grid),
        forall|i: int|
            0 <= i < axes.len() ==> spec_axis_partition_exact(
                #[trigger] axes[i],
                dims[i],
                axis_ctas(axes[i], grid),
            ),
    ensures
        spec_nd_partition_exact(axes, dims, grid),
{
    assert forall|x: Seq<int>| in_shape(x, dims) implies {
        let p = #[trigger] nd_writer(axes, grid, x);
        &&& nd_writer_valid(axes, grid, p)
        &&& nd_coords(axes, grid, p) == x
    } by {
        let p = nd_writer(axes, grid, x);
        assert forall|i: int| 0 <= i < dims.len() implies {
            &&& axis_writer_valid(axes[i], axis_ctas(axes[i], grid), #[trigger] p[i])
            &&& nd_coords(axes, grid, p)[i] == x[i]
        } by {
            let a = axes[i];
            assert(p[i] == axis_writer(a, axis_ctas(a, grid), x[i]));
        }
        assert(nd_coords(axes, grid, p) =~= x);
    }
    assert forall|p: Seq<(int, int, int)>| nd_writer_valid(axes, grid, p) implies {
        let x = #[trigger] nd_coords(axes, grid, p);
        &&& in_shape(x, dims)
        &&& nd_writer(axes, grid, x) == p
    } by {
        let x = nd_coords(axes, grid, p);
        assert forall|i: int| 0 <= i < dims.len() implies {
            &&& 0 <= #[trigger] x[i] < dims[i]
            &&& nd_writer(axes, grid, x)[i] == p[i]
        } by {
            let a = axes[i];
            assert(x[i] == axis_coord(a, axis_ctas(a, grid), p[i]));
        }
        assert(nd_writer(axes, grid, x) =~= p);
    }
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accepts_nontrivial_inverse() {
        assert!(check_perm_inverse(&vec![1, 2, 0], &vec![2, 0, 1]));
    }

    #[test]
    fn rejects_holes_duplicates_and_false_inverses() {
        assert!(!check_perm_inverse(&vec![], &vec![]));
        assert!(!check_perm_inverse(&vec![0], &vec![0, 1]));
        assert!(!check_perm_inverse(&vec![1, 1], &vec![1, 0]));
        assert!(!check_perm_inverse(&vec![1, 2, 0], &vec![1, 2, 0]));
        assert!(!check_perm_inverse(&vec![0, 1], &vec![0, u32::MAX]));
        assert!(!check_perm_inverse(&vec![u32::MAX], &vec![0]));
    }
}
