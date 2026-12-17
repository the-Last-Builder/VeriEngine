//! Two-sided inverses for tiled output stores. The certificate grows with the number of
//! sub-tiles, not with the output shape or grid size.
use super::types::{
    reject, AxisPartitionWitness, CheckRejection, CoreDimBound, CoreLaunch, CoreOpKind, CoreOpSpec,
    DimExpr, RejectCode, RejectVerdict, TilePartitionWitness,
};
use crate::ir_aux::CheckDomain;
use crate::partition::{check_row_partition, RowMap};
#[cfg(verus_only)]
use crate::partition::{exact_partition, row_at, writer};
#[cfg(verus_only)]
use crate::swizzle::lemma_flatten_2d_in_bounds;
#[cfg(verus_only)]
use verikernel_spec_model::spec_output_buf_id;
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

/// A partial last tile denotes only stores satisfying `coord < dim_len`. Without a
/// verified tail predicate the executable checker requires equality with the padded length.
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

pub open spec fn sub_tile_span(a: AxisPartitionWitness) -> int {
    a.tile_size as int / a.sub_tiles as int
}

/// Writer components are CTA id, store slot (before permutation), and item within the slot.
pub open spec fn axis_writer(a: AxisPartitionWitness, n: int, x: int) -> (int, int, int) {
    let p = cta_writer(n, a.tile_size as int, a.reversed_cta, x);
    let q = cta_writer(a.sub_tiles as int, sub_tile_span(a), false, p.1);
    (p.0, a.sub_tile_inverse@[q.0] as int, q.1)
}

pub open spec fn axis_coord(a: AxisPartitionWitness, n: int, p: (int, int, int)) -> int {
    let offset = a.sub_tile_order@[p.1] as int * sub_tile_span(a) + p.2;
    cta_coord(n, a.tile_size as int, a.reversed_cta, (p.0, offset))
}

pub open spec fn axis_writer_valid(a: AxisPartitionWitness, n: int, p: (int, int, int)) -> bool {
    0 <= p.0 < n && 0 <= p.1 < a.sub_tiles && 0 <= p.2 < sub_tile_span(a)
}

pub open spec fn spec_axis_partition_exact(
    axis: AxisPartitionWitness,
    dim_len: int,
    n_ctas: int,
) -> bool {
    &&& match axis.cta_axis {
        Some(g) => g < 3,
        None => n_ctas == 1 && !axis.reversed_cta,
    }
    &&& axis.sub_tiles == axis.sub_tile_order@.len() > 0
    &&& spec_perm_bijection(axis.sub_tile_order@, axis.sub_tile_inverse@)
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

proof fn lemma_axis_partition(a: AxisPartitionWitness, dim: int, n: int)
    requires
        a.sub_tiles == a.sub_tile_order@.len() > 0,
        spec_perm_bijection(a.sub_tile_order@, a.sub_tile_inverse@),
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
        lemma_perm_bijection_complete_and_unique(a.sub_tile_order@, a.sub_tile_inverse@, inner.0);
    }
    assert forall|p: (int, int, int)| axis_writer_valid(a, n, p) implies {
        let x = #[trigger] axis_coord(a, n, p);
        &&& 0 <= x < dim
        &&& axis_writer(a, n, x) == p
    } by {
        let k = a.sub_tile_order@[p.1] as int;
        assert(a.sub_tile_inverse@[k] == p.1);
        let offset = cta_coord(s, span, false, (k, p.2));
        assert(0 <= offset < t);
        assert(cta_writer(s, span, false, offset) == (k, p.2));
        assert(cta_writer(n, t, a.reversed_cta, axis_coord(a, n, p)) == (p.0, offset));
    }
}

/// Evaluate symbolic lengths over a common assignment of the operator dimensions.
pub open spec fn dim_value(expr: DimExpr, env: spec_fn(u32) -> int) -> int {
    match expr {
        DimExpr::Const { val } => val as int,
        DimExpr::Dim { dim_id } => env(dim_id),
        DimExpr::DivConst { dim_id, divisor } => env(dim_id) / divisor as int,
        DimExpr::CdivConst { dim_id, divisor } => {
            let d = env(dim_id);
            d / divisor as int + if d % divisor as int == 0 {
                0int
            } else {
                1int
            }
        },
    }
}

pub open spec fn within_bound(b: CoreDimBound, d: int) -> bool {
    b.min <= d <= b.max && b.multiple_of > 0 && d % b.multiple_of as int == 0
}

pub open spec fn grid_count(grid: Option<DimExpr>, env: spec_fn(u32) -> int) -> int {
    match grid {
        Some(e) => dim_value(e, env),
        None => 1,
    }
}

/// Exact division of the dimension for every length allowed by the symbolic bound.
proof fn lemma_exact_grid(d: int, m: int, t: int)
    requires
        d > 0,
        m > 0,
        t > 0,
        d % m == 0,
        m % t == 0,
    ensures
        d % t == 0,
        d / t > 0,
        d == (d / t) * t,
{
    lemma_fundamental_div_mod(m, t);
    lemma_div_pos_is_pos(m, t);
    vstd::arithmetic::mul::lemma_mul_basics(t);
    assert(m / t > 0);
    lemma_mod_mod(d, t, m / t);
    assert(d % t == 0);
    lemma_fundamental_div_mod(d, t);
    lemma_div_pos_is_pos(d, t);
    lemma_mul_is_commutative(t, d / t);
}

pub open spec fn grid_exact(
    a: AxisPartitionWitness,
    b: CoreDimBound,
    grid: Option<DimExpr>,
) -> bool {
    let t = a.tile_size as int;
    &&& b.min > 0 && b.min <= b.max && b.multiple_of > 0 && t > 0
    &&& match a.dim_expr {
        DimExpr::Dim { dim_id } => dim_id == b.dim_id,
        DimExpr::Const { val } => b.min == b.max == val && val as int % b.multiple_of as int == 0,
        _ => false,
    }
    &&& match (a.cta_axis, grid) {
        (None, None) => !a.reversed_cta && b.min == b.max == t,
        (Some(g), Some(e)) => g < 3 && match e {
            DimExpr::Const { val } => b.min == b.max && b.min as int % t == 0 && b.min as int / t
                == val && val > 0,
            DimExpr::Dim { dim_id } => a.dim_expr == DimExpr::Dim { dim_id } && t == 1,
            DimExpr::CdivConst { dim_id, divisor }
            | DimExpr::DivConst { dim_id, divisor } => a.dim_expr == DimExpr::Dim { dim_id }
                && divisor == t && b.multiple_of as int % t == 0,
        },
        _ => false,
    }
}

fn check_grid(a: &AxisPartitionWitness, b: CoreDimBound, grid: Option<DimExpr>) -> (ok: bool)
    ensures
        ok ==> grid_exact(*a, b, grid),
{
    let t = a.tile_size as u64;
    if t == 0 || b.min == 0 || b.max < b.min || b.multiple_of == 0 || (b.min % b.multiple_of != 0
        && b.min / b.multiple_of == b.max / b.multiple_of) {
        return false;
    }
    match a.dim_expr {
        DimExpr::Dim { dim_id } => if dim_id != b.dim_id {
            return false;
        },
        DimExpr::Const { val } => if b.min != val || b.max != val || val % b.multiple_of != 0 {
            return false;
        },
        _ => return false,
    }
    match (a.cta_axis, grid) {
        (None, None) => !a.reversed_cta && b.min == t && b.max == t,
        (Some(g), Some(e)) => g < 3 && match e {
            DimExpr::Const { val } => b.min == b.max && b.min % t == 0 && b.min / t == val && val
                > 0,
            DimExpr::Dim { dim_id } => matches!(a.dim_expr, DimExpr::Dim { .. }) && dim_id
                == b.dim_id && t == 1,
            DimExpr::CdivConst { dim_id, divisor }
            | DimExpr::DivConst { dim_id, divisor } => matches!(a.dim_expr, DimExpr::Dim { .. })
                && dim_id == b.dim_id && divisor == t && b.multiple_of % t == 0,
        },
        _ => false,
    }
}

proof fn lemma_axis_instance(
    a: AxisPartitionWitness,
    b: CoreDimBound,
    grid: Option<DimExpr>,
    env: spec_fn(u32) -> int,
)
    requires
        grid_exact(a, b, grid),
        within_bound(b, dim_value(a.dim_expr, env)),
        a.sub_tiles == a.sub_tile_order@.len() > 0,
        spec_perm_bijection(a.sub_tile_order@, a.sub_tile_inverse@),
        sub_tile_span(a) > 0,
        a.tile_size == a.sub_tiles as int * sub_tile_span(a),
    ensures
        spec_axis_partition_exact(a, dim_value(a.dim_expr, env), grid_count(grid, env)),
{
    let d = dim_value(a.dim_expr, env);
    let t = a.tile_size as int;
    let n = grid_count(grid, env);
    match grid {
        Some(DimExpr::CdivConst { .. }) | Some(DimExpr::DivConst { .. }) => lemma_exact_grid(
            d,
            b.multiple_of as int,
            t,
        ),
        Some(DimExpr::Const { .. }) => {
            lemma_fundamental_div_mod(d, t);
            lemma_mul_is_commutative(t, n);
        },
        _ => {
            vstd::arithmetic::mul::lemma_mul_basics(d);
        },
    }
    lemma_axis_partition(a, d, n);
}

pub fn check_axis_partition(
    axis: &AxisPartitionWitness,
    dim_bound: CoreDimBound,
    grid_expr: Option<DimExpr>,
) -> (ok: bool)
    ensures
        ok ==> grid_exact(*axis, dim_bound, grid_expr),
        ok ==> forall|env: spec_fn(u32) -> int|
            within_bound(dim_bound, dim_value(axis.dim_expr, env))
                ==> #[trigger] spec_axis_partition_exact(
                *axis,
                dim_value(axis.dim_expr, env),
                grid_count(grid_expr, env),
            ),
{
    let t = axis.tile_size;
    let s = axis.sub_tiles;
    if !check_grid(axis, dim_bound, grid_expr) || s == 0 || t % s != 0 || t / s == 0
        || axis.sub_tile_order.len() != s as usize || !check_perm_inverse(
        &axis.sub_tile_order,
        &axis.sub_tile_inverse,
    ) {
        return false;
    }
    proof {
        lemma_fundamental_div_mod(t as int, s as int);
        assert forall|env: spec_fn(u32) -> int|
            within_bound(
                dim_bound,
                dim_value(axis.dim_expr, env),
            ) implies #[trigger] spec_axis_partition_exact(
            *axis,
            dim_value(axis.dim_expr, env),
            grid_count(grid_expr, env),
        ) by {
            lemma_axis_instance(*axis, dim_bound, grid_expr, env);
        }
    }
    true
}

/// CTA ids are in output-axis order. Unmapped output axes have only the id zero.
pub open spec fn axis_ctas(a: AxisPartitionWitness, grid: Seq<int>) -> int {
    match a.cta_axis {
        None => 1,
        Some(g) => grid[g as int],
    }
}

pub open spec fn grid_used(w: TilePartitionWitness, g: int) -> bool {
    exists|i: int| 0 <= i < w.axes.len() && #[trigger] w.axes@[i].cta_axis == Some(g as u8)
}

pub open spec fn grid_unique(w: TilePartitionWitness, g: int) -> bool {
    forall|i: int, j: int|
        0 <= i < j < w.axes.len() && #[trigger] w.axes@[i].cta_axis == Some(g as u8)
            ==> #[trigger] w.axes@[j].cta_axis != Some(g as u8)
}

pub open spec fn grid_mapped(w: TilePartitionWitness, grid: Seq<int>) -> bool {
    &&& grid.len() == 3
    &&& forall|i: int|
        0 <= i < w.axes.len() ==> match #[trigger] w.axes@[i].cta_axis {
            Some(g) => g < 3,
            None => true,
        }
    &&& forall|g: int|
        0 <= g < 3 ==> grid_unique(w, g) && (grid_used(w, g) || #[trigger] grid[g] == 1)
}

pub open spec fn in_shape(coords: Seq<int>, dims: Seq<int>) -> bool {
    &&& coords.len() == dims.len()
    &&& forall|i: int| 0 <= i < dims.len() ==> 0 <= #[trigger] coords[i] < dims[i]
}

pub open spec fn nd_writer_valid(
    w: TilePartitionWitness,
    grid: Seq<int>,
    p: Seq<(int, int, int)>,
) -> bool {
    &&& p.len() == w.axes.len()
    &&& forall|i: int|
        0 <= i < p.len() ==> axis_writer_valid(
            w.axes@[i],
            axis_ctas(w.axes@[i], grid),
            #[trigger] p[i],
        )
}

pub open spec fn nd_writer(w: TilePartitionWitness, grid: Seq<int>, coords: Seq<int>) -> Seq<
    (int, int, int),
> {
    Seq::new(
        w.axes@.len(),
        |i: int| axis_writer(w.axes@[i], axis_ctas(w.axes@[i], grid), coords[i]),
    )
}

pub open spec fn nd_coords(w: TilePartitionWitness, grid: Seq<int>, p: Seq<(int, int, int)>) -> Seq<
    int,
> {
    Seq::new(w.axes@.len(), |i: int| axis_coord(w.axes@[i], axis_ctas(w.axes@[i], grid), p[i]))
}

pub open spec fn spec_nd_partition_exact(
    w: TilePartitionWitness,
    dim_lens: Seq<int>,
    grid_lens: Seq<int>,
) -> bool {
    &&& 1 <= w.axes.len() == dim_lens.len() <= 4
    &&& grid_mapped(w, grid_lens)
    &&& forall|i: int|
        0 <= i < w.axes.len() ==> spec_axis_partition_exact(
            #[trigger] w.axes@[i],
            dim_lens[i],
            axis_ctas(w.axes@[i], grid_lens),
        )
    &&& forall|x: Seq<int>|
        in_shape(x, dim_lens) ==> {
            let p = #[trigger] nd_writer(w, grid_lens, x);
            &&& nd_writer_valid(w, grid_lens, p)
            &&& nd_coords(w, grid_lens, p) == x
        }
    &&& forall|p: Seq<(int, int, int)>|
        nd_writer_valid(w, grid_lens, p) ==> {
            let x = #[trigger] nd_coords(w, grid_lens, p);
            &&& in_shape(x, dim_lens)
            &&& nd_writer(w, grid_lens, x) == p
        }
}

pub proof fn lemma_cartesian_bijection(w: TilePartitionWitness, dims: Seq<int>, grid: Seq<int>)
    requires
        1 <= w.axes.len() == dims.len() <= 4,
        grid_mapped(w, grid),
        forall|i: int|
            0 <= i < w.axes.len() ==> spec_axis_partition_exact(
                #[trigger] w.axes@[i],
                dims[i],
                axis_ctas(w.axes@[i], grid),
            ),
    ensures
        spec_nd_partition_exact(w, dims, grid),
{
    assert forall|x: Seq<int>| in_shape(x, dims) implies {
        let p = #[trigger] nd_writer(w, grid, x);
        &&& nd_writer_valid(w, grid, p)
        &&& nd_coords(w, grid, p) == x
    } by {
        let p = nd_writer(w, grid, x);
        assert forall|i: int| 0 <= i < dims.len() implies {
            &&& axis_writer_valid(w.axes@[i], axis_ctas(w.axes@[i], grid), #[trigger] p[i])
            &&& nd_coords(w, grid, p)[i] == x[i]
        } by {
            let a = w.axes@[i];
            assert(p[i] == axis_writer(a, axis_ctas(a, grid), x[i]));
        }
        assert(nd_coords(w, grid, p) =~= x);
    }
    assert forall|p: Seq<(int, int, int)>| nd_writer_valid(w, grid, p) implies {
        let x = #[trigger] nd_coords(w, grid, p);
        &&& in_shape(x, dims)
        &&& nd_writer(w, grid, x) == p
    } by {
        let x = nd_coords(w, grid, p);
        assert forall|i: int| 0 <= i < dims.len() implies {
            &&& 0 <= #[trigger] x[i] < dims[i]
            &&& nd_writer(w, grid, x)[i] == p[i]
        } by {
            let a = w.axes@[i];
            assert(x[i] == axis_coord(a, axis_ctas(a, grid), p[i]));
        }
        assert(nd_writer(w, grid, x) =~= p);
    }
}

pub open spec fn dims_valid(spec: CoreOpSpec, env: spec_fn(u32) -> int) -> bool {
    forall|i: int|
        0 <= i < spec.dims.len() ==> {
            let b = #[trigger] spec.dims@[i];
            within_bound(b, env(b.dim_id))
        }
}

pub open spec fn output_shape(w: TilePartitionWitness, env: spec_fn(u32) -> int) -> Seq<int> {
    Seq::new(w.axes@.len(), |i: int| dim_value(w.axes@[i].dim_expr, env))
}

pub open spec fn launch_shape(launch: CoreLaunch, env: spec_fn(u32) -> int) -> Seq<int> {
    Seq::new(3, |g: int| dim_value(launch.grid@[g], env))
}

pub open spec fn output_matches(w: TilePartitionWitness, spec: CoreOpSpec) -> bool {
    &&& w.out_buf_id == spec_output_buf_id(spec.op)
    &&& exists|k: int|
        0 <= k < spec.buffers.len() && {
            let b = #[trigger] spec.buffers@[k];
            &&& b.buf_id == w.out_buf_id && b.writable && b.dims.len() == w.axes.len()
            &&& forall|i: int|
                0 <= i < w.axes.len() ==> #[trigger] w.axes@[i].dim_expr == b.dims@[i]
            &&& forall|j: int|
                0 <= j < spec.buffers.len() && #[trigger] spec.buffers@[j].buf_id == w.out_buf_id
                    ==> j == k
        }
}

fn find_output(spec: &CoreOpSpec, id: u32) -> (res: Option<usize>)
    ensures
        match res {
            Some(k) => {
                &&& k < spec.buffers.len() && id == spec_output_buf_id(spec.op)
                &&& spec.buffers@[k as int].buf_id == id && spec.buffers@[k as int].writable
                &&& forall|j: int|
                    0 <= j < spec.buffers.len() && #[trigger] spec.buffers@[j].buf_id == id ==> j
                        == k
            },
            None => true,
        },
{
    let out = match spec.op {
        CoreOpKind::Contract { out_buf, .. } => out_buf,
        CoreOpKind::CausalGqaAttention { out_buf, .. } => out_buf,
        CoreOpKind::ElementwiseScaleAdd { out_buf, .. } => out_buf,
    };
    if out != id {
        return None;
    }
    let mut k = spec.buffers.len();
    let mut i = 0usize;
    while i < spec.buffers.len()
        invariant
            i <= spec.buffers.len(),
            k == spec.buffers.len() || (k < i && spec.buffers@[k as int].buf_id == id
                && spec.buffers@[k as int].writable),
            forall|j: int| 0 <= j < i && #[trigger] spec.buffers@[j].buf_id == id ==> j == k,
        decreases spec.buffers.len() - i,
    {
        let b = &spec.buffers[i];
        if b.buf_id == id {
            if k != spec.buffers.len() || !b.writable {
                return None;
            }
            k = i;
        }
        i = i + 1;
    }
    if k < spec.buffers.len() {
        Some(k)
    } else {
        None
    }
}

fn find_bound(spec: &CoreOpSpec, expr: DimExpr) -> (res: Option<CoreDimBound>)
    ensures
        match res {
            Some(b) => forall|env: spec_fn(u32) -> int|
                dims_valid(*spec, env) ==> #[trigger] within_bound(b, dim_value(expr, env)),
            None => true,
        },
{
    let id = match expr {
        DimExpr::Const { val } => return Some(
            CoreDimBound { dim_id: 0, min: val, max: val, multiple_of: 1 },
        ),
        DimExpr::Dim { dim_id } => dim_id,
        _ => return None,
    };
    let mut found: Option<CoreDimBound> = None;
    let mut i = 0usize;
    while i < spec.dims.len()
        invariant
            i <= spec.dims.len(),
            match found {
                Some(b) => b.dim_id == id && exists|j: int|
                    0 <= j < i && #[trigger] spec.dims@[j] == b,
                None => true,
            },
        decreases spec.dims.len() - i,
    {
        let b = spec.dims[i];
        if b.dim_id == id {
            if found.is_some() {
                return None;
            }
            found = Some(b);
        }
        i = i + 1;
    }
    if let Some(b) = found {
        proof {
            let j = choose|j: int| 0 <= j < i && #[trigger] spec.dims@[j] == b;
            assert forall|env: spec_fn(u32) -> int|
                dims_valid(*spec, env) implies #[trigger] within_bound(b, dim_value(expr, env)) by {
                assert(within_bound(spec.dims@[j], env(id)));
            }
        }
    }
    found
}

spec fn axis_checked(a: AxisPartitionWitness, spec: CoreOpSpec, launch: CoreLaunch) -> bool {
    &&& match a.cta_axis {
        Some(g) => g < 3,
        None => true,
    }
    &&& forall|env: spec_fn(u32) -> int|
        dims_valid(spec, env) ==> #[trigger] spec_axis_partition_exact(
            a,
            dim_value(a.dim_expr, env),
            axis_ctas(a, launch_shape(launch, env)),
        )
}

fn check_output_axis(
    a: &AxisPartitionWitness,
    expr: DimExpr,
    spec: &CoreOpSpec,
    launch: &CoreLaunch,
) -> (ok: bool)
    ensures
        ok ==> a.dim_expr == expr && axis_checked(*a, *spec, *launch),
{
    let bound = match find_bound(spec, expr) {
        None => return false,
        Some(b) => b,
    };
    match (a.dim_expr, expr) {
        (DimExpr::Dim { dim_id: x }, DimExpr::Dim { dim_id: y }) => if x != y {
            return false;
        },
        (DimExpr::Const { val: x }, DimExpr::Const { val: y }) => if x != y {
            return false;
        },
        _ => return false,
    }
    let grid = match a.cta_axis {
        Some(g) => {
            if g >= 3 {
                return false;
            }
            Some(launch.grid[g as usize])
        },
        None => None,
    };
    if !check_axis_partition(a, bound, grid) {
        return false;
    }
    proof {
        assert forall|env: spec_fn(u32) -> int|
            dims_valid(*spec, env) implies #[trigger] spec_axis_partition_exact(
            *a,
            dim_value(a.dim_expr, env),
            axis_ctas(*a, launch_shape(*launch, env)),
        ) by {
            let d = dim_value(expr, env);
            assert(within_bound(bound, d));
            assert(spec_axis_partition_exact(*a, d, grid_count(grid, env)));
            assert(grid_count(grid, env) == axis_ctas(*a, launch_shape(*launch, env)));
        }
    }
    true
}

/// A non-unit grid dimension that no output axis consumes would duplicate all stores.
fn check_grid_axis(w: &TilePartitionWitness, g: u8, expr: DimExpr) -> (ok: bool)
    ensures
        ok ==> grid_unique(*w, g as int) && (grid_used(*w, g as int) || expr == DimExpr::Const {
            val: 1,
        }),
{
    let mut used = false;
    let mut i = 0usize;
    while i < w.axes.len()
        invariant
            i <= w.axes.len(),
            used == (exists|j: int| 0 <= j < i && #[trigger] w.axes@[j].cta_axis == Some(g)),
            forall|j: int, k: int|
                0 <= j < k < i && #[trigger] w.axes@[j].cta_axis == Some(g)
                    ==> #[trigger] w.axes@[k].cta_axis != Some(g),
        decreases w.axes.len() - i,
    {
        if let Some(axis) = w.axes[i].cta_axis {
            if axis == g {
                if used {
                    return false;
                }
                used = true;
            }
        }
        i = i + 1;
    }
    used || matches!(expr, DimExpr::Const { val: 1 })
}

proof fn lemma_checked_shape(
    w: TilePartitionWitness,
    spec: CoreOpSpec,
    launch: CoreLaunch,
    env: spec_fn(u32) -> int,
)
    requires
        1 <= w.axes.len() <= 4,
        dims_valid(spec, env),
        forall|i: int| 0 <= i < w.axes.len() ==> axis_checked(#[trigger] w.axes@[i], spec, launch),
        forall|g: int|
            0 <= g < 3 ==> grid_unique(w, g) && (grid_used(w, g) || #[trigger] launch.grid@[g]
                == DimExpr::Const { val: 1 }),
    ensures
        spec_nd_partition_exact(w, output_shape(w, env), launch_shape(launch, env)),
{
    let dims = output_shape(w, env);
    let grid = launch_shape(launch, env);
    assert forall|g: int| 0 <= g < 3 implies grid_unique(w, g) && (grid_used(w, g)
        || #[trigger] grid[g] == 1) by {
        assert(grid[g] == dim_value(launch.grid@[g], env));
    }
    assert forall|i: int| 0 <= i < w.axes.len() implies spec_axis_partition_exact(
        #[trigger] w.axes@[i],
        dims[i],
        axis_ctas(w.axes@[i], grid),
    ) by {
        let a = w.axes@[i];
        assert(dims[i] == dim_value(a.dim_expr, env));
        assert(axis_checked(a, spec, launch));
    }
    lemma_cartesian_bijection(w, dims, grid);
}

/// Bind the certificate to the operator's unique output and the actual launch grid.
pub fn check_nd_partition(w: &TilePartitionWitness, spec: &CoreOpSpec, launch: &CoreLaunch) -> (res:
    Result<(), CheckRejection>)
    ensures
        res is Ok ==> output_matches(*w, *spec),
        res is Ok ==> forall|env: spec_fn(u32) -> int|
            dims_valid(*spec, env) ==> #[trigger] spec_nd_partition_exact(
                *w,
                output_shape(*w, env),
                launch_shape(*launch, env),
            ),
{
    let k = match find_output(spec, w.out_buf_id) {
        Some(k) => k,
        None => return Err(
            reject(
                RejectVerdict::Fail,
                CheckDomain::Contract,
                w.out_buf_id,
                RejectCode::InvalidBufferSpec,
            ),
        ),
    };
    let buf = &spec.buffers[k];
    if w.axes.is_empty() || w.axes.len() > 4 || w.axes.len() != buf.dims.len() {
        return Err(
            reject(
                RejectVerdict::Fail,
                CheckDomain::Functional,
                w.out_buf_id,
                RejectCode::WitnessMismatch,
            ),
        );
    }
    let mut g = 0usize;
    while g < 3
        invariant
            g <= 3,
            forall|j: int|
                0 <= j < g ==> grid_unique(*w, j) && (grid_used(*w, j) || #[trigger] launch.grid@[j]
                    == DimExpr::Const { val: 1 }),
        decreases 3 - g,
    {
        if !check_grid_axis(w, g as u8, launch.grid[g]) {
            return Err(
                reject(
                    RejectVerdict::Fail,
                    CheckDomain::Functional,
                    g as u32,
                    RejectCode::OutputCoverageOverlap,
                ),
            );
        }
        g = g + 1;
    }
    let mut i = 0usize;
    while i < w.axes.len()
        invariant
            i <= w.axes.len() == buf.dims.len(),
            forall|j: int| 0 <= j < i ==> #[trigger] w.axes@[j].dim_expr == buf.dims@[j],
            forall|j: int| 0 <= j < i ==> axis_checked(#[trigger] w.axes@[j], *spec, *launch),
        decreases w.axes.len() - i,
    {
        if !check_output_axis(&w.axes[i], buf.dims[i], spec, launch) {
            return Err(
                reject(
                    RejectVerdict::Fail,
                    CheckDomain::Functional,
                    i as u32,
                    RejectCode::OutputCoverageIncomplete,
                ),
            );
        }
        i = i + 1;
    }
    proof {
        assert(spec.buffers@[k as int] == *buf);
        assert(output_matches(*w, *spec));
        assert forall|env: spec_fn(u32) -> int|
            dims_valid(*spec, env) implies #[trigger] spec_nd_partition_exact(
            *w,
            output_shape(*w, env),
            launch_shape(*launch, env),
        ) by {
            lemma_checked_shape(*w, *spec, *launch, env);
        }
    }
    Ok(())
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;
    use crate::numerics::CoreDy;
    use crate::types::CoreBufferSpec;
    use verikernel_spec_model::{DType, TargetArch};

    const ONE: DimExpr = DimExpr::Const { val: 1 };
    const OUT: u32 = 7;

    fn dim(dim_id: u32) -> DimExpr {
        DimExpr::Dim { dim_id }
    }

    fn cdiv(dim_id: u32, divisor: u64) -> DimExpr {
        DimExpr::CdivConst { dim_id, divisor }
    }

    fn bound(dim_id: u32, multiple_of: u64) -> CoreDimBound {
        CoreDimBound {
            dim_id,
            min: multiple_of,
            max: 8192,
            multiple_of,
        }
    }

    fn axis(dim_id: u32, cta_axis: Option<u8>, tile_size: u32) -> AxisPartitionWitness {
        AxisPartitionWitness {
            dim_expr: dim(dim_id),
            cta_axis,
            reversed_cta: false,
            tile_size,
            sub_tiles: 1,
            sub_tile_order: vec![0],
            sub_tile_inverse: vec![0],
        }
    }

    fn spec(op: CoreOpKind, dims: Vec<CoreDimBound>, shape: Vec<DimExpr>) -> CoreOpSpec {
        CoreOpSpec {
            op,
            dims,
            buffers: vec![CoreBufferSpec {
                buf_id: OUT,
                dtype: DType::F32,
                dims: shape,
                writable: true,
                value_range: None,
                tolerance: None,
            }],
            min_acc_dtype: DType::F32,
            require_finite: true,
        }
    }

    fn launch(grid: [DimExpr; 3]) -> CoreLaunch {
        CoreLaunch {
            entry_name: b"output".to_vec(),
            target_arch: TargetArch::Sm120a,
            block: [128, 1, 1],
            grid,
            static_smem_bytes: 0,
            dynamic_smem_bytes: 0,
            max_smem_limit: 0,
            maxnreg: None,
            params: vec![],
            tensor_maps: vec![],
            shared_regions: vec![],
        }
    }

    #[test]
    fn contraction_permuted_sub_tiles_and_distinct_grid_axes() {
        let op = CoreOpKind::Contract {
            lhs_buf: 0,
            rhs_buf: 1,
            out_buf: OUT,
            m_dim: 0,
            n_dim: 1,
            k_dim: 2,
            transpose_rhs: false,
            out_cast: None,
        };
        let spec = spec(
            op,
            vec![bound(0, 256), bound(1, 64), bound(2, 16)],
            vec![dim(0), dim(1)],
        );
        let launch = launch([cdiv(1, 64), cdiv(0, 128), ONE]);
        let rows = AxisPartitionWitness {
            sub_tiles: 4,
            sub_tile_order: vec![2, 0, 3, 1],
            sub_tile_inverse: vec![1, 3, 0, 2],
            ..axis(0, Some(1), 128)
        };
        let cols = AxisPartitionWitness {
            sub_tiles: 2,
            sub_tile_order: vec![1, 0],
            sub_tile_inverse: vec![1, 0],
            ..axis(1, Some(0), 64)
        };
        let mut w = TilePartitionWitness {
            out_buf_id: OUT,
            axes: vec![rows, cols],
        };
        assert_eq!(check_nd_partition(&w, &spec, &launch), Ok(()));
        w.axes[0].cta_axis = Some(0);
        assert!(matches!(
            check_nd_partition(&w, &spec, &launch),
            Err(CheckRejection {
                code: RejectCode::OutputCoverageOverlap,
                site_id: 0,
                ..
            })
        ));
        w.axes[0].cta_axis = Some(1);
        w.axes[0].sub_tile_order = vec![1, 0];
        w.axes[0].sub_tile_inverse = vec![1, 0];
        assert!(check_nd_partition(&w, &spec, &launch).is_err());
    }

    #[test]
    fn grouped_query_attention_reversed_sequence_grid() {
        let op = CoreOpKind::CausalGqaAttention {
            q_buf: 0,
            k_buf: 1,
            v_buf: 2,
            out_buf: OUT,
            batch_dim: 0,
            h_q_dim: 1,
            gqa_group: 4,
            seq_dim: 2,
            head_dim: 128,
            scale: CoreDy { m: 1, e: -3 },
            causal: true,
            out_cast: None,
        };
        let head = CoreDimBound {
            dim_id: 3,
            min: 128,
            max: 128,
            multiple_of: 1,
        };
        let mut spec = spec(
            op,
            vec![bound(0, 1), bound(1, 4), bound(2, 128), head],
            vec![dim(0), dim(1), dim(2), dim(3)],
        );
        let launch = launch([dim(1), dim(0), cdiv(2, 128)]);
        let mut seq = axis(2, Some(2), 128);
        seq.reversed_cta = true;
        let mut w = TilePartitionWitness {
            out_buf_id: OUT,
            axes: vec![
                axis(0, Some(1), 1),
                axis(1, Some(0), 1),
                seq,
                axis(3, None, 128),
            ],
        };
        assert_eq!(check_nd_partition(&w, &spec, &launch), Ok(()));
        spec.dims[3].max = 256;
        assert!(check_nd_partition(&w, &spec, &launch).is_err());
        spec.buffers[0].dims[3] = DimExpr::Const { val: 128 };
        assert!(check_nd_partition(&w, &spec, &launch).is_err());
        w.axes[3].dim_expr = DimExpr::Const { val: 128 };
        assert_eq!(check_nd_partition(&w, &spec, &launch), Ok(()));
        spec.dims[2].multiple_of = 1;
        assert!(check_nd_partition(&w, &spec, &launch).is_err());
    }

    #[test]
    fn elementwise_binds_output_dimensions_and_launch() {
        let op = CoreOpKind::ElementwiseScaleAdd {
            in_a_buf: 0,
            in_b_buf: None,
            out_buf: OUT,
            len_dim: 0,
            scale: CoreDy { m: 1, e: 0 },
            out_cast: None,
        };
        let mut spec = spec(op, vec![bound(0, 128)], vec![dim(0)]);
        let mut w = TilePartitionWitness {
            out_buf_id: OUT,
            axes: vec![axis(0, Some(0), 128)],
        };
        let mut launch = launch([cdiv(0, 128), ONE, ONE]);
        assert_eq!(check_nd_partition(&w, &spec, &launch), Ok(()));
        launch.grid[1] = DimExpr::Const { val: 2 };
        assert!(check_nd_partition(&w, &spec, &launch).is_err());
        launch.grid[1] = ONE;
        for wrong in [
            cdiv(0, 64),
            cdiv(1, 128),
            dim(0),
            DimExpr::Const { val: 64 },
        ] {
            launch.grid[0] = wrong;
            assert!(check_nd_partition(&w, &spec, &launch).is_err());
        }
        spec.dims[0].min = 8192;
        launch.grid[0] = DimExpr::Const { val: 64 };
        assert_eq!(check_nd_partition(&w, &spec, &launch), Ok(()));
        w.axes[0].cta_axis = Some(3);
        launch.grid[0] = ONE;
        assert!(check_nd_partition(&w, &spec, &launch).is_err());
        w.axes[0].cta_axis = Some(0);
        launch.grid[0] = DimExpr::Const { val: 64 };
        w.out_buf_id = 0;
        assert!(check_nd_partition(&w, &spec, &launch).is_err());
        w.out_buf_id = OUT;
        spec.buffers[0].writable = false;
        assert!(check_nd_partition(&w, &spec, &launch).is_err());
        spec.buffers[0].writable = true;
        spec.buffers[0].dims.push(dim(0));
        assert!(check_nd_partition(&w, &spec, &launch).is_err());
    }

    #[test]
    fn div_const_grid_requires_exact_tiles_for_every_allowed_length() {
        let a = axis(0, Some(0), 128);
        let grid = Some(DimExpr::DivConst {
            dim_id: 0,
            divisor: 128,
        });
        assert!(check_axis_partition(&a, bound(0, 128), grid));
        assert!(check_axis_partition(&a, bound(0, 256), grid));
        assert!(!check_axis_partition(&a, bound(0, 64), grid));
        assert!(!check_axis_partition(
            &axis(0, Some(0), 64),
            bound(0, 128),
            grid
        ));
        assert!(!check_axis_partition(
            &axis(1, Some(0), 128),
            bound(1, 128),
            grid
        ));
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

    #[test]
    fn rejects_invalid_axis_geometry_and_empty_bounds() {
        let mut a = axis(0, Some(0), 8);
        let grid = Some(cdiv(0, 8));
        assert!(!check_axis_partition(&a, bound(1, 8), grid));
        assert!(!check_axis_partition(&a, bound(0, 0), grid));
        assert!(!check_axis_partition(
            &a,
            CoreDimBound {
                min: 9,
                max: 15,
                ..bound(0, 8)
            },
            grid
        ));
        assert!(!check_axis_partition(&a, bound(0, 8), None));
        a.sub_tiles = 3;
        a.sub_tile_order = vec![0, 1, 2];
        a.sub_tile_inverse = vec![0, 1, 2];
        assert!(!check_axis_partition(&a, bound(0, 8), grid));
        a.sub_tiles = 0;
        assert!(!check_axis_partition(&a, bound(0, 8), grid));
        assert!(!check_axis_partition(
            &axis(0, Some(0), 0),
            bound(0, 8),
            Some(cdiv(0, 0))
        ));
    }
}
