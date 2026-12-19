//! Interleaving the four heads in CTA order permutes, but does not change,
//! the independent row-major output domain. Arithmetic only, not instruction fetch.
use super::*;
use crate::launch::CmpOp;
use verimath_model::opspec::expr::weighted::application::grouped;

verus! {

/// The last element index must fit u32; the byte offset is a wide product.
pub open spec fn launch(l: &CoreLaunch, time: i64, groups: int) -> bool {
    &&& grid_geometry(l)
    &&& grid_ctas(l) == 4 * time
    &&& l.block[0] == 128
    &&& 0 < time && 4 * time * 128 <= 4_294_967_296int
    &&& groups == 1 || groups == 2
}

pub open spec fn row(time: i64, groups: int, output: int) -> grouped::Row {
    grouped::Row {
        heads: 4,
        groups,
        per_group: if groups == 1 {
            4
        } else {
            2
        },
        time,
        width: 128,
        output,
    }
}

pub open spec fn query(b: int, time: i64) -> int {
    spec_wrap32(spec_and_b32(b, 3) * time + spec_shr_u32(b, 2))
}

pub open spec fn key(b: int, time: i64, groups: int, j: int) -> int {
    let shift: u32 = if groups == 1 {
        2
    } else {
        1
    };
    spec_wrap32(spec_shr_u32(spec_and_b32(b, 3), shift) * time + j)
}

pub open spec fn element(index: int, col: int) -> int {
    spec_wrap32(index * 128 + col)
}

pub open spec fn output(l: &CoreLaunch, time: i64, u: nat) -> int {
    let c = thread_coords(l, u);
    element(query(c.cta_x as int, time), c.tid_x as int)
}

pub open spec fn ordinal(r: grouped::Row) -> nat {
    ((4 * r.i() + r.head()) * 128 + r.component()) as nat
}

proof fn and_zero(a: int, bits: nat)
    ensures
        spec_and_low(a, 0, bits) == 0,
    decreases bits,
{
    if bits > 0 {
        and_zero(a / 2, (bits - 1) as nat);
    }
}

proof fn split_cta(b: int)
    requires
        0 <= b <= u32::MAX,
    ensures
        spec_and_b32(b, 3) == b % 4,
        spec_shr_u32(b, 2) == b / 4,
        spec_shr_u32(b, 1) == b / 2,
{
    reveal_with_fuel(spec_and_low, 3);
    reveal_with_fuel(spec_shr_iter, 3);
    and_zero(b / 2 / 2, 30);
    assert(spec_and_low(b, 3, 32) == b % 4);
}

proof fn legal(l: &CoreLaunch, time: i64, groups: int, x: int)
    requires
        launch(l, time, groups),
        0 <= x < 4 * time * 128,
    ensures
        row(time, groups, x).legal(),
        groups * time * 128 <= 4_294_967_296int,
{
    lemma_mul_inequality(4 * time, 4int * 8388608, time as int);
    if groups == 1 {
    } else {
        assert(groups == 2);
    }
}

/// Each physical thread selects a legal mathematical cell, with a left inverse.
pub proof fn lemma_thread_row(l: &CoreLaunch, time: i64, groups: int, u: nat)
    requires
        launch(l, time, groups),
        u < grid_threads(l),
    ensures
        ({
            let c = thread_coords(l, u);
            let b = c.cta_x as int;
            let r = row(time, groups, output(l, time, u));
            &&& r.legal()
            &&& ordinal(r) == u
            &&& r.head() == spec_and_b32(b, 3) == b % 4
            &&& r.i() == spec_shr_u32(b, 2) == b / 4
            &&& r.group() == spec_shr_u32(
                r.head(),
                if groups == 1 {
                    2
                } else {
                    1
                },
            )
            &&& r.query() == query(b, time) == r.head() * time + r.i()
            &&& r.component() == c.tid_x == u % 128
            &&& r.output == r.query() * 128 + c.tid_x
        }),
{
    lemma_thread_coords(l, u);
    let c = thread_coords(l, u);
    let b = c.cta_x as int;
    split_cta(b);
    let h = b % 4;
    let i = b / 4;
    let q = h * time + i;
    lemma_mul_inequality(0, h, time as int);
    lemma_mul_inequality(h, 3, time as int);
    assert(0 <= q < 4 * time);
    assert(query(b, time) == q);
    lemma_fundamental_div_mod_converse(q, time as int, h, i);
    let x = output(l, time, u);
    assert(x == q * 128 + c.tid_x);
    legal(l, time, groups, x);
    split_cta(h);
    if groups == 1 {
    } else {
        assert(groups == 2);
    }
}

/// An arbitrary flat output has exactly one writer in the launch.
pub proof fn lemma_output_thread(l: &CoreLaunch, time: i64, groups: int, x: int)
    requires
        launch(l, time, groups),
        0 <= x < 4 * time * 128,
    ensures
        ({
            let r = row(time, groups, x);
            &&& r.legal()
            &&& ordinal(r) < grid_threads(l)
            &&& output(l, time, ordinal(r)) == x
            &&& forall|u: nat|
                u < grid_threads(l) && #[trigger] output(l, time, u) == x ==> u == ordinal(r)
        }),
{
    legal(l, time, groups, x);
    let r = row(time, groups, x);
    grouped::lemma_domains(r, 0, 0);
    let b = 4 * r.i() + r.head();
    lemma_grid_index(l, b as nat, r.component() as nat);
    let u = ordinal(r);
    assert(thread_coords(l, u).cta_x == b);
    split_cta(b);
    assert(query(b, time) == r.query());
    assert forall|v: nat| v < grid_threads(l) && #[trigger] output(l, time, v) == x implies v
        == u by {
        lemma_thread_row(l, time, groups, v);
    }
}

/// The same key feeds the dot and the V gather, even for a masked position.
pub proof fn lemma_sources(l: &CoreLaunch, time: i64, groups: int, u: nat, j: int, d: int)
    requires
        launch(l, time, groups),
        u < grid_threads(l),
        0 <= j < time,
        0 <= d < 128,
    ensures
        ({
            let c = thread_coords(l, u);
            let b = c.cta_x as int;
            let r = row(time, groups, output(l, time, u));
            let k = key(b, time, groups, j);
            &&& r.legal()
            &&& spec_cmp(CmpOp::Gt, j, spec_shr_u32(b, 2)) <==> !(j <= r.i())
            &&& 0 <= k == r.key(j) < groups * time
            &&& 0 <= element(query(b, time), d) == r.query() * 128 + d < 4 * time * 128
            &&& 0 <= element(k, d) == r.key(j) * 128 + d < groups * time * 128
            &&& 0 <= element(k, c.tid_x as int) == r.position(j) < groups * time * 128
        }),
{
    lemma_thread_row(l, time, groups, u);
    let r = row(time, groups, output(l, time, u));
    grouped::lemma_domains(r, j, d);
    legal(l, time, groups, r.output);
    assert(key(thread_coords(l, u).cta_x as int, time, groups, j) == r.key(j));
}

pub open spec fn address(base: int, cell: int) -> int {
    spec_wrap64(base + spec_wrap64(cell * 2))
}

pub open spec fn exact(base: int, extent: int, cell: int, expected: int) -> bool {
    let a = address(base, cell);
    &&& a == base + 2 * expected
    &&& base <= a && a + 1 < base + 2 * extent <= 18_446_744_073_709_551_616int
    &&& a % 2 == base % 2
}

proof fn exact_cell(base: u64, extent: int, cell: int, expected: int)
    requires
        0 <= cell == expected < extent,
        base + 2 * extent <= 18_446_744_073_709_551_616int,
    ensures
        exact(base as int, extent, cell, expected),
{
    assert(spec_wrap64(cell * 2) == 2 * cell);
    assert(address(base as int, cell) == base + 2 * cell);
}

/// Endpoints are exclusive: a buffer may include the very last byte of memory.
pub proof fn lemma_addresses(
    l: &CoreLaunch,
    time: i64,
    groups: int,
    u: nat,
    j: int,
    d: int,
    q: u64,
    k: u64,
    v: u64,
    o: u64,
)
    requires
        launch(l, time, groups),
        u < grid_threads(l),
        0 <= j < time,
        0 <= d < 128,
        q + 2 * (4 * time * 128) <= 18_446_744_073_709_551_616int,
        k + 2 * (groups * time * 128) <= 18_446_744_073_709_551_616int,
        v + 2 * (groups * time * 128) <= 18_446_744_073_709_551_616int,
        o + 2 * (4 * time * 128) <= 18_446_744_073_709_551_616int,
    ensures
        ({
            let c = thread_coords(l, u);
            let b = c.cta_x as int;
            let r = row(time, groups, output(l, time, u));
            let a = query(b, time);
            let z = key(b, time, groups, j);
            &&& exact(q as int, 4 * time * 128, element(a, d), r.query() * 128 + d)
            &&& exact(k as int, groups * time * 128, element(z, d), r.key(j) * 128 + d)
            &&& exact(v as int, groups * time * 128, element(z, c.tid_x as int), r.position(j))
            &&& exact(o as int, 4 * time * 128, element(a, c.tid_x as int), r.output)
        }),
{
    hide(exact);
    lemma_sources(l, time, groups, u, j, d);
    let c = thread_coords(l, u);
    let b = c.cta_x as int;
    let r = row(time, groups, output(l, time, u));
    let a = query(b, time);
    let z = key(b, time, groups, j);
    exact_cell(q, 4 * time * 128, element(a, d), r.query() * 128 + d);
    exact_cell(k, groups * time * 128, element(z, d), r.key(j) * 128 + d);
    exact_cell(v, groups * time * 128, element(z, c.tid_x as int), r.position(j));
    exact_cell(o, 4 * time * 128, element(a, c.tid_x as int), r.output);
}

proof fn controls(l: &CoreLaunch) {
    let one = DimExpr::Const { val: 1 };
    let short = CoreLaunch {
        grid: [DimExpr::Const { val: 512 }, one, one],
        block: [128, 1, 1],
        ..*l
    };
    assert(launch(&short, 128, 2));
    // Head two needs the second KV group. A shift by two still lands in bounds.
    let u = 2nat * 128;
    lemma_sources(&short, 128, 2, u, 0, 0);
    lemma_sources(&short, 128, 2, u, 1, 0);
    let b = thread_coords(&short, u).cta_x as int;
    split_cta(b);
    let r = row(128, 2, output(&short, 128, u));
    assert(spec_shr_u32(2, 2) == 0) by (compute_only);
    assert(key(b, 128, 1, 0) != r.key(0));
    assert(element(key(b, 128, 2, 0), 1) != r.position(0));
    // Both keys are in tile zero. A tile-only mask loses the diagonal boundary.
    assert(!spec_cmp(CmpOp::Gt, 0, spec_shr_u32(b, 2)));
    assert(spec_cmp(CmpOp::Gt, 1, spec_shr_u32(b, 2)));
    assert(!spec_cmp(CmpOp::Gt, 1int / 64, r.i() / 64));
}

proof fn last_block(l: &CoreLaunch) {
    let one = DimExpr::Const { val: 1 };
    let long = CoreLaunch {
        grid: [DimExpr::Const { val: 1536 }, one, one],
        block: [128, 1, 1],
        ..*l
    };
    assert(launch(&long, 384, 1));
    let last = 196607nat;
    lemma_sources(&long, 384, 1, last, 383, 127);
    lemma_output_thread(&long, 384, 1, last as int);
    assert(ordinal(row(384, 1, 196607)) == 196607nat) by (compute_only);
    assert(output(&long, 384, last) == last);
    lemma_thread_coords(&long, last);
    assert(thread_coords(&long, last).cta_x == 1535);
    assert(!spec_cmp(CmpOp::Gt, 383, spec_shr_u32(1535, 2))) by (compute_only);
    let base = 18_446_744_073_709_158_400u64;
    lemma_addresses(&long, 384, 1, last, 383, 127, 0, 0, 0, base);
    assert(address(base as int, output(&long, 384, last)) + 1 == u64::MAX);
}

} // verus!
