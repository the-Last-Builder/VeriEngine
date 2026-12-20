//! Mixed-radix CTA/thread bijection connecting a 1D-CTA x 1D-thread grid
//! (`grid_x = heads * time`, `block_x = width`) to `grouped::Row`.
//! Proves bitwise indexing identities (`and.b32`, `shr.u32`), buffer bounds,
//! and strict bijectivity (write disjointness + full output coverage).
use crate::model_proofs::geometry::core::*;
use verikernel_model::geometry::*;
use verikernel_model::launch::{CoreLaunch, DimExpr};
use verikernel_model::operational::*;
use verimath_check::model_proofs::opspec::grouped::*;
use verimath_model::opspec::expr::weighted::application::grouped::*;
use vstd::arithmetic::div_mod::*;
use vstd::arithmetic::mul::*;
use vstd::arithmetic::power2::*;
use vstd::prelude::*;

verus! {

/// Power-of-two head / group layout parameters for a two-pass normalized weighted sum.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct Geometry {
    pub heads: u32,
    pub h_bits: u32,
    pub groups: u32,
    pub per_group: u32,
    pub g_shift: u32,
    pub time: u32,
    pub width: u32,
}

impl Geometry {
    pub open spec fn well_formed(self) -> bool {
        &&& self.h_bits < 31
        &&& self.g_shift <= self.h_bits
        &&& self.heads as int == pow2(self.h_bits as nat) as int
        &&& self.per_group as int == pow2(self.g_shift as nat) as int
        &&& self.groups > 0
        &&& self.heads as int == self.groups as int * self.per_group as int
        &&& self.time > 0
        &&& self.width > 0
        &&& self.heads as int * self.time as int <= 2_147_483_647
        &&& self.heads as int * self.time as int * self.width as int <= 2_147_483_647
        &&& self.heads as int * self.time as int * self.time as int <= u64::MAX
        &&& self.groups as int * self.time as int * self.width as int <= 2_147_483_647
        &&& 2 * self.heads as int * self.time as int * self.width as int <= u64::MAX
    }

    pub open spec fn matches_launch(self, l: &CoreLaunch) -> bool {
        &&& self.well_formed()
        &&& grid_geometry(l)
        &&& l.grid[0] == (DimExpr::Const { val: (self.heads as int * self.time as int) as u64 })
        &&& l.block[0] == self.width
    }

    pub open spec fn output_of_coords(self, c: ThreadCoords) -> int {
        let head = c.cta_x as int % self.heads as int;
        let i = c.cta_x as int / self.heads as int;
        let query = head * self.time as int + i;
        query * self.width as int + c.tid_x as int
    }

    pub open spec fn row_of_coords(self, c: ThreadCoords) -> Row {
        Row {
            heads: self.heads as int,
            groups: self.groups as int,
            per_group: self.per_group as i64,
            time: self.time as i64,
            width: self.width as i64,
            output: self.output_of_coords(c),
        }
    }

    pub open spec fn row_at(self, l: &CoreLaunch, t: nat) -> Row {
        self.row_of_coords(thread_coords(l, t))
    }

    pub open spec fn thread_of_output(self, out_idx: int) -> nat {
        let query = out_idx / self.width as int;
        let tid = out_idx % self.width as int;
        let head = query / self.time as int;
        let i = query % self.time as int;
        let cta = i * self.heads as int + head;
        (cta * self.width as int + tid) as nat
    }

    pub fn check(heads: u32, groups: u32, time: u32, width: u32, l: &CoreLaunch) -> (out: Option<
        Self,
    >)
        ensures
            out is Some && grid_geometry(l) ==> out->Some_0.matches_launch(l) && out->Some_0.heads
                == heads && out->Some_0.groups == groups && out->Some_0.time == time
                && out->Some_0.width == width,
    {
        if heads == 0 || groups == 0 || time == 0 || width == 0 || heads % groups != 0 {
            return None;
        }
        let per_group = heads / groups;
        let h_bits = exact_log2_u32(heads)?;
        let g_shift = exact_log2_u32(per_group)?;
        if h_bits >= 31 || g_shift > h_bits {
            return None;
        }
        let ctas = (heads as u64).checked_mul(time as u64)?;
        if ctas > 2_147_483_647 {
            return None;
        }
        let q_len = ctas.checked_mul(width as u64)?;
        if q_len > 2_147_483_647 {
            return None;
        }
        let _pairs = ctas.checked_mul(time as u64)?;
        let kv_ctas = (groups as u64).checked_mul(time as u64)?;
        let kv_len = kv_ctas.checked_mul(width as u64)?;
        if kv_len > 2_147_483_647 {
            return None;
        }
        let _bytes = q_len.checked_mul(2)?;
        let DimExpr::Const { val: grid0 } = l.grid[0] else {
            return None;
        };
        if grid0 != ctas || l.block[0] != width {
            return None;
        }
        let g = Geometry { heads, h_bits, groups, per_group, g_shift, time, width };
        proof {
            lemma_pow2_pos(h_bits as nat);
            lemma_pow2_pos(g_shift as nat);
            lemma_fundamental_div_mod(heads as int, groups as int);
            lemma_mul_is_commutative(groups as int, per_group as int);
            assert(ctas as int == heads as int * time as int);
            assert(q_len as int == heads as int * time as int * width as int) by (nonlinear_arith)
                requires
                    ctas as int == heads as int * time as int,
                    q_len as int == ctas as int * width as int,
            ;
            assert(_pairs as int == heads as int * time as int * time as int) by (nonlinear_arith)
                requires
                    ctas as int == heads as int * time as int,
                    _pairs as int == ctas as int * time as int,
            ;
            assert(kv_len as int == groups as int * time as int * width as int) by (nonlinear_arith)
                requires
                    kv_ctas as int == groups as int * time as int,
                    kv_len as int == kv_ctas as int * width as int,
            ;
            assert(2 * (heads as int) * (time as int) * (width as int) == _bytes as int)
                by (nonlinear_arith)
                requires
                    q_len as int == heads as int * time as int * width as int,
                    _bytes as int == q_len as int * 2,
            ;
            assert(g.well_formed());
        }
        Some(g)
    }
}

fn exact_log2_u32(x: u32) -> (out: Option<u32>)
    ensures
        out is Some ==> out->Some_0 < 31 && x as int == pow2(out->Some_0 as nat) as int,
{
    if x == 0 {
        return None;
    }
    let mut k: u32 = 0;
    let mut p: u32 = 1;
    proof {
        lemma2_to64();
        lemma_pow2(0);
    }
    while k < 31
        invariant
            k <= 31,
            p as int == pow2(k as nat) as int,
        decreases 31 - k,
    {
        if p == x {
            return Some(k);
        }
        if k == 30 {
            return None;
        }
        proof {
            lemma_pow2_unfold((k + 1) as nat);
            assert(pow2(30) == 1_073_741_824) by {
                reveal(vstd::arithmetic::power::pow);
                assert(pow2(30) == 1_073_741_824) by (compute);
            }
            lemma_pow2_strictly_increases(k as nat, 30);
        }
        p = p * 2;
        k = k + 1;
    }
    None
}

proof fn lemma_shr_iter_div(a: int, k: nat)
    requires
        0 <= a,
    ensures
        spec_shr_iter(a, k) == a / (pow2(k) as int),
    decreases k,
{
    if k == 0 {
        lemma2_to64();
        lemma_pow2(0);
        lemma_fundamental_div_mod_converse(a, 1, a, 0);
    } else {
        lemma_pow2_pos((k - 1) as nat);
        lemma_pow2_unfold(k);
        lemma_shr_iter_div(a / 2, (k - 1) as nat);
        lemma_div_denominator(a, 2, pow2((k - 1) as nat) as int);
        lemma_mul_is_commutative(2, pow2((k - 1) as nat) as int);
    }
}

/// Unsigned right shift by `k < 31` equals integer division by `2^k`.
pub proof fn lemma_shr_u32_pow2(a: int, k: u32)
    requires
        0 <= a < 4294967296,
        k < 31,
    ensures
        spec_shr_u32(a, k) == a / (pow2(k as nat) as int),
{
    lemma_shr_iter_div(a, k as nat);
    lemma_pow2_pos(k as nat);
    lemma_div_is_ordered(0, a, pow2(k as nat) as int);
    lemma_div_is_ordered(a, 4294967295, pow2(k as nat) as int);
    lemma_fundamental_div_mod_converse(4294967295, 1, 4294967295, 0);
    if pow2(k as nat) as int > 1 {
        lemma_div_is_ordered_by_denominator(4294967295, 1, pow2(k as nat) as int);
    }
    lemma_small_mod((a / (pow2(k as nat) as int)) as nat, 4294967296);
}

proof fn lemma_and_low_zero(a: int, bits: nat)
    ensures
        spec_and_low(a, 0, bits) == 0,
    decreases bits,
{
    if bits > 0 {
        lemma_and_low_zero(a / 2, (bits - 1) as nat);
    }
}

proof fn lemma_and_low_mask(a: int, k: nat, bits: nat)
    requires
        0 <= a,
        k <= bits,
    ensures
        spec_and_low(a, pow2(k) as int - 1, bits) == a % (pow2(k) as int),
    decreases k,
{
    if k == 0 {
        lemma2_to64();
        lemma_pow2(0);
        lemma_and_low_zero(a, bits);
        lemma_fundamental_div_mod_converse(a, 1, a, 0);
    } else {
        lemma_pow2_pos((k - 1) as nat);
        lemma_pow2_unfold(k);
        let m = pow2((k - 1) as nat) as int;
        let mask = 2 * m - 1;
        assert(mask % 2 == 1);
        assert(mask / 2 == m - 1) by {
            lemma_fundamental_div_mod_converse(mask, 2, m - 1, 1);
        }
        lemma_and_low_mask(a / 2, (k - 1) as nat, (bits - 1) as nat);
        lemma_fundamental_div_mod(a, 2);
        lemma_mod_bound(a, 2);
        lemma_fundamental_div_mod(a / 2, m);
        lemma_mod_bound(a / 2, m);
        let q = (a / 2) / m;
        let r = (a / 2) % m;
        let b = a % 2;
        assert(a == (2 * m) * q + (2 * r + b)) by (nonlinear_arith)
            requires
                a == 2 * (a / 2) + b,
                a / 2 == m * q + r,
        ;
        assert(0 <= 2 * r + b < 2 * m);
        lemma_fundamental_div_mod_converse(a, 2 * m, q, 2 * r + b);
        assert(a % (2 * m) == 2 * r + b);
        assert(spec_and_low(a, mask, bits) == b + 2 * r);
    }
}

/// Bitwise AND with `2^k - 1` equals remainder modulo `2^k`.
pub proof fn lemma_and_b32_pow2_mask(a: int, k: u32)
    requires
        0 <= a < 4294967296,
        k < 31,
    ensures
        spec_and_b32(a, (pow2(k as nat) - 1) as u32) == a % (pow2(k as nat) as int),
{
    lemma_pow2_pos(k as nat);
    lemma_pow2_strictly_increases(k as nat, 31);
    assert(pow2(31) == 2_147_483_648) by {
        reveal(vstd::arithmetic::power::pow);
        assert(pow2(31) == 2_147_483_648) by (compute);
    }
    lemma_and_low_mask(a, k as nat, 32);
    lemma_mod_bound(a, pow2(k as nat) as int);
    lemma_small_mod((a % (pow2(k as nat) as int)) as nat, 4294967296);
}

/// Prove that every thread maps to a legal `Row` whose axes match the kernel's
/// `and.b32` / `shr.u32` / `mad.lo.u32` computations.
pub proof fn lemma_thread_row(g: Geometry, l: &CoreLaunch, t: nat)
    requires
        g.matches_launch(l),
        t < grid_threads(l),
    ensures
        ({
            let c = thread_coords(l, t);
            let r = g.row_at(l, t);
            let head = c.cta_x as int % g.heads as int;
            let i = c.cta_x as int / g.heads as int;
            let group = head / g.per_group as int;
            let query = head * g.time as int + i;
            &&& grid_threads(l) == g.heads as int * g.time as int * g.width as int
            &&& r.legal()
            &&& spec_and_b32(c.cta_x as int, (g.heads - 1) as u32) == head
            &&& spec_shr_u32(c.cta_x as int, g.h_bits) == i
            &&& spec_shr_u32(head, g.g_shift) == group
            &&& r.head() == head
            &&& r.i() == i
            &&& r.group() == group
            &&& r.query() == query
            &&& r.component() == c.tid_x as int
            &&& r.output == query * g.width as int + c.tid_x as int
            &&& 0 <= query < g.heads as int * g.time as int
            &&& 0 <= r.output < g.heads as int * g.time as int * g.width as int
        }),
{
    lemma_grid_threads(l);
    lemma_thread_coords(l, t);
    let c = thread_coords(l, t);
    let heads = g.heads as int;
    let time = g.time as int;
    let width = g.width as int;
    let pg = g.per_group as int;
    lemma_pow2_pos(g.h_bits as nat);
    lemma_pow2_pos(g.g_shift as nat);
    assert(0 <= c.cta_x < heads * time);
    assert(0 <= c.tid_x < width);
    lemma_and_b32_pow2_mask(c.cta_x as int, g.h_bits);
    lemma_shr_u32_pow2(c.cta_x as int, g.h_bits);
    let head = c.cta_x as int % heads;
    let i = c.cta_x as int / heads;
    lemma_mod_bound(c.cta_x as int, heads);
    lemma_fundamental_div_mod(c.cta_x as int, heads);
    assert(0 <= i < time) by {
        lemma_div_is_ordered(0, c.cta_x as int, heads);
        if i >= time {
            lemma_mul_inequality(time, i, heads);
            lemma_mul_is_commutative(time, heads);
            lemma_mul_is_commutative(i, heads);
        }
    }
    lemma_shr_u32_pow2(head, g.g_shift);
    let query = head * time + i;
    assert(0 <= query < heads * time) by {
        lemma_mul_inequality(0, head, time);
        lemma_mul_inequality(head + 1, heads, time);
        lemma_mul_is_distributive_add_other_way(time, head, 1);
    }
    let out = query * width + c.tid_x as int;
    assert(0 <= out < heads * time * width) by {
        lemma_mul_inequality(0, query, width);
        lemma_mul_inequality(query + 1, heads * time, width);
        lemma_mul_is_distributive_add_other_way(width, query, 1);
    }
    let r = g.row_at(l, t);
    assert(r.legal());
    lemma_domains(r, 0, 0);
    lemma_fundamental_div_mod_converse(out, width, query, c.tid_x as int);
    lemma_fundamental_div_mod_converse(query, time, head, i);
}

/// Distinct threads map to distinct output cells (write disjointness across the grid).
pub proof fn lemma_output_injective(g: Geometry, l: &CoreLaunch, t1: nat, t2: nat)
    requires
        g.matches_launch(l),
        t1 < grid_threads(l),
        t2 < grid_threads(l),
        g.row_at(l, t1).output == g.row_at(l, t2).output,
    ensures
        t1 == t2,
{
    lemma_thread_row(g, l, t1);
    lemma_thread_row(g, l, t2);
    lemma_thread_coords(l, t1);
    lemma_thread_coords(l, t2);
    let c1 = thread_coords(l, t1);
    let c2 = thread_coords(l, t2);
    let r1 = g.row_at(l, t1);
    let r2 = g.row_at(l, t2);
    assert(r1 == r2);
    assert(c1.tid_x == c2.tid_x);
    assert(c1.cta_x as int % g.heads as int == c2.cta_x as int % g.heads as int);
    assert(c1.cta_x as int / g.heads as int == c2.cta_x as int / g.heads as int);
    lemma_fundamental_div_mod(c1.cta_x as int, g.heads as int);
    lemma_fundamental_div_mod(c2.cta_x as int, g.heads as int);
    assert(c1.cta_x == c2.cta_x);
}

/// Every declared output index is covered by a unique grid thread.
pub proof fn lemma_output_surjective(g: Geometry, l: &CoreLaunch, out_idx: int)
    requires
        g.matches_launch(l),
        0 <= out_idx < g.heads as int * g.time as int * g.width as int,
    ensures
        ({
            let t = g.thread_of_output(out_idx);
            &&& t < grid_threads(l)
            &&& g.row_at(l, t).output == out_idx
        }),
{
    lemma_grid_threads(l);
    let heads = g.heads as int;
    let time = g.time as int;
    let width = g.width as int;
    let query = out_idx / width;
    let tid = out_idx % width;
    lemma_fundamental_div_mod(out_idx, width);
    lemma_mul_is_commutative(width, query);
    lemma_mod_bound(out_idx, width);
    assert(0 <= query < heads * time) by {
        lemma_div_is_ordered(0, out_idx, width);
        if query >= heads * time {
            lemma_mul_inequality(heads * time, query, width);
            lemma_mul_is_commutative(heads * time, width);
            lemma_mul_is_commutative(query, width);
        }
    }
    let head = query / time;
    let i = query % time;
    lemma_fundamental_div_mod(query, time);
    lemma_mul_is_commutative(time, head);
    lemma_mod_bound(query, time);
    assert(0 <= head < heads) by {
        lemma_div_is_ordered(0, query, time);
        if head >= heads {
            lemma_mul_inequality(heads, head, time);
            lemma_mul_is_commutative(heads, time);
            lemma_mul_is_commutative(head, time);
        }
    }
    let cta = i * heads + head;
    assert(0 <= cta < heads * time) by {
        lemma_mul_inequality(0, i, heads);
        lemma_mul_inequality(i + 1, time, heads);
        lemma_mul_is_distributive_add_other_way(heads, i, 1);
        lemma_mul_is_commutative(time, heads);
    }
    let t = (cta * width + tid) as nat;
    assert(t < grid_threads(l)) by {
        lemma_mul_inequality(0, cta, width);
        lemma_mul_inequality(cta + 1, heads * time, width);
        lemma_mul_is_distributive_add_other_way(width, cta, 1);
    }
    lemma_thread_coords(l, t);
    lemma_fundamental_div_mod_converse(cta * width + tid, width, cta, tid);
    lemma_fundamental_div_mod_converse(cta, heads, i, head);
    lemma_thread_row(g, l, t);
    assert(g.row_at(l, t).output == out_idx);
}

} // verus!
