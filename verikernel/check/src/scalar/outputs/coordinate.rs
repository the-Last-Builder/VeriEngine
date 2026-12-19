//! Check a family of stores against every output definition. The common
//! image is store-major in the proof only; execution never walks the grid.
use super::*;
use crate::scalar::assembly;
use crate::scalar::guidance::Guide;
use image::coordinate::{self as grid, Store, SymStore};
use vstd::arithmetic::div_mod::*;
use vstd::arithmetic::mul::*;

verus! {

pub closed spec fn cells(stores: Seq<Store>, n: u64) -> Seq<Cell> {
    Seq::new(
        stores.len() * n as nat,
        |i: int| grid::writes(stores, (i % n as int) as u32)[i / n as int],
    )
}

pub closed spec fn floats(stores: Seq<Store>, n: u64) -> Seq<Float> {
    Seq::new(
        stores.len() * n as nat,
        |i: int| grid::values(stores, (i % n as int) as u32)[i / n as int],
    )
}

/// Instantiate at the step count proved by the physical replay.
pub open spec fn assembled(s: &OpSpec, stores: Seq<Store>, n: u64, steps: nat) -> bool {
    let w = cells(stores, n);
    let f = floats(stores, n);
    &&& assembly::image_pairs(grid::runs(stores, n, steps), w, f)
    &&& w.no_duplicates()
    &&& covered(s, w)
    &&& verified(s, w, f)
}

proof fn lemma_position(stores: Seq<Store>, n: u64, j: int, t: int)
    requires
        0 <= j < stores.len(),
        0 <= t < n <= 4294967296,
    ensures
        ({
            let i = j * n as int + t;
            &&& 0 <= i < cells(stores, n).len() == floats(stores, n).len()
            &&& cells(stores, n)[i] == Cell { buffer: stores[j].target, index: t as u32 }
            &&& floats(stores, n)[i] == grid::sample(
                Cell { buffer: stores[j].source, index: t as u32 },
            )
        }),
{
    let d = n as int;
    let i = j * d + t;
    lemma_mul_inequality(0, j, d);
    lemma_mul_inequality(j + 1, stores.len() as int, d);
    lemma_mul_is_distributive_add_other_way(d, j, 1);
    lemma_mul_is_commutative(d, j);
    lemma_fundamental_div_mod_converse(i, d, j, t);
    assert(cells(stores, n)[i] == grid::writes(stores, t as u32)[j]);
    assert(floats(stores, n)[i] == grid::values(stores, t as u32)[j]);
}

proof fn lemma_split(stores: Seq<Store>, n: u64, i: int)
    requires
        1 <= n <= 4294967296,
        0 <= i < cells(stores, n).len(),
    ensures
        ({
            let j = i / n as int;
            let t = i % n as int;
            &&& 0 <= j < stores.len()
            &&& 0 <= t < n
            &&& i == j * n as int + t
            &&& cells(stores, n)[i] == Cell { buffer: stores[j].target, index: t as u32 }
            &&& floats(stores, n)[i] == grid::sample(
                Cell { buffer: stores[j].source, index: t as u32 },
            )
        }),
{
    let d = n as int;
    let j = i / d;
    lemma_fundamental_div_mod(i, d);
    lemma_mod_bound(i, d);
    lemma_mul_is_commutative(d, j);
    if j >= stores.len() {
        lemma_mul_inequality(stores.len() as int, j, d);
    }
    lemma_position(stores, n, j, i % d);
}

spec fn distinct(stores: Seq<Store>, end: int) -> bool {
    forall|j: int, k: int|
        0 <= j < k < end ==> (#[trigger] stores[j]).target != (#[trigger] stores[k]).target
}

proof fn lemma_unique(stores: Seq<Store>, n: u64)
    requires
        1 <= n <= 4294967296,
        distinct(stores, stores.len() as int),
    ensures
        cells(stores, n).no_duplicates(),
{
    let w = cells(stores, n);
    assert forall|i: int, k: int|
        0 <= i < w.len() && 0 <= k < w.len() && i != k implies #[trigger] w[i]
        != #[trigger] w[k] by {
        lemma_split(stores, n, i);
        lemma_split(stores, n, k);
        if w[i] == w[k] {
            assert(i % n as int == k % n as int);
            assert(i / n as int == k / n as int);
        }
    }
}

proof fn lemma_pairs(stores: Seq<Store>, n: u64, steps: nat)
    requires
        1 <= n <= 4294967296,
    ensures
        assembly::image_pairs(grid::runs(stores, n, steps), cells(stores, n), floats(stores, n)),
{
    let rs = grid::runs(stores, n, steps);
    let w = cells(stores, n);
    let f = floats(stores, n);
    assert forall|t: int, u: int, c: Cell|
        0 <= t < u < rs.len() && (#[trigger] rs[t].writes.contains(c)) implies !(
    #[trigger] rs[u].writes.contains(c)) by {
        let j = choose|j: int| 0 <= j < rs[t].writes.len() && #[trigger] rs[t].writes[j] == c;
        assert(rs[t].writes[j].index == t);
        if rs[u].writes.contains(c) {
            let k = choose|k: int| 0 <= k < rs[u].writes.len() && #[trigger] rs[u].writes[k] == c;
            assert(rs[u].writes[k].index == u);
        }
    }
    assert forall|i: int| 0 <= i < w.len() implies assembly::image_supplied(
        rs,
        #[trigger] w[i],
        f[i],
    ) by {
        lemma_split(stores, n, i);
        let t = i % n as int;
        let j = i / n as int;
        assert(rs[t] == grid::thread(stores, t as u32, steps));
        assert(rs[t].writes[j] == w[i] && rs[t].values[j] == f[i]);
    }
    assert forall|c: Cell| #[trigger]
        w.contains(c) <==> exists|t: int|
            0 <= t < rs.len() && #[trigger] rs[t].writes.contains(c) by {
        if w.contains(c) {
            let i = choose|i: int| 0 <= i < w.len() && #[trigger] w[i] == c;
            lemma_split(stores, n, i);
            let t = i % n as int;
            assert(rs[t].writes[i / n as int] == c);
            assert(rs[t].writes.contains(c));
        } else {
            assert forall|t: int| 0 <= t < rs.len() implies !(#[trigger] rs[t].writes.contains(
                c,
            )) by {
                if rs[t].writes.contains(c) {
                    let j = choose|j: int|
                        0 <= j < rs[t].writes.len() && #[trigger] rs[t].writes[j] == c;
                    lemma_position(stores, n, j, t);
                    assert(w[j * n as int + t] == c);
                }
            }
        }
    }
}

spec fn matched(s: &OpSpec, stores: Seq<Store>, n: u64, i: int) -> bool {
    let o = s.math.outputs@[i];
    exists|j: int|
        0 <= j < stores.len() && (#[trigger] stores[j]).target == o.target
            && compare::coordinate::verified(s, o.target, o.body, stores[j].source, n)
}

proof fn lemma_output(s: &OpSpec, stores: Seq<Store>, n: u64, i: int, c: Cell)
    requires
        0 <= i < s.math.outputs@.len(),
        matched(s, stores, n, i),
        c.buffer == s.math.outputs@[i].target,
        c.index < vector_len(s, c.buffer as int),
    ensures
        cells(stores, n).contains(c),
        checked(s, Some((cells(stores, n), floats(stores, n))), c, s.math.outputs@[i].body),
{
    let o = s.math.outputs@[i];
    let j = choose|j: int|
        0 <= j < stores.len() && (#[trigger] stores[j]).target == o.target
            && compare::coordinate::verified(s, o.target, o.body, stores[j].source, n);
    let source = Cell { buffer: stores[j].source, index: c.index };
    let x = grid::sample(source);
    let w = cells(stores, n);
    let f = floats(stores, n);
    let k = j * n as int + c.index as int;
    lemma_position(stores, n, j, c.index as int);
    assert(w[k] == c && f[k] == x);
    assert(w.contains(c));
    assert(image::value(s.domain.buffers@, w, f, c, x));
    grid::lemma_sample(source);
    compare::coordinate::lemma_proved(s, o.target, o.body, source.buffer, n, c.index, x);
    assert(compared(s, w, f, c, o.body));
}

proof fn lemma_complete(s: &OpSpec, slots: Seq<Option<usize>>, stores: Seq<Store>, n: u64)
    requires
        indexed(s, slots),
        numerics_well_formed(s),
        static_vectors(s),
        forall|i: int| 0 <= i < s.math.outputs@.len() ==> #[trigger] matched(s, stores, n, i),
    ensures
        spec_valid(s),
        verified(s, cells(stores, n), floats(stores, n)),
        covered(s, cells(stores, n)),
{
    hide(spec_valid);
    hide(checked);
    let w = cells(stores, n);
    let data = Some((w, floats(stores, n)));
    assert forall|i: int| 0 <= i < s.math.outputs@.len() implies {
        let o = #[trigger] s.math.outputs@[i];
        &&& o.target < s.domain.buffers@.len()
        &&& forall|c: Cell|
            c.buffer == o.target && c.index < vector_len(s, o.target as int) ==> #[trigger] checked(
                s,
                data,
                c,
                o.body,
            )
    } by {
        let o = s.math.outputs@[i];
        assert forall|c: Cell|
            c.buffer == o.target && c.index < vector_len(
                s,
                o.target as int,
            ) implies #[trigger] checked(s, data, c, o.body) by {
            lemma_output(s, stores, n, i, c);
        }
    }
    lemma_valid(s, slots, data);
    assert forall|c: Cell| required(s, c) implies #[trigger] w.contains(c) by {
        let b = c.buffer as int;
        assert(out_or_inout_at(s, b));
        assert(slots[b] is Some);
        let i = slots[b]->Some_0;
        assert(s.math.outputs@[i as int].target == b);
        lemma_output(s, stores, n, i as int, c);
    }
}

fn find(stores: &Vec<Store>, end: usize, target: u32) -> (idx: Option<usize>)
    requires
        end <= stores.len(),
    ensures
        match idx {
            Some(j) => j < end && stores@[j as int].target == target,
            None => forall|j: int| 0 <= j < end ==> (#[trigger] stores@[j]).target != target,
        },
{
    let mut j = 0;
    while j < end
        invariant
            j <= end <= stores.len(),
            forall|k: int| 0 <= k < j ==> (#[trigger] stores@[k]).target != target,
        decreases end - j,
    {
        if stores[j].target == target {
            return Some(j);
        }
        j += 1;
    }
    None
}

// Validate the physical direction independently of declaration order.
fn check_stores(s: &OpSpec, slots: &Vec<Option<usize>>, stores: &Vec<Store>) -> (ok: bool)
    ensures
        ok ==> distinct(stores@, stores.len() as int),
{
    let mut j = 0;
    while j < stores.len()
        invariant
            j <= stores.len(),
            distinct(stores@, j as int),
        decreases stores.len() - j,
    {
        let store = stores[j];
        let b = store.target as usize;
        let a = store.source as usize;
        if b >= slots.len() || b >= s.effects.access.len() || b
            >= s.effects.null_slot_protected.len() || !matches!(s.effects.access[b], Access::Out)
            || s.effects.null_slot_protected[b] || a >= s.effects.access.len()
            || !matches!(s.effects.access[a], Access::In) || find(
            stores,
            j,
            store.target,
        ).is_some() {
            return false;
        }
        let Some(i) = slots[b] else { return false };
        if i >= s.math.outputs.len() || s.math.outputs[i].target != store.target {
            return false;
        }
        j += 1;
    }
    true
}

/// A false result is inconclusive. Neither the graph nor any physical
/// write is presumed valid, and no counterexample follows from a mismatch.
pub fn check(s: &OpSpec, slots: &Vec<Option<usize>>, stores: &Vec<Store>, n: u64) -> (ok: bool)
    ensures
        ok && indexed(s, slots@) && numerics_well_formed(s) && static_vectors(s) ==> {
            &&& spec_valid(s)
            &&& forall|steps: nat| #[trigger] assembled(s, stores@, n, steps)
        },
{
    if n == 0 || n > 4294967296u64 || stores.is_empty() || stores.len() != s.math.outputs.len()
        || slots.len() != s.domain.buffers.len() || !check_stores(s, slots, stores) {
        return false;
    }
    let mut i = 0;
    while i < s.math.outputs.len()
        invariant
            i <= s.math.outputs.len(),
            1 <= n <= 4294967296,
            distinct(stores@, stores.len() as int),
            indexed(s, slots@) && numerics_well_formed(s) && static_vectors(s) ==> forall|k: int|
                0 <= k < i ==> #[trigger] matched(s, stores@, n, k),
        decreases s.math.outputs.len() - i,
    {
        let o = &s.math.outputs[i];
        let b = o.target as usize;
        if b >= slots.len() || !matches!(slots[b], Some(k) if k == i) {
            return false;
        }
        let Some(j) = find(stores, stores.len(), o.target) else { return false };
        if !compare::coordinate::check(s, o.target, o.body, stores[j].source, n) {
            return false;
        }
        proof {
            if indexed(s, slots@) && numerics_well_formed(s) && static_vectors(s) {
                assert(matched(s, stores@, n, i as int));
            }
        }
        i += 1;
    }
    proof {
        if indexed(s, slots@) && numerics_well_formed(s) && static_vectors(s) {
            lemma_complete(s, slots@, stores@, n);
            lemma_unique(stores@, n);
            assert forall|steps: nat| #[trigger] assembled(s, stores@, n, steps) by {
                lemma_pairs(stores@, n, steps);
            }
        }
    }
    true
}

pub closed spec fn sym_cells(stores: Seq<SymStore>, n: u64) -> Seq<Cell> {
    Seq::new(
        stores.len() * n as nat,
        |i: int| grid::sym_writes(stores, (i % n as int) as u32)[i / n as int],
    )
}

pub closed spec fn sym_floats(stores: Seq<SymStore>, n: u64) -> Seq<Float> {
    Seq::new(
        stores.len() * n as nat,
        |i: int| grid::sym_values(stores, (i % n as int) as u32)[i / n as int],
    )
}

/// Instantiate symbolic outputs at the step count proved by the physical replay.
pub open spec fn assembled_sym(s: &OpSpec, stores: Seq<SymStore>, n: u64, steps: nat) -> bool {
    let w = sym_cells(stores, n);
    let f = sym_floats(stores, n);
    &&& assembly::image_pairs(grid::sym_runs(stores, n, steps), w, f)
    &&& w.no_duplicates()
    &&& covered(s, w)
    &&& verified(s, w, f)
}

proof fn lemma_sym_position(stores: Seq<SymStore>, n: u64, j: int, t: int)
    requires
        0 <= j < stores.len(),
        0 <= t < n <= 4294967296,
    ensures
        ({
            let i = j * n as int + t;
            &&& 0 <= i < sym_cells(stores, n).len() == sym_floats(stores, n).len()
            &&& sym_cells(stores, n)[i] == Cell { buffer: stores[j].target, index: t as u32 }
            &&& sym_floats(stores, n)[i] == stores[j].value.at(t as u32)
        }),
{
    let d = n as int;
    let i = j * d + t;
    lemma_mul_inequality(0, j, d);
    lemma_mul_inequality(j + 1, stores.len() as int, d);
    lemma_mul_is_distributive_add_other_way(d, j, 1);
    lemma_mul_is_commutative(d, j);
    lemma_fundamental_div_mod_converse(i, d, j, t);
    assert(sym_cells(stores, n)[i] == grid::sym_writes(stores, t as u32)[j]);
    assert(sym_floats(stores, n)[i] == grid::sym_values(stores, t as u32)[j]);
}

proof fn lemma_sym_split(stores: Seq<SymStore>, n: u64, i: int)
    requires
        1 <= n <= 4294967296,
        0 <= i < sym_cells(stores, n).len(),
    ensures
        ({
            let j = i / n as int;
            let t = i % n as int;
            &&& 0 <= j < stores.len()
            &&& 0 <= t < n
            &&& i == j * n as int + t
            &&& sym_cells(stores, n)[i] == Cell { buffer: stores[j].target, index: t as u32 }
            &&& sym_floats(stores, n)[i] == stores[j].value.at(t as u32)
        }),
{
    let d = n as int;
    let j = i / d;
    lemma_fundamental_div_mod(i, d);
    lemma_mod_bound(i, d);
    lemma_mul_is_commutative(d, j);
    if j >= stores.len() {
        lemma_mul_inequality(stores.len() as int, j, d);
    }
    lemma_sym_position(stores, n, j, i % d);
}

spec fn sym_distinct(stores: Seq<SymStore>, end: int) -> bool {
    forall|j: int, k: int|
        0 <= j < k < end ==> (#[trigger] stores[j]).target != (#[trigger] stores[k]).target
}

proof fn lemma_sym_unique(stores: Seq<SymStore>, n: u64)
    requires
        1 <= n <= 4294967296,
        sym_distinct(stores, stores.len() as int),
    ensures
        sym_cells(stores, n).no_duplicates(),
{
    let w = sym_cells(stores, n);
    assert forall|i: int, k: int|
        0 <= i < w.len() && 0 <= k < w.len() && i != k implies #[trigger] w[i]
        != #[trigger] w[k] by {
        lemma_sym_split(stores, n, i);
        lemma_sym_split(stores, n, k);
        if w[i] == w[k] {
            assert(i % n as int == k % n as int);
            assert(i / n as int == k / n as int);
        }
    }
}

proof fn lemma_sym_pairs(stores: Seq<SymStore>, n: u64, steps: nat)
    requires
        1 <= n <= 4294967296,
    ensures
        assembly::image_pairs(
            grid::sym_runs(stores, n, steps),
            sym_cells(stores, n),
            sym_floats(stores, n),
        ),
{
    let rs = grid::sym_runs(stores, n, steps);
    let w = sym_cells(stores, n);
    let f = sym_floats(stores, n);
    assert forall|t: int, u: int, c: Cell|
        0 <= t < u < rs.len() && (#[trigger] rs[t].writes.contains(c)) implies !(
    #[trigger] rs[u].writes.contains(c)) by {
        let j = choose|j: int| 0 <= j < rs[t].writes.len() && #[trigger] rs[t].writes[j] == c;
        assert(rs[t].writes[j].index == t);
        if rs[u].writes.contains(c) {
            let k = choose|k: int| 0 <= k < rs[u].writes.len() && #[trigger] rs[u].writes[k] == c;
            assert(rs[u].writes[k].index == u);
        }
    }
    assert forall|i: int| 0 <= i < w.len() implies assembly::image_supplied(
        rs,
        #[trigger] w[i],
        f[i],
    ) by {
        lemma_sym_split(stores, n, i);
        let t = i % n as int;
        let j = i / n as int;
        assert(rs[t] == grid::sym_thread(stores, t as u32, steps));
        assert(rs[t].writes[j] == w[i] && rs[t].values[j] == f[i]);
    }
    assert forall|c: Cell| #[trigger]
        w.contains(c) <==> exists|t: int|
            0 <= t < rs.len() && #[trigger] rs[t].writes.contains(c) by {
        if w.contains(c) {
            let i = choose|i: int| 0 <= i < w.len() && #[trigger] w[i] == c;
            lemma_sym_split(stores, n, i);
            let t = i % n as int;
            assert(rs[t].writes[i / n as int] == c);
            assert(rs[t].writes.contains(c));
        } else {
            assert forall|t: int| 0 <= t < rs.len() implies !(#[trigger] rs[t].writes.contains(
                c,
            )) by {
                if rs[t].writes.contains(c) {
                    let j = choose|j: int|
                        0 <= j < rs[t].writes.len() && #[trigger] rs[t].writes[j] == c;
                    lemma_sym_position(stores, n, j, t);
                    assert(w[j * n as int + t] == c);
                }
            }
        }
    }
}

spec fn sym_matched(s: &OpSpec, stores: Seq<SymStore>, n: u64, i: int) -> bool {
    let o = s.math.outputs@[i];
    exists|j: int|
        0 <= j < stores.len() && (#[trigger] stores[j]).target == o.target
            && compare::coordinate::verified_sym(s, o.target, o.body, stores[j].value, n)
}

proof fn lemma_sym_output(s: &OpSpec, stores: Seq<SymStore>, n: u64, i: int, c: Cell)
    requires
        0 <= i < s.math.outputs@.len(),
        sym_matched(s, stores, n, i),
        c.buffer == s.math.outputs@[i].target,
        c.index < vector_len(s, c.buffer as int),
    ensures
        sym_cells(stores, n).contains(c),
        checked(s, Some((sym_cells(stores, n), sym_floats(stores, n))), c, s.math.outputs@[i].body),
{
    let o = s.math.outputs@[i];
    let j = choose|j: int|
        0 <= j < stores.len() && (#[trigger] stores[j]).target == o.target
            && compare::coordinate::verified_sym(s, o.target, o.body, stores[j].value, n);
    let x = stores[j].value.at(c.index);
    let w = sym_cells(stores, n);
    let f = sym_floats(stores, n);
    let k = j * n as int + c.index as int;
    lemma_sym_position(stores, n, j, c.index as int);
    assert(w[k] == c && f[k] == x);
    assert(w.contains(c));
    assert(image::value(s.domain.buffers@, w, f, c, x));
    compare::coordinate::lemma_proved_sym(s, o.target, o.body, stores[j].value, n, c.index);
    assert(compared(s, w, f, c, o.body));
}

proof fn lemma_sym_complete(s: &OpSpec, slots: Seq<Option<usize>>, stores: Seq<SymStore>, n: u64)
    requires
        indexed(s, slots),
        numerics_well_formed(s),
        static_vectors(s),
        forall|i: int| 0 <= i < s.math.outputs@.len() ==> #[trigger] sym_matched(s, stores, n, i),
    ensures
        spec_valid(s),
        verified(s, sym_cells(stores, n), sym_floats(stores, n)),
        covered(s, sym_cells(stores, n)),
{
    hide(spec_valid);
    hide(checked);
    let w = sym_cells(stores, n);
    let data = Some((w, sym_floats(stores, n)));
    assert forall|i: int| 0 <= i < s.math.outputs@.len() implies {
        let o = #[trigger] s.math.outputs@[i];
        &&& o.target < s.domain.buffers@.len()
        &&& forall|c: Cell|
            c.buffer == o.target && c.index < vector_len(s, o.target as int) ==> #[trigger] checked(
                s,
                data,
                c,
                o.body,
            )
    } by {
        let o = s.math.outputs@[i];
        assert forall|c: Cell|
            c.buffer == o.target && c.index < vector_len(
                s,
                o.target as int,
            ) implies #[trigger] checked(s, data, c, o.body) by {
            lemma_sym_output(s, stores, n, i, c);
        }
    }
    lemma_valid(s, slots, data);
    assert forall|c: Cell| required(s, c) implies #[trigger] w.contains(c) by {
        let b = c.buffer as int;
        assert(out_or_inout_at(s, b));
        assert(slots[b] is Some);
        let i = slots[b]->Some_0;
        assert(s.math.outputs@[i as int].target == b);
        lemma_sym_output(s, stores, n, i as int, c);
    }
}

fn find_sym(stores: &Vec<SymStore>, end: usize, target: u32) -> (idx: Option<usize>)
    requires
        end <= stores.len(),
    ensures
        match idx {
            Some(j) => j < end && stores@[j as int].target == target,
            None => forall|j: int| 0 <= j < end ==> (#[trigger] stores@[j]).target != target,
        },
{
    let mut j = 0;
    while j < end
        invariant
            j <= end <= stores.len(),
            forall|k: int| 0 <= k < j ==> (#[trigger] stores@[k]).target != target,
        decreases end - j,
    {
        if stores[j].target == target {
            return Some(j);
        }
        j += 1;
    }
    None
}

fn check_sym_stores(s: &OpSpec, slots: &Vec<Option<usize>>, stores: &Vec<SymStore>) -> (ok: bool)
    ensures
        ok ==> sym_distinct(stores@, stores.len() as int),
{
    let mut j = 0;
    while j < stores.len()
        invariant
            j <= stores.len(),
            sym_distinct(stores@, j as int),
        decreases stores.len() - j,
    {
        let store = stores[j];
        let b = store.target as usize;
        if b >= slots.len() || b >= s.effects.access.len() || b
            >= s.effects.null_slot_protected.len() || !matches!(s.effects.access[b], Access::Out)
            || s.effects.null_slot_protected[b] || find_sym(stores, j, store.target).is_some() {
            return false;
        }
        let Some(i) = slots[b] else { return false };
        if i >= s.math.outputs.len() || s.math.outputs[i].target != store.target {
            return false;
        }
        j += 1;
    }
    true
}

/// Check a symbolic family of F32/BF16/loop stores against every output definition in O(1) wrt `n`.
pub(in crate::scalar) fn check_sym(
    guide: &mut Guide,
    s: &OpSpec,
    slots: &Vec<Option<usize>>,
    stores: &Vec<SymStore>,
    n: u64,
) -> (ok: bool)
    ensures
        old(guide).sound(s) ==> final(guide).sound(s),
        ok && indexed(s, slots@) && numerics_well_formed(s) && static_vectors(s) ==> {
            &&& spec_valid(s)
            &&& forall|steps: nat| #[trigger] assembled_sym(s, stores@, n, steps)
        },
{
    if n == 0 || n > 4294967296u64 || stores.is_empty() || stores.len() != s.math.outputs.len()
        || slots.len() != s.domain.buffers.len() || !check_sym_stores(s, slots, stores) {
        return false;
    }
    let mut i = 0;
    while i < s.math.outputs.len()
        invariant
            i <= s.math.outputs.len(),
            1 <= n <= 4294967296,
            old(guide).sound(s) ==> guide.sound(s),
            sym_distinct(stores@, stores.len() as int),
            indexed(s, slots@) && numerics_well_formed(s) && static_vectors(s) ==> forall|k: int|
                0 <= k < i ==> #[trigger] sym_matched(s, stores@, n, k),
        decreases s.math.outputs.len() - i,
    {
        let o = &s.math.outputs[i];
        let b = o.target as usize;
        if b >= slots.len() || !matches!(slots[b], Some(k) if k == i) {
            return false;
        }
        let Some(j) = find_sym(stores, stores.len(), o.target) else { return false };
        let _ = guide.record_scoped_hint(s, o.body);
        if !compare::coordinate::check_sym(s, o.target, o.body, stores[j].value, n) {
            return false;
        }
        proof {
            if indexed(s, slots@) && numerics_well_formed(s) && static_vectors(s) {
                assert(sym_matched(s, stores@, n, i as int));
            }
        }
        i += 1;
    }
    proof {
        if indexed(s, slots@) && numerics_well_formed(s) && static_vectors(s) {
            lemma_sym_complete(s, slots@, stores@, n);
            lemma_sym_unique(stores@, n);
            assert forall|steps: nat| #[trigger] assembled_sym(s, stores@, n, steps) by {
                lemma_sym_pairs(stores@, n, steps);
            }
        }
    }
    true
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;
    use verimath_check::numerics::policy::valid_policies;
    use verimath_model::CoreDy;

    const N: u64 = 1 << 32;

    fn contract(n: u64) -> (OpSpec, Vec<Option<usize>>, Vec<Store>) {
        let buffer = || BufferDecl {
            dtype: Storage::F32,
            shape: vec![Extent::Const { val: n }],
            value_range: None,
            elem_invariant: None,
        };
        let index = ValueId { node: 0, output: 0 };
        let zero = CoreDy { m: 0, e: 0 };
        let s = OpSpec {
            domain: Domain {
                dims: vec![],
                scalars: vec![],
                constraints: vec![],
                buffers: vec![buffer(), buffer(), buffer(), buffer()],
            },
            effects: Effects {
                access: vec![Access::In, Access::Out, Access::In, Access::Out],
                null_slot_protected: vec![false; 4],
            },
            math: Math {
                nodes: vec![
                    Expr::Coord { axis: 0 },
                    Expr::Read { buf: 0, index },
                    Expr::Read { buf: 2, index },
                ],
                outputs: vec![
                    OutputDef {
                        target: 1,
                        body: ValueId { node: 2, output: 0 },
                    },
                    OutputDef {
                        target: 3,
                        body: ValueId { node: 1, output: 0 },
                    },
                ],
            },
            numerics: Numerics {
                mode: Mode::ExactAlgebraic,
                min_acc_dtype: Storage::F32,
                require_finite: true,
                default_tolerance: Some(TolerancePolicy::Bounded {
                    abs_tol: zero,
                    rel_tol: zero,
                    scale: ToleranceScale::Exact,
                }),
                output_tolerance: vec![None; 4],
            },
        };
        let slots = index_outputs(&s).unwrap();
        let stores = vec![
            Store {
                target: 3,
                source: 0,
            },
            Store {
                target: 1,
                source: 2,
            },
        ];
        (s, slots, stores)
    }

    #[test]
    fn reversed_stores_cover_partial_warps_and_the_full_index_range() {
        for n in [1, 66, N] {
            let (s, slots, stores) = contract(n);
            assert_eq!(vector_domain(&s), VectorDomain::F32);
            assert!(valid_policies(&s));
            assert!(check(&s, &slots, &stores, n));
        }
    }

    #[test]
    fn requires_exactly_one_store_per_output_and_the_right_source() {
        let (s, slots, mut stores) = contract(N);
        let first = stores[0];
        assert!(!check(&s, &slots, &vec![first], N));
        assert!(!check(&s, &slots, &vec![first, first], N));
        stores.push(first);
        assert!(!check(&s, &slots, &stores, N));
        stores.pop();
        stores[0].source = 2;
        assert!(!check(&s, &slots, &stores, N));
        stores[0].source = u32::MAX;
        assert!(!check(&s, &slots, &stores, N));
        stores[0] = Store {
            target: u32::MAX,
            source: 0,
        };
        assert!(!check(&s, &slots, &stores, N));
    }

    #[test]
    fn rejects_stale_slots_protection_and_inappropriate_roles() {
        let (mut s, mut slots, stores) = contract(N);
        slots.swap(1, 3);
        assert!(!check(&s, &slots, &stores, N));
        slots.swap(1, 3);
        s.effects.null_slot_protected[3] = true;
        assert!(!check(&s, &slots, &stores, N));
        s.effects.access[3] = Access::InOut;
        assert!(!check(&s, &slots, &stores, N));
        s.effects.null_slot_protected[3] = false;
        assert!(!check(&s, &slots, &stores, N));
        s.effects.access[3] = Access::Out;
        s.effects.access[2] = Access::Out;
        assert!(!check(&s, &slots, &stores, N));
    }

    #[test]
    fn checks_extents_formats_and_policy_on_each_output() {
        let (mut s, slots, stores) = contract(N);
        for n in [0, N - 1, N + 1] {
            assert!(!check(&s, &slots, &stores, n));
        }
        s.domain.buffers[3].shape[0] = Extent::Const { val: N - 1 };
        assert!(!check(&s, &slots, &stores, N));
        s.domain.buffers[3].shape[0] = Extent::Const { val: N };
        s.domain.buffers[2].dtype = Storage::Bf16;
        assert!(!check(&s, &slots, &stores, N));
        s.domain.buffers[2].dtype = Storage::F32;
        s.numerics.output_tolerance[3] = Some(TolerancePolicy::ExactBits);
        assert!(!check(&s, &slots, &stores, N));
        s.numerics.output_tolerance[3] = None;
        s.numerics.default_tolerance = None;
        assert!(!check(&s, &slots, &stores, N));
    }
}
