//! Value effect of one BF16 WGMMA issue. The caller supplies the four reached
//! warps in aligned physical order, the actual common instruction, placement
//! and visible shared image. This neither establishes participation nor grants
//! a right to observe D: the caller must enforce hazards and completion.
use super::operands::{self, *};
use crate::fragments::{self, warpgroup::*};
use crate::hardware::tensor::{feasibility::*, Bf16Dot};
use crate::ideal::*;
use crate::ir::*;
use crate::launch::{placement::Placement, CoreLaunch};
use crate::operational::*;
use crate::warp::{
    product as mma,
    rounds::{words::Packed, *},
};
use verimath_model::analysis::Cut;
use verimath_model::opspec::{value::*, Storage};
use verimath_model::rounding::*;
use vstd::prelude::*;

mod controls;

verus! {

pub ghost struct Image {
    pub warps: Seq<WarpState>,
    pub packed: Seq<Seq<Packed>>,
    pub shared: Map<int, u16>,
    pub values: Map<int, Cut>,
}

pub type Request = Seq<Seq<(RegF32, u32)>>;

/// Do not pad a missing warp or truncate an oversized physical group. The
/// attempt footprint must be available even when an ideal or a half is absent.
pub open spec fn snapshot(x: Image) -> Snapshot {
    let complete = x.warps.len() == 4 && forall|g: int|
        0 <= g < 4 ==> #[trigger] x.warps[g].threads.len() == 32;
    Snapshot {
        threads: if complete {
            Seq::new(128, |t: int| x.warps[t / 32].threads[t % 32])
        } else {
            Seq::empty()
        },
        shared: x.shared,
    }
}

pub open spec fn shape(x: Image) -> bool {
    &&& x.warps.len() == 4 && x.packed.len() == 4
    &&& forall|g: int| 0 <= g < 4 ==> full(#[trigger] x.warps[g]) && x.packed[g].len() == 32
}

/// F32 uses the existing override-or-finite-decode rule. No old C, not
/// even a decodable physical word, is needed with scale-D disabled.
pub open spec fn defined(l: &CoreLaunch, p: Placement, x: Image, op: KernelInst) -> bool {
    let s = snapshot(x);
    &&& shape(x) && ready(l, p, s, op)
    &&& footprint(l, p, s, op).subset_of(x.values.dom())
    &&& if let KernelInst::WgmmaMmaAsyncRsBf16 { a_r4, .. } = op {
        forall|t: int, j: int|
            0 <= t < 128 && 0 <= j < 4 ==> #[trigger] mma::packed_pair(
                x.packed[t / 32][t % 32],
                a_r4[j].id,
            )
    } else {
        true
    }
    &&& accumulates(op) ==> forall|t: int, i: int|
        0 <= t < 128 && 0 <= i < destinations(op).len() ==> #[trigger] ideal_reg(
            s.threads[t],
            x.warps[t / 32].ideals[t % 32],
            destinations(op)[i],
        ) is Some
}

pub open spec fn product(
    l: &CoreLaunch,
    p: Placement,
    x: Image,
    op: KernelInst,
    row: int,
    col: int,
    k: int,
) -> Cut {
    let s = snapshot(x);
    let a = if let KernelInst::WgmmaMmaAsyncRsBf16 { a_r4, .. } = op {
        let (t, i, h) = a_slot(row, k);
        x.packed[t / 32][t % 32][(a_r4[i].id, h)]
    } else {
        x.values[a_key(l, p, s, op, row, k)]
    };
    a.mul(x.values[b_key(l, p, s, op, col, k)])
}

pub open spec fn ideal(
    l: &CoreLaunch,
    p: Placement,
    x: Image,
    op: KernelInst,
    row: int,
    col: int,
) -> Cut
    recommends
        defined(l, p, x, op),
        0 <= row < 64,
        0 <= col < width(op),
{
    let c = if accumulates(op) {
        let (t, i) = d_slot(row, col);
        ideal_reg(
            snapshot(x).threads[t],
            x.warps[t / 32].ideals[t % 32],
            destinations(op)[i],
        )->Some_0
    } else {
        Cut::point(0real)
    };
    c.add(quantity::sum_cuts(16, |k: int| product(l, p, x, op, row, col, k)))
}

/// The factors of the exact sum and of the physical dot are selected by
/// the same old addresses/slots. No equality of their values is assumed.
pub proof fn lemma_term(
    l: &CoreLaunch,
    p: Placement,
    x: Image,
    op: KernelInst,
    row: int,
    col: int,
    k: int,
)
    requires
        defined(l, p, x, op),
        0 <= row < 64,
        0 <= col < width(op),
        0 <= k < 16,
    ensures
        ({
            let s = snapshot(x);
            let v = dot(l, p, s, op, row, col);
            let b = b_key(l, p, s, op, col, k);
            let z = product(l, p, x, op, row, col, k);
            let (t, i) = d_slot(row, col);
            let d = destinations(op)[i];
            &&& v.a.len() == 16 && v.b.len() == 16
            &&& x.shared.contains_key(b) && x.values.contains_key(b) && v.b[k] == x.shared[b]
            &&& match op {
                KernelInst::WgmmaMmaAsyncSsBf16 { .. } => {
                    let a = a_key(l, p, s, op, row, k);
                    &&& x.shared.contains_key(a) && x.values.contains_key(a) && v.a[k]
                        == x.shared[a]
                    &&& z == x.values[a].mul(x.values[b])
                },
                KernelInst::WgmmaMmaAsyncRsBf16 { a_r4, .. } => {
                    let (u, j, h) = a_slot(row, k);
                    let r = spec_current_r(x.warps[u / 32].threads[u % 32], a_r4[j]);
                    let m = x.packed[u / 32][u % 32];
                    &&& 0 <= u < 128 && 0 <= j < 4 && h == k % 2
                    &&& r is Ok && v.a[k] == fragments::bf16_half(r->Ok_0 as u32, h)
                    &&& m.contains_key((a_r4[j].id, h)) && z == m[(a_r4[j].id, h)].mul(x.values[b])
                },
                _ => false,
            }
            &&& if accumulates(op) {
                &&& spec_current_f(x.warps[t / 32].threads[t % 32], d) == Ok(v.c as int)
                &&& ideal_reg(s.threads[t], x.warps[t / 32].ideals[t % 32], d) is Some
            } else {
                v.c == 0
            }
        }),
{
    hide(dot);
    hide(ready);
    hide(ideal_reg);
    operands::lemma_term(l, p, snapshot(x), op, row, col, k);
    if let KernelInst::WgmmaMmaAsyncRsBf16 { a_r4, .. } = op {
        let (u, j, h) = a_slot(row, k);
        assert(mma::packed_pair(x.packed[u / 32][u % 32], a_r4[j].id));
    }
}

/// The physical choice is independent of the ideal projection. A malformed
/// or disallowed request never suppresses an available joint result.
pub open spec fn resolve(
    l: &CoreLaunch,
    p: Placement,
    s: Snapshot,
    op: KernelInst,
    w: Request,
) -> Option<Request> {
    if writes(l, p, s, op, w) {
        Some(w)
    } else if exists|v: Request| writes(l, p, s, op, v) {
        Some(choose|v: Request| writes(l, p, s, op, v))
    } else {
        None
    }
}

pub proof fn lemma_resolve(l: &CoreLaunch, p: Placement, s: Snapshot, op: KernelInst, w: Request)
    ensures
        writes(l, p, s, op, w) ==> resolve(l, p, s, op, w) == Some(w),
        match resolve(l, p, s, op, w) {
            Some(v) => writes(l, p, s, op, v),
            None => forall|v: Request| !#[trigger] writes(l, p, s, op, v),
        },
{
    hide(writes);
}

pub open spec fn ids(op: KernelInst) -> Seq<u32> {
    destinations(op).map_values(|d: RegF32| d.id)
}

/// Only called for actual destinations. Their distinctness makes the
/// selected operand ordinal unique even for a noncontiguous permutation.
pub open spec fn slot(op: KernelInst, id: u32) -> int
    recommends
        ids(op).contains(id),
{
    choose|i: int| 0 <= i < ids(op).len() && #[trigger] ids(op)[i] == id
}

pub open spec fn physical(s: ThreadState, op: KernelInst, row: Seq<(RegF32, u32)>) -> ThreadState {
    let f = Seq::new(
        s.f.len(),
        |id: int|
            {
                if id <= u32::MAX && ids(op).contains(id as u32) {
                    Some(row[slot(op, id as u32)].1 as int)
                } else {
                    s.f[id]
                }
            },
    );
    ThreadState { pc: s.pc + 1, f, ..s }
}

pub open spec fn shadow(
    l: &CoreLaunch,
    p: Placement,
    x: Image,
    op: KernelInst,
    t: int,
) -> IdealValues {
    let v = x.warps[t / 32].ideals[t % 32];
    let regs = Map::new(
        v.regs.dom().union(ids(op).to_set()),
        |id: u32|
            {
                if ids(op).contains(id) {
                    let (row, col) = d_coord(t, slot(op, id));
                    ideal(l, p, x, op, row, col)
                } else {
                    v.regs[id]
                }
            },
    );
    IdealValues { regs, ..v }
}

/// Every thread's right-hand sides close over x, never a partially updated
/// bank. Only the selected words, their ideal overrides and PCs change.
pub open spec fn post(l: &CoreLaunch, p: Placement, x: Image, op: KernelInst, w: Request) -> Image
    recommends
        defined(l, p, x, op),
        writes(l, p, snapshot(x), op, w),
{
    let warps = Seq::new(
        4,
        |g: int|
            WarpState {
                threads: Seq::new(32, |a: int| physical(x.warps[g].threads[a], op, w[32 * g + a])),
                ideals: Seq::new(32, |a: int| shadow(l, p, x, op, 32 * g + a)),
                traces: x.warps[g].traces,
            },
    );
    Image { warps, ..x }
}

pub open spec fn response(
    l: &CoreLaunch,
    p: Placement,
    x: Image,
    op: KernelInst,
    w: Request,
) -> Option<Image> {
    if defined(l, p, x, op) {
        match resolve(l, p, snapshot(x), op, w) {
            Some(v) => Some(post(l, p, x, op, v)),
            None => None,
        }
    } else {
        None
    }
}

pub proof fn lemma_exact(l: &CoreLaunch, p: Placement, x: Image, op: KernelInst, w: Request)
    requires
        defined(l, p, x, op),
        writes(l, p, snapshot(x), op, w),
    ensures
        response(l, p, x, op, w) == Some(post(l, p, x, op, w)),
{
    hide(writes);
    hide(defined);
    hide(post);
}

pub proof fn lemma_response(
    l: &CoreLaunch,
    p: Placement,
    x: Image,
    op: KernelInst,
    w: Request,
    y: Image,
) -> (v: Request)
    requires
        response(l, p, x, op, w) == Some(y),
    ensures
        defined(l, p, x, op),
        writes(l, p, snapshot(x), op, v),
        y == post(l, p, x, op, v),
        writes(l, p, snapshot(x), op, w) ==> v == w,
{
    hide(writes);
    hide(defined);
    hide(post);
    hide(resolve);
    lemma_resolve(l, p, snapshot(x), op, w);
    resolve(l, p, snapshot(x), op, w)->Some_0
}

pub proof fn lemma_available(l: &CoreLaunch, p: Placement, x: Image, op: KernelInst, w: Request)
    ensures
        response(l, p, x, op, w) is Some <==> defined(l, p, x, op) && exists|v: Request|
            writes(l, p, snapshot(x), op, v),
{
    hide(writes);
    hide(defined);
    hide(post);
    hide(resolve);
    lemma_resolve(l, p, snapshot(x), op, w);
}

pub proof fn lemma_progress(l: &CoreLaunch, p: Placement, x: Image, op: KernelInst, w: Request)
    requires
        defined(l, p, x, op),
        forall|row: int, col: int|
            0 <= row < 64 && 0 <= col < width(op) ==> fragments::mma_cell_feasible(
                l.target_arch,
                #[trigger] dot(l, p, snapshot(x), op, row, col),
            ),
    ensures
        response(l, p, x, op, w) is Some,
{
    hide(writes);
    hide(ready);
    hide(post);
    hide(resolve);
    hide(dot);
    let s = snapshot(x);
    lemma_cells_compose(l, p, s, op);
    lemma_available(l, p, x, op, w);
}

pub proof fn lemma_cell(
    l: &CoreLaunch,
    p: Placement,
    x: Image,
    op: KernelInst,
    w: Request,
    row: int,
    col: int,
)
    requires
        defined(l, p, x, op),
        writes(l, p, snapshot(x), op, w),
        0 <= row < 64,
        0 <= col < width(op),
    ensures
        ({
            let y = post(l, p, x, op, w);
            let (t, i) = d_slot(row, col);
            let d = destinations(op)[i];
            let bits = w[t][i].1;
            let s = y.warps[t / 32].threads[t % 32];
            let v = y.warps[t / 32].ideals[t % 32];
            let z = ideal(l, p, x, op, row, col);
            let a = dot(l, p, snapshot(x), op, row, col);
            &&& 0 <= t < 128 && 0 <= i < width(op) / 2 && d_coord(t, i) == (row, col)
            &&& w[t][i].0 == d && spec_current_f(s, d) == Ok(bits as int)
            &&& v.regs.get(d.id) == Some(z) && ideal_reg(s, v, d) == Some(z)
            &&& a.permits(l.target_arch, bits) && Storage::F32.finite(bits as int)
            &&& a.decoded(16).valid && abs(Storage::F32.decode(bits as int) - a.decoded(16).x)
                <= rat_real(a.radius(l.target_arch))
        }),
{
    hide(Bf16Dot::permits);
    hide(dot);
    hide(ideal);
    hide(ready);
    let s = snapshot(x);
    lemma_output(l, p, s, op, w, row, col);
    let (t, i) = d_slot(row, col);
    let d = destinations(op)[i];
    let bits = w[t][i].1;
    lemma_dot_error(dot(l, p, s, op, row, col), l.target_arch, bits);
    assert(ids(op)[i] == d.id);
    assert(ids(op).contains(d.id));
    let j = slot(op, d.id);
    assert(ids(op)[j] == d.id);
    assert(w[t][j].0 == destinations(op)[j]);
    assert(j == i);
    assert(ids(op).to_set().contains(d.id));
    assert(32 * (t / 32) + t % 32 == t);
    assert(s.threads[t] == x.warps[t / 32].threads[t % 32]);
    let y = post(l, p, x, op, w);
    assert(y.warps[t / 32].threads[t % 32].f[d.id as int] == Some(bits as int));
    assert(y.warps[t / 32].ideals[t % 32].regs.get(d.id) == Some(ideal(l, p, x, op, row, col)));
}

/// Inverse direction: a permitted request can be recovered from its
/// physical successor alone, not from an observation of the ideal maps.
pub proof fn lemma_unique(
    l: &CoreLaunch,
    p: Placement,
    x: Image,
    op: KernelInst,
    w: Request,
    v: Request,
)
    requires
        defined(l, p, x, op),
        writes(l, p, snapshot(x), op, w),
        writes(l, p, snapshot(x), op, v),
        snapshot(post(l, p, x, op, w)) == snapshot(post(l, p, x, op, v)),
    ensures
        w == v,
{
    hide(Bf16Dot::permits);
    hide(ideal);
    hide(dot);
    hide(physical);
    hide(shadow);
    let y = post(l, p, x, op, w);
    let z = post(l, p, x, op, v);
    assert forall|t: int| 0 <= t < 128 implies #[trigger] w[t] == v[t] by {
        let a = y.warps[t / 32].threads[t % 32];
        let b = z.warps[t / 32].threads[t % 32];
        assert(snapshot(y).threads[t] == a);
        assert(snapshot(z).threads[t] == b);
        assert forall|i: int| 0 <= i < w[t].len() implies #[trigger] w[t][i] == v[t][i] by {
            lemma_d_coord(width(op), t, i);
            let (row, col) = d_coord(t, i);
            lemma_cell(l, p, x, op, w, row, col);
            lemma_cell(l, p, x, op, v, row, col);
            assert(spec_current_f(a, destinations(op)[i]) == spec_current_f(
                b,
                destinations(op)[i],
            ));
        }
        assert(w[t] =~= v[t]);
    }
    assert(w =~= v);
}

pub proof fn lemma_frame(l: &CoreLaunch, p: Placement, x: Image, op: KernelInst, w: Request, t: int)
    requires
        defined(l, p, x, op),
        writes(l, p, snapshot(x), op, w),
        0 <= t < 128,
    ensures
        ({
            let y = post(l, p, x, op, w);
            let (g, a) = (t / 32, t % 32);
            let u = x.warps[g].threads[a];
            let v = y.warps[g].threads[a];
            let old = x.warps[g].ideals[a];
            let new = y.warps[g].ideals[a];
            &&& shape(y) && y.packed == x.packed && y.shared == x.shared && y.values == x.values
            &&& snapshot(x).threads[t] == u && snapshot(y).threads[t] == v
            &&& y.warps[g].traces == x.warps[g].traces && new.words == old.words
            &&& spec_state_well_formed(v) && spec_same_register_shape(u, v)
            &&& v.pc == u.pc + 1 && v.scalar_ordinal == u.scalar_ordinal
            &&& v.h == u.h && v.r == u.r && v.rd == u.rd && v.p == u.p && v.mem == u.mem
            &&& forall|id: int|
                0 <= id < u.f.len() && (id > u32::MAX || !ids(op).contains(id as u32))
                    ==> #[trigger] v.f[id] == u.f[id]
            &&& forall|id: u32|
                !ids(op).contains(id) ==> #[trigger] new.regs.get(id) == old.regs.get(id)
        }),
{
    hide(writes);
    hide(ideal);
    hide(dot);
    let y = post(l, p, x, op, w);
    let (g, a) = (t / 32, t % 32);
    let u = x.warps[g].threads[a];
    let v = y.warps[g].threads[a];
    let old = x.warps[g].ideals[a];
    let new = y.warps[g].ideals[a];
    assert forall|j: int| 0 <= j < 4 implies full(#[trigger] y.warps[j]) && y.packed[j].len()
        == 32 by {
        assert(full(x.warps[j]));
    }
    assert(spec_state_well_formed(snapshot(x).threads[t]));
    assert(u == snapshot(x).threads[t]);
    assert forall|id: int| 0 <= id < v.f.len() implies match #[trigger] v.f[id] {
        Some(word) => 0 <= word < 4294967296,
        None => true,
    } by {
        if id > u32::MAX || !ids(op).contains(id as u32) {
            assert(v.f[id] == u.f[id]);
        }
    }
    assert forall|id: u32| !ids(op).contains(id) implies #[trigger] new.regs.get(id)
        == old.regs.get(id) by {
        assert(!ids(op).to_set().contains(id));
    }
}

} // verus!
