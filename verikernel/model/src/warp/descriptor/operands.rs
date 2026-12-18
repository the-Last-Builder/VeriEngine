//! Physical inputs and one joint result of m64nNk16.f32.bf16.bf16 on Sm90a.
//! The caller binds the pre-issue states to the same dynamic instruction in
//! four aligned, consecutive warps and supplies their actual CTA placement.
//! No scheduling, visibility, register lifetime or retirement rule is implied.
use super::*;
use crate::fragments;
use crate::fragments::warpgroup::*;
use crate::hardware::tensor::feasibility::*;
use crate::hardware::tensor::Bf16Dot;
use crate::ir::*;
use crate::launch::placement::descriptor::*;
use crate::launch::placement::*;
use crate::launch::{CoreLaunch, TargetArch};
use crate::operational::*;
use crate::warp::matrix;
use vstd::prelude::*;
use vstd::set_lib::*;

mod controls;

verus! {

/// Group-local CTA-linear rank, then virtual register id. Shared keys are
/// absolute byte addresses of little-endian halves; absence is uninitialized.
pub ghost struct Snapshot {
    pub threads: Seq<ThreadState>,
    pub shared: Map<int, u16>,
}

pub open spec fn width(op: KernelInst) -> int {
    match op {
        KernelInst::WgmmaMmaAsyncSsBf16 { n_dim, .. }
        | KernelInst::WgmmaMmaAsyncRsBf16 { n_dim, .. } => n_dim as int,
        _ => 0,
    }
}

pub open spec fn destinations(op: KernelInst) -> Seq<RegF32> {
    match op {
        KernelInst::WgmmaMmaAsyncSsBf16 { d_regs, .. }
        | KernelInst::WgmmaMmaAsyncRsBf16 { d_regs, .. } => d_regs@,
        _ => Seq::empty(),
    }
}

pub open spec fn accumulates(op: KernelInst) -> bool {
    match op {
        KernelInst::WgmmaMmaAsyncSsBf16 { scale_d, .. }
        | KernelInst::WgmmaMmaAsyncRsBf16 { scale_d, .. } => scale_d,
        _ => false,
    }
}

pub open spec fn desc_b(op: KernelInst) -> Reg64
    recommends
        op is WgmmaMmaAsyncSsBf16 || op is WgmmaMmaAsyncRsBf16,
{
    if op is WgmmaMmaAsyncSsBf16 {
        op->WgmmaMmaAsyncSsBf16_desc_b
    } else {
        op->WgmmaMmaAsyncRsBf16_desc_b
    }
}

pub open spec fn word(x: Snapshot, reg: Reg64) -> int {
    spec_current_rd(x.threads[0], reg)->Ok_0
}

/// Agreement is on the entire word, not just the start field. `resolve`
/// checks the non-swizzled encoding and the containing declaration per row.
pub open spec fn tile(l: &CoreLaunch, p: Placement, x: Snapshot, reg: Reg64, rows: int) -> bool {
    let w = word(x, reg);
    &&& forall|t: int| 0 <= t < 128 ==> #[trigger] spec_current_rd(x.threads[t], reg) == Ok(w)
    &&& forall|line: int, k: int|
        coordinate(rows, line, k) ==> #[trigger] resolve(l, p, w, rows, line, k) is Some
}

/// Address checks precede all A/B data and accumulator reads. Failure of
/// this predicate does not mean an instruction has an empty read set.
pub open spec fn addressable(l: &CoreLaunch, p: Placement, x: Snapshot, op: KernelInst) -> bool {
    &&& l.target_arch.spec_supports_wgmma() && admissible(l, p)
    &&& x.threads.len() == 128
    &&& match op {
        KernelInst::WgmmaMmaAsyncSsBf16 { desc_a, trans_a, trans_b, .. } => {
            !trans_a && !trans_b && tile(l, p, x, desc_a, 64)
        },
        KernelInst::WgmmaMmaAsyncRsBf16 { trans_b, .. } => !trans_b,
        _ => false,
    }
    &&& spec_wgmma_bf16_width(width(op)) && tile(l, p, x, desc_b(op), width(op))
}

pub open spec fn half(
    l: &CoreLaunch,
    p: Placement,
    x: Snapshot,
    reg: Reg64,
    rows: int,
    line: int,
    k: int,
) -> int
    recommends
        tile(l, p, x, reg, rows),
        coordinate(rows, line, k),
{
    resolve(l, p, word(x, reg), rows, line, k)->Some_0 + 2 * (k % 8)
}

pub open spec fn a_key(
    l: &CoreLaunch,
    p: Placement,
    x: Snapshot,
    op: KernelInst,
    row: int,
    k: int,
) -> int
    recommends
        op is WgmmaMmaAsyncSsBf16,
{
    half(l, p, x, op->WgmmaMmaAsyncSsBf16_desc_a, 64, row, k)
}

pub open spec fn b_key(
    l: &CoreLaunch,
    p: Placement,
    x: Snapshot,
    op: KernelInst,
    col: int,
    k: int,
) -> int {
    half(l, p, x, desc_b(op), width(op), col, k)
}

/// Keep the logical witness even if two requests alias the same half.
pub open spec fn requests(
    l: &CoreLaunch,
    p: Placement,
    x: Snapshot,
    op: KernelInst,
    row: int,
    col: int,
    k: int,
    h: int,
) -> bool {
    &&& 0 <= row < 64 && 0 <= col < width(op) && 0 <= k < 16
    &&& h == b_key(l, p, x, op, col, k) || (op is WgmmaMmaAsyncSsBf16 && h == a_key(
        l,
        p,
        x,
        op,
        row,
        k,
    ))
}

/// Consume under `addressable`, not `ready`: an absent half is still a read.
pub open spec fn footprint(l: &CoreLaunch, p: Placement, x: Snapshot, op: KernelInst) -> Set<int>
    recommends
        addressable(l, p, x, op),
{
    set_int_range(0, 4294967296).filter(
        |h: int| exists|r: int, c: int, k: int| requests(l, p, x, op, r, c, k, h),
    )
}

pub proof fn lemma_pre_read(l: &CoreLaunch, p: Placement, x: Snapshot, y: Snapshot, op: KernelInst)
    requires
        addressable(l, p, x, op),
        y.threads.len() == 128,
        forall|t: int| 0 <= t < 128 ==> #[trigger] y.threads[t].rd == x.threads[t].rd,
    ensures
        addressable(l, p, y, op),
        footprint(l, p, y, op) == footprint(l, p, x, op),
{
    assert(y.threads[0].rd == x.threads[0].rd);
    assert forall|reg: Reg64, rows: int| tile(l, p, x, reg, rows) implies #[trigger] tile(
        l,
        p,
        y,
        reg,
        rows,
    ) by {
        assert forall|t: int| 0 <= t < 128 implies #[trigger] spec_current_rd(y.threads[t], reg)
            == Ok(word(y, reg)) by {
            assert(spec_current_rd(x.threads[t], reg) == Ok(word(x, reg)));
        }
    }
    assert forall|h: int| #[trigger]
        footprint(l, p, x, op).contains(h) == #[trigger] footprint(l, p, y, op).contains(h) by {
        if footprint(l, p, x, op).contains(h) {
            let (r, c, k) = choose|r: int, c: int, k: int| requests(l, p, x, op, r, c, k, h);
            assert(requests(l, p, y, op, r, c, k, h));
        }
        if footprint(l, p, y, op).contains(h) {
            let (r, c, k) = choose|r: int, c: int, k: int| requests(l, p, y, op, r, c, k, h);
            assert(requests(l, p, x, op, r, c, k, h));
        }
    }
    assert(footprint(l, p, y, op) =~= footprint(l, p, x, op));
}

/// Resolve in the full address space, even when the declaration crosses
/// a descriptor period. The selected half lies inside the resolved row.
pub proof fn lemma_half(
    l: &CoreLaunch,
    p: Placement,
    x: Snapshot,
    reg: Reg64,
    rows: int,
    line: int,
    k: int,
    t: int,
)
    requires
        x.threads.len() == 128,
        tile(l, p, x, reg, rows),
        coordinate(rows, line, k),
        0 <= t < 128,
    ensures
        ({
            let w = word(x, reg);
            let h = half(l, p, x, reg, rows, line, k);
            &&& spec_current_rd(x.threads[t], reg) == Ok(w)
            &&& decode(w) is Some && legal(decode(w)->Some_0)
            &&& resolve(l, p, w, rows, line, k) == Some(h - 2 * (k % 8))
            &&& 0 <= h && h % 2 == 0 && h + 2 <= 4294967296
        }),
{
    let w = word(x, reg);
    assert(resolve(l, p, w, rows, line, k) is Some);
    let d = decode(w)->Some_0;
    lemma_decode(w, d);
    let s = choose|s: Start| matches_start(l, p, d, s);
    lemma_bound_region(l, p, s.id, s.range);
    let a = s.byte + (row_address(d, line, k) - d.start);
    assert(resolve(l, p, w, rows, line, k) == Some(a));
    assert((line / 8) * d.stride == 16 * ((line / 8) * (d.stride / 16))) by (nonlinear_arith)
        requires
            d.stride == 16 * (d.stride / 16),
    ;
    assert((k / 8) * d.leading == 16 * ((k / 8) * (d.leading / 16))) by (nonlinear_arith)
        requires
            d.leading == 16 * (d.leading / 16),
    ;
}

pub proof fn lemma_addresses(
    l: &CoreLaunch,
    p: Placement,
    x: Snapshot,
    op: KernelInst,
    row: int,
    col: int,
    k: int,
)
    requires
        addressable(l, p, x, op),
        0 <= row < 64,
        0 <= col < width(op),
        0 <= k < 16,
    ensures
        footprint(l, p, x, op).contains(b_key(l, p, x, op, col, k)),
        op is WgmmaMmaAsyncSsBf16 ==> footprint(l, p, x, op).contains(a_key(l, p, x, op, row, k)),
{
    lemma_int_range(0, 4294967296);
    lemma_half(l, p, x, desc_b(op), width(op), col, k, 0);
    assert(requests(l, p, x, op, row, col, k, b_key(l, p, x, op, col, k)));
    if op is WgmmaMmaAsyncSsBf16 {
        lemma_half(l, p, x, op->WgmmaMmaAsyncSsBf16_desc_a, 64, row, k, 0);
        assert(requests(l, p, x, op, row, col, k, a_key(l, p, x, op, row, k)));
    }
}

/// Conversely there are no extra footprint entries, including for RS.
pub proof fn lemma_footprint(
    l: &CoreLaunch,
    p: Placement,
    x: Snapshot,
    op: KernelInst,
    h: int,
) -> (cell: (int, int, int))
    requires
        addressable(l, p, x, op),
        footprint(l, p, x, op).contains(h),
    ensures
        requests(l, p, x, op, cell.0, cell.1, cell.2, h),
        0 <= h && h % 2 == 0 && h + 2 <= 4294967296,
{
    let (r, c, k) = choose|r: int, c: int, k: int| requests(l, p, x, op, r, c, k, h);
    if h == b_key(l, p, x, op, c, k) {
        lemma_half(l, p, x, desc_b(op), width(op), c, k, 0);
    } else {
        lemma_half(l, p, x, op->WgmmaMmaAsyncSsBf16_desc_a, 64, r, k, 0);
    }
    (r, c, k)
}

/// Structural and initialization conditions, not a numerical feasibility test.
pub open spec fn ready(l: &CoreLaunch, p: Placement, x: Snapshot, op: KernelInst) -> bool {
    let d = destinations(op);
    &&& addressable(l, p, x, op)
    &&& matrix::valid_shared(x.shared) && footprint(l, p, x, op).subset_of(x.shared.dom())
    &&& spec_wgmma_bf16_shape(width(op) as u32, d.len()) && d.no_duplicates()
    &&& forall|t: int| 0 <= t < 128 ==> spec_state_well_formed(#[trigger] x.threads[t])
    &&& forall|t: int, i: int|
        0 <= t < 128 && 0 <= i < d.len() ==> {
            &&& d[i].id < x.threads[t].f.len()
            &&& accumulates(op) ==> #[trigger] spec_current_f(x.threads[t], d[i]) is Ok
        }
    &&& if let KernelInst::WgmmaMmaAsyncRsBf16 { a_r4, .. } = op {
        forall|t: int, i: int|
            0 <= t < 128 && 0 <= i < 4 ==> #[trigger] spec_current_r(x.threads[t], a_r4[i]) is Ok
    } else {
        true
    }
}

/// In RS the source thread can differ from the destination thread. C, if
/// selected, is always the old word at this cell's actual destination id.
pub open spec fn dot(
    l: &CoreLaunch,
    p: Placement,
    x: Snapshot,
    op: KernelInst,
    row: int,
    col: int,
) -> Bf16Dot
    recommends
        ready(l, p, x, op),
        0 <= row < 64,
        0 <= col < width(op),
{
    let (t, i) = d_slot(row, col);
    Bf16Dot {
        a: Seq::new(
            16,
            |k: int|
                {
                    if let KernelInst::WgmmaMmaAsyncRsBf16 { a_r4, .. } = op {
                        let (s, j, h) = a_slot(row, k);
                        fragments::bf16_half(spec_current_r(x.threads[s], a_r4[j])->Ok_0 as u32, h)
                    } else {
                        x.shared[a_key(l, p, x, op, row, k)]
                    }
                },
        ),
        b: Seq::new(16, |k: int| x.shared[b_key(l, p, x, op, col, k)]),
        c: if accumulates(op) {
            spec_current_f(x.threads[t], destinations(op)[i])->Ok_0 as u32
        } else {
            0
        },
    }
}

pub proof fn lemma_term(
    l: &CoreLaunch,
    p: Placement,
    x: Snapshot,
    op: KernelInst,
    row: int,
    col: int,
    k: int,
)
    requires
        ready(l, p, x, op),
        0 <= row < 64,
        0 <= col < width(op),
        0 <= k < 16,
    ensures
        ({
            let v = dot(l, p, x, op, row, col);
            let (t, i) = d_slot(row, col);
            let d = destinations(op)[i];
            let b = b_key(l, p, x, op, col, k);
            &&& v.a.len() == 16 && v.b.len() == 16
            &&& footprint(l, p, x, op).contains(b) && x.shared.contains_key(b) && v.b[k]
                == x.shared[b]
            &&& match op {
                KernelInst::WgmmaMmaAsyncSsBf16 { .. } => {
                    let a = a_key(l, p, x, op, row, k);
                    &&& footprint(l, p, x, op).contains(a) && x.shared.contains_key(a) && v.a[k]
                        == x.shared[a]
                },
                KernelInst::WgmmaMmaAsyncRsBf16 { a_r4, .. } => {
                    let (s, j, h) = a_slot(row, k);
                    let r = spec_current_r(x.threads[s], a_r4[j]);
                    &&& 0 <= s < 128 && 0 <= j < 4 && h == k % 2
                    &&& a_coord(s, j, h) == (row, k)
                    &&& r is Ok && 0 <= r->Ok_0 < 4294967296
                    &&& v.a[k] == fragments::bf16_half(r->Ok_0 as u32, h)
                },
                _ => false,
            }
            &&& 0 <= t < 128 && 0 <= i < destinations(op).len() && d.id < x.threads[t].f.len()
            &&& if accumulates(op) {
                spec_current_f(x.threads[t], d) == Ok(v.c as int)
            } else {
                v.c == 0
            }
        }),
{
    lemma_addresses(l, p, x, op, row, col, k);
    lemma_d_slot(width(op), row, col);
    let (t, i) = d_slot(row, col);
    let c = spec_current_f(x.threads[t], destinations(op)[i]);
    assert(accumulates(op) ==> c is Ok);
    if let KernelInst::WgmmaMmaAsyncRsBf16 { a_r4, .. } = op {
        lemma_a_slot(row, k);
        let (s, j, h) = a_slot(row, k);
        assert(spec_current_r(x.threads[s], a_r4[j]) is Ok);
    }
}

/// One result for the entire group, ordered by thread and then D operand
/// position. `permits` is the profile enclosure, not a hardware service claim.
pub open spec fn writes(
    l: &CoreLaunch,
    p: Placement,
    x: Snapshot,
    op: KernelInst,
    w: Seq<Seq<(RegF32, u32)>>,
) -> bool {
    &&& ready(l, p, x, op)
    &&& w.len() == 128
    &&& forall|t: int| 0 <= t < 128 ==> #[trigger] w[t].len() == destinations(op).len()
    &&& forall|t: int, i: int|
        0 <= t < 128 && 0 <= i < destinations(op).len() ==> {
            let (row, col) = d_coord(t, i);
            let (d, bits) = #[trigger] w[t][i];
            &&& d == destinations(op)[i]
            &&& dot(l, p, x, op, row, col).permits(l.target_arch, bits)
        }
}

pub proof fn lemma_cells_compose(l: &CoreLaunch, p: Placement, x: Snapshot, op: KernelInst) -> (w:
    Seq<Seq<(RegF32, u32)>>)
    requires
        ready(l, p, x, op),
        forall|row: int, col: int|
            0 <= row < 64 && 0 <= col < width(op) ==> fragments::mma_cell_feasible(
                l.target_arch,
                #[trigger] dot(l, p, x, op, row, col),
            ),
    ensures
        writes(l, p, x, op, w),
{
    hide(Bf16Dot::permits);
    hide(dot);
    let w = Seq::new(
        128,
        |t: int|
            Seq::new(
                destinations(op).len(),
                |i: int|
                    {
                        let (row, col) = d_coord(t, i);
                        let bits = choose|bits: u32|
                            dot(l, p, x, op, row, col).permits(l.target_arch, bits);
                        (destinations(op)[i], bits)
                    },
            ),
    );
    assert forall|t: int, i: int| 0 <= t < 128 && 0 <= i < destinations(op).len() implies {
        let (row, col) = d_coord(t, i);
        let (d, bits) = #[trigger] w[t][i];
        &&& d == destinations(op)[i]
        &&& dot(l, p, x, op, row, col).permits(l.target_arch, bits)
    } by {
        lemma_d_coord(width(op), t, i);
        let (row, col) = d_coord(t, i);
        assert(fragments::mma_cell_feasible(l.target_arch, dot(l, p, x, op, row, col)));
    }
    w
}

pub proof fn lemma_headroom(l: &CoreLaunch, p: Placement, x: Snapshot, op: KernelInst) -> (w: Seq<
    Seq<(RegF32, u32)>,
>)
    requires
        ready(l, p, x, op),
        forall|row: int, col: int|
            0 <= row < 64 && 0 <= col < width(op) ==> (#[trigger] dot(
                l,
                p,
                x,
                op,
                row,
                col,
            )).has_headroom(l.target_arch),
    ensures
        writes(l, p, x, op, w),
{
    hide(Bf16Dot::permits);
    hide(Bf16Dot::has_headroom);
    hide(dot);
    assert forall|row: int, col: int|
        0 <= row < 64 && 0 <= col < width(op) implies fragments::mma_cell_feasible(
        l.target_arch,
        #[trigger] dot(l, p, x, op, row, col),
    ) by {
        lemma_dot_exists(dot(l, p, x, op, row, col), l.target_arch);
    }
    lemma_cells_compose(l, p, x, op)
}

/// Every legal cell occurs at its physical destination in any allowed result.
pub proof fn lemma_output(
    l: &CoreLaunch,
    p: Placement,
    x: Snapshot,
    op: KernelInst,
    w: Seq<Seq<(RegF32, u32)>>,
    row: int,
    col: int,
)
    requires
        writes(l, p, x, op, w),
        0 <= row < 64,
        0 <= col < width(op),
    ensures
        ready(l, p, x, op),
        l.target_arch == TargetArch::Sm90a,
        ({
            let (t, i) = d_slot(row, col);
            let (d, bits) = w[t][i];
            &&& 0 <= t < w.len() && 0 <= i < w[t].len() && d_coord(t, i) == (row, col)
            &&& d == destinations(op)[i] && d.id < x.threads[t].f.len()
            &&& 2 * w[t].len() == width(op)
            &&& forall|j: int| 0 <= j < w[t].len() && j != i ==> (#[trigger] w[t][j]).0.id != d.id
            &&& dot(l, p, x, op, row, col).permits(l.target_arch, bits)
        }),
{
    hide(Bf16Dot::permits);
    hide(dot);
    lemma_d_slot(width(op), row, col);
    let (t, i) = d_slot(row, col);
    assert(w[t][i].0 == destinations(op)[i]);
    assert(accumulates(op) ==> spec_current_f(x.threads[t], destinations(op)[i]) is Ok);
    assert forall|j: int| 0 <= j < w[t].len() && j != i implies (#[trigger] w[t][j]).0.id
        != w[t][i].0.id by {
        assert(w[t][j].0 == destinations(op)[j]);
        assert(destinations(op)[j] != destinations(op)[i]);
    }
}

} // verus!
