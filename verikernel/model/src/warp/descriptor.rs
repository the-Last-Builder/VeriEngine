//! One K-major, non-swizzled BF16 WGMMA multiplicand, not an instruction step.
//! PTX ISA §9.7.17.5.1.2, Canonical Layouts and Matrix Descriptor Format:
//! https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#asynchronous-warpgroup-level-matrix-shared-memory-layout-matrix-descriptor
//! The instruction selects K-major (transpose immediate zero), the actual R64
//! operand and the extent: 64 M lines for A, N lines for B. Use the binding's
//! absolute shared range, not a region ID or an address reduced modulo 2^18.
use super::matrix::SharedRange;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// All three values are in bytes. Only `start` is an absolute address.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct Descriptor {
    pub start: u32,
    pub leading: u32,
    pub stride: u32,
}

/// Support positive offsets. This alone does not establish non-aliasing.
pub open spec fn legal(d: Descriptor) -> bool {
    &&& d.start < 262144 && d.start % 16 == 0
    &&& 0 < d.leading < 262144 && d.leading % 16 == 0
    &&& 0 < d.stride < 262144 && d.stride % 16 == 0
}

pub open spec fn encode(d: Descriptor) -> int {
    d.start / 16 + 65536 * (d.leading / 16) + 4294967296 * (d.stride / 16)
}

/// Compare the entire register to the reconstruction: bits 14:15, 30:31,
/// 46:63 (including base offset and swizzle) must all be zero. In particular
/// do not truncate an out-of-range mathematical register value to u64 first.
pub open spec fn decode(word: int) -> Option<Descriptor> {
    let d = Descriptor {
        start: (16 * (word % 16384)) as u32,
        leading: (16 * ((word / 65536) % 16384)) as u32,
        stride: (16 * ((word / 4294967296) % 16384)) as u32,
    };
    if legal(d) && encode(d) == word {
        Some(d)
    } else {
        None
    }
}

/// The absolute window, not just a selected row, must fit. Ordinary shared
/// placement alone only supplies a 32-bit bound.
pub open spec fn representable(range: SharedRange) -> bool {
    range.base % 16 == 0 && range.base + range.bytes <= 262144
}

pub open spec fn coordinate(rows: int, line: int, k: int) -> bool {
    8 <= rows <= 256 && rows % 8 == 0 && 0 <= line < rows && 0 <= k < 16
}

/// ((8,m),(8,2)):((8,SBO),(1,LBO)) in BF16 elements. Each core column
/// contains eight 16-byte rows. The selected half is at byte 2*(k%8).
pub open spec fn row_address(d: Descriptor, line: int, k: int) -> int {
    d.start + 16 * (line % 8) + (line / 8) * d.stride + (k / 8) * d.leading
}

/// Return the absolute first byte of the entire selected 16-byte row. Both
/// the matrix start and that row must belong to this same supplied range.
pub open spec fn row(word: int, range: SharedRange, rows: int, line: int, k: int) -> Option<int> {
    match decode(word) {
        Some(d) => {
            let a = row_address(d, line, k);
            if coordinate(rows, line, k) && representable(range) && range.base <= d.start && a + 16
                <= range.base + range.bytes {
                Some(a)
            } else {
                None
            }
        },
        None => None,
    }
}

/// Two dense orders: consecutive 8x2 cores or two consecutive K planes.
pub open spec fn dense(d: Descriptor, rows: int) -> bool {
    legal(d) && ((d.leading == 128 && d.stride == 256) || (d.leading == 16 * rows && d.stride
        == 128))
}

} // verus!
/// Value effect of one BF16 WGMMA issue. The caller supplies the four reached
/// warps in aligned physical order, the actual common instruction, placement
/// and visible shared image. This neither establishes participation nor grants
/// a right to observe D: the caller must enforce hazards and completion.
pub mod issue {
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

} // verus!
}

/// Physical inputs and one joint result of m64nNk16.f32.bf16.bf16 on Sm90a.
/// The caller binds the pre-issue states to the same dynamic instruction in
/// four aligned, consecutive warps and supplies their actual CTA placement.
/// No scheduling, visibility, register lifetime or retirement rule is implied.
pub mod operands {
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

} // verus!
}
