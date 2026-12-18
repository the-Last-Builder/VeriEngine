//! Register semantics of one converged warp executing
//! `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` (PTX 8.7 §§9.7.14.5.8, 9.7.14.5.14).
//! A machine step must bind both banks to the actual pre-state, establish full-warp
//! participation and apply the returned writes simultaneously, preserving all other registers.
//! Unsupported must block certification, not discard the input or substitute a no-op.
//! This relation does not schedule lanes or model WGMMA.
//!
//! To audit a cell, start at `cd_slot`, follow `mma_dot` through `a_slot` and
//! `b_slot`, then check `mma_writes` and `warp::commit`. Coordinates are zero-based
//! within one tile: A is 16 by 16, B is 16 by 8, C and D are 16 by 8. These maps
//! describe register contents, not which global or shared addresses supplied them.
//!
//! For `D[9,5]`, C and D use lane 6, position 3. At k = 11, `A[9,11]` comes from
//! lane 5, position 3, high half; `B[11,5]` comes from lane 21, position 1, high
//! half. In general the output lane's own registers do not suffice.
use crate::hardware::tensor::Bf16Dot;
use crate::ir::*;
use crate::launch::TargetArch;
use vstd::prelude::*;

pub mod warpgroup;

verus! {

// A group of four lanes covers one row modulo 8. Each lane contributes an
// adjacent pair of k values. Moving down eight rows advances one position;
// moving right eight k values advances two, without changing the lane.
/// Figure 78: (lane, A register position, low/high half) for A[row,k].
pub open spec fn a_slot(row: int, k: int) -> (int, int, int) {
    (4 * (row % 8) + (k % 8) / 2, row / 8 + 2 * (k / 8), k % 2)
}

/// Figure 80: (lane, B register position, low/high half) for B[k,col].
pub open spec fn b_slot(k: int, col: int) -> (int, int, int) {
    (4 * col + (k % 8) / 2, k / 8, k % 2)
}

/// Figure 82: (lane, register position) common to C and D.
pub open spec fn cd_slot(row: int, col: int) -> (int, int) {
    (4 * (row % 8) + col / 2, 2 * (row / 8) + col % 2)
}

// The inverse maps take an operand position, not a register id. For example,
// positions 0 and 1 can both name %r7 yet represent different A rows.
pub open spec fn a_coord(lane: int, reg: int, half: int) -> (int, int) {
    (lane / 4 + 8 * (reg % 2), 2 * (lane % 4) + half + 8 * (reg / 2))
}

pub open spec fn b_coord(lane: int, reg: int, half: int) -> (int, int) {
    (2 * (lane % 4) + half + 8 * reg, lane / 4)
}

pub open spec fn cd_coord(lane: int, reg: int) -> (int, int) {
    (lane / 4 + 8 * (reg / 2), 2 * (lane % 4) + reg % 2)
}

// Start from any legal matrix coordinate: the slot is in bounds and maps
// back to it. Hence two different coordinates cannot share a slot. These
// arithmetic identities need no assumptions about register contents.
pub proof fn lemma_fragment_coverage(row: int, col: int, k: int)
    requires
        0 <= row < 16,
        0 <= col < 8,
        0 <= k < 16,
    ensures
        ({
            let (la, ia, ha) = a_slot(row, k);
            let (lb, ib, hb) = b_slot(k, col);
            let (lc, ic) = cd_slot(row, col);
            &&& 0 <= la < 32 && 0 <= ia < 4 && 0 <= ha < 2
            &&& 0 <= lb < 32 && 0 <= ib < 2 && 0 <= hb < 2
            &&& 0 <= lc < 32 && 0 <= ic < 4
            &&& a_coord(la, ia, ha) == (row, k)
            &&& b_coord(lb, ib, hb) == (k, col)
            &&& cd_coord(lc, ic) == (row, col)
        }),
{
}

// The other direction rules out unused slots: every legal slot maps to an
// in-tile coordinate that selects it again. The B conclusion is conditional
// because B has only two packed registers per lane, versus four for A.
pub proof fn lemma_lane_coverage(lane: int, reg: int, half: int)
    requires
        0 <= lane < 32,
        0 <= reg < 4,
        0 <= half < 2,
    ensures
        ({
            let (ar, ak) = a_coord(lane, reg, half);
            let (bk, bc) = b_coord(lane, reg, half);
            let (cr, cc) = cd_coord(lane, reg);
            &&& 0 <= ar < 16 && 0 <= ak < 16 && a_slot(ar, ak) == (lane, reg, half)
            &&& reg < 2 ==> 0 <= bk < 16 && 0 <= bc < 8 && b_slot(bk, bc) == (lane, reg, half)
            &&& 0 <= cr < 16 && 0 <= cc < 8 && cd_slot(cr, cc) == (lane, reg)
        }),
{
}

// Half 0 is the low 16 bits and half 1 the high 16 bits. Division and
// remainder split a register word; neither converts its numerical value
// to BF16 nor depends on host byte order.
pub open spec fn bf16_half(word: u32, half: int) -> u16 {
    (if half == 0 {
        word as int % 65536
    } else {
        word as int / 65536
    }) as u16
}

pub proof fn lemma_packed_pair(word: u32, lo: u16, hi: u16)
    ensures
        word == bf16_half(word, 0) as int + 65536 * bf16_half(word, 1) as int,
        ({
            let pair = (lo as int + 65536 * hi as int) as u32;
            bf16_half(pair, 0) == lo && bf16_half(pair, 1) == hi
        }),
{
}

/// Lane order, then register id; an uninitialized source is not an arbitrary word.
pub type WarpBank = Seq<Seq<Option<u32>>>;

// Writes is indexed by lane, then D position. Each entry carries the actual
// destination handle and the F32 bit pattern to install there.
pub ghost enum MmaResult {
    Unsupported,
    Writes(Seq<Seq<(RegF32, u32)>>),
}

/// Gather at the real register ids, not the fragment positions. C is always read before D.
/// The `recommends` clauses describe where these selections make sense, not
/// runtime guards. `mma_operands` supplies the initialized sources needed to
/// project `Some`; the slot bounds follow from the coordinate ranges.
pub open spec fn mma_dot(inst: KernelInst, r: WarpBank, f: WarpBank, row: int, col: int) -> Bf16Dot
    recommends
        mma_operands(inst, r, f),
        0 <= row < 16,
        0 <= col < 8,
{
    let a = inst->MmaSyncBf16M16N8K16_a_r4;
    let b = inst->MmaSyncBf16M16N8K16_b_r2;
    let c = inst->MmaSyncBf16M16N8K16_c_f4;
    let (lc, ic) = cd_slot(row, col);
    Bf16Dot {
        a: Seq::new(
            16,
            |k: int|
                {
                    let (lane, i, h) = a_slot(row, k);
                    bf16_half(r[lane][a[i].id as int]->Some_0, h)
                },
        ),
        b: Seq::new(
            16,
            |k: int|
                {
                    let (lane, i, h) = b_slot(k, col);
                    bf16_half(r[lane][b[i].id as int]->Some_0, h)
                },
        ),
        c: f[lc][c[ic].id as int]->Some_0,
    }
}

pub open spec fn readable(bank: WarpBank, lane: int, id: u32) -> bool {
    0 <= lane < bank.len() && id < bank[lane].len() && bank[lane][id as int] is Some
}

/// D ids must be distinct. A, B and C may repeat; C may overlap D.
/// A destination needs space but no old value unless it is also a source.
/// For example, if C position 1 names D position 0's register, its value
/// still comes from the original F bank, never from the new D position 0.
pub open spec fn mma_operands(inst: KernelInst, r: WarpBank, f: WarpBank) -> bool {
    match inst {
        KernelInst::MmaSyncBf16M16N8K16 { d_f4, a_r4, b_r2, c_f4 } => {
            &&& r.len() == 32 && f.len() == 32
            &&& d_f4@.no_duplicates()
            &&& forall|lane: int, i: int|
                #![trigger readable(r,lane,a_r4[i].id)]
                #![trigger readable(r,lane,b_r2[i].id)]
                #![trigger readable(f,lane,c_f4[i].id)]
                0 <= lane < 32 && 0 <= i < 4 ==> {
                    &&& readable(r, lane, a_r4[i].id)
                    &&& i < 2 ==> readable(r, lane, b_r2[i].id)
                    &&& readable(f, lane, c_f4[i].id)
                    &&& d_f4[i].id < f[lane].len()
                }
        },
        _ => false,
    }
}

/// All current targets support this sm_80+ instruction, independent of accelerated features.
/// For a fixed snapshot, test a proposed 32-by-4 write. Every entry must name
/// the right destination and satisfy `Bf16Dot::permits` for that cell. This
/// uses the target profile's finite error enclosure, not an accumulation order
/// or a proof that any particular device realizes each permitted combination.
pub open spec fn mma_writes(
    arch: TargetArch,
    inst: KernelInst,
    r: WarpBank,
    f: WarpBank,
    writes: Seq<Seq<(RegF32, u32)>>,
) -> bool {
    &&& arch.spec_is_hopper() || arch.spec_is_blackwell()
    &&& mma_operands(inst, r, f)
    &&& writes.len() == 32
    &&& forall|lane: int, i: int|
        0 <= lane < 32 && 0 <= i < 4 ==> {
            let (row, col) = cd_coord(lane, i);
            let (dst, bits) = #[trigger] writes[lane][i];
            &&& writes[lane].len() == 4 && dst == inst->MmaSyncBf16M16N8K16_d_f4[i]
            &&& mma_dot(inst, r, f, row, col).permits(arch, bits)
        }
}

/// Whole-warp witness existence is independent of the proposed result. Absence of any
/// admissible joint write (including nonfinite inputs or possible overflow) is Unsupported,
/// never a vacuous transition set or a no-op. Every admissible joint write is an outcome.
pub open spec fn mma_sync(
    arch: TargetArch,
    inst: KernelInst,
    r: WarpBank,
    f: WarpBank,
    result: MmaResult,
) -> bool {
    match result {
        MmaResult::Writes(w) => mma_writes(arch, inst, r, f, w),
        MmaResult::Unsupported => !exists|w| mma_writes(arch, inst, r, f, w),
    }
}

// Totality means there is an outcome, not necessarily a write. Rejecting a
// proposed write does not establish Unsupported: another one may work.
pub proof fn lemma_mma_total(arch: TargetArch, inst: KernelInst, r: WarpBank, f: WarpBank)
    ensures
        exists|out| mma_sync(arch, inst, r, f, out),
{
    if exists|w| mma_writes(arch, inst, r, f, w) {
        let w = choose|w| mma_writes(arch, inst, r, f, w);
        assert(mma_sync(arch, inst, r, f, MmaResult::Writes(w)));
    } else {
        assert(mma_sync(arch, inst, r, f, MmaResult::Unsupported));
    }
}

/// Keep the per-cell witness local so the outer coordinate quantifier can
/// instantiate on the dot itself, before any candidate word is known.
pub open spec fn mma_cell_feasible(arch: TargetArch, dot: Bf16Dot) -> bool {
    exists|d: u32| dot.permits(arch, d)
}

/// Independent choices for the 128 cells compose because the D slots are disjoint and
/// the source banks are a snapshot. This construction is a proof, not a rounding policy.
pub proof fn lemma_mma_cells_compose(arch: TargetArch, inst: KernelInst, r: WarpBank, f: WarpBank)
    requires
        mma_operands(inst, r, f),
        forall|row: int, col: int|
            0 <= row < 16 && 0 <= col < 8 ==> mma_cell_feasible(
                arch,
                #[trigger] mma_dot(inst, r, f, row, col),
            ),
    ensures
        exists|w| mma_writes(arch, inst, r, f, w),
        !mma_sync(arch, inst, r, f, MmaResult::Unsupported),
{
    // Each cell needs some permitted word, not one common word for every
    // cell. Choosing inside both sequence constructors lets the witness depend
    // on (row, col). lemma_lane_coverage puts that pair in range even though
    // the construction starts from a lane and a register position.
    let writes = Seq::new(
        32,
        |lane: int|
            Seq::new(
                4,
                |i: int|
                    {
                        let (row, col) = cd_coord(lane, i);
                        let d = choose|d: u32| mma_dot(inst, r, f, row, col).permits(arch, d);
                        (inst->MmaSyncBf16M16N8K16_d_f4[i], d)
                    },
            ),
    );
    assert forall|lane: int, i: int| 0 <= lane < 32 && 0 <= i < 4 implies {
        let (row, col) = cd_coord(lane, i);
        let (dst, bits) = #[trigger] writes[lane][i];
        &&& writes[lane].len() == 4 && dst == inst->MmaSyncBf16M16N8K16_d_f4[i]
        &&& mma_dot(inst, r, f, row, col).permits(arch, bits)
    } by {
        lemma_lane_coverage(lane, i, 0);
        let (row, col) = cd_coord(lane, i);
        assert(mma_cell_feasible(arch, mma_dot(inst, r, f, row, col)));
        assert(exists|d: u32| mma_dot(inst, r, f, row, col).permits(arch, d));
    }
    assert(mma_writes(arch, inst, r, f, writes));
}

/// Read the lane-indexed contract backwards for an arbitrary cell of an
/// already accepted write. C and D share the lane and position, not necessarily
/// the register id. The dummy k = 0 below only supplies a valid coverage input.
pub proof fn lemma_mma_output(
    arch: TargetArch,
    inst: KernelInst,
    r: WarpBank,
    f: WarpBank,
    writes: Seq<Seq<(RegF32, u32)>>,
    row: int,
    col: int,
)
    requires
        mma_sync(arch, inst, r, f, MmaResult::Writes(writes)),
        0 <= row < 16,
        0 <= col < 8,
    ensures
        ({
            let (lane, i) = cd_slot(row, col);
            let (dst, bits) = writes[lane][i];
            &&& mma_operands(inst, r, f)
            &&& 0 <= lane < writes.len() && 0 <= i < writes[lane].len()
            &&& dst == inst->MmaSyncBf16M16N8K16_d_f4[i]
            &&& mma_dot(inst, r, f, row, col).permits(arch, bits)
        }),
{
    lemma_fragment_coverage(row, col, 0);
    let (lane, i) = cd_slot(row, col);
    assert(writes[lane][i].0 == inst->MmaSyncBf16M16N8K16_d_f4[i]);
}

/// In each prefix the only new summand is the product of the two physical halfwords at k.
/// Comparing with arbitrary j excludes repeated fragment positions, not repeated
/// bits or register ids. `sums` starts from C and |C|; the second component adds
/// absolute products so cancellation in the first cannot hide their size. This
/// is exact reference arithmetic, not a sequence of hardware rounding steps.
pub proof fn lemma_mma_term(
    inst: KernelInst,
    r: WarpBank,
    f: WarpBank,
    row: int,
    col: int,
    k: int,
    j: int,
)
    requires
        mma_operands(inst, r, f),
        0 <= row < 16,
        0 <= col < 8,
        0 <= k < 16,
        0 <= j < 16,
    ensures
        ({
            use verimath_model::{opspec::Storage, dy_to_rat, rat_abs, rat_add, rat_mul};
            use crate::hardware::tensor::mma_dy;
            let dot = mma_dot(inst, r, f, row, col);
            let a = inst->MmaSyncBf16M16N8K16_a_r4;
            let b = inst->MmaSyncBf16M16N8K16_b_r2;
            let (lc, ic) = cd_slot(row, col);
            let c = inst->MmaSyncBf16M16N8K16_c_f4[ic];
            let (la, ia, ha) = a_slot(row, k);
            let (lb, ib, hb) = b_slot(k, col);
            let x = bf16_half(r[la][a[ia].id as int]->Some_0, ha);
            let y = bf16_half(r[lb][b[ib].id as int]->Some_0, hb);
            let product = rat_mul(
                dy_to_rat(mma_dy(Storage::Bf16, x as int)),
                dy_to_rat(mma_dy(Storage::Bf16, y as int)),
            );
            let (s, m) = dot.sums(k as nat);
            &&& readable(r, la, a[ia].id) && readable(r, lb, b[ib].id)
            &&& readable(f, lc, c.id) && f[lc][c.id as int] == Some(dot.c)
            &&& dot.a.len() == 16 && dot.b.len() == 16
            &&& dot.a[k] == x && dot.b[k] == y
            &&& j != k ==> (a_slot(row, j) != a_slot(row, k) && b_slot(j, col) != b_slot(k, col))
            &&& dot.sums((k + 1) as nat) == (rat_add(s, product), rat_add(m, rat_abs(product)))
        }),
{
    lemma_fragment_coverage(row, col, k);
    lemma_fragment_coverage(row, col, j);
    let (la, ia, ha) = a_slot(row, k);
    let (lb, ib, hb) = b_slot(k, col);
    let (lc, ic) = cd_slot(row, col);
    assert(inst is MmaSyncBf16M16N8K16);
    assert(readable(r, la, inst->MmaSyncBf16M16N8K16_a_r4[ia].id));
    assert(readable(r, lb, inst->MmaSyncBf16M16N8K16_b_r2[ib].id));
    assert(readable(f, lc, inst->MmaSyncBf16M16N8K16_c_f4[ic].id));
}

// In every lane x packs (1,2) low to high and y packs (1,1). In the baseline
// the first eight k values give four copies of 1*1 + 2*2; the next eight give
// four copies of 1*1 + 1*1. With old C = 1 this totals 29 (0x41e80000).
// Swapping only A's halves of the k range gives 12 + 12 + 1 instead. Redirecting
// only C position 0 to %f4 gives 30 at [0,0] while leaving the products intact.
pub(crate) open spec fn sample_r() -> WarpBank {
    Seq::new(32, |_: int| seq![Some(0x40003f80u32), Some(0x3f803f80u32)])
}

pub(crate) open spec fn sample_f() -> WarpBank {
    let one = Some(0x3f800000u32);
    Seq::new(32, |_: int| seq![one, one, one, one, Some(0x40000000u32)])
}

pub(crate) open spec fn sample_inst(swap: bool, wrong_c: bool) -> KernelInst {
    let x = Reg32 { id: 0 };
    let y = Reg32 { id: 1 };
    let d = [RegF32 { id: 0 }, RegF32 { id: 1 }, RegF32 { id: 2 }, RegF32 { id: 3 }];
    KernelInst::MmaSyncBf16M16N8K16 {
        d_f4: d,
        a_r4: if swap {
            [y, y, x, x]
        } else {
            [x, x, y, y]
        },
        b_r2: [x, y],
        c_f4: if wrong_c {
            [RegF32 { id: 4 }, d[1], d[2], d[3]]
        } else {
            d
        },
    }
}

pub(crate) open spec fn sample_writes(d: u32) -> Seq<Seq<(RegF32, u32)>> {
    Seq::new(32, |_: int| Seq::new(4, |i: int| (RegF32 { id: i as u32 }, d)))
}

spec fn sample_dot(swap: bool, wrong_c: bool, row: int, col: int) -> Bf16Dot {
    let inst = sample_inst(swap, wrong_c);
    mma_dot(inst, sample_r(), sample_f(), row, col)
}

// Evaluate the actual profile inequalities on concrete words. Excluding 29
// for a changed input is different from excluding 30 for the original one.
proof fn lemma_sample_numerics()
    ensures
        sample_dot(false, false, 0, 0).permits(TargetArch::Sm120, 0x41e80000),
        !sample_dot(true, false, 0, 0).permits(TargetArch::Sm120, 0x41e80000),
        !sample_dot(false, true, 0, 0).permits(TargetArch::Sm120, 0x41e80000),
        !sample_dot(false, false, 0, 0).permits(TargetArch::Sm120, 0x41f00000),
{
    use crate::launch::TargetArch;
    use verimath_model::number::*;
    reveal(vstd::arithmetic::power::pow);
    reveal(dy_to_rat);
    reveal(dy_int_to_rat);
    reveal(rat_le);
    reveal(rat_lt);
    reveal(rat_add);
    reveal(rat_sub);
    reveal(rat_abs);
    reveal(rat_mul);
    assert(sample_dot(false, false, 0, 0).permits(TargetArch::Sm120, 0x41e80000)) by (compute_only);
    assert(!sample_dot(true, false, 0, 0).permits(TargetArch::Sm120, 0x41e80000)) by (compute_only);
    assert(!sample_dot(false, true, 0, 0).permits(TargetArch::Sm120, 0x41e80000)) by (compute_only);
    assert(!sample_dot(false, false, 0, 0).permits(TargetArch::Sm120, 0x41f00000))
        by (compute_only);
    // Even candidate C itself fails the guard without headroom for the profile error.
    // Bf16Dot::permits checks the sum of magnitudes plus error, not just whether
    // the proposed bits encode a finite value. Here C alone is maximal finite F32.
    assert(!(Bf16Dot { c: 0x7f7fffff, ..sample_dot(false, false, 0, 0) }).permits(
        TargetArch::Sm90,
        0x7f7fffff,
    )) by (compute_only);
}

pub(crate) proof fn lemma_sample_warp()
    ensures
        ({
            let arch = TargetArch::Sm120;
            let r = sample_r();
            let f = sample_f();
            let good = MmaResult::Writes(sample_writes(0x41e80000));
            &&& mma_sync(arch, sample_inst(false, false), r, f, good)
            &&& !mma_sync(arch, sample_inst(false, false), r, f, MmaResult::Unsupported)
            &&& !mma_sync(arch, sample_inst(true, false), r, f, good)
            &&& !mma_sync(arch, sample_inst(false, true), r, f, good)
            &&& !mma_sync(
                arch,
                sample_inst(false, false),
                r,
                f,
                MmaResult::Writes(sample_writes(0x41f00000)),
            )
        }),
{
    let arch = TargetArch::Sm120;
    let r = sample_r();
    let f = sample_f();
    let inst = sample_inst(false, false);
    let writes = sample_writes(0x41e80000);
    lemma_sample_numerics();
    assert(mma_operands(inst, r, f));
    assert forall|lane: int, i: int| 0 <= lane < 32 && 0 <= i < 4 implies {
        let (row, col) = cd_coord(lane, i);
        let (dst, bits) = #[trigger] writes[lane][i];
        &&& writes[lane].len() == 4 && dst == inst->MmaSyncBf16M16N8K16_d_f4[i]
        &&& mma_dot(inst, r, f, row, col).permits(arch, bits)
    } by {
        lemma_lane_coverage(lane, i, 0);
        let (row, col) = cd_coord(lane, i);
        let dot = mma_dot(inst, r, f, row, col);
        // Uniform banks and the repeated A handles within each half of k
        // make every baseline dot identical. Compare all 16 entries before
        // reusing the calculation for [0,0]; checking one lane alone would
        // not establish a joint write for general banks.
        let reference = sample_dot(false, false, 0, 0);
        assert forall|k: int| 0 <= k < 16 implies #[trigger] dot.a[k] == reference.a[k] && dot.b[k]
            == reference.b[k] by {
            lemma_fragment_coverage(row, col, k);
            lemma_fragment_coverage(0, 0, k);
        }
        assert(dot.a =~= reference.a);
        assert(dot.b =~= reference.b);
        assert(dot.c == reference.c);
    }
    assert(mma_writes(arch, inst, r, f, writes));
    assert(writes[0][0] == (RegF32 { id: 0 }, 0x41e80000u32));
    assert(sample_writes(0x41f00000)[0][0] == (RegF32 { id: 0 }, 0x41f00000u32));
}

// One NaN at C[0,0] invalidates the whole warp, not just that output.
proof fn lemma_nonfinite_c() {
    let r = sample_r();
    let f = sample_f().update(0, sample_f()[0].update(0, Some(0x7fc00000u32)));
    let inst = sample_inst(false, false);
    let arch = TargetArch::Sm90a;
    reveal(vstd::arithmetic::power::pow);
    assert(!verimath_model::opspec::Storage::F32.finite(0x7fc00000)) by (compute_only);
    assert forall|w| !mma_writes(arch, inst, r, f, w) by {
        if mma_writes(arch, inst, r, f, w) {
            lemma_mma_output(arch, inst, r, f, w, 0, 0);
            assert(mma_dot(inst, r, f, 0, 0).c == 0x7fc00000u32);
        }
    }
    assert(mma_sync(arch, inst, r, f, MmaResult::Unsupported));
}

} // verus!
