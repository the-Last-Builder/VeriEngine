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

/// Keep the per-cell witness local so the outer coordinate quantifier can
/// instantiate on the dot itself, before any candidate word is known.
pub open spec fn mma_cell_feasible(arch: TargetArch, dot: Bf16Dot) -> bool {
    exists|d: u32| dot.permits(arch, d)
}

} // verus!
