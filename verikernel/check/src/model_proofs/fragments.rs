//! Verified proof lemmas for `fragments` declarative specifications.
pub mod core {
    use verikernel_model::fragments::*;
    use verikernel_model::hardware::tensor::Bf16Dot;
    use verikernel_model::ir::*;
    use verikernel_model::launch::TargetArch;
    use vstd::prelude::*;

    verus! {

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

pub proof fn lemma_packed_pair(word: u32, lo: u16, hi: u16)
    ensures
        word == bf16_half(word, 0) as int + 65536 * bf16_half(word, 1) as int,
        ({
            let pair = (lo as int + 65536 * hi as int) as u32;
            bf16_half(pair, 0) == lo && bf16_half(pair, 1) == hi
        }),
{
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
            use verikernel_model::hardware::tensor::mma_dy;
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

} // verus!
}

pub mod warpgroup {
    use verikernel_model::fragments::warpgroup::*;
    use verikernel_model::hardware::*;
    use verikernel_model::ir::*;
    use verikernel_model::launch::CoreLaunch;
    use vstd::prelude::*;

    verus! {

pub proof fn lemma_group_thread(l: &CoreLaunch, group: int, thread: int)
    requires
        group_fits(l, group),
        0 <= thread < 128,
    ensures
        ({
            let tid = 128 * group + thread;
            &&& 0 <= tid < l.block[0] as int * l.block[1] as int * l.block[2] as int
            &&& tid / 128 == group && tid % 128 == thread
            &&& tid / 32 == 4 * group + thread / 32 && tid % 32 == thread % 32
        }),
{
}

// The two round trips for each operand prove both injectivity and coverage.
pub proof fn lemma_d_coord(n: int, thread: int, slot: int)
    requires
        spec_wgmma_bf16_width(n),
        0 <= thread < 128,
        0 <= slot < n / 2,
    ensures
        ({
            let (row, col) = d_coord(thread, slot);
            &&& 0 <= row < 64 && 0 <= col < n
            &&& row / 16 == thread / 32 && col / 8 == slot / 4
            &&& d_slot(row, col) == (thread, slot)
        }),
{
    crate::model_proofs::fragments::core::lemma_lane_coverage(thread % 32, slot % 4, 0);
}

pub proof fn lemma_d_slot(n: int, row: int, col: int)
    requires
        spec_wgmma_bf16_width(n),
        0 <= row < 64,
        0 <= col < n,
    ensures
        ({
            let (thread, slot) = d_slot(row, col);
            &&& 0 <= thread < 128 && 0 <= slot < n / 2
            &&& thread / 32 == row / 16 && slot / 4 == col / 8
            &&& d_coord(thread, slot) == (row, col)
        }),
{
    crate::model_proofs::fragments::core::lemma_fragment_coverage(row % 16, col % 8, 0);
}

pub proof fn lemma_a_slot(row: int, k: int)
    requires
        0 <= row < 64,
        0 <= k < 16,
    ensures
        ({
            let (thread, slot, half) = a_slot(row, k);
            &&& 0 <= thread < 128 && 0 <= slot < 4 && 0 <= half < 2
            &&& thread / 32 == row / 16 && half == k % 2
            &&& a_coord(thread, slot, half) == (row, k)
        }),
{
    crate::model_proofs::fragments::core::lemma_fragment_coverage(row % 16, 0, k);
}

pub proof fn lemma_a_coord(thread: int, slot: int, half: int)
    requires
        0 <= thread < 128,
        0 <= slot < 4,
        0 <= half < 2,
    ensures
        ({
            let (row, k) = a_coord(thread, slot, half);
            &&& 0 <= row < 64 && 0 <= k < 16
            &&& row / 16 == thread / 32 && k % 2 == half
            &&& a_slot(row, k) == (thread, slot, half)
        }),
{
    crate::model_proofs::fragments::core::lemma_lane_coverage(thread % 32, slot, half);
}

} // verus!
}
