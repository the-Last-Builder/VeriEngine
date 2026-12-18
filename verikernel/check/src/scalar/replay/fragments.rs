//! Warp-local gathers from an immutable snapshot, indexed by lane, register ID
//! and low/high half. The caller establishes participation, physical contents,
//! shared row addresses and destination placement before committing writes.
use crate::scalar::{float::Float, tensor};
use verikernel_model::fragments::*;
use verikernel_model::ir::Reg32;
use verikernel_model::launch::TargetArch;
use verikernel_model::warp::matrix::*;
use vstd::prelude::*;

pub mod exchange;
pub mod values;

verus! {

/// A and B sources for term `k` of an m16n8k16 output. `dst` is the D operand
/// position, not its register ID. Each source is (lane, register ID, low/high half).
fn mma_sources(lane: usize, dst: usize, k: usize, a: &[Reg32; 4], b: &[Reg32; 2]) -> (sources: (
    (usize, u32, usize),
    (usize, u32, usize),
))
    requires
        lane < 32,
        dst < 4,
        k < 16,
    ensures
        ({
            let (row, col) = cd_coord(lane as int, dst as int);
            let (la, ia, ha) = a_slot(row, k as int);
            let (lb, ib, hb) = b_slot(k as int, col);
            let (x, y) = sources;
            &&& 0 <= row < 16 && 0 <= col < 8
            &&& 0 <= ia < 4 && 0 <= ib < 2
            &&& x.0 < 32 && x.2 < 2 && y.0 < 32 && y.2 < 2
            &&& x.0 == la && x.1 == a[ia].id && x.2 == ha
            &&& y.0 == lb && y.1 == b[ib].id && y.2 == hb
        }),
{
    let row = lane / 4 + 8 * (dst / 2);
    let col = 2 * (lane % 4) + dst % 2;
    let pair = (k % 8) / 2;
    let half = k % 2;
    let ia = row / 8 + 2 * (k / 8);
    ((4 * (row % 8) + pair, a[ia].id, half), (4 * col + pair, b[k / 8].id, half))
}

/// A model slot names an operand position, not a physical register ID.
pub open spec fn packed_at(
    bank: &[Vec<Option<[Float; 2]>>],
    regs: Seq<Reg32>,
    slot: (int, int, int),
    value: Float,
) -> bool {
    let (lane, pos, half) = slot;
    &&& 0 <= lane < bank.len()
    &&& 0 <= pos < regs.len()
    &&& 0 <= half < 2
    &&& regs[pos].id < bank[lane]@.len()
    &&& bank[lane]@[regs[pos].id as int] is Some
    &&& (bank[lane]@[regs[pos].id as int]->Some_0)[half] == value
}

fn read_half(bank: &[Vec<Option<[Float; 2]>>], source: (usize, u32, usize)) -> (out: Option<Float>)
    requires
        source.0 < bank.len(),
        source.2 < 2,
    ensures
        out is Some ==> {
            let regs = bank[source.0 as int]@;
            let id = source.1 as int;
            &&& id < regs.len()
            &&& regs[id] is Some
            &&& (regs[id]->Some_0)[source.2 as int] == out->Some_0
        },
{
    let (lane, id, half) = source;
    let regs = &bank[lane];
    if id as usize >= regs.len() {
        return None;
    }
    let Some(pair) = &regs[id as usize] else {
        return None;
    };
    Some(pair[half])
}

/// One m16n8k16 output. Supply C from the old F32 bank at `lane` and D
/// operand position `dst`, even if its register is also a destination.
pub fn mma_cell(
    arch: TargetArch,
    bank: &[Vec<Option<[Float; 2]>>],
    lane: usize,
    dst: usize,
    a_r4: &[Reg32; 4],
    b_r2: &[Reg32; 2],
    c: Float,
) -> (out: Option<Float>)
    ensures
        out is Some ==> {
            let (row, col) = cd_coord(lane as int, dst as int);
            &&& bank.len() == 32 && lane < 32 && dst < 4
            &&& 0 <= row < 16 && 0 <= col < 8
            &&& exists|a: Seq<Float>, b: Seq<Float>|
                {
                    &&& #[trigger] tensor::dot_correct(arch, a, b, c, out->Some_0)
                    &&& forall|k: int|
                        0 <= k < 16 ==> packed_at(bank, a_r4@, a_slot(row, k), #[trigger] a[k])
                    &&& forall|k: int|
                        0 <= k < 16 ==> packed_at(bank, b_r2@, b_slot(k, col), #[trigger] b[k])
                }
        },
{
    if bank.len() != 32 || lane >= 32 || dst >= 4 {
        return None;
    }
    let ghost (row, col) = cd_coord(lane as int, dst as int);
    let mut a = [c;16];
    let mut b = [c;16];
    let mut n = 0usize;
    while n < 16
        invariant
            bank.len() == 32 && lane < 32 && dst < 4,
            (row, col) == cd_coord(lane as int, dst as int),
            n <= 16,
            forall|k: int| 0 <= k < n ==> packed_at(bank, a_r4@, a_slot(row, k), #[trigger] a@[k]),
            forall|k: int| 0 <= k < n ==> packed_at(bank, b_r2@, b_slot(k, col), #[trigger] b@[k]),
        decreases 16 - n,
    {
        let (x, y) = mma_sources(lane, dst, n, a_r4, b_r2);
        a[n] = read_half(bank, x)?;
        b[n] = read_half(bank, y)?;
        n += 1;
    }
    let r = tensor::dot(arch, a.as_slice(), b.as_slice(), c)?;
    assert(tensor::dot_correct(arch, a@, b@, c, r));
    Some(r)
}

/// Route a packed x4 operand half to (address-provider lane, b16 column).
fn x4_coord(trans: bool, lane: usize, position: usize, half: usize) -> (cell: (usize, usize))
    requires
        lane < 32,
        position < 4,
        half < 2,
    ensures
        cell.0 < 32 && cell.1 < 8,
        (cell.0 as int, cell.1 as int) == matrix_coord(
            trans,
            lane as int,
            position as int,
            half as int,
        ),
        matrix_slot(trans, cell.0 as int, cell.1 as int) == (
            lane as int,
            position as int,
            half as int,
        ),
{
    let group = lane / 4;
    let element = 2 * (lane % 4) + half;
    if trans {
        (8 * position + element, group)
    } else {
        (8 * position + group, element)
    }
}

/// Route a physical x4 cell back to (data lane, operand position, low/high half).
fn x4_slot(trans: bool, provider: usize, col: usize) -> (slot: (usize, usize, usize))
    requires
        provider < 32,
        col < 8,
    ensures
        slot.0 < 32 && slot.1 < 4 && slot.2 < 2,
        (slot.0 as int, slot.1 as int, slot.2 as int) == matrix_slot(
            trans,
            provider as int,
            col as int,
        ),
        matrix_coord(trans, slot.0 as int, slot.1 as int, slot.2 as int) == (
            provider as int,
            col as int,
        ),
{
    let row = provider % 8;
    let (group, element) = if trans {
        (col, row)
    } else {
        (row, col)
    };
    (4 * group + element / 2, provider / 8, element % 2)
}

/// One packed load result from the 32 shared rows in provider-lane order.
pub fn x4_load_pair(rows: &[[Float; 8]], trans: bool, lane: usize, position: usize) -> (out: Option<
    [Float; 2],
>)
    ensures
        out is Some <==> rows.len() == 32 && lane < 32 && position < 4,
        out is Some ==> forall|h: int|
            0 <= h < 2 ==> {
                let (provider, col) = matrix_coord(trans, lane as int, position as int, h);
                &&& 0 <= provider < 32 && 0 <= col < 8
                &&& #[trigger] (out->Some_0)[h] == rows[provider][col]
            },
{
    if rows.len() != 32 || lane >= 32 || position >= 4 {
        return None;
    }
    let (l, i) = x4_coord(trans, lane, position, 0);
    let (h, j) = x4_coord(trans, lane, position, 1);
    Some([rows[l][i], rows[h][j]])
}

fn store_half(
    bank: &[Vec<Option<[Float; 2]>>],
    vals_r4: &[Reg32; 4],
    trans: bool,
    provider: usize,
    col: usize,
) -> (out: Option<Float>)
    requires
        bank.len() == 32,
        provider < 32,
        col < 8,
    ensures
        out is Some ==> packed_at(
            bank,
            vals_r4@,
            matrix_slot(trans, provider as int, col as int),
            out->Some_0,
        ),
{
    let (lane, pos, half) = x4_slot(trans, provider, col);
    read_half(bank, (lane, vals_r4[pos].id, half))
}

/// One shared store row. Repeated operand IDs read the same old register.
pub fn x4_store_row(
    bank: &[Vec<Option<[Float; 2]>>],
    vals_r4: &[Reg32; 4],
    trans: bool,
    provider: usize,
) -> (out: Option<[Float; 8]>)
    ensures
        out is Some ==> {
            &&& bank.len() == 32 && provider < 32
            &&& forall|col: int|
                0 <= col < 8 ==> packed_at(
                    bank,
                    vals_r4@,
                    matrix_slot(trans, provider as int, col),
                    #[trigger] (out->Some_0)[col],
                )
        },
{
    if bank.len() != 32 || provider >= 32 {
        return None;
    }
    let mut row = [store_half(bank, vals_r4, trans, provider, 0)?;8];
    let mut n = 1usize;
    while n < 8
        invariant
            bank.len() == 32 && provider < 32,
            1 <= n <= 8,
            forall|col: int|
                0 <= col < n ==> packed_at(
                    bank,
                    vals_r4@,
                    matrix_slot(trans, provider as int, col),
                    #[trigger] row@[col],
                ),
        decreases 8 - n,
    {
        row[n] = store_half(bank, vals_r4, trans, provider, n)?;
        n += 1;
    }
    Some(row)
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;
    use crate::scalar::float::{immediate, input};
    use verimath_check::numerics::affine::{self, Cell, Run};
    use verimath_check::numerics::CoreDy;
    use verimath_model::CoreValueRange;

    fn number(n: u32) -> Float {
        immediate((n as f32).to_bits()).unwrap()
    }

    fn symbol(buffer: u32, index: u32) -> Float {
        input(
            Cell { buffer, index },
            Some(CoreValueRange {
                lo: CoreDy { m: -1, e: 0 },
                hi: CoreDy { m: 1, e: 0 },
            }),
        )
    }

    #[test]
    fn sparse_aliased_mma_gathers_both_halves_and_adds_old_c() {
        let arch = TargetArch::Sm90a;
        let a = [7, 7, 31, 31].map(|id| Reg32 { id });
        let b = [Reg32 { id: 7 }; 2];
        // D[9,5] = 17 + sum((k+1) * (k%8+2)). A and B share %r7
        // but read different lanes. B repeats its first eight values.
        let mut bank = vec![vec![]; 32];
        for i in 0..4 {
            let k = 2 * i as u32;
            bank[4 + i] = vec![None; 32];
            bank[4 + i][7] = Some([number(k + 1), number(k + 2)]);
            bank[4 + i][31] = Some([number(k + 9), number(k + 10)]);
            bank[20 + i] = vec![None; 8];
            bank[20 + i][7] = Some([number(k + 2), number(k + 3)]);
        }
        let c = number(17);
        let r = mma_cell(arch, &bank, 6, 3, &a, &b, c).unwrap();
        assert!(affine::equivalent(r.ideal, number(849).ideal));
        let huge = immediate(0x7f7fffff).unwrap();
        assert!(mma_cell(arch, &bank, 6, 3, &a, &b, huge).is_none());
        assert!(mma_cell(arch, &bank[..31], 6, 3, &a, &b, c).is_none());
        assert!(mma_cell(arch, &bank, 6, 4, &a, &b, c).is_none());
        assert!(mma_cell(arch, &bank, 32, 3, &a, &b, c).is_none());
        let invalid_b = [b[0], Reg32 { id: u32::MAX }];
        assert!(mma_cell(arch, &bank, 6, 3, &a, &invalid_b, c).is_none());
        bank[7][31] = None;
        assert!(mma_cell(arch, &bank, 6, 3, &a, &b, c).is_none());
        bank[7].truncate(31);
        assert!(mma_cell(arch, &bank, 6, 3, &a, &b, c).is_none());
    }

    #[test]
    fn symbolic_mma_pairs_one_row_with_one_strided_column() {
        let a = [3, 6, 9, 1].map(|id| Reg32 { id });
        let b = [8, 2].map(|id| Reg32 { id });
        let mut bank = vec![vec![None; 10]; 32];
        for i in 0..4 {
            let k = [2 * i as u32, 2 * i as u32 + 1];
            bank[4 + i][6] = Some(k.map(|j| symbol(0, 9 * 16 + j)));
            bank[4 + i][1] = Some(k.map(|j| symbol(0, 9 * 16 + j + 8)));
            bank[20 + i][8] = Some(k.map(|j| symbol(1, 8 * j + 5)));
            bank[20 + i][2] = Some(k.map(|j| symbol(1, 8 * (j + 8) + 5)));
        }
        let r = mma_cell(TargetArch::Sm120a, &bank, 6, 3, &a, &b, number(0)).unwrap();
        let expected = affine::Affine {
            variable: Some(Cell {
                buffer: 0,
                index: 9 * 16,
            }),
            run: Run {
                last: 15,
                stride: 1,
                pair: Some((
                    Cell {
                        buffer: 1,
                        index: 5,
                    },
                    8,
                )),
            },
            scale: CoreDy { m: 1, e: 0 },
            bias: CoreDy { m: 0, e: 0 },
        };
        assert!(affine::equivalent(r.ideal, expected));
    }

    #[test]
    fn x4_round_trip_and_repeated_store_registers() {
        let rows: [[Float; 8]; 32] =
            std::array::from_fn(|p| std::array::from_fn(|j| number((8 * p + j) as u32)));
        let regs = [7, 1, 6, 3].map(|id| Reg32 { id });
        let aliases = [regs[1]; 4];
        for trans in [false, true] {
            let mut bank = vec![vec![None; 8]; 32];
            for (lane, cells) in bank.iter_mut().enumerate() {
                for (pos, reg) in regs.iter().enumerate() {
                    cells[reg.id as usize] = Some(x4_load_pair(&rows, trans, lane, pos).unwrap());
                }
            }
            // Anchor the transpose independently of the inverse store.
            let expected = if trans { [225, 233] } else { [204, 205] };
            for (half, value) in bank[6][3].unwrap().into_iter().zip(expected) {
                assert!(affine::equivalent(half.ideal, number(value).ideal));
            }
            for (provider, original) in rows.iter().enumerate() {
                let row = x4_store_row(&bank, &regs, trans, provider).unwrap();
                let alias = x4_store_row(&bank, &aliases, trans, provider).unwrap();
                for col in 0..8 {
                    assert!(affine::equivalent(row[col].ideal, original[col].ideal));
                    assert!(affine::equivalent(
                        alias[col].ideal,
                        rows[8 + provider % 8][col].ideal
                    ));
                }
            }
            assert!(x4_load_pair(&rows, trans, 0, 4).is_none());
            assert!(x4_load_pair(&rows, trans, 32, 0).is_none());
            assert!(x4_load_pair(&rows[..31], trans, 0, 0).is_none());
            assert!(x4_store_row(&bank[..31], &regs, trans, 0).is_none());
            assert!(x4_store_row(&bank, &regs, trans, 32).is_none());
            bank[31][3] = None;
            assert!(x4_store_row(&bank, &regs, trans, 31).is_none());
            bank[31].truncate(3);
            assert!(x4_store_row(&bank, &regs, trans, 31).is_none());
        }
    }

    #[test]
    fn every_mma_term_reads_the_output_row_and_column() {
        let a = [71, 5, 19, 42].map(|id| Reg32 { id });
        let b = [93, 37].map(|id| Reg32 { id });
        for row in 0..16 {
            for col in 0..8 {
                let lane = 4 * (row % 8) + col / 2;
                let dst = 2 * (row / 8) + col % 2;
                for k in 0..16 {
                    let ((la, ra, ha), (lb, rb, hb)) = mma_sources(lane, dst, k, &a, &b);
                    // Decode each selected register's 8x8 block, then its packed lane pair.
                    let (row_base, ka) = match ra {
                        71 => (0, 0),
                        5 => (8, 0),
                        19 => (0, 8),
                        42 => (8, 8),
                        _ => panic!("unknown A register"),
                    };
                    let kb = match rb {
                        93 => 0,
                        37 => 8,
                        _ => panic!("unknown B register"),
                    };
                    assert!(ha < 2 && hb < 2);
                    assert_eq!((row_base + la / 4, ka + 2 * (la % 4) + ha), (row, k));
                    assert_eq!((kb + 2 * (lb % 4) + hb, lb / 4), (k, col));
                }
            }
        }
    }

    #[test]
    fn repeated_ids_preserve_cross_lane_pairing() {
        let a = [7, 7, 31, 31].map(|id| Reg32 { id });
        let b = [Reg32 { id: 7 }; 2];
        // D[9,5] at k=11, then k=2 where both operands name the same register.
        assert_eq!(mma_sources(6, 3, 11, &a, &b), ((5, 31, 1), (21, 7, 1)));
        assert_eq!(mma_sources(6, 3, 2, &a, &b), ((5, 7, 0), (21, 7, 0)));
    }

    #[test]
    fn x4_transposes_within_each_eight_provider_group() {
        for position in 0..4 {
            for row in 0..8 {
                for col in 0..8 {
                    let provider = 8 * position + row;
                    // Flatten the physical matrix in row or column order, two halves per lane.
                    for (trans, index) in [(false, 8 * row + col), (true, 8 * col + row)] {
                        let lane = index / 2;
                        let half = index % 2;
                        assert_eq!(x4_coord(trans, lane, position, half), (provider, col));
                        assert_eq!(x4_slot(trans, provider, col), (lane, position, half));
                    }
                }
            }
        }
    }
}
