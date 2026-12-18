//! Warp-local routing only. The caller supplies the participating lanes' snapshot
//! and checks register availability and shared row addresses separately.
use verikernel_model::fragments::*;
use verikernel_model::ir::Reg32;
use verikernel_model::warp::matrix::*;
use vstd::prelude::*;

verus! {

/// A and B sources for term `k` of an m16n8k16 output. `dst` is the D operand
/// position, not its register ID. Each source is (lane, register ID, low/high half).
pub fn mma_sources(lane: usize, dst: usize, k: usize, a: &[Reg32; 4], b: &[Reg32; 2]) -> (sources: (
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

/// Route a packed x4 operand half to (address-provider lane, b16 column).
pub fn x4_coord(trans: bool, lane: usize, position: usize, half: usize) -> (cell: (usize, usize))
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
pub fn x4_slot(trans: bool, provider: usize, col: usize) -> (slot: (usize, usize, usize))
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

} // verus!
#[cfg(test)]
mod tests {
    use super::*;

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
