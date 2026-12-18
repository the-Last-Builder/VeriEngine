//! One K-major, non-swizzled BF16 WGMMA multiplicand, not an instruction step.
//! PTX ISA §9.7.17.5.1.2, Canonical Layouts and Matrix Descriptor Format:
//! https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#asynchronous-warpgroup-level-matrix-shared-memory-layout-matrix-descriptor
//! The instruction selects K-major (transpose immediate zero), the actual R64
//! operand and the extent: 64 M lines for A, N lines for B. Use the binding's
//! absolute shared range, not a region ID or an address reduced modulo 2^18.
use super::matrix::SharedRange;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

pub mod issue;
pub mod operands;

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

pub proof fn lemma_encode(d: Descriptor)
    requires
        legal(d),
    ensures
        0 <= encode(d) < 18446744073709551616,
        decode(encode(d)) == Some(d),
{
    let word = encode(d);
    let a = d.start as int / 16;
    let l = d.leading as int / 16;
    let s = d.stride as int / 16;
    // Supply the quotient and remainder explicitly at each field boundary.
    lemma_fundamental_div_mod_converse(word, 16384, 4 * l + 262144 * s, a);
    lemma_fundamental_div_mod_converse(word, 65536, l + 65536 * s, a);
    lemma_fundamental_div_mod_converse(l + 65536 * s, 16384, 4 * s, l);
    lemma_fundamental_div_mod_converse(word, 4294967296, s, a + 65536 * l);
    lemma_fundamental_div_mod_converse(s, 16384, 0, s);
}

pub proof fn lemma_decode(word: int, d: Descriptor)
    requires
        decode(word) == Some(d),
    ensures
        legal(d),
        0 <= word < 18446744073709551616,
        encode(d) == word,
        forall|other: Descriptor| legal(other) && #[trigger] encode(other) == word ==> other == d,
{
    lemma_encode(d);
    assert forall|other: Descriptor| legal(other) && #[trigger] encode(other) == word implies other
        == d by {
        lemma_encode(other);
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

pub proof fn lemma_row(word: int, range: SharedRange, rows: int, line: int, k: int, a: int)
    requires
        row(word, range, rows, line, k) == Some(a),
    ensures
        coordinate(rows, line, k),
        representable(range),
        decode(word) is Some,
        ({
            let d = decode(word)->Some_0;
            &&& legal(d) && encode(d) == word
            &&& range.base <= d.start <= a && a == row_address(d, line, k)
        }),
        a % 16 == 0 && range.base <= a && a + 16 <= range.base + range.bytes <= 262144,
        ({
            let h = a + 2 * (k % 8);
            &&& h % 2 == 0 && a <= h && h + 2 <= a + 16
            &&& range.base <= h && h + 2 <= range.base + range.bytes
        }),
{
    let d = decode(word)->Some_0;
    let s = line / 8;
    let l = k / 8;
    assert(s * d.stride >= 0 && l * d.leading >= 0) by (nonlinear_arith)
        requires
            s >= 0,
            l >= 0,
    ;
    assert(s * d.stride == 16 * (s * (d.stride / 16))) by (nonlinear_arith)
        requires
            d.stride == 16 * (d.stride / 16),
    ;
    assert(l * d.leading == 16 * (l * (d.leading / 16))) by (nonlinear_arith)
        requires
            d.leading == 16 * (d.leading / 16),
    ;
}

/// Two dense orders: consecutive 8x2 cores or two consecutive K planes.
pub open spec fn dense(d: Descriptor, rows: int) -> bool {
    legal(d) && ((d.leading == 128 && d.stride == 256) || (d.leading == 16 * rows && d.stride
        == 128))
}

proof fn dense_offset(d: Descriptor, rows: int, line: int, k: int)
    requires
        dense(d, rows),
        coordinate(rows, line, k),
    ensures
        ({
            let a = row_address(d, line, k);
            &&& d.start <= a && a + 16 <= d.start + 32 * rows
            &&& a == d.start + if d.stride == 128 {
                16 * line + if k < 8 {
                    0
                } else {
                    16 * rows
                }
            } else {
                256 * (line / 8) + 16 * (line % 8) + 128 * (k / 8)
            }
        }),
{
    let group = line / 8;
    let column = k / 8;
    assert(8 * group + 8 <= rows);
    assert(group * d.stride + column * d.leading == if d.stride == 128 {
        128 * group + if column == 0 {
            0
        } else {
            16 * rows
        }
    } else {
        256 * group + 128 * column
    }) by (nonlinear_arith)
        requires
            0 <= column <= 1,
            d.stride == 128 && d.leading == 16 * rows || d.stride == 256 && d.leading == 128,
    ;
}

/// A dense, fully contained tile supplies every coordinate. Distinct row
/// requests cannot overlap; even within a row distinct BF16 keys are disjoint.
pub proof fn lemma_dense(
    d: Descriptor,
    range: SharedRange,
    rows: int,
    line: int,
    k: int,
    other_line: int,
    other_k: int,
)
    requires
        dense(d, rows),
        coordinate(rows, line, k),
        coordinate(rows, other_line, other_k),
        representable(range),
        range.base <= d.start,
        d.start + 32 * rows <= range.base + range.bytes,
    ensures
        ({
            let a = row_address(d, line, k);
            let b = row_address(d, other_line, other_k);
            let x = a + 2 * (k % 8);
            let y = b + 2 * (other_k % 8);
            &&& row(encode(d), range, rows, line, k) == Some(a)
            &&& row(encode(d), range, rows, other_line, other_k) == Some(b)
            &&& (line != other_line || k / 8 != other_k / 8) ==> a + 16 <= b || b + 16 <= a
            &&& (line != other_line || k != other_k) ==> x + 2 <= y || y + 2 <= x
        }),
{
    lemma_encode(d);
    dense_offset(d, rows, line, k);
    dense_offset(d, rows, other_line, other_k);
}

} // verus!
