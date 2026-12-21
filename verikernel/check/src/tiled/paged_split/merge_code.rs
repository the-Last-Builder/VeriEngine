//! Both channels are rescaled relative to the larger of the two maxima.
use crate::tiled::tail_gemm::{grid::*, op::*};
verus! {

#[verifier::opaque]
pub open spec fn bases(ls: Seq<FlatPtxLine>) -> bool {
    &&& Op::Pointer(0, 0).at(ls, 5)
    &&& Op::Pointer(1, 1).at(ls, 6)
    &&& Op::Pointer(2, 2).at(ls, 7)
    &&& Op::Pointer(3, 3).at(ls, 8)
}

#[verifier::opaque]
pub open spec fn offsets(ls: Seq<FlatPtxLine>) -> bool {
    &&& Op::Stride(5, 3, 4, 2).at(ls, 9)
    &&& Op::Mad(5, 5, 0, 1).at(ls, 10)
    &&& Op::Stride(6, 0, 8, 5).at(ls, 11)
    &&& Op::Stride(7, 5, 128, 4).at(ls, 12)
    &&& Op::Stride(8, 6, 128, 4).at(ls, 13)
}

#[verifier::opaque]
pub open spec fn loads(ls: Seq<FlatPtxLine>) -> bool {
    &&& Op::Wide(4, 5, 4).at(ls, 14)
    &&& Op::AddPtr(4, 1, 4).at(ls, 15)
    &&& Op::Read(0, 4).at(ls, 16)
    &&& Op::Wide(5, 6, 4).at(ls, 17)
    &&& Op::AddPtr(5, 1, 5).at(ls, 18)
    &&& Op::Read(1, 5).at(ls, 19)
    &&& Op::Wide(6, 7, 4).at(ls, 20)
    &&& Op::AddPtr(6, 0, 6).at(ls, 21)
    &&& Op::Read(2, 6).at(ls, 22)
    &&& Op::Wide(7, 8, 4).at(ls, 23)
    &&& Op::AddPtr(7, 0, 7).at(ls, 24)
    &&& Op::Read(3, 7).at(ls, 25)
    &&& Op::Wide(8, 5, 4).at(ls, 26)
    &&& Op::AddPtr(8, 2, 8).at(ls, 27)
    &&& Op::Read(4, 8).at(ls, 28)
    &&& Op::Wide(9, 6, 4).at(ls, 29)
    &&& Op::AddPtr(9, 2, 9).at(ls, 30)
    &&& Op::Read(5, 9).at(ls, 31)
}

#[verifier::opaque]
pub open spec fn factors_code(ls: Seq<FlatPtxLine>) -> bool {
    &&& Op::Max(6, 0, 1).at(ls, 32)
    &&& Op::Diff(7, 0, 6).at(ls, 33)
    &&& Op::Log2E(7, 7).at(ls, 34)
    &&& Op::Exp2(7, 7).at(ls, 35)
    &&& Op::Diff(8, 1, 6).at(ls, 36)
    &&& Op::Log2E(8, 8).at(ls, 37)
    &&& Op::Exp2(8, 8).at(ls, 38)
}

#[verifier::opaque]
pub open spec fn sums(ls: Seq<FlatPtxLine>) -> bool {
    &&& Op::Product(2, 7, 2).at(ls, 39)
    &&& Op::Product(3, 8, 3).at(ls, 40)
    &&& Op::Plus(2, 2, 3).at(ls, 41)
    &&& Op::Product(4, 7, 4).at(ls, 42)
    &&& Op::Product(5, 8, 5).at(ls, 43)
    &&& Op::Plus(4, 4, 5).at(ls, 44)
}

#[verifier::opaque]
pub open spec fn normalize_code(ls: Seq<FlatPtxLine>) -> bool {
    &&& Op::Rcp(4, 4).at(ls, 45)
    &&& Op::Product(2, 2, 4).at(ls, 46)
    &&& Op::Wide(10, 7, 4).at(ls, 47)
    &&& Op::AddPtr(10, 3, 10).at(ls, 48)
    &&& Op::Write(10, 2).at(ls, 49)
    &&& Op::Return.at(ls, 50)
}

pub open spec fn combine(ls: Seq<FlatPtxLine>) -> bool {
    &&& bases(ls)
    &&& offsets(ls)
    &&& loads(ls)
    &&& factors_code(ls)
    &&& sums(ls)
    &&& normalize_code(ls)
}

pub(super) fn check_combine(ls: &[FlatPtxLine]) -> (ok: bool)
    ensures
        ok ==> combine(ls@),
{
    proof {
        reveal(bases);
        reveal(offsets);
        reveal(loads);
        reveal(factors_code);
        reveal(sums);
        reveal(normalize_code);
    }
    Op::Pointer(0, 0).matches(ls, 5) && Op::Pointer(1, 1).matches(ls, 6) && Op::Pointer(
        2,
        2,
    ).matches(ls, 7) && Op::Pointer(3, 3).matches(ls, 8) && Op::Stride(5, 3, 4, 2).matches(ls, 9)
        && Op::Mad(5, 5, 0, 1).matches(ls, 10) && Op::Stride(6, 0, 8, 5).matches(ls, 11)
        && Op::Stride(7, 5, 128, 4).matches(ls, 12) && Op::Stride(8, 6, 128, 4).matches(ls, 13)
        && Op::Wide(4, 5, 4).matches(ls, 14) && Op::AddPtr(4, 1, 4).matches(ls, 15) && Op::Read(
        0,
        4,
    ).matches(ls, 16) && Op::Wide(5, 6, 4).matches(ls, 17) && Op::AddPtr(5, 1, 5).matches(ls, 18)
        && Op::Read(1, 5).matches(ls, 19) && Op::Wide(6, 7, 4).matches(ls, 20) && Op::AddPtr(
        6,
        0,
        6,
    ).matches(ls, 21) && Op::Read(2, 6).matches(ls, 22) && Op::Wide(7, 8, 4).matches(ls, 23)
        && Op::AddPtr(7, 0, 7).matches(ls, 24) && Op::Read(3, 7).matches(ls, 25) && Op::Wide(
        8,
        5,
        4,
    ).matches(ls, 26) && Op::AddPtr(8, 2, 8).matches(ls, 27) && Op::Read(4, 8).matches(ls, 28)
        && Op::Wide(9, 6, 4).matches(ls, 29) && Op::AddPtr(9, 2, 9).matches(ls, 30) && Op::Read(
        5,
        9,
    ).matches(ls, 31) && Op::Max(6, 0, 1).matches(ls, 32) && Op::Diff(7, 0, 6).matches(ls, 33)
        && Op::Log2E(7, 7).matches(ls, 34) && Op::Exp2(7, 7).matches(ls, 35) && Op::Diff(
        8,
        1,
        6,
    ).matches(ls, 36) && Op::Log2E(8, 8).matches(ls, 37) && Op::Exp2(8, 8).matches(ls, 38)
        && Op::Product(2, 7, 2).matches(ls, 39) && Op::Product(3, 8, 3).matches(ls, 40) && Op::Plus(
        2,
        2,
        3,
    ).matches(ls, 41) && Op::Product(4, 7, 4).matches(ls, 42) && Op::Product(5, 8, 5).matches(
        ls,
        43,
    ) && Op::Plus(4, 4, 5).matches(ls, 44) && Op::Rcp(4, 4).matches(ls, 45) && Op::Product(
        2,
        2,
        4,
    ).matches(ls, 46) && Op::Wide(10, 7, 4).matches(ls, 47) && Op::AddPtr(10, 3, 10).matches(ls, 48)
        && Op::Write(10, 2).matches(ls, 49) && Op::Return.matches(ls, 50)
}

} // verus!
