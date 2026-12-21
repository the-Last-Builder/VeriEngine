//! Only a single CTA owns a (split, batch, head, query) slice.
use super::domain::*;
use super::merge_code::*;
use super::passes::*;
use super::program::*;
use crate::tiled::tail_gemm::grid::*;

verus! {

impl Stage {
    pub open spec fn z(self) -> int {
        if self is Parts {
            4int
        } else {
            2int
        }
    }

    pub open spec fn width(self) -> u32 {
        if self is Parts {
            2048u32
        } else {
            4096u32
        }
    }

    pub open spec fn launch(self, l: &CoreLaunch) -> bool {
        &&& !(self is Reference)
        &&& l.block[0] == 128 && l.block[1] == 1 && l.block[2] == 1
        &&& l.grid[0] == (DimExpr::Dim { dim_id: 0 })
        &&& l.grid[1] == (DimExpr::Const { val: 4 })
        &&& l.grid[2] == (DimExpr::Const { val: self.z() as u64 })
    }

    pub open spec fn room(self, p: &KernelProgram) -> bool {
        if self is Merge {
            p.reg_r_count >= 9 && p.reg_rd_count >= 11 && p.reg_f_count >= 9
        } else {
            p.reg_p_count >= 6 && p.reg_r_count >= 22 && p.reg_rd_count >= 20 && p.reg_f_count >= 12
                && p.reg_h_count >= 1 && (self is Parts ==> p.reg_p_count >= 7 && p.reg_rd_count
                >= 24)
        }
    }

    #[verifier::opaque]
    pub open spec fn code(self, ls: Seq<FlatPtxLine>) -> bool {
        &&& start(ls, self.count() as u32)
        &&& if self is Merge {
            combine(ls) && ls.len() == 51
        } else {
            &&& common(ls, self.width())
            &&& pass(ls, pass_at(false), 35)
            &&& revisit(ls)
            &&& pass(ls, pass_at(true), 74)
            &&& weighted(ls)
            &&& if self is Parts {
                split_stores(ls) && ls.len() == 133
            } else {
                quotient(ls) && ls.len() == 124
            }
        }
    }

    pub(super) fn matches(self, l: &CoreLaunch, p: &KernelProgram, ls: &[FlatPtxLine]) -> (ok: bool)
        ensures
            ok ==> self.launch(l) && self.room(p) && self.code(ls@),
    {
        proof {
            reveal(Stage::code);
        }
        let split = matches!(self,Stage::Parts);
        let DimExpr::Const { val: z } = l.grid[2] else {
            return false;
        };
        if matches!(self,Stage::Reference) || l.block[0] != 128 || l.block[1] != 1 || l.block[2]
            != 1 || !matches!(l.grid[0],DimExpr::Dim{dim_id:0})
            || !matches!(l.grid[1],DimExpr::Const{val:4}) || z != if split {
            4
        } else {
            2
        } {
            return false;
        }
        if matches!(self,Stage::Merge) {
            return p.reg_r_count >= 9 && p.reg_rd_count >= 11 && p.reg_f_count >= 9 && ls.len()
                == 51 && check_start(ls, 4) && check_combine(ls);
        }
        p.reg_p_count >= 6 && p.reg_r_count >= 22 && p.reg_rd_count >= 20 && p.reg_f_count >= 12
            && p.reg_h_count >= 1 && check_start(
            ls,
            if split {
                8
            } else {
                6
            },
        ) && check_common(
            ls,
            if split {
                2048
            } else {
                4096
            },
        ) && check_pass(ls, pass_registers(false), 35) && check_revisit(ls) && check_pass(
            ls,
            pass_registers(true),
            74,
        ) && check_weighted(ls) && if split {
            p.reg_p_count >= 7 && p.reg_rd_count >= 24 && ls.len() == 133 && check_split_stores(ls)
        } else {
            ls.len() == 124 && check_quotient(ls)
        }
    }
}

} // verus!
