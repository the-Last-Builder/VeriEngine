//! Symbolic table snapshots shared by the instruction extractors.
use super::prefetch_sym_file::*;
use verikernel_model::ir::*;
use vstd::prelude::*;

verus! {

/// The scan covers `[lo, pc)`. The state at `pc` has not yet been appended to `sa`.
pub ghost struct PfScanPrefix {
    pub lines: Seq<FlatPtxLine>,
    pub sa: Seq<PfSymFile>,
    pub lo: usize,
    pub pc: usize,
    pub cur: PfSymFile,
}

/// A scan starting at `pc` extends the table and advances `cur` to `next`.
pub ghost struct PfScanStep {
    pub lines: Seq<FlatPtxLine>,
    pub before: Seq<PfSymFile>,
    pub after: Seq<PfSymFile>,
    pub lo: usize,
    pub pc: usize,
    pub cur: PfSymFile,
    pub next: PfSymFile,
}

/// Transfer a checked site to a longer table and a possibly wider instruction range.
pub ghost struct PfSiteExtension {
    pub lines: Seq<FlatPtxLine>,
    pub before: Seq<PfSymFile>,
    pub after: Seq<PfSymFile>,
    pub lo: usize,
    pub old_hi: usize,
    pub hi: usize,
}

} // verus!
