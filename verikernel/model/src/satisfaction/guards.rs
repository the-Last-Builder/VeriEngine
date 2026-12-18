//! Static control dependence for the structured regions emitted by `spec_lower_body`.
use super::grouped::barrier::warpgroup;
use crate::ir::FlatPtxLine;
use crate::operational::*;
use vstd::prelude::*;

verus! {

pub open spec fn aligned(line: FlatPtxLine) -> bool {
    match line {
        FlatPtxLine::Inst { inst } => warpgroup::collective(inst),
        _ => false,
    }
}

/// The branch immediately before an else label skips the else arm. A loop
/// backedge instead points *before* the exit and cannot extend the region.
pub open spec fn join(lines: Seq<FlatPtxLine>, pc: int) -> int {
    if 0 <= pc < lines.len() && lines[pc] is BranchIf {
        let target = spec_find_label(lines, lines[pc]->BranchIf_target_label);
        if target is Some && pc < target->Some_0 < lines.len() {
            let t = target->Some_0 as int;
            match lines[t - 1] {
                FlatPtxLine::Branch { target_label } => match spec_find_label(lines, target_label) {
                    Some(u) if t < u < lines.len() => u as int,
                    _ => t,
                },
                _ => t,
            }
        } else {
            pc
        }
    } else {
        pc
    }
}

pub open spec fn controls(lines: Seq<FlatPtxLine>, pc: int) -> bool {
    &&& 0 <= pc < lines.len()
    &&& lines[pc] is BranchIf
    &&& exists|i: int| pc < i < lines.len() && i < join(lines, pc) && aligned(#[trigger] lines[i])
}

/// The first aligned instruction after the test suffices even if a nested
/// region contains many more. The length represents an empty suffix of sites.
pub proof fn lemma_nearest(lines: Seq<FlatPtxLine>, pc: int, nearest: int)
    requires
        0 <= pc < nearest <= lines.len(),
        nearest < lines.len() ==> aligned(lines[nearest]),
        forall|i: int| pc < i < nearest ==> !aligned(#[trigger] lines[i]),
    ensures
        controls(lines, pc) == (nearest < join(lines, pc)),
{
    if nearest < join(lines, pc) {
        assert(lines[pc] is BranchIf);
        assert(aligned(lines[nearest]));
    }
}

} // verus!
