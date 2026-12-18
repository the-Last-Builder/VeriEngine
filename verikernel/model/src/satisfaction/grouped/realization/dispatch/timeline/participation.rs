//! A common PC does not imply that an aligned instruction is reached in
//! the same dynamic arm or loop trip. Interleave the actual controlling
//! decisions with the aligned instructions, not with unrelated scalar work.
use super::*;
use crate::operational::*;
use crate::satisfaction::guards::{self, Scope};

verus! {

/// The branch predicate before negation, or the aligned instruction itself.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub struct Decision {
    pub pc: usize,
    pub predicate: Option<bool>,
}

pub open spec fn uniform(x: Local, p: Pred, bit: bool) -> bool {
    let ts = x.group.warp.threads;
    ts.len() == 32 && forall|l: int| 0 <= l < 32 ==> spec_current_p(#[trigger] ts[l], p) == Ok(bit)
}

pub open spec fn next(
    scope: Scope,
    lines: Seq<FlatPtxLine>,
    x: Local,
    prior: Seq<Decision>,
) -> Option<Seq<Decision>> {
    let ts = x.group.warp.threads;
    let pc = ts[0].pc;
    if ts.len() != 32 || pc >= lines.len() || pc > usize::MAX {
        None
    } else {
        match lines[pc as int] {
            FlatPtxLine::BranchIf { pred, .. } if guards::controls(lines, pc as int, scope) => {
                match spec_current_p(ts[0], pred) {
                    Ok(bit) if uniform(x, pred, bit) => Some(
                        prior.push(Decision { pc: pc as usize, predicate: Some(bit) }),
                    ),
                    _ => None,
                }
            },
            FlatPtxLine::Inst { .. } if guards::aligned(lines[pc as int], scope) => Some(
                prior.push(Decision { pc: pc as usize, predicate: None }),
            ),
            _ => Some(prior),
        }
    }
}

pub open spec fn project(scope: Scope, lines: Seq<FlatPtxLine>, path: Seq<Local>) -> Option<
    Seq<Decision>,
>
    decreases path.len(),
{
    if path.len() == 0 {
        Some(seq![])
    } else {
        match project(scope, lines, path.drop_last()) {
            Some(prior) => next(scope, lines, path.last(), prior),
            None => None,
        }
    }
}

/// Comparison uses the ordered sequence, including repeated outcomes at a
/// single PC. Other warpgroups can specialize independently except where a
/// branch also controls a full CTA barrier.
pub open spec fn agreement(scope: Scope, b: Cta, r: run::Trace) -> bool {
    forall|h: int|
        0 <= h < r.paths.len() ==> {
            let path = #[trigger] r.paths[h];
            let seen = project(scope, b.lines, path);
            &&& seen is Some
            &&& seen == project(scope, b.lines, r.paths[guards::leader(scope, h)])
        }
}

pub open spec fn aligned_guards(b: Cta, r: run::Trace) -> bool {
    agreement(Scope::Block, b, r) && agreement(Scope::Warpgroup, b, r)
}

} // verus!
