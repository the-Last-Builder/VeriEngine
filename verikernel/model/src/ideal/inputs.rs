//! Total ideal execution before the first store, reciprocal or root. A raw move
//! may carry a nonfinite word. Only an arithmetic use needs finite operands,
//! which follows from the physical scalar step, not an initial register bound.
use super::*;
use crate::hardware::scalar::*;
use crate::machine;
use crate::operational::scalar as op;
use verimath_model::analysis::{self, addition, ring};

verus! {

/// The raw bits and provenance are both retained. An absent override is the
/// exact decoded word when finite. No store has introduced a memory override.
pub open spec fn valid(v: IdealValues) -> bool {
    &&& v.words == Map::<int, Cut>::empty()
    &&& forall|id: u32| #[trigger] v.regs.dom().contains(id) ==> v.regs[id].wf()
}

/// Successful division needs a separate proof that the exact divisor is
/// nonzero. A physical nonzero check alone is not such a proof.
pub open spec fn read_only(line: FlatPtxLine) -> bool {
    match line {
        FlatPtxLine::Inst { inst } => {
            &&& machine::constant_valid(inst)
            &&& !(inst is StGlobalF32 || inst is StGlobalF32AsBf16 || inst is StGlobalU32
                || inst is StReleaseSysGlobalU32 || inst is RcpApproxFtzF32
                || inst is RsqrtApproxFtzF32)
        },
        _ => true,
    }
}

/// A dynamic prefix, not an instruction count. Branches, labels, repeated
/// PCs and overwritten registers use exactly the same physical execution.
pub open spec fn prefix(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    init: ThreadState,
    n: nat,
) -> bool {
    forall|k: nat|
        k < n ==> {
            let s = #[trigger] spec_trace_state_after(lines, ctx, init, k);
            &&& spec_is_next(lines, ctx, s)
            &&& read_only(lines[s.pc as int])
        }
}

} // verus!
