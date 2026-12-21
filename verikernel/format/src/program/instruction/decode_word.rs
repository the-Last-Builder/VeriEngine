//! Reciprocal square root and integer word transfer decoders for `KernelProgram` v1.
use super::*;
use crate::wire::*;
use verikernel_model::ir::*;
use verikernel_model::machine::*;
use vstd::prelude::*;

verus! {

pub(super) fn get_word_access(op: u8, s: &[u8]) -> (r: Result<(KernelInst, &[u8]), WireError>)
    requires
        57 <= op <= 62,
    ensures
        r is Ok ==> valid_inst(r->Ok_0.0) && inst_parts(r->Ok_0.0, r->Ok_0.1@) == (op, s@),
        forall|v: KernelInst, t: Seq<u8>|
            valid_inst(v) && #[trigger] inst_parts(v, t) == (op, s@) ==> r is Ok && spec_inst_value(
                v,
            ) == spec_inst_value(r->Ok_0.0) && r->Ok_0.1@ == t,
{
    proof {
        reveal(inst_parts);
    }
    let (a, s) = get_word(s)?;
    let (b, s) = get_word(s)?;
    let inst = match op {
        57 => KernelInst::RsqrtApproxFtzF32 { dst_f: RegF32 { id: a }, src_f: RegF32 { id: b } },
        58 => KernelInst::LdGlobalU32 { dst_r: Reg32 { id: a }, addr_rd: Reg64 { id: b } },
        59 => KernelInst::StGlobalU32 { addr_rd: Reg64 { id: a }, val_r: Reg32 { id: b } },
        60 => KernelInst::LdGlobalU64 { dst_rd: Reg64 { id: a }, addr_rd: Reg64 { id: b } },
        61 => KernelInst::LdAcquireSysGlobalU32 {
            dst_r: Reg32 { id: a },
            addr_rd: Reg64 { id: b },
        },
        _ => KernelInst::StReleaseSysGlobalU32 { addr_rd: Reg64 { id: a }, val_r: Reg32 { id: b } },
    };
    Ok((inst, s))
}

} // verus!
