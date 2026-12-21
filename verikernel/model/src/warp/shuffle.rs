//! One full-warp `shfl.sync.bfly.b32` on F32 registers. The caller must establish
//! that these are the 32 live participants in physical lane order at the same
//! dynamic instruction. Equal PCs alone prove neither participation nor convergence.
//! This transition supplies no scheduling, memory visibility or progress guarantee.
use super::*;
use crate::ideal::*;
use verimath_model::analysis::Cut;
use verimath_model::opspec::Storage;

verus! {

pub open spec fn shuffle_peer(lane: int, offset: u32) -> int
    recommends
        0 <= lane < 32,
        offset < 32,
{
    ((lane as u32) ^ offset) as int
}

pub open spec fn supported(inst: KernelInst) -> bool {
    match inst {
        KernelInst::ShflSyncBflyF32 { offset, clamp, membermask, .. } => {
            offset < 32 && clamp == 31 && membermask == u32::MAX
        },
        _ => false,
    }
}

/// Check the actual fetch and every bank before projecting any source word.
/// A destination need not be initialized unless it is also the source.
pub open spec fn shuffle_ready(lines: Seq<FlatPtxLine>, pre: Seq<ThreadState>) -> bool {
    &&& warp_ready(lines, pre)
    &&& match lines[pre[0].pc as int] {
        FlatPtxLine::Inst { inst: KernelInst::ShflSyncBflyF32 { dst_f, src_f, .. } } => {
            &&& supported(lines[pre[0].pc as int]->Inst_inst)
            &&& forall|l: int|
                0 <= l < 32 ==> {
                    &&& dst_f.id < #[trigger] pre[l].f.len()
                    &&& spec_current_f(pre[l], src_f) is Ok
                }
        },
        _ => false,
    }
}

/// `None` means this step is unavailable, not a partial write or a scalar fallback.
/// All reads use `pre`, including both sides of an in-place exchange.
pub open spec fn shuffle_step(lines: Seq<FlatPtxLine>, pre: Seq<ThreadState>) -> Option<
    Seq<ThreadState>,
> {
    if !shuffle_ready(lines, pre) {
        None
    } else {
        let inst = lines[pre[0].pc as int]->Inst_inst;
        let src = inst->ShflSyncBflyF32_src_f;
        let dst = inst->ShflSyncBflyF32_dst_f;
        let offset = inst->ShflSyncBflyF32_offset;
        Some(
            Seq::new(
                32,
                |l: int|
                    {
                        let bits = spec_current_f(pre[shuffle_peer(l, offset)], src)->Ok_0;
                        spec_with_pc(spec_set_f(pre[l], dst.id, bits), pre[l].pc + 1)
                    },
            ),
        )
    }
}

/// As for `MovF32`, transport the override itself, not a decoded substitute.
/// An absent peer override clears the destination. Nonfinite words may move,
/// but `ideal_reg` cannot read a real from them, even with an override.
pub open spec fn ideal_shuffle_step(
    lines: Seq<FlatPtxLine>,
    pre: Seq<ThreadState>,
    v: Seq<IdealValues>,
) -> Option<Seq<IdealValues>> {
    if !(shuffle_step(lines, pre) is Some) || v.len() != 32 {
        None
    } else {
        let inst = lines[pre[0].pc as int]->Inst_inst;
        let src = inst->ShflSyncBflyF32_src_f;
        let dst = inst->ShflSyncBflyF32_dst_f;
        let offset = inst->ShflSyncBflyF32_offset;
        Some(
            Seq::new(
                32,
                |l: int|
                    {
                        let peer = shuffle_peer(l, offset);
                        write_ideal_reg(v[l], dst, v[peer].regs.get(src.id))
                    },
            ),
        )
    }
}

} // verus!
