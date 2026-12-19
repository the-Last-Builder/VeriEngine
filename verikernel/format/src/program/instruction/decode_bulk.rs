//! Memory, bulk transfer, barrier, and tensor-core decoders for `KernelProgram` v1.
use super::super::operands::*;
use super::*;
use crate::wire::*;
use std::sync::Arc;
use verikernel_model::ir::*;
use verikernel_model::machine::*;
use vstd::prelude::*;

verus! {

pub(super) fn get_memory(op: u8, s: &[u8]) -> (r: Result<(KernelInst, &[u8]), WireError>)
    requires
        33 <= op <= 38,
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
    match op {
        33 => {
            let (dst_f, s) = get_word(s)?;
            let (addr_rd, s) = get_word(s)?;
            Ok(
                (
                    KernelInst::LdGlobalF32 {
                        dst_f: RegF32 { id: dst_f },
                        addr_rd: Reg64 { id: addr_rd },
                    },
                    s,
                ),
            )
        },
        34 => {
            let (addr_rd, s) = get_word(s)?;
            let (val_f, s) = get_word(s)?;
            Ok(
                (
                    KernelInst::StGlobalF32 {
                        addr_rd: Reg64 { id: addr_rd },
                        val_f: RegF32 { id: val_f },
                    },
                    s,
                ),
            )
        },
        35 => {
            let (dst_f, s) = get_word(s)?;
            let (tmp_h, s) = get_word(s)?;
            let (addr_rd, s) = get_word(s)?;
            Ok(
                (
                    KernelInst::LdGlobalBf16ToF32 {
                        dst_f: RegF32 { id: dst_f },
                        tmp_h: Reg16 { id: tmp_h },
                        addr_rd: Reg64 { id: addr_rd },
                    },
                    s,
                ),
            )
        },
        36 => {
            let (addr_rd, s) = get_word(s)?;
            let (tmp_h, s) = get_word(s)?;
            let (val_f, s) = get_word(s)?;
            Ok(
                (
                    KernelInst::StGlobalF32AsBf16 {
                        addr_rd: Reg64 { id: addr_rd },
                        tmp_h: Reg16 { id: tmp_h },
                        val_f: RegF32 { id: val_f },
                    },
                    s,
                ),
            )
        },
        37 => {
            let (dst_r4, s) = get_r4(s)?;
            let (addr_r, s) = get_word(s)?;
            let (trans, s) = get_flag(s)?;
            Ok((KernelInst::LdMatrixX4B16 { dst_r4, addr_r: Reg32 { id: addr_r }, trans }, s))
        },
        _ => {
            let (addr_r, s) = get_word(s)?;
            let (vals_r4, s) = get_r4(s)?;
            let (trans, s) = get_flag(s)?;
            Ok((KernelInst::StMatrixX4B16 { addr_r: Reg32 { id: addr_r }, vals_r4, trans }, s))
        },
    }
}

pub(super) fn get_bulk(op: u8, s: &[u8]) -> (r: Result<(KernelInst, &[u8]), WireError>)
    requires
        39 <= op <= 44,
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
    match op {
        39 => {
            let (map_id, s) = get_word(s)?;
            let (desc_rd, s) = get_word(s)?;
            let (dst_smem, s) = get_word(s)?;
            let (coords, s) = get_regs(s)?;
            let (mbar, s) = get_mbar(s)?;
            Ok(
                (
                    KernelInst::TmaLoadG2S {
                        map_id,
                        desc_rd: Reg64 { id: desc_rd },
                        dst_smem: Reg32 { id: dst_smem },
                        coords: Arc::new(coords),
                        mbar,
                    },
                    s,
                ),
            )
        },
        40 => {
            let (map_id, s) = get_word(s)?;
            let (desc_rd, s) = get_word(s)?;
            let (coords, s) = get_regs(s)?;
            let (src_smem, s) = get_word(s)?;
            Ok(
                (
                    KernelInst::TmaStoreS2G {
                        map_id,
                        desc_rd: Reg64 { id: desc_rd },
                        coords: Arc::new(coords),
                        src_smem: Reg32 { id: src_smem },
                    },
                    s,
                ),
            )
        },
        41 => { Ok((KernelInst::BulkCommitGroup, s)) },
        42 => {
            let (max_pending, s) = get_word(s)?;
            let (read_only, s) = get_flag(s)?;
            Ok((KernelInst::BulkWaitGroup { max_pending, read_only }, s))
        },
        43 => { Ok((KernelInst::FenceProxyAsyncSharedCta, s)) },
        _ => { Ok((KernelInst::BarSync, s)) },
    }
}

pub(super) fn get_barrier(op: u8, s: &[u8]) -> (r: Result<(KernelInst, &[u8]), WireError>)
    requires
        45 <= op <= 50,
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
    match op {
        45 => {
            let (target, s) = get_mbar(s)?;
            let (expected_arrivals, s) = get_word(s)?;
            Ok((KernelInst::MbarrierInit { target, expected_arrivals }, s))
        },
        46 => { Ok((KernelInst::FenceMbarrierInitReleaseCluster, s)) },
        47 => {
            let (target, s) = get_mbar(s)?;
            let (tx_bytes, s) = get_word(s)?;
            Ok((KernelInst::MbarrierArriveExpectTx { target, tx_bytes }, s))
        },
        48 => {
            let (target, s) = get_mbar(s)?;
            Ok((KernelInst::MbarrierArrive { target }, s))
        },
        49 => {
            let (target, s) = get_mbar(s)?;
            let (parity, s) = get_parity(s)?;
            let (pred, s) = get_word(s)?;
            Ok((KernelInst::MbarrierWaitParity { target, parity, pred: Pred { id: pred } }, s))
        },
        _ => {
            let (regs, s) = get_word(s)?;
            let (is_inc, s) = get_flag(s)?;
            Ok((KernelInst::SetMaxNReg { regs, is_inc }, s))
        },
    }
}

pub(super) fn get_matrix(op: u8, s: &[u8]) -> (r: Result<(KernelInst, &[u8]), WireError>)
    requires
        51 <= op <= 56,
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
    match op {
        51 => {
            let (d_f4, s) = get_f4(s)?;
            let (a_r4, s) = get_r4(s)?;
            let (b_r2, s) = get_r2(s)?;
            let (c_f4, s) = get_f4(s)?;
            Ok((KernelInst::MmaSyncBf16M16N8K16 { d_f4, a_r4, b_r2, c_f4 }, s))
        },
        52 => { Ok((KernelInst::WgmmaFence, s)) },
        53 => {
            let (d_regs, s) = get_floats(s)?;
            let (desc_a, s) = get_word(s)?;
            let (desc_b, s) = get_word(s)?;
            let (n_dim, s) = get_word(s)?;
            let (scale_d, s) = get_flag(s)?;
            let (trans_a, s) = get_flag(s)?;
            let (trans_b, s) = get_flag(s)?;
            Ok(
                (
                    KernelInst::WgmmaMmaAsyncSsBf16 {
                        d_regs: Arc::new(d_regs),
                        desc_a: Reg64 { id: desc_a },
                        desc_b: Reg64 { id: desc_b },
                        n_dim,
                        scale_d,
                        trans_a,
                        trans_b,
                    },
                    s,
                ),
            )
        },
        54 => {
            let (d_regs, s) = get_floats(s)?;
            let (a_r4, s) = get_r4(s)?;
            let (desc_b, s) = get_word(s)?;
            let (n_dim, s) = get_word(s)?;
            let (scale_d, s) = get_flag(s)?;
            let (trans_b, s) = get_flag(s)?;
            Ok(
                (
                    KernelInst::WgmmaMmaAsyncRsBf16 {
                        d_regs: Arc::new(d_regs),
                        a_r4,
                        desc_b: Reg64 { id: desc_b },
                        n_dim,
                        scale_d,
                        trans_b,
                    },
                    s,
                ),
            )
        },
        55 => { Ok((KernelInst::WgmmaCommitGroup, s)) },
        _ => {
            let (max_pending, s) = get_word(s)?;
            Ok((KernelInst::WgmmaWaitGroup { max_pending }, s))
        },
    }
}

} // verus!
