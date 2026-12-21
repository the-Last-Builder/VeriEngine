//! Verified pure-line scanners stopping at `TmaLoadG2S` or `MbarrierArriveExpectTx`,
//! shared by `prefetch_extract_pro` and `prefetch_extract_loop`.
use super::prefetch_plan_valid::*;
use super::prefetch_sym_eval::*;
use super::prefetch_sym_file::*;
use super::prefetch_sym_step::*;
use super::prefetch_sym_step_u64::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use vstd::prelude::*;

verus! {

/// Verified structural equality for `MbarTarget`.
pub(super) fn eq_mbar_target(a: MbarTarget, b: MbarTarget) -> (ok: bool)
    ensures
        ok == (a == b),
{
    match (a, b) {
        (MbarTarget::StaticRegion { region_id: x }, MbarTarget::StaticRegion { region_id: y }) => {
            x == y
        },
        (MbarTarget::AddrReg { addr: x }, MbarTarget::AddrReg { addr: y }) => x.id == y.id,
        _ => false,
    }
}

type PfTmaLoad = (usize, u32, Reg64, Reg32, Reg32, Reg32, MbarTarget, PfSymFile);

/// Step pure lines inside `[start, lim)` until the first `TmaLoadG2S`.
pub(super) fn pf_step_until_tma_load(
    p: &KernelProgram,
    l: &CoreLaunch,
    env: &PfSymEnv,
    lines: &Vec<FlatPtxLine>,
    sym_at: &mut Vec<PfSymFile>,
    cur_in: PfSymFile,
    start: usize,
    lim: usize,
) -> (out: Option<PfTmaLoad>)
    requires
        start < lim <= lines@.len(),
        old(sym_at)@.len() == start,
        pf_sym_dims_ok(cur_in, p),
    ensures
        out is Some ==> {
            let (tpc, mid, drd, dst, c0, c1, mbar, cur_t) = out->Some_0;
            let sa = final(sym_at)@;
            &&& start <= tpc < lim
            &&& sa.len() == tpc
            &&& pf_sym_dims_ok(cur_t, p)
            &&& (forall|k: int| 0 <= k < start ==> sa[k] == old(sym_at)@[k])
            &&& (forall|k: int| start <= k < tpc ==> pf_sym_dims_ok(#[trigger] sa[k], p))
            &&& (start < tpc ==> sa[start as int] == cur_in)
            &&& (start == tpc ==> cur_t == cur_in)
            &&& (forall|q: int|
                start <= q < tpc ==> pf_pure_line_ok(
                    l,
                    *env,
                    #[trigger] lines@[q],
                    sa[q],
                    if q + 1 == tpc {
                        cur_t
                    } else {
                        sa[q + 1]
                    },
                ))
            &&& (lines@[tpc as int] matches FlatPtxLine::Inst {
                inst: KernelInst::TmaLoadG2S { map_id, desc_rd, dst_smem, coords, mbar: mb },
            } && map_id == mid && desc_rd == drd && dst_smem == dst && coords@ == seq![c0, c1] && mb
                == mbar)
        },
{
    let mut pc = start;
    let mut cur = cur_in;
    while pc < lim
        invariant
            start <= pc <= lim <= lines@.len(),
            sym_at@.len() == pc,
            pf_sym_dims_ok(cur, p),
            forall|k: int| 0 <= k < start ==> sym_at@[k] == old(sym_at)@[k],
            forall|k: int| start <= k < pc ==> pf_sym_dims_ok(#[trigger] sym_at@[k], p),
            start < pc ==> sym_at@[start as int] == cur_in,
            start == pc ==> cur == cur_in,
            forall|q: int|
                start <= q < pc ==> pf_pure_line_ok(
                    l,
                    *env,
                    #[trigger] lines@[q],
                    sym_at@[q],
                    if q + 1 == pc {
                        cur
                    } else {
                        sym_at@[q + 1]
                    },
                ),
        decreases lim - pc,
    {
        if let FlatPtxLine::Inst {
            inst: KernelInst::TmaLoadG2S { map_id, desc_rd, dst_smem, ref coords, mbar },
        } = lines[pc] {
            if coords.len() != 2 {
                return None;
            }
            let c0 = coords[0];
            let c1 = coords[1];
            proof {
                assert(coords@ =~= seq![c0, c1]);
            }
            return Some((pc, map_id, desc_rd, dst_smem, c0, c1, mbar, cur));
        }
        let next = pf_step_pure_line(&cur, &lines[pc], l, env)?;
        proof {
            reveal(pf_pure_line_ok);
        }
        sym_at.push(cur);
        cur = next;
        pc += 1;
    }
    None
}

/// Step pure lines inside `[start, lim)` until the first `MbarrierArriveExpectTx`.
pub(super) fn pf_step_until_expect_tx(
    p: &KernelProgram,
    l: &CoreLaunch,
    env: &PfSymEnv,
    lines: &Vec<FlatPtxLine>,
    sym_at: &mut Vec<PfSymFile>,
    cur_in: PfSymFile,
    start: usize,
    lim: usize,
) -> (out: Option<(usize, MbarTarget, u32, PfSymFile)>)
    requires
        start < lim <= lines@.len(),
        old(sym_at)@.len() == start,
        pf_sym_dims_ok(cur_in, p),
    ensures
        out is Some ==> {
            let (epc, tgt, tx, cur_e) = out->Some_0;
            let sa = final(sym_at)@;
            &&& start <= epc < lim
            &&& sa.len() == epc
            &&& pf_sym_dims_ok(cur_e, p)
            &&& (forall|k: int| 0 <= k < start ==> sa[k] == old(sym_at)@[k])
            &&& (forall|k: int| start <= k < epc ==> pf_sym_dims_ok(#[trigger] sa[k], p))
            &&& (start < epc ==> sa[start as int] == cur_in)
            &&& (start == epc ==> cur_e == cur_in)
            &&& (forall|q: int|
                start <= q < epc ==> pf_pure_line_ok(
                    l,
                    *env,
                    #[trigger] lines@[q],
                    sa[q],
                    if q + 1 == epc {
                        cur_e
                    } else {
                        sa[q + 1]
                    },
                ))
            &&& lines@[epc as int] == (FlatPtxLine::Inst {
                inst: KernelInst::MbarrierArriveExpectTx { target: tgt, tx_bytes: tx },
            })
        },
{
    let mut pc = start;
    let mut cur = cur_in;
    while pc < lim
        invariant
            start <= pc <= lim <= lines@.len(),
            sym_at@.len() == pc,
            pf_sym_dims_ok(cur, p),
            forall|k: int| 0 <= k < start ==> sym_at@[k] == old(sym_at)@[k],
            forall|k: int| start <= k < pc ==> pf_sym_dims_ok(#[trigger] sym_at@[k], p),
            start < pc ==> sym_at@[start as int] == cur_in,
            start == pc ==> cur == cur_in,
            forall|q: int|
                start <= q < pc ==> pf_pure_line_ok(
                    l,
                    *env,
                    #[trigger] lines@[q],
                    sym_at@[q],
                    if q + 1 == pc {
                        cur
                    } else {
                        sym_at@[q + 1]
                    },
                ),
        decreases lim - pc,
    {
        if let FlatPtxLine::Inst { inst: KernelInst::MbarrierArriveExpectTx { target, tx_bytes } } =
            lines[pc] {
            return Some((pc, target, tx_bytes, cur));
        }
        let next = pf_step_pure_line(&cur, &lines[pc], l, env)?;
        proof {
            reveal(pf_pure_line_ok);
        }
        sym_at.push(cur);
        cur = next;
        pc += 1;
    }
    None
}

} // verus!
