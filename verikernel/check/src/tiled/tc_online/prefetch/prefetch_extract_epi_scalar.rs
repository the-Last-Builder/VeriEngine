//! Verified executable extractor for the Blackwell `sm_120a` scalar BF16
//! epilogue (`32 x StGlobalF32AsBf16` + pure lines to `Ret`).
pub use super::prefetch_extract_epi_scalar_step::*;
use super::prefetch_extract_epi_tail::*;
use super::prefetch_extract_step::*;
use super::prefetch_layout::*;
use super::prefetch_plan::*;
use super::prefetch_plan_valid::*;
use super::prefetch_sym_eval::*;
use super::prefetch_sym_file::*;
use super::prefetch_sym_step::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use vstd::prelude::*;

verus! {

/// Extract all 32 scalar BF16 stores and step pure lines to `Ret`.
pub(super) fn pf_extract_epi_scalar(
    p: &KernelProgram,
    l: &CoreLaunch,
    lay: &PrefetchLayout,
    env: &PfSymEnv,
    lines: &Vec<FlatPtxLine>,
    sym_at: &mut Vec<PfSymFile>,
    acc_regs: &Vec<RegF32>,
    epi_lo: usize,
    cur_in: PfSymFile,
) -> (out: Option<(Vec<PfScalarStoreSite>, usize)>)
    requires
        epi_lo < lines@.len(),
        old(sym_at)@.len() == epi_lo,
        pf_sym_dims_ok(cur_in, p),
        acc_regs@.len() == 32 && p.reg_f_count <= u32::MAX,
    ensures
        out is Some ==> {
            let (stores, ret_pc) = out->Some_0;
            let sa = final(sym_at)@;
            &&& epi_lo < ret_pc < lines@.len()
            &&& sa.len() == ret_pc + 1
            &&& (forall|j: int| 0 <= j < epi_lo ==> sa[j] == old(sym_at)@[j])
            &&& (forall|j: int| epi_lo <= j <= ret_pc ==> pf_sym_dims_ok(#[trigger] sa[j], p))
            &&& sa[epi_lo as int] == cur_in
            &&& stores@.len() == 32
            &&& (forall|k: int|
                0 <= k < 32 ==> {
                    let st = #[trigger] stores@[k];
                    &&& (k > 0 ==> stores@[k - 1].pc < st.pc)
                    &&& pf_scalar_store_ok(
                        *lay,
                        lines@,
                        sa,
                        acc_regs@,
                        st,
                        k,
                        epi_lo,
                        ret_pc,
                        sa[st.pc as int + 1],
                    )
                })
            &&& (forall|pc: int|
                epi_lo <= pc < ret_pc && !(exists|k: int|
                    0 <= k < 32 && #[trigger] stores@[k].pc == pc) ==> pf_pure_line_ok(
                    l,
                    *env,
                    lines@[pc],
                    sa[pc],
                    sa[pc + 1],
                ))
            &&& lines@[ret_pc as int] == (FlatPtxLine::Ret)
        },
{
    let mut stores: Vec<PfScalarStoreSite> = Vec::with_capacity(32);
    let mut pc = epi_lo;
    let mut cur = cur_in;
    let mut k: usize = 0;
    proof {
        assert(pf_epi_scalar_pure_except(
            l,
            *env,
            lines@,
            sym_at@,
            stores@,
            epi_lo as int,
            pc as int,
            cur,
        )) by {
            reveal(pf_epi_scalar_pure_except);
        }
    }
    while k < 32
        invariant
            0 <= k <= 32,
            acc_regs@.len() == 32 && p.reg_f_count <= u32::MAX,
            epi_lo <= pc <= lines@.len(),
            sym_at@.len() == pc,
            pf_sym_dims_ok(cur, p),
            forall|j: int| 0 <= j < epi_lo ==> sym_at@[j] == old(sym_at)@[j],
            forall|j: int| epi_lo <= j < pc ==> pf_sym_dims_ok(#[trigger] sym_at@[j], p),
            k == 0 ==> pc == epi_lo && cur == cur_in,
            k > 0 ==> epi_lo < pc && sym_at@[epi_lo as int] == cur_in && stores@[k as int - 1].pc
                + 1 == pc,
            stores@.len() == k,
            forall|i: int|
                0 <= i < k ==> {
                    let st = #[trigger] stores@[i];
                    &&& epi_lo <= st.pc < pc
                    &&& (i > 0 ==> stores@[i - 1].pc < st.pc)
                    &&& pf_scalar_store_ok(
                        *lay,
                        lines@,
                        sym_at@,
                        acc_regs@,
                        st,
                        i,
                        epi_lo,
                        pc,
                        if st.pc + 1 == pc {
                            cur
                        } else {
                            sym_at@[st.pc as int + 1]
                        },
                    )
                },
            pf_epi_scalar_pure_except(
                l,
                *env,
                lines@,
                sym_at@,
                stores@,
                epi_lo as int,
                pc as int,
                cur,
            ),
        decreases 32 - k,
    {
        if pc >= lines.len() {
            return None;
        }
        let ghost sa_b = sym_at@;
        let ghost cur_b = cur;
        let (st, next_c) = pf_extract_one_scalar_store(
            p,
            l,
            lay,
            env,
            lines,
            sym_at,
            acc_regs,
            cur,
            k,
            epi_lo,
            pc,
        )?;
        proof {
            let npc = (st.pc + 1) as usize;
            assert forall|i: int| 0 <= i < k implies pf_scalar_store_ok(
                *lay,
                lines@,
                sym_at@,
                acc_regs@,
                #[trigger] stores@[i],
                i,
                epi_lo,
                npc,
                sym_at@[stores@[i].pc as int + 1],
            ) by {
                let st0 = stores@[i];
                let nxt = if st0.pc + 1 == pc {
                    cur_b
                } else {
                    sa_b[st0.pc as int + 1]
                };
                assert(nxt == sym_at@[st0.pc as int + 1]);
                let ext = PfSiteExtension {
                    lines: lines@,
                    before: sa_b,
                    after: sym_at@,
                    lo: epi_lo,
                    old_hi: pc,
                    hi: npc,
                };
                lemma_scalar_store_extend(*lay, ext, acc_regs@, st0, i, nxt);
            }
            let step = PfScanStep {
                lines: lines@,
                before: sa_b,
                after: sym_at@,
                lo: epi_lo,
                pc,
                cur: cur_b,
                next: next_c,
            };
            lemma_scalar_pure_extend(l, *env, step, stores@, st);
        }
        stores.push(st);
        cur = next_c;
        pc = st.pc + 1;
        k += 1;
    }
    let ghost snap_end = sym_at@;
    let ghost pc_end = pc;
    let ghost cur_end = cur;
    let pc = pf_extract_epi_return(p, l, env, lines, sym_at, cur, pc)?;
    proof {
        reveal(pf_epi_scalar_pure_except);
        assert forall|j: int| 0 <= j < epi_lo implies sym_at@[j] == old(sym_at)@[j] by {
            assert(sym_at@[j] == snap_end[j]);
        }
        assert forall|j: int| epi_lo <= j <= pc implies pf_sym_dims_ok(
            #[trigger] sym_at@[j],
            p,
        ) by {
            if j < pc_end {
                assert(sym_at@[j] == snap_end[j]);
            }
        }
        assert(sym_at@[epi_lo as int] == snap_end[epi_lo as int]);
        assert forall|i: int| 0 <= i < 32 implies pf_scalar_store_ok(
            *lay,
            lines@,
            sym_at@,
            acc_regs@,
            #[trigger] stores@[i],
            i,
            epi_lo,
            pc,
            sym_at@[stores@[i].pc as int + 1],
        ) by {
            let st0 = stores@[i];
            let nxt = if st0.pc + 1 == pc_end {
                cur_end
            } else {
                snap_end[st0.pc as int + 1]
            };
            assert(nxt == sym_at@[st0.pc as int + 1]);
            let ext = PfSiteExtension {
                lines: lines@,
                before: snap_end,
                after: sym_at@,
                lo: epi_lo,
                old_hi: pc_end,
                hi: pc,
            };
            lemma_scalar_store_extend(*lay, ext, acc_regs@, st0, i, nxt);
        }
    }
    Some((stores, pc))
}

} // verus!
