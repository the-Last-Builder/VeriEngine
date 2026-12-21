//! Check one scalar store and preserve previous stores and intervening pure lines.
use super::prefetch_extract_step::*;
use super::prefetch_extract_util::*;
use super::prefetch_layout::*;
use super::prefetch_plan::*;
use super::prefetch_plan_valid::*;
use super::prefetch_sym::*;
use super::prefetch_sym_eval::*;
use super::prefetch_sym_file::*;
use super::prefetch_sym_step::*;
use super::prefetch_sym_step_u64::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use vstd::prelude::*;

verus! {

/// Opaque single `StGlobalF32AsBf16` store-site validity predicate.
#[verifier::opaque]
pub open spec fn pf_scalar_store_ok(
    lay: PrefetchLayout,
    lines: Seq<FlatPtxLine>,
    sa: Seq<PfSymFile>,
    acc_regs: Seq<RegF32>,
    st: PfScalarStoreSite,
    k: int,
    lo: usize,
    hi: usize,
    next_sym: PfSymFile,
) -> bool {
    let panel = k / 4;
    let mp = (panel / 4) as u32;
    let np = (panel % 4) as u32;
    let li = (k % 4) as u32;
    let r_extra = (16 * (mp as int) + 8 * ((li as int) / 2)) as u32;
    let c_extra = (8 * (np as int) + ((li as int) % 2)) as u32;
    &&& lo < st.pc < hi
    &&& st.mp == mp && st.np == np && st.lane_i == li
    &&& st.val_f == acc_regs[k]
    &&& lines[st.pc as int] == (FlatPtxLine::Inst {
        inst: KernelInst::StGlobalF32AsBf16 {
            addr_rd: st.addr_rd,
            tmp_h: st.tmp_h,
            val_f: st.val_f,
        },
    })
    &&& (st.addr_rd.id as int) < sa[st.pc as int].rd@.len()
    &&& sa[st.pc as int].rd@[st.addr_rd.id as int] == (PfSymU64::GlobalOut {
        buf_id: lay.out_buf,
        tile_m: lay.tile_m,
        tile_n: lay.tile_n,
        r_extra,
        c_extra,
        stride_n: lay.n_val,
    })
    &&& pf_f_exact_acc(sa[st.pc as int], acc_regs)
    &&& pf_sym_subsumes(sa[st.pc as int], next_sym)
}

#[verifier::opaque]
pub(super) open spec fn pf_epi_scalar_pure_except(
    l: &CoreLaunch,
    env: PfSymEnv,
    lines: Seq<FlatPtxLine>,
    sa: Seq<PfSymFile>,
    stores: Seq<PfScalarStoreSite>,
    lo: int,
    hi: int,
    cur: PfSymFile,
) -> bool {
    forall|q: int|
        lo <= q < hi && !(exists|k: int| 0 <= k < stores.len() && #[trigger] stores[k].pc == q)
            ==> pf_pure_line_ok(
            l,
            env,
            lines[q],
            sa[q],
            if q + 1 == hi {
                cur
            } else {
                sa[q + 1]
            },
        )
}

pub(super) proof fn lemma_scalar_store_extend(
    lay: PrefetchLayout,
    ext: PfSiteExtension,
    acc_regs: Seq<RegF32>,
    st: PfScalarStoreSite,
    k: int,
    next_sym: PfSymFile,
)
    requires
        ext.old_hi <= ext.hi && st.pc < ext.before.len() <= ext.after.len(),
        forall|j: int| 0 <= j < ext.before.len() ==> ext.after[j] == ext.before[j],
        pf_scalar_store_ok(
            lay,
            ext.lines,
            ext.before,
            acc_regs,
            st,
            k,
            ext.lo,
            ext.old_hi,
            next_sym,
        ),
    ensures
        pf_scalar_store_ok(lay, ext.lines, ext.after, acc_regs, st, k, ext.lo, ext.hi, next_sym),
{
    reveal(pf_scalar_store_ok);
}

pub(super) proof fn lemma_scalar_pure_extend(
    l: &CoreLaunch,
    env: PfSymEnv,
    step: PfScanStep,
    stores: Seq<PfScalarStoreSite>,
    st: PfScalarStoreSite,
)
    requires
        step.lo <= step.pc <= st.pc,
        step.before.len() == step.pc && step.after.len() == st.pc + 1,
        forall|j: int| 0 <= j < step.pc ==> step.after[j] == step.before[j],
        step.after[step.pc as int] == step.cur,
        pf_epi_scalar_pure_except(
            l,
            env,
            step.lines,
            step.before,
            stores,
            step.lo as int,
            step.pc as int,
            step.cur,
        ),
        forall|q: int|
            step.pc <= q < st.pc ==> pf_pure_line_ok(
                l,
                env,
                #[trigger] step.lines[q],
                step.after[q],
                step.after[q + 1],
            ),
    ensures
        pf_epi_scalar_pure_except(
            l,
            env,
            step.lines,
            step.after,
            stores.push(st),
            step.lo as int,
            st.pc + 1,
            step.next,
        ),
{
    reveal(pf_epi_scalar_pure_except);
    let s2 = stores.push(st);
    assert forall|q: int|
        step.lo <= q < st.pc + 1 && !(exists|k: int|
            0 <= k < s2.len() && #[trigger] s2[k].pc == q) implies pf_pure_line_ok(
        l,
        env,
        step.lines[q],
        step.after[q],
        if q + 1 == st.pc + 1 {
            step.next
        } else {
            step.after[q + 1]
        },
    ) by {
        if q < step.pc {
            assert(!(exists|k: int| 0 <= k < stores.len() && #[trigger] stores[k].pc == q)) by {
                if exists|k: int| 0 <= k < stores.len() && #[trigger] stores[k].pc == q {
                    let k = choose|k: int| 0 <= k < stores.len() && #[trigger] stores[k].pc == q;
                    assert(s2[k] == stores[k]);
                }
            }
            assert(step.after[q] == step.before[q]);
            assert(step.after[q + 1] == if q + 1 == step.pc {
                step.cur
            } else {
                step.before[q + 1]
            });
        } else if q == st.pc {
            assert(s2[stores.len() as int] == st);
        }
    }
}

/// Extract one `StGlobalF32AsBf16` site for accumulator index `k in 0..32`.
pub(super) fn pf_extract_one_scalar_store(
    p: &KernelProgram,
    l: &CoreLaunch,
    lay: &PrefetchLayout,
    env: &PfSymEnv,
    lines: &Vec<FlatPtxLine>,
    sym_at: &mut Vec<PfSymFile>,
    acc_regs: &Vec<RegF32>,
    cur_in: PfSymFile,
    k: usize,
    epi_lo: usize,
    start: usize,
) -> (out: Option<(PfScalarStoreSite, PfSymFile)>)
    requires
        epi_lo <= start < lines@.len(),
        old(sym_at)@.len() == start,
        pf_sym_dims_ok(cur_in, p),
        k < 32 && acc_regs@.len() == 32 && p.reg_f_count <= u32::MAX,
    ensures
        out is Some ==> {
            let (st, cur_out) = out->Some_0;
            let sa = final(sym_at)@;
            &&& start <= st.pc < lines@.len() && epi_lo < st.pc
            &&& sa.len() == st.pc + 1
            &&& pf_sym_dims_ok(cur_out, p)
            &&& (forall|j: int| 0 <= j < start ==> sa[j] == old(sym_at)@[j])
            &&& (forall|j: int| start <= j <= st.pc ==> pf_sym_dims_ok(#[trigger] sa[j], p))
            &&& sa[start as int] == cur_in
            &&& pf_scalar_store_ok(
                *lay,
                lines@,
                sa,
                acc_regs@,
                st,
                k as int,
                epi_lo,
                (st.pc + 1) as usize,
                cur_out,
            )
            &&& (forall|q: int|
                start <= q < st.pc ==> pf_pure_line_ok(
                    l,
                    *env,
                    #[trigger] lines@[q],
                    sa[q],
                    sa[q + 1],
                ))
        },
{
    let mut pc = start;
    let mut cur = cur_in;
    while pc < lines.len()
        invariant
            epi_lo <= start <= pc <= lines@.len(),
            sym_at@.len() == pc,
            pf_sym_dims_ok(cur, p),
            forall|j: int| 0 <= j < start ==> sym_at@[j] == old(sym_at)@[j],
            forall|j: int| start <= j < pc ==> pf_sym_dims_ok(#[trigger] sym_at@[j], p),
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
        decreases lines@.len() - pc,
    {
        if matches!(lines[pc], FlatPtxLine::Inst { inst: KernelInst::StGlobalF32AsBf16 { .. } }) {
            break;
        }
        let next = pf_step_pure_line(&cur, &lines[pc], l, env)?;
        proof {
            reveal(pf_pure_line_ok);
        }
        sym_at.push(cur);
        cur = next;
        pc += 1;
    }
    if pc >= lines.len() || pc <= epi_lo {
        return None;
    }
    let (addr_rd, tmp_h, val_f) = match lines[pc] {
        FlatPtxLine::Inst { inst: KernelInst::StGlobalF32AsBf16 { addr_rd, tmp_h, val_f } } => {
            (addr_rd, tmp_h, val_f)
        },
        _ => return None,
    };
    let panel = k / 4;
    let mp = (panel / 4) as u32;
    let np = (panel % 4) as u32;
    let li = (k % 4) as u32;
    let r_extra = 16 * mp + 8 * (li / 2);
    let c_extra = 8 * np + (li % 2);
    if val_f.id != acc_regs[k].id || (addr_rd.id as usize) >= cur.rd.len() || !eq_pf_u64(
        cur.rd[addr_rd.id as usize],
        PfSymU64::GlobalOut {
            buf_id: lay.out_buf,
            tile_m: lay.tile_m,
            tile_n: lay.tile_n,
            r_extra,
            c_extra,
            stride_n: lay.n_val,
        },
    ) || !pf_check_f_exact_acc(&cur, acc_regs) {
        return None;
    }
    let next = cur.clone_file();
    sym_at.push(cur);
    let st = PfScalarStoreSite { pc, mp, np, lane_i: li, addr_rd, tmp_h, val_f };
    proof {
        reveal(pf_scalar_store_ok);
    }
    Some((st, next))
}

} // verus!
