//! Verified executable extractor for the leader `TmaStoreS2G` + `BulkCommitGroup`
//! + `BulkWaitGroup(0)` + `epi_join_pc` + `Ret` tail of the Hopper TMA epilogue.
use super::prefetch_extract_epi_tail::*;
pub use super::prefetch_extract_epi_tma_store_step::*;
use super::prefetch_extract_scan::*;
use super::prefetch_extract_step::*;
use super::prefetch_extract_util::*;
use super::prefetch_layout::*;
use super::prefetch_plan::*;
use super::prefetch_plan_valid::*;
use super::prefetch_sym_eval::*;
use super::prefetch_sym_file::*;
use super::prefetch_sym_step::*;
use super::prefetch_sym_step_u64::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use vstd::prelude::*;

verus! {

/// Output of `pf_extract_epi_tma_stores`.
pub(super) struct PfEpiStoreOut {
    pub store_sites: Vec<PfTmaStoreSite>,
    pub epi_commit_pc: usize,
    pub epi_bulk_wait_pc: usize,
    pub ret_pc: usize,
}

/// Extract leader `n_blks` TMA stores, `BulkCommitGroup`, `BulkWaitGroup(0)`, `epi_join_pc`, `Ret`.
pub(super) fn pf_extract_epi_tma_stores(
    p: &KernelProgram,
    l: &CoreLaunch,
    lay: &PrefetchLayout,
    env: &PfSymEnv,
    lines: &Vec<FlatPtxLine>,
    sym_at: &mut Vec<PfSymFile>,
    br_saved: &PfSymFile,
    cur_in: PfSymFile,
    epi_br_pc: usize,
    epi_join_pc: usize,
) -> (out: Option<PfEpiStoreOut>)
    requires
        epi_br_pc < epi_join_pc && epi_join_pc + 1 < lines@.len(),
        old(sym_at)@.len() == epi_br_pc + 1,
        pf_sym_dims_ok(*br_saved, p) && pf_sym_dims_ok(cur_in, p),
        pf_sym_subsumes(old(sym_at)@[epi_br_pc as int], *br_saved),
        pf_sym_subsumes(old(sym_at)@[epi_br_pc as int], cur_in),
        1 <= lay.n_blks <= 4 && lay.epi_off <= 1048576,
    ensures
        out is Some ==> {
            let o = out->Some_0;
            let sa = final(sym_at)@;
            let nb = lay.n_blks as int;
            &&& epi_br_pc < o.epi_commit_pc < o.epi_bulk_wait_pc < epi_join_pc < o.ret_pc
                < lines@.len()
            &&& sa.len() == o.ret_pc + 1
            &&& (forall|k: int| 0 <= k <= epi_br_pc ==> sa[k] == old(sym_at)@[k])
            &&& (forall|k: int| epi_br_pc < k <= o.ret_pc ==> pf_sym_dims_ok(#[trigger] sa[k], p))
            &&& pf_sym_subsumes(sa[epi_br_pc as int], sa[epi_br_pc as int + 1])
            &&& pf_sym_subsumes(sa[epi_br_pc as int], sa[epi_join_pc as int])
            &&& o.store_sites@.len() == nb
            &&& (forall|blk: int|
                0 <= blk < nb ==> {
                    let ts = #[trigger] o.store_sites@[blk];
                    &&& (blk > 0 ==> o.store_sites@[blk - 1].pc < ts.pc)
                    &&& pf_tma_store_site_ok(
                        *lay,
                        lines@,
                        sa,
                        ts,
                        blk,
                        epi_br_pc,
                        o.epi_commit_pc,
                        sa[ts.pc as int + 1],
                    )
                })
            &&& (forall|pc: int|
                epi_br_pc < pc < o.epi_commit_pc && !(exists|blk: int|
                    0 <= blk < nb && #[trigger] o.store_sites@[blk].pc == pc) ==> pf_pure_line_ok(
                    l,
                    *env,
                    lines@[pc],
                    sa[pc],
                    sa[pc + 1],
                ))
            &&& lines@[o.epi_commit_pc as int] == (FlatPtxLine::Inst {
                inst: KernelInst::BulkCommitGroup,
            })
            &&& pf_sym_subsumes(sa[o.epi_commit_pc as int], sa[o.epi_commit_pc as int + 1])
            &&& (forall|pc: int|
                o.epi_commit_pc < pc < o.epi_bulk_wait_pc ==> pf_pure_line_ok(
                    l,
                    *env,
                    #[trigger] lines@[pc],
                    sa[pc],
                    sa[pc + 1],
                ))
            &&& lines@[o.epi_bulk_wait_pc as int] == (FlatPtxLine::Inst {
                inst: KernelInst::BulkWaitGroup { max_pending: 0, read_only: false },
            })
            &&& pf_sym_subsumes(sa[o.epi_bulk_wait_pc as int], sa[o.epi_bulk_wait_pc as int + 1])
            &&& (forall|pc: int|
                o.epi_bulk_wait_pc < pc < o.ret_pc ==> pf_pure_line_ok(
                    l,
                    *env,
                    #[trigger] lines@[pc],
                    sa[pc],
                    sa[pc + 1],
                ))
            &&& lines@[o.ret_pc as int] == (FlatPtxLine::Ret)
        },
{
    let nb = lay.n_blks as usize;
    let mut store_sites: Vec<PfTmaStoreSite> = Vec::with_capacity(nb);
    let mut spc = epi_br_pc + 1;
    let mut cur_s = cur_in;
    let mut blk: usize = 0;
    proof {
        assert(pf_epi_store_pure_except(
            l,
            *env,
            lines@,
            sym_at@,
            store_sites@,
            epi_br_pc as int,
            spc as int,
            cur_s,
        )) by {
            reveal(pf_epi_store_pure_except);
        }
    }
    while blk < nb
        invariant
            0 <= blk <= nb == lay.n_blks as usize <= 4,
            lay.epi_off <= 1048576,
            epi_br_pc < spc <= epi_join_pc < lines@.len(),
            sym_at@.len() == spc,
            pf_sym_dims_ok(cur_s, p),
            forall|k: int| 0 <= k <= epi_br_pc ==> sym_at@[k] == old(sym_at)@[k],
            forall|k: int| epi_br_pc < k < spc ==> pf_sym_dims_ok(#[trigger] sym_at@[k], p),
            blk == 0 ==> spc == epi_br_pc + 1 && pf_sym_subsumes(sym_at@[epi_br_pc as int], cur_s),
            blk > 0 ==> spc > epi_br_pc + 1 && pf_sym_subsumes(
                sym_at@[epi_br_pc as int],
                sym_at@[epi_br_pc as int + 1],
            ) && store_sites@[blk as int - 1].pc + 1 == spc,
            store_sites@.len() == blk,
            forall|b0: int|
                0 <= b0 < blk ==> {
                    let ts = #[trigger] store_sites@[b0];
                    &&& epi_br_pc < ts.pc < spc
                    &&& (b0 > 0 ==> store_sites@[b0 - 1].pc < ts.pc)
                    &&& pf_tma_store_site_ok(
                        *lay,
                        lines@,
                        sym_at@,
                        ts,
                        b0,
                        epi_br_pc,
                        spc,
                        if ts.pc + 1 == spc {
                            cur_s
                        } else {
                            sym_at@[ts.pc as int + 1]
                        },
                    )
                },
            pf_epi_store_pure_except(
                l,
                *env,
                lines@,
                sym_at@,
                store_sites@,
                epi_br_pc as int,
                spc as int,
                cur_s,
            ),
        decreases nb - blk,
    {
        if spc >= epi_join_pc {
            return None;
        }
        let ghost sa_b = sym_at@;
        let ghost cur_b = cur_s;
        let (ts, next_s) = pf_extract_one_tma_store(
            p,
            l,
            lay,
            env,
            lines,
            sym_at,
            cur_s,
            blk,
            epi_br_pc,
            spc,
            epi_join_pc,
        )?;
        proof {
            let npc = (ts.pc + 1) as usize;
            assert forall|b0: int| 0 <= b0 < blk implies pf_tma_store_site_ok(
                *lay,
                lines@,
                sym_at@,
                #[trigger] store_sites@[b0],
                b0,
                epi_br_pc,
                npc,
                sym_at@[store_sites@[b0].pc as int + 1],
            ) by {
                let ts0 = store_sites@[b0];
                let nxt = if ts0.pc + 1 == spc {
                    cur_b
                } else {
                    sa_b[ts0.pc as int + 1]
                };
                assert(nxt == sym_at@[ts0.pc as int + 1]);
                let ext = PfSiteExtension {
                    lines: lines@,
                    before: sa_b,
                    after: sym_at@,
                    lo: epi_br_pc,
                    old_hi: spc,
                    hi: npc,
                };
                lemma_tma_store_extend(*lay, ext, ts0, b0, nxt);
            }
            let step = PfScanStep {
                lines: lines@,
                before: sa_b,
                after: sym_at@,
                lo: epi_br_pc,
                pc: spc,
                cur: cur_b,
                next: next_s,
            };
            lemma_epi_store_pure_extend(l, *env, step, store_sites@, ts);
        }
        store_sites.push(ts);
        cur_s = next_s;
        spc = ts.pc + 1;
        blk += 1;
    }
    let ghost sa_after_stores = sym_at@;
    let ghost spc_stores = spc;
    let ghost cur_stores = cur_s;
    while spc < epi_join_pc
        invariant
            epi_br_pc < store_sites@[nb as int - 1].pc < spc_stores <= spc <= epi_join_pc
                < lines@.len(),
            spc_stores == store_sites@[nb as int - 1].pc + 1,
            sym_at@.len() == spc,
            sa_after_stores.len() == spc_stores,
            pf_sym_dims_ok(cur_s, p),
            forall|k: int| 0 <= k < spc_stores ==> sym_at@[k] == sa_after_stores[k],
            forall|k: int| spc_stores <= k < spc ==> pf_sym_dims_ok(#[trigger] sym_at@[k], p),
            spc == spc_stores ==> cur_s == cur_stores,
            spc > spc_stores ==> sym_at@[spc_stores as int] == cur_stores,
            forall|q: int|
                spc_stores <= q < spc ==> pf_pure_line_ok(
                    l,
                    *env,
                    #[trigger] lines@[q],
                    sym_at@[q],
                    if q + 1 == spc {
                        cur_s
                    } else {
                        sym_at@[q + 1]
                    },
                ),
        decreases epi_join_pc - spc,
    {
        if matches!(lines[spc], FlatPtxLine::Inst { inst: KernelInst::BulkCommitGroup }) {
            break;
        }
        let next = pf_step_pure_line(&cur_s, &lines[spc], l, env)?;
        proof {
            reveal(pf_pure_line_ok);
        }
        sym_at.push(cur_s);
        cur_s = next;
        spc += 1;
    }
    if spc >= epi_join_pc
        || !matches!(lines[spc], FlatPtxLine::Inst { inst: KernelInst::BulkCommitGroup }) {
        return None;
    }
    let epi_commit_pc = spc;
    let ghost cur_at_commit = cur_s;
    let after_commit = cur_s.clone_file();
    sym_at.push(cur_s);
    cur_s = after_commit;
    spc += 1;
    let ghost sa_after_commit = sym_at@;
    while spc < epi_join_pc
        invariant
            epi_br_pc < epi_commit_pc < spc <= epi_join_pc < lines@.len(),
            sym_at@.len() == spc,
            sa_after_commit.len() == epi_commit_pc + 1,
            pf_sym_dims_ok(cur_s, p),
            forall|k: int| 0 <= k <= epi_commit_pc ==> sym_at@[k] == sa_after_commit[k],
            forall|k: int| epi_commit_pc < k < spc ==> pf_sym_dims_ok(#[trigger] sym_at@[k], p),
            spc == epi_commit_pc + 1 ==> pf_sym_subsumes(sym_at@[epi_commit_pc as int], cur_s),
            spc > epi_commit_pc + 1 ==> pf_sym_subsumes(
                sym_at@[epi_commit_pc as int],
                sym_at@[epi_commit_pc as int + 1],
            ),
            forall|q: int|
                epi_commit_pc < q < spc ==> pf_pure_line_ok(
                    l,
                    *env,
                    #[trigger] lines@[q],
                    sym_at@[q],
                    if q + 1 == spc {
                        cur_s
                    } else {
                        sym_at@[q + 1]
                    },
                ),
        decreases epi_join_pc - spc,
    {
        if matches!(
            lines[spc],
            FlatPtxLine::Inst { inst: KernelInst::BulkWaitGroup { max_pending: 0, read_only: false } }
        ) {
            break;
        }
        let next = pf_step_pure_line(&cur_s, &lines[spc], l, env)?;
        proof {
            reveal(pf_pure_line_ok);
        }
        sym_at.push(cur_s);
        cur_s = next;
        spc += 1;
    }
    if spc >= epi_join_pc
        || !matches!(
        lines[spc],
        FlatPtxLine::Inst { inst: KernelInst::BulkWaitGroup { max_pending: 0, read_only: false } }
    ) {
        return None;
    }
    let epi_bulk_wait_pc = spc;
    let after_bw = cur_s.clone_file();
    sym_at.push(cur_s);
    let cur_pre_join = pf_step_pure_range_exec(
        p,
        l,
        env,
        lines,
        sym_at,
        after_bw,
        epi_bulk_wait_pc + 1,
        epi_join_pc,
    )?;
    let join_sym = pf_sym_meet(br_saved, &cur_pre_join);
    proof {
        if epi_bulk_wait_pc + 1 < epi_join_pc {
            lemma_pf_pure_line_weaken(
                l,
                *env,
                lines@[epi_join_pc as int - 1],
                sym_at@[epi_join_pc as int - 1],
                cur_pre_join,
                join_sym,
            );
        } else {
            assert(cur_pre_join == after_bw && pf_sym_subsumes(
                sym_at@[epi_bulk_wait_pc as int],
                join_sym,
            ));
        }
    }
    let ghost sa_pre_join = sym_at@;
    proof {
        assert(sa_after_commit[epi_commit_pc as int] == cur_at_commit);
        assert forall|k: int| 0 <= k <= epi_br_pc implies sa_pre_join[k] == old(sym_at)@[k] by {
            assert(sa_pre_join[k] == sa_after_commit[k] && sa_after_commit[k]
                == sa_after_stores[k]);
        }
        assert forall|k: int| 0 <= k < spc_stores implies sa_pre_join[k] == sa_after_stores[k] by {
            assert(sa_pre_join[k] == sa_after_commit[k]);
        }
        assert forall|k: int| epi_br_pc < k < epi_join_pc implies pf_sym_dims_ok(
            #[trigger] sa_pre_join[k],
            p,
        ) by {
            if k < spc_stores {
                assert(sa_pre_join[k] == sa_after_stores[k]);
            } else if k <= epi_commit_pc {
                assert(sa_pre_join[k] == sa_after_commit[k]);
            }
        }
    }
    if matches!(lines[epi_join_pc], FlatPtxLine::Ret) {
        return None;
    }
    let rpc = pf_extract_epi_return(p, l, env, lines, sym_at, join_sym, epi_join_pc)?;
    proof {
        assert forall|k: int| 0 <= k < epi_join_pc implies sym_at@[k] == sa_pre_join[k] by {}
        assert forall|k: int| 0 <= k <= epi_br_pc implies sym_at@[k] == old(sym_at)@[k] by {
            assert(sym_at@[k] == sa_pre_join[k]);
        }
        assert forall|k: int| 0 <= k <= epi_commit_pc implies sym_at@[k] == sa_after_commit[k] by {
            assert(sym_at@[k] == sa_pre_join[k]);
        }
        assert forall|k: int| 0 <= k < spc_stores implies sym_at@[k] == sa_after_stores[k] by {
            assert(sym_at@[k] == sa_pre_join[k]);
        }
        assert forall|k: int| epi_br_pc < k <= rpc implies pf_sym_dims_ok(
            #[trigger] sym_at@[k],
            p,
        ) by {
            if k < epi_join_pc {
                assert(sym_at@[k] == sa_pre_join[k]);
            }
        }
        assert(sym_at@[epi_br_pc as int] == sa_after_stores[epi_br_pc as int]);
        assert(sym_at@[epi_br_pc as int + 1] == sa_after_stores[epi_br_pc as int + 1]);
        assert(pf_sym_subsumes(sym_at@[epi_br_pc as int], sym_at@[epi_br_pc as int + 1]));
        assert(sym_at@[epi_join_pc as int] == join_sym);
        assert(pf_sym_subsumes(sym_at@[epi_br_pc as int], sym_at@[epi_join_pc as int]));
        assert(sym_at@[epi_commit_pc as int] == sa_after_commit[epi_commit_pc as int]);
        assert(sym_at@[epi_commit_pc as int] == cur_at_commit);
        assert(sym_at@[epi_commit_pc as int + 1] == sa_pre_join[epi_commit_pc as int + 1]);
        assert(pf_sym_subsumes(sym_at@[epi_commit_pc as int], sym_at@[epi_commit_pc as int + 1]));
        assert(sym_at@[epi_bulk_wait_pc as int] == sa_pre_join[epi_bulk_wait_pc as int]);
        if epi_bulk_wait_pc + 1 < epi_join_pc {
            assert(sym_at@[epi_bulk_wait_pc as int + 1] == sa_pre_join[epi_bulk_wait_pc as int
                + 1]);
            assert(sym_at@[epi_join_pc as int - 1] == sa_pre_join[epi_join_pc as int - 1]);
        }
        assert(pf_sym_subsumes(
            sym_at@[epi_bulk_wait_pc as int],
            sym_at@[epi_bulk_wait_pc as int + 1],
        ));
        assert forall|q: int| epi_commit_pc < q < epi_bulk_wait_pc implies pf_pure_line_ok(
            l,
            *env,
            #[trigger] lines@[q],
            sym_at@[q],
            sym_at@[q + 1],
        ) by {
            assert(sym_at@[q] == sa_pre_join[q] && sym_at@[q + 1] == sa_pre_join[q + 1]);
        }
        assert forall|q: int| epi_bulk_wait_pc < q < rpc implies pf_pure_line_ok(
            l,
            *env,
            #[trigger] lines@[q],
            sym_at@[q],
            sym_at@[q + 1],
        ) by {
            if q < epi_join_pc {
                assert(sym_at@[q] == sa_pre_join[q]);
                if q + 1 < epi_join_pc {
                    assert(sym_at@[q + 1] == sa_pre_join[q + 1]);
                } else {
                    assert(sym_at@[q + 1] == join_sym);
                }
            }
        }
        assert(sym_at@[spc_stores as int] == cur_stores) by {
            assert(sym_at@[spc_stores as int] == sa_after_commit[spc_stores as int]);
        }
        assert forall|q: int| spc_stores <= q < epi_commit_pc implies pf_pure_line_ok(
            l,
            *env,
            #[trigger] lines@[q],
            sym_at@[q],
            sym_at@[q + 1],
        ) by {
            assert(sym_at@[q] == sa_after_commit[q] && sym_at@[q + 1] == sa_after_commit[q + 1]);
        }
        let ext = PfSiteExtension {
            lines: lines@,
            before: sa_after_stores,
            after: sym_at@,
            lo: epi_br_pc,
            old_hi: spc_stores,
            hi: epi_commit_pc,
        };
        lemma_epi_stores_finish(l, *lay, *env, ext, store_sites@, cur_stores);
    }
    Some(PfEpiStoreOut { store_sites, epi_commit_pc, epi_bulk_wait_pc, ret_pc: rpc })
}

} // verus!
