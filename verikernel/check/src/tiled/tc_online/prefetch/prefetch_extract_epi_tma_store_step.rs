//! Check individual TMA stores and extend their coverage through the commit.
use super::prefetch_extract_step::*;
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

#[verifier::opaque]
pub open spec fn pf_tma_store_site_ok(
    lay: PrefetchLayout,
    lines: Seq<FlatPtxLine>,
    sa: Seq<PfSymFile>,
    ts: PfTmaStoreSite,
    blk: int,
    lo: usize,
    hi: usize,
    next_sym: PfSymFile,
) -> bool {
    &&& lo < ts.pc < hi
    &&& ts.blk == blk as u32
    &&& (lines[ts.pc as int] matches FlatPtxLine::Inst {
        inst: KernelInst::TmaStoreS2G { map_id, desc_rd, coords, src_smem },
    } && map_id == lay.c_map_id && desc_rd == ts.desc_rd && coords@ == seq![ts.n_coord, ts.m_coord]
        && src_smem == ts.src_smem)
    &&& (ts.desc_rd.id as int) < sa[ts.pc as int].rd@.len()
    &&& sa[ts.pc as int].rd@[ts.desc_rd.id as int] == (PfSymU64::TmaDesc {
        param_id: lay.c_param_id,
        map_id: lay.c_map_id,
    })
    &&& (ts.n_coord.id as int) < sa[ts.pc as int].r@.len()
    &&& sa[ts.pc as int].r@[ts.n_coord.id as int] == (PfSymU32::NBasePlus {
        tile_n: lay.tile_n,
        off: (64 * blk) as u32,
    })
    &&& (ts.m_coord.id as int) < sa[ts.pc as int].r@.len()
    &&& sa[ts.pc as int].r@[ts.m_coord.id as int] == PfSymU32::MBase(lay.tile_m)
    &&& (ts.src_smem.id as int) < sa[ts.pc as int].r@.len()
    &&& sa[ts.pc as int].r@[ts.src_smem.id as int] == (PfSymU32::SmemAddr {
        region: lay.arena_region,
        slot_kind: 0,
        stride: 0,
        off: ((lay.epi_off as int) + blk * 8192) as u32,
    })
    &&& pf_sym_subsumes(sa[ts.pc as int], next_sym)
}

#[verifier::opaque]
pub open spec fn pf_epi_store_pure_except(
    l: &CoreLaunch,
    env: PfSymEnv,
    lines: Seq<FlatPtxLine>,
    sa: Seq<PfSymFile>,
    stores: Seq<PfTmaStoreSite>,
    lo: int,
    hi: int,
    cur: PfSymFile,
) -> bool {
    forall|q: int|
        lo < q < hi && !(exists|blk: int| 0 <= blk < stores.len() && #[trigger] stores[blk].pc == q)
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

pub proof fn lemma_tma_store_extend(
    lay: PrefetchLayout,
    ext: PfSiteExtension,
    ts: PfTmaStoreSite,
    blk: int,
    next_sym: PfSymFile,
)
    requires
        ext.old_hi <= ext.hi && ts.pc < ext.before.len() <= ext.after.len(),
        forall|k: int| 0 <= k < ext.before.len() ==> ext.after[k] == ext.before[k],
        pf_tma_store_site_ok(lay, ext.lines, ext.before, ts, blk, ext.lo, ext.old_hi, next_sym),
    ensures
        pf_tma_store_site_ok(lay, ext.lines, ext.after, ts, blk, ext.lo, ext.hi, next_sym),
{
    reveal(pf_tma_store_site_ok);
}

pub(super) proof fn lemma_epi_store_pure_extend(
    l: &CoreLaunch,
    env: PfSymEnv,
    step: PfScanStep,
    stores: Seq<PfTmaStoreSite>,
    ts: PfTmaStoreSite,
)
    requires
        step.lo < step.pc <= ts.pc,
        step.before.len() == step.pc && step.after.len() == ts.pc + 1,
        forall|k: int| 0 <= k < step.pc ==> step.after[k] == step.before[k],
        step.after[step.pc as int] == step.cur,
        pf_epi_store_pure_except(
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
            step.pc <= q < ts.pc ==> pf_pure_line_ok(
                l,
                env,
                #[trigger] step.lines[q],
                step.after[q],
                step.after[q + 1],
            ),
    ensures
        pf_epi_store_pure_except(
            l,
            env,
            step.lines,
            step.after,
            stores.push(ts),
            step.lo as int,
            ts.pc + 1,
            step.next,
        ),
{
    reveal(pf_epi_store_pure_except);
    let s2 = stores.push(ts);
    assert forall|q: int|
        step.lo < q < ts.pc + 1 && !(exists|blk: int|
            0 <= blk < s2.len() && #[trigger] s2[blk].pc == q) implies pf_pure_line_ok(
        l,
        env,
        step.lines[q],
        step.after[q],
        if q + 1 == ts.pc + 1 {
            step.next
        } else {
            step.after[q + 1]
        },
    ) by {
        if q < step.pc {
            assert(!(exists|blk: int| 0 <= blk < stores.len() && #[trigger] stores[blk].pc == q))
                by {
                if exists|blk: int| 0 <= blk < stores.len() && #[trigger] stores[blk].pc == q {
                    let blk = choose|blk: int|
                        0 <= blk < stores.len() && #[trigger] stores[blk].pc == q;
                    assert(s2[blk] == stores[blk]);
                }
            }
            assert(step.after[q] == step.before[q]);
            assert(step.after[q + 1] == if q + 1 == step.pc {
                step.cur
            } else {
                step.before[q + 1]
            });
        } else if q == ts.pc {
            assert(s2[stores.len() as int] == ts);
        }
    }
}

/// Extract one `TmaStoreS2G` site for `blk`.
pub(super) fn pf_extract_one_tma_store(
    p: &KernelProgram,
    l: &CoreLaunch,
    lay: &PrefetchLayout,
    env: &PfSymEnv,
    lines: &Vec<FlatPtxLine>,
    sym_at: &mut Vec<PfSymFile>,
    cur_in: PfSymFile,
    blk: usize,
    epi_br_pc: usize,
    start: usize,
    lim: usize,
) -> (out: Option<(PfTmaStoreSite, PfSymFile)>)
    requires
        epi_br_pc < start < lim <= lines@.len(),
        old(sym_at)@.len() == start,
        pf_sym_dims_ok(cur_in, p),
        blk < 4 && lay.epi_off <= 1048576,
    ensures
        out is Some ==> {
            let (ts, cur_out) = out->Some_0;
            let sa = final(sym_at)@;
            &&& start <= ts.pc < lim
            &&& sa.len() == ts.pc + 1
            &&& pf_sym_dims_ok(cur_out, p)
            &&& (forall|k: int| 0 <= k < start ==> sa[k] == old(sym_at)@[k])
            &&& (forall|k: int| start <= k <= ts.pc ==> pf_sym_dims_ok(#[trigger] sa[k], p))
            &&& sa[start as int] == cur_in
            &&& pf_tma_store_site_ok(
                *lay,
                lines@,
                sa,
                ts,
                blk as int,
                epi_br_pc,
                (ts.pc + 1) as usize,
                cur_out,
            )
            &&& (forall|q: int|
                start <= q < ts.pc ==> pf_pure_line_ok(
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
    while pc < lim
        invariant
            epi_br_pc < start <= pc <= lim <= lines@.len(),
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
        if matches!(lines[pc], FlatPtxLine::Inst { inst: KernelInst::TmaStoreS2G { .. } }) {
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
    if pc >= lim {
        return None;
    }
    let (map_id, desc_rd, n_coord, m_coord, src_smem) = match lines[pc] {
        FlatPtxLine::Inst {
            inst: KernelInst::TmaStoreS2G { map_id, desc_rd, ref coords, src_smem },
        } if coords.len() == 2 => (map_id, desc_rd, coords[0], coords[1], src_smem),
        _ => return None,
    };
    let blk32 = blk as u32;
    if map_id != lay.c_map_id || (desc_rd.id as usize) >= cur.rd.len() || (n_coord.id as usize)
        >= cur.r.len() || (m_coord.id as usize) >= cur.r.len() || (src_smem.id as usize)
        >= cur.r.len() || !eq_pf_u64(
        cur.rd[desc_rd.id as usize],
        PfSymU64::TmaDesc { param_id: lay.c_param_id, map_id: lay.c_map_id },
    ) || !eq_pf_u32(
        cur.r[n_coord.id as usize],
        PfSymU32::NBasePlus { tile_n: lay.tile_n, off: 64 * blk32 },
    ) || !eq_pf_u32(cur.r[m_coord.id as usize], PfSymU32::MBase(lay.tile_m)) || !eq_pf_u32(
        cur.r[src_smem.id as usize],
        PfSymU32::SmemAddr {
            region: lay.arena_region,
            slot_kind: 0,
            stride: 0,
            off: lay.epi_off + blk32 * 8192,
        },
    ) {
        return None;
    }
    let next = cur.clone_file();
    sym_at.push(cur);
    let ts = PfTmaStoreSite { pc, blk: blk32, desc_rd, n_coord, m_coord, src_smem };
    proof {
        match lines@[pc as int] {
            FlatPtxLine::Inst { inst: KernelInst::TmaStoreS2G { coords, .. } } => {
                assert(coords@ =~= seq![n_coord, m_coord]);
            },
            _ => {},
        }
        reveal(pf_tma_store_site_ok);
    }
    Some((ts, next))
}

/// Isolated post-loop verification of `store_sites` and pure-line coverage for `pf_extract_epi_tma_stores`.
pub(super) proof fn lemma_epi_stores_finish(
    l: &CoreLaunch,
    lay: PrefetchLayout,
    env: PfSymEnv,
    ext: PfSiteExtension,
    stores: Seq<PfTmaStoreSite>,
    cur_stores: PfSymFile,
)
    requires
        1 <= lay.n_blks <= 4,
        ext.lo < ext.old_hi <= ext.hi < ext.after.len() <= ext.lines.len(),
        ext.before.len() == ext.old_hi,
        stores.len() == lay.n_blks as int,
        forall|k: int| 0 <= k < ext.old_hi ==> ext.after[k] == ext.before[k],
        ext.after[ext.old_hi as int] == cur_stores,
        forall|b0: int|
            0 <= b0 < lay.n_blks as int ==> {
                let ts = #[trigger] stores[b0];
                &&& ext.lo < ts.pc < ext.old_hi
                &&& (b0 > 0 ==> stores[b0 - 1].pc < ts.pc)
                &&& pf_tma_store_site_ok(
                    lay,
                    ext.lines,
                    ext.before,
                    ts,
                    b0,
                    ext.lo,
                    ext.old_hi,
                    if ts.pc + 1 == ext.old_hi {
                        cur_stores
                    } else {
                        ext.before[ts.pc as int + 1]
                    },
                )
            },
        pf_epi_store_pure_except(
            l,
            env,
            ext.lines,
            ext.before,
            stores,
            ext.lo as int,
            ext.old_hi as int,
            cur_stores,
        ),
        forall|q: int|
            ext.old_hi <= q < ext.hi ==> pf_pure_line_ok(
                l,
                env,
                #[trigger] ext.lines[q],
                ext.after[q],
                ext.after[q + 1],
            ),
    ensures
        forall|blk: int|
            0 <= blk < lay.n_blks as int ==> {
                let ts = #[trigger] stores[blk];
                &&& (blk > 0 ==> stores[blk - 1].pc < ts.pc)
                &&& pf_tma_store_site_ok(
                    lay,
                    ext.lines,
                    ext.after,
                    ts,
                    blk,
                    ext.lo,
                    ext.hi,
                    ext.after[ts.pc as int + 1],
                )
            },
        forall|pc: int|
            ext.lo < pc < ext.hi && !(exists|blk: int|
                0 <= blk < lay.n_blks as int && #[trigger] stores[blk].pc == pc)
                ==> pf_pure_line_ok(l, env, ext.lines[pc], ext.after[pc], ext.after[pc + 1]),
{
    let nb = lay.n_blks as int;
    assert forall|b0: int| 0 <= b0 < nb implies pf_tma_store_site_ok(
        lay,
        ext.lines,
        ext.after,
        #[trigger] stores[b0],
        b0,
        ext.lo,
        ext.hi,
        ext.after[stores[b0].pc as int + 1],
    ) by {
        let ts0 = stores[b0];
        let nxt = if ts0.pc + 1 == ext.old_hi {
            cur_stores
        } else {
            ext.before[ts0.pc as int + 1]
        };
        assert(nxt == ext.after[ts0.pc as int + 1]);
        lemma_tma_store_extend(lay, ext, ts0, b0, nxt);
    }
    reveal(pf_epi_store_pure_except);
    assert forall|pc: int|
        ext.lo < pc < ext.hi && !(exists|blk: int|
            0 <= blk < nb && #[trigger] stores[blk].pc == pc) implies pf_pure_line_ok(
        l,
        env,
        ext.lines[pc],
        ext.after[pc],
        ext.after[pc + 1],
    ) by {
        if pc < ext.old_hi {
            assert(ext.after[pc] == ext.before[pc]);
            assert(ext.after[pc + 1] == if pc + 1 == ext.old_hi {
                cur_stores
            } else {
                ext.before[pc + 1]
            });
        }
    }
}

} // verus!
