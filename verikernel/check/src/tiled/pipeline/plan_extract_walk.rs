//! Per-region verified symbolic walkers (`step_pure_range`, `verify_init_block`,
//! `verify_prod_block`, `verify_compute_wgmma`, `verify_compute_mma`, `verify_epilogue`)
//! building a sound `PipelinePlan` in linear time.
use super::plan::*;
use super::plan_extract_compute::*;
use super::ring_layout::*;
use super::sym_step::*;
use super::sym_val::*;
use crate::tiled::contraction_eval::*;
use verikernel_model::ir::*;
use verikernel_model::launch::{CoreLaunch, SwizzleKind};
use verikernel_model::operational::*;
use verimath_model::opspec::Storage;
use vstd::prelude::*;

verus! {

pub open spec fn sym_dims_ok(sym: SymRegFile, p: &KernelProgram) -> bool {
    &&& sym.r@.len() == p.reg_r_count as nat
    &&& sym.rd@.len() == p.reg_rd_count as nat
    &&& sym.p@.len() == p.reg_p_count as nat
    &&& sym.f@.len() == p.reg_f_count as nat
}

pub open spec fn pure_range_ok(
    l: &CoreLaunch,
    env: SymEnv,
    lines: Seq<FlatPtxLine>,
    sym_at: Seq<SymRegFile>,
    cur_after: SymRegFile,
    lo: int,
    hi: int,
    allow_mul_f32: bool,
) -> bool {
    forall|pc: int|
        lo <= pc < hi ==> pure_line_at(
            l,
            env,
            #[trigger] lines[pc],
            sym_at[pc],
            if pc + 1 == hi {
                cur_after
            } else {
                sym_at[pc + 1]
            },
            allow_mul_f32,
        )
}

/// Step all pure straight-line instructions in `[start .. end)`, pushing `sym_at[start..end]`.
pub(super) fn step_pure_range(
    p: &KernelProgram,
    l: &CoreLaunch,
    env: &SymEnv,
    lines: &Vec<FlatPtxLine>,
    sym_at: &mut Vec<SymRegFile>,
    cur_in: SymRegFile,
    start: usize,
    end: usize,
    allow_mul_f32: bool,
) -> (out: Option<SymRegFile>)
    requires
        start <= end <= lines@.len(),
        old(sym_at)@.len() == start,
        sym_dims_ok(cur_in, p),
    ensures
        out is Some ==> {
            let cur_out = out->Some_0;
            let sa = final(sym_at)@;
            &&& sa.len() == end
            &&& sym_dims_ok(cur_out, p)
            &&& (start == end ==> cur_out == cur_in)
            &&& (start < end ==> sa[start as int] == cur_in)
            &&& (forall|k: int| 0 <= k < start ==> sa[k] == old(sym_at)@[k])
            &&& (forall|k: int| start <= k < end ==> sym_dims_ok(#[trigger] sa[k], p))
            &&& pure_range_ok(l, *env, lines@, sa, cur_out, start as int, end as int, allow_mul_f32)
        },
{
    let mut cur = cur_in;
    let mut pc = start;
    while pc < end
        invariant
            start <= pc <= end <= lines@.len(),
            sym_at@.len() == pc,
            sym_dims_ok(cur, p),
            pc == start ==> cur == cur_in,
            pc > start ==> sym_at@[start as int] == cur_in,
            forall|k: int| 0 <= k < start ==> sym_at@[k] == old(sym_at)@[k],
            forall|k: int| start <= k < pc ==> sym_dims_ok(#[trigger] sym_at@[k], p),
            pure_range_ok(l, *env, lines@, sym_at@, cur, start as int, pc as int, allow_mul_f32),
        decreases end - pc,
    {
        let next = step_pure_line_exec(&cur, &lines[pc], l, env, allow_mul_f32)?;
        sym_at.push(cur);
        cur = next;
        pc += 1;
    }
    Some(cur)
}

#[verifier::opaque]
spec fn walk_init_inv(
    l: &CoreLaunch,
    env: SymEnv,
    rl: RingLayout,
    lines: Seq<FlatPtxLine>,
    sym_at: Seq<SymRegFile>,
    cur: SymRegFile,
    sites: Seq<InitBarSite>,
    seen_full: Seq<bool>,
    seen_empty: Seq<bool>,
    start: usize,
    pc: usize,
) -> bool {
    let stgs = rl.stages as nat;
    &&& sites.len() <= pc - start
    &&& init_sites_sorted(sites)
    &&& (forall|i: int|
        0 <= i < sites.len() ==> {
            let st = #[trigger] sites[i];
            let expected = if st.is_full {
                1u32
            } else {
                rl.num_threads
            };
            let reg = if st.is_full {
                rl.full_region
            } else {
                rl.empty_region
            };
            &&& start <= st.pc < pc
            &&& (st.slot as nat) < stgs
            &&& lines[st.pc as int] == (FlatPtxLine::Inst {
                inst: KernelInst::MbarrierInit { target: st.target, expected_arrivals: expected },
            })
            &&& mbar_target_matches(
                sym_at[st.pc as int],
                st.target,
                reg,
                0,
                ((st.slot as int) * 8) as u32,
            )
            &&& sym_subsumes(sym_at[st.pc as int], sym_next_at(sym_at, cur, pc, st.pc as int))
        })
    &&& (forall|i: int|
        0 <= i < sites.len() && (#[trigger] sites[i]).is_full ==> seen_full[sites[i].slot as int])
    &&& (forall|i: int|
        0 <= i < sites.len() && !(#[trigger] sites[i]).is_full ==> seen_empty[sites[i].slot as int])
    &&& (forall|si: int|
        0 <= si < stgs && seen_full[si] ==> exists|i: int|
            0 <= i < sites.len() && (#[trigger] sites[i]).slot == si as u32 && sites[i].is_full)
    &&& (forall|si: int|
        0 <= si < stgs && seen_empty[si] ==> exists|i: int|
            0 <= i < sites.len() && (#[trigger] sites[i]).slot == si as u32 && !sites[i].is_full)
    &&& (forall|q: int|
        start <= q < pc && !(exists|i: int| 0 <= i < sites.len() && (#[trigger] sites[i]).pc == q)
            ==> pure_line_at(
            l,
            env,
            #[trigger] lines[q],
            sym_at[q],
            sym_next_at(sym_at, cur, pc, q),
            false,
        ))
}

proof fn lemma_walk_init_step_site(
    l: &CoreLaunch,
    env: SymEnv,
    rl: RingLayout,
    lines: Seq<FlatPtxLine>,
    old_sa: Seq<SymRegFile>,
    cur: SymRegFile,
    next: SymRegFile,
    old_sites: Seq<InitBarSite>,
    old_sf: Seq<bool>,
    old_se: Seq<bool>,
    start: usize,
    pc: usize,
    item: InitBarSite,
)
    requires
        start <= pc < lines.len(),
        (pc as int) < usize::MAX as int,
        old_sa.len() == pc,
        old_sf.len() == rl.stages as nat && old_se.len() == rl.stages as nat,
        walk_init_inv(l, env, rl, lines, old_sa, cur, old_sites, old_sf, old_se, start, pc),
        item.pc == pc && (item.slot as nat) < rl.stages as nat,
        if item.is_full {
            !old_sf[item.slot as int]
        } else {
            !old_se[item.slot as int]
        },
        lines[pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::MbarrierInit {
                target: item.target,
                expected_arrivals: if item.is_full {
                    1u32
                } else {
                    rl.num_threads
                },
            },
        }),
        mbar_target_matches(
            cur,
            item.target,
            if item.is_full {
                rl.full_region
            } else {
                rl.empty_region
            },
            0,
            ((item.slot as int) * 8) as u32,
        ),
        sym_subsumes(cur, next),
    ensures
        walk_init_inv(
            l,
            env,
            rl,
            lines,
            old_sa.push(cur),
            next,
            old_sites.push(item),
            if item.is_full {
                old_sf.update(item.slot as int, true)
            } else {
                old_sf
            },
            if item.is_full {
                old_se
            } else {
                old_se.update(item.slot as int, true)
            },
            start,
            (pc + 1) as usize,
        ),
{
    reveal(walk_init_inv);
    assert forall|i: int| 0 <= i < old_sites.len() implies (#[trigger] old_sites[i]).pc < item.pc
        && (old_sites[i].slot != item.slot || old_sites[i].is_full != item.is_full) by {
        let _ = old_sites[i];
    }
    lemma_init_sites_sorted_push(old_sites, item);
    let new_sa = old_sa.push(cur);
    let new_sites = old_sites.push(item);
    let new_sf = if item.is_full {
        old_sf.update(item.slot as int, true)
    } else {
        old_sf
    };
    let new_se = if item.is_full {
        old_se
    } else {
        old_se.update(item.slot as int, true)
    };
    let idx = old_sites.len() as int;
    assert forall|i: int| 0 <= i < new_sites.len() implies {
        let st = #[trigger] new_sites[i];
        let expected = if st.is_full {
            1u32
        } else {
            rl.num_threads
        };
        let reg = if st.is_full {
            rl.full_region
        } else {
            rl.empty_region
        };
        &&& start <= st.pc < pc + 1
        &&& (st.slot as nat) < rl.stages as nat
        &&& lines[st.pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::MbarrierInit { target: st.target, expected_arrivals: expected },
        })
        &&& mbar_target_matches(
            new_sa[st.pc as int],
            st.target,
            reg,
            0,
            ((st.slot as int) * 8) as u32,
        )
        &&& sym_subsumes(
            new_sa[st.pc as int],
            sym_next_at(new_sa, next, (pc + 1) as usize, st.pc as int),
        )
    } by {
        if i < idx {
            let st = old_sites[i];
            assert(sym_next_at(new_sa, next, (pc + 1) as usize, st.pc as int) == sym_next_at(
                old_sa,
                cur,
                pc,
                st.pc as int,
            ));
        }
    }
    assert forall|si: int| 0 <= si < rl.stages as nat && new_sf[si] implies exists|i: int|
        0 <= i < new_sites.len() && (#[trigger] new_sites[i]).slot == si as u32
            && new_sites[i].is_full by {
        if item.is_full && si == item.slot as int {
            assert(new_sites[idx].slot == si as u32 && new_sites[idx].is_full);
        } else {
            let i = choose|i: int|
                0 <= i < old_sites.len() && (#[trigger] old_sites[i]).slot == si as u32
                    && old_sites[i].is_full;
            assert(new_sites[i] == old_sites[i]);
        }
    }
    assert forall|si: int| 0 <= si < rl.stages as nat && new_se[si] implies exists|i: int|
        0 <= i < new_sites.len() && (#[trigger] new_sites[i]).slot == si as u32
            && !new_sites[i].is_full by {
        if !item.is_full && si == item.slot as int {
            assert(new_sites[idx].slot == si as u32 && !new_sites[idx].is_full);
        } else {
            let i = choose|i: int|
                0 <= i < old_sites.len() && (#[trigger] old_sites[i]).slot == si as u32
                    && !old_sites[i].is_full;
            assert(new_sites[i] == old_sites[i]);
        }
    }
    assert forall|q: int|
        start <= q < pc + 1 && !(exists|i: int|
            0 <= i < new_sites.len() && (#[trigger] new_sites[i]).pc == q) implies pure_line_at(
        l,
        env,
        #[trigger] lines[q],
        new_sa[q],
        sym_next_at(new_sa, next, (pc + 1) as usize, q),
        false,
    ) by {
        assert(q != pc) by {
            if q == pc {
                assert(new_sites[idx].pc == q);
            }
        }
        assert(!(exists|i: int| 0 <= i < old_sites.len() && (#[trigger] old_sites[i]).pc == q)) by {
            if exists|i: int| 0 <= i < old_sites.len() && old_sites[i].pc == q {
                let i = choose|i: int| 0 <= i < old_sites.len() && old_sites[i].pc == q;
                assert(new_sites[i].pc == q);
            }
        }
        assert(sym_next_at(new_sa, next, (pc + 1) as usize, q) == sym_next_at(old_sa, cur, pc, q));
    }
}

proof fn lemma_walk_init_step_pure(
    l: &CoreLaunch,
    env: SymEnv,
    rl: RingLayout,
    lines: Seq<FlatPtxLine>,
    old_sa: Seq<SymRegFile>,
    cur: SymRegFile,
    next: SymRegFile,
    sites: Seq<InitBarSite>,
    sf: Seq<bool>,
    se: Seq<bool>,
    start: usize,
    pc: usize,
)
    requires
        start <= pc < lines.len(),
        (pc as int) < usize::MAX as int,
        old_sa.len() == pc,
        walk_init_inv(l, env, rl, lines, old_sa, cur, sites, sf, se, start, pc),
        pure_line_at(l, env, lines[pc as int], cur, next, false),
    ensures
        walk_init_inv(
            l,
            env,
            rl,
            lines,
            old_sa.push(cur),
            next,
            sites,
            sf,
            se,
            start,
            (pc + 1) as usize,
        ),
{
    reveal(walk_init_inv);
    let new_sa = old_sa.push(cur);
    assert forall|i: int| 0 <= i < sites.len() implies sym_subsumes(
        new_sa[(#[trigger] sites[i]).pc as int],
        sym_next_at(new_sa, next, (pc + 1) as usize, sites[i].pc as int),
    ) by {
        assert(sym_next_at(new_sa, next, (pc + 1) as usize, sites[i].pc as int) == sym_next_at(
            old_sa,
            cur,
            pc,
            sites[i].pc as int,
        ));
    }
    assert forall|q: int|
        start <= q < pc + 1 && !(exists|i: int|
            0 <= i < sites.len() && (#[trigger] sites[i]).pc == q) implies pure_line_at(
        l,
        env,
        #[trigger] lines[q],
        new_sa[q],
        sym_next_at(new_sa, next, (pc + 1) as usize, q),
        false,
    ) by {
        if q < pc {
            assert(sym_next_at(new_sa, next, (pc + 1) as usize, q) == sym_next_at(
                old_sa,
                cur,
                pc,
                q,
            ));
        }
    }
}

/// Walk the leader `MbarrierInit` block `(init_br_pc + 1 .. init_fence_pc)`, collecting
/// `2 * stages` bijective `InitBarSite`s and verifying pure address steps between them.
pub(super) fn walk_init_sites(
    p: &KernelProgram,
    l: &CoreLaunch,
    env: &SymEnv,
    rl: &RingLayout,
    lines: &Vec<FlatPtxLine>,
    sym_at: &mut Vec<SymRegFile>,
    cur_in: SymRegFile,
    start: usize,
    init_fence_pc: usize,
) -> (out: Option<(SymRegFile, Vec<InitBarSite>)>)
    requires
        start <= init_fence_pc < lines@.len(),
        old(sym_at)@.len() == start,
        sym_dims_ok(cur_in, p),
        2 <= rl.stages <= 16,
        32 <= rl.num_threads <= 128,
        rl.full_region != rl.empty_region,
    ensures
        out is Some ==> {
            let (cur_out, sites) = out->Some_0;
            let sa = final(sym_at)@;
            &&& sa.len() == init_fence_pc
            &&& sym_dims_ok(cur_out, p)
            &&& (start < init_fence_pc ==> sa[start as int] == cur_in)
            &&& (forall|k: int| 0 <= k < start ==> sa[k] == old(sym_at)@[k])
            &&& (forall|k: int| start <= k < init_fence_pc ==> sym_dims_ok(#[trigger] sa[k], p))
            &&& sites@.len() == 2 * (rl.stages as nat)
            &&& init_sites_sorted(sites@)
            &&& (forall|i: int|
                0 <= i < sites@.len() ==> {
                    let st = #[trigger] sites@[i];
                    let expected = if st.is_full {
                        1u32
                    } else {
                        rl.num_threads
                    };
                    let reg = if st.is_full {
                        rl.full_region
                    } else {
                        rl.empty_region
                    };
                    &&& start <= st.pc < init_fence_pc
                    &&& (st.slot as nat) < rl.stages as nat
                    &&& lines@[st.pc as int] == (FlatPtxLine::Inst {
                        inst: KernelInst::MbarrierInit {
                            target: st.target,
                            expected_arrivals: expected,
                        },
                    })
                    &&& mbar_target_matches(
                        sa[st.pc as int],
                        st.target,
                        reg,
                        0,
                        ((st.slot as int) * 8) as u32,
                    )
                    &&& sym_subsumes(
                        sa[st.pc as int],
                        if st.pc + 1 == init_fence_pc {
                            cur_out
                        } else {
                            sa[(st.pc + 1) as int]
                        },
                    )
                })
            &&& (forall|si: u32, is_full: bool|
                (si as nat) < rl.stages as nat ==> #[trigger] has_init_site(sites@, si, is_full))
            &&& (forall|pc: int|
                start <= pc < init_fence_pc && !(exists|i: int|
                    0 <= i < sites@.len() && (#[trigger] sites@[i]).pc == pc) ==> pure_line_at(
                    l,
                    *env,
                    #[trigger] lines@[pc],
                    sa[pc],
                    if pc + 1 == init_fence_pc {
                        cur_out
                    } else {
                        sa[pc + 1]
                    },
                    false,
                ))
        },
{
    let stgs = rl.stages as usize;
    let mut seen_full: Vec<bool> = vec![false; stgs];
    let mut seen_empty: Vec<bool> = vec![false; stgs];
    let mut sites: Vec<InitBarSite> = Vec::new();
    proof {
        reveal(walk_init_inv);
        lemma_init_sites_sorted_empty();
    }
    let mut cur = cur_in;
    let mut pc = start;
    while pc < init_fence_pc
        invariant
            start <= pc <= init_fence_pc < lines@.len(),
            sym_at@.len() == pc,
            sym_dims_ok(cur, p),
            pc == start ==> cur == cur_in,
            pc > start ==> sym_at@[start as int] == cur_in,
            stgs == rl.stages as usize && 2 <= rl.stages <= 16,
            32 <= rl.num_threads <= 128 && rl.full_region != rl.empty_region,
            seen_full@.len() == stgs && seen_empty@.len() == stgs,
            forall|k: int| 0 <= k < start ==> sym_at@[k] == old(sym_at)@[k],
            forall|k: int| start <= k < pc ==> sym_dims_ok(#[trigger] sym_at@[k], p),
            walk_init_inv(
                l,
                *env,
                *rl,
                lines@,
                sym_at@,
                cur,
                sites@,
                seen_full@,
                seen_empty@,
                start,
                pc,
            ),
        decreases init_fence_pc - pc,
    {
        if let Some((target, expected_arrivals)) = match_mbar_init_line(&lines[pc]) {
            let is_full = if expected_arrivals == 1 {
                true
            } else if expected_arrivals == rl.num_threads {
                false
            } else {
                return None;
            };
            let reg = if is_full {
                rl.full_region
            } else {
                rl.empty_region
            };
            let mut found: Option<u32> = None;
            let mut si: usize = 0;
            while si < stgs
                invariant
                    0 <= si <= stgs && stgs == rl.stages as usize && rl.stages <= 16,
                    found is Some ==> (found->Some_0 as nat) < rl.stages as nat
                        && mbar_target_matches(
                        cur,
                        target,
                        reg,
                        0,
                        ((found->Some_0 as int) * 8) as u32,
                    ),
                decreases stgs - si,
            {
                if check_mbar_target_exec(&cur, target, reg, 0, (si as u32) * 8) {
                    found = Some(si as u32);
                    break;
                }
                si += 1;
            }
            let slot = found?;
            let ghost old_sa = sym_at@;
            let ghost old_cur = cur;
            let ghost old_sites = sites@;
            let ghost old_sf = seen_full@;
            let ghost old_se = seen_empty@;
            if is_full {
                if seen_full[slot as usize] {
                    return None;
                }
                seen_full.set(slot as usize, true);
            } else {
                if seen_empty[slot as usize] {
                    return None;
                }
                seen_empty.set(slot as usize, true);
            }
            let next = cur.clone_file();
            proof {
                lemma_sym_subsumes_eq(cur, next);
            }
            sym_at.push(cur);
            cur = next;
            let item = InitBarSite { pc, target, is_full, slot };
            sites.push(item);
            proof {
                lemma_walk_init_step_site(
                    l,
                    *env,
                    *rl,
                    lines@,
                    old_sa,
                    old_cur,
                    cur,
                    old_sites,
                    old_sf,
                    old_se,
                    start,
                    pc,
                    item,
                );
            }
            pc += 1;
        } else {
            let ghost old_sa = sym_at@;
            let ghost old_cur = cur;
            let next = step_pure_line_exec(&cur, &lines[pc], l, env, false)?;
            sym_at.push(cur);
            cur = next;
            proof {
                lemma_walk_init_step_pure(
                    l,
                    *env,
                    *rl,
                    lines@,
                    old_sa,
                    old_cur,
                    cur,
                    sites@,
                    seen_full@,
                    seen_empty@,
                    start,
                    pc,
                );
            }
            pc += 1;
        }
    }
    if sites.len() != 2 * stgs {
        return None;
    }
    let mut si: usize = 0;
    while si < stgs
        invariant
            0 <= si <= stgs && stgs == rl.stages as usize,
            seen_full@.len() == stgs && seen_empty@.len() == stgs,
            forall|k: int| 0 <= k < si ==> seen_full@[k] && seen_empty@[k],
        decreases stgs - si,
    {
        if !seen_full[si] || !seen_empty[si] {
            return None;
        }
        si += 1;
    }
    proof {
        reveal(walk_init_inv);
        reveal(has_init_site);
        assert forall|s_idx: u32, is_full: bool|
            (s_idx as nat) < rl.stages as nat implies #[trigger] has_init_site(
            sites@,
            s_idx,
            is_full,
        ) by {
            if is_full {
                assert(seen_full@[s_idx as int]);
            } else {
                assert(seen_empty@[s_idx as int]);
            }
        }
    }
    Some((cur, sites))
}

/// Walk the WGMMA compute region `(wait_full_pc + 2 .. arrive_empty_pc)`.
pub(super) fn walk_compute_wgmma(
    p: &KernelProgram,
    l: &CoreLaunch,
    env: &SymEnv,
    rl: &RingLayout,
    acc_regs: &Vec<RegF32>,
    n_dim: u32,
    k_steps: u32,
    lines: &Vec<FlatPtxLine>,
    sym_at: &mut Vec<SymRegFile>,
    cur_in: SymRegFile,
    start: usize,
    arrive_empty_pc: usize,
) -> (out: Option<(SymRegFile, ComputeSites)>)
    requires
        start < arrive_empty_pc < lines@.len(),
        old(sym_at)@.len() == start,
        sym_dims_ok(cur_in, p),
        1 <= k_steps <= 4,
    ensures
        out is Some ==> {
            let (cur_out, comp) = out->Some_0;
            let sa = final(sym_at)@;
            &&& sa.len() == arrive_empty_pc
            &&& sym_dims_ok(cur_out, p)
            &&& sa[start as int] == cur_in
            &&& (forall|k: int| 0 <= k < start ==> sa[k] == old(sym_at)@[k])
            &&& (forall|k: int| start <= k < arrive_empty_pc ==> sym_dims_ok(#[trigger] sa[k], p))
            &&& match comp {
                ComputeSites::Wgmma { fence_pc, step_pcs, commit_pc, wait_pc } => {
                    &&& start <= fence_pc && commit_pc < wait_pc && wait_pc < arrive_empty_pc
                    &&& step_pcs@.len() == k_steps as nat
                    &&& fence_pc < step_pcs@[0]
                    &&& step_pcs@[0] <= step_pcs@[(k_steps - 1) as int]
                    &&& step_pcs@[(k_steps - 1) as int] < commit_pc
                    &&& wgmma_pcs_sorted(step_pcs@)
                    &&& lines@[fence_pc as int] == (FlatPtxLine::Inst {
                        inst: KernelInst::WgmmaFence,
                    })
                    &&& sym_subsumes(sa[fence_pc as int], sa[(fence_pc + 1) as int])
                    &&& lines@[commit_pc as int] == (FlatPtxLine::Inst {
                        inst: KernelInst::WgmmaCommitGroup,
                    })
                    &&& sym_subsumes(sa[commit_pc as int], sa[(commit_pc + 1) as int])
                    &&& lines@[wait_pc as int] == (FlatPtxLine::Inst {
                        inst: KernelInst::WgmmaWaitGroup { max_pending: 0 },
                    })
                    &&& f_slots_exact_acc(sa[step_pcs@[0] as int], acc_regs@)
                    &&& f_slots_exact_acc(sa[wait_pc as int], acc_regs@)
                    &&& (forall|q: int|
                        fence_pc < q < wait_pc && !is_compute_pc(&comp, q as usize)
                            ==> !line_is_mov_f32(#[trigger] lines@[q]))
                    &&& sym_subsumes(
                        sa[wait_pc as int],
                        if wait_pc + 1 == arrive_empty_pc {
                            cur_out
                        } else {
                            sa[(wait_pc + 1) as int]
                        },
                    )
                    &&& (forall|ks: int|
                        0 <= ks < step_pcs@.len() ==> {
                            let spc = #[trigger] step_pcs@[ks];
                            let sym = sa[spc as int];
                            &&& sym_subsumes(sym, sa[(spc + 1) as int])
                            &&& match lines@[spc as int] {
                                FlatPtxLine::Inst {
                                    inst: KernelInst::WgmmaMmaAsyncSsBf16 {
                                        d_regs,
                                        desc_a,
                                        desc_b,
                                        n_dim: nd,
                                        scale_d,
                                        trans_a,
                                        trans_b,
                                    },
                                } => nd == n_dim && scale_d && !trans_a && !trans_b && d_regs@
                                    == acc_regs@ && (desc_a.id as int) < sym.rd@.len() && (
                                desc_b.id as int) < sym.rd@.len() && sym.rd@[desc_a.id as int] == (
                                SymU64::GmmaDesc {
                                    region: rl.arena_region,
                                    slot_stride: rl.slot_stride,
                                    tile_off: rl.a_off,
                                    sub_off: (32 * ks) as u32,
                                    swizzle: rl.swizzle_a,
                                }) && sym.rd@[desc_b.id as int] == (SymU64::GmmaDesc {
                                    region: rl.arena_region,
                                    slot_stride: rl.slot_stride,
                                    tile_off: rl.b_off,
                                    sub_off: (32 * ks) as u32,
                                    swizzle: rl.swizzle_b,
                                }),
                                _ => false,
                            }
                        })
                    &&& (forall|q: int|
                        start <= q < arrive_empty_pc && !is_compute_pc(&comp, q as usize)
                            ==> pure_line_at(
                            l,
                            *env,
                            #[trigger] lines@[q],
                            sa[q],
                            if q + 1 == arrive_empty_pc {
                                cur_out
                            } else {
                                sa[q + 1]
                            },
                            false,
                        ))
                },
                _ => false,
            }
        },
{
    let mut cur = cur_in;
    let mut pc = start;
    let mut fence_pc_opt: Option<usize> = None;
    let mut step_pcs: Vec<usize> = Vec::new();
    proof {
        lemma_wgmma_pcs_sorted_empty();
    }
    let mut commit_pc_opt: Option<usize> = None;
    let mut wait_pc_opt: Option<usize> = None;
    while pc < arrive_empty_pc
        invariant
            start <= pc <= arrive_empty_pc < lines@.len(),
            sym_at@.len() == pc,
            sym_dims_ok(cur, p),
            pc == start ==> cur == cur_in,
            pc > start ==> sym_at@[start as int] == cur_in,
            1 <= k_steps <= 4,
            step_pcs@.len() <= k_steps as nat,
            forall|k: int| 0 <= k < start ==> sym_at@[k] == old(sym_at)@[k],
            forall|k: int| start <= k < pc ==> sym_dims_ok(#[trigger] sym_at@[k], p),
            fence_pc_opt is Some ==> start <= fence_pc_opt->Some_0 < pc
                && lines@[fence_pc_opt->Some_0 as int] == (FlatPtxLine::Inst {
                inst: KernelInst::WgmmaFence,
            }) && sym_subsumes(
                sym_at@[fence_pc_opt->Some_0 as int],
                if fence_pc_opt->Some_0 + 1 == pc {
                    cur
                } else {
                    sym_at@[(fence_pc_opt->Some_0 + 1) as int]
                },
            ),
            step_pcs@.len() > 0 ==> fence_pc_opt is Some && fence_pc_opt->Some_0 < step_pcs@[0]
                && f_slots_exact_acc(sym_at@[step_pcs@[0] as int], acc_regs@),
            forall|ks: int|
                0 <= ks < step_pcs@.len() ==> {
                    let spc = #[trigger] step_pcs@[ks];
                    let sym = sym_at@[spc as int];
                    &&& start <= spc < pc
                    &&& sym_subsumes(
                        sym,
                        if spc + 1 == pc {
                            cur
                        } else {
                            sym_at@[(spc + 1) as int]
                        },
                    )
                    &&& match lines@[spc as int] {
                        FlatPtxLine::Inst {
                            inst: KernelInst::WgmmaMmaAsyncSsBf16 {
                                d_regs,
                                desc_a,
                                desc_b,
                                n_dim: nd,
                                scale_d,
                                trans_a,
                                trans_b,
                            },
                        } => nd == n_dim && scale_d && !trans_a && !trans_b && d_regs@ == acc_regs@
                            && (desc_a.id as int) < sym.rd@.len() && (desc_b.id as int)
                            < sym.rd@.len() && sym.rd@[desc_a.id as int] == (SymU64::GmmaDesc {
                            region: rl.arena_region,
                            slot_stride: rl.slot_stride,
                            tile_off: rl.a_off,
                            sub_off: (32 * ks) as u32,
                            swizzle: rl.swizzle_a,
                        }) && sym.rd@[desc_b.id as int] == (SymU64::GmmaDesc {
                            region: rl.arena_region,
                            slot_stride: rl.slot_stride,
                            tile_off: rl.b_off,
                            sub_off: (32 * ks) as u32,
                            swizzle: rl.swizzle_b,
                        }),
                        _ => false,
                    }
                },
            wgmma_pcs_sorted(step_pcs@),
            commit_pc_opt is Some ==> {
                let cpc = commit_pc_opt->Some_0;
                step_pcs@.len() == k_steps as nat && step_pcs@[(k_steps - 1) as int] < cpc < pc
                    && lines@[cpc as int] == (FlatPtxLine::Inst {
                    inst: KernelInst::WgmmaCommitGroup,
                }) && sym_subsumes(
                    sym_at@[cpc as int],
                    if cpc + 1 == pc {
                        cur
                    } else {
                        sym_at@[(cpc + 1) as int]
                    },
                )
            },
            wait_pc_opt is Some ==> {
                let wpc = wait_pc_opt->Some_0;
                commit_pc_opt is Some && commit_pc_opt->Some_0 < wpc < pc && lines@[wpc as int] == (
                FlatPtxLine::Inst { inst: KernelInst::WgmmaWaitGroup { max_pending: 0 } })
                    && f_slots_exact_acc(sym_at@[wpc as int], acc_regs@) && sym_subsumes(
                    sym_at@[wpc as int],
                    if wpc + 1 == pc {
                        cur
                    } else {
                        sym_at@[(wpc + 1) as int]
                    },
                )
            },
            forall|q: int|
                start <= q < pc && (fence_pc_opt != Some(q as usize)) && (commit_pc_opt != Some(
                    q as usize,
                )) && (wait_pc_opt != Some(q as usize)) && !(exists|i: int|
                    0 <= i < step_pcs@.len() && (#[trigger] step_pcs@[i]) == q) ==> pure_line_at(
                    l,
                    *env,
                    #[trigger] lines@[q],
                    sym_at@[q],
                    sym_next_at(sym_at@, cur, pc, q),
                    false,
                ) && (fence_pc_opt is Some && (fence_pc_opt->Some_0 as int) < q && (
                wait_pc_opt is None || q < (wait_pc_opt->Some_0 as int)) ==> !line_is_mov_f32(
                    lines@[q],
                )),
        decreases arrive_empty_pc - pc,
    {
        match match_wgmma_line(&lines[pc]) {
            Some(WgmmaLineKind::Fence) => {
                if fence_pc_opt.is_some() {
                    return None;
                }
                fence_pc_opt = Some(pc);
                let next = cur.clone_file();
                proof {
                    lemma_sym_subsumes_eq(cur, next);
                }
                sym_at.push(cur);
                cur = next;
                pc += 1;
            },
            Some(
                WgmmaLineKind::Mma { d_regs, desc_a, desc_b, n_dim: nd, scale_d, trans_a, trans_b },
            ) => {
                if fence_pc_opt.is_none() || commit_pc_opt.is_some() || step_pcs.len()
                    >= k_steps as usize {
                    return None;
                }
                if nd != n_dim || !scale_d || trans_a || trans_b || d_regs.len() != acc_regs.len() {
                    return None;
                }
                let mut di: usize = 0;
                while di < acc_regs.len()
                    invariant
                        0 <= di <= acc_regs@.len() && d_regs@.len() == acc_regs@.len(),
                        forall|k: int| 0 <= k < di ==> d_regs@[k] == acc_regs@[k],
                    decreases acc_regs@.len() - di,
                {
                    if d_regs[di].id != acc_regs[di].id {
                        return None;
                    }
                    di += 1;
                }
                proof {
                    assert(d_regs@ =~= acc_regs@);
                }
                if (desc_a.id as usize) >= cur.rd.len() || (desc_b.id as usize) >= cur.rd.len() {
                    return None;
                }
                let ks = step_pcs.len() as u32;
                let want_a = SymU64::GmmaDesc {
                    region: rl.arena_region,
                    slot_stride: rl.slot_stride,
                    tile_off: rl.a_off,
                    sub_off: 32 * ks,
                    swizzle: rl.swizzle_a,
                };
                let want_b = SymU64::GmmaDesc {
                    region: rl.arena_region,
                    slot_stride: rl.slot_stride,
                    tile_off: rl.b_off,
                    sub_off: 32 * ks,
                    swizzle: rl.swizzle_b,
                };
                if !eq_sym_u64(cur.rd[desc_a.id as usize], want_a) || !eq_sym_u64(
                    cur.rd[desc_b.id as usize],
                    want_b,
                ) {
                    return None;
                }
                if step_pcs.is_empty() && !check_f_slots_exact_acc(&cur, acc_regs) {
                    return None;
                }
                let ghost old_sa = sym_at@;
                let ghost old_cur = cur;
                let ghost old_steps = step_pcs@;
                let next = cur.clone_file();
                proof {
                    lemma_sym_subsumes_eq(cur, next);
                }
                sym_at.push(cur);
                cur = next;
                step_pcs.push(pc);
                proof {
                    lemma_wgmma_pcs_sorted_push(old_steps, pc);
                    let idx = (step_pcs@.len() - 1) as int;
                    assert(step_pcs@[idx] == pc);
                    assert forall|q: int|
                        start <= q < pc + 1 && (fence_pc_opt != Some(q as usize)) && (commit_pc_opt
                            != Some(q as usize)) && (wait_pc_opt != Some(q as usize)) && !(exists|
                            i: int,
                        |
                            0 <= i < step_pcs@.len() && (#[trigger] step_pcs@[i])
                                == q) implies pure_line_at(
                        l,
                        *env,
                        #[trigger] lines@[q],
                        sym_at@[q],
                        sym_next_at(sym_at@, cur, (pc + 1) as usize, q),
                        false,
                    ) by {
                        assert(q != pc);
                        assert(!(exists|i: int|
                            0 <= i < old_steps.len() && (#[trigger] old_steps[i]) == q)) by {
                            if exists|i: int| 0 <= i < old_steps.len() && old_steps[i] == q {
                                let i = choose|i: int|
                                    0 <= i < old_steps.len() && old_steps[i] == q;
                                assert(step_pcs@[i] == q);
                            }
                        }
                        assert(sym_next_at(sym_at@, cur, (pc + 1) as usize, q) == sym_next_at(
                            old_sa,
                            old_cur,
                            pc,
                            q,
                        ));
                    }
                }
                pc += 1;
            },
            Some(WgmmaLineKind::Commit) => {
                if step_pcs.len() != k_steps as usize || commit_pc_opt.is_some() {
                    return None;
                }
                commit_pc_opt = Some(pc);
                let next = cur.clone_file();
                proof {
                    lemma_sym_subsumes_eq(cur, next);
                }
                sym_at.push(cur);
                cur = next;
                pc += 1;
            },
            Some(WgmmaLineKind::Wait0) => {
                if commit_pc_opt.is_none() || wait_pc_opt.is_some() {
                    return None;
                }
                if !check_f_slots_exact_acc(&cur, acc_regs) {
                    return None;
                }
                wait_pc_opt = Some(pc);
                let next = cur.clone_file();
                proof {
                    lemma_sym_subsumes_eq(cur, next);
                }
                sym_at.push(cur);
                cur = next;
                pc += 1;
            },
            None => {
                if fence_pc_opt.is_some() && wait_pc_opt.is_none() {
                    if let FlatPtxLine::Inst { inst: KernelInst::MovF32 { .. } } = lines[pc] {
                        return None;
                    }
                }
                let next = step_pure_line_exec(&cur, &lines[pc], l, env, false)?;
                sym_at.push(cur);
                cur = next;
                pc += 1;
            },
        }
    }
    let fence_pc = fence_pc_opt?;
    let commit_pc = commit_pc_opt?;
    let wait_pc = wait_pc_opt?;
    if step_pcs.len() != k_steps as usize {
        return None;
    }
    let comp = ComputeSites::Wgmma { fence_pc, step_pcs, commit_pc, wait_pc };
    proof {
        reveal(wgmma_pcs_sorted);
        assert forall|q: int|
            fence_pc < q < wait_pc && !is_compute_pc(&comp, q as usize) implies !line_is_mov_f32(
            #[trigger] lines@[q],
        ) by {
            assert(fence_pc_opt != Some(q as usize) && commit_pc_opt != Some(q as usize)
                && wait_pc_opt != Some(q as usize));
            assert(!(exists|i: int| 0 <= i < step_pcs@.len() && (#[trigger] step_pcs@[i]) == q))
                by {
                if exists|i: int| 0 <= i < step_pcs@.len() && step_pcs@[i] == q {
                    let i = choose|i: int| 0 <= i < step_pcs@.len() && step_pcs@[i] == q;
                    match &comp {
                        ComputeSites::Wgmma { step_pcs: s2, .. } => {
                            assert(s2@[i] == q as usize);
                        },
                        _ => {},
                    }
                    assert(is_compute_pc(&comp, q as usize));
                }
            }
        }
        assert forall|q: int|
            start <= q < arrive_empty_pc && !is_compute_pc(&comp, q as usize) implies pure_line_at(
            l,
            *env,
            #[trigger] lines@[q],
            sym_at@[q],
            if q + 1 == arrive_empty_pc {
                cur
            } else {
                sym_at@[q + 1]
            },
            false,
        ) by {
            assert(fence_pc_opt != Some(q as usize) && commit_pc_opt != Some(q as usize)
                && wait_pc_opt != Some(q as usize));
            assert(!(exists|i: int| 0 <= i < step_pcs@.len() && (#[trigger] step_pcs@[i]) == q))
                by {
                if exists|i: int| 0 <= i < step_pcs@.len() && step_pcs@[i] == q {
                    let i = choose|i: int| 0 <= i < step_pcs@.len() && step_pcs@[i] == q;
                    match &comp {
                        ComputeSites::Wgmma { step_pcs: s2, .. } => {
                            assert(s2@[i] == q as usize);
                        },
                        _ => {},
                    }
                    assert(is_compute_pc(&comp, q as usize));
                }
            }
            assert(sym_next_at(sym_at@, cur, arrive_empty_pc, q) == if q + 1 == arrive_empty_pc {
                cur
            } else {
                sym_at@[q + 1]
            });
        }
    }
    Some((cur, comp))
}

/// Walk the epilogue `(loop_exit_pc + 1 .. ret_pc)`, checking `num_acc` bijective global stores.
pub(super) fn walk_epilogue_stores(
    p: &KernelProgram,
    l: &CoreLaunch,
    env: &SymEnv,
    cs: &ContractionSpec,
    kind: PipelineKind,
    lines: &Vec<FlatPtxLine>,
    sym_at: &mut Vec<SymRegFile>,
    cur_in: SymRegFile,
    start: usize,
    ret_pc: usize,
) -> (out: Option<(SymRegFile, Vec<OutStoreSite>)>)
    requires
        start <= ret_pc < lines@.len(),
        old(sym_at)@.len() == start,
        sym_dims_ok(cur_in, p),
        32 <= env.num_threads <= 128 && env.num_threads % 32 == 0,
        match kind {
            PipelineKind::WgmmaSs { n_dim, .. } => 8 <= n_dim <= 64 && n_dim % 2 == 0,
            PipelineKind::MmaSync { m_panels, n_panels, .. } => 1 <= m_panels <= 2 && 1 <= n_panels
                <= 4,
        },
    ensures
        out is Some ==> {
            let (cur_out, stores) = out->Some_0;
            let sa = final(sym_at)@;
            let num_acc = kind.num_acc();
            &&& sa.len() == ret_pc
            &&& sym_dims_ok(cur_out, p)
            &&& (start < ret_pc ==> sa[start as int] == cur_in)
            &&& (forall|k: int| 0 <= k < start ==> sa[k] == old(sym_at)@[k])
            &&& (forall|k: int| start <= k < ret_pc ==> sym_dims_ok(#[trigger] sa[k], p))
            &&& stores@.len() == num_acc
            &&& store_sites_sorted(stores@)
            &&& (forall|i: int|
                0 <= i < num_acc ==> {
                    let st = #[trigger] stores@[i];
                    let sym = sa[st.pc as int];
                    let (want_r, want_c) = kind.acc_offset(st.acc_idx as nat);
                    let expected_f = match env.scale_bits {
                        None => SymF32::Acc(st.acc_idx),
                        Some(sb) => SymF32::ScaledAcc { idx: st.acc_idx, factor_bits: sb },
                    };
                    let want_warp_mul: u32 = match kind {
                        PipelineKind::WgmmaSs { .. } => 16u32,
                        PipelineKind::MmaSync { .. } => 0u32,
                    };
                    &&& start <= st.pc < ret_pc
                    &&& (st.acc_idx as nat) < num_acc
                    &&& sym_subsumes(
                        sym,
                        if st.pc + 1 == ret_pc {
                            cur_out
                        } else {
                            sa[(st.pc + 1) as int]
                        },
                    )
                    &&& (st.addr_rd.id as int) < sym.rd@.len()
                    &&& (st.val_f.id as int) < sym.f@.len()
                    &&& sym.f@[st.val_f.id as int] == expected_f
                    &&& match cs.out_dtype {
                        Storage::F32 => lines@[st.pc as int] == (FlatPtxLine::Inst {
                            inst: KernelInst::StGlobalF32 { addr_rd: st.addr_rd, val_f: st.val_f },
                        }),
                        Storage::Bf16 => match lines@[st.pc as int] {
                            FlatPtxLine::Inst {
                                inst: KernelInst::StGlobalF32AsBf16 { addr_rd, val_f, tmp_h },
                            } => addr_rd == st.addr_rd && val_f == st.val_f && (tmp_h.id as int)
                                < p.reg_h_count as int,
                            _ => false,
                        },
                        _ => false,
                    }
                    &&& match sym.rd@[st.addr_rd.id as int] {
                        SymU64::GlobalOutAddr { buf_id, elem, elem_bytes, extra_bytes } => {
                            let eb = env.out_elem_bytes as int;
                            let dr = want_r - (elem.row.extra_row as int);
                            let dc = want_c - (elem.col.extra_col as int);
                            &&& buf_id == env.out_buf && elem_bytes == env.out_elem_bytes
                            &&& flat_out_in_bounds_spec(*env, elem)
                            &&& elem.row.warp_mul == want_warp_mul && elem.row.use_quad
                            &&& elem.col.use_pair
                            &&& dr >= 0 && dc >= 0
                            &&& if dr == 0 {
                                extra_bytes as int == dc * eb
                            } else {
                                match cs.n_dim {
                                    DimSource::Const(nv) => extra_bytes as int == (dr * (nv as int)
                                        + dc) * eb,
                                    _ => false,
                                }
                            }
                        },
                        _ => false,
                    }
                })
            &&& (forall|a: u32| (a as nat) < num_acc ==> #[trigger] has_store_site(stores@, a))
            &&& (forall|q: int|
                start <= q < ret_pc && !(exists|i: int|
                    0 <= i < num_acc && (#[trigger] stores@[i]).pc == q) ==> pure_line_at(
                    l,
                    *env,
                    #[trigger] lines@[q],
                    sa[q],
                    if q + 1 == ret_pc {
                        cur_out
                    } else {
                        sa[q + 1]
                    },
                    true,
                ))
        },
{
    let num_acc: usize = match kind {
        PipelineKind::WgmmaSs { n_dim, .. } => (n_dim / 2) as usize,
        PipelineKind::MmaSync { m_panels, n_panels, .. } => {
            assert(4 * (m_panels as int) * (n_panels as int) <= 32) by (nonlinear_arith)
                requires
                    1 <= m_panels <= 2 && 1 <= n_panels <= 4,
            ;
            (4 * m_panels * n_panels) as usize
        },
    };
    let mut seen: Vec<bool> = vec![false; num_acc];
    let mut stores: Vec<OutStoreSite> = Vec::new();
    proof {
        lemma_store_sites_sorted_empty();
    }
    let mut cur = cur_in;
    let mut pc = start;
    while pc < ret_pc
        invariant
            start <= pc <= ret_pc < lines@.len(),
            sym_at@.len() == pc,
            sym_dims_ok(cur, p),
            pc == start ==> cur == cur_in,
            pc > start ==> sym_at@[start as int] == cur_in,
            num_acc as nat == kind.num_acc() && seen@.len() == num_acc,
            32 <= env.num_threads <= 128 && env.num_threads % 32 == 0,
            match kind {
                PipelineKind::WgmmaSs { n_dim, .. } => 8 <= n_dim <= 64 && n_dim % 2 == 0,
                PipelineKind::MmaSync { m_panels, n_panels, .. } => 1 <= m_panels <= 2 && 1
                    <= n_panels <= 4,
            },
            forall|k: int| 0 <= k < start ==> sym_at@[k] == old(sym_at)@[k],
            forall|k: int| start <= k < pc ==> sym_dims_ok(#[trigger] sym_at@[k], p),
            store_sites_sorted(stores@),
            forall|i: int|
                0 <= i < stores@.len() ==> {
                    let st = #[trigger] stores@[i];
                    let sym = sym_at@[st.pc as int];
                    let (want_r, want_c) = kind.acc_offset(st.acc_idx as nat);
                    let expected_f = match env.scale_bits {
                        None => SymF32::Acc(st.acc_idx),
                        Some(sb) => SymF32::ScaledAcc { idx: st.acc_idx, factor_bits: sb },
                    };
                    let want_warp_mul: u32 = match kind {
                        PipelineKind::WgmmaSs { .. } => 16u32,
                        PipelineKind::MmaSync { .. } => 0u32,
                    };
                    &&& start <= st.pc < pc
                    &&& (st.acc_idx as nat) < num_acc
                    &&& sym_subsumes(
                        sym,
                        if st.pc + 1 == pc {
                            cur
                        } else {
                            sym_at@[(st.pc + 1) as int]
                        },
                    )
                    &&& (st.addr_rd.id as int) < sym.rd@.len()
                    &&& (st.val_f.id as int) < sym.f@.len()
                    &&& sym.f@[st.val_f.id as int] == expected_f
                    &&& match cs.out_dtype {
                        Storage::F32 => lines@[st.pc as int] == (FlatPtxLine::Inst {
                            inst: KernelInst::StGlobalF32 { addr_rd: st.addr_rd, val_f: st.val_f },
                        }),
                        Storage::Bf16 => match lines@[st.pc as int] {
                            FlatPtxLine::Inst {
                                inst: KernelInst::StGlobalF32AsBf16 { addr_rd, val_f, tmp_h },
                            } => addr_rd == st.addr_rd && val_f == st.val_f && (tmp_h.id as int)
                                < p.reg_h_count as int,
                            _ => false,
                        },
                        _ => false,
                    }
                    &&& match sym.rd@[st.addr_rd.id as int] {
                        SymU64::GlobalOutAddr { buf_id, elem, elem_bytes, extra_bytes } => {
                            let eb = env.out_elem_bytes as int;
                            let dr = want_r - (elem.row.extra_row as int);
                            let dc = want_c - (elem.col.extra_col as int);
                            &&& buf_id == env.out_buf && elem_bytes == env.out_elem_bytes
                            &&& flat_out_in_bounds_spec(*env, elem)
                            &&& elem.row.warp_mul == want_warp_mul && elem.row.use_quad
                            &&& elem.col.use_pair
                            &&& dr >= 0 && dc >= 0
                            &&& if dr == 0 {
                                extra_bytes as int == dc * eb
                            } else {
                                match cs.n_dim {
                                    DimSource::Const(nv) => extra_bytes as int == (dr * (nv as int)
                                        + dc) * eb,
                                    _ => false,
                                }
                            }
                        },
                        _ => false,
                    }
                },
            forall|a: int|
                0 <= a < num_acc && seen@[a] ==> exists|i: int|
                    0 <= i < stores@.len() && (#[trigger] stores@[i]).acc_idx == a as u32,
            forall|q: int|
                start <= q < pc && !(exists|i: int|
                    0 <= i < stores@.len() && (#[trigger] stores@[i]).pc == q) ==> pure_line_at(
                    l,
                    *env,
                    #[trigger] lines@[q],
                    sym_at@[q],
                    sym_next_at(sym_at@, cur, pc, q),
                    true,
                ),
        decreases ret_pc - pc,
    {
        let is_store =
            matches!(
            lines[pc],
            FlatPtxLine::Inst {
                inst: KernelInst::StGlobalF32 { .. } | KernelInst::StGlobalF32AsBf16 { .. }
            }
        );
        if is_store {
            let mut found: Option<(u32, Reg64, RegF32)> = None;
            let mut ai: usize = 0;
            while ai < num_acc
                invariant
                    0 <= ai <= num_acc && num_acc as nat == kind.num_acc(),
                    start <= pc < ret_pc < lines@.len(),
                    32 <= env.num_threads <= 128 && env.num_threads % 32 == 0,
                    match kind {
                        PipelineKind::WgmmaSs { n_dim, .. } => 8 <= n_dim <= 64 && n_dim % 2 == 0,
                        PipelineKind::MmaSync { m_panels, n_panels, .. } => 1 <= m_panels <= 2 && 1
                            <= n_panels <= 4,
                    },
                    found is Some ==> {
                        let (acc_idx, addr_rd, val_f) = found->Some_0;
                        let (want_r, want_c) = kind.acc_offset(acc_idx as nat);
                        let expected_f = match env.scale_bits {
                            None => SymF32::Acc(acc_idx),
                            Some(sb) => SymF32::ScaledAcc { idx: acc_idx, factor_bits: sb },
                        };
                        let want_warp_mul: u32 = match kind {
                            PipelineKind::WgmmaSs { .. } => 16u32,
                            PipelineKind::MmaSync { .. } => 0u32,
                        };
                        &&& (acc_idx as nat) < num_acc
                        &&& (addr_rd.id as int) < cur.rd@.len()
                        &&& (val_f.id as int) < cur.f@.len()
                        &&& cur.f@[val_f.id as int] == expected_f
                        &&& match cs.out_dtype {
                            Storage::F32 => lines@[pc as int] == (FlatPtxLine::Inst {
                                inst: KernelInst::StGlobalF32 { addr_rd, val_f },
                            }),
                            Storage::Bf16 => match lines@[pc as int] {
                                FlatPtxLine::Inst {
                                    inst: KernelInst::StGlobalF32AsBf16 {
                                        addr_rd: a2,
                                        val_f: v2,
                                        tmp_h,
                                    },
                                } => a2 == addr_rd && v2 == val_f && (tmp_h.id as int)
                                    < p.reg_h_count as int,
                                _ => false,
                            },
                            _ => false,
                        }
                        &&& match cur.rd@[addr_rd.id as int] {
                            SymU64::GlobalOutAddr { buf_id, elem, elem_bytes, extra_bytes } => {
                                let eb = env.out_elem_bytes as int;
                                let dr = want_r - (elem.row.extra_row as int);
                                let dc = want_c - (elem.col.extra_col as int);
                                &&& buf_id == env.out_buf && elem_bytes == env.out_elem_bytes
                                &&& flat_out_in_bounds_spec(*env, elem)
                                &&& elem.row.warp_mul == want_warp_mul && elem.row.use_quad
                                &&& elem.col.use_pair
                                &&& dr >= 0 && dc >= 0
                                &&& if dr == 0 {
                                    extra_bytes as int == dc * eb
                                } else {
                                    match cs.n_dim {
                                        DimSource::Const(nv) => extra_bytes as int == (dr * (
                                        nv as int) + dc) * eb,
                                        _ => false,
                                    }
                                }
                            },
                            _ => false,
                        }
                    },
                decreases num_acc - ai,
            {
                if let Some((addr_rd, val_f)) = check_store_site_exec(
                    env,
                    cs,
                    kind,
                    &cur,
                    &lines[pc],
                    ai as u32,
                    p.reg_h_count,
                ) {
                    found = Some((ai as u32, addr_rd, val_f));
                    break;
                }
                ai += 1;
            }
            let (acc_idx, addr_rd, val_f) = found?;
            if seen[acc_idx as usize] {
                return None;
            }
            let ghost old_sa = sym_at@;
            let ghost old_cur = cur;
            let ghost old_stores = stores@;
            let ghost old_seen = seen@;
            seen.set(acc_idx as usize, true);
            let next = cur.clone_file();
            proof {
                lemma_sym_subsumes_eq(cur, next);
            }
            sym_at.push(cur);
            cur = next;
            let item = OutStoreSite { pc, acc_idx, addr_rd, val_f };
            stores.push(item);
            proof {
                lemma_store_sites_sorted_push(old_stores, item);
                let idx = (stores@.len() - 1) as int;
                assert(stores@[idx].pc == pc && stores@[idx].acc_idx == acc_idx);
                assert forall|a: int| 0 <= a < num_acc && seen@[a] implies exists|i: int|
                    0 <= i < stores@.len() && (#[trigger] stores@[i]).acc_idx == a as u32 by {
                    if a == acc_idx as int {
                        assert(stores@[idx].acc_idx == a as u32);
                    } else {
                        assert(old_seen[a]);
                        let i = choose|i: int|
                            0 <= i < old_stores.len() && old_stores[i].acc_idx == a as u32;
                        assert(stores@[i].acc_idx == a as u32);
                    }
                }
                assert forall|q: int|
                    start <= q < pc + 1 && !(exists|i: int|
                        0 <= i < stores@.len() && (#[trigger] stores@[i]).pc
                            == q) implies pure_line_at(
                    l,
                    *env,
                    #[trigger] lines@[q],
                    sym_at@[q],
                    sym_next_at(sym_at@, cur, (pc + 1) as usize, q),
                    true,
                ) by {
                    assert(q != pc);
                    assert(!(exists|i: int|
                        0 <= i < old_stores.len() && (#[trigger] old_stores[i]).pc == q)) by {
                        if exists|i: int| 0 <= i < old_stores.len() && old_stores[i].pc == q {
                            let i = choose|i: int|
                                0 <= i < old_stores.len() && old_stores[i].pc == q;
                            assert(stores@[i].pc == q);
                        }
                    }
                    assert(sym_next_at(sym_at@, cur, (pc + 1) as usize, q) == sym_next_at(
                        old_sa,
                        old_cur,
                        pc,
                        q,
                    ));
                }
            }
            pc += 1;
        } else {
            let next = step_pure_line_exec(&cur, &lines[pc], l, env, true)?;
            sym_at.push(cur);
            cur = next;
            pc += 1;
        }
    }
    if stores.len() != num_acc {
        return None;
    }
    let mut ai: usize = 0;
    while ai < num_acc
        invariant
            0 <= ai <= num_acc && seen@.len() == num_acc,
            forall|k: int| 0 <= k < ai ==> seen@[k],
        decreases num_acc - ai,
    {
        if !seen[ai] {
            return None;
        }
        ai += 1;
    }
    proof {
        reveal(has_store_site);
        assert forall|a: u32| (a as nat) < num_acc implies #[trigger] has_store_site(
            stores@,
            a,
        ) by {
            assert(seen@[a as int]);
        }
    }
    Some((cur, stores))
}

} // verus!
