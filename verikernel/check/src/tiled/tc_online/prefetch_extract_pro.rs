//! Verified executable extractor for the `stages - 1` prologue TMA prefetch
//! (`pf_pro_valid` up to `loop_hdr_pc`), split into slot loop and tail scan.
use super::prefetch_extract_init::*;
use super::prefetch_extract_pro_slot::*;
use super::prefetch_extract_util::*;
use super::prefetch_layout::*;
use super::prefetch_plan::*;
use super::prefetch_plan_ctrl::*;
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

/// Extract all `stages - 1` prologue slots inside `(pro_br_pc .. pro_join_pc)`.
fn pf_extract_pro_slots(
    p: &KernelProgram,
    l: &CoreLaunch,
    lay: &PrefetchLayout,
    env: &PfSymEnv,
    lines: &Vec<FlatPtxLine>,
    sym_at: &mut Vec<PfSymFile>,
    cur_in: PfSymFile,
    pro_br_pc: usize,
    pro_join_pc: usize,
) -> (out: Option<(Vec<PfProSlot>, PfSymFile)>)
    requires
        pro_br_pc + 1 < pro_join_pc < lines@.len(),
        old(sym_at)@.len() == pro_br_pc + 1,
        pf_sym_dims_ok(cur_in, p),
        pf_sym_subsumes(old(sym_at)@[pro_br_pc as int], cur_in),
        2 <= lay.stages <= 16,
        (lay.stages as int) * (lay.slot_stride as int) <= 1048576,
        lay.b_off < lay.slot_stride,
    ensures
        out is Some ==> {
            let (pro_slots, cur_out) = out->Some_0;
            let sa = final(sym_at)@;
            let pref = (lay.stages - 1) as nat;
            &&& sa.len() == pro_join_pc
            &&& pf_sym_dims_ok(cur_out, p)
            &&& (forall|k: int| 0 <= k <= pro_br_pc ==> sa[k] == old(sym_at)@[k])
            &&& (forall|k: int| pro_br_pc < k < pro_join_pc ==> pf_sym_dims_ok(#[trigger] sa[k], p))
            &&& pf_sym_subsumes(sa[pro_br_pc as int], sa[pro_br_pc as int + 1])
            &&& pro_slots@.len() == pref
            &&& pro_slots@[pref as int - 1].expect_pc + 1 == pro_join_pc
            &&& (forall|s: int|
                0 <= s < pref ==> {
                    let ps = #[trigger] pro_slots@[s];
                    &&& (s > 0 ==> pro_slots@[s - 1].expect_pc < ps.a_pc)
                    &&& ps.expect_pc < pro_join_pc
                    &&& (s + 1 < pref ==> ps.expect_pc + 1 < pro_join_pc)
                    &&& pf_pro_slot_ok(
                        *lay,
                        lines@,
                        sa,
                        ps,
                        s,
                        pro_br_pc,
                        pro_join_pc,
                        if s + 1 == pref {
                            cur_out
                        } else {
                            sa[ps.expect_pc as int + 1]
                        },
                    )
                })
            &&& pf_pro_pure_except(
                l,
                *env,
                lines@,
                sa,
                pro_slots@,
                pro_br_pc as int,
                pro_join_pc as int,
            )
        },
{
    let mut cur = cur_in;
    let mut pc = pro_br_pc + 1;
    let pref = (lay.stages - 1) as usize;
    let mut pro_slots: Vec<PfProSlot> = Vec::with_capacity(pref);
    let mut s: usize = 0;
    proof {
        reveal(pf_pro_pure_except);
    }
    while s < pref
        invariant
            0 <= s <= pref == (lay.stages - 1) as usize,
            2 <= lay.stages <= 16,
            (lay.stages as int) * (lay.slot_stride as int) <= 1048576,
            lay.b_off < lay.slot_stride,
            pro_br_pc < pc <= pro_join_pc < lines@.len(),
            sym_at@.len() == pc,
            pf_sym_dims_ok(cur, p),
            forall|k: int| 0 <= k <= pro_br_pc ==> sym_at@[k] == old(sym_at)@[k],
            forall|k: int| pro_br_pc < k < pc ==> pf_sym_dims_ok(#[trigger] sym_at@[k], p),
            s == 0 ==> pc == pro_br_pc + 1 && pf_sym_subsumes(sym_at@[pro_br_pc as int], cur),
            s > 0 ==> pc > pro_br_pc + 1 && pf_sym_subsumes(
                sym_at@[pro_br_pc as int],
                sym_at@[pro_br_pc as int + 1],
            ) && pro_slots@[s as int - 1].expect_pc + 1 == pc,
            pro_slots@.len() == s,
            forall|si: int|
                0 <= si < s ==> {
                    let ps = #[trigger] pro_slots@[si];
                    &&& (si > 0 ==> pro_slots@[si - 1].expect_pc < ps.a_pc)
                    &&& ps.expect_pc < pc
                    &&& (si + 1 < s ==> ps.expect_pc + 1 < pc)
                    &&& pf_pro_slot_ok(
                        *lay,
                        lines@,
                        sym_at@,
                        ps,
                        si,
                        pro_br_pc,
                        pro_join_pc,
                        if ps.expect_pc + 1 == pc {
                            cur
                        } else {
                            sym_at@[ps.expect_pc as int + 1]
                        },
                    )
                },
            pf_pro_pure_except(l, *env, lines@, sym_at@, pro_slots@, pro_br_pc as int, pc as int),
        decreases pref - s,
    {
        if pc >= pro_join_pc {
            return None;
        }
        let ghost sa_before = sym_at@;
        let ghost cur_before = cur;
        let (ps, next_cur) = pf_extract_one_pro_slot(
            p,
            l,
            lay,
            env,
            lines,
            sym_at,
            cur,
            s,
            pro_br_pc,
            pc,
            pro_join_pc,
        )?;
        proof {
            let trace = PfProTrace {
                lines: lines@,
                before: sa_before,
                after: sym_at@,
                br_pc: pro_br_pc,
            };
            assert forall|si: int| 0 <= si < s implies pf_pro_slot_ok(
                *lay,
                lines@,
                sym_at@,
                #[trigger] pro_slots@[si],
                si,
                pro_br_pc,
                pro_join_pc,
                sym_at@[pro_slots@[si].expect_pc as int + 1],
            ) by {
                let psi = pro_slots@[si];
                let old_next = if psi.expect_pc + 1 == pc {
                    cur_before
                } else {
                    sa_before[psi.expect_pc as int + 1]
                };
                assert(old_next == sym_at@[psi.expect_pc as int + 1]);
                lemma_pro_slot_ok_extend(*lay, trace, psi, si, pro_join_pc, old_next);
            }
            lemma_pro_pure_extend(l, *env, trace, pro_slots@, pc as int, ps);
        }
        pro_slots.push(ps);
        cur = next_cur;
        pc = ps.expect_pc + 1;
        s += 1;
    }
    if pc != pro_join_pc {
        return None;
    }
    Some((pro_slots, cur))
}

/// Scan pure lines from `pro_join_pc` until the loop-header `Label` at `loop_hdr_pc`.
fn pf_extract_pro_tail(
    p: &KernelProgram,
    l: &CoreLaunch,
    env: &PfSymEnv,
    lines: &Vec<FlatPtxLine>,
    sym_at: &mut Vec<PfSymFile>,
    pro_join_pc: usize,
    join_sym: PfSymFile,
) -> (out: Option<(usize, PfSymFile)>)
    requires
        pro_join_pc < lines@.len(),
        old(sym_at)@.len() == pro_join_pc,
        pf_sym_dims_ok(join_sym, p),
    ensures
        out is Some ==> {
            let (loop_hdr_pc, mid_at_hdr) = out->Some_0;
            let sa = final(sym_at)@;
            &&& pro_join_pc < loop_hdr_pc < lines@.len()
            &&& sa.len() == loop_hdr_pc
            &&& pf_sym_dims_ok(mid_at_hdr, p)
            &&& (forall|k: int| 0 <= k < pro_join_pc ==> sa[k] == old(sym_at)@[k])
            &&& (forall|k: int|
                pro_join_pc <= k < loop_hdr_pc ==> pf_sym_dims_ok(#[trigger] sa[k], p))
            &&& sa[pro_join_pc as int] == join_sym
            &&& (forall|pc: int|
                pro_join_pc <= pc < loop_hdr_pc - 1 ==> pf_pure_line_ok(
                    l,
                    *env,
                    #[trigger] lines@[pc],
                    sa[pc],
                    sa[pc + 1],
                ))
            &&& pf_pure_line_ok(
                l,
                *env,
                lines@[loop_hdr_pc as int - 1],
                sa[loop_hdr_pc as int - 1],
                mid_at_hdr,
            )
        },
{
    let mut scan = pro_join_pc;
    let mut cur_post = join_sym;
    while scan < lines.len()
        invariant
            pro_join_pc <= scan <= lines@.len(),
            sym_at@.len() == scan,
            pf_sym_dims_ok(cur_post, p),
            forall|k: int| 0 <= k < pro_join_pc ==> sym_at@[k] == old(sym_at)@[k],
            forall|k: int| pro_join_pc <= k < scan ==> pf_sym_dims_ok(#[trigger] sym_at@[k], p),
            scan == pro_join_pc ==> cur_post == join_sym,
            scan > pro_join_pc ==> sym_at@[pro_join_pc as int] == join_sym,
            forall|q: int|
                pro_join_pc <= q < scan ==> pf_pure_line_ok(
                    l,
                    *env,
                    #[trigger] lines@[q],
                    sym_at@[q],
                    if q + 1 == scan {
                        cur_post
                    } else {
                        sym_at@[q + 1]
                    },
                ),
        decreases lines@.len() - scan,
    {
        if scan > pro_join_pc && matches!(lines[scan], FlatPtxLine::Label { .. }) {
            return Some((scan, cur_post));
        }
        let next = pf_step_pure_line(&cur_post, &lines[scan], l, env)?;
        proof {
            reveal(pf_pure_line_ok);
        }
        sym_at.push(cur_post);
        cur_post = next;
        scan += 1;
    }
    None
}

/// Extract and verify the `stages - 1` prologue TMA prefetch and step up to `loop_hdr_pc`.
pub(super) fn pf_extract_pro(
    p: &KernelProgram,
    l: &CoreLaunch,
    lay: &PrefetchLayout,
    env: &PfSymEnv,
    lines: &Vec<FlatPtxLine>,
    sym_at: &mut Vec<PfSymFile>,
    barsync_pc: usize,
    cur_after_bar: PfSymFile,
) -> (out: Option<PfProOut>)
    requires
        barsync_pc + 1 < lines@.len(),
        old(sym_at)@.len() == barsync_pc + 1,
        pf_sym_dims_ok(cur_after_bar, p),
        2 <= lay.stages <= 16,
        (lay.stages as int) * (lay.slot_stride as int) <= 1048576,
        lay.b_off < lay.slot_stride,
        pf_env_matches_lay(*env, *lay),
    ensures
        out is Some ==> {
            let o = out->Some_0;
            let sa = final(sym_at)@;
            let pref = (lay.stages - 1) as nat;
            &&& barsync_pc < o.pro_br_pc < o.pro_join_pc < o.loop_hdr_pc < lines@.len()
            &&& sa.len() == o.loop_hdr_pc
            &&& pf_sym_dims_ok(o.mid_at_hdr, p)
            &&& (forall|k: int| 0 <= k <= barsync_pc ==> sa[k] == old(sym_at)@[k])
            &&& (forall|k: int|
                barsync_pc < k < o.loop_hdr_pc ==> pf_sym_dims_ok(#[trigger] sa[k], p))
            &&& sa[barsync_pc as int + 1] == cur_after_bar
            &&& (forall|pc: int|
                barsync_pc < pc < o.pro_br_pc ==> pf_pure_line_ok(
                    l,
                    *env,
                    #[trigger] lines@[pc],
                    sa[pc],
                    sa[pc + 1],
                ))
            &&& (o.pro_br_pred.id as int) < sa[o.pro_br_pc as int].p@.len()
            &&& sa[o.pro_br_pc as int].p@[o.pro_br_pred.id as int] == PfSymPred::IsLeader
            &&& pf_branch_if_neg(lines@, o.pro_br_pc as int, o.pro_br_pred, o.pro_join_pc as int)
            &&& pf_sym_subsumes(sa[o.pro_br_pc as int], sa[o.pro_br_pc as int + 1])
            &&& pf_sym_subsumes(sa[o.pro_br_pc as int], sa[o.pro_join_pc as int])
            &&& o.pro_slots@.len() == pref
            &&& (forall|s: int|
                0 <= s < pref ==> {
                    let ps = #[trigger] o.pro_slots@[s];
                    &&& (s > 0 ==> o.pro_slots@[s - 1].expect_pc < ps.a_pc)
                    &&& pf_pro_slot_ok(
                        *lay,
                        lines@,
                        sa,
                        ps,
                        s,
                        o.pro_br_pc,
                        o.pro_join_pc,
                        sa[ps.expect_pc as int + 1],
                    )
                })
            &&& (forall|pc: int|
                o.pro_br_pc < pc < o.pro_join_pc && !(exists|s: int|
                    0 <= s < pref && (o.pro_slots@[s].a_pc == pc || o.pro_slots@[s].b_pc == pc
                        || o.pro_slots@[s].expect_pc == pc)) ==> pf_pure_line_ok(
                    l,
                    *env,
                    lines@[pc],
                    sa[pc],
                    sa[pc + 1],
                ))
            &&& (forall|pc: int|
                o.pro_join_pc <= pc < o.loop_hdr_pc - 1 ==> pf_pure_line_ok(
                    l,
                    *env,
                    #[trigger] lines@[pc],
                    sa[pc],
                    sa[pc + 1],
                ))
            &&& pf_pure_line_ok(
                l,
                *env,
                lines@[o.loop_hdr_pc as int - 1],
                sa[o.loop_hdr_pc as int - 1],
                o.mid_at_hdr,
            )
        },
{
    let (pro_br_pc, pro_br_pred, pro_join_pc, cur_br) = pf_step_until_branch_if(
        p,
        l,
        env,
        lines,
        sym_at,
        cur_after_bar,
        barsync_pc + 1,
    )?;
    if (pro_br_pred.id as usize) >= cur_br.p.len() || !eq_pf_pred(
        cur_br.p[pro_br_pred.id as usize],
        PfSymPred::IsLeader,
    ) || lines.len() - pro_join_pc <= 2 || pro_join_pc <= pro_br_pc + 1
        || !matches!(lines[pro_join_pc], FlatPtxLine::Label { .. }) {
        return None;
    }
    let br_saved = cur_br.clone_file();
    let cur_slots_in = cur_br.clone_file();
    sym_at.push(cur_br);
    let ghost sa_br = sym_at@;
    let (pro_slots, cur_end) = pf_extract_pro_slots(
        p,
        l,
        lay,
        env,
        lines,
        sym_at,
        cur_slots_in,
        pro_br_pc,
        pro_join_pc,
    )?;
    let ghost sa_pre = sym_at@;
    let join_sym = pf_sym_meet(&br_saved, &cur_end);
    let (loop_hdr_pc, mid_at_hdr) = pf_extract_pro_tail(
        p,
        l,
        env,
        lines,
        sym_at,
        pro_join_pc,
        join_sym,
    )?;
    proof {
        let pref = (lay.stages - 1) as nat;
        assert(forall|k: int| 0 <= k <= pro_br_pc ==> sym_at@[k] == sa_br[k]);
        assert(forall|k: int| 0 <= k < pro_join_pc ==> sym_at@[k] == sa_pre[k]);
        assert(pf_sym_subsumes(sym_at@[pro_br_pc as int], sym_at@[pro_join_pc as int]));
        assert forall|si: int| 0 <= si < pref implies pf_pro_slot_ok(
            *lay,
            lines@,
            sym_at@,
            #[trigger] pro_slots@[si],
            si,
            pro_br_pc,
            pro_join_pc,
            sym_at@[pro_slots@[si].expect_pc as int + 1],
        ) by {
            let psi = pro_slots@[si];
            if si + 1 == pref {
                reveal(pf_pro_slot_ok);
                assert(pf_sym_subsumes(sa_pre[psi.expect_pc as int], cur_end));
                assert(pf_sym_subsumes(cur_end, join_sym));
            } else {
                lemma_pro_slot_ok_extend(
                    *lay,
                    PfProTrace { lines: lines@, before: sa_pre, after: sym_at@, br_pc: pro_br_pc },
                    psi,
                    si,
                    pro_join_pc,
                    sa_pre[psi.expect_pc as int + 1],
                );
            }
        }
        reveal(pf_pro_pure_except);
    }
    Some(PfProOut { pro_br_pc, pro_br_pred, pro_slots, pro_join_pc, loop_hdr_pc, mid_at_hdr })
}

} // verus!
