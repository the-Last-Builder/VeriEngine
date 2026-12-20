//! Prefetch slot layout, bounds and register lifetimes.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_prologue_aux::*;
use super::cta_prologue_inv::*;
use super::cta_prologue_load::*;
use super::cta_tma_kv::*;
use super::plan_extract::*;
use super::plan_pat::*;
use super::plan_prologue::*;
use super::plan_types::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

/// Extract KV-prefetch scratch register bounds and disjointness (single reveal).
pub(super) proof fn lemma_kv_pref_regs_plan(ctx: TcCtaCtx)
    requires
        ctx.wf(),
    ensures
        ({
            let pm = &ctx.pm;
            let pr = persist_r_ids(&ctx.plan.regs);
            let nr = ctx.p.reg_r_count as int;
            &&& !pr.contains(pm.kv_ring_p_r.id) && !pr.contains(pm.pref_j_r.id) && !pr.contains(
                pm.pref_s_r.id,
            )
            &&& !pr.contains(pm.pref_f_r.id) && !pr.contains(pm.pref_e_r.id) && !pr.contains(
                pm.pref_v_r.id,
            )
            &&& (pm.kv_ring_p_r.id as int) < nr && (pm.pref_j_r.id as int) < nr && (
            pm.pref_s_r.id as int) < nr
            &&& (pm.pref_f_r.id as int) < nr && (pm.pref_e_r.id as int) < nr && (
            pm.pref_v_r.id as int) < nr
            &&& pm.kv_ring_p_r.id != pm.pref_j_r.id && pm.kv_ring_p_r.id != pm.pref_s_r.id
            &&& pm.kv_ring_p_r.id != pm.pref_f_r.id && pm.kv_ring_p_r.id != pm.pref_e_r.id
                && pm.kv_ring_p_r.id != pm.pref_v_r.id
            &&& pm.pref_j_r.id != pm.pref_s_r.id && pm.pref_j_r.id != pm.pref_f_r.id
            &&& pm.pref_j_r.id != pm.pref_e_r.id && pm.pref_j_r.id != pm.pref_v_r.id
            &&& pm.pref_f_r.id != pm.pref_e_r.id && pm.pref_f_r.id != pm.pref_v_r.id
            &&& (ctx.geo().stages >= 3 ==> !pr.contains(pm.pref_k_r.id) && (pm.pref_k_r.id as int)
                < nr && pm.pref_k_r.id != pm.kv_ring_p_r.id && pm.pref_k_r.id != pm.pref_j_r.id
                && pm.pref_k_r.id != pm.pref_f_r.id && pm.pref_k_r.id != pm.pref_v_r.id)
            &&& (ctx.geo().d_halves == 2 ==> !pr.contains(pm.pref_h1_r.id) && (
            pm.pref_h1_r.id as int) < nr && pm.pref_h1_r.id != pm.kv_ring_p_r.id && pm.pref_h1_r.id
                != pm.pref_j_r.id && pm.pref_h1_r.id != pm.pref_f_r.id && pm.pref_h1_r.id
                != pm.pref_v_r.id && (ctx.geo().stages >= 3 ==> pm.pref_h1_r.id != pm.pref_k_r.id))
            &&& pm.top_p.id != ctx.plan.regs.is_leader.id && (pm.top_p.id as int)
                < ctx.p.reg_p_count as int
        }),
{
    lemma_prologue_geo_facts(ctx);
    lemma_plan_extract_prologue(ctx);
    reveal(tc_prologue_valid);
}

/// Recursive monotonicity of KV prologue prefetch slot bounds (`s < s2 ==> end[s] < pc[s2]`).
pub(super) proof fn lemma_kv_pref_mono(ctx: TcCtaCtx, s: int, s2: int)
    requires
        ctx.wf(),
        0 <= s < s2 < (ctx.geo().stages as int) - 1,
        ctx.pm.kv_pref_pcs@.len() == (ctx.geo().stages - 1) as nat && ctx.pm.kv_pref_ends@.len()
            == (ctx.geo().stages - 1) as nat,
        forall|k: int|
            0 <= k < (ctx.geo().stages as int) - 1 ==> kv_pref_slot_valid(
                ctx.lines(),
                ctx.geo(),
                &ctx.plan.regs,
                &ctx.pm,
                k as u32,
                (#[trigger] ctx.pm.kv_pref_pcs@[k]) as int,
                ctx.pm.kv_pref_ends@[k] as int,
            ) && (k + 1 < (ctx.geo().stages as int) - 1 ==> ctx.pm.kv_pref_pcs@[k + 1] as int
                == ctx.pm.kv_pref_ends@[k] as int + 1),
    ensures
        (ctx.pm.kv_pref_ends@[s] as int) < (ctx.pm.kv_pref_pcs@[s2] as int),
    decreases s2 - s,
{
    let prev = s2 - 1;
    assert(kv_pref_slot_valid(
        ctx.lines(),
        ctx.geo(),
        &ctx.plan.regs,
        &ctx.pm,
        prev as u32,
        ctx.pm.kv_pref_pcs@[prev] as int,
        ctx.pm.kv_pref_ends@[prev] as int,
    ));
    assert(ctx.pm.kv_pref_pcs@[s2] as int == ctx.pm.kv_pref_ends@[prev] as int + 1);
    if s + 1 < s2 {
        lemma_kv_pref_mono(ctx, s, s2 - 1);
        assert(kv_pref_slot_valid(
            ctx.lines(),
            ctx.geo(),
            &ctx.plan.regs,
            &ctx.pm,
            (s2 - 1) as u32,
            ctx.pm.kv_pref_pcs@[s2 - 1] as int,
            ctx.pm.kv_pref_ends@[s2 - 1] as int,
        ));
        reveal(kv_pref_slot_valid);
    }
}

/// Find the unique KV prefetch slot `s in 0..stages-1` containing `pc`.
pub(super) proof fn lemma_kv_pref_slot_index(ctx: TcCtaCtx, pc: int) -> (s: int)
    requires
        ctx.wf(),
        ctx.pm.q_load_end_pc as int + 1 <= pc < ctx.pm.q_wait_pc as int - 1,
    ensures
        0 <= s < (ctx.geo().stages as int) - 1,
        ctx.pm.kv_pref_pcs@[s] as int <= pc <= ctx.pm.kv_pref_ends@[s] as int,
        forall|s2: int| 0 <= s2 < s ==> (#[trigger] ctx.pm.kv_pref_ends@[s2] as int) < pc,
        forall|s2: int|
            s < s2 < (ctx.geo().stages as int) - 1 ==> pc < (
            #[trigger] ctx.pm.kv_pref_pcs@[s2] as int),
{
    lemma_prologue_geo_facts(ctx);
    lemma_prologue_pc_order(ctx);
    lemma_load_block_plan(ctx);
    let pref = (ctx.geo().stages as int) - 1;
    let s = lemma_find_kv_pref_slot(ctx, pc, 0);
    assert forall|s2: int| s < s2 < pref implies pc < (
    #[trigger] ctx.pm.kv_pref_pcs@[s2] as int) by {
        lemma_kv_pref_mono(ctx, s, s2);
    }
    s
}

/// The two scratch values remain live until the arrival at the end of the slot.
pub(super) open spec fn tc_prefetch_registers_disjoint(ctx: TcCtaCtx) -> bool {
    let pm = &ctx.pm;
    let slot = pm.pref_s_r.id;
    let empty = pm.pref_e_r.id;
    &&& slot != pm.pref_f_r.id && slot != empty && slot != pm.pref_v_r.id
    &&& empty != pm.pref_v_r.id
    &&& (ctx.geo().stages >= 3 ==> slot != pm.pref_k_r.id && empty != pm.pref_k_r.id)
    &&& (ctx.geo().d_halves == 2 ==> slot != pm.pref_h1_r.id && empty != pm.pref_h1_r.id)
}

/// A consumer cannot have acquired the first generation before its initial arrival.
pub(super) open spec fn tc_prefetch_laps(ctx: TcCtaCtx, g: TcCtaGhost) -> bool {
    forall|u: int, si: int|
        #![trigger g.th[u].slot_laps[si]]
        0 <= u < ctx.n_threads() && 0 <= si < ctx.geo().stages - 1 && g.slots[si] is Filling
            && g.slots[si]->Filling_ep == 0 && !g.slots[si]->Filling_expect_done
            ==> g.th[u].slot_laps[si] == 0
}

/// Every component fits a signed TMA coordinate.
pub(super) proof fn lemma_coordinate_limits(ctx: TcCtaCtx)
    requires
        ctx.wf(),
    ensures
        0 <= ctx.cta_head() < 2147483648,
        0 <= ctx.kv_head() < 2147483648,
        0 <= ctx.cta_batch() < 2147483648,
        ctx.kv_limit() <= 4096,
{
    lemma_cta_ctx_coords(ctx);
    lemma_cta_regions_valid(ctx);
    assert(ctx.geo().heads < 2147483648 && ctx.geo().batch < 2147483648) by {
        reveal(TcCtaCtx::wf);
        reveal(tc_plan_valid);
        reveal(TcGeo::valid);
        reveal(grid_geometry);
    }
    let d = ctx.geo().per_group as int;
    vstd::arithmetic::power2::lemma_pow2_pos(ctx.geo().g_shift as nat);
    if d > 1 {
        if ctx.cta_head() > 0 {
            vstd::arithmetic::div_mod::lemma_div_decreases(ctx.cta_head(), d);
        } else {
            vstd::arithmetic::div_mod::lemma_basic_div(0, d);
        }
    }
}

/// A four-register coordinate vector in descriptor order.
pub(super) proof fn lemma_coord_reads(th: ThreadState, coords: Seq<Reg32>, vals: Seq<int>)
    requires
        coords.len() == 4 && vals.len() == 4,
        spec_current_r(th, coords[0]) == Ok(vals[0]) && 0 <= vals[0] < 2147483648,
        spec_current_r(th, coords[1]) == Ok(vals[1]) && 0 <= vals[1] < 2147483648,
        spec_current_r(th, coords[2]) == Ok(vals[2]) && 0 <= vals[2] < 2147483648,
        spec_current_r(th, coords[3]) == Ok(vals[3]) && 0 <= vals[3] < 2147483648,
    ensures
        forall|k: int|
            0 <= k < coords.len() ==> spec_current_r(th, #[trigger] coords[k]) is Ok
                && tma_signed_coord(spec_current_r(th, coords[k])->Ok_0) == vals[k],
{
    assert forall|k: int| 0 <= k < coords.len() implies spec_current_r(
        th,
        #[trigger] coords[k],
    ) is Ok && tma_signed_coord(spec_current_r(th, coords[k])->Ok_0) == vals[k] by {
        assert(k == 0 || k == 1 || k == 2 || k == 3);
    }
}

/// Extract one slot without unfolding all the other instructions.
pub(super) proof fn lemma_prefetch_inst(ctx: TcCtaCtx, s: int)
    requires
        ctx.wf(),
        0 <= s < ctx.geo().stages - 1,
    ensures
        kv_pref_slot_valid(
            ctx.lines(),
            ctx.geo(),
            &ctx.plan.regs,
            &ctx.pm,
            s as u32,
            ctx.pm.kv_pref_pcs@[s] as int,
            ctx.pm.kv_pref_ends@[s] as int,
        ),
        ({
            let spc = ctx.pm.kv_pref_pcs@[s] as int;
            let pk = if s == 0 {
                spc + 7
            } else {
                spc + 8
            };
            ctx.pm.kv_pref_ends@[s] as int == pk + (if ctx.geo().d_halves == 1 {
                4int
            } else {
                8int
            })
        }),
        forall|j: int|
            s < j < ctx.geo().stages - 1 ==> (ctx.pm.kv_pref_ends@[s] as int) < (
            #[trigger] ctx.pm.kv_pref_pcs@[j]) as int,
{
    lemma_load_block_plan(ctx);
    assert(kv_pref_slot_valid(
        ctx.lines(),
        ctx.geo(),
        &ctx.plan.regs,
        &ctx.pm,
        s as u32,
        ctx.pm.kv_pref_pcs@[s] as int,
        ctx.pm.kv_pref_ends@[s] as int,
    ));
    assert(ctx.pm.kv_pref_ends@[s] as int == ctx.pm.kv_pref_pcs@[s] as int + (if s == 0 {
        7int
    } else {
        8int
    }) + (if ctx.geo().d_halves == 1 {
        4int
    } else {
        8int
    })) by {
        reveal(kv_pref_slot_valid);
    }
    assert forall|j: int| s < j < ctx.geo().stages - 1 implies (ctx.pm.kv_pref_ends@[s] as int) < (
    #[trigger] ctx.pm.kv_pref_pcs@[j]) as int by {
        lemma_kv_pref_mono(ctx, s, j);
    }
}

/// Each prefetch path contains only scalar instructions and asynchronous transfers.
pub(super) proof fn lemma_prefetch_scope(ctx: TcCtaCtx, s: int)
    requires
        ctx.wf(),
        0 <= s < ctx.geo().stages - 1,
    ensures
        ctx.lines()[ctx.pm.kv_pref_ends@[s] as int - 1] is Inst,
        ctx.lines()[ctx.pm.kv_pref_ends@[s] as int] is Label,
        forall|i: int|
            ctx.pm.kv_pref_pcs@[s] as int <= i <= ctx.pm.kv_pref_ends@[s] as int ==> !line_in_scope(
                #[trigger] ctx.lines()[i],
                CollectiveScope::Block,
            ) && !line_in_scope(ctx.lines()[i], CollectiveScope::Warp) && !line_in_scope(
                ctx.lines()[i],
                CollectiveScope::Warpgroup,
            ),
{
    lemma_prologue_geo_facts(ctx);
    lemma_prefetch_inst(ctx, s);
    let pm = &ctx.pm;
    let spc = pm.kv_pref_pcs@[s] as int;
    let epc = pm.kv_pref_ends@[s] as int;
    assert(kv_pref_slot_valid(ctx.lines(), ctx.geo(), &ctx.plan.regs, pm, s as u32, spc, epc));
    reveal(kv_pref_slot_valid);
    let pk = if s == 0 {
        spc + 7
    } else {
        spc + 8
    };
    assert(epc - 1 == pk + (if ctx.geo().d_halves == 1 {
        3int
    } else {
        7int
    }));
    assert forall|i: int| spc <= i <= epc implies !line_in_scope(
        #[trigger] ctx.lines()[i],
        CollectiveScope::Block,
    ) && !line_in_scope(ctx.lines()[i], CollectiveScope::Warp) && !line_in_scope(
        ctx.lines()[i],
        CollectiveScope::Warpgroup,
    ) by {
        if i < pk {
            assert(i == spc || i == spc + 1 || i == spc + 2 || i == spc + 3 || i == spc + 4 || i
                == spc + 5 || i == spc + 6 || (s > 0 && i == spc + 7));
        } else if i < epc - 1 {
            assert(i == pk || i == pk + 1 || i == pk + 2 || (ctx.geo().d_halves == 2 && (i == pk + 3
                || i == pk + 4 || i == pk + 5 || i == pk + 6)));
        }
    }
}

/// All prefetch blocks lie strictly between Q issue and the load-block exit.
pub(super) proof fn lemma_prefetch_layout(ctx: TcCtaCtx)
    requires
        ctx.wf(),
    ensures
        ctx.pm.kv_pref_pcs@.len() == ctx.geo().stages - 1 && ctx.pm.kv_pref_ends@.len()
            == ctx.geo().stages - 1,
        ctx.pm.load_if_pc + 1 < ctx.pm.q_load_end_pc < ctx.pm.q_wait_pc - 1,
        forall|s: int|
            0 <= s < ctx.geo().stages - 1 ==> {
                let spc = (#[trigger] ctx.pm.kv_pref_pcs@[s]) as int;
                let epc = ctx.pm.kv_pref_ends@[s] as int;
                let pk = if s == 0 {
                    spc + 7
                } else {
                    spc + 8
                };
                &&& ctx.pm.q_load_end_pc < spc && epc < ctx.pm.q_wait_pc - 1
                &&& epc == pk + (if ctx.geo().d_halves == 1 {
                    4int
                } else {
                    8int
                })
            },
{
    lemma_prologue_geo_facts(ctx);
    lemma_load_block_plan(ctx);
    let last = ctx.geo().stages as int - 2;
    let pm = &ctx.pm;
    lemma_prefetch_inst(ctx, 0);
    lemma_prefetch_inst(ctx, last);
    assert(pm.load_if_pc + 1 < pm.q_load_end_pc) by {
        reveal(q_tma_loads_valid);
    }
    assert forall|s: int| 0 <= s <= last implies {
        let spc = (#[trigger] pm.kv_pref_pcs@[s]) as int;
        let epc = pm.kv_pref_ends@[s] as int;
        let pk = if s == 0 {
            spc + 7
        } else {
            spc + 8
        };
        &&& pm.q_load_end_pc < spc && epc < pm.q_wait_pc - 1
        &&& epc == pk + (if ctx.geo().d_halves == 1 {
            4int
        } else {
            8int
        })
    } by {
        lemma_prefetch_inst(ctx, s);
        if s > 0 {
            assert(pm.kv_pref_ends@[0] < pm.kv_pref_pcs@[s]);
        }
        if s < last {
            assert(pm.kv_pref_ends@[s] < pm.kv_pref_pcs@[last]);
        }
    }
    assert(pm.q_load_end_pc < pm.kv_pref_pcs@[0] && pm.kv_pref_ends@[0] < pm.q_wait_pc - 1);
}

/// Select the descriptor, destination and issue number from the prefetch PC.
pub(super) proof fn lemma_prefetch_issue_plan(ctx: TcCtaCtx, s: int, pc: int) -> (info: TcKvIssue)
    requires
        ctx.wf(),
        0 <= s < ctx.geo().stages - 1,
        ({
            let spc = ctx.pm.kv_pref_pcs@[s] as int;
            let pk = if s == 0 {
                spc + 7
            } else {
                spc + 8
            };
            pc == pk + 1 || pc == pk + 2 || (ctx.geo().d_halves == 2 && (pc == pk + 4 || pc == pk
                + 6))
        }),
    ensures
        ({
            let geo = ctx.geo();
            let regs = &ctx.plan.regs;
            let pm = &ctx.pm;
            let spc = pm.kv_pref_pcs@[s] as int;
            let pk = if s == 0 {
                spc + 7
            } else {
                spc + 8
            };
            let k = if s == 0 {
                pm.kv_ring_p_r
            } else {
                pm.pref_k_r
            };
            let dst = if info.dh == 1 {
                pm.pref_h1_r
            } else if info.is_v {
                pm.pref_v_r
            } else {
                k
            };
            &&& info.si == s && info.iter == s && info.ep == 0
            &&& 0 <= info.dh < geo.d_halves
            &&& (info.dh == 1 ==> regs.d64 is Some)
            &&& (info.dh == 1 ==> pc == pk + (if info.is_v {
                6int
            } else {
                4int
            }))
            &&& info.issued() == tc_kv_pref_issued_at(geo, s, spc, pc)
            &&& info.issued() + 1 == tc_kv_pref_issued_at(geo, s, spc, pc + 1)
            &&& pc + 1 < pm.kv_pref_ends@[s]
            &&& tma_load_4d_at(
                ctx.lines(),
                pc,
                info.map_id(geo),
                if info.is_v {
                    regs.desc_v
                } else {
                    regs.desc_k
                },
                dst,
                if info.dh == 0 {
                    regs.d0
                } else {
                    regs.d64->Some_0
                },
                pm.pref_j_r,
                regs.kv_head,
                regs.batch,
                MbarTarget::AddrReg { addr: pm.pref_f_r },
            )
        }),
{
    hide(tma_load_4d_at);
    lemma_prologue_geo_facts(ctx);
    lemma_prefetch_inst(ctx, s);
    reveal(kv_pref_slot_valid);
    let spc = ctx.pm.kv_pref_pcs@[s] as int;
    let p_k = if s == 0 {
        spc + 7
    } else {
        spc + 8
    };
    let p_a = p_k + 3;
    if pc == p_k + 1 {
        TcKvIssue { si: s as nat, ep: 0nat, iter: s as nat, dh: 0, is_v: false }
    } else if pc == p_k + 2 {
        TcKvIssue { si: s as nat, ep: 0nat, iter: s as nat, dh: 0, is_v: true }
    } else if pc == p_a + 1 {
        TcKvIssue { si: s as nat, ep: 0nat, iter: s as nat, dh: 1, is_v: false }
    } else {
        TcKvIssue { si: s as nat, ep: 0nat, iter: s as nat, dh: 1, is_v: true }
    }
}

} // verus!
