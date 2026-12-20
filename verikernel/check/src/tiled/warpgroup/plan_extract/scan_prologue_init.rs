//! Verified scanner for prologue `mbarrier.init` block (`init_bra_pc+1..init_fence_pc`).
use super::super::sym::*;
use super::super::sym_eq::*;
use super::super::{WgInitBarSite, WgLayout};
use super::helpers::*;
use super::prescan::*;
use super::sym_walk::*;
use verikernel_model::ir::*;
use vstd::prelude::*;

verus! {

fn check_mbar_init_site(
    lay: &WgLayout,
    line: &FlatPtxLine,
    cur: &ExecWgSymFile,
    pc: usize,
    k: usize,
) -> (out: Option<WgInitBarSite>)
    requires
        1 <= lay.cons_wgs <= 16,
        2 <= lay.stages < 4096,
    ensures
        out is Some ==> {
            let site = out->Some_0;
            &&& k < 2 * (lay.stages as nat)
            &&& site.pc == pc && site.stage == (k / 2) as u32 && site.is_full == (k % 2 == 0)
            &&& match *line {
                FlatPtxLine::Inst {
                    inst: KernelInst::MbarrierInit {
                        target: MbarTarget::AddrReg { addr },
                        expected_arrivals,
                    },
                } => (addr.id as int) < cur.r@.len() && cur.r@[addr.id as int]
                    == WgSymU32::SmemAddr {
                    region: if site.is_full {
                        lay.full_region
                    } else {
                        lay.empty_region
                    },
                    slot_stride: 0,
                    wg_a_off: false,
                    const_off: (site.stage * 8) as u32,
                } && expected_arrivals == (if site.is_full {
                    1u32
                } else {
                    lay.cons_threads() as u32
                }),
                _ => false,
            }
        },
{
    let FlatPtxLine::Inst {
        inst: KernelInst::MbarrierInit { target: MbarTarget::AddrReg { addr }, expected_arrivals },
    } = line else {
        return None;
    };
    if k >= (2 * lay.stages) as usize {
        return None;
    }
    let stage = (k / 2) as u32;
    let is_full = (k % 2) == 0;
    let exp_reg = if is_full {
        lay.full_region
    } else {
        lay.empty_region
    };
    let exp_arr = if is_full {
        1u32
    } else {
        lay.cons_wgs * 128
    };
    if (addr.id as usize) >= cur.r.len() || *expected_arrivals != exp_arr {
        return None;
    }
    let want = WgSymU32::SmemAddr {
        region: exp_reg,
        slot_stride: 0,
        wg_a_off: false,
        const_off: stage * 8,
    };
    if !sym_u32_eq(cur.r[addr.id as usize], want) {
        return None;
    }
    Some(WgInitBarSite { pc, stage, is_full })
}

#[verifier::opaque]
pub(super) open spec fn init_block_ok(
    ctx: ScanCtx,
    lines: Seq<FlatPtxLine>,
    r: RawWgSkeleton,
    sites: Seq<WgInitBarSite>,
    syms: Seq<ExecWgSymFile>,
    cur: WgSymFile,
) -> bool {
    let lay = ctx.lay;
    let pc = syms.len() as int;
    &&& sites.len() == 2 * (lay.stages as nat)
    &&& (forall|k: int|
        0 <= k < sites.len() ==> {
            let site = #[trigger] sites[k];
            &&& (r.init_bra_pc as int) < (site.pc as int) < pc
            &&& site.stage == (k / 2) as u32 && site.is_full == (k % 2 == 0)
            &&& (k > 0 ==> sites[k - 1].pc < site.pc)
            &&& match lines[site.pc as int] {
                FlatPtxLine::Inst {
                    inst: KernelInst::MbarrierInit {
                        target: MbarTarget::AddrReg { addr },
                        expected_arrivals,
                    },
                } => (addr.id as int) < syms[site.pc as int].r@.len()
                    && syms[site.pc as int].r@[addr.id as int] == WgSymU32::SmemAddr {
                    region: if site.is_full {
                        lay.full_region
                    } else {
                        lay.empty_region
                    },
                    slot_stride: 0,
                    wg_a_off: false,
                    const_off: (site.stage * 8) as u32,
                } && expected_arrivals == (if site.is_full {
                    1u32
                } else {
                    lay.cons_threads() as u32
                }) && (if site.pc + 1 == pc {
                    cur
                } else {
                    syms[site.pc as int + 1]@
                }) == syms[site.pc as int]@,
                _ => false,
            }
        })
    &&& match r.epi_tma {
        None => true,
        Some(et) => (r.init_bra_pc as int) < (et.epi_bar_init_pc as int) < pc && (forall|k: int|
            0 <= k < sites.len() ==> (#[trigger] sites[k]).pc != et.epi_bar_init_pc)
            && lines[et.epi_bar_init_pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::MbarrierInit {
                target: MbarTarget::StaticRegion { region_id: et.epi_bar_region },
                expected_arrivals: lay.cons_threads() as u32,
            },
        }) && (if et.epi_bar_init_pc + 1 == pc {
            cur
        } else {
            syms[et.epi_bar_init_pc as int + 1]@
        }) == syms[et.epi_bar_init_pc as int]@,
    }
    &&& (forall|j: int|
        (r.init_bra_pc as int) < j < pc && (forall|k: int|
            0 <= k < sites.len() ==> (#[trigger] sites[k]).pc as int != j) && match r.epi_tma {
            Some(et) => j != et.epi_bar_init_pc as int,
            None => true,
        } ==> match #[trigger] lines[j] {
            FlatPtxLine::Inst { inst } => sym_step_rel(
                ctx,
                syms[j]@,
                inst,
                if j + 1 == pc {
                    cur
                } else {
                    syms[j + 1]@
                },
            ),
            _ => false,
        })
}

pub(super) fn scan_init_block(
    ctx: ScanCtx,
    p: &KernelProgram,
    lines: &Vec<FlatPtxLine>,
    r: &RawWgSkeleton,
    syms: &mut Vec<ExecWgSymFile>,
    at_init_bra: &ExecWgSymFile,
) -> (out: Option<(Vec<WgInitBarSite>, ExecWgSymFile)>)
    requires
        scan_ctx_wf(ctx),
        raw_pcs_ordered(*r, lines@.len()),
        old(syms)@.len() == r.init_bra_pc as nat + 1,
        at_init_bra@ == old(syms)@[r.init_bra_pc as int]@,
        exec_sym_dims_wf(ctx, p, *at_init_bra),
    ensures
        out is Some ==> {
            let (sites, cur) = out->Some_0;
            &&& r.init_bra_pc + 1 < r.init_fence_pc
            &&& final(syms)@.len() == r.init_fence_pc as nat
            &&& exec_sym_dims_wf(ctx, p, cur)
            &&& final(syms)@[r.init_bra_pc as int + 1]@ == at_init_bra@
            &&& (forall|k: int|
                0 <= k <= r.init_bra_pc as int ==> #[trigger] final(syms)@[k] == old(syms)@[k])
            &&& (forall|k: int|
                (r.init_bra_pc as int) < k < r.init_fence_pc as int ==> exec_sym_dims_wf(
                    ctx,
                    p,
                    #[trigger] final(syms)@[k],
                ))
            &&& init_block_ok(ctx, lines@, *r, sites@, final(syms)@, cur@)
        },
{
    let lay = ctx.lay;
    let cons_th: u32 = lay.cons_wgs * 128;
    let mut cur = at_init_bra.clone_file();
    let mut init_sites: Vec<WgInitBarSite> = Vec::with_capacity((2 * lay.stages) as usize);
    let mut epi_init_seen = false;
    let mut pc: usize = r.init_bra_pc + 1;
    while pc < r.init_fence_pc
        invariant
            scan_ctx_wf(ctx) && ctx.lay == lay && cons_th == lay.cons_threads(),
            r.init_bra_pc + 1 <= pc <= r.init_fence_pc < lines@.len(),
            syms@.len() == pc && old(syms)@.len() == r.init_bra_pc as nat + 1,
            exec_sym_dims_wf(ctx, p, cur) && exec_sym_dims_wf(ctx, p, *at_init_bra),
            pc == r.init_bra_pc + 1 ==> cur@ == at_init_bra@,
            pc > r.init_bra_pc + 1 ==> syms@[r.init_bra_pc as int + 1]@ == at_init_bra@,
            init_sites@.len() <= 2 * (lay.stages as nat),
            forall|k: int| 0 <= k <= r.init_bra_pc as int ==> #[trigger] syms@[k] == old(syms)@[k],
            forall|k: int|
                (r.init_bra_pc as int) < k < pc ==> exec_sym_dims_wf(ctx, p, #[trigger] syms@[k]),
            forall|k: int|
                0 <= k < init_sites@.len() ==> {
                    let site = #[trigger] init_sites@[k];
                    &&& (r.init_bra_pc as int) < (site.pc as int) < pc
                    &&& site.stage == (k / 2) as u32 && site.is_full == (k % 2 == 0)
                    &&& (k > 0 ==> init_sites@[k - 1].pc < site.pc)
                    &&& match lines@[site.pc as int] {
                        FlatPtxLine::Inst {
                            inst: KernelInst::MbarrierInit {
                                target: MbarTarget::AddrReg { addr },
                                expected_arrivals,
                            },
                        } => (addr.id as int) < syms@[site.pc as int].r@.len()
                            && syms@[site.pc as int].r@[addr.id as int] == WgSymU32::SmemAddr {
                            region: if site.is_full {
                                lay.full_region
                            } else {
                                lay.empty_region
                            },
                            slot_stride: 0,
                            wg_a_off: false,
                            const_off: (site.stage * 8) as u32,
                        } && expected_arrivals == (if site.is_full {
                            1u32
                        } else {
                            lay.cons_threads() as u32
                        }) && (if site.pc + 1 == pc {
                            cur@
                        } else {
                            syms@[site.pc as int + 1]@
                        }) == syms@[site.pc as int]@,
                        _ => false,
                    }
                },
            match r.epi_tma {
                None => true,
                Some(et) => epi_init_seen ==> (r.init_bra_pc as int) < (et.epi_bar_init_pc as int)
                    < pc && (forall|k: int|
                    0 <= k < init_sites@.len() ==> (#[trigger] init_sites@[k]).pc
                        != et.epi_bar_init_pc) && lines@[et.epi_bar_init_pc as int] == (
                FlatPtxLine::Inst {
                    inst: KernelInst::MbarrierInit {
                        target: MbarTarget::StaticRegion { region_id: et.epi_bar_region },
                        expected_arrivals: lay.cons_threads() as u32,
                    },
                }) && (if et.epi_bar_init_pc + 1 == pc {
                    cur@
                } else {
                    syms@[et.epi_bar_init_pc as int + 1]@
                }) == syms@[et.epi_bar_init_pc as int]@,
            },
            forall|j: int|
                (r.init_bra_pc as int) < j < pc && (forall|k: int|
                    0 <= k < init_sites@.len() ==> (#[trigger] init_sites@[k]).pc as int != j)
                    && match r.epi_tma {
                    Some(et) => j != et.epi_bar_init_pc as int,
                    None => true,
                } ==> match #[trigger] lines@[j] {
                    FlatPtxLine::Inst { inst } => sym_step_rel(
                        ctx,
                        syms@[j]@,
                        inst,
                        if j + 1 == pc {
                            cur@
                        } else {
                            syms@[j + 1]@
                        },
                    ),
                    _ => false,
                },
        decreases r.init_fence_pc - pc,
    {
        let ghost old_sites = init_sites@;
        let ghost old_pc = pc as int;
        if let Some(et) = r.epi_tma {
            if pc == et.epi_bar_init_pc {
                match &lines[pc] {
                    FlatPtxLine::Inst {
                        inst: KernelInst::MbarrierInit {
                            target: MbarTarget::StaticRegion { region_id },
                            expected_arrivals,
                        },
                    } if *region_id == et.epi_bar_region && *expected_arrivals == cons_th => {},
                    _ => return None,
                }
                epi_init_seen = true;
                syms.push(cur.clone_file());
                pc += 1;
                continue;
            }
        }
        if matches!(lines[pc], FlatPtxLine::Inst { inst: KernelInst::MbarrierInit { target: MbarTarget::AddrReg { .. }, .. } }) {
            let site = check_mbar_init_site(&lay, &lines[pc], &cur, pc, init_sites.len())?;
            init_sites.push(site);
            syms.push(cur.clone_file());
            proof {
                let last_idx = init_sites@.len() - 1;
                assert(init_sites@[last_idx].pc as int == old_pc);
                assert forall|j: int|
                    (r.init_bra_pc as int) < j < old_pc + 1 && (forall|k: int|
                        0 <= k < init_sites@.len() ==> (#[trigger] init_sites@[k]).pc as int != j)
                        && match r.epi_tma {
                        Some(et) => j != et.epi_bar_init_pc as int,
                        None => true,
                    } implies match #[trigger] lines@[j] {
                    FlatPtxLine::Inst { inst } => sym_step_rel(
                        ctx,
                        syms@[j]@,
                        inst,
                        if j + 1 == old_pc + 1 {
                            cur@
                        } else {
                            syms@[j + 1]@
                        },
                    ),
                    _ => false,
                } by {
                    if j == old_pc {
                        assert(init_sites@[last_idx].pc as int == j);
                    } else {
                        assert forall|k: int| 0 <= k < old_sites.len() implies (
                        #[trigger] old_sites[k]).pc as int != j by {
                            assert(init_sites@[k] == old_sites[k]);
                        };
                    }
                };
            }
        } else {
            let next = match &lines[pc] {
                FlatPtxLine::Inst { inst } => exec_step_sym_wf(ctx, p, &cur, inst)?,
                _ => return None,
            };
            syms.push(cur);
            cur = next;
        }
        pc += 1;
    }
    if init_sites.len() != (2 * lay.stages) as usize {
        return None;
    }
    if r.epi_tma.is_some() && !epi_init_seen {
        return None;
    }
    proof {
        assert(r.init_bra_pc < init_sites@[0].pc && init_sites@[0].pc < r.init_fence_pc);
        reveal(init_block_ok);
    }
    Some((init_sites, cur))
}

} // verus!
